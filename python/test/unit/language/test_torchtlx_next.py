# Owner(s): ["module: inductor"]
"""Tests for TorchTLX Next, the TLX composition compiler prototype (``tlx.inductor.torchtlx_next``).

CPU tests cover the four views and the strategy space; GPU tests run the
generated kernels on Blackwell and compare them with an fp32 eager reference.

Usage:
    pytest python/test/unit/language/test_torchtlx_next.py
"""

import dataclasses
import functools
import types
import unittest
import unittest.mock

import torch

try:
    from triton.language.extra.tlx.inductor.torchtlx_next import (api, compose, configs, default_configs, emit,
                                                                  inductor, partition, registers, rewrite, semantic,
                                                                  strategy, tiling)
    from triton.language.extra.tlx.inductor.torchtlx_next import lower as lowering
    from triton.language.extra.tlx.inductor.torchtlx_next.lower import (GemmConfig, RowConfig, Strategy, _axis_groups,
                                                                        epilogue_riders, lower, region)
    from triton.language.extra.tlx.inductor.torchtlx_next.emit import render
    from triton.language.extra.tlx.inductor.torchtlx_next.schedule import Channel, Task, Writer
    from triton.language.extra.tlx.inductor.torchtlx_next.storage import Buffer, Space
    from triton.language.extra.tlx.hw import resources

    HAS_NEXT, _WHY = True, ""
except ImportError as e:
    HAS_NEXT, _WHY = False, f"requires the TorchTLX Next package: {e}"

aten = torch.ops.aten


class _BlackwellDefault(unittest.TestCase):
    """CPU tests of the default (sm_100) target: a visible Hopper GPU would select the sm_90 lowering."""

    def setUp(self):
        super().setUp()
        target = default_configs.current_target()
        if target.is_hopper:
            no_device = dataclasses.replace(target, spec=None, capability=None, num_sms=148)
            for module in (default_configs, lowering):
                patcher = unittest.mock.patch.object(module, "current_target", lambda: no_device)
                patcher.start()
                self.addCleanup(patcher.stop)


def _is_blackwell() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _linear(x, w, b):
    acc = aten.matmul.default(
        aten._to_copy.default(x, dtype=torch.float32),
        aten.transpose.int(aten._to_copy.default(w, dtype=torch.float32), 0, 1),
    )
    return aten._to_copy.default(aten.add.Tensor(acc, aten._to_copy.default(b, dtype=torch.float32)),
                                 dtype=torch.bfloat16)


def two_linear_addcmul(x, w1, b1, w2, b2, residual):
    """bf16(x + residual * linear(linear(x, w1, b1), w2, b2)), rounding to bf16 after each linear."""
    projected = _linear(_linear(x, w1, b1), w2, b2)
    mixed = aten.mul.Tensor(aten._to_copy.default(residual, dtype=torch.float32),
                            aten._to_copy.default(projected, dtype=torch.float32))
    out = aten.add.Tensor(aten._to_copy.default(x, dtype=torch.float32), mixed)
    return aten._to_copy.default(out, dtype=torch.bfloat16)


def _chain_with_hidden(x, w1, b1, w2, b2, residual):
    """two_linear_addcmul that also returns the hidden linear, a public intermediate."""
    hidden = _linear(x, w1, b1)
    projected = _linear(hidden, w2, b2)
    mixed = aten.mul.Tensor(aten._to_copy.default(residual, dtype=torch.float32),
                            aten._to_copy.default(projected, dtype=torch.float32))
    out = aten.add.Tensor(aten._to_copy.default(x, dtype=torch.float32), mixed)
    return hidden, aten._to_copy.default(out, dtype=torch.bfloat16)


def linear_rmsnorm_linear(x, w1, gamma, w2):
    """linear -> RMSNorm(eps=1e-6) -> linear, all bf16 at the op boundaries."""
    h = aten._to_copy.default(
        aten.mm.default(aten._to_copy.default(x, dtype=torch.float32),
                        aten.t.default(aten._to_copy.default(w1, dtype=torch.float32))), dtype=torch.bfloat16)
    hf = aten._to_copy.default(h, dtype=torch.float32)
    ms = aten.mean.dim(aten.mul.Tensor(hf, hf), [-1], True)
    rstd = aten.rsqrt.default(aten.add.Tensor(ms, 1e-6))
    n = aten.mul.Tensor(aten.mul.Tensor(hf, rstd), aten._to_copy.default(gamma, dtype=torch.float32))
    nb = aten._to_copy.default(n, dtype=torch.bfloat16)
    y = aten.mm.default(aten._to_copy.default(nb, dtype=torch.float32),
                        aten.t.default(aten._to_copy.default(w2, dtype=torch.float32)))
    return aten._to_copy.default(y, dtype=torch.bfloat16)


def transpose_bmm_bmm(g, e):
    """z = e^T @ g and y = e @ z per batch element; z is returned and reused, rounded once to bf16."""
    z = aten.bmm.default(aten.transpose.int(e, 1, 2), g)
    return z, aten.bmm.default(e, z)


def transpose_bmm_bmm_float_z(g, e):
    z = aten.bmm.default(aten.transpose.int(e, 1, 2), g)
    return aten._to_copy.default(z, dtype=torch.float32), aten.bmm.default(e, z)


def mm_mean_mm(x, w1, w2):
    """GEMM1's output feeds GEMM2 and a public row mean over the streamed axis."""
    h = aten.mm.default(x, aten.t.default(w1))
    return aten.mean.dim(aten._to_copy.default(h, dtype=torch.float32), [-1]), aten.mm.default(h, aten.t.default(w2))


def mm_unsqueezed(x, w):
    return aten.unsqueeze.default(aten.mm.default(x, w), -1)


def _mean_inputs(device="cpu"):
    g = torch.Generator().manual_seed(5)
    return tuple(t.bfloat16().to(device)
                 for t in (torch.randn(256, 256, generator=g), torch.randn(512, 256, generator=g) * 256**-0.5,
                           torch.randn(512, 512, generator=g) * 512**-0.5))


def _mean_stream(prog, h_splits):
    c1, c2 = prog.contracts()
    return Strategy(
        {
            c1.out: GemmConfig(128, 128, 64, 2, mainloop="tlx_ops_collab"), c2.out: GemmConfig(
                128, 128, 0, 2, n_per_program=1, mainloop="tlx_ops_collab", h_splits=h_splits)
        }, {(c1.out, c2.out): tiling.ChainMode.STREAM}, recipes={(c1.out, c2.out): "stream_contraction_chain"})


def _slab_inputs(b=4, n=200, d=256, k=96, device="cpu"):
    gen = torch.Generator().manual_seed(2)
    g = (torch.randn(b, n, k, generator=gen) * 0.1).bfloat16().to(device)
    e = (torch.randn(b, n, d, generator=gen) * 0.1).bfloat16().to(device)
    return g, e


def gemm_silu_gemm(x, w1, w2):
    """Held-out control: y = silu(x @ w1^T) @ w2^T, bf16 at op boundaries (ATen rounds after each op)."""
    h = aten.silu.default(aten.mm.default(x, aten.t.default(w1)))
    return aten.mm.default(h, aten.t.default(w2))


def _silu_inputs(m=256, k=256, h=512, n=256, device="cpu"):
    g = torch.Generator().manual_seed(4)
    return tuple(t.bfloat16().to(device)
                 for t in (torch.randn(m, k, generator=g), torch.randn(h, k, generator=g) * k**-0.5,
                           torch.randn(n, h, generator=g) * h**-0.5))


def _chain_inputs(m, k, h, n, device="cpu", seed=0):
    # The addcmul residual adds x, so the output width n equals the input width k.
    g = torch.Generator(device="cpu").manual_seed(seed)

    def r(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(device)

    return (r(m, k), r(h, k, scale=k**-0.5), r(h, scale=0.1), r(n, h, scale=h**-0.5), r(n, scale=0.1), r(m, n))


def _layer_norm(x, weight, bias, eps=1e-5):
    """Affine LayerNorm over the last axis in fp32, rounded once to bf16; mean and rstd stay fp32."""
    xf = aten._to_copy.default(x, dtype=torch.float32)
    mean = aten.mean.dim(xf, [-1], True)
    centered = aten.sub.Tensor(xf, mean)
    rstd = aten.rsqrt.default(aten.add.Scalar(aten.mean.dim(aten.mul.Tensor(centered, centered), [-1], True), eps))
    y = aten.add.Tensor(
        aten.mul.Tensor(aten.mul.Tensor(centered, rstd), aten._to_copy.default(weight, dtype=torch.float32)),
        aten._to_copy.default(bias, dtype=torch.float32))
    return aten._to_copy.default(y, dtype=torch.bfloat16), mean, rstd


def linear_layernorm_linear_layernorm(x, w1, b1, g1, be1, w2, b2, g2, be2):
    """linear -> LayerNorm -> linear -> LayerNorm; every intermediate is public."""
    h = _linear(x, w1, b1)
    hn, hmean, hrstd = _layer_norm(h, g1, be1)
    y = _linear(hn, w2, b2)
    yn, ymean, yrstd = _layer_norm(y, g2, be2)
    return h, hn, hmean, hrstd, y, yn, ymean, yrstd


def _linear_as(x, w, b, dtype):
    acc = aten.matmul.default(aten._to_copy.default(x, dtype=torch.float32),
                              aten.transpose.int(aten._to_copy.default(w, dtype=torch.float32), 0, 1))
    return aten._to_copy.default(aten.add.Tensor(acc, aten._to_copy.default(b, dtype=torch.float32)), dtype=dtype)


def _layer_norm_as(x, weight, bias, dtype, eps=1e-5):
    xf = aten._to_copy.default(x, dtype=torch.float32)
    mean = aten.mean.dim(xf, [-1], True)
    centered = aten.sub.Tensor(xf, mean)
    rstd = aten.rsqrt.default(aten.add.Scalar(aten.mean.dim(aten.mul.Tensor(centered, centered), [-1], True), eps))
    y = aten.add.Tensor(
        aten.mul.Tensor(aten.mul.Tensor(centered, rstd), aten._to_copy.default(weight, dtype=torch.float32)),
        aten._to_copy.default(bias, dtype=torch.float32))
    return aten._to_copy.default(y, dtype=dtype), mean, rstd


def fp16_linear_layernorm_linear_layernorm(x, w1, b1, g1, be1, w2, b2, g2, be2):
    """The LayerNorm chain rounding to fp16 at every op boundary."""
    h = _linear_as(x, w1, b1, torch.float16)
    hn, hmean, hrstd = _layer_norm_as(h, g1, be1, torch.float16)
    y = _linear_as(hn, w2, b2, torch.float16)
    yn, ymean, yrstd = _layer_norm_as(y, g2, be2, torch.float16)
    return h, hn, hmean, hrstd, y, yn, ymean, yrstd


def linear_layernorm(x, w, b, g, be):
    """linear -> LayerNorm over the linear's output row (two reduction levels)."""
    return _layer_norm(_linear(x, w, b), g, be)


def fp32_layer_norm(x, weight, bias):
    """LayerNorm of fp32 rows: no 16-bit rounding bounds how small the variance is against the mean."""
    return _layer_norm_as(x, weight, bias, torch.float32)


def _ln_inputs(m=256, k=512, h=256, n=384, device="cpu"):
    g = torch.Generator().manual_seed(2)

    def r(*shape, scale=1.0, shift=0.0):
        return (torch.randn(*shape, generator=g) * scale + shift).bfloat16().to(device)

    return (r(m, k), r(h, k, scale=k**-0.5), r(h, scale=0.5, shift=0.2), r(h, scale=0.1, shift=1.0), r(h, scale=0.1),
            r(n, h, scale=h**-0.5), r(n, scale=0.5, shift=-0.3), r(n, scale=0.1, shift=1.0), r(n, scale=0.1))


def _reference(fn, inputs):
    """Run the ATen program in eager on the inputs' device."""
    return fn(*inputs)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestSemantic(unittest.TestCase):

    def test_axis_binding_two_linear(self):
        prog = rewrite.canonicalize(semantic.trace(two_linear_addcmul, _chain_inputs(128, 256, 128, 256)))
        c1, c2 = prog.contracts()
        r1, r2 = tiling.axis_roles(prog, c1), tiling.axis_roles(prog, c2)
        self.assertEqual(r2.k, r1.n)
        self.assertEqual(r2.m, r1.m)
        # Upcasts feeding the contractions fold away: operands are the bf16 values.
        self.assertEqual(c1.lhs, "x")
        self.assertEqual(prog.values[c2.lhs].dtype, torch.bfloat16)
        edges = tiling.chain_edges(prog)
        self.assertEqual([(e.producer, e.consumer, e.bound) for e in edges], [(c1.out, c2.out, r1.n)])

    def test_rmsnorm_forces_full_row_without_rewrite(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        (edge, ) = tiling.chain_edges(prog)
        self.assertTrue(edge.reductions)
        self.assertNotIn(tiling.ChainMode.STREAM, tiling.legal_modes(edge, prog, {edge.bound: 64}))

    def test_row_scale_commute_unlocks_stream(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        (rw, ) = rewrite.commute_row_scale(prog)
        self.assertEqual(rw.numerics, rewrite.Numerics.ROUNDING_POINT_MOVED)
        self.assertTrue(rw.numerics.needs_accuracy_check)
        (edge, ) = tiling.chain_edges(rw.program)
        self.assertFalse(edge.reductions)
        self.assertIn(tiling.ChainMode.STREAM, tiling.legal_modes(edge, rw.program, {edge.bound: 64}))


def _rms_inputs(m=256, k=256, h=512, n=256):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(m, k, generator=g).bfloat16(), (torch.randn(h, k, generator=g) * k**-0.5).bfloat16(),
            (1 + 0.1 * torch.randn(h, generator=g)).bfloat16(), (torch.randn(n, h, generator=g) * h**-0.5).bfloat16())


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestLowering(_BlackwellDefault):

    def _prog(self, m=256, k=512, h=256, n=512):
        return rewrite.canonicalize(semantic.trace(two_linear_addcmul, _chain_inputs(m, k, h, n)))

    def test_regions(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        self.assertEqual([op.fn for op in region(prog, c1.out)], ["cast", "add", "cast"])
        self.assertIn(prog.outputs[0], [op.out for op in region(prog, c2.out)])

    def test_both_modes_are_candidates_and_fit(self):
        notes = {c.strategy.note for c in strategy.candidates(self._prog())}
        self.assertTrue(any("stream" in n for n in notes))
        self.assertTrue(any("materialize" in n for n in notes))

    def test_stream_renders_six_roles_and_no_hidden_store(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        s = Strategy({c1.out: GemmConfig(64, 64, 128, 2), c2.out: GemmConfig(64, 128, 0, 2, 2)},
                     {(c1.out, c2.out): tiling.ChainMode.STREAM})
        lowered = lower(prog, s)
        self.assertEqual(len(lowered.launches), 1)
        self.assertEqual(lowered.scratch, [])
        src = render(lowered)
        compile(src, "<compose>", "exec")
        self.assertEqual(src.count("with tlx.async_task("), 6)
        self.assertNotIn(f"{c2.lhs}_out_ptr", src)

    def test_stream_gemm2_runs_the_tlx_ops_mma_role(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        s = Strategy(
            {
                c1.out: GemmConfig(64, 64, 128, 2, mainloop="tlx_ops_collab"), c2.out: GemmConfig(
                    64, 128, 0, 1, 2, mainloop="tlx_ops_collab")
            }, {(c1.out, c2.out): tiling.ChainMode.STREAM})
        (launch, ) = lower(prog, s).launches
        mma2 = next(t for t in launch.kernel.tasks if t.name == "mma2").body.text()
        # One A (the hidden tile) feeds NT pieces; GEMM1 and GEMM2 share tlx.ops' MMA role.
        self.assertIn("_process_tile_mma_inner(0, H_LOCAL,", mma2)
        self.assertIn("A_BUFFERS=1, A_empty_bars=hid_empty, N_PIECES=NT", mma2)
        self.assertNotIn("async_dot", mma2)
        ring2 = next(c for c in launch.kernel.channels if c.name == "ring2")
        self.assertEqual((ring2.depth, ring2.pieces), (1, 2))
        compile(render(lower(prog, s)), "<compose>", "exec")

    def test_over_budget_strategy_is_rejected(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        big = GemmConfig(128, 256, 128, 6)
        with self.assertRaises(NotImplementedError):
            lower(prog, Strategy({c1.out: big, c2.out: big}, {(c1.out, c2.out): tiling.ChainMode.MATERIALIZE}))

    def test_describe_lists_decisions(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        cfg = GemmConfig(64, 128, 128, 6, epi_slices=1, mainloop="tlx_ops_collab", num_ctas=2)
        plan = api.build(
            prog,
            Strategy({c1.out: cfg, c2.out: GemmConfig(128, 128, 64, 3, epi_slices=2)},
                     {(c1.out, c2.out): tiling.ChainMode.MATERIALIZE}))
        text = plan.describe()
        self.assertIn("reuses tlx.ops _process_tile_mma_inner", text)
        self.assertIn("hbm intermediate", text)
        self.assertIn("alias of buffers_A", text)

    def test_materialize_writes_scratch(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        cfg = GemmConfig(epi_slices=2)
        s = Strategy({c1.out: cfg, c2.out: cfg}, {(c1.out, c2.out): tiling.ChainMode.MATERIALIZE})
        lowered = lower(prog, s)
        self.assertEqual(len(lowered.launches), 2)
        self.assertEqual(lowered.scratch, [c2.lhs])
        compile(render(lowered), "<compose>", "exec")

    def test_estimate_prefers_materialize_when_recompute_dominates(self):
        # n / (BN * NT) consumer groups each recompute GEMM1: materializing wins.
        best = strategy.candidates(self._prog(256, 8192, 256, 8192))[0]
        self.assertIn("materialize", best.strategy.note)

    def test_stream_recompute_is_counted(self):
        m, k, h, n = 256, 1024, 256, 1024
        prog = self._prog(m, k, h, n)
        c1, c2 = prog.contracts()
        s = Strategy({c1.out: GemmConfig(64, 64, 128, 2), c2.out: GemmConfig(64, 128, 0, 2, 2)},
                     {(c1.out, c2.out): tiling.ChainMode.STREAM})
        groups = n // (128 * 2)
        self.assertEqual(sum(strategy.launch_flops(l) for l in lower(prog, s).launches),
                         2.0 * m * h * k * groups + 2.0 * m * n * h)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestSemanticContracts(unittest.TestCase):
    """Confirms review findings on tracing and rewrite semantics against eager ATen on CPU."""

    def test_addmm_rejects_alpha_beta(self):
        a, b, bias = torch.randn(8, 16).bfloat16(), torch.randn(16, 4).bfloat16(), torch.randn(4).bfloat16()

        def addmm_with(kw):
            return lambda x, y, z: aten.addmm.default(z, x, y, **kw)

        for kw in ({"beta": 2.0}, {"alpha": 0.5}):
            with self.assertRaises(NotImplementedError):
                semantic.trace(addmm_with(kw), (a, b, bias))

    def test_unmodeled_kwargs_are_rejected(self):
        a, b = torch.randn(8, 16).bfloat16(), torch.randn(8, 16).bfloat16()
        for fn in (lambda x, y: aten.add.Tensor(x, y, alpha=2), lambda x, y: aten.sub.Tensor(x, y, alpha=0.5),
                   lambda x, y: aten.mean.dim(aten.add.Tensor(x, y), [-1], True, dtype=torch.float32)):
            with self.assertRaises(NotImplementedError):
                semantic.trace(fn, (a, b))

    def test_check_outputs_non_finite_policy(self):
        ref = torch.randn(8, 8)
        ref[1, 2], ref[3, 4], ref[5, 6] = float("nan"), float("inf"), float("-inf")
        self.assertEqual(api.check_outputs(ref.clone(), ref, [1e-3])[0], 0.0)  # matching NaN and infs pass
        for i, j, v in ((1, 2, 0.0), (0, 0, float("nan")), (3, 4, float("-inf")), (5, 6, 1.0)):
            bad = ref.clone()
            bad[i, j] = v
            self.assertEqual(api.check_outputs(bad, ref, [1e-3])[0], float("inf"), (i, j, v))

    def test_check_outputs_structure_nan_and_local_errors(self):
        ref = torch.randn(64, 32)
        ok, _ = api.check_outputs(ref.clone(), ref, [1e-3])
        self.assertEqual(ok, 0.0)
        bad_nan = ref.clone()
        bad_nan[3, 4] = float("nan")
        self.assertEqual(api.check_outputs(bad_nan, ref, [1e-3])[0], float("inf"))
        self.assertEqual(api.check_outputs((ref, ref), (ref, ), [1e-3])[0], float("inf"))
        self.assertEqual(api.check_outputs(ref[:32], ref, [1e-3])[0], float("inf"))
        self.assertEqual(api.check_outputs(ref.double(), ref, [1e-3])[0], float("inf"))
        # One small-magnitude row wrong by 50% of its scale: invisible globally, caught per row.
        scaled = ref.clone()
        scaled[7] *= 0.01
        wrong = scaled.clone()
        wrong[7] *= 1.5
        self.assertLess(((wrong - scaled).abs().max() / scaled.abs().max()).item(), 2e-2)
        self.assertGreater(api.check_outputs(wrong, scaled, [2e-2])[0], 1.0)

    def test_addmm_rounds_once(self):
        g = torch.Generator().manual_seed(3)
        a, b = torch.randn(64, 256, generator=g).bfloat16(), torch.randn(256, 32, generator=g).bfloat16()
        bias = (torch.randn(32, generator=g) * 4).bfloat16()
        prog = rewrite.canonicalize(semantic.trace(lambda x, y, z: aten.addmm.default(z, x, y), (a, b, bias)))
        casts = [op for op in prog.ops if getattr(op, "fn", None) == "cast" and op.dtype == torch.bfloat16]
        self.assertEqual(len(casts), 1)
        (out, ) = semantic.evaluate(prog, (a, b, bias))
        once = (a.float() @ b.float() + bias.float()).bfloat16()
        twice = ((a.float() @ b.float()).bfloat16().float() + bias.float()).bfloat16()
        self.assertLess((out.float() - once.float()).abs().max().item(),
                        (twice.float() - once.float()).abs().max().item())

    def test_evaluate_matches_eager(self):
        for fn, inputs in ((two_linear_addcmul, _chain_inputs(64, 128, 64, 128)),
                           (linear_rmsnorm_linear, _rms_inputs(64, 128, 128,
                                                               64)), (transpose_bmm_bmm, _slab_inputs(2, 40))):
            prog = rewrite.canonicalize(semantic.trace(fn, inputs))
            ref = fn(*inputs)
            ref = ref if isinstance(ref, tuple) else (ref, )
            for got, want in zip(semantic.evaluate(prog, inputs), ref):
                torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)

    def test_rewrite_numerics_classes(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        (rw, ) = rewrite.commute_row_scale(prog)
        self.assertEqual(rw.numerics, rewrite.Numerics.ROUNDING_POINT_MOVED)
        self.assertFalse(rewrite.Numerics.ACCUMULATION_ORDER.needs_accuracy_check)
        self.assertTrue(rewrite.Numerics.FP32_REASSOCIATION.needs_accuracy_check)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestHeldOutSiluChain(unittest.TestCase):
    """Experiment 1: a pattern not used to build the foundation; only the op table was extended."""

    def test_stream_is_legal_and_semantics_match(self):
        inputs = _silu_inputs()
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, inputs))
        (edge, ) = tiling.chain_edges(prog)
        self.assertIn(tiling.ChainMode.STREAM, tiling.legal_modes(edge, prog, {edge.bound: 64}))
        (got, ) = semantic.evaluate(prog, inputs)
        torch.testing.assert_close(got.float(), gemm_silu_gemm(*inputs).float(), atol=2e-2, rtol=2e-2)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestNormChain(unittest.TestCase):

    def test_as_traced_materializes_through_a_row_kernel(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        lowerable = {label: strategy.candidates(p) for label, p, _ in strategy.variants(prog, allow_sampled=True)}
        self.assertTrue(any(label.startswith("commute_row_scale") and c for label, c in lowerable.items()))
        # As traced, the RMSNorm cannot stream. GEMM1's epilogue either stops at the row reduction (a row kernel runs
        # it) or completes it across a CTA cluster spanning the row's n tiles.
        cands = lowerable["as-traced"]
        self.assertEqual({tuple(c.strategy.modes) for c in cands}, {()})
        kinds = {tuple("ROWS" in launch.kernel.constexprs for launch in c.lowered.launches) for c in cands}
        self.assertIn((False, False), kinds)
        self.assertLessEqual(kinds, {(False, True, False), (False, False)})
        self.assertTrue(any(cfg.reduce_ctas > 1 for c in cands for cfg in c.strategy.configs.values()))

    def test_sampled_rewrites_need_opt_in(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        (rw, ) = rewrite.commute_row_scale(prog)
        self.assertIs(rw.guarantee, rewrite.Guarantee.SAMPLED)
        # Numerical legality: off by default. Execution feasibility (STREAM) is decided separately.
        self.assertEqual([label for label, _, _ in strategy.variants(prog)], ["as-traced"])
        opted = [label for label, _, _ in strategy.variants(prog, allow_sampled=True)]
        self.assertTrue(any(label.startswith("commute_row_scale [sampled]") for label in opted))
        self.assertIn("commute_row_scale [sampled]", api.legality(prog))

    def test_stream_partition_moves_rstd_to_the_epilogue(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        (rw, ) = rewrite.commute_row_scale(prog)
        c1, c2 = rw.program.contracts()
        from triton.language.extra.tlx.inductor.torchtlx_next.lower import stream_partition

        part = stream_partition(rw.program, c1, c2)
        self.assertEqual([r.fn for r in part.reduces], ["mean"])
        self.assertEqual(len(part.rows), 1)
        self.assertIn(part.rows[0], [a for op in part.epilogue for a in op.inputs])


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestDeferredEpilogue(unittest.TestCase):

    def _prog(self):
        return rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs()))

    def test_semantics_match_eager(self):
        inputs = _ln_inputs()
        for out, ref in zip(semantic.evaluate(self._prog(), inputs), linear_layernorm_linear_layernorm(*inputs)):
            torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    def test_epilogue_stops_at_the_row_reduction(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        # Bias add and rounding stay in the GEMM; the upcast that only feeds the LayerNorm moves with it.
        self.assertEqual([op.fn for op in region(prog, c1.out)], ["cast", "add", "cast"])
        self.assertEqual([op.fn for op in region(prog, c2.out)], ["cast", "add", "cast"])

    def test_gemm_row_gemm_row(self):
        prog = self._prog()
        c1, c2 = prog.contracts()
        # Narrow tiles: both LayerNorms defer to row kernels.
        narrow = Strategy({c1.out: GemmConfig(128, 128, 64, 3), c2.out: GemmConfig(128, 128, 64, 3)})
        lowered = lower(prog, narrow)
        launches = lowered.launches
        self.assertEqual(["ROWS" in launch.kernel.constexprs for launch in launches], [False, True, False, True])
        self.assertEqual(lowered.scratch, [])
        # Rows this narrow stay in registers: two reductions (mean, then variance), no sweeps.
        body = launches[1].kernel.body.text()
        self.assertEqual((body.count("tl.sum("), body.count("for ci in range(")), (2, 0))
        # The best-ranked plan covers GEMM1's 256-wide row with one tile and GEMM2's with a CTA cluster: both
        # LayerNorms complete in their GEMM's epilogue.
        (cand, *_) = strategy.candidates(prog)
        self.assertTrue(cand.strategy.configs[c1.out].row_epilogue)
        self.assertGreater(cand.strategy.configs[c2.out].reduce_ctas, 1)
        self.assertEqual(["ROWS" in launch.kernel.constexprs for launch in cand.lowered.launches], [False, False])

    def _rows(self, prog, mode):
        c1, c2 = prog.contracts()
        cfg = RowConfig(mode)
        s = Strategy({c1.out: GemmConfig(128, 128, 64, 3), c2.out: GemmConfig(128, 128, 64, 3)},
                     rows={c1.out: cfg, c2.out: cfg})
        return lower(prog, s).launches[1].kernel.body.text()

    def test_chunked_rows_sweep_once_per_reduction_level(self):
        # Mean sweep, variance sweep, then the sweep that normalizes and stores the row.
        self.assertEqual(self._rows(self._prog(), "chunked").count("for ci in range("), 3)

    def test_legality_report_explains_forced_materialize(self):
        report = api.legality(self._prog())
        self.assertIn("all materialize", report)
        self.assertIn("rows after", report)
        self.assertIn("variant uncenter_second_moment [sampled]", report)

    def test_one_pass_moments_merge_reduction_levels(self):
        prog = self._prog()
        (rw, ) = rewrite.uncenter_second_moment(prog)
        self.assertEqual(rw.numerics, rewrite.Numerics.FP32_REASSOCIATION)
        self.assertTrue(rw.numerics.needs_accuracy_check)
        inputs = _ln_inputs()
        for out, ref in zip(semantic.evaluate(rw.program, inputs), linear_layernorm_linear_layernorm(*inputs)):
            torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
        # Mean and mean of squares share one sweep; the normalized row needs a second.
        self.assertEqual(self._rows(rw.program, "chunked").count("for ci in range("), 2)
        self.assertEqual(self._rows(rw.program, "chunked").count("tl.sum("), 2)
        self.assertIn("uncenter_second_moment [sampled]",
                      {label.split(":")[0]
                       for label, _, _ in strategy.variants(prog, allow_sampled=True)})


def rmsnorm_linear(x, gamma, w):
    """RMSNorm over the input's rows, then a linear: the reduction feeds the GEMM's operand, not its epilogue."""
    xf = aten._to_copy.default(x, dtype=torch.float32)
    rstd = aten.rsqrt.default(aten.add.Scalar(aten.mean.dim(aten.mul.Tensor(xf, xf), [-1], True), 1e-6))
    n = aten._to_copy.default(
        aten.mul.Tensor(aten.mul.Tensor(xf, rstd), aten._to_copy.default(gamma, dtype=torch.float32)),
        dtype=torch.bfloat16)
    return aten.mm.default(n, aten.t.default(w)), rstd


def gated_square(x, w):
    """``2x * sigmoid(x @ w)`` with a square ``w``: broadcasting ties w's two dims to one named axis."""
    xf = aten._to_copy.default(x, dtype=torch.float32)
    p = aten.mm.default(xf, aten._to_copy.default(w, dtype=torch.float32))
    return aten.mul.Tensor(aten.mul.Scalar(xf, 2.0), aten.sigmoid.default(p))


def _gemm_norm_inputs(m=512, k=256, n=256, device="cpu"):
    g = torch.Generator().manual_seed(4)

    def r(*shape, scale=1.0, shift=0.0):
        return (torch.randn(*shape, generator=g) * scale + shift).bfloat16().to(device)

    return r(m, k), r(n, k, scale=k**-0.5), r(n, scale=0.5), r(n, scale=0.1, shift=1.0), r(n, scale=0.1)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestRowEpilogue(unittest.TestCase):

    def test_reduction_boundary_follows_tile_coverage(self):
        # The same Program: the LayerNorm defers when the tile is narrower than the row, completes in the tile
        # when it covers it.
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm, _gemm_norm_inputs()))
        (c, ) = prog.contracts()
        from triton.language.extra.tlx.inductor.torchtlx_next.lower import Reduce as _Reduce

        self.assertFalse(any(isinstance(op, _Reduce) for op in region(prog, c.out)))
        self.assertEqual(sum(isinstance(op, _Reduce) for op in region(prog, c.out, full_row=True)), 2)
        narrow = lower(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3)})).launches
        covering = lower(prog, Strategy({c.out: GemmConfig(128, 256, 64, 2, epi_slices=4, row_epilogue=True)})).launches
        self.assertEqual((len(narrow), len(covering)), (2, 1))
        with self.assertRaises(NotImplementedError):
            lower(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3, row_epilogue=True)}))
        self.assertTrue(any(c2.strategy.configs[c.out].row_epilogue for c2 in strategy.candidates(prog, per_unit=200)))


def bias_grad_and_linear(dy, r, w):
    # A linear's dX with the bias grad and a row-scaled column sum (LayerNorm's dgamma shape) of the same dY.
    g = aten._to_copy.default(dy, dtype=torch.bfloat16)
    db = aten.view.default(aten.sum.dim_IntList(g, [0], True, dtype=torch.float32), [g.shape[1]])
    dgamma = aten.sum.dim_IntList(aten.mul.Tensor(dy, r), [0])
    return aten.mm.default(g, w), aten._to_copy.default(db, dtype=torch.bfloat16), dgamma


def gelu_grad_gemm(g, w, h):
    # FFN backward's dX GEMM with the erf GELU derivative in its epilogue.
    hf = aten._to_copy.default(h, dtype=torch.float32)
    erf1 = aten.add.Tensor(aten.erf.default(aten.mul.Tensor(hf, 0.7071067811865476)), 1)
    bump = aten.mul.Tensor(hf, aten.exp.default(aten.mul.Tensor(aten.mul.Tensor(hf, hf), -0.5)))
    slope = aten.add.Tensor(aten.mul.Tensor(erf1, 0.5), aten.mul.Tensor(bump, 0.3989422804014327))
    dgelu = aten._to_copy.default(aten.mm.default(g, w), dtype=torch.float32)
    return aten._to_copy.default(aten.mul.Tensor(dgelu, slope), dtype=torch.bfloat16)


def gelu_grad_and_dw(g, w, h):
    # The dgelu GEMM (GELU' epilogue) and dW = g^T GELU(h): GELU(h) reuses the epilogue's erf(h).
    hf = aten._to_copy.default(h, dtype=torch.float32)
    erf1 = aten.add.Tensor(aten.erf.default(aten.mul.Tensor(hf, 0.7071067811865476)), 1)
    gelu = aten._to_copy.default(aten.mul.Tensor(aten.mul.Tensor(hf, 0.5), erf1), dtype=torch.bfloat16)
    dgelu = aten._to_copy.default(aten.mm.default(g, w), dtype=torch.float32)
    dh = aten._to_copy.default(aten.mul.Tensor(dgelu, aten.mul.Tensor(erf1, 0.5)), dtype=torch.bfloat16)
    return dh, aten.mm.default(aten.t.default(g), gelu)


def _gelu_dw_inputs(m=256, k=128, n=256, device="cpu"):
    g = torch.Generator().manual_seed(8)
    return tuple(
        t.to(device)
        for t in (torch.randn(m, k, generator=g).bfloat16(), (torch.randn(k, n, generator=g) * k**-0.5).bfloat16(),
                  torch.randn(m, n, generator=g).bfloat16()))


def _bias_grad_inputs(m, n=256, k=128, device="cpu"):
    g = torch.Generator().manual_seed(5)
    return tuple(
        t.to(device) for t in (torch.randn(m, n, generator=g), torch.randn(m, 1, generator=g),
                               (torch.randn(n, k, generator=g) * n**-0.5).bfloat16()))


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestSplitK(_BlackwellDefault):

    def test_split_partials_feed_the_row_kernel(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, c2 = prog.contracts()
        s = Strategy({
            c1.out: GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=4, prefetch_epilogue=False), c2.out:
            GemmConfig(128, 128, 64, 3)
        })
        lowered = lower(prog, s)
        gemm1, rows1 = lowered.launches[:2]
        # GEMM1 keeps only the partial sums; its whole epilogue (bias, rounding, LayerNorm) moves to the row kernel,
        # which sums the partials first. The raw accumulator is never materialized.
        self.assertEqual(gemm1.workspaces, {"torchtlx_next_k0_partials": (4 * 256 * 256, "torch.float32", False)})
        self.assertIn("_compute_k_tile_range", gemm1.kernel.render())
        self.assertIn("torchtlx_next_k0_partials", rows1.args)
        self.assertIn("for q in tl.static_range(4):", rows1.kernel.body.text())
        self.assertNotIn(c1.out, lowered.scratch)
        self.assertEqual([op.fn for op in region(prog, c1.out, split=True)], [])
        with self.assertRaises(NotImplementedError):
            lower(prog, dataclasses.replace(s, configs={**s.configs, c1.out: GemmConfig(128, 128, 64, 3, split_k=4)}))

    def test_split_k_and_h_split_share_one_partition_mechanism(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, c2 = prog.contracts()
        s = Strategy({
            c1.out: GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=4, prefetch_epilogue=False), c2.out:
            GemmConfig(128, 128, 64, 3)
        })
        split_k = lower(prog, s).launches[0].partition
        self.assertEqual((split_k.parts, split_k.partials[0].extents), (4, (256, 256)))
        self.assertEqual(split_k.combine_kernel, "torchtlx_next_k1")
        # The whole epilogue runs after the combine: bias, the rounding point and LayerNorm's two means.
        self.assertEqual(split_k.downstream.count("mean"), 2)
        rms = rewrite.commute_row_scale(rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs())))[0]
        d1, d2 = rms.program.contracts()
        hs = Strategy({d1.out: GemmConfig(128, 64, 64, 3), d2.out: GemmConfig(128, 128, 0, 2, 2, h_splits=2)},
                      {(d1.out, d2.out): tiling.ChainMode.STREAM})
        stream, combine = lower(rms.program, hs).launches
        h = stream.partition
        # GEMM2's accumulator and the row sum of squares, both partials of the split bound axis.
        self.assertEqual([p.extents for p in h.partials], [(256, 256), (256, )])
        self.assertEqual([p.scale for p in h.partials], [None, 512])
        self.assertEqual(h.combine_kernel, combine.kernel.name)
        self.assertEqual(combine.workspace_reads, {p.workspace: (1, p.bytes()) for p in h.partials})
        self.assertIs(type(h.partials[0]), type(split_k.partials[0]))
        self.assertIn("partition", api.build(rms.program, hs).describe())
        with self.assertRaises(ValueError):
            partition.Partial("v", "ws", 1, (4, 4))
        with self.assertRaises(NotImplementedError):
            partition.Partial("v", "ws", 2, (4, 4), dtype="bf16")

    def test_partial_contract_is_honored_by_every_realization(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, _ = prog.contracts()
        r = tiling.axis_roles(prog, c1)
        ext = (prog.axes[r.m], prog.axes[r.n])
        ws = torch.randn(4 * ext[0] * ext[1])
        for scale in (None, 8):
            p = partition.Partial(c1.out, "ws", 4, ext, scale=scale)
            want = ws.view(4, *ext).sum(0) / (scale or 1)
            torch.testing.assert_close(p.reference_combine(ws), want)
            # The Inductor realization combines through the same contract (scale included).
            fn = inductor.row_function(prog, [], [c1.out], [], {c1.out: p})
            torch.testing.assert_close(fn(ws)[0], want)
            # The generated combine divides by the same scale after the fixed-order sum.
            w = Writer()
            self.assertEqual(p.combined(w, "ptr", "acc"), f"(acc / {scale}.0)" if scale else "acc")
            self.assertIn("for q in tl.static_range(4):", w.text())
        p = partition.Partial(c1.out, "ws", 4, ext)
        with self.assertRaises(ValueError):
            p.reference_combine(ws.bfloat16())
        with self.assertRaises(NotImplementedError):
            p.check_value(torch.bfloat16, ext)
        with self.assertRaises(NotImplementedError):
            p.check_value(torch.float32, (ext[0], ext[1] * 2))

    def test_partition_producer_and_consumer_agree(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, c2 = prog.contracts()
        gemm = GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=4, prefetch_epilogue=False)
        for rows in (RowConfig(), RowConfig("chunked", 1, 128, 1, 1), RowConfig("inductor")):
            launches = lower(prog, Strategy({c1.out: gemm, c2.out: GemmConfig(128, 128, 64, 3)}, rows={c1.out: rows}),
                             configs=_rows_configs("generated", "inductor"))
            producer = launches.launches[0]
            consumer = next(x for x in launches.launches if x.kernel.name == producer.partition.combine_kernel)
            self.assertEqual(consumer.combines, producer.partition.partials)
            producer.partition.check(producer, consumer)
            # A chunked multi-sweep realization may read the partials more than once; the record says how often.
            passes = consumer.workspace_reads[producer.partition.partials[0].workspace][0]
            self.assertGreaterEqual(passes, 1)
        bad = dataclasses.replace(consumer, workspace_reads={})
        with self.assertRaisesRegex(ValueError, "reads"):
            producer.partition.check(producer, bad)
        with self.assertRaisesRegex(ValueError, "allocated"):
            producer.partition.check(dataclasses.replace(producer, workspaces={}), consumer)
        with self.assertRaisesRegex(ValueError, "does not realize"):
            producer.partition.check(producer, dataclasses.replace(consumer, combines=()))

    def test_operand_rides_the_epilogue_that_shares_its_maps(self):
        prog = rewrite.canonicalize(semantic.trace(gelu_grad_and_dw, _gelu_dw_inputs()))
        dgelu, dw = prog.contracts()
        (gelu, ) = epilogue_riders(prog, dgelu.out)
        self.assertEqual(dw.rhs, gelu)
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2)
        # The dgelu epilogue stores GELU(h) beside dh: no row kernel runs before it.
        first = lower(prog, Strategy({dgelu.out: cfg, dw.out: cfg})).launches[0]
        self.assertNotIn("ROWS", first.kernel.constexprs)
        self.assertIn(f"{gelu}_desc", first.descriptors)
        # A split-K dgelu stores only partials: GELU(h) falls back to a row kernel.
        split = GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=2, prefetch_epilogue=False)
        self.assertIn("ROWS", lower(prog, Strategy({dgelu.out: split, dw.out: cfg})).launches[0].kernel.constexprs)

    def test_reductions_over_two_axes_share_an_upcast(self):

        def sums(x, w):
            xf = aten._to_copy.default(x, dtype=torch.float32)
            return aten.mm.default(x, w), aten.mean.dim(xf, [1], True), aten.sum.dim_IntList(xf, [0])

        t = torch.zeros(4096, 256, dtype=torch.bfloat16)
        prog = rewrite.canonicalize(semantic.trace(sums, (t, t[:256])))
        (c, ) = prog.contracts()
        low = lower(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3)}))
        held = {*low.program.inputs, *low.program.outputs, *low.scratch}
        for launch in low.launches:
            self.assertLessEqual({a for a in launch.args if a in low.program.values}, held)

    def test_a_launcher_without_its_kernels_is_complete(self):
        prog = rewrite.canonicalize(semantic.trace(bias_grad_and_linear, _bias_grad_inputs(m=384)))
        (c, ) = prog.contracts()
        low = lower(prog, Strategy({c.out: GemmConfig(64, 128, 64, 3)}))
        run = emit.load_plan(low, render(low), keep=False)
        missing = {n for n in run.__code__.co_names if n.startswith("_") and n not in run.__globals__}
        self.assertEqual(missing, set())

    def test_column_sums_lower_as_partitioned_partials(self):
        prog = rewrite.canonicalize(semantic.trace(bias_grad_and_linear, _bias_grad_inputs(m=4096)))
        (c, ) = prog.contracts()
        cols, combine = lower(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3)})).launches[:2]
        # 64 parts of 64 rows x 2 column blocks of 128; the GEMM operand is stored by the partitioned kernel.
        self.assertEqual((cols.grid, combine.grid), ((64, 2), (2, )))
        self.assertEqual(cols.partition.combine_kernel, combine.kernel.name)
        self.assertEqual(len(combine.combines), 2)
        self.assertIn(c.lhs, [a for a in cols.args if a in prog.values])
        # Rows accumulate elementwise; each part reduces them once, after its walk.
        self.assertEqual(cols.kernel.body.text().count("axis=0"), 2)
        self.assertIn("for q in tl.static_range(64):", combine.kernel.body.text())
        # Parts take whole [64, 128] tiles: 384 rows split into 2 parts of 3 tiles.
        prog = rewrite.canonicalize(semantic.trace(bias_grad_and_linear, _bias_grad_inputs(m=384)))
        (c, ) = prog.contracts()
        first = lower(prog, Strategy({c.out: GemmConfig(64, 128, 64, 3)})).launches[0]
        self.assertEqual((first.grid, first.partition.parts), ((2, 2), 2))
        self.assertIn("for it in range(3):", first.kernel.body.text())

    def test_row_realization_is_governed_by_configs(self):
        g = torch.Generator().manual_seed(3)
        inputs = (torch.randn(256, 512, generator=g).bfloat16(), (1 + 0.1 * torch.randn(512, generator=g)).bfloat16(),
                  (torch.randn(384, 512, generator=g) * 512**-0.5).bfloat16())
        prog = rewrite.canonicalize(semantic.trace(rmsnorm_linear, inputs))
        (c, ) = prog.contracts()
        d = default_configs.default_configs()
        only = dataclasses.replace(d, scheduling=dataclasses.replace(d.scheduling, row_realizations=("inductor", )))
        s = Strategy({c.out: GemmConfig(128, 128, 64, 3)})
        # The prologue norm is a row unit the search does not tune: its default comes from the Configs.
        kinds = [type(x.kernel).__name__ for x in lower(prog, s, configs=only).launches]
        self.assertEqual(kinds, ["ExternalKernel", "KernelIR"])
        self.assertEqual([type(x.kernel).__name__ for x in lower(prog, s, configs=d).launches],
                         ["PlainKernel", "KernelIR"])
        # A realization the Configs do not offer is rejected, explicitly or by default; never a silent fallback.
        with self.assertRaisesRegex(ValueError, "do not offer"):
            lower(prog, dataclasses.replace(s, rows={"": RowConfig()}), configs=only)
        with self.assertRaisesRegex(ValueError, "do not offer"):
            lower(prog, dataclasses.replace(s, rows={"": RowConfig("inductor")}), configs=d)
        # Automatic row-kernel choices are Configs data: a lower resident cutoff chunks the 512-wide row.
        chunky = dataclasses.replace(d, row_defaults=dataclasses.replace(d.row_defaults, resident_max_cols=256))
        rows = lower(prog, s, configs=chunky).launches[0].kernel
        self.assertIn("for ci in", rows.body.text())
        self.assertNotIn("for ci in", lower(prog, s, configs=d).launches[0].kernel.body.text())
        with self.assertRaises(ValueError):
            dataclasses.replace(d.row_defaults, min_warps=8, max_warps=4)

    def test_external_unit_dump_and_identity(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, c2 = prog.contracts()
        s = Strategy(
            {
                c1.out: GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=4, prefetch_epilogue=False),
                c2.out: GemmConfig(128, 128, 64, 3)
            }, rows={c1.out: RowConfig("inductor")})
        unit = lower(prog, s, configs=_rows_configs("inductor")).launches[1].kernel
        text = unit.describe()
        self.assertIn("not TorchTLX Next generated source", text)
        self.assertIn(f"partial {c1.out}: 4 x (256, 256) fp32, combine sum", text)
        self.assertIn("fx graph", text)
        r = tiling.axis_roles(prog, c1)
        ext = (prog.axes[r.m], prog.axes[r.n])
        ops = [op for op in prog.ops if c1.out in op.inputs][:1]

        def key(**kw):
            return inductor.unit_key(prog, ops, [ops[0].out], [], {c1.out: partition.Partial(c1.out, **kw)})

        base = key(workspace="a", parts=4, extents=ext)
        self.assertEqual(base, key(workspace="b", parts=4, extents=ext))  # kernel-local names are not identity
        self.assertNotEqual(base, key(workspace="a", parts=4, extents=ext, scale=8))
        self.assertNotEqual(base, key(workspace="a", parts=2, extents=ext))

    def test_inductor_realizes_the_row_unit(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, c2 = prog.contracts()
        s = Strategy(
            {
                c1.out: GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=4, prefetch_epilogue=False),
                c2.out: GemmConfig(128, 128, 64, 3)
            }, rows={c1.out: RowConfig("inductor")})
        lowered = lower(prog, s, configs=_rows_configs("generated", "inductor"))
        gemm1, rows1 = lowered.launches[:2]
        # Same unit boundary and partial workspace; only the row unit's realization changes.
        self.assertEqual(rows1.args[0], gemm1.partition.partials[0].workspace)
        self.assertEqual(rows1.workspace_reads, {rows1.args[0]: (1, gemm1.partition.partials[0].bytes())})
        self.assertIn(f"_ext_{rows1.kernel.name}(", render(lowered))
        d = default_configs.default_configs()
        both = dataclasses.replace(
            d, scheduling=dataclasses.replace(d.scheduling, row_realizations=("generated", "inductor")))
        self.assertEqual(strategy._row_configs(prog, c1.out, both)[-1], RowConfig("inductor"))
        self.assertNotIn(RowConfig("inductor"), strategy._row_configs(prog, c1.out, d))
        with self.assertRaises(ValueError):
            dataclasses.replace(d.scheduling, row_realizations=("xla", ))

    def test_split_k_partitions_work_without_multiplying_flops(self):
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, _ln_inputs(m=256, k=1024)))
        c1, c2 = prog.contracts()
        base = GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", prefetch_epilogue=False)
        one = lower(prog, Strategy({c1.out: base, c2.out: GemmConfig(128, 128, 64, 3)})).launches[0]
        split = lower(prog,
                      Strategy({c1.out: dataclasses.replace(base, split_k=4), c2.out: GemmConfig(128, 128, 64, 3)}))
        four = split.launches[0]
        # Four work items per output tile, each a quarter of K: same total FLOPs, a quarter of the steps each.
        self.assertEqual(four.kernel.constexprs["NUM_TILES"], 4 * one.kernel.constexprs["NUM_TILES"])
        self.assertEqual(strategy.launch_flops(four), strategy.launch_flops(one))
        self.assertEqual(4 * strategy.program_clk(four), strategy.program_clk(one))
        # The partials are written once; the row kernel reads them once per sweep that loads them.
        part = 4 * 256 * 256 * 4
        self.assertEqual(strategy.workspace_bytes(four), part)
        self.assertEqual(split.launches[1].workspace_reads, {"torchtlx_next_k0_partials": (1, part)})
        chunked = lower(
            prog,
            Strategy({c1.out: dataclasses.replace(base, split_k=4), c2.out: GemmConfig(128, 128, 64, 3)},
                     rows={c1.out: RowConfig("chunked", 1, 64)})).launches[1]
        # Chunked: the first sweep stores the rounded GEMM output; later sweeps read that back, not the partials.
        self.assertEqual(chunked.workspace_reads, {"torchtlx_next_k0_partials": (1, part)})
        self.assertIn("for ci in", chunked.kernel.body.text())


def swiglu_down(x, w_gate, w_up, w_down):
    gate = aten.mm.default(x, aten.t.default(w_gate))
    up = aten.mm.default(x, aten.t.default(w_up))
    return aten.mm.default(aten.mul.Tensor(aten.silu.default(gate), up), aten.t.default(w_down))


def swiglu_saved(x, w_gate, w_up, w_down):
    """``swiglu_down`` that also returns the two hidden values, as a training forward does."""
    gate = aten.mm.default(x, aten.t.default(w_gate))
    up = aten.mm.default(x, aten.t.default(w_up))
    return gate, up, aten.mm.default(aten.mul.Tensor(aten.silu.default(gate), up), aten.t.default(w_down))


def three_linear_sum(r, x1, x2, x3, w1, w2, w3):
    """bf16(r + x1 @ w1^T + x2 @ w2^T + x3 @ w3^T), each product rounded to bf16 (a QKV input-gradient sum)."""
    g = r
    for x, w in ((x1, w1), (x2, w2), (x3, w3)):
        g = aten.add.Tensor(g, aten._to_copy.default(aten.mm.default(x, aten.t.default(w)), dtype=torch.float32))
    return aten._to_copy.default(g, dtype=torch.bfloat16)


def _sum_inputs(m=256, k=128, n=256, device="cpu"):
    g = torch.Generator().manual_seed(7)
    xs = [torch.randn(m, k, generator=g).bfloat16() for _ in range(3)]
    ws = [(torch.randn(n, k, generator=g) * k**-0.5).bfloat16() for _ in range(3)]
    return [t.to(device) for t in (torch.randn(m, n, generator=g), *xs, *ws)]


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestTwoProducers(unittest.TestCase):

    def test_sum_of_contractions_runs_in_one_row_kernel(self):
        prog = rewrite.canonicalize(semantic.trace(three_linear_sum, _sum_inputs()))
        low = lower(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3) for c in prog.contracts()}))
        # Each GEMM stores its bf16 product; the fp32 running sums wait for one row kernel after the last GEMM.
        self.assertEqual(["ROWS" in x.kernel.constexprs for x in low.launches], [False, False, False, True])
        self.assertEqual([low.program.values[v].dtype for v in low.scratch], [torch.bfloat16] * 3)

    def test_swiglu_lowers_through_a_row_kernel_and_cannot_stream(self):
        g = torch.Generator().manual_seed(6)
        inputs = [(torch.randn(*sh, generator=g) * sc).bfloat16()
                  for sh, sc in (((256, 256), 1.0), ((512, 256), 1 / 16), ((512, 256), 1 / 16), ((256, 512), 1 / 22))]
        prog = rewrite.canonicalize(semantic.trace(swiglu_down, inputs))
        gate, up, down = prog.contracts()
        # Both producers bind their n axis to the consumer's k axis: two chain edges into one contraction.
        self.assertEqual({(e.producer, e.consumer)
                          for e in tiling.chain_edges(prog)}, {(gate.out, down.out), (up.out, down.out)})
        (cand, *_) = strategy.candidates(prog)
        self.assertEqual(cand.strategy.modes.get((gate.out, down.out), tiling.ChainMode.MATERIALIZE),
                         tiling.ChainMode.MATERIALIZE)
        self.assertEqual(["ROWS" in launch.kernel.constexprs for launch in cand.lowered.launches],
                         [False, False, True, False])
        # STREAM of either producer is illegal: the consumer's operand also needs the other producer's tile.
        from triton.language.extra.tlx.inductor.torchtlx_next.lower import stream_partition

        with self.assertRaises(NotImplementedError):
            stream_partition(prog, gate, down)

    def test_two_producer_topology_composes(self):
        # The fused SwiGLU topology follows from the composition mechanisms: two producer GEMMs (each with its own
        # x ring), a transform role that reads both accumulators per hidden tile, and the down projection reading
        # the hidden channel. What is missing is policy: a stream partition over a producer set, a three-
        # contraction unit in the search, and two producers per consumer in the mode assignments.
        g = torch.Generator().manual_seed(6)
        inputs = [(torch.randn(*sh, generator=g) * sc).bfloat16()
                  for sh, sc in (((256, 256), 1.0), ((512, 256), 1 / 16), ((512, 256), 1 / 16), ((256, 512), 1 / 22))]
        prog = rewrite.canonicalize(semantic.trace(swiglu_down, inputs))
        gate, up, down = prog.contracts()
        r1, r2 = tiling.axis_roles(prog, gate), tiling.axis_roles(prog, down)
        self.assertEqual((tiling.axis_roles(prog, up).n, tiling.axis_roles(prog, up).m), (r1.n, r1.m))
        hseq = compose.Seq("hl", "H_LOCAL", r1.n, ("ht = h0 + hl", ))
        producers = [
            compose.instantiate_gemm(prog, c, r1, tag, {r1.m: 128, r1.n: 64, r1.k: 64}, {}, "own", 2, hseq,
                                     compose.Seq("kt", "K_TILES", r1.k),
                                     {r1.m: "row0", r1.k: "kt * BK", r1.n: "ht * BH"})
            for c, tag in ((gate, "g"), (up, "u"))
        ]
        g2 = compose.instantiate_gemm(prog, down, r2, "2", {r2.m: 128, r2.n: 128, r2.k: 64}, {}, "own", 2, None,
                                      compose.Seq("kt", "H_TILES",
                                                  r2.k), {r2.m: "row0", r2.n: "j * BN", r2.k: "ht * BH"},
                                      pieces=compose.Pieces("j", "NT", 2, False))
        for p in producers:
            compose.bind(p, g2)
        hid = Channel("hid", (Buffer("hid_smem", (128, 64), "bf16", Space.SMEM, 1), ), "", "")
        compose.replace_operand_source(g2, "a", hid)
        xform = compose.Role(Task("xform", 4), [(hid, (hseq, ))], [(p.acc_ch, (hseq, )) for p in producers],
                             lambda w: None)
        epi = compose.Role(Task("epilogue", 4, default=True), [], [(g2.acc_ch, (g2.pieces, ))], lambda w: None)
        comp = compose.compose([*producers, g2], [epi, xform], [])
        links = {link.channel: (link.producer, link.consumer) for link in comp.links}
        self.assertEqual(links["accg"], ("mmag", "xform"))
        self.assertEqual(links["accu"], ("mmau", "xform"))
        self.assertEqual(links["hid"], ("xform", "mma2"))
        # One shared x ring for both producers is not representable: a channel has exactly one reader.
        with self.assertRaisesRegex(ValueError, "need one each"):
            ring = compose._ring(producers[0])
            compose.derive_links([
                compose.Role(Task("load", 1), [(ring, producers[0].ring_domain())], [], lambda w: None),
                compose.Role(Task("mmag", 1), [], [(ring, producers[0].ring_domain())], lambda w: None),
                compose.Role(Task("mmau", 1), [], [(ring, producers[0].ring_domain())], lambda w: None)
            ], [ring])


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestPrologueAndAxes(unittest.TestCase):

    def test_prologue_reduction_runs_before_the_gemm(self):
        g = torch.Generator().manual_seed(3)
        inputs = (torch.randn(256, 512, generator=g).bfloat16(), (1 + 0.1 * torch.randn(512, generator=g)).bfloat16(),
                  (torch.randn(384, 512, generator=g) * 512**-0.5).bfloat16())
        prog = rewrite.canonicalize(semantic.trace(rmsnorm_linear, inputs))
        (cand, *_) = strategy.candidates(prog)
        self.assertEqual(["ROWS" in launch.kernel.constexprs for launch in cand.lowered.launches], [True, False])
        (c, ) = prog.contracts()
        self.assertIn(c.lhs, cand.lowered.scratch)

    def test_a_computed_value_under_two_identities_is_rejected(self):
        p = torch.randn(128, 128).bfloat16()
        with self.assertRaisesRegex(NotImplementedError, "two axis identities"):
            semantic.trace(product_times_its_transpose, (p, p))


def product_times_its_transpose(x, w):
    p = aten.mm.default(x, w)
    return aten.mul.Tensor(p, aten.t.default(p))


def _rows_configs(*realizations):
    d = default_configs.default_configs()
    return dataclasses.replace(d, scheduling=dataclasses.replace(d.scheduling, row_realizations=realizations))


def row_mean_on_both_axes(x, w):
    s = aten.mean.dim(x, [-1], True)
    return aten.add.Tensor(aten.mm.default(x, w), aten.t.default(s))


def gram(x):
    return aten.mm.default(x, aten.t.default(x))


def shifted_rows_cols(x, w, v):
    y = aten.mm.default(x, w)
    return aten.add.Tensor(y, v), aten.add.Tensor(y, aten.unsqueeze.default(v, -1))


def nn_linear_layernorm(x, w, b, g, be):
    return torch.nn.functional.layer_norm(torch.nn.functional.linear(x, w, b), (w.shape[0], ), g, be)


def nn_rmsnorm_linear(x, g, w):
    return torch.nn.functional.linear(torch.nn.functional.rms_norm(x, (x.shape[-1], ), g, 1e-6), w)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestFrontEnd(unittest.TestCase):
    """Composite ops reach the Program through Inductor's decompositions, selectively."""

    def test_layer_norm_and_rms_norm_become_reductions(self):
        g = torch.Generator().manual_seed(6)
        ln = (torch.randn(64, 128, generator=g).bfloat16(), torch.randn(32, 128, generator=g).bfloat16(),
              torch.randn(32, generator=g).bfloat16(), torch.randn(32, generator=g).bfloat16(),
              torch.randn(32, generator=g).bfloat16())
        rms = (torch.randn(64, 128, generator=g).bfloat16(), torch.randn(128, generator=g).bfloat16(),
               torch.randn(32, 128, generator=g).bfloat16())
        for fn, inputs, reductions in ((nn_linear_layernorm, ln, 2), (nn_rmsnorm_linear, rms, 1)):
            prog = semantic.trace(fn, inputs)
            self.assertEqual(sum(isinstance(op, semantic.Reduce) for op in prog.ops), reductions)
            self.assertEqual(len(prog.contracts()), 1)
            # silu-like units and casts are not expanded: every Map is a modeled pointwise fn.
            self.assertTrue(
                all(op.fn in {"cast", "add", "sub", "mul", "div", "rsqrt"}
                    for op in prog.ops
                    if isinstance(op, semantic.Map)))
            torch.testing.assert_close(
                semantic.evaluate(prog, inputs)[0].float(),
                fn(*inputs).float(), atol=6e-2, rtol=2e-2)

    def test_var_mean_needs_explicit_dims(self):
        x = torch.randn(8, 16)
        with self.assertRaises(NotImplementedError):
            semantic.trace(lambda x: aten.var_mean.correction(x, None, correction=0, keepdim=True)[0], (x, ))

    def test_erf_gelu_bias_grad_and_baddbmm(self):

        def fn(x, w, g, bw, bb):
            hf = aten._to_copy.default(aten.mm.default(x, w), dtype=torch.float32)
            erf = aten.add.Tensor(aten.erf.default(aten.mul.Tensor(hf, 0.7)), 1)
            db = aten.squeeze.dim(aten.sum.dim_IntList(g, [1], True, dtype=torch.float32), 1)
            gelu = aten.mul.Tensor(aten.mul.Tensor(hf, 0.5), erf)
            return gelu, db, aten.baddbmm.default(aten.unsqueeze.default(bb, 1), g, bw)

        gen = torch.Generator().manual_seed(7)
        inputs = (torch.randn(64, 128, generator=gen).bfloat16(), torch.randn(128, 64, generator=gen).bfloat16(),
                  torch.randn(2, 64, 128, generator=gen).bfloat16(), torch.randn(2, 128, 64, generator=gen).bfloat16(),
                  torch.randn(2, 64, generator=gen).bfloat16())
        prog = semantic.trace(fn, inputs)
        self.assertIn("erf", {op.fn for op in prog.ops if isinstance(op, semantic.Map)})
        self.assertEqual(len(prog.contracts()), 2)
        for got, want in zip(semantic.evaluate(prog, inputs), fn(*inputs)):
            torch.testing.assert_close(got.float(), want.float(), atol=6e-2, rtol=2e-2)

    def test_row_kernels_split_by_axes_and_reduced_axis(self):

        def fn(x, w):
            xf = aten._to_copy.default(x, dtype=torch.float32)
            row = aten.sum.dim_IntList(xf, [1], True)
            col = aten.sum.dim_IntList(aten.mul.Tensor(xf, row), [0])
            return row, col, aten._to_copy.default(w, dtype=torch.bfloat16)

        prog = semantic.trace(fn, (torch.randn(64, 128).bfloat16(), torch.randn(32, 128)))
        groups = _axis_groups(prog, [op for op in prog.ops if not isinstance(op, semantic.Contract)])
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(len({op.axes for op in g if isinstance(op, semantic.Reduce)}) <= 1 for g in groups))


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestAxisIdentity(_BlackwellDefault):
    """Axis identity, iteration domains and operand indexing are separate; equal extents do not merge axes."""

    def test_equal_extents_do_not_merge_unrelated_axes(self):
        x, w = torch.randn(64, 128).bfloat16(), torch.randn(128, 128).bfloat16()
        prog = semantic.trace(gated_square, (x, w))
        (c, ) = prog.contracts()
        r = tiling.axis_roles(prog, c)
        self.assertNotEqual(r.k, r.n)
        self.assertEqual(prog.values["w"].axes, (r.k, r.n))
        # The product's epilogue reads x on the tile's [m, n] axes, through a view of x's storage.
        (view, ) = prog.views
        self.assertEqual((prog.views[view], prog.values[view].axes), ("x", (r.m, r.n)))
        self.assertEqual(prog.signature, ["x", "w"])
        torch.testing.assert_close(semantic.evaluate(prog, (x, w))[0], gated_square(x, w))

    def test_broadcasting_aligns_by_position(self):
        x, w, v = (torch.randn(128, 128).bfloat16() for _ in range(3))
        prog = semantic.trace(shifted_rows_cols, (x, w, v[0]))
        (c, ) = prog.contracts()
        r = tiling.axis_roles(prog, c)
        rows, cols = (prog.values[o].axes for o in prog.outputs)
        self.assertEqual((rows, cols), ((r.m, r.n), (r.m, r.n)))
        # v aligns with n in one use and with m in the other: one use reads it through a view.
        self.assertEqual(sorted(prog.values[n].axes for n in ("v", *prog.views)), [(r.m, ), (r.n, )])
        for got, want in zip(semantic.evaluate(prog, (x, w, v[0])), shifted_rows_cols(x, w, v[0])):
            torch.testing.assert_close(got, want)

    def test_transposed_operand_of_the_same_input(self):
        x = torch.randn(128, 256).bfloat16()
        prog = semantic.trace(gram, (x, ))
        (c, ) = prog.contracts()
        r = tiling.axis_roles(prog, c)
        self.assertNotEqual(r.m, r.n)
        self.assertEqual((c.lhs, prog.views.get(c.rhs)), ("x", "x"))
        torch.testing.assert_close(semantic.evaluate(prog, (x, ))[0], gram(x).float().bfloat16(), atol=0.5, rtol=2e-2)

    def test_a_reduction_under_two_identities_is_rejected(self):
        # A computed (non-pointwise) value cannot be re-indexed: the conflict is reported, never silently resolved.
        x, w = torch.randn(128, 128).bfloat16(), torch.randn(128, 128).bfloat16()
        with self.assertRaisesRegex(NotImplementedError, "two axis identities"):
            semantic.trace(row_mean_on_both_axes, (x, w))

    def test_programs_without_conflicts_have_no_views(self):
        prog = semantic.trace(two_linear_addcmul, _chain_inputs(256, 512, 256, 512))
        self.assertEqual(prog.views, {})

    def test_stream_stores_a_public_row_reduction(self):
        prog = rewrite.canonicalize(semantic.trace(mm_mean_mm, _mean_inputs()))
        plan = api.build(prog, _mean_stream(prog, 1))
        self.assertRegex(plan.lowered.launches[0].kernel.render(),
                         rf"if col_tile0 == 0:\s*\n\s*tl\.store\(\({prog.outputs[0]}_out_ptr")
        with self.assertRaisesRegex(NotImplementedError, "row statistics"):
            lower(prog, _mean_stream(prog, 2))

    def test_tma_descriptor_drops_size_one_dims(self):
        x, w = torch.randn(128, 256).bfloat16(), torch.randn(256, 128).bfloat16()
        prog = rewrite.canonicalize(semantic.trace(mm_unsqueezed, (x, w)))
        (c, ) = prog.contracts()
        plan = api.build(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3)}))
        self.assertRegex(plan.source, r"TensorDescriptor\((\w+)\.squeeze\(\(2,\)\)")


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestSlab(unittest.TestCase):

    def test_slab_edge_binds_producer_m_to_consumer_k(self):
        prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, _slab_inputs()))
        c1, c2 = prog.contracts()
        r1, r2 = tiling.axis_roles(prog, c1), tiling.axis_roles(prog, c2)
        self.assertEqual(r1.batch, r2.batch)
        self.assertEqual((r2.k, r2.n), (r1.m, r1.n))
        (edge, ) = tiling.chain_edges(prog)
        self.assertEqual(edge.bound, r1.m)
        # z is both a public output and GEMM2's B operand: the cast is its single rounding point.
        self.assertEqual(region(prog, c1.out)[0].fn, "cast")

    def test_slab_is_the_only_lowerable_mode(self):
        prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, _slab_inputs()))
        notes = {c.strategy.note for c in strategy.candidates(prog)}
        self.assertTrue(notes)
        self.assertTrue(all("slab" in n for n in notes))


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestComposition(_BlackwellDefault):
    """STREAM and the standalone GEMM derived from GEMM instances (``compose``)."""

    _PAIRS = (("own", "own"), ("tlx_ops_collab", "own"), ("tlx_ops_collab", "tlx_ops_collab"))

    def _silu(self):
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, _silu_inputs(m=256, k=256, h=512, n=512)))
        return (prog, *prog.contracts())

    @staticmethod
    def _stream(c1, c2, ml1, ml2, nt=2, hs=1, bn=128, stages=1, depths=(2, 2), impl="derived"):
        cfg2 = GemmConfig(128, bn, 0, stages * (nt if ml2 == "own" else 1), nt, h_splits=hs, mainloop=ml2)
        return Strategy({c1.out: GemmConfig(128, 64, 64, 3, mainloop=ml1), c2.out: cfg2},
                        {(c1.out, c2.out): tiling.ChainMode.STREAM}, acc1_depth=depths[0], hidden_depth=depths[1],
                        stream_impl=impl)

    def test_derived_stream_renders_the_reference(self):
        prog, c1, c2 = self._silu()
        for ml in self._PAIRS:
            for nt, bn in ((1, 128), (2, 128), (4, 64)):
                for hs in (1, 2, 4):
                    for depths in ((1, 1), (2, 1), (2, 2)):
                        s = self._stream(c1, c2, *ml, nt=nt, hs=hs, bn=bn, depths=depths)
                        derived = lower(prog, s)
                        ref = lower(prog, dataclasses.replace(s, stream_impl="reference"))
                        self.assertEqual(render(derived), render(ref), f"{ml} nt {nt} h_splits {hs} depths {depths}")
                        self.assertTrue(derived.launches[0].kernel.links)
                        self.assertEqual(ref.launches[0].kernel.links, [])

    def test_links_are_derived_from_roles(self):
        prog, c1, c2 = self._silu()
        k = lower(prog, self._stream(c1, c2, "tlx_ops_collab", "tlx_ops_collab")).launches[0].kernel
        links = "\n".join(k.links)
        self.assertIn("link tmem: mma1 -> xform over [hl<H_LOCAL]", links)
        self.assertIn("link hid: xform -> mma2 over [hl<H_LOCAL]", links)
        self.assertIn("link ring2: load2 -> mma2 over [hl<H_LOCAL], depth 1, 2 pieces", links)
        self.assertIn("link acc2: mma2 -> epilogue over [one step], depth 1, 2 pieces", links)
        # GEMM2's A comes from the transform role, so its producer loads B alone.
        load2 = next(t for t in k.tasks if t.name == "load2").body.text()
        self.assertIn("b2_desc", load2)
        self.assertNotIn("a2_desc", load2)
        self.assertIn("link hid", api.build(prog, self._stream(c1, c2, "own", "own")).describe())

    def _gemms(self, prog, c1, c2, bk2=64):
        r1, r2 = tiling.axis_roles(prog, c1), tiling.axis_roles(prog, c2)
        hseq = compose.Seq("hl", "H_LOCAL", r1.n, ("ht = h0 + hl", ))
        g1 = compose.instantiate_gemm(prog, c1, r1, "1", {r1.m: 128, r1.n: 64, r1.k: 64},
                                      {r1.m: "BM", r1.n: "BH", r1.k: "BK"}, "own", 2, hseq,
                                      compose.Seq("kt", "K_TILES",
                                                  r1.k), {r1.m: "row0", r1.k: "kt * BK", r1.n: "ht * BH"})
        g2 = compose.instantiate_gemm(prog, c2, r2, "2", {r2.m: 128, r2.n: 128, r2.k: bk2},
                                      {r2.m: "BM", r2.n: "BN", r2.k: "BH"}, "own", 2, None,
                                      compose.Seq("kt", "H_TILES",
                                                  r2.k), {r2.m: "row0", r2.n: "(col_tile0 + j) * BN", r2.k: "ht * BH"},
                                      pieces=compose.Pieces("j", "NT", 2, False))
        hid = Channel("hid", (Buffer("hid_smem", (128, 64), "bf16", Space.SMEM, 1), ), "", "")
        xform = compose.Role(Task("xform", 4), [(hid, (hseq, ))], [(g1.acc_ch, (hseq, ))], lambda w: None)
        epi = compose.Role(Task("epilogue", 4, default=True), [], [(g2.acc_ch, (g2.pieces, ))], lambda w: None)
        return g1, g2, hid, [epi, xform]

    def test_unbound_domains_are_rejected(self):
        prog, c1, c2 = self._silu()
        g1, g2, hid, roles = self._gemms(prog, c1, c2)
        compose.replace_operand_source(g2, "a", hid)
        # Without bind, GEMM2 reads its A over its own k steps, not over the transform role's tiles.
        with self.assertRaisesRegex(ValueError, "channel hid: xform writes over \\[hl<H_LOCAL\\], mma2 reads"):
            compose.compose([g1, g2], roles, [])
        compose.bind(g1, g2)
        comp = compose.compose([g1, g2], roles, [])
        self.assertEqual([t.name for t in comp.tasks], ["epilogue", "xform", "mma1", "mma2", "load1", "load2"])
        g1, g2, hid, roles = self._gemms(prog, c1, c2, bk2=128)
        with self.assertRaisesRegex(ValueError, "one extent"):
            compose.bind(g1, g2)

    def test_linear_keeps_row_major_order(self):
        i, j, k, m = (compose.Seq(x, x.upper()) for x in "ijkm")
        self.assertEqual(compose.linear(()), "0")
        self.assertEqual(compose.linear((i, j)), "i * J + j")
        self.assertEqual(compose.linear((i, j, k)), "(i * J + j) * K + k")
        self.assertEqual(compose.linear((i, j, k, m)), "((i * J + j) * K + k) * M + m")
        # Evaluated, the 3-D index enumerates (i, j, k) in row-major order.
        index = [
            eval(compose.linear((i, j, k)), {"I": 2, "J": 3, "K": 4, "i": a, "j": b, "k": c})
            for a in range(2)
            for b in range(3)
            for c in range(4)
        ]
        self.assertEqual(index, list(range(24)))

    def test_invalid_operand_sources_are_rejected(self):
        prog, c1, c2 = self._silu()
        smem = functools.partial(Buffer, "hid_smem", (128, 64), "bf16", Space.SMEM, 2)

        def source(*bufs, **kw):
            return Channel("hid", bufs, "", "", **kw)

        bad = [
            (ValueError, source(Buffer("hid_smem", (128, 64), "fp16", Space.SMEM, 2)), {}),
            (ValueError, source(Buffer("hid_smem", (128, 128), "bf16", Space.SMEM, 2)), {}),
            (NotImplementedError, source(Buffer("hid_smem", (128, 64), "bf16", Space.TMEM, 2)), {}),
            (NotImplementedError, source(smem(alias="buffers_A")), {}),
            (NotImplementedError, source(smem(), Buffer("x", (128, 64), "bf16", Space.SMEM, 2)), {}),
            (NotImplementedError, source(smem(), pieces=2), {}),
            (NotImplementedError, source(smem(), scope="cluster"), {}),
        ]
        for err, ch, kw in bad:
            g1, g2, _, _ = self._gemms(prog, c1, c2)
            with self.assertRaises(err, msg=repr(ch)):
                compose.replace_operand_source(g2, "a", ch, **kw)
            self.assertIsInstance(g2.a, compose.Operand)
        g1, g2, hid, _ = self._gemms(prog, c1, c2)
        r2 = tiling.axis_roles(prog, c2)
        with self.assertRaisesRegex(NotImplementedError, "row-major"):
            compose.replace_operand_source(g2, "a", hid, axes=(r2.k, r2.m))
        # B can come from a role too (SLAB's Z), but only as a [k, n] tile of the GEMM's extents.
        with self.assertRaisesRegex(ValueError, "reads"):
            compose.replace_operand_source(g2, "b", hid)
        with self.assertRaisesRegex(ValueError, "no operand"):
            compose.replace_operand_source(g2, "c", hid)
        with self.assertRaisesRegex(ValueError, "both its reduction extent and a step view"):
            compose.replace_operand_source(g2, "a", hid, resident_k=512)
        compose.replace_operand_source(g2, "a", hid)
        self.assertIsInstance(g2.a, compose.OnChip)

    def test_onchip_a_over_several_tiles_is_rejected(self):
        # The A slot is the k index alone; over several tiles it would restart while its writer advances.
        prog, c1, c2 = self._silu()
        g1, g2, hid, _ = self._gemms(prog, c1, c2)
        compose.replace_operand_source(g2, "a", hid)
        g2.pieces, g2.tiles = None, compose.Seq("t", "TILES")
        for mma in (compose._own_mma, compose._tlx_ops_mma):
            with self.assertRaisesRegex(NotImplementedError, "one tile per program"):
                mma(g2, compose._ring(g2), Writer())

    def test_single_gemm_roles_are_composed(self):
        prog = rewrite.canonicalize(semantic.trace(two_linear_addcmul, _chain_inputs(256, 512, 256, 512)))
        c1, c2 = prog.contracts()
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, producers=2)
        k = lower(prog, Strategy({c1.out: cfg, c2.out: cfg})).launches[0].kernel
        links = "\n".join(k.links)
        self.assertIn("link ring: load -> mma over [it<NUM_TILES, kt<K_TILES]", links)
        self.assertIn("link acc: mma -> epilogue over [it<NUM_TILES]", links)
        self.assertEqual(next(t for t in k.tasks if t.name == "load").replicate, 2)

    def test_channel_structural_checks(self):
        smem = functools.partial(Buffer, shape=(128, 64), dtype="bf16", space=Space.SMEM)
        with self.assertRaisesRegex(ValueError, "not a multiple"):
            Channel("c", (smem("x", depth=3), ), "p", "q", pieces=2).check()
        with self.assertRaisesRegex(ValueError, "disagree on depth"):
            Channel("c", (smem("x", depth=3), smem("y", depth=2)), "p", "q").check()
        with self.assertRaisesRegex(ValueError, "positive"):
            Channel("c", (smem("x", depth=2), ), "p", "q", pieces=0).check()
        with self.assertRaises(NotImplementedError):
            Channel("c", (smem("x", depth=4), ), "p", "q", pieces=2, scope="cluster").check()
        ok = Channel("c", (smem("x", depth=4), ), "p", "q", pieces=2)
        ok.check()
        self.assertEqual(ok.depth, 2)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestConfigs(_BlackwellDefault):
    """Configs: declarative policies and recipes that the core compiler interprets."""

    def _silu(self):
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, _silu_inputs(m=256, k=256, h=512, n=512)))
        c1, c2 = prog.contracts()
        return prog, c1, c2, {(c1.out, c2.out): tiling.ChainMode.STREAM}

    @staticmethod
    def _stream_options(prog, modes, cfgs):
        (unit, ) = [u for u in strategy.units(prog, modes, configs=cfgs) if len(u.names) == 2]
        return unit.options

    def test_identity_is_content_based(self):
        d = default_configs.default_configs()
        self.assertEqual(d.identity(), dataclasses.replace(d, name="renamed").identity())
        other = dataclasses.replace(d, storage=dataclasses.replace(d.storage, stream_hidden_depth=(3, )))
        self.assertNotEqual(d.identity(), other.identity())
        self.assertIn(d.identity(), d.summary())

    def test_configs_only_change_of_the_stream_space(self):
        # No compiler change: new tile and hidden-depth candidates come from the Configs alone.
        prog, c1, c2, modes = self._silu()
        d = default_configs.default_configs()
        exp = dataclasses.replace(d, name="bh128-hidden3", tiling=dataclasses.replace(d.tiling, stream_block_h=(128, )),
                                  storage=dataclasses.replace(d.storage, stream_hidden_depth=(3, )))
        base, opts = self._stream_options(prog, modes, d), self._stream_options(prog, modes, exp)
        self.assertNotIn(3, {o.hidden_depth for o in base})
        self.assertEqual({o.hidden_depth for o in opts}, {3})
        self.assertEqual({o.configs[c1.out].block_n for o in opts}, {128})
        s = strategy.assemble(modes, [opts[0]], exp)
        k = lower(prog, s, configs=exp).launches[0].kernel
        self.assertEqual(next(b for b in k.buffers if b.name == "hid_smem").depth, 3)
        # Legality is not configurable: candidates over the TMEM budget are still dropped.
        tmem = dataclasses.replace(d, tiling=dataclasses.replace(d.tiling, stream_block_n=(512, )))
        self.assertEqual(self._stream_options(prog, modes, tmem), [])

    def test_recipe_variation(self):
        prog, c1, c2, modes = self._silu()
        d = default_configs.default_configs()
        tlx = configs.Mainloop.TLX_OPS_COLLAB
        only_tlx = dataclasses.replace(default_configs.STREAM_CONTRACTION_CHAIN, id="stream_tlx_ops_only",
                                       mainloops=((tlx, tlx), ), transform_role=configs.RoleResources(4, 96))
        both = dataclasses.replace(d, name="two-recipes", recipes=(default_configs.STREAM_CONTRACTION_CHAIN, only_tlx))
        opts = self._stream_options(prog, modes, dataclasses.replace(d, recipes=(only_tlx, )))
        self.assertEqual({o.recipe for o in opts}, {"stream_tlx_ops_only"})
        self.assertEqual({(o.configs[c1.out].mainloop, o.configs[c2.out].mainloop)
                          for o in opts}, {("tlx_ops_collab", "tlx_ops_collab")})
        # Several recipes: each recipe's options in declared order; the strategy records which one it took.
        raw = strategy._stream_configs(prog, c1, c2, strategy.BLACKWELL_LIMITS, both)
        ids = [o[4] for o in raw]
        self.assertEqual(ids, sorted(ids, key=["stream_contraction_chain", "stream_tlx_ops_only"].index))
        pick = next(o for o in self._stream_options(prog, modes, both) if o.recipe == "stream_tlx_ops_only")
        s = strategy.assemble(modes, [pick], both)
        self.assertEqual(s.recipes, {(c1.out, c2.out): "stream_tlx_ops_only"})
        xform = next(t for t in lower(prog, s, configs=both).launches[0].kernel.tasks if t.name == "xform")
        self.assertEqual((xform.num_warps, xform.num_regs), (4, 96))
        self.assertIn("recipe stream_tlx_ops_only", api.build(prog, s, configs=both).describe())

    def test_recipe_values_without_a_mechanism_are_rejected(self):
        prog, c1, c2, modes = self._silu()
        d = default_configs.default_configs()
        streamed_slab = dataclasses.replace(default_configs.SLAB_RESIDENT_CHAIN, id="slab_streamed",
                                            residency=configs.Residency.STREAMED)
        with self.assertRaisesRegex(NotImplementedError, "no mechanism for a streamed SLAB intermediate"):
            strategy.check_configs(dataclasses.replace(d, recipes=(streamed_slab, )))
        none = dataclasses.replace(d, recipes=())
        self.assertEqual(self._stream_options(prog, modes, none), [])

    def test_configs_only_resident_hidden_changes_the_structure(self):
        # The same compiler, one recipe changed: GEMM2's A is the program's whole hidden row block, written slice by
        # slice and read through per-step views, instead of a ring of hidden tiles.
        prog, c1, c2, modes = self._silu()
        d = default_configs.default_configs()
        res = dataclasses.replace(d, name="resident-hidden", recipes=(default_configs.STREAM_RESIDENT_HIDDEN, ))
        opts = self._stream_options(prog, modes, res)
        self.assertTrue(opts)
        self.assertEqual({o.recipe for o in opts}, {"stream_resident_hidden"})
        pick = next(o for o in opts if o.configs[c2.out].mainloop == "own" and o.configs[c2.out].h_splits == 1)
        k_res = lower(prog, strategy.assemble(modes, [pick], res), configs=res).launches[0].kernel
        streamed = strategy.assemble(modes, [pick], d)
        k_str = lower(prog, dataclasses.replace(streamed, recipes={}), configs=d).launches[0].kernel
        self.assertEqual([t.name for t in k_res.tasks], [t.name for t in k_str.tasks])
        hid = {k: next(b for b in kern.buffers if b.name == "hid_smem") for k, kern in (("res", k_res), ("str", k_str))}
        h_local = 512 // pick.configs[c2.out].h_splits
        self.assertEqual(hid["res"].shape, (pick.configs[c1.out].block_m, h_local))
        self.assertEqual(hid["str"].shape, (pick.configs[c1.out].block_m, pick.configs[c1.out].block_n))
        text = k_res.render()
        self.assertIn("tlx.local_slice(hid_smem[hid_b], [0, hl * BH], [BM, BH])", text)
        link = next(x for x in k_res.links if x.startswith("link hid:"))
        self.assertIn("over [one step]", link)
        self.assertIn("last MMA of the outer item", link)

    def test_schemas_check_value_domains(self):
        d = default_configs.default_configs()
        bad = [
            lambda: dataclasses.replace(d.tiling, stream_block_h=(0, 64)),
            lambda: dataclasses.replace(d.tiling, block_n=(-128, )),
            lambda: dataclasses.replace(d.storage, stream_hidden_depth=(0, )),
            lambda: dataclasses.replace(d.storage, min_stages=4, max_stages=3),
            lambda: dataclasses.replace(d.storage, smem_headroom=-1),
            lambda: dataclasses.replace(d.decomposition, split_k=(1, 2)),
            lambda: dataclasses.replace(d.decomposition, h_splits=(0, )),
            lambda: dataclasses.replace(d.search, measured_per_unit=0),
            lambda: dataclasses.replace(d.search, sweeps=0),
            lambda: dataclasses.replace(d.scheduling, epilogue_store=("ring", "tma")),
            lambda: dataclasses.replace(d.cost, clock_hz=0.0),
            lambda: configs.MainloopChoice(configs.Mainloop.OWN, num_ctas=4),
            lambda: configs.RoleResources(0),
            lambda: dataclasses.replace(default_configs.STREAM_CONTRACTION_CHAIN, mainloops=()),
            lambda: dataclasses.replace(d, recipes=(default_configs.STREAM_CONTRACTION_CHAIN, ) * 2),
            lambda: dataclasses.replace(d, rewrites=(configs.RewriteRule("commute_row_scale"), ) * 2),
        ]
        for make in bad:
            with self.assertRaises(ValueError):
                make()
        # The SM count is a device fact, not a cost estimate.
        self.assertNotIn("num_sms", {f.name for f in dataclasses.fields(configs.CostModel)})
        # The estimate's formula is the core's: this k-step is bound by L2 -> SMEM fills.
        self.assertEqual(strategy.kstep_clk(d.cost, 128, 128, 64), (128 + 128) * 64 * 2 / d.cost.l2_bytes_per_clk)

    def test_recipe_and_strategy_consistency(self):
        prog, c1, c2, modes = self._silu()
        d = default_configs.default_configs()
        strategy.check_configs(d)
        opt = self._stream_options(prog, modes, d)[0]
        s = strategy.assemble(modes, [opt], d)
        lower(prog, s, configs=d)
        # A recipe names a streamed edge only, never with the hand-wired reference.
        with self.assertRaisesRegex(ValueError, "do not stream"):
            lower(prog, dataclasses.replace(s, modes={}, recipes={(c1.out, c2.out): opt.recipe}), configs=d)
        with self.assertRaisesRegex(ValueError, "takes no recipe"):
            lower(prog, dataclasses.replace(s, stream_impl="reference", recipes={(c1.out, c2.out): opt.recipe}))
        with self.assertRaisesRegex(ValueError, "no recipe"):
            lower(prog, dataclasses.replace(s, recipes={(c1.out, c2.out): "missing"}), configs=d)
        # A recipe realizes one mode: a SLAB recipe cannot name a STREAM edge.
        with self.assertRaisesRegex(ValueError, "realizes slab"):
            lower(prog, dataclasses.replace(s, recipes={(c1.out, c2.out): "slab_resident_chain"}), configs=d)
        # Recipe mainloop pairs bound explicit strategies too.
        tlx = configs.Mainloop.TLX_OPS_COLLAB
        only_tlx = dataclasses.replace(default_configs.STREAM_CONTRACTION_CHAIN, mainloops=((tlx, tlx), ))
        own = dataclasses.replace(s, configs={k: dataclasses.replace(v, mainloop="own") for k, v in s.configs.items()})
        with self.assertRaisesRegex(ValueError, "does not compose mainloops own/own"):
            lower(prog, own, configs=dataclasses.replace(d, recipes=(only_tlx, )))
        lower(prog, own, configs=d)

    def test_invalid_compositions_and_configs_are_rejected(self):
        d = default_configs.default_configs()
        with self.assertRaises(ValueError):
            dataclasses.replace(default_configs.SLAB_PAIR_RESIDENT_CHAIN, ctas=3)
        pair_stream = dataclasses.replace(default_configs.STREAM_CONTRACTION_CHAIN, id="stream_pair", ctas=2)
        with self.assertRaisesRegex(NotImplementedError, "CTA-pair STREAM"):
            strategy.check_configs(dataclasses.replace(d, recipes=(pair_stream, )))
        g, e = _slab_inputs()
        prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, (g, e)))
        c1, c2 = prog.contracts()
        modes = {(c1.out, c2.out): tiling.ChainMode.SLAB}
        single = Strategy({c1.out: GemmConfig(128, 128, 64, 2), c2.out: GemmConfig(128, 128, 64, 3, epi_slices=4)},
                          modes)
        # A recipe's CTA count and mode must match the strategy's.
        with self.assertRaisesRegex(ValueError, "runs on 2 CTAs"):
            lower(prog, dataclasses.replace(single, recipes={(c1.out, c2.out): "slab_pair_resident_chain"}))
        with self.assertRaisesRegex(ValueError, "realizes stream"):
            lower(prog, dataclasses.replace(single, recipes={(c1.out, c2.out): "stream_contraction_chain"}))
        # SLAB stores only Z from GEMM1's epilogue: another public value there is rejected, never dropped.
        lost = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm_float_z, (g, e)))
        l1, l2 = lost.contracts()
        for ctas, slices in ((1, 4), (2, 1)):
            s = Strategy(
                {
                    l1.out: GemmConfig(128, 128, 64, 2, num_ctas=ctas), l2.out: GemmConfig(
                        128, 128, 64, 3, epi_slices=slices, num_ctas=ctas)
                }, {(l1.out, l2.out): tiling.ChainMode.SLAB})
            with self.assertRaisesRegex(NotImplementedError, "would not be written"):
                lower(lost, s)
        smem = functools.partial(Buffer, shape=(128, 64), dtype="bf16", space=Space.SMEM)
        with self.assertRaisesRegex(ValueError, "not guarded"):
            Channel("c", (smem("x", depth=2), ), "p", "q", pieces=2, pieced=("y", )).check()
        ok = Channel("c", (smem("a", depth=4), smem("b", depth=2)), "p", "q", pieces=2, pieced=("a", ))
        ok.check()
        self.assertEqual((ok.depth, ok.slot_bytes), (2, 3 * 128 * 64 * 2))
        with self.assertRaises(NotImplementedError):
            partition.Partial("v", "ws", 2, (4, 4), combine="max")

    def test_rewrite_rules_are_configurable(self):
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, _rms_inputs()))
        d = default_configs.default_configs()
        off = dataclasses.replace(d, rewrites=(configs.RewriteRule("commute_row_scale", enabled=False), ))
        self.assertEqual([v[0] for v in strategy.variants(prog, True, off)], ["as-traced"])
        self.assertTrue(any(v[0].startswith("commute_row_scale") for v in strategy.variants(prog, True, d)))
        with self.assertRaisesRegex(ValueError, "no rewrite implements"):
            strategy.variants(prog, True, dataclasses.replace(d, rewrites=(configs.RewriteRule("fuse_everything"), )))


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestPdlChoice(unittest.TestCase):

    @staticmethod
    def _plan(pdl):
        return types.SimpleNamespace(strategy=Strategy({}, pdl=pdl), variant="v")

    def test_a_failing_flip_keeps_the_validated_plan(self):
        plan, timings, rejections = self._plan(True), [], []

        def fail():
            raise RuntimeError("out of resource: shared memory")

        self.assertIs(api.choose_pdl(plan, fail, lambda q: (0.0, "ok"), lambda q: 1.0, timings, rejections), plan)
        self.assertIn("RuntimeError: out of resource", rejections[-1][1])
        self.assertIs(
            api.choose_pdl(plan, lambda: self._plan(False), lambda q: (2.0, "mismatch"), lambda q: 1.0, timings,
                           rejections), plan)
        self.assertEqual(rejections[-1], ("[v] pdl off {}", "mismatch"))
        self.assertEqual(timings, [])

    def test_both_timings_are_recorded(self):
        plan, other, timings = self._plan(True), self._plan(False), []
        got = api.choose_pdl(plan, lambda: other, lambda q: (0.5, "ok"), lambda q: 1.0
                             if q is plan else 0.9, timings, [])
        self.assertIs(got, other)
        self.assertEqual(timings, [("[v] pdl on {}", 1.0), ("[v] pdl off {}", 0.9)])


@unittest.skipUnless(HAS_NEXT and _is_blackwell(), _WHY or "requires a Blackwell GPU")
class TestBlackwell(unittest.TestCase):

    def test_pair_slab_chain(self):
        g, e = _slab_inputs(b=6, n=200, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, (g, e)))
        c1, c2 = prog.contracts()
        s = Strategy({c1.out: GemmConfig(128, 128, 64, 3, num_ctas=2), c2.out: GemmConfig(128, 128, 64, 4, num_ctas=2)},
                     {(c1.out, c2.out): tiling.ChainMode.SLAB})
        z, y = api.build(prog, s)(g, e)
        rz, ry = transpose_bmm_bmm(g, e)
        torch.testing.assert_close(z.float(), rz.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y.float(), ry.float(), atol=2e-2, rtol=2e-2)

    def test_stream_public_row_reduction(self):
        xs = _mean_inputs("cuda")
        prog = rewrite.canonicalize(semantic.trace(mm_mean_mm, xs))
        ratio, why = api.check_outputs(
            api.build(prog, _mean_stream(prog, 1))(*xs), mm_mean_mm(*xs), api.output_tolerances(prog))
        self.assertLessEqual(ratio, 1.0, why)

    def test_unsqueezed_gemm_output(self):
        g = torch.Generator().manual_seed(7)
        xs = (torch.randn(256, 256, generator=g).bfloat16().cuda(),
              (torch.randn(256, 256, generator=g) * 256**-0.5).bfloat16().cuda())
        plan = api.compose(mm_unsqueezed, xs, per_unit=2)
        ratio, why = api.check_outputs(plan(*xs), mm_unsqueezed(*xs), [2e-2])
        self.assertLessEqual(ratio, 1.0, why)

    def test_stream_rmsnorm_commuted(self):
        x, w1, gamma, w2 = (t.cuda() for t in _rms_inputs(m=256, k=256, h=512, n=256))
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, (x, w1, gamma, w2)))
        (rw, ) = rewrite.commute_row_scale(prog)
        c1, c2 = rw.program.contracts()
        s = Strategy({c1.out: GemmConfig(128, 64, 64, 3), c2.out: GemmConfig(128, 128, 0, 2, 2)},
                     {(c1.out, c2.out): tiling.ChainMode.STREAM})
        out = api.build(rw.program, s)(x, w1, gamma, w2)
        ref = linear_rmsnorm_linear(x, w1, gamma, w2)
        torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=3e-2)

    def test_held_out_silu_chain_stream_and_materialize(self):
        inputs = _silu_inputs(device="cuda")
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, inputs))
        c1, c2 = prog.contracts()
        ref = gemm_silu_gemm(*inputs)
        for mode, cfg1, cfg2 in ((tiling.ChainMode.STREAM, GemmConfig(128, 64, 64, 3), GemmConfig(128, 128, 0, 2, 2)),
                                 (tiling.ChainMode.MATERIALIZE, GemmConfig(128, 128, 64, 3, epi_slices=2),
                                  GemmConfig(128, 128, 64, 3, epi_slices=2))):
            out = api.build(prog, Strategy({c1.out: cfg1, c2.out: cfg2}, {(c1.out, c2.out): mode}))(*inputs)
            torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    def test_derived_stream_matches_the_reference_bitwise(self):
        # Covers NT 1/2/4, A (hidden) and B ring depths, accumulator depths, H splits 1/2/4 and 2-4 n-groups.
        inputs = _silu_inputs(m=256, k=256, h=512, n=512, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, inputs))
        c1, c2 = prog.contracts()
        ref = gemm_silu_gemm(*inputs)
        cases = ((128, 1, 1, 1, (1, 1)), (128, 1, 2, 1, (2, 2)), (128, 2, 1, 2, (1, 2)), (64, 1, 4, 2, (2, 1)),
                 (128, 2, 2, 4, (2, 2)), (64, 2, 4, 4, (1, 1)))
        for ml in TestComposition._PAIRS:
            for bn, stages, nt, hs, depths in cases:
                s = TestComposition._stream(c1, c2, *ml, nt=nt, hs=hs, bn=bn, stages=stages, depths=depths)
                got = api.build(prog, s)(*inputs)
                want = api.build(prog, dataclasses.replace(s, stream_impl="reference"))(*inputs)
                torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
                self.assertTrue(torch.equal(got, want), f"{ml} bn {bn} nt {nt} h_splits {hs} depths {depths}")

    def test_resident_hidden_matches_streamed_bitwise(self):
        # A Configs-only structural change: GEMM2 accumulates the same products in the same order.
        inputs = _silu_inputs(m=256, k=256, h=512, n=512, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, inputs))
        c1, c2 = prog.contracts()
        modes = {(c1.out, c2.out): tiling.ChainMode.STREAM}
        d = default_configs.default_configs()
        res = dataclasses.replace(d, recipes=(default_configs.STREAM_RESIDENT_HIDDEN, ))
        (unit, ) = [u for u in strategy.units(prog, modes, configs=res) if len(u.names) == 2]
        ref = gemm_silu_gemm(*inputs)
        picked = [o for o in unit.options if o.configs[c2.out].n_per_program in (1, 2)][::7][:6]
        for o in picked:
            s = strategy.assemble(modes, [o], res)
            got = api.build(prog, s, configs=res)(*inputs)
            want = api.build(prog, dataclasses.replace(s, recipes={}), configs=d)(*inputs)
            torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
            self.assertTrue(torch.equal(got, want), f"{o}")

    def test_derived_stream_row_statistics_and_public_hidden(self):
        x, w1, gamma, w2 = (t.cuda() for t in _rms_inputs(m=256, k=256, h=512, n=512))
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, (x, w1, gamma, w2)))
        (rw, ) = rewrite.commute_row_scale(prog)
        c1, c2 = rw.program.contracts()
        ref = linear_rmsnorm_linear(x, w1, gamma, w2)
        for ml in TestComposition._PAIRS:
            for hs in (1, 2):
                s = TestComposition._stream(c1, c2, *ml, nt=1, hs=hs)
                got = api.build(rw.program, s)(x, w1, gamma, w2)
                want = api.build(rw.program, dataclasses.replace(s, stream_impl="reference"))(x, w1, gamma, w2)
                torch.testing.assert_close(got.float(), ref.float(), atol=3e-2, rtol=3e-2)
                self.assertTrue(torch.equal(got, want), f"rmsnorm {ml} h_splits {hs}")
        inputs = _chain_inputs(256, 512, 256, 512, device="cuda")
        hidden_prog = rewrite.canonicalize(semantic.trace(_chain_with_hidden, inputs))
        c1, c2 = hidden_prog.contracts()
        for ml in TestComposition._PAIRS:
            s = TestComposition._stream(c1, c2, *ml, nt=2)
            got = api.build(hidden_prog, s)(*inputs)
            want = api.build(hidden_prog, dataclasses.replace(s, stream_impl="reference"))(*inputs)
            for g, w_, e in zip(got, want, _chain_with_hidden(*inputs)):
                torch.testing.assert_close(g.float(), e.float(), atol=2e-2, rtol=2e-2)
                self.assertTrue(torch.equal(g, w_), f"public hidden {ml}")

    def test_configs_only_search(self):
        # The search explores a STREAM space changed only through Configs, and the plan records them.
        inputs = _silu_inputs(m=256, k=256, h=512, n=512, device="cuda")
        d = default_configs.default_configs()
        exp = dataclasses.replace(d, name="hidden3", storage=dataclasses.replace(d.storage, stream_hidden_depth=(3, )),
                                  search=dataclasses.replace(d.search, measured_per_unit=2, sweeps=1))
        plan = api.compose(gemm_silu_gemm, inputs, configs=exp)
        self.assertIs(plan.configs, exp)
        self.assertTrue(any("hidden depth 2/3" in label or "hidden depth 1/3" in label for label, _ in plan.timings))
        self.assertFalse(any("hidden depth 2/2" in label or "hidden depth 1/1" in label for label, _ in plan.timings))
        self.assertIn("configs hidden3", plan.describe())
        ratio, why = api.check_outputs(plan(*inputs), [gemm_silu_gemm(*inputs)], api.output_tolerances(plan.program))
        self.assertLessEqual(ratio, 1.0, why)

    def test_stream_gemm2_on_tlx_ops_role_matches_its_own_mainloop(self):
        # Same k order and pieces: the tlx.ops MMA role must reproduce the re-emitted GEMM2 bit for bit.
        inputs = _silu_inputs(m=256, k=256, h=512, n=512, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(gemm_silu_gemm, inputs))
        c1, c2 = prog.contracts()
        ref = gemm_silu_gemm(*inputs)
        for bn, stages, nt, hs in ((128, 1, 2, 1), (128, 2, 1, 2), (64, 1, 4, 2), (128, 2, 2, 4)):
            outs = []
            for ml in ("tlx_ops_collab", "own"):
                cfg2 = GemmConfig(128, bn, 0, stages * (nt if ml == "own" else 1), nt, h_splits=hs, mainloop=ml)
                s = Strategy({c1.out: GemmConfig(128, 64, 64, 3, mainloop="tlx_ops_collab"), c2.out: cfg2},
                             {(c1.out, c2.out): tiling.ChainMode.STREAM}, acc1_depth=2, hidden_depth=2)
                outs.append(api.build(prog, s)(*inputs))
            torch.testing.assert_close(outs[0].float(), ref.float(), atol=2e-2, rtol=2e-2)
            self.assertTrue(torch.equal(outs[0], outs[1]), f"bn {bn} nt {nt} h_splits {hs}")

    def test_layernorm_chain_deferred_epilogues(self):
        # n = 384 pads the resident row to 512: predicated loads, reductions and stores.
        inputs = _ln_inputs(m=512, k=512, h=256, n=384, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, inputs))
        c1, c2 = prog.contracts()
        refs = linear_layernorm_linear_layernorm(*inputs)
        for cfg in (RowConfig("resident"), RowConfig("chunked"), RowConfig("chunked", 2, 128, 4, 2)):
            s = Strategy({c1.out: GemmConfig(128, 128, 64, 3), c2.out: GemmConfig(128, 128, 64, 3, epi_slices=2)},
                         rows={c1.out: cfg, c2.out: cfg})
            for out, ref in zip(api.build(prog, s)(*inputs), refs):
                torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=3e-2)

    def _rewrite_ratios(self, fn, inputs, rewrite_fn, strategy_fn=None, tol=None):
        """check_outputs ratios of the traced program and of its rewrite, both against eager.

        ``strategy_fn(program, rewritten)`` picks each plan's strategy (default: MATERIALIZE everywhere).
        """
        strategy_fn = strategy_fn or (lambda p, rewritten: self._materialize(p))
        prog = rewrite.canonicalize(semantic.trace(fn, inputs))
        refs = fn(*inputs)
        tols = api.output_tolerances(prog) if tol is None else [tol] * len(prog.outputs)
        (rw, ) = rewrite_fn(prog)
        return [
            api.check_outputs(api.build(p, strategy_fn(p, i == 1))(*inputs), refs, tols)[0]
            for i, p in enumerate((prog, rw.program))
        ]

    def _materialize(self, p):
        return Strategy({c.out: GemmConfig(128, 128, 64, 3) for c in p.contracts()})

    def _families(self, base, weight):
        """Adversarial inputs for norm chains: seeds, near-constant and zero-variance rows (through the weight
        that feeds the norm), input magnitudes, outliers."""
        g = torch.Generator().manual_seed(11)
        out = {f"seed{i}": base(i) for i in range(3)}
        xs = base(0)
        xs[weight] = (xs[weight].float() * 1e-3 + 1.0).to(xs[weight].dtype)
        out["near_constant"] = xs
        xs = base(0)
        xs[weight] = torch.full_like(xs[weight], 0.05)
        out["zero_variance"] = xs
        for scale in (1e-2, 1e2):
            xs = base(0)
            xs[0] = (xs[0].float() * scale).to(xs[0].dtype)
            out[f"x*{scale}"] = xs
        xs = base(0)
        xs[0].view(-1)[torch.randint(0, xs[0].numel(), (8, ), generator=g)] = 50.0
        out["outliers"] = xs
        return out

    @staticmethod
    def _resampled(inputs, seed, dtype):
        g = torch.Generator().manual_seed(seed)
        return [(t.float() if seed == 0 else torch.randn(t.shape, generator=g) * t.float().std() +
                 t.float().mean()).to(dtype).cuda() for t in inputs]

    def test_one_pass_moments_on_16bit_rows(self):
        # x is an upcast 16-bit value: its rounding bounds mean^2 / var, so the uncentered form stays within
        # the outputs' tolerance on every family (it does degrade on near-constant rows).
        for dtype, fn in ((torch.bfloat16, linear_layernorm_linear_layernorm),
                          (torch.float16, fp16_linear_layernorm_linear_layernorm)):
            for name, xs in self._families(lambda i, d=dtype: self._resampled(_ln_inputs(), i, d), 1).items():
                traced, uncentered = self._rewrite_ratios(fn, xs, rewrite.uncenter_second_moment)
                self.assertLessEqual(traced, 1.0, f"{dtype} {name}")
                self.assertLessEqual(uncentered, 1.0, f"{dtype} {name}")

    def test_one_pass_moments_cancel_on_fp32_rows(self):
        # fp32 rows with |mean| >> std: the uncentered variance cancels; only the accuracy gate stops it.
        # (Judged at 2e-2: at fp32's own 1e-4 even the centered form's mean error shows at this conditioning.)
        g = torch.Generator().manual_seed(5)
        x = (1e3 + 0.1 * torch.randn(256, 1024, generator=g)).cuda()
        w, b = (1 + 0.1 * torch.randn(1024, generator=g)).cuda(), (0.1 * torch.randn(1024, generator=g)).cuda()
        forced = functools.partial(rewrite.uncenter_second_moment, require_rounded_source=False)
        traced, uncentered = self._rewrite_ratios(fp32_layer_norm, (x, w, b), forced, tol=2e-2)
        self.assertLessEqual(traced, 1.0)
        self.assertGreater(uncentered, 1.0)
        # So it is not offered on rows that no 16-bit rounding bounds.
        self.assertEqual(
            rewrite.uncenter_second_moment(rewrite.canonicalize(semantic.trace(fp32_layer_norm, (x, w, b)))), [])

    def test_row_scale_commute_on_16bit_families(self):
        # Moving rstd past GEMM2 moves one 16-bit rounding: a bounded, distribution-independent error.
        def stream(p, rewritten):
            if not rewritten:
                return self._materialize(p)
            c1, c2 = p.contracts()
            return Strategy({c1.out: GemmConfig(128, 64, 64, 3), c2.out: GemmConfig(128, 128, 0, 2, 2)},
                            {(c1.out, c2.out): tiling.ChainMode.STREAM})

        for name, xs in self._families(lambda i: self._resampled(_rms_inputs(), i, torch.bfloat16), 1).items():
            traced, commuted = self._rewrite_ratios(linear_rmsnorm_linear, xs, rewrite.commute_row_scale, stream)
            self.assertLessEqual(traced, 1.0, name)
            self.assertLessEqual(commuted, 1.0, name)

    def test_large_row_mean_is_ill_conditioned_for_any_plan(self):
        # A GEMM output with a large row mean rounds to bf16 at a ulp near the row's spread; one ulp of
        # accumulation-order difference becomes an O(1) error after LayerNorm. Every plan that is not bit-exact
        # with eager fails the tolerance, with or without the rewrite: a limit of tolerance-based validation.
        xs = self._resampled(_ln_inputs(), 0, torch.bfloat16)
        xs[1] = (xs[1].float() + 10.0).bfloat16()
        traced, uncentered = self._rewrite_ratios(linear_layernorm_linear_layernorm, xs, rewrite.uncenter_second_moment)
        self.assertGreater(traced, 1.0)
        self.assertAlmostEqual(traced, uncentered, delta=0.05 * traced)

    def test_eight_warp_epilogue_matches_four_bitwise(self):
        g = torch.Generator().manual_seed(11)
        xs = tuple(t.bfloat16().cuda()
                   for t in (torch.randn(256, 256, generator=g), torch.randn(256, 512, generator=g) * 256**-0.5,
                             torch.randn(256, 512, generator=g)))
        prog = rewrite.canonicalize(semantic.trace(gelu_grad_gemm, xs))
        (c, ) = prog.contracts()
        for mainloop in ("own", "tlx_ops_collab"):
            outs = []
            for warps in (4, 8):
                plan = api.build(prog,
                                 Strategy({c.out: GemmConfig(128, 128, 64, 3, mainloop=mainloop, epi_warps=warps)}))
                self.assertEqual(plan.lowered.launches[-1].kernel.num_warps, warps)
                outs.append(plan(*xs))
            ratio, why = api.check_outputs(outs[1], gelu_grad_gemm(*xs), api.output_tolerances(prog))
            self.assertLessEqual(ratio, 1.0, f"{mainloop}: {why}")
            torch.testing.assert_close(outs[0], outs[1], atol=0, rtol=0)

    def test_partitioned_column_sums(self):
        # 192 rows take no whole-tile partition: the row-kernel fallback.
        for m in (4096, 384, 192):
            inputs = _bias_grad_inputs(m, device="cuda")
            prog = rewrite.canonicalize(semantic.trace(bias_grad_and_linear, inputs))
            (c, ) = prog.contracts()
            refs, tols = bias_grad_and_linear(*inputs), api.output_tolerances(prog)
            ratio, why = api.check_outputs(
                api.build(prog, Strategy({c.out: GemmConfig(64, 128, 64, 3)}))(*inputs), refs, tols)
            self.assertLessEqual(ratio, 1.0, f"m={m}: {why}")

    def test_operand_riding_an_epilogue(self):
        inputs = _gelu_dw_inputs(device="cuda")
        prog = rewrite.canonicalize(semantic.trace(gelu_grad_and_dw, inputs))
        refs, tols = gelu_grad_and_dw(*inputs), api.output_tolerances(prog)
        for ml in ("own", "tlx_ops_collab"):
            s = Strategy({c.out: GemmConfig(128, 128, 64, 3, epi_slices=2, mainloop=ml) for c in prog.contracts()})
            ratio, why = api.check_outputs(api.build(prog, s)(*inputs), refs, tols)
            self.assertLessEqual(ratio, 1.0, f"{ml}: {why}")

    def test_sum_of_contractions(self):
        inputs = _sum_inputs(device="cuda")
        prog = rewrite.canonicalize(semantic.trace(three_linear_sum, inputs))
        out = api.build(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3) for c in prog.contracts()}))(*inputs)
        torch.testing.assert_close(out.float(), _reference(three_linear_sum, inputs).float(), atol=2e-2, rtol=2e-2)

    def test_split_k_then_layernorm(self):
        inputs = _ln_inputs(m=256, k=1024, h=256, n=384, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, inputs))
        c1, c2 = prog.contracts()
        refs, tols = linear_layernorm_linear_layernorm(*inputs), api.output_tolerances(prog)
        for splits, rows in ((2, RowConfig()), (4, RowConfig()), (4, RowConfig("chunked", 1, 128, 4))):
            s = Strategy(
                {
                    c1.out: GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=splits,
                                       prefetch_epilogue=False), c2.out: GemmConfig(128, 128, 64, 3)
                }, rows={c1.out: rows})
            ratio, why = api.check_outputs(api.build(prog, s)(*inputs), refs, tols)
            self.assertLessEqual(ratio, 1.0, f"split {splits} {rows}: {why}")

    def test_split_k_layernorm_with_inductor_rows(self):
        inputs = _ln_inputs(m=512, k=2048, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm_linear_layernorm, inputs))
        c1, c2 = prog.contracts()
        s = Strategy({
            c1.out: GemmConfig(128, 128, 64, 3, mainloop="tlx_ops_collab", split_k=4, prefetch_epilogue=False), c2.out:
            GemmConfig(128, 128, 64, 3)
        })
        ref = _reference(linear_layernorm_linear_layernorm, inputs)
        gen = api.build(prog, s)(*inputs)
        ind = api.build(prog, dataclasses.replace(s, rows={c.out: RowConfig("inductor")
                                                           for c in (c1, c2)}),
                        configs=_rows_configs("inductor"))(*inputs)
        self.assertLessEqual(api.max_relative_error(ind, ref), 2e-2)
        self.assertLessEqual(api.max_relative_error(ind, gen), 2e-2)

    def test_row_epilogue_layernorm(self):
        inputs = _gemm_norm_inputs(device="cuda")
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm, inputs))
        (c, ) = prog.contracts()
        refs, tols = linear_layernorm(*inputs), api.output_tolerances(prog)
        for cfg in (GemmConfig(128, 256, 64, 2, epi_slices=4, row_epilogue=True),
                    GemmConfig(128, 256, 64, 2, epi_slices=2, row_epilogue=True, epilogue_store="desc"),
                    GemmConfig(128, 256, 64, 2, epi_slices=4, mainloop="tlx_ops_collab", row_epilogue=True)):
            plan = api.build(prog, Strategy({c.out: cfg}))
            self.assertEqual(len(plan.lowered.launches), 1)
            ratio, why = api.check_outputs(plan(*inputs), refs, tols)
            self.assertLessEqual(ratio, 1.0, f"{cfg}: {why}")

    def test_prologue_rmsnorm_then_linear(self):
        g = torch.Generator().manual_seed(3)
        inputs = tuple(t.cuda() for t in (torch.randn(512, 512, generator=g).bfloat16(),
                                          (1 + 0.1 * torch.randn(512, generator=g)).bfloat16(),
                                          (torch.randn(384, 512, generator=g) * 512**-0.5).bfloat16()))
        plan = api.compose(rmsnorm_linear, inputs, per_unit=2)
        ratio, why = api.check_outputs(plan(*inputs), rmsnorm_linear(*inputs), [2e-2, 2e-2])
        self.assertLessEqual(ratio, 1.0, why)

    def test_stream_h_split_with_several_n_groups(self):
        # Four n-groups per row block recompute the same row-statistic partial; n-group 0 alone writes its slot.
        x, w1, gamma, w2 = (t.cuda() for t in _rms_inputs(m=256, k=256, h=512, n=512))
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, (x, w1, gamma, w2)))
        (rw, ) = rewrite.commute_row_scale(prog)
        c1, c2 = rw.program.contracts()
        s = Strategy({c1.out: GemmConfig(128, 64, 64, 3), c2.out: GemmConfig(128, 128, 0, 2, 1, h_splits=2)},
                     {(c1.out, c2.out): tiling.ChainMode.STREAM})
        plan = api.build(rw.program, s)
        self.assertEqual(plan.lowered.launches[0].kernel.constexprs["N_GROUPS"], 4)
        body = plan.lowered.launches[0].kernel.render()
        self.assertRegex(body, r"if col_tile0 == 0:\s*\n\s*tl\.store\(red_")
        self.assertNotIn("_persistent", plan.source)
        ref = linear_rmsnorm_linear(x, w1, gamma, w2)
        for _ in range(3):
            torch.testing.assert_close(plan(x, w1, gamma, w2).float(), ref.float(), atol=3e-2, rtol=3e-2)

    def test_stream_rmsnorm_h_split(self):
        # H split across programs: fp32 partials of GEMM2 and of sum(h^2) are combined by a second kernel.
        x, w1, gamma, w2 = (t.cuda() for t in _rms_inputs(m=256, k=256, h=512, n=256))
        prog = rewrite.canonicalize(semantic.trace(linear_rmsnorm_linear, (x, w1, gamma, w2)))
        (rw, ) = rewrite.commute_row_scale(prog)
        c1, c2 = rw.program.contracts()
        ref = linear_rmsnorm_linear(x, w1, gamma, w2)
        for splits, mainloop in ((2, "own"), (4, "own"), (2, "tlx_ops_collab"), (1, "tlx_ops_collab")):
            s = Strategy(
                {
                    c1.out: GemmConfig(128, 64, 64, 3, mainloop=mainloop), c2.out: GemmConfig(
                        128, 128, 0, 2, 2, h_splits=splits)
                }, {(c1.out, c2.out): tiling.ChainMode.STREAM})
            plan = api.build(rw.program, s)
            self.assertEqual(len(plan.lowered.launches), 2 if splits > 1 else 1)
            if mainloop != "own":
                self.assertIn("_process_tile_mma_inner", plan.source)
            torch.testing.assert_close(plan(x, w1, gamma, w2).float(), ref.float(), atol=3e-2, rtol=3e-2)

    def test_slab_chain(self):
        g, e = _slab_inputs(device="cuda")
        prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, (g, e)))
        c1, c2 = prog.contracts()
        s = Strategy({c1.out: GemmConfig(128, 128, 64, 2), c2.out: GemmConfig(128, 128, 64, 3, epi_slices=4)},
                     {(c1.out, c2.out): tiling.ChainMode.SLAB})
        z, y = api.build(prog, s)(g, e)
        rz, ry = transpose_bmm_bmm(g, e)
        torch.testing.assert_close(z.float(), rz.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y.float(), ry.float(), atol=2e-2, rtol=2e-2)

    def test_derived_slab_matches_the_reference_bitwise(self):
        # Row groups 1/2/4, spread over each shape's own SLAB space (ring depths, k steps, accumulators, slices).
        for b, n, d, k in ((4, 200, 256, 96), (8, 512, 128, 64), (2, 256, 512, 64)):
            g, e = _slab_inputs(b, n, d, k, device="cuda")
            prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, (g, e)))
            c1, c2 = prog.contracts()
            opts = [o for o in strategy._slab_configs(prog, c1, c2, strategy.BLACKWELL_LIMITS) if o[0].num_ctas == 1]
            self.assertTrue(opts)
            for cfg1, cfg2, _ in opts[::max(1, len(opts) // 4)]:
                s = Strategy({c1.out: cfg1, c2.out: cfg2}, {(c1.out, c2.out): tiling.ChainMode.SLAB},
                             slab_impl="derived")
                got = api.build(prog, s)(g, e)
                want = api.build(prog, dataclasses.replace(s, slab_impl="reference"))(g, e)
                for x, y, r in zip(got, want, transpose_bmm_bmm(g, e)):
                    torch.testing.assert_close(x.float(), r.float(), atol=2e-2, rtol=2e-2)
                    self.assertTrue(torch.equal(x, y), f"{(b, n, d, k)} {cfg1} {cfg2}")

    def test_slab_gemm2_on_tlx_ops_role_reads_the_resident_z(self):
        # tlx.ops' _process_tile_mma_inner with B_VIEW: the ring carries A2, B is the resident Z, one step at a time.
        d = default_configs.default_configs()
        cfgs = dataclasses.replace(d, recipes=(default_configs.SLAB_RESIDENT_TLX_OPS, ))
        for b, n, m1, k in ((4, 200, 256, 96), (8, 512, 128, 64)):
            g, e = _slab_inputs(b, n, m1, k, device="cuda")
            prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, (g, e)))
            c1, c2 = prog.contracts()
            opts = [o for o in strategy._slab_configs(prog, c1, c2, strategy.BLACKWELL_LIMITS, cfgs) if o[2]]
            for cfg1, cfg2, rid in opts[::max(1, len(opts) // 3)]:
                s = Strategy({c1.out: cfg1, c2.out: cfg2}, {(c1.out, c2.out): tiling.ChainMode.SLAB},
                             recipes={(c1.out, c2.out): rid})
                plan = api.build(prog, s, configs=cfgs)
                self.assertIn("B_VIEW=", plan.source)
                own = dataclasses.replace(s, configs={c1.out: cfg1, c2.out: dataclasses.replace(cfg2, mainloop="own")},
                                          recipes={})
                for x, y in zip(plan(g, e), api.build(prog, own)(g, e)):
                    self.assertTrue(torch.equal(x, y), f"{(b, n, m1, k)} {cfg2}")

    def test_derived_pair_slab_matches_the_reference_bitwise(self):
        # CTA pairs: cluster-scope rings and resident Z, leader-issued pair MMAs, the DSMEM exchange of Z.
        for b, n, k in ((4, 200, 96), (9, 384, 128), (3, 512, 64)):
            g, e = _slab_inputs(b, n, 256, k, device="cuda")
            prog = rewrite.canonicalize(semantic.trace(transpose_bmm_bmm, (g, e)))
            c1, c2 = prog.contracts()
            opts = [o for o in strategy._slab_configs(prog, c1, c2, strategy.BLACKWELL_LIMITS) if o[0].num_ctas == 2]
            self.assertTrue(opts)
            for cfg1, cfg2, rid in opts[::max(1, len(opts) // 3)]:
                s = Strategy({c1.out: cfg1, c2.out: cfg2}, {(c1.out, c2.out): tiling.ChainMode.SLAB},
                             recipes={(c1.out, c2.out): rid}, pair_slab_impl="derived")
                got = api.build(prog, s)(g, e)
                want = api.build(prog, dataclasses.replace(s, pair_slab_impl="reference"))(g, e)
                for x, y, r in zip(got, want, transpose_bmm_bmm(g, e)):
                    torch.testing.assert_close(x.float(), r.float(), atol=2e-2, rtol=2e-2)
                    self.assertTrue(torch.equal(x, y), f"{(b, n, k)} {cfg1} {cfg2}")

    def _check(self, shape, mode, cfg1, cfg2):
        inputs = _chain_inputs(*shape, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(two_linear_addcmul, inputs))
        c1, c2 = prog.contracts()
        composed = api.build(prog, Strategy({c1.out: cfg1, c2.out: cfg2}, {(c1.out, c2.out): mode}))
        out = composed(*inputs)
        ref = _reference(two_linear_addcmul, inputs)
        torch.testing.assert_close(out.float(), ref.float(), atol=2e-2, rtol=2e-2)

    def test_equal_extent_axes_on_gpu(self):
        g = torch.Generator().manual_seed(5)
        x = torch.randn(256, 128, generator=g).bfloat16().cuda()
        w = (torch.randn(128, 128, generator=g) * 128**-0.5).bfloat16().cuda()
        prog = rewrite.canonicalize(semantic.trace(gated_square, (x, w)))
        (c, ) = prog.contracts()
        plan = api.build(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3)}))
        torch.testing.assert_close(plan(x, w).float(), gated_square(x.float(), w.float()), atol=2e-2, rtol=2e-2)
        x = torch.randn(256, 512, generator=g).bfloat16().cuda() * 512**-0.25
        prog = rewrite.canonicalize(semantic.trace(gram, (x, )))
        (c, ) = prog.contracts()
        plan = api.build(prog, Strategy({c.out: GemmConfig(128, 128, 64, 3)}))
        torch.testing.assert_close(plan(x).float(), gram(x.float()), atol=2e-2, rtol=2e-2)

    def test_nn_functional_layernorm_plan(self):
        g = torch.Generator().manual_seed(7)
        m, k, n = 1024, 512, 256
        inputs = [
            t.cuda()
            for t in (torch.randn(m, k, generator=g).bfloat16(), (torch.randn(n, k, generator=g) * k**-0.5).bfloat16(),
                      torch.randn(n, generator=g).bfloat16(), torch.randn(n, generator=g).bfloat16(),
                      torch.randn(n, generator=g).bfloat16())
        ]
        prog = rewrite.canonicalize(semantic.trace(nn_linear_layernorm, inputs))
        (cand, *_) = strategy.candidates(prog, per_unit=1)
        plan = api.build(prog, cand.strategy)
        torch.testing.assert_close(plan(*inputs).float(), nn_linear_layernorm(*inputs).float(), atol=3e-2, rtol=3e-2)

    def test_launcher_rejects_untraced_shape(self):
        inputs = _chain_inputs(256, 512, 256, 512, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(two_linear_addcmul, inputs))
        c1, c2 = prog.contracts()
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2)
        plan = api.build(prog, Strategy({c1.out: cfg, c2.out: cfg}, {(c1.out, c2.out): tiling.ChainMode.MATERIALIZE}))
        bad = list(inputs)
        bad[0] = bad[0][:128]
        with self.assertRaises(ValueError):
            plan(*bad)
        with self.assertRaises(ValueError):
            plan(*[t.float() if i == 0 else t for i, t in enumerate(inputs)])

    def test_stream_public_hidden_stored_once(self):
        # hidden is also returned; with two n-groups every group recomputes it, and only group 0 may store it.
        def chain_with_hidden(x, w1, b1, w2, b2, residual):
            hidden = _linear(x, w1, b1)
            projected = _linear(hidden, w2, b2)
            mixed = aten.mul.Tensor(aten._to_copy.default(residual, dtype=torch.float32),
                                    aten._to_copy.default(projected, dtype=torch.float32))
            out = aten.add.Tensor(aten._to_copy.default(x, dtype=torch.float32), mixed)
            return hidden, aten._to_copy.default(out, dtype=torch.bfloat16)

        inputs = _chain_inputs(256, 512, 256, 512, device="cuda")
        prog = rewrite.canonicalize(semantic.trace(chain_with_hidden, inputs))
        c1, c2 = prog.contracts()
        s = Strategy({c1.out: GemmConfig(64, 64, 128, 2), c2.out: GemmConfig(64, 128, 0, 2, 2)},
                     {(c1.out, c2.out): tiling.ChainMode.STREAM})
        plan = api.build(prog, s)
        self.assertIn("if col_tile0 == 0:", plan.source)
        for got, want in zip(plan(*inputs), chain_with_hidden(*inputs)):
            torch.testing.assert_close(got.float(), want.float(), atol=2e-2, rtol=2e-2)

    def test_compile_graph_accuracy_gated_rewrite(self):
        inputs = tuple(t.cuda() for t in _rms_inputs(m=256, k=256, h=512, n=256))
        plan = api.compose(linear_rmsnorm_linear, inputs, per_unit=2, allow_sampled_rewrites=True)
        # As traced, only MATERIALIZE plus a row kernel is legal; the rewrite unlocks STREAM. Both compete.
        variants = {label.split("]")[0] + "]" for label, _ in plan.timings}
        self.assertIn("[as-traced]", variants)
        self.assertTrue(any(v.startswith("[commute_row_scale") for v in variants))
        self.assertLessEqual(api.max_relative_error(plan(*inputs), (linear_rmsnorm_linear(*inputs), )), 2e-2)
        self.assertIn("edge", plan.describe())

    def test_materialize_small(self):
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2)
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_materialize_no_prefetch_pointer_epilogue(self):
        cfg = GemmConfig(128, 64, 64, 3, prefetch_epilogue=False)
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_tlx_ops_mainloop(self):
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, mainloop="tlx_ops")
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_tlx_ops_pair_mma_padded_rows(self):
        # 384 rows = 3 tiles of 128: the CTA pair pads to 4, TMA clips the extra rows.
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, mainloop="tlx_ops", num_ctas=2)
        self._check((384, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_tlx_ops_pair_mma_64_rows_aliased_epilogue(self):
        # 64-row pair MMA (cta_group::2, M=128 over two CTAs), one epilogue slice; one tile per CTA, so the
        # output staging aliases the A ring (BK == BN).
        cfg = GemmConfig(64, 128, 128, 6, epi_slices=1, mainloop="tlx_ops", num_ctas=2)
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, GemmConfig(128, 128, 64, 3, epi_slices=2))

    def test_collab_mainloop_single_cta(self):
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, mainloop="tlx_ops_collab")
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_collab_mainloop_pair_128_rows_padded(self):
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, mainloop="tlx_ops_collab", num_ctas=2)
        self._check((384, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_collab_mainloop_pair_64_rows_aliased(self):
        cfg = GemmConfig(64, 128, 128, 6, epi_slices=1, mainloop="tlx_ops_collab", num_ctas=2)
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, GemmConfig(128, 128, 64, 3, epi_slices=2))

    def test_descriptor_store_epilogue(self):
        cfg = GemmConfig(128, 256, 64, 3, epi_slices=4, mainloop="tlx_ops_collab", num_ctas=2, epilogue_store="desc")
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, GemmConfig(128, 128, 64, 3, epi_slices=2), cfg)

    def test_two_producers_group32_maxnreg(self):
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, producers=2, group_m=32, maxnreg=96)
        self._check((256, 512, 256, 512), tiling.ChainMode.MATERIALIZE, cfg, cfg)

    def test_stream_small(self):
        self._check((256, 512, 256, 512), tiling.ChainMode.STREAM, GemmConfig(64, 64, 128, 2),
                    GemmConfig(64, 128, 0, 2, 2))

    def test_stream_remainder_free_large(self):
        self._check((1152, 1280, 1024, 1280), tiling.ChainMode.STREAM, GemmConfig(64, 64, 128, 2),
                    GemmConfig(64, 128, 0, 2, 2))


# ---------------------------------------------------------------------------
# Block-scaled (MXFP8) contractions on tlx.ops' MXFP8 roles.


def _quantize_mx(x):
    """E4M3 data and E8M0 scales (one per 32 values along the last dim), the scales in the blocked layout."""
    rows, k = x.shape
    g = x.float().reshape(rows, k // 32, 32)
    e = (torch.floor(torch.log2(g.abs().amax(-1).clamp_min(2.0**-127))) - 8).clamp(-127, 127)
    q = (g / torch.exp2(e)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(rows, k)
    rp, kp = -(-rows // 128) * 128, -(-(k // 32) // 4) * 4
    pad = torch.full((rp, kp), 127, dtype=torch.uint8, device=x.device)
    pad[:rows, :k // 32] = (e + 127).to(torch.uint8)
    blocked = pad.view(rp // 128, 4, 32, kp // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
    return q, blocked.view(torch.float8_e8m0fnu)


def _mx_inputs(m, n, k, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(m, k, generator=g).bfloat16()
    b = (torch.randn(n, k, generator=g) * k**-0.5).bfloat16()
    aq, sa = _quantize_mx(a)
    bq, sb = _quantize_mx(b)
    return [t.to(device) for t in (aq, bq, sa, sb)], a.to(device)


def mx_mm(aq, bq, sa, sb):
    return torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.bfloat16)


def mx_bias(aq, bq, sa, sb, bias):
    return (torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.float32) + bias.float()).to(torch.bfloat16)


def mx_se_block(aq, bq, sa, sb, x):
    s = torch.sigmoid(torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.float32))
    return (2.0 * x.float() * s).to(torch.bfloat16), s.to(torch.bfloat16)


def mx_bf16_gates(aq, bq, sa, sb):
    y = torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.bfloat16)
    return torch.sigmoid(y), torch.nn.functional.silu(y)


def mx_wide_silu(aq, bq, sa, sb):
    """silu over about [-56, 40]: the tanh form's gate cancels for large negative inputs."""
    z = 16.0 * torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.float32) - 8.0
    return torch.nn.functional.silu(z), z


def mx_layernorm(aq, bq, sa, sb, w, b):
    """MXFP8 LayerNorm: one-pass variance over the fp32 accumulator; mean and rstd are [M] outputs."""
    y = torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.float32)
    mean = y.mean(-1)
    rstd = torch.rsqrt((y * y).mean(-1) - mean * mean + 1e-5)
    out = (y - mean.unsqueeze(-1)) * rstd.unsqueeze(-1) * w.float() + b.float()
    return out.to(torch.bfloat16), mean, rstd


def mx_rmsnorm(aq, bq, sa, sb):
    y = torch._scaled_mm(aq, bq.t(), sa, sb, out_dtype=torch.float32)
    return (y * torch.rsqrt((y * y).mean(-1, keepdim=True) + 1e-5)).to(torch.bfloat16)


def _norm_affine(n, device="cpu"):
    g = torch.Generator().manual_seed(1)
    return [(1.0 + 0.1 * torch.randn(n, generator=g)).bfloat16().to(device),
            (0.1 * torch.randn(n, generator=g)).bfloat16().to(device)]


def _collab(**kw):
    return GemmConfig(
        **{"block_m": 128, "block_n": 128, "block_k": 128, "stages": 3, "mainloop": "tlx_ops_collab", **kw})


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestScaledContraction(unittest.TestCase):
    """Scale indexing, the frontend contract, eligibility and role reuse, on CPU."""

    def test_unblocked_scales_follow_the_atom_byte_map(self):
        rows, k = 200, 512
        kc = k // 32
        natural = torch.randint(0, 255, (rows, kc), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
        rp, kp = 256, kc
        blocked = torch.full((rp * kp, ), 127, dtype=torch.uint8)
        for r in range(rows):
            for c in range(kc):
                atom = (r // 128) * (kp // 4) + c // 4
                blocked[atom * 512 + (r % 32) * 16 + (r % 128 // 32) * 4 + c % 4] = natural[r, c]
        got = semantic.mx_unblock_scales(blocked.view(torch.float8_e8m0fnu), rows, k)
        self.assertTrue(torch.equal(got.view(torch.uint8), natural))

    def test_scaled_mm_traces_to_a_scaled_contract(self):
        xs, _ = _mx_inputs(256, 384, 512)
        prog = semantic.trace(mx_mm, xs)
        (c, ) = prog.contracts()
        self.assertEqual(c.scales, ("sa", "sb"))
        self.assertEqual(c.scale_format, semantic.MX_E4M3_E8M0_32_BLOCKED)
        self.assertEqual(prog.values[c.out].dtype, torch.float32)
        self.assertEqual([(op.fn, op.dtype) for op in prog.ops[1:]], [("cast", torch.bfloat16)])
        # The bias is added in fp32 before the one rounding.
        bias = torch.randn(384).bfloat16()
        prog = rewrite.canonicalize(semantic.trace(mx_bias, xs + [bias]))
        self.assertEqual([op.fn for op in prog.ops[1:]], ["cast", "add", "cast"])

    def test_interpreter_decodes_each_block(self):
        xs, a = _mx_inputs(200, 256, 256)
        aq, bq, sa, sb = xs

        def decode(q, s):
            rows, k = q.shape
            out = torch.empty(rows, k)
            nat = semantic.mx_unblock_scales(s, rows, k).float()
            for j in range(k // 32):
                out[:, j * 32:(j + 1) * 32] = q[:, j * 32:(j + 1) * 32].float() * nat[:, j:j + 1]
            return out

        prog = semantic.trace(mx_mm, xs)
        (got, ) = semantic.evaluate(prog, xs)
        ref = (decode(aq, sa) @ decode(bq, sb).t()).bfloat16()
        self.assertTrue(torch.equal(got, ref))
        # Quantization error against the bf16 operands stays small.
        self.assertLess(((ref.float() - a.float() @ (decode(bq, sb)).t()).abs().max() / ref.float().abs().max()).item(),
                        0.1)

    def test_unmodeled_scaled_mm_recipes_are_rejected(self):
        xs, _ = _mx_inputs(256, 256, 256)
        aq, bq, sa, sb = xs
        cases = [
            ("E4M3 operands only", lambda: semantic.trace(mx_mm, [aq.to(torch.float8_e5m2), bq, sa, sb])),
            ("E8M0 block scales only", lambda: semantic.trace(
                mx_mm, [aq, bq, torch.ones((), dtype=torch.float32),
                        torch.ones((), dtype=torch.float32)])),
            ("use_fast_accum", lambda: semantic.trace(
                lambda a, b, x, y: torch._scaled_mm(a, b.t(), x, y, out_dtype=torch.bfloat16, use_fast_accum=True), xs,
                list("abxy"))),
            ("out_dtype",
             lambda: semantic.trace(lambda a, b, x, y: torch._scaled_mm(a, b.t(), x, y), xs, list("abxy"))),
        ]
        for msg, trace in cases:
            with self.subTest(msg), self.assertRaisesRegex(NotImplementedError, msg):
                trace()
        xs96, _ = _mx_inputs(256, 256, 128)
        with self.assertRaisesRegex(NotImplementedError, "multiple of 128"):
            semantic.trace(mx_mm, [xs96[0][:, :96], xs96[1][:, :96], xs96[2], xs96[3]])

    def test_eligibility_names_each_missing_capability(self):
        xs, _ = _mx_inputs(200, 512, 512)
        prog = rewrite.canonicalize(semantic.trace(mx_mm, xs))
        (c, ) = prog.contracts()
        cases = [
            (GemmConfig(128, 128, 128, 3), "tlx_ops_collab"),
            (GemmConfig(128, 128, 128, 3, mainloop="tlx_ops"), "tlx_ops_collab"),
            (_collab(block_m=64), "BLOCK_M must be 128"),
            (_collab(block_n=64), "128-row scale atoms"),
            (_collab(block_k=64), "BLOCK_K"),
            (_collab(block_n=256, acc_buffers=2), "TMEM columns"),
        ]
        for cfg, msg in cases:
            with self.subTest(msg), self.assertRaisesRegex(NotImplementedError, msg):
                lower(prog, Strategy({c.out: cfg}))

    def test_render_calls_the_mxfp8_roles_on_ragged_m(self):
        xs, _ = _mx_inputs(200, 384, 512)
        prog = rewrite.canonicalize(semantic.trace(mx_mm, xs))
        (c, ) = prog.contracts()
        for nc in (1, 2):
            with self.subTest(num_ctas=nc):
                lowered = lower(prog, Strategy({c.out: _collab(num_ctas=nc, epi_slices=2)}))
                (launch, ) = lowered.launches
                src = launch.kernel.render()
                self.assertIn("_mx_process_tile_producer_inner(", src)
                self.assertIn("_mx_process_tile_mma_inner(", src)
                # The caller owns the accumulator protocol around the MXFP8 MMA role.
                self.assertIn("tlx.barrier_wait(tmem_empty[cur], (wph) ^ 1)", src)
                self.assertIn("tlx.tcgen05_commit(tmem_full[cur]" + (", two_ctas=True)" if nc == 2 else ")"), src)
                # Ragged M: two 128-row scale atoms for 200 rows, four 128-value k atoms.
                self.assertEqual(launch.desc_views["a_scale_desc"], "sa.view(torch.uint8).reshape(1, 2, 4, 2, 256)")
                self.assertEqual(launch.desc_views["b_scale_desc"], "sb.view(torch.uint8).reshape(1, 3, 4, 2, 256)")
                self.assertEqual(launch.descriptors["a_scale_desc"], ("sa", [1, 1, 1, 2, 256]))
                self.assertEqual(launch.kernel.constexprs["NUM_TILES"], -(-2 // nc) * nc * 3)
                self.assertIn(f"{prog.outputs[0]}_desc", render(lowered))

    def test_config_space_is_the_mxfp8_roles_space(self):
        xs, _ = _mx_inputs(200, 384, 512)
        prog = rewrite.canonicalize(semantic.trace(mx_mm, xs))
        (c, ) = prog.contracts()
        cfgs = strategy._single_configs(prog, c, device_limits_or_default())
        self.assertTrue(cfgs)
        for cfg in cfgs:
            self.assertEqual((cfg.block_m, cfg.mainloop), (128, "tlx_ops_collab"))
            self.assertEqual(384 % cfg.block_n, 0)
            self.assertEqual(cfg.block_k % 128, 0)
            self.assertLessEqual(cfg.acc_buffers * cfg.block_n + 64, 512)
        self.assertEqual({cfg.epi_warps for cfg in cfgs}, {4, 8})
        # STREAM and SLAB take 16-bit operands only.
        prog2 = rewrite.canonicalize(semantic.trace(mx_mm, xs))
        self.assertTrue(all(len(u.names) == 1 for u in strategy.units(prog2, {})))

    def test_approximate_sigmoid_is_a_bounded_variant(self):
        xs, a = _mx_inputs(256, 256, 256)
        prog = rewrite.canonicalize(semantic.trace(mx_se_block, xs + [a]))
        found = {label.split(" ")[0]: (p, n) for label, p, n in strategy.variants(prog)}
        p, n = found["approx_transcendentals"]
        self.assertEqual(n, rewrite.Numerics.APPROXIMATE_INTRINSIC)
        self.assertTrue(n.needs_accuracy_check)
        self.assertIn("sigmoid_approx", [op.fn for op in p.ops if hasattr(op, "fn")])
        ref = semantic.evaluate(prog, xs + [a])
        for got, want in zip(semantic.evaluate(p, xs + [a]), ref):
            self.assertTrue(torch.equal(got, want))

    def test_approximate_silu_is_sampled_only(self):
        xs, _ = _mx_inputs(256, 256, 256)
        prog = rewrite.canonicalize(semantic.trace(mx_bf16_gates, xs))
        approx = [(label, p) for label, p, _ in strategy.variants(prog) if label.startswith("approx")]
        self.assertEqual([label.split(":")[0] for label, _ in approx], ["approx_transcendentals [bounded]"])
        fns = [op.fn for op in approx[0][1].ops if hasattr(op, "fn")]
        self.assertIn("sigmoid_approx", fns)
        self.assertIn("silu", fns)
        sampled = [label for label, _, _ in strategy.variants(prog, allow_sampled=True) if "[sampled]" in label]
        self.assertEqual(len(sampled), 1)


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestReductionCluster(unittest.TestCase):
    """Row epilogues whose n tiles span a CTA cluster (DSMEM exchange of row partials), on CPU."""

    def _lower(self, fn, xs, **kw):
        prog = rewrite.canonicalize(semantic.trace(fn, xs))
        (c, ) = prog.contracts()
        cfg = _collab(row_epilogue=True, prefetch_epilogue=False, epi_slices=2, **kw)
        return prog, lower(prog, Strategy({c.out: cfg}))

    def test_render_exchanges_row_partials_across_the_cluster(self):
        xs, _ = _mx_inputs(200, 512, 256)
        prog, lowered = self._lower(mx_layernorm, xs + _norm_affine(512), block_n=256, acc_buffers=1, reduce_ctas=2)
        (launch, ) = lowered.launches
        src = render(lowered)
        self.assertEqual(launch.kernel.num_ctas, 2)
        self.assertIn("ctas_per_cga=(2, 1, 1)", src)
        self.assertIn('red_bars = tlx.alloc_barriers(num_barriers=2, arrive_count=1, scope="cluster")', src)
        # One exchange carries both level-0 partials (sum and sum of squares) to the one peer.
        self.assertEqual(src.count("tlx.barrier_expect_bytes(red_bars[xb], 1024)"), 1)
        self.assertEqual(src.count("tlx.async_remote_shmem_store("), 2)
        # N-inner tiles, a cluster-multiple stride, ragged rows masked, row vectors stored by rank 0 only.
        self.assertEqual(launch.kernel.constexprs["GROUP_M"], 1)
        self.assertEqual(launch.kernel.constexprs["NUM_SMS"] % 2, 0)
        self.assertIn("rmask = rows < 200", src)
        self.assertIn("if reduce_rank == 0:", src)
        self.assertIn("mask=rmask[:, None]", src)

    def test_each_reduction_level_is_one_exchange(self):
        x, w, b, g, be = _gemm_norm_inputs(m=256, n=512)
        _, lowered = self._lower(linear_layernorm, [x, w, b, g, be], block_n=128, stages=2, reduce_ctas=4)
        src = render(lowered)
        # Centered variance: the mean, then the variance, each summed across 4 ranks.
        self.assertEqual(src.count("tlx.barrier_wait(red_bars[xb], (xc // 2) & 1)"), 2)
        self.assertIn("ctas_per_cga=(4, 1, 1)", src)

    def test_cluster_eligibility(self):
        xs, _ = _mx_inputs(256, 512, 256)
        prog = rewrite.canonicalize(semantic.trace(mx_rmsnorm, xs))
        (c, ) = prog.contracts()
        cases = [
            (_collab(block_n=256, acc_buffers=1, reduce_ctas=2), "row epilogue only"),
            (_collab(block_n=128, reduce_ctas=2, row_epilogue=True, prefetch_epilogue=False), "to cover n=512"),
        ]
        for cfg, msg in cases:
            with self.subTest(msg), self.assertRaisesRegex(NotImplementedError, msg):
                lower(prog, Strategy({c.out: cfg}))
        x, w, b, g, be = _gemm_norm_inputs(m=256, n=512)
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm, [x, w, b, g, be]))
        (c, ) = prog.contracts()
        for ml in ("own", "tlx_ops"):
            cfg = GemmConfig(128, 256, 128, 2, row_epilogue=True, prefetch_epilogue=False, reduce_ctas=2, mainloop=ml)
            with self.subTest(ml), self.assertRaisesRegex(NotImplementedError, "collaborative roles"):
                lower(prog, Strategy({c.out: cfg}))

    def test_config_space_offers_clusters_last(self):
        xs, _ = _mx_inputs(256, 512, 256)
        prog = rewrite.canonicalize(semantic.trace(mx_rmsnorm, xs))
        (c, ) = prog.contracts()
        cfgs = strategy._single_configs(prog, c, device_limits_or_default())
        rcs = [cfg.reduce_ctas for cfg in cfgs]
        self.assertEqual({(cfg.block_n, cfg.reduce_ctas) for cfg in cfgs if cfg.reduce_ctas > 1}, {(256, 2), (128, 4)})
        self.assertEqual(rcs, sorted(rcs))
        self.assertTrue(all(cfg.group_m == 1 and cfg.row_epilogue for cfg in cfgs if cfg.reduce_ctas > 1))


def device_limits_or_default():
    from triton.language.extra.tlx.hw.resources import BLACKWELL_LIMITS

    return BLACKWELL_LIMITS


@unittest.skipUnless(HAS_NEXT and _is_blackwell(), _WHY or "requires a Blackwell GPU")
class TestScaledBlackwell(unittest.TestCase):
    """MXFP8 kernels against the block-decoding interpreter and cuBLAS ``_scaled_mm``."""

    def _check(self, fn, xs, cfg):
        prog = rewrite.canonicalize(semantic.trace(fn, xs))
        (c, ) = prog.contracts()
        out = api.build(prog, Strategy({c.out: cfg}))(*xs)
        tols = api.output_tolerances(prog)
        for name, ref in (("interpreter", semantic.evaluate(prog, xs)), ("cuBLAS", fn(*xs))):
            ratio, why = api.check_outputs(out, ref, tols)
            self.assertLessEqual(ratio, 1.0, f"{name}: {why}")

    def test_scaled_gemm_configs(self):
        for m in (256, 200):
            xs, _ = _mx_inputs(m, 384, 512, "cuda")
            for cfg in (_collab(epi_slices=2), _collab(num_ctas=2, epi_slices=2), _collab(block_k=256, stages=2),
                        _collab(block_n=128, epilogue_store="desc", epi_warps=8)):
                with self.subTest(m=m, cfg=cfg):
                    self._check(mx_mm, xs, cfg)

    def test_scaled_split_k(self):
        xs, _ = _mx_inputs(256, 256, 2048, "cuda")
        prog = rewrite.canonicalize(semantic.trace(mx_mm, xs))
        (c, ) = prog.contracts()
        s = Strategy({c.out: _collab(split_k=4, prefetch_epilogue=False)})
        ratio, why = api.check_outputs(api.build(prog, s)(*xs), mx_mm(*xs), [2e-2])
        self.assertLessEqual(ratio, 1.0, why)

    def test_fused_epilogues(self):
        xs, a = _mx_inputs(200, 256, 256, "cuda")
        bias = torch.randn(256, device="cuda").bfloat16()
        self._check(mx_bias, xs + [bias], _collab(num_ctas=2, epi_slices=2))
        self._check(mx_se_block, xs + [a], _collab(epi_slices=2))

    def test_reduction_cluster_norms(self):
        for m, n, bn in ((256, 512, 256), (200, 512, 128), (300, 1024, 128)):
            xs, _ = _mx_inputs(m, n, 256, "cuda")
            for fn, extra in ((mx_rmsnorm, []), (mx_layernorm, _norm_affine(n, "cuda"))):
                for ew in (4, 8):
                    cfg = _collab(block_n=bn, acc_buffers=512 // bn - 1, row_epilogue=True, prefetch_epilogue=False,
                                  epi_slices=2, reduce_ctas=n // bn, epi_warps=ew)
                    with self.subTest(m=m, n=n, fn=fn.__name__, epi_warps=ew):
                        self._check(fn, xs + extra, cfg)

    def test_reduction_cluster_bf16_two_levels(self):
        x, w, b, g, be = (t.cuda() for t in _gemm_norm_inputs(m=512, n=512))
        prog = rewrite.canonicalize(semantic.trace(linear_layernorm, [x, w, b, g, be]))
        (c, ) = prog.contracts()
        cfg = _collab(block_n=128, stages=2, row_epilogue=True, prefetch_epilogue=False, epi_slices=2, reduce_ctas=4)
        out = api.build(prog, Strategy({c.out: cfg}))(x, w, b, g, be)
        ratio, why = api.check_outputs(out, linear_layernorm(x, w, b, g, be), api.output_tolerances(prog))
        self.assertLessEqual(ratio, 1.0, why)

    def _approx_build(self, fn, xs):
        prog = rewrite.canonicalize(semantic.trace(fn, xs))
        (c, ) = prog.contracts()
        (p, ) = [p for label, p, _ in strategy.variants(prog, allow_sampled=True) if "silu ops" in label]
        self.assertIn("silu_approx", [op.fn for op in p.ops if hasattr(op, "fn")])
        return prog, api.build(p, Strategy({c.out: _collab(epi_slices=2)}))(*xs)

    def test_approximate_gates_on_bf16(self):
        xs, _ = _mx_inputs(256, 256, 256, "cuda")
        prog, out = self._approx_build(mx_bf16_gates, xs)
        ratio, why = api.check_outputs(out, mx_bf16_gates(*xs), api.output_tolerances(prog))
        self.assertLessEqual(ratio, 1.0, why)

    def test_approximate_silu_error_bound(self):
        xs, _ = _mx_inputs(256, 256, 256, "cuda")
        _, (got, z) = self._approx_build(mx_wide_silu, xs)
        self.assertLess(z.min().item(), -30.0)
        want = torch.nn.functional.silu(z.double())
        # |x| * 2^-12 from the gate, plus fp32 rounding.
        err = (got.double() - want).abs() - z.double().abs() * 2**-12
        self.assertLessEqual(err.max().item(), 1e-3)

    def test_autotuned_plan_and_approximate_sigmoid(self):
        xs, a = _mx_inputs(1024, 256, 256, "cuda")
        plan = api.compose(mx_se_block, xs + [a], per_unit=2)
        ratio, why = api.check_outputs(plan(*xs, a), mx_se_block(*xs, a), [2e-2, 2e-2])
        self.assertLessEqual(ratio, 1.0, why)
        self.assertTrue(any(label.startswith("[approx_transcendentals") for label, _ in plan.timings))


# ---------------------------------------------------------------------------
# Register accumulators (sm_90).


def _is_hopper() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _f32(x):
    return aten._to_copy.default(x, dtype=torch.float32)


def _bf16(x):
    return aten._to_copy.default(x, dtype=torch.bfloat16)


def _erf_gelu(xf):
    return aten.mul.Tensor(aten.mul.Tensor(xf, 0.5),
                           aten.add.Tensor(aten.erf.default(aten.mul.Tensor(xf, 0.7071067811865476)), 1))


def two_linear_gelu_residual(a, w1, b1, w2, b2):
    """addmm (public) -> erf GELU -> addmm -> + the fp32 residual, whose bf16 rounding is the first operand."""
    h = aten.addmm.default(b1, _bf16(a), aten.t.default(w1))
    g = _bf16(_erf_gelu(_f32(h)))
    return h, aten.add.Tensor(a, aten.addmm.default(b2, g, aten.t.default(w2)))


def weight_and_bias_grad(dy, x):
    """``dY^T @ X`` and ``sum(dY, 0)``: the reduction axis is the rows."""
    db = aten.sum.dim_IntList(dy, [0], True, dtype=torch.float32)
    return aten.mm.default(aten.t.default(dy), x), _bf16(aten.view.default(db, [dy.shape[1]]))


def three_projection_grads_layer_norm(x, gamma, beta, dq, dk, dv, res, wq, wk, wv):
    """Backward of LayerNorm -> three projections: three products summed onto a residual gradient, then LayerNorm's
    backward with its gain and bias gradients; three weight gradients that share the normalized input."""
    d = x.shape[-1]
    xf = _f32(x)
    var, mean = aten.var_mean.correction(xf, [1], correction=0, keepdim=True)
    rstd = aten.rsqrt.default(aten.add.Tensor(var, 1e-5))
    xhat = aten.mul.Tensor(aten.sub.Tensor(xf, mean), rstd)
    a = _bf16(aten.add.Tensor(aten.mul.Tensor(xhat, gamma), beta))
    g, grads = res, []
    for dz, w in ((dq, wq), (dk, wk), (dv, wv)):
        g = aten.add.Tensor(g, _f32(aten.mm.default(dz, w)))
        grads += list(weight_and_bias_grad(dz, a))
    gg = aten.mul.Tensor(g, gamma)
    inner = aten.sub.Tensor(aten.sub.Tensor(aten.mul.Tensor(gg, d), aten.sum.dim_IntList(gg, [1], True)),
                            aten.mul.Tensor(xhat, aten.sum.dim_IntList(aten.mul.Tensor(gg, xhat), [1], True)))
    dx = _bf16(aten.mul.Tensor(aten.div.Tensor(rstd, d), inner))
    return (dx, aten.sum.dim_IntList(aten.mul.Tensor(g, xhat), [0]), aten.sum.dim_IntList(g, [0]), *grads)


def _reg_inputs(kind, m=1000, d=256, h=512, device="cpu"):
    gen = torch.Generator().manual_seed(3)

    def r(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=gen) * scale).to(dtype).to(device)

    if kind == "ffn":
        return (r(m, d, dtype=torch.float32), r(h, d, scale=d**-0.5), r(h,
                                                                        scale=0.1), r(d, h,
                                                                                      scale=h**-0.5), r(d, scale=0.1))
    if kind == "wgrad":
        return r(m, d, scale=0.1), r(m, h)
    if kind == "swiglu":
        return r(m, d), r(h, d, scale=d**-0.5), r(h, d, scale=d**-0.5), r(d, h, scale=h**-0.5)
    f = torch.float32
    return (r(m, d), 1 + r(d, scale=0.1, dtype=f), r(d, scale=0.1, dtype=f), *(r(m, d, scale=0.01) for _ in range(3)),
            r(m, d, scale=0.01, dtype=f), *(r(d, d, scale=d**-0.5) for _ in range(3)))


def _reg_program(fn, inputs, rewrites=()):
    prog = rewrite.canonicalize(semantic.trace(fn, inputs))
    for rule in rewrites:
        (rw, ) = rule(prog)
        prog = rw.program
    return strategy.prepare(prog, SM90_LIMITS)


SM90_LIMITS = None if not HAS_NEXT else resources.DeviceLimits.for_arch("sm90")


@unittest.skipUnless(HAS_NEXT, _WHY)
class TestRegisterAccumulators(unittest.TestCase):
    """The sm_90 lowering without a device: ``limits`` without TMEM columns selects it."""

    def _lower(self, prog, cfgs, groups=(), **kwargs):
        return lower(prog, Strategy(cfgs, groups=groups), SM90_LIMITS, configs=default_configs.SM90, **kwargs)

    def test_accumulator_is_not_a_channel(self):
        prog = _reg_program(two_linear_gelu_residual, _reg_inputs("ffn"))
        c1, c2 = prog.contracts()
        low = self._lower(prog, {c.out: GemmConfig(128, 128, 64, 3, epi_slices=2) for c in (c1, c2)})
        self.assertEqual(low.arch, "sm90")
        kernels = [launch.kernel for launch in low.launches if launch.kernel.tasks]
        self.assertEqual(len(kernels), 2)
        for k in kernels:
            self.assertEqual([b.space for b in k.buffers if b.name == "acc"], [Space.REG])
            (ring, ) = [c for c in k.channels if c.name == "ring"]
            # Two 64-row wgmma roles share a B tile and release its slot together.
            self.assertEqual((ring.empty_arrivals, ring.pieces, ring.producer, ring.consumer), (2, 2, "load", "mma"))
        src = render(low)
        self.assertIn("cap != (9, 0)", src)
        self.assertNotIn("tmem", src.replace("tmem_", ""))
        # Both outputs of the first kernel leave it: the public hidden and the second GEMM's operand.
        self.assertEqual(len([d for d in low.launches[1].descriptors if d.endswith("_desc")]), 4)

    def test_operand_map_replaces_the_stored_operand(self):
        prog = _reg_program(two_linear_gelu_residual, _reg_inputs("ffn"))
        c1, c2 = prog.contracts()
        m2 = registers.operand_map(prog, c2)
        self.assertEqual(m2.leaves, (prog.outputs[0], ))
        self.assertIn("erf", [op.fn for op in m2.ops])
        self.assertEqual(registers.operand_map(prog, c1).leaves, ("a", ))
        cfg = GemmConfig(128, 128, 64, 2, epi_slices=2, map_a=True, prefetch_epilogue=False)
        low = self._lower(prog, {c1.out: cfg, c2.out: dataclasses.replace(cfg, block_n=256, epi_slices=4)})
        # No kernel casts the residual, and neither mapped operand has an HBM buffer.
        self.assertEqual(low.scratch, [])
        self.assertEqual(len(low.launches), 2)

    def test_operand_map_of_two_stored_values(self):
        prog = _reg_program(swiglu_saved, _reg_inputs("swiglu"))
        down = prog.contracts()[-1]
        self.assertEqual(registers.operand_map(prog, down).leaves, tuple(prog.outputs[:2]))
        first = GemmConfig(128, 128, 64, 2, epi_slices=2, prefetch_epilogue=False)
        cfgs = {c.out: first for c in prog.contracts()}
        low = self._lower(prog, {**cfgs, down.out: dataclasses.replace(first, map_a=True)})
        # The gated product needs neither a kernel nor a buffer.
        self.assertEqual((low.scratch, len(low.launches)), ([], 3))

    def test_column_sums_have_constant_row_counts(self):
        # Only gfx950 passes them as arguments; here the walk is a loop of constant length.
        prog = _reg_program(weight_and_bias_grad, _reg_inputs("wgrad"))
        (c, ) = prog.contracts()
        with unittest.mock.patch.object(lowering.gfx950, "is_target", lambda: False):
            low = self._lower(prog, {c.out: GemmConfig(128, 128, 64, 3, epi_slices=2)})
        cols = low.launches[0].kernel
        self.assertIn("rmask = rows < 1000", cols.body.text())
        self.assertNotIn("STEPS", cols.body.text())

    def test_chain_edges_have_a_fixed_order(self):
        prog = _reg_program(swiglu_saved, _reg_inputs("swiglu"))
        found = [e.producer for e in tiling.chain_edges(prog)]
        self.assertEqual((len(found), found), (2, sorted(found)))

    def test_mapped_operand_sum_skips_the_padded_rows(self):

        def grads(z, x):
            a = _bf16(aten.sigmoid.default(z))
            return aten.mm.default(aten.t.default(a), x), aten.sum.dim_IntList(a, [0], False, dtype=torch.float32)

        # 1000 rows are 15.6 steps of 64, and sigmoid(0) is not 0.
        prog = _reg_program(grads, (torch.zeros(1000, 256), torch.zeros(1000, 128, dtype=torch.bfloat16)))
        (c, ) = prog.contracts()
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, split_k=4, prefetch_epilogue=False, map_a=True,
                         operand_sum=True)
        (body, ) = [k for k in (x.kernel.render() for x in self._lower(prog, {c.out: cfg}).launches) if "a_sum +=" in k]
        self.assertIn("a_sum += tl.where((k0 + kt * BK + tl.arange(0, BK) < 1000)[", body)

    def test_operand_sum_and_split_combine(self):
        prog = _reg_program(weight_and_bias_grad, _reg_inputs("wgrad"))
        (c, ) = prog.contracts()
        cfg = GemmConfig(128, 128, 64, 3, epi_slices=2, split_k=4, prefetch_epilogue=False)
        low = self._lower(prog, {c.out: dataclasses.replace(cfg, operand_sum=True)})
        self.assertEqual([launch.kernel.name for launch in low.launches],
                         ["torchtlx_next_k0", "torchtlx_next_k0_combine"])
        self.assertEqual({p.extents for p in low.launches[0].partition.partials}, {(256, 512), (256, )})
        # Without it the bias gradient reads dY again in its own kernels.
        self.assertGreater(len(self._lower(prog, {c.out: cfg}).launches), 2)

    def test_sum_contractions(self):
        inputs = _reg_inputs("ln")
        prog = rewrite.canonicalize(semantic.trace(three_projection_grads_layer_norm, inputs))
        (rw, ) = rewrite.sum_contractions(prog)
        self.assertEqual((rw.numerics, rw.guarantee),
                         (rewrite.Numerics.ROUNDING_POINT_MOVED, rewrite.Guarantee.BOUNDED))
        self.assertEqual(sorted(len(c.terms) for c in rw.program.contracts()), [0, 0, 0, 2])
        for p in (rw.program, rewrite.rematerialize(rw.program)):
            ratio, why = api.check_outputs(semantic.evaluate(p, inputs), three_projection_grads_layer_norm(*inputs),
                                           api.output_tolerances(prog))
            self.assertLessEqual(ratio, 1.0, why)

    def test_sum_contractions_leaves_a_product_added_to_itself(self):

        def doubled(a, b, c, d):
            y = _f32(aten.mm.default(a, b))
            return aten.add.Tensor(aten.add.Tensor(y, y), _f32(aten.mm.default(c, d)))

        t = torch.zeros(128, 128, dtype=torch.bfloat16)
        self.assertEqual(rewrite.sum_contractions(rewrite.canonicalize(semantic.trace(doubled, (t, ) * 4))), [])

    def test_sum_contractions_keeps_public_products(self):

        def public_product(x, y, w1, w2):
            p = aten.mm.default(x, w1)
            return p, aten.add.Tensor(_f32(p), _f32(aten.mm.default(y, w2)))

        t = torch.zeros(128, 128, dtype=torch.bfloat16)
        self.assertEqual(rewrite.sum_contractions(rewrite.canonicalize(semantic.trace(public_product, (t, ) * 4))), [])

    def test_row_epilogue_absorbs_layer_norm_backward(self):
        prog = _reg_program(three_projection_grads_layer_norm, _reg_inputs("ln"), [rewrite.sum_contractions])
        merged = next(c for c in prog.contracts() if c.terms)
        weights = tuple(c.out for c in prog.contracts() if not c.terms)
        self.assertEqual(strategy.groupings(prog, SM90_LIMITS, default_configs.SM90), [(), (weights, )])
        row = GemmConfig(64, 256, 64, 3, epi_slices=4, row_epilogue=True, prefetch_epilogue=False, epilogue_store="ptr")
        wgrad = GemmConfig(128, 128, 64, 3, epi_slices=2, split_k=4, prefetch_epilogue=False, operand_sum=True)
        low = self._lower(prog, {merged.out: row, **dict.fromkeys(weights, wgrad)}, groups=(weights, ))
        kernels = {launch.kernel.name: launch for launch in low.launches}
        # The LayerNorm forward, the merged product with its column-sum combine, the weight gradients with theirs.
        self.assertEqual(len(kernels), 5)
        self.assertEqual(sum(launch.partition is not None for launch in low.launches), 2)
        # Row vectors and the normalized input reach HBM; the fp32 [m, n] xhat does not.
        wide = [v for v in low.scratch if len(low.program.values[v].axes) == 2]
        self.assertEqual([low.program.values[v].dtype for v in wide], [torch.bfloat16])

    def test_register_budget(self):
        self.assertIsNotNone(registers.role_regs(2, 1, False, 256))
        # A third warp group's share, or a second program, leaves no room for 128 accumulator registers per thread.
        self.assertIsNone(registers.role_regs(2, 1, True, 256))
        self.assertIsNone(registers.role_regs(1, 2, False, 256))
        mma, tma = registers.role_regs(1, 2, False, 128)
        self.assertLessEqual(2 * 128 * (mma + tma), registers.SM_REGS)

    def test_rejections_name_the_reason(self):
        prog = _reg_program(gemm_silu_gemm, _silu_inputs())
        c1, c2 = prog.contracts()
        cfgs = {c.out: GemmConfig(128, 128, 64, 3) for c in (c1, c2)}
        with self.assertRaisesRegex(NotImplementedError, "STREAM and SLAB compose TMEM accumulators"):
            lower(prog, Strategy(cfgs, {(c1.out, c2.out): tiling.ChainMode.STREAM}), SM90_LIMITS,
                  configs=default_configs.SM90)
        for change, why in (({"block_m":
                              256}, "tile 256x128"), ({"mainloop":
                                                       "tlx_ops_collab"}, "single CTAs"), ({"num_ctas":
                                                                                            2}, "single CTAs")):
            with self.assertRaisesRegex(NotImplementedError, why):
                self._lower(prog, {**cfgs, c1.out: dataclasses.replace(cfgs[c1.out], **change)})
        # The TMEM lowering has none of these mechanisms.
        for change in ({"swap": True}, {"map_a": True}, {"programs_per_sm": 2}):
            with self.assertRaisesRegex(NotImplementedError, "need register accumulators"):
                lower(prog, Strategy({**cfgs, c1.out: dataclasses.replace(cfgs[c1.out], **change)}))

    def test_search_space_lowers(self):
        prog = _reg_program(two_linear_gelu_residual, _reg_inputs("ffn"))
        found = strategy.candidates(prog, SM90_LIMITS, per_unit=4, configs=default_configs.SM90)
        self.assertGreaterEqual(len(found), 8)
        for c in found:
            for launch in c.lowered.launches:
                launch.kernel.render()


@unittest.skipUnless(HAS_NEXT and _is_hopper(), _WHY or "requires a Hopper GPU")
class TestHopper(unittest.TestCase):
    """Generated sm_90 kernels against the ATen program run eagerly. M = 1000 leaves ragged m and k tiles."""

    def _check(self, fn, kind, prog, cfgs, groups=(), **kwargs):
        xs = _reg_inputs(kind, device="cuda")
        plan = api.build(prog, Strategy(cfgs, groups=groups, **kwargs), configs=default_configs.SM90)
        # Twice: a persistent kernel's ring phases must also hold for a second call.
        for _ in range(2):
            ratio, why = api.check_outputs(plan(*xs), fn(*xs), api.output_tolerances(prog))
            self.assertLessEqual(ratio, 1.0, f"{why} {cfgs}")

    def test_multiple_stored_outputs(self):
        fn = two_linear_gelu_residual
        prog = _reg_program(fn, _reg_inputs("ffn"))
        c1, c2 = prog.contracts()
        for bm, bn, slices, store, pre, pps in ((128, 128, 2, "ring", True, 1), (128, 256, 4, "ring", False, 1),
                                                (64, 64, 1, "ptr", False, 4), (128, 64, 2, "ptr", False,
                                                                               2), (64, 128, 4, "ring", True, 1)):
            cfg = GemmConfig(bm, bn, 64, 2, epi_slices=slices, epilogue_store=store, prefetch_epilogue=pre,
                             programs_per_sm=pps)
            self._check(fn, "ffn", prog, {c1.out: cfg, c2.out: cfg}, pdl=pps == 1)

    def test_mainloops_agree_on_a_ragged_last_group(self):
        fn = two_linear_gelu_residual
        prog = _reg_program(fn, _reg_inputs("ffn"))
        c1, c2 = prog.contracts()
        for bm, bn, slices, store, pre in ((128, 128, 2, "ring", True), (128, 256, 4, "ring", False), (64, 64, 1, "ptr",
                                                                                                       False)):
            for mainloop in ("own", "tlx_ops"):
                cfg = GemmConfig(bm, bn, 64, 2, epi_slices=slices, epilogue_store=store, prefetch_epilogue=pre,
                                 group_m=3, mainloop=mainloop)
                self._check(fn, "ffn", prog, {c1.out: cfg, c2.out: cfg})

    def test_mapped_operands(self):
        fn = two_linear_gelu_residual
        prog = _reg_program(fn, _reg_inputs("ffn"))
        c1, c2 = prog.contracts()
        for bm, bk in ((128, 64), (64, 128)):
            # fp32 -> bf16 takes its own slot; the GELU rewrites the ring's.
            self._check(
                fn, "ffn", prog, {
                    c1.out: GemmConfig(bm, 128, 64, 2, epi_slices=2, map_a=True), c2.out: GemmConfig(
                        bm, 256, bk, 2, epi_slices=4, map_a=True, prefetch_epilogue=False)
                })

    def test_operand_map_of_two_values(self):
        prog = _reg_program(swiglu_saved, _reg_inputs("swiglu"))
        gate, up, down = prog.contracts()
        for bm, bn, groups in ((128, 128, ()), (64, 256, ((gate.out, up.out), ))):
            first = GemmConfig(128, 128, 64, 2, epi_slices=2, prefetch_epilogue=False)
            last = GemmConfig(bm, bn, 64, 2, epi_slices=bn // 64, prefetch_epilogue=False, map_a=True)
            self._check(swiglu_saved, "swiglu", prog, {gate.out: first, up.out: first, down.out: last}, groups)

    def test_split_k_with_operand_sums(self):
        fn = weight_and_bias_grad
        prog = _reg_program(fn, _reg_inputs("wgrad"))
        (c, ) = prog.contracts()
        # 1000 rows are 16 steps of 64: 3 parts pad the last one, 16 have one step each.
        for bm, bn, splits, swap in ((128, 256, 3, False), (64, 64, 8, False), (128, 128, 16, False), (128, 256, 4,
                                                                                                       True)):
            cfg = GemmConfig(bm, bn, 64, 3, epi_slices=max(1, bn // 64), split_k=splits, swap=swap,
                             prefetch_epilogue=False, operand_sum=True)
            self._check(fn, "wgrad", prog, {c.out: cfg})

    def test_merged_products_row_epilogue_and_group(self):
        fn = three_projection_grads_layer_norm
        prog = _reg_program(fn, _reg_inputs("ln"), [rewrite.sum_contractions])
        merged = next(c for c in prog.contracts() if c.terms)
        weights = tuple(c.out for c in prog.contracts() if not c.terms)
        for bm, store, groups in ((128, "ptr", (weights, )), (64, "ring", ()), (128, "ring", (weights, ))):
            row = GemmConfig(bm, 256, 64, 2, epi_slices=4, row_epilogue=True, prefetch_epilogue=False,
                             epilogue_store=store)
            wgrad = GemmConfig(128, 128, 64, 3, epi_slices=2, split_k=4, prefetch_epilogue=False, operand_sum=True)
            self._check(fn, "ln", prog, {merged.out: row, **dict.fromkeys(weights, wgrad)}, groups)

    def test_compile_graph_searches_the_sm90_space(self):
        xs = _reg_inputs("ffn", device="cuda")
        plan = api.compose(two_linear_gelu_residual, xs, per_unit=2)
        self.assertEqual((plan.lowered.arch, plan.configs.name, plan.oracle), ("sm90", "sm90", "aten-graph"))
        self.assertIn("accumulator", plan.describe())


if __name__ == "__main__":
    unittest.main()
