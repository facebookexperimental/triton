"""TorchTLX Next (``tlx.inductor.torchtlx_next``) on gfx950: rewrites and islands on the CPU, generated kernels on one
GPU, and Programs with collectives on two GPUs, all against eager references."""

from __future__ import annotations

import contextlib
import datetime
import functools
import importlib
import os
import pathlib
import sys
import tempfile
import unittest.mock

import pytest
import torch
import torch.multiprocessing as mp

from triton._internal_testing import is_hip_cdna4
from triton.language.extra.tlx.inductor.torchtlx_next import api, comm, gfx950, rewrite, row_block, semantic, strategy
from triton.language.extra.tlx.inductor.torchtlx_next.default_configs import GFX950
from triton.language.extra.tlx.inductor.torchtlx_next.lower import GemmConfig, RowConfig, Strategy

BF16 = torch.bfloat16
# A cached graph of an earlier run, local or remote, would skip the passes under test.
_ALLOW = {"triton.tlx_mode": "allow", "fx_graph_cache": False, "fx_graph_remote_cache": False}
gpu = pytest.mark.skipif(not is_hip_cdna4(), reason="requires gfx950")


def _gelu(x):
    x = x.float()
    return x * 0.5 * (1 + torch.erf(x * 0.7071067811865476))


def _gelu_grad(x):
    x = x.float()
    return 0.5 * (1 + torch.erf(x * 0.7071067811865476)) + x * torch.exp(x * x * -0.5) * 0.3989422804014327


def _rmsnorm(x, scale):
    x = x.float()
    return (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * scale.float()).to(BF16)


def _wait(x):
    return torch.ops._c10d_functional.wait_tensor(x)


def _program(fn, *shapes, names=None):
    from torch.fx.experimental.proxy_tensor import make_fx

    xs = [torch.empty(s, dtype=BF16, device="meta") for s in shapes]
    return api.canonicalize(api.from_graph(make_fx(fn)(*xs), names or list(fn.__code__.co_varnames[:len(shapes)])))


# ---------------------------------------------------------------------------
# CPU: rewrites and structure.


def _exact_tables():
    x = rewrite.every_bf16("cpu")
    return {"gelu_fast": _gelu(x), "gelu_grad_fast": _gelu_grad(x), "silu_fast": torch.nn.functional.silu(x.float())}


def _fns(prog):
    return [op.fn for op in prog.ops if isinstance(op, semantic.Map)]


_UNARY = [(_gelu, "gelu_fast"), (_gelu_grad, "gelu_grad_fast"), (torch.nn.functional.silu, "silu_fast")]


@pytest.mark.parametrize("fn, name", _UNARY)
def test_unary_chain_is_recognized_by_its_values(fn, name):

    def graph(a, b):
        return fn(a @ b).to(BF16)

    (found, ) = rewrite.verified_unary(_program(graph, (64, 32), (32, 48)), _exact_tables)
    assert found.guarantee is rewrite.Guarantee.EXHAUSTIVE
    assert name in _fns(found.program)
    assert not {"erf", "exp", "silu"} & set(_fns(found.program))


def test_unary_chain_rejects_a_table_wrong_at_one_input():
    tables = {"gelu_fast": _exact_tables()["gelu_fast"].clone()}
    x = rewrite.every_bf16("cpu")
    tables["gelu_fast"][(x == 1.0).nonzero()] += 0.05

    def graph(a, b):
        return _gelu(a @ b).to(BF16)

    assert not rewrite.verified_unary(_program(graph, (64, 32), (32, 48)), lambda: tables)


def test_unary_chain_rejects_a_table_that_differs_at_infinity():
    tables = {"gelu_fast": _exact_tables()["gelu_fast"].clone()}
    tables["gelu_fast"][rewrite.every_bf16("cpu") == float("inf")] = float("nan")

    def graph(a, b):
        return _gelu(a @ b).to(BF16)

    assert not rewrite.verified_unary(_program(graph, (64, 32), (32, 48)), lambda: tables)


def test_unary_chain_leaves_other_functions_alone():

    def tanh(a, b):
        return torch.tanh((a @ b).float()).to(BF16)

    def two_inputs(a, b, c):
        return (_gelu(a @ b) * c.float()).to(BF16)

    assert not rewrite.verified_unary(_program(tanh, (64, 32), (32, 48)), _exact_tables)
    # Only the part of the chain that depends on one value is replaced.
    (found, ) = rewrite.verified_unary(_program(two_inputs, (64, 32), (32, 48), (64, 48)), _exact_tables)
    assert _fns(found.program).count("gelu_fast") == 1 and "mul" in _fns(found.program)


def _tensor_parallel(group):

    def graph(a, w, h, g, q):
        y = _wait(torch.ops._c10d_functional.all_reduce(a @ w.t(), "sum", group))
        s = h + _rmsnorm(y, g)
        return s, _rmsnorm(s, g) @ q.t()

    return graph


def test_owner_computes_moves_row_ops_to_one_owner():
    # The front end reads the group's size from the process group; the rewrite needs only the rank.
    with _one_rank_group() as group:
        prog = _program(_tensor_parallel(group), (64, 32), (128, 32), (64, 128), (128, ), (96, 128))
    for e in list(prog.exchanges()):
        prog.ops[prog.ops.index(e)] = semantic.Exchange(e.out, e.kind, e.x, 2, e.group)
    late, once = rewrite.owner_computes(prog, lambda group: 1)
    for rw, gathers in ((late, 2), (once, 1)):
        assert rw.numerics is rewrite.Numerics.EXACT
        kinds = [e.kind for e in rw.program.exchanges()]
        assert kinds == ["reduce_scatter"] + ["all_gather"] * gathers
        # This rank reads its own rows of the stream.
        assert (32, 64) in rw.program.row_ranges.values()


@pytest.mark.parametrize("units, programs, legal", [(256, 32, True), (64, 32, True), (40, 32, False), (32, 16, False)])
def test_an_overlap_needs_compute_units_for_both_sides(units, programs, legal):
    e = semantic.Exchange("y", "reduce_scatter", "x", 2, "g")
    with unittest.mock.patch.object(comm, "num_sms", lambda: units):
        comm._check_edge(e, comm.EdgeConfig(), 4096)
        with contextlib.nullcontext() if legal else pytest.raises(NotImplementedError, match="compute units"):
            comm._check_edge(e, comm.EdgeConfig(comm.PIPELINED, programs, 8, by_tile=True), 4096)


def test_a_shard_that_the_collective_rejects_is_not_offered():
    e = semantic.Exchange("y", "reduce_scatter", "x", 2, "g")
    with pytest.raises(NotImplementedError, match="16-byte"):
        comm._check_edge(e, comm.EdgeConfig(), 7 * 500)


def test_operands_are_checked_before_the_first_launch():
    prog = _program(lambda a, b, c, d: (a @ b.t(), c @ d.t()), (512, 256), (512, 256), (512, 256), (512, 256))
    cfg = GemmConfig(256, 256, 64, mainloop=gfx950.LDS, epi_warps=8)
    source = api.render(
        api.lower(prog, Strategy({c.out: cfg
                                  for c in prog.contracts()}), api.device_limits(), configs=GFX950))
    lines = source[source.index("def run("):].splitlines()
    checks = [i for i, x in enumerate(lines) if x.strip().startswith("_k_contiguous(")]
    assert len(checks) == 4 and max(checks) < min(i for i, x in enumerate(lines) if x.strip().startswith("_at("))


def test_islands_cut_at_exchanges():
    with _one_rank_group() as group:
        prog = _program(_tensor_parallel(group), (64, 32), (128, 32), (64, 128), (128, ), (96, 128))
    before, rows, after = comm.islands(prog)
    assert [len(p.contracts()) for p in (before, rows, after)] == [1, 0, 1]
    (e, ) = prog.exchanges()
    assert before.outputs == [e.x] and e.out in rows.inputs and set(prog.outputs) <= {*rows.outputs, *after.outputs}


def test_an_island_that_repeats_is_the_same_program():

    def layers(x, u0, d0, u1, d1):
        for u, d in ((u0, d0), (u1, d1)):
            x = (x + _gelu(x @ u.t()).to(BF16) @ d.t()).to(BF16)
        return x

    parts = comm.islands(_program(layers, (64, 32), (48, 32), (32, 48), (48, 32), (32, 48)))
    assert [len(p.contracts()) for p in parts] == [1] * 4
    first, second = (semantic.rename(p, *semantic.canonical_names(p)).pretty() for p in (parts[1], parts[3]))
    assert first == second


def test_tolerance_follows_the_rounding_noise_of_the_reference():
    torch.manual_seed(0)
    a, b = torch.randn(64, 256, dtype=BF16), torch.randn(256, 32, dtype=BF16)
    prog = _program(lambda a, b: a @ b, a.shape, b.shape)

    def rows(a):
        xs = (a, b)
        return api.measured_tolerances(prog, torch.matmul, xs, [a @ b])[0].rows

    base = api.output_tolerances(prog)[0]
    plain = rows(a).max()
    assert plain < 3 * base  # at most 2.4 over 60 seeds
    # Row 3 is what is left of large terms that cancel: only its tolerance grows, to the limit.
    b[128:] = -b[:128]
    a[3] = 64 + a[3] / 64
    got = rows(a)
    assert got[3] == api._MAX_WIDEN * base and got[4:].max() < 1.5 * plain


def test_noise_is_added_after_a_collective_is_waited_for():
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils._python_dispatch import TorchDispatchMode

    c10d, sent, waited = torch.ops._c10d_functional, [], []

    class Record(TorchDispatchMode):

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if func is c10d.all_gather_into_tensor.default:
                sent.append(out)
            elif func is c10d.wait_tensor.default:
                waited.append(args[0])
            return out

    a, b = torch.randn(64, 32, dtype=BF16), torch.randn(16, 32, dtype=BF16)
    with _one_rank_group() as group:
        gm = make_fx(lambda a, b: c10d.wait_tensor(c10d.all_gather_into_tensor(a, 1, group)) @ b.t())(a, b)
        prog = rewrite.canonicalize(semantic.from_graph(gm, None))
        with Record():
            api.measured_tolerances(prog, gm, (a, b), [a @ b.t()])
    # Otherwise the wait finds no work: the data may be incomplete, and is kept forever.
    assert len(sent) == api._DRAWS and all(x is y for x, y in zip(sent, waited))


class _one_rank_group:

    def __enter__(self):
        import torch.distributed as dist

        self.dir = tempfile.TemporaryDirectory()
        dist.init_process_group("gloo", init_method=f"file://{self.dir.name}/pg", rank=0, world_size=1)
        return dist.group.WORLD.group_name

    def __exit__(self, *_):
        import torch.distributed as dist

        dist.destroy_process_group()
        self.dir.cleanup()


def _norm_mlp(h, up, down, bias, g):
    z = _rmsnorm(h, g)
    hidden = _gelu(torch.addmm(bias, z, up.t())).to(BF16)
    return hidden, h + hidden @ down.t()


def _norm_qkv(h, q, k, v, g):
    z = _rmsnorm(h, g)
    return z, z @ q.t(), z @ k.t(), z @ v.t()


def _mlp_shapes(m, n=48, hidden=100):
    return (m, n), (hidden, n), (n, hidden), (hidden, ), (n, )


def _qkv_shapes(m, n=64, out=128):
    return (m, n), (out, n), (out, n), (out, n), (n, )


@pytest.mark.parametrize("fn, shapes", [(_norm_mlp, _mlp_shapes), (_norm_qkv, _qkv_shapes)])
def test_a_resized_program_is_the_program_traced_at_that_size(fn, shapes):
    small, large = _program(fn, *shapes(24)), _program(fn, *shapes(1000))
    resized = semantic.resize(small, semantic.sizes_at(small, shapes(1000)))
    assert resized.pretty() == large.pretty()
    assert (resized.input_shapes, resized.output_shapes) == (large.input_shapes, large.output_shapes)


@pytest.mark.parametrize("shapes", [
    pytest.param(((1, 48), *_mlp_shapes(24)[1:]), id="a row count of one broadcasts"),
    pytest.param(((24, 50), *_mlp_shapes(24)[1:]), id="operands disagree"),
])
def test_sizes_that_change_the_program_are_rejected(shapes):
    with pytest.raises(NotImplementedError):
        semantic.sizes_at(_program(_norm_mlp, *_mlp_shapes(24)), shapes)


@pytest.mark.parametrize("fn, shapes", [
    pytest.param(lambda a, w: (a @ w).float().sum(0), ((64, 32), (32, 48)), id="reduces across rows"),
    pytest.param(lambda a, w: a @ w, ((64, 1024), (1024, 4096)), id="rows and weights too large"),
    pytest.param(lambda a, b, c, d: (a @ b) @ (c @ d),
                 ((64, 32), (32, 48), (48, 16), (16, 80)), id="right operand is computed"),
])
def test_row_block_rejects(fn, shapes):
    assert not row_block.legal(_program(fn, *shapes, names=["a", "b", "c", "d"][:len(shapes)]))


# ---------------------------------------------------------------------------
# One GPU: every mainloop and epilogue class, ragged and aligned shapes.


def _gemm(a, b):
    return a @ b.t()


def _gemm_gelu(a, b):
    return _gelu(a @ b.t()).to(BF16)


def _gemm_norm(a, b, g):
    return _rmsnorm(a @ b.t(), g)


def _gemm_row_major(a, w):
    return a @ w


def _build(fn, xs, cfg, rows=None):
    prog = _program(fn, *(x.shape for x in xs))
    prog = strategy.prepare(prog, api.device_limits())
    (c, ) = prog.contracts()
    return prog, api.build(prog, Strategy({c.out: cfg}, {}, rows=rows or {}), configs=GFX950)


def _check(plan, prog, fn, xs):
    # Outputs start as NaN: memory that held the reference must not pass for a result.
    refs = api._flat(fn(*xs))
    ratio, why = api.check_outputs(api.run_poisoned(plan, xs), refs, api.output_tolerances(prog))
    assert ratio <= 1, why


@gpu
@pytest.mark.parametrize("m, n, k", [(1024, 512, 256), (1000, 500, 256)])
@pytest.mark.parametrize("mainloop, bm, bn, bk", [(gfx950.LDS, 256, 256, 64), (gfx950.LDS, 128, 128, 64),
                                                  (gfx950.REGISTER, 128, 128, 64), (gfx950.ATEN, 256, 256, 64)])
@pytest.mark.parametrize("fn", [_gemm, _gemm_gelu, _gemm_norm])
def test_gemm_with_epilogue(fn, mainloop, bm, bn, bk, m, n, k):
    torch.manual_seed(0)
    xs = [torch.randn(m, k, dtype=BF16, device="cuda"), torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5]
    if fn is _gemm_norm:
        xs.append(torch.rand(n, dtype=BF16, device="cuda") + 0.5)
    prog, plan = _build(fn, xs, GemmConfig(bm, bn, bk, mainloop=mainloop, group_m=4, epi_warps=8))
    _check(plan, prog, fn, xs)


@gpu
def test_small_operand_is_packed_for_direct_lds_loads():
    torch.manual_seed(0)
    xs = [torch.randn(8192, 256, dtype=BF16, device="cuda"), torch.randn(256, 256, dtype=BF16, device="cuda") / 16]
    prog, plan = _build(_gemm_row_major, xs, GemmConfig(256, 256, 64, mainloop=gfx950.LDS, group_m=4, epi_warps=8))
    assert "w_packed = w.t().contiguous()" in plan.source
    _check(plan, prog, _gemm_row_major, xs)


@gpu
@pytest.mark.parametrize("rows", [RowConfig("resident", warps=8), RowConfig("chunked", 1, 512, 1, 2)])
def test_wide_rows_after_a_gemm(rows):
    torch.manual_seed(0)
    xs = [torch.randn(48, 256, dtype=BF16, device="cuda"), torch.randn(8192, 256, dtype=BF16, device="cuda") / 16]
    xs.append(torch.rand(8192, dtype=BF16, device="cuda") + 0.5)
    prog = strategy.prepare(_program(_gemm_norm, *(x.shape for x in xs)), api.device_limits())
    (c, ) = prog.contracts()
    cfg = GemmConfig(256, 256, 64, mainloop=gfx950.ATEN, epi_warps=8)
    plan = api.build(prog, Strategy({c.out: cfg}, {}, rows={c.out: rows}), configs=GFX950)
    _check(plan, prog, _gemm_norm, xs)


def _block_plan(fn, xs, cfg):
    from torch.fx.experimental.proxy_tensor import make_fx

    prog = api.canonicalize(api.from_graph(make_fx(fn)(*xs)))
    island = comm.Island(prog, Strategy({}, block=cfg))
    return prog, comm.build(prog, comm.CommStrategy((island, )), None, GFX950)


def _random(shapes, seed=0):
    generator = torch.Generator("cuda").manual_seed(seed)
    return [torch.randn(s, device="cuda", generator=generator).to(BF16) / s[-1]**0.5 for s in shapes]


@gpu
@pytest.mark.parametrize("fn, shapes", [(_norm_mlp, _mlp_shapes), (_norm_qkv, _qkv_shapes)])
@pytest.mark.parametrize("cfg", [row_block.BlockConfig(64, 64, 8, 32), row_block.BlockConfig(32, 128, 4, 16)])
def test_row_block_at_every_row_count(fn, shapes, cfg):
    prog, plan = _block_plan(fn, _random(shapes(1024)), cfg)
    kernels = {plan.lowered.launches[0].kernel.render()}
    for m in (1024, 1000, 1001, 7, 2):
        xs = _random(shapes(m), seed=m)
        at = api.resized(plan, [x.shape for x in xs])
        kernels.add(at.lowered.launches[0].kernel.render())
        _check(at, prog, fn, xs)
    # Whole and ragged row counts: every other size runs a kernel that is already compiled.
    assert len(kernels) == 2


@gpu
def test_offsets_are_64_bit_past_2_31_elements():
    # Lowered only: the hidden value has 2**31 + 100 elements.
    _, plan = _block_plan(_norm_mlp, _random(_mlp_shapes(64)), row_block.BlockConfig())
    assert "tl.int64" not in plan.source
    rows = 2**31 // 100 + 1
    (store, ) = [x for x in api.resized(plan, _mlp_shapes(rows)).source.splitlines() if "tl.int64" in x]
    assert "tl.store" in store


@gpu
@pytest.mark.parametrize("fn, name", _UNARY)
def test_fast_unary_forms_pass_on_the_device(fn, name):

    def graph(a, b):
        return fn(a @ b).to(BF16)

    (found, ) = rewrite.verified_unary(_program(graph, (64, 32), (32, 48)), gfx950.unary_tables)
    assert name in _fns(found.program)


# ---------------------------------------------------------------------------
# Two GPUs: each realization of an exchange, called back to back on different inputs.

_T, _H, _K, _N, _WORLD = 1024, 1024, 256, 512, 2


def _sharded(group):

    def graph(a, w, h, g, q):
        c10d = torch.ops._c10d_functional
        y = _wait(c10d.reduce_scatter_tensor(a @ w.t(), "sum", _WORLD, group))
        s = h + _rmsnorm(y, g)
        return s, _wait(c10d.all_gather_into_tensor(_rmsnorm(s, g), _WORLD, group)) @ q.t()

    return graph


def _gathered_once(group):
    """One gather read by three GEMMs; the epilogue of one of them reads the output of another."""

    def graph(x, gate, up, k, g):
        y = _wait(torch.ops._c10d_functional.all_gather_into_tensor(_rmsnorm(x, g), _WORLD, group))
        return torch.nn.functional.silu(y @ gate.t()) * (y @ up.t()), y @ k.t()

    return graph


def _small_all_reduce(group):

    def graph(a, w, h, g):
        return h + _rmsnorm(_wait(torch.ops._c10d_functional.all_reduce(a @ w.t(), "sum", group)), g)

    return graph


E = comm.EdgeConfig
_SHARDED_EDGES = {
    "separate": (E(), E()),
    "epilogue": (E(comm.EPILOGUE, 128, 1), E()),
    # The all-gather's launch replaces one launch and the epilogue's too: their epoch counters must differ.
    "epilogue+pipelined": (E(comm.EPILOGUE, 128, 1), E(comm.PIPELINED, 32, 8, ready_steps=8)),
    "pipelined": (E(comm.PIPELINED, 32, 8, group_m=1), E(comm.PIPELINED, 32, 8, ready_steps=8)),
    "pipelined, grouped rows": (E(comm.PIPELINED, 16, 8, group_m=4), E(comm.PIPELINED, 16, 8, ready_steps=16)),
    "pipelined by tile": (E(comm.PIPELINED, 16, 8, group_m=4, by_tile=True), E(comm.PIPELINED, 32, 8, group_m=4)),
    "one tile row at a time": (E(comm.PIPELINED, 32, 8, by_tile=True), E(comm.PIPELINED, 16, 8, group_m=2)),
}

_GATHERED_ONCE_EDGES = {
    "separate": (E(), ),
    "pipelined": (E(comm.PIPELINED, 16, 8, ready_steps=8), ),
    "pipelined, grouped rows": (E(comm.PIPELINED, 32, 8, group_m=4, ready_steps=8), ),
}


def _rank_inputs(rank, small):
    shared = torch.Generator("cuda").manual_seed(0)
    own = torch.Generator("cuda").manual_seed(rank + 1)
    d = dict(dtype=BF16, device="cuda")
    t = 32 if small else _T
    a = torch.randn(t, _K, **d, generator=own)
    w = torch.randn(_H, _K, **d, generator=shared) / 16
    h = torch.randn(t if small else _T // _WORLD, _H, **d, generator=shared)
    g = torch.rand(_H, **d, generator=shared) + 0.5
    q = torch.randn(_N, _H, **d, generator=shared) / 32
    return (a, w, h, g) if small else (a, w, h, g, q)


def _run_edges(fn, xs, edges, group):
    prog = _program(fn, *(x.shape for x in xs))
    prog = api.canonicalize(prog)
    runtime = comm.CommRuntime(comm._offsets(prog)[1], group)

    def island(part):
        cfg = GemmConfig(256, 256, 64, mainloop=gfx950.ATEN)
        return comm.Island(part, Strategy({c.out: cfg for c in part.contracts()}, {}))

    picks = tuple(map(island, comm.islands(prog)))
    tols = api.output_tolerances(prog)
    other = [x.roll(1, 0) if x.dim() == 2 else x for x in xs]
    refs = [api._flat(fn(*xs)), api._flat(fn(*other))]
    for name, configs in edges.items():
        plan = comm.build(prog, comm.CommStrategy(picks, dict(zip([e.out for e in prog.exchanges()], configs))),
                          runtime, GFX950)
        outs = [api.run_poisoned(plan, xs), plan(*other), plan(*xs), plan(*other)]
        for i, out in enumerate(outs):
            ratio, why = api.check_outputs(out, refs[i % 2], tols)
            assert ratio <= 1, f"{name}, call {i}: {why}"


def _program_and_picks(fn, xs):
    prog = api.canonicalize(_program(fn, *(x.shape for x in xs)))
    cfg = GemmConfig(256, 256, 64, mainloop=gfx950.ATEN)
    return prog, tuple(comm.Island(p, Strategy({c.out: cfg for c in p.contracts()}, {})) for p in comm.islands(prog))


def _run_counters_past_their_limit(group, xs):
    """The flags count calls in an int32, which wraps around: every call still waits for its own data."""
    fn = _sharded(group.group_name)
    prog, picks = _program_and_picks(fn, xs)
    runtime = comm.CommRuntime(comm._offsets(prog)[1], group, scratch=False)
    other = [x.roll(1, 0) if x.dim() == 2 else x for x in xs]
    pieces = (E(), E(comm.PIPELINED, 32, 8, ready_steps=8))
    tiles = (E(comm.PIPELINED, 32, 8, group_m=4, by_tile=True), E())
    for edges, per_call in ((pieces, 32), (tiles, 1)):
        plan = comm.build(prog, comm.CommStrategy(picks, dict(zip([e.out for e in prog.exchanges()], edges))), runtime,
                          GFX950)
        want = [[o.clone() for o in plan(*v)] for v in (xs, other)]
        start = 2**31 // per_call - 3
        torch.cuda.synchronize()
        for epochs in runtime._epochs.values():
            epochs.fill_(start)
        runtime._flag_words.fill_((start * per_call + 2**31) % 2**32 - 2**31)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        for i in range(8):
            for got, ref in zip(plan(*(xs, other)[i % 2]), want[i % 2]):
                assert torch.equal(got, ref), f"call {i} from {start}"


def _run_two_streams(group, xs):
    fn = _sharded(group.group_name)
    prog, picks = _program_and_picks(fn, xs)
    runtime = comm.CommRuntime(comm._offsets(prog)[1], group, scratch=False)
    edges = (E(comm.PIPELINED, 32, 8, group_m=4, by_tile=True), E(comm.PIPELINED, 32, 8, ready_steps=8))
    plan = comm.build(prog, comm.CommStrategy(picks, dict(zip([e.out for e in prog.exchanges()], edges))), runtime,
                      GFX950)
    other = [x.roll(1, 0) if x.dim() == 2 else x for x in xs]
    want = [[o.clone() for o in plan(*v)] for v in (xs, other)]
    side = torch.cuda.Stream()
    for _ in range(20):
        first = plan(*xs)
        with torch.cuda.stream(side):
            second = plan(*other)
        torch.cuda.synchronize()
        assert all(torch.equal(a, b) for a, b in zip([*first, *second], [*want[0], *want[1]]))


def _run_failures(group, rank, xs):
    """A failure on one rank, or of one kernel, costs a candidate; it neither ends the search nor blocks a peer."""
    fn = _sharded(group.group_name)
    prog, _ = _program_and_picks(fn, xs)
    build, calls = comm.build, []

    def fails_once(*args):
        calls.append(None)
        if rank == 1 and len(calls) == 2:
            raise RuntimeError("no luck")
        return build(*args)

    def pick(part, *_):
        cfg = GemmConfig(256, 256, 64, mainloop=gfx950.ATEN)
        return comm.Island(part, Strategy({c.out: cfg for c in part.contracts()}, {}))

    refs = api._flat(fn(*xs))
    with unittest.mock.patch.object(comm, "_tune", pick):
        with unittest.mock.patch.object(comm, "build", fails_once):
            plan = comm.compile_program(prog, fn, refs, api.output_tolerances(prog), xs)
        assert any(("no luck" if rank else "another rank") in why for _, why in plan.rejections)
        with tempfile.TemporaryDirectory() as d:
            text = "".join(open(path).read() for path in api.dump(plan, d) if path.endswith("plan.txt"))
        assert "island 0" in text and "exchange" in text
        # K = 200: no direct-to-LDS load of the pipelined GEMMs compiles. The other candidates still run.
        a, w, h, g, q = xs
        small = (a[:, :200].contiguous(), w[:, :200].contiguous(), h, g, q)
        prog, _ = _program_and_picks(fn, small)
        plan = comm.compile_program(prog, fn, api._flat(fn(*small)), api.output_tolerances(prog), small)
        assert plan.timings
    with unittest.mock.patch.object(comm, "_PROBE_MS", 0.0):
        f = functools.partial(plan, *small)
        # No round is undisturbed: the time is unknown where that matters.
        assert comm.bench_ms(f, group, plan.lowered.runtime, tries=1, strict=True) == float("inf")
        assert comm.bench_ms(f, group, plan.lowered.runtime, tries=1) < float("inf")


def _worker(rank, init, case):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init}", rank=rank, world_size=_WORLD,
                            timeout=datetime.timedelta(seconds=120))
    group = dist.group.WORLD
    if case == "tp to sp" or case.startswith("different"):
        _run_tensor_parallel_model(group.group_name, rank, case)
    elif case == "counters":
        _run_counters_past_their_limit(group, _rank_inputs(rank, False))
    elif case == "two streams":
        _run_two_streams(group, _rank_inputs(rank, False))
    elif case == "failures":
        _run_failures(group, rank, _rank_inputs(rank, False))
    elif case == "sharded":
        _run_edges(_sharded(group.group_name), _rank_inputs(rank, False), _SHARDED_EDGES, group)
    elif case == "gathered once":
        # Neither the rows of a rank nor the columns are whole tiles.
        d = dict(dtype=BF16, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
        weights = [torch.randn(n, _H, **d) / 32 for n in (640, 640, 128)]
        x = torch.randn(576, _H, dtype=BF16, device="cuda", generator=torch.Generator("cuda").manual_seed(rank + 1))
        xs = (x, *weights, torch.rand(_H, **d) + 0.5)
        _run_edges(_gathered_once(group.group_name), xs, _GATHERED_ONCE_EDGES, group)
    elif case == "small":
        edges = {f"{w} waves": (E(comm.EPILOGUE, 256, w), ) for w in (1, 4, 8)}
        _run_edges(_small_all_reduce(group.group_name), _rank_inputs(rank, True), edges, group)
    else:
        # The whole search: rewrites, islands, exchanges and its own checks.
        a, w, h, g, q = _rank_inputs(rank, False)
        h = torch.randn(_T, _H, dtype=BF16, device="cuda", generator=torch.Generator("cuda").manual_seed(9))
        plan = api.compose(_tensor_parallel(group.group_name), (a, w, h, g, q))
        labels = [name for name, _ in plan.timings if name.startswith("final")]
        assert any("as-traced" in x for x in labels) and any("owners' rows" in x for x in labels)
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)  # no collective teardown


def _run_tensor_parallel_model(group, rank, case):
    """Two tensor-parallel layers through Inductor with their rows sharded, or refused if the ranks do not agree."""
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the pass
    from triton.language.extra.tlx.inductor import tlx_config
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    a, w, _, g, _ = _rank_inputs(rank, False)
    up = torch.randn(_K, _H, dtype=BF16, device="cuda", generator=torch.Generator("cuda").manual_seed(rank)) / 32
    h = torch.randn(_T, _H, device="cuda", generator=torch.Generator("cuda").manual_seed(7))
    later = h + rank
    if case == "different row" and rank:
        h.view(torch.int32)[5, 900] += 1
    if case == "different norm weight":
        g = g * (1 + 0.5 * rank)

    def model(h):
        for _ in range(2):
            y = torch.nn.functional.silu(_rmsnorm(h, g) @ up.t()) @ w.t()
            h = h + _rmsnorm(_wait(torch.ops._c10d_functional.all_reduce(y, "sum", group)), g)
        return h

    rewritten = []
    shard_rows = next_autofuse.shard_rows
    with torch.no_grad(), tlx_config.patch(next_autofuse=True, next_shard_rows=True), unittest.mock.patch.object(
            next_autofuse, "shard_rows", lambda graph: rewritten.append(shard_rows(graph)) or rewritten[-1]):
        fn = torch.compile(model, options=_ALLOW)
        if case == "different later":
            # The race takes minutes and is not under test: Inductor's collectives run the sharded graph.
            with unittest.mock.patch.object(next_autofuse, "autofuse", lambda graph: 0):
                fn(h)
            with tlx_config.patch(next_check_ranks=True), pytest.raises(RuntimeError, match="different values"):
                fn(later)
            return
        if case != "tp to sp":
            # Rows without a single owner must not be sharded silently.
            with pytest.raises(RuntimeError, match="different values"):
                fn(h)
            return
        got = [fn(h), fn(h)]
        want = model(h)
    assert rewritten[0] == 2
    for out in got:
        assert (out - want).norm() <= 2e-2 * want.norm()


def _count(queue):
    queue.put(torch.cuda.device_count() if is_hip_cdna4() else 0)


def _context():
    """Fork while this process has no CUDA state; otherwise a server that imports this file by name."""
    if not torch.cuda.is_initialized():
        return "fork"
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.append(here)
    mp.set_forkserver_preload(["torch", "triton"])
    return "forkserver"


@pytest.mark.parametrize("case", [
    "sharded", "gathered once", "small", "search", "tp to sp", "different row", "different norm weight",
    "different later", "counters", "two streams", "failures"
])
def test_exchanges(case):
    method = _context()
    worker, count = _worker, _count
    if method == "forkserver":
        module = importlib.import_module(pathlib.Path(__file__).stem)
        worker, count = module._worker, module._count
    queue = mp.get_context(method).SimpleQueue()
    probe = mp.get_context(method).Process(target=count, args=(queue, ))
    probe.start()
    gpus = queue.get()
    probe.join()
    if gpus < _WORLD:
        pytest.skip("requires two gfx950 GPUs")
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(worker, args=(os.path.join(d, "pg"), case), nprocs=_WORLD, start_method=method)


# ---------------------------------------------------------------------------
# Inductor: regions found in a post-grad graph.


class _Layers(torch.nn.Module):

    def __init__(self, n=256, hidden=512):
        super().__init__()
        d = dict(dtype=BF16, device="cuda")
        self.up, self.down = (torch.nn.Parameter(torch.randn(*s, **d) / s[1]**0.5) for s in ((hidden, n), (n, hidden)))
        self.scale = torch.nn.Parameter(torch.rand(n, **d) + 0.5)

    def layer(self, h):
        z = _rmsnorm(h, self.scale)
        return h + _rmsnorm(_gelu(z @ self.up.t()).to(BF16) @ self.down.t(), self.scale)

    def forward(self, h):
        # ``sin`` is an op the front end does not model: two regions that compute the same thing.
        return self.layer(torch.sin(self.layer(h)))


@gpu
def test_autofuse_finds_regions_and_keeps_the_result():
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the pass
    from triton.language.extra.tlx.inductor import tlx_config
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    torch.manual_seed(0)
    model, h = _Layers(), torch.randn(2048, 256, device="cuda")
    next_autofuse.DECISIONS.clear()
    with torch.no_grad(), tlx_config.patch(next_autofuse=True):
        fn = torch.compile(model, options=_ALLOW)
        got = [fn(h), fn(h)]
    # One decision for both layers: a region's identity is what it computes.
    (decision, ) = next_autofuse.DECISIONS.values()
    assert decision.plan is not None and decision.winner in ("torchtlx_next", "inductor")
    with torch.no_grad():
        want = model(h)
    for out in got:
        assert (out - want).norm() <= 2e-2 * want.norm()


def test_a_late_reader_joins_the_region_of_its_gather():
    from torch.fx.experimental.proxy_tensor import make_fx
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    c10d = torch.ops._c10d_functional

    def fn(x, q, gate, o):
        y = c10d.wait_tensor(c10d.all_gather_into_tensor(x + x, 2, "g"))
        a = torch.sin(y @ q.t())  # stands for attention, which the front end does not model
        return ((y @ gate.t()) * a) @ o.t()

    d = dict(device="cuda", dtype=BF16)
    with torch._subclasses.FakeTensorMode():
        gm = make_fx(fn)(torch.empty(64, 32, **d), *(torch.empty(*s, **d) for s in ((16, 32), (16, 32), (32, 16))))
    first, second = next_autofuse._partitions(gm.graph)
    assert [sum(n.target is torch.ops.aten.mm.default for n in p) for p in (first, second)] == [2, 1]


@gpu
def test_autofuse_with_symbolic_rows():
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the pass
    from triton.language.extra.tlx.inductor import tlx_config
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    torch.manual_seed(0)
    model = _Layers()
    next_autofuse.DECISIONS.clear()
    with torch.no_grad(), tlx_config.patch(next_autofuse=True):
        fn = torch.compile(model, options=_ALLOW, dynamic=True)
        for rows in (4096, 4095, 4096, 130, 3):
            h = torch.randn(rows, 256, device="cuda")
            out, want = fn(h), model(h)
            assert (out - want).norm() <= 2e-2 * want.norm()
    # One search for all sizes.
    assert len(next_autofuse.DECISIONS) == 1


@gpu
def test_autofuse_reads_column_ranges_in_place():
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the pass
    from triton.language.extra.tlx.inductor import tlx_config
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    torch.manual_seed(0)
    n, f = 512, 1024
    up, down = (torch.randn(*s, dtype=BF16, device="cuda") / s[1]**0.5 for s in ((2 * f, n), (n, f)))
    h = torch.randn(2048, n, dtype=BF16, device="cuda")

    def model(h):
        u = h @ up.t()
        return h + (torch.nn.functional.silu(u[:, :f]) * u[:, f:]) @ down.t()

    decide = next_autofuse._decide

    def next_wins(*args):
        decision = decide(*args)
        assert decision.plan is not None, decision.note
        decision.run, decision.winner = decision.plan, "torchtlx_next"
        return decision

    next_autofuse.DECISIONS.clear()
    with torch.no_grad(), tlx_config.patch(next_autofuse=True), unittest.mock.patch.object(
            next_autofuse, "_decide", next_wins):
        fn = torch.compile(model, options=_ALLOW)
        got, want = [fn(h), fn(h)], model(h)
    views = [v for source, _ in next_autofuse.DECISIONS for v in next_autofuse._views(source) or []]
    assert [0, 0, f, 2 * f] in views and [0, f, 2 * f, 2 * f] in views
    for out in got:
        assert (out - want).float().norm() <= 2e-2 * want.float().norm()


@gpu
@pytest.mark.parametrize("first", [0, 1])
def test_autofuse_region_between_other_kernels(first):
    """1100 columns are a width Inductor pads in its own buffers; a view from element 1 is not 16-byte aligned."""
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the pass
    from triton.language.extra.tlx.inductor import tlx_config
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    torch.manual_seed(0)
    m, n, k = 512, 1100, 256
    flat = torch.randn(m * k + first, dtype=BF16, device="cuda")
    up = torch.randn(n, k, dtype=BF16, device="cuda") / k**0.5

    def model(flat):
        return torch.sin(_gelu(flat[first:].view(m, k) @ up.t()).to(BF16)).cumsum(0)

    decide = next_autofuse._decide

    def next_wins(*args):
        decision = decide(*args)
        assert decision.plan is not None, decision.note
        decision.run, decision.winner = decision.plan, "torchtlx_next"
        return decision

    next_autofuse.DECISIONS.clear()
    with torch.no_grad(), tlx_config.patch(next_autofuse=True), unittest.mock.patch.object(
            next_autofuse, "_decide", next_wins):
        got = torch.compile(model, options=_ALLOW)(flat)
    assert next_autofuse.DECISIONS
    want = model(flat)
    assert (got - want).float().norm() <= 2e-2 * want.float().norm()


def test_sharding_leaves_a_reduced_vector_alone():
    from torch.fx.experimental.proxy_tensor import make_fx
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    c10d = torch.ops._c10d_functional
    with _one_rank_group() as group, torch._subclasses.FakeTensorMode():
        gm = make_fx(lambda x: c10d.wait_tensor(c10d.all_reduce(x, "sum", group)) * 2)(torch.empty(
            8192, dtype=BF16, device="cuda"))
        before = str(gm.graph)
        assert next_autofuse.shard_rows(gm.graph) == 0 and str(gm.graph) == before


def test_rows_stay_on_all_ranks_if_an_operand_may_differ():
    from torch.fx.experimental.proxy_tensor import make_fx
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    c10d = torch.ops._c10d_functional

    def noisy(x, h):
        return c10d.wait_tensor(c10d.all_reduce(x, "sum", group)) * (h + torch.rand_like(h))

    def equal(x, h, g):
        return c10d.wait_tensor(c10d.all_reduce(x, "sum", group)) * (h * g)

    with _one_rank_group() as group, torch._subclasses.FakeTensorMode():
        x, g = torch.empty(256, 64, dtype=BF16, device="cuda"), torch.empty(64, dtype=BF16, device="cuda")
        assert next_autofuse.shard_rows(make_fx(noisy)(x, x).graph) == 0
        graph = make_fx(equal)(x, x, g).graph
        assert next_autofuse.shard_rows(graph) == 1
        (own, ) = [n for n in graph.nodes if n.target is torch.ops.tlx.own_rows.default]
    # The check covers what the operand is made of, not the summed values.
    assert own.args[-1] == [n for n in graph.nodes if n.op == "placeholder"][1:]


def test_a_decision_belongs_to_its_mode_and_process_group():
    from triton.language.extra.tlx.inductor.passes import next_autofuse

    decision = next_autofuse.Decision(None, "inductor", group="old")
    with unittest.mock.patch.dict(next_autofuse.DECISIONS, {("source", "allow"): decision}, clear=True):
        with unittest.mock.patch.object(next_autofuse, "_group", lambda source: "old"):
            assert next_autofuse._decided("source", "allow") is decision
            assert next_autofuse._decided("source", "off") is None
        with unittest.mock.patch.object(next_autofuse, "_group", lambda source: "new"):
            assert next_autofuse._decided("source", "allow") is None


def _graph(fn, *inputs):
    from torch.fx.experimental.proxy_tensor import make_fx

    return make_fx(fn)(*inputs)


@gpu
def test_a_transposed_output_that_a_later_gemm_reads():

    def fn(a, b, c):
        y = a @ b.t()
        return y.t(), _gelu(y).to(BF16) @ c.t()

    torch.manual_seed(0)
    xs = [torch.randn(*s, dtype=BF16, device="cuda") / s[1]**0.5 for s in ((2048, 4096), (3072, 4096), (2048, 3072))]
    for got, want in zip(api.compile_graph(_graph(fn, *xs), xs)(*xs), fn(*xs)):
        assert got.shape == want.shape and (got - want).float().norm() <= 2e-2 * want.float().norm()


@gpu
def test_a_candidate_that_cannot_be_timed_is_rejected():
    torch.manual_seed(0)
    xs = [torch.randn(*s, dtype=BF16, device="cuda") / s[1]**0.5 for s in ((512, 256), (384, 256))]
    bench, calls = api.bench, []

    def first_fails(*args):
        calls.append(None)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("no memory")
        return bench(*args)

    with unittest.mock.patch.object(api, "bench", first_fails):
        plan = api.compile_graph(_graph(lambda a, b: _gelu(a @ b.t()).to(BF16), *xs), xs)
    assert len(calls) > 1 and any("no memory" in why for _, why in plan.rejections)


# ---------------------------------------------------------------------------
# Attention.


def _attention(q, k, v, window):
    t, group = q.shape[2], q.shape[1] // k.shape[1]
    k, v = (x[:, :, None].expand(-1, -1, group, -1, -1).reshape(q.shape) for x in (k, v))
    mask = None
    if window:
        i = torch.arange(t, device=q.device)
        ago = i[:, None] - i
        mask = (ago >= 0) & (ago < window)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
    return out.transpose(1, 2).reshape(t, -1)


@gpu
@pytest.mark.parametrize("window", [0, 300])
def test_attention_runs_on_tlx_ops(window):
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the pass
    from triton.language.extra.tlx.inductor import tlx_config
    from triton.language.extra.tlx.inductor.passes import next_attention

    torch.manual_seed(0)
    q, k, v = (torch.randn(1, h, 1000, 128, dtype=BF16, device="cuda") for h in (4, 2, 2))
    calls = []

    def run(q, k, v, window, scale, rows_first):
        calls.append((k.shape[1], window, rows_first))
        return run_attention(q, k, v, window, scale, rows_first)

    run_attention = next_attention.run_attention
    with torch.no_grad(), tlx_config.patch(next_attention=True), unittest.mock.patch.object(
            next_attention, "_wins",
            lambda *args: True), unittest.mock.patch.object(next_attention, "run_attention", run):
        got = torch.compile(_attention, dynamic=False, options=_ALLOW)(q, k, v, window)
    # K/V unexpanded, the window read off the mask, rows first without a copy.
    assert calls == [(2, window, True)]
    want = _attention(q.float(), k.float(), v.float(), window)
    assert (got - want).norm() <= 1e-2 * want.norm()


def test_a_mask_that_is_not_a_window_is_left_alone():
    from triton.language.extra.tlx.inductor.passes.next_attention import _window

    ago = torch.arange(64)[:, None] - torch.arange(64)
    band = (ago >= 0) & (ago < 10)
    assert _window(band) == 10 and _window(torch.where(band, 0.0, float("-inf")).expand(2, 4, 64, 64)) == 10
    hole = band.clone()
    hole[40, 35] = False
    assert _window(hole) is None and _window(ago < 10) is None and _window(torch.where(band, 0.0, -1.0)) is None


def test_attention_that_cannot_be_timed_stays_with_aten():
    from triton.language.extra.tlx.inductor.passes import next_attention

    with unittest.mock.patch.object(next_attention, "_race", side_effect=torch.OutOfMemoryError):
        assert not next_attention._wins(next_attention._FLASH, (1, 4, 77, 128), (1, 2, 77, 128), BF16, 0)
