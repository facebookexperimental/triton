"""Launch plans for an explicit gfx1250 target: no GPU, no fake device.

The plans come from the public wrappers' own validation and dispatch, so these
tests also pin that a compile-only caller can't accept inputs the live op
would reject. Nothing here launches anything, and nothing claims a launch
would succeed.
"""

import dataclasses
import itertools
import os
import sys
import unittest

import torch
from triton.language.extra.tlx.hw.target import explicit_target, target_for_device
from triton.tlx.ops import _catalog, InvalidInput, UnsupportedOp
from triton.tlx.ops import (_flash_attn_launch_plan, _flash_attn_mxfp8_launch_plan, _grouped_gemm_launch_plan,
                            _mm_mxfp_launch_plan, _moe_launch_plan, _paged_attention_decode_launch_plan,
                            _paged_attention_prefill_launch_plan, _paged_prefill_launch_plan, _router_gemm_launch_plan)
from triton.tlx.ops._catalog import impl_for
from triton.tlx.ops.kernels.flash_attn.gfx1250 import _attn_fwd_tdm_pipelined_launch_plan
from triton.tlx.ops.kernels.flash_attn_mxfp8 import gfx1250 as mxfp8
from triton.tlx.ops.kernels.moe.gfx1250 import _moe_launch_plan as _moe_kernel_plan, pick_config as _moe_pick_config

from triton.tlx.ops.kernels.paged_prefill import gfx1250 as paged, gfx1250_wmma as paged_wmma

# Test inputs, not a claim about a real part: parts and partitions report
# different CU counts, which is why explicit_target makes the caller supply one.
TARGET = explicit_target("gfx1250", num_cus=96, lds_bytes=320 * 1024)


def _compile(launch):
    """Compile one planned launch for gfx1250, through Triton's own binder.

    Test-only: the production compile-only path lives with the exporters, and
    TLX can't import it. This is the smallest version that still takes pointer
    alignment, divisibility and constants from Triton rather than a table.
    """
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile, make_backend
    from triton.language import target_info
    from triton.runtime.jit import create_function_from_signature

    jit_fn = launch.kernel
    kwargs = dict(launch.kwargs)
    kwargs.setdefault("debug", jit_fn.debug)
    kwargs.setdefault("sanitize_overflow", False)
    kwargs.setdefault("instrumentation_mode", "")
    kwargs.setdefault("fpsan_homomorphic_casts", False)
    target = GPUTarget("hip", "gfx1250", 32)
    backend = make_backend(target)
    binder = create_function_from_signature(jit_fn.signature, jit_fn.params, backend)
    bound, specialization, options = binder(*launch.args, **kwargs)
    options, signature, constexprs, attrs = jit_fn._pack_args(backend, kwargs, bound, specialization, options)
    source = ASTSource(jit_fn, signature, constexprs, attrs)
    previous = target_info.current_target

    def current_target():
        return target

    current_target.__triton_builtin__ = True
    target_info.current_target = current_target
    try:
        return triton_compile(source, target=target, options=options.__dict__)
    finally:
        target_info.current_target = previous


def _attention(batch=2, heads=4, seqlen=512, dim=128):
    return tuple(torch.empty((batch, heads, seqlen, dim), dtype=torch.bfloat16) for _ in range(3))


def _tutorial():
    # Tutorials ship as resources, not modules: find the directory beside the
    # tlx package and import by bare name, as the exporter does.
    import triton.language.extra.tlx as tlx_pkg

    for base in getattr(tlx_pkg, "__path__", []):
        candidate = os.path.join(base, "tutorials")
        if os.path.isdir(candidate):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
            break
    import amd_grouped_gemm_gfx1250

    return amd_grouped_gemm_gfx1250


def _grouped():
    group_a = [torch.empty((m, 256), dtype=torch.float16) for m in (256, 512)]
    group_b = [torch.empty((256, 256), dtype=torch.float16).T for _ in group_a]
    return group_a, group_b


def _paged_bf16(lengths, query_length=1, *, packed=False, kv_heads=2):
    pages = max(1, (max(lengths) + 63) // 64)
    blocks = len(lengths) * pages + 3
    cache = (blocks, kv_heads, 8, 64, 8) if packed else (blocks, kv_heads, 64, 64)
    table = torch.arange(len(lengths) * pages, dtype=torch.int32).reshape(len(lengths), pages)
    return (torch.empty((len(lengths) * query_length, kv_heads * 8, 64),
                        dtype=torch.bfloat16), torch.empty(cache, dtype=torch.bfloat16),
            torch.empty(cache, dtype=torch.bfloat16), torch.tensor(lengths, dtype=torch.int32), table)


def _paged_fp8(lengths, query_length=1, *, q_heads=16, kv_heads=2, dim=64, page=64, fp8_query=False):
    pages = max(1, (max(lengths) + page - 1) // page)
    blocks = len(lengths) * pages + 3
    table = torch.arange(len(lengths) * pages, dtype=torch.int32).reshape(len(lengths), pages)
    query = torch.empty((len(lengths) * query_length, q_heads, dim),
                        dtype=torch.float8_e4m3fn if fp8_query else torch.bfloat16)
    caches = (torch.empty((blocks, kv_heads, dim // 16, page, 16), dtype=torch.float8_e4m3fn),
              torch.empty((blocks, kv_heads, page // 16, dim, 16), dtype=torch.float8_e4m3fn))
    scales = dict(k_descale=torch.ones(kv_heads), v_descale=torch.ones(kv_heads))
    if fp8_query:
        scales["q_descale"] = torch.ones(q_heads)
    return (query, *caches, torch.tensor(lengths, dtype=torch.int32), table), scales


def _moe(tokens=40, k=256, i=256, h=384, experts=8, topk=4, norm=True):
    tensors = (
        torch.empty((tokens, k), dtype=torch.bfloat16),
        torch.full((tokens, topk), 1.0 / topk),
        torch.zeros((tokens, topk), dtype=torch.int32),
        torch.empty((experts, 2 * i, k), dtype=torch.bfloat16),
        torch.empty((experts, h, i), dtype=torch.bfloat16),
    )
    return tensors, torch.empty(h, dtype=torch.bfloat16) if norm else None


def _assert_declared(test, plan):
    """Every direct tensor argument is declared once, and no tensor takes two slots."""
    for launch in plan.launches:
        test.assertIsInstance(launch.grid, tuple)
        arguments = [value for value in (*launch.args, *launch.kwargs.values()) if isinstance(value, torch.Tensor)]
        test.assertEqual(len({id(tensor) for tensor in arguments}), len(arguments))
        test.assertEqual({id(tensor) for tensor in arguments}, {id(buffer.tensor) for buffer in launch.buffers})
        test.assertEqual(len(launch.buffers), len(arguments))


def _paged_cache(batch, context, kv_heads=2, shuffled=False):
    pages = (context + 63) // 64
    pool = batch * pages + 3
    cache = [torch.zeros((pool, 64, kv_heads, 64), dtype=torch.bfloat16) for _ in range(2)]
    if shuffled:
        k, v = cache
        cache = [
            k.reshape(pool, 64, kv_heads, 8, 8).permute(0, 2, 3, 1, 4).contiguous(),
            v.reshape(pool, 8, 8, kv_heads, 64).permute(0, 3, 1, 4, 2).contiguous()
        ]
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    return *cache, table


def _packed_prefill(q_lens=(0, 8, 65, 513, 769), ctx_lens=(0, 4097, 129, 1025, 2817), kv_heads=2, window=0,
                    shuffled=False, used_dtype=torch.int32):
    """The packed-prefill arguments in the public wrapper's order."""
    q = torch.zeros((sum(q_lens), kv_heads * 8, 64), dtype=torch.bfloat16)
    k, v, table = _paged_cache(len(q_lens), max(ctx_lens, default=0), kv_heads, shuffled)
    cu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
    used = torch.tensor(ctx_lens, dtype=used_dtype)
    out = torch.empty_like(q)
    return (q, k, v, out, cu, max(q_lens, default=0), used, max(ctx_lens,
                                                                default=0), 0.125, True, (window - 1, 0) if window else
            (-1, -1), table, 0, None, None, None)


class ExplicitTargetTest(unittest.TestCase):

    def test_numbers_are_required_and_never_guessed(self):
        self.assertEqual((TARGET.key, TARGET.num_cus, TARGET.lds_bytes), ("gfx1250", 96, 320 * 1024))
        self.assertTrue(TARGET.explicit and TARGET.is_rocm)
        self.assertFalse(TARGET.has_device)
        with self.assertRaises(TypeError):
            explicit_target("gfx1250", num_cus=96)
        for kwargs in (dict(num_cus=0, lds_bytes=1), dict(num_cus=True, lds_bytes=1), dict(num_cus=96, lds_bytes=-1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                explicit_target("gfx1250", **kwargs)

    def test_nvidia_and_unknown_arches_are_refused(self):
        for key in ("sm100", "gfx9999"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                explicit_target(key, num_cus=96, lds_bytes=320 * 1024)

    def test_impl_for_checks_capabilities(self):
        _, spec = impl_for("flash_attn", target=TARGET)
        self.assertEqual(spec.arch, "gfx1250")
        with self.assertRaises(ValueError):
            impl_for("flash_attn", "gfx1250", target=TARGET)
        key = ("flash_attn", "gfx1250")
        _catalog._BY_KEY[key] = dataclasses.replace(spec, requires=frozenset({"tma"}))
        try:
            with self.assertRaises(UnsupportedOp):
                impl_for("flash_attn", target=TARGET)
        finally:
            _catalog._BY_KEY[key] = spec


class LaunchPlanTest(unittest.TestCase):

    def test_mm_mxfp(self):
        a = torch.empty((256, 256), dtype=torch.float8_e4m3fn)
        b = torch.empty((256, 256), dtype=torch.float8_e4m3fn)
        scales = [torch.empty((256, 8), dtype=torch.float8_e8m0fnu) for _ in range(2)]
        plan = _mm_mxfp_launch_plan(a, scales[0], b, scales[1], target=TARGET)
        (launch, ) = plan.launches
        self.assertEqual(launch.grid, (1, ))
        self.assertIs(plan.outputs, launch.args[2])
        self.assertEqual([buffer.name for buffer in plan.buffers], ["a", "b", "c", "a_scale", "b_scale"])
        # Packed scales, which is what the kernel reads.
        self.assertEqual(tuple(launch.args[3].shape), (2, 1024))
        # "full" tunes nothing for this op, and the CU count reaches the grid.
        big = [
            torch.empty(shape, dtype=dtype)
            for shape, dtype in (((2048, 640), torch.float8_e4m3fn), ((2048, 20), torch.float8_e8m0fnu),
                                 ((1024, 640), torch.float8_e4m3fn), ((1024, 20), torch.float8_e8m0fnu))
        ]

        def grid(num_cus):
            target = explicit_target("gfx1250", num_cus=num_cus, lds_bytes=320 * 1024)
            return _mm_mxfp_launch_plan(*big, target=target, space="full").launches[0].grid

        self.assertEqual((grid(16), grid(96)), ((16, ), (32, )))
        return plan

    def test_grouped_gemm_keeps_the_matrices(self):
        group_a, group_b = _grouped()
        plan = _grouped_gemm_launch_plan(group_a, group_b, target=TARGET)
        (launch, ) = plan.launches
        self.assertEqual([table.arg_index for table in launch.pointer_tables], [0, 1, 2])
        for table, matrices, role in zip(launch.pointer_tables, (group_a, group_b, plan.outputs), ("in", "in", "out")):
            self.assertEqual(launch.args[table.arg_index].dtype, torch.int64)
            self.assertEqual([buffer.role for buffer in table.buffers], [role] * 2)
            for buffer, matrix in zip(table.buffers, matrices):
                self.assertIs(buffer.tensor, matrix)
        self.assertEqual([buffer.name for buffer in plan.buffers], [
            "group_a_ptrs", "group_b_ptrs", "group_c_ptrs", "group_gemm_sizes", "g_lds", "a0", "a1", "b0", "b1", "c0",
            "c1"
        ])
        self.assertEqual(plan.buffers[3].tensor.tolist(), [256, 256, 256, 512, 256, 256])
        return plan

    def test_flash_attn_and_tutorial_launcher(self):
        q, k, v = _attention()
        plan = _flash_attn_launch_plan(q, k, v, target=TARGET)
        (launch, ) = plan.launches
        self.assertIsInstance(launch.grid, tuple)
        self.assertEqual(launch.grid[:2], (2, 4))
        self.assertIs(plan.outputs, launch.args[3])
        with self.assertRaises(InvalidInput):
            _flash_attn_launch_plan(q, k, v, target=TARGET, space="full")
        tutorial = _attn_fwd_tdm_pipelined_launch_plan(q, k, v, 128**-0.5, target=TARGET)
        self.assertEqual(tutorial.outputs.dtype, torch.float32)
        self.assertEqual(tutorial.launches[0].grid, launch.grid)
        return plan, tutorial

    def test_flash_attn_mxfp8_two_launches(self):
        q, k, v = _attention(seqlen=1024)
        plan = _flash_attn_mxfp8_launch_plan(q, k, v, target=TARGET, space="full")
        quantize, attention = plan.launches
        intermediates = [buffer for buffer in plan.buffers if buffer.role == "intermediate"]
        self.assertEqual(len(intermediates), 6)
        for buffer in intermediates:
            self.assertTrue(any(buffer.tensor is arg for arg in quantize.args))
            self.assertTrue(any(buffer.tensor is arg for arg in attention.args))
        self.assertIs(plan.outputs, attention.args[6])
        causal = _flash_attn_mxfp8_launch_plan(q, k, v, causal=True, target=TARGET)
        self.assertIn("sched", [buffer.name for buffer in causal.buffers])
        self.assertIs(causal.launches[1].kwargs["Sched"],
                      next(buffer.tensor for buffer in causal.buffers if buffer.name == "sched"))
        return plan

    def test_causal_schedule_cache_separates_cu_counts(self):
        # Both counts clamp to 16 programs, but they give different XCD counts,
        # and every CPU tensor shares one device.
        q, k, v = _attention(batch=1, heads=1, seqlen=4096)
        plans = []
        for num_cus in (32, 64):
            target = explicit_target("gfx1250", num_cus=num_cus, lds_bytes=320 * 1024)
            plans.append(_flash_attn_mxfp8_launch_plan(q, k, v, causal=True, target=target))
        self.assertEqual({plan.launches[1].grid for plan in plans}, {(16, )})
        self.assertTrue({32, 64} <= {key[-1] for key in mxfp8._SCHED})
        self.assertIsNot(plans[0].launches[1].kwargs["Sched"], plans[1].launches[1].kwargs["Sched"])
        self.assertEqual(mxfp8._NUM_CUS, {})

    def test_paged_attention_decode_bf16(self):
        inputs = _paged_bf16([0, 1, 63, 64, 65, 129, 8193], 7, packed=True)
        plan = _paged_attention_decode_launch_plan(*inputs, query_length=7, target=TARGET)
        partition, reduce = plan.launches
        self.assertEqual([launch.kernel.__name__ for launch in plan.launches], ["_partition", "_reduce"])
        self.assertEqual(
            [buffer.name for buffer in plan.buffers],
            ["query", "key_cache", "value_cache", "block_tables", "context_lens", "partial", "stats", "out"])
        scratch = [buffer for buffer in plan.buffers if buffer.role == "intermediate"]
        self.assertEqual([buffer.name for buffer in scratch], ["partial", "stats"])
        for buffer in scratch:
            self.assertTrue(any(buffer.tensor is arg for arg in partition.args))
            self.assertTrue(any(buffer.tensor is arg for arg in reduce.args))
        self.assertIs(plan.outputs, partition.args[7])
        # The workspace the plan allocated is the one a caller may supply back.
        supplied = _paged_attention_decode_launch_plan(*inputs, query_length=7, out=plan.outputs,
                                                       workspace=tuple(buffer.tensor for buffer in scratch),
                                                       target=TARGET)
        self.assertIs(supplied.launches[0].args[5], scratch[0].tensor)
        # An unsplit plan launches the partition alone, with no workspace.
        unsplit = _paged_attention_decode_launch_plan(*_paged_bf16([0, 1, 63]), target=TARGET)
        (launch, ) = unsplit.launches
        self.assertEqual(launch.args[5:7], (None, None))
        self.assertEqual([buffer.role for buffer in unsplit.buffers], ["in"] * 5 + ["out"])
        # The public wrapper's own validation and the catalog still apply.
        with self.assertRaises(InvalidInput):
            _paged_attention_decode_launch_plan(*inputs, query_length=7, target=TARGET, space="full")
        with self.assertRaises(InvalidInput):
            _paged_attention_decode_launch_plan(
                *(tensor.half() if tensor.is_floating_point() else tensor for tensor in inputs), query_length=7,
                target=TARGET)
        return plan

    def test_paged_attention_decode_packed_fp8(self):
        inputs, scales = _paged_fp8([2304] * 8)
        batched = _paged_attention_decode_launch_plan(*inputs, max_context_len=2304, target=TARGET, **scales)
        self.assertEqual([launch.kernel.__name__ for launch in batched.launches], ["_batched_decode", "_merge"])
        # No query scale for a BF16 query, and the merge reads the workspace
        # the decode launch wrote.
        self.assertIsNone(batched.launches[0].args[5])
        scratch = [buffer for buffer in batched.buffers if buffer.role == "intermediate"]
        self.assertEqual([buffer.name for buffer in scratch], ["partial", "lse"])
        for buffer in scratch:
            self.assertTrue(all(any(buffer.tensor is arg for arg in launch.args) for launch in batched.launches))
        branches = {
            "_vector_decode": (_paged_fp8([0, 1, 31, 97], q_heads=4, kv_heads=4, dim=128,
                                          page=32), dict(max_context_len=97, num_splits=8)),
            "_small_window_decode": (_paged_fp8([2305], q_heads=32,
                                                kv_heads=32), dict(max_context_len=2305, sliding_window=64)),
            "_window_decode": (_paged_fp8([2305], dim=128), dict(max_context_len=2305, sliding_window=128)),
        }
        for name, ((inputs, scales), kwargs) in branches.items():
            with self.subTest(kernel=name):
                plan = _paged_attention_decode_launch_plan(*inputs, target=TARGET, **scales, **kwargs)
                self.assertEqual(plan.launches[0].kernel.__name__, name)
        # An unsplit FP8 query keeps its scale, and no dead workspace pointer.
        inputs, scales = _paged_fp8([2304], fp8_query=True)
        scales["k_descale"] = torch.ones(1)
        unsplit = _paged_attention_decode_launch_plan(*inputs, max_context_len=2304, num_splits=1, target=TARGET,
                                                      **scales)
        (launch, ) = unsplit.launches
        self.assertEqual(launch.kernel.__name__, "_matrix_decode")
        self.assertEqual(launch.args[8:10], (None, None))
        # The plan carries the per-head scale the kernel reads.
        self.assertEqual(tuple(launch.args[3].shape), (2, ))
        self.assertIn("q_scale", [buffer.name for buffer in unsplit.buffers])
        return batched, unsplit

    def test_router_gemm(self):
        gemv = _router_gemm_launch_plan(torch.empty((1, 1024), dtype=torch.bfloat16), torch.empty((128, 1024)),
                                        target=TARGET)
        (launch, ) = gemv.launches
        self.assertEqual(launch.kernel.__name__, "_gemv_kernel")
        self.assertIs(gemv.outputs, launch.args[2])

        x, weight = torch.empty((33, 4096), dtype=torch.bfloat16), torch.empty((128, 4096))
        plan = _router_gemm_launch_plan(x, weight, target=TARGET, space="heuristic")
        self.assertEqual([launch.kernel.__name__ for launch in plan.launches],
                         ["_tdm_tile_kernel", "_reduce_splits_kernel"])
        self.assertEqual([(buffer.name, buffer.role) for buffer in plan.buffers], [("x", "in"), ("weight", "in"),
                                                                                   ("partials", "intermediate"),
                                                                                   ("out", "out")])
        partials = plan.buffers[2].tensor
        self.assertIs(partials, plan.launches[0].args[2])
        self.assertIs(partials, plan.launches[1].args[0])
        self.assertIs(plan.outputs, plan.launches[1].args[1])
        _assert_declared(self, plan)

        # A misaligned view takes the pointer-load fallback, as the live call does.
        flat = torch.empty(x.numel() + 1, dtype=x.dtype)
        fallback = _router_gemm_launch_plan(flat[1:].reshape(x.shape), weight, target=TARGET)
        self.assertEqual(fallback.launches[0].kernel.__name__, "_mfma_kernel")
        empty = _router_gemm_launch_plan(torch.empty((0, 4096), dtype=torch.bfloat16), weight, target=TARGET)
        self.assertEqual(empty.launches, ())
        self.assertEqual(tuple(empty.outputs.shape), (0, 128))
        with self.assertRaises(InvalidInput):
            _router_gemm_launch_plan(x, weight, target=TARGET, space="full")
        return gemv, plan

    def test_moe(self):
        tensors, norm = _moe()
        plan = _moe_launch_plan(*tensors, target=TARGET, expert_start=8, post_norm_weight=norm, space="heuristic")
        self.assertEqual([launch.kernel.__name__ for launch in plan.launches], [
            "_route_count_kernel", "_tile_map_kernel", "_place_rows_kernel", "_bf16_grouped_kernel",
            "_bf16_grouped_kernel", "_finalize_kernel"
        ])
        _assert_declared(self, plan)
        buffers = {buffer.name: buffer for buffer in plan.buffers}
        self.assertEqual(
            [name for name, buffer in buffers.items() if buffer.role == "intermediate"],
            ["pos", "split_sizes", "group_base", "tile_meta0", "tile_meta1", "tile_count", "order", "xs", "inter", "y"])
        # The routing metadata is device output: the plan carries the buffers
        # as the launcher allocated them, counts zeroed and the rest empty.
        self.assertEqual(buffers["split_sizes"].tensor.tolist(), [0] * 8)
        self.assertIs(plan.outputs, plan.launches[-1].args[4])
        self.assertIs(buffers["post_norm_weight"].tensor, norm)
        # H > K here, so stage 2 gets its own output; at H <= K it reuses xs.
        self.assertNotEqual(buffers["y"].tensor.data_ptr(), buffers["xs"].tensor.data_ptr())
        tensors, _ = _moe(k=384, h=256, norm=False)
        reused = _moe_launch_plan(*tensors, target=TARGET)
        _assert_declared(self, reused)
        buffers = {buffer.name: buffer for buffer in reused.buffers}
        self.assertEqual(buffers["y"].tensor.data_ptr(), buffers["xs"].tensor.data_ptr())
        # Without a post-norm the finalize's weight argument is a tensor the
        # kernel never reads, not out a second time.
        self.assertIsNot(reused.launches[-1].args[1], reused.outputs)
        self.assertEqual(reused.launches[-1].args[1].numel(), 1)

        # Stages with different BLOCK_M get a tile map each, named apart.
        tensors, norm = _moe()
        cfg = dict(_moe_pick_config(40), stage2=dict(BLOCK_M=32))
        two_maps = _moe_kernel_plan(*tensors, 8, norm, cfg=cfg, target=TARGET)
        self.assertEqual([launch.kernel.__name__ for launch in two_maps.launches].count("_tile_map_kernel"), 2)
        self.assertIn("stage2_tile_meta0", [buffer.name for buffer in two_maps.buffers])
        _assert_declared(self, two_maps)

        tensors, norm = _moe(tokens=0)
        empty = _moe_launch_plan(*tensors, target=TARGET, post_norm_weight=norm)
        self.assertEqual(empty.launches, ())
        self.assertEqual(tuple(empty.outputs.shape), (0, 384))
        tensors, _ = _moe()
        with self.assertRaises(InvalidInput):
            _moe_launch_plan(*tensors, target=TARGET, space="full")
        return plan

    def test_paged_prefill_plans_both_uniform_kernels(self):
        # A short prompt takes the inferred-layout kernel; a full 512-row
        # prompt takes the explicit WMMA one, from the same selector.
        q = torch.zeros((1, 65, 16, 64), dtype=torch.bfloat16)
        k, v, table = _paged_cache(1, 129)
        inferred = _paged_prefill_launch_plan(q, k, v, table, target=TARGET, kv_length=129)
        (launch, ) = inferred.launches
        self.assertIs(launch.kernel, paged.paged_prefill_kernel)
        self.assertEqual(launch.grid, (3, 16, 1))
        self.assertEqual([buffer.name for buffer in inferred.buffers], ["q", "k", "v", "tables", "out"])
        self.assertEqual([buffer.role for buffer in inferred.buffers], ["in"] * 4 + ["out"])
        self.assertIs(inferred.outputs, launch.args[4])
        self.assertEqual(tuple(inferred.outputs.shape), tuple(q.shape))

        q = torch.zeros((1, 512, 16, 64), dtype=torch.bfloat16)
        k, v, table = _paged_cache(1, 512)
        explicit = _paged_prefill_launch_plan(q, k, v, table, target=TARGET)
        (launch, ) = explicit.launches
        self.assertIs(launch.kernel, paged_wmma.paged_prefill_kernel)
        self.assertEqual(launch.grid, (64, 2, 1))
        bound = dict(zip(launch.kernel.arg_names, launch.args))
        self.assertEqual((bound["BM"], bound["GROUP"], bound["STAGED"]), (64, 8, False))
        # Alignment is read off the tensor: an unaligned contiguous Q keeps
        # the general path, exactly as it would live.
        storage = torch.zeros(q.numel() + 1, dtype=q.dtype)
        unaligned = _paged_prefill_launch_plan(storage[1:].view_as(q), k, v, table, target=TARGET)
        self.assertIs(unaligned.launches[0].kernel, paged.paged_prefill_kernel)
        # A windowed cached prefix shares the packed entry's wave shapes.
        q = torch.zeros((2, 769, 32, 64), dtype=torch.bfloat16)
        k, v, table = _paged_cache(2, 2817, kv_heads=4)
        windowed = _paged_prefill_launch_plan(q, k, v, table, target=TARGET, kv_length=2817, window=2048)
        (launch, ) = windowed.launches
        bound = dict(zip(launch.kernel.arg_names, launch.args))
        self.assertEqual((bound["WINDOW"], bound["BM"], bound["STAGED"], launch.kwargs["waves_per_eu"]),
                         (2048, 128, True, 2))
        with self.assertRaises(InvalidInput):
            _paged_prefill_launch_plan(q, k, v, table, target=TARGET, space="full")
        with self.assertRaises(InvalidInput):
            _paged_prefill_launch_plan(q, k, v, table, target=TARGET, kv_length=100)
        return inferred, explicit

    def test_paged_attention_prefill_ragged_and_empty(self):
        # The runtime-graph lengths from the gfx1250 tests, empty sequence
        # included; the plan needs only the host bounds they imply.
        args = _packed_prefill()
        plan = _paged_attention_prefill_launch_plan(*args, target=TARGET)
        (launch, ) = plan.launches
        self.assertIs(launch.kernel, paged_wmma.packed_prefill_kernel)
        self.assertEqual(launch.grid, (49, 2, 5))
        self.assertEqual([buffer.name for buffer in plan.buffers], ["q", "k", "v", "tables", "out", "cu_q", "used_k"])
        self.assertEqual([buffer.name for buffer in launch.buffers], [buffer.name for buffer in plan.buffers])
        self.assertIs(plan.outputs, args[3])
        bound = dict(zip(launch.kernel.arg_names, launch.args))
        self.assertEqual((bound["BM"], bound["SHUFFLED"], bound["STAGED"]), (128, False, False))
        self.assertEqual(bound["UsedK"].tolist(), [0, 4097, 129, 1025, 2817])
        # The shuffled windowed cache stages its output.
        shuffled = _paged_attention_prefill_launch_plan(*_packed_prefill(window=2048, shuffled=True), target=TARGET,
                                                        shuffled_kv_cache=True)
        bound = dict(zip(shuffled.launches[0].kernel.arg_names, shuffled.launches[0].args))
        self.assertEqual((bound["WINDOW"], bound["SHUFFLED"], bound["STAGED"]), (2048, True, True))
        # No query rows: no launch, but every buffer is still carried.
        q = torch.empty((0, 16, 64), dtype=torch.bfloat16)
        k = torch.empty((0, 64, 2, 64), dtype=torch.bfloat16)
        empty = _paged_attention_prefill_launch_plan(q, k, torch.empty_like(k), torch.empty_like(q),
                                                     torch.zeros(3, dtype=torch.int32), 0,
                                                     torch.zeros(2, dtype=torch.int32), 0, 0.125, True, (-1, -1),
                                                     torch.empty((2, 0), dtype=torch.int32), 0, None, None, None,
                                                     target=TARGET)
        self.assertEqual(empty.launches, ())
        self.assertEqual(len(empty.buffers), 7)
        # The public validation still runs: an output aliasing Q is refused,
        # and the gfx950 entry simply has no plan.
        with self.assertRaises(InvalidInput):
            _paged_attention_prefill_launch_plan(args[0], args[1], args[2], args[0], *args[4:], target=TARGET)
        gfx950 = explicit_target("gfx950", num_cus=256, lds_bytes=160 * 1024)
        with self.assertRaises(UnsupportedOp):
            _paged_attention_prefill_launch_plan(*args, target=gfx950)
        return plan

    def test_refusals(self):
        q, k, v = _attention()
        meta = tuple(tensor.to("meta") for tensor in (q, k, v))
        with self.assertRaises(InvalidInput):
            _flash_attn_launch_plan(*meta, target=TARGET)
        with self.assertRaises(InvalidInput):
            _flash_attn_launch_plan(q, k, v, target=target_for_device("cpu"))
        gfx950 = explicit_target("gfx950", num_cus=256, lds_bytes=160 * 1024)
        with self.assertRaises(UnsupportedOp):
            _flash_attn_launch_plan(q, k, v, target=gfx950)
        with self.assertRaises(InvalidInput):
            _attn_fwd_tdm_pipelined_launch_plan(q, k, v, 0.1, target=gfx950)
        # gfx950 has both MoE ops and neither launch plan, so the catalog
        # refusal names what's missing rather than planning the other arch.
        with self.assertRaises(UnsupportedOp):
            _router_gemm_launch_plan(torch.empty((1, 1024), dtype=torch.bfloat16), torch.empty((128, 1024)),
                                     target=gfx950)
        tensors, _ = _moe()
        with self.assertRaises(UnsupportedOp):
            _moe_launch_plan(*tensors, target=gfx950)
        paged_q = torch.zeros((1, 65, 16, 64), dtype=torch.bfloat16)
        paged_args = (paged_q, *_paged_cache(1, 129))
        with self.assertRaises(InvalidInput):
            _paged_prefill_launch_plan(*[t.to("meta") for t in paged_args], target=TARGET, kv_length=129)
        with self.assertRaises(UnsupportedOp):
            _paged_prefill_launch_plan(*paged_args, target=gfx950, kv_length=129)

    def _assert_plans_compile(self, plans):
        for name, plan in plans.items():
            for index, launch in enumerate(plan.launches):
                with self.subTest(plan=name, launch=index):
                    compiled = _compile(launch)
                    self.assertEqual(compiled.metadata.target.arch, "gfx1250")
                    self.assertIn("amdgpu_kernel", compiled.asm["llir"])

    # Paged decode compiles in its own tests: the shared compile test is
    # already close to the test timeout without another op's kernels.
    def test_paged_bf16_plan_compiles_for_gfx1250(self):
        self._assert_plans_compile({"paged_attention_decode": self.test_paged_attention_decode_bf16()})

    def test_paged_fp8_plans_compile_for_gfx1250(self):
        batched, unsplit = self.test_paged_attention_decode_packed_fp8()
        self._assert_plans_compile({"batched": batched, "unsplit": unsplit})

    # Separate methods, not more rows above: a CPU compile per launch is the
    # expensive part, and one method's timeout shouldn't cover every op.
    def test_router_gemm_plan_compiles_for_gfx1250(self):
        for plan in self.test_router_gemm():
            for index, launch in enumerate(plan.launches):
                with self.subTest(kernel=launch.kernel.__name__, launch=index):
                    compiled = _compile(launch)
                    self.assertEqual(compiled.metadata.target.arch, "gfx1250")
                    self.assertIn("amdgpu_kernel", compiled.asm["llir"])

    def test_moe_plan_compiles_for_gfx1250(self):
        for index, launch in enumerate(self.test_moe().launches):
            with self.subTest(kernel=launch.kernel.__name__, launch=index):
                compiled = _compile(launch)
                self.assertEqual(compiled.metadata.target.arch, "gfx1250")
                self.assertIn("amdgpu_kernel", compiled.asm["llir"])

    # One method per op here too: together these four compiles sit close
    # enough to the timeout that running beside the newer compile tests
    # pushes the shared method over it.
    def test_mm_mxfp_plan_compiles_for_gfx1250(self):
        self._assert_plans_compile({"mm_mxfp": self.test_mm_mxfp()})

    def test_grouped_gemm_plan_compiles_for_gfx1250(self):
        self._assert_plans_compile({"grouped_gemm": self.test_grouped_gemm_keeps_the_matrices()})

    def test_flash_attn_plan_compiles_for_gfx1250(self):
        self._assert_plans_compile({"flash_attn": self.test_flash_attn_and_tutorial_launcher()[0]})

    def test_flash_attn_mxfp8_plan_compiles_for_gfx1250(self):
        self._assert_plans_compile({"flash_attn_mxfp8": self.test_flash_attn_mxfp8_two_launches()})

    def test_paged_plans_compile_for_gfx1250(self):
        # Their own test: compiling every plan in one case runs into the
        # per-test timeout in a dev build.
        inferred, explicit = self.test_paged_prefill_plans_both_uniform_kernels()
        self._assert_plans_compile({
            "paged_prefill_inferred": inferred,
            "paged_prefill": explicit,
            "paged_attention_prefill": self.test_paged_attention_prefill_ragged_and_empty(),
        })


class TutorialLaunchPlanTest(unittest.TestCase):
    """The four registered tutorial variants, at their smaller registered shape."""

    @classmethod
    def setUpClass(cls):
        cls.tutorial = _tutorial()

    def test_phase0_ragged(self):
        group_a = [torch.empty((m, 512), dtype=torch.float16) for m in (127, 257)]
        group_b = [torch.empty((512, 136), dtype=torch.float16) for _ in group_a]
        plan = self.tutorial._grouped_gemm_phase0_launch_plan(group_a, group_b, target=TARGET)
        (launch, ) = plan.launches
        self.assertEqual([table.arg_index for table in launch.pointer_tables], [0, 1, 2])
        self.assertEqual([tuple(buffer.tensor.shape) for buffer in launch.pointer_tables[2].buffers], [(127, 136),
                                                                                                       (257, 136)])
        self.assertEqual(plan.buffers[3].tensor.tolist(), [127, 136, 512, 257, 136, 512])
        self.assertEqual(self.tutorial._grouped_gemm_phase0_launch_plan([], [], target=TARGET).launches, ())
        return plan

    def test_tdm_packed_and_cross_tile(self):
        a_packed = torch.empty((384, 512), dtype=torch.float16)
        b_t = torch.empty((2, 512, 512), dtype=torch.float16)
        offsets = torch.tensor([0, 256, 384], dtype=torch.int32)
        plans = {
            "tdm_packed":
            self.tutorial._grouped_gemm_tdm_launch_plan(a_packed, b_t, offsets, target=TARGET),
            "tdm_cross_tile":
            self.tutorial._grouped_gemm_tdm_launch_plan(a_packed, b_t, offsets, target=TARGET, c_staging_mode=1,
                                                        cross_tile_prefetch=True),
        }
        for name, plan in plans.items():
            with self.subTest(variant=name):
                (launch, ) = plan.launches
                self.assertEqual([buffer.name for buffer in plan.buffers],
                                 ["a_packed", "b_t", "c_packed", "group_offsets"])
                self.assertIs(launch.args[3], offsets)
                self.assertEqual(tuple(plan.outputs.shape), (384, 512))
        self.assertTrue(plans["tdm_cross_tile"].launches[0].kwargs["CROSS_TILE_PREFETCH"])
        # Offsets a device kernel produced can't be planned, and a non-CPU
        # offsets tensor is refused rather than read back.
        with self.assertRaises(InvalidInput):
            self.tutorial._grouped_gemm_tdm_launch_plan(a_packed, b_t, offsets.to("meta"), target=TARGET)
        return plans

    def test_tdm_list_ragged(self):
        group_a = [torch.empty((m, 512), dtype=torch.float16) for m in (129, 257)]
        group_b = [torch.empty((136, 512), dtype=torch.float16).T for _ in group_a]
        plan = self.tutorial._grouped_gemm_tdm_list_launch_plan(group_a, group_b, target=TARGET)
        (launch, ) = plan.launches
        self.assertTrue(launch.kwargs["ALLOW_MN_TAILS"])
        for table, matrices in zip(launch.pointer_tables, (group_a, group_b, plan.outputs)):
            for buffer, matrix in zip(table.buffers, matrices):
                self.assertIs(buffer.tensor, matrix)
        return plan

    def test_tutorial_plans_compile_for_gfx1250(self):
        plans = {
            "phase0_ragged": self.test_phase0_ragged(), "tdm_list_ragged": self.test_tdm_list_ragged(),
            **self.test_tdm_packed_and_cross_tile()
        }
        for name, plan in plans.items():
            for index, launch in enumerate(plan.launches):
                with self.subTest(plan=name, launch=index):
                    compiled = _compile(launch)
                    self.assertEqual(compiled.metadata.target.arch, "gfx1250")
                    self.assertIn("amdgpu_kernel", compiled.asm["llir"])
