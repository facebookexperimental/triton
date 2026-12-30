"""Compile-only TLX checks: no device required.

The Python counterpart of the LIT suite in test/ -- compile for an
explicit target and assert on the emitted IR, which lets one kernel be
parametrized across targets and dtypes.
"""
import pytest
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
import triton.language.extra.tlx as tlx
from triton.language.extra.tlx.tutorials import amd_grouped_gemm_gfx1250 as _gfx1250_grouped
from triton.tlx.ops.kernels.mm_mxfp import gfx1250 as _gfx1250_mxfp
from triton._filecheck import run_parser
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language._core import builtin as gluon_builtin
import dataclasses
import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from triton.compiler.compiler import ASTSource, compile as triton_compile
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources
from triton.backends.amd import compiler as amd_compiler
from triton.tlx.ops.kernels.flash_attn import gfx950 as _amd_fa_cluster_module
from triton.tlx.ops.kernels.mm_mxfp import gfx950 as _amd_mm_mxfp
from triton.tlx.ops.kernels.flash_attn.gfx950 import (
    _validate_cluster_inputs as _validate_amd_fa_cluster_inputs,
    _validate_cluster_tiles as _validate_amd_fa_cluster_tiles,
)
import math
from triton.tlx.ops.kernels.flash_attn_varlen import gfx950_bwd as amd_fa_varlen_bwd
from triton.tlx.ops.kernels.flash_attn import gfx950_bwd as amd_fa_bwd
from triton.tlx.ops.kernels.flash_attn.gfx950_bwd import (
    _D64DQLaunch,
    _D64Dispatch,
    _D64_GQA_SIGNED,
    _D64_MHA_POSITIVE,
    _allocate_bwd_d64_causal_gqa8_workspaces,
    _allocate_bwd_d64_fused_workspaces,
    _d64_causal_dkdv_first_query_block,
    _d64_causal_dq_key_blocks,
    _d64_causal_stat_values,
    _d64_dq_launch_plan,
    _run_bwd_d64_direct,
    _select_d64_dispatch,
    _validate_d64_sm_scale,
)


@triton.jit
def _clc_default_multi_ctas_kernel(NUM_CONSUMERS: tl.constexpr):
    clc_context = tlx.clc_create_context(NUM_CONSUMERS)
    tlx.clc_producer(clc_context, 1)
    tlx.clc_consumer(clc_context, 0)


@triton.jit
def _clc_explicit_multi_ctas_kernel(NUM_CONSUMERS: tl.constexpr, MULTI_CTAS: tl.constexpr):
    clc_context = tlx.clc_create_context(NUM_CONSUMERS)
    tlx.clc_producer(clc_context, 1, multi_ctas=MULTI_CTAS)
    tlx.clc_consumer(clc_context, 0, multi_ctas=MULTI_CTAS)


@pytest.mark.parametrize(
    "ctas_per_cga,num_consumers,multi_ctas,expect_remote",
    [
        ((1, 1, 1), 1, None, False),
        ((2, 1, 1), 2, None, True),
        ((2, 1, 1), 1, False, False),
    ],
)
def test_cluster_launch_control_multi_ctas_frontend(ctas_per_cga, num_consumers, multi_ctas, expect_remote):
    if multi_ctas is None:
        src = triton.compiler.ASTSource(
            fn=_clc_default_multi_ctas_kernel,
            signature={"NUM_CONSUMERS": "constexpr"},
            constexprs={"NUM_CONSUMERS": num_consumers},
        )
    else:
        src = triton.compiler.ASTSource(
            fn=_clc_explicit_multi_ctas_kernel,
            signature={"NUM_CONSUMERS": "constexpr", "MULTI_CTAS": "constexpr"},
            constexprs={"NUM_CONSUMERS": num_consumers, "MULTI_CTAS": multi_ctas},
        )
    kernel = triton.compile(
        src,
        target=GPUTarget("cuda", 100, 32),
        options={"ctas_per_cga": ctas_per_cga},
    )
    ttir = kernel.asm["ttir"]
    ttgir = kernel.asm["ttgir"]
    ptx = kernel.asm["ptx"]

    assert ttir.count("nvg.cluster_id") == 1
    expected_equalities = 2 if expect_remote else 1
    assert ttir.count("arith.cmpi eq") == expected_equalities

    if expect_remote:
        assert "ttng.map_to_remote_buffer" in ttgir
        assert "mapa.shared::cluster" in ptx
    else:
        assert "ttng.map_to_remote_buffer" not in ttgir
        assert "mapa.shared::cluster" not in ptx

    assert "multicast::cluster::all" in ptx


def test_clc_response_type_mangle():
    """`clc_response_type` must not share a mangled name with `mbarrier_type`.

    Both carry a placeholder `tl.int64` element type (Triton has no 128-bit
    dtype), so the inherited `buffered_tensor_type.mangle` collapses them to the
    same string for a given shape. A clc_response lowers to a `ui128` memdesc
    and an mbarrier to an `i64` one, so that collision would let the `tt.func`
    generated for one be reused from the JIT cache for the other.
    """
    for num in (0, 1):
        clc_mangle = tlx.clc_response_type(num, None).mangle()
        mbar_mangle = tlx.mbarrier_type(num, None, tlx.storage_kind.smem).mangle()
        assert clc_mangle != mbar_mangle, f"num={num}: {clc_mangle}"


def test_buffered_tensor_type_equality_matches_mangle():
    """Equal buffered tensor types share a mangled JIT helper name, and any
    field that changes the IR type or lowering separates both, with or
    without a concrete IR type."""
    layout = tlx.swizzled_shared_layout_encoding.make_default(2)
    column_major = tlx.swizzled_shared_layout_encoding.make_default(2)
    column_major.order = [0, 1]

    def buffered(**changes):
        fields = dict(element_ty=tl.float16, shape=[64, 64], num=2, storage=tlx.storage_kind.smem, layout=layout)
        return tlx.buffered_tensor_type(**{**fields, **changes})

    base = buffered()
    assert base == buffered() and base.mangle() == buffered().mangle()
    for variant in (buffered(element_ty=tl.float32), buffered(shape=[32, 64]), buffered(num=3),
                    buffered(storage=tlx.storage_kind.smemCluster), buffered(layout=column_major)):
        assert variant != base
        assert variant.mangle() != base.mangle()


def test_mbarrier_type_identity():
    """Warp barriers arrive per thread and cluster views use another memory
    space, so neither may share a JIT helper with an ordinary barrier."""
    local = tlx.mbarrier_type(1, None, tlx.storage_kind.smem)
    for other in (tlx.mbarrier_type(1, None, tlx.storage_kind.smem,
                                    is_warp_barrier=True), tlx.mbarrier_type(1, None, tlx.storage_kind.smemCluster)):
        assert other != local
        assert other.mangle() != local.mangle()


def test_type_mangles_distinguish_unequal_types():
    single, empty = tlx.tensor_descriptor_ptr_type(1), tlx.tensor_descriptor_ptr_type(0)
    assert single != empty and single.mangle() != empty.mangle()
    unsized = tlx.storage_alias_spec_type(tlx.storage_kind.smem)
    zero = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 0)
    assert unsized != zero and unsized.mangle() != zero.mangle()


HIP_TARGET_CDNA4 = GPUTarget("hip", "gfx950", 64)


@gluon_builtin
def _semantic_dot_with_acc_layout(a, b, acc, _semantic=None):
    """Expose semantic dot for the accumulator-layout propagation test."""
    return _semantic.dot(
        a,
        b,
        acc,
        input_precision=None,
        max_num_imprecise_acc=None,
        out_dtype=acc.dtype,
    )


@pytest.mark.parametrize("target", [HIP_TARGET_CDNA4])
def test_dot_propagates_accumulator_layout(target):
    """A semantic dot with an explicit accumulator keeps its distributed type."""

    @gluon.jit
    def kernel():
        mfma_layout: ttgl.constexpr = ttgl.amd.AMDMFMALayout(version=4, warps_per_cta=[4, 1], instr_shape=[16, 16, 32],
                                                             transposed=True)
        a_layout: ttgl.constexpr = ttgl.DotOperandLayout(0, mfma_layout, 8)
        b_layout: ttgl.constexpr = ttgl.DotOperandLayout(1, mfma_layout, 8)
        a = ttgl.full([16, 32], 1.0, ttgl.bfloat16, layout=a_layout)
        b = ttgl.full([32, 16], 1.0, ttgl.bfloat16, layout=b_layout)
        acc = ttgl.full([16, 16], 0.0, ttgl.float32, layout=mfma_layout)
        result = _semantic_dot_with_acc_layout(a, b, acc)
        ttgl.static_assert(result.type.layout == mfma_layout)

    module = run_parser(kernel, target=target)
    assert "#ttg.amd_mfma" in module.str_nodebug()


_SEPARABLE_QK_SHAPE = ((32, 4, 2), (32, 2))

_SEPARABLE_QK_STRIDE = ((128, 4096, 32), (1, 64))


def _separable_qk_layout():
    return tlx.layout(
        shape=_SEPARABLE_QK_SHAPE,  # (thread, value)
        stride=_SEPARABLE_QK_STRIDE,
    )


_A16W16_SHARED_INTERVALS = [(512, 16)]

_A16W16_SHARED_OFFSET_BASES = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [64, 0], [1, 0],
                               [2, 0], [4, 0], [8, 0]]

_A16W16_TILE = [128, 64]


def test_amd_mfma_tiles_per_warp_uses_warp_rank():
    """MFMA tile factors follow Gluon's two-axis warp configuration."""
    default = tlx.amd_mfma_layout(4, [32, 32, 16], True, [4, 1])
    tiled = tlx.amd_mfma_layout(4, [32, 32, 16], True, [4, 1], tiles_per_warp=[2, 2])
    assert default.tiles_per_warp == [1, 1]
    assert tiled.tiles_per_warp == [2, 2]


def test_slice_layout_rejects_negative_dimension():
    mma = tlx.amd_mfma_layout(4, [32, 32, 16], True, [4, 1])
    with pytest.raises(ValueError, match="dim must be non-negative"):
        tlx.slice_layout(mma, dim=-1)


def make_ir_for_target(fn, signature, constexprs, target):
    backend = triton.compiler.compiler.make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    backend.load_dialects(context)
    codegen_fns = backend.get_codegen_implementation(options)
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    return src.make_ir(target, options, codegen_fns, {}, context)


@triton.jit
def _allocate_tensor_descriptor_kernel(NUM_DESCRIPTORS: tl.constexpr):
    _ = tlx.allocate_tensor_descriptor(NUM_DESCRIPTORS)


@pytest.mark.parametrize("num_descriptors", [1, 3])
def test_allocate_tensor_descriptor_frontend(num_descriptors):
    module = make_ir_for_target(
        _allocate_tensor_descriptor_kernel,
        signature={"NUM_DESCRIPTORS": "constexpr"},
        constexprs={"NUM_DESCRIPTORS": num_descriptors},
        target=GPUTarget("cuda", 90, 32),
    )
    allocations = [line for line in str(module).splitlines() if "ttg.global_scratch_alloc" in line]
    assert len(allocations) == 1
    allocation = allocations[0]
    assert "alignment = 128 : i32" in allocation
    assert f"nbytes = {128 * num_descriptors} : i32" in allocation
    assert re.search(r"(?:->|:)\s*!tt\.ptr<i8>(?:\s|$)", allocation)


def test_swizzled_layout_cute_mapping():
    """`tlx.swizzled_layout(B, M, S)` is the CuTe Swizzle<B,M,S> (positional args).
    It resolves to Triton's (vec, perPhase, maxPhase) for a given contiguous extent,
    per the inverse of DumpLayout's emitCuteSwizzle. Pure-Python, no GPU."""

    # vec = 2**M, maxPhase = 2**B, perPhase = 2**(S+M) // numContig.
    # Mirror the SwizzledSharedEncoding doc examples (order=[1,0], numContig = shape[1]):
    #   vec=1, perPhase=1, maxPhase=4 over a width-4 tile -> Swizzle<2,0,2>
    enc = tlx.swizzled_layout(2, 0, 2, order=[1, 0])._to_encoding(shape=[4, 4])
    assert (enc.vectorSize, enc.perPhase, enc.maxPhase) == (1, 1, 4)
    #   vec=1, perPhase=2, maxPhase=4 over a width-4 tile -> Swizzle<2,0,3>
    enc = tlx.swizzled_layout(2, 0, 3, order=[1, 0])._to_encoding(shape=[4, 4])
    assert (enc.vectorSize, enc.perPhase, enc.maxPhase) == (1, 2, 4)
    #   vec=2, perPhase=1, maxPhase=4 over a width-8 tile -> Swizzle<2,1,2>
    enc = tlx.swizzled_layout(2, 1, 2, order=[1, 0])._to_encoding(shape=[4, 8])
    assert (enc.vectorSize, enc.perPhase, enc.maxPhase) == (2, 1, 4)

    # A Swizzle that would give perPhase < 1 for the extent is rejected.
    with pytest.raises(AssertionError):
        tlx.swizzled_layout(2, 0, 0, order=[1, 0])._to_encoding(shape=[4, 8])


def test_swizzled_layout_vs_register_layout():
    """`swizzled_layout` is a shared-memory layout; the shape/stride `tlx.layout`
    stays a register layout. `tlx.layout(swizzled_layout(...))` also accepts one
    (eagerly resolving the trivial default). Pure-Python, no GPU."""

    # The no-swizzle default is shape-independent -> tlx.layout resolves it eagerly.
    a = tlx.layout(tlx.swizzled_layout.make_default(rank=2))
    assert type(a) is tlx.swizzled_shared_layout_encoding  # exact type -> `type() is` checks hold
    assert (a.vectorSize, a.perPhase, a.maxPhase, a.order) == (1, 1, 1, [1, 0])

    # A real swizzle is deferred (needs the buffer shape): tlx.layout returns it as-is.
    atom = tlx.layout(tlx.swizzled_layout(2, 0, 2, order=[1, 0]))
    assert isinstance(atom, tlx.swizzled_layout)

    # the shape/stride form is unchanged: a register layout
    r = _separable_qk_layout()
    assert isinstance(r, tlx.layout) and not isinstance(r, tlx.shared_layout_encoding)

    # tlx.layout() with neither a swizzled_layout nor shape/stride is rejected
    with pytest.raises(AssertionError):
        tlx.layout()


def test_with_bases_builds_swizzled_padded_encoding():
    """`padded_shared_layout_encoding.with_bases` records the explicit linear
    (offset) component instead of the identity {order, shape}. Pure-Python."""
    enc = tlx.padded_shared_layout_encoding.with_bases(_A16W16_SHARED_INTERVALS, _A16W16_SHARED_OFFSET_BASES,
                                                       _A16W16_TILE)
    assert enc.intervals == [512]
    assert enc.paddings == [16]
    assert enc.order == [1, 0]  # reversed(range(rank))
    assert enc.offset_bases == _A16W16_SHARED_OFFSET_BASES
    assert enc.block_bases == []
    assert enc.shape == _A16W16_TILE


def test_shared_linear_layout_records_gluon_k_tile_mapping():
    """TLX exposes Gluon's explicit row-major shared-memory mapping."""
    bases = [
        [0, 1],
        [0, 2],
        [0, 4],
        [0, 8],
        [1, 0],
        [2, 0],
        [4, 0],
        [8, 0],
        [0, 16],
        [0, 32],
        [0, 64],
        [16, 0],
        [32, 0],
    ]
    layout = tlx.shared_linear_layout_encoding(offset_bases=bases, block_bases=[], alignment=16)
    assert layout.offset_bases == bases
    assert layout.block_bases == []
    assert layout.alignment == 16


def test_nv_mma_tile_to_shape_builds_shared_linear():
    """`tile_to_shape` exposes CuTe's atom-layout tiled-to-shape spelling."""
    layout = tlx.nv_mma_shared_layout_encoding(
        (64, 64),
        [1, 0],
        tl.bfloat16,
        [1, 1],
        [1, 1],
        [1, 0],
        False,
        True,
    ).tile_to_shape((64, 128))

    assert isinstance(layout, tlx.shared_linear_layout_encoding)
    assert layout.tile_shape == [64, 128]


@pytest.mark.parametrize("kwargs", [{"num_regs": 128}, {"registers": 128}])
def test_default_task_accepts_registers(kwargs):
    task = tlx.async_task("default", **kwargs)
    assert task.num_regs == 128


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_regs": 25},
        {"registers": 25},
    ],
)
@pytest.mark.parametrize("task_args", [(), ("default", )])
def test_async_task_rejects_unaligned_registers(kwargs, task_args):
    with pytest.raises(ValueError, match="divisible by 8"):
        if task_args:
            tlx.async_task(*task_args, **kwargs)
        else:
            tlx.async_task(num_warps=1, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_regs": 264},
        {"registers": 264},
        {"num_regs": 512},
        {"registers": 512},
    ],
)
@pytest.mark.parametrize("task_args", [(), ("default", )])
def test_async_task_rejects_over_limit_registers(kwargs, task_args):
    with pytest.raises(ValueError, match="at most 256"):
        if task_args:
            tlx.async_task(*task_args, **kwargs)
        else:
            tlx.async_task(num_warps=1, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minRegAutoWS": 25},
        {"maxRegAutoWS": 153},
    ],
)
def test_config_rejects_unaligned_reg_auto_ws(kwargs):
    with pytest.raises(ValueError, match="divisible by 8"):
        triton.Config({}, **kwargs)


def _make_test_buffered_tensor(storage: tlx.storage_kind = tlx.storage_kind.smem):
    """Helper to create a buffered_tensor for testing reuse_group."""
    layout = tlx.swizzled_shared_layout_encoding.make_default(rank=2)
    return tlx.buffered_tensor(
        handle=None,
        element_ty=tl.float32,
        shape=[64, 64],
        num=2,
        storage=storage,
        layout=layout,
    )


class TestStorageKind:
    """Tests for tlx.storage_kind enum."""

    def test_storage_kind_values(self):
        assert tlx.storage_kind.smem.value == "smem"
        assert tlx.storage_kind.tmem.value == "tmem"
        assert tlx.storage_kind.smemCluster.value == "smemCluster"


class TestStorageAliasSpecType:
    """Tests for storage_alias_spec_type class."""

    def test_type_smem_unsized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.smem)
        assert ty.storage == tlx.storage_kind.smem
        assert ty.buffer_size_bytes is None

    def test_type_tmem_unsized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.tmem)
        assert ty.storage == tlx.storage_kind.tmem
        assert ty.buffer_size_bytes is None

    def test_type_smem_sized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 16384)
        assert ty.storage == tlx.storage_kind.smem
        assert ty.buffer_size_bytes == 16384

    def test_type_tmem_sized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.tmem, 32768)
        assert ty.storage == tlx.storage_kind.tmem
        assert ty.buffer_size_bytes == 32768

    def test_type_equality_same(self):
        ty1 = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 16384)
        ty2 = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 16384)
        assert ty1 == ty2

    def test_type_equality_different_storage(self):
        ty1 = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 16384)
        ty2 = tlx.storage_alias_spec_type(tlx.storage_kind.tmem, 16384)
        assert ty1 != ty2

    def test_type_equality_different_size(self):
        ty1 = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 16384)
        ty2 = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 32768)
        assert ty1 != ty2

    def test_type_equality_sized_vs_unsized(self):
        ty1 = tlx.storage_alias_spec_type(tlx.storage_kind.smem, 16384)
        ty2 = tlx.storage_alias_spec_type(tlx.storage_kind.smem)
        assert ty1 != ty2

    def test_type_repr_unsized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.smem)
        assert "smem" in repr(ty)
        assert "size" not in repr(ty)

    def test_type_repr_sized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.tmem, 16384)
        assert "tmem" in repr(ty)
        assert "16384" in repr(ty)

    def test_type_mangle_unsized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.smem)
        mangle = ty.mangle()
        assert "storage_alias_spec" in mangle
        assert "smem" in mangle

    def test_type_mangle_sized(self):
        ty = tlx.storage_alias_spec_type(tlx.storage_kind.tmem, 8192)
        mangle = ty.mangle()
        assert "storage_alias_spec" in mangle
        assert "tmem" in mangle
        assert "8192" in mangle


class TestStorageAliasSpecClass:
    """Tests for the storage_alias_spec value class (not the builtin function)."""

    def test_class_smem_unsized(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.smem,
        )
        assert buf.storage == tlx.storage_kind.smem
        assert buf.buffer_size_bytes is None
        assert buf.handle is None

    def test_class_tmem_sized(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.tmem,
            buffer_size_bytes=32768,
        )
        assert buf.storage == tlx.storage_kind.tmem
        assert buf.buffer_size_bytes == 32768

    def test_class_rejects_smem_cluster(self):
        with pytest.raises(ValueError, match="smemCluster"):
            tlx.storage_alias_spec_type_class(
                handle=None,
                storage=tlx.storage_kind.smemCluster,
            )

    def test_class_type_attribute(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.smem,
            buffer_size_bytes=4096,
        )
        assert isinstance(buf.type, tlx.storage_alias_spec_type)
        assert buf.type.storage == tlx.storage_kind.smem
        assert buf.type.buffer_size_bytes == 4096

    def test_class_immutability_storage(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.smem,
        )
        with pytest.raises(AttributeError):
            buf.storage = tlx.storage_kind.tmem

    def test_class_immutability_buffer_size(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.smem,
            buffer_size_bytes=1024,
        )
        with pytest.raises(AttributeError):
            buf.buffer_size_bytes = 2048

    def test_class_repr_unsized(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.smem,
        )
        r = repr(buf)
        assert "storage_alias_spec" in r
        assert "smem" in r

    def test_class_repr_sized(self):
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.tmem,
            buffer_size_bytes=65536,
        )
        r = repr(buf)
        assert "storage_alias_spec" in r
        assert "tmem" in r
        assert "65536" in r


class TestLocalAllocWithStorageAliasSpec:
    """Tests for local_alloc accepting storage_alias_spec in reuse parameter."""

    def test_local_alloc_reuse_type_check_buffered_tensor(self):
        """Verify local_alloc accepts buffered_tensor in reuse (legacy behavior)."""
        # This is a type-level test - we can't fully test without a kernel context
        # but we verify the type annotation allows buffered_tensor
        import inspect
        from triton.language.extra.tlx.mem_ops import local_alloc as local_alloc_func

        sig = inspect.signature(local_alloc_func)
        reuse_param = sig.parameters["reuse"]
        # The annotation should include Union or | with both types
        annotation_str = str(reuse_param.annotation)
        assert "buffered_tensor" in annotation_str or "tlx.buffered_tensor" in annotation_str

    def test_local_alloc_reuse_type_check_storage_alias_spec(self):
        """Verify local_alloc accepts storage_alias_spec in reuse (new behavior)."""
        import inspect
        from triton.language.extra.tlx.mem_ops import local_alloc as local_alloc_func

        sig = inspect.signature(local_alloc_func)
        reuse_param = sig.parameters["reuse"]
        # The annotation should include Union or | with both types
        annotation_str = str(reuse_param.annotation)
        assert "storage_alias_spec" in annotation_str or "tlx.storage_alias_spec" in annotation_str

    def test_reuse_storage_mismatch_error_message(self):
        """Verify helpful error message when storage kinds don't match."""
        # Create a storage_alias_spec with smem storage
        buf = tlx.storage_alias_spec_type_class(
            handle=None,
            storage=tlx.storage_kind.smem,
        )
        # The error should mention both storage kinds when there's a mismatch
        # We can't fully test the error without a kernel context, but we can
        # verify the storage_alias_spec's storage property is accessible
        assert buf.storage == tlx.storage_kind.smem


class TestReuseGroupType:
    """Tests for tlx.reuse_group_type enum."""

    def test_reuse_group_type_values(self):
        assert tlx.reuse_group_type.shared.value == "shared"
        assert tlx.reuse_group_type.distinct.value == "distinct"

    def test_reuse_group_type_enum_members(self):
        # Verify all expected members exist
        members = list(tlx.reuse_group_type)
        assert len(members) == 2
        assert tlx.reuse_group_type.shared in members
        assert tlx.reuse_group_type.distinct in members


class TestReuseGroup:
    """Tests for tlx.reuse_group class."""

    def test_reuse_group_basic_shared(self):
        """Test basic reuse_group creation with shared type."""
        elem1 = _make_test_buffered_tensor()
        elem2 = _make_test_buffered_tensor()
        group = tlx.reuse_group(
            elem1,
            elem2,
            group_type=tlx.reuse_group_type.shared,
        )
        assert group.args == (elem1, elem2)
        assert group.group_type == tlx.reuse_group_type.shared

    def test_reuse_group_basic_distinct(self):
        """Test basic reuse_group creation with distinct type."""
        elem1 = _make_test_buffered_tensor()
        elem2 = _make_test_buffered_tensor()
        group = tlx.reuse_group(
            elem1,
            elem2,
            group_type=tlx.reuse_group_type.distinct,
        )
        assert group.args == (elem1, elem2)
        assert group.group_type == tlx.reuse_group_type.distinct

    def test_reuse_group_single_element(self):
        """Test reuse_group with a single element."""
        elem = _make_test_buffered_tensor()
        group = tlx.reuse_group(
            elem,
            group_type=tlx.reuse_group_type.shared,
        )
        assert len(group.args) == 1
        assert group.args[0] is elem

    def test_reuse_group_multiple_elements(self):
        """Test reuse_group with more than 2 elements."""
        elems = tuple(_make_test_buffered_tensor() for _ in range(4))
        group = tlx.reuse_group(
            *elems,
            group_type=tlx.reuse_group_type.distinct,
        )
        assert group.args == elems
        assert len(group.args) == 4

    def test_reuse_group_nested(self):
        """Test nested reuse_group (Flash Attention pattern)."""
        # Inner group: distinct elements
        p = _make_test_buffered_tensor()
        alpha = _make_test_buffered_tensor()
        inner_group = tlx.reuse_group(
            p,
            alpha,
            group_type=tlx.reuse_group_type.distinct,
        )

        # Outer group: shared with inner group
        qk = _make_test_buffered_tensor()
        outer_group = tlx.reuse_group(
            qk,
            inner_group,
            group_type=tlx.reuse_group_type.shared,
        )

        assert outer_group.group_type == tlx.reuse_group_type.shared
        assert len(outer_group.args) == 2
        assert outer_group.args[0] is qk
        assert outer_group.args[1] is inner_group
        assert inner_group.group_type == tlx.reuse_group_type.distinct

    def test_reuse_group_deeply_nested(self):
        """Test 3-level nested reuse_group."""
        # Level 3 (innermost)
        c = _make_test_buffered_tensor()
        d = _make_test_buffered_tensor()
        inner = tlx.reuse_group(
            c,
            d,
            group_type=tlx.reuse_group_type.shared,
        )

        # Level 2
        b = _make_test_buffered_tensor()
        middle = tlx.reuse_group(
            b,
            inner,
            group_type=tlx.reuse_group_type.distinct,
        )

        # Level 1 (outermost)
        a = _make_test_buffered_tensor()
        outer = tlx.reuse_group(
            a,
            middle,
            group_type=tlx.reuse_group_type.shared,
        )

        assert outer.group_type == tlx.reuse_group_type.shared
        assert outer.args[1].group_type == tlx.reuse_group_type.distinct
        assert outer.args[1].args[1].group_type == tlx.reuse_group_type.shared

    def test_reuse_group_empty_args_raises_error(self):
        """Test reuse_group raises error with empty args tuple."""
        with pytest.raises(ValueError, match="at least one element"):
            tlx.reuse_group(group_type=tlx.reuse_group_type.shared, )

    def test_reuse_group_invalid_element_type_raises_error(self):
        """Test that invalid element types raise TypeError."""
        with pytest.raises(TypeError, match="must be buffered_tensor or reuse_group"):
            tlx.reuse_group(
                "invalid",
                group_type=tlx.reuse_group_type.shared,
            )


SM80 = GPUTarget("cuda", 80, 32)

SM90 = GPUTarget("cuda", 90, 32)

SM100 = GPUTarget("cuda", 100, 32)

GFX950 = GPUTarget("hip", "gfx950", 64)

GFX942 = GPUTarget("hip", "gfx942", 64)

GFX1250 = GPUTarget("hip", "gfx1250", 32)


def compile_for_target(fn, signature, constexprs, target, attrs=None):
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    return triton_compile(src, target=target)


def compile_for_gfx950(fn, signature, constexprs, attrs=None):
    """Compile a TLX kernel for gfx950 and return the compiled object."""
    return compile_for_target(fn, signature, constexprs, GFX950, attrs=attrs)


@triton.jit
def _pinned_layout_add(a, b):
    return a + b


@triton.jit
def _pinned_layout_producer_kernel(x_ptr, w_ptr, out_ptr, y_ptr, CASE: tl.constexpr):
    # 128 threads, one element per thread. The 128x2 layout puts the joined
    # minor dimension in registers, which is the legal join spelling.
    flat128: tl.constexpr = tlx.layout(shape=((32, 4), (1, )), stride=((1, 32), (128, )))
    join_layout: tl.constexpr = tlx.layout(shape=((32, 4), (2, )), stride=((2, 64), (1, )))
    if CASE == "expand_reduce" or CASE == "direct_reduce":
        values = tl.load(x_ptr + tl.reshape(tl.arange(0, 4096), [128, 32]))
        reduced = tl.reduce(values, axis=1, combine_fn=_pinned_layout_add)
        if CASE == "expand_reduce":
            w = tlx.require_layout(tl.reshape(tl.load(w_ptr + tl.arange(0, 128)), [128, 1]), flat128)
            tl.store(out_ptr + tl.reshape(tl.arange(0, 128), [128, 1]), w + reduced[:, None])
        else:
            w = tlx.require_layout(tl.load(w_ptr + tl.arange(0, 128)), flat128)
            tl.store(out_ptr + tl.arange(0, 128), w + reduced)
    elif CASE == "expand_split" or CASE == "direct_split":
        a, b = tl.split(tl.load(x_ptr + tl.reshape(tl.arange(0, 256), [128, 2])))
        tl.store(y_ptr + tl.arange(0, 128), b)
        if CASE == "expand_split":
            w = tlx.require_layout(tl.reshape(tl.load(w_ptr + tl.arange(0, 128)), [128, 1]), flat128)
            tl.store(out_ptr + tl.reshape(tl.arange(0, 128), [128, 1]), w + a[:, None])
        else:
            w = tlx.require_layout(tl.load(w_ptr + tl.arange(0, 128)), flat128)
            tl.store(out_ptr + tl.arange(0, 128), w + a)
    elif CASE == "expand_join" or CASE == "direct_join":
        joined = tl.join(tl.arange(0, 128), tl.arange(0, 128) + 128)
        if CASE == "expand_join":
            w = tlx.require_layout(tl.reshape(tl.load(w_ptr + tl.arange(0, 256)), [128, 1, 2]), join_layout)
            tl.store(out_ptr + tl.reshape(tl.arange(0, 256), [128, 1, 2]), w + tl.expand_dims(joined, 1))
        else:
            w = tlx.require_layout(tl.reshape(tl.load(w_ptr + tl.arange(0, 256)), [128, 2]), join_layout)
            tl.store(out_ptr + tl.reshape(tl.arange(0, 256), [128, 2]), w + joined)
    else:  # trans_reduce
        values = tl.load(x_ptr + tl.reshape(tl.arange(0, 4096), [64, 2, 32]))
        reduced = tl.reduce(values, axis=2, combine_fn=_pinned_layout_add)
        w = tlx.require_layout(tl.reshape(tl.load(w_ptr + tl.arange(0, 128)), [2, 64]), flat128)
        tl.store(out_ptr + tl.reshape(tl.arange(0, 128), [2, 64]), w + tl.trans(reduced))


@triton.jit
def _pinned_layout_shared_load_kernel(x_ptr, w_ptr, out_ptr, y_ptr, CASE: tl.constexpr):
    layout_a: tl.constexpr = tlx.layout(shape=((32, 4), (4, )), stride=((1, 32), (128, )))
    layout_b: tl.constexpr = tlx.layout(shape=((32, 4), (4, )), stride=((4, 128), (1, )))
    r = tl.load(x_ptr + tl.arange(0, 512))
    wa = tlx.require_layout(tl.reshape(tl.load(w_ptr + tl.arange(0, 512)), [512, 1]), layout_a)
    tl.store(out_ptr + tl.reshape(tl.arange(0, 512), [512, 1]), wa + r[:, None])
    if CASE == "axes":
        wb = tlx.require_layout(tl.reshape(tl.load(w_ptr + 512 + tl.arange(0, 512)), [1, 512]), layout_a)
        tl.store(y_ptr + tl.reshape(tl.arange(0, 512), [1, 512]), wb + r[None, :])
    else:  # pins
        wb = tlx.require_layout(tl.reshape(tl.load(w_ptr + 512 + tl.arange(0, 512)), [512, 1]), layout_b)
        tl.store(y_ptr + tl.reshape(tl.arange(0, 512), [512, 1]), wb + r[:, None])


@triton.jit
def _pinned_local_load_expanded_arange_kernel(x_ptr, out_ptr, N: tl.constexpr, AXIS: tl.constexpr):
    pinned: tl.constexpr = tlx.layout(shape=((32, 4), (N // 128, )), stride=((1, 32), (128, )))
    if AXIS == 1:
        buf = tlx.local_alloc((N, 1), tl.int32, 1)
        tlx.local_store(tlx.local_view(buf, 0), tl.load(x_ptr + tl.arange(0, N)[:, None]))
        w = tlx.local_load(tlx.local_view(buf, 0), layout=pinned)
        rows = tl.arange(0, N)[:, None]
        tl.store(out_ptr + rows, w + rows)
    else:
        buf = tlx.local_alloc((1, N), tl.int32, 1)
        tlx.local_store(tlx.local_view(buf, 0), tl.load(x_ptr + tl.arange(0, N)[None, :]))
        w = tlx.local_load(tlx.local_view(buf, 0), layout=pinned)
        cols = tl.arange(0, N)[None, :]
        tl.store(out_ptr + cols, w + cols)


def _compile_pinned_layout_sm80(fn, constexprs):
    signature = {"x_ptr": "*i32", "w_ptr": "*i32", "out_ptr": "*i32", "y_ptr": "*i32"}
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    return triton_compile(src, target=SM80, options={"num_warps": 4})


def _ir_lines(ir_text, needle):
    return [line.strip() for line in ir_text.splitlines() if needle in line and "=" in line]


def _ir_result(line):
    return line.split("=", 1)[0].strip().split(",", 1)[0].strip()


def _ir_operand(line, op):
    match = re.search(rf"{re.escape(op)} (%[\w]+)", line)
    assert match, line
    return match.group(1)


@pytest.mark.parametrize(
    "case,producer",
    [
        ("expand_reduce", "tt.reduce"),
        ("expand_split", "tt.split"),
        ("expand_join", "tt.join"),
        ("direct_reduce", "tt.reduce"),
        ("direct_split", "tt.split"),
        ("direct_join", "tt.join"),
        ("trans_reduce", "tt.reduce"),
    ],
)
def test_pinned_layout_bridges_inferred_producer_sm80(case, producer):
    """A pin meeting a reduce, split or join must not stamp that producer.

    Their result types are inferred from unencoded operands or coupled to a
    sibling result, so fixup bridges the pinned use with require_layout.
    """
    compiled = _compile_pinned_layout_sm80(_pinned_layout_producer_kernel, {"CASE": case})
    ttir = compiled.asm["ttir"]
    producer_line = _ir_lines(ttir, producer)[0]
    bridges = [
        line for line in _ir_lines(ttir, "tlx.require_layout")
        if _ir_operand(line, "tlx.require_layout") == _ir_result(producer_line)
    ]
    assert len(bridges) == 1, ttir
    if case.startswith("expand_"):
        # The bridge carries the slice expand_dims needs, rather than the
        # producer being retyped to it.
        assert "#ttg.slice<{dim = 1" in bridges[0], bridges[0]
    assert "ptx" in compiled.asm


@pytest.mark.parametrize("case", ["axes", "pins"])
def test_pinned_layout_shared_load_sm80(case):
    """One unpinned load can feed expand_dims uses pinned differently."""
    compiled = _compile_pinned_layout_sm80(_pinned_layout_shared_load_kernel, {"CASE": case})
    ttir = compiled.asm["ttir"]
    expands = _ir_lines(ttir, "tt.expand_dims")
    assert len(expands) == 2, ttir
    # One use keeps the load as stamped; the use that wants another axis or
    # pin bridges the same load to its own slice. The load was never pinned,
    # so neither use may report conflicting user pins.
    loads = {_ir_result(line) for line in _ir_lines(ttir, "tt.load")}
    operands = [_ir_operand(line, "tt.expand_dims") for line in expands]
    assert sum(operand in loads for operand in operands) == 1, ttir
    bridges = [line for line in _ir_lines(ttir, "tlx.require_layout") if _ir_result(line) in operands]
    assert len(bridges) == 1 and _ir_operand(bridges[0], "tlx.require_layout") in loads, ttir
    assert "#ttg.slice" in bridges[0], bridges[0]
    assert "ptx" in compiled.asm


@triton.jit
def _pinned_layout_conflicting_pins_kernel(x_ptr, w_ptr, out_ptr, y_ptr):
    layout_a: tl.constexpr = tlx.layout(shape=((32, 4), (4, )), stride=((1, 32), (128, )))
    layout_b: tl.constexpr = tlx.layout(shape=((32, 4), (4, )), stride=((4, 128), (1, )))
    a = tlx.require_layout(tl.load(x_ptr + tl.arange(0, 512)), layout_a)
    b = tlx.require_layout(tl.load(w_ptr + tl.arange(0, 512)), layout_b)
    tl.store(out_ptr + tl.arange(0, 512), a + b)


@triton.jit
def _pinned_layout_shared_direct_kernel(x_ptr, w_ptr, out_ptr, y_ptr):
    layout_a: tl.constexpr = tlx.layout(shape=((32, 4), (4, )), stride=((1, 32), (128, )))
    layout_b: tl.constexpr = tlx.layout(shape=((32, 4), (4, )), stride=((4, 128), (1, )))
    r = tl.load(x_ptr + tl.arange(0, 512)) + 1
    a = tlx.require_layout(tl.load(w_ptr + tl.arange(0, 512)), layout_a)
    b = tlx.require_layout(tl.load(w_ptr + 512 + tl.arange(0, 512)), layout_b)
    tl.store(out_ptr + tl.arange(0, 512), a + r)
    tl.store(y_ptr + tl.arange(0, 512), b + r)


def test_pinned_layout_shared_direct_use_sm80():
    """A shared unpinned value meeting two pins directly bridges one use."""
    compiled = _compile_pinned_layout_sm80(_pinned_layout_shared_direct_kernel, {})
    assert "tlx.require_layout" in compiled.asm["ttir"]
    assert "ptx" in compiled.asm


def test_pinned_layout_conflicting_user_pins_still_error_sm80():
    """Only stamps fixup made are provisional; two real pins still conflict."""
    with pytest.raises((RuntimeError, CompilationError), match="conflicting user-pinned layouts"):
        _compile_pinned_layout_sm80(_pinned_layout_conflicting_pins_kernel, {})


@pytest.mark.parametrize("n,axis", [(512, 1), (512, 0), (128, 1)])
def test_pinned_local_load_expanded_arange_slice_sm80(n, axis):
    """The motivating arange takes the pin's slice directly, with no bridge."""
    src = ASTSource(
        fn=_pinned_local_load_expanded_arange_kernel,
        signature={"x_ptr": "*i32", "out_ptr": "*i32"},
        constexprs={"N": n, "AXIS": axis},
    )
    compiled = triton_compile(src, target=SM80, options={"num_warps": 4})
    # In TTIR the arange itself carries the pin's slice and feeds expand_dims
    # directly. In TTGIR it still feeds the pinned add directly, so the only
    # convert_layout in the kernel is the downstream store's, not a bridge
    # this fixup introduced for the arange.
    for ir_text, bridge_op in ((compiled.asm["ttir"], "tlx.require_layout"), (compiled.asm["ttgir"],
                                                                              "ttg.convert_layout")):
        ranges = [line for line in _ir_lines(ir_text, "tt.make_range") if "#ttg.slice" in line and "#linear" in line]
        assert len(ranges) == 1 and f"dim = {axis}" in ranges[0], ir_text
        range_result = _ir_result(ranges[0])
        expands = [
            line for line in _ir_lines(ir_text, "tt.expand_dims") if _ir_operand(line, "tt.expand_dims") == range_result
        ]
        assert len(expands) == 1, ir_text
        expanded = _ir_result(expands[0])
        assert any(expanded in line for line in _ir_lines(ir_text, "arith.addi")), ir_text
        assert not [
            line for line in _ir_lines(ir_text, bridge_op) if _ir_operand(line, bridge_op) in (range_result, expanded)
        ], ir_text


@triton.jit
def _mxfp8_gfx950_copy_layout_kernel(A, C, COPY: tl.constexpr, ROWS: tl.constexpr):
    bases: tl.constexpr = [
        [0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 0], [2, 16], [4, 32], [8, 64], [16, 0]
    ] + ([[32, 0]] if ROWS >= 64 else []) + ([[64, 0]] if ROWS >= 128 else []) + ([[128, 0]] if ROWS >= 256 else [])
    shared: tl.constexpr = tlx.shared_linear_layout_encoding([[0, pair[0], pair[1]] for pair in bases], [],
                                                             alignment=16)
    buf = tlx.local_alloc((1, ROWS, 128), tlx.dtype_of(A), 1, layout=shared)
    COPY(A, 0, 1, buf[0], ROWS, ROWS - 3, 256)
    tlx.async_load_commit_group()
    tlx.async_load_wait_group(0)
    tlx.workgroup_barrier()
    values = tlx.local_load(buf[0])
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    tl.store(C + (rows[:, None] * 128 + cols[None, :])[None, :, :], values)


@pytest.mark.parametrize("copy", [
    _amd_mm_mxfp._n256x192_fly_layout_copy,
    _amd_mm_mxfp._ns4_fly_layout_copy,
    _amd_mm_mxfp._n256x256_fly_layout_copy,
])
@pytest.mark.parametrize("rows", [32, 64, 128, 256])
def test_mxfp8_gfx950_copy_layout_verifies(copy, rows, tmp_path):
    source = ASTSource(_mxfp8_gfx950_copy_layout_kernel, signature={"A": "*fp8e4nv", "C": "*fp8e4nv"},
                       constexprs={"COPY": copy, "ROWS": rows}, attrs={(0, ): [("tt.divisibility", 16)]})
    compiled = triton_compile(source, target=GFX950, options={"num_warps": 4})
    backend = triton.compiler.compiler.make_backend(GFX950)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    path = tmp_path / "copy.ttir"
    path.write_text(compiled.asm["ttir"])
    assert ir.parse_mlir_module(str(path), context).verify()
    assert "buffer_load_dwordx4" in compiled.asm["amdgcn"]


def compile_for_gfx942(fn, signature, constexprs):
    """Compile a TLX kernel for gfx942 and return the compiled object."""
    return compile_for_target(fn, signature, constexprs, GFX942)


@triton.jit
def _amd_packed_dot2_rejects_fp32_kernel(lhs_ptr, rhs_ptr, output_ptr):
    offsets = tl.arange(0, 64)
    lhs = tl.load(lhs_ptr + offsets)
    rhs = tl.load(rhs_ptr + offsets)
    result = tlx.amd_packed_dot2(lhs, rhs, tl.zeros((64, ), tl.float32), input_dtype=tl.bfloat16)
    tl.store(output_ptr + offsets, result)


def test_amd_packed_dot2_rejects_unpacked_inputs():
    with pytest.raises(CompilationError, match="lhs and rhs must contain packed input pairs as uint32"):
        compile_for_gfx950(
            _amd_packed_dot2_rejects_fp32_kernel,
            signature={"lhs_ptr": "*fp32", "rhs_ptr": "*fp32", "output_ptr": "*fp32"},
            constexprs={},
        )


@triton.jit
def _amd_packed_dot2_target_kernel(lhs_ptr, rhs_ptr, output_ptr, INPUT_DTYPE: tl.constexpr):
    offsets = tl.arange(0, 64)
    lhs = tl.load(lhs_ptr + offsets).to(tl.uint32)
    rhs = tl.load(rhs_ptr + offsets).to(tl.uint32)
    result = tlx.amd_packed_dot2(lhs, rhs, tl.zeros((64, ), tl.float32), input_dtype=INPUT_DTYPE)
    tl.store(output_ptr + offsets, result)


def test_amd_packed_dot2_rejects_gfx942():
    with pytest.raises(CompilationError, match="currently requires gfx950"):
        compile_for_gfx942(
            _amd_packed_dot2_target_kernel,
            signature={"lhs_ptr": "*i32", "rhs_ptr": "*i32", "output_ptr": "*fp32", "INPUT_DTYPE": "constexpr"},
            constexprs={"INPUT_DTYPE": tl.bfloat16},
        )


@triton.jit
def _amd_packed_dot2_rejects_dtype_kernel(lhs_ptr, rhs_ptr, output_ptr):
    offsets = tl.arange(0, 64)
    lhs = tl.load(lhs_ptr + offsets).to(tl.uint32)
    rhs = tl.load(rhs_ptr + offsets).to(tl.uint32)
    result = tlx.amd_packed_dot2(lhs, rhs, tl.zeros((64, ), tl.float32), input_dtype=tl.float32)
    tl.store(output_ptr + offsets, result)


def test_amd_packed_dot2_rejects_unsupported_input_dtype():
    with pytest.raises(CompilationError, match="input_dtype must be tl.float16 or tl.bfloat16"):
        compile_for_gfx950(
            _amd_packed_dot2_rejects_dtype_kernel,
            signature={"lhs_ptr": "*i32", "rhs_ptr": "*i32", "output_ptr": "*fp32"},
            constexprs={},
        )


@triton.jit
def _amd_dot_register_class_kernel(a_ptr, b_ptr, c_ptr, REGISTER_CLASS: tl.constexpr):
    offs_m = tl.arange(0, 64)
    offs_n = tl.arange(0, 64)
    offs_k = tl.arange(0, 32)
    a = tl.load(a_ptr + offs_m[:, None] * 32 + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * 64 + offs_n[None, :])
    c_ptrs = c_ptr + offs_m[:, None] * 64 + offs_n[None, :]
    # A loaded (non-constant) accumulator, so the input (C) is pinned as well as the result (D).
    acc = tl.load(c_ptrs)
    if REGISTER_CLASS == "none":
        acc = tlx.amd_dot(a, b, acc)
    else:
        acc = tlx.amd_dot(a, b, acc, register_class=REGISTER_CLASS)
    tl.store(c_ptrs, acc)


def _compile_amd_dot_register_class(register_class):
    return compile_for_gfx950(
        _amd_dot_register_class_kernel,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32"},
        constexprs={"REGISTER_CLASS": register_class},
    )


@pytest.mark.parametrize("register_class, constraint", [("agpr", "a"), ("vgpr", "v")])
def test_amd_dot_register_class_pins_mfma_accumulator_gfx950(register_class, constraint):
    """The request survives the MFMA rewrite and becomes tied register-class pins."""
    compiled = _compile_amd_dot_register_class(register_class)
    assert f'amdg.cd_regclass = "{constraint}"' in compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "llvm.amdgcn.mfma" in llir
    assert f'asm "", "={constraint},0"' in llir


def test_amd_dot_without_register_class_matches_tl_dot_gfx950():
    """Without a request, amd_dot is a plain dot: no attribute and no pins."""
    compiled = _compile_amd_dot_register_class("none")
    assert "amdg.cd_regclass" not in compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "llvm.amdgcn.mfma" in llir
    assert '"=a,0"' not in llir and '"=v,0"' not in llir


def test_amd_dot_rejects_unknown_register_class():
    # The backend attribute's spelling is not accepted at the frontend.
    with pytest.raises(CompilationError, match="register_class must be None"):
        _compile_amd_dot_register_class("a")


@triton.jit
def _amd_dot_explicit_kernel(a_ptr, b_ptr, output_ptr, ROLE: tl.constexpr, REGISTER_CLASS: tl.constexpr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 32)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :]), dot0, pin=False)
    b = tlx.require_layout(tl.load(b_ptr + reduction[:, None] * 128 + cols[None, :]), dot1, pin=False)
    acc = tlx.require_layout(tl.zeros((32, 128), tl.float32), mma, pin=False)
    if ROLE == "default":
        result = tlx.amd_dot(a, b, acc, mfma_order="explicit", initialize=True)
    elif REGISTER_CLASS == "none":
        result = tlx.amd_dot(a, b, acc, mfma_order="explicit", accumulator_role=ROLE, initialize=True)
    else:
        result = tlx.amd_dot(a, b, acc, register_class=REGISTER_CLASS, mfma_order="explicit", accumulator_role=ROLE,
                             initialize=True)
    if ROLE == "persistent":
        # The explicit order keeps amd_scheduled_mfma's completion semantics.
        result = tlx.amd_mfma_commit(result)
    tl.store(output_ptr + rows[:, None] * 128 + cols[None, :], result)


def _compile_amd_dot_explicit(role, register_class):
    return compile_for_gfx950(
        _amd_dot_explicit_kernel,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "output_ptr": "*fp32"},
        constexprs={"ROLE": role, "REGISTER_CLASS": register_class},
    )


@pytest.mark.parametrize("role, register_class, pinned", [("default", "none", False), ("transient", "none", False),
                                                          ("persistent", "none", True), ("persistent", "agpr", True),
                                                          ("persistent", "vgpr", True)])
def test_amd_dot_explicit_order_is_scheduled_mfma_gfx950(role, register_class, pinned):
    """mfma_order="explicit" is amd_scheduled_mfma: its op, its native lowering, its pins and its commit."""
    compiled = _compile_amd_dot_explicit(role, register_class)
    ttir = compiled.asm["ttir"]
    assert "amdg.scheduled_mfma" in ttir
    assert ("amdg.mfma_commit" in ttir) == (role == "persistent")
    assert "amdg.cd_regclass" not in compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "@llvm.amdgcn.mfma.f32.16x16x32.bf16" in llir
    constraint = {"none": "a", "agpr": "a", "vgpr": "v"}[register_class]
    assert (f'"={constraint},0"' in llir) == pinned


def test_amd_scheduled_mfma_is_amd_dot_explicit_order_gfx950():
    """The original name and the unified call produce the same IR."""
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_regclass_gfx950_kernel,
        signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "output_ptr": "*fp32"},
        constexprs={"ACC_CLASS": "agpr"},
    )
    unified = _compile_amd_dot_explicit("persistent", "agpr")
    assert compiled.asm["ttgir"].count("amdg.scheduled_mfma") == unified.asm["ttgir"].count("amdg.scheduled_mfma")
    assert compiled.asm["amdgcn"].count("v_mfma_f32_16x16x32_bf16") == unified.asm["amdgcn"].count(
        "v_mfma_f32_16x16x32_bf16")
    assert compiled.asm["llir"].count('"=a,0"') == unified.asm["llir"].count('"=a,0"')


@triton.jit
def _amd_scheduled_mfma_regclass_gfx950_kernel(a_ptr, b_ptr, output_ptr, ACC_CLASS: tl.constexpr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 32)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :]), dot0, pin=False)
    b = tlx.require_layout(tl.load(b_ptr + reduction[:, None] * 128 + cols[None, :]), dot1, pin=False)
    acc = tlx.require_layout(tl.zeros((32, 128), tl.float32), mma, pin=False)
    result = tlx.amd_scheduled_mfma(a, b, acc, accumulator_role="persistent", accumulator_register_class=ACC_CLASS,
                                    initialize=True)
    result = tlx.amd_mfma_commit(result)
    tl.store(output_ptr + rows[:, None] * 128 + cols[None, :], result)


@triton.jit
def _amd_dot_auto_with_role_kernel(a_ptr, b_ptr, c_ptr):
    offs_m = tl.arange(0, 64)
    offs_n = tl.arange(0, 64)
    offs_k = tl.arange(0, 32)
    a = tl.load(a_ptr + offs_m[:, None] * 32 + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * 64 + offs_n[None, :])
    c_ptrs = c_ptr + offs_m[:, None] * 64 + offs_n[None, :]
    acc = tlx.amd_dot(a, b, tl.load(c_ptrs), accumulator_role="persistent")
    tl.store(c_ptrs, acc)


def test_amd_dot_auto_order_is_phase_local():
    # A logical dot has no persistent-chain contract; the role stays "transient" under the auto order.
    with pytest.raises(CompilationError, match="no persistent-chain contract"):
        compile_for_gfx950(_amd_dot_auto_with_role_kernel,
                           signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32"}, constexprs={})


@triton.jit
def _warp_predicate_update(lhs, rhs, increment, side_ptr, offsets):
    tl.store(side_ptr + offsets, lhs)
    return lhs + increment, rhs - increment


@triton.jit
def _warp_predicate_kernel(x_ptr, lhs_ptr, rhs_ptr, side_ptr, size: tl.constexpr):
    offsets = tl.arange(0, size)
    lhs = tl.load(x_ptr + offsets)
    rhs = lhs * 2.0
    predicate = (offsets >= 64) & (offsets < 128) & (offsets % 5 < 2)
    lhs, rhs = tlx.warp_predicate(
        predicate,
        (lhs, rhs),
        _warp_predicate_update,
        args=(3.0, side_ptr, offsets),
    )
    tl.store(lhs_ptr + offsets, lhs)
    tl.store(rhs_ptr + offsets, rhs)


@pytest.mark.parametrize(
    "target,expected_warp_size",
    [
        (SM80, 32),
        (SM90, 32),
        (SM100, 32),
        (GFX942, 64),
        (GFX950, 64),
        (GFX1250, 32),
    ],
    ids=["sm80", "sm90", "sm100", "gfx942", "gfx950", "gfx1250"],
)
def test_raw_ttir_uses_target_warp_size(target, expected_warp_size):
    backend = triton.compiler.compiler.make_backend(target)
    options = backend.parse_options({})
    assert options.warp_size == expected_warp_size
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(
        fn=_async_local_slice_dot_kernel,
        signature={
            "q_ptr": "*fp16",
            "k_ptr": "*fp16",
            "output_ptr": "*fp32",
        },
        constexprs={},
    )

    module = source.make_ir(
        target,
        options,
        backend.get_codegen_implementation(options),
        backend.get_module_map(),
        context,
    )

    assert module.get_int_attr("ttg.threads-per-warp") == expected_warp_size


@triton.jit
def _explicit_mfma_reduce_add(a, b):
    return a + b


@triton.jit
def _explicit_mfma_batch_reduce_kernel(Input, Output, VERSION: tl.constexpr, INSTR_K: tl.constexpr,
                                       COLUMN_WARPS: tl.constexpr = 4):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=VERSION,
        instr_shape=[16, 16, INSTR_K],
        transposed=True,
        warps_per_cta=[2, 1, COLUMN_WARPS],
    )
    batch = tl.arange(0, 2)
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 64)
    offsets = batch[:, None, None] * 1024 + rows[None, :, None] * 64 + cols[None, None, :]
    values = tlx.require_layout(tl.load(Input + offsets), mma, pin=False)
    total = tl.reduce(values, 0, _explicit_mfma_reduce_add)
    output_offsets = tlx.require_layout(rows[:, None] * 64 + cols[None, :], tlx.slice_layout(mma, 0), pin=False)
    tl.store(Output + output_offsets, total)


def _lower_explicit_mfma_reduction_layouts(module, backend, options):
    from triton._C.libtriton import passes, tlx as tlx_ir

    backend.make_ttir(module, {}, options)
    pm = ir.pass_manager(module.context)
    pm.enable_debug()
    passes.ttir.add_convert_to_ttgpuir(pm, backend.get_target_name(options), options.num_warps, options.warp_size,
                                       options.num_ctas)
    tlx_ir.tlx_passes.add_tlx_resolve_placeholder_layouts(pm)
    pm.run(module, "explicit_mfma_reduction_layouts")


@pytest.mark.parametrize(
    "target,version,instr_k,num_warps,error",
    [
        pytest.param(GFX942, 3, 16, 8, None, id="gfx942"),
        pytest.param(GFX950, 4, 32, 8, None, id="gfx950"),
        pytest.param(GFX950, 4, 32, 4, "Layout has 8 warps per CTA, but the context requires 4 warps per CTA",
                     id="invalid-warps"),
        pytest.param(GFX1250, 4, 32, 8, "Layout has 64 threads per warp, but the module specifies 32 threads per warp",
                     id="invalid-wave-size"),
    ],
)
def test_explicit_mfma_reduction_deferred_layout_validation(target, version, instr_k, num_warps, error, capfd):
    from triton.compiler.code_generator import ast_to_ttir

    backend = triton.compiler.compiler.make_backend(target)
    options = backend.parse_options({"num_warps": num_warps})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(
        fn=_explicit_mfma_batch_reduce_kernel,
        signature={"Input": "*fp32", "Output": "*fp32"},
        constexprs={"VERSION": version, "INSTR_K": instr_k, "COLUMN_WARPS": 4},
    )
    codegen_fns = backend.get_codegen_implementation(options)
    # Layout verification must wait until target and execution context are known.
    module = ast_to_ttir(source.fn, source, context=context, options=options, codegen_fns=codegen_fns,
                         module_map=backend.get_module_map())
    codegen_fns["post_ast_lowering"](module)
    assert module.verify()
    if error is not None:
        with pytest.raises(RuntimeError):
            _lower_explicit_mfma_reduction_layouts(module, backend, options)
        assert error in capfd.readouterr().err
        return
    _lower_explicit_mfma_reduction_layouts(module, backend, options)
    assert module.verify()
    assert "tt.reduce" in str(module)
    assert "#ttg.slice" in str(module)
    assert "#tlx.no_verify_layout" not in str(module)


@triton.jit
def _explicit_mfma_batch_reduce_ws_kernel(Input, Output, VERSION: tl.constexpr, INSTR_K: tl.constexpr,
                                          PARTITION_WARPS: tl.constexpr):
    with tlx.async_tasks():
        with tlx.async_task("default"):
            _ = tl.arange(0, 1)
        with tlx.async_task(num_warps=PARTITION_WARPS):
            _explicit_mfma_batch_reduce_kernel(Input, Output, VERSION, INSTR_K, COLUMN_WARPS=2)


@pytest.mark.parametrize("target,version,instr_k", [(GFX942, 3, 16), (GFX950, 4, 32)])
@pytest.mark.parametrize("partition_warps", [4, 2])
def test_explicit_mfma_reduction_helper_partition_warp_count(target, version, instr_k, partition_warps, capfd):
    backend = triton.compiler.compiler.make_backend(target)
    options = backend.parse_options({"num_warps": 8})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(
        fn=_explicit_mfma_batch_reduce_ws_kernel,
        signature={"Input": "*fp32", "Output": "*fp32"},
        constexprs={"VERSION": version, "INSTR_K": instr_k, "PARTITION_WARPS": partition_warps},
    )
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    assert module.verify()
    if partition_warps == 2:
        with pytest.raises(RuntimeError):
            _lower_explicit_mfma_reduction_layouts(module, backend, options)
        assert "Layout has 4 warps per CTA, but the context requires 2 warps per CTA" in capfd.readouterr().err
        return
    _lower_explicit_mfma_reduction_layouts(module, backend, options)
    assert module.verify()
    module_text = str(module)
    assert "tt.call" not in module_text
    assert "tt.reduce" in module_text
    assert "num_warps(4)" in module_text
    assert "#tlx.no_verify_layout" not in module_text


@triton.jit
def _nested_warp_predicate_inner(value):
    return value + 1.0


@triton.jit
def _nested_warp_predicate_outer(value, predicate):
    return tlx.warp_predicate(predicate, value, _nested_warp_predicate_inner)


@triton.jit
def _nested_warp_predicate_kernel(x_ptr, output_ptr):
    offsets = tl.arange(0, 256)
    value = tl.load(x_ptr + offsets)
    predicate = offsets % 3 == 0
    value = tlx.warp_predicate(
        predicate,
        value,
        _nested_warp_predicate_outer,
        args=(predicate, ),
    )
    tl.store(output_ptr + offsets, value)


@triton.jit
def _warp_predicate_cross_wave_reduce(value):
    return value + tl.sum(value, axis=0)


@triton.jit
def _warp_predicate_cross_wave_reduce_kernel(x_ptr, output_ptr, size: tl.constexpr):
    offsets = tl.arange(0, size)
    value = tl.load(x_ptr + offsets)
    wave = tlx.thread_id(0) // 64
    predicate = wave >= 2
    value = tlx.warp_predicate(predicate, value, _warp_predicate_cross_wave_reduce, wave_uniform=True)
    tl.store(output_ptr + offsets, value)


@triton.jit
def _warp_predicate_warp_local_reduce(value):
    row_sum = tl.sum(value, axis=1)
    return value + row_sum[:, None]


@triton.jit
def _warp_predicate_warp_local_reduce_kernel(x_ptr, output_ptr):
    offsets = tl.arange(0, 256)
    value = tl.reshape(tl.load(x_ptr + offsets), (4, 64))
    wave = tlx.thread_id(0) // 64
    predicate = wave >= 2
    value = tlx.warp_predicate(predicate, value, _warp_predicate_warp_local_reduce, wave_uniform=True)
    tl.store(output_ptr + offsets, tl.reshape(value, (256, )))


@triton.jit
def _warp_predicate_lane_divergent_reduce_kernel(x_ptr, output_ptr):
    offsets = tl.arange(0, 256)
    value = tl.reshape(tl.load(x_ptr + offsets), (4, 64))
    predicate = tlx.thread_id(0) % 2 == 0
    value = tlx.warp_predicate(predicate, value, _warp_predicate_warp_local_reduce)
    tl.store(output_ptr + offsets, tl.reshape(value, (256, )))


@triton.jit
def _async_local_slice_dot_kernel(q_ptr, k_ptr, output_ptr):
    rows = tl.arange(0, 128)
    cols = tl.arange(0, 32)
    reduction = tl.arange(0, 128)
    q = tl.load(q_ptr + rows[:, None] * 128 + reduction[None, :])

    k_rows = tl.arange(0, 64)
    k_ptrs = k_ptr + k_rows[:, None] * 128 + reduction[None, :]
    k_buffers = tlx.local_alloc((64, 128), tl.float16, 1)
    k_view = tlx.local_view(k_buffers, 0)
    token = tlx.async_load(k_ptrs, k_view)
    tlx.async_load_commit_group([token])
    wait = tlx.async_load_wait_group(0)

    k_lo = tlx.local_slice(k_view, [0, 0], [32, 128])
    kt = tlx.local_load(tlx.local_trans(k_lo), token=wait, relaxed=True)
    result = tl.dot(q, kt)
    tl.store(output_ptr + rows[:, None] * 32 + cols[None, :], result)


@triton.jit
def _warp_vote_kernel(x_ptr, all_ptr, any_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    predicate = tl.load(x_ptr + offsets) != 0
    all_value = tlx.warp_all(predicate).to(tl.int32)
    any_value = tlx.warp_any(predicate).to(tl.int32)
    tl.store(all_ptr + offsets, all_value)
    tl.store(any_ptr + offsets, any_value)


@triton.jit
def _warp_vote_scalar_predicate_kernel(output):
    predicate = tl.program_id(0) == 0
    tl.store(output, tlx.warp_all(predicate).to(tl.int32))


@triton.jit
def _shared_concrete_helper(values):
    return values


@triton.jit
def _shared_concrete_helper_kernel(x_ptr, y_ptr):
    layout_m: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    layout_n: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    offsets = rows[:, None] * 64 + cols[None, :]
    values = tl.load(x_ptr + offsets)
    values_m = tlx.require_layout(values, layout_m, pin=False)
    values_n = tlx.require_layout(values, layout_n, pin=False)
    result_m = _shared_concrete_helper(values_m)
    result_n = _shared_concrete_helper(values_n)
    output_m = tlx.require_layout(y_ptr + offsets, layout_m, pin=False)
    output_n = tlx.require_layout(y_ptr + 4096 + offsets, layout_n, pin=False)
    tl.store(output_m, result_m)
    tl.store(output_n, result_n)


@triton.jit
def _concrete_dot_loop_helper(lhs, rhs, acc):
    for _ in tl.range(0, 2, num_stages=1):
        acc = tl.dot(lhs, rhs, acc=acc, out_dtype=tl.float32)
    return acc


@triton.jit
def _concrete_dot_loop_helper_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    out_ptr,
    CAST_BEFORE_RELEASE: tl.constexpr,
    RELAXED_RELEASE: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    consumer_layout: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    m = tl.arange(0, 64)
    n = tl.arange(0, 64)
    k = tl.arange(0, 32)
    lhs = tl.load(a_ptr + m[:, None] * 32 + k[None, :])
    rhs = tl.load(b_ptr + k[:, None] * 64 + n[None, :])
    lhs = tlx.require_layout(lhs, dot0, pin=False)
    rhs = tlx.require_layout(rhs, dot1, pin=False)
    acc = tlx.zeros([64, 64], dtype=tl.float32, layout=mma)
    result = _concrete_dot_loop_helper(lhs, rhs, acc)
    offsets = m[:, None] * 64 + n[None, :]
    bias = tlx.require_layout(tl.load(bias_ptr + offsets), mma, pin=False)
    result += bias
    if CAST_BEFORE_RELEASE:
        result = result.to(tl.bfloat16)
    result = tlx.release_layout(result, relaxed=RELAXED_RELEASE)
    result = tlx.require_layout(result, consumer_layout, pin=False)
    output = tlx.require_layout(out_ptr + offsets, consumer_layout, pin=False)
    tl.store(output, result)


def test_concrete_dot_loop_helper_result_layout_compiles_gfx950():
    compiled = compile_for_gfx950(
        _concrete_dot_loop_helper_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "bias_ptr": "*fp32",
            "out_ptr": "*fp32",
        },
        constexprs={"CAST_BEFORE_RELEASE": False, "RELAXED_RELEASE": False},
    )
    assert "amdgcn" in compiled.asm
    assert "scf.for" in compiled.asm["ttir"]
    assert "#ttg.amd_mfma" in compiled.asm["ttgir"]
    assert "#tlx.no_verify_layout" not in compiled.asm["ttgir"]


@pytest.mark.parametrize("relaxed", [False, True])
def test_release_layout_accepts_cast_helper_result_gfx950(relaxed):
    module = make_ir_for_target(
        _concrete_dot_loop_helper_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "bias_ptr": "*fp32",
            "out_ptr": "*bf16",
        },
        constexprs={"CAST_BEFORE_RELEASE": True, "RELAXED_RELEASE": relaxed},
        target=GFX950,
    )
    ttir = str(module)
    assert "tt.call" in ttir
    assert "arith.addf" in ttir
    assert "arith.truncf" in ttir
    release_line = next(line for line in ttir.splitlines() if "tlx.release_layout" in line)
    assert ("relaxed = true" in release_line) == relaxed
    assert ttir.index("arith.truncf") < ttir.index("tlx.release_layout")


@triton.jit
def _mixed_helper_results(values, condition, LAYOUT: tl.constexpr):
    # The frontend emits an encoding-free return for the else path and the
    # trailing unreachable block.  Fixup must bridge only result 0; result 1
    # intentionally remains encoding-free.
    if condition:
        concrete = tlx.require_layout(values, LAYOUT, pin=False)
        return concrete, values
    return values, values


@triton.jit
def _mixed_helper_results_kernel(x_ptr, y_ptr, condition):
    value_layout: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 64)
    offsets = rows[:, None] * 64 + cols[None, :]
    values = tl.load(x_ptr + offsets)
    concrete, deferred = _mixed_helper_results(values, condition, value_layout)
    concrete_offsets = tlx.require_layout(y_ptr + offsets, value_layout, pin=False)
    # Consume the siblings under different ABIs.  If fixup retypes the shared
    # producer, the encoding-free store below becomes invalid.
    tl.store(concrete_offsets, concrete)
    tl.store(y_ptr + 1024 + offsets, deferred)


@triton.jit
def _concrete_layout_while_kernel(x_ptr, y_ptr, count):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 64)
    offsets = rows[:, None] * 64 + cols[None, :]
    values = tl.load(x_ptr + offsets)
    i = 0
    while i < count:
        values = tlx.require_layout(values, mma, pin=False)
        values += 1.0
        i += 1
    tl.store(y_ptr + offsets, values)


@triton.jit
def _slice_layout_validation_kernel(output, layout: tl.constexpr):
    values = tlx.zeros([16], tl.float32, layout=layout)
    tl.store(output + tl.arange(0, 16), values)


@triton.jit
def _concrete_predicate_scale(value, scale):
    return value * scale


@triton.jit
def _concrete_dot_control_flow_helper(a, b, condition, predicate, MMA: tl.constexpr, DOT0: tl.constexpr,
                                      DOT1: tl.constexpr):
    a = tlx.require_layout(a, DOT0, pin=False)
    b = tlx.require_layout(b, DOT1, pin=False)
    acc = tlx.require_layout(tl.zeros((16, 64), tl.float32), MMA, pin=False)
    result = tl.dot(a, b, acc)
    if condition:
        result = result * 2.0
    else:
        result = result + 1.0
    return tlx.warp_predicate(predicate, result, _concrete_predicate_scale, args=(0.5, ))


@triton.jit
def _concrete_helper_release_kernel(a_ptr, b_ptr, output_ptr, condition):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :])
    predicate = (rows[:, None] < 8) & (cols[None, :] >= 0)
    concrete = _concrete_dot_control_flow_helper(a, b, condition, predicate, mma, dot0, dot1)

    offsets = rows[:, None] * 64 + cols[None, :]
    # Fixup must specialize this pointer use when the helper result acquires
    # its concrete MFMA layout.
    tl.store(output_ptr + offsets, concrete)
    # The call result is still encoding-free while the Python frontend builds
    # this operation. The release remains as a deliberate layout-domain edge
    # after helper-ABI specialization and lets this store choose a fresh layout.
    generic = tlx.release_layout(concrete)
    tl.store(output_ptr + 1024 + offsets, generic)


@triton.jit
def _placeholder_mixed_results(values):
    zeros = tl.zeros(values.shape, tl.float32)
    combined = values + zeros
    reduced = tl.sum(values, axis=1)
    return combined, reduced, zeros


@triton.jit
def _placeholder_mixed_results_kernel(x_ptr, y_ptr):
    value_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (4, )),
        stride=((4, 256), (1, )),
    )
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 64)
    offsets = rows[:, None] * 64 + cols[None, :]
    values = tl.load(x_ptr + offsets)
    values = tlx.require_layout(values, value_layout)
    combined, reduced, zeros = _placeholder_mixed_results(values)
    tl.store(y_ptr + offsets, combined + zeros)
    tl.store(y_ptr + 1024 + rows, reduced)


@triton.jit
def _buffer_load_contiguity_kernel(x_ptr, y_ptr):
    load_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (4, )),
        stride=((4, 256), (1, )),
    )
    offsets = tl.arange(0, 1024).to(tl.int32)
    offsets = tlx.require_layout(offsets, load_layout, pin=False)
    values = tlx.buffer_load(x_ptr, offsets, contiguity=4)
    tl.store(y_ptr + offsets, values)


@triton.jit
def _buffer_load_contiguity_helper(x_ptr, y_ptr, offsets, k, SHIFT: tl.constexpr):
    if SHIFT:
        offsets = offsets + k
    values = tlx.buffer_load(x_ptr, offsets, contiguity=4)
    tl.store(y_ptr + offsets, values)


@triton.jit
def _buffer_load_contiguity_helper_kernel(x_ptr, y_ptr, k, SHIFT: tl.constexpr, UNPINNED_TOO: tl.constexpr):
    # Packed MXFP scale pairs [rows, g % 4, g // 4, step]: a thread's first
    # registers step +1 and +2 bytes, so four contiguous bytes span the last
    # two tensor dimensions and only the pinned layout establishes them.
    scale_layout: tl.constexpr = tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2)),
                                            stride=((4, 8, 16, 32, 64, 128, 256, 512), (1, 2, 1024)))
    rows = tl.arange(0, 128)
    offsets = rows[:, None, None, None] * 16 + tl.arange(0, 4)[None, :, None, None] * 4 + \
        tl.arange(0, 2)[None, None, :, None] * 2 + tl.arange(0, 2)[None, None, None, :]
    offsets = offsets.to(tl.int32)
    _buffer_load_contiguity_helper(x_ptr, y_ptr, tlx.require_layout(offsets, scale_layout, pin=True), k, SHIFT)
    if UNPINNED_TOO:
        _buffer_load_contiguity_helper(x_ptr + 4096, y_ptr + 4096, offsets, k, SHIFT)


@triton.jit
def _buffer_store_mfma_layout_kernel(
    out_ptr,
    mask_boundary,
    CONTIGUITY: tl.constexpr,
):
    store_layout: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 2],
    )
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 32)
    offsets = (rows[:, None] * 32 + cols[None, :]).to(tl.int32)
    values = tl.full((64, 32), 1.0, tl.bfloat16)
    values = tlx.require_layout(values, store_layout)
    mask_boundary = mask_boundary - mask_boundary % CONTIGUITY
    tlx.buffer_store(
        values,
        out_ptr,
        offsets,
        mask=offsets < mask_boundary,
        contiguity=CONTIGUITY,
    )


@pytest.mark.parametrize(
    "contiguity,opcode",
    [(2, "buffer_store_dword"), (4, "buffer_store_dwordx2")],
    ids=["width2", "width4"],
)
def test_buffer_store_mfma_layout_vectorizes_gfx950(contiguity, opcode):
    compiled = compile_for_gfx950(
        _buffer_store_mfma_layout_kernel,
        signature={
            "out_ptr": "*bf16",
            "mask_boundary": "i32",
            "CONTIGUITY": "constexpr",
        },
        constexprs={"CONTIGUITY": contiguity},
    )

    ttir = compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert ttir.count("tlx.require_layout") == 3
    assert "#ttg.amd_mfma" in ttgir
    assert "isTransposed = true" in ttgir
    assert "amdg.buffer_store" in ttgir
    assert f"contiguity = {contiguity}" in ttgir
    assert "tlx.preserve_layout" not in ttgir
    assert re.search(rf"^\s*{opcode}\b", amdgcn, re.MULTILINE)
    assert "buffer_store_short" not in amdgcn


@pytest.mark.parametrize("contiguity", [0, 3, True], ids=["zero", "non-power-of-two", "bool"])
def test_buffer_store_rejects_invalid_contiguity_gfx950(contiguity):
    with pytest.raises(CompilationError, match="contiguity must be a positive power of two"):
        compile_for_gfx950(
            _buffer_store_mfma_layout_kernel,
            signature={
                "out_ptr": "*bf16",
                "mask_boundary": "i32",
                "CONTIGUITY": "constexpr",
            },
            constexprs={"CONTIGUITY": contiguity},
        )


def test_buffer_store_rejects_contiguity_wider_than_layout_gfx950():
    with pytest.raises(RuntimeError, match="exceeds physical layout contiguity"):
        compile_for_gfx950(
            _buffer_store_mfma_layout_kernel,
            signature={
                "out_ptr": "*bf16",
                "mask_boundary": "i32",
                "CONTIGUITY": "constexpr",
            },
            constexprs={"CONTIGUITY": 8},
        )


@triton.jit
def _buffer_store_without_layout_kernel(out_ptr, CONTIGUITY: tl.constexpr):
    offsets = tl.arange(0, 128).to(tl.int32)
    values = tl.full((128, ), 1.0, tl.bfloat16)
    tlx.buffer_store(values, out_ptr, offsets, contiguity=CONTIGUITY)


def test_buffer_store_rejects_contiguity_without_layout_gfx950():
    with pytest.raises(
            CompilationError,
            match="contiguity > 1 requires stored_value to be pinned with tlx.require_layout",
    ):
        compile_for_gfx950(
            _buffer_store_without_layout_kernel,
            signature={"out_ptr": "*bf16", "CONTIGUITY": "constexpr"},
            constexprs={"CONTIGUITY": 2},
        )


@triton.jit
def _buffer_store_overwide_hint_kernel(in_ptr, out_ptr):
    store_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (16, )),
        stride=((16, 1024), (1, )),
    )
    offsets = tl.arange(0, 4096).to(tl.int32)
    values = tl.load(in_ptr + offsets)
    values = tlx.require_layout(values, store_layout)
    tlx.buffer_store(
        values,
        out_ptr,
        offsets,
        contiguity=16,
    )


def test_buffer_store_caps_overwide_hint_to_128_bits_gfx950():
    compiled = compile_for_gfx950(
        _buffer_store_overwide_hint_kernel,
        signature={"in_ptr": "*bf16", "out_ptr": "*bf16"},
        constexprs={},
    )

    assert "contiguity = 16" in compiled.asm["ttgir"]
    assert "buffer_store_dwordx4" in compiled.asm["amdgcn"]
    assert "buffer_store_dwordx8" not in compiled.asm["amdgcn"]


@triton.jit
def _dot_scaled_register_class_kernel(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, A_FORMAT: tl.constexpr,
                                      REGISTER_CLASS: tl.constexpr):
    m = tl.arange(0, 64)
    n = tl.arange(0, 64)
    k = tl.arange(0, 128)
    ks = tl.arange(0, 4)
    a = tl.load(a_ptr + m[:, None] * 128 + k[None, :])
    b = tl.load(b_ptr + k[:, None] * 64 + n[None, :])
    bs = tl.load(bs_ptr + n[:, None] * 4 + ks[None, :])
    if A_FORMAT == "bf16":
        a_scale = None
    else:
        a_scale = tl.load(as_ptr + m[:, None] * 4 + ks[None, :])
    acc = tl.zeros((64, 64), tl.float32)
    for _ in range(2):
        acc = tlx.dot_scaled(a, a_scale, A_FORMAT, b, bs, "e4m3", acc, register_class=REGISTER_CLASS)
    tl.store(c_ptr + m[:, None] * 64 + n[None, :], acc)


@pytest.mark.parametrize("a_format", ["e4m3", "bf16"])
@pytest.mark.parametrize("register_class", ["agpr", "vgpr"])
def test_dot_scaled_register_class_gfx950(a_format, register_class):
    # e4m3 x e4m3 lowers to the scaled MFMA, bf16 x e4m3 is decomposed into a
    # bf16 dot; the accumulator pin must survive both rewrites.
    compiled = compile_for_gfx950(
        _dot_scaled_register_class_kernel,
        signature={
            "a_ptr": "*bf16" if a_format == "bf16" else "*u8",
            "as_ptr": "*u8",
            "b_ptr": "*u8",
            "bs_ptr": "*u8",
            "c_ptr": "*fp32",
            "A_FORMAT": "constexpr",
            "REGISTER_CLASS": "constexpr",
        },
        constexprs={"A_FORMAT": a_format, "REGISTER_CLASS": register_class},
    )

    regclass = {"agpr": "a", "vgpr": "v"}[register_class]
    assert f'amdg.cd_regclass = "{regclass}"' in compiled.asm["ttgir"]
    mfma = "v_mfma_f32_" if a_format == "bf16" else "v_mfma_scale_f32_"
    dsts = re.findall(rf"^\s*{mfma}\S+\s+([av])\[", compiled.asm["amdgcn"], re.MULTILINE)
    assert dsts and set(dsts) == {regclass}


@triton.jit
def _buffer_load_to_local_contiguity_kernel(
    x_ptr,
    mask_boundary,
    CONTIGUITY: tl.constexpr,
):
    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for(
        [(512, 16)],
        [32, 16],
        order=[1, 0],
    )
    k = tl.arange(0, 32)
    m = tl.arange(0, 16)
    offsets = (k[:, None] * 16 + m[None, :]).to(tl.int32)
    pair_boundary = mask_boundary - mask_boundary % 2
    mask = (k[:, None] < 32) & (m[None, :] < pair_boundary)
    buffer = tlx.local_alloc((32, 16), tl.bfloat16, 1, layout=shared_layout)
    tlx.buffer_load_to_local(
        tlx.local_view(buffer, 0),
        x_ptr,
        offsets,
        mask=mask,
        contiguity=CONTIGUITY,
    )


def test_buffer_load_to_local_contiguity_vectorizes_gfx950():
    compiled = compile_for_gfx950(
        _buffer_load_to_local_contiguity_kernel,
        signature={
            "x_ptr": "*bf16",
            "mask_boundary": "i32",
            "CONTIGUITY": "constexpr",
        },
        constexprs={"CONTIGUITY": 2},
    )

    ttgir = compiled.asm["ttgir"]
    assert "amdg.buffer_load_to_local" in ttgir
    assert "contiguity = 2" in ttgir
    assert re.search(r"^\s*buffer_load_[^\n]*\blds\s*$", compiled.asm["amdgcn"], re.MULTILINE)


@triton.jit
def _buffer_load_to_local_contiguity_subslice_kernel(x_ptr):
    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for(
        [(512, 16)],
        [32, 16],
        order=[1, 0],
    )
    k = tl.arange(0, 32)
    m = tl.arange(0, 16)
    offsets = (k[:, None] * 16 + m[None, :]).to(tl.int32)
    buffer = tlx.local_alloc((32, 16), tl.bfloat16, 1, layout=shared_layout)
    destination = tlx.local_slice(
        tlx.local_view(buffer, 0),
        [0, 0],
        [32, 16],
    )
    tlx.buffer_load_to_local(
        destination,
        x_ptr,
        offsets,
        contiguity=2,
    )


def test_buffer_load_to_local_contiguity_vectorizes_subslice_gfx950():
    compiled = compile_for_gfx950(
        _buffer_load_to_local_contiguity_subslice_kernel,
        signature={"x_ptr": "*bf16"},
        constexprs={},
    )

    ttgir = compiled.asm["ttgir"]
    assert "amdg.buffer_load_to_local" in ttgir
    assert "contiguity = 2" in ttgir
    assert re.search(r"^\s*buffer_load_[^\n]*\blds\s*$", compiled.asm["amdgcn"], re.MULTILINE)


@pytest.mark.parametrize("contiguity", [0, 3, True], ids=["zero", "non-power-of-two", "bool"])
def test_buffer_load_to_local_rejects_invalid_contiguity_gfx950(contiguity):
    with pytest.raises(CompilationError, match="contiguity must be a positive power of two"):
        compile_for_gfx950(
            _buffer_load_to_local_contiguity_kernel,
            signature={
                "x_ptr": "*bf16",
                "mask_boundary": "i32",
                "CONTIGUITY": "constexpr",
            },
            constexprs={"CONTIGUITY": contiguity},
        )


@triton.jit
def _buffer_load_to_local_unpinned_contiguity_kernel(x_ptr):
    k = tl.arange(0, 32)
    m = tl.arange(0, 16)
    offsets = (k[:, None] * 16 + m[None, :]).to(tl.int32)
    buffer = tlx.local_alloc((32, 16), tl.bfloat16, 1)
    tlx.buffer_load_to_local(
        tlx.local_view(buffer, 0),
        x_ptr,
        offsets,
        contiguity=2,
    )


def test_buffer_load_to_local_contiguity_rejects_unpinned_destination_gfx950():
    with pytest.raises(
            RuntimeError,
            match="contiguity > 1 requires a supported view of a user-pinned padded_shared destination",
    ):
        compile_for_gfx950(
            _buffer_load_to_local_unpinned_contiguity_kernel,
            signature={"x_ptr": "*bf16"},
            constexprs={},
        )


@triton.jit
def _buffer_atomic_contiguity_layout_anchor_kernel(x_ptr, atomic_ptr, y_ptr):
    contiguous_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (4, )),
        stride=((4, 256), (1, )),
    )
    competing_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (4, )),
        stride=((1, 256), (64, )),
    )
    offsets = tl.arange(0, 1024).to(tl.int32)
    offsets = tlx.require_layout(offsets, contiguous_layout, pin=False)
    values = tl.load(x_ptr + offsets)
    values = tlx.require_layout(values, contiguous_layout, pin=False)
    previous = tlx.buffer_atomic_add(
        atomic_ptr,
        offsets,
        values,
        sem="relaxed",
        contiguity=2,
    )
    previous = tlx.require_layout(previous, competing_layout)
    output_offsets = tlx.require_layout(y_ptr + offsets, competing_layout)
    tl.store(output_offsets, previous)


@triton.jit
def _masked_buffer_atomic_contiguity_kernel(
    x_ptr,
    atomic_ptr,
    MASK_BOUNDARY: tl.constexpr,
):
    contiguous_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (4, )),
        stride=((4, 256), (1, )),
    )
    offsets = tl.arange(0, 1024).to(tl.int32)
    offsets = tlx.require_layout(offsets, contiguous_layout, pin=False)
    values = tl.load(x_ptr + offsets)
    values = tlx.require_layout(values, contiguous_layout, pin=False)
    tlx.buffer_atomic_add(
        atomic_ptr,
        offsets,
        values,
        mask=offsets < MASK_BOUNDARY,
        sem="relaxed",
        contiguity=2,
    )


@triton.jit
def _unsupported_i16_buffer_atomic_kernel(atomic_ptr):
    offsets = tl.arange(0, 64).to(tl.int32)
    values = tl.zeros((64, ), tl.int16)
    tlx.buffer_atomic_add(atomic_ptr, offsets, values)


@triton.jit
def _availability_local_index_kernel(x_ptr, indices_ptr, output_ptr, SCATTER: tl.constexpr):
    offsets = tl.arange(0, 256)
    values = tl.load(x_ptr + offsets)
    indices = tl.load(indices_ptr + offsets)
    buffers = tlx.local_alloc((256, ), tl.float32, 1)
    shared = tlx.local_view(buffers, 0)
    if SCATTER:
        tlx.local_store(shared, tl.zeros((256, ), tl.float32))
        tlx.local_scatter(shared, values, indices, 0)
        result = tlx.local_load(shared)
    else:
        tlx.local_store(shared, values)
        result = tlx.local_gather(shared, indices, 0)
    tl.store(output_ptr + offsets, result)


@pytest.mark.parametrize("target", [GFX942, GFX950, GFX1250], ids=["gfx942", "gfx950", "gfx1250"])
@pytest.mark.parametrize("scatter", [False, True], ids=["gather", "scatter"])
def test_availability_local_index_compiles_amd(target, scatter):
    compiled = compile_for_target(
        _availability_local_index_kernel,
        signature={"x_ptr": "*fp32", "indices_ptr": "*i32", "output_ptr": "*fp32"},
        constexprs={"SCATTER": scatter},
        target=target,
    )
    operation = "scatter" if scatter else "gather"
    assert f"ttg.local_{operation}" in compiled.asm["ttgir"]
    assert compiled.asm["amdgcn"]


@triton.jit
def _availability_buffer_atomic_kernel(x_ptr, atomic_ptr, LANES: tl.constexpr):
    layout: tl.constexpr = tlx.layout(shape=((LANES, 4), (2, )), stride=((2, LANES * 2), (1, )))
    offsets = tlx.require_layout(tl.arange(0, LANES * 8).to(tl.int32), layout, pin=False)
    values = tlx.require_layout(tl.load(x_ptr + offsets), layout, pin=False)
    tlx.buffer_atomic_add(atomic_ptr, offsets, values, sem="relaxed", contiguity=2)


@pytest.mark.parametrize(
    "target,dtype",
    [
        pytest.param(target, dtype, id=f"{target.arch}-{dtype}")
        for target in [GFX942, GFX950, GFX1250]
        for dtype in ["fp16", "bf16", "fp32", "fp64", "i32", "i64"]
        if not (target == GFX942 and dtype == "bf16")
    ],
)
def test_availability_buffer_atomic_add_compiles_amd(target, dtype):
    compiled = compile_for_target(
        _availability_buffer_atomic_kernel,
        signature={"x_ptr": f"*{dtype}", "atomic_ptr": f"*{dtype}"},
        constexprs={"LANES": target.warp_size},
        target=target,
    )
    assert "amdg.buffer_atomic_rmw" in compiled.asm["ttgir"]
    assert "buffer_atomic" in compiled.asm["amdgcn"]


def test_availability_buffer_atomic_bf16_rejects_gfx942():
    with pytest.raises(RuntimeError, match="fadd is unsupported for this type on the target"):
        compile_for_gfx942(
            _availability_buffer_atomic_kernel,
            signature={"x_ptr": "*bf16", "atomic_ptr": "*bf16"},
            constexprs={"LANES": 64},
        )


@triton.jit
def _buffer_atomic_load_kernel(ptr, output_ptr, LANES: tl.constexpr, SCOPE: tl.constexpr, LOAD_ALL_LANES: tl.constexpr):
    # Sixteen elements, with every remaining lane and wave bit replicating them.
    layout: tl.constexpr = tlx.layout(shape=((16, LANES * 4 // 16), (1, )), stride=((1, 0), (0, )))
    offsets = tlx.require_layout(tl.arange(0, 16).to(tl.int32), layout)
    values = tlx.buffer_atomic_load(
        ptr,
        offsets,
        mask=offsets < 12,
        sem="relaxed",
        scope=SCOPE,
        load_all_lanes=LOAD_ALL_LANES,
    )
    tl.store(output_ptr + offsets, values)


@pytest.mark.parametrize(
    "target,scope,load",
    [
        (GFX942, "gpu", r"buffer_load_dwordx2 .* sc1"),
        (GFX942, "sys", r"buffer_load_dwordx2 .* sc0 sc1"),
        (GFX950, "gpu", r"buffer_load_dwordx2 .* sc1"),
        (GFX950, "sys", r"buffer_load_dwordx2 .* sc0 sc1"),
        (GFX1250, "gpu", r"buffer_load_b64 .* scope:SCOPE_DEV"),
        (GFX1250, "sys", r"buffer_load_b64 .* scope:SCOPE_SYS"),
    ],
    ids=["gfx942-gpu", "gfx942-sys", "gfx950-gpu", "gfx950-sys", "gfx1250-gpu", "gfx1250-sys"],
)
def test_buffer_atomic_load_all_lanes_replicated_compiles_amd(target, scope, load):
    compiled = compile_for_target(
        _buffer_atomic_load_kernel,
        signature={"ptr": "*i64", "output_ptr": "*i64"},
        constexprs={"LANES": target.warp_size, "SCOPE": scope, "LOAD_ALL_LANES": True},
        target=target,
    )
    assert "amdg.buffer_atomic_load relaxed" in compiled.asm["ttgir"]
    assert "load_all_lanes = true" in compiled.asm["ttgir"]
    assert "llvm.amdgcn.raw.ptr.atomic.buffer.load" in compiled.asm["llir"]
    assert re.search(load, compiled.asm["amdgcn"])
    assert "s_barrier" not in compiled.asm["amdgcn"]


def test_buffer_atomic_load_replicated_broadcasts_by_default():
    compiled = compile_for_gfx950(
        _buffer_atomic_load_kernel,
        signature={"ptr": "*i64", "output_ptr": "*i64"},
        constexprs={"LANES": 64, "SCOPE": "gpu", "LOAD_ALL_LANES": False},
    )
    assert "amdg.buffer_atomic_load relaxed" in compiled.asm["ttgir"]
    assert "load_all_lanes = true" not in compiled.asm["ttgir"]
    assert "s_barrier" in compiled.asm["amdgcn"]


@triton.jit
def _buffer_atomic_load_unpinned_kernel(ptr, output_ptr):
    offsets = tl.arange(0, 64).to(tl.int32)
    values = tlx.buffer_atomic_load(ptr, offsets)
    tl.store(output_ptr + offsets, values)


def test_buffer_atomic_load_unpinned_compiles_amd():
    compiled = compile_for_gfx950(
        _buffer_atomic_load_unpinned_kernel,
        signature={"ptr": "*i32", "output_ptr": "*i32"},
        constexprs={},
    )
    assert "amdg.buffer_atomic_load acquire" in compiled.asm["ttgir"]
    assert "buffer_load_dword" in compiled.asm["amdgcn"]


@triton.jit
def _buffer_atomic_load_all_lanes_acquire_kernel(ptr, output_ptr):
    offsets = tl.arange(0, 64).to(tl.int32)
    values = tlx.buffer_atomic_load(ptr, offsets, sem="acquire", load_all_lanes=True)
    tl.store(output_ptr + offsets, values)


def test_buffer_atomic_load_all_lanes_rejects_acquire():
    with pytest.raises(CompilationError, match="load_all_lanes requires relaxed semantics"):
        compile_for_gfx950(
            _buffer_atomic_load_all_lanes_acquire_kernel,
            signature={"ptr": "*i32", "output_ptr": "*i32"},
            constexprs={},
        )


def test_availability_buffer_load_to_local_rejects_gfx1250():
    with pytest.raises(RuntimeError, match="BufferLoadToLocal unsupported on target architecture"):
        compile_for_gfx1250(
            _buffer_load_to_local_contiguity_subslice_kernel,
            signature={"x_ptr": "*bf16"},
            constexprs={},
        )


def test_availability_scheduled_mfma_rejects_gfx1250():
    with pytest.raises(RuntimeError, match="supported only on CDNA3.*CDNA4"):
        compile_for_gfx1250(
            _amd_scheduled_mfma_gfx942_kernel,
            signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "output_ptr": "*fp32"},
            constexprs={"PERSISTENT": False, "TRANSPOSED": True, "INSTR_K": 16},
        )


def _load_tlx_gfx9_gemm_bench_module(module_name="_tlx_amd_test_gfx9_bench"):
    repo_root = Path(__file__).resolve().parents[4]
    bench_path = (repo_root / "third_party" / "tlx" / "tutorials" / "gfx9_gemm" / "a16w16" / "bench.py")
    spec = importlib.util.spec_from_file_location(module_name, bench_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_tlx_gfx9_inter_wave_bench_module(module_name="_tlx_amd_test_gfx9_inter_wave_bench"):
    repo_root = Path(__file__).resolve().parents[4]
    bench_path = (repo_root / "third_party" / "tlx" / "tutorials" / "gfx9_gemm" / "inter_wave" / "a16w16" / "bench.py")
    previous_kernel_module = sys.modules.get("matmul_kernel")
    try:
        sys.modules["matmul_kernel"] = SimpleNamespace(
            matmul=lambda _a, _b: None,
            streamk_matmul=lambda _a, _b: None,
            MIN_K=128,
            KERNEL_NAME="a16w16_8wave",
        )
        spec = importlib.util.spec_from_file_location(module_name, bench_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if previous_kernel_module is None:
            sys.modules.pop("matmul_kernel", None)
        else:
            sys.modules["matmul_kernel"] = previous_kernel_module


@triton.jit
def _extract_slice_kernel(x_ptr, y_ptr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 256)
    values = tl.load(x_ptr + rows[:, None] * 256 + cols[None, :])
    values = tlx.require_layout(values, dot0, pin=False)
    band = tlx.extract_slice(values, [16, 32], [0, 64])
    band_cols = tl.arange(0, 32)
    out_ptrs = y_ptr + rows[:, None] * 32 + band_cols[None, :]
    out_ptrs = tlx.require_layout(out_ptrs, dot0, pin=False)
    tl.store(out_ptrs, band)


@triton.jit
def _concat_fragments(low, high):
    return tlx.amd_concat((low, high), [16, 64])


@triton.jit
def _amd_concat_kernel(x_ptr, y_ptr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 32)
    low = tl.load(x_ptr + rows[:, None] * 64 + cols[None, :])
    high = tl.load(x_ptr + rows[:, None] * 64 + cols[None, :] + 32)
    low = tlx.require_layout(low, dot0)
    high = tlx.require_layout(high, dot0)
    values = _concat_fragments(low, high)
    out_cols = tl.arange(0, 64)
    out_ptrs = y_ptr + rows[:, None] * 64 + out_cols[None, :]
    out_ptrs = tlx.require_layout(out_ptrs, dot0, pin=False)
    tl.store(out_ptrs, values)


@triton.jit
def _rematerialized_range_kernel(x_ptr, y_ptr):
    load_rows = tlx.rematerialized_range(0, 64, identity=0)
    load_cols = tlx.rematerialized_range(0, 64, identity=1)
    values = tl.load(x_ptr + load_rows[:, None] * 64 + load_cols[None, :])

    store_rows = tlx.rematerialized_range(0, 64, identity=2)
    store_cols = tlx.rematerialized_range(0, 64, identity=3)
    tl.store(y_ptr + store_rows[:, None] * 64 + store_cols[None, :], values)


@triton.jit
def _amd_late_address_compute_kernel(x_ptr, y_ptr):
    src_mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    dst_mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    src_dot0: tl.constexpr = tlx.dot_operand_layout(0, src_mma, k_width=8)
    src_dot1: tl.constexpr = tlx.dot_operand_layout(1, src_mma, k_width=8)
    rows = tl.arange(0, 64)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    a = tlx.require_layout(
        tl.load(x_ptr + rows[:, None] * 32 + reduction[None, :]),
        src_dot0,
        pin=False,
    )
    b = tlx.require_layout(
        tl.load(x_ptr + reduction[:, None] * 64 + cols[None, :]),
        src_dot1,
        pin=False,
    )
    values = tl.dot(
        a,
        b,
        tlx.zeros((64, 64), tl.float32, layout=src_mma),
    )
    values = tlx.require_layout(
        values,
        dst_mma,
        late_address_compute=True,
    )
    offsets = rows[:, None] * 64 + cols[None, :]
    output_offsets = tlx.require_layout(y_ptr + offsets, dst_mma, pin=False)
    tl.store(output_offsets, values)


@triton.jit
def _release_dot_layout_reduce_kernel(x_ptr, y_ptr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    rows = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    values = tl.load(x_ptr + rows[:, None] * 64 + cols[None, :]).to(tl.float32)
    values = tlx.require_layout(values, dot0, pin=False)
    values = tlx.release_layout(values)
    reduced = tl.sum(values, axis=1)
    tl.store(y_ptr + rows, reduced)


@triton.jit
def _unencoded_release_layout_kernel(x_ptr, y_ptr):
    offsets = tl.arange(0, 64)
    values = tl.load(x_ptr + offsets)
    values = values.to(tl.float16).to(tl.float32)
    values = tlx.release_layout(values)
    tl.store(y_ptr + offsets, values)


@triton.jit
def _amd_scheduled_mfma_kernel(a_ptr, b_ptr, output_ptr, K_WIDTH: tl.constexpr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=K_WIDTH)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=K_WIDTH)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :])
    a = tlx.require_layout(a, dot0, pin=False)
    b = tlx.require_layout(b, dot1, pin=False)
    b = tlx.amd_register_resident(b, register_class="agpr", registers_per_group=4)
    acc = tl.full((16, 64), 7.0, tl.float32)
    acc = tlx.require_layout(acc, mma, pin=False)
    result = tlx.amd_scheduled_mfma(
        a,
        b,
        acc,
        resident_operand=1,
        accumulator_role="transient",
        initialize=True,
    )
    result, _ = tlx.amd_mfma_commit(result, b)
    output_offsets = output_ptr + rows[:, None] * 64 + cols[None, :]
    output_offsets = tlx.require_layout(output_offsets, mma, pin=False)
    tl.store(output_offsets, result)


@triton.jit
def _amd_intra_wave_pipeline_kernel(
    a_ptr,
    b_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)
    future_sum = tl.zeros((128, ), tl.float16)

    # Every two adjacent regions with the same pair form one window after
    # static unrolling.
    for offset in tl.static_range(0, 256, 128):
        with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
            acc = tl.dot(a, b, acc, allow_tf32=False)
        with tlx.warp_pipeline_stage("future_load", scope="intra_wave", pair=0):
            future = tl.load(future_ptr + offset + tl.arange(0, 128))
            future_sum += future

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + tl.arange(0, 128), future_sum)


@triton.jit
def _amd_intra_wave_coarse_pipeline_kernel(
    a_ptr,
    b_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
    WITH_BARRIER: tl.constexpr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("future_loads", scope="intra_wave", pair=0):
        future0 = tl.load(future_ptr + tl.arange(0, 128))
        future0 += 1.0
        future1 = tl.load(future_ptr + 128 + tl.arange(0, 128))
        future1 += 2.0
    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        if WITH_BARRIER:
            tl.debug_barrier()
        for _ in tl.static_range(5):
            acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + tl.arange(0, 128), future0 + future1)


@triton.jit
def _amd_intra_wave_paired_volatile_load_kernel(
    a_ptr,
    b_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("future_load", scope="intra_wave", pair=0):
        future = tl.load(
            future_ptr + tl.arange(0, 128),
            volatile=True,
        )
    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + tl.arange(0, 128), future)


@triton.jit
def _amd_intra_wave_non_string_label_kernel(output_ptr):
    offsets = tl.arange(0, 128)
    with tlx.warp_pipeline_stage(1, scope="intra_wave"):
        values = offsets + 1
    tl.store(output_ptr + offsets, values)


@triton.jit
def _amd_intra_wave_existing_schedule_hint_kernel(
    a_ptr,
    b_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
    USE_IGLP: tl.constexpr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("future_load", scope="intra_wave", pair=0):
        future = tl.load(future_ptr + tl.arange(0, 128))
        if USE_IGLP:
            tlx.amd_iglp_opt(0)
        else:
            tlx.amd_sched_barrier()
    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + tl.arange(0, 128), future)


@triton.jit
def _amd_intra_wave_async_commit_kernel(
    a_ptr,
    b_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
    PAIR_ID: tl.constexpr,
    COMMIT_IN_COMPUTE: tl.constexpr,
    REPEAT_COMMIT: tl.constexpr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)
    offsets = tl.arange(0, 128)
    buffers = tlx.local_alloc((128, ), tl.float16, 2)

    if COMMIT_IN_COMPUTE:
        token0 = tlx.async_load(
            future_ptr + offsets,
            tlx.local_view(buffers, 0),
        )
    with tlx.warp_pipeline_stage("future_loads", scope="intra_wave", pair=PAIR_ID):
        if not COMMIT_IN_COMPUTE:
            token0 = tlx.async_load(
                future_ptr + offsets,
                tlx.local_view(buffers, 0),
            )
        token1 = tlx.async_load(
            future_ptr + 128 + offsets,
            tlx.local_view(buffers, 1),
        )
        if not COMMIT_IN_COMPUTE:
            tlx.async_load_commit_group([token0, token1])
            if REPEAT_COMMIT:
                tlx.async_load_commit_group([token0, token1])
    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=PAIR_ID):
        if COMMIT_IN_COMPUTE:
            tlx.async_load_commit_group([token0])
        for _ in tl.static_range(2):
            acc = tl.dot(a, b, acc, allow_tf32=False)

    if COMMIT_IN_COMPUTE:
        tlx.async_load_commit_group([token1])
    tlx.async_load_wait_group(0)
    future0 = tlx.local_load(tlx.local_view(buffers, 0))
    future1 = tlx.local_load(tlx.local_view(buffers, 1))
    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + offsets, future0 + future1)


@triton.jit
def _amd_intra_wave_single_window_kernel(
    a_ptr,
    b_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    # The compiler derives the two independent streams from this one bounded
    # source region; users do not have to split memory and MFMA manually.
    with tlx.warp_pipeline_stage("load_and_compute", scope="intra_wave"):
        future0 = tl.load(future_ptr + tl.arange(0, 128))
        future0 += 1.0
        future1 = tl.load(future_ptr + 128 + tl.arange(0, 128))
        future1 += 2.0
        for _ in tl.static_range(5):
            acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + tl.arange(0, 128), future0 + future1)


@triton.jit
def _amd_intra_wave_single_window_dependent_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("dependent_load_and_compute", scope="intra_wave"):
        a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)


@triton.jit
def _amd_intra_wave_single_window_write_kernel(
    a_ptr,
    b_ptr,
    publish_ptr,
    output_ptr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)
    published = tl.load(publish_ptr + tl.arange(0, 2048))
    local = tlx.local_alloc((2048, ), tl.float16, 1)

    with tlx.warp_pipeline_stage("write_and_compute", scope="intra_wave"):
        tlx.local_store(tlx.local_view(local, 0), published)
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)


@triton.jit
def _amd_intra_wave_mixed_pipeline_kernel(
    a_ptr,
    b_ptr,
    publish_ptr,
    future_ptr,
    output_ptr,
    side_output_ptr,
    DOT_COUNT: tl.constexpr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)
    offsets = tl.arange(0, 2048)
    published = tl.load(publish_ptr + offsets)
    local = tlx.local_alloc((2048, ), tl.float16, 1)
    local_next = tlx.local_alloc((2048, ), tl.float16, 1)

    with tlx.warp_pipeline_stage(
            "mixed_memory",
            scope="intra_wave",
            pair=0,
    ):
        tlx.local_store(tlx.local_view(local, 0), published)
        future = tl.load(future_ptr + offsets)
        tlx.local_store(tlx.local_view(local_next, 0), published)
        future_next = tl.load(future_ptr + 2048 + offsets)
    with tlx.warp_pipeline_stage(
            "compute",
            scope="intra_wave",
            pair=0,
    ):
        for _ in tl.static_range(DOT_COUNT):
            acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(side_output_ptr + offsets, future + future_next)


@triton.jit
def _amd_intra_wave_dependent_pipeline_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("load", scope="intra_wave", pair=0):
        a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)


@triton.jit
def _amd_intra_wave_unpaired_pure_kernel(a_ptr, b_ptr, output_ptr):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("compute", scope="intra_wave"):
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)


@triton.jit
def _amd_intra_wave_orphan_pair_kernel(a_ptr, b_ptr, output_ptr):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        acc = tl.dot(a, b, acc, allow_tf32=False)

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)


@triton.jit
def _amd_intra_wave_mismatched_pair_kernel(a_ptr, b_ptr, future_ptr, output_ptr):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        acc = tl.dot(a, b, acc, allow_tf32=False)
    with tlx.warp_pipeline_stage("future_load", scope="intra_wave", pair=1):
        future = tl.load(future_ptr + tl.arange(0, 128))

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(future_ptr + tl.arange(0, 128), future)


@triton.jit
def _amd_intra_wave_nonadjacent_pair_kernel(a_ptr, b_ptr, future_ptr, output_ptr):
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 16)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :])
    acc = tl.zeros((16, 16), tl.float32)

    with tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0):
        acc = tl.dot(a, b, acc, allow_tf32=False)
    tl.debug_barrier()
    with tlx.warp_pipeline_stage("future_load", scope="intra_wave", pair=0):
        future = tl.load(future_ptr + tl.arange(0, 128))

    tl.store(output_ptr + rows[:, None] * 16 + cols[None, :], acc)
    tl.store(future_ptr + tl.arange(0, 128), future)


@triton.jit
def _amd_scheduled_mfma_gfx942_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    PERSISTENT: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    INSTR_K: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=3,
        instr_shape=[16, 16, INSTR_K],
        transposed=TRANSPOSED,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=4)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=4)
    rows = tl.arange(0, 32)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(
        tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :]),
        dot0,
        pin=False,
    )
    b = tlx.require_layout(
        tl.load(b_ptr + reduction[:, None] * 128 + cols[None, :]),
        dot1,
        pin=False,
    )
    acc = tl.full((32, 128), 7.0, tl.float32)
    acc = tlx.require_layout(acc, mma, pin=False)
    if PERSISTENT:
        result = tlx.amd_scheduled_mfma(
            a,
            b,
            acc,
            accumulator_role="persistent",
            # On CDNA3 the compiler-generated AGPR read is not ordered
            # against the MFMA drain, so the accumulator stays in VGPRs.
            accumulator_register_class="vgpr",
            initialize=True,
        )
    else:
        result = tlx.amd_scheduled_mfma(
            a,
            b,
            acc,
            accumulator_role="transient",
            initialize=True,
        )
        result, _ = tlx.amd_mfma_commit(result, b)
    offsets = output_ptr + rows[:, None] * 128 + cols[None, :]
    offsets = tlx.require_layout(offsets, mma, pin=False)
    tl.store(offsets, result)


@triton.jit
def _amd_scheduled_mfma_32x32_gfx942_kernel(a_ptr, b_ptr, output_ptr, PERSISTENT: tl.constexpr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=3,
        instr_shape=[32, 32, 8],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=4)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=4)
    rows = tl.arange(0, 32)
    reduction = tl.arange(0, 16)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(
        tl.load(a_ptr + rows[:, None] * 16 + reduction[None, :]),
        dot0,
        pin=False,
    )
    b = tlx.require_layout(
        tl.load(b_ptr + reduction[:, None] * 128 + cols[None, :]),
        dot1,
        pin=False,
    )
    acc = tlx.zeros((32, 128), tl.float32, layout=mma)
    if PERSISTENT:
        result = tlx.amd_scheduled_mfma(
            a,
            b,
            acc,
            accumulator_role="persistent",
            # On CDNA3 the compiler-generated AGPR read is not ordered
            # against the MFMA drain, so the accumulator stays in VGPRs.
            accumulator_register_class="vgpr",
            initialize=True,
        )
    else:
        result = tlx.amd_scheduled_mfma(
            a,
            b,
            acc,
            accumulator_role="transient",
            initialize=True,
        )
    offsets = output_ptr + rows[:, None] * 128 + cols[None, :]
    offsets = tlx.require_layout(offsets, mma, pin=False)
    tl.store(offsets, result)


@triton.jit
def _amd_scheduled_mfma_regclass_gfx942_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    ACC_CLASS: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=3,
        instr_shape=[16, 16, 16],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=4)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=4)
    rows = tl.arange(0, 32)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :]), dot0, pin=False)
    b = tlx.require_layout(tl.load(b_ptr + reduction[:, None] * 128 + cols[None, :]), dot1, pin=False)
    acc = tlx.require_layout(tl.zeros((32, 128), tl.float32), mma, pin=False)
    result = tlx.amd_scheduled_mfma(
        a,
        b,
        acc,
        accumulator_role="persistent",
        accumulator_register_class=ACC_CLASS,
        initialize=True,
    )
    tl.store(output_ptr + rows[:, None] * 128 + cols[None, :], result)


@triton.jit
def _amd_scheduled_mfma_persistent_acc_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    USE_VGPR: tl.constexpr,
    COMMIT: tl.constexpr,
    INITIALIZE: tl.constexpr = True,
    FULL_K: tl.constexpr = False,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    a = tl.load(a_ptr + rows[:, None] * 64 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :])
    a = tlx.require_layout(a, dot0, pin=False)
    b = tlx.require_layout(b, dot1, pin=False)
    acc = tl.full((16, 64), 7.0, tl.float32)
    acc = tlx.require_layout(acc, mma, pin=False)
    if FULL_K:
        # Exercise both K fragments inside one scheduled operation.
        acc = tlx.amd_scheduled_mfma(
            a,
            b,
            acc,
            accumulator_role="persistent",
            accumulator_register_class="vgpr" if USE_VGPR else None,
            initialize=INITIALIZE,
        )
    else:
        a0 = tlx.extract_slice(a, [16, 32], [0, 0])
        b0 = tlx.extract_slice(b, [32, 64], [0, 0])
        acc = tlx.amd_scheduled_mfma(
            a0,
            b0,
            acc,
            accumulator_role="persistent",
            accumulator_register_class="vgpr" if USE_VGPR else None,
            initialize=INITIALIZE,
        )
        a1 = tlx.extract_slice(a, [16, 32], [0, 32])
        b1 = tlx.extract_slice(b, [32, 64], [32, 0])
        acc = tlx.amd_scheduled_mfma(
            a1,
            b1,
            acc,
            accumulator_role="persistent",
            accumulator_register_class="vgpr" if USE_VGPR else None,
        )
    if COMMIT:
        acc = tlx.amd_mfma_commit(acc)
    output_offsets = output_ptr + rows[:, None] * 64 + cols[None, :]
    output_offsets = tlx.require_layout(output_offsets, mma, pin=False)
    tl.store(output_offsets, acc)


@triton.jit
def _amd_scheduled_mfma_split_commit_kernel(
    a_ptr,
    k_ptr,
    p_ptr,
    do_ptr,
    v_ptr,
    output_ptr,
    REVERSE_COMMITS: tl.constexpr,
    INTERVENING_MFMA: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 32)
    reduction = tl.arange(0, 16)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(
        tl.load(a_ptr + rows[:, None] * 16 + reduction[None, :]),
        dot0,
        pin=False,
    )
    k = tlx.require_layout(
        tl.load(k_ptr + reduction[:, None] * 128 + cols[None, :]),
        dot1,
        pin=False,
    )
    p = tlx.require_layout(
        tl.load(p_ptr + rows[:, None] * 16 + reduction[None, :]),
        dot0,
        pin=False,
    )
    do = tlx.require_layout(
        tl.load(do_ptr + reduction[:, None] * 128 + cols[None, :]),
        dot1,
        pin=False,
    )
    v_live = tlx.require_layout(
        tl.load(v_ptr + reduction[:, None] * 128 + cols[None, :]),
        dot1,
        pin=False,
    )
    v_live = tlx.amd_register_resident(
        v_live,
        register_class="agpr",
        registers_per_group=4,
    )
    dk = tlx.zeros((32, 128), tl.float32, layout=mma)
    dv = tlx.zeros((32, 128), tl.float32, layout=mma)
    dk = tlx.amd_scheduled_mfma(
        a,
        k,
        dk,
        accumulator_role="persistent",
        accumulator_register_class="agpr",
        initialize=True,
    )
    dv = tlx.amd_scheduled_mfma(
        p,
        do,
        dv,
        accumulator_role="persistent",
        accumulator_register_class="vgpr",
        initialize=True,
    )
    if REVERSE_COMMITS:
        dv, v_live = tlx.amd_mfma_commit(dv, preserve=v_live)
        dk = tlx.amd_mfma_commit(dk)
    else:
        dk = tlx.amd_mfma_commit(dk)
        if INTERVENING_MFMA:
            dv = tlx.amd_scheduled_mfma(
                p,
                do,
                dv,
                accumulator_role="persistent",
                accumulator_register_class="vgpr",
            )
        dv, v_live = tlx.amd_mfma_commit(dv, preserve=v_live)
    output_offsets = tlx.require_layout(
        output_ptr + rows[:, None] * 128 + cols[None, :],
        mma,
        pin=False,
    )
    tl.store(output_offsets, dk + dv)


@triton.jit
def _amd_scheduled_mfma_short_first_split_commit_kernel(
    short_a_ptr,
    short_b_ptr,
    long_a_ptr,
    long_b_ptr,
    live_ptr,
    short_output_ptr,
    long_output_ptr,
):
    short_mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    short_dot0: tl.constexpr = tlx.dot_operand_layout(0, short_mma, k_width=8)
    short_dot1: tl.constexpr = tlx.dot_operand_layout(1, short_mma, k_width=8)
    short_rows = tl.arange(0, 16)
    short_reduction = tl.arange(0, 32)
    short_cols = tl.arange(0, 64)
    short_a = tlx.require_layout(
        tl.load(short_a_ptr + short_rows[:, None] * 32 + short_reduction[None, :]),
        short_dot0,
        pin=False,
    )
    short_b = tlx.require_layout(
        tl.load(short_b_ptr + short_reduction[:, None] * 64 + short_cols[None, :]),
        short_dot1,
        pin=False,
    )
    short_result = tlx.zeros((16, 64), tl.float32, layout=short_mma)
    short_result = tlx.amd_scheduled_mfma(
        short_a,
        short_b,
        short_result,
        accumulator_role="persistent",
        accumulator_register_class="agpr",
        initialize=True,
    )

    long_mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    long_dot0: tl.constexpr = tlx.dot_operand_layout(0, long_mma, k_width=8)
    long_dot1: tl.constexpr = tlx.dot_operand_layout(1, long_mma, k_width=8)
    long_rows = tl.arange(0, 32)
    long_reduction = tl.arange(0, 16)
    long_cols = tl.arange(0, 128)
    long_a = tlx.require_layout(
        tl.load(long_a_ptr + long_rows[:, None] * 16 + long_reduction[None, :]),
        long_dot0,
        pin=False,
    )
    long_b = tlx.require_layout(
        tl.load(long_b_ptr + long_reduction[:, None] * 128 + long_cols[None, :]),
        long_dot1,
        pin=False,
    )
    live = tlx.require_layout(
        tl.load(live_ptr + long_reduction[:, None] * 128 + long_cols[None, :]),
        long_dot1,
        pin=False,
    )
    live = tlx.amd_register_resident(
        live,
        register_class="agpr",
        registers_per_group=4,
    )
    long_result = tlx.zeros((32, 128), tl.float32, layout=long_mma)
    long_result = tlx.amd_scheduled_mfma(
        long_a,
        long_b,
        long_result,
        accumulator_role="persistent",
        accumulator_register_class="vgpr",
        initialize=True,
    )

    short_result = tlx.amd_mfma_commit(short_result)
    long_result, live = tlx.amd_mfma_commit(long_result, preserve=live)
    short_offsets = tlx.require_layout(
        short_output_ptr + short_rows[:, None] * 64 + short_cols[None, :],
        short_mma,
        pin=False,
    )
    long_offsets = tlx.require_layout(
        long_output_ptr + long_rows[:, None] * 128 + long_cols[None, :],
        long_mma,
        pin=False,
    )
    tl.store(short_offsets, short_result)
    tl.store(long_offsets, long_result)


@triton.jit
def _amd_scheduled_mfma_opaque_consumer_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    iterations,
    VERSION: tl.constexpr,
    INSTR_K: tl.constexpr,
    CONSUMER: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=VERSION,
        instr_shape=[16, 16, INSTR_K],
        transposed=False,
        warps_per_cta=[1, 1],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=INSTR_K // 4)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=INSTR_K // 4)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, INSTR_K)
    cols = tl.arange(0, 16)
    a = tlx.require_layout(tl.load(a_ptr + rows[:, None] * INSTR_K + reduction[None, :]), dot0, pin=False)
    b = tlx.require_layout(tl.load(b_ptr + reduction[:, None] * 16 + cols[None, :]), dot1, pin=False)
    acc = tlx.zeros((16, 16), tl.float32, layout=mma)
    if CONSUMER == "if":
        if iterations != 0:
            acc = tlx.amd_scheduled_mfma(a, b, acc, accumulator_role="persistent", accumulator_register_class="vgpr",
                                         initialize=True)
    elif CONSUMER == "loop":
        for _ in range(iterations):
            acc = tlx.amd_scheduled_mfma(a, b, acc, accumulator_role="persistent", accumulator_register_class="vgpr")
    else:
        acc = tlx.amd_scheduled_mfma(a, b, acc, accumulator_role="persistent", accumulator_register_class="vgpr",
                                     initialize=True)

    if CONSUMER == "layout":
        acc = tlx.require_layout(tlx.release_layout(acc), mma, pin=False)
    elif CONSUMER == "reshape":
        acc = tl.reshape(tlx.release_layout(acc), [256])

    if CONSUMER == "native":
        acc = acc + 1.0
    else:
        acc = tl.inline_asm_elementwise("v_add_f32 $0, $1, 1.0", constraints="=v,v", args=[acc], dtype=tl.float32,
                                        is_pure=False, pack=1)

    if CONSUMER == "reshape":
        tl.store(output_ptr + tl.arange(0, 256), acc)
    else:
        output_offsets = tlx.require_layout(output_ptr + rows[:, None] * 16 + cols[None, :], mma, pin=False)
        tl.store(output_offsets, acc)


@triton.jit
def _amd_scheduled_mfma_dead_result_writer_kernel(
    output_ptr,
    VERSION: tl.constexpr,
    INSTR_M: tl.constexpr,
    INSTR_K: tl.constexpr,
    K_WIDTH: tl.constexpr,
    WRITER: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=VERSION,
        instr_shape=[INSTR_M, INSTR_M, INSTR_K],
        transposed=False,
        warps_per_cta=[1, 1],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=K_WIDTH)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=K_WIDTH)
    BLOCK_N: tl.constexpr = INSTR_M * (2 if WRITER == "partial" else 1)
    a = tlx.require_layout(tl.full((INSTR_M, INSTR_K), 1.0, tl.bfloat16), dot0, pin=False)
    b = tl.full((INSTR_K, BLOCK_N), 1.0, tl.bfloat16)
    if WRITER == "partial":
        # Distinct tiles prevent LLVM from merging the two native MFMAs.
        b = (b + (tl.arange(0, BLOCK_N)[None, :] >= INSTR_M)).to(tl.bfloat16)
    b = tlx.require_layout(b, dot1, pin=False)
    zero = tlx.zeros((INSTR_M, BLOCK_N), tl.float32, layout=mma)
    result = tlx.amd_scheduled_mfma(a, b, zero, accumulator_role="persistent", accumulator_register_class="vgpr",
                                    initialize=True)
    if WRITER == "commit":
        tlx.amd_mfma_commit(result)

    # Unused result fragments let the writer reuse their physical registers.
    # It deliberately has no SSA dependency on the MFMA destination.
    if WRITER == "native":
        written = zero + 1.0
    else:
        written = tl.inline_asm_elementwise("v_mov_b32 $0, 1.0", constraints="=v,v", args=[zero], dtype=tl.float32,
                                            is_pure=WRITER == "pure", pack=1)
    offsets = output_ptr + tl.arange(0, INSTR_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    tl.store(tlx.require_layout(offsets, mma, pin=False), written)
    if WRITER == "partial":
        # Keep only the first native fragment live across the opaque writer.
        live = tlx.extract_slice(result, [INSTR_M, INSTR_M], [0, 0])
        live_offsets = (output_ptr + INSTR_M * BLOCK_N + tl.arange(0, INSTR_M)[:, None] * INSTR_M +
                        tl.arange(0, INSTR_M)[None, :])
        tl.store(tlx.require_layout(live_offsets, mma, pin=False), live)


@triton.jit
def _load_then_restructure(base, offsets):
    value = tlx.buffer_load(base, offsets)
    value = tl.reshape(value, [4, 4, 16, 2, 2])
    value = tl.trans(value, (0, 4, 2, 3, 1))
    return tl.reshape(value, [128, 8])


@triton.jit
def _pinned_load_helper_kernel(src, dst, PHYSICAL: tl.constexpr):
    row = tl.arange(0, 4)[:, None]
    col = tl.arange(0, 256)[None, :]
    offsets = tlx.require_layout(row * 256 + col, PHYSICAL)
    value = _load_then_restructure(src, offsets)
    out_row = tl.arange(0, 128)[:, None]
    out_col = tl.arange(0, 8)[None, :]
    tl.store(dst + out_row * 8 + out_col, value)


@triton.jit
def _local_load_rematerialized_coordinates_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    buf = tlx.local_alloc((BLOCK_SIZE, ), tl.float32, 1)
    buf0 = tlx.local_view(buf, 0)
    tlx.local_store(buf0, tl.load(x_ptr + offs, mask=mask, other=0.0))
    tl.debug_barrier()
    values = tlx.local_load(buf0, rematerialize_coordinates=True)
    grouped_values = tlx.local_load(buf0, rematerialize_coordinates_group=3)
    tl.store(output_ptr + offs, values + grouped_values, mask=mask)


@triton.jit
def _local_slice_runtime_offset_kernel(x_ptr, output_ptr, row):
    value_layout: tl.constexpr = tlx.layout(
        shape=((8, 32), (2, )),
        stride=((64, 2), (1, )),
    )
    smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [1, 0],
            [2, 8],
            [4, 16],
        ],
        block_bases=[],
        alignment=8,
    )
    rows = tl.arange(0, 8)
    cols = tl.arange(0, 64)
    offsets = rows[:, None] * 64 + cols[None, :]
    offsets = tlx.require_layout(offsets, value_layout, pin=False)
    values = tl.load(x_ptr + offsets)
    buffers = tlx.local_alloc((8, 64), tl.float32, 1, layout=smem_layout)
    buffer = tlx.local_view(buffers, 0)
    tlx.local_store(buffer, values)
    tl.debug_barrier()
    view = tlx.local_slice(buffer, [row, 0], [1, 64])
    selected = tl.reshape(tlx.local_load(view, relaxed=True), (64, ))
    tl.store(output_ptr + cols, selected)


@triton.jit
def _padded_local_slice_transposed_load_kernel(x_ptr, rhs_ptr, output_ptr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 16)],
        [
            [1, 0],
            [2, 0],
            [0, 1],
            [0, 2],
            [4, 0],
            [0, 8],
            [8, 0],
            [0, 32],
            [0, 16],
            [0, 4],
            [0, 64],
            [0, 128],
        ],
        [16, 256],
    ))
    rows = tl.arange(0, 16)
    cols = tl.arange(0, 256)
    values = tl.load(x_ptr + rows[:, None] * 256 + cols[None, :])
    buffers = tlx.local_alloc((16, 256), tl.bfloat16, 1, layout=smem_layout)
    buffer = tlx.local_view(buffers, 0)
    tlx.local_store(buffer, values)
    tl.debug_barrier()
    band = tlx.local_load(
        tlx.local_slice(buffer, [0, 32], [16, 32]),
        layout=dot0,
        relaxed=True,
    )
    reduction = tl.arange(0, 32)
    output_cols = tl.arange(0, 64)
    rhs = tl.load(rhs_ptr + reduction[:, None] * 64 + output_cols[None, :])
    rhs = tlx.require_layout(rhs, dot1, pin=False)
    accumulator = tlx.zeros((16, 64), tl.float32, layout=mma)
    result = tlx.amd_scheduled_mfma(
        band,
        rhs,
        accumulator,
        resident_operand=1,
        accumulator_role="transient",
        initialize=True,
    )
    output_offsets = rows[:, None] * 64 + output_cols[None, :]
    output_ptrs = output_ptr + output_offsets
    output_ptrs = tlx.require_layout(output_ptrs, mma, pin=False)
    tl.store(output_ptrs, result)


def compile_for_gfx1250(fn, signature, constexprs):
    """Compile a TLX kernel for gfx1250 and return the compiled object."""
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    return triton_compile(src, target=GFX1250)


@triton.jit
def _invalid_update_tensor_descriptor_kernel(x_ptr, MODE: tl.constexpr):
    desc = tl.make_tensor_descriptor(x_ptr, [16, 16], [16, 1], [16, 16])
    if MODE == 0:
        desc = tlx.update_tensor_descriptor(desc)
    elif MODE == 1:
        desc = tlx.update_tensor_descriptor(desc, pred=True, clamp_bounds=True)
    elif MODE == 2:
        desc = tlx.update_tensor_descriptor(
            desc,
            add_offsets=[0, 0],
            set_bounds=[16, 16],
            clamp_bounds=True,
        )
    elif MODE == 3:
        desc = tlx.update_tensor_descriptor(desc, add_offsets=[0])
    else:
        desc = tlx.update_tensor_descriptor(desc, add_offsets=[0, 0])


@triton.jit
def _local_reshape_kernel(
    input_ptr,
    output_ptr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    offsets = tl.arange(0, ROWS * COLS)
    values = tl.load(input_ptr + offsets)

    flat_buffers = tlx.local_alloc((ROWS * COLS, ), tl.float32, 1)
    flat = tlx.local_view(flat_buffers, 0)
    tlx.local_store(flat, values)

    reshaped = tlx.local_reshape(flat, [ROWS, COLS])
    result = tlx.local_load(reshaped)

    offs_m = tl.arange(0, ROWS)
    offs_n = tl.arange(0, COLS)
    output_offsets = offs_m[:, None] * COLS + offs_n[None, :]
    tl.store(output_ptr + output_offsets, result)


@triton.jit
def _dot_scaled_tiles_per_warp_kernel(
    a_ptr,
    b_ptr,
    a_scale_ptr,
    b_scale_ptr,
    c_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    TILES_PER_WARP: tl.constexpr,
):
    block_k_scale: tl.constexpr = BLOCK_K // SCALE_BLOCK
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_ks = tl.arange(0, block_k_scale)

    a = tl.load(a_ptr + offs_m[:, None] * BLOCK_K + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * BLOCK_N + offs_n[None, :])
    a_scale = tl.load(a_scale_ptr + offs_m[:, None] * block_k_scale + offs_ks[None, :])
    b_scale = tl.load(b_scale_ptr + offs_n[:, None] * block_k_scale + offs_ks[None, :])

    acc = tlx.dot_scaled(a, a_scale, "e5m2", b, b_scale, "e5m2", tiles_per_warp=TILES_PER_WARP)
    tl.store(c_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :], acc)


def _compile_dot_scaled_tiles_per_warp(tiles_per_warp):
    src = ASTSource(
        fn=_dot_scaled_tiles_per_warp_kernel,
        signature={
            "a_ptr": "*fp8e5",
            "b_ptr": "*fp8e5",
            "a_scale_ptr": "*i8",
            "b_scale_ptr": "*i8",
            "c_ptr": "*fp32",
        },
        constexprs={
            "BLOCK_M": 256,
            "BLOCK_N": 256,
            "BLOCK_K": 128,
            "SCALE_BLOCK": 32,
            "TILES_PER_WARP": tiles_per_warp,
        },
    )
    return triton_compile(src, target=GPUTarget("hip", "gfx1250", 32))


@triton.jit
def _require_amd_wmma_layout_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offs_m = tl.arange(0, BLOCK)
    offs_n = tl.arange(0, BLOCK)
    offsets = offs_m[:, None] * BLOCK + offs_n[None, :]
    values = tl.load(x_ptr + offsets)
    values = tlx.require_amd_wmma_layout(
        values,
        version=3,
        transposed=True,
        warp_bases=((0, 2), (2, 0)),
        reg_bases=((0, 1), (1, 0)),
        instr_shape=(16, 16, 128),
    )
    offsets = tlx.require_amd_wmma_layout(
        offsets,
        version=3,
        transposed=True,
        warp_bases=((0, 2), (2, 0)),
        reg_bases=((0, 1), (1, 0)),
        instr_shape=(16, 16, 128),
    )
    tl.store(y_ptr + offsets, values)


@triton.jit
def _amd_sched_barrier_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x_ptr + offsets)
    tlx.amd_sched_barrier()
    tl.store(y_ptr + offsets, values)


@triton.jit
def _amd_iglp_opt_kernel(x_ptr, y_ptr, VARIANT: tl.constexpr):
    offsets = tl.arange(0, 64)
    values = tl.load(x_ptr + offsets)
    tlx.amd_iglp_opt(VARIANT)
    tl.store(y_ptr + offsets, values)


@triton.jit
def _amd_iglp_opt_dynamic_kernel(variant):
    tlx.amd_iglp_opt(variant)


def test_amd_ttgir_schedule_env_is_cache_keyed_and_overridable(monkeypatch):
    backend = amd_compiler.HIPBackend(GFX950)
    monkeypatch.delenv("TRITON_AMD_TTGIR_SCHEDULE", raising=False)
    baseline = backend.parse_options({})

    monkeypatch.setenv("TRITON_AMD_TTGIR_SCHEDULE", "1")
    env_enabled = backend.parse_options({})
    config_disabled = backend.parse_options({"enable_sched_group_barrier_scheduler": False})

    assert not baseline.enable_sched_group_barrier_scheduler
    assert env_enabled.enable_sched_group_barrier_scheduler
    assert env_enabled.hash() != baseline.hash()
    assert not config_disabled.enable_sched_group_barrier_scheduler
    assert config_disabled.hash() == baseline.hash()


def test_amd_regalloc_codegen_options_are_cache_keyed():
    baseline = amd_compiler.HIPOptions(arch="gfx950")
    tuned = amd_compiler.HIPOptions(
        arch="gfx950",
        reverse_local_assignment=True,
        sink_insts_to_avoid_spills=True,
        regclass_priority_trumps_globalness=True,
        disable_unclustered_high_rp_reschedule=True,
    )

    assert tuned.hash() != baseline.hash()
    assert amd_compiler._get_codegen_flags(baseline) == []
    assert amd_compiler._get_codegen_flags(tuned) == [
        "greedy-reverse-local-assignment",
        "sink-insts-to-avoid-spills",
        "greedy-regclass-priority-trumps-globalness",
        "amdgpu-disable-unclustered-high-rp-reschedule",
    ]


def test_amd_combine_ds_read_b64_is_cache_keyed_and_validated():
    baseline = amd_compiler.HIPOptions(arch="gfx950")
    split = amd_compiler.HIPOptions(arch="gfx950", combine_ds_read_b64=False)
    combined = amd_compiler.HIPOptions(arch="gfx950", combine_ds_read_b64=True)

    # Unset keeps the LLVM default and passes no flag at all.
    assert baseline.combine_ds_read_b64 is None
    assert amd_compiler._get_codegen_flags(baseline) == []
    assert amd_compiler._get_codegen_flags(split) == ["amdgpu-combine-ds-read-b64=false"]
    assert amd_compiler._get_codegen_flags(combined) == ["amdgpu-combine-ds-read-b64=true"]
    assert len({baseline.hash(), split.hash(), combined.hash()}) == 3
    with pytest.raises(ValueError, match="combine_ds_read_b64 must be a bool or None"):
        amd_compiler.HIPOptions(arch="gfx950", combine_ds_read_b64=0)


def test_amd_sched_group_barrier_options_are_cache_keyed_and_validated():
    baseline = amd_compiler.HIPOptions(arch="gfx950")
    tuned = amd_compiler.HIPOptions(
        arch="gfx950",
        enable_sched_group_barrier_scheduler=True,
        sched_group_barrier_mfma_per_dwordx4=2,
        sched_group_barrier_required_region_count=4,
    )

    assert tuned.hash() != baseline.hash()
    assert tuned.enable_sched_group_barrier_scheduler
    assert tuned.sched_group_barrier_mfma_per_dwordx4 == 2
    assert tuned.sched_group_barrier_required_region_count == 4
    with pytest.raises(ValueError, match="sched_group_barrier_mfma_per_dwordx4 must be positive"):
        amd_compiler.HIPOptions(arch="gfx950", sched_group_barrier_mfma_per_dwordx4=0)
    with pytest.raises(ValueError, match="sched_group_barrier_required_region_count must be non-negative"):
        amd_compiler.HIPOptions(arch="gfx950", sched_group_barrier_required_region_count=-1)


@pytest.mark.parametrize(
    ("sq", "skv", "supported"),
    [
        pytest.param(8_388_544, 16_777_152, True, id="largest-aligned-safe"),
        pytest.param(8_388_608, 16_777_152, False, id="fp32-dq-span-overflow"),
        pytest.param(8_388_544, 16_777_216, False, id="bf16-kv-span-overflow"),
    ],
)
def test_d64_buffer_span_boundaries_guard_dispatch(sq, skv, supported):
    from triton.tlx.ops.kernels.flash_attn import gfx950_bwd as amd_fa_bwd

    assert amd_fa_bwd._AMD_BUFFER_MAX_ADDRESSABLE_BYTES == (1 << 31) - 1
    assert amd_fa_bwd._D64_MAX_QUERY_SEQUENCE == 8_388_544
    assert amd_fa_bwd._D64_MAX_KV_SEQUENCE == 16_777_152
    assert amd_fa_bwd._D64_MAX_QUERY_SEQUENCE * 64 * torch.float32.itemsize <= (1 << 31) - 1
    assert (amd_fa_bwd._D64_MAX_QUERY_SEQUENCE + 64) * 64 * torch.float32.itemsize > (1 << 31) - 1
    assert amd_fa_bwd._D64_MAX_KV_SEQUENCE * 64 * torch.bfloat16.itemsize <= (1 << 31) - 1
    assert (amd_fa_bwd._D64_MAX_KV_SEQUENCE + 64) * 64 * torch.bfloat16.itemsize > (1 << 31) - 1

    q_shape = (1, 8, sq, 64)
    k_shape = (1, 1, skv, 64)
    assert amd_fa_bwd._is_supported_d64_shape(q_shape, k_shape) is supported
    if supported:
        dispatch = amd_fa_bwd._select_d64_dispatch(q_shape, k_shape, False)
        assert dispatch.family == "noncausal_direct_n256"
    else:
        with pytest.raises(ValueError, match="unsupported D64 dispatch shapes"):
            amd_fa_bwd._select_d64_dispatch(q_shape, k_shape, False)


@pytest.mark.parametrize(
    ("q_shape", "k_shape", "causal", "dispatch_kwargs", "message"),
    [
        pytest.param(
            (1, 1, 256, 128),
            (1, 1, 256, 128),
            False,
            {
                "family": "noncausal_direct_n256",
                "owner_rows": 32,
                "key_rows": 256,
                "kv_splits": 1,
            },
            "unsupported D64 dispatch shapes",
            id="shape",
        ),
        pytest.param(
            (1, 1, 4096, 64),
            (1, 1, 4096, 64),
            True,
            {
                "family": "noncausal_direct_n256",
                "owner_rows": 32,
                "key_rows": 256,
                "kv_splits": 1,
            },
            "requires noncausal attention",
            id="causal-family",
        ),
        pytest.param(
            (1, 8, 4096, 64),
            (1, 1, 4096, 64),
            True,
            {
                "family": "causal_scheduled_gqa8",
                "owner_rows": 256,
                "key_rows": 128,
                "kv_splits": 1,
                "selected_causal": True,
                "stat_mode": 1,
                "dq_logical_n": 32,
            },
            "kv_splits",
            id="gqa-splits",
        ),
        pytest.param(
            (1, 1, 4096, 64),
            (1, 1, 4096, 64),
            True,
            {
                "family": "causal_scheduled_mha",
                "owner_rows": 192,
                "key_rows": 64,
                "kv_splits": 1,
                "selected_causal": True,
                "stat_mode": 1,
                "dq_logical_n": 32,
            },
            "stat_mode",
            id="mha-stat-mode",
        ),
        pytest.param(
            (1, 1, 4096, 64),
            (1, 1, 4096, 64),
            False,
            {
                "family": "unknown",
                "owner_rows": 32,
                "key_rows": 256,
                "kv_splits": 1,
            },
            "unknown D64 dispatch family",
            id="unknown-family",
        ),
    ],
)
def test_d64_dispatch_validation_rejects_invalid_contracts(q_shape, k_shape, causal, dispatch_kwargs, message):
    from triton.tlx.ops.kernels.flash_attn import gfx950_bwd as amd_fa_bwd

    assert hasattr(amd_fa_bwd,
                   "_validate_d64_dispatch"), ("D64 dispatch validation must not depend on removable Python asserts")
    dispatch = amd_fa_bwd._D64Dispatch(**dispatch_kwargs)

    with pytest.raises(ValueError, match=message):
        amd_fa_bwd._validate_d64_dispatch(q_shape, k_shape, causal, dispatch)


def test_d64_dispatch_validation_rejects_incomplete_dq_launch_plan():
    from triton.tlx.ops.kernels.flash_attn import gfx950_bwd as amd_fa_bwd

    q_shape = (4, 48, 4096, 64)
    k_shape = (4, 6, 4096, 64)
    dispatch = amd_fa_bwd._select_d64_dispatch(
        q_shape,
        k_shape,
        True,
        arch="gfx950:sramecc+:xnack-",
        cu_count=256,
        sm_scale=0.125,
        bases_aligned_16=True,
    )
    malformed = dataclasses.replace(
        dispatch,
        dq_launches=(amd_fa_bwd._D64DQLaunch(1, False, 0, 0, 3, 0), ),
    )

    with pytest.raises(ValueError, match="dq_launches must match"):
        amd_fa_bwd._validate_d64_dispatch(q_shape, k_shape, True, malformed)


@pytest.mark.parametrize(
    ("q_shape", "k_shape", "changes", "message"),
    [
        pytest.param(
            # 288 paired programs keep this MHA shape off the fused causal route.
            (1, 36, 4096, 64),
            (1, 36, 4096, 64),
            {"dq_use_xcd": True},
            "dq_use_xcd",
            id="dq-xcd",
        ),
        pytest.param(
            (4, 40, 4096, 64),
            (4, 5, 4096, 64),
            {"gqa_grid_mode": "xcd"},
            "GQA XCD grid requires",
            id="gqa-xcd-grid",
        ),
        pytest.param(
            (4, 48, 1024, 64),
            (4, 6, 2048, 64),
            {"dkdv_lifetime": "independent_d32"},
            "dkdv_lifetime",
            id="gqa-lifetime",
        ),
        pytest.param(
            (4, 48, 4096, 64),
            (4, 6, 4096, 64),
            {"cyclic_query_split": True},
            "cyclic_query_split",
            id="gqa-cyclic",
        ),
    ],
)
def test_d64_dispatch_validation_rejects_incompatible_selected_modes(q_shape, k_shape, changes, message):
    from triton.tlx.ops.kernels.flash_attn import gfx950_bwd as amd_fa_bwd

    dispatch = amd_fa_bwd._select_d64_dispatch(
        q_shape,
        k_shape,
        True,
        arch="gfx950:sramecc+:xnack-",
        cu_count=256,
        sm_scale=0.125,
        bases_aligned_16=True,
    )
    assert dispatch.selected_causal
    malformed = dataclasses.replace(dispatch, **changes)

    with pytest.raises(ValueError, match=message):
        amd_fa_bwd._validate_d64_dispatch(q_shape, k_shape, True, malformed)


@pytest.mark.parametrize(
    ("q_shape", "k_shape", "causal", "family"),
    [
        pytest.param(
            (2, 32, 16384, 64),
            (2, 32, 16384, 64),
            False,
            "noncausal_fused_n256",
            id="mha-square-16k-noncausal",
        ),
        pytest.param(
            (2, 32, 16384, 64),
            (2, 32, 16384, 64),
            True,
            "causal_fused_n256",
            id="mha-square-16k-causal",
        ),
        pytest.param(
            (2, 32, 16384, 64),
            (2, 4, 16384, 64),
            False,
            "noncausal_fused_n256",
            id="gqa8-square-16k-noncausal",
        ),
        pytest.param(
            (2, 32, 16384, 64),
            (2, 4, 16384, 64),
            True,
            "causal_scheduled_gqa8",
            id="gqa8-square-16k-causal",
        ),
        pytest.param(
            (4, 48, 4096, 64),
            (4, 6, 4096, 64),
            True,
            "causal_scheduled_gqa8",
            id="gqa8-square-4k-causal",
        ),
        pytest.param(
            (4, 48, 4096, 64),
            (4, 6, 16384, 64),
            True,
            "causal_scheduled_gqa8",
            id="gqa8-rect-4k-16k-causal",
        ),
        pytest.param(
            (4, 48, 4096, 64),
            (4, 6, 8192, 64),
            True,
            "causal_scheduled_gqa8",
            id="gqa8-rect-4k-8k-causal",
        ),
        pytest.param(
            (4, 48, 4096, 64),
            (4, 6, 12288, 64),
            True,
            "causal_scheduled_gqa8",
            id="gqa8-rect-4k-12k-causal",
        ),
    ],
)
def test_d64_dispatch_contract_is_ci_discovered(q_shape, k_shape, causal, family):
    from triton.tlx.ops.kernels.flash_attn import gfx950_bwd as amd_fa_bwd

    dispatch = amd_fa_bwd._select_d64_dispatch(
        q_shape,
        k_shape,
        causal,
        arch="gfx950:sramecc+:xnack-",
        cu_count=256,
        sm_scale=0.125,
        bases_aligned_16=True,
    )

    assert dispatch.family == family
    assert dispatch.selected_causal is (family in amd_fa_bwd._D64_SELECTED_CAUSAL_FAMILIES)
    amd_fa_bwd._validate_d64_dispatch(q_shape, k_shape, causal, dispatch)


def test_amd_fa_cluster_rejects_unsupported_inputs():
    q = torch.empty((1, 1, 8, 64), dtype=torch.float16)
    with pytest.raises(ValueError, match="same shape"):
        _validate_amd_fa_cluster_inputs(q, torch.empty((1, 1, 7, 64), dtype=q.dtype), q)
    with pytest.raises(ValueError, match="only FP16/BF16"):
        _validate_amd_fa_cluster_inputs(q.float(), q.float(), q.float())
    with pytest.raises(ValueError, match="BLOCK_M"):
        _validate_amd_fa_cluster_tiles(64, 64)
    with pytest.raises(ValueError, match="BLOCK_N"):
        _validate_amd_fa_cluster_tiles(256, 128)


@pytest.mark.parametrize(
    ("dtype", "n_ctx", "head_dim", "causal", "config", "expected"),
    [
        pytest.param(torch.float16, 2048, 128, False, {}, -1, id="short-row"),
        pytest.param(torch.float16, 4096, 128, False, {}, 263, id="n4096"),
        pytest.param(torch.float16, 8192, 128, False, {}, 263, id="n8192"),
        pytest.param(torch.bfloat16, 4096, 128, False, {}, -1, id="bf16-n4096"),
        pytest.param(torch.bfloat16, 16384, 128, False, {}, 263, id="bf16-n16384"),
        pytest.param(torch.float16, 4096, 128, True, {}, -1, id="causal"),
        pytest.param(torch.float16, 4096, 64, False, {}, -1, id="d64"),
        pytest.param(torch.float16, 4096, 128, False, {"use_autotune": False}, -1, id="explicit-config"),
        pytest.param(torch.float16, 4096, 128, False, {"block_m": 128}, -1, id="bm128"),
        pytest.param(torch.float16, 4096, 128, False, {"block_n": 32}, -1, id="bn32"),
        pytest.param(torch.float16, 4096, 128, False, {"waves_per_eu": 0}, -1, id="wpe0"),
    ],
)
def test_amd_fa_cluster_selects_static_k_row_stride(dtype, n_ctx, head_dim, causal, config, expected):
    """The regular kernel specializes only the measured long noncausal K rows."""
    q_strides = (64 * n_ctx * 257, n_ctx * 257, 257, 1)
    k_strides = (64 * n_ctx * 263, n_ctx * 263, 263, 1)
    q = SimpleNamespace(shape=(1, 64, n_ctx, head_dim), dtype=dtype, stride=lambda dim: q_strides[dim])
    k = SimpleNamespace(shape=(1, 64, n_ctx, head_dim), dtype=dtype, stride=lambda dim: k_strides[dim])
    launch = {
        "use_autotune": True,
        "block_m": 256,
        "block_n": 64,
        "num_warps": 8,
        "waves_per_eu": 2,
        **config,
    }

    assert _amd_fa_cluster_module._cluster_static_k_row_stride(q, k, causal, **launch) == expected


@pytest.mark.parametrize(
    ("dtype", "n_ctx", "expected"),
    [
        pytest.param(torch.float16, 4096, 263, id="selected-fp16"),
        pytest.param(torch.bfloat16, 4096, -1, id="dynamic-bf16-n4096"),
        pytest.param(torch.bfloat16, 16384, 263, id="selected-bf16-n16384"),
    ],
)
def test_amd_fa_cluster_launch_forwards_static_k_row_stride(monkeypatch, dtype, n_ctx, expected):
    """The public wrapper forwards the selected stride to the compiled kernel."""
    strides = (64 * n_ctx * 263, n_ctx * 263, 263, 1)

    def stride(dim=None):
        return strides if dim is None else strides[dim]

    tensor = SimpleNamespace(shape=(1, 64, n_ctx, 128), dtype=dtype, stride=stride)
    captured = {}

    class CaptureKernel:

        def __getitem__(self, grid):
            captured["grid"] = grid

            def launch(*args, **kwargs):
                captured["kwargs"] = kwargs

            return launch

    kernel = CaptureKernel()
    monkeypatch.setattr(_amd_fa_cluster_module, "_validate_cluster_inputs", lambda q, k, v: None)
    monkeypatch.setattr(_amd_fa_cluster_module.torch, "empty_like", lambda q: q)
    monkeypatch.setattr(_amd_fa_cluster_module, "_attn_fwd_cluster_pipeline_autotuned", kernel)

    out = _amd_fa_cluster_module.flash_attn_cluster_pipeline(tensor, tensor, tensor, 1.3, False)

    assert out is tensor
    assert captured["grid"] == (n_ctx // 256, 64, 1)
    assert captured["kwargs"]["STATIC_STRIDE_KN"] == expected
    assert captured["kwargs"]["enable_sched_group_barrier_scheduler"] is False


def test_amd_fa_result_war_barriers_depend_on_all_mfma_groups_gfx950():
    """Each lightweight slot handoff remains data-dependent on its last consumers."""
    qk_barrier = _amd_fa_cluster_module._attn_qk_war_barrier_relaxed
    pv_barrier = _amd_fa_cluster_module._attn_pv_war_barrier_relaxed

    @triton.jit
    def result_war_barriers(qk_ptr, acc_ptr):
        rows = tl.arange(0, 128)
        qk_cols = tl.arange(0, 64)
        acc_cols = tl.arange(0, 128)
        qk_offsets = rows[:, None] * 64 + qk_cols[None, :]
        acc_offsets = rows[:, None] * 128 + acc_cols[None, :]
        qk = tl.load(qk_ptr + qk_offsets)
        acc = tl.load(acc_ptr + acc_offsets)
        qk_barrier(qk)
        pv_barrier(acc)
        tl.store(qk_ptr + qk_offsets, qk)
        tl.store(acc_ptr + acc_offsets, acc)

    compiled = compile_for_gfx950(
        result_war_barriers,
        signature={"qk_ptr": "*fp32", "acc_ptr": "*fp32"},
        constexprs={},
    )
    barriers = re.findall(r'tt\.elementwise_inline_asm "[^"\n]*s_barrier"[^\n]+', compiled.asm["ttir"])
    assert len(barriers) == 2
    qk_constraints = 'constraints = "=s,=s,=s,=s,v,v,v,v,v,v,v,v"'
    pv_constraints = 'constraints = "=s,=s,=s,=s,' + ','.join(["v"] * 16) + '"'
    assert sum(qk_constraints in barrier for barrier in barriers) == 1
    assert sum(pv_constraints in barrier for barrier in barriers) == 1
    assert all("s_waitcnt lgkmcnt(0)" not in barrier for barrier in barriers)
    assert all("packed_element = 4 : i32" in barrier for barrier in barriers)


def test_warp_predicate_lowers_to_amd_exec_mask_gfx950():
    compiled = compile_for_gfx950(
        _warp_predicate_kernel,
        signature={
            "x_ptr": "*fp32",
            "lhs_ptr": "*fp32",
            "rhs_ptr": "*fp32",
            "side_ptr": "*fp32",
        },
        constexprs={"size": 256},
    )
    assert "ttg.warp_predicate" in compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "s_and_saveexec_b64" in amdgcn
    assert "s_cbranch_execz" in amdgcn


def test_nested_warp_predicate_lowers_to_amd_exec_mask_gfx950():
    compiled = compile_for_gfx950(
        _nested_warp_predicate_kernel,
        signature={"x_ptr": "*fp32", "output_ptr": "*fp32"},
        constexprs={},
    )
    assert compiled.asm["ttgir"].count("ttg.warp_predicate") == 2
    assert "amdgcn" in compiled.asm


def test_warp_predicate_rejects_cross_wave_reduce_gfx950():
    with pytest.raises(RuntimeError, match="region reduction axis must be warp-local"):
        compile_for_gfx950(
            _warp_predicate_cross_wave_reduce_kernel,
            signature={"x_ptr": "*fp32", "output_ptr": "*fp32"},
            constexprs={"size": 256},
        )


def test_warp_predicate_accepts_scalar_warp_local_reduce_gfx950():
    compiled = compile_for_gfx950(
        _warp_predicate_warp_local_reduce_kernel,
        signature={"x_ptr": "*fp32", "output_ptr": "*fp32"},
        constexprs={},
    )
    assert "ttg.warp_predicate" in compiled.asm["ttgir"]
    assert "s_barrier" not in compiled.asm["amdgcn"]


def test_warp_predicate_rejects_lane_divergent_reduce_gfx950():
    with pytest.raises(RuntimeError, match="cross-lane operation tt.reduce requires a wave-uniform predicate"):
        compile_for_gfx950(
            _warp_predicate_lane_divergent_reduce_kernel,
            signature={"x_ptr": "*fp32", "output_ptr": "*fp32"},
            constexprs={},
        )


def test_async_local_slice_dot_compiles_gfx950():
    compiled = compile_for_gfx950(
        _async_local_slice_dot_kernel,
        signature={"q_ptr": "*fp16", "k_ptr": "*fp16", "output_ptr": "*fp32"},
        constexprs={},
    )
    assert "ttg.memdesc_subslice" in compiled.asm["ttgir"]
    assert "v_mfma" in compiled.asm["amdgcn"]


def test_amd_warp_votes_lower_without_public_ballot_gfx950():
    compiled = compile_for_gfx950(
        _warp_vote_kernel,
        signature={
            "x_ptr": "*i32",
            "all_ptr": "*i32",
            "any_ptr": "*i32",
            "BLOCK": "constexpr",
        },
        constexprs={"BLOCK": 64},
    )
    assert 'ttg.warp_vote' in compiled.asm["ttgir"]
    assert '"all"' in compiled.asm["ttgir"]
    assert '"any"' in compiled.asm["ttgir"]
    assert "warp_ballot" not in compiled.asm["ttgir"]
    assert "llvm.amdgcn.ballot" in compiled.asm["llir"]


def test_amd_warp_vote_rejects_scalar_predicate():
    with pytest.raises(CompilationError, match="warp_all expects a distributed tensor predicate"):
        compile_for_gfx950(
            _warp_vote_scalar_predicate_kernel,
            signature={"output": "*i32"},
            constexprs={},
        )


def test_amd_warp_vote_rejects_multiple_elements_per_lane_gfx950():
    with pytest.raises(RuntimeError, match="predicate must distribute exactly one element per lane"):
        compile_for_gfx950(
            _warp_vote_kernel,
            signature={
                "x_ptr": "*i32",
                "all_ptr": "*i32",
                "any_ptr": "*i32",
                "BLOCK": "constexpr",
            },
            constexprs={"BLOCK": 512},
        )


def test_shared_helper_accepts_distinct_concrete_layouts_gfx950():
    compiled = compile_for_gfx950(
        _shared_concrete_helper_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={},
    )
    assert "amdgcn" in compiled.asm


def test_mixed_helper_result_abi_compiles_gfx950():
    compiled = compile_for_gfx950(
        _mixed_helper_results_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "condition": "i1"},
        constexprs={},
    )
    assert "amdgcn" in compiled.asm


def test_concrete_layout_while_compiles_gfx950():
    """Fixup synchronizes both carried-value domains of a dynamic while."""
    compiled = compile_for_gfx950(
        _concrete_layout_while_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "count": "i32"},
        constexprs={},
    )
    assert "amdgcn" in compiled.asm


def test_slice_layout_rejects_out_of_range_dimension_gfx950():
    mma = tlx.amd_mfma_layout(4, [16, 16, 32], True, [1, 4])
    rank_one = tlx.slice_layout(mma, dim=1)
    cases = [
        (tlx.slice_layout(mma, dim=2), r"slice dim=2 must be less than the parent rank=2"),
        (tlx.slice_layout(rank_one, dim=0), r"parent layout must have at least rank >= 2"),
    ]
    for invalid, error in cases:
        with pytest.raises(CompilationError, match=error):
            compile_for_gfx950(
                _slice_layout_validation_kernel,
                signature={"output": "*fp32"},
                constexprs={"layout": invalid},
            )


def test_concrete_helper_control_flow_release_compiles_gfx950():
    compiled = compile_for_gfx950(
        _concrete_helper_release_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "output_ptr": "*fp32",
            "condition": "i1",
        },
        constexprs={},
    )
    assert "tlx.release_layout" in compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    assert "ttg.warp_predicate" in ttgir
    assert ": (tensor<16x64xi1, #mma>, tensor<16x64xf32, #mma>)" in ttgir
    assert "v_mfma" in compiled.asm["amdgcn"]


def test_placeholder_mixed_and_constant_helper_results_compile_gfx950():
    compiled = compile_for_gfx950(
        _placeholder_mixed_results_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={},
    )
    assert "amdgcn" in compiled.asm
    assert "#tlx.user_layout" not in compiled.asm["ttgir"]
    assert "#tlx.no_verify_layout" not in compiled.asm["ttgir"]


def test_buffer_load_contiguity_vectorizes_gfx950():
    compiled = compile_for_gfx950(
        _buffer_load_contiguity_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={},
    )

    ttgir = compiled.asm["ttgir"]
    assert "amdg.buffer_load" in ttgir
    assert "contiguity = 4" in ttgir
    assert "tlx.explicit_layout_contiguity" in ttgir
    assert "buffer_load_dwordx2" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("shift", [False, True])
def test_buffer_load_contiguity_helper_offsets_gfx950(shift):
    # Helper signatures are encoding-free in the frontend, so pinned offsets
    # (and arithmetic on them) only regain their layout in TLX fixup.
    compiled = compile_for_gfx950(
        _buffer_load_contiguity_helper_kernel,
        signature={"x_ptr": "*i8", "y_ptr": "*i8", "k": "i32"},
        constexprs={"SHIFT": shift, "UNPINNED_TOO": False},
    )
    assert "tlx.explicit_layout_contiguity" in compiled.asm["ttgir"]
    assert "buffer_load_dword" in compiled.asm["amdgcn"]


def test_buffer_load_contiguity_shared_helper_unpinned_gfx950():
    with pytest.raises(RuntimeError, match="contiguity 4 exceeds the layout's contiguity 2"):
        compile_for_gfx950(
            _buffer_load_contiguity_helper_kernel,
            signature={"x_ptr": "*i8", "y_ptr": "*i8", "k": "i32"},
            constexprs={"SHIFT": False, "UNPINNED_TOO": True},
        )


@triton.jit
def _plain_unaligned_vector_load_kernel(
    x_ptr,
    y_ptr,
    OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    values = tl.load(x_ptr + OFFSET + offsets)
    tl.store(y_ptr + offsets, values)


@pytest.mark.parametrize(
    "pointer_type,block_size,expected_load",
    [
        ("*fp16", 1024, "buffer_load_dwordx2"),
        ("*fp16", 2048, "buffer_load_dwordx4"),
        ("*i8", 4096, "buffer_load_dwordx4"),
    ],
)
def test_plain_unaligned_vector_load_is_automatic_gfx950(pointer_type, block_size, expected_load):
    """A plain gfx950 load vectorizes without a per-kernel opt-in."""
    compiled = compile_for_gfx950(
        _plain_unaligned_vector_load_kernel,
        signature={"x_ptr": pointer_type, "y_ptr": pointer_type},
        constexprs={"OFFSET": 1, "BLOCK_SIZE": block_size},
    )

    assert expected_load in compiled.asm["amdgcn"]
    # ConvertToBufferOps creates this buffer load long after TLX fixup; plain
    # Triton code never acquires explicit-layout provenance.
    assert "tlx.explicit_layout_contiguity" not in compiled.asm["ttgir"]


def test_buffer_atomic_contiguity_preserves_layout_gfx950():
    compiled = compile_for_gfx950(
        _buffer_atomic_contiguity_layout_anchor_kernel,
        signature={"x_ptr": "*bf16", "atomic_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={},
    )

    ttgir = compiled.asm["ttgir"]
    assert "amdg.buffer_atomic_rmw" in ttgir
    assert "contiguity = 2" in ttgir
    assert "tlx.preserve_layout" in ttgir
    atomic = re.search(
        r"(?P<result>%[\w.]+) = amdg\.buffer_atomic_rmw.*"
        r"tlx\.preserve_layout.*: !tt\.ptr<bf16> -> tensor<1024xbf16, (?P<layout>#[\w.]+)>",
        ttgir,
    )
    assert atomic is not None
    conversion = re.search(
        rf"ttg\.convert_layout {re.escape(atomic.group('result'))} : "
        rf"tensor<1024xbf16, {re.escape(atomic.group('layout'))}> -> "
        r"tensor<1024xbf16, (?P<layout>#[\w.]+)>",
        ttgir,
    )
    assert conversion is not None
    assert conversion.group("layout") != atomic.group("layout")
    assert "buffer_atomic_pk_add_bf16" in compiled.asm["amdgcn"]


def test_masked_buffer_atomic_contiguity_vectorizes_gfx950():
    compiled = compile_for_gfx950(
        _masked_buffer_atomic_contiguity_kernel,
        signature={
            "x_ptr": "*bf16",
            "atomic_ptr": "*bf16",
            "MASK_BOUNDARY": "constexpr",
        },
        constexprs={"MASK_BOUNDARY": 512},
    )
    assert "buffer_atomic_pk_add_bf16" in compiled.asm["amdgcn"]


def test_masked_buffer_atomic_rejects_scalar_bf16_gfx950(capfd):
    with pytest.raises(RuntimeError):
        compile_for_gfx950(
            _masked_buffer_atomic_contiguity_kernel,
            signature={
                "x_ptr": "*bf16",
                "atomic_ptr": "*bf16",
                "MASK_BOUNDARY": "constexpr",
            },
            constexprs={"MASK_BOUNDARY": 511},
        )
    assert ("16-bit buffer atomics require two contiguous elements" in capfd.readouterr().err)


def test_buffer_atomic_rejects_unsupported_i16_gfx950():
    with pytest.raises(CompilationError, match="buffer_atomic_add supports only"):
        compile_for_gfx950(
            _unsupported_i16_buffer_atomic_kernel,
            signature={"atomic_ptr": "*i16"},
            constexprs={},
        )


def test_pinned_buffer_load_layout_survives_optimization_gfx950():
    from triton.tlx.ops.kernels.flash_attn.gfx950_bwd import (
        _attn_bwd_dq_native_convert_kernel, )

    compiled = compile_for_gfx950(
        _attn_bwd_dq_native_convert_kernel,
        signature={"DQ_ACC": "*bf16", "DQ": "*bf16"},
        constexprs={"N": 128, "D": 128, "BLOCK_M": 128},
    )

    ttgir = compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "contiguity = 4" in ttgir
    assert "ttg.convert_layout" in ttgir
    assert amdgcn.count("buffer_load_dwordx2") == 16
    assert amdgcn.count("v_permlane16_swap_b32") == 16


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_gqa_oversized_batches_rebase_buffer_offsets_gfx950(causal):
    from triton.tlx.ops.kernels.flash_attn.gfx950_bwd import (
        _attn_bwd_dkdv_dq_d128_gqa_kernel, )

    # At N=16384 and D=128, 512 BF16 heads exactly fill the signed 32-bit
    # byte-offset range; 520 exercises the per-tile 64-bit pointer rebasing
    # path without allocating multi-gigabyte test tensors.
    block_m = 16
    block_n = 256
    compiled = compile_for_gfx950(
        _attn_bwd_dkdv_dq_d128_gqa_kernel,
        signature={
            "Q": "*bf16",
            "K": "*bf16",
            "V": "*bf16",
            "DO": "*bf16",
            "LSE": "*fp32",
            "Delta": "*fp32",
            "DQ_ACC": "*bf16",
            "DK": "*bf16",
            "DV": "*bf16",
        },
        constexprs={
            "SM_SCALE": 0.125,
            "IS_CAUSAL": causal,
            "HQ": 520,
            "HK": 520,
            "N": 16384,
            "D": 128,
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "KV_SPLITS": 1,
            "PHASE_IGLP": -1,
            "PEEL_CAUSAL": False,
        },
    )

    ttir = compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    dummy_clamps = re.findall(r"arith\.maxsi %dq_step, (?P<floor>%[\w_]+)", ttir)
    assert len(dummy_clamps) == 1
    if causal:
        assert dummy_clamps[0] != "%c0_i32"
        first_active_stride = block_n // block_m
        assert re.search(
            rf"^\s*{re.escape(dummy_clamps[0])} = arith\.muli "
            rf"%pid_n(?:_\d+)?, %c{first_active_stride}_i32",
            ttir,
            re.MULTILINE,
        )
    else:
        assert dummy_clamps[0] == "%c0_i32"
    group_marker = "tlx.rematerialize_coordinates_group = 21 : i32"
    expected_group_count = 9 if causal else 0
    assert ttgir.count(group_marker) == expected_group_count
    grouped_local_loads = re.findall(
        rf"^\s*%.* = ttg\.local_load .*{re.escape(group_marker)}",
        ttgir,
        re.MULTILINE,
    )
    assert len(grouped_local_loads) == expected_group_count
    assert "amdgcn" in compiled.asm


def test_gqa_oversized_head_rebases_native_conversion_gfx950():
    from triton.tlx.ops.kernels.flash_attn.gfx950_bwd import (
        _attn_bwd_dq_native_convert_kernel, )

    compiled = compile_for_gfx950(
        _attn_bwd_dq_native_convert_kernel,
        signature={"DQ_ACC": "*bf16", "DQ": "*bf16"},
        constexprs={
            "N": (1 << 23) + 256,
            "D": 128,
            "BLOCK_M": 128,
        },
    )

    assert "amdgcn" in compiled.asm


def test_extract_slice_compiles_gfx950():
    compiled = compile_for_gfx950(
        _extract_slice_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={},
    )
    assert "amdg.extract_slice" in compiled.asm["ttir"]
    assert "amdgcn" in compiled.asm


def test_amd_concat_compiles_across_helper_gfx950():
    compiled = compile_for_gfx950(
        _amd_concat_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={},
    )
    concat_ir = next(line for line in compiled.asm["ttir"].splitlines() if "amdg.concat" in line)
    assert ", #" in concat_ir.split("->", 1)[1]
    assert "amdgcn" in compiled.asm


def test_rematerialized_range_compiles_gfx950():
    compiled = compile_for_gfx950(
        _rematerialized_range_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={},
    )
    assert compiled.asm["ttir"].count("amdg.rematerialized_range") == 4
    assert compiled.asm["ttgir"].count("amdg.rematerialized_range") == 4
    # Each range layout depends on one distributed coordinate; do not anchor
    # the zero-basis lane/warp dimension.
    assert compiled.asm["llir"].count('asm sideeffect "", "=v,0"') == 4
    assert "amdg.rematerialized_range" not in compiled.asm["llir"]
    assert "amdgcn" in compiled.asm


def test_amd_late_address_compute_compiles_gfx950():
    compiled = compile_for_gfx950(
        _amd_late_address_compute_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={},
    )
    assert "tlx.rematerialize_coordinates" in compiled.asm["ttir"]
    assert "tlx.rematerialize_coordinates" in compiled.asm["ttgir"]
    assert compiled.asm["llir"].count('asm sideeffect "", "=v,0"') >= 2
    assert "amdgcn" in compiled.asm


@triton.jit
def _amd_register_class_anchor_kernel(x_ptr, y_ptr, REGISTER_CLASS: tl.constexpr):
    offsets = tl.arange(0, 2048)
    values = tl.load(x_ptr + offsets)
    values = tlx.amd_register_class_anchor(values, register_class=REGISTER_CLASS)
    tl.store(y_ptr + offsets, values)


@pytest.mark.parametrize(
    ("register_class", "element_type"),
    [
        pytest.param("vgpr", "fp32", id="vgpr-fp32"),
        pytest.param("vgpr", "fp16", id="vgpr-fp16"),
        pytest.param("agpr", "fp32", id="agpr-fp32"),
    ],
)
def test_amd_register_class_anchor_compiles_gfx950(register_class, element_type):
    compiled = compile_for_gfx950(
        _amd_register_class_anchor_kernel,
        signature={"x_ptr": f"*{element_type}", "y_ptr": f"*{element_type}"},
        constexprs={"REGISTER_CLASS": register_class},
    )
    ttir = compiled.asm["ttir"]
    assert ttir.count("amdg.register_class_anchor") == 1
    assert f'class "{register_class}"' in ttir
    assert "groups" not in ttir
    assert "tt.elementwise_inline_asm" not in ttir
    assert "amdg.register_resident" not in ttir
    llir = compiled.asm["llir"]
    assert "amdg.register_class_anchor" not in llir
    register_constraint = "a" if register_class == "agpr" else "v"
    constraint = f'"={register_constraint},0"'
    anchor_asm = [line for line in llir.splitlines() if constraint in line]
    expected_asm = 4 if element_type == "fp16" else 8
    assert len(anchor_asm) == expected_asm
    assert all("sideeffect" in line for line in anchor_asm)


@triton.jit
def _invalid_amd_register_class_anchor_kernel(
    x_ptr,
    y_ptr,
    REGISTER_CLASS: tl.constexpr,
):
    offsets = tl.arange(0, 1024)
    values = tl.load(x_ptr + offsets)
    values = tlx.amd_register_class_anchor(
        values,
        register_class=REGISTER_CLASS,
    )
    tl.store(y_ptr + offsets, values)


@pytest.mark.parametrize(
    ("register_class", "element_type", "message"),
    [
        pytest.param("sgpr", "fp32", 'register_class must be either "agpr" or "vgpr"', id="register-class"),
        pytest.param("vgpr", "i8", "value elements must be 16 or 32 bits", id="element-width"),
    ],
)
def test_amd_register_class_anchor_rejects_invalid_contract(register_class, element_type, message):
    with pytest.raises(CompilationError, match=message):
        compile_for_gfx950(
            _invalid_amd_register_class_anchor_kernel,
            signature={"x_ptr": f"*{element_type}", "y_ptr": f"*{element_type}"},
            constexprs={
                "REGISTER_CLASS": register_class,
            },
        )


def test_release_dot_layout_reduce_compiles_gfx950():
    compiled = compile_for_gfx950(
        _release_dot_layout_reduce_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*fp32"},
        constexprs={},
    )
    assert "tlx.release_layout" in compiled.asm["ttir"]
    assert "tt.reduce" in compiled.asm["ttgir"]
    assert "amdgcn" in compiled.asm


def test_release_layout_accepts_unencoded_source_gfx950():
    compiled = compile_for_gfx950(
        _unencoded_release_layout_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={},
    )
    assert "tlx.release_layout" not in compiled.asm["ttir"]
    assert "amdgcn" in compiled.asm


def test_amd_scheduled_mfma_compiles_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "output_ptr": "*fp32",
            "K_WIDTH": "constexpr",
        },
        constexprs={"K_WIDTH": 8},
    )
    assert "amdg.register_resident" in compiled.asm["ttir"]
    assert 'class "agpr" groups 4' in compiled.asm["ttir"]
    assert "amdg.scheduled_mfma" in compiled.asm["ttir"]
    assert "amdg.mfma_commit" in compiled.asm["ttir"]
    assert "=a,0" in compiled.asm["llir"]
    assert "@llvm.amdgcn.mfma.f32.16x16x32.bf16" in compiled.asm["llir"]
    assert 'asm sideeffect "v_mfma' not in compiled.asm["llir"]
    assert "v_mfma_f32_16x16x32_bf16" in compiled.asm["amdgcn"]
    assert "s_nop 5" in compiled.asm["llir"]


def test_amd_intra_wave_pipeline_lowers_to_schedule_groups_gfx950():
    compiled = compile_for_gfx950(
        _amd_intra_wave_pipeline_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "future_ptr": "*fp16",
            "output_ptr": "*fp32",
            "side_output_ptr": "*fp16",
        },
        constexprs={},
    )
    assert "triton.intra_wave_pipeline.marker" in compiled.asm["ttir"]
    assert "triton.intra_wave_pipeline.pair" in compiled.asm["ttir"]
    assert "triton.intra_wave_pipeline.marker" not in compiled.asm["ttgir"]
    assert "triton.intra_wave_pipeline.pair" not in compiled.asm["ttgir"]
    assert "rocdl.sched.group.barrier" in compiled.asm["ttgir"]
    windows = re.findall(
        r"triton\.intra_wave_pipeline\.window = ([0-9]+)",
        compiled.asm["ttgir"],
    )
    assert windows == ["0", "0", "1", "1"]
    assert "amdg.cond_barrier" not in compiled.asm["ttgir"]
    # A one-load/one-dot window is already fine grained. Preserve the
    # source's compute-before-prefetch order instead of applying the coarse
    # stage merger, which would perturb existing tuned schedules.
    ttgir = compiled.asm["ttgir"]
    outer_barriers = [match.start() for match in re.finditer("rocdl.sched.barrier none", ttgir)]
    first_window = ttgir[outer_barriers[0]:outer_barriers[1]]
    assert first_window.index(" = tt.dot ") < first_window.index("amdg.buffer_load")


def test_amd_intra_wave_pipeline_interleaves_coarse_stages_gfx950():
    compiled = compile_for_gfx950(
        _amd_intra_wave_coarse_pipeline_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "future_ptr": "*fp16",
            "output_ptr": "*fp32",
            "side_output_ptr": "*fp16",
            "WITH_BARRIER": "constexpr",
        },
        constexprs={"WITH_BARRIER": False},
    )
    assert "triton.intra_wave_pipeline.pair" in compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    assert "triton.intra_wave_pipeline.marker" not in ttgir
    assert "triton.intra_wave_pipeline.pair" not in ttgir
    assert "rocdl.sched.group.barrier" in ttgir
    outer_barriers = [match.start() for match in re.finditer("rocdl.sched.barrier none", ttgir)]
    # The source window supplies the two hard outer boundaries. Reconstructed
    # source anchors share one scheduling-group pipeline inside that window;
    # making every anchor a separate hard boundary defeats cross-anchor
    # latency hiding.
    assert len(outer_barriers) == 2
    window = ttgir[outer_barriers[0]:outer_barriers[-1]]
    loads = [match.start() for match in re.finditer("amdg.buffer_load", window)]
    post_loads = [match.start() for match in re.finditer("arith.addf", window)]
    dots = [match.start() for match in re.finditer(" = tt.dot ", window)]
    assert len(loads) == 2
    assert len(post_loads) == 2
    assert len(dots) == 5
    assert (loads[0] < post_loads[0] < dots[0] < dots[1] < loads[1] < post_loads[1] < dots[2] < dots[3] < dots[4])
    # Reconstructed chunks carry their scheduling groups in source order, but
    # all groups use one sync ID so they form one LLVM scheduling pipeline.
    groups = re.findall(r"rocdl\.sched\.group\.barrier ([a-z_]+), ([0-9]+),", window)
    assert groups == [
        ("vmem_read", "1"),
        ("mfma_wmma", "2"),
        ("vmem_read", "1"),
        ("mfma_wmma", "3"),
    ]
    sync_ids = re.findall(
        r"rocdl\.sched\.group\.barrier [a-z_]+, [0-9]+, ([0-9]+)",
        window,
    )
    assert len(set(sync_ids)) == 1


def test_amd_intra_wave_pipeline_partitions_one_mixed_window_gfx950():
    compiled = compile_for_gfx950(
        _amd_intra_wave_single_window_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "future_ptr": "*fp16",
            "output_ptr": "*fp32",
            "side_output_ptr": "*fp16",
        },
        constexprs={},
    )
    assert "triton.intra_wave_pipeline.marker" in compiled.asm["ttir"]
    assert "triton.intra_wave_pipeline.pair" not in compiled.asm["ttir"]
    ttgir = compiled.asm["ttgir"]
    assert "triton.intra_wave_pipeline.marker" not in ttgir
    outer_barriers = [match.start() for match in re.finditer("rocdl.sched.barrier none", ttgir)]
    assert len(outer_barriers) == 2
    window = ttgir[outer_barriers[0]:outer_barriers[-1]]
    loads = [match.start() for match in re.finditer("amdg.buffer_load", window)]
    dots = [match.start() for match in re.finditer(" = tt.dot ", window)]
    assert len(loads) == 2
    assert len(dots) == 5
    assert loads[0] < dots[0] < dots[1] < loads[1] < dots[2]
    assert re.findall(r"rocdl\.sched\.group\.barrier ([a-z_]+), ([0-9]+),", window) == [
        ("vmem_read", "1"),
        ("mfma_wmma", "2"),
        ("vmem_read", "1"),
        ("mfma_wmma", "3"),
    ]
    sync_ids = re.findall(
        r"rocdl\.sched\.group\.barrier [a-z_]+, [0-9]+, ([0-9]+)",
        window,
    )
    assert len(set(sync_ids)) == 1


def test_amd_intra_wave_pipeline_rejects_dependent_mixed_window_gfx950():
    with pytest.raises(
            RuntimeError,
            match="dataflow between its memory and MFMA streams",
    ):
        compile_for_gfx950(
            _amd_intra_wave_single_window_dependent_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_rejects_one_window_memory_write_gfx950():
    with pytest.raises(
            RuntimeError,
            match="supports only read-only memory operations",
    ):
        compile_for_gfx950(
            _amd_intra_wave_single_window_write_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "publish_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_prices_mixed_memory_gfx950():
    compiled = compile_for_gfx950(
        _amd_intra_wave_mixed_pipeline_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "publish_ptr": "*fp16",
            "future_ptr": "*fp16",
            "output_ptr": "*fp32",
            "side_output_ptr": "*fp16",
            "DOT_COUNT": "constexpr",
        },
        constexprs={"DOT_COUNT": 10},
    )
    ttgir = compiled.asm["ttgir"]
    groups = re.findall(r"rocdl\.sched\.group\.barrier ([a-z_]+), ([0-9]+),", ttgir)
    mixed_begin = groups.index(("ds_write", "1"))
    mixed_groups = groups[mixed_begin:mixed_begin + 8]
    assert mixed_groups == [
        ("ds_write", "1"),
        ("mfma_wmma", "2"),
        ("vmem_read", "1"),
        ("mfma_wmma", "3"),
        ("ds_write", "1"),
        ("mfma_wmma", "2"),
        ("vmem_read", "1"),
        ("mfma_wmma", "3"),
    ], mixed_groups


def test_amd_intra_wave_pipeline_reserves_mixed_memory_anchors_gfx950():
    compiled = compile_for_gfx950(
        _amd_intra_wave_mixed_pipeline_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "publish_ptr": "*fp16",
            "future_ptr": "*fp16",
            "output_ptr": "*fp32",
            "side_output_ptr": "*fp16",
            "DOT_COUNT": "constexpr",
        },
        constexprs={"DOT_COUNT": 2},
    )
    ttgir = compiled.asm["ttgir"]
    groups = re.findall(r"rocdl\.sched\.group\.barrier ([a-z_]+), ([0-9]+),", ttgir)
    mixed_begin = groups.index(("ds_write", "1"))
    mixed_groups = groups[mixed_begin:mixed_begin + 6]
    assert mixed_groups == [
        ("ds_write", "1"),
        ("vmem_read", "1"),
        ("mfma_wmma", "1"),
        ("ds_write", "1"),
        ("vmem_read", "1"),
        ("mfma_wmma", "1"),
    ], mixed_groups


def test_amd_intra_wave_pipeline_rejects_unknown_side_effects_gfx950():
    with pytest.raises(
            RuntimeError,
            match="unsupported side effect inside an intra-wave pipeline stage",
    ):
        compile_for_gfx950(
            _amd_intra_wave_coarse_pipeline_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "future_ptr": "*fp16",
                "output_ptr": "*fp32",
                "side_output_ptr": "*fp16",
                "WITH_BARRIER": "constexpr",
            },
            constexprs={"WITH_BARRIER": True},
        )


def test_amd_intra_wave_pipeline_rejects_paired_volatile_load_gfx950():
    with pytest.raises(
            RuntimeError,
            match="intra-wave pipeline stage does not support volatile loads",
    ):
        compile_for_gfx950(
            _amd_intra_wave_paired_volatile_load_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "future_ptr": "*fp16",
                "output_ptr": "*fp32",
                "side_output_ptr": "*fp16",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_rejects_non_string_label_gfx950():
    with pytest.raises(CompilationError, match="label must be a string or None"):
        compile_for_gfx950(
            _amd_intra_wave_non_string_label_kernel,
            signature={"output_ptr": "*i32"},
            constexprs={},
        )


@pytest.mark.parametrize("use_iglp", [False, True], ids=["barrier", "iglp"])
def test_amd_intra_wave_pipeline_rejects_existing_schedule_hint_gfx950(use_iglp, ):
    with pytest.raises(
            RuntimeError,
            match="does not support existing scheduling directives",
    ):
        compile_for_gfx950(
            _amd_intra_wave_existing_schedule_hint_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "future_ptr": "*fp16",
                "output_ptr": "*fp32",
                "side_output_ptr": "*fp16",
                "USE_IGLP": "constexpr",
            },
            constexprs={"USE_IGLP": use_iglp},
        )


def test_amd_intra_wave_pipeline_keeps_paired_async_commit_group_gfx950():
    compiled = compile_for_gfx950(
        _amd_intra_wave_async_commit_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "future_ptr": "*fp16",
            "output_ptr": "*fp32",
            "side_output_ptr": "*fp16",
            "PAIR_ID": "constexpr",
            "COMMIT_IN_COMPUTE": "constexpr",
            "REPEAT_COMMIT": "constexpr",
        },
        constexprs={"PAIR_ID": 0, "COMMIT_IN_COMPUTE": False, "REPEAT_COMMIT": False},
    )
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("async_commit_group") == 1
    groups = re.findall(r"rocdl\.sched\.group\.barrier ([a-z_]+), ([0-9]+),", ttgir)
    assert groups == [
        ("vmem_read", "1"),
        ("ds_write", "1"),
        ("mfma_wmma", "1"),
        ("vmem_read", "1"),
        ("ds_write", "1"),
        ("mfma_wmma", "1"),
    ], groups
    assert "amdgcn" in compiled.asm


@pytest.mark.parametrize(
    "pair_id,commit_in_compute,repeat_commit,message",
    [
        (None, False, False, "async commit groups require a paired intra-wave memory stage"),
        (0, True, False, "async commit groups require a paired intra-wave memory stage"),
        (0, False, True, "async commit group must follow schedulable memory work"),
    ],
    ids=["unpaired", "compute-stage", "unanchored"],
)
def test_amd_intra_wave_pipeline_rejects_misplaced_async_commit_group_gfx950(pair_id, commit_in_compute, repeat_commit,
                                                                             message):
    with pytest.raises(RuntimeError, match=message):
        compile_for_gfx950(
            _amd_intra_wave_async_commit_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "future_ptr": "*fp16",
                "output_ptr": "*fp32",
                "side_output_ptr": "*fp16",
                "PAIR_ID": "constexpr",
                "COMMIT_IN_COMPUTE": "constexpr",
                "REPEAT_COMMIT": "constexpr",
            },
            constexprs={
                "PAIR_ID": pair_id,
                "COMMIT_IN_COMPUTE": commit_in_compute,
                "REPEAT_COMMIT": repeat_commit,
            },
        )


def test_amd_intra_wave_pipeline_rejects_dependent_stages_gfx950():
    with pytest.raises(
            RuntimeError,
            match="intra-wave pipeline stages must be dataflow-independent",
    ):
        compile_for_gfx950(
            _amd_intra_wave_dependent_pipeline_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_rejects_unpaired_pure_region_gfx950():
    with pytest.raises(
            RuntimeError,
            match="unpaired intra-wave pipeline region must contain both",
    ):
        compile_for_gfx950(
            _amd_intra_wave_unpaired_pure_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_rejects_orphan_pair_gfx950():
    with pytest.raises(
            RuntimeError,
            match="paired intra-wave pipeline window must contain exactly two",
    ):
        compile_for_gfx950(
            _amd_intra_wave_orphan_pair_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_rejects_mismatched_pair_gfx950():
    with pytest.raises(
            RuntimeError,
            match="adjacent paired intra-wave regions must use the same pair",
    ):
        compile_for_gfx950(
            _amd_intra_wave_mismatched_pair_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "future_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_amd_intra_wave_pipeline_rejects_nonadjacent_pair_gfx950():
    with pytest.raises(
            RuntimeError,
            match="paired intra-wave pipeline regions must be adjacent",
    ):
        compile_for_gfx950(
            _amd_intra_wave_nonadjacent_pair_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "future_ptr": "*fp16",
                "output_ptr": "*fp32",
            },
            constexprs={},
        )


def test_warp_pipeline_stage_scope_validation():
    inter_wave = tlx.warp_pipeline_stage("compute", priority=2)
    assert inter_wave.scope == "inter_wave"
    assert inter_wave.priority == 2
    stage = tlx.warp_pipeline_stage("compute", scope="intra_wave")
    assert stage.label == "compute"
    assert stage.scope == "intra_wave"
    assert stage.pair is None
    assert tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=0).pair == 0
    with pytest.raises(ValueError, match="label must be a string"):
        tlx.warp_pipeline_stage(1, scope="intra_wave")
    with pytest.raises(TypeError, match="unexpected keyword argument 'cover_policy'"):
        tlx.warp_pipeline_stage("compute", scope="intra_wave", cover_policy="proportional")
    with pytest.raises(TypeError, match="unexpected keyword argument 'auto_interleave'"):
        tlx.warp_pipeline_stage("compute", scope="intra_wave", auto_interleave=True)
    for invalid_pair in (True, -1, "0"):
        with pytest.raises(ValueError, match="pair must be a non-negative integer"):
            tlx.warp_pipeline_stage("compute", scope="intra_wave", pair=invalid_pair)
    with pytest.raises(ValueError, match="scope must be"):
        tlx.warp_pipeline_stage("compute", scope="warp")
    with pytest.raises(ValueError, match="only meaningful with scope='intra_wave'"):
        tlx.warp_pipeline_stage("compute", pair=0)
    with pytest.raises(ValueError, match="only meaningful with scope='inter_wave'"):
        tlx.warp_pipeline_stage("compute", scope="intra_wave", priority=1)
    assert not hasattr(tlx, "intra_wave_pipeline_stage")


@pytest.mark.parametrize("elem_ty", ["bf16", "fp16"])
@pytest.mark.parametrize("persistent", [False, True])
def test_amd_scheduled_mfma_compiles_gfx942(elem_ty, persistent):
    compiled = compile_for_gfx942(
        _amd_scheduled_mfma_gfx942_kernel,
        signature={
            "a_ptr": f"*{elem_ty}",
            "b_ptr": f"*{elem_ty}",
            "output_ptr": "*fp32",
            "PERSISTENT": "constexpr",
            "TRANSPOSED": "constexpr",
            "INSTR_K": "constexpr",
        },
        constexprs={"PERSISTENT": persistent, "TRANSPOSED": True, "INSTR_K": 16},
    )
    asm_ty = "f16" if elem_ty == "fp16" else "bf16"
    assert "amdg.scheduled_mfma" in compiled.asm["ttir"]
    assert f"v_mfma_f32_16x16x16_{asm_ty}" in compiled.asm["amdgcn"]
    intrinsic_ty = "f16" if elem_ty == "fp16" else "bf16.1k"
    assert f"@llvm.amdgcn.mfma.f32.16x16x16{intrinsic_ty}" in compiled.asm["llir"]
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', compiled.asm["llir"])
    if persistent:
        assert 'asm sideeffect "", "=v,0"' in compiled.asm["llir"]
        # Global loads do not prove shared-load provenance. Operand pins stay
        # pure while persistent accumulator placement remains ordered.
        class_pins = re.findall(r'asm( sideeffect)? "", "=[av],0"\(', compiled.asm["llir"])
        assert class_pins
        assert not all(class_pins), "global-load operand pins must remain pure"
        assert "ttg.amdg.scheduled_mfma_operand_pin" not in compiled.asm["llir"]
    else:
        # A live-dependency commit still needs the full CDNA3 result drain.
        assert 'asm sideeffect "s_nop 10"' in compiled.asm["llir"]


@pytest.mark.parametrize("elem_ty", ["bf16", "fp16"])
@pytest.mark.parametrize("persistent", [False, True])
def test_amd_scheduled_mfma_32x32_compiles_gfx942(elem_ty, persistent):
    compiled = compile_for_gfx942(
        _amd_scheduled_mfma_32x32_gfx942_kernel,
        signature={
            "a_ptr": f"*{elem_ty}",
            "b_ptr": f"*{elem_ty}",
            "output_ptr": "*fp32",
            "PERSISTENT": "constexpr",
        },
        constexprs={"PERSISTENT": persistent},
    )
    asm_ty = "f16" if elem_ty == "fp16" else "bf16"
    assert f"v_mfma_f32_32x32x8_{asm_ty}" in compiled.asm["amdgcn"]


@triton.jit
def _amd_scheduled_mfma_zero_batch_warps_kernel():
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[0, 1, 1],
    )
    lhs: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    a = tlx.zeros((2, 16, 32), tl.bfloat16, layout=lhs)
    b = tlx.zeros((2, 32, 16), tl.bfloat16, layout=rhs)
    acc = tlx.zeros((2, 16, 16), tl.float32, layout=mma)
    tlx.amd_scheduled_mfma(a, b, acc, accumulator_role="persistent", initialize=True)


def test_amd_scheduled_mfma_zero_batch_warps_rejected():
    # Build the layout through the DSL to exercise unchecked attribute builders,
    # which do not run the textual parser's attribute validation.
    # Use one warp so earlier layout checks do not mask the MFMA zero-warp check.
    source = ASTSource(fn=_amd_scheduled_mfma_zero_batch_warps_kernel, signature={}, constexprs={})
    with pytest.raises(RuntimeError, match="MFMA warpsPerCTA entries must be positive"):
        triton_compile(source, target=GFX950, options={"num_warps": 1})


def test_amd_scheduled_mfma_rejects_target_version_mismatch():
    with pytest.raises(RuntimeError, match=r"scheduled_mfma.*target requires version 3"):
        compile_for_target(
            _amd_scheduled_mfma_kernel,
            signature={
                "a_ptr": "*bf16",
                "b_ptr": "*bf16",
                "output_ptr": "*fp32",
                "K_WIDTH": "constexpr",
            },
            constexprs={"K_WIDTH": 8},
            target=GFX942,
        )


def test_amd_scheduled_mfma_rejects_non_native_gfx942_shape():
    with pytest.raises(RuntimeError, match=r"version 3 supports only its native 32x32x8 and 16x16x16 shapes"):
        compile_for_gfx942(
            _amd_scheduled_mfma_gfx942_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "output_ptr": "*fp32",
                "PERSISTENT": "constexpr",
                "TRANSPOSED": "constexpr",
                "INSTR_K": "constexpr",
            },
            constexprs={"PERSISTENT": False, "TRANSPOSED": True, "INSTR_K": 32},
            # 16x16x32 is CDNA4-native, so the v3 verifier rejects it and
            # nothing is emitted
        )


@pytest.mark.parametrize("acc_class", ["agpr", None], ids=["explicit_agpr", "default"])
def test_amd_scheduled_mfma_rejects_agpr_accumulator_gfx942(acc_class):
    reported = acc_class if acc_class is not None else "auto"
    with pytest.raises(RuntimeError, match=f'accumulator_register_class "{reported}" is not yet supported on CDNA3'):
        compile_for_gfx942(
            _amd_scheduled_mfma_regclass_gfx942_kernel,
            signature={
                "a_ptr": "*fp16",
                "b_ptr": "*fp16",
                "output_ptr": "*fp32",
                "ACC_CLASS": "constexpr",
            },
            constexprs={"ACC_CLASS": acc_class},
        )


def test_amd_scheduled_mfma_accepts_explicit_vgpr_gfx942():
    """The rejection is specific to AGPRs; an explicit VGPR class still works."""
    compiled = compile_for_gfx942(
        _amd_scheduled_mfma_regclass_gfx942_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "output_ptr": "*fp32",
            "ACC_CLASS": "constexpr",
        },
        constexprs={"ACC_CLASS": "vgpr"},
    )
    assert "v_mfma_f32_16x16x16_f16" in compiled.asm["amdgcn"]


def test_amd_scheduled_mfma_native_grid_gfx942():
    compiled = compile_for_gfx942(
        _amd_scheduled_mfma_gfx942_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "output_ptr": "*fp32",
            "PERSISTENT": "constexpr",
            "TRANSPOSED": "constexpr",
            "INSTR_K": "constexpr",
        },
        constexprs={"PERSISTENT": True, "TRANSPOSED": True, "INSTR_K": 16},
    )
    mnemonic = "v_mfma_f32_16x16x16_f16"
    mfmas = [line.strip() for line in compiled.asm["amdgcn"].splitlines() if mnemonic in line]

    assert len(mfmas) == 8
    # M,N,K = 32,128,32, warps_per_cta = [1,4]
    # each warp computes 32x32 => 2 M-reps x 2 N-reps
    # K steps => 32/16 = 2

    # Native MFMA instructions retain the eight grid updates while LLVM may
    # reschedule them; source-level K/N/M ordering is checked in lit.
    assert len(re.findall(r'call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x16f16\(', compiled.asm["llir"])) == 8


@pytest.mark.parametrize("elem_ty", ["bf16", "fp16"])
@pytest.mark.parametrize("use_vgpr", [False, True])
def test_amd_scheduled_mfma_persistent_acc_lowering_gfx950(elem_ty, use_vgpr):
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_persistent_acc_kernel,
        signature={
            "a_ptr": f"*{elem_ty}",
            "b_ptr": f"*{elem_ty}",
            "output_ptr": "*fp32",
            "USE_VGPR": "constexpr",
            "COMMIT": "constexpr",
            "INITIALIZE": "constexpr",
            "FULL_K": "constexpr",
        },
        constexprs={"USE_VGPR": use_vgpr, "COMMIT": False, "INITIALIZE": True, "FULL_K": False},
    )
    llir = compiled.asm["llir"]
    intrinsic_ty = "f16" if elem_ty == "fp16" else elem_ty
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', llir)
    results = re.findall(
        r'(%[\w.]+) = (?:tail )?call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x32\.' + intrinsic_ty + r'\(', llir)
    assert len(results) == 2
    # These operands originate from global loads. Their class pins stay pure;
    # the C/D anchors below must still retain side-effect ordering.
    class_pins = re.findall(r'asm( sideeffect)? "", "=[av],0"\(', llir)
    assert class_pins
    assert not all(class_pins), "global-load operand pins must remain pure"
    assert "ttg.amdg.scheduled_mfma_operand_pin" not in llir
    register_class = "v" if use_vgpr else "a"
    for result in results:
        packed = re.search(r'(%[\w.]+) = bitcast <4 x float> ' + re.escape(result) + r' to <4 x i32>', llir)
        assert packed is not None
        assert re.search(
            r'asm sideeffect "", "=' + register_class + r',0"\(<4 x i32> ' + re.escape(packed.group(1)) + r'\)', llir)
    assert 'asm sideeffect "s_nop' not in llir


@pytest.mark.parametrize("target,version,instr_k,wait_states", [(GFX942, 3, 16, 11), (GFX950, 4, 32, 12)],
                         ids=["gfx942", "gfx950"])
@pytest.mark.parametrize("consumer", ["direct", "layout", "reshape", "if", "loop", "native"])
def test_amd_scheduled_mfma_opaque_consumer_completion(target, version, instr_k, wait_states, consumer):
    src = ASTSource(
        fn=_amd_scheduled_mfma_opaque_consumer_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "output_ptr": "*fp32",
            "iterations": "i32",
            "VERSION": "constexpr",
            "INSTR_K": "constexpr",
            "CONSUMER": "constexpr",
        },
        constexprs={"VERSION": version, "INSTR_K": instr_k, "CONSUMER": consumer},
    )
    compiled = triton_compile(src, target=target, options={"num_warps": 1})
    ttgir = compiled.asm["ttgir"]
    assert "amdg.mfma_commit" not in compiled.asm["ttir"]
    if consumer == "if":
        assert "scf.if" in ttgir
    elif consumer == "loop":
        assert "scf.for" in ttgir
    llir = compiled.asm["llir"]
    mfma = re.search(r'call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x' + str(instr_k), llir)
    assert mfma is not None
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', llir)
    # Inspect the tied completion boundaries separately from the waits now
    # prefixed to the opaque consumer's own assembly.
    waits = list(re.finditer(r'asm sideeffect "(s_nop \d+(?:\\0As_nop \d+)*)", "([^"\n]*)"', llir))
    if consumer == "native":
        assert not re.search(r'asm(?: sideeffect)? "[^"\n]*s_nop', llir)
        return
    opaque_consumer = re.search(r'asm sideeffect "[^"\n]*v_add_f32', llir)
    assert opaque_consumer is not None
    opaque_consumer = opaque_consumer.start()
    if consumer in ("layout", "reshape"):
        # The alias analysis conservatively follows LDS reloads too, even if
        # this particular layout transfer survives LLVM optimization.
        after_mfma = ttgir[ttgir.index("amdg.scheduled_mfma"):]
        assert "ttg.convert_layout" in after_mfma[:after_mfma.index("tt.elementwise_inline_asm")]
        native_transfer = llir[mfma.end():opaque_consumer]
        assert re.search(r'store <\d+ x float>.*ptr addrspace\(3\)', native_transfer)
        # LLVM 18 may scalarize the LDS reload; either width still proves the
        # layout transfer goes through shared memory.
        assert re.search(r'load (?:<\d+ x float>|float), ptr addrspace\(3\)', native_transfer)

    assert waits
    for wait in waits:
        # Check the completion duration and SSA dependency, independent of how
        # LLVM schedules the final MFMA and consumer instructions.
        assert sum(int(count) + 1 for count in re.findall(r's_nop (\d+)', wait.group(1))) >= wait_states
        assert wait.group(2).startswith("=")
        assert "0" in wait.group(2).split(",")
    if consumer == "direct":
        assert mfma.start() < waits[0].start() < opaque_consumer


@pytest.mark.parametrize(
    "target,version,instr_m,instr_k,k_width,wait_states",
    [(GFX942, 3, 16, 16, 4, 11), (GFX942, 3, 32, 8, 4, 19), (GFX950, 4, 16, 32, 8, 12), (GFX950, 4, 32, 16, 8, 20)],
    ids=["gfx942_16x16", "gfx942_32x32", "gfx950_16x16", "gfx950_32x32"],
)
@pytest.mark.parametrize("writer", ["opaque", "pure", "partial", "commit", "native"])
def test_amd_scheduled_mfma_dead_result_writer_completion(target, version, instr_m, instr_k, k_width, wait_states,
                                                          writer):
    src = ASTSource(
        fn=_amd_scheduled_mfma_dead_result_writer_kernel,
        signature={
            "output_ptr": "*fp32",
            "VERSION": "constexpr",
            "INSTR_M": "constexpr",
            "INSTR_K": "constexpr",
            "K_WIDTH": "constexpr",
            "WRITER": "constexpr",
        },
        constexprs={"VERSION": version, "INSTR_M": instr_m, "INSTR_K": instr_k, "K_WIDTH": k_width, "WRITER": writer},
    )
    compiled = triton_compile(src, target=target, options={"num_warps": 1, "matrix_instr_nonkdim": instr_m})
    llir = compiled.asm["llir"]
    registers = instr_m * instr_m // 64
    mfmas = list(
        re.finditer(
            rf'(%[\w.]+) = (?:tail )?call <{registers} x float> @llvm\.amdgcn\.mfma\.f32\.{instr_m}x{instr_m}x{instr_k}',
            llir,
        ))
    assert len(mfmas) == (2 if writer == "partial" else 1)
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', llir)
    writers = list(re.finditer(r'asm( sideeffect)? "([^"\n]*v_mov_b32[^"\n]*)", "=v,v"', llir))
    if writer == "native":
        assert not writers
        assert not re.search(r'asm(?: sideeffect)? "[^"\n]*s_nop', llir)
        return

    assert writers
    for opaque_writer in writers:
        # Put the delay inside the writer so pure assembly cannot be moved
        # away from it, even when the MFMA result has no SSA consumer.
        prefix, instruction = opaque_writer.group(2).split("v_mov_b32", 1)
        assert instruction == " $0, 1.0"
        assert re.fullmatch(r"(?:s_nop \d+\\0A)+", prefix)
        assert sum(int(count) + 1 for count in re.findall(r"s_nop (\d+)", prefix)) >= wait_states
        assert bool(opaque_writer.group(1)) == (writer != "pure")
    if writer == "commit":
        # The explicit commit remains a separate tied completion boundary.
        assert re.search(r'asm sideeffect "s_nop \d+(?:\\0As_nop \d+)*", "=a,0,~\{memory\}"', llir)


def _amd_scheduled_mfma_memory_forward_ir(target, version, instr_k, k_width, memory, consumer):
    if memory == "global":
        pointer_ir = """%scratch_ptr = builtin.unrealized_conversion_cast %scratch : !tt.ptr<f32> to !llvm.ptr<1>
    %slot = llvm.getelementptr %scratch_ptr[%lane] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32"""
        pointer_type = "!llvm.ptr<1>"
    else:
        pointer_ir = "%slot = llvm.alloca %count x f32 : (i32) -> !llvm.ptr<5>"
        pointer_type = "!llvm.ptr<5>"
        if memory == "private_cast":
            pointer_ir = """%allocation = llvm.alloca %count x f32 : (i32) -> !llvm.ptr<5>
    %slot = llvm.addrspacecast %allocation : !llvm.ptr<5> to !llvm.ptr"""
            pointer_type = "!llvm.ptr"
    overwrite = "llvm.store %zero_f32, %slot : f32, !llvm.ptr<1>" if memory == "global" else ""
    commit = "%committed = amdg.mfma_commit %result : tensor<16x16xf32, #mma>" if consumer == "commit" else ""
    result = "%committed" if consumer == "commit" else "%result"
    read = "%read = llvm.fadd %reloaded, %one_f32 : f32" if consumer == "native" else (
        '%read = llvm.inline_asm has_side_effects "v_add_f32 $0, $1, 1.0", "=v,v" %reloaded : (f32) -> f32')
    return f"""
#mma = #ttg.amd_mfma<{{version = {version}, warpsPerCTA = [1, 1], instrShape = [16, 16, {instr_k}], isTransposed = false}}>
#lhs = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = {k_width}}}>
#rhs = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = {k_width}}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:{target.arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @memory_forward(%out: !tt.ptr<f32>, %scratch: !tt.ptr<f32>) {{
    %a = arith.constant dense<1.0> : tensor<16x{instr_k}xbf16, #lhs>
    %b = arith.constant dense<1.0> : tensor<{instr_k}x16xbf16, #rhs>
    %zero = arith.constant dense<0.0> : tensor<16x16xf32, #mma>
    %result = amdg.scheduled_mfma %a, %b, %zero
        resident "none" accumulator "persistent" register_class "vgpr" initialize true
        : tensor<16x{instr_k}xbf16, #lhs>, tensor<{instr_k}x16xbf16, #rhs>,
          tensor<16x16xf32, #mma> -> tensor<16x16xf32, #mma>
    {commit}
    %pack = builtin.unrealized_conversion_cast {result} : tensor<16x16xf32, #mma> to !llvm.struct<(f32, f32, f32, f32)>
    %x = llvm.extractvalue %pack[0] : !llvm.struct<(f32, f32, f32, f32)>
    %count = llvm.mlir.constant(1 : i32) : i32
    %zero_f32 = llvm.mlir.constant(0.0 : f32) : f32
    %one_f32 = llvm.mlir.constant(1.0 : f32) : f32
    %lane = rocdl.workitem.id.x : i32
    {pointer_ir}
    llvm.store %x, %slot : f32, {pointer_type}
    %reloaded = llvm.load %slot : {pointer_type} -> f32
    {overwrite}
    {read}
    %ptr = builtin.unrealized_conversion_cast %out : !tt.ptr<f32> to !llvm.ptr<1>
    %dst = llvm.getelementptr %ptr[%lane] : (!llvm.ptr<1>, i32) -> !llvm.ptr<1>, f32
    llvm.store %read, %dst : f32, !llvm.ptr<1>
    tt.return
  }}
}}
"""


@pytest.mark.parametrize("target,version,instr_k,k_width,expected_wait", [(GFX942, 3, 16, 4, "s_nop 10"),
                                                                          (GFX950, 4, 32, 8, "s_nop 11")],
                         ids=["gfx942", "gfx950"])
@pytest.mark.parametrize("memory,consumer", [("private", "opaque"), ("private_cast", "opaque"), ("global", "opaque"),
                                             ("private", "native"), ("private", "commit")])
def test_amd_scheduled_mfma_memory_forward_completion(tmp_path, target, version, instr_k, k_width, expected_wait,
                                                      memory, consumer):
    source = tmp_path / "memory_forward.ttgir"
    source.write_text(_amd_scheduled_mfma_memory_forward_ir(target, version, instr_k, k_width, memory, consumer))
    compiled = triton_compile(str(source), target=target, options={"num_warps": 1})
    llir = compiled.asm["llir"]
    # LLVM O3 must remove the store/load forwarding edge that hid the opaque
    # consumer during Triton lowering. A retained reload would miss the bug.
    assert not re.search(r"\balloca\b|\bload float\b", llir)
    stores = re.findall(r"^\s*store float [^\n]+", llir, re.MULTILINE)
    assert len(stores) == (2 if memory == "global" else 1)
    if memory == "global":
        assert any("store float 0.000000e+00" in store for store in stores)
    mfma = re.search(r"call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x" + str(instr_k), llir)
    assert mfma is not None
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', llir)
    waits = list(re.finditer(r'asm sideeffect "(s_nop \d+(?:\\0As_nop \d+)*)", "([^"\n]*)"', llir))
    if consumer == "native":
        # LLVM 18 prints fast-math flags between the opcode and the type
        # (e.g. `fadd contract float`), as with the packed-f32 patterns.
        assert re.search(r"fadd(?:\s+[a-z]+)* float", llir)
        assert not re.search(r'asm(?: sideeffect)? "[^"\n]*s_nop', llir)
        return
    assert len(waits) == 1
    wait = waits[0]
    assert wait.group(1) == expected_wait
    opaque_consumer = re.search(r'asm sideeffect "[^"\n]*v_add_f32', llir)
    assert opaque_consumer is not None
    assert mfma.start() < wait.start() < opaque_consumer.start()
    if consumer == "commit":
        # A full explicit commit supplies the wait; the producer pin stays empty.
        assert wait.group(2) == "=a,0,~{memory}"
        assert 'asm sideeffect "", "=v,0"' in llir
    else:
        assert wait.group(2) == "=v,0"


def test_amd_scheduled_mfma_persistent_acc_native_commit_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_persistent_acc_kernel,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "output_ptr": "*fp32",
            "USE_VGPR": "constexpr",
            "COMMIT": "constexpr",
            "INITIALIZE": "constexpr",
            "FULL_K": "constexpr",
        },
        constexprs={"USE_VGPR": False, "COMMIT": True, "INITIALIZE": True, "FULL_K": False},
    )
    llir = compiled.asm["llir"]
    marker = "; triton_amd_scheduled_mfma\\0A"
    assert marker not in llir
    assert "@llvm.amdgcn.mfma.f32.16x16x32.f16" in llir
    assert 'asm sideeffect "s_nop 3\\0Av_mfma' not in llir
    # CDNA4 16x16x32 has 8 passes, so its result-read drain is 8 + 3 + 1.
    assert llir.count('asm sideeffect "s_nop 11"') == 1


def test_amd_scheduled_mfma_split_commit_shares_anchored_wait_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_split_commit_kernel,
        signature={
            "a_ptr": "*bf16",
            "k_ptr": "*bf16",
            "p_ptr": "*bf16",
            "do_ptr": "*bf16",
            "v_ptr": "*bf16",
            "output_ptr": "*fp32",
            "REVERSE_COMMITS": "constexpr",
            "INTERVENING_MFMA": "constexpr",
        },
        constexprs={"REVERSE_COMMITS": False, "INTERVENING_MFMA": False},
    )
    llir = compiled.asm["llir"]
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', llir)
    assert len(re.findall(r'call <16 x float> @llvm\.amdgcn\.mfma\.f32\.32x32x16\.bf16\(', llir)) == 2
    assert 'asm sideeffect "", "=a,0"' in llir
    assert 'asm sideeffect "", "=v,0"' in llir

    # Carry the complete second tuple through the first full delay. Its native
    # producers cannot sink past completion, and its register classes stay fixed.
    assert llir.count('asm sideeffect "s_nop 15\\0As_nop 3"') == 1
    combined = re.search(
        r'(%[\w.]+) = (?:tail )?call .* asm sideeffect "s_nop 15\\0As_nop 3", '
        r'"=a,=v,=a,0,1,2,~\{memory\}"', llir)
    assert combined is not None
    suffix = []
    for index in (1, 2):
        extracted = re.search(rf'(%[\w.]+) = extractvalue .* {re.escape(combined.group(1))}, {index}\b', llir)
        assert extracted is not None
        suffix.append(extracted.group(1))
    second = re.search(
        r'asm sideeffect "", "=v,=a,0,1,~\{memory\}"'
        rf'\(<16 x i32> {re.escape(suffix[0])}, <4 x i32> {re.escape(suffix[1])}\)', llir)
    assert second is not None
    assert combined.start() < second.start()


@pytest.mark.parametrize(
    ("reverse_commits", "intervening_mfma"),
    [
        pytest.param(True, False, id="reversed"),
        pytest.param(False, True, id="intervening-mfma"),
    ],
)
def test_amd_scheduled_mfma_split_commit_retains_waits_when_reordered_gfx950(
    reverse_commits,
    intervening_mfma,
):
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_split_commit_kernel,
        signature={
            "a_ptr": "*bf16",
            "k_ptr": "*bf16",
            "p_ptr": "*bf16",
            "do_ptr": "*bf16",
            "v_ptr": "*bf16",
            "output_ptr": "*fp32",
            "REVERSE_COMMITS": "constexpr",
            "INTERVENING_MFMA": "constexpr",
        },
        constexprs={
            "REVERSE_COMMITS": reverse_commits,
            "INTERVENING_MFMA": intervening_mfma,
        },
    )
    llir = compiled.asm["llir"]
    assert llir.count('asm sideeffect "s_nop 15\\0As_nop 3"') == 2
    assert 'asm sideeffect "s_nop 15\\0As_nop 3", "=a,0,~{memory}"' in llir
    assert 'asm sideeffect "s_nop 15\\0As_nop 3", "=v,=a,0,1,~{memory}"' in llir
    assert 'asm sideeffect "", "=v,=a,0,1,~{memory}"' not in llir


def test_amd_scheduled_mfma_short_first_split_commit_keeps_native_waits_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_short_first_split_commit_kernel,
        signature={
            "short_a_ptr": "*bf16",
            "short_b_ptr": "*bf16",
            "long_a_ptr": "*bf16",
            "long_b_ptr": "*bf16",
            "live_ptr": "*bf16",
            "short_output_ptr": "*fp32",
            "long_output_ptr": "*fp32",
        },
        constexprs={},
    )
    llir = compiled.asm["llir"]
    assert llir.count('asm sideeffect "s_nop 11"') == 1
    assert 'asm sideeffect "s_nop 11", "=a,0,~{memory}"' in llir
    # The later 32x32 result needs 20 states even after a 12-state commit.
    assert 'asm sideeffect "s_nop 15\\0As_nop 3", "=v,=a,0,1,~{memory}"' in llir
    assert 'asm sideeffect "", "=v,=a,0,1,~{memory}"' not in llir


def test_amd_scheduled_mfma_vgpr_results_only_commit_is_conservative_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_persistent_acc_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "output_ptr": "*fp32",
            "USE_VGPR": "constexpr",
            "COMMIT": "constexpr",
            "INITIALIZE": "constexpr",
            "FULL_K": "constexpr",
        },
        constexprs={"USE_VGPR": True, "COMMIT": True, "INITIALIZE": True, "FULL_K": False},
    )
    llir = compiled.asm["llir"]
    assert "; triton_amd_scheduled_mfma\\0A" not in llir
    assert not re.search(r'asm sideeffect "[^"\n]*v_mfma_', llir)
    assert len(re.findall(r'call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x32\.bf16\(', llir)) == 2
    assert 'asm sideeffect "", "=v,0"' in llir
    assert 'asm sideeffect "s_nop 11", "=a,0,~{memory}"' in llir


@triton.jit
def _amd_scheduled_mfma_bypassed_commit_kernel(a_ptr, b_ptr, output_ptr, take_commit):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    a = tlx.require_layout(
        tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :]),
        dot0,
        pin=False,
    )
    b = tlx.require_layout(
        tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :]),
        dot1,
        pin=False,
    )
    acc = tlx.zeros((16, 64), tl.float32, layout=mma)
    acc = tlx.amd_scheduled_mfma(
        a,
        b,
        acc,
        accumulator_role="persistent",
        initialize=True,
    )
    if take_commit != 0:
        committed = tlx.amd_mfma_commit(acc)
        output_offsets = tlx.require_layout(
            output_ptr + rows[:, None] * 64 + cols[None, :],
            mma,
            pin=False,
        )
        tl.store(output_offsets, committed)


def test_amd_scheduled_mfma_bypassed_commit_is_native_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_bypassed_commit_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "output_ptr": "*fp32",
            "take_commit": "i32",
        },
        constexprs={},
    )
    assert "scf.if" in compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "; triton_amd_scheduled_mfma\\0A" not in llir
    assert 'asm sideeffect "s_nop 3\\0Av_mfma' not in llir
    assert "@llvm.amdgcn.mfma.f32.16x16x32.bf16" in llir


@triton.jit
def _amd_scheduled_mfma_unproven_chain_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    SECOND_TRANSIENT: tl.constexpr,
    SECOND_VGPR: tl.constexpr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 64)
    cols = tl.arange(0, 64)
    a = tl.load(a_ptr + rows[:, None] * 64 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :])
    a = tlx.require_layout(a, dot0, pin=False)
    b = tlx.require_layout(b, dot1, pin=False)
    a0 = tlx.extract_slice(a, [16, 32], [0, 0])
    b0 = tlx.extract_slice(b, [32, 64], [0, 0])
    acc = tlx.zeros((16, 64), tl.float32, layout=mma)
    acc = tlx.amd_scheduled_mfma(
        a0,
        b0,
        acc,
        accumulator_role="persistent",
        initialize=True,
    )
    a1 = tlx.extract_slice(a, [16, 32], [0, 32])
    b1 = tlx.extract_slice(b, [32, 64], [32, 0])
    acc = tlx.amd_scheduled_mfma(
        a1,
        b1,
        acc,
        accumulator_role=("transient" if SECOND_TRANSIENT else "persistent"),
        accumulator_register_class="vgpr" if SECOND_VGPR else None,
    )
    acc = tlx.amd_mfma_commit(acc)
    output_offsets = output_ptr + rows[:, None] * 64 + cols[None, :]
    output_offsets = tlx.require_layout(output_offsets, mma, pin=False)
    tl.store(output_offsets, acc)


@pytest.mark.parametrize(
    "second_transient,second_vgpr",
    [
        (True, False),
        (False, True),
    ],
)
def test_amd_scheduled_mfma_mixed_chains_are_native_gfx950(second_transient, second_vgpr):
    signature = {
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "output_ptr": "*fp32",
        "SECOND_TRANSIENT": "constexpr",
        "SECOND_VGPR": "constexpr",
    }
    constexprs = {
        "SECOND_TRANSIENT": second_transient,
        "SECOND_VGPR": second_vgpr,
    }
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_unproven_chain_kernel,
        signature=signature,
        constexprs=constexprs,
    )
    llir = compiled.asm["llir"]
    assert "; triton_amd_scheduled_mfma\\0A" not in llir
    assert 'asm sideeffect "s_nop 3\\0Av_mfma' not in llir
    assert "@llvm.amdgcn.mfma.f32.16x16x32.bf16" in llir


@triton.jit
def _amd_scheduled_mfma_forked_chain_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 128)
    cols = tl.arange(0, 64)
    a = tlx.require_layout(
        tl.load(a_ptr + rows[:, None] * 128 + reduction[None, :]),
        dot0,
        pin=False,
    )
    b = tlx.require_layout(
        tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :]),
        dot1,
        pin=False,
    )
    a0 = tlx.extract_slice(a, [16, 32], [0, 0])
    a1 = tlx.extract_slice(a, [16, 32], [0, 32])
    a2 = tlx.extract_slice(a, [16, 32], [0, 64])
    b0 = tlx.extract_slice(b, [32, 64], [0, 0])
    b1 = tlx.extract_slice(b, [32, 64], [32, 0])
    b2 = tlx.extract_slice(b, [32, 64], [64, 0])
    zero = tlx.zeros((16, 64), tl.float32, layout=mma)
    root = tlx.amd_scheduled_mfma(
        a0,
        b0,
        zero,
        accumulator_role="persistent",
        initialize=True,
    )
    left = tlx.amd_scheduled_mfma(
        a1,
        b1,
        root,
        accumulator_role="persistent",
    )
    right = tlx.amd_scheduled_mfma(
        a2,
        b2,
        root,
        accumulator_role="persistent",
    )
    left, right = tlx.amd_mfma_commit((left, right))
    output_offsets = tlx.require_layout(
        output_ptr + rows[:, None] * 64 + cols[None, :],
        mma,
        pin=False,
    )
    tl.store(output_offsets, left)
    tl.store(output_offsets + 16 * 64, right)


def test_amd_scheduled_mfma_forked_chain_is_native_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_forked_chain_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "output_ptr": "*fp32",
        },
        constexprs={},
    )
    llir = compiled.asm["llir"]
    # All three arithmetic operations stay visible to LLVM across the fork.
    assert "; triton_amd_scheduled_mfma\\0A" not in llir
    assert len(re.findall(r"call <4 x float> @llvm\.amdgcn\.mfma\.f32\.16x16x32\.bf16\(", llir)) == 3
    assert 'asm sideeffect "s_nop 3\\0Av_mfma' not in llir
    assert "@llvm.amdgcn.mfma.f32.16x16x32.bf16" in llir
    assert llir.count('asm sideeffect "s_nop 11"') == 1


@triton.jit
def _amd_scheduled_mfma_lds_loop_kernel(a_ptr, b_ptr, output_ptr, iterations, OPERAND_ORIGIN: tl.constexpr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    a = tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :])
    b = tl.load(b_ptr + reduction[:, None] * 64 + cols[None, :])
    a_local = tlx.local_alloc((16, 32), tl.bfloat16, 1)
    b_local = tlx.local_alloc((32, 64), tl.bfloat16, 1)
    tlx.local_store(tlx.local_view(a_local, 0), a)
    tlx.local_store(tlx.local_view(b_local, 0), b)
    tl.debug_barrier()
    a = tlx.local_load(tlx.local_view(a_local, 0), layout=dot0)
    b = tlx.local_load(tlx.local_view(b_local, 0), layout=dot1)
    if OPERAND_ORIGIN == "computed":
        a = a + a
    elif OPERAND_ORIGIN == "resident":
        a = tlx.amd_register_resident(a, register_class="vgpr", registers_per_group=4)
    acc = tlx.zeros((16, 64), tl.float32, layout=mma)
    for _ in tl.range(0, iterations, num_stages=1):
        acc = tlx.amd_scheduled_mfma(
            a,
            b,
            acc,
            accumulator_role="persistent",
        )
    acc = tlx.amd_scheduled_mfma(
        a,
        b,
        acc,
        accumulator_role="persistent",
    )
    acc = tlx.amd_mfma_commit(acc)
    output_offsets = output_ptr + rows[:, None] * 64 + cols[None, :]
    output_offsets = tlx.require_layout(output_offsets, mma, pin=False)
    tl.store(output_offsets, acc)


@pytest.mark.parametrize("operand_origin", ["shared", "computed", "resident"])
def test_amd_scheduled_mfma_lds_loop_is_native_gfx950(operand_origin):
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_lds_loop_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "output_ptr": "*fp32",
            "iterations": "i32",
            "OPERAND_ORIGIN": "constexpr",
        },
        constexprs={"OPERAND_ORIGIN": operand_origin},
    )
    assert "scf.for" in compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "; triton_amd_scheduled_mfma\\0A" not in llir
    assert "@llvm.amdgcn.mfma.f32.16x16x32.bf16" in llir
    assert 'asm sideeffect "s_nop 3\\0Av_mfma' not in llir
    class_pins = re.findall(r'asm( sideeffect)? "", "=[av],0"\(', llir)
    assert class_pins
    if operand_origin == "shared":
        assert all(class_pins), "shared-load operand pins must be ordered"
    else:
        assert not all(class_pins), "computed or explicitly resident inputs must keep pure operand pins"
        # C/D placement is AGPR-only here, so any ordered empty VGPR pin
        # would incorrectly promote an A/B operand of this excluded pair.
        assert not re.search(r'asm sideeffect "", "=v,0"\(', llir)
    assert "ttg.amdg.scheduled_mfma_operand_pin" not in llir
    # CDNA4 16x16x32 has 8 passes, so its result-read drain is 8 + 3 + 1.
    assert llir.count('asm sideeffect "s_nop 11"') == 1


def test_load_helper_preserves_pinned_offset_layout_gfx950():
    physical = tlx.layout(
        shape=((16, 4, 4), (2, 2, 4)),
        stride=((4, 64, 0), (1, 2, 256)),
    )
    compiled = compile_for_gfx950(
        _pinned_load_helper_kernel,
        signature={"src": "*fp8e4nv", "dst": "*fp8e4nv"},
        constexprs={"PHYSICAL": physical},
    )

    # The helper keeps the offset pin and derives layouts for the loaded value.
    assert "tlx.release_layout" not in compiled.asm["ttir"]


def test_local_load_rematerialized_coordinates_compiles_gfx950():
    compiled = compile_for_gfx950(
        _local_load_rematerialized_coordinates_kernel,
        signature={
            "x_ptr": "*fp32",
            "output_ptr": "*fp32",
            "n_elements": "i32",
        },
        constexprs={"BLOCK_SIZE": 256},
    )
    assert "tlx.rematerialize_coordinates" in compiled.asm["ttgir"]
    assert "tlx.rematerialize_coordinates_group = 3 : i32" in compiled.asm["ttgir"]
    assert 'asm sideeffect "", "=v,0"' in compiled.asm["llir"]


def test_local_slice_runtime_offset_compiles_gfx950():
    compiled = compile_for_gfx950(
        _local_slice_runtime_offset_kernel,
        signature={"x_ptr": "*fp32", "output_ptr": "*fp32", "row": "i32"},
        constexprs={},
    )
    assert "ttg.memdesc_dynamic_subslice" in compiled.asm["ttgir"]
    assert "ttg.memdesc_dynamic_subslice" not in compiled.asm["llir"]


def test_padded_local_slice_uses_transposed_lds_read_gfx950():
    """A padded dS-style subslice should retain the CDNA4 transposed load."""
    compiled = compile_for_gfx950(
        _padded_local_slice_transposed_load_kernel,
        signature={
            "x_ptr": "*bf16",
            "rhs_ptr": "*bf16",
            "output_ptr": "*fp32",
        },
        constexprs={},
    )
    assert "ttg.memdesc_subslice" in compiled.asm["ttgir"]
    assert "ttg.memdesc_dynamic_subslice" not in compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "ds_read_b64_tr_b16" in amdgcn
    assert "ds_read_u16" not in amdgcn


@pytest.mark.parametrize(
    "mode, error",
    [
        (0, "requires at least one"),
        (1, "clamp_bounds requires add_offsets"),
        (2, "clamp_bounds and set_bounds are mutually exclusive"),
        (3, "add_offsets must have length 2"),
    ],
)
def test_update_tensor_descriptor_rejects_invalid_gfx1250(mode, error):
    with pytest.raises(CompilationError, match=error):
        compile_for_gfx1250(
            _invalid_update_tensor_descriptor_kernel,
            signature={"x_ptr": "*fp16"},
            constexprs={"MODE": mode},
        )


def test_update_tensor_descriptor_rejects_unsupported_target():
    with pytest.raises(CompilationError, match="only available on AMD TDM-capable targets"):
        compile_for_gfx950(
            _invalid_update_tensor_descriptor_kernel,
            signature={"x_ptr": "*fp16"},
            constexprs={"MODE": 4},
        )


def test_local_reshape_compiles_gfx1250(device):
    """tlx.local_reshape should lower to ttg.memdesc_reshape and compile."""
    compiled = compile_for_gfx1250(
        _local_reshape_kernel,
        signature={"input_ptr": "*fp32", "output_ptr": "*fp32"},
        constexprs={"ROWS": 8, "COLS": 8},
    )
    ttgir = compiled.asm["ttgir"]
    assert "ttg.memdesc_reshape" in ttgir, ("expected memdesc_reshape in TTGIR, got:\n" + ttgir)
    assert "amdgcn" in compiled.asm
    assert len(compiled.asm["amdgcn"]) > 0


@triton.jit
def _npot_local_reshape_kernel(ROWS: tl.constexpr, COLS: tl.constexpr):
    buffers = tlx.local_alloc((ROWS, COLS), tl.float32, 1)
    tlx.local_reshape(tlx.local_view(buffers, 0), [COLS, ROWS])


def test_npot_local_reshape_rejected_with_flag(monkeypatch):
    monkeypatch.setenv("TRITON_ALLOW_NPOT", "1")
    run_parser(_npot_local_reshape_kernel, args=(128, 32), target=SM90)
    with pytest.raises(CompilationError) as e:
        run_parser(_npot_local_reshape_kernel, args=(96, 32), target=SM90)
    assert "NPOT reshape is not yet supported" in str(e.value.__cause__)


@pytest.mark.parametrize("tiles_per_warp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_dot_scaled_tiles_per_warp_attr_gfx1250(tiles_per_warp):
    compiled = _compile_dot_scaled_tiles_per_warp(tiles_per_warp)
    m_tiles, n_tiles = tiles_per_warp
    assert f"amdg.wmma_tiles_per_warp = array<i32: {m_tiles}, {n_tiles}>" in compiled.asm["ttir"]
    # WMMA encodes tiles-per-warp in the CTA layout's register bases, not as
    # a separate tilesPerWarp field. Check that lowering used the requested hint.
    expected_cta_layout = {
        (1, 1): "ctaLayout = {warp =",
        (2, 1): "ctaLayout = {register = [[1, 0]], warp =",
        (1, 2): "ctaLayout = {register = [[0, 1]], warp =",
        (2, 2): "ctaLayout = {register = [[0, 1], [1, 0]], warp =",
    }[tiles_per_warp]
    wmma_encodings = [line for line in compiled.asm["ttgir"].splitlines() if " = #ttg.amd_wmma<" in line]
    assert wmma_encodings, compiled.asm["ttgir"]
    assert all(expected_cta_layout in encoding for encoding in wmma_encodings), wmma_encodings


@pytest.mark.parametrize(
    "tiles_per_warp, error",
    [
        ((1, ), "tiles_per_warp requires 2 entries"),
        ((0, 1), "tiles_per_warp entries must be positive"),
        ((3, 1), "tiles_per_warp entries must be powers of two"),
    ],
)
def test_dot_scaled_tiles_per_warp_rejects_invalid_gfx1250(tiles_per_warp, error):
    with pytest.raises(CompilationError, match=error):
        _compile_dot_scaled_tiles_per_warp(tiles_per_warp)


def test_require_amd_wmma_layout_compiles_gfx1250():
    compiled = compile_for_gfx1250(
        _require_amd_wmma_layout_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={"BLOCK": 256},
    )
    assert "#ttg.amd_wmma" in compiled.asm["ttgir"]


def test_mxgemm_tdm_pipelined_compiles_gfx1250(device):
    """The mxfp GEMM tutorial kernel should lower to TDM + dot_scaled + WMMA."""
    compiled = compile_for_gfx1250(
        _gfx1250_mxfp.mxgemm_tdm_pipelined_kernel,
        signature={
            "a_ptr": "*fp8e5",
            "b_ptr": "*fp8e5",
            "c_ptr": "*fp32",
            "a_scale": "*i8",
            "b_scale": "*i8",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "stride_am": "i64",
            "stride_ak": "i64",
            "stride_bk": "i64",
            "stride_bn": "i64",
            "stride_cm": "i64",
            "stride_cn": "i64",
            "stride_scale": "i64",
            "stride_b_scale": "i64",
        },
        constexprs={
            "DTYPE_A": "e5m2",
            "DTYPE_B": "e5m2",
            "SCALE_BLOCK": 32,
            "BLOCK_M": 128,
            "BLOCK_N": 128,
            "BLOCK_K": 128,
            "GROUP_SIZE_M": 8,
            "TRANSPOSE_B": True,
            "NUM_BUFFERS": 2,
            "SCALE_PRESHUFFLE": True,
            "WITH_A_SCALE": True,
            "SCHEDULE": "baseline",
            "TDM_FUSION": "none",
            "L2_PREFETCH_DISTANCE": -1,
            "TDM_SPLIT": False,
            "TILES_PER_WARP": (1, 2),
            "W4A4_LEAN": False,
            "EPILOGUE": "store",
        },
    )
    ttgir = compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "amdg.async_tdm_copy_global_to_local" in ttgir
    assert "tt.dot_scaled" in ttgir
    assert "amdg.wmma_tiles_per_warp = array<i32: 1, 2>" in compiled.asm["ttir"]
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn
    assert "wmma" in amdgcn


def test_tlx_gfx9_gemm_bench_parses_shapes_and_defaults():
    bench = _load_tlx_gfx9_gemm_bench_module()

    assert not hasattr(bench, "DEVICE")
    assert set(bench.VERSION_MAP) == set(range(10))
    assert set(bench.PROVIDER_LABELS) == {"rocblas", "tlx"}
    assert bench.provider_defaults(9) == ["rocblas", "tlx"]
    assert bench.provider_defaults(0) == ["rocblas", "tlx"]
    assert bench.parse_shape("128x256x64") == (128, 256, 64)
    assert bench.parse_shape("128,256,64") == (128, 256, 64)
    with pytest.raises(Exception, match="shape dimensions must be positive"):
        bench.parse_shape("128x0x64")
    with pytest.raises(Exception, match="shape must be MxNxK"):
        bench.parse_shape("128x256")
    bench.validate_shape_for_providers((256, 256, 64), 0, ["tlx"])
    bench.validate_shape_for_providers((128, 128, 64), 9, ["rocblas"])
    with pytest.raises(Exception, match="M to be a multiple of 256"):
        bench.validate_shape_for_providers((128, 256, 64), 9, ["tlx"])
    with pytest.raises(Exception, match="N to be a multiple of 256"):
        bench.validate_shape_for_providers((256, 128, 64), 9, ["tlx"])
    with pytest.raises(Exception, match="K to be a multiple of 64"):
        bench.validate_shape_for_providers((256, 256, 96), 2, ["tlx"])
    with pytest.raises(Exception, match="prefetch two 64-wide K tiles"):
        bench.validate_shape_for_providers((256, 256, 64), 9, ["tlx"])
    bench.validate_shape_for_providers((256, 256, 128), 9, ["tlx"])


def _compile_tlx_gfx9_gemm_v7(**options):
    from triton.language.extra.tlx.tutorials.gfx9_gemm.a16w16.v7_slice.matmul_kernel import v7_slice

    src = ASTSource(
        fn=v7_slice,
        signature={
            "a_ptr": "*fp16",
            "b_ptr": "*fp16",
            "c_ptr": "*fp16",
            "M": "i32",
            "N": "i32",
        },
        # K-contiguous A and B and a row-major C, as the benchmark launches it.
        # The direct-to-LDS loads need the strides' contiguity and alignment,
        # which the JIT gets from specializing the launch arguments.
        constexprs={
            "K": 512,
            "stride_am": 512,
            "stride_ak": 1,
            "stride_bk": 1,
            "stride_bn": 512,
            "stride_cm": 256,
            "stride_cn": 1,
            "BLOCK_M": 256,
            "BLOCK_N": 256,
            "BLOCK_K": 64,
        },
        # Runtime JIT launches attach the base-pointer alignment and range
        # automatically; ASTSource compile-only signatures do not.
        attrs={(i, ): [("tt.divisibility", 16), ("tt.pointer_range", 32)]
               for i in range(3)},
    )
    return triton_compile(src, target=GFX950, options={
        "num_warps": 4,
        "num_stages": 1,
        "matrix_instr_nonkdim": 16,
        **options,
    })


def test_tlx_gfx9_gemm_v7_keeps_pins_and_lds_layout_gfx950():
    """The 4-wave v7 keeps its accumulator pins and explicit LDS layout through codegen."""
    compiled = _compile_tlx_gfx9_gemm_v7()
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count('amdg.cd_regclass = "a"') == 8
    # A-tile LDS bases: the row-128 bit comes last.
    assert "[1, 0], [2, 0], [4, 0], [8, 0], [128, 0]], block = []" in ttgir
    assert 'asm "", "=a,0"' in compiled.asm["llir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "v_mfma_f32_16x16x32_f16" in amdgcn
    assert "ds_read_b128" in amdgcn


def test_tlx_gfx9_gemm_v7_scheduled_keeps_pins_gfx950():
    """Under the MFMA scheduler every accumulator pin travels with its MFMA, and the loop is fenced."""
    unscheduled = _compile_tlx_gfx9_gemm_v7()
    scheduled = _compile_tlx_gfx9_gemm_v7(schedule_hint="mfma-schedule")
    pins = unscheduled.asm["llir"].count('asm "", "=a,0"')
    assert pins > 0
    assert scheduled.asm["llir"].count('asm "", "=a,0"') == pins
    assert "llvm.amdgcn.sched.barrier" not in unscheduled.asm["llir"]
    assert "llvm.amdgcn.sched.barrier" in scheduled.asm["llir"]
    assert "sched_barrier" in scheduled.asm["amdgcn"]


def test_tlx_gfx9_gemm_bench_input_modes_are_deterministic():
    bench = _load_tlx_gfx9_gemm_bench_module("_tlx_amd_test_gfx9_bench_inputs")
    inter_wave = _load_tlx_gfx9_inter_wave_bench_module("_tlx_amd_test_gfx9_inter_wave_bench_inputs")
    assert inter_wave.INPUT_MODES == bench.INPUT_MODES
    normal_seed_zero = None

    for input_mode in bench.INPUT_MODES:
        a, b = bench.make_inputs(
            2,
            4,
            8,
            torch.device("cpu"),
            "transposed",
            input_mode=input_mode,
            seed=0,
        )
        repeat_a, repeat_b = bench.make_inputs(
            2,
            4,
            8,
            torch.device("cpu"),
            "transposed",
            input_mode=input_mode,
            seed=0,
        )
        torch.testing.assert_close(a, repeat_a)
        torch.testing.assert_close(b, repeat_b)
        inter_wave_a, inter_wave_b = inter_wave.make_inputs(
            2,
            4,
            8,
            torch.device("cpu"),
            "transposed",
            input_mode=input_mode,
            seed=0,
        )
        torch.testing.assert_close(inter_wave_a, a)
        torch.testing.assert_close(inter_wave_b, b)
        assert b.shape == (8, 4)
        assert b.stride() == (1, 8)
        if input_mode == "normal":
            normal_seed_zero = a

    normal_a, _ = bench.make_inputs(2, 4, 8, "cpu", "transposed", input_mode="normal", seed=1)
    assert not torch.equal(normal_seed_zero, normal_a)


def test_tlx_gfx9_gemm_bench_reproduces_hipblaslt_rand_int_inputs():
    bench = _load_tlx_gfx9_gemm_bench_module("_tlx_amd_test_gfx9_bench_rand_int")

    a, b = bench.make_inputs(
        2,
        4,
        8,
        torch.device("cpu"),
        "transposed",
        input_mode="rand-int",
        seed=0,
    )

    expected_a = torch.tensor(
        [
            [-2, -2, 0, 0, 1, 0, 1, 2],
            [-1, -2, 0, -1, -2, -2, 0, -1],
        ],
        dtype=torch.float16,
    )
    expected_b_storage = torch.tensor(
        [
            [2, -2, 0, 0, -1, 0, -1, 2],
            [-1, 2, 0, 1, -2, 2, 0, 1],
            [2, 0, -2, -1, 1, 2, 0, 2],
            [2, -1, -1, 1, 2, 2, 1, 2],
        ],
        dtype=torch.float16,
    )
    torch.testing.assert_close(a, expected_a)
    torch.testing.assert_close(b.T, expected_b_storage)


def test_tlx_gfx9_gemm_bench_launch_reuses_output():
    bench = _load_tlx_gfx9_gemm_bench_module("_tlx_amd_test_gfx9_bench_output")
    call = {}

    class FakeKernel:

        def __getitem__(self, grid):
            call["grid"] = grid

            def launch(*args, **kwargs):
                call["args"] = args
                call["kwargs"] = kwargs

            return launch

    module = SimpleNamespace(v9_beyond_hotloop=FakeKernel())
    a = torch.empty((256, 128), dtype=torch.float16)
    b = torch.empty((128, 256), dtype=torch.float16)
    out = torch.empty((256, 256), dtype=torch.float16)

    result = bench.launch_tutorial_matmul(module, "v9_beyond_hotloop", a, b, out=out)

    assert result is out
    assert call["args"][2] is out
    assert call["grid"] == (1, )


def test_tlx_gfx9_gemm_bench_batched_timing_uses_one_event_span_per_repeat():
    bench = _load_tlx_gfx9_gemm_bench_module("_tlx_amd_test_gfx9_bench_timing")
    state = {"launches": 0, "synchronizes": 0, "events": 0}

    class FakeEvent:

        def __init__(self):
            self.launch = None

        def record(self):
            self.launch = state["launches"]

        def elapsed_time(self, other):
            return (other.launch - self.launch) * 0.25

    class FakeDeviceInterface:

        def Event(self, *, enable_timing):
            assert enable_timing
            state["events"] += 1
            return FakeEvent()

        def synchronize(self):
            state["synchronizes"] += 1

    def launch():
        state["launches"] += 1

    ms = bench.do_bench_batched(
        launch,
        warmup_launches=2,
        timed_launches=4,
        repeats=3,
        device_interface=FakeDeviceInterface(),
    )

    assert ms == 0.25
    assert state == {"launches": 18, "synchronizes": 6, "events": 6}


def test_tlx_gfx9_gemm_bench_triton_timing_reports_median(monkeypatch):
    bench = _load_tlx_gfx9_gemm_bench_module("_tlx_amd_test_gfx9_bench_median")
    call = {}

    def do_bench(fn, **kwargs):
        call["fn"] = fn
        call["kwargs"] = kwargs
        return 0.75

    monkeypatch.setattr(bench.triton.testing, "do_bench", do_bench)
    fn = lambda: None
    ms = bench.measure_provider(
        SimpleNamespace(timing_mode="triton", warmup=13, rep=29),
        fn,
    )

    assert ms == 0.75
    assert call == {
        "fn": fn,
        "kwargs": {"warmup": 13, "rep": 29, "return_mode": "median"},
    }


def test_tlx_gfx9_gemm_bench_loads_modules_without_import_leaks():
    bench = _load_tlx_gfx9_gemm_bench_module("_tlx_amd_test_gfx9_bench_imports")
    before_path = list(sys.path)

    module = bench.load_matmul_module("v0_naive", "test")

    assert hasattr(module, "matmul")
    assert list(sys.path) == before_path
    assert module.__name__ not in sys.modules


def test_amd_sched_barrier_compiles_gfx950():
    compiled = compile_for_gfx950(
        _amd_sched_barrier_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 64},
    )
    assert "llvm.amdgcn.sched.barrier" in compiled.asm["llir"]


def test_amd_iglp_opt_compiles_gfx950():
    compiled = compile_for_gfx950(
        _amd_iglp_opt_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "VARIANT": "constexpr"},
        constexprs={"VARIANT": 3},
    )
    calls = re.findall(r"call void @llvm\.amdgcn\.iglp\.opt\(i32 3\)", compiled.asm["llir"])
    assert len(calls) == 1


@pytest.mark.parametrize("variant", [False, 3.0, "3", -1, 4, 1 << 32])
def test_amd_iglp_opt_rejects_invalid_variant(variant):
    # Exercise frontend validation even when a string and integer constant
    # have the same textual ASTSource cache key.
    with triton.knobs.compilation.scope():
        triton.knobs.compilation.always_compile = True
        with pytest.raises(CompilationError, match="variant must be"):
            compile_for_gfx950(
                _amd_iglp_opt_kernel,
                signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "VARIANT": "constexpr"},
                constexprs={"VARIANT": variant},
            )


def test_amd_iglp_opt_rejects_runtime_variant():
    with pytest.raises(CompilationError, match="variant must be a constexpr integer"):
        compile_for_gfx950(_amd_iglp_opt_dynamic_kernel, signature={"variant": "i32"}, constexprs={})


def test_amd_iglp_opt_rejects_cuda_backend():
    with pytest.raises(CompilationError, match="only supported on AMD"):
        compile_for_target(
            _amd_iglp_opt_kernel,
            signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "VARIANT": "constexpr"},
            constexprs={"VARIANT": 3},
            target=GPUTarget("cuda", 90, 32),
        )


def test_d64_causal_stat_conventions_are_equivalent():
    generator = torch.Generator(device="cpu")
    generator.manual_seed(101)
    q = torch.randn((3, 4), generator=generator)
    k = torch.randn((5, 4), generator=generator)
    v = torch.randn((5, 4), generator=generator)
    o = torch.randn((3, 4), generator=generator)
    do = torch.randn((3, 4), generator=generator)
    lse = torch.randn((3, ), generator=generator)
    sm_scale = 0.5

    delta_mha, lse_mha = _d64_causal_stat_values(o, do, lse, sm_scale, _D64_MHA_POSITIVE)
    delta_gqa, lse_gqa = _d64_causal_stat_values(o, do, lse, sm_scale, _D64_GQA_SIGNED)

    expected_delta = torch.sum(o * do, dim=-1)
    expected_lse = -lse * math.log2(math.e)
    torch.testing.assert_close(delta_mha, expected_delta)
    torch.testing.assert_close(delta_gqa, -expected_delta)
    assert lse_mha is None
    torch.testing.assert_close(lse_gqa, expected_lse)

    scores = q @ k.mT
    p_mha = torch.exp2((scores * sm_scale - lse[..., None]) * math.log2(math.e))
    p_gqa = torch.exp2(scores * (sm_scale * math.log2(math.e)) + lse_gqa[..., None])
    ds_mha = p_mha * (do @ v.mT - delta_mha[..., None])
    ds_gqa = p_gqa * (do @ v.mT + delta_gqa[..., None])
    torch.testing.assert_close(p_mha, p_gqa)
    torch.testing.assert_close(ds_mha, ds_gqa)

    with pytest.raises(ValueError, match=r"^unknown D64 stat mode 2$"):
        _d64_causal_stat_values(o, do, lse, sm_scale, 2)


@pytest.mark.parametrize(
    "invalid_scale",
    [
        pytest.param(0.0, id="zero"),
        pytest.param(float("inf"), id="infinite"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(10**10000, id="overflowing-integer"),
    ],
)
def test_d64_scale_validation_and_scheduled_fallback(invalid_scale):
    with pytest.raises(ValueError, match=r"^D64 sm_scale must be finite and nonzero$"):
        _validate_d64_sm_scale(invalid_scale)

    shape = (4, 64, 4096, 64)
    dispatch = _select_d64_dispatch(
        shape,
        shape,
        True,
        arch="gfx950",
        cu_count=256,
        sm_scale=invalid_scale,
        bases_aligned_16=True,
    )
    assert dispatch.family == "causal_m192"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param(
            (4, 64, 8, 8192, 8192, 192, 256, True),
            (
                _D64DQLaunch(42, False, 0, 42, 3, 0),
                _D64DQLaunch(1, False, 42, 1, 2, 192),
            ),
            id="peeled-tail",
        ),
        pytest.param(
            (4, 64, 8, 4096, 4096, 192, 256, True),
            (_D64DQLaunch(22, True, 0, 0, 3, 0), ),
            id="single-launch",
        ),
        pytest.param(
            (4, 64, 8, 8192, 8192, 192, 256, False),
            (_D64DQLaunch(43, False, 0, 0, 3, 0), ),
            id="no-host-tail-skip",
        ),
    ],
)
def test_d64_causal_dq_launch_plan(args, expected):
    assert _d64_dq_launch_plan(*args) == expected


@pytest.mark.parametrize(
    ("owner_start", "owner_rows", "sq", "skv", "block_n", "expected"),
    [
        (0, 192, 4096, 4096, 32, 6),
        (192, 192, 4096, 4096, 32, 12),
        (0, 192, 4096, 16384, 64, 195),
        (3840, 192, 4096, 4096, 32, 126),
    ],
)
def test_d64_causal_dq_compact_key_frontier(owner_start, owner_rows, sq, skv, block_n, expected):
    assert _d64_causal_dq_key_blocks(owner_start, owner_rows, sq, skv, block_n) == expected


@pytest.mark.parametrize(
    ("key_start", "sq", "skv", "block_m", "expected"),
    [
        (0, 4096, 4096, 64, 0),
        (256, 4096, 4096, 64, 4),
        (12288, 4096, 16384, 64, 0),
        (16320, 4096, 16384, 64, 63),
    ],
)
def test_d64_causal_dkdv_compact_query_frontier(key_start, sq, skv, block_m, expected):
    assert _d64_causal_dkdv_first_query_block(key_start, sq, skv, block_m) == expected


def test_d64_workspace_shapes():
    q = torch.empty((2, 32, 4096, 64), device="meta", dtype=torch.bfloat16)
    k_mha = torch.empty((2, 32, 4096, 64), device="meta", dtype=torch.bfloat16)
    k_gqa = torch.empty((2, 4, 4096, 64), device="meta", dtype=torch.bfloat16)

    lse_term, causal_dk, causal_dv = _allocate_bwd_d64_causal_gqa8_workspaces(q, k_gqa)
    assert lse_term.shape == (2, 32, 4096) and lse_term.dtype is torch.float32
    assert causal_dk.shape == causal_dv.shape == (2, 4, 4, 4096, 64)
    assert causal_dk.dtype is causal_dv.dtype is torch.bfloat16

    mha_dispatch = _D64Dispatch("noncausal_fused_n256", 32, 256, 1)
    gqa_dispatch = _D64Dispatch("noncausal_fused_n256", 32, 256, 8)
    mha_acc, mha_dk, mha_dv = _allocate_bwd_d64_fused_workspaces(q, k_mha, mha_dispatch)
    gqa_acc, gqa_dk, gqa_dv = _allocate_bwd_d64_fused_workspaces(q, k_gqa, gqa_dispatch)
    assert mha_acc.shape == gqa_acc.shape == q.shape
    assert mha_acc.dtype is gqa_acc.dtype is torch.float32
    assert mha_dk is mha_dv is None
    assert gqa_dk.shape == gqa_dv.shape == (2, 4, 8, 4096, 64)
    assert gqa_dk.dtype is gqa_dv.dtype is torch.bfloat16


def test_d64_direct_launch_uses_dispatch_ownership(monkeypatch):

    class LaunchRecorder:

        def __init__(self):
            self.calls = []

        def __getitem__(self, grid):

            def record(*args, **kwargs):
                self.calls.append((grid, args, kwargs))

            return record

    dq_launch = LaunchRecorder()
    dkdv_launch = LaunchRecorder()
    reduce_launch = LaunchRecorder()
    monkeypatch.setitem(vars(amd_fa_bwd), "_attn_bwd_dq_d64_direct_kernel", dq_launch)
    monkeypatch.setitem(vars(amd_fa_bwd), "_attn_bwd_dkdv_d64_direct_kernel", dkdv_launch)
    monkeypatch.setitem(vars(amd_fa_bwd), "_attn_bwd_dkdv_d64_reduce_kernel", reduce_launch)

    q_shape = (4, 48, 4096, 64)
    k_shape = (4, 6, 16384, 64)
    q = torch.empty(q_shape, device="meta", dtype=torch.bfloat16)
    k = torch.empty(k_shape, device="meta", dtype=torch.bfloat16)
    dispatch = _select_d64_dispatch(q_shape, k_shape, True)
    _run_bwd_d64_direct(q, k, k, q, object(), object(), q, k, k, 0.125, True, dispatch)

    assert len(dq_launch.calls) == 1
    dq_grid, _args, dq_kwargs = dq_launch.calls[0]
    assert dq_grid == (triton.cdiv(q_shape[2], 192), q_shape[1], q_shape[0])
    assert (dq_kwargs["OWNER_ROWS"], dq_kwargs["BLOCK_N"]) == (192, 64)

    assert len(dkdv_launch.calls) == 1
    dkdv_grid, _args, dkdv_kwargs = dkdv_launch.calls[0]
    assert dkdv_grid == (triton.cdiv(k_shape[2], 64), k_shape[1] * 4, k_shape[0])
    assert (dkdv_kwargs["KV_SPLITS"], dkdv_kwargs["BLOCK_N"]) == (4, 64)
    assert len(reduce_launch.calls) == 1


def test_varlen_d128_address_space_requires_i32_offsets():
    max_bf16_tokens = 2**23
    max_fp32_tokens = 2**22

    amd_fa_varlen_bwd._validate_i32_buffer_offsets(
        total_q=max_bf16_tokens - 15,
        total_kv=max_bf16_tokens,
        batch=1,
        max_q=max_bf16_tokens,
        q_heads=1,
        kv_heads=1,
        dq_atomic_fp32=False,
    )

    with pytest.raises(ValueError, match="KV tensor size exceeds the signed 32-bit byte-offset range"):
        amd_fa_varlen_bwd._validate_i32_buffer_offsets(
            total_q=1,
            total_kv=max_bf16_tokens + 1,
            batch=1,
            max_q=1,
            q_heads=1,
            kv_heads=1,
            dq_atomic_fp32=False,
        )
    with pytest.raises(ValueError, match="Q tensor size exceeds the signed 32-bit byte-offset range"):
        amd_fa_varlen_bwd._validate_i32_buffer_offsets(
            total_q=1,
            total_kv=1,
            batch=1,
            max_q=max_bf16_tokens // 3 + 1,
            q_heads=3,
            kv_heads=1,
            dq_atomic_fp32=False,
        )
    with pytest.raises(ValueError, match="padded dQ size exceeds the signed 32-bit byte-offset range"):
        amd_fa_varlen_bwd._validate_i32_buffer_offsets(
            total_q=max_bf16_tokens - 14,
            total_kv=1,
            batch=1,
            max_q=1,
            q_heads=1,
            kv_heads=1,
            dq_atomic_fp32=False,
        )

    # FP32 dQ scratch reaches the same signed byte-offset limit at half as
    # many elements as the BF16 path.
    amd_fa_varlen_bwd._validate_i32_buffer_offsets(
        total_q=max_fp32_tokens - 15,
        total_kv=1,
        batch=1,
        max_q=1,
        q_heads=1,
        kv_heads=1,
        dq_atomic_fp32=True,
    )
    with pytest.raises(ValueError, match="padded dQ size exceeds the signed 32-bit byte-offset range"):
        amd_fa_varlen_bwd._validate_i32_buffer_offsets(
            total_q=max_fp32_tokens - 14,
            total_kv=1,
            batch=1,
            max_q=1,
            q_heads=1,
            kv_heads=1,
            dq_atomic_fp32=True,
        )
    amd_fa_varlen_bwd._validate_i32_buffer_offsets(
        total_q=max_fp32_tokens - 31,
        total_kv=1,
        batch=1,
        max_q=1,
        q_heads=1,
        kv_heads=1,
        dq_atomic_fp32=True,
        dq_pad_rows=32,
    )
    with pytest.raises(ValueError, match="padded dQ size exceeds the signed 32-bit byte-offset range"):
        amd_fa_varlen_bwd._validate_i32_buffer_offsets(
            total_q=max_fp32_tokens - 30,
            total_kv=1,
            batch=1,
            max_q=1,
            q_heads=1,
            kv_heads=1,
            dq_atomic_fp32=True,
            dq_pad_rows=32,
        )


@triton.jit
def _async_load_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    buffers = tlx.local_alloc((BLOCK_SIZE, ), tl.float32, 2)

    buf0 = tlx.local_view(buffers, 0)
    buf1 = tlx.local_view(buffers, 1)
    tok_x = tlx.async_load(x_ptr + offs, buf0, mask=mask)
    tok_y = tlx.async_load(y_ptr + offs, buf1, mask=mask)
    tlx.async_load_commit_group([tok_x, tok_y])
    tlx.async_load_wait_group(0)

    x = tlx.local_load(buf0)
    y = tlx.local_load(buf1)
    tl.store(output_ptr + offs, x + y, mask=mask)


@triton.jit
def _async_load_gather_transpose_kernel(v_ptr, output_ptr):
    n = tl.arange(0, 128)
    d = tl.arange(0, 64)
    n_u32 = n.to(tl.uint32)
    page = (n_u32 // 64).to(tl.int32)
    token_u32 = n_u32 % 64
    token_group = (token_u32 // 8).to(tl.int32)
    token_in_group = (token_u32 % 8).to(tl.int32)
    ptrs = (v_ptr + page[:, None] * 4096 + token_group[:, None] * 512 + d[None, :] * 8 + token_in_group[:, None])

    buffers = tlx.local_alloc((128, 64), tl.bfloat16, 2)
    view = tlx.local_view(buffers, 0)
    token = tlx.async_load(ptrs, view)
    tlx.async_load_commit_group([token])
    tlx.async_load_wait_group(0)
    value = tlx.local_load(view)
    tl.store(output_ptr + n[:, None] * 64 + d[None, :], value)


@triton.jit
def _local_load_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    RELAXED: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    buf = tlx.local_alloc((BLOCK_SIZE, ), tl.float32, 1)
    buf0 = tlx.local_view(buf, 0)
    tok = tlx.async_load(x_ptr + offs, buf0, mask=mask)
    tlx.async_load_commit_group([tok])
    tlx.async_load_wait_group(0)

    x = tlx.local_load(buf0, layout=LAYOUT, relaxed=RELAXED)
    tl.store(output_ptr + offs, x, mask=mask)


@triton.jit
def _local_load_with_token_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    buf = tlx.local_alloc((BLOCK_SIZE, ), tl.float32, 1)
    buf0 = tlx.local_view(buf, 0)
    tok = tlx.async_load(x_ptr + offs, buf0, mask=mask)
    tlx.async_load_commit_group([tok])
    wait_tok = tlx.async_load_wait_group(0)

    x = tlx.local_load(buf0, token=wait_tok)
    tl.store(output_ptr + offs, x, mask=mask)


@triton.jit
def _token_in_loop_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NUM_ITERS: tl.constexpr,
):
    """async_token from async_load_commit_group is live when tl.range is
    entered. If async_token._flatten_ir is broken, the code generator
    crashes with NotImplementedError when collecting carries."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    buf = tlx.local_alloc((BLOCK_SIZE, ), tl.float32, 1)
    buf0 = tlx.local_view(buf, 0)

    tok = tlx.async_load(x_ptr + offs, buf0, mask=mask)
    tlx.async_load_commit_group([tok])

    acc = tl.zeros((BLOCK_SIZE, ), dtype=tl.float32)

    # tok is in scope here -- that's what we're testing.
    for i in tl.range(0, NUM_ITERS, num_stages=1):
        tlx.async_load_wait_group(0)
        x = tlx.local_load(buf0)
        acc += x

    tl.store(output_ptr + offs, acc, mask=mask)


@triton.jit
def _loop_carried_dot_layout_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_ITERS: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * (BLOCK_K * K_ITERS) + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * BLOCK_N + offs_n[None, :]

    a_buffers = tlx.local_alloc((BLOCK_M, BLOCK_K), tl.float16, 2)
    b_buffers = tlx.local_alloc((BLOCK_K, BLOCK_N), tl.float16, 2)

    a_buf = tlx.local_view(a_buffers, 0)
    b_buf = tlx.local_view(b_buffers, 0)
    tlx.local_store(a_buf, tl.load(a_ptrs))
    tlx.local_store(b_buf, tl.load(b_ptrs))

    a_reg = tlx.local_load(a_buf)
    b_reg = tlx.local_load(b_buf)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in tl.range(0, K_ITERS - 1, num_stages=1):
        acc = tl.dot(a_reg, b_reg, acc)
        next_slot = (k + 1) % 2
        next_a = tlx.local_view(a_buffers, next_slot)
        next_b = tlx.local_view(b_buffers, next_slot)
        tlx.local_store(next_a, tl.load(a_ptrs + (k + 1) * BLOCK_K))
        tlx.local_store(next_b, tl.load(b_ptrs + (k + 1) * BLOCK_K * BLOCK_N))
        a_reg = tlx.local_load(next_a)
        b_reg = tlx.local_load(next_b)

    acc = tl.dot(a_reg, b_reg, acc)
    c_ptrs = c_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :]
    tl.store(c_ptrs, acc)


@triton.jit
def _async_amd_desc_load_kernel(
    x_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    CACHE: tl.constexpr = "",
):
    desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    buf = tlx.local_alloc((M, N), tl.float16, 1)
    buf0 = tlx.local_view(buf, 0)
    tlx.async_amd_descriptor_load(desc, buf0, [0, 0], cache_modifier=CACHE)
    tlx.async_amd_descriptor_wait(pendings=0)
    x = tlx.local_load(buf0)
    tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)


@triton.jit
def _async_amd_desc_load_fused_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(a_ptr, [M, N], [N, 1], [M, N])
    b_desc = tl.make_tensor_descriptor(b_ptr, [M, N], [N, 1], [M, N])
    a_buf = tlx.local_alloc((M, N), tl.float16, 1)
    b_buf = tlx.local_alloc((M, N), tl.float16, 1)
    a_smem = tlx.local_view(a_buf, 0)
    b_smem = tlx.local_view(b_buf, 0)
    a_desc = tlx.update_tensor_descriptor(a_desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
    b_desc = tlx.update_tensor_descriptor(b_desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
    token = tlx.async_amd_descriptor_load_fused([
        (a_desc, a_smem, 0b0011),
        (b_desc, b_smem, 0b1100),
    ])
    tlx.async_amd_descriptor_wait(tokens=[token])
    result = tlx.local_load(a_smem) + tlx.local_load(b_smem)
    offsets = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
    tl.store(output_ptr + offsets, result)


@triton.jit
def _async_amd_desc_load_with_token_kernel(
    x_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    buf = tlx.local_alloc((M, N), tl.float16, 1)
    buf0 = tlx.local_view(buf, 0)
    tok = tlx.async_amd_descriptor_load(desc, buf0, [0, 0])
    tlx.async_amd_descriptor_wait(tokens=[tok])
    x = tlx.local_load(buf0)
    tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)


@triton.jit
def _async_amd_desc_load_pred_kernel(
    x_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    buf = tlx.local_alloc((M, N), tl.float16, 1)
    buf0 = tlx.local_view(buf, 0)
    pred = tl.program_id(0) == 0
    tlx.async_amd_descriptor_load(desc, buf0, [0, 0], pred=pred)
    tlx.async_amd_descriptor_wait(pendings=0)
    x = tlx.local_load(buf0)
    tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)


@triton.jit
def _async_amd_desc_store_kernel(
    x_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc_in = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    desc_out = tl.make_tensor_descriptor(y_ptr, [M, N], [N, 1], [M, N])
    # Separate buffers for load vs store — they get different encodings
    # (padded for load, swizzled for store) and can't share a buffer
    # until alignTDMDescriptorEncodings is ported.
    load_buf = tlx.local_alloc((M, N), tl.float16, 1)
    store_buf = tlx.local_alloc((M, N), tl.float16, 1)
    load_view = tlx.local_view(load_buf, 0)
    store_view = tlx.local_view(store_buf, 0)
    tlx.async_amd_descriptor_load(desc_in, load_view, [0, 0])
    tlx.async_amd_descriptor_wait(pendings=0)
    data = tlx.local_load(load_view)
    tlx.local_store(store_view, data)
    tlx.async_amd_descriptor_store(desc_out, store_view, [0, 0])
    tlx.async_amd_descriptor_wait(pendings=0)


@triton.jit
def _update_tensor_descriptor_store_kernel(
    x_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc_in = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    desc_out = tl.make_tensor_descriptor(y_ptr, [M, N], [N, 1], [M, N])
    load_buf = tlx.local_alloc((M, N), tl.float16, 1)
    store_buf = tlx.local_alloc((M, N), tl.float16, 1)
    load_view = tlx.local_view(load_buf, 0)
    store_view = tlx.local_view(store_buf, 0)

    pred = tl.program_id(0) == 0
    desc_in = tlx.update_tensor_descriptor(desc_in, set_bounds=[M, N], pred=pred)
    offset_m = desc_in.shape[0] - M
    offset_n = (desc_in.strides[1] - 1).to(tl.int32)
    desc_in = tlx.update_tensor_descriptor(desc_in, add_offsets=[offset_m, offset_n])
    tlx.async_amd_descriptor_load(desc_in, load_view)
    tlx.async_amd_descriptor_wait(0)
    tlx.local_store(store_view, tlx.local_load(load_view))

    desc_out = tlx.update_tensor_descriptor(desc_out, add_offsets=[0, 0], clamp_bounds=True)
    tlx.async_amd_descriptor_store(desc_out, store_view)
    tlx.async_amd_descriptor_wait(0)


@triton.jit
def _amd_desc_prefetch_kernel(
    x_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    tlx.amd_descriptor_prefetch_tensor(desc, [0, 0])
    buf = tlx.local_alloc((M, N), tl.float16, 1)
    buf0 = tlx.local_view(buf, 0)
    tlx.async_amd_descriptor_load(desc, buf0, [0, 0])
    tlx.async_amd_descriptor_wait(pendings=0)
    x = tlx.local_load(buf0)
    tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)


@triton.jit
def _amd_desc_prefetch_speculative_kernel(
    x_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
    pred = tl.program_id(0) == 0
    tlx.amd_descriptor_prefetch_tensor(desc, [0, 0], pred=pred, speculative=True)
    # A TDM load on the same descriptor so it gets a valid encoding
    # during lowering (prefetch alone doesn't assign one).
    buf = tlx.local_alloc((M, N), tl.float16, 1)
    buf0 = tlx.local_view(buf, 0)
    tlx.async_amd_descriptor_load(desc, buf0, [0, 0])
    tlx.async_amd_descriptor_wait(pendings=0)
    x = tlx.local_load(buf0)
    tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)


@triton.jit
def _pinned_tdm_memdesc_view_kernel(
    input_ptr,
    output_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    VIEW: tl.constexpr,
):
    smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(N, 128 // 16)], [M, N])
    desc = tl.make_tensor_descriptor(input_ptr, [M, N], [N, 1], [M, N])
    buffers = tlx.local_alloc((M, N), tl.float16, 1, layout=smem_layout)
    full = tlx.local_view(buffers, 0)

    token = tlx.async_amd_descriptor_load(desc, full, [0, 0])
    tlx.async_amd_descriptor_wait(tokens=[token])

    if VIEW == 0:
        view = tlx.local_slice(full, [0, 32], [M, 32])
        rows = tl.arange(0, M)
        cols = tl.arange(0, 32)
        width: tl.constexpr = 32
    else:
        view = tlx.local_reshape(full, [N, M])
        rows = tl.arange(0, N)
        cols = tl.arange(0, M)
        width: tl.constexpr = M

    values = tlx.local_load(view)
    tl.store(output_ptr + rows[:, None] * width + cols[None, :], values)


@triton.jit
def _assume_uniform_ptr_kernel(ptr_array, out_ptr, BLOCK: tl.constexpr):
    # A pointer loaded from memory is not provably uniform, so the backend would
    # otherwise waterfall every buffer access built on it.
    base = tl.load(ptr_array).to(tl.pointer_type(tl.float32))
    base = tlx.assume_uniform(base)
    offs = tl.arange(0, BLOCK).to(tl.int32)
    tlx.buffer_store(tlx.buffer_load(base, offs), out_ptr, offs)


@triton.jit
def _assume_uniform_ptr_kernel_no_hint(ptr_array, out_ptr, BLOCK: tl.constexpr):
    base = tl.load(ptr_array).to(tl.pointer_type(tl.float32))
    offs = tl.arange(0, BLOCK).to(tl.int32)
    tlx.buffer_store(tlx.buffer_load(base, offs), out_ptr, offs)


@triton.jit
def _assume_uniform_scalar_kernel(in_ptr, out_ptr, BLOCK: tl.constexpr):
    v = tlx.assume_uniform(tl.load(in_ptr))
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.zeros((BLOCK, ), tl.float32) + v.to(tl.float32))


def test_async_load_compiles_gfx950(device):
    """async_load should produce async_copy_global_to_local in TTGIR on gfx950."""
    compiled = compile_for_gfx950(
        _async_load_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 64},
    )
    ttgir = compiled.asm["ttgir"]
    assert "async_copy_global_to_local" in ttgir or "buffer_load_to_local" in ttgir
    assert "async_commit_group" in ttgir
    assert "async_wait" in ttgir
    assert "local_load" in ttgir

    # Verify the kernel compiled all the way to AMDGCN.
    assert "amdgcn" in compiled.asm
    assert len(compiled.asm["amdgcn"]) > 0


def test_async_load_gather_transpose_compiles_gfx950(device):
    """A grouped gather-transpose compiles on gfx950 (smoke only).

    The kernel's %-structured offsets get unit contiguity under the upstream
    #11546 remainder soundness rules, so 128-bit direct-LDS vectorization is
    # no longer provable here and the async copy lowers through scalar loads.
    # The kernel still exercises the full TLX async pipeline end to end.
    """
    compiled = compile_for_gfx950(
        _async_load_gather_transpose_kernel,
        signature={"v_ptr": "*bf16", "output_ptr": "*bf16"},
        constexprs={},
        # Runtime JIT launches attach this base-pointer alignment
        # automatically; ASTSource compile-only signatures do not.
        attrs={(0, ): [("tt.divisibility", 16)]},
    )
    # Smoke only (see docstring): 128-bit direct-LDS loads are unprovable
    # once %-based offsets collapse to unit contiguity.
    assert "amdgcn" in compiled.asm
    assert len(compiled.asm["amdgcn"]) > 0


@pytest.mark.parametrize("relaxed", [False, True])
@pytest.mark.parametrize("with_layout", [False, True])
def test_local_load_compiles_gfx950(device, relaxed, with_layout):
    """local_load after async_wait should compile and produce local_load in TTGIR."""
    compiled = compile_for_gfx950(
        _local_load_kernel,
        signature={"x_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        constexprs={
            "BLOCK_SIZE": 64,
            "RELAXED": relaxed,
            "LAYOUT": tlx.layout(shape=((64, 4), ()), stride=((1, 0), ())) if with_layout else None,
        },
    )
    ttgir = compiled.asm["ttgir"]
    assert "local_load" in ttgir
    assert ("ttg.amdg.syncedViaAsyncWait = true" in ttgir) is relaxed


def test_local_load_with_token_compiles_gfx950(device):
    """local_load with a wait token should set syncedViaAsyncWait in TTGIR."""
    compiled = compile_for_gfx950(
        _local_load_with_token_kernel,
        signature={"x_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 64},
    )
    ttgir = compiled.asm["ttgir"]
    assert "local_load" in ttgir
    assert re.search(r'ttg\.local_load .* \{ttg\.amdg\.syncedViaAsyncWait = true\}', ttgir, re.MULTILINE)


def test_async_token_loop_compiles_gfx950(device):
    """async_token in scope around tl.range should compile without crashing."""
    compiled = compile_for_gfx950(
        _token_in_loop_kernel,
        signature={"x_ptr": "*fp32", "output_ptr": "*fp32", "n_elements": "i32"},
        constexprs={"BLOCK_SIZE": 64, "NUM_ITERS": 4},
    )
    ttgir = compiled.asm["ttgir"]
    assert "local_load" in ttgir
    assert "async_wait" in ttgir


def test_loop_carried_dot_layout_cleanup_compiles_gfx950(device):
    """Full AMD pipeline should remove late dot operand local_alloc fallbacks."""
    compiled = compile_for_gfx950(
        _loop_carried_dot_layout_kernel,
        signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32"},
        constexprs={"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "K_ITERS": 3},
    )
    ttgir = compiled.asm["ttgir"]
    assert "ttg.local_alloc %" not in ttgir
    assert "tt.dot" in ttgir
    assert "amdgcn" in compiled.asm
    assert len(compiled.asm["amdgcn"]) > 0


@pytest.mark.parametrize("packed", [False, True], ids=["4d", "5d"])
@pytest.mark.parametrize("batch,query_length,context,window,kv_heads", [
    (128, 1, 64, 0, 2),
    (1, 1, 8192, 0, 2),
    (8, 1, 131072, 0, 2),
    (64, 1, 8192, 0, 2),
    (128, 1, 131072, 0, 2),
    (1, 7, 8192, 0, 2),
    (64, 8, 8192, 0, 2),
    (8, 8, 131072, 0, 2),
    (16, 7, 131072, 0, 2),
    (1, 8, 131072, 2048, 2),
    (64, 8, 8192, 2048, 2),
    (33, 7, 131072, 2048, 16),
    (32, 8, 131072, 0, 16),
    (128, 1, 8192, 2048, 4),
    # Fixed-reference rings: an unsplit dense window and deeper global staging;
    # a short dense global context keeps the online ring.
    (128, 8, 8192, 2048, 4),
    (64, 8, 8192, 2048, 16),
    (64, 8, 8192, 0, 16),
    (32, 8, 960, 0, 16),
])
def test_paged_decode_kernels_compile_gfx1250(monkeypatch, packed, batch, query_length, context, window, kv_heads):
    from triton.tlx.ops.kernels.paged_attn import gfx1250_decode as decode

    # Record the real host dispatch, including its layouts, split plan and
    # launch options. CPU storage keeps this test runnable without any GPU.
    class PlanningTensor(torch.Tensor):

        @property
        def is_cuda(self):
            return True

    launches = []

    class RecordLaunch:

        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            return lambda *args, **options: launches.append((self.kernel, args, options))

    monkeypatch.setattr(decode, "_partition", RecordLaunch(decode._partition))
    monkeypatch.setattr(decode, "_reduce", RecordLaunch(decode._reduce))
    make = lambda shape, dtype: torch.empty(shape, dtype=dtype, device="cpu").as_subclass(PlanningTensor)
    query = make((batch * query_length, kv_heads * 8, 64), torch.bfloat16)
    # One physical page may be referenced by multiple logical pages; values
    # are irrelevant because the recorded launches are compiled, never run.
    shape = (1, kv_heads, 8, 64, 8) if packed else (1, kv_heads, 64, 64)
    key, value = (make(shape, torch.bfloat16) for _ in range(2))
    lengths = make((batch, ), torch.int32)
    table = make((batch, triton.cdiv(context, 64)), torch.int32)
    decode.paged_attention_decode(query, key, value, lengths, table, 0.125, query_length, window, context, None, None)
    assert launches and launches[0][0].__name__ == "_partition"
    pointer_types = {torch.bfloat16: "*bf16", torch.float32: "*fp32", torch.int32: "*i32"}
    for kernel, args, options in launches:
        signature, constants = {}, {}
        for index, (name, value) in enumerate(zip(kernel.arg_names, args)):
            if index in kernel.constexprs or value is None:
                signature[name] = "constexpr"
                constants[name] = value
            else:
                signature[name] = pointer_types[value.dtype] if isinstance(value, torch.Tensor) else "i32"
        compiled = triton_compile(ASTSource(kernel, signature, constants), target=GFX1250, options=options)
        assert "s_endpgm" in compiled.asm["amdgcn"]
        if kernel.__name__ == "_partition":
            assert "v_wmma_" in compiled.asm["amdgcn"]
            assert re.search(r"tensor_load_to_lds|tensor\.load\.to\.lds", compiled.asm["amdgcn"])
            fused = "amdg.async_tdm_fused_copy_global_to_local" in compiled.asm["ttgir"]
            assert fused == constants["RING"]
            assert re.search(r"^\s*\.vgpr_spill_count:\s*0\s*$", compiled.asm["amdgcn"], re.MULTILINE)
            if fused:
                assert "warp_used_hints = array<i32: 3, 12>" in compiled.asm["ttgir"]


@pytest.mark.parametrize("cache", ["", ".ca", ".cg", ".cs", ".cv"])
def test_async_amd_desc_load_compiles_gfx1250(device, cache):
    """async_amd_descriptor_load should produce TDM ops in TTGIR."""
    compiled = compile_for_gfx1250(
        _async_amd_desc_load_kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32, "CACHE": cache},
    )
    ttgir = compiled.asm["ttgir"]
    assert "async_tdm_copy_global_to_local" in ttgir
    assert "clamp_bounds" in ttgir
    assert "async_tdm_wait" in ttgir
    assert "local_load" in ttgir
    if cache:
        value = getattr(ir.CACHE_MODIFIER, cache[1:].upper()).value
        assert f"cache = {value} : i32" in ttgir
    else:
        assert "cache =" not in ttgir
    assert "amdgcn" in compiled.asm
    assert len(compiled.asm["amdgcn"]) > 0
    if cache == ".cs":
        assert "th:TH_LOAD_NT" in compiled.asm["amdgcn"]


def test_async_amd_desc_load_rejects_invalid_cache_gfx1250(device):
    with pytest.raises(CompilationError, match=r"Cache modifier.*\.wb.*not supported"):
        compile_for_gfx1250(
            _async_amd_desc_load_kernel,
            signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
            constexprs={"M": 32, "N": 32, "CACHE": ".wb"},
        )


def test_async_amd_desc_load_fused_compiles_gfx1250(device):
    """Two positioned TLX descriptors lower to one fused TDM instruction."""
    compiled = compile_for_gfx1250(
        _async_amd_desc_load_fused_kernel,
        signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 16, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "amdg.async_tdm_fused_copy_global_to_local" in ttgir
    assert "warp_used_hints = array<i32: 3, 12>" in ttgir
    assert len(re.findall(r"tensor_load_to_lds|tensor\.load\.to\.lds", compiled.asm["amdgcn"])) == 1


def test_async_amd_desc_load_with_token_compiles_gfx1250(device):
    """async_amd_descriptor_load with token-threaded wait compiles."""
    compiled = compile_for_gfx1250(
        _async_amd_desc_load_with_token_kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "async_tdm_copy_global_to_local" in ttgir
    assert "async_tdm_wait" in ttgir


def test_async_amd_desc_load_pred_compiles_gfx1250(device):
    """async_amd_descriptor_load with i1 pred extends to i32."""
    compiled = compile_for_gfx1250(
        _async_amd_desc_load_pred_kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "async_tdm_copy_global_to_local" in ttgir


@triton.jit
def _amd_split_workgroup_barrier_kernel(x_ptr, y_ptr, BAR: tl.constexpr, COUNT: tl.constexpr):
    offsets = tl.arange(0, 128)
    x = tl.load(x_ptr + offsets)
    buf = tlx.local_alloc((128, ), tl.float32, 1)
    tlx.local_store(buf[0], x)
    tlx.named_barrier_arrive(BAR, COUNT)
    # Register-only work between the two halves of the barrier.
    scaled = x * 3.0
    tlx.named_barrier_wait(BAR, COUNT)
    # Membar orders every shared-memory RAW; the split barrier must cover it.
    y = tlx.local_load(buf[0])
    tl.store(y_ptr + offsets, y + scaled)


def test_amd_split_workgroup_barrier_compiles_gfx1250():
    compiled = compile_for_gfx1250(
        _amd_split_workgroup_barrier_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={"BAR": 0, "COUNT": 128},
    )
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("amdg.workgroup_barrier_signal") == 1
    assert ttgir.count("amdg.workgroup_barrier_wait") == 1
    # The pair orders the LDS store before the load, so Membar adds no other
    # workgroup barrier: the kernel has exactly one signal and one wait.
    asm = compiled.asm["amdgcn"]
    assert len(re.findall(r"^\s+s_barrier_signal -1\b", asm, re.MULTILINE)) == 1
    assert len(re.findall(r"^\s+s_barrier_wait -1\b", asm, re.MULTILINE)) == 1
    signal = asm.index("s_barrier_signal -1")
    assert asm.index("ds_store", 0) < signal < asm.index("s_barrier_wait -1") < asm.index("ds_load", signal)


@pytest.mark.parametrize("bar,count,match", [
    (1, 128, "only support the workgroup barrier"),
    (0, 64, "must be the workgroup size"),
])
def test_amd_split_workgroup_barrier_rejects_named_barriers(bar, count, match):
    with pytest.raises(CompilationError, match=match):
        compile_for_gfx1250(
            _amd_split_workgroup_barrier_kernel,
            signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
            constexprs={"BAR": bar, "COUNT": count},
        )


@pytest.mark.parametrize("compile_fn", [compile_for_gfx950, compile_for_gfx942])
def test_amd_split_workgroup_barrier_requires_gfx1250(compile_fn):
    with pytest.raises(CompilationError, match=r"require gfx1250 on AMD, got gfx9(50|42)"):
        compile_fn(
            _amd_split_workgroup_barrier_kernel,
            signature={"x_ptr": "*fp32", "y_ptr": "*fp32"},
            constexprs={"BAR": 0, "COUNT": 128},
        )


@triton.jit
def _fence_async_shared_kernel(X, Y, BLOCK: tl.constexpr, SCOPE: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    buf = tlx.local_alloc((BLOCK, ), tl.float32, 1)
    tlx.local_store(buf[0], tl.load(X + offsets))
    tlx.fence(SCOPE)
    tlx.workgroup_barrier()
    tl.store(Y + offsets, tlx.local_load(buf[0]))


def _compile_fence_async_shared(target, scope="async_shared"):
    return compile_for_target(
        _fence_async_shared_kernel,
        signature={"X": "*fp32", "Y": "*fp32", "BLOCK": "constexpr", "SCOPE": "constexpr"},
        constexprs={"BLOCK": 256, "SCOPE": scope},
        target=target,
    )


@pytest.mark.parametrize("target", [GFX1250, GFX950], ids=["gfx1250", "gfx950"])
def test_fence_async_shared_amd(target):
    """On gfx1250 the fence ORs into a scratch area past the 1 KiB buffer; elsewhere it lowers to nothing."""
    compiled = _compile_fence_async_shared(target)
    assert len(re.findall(r"amdg\.fence_async_shared\b", compiled.asm["ttgir"])) == 1
    gfx1250 = target is GFX1250
    asm = compiled.asm["amdgcn"]
    assert asm.count("ds_or_b32") == (1 if gfx1250 else 0)
    assert compiled.metadata.shared == 1024 + (4 * 32 if gfx1250 else 0)
    if gfx1250:
        # The wave drains its LDS store before it reaches the barrier.
        fence = asm.index("ds_or_b32")
        assert asm.index("ds_store") < fence < asm.index("s_wait_dscnt", fence) < asm.index("s_barrier_signal -1")
        # The out-of-resource report lists the scratch reservation.
        error = OutOfResources(compiled.metadata.shared, 0, "shared memory", compiled.metadata.shared_memory_breakdown)
        assert "reservation [fence_async_shared]: 128 bytes at offset 1024" in str(error)


def test_fence_async_shared_cluster_amd_rejected():
    with pytest.raises(CompilationError, match="fence scope 'async_shared_cluster' is not supported on AMD targets"):
        _compile_fence_async_shared(GFX1250, "async_shared_cluster")


def test_async_amd_desc_store_compiles_gfx1250(device):
    """async_amd_descriptor_store produces TDM store ops in TTGIR."""
    compiled = compile_for_gfx1250(
        _async_amd_desc_store_kernel,
        signature={"x_ptr": "*fp16", "y_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "async_tdm_copy_global_to_local" in ttgir
    assert "async_tdm_copy_local_to_global" in ttgir
    assert ttgir.count("clamp_bounds") == 2


def test_update_tensor_descriptor_store_compiles_gfx1250(device):
    compiled = compile_for_gfx1250(
        _update_tensor_descriptor_store_kernel,
        signature={"x_ptr": "*fp16", "y_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "amdg.update_tensor_descriptor" in ttgir
    assert "set_bounds =" in ttgir
    assert "pred =" in ttgir
    assert "clamp_bounds" in ttgir
    assert "amdg.async_tdm_copy_local_to_global" in ttgir
    assert ttgir.count("clamp_bounds") == 1
    # Two explicit input updates and one output update are the only descriptor
    # mutations. Neither pre-positioned copy may add a no-op update.
    assert ttgir.count("amdg.update_tensor_descriptor") == 3


def test_amd_desc_prefetch_compiles_gfx1250(device):
    """amd_descriptor_prefetch_tensor produces tdm_prefetch in TTGIR."""
    compiled = compile_for_gfx1250(
        _amd_desc_prefetch_kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "tdm_prefetch" in ttgir


def test_amd_desc_prefetch_speculative_compiles_gfx1250(device):
    """amd_descriptor_prefetch_tensor with speculative=True compiles."""
    compiled = compile_for_gfx1250(
        _amd_desc_prefetch_speculative_kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "tdm_prefetch" in ttgir


def test_async_descriptor_load_rejects_amd(device):
    """NV-only async_descriptor_load raises NotImplementedError on AMD."""

    @triton.jit
    def _kernel(x_ptr, M: tl.constexpr, N: tl.constexpr):
        desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
        barrier = tlx.alloc_barriers(1)
        buf = tlx.local_alloc((M, N), tl.float16, 1)
        buf0 = tlx.local_view(buf, 0)
        tlx.async_descriptor_load(desc, buf0, [0, 0], barrier)

    with pytest.raises(CompilationError, match="NV-only"):
        compile_for_gfx1250(
            _kernel,
            signature={"x_ptr": "*fp16"},
            constexprs={"M": 32, "N": 32},
        )


def test_async_descriptor_store_rejects_amd(device):
    """NV-only async_descriptor_store raises NotImplementedError on AMD."""

    @triton.jit
    def _kernel(x_ptr, M: tl.constexpr, N: tl.constexpr):
        desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
        buf = tlx.local_alloc((M, N), tl.float16, 1)
        buf0 = tlx.local_view(buf, 0)
        tlx.async_descriptor_store(desc, buf0, [0, 0])

    with pytest.raises(CompilationError, match="NV-only"):
        compile_for_gfx1250(
            _kernel,
            signature={"x_ptr": "*fp16"},
            constexprs={"M": 32, "N": 32},
        )


def test_async_descriptor_prefetch_rejects_amd(device):
    """NV-only async_descriptor_prefetch_tensor raises NotImplementedError on AMD."""

    @triton.jit
    def _kernel(x_ptr, M: tl.constexpr, N: tl.constexpr):
        desc = tl.make_tensor_descriptor(x_ptr, [M, N], [N, 1], [M, N])
        tlx.async_descriptor_prefetch_tensor(desc, [0, 0])

    with pytest.raises(CompilationError, match="NV-only"):
        compile_for_gfx1250(
            _kernel,
            signature={"x_ptr": "*fp16"},
            constexprs={"M": 32, "N": 32},
        )


def test_padded_layout_local_alloc_compiles_gfx1250(device):
    """local_alloc with an explicit padded_shared_layout_encoding compiles."""

    @triton.jit
    def _kernel(x_ptr, output_ptr, M: tl.constexpr, N: tl.constexpr):
        layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(N, 128 // 16)], [M, N])
        buf = tlx.local_alloc((M, N), tl.float16, 1, layout=layout)
        buf0 = tlx.local_view(buf, 0)
        x = tlx.local_load(buf0)
        tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], x)

    compiled = compile_for_gfx1250(
        _kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "padded_shared" in ttgir


def test_async_amd_desc_load_auto_propagates_padded_layout_gfx1250(device):
    """Default local_alloc + async_amd_descriptor_load auto-propagates padded encoding."""
    compiled = compile_for_gfx1250(
        _async_amd_desc_load_kernel,
        signature={"x_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 32},
    )
    ttgir = compiled.asm["ttgir"]
    assert "padded_shared" in ttgir


@pytest.mark.parametrize(
    "view, expected_op",
    [(0, "ttg.memdesc_subslice"), (1, "ttg.memdesc_reshape")],
    ids=["slice", "reshape"],
)
def test_pinned_tdm_memdesc_views_compile_gfx1250(device, view, expected_op):
    compiled = compile_for_gfx1250(
        _pinned_tdm_memdesc_view_kernel,
        signature={"input_ptr": "*fp16", "output_ptr": "*fp16"},
        constexprs={"M": 32, "N": 128, "VIEW": view},
    )
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("amdg.async_tdm_copy_global_to_local") == 1
    assert expected_op in ttgir
    assert "#ttg.padded_shared<[128:+8]" in ttgir
    assert "#tlx.user_layout" not in ttgir
    assert "#tlx.no_verify_layout" not in ttgir
    assert "tlx.require_layout" not in ttgir
    amdgcn = compiled.asm["amdgcn"]
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn


@triton.jit
def _tdm_matmul_layout_kernel(a_ptr, b_ptr, c_ptr, M, N, K):
    a_desc = tl.make_tensor_descriptor(a_ptr, [M, K], [K, 1], [128, 32])
    b_desc = tl.make_tensor_descriptor(b_ptr, [K, N], [N, 1], [32, 128])
    c_desc = tl.make_tensor_descriptor(c_ptr, [M, N], [N, 1], [128, 128])
    a = tlx.local_view(tlx.local_alloc((128, 32), tl.float16, 1), 0)
    b = tlx.local_view(tlx.local_alloc((32, 128), tl.float16, 1), 0)
    c = tlx.local_view(tlx.local_alloc((128, 128), tl.float16, 1), 0)

    tlx.async_amd_descriptor_load(a_desc, a, [0, 0], clamp_bounds=False)
    tlx.async_amd_descriptor_load(b_desc, b, [0, 0], clamp_bounds=False)
    tlx.async_amd_descriptor_wait(0)
    acc = tl.dot(tlx.local_load(a), tlx.local_load(b))
    tlx.local_store(c, acc.to(tl.float16))
    tlx.async_amd_descriptor_store(c_desc, c, [0, 0], clamp_bounds=False)
    tlx.async_amd_descriptor_wait(0)


def test_assume_uniform_compiles_gfx950(device):
    """assume_uniform on a loaded pointer produces amdg.assume_uniform in TTIR/TTGIR."""
    compiled = compile_for_gfx950(
        _assume_uniform_ptr_kernel,
        signature={"ptr_array": "*i64", "out_ptr": "*fp32"},
        constexprs={"BLOCK": 64},
    )
    assert "amdg.assume_uniform" in compiled.asm["ttir"]
    assert "amdg.assume_uniform" in compiled.asm["ttgir"]
    assert "amdgcn" in compiled.asm
    assert len(compiled.asm["amdgcn"]) > 0


def test_assume_uniform_emits_readfirstlane_gfx950(device):
    """assume_uniform lowers to readfirstlane beyond what the backend emits anyway.

    The buffer resource descriptor already forces one readfirstlane, so the count
    is compared against the same kernel without the hint rather than asserted
    absolutely.
    """
    signature = {"ptr_array": "*i64", "out_ptr": "*fp32"}
    with_hint = compile_for_gfx950(_assume_uniform_ptr_kernel, signature, {"BLOCK": 64})
    without_hint = compile_for_gfx950(_assume_uniform_ptr_kernel_no_hint, signature, {"BLOCK": 64})
    assert with_hint.asm["llir"].count("readfirstlane") > without_hint.asm["llir"].count("readfirstlane")


@pytest.mark.parametrize("dtype", ["i16", "i32", "i64", "fp16", "bf16", "fp32"])
def test_assume_uniform_scalar_types_compiles_gfx950(device, dtype):
    """assume_uniform accepts every 16/32/64-bit scalar type."""
    compiled = compile_for_gfx950(
        _assume_uniform_scalar_kernel,
        signature={"in_ptr": f"*{dtype}", "out_ptr": "*fp32"},
        constexprs={"BLOCK": 64},
    )
    assert "amdg.assume_uniform" in compiled.asm["ttgir"]
    assert len(compiled.asm["amdgcn"]) > 0


def test_assume_uniform_rejects_narrow_type_gfx950(device):
    """readfirstlane has no sub-16-bit form, so narrower scalars are rejected."""
    with pytest.raises(CompilationError, match="16/32/64-bit"):
        compile_for_gfx950(
            _assume_uniform_scalar_kernel,
            signature={"in_ptr": "*i8", "out_ptr": "*fp32"},
            constexprs={"BLOCK": 64},
        )


@triton.jit
def _tdm_copy_view_kernel(input_ptr, other_ptr, output_ptr, row, VIEW: tl.constexpr, MODE: tl.constexpr,
                          PADDED: tl.constexpr = True):
    narrow_store: tl.constexpr = MODE == "store" and (VIEW == "transpose" or VIEW == "compatible_transpose"
                                                      or VIEW == "reshape" or VIEW == "inner_slice")
    interval: tl.constexpr = 64 if narrow_store else 128
    order: tl.constexpr = [0, 1] if VIEW == "compatible_transpose" else [1, 0]
    if PADDED:
        layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(interval, 8)], [64, 128], order)
    else:
        layout: tl.constexpr = tlx.swizzled_layout(0, 0, 0, order=order)
    buffers = tlx.local_alloc((64, 128), tl.float16, 1, layout=layout)
    full = tlx.local_view(buffers, 0)
    if MODE == "store":
        offsets = tl.arange(0, 64)[:, None] * 128 + tl.arange(0, 128)[None, :]
        tlx.local_store(full, tl.load(input_ptr + offsets))
    if VIEW == "transpose" or VIEW == "compatible_transpose":
        view = tlx.local_trans(full)
        M: tl.constexpr = 128
        N: tl.constexpr = 64
    elif VIEW == "reshape":
        view = tlx.local_reshape(full, [128, 64])
        M: tl.constexpr = 128
        N: tl.constexpr = 64
    elif VIEW == "slice":
        view = tlx.local_slice(full, [32, 0], [32, 128])
        M: tl.constexpr = 32
        N: tl.constexpr = 128
    elif VIEW == "dynamic_slice":
        view = tlx.local_slice(full, [row, 0], [32, 128])
        M: tl.constexpr = 32
        N: tl.constexpr = 128
    elif VIEW == "inner_slice":
        view = tlx.local_slice(full, [0, 64], [64, 64])
        M: tl.constexpr = 64
        N: tl.constexpr = 64
    else:
        view = full
        M: tl.constexpr = 64
        N: tl.constexpr = 128
    if MODE == "store":
        desc = tl.make_tensor_descriptor(output_ptr, [M, N], [N, 1], [M, N])
        tlx.async_amd_descriptor_store(desc, view, [0, 0])
        tlx.async_amd_descriptor_wait(pendings=0)
    else:
        desc = tl.make_tensor_descriptor(input_ptr, [M, N], [N, 1], [M, N])
        if MODE == "fused":
            other_buffers = tlx.local_alloc((M, N), tl.float16, 1)
            other = tlx.local_view(other_buffers, 0)
            other_desc = tl.make_tensor_descriptor(other_ptr, [M, N], [N, 1], [M, N])
            other_desc = tlx.update_tensor_descriptor(other_desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
            desc = tlx.update_tensor_descriptor(desc, add_offsets=[0, 0], pred=True, clamp_bounds=True)
            token = tlx.async_amd_descriptor_load_fused([(desc, view, 3), (other_desc, other, 12)])
        else:
            token = tlx.async_amd_descriptor_load(desc, view, [0, 0])
        tlx.async_amd_descriptor_wait(tokens=[token])
        values = tlx.local_load(view)
        tl.store(output_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], values)


@pytest.mark.parametrize("view", ["transpose", "inner_slice"])
@pytest.mark.parametrize("mode", ["load", "fused", "store"])
def test_tdm_copy_view_incompatible_gfx1250(view, mode, capfd):
    # TDM subviews are checked before layout consistency (upstream #12596): a
    # column slice of a padded buffer is rejected as non-contiguous.
    if view == "inner_slice":
        error = "TDM cannot access the shared memory subview"
        detail = "TDM requires the subview to be contiguous in the allocation"
    else:
        error = "shared layout of the tensor descriptor .* is inconsistent"
        detail = "is inconsistent with the shared memory allocation layout"
    with pytest.raises(RuntimeError, match=error):
        compile_for_gfx1250(
            _tdm_copy_view_kernel,
            signature={"input_ptr": "*fp16", "other_ptr": "*fp16", "output_ptr": "*fp16", "row": "i32"},
            constexprs={"VIEW": view, "MODE": mode, "PADDED": True},
        )
    assert detail in capfd.readouterr().err


def test_tdm_matmul_auto_propagates_padded_layout_gfx1250():
    compiled = compile_for_gfx1250(
        _tdm_matmul_layout_kernel,
        signature={"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp16", "M": "i32", "N": "i32", "K": "i32"},
        constexprs={},
    )

    ttgir = compiled.asm["ttgir"]
    assert "amdg.async_tdm_copy_global_to_local" in ttgir
    assert "amdg.async_tdm_copy_local_to_global" in ttgir
    assert ("amdg.async_tdm_wait" in ttgir) or ("amdg.async_tdm_intrinsic_wait" in ttgir)
    # A and B get WMMA-tuned layouts; C gets the default layout for a 128-wide tile.
    assert "ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 32]}" in ttgir
    assert "ttg.padded_shared<[128:+16] {order = [1, 0], shape = [32, 128]}" in ttgir
    assert "ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 128]}" in ttgir

    amdgcn = compiled.asm["amdgcn"]
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn
    assert "tensor_store_from_lds" in amdgcn or "tensor.store.from.lds" in amdgcn


@pytest.mark.parametrize("TDM_FUSION", ["none", "2way", "4way", "partial"])
def test_gfx1250_mxgemm_tdm_pipelined_compiles(TDM_FUSION):
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, compile as triton_compile

    src = ASTSource(
        fn=_gfx1250_mxfp.mxgemm_tdm_pipelined_kernel,
        signature={
            "a_ptr": "*fp8e5",
            "b_ptr": "*fp8e5",
            "c_ptr": "*fp32",
            "a_scale": "*i8",
            "b_scale": "*i8",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "stride_am": "i64",
            "stride_ak": "i64",
            "stride_bk": "i64",
            "stride_bn": "i64",
            "stride_cm": "i64",
            "stride_cn": "i64",
            "stride_scale": "i64",
            "stride_b_scale": "i64",
        },
        constexprs={
            "DTYPE_A": "e5m2",
            "DTYPE_B": "e5m2",
            "SCALE_BLOCK": 32,
            "BLOCK_M": 128,
            "BLOCK_N": 128,
            "BLOCK_K": 128,
            "GROUP_SIZE_M": 8,
            "TRANSPOSE_B": True,
            "NUM_BUFFERS": 2,
            "SCALE_PRESHUFFLE": True,
            "WITH_A_SCALE": True,
            "SCHEDULE": "baseline",
            "TDM_FUSION": TDM_FUSION,
            "L2_PREFETCH_DISTANCE": 2,
            "TDM_SPLIT": False,
            "W4A4_LEAN": False,
            "EPILOGUE": "store",
        },
    )
    compiled = triton_compile(src, target=GPUTarget("hip", "gfx1250", 32))
    ttgir = compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    if TDM_FUSION == "none":
        assert "amdg.async_tdm_copy_global_to_local" in ttgir
        assert "amdg.async_tdm_fused_copy_global_to_local" not in ttgir
    else:
        assert "amdg.async_tdm_fused_copy_global_to_local" in ttgir
        assert "amdg.async_tdm_copy_global_to_local" not in ttgir
    if TDM_FUSION == "2way":
        assert "warp_used_hints = array<i32: 3, 12>" in ttgir
    elif TDM_FUSION == "4way":
        assert "warp_used_hints = array<i32: 1, 2, 4, 8>" in ttgir
    elif TDM_FUSION == "partial":
        assert "warp_used_hints = array<i32: 5, 10>" in ttgir
    assert "amdg.tdm_prefetch" in ttgir
    assert "tt.dot_scaled" in ttgir
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn
    assert "wmma" in amdgcn


@pytest.mark.parametrize("dtype_b,block_k", [("e4m3", 128), ("e2m1", 256)])
@pytest.mark.parametrize("cluster_size,multicast,group_m", [
    (2, True, 8),
    (4, True, 4),
    (4, True, 8),
    (4, False, 4),
])
@pytest.mark.parametrize("remap_mode", [0, 2])
def test_gfx1250_mxgemm_persistent_multicast_compiles(dtype_b, block_k, cluster_size, multicast, group_m, remap_mode):
    compiled = _compile_gfx1250_mxgemm_persistent(dtype_b, 3, block_k, XCD_REMAP_MODE=remap_mode, GROUP_SIZE_M=group_m,
                                                  CLUSTER_SIZE=cluster_size, CLUSTER_MULTICAST=multicast)
    assert compiled.metadata.num_ctas == 1
    assert compiled.metadata.ctas_per_cga == (cluster_size, 1, 1)
    assert compiled.metadata.shared <= 320 * 1024
    assert "amdg.cluster_barrier_arrive" in compiled.asm["ttgir"]
    assert "amdg.cluster_barrier_wait" in compiled.asm["ttgir"]
    assert (" multicast " in compiled.asm["ttgir"]) == multicast
    asm = compiled.asm["amdgcn"]
    assert "ds_load_b128" in asm and "ds_store_b128" in asm
    assert not re.search(r"^\s+scratch_", asm, re.MULTILINE)
    assert not re.search(r"^\s+ds_store_2addr", asm, re.MULTILINE)


@pytest.mark.parametrize("changes,valid", [
    ({}, True),
    ({"group_m": 8}, True),
    ({"num_programs": 32}, True),
    ({"xcd_remap": "none"}, True),
    ({"xcd_remap": "none", "group_m": 8}, True),
    ({"xcd_remap": "none", "num_xcds": 1, "xcd_chunk": 1}, True),
    ({"xcd_remap": "balanced"}, False),
    ({"num_xcds": 4}, False),
    ({"xcd_chunk": 1}, False),
    ({"num_xcds": 0}, False),
    ({"cluster_size": 3}, False),
    ({"group_m": 2}, False),
    ({"M": 2304}, False),
    ({"N": 768}, False),
    ({"num_programs": 24}, False),
    ({"num_programs": 48}, False),
    ({"num_programs": 0}, False),
    ({"persistent": False}, False),
    ({"cluster_barrier_interval": 0}, True),
    ({"cluster_barrier_interval": 4}, True),
    ({"cluster_barrier_interval": -1}, False),
    ({"cluster_barrier_interval": 1.5}, False),
    # Linear multicast clusters must stay within one M group (one N tile) and
    # reach at most four CTAs.
    ({"xcd_remap": "none", "cluster_size": 2}, True),
    ({"xcd_remap": "none", "cluster_size": 4, "group_m": 8}, True),
    ({"xcd_remap": "none", "cluster_size": 8, "group_m": 4}, False),
    ({"xcd_remap": "none", "cluster_size": 8, "group_m": 8}, False),
    ({"xcd_remap": "none", "cluster_size": 16, "group_m": 8}, False),
    ({"xcd_remap": "none", "cluster_size": 16, "group_m": 8, "cluster_multicast": False}, True),
    ({"xcd_remap": "none", "cluster_size": 16, "group_m": 8, "cluster_layout": "4x4"}, True),
])
def test_gfx1250_mxgemm_persistent_cluster_config_validation(changes, valid):
    config = dict(M=2048, N=1024, num_programs=16, persistent=True, block_m=256, block_n=256, group_m=4,
                  xcd_remap="chunked", num_xcds=8, xcd_chunk=2, cluster_size=4)
    config.update(changes)
    if valid:
        _gfx1250_mxfp._validate_mxfp_scheduling(**config)
    else:
        with pytest.raises(ValueError):
            _gfx1250_mxfp._validate_mxfp_scheduling(**config)


@pytest.mark.parametrize("dtype_b,block_k", [("e4m3", 128), ("e2m1", 256)])
@pytest.mark.parametrize("remap_mode", [0, 2])
@pytest.mark.parametrize("interval", [0, 4])
def test_gfx1250_mxgemm_cluster_barrier_interval_compiles(dtype_b, block_k, remap_mode, interval):
    compiled = _compile_gfx1250_mxgemm_persistent(dtype_b, 3, block_k, CLUSTER_SIZE=4, GROUP_SIZE_M=4,
                                                  XCD_REMAP_MODE=remap_mode, CLUSTER_BARRIER_INTERVAL=interval)
    ttgir = compiled.asm["ttgir"]
    assert ("amdg.cluster_barrier_arrive" in ttgir) == (interval > 0)
    assert ("amdg.cluster_barrier_wait" in ttgir) == (interval > 0)
    assert " multicast " in ttgir
    asm = compiled.asm["amdgcn"]
    assert "ds_load_b128" in asm and "ds_store_b128" in asm
    assert not re.search(r"^\s+scratch_", asm, re.MULTILINE)
    assert not re.search(r"^\s+ds_store_2addr", asm, re.MULTILINE)


def _strip_tdm_hazard_waits(asm):
    """Drop the TDM issue-limit waits the AMDGPU hazard recognizer inserts.

    GCNHazardRecognizer::fixTDM emits ``s_wait_tensorcnt 10`` immediately
    before a TDM instruction unless an earlier wait already bounds the count
    by ten. It only caps the number of outstanding TDM operations and never
    drains the queues these schedule checks reason about.
    """
    lines = asm.splitlines(keepends=True)
    return "".join(line for line, following in zip(lines, lines[1:] + [""])
                   if not (re.fullmatch(r"\s*s_wait_tensorcnt 0xa\s*", line)
                           and re.match(r"\s*tensor_(?:load_to|store_from)_lds\b", following)))


def _compile_gfx1250_mxgemm_persistent(dtype_b, num_buffers, block_k, c_type="*fp32", **constants):
    kernel = _gfx1250_mxfp.mxgemm_tdm_persistent_kernel
    signature = dict(a_ptr="*fp8e4nv", b_ptr="*u8" if dtype_b == "e2m1" else "*fp8e4nv", c_ptr=c_type, a_scale="*u8",
                     b_scale="*u8")
    # Match bench.py's aligned, sub-2GB tensors and specialize the dimensions
    # and strides so the persistent kernel can fold descriptor/tile setup.
    attrs = {(kernel.arg_names.index(name), ): [["tt.divisibility", 16], ["tt.pointer_range", 32]]
             for name in signature}
    m, n, k = (constants.get(dim, 8192) for dim in ("M", "N", "K"))
    config = dict(M=m, N=n, K=k, stride_am=k, stride_bn=k // 2 if dtype_b == "e2m1" else k, stride_cm=n,
                  stride_as=k * 4, stride_bs=k * 4, DTYPE_B=dtype_b, BLOCK_M=256, BLOCK_N=256, BLOCK_K=block_k,
                  GROUP_SIZE_M=8, NUM_BUFFERS=num_buffers, NUM_PROGRAMS=256, CROSS_TILE_PREFETCH=block_k == 128,
                  XCD_REMAP_MODE=0, NUM_XCDS=8, XCD_CHUNK=2, CLUSTER_SIZE=1, CLUSTER_MULTICAST=True,
                  CLUSTER_BARRIER_INTERVAL=1, CLUSTER_LAYOUT="linear")
    config.update(constants)
    # ASTSource does not apply parameter defaults; constexprs the caller leaves
    # out would otherwise arrive as None.
    for param in kernel.params:
        if param.is_constexpr and param.has_default and param.name not in config:
            config[param.name] = param.default
    src = ASTSource(kernel, signature=signature, attrs=attrs, constexprs=config)
    compiled = triton_compile(src, target=GPUTarget("hip", "gfx1250", 32),
                              options=dict(num_warps=4, waves_per_eu=1, ctas_per_cga=(config["CLUSTER_SIZE"], 1, 1)))
    compiled.asm["amdgcn"] = _strip_tdm_hazard_waits(compiled.asm["amdgcn"])
    return compiled


@pytest.mark.parametrize("cluster_size", [1, 4])
@pytest.mark.parametrize("k, output_c_slots", [(8192, None), (4096, None), (4096, 3), (16384, 3)])
def test_gfx1250_mxgemm_static_slot_unroll_keeps_operands_in_place(cluster_size, k, output_c_slots):
    extra = {} if output_c_slots is None else dict(OUTPUT_C_SLOTS=output_c_slots)
    compiled = _compile_gfx1250_mxgemm_persistent("e4m3", 3, 128, K=k, CLUSTER_SIZE=cluster_size,
                                                  CLUSTER_BARRIER_INTERVAL=4,
                                                  CLUSTER_LAYOUT="2x2" if cluster_size == 4 else "linear",
                                                  STATIC_SLOT_UNROLL=True, **extra)
    asm = compiled.asm["amdgcn"]
    assert not re.search(r"^\s+scratch_", asm, re.MULTILINE)
    # Peeled, unrolled, and remainder steps share the output's native WMMA
    # layout: no accumulator conversions, so three C slots fit in LDS.
    assert "ttg.convert_layout" not in compiled.asm["ttgir"]
    assert compiled.metadata.shared <= 320 * 1024
    assert asm.count("tensor_store_from_lds") == 8
    # The peeled first step reads the tile's zero accumulators as WMMA inline
    # constants instead of zeroing 512 accumulator VGPRs.
    wmmas = re.findall(r"^\s+v_wmma_scale_f32_16x16x128_f8f6f4 .*$", asm, re.MULTILINE)
    # Drop register-name comments such as "/*v[272:287]*/" before matching.
    wmmas = [re.sub(r"\s*/\*.*?\*/", "", wmma) for wmma in wmmas]
    assert sum(bool(re.search(r"\], 0, ", wmma)) for wmma in wmmas) == 64
    lines = asm.splitlines()
    labels = {match[1]: i for i, line in enumerate(lines) if (match := re.match(r"(\.LBB\d+_\d+):", line))}
    bodies = []
    for i, line in enumerate(lines):
        branch = re.match(r"\s+s_cbranch_\w+\s+(\.LBB\d+_\d+)", line)
        if branch and labels[branch[1]] < i:
            bodies.append("\n".join(lines[labels[branch[1]]:i]))
    # One iteration covers every ring slot. Each step's next-stage operands are
    # loaded straight into the registers the following step reads, so the
    # steady loop carries no operand register copies. Cluster rendezvous adds a
    # second back edge around the same body; check the innermost one.
    steady = [body for body in bodies if body.count("v_wmma_scale_f32_16x16x128_f8f6f4") == 3 * 64]
    assert steady
    body = min(steady, key=len)
    assert body.count("tensor_load_to_lds") == 3 * 2
    assert not re.search(r"\bv_(?:dual_)?mov_b(?:32|64)\b", body)


@pytest.mark.parametrize("scale_wave256", [False, True])
@pytest.mark.parametrize("cluster_size", [1, 16])
def test_gfx1250_mxgemm_merged_handoff_barrier_splits_step_barrier(cluster_size, scale_wave256):
    # The FP16 bench schedule: four static stages, two C slots, the overlap
    # peel, and one split workgroup barrier per K step.
    grid = cluster_size == 16
    compiled = _compile_gfx1250_mxgemm_persistent("e4m3", 4, 128, c_type="*fp16", K=8192, CLUSTER_SIZE=cluster_size,
                                                  CLUSTER_BARRIER_INTERVAL=8 if grid else 1,
                                                  CLUSTER_LAYOUT="4x4" if grid else "linear",
                                                  XCD_REMAP_MODE=2 if grid else 0, STATIC_SLOT_UNROLL=True,
                                                  OUTPUT_C_SLOTS=2, OVERLAP_PEEL=True, MERGED_HANDOFF_BARRIER=True,
                                                  STATIC_CLUSTER_STEPS=grid, SCALE_WAVE256=scale_wave256)
    asm = compiled.asm["amdgcn"]
    assert not re.search(r"^\s+scratch_", asm, re.MULTILINE)
    assert compiled.metadata.shared <= 320 * 1024
    lines = asm.splitlines()
    labels = {match[1]: i for i, line in enumerate(lines) if (match := re.match(r"(\.LBB\d+_\d+):", line))}
    bodies = []
    for i, line in enumerate(lines):
        branch = re.match(r"\s+s_cbranch_\w+\s+(\.LBB\d+_\d+)", line)
        if branch and labels[branch[1]] < i:
            bodies.append(lines[labels[branch[1]]:i])
    steady = [body for body in bodies if sum("v_wmma_scale_f32_16x16x128_f8f6f4" in inst for inst in body) == 4 * 64]
    assert steady
    body = min(steady, key=len)
    # One signal/wait pair per unrolled step and no other workgroup barrier:
    # relaxed operand reads leave Membar nothing to add around the refills.
    assert sum(re.match(r"\s+s_barrier_signal -1\b", inst) is not None for inst in body) == 4
    assert sum(re.match(r"\s+s_barrier_wait -1\b", inst) is not None for inst in body) == 4
    assert not any(re.match(r"\s+s_barrier\b(?!_)", inst) for inst in body)
    reads = [match[1] for inst in body if (match := re.match(r"\s+(ds_load\w*)", inst))]
    if scale_wave256:
        # Each operand's scales for both quadrants come from one b128 read.
        assert set(reads) == {"ds_load_b128"}
    else:
        assert "ds_load_2addr_b32" in reads
    # The step derives its scheduling groups from these instruction counts
    # (see _mxgemm_defer_bottom_k_step). Each wave reads its 64x128-byte part
    # of an operand quadrant with 16 ds_load_b128 and runs 16 WMMAs per
    # quadrant dot. C00 reads the second halves of B and A (plus their scales
    # unless wave256 delivered them with the first halves); C10 and C11 read
    # the next slot's A and B with their scales; C01 reads nothing.
    c00_reads = 2 * 16 + (0 if scale_wave256 else 2)
    regions = [[]]
    for inst in body:
        if "sched_barrier" in inst:
            regions.append([])
        elif re.match(r"\s+v_wmma", inst):
            regions[-1].append("W")
        elif re.match(r"\s+ds_load", inst):
            regions[-1].append("r")
    dots = [region for region in regions if region.count("W") == 16]
    assert {region.count("r") for region in dots} == {0, 17, c00_reads}
    for region in dots:
        if region.count("r") == c00_reads:
            # Four reads after each WMMA; the remaining WMMAs cover the drain.
            tail = len(region) - 1 - max(i for i, kind in enumerate(region) if kind == "r")
            assert tail == 16 - (c00_reads + 3) // 4


@pytest.mark.parametrize("dtype_b,num_buffers,block_k", [
    ("e2m1", 2, 128),
    ("e2m1", 3, 128),
    ("e2m1", 2, 256),
    ("e2m1", 3, 256),
    ("e4m3", 2, 256),
    ("e4m3", 3, 128),
    ("e4m3", 4, 128),
    ("e2m1", 4, 128),
])
@pytest.mark.parametrize("k", [4096, 8192])
@pytest.mark.parametrize("cluster_size,barrier_interval", [(1, 1), (4, 4)], ids=["unclustered", "periodic-cluster"])
def test_gfx1250_mxgemm_persistent_staging_overlaps_loads(dtype_b, num_buffers, block_k, cluster_size, barrier_interval,
                                                          k):
    compiled = _compile_gfx1250_mxgemm_persistent(dtype_b, num_buffers, block_k, K=k, CLUSTER_SIZE=cluster_size,
                                                  CLUSTER_BARRIER_INTERVAL=barrier_interval)
    asm = compiled.asm["amdgcn"]
    assert "ds_load_b128" in asm and "ds_store_b128" in asm
    assert not re.search(r"^\s+scratch_", asm, re.MULTILINE)
    assert not re.search(r"^\s+ds_store_2addr", asm, re.MULTILINE)
    assert compiled.metadata.shared <= 320 * 1024
    assert asm.count("tensor_store_from_lds") == (4 if block_k == 256 else (16 if num_buffers == 4 else 8))
    grouped_prefetch = block_k == 128 and num_buffers == 4 and dtype_b == "e4m3"
    assert ("sched_group_barrier" in asm) == grouped_prefetch
    if dtype_b == "e4m3" and block_k == 128 and num_buffers == 3:
        # One steady body and one rolled tail retain the native K128 work.
        # Expanding the tail per ring slot used to duplicate three full bodies.
        native_mma = re.findall(r"^\s+v_wmma_scale_f32_16x16x128_f8f6f4\s", asm, re.MULTILINE)
        assert len(native_mma) <= 128, "duplicated native A8W8 compute bodies in the persistent tail"

    # Find the innermost loop containing both compute and a TDM refill. Merely
    # emitting both kinds of instructions is insufficient: the regression put
    # every WMMA before the tensor wait, exposing all subsequent operand reads.
    lines = asm.splitlines()
    labels = {match[1]: i for i, line in enumerate(lines) if (match := re.match(r"(\.LBB\d+_\d+):", line))}
    loops = []
    for i, line in enumerate(lines):
        branch = re.match(r"\s+s_cbranch_\w+\s+(\.LBB\d+_\d+)", line)
        if branch and labels[branch[1]] < i:
            body = lines[labels[branch[1]]:i]
            if any("v_wmma" in inst for inst in body) and any("tensor_load_to_lds" in inst for inst in body):
                loops.append(body)
    assert loops, "missing steady compute/refill loop"
    # The K tail is a loop of similar size; it branches on the next tile.
    body = min(
        loops, key=lambda body:
        (sum("v_wmma" in inst for inst in body), sum("s_cbranch" in inst for inst in body), len(body)))
    assert not any("scratch_" in inst for inst in body), "register spills in the steady K loop"
    if dtype_b == "e4m3" and block_k == 128:
        # Each wave selects its data/scale base once, outside the K loop.
        # The fused refills then need only their K advances; the three-stage
        # dynamic loop reads scales first and advances one more base.
        scales_first = num_buffers == 3
        assert sum("s_add_nc_u64" in inst for inst in body) <= (3 if scales_first else 2)
    wait = next(i for i, inst in enumerate(body) if "s_wait_tensorcnt" in inst)
    # Start at the stage wait. A8W4 waits before its split refill barrier, so
    # the next operand reads can wrap to the top of the loop in assembly order.
    body = body[wait:] + body[:wait]
    wait = 0
    load = next(i for i, inst in enumerate(body) if "ds_load_b128" in inst)
    # A periodic cluster barrier can put the refill block before the compute
    # block in assembly order. Do not count the next iteration's WMMAs as
    # overlap: independent matrix work must remain in the refill block itself.
    block_end = next((i for i in range(load + 1, len(body)) if re.match(r"(?:\.LBB\d+_\d+:|; %bb\.\d+:)", body[i])),
                     len(body))
    assert any("v_wmma" in inst for inst in body[load + 1:block_end]), "no matrix work overlaps the next operand loads"
    if grouped_prefetch:
        # Four independent prefetch regions retain their own scheduling IDs.
        for sync_id in (101, 102, 103, 104):
            assert f"SyncID({sync_id})" in "\n".join(body)
    if block_k == 256 and dtype_b == "e2m1":
        deferred = sum("v_wmma" in inst for inst in body[wait + 1:block_end])
        assert deferred >= 64, "too little deferred matrix work covers the refill"


@pytest.mark.parametrize("dtype_b,num_buffers", [("e4m3", 2), ("e4m3", 3), ("e4m3", 4), ("e2m1", 3)])
@pytest.mark.parametrize("cluster_size", [1, 4])
def test_gfx1250_mxgemm_output_staging_waits_on_reuse(dtype_b, num_buffers, cluster_size):
    compiled = _compile_gfx1250_mxgemm_persistent(dtype_b, num_buffers, 128, K=4096, CLUSTER_SIZE=cluster_size,
                                                  CLUSTER_BARRIER_INTERVAL=4)
    lines = compiled.asm["amdgcn"].splitlines()
    stores = [i for i, line in enumerate(lines) if "tensor_store_from_lds" in line]
    assert len(stores) >= 3
    output_start = max(i for i in range(stores[0]) if re.match(r"(?:\.LBB\d+_\d+:|; %bb\.\d+:)", lines[i]))
    # The first two slots are free. Waiting here would drain next-tile
    # A/B transfers instead of protecting an outstanding output reader.
    assert not any("s_wait_tensorcnt" in line for line in lines[output_start:stores[1]])
    # The third chunk reuses slot zero, so the older C transfer must finish
    # before the first local store into that slot, leaving slot one in flight.
    reuse = lines[stores[1] + 1:stores[2]]
    wait = next(i for i, line in enumerate(reuse) if re.search(r"s_wait_tensorcnt\s+(?:0x0*1|1)\b", line))
    write = next(i for i, line in enumerate(reuse) if "ds_store_" in line)
    assert wait < write


@pytest.mark.parametrize("k", [4096, 8192])
def test_gfx1250_mxgemm_a8w4_handoff_preserves_slot_stride(k):
    compiled = _compile_gfx1250_mxgemm_persistent("e2m1", 3, 256, K=k, CROSS_TILE_PREFETCH=True, CLUSTER_SIZE=4,
                                                  CLUSTER_BARRIER_INTERVAL=4)
    ttgir, asm = compiled.asm["ttgir"], compiled.asm["amdgcn"]
    alias = re.search(
        r"ttg.memdesc_reinterpret %\w+ \{tlx.storage_alias_view\} : "
        r"!ttg.memdesc<3x256x256xf8E4M3FN, (#\w+),.*? -> !ttg.memdesc<3x128x128xf32, (#\w+),", ttgir)
    assert alias, "C must reuse the three A slots: " + "\n".join(
        line for line in ttgir.splitlines() if "local_alloc" in line or "memdesc_reinterpret" in line)
    paddings = {
        name: (int(interval), int(padding))
        for name, interval, padding in re.findall(r"(#\w+) = #ttg.padded_shared<\[(\d+):\+(\d+)\]", ttgir)
    }
    strides = []
    for layout, elements, width in ((alias[1], 256 * 256, 1), (alias[2], 128 * 128, 4)):
        interval, padding = paddings[layout]
        strides.append((elements + elements // interval * padding) * width)
    # Functional simulation can retire stores too quickly to expose an alias
    # race. Retiring C slot i must free exactly A slot i, including padding.
    assert strides[0] == strides[1], "C-slot retirement does not protect the corresponding A-slot refill"
    assert compiled.metadata.shared <= 320 * 1024
    assert re.findall(r"\bds_store_\w+", asm) == ["ds_store_b128"] * 128
    assert asm.count("tensor_store_from_lds") == 4
    assert not re.search(r"^\s+scratch_", asm, re.MULTILINE)


@pytest.mark.parametrize("dtype_b,buffers,prefetch,error", [("e2m1", 2, True, "CROSS_TILE_PREFETCH=False"),
                                                            ("e4m3", 3, False, "2 buffers")])
def test_gfx1250_mxgemm_persistent_output_reuse_rejects_conflict(dtype_b, buffers, prefetch, error):
    a = torch.empty((256, 1024), dtype=torch.float8_e4m3fn, device="meta")
    b = torch.empty((256, 512 if dtype_b == "e2m1" else 1024), dtype=torch.uint8, device="meta")
    scale = torch.empty((2, 4096), dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match=error):
        _gfx1250_mxfp.mxgemm_tdm_pipelined(a, b, scale, scale, BLOCK_M=256, BLOCK_N=256, BLOCK_K=256, TRANSPOSE_B=True,
                                           NUM_BUFFERS=buffers, DTYPE_A="e4m3", DTYPE_B=dtype_b, SCHEDULE="sliceMNK",
                                           TDM_FUSION="partial", PERSISTENT=True, CROSS_TILE_PREFETCH=prefetch)


@pytest.mark.parametrize("DTYPE_B", ["e4m3", "e2m1"])
@pytest.mark.parametrize("TDM_SPLIT", [False, True])
@pytest.mark.parametrize("BLOCK_M", [128, 256])
@pytest.mark.parametrize("BLOCK_K", [128, 256])
def test_gfx1250_mxgemm_tdm_split_compiles(DTYPE_B, TDM_SPLIT, BLOCK_M, BLOCK_K):
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, compile as triton_compile

    src = ASTSource(
        fn=_gfx1250_mxfp.mxgemm_tdm_pipelined_kernel,
        signature={
            "a_ptr": "*fp8e4nv",
            "b_ptr": "*u8" if DTYPE_B == "e2m1" else "*fp8e4nv",
            "c_ptr": "*fp32",
            "a_scale": "*i8",
            "b_scale": "*i8",
            "M": "i32",
            "N": "i32",
            "K": "i32",
            "stride_am": "i64",
            "stride_ak": "i64",
            "stride_bk": "i64",
            "stride_bn": "i64",
            "stride_cm": "i64",
            "stride_cn": "i64",
            "stride_scale": "i64",
            "stride_b_scale": "i64",
        },
        constexprs={
            "DTYPE_A": "e4m3",
            "DTYPE_B": DTYPE_B,
            "SCALE_BLOCK": 32,
            "BLOCK_M": BLOCK_M,
            "BLOCK_N": 256,
            "BLOCK_K": BLOCK_K,
            "GROUP_SIZE_M": 8,
            "TRANSPOSE_B": True,
            "NUM_BUFFERS": 4 if BLOCK_K == 128 else (3 if DTYPE_B == "e2m1" else 2),
            "SCALE_PRESHUFFLE": True,
            "WITH_A_SCALE": True,
            "SCHEDULE": "sliceMNK",
            "TDM_FUSION": "partial",
            "L2_PREFETCH_DISTANCE": -1,
            "TDM_SPLIT": TDM_SPLIT,
            "TILES_PER_WARP": (2, 2),
            "W4A4_LEAN": False,
            "EPILOGUE": "store",
        },
    )
    compiled = triton_compile(src, target=GPUTarget("hip", "gfx1250", 32),
                              options=_gfx1250_mxfp.PIPELINED_COMPILE_OPTIONS)
    ttgir = compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "amdg.async_tdm_fused_copy_global_to_local" in ttgir
    assert "amdg.async_tdm_copy_local_to_global" in ttgir
    if TDM_SPLIT:
        assert "warp_used_hints = array<i32: 5, 10>" in ttgir
    assert "tt.dot_scaled" in ttgir
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn
    assert "wmma" in amdgcn
    # K128 stages need one native K128 contribution per output quadrant.
    # Two padded K64 halves pass numerical checks but double the matrix work.
    lines = amdgcn.splitlines()
    labels = {match[1]: i for i, line in enumerate(lines) if (match := re.match(r"(\.LBB\d+_\d+):", line))}
    loops = []
    for i, line in enumerate(lines):
        branch = re.match(r"\s+s_cbranch_\w+\s+(\.LBB\d+_\d+)", line)
        if branch and labels[branch[1]] < i:
            body = lines[labels[branch[1]]:i]
            if any("v_wmma" in inst for inst in body) and any("tensor_load_to_lds" in inst for inst in body):
                loops.append(body)
    assert loops, "missing steady compute/refill loop"
    body = min(loops, key=len)
    assert sum("v_wmma" in inst for inst in body) == BLOCK_M * 256 // (4 * 16 * 16) * (BLOCK_K // 128)
    assert not any("scratch_" in inst for inst in body)
    assert compiled.metadata.shared <= 320 * 1024
    # Scale distributions must survive the loop edge without an LDS exchange.
    # Output quadrants should vectorize directly, avoiding paired-address
    # stores and their high-register DATA1 path.
    lds_stores = re.findall(r"\bds_store_\w+", amdgcn)
    assert set(lds_stores) == {"ds_store_b128"}
    assert len(lds_stores) == BLOCK_M * 256 // (4 * 32 * 4)
    assert amdgcn.count("tensor_store_from_lds") + amdgcn.count("tensor.store.from.lds") == 1


@pytest.mark.parametrize("block_m,warps,waves,window,shuffled,length_type",
                         [(m, 4 if m >= 256 else 2, 1, w, s, "i32")
                          for m in (64, 128, 256, 512)
                          for w in (0, 2048)
                          for s in (False, True)] + [(128, 2, 1, 2048, True, "i64")] +
                         # The 32-row waves that serving selects for windows and short contexts.
                         [(m, m // 32, 2, w, s, "i32") for m in (64, 128) for w in (0, 2048) for s in (False, True)])
def test_gfx1250_paged_prefill_compiles(block_m, warps, waves, window, shuffled, length_type):
    """Exercise all packed tiles, wave shapes and cache layouts without a gfx1250 device."""
    from triton.tlx.ops.kernels.paged_prefill.gfx1250_wmma import packed_prefill_kernel

    # Staged output, as serving selects it: wide tiles, and 128-row tiles at
    # two waves per SIMD (windows, or many heads with window 0).
    staged = block_m >= 256 or (waves == 2 and block_m == 128)
    constants = {"KH": 2, "WINDOW": window, "BM": block_m, "SHUFFLED": shuffled, "STAGED": staged}
    signature = {
        "Q": "*bf16", "K": "*bf16", "V": "*bf16", "Tables": "*i32", "Out": "*bf16", "CuQ": "*i32", "UsedK":
        f"*{length_type}", "NPAGES": "i32", "TABLE_STRIDE": "i32", **{name: "constexpr"
                                                                      for name in constants}
    }
    compiled = triton_compile(
        ASTSource(packed_prefill_kernel, signature, constants), target=GPUTarget("hip", "gfx1250", 32), options={
            "num_warps": warps, "waves_per_eu": waves, "reverse_local_assignment": True, "llvm_fn_attrs":
            "amdgpu-sched-strategy=coexec"
        })
    assert "amdg.async_tdm_copy_global_to_local" in compiled.asm["ttgir"]
    assert "tt.dot" in compiled.asm["ttgir"]
    amdgcn = compiled.asm["amdgcn"]
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn
    assert "v_wmma" in amdgcn
    assert compiled.metadata.shared <= 320 * 1024
    assert ("tensor_store_from_lds" in amdgcn or "tensor.store.from.lds" in amdgcn) == staged
    if waves == 2:
        # Two resident waves per SIMD must not be bought with spills.
        assert re.search(r"^\s*\.vgpr_spill_count:\s*0\s*$", amdgcn, re.MULTILINE)


@pytest.mark.parametrize("window", [0, 2048])
@pytest.mark.parametrize("fast,sq,sk,block_m,group,warps,waves,fixed", [
    (False, 65, 129, 32, 1, 2, 1, False),
    (False, 256, 2304, 64, 1, 4, 1, True),
    (False, 8193, 8210, 256, 8, 4, 1, True),
    (True, 769, 2817, 64, 8, 2, 2, True),
    (True, 512, 512, 64, 8, 2, 2, True),
    (True, 8192, 8192, 128, 8, 4, 2, True),
    (True, 2048, 8192, 256, 8, 4, 1, True),
    (True, 16384, 65536, 512, 8, 4, 1, True),
])
def test_gfx1250_uniform_paged_prefill_compiles(window, fast, sq, sk, block_m, group, warps, waves, fixed):
    """Cover inferred/explicit layouts, deep pipelines, wave shapes and uniform references."""
    from triton.tlx.ops.kernels.paged_prefill import gfx1250, gfx1250_wmma

    kernel = (gfx1250_wmma if fast else gfx1250).paged_prefill_kernel
    constants = {
        "SQ": sq, "SK": sk, "NPAGES": triton.cdiv(sk, 64) + 3, "KH": 2, "TABLE_STRIDE": triton.cdiv(sk, 64), "WINDOW":
        window, "BM": block_m, "GROUP": group, "PIPE": True, "PAD": 8, "SPLIT_MASK": fixed, "REVERSE": True, "FIXED":
        fixed, "DEEP": fast or sq > 768
    }
    if fast:
        constants["STAGED"] = waves == 2 or block_m >= 256
    signature = {"Q": "*bf16", "K": "*bf16", "V": "*bf16", "Tables": "*i32", "Out": "*bf16"}
    signature.update({name: "constexpr" for name in constants})
    compiled = triton_compile(ASTSource(kernel, signature, constants), target=GPUTarget("hip", "gfx1250", 32),
                              options={"num_warps": warps, "waves_per_eu": waves})
    assert "amdg.async_tdm_copy_global_to_local" in compiled.asm["ttgir"]
    assert "v_wmma" in compiled.asm["amdgcn"]
    if waves == 2:
        assert re.search(r"^\s*\.vgpr_spill_count:\s*0\s*$", compiled.asm["amdgcn"], re.MULTILINE)


@pytest.mark.parametrize("dtype,output_dtype,block_m,block_n,fixed", [
    ("bf16", "fp32", 128, 128, False),
    ("fp16", "fp16", 256, 64, True),
    ("bf16", "bf16", 256, 64, True),
])
def test_gfx1250_attn_fwd_tdm_pipelined_compiles(dtype, output_dtype, block_m, block_n, fixed):
    """Compile-only check: lowers cleanly to TDM intrinsics + WMMA."""
    from triton.compiler.compiler import ASTSource, compile as triton_compile
    from triton.backends.compiler import GPUTarget
    from triton.tlx.ops.kernels.flash_attn.gfx1250 import attn_fwd_tdm_pipelined_kernel

    src = ASTSource(
        fn=attn_fwd_tdm_pipelined_kernel,
        signature={
            "q_ptr": f"*{dtype}",
            "k_ptr": f"*{dtype}",
            "v_ptr": f"*{dtype}",
            "o_ptr": f"*{output_dtype}",
            "stride_qz": "i64",
            "stride_qh": "i64",
            "stride_qm": "i64",
            "stride_qk": "i64",
            "stride_kz": "i64",
            "stride_kh": "i64",
            "stride_kn": "i64",
            "stride_kk": "i64",
            "stride_vz": "i64",
            "stride_vh": "i64",
            "stride_vn": "i64",
            "stride_vk": "i64",
            "stride_oz": "i64",
            "stride_oh": "i64",
            "stride_om": "i64",
            "stride_on": "i64",
            "SM_SCALE": "constexpr",
            "SEQLEN_Q": "constexpr",
            "SEQLEN_K": "constexpr",
            "BLOCK_M": "constexpr",
            "BLOCK_N": "constexpr",
            "HEAD_SZ": "constexpr",
            "USE_FIXED_REFERENCE": "constexpr",
            "QUERY_TILES_FIRST": "constexpr",
            "BATCH": "i32",
            "NUM_HEADS": "i32",
        },
        constexprs={
            "SM_SCALE": 1.0 / (128**0.5),
            "SEQLEN_Q": 1024,
            "SEQLEN_K": 1024,
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "HEAD_SZ": 128,
            "USE_FIXED_REFERENCE": fixed,
            "QUERY_TILES_FIRST": fixed,
        },
    )
    compiled = triton_compile(src, target=GPUTarget("hip", "gfx1250", 32), options={"num_warps": 4})
    ttgir = compiled.asm["ttgir"]
    assert "amdg.async_tdm_copy_global_to_local" in ttgir
    assert "amdg.async_tdm_copy_local_to_global" in ttgir  # TDM store of O
    assert "tt.dot" in ttgir
    amdgcn = compiled.asm["amdgcn"]
    assert "tensor_load_to_lds" in amdgcn or "tensor.load.to.lds" in amdgcn
    assert "tensor_store_from_lds" in amdgcn or "tensor.store.from.lds" in amdgcn


test_gfx1250_grouped_gemm_xcd_remap_is_permutation = _gfx1250_grouped.test_grouped_gemm_xcd_remap_is_permutation

test_gfx1250_grouped_gemm_cost_model_selects_large_saturated_tile = _gfx1250_grouped.test_grouped_gemm_cost_model_selects_large_saturated_tile

test_gfx1250_grouped_gemm_cost_model_selects_small_m_tile = _gfx1250_grouped.test_grouped_gemm_cost_model_selects_small_m_tile

test_gfx1250_grouped_gemm_tdm_compiles = _gfx1250_grouped.test_grouped_gemm_tdm_compiles_gfx1250

test_gfx1250_grouped_gemm_tdm_asymmetric_alias_compiles = _gfx1250_grouped.test_grouped_gemm_tdm_asymmetric_alias_compiles_gfx1250

test_gfx1250_grouped_gemm_tdm_asymmetric_dedicated_c_compiles = _gfx1250_grouped.test_grouped_gemm_tdm_asymmetric_dedicated_c_compiles_gfx1250

test_gfx1250_grouped_gemm_tdm_cross_tile_prefetch_compiles = _gfx1250_grouped.test_grouped_gemm_tdm_cross_tile_prefetch_compiles_gfx1250


@triton.jit
def _amd_scheduled_mfma_output_subtiles_atomic_kernel(a_ptr, b_ptr, atomic_ptr, output_ptr):
    mma: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    dot0: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot1: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    rows = tl.arange(0, 16)
    reduction = tl.arange(0, 32)
    cols = tl.arange(0, 128)
    a = tlx.require_layout(
        tl.load(a_ptr + rows[:, None] * 32 + reduction[None, :]),
        dot0,
        pin=False,
    )
    b = tlx.require_layout(
        tl.load(b_ptr + reduction[:, None] * 128 + cols[None, :]),
        dot1,
        pin=False,
    )
    b_left = tlx.extract_slice(b, [32, 64], [0, 0])
    b_right = tlx.extract_slice(b, [32, 64], [0, 64])
    acc_left = tlx.zeros((16, 64), tl.float32, layout=mma)
    acc_right = tlx.zeros((16, 64), tl.float32, layout=mma)
    acc_left = tlx.amd_scheduled_mfma(
        a,
        b_left,
        acc_left,
        accumulator_role="persistent",
        initialize=True,
    )
    tlx.amd_sched_barrier(0)
    atomic_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), ()),
        stride=((1, 0), ()),
    )
    atomic_offsets = tl.arange(0, 64).to(tl.int32)
    atomic_offsets = tlx.require_layout(atomic_offsets, atomic_layout, pin=False)
    atomic_value = tl.full((64, ), 1.0, tl.float32)
    atomic_value = tlx.require_layout(atomic_value, atomic_layout, pin=False)
    tlx.buffer_atomic_add(
        atomic_ptr,
        atomic_offsets,
        atomic_value,
        mask=atomic_offsets < 32,
        sem="relaxed",
    )
    tlx.amd_sched_barrier(0)
    acc_right = tlx.amd_scheduled_mfma(
        a,
        b_right,
        acc_right,
        accumulator_role="persistent",
        initialize=True,
    )
    acc_left, acc_right = tlx.amd_mfma_commit((acc_left, acc_right))
    acc = tlx.require_layout(tl.cat(acc_left, acc_right, dim=1), mma, pin=False)
    output_offsets = tlx.require_layout(
        output_ptr + rows[:, None] * 128 + cols[None, :],
        mma,
        pin=False,
    )
    tl.store(output_offsets, acc)


def test_amd_scheduled_mfma_output_subtiles_order_atomic_gfx950():
    compiled = compile_for_gfx950(
        _amd_scheduled_mfma_output_subtiles_atomic_kernel,
        signature={
            "a_ptr": "*bf16",
            "b_ptr": "*bf16",
            "atomic_ptr": "*fp32",
            "output_ptr": "*fp32",
        },
        constexprs={},
    )
    ttir = compiled.asm["ttir"]
    assert "output_fragment" not in ttir
    subtiles = [line for line in ttir.splitlines() if "amdg.scheduled_mfma" in line]
    assert len(subtiles) == 2
    assert all("tensor<16x64xf32" in line for line in subtiles)
    assert ttir.count("amdg.mfma_commit") == 1

    mnemonic = "v_mfma_f32_16x16x32_bf16"
    instructions = [
        "mfma" if mnemonic in line else "atomic"
        for line in compiled.asm["amdgcn"].splitlines()
        if mnemonic in line or "buffer_atomic_add_f32" in line
    ]
    assert instructions == ["mfma", "atomic", "mfma"]


@triton.jit
def _amd_scaled_downcast_fp8_kernel(X, Y, BLOCK: tl.constexpr, SCALE: tl.constexpr = 256.0, E5M2: tl.constexpr = False):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + offsets)
    if E5M2:
        result = tlx.amd_scaled_downcast_fp8(values, SCALE, tl.float8e5)
    else:
        result = tlx.amd_scaled_downcast_fp8(values, SCALE)
    tl.store(Y + offsets, result)


def _compile_scaled_downcast_fp8(scale, block=128, e5m2=False):
    source = ASTSource(
        _amd_scaled_downcast_fp8_kernel, signature={
            "X": "*fp32", "Y": "*fp8e5" if e5m2 else "*fp8e4nv", "BLOCK": "constexpr", "SCALE": "constexpr", "E5M2":
            "constexpr"
        }, constexprs={"BLOCK": block, "SCALE": scale, "E5M2": e5m2})
    return triton_compile(source, target=GPUTarget("hip", "gfx950", 64), options={"num_warps": 2})


@pytest.mark.parametrize("scale,byte", [(256.0, 119), (256, 119), (1.0, 127), (0.5, 128), (2.0**126, 1),
                                        (2.0**-127, 254)])
def test_amd_scaled_downcast_fp8_scale_maps_to_e8m0(scale, byte):
    kernel = _compile_scaled_downcast_fp8(scale)
    signed = byte - 256 if byte > 127 else byte
    assert f"scale_const = {signed} : i8" in kernel.asm["ttgir"]


def test_amd_scaled_downcast_fp8_e5m2():
    kernel = _compile_scaled_downcast_fp8(256.0, e5m2=True)
    assert "f8E5M2" in kernel.asm["ttgir"]
    assert "llvm.amdgcn.cvt.scalef32.pk.bf8.f32" in kernel.asm["llir"]
    assert "fmul" not in kernel.asm["llir"]


@pytest.mark.parametrize("scale", [3.0, 0.0, -2.0, 2.0**127, 2.0**-128, float("inf")])
def test_amd_scaled_downcast_fp8_rejects_scale(scale):
    with pytest.raises(CompilationError, match="scale must be"):
        _compile_scaled_downcast_fp8(scale)


@pytest.mark.parametrize("block", [32, 128, 256, 512])
def test_amd_scaled_downcast_fp8_constant_scale(block):
    kernel = _compile_scaled_downcast_fp8(256.0, block=block)
    assert "scale_const = 119 : i8" in kernel.asm["ttgir"]
    assert "llvm.amdgcn.cvt.scalef32.pk.fp8.f32" in kernel.asm["llir"]
    conversions = [
        line for line in kernel.asm["llir"].splitlines()
        if "call" in line and "@llvm.amdgcn.cvt.scalef32.pk.fp8.f32(" in line
    ]
    assert conversions and all("float 3.906250e-03, i1 " in line for line in conversions)
    assert "fmul" not in kernel.asm["llir"]
    assert "fdiv" not in kernel.asm["llir"]
    assert "v_cvt_scalef32_pk_fp8_f32" in kernel.asm["amdgcn"]
    assert "s_nop" not in kernel.asm["llir"]


@triton.jit
def _amd_scaled_upcast_fp4_kernel(X, S, Y, M: tl.constexpr, K: tl.constexpr, SF: tl.constexpr, F16: tl.constexpr):
    rows = tl.arange(0, M)[:, None]
    x = tl.load(X + rows * (K // 2) + tl.arange(0, K // 2)[None, :])
    s = tl.load(S + rows * (K // SF) + tl.arange(0, K // SF)[None, :])
    if F16:
        y = tlx.amd_scaled_upcast_fp4(x, s, tl.float16, axis=1)
    else:
        y = tlx.amd_scaled_upcast_fp4(x, s)
    tl.store(Y + rows * K + tl.arange(0, K)[None, :], y)


@triton.jit
def _amd_scaled_downcast_fp4_kernel(X, S, Y, M: tl.constexpr, K: tl.constexpr, SF: tl.constexpr):
    rows = tl.arange(0, M)[:, None]
    v = tl.load(X + rows * K + tl.arange(0, K)[None, :])
    s = tl.load(S + rows * (K // SF) + tl.arange(0, K // SF)[None, :])
    q = tlx.amd_scaled_downcast_fp4(v, s, axis=1)
    tl.store(Y + rows * (K // 2) + tl.arange(0, K // 2)[None, :], q)


def _compile_scaled_fp4(kernel, x_ty, y_ty, sf=32, f16=None, arch="gfx1250", warp_size=32):
    signature = {"X": x_ty, "S": "*u8", "Y": y_ty, "M": "constexpr", "K": "constexpr", "SF": "constexpr"}
    constexprs = {"M": 32, "K": 128, "SF": sf}
    if f16 is not None:
        signature["F16"] = "constexpr"
        constexprs["F16"] = f16
    source = ASTSource(kernel, signature=signature, constexprs=constexprs)
    return triton_compile(source, target=GPUTarget("hip", arch, warp_size), options={"num_warps": 4})


_SCALED_FP4_TARGETS = [("gfx1250", 32), ("gfx950", 64)]


@pytest.mark.parametrize("arch,warp_size", _SCALED_FP4_TARGETS)
@pytest.mark.parametrize("f16", [False, True])
@pytest.mark.parametrize("sf", [32, 8])
def test_amd_scaled_upcast_fp4(sf, f16, arch, warp_size):
    kernel = _compile_scaled_fp4(_amd_scaled_upcast_fp4_kernel, "*u8", "*fp16" if f16 else "*bf16", sf=sf, f16=f16,
                                 arch=arch, warp_size=warp_size)
    assert "amdg.scaled_upcast_fp4" in kernel.asm["ttgir"]
    insn = "v_cvt_scale_pk8_{}_fp4" if arch == "gfx1250" else "v_cvt_scalef32_pk_{}_fp4"
    assert insn.format("f16" if f16 else "bf16") in kernel.asm["amdgcn"]
    assert "llvm.inline" not in kernel.asm["ttgir"]


@pytest.mark.parametrize("arch,warp_size", _SCALED_FP4_TARGETS)
@pytest.mark.parametrize("x_ty,suffix", [("*fp32", "f32"), ("*bf16", "bf16"), ("*fp16", "f16")])
def test_amd_scaled_downcast_fp4(x_ty, suffix, arch, warp_size):
    kernel = _compile_scaled_fp4(_amd_scaled_downcast_fp4_kernel, x_ty, "*u8", arch=arch, warp_size=warp_size)
    assert "amdg.scaled_downcast_fp4" in kernel.asm["ttgir"]
    insn = "v_cvt_scalef32_pk8_fp4_{}" if arch == "gfx1250" else "v_cvt_scalef32_pk_fp4_{}"
    assert insn.format(suffix) in kernel.asm["amdgcn"]


def test_amd_scaled_fp4_rejects_other_targets():
    with pytest.raises(CompilationError, match="requires gfx950 or gfx1250"):
        _compile_scaled_fp4(_amd_scaled_upcast_fp4_kernel, "*u8", "*bf16", f16=False, arch="gfx942", warp_size=64)


def test_amd_scaled_downcast_fp4_rejects_short_scale_block():
    with pytest.raises(CompilationError, match="multiple of 8"):
        _compile_scaled_fp4(_amd_scaled_downcast_fp4_kernel, "*fp32", "*u8", sf=4)


@pytest.mark.parametrize("sf", [1, 4])
def test_amd_scaled_upcast_fp4_rejects_short_scale_block(sf):
    # Both lowerings apply one scale per group of 8 converted values.
    with pytest.raises(CompilationError, match="multiple of 8"):
        _compile_scaled_fp4(_amd_scaled_upcast_fp4_kernel, "*u8", "*bf16", sf=sf, f16=False)


@triton.jit
def _amd_scaled_downcast_fp8_mfma_kernel(X, Y):
    mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[2, 1])
    offsets = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    values = tlx.require_layout(tl.load(X + offsets), mma, pin=True)
    result = tlx.amd_scaled_downcast_fp8(values, 256.0)
    tl.store(Y + offsets, result)


def test_amd_scaled_downcast_fp8_preserves_mfma_layout():
    source = ASTSource(_amd_scaled_downcast_fp8_mfma_kernel, signature={"X": "*fp32", "Y": "*fp8e4nv"})
    kernel = triton_compile(source, target=GPUTarget("hip", "gfx950", 64), options={"num_warps": 2})
    line = next(line for line in kernel.asm["ttgir"].splitlines() if "amdg.scaled_downcast_fp8" in line)
    encodings = re.findall(r"tensor<64x64x(?:f32|f8E4M3FN), (#[^>]+)>", line)
    assert len(encodings) == 2 and encodings[0] == encodings[1]
    assert "fmul" not in kernel.asm["llir"]
    assert "llvm.amdgcn.cvt.scalef32.pk.fp8.f32" in kernel.asm["llir"]
    conversions = [
        line for line in kernel.asm["llir"].splitlines()
        if "call" in line and "@llvm.amdgcn.cvt.scalef32.pk.fp8.f32(" in line
    ]
    assert conversions and all("float 3.906250e-03, i1 " in line for line in conversions)


def test_amd_scaled_downcast_fp8_rejects_non_fp32():
    source = ASTSource(_amd_scaled_downcast_fp8_kernel, signature={"X": "*fp16", "Y": "*fp8e4nv", "BLOCK": "constexpr"},
                       constexprs={"BLOCK": 128})
    with pytest.raises(CompilationError, match="value must be an FP32 tensor"):
        triton_compile(source, target=GPUTarget("hip", "gfx950", 64))


@pytest.mark.parametrize("arch,warp_size", [("gfx942", 64), ("gfx1250", 32)])
def test_amd_scaled_downcast_fp8_unsupported_target(arch, warp_size):
    source = ASTSource(_amd_scaled_downcast_fp8_kernel, signature={"X": "*fp32", "Y": "*fp8e4nv", "BLOCK": "constexpr"},
                       constexprs={"BLOCK": 128})
    with pytest.raises(CompilationError, match="requires gfx950"):
        triton_compile(source, target=GPUTarget("hip", arch, warp_size))


@triton.jit
def _amd_scaled_downcast_fp8_scalar_kernel(value, Y):
    result = tlx.amd_scaled_downcast_fp8(value, 256.0)
    tl.store(Y, result)


def test_amd_scaled_downcast_fp8_rejects_scalar_input():
    source = ASTSource(_amd_scaled_downcast_fp8_scalar_kernel, signature={"value": "fp32", "Y": "*fp8e4nv"})
    with pytest.raises(CompilationError, match="value must be an FP32 tensor"):
        triton_compile(source, target=GPUTarget("hip", "gfx950", 64))


@triton.jit
def _amd_sched_group_barrier_kernel(x_ptr, y_ptr, MASK: tl.constexpr, SIZE: tl.constexpr, SYNC_ID: tl.constexpr):
    offsets = tl.arange(0, 64)
    values = tl.load(x_ptr + offsets)
    tlx.amd_sched_group_barrier(MASK, SIZE, SYNC_ID)
    tl.store(y_ptr + offsets, values)


def test_amd_sched_group_barrier_compiles_gfx950():
    compiled = compile_for_gfx950(
        _amd_sched_group_barrier_kernel,
        signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
        constexprs={"MASK": 0x20, "SIZE": 1, "SYNC_ID": 7},
    )
    assert "call void @llvm.amdgcn.sched.group.barrier(i32 32, i32 1, i32 7)" in compiled.asm["llir"]
    assert "sched_group_barrier" in compiled.asm["amdgcn"]


@pytest.mark.parametrize("constants,error", [
    ({"MASK": 0x1000}, "mask must use only"),
    ({"MASK": False}, "mask must be a constexpr integer"),
    ({"SIZE": -1}, "size must be a non-negative"),
    ({"SIZE": 1.0}, "size must be a constexpr integer"),
    ({"SYNC_ID": 1 << 31}, "sync_id must be a non-negative"),
])
def test_amd_sched_group_barrier_rejects_invalid_constants(constants, error):
    config = dict(MASK=0x20, SIZE=1, SYNC_ID=0)
    config.update(constants)
    with triton.knobs.compilation.scope():
        triton.knobs.compilation.always_compile = True
        with pytest.raises(CompilationError, match=error):
            compile_for_gfx950(_amd_sched_group_barrier_kernel, signature={"x_ptr": "*bf16", "y_ptr": "*bf16"},
                               constexprs=config)


@triton.jit
def _buffered_stage_rows(buffers, slot, ROWS: tl.constexpr, COLS: tl.constexpr):
    # Returning a slice of an indexed stage must keep the stage's allocation
    # shape in the helper's result type.
    return tlx.local_slice(buffers[slot], [0, 0], [ROWS, COLS])


def test_buffered_tensor_helper_returns_stage_slice():

    @triton.jit
    def kernel(output_ptr, slot):
        layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[64, 4]], [32, 64], [1, 0])
        buffers = tlx.local_alloc((32, 64), tl.float32, 3, layout=layout)
        offsets = tl.arange(0, 16)[:, None] * 64 + tl.arange(0, 64)[None, :]
        view = _buffered_stage_rows(buffers, slot, 16, 64)
        tlx.local_store(view, offsets.to(tl.float32))
        tl.store(output_ptr + offsets, tlx.local_load(view))

    compiled = triton_compile(ASTSource(kernel, signature=dict(output_ptr="*fp32", slot="i32")),
                              target=GPUTarget("hip", "gfx1250", 32), options=dict(num_warps=4))
    assert re.search(r"!ttg\.memdesc<16x64xf32, [^>]*, 32x64>", compiled.asm["ttgir"])


@triton.jit
def _buffered_select_store(view, output_ptr):
    offsets = tl.arange(0, 16)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tlx.local_store(view, offsets.to(tl.float32))
    tl.store(output_ptr + offsets, tlx.local_load(view))


def test_buffered_tensor_select_matching_views():

    @triton.jit
    def kernel(output_ptr, slot, cond):
        # Different rings, but both views are 16x64 slices of 32x64 stages.
        a = tlx.local_alloc((32, 64), tl.float32, 3)
        b = tlx.local_alloc((32, 64), tl.float32, 2)
        if cond > 0:
            view = tlx.local_slice(a[slot], [0, 0], [16, 64])
        else:
            view = tlx.local_slice(b[slot], [16, 0], [16, 64])
        _buffered_select_store(view, output_ptr)

    compiled = triton_compile(ASTSource(kernel, signature=dict(output_ptr="*fp32", slot="i32", cond="i32")),
                              target=GPUTarget("hip", "gfx1250", 32), options=dict(num_warps=4))
    assert "scf.if" in compiled.asm["ttgir"]


def test_buffered_tensor_select_rejects_different_allocation_shapes():

    @triton.jit
    def kernel(output_ptr, slot, cond):
        # Both views are 16x64, but only one is a slice of a larger stage. A
        # memdesc type includes its allocation shape, so they cannot merge.
        a = tlx.local_alloc((32, 64), tl.float32, 3)
        b = tlx.local_alloc((16, 64), tl.float32, 3)
        if cond > 0:
            view = tlx.local_slice(a[slot], [0, 0], [16, 64])
        else:
            view = b[slot]
        _buffered_select_store(view, output_ptr)

    with pytest.raises(CompilationError) as err:
        triton_compile(ASTSource(kernel, signature=dict(output_ptr="*fp32", slot="i32", cond="i32")),
                       target=GPUTarget("hip", "gfx1250", 32), options=dict(num_warps=4))
    message = str(err.value)
    assert "Mismatched type for view" in message
    assert "32x64>" in message and "16x64xf32" in message


def test_amd_tdm_rank_reducing_load_rejects_partitioned_destination():

    @triton.jit
    def kernel(x_ptr):
        # A rank-reducing [1, 128, 64] descriptor cannot address the pieces of
        # a [128, 64] allocation partitioned along dim 0.
        piece: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[64, 8]], [64, 64], [1, 0])
        layout: tl.constexpr = tlx.partitioned_shared_layout_encoding(2, 1, 0, piece)
        desc = tl.make_tensor_descriptor(x_ptr, [1, 128, 64], [8192, 64, 1], [1, 128, 64])
        buf = tlx.local_alloc((128, 64), tl.float16, 1, layout=layout)
        tlx.async_amd_descriptor_load(desc, tlx.local_view(buf, 0), [0, 0, 0])
        tlx.async_amd_descriptor_wait(pendings=0)

    with pytest.raises(RuntimeError, match="is inconsistent with the shared memory allocation layout"):
        triton_compile(ASTSource(kernel, signature=dict(x_ptr="*fp16")), target=GPUTarget("hip", "gfx1250", 32),
                       options=dict(num_warps=4))


# gfx1250 attention backward (triton.tlx.ops.kernels.flash_attn.gfx1250_bwd): config selection and
# compile-only ISA checks. Runtime correctness stays in test_tlx_amd_gfx1250.py.


# Keep the eight-wave policy tests independent of the measured OCC1 selector.
@pytest.mark.parametrize("batch,hq,hk,n,num_cus,packed_dq,splits,pingpong,spread_dq,block_m,cache_score_k,tile_major", [
    (8, 64, 8, 1024, 192, True, 3, True, False, 64, False, True),
    (8, 64, 8, 2048, 192, True, 3, True, False, 64, False, True),
    (15, 64, 8, 16384, 192, True, 3, True, False, 64, False, True),
    (8, 64, 8, 16384, 384, True, 3, True, False, 64, False, True),
    (8, 64, 8, 16384, 192, False, 3, True, True, 64, False, True),
    (8, 32, 8, 2048, 192, True, 3, True, False, 64, False, True),
    (8, 64, 8, 768, 192, True, 3, True, False, 64, False, False),
    (1, 1, 1, 256, 192, True, 2, True, False, 64, False, False),  # two steps per split
    (1, 1, 1, 256, 1, True, 2, True, False, 64, False, False),
    (8, 64, 8, 1152, 192, True, 1, True, False, 32, False, False),
    (2, 6, 2, 384, 192, True, 1, False, False, 32, False, False),
    (8, 64, 8, 1024, 192, False, 3, True, True, 64, False, True),
    (8, 64, 8, 2048, 192, False, 3, True, True, 64, False, True),
    (8, 32, 8, 2048, 192, False, 3, True, True, 64, False, True),
    (8, 64, 8, 1152, 192, False, 1, True, False, 32, False, False),
    # Literal MHA expectations from the matched 1K-16K cache/split sweep.
    (16, 16, 16, 1024, 192, True, 1, True, False, 32, True, True),
    (16, 16, 16, 2048, 192, True, 1, True, False, 32, True, True),
    (16, 16, 16, 4096, 192, True, 1, True, False, 32, True, True),
    (16, 16, 16, 8192, 192, True, 1, True, False, 32, True, True),
    (16, 16, 16, 16384, 192, True, 3, True, False, 64, False, True),
    (16, 16, 16, 1024, 192, False, 1, True, False, 32, True, True),
    (16, 16, 16, 2048, 192, False, 1, True, False, 32, True, True),
    (16, 16, 16, 4096, 192, False, 1, True, False, 32, True, True),
    (16, 16, 16, 8192, 192, False, 1, True, False, 32, True, True),
    (16, 16, 16, 16384, 192, False, 3, True, True, 64, False, True),
])
def test_attention_backward_base_split_selection(batch, hq, hk, n, num_cus, packed_dq, splits, pingpong, spread_dq,
                                                 block_m, cache_score_k, tile_major):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    original = select_config(n, packed_dq=packed_dq)
    assert original.q_splits == 1 and not original.pingpong and not original.spread_dq
    assert original.packed_dq == packed_dq and not original.cache_score_k and not original.tile_major
    config = select_config(n, batch, hq, hk, num_cus=num_cus, packed_dq=packed_dq)
    assert config.block_n == original.block_n
    assert config.q_splits == splits
    assert config.pingpong == pingpong
    assert config.spread_dq == spread_dq
    assert config.block_m == block_m
    assert config.cache_score_k == cache_score_k
    assert config.packed_dq == packed_dq
    assert config.tile_major == tile_major
    if pingpong:
        assert config.reuse_q and not config.regalloc
        assert config.preprocess_block == 64 and config.convert_block == 4096


@pytest.mark.parametrize("shape,packed_dq,partition,front,bridge", [
    ((8, 64, 8, 2048), True, True, 1, 0),
    ((8, 64, 8, 2048), False, True, 1, 0),
    ((8, 64, 8, 16384), True, True, 2, 2),
    ((8, 64, 8, 16384), False, True, 1, 0),
    ((3, 64, 8, 4096), True, True, 1, 0),
    ((4, 32, 4, 16384), True, True, 2, 2),
    ((16, 16, 16, 1024), True, True, 0, 0),  # BM32: cached score K replaces the front regions
    ((16, 16, 16, 1024), False, True, 0, 4),
    ((16, 16, 16, 2048), False, True, 0, 4),
    ((16, 16, 16, 4096), False, True, 0, 4),
    ((16, 16, 16, 2048), True, True, 0, 0),
    ((16, 16, 16, 4096), True, True, 0, 0),
    ((16, 16, 16, 8192), False, True, 0, 0),
    ((16, 16, 16, 16384), True, True, 1, 0),
    ((2, 16, 16, 4096), False, True, 0, 4),
    ((8, 16, 16, 2048), False, True, 0, 4),
    ((16, 32, 32, 1024), False, True, 0, 4),
    ((4, 16, 16, 4096), False, True, 0, 4),
    ((1, 8, 8, 4096), False, True, 1, 0),  # MHA grid below one wave: BM64 path
    ((8, 64, 8, 1152), True, False, 0, 0),  # BN128
    ((2, 6, 2, 384), True, False, 0, 0),
])
def test_attention_backward_base_lds_selection(shape, packed_dq, partition, front, bridge):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    b, hq, hk, n = shape
    config = select_config(n, b, hq, hk, num_cus=192, packed_dq=packed_dq)
    assert config.partition_lds == partition
    assert config.front_regions == front and config.bridge_regions == bridge
    legacy = select_config(n, packed_dq=packed_dq)
    assert not legacy.partition_lds and legacy.front_regions == 0 and legacy.bridge_regions == 0


@pytest.mark.parametrize("n", [1024, 2048, 4096, 8192, 16384])
@pytest.mark.parametrize("packed_dq", [False, True])
def test_attention_backward_base_cluster_selection(n, packed_dq):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    config = select_config(n, 16, 16, 16, num_cus=192, packed_dq=packed_dq)
    assert config.cluster_dq and config.tile_major
    assert config.q_splits == (3 if n == 16384 else 1) and config.block_n == 256
    assert select_config(n, 8, 16, 16, num_cus=192, packed_dq=packed_dq).cluster_dq
    gqa = select_config(n, 8, 64, 8, num_cus=192, packed_dq=packed_dq)
    assert gqa.cluster_dq and gqa.tile_major and gqa.q_splits == 3
    # Legacy n-only calls and other sequence lengths stay unchanged.
    assert not select_config(n, packed_dq=packed_dq).cluster_dq
    assert select_config(8192, 16, 16, 16, num_cus=192, packed_dq=packed_dq).cluster_dq
    assert select_config(8192, 8, 64, 8, num_cus=192, packed_dq=packed_dq).cluster_dq
    assert not select_config(n + 512, 16, 16, 16, num_cus=192, packed_dq=packed_dq).cluster_dq
    assert not select_config(n + 512, 8, 64, 8, num_cus=192, packed_dq=packed_dq).cluster_dq


def _compile_attention_backward_kernel(config, shape, *, compile_options=None, constants_overrides=None):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _compiler_options, _delayed_bwd_kernel

    b, hq, hk, n = shape
    constants = dict(HQ=hq, HK=hk, N=n, SM_SCALE=128**-0.5, BM=config.block_m, BN=config.block_n, NW=config.num_warps,
                     TDM=config.use_tdm, STAGES=config.stages, DELAYED=config.delayed, UNROLL=config.unroll,
                     FRAGMENT_FENCES=config.fragment_fences, FRAGMENT_FENCE_MASK=config.fragment_fence_mask,
                     FRAGMENTED=config.fragmented, RESIDENT_KV=config.resident_kv, ORDERED=config.ordered,
                     PACKED_DQ=config.packed_dq, REMATERIALIZE=config.rematerialize, OUTER_M=config.outer_m,
                     ASYNC_STATS=config.async_stats, Q_SPLITS=config.q_splits, REUSE_Q=config.reuse_q,
                     PINGPONG=config.pingpong, SPREAD_DQ=config.spread_dq, LOG2_LSE=config.log2_lse,
                     CACHE_SCORE_K=config.cache_score_k, TILE_MAJOR=config.tile_major,
                     PARTITION_LDS=config.partition_lds, FRONT_REGIONS=config.front_regions,
                     BRIDGE_REGIONS=config.bridge_regions, CLUSTER_DQ=config.cluster_dq,
                     DQ_SLICES=max(1, n // config.block_n // 16) if config.cluster_dq else 1, OCC1=config.occ1,
                     OCC1_K_BANDS=config.occ1_k_bands, OCC1_PREFETCH=config.occ1_prefetch, OCC1_SCHED=config.occ1_sched,
                     PHASE_IGLP=config.phase_iglp, OCC1_DQ_FIRST=config.occ1_dq_first,
                     OCC1_LOAD_AFTER_DK=config.occ1_load_after_dk, OCC1_PAD_K=config.occ1_pad_k, CAUSAL=False)
    constants["SPLIT_KV_STORES"] = config.occ1 and config.packed_dq and config.q_splits > 1
    constants["MERGE_STATS"] = config.merge_stats
    tail_splits = getattr(config, "tail_splits", 1)
    tail_base = tail_owners = 0
    if tail_splits > 1:
        from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _tail_partition
        tail_base, tail_owners = _tail_partition(config, b, hk, n, num_cus=192)
    constants.update(TAIL_SPLITS=tail_splits, TAIL_BASE=tail_base, TAIL_OWNERS=tail_owners)
    if tail_splits == 1:
        constants.update(TAIL_DK=None, TAIL_DV=None)
    constants.update(constants_overrides or {})
    signature = {name: "*bf16" for name in ("Q", "K", "V", "DO")}
    signature.update({name: "*fp32" for name in ("LSE", "Delta")})
    signature["DQA"] = "*bf16" if config.packed_dq else "*fp32"
    if config.merge_stats:
        signature["STATS_STRIDE"] = "i32"
    else:
        constants["STATS_STRIDE"] = 0
    signature.update({name: "*fp32" if config.q_splits > 1 else "*bf16" for name in ("DK", "DV")})
    if tail_splits > 1:
        signature.update(DK="*fp32", DV="*fp32", TAIL_DK="*bf16", TAIL_DV="*bf16")
    attrs = {(_delayed_bwd_kernel.arg_names.index(name), ): [("tt.divisibility", 16)] for name in signature}
    if config.occ1:
        # Match runtime specialization: these buffers have a known byte range.
        qe, ke = b * hq * n * 128, b * hk * n * 128
        sizes = dict(Q=qe * 2, K=ke * 2, V=ke * 2, DO=qe * 2, LSE=b * hq * n * 4,
                     Delta=b * hq * n * 4 * (2 if config.merge_stats else 1),
                     DQA=qe * (2 if config.packed_dq else 4) * constants["DQ_SLICES"],
                     DK=ke * (4 * config.q_splits if config.q_splits > 1 else 2),
                     DV=ke * (4 * config.q_splits if config.q_splits > 1 else 2))
        if tail_splits > 1:
            sizes.update(DK=tail_owners * config.block_n * 128 * 4 * tail_splits,
                         DV=tail_owners * config.block_n * 128 * 4 * tail_splits, TAIL_DK=ke * 2, TAIL_DV=ke * 2)
        for name, size in sizes.items():
            if size <= 2**31 - 1:
                attrs[(_delayed_bwd_kernel.arg_names.index(name), )].append(("tt.pointer_range", 32))
    return triton.compile(ASTSource(_delayed_bwd_kernel, signature, constants,
                                    attrs=attrs), target=GPUTarget("hip", "gfx1250", 32),
                          options={**_compiler_options(config, n), **(compile_options or {})})


def _attention_backward_isa_loop(assembly):
    import re

    lines = assembly.splitlines()
    labels = {}
    loops = []
    for index, line in enumerate(lines):
        label = re.match(r"^([.\w]+):", line)
        if label:
            labels[label[1]] = index
        branch = re.match(r"\s*s_(?:cbranch_\w+|branch)\s+([.\w]+)", line)
        if branch and labels.get(branch[1], index) < index:
            loops.append(lines[labels[branch[1]]:index + 1])
    return max(loops, key=lambda body: sum("v_wmma_" in line for line in body))


def _assert_occ1_scratch_outside_loop(assembly):
    import re

    # The non-causal VA_VDST anti-hint may leave a one-time spill outside the main loop;
    # scratch traffic inside the loop, or a larger spill, is still a regression.
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) <= 32
    assert not any("scratch_" in line for line in _attention_backward_isa_loop(assembly))


@pytest.mark.parametrize("spread_dq,log2_lse,cache_score_k", [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (True, True, False),
    (False, False, True),
    (False, True, True),
])
def test_attention_backward_fp32_dq_addressing(spread_dq, log2_lse, cache_score_k):
    import dataclasses
    import re
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    # FP32 dQ atomics must share one address VGPR with immediate offsets.
    # Otherwise each atomic rewrites the address and waits on s_wait_xcnt.
    hq, hk = (16, 16) if cache_score_k else (64, 8)
    config = dataclasses.replace(select_config(2048, 16 if cache_score_k else 8, hq, hk, num_cus=192,
                                               packed_dq=False), spread_dq=spread_dq, log2_lse=log2_lse,
                                 cache_score_k=cache_score_k, block_m=32 if cache_score_k else 64,
                                 q_splits=1 if cache_score_k else 3, front_regions=0 if cache_score_k else 1)
    kernel = _compile_attention_backward_kernel(config, (16 if cache_score_k else 8, hq, hk, 2048))
    memory_atomics = [
        line for line in kernel.asm["amdgcn"].splitlines() if re.match(r"\s*(?:buffer|global|flat)_atomic_", line)
    ]
    # Cluster dQ atomics use SE scope; split dK/dV partials keep device scope.
    assert memory_atomics and all("scope:SCOPE_SE" in line or "scope:SCOPE_DEV" in line for line in memory_atomics)
    loop = _attention_backward_isa_loop(kernel.asm["amdgcn"])
    atomics = [line for line in loop if "buffer_atomic_add_f32" in line]
    scope = "scope:SCOPE_SE" if config.cluster_dq else "scope:SCOPE_DEV"
    assert all(scope in line for line in atomics)
    assert (any("0x3fb8aa3b" in line for line in loop)) == (not log2_lse)
    assert len(atomics) == (16 if cache_score_k else 32)
    addresses = [re.search(r",\s*(v\d+)(?:\s*/\*(v\d+)\*/)?\s*,\s*s\[", line) for line in atomics]
    assert len({match[2] or match[1] for match in addresses}) == 1
    assert not any("s_wait_xcnt" in line for line in loop)
    assert sum("v_wmma_" in line for line in loop) == (80 if cache_score_k else 160)
    assert sum(bool(re.match(r"\s*ds_load", line)) for line in loop) == (136 if cache_score_k else 240)
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", kernel.asm["amdgcn"])[1]) <= 512
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", kernel.asm["amdgcn"])[1]) == 0


@pytest.mark.parametrize("shape,packed_dq", [((8, 64, 8, 16384), True), ((8, 64, 8, 16384), False),
                                             ((16, 16, 16, 1024), True), ((16, 16, 16, 1024), False)])
def test_attention_backward_partitioned_lds_assembly(shape, packed_dq):
    import re
    from pathlib import Path
    from triton.tlx.ops.kernels.flash_attn import gfx1250_bwd

    config = gfx1250_bwd._select_config_base(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    assert config.partition_lds
    kernel = _compile_attention_backward_kernel(config, shape)
    assembly, llir = kernel.asm["amdgcn"], kernel.asm["llir"]
    assert kernel.metadata.shared <= 327680
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) == 0
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 512
    loop = _attention_backward_isa_loop(assembly)
    assert sum("v_wmma_" in line for line in loop) == (160 if config.block_m == 64 else 80)
    assert sum(bool(re.match(r"\s*ds_load", line)) for line in loop) == (240 if config.block_m == 64 else 136)
    assert sum("s_barrier_wait -1" in line for line in loop) == 2
    assert "partitionDim = 1" in kernel.asm["ttgir"]
    # The dS seed constructs both physical piece pointers at its source
    # location. Every ring stage of each piece must stay in its own 64 KiB
    # LDS partition.
    lines = Path(gfx1250_bwd.__file__).read_text().splitlines()
    seed_line = next(i for i, line in enumerate(lines, 1) if "tlx.local_store(tlx.local_view(dsb, (step_start" in line)
    locations = re.findall(r"!(\d+) = !DILocation\(line: " + str(seed_line) + r",", llir)
    seed = [
        line for line in llir.splitlines() if any(
            re.search(r"!dbg !" + location + r"\b", line) for location in locations)
    ]
    bases = {int(value) for line in seed for value in re.findall(r"@global_smem, i32 (\d+)", line)}
    if not bases:
        # LLVM may fold the two piece pointers into one GEP:
        # @global_smem + piece * stride + offset, where piece is a single lane bit.
        defs = dict(re.findall(r"^\s*(%\d+) = (.*?), !dbg !\d+$", "\n".join(seed), re.M))
        smem, piece_offset = re.search(r"(%\d+) = getelementptr i8, ptr addrspace\(3\) @global_smem, i32 (%\d+)",
                                       "\n".join(seed)).groups()
        piece, stride = re.fullmatch(r"mul nuw nsw i32 (%\d+), (\d+)", defs[piece_offset]).groups()
        masked, shift = re.fullmatch(r"lshr exact i32 (%\d+), (\d+)", defs[piece]).groups()
        assert re.fullmatch(r"and i32 %\d+, " + str(1 << int(shift)), defs[masked])
        offset = int(re.search(r"ptr addrspace\(3\) " + smem + r", i32 (\d+)", "\n".join(seed))[1])
        bases = {offset, offset + int(stride)}
    assert len(bases) == 2
    piece_bytes = 3 * config.block_m * (config.block_n // 2) * 2 * 528 // 512
    partitions = [set(range(base // 65536, (base + piece_bytes - 1) // 65536 + 1)) for base in sorted(bases)]
    assert partitions[0].isdisjoint(partitions[1])
    assert all(base + piece_bytes <= kernel.metadata.shared for base in bases)


@pytest.mark.parametrize("packed_dq", [True, False])
def test_attention_backward_bridge_regions_assembly(packed_dq):
    import dataclasses
    import re
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    shape = (8, 64, 8, 16384)
    config = dataclasses.replace(select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq),
                                 front_regions=2, bridge_regions=2)
    kernel = _compile_attention_backward_kernel(config, shape)
    assembly = kernel.asm["amdgcn"]
    assert kernel.metadata.shared <= 327680
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) == 0
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 512
    loop = _attention_backward_isa_loop(assembly)
    assert sum("v_wmma_" in line for line in loop) == 160
    assert sum(bool(re.match(r"\s*ds_load", line)) for line in loop) == 240
    assert sum("s_barrier_wait -1" in line for line in loop) == 2
    regions = kernel.asm["llir"].split("call void @llvm.amdgcn.sched.barrier(i32 0)")
    assert len(regions) >= 24
    # Native WMMA blocks and their next-region LDS reads stay in separate
    # full-fence intervals. The final blocks need no next read.
    blocks = [region for region in regions if region.count("call <8 x float> @llvm.amdgcn.wmma") in (4, 8)]
    assert len(blocks) >= 16
    assert sum("ptr addrspace(3)" in block for block in blocks) >= 12


@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("bridge_regions", [3, 4])
def test_attention_backward_early_q_assembly(packed_dq, bridge_regions):
    import dataclasses
    from pathlib import Path
    import re
    from triton.tlx.ops.kernels.flash_attn import gfx1250_bwd

    shape = (16, 16, 16, 1024)
    config = dataclasses.replace(
        gfx1250_bwd._select_config_base(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq),
        bridge_regions=bridge_regions)
    kernel = _compile_attention_backward_kernel(config, shape)
    assembly = kernel.asm["amdgcn"]
    assert kernel.metadata.shared <= 327680
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 512
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) == 0
    loop = _attention_backward_isa_loop(assembly)
    assert sum("v_wmma_" in line for line in loop) == 80
    assert sum(bool(re.match(r"\s*ds_load", line)) for line in loop) == 136
    assert sum("s_barrier_wait -1" in line for line in loop) == 2
    assert not any("s_wait_xcnt" in line for line in loop)
    if not packed_dq:
        atomics = [line for line in loop if "buffer_atomic_add_f32" in line]
        addresses = [re.search(r",\s*(v\d+)(?:\s*/\*(v\d+)\*/)?\s*,\s*s\[", line) for line in atomics]
        assert len(atomics) == 16
        assert len({match[2] or match[1] for match in addresses}) == 1

    source = Path(gfx1250_bwd.__file__).read_text().splitlines()

    def marker(name):
        matches = [i for i, line in enumerate(source, 1) if line.strip() == "# " + name]
        assert len(matches) == 1, (name, matches)
        return matches[0]

    begin = marker("early-q-seed-begin")
    end = marker("early-q-seed-end")
    join_line = marker("early-q-front-join") + 1
    assert source[join_line - 1].strip() == "tlx.workgroup_barrier()"
    location = None
    seed_reads = []
    front_joins = []
    lookahead_reads = []
    lookahead_begin = marker("early-q-lookahead-begin")
    lookahead_end = marker("early-q-lookahead-end")
    for index, line in enumerate(loop):
        if line.lstrip().startswith(".loc"):
            match = re.search(r"gfx1250_bwd\.py:(\d+):", line)
            location = int(match[1]) if match else None
        if location is not None and begin < location < end and re.match(r"\s*ds_load", line):
            seed_reads.append(index)
        if location is not None and lookahead_begin < location < lookahead_end and re.match(r"\s*ds_load", line):
            lookahead_reads.append(index)
        if location == join_line and "s_barrier_wait -1" in line:
            front_joins.append(index)
    # The first panel moves across the existing front rendezvous. It adds
    # neither an operand read nor a workgroup barrier to the steady loop.
    assert len(seed_reads) == 4
    # LLVM may rotate the loop so its other rendezvous appears first in
    # assembly. Identify the front rendezvous by its source location.
    assert len(front_joins) == 1
    assert max(seed_reads) < front_joins[0]

    # Mode 4 loads exactly three further Q panels through its lookahead
    # branch. This also detects an earlier branch shadowing the new path.
    assert len(lookahead_reads) == (12 if bridge_regions == 4 else 0)


@pytest.mark.parametrize("changes,n", [
    ({}, 1536),
    ({}, 6144),
    ({"tile_major": False}, 1024),
    ({"block_n": 128}, 1024),
])
def test_attention_backward_cluster_validation(changes, n):
    import dataclasses
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import BackwardConfig, _compiler_options

    config = dataclasses.replace(BackwardConfig(tile_major=True, cluster_dq=True), **changes)
    with pytest.raises(ValueError, match="cluster_dq requires"):
        _compiler_options(config, n)


@pytest.mark.parametrize("n", [512, 1024, 2048, 4096, 8192])
@pytest.mark.parametrize("packed_dq", [False, True])
def test_attention_backward_cluster_assembly(n, packed_dq):
    import dataclasses
    import re
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    config = dataclasses.replace(select_config(1024, 16, 16, 16, num_cus=192, packed_dq=packed_dq), tile_major=True,
                                 cluster_dq=True)
    kernel = _compile_attention_backward_kernel(config, (1, 16, 16, n))
    # Keep the cluster launch fixed when isolating the atomic scope change.
    baseline = _compile_attention_backward_kernel(dataclasses.replace(config, cluster_dq=False), (1, 16, 16, n),
                                                  compile_options={"ctas_per_cga": (min(n // 256, 16), 1, 1)},
                                                  constants_overrides={"DQ_SLICES": max(1, n // 4096)})
    assembly = kernel.asm["amdgcn"]
    atomics = [line for line in assembly.splitlines() if re.match(r"\s*buffer_atomic_", line)]
    # With one Q split, the main kernel has only dQ atomics; dK/dV are stores.
    assert len(atomics) == (16 if packed_dq else 32)
    assert all("scope:SCOPE_SE" in line for line in atomics)
    # LLVM's existing instruction prefetch also uses SE scope. It is not an
    # atomic and must remain identical in the complete instruction comparison.
    memory_atomics = [line for line in assembly.splitlines() if re.match(r"\s*(?:buffer|global|flat)_atomic_", line)]
    assert sum("scope:SCOPE_SE" in line for line in memory_atomics) == len(atomics)
    assert kernel.metadata.shared == baseline.metadata.shared
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 512
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) == 0
    loop = _attention_backward_isa_loop(assembly)
    assert sum("v_wmma_" in line for line in loop) == 80
    assert sum(bool(re.match(r"\s*ds_load", line)) for line in loop) == 136
    assert sum("s_barrier_wait" in line for line in loop) == 2
    assert not any("s_wait_xcnt" in line for line in loop)

    def instructions(text):
        return [
            " ".join(re.sub(r"/\*.*?\*/", "", line).split("//")[0].split())
            for line in text.splitlines()
            if re.match(r"\s*(?:s_|v_|ds_|buffer_|flat_|global_|scratch_|tensor_|image_)\w", line)
        ]

    assert instructions(assembly) == [
        line.replace("scope:SCOPE_DEV", "scope:SCOPE_SE") if "buffer_atomic_" in line else line
        for line in instructions(baseline.asm["amdgcn"])
    ]


@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape", [(8, 64, 8, 2048), (8, 64, 8, 8192)])
def test_attention_backward_cluster_split_assembly(packed_dq, shape):
    import dataclasses
    import re
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base as select_config

    config = dataclasses.replace(select_config(shape[3], *shape[:3], num_cus=192, packed_dq=packed_dq), tile_major=True,
                                 cluster_dq=True)
    assert config.q_splits > 1
    kernel = _compile_attention_backward_kernel(config, shape)
    baseline = _compile_attention_backward_kernel(dataclasses.replace(config, cluster_dq=False), shape,
                                                  compile_options={"ctas_per_cga": (min(shape[3] // 256, 16), 1, 1)},
                                                  constants_overrides={"DQ_SLICES": max(1, shape[3] // 4096)})

    def instructions(text):
        return [
            " ".join(re.sub(r"/\*.*?\*/", "", line).split("//")[0].split())
            for line in text.splitlines()
            if re.match(r"\s*(?:s_|v_|ds_|buffer_|flat_|global_|scratch_|tensor_|image_)\w", line)
        ]

    assert kernel.metadata.shared == baseline.metadata.shared
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", kernel.asm["amdgcn"])[1]) <= 512
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", kernel.asm["amdgcn"])[1]) == 0
    new, old = instructions(kernel.asm["amdgcn"]), instructions(baseline.asm["amdgcn"])
    assert len(new) == len(old)
    changed = [(a, b) for a, b in zip(new, old) if a != b]
    # Only dQ atomics move to SE scope; the dK/dV split partials stay device scoped.
    assert changed and all(
        a.startswith("buffer_atomic_") and a == b.replace("scope:SCOPE_DEV", "scope:SCOPE_SE") for a, b in changed)
    atomics = [line for line in new if line.startswith("buffer_atomic_")]
    assert sum("scope:SCOPE_SE" in line for line in atomics) == len(changed)
    assert sum("scope:SCOPE_DEV" in line for line in atomics) > 0


def _attention_backward_occ1_config(packed_dq, *, q_splits=1):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import BackwardConfig

    return BackwardConfig(block_m=32, num_warps=4, stages=3, ordered=True, packed_dq=packed_dq, outer_m=64,
                          async_stats=True, queue_wmma=True, regalloc=True, q_splits=q_splits, waves_per_eu=1,
                          convert_block=8192 if q_splits > 1 and packed_dq else 4096, tile_major=True, cluster_dq=True,
                          occ1=True, occ1_k_bands=2, occ1_load_after_dk=True, occ1_pad_k=not packed_dq or q_splits == 1,
                          log2_lse=True, merge_stats=True)


def _attention_backward_occ1_pad_k(config):
    import dataclasses

    # Split packed kernels keep the unpadded K image; padding spills them.
    pad_k = not config.packed_dq or config.q_splits == 1 and config.tail_splits == 1
    return dataclasses.replace(config, occ1_pad_k=pad_k) if config.occ1 else config


@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape,q_splits", [
    ((1, 8, 2, 512), 3),
    ((1, 8, 2, 4096), 1),
    ((1, 8, 2, 8192), 1),
    ((1, 4, 4, 512), 2),
    ((1, 4, 4, 512), 3),
    ((1, 4, 4, 512), 4),
    ((1, 64, 8, 512), 2),
    ((1, 64, 8, 512), 3),
    ((1, 64, 8, 512), 4),
])
def test_attention_backward_occ1_assembly(shape, q_splits, packed_dq):
    import re

    config = _attention_backward_occ1_config(packed_dq, q_splits=q_splits)
    kernel = _compile_attention_backward_kernel(config, shape)
    assembly = kernel.asm["amdgcn"]
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 1024
    # TODO(T298388915): restore spill-free codegen for the admitted sizes below.
    expected_private = {
        ((1, 8, 2, 512), 3, False): 12,
        ((1, 8, 2, 4096), 1, False): 12,
        ((1, 8, 2, 8192), 1, False): 12,
        ((1, 4, 4, 512), 2, False): 12,
        ((1, 4, 4, 512), 3, False): 12,
        ((1, 4, 4, 512), 4, False): 12,
        ((1, 64, 8, 512), 2, False): 12,
        ((1, 64, 8, 512), 3, False): 12,
        ((1, 64, 8, 512), 4, False): 12,
    }.get((shape, q_splits, packed_dq), 0)
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) == expected_private
    assert kernel.metadata.shared == (215536 if config.occ1_pad_k else 211456)
    loop = _attention_backward_isa_loop(assembly)
    # One merged LSE/Delta request joins Q and dO; a fourth request stalls the issue.
    assert sum("tensor_load_to_lds" in line for line in loop) == 3
    if q_splits > 1:
        # Guaranteed prologue TDM issues must keep the two-stage lookahead;
        # a skippable prologue path previously clamped this wait to 0x1.
        tensor_waits = [
            int(value, 0) for line in loop for value in re.findall(r"s_wait_tensorcnt\s+(0x[0-9a-f]+|\d+)", line)
        ]
        assert 6 in tensor_waits
        assert 1 not in tensor_waits
    wmma = sum("v_wmma_" in line for line in loop)
    lds = sum(bool(re.match(r"\s*ds_load", line)) for line in loop)
    assert wmma == 320
    assert lds / wmma <= 0.80
    # The phase barrier must wait only for LDS, never for outstanding dQ stores.
    assert not any("s_wait_storecnt" in line for line in loop)
    assert not any("s_wait_xcnt" in line for line in loop)
    atomics = [line for line in loop if "buffer_atomic_" in line]
    assert len(atomics) == (32 if packed_dq else 64)
    assert all("scope:SCOPE_SE" in line for line in atomics)
    # Both phases reuse one address VGPR each; register-owned deltas are immediates.
    addresses = [re.search(r",\s*(v\d+)(?:\s*/\*(v\d+)\*/)?\s*,\s*s\[", line) for line in atomics]
    assert all(addresses)
    assert len({match[2] or match[1] for match in addresses}) <= 2
    if q_splits > 1:
        epilogue = [
            line for line in assembly.splitlines() if "buffer_atomic_add_f32" in line and "scope:SCOPE_DEV" in line
        ]
        if packed_dq:
            assert not epilogue
            assert "buffer_store_b" in assembly or "global_store_b" in assembly
        else:
            # FP32 retains the committed shared-partial atomic epilogue.
            assert len(epilogue) == 512


def test_attention_backward_occ1_war_flags_default_off():
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import BackwardConfig

    config = BackwardConfig()
    assert not config.occ1_dq_first
    assert not config.occ1_load_after_dk


@pytest.mark.parametrize("shape", [(16, 16, 16, 16384), (8, 64, 8, 8192)])
@pytest.mark.parametrize("packed_dq", [False, True])
def test_attention_backward_occ1_war_drain_assembly(shape, packed_dq):
    import dataclasses
    import re

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import select_config

    config = select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    builds = [
        _compile_attention_backward_kernel(dataclasses.replace(config, occ1_load_after_dk=enabled), shape)
        for enabled in (False, True)
    ]
    drains = []
    privates = []
    for kernel in builds:
        assembly = kernel.asm["amdgcn"]
        assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 1024
        privates.append(int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]))
        assert kernel.metadata.shared == (215536 if config.occ1_pad_k else 211456)
        loop = _attention_backward_isa_loop(assembly)
        drains.append(sum("s_wait_alu depctr_va_vdst(0)" in line for line in loop))
        assert not any("s_wait_xcnt" in line for line in loop)
        waits = [int(value, 0) for line in loop for value in re.findall(r"s_wait_tensorcnt\s+(0x[0-9a-f]+|\d+)", line)]
        assert 6 in waits
        assert 1 not in waits
    # Count instructions rather than matching source text or fixed line numbers.
    # TODO(T298388915): restore spill-free codegen for the admitted sizes below.
    assert tuple(privates) in {
        ((16, 16, 16, 16384), False): ((0, 12), (0, 16)),
        ((16, 16, 16, 16384), True): ((8, 0), ),
        ((8, 64, 8, 8192), False): ((8, 24), ),
        ((8, 64, 8, 8192), True): ((8, 8), ),
    }[(shape, packed_dq)]
    # The unpacked second build varies by one drain between runs, so admit both.
    expected_drains = {
        ((16, 16, 16, 16384), False): (14, (9, 10)),
        ((16, 16, 16, 16384), True): (14, (9, )),
        ((8, 64, 8, 8192), False): (14, (9, 10)),
        ((8, 64, 8, 8192), True): (14, (10, )),
    }[(shape, packed_dq)]
    assert drains[0] == expected_drains[0]
    assert drains[1] in expected_drains[1]


@pytest.mark.parametrize("shape,packed_dq,occ1", [
    ((16, 16, 16, 1024), False, True),
    ((16, 16, 16, 1024), True, True),
    ((8, 64, 8, 1024), False, True),
    ((8, 64, 8, 1024), True, True),
    ((16, 64, 8, 1024), False, True),
    ((16, 64, 8, 1024), True, True),
    ((16, 16, 16, 2048), False, True),
    ((16, 16, 16, 2048), True, True),
    ((8, 64, 8, 2048), False, True),
    ((8, 64, 8, 2048), True, True),
    ((16, 64, 8, 2048), False, True),
    ((16, 64, 8, 2048), True, True),
    ((16, 16, 16, 4096), False, True),
    ((16, 16, 16, 4096), True, True),
    ((8, 64, 8, 4096), False, True),
    ((8, 64, 8, 4096), True, True),
    ((16, 64, 8, 4096), False, True),
    ((16, 64, 8, 4096), True, True),
    ((16, 16, 16, 8192), False, True),
    ((16, 16, 16, 8192), True, True),
    ((8, 64, 8, 8192), False, True),
    ((8, 64, 8, 8192), True, True),
    ((16, 64, 8, 8192), False, True),
    ((16, 64, 8, 8192), True, True),
    ((16, 16, 16, 16384), False, True),
    ((16, 16, 16, 16384), True, True),
    ((8, 64, 8, 16384), False, True),
    ((8, 64, 8, 16384), True, True),
    ((15, 64, 8, 16384), False, True),
    ((15, 64, 8, 16384), True, True),
])
def test_attention_backward_occ1_selection(shape, packed_dq, occ1):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base, select_config

    config = select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    assert config.occ1 == occ1
    splits = 3 if shape[-1] == 1024 and shape[1] > shape[2] and tuple(shape) not in ((8, 64, 8, 1024),
                                                                                     (16, 64, 8, 1024)) else 1
    expected = _attention_backward_occ1_config(packed_dq, q_splits=splits) if occ1 else _select_config_base(
        shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    if tuple(shape) + (packed_dq, ) in ((8, 64, 8, 2048, False), (8, 64, 8, 2048, True), (16, 64, 8, 2048, False),
                                        (16, 64, 8, 2048, True), (8, 64, 8, 4096, False), (8, 64, 8, 4096, True)):
        expected = dataclasses.replace(expected, tail_splits=3)
    measured = {(8, 64, 8, 1024, False): (1, 3, 4096), (8, 64, 8, 1024, True):
                (1, 3, 4096), (16, 64, 8, 1024, False): (1, 3, 4096), (16, 64, 8, 1024, True): (1, 3, 4096),
                (16, 16, 16, 1024, False): (1, 2, 4096), (16, 16, 16, 4096, False): (1, 3, 4096),
                (16, 16, 16, 4096, True): (1, 2, 4096), (16, 64, 8, 4096, False): (1, 3, 4096), (16, 64, 8, 4096, True):
                (1, 3, 4096), (8, 64, 8, 8192, False): (1, 3, 4096), (8, 64, 8, 8192, True): (1, 3, 4096),
                (16, 64, 8, 8192, False): (1, 3, 4096), (16, 64, 8, 8192, True): (1, 3, 4096), (8, 64, 8, 16384, False):
                (1, 3, 4096), (8, 64, 8, 16384, True): (1, 3, 4096)}
    policy = measured.get(tuple(shape) + (packed_dq, ))
    if policy is not None:
        expected = dataclasses.replace(expected, q_splits=policy[0], tail_splits=policy[1], convert_block=policy[2])
    assert config == _attention_backward_occ1_pad_k(expected)


@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape,enabled", [
    ((8, 64, 8, 1024), True),
    ((16, 64, 8, 1024), True),
    ((8, 128, 16, 1024), True),
    ((16, 32, 4, 1024), True),
    ((1, 64, 8, 1024), False),
    ((2, 64, 8, 1024), False),
    ((4, 64, 8, 1024), False),
    ((9, 64, 8, 1024), False),
    ((8, 32, 8, 1024), False),
    ((8, 128, 8, 1024), False),
    ((8, 64, 8, 512), False),
])
def test_attention_backward_occ1_split_selection(shape, enabled, packed_dq):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base, select_config

    config = select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    if enabled:
        if tuple(shape) in ((8, 64, 8, 1024), (16, 64, 8, 1024)):
            assert config == _attention_backward_occ1_pad_k(
                dataclasses.replace(_attention_backward_occ1_config(packed_dq), tail_splits=3))
            assert config.convert_block == 4096
        else:
            assert config == _attention_backward_occ1_pad_k(_attention_backward_occ1_config(packed_dq, q_splits=3))
            assert config.convert_block == (8192 if packed_dq else 4096)
    else:
        assert config == _select_config_base(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    # The same shape falls below four split rounds on the larger offline device.
    assert select_config(1024, 8, 64, 8, num_cus=384,
                         packed_dq=packed_dq) == _select_config_base(1024, 8, 64, 8, num_cus=384, packed_dq=packed_dq)


@pytest.mark.parametrize("packed_dq", [False, True])
def test_attention_backward_occ1_selection_fallback(packed_dq):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _select_config_base, select_config

    for n in (512, 1024, 2048, 4096, 8192, 16384):
        assert select_config(n, packed_dq=packed_dq) == _select_config_base(n, packed_dq=packed_dq)
    for shape in ((1, 8, 8, 4096), (8, 64, 8, 1152), (16, 16, 16, 1536), (1, 64, 8, 2048), (2, 64, 8, 4096),
                  (1, 8, 1, 8192), (1, 2, 2, 16384)):
        args = (shape[-1], *shape[:3])
        assert select_config(*args, num_cus=192,
                             packed_dq=packed_dq) == _select_config_base(*args, num_cus=192, packed_dq=packed_dq)
    # One-split short MHA matches the base grid; 512 owners clear the split-fill guard.
    for shape in ((2, 16, 16, 2048), (1, 64, 8, 16384)):
        assert select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq).occ1


@pytest.mark.parametrize("packed_dq", [False, True])
@pytest.mark.parametrize("shape", [(16, 16, 16, 1024), (8, 64, 8, 1024), (16, 64, 8, 1024), (8, 64, 8, 2048),
                                   (16, 64, 8, 2048), (8, 64, 8, 4096), (1, 4, 4, 512), (2, 4, 4, 512), (1, 8, 1, 512),
                                   (2, 8, 1, 512)])
def test_attention_backward_occ1_tail_assembly(shape, packed_dq):
    import dataclasses
    import re

    config = _attention_backward_occ1_pad_k(
        dataclasses.replace(_attention_backward_occ1_config(packed_dq), tail_splits=3))
    kernel = _compile_attention_backward_kernel(config, shape)
    assembly = kernel.asm["amdgcn"]
    assert int(re.search(r"\.vgpr_count:\s*(\d+)", assembly)[1]) <= 1024
    # TODO(T298388915): restore spill-free codegen for the admitted sizes below.
    expected_private = {
        ((16, 16, 16, 1024), False): 20,
        ((16, 16, 16, 1024), True): 0,
        ((8, 64, 8, 1024), False): 24,
        ((8, 64, 8, 1024), True): 8,
        ((16, 64, 8, 1024), False): 24,
        ((16, 64, 8, 1024), True): 8,
        ((8, 64, 8, 2048), False): 24,
        ((8, 64, 8, 2048), True): 8,
        ((16, 64, 8, 2048), False): 24,
        ((16, 64, 8, 2048), True): 8,
        ((8, 64, 8, 4096), False): 24,
        ((8, 64, 8, 4096), True): 8,
        ((1, 4, 4, 512), False): 20,
        ((1, 4, 4, 512), True): 0,
        ((2, 4, 4, 512), False): 12,
        ((2, 4, 4, 512), True): 0,
        ((1, 8, 1, 512), False): 20,
        ((1, 8, 1, 512), True): 0,
        ((2, 8, 1, 512), False): 20,
        ((2, 8, 1, 512), True): 0,
    }[(shape, packed_dq)]
    assert int(re.search(r"\.private_segment_fixed_size:\s*(\d+)", assembly)[1]) == expected_private
    assert kernel.metadata.shared == (215536 if config.occ1_pad_k else 211456)
    loop = _attention_backward_isa_loop(assembly)
    waits = [int(x, 0) for line in loop for x in re.findall(r"s_wait_tensorcnt\s+(0x[0-9a-f]+|\d+)", line)]
    assert 6 in waits and 1 not in waits
    assert sum("v_wmma_" in line for line in loop) == 320
    assert all("scope:SCOPE_SE" in line for line in loop if "buffer_atomic_" in line)
    assert not any("SCOPE_DEV" in line and "atomic_" in line for line in assembly.splitlines())


@pytest.mark.parametrize("shape,packed_dq", [((8, 64, 8, 2048), False), ((8, 64, 8, 2048), True),
                                             ((16, 64, 8, 2048), False), ((16, 64, 8, 2048), True),
                                             ((8, 64, 8, 4096), False), ((8, 64, 8, 4096), True)])
def test_attention_backward_occ1_tail_selection(shape, packed_dq):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import select_config

    config = select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    assert config == _attention_backward_occ1_pad_k(
        dataclasses.replace(_attention_backward_occ1_config(packed_dq), tail_splits=3))
    assert config.q_splits == 1 and config.convert_block == 4096
    assert select_config(shape[-1], *shape[:3], num_cus=384, packed_dq=packed_dq).tail_splits == 1


@pytest.mark.parametrize("b,hk,n", [(3, 16, 1024), (6, 8, 2048), (3, 8, 4096)])
def test_attention_backward_occ1_tail_exact_round_rejected(b, hk, n):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _tail_partition

    config = dataclasses.replace(_attention_backward_occ1_config(False), tail_splits=3)
    with pytest.raises(ValueError, match="nonempty dispatch tail"):
        _tail_partition(config, b, hk, n, num_cus=192)


@pytest.mark.parametrize("num_cus,expected", [(192, (1920, 128)), (96, (2016, 32))])
def test_attention_backward_occ1_tail_partition_num_cus(num_cus, expected):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import _tail_partition

    # B=16, HK=8, N=4096: 2048 KV owners; the tail is the final partial round.
    config = dataclasses.replace(_attention_backward_occ1_config(False), tail_splits=3)
    assert _tail_partition(config, 16, 8, 4096, num_cus=num_cus) == expected


@pytest.mark.parametrize("shape,packed_dq,q_splits,tail_splits,convert_block", [((16, 16, 16, 2048), False, 1, 1, 4096),
                                                                                ((16, 16, 16, 2048), True, 1, 1, 4096),
                                                                                ((16, 16, 16, 4096), False, 1, 3, 4096),
                                                                                ((16, 16, 16, 4096), True, 1, 2, 4096),
                                                                                ((16, 64, 8, 4096), False, 1, 3, 4096),
                                                                                ((16, 64, 8, 4096), True, 1, 3, 4096),
                                                                                ((8, 64, 8, 8192), False, 1, 3, 4096),
                                                                                ((8, 64, 8, 8192), True, 1, 3, 4096),
                                                                                ((16, 64, 8, 8192), False, 1, 3, 4096),
                                                                                ((16, 64, 8, 8192), True, 1, 3, 4096),
                                                                                ((8, 64, 8, 16384), False, 1, 3, 4096),
                                                                                ((8, 64, 8, 16384), True, 1, 3, 4096)])
def test_attention_backward_occ1_dispatch_tail_selection(shape, packed_dq, q_splits, tail_splits, convert_block):
    import dataclasses

    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import select_config

    config = select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq)
    expected = dataclasses.replace(_attention_backward_occ1_config(packed_dq, q_splits=q_splits),
                                   tail_splits=tail_splits, convert_block=convert_block)
    assert config == _attention_backward_occ1_pad_k(expected)
    # Each additional policy is measured on exactly the explicit 192-CU tuple.
    other = select_config(shape[-1], *shape[:3], num_cus=384, packed_dq=packed_dq)
    assert other.q_splits == 1 and other.tail_splits == 1
    for batch in (shape[0] - 1, shape[0] + 1):
        other = select_config(shape[-1], batch, shape[1], shape[2], num_cus=192, packed_dq=packed_dq)
        assert other.q_splits == 1 and other.tail_splits == 1


def _attention_backward_causal_config(packed_dq, q_splits=1):
    import dataclasses

    return dataclasses.replace(_attention_backward_occ1_config(packed_dq, q_splits=q_splits),
                               occ1_k_bands=0 if q_splits == 4 else 1)


@pytest.mark.parametrize("shape,splits", [
    ((16, 16, 16, 2048), 1),
    ((8, 64, 8, 1024), 1),
    ((16, 64, 8, 1024), 2),
    ((8, 64, 8, 2048), 2),
    ((8, 64, 8, 4096), 1),
    ((8, 64, 8, 8192), 2),
    ((8, 64, 8, 16384), 4),
    ((12, 64, 8, 1024), 1),
])
@pytest.mark.parametrize("packed_dq", [False, True])
def test_attention_backward_causal_split_selection(shape, splits, packed_dq):
    from triton.tlx.ops.kernels.flash_attn.gfx1250_bwd import select_config

    config = select_config(shape[-1], *shape[:3], num_cus=192, packed_dq=packed_dq, causal=True)
    assert config == _attention_backward_causal_config(packed_dq, splits)


@triton.jit
def _amd_hip_utils_kernel(Time, Id):
    offsets = tl.arange(0, 64)
    start = tl.extra.hip.memrealtime()
    tl.store(Time + offsets, start)
    tl.store(Time + 64 + offsets, tl.extra.hip.memrealtime())
    tl.store(Id + offsets, tl.extra.hip.smid())


@pytest.mark.parametrize("target,time_intrinsic,time_insn,hwreg", [
    (GFX942, "llvm.amdgcn.s.memrealtime", "s_memrealtime", 4 | (8 << 6) | (7 << 11)),
    (GFX950, "llvm.amdgcn.s.memrealtime", "s_memrealtime", 4 | (8 << 6) | (7 << 11)),
    (GPUTarget("hip", "gfx1100", 32), "llvm.amdgcn.s.sendmsg.rtn.i64", "s_sendmsg_rtn_b64", 23 | (10 << 6) | (3 << 11)),
    (GPUTarget("hip", "gfx1200", 32), "llvm.amdgcn.s.sendmsg.rtn.i64", "s_sendmsg_rtn_b64", 23 | (10 << 6) | (3 << 11)),
    (GFX1250, "llvm.amdgcn.s.sendmsg.rtn.i64", "s_sendmsg_rtn_b64", 23 | (10 << 6) | (3 << 11)),
])
def test_amd_hip_utils_use_intrinsics(target, time_intrinsic, time_insn, hwreg):
    compiled = compile_for_target(_amd_hip_utils_kernel, signature={"Time": "*i64", "Id": "*i32"}, constexprs={},
                                  target=target)
    llir = compiled.asm["llir"]
    # Both impure timer reads survive; neither helper uses inline assembly.
    assert sum(f"call i64 @{time_intrinsic}(" in line for line in llir.splitlines()) == 2
    assert f"@llvm.amdgcn.s.getreg(i32 {hwreg})" in llir
    assert "asm " not in llir
    amdgcn = compiled.asm["amdgcn"]
    assert amdgcn.count(time_insn) == 2
    assert "s_getreg_b32" in amdgcn
    # LLVM inserts the counter wait the old inline asm spelled out.
    assert "s_waitcnt" in amdgcn or "s_wait_kmcnt" in amdgcn
