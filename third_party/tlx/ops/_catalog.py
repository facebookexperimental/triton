"""Op catalog and dispatch."""

from __future__ import annotations

import dataclasses
import functools
import importlib
from typing import Any, Callable, Mapping, Optional


class UnsupportedOp(RuntimeError):
    """No catalog entry for this op on the current target."""


class UnsupportedBackward(UnsupportedOp):
    """The selected op implementation has no autograd support."""


class InvalidInput(ValueError):
    """An entry exists but cannot handle these inputs."""


def tpmoe_mxfp4_accepts(T, H, topk, experts, world):
    """The envelope of ``tpmoe_mxfp4`` that its tests cover (the catalog and the kernel-level entry point
    both check it): H = 4096 (rows of 4096 / world columns a rank, reduced in ``moe_finalize_sharded``'s pinned
    layouts), world 2, 4 or 8, top 1-8 of 32 to 256 experts (a power of two), 1-64 tokens."""
    return (1 <= T <= 64 and H == 4096 and world in (2, 4, 8) and 1 <= topk <= 8 and 32 <= experts <= 256
            and experts & (experts - 1) == 0)


def mm_all_reduce_norm_residual_norm_accepts(T, H, K, world, route=False):
    """The envelope of ``mm_all_reduce_norm_residual_norm`` that its tests cover (the catalog and the kernel-level entry
    point both check it): 1-64 rows (the receive buffers hold 64), world 2, 4 or 8, and (H, K) of (4096, 512),
    (4096, 1024) or (8192, 1024) (one CTA per 32 output columns, a boundary row per CTA past the reducers; tl.arange
    over the ranks and the input columns needs powers of two, and the boundary's row layout H / 512 elements a lane);
    with ``route``, (8192, 1024) (the route's roles need 256 CTAs and a 4096-wide pooler over H = 8192)."""
    shapes = ((8192, 1024), ) if route else ((4096, 512), (4096, 1024), (8192, 1024))
    return 1 <= T <= 64 and world in (2, 4, 8) and (H, K) in shapes


@dataclasses.dataclass(frozen=True)
class OpSpec:
    op: str
    arch: str  # must equal Target.key
    variant: str  # label only; not a dispatch input, not user visible
    impl: str  # "absolute.module:attr", imported on first use
    dtypes: frozenset = frozenset()  # bare torch names, so the table needs no torch
    accepts: Optional[Callable[[Mapping[str, Any]], bool]] = None
    requires: frozenset = frozenset()
    supports_backward: bool = False
    default_space: str = "heuristic"  # used when the caller passes space=None
    invariant_vocab: frozenset = frozenset()  # canonical dim names a BitwiseInvarianceSpec may use
    enforces_invariance: bool = False  # the impl prunes schedules per the resolved spec
    supports_window: bool = False  # flash_attn_varlen: the impl takes max_seqlen_k= and window_size=
    supports_router_out: bool = False  # norm_residual_norm: the impl takes router_out=
    supports_pre_norm_bf16: bool = False  # muse_decode_monokernel: the impl takes pre_norm_bf16= (the final norm)
    launch_plan_impl: Optional[str] = None  # "module:attr" returning a LaunchPlan, where one exists

    def __str__(self) -> str:
        return f"{self.op}/{self.arch} ({self.variant})"


_FP16 = frozenset({"float16", "bfloat16"})
_BF16 = frozenset({"bfloat16"})

# Per-op dim vocabularies for BitwiseInvarianceSpec. Parallel dims tile the
# output; reduction dims order the accumulation. TorchTLX catalog entries take
# no spec (they have no public wrapper) and keep the empty default.
_GEMM_DIMS = frozenset({"M", "N", "K"})
_GROUPED_GEMM_DIMS = frozenset({"G", "M", "N", "K"})
_ATTN_DIMS = frozenset({"B", "H", "SQ", "SKV", "D"})
_VARLEN_DIMS = frozenset({"TQ", "TKV", "H", "D"})
_HSTU_DIMS = frozenset({"B", "LQ", "LKV", "H", "D"})
_KDA_DIMS = frozenset({"T", "H", "D"})
_ROW_DIMS = frozenset({"T", "D"})


def _linear_rowscale_accepts(d):
    # TMA needs 16-byte rows (K, N multiples of 8); x and the weight ring share one CTA's shared memory.
    return 0 < d["K"] <= 512 and d["K"] % 8 == 0 and d["N"] > 0 and d["N"] % 8 == 0


def _tma_mm_accepts(d):
    # Shared by sm100 and sm107. TMA needs nonzero 16-byte-aligned descriptor row strides, unit inner strides and
    # 16-byte-aligned bases. Checked against the real strides, not M/N/K: a column-major operand is fed to its
    # descriptor transposed, which moves the constraint to another dim.
    return (all(s > 0 and s * d["elem_bytes"] % 16 == 0 for s in d["row_strides"])
            and all(s == 1 for s in d["inner_strides"]) and all(p % 16 == 0 for p in d["base_ptrs"]))


def _qk_norm_rope_kv_cache_accepts(d):
    # Shared by gfx950 and sm100 so the op accepts the same shapes on both. A gfx950 program holds a token's q and k
    # heads: power-of-two tiles of at most 4096 elements each.
    return (all(n > 0 and n & (n - 1) == 0 for n in (d["HQ"], d["HK"], d["D"])) and 16 <= d["D"] <= 256
            and d["HQ"] * d["D"] <= 4096 and d["HK"] * d["D"] <= 4096)


def _pow2(x):
    return 1 << (x - 1).bit_length()


def _paged_decode_gfx950_accepts(d):
    # The kernel pads QLEN and GROUP to powers of two (GROUP to at least 16 // QLEN) and supports at most 64 padded
    # rows; QLEN=5, GROUP=12 has 60 real rows but pads to 8 x 16.
    qlen, group = d["QLEN"], d["GROUP"]
    # Per-tensor FP8 scales on 4-D caches only, causal rows, automatic splits, int32 block tables.
    if (d.get("PER_HEAD_SCALES") or not d.get("CAUSAL", True) or d.get("SPLITS") is not None or d.get("BT_INT64")
            or (d.get("KV_FP8") and d.get("KV_NDIM") == 5)):
        return False
    return (d["HEAD_DIM"] in (64, 128) and 1 <= qlen <= 8 and group >= 1
            and _pow2(qlen) * max(16 // _pow2(qlen), _pow2(group)) <= 64)


def _grouped_mm_sm90_accepts(d):
    # 64-wide K chunks and 128- or 256-wide column tiles; the producer forms the groups' tile prefix sums in
    # registers; TMA reads a and b, whose data must start on a 16-byte boundary. A single K chunk (K = 64) compiles to
    # accumulator layout conversions whose scratch no longer fits beside the operand ring.
    return (0 < d["G"] <= 1024 and d["K"] >= 128 and d["K"] % 64 == 0 and d["N"] > 0 and d["N"] % 128 == 0
            and all(ptr % 16 == 0 for ptr in d["base_ptrs"]))


def _paged_decode_packed_fp8_accepts(d):
    """Packed 5-D FP8 K/V (per-head or per-tensor scales), D 64/128, no output gate."""
    return (d.get("KV_NDIM") == 5 and bool(d.get("KV_FP8")) and d.get("HEAD_DIM") in (64, 128)
            and not d.get("OUT_GATE"))


def _paged_decode_gfx1250_accepts(d):
    if d.get("KV_FP8"):
        return _paged_decode_packed_fp8_accepts(d)
    return (d.get("HEAD_DIM") == 64 and d.get("PAGE_SIZE") == 64 and d.get("QLEN") in (1, 7, 8) and d.get("GROUP") == 8
            and d.get("KV_LAYOUT", "HND") == "HND" and d.get("CAUSAL", True) and d.get("SPLITS") is None
            and not d.get("OUT_GATE") and not d.get("BT_INT64"))


_NORM_MODULES = {
    'sm100': ['layernorm', 'layernorm_add', 'rmsnorm', 'norm_fwd', 'norm_bwd', 'norm_backward_from_normalized'],
    '_softmax': ['softmax', 'softmax_fwd', 'softmax_bwd'], '_fp4': [
        'layernorm_mxfp4', 'rmsnorm_mxfp4', 'layernorm_nvfp4_quantize', 'rmsnorm_nvfp4_quantize',
        'layernorm_nvfp4_quantize_inplace', 'nvfp4_quantize_normalized', 'layernorm_nvfp4_quantize_q0_jagged_transpose',
        'layernorm_nvfp4_quantize_q0_jagged_transpose_inplace', 'compute_norm_nvfp4_global_scale'
    ], '_fp4_bwd': ['layernorm_nvfp4_backward_from_x_norm_padded_dy'], '_mxfp8': [
        'norm_quant_mxfp8_fwd', 'rmsnorm_mxfp8_quantize', 'layernorm_mxfp8_quantize',
        'layernorm_mxfp8_quantize_numerics_preserving', 'layernorm_mxfp8_with_backward',
        'layernorm_mxfp8_gdpa_with_backward', 'layernorm_mxfp8_gdpa_precomputed_no_normalized',
        'rmsnorm_mxfp8_quantize_3232_2pass'
    ], '_mxfp8_bwd': [
        'rmsnorm_backward', 'rmsnorm_backward_from_x_norm', 'layernorm_backward', 'layernorm_backward_from_x_norm',
        'rmsnorm_backward_quantize_dx_mxfp8', 'rmsnorm_backward_quantize_dx_mxfp8_precomputed',
        'rmsnorm_backward_quantize_dx_mxfp8_bf16_precomputed',
        'rmsnorm_backward_quantize_dx_mxfp8_from_output_recompute_q_precomputed'
    ], 'gfx950': ['rmsnorm', 'norm_fwd']
}
_NORM_ARCHES = {'sm100': ('sm90', 'sm100'), '_softmax': ('sm90', 'sm100'), 'gfx950': ('gfx950', )}
_NORM_AUTOGRAD = frozenset([
    'layernorm', 'layernorm_add', 'rmsnorm', 'softmax', 'layernorm_mxfp8_with_backward',
    'layernorm_mxfp8_gdpa_with_backward'
])

# A static table, not decorator self-registration: `impl` stays a string so
# `import triton.tlx` never imports a kernel module or builds autotune configs.
# A missing (op, arch) is deferred, not an error -- the op raises on that arch.
CATALOG: tuple[OpSpec, ...] = (
    OpSpec(
        op="paged_prefill",
        arch="gfx1250",
        variant="tdm_wmma",
        impl="triton.tlx.ops.kernels.paged_prefill.gfx1250:paged_prefill",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_BF16,
    ),
    OpSpec(
        op="mm",
        arch="sm80",
        variant="pipelined_split_k",
        impl="triton.tlx.ops.kernels.mm.sm80:mm",
        invariant_vocab=_GEMM_DIMS,
        enforces_invariance=True,
        dtypes=_FP16,
        # No `accepts`: operands are read through explicit strides, so any layout and alignment works.
        requires=frozenset(),
        # Measures the cost model's four best configs on the first call per shape (a few seconds).
        default_space="curated",
    ),
    OpSpec(
        op="mm",
        arch="sm90",
        variant="ws_cooperative",
        impl="triton.tlx.ops.kernels.mm.sm90:mm",
        invariant_vocab=_GEMM_DIMS,
        enforces_invariance=True,
        dtypes=_FP16,
        accepts=lambda d: all(s * d["elem_bytes"] % 16 == 0 for s in d["row_strides"]),
        requires=frozenset({"tma"}),
        # The full space is only 8 configs (seconds to tune) and beats the heuristic on tall shapes.
        default_space="full",
    ),
    OpSpec(
        op="mm",
        arch="sm100",
        variant="ws",
        impl="triton.tlx.ops.kernels.mm.sm100:mm",
        invariant_vocab=_GEMM_DIMS,
        enforces_invariance=True,
        dtypes=_FP16,
        accepts=_tma_mm_accepts,
        requires=frozenset({"tma", "tmem"}),
        # The heuristic config trails the tuned space (up to ~4x on small shapes,
        # ~5% on 784x3272x147456), so default to the tuned configs; callers opt
        # into "heuristic" for a fast first call.
        default_space="full",
    ),
    OpSpec(
        op="mm",
        arch="sm107",
        variant="ws",
        impl="triton.tlx.ops.kernels.mm.sm107:mm",
        invariant_vocab=_GEMM_DIMS,
        enforces_invariance=True,
        dtypes=_FP16,
        accepts=_tma_mm_accepts,
        requires=frozenset({"tma", "tmem"}),
        default_space="full",
    ),
    OpSpec(
        op="mm",
        arch="gfx942",
        variant="direct_load",
        impl="triton.tlx.ops.kernels.mm.gfx942:mm",
        invariant_vocab=_GEMM_DIMS,
        enforces_invariance=True,
        dtypes=_FP16,
        # No `accepts`: operands are read through explicit strides rather than a
        # descriptor, so there is no alignment rule to fail. This arch therefore
        # admits shapes sm100 declines -- see kernels/mm/_shapes.py.
        requires=frozenset(),
    ),
    OpSpec(
        op="int4_embedding",
        arch="sm90",
        variant="gather_dequant",
        impl="triton.tlx.ops.kernels.int4_embedding.sm90:int4_embedding",
        dtypes=frozenset({"uint8"}),
        accepts=lambda d: d["D"] == 64 and all(p % 16 == 0 for p in d["base_ptrs"]),
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_bias_grad",
        arch="sm100",
        variant="ws_wgrad_bias",
        impl="triton.tlx.ops.kernels.mm_bias_grad.sm100:mm_bias_grad",
        dtypes=frozenset({"bfloat16"}),
        accepts=lambda d: all(s * d["elem_bytes"] % 16 == 0 for s in d["row_strides"]) and all(p % 16 == 0
                                                                                               for p in d["base_ptrs"]),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="mm_fp32",
        arch="sm100",
        variant="ws_bf16_planes",
        impl="triton.tlx.ops.kernels.mm_fp32.sm100:mm_fp32",
        dtypes=frozenset({"float32", "bfloat16"}),
        # The kernel reads bf16 planes through TMA: each plane's inner extent and row stride must be 16-byte
        # multiples and its base 16-byte aligned (FP32 operands are split into fresh, aligned planes).
        accepts=lambda d: all(n % 8 == 0 and s % 8 == 0 and p % 16 == 0 for n, s, p in d["planes"]),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="addmm",
        arch="sm80",
        variant="persistent_cp_async",
        impl="triton.tlx.ops.kernels.addmm.sm80:addmm",
        invariant_vocab=_GEMM_DIMS,
        dtypes=_BF16,
        # The (N,)-bias form on row-major operands; the implementation checks the tile limits on M, N and K.
        requires=frozenset(),
    ),
    OpSpec(
        op="addmm",
        arch="gfx942",
        variant="fused_gemm",
        impl="triton.tlx.ops.kernels.addmm.gfx942:addmm",
        invariant_vocab=_GEMM_DIMS,
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        op="addmm",
        arch="gfx950",
        variant="fused_gemm",
        impl="triton.tlx.ops.kernels.addmm.gfx950:addmm",
        invariant_vocab=_GEMM_DIMS,
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        op="addmm",
        arch="sm90",
        variant="tma_ws",
        impl="triton.tlx.ops.kernels.addmm.sm90:addmm",
        dtypes=_FP16,
        # Warp-specialized TMA kernel with a direct-load fallback, so no
        # alignment rule to fail and no TMA requirement.
        requires=frozenset(),
        default_space="full",
    ),
    OpSpec(
        op="addmm_mul_add",
        arch="sm90",
        variant="tma_ws",
        impl="triton.tlx.ops.kernels.fused.addmm_mul_add.sm90:addmm_mul_add",
        dtypes=_FP16,
        requires=frozenset({"tma"}),
    ),
    OpSpec(
        op="addmm_mul_add_launch",
        arch="sm90",
        variant="tma_ws",
        impl="triton.tlx.ops.kernels.fused.addmm_mul_add.sm90:addmm_mul_add_launch",
        dtypes=_FP16,
        requires=frozenset({"tma"}),
    ),
    OpSpec(
        op="addmm",
        arch="sm100",
        variant="tma_ws",
        impl="triton.tlx.ops.kernels.addmm.sm100:addmm",
        dtypes=_FP16,
        # Warp-specialized TMA kernel with a direct-load fallback, so no
        # alignment rule to fail and no TMA/TMEM requirement.
        requires=frozenset(),
    ),
    OpSpec(
        op="mm",
        arch="gfx950",
        variant="heuristic",
        impl="triton.tlx.ops.kernels.mm.gfx950:mm",
        invariant_vocab=_GEMM_DIMS,
        enforces_invariance=True,
        # LocalSplitU and persistent plans remain FP16-only; the register and
        # general LDS paths also support BF16 and validate their own plans.
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        op="grouped_gemm",
        arch="sm100",
        variant="ws",
        impl="triton.tlx.ops.kernels.grouped_gemm.sm100:grouped_gemm",
        invariant_vocab=_GROUPED_GEMM_DIMS,
        dtypes=frozenset({"float16"}),
        accepts=lambda d: all(stride * d["elem_bytes"] % 16 == 0
                              for stride in d["row_strides"]) and all(ptr % 16 == 0 for ptr in d["base_ptrs"]),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="grouped_gemm",
        arch="sm107",
        variant="ws",
        impl="triton.tlx.ops.kernels.grouped_gemm.sm107:grouped_gemm",
        invariant_vocab=_GROUPED_GEMM_DIMS,
        dtypes=frozenset({"float16", "bfloat16"}),
        accepts=lambda d: all(stride * d["elem_bytes"] % 16 == 0
                              for stride in d["row_strides"]) and all(ptr % 16 == 0 for ptr in d["base_ptrs"]),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="mm_mxfp",
        arch="sm100",
        variant="ws_mxfp8",
        impl="triton.tlx.ops.kernels.mm_mxfp.sm100:mm_mxfp",
        invariant_vocab=_GEMM_DIMS,
        dtypes=frozenset({"float8_e4m3fn"}),
        # Row strides are 128-aligned by the M/N/K contract; only the bases vary.
        accepts=lambda d: all(ptr % 16 == 0 for ptr in d["base_ptrs"]),
        requires=frozenset({"tma", "tmem"}),
        default_space="full",
    ),
    OpSpec(
        op="mm_mxfp",
        arch="gfx950",
        variant="scaled_mfma",
        impl="triton.tlx.ops.kernels.mm_mxfp.gfx950:mm_mxfp",
        invariant_vocab=_GEMM_DIMS,
        dtypes=frozenset({"float8_e4m3fn", "float4_e2m1fn_x2", "uint8"}),
        # A generic load path handles unaligned base pointers. The fast LDS
        # path checks its descriptor span and pointer alignment at launch.
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_mxfp_launch",
        arch="gfx950",
        variant="scaled_mfma",
        impl="triton.tlx.ops.kernels.mm_mxfp.gfx950:mm_mxfp_launch",
        dtypes=frozenset({"float8_e4m3fn"}),
        # Each explicit config checks the alignment its kernel needs.
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_mxfp_configs",
        arch="gfx950",
        variant="scaled_mfma",
        impl="triton.tlx.ops.kernels.mm_mxfp.gfx950:mm_mxfp_configs",
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_fp8",
        arch="gfx950",
        variant="rowwise_mfma",
        impl="triton.tlx.ops.kernels.mm_fp8.gfx950:mm_fp8",
        invariant_vocab=_GEMM_DIMS,
        dtypes=frozenset({"float8_e4m3fn"}),
        accepts=lambda d: d["K"] > 0 and d["K"] % 128 == 0,
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_mxfp",
        arch="gfx1250",
        variant="persistent_tdm",
        impl="triton.tlx.ops.kernels.mm_mxfp.gfx1250:mm_mxfp",
        launch_plan_impl="triton.tlx.ops.kernels.mm_mxfp.gfx1250:_mm_mxfp_launch_plan",
        invariant_vocab=_GEMM_DIMS,
        dtypes=frozenset({"float8_e4m3fn"}),
        # TDM descriptors need 16-byte-aligned bases; row strides follow from
        # the K contract.
        accepts=lambda d: all(ptr % 16 == 0 for ptr in d["base_ptrs"]),
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_mxfp6",
        arch="sm100",
        variant="ws_mxfp6",
        impl="triton.tlx.ops.kernels.mm_mxfp6.sm100:mm_mxfp6",
        dtypes=frozenset({"uint8"}),
        # Row strides are 128-aligned by the M/N/K contract; only the bases vary.
        accepts=lambda d: all(ptr % (32 if i in (0, 2) else 16) == 0 for i, ptr in enumerate(d["base_ptrs"])),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="mm_mxfp6",
        arch="gfx950",
        variant="native_scaled_mfma",
        impl="triton.tlx.ops.kernels.mm_mxfp6.gfx950:mm_mxfp6",
        invariant_vocab=_GEMM_DIMS,
        dtypes=frozenset({"uint8"}),
        requires=frozenset(),
    ),
    OpSpec(
        op="grouped_gemm_mxfp8",
        arch="sm100",
        variant="ws_persistent_mxfp8",
        impl="triton.tlx.ops.kernels.grouped_gemm_mxfp.sm100:grouped_gemm_mxfp8",
        invariant_vocab=_GROUPED_GEMM_DIMS,
        dtypes=frozenset({"float8_e4m3fn"}),
        accepts=lambda d: all(row_bytes % 16 == 0 for row_bytes in d["row_bytes"]) and all(ptr % 16 == 0
                                                                                           for ptr in d["base_ptrs"]),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="grouped_gemm_mxfp8",
        arch="gfx950",
        variant="persistent_warp_pipeline_mxfp8",
        impl="triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx950:grouped_gemm_mxfp8",
        invariant_vocab=_GROUPED_GEMM_DIMS,
        dtypes=frozenset({"float8_e4m3fn"}),
        accepts=lambda d: all(row_bytes % 16 == 0 for row_bytes in d["row_bytes"]) and all(ptr % 16 == 0
                                                                                           for ptr in d["base_ptrs"]),
        requires=frozenset(),
    ),
    OpSpec(
        op="grouped_gemm",
        arch="gfx950",
        variant="heuristic",
        impl="triton.tlx.ops.kernels.grouped_gemm.gfx950:grouped_gemm",
        invariant_vocab=_GROUPED_GEMM_DIMS,
        dtypes=frozenset({"float16"}),
        requires=frozenset(),
    ),
    OpSpec(
        op="grouped_gemm",
        arch="gfx1250",
        variant="persistent_tdm",
        impl="triton.tlx.ops.kernels.grouped_gemm.gfx1250:grouped_gemm",
        launch_plan_impl="triton.tlx.ops.kernels.grouped_gemm.gfx1250:_grouped_gemm_launch_plan",
        invariant_vocab=_GROUPED_GEMM_DIMS,
        dtypes=frozenset({"float16"}),
        # TDM descriptors need 16-byte-aligned bases; canonical row strides
        # and common N/K are checked by the implementation.
        accepts=lambda d: all(ptr % 16 == 0 for ptr in d["base_ptrs"]),
        requires=frozenset(),
    ),
    OpSpec(
        op="norm_residual_norm",
        arch="gfx950",
        variant="row_per_program",
        impl="triton.tlx.ops.kernels.fused.norm_residual_norm.gfx950:norm_residual_norm",
        dtypes=_BF16,
        # One 8-wave program holds the row in registers as 8-element lanes over 4096-element chunks, in one
        # tl.arange, so H must be a power of two.
        accepts=lambda d: d["H"] in (4096, 8192, 16384),
    ),
    OpSpec(
        op="norm_residual_norm",
        arch="sm100",
        variant="row_per_program_or_persistent",
        impl="triton.tlx.ops.kernels.fused.norm_residual_norm.sm100:norm_residual_norm",
        dtypes=_BF16,
        # H // 512 warps hold a row as two 8-element runs per thread, in one tl.arange.
        accepts=lambda d: d["H"] in (4096, 8192, 16384),
        supports_router_out=True,
    ),
    OpSpec(
        op="all_reduce",
        arch="gfx950",
        variant="one_or_two_shot",
        impl="triton.tlx.ops.kernels.collectives.all_reduce.gfx950:all_reduce",
        dtypes=_BF16,
        # tl.arange over the ranks needs a power of two; one node has at most 8 GPUs.
        accepts=lambda d: d["world"] in (2, 4, 8),
    ),
    OpSpec(
        op="all_reduce_workspace",
        arch="gfx950",
        variant="symmetric_input_uncached_signals",
        impl="triton.tlx.ops.kernels.collectives.all_reduce.gfx950:Workspace",
    ),
    OpSpec(
        op="all_gather",
        arch="gfx950",
        variant="pull",
        impl="triton.tlx.ops.kernels.collectives.all_gather.gfx950:all_gather",
        # Bytes are copied, so any dtype. tl.arange over the ranks needs a power of two; one node has at most 8 GPUs.
        accepts=lambda d: d["world"] in (2, 4, 8),
    ),
    OpSpec(
        op="all_to_all",
        arch="gfx950",
        variant="pull",
        impl="triton.tlx.ops.kernels.collectives.all_to_all.gfx950:all_to_all",
        accepts=lambda d: d["world"] in (2, 4, 8),
    ),
    OpSpec(
        op="reduce_scatter",
        arch="gfx950",
        variant="two_shot_first_half",
        impl="triton.tlx.ops.kernels.collectives.reduce_scatter.gfx950:reduce_scatter",
        dtypes=_BF16,
        accepts=lambda d: d["world"] in (2, 4, 8),
    ),
    OpSpec(
        op="all_reduce_norm_residual_norm",
        arch="gfx950",
        variant="fused_one_shot",
        impl=
        "triton.tlx.ops.kernels.collectives.fused.all_reduce_norm_residual_norm.gfx950:all_reduce_norm_residual_norm",
        dtypes=_BF16,
        accepts=lambda d: d["world"] in (2, 4, 8) and d["H"] in (4096, 8192, 16384),
    ),
    OpSpec(
        op="moe_finalize_sharded",
        arch="gfx950",
        variant="token_rows_word_exchange",
        impl="triton.tlx.ops.kernels.collectives.fused.moe_finalize_sharded.gfx950:moe_finalize_sharded",
        dtypes=_BF16,
        # The word buffer holds 64 tokens x 16 slots per source rank; tl.arange over ranks and columns needs powers of
        # two, and the launcher's warp counts cover rows of up to 4096 columns.
        accepts=lambda d: 0 <= d["T"] <= 64 and 0 < d["K"] <= 16 and d["world"] in
        (2, 4, 8) and 64 <= d["C"] <= 4096 and d["C"] & (d["C"] - 1) == 0,
    ),
    OpSpec(
        op="moe_mxfp4_mids_all_gather",
        arch="gfx950",
        variant="push_uncached_views",
        impl="triton.tlx.ops.kernels.collectives.fused.moe_mxfp4_mids_all_gather.gfx950:moe_mxfp4_mids_all_gather",
        dtypes=frozenset({"uint8"}),
        # tl.arange over the ranks needs a power of two.
        accepts=lambda d: d["world"] in (2, 4, 8) and d["B"] % 16 == 0 and d["S"] % 2 == 0 and d["S"] > 0,
    ),
    OpSpec(
        op="tpmoe_mxfp4",
        arch="gfx950",
        variant="persistent_units_tagged_words",
        impl="triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4.gfx950:tpmoe_mxfp4",
        dtypes=_BF16,
        # Buffers hold 64 tokens x 8 slots; tl.arange over the experts, the ranks and a row's words needs powers of
        # two; a unit is 64 weight rows, a stage-1 unit makes one 32-wide scale group; up to 2048 columns a rank the
        # finalize reduces in moe_finalize_sharded's layouts (bit-identical).
        accepts=lambda d: tpmoe_mxfp4_accepts(d["T"], d["H"], d["topk"], d["experts"], d["world"]),
    ),
    OpSpec(
        op="muse_decode_monokernel",
        arch="sm100",
        variant="persistent_layer_tagged_words",
        impl="triton.tlx.ops.kernels.megakernel.muse_decode_layer.sm100:launch",
        dtypes=_BF16,
        # The model dimensions and the per-width stage plans of _sm100.plan: T in {1, 2, 4, 8}, H = 8192, 4 ranks.
        accepts=lambda d: d["T"] in (1, 2, 4, 8) and d["H"] == 8192 and d["world"] == 4,
    ),
    OpSpec(
        op="muse_decode_monokernel",
        arch="gfx950",
        variant="persistent_layer_tagged_words",
        impl="triton.tlx.ops.kernels.megakernel.muse_decode_layer.gfx950:launch",
        dtypes=_BF16,
        accepts=lambda d: d["H"] == 8192 and d["world"] == 8 and d["T"] in (1, 2, 4, 8, 16),
        supports_pre_norm_bf16=True,
    ),
    OpSpec(
        op="mm_all_reduce_norm_residual_norm",
        arch="gfx950",
        variant="persistent_sentinel_exchange",
        impl="triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm.gfx950:"
        "mm_all_reduce_norm_residual_norm",
        dtypes=_BF16,
        accepts=lambda d: mm_all_reduce_norm_residual_norm_accepts(d["T"], d["H"], d["K"], d["world"],
                                                                   d.get("route", False)),
    ),
    OpSpec(
        op="rmsnorm_gate",
        arch="gfx950",
        variant="eight_heads_per_program",
        impl="triton.tlx.ops.kernels.fused.rmsnorm_gate.gfx950:rmsnorm_gate",
        dtypes=_BF16,
        # The summation order is that of 32 two-element lanes per 64-element head; a program owns 8 heads.
        accepts=lambda d: d["head_dim"] == 64 and d["H"] > 0 and d["H"] % 8 == 0,
    ),
    OpSpec(
        op="moe",
        arch="gfx950",
        variant="heuristic",
        impl="triton.tlx.ops.kernels.moe.gfx950:moe",
        dtypes=_BF16,
        # Tiles have no K/N tail; 256-wide N tiles fall back to 128 when they do not divide I or H.
        accepts=lambda d: all(d[dim] > 0 and d[dim] % 128 == 0 for dim in ("K", "I", "H")),
        requires=frozenset(),
    ),
    OpSpec(
        op="moe",
        arch="gfx1250",
        variant="tdm_grouped",
        impl="triton.tlx.ops.kernels.moe.gfx1250:moe",
        dtypes=_BF16,
        # Tiles have no K/N tail; BLOCK_K, 256-wide N tiles and the TDM ring shrink when they do not divide K, I or H.
        accepts=lambda d: all(d[dim] > 0 and d[dim] % 128 == 0 for dim in ("K", "I", "H")),
        requires=frozenset(),
    ),
    OpSpec(
        op="moe_finalize",
        arch="sm100",
        variant="slot_tile",
        impl="triton.tlx.ops.kernels.moe_finalize.sm100:moe_finalize",
        dtypes=_BF16,
        requires=frozenset(),
        supports_backward=True,
    ),
    OpSpec(
        op="moe_nvfp4",
        arch="sm100",
        variant="persistent_claims",
        impl="triton.tlx.ops.kernels.moe_nvfp4.sm100:moe_nvfp4",
        # Packed NVFP4 activations.
        dtypes=frozenset({"uint8"}),
        # One routing program over all slots; 512-wide K steps in both GEMMs.
        accepts=lambda d: 0 < d["slots"] <= 2048 and min(d["K"], d["I"]) > 0 and d["K"] % 512 == d["I"] % 512 == 0,
        requires=frozenset(),
    ),
    OpSpec(
        op="moe_routing",
        arch="gfx950",
        variant="wave_rows",
        impl="triton.tlx.ops.kernels.moe.routing_gfx950:moe_routing",
        dtypes=frozenset({"float32"}),
        requires=frozenset(),
    ),
    OpSpec(
        op="qk_norm_rope_kv_cache",
        arch="gfx950",
        variant="token_rows",
        impl="triton.tlx.ops.kernels.fused.qk_norm_rope_kv_cache.gfx950:qk_norm_rope_kv_cache",
        dtypes=_BF16,
        accepts=_qk_norm_rope_kv_cache_accepts,
        requires=frozenset(),
    ),
    OpSpec(
        op="qk_norm_rope_kv_cache",
        arch="sm100",
        variant="token_rows",
        impl="triton.tlx.ops.kernels.fused.qk_norm_rope_kv_cache.sm100:qk_norm_rope_kv_cache",
        dtypes=_BF16,
        accepts=_qk_norm_rope_kv_cache_accepts,
        requires=frozenset(),
    ),
    OpSpec(
        op="qk_norm_rope",
        arch="sm100",
        variant="token_blocks",
        impl="triton.tlx.ops.kernels.fused.qk_norm_rope.sm100:qk_norm_rope",
        dtypes=_BF16,
        # A program holds (tokens, heads, D) tiles of a power-of-two number of heads that divides the head count
        # (one head per tile in the backward).
        # D above 128 is not tested.
        accepts=lambda d: d["HQ"] > 0 and d["HK"] > 0 and d["D"] & (d["D"] - 1) == 0 and 16 <= d["D"] <= 128,
        requires=frozenset(),
        supports_backward=True,
    ),
    OpSpec(
        op="moe_router_topk_align",
        arch="gfx950",
        variant="three_launches",
        impl="triton.tlx.ops.kernels.fused.moe_router_topk_align.gfx950:moe_router_topk_align",
        dtypes=_BF16,
        # router_gemm's GEMV loads and split-K partitions divide E and K; moe_routing holds up to 1024 experts.
        accepts=lambda d: 0 < d["E"] <= 1024 and d["E"] % 16 == 0 and d["K"] > 0 and d["K"] % 1024 == 0,
        requires=frozenset(),
    ),
    OpSpec(
        op="moe_mxfp4_sort_quant",
        arch="gfx950",
        variant="one_launch",
        impl="triton.tlx.ops.kernels.fused.moe_mxfp4_sort_quant.gfx950:moe_mxfp4_sort_quant",
        dtypes=_BF16,
        # Decode-sized calls: every program recomputes the routing layout over all T tokens (T * topk <= 512).
        accepts=lambda d: 0 < d["T"] <= 64 and d["K"] % 256 == 0 and 0 < d["topk"] <= 8 and 0 < d["E_local"] <= 64 and
        d["block_m"] == 32,
        requires=frozenset(),
    ),
    OpSpec(
        # The per_token=True mode of the public rmsnorm_nvfp4_quantize: its own numerics contract (per-row scale,
        # linear E4M3 scales, rcp.approx), inputs and outputs, so its own entry; it has no public function of its own.
        op="rmsnorm_nvfp4_quantize_per_token",
        arch="sm100",
        variant="row_per_cta",
        impl="triton.tlx.ops.kernels.norm._fp4_per_token:rmsnorm_nvfp4_quantize_per_token",
        dtypes=_BF16,
        # A CTA of H / 16 threads holds a row (8 warps at H = 4096); x, weight and fp4 move as 32-bit words.
        accepts=lambda d: d["H"] == 4096 and all(ptr % 4 == 0 for ptr in d["base_ptrs"]),
        requires=frozenset(),
        supports_backward=False,
    ),
    OpSpec(
        op="router_gemm",
        arch="gfx950",
        variant="bf16x3_split_k",
        impl="triton.tlx.ops.kernels.router_gemm.gfx950:router_gemm",
        dtypes=_BF16,
        # GEMV loads and split-K partitions are powers of two that divide E and K.
        accepts=lambda d: d["E"] > 0 and d["E"] % 16 == 0 and d["K"] > 0 and d["K"] % 1024 == 0,
        requires=frozenset(),
    ),
    OpSpec(
        op="router_gemm",
        arch="sm100",
        variant="bf16x3_split_k",
        impl="triton.tlx.ops.kernels.router_gemm.sm100:router_gemm",
        dtypes=_BF16,
        # The gfx950 kernels with sm100 configs: the same powers of two divide E and K.
        accepts=lambda d: d["E"] > 0 and d["E"] % 16 == 0 and d["K"] > 0 and d["K"] % 1024 == 0,
        requires=frozenset(),
    ),
    OpSpec(
        op="router_gemm",
        arch="gfx1250",
        variant="bf16x3_tdm_split_k",
        impl="triton.tlx.ops.kernels.router_gemm.gfx1250:router_gemm",
        dtypes=_BF16,
        accepts=lambda d: d["E"] > 0 and d["E"] % 16 == 0 and d["K"] > 0 and d["K"] % 1024 == 0,
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_torchtlx",
        arch="sm90",
        variant="inductor_hopper_gemm_ws",
        impl="triton.language.extra.tlx.inductor.sm100_torch:mm",
        dtypes=_FP16,
        accepts=lambda d: all(s * d["elem_bytes"] % 16 == 0 for s in d["row_strides"]),
        requires=frozenset({"tma"}),
    ),
    OpSpec(
        # torchTLX: the same mm through torch.compile. Benchmark-only, so it has
        # no `tlx.ops` wrapper; the entry exists so the perf suite can gate on it.
        op="mm_torchtlx",
        arch="sm100",
        variant="inductor_blackwell_gemm_ws",
        impl="triton.language.extra.tlx.inductor.sm100_torch:mm",
        dtypes=_FP16,
        accepts=lambda d: all(s * d["elem_bytes"] % 16 == 0 for s in d["row_strides"]),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="mm_torchtlx",
        arch="gfx942",
        variant="inductor_gfx942_mm",
        impl="triton.language.extra.tlx.inductor.gfx942_torch:mm",
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        op="mm_torchtlx",
        arch="gfx950",
        variant="inductor_gfx950_mm",
        impl="triton.language.extra.tlx.inductor.gfx950_torch:mm",
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        # TorchTLX providers are benchmark/catalog entries rather than public
        # wrappers: their API is torch.addmm, with TLX selected by Inductor.
        op="addmm_torchtlx",
        arch="sm90",
        variant="inductor_hopper_gemm_ws",
        impl="triton.tlx.ops.kernels.addmm.sm90_torch:addmm",
        dtypes=_FP16,
        accepts=lambda d: all(s * d["elem_bytes"] % 16 == 0 for s in d["row_strides"]),
        requires=frozenset({"tma"}),
    ),
    OpSpec(
        # TorchTLX providers are benchmark/catalog entries rather than public
        # wrappers: their API is torch.addmm, with TLX selected by Inductor.
        op="addmm_torchtlx",
        arch="gfx942",
        variant="inductor_gfx942_addmm",
        impl="triton.tlx.ops.kernels.addmm.gfx942_torch:addmm",
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        # TorchTLX providers are benchmark/catalog entries rather than public
        # wrappers: their API is torch.addmm, with TLX selected by Inductor.
        op="addmm_torchtlx",
        arch="gfx950",
        variant="inductor_gfx950_addmm",
        impl="triton.tlx.ops.kernels.addmm.gfx950_torch:addmm",
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        op="bmm_torchtlx",
        arch="gfx950",
        variant="inductor_gfx950_bmm",
        impl="triton.tlx.ops.kernels.bmm.gfx950_torch:bmm",
        dtypes=_FP16,
        requires=frozenset(),
    ),
    OpSpec(
        op="flash_attn",
        arch="sm80",
        variant="cp_async_pipelined",
        impl="triton.tlx.ops.kernels.flash_attn.sm80:flash_attn",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
    ),
    OpSpec(
        op="flash_attn",
        arch="sm90",
        variant="ws_pipelined_pingpong",
        impl="triton.tlx.ops.kernels.flash_attn.sm90:flash_attn",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
        requires=frozenset({"tma"}),
        supports_backward=True,
        default_space="full",
    ),
    OpSpec(
        op="flash_attn",
        arch="sm100",
        variant="ws_pipelined_persistent",
        impl="triton.tlx.ops.kernels.flash_attn.sm100:flash_attn",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in
        (64, 128, 256) or (d.get("HEAD_DIM"), d.get("KEY_DIM"), d.get("VALUE_DIM")) == (192, 192, 128),
        requires=frozenset({"tma", "tmem"}),
        supports_backward=True,
        default_space="full",
    ),
    OpSpec(
        op="flash_attn",
        arch="gfx950",
        variant="rotated_cluster_pipeline",
        impl="triton.tlx.ops.kernels.flash_attn.gfx950:flash_attn",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
        requires=frozenset(),
        supports_backward=True,
        default_space="full",
    ),
    OpSpec(
        op="flash_attn",
        arch="gfx1250",
        variant="tdm_pipelined",
        impl="triton.tlx.ops.kernels.flash_attn.gfx1250:flash_attn",
        launch_plan_impl="triton.tlx.ops.kernels.flash_attn.gfx1250:_flash_attn_launch_plan",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") == 128,
    ),
    OpSpec(
        op="prepare_flash_attn_varlen_backward",
        arch="gfx950",
        variant="host_validated",
        impl="triton.tlx.ops.kernels.flash_attn_varlen.gfx950_bwd:prepare_varlen_backward",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=frozenset({"int32"}),
    ),
    OpSpec(
        op="flash_attn_varlen_backward",
        arch="gfx950",
        variant="prepared",
        impl="triton.tlx.ops.kernels.flash_attn_varlen.gfx950_bwd:fa_varlen_backward",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d.get("HEAD_DIM") == 128,
        # Explicit first-order gradients; differentiating this op is unsupported.
        supports_backward=False,
    ),
    OpSpec(
        op="flash_attn_mxfp8",
        arch="sm100",
        variant="ws_pipelined_persistent_mxfp8",
        impl="triton.tlx.ops.kernels.flash_attn_mxfp8.sm100:flash_attn_mxfp8",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d.get("HEAD_DIM") == 128 and d.get("N_CTX", 0) % 256 == 0,
        requires=frozenset({"tma", "tmem"}),
        supports_backward=True,
    ),
    OpSpec(
        op="flash_attn_mxfp8",
        arch="gfx950",
        variant="mfma_mxfp8",
        impl="triton.tlx.ops.kernels.flash_attn_mxfp8.gfx950:flash_attn_mxfp8",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_BF16,
        # Direct-LDS buffer loads use signed i32 offsets within each head.
        accepts=lambda d:
        (d.get("HEAD_DIM") == 128 and d.get("N_CTX", 0) > 0 and d["N_CTX"] % 256 == 0 and d["N_CTX"] * 128 < 2**31),
        requires=frozenset(),
        supports_backward=True,
    ),
    OpSpec(
        op="flash_attn_mxfp8",
        arch="gfx1250",
        variant="wmma_tdm_mxfp8",
        impl="triton.tlx.ops.kernels.flash_attn_mxfp8.gfx1250:flash_attn_mxfp8",
        launch_plan_impl="triton.tlx.ops.kernels.flash_attn_mxfp8.gfx1250:_flash_attn_mxfp8_launch_plan",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d.get("HEAD_DIM") == 128 and d.get("N_CTX", 0) % 256 == 0,
        requires=frozenset(),
        supports_backward=False,
    ),
    OpSpec(
        op="flash_attn_varlen",
        arch="gfx950",
        variant="mfma_interleaved",
        impl="triton.tlx.ops.kernels.flash_attn_varlen.gfx950:flash_attn_varlen",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") == 128,
        requires=frozenset(),
        supports_backward=False,
    ),
    OpSpec(
        op="flash_attn_varlen_mxfp8",
        arch="gfx950",
        variant="four_wave_packed_mfma",
        impl="triton.tlx.ops.kernels.flash_attn_varlen_mxfp8.gfx950:flash_attn_varlen_mxfp8",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d.get("HEAD_DIM") == 128 and d.get("HEADS") == 4,
        requires=frozenset(),
        supports_backward=False,
    ),
    OpSpec(
        op="flash_attn_varlen",
        arch="sm80",
        variant="cp_async_split_kv",
        impl="triton.tlx.ops.kernels.flash_attn_varlen.sm80:flash_attn_varlen",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
        supports_window=True,
    ),
    OpSpec(
        op="flash_attn_varlen",
        arch="sm90",
        variant="ws_pingpong",
        impl="triton.tlx.ops.kernels.flash_attn_varlen.sm90:flash_attn_varlen",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="flash_attn_varlen",
        arch="sm100",
        variant="jfa_ws_clc",
        impl="triton.tlx.ops.kernels.flash_attn_varlen.sm100:flash_attn_varlen",
        invariant_vocab=_VARLEN_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
        requires=frozenset({"tma", "tmem"}),
        supports_backward=True,
        supports_window=True,
    ),
    OpSpec(
        op="window_attn_varlen",
        arch="sm90",
        variant="ws_packed_rows",
        impl="triton.tlx.ops.kernels.window_attn_varlen.sm90:window_attn_varlen",
        invariant_vocab=_KDA_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (64, 128),
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="flash_attn_window",
        arch="gfx950",
        variant="split_k_cluster_pipeline",
        impl="triton.tlx.ops.kernels.flash_attn_window.gfx950:flash_attn_window",
        invariant_vocab=_ATTN_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d["HEAD_DIM"] == 128 and d["GROUP"] <= 128,
        supports_backward=False,
    ),
    OpSpec(
        op="mla_window_attn",
        arch="sm90",
        variant="overlapped_row_blocks",
        impl="triton.tlx.ops.kernels.mla_window_attn.sm90:mla_window_attn",
        invariant_vocab=_ROW_DIMS,
        dtypes=frozenset({"float16"}),
        # The warp-specialized kernel reads the projection weights by TMA: their data must start on a 16-byte boundary.
        accepts=lambda d: d.get("D") in (128, 256) and d.get("HEAD_DIM") in
        (64, 128) and all(ptr % 16 == 0 for ptr in d.get("base_ptrs", ())),
        supports_backward=False,
    ),
    OpSpec(
        op="linear_rowscale",
        arch="sm90",
        variant="tlx_ws_pingpong_x_stationary",
        impl="triton.tlx.ops.kernels.fused.linear_rowscale.sm90:linear_rowscale",
        invariant_vocab=_GEMM_DIMS,
        dtypes=_FP16,
        accepts=_linear_rowscale_accepts,
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="linear_rowscale_launch",
        arch="sm90",
        variant="tlx_ws_pingpong_x_stationary",
        impl="triton.tlx.ops.kernels.fused.linear_rowscale.sm90:linear_rowscale_launch",
        dtypes=_FP16,
        accepts=_linear_rowscale_accepts,
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="grouped_mm",
        arch="sm90",
        variant="tlx_ws_persistent",
        impl="triton.tlx.ops.kernels.grouped_mm.sm90:grouped_mm",
        dtypes=_BF16,
        accepts=_grouped_mm_sm90_accepts,
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="grouped_mm_swiglu",
        arch="sm90",
        variant="tlx_ws_persistent",
        impl="triton.tlx.ops.kernels.fused.grouped_mm_swiglu.sm90:grouped_mm_swiglu",
        dtypes=_BF16,
        # A tile holds 64 or 128 up columns and as many gate columns: N = 2F a multiple of 128 is F a multiple of 64.
        accepts=_grouped_mm_sm90_accepts,
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="swiglu_ffn",
        arch="sm90",
        variant="tlx_ws_persistent",
        impl="triton.tlx.ops.kernels.swiglu_ffn.sm90:swiglu_ffn",
        invariant_vocab=_ROW_DIMS,
        dtypes=frozenset({"float16"}),
        # TMA reads the weights: their data must start on a 16-byte boundary.
        accepts=lambda d: d.get("D") in (128, 256) and all(ptr % 16 == 0 for ptr in d.get("base_ptrs", ())),
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="rmsnorm_cat",
        arch="sm90",
        variant="row_in_registers",
        impl="triton.tlx.ops.kernels.norm._cat_sm90:rmsnorm_cat",
        dtypes=_FP16,
        # The register kernel takes any strides; the TLX kernel for the over-arch layout loads rows with cp.async.bulk
        # and TMA, and runs only when `tlx_layout` proves 16-byte alignment.
        requires=frozenset({"tma"}),
        supports_backward=False,
    ),
    OpSpec(
        op="hstu_attn_dev",
        arch="sm100",
        variant="ws",
        impl="triton.tlx.ops.kernels.hstu_attn.sm100:hstu_attn",
        invariant_vocab=_HSTU_DIMS,
        dtypes=_FP16,
        # Causal-only, non-causal is not supported yet
        accepts=lambda d: bool(d.get("causal", True)),
        requires=frozenset({"tma", "tmem"}),
        supports_backward=True,
    ),
    OpSpec(
        op="hstu_attn_dev",
        arch="sm80",
        variant="cp_async_fa2",
        impl="triton.tlx.ops.kernels.hstu_attn.sm80:hstu_attn",
        invariant_vocab=_HSTU_DIMS,
        dtypes=_BF16,
        # Causal-only, forward-only; the implementation checks the rest.
        accepts=lambda d: bool(d.get("causal", True)) and d.get("HEAD_DIM") in (64, 128),
    ),
    OpSpec(
        op="hstu_attn_dev",
        arch="gfx950",
        variant="tlx",
        impl="triton.tlx.ops.kernels.hstu_attn.gfx950:hstu_attn",
        invariant_vocab=_HSTU_DIMS,
        dtypes=_FP16,
        # Causal-only, non-causal is not supported yet.
        accepts=lambda d: bool(d.get("causal", True)),
        supports_backward=True,
    ),
    OpSpec(
        op="hstu_cross_attn",
        arch="gfx950",
        variant="tlx",
        impl="triton.tlx.ops.kernels.hstu_cross_attn.gfx950:hstu_cross_attn",
        invariant_vocab=_HSTU_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") in (16, 32, 64, 128, 256),
        supports_backward=True,
    ),
    OpSpec(
        op="kimi_delta_attention",
        arch="sm100",
        variant="ws",
        impl="triton.tlx.ops.kernels.kda.sm100:kimi_delta_attention",
        invariant_vocab=_KDA_DIMS,
        dtypes=_FP16,
        accepts=lambda d: d.get("HEAD_DIM") == 128,
        requires=frozenset({"tma", "tmem"}),
        supports_backward=True,
    ),
    OpSpec(
        op="kda_paged_prefill",
        arch="gfx950",
        variant="tlx",
        impl="triton.tlx.ops.kernels.kda.gfx950_prefill:kda_paged_prefill",
        invariant_vocab=_KDA_DIMS,
        dtypes=_BF16,
        accepts=lambda d: d.get("KEY_DIM") == 128 and d.get("VALUE_DIM") == 128,
    ),
    OpSpec(
        op="kda_recurrent_decode",
        arch="gfx950",
        variant="tlx",
        impl="triton.tlx.ops.kernels.kda.gfx950_decode:kda_recurrent_decode",
        invariant_vocab=_KDA_DIMS,
        dtypes=_BF16,
        accepts=lambda d: 1 <= d.get("KEY_DIM", 0) <= 128 and 1 <= d.get("VALUE_DIM", 0) <= 128,
    ),
    OpSpec(
        op="paged_attention_decode",
        arch="gfx1250",
        variant="bf16_or_packed_fp8_wmma_tdm",
        impl="triton.tlx.ops.kernels.paged_attn.gfx1250_decode:paged_attention_decode",
        dtypes=_BF16,
        invariant_vocab=_VARLEN_DIMS,
        accepts=_paged_decode_gfx1250_accepts,
    ),
    OpSpec(
        op="paged_attention_decode_workspace",
        arch="gfx1250",
        variant="bf16_or_packed_fp8_wmma_tdm",
        impl="triton.tlx.ops.kernels.paged_attn.gfx1250_decode:paged_attention_decode_workspace",
        dtypes=_BF16,
        accepts=_paged_decode_gfx1250_accepts,
    ),
    OpSpec(
        op="paged_attention_decode",
        arch="sm100",
        variant="swapped_fp8_tcgen05_ws",
        impl="triton.tlx.ops.kernels.paged_attn_fp8.sm100_decode:paged_attention_decode",
        dtypes=_BF16,
        invariant_vocab=_VARLEN_DIMS,
        # A page is one 64- or 128-row tcgen05 operand (tokens are the MMA's M).
        accepts=lambda d: _paged_decode_packed_fp8_accepts(d) and d.get("PAGE_SIZE") in (64, 128),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="paged_attention_decode_workspace",
        arch="sm100",
        variant="swapped_fp8_tcgen05_ws",
        impl="triton.tlx.ops.kernels.paged_attn_fp8.sm100_decode:paged_attention_decode_workspace",
        dtypes=_BF16,
        accepts=lambda d: _paged_decode_packed_fp8_accepts(d) and d.get("PAGE_SIZE") in (64, 128),
        requires=frozenset({"tma", "tmem"}),
    ),
    OpSpec(
        op="paged_attention_decode",
        arch="gfx950",
        variant="split_k_mfma",
        impl="triton.tlx.ops.kernels.paged_attn.gfx950_decode:paged_attention_decode",
        dtypes=_FP16,
        accepts=_paged_decode_gfx950_accepts,
    ),
    OpSpec(
        op="paged_attention_prefill",
        arch="gfx950",
        variant="tlx_mfma",
        impl="triton.tlx.ops.kernels.paged_attn.gfx950_prefill:paged_attention_prefill",
        dtypes=_FP16,
        accepts=lambda d: d["HEAD_DIM"] == 64 and d["GROUP"] <= 256 and d["GROUP"] & (d["GROUP"] - 1) == 0,
    ),
    OpSpec(
        op="paged_attention_prefill",
        arch="gfx1250",
        variant="tlx_wmma",
        impl="triton.tlx.ops.kernels.paged_prefill.gfx1250:paged_attention_prefill",
        dtypes=_BF16,
        accepts=lambda d: d["HEAD_DIM"] == 64 and d["GROUP"] == 8,
    ),
    OpSpec(
        op="paged_attention_decode_workspace",
        arch="gfx950",
        variant="split_k_mfma",
        impl="triton.tlx.ops.kernels.paged_attn.gfx950_decode:paged_attention_decode_workspace",
        dtypes=_FP16,
    ),
    OpSpec(
        op="allocate_paged_kv_cache_5d",
        arch="gfx950",
        variant="aiter_packed",
        impl="triton.tlx.ops.kernels.paged_attn.gfx950_decode:allocate_5d_kv_cache",
        dtypes=_FP16,
    ),
    OpSpec(
        op="reshape_and_cache_5d",
        arch="gfx950",
        variant="aiter_packed",
        impl="triton.tlx.ops.kernels.paged_attn.gfx950_decode:reshape_and_cache_5d",
        dtypes=_FP16,
    ),
)

CATALOG += tuple(
    OpSpec(op=op, arch=arch, variant="row_norm", impl=f"triton.tlx.ops.kernels.norm.{module}:{op}", dtypes=frozenset(
        {"float16", "bfloat16", "float32"}), supports_backward=op in _NORM_AUTOGRAD and arch != "gfx950")
    for module, names in _NORM_MODULES.items()
    for op in names
    for arch in _NORM_ARCHES.get(module, ("sm100", )))

_BY_KEY = {(s.op, s.arch): s for s in CATALOG}
assert len(_BY_KEY) == len(CATALOG), "duplicate (op, arch) in CATALOG"
_OP_ALIASES = {"muse_decode_layer": "muse_decode_monokernel"}


def _target(device=None):
    # Lazy: hw.target imports torch.
    from triton.language.extra.tlx.hw.target import current_target, target_for_device

    return current_target() if device is None else target_for_device(device)


def _capabilities(target) -> frozenset:
    if target.spec is None:
        return frozenset()
    caps = set()
    if target.is_cuda and target.capability is not None and target.capability[0] >= 9:
        caps |= {"tma", "cluster"}
    if getattr(target, "has_tmem", False):
        caps.add("tmem")
    return frozenset(caps)


@functools.lru_cache(maxsize=None)
def _load(impl: str) -> Callable[..., Any]:
    mod, _, attr = impl.partition(":")
    return getattr(importlib.import_module(mod), attr)


@functools.lru_cache(maxsize=None)
def _arches_for(op: str) -> tuple[str, ...]:
    return tuple(sorted(s.arch for s in CATALOG if s.op == op))


def has_impl(op: str, arch: str) -> bool:
    """Is there a catalog entry for this pair, without importing the kernel?

    A table lookup, not a capability check: the benchmark suite uses it to skip
    an op cleanly on an arch it was never written for, rather than running every
    shape and reporting each one as an error.
    """
    return (_OP_ALIASES.get(op, op), arch) in _BY_KEY


def invariant_vocab_for(op: str) -> frozenset:
    """The dim vocabulary for `op`, shared by its arch entries; empty if unknown."""
    op = _OP_ALIASES.get(op, op)
    for spec in CATALOG:
        if spec.op == op:
            return spec.invariant_vocab
    return frozenset()


@functools.lru_cache(maxsize=None)
def any_enforces_invariance(op: str) -> bool:
    """Whether any arch entry for `op` enforces an invariance request yet."""
    op = _OP_ALIASES.get(op, op)
    return any(spec.op == op and spec.enforces_invariance for spec in CATALOG)


def spec_for(op: str, arch: str) -> OpSpec:
    """Read registered metadata without importing a kernel."""
    op = _OP_ALIASES.get(op, op)
    spec = _BY_KEY.get((op, arch))
    if spec is None:
        available = ", ".join(_arches_for(op)) or "(nothing yet)"
        raise UnsupportedOp(f"tlx.ops.{op} has no implementation for arch={arch!r}. Available on: {available}")
    return spec


@functools.lru_cache(maxsize=None)
def _impl_for_arch(op: str, arch: str) -> tuple[Callable[..., Any], OpSpec]:
    spec = spec_for(op, arch)
    return _load(spec.impl), spec


def impl_for(op: str, arch: Optional[str] = None, *, device=None, target=None) -> tuple[Callable[..., Any], OpSpec]:
    """The blessed callable for `op`, plus its spec.

    Raises rather than falling back: a silent fallback turns "TLX is not
    running here" into an unexplained performance cliff.

    Public op wrappers pass the input tensor's `device`, so dispatch follows
    the device that will execute the kernel rather than an ambient current
    device. A `target` the caller named goes through the same key lookup and
    capability check, which is what makes it usable for a launch plan. An
    explicit `arch` is retained for private catalog tests; it pins the entry
    and skips the capability check.
    """
    op = _OP_ALIASES.get(op, op)
    if sum(value is not None for value in (arch, device, target)) > 1:
        raise ValueError("impl_for accepts at most one of arch, device and target")
    if arch is None:
        target = _target(device) if target is None else target
        if not target.key:
            available = ", ".join(_arches_for(op)) or "(nothing yet)"
            location = f" for device={device}" if device is not None else ""
            raise UnsupportedOp(f"tlx.ops.{op}: could not determine a GPU architecture{location}. "
                                f"Available on: {available}")
        spec = _BY_KEY.get((op, target.key))
        if spec is None:
            available = ", ".join(_arches_for(op)) or "(nothing yet)"
            raise UnsupportedOp(f"tlx.ops.{op} has no implementation for {target.key}. "
                                f"Available on: {available}")
        missing = spec.requires - _capabilities(target)
        if missing:
            raise UnsupportedOp(f"{spec} needs {sorted(missing)}, which {target.key} does not report")
        return _load(spec.impl), spec

    return _impl_for_arch(op, arch)


def _launch_plan_impl(spec: OpSpec) -> Callable[..., Any]:
    """The spec's launch-plan function, or a refusal naming what is missing."""
    if spec.launch_plan_impl is None:
        raise UnsupportedOp(f"{spec} has no launch plan, so it can't be compiled for an explicit target")
    return _load(spec.launch_plan_impl)


def check_inputs(spec: OpSpec, dtype=None, **dims) -> None:
    if dtype is not None and spec.dtypes:
        name = str(dtype).removeprefix("torch.")
        if name not in spec.dtypes:
            raise InvalidInput(f"{spec} does not support {name}; supported: {sorted(spec.dtypes)}")
    if spec.accepts is not None and not spec.accepts(dims):
        raise InvalidInput(f"{spec} does not support these inputs: {dims}")


def check_backward(spec: OpSpec, *inputs) -> None:
    """Fail before launch when autograd is requested but unavailable."""
    if spec.supports_backward or not any(getattr(tensor, "requires_grad", False) for tensor in inputs):
        return

    import torch

    if torch.is_grad_enabled():
        raise UnsupportedBackward(f"tlx.ops.{spec.op} does not support backward on {spec.arch}; "
                                  "use tensors with requires_grad=False or call it under torch.no_grad()")
