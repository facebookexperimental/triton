"""TLX op library.

    from triton.tlx.ops import mm as tlx_mm
    c = tlx_mm(a, b)

    from triton.tlx.ops import addmm as tlx_addmm
    c = tlx_addmm(bias, a, b)

    from triton.tlx.ops import addmm_mul_add
    out = addmm_mul_add(bias, a, b, x0, res)

This module is the API contract; everything under it is private -- reaching into
`triton.tlx.ops.kernels.*` is not supported. Exactly one implementation ships
per (op, arch), so there is no `variant=` argument, and architecture never
appears in caller code.

Dispatch derives the architecture from the input tensor's device. If that
architecture cannot be determined, or the op has no implementation for it, the
call raises `UnsupportedOp`. The `space=` keyword selects an
implementation-defined autotune search space. Passing a space that the selected
implementation does not provide raises `InvalidInput` rather than silently
choosing another space. `mm` and `addmm` also accept `out=` for implementations
that support a preallocated output.

`space=` defaults to "heuristic" -- a single config chosen analytically -- for
most ops that offer one, so that a first call stays interactive. `mm` on sm90
and sm100 defaults to "full" instead: sm90's full space prunes to 8-28 configs per shape, and
on sm100 the tuned configs are worth up to ~4x on small shapes and beat the
heuristic on skinny, long-K shapes. The cost on sm100 is the first call per
shape: on B200, `mm` at `space="full"` takes 221-285s on a cold Triton cache
(348 configs compiled and benchmarked for a 1024x1024x1024 product) and also
accumulates tens of GB of autotune workspaces; at "heuristic" the same call is
under a second. Pass `space="heuristic"` explicitly for a fast first call. The
gfx950 implementation currently provides only `"heuristic"`. `mm` on sm80
defaults to "curated": its cost model ranks every candidate and the four best
are measured on the first call per shape, a few seconds.

Ops with no heuristic yet -- flash_attn on sm90/sm100/gfx950 (sm80 has one), flash_attn_mxfp8, hstu_attn,
kimi_delta_attention -- still default to "full". Their remaining space is "smoke", which selects for
lowering-path coverage rather than speed, so defaulting to it would quietly
ship a bad config. Each needs its own `heuristic_config` before it can offer a
fast first call. `mm_mxfp` defaults to "full" on sm100 because its tuned configs are measurably
faster; gfx950 uses "heuristic". Pass `space="heuristic"` for a fast first call.
`mm_mxfp6` also defaults to "full" because its tuned configs are measurably faster.
`mm_fp8` (gfx950) provides only "heuristic".
`hstu_cross_attn` on gfx950 defaults to "curated": at head dims 64 and 128 it
tunes eight forward configs picked from its 144-config "full" grid, which come
within a few percent of it; other head dims tune the whole grid.

An op with no implementation for the current GPU raises `UnsupportedOp` -- it
never falls back to torch. A forward-only implementation raises
`UnsupportedBackward` before launch when autograd is enabled and any supported
tensor input requires gradients; inference under `torch.no_grad()` is allowed.

`prepare_flash_attn_varlen_backward` and `flash_attn_varlen_backward` expose
explicit first-order attention gradients from an existing forward result.
Prepare the immutable sequence plan once, then reuse it for backward calls;
this explicit API accepts inputs requiring gradients but does not build an
autograd graph for higher-order derivatives.

`space=` also accepts a `Space`, which bundles the search-space name with a
`BitwiseInvarianceSpec` naming the logical dims that may vary across calls
while overlapping outputs stay bitwise identical. Unknown dim names raise
`InvalidInput` before dispatch; a non-empty spec on an op that does not
enforce it yet raises `UnsupportedOp` rather than being silently ignored.
"""

from __future__ import annotations

import contextlib
import functools
import math

from torch.compiler import assume_constant_result

from ._catalog import (
    InvalidInput,
    UnsupportedBackward,
    UnsupportedOp,
    any_enforces_invariance,
    check_backward,
    check_inputs,
    impl_for,
    invariant_vocab_for,
    _launch_plan_impl,
    _target,
)
from ._invariance import BitwiseInvarianceSpec, Space, normalize_space
from ._launch_plan import _check_explicit_target
from ._normalization import (
    compute_norm_nvfp4_global_scale,
    layernorm,
    layernorm_add,
    layernorm_backward,
    layernorm_backward_from_x_norm,
    layernorm_mxfp4,
    layernorm_mxfp8_gdpa_precomputed_no_normalized,
    layernorm_mxfp8_gdpa_with_backward,
    layernorm_mxfp8_quantize,
    layernorm_mxfp8_quantize_numerics_preserving,
    layernorm_mxfp8_with_backward,
    layernorm_nvfp4_backward_from_x_norm_padded_dy,
    layernorm_nvfp4_quantize,
    layernorm_nvfp4_quantize_inplace,
    layernorm_nvfp4_quantize_q0_jagged_transpose,
    layernorm_nvfp4_quantize_q0_jagged_transpose_inplace,
    norm_backward_from_normalized,
    norm_bwd,
    norm_fwd,
    norm_quant_mxfp8_fwd,
    nvfp4_quantize_normalized,
    rmsnorm,
    rmsnorm_backward,
    rmsnorm_backward_from_x_norm,
    rmsnorm_backward_quantize_dx_mxfp8,
    rmsnorm_backward_quantize_dx_mxfp8_bf16_precomputed,
    rmsnorm_backward_quantize_dx_mxfp8_from_output_recompute_q_precomputed,
    rmsnorm_backward_quantize_dx_mxfp8_precomputed,
    rmsnorm_mxfp4,
    rmsnorm_mxfp8_quantize,
    rmsnorm_mxfp8_quantize_3232_2pass,
    rmsnorm_nvfp4_quantize,
    softmax,
    softmax_bwd,
    softmax_fwd,
)

from .kernels.mm_mxfp._shapes import WUKONG_TILES

__all__ = [
    "mm", "mm_bias_grad", "mm_fp32", "int4_embedding", "mm_fp8", "mm_mxfp", "mm_mxfp_configs", "mm_mxfp_launch",
    "mm_mxfp6", "grouped_gemm", "grouped_gemm_mxfp8", "grouped_mm", "grouped_mm_swiglu", "moe", "moe_routing",
    "moe_finalize", "moe_router_topk_align", "moe_mxfp4_sort_quant", "norm_residual_norm", "all_reduce",
    "all_reduce_workspace", "all_reduce_norm_residual_norm", "all_gather", "all_to_all", "reduce_scatter",
    "moe_finalize_sharded", "moe_mxfp4_mids_all_gather", "tpmoe_mxfp4", "tpmoe_mxfp4_workspace",
    "tpmoe_mxfp4_prepare_weights", "rmsnorm_gate", "router_gemm", "qk_norm_rope_kv_cache", "addmm", "addmm_mul_add",
    "addmm_mul_add_launch", "flash_attn", "flash_attn_mxfp8", "flash_attn_varlen", "flash_attn_varlen_mxfp8",
    "linear_rowscale", "linear_rowscale_launch", "window_attn_varlen", "flash_attn_window", "rmsnorm_cat", "swiglu_ffn",
    "mla_window_attn", "hstu_attn_dev", "hstu_cross_attn", "kimi_delta_attention", "kda_paged_prefill",
    "kda_recurrent_decode", "prepare_flash_attn_varlen_backward", "flash_attn_varlen_backward",
    "paged_attention_decode", "paged_attention_prefill", "paged_attention_decode_workspace",
    "allocate_paged_kv_cache_5d", "reshape_and_cache_5d", "UnsupportedOp", "UnsupportedBackward", "InvalidInput",
    "BitwiseInvarianceSpec", "Space", "paged_prefill", "moe_nvfp4", "mm_all_reduce_norm_residual_norm",
    "mm_all_reduce_norm_residual_norm_workspace"
]
__all__ += ["qk_norm_rope"]
__all__ += [
    'paged_attention_decode_fp8', 'paged_attention_decode_fp8_workspace', 'compute_norm_nvfp4_global_scale',
    'layernorm', 'layernorm_add', 'layernorm_backward', 'layernorm_backward_from_x_norm', 'layernorm_mxfp4',
    'layernorm_mxfp8_gdpa_precomputed_no_normalized', 'layernorm_mxfp8_gdpa_with_backward', 'layernorm_mxfp8_quantize',
    'layernorm_mxfp8_quantize_numerics_preserving', 'layernorm_mxfp8_with_backward',
    'layernorm_nvfp4_backward_from_x_norm_padded_dy', 'layernorm_nvfp4_quantize', 'layernorm_nvfp4_quantize_inplace',
    'layernorm_nvfp4_quantize_q0_jagged_transpose', 'layernorm_nvfp4_quantize_q0_jagged_transpose_inplace',
    'norm_backward_from_normalized', 'norm_bwd', 'norm_fwd', 'norm_quant_mxfp8_fwd', 'nvfp4_quantize_normalized',
    'rmsnorm', 'rmsnorm_backward', 'rmsnorm_backward_from_x_norm', 'rmsnorm_backward_quantize_dx_mxfp8',
    'rmsnorm_backward_quantize_dx_mxfp8_bf16_precomputed',
    'rmsnorm_backward_quantize_dx_mxfp8_from_output_recompute_q_precomputed',
    'rmsnorm_backward_quantize_dx_mxfp8_precomputed', 'rmsnorm_mxfp4', 'rmsnorm_mxfp8_quantize',
    'rmsnorm_mxfp8_quantize_3232_2pass', 'rmsnorm_nvfp4_quantize', 'softmax', 'softmax_bwd', 'softmax_fwd'
]
__all__ += [
    "muse_decode_monokernel",
    "muse_decode_monokernel_workspace",
    "muse_decode_monokernel_weights",
    "muse_decode_layer",
    "muse_decode_layer_workspace",
    "muse_decode_layer_weights",
]


def _normalize_space_arg(op, space):
    """Split `space=` into (search-space name, resolved invariance spec).

    Unknown dim names raise `InvalidInput` here, before dispatch. A non-empty
    spec raises `UnsupportedOp` here when no arch entry enforces it yet; ops
    with partial enforcement re-check the dispatched entry afterwards.
    """
    name, spec = normalize_space(space)
    resolved = spec.resolve(invariant_vocab_for(op))
    if resolved.needs_bitwise() and not any_enforces_invariance(op):
        raise UnsupportedOp(f"tlx.ops.{op} does not enforce bitwise_invariance_spec yet")
    return name, resolved


@functools.lru_cache(maxsize=None)
def _normalize_named_space(op, space):
    """`_normalize_space_arg` for `None` or a search-space name, whose result never changes; cached for hot paths."""
    return _normalize_space_arg(op, space)


def _check_enforced(op, entry, invariance):
    """Refuse an invariance request the dispatched entry does not enforce."""
    if invariance.needs_bitwise() and not entry.enforces_invariance:
        raise UnsupportedOp(f"tlx.ops.{op} does not enforce bitwise_invariance_spec yet on {entry.arch}")


def _check_single_config_space(op, space_name):
    """Reject a search-space name on an op with a single fixed config.

    Such ops accept only `space=None` (implementation default) or the
    canonical single-config scope `"heuristic"` (also the `Space` carrier
    name for an invariance request). Anything else names a tuning space
    the op does not provide and must not be silently ignored.
    """
    if space_name is not None and space_name != "heuristic":
        raise InvalidInput(f"tlx.ops.{op} does not provide space={space_name!r}")


# Launch plans. Four gfx1250 ops can be planned for a target the caller named
# (triton.language.extra.tlx.hw.target.explicit_target) instead of launched:
# the private _<op>_launch_plan wrappers below run the public wrapper's own
# validation and dispatch, then return the implementation's LaunchPlan. They
# stay private, and the public wrappers keep their signatures, because a
# public op that returned an unlaunched output would be a lie at the API level
# and architecture never appears in caller code. An explicit target requires
# CPU tensors; everything else validates exactly as the live call does.


@functools.lru_cache(maxsize=None)
def _mm_impl_for_device(device):
    """Cache the stable device-to-implementation lookup on the MM hot path."""
    return impl_for("mm", device=device)


@functools.lru_cache(maxsize=None)
def _flash_attn_varlen_impl_for_device(device):
    """Cache the device-to-implementation lookup, which otherwise re-queries device properties on every call."""
    return impl_for("flash_attn_varlen", device=device)


def mm(a, b, *, out=None, space=None, b_static=False):
    """`a @ b`, for `(M, K) @ (K, N)` fp16/bf16. Either operand may be column-major;
    sm100 and sm107 also take either layout with a padded leading dimension.

    This op is currently forward-only.

    `space=None` uses the implementation's default: "full" on sm90 and sm100,
    "curated" on sm80 (its cost model's four best configs, measured on the first
    call per shape), otherwise a single analytically chosen config so the first
    call stays interactive. Pass `space="heuristic"` for a fast first call on
    sm80 and sm100.
    Pass `space="full"` to implementations that expose a full autotune space;
    unsupported spaces raise `InvalidInput`. See the module docstring.
    `space=` also accepts a `Space` carrying a `BitwiseInvarianceSpec` over
    the M/N/K vocabulary.

    `b_static=True` promises that no kernel that may still be running when this
    op launches writes `b` (a model weight, for instance). Implementations may
    then start reading `b` before waiting on earlier kernels; without it they wait
    first. It never changes the result of a call that keeps the promise.
    """
    if a.ndim != 2 or b.ndim != 2:
        raise InvalidInput("tlx.ops.mm expects two rank-2 tensors; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    if a.shape[1] != b.shape[0]:
        raise InvalidInput("tlx.ops.mm reduction dimensions must match; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    if a.dtype != b.dtype or a.device != b.device:
        raise InvalidInput("tlx.ops.mm operands must have the same dtype and device; "
                           f"got a=({a.dtype}, {a.device}), b=({b.dtype}, {b.device})")
    if space is None or isinstance(space, str):
        space_name, invariance = _normalize_named_space("mm", space)
    else:
        space_name, invariance = _normalize_space_arg("mm", space)
    fn, spec = _mm_impl_for_device(a.device)
    if spec.accepts is None:
        check_inputs(spec, dtype=a.dtype)
    else:
        # Mirror the kernel's operand prep: an operand without unit column
        # stride is fed to its descriptor transposed, so that view must have
        # unit inner stride, an aligned (possibly padded) row stride and an
        # aligned base (a padded view may start mid-row).
        a_src = a if a.is_contiguous() or a.stride(1) == 1 else a.T
        b_src = b if b.is_contiguous() or b.stride(1) == 1 else b.T
        base_ptrs = (a.data_ptr(), b.data_ptr()) + (() if out is None else (out.data_ptr(), ))
        check_inputs(spec, dtype=a.dtype, M=a.shape[0], N=b.shape[1], K=a.shape[1],
                     row_strides=(a_src.stride(0), b_src.stride(0), b.shape[1]),
                     inner_strides=(a_src.stride(1), b_src.stride(1)), elem_bytes=a.element_size(), base_ptrs=base_ptrs)
    check_backward(spec, a, b)
    _check_enforced("mm", spec, invariance)
    if space_name is None:
        space_name = spec.default_space
    promise = {"b_static": True} if b_static else {}
    if out is None:
        return fn(a, b, space=space_name, invariance=invariance, **promise)
    return fn(a, b, out=out, space=space_name, invariance=invariance, **promise)


def paged_prefill(q, k, v, tables, *, kv_length=None, window=0, space=None):
    """BF16 causal GQA prefill over 64-token KV pages, forward only.

    Q is contiguous ``[B, SQ, 8 * KVH, 64]``; K/V are contiguous
    ``[physical_pages, 64, KVH, 64]`` with 16-byte-aligned bases. The contiguous
    int32 table is ``[B, logical_pages]``. Callers provide valid physical page
    IDs and finite cache contents for every token through ``kv_length``;
    unused slots in the final page are ignored. All sequences share lengths.
    This uniform API specializes on query/KV lengths and physical pool size.
    Use ``paged_attention_prefill`` for runtime lengths and ragged serving batches.

    ``kv_length`` defaults to SQ, must fit int32, and may include a cached
    prefix; causal alignment is bottom-right. ``window=0`` is global, and ``window=2048``
    includes self plus the preceding 2047 tokens. Scale is fixed to 1/sqrt(64).
    Returns BF16 Q-shaped output; neither appends KV nor returns LSE.

    Only gfx1250 is supported. ``space=None`` or ``"heuristic"`` uses frozen
    configurations without autotuning. FP32 dot products and intermediate
    weighted-value sums must remain finite.
    The fast path normalizes the BF16 probabilities used by PV, accumulating
    in FP32; abnormal ranges replay stable online softmax on the device.
    """
    import torch

    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, tables)):
        raise InvalidInput("tlx.ops.paged_prefill expects tensor inputs")
    if not q.is_cuda or any(t.device != q.device for t in (k, v, tables)):
        raise InvalidInput("tlx.ops.paged_prefill expects inputs on one GPU")
    space_name, invariance = _normalize_space_arg("paged_prefill", space)
    _check_single_config_space("paged_prefill", space_name)
    fn, spec = impl_for("paged_prefill", device=q.device)
    check_inputs(spec, dtype=q.dtype)
    check_backward(spec, q, k, v)
    _check_enforced("paged_prefill", spec, invariance)
    with torch.cuda.device(q.device):
        return fn(q, k, v, tables, kv_length=kv_length, window=window)


def int4_embedding(weights, weights_offsets, indices, offsets, D, *, out=None, space=None):
    """Return the FP16 rows ``indices`` select from INT4 tables, without pooling.

    ``weights`` is the contiguous uint8 buffer of all tables, ``weights_offsets``
    the int64 byte offset of each table, each row ``[fp16 scale, fp16 shift]``
    and ``D / 2`` bytes of 4-bit values padded to a multiple of 16 bytes; within
    each 32-bit word, nibble ``j`` holds column ``8 * w + [0, 4, 2, 6, 1, 5, 3, 7][j]``.
    ``indices`` and ``offsets`` are int32, with
    ``T * B + 1`` offsets for ``T`` tables of ``B`` bags. Returns a
    ``[len(indices), D]`` FP16 tensor; row ``p`` is
    ``fma(q, scale, shift)`` of row ``indices[p]`` of its table, rounded once,
    and zeros where the index is negative.
    ``out`` may supply that tensor. Only ``D = 64`` and Hopper are supported.
    Forward only.
    """
    tensors = (weights, weights_offsets, indices, offsets)
    if any(t.ndim != 1 for t in tensors):
        raise InvalidInput("tlx.ops.int4_embedding expects rank-1 tensors")
    if any(t.device != weights.device for t in tensors):
        raise InvalidInput("tlx.ops.int4_embedding inputs must be on the same device")
    if (str(weights_offsets.dtype), str(indices.dtype), str(offsets.dtype)) != ("torch.int64", "torch.int32",
                                                                                "torch.int32"):
        raise InvalidInput("tlx.ops.int4_embedding needs int64 weights_offsets and int32 indices and offsets")
    if not all(t.is_contiguous() for t in tensors):
        raise InvalidInput("tlx.ops.int4_embedding requires contiguous inputs")
    _check_single_config_space("int4_embedding", space)
    fn, spec = impl_for("int4_embedding", device=weights.device)
    check_inputs(spec, dtype=weights.dtype, D=D, base_ptrs=tuple(t.data_ptr() for t in tensors))
    return fn(weights, weights_offsets, indices, offsets, D, out=out, space=spec.default_space)


def mm_bias_grad(dout, input_act, *, out=None, space=None):
    """Return ``(dout.T @ input_act, dout.sum(0))`` for a linear layer.

    Inputs are contiguous BF16 ``[batch, out_features]`` and
    ``[batch, in_features]`` tensors on the same CUDA device. Both feature
    dimensions must be multiples of eight; batch may have a partial K tile.
    Outputs have the input dtype and shapes ``[out_features, in_features]``
    and ``[out_features]``. ``out`` may supply that pair of output tensors.

    These are explicit first-order gradients. Inputs may require gradients,
    but the returned tensors have no autograd graph for higher derivatives.
    ``space=None`` selects "heuristic"; "full" autotunes the fused operation,
    including the split-K reduction. Only Blackwell is currently supported.
    """
    if dout.ndim != 2 or input_act.ndim != 2:
        raise InvalidInput("tlx.ops.mm_bias_grad expects two rank-2 tensors")
    if dout.shape[0] != input_act.shape[0] or min(*dout.shape, *input_act.shape) <= 0:
        raise InvalidInput("tlx.ops.mm_bias_grad requires matching, positive batch dimensions")
    if dout.dtype != input_act.dtype or dout.device != input_act.device:
        raise InvalidInput("tlx.ops.mm_bias_grad inputs must have the same dtype and device")
    if not dout.is_contiguous() or not input_act.is_contiguous():
        raise InvalidInput("tlx.ops.mm_bias_grad requires contiguous inputs")
    fn, spec = impl_for("mm_bias_grad", device=dout.device)
    check_inputs(spec, dtype=dout.dtype, row_strides=(dout.stride(0), input_act.stride(0)),
                 elem_bytes=dout.element_size(), base_ptrs=(dout.data_ptr(), input_act.data_ptr()))
    return fn(dout, input_act, out=out, space=spec.default_space if space is None else space)


def _mm_fp32_planes(t):
    """`(inner extent, row stride, base pointer)` of the bf16 planes the kernel reads for operand `t`."""
    if t.stride(-1) != 1 and t.stride(0) != 1:  # copied to a contiguous tensor first
        return t.shape[1], t.shape[1], 0
    rows = t if t.stride(-1) == 1 else t.T
    if str(t.dtype) == "torch.float32":  # split into fresh contiguous planes
        return rows.shape[1], rows.shape[1], 0
    return rows.shape[1], rows.stride(0), rows.data_ptr()


def mm_fp32(a, b, *, out_dtype=None, space=None):
    """FP32-accurate `a @ b` on tensor cores, for `(M, K) @ (K, N)` float32 or bfloat16 operands.

    The two operands may differ in dtype, and either may be column-major. The
    result has the accuracy of an FP32 SIMT GEMM (`torch.mm` with TF32 off):
    its error relative to an fp64 product is at most 1.5x that of `torch.mm`,
    or 2e-6, whichever is larger. It is float32 unless
    `out_dtype=torch.bfloat16`, which rounds the FP32-accurate result to bf16
    once, in the kernel.

    A float32 operand is split into three bf16 planes and a bf16 operand is one
    exact plane; the kernel issues one tensor-core product per plane pair: 1
    for bf16 @ bf16, 3 when one operand is float32, 6 when both are. Planes are
    read through TMA, so the inner dimension of each operand's row-major view
    and the row stride of a bf16 operand must be multiples of 8, and a bf16
    operand's base must be 16-byte aligned.

    Both operands must be finite, and a float32 operand must be within the
    bf16 range (magnitude at most about 3.39e38). A float32 infinity or larger
    value has no exact bf16 split, and an infinity in a bf16 operand meets the
    zero low planes of a float32 partner; both yield NaN outputs where
    `torch.mm` yields infinities. The accuracy bound also requires every
    nonzero element of a float32 operand to have magnitude at least 2^-110
    (about 7.7e-34). Smaller elements, FP32 subnormals included, are used
    with an absolute error of up to 2^-134, because their low planes fall
    below the bf16 subnormal grid. When such products cancel, the result can
    lose all of its relative accuracy.

    Forward-only, with one analytically chosen config per shape: `space`
    accepts only "heuristic". Not batch invariant: when there are fewer output
    tiles than SMs the heuristic splits the reduction along K, so a row's
    result depends on M and N, by amounts within the FP32 error bound above.
    Only Blackwell is currently supported.
    """
    import torch

    if a.ndim != 2 or b.ndim != 2:
        raise InvalidInput("tlx.ops.mm_fp32 expects two rank-2 tensors; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    if a.shape[1] != b.shape[0] or min(*a.shape, b.shape[1]) <= 0:
        raise InvalidInput("tlx.ops.mm_fp32 needs positive dimensions and matching reduction dimensions; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    if a.device != b.device:
        raise InvalidInput(f"tlx.ops.mm_fp32 operands must be on the same device; got {a.device} and {b.device}")
    out_dtype = torch.float32 if out_dtype is None else out_dtype
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise InvalidInput(f"tlx.ops.mm_fp32 out_dtype must be torch.float32 or torch.bfloat16; got {out_dtype}")
    _check_single_config_space("mm_fp32", space)
    fn, spec = impl_for("mm_fp32", device=a.device)
    planes = (_mm_fp32_planes(a), _mm_fp32_planes(b))
    check_inputs(spec, dtype=a.dtype, planes=planes)
    check_inputs(spec, dtype=b.dtype, planes=planes)
    check_backward(spec, a, b)
    with torch.cuda.device(a.device):
        return fn(a, b, out_dtype=out_dtype, space=spec.default_space)


def _check_mm_mxfp_scales(a_scale, b_scale, *, M, N, K, sf_layout):
    if sf_layout == "natural":
        expected_a, expected_b = (M, K // 32), (N, K // 32)
        if a_scale.shape != expected_a or b_scale.shape != expected_b:
            raise InvalidInput("tlx.ops.mm_mxfp natural scales must have exact shapes "
                               f"a_scale={expected_a}, b_scale={expected_b}; got "
                               f"a_scale={tuple(a_scale.shape)}, b_scale={tuple(b_scale.shape)}")
        return
    if sf_layout == "mfma_preshuffled":
        tiles = WUKONG_TILES.get((M, N, K))
        if tiles:
            tile_n = tiles[1]
            rows_a = M // 96 * 128 if tile_n == 160 else M
            rows_b = ((N + tile_n - 1) // tile_n) * (192 if tile_n == 160 else 256)
            sizes = a_scale.numel(), b_scale.numel()
            if sizes == (rows_a * (K // 32), rows_b * (K // 32)):
                return
            if tile_n in (160, 224) and sizes == (M * (K // 32), N * (K // 32)):
                return
        expected_a = ((M + 127) // 128) * 128 * (K // 32)
        expected_b = (2 * N * (K // 32) if M <= 128 and N % 32 == 0 and K % 128 == 0 else
                      ((N + 127) // 128) * 128 * (K // 32) if (M, N, K) in {
                          (1024, 1024, 24576),
                          (1024, 8192, 3072),
                          (2048, 1024, 24576),
                          (2048, 32768, 6144),
                      } else ((N + 95) // 96) * 128 * (K // 32))
        if a_scale.numel() != expected_a or b_scale.numel() != expected_b:
            raise InvalidInput("tlx.ops.mm_mxfp mfma_preshuffled scales must contain exactly "
                               f"{expected_a} a-scale and {expected_b} b-scale bytes; "
                               f"got {a_scale.numel()} and {b_scale.numel()}")
        return
    if sf_layout != "cublas_blocked":
        raise InvalidInput("tlx.ops.mm_mxfp sf_layout must be 'natural', 'cublas_blocked', "
                           "or 'mfma_preshuffled'; "
                           f"got {sf_layout!r}")
    # Each 128x4 atom includes padded rows when M or N is ragged.
    expected_a = ((M + 127) // 128) * 128 * (K // 32)
    expected_b = ((N + 127) // 128) * 128 * (K // 32)
    if a_scale.numel() != expected_a or b_scale.numel() != expected_b:
        raise InvalidInput("tlx.ops.mm_mxfp cublas_blocked scales must contain exactly "
                           f"{expected_a} a-scale and {expected_b} b-scale bytes; "
                           f"got {a_scale.numel()} and {b_scale.numel()}")


def _mm_mxfp_dispatch(a, a_scale, b, b_scale, *, a_dtype, b_dtype, out, sf_layout, space, target=None):
    """``mm_mxfp`` validation and dispatch, shared by the op and its launch plan."""
    import torch

    fp4 = (a_dtype, b_dtype) == ("e2m1", "e2m1")
    if not fp4 and (a_dtype, b_dtype) != ("e4m3", "e4m3"):
        raise UnsupportedOp("tlx.ops.mm_mxfp requires matching a_dtype and b_dtype of 'e4m3' or 'e2m1'; "
                            f"got a_dtype={a_dtype!r}, b_dtype={b_dtype!r}")
    tensors = (a, a_scale, b, b_scale)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_mxfp expects tensor inputs")
    if a.ndim != 2 or b.ndim != 2:
        raise InvalidInput("tlx.ops.mm_mxfp expects rank-2 a and b; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    M, packed_k = a.shape
    N, b_k = b.shape
    if b_k != packed_k:
        raise InvalidInput("tlx.ops.mm_mxfp reduction dimensions must match; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    K = packed_k * (2 if fp4 else 1)
    if min(M, N, K) <= 0 or K % 128:
        raise InvalidInput("tlx.ops.mm_mxfp requires positive M and N and K divisible by 128; "
                           f"got M={M}, N={N}, K={K}")
    key = target.key if target is not None else (_target(a.device).key if a.device.type == "cuda" else None)
    if fp4 and key != "gfx950":
        raise UnsupportedOp("tlx.ops.mm_mxfp supports 'e2m1' only on gfx950")
    if (N % 128 and key != "gfx950") or (M % 128 and key not in ("gfx950", "sm100")):
        raise InvalidInput("tlx.ops.mm_mxfp requires N divisible by 128 outside gfx950, and M divisible by 128 "
                           f"outside gfx950 and sm100; got M={M}, N={N}")
    if fp4:
        packed_dtypes = (torch.uint8, torch.float4_e2m1fn_x2)
        if a.dtype not in packed_dtypes or b.dtype not in packed_dtypes:
            raise InvalidInput("tlx.ops.mm_mxfp expects packed E2M1 a and b; "
                               f"got a.dtype={a.dtype}, b.dtype={b.dtype}")
        if sf_layout not in ("natural", "cublas_blocked"):
            raise InvalidInput("tlx.ops.mm_mxfp supports only natural or cublas_blocked scales for E2M1; "
                               f"got sf_layout={sf_layout!r}")
    elif a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise InvalidInput("tlx.ops.mm_mxfp expects E4M3 a and b; "
                           f"got a.dtype={a.dtype}, b.dtype={b.dtype}")
    valid_scale_dtypes = ((torch.uint8, torch.float8_e8m0fnu) if sf_layout == "mfma_preshuffled" else
                          (torch.float8_e8m0fnu, ))
    if a_scale.dtype not in valid_scale_dtypes or b_scale.dtype not in valid_scale_dtypes:
        raise InvalidInput("tlx.ops.mm_mxfp expects E8M0 a_scale and b_scale; "
                           f"got a_scale.dtype={a_scale.dtype}, b_scale.dtype={b_scale.dtype}")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_mxfp expects all inputs to be contiguous")
    if target is not None:
        _check_explicit_target(target, tensors)
    elif a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors[1:]):
        raise InvalidInput("tlx.ops.mm_mxfp expects all inputs on the same CUDA device; "
                           f"got {[tensor.device for tensor in tensors]}")
    _check_mm_mxfp_scales(a_scale, b_scale, M=M, N=N, K=K, sf_layout=sf_layout)
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise InvalidInput("tlx.ops.mm_mxfp expects out to be a tensor or None")
        if out.shape != (M, N) or out.dtype != torch.bfloat16 or out.device != a.device or not out.is_contiguous():
            raise InvalidInput("tlx.ops.mm_mxfp out must be contiguous BF16 [M, N] on a's device; "
                               f"got shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}")
        if any(torch._C._overlaps(out, tensor) for tensor in tensors):
            raise InvalidInput("tlx.ops.mm_mxfp out must not overlap any input")
    space_name, invariance = _normalize_space_arg("mm_mxfp", space)
    if space_name is not None and space_name not in ("heuristic", "full"):
        raise InvalidInput(f"tlx.ops.mm_mxfp does not provide space={space_name!r}")

    fn, spec = impl_for("mm_mxfp", device=a.device) if target is None else impl_for("mm_mxfp", target=target)
    if space_name is None:
        space_name = spec.default_space
    tma_tensors = tensors if out is None else (*tensors, out)
    check_inputs(spec, dtype=a.dtype, base_ptrs=tuple(tensor.data_ptr() for tensor in tma_tensors))
    check_backward(spec, *tensors, out)
    _check_enforced("mm_mxfp", spec, invariance)
    return fn, spec, space_name, fp4


def mm_mxfp(a, a_scale, b, b_scale, *, a_dtype="e4m3", b_dtype="e4m3", out=None, sf_layout="natural", space=None):
    """``a @ b.T`` over pre-quantized MX inputs, returning BF16 ``[M, N]``.

    ``a_dtype`` and ``b_dtype`` must both be ``"e4m3"`` or, on gfx950, both ``"e2m1"``.
    For E4M3, ``a`` and ``b`` have shapes ``[M, K]`` and ``[N, K]``. For E2M1, they have
    shapes ``[M, K // 2]`` and ``[N, K // 2]`` with two values per byte (low nibble first),
    stored as ``torch.uint8`` or ``torch.float4_e2m1fn_x2``. Both operands are contiguous
    and K-major; logical K must be a multiple of 128.
    M and N may be ragged on gfx950; sm100 takes a ragged M (TMA zero-fills the rows past M and clips their
    stores) with a 128-aligned N, and gfx1250 requires 256-aligned M and N with K of at least 256.
    Each run of 32 values along K has one E8M0 scale. ``sf_layout="natural"``
    takes ``[M, K // 32]`` and ``[N, K // 32]`` scales; ``"cublas_blocked"``
    takes the swizzled byte layout returned by torchao's
    ``MXTensor.to_mx(..., is_swizzled_scales=True)`` and pads its final M atom
    to 128 rows. ``"mfma_preshuffled"`` accepts the packed XDL32 scale layout
    used by supported shape-selected FlyDSL configs: repeat-2 A / repeat-3 B
    for 128x192 tiles, repeat-4 A / repeat-3 B for 256x192 tiles, and repeat-2
    A / repeat-4 B for 128x256 tiles. Each 96-row B chunk in a 192-wide tile
    occupies 128 physical rows. E2M1 supports only natural and cuBLAS-blocked
    scales. A supplied ``out`` is returned by identity.
    Forward-only.

    ``space=None`` uses "full" on sm100 (autotuning) and "heuristic" on gfx950
    and gfx1250. "heuristic" launches one shape-picked config without
    autotuning; gfx950 and gfx1250 provide only this space. A ``Space`` is also
    accepted; its invariance request is validated but not enforced yet.
    """
    fn, _, space_name, fp4 = _mm_mxfp_dispatch(a, a_scale, b, b_scale, a_dtype=a_dtype, b_dtype=b_dtype, out=out,
                                               sf_layout=sf_layout, space=space)
    if fp4:
        return fn(a, a_scale, b, b_scale, out=out, sf_layout=sf_layout, space=space_name, fp4=True)
    return fn(a, a_scale, b, b_scale, out=out, sf_layout=sf_layout, space=space_name)


def _mm_mxfp_launch_plan(a, a_scale, b, b_scale, *, target, a_dtype="e4m3", b_dtype="e4m3", out=None,
                         sf_layout="natural", space=None):
    """The ``LaunchPlan`` for ``mm_mxfp`` on an explicit target; CPU tensors."""
    _, spec, space_name, _ = _mm_mxfp_dispatch(a, a_scale, b, b_scale, a_dtype=a_dtype, b_dtype=b_dtype, out=out,
                                               sf_layout=sf_layout, space=space, target=target)
    return _launch_plan_impl(spec)(a, a_scale, b, b_scale, out=out, sf_layout=sf_layout, space=space_name,
                                   target=target)


# Inductor's analysis of the Triton kernels a triton_op launches knows only the core Triton ops. These are the reads
# and writes, by operand index, of the AMD buffer ops the gfx950 mm_mxfp kernels use.
_AMD_BUFFER_OP_ACCESSES = (
    ("amdg.buffer_load", (0, ), None),
    ("amdg.buffer_store", None, (1, )),
    ("amdg.buffer_load_to_local", (1, ), None),
    ("ttg.async_copy_global_to_local", (0, ), None),
)


def _register_amd_buffer_op_accesses(op, tensors):
    try:
        from torch._higher_order_ops.triton_kernel_wrap import register_kernel_access_op
    except ImportError:
        from torch._guards import detect_fake_mode

        # Inductor never analyzes an eager call; a traced one would compile to a graph that misses the writes.
        if detect_fake_mode(tensors) is not None:
            raise UnsupportedOp(f"tlx.ops.{op} cannot be traced for torch.compile or export with this torch: it has no "
                                "register_kernel_access_op, so Inductor would not see the kernels' writes") from None
        return
    for name, reads, writes in _AMD_BUFFER_OP_ACCESSES:
        register_kernel_access_op(name, read_indexes=reads, write_indexes=writes)


def mm_mxfp_launch(a, a_scale, b, b_scale, *, out, config, sf_layout="natural"):
    """The launches of ``mm_mxfp`` with an explicit ``config``, as a tuple of ``(kernel, grid, args, kwargs)``.

    For callers that must launch the Triton kernels themselves, e.g. a ``torch.library.triton_op`` that runs
    ``wrap_triton(kernel)[grid](*args, **kwargs)`` for each launch, in order, so that AOTInductor compiles them into
    the exported artifact. Same operands as ``mm_mxfp`` with natural scales; the result is written to the contiguous
    BF16 ``(M, N)`` ``out``. ``config`` names an entry of :func:`mm_mxfp_configs`. A split-K config returns the GEMM
    followed by its reduction, through a workspace this call allocates. The launches never branch on M, so they work
    on fake tensors with a symbolic M. M must be a positive multiple of the config's ``row_multiple``, with ``M * K``,
    ``2 * M * N``, ``split_k * M * N`` and, for split-K, ``4 * M * N`` below ``2**31``. A concrete M that breaks these
    raises ``InvalidInput``; a symbolic M is bounded by them with ``torch._check``, which does not specialize it. Each
    call registers the memory effects of the AMD buffer ops the kernels use (``amdg.buffer_load``,
    ``amdg.buffer_store``, ``amdg.buffer_load_to_local`` and ``ttg.async_copy_global_to_local``) with
    ``torch._higher_order_ops.triton_kernel_wrap.register_kernel_access_op``, so that Inductor sees the writes to
    ``out``. With a torch that has no such function, a call on fake tensors, as when tracing for ``torch.compile`` or
    export, raises ``UnsupportedOp``. gfx950 only.
    """
    import torch

    tensors = (a, a_scale, b, b_scale, out)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_mxfp_launch expects tensor inputs and out")
    _register_amd_buffer_op_accesses("mm_mxfp_launch", tensors)
    if a.ndim != 2 or b.ndim != 2:
        raise InvalidInput("tlx.ops.mm_mxfp_launch expects rank-2 a and b; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    fn, spec = impl_for("mm_mxfp_launch", device=a.device)
    check_inputs(spec, dtype=a.dtype)
    check_backward(spec, *tensors)
    return fn(a, a_scale, b, b_scale, out=out, config=config, sf_layout=sf_layout)


def mm_mxfp_configs(m, n, k, *, device=None, around=None):
    """Explicit configs for :func:`mm_mxfp_launch` on a natural-scale ``[m, k] x [n, k]`` problem.

    Returns ``MmMxfpConfig(name, row_multiple)`` entries to time and pin. ``m`` is the row count the caller times
    at; each config also runs any other M padded to its ``row_multiple``. Without ``around`` the entries vary the
    kernel and its split-K; ``around=name`` returns that config, validated, followed by its neighbours in the
    remaining tuning fields. gfx950 only.
    """
    import torch

    fn, _ = impl_for("mm_mxfp_configs", device=device)
    target = torch.device("cuda") if device is None else torch.device(device)
    cu_count = torch.cuda.get_device_properties(target).multi_processor_count
    return fn(m, n, k, cu_count=cu_count, around=around)


def mm_fp8(a, a_scale, b, b_scale, *, out=None, space=None):
    """``(a @ b.T) * a_scale[:, None] * b_scale[None, :]`` over FP8 E4M3 inputs, returning BF16 ``[M, N]``.

    ``a`` is E4M3 ``[M, K]`` and ``b`` is E4M3 ``[N, K]`` (K-major, as for a linear weight), both contiguous;
    ``a_scale`` holds one FP32 scale per row of ``a`` and ``b_scale`` one per row of ``b`` (``[M]`` / ``[N]``, or
    ``[M, 1]`` / ``[N, 1]``). Products accumulate in FP32; both scales are applied to the accumulator and the
    result is rounded to BF16, as in aiter's ``gemm_a8w8`` and ``torch._scaled_mm`` with row-wise scales. M and N
    may be ragged; K must be a multiple of 128. ``out``, if given, is a BF16 ``[M, N]`` tensor with unit column
    stride (rows may be strided) and is returned by identity. Forward-only. Only ``space="heuristic"`` is provided.
    """
    import torch

    tensors = (a, a_scale, b, b_scale)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_fp8 expects tensor inputs")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise InvalidInput("tlx.ops.mm_fp8 expects a [M, K] and b [N, K]; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    M, K = a.shape
    N = b.shape[0]
    if min(M, N, K) <= 0:
        raise InvalidInput(f"tlx.ops.mm_fp8 requires positive M, N and K; got M={M}, N={N}, K={K}")
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        raise InvalidInput(f"tlx.ops.mm_fp8 expects E4M3 a and b; got a.dtype={a.dtype}, b.dtype={b.dtype}")
    if a_scale.dtype != torch.float32 or b_scale.dtype != torch.float32:
        raise InvalidInput("tlx.ops.mm_fp8 expects FP32 scales; "
                           f"got a_scale.dtype={a_scale.dtype}, b_scale.dtype={b_scale.dtype}")
    if a_scale.shape not in ((M, ), (M, 1)) or b_scale.shape not in ((N, ), (N, 1)):
        raise InvalidInput("tlx.ops.mm_fp8 expects a_scale [M] or [M, 1] and b_scale [N] or [N, 1]; "
                           f"got {tuple(a_scale.shape)} and {tuple(b_scale.shape)}")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_fp8 expects all inputs to be contiguous")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors[1:]):
        raise InvalidInput("tlx.ops.mm_fp8 expects all inputs on the same CUDA device; "
                           f"got {[tensor.device for tensor in tensors]}")
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise InvalidInput("tlx.ops.mm_fp8 expects out to be a tensor or None")
        if (out.shape != (M, N) or out.dtype != torch.bfloat16 or out.device != a.device or out.stride(1) != 1
                or (M > 1 and out.stride(0) < N)):
            raise InvalidInput("tlx.ops.mm_fp8 out must be BF16 [M, N] on a's device with unit column stride and "
                               f"non-overlapping rows; got shape={tuple(out.shape)}, stride={out.stride()}, "
                               f"dtype={out.dtype}, device={out.device}")
        if any(torch._C._overlaps(out, tensor) for tensor in tensors):
            raise InvalidInput("tlx.ops.mm_fp8 out must not overlap any input")
    space_name, invariance = _normalize_space_arg("mm_fp8", space)
    _check_single_config_space("mm_fp8", space_name)
    fn, spec = impl_for("mm_fp8", device=a.device)
    check_inputs(spec, dtype=a.dtype, K=K)
    check_backward(spec, *tensors, out)
    _check_enforced("mm_fp8", spec, invariance)
    with torch.cuda.device(a.device):
        return fn(a, a_scale.view(-1), b, b_scale.view(-1), out=out)


def _check_mm_mxfp6_scales(a_scale, b_scale, *, M, N, K, sf_layout):
    if sf_layout == "natural":
        expected_a, expected_b = (M, K // 32), (N, K // 32)
        if a_scale.shape != expected_a or b_scale.shape != expected_b:
            raise InvalidInput("tlx.ops.mm_mxfp6 natural scales must have exact shapes "
                               f"a_scale={expected_a}, b_scale={expected_b}; got "
                               f"a_scale={tuple(a_scale.shape)}, b_scale={tuple(b_scale.shape)}")
        return
    if sf_layout == "mn_major":
        expected_a, expected_b = (K // 32, M), (K // 32, N)
        if a_scale.shape != expected_a or b_scale.shape != expected_b:
            raise InvalidInput("tlx.ops.mm_mxfp6 mn_major scales must have exact shapes "
                               f"a_scale={expected_a}, b_scale={expected_b}; got "
                               f"a_scale={tuple(a_scale.shape)}, b_scale={tuple(b_scale.shape)}")
        return
    if sf_layout != "cublas_blocked":
        raise InvalidInput("tlx.ops.mm_mxfp6 sf_layout must be 'natural', 'mn_major' or 'cublas_blocked'; "
                           f"got {sf_layout!r}")
    # M, N and K are 128-aligned, so the 128x4 atoms need no padding.
    if a_scale.numel() != M * K // 32 or b_scale.numel() != N * K // 32:
        raise InvalidInput("tlx.ops.mm_mxfp6 cublas_blocked scales must contain exactly "
                           f"{M * K // 32} a-scale and {N * K // 32} b-scale bytes; "
                           f"got {a_scale.numel()} and {b_scale.numel()}")


def mm_mxfp6(a, a_scale, b, b_scale, *, out=None, sf_layout="natural", space="full", a_format="e2m3", b_format="e3m2"):
    """``a @ b.T`` over pre-quantized MXFP6 inputs, returning BF16 ``[M, N]``.

    ``a`` is contiguous dense-packed ``[M, K]`` and ``b`` is contiguous
    dense-packed ``[N, K]`` (K-major, as for a linear weight), both uint8
    with groups of 16 codes per 12 bytes LSB-first and the K dim padded to
    the unpacked width; M, N and K must be multiples of 128. The format
    arguments ``a_format`` and ``b_format`` independently select "e2m3"
    or "e3m2", defaulting to E2M3 A x E3M2 B. They specialize the kernel
    as constexpr arguments. Each run of 32 values along K
    has one E8M0 scale. ``sf_layout="natural"`` takes ``[M, K // 32]`` and
    ``[N, K // 32]`` scales; ``"mn_major"`` (gfx950 only) takes their
    transposes, ``[K // 32, M]`` and ``[K // 32, N]``; ``"cublas_blocked"``
    (sm100 only) takes the swizzled byte layout returned by torchao's
    ``MXTensor.to_mx(..., is_swizzled_scales=True)``.
    Quantize with torchao (``elem_dtype="fp6_e2m3"`` / ``"fp6_e3m2"``), shift
    its unpacked codes down (``qdata >> 2``), and dense-pack. A supplied
    ``out`` is returned by identity. Forward-only.

    ``space`` defaults to "full" (autotune; the first call per shape compiles
    and benchmarks the pruned space). "heuristic" launches one shape-picked
    config without autotuning.
    """
    import torch

    if a_format not in ("e2m3", "e3m2") or b_format not in ("e2m3", "e3m2"):
        raise InvalidInput("tlx.ops.mm_mxfp6 a_format and b_format must each be 'e2m3' or 'e3m2'")
    tensors = (a, a_scale, b, b_scale)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_mxfp6 expects tensor inputs")
    if a.ndim != 2 or b.ndim != 2:
        raise InvalidInput("tlx.ops.mm_mxfp6 expects rank-2 a and b; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    M, K = a.shape
    N, b_k = b.shape
    if b_k != K:
        raise InvalidInput("tlx.ops.mm_mxfp6 reduction dimensions must match; "
                           f"got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
    if min(M, N, K) <= 0 or M % 128 or N % 128 or K % 128:
        raise InvalidInput("tlx.ops.mm_mxfp6 requires positive M, N and K divisible by 128; "
                           f"got M={M}, N={N}, K={K}")
    if a.dtype != torch.uint8 or b.dtype != torch.uint8:
        raise InvalidInput("tlx.ops.mm_mxfp6 expects dense-packed uint8 a and b; "
                           f"got a.dtype={a.dtype}, b.dtype={b.dtype}")
    if a_scale.dtype != torch.float8_e8m0fnu or b_scale.dtype != torch.float8_e8m0fnu:
        raise InvalidInput("tlx.ops.mm_mxfp6 expects E8M0 a_scale and b_scale; "
                           f"got a_scale.dtype={a_scale.dtype}, b_scale.dtype={b_scale.dtype}")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise InvalidInput("tlx.ops.mm_mxfp6 expects all inputs to be contiguous")
    if a.device.type != "cuda" or any(tensor.device != a.device for tensor in tensors[1:]):
        raise InvalidInput("tlx.ops.mm_mxfp6 expects all inputs on the same CUDA device; "
                           f"got {[tensor.device for tensor in tensors]}")
    _check_mm_mxfp6_scales(a_scale, b_scale, M=M, N=N, K=K, sf_layout=sf_layout)
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise InvalidInput("tlx.ops.mm_mxfp6 expects out to be a tensor or None")
        if out.shape != (M, N) or out.dtype != torch.bfloat16 or out.device != a.device or not out.is_contiguous():
            raise InvalidInput("tlx.ops.mm_mxfp6 out must be contiguous BF16 [M, N] on a's device; "
                               f"got shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}")
        if any(torch._C._overlaps(out, tensor) for tensor in tensors):
            raise InvalidInput("tlx.ops.mm_mxfp6 out must not overlap any input")
    if space not in ("heuristic", "full"):
        raise InvalidInput(f"tlx.ops.mm_mxfp6 does not provide space={space!r}")

    fn, spec = impl_for("mm_mxfp6", device=a.device)
    tma_tensors = tensors if out is None else (*tensors, out)
    check_inputs(spec, dtype=a.dtype, base_ptrs=tuple(tensor.data_ptr() for tensor in tma_tensors))
    check_backward(spec, *tensors, out)
    return fn(a, a_scale, b, b_scale, out=out, sf_layout=sf_layout, space=space, a_format=a_format, b_format=b_format)


def _grouped_gemm_dispatch(group_a, group_b, *, space, target=None):
    """``grouped_gemm`` validation and dispatch, shared by the op and its launch plan."""
    import torch

    if not isinstance(group_a, (list, tuple)) or not isinstance(group_b, (list, tuple)):
        raise InvalidInput("tlx.ops.grouped_gemm expects group_a and group_b to be lists or tuples")
    group_a = tuple(group_a)
    group_b = tuple(group_b)
    if len(group_a) != len(group_b):
        raise InvalidInput("tlx.ops.grouped_gemm operand groups must have the same length; "
                           f"got len(group_a)={len(group_a)}, len(group_b)={len(group_b)}")
    if not group_a:
        raise InvalidInput("tlx.ops.grouped_gemm requires at least one matrix pair")

    for index, (a, b) in enumerate(zip(group_a, group_b)):
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            raise InvalidInput("tlx.ops.grouped_gemm expects tensor elements; "
                               f"pair {index} has a={type(a).__name__}, b={type(b).__name__}")
        if a.ndim != 2 or b.ndim != 2:
            raise InvalidInput("tlx.ops.grouped_gemm expects rank-2 tensors; "
                               f"pair {index} has a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
        if any(dim <= 0 for dim in (*a.shape, *b.shape)):
            raise InvalidInput("tlx.ops.grouped_gemm dimensions must be positive; "
                               f"pair {index} has a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
        if a.shape[1] != b.shape[0]:
            raise InvalidInput("tlx.ops.grouped_gemm reduction dimensions must match; "
                               f"pair {index} has a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)}")
        if a.stride() != (a.shape[1], 1):
            raise InvalidInput("tlx.ops.grouped_gemm requires row-major A tensors; "
                               f"pair {index} has a.stride={a.stride()}")
        if b.stride() != (1, b.shape[0]):
            raise InvalidInput("tlx.ops.grouped_gemm requires column-major B tensors; "
                               f"pair {index} has b.stride={b.stride()}")

    dtype = group_a[0].dtype
    device = group_a[0].device
    for index, tensor in enumerate((*group_a, *group_b)):
        if tensor.dtype != dtype or tensor.device != device:
            raise InvalidInput("tlx.ops.grouped_gemm operands must share a dtype and device; "
                               f"tensor {index} is ({tensor.dtype}, {tensor.device}), expected ({dtype}, {device})")

    _check_explicit_target(target, (*group_a, *group_b))
    space_name, invariance = _normalize_space_arg("grouped_gemm", space)
    _check_single_config_space("grouped_gemm", space_name)
    fn, spec = impl_for("grouped_gemm", device=device) if target is None else impl_for("grouped_gemm", target=target)
    # TMA implementations describe A, the zero-copy B.T view, and C as
    # row-major tensors. Direct-load implementations ignore these facts.
    row_strides = tuple(stride for a, b in zip(group_a, group_b) for stride in (a.stride(0), b.stride(1), b.shape[1]))
    base_ptrs = tuple(tensor.data_ptr() for pair in zip(group_a, group_b) for tensor in pair)
    check_inputs(
        spec,
        dtype=dtype,
        row_strides=row_strides,
        base_ptrs=base_ptrs,
        elem_bytes=group_a[0].element_size(),
    )
    check_backward(spec, *group_a, *group_b)
    _check_enforced("grouped_gemm", spec, invariance)
    return fn, spec, group_a, group_b


def grouped_gemm(group_a, group_b, *, space=None):
    """Run a ragged group of FP16 ``A[i] @ B[i]`` products.

    ``A[i]`` must be rank-2 row-major. ``B[i]`` must be a rank-2 column-major
    view with K contiguous. The operation is currently forward-only;
    architecture-specific alignment restrictions may also apply.
    ``space=`` takes no search space today; a ``Space`` is accepted only to
    carry a ``BitwiseInvarianceSpec``, which is validated but not enforced yet.
    """
    fn, _, group_a, group_b = _grouped_gemm_dispatch(group_a, group_b, space=space)
    return fn(group_a, group_b)


def _grouped_gemm_launch_plan(group_a, group_b, *, target, space=None):
    """The ``LaunchPlan`` for ``grouped_gemm`` on an explicit target; CPU tensors."""
    _, spec, group_a, group_b = _grouped_gemm_dispatch(group_a, group_b, space=space, target=target)
    return _launch_plan_impl(spec)(group_a, group_b, target=target)


def _check_grouped_mm_operands(op, a, b, offs):
    import torch

    if not all(isinstance(t, torch.Tensor) for t in (a, b, offs)):
        raise InvalidInput(f"tlx.ops.{op} expects tensors a, b and offs")
    if a.ndim != 2 or b.ndim != 3 or offs.ndim != 1:
        raise InvalidInput(f"tlx.ops.{op} expects a [rows, K], b [groups, K, N] and offs [groups]; got "
                           f"{tuple(a.shape)}, {tuple(b.shape)} and {tuple(offs.shape)}")
    if a.shape[1] != b.shape[1] or offs.shape[0] != b.shape[0]:
        raise InvalidInput(f"tlx.ops.{op} expects a [rows, K], b [groups, K, N] and offs [groups]; got "
                           f"{tuple(a.shape)}, {tuple(b.shape)} and {tuple(offs.shape)}")
    if offs.dtype != torch.int32:
        raise InvalidInput(f"tlx.ops.{op} expects int32 offs; got {offs.dtype}")
    if b.dtype != a.dtype:
        raise InvalidInput(f"tlx.ops.{op} expects a and b in one dtype; got {a.dtype} and {b.dtype}")
    if b.device != a.device or offs.device != a.device:
        raise InvalidInput(f"tlx.ops.{op} expects all tensors on one device")
    if not a.is_contiguous():
        raise InvalidInput(f"tlx.ops.{op} expects a row-major contiguous a; got strides {a.stride()}")


def grouped_mm(a, b, offs, *, space=None):
    """M-grouped GEMM over row offsets: ``torch._grouped_mm(a, b, offs=offs)`` for 2-D ``a`` and 3-D ``b``. BF16.

    Group ``g`` owns rows ``[offs[g - 1], offs[g])`` of ``a`` (``offs[-1]`` read as 0) and multiplies them by ``b[g]``:
    ``out[rows of g] = a[rows of g] @ b[g]``. ``a`` is a contiguous ``[rows, K]``; ``b`` is ``[groups, K, N]``, either
    contiguous or the transposed view of a contiguous ``[groups, N, K]`` (as ``w.transpose(-2, -1)`` gives a weight's
    input gradient); ``offs`` is an int32 ``[groups]`` of non-decreasing group ends with ``offs[-1] <= rows``. Groups
    may be empty and any size. Returns a new ``[rows, N]`` tensor; its rows from ``offs[-1]`` on are not written.

    The sums run in FP32 over K in order and round once, as torch's grouped GEMM does: the output is bitwise
    ``torch._grouped_mm``'s. Deterministic and batch invariant: a row's output depends only on that row and its group's
    ``b``. Forward only. Supported on sm90: ``K`` a multiple of 64 and at least 128, ``N`` a multiple of 128, at most
    1024 groups, and ``a`` and ``b`` starting on 16-byte boundaries (TMA reads them).
    """
    import torch

    _check_grouped_mm_operands("grouped_mm", a, b, offs)
    if not (b.is_contiguous() or b.transpose(-2, -1).is_contiguous()):
        raise InvalidInput("tlx.ops.grouped_mm expects b contiguous or the transposed view of a contiguous tensor; "
                           f"got strides {b.stride()}")
    space_name, invariance = _normalize_space_arg("grouped_mm", space)
    _check_single_config_space("grouped_mm", space_name)
    fn, spec = impl_for("grouped_mm", device=a.device)
    check_inputs(spec, dtype=a.dtype, G=b.shape[0], K=b.shape[1], N=b.shape[2], base_ptrs=(a.data_ptr(), b.data_ptr()))
    check_backward(spec, a, b)
    _check_enforced("grouped_mm", spec, invariance)
    with torch.cuda.device(a.device):
        return fn(a, b, offs.contiguous())


def grouped_mm_swiglu(a, b, offs, *, space=None):
    """``grouped_mm`` with a fused SwiGLU on its output. BF16. Returns ``(h, act)``.

    ``h = grouped_mm(a, b, offs)`` is ``[rows, 2F]`` (bitwise ``torch._grouped_mm``'s), holding the up projection in
    columns ``[0, F)`` and the gate in ``[F, 2F)``; ``act`` is ``[rows, F]``::

        act = bf16(bf16(silu(gate)) * up),   silu(x) = x / (1 + exp(-x))

    with ``up`` and ``gate`` the BF16 values of ``h`` and the math in FP32 with a correctly rounded division, which is
    ``(F.silu(gate.float()).bfloat16().float() * up.float()).bfloat16()``. Both are computed in the GEMM's epilogue, so
    ``act`` costs no second pass over ``h``. Rows from ``offs[-1]`` on are not written. Deterministic and batch
    invariant. Forward only. ``a`` and ``offs`` are as for ``grouped_mm``; ``b`` is a contiguous ``[groups, K, 2F]``.
    Supported on sm90: ``K`` a multiple of 64 and at least 128, ``F`` a multiple of 64, at most 1024 groups, ``a``
    and ``b`` starting on 16-byte boundaries.
    """
    import torch

    _check_grouped_mm_operands("grouped_mm_swiglu", a, b, offs)
    if not b.is_contiguous() or b.shape[2] % 2:
        raise InvalidInput("tlx.ops.grouped_mm_swiglu expects a contiguous b [groups, K, 2F]; got shape "
                           f"{tuple(b.shape)}, strides {b.stride()}")
    space_name, invariance = _normalize_space_arg("grouped_mm_swiglu", space)
    _check_single_config_space("grouped_mm_swiglu", space_name)
    fn, spec = impl_for("grouped_mm_swiglu", device=a.device)
    check_inputs(spec, dtype=a.dtype, G=b.shape[0], K=b.shape[1], N=b.shape[2], base_ptrs=(a.data_ptr(), b.data_ptr()))
    check_backward(spec, a, b)
    _check_enforced("grouped_mm_swiglu", spec, invariance)
    with torch.cuda.device(a.device):
        return fn(a, b, offs.contiguous())


def _grouped_gemm_mxfp8_dims(x, w, split_sizes):
    GM, K = x.shape
    G = split_sizes.shape[0]
    if w.ndim == 3:
        w_groups, N, w_k = w.shape
        if w_groups != G:
            raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects w.shape[0] == G; "
                               f"got w.shape={tuple(w.shape)}, G={G}")
    else:
        grouped_n, w_k = w.shape
        if G == 0 or grouped_n % G != 0:
            raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects packed w.shape[0] divisible by G; "
                               f"got w.shape={tuple(w.shape)}, G={G}")
        N = grouped_n // G
    return GM, G, N, K, w_k


def _check_grouped_gemm_mxfp8_scales(x_scale, w_scale, w, *, GM, G, N, K, sf_layout):
    scale_k = K // 32
    if sf_layout == "natural":
        expected_x = (GM, scale_k)
        expected_w = (G, N, scale_k) if w.ndim == 3 else (G * N, scale_k)
        if x_scale.shape != expected_x or w_scale.shape != expected_w:
            raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 natural scales must have exact shapes "
                               f"x_scale={expected_x}, w_scale={expected_w}; got "
                               f"x_scale={tuple(x_scale.shape)}, w_scale={tuple(w_scale.shape)}")
        return

    if sf_layout != "cublas_blocked":
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 sf_layout must be 'natural' or "
                           f"'cublas_blocked'; got {sf_layout!r}")
    if x_scale.ndim != 2 or w_scale.ndim != 2:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 cublas_blocked scales must be rank-2 byte tensors; "
                           f"got x_scale.ndim={x_scale.ndim}, w_scale.ndim={w_scale.ndim}")
    padded_scale_k = ((scale_k + 3) // 4) * 4
    expected_x_bytes = ((GM + 127) // 128) * 128 * padded_scale_k
    expected_w_bytes = G * ((N + 127) // 128) * 128 * padded_scale_k
    x_bytes = x_scale.numel() * x_scale.element_size()
    w_bytes = w_scale.numel() * w_scale.element_size()
    if x_bytes != expected_x_bytes or w_bytes != expected_w_bytes:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 cublas_blocked scales must contain exactly "
                           f"{expected_x_bytes} x-scale bytes and {expected_w_bytes} w-scale bytes; "
                           f"got {x_bytes} and {w_bytes}")


def _check_grouped_gemm_mxfp8_out(out, tensors, *, GM, N, device):
    import torch

    if out is None:
        return
    if not isinstance(out, torch.Tensor):
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects out to be a tensor or None")
    if out.shape != (GM, N) or out.dtype != torch.bfloat16 or out.device != device or not out.is_contiguous():
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 out must be contiguous BF16 [GM, N] on x's device; "
                           f"got shape={tuple(out.shape)}, dtype={out.dtype}, device={out.device}")
    if any(torch._C._overlaps(out, tensor) for tensor in tensors):
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 out must not overlap any input")


def grouped_gemm_mxfp8(x, x_scale, w, w_scale, split_sizes, *, out=None, num_sms=None, sf_layout="natural", space=None):
    """Run a forward-only SM100 or gfx950 grouped GEMM over pre-quantized MXFP8 inputs.

    ``x`` is contiguous ``[GM, K]`` and ``w`` is contiguous ``[G, N, K]``
    or packed ``[G * N, K]`` E4M3 data. Natural E8M0 scales match those
    logical data shapes with a final ``K // 32`` dimension. CuBLAS-blocked
    scales are rank-2 opaque byte tensors with exact 128x4-atom storage.

    ``split_sizes`` stays on device: the kernel validates that values are
    nonnegative, every prefix is 128-aligned, and the final sum is ``GM``.
    The BF16 result has shape ``[GM, N]``; a supplied ``out`` is returned by
    identity. ``num_sms`` defaults to all SMs (CUs on AMD) on ``x.device``.
    ``space=`` takes no search space today; a ``Space`` is accepted only to
    carry a ``BitwiseInvarianceSpec``, which is validated but not enforced yet.
    """
    import torch

    tensors = (x, x_scale, w, w_scale, split_sizes)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects tensor inputs")
    if x.ndim != 2 or w.ndim not in (2, 3) or split_sizes.ndim != 1:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects x/w/split_sizes ranks 2/(2 or 3)/1; "
                           f"got {x.ndim}/{w.ndim}/{split_sizes.ndim}")

    GM, G, N, K, w_k = _grouped_gemm_mxfp8_dims(x, w, split_sizes)
    if min(GM, G, N, K) <= 0:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 requires positive GM, G, N, and K; "
                           f"got GM={GM}, G={G}, N={N}, K={K}")
    if w_k != K:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 reduction dimensions must match; "
                           f"got x.shape={tuple(x.shape)}, w.shape={tuple(w.shape)}")
    if GM % 128 != 0 or K % 128 != 0:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 requires GM and K divisible by 128; "
                           f"got GM={GM}, K={K}")

    if x.dtype != torch.float8_e4m3fn or w.dtype != torch.float8_e4m3fn:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects E4M3 x and w; "
                           f"got x.dtype={x.dtype}, w.dtype={w.dtype}")
    if x_scale.dtype != torch.float8_e8m0fnu or w_scale.dtype != torch.float8_e8m0fnu:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects E8M0 x_scale and w_scale; "
                           f"got x_scale.dtype={x_scale.dtype}, w_scale.dtype={w_scale.dtype}")
    if split_sizes.dtype != torch.int32:
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects split_sizes.dtype == torch.int32; "
                           f"got {split_sizes.dtype}")
    if not all(tensor.is_contiguous() for tensor in tensors):
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects all inputs to be contiguous")
    if x.device.type != "cuda" or any(tensor.device != x.device for tensor in tensors[1:]):
        raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 expects all inputs on the same CUDA device; "
                           f"got {[tensor.device for tensor in tensors]}")

    _check_grouped_gemm_mxfp8_scales(x_scale, w_scale, w, GM=GM, G=G, N=N, K=K, sf_layout=sf_layout)
    if num_sms is not None:
        device_sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        if type(num_sms) is not int or not 1 <= num_sms <= device_sms:
            raise InvalidInput("tlx.ops.grouped_gemm_mxfp8 num_sms must be an int in "
                               f"[1, {device_sms}] for {x.device}; got {num_sms!r}")
    _check_grouped_gemm_mxfp8_out(out, tensors, GM=GM, N=N, device=x.device)

    space_name, invariance = _normalize_space_arg("grouped_gemm_mxfp8", space)
    _check_single_config_space("grouped_gemm_mxfp8", space_name)
    fn, spec = impl_for("grouped_gemm_mxfp8", device=x.device)
    tma_tensors = (x, x_scale, w, w_scale) if out is None else (x, x_scale, w, w_scale, out)
    check_inputs(
        spec,
        dtype=x.dtype,
        row_bytes=(
            x.stride(0) * x.element_size(),
            w.stride(-2) * w.element_size(),
            N * torch.bfloat16.itemsize,
        ),
        base_ptrs=tuple(tensor.data_ptr() for tensor in tma_tensors),
    )
    check_backward(spec, x, x_scale, w, w_scale, split_sizes, out)
    _check_enforced("grouped_gemm_mxfp8", spec, invariance)
    return fn(
        x,
        x_scale,
        w,
        w_scale,
        split_sizes,
        out=out,
        num_sms=num_sms,
        sf_layout=sf_layout,
    )


# The local-expert histogram and the [next_pow2(topk), next_pow2(H)] fp32 finalize tile live in registers. 2**16
# elements fit 4 warps without spilling; 2**17 is a whole gfx950 CU register file and spills at any warp count.
_MOE_MAX_LOCAL_EXPERTS = 512
_MOE_MAX_FINALIZE_TILE = 1 << 16


def moe(x, topk_weights, topk_ids, w13, w2, *, expert_start=0, post_norm_weight=None, post_norm_eps=1e-6,
        post_norm_gain=0.0, out=None, space=None):
    """Routed SiLU-gated mixture of experts over precomputed top-k routing. Forward only, bf16.

    For each token ``t`` returns ``sum_k topk_weights[t, k] * f(y_k)`` where, for local expert
    ``e = topk_ids[t, k] - expert_start``, ``y_k = (silu(x[t] @ w13[e, :I].T) * (x[t] @ w13[e, I:].T)) @ w2[e].T``.
    ``f`` is the identity, or with ``post_norm_weight`` an RMSNorm without affine of
    ``bf16((post_norm_weight + post_norm_gain) * y_k)``. Routes whose id falls outside
    ``[expert_start, expert_start + E)`` belong to other expert-parallel ranks and contribute zero.

    Shapes: ``x (T, K)``, ``topk_weights``/``topk_ids (T, topk)``, ``w13 (E, 2I, K)``, ``w2 (E, H, I)``,
    ``post_norm_weight (H,)``; returns or fills ``out (T, H)``. ``K``, ``I`` and ``H`` must be positive multiples
    of 128, ``E <= 512`` and ``next_pow2(topk) * next_pow2(H) <= 2**16``. Ids are never read on the host, so
    the call is graph-capturable.
    Only ``space="heuristic"`` is provided.
    """
    import torch

    tensors = (x, topk_weights, topk_ids, w13, w2)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise InvalidInput("tlx.ops.moe expects tensor x, topk_weights, topk_ids, w13 and w2")
    if x.ndim != 2 or topk_ids.ndim != 2 or w13.ndim != 3 or w2.ndim != 3:
        raise InvalidInput("tlx.ops.moe expects x (T, K), topk_ids (T, topk), w13 (E, 2I, K) and w2 (E, H, I); got "
                           f"{[tuple(t.shape) for t in (x, topk_ids, w13, w2)]}")
    T, K = x.shape
    E, two_i, w13_k = w13.shape
    I = two_i // 2
    H = w2.shape[1]
    if (topk_weights.shape != topk_ids.shape or topk_ids.shape[0] != T or two_i % 2 or w13_k != K
            or w2.shape != (E, H, I)):
        raise InvalidInput("tlx.ops.moe shape mismatch: x=%s topk_weights=%s topk_ids=%s w13=%s w2=%s" %
                           tuple(tuple(t.shape) for t in tensors))
    if any(t.dtype != x.dtype for t in (w13, w2)):
        raise InvalidInput("tlx.ops.moe expects x, w13 and w2 to share a dtype")
    if topk_ids.dtype not in (torch.int32, torch.int64) or not topk_weights.dtype.is_floating_point:
        raise InvalidInput("tlx.ops.moe expects integer topk_ids and floating-point topk_weights; got "
                           f"{topk_ids.dtype} and {topk_weights.dtype}")
    topk = topk_ids.shape[1]
    tile = (1 << (topk - 1).bit_length()) * (1 << (H - 1).bit_length()) if topk >= 1 and H >= 1 else 0
    if not 1 <= tile <= _MOE_MAX_FINALIZE_TILE or not 1 <= E <= _MOE_MAX_LOCAL_EXPERTS:
        raise InvalidInput(f"tlx.ops.moe supports next_pow2(topk) * next_pow2(H) <= {_MOE_MAX_FINALIZE_TILE} and "
                           f"1 <= E <= {_MOE_MAX_LOCAL_EXPERTS} local experts; got topk={topk}, H={H}, E={E}")
    if not isinstance(expert_start, int) or expert_start < 0:
        raise InvalidInput(f"tlx.ops.moe expects a non-negative int expert_start; got {expert_start!r}")
    extra = []
    if post_norm_weight is not None:
        if (not isinstance(post_norm_weight, torch.Tensor) or post_norm_weight.shape != (H, )
                or not post_norm_weight.dtype.is_floating_point):
            raise InvalidInput(f"tlx.ops.moe expects a floating-point post_norm_weight of shape ({H},)")
        extra.append(post_norm_weight)
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (T, H) or out.dtype != torch.bfloat16
                or not out.is_contiguous()):
            raise InvalidInput(f"tlx.ops.moe expects a contiguous bf16 out of shape ({T}, {H})")
        if any(torch._C._overlaps(out, t) for t in (*tensors, *extra)):
            raise InvalidInput("tlx.ops.moe out must not alias an input")
        extra.append(out)
    if any(t.device != x.device for t in (*tensors, *extra)):
        raise InvalidInput("tlx.ops.moe expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("moe", space)
    _check_single_config_space("moe", space_name)
    fn, spec = impl_for("moe", device=x.device)
    check_inputs(spec, dtype=x.dtype, K=K, I=I, H=H)
    check_backward(spec, *tensors, *extra)
    _check_enforced("moe", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, topk_weights, topk_ids, w13, w2, expert_start, post_norm_weight, post_norm_eps, post_norm_gain,
                  out)


def moe_nvfp4(*, topk_ids, hidden_states, hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm2_weights,
              gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar, num_experts,
              top_k, intermediate_size, local_expert_offset, local_num_experts, per_token_scale=None, routing_bias=None,
              gemm1_bias=None, gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None, gemm2_bias=None, n_group=None,
              topk_group=None, routed_scaling_factor=None, routing_method_type=0, do_finalize=True, enable_pdl=None,
              activation_type=3, output=None, tune_max_num_tokens=8192, space=None):
    """The routed NVFP4 MoE of FlashInfer's ``trtllm_fp4_block_scale_routed_moe`` (TensorRT-LLM's FP4 block-scale MoE
    with pre-computed routing) for its decode configuration with per-token activation scales: SwiGLU, no biases,
    ``do_finalize=False``. Forward only.

    The keyword arguments have FlashInfer 0.7.4's names, meaning and dtypes, so a FlashInfer call with these options
    can be redirected here unchanged:

    - ``hidden_states`` uint8 ``(T, K/2)``: the caller's NVFP4 activations, two E2M1 codes per byte;
      ``hidden_states_scale`` float8_e4m3fn ``(T, K/16)`` (or flat ``(T * K/16,)``), linear layout;
      ``per_token_scale`` float32 ``(T,)``, each row's dequantization scale (required).
    - ``topk_ids`` int32 ``(T, top_k)`` in FlashInfer's packed format, ``(expert_id << 16) | weight`` with a BF16
      weight in the low 16 bits; ids are global, and slots whose id falls outside ``[local_expert_offset,
      local_expert_offset + local_num_experts)`` belong to other expert-parallel ranks.
    - ``gemm1_weights`` uint8 ``(E, 2 * intermediate_size, K/2)``, ``gemm1_weights_scale`` float8_e4m3fn
      ``(E, 2 * intermediate_size, K/16)``, ``gemm2_weights`` uint8 ``(E, K, intermediate_size/2)``,
      ``gemm2_weights_scale`` float8_e4m3fn ``(E, K, intermediate_size/16)``, with ``E = local_num_experts``, in the
      layout FlashInfer's TensorRT-LLM MoE reads (``[w3, w1]`` rows with gate and up rows interleaved and shuffled in
      32-row blocks, scales 128x4-interleaved), read in place.
    - ``output1_scale_gate_scalar``, ``output1_scale_scalar`` and ``output2_scale_scalar`` float32 ``(E,)``: the
      per-expert scales of the gate and up GEMM outputs and of the down GEMM output.
    - ``num_experts`` (all ranks), ``top_k``, ``intermediate_size``, ``local_expert_offset`` and
      ``local_num_experts`` as in FlashInfer; ``enable_pdl`` (default: on) launches the kernels with programmatic
      dependent launch. ``routing_method_type``, ``n_group``, ``topk_group`` and ``routed_scaling_factor`` select or
      scale a routing step that pre-computed routing skips, and FlashInfer's results do not depend on them with
      ``do_finalize=False``; they are accepted and unused, like ``tune_max_num_tokens`` (there is no autotuning).
      ``routing_method_type=3`` (Llama4), which FlashInfer rejects for ``top_k > 1``, is rejected.

    The intermediate ``bf16(silu(gate) * up)`` is requantized per row as TensorRT-LLM does (row amax / (448 * 6),
    approximate-reciprocal encode scales, no 4over6): FlashInfer's default recipe. The environment variables that
    select another recipe in FlashInfer (``FLASHINFER_NVFP4_4OVER6``, ``FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH`` or
    ``TRTLLM_DISABLE_FP4_QUANT_FAST_MATH`` set to 1) raise ``InvalidInput``. Returns ``[gemm2_out, expert_weights,
    expanded_idx_to_permuted_idx]`` as FlashInfer does with ``do_finalize=False``: BF16 ``(rows, K)`` expert outputs,
    BF16 ``(T, top_k)`` routing weights (the low halves of ``topk_ids``) and int32 ``(T * top_k,)`` row of each
    (token, slot) in ``gemm2_out``, -1 for slots of other ranks. Rows of ``gemm2_out`` that no slot maps to hold
    unspecified values, and the row order is not FlashInfer's: address rows only through
    ``expanded_idx_to_permuted_idx``. The rows a slot maps to are bitwise equal to FlashInfer 0.7.4's.

    Supported: ``1 <= T * top_k <= 2048``, ``K`` and ``intermediate_size`` multiples of 512. Any other option value --
    biases, ``gemm1_alpha`` / ``gemm1_beta`` / ``gemm1_clamp_limit``, ``routing_bias``, an activation other than
    SwiGLU (3), ``do_finalize=True``, ``output``, ``per_token_scale=None``, unpacked ``(ids, weights)`` routing --
    raises ``InvalidInput``. Nothing is read on the host, so the call is graph-capturable. Calls on one device must be
    stream-ordered (as decode steps and CUDA-graph replays are): the kernels claim work from a counter that persists
    per device and that each call's last claim resets. The first call on a device creates and zeroes that counter;
    make it outside CUDA-graph capture (a warm-up call), since a zero-fill captured in a graph runs only when the
    graph is replayed. Under ``torch.compile`` the op runs eagerly (a graph break).
    Only ``space="heuristic"`` is provided.
    """
    import os

    import torch

    name = "tlx.ops.moe_nvfp4"
    if isinstance(topk_ids, (tuple, list)):
        raise InvalidInput(f"{name} takes packed routing only: topk_ids int32 (T, top_k) holding "
                           "(expert_id << 16) | bf16 weight, not an (ids, weights) tuple")
    unsupported = {
        "routing_bias": routing_bias, "gemm1_bias": gemm1_bias, "gemm1_alpha": gemm1_alpha, "gemm1_beta": gemm1_beta,
        "gemm1_clamp_limit": gemm1_clamp_limit, "gemm2_bias": gemm2_bias, "output": output
    }
    for arg, value in unsupported.items():
        if value is not None:
            raise InvalidInput(f"{name} does not support {arg}; pass None")
    if do_finalize is not False:
        raise InvalidInput(f"{name} implements do_finalize=False only (the caller finalizes the expert rows); got "
                           f"{do_finalize!r}")
    if activation_type != 3:
        raise InvalidInput(f"{name} implements SwiGLU (activation_type=3) only; got {activation_type!r}")
    if routing_method_type not in (0, 1, 2, 4, 5, 6, 7, 8, 9):
        raise InvalidInput(f"{name} expects a routing_method_type that pre-computed routing ignores (0-9 but 3); got "
                           f"{routing_method_type!r}")
    if per_token_scale is None:
        raise InvalidInput(f"{name} implements per-token activation scales only; pass per_token_scale")
    for env in ("FLASHINFER_NVFP4_4OVER6", "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
                "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH"):
        if os.environ.get(env) == "1":
            raise InvalidInput(f"{name} implements FlashInfer's default NVFP4 requantization (fast math, no 4over6); "
                               f"{env}=1 selects another one")
    if enable_pdl is not None and not isinstance(enable_pdl, bool):
        raise InvalidInput(f"{name} expects enable_pdl None or a bool; got {enable_pdl!r}")
    tensors = (topk_ids, hidden_states, hidden_states_scale, per_token_scale, gemm1_weights, gemm1_weights_scale,
               gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
               output2_scale_scalar)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise InvalidInput(f"{name} expects tensor inputs")
    for arg, value in (("num_experts", num_experts), ("top_k", top_k), ("intermediate_size", intermediate_size),
                       ("local_expert_offset", local_expert_offset), ("local_num_experts", local_num_experts)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidInput(f"{name} expects an int {arg}; got {value!r}")
    if hidden_states.ndim != 2 or topk_ids.ndim != 2 or gemm1_weights.ndim != 3 or gemm2_weights.ndim != 3:
        raise InvalidInput(f"{name} expects hidden_states (T, K/2), topk_ids (T, top_k) and 3D expert weights; got "
                           f"{[tuple(t.shape) for t in (hidden_states, topk_ids, gemm1_weights, gemm2_weights)]}")
    T, K = hidden_states.shape[0], hidden_states.shape[1] * 2
    E, I = local_num_experts, intermediate_size
    if hidden_states_scale.ndim == 1 and hidden_states_scale.numel() == T * (K // 16):
        hidden_states_scale = hidden_states_scale.view(T, K // 16)
    shapes = ((topk_ids, (T, top_k)), (hidden_states_scale, (T, K // 16)), (per_token_scale, (T, )),
              (gemm1_weights, (E, 2 * I, K // 2)), (gemm1_weights_scale, (E, 2 * I, K // 16)),
              (gemm2_weights, (E, K, I // 2)), (gemm2_weights_scale, (E, K, I // 16)), (output1_scale_scalar, (E, )),
              (output1_scale_gate_scalar, (E, )), (output2_scale_scalar, (E, )))
    if E < 1 or top_k < 1 or K % 32 or I % 32 or any(t.shape != shape for t, shape in shapes):
        raise InvalidInput(f"{name} shape mismatch (expected, got): " +
                           str([(shape, tuple(t.shape)) for t, shape in shapes if t.shape != shape]))
    if not 0 <= local_expert_offset <= num_experts - E or num_experts > 1 << 15:
        raise InvalidInput(f"{name} expects 0 <= local_expert_offset <= num_experts - local_num_experts and "
                           f"num_experts <= 32768 (16-bit packed ids); got {local_expert_offset}, {num_experts}")
    dtypes = ((topk_ids, torch.int32), (hidden_states, torch.uint8), (hidden_states_scale, torch.float8_e4m3fn),
              (per_token_scale, torch.float32), (gemm1_weights, torch.uint8),
              (gemm1_weights_scale, torch.float8_e4m3fn), (gemm2_weights, torch.uint8),
              (gemm2_weights_scale, torch.float8_e4m3fn), (output1_scale_scalar, torch.float32),
              (output1_scale_gate_scalar, torch.float32), (output2_scale_scalar, torch.float32))
    if any(t.dtype != dtype for t, dtype in dtypes):
        raise InvalidInput(f"{name} dtype mismatch (expected, got): " +
                           str([(dtype, t.dtype) for t, dtype in dtypes if t.dtype != dtype]))
    if not all(t.is_contiguous() for t in tensors[:8]):
        raise InvalidInput(f"{name} expects contiguous activations, routing, weights and scales")
    if any(t.device != hidden_states.device for t in tensors):
        raise InvalidInput(f"{name} expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("moe_nvfp4", space)
    _check_single_config_space("moe_nvfp4", space_name)
    fn, spec = impl_for("moe_nvfp4", device=hidden_states.device)
    check_inputs(spec, dtype=hidden_states.dtype, slots=T * top_k, K=K, I=I)
    check_backward(spec, *tensors, output)
    _check_enforced("moe_nvfp4", spec, invariance)
    with torch.cuda.device(hidden_states.device):
        return list(
            fn(hidden_states, hidden_states_scale, per_token_scale, topk_ids, gemm1_weights, gemm1_weights_scale,
               gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar,
               output2_scale_scalar, local_expert_offset=local_expert_offset, num_experts=num_experts,
               enable_pdl=True if enable_pdl is None else enable_pdl))


_MOE_ROUTING_MAX_EXPERTS = 1024
_MOE_ROUTING_MAX_TOPK = 32


def moe_routing(router_logits, correction_bias, topk=8, *, router_multiplier=1.0, route_scale=1.0, eps=0.0,
                num_valid_tokens=None, out=None, space=None):
    """Sigmoid top-k MoE routing with a selection-only correction bias. Forward only, fp32.

    Per token ``t``, with ``s = sigmoid(router_logits[t] * router_multiplier)``: picks the ``topk`` experts with the
    largest ``s + correction_bias`` (equal values pick the lower expert id), in that order, and weights expert ``k``
    by ``s[id_k] * (route_scale / (s[id_0] + s[id_1] + ... + s[id_{topk-1}] + eps))``, summed left to right. The
    bias steers selection only; the weights use the unbiased scores. NaN scores are never picked: a token with fewer
    than ``topk`` non-NaN experts gets id ``-1`` and weight ``0`` in its remaining slots, and its weights are
    normalized over the experts it got.

    Shapes: ``router_logits (T, E)`` fp32, ``correction_bias (E,)``; returns or fills
    ``out = (topk_weights, topk_ids)``, fp32 and int32 ``(T, topk)`` with unit column stride and a row stride of at
    least ``topk``. ``E <= 1024``, ``1 <= topk <= min(E, 32)``. The ids are global expert ids, as ``tlx.ops.moe`` takes
    them. ``num_valid_tokens`` is an optional one-element int32/int64 device tensor holding the real token count: rows
    at or past it get id ``-1`` and weight ``0``, which ``tlx.ops.moe`` treats as routed to no local expert. Nothing is
    read on the host, so the call is graph-capturable. Batch invariant: the launch layout depends on ``T``, but every
    layout gives the same bits.
    Only ``space="heuristic"`` is provided.
    """
    import torch

    if not isinstance(router_logits, torch.Tensor) or not isinstance(correction_bias, torch.Tensor):
        raise InvalidInput("tlx.ops.moe_routing expects tensor router_logits and correction_bias")
    if router_logits.ndim != 2 or correction_bias.shape != router_logits.shape[1:]:
        raise InvalidInput("tlx.ops.moe_routing expects router_logits (T, E) and correction_bias (E,); got "
                           f"{tuple(router_logits.shape)} and {tuple(correction_bias.shape)}")
    T, E = router_logits.shape
    if not correction_bias.dtype.is_floating_point:
        raise InvalidInput(f"tlx.ops.moe_routing expects a floating-point correction_bias; got {correction_bias.dtype}")
    if not 1 <= E <= _MOE_ROUTING_MAX_EXPERTS:
        raise InvalidInput(f"tlx.ops.moe_routing supports 1 <= E <= {_MOE_ROUTING_MAX_EXPERTS}; got E={E}")
    if not isinstance(topk, int) or isinstance(topk, bool) or not 1 <= topk <= min(E, _MOE_ROUTING_MAX_TOPK):
        raise InvalidInput(f"tlx.ops.moe_routing supports 1 <= topk <= min(E, {_MOE_ROUTING_MAX_TOPK}); got "
                           f"topk={topk!r}, E={E}")
    scalars = dict(router_multiplier=router_multiplier, route_scale=route_scale, eps=eps)
    for name, value in scalars.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidInput(f"tlx.ops.moe_routing expects a Python number for {name}; got {value!r}")
    tensors = [router_logits, correction_bias]
    if num_valid_tokens is not None:
        if (not isinstance(num_valid_tokens, torch.Tensor) or num_valid_tokens.numel() != 1
                or num_valid_tokens.dtype not in (torch.int32, torch.int64)):
            raise InvalidInput("tlx.ops.moe_routing expects num_valid_tokens as a one-element int32/int64 tensor")
        tensors.append(num_valid_tokens)
    if out is not None:
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise InvalidInput("tlx.ops.moe_routing expects out=(topk_weights, topk_ids)")
        weights, ids = out
        for t, dtype in ((weights, torch.float32), (ids, torch.int32)):
            if (not isinstance(t, torch.Tensor) or t.shape != (T, topk) or t.dtype != dtype
                    or (topk > 1 and t.stride(1) != 1) or (T > 1 and t.stride(0) < topk)):
                raise InvalidInput(f"tlx.ops.moe_routing expects out as fp32 and int32 ({T}, {topk}) tensors with "
                                   "unit column stride and rows that do not overlap")
        if any(torch._C._overlaps(o, t) for o in out for t in tensors) or torch._C._overlaps(weights, ids):
            raise InvalidInput("tlx.ops.moe_routing out must not alias an input or each other")
        tensors.extend(out)
    if any(t.device != router_logits.device for t in tensors):
        raise InvalidInput("tlx.ops.moe_routing expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("moe_routing", space)
    _check_single_config_space("moe_routing", space_name)
    fn, spec = impl_for("moe_routing", device=router_logits.device)
    check_inputs(spec, dtype=router_logits.dtype, E=E, topk=topk)
    check_backward(spec, router_logits, correction_bias, *(out or ()))
    _check_enforced("moe_routing", spec, invariance)
    with torch.cuda.device(router_logits.device):
        return fn(router_logits, correction_bias, topk, router_multiplier, route_scale, eps, num_valid_tokens, out)


_MOE_FINALIZE_MAX_H = 8192
_MOE_FINALIZE_MAX_TOPK = 16


def moe_finalize(expert_out, topk_weights, *, row_index=None, topk_ids=None, expert_mask=None, norm_weight=None,
                 input_scale=True, eps=1e-6, gain_center=0.0, out=None, space=None):
    """Combine routed expert outputs per token: RMSNorm each slot's expert row, scale it by its routing weight, sum
    over the top-k slots. BF16. Differentiable in ``expert_out``, ``topk_weights`` and ``norm_weight``.

    Layouts, with ``topk_weights`` fp32 ``(T, K)``:

    - ``row_index`` given: ``expert_out`` is ``(R, H)``, the expert outputs in any row order (for example grouped by
      expert, as an expert GEMM writes them), and ``row_index`` int32/int64 ``(T, K)`` holds the row of each slot. A
      slot whose row is outside ``[0, R)``, for example -1 for an expert on another rank, has no row.
    - otherwise ``expert_out`` is ``(T, K, H)``. With ``topk_ids`` int32/int64 ``(T, K)`` and ``expert_mask``
      bool/int32 ``(E,)``, a slot contributes only when ``0 <= topk_ids[t, k] < E`` and its mask entry is nonzero;
      without them every slot does.

    A slot that does not contribute is not read. For a contributing slot with row ``x`` (upcast), weight
    ``w = bf16(norm_weight + gain_center)`` (``norm_weight`` BF16 or FP32 ``(H,)``; ``w = 1`` without one) and
    ``s = topk_weights[t, k]``, in FP32:
    ``n = bf16(x * w)`` and ``y = bf16(n * rsqrt(mean(n * n) + eps))`` with ``input_scale``, else
    ``y = bf16(x * rsqrt(mean(x * x) + eps) * w)``; then ``out[t] = bf16(sum_k bf16(y * s))``, summed in slot order.
    A token without contributing slots gets zeros. Returns ``out`` (BF16 ``(T, H)``), filling it when passed.
    ``H`` is at most 8192 and ``K`` at most 16. Batch invariant. Only ``space="heuristic"`` is provided.

    The backward recomputes the norm. The gradient of ``expert_out`` has its shape and is zero for rows that no
    contributing slot names; with ``row_index`` each row must be named by at most one slot, which the backward
    checks on the device (a row named twice fails a device-side assertion). The gradient of ``topk_weights`` is
    ``sum(g * y)`` per slot (zero for slots that do not contribute) and that of ``norm_weight`` is accumulated in
    FP32 and returned in its dtype; ``gain_center`` passes it through unchanged. ``g * s`` and the
    gradient of the norm input are rounded to BF16, as in the eager chain.

    ``gain_center`` folds the offset of a norm whose weight is stored centered at zero (for example a learnable
    input scale applied as ``weight + 1``) into the kernel. It needs ``norm_weight``; the default 0 leaves a BF16
    weight unchanged.
    ``out`` is forward only: it cannot be combined with inputs that require grad.
    """
    import torch

    name = "tlx.ops.moe_finalize"
    if not isinstance(expert_out, torch.Tensor) or not isinstance(topk_weights, torch.Tensor):
        raise InvalidInput(f"{name} expects tensor expert_out and topk_weights")
    if (topk_weights.ndim != 2 or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous()):
        raise InvalidInput(f"{name} expects contiguous fp32 topk_weights (T, K); got {tuple(topk_weights.shape)} "
                           f"{topk_weights.dtype}")
    T, K = topk_weights.shape
    if row_index is not None and (topk_ids is not None or expert_mask is not None):
        raise InvalidInput(f"{name} takes row_index or topk_ids/expert_mask, not both")
    if (topk_ids is None) != (expert_mask is None):
        raise InvalidInput(f"{name} expects topk_ids and expert_mask together")
    want_dims = 2 if row_index is not None else 3
    if (expert_out.ndim != want_dims or expert_out.dtype != torch.bfloat16 or not expert_out.is_contiguous()
            or (want_dims == 3 and tuple(expert_out.shape[:2]) != (T, K))):
        layout = "(R, H) with row_index" if want_dims == 2 else f"({T}, {K}, H)"
        raise InvalidInput(f"{name} expects a contiguous BF16 expert_out of shape {layout}; got "
                           f"{tuple(expert_out.shape)} {expert_out.dtype}")
    H = expert_out.shape[-1]
    if not 1 <= H <= _MOE_FINALIZE_MAX_H or not 1 <= K <= _MOE_FINALIZE_MAX_TOPK:
        raise InvalidInput(f"{name} supports 1 <= H <= {_MOE_FINALIZE_MAX_H} and 1 <= K <= "
                           f"{_MOE_FINALIZE_MAX_TOPK}; got H={H}, K={K}")
    for arg, t in (("row_index", row_index), ("topk_ids", topk_ids)):
        if t is not None and (not isinstance(t, torch.Tensor) or t.shape != (T, K)
                              or t.dtype not in (torch.int32, torch.int64) or not t.is_contiguous()):
            raise InvalidInput(f"{name} expects a contiguous int32/int64 {arg} of shape ({T}, {K})")
    if expert_mask is not None and (not isinstance(expert_mask, torch.Tensor) or expert_mask.ndim != 1
                                    or expert_mask.numel() == 0 or expert_mask.dtype not in (torch.bool, torch.int32)
                                    or not expert_mask.is_contiguous()):
        raise InvalidInput(f"{name} expects a contiguous non-empty bool/int32 expert_mask (E,)")
    if norm_weight is not None and (not isinstance(norm_weight, torch.Tensor) or norm_weight.shape != (H, )
                                    or norm_weight.dtype not in (torch.bfloat16, torch.float32)
                                    or not norm_weight.is_contiguous()):
        raise InvalidInput(f"{name} expects a contiguous BF16 or FP32 norm_weight of shape ({H},)")
    if (isinstance(gain_center, bool) or not isinstance(gain_center, (int, float)) or not math.isfinite(gain_center)):
        raise InvalidInput(f"{name} expects a finite Python number gain_center; got {gain_center!r}")
    if gain_center != 0 and norm_weight is None:
        raise InvalidInput(f"{name} applies gain_center to norm_weight; pass norm_weight with gain_center")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0 <= eps < float("inf"):
        raise InvalidInput(f"{name} expects a finite non-negative Python number eps; got {eps!r}")
    tensors = [t for t in (expert_out, topk_weights, row_index, topk_ids, expert_mask, norm_weight) if t is not None]
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (T, H) or out.dtype != torch.bfloat16
                or not out.is_contiguous()):
            raise InvalidInput(f"{name} expects a contiguous BF16 out of shape ({T}, {H})")
        if any(torch._C._overlaps(out, t) for t in tensors):
            raise InvalidInput(f"{name} out must not alias an input")
        tensors.append(out)
    if any(t.device != expert_out.device for t in tensors):
        raise InvalidInput(f"{name} expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("moe_finalize", space)
    _check_single_config_space("moe_finalize", space_name)
    fn, spec = impl_for("moe_finalize", device=expert_out.device)
    check_inputs(spec, dtype=expert_out.dtype, H=H, K=K)
    check_backward(spec, *tensors)
    if out is not None and torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise UnsupportedBackward(f"{name} fills out only without autograd; pass out=None to differentiate")
    _check_enforced("moe_finalize", spec, invariance)
    with torch.cuda.device(expert_out.device):
        return fn(expert_out, topk_weights, row_index, topk_ids, expert_mask, norm_weight, bool(input_scale), eps,
                  float(gain_center), out)


def _check_boundary_inputs(op, stream, branch, post_weight, pre_weight, alpha, beta, out, new_stream, router_out=None,
                           computes_branch=False):
    """Validate a residual-stream boundary call; returns its tensors (inputs, then given outputs) and ``H``. With
    ``computes_branch`` the op computes the branch and ``branch`` is None."""
    import torch

    if not isinstance(stream, torch.Tensor) or not isinstance(branch,
                                                              (type(None) if computes_branch else torch.Tensor)):
        raise InvalidInput(f"tlx.ops.{op} expects tensor stream and branch")
    if computes_branch:
        if stream.ndim != 2 or stream.dtype != torch.float32 or not stream.is_contiguous():
            raise InvalidInput(f"tlx.ops.{op} expects a contiguous FP32 stream (T, H); got {tuple(stream.shape)} "
                               f"{stream.dtype}")
    elif (stream.ndim != 2 or stream.shape != branch.shape or stream.dtype != torch.float32
          or branch.dtype != torch.bfloat16 or not stream.is_contiguous() or not branch.is_contiguous()):
        raise InvalidInput(f"tlx.ops.{op} expects contiguous FP32 stream and BF16 branch of one "
                           f"(T, H) shape; got {tuple(stream.shape)} {stream.dtype} and {tuple(branch.shape)} "
                           f"{branch.dtype}")
    T, H = stream.shape
    for name, w in (("post_weight", post_weight), ("pre_weight", pre_weight)):
        if w is not None and (not isinstance(w, torch.Tensor) or w.shape != (H, ) or w.dtype != torch.bfloat16
                              or not w.is_contiguous()):
            raise InvalidInput(f"tlx.ops.{op} expects a contiguous BF16 {name} of shape ({H},)")
    if (alpha is None) != (beta is None):
        raise InvalidInput(f"tlx.ops.{op} expects alpha and beta together")
    if alpha is not None and any(not isinstance(g, torch.Tensor) or g.shape not in (
        (H, ), (1, )) or g.dtype != torch.float32 or not g.is_contiguous() or g.shape != alpha.shape
                                 for g in (alpha, beta)):
        raise InvalidInput(f"tlx.ops.{op} expects contiguous FP32 alpha and beta of shape ({H},) "
                           "or (1,)")
    inputs = tuple(t for t in (stream, branch, post_weight, pre_weight, alpha, beta) if t is not None)
    outputs = []
    for name, buf, dtype in (("out", out, torch.bfloat16), ("new_stream", new_stream, torch.float32),
                             ("router_out", router_out, torch.float32)):
        if buf is None:
            continue
        if not isinstance(buf, torch.Tensor) or buf.shape != (T, H) or buf.dtype != dtype or not buf.is_contiguous():
            raise InvalidInput(f"tlx.ops.{op} expects a contiguous {dtype} {name} of shape "
                               f"({T}, {H})")
        if any(torch._C._overlaps(buf, t) for t in (*inputs, *outputs)):
            raise InvalidInput(f"tlx.ops.{op} {name} must not alias an input or output")
        outputs.append(buf)
    if any(t.device != stream.device for t in (*inputs, *outputs)):
        raise InvalidInput(f"tlx.ops.{op} expects all tensors on one device")

    return (*inputs, *outputs), H


def norm_residual_norm(stream, branch, *, post_weight=None, post_norm_input_scale=False, pre_weight=None, alpha=None,
                       beta=None, post_eps=1e-6, pre_eps=1e-6, pre_norm_bf16=False, out=None, new_stream=None,
                       router_out=None, space=None):
    """One residual-stream boundary: RMSNorm the branch, add it to the stream, RMSNorm the new stream. Forward only.

    With ``p = branch`` (BF16, upcast) and ``w_post = post_weight``:
    ``y = bf16(rmsnorm(p) * w_post)``, or with ``post_norm_input_scale`` ``y = bf16(rmsnorm(bf16(p * w_post)))``;
    ``new_stream = alpha * stream + beta * y`` (``stream + y`` without a gate), in FP32;
    ``out = bf16(rmsnorm(q) * pre_weight)`` with ``q = new_stream``, or ``bf16(new_stream)`` with ``pre_norm_bf16``.
    Each RMSNorm is ``x * rsqrt(mean(x * x) + eps)`` in FP32; a missing weight is the identity.

    Shapes: ``stream`` FP32 and ``branch`` BF16 ``(T, H)``, contiguous; ``post_weight``/``pre_weight`` BF16 ``(H,)``;
    ``alpha``/``beta`` FP32 ``(H,)`` or ``(1,)``, both or neither. Returns ``(out, new_stream)``, BF16 and FP32
    ``(T, H)``, filling the given buffers when passed. ``H`` must be 4096, 8192 or 16384.
    ``router_out``, an FP32 ``(T, H)`` buffer, is filled with ``rmsnorm(q) * pre_weight`` in FP32 before its rounding
    to BF16 (``out == router_out.to(bfloat16)``), for example as the input of an FP32 MoE router; sm100 only
    (``UnsupportedOp`` elsewhere). The return value is ``(out, new_stream)`` either way.
    Only ``space="heuristic"`` is provided.
    """
    import torch

    tensors, H = _check_boundary_inputs("norm_residual_norm", stream, branch, post_weight, pre_weight, alpha, beta, out,
                                        new_stream, router_out)
    space_name, invariance = _normalize_space_arg("norm_residual_norm", space)
    _check_single_config_space("norm_residual_norm", space_name)
    fn, spec = impl_for("norm_residual_norm", device=branch.device)
    check_inputs(spec, dtype=branch.dtype, H=H)
    check_backward(spec, *tensors)
    _check_enforced("norm_residual_norm", spec, invariance)
    extra = {}
    if router_out is not None:
        if not spec.supports_router_out:
            raise UnsupportedOp(f"tlx.ops.norm_residual_norm does not support router_out on {spec.arch}")
        extra = dict(router_out=router_out)
    with torch.cuda.device(branch.device):
        return fn(stream, branch, post_weight, bool(post_norm_input_scale), pre_weight, alpha, beta, post_eps, pre_eps,
                  bool(pre_norm_bf16), out, new_stream, **extra)


def all_reduce_workspace(max_numel, *, group=None, gather_bytes=0, scratch=True):
    """Peer-mapped buffers for the collectives of ``tlx.ops`` (``all_reduce``, ``all_reduce_norm_residual_norm``,
    ``all_gather``, ``all_to_all``, ``reduce_scatter``, ``moe_finalize_sharded``, ``moe_mxfp4_mids_all_gather``) on
    the current device.

    Collective over ``group`` (default: the world group of an initialized ``torch.distributed`` with one GPU per
    rank on one node). ``workspace.input(*shape)`` returns a view of the symmetric BF16 input buffer, which holds
    ``max_numel`` elements; write the local partial into it and pass that view to the op. ``all_gather`` and
    ``all_to_all`` move bytes and take any dtype: ``workspace.input(*shape, dtype=...)`` views the same
    ``2 * max_numel`` bytes. Calls on one workspace
    must not overlap: issue them from one stream or order the streams, and give each concurrent stream its own
    workspace. A failure during setup raises on every rank.
    Set ``scratch=False`` on all ranks to omit the input-sized scratch buffer if no call needs two-shot all-reduce.
    ``gather_bytes`` bounds the bytes one rank contributes to a ``moe_mxfp4_mids_all_gather`` call (the default 0
    leaves that op unavailable); the workspace holds ``2 * world * gather_bytes`` bytes of uncached receive buffer.
    ``workspace.err`` (int32) is set on every rank when a bounded wait of ``moe_finalize_sharded`` or
    ``moe_mxfp4_mids_all_gather`` gives up; after that, ``workspace.reset()`` (collective) must run before the next
    call of those ops.
    ``workspace.close()``, called on every rank of the group, releases the peer mappings; later calls raise.
    """
    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    fn, spec = impl_for("all_reduce_workspace", device=device)
    with torch.cuda.device(device):
        return fn(int(max_numel), group, int(gather_bytes), scratch=scratch)


def _check_all_reduce_input(op, x, workspace):
    import torch

    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise InvalidInput(f"tlx.ops.{op} expects a contiguous BF16 tensor")
    if getattr(workspace, "closed", False):
        raise InvalidInput(f"tlx.ops.{op} got a closed workspace")
    if not hasattr(workspace, "holds") or not workspace.holds(x):
        raise InvalidInput(f"tlx.ops.{op} expects the input to be workspace.input(...) of its workspace")


def all_reduce(x, workspace, *, out=None, space=None):
    """Sum of ``x`` over the ranks of ``workspace``'s group, returned on every rank. Forward only.

    ``x`` is BF16 and must be ``workspace.input(*x.shape)``. Each element is the FP32 sum of the ranks' values in rank
    order, rounded to BF16, so every rank gets the same bits for every token count. Returns ``out`` (BF16, the
    shape of ``x``), filling it when passed. Only ``space="heuristic"`` is provided.
    """
    import torch

    _check_all_reduce_input("all_reduce", x, workspace)
    if out is not None and (not isinstance(out, torch.Tensor) or out.shape != x.shape or out.dtype != x.dtype
                            or not out.is_contiguous() or out.device != x.device or out.data_ptr() % 16
                            or torch._C._overlaps(out, x)):
        raise InvalidInput(f"tlx.ops.all_reduce expects a contiguous, 16-byte aligned BF16 out of shape "
                           f"{tuple(x.shape)} that does not alias the input")
    space_name, invariance = _normalize_space_arg("all_reduce", space)
    _check_single_config_space("all_reduce", space_name)
    fn, spec = impl_for("all_reduce", device=x.device)
    check_inputs(spec, dtype=x.dtype, world=workspace.world)
    check_backward(spec, x, out)
    _check_enforced("all_reduce", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, workspace, out)


def _check_symmetric_input(op, x, workspace, strided_blocks=False):
    """``x`` lies in ``workspace``'s symmetric input at a 16-byte aligned offset; contiguous, or with
    ``strided_blocks`` contiguous dim-0 blocks any 16-byte multiple apart."""
    import torch

    if not isinstance(x, torch.Tensor) or x.dim() < 1 or x.numel() == 0:
        raise InvalidInput(f"tlx.ops.{op} expects a non-empty tensor of at least one dimension")
    if getattr(workspace, "closed", False):
        raise InvalidInput(f"tlx.ops.{op} got a closed workspace")
    offset = workspace.offset(x) if hasattr(workspace, "offset") else None
    if offset is None or offset % 16:
        raise InvalidInput(f"tlx.ops.{op} expects the input in its workspace's symmetric input (workspace.input(...) "
                           f"or a view of it) at a 16-byte aligned offset")
    if strided_blocks:
        stride_bytes = x.stride(0) * x.element_size()
        ok = x[0].is_contiguous() and stride_bytes % 16 == 0 and stride_bytes >= x[0].numel() * x.element_size()
    else:
        ok = x.is_contiguous()
    if not ok:
        layout = "contiguous dim-0 blocks that are 16-byte multiples apart" if strided_blocks else "a contiguous input"
        raise InvalidInput(f"tlx.ops.{op} expects {layout}")


def _check_collective_out(op, out, shape, x, block_bytes, strided_blocks=False):
    """``out`` of ``shape`` and ``x``'s dtype and device, 16-byte aligned, not aliasing ``x``. With ``strided_blocks``
    each dim-0 block must be contiguous and the blocks may sit at any 16-byte multiple apart without overlapping."""
    import torch

    if out is None:
        return
    ok = (isinstance(out, torch.Tensor) and tuple(out.shape) == tuple(shape) and out.dtype == x.dtype
          and out.device == x.device and out.data_ptr() % 16 == 0 and not torch._C._overlaps(out, x))
    if ok and strided_blocks:
        ok = (out[0].is_contiguous() and out.stride(0) * out.element_size() % 16 == 0
              and out.stride(0) * out.element_size() >= block_bytes)
    elif ok:
        ok = out.is_contiguous()
    if not ok:
        layout = "dim-0 blocks that are contiguous and 16-byte multiples apart" if strided_blocks else "contiguous"
        raise InvalidInput(f"tlx.ops.{op} expects a 16-byte aligned out of shape {tuple(shape)} and dtype {x.dtype}, "
                           f"{layout}, that does not alias the input")


def all_gather(x, workspace, *, out=None, space=None):
    """Concatenation along dim 0 of every rank's ``x``, in rank order, returned on every rank. Forward only.

    ``x`` is contiguous and lies in ``workspace``'s symmetric input (``workspace.input(*shape, dtype=...)`` or a view of
    it) at a 16-byte aligned offset, the same view on every rank; any dtype, as long as ``x`` is a whole number of
    16-byte slices. The data is copied bit for bit, so the result is deterministic and the same on every rank.
    Pulled reads are link-bound from about 8 MB per rank.
    Returns ``out`` (shape ``(world * x.shape[0], *x.shape[1:])``, contiguous, 16-byte aligned), filling it when
    passed. Only ``space="heuristic"`` is provided.
    """
    import torch

    _check_symmetric_input("all_gather", x, workspace)
    if x.numel() * x.element_size() % 16:
        raise InvalidInput("tlx.ops.all_gather expects a whole number of 16-byte slices per rank")
    _check_collective_out("all_gather", out, (workspace.world * x.shape[0], *x.shape[1:]), x, 0)
    space_name, invariance = _normalize_space_arg("all_gather", space)
    _check_single_config_space("all_gather", space_name)
    fn, spec = impl_for("all_gather", device=x.device)
    check_inputs(spec, dtype=x.dtype, world=workspace.world)
    check_backward(spec, x, out)
    _check_enforced("all_gather", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, workspace, out)


def all_to_all(x, workspace, *, out=None, space=None):
    """Equal-split all-to-all: ``out[p]`` on rank ``r`` is ``x[r]`` of rank ``p``. Forward only.

    ``x`` has ``world`` blocks along dim 0 and lies in ``workspace``'s symmetric input (``workspace.input(...)`` or a
    view of it) at a 16-byte aligned offset, the same view on every rank; any dtype, as long as a block is a whole
    number of 16-byte slices. ``out`` has ``x``'s shape. Each block of ``x`` and of ``out`` must be contiguous, but the
    blocks may be any 16-byte multiple apart, so a caller can send a row range of a larger symmetric tensor and
    receive into a row range of another (``recv[:, lo:hi]``). The data is copied bit for bit, so the result is
    deterministic. Returns ``out``, filling it when passed. Only ``space="heuristic"`` is provided.
    """
    import torch

    _check_symmetric_input("all_to_all", x, workspace, strided_blocks=True)
    if x.shape[0] != workspace.world:
        raise InvalidInput(f"tlx.ops.all_to_all expects {workspace.world} blocks along dim 0, got {x.shape[0]}")
    block_bytes = x[0].numel() * x.element_size()
    if block_bytes % 16:
        raise InvalidInput("tlx.ops.all_to_all expects blocks of a whole number of 16-byte slices")
    _check_collective_out("all_to_all", out, x.shape, x, block_bytes, strided_blocks=True)
    space_name, invariance = _normalize_space_arg("all_to_all", space)
    _check_single_config_space("all_to_all", space_name)
    fn, spec = impl_for("all_to_all", device=x.device)
    check_inputs(spec, dtype=x.dtype, world=workspace.world)
    check_backward(spec, x, out)
    _check_enforced("all_to_all", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, workspace, out)


def reduce_scatter(x, workspace, *, out=None, space=None):
    """Sum of ``x`` over the ranks, scattered along dim 0: rank ``r`` gets rows ``[r * m, (r + 1) * m)`` of the sum,
    ``m = x.shape[0] // world``. Forward only.

    ``x`` is contiguous BF16 and lies in ``workspace``'s symmetric input (``workspace.input(*shape)`` or a view of it)
    at a 16-byte aligned offset, the same view on every rank; dim 0 is a multiple of ``world`` and a partition is a
    whole number of 16-byte slices. Each element is ``all_reduce``'s FP32 sum of the ranks' values, rounded to BF16:
    bitwise equal to the matching rows of ``all_reduce`` of the same inputs and the same on every rank, for every
    token count. Returns ``out``
    (BF16, shape ``(m, *x.shape[1:])``, contiguous, 16-byte aligned), filling it when passed. Only
    ``space="heuristic"`` is provided.
    """
    import torch

    if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
        raise InvalidInput("tlx.ops.reduce_scatter expects a contiguous BF16 tensor")
    _check_symmetric_input("reduce_scatter", x, workspace)
    W = workspace.world
    if x.dim() < 1 or x.shape[0] % W or (x.numel() // W) % 8:
        raise InvalidInput(f"tlx.ops.reduce_scatter expects dim 0 a multiple of {W} and partitions of a whole number "
                           f"of 16-byte slices")
    _check_collective_out("reduce_scatter", out, (x.shape[0] // W, *x.shape[1:]), x, 0)
    space_name, invariance = _normalize_space_arg("reduce_scatter", space)
    _check_single_config_space("reduce_scatter", space_name)
    fn, spec = impl_for("reduce_scatter", device=x.device)
    check_inputs(spec, dtype=x.dtype, world=W)
    check_backward(spec, x, out)
    _check_enforced("reduce_scatter", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, workspace, out)


def all_reduce_norm_residual_norm(stream, branch, workspace, *, post_weight=None, post_norm_input_scale=False,
                                  pre_weight=None, alpha=None, beta=None, post_eps=1e-6, pre_eps=1e-6,
                                  pre_norm_bf16=False, out=None, new_stream=None, space=None):
    """``norm_residual_norm`` of ``stream`` and ``all_reduce(branch)``. Forward only.

    ``branch`` is this rank's BF16 partial and must be ``workspace.input(T, H)``; the other arguments and the
    returns are those of ``norm_residual_norm``. The result is bitwise equal to ``all_reduce`` followed by
    ``norm_residual_norm``, on every rank. Decode-sized calls run as one kernel. Only
    ``space="heuristic"`` is provided.
    """
    import torch

    _check_all_reduce_input("all_reduce_norm_residual_norm", branch, workspace)
    tensors, H = _check_boundary_inputs("all_reduce_norm_residual_norm", stream, branch, post_weight, pre_weight, alpha,
                                        beta, out, new_stream)
    space_name, invariance = _normalize_space_arg("all_reduce_norm_residual_norm", space)
    _check_single_config_space("all_reduce_norm_residual_norm", space_name)
    fn, spec = impl_for("all_reduce_norm_residual_norm", device=branch.device)
    check_inputs(spec, dtype=branch.dtype, H=H, world=workspace.world)
    check_backward(spec, *tensors)
    _check_enforced("all_reduce_norm_residual_norm", spec, invariance)
    with torch.cuda.device(branch.device):
        return fn(stream, branch, workspace, post_weight, bool(post_norm_input_scale), pre_weight, alpha, beta,
                  post_eps, pre_eps, bool(pre_norm_bf16), out, new_stream)


def moe_finalize_sharded(slots, topk_weights, workspace, *, norm_weight=None, eps=1e-6, gain_center=0.0,
                         accumulate="bf16", out=None, timeout_s=30.0, trap=True, space=None):
    """MoE finalize of slot rows whose columns are sharded over the ranks of ``workspace``'s group. Forward only.

    With tensor-parallel experts each rank computes its ``C = H / W`` output columns of every routed slot. ``slots``
    (BF16 ``(T * K, C)``, row ``t * K + k`` for slot ``k`` of token ``t``) holds columns ``[rank * C, (rank + 1) * C)``
    of each slot row, and ``topk_weights`` is fp32 ``(T, K)``. The op returns this rank's ``C`` columns of
    ``moe_finalize`` (``input_scale=True``) of the full slot rows, with every slot contributing: for ``x`` a slot row,
    ``w = bf16(norm_weight + gain_center)`` (BF16 or FP32 ``(H,)``, the whole weight; ``w = 1`` without one),
    ``n = bf16(x * w)``, ``y = bf16(n * rsqrt(sum(n * n) / H + eps))`` and ``out[t] = bf16(sum_k bf16(y * s))`` in slot
    order. With ``accumulate="fp32"`` the weighted sum stays in FP32 and is rounded once,
    ``out[t] = bf16(sum_k n * (rsqrt(sum(n * n) / H + eps) * s))`` in slot order, one fused multiply-add per slot
    (the contract of SGLang's HIP TP-expert finalize). Only the per-slot sums of squares cross the links: each rank
    sums its columns in FP32, and the ``W`` partials are added in FP32. ``T`` is at most 64, ``K`` at most 16, the
    group 2, 4 or 8 GPUs, and ``C`` a power of two from 64 to 4096. Every rank must make the same sequence of calls.
    The wait for the other ranks' partials gives up after ``timeout_s`` seconds (None: after 2^22 polls), sets
    ``workspace.err`` on every rank and, with ``trap`` (the default), traps, so a stalled rank aborts the processes
    instead of the call returning rows built from stale words. The timeout counts from the wait's 64th poll, so ranks
    whose calls start more than ``timeout_s`` apart (a host stall on one rank) also give up, and with ``trap`` abort
    every process: set ``timeout_s`` above the host skew the caller can have. With ``trap=False`` the caller checks
    ``workspace.err``; a call whose wait gave up does not write ``out``, and calls fail fast (no wait, no ``out``)
    while it is set, until ``workspace.reset()`` (collective). Tensors are contiguous, start 16-byte aligned and
    live on the workspace's device. Returns ``out`` (BF16 ``(T, C)``), filling it when passed. Only
    ``space="heuristic"`` is provided.
    """
    import torch

    name = "tlx.ops.moe_finalize_sharded"
    if not isinstance(slots, torch.Tensor) or not isinstance(topk_weights, torch.Tensor):
        raise InvalidInput(f"{name} expects tensor slots and topk_weights")
    if getattr(workspace, "closed", False) or not hasattr(workspace, "word_ptrs"):
        raise InvalidInput(f"{name} expects an open all_reduce_workspace")
    if topk_weights.ndim != 2 or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        raise InvalidInput(f"{name} expects contiguous fp32 topk_weights (T, K)")
    T, K = topk_weights.shape
    if (slots.ndim != 2 or slots.dtype != torch.bfloat16 or not slots.is_contiguous() or slots.shape[0] != T * K
            or slots.device != topk_weights.device):
        raise InvalidInput(f"{name} expects contiguous BF16 slots (T * K, C) on the device of topk_weights")
    C = slots.shape[1]
    W = workspace.world
    if norm_weight is not None and (not isinstance(norm_weight, torch.Tensor) or norm_weight.shape != (C * W, )
                                    or norm_weight.dtype not in (torch.bfloat16, torch.float32)
                                    or not norm_weight.is_contiguous() or norm_weight.device != slots.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 or FP32 norm_weight of shape ({C * W},)")
    if norm_weight is None and gain_center != 0.0:
        raise InvalidInput(f"{name}: gain_center needs norm_weight")
    if accumulate not in ("bf16", "fp32"):
        raise InvalidInput(f"{name} expects accumulate 'bf16' or 'fp32'; got {accumulate!r}")
    if out is not None and (not isinstance(out, torch.Tensor) or out.shape != (T, C) or out.dtype != torch.bfloat16
                            or not out.is_contiguous() or out.device != slots.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 out of shape ({T}, {C})")
    if timeout_s is not None and not 0 < timeout_s < math.inf:
        raise InvalidInput(f"{name} expects a positive finite timeout_s or None; got {timeout_s!r}")
    tensors = [t for t in (slots, topk_weights, norm_weight, out) if t is not None]
    if any(t.device != workspace.device or t.data_ptr() % 16 for t in tensors):
        raise InvalidInput(f"{name} expects 16-byte aligned tensors on the workspace's device")
    space_name, invariance = _normalize_space_arg("moe_finalize_sharded", space)
    _check_single_config_space("moe_finalize_sharded", space_name)
    fn, spec = impl_for("moe_finalize_sharded", device=slots.device)
    check_inputs(spec, dtype=slots.dtype, T=T, K=K, C=C, world=W)
    check_backward(spec, slots, topk_weights, norm_weight, out)
    _check_enforced("moe_finalize_sharded", spec, invariance)
    with torch.cuda.device(slots.device):
        return fn(slots, topk_weights, workspace, norm_weight, float(eps), float(gain_center), out, accumulate,
                  timeout_s, bool(trap))


def moe_mxfp4_mids_all_gather(mids, mid_scales, num_valid_ids, workspace, *, timeout_s=30.0, trap=True, space=None):
    """All-gather of the MXFP4 MoE intermediate over the ranks of ``workspace``'s group, into the layout of the full
    intermediate. Forward only.

    With tensor-parallel experts each rank's first expert GEMM produces its slice of every slot's intermediate:
    ``mids`` (1-byte elements, ``(T, K, B)``, packed FP4) and ``mid_scales`` (1-byte E8M0, ``(R, S)``, ``R`` a
    multiple of 32, in 32-row blocks of ``32 * S`` bytes as the sort orders the rows). ``num_valid_ids`` is the int32
    tensor from ``moe_mxfp4_sort_quant`` whose first entry counts the sorted rows; only the first
    ``ceil(num_valid_ids[0] / 32)`` scale blocks are gathered. Returns ``(out, out_scales)``: ``out`` ``(T, K, W * B)``
    with ``out[t, k, r * B:(r + 1) * B]`` the ``mids[t, k]`` of rank ``r``, and ``out_scales`` ``(R, W * S)`` whose
    block ``b`` (bytes ``[b * W * 32 * S, (b + 1) * W * 32 * S)``) holds block ``b`` of every rank in rank order;
    later blocks hold stale bytes. Both are views of the workspace's uncached receive buffer, valid until the next
    call of this op on the workspace. ``B`` is a multiple of 16 and ``S`` of 2, every rank passes the same shapes and
    counts, and one rank's ``T * K * B + R * S`` bytes must fit the workspace's ``gather_bytes``. The waits for the
    other ranks are bounded as ``moe_finalize_sharded``'s (``timeout_s``, ``trap``, ``workspace.err``). Tensors start
    16-byte aligned and live on the workspace's device. Only ``space="heuristic"`` is provided.
    """
    import torch

    name = "tlx.ops.moe_mxfp4_mids_all_gather"
    tensors = (mids, mid_scales, num_valid_ids)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise InvalidInput(f"{name} expects tensor mids, mid_scales and num_valid_ids")
    if getattr(workspace, "closed", False) or not hasattr(workspace, "gather_ptrs"):
        raise InvalidInput(f"{name} expects an open all_reduce_workspace")
    if (mids.ndim != 3 or mids.element_size() != 1 or not mids.is_contiguous() or mids.shape[2] % 16
            or mid_scales.ndim != 2 or mid_scales.element_size() != 1 or not mid_scales.is_contiguous()
            or mid_scales.shape[0] % 32 or mid_scales.shape[1] % 2 or num_valid_ids.dtype != torch.int32
            or num_valid_ids.numel() < 1 or len({t.device
                                                 for t in tensors}) != 1):
        raise InvalidInput(f"{name} expects contiguous 1-byte mids (T, K, B) with B % 16 == 0, 1-byte mid_scales "
                           "(R, S) with R % 32 == 0 and S % 2 == 0, and int32 num_valid_ids, on one device")
    T, K, B = mids.shape
    R, S = mid_scales.shape
    W = workspace.world
    if T * K * B + R * S > workspace.gather_bytes:
        raise InvalidInput(f"{name}: {T * K * B + R * S} bytes per rank exceed the workspace's gather_bytes "
                           f"({workspace.gather_bytes})")
    if timeout_s is not None and not 0 < timeout_s < math.inf:
        raise InvalidInput(f"{name} expects a positive finite timeout_s or None; got {timeout_s!r}")
    if any(t.device != workspace.device or t.data_ptr() % 16 for t in (mids, mid_scales, num_valid_ids)):
        raise InvalidInput(f"{name} expects 16-byte aligned tensors on the workspace's device")
    space_name, invariance = _normalize_space_arg("moe_mxfp4_mids_all_gather", space)
    _check_single_config_space("moe_mxfp4_mids_all_gather", space_name)
    fn, spec = impl_for("moe_mxfp4_mids_all_gather", device=mids.device)
    check_inputs(spec, dtype=torch.uint8, T=T, K=K, B=B, S=S, world=W)
    check_backward(spec, mids, mid_scales)
    _check_enforced("moe_mxfp4_mids_all_gather", spec, invariance)
    with torch.cuda.device(mids.device):
        return fn(mids, mid_scales, num_valid_ids, workspace, timeout_s, bool(trap))


def tpmoe_mxfp4_workspace(H=4096, *, group=None):
    """Buffers of ``tpmoe_mxfp4`` on the current device for the ranks of ``group`` (default: the world
    group of an initialized ``torch.distributed``, one GPU per rank on one node), for rows of width ``H``. Collective.
    Calls on one workspace must not overlap; ``workspace.err`` (int32, set on every rank) is 1 after a wait gave up and
    2 after routing ids outside ``[0, E)``, after which ``workspace.reset()`` (collective) must run before the next
    call."""
    import torch
    import torch.distributed as dist

    from .kernels.collectives.fused.tpmoe_mxfp4.gfx950 import TpExpertsWorkspace

    world = dist.get_world_size(group or dist.group.WORLD)
    with torch.cuda.device(torch.cuda.current_device()):
        return TpExpertsWorkspace(int(H), int(H) // world, group)


def tpmoe_mxfp4_prepare_weights(w13, w13_scale, w2, w2_scale):
    """This rank's slices of every expert in the natural (Quark) layout -> the layout of ``tpmoe_mxfp4``.

    ``w13`` uint8 ``(E, 2 I_R, H / 2)``: the gate rows ``[r I_R, (r + 1) I_R)`` then the up rows of the same range for
    rank ``r`` (``I_R = I / world``), even element in the low nibble; ``w13_scale`` uint8 E8M0 ``(E, 2 I_R, H / 32)``;
    ``w2`` uint8 ``(E, C, I / 2)``: the down rows of this rank's output columns ``[r C, (r + 1) C)``, ``C = H / world``;
    ``w2_scale`` uint8 ``(E, C, I / 32)``. Returns ``(w13, w13_scale, w2, w2_scale)`` reordered once at load time."""
    from .kernels.collectives.fused.tpmoe_mxfp4.gfx950 import prepare_tp_w2, prepare_tp_w13

    return prepare_tp_w13(w13, w13_scale) + prepare_tp_w2(w2, w2_scale)


def tpmoe_mxfp4(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, *, norm_weight=None, eps=1e-6,
                gain_center=0.0, mids_quant="aiter", accumulate="bf16", out=None, timeout_s=30.0, trap=True,
                space=None):
    """The decode MoE block of tensor-parallel MXFP4 experts in one launch: this rank's ``C = H / world`` columns of
    the finalized expert output. Forward only.

    ``x`` is BF16 ``(T, H)`` (the same on every rank), ``topk_ids`` int32 and ``topk_weights`` fp32 ``(T, topk)``,
    a token's ids distinct; the weights come from ``tpmoe_mxfp4_prepare_weights`` with intermediate
    ``I = H``. The result is bit-identical to the chain of separate ops on the same rows: ``x`` quantized to MXFP4
    (AITER's ``dynamic_mxfp4_quant``), the gate / up GEMM on the scaled E2M1 MFMA with the intermediate
    ``h = silu(gate) * up`` (fp32) requantized to MXFP4 by the ``mids_quant`` rule, the intermediate gathered over the
    ranks (``moe_mxfp4_mids_all_gather``), the down GEMM into BF16 slot rows of this rank's columns, and
    ``moe_finalize_sharded`` with ``norm_weight`` (BF16 or FP32 ``(H,)``, the whole weight), ``eps``, ``gain_center``
    and ``accumulate``. ``mids_quant="aiter"`` rounds ``h`` to BF16 and quantizes it with the rule of AITER
    ``dynamic_mxfp4_quant`` (E8M0 from the amax rounded up at 0x200000, a group whose scale overflows is zeroed), as
    ``moe_mxfp4``'s stage 1; ``mids_quant="flydsl"`` quantizes the fp32 ``h`` as AITER FlyDSL's fused stage 1 does (E8M0
    = ``max(exponent(bits(amax) + 0x400000) - 2, 0)``, no zeroing), so the intermediate matches the FlyDSL EP MoE byte
    for byte given the same accumulators. ``H`` is 4096, ``T`` 1 to 64, ``topk`` 1 to 8 of 32 to 256 experts (a power of
    two), the group 2, 4 or 8 GPUs; one CTA per CU
    at T <= 2 and two above, all co-resident, so nothing else may hold a CU during the call. Every rank must make the
    same sequence of calls. Graph-capturable: the call count lives on the device. Every wait for another CTA or rank
    gives up after ``timeout_s`` seconds, sets ``workspace.err`` on every rank and, with ``trap`` (the default), traps,
    so a stalled rank aborts the processes instead of the call returning rows built from stale words (with
    ``timeout_s=None`` a wait gives up after 2^22 polls). The timeout counts from a wait's 64th poll, so ranks whose
    calls start more than ``timeout_s`` apart (a host stall) give up too: set ``timeout_s`` above the host skew the
    caller can have. With ``trap=False`` the caller checks ``workspace.err``: rows whose CTA gave up are not written,
    and calls skip their waits and write no output while it is set, until ``workspace.reset()`` (collective). Routing
    ids outside ``[0, E)`` set ``workspace.err`` to 2 (and trap). Tensors start 16-byte aligned and live on the
    workspace's device. Returns ``out`` (BF16 ``(T, C)``), filling it when passed. Only ``space="heuristic"`` is
    provided.
    """
    import torch

    name = "tlx.ops.tpmoe_mxfp4"
    tensors = (x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise InvalidInput(f"{name} expects tensors")
    if getattr(workspace, "closed", True) or not hasattr(workspace, "mid_ptrs"):
        raise InvalidInput(f"{name} expects an open tpmoe_mxfp4_workspace")
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise InvalidInput(f"{name} expects contiguous BF16 x (T, H)")
    T, H = x.shape
    if (topk_ids.ndim != 2 or topk_ids.shape[0] != T or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous()
            or topk_weights.shape != topk_ids.shape or topk_weights.dtype != torch.float32
            or not topk_weights.is_contiguous()):
        raise InvalidInput(f"{name} expects contiguous int32 topk_ids and fp32 topk_weights (T, topk)")
    W = workspace.world
    if (H != workspace.K or w13.dtype != torch.uint8 or w13.ndim != 3 or w13.shape[1:] != (2 * H // W, H // 2)
            or w2.dtype != torch.uint8 or w2.ndim != 3 or w2.shape[1:] != (H // W, H // 2)
            or w2.shape[0] != w13.shape[0] or w13_scale.shape != (w13.shape[0], H // 512, 2 * H // W, 16)
            or w2_scale.shape != (w2.shape[0], H // 512, H // W, 16) or w13_scale.dtype != torch.uint8
            or w2_scale.dtype != torch.uint8 or not all(t.is_contiguous() for t in tensors[3:])):
        raise InvalidInput(f"{name} expects weights from tpmoe_mxfp4_prepare_weights for H = {workspace.K}")
    if len({t.device for t in tensors}) != 1 or x.device != workspace.device:
        raise InvalidInput(f"{name} expects every tensor on the workspace's device")
    if norm_weight is not None and (not isinstance(norm_weight, torch.Tensor) or norm_weight.shape != (H, )
                                    or norm_weight.dtype not in (torch.bfloat16, torch.float32)
                                    or not norm_weight.is_contiguous() or norm_weight.device != x.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 or FP32 norm_weight of shape ({H},)")
    if norm_weight is None and gain_center != 0.0:
        raise InvalidInput(f"{name}: gain_center needs norm_weight")
    if mids_quant not in ("aiter", "flydsl"):
        raise InvalidInput(f"{name} expects mids_quant 'aiter' or 'flydsl'; got {mids_quant!r}")
    if accumulate not in ("bf16", "fp32"):
        raise InvalidInput(f"{name} expects accumulate 'bf16' or 'fp32'; got {accumulate!r}")
    if out is not None and (not isinstance(out, torch.Tensor) or out.shape != (T, H // W) or out.dtype != torch.bfloat16
                            or not out.is_contiguous() or out.device != x.device):
        raise InvalidInput(f"{name} expects a contiguous BF16 out of shape ({T}, {H // W})")
    if timeout_s is not None and not 0 < timeout_s < math.inf:
        raise InvalidInput(f"{name} expects a positive finite timeout_s or None; got {timeout_s!r}")
    if any(t is not None and t.data_ptr() % 16 for t in tensors + (norm_weight, out)):
        raise InvalidInput(f"{name} expects 16-byte aligned tensors")
    space_name, invariance = _normalize_space_arg("tpmoe_mxfp4", space)
    _check_single_config_space("tpmoe_mxfp4", space_name)
    fn, spec = impl_for("tpmoe_mxfp4", device=x.device)
    check_inputs(spec, dtype=x.dtype, T=T, H=H, topk=topk_ids.shape[1], experts=w13.shape[0], world=W)
    check_backward(spec, x, topk_weights, norm_weight, out)
    _check_enforced("tpmoe_mxfp4", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, topk_ids, topk_weights, w13, w13_scale, w2, w2_scale, workspace, norm_weight=norm_weight,
                  eps=float(eps), gain=float(gain_center), out=out, mids_quant=mids_quant, accumulate=accumulate,
                  timeout_s=timeout_s, trap=bool(trap))


# The weight names of muse_decode_monokernel_weights.
_MUSE_DECODE_LAYER_WEIGHTS = ("wqkv", "wo", "wp", "wr", "rbias", "wu", "a1", "b1", "a2", "b2", "pre1", "postw2",
                              "nextw", "pew", "postw", "w13", "s13", "w2", "s2", "g1a", "g1c", "g2a")


def _muse_decode_monokernel_impl(device):
    fn, spec = impl_for("muse_decode_monokernel", device=device)
    return fn, spec


def muse_decode_monokernel_workspace(device=None, *, group=None, timeout_s=20.0, cpu_group=None):
    """Per-rank state of ``muse_decode_monokernel`` on ``device`` (default: the current device): scratch, flags, counters and
    the push plane through which the ranks exchange partial sums.

    ``group``: a ``torch.distributed`` process group of 4 ranks, one GPU each, on one node. Collective: the plane is a
    symmetric-memory allocation peer-mapped over the group, and every rank checks that all ranks run the same build
    (model dimensions, per-width stage plans, plane layout and kernel source); a difference raises ``InvalidInput`` on
    every rank. On sm100, ``group=None`` gives a single-GPU workspace for tests: this rank's pushes fill every rank's
    slot of its own plane. Calls on one workspace must not overlap (one stream, or ordered streams). ``timeout_s``: the
    deadline of every wait of a call (the same on every rank). ``workspace.error()`` is non-zero after a wait of a call
    gave up, and ``workspace.reset()`` (collective) clears that state; see ``muse_decode_monokernel``.

    On gfx950, use eight xGMI-connected GPUs, a TP device group, and the same ranks in a Gloo ``cpu_group``
    to exchange HIP IPC handles on the CPU. The workspace derives the page size from the cache dtype:
    16 for FP8 E4M3 and 64 for BF16.

    Before graph capture on gfx950, call ``workspace.prepare(layers, caches=..., max_pages=..., shapes=...,
    pre_norm_bf16=False)`` outside capture on every rank. ``layers`` maps layer indices to prepared weights, ``caches``
    maps the same indices to real K/V tensor pairs, ``max_pages`` is the largest request page-table width, and
    ``shapes`` gives the decode widths to compile. ``pre_norm_bf16=True`` compiles the last prepared layer with the
    model's final norm (see ``muse_decode_monokernel``): that layer must have BF16 experts, and every call of it must
    pass ``pre_norm_bf16=True``. Every rank must pass the same layer order, layer kinds (attention and experts), cache
    format, maximum page-table width, decode widths and ``pre_norm_bf16``. The workspace checks agreement before
    compiling and reserves aligned page-table staging for the actual KV specializations. Preparation also checks that
    each compiled grid can fit on an otherwise idle device. Call the prepared layers in increasing index order on each
    rank. The last layer advances the shared mailbox generation. A host validation failure leaves the cursor at the
    attempted layer. Retry it only if all ranks can still launch that layer together. If a step is abandoned after a
    launch, stop using that workspace and its captured graphs on every rank. A device wait that reaches its retry limit
    traps and may require restarting the workers."""
    import torch

    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    _, spec = _muse_decode_monokernel_impl(device)
    if spec.arch == "gfx950":
        from .kernels.megakernel.muse_decode_layer import gfx950

        if not 0 < timeout_s < math.inf:
            raise InvalidInput("tlx.ops.muse_decode_monokernel_workspace expects a positive finite timeout_s")
        with torch.cuda.device(device):
            return gfx950.Workspace(device, group=group, cpu_group=cpu_group, timeout_s=timeout_s)
    if cpu_group is not None:
        raise InvalidInput("tlx.ops.muse_decode_monokernel_workspace accepts cpu_group on gfx950")
    from .kernels.megakernel.muse_decode_layer import sm100

    with torch.cuda.device(device):
        return sm100.Workspace(device, group=group, timeout_s=float(timeout_s))


def muse_decode_monokernel_weights(weights, *, full, consts=None, device=None, group=None):
    """One layer's weights for ``muse_decode_monokernel``, validated once, with their TMA descriptors.

    ``weights``: name -> tensor of this rank's slice, every tensor contiguous, 16-byte aligned and on ``device``
    (default: the device of ``weights["wqkv"]``). Dense (H = 8192): ``wqkv`` BF16 (4608, H) (q, k, v and output-gate
    rows of the rank's 32 q / 4 KV heads, head dim 64), ``wo`` BF16 (H, 2048), ``wp`` BF16 (1024, H) (the rank's pooler
    rows), ``wr`` fp32 (256, H) and ``rbias`` fp32 (256,) (router), ``wu`` BF16 (2048, 4096) (the rank's unpooler rows).
    Norms: ``a1``, ``b1``, ``a2``, ``b2`` fp32 (H,) (the two residual gates), ``pre1``, ``postw2``, ``nextw`` BF16 (H,),
    ``pew``, ``postw`` BF16 (4096,) (pre- and post-expert norm weights). Experts: this rank's 1024-column intermediate
    slice of all 256 experts in the TensorRT-LLM NVFP4 layout, ``w13`` uint8 (256, 2048, 2048), ``s13`` E4M3 (256, 2048,
    256), ``w2`` uint8 (256, 4096, 512), ``s2`` E4M3 (256, 4096, 64), and the global scales ``g1a``, ``g1c``, ``g2a``
    fp32 (256,). ``full``: a whole-context layer without RoPE (else a 2048-token sliding-window layer with RoPE).
    ``consts``: ``qk_eps``, ``qk_scale`` (softmax scale times log2(e)), ``post_eps``, ``pre_eps``, ``fin_eps``,
    ``router_mult``, ``route_eps``.

    On gfx950 the dense tensors are BF16 ``qkvg`` (2304, 8192), ``o`` (8192, 1024), ``pool`` (512, 8192),
    ``post`` (1024, 4096), and FP32 ``router`` (256, 1024) and ``router_bias`` (256,). Supply effective FP32 gains
    and gate coefficients: ``alpha1``, ``beta1``, ``pre_gain``, ``alpha2`` (1024,), ``pre_exp_gain`` (4096,),
    ``pen_gain`` (512,), ``post_gain``, ``beta2``, ``in_gain`` (8192,), and FP32 ``cos_sin`` (positions, 64).
    The stored MXFP4 experts ``w13``, ``s13``, ``w2``, ``s2`` are uint8 tensors of shapes
    (32, 8192, 2048), (32, 8192, 128), (32, 4096, 2048), and (32, 4096, 128). BF16 experts (Muse Spark Open's
    first and last layers) are ``w13`` BF16 (32, 8192, 4096), each expert's 4096 gate rows then its 4096 up rows,
    and ``w2`` BF16 (32, 4096, 4096), with no ``s13`` or ``s2``; the experts' kind follows ``w13``'s dtype. Each rank
    supplies 32 consecutive experts in rank order. All ranks call this in the same order with the TP8 device
    ``group`` to exchange intermediate-column slices (BF16 experts: each rank keeps its 512 intermediate columns
    and its 512 output columns of every expert, 3 GiB a layer) and to gather ``alpha1``, ``beta1``, ``pre_gain``
    over all 8192 columns and ``pen_gain`` over all 4096. gfx950 uses fixed model constants."""
    import torch

    if device is None:
        anchor = weights.get("wqkv", weights.get("qkvg"))
        if not isinstance(anchor, torch.Tensor):
            raise InvalidInput("tlx.ops.muse_decode_monokernel_weights expects a wqkv or qkvg tensor")
        device = anchor.device
    else:
        device = torch.device(device)
    _, spec = _muse_decode_monokernel_impl(device)
    if spec.arch == "gfx950":
        from .kernels.megakernel.muse_decode_layer import gfx950

        return gfx950.prepare_weights(weights, consts, full, device, group=group)
    missing = [k for k in _MUSE_DECODE_LAYER_WEIGHTS if k not in weights]
    if missing:
        raise InvalidInput(f"tlx.ops.muse_decode_monokernel_weights: weights {missing} are missing")
    if consts is None:
        raise InvalidInput("tlx.ops.muse_decode_monokernel_weights requires consts on sm100")
    from .kernels.megakernel.muse_decode_layer import sm100

    return sm100.prepare_weights(weights, consts, full, device)


def muse_decode_monokernel(x, stream, weights, workspace, layer, *, positions, seq_lens, cache_loc, page_table, k_cache,
                           v_cache, cos_sin, out=None, new_stream=None, keep_residual_cols=False, pre_norm_bf16=False):
    """Run one Muse Spark Open decode layer with one persistent fused kernel launch per rank per call. Forward only.

    The gfx950 wrapper can also enqueue PyTorch operations for metadata staging and the mailbox generation.
    Blackwell uses TP4 with NVFP4 experts held as expert-TP slices.

    ``x`` BF16 (T, 8192): this layer's normalized attention input; ``stream`` fp32 (T, 8192): the residual stream,
    T in {1, 2, 4, 8} decode rows, the same on every rank. Returns ``(out, new_stream)``: the next layer's normalized
    attention input (BF16) and the new residual stream (fp32), the same bits on every rank, filling ``out`` and
    ``new_stream`` when passed (they must not overlap the inputs). Writes this step's FP8 K / V rows into the caches.
    ``weights`` and ``workspace`` come from ``muse_decode_monokernel_weights`` and ``muse_decode_monokernel_workspace``.
    ``layer`` selects the parity of the push plane. Attention metadata of the T rows: ``positions`` int64
    (RoPE row), ``seq_lens`` int32 (context length including the new token), ``cache_loc`` int64 (cache slot of the new
    token), ``page_table`` int32 (rows, pages) with unit stride, ``k_cache`` / ``v_cache`` FP8 E4M3 (slots, 256) in
    64-token pages, ``cos_sin`` fp32 (positions, 64). Every tensor is contiguous (the page table: unit inner stride),
    16-byte aligned and on the workspace's device.

    On Blackwell, the launch keeps one CTA on every SM (the device must have at least 144) for its whole duration, so
    nothing else may run on the device meanwhile. Every rank must make the same sequence of calls. The call tags its flags with a
    launch counter that lives on the device and that the call advances itself, so the op is CUDA-graph capturable and
    replays need no host action. Every wait for another CTA or rank gives up after the workspace's ``timeout_s`` and
    sets a bit in ``workspace.err``; a cross-rank wait that gives up sets the error word of every rank, and the waits
    of every rank then stop at their next check. From then on the outputs of every call are undefined (calls still
    complete quickly): the caller polls ``workspace.error()`` (for example once per decode step) and, when it is
    non-zero, stops using the outputs and runs ``workspace.reset()`` on every rank; calls raise ``InvalidInput`` after
    ``error()`` returned non-zero, until ``reset()``.
    On gfx950, the launch uses TP8 and supports T in {1, 2, 4, 8, 16} one-token requests. Lengths include the new
    token. Lengths, page tables and cache locations each have one entry per request. K/V caches are contiguous
    (slots, 2, 64).
    Sliding layers on gfx950 attend up to 2,047 keys including the current token, matching the reference SGLang
    AITER decode path. Sliding layers on sm100 attend up to 2,048 keys including the current token.
    gfx950 derives positions from the lengths. Set ``keep_residual_cols=True`` on intermediate prepared
    layers to retain the residual in the workspace for the next call: whole rows (T, 8192) for T up to 8, rank-local
    residual columns (T, 1024) for T = 16. Pass the returned residual to the next call unchanged. This ignores
    ``new_stream``. The default returns whole residual rows. gfx950 accepts an explicit ``new_stream=stream`` for whole
    rows because the launch stages the local input columns first. sm100 requires whole residual rows.
    On gfx950, ``pre_norm_bf16=True`` on the last layer of a workspace prepared with ``pre_norm_bf16=True`` makes
    ``out`` the model's final norm of the BF16-rounded new residual: ``bf16(rmsnorm(bf16(new_stream)) * in_gain)``
    in FP32 with eps 1e-5, where that layer's ``in_gain`` holds the final norm's gain (``norm_residual_norm`` with
    ``pre_norm_bf16``). The sum of squares adds 16 partial sums in a fixed order. It needs whole residual rows.
    sm100 does not support it (``UnsupportedOp``).
    """
    import torch

    if not isinstance(x, torch.Tensor) or x.dim() != 2:
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects a BF16 (T, H) x")
    fn, spec = _muse_decode_monokernel_impl(x.device)
    check_inputs(spec, dtype=x.dtype, T=x.shape[0], H=x.shape[1], world=getattr(workspace, "world", None))
    check_backward(spec, x, stream, out, new_stream)
    if pre_norm_bf16 and not spec.supports_pre_norm_bf16:
        raise UnsupportedOp(f"tlx.ops.muse_decode_monokernel does not support pre_norm_bf16 on {spec.arch}")
    out = torch.empty_like(x, memory_format=torch.contiguous_format) if out is None else out
    if not keep_residual_cols and new_stream is None:
        new_stream = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    meta = dict(pos=positions, seq=seq_lens, loc=cache_loc, pt=page_table, k_cache=k_cache, v_cache=v_cache,
                cos_sin=cos_sin)
    with torch.cuda.device(x.device):
        if spec.arch == "gfx950":
            return fn(x, stream, out, new_stream, meta, weights, workspace, layer,
                      keep_residual_cols=keep_residual_cols, pre_norm_bf16=pre_norm_bf16)
        if keep_residual_cols:
            raise InvalidInput("tlx.ops.muse_decode_monokernel on sm100 expects whole residual rows")
        fn(x, stream, out, new_stream, meta, weights, workspace, layer)
    return out, new_stream


# Preserve existing imports of the decode-layer API.
muse_decode_layer = muse_decode_monokernel
muse_decode_layer_workspace = muse_decode_monokernel_workspace
muse_decode_layer_weights = muse_decode_monokernel_weights


def mm_all_reduce_norm_residual_norm_workspace(H=8192, *, group=None, route=False):
    """Buffers of ``mm_all_reduce_norm_residual_norm`` on the current device for the ranks of ``group`` (default: the
    world group of an initialized ``torch.distributed``, one GPU per rank on one node), for outputs of width ``H``;
    with ``route``, also those of its ``route=`` calls. Collective. ``H`` is 4096 or 8192 (8192 with ``route``) and the
    group 2, 4 or 8 GPUs; otherwise setup raises InvalidInput on every rank. Calls on one workspace must not overlap.
    A call whose wait gives up sets ``workspace.err`` (int32) on every rank; later calls then skip their waits and
    stores until ``workspace.reset()`` (collective). ``workspace.close()``, called on every rank, releases the
    buffers."""
    import torch

    from .kernels.collectives.fused.mm_all_reduce_norm_residual_norm.gfx950 import Workspace

    with torch.cuda.device(torch.cuda.current_device()):
        return Workspace(int(H), group, route=bool(route))


def mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, *, post_weight=None, post_norm_input_scale=False,
                                     pre_weight=None, alpha=None, beta=None, post_eps=1e-6, pre_eps=1e-6,
                                     pre_norm_bf16=False, fp8_out=False, out=None, new_stream=None, out_fp8=None,
                                     out_scale=None, timeout_s=30.0, trap=True, route=None, space=None):
    """``norm_residual_norm`` of ``stream`` and the all-reduce over the ranks of ``workspace``'s group of
    ``x @ weight.T``, in one launch. Forward only.

    ``x`` is this rank's BF16 ``(T, K)`` input slice and ``weight`` its BF16 ``(H, K)`` slice of a row-parallel
    projection (the attention output projection of tensor-parallel attention); ``stream`` and the boundary arguments
    are those of ``norm_residual_norm`` and the same on every rank. With ``fp8_out`` the op also returns the per-row FP8
    e4m3 copy ``y / s`` of the FP32 pre-norm output ``y`` (before its BF16 rounding into ``out``) and the FP32 scales
    ``s = max(max(|y|), 1e-20) / 448``. Returns ``(out, new_stream, out_fp8, out_scale)`` on every rank (the last
    two None without ``fp8_out``), filling the given buffers.

    The result is bitwise equal to this reference chain: each rank's partial ``mm(x, weight.T)`` rounded to BF16, the
    FP32 sum of the ranks' partials in rank order rounded to BF16 (``all_reduce``), and the boundary of a
    one-program-per-row Triton kernel over ``tl.arange(0, H)`` with 8 warps (each row sum in the order of ``H / 512``
    contiguous elements a lane; ``norm_residual_norm`` itself sums in another order), with each square rounded on its
    own and the gate ``fma(alpha, stream, beta * normed)``. ``T`` is 1 to 64, ``(H, K)`` is ``(4096, 512)``,
    ``(4096, 1024)`` or ``(8192, 1024)``, the group 2, 4 or 8 GPUs; one CTA per 32 output columns, all co-resident,
    which at one CTA per CU is the whole GPU: a kernel running concurrently on another stream delays the call, and one
    that waits on another rank can make it time out.
    Every rank must make the same sequence of calls. Graph-capturable: the call count lives on the device. Every wait
    for another CTA or rank gives up after ``timeout_s`` seconds (or None: a poll bound alone), sets ``workspace.err``
    on every rank and, with ``trap`` (the default), traps, so a stalled rank aborts the processes instead of the call
    returning rows built from missing words. The timeout counts from a wait's 64th poll, so ranks whose calls start
    more than ``timeout_s`` apart (a host stall) give up too: set ``timeout_s`` above the host skew the caller can have.
    With ``trap=False`` the caller checks ``workspace.err``; calls skip their waits and stores while it is set, until
    ``workspace.reset()`` (collective). Every tensor is contiguous and 16-byte aligned, and no output overlaps another
    tensor. Only ``space="heuristic"`` is provided.

    ``route`` (needs ``fp8_out``, ``(H, K) = (8192, 1024)`` and a workspace made with ``route=True``) also runs the
    routing of the MoE layer that follows the boundary, on every rank, in the same launch: a dict of
    ``pooler_fp8 = (w (4096, H) float8_e4m3fn, channel scales (4096,) FP32)``, ``router`` BF16 ``(512, H)`` (the high
    BF16 rows of the 256 experts' FP32 router weights, then the low rows), ``bias`` FP32 ``(256,)``, ``norm_weight``
    ``(4096,)``, and the numbers ``multiplier``, ``scale``, ``eps``. Each rank computes ``1 / W`` of the pooler and of
    the router and the results are exchanged. The call then returns ``(out, new_stream, out_fp8, out_scale,
    expert_input, scores, ids)``: ``expert_input`` BF16 ``(T, 4096)`` is the RMSNorm (``eps``, ``norm_weight``) of
    the BF16 pooled rows ``bf16((out_fp8 @ w.T) * out_scale * channel scales)``, and ``ids`` int32 / ``scores`` FP32
    ``(T, 8)`` the 8 experts of largest ``sigmoid(multiplier * logits) + bias`` (lowest id on ties) with their
    ``sigmoid`` scores times ``scale / sum``, ``logits = bf16(out) @ router_high.T + bf16(out) @ router_low.T``. The
    bits are those of the FP8 joint router / pooler kernel (K in 4 splits of 2048, the pooled splits summed in order,
    each logit's high and low parts as ``(s0 + s2) + (s1 + s3)``) and its epilogue (the norm's row sum in the order of a
    4-wave program with 8 contiguous elements a lane). The route tensors are the full tensors, the same on every rank
    (each rank takes its slices itself).
    """
    import torch

    from .kernels.collectives.fused.mm_all_reduce_norm_residual_norm.gfx950 import route_tensors

    name = "tlx.ops.mm_all_reduce_norm_residual_norm"
    if getattr(workspace, "closed", True) or not hasattr(workspace, "err_ptrs"):
        raise InvalidInput(f"{name} expects an open mm_all_reduce_norm_residual_norm_workspace")
    if (not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor) or x.ndim != 2 or weight.ndim != 2
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or not x.is_contiguous()
            or not weight.is_contiguous() or weight.shape[1] != x.shape[1]):
        raise InvalidInput(f"{name} expects contiguous BF16 x (T, K) and weight (H, K)")
    T, K = x.shape
    H = weight.shape[0]
    tensors, _ = _check_boundary_inputs("mm_all_reduce_norm_residual_norm", stream, None, post_weight, pre_weight,
                                        alpha, beta, out, new_stream, computes_branch=True)
    if stream.shape != (T, H) or H != workspace.H:
        raise InvalidInput(f"{name} expects stream ({T}, {H}) for a workspace of width {workspace.H}; got "
                           f"{tuple(stream.shape)}")
    if any(buf is not None and (torch._C._overlaps(buf, x) or torch._C._overlaps(buf, weight))
           for buf in (out, new_stream)):
        raise InvalidInput(f"{name} out and new_stream must not alias x or weight")
    if not fp8_out and (out_fp8 is not None or out_scale is not None):
        raise InvalidInput(f"{name}: out_fp8 and out_scale need fp8_out=True")
    for buf_name, buf, shape, dtype in (("out_fp8", out_fp8, (T, H), torch.float8_e4m3fn), ("out_scale", out_scale,
                                                                                            (T, ), torch.float32)):
        if buf is None:
            continue
        if not isinstance(buf, torch.Tensor) or buf.shape != shape or buf.dtype != dtype or not buf.is_contiguous():
            raise InvalidInput(f"{name} expects a contiguous {dtype} {buf_name} of shape {shape}")
        if any(torch._C._overlaps(buf, t) for t in (*tensors, x, weight)):
            raise InvalidInput(f"{name} {buf_name} must not alias another tensor")
        tensors = (*tensors, buf)
    if any(t.device != stream.device for t in (x, weight, *tensors)):
        raise InvalidInput(f"{name} expects all tensors on one device")
    if timeout_s is not None and not 0 < timeout_s < math.inf:
        raise InvalidInput(f"{name} expects a positive finite timeout_s or None; got {timeout_s!r}")
    if route is not None:
        if not fp8_out or not getattr(workspace, "route", False):
            raise InvalidInput(f"{name}: route needs fp8_out=True and a workspace made with route=True")
        rts = route_tensors(name, route, H, stream.device)
        if any(
                torch._C._overlaps(buf, t) for buf in (out, new_stream, out_fp8, out_scale) if buf is not None
                for t in rts):
            raise InvalidInput(f"{name} outputs must not alias a route tensor")
        tensors = (*tensors, *rts)
    space_name, invariance = _normalize_space_arg("mm_all_reduce_norm_residual_norm", space)
    _check_single_config_space("mm_all_reduce_norm_residual_norm", space_name)
    fn, spec = impl_for("mm_all_reduce_norm_residual_norm", device=x.device)
    check_inputs(spec, dtype=x.dtype, T=T, H=H, K=K, world=workspace.world, route=route is not None)
    check_backward(spec, x, weight, *tensors)
    _check_enforced("mm_all_reduce_norm_residual_norm", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, weight, stream, workspace, post_weight=post_weight,
                  post_norm_input_scale=bool(post_norm_input_scale), pre_weight=pre_weight, alpha=alpha, beta=beta,
                  post_eps=float(post_eps), pre_eps=float(pre_eps), pre_norm_bf16=bool(pre_norm_bf16),
                  fp8_out=bool(fp8_out), out=out, new_stream=new_stream, out_fp8=out_fp8, out_scale=out_scale,
                  timeout_s=timeout_s, trap=bool(trap), route=route)


def router_gemm(x, weight, *, out=None, space=None):
    """MoE router logits in fp32: ``x.float() @ weight.T`` for a bf16 ``x`` and an fp32 ``weight``. Forward only.

    Every product is exact (each fp32 weight element is the exact sum of three bf16 values, multiplied by the bf16
    ``x`` on bf16 matrix cores) and accumulated in fp32, so the logits match an fp32 GEMM on the upcast ``x`` up to
    the order of the fp32 additions, which depends on the token count's bucket. Pass the bf16 hidden states, not
    their fp32 upcast; the weight stays fp32 and may be updated in place.

    Shapes: ``x (T, K)`` bf16 with unit column stride, ``weight (E, K)`` fp32 contiguous; returns or fills
    ``out (T, E)`` fp32 contiguous. ``E`` must be a multiple of 16 and ``K`` a multiple of 1024.
    Only ``space="heuristic"`` is provided.
    """
    import torch

    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise InvalidInput("tlx.ops.router_gemm expects tensor x and weight")
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise InvalidInput("tlx.ops.router_gemm expects x (T, K) and weight (E, K); got "
                           f"{tuple(x.shape)} and {tuple(weight.shape)}")
    T, K = x.shape
    E = weight.shape[0]
    if weight.dtype != torch.float32:
        raise InvalidInput(f"tlx.ops.router_gemm expects an fp32 weight; got {weight.dtype}")
    if not weight.is_contiguous() or (T > 1 and x.stride(0) < K) or (K > 1 and x.stride(1) != 1):
        raise InvalidInput("tlx.ops.router_gemm expects a contiguous weight and x with unit column stride and rows "
                           "that do not overlap")
    tensors = [x, weight]
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (T, E) or out.dtype != torch.float32
                or not out.is_contiguous()):
            raise InvalidInput(f"tlx.ops.router_gemm expects out as a contiguous fp32 ({T}, {E}) tensor")
        if torch._C._overlaps(out, x) or torch._C._overlaps(out, weight):
            raise InvalidInput("tlx.ops.router_gemm out must not alias x or weight")
        tensors.append(out)
    if any(t.device != x.device for t in tensors):
        raise InvalidInput("tlx.ops.router_gemm expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("router_gemm", space)
    _check_single_config_space("router_gemm", space_name)
    fn, spec = impl_for("router_gemm", device=x.device)
    check_inputs(spec, dtype=x.dtype, E=E, K=K)
    check_backward(spec, *tensors)
    _check_enforced("router_gemm", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, weight, out)


def moe_router_topk_align(x, weight, correction_bias, topk=8, *, num_local_experts, local_expert_start=0, block_m,
                          router_multiplier=1.0, route_scale=1.0, eps=0.0, space=None):
    """The MoE routing front end: router logits, sigmoid top-k, and the expert-aligned slot order of the local experts.
    Forward only.

    Returns what ``router_gemm``, then ``moe_routing``, then the slot sort inside ``tlx.ops.moe`` return, bit for bit:
    ``logits = router_gemm(x, weight)`` (fp32, exact products), ``(topk_weights, topk_ids) = moe_routing(logits,
    correction_bias, topk, ...)``, and the routed slots of the experts ``[local_expert_start, local_expert_start +
    num_local_experts)`` sorted by local expert into ``block_m``-padded blocks. It runs as three launches: the top-k
    kernel adds the router GEMM's split-K partials itself, so the GEMM's reduction launch and the logits round trip
    are gone. The logits are not returned.

    Returns ``(topk_weights, topk_ids, sorted_ids, expert_ids, num_tokens_post_padded)``: fp32 and int32 ``(T, topk)``;
    ``sorted_ids`` int32 of length ``cap = ceil((T * topk + num_local_experts * (block_m - 1)) / block_m) * block_m``,
    holding flat slot indices ``token * topk + slot``, in slot order within an expert, and ``T * topk`` in padding
    positions; ``expert_ids`` int32 ``(cap / block_m,)``, the local expert of each block, ``-1`` past the last; and
    ``num_tokens_post_padded`` int32 ``(1,)``, the number of positions in used blocks. Slots routed to other ranks'
    experts are left out. Shapes and dtypes otherwise as ``router_gemm`` and ``moe_routing``; ``block_m`` must be a
    power of two of at least 16. Graph-capturable: nothing is read on the host.
    Only ``space="heuristic"`` is provided.
    """
    import torch

    if not all(isinstance(t, torch.Tensor) for t in (x, weight, correction_bias)):
        raise InvalidInput("tlx.ops.moe_router_topk_align expects tensors x, weight and correction_bias")
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1] or correction_bias.shape != weight.shape[:1]:
        raise InvalidInput("tlx.ops.moe_router_topk_align expects x (T, K), weight (E, K) and correction_bias (E,); "
                           f"got {tuple(x.shape)}, {tuple(weight.shape)} and {tuple(correction_bias.shape)}")
    T, K = x.shape
    E = weight.shape[0]
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.float32 or correction_bias.dtype != torch.float32
            or not weight.is_contiguous() or not correction_bias.is_contiguous() or (T > 1 and x.stride(0) < K)
            or (K > 1 and x.stride(1) != 1)):
        raise InvalidInput("tlx.ops.moe_router_topk_align expects bf16 x with unit column stride and rows that do not "
                           "overlap, a contiguous fp32 weight and a contiguous fp32 correction_bias")
    for name, value in (("topk", topk), ("num_local_experts", num_local_experts),
                        ("local_expert_start", local_expert_start), ("block_m", block_m)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidInput(f"tlx.ops.moe_router_topk_align expects an int {name}; got {value!r}")
    if not 1 <= topk <= min(E, _MOE_ROUTING_MAX_TOPK):
        raise InvalidInput(f"tlx.ops.moe_router_topk_align supports 1 <= topk <= min(E, {_MOE_ROUTING_MAX_TOPK}); got "
                           f"topk={topk}, E={E}")
    if not 1 <= num_local_experts <= E or not 0 <= local_expert_start <= E - num_local_experts:
        raise InvalidInput(f"tlx.ops.moe_router_topk_align expects local experts within [0, {E}); got start "
                           f"{local_expert_start} and count {num_local_experts}")
    if block_m < 16 or block_m & (block_m - 1):
        raise InvalidInput(f"tlx.ops.moe_router_topk_align expects a power-of-two block_m >= 16; got {block_m}")
    for name, value in (("router_multiplier", router_multiplier), ("route_scale", route_scale), ("eps", eps)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidInput(f"tlx.ops.moe_router_topk_align expects a Python number for {name}; got {value!r}")
    if any(t.device != x.device for t in (weight, correction_bias)):
        raise InvalidInput("tlx.ops.moe_router_topk_align expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("moe_router_topk_align", space)
    _check_single_config_space("moe_router_topk_align", space_name)
    fn, spec = impl_for("moe_router_topk_align", device=x.device)
    check_inputs(spec, dtype=x.dtype, E=E, K=K, topk=topk)
    check_backward(spec, x, weight, correction_bias)
    _check_enforced("moe_router_topk_align", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, weight, correction_bias, topk, num_local_experts, local_expert_start, block_m, router_multiplier,
                  route_scale, eps)


def moe_mxfp4_sort_quant(x, topk_ids, *, num_local_experts, local_expert_start=0, num_experts, block_m=32, space=None):
    """The decode-sized prologue of an MXFP4 (A4W4) routed MoE in one launch: the expert-aligned slot sort, the
    per-row MXFP4 quantization of the activations and the scale sort that AITER's A4W4 stage kernels read. Forward
    only.

    Bit-exact with AITER's ``moe_sorting`` (with the expert mask of the local experts), ``dynamic_mxfp4_quant``
    (round-up amax, scale ``2^(floor(log2(amax)) - 2)``, RNE E2M1, unshuffled) and ``moe_mxfp4_sort`` on every byte the
    stage kernels read. Returns ``(x_fp4, sorted_ids, sorted_expert_ids, num_valid_ids, sorted_scales)``:

    - ``x_fp4`` uint8 ``(T, K / 2)``, two E2M1 values per byte (even element in the low nibble), in token order;
    - ``sorted_ids`` int32 of length ``cap = T * topk + num_experts * block_m - topk`` (AITER's allocation), the routed
      slots of experts ``[local_expert_start, local_expert_start + num_local_experts)`` grouped by local expert
      (ascending) into ``block_m``-row blocks, tokens ascending within an expert, each entry ``token | slot << 24`` and
      padding ``T | topk << 24``; entries past ``num_valid_ids[0]`` are not written;
    - ``sorted_expert_ids`` int32 ``(ceil(cap / block_m),)``, the local expert of each used block;
    - ``num_valid_ids`` int32 ``(2,)``: the number of positions in used blocks, and ``T``;
    - ``sorted_scales`` uint8 ``(ceil(cap / 32) * 32, K / 32)``, the E8M0 scale of each sorted row in
      ``moe_mxfp4_sort``'s 32 x 8 tiles; rows of padding slots are not written (the GEMMs never use them for a real
      token's output).

    ``x`` is bf16 ``(T, K)`` with unit column stride, ``1 <= T <= 64`` and ``K % 256 == 0``; ``topk_ids`` int32
    ``(T, topk)`` with ``1 <= topk <= 8``, contiguous global expert ids, a token's ids distinct, ids outside the local
    range skipped; ``1 <= num_local_experts <= 64``; ``block_m`` is 32. Graph-capturable: launch shapes depend only on
    ``T``, nothing is read on the host. Rows are quantized independently, so a row's bytes do not depend on the batch.
    Only ``space="heuristic"`` is provided.
    """
    import torch

    if not isinstance(x, torch.Tensor) or not isinstance(topk_ids, torch.Tensor):
        raise InvalidInput("tlx.ops.moe_mxfp4_sort_quant expects tensors x and topk_ids")
    if x.ndim != 2 or topk_ids.ndim != 2 or topk_ids.shape[0] != x.shape[0]:
        raise InvalidInput("tlx.ops.moe_mxfp4_sort_quant expects x (T, K) and topk_ids (T, topk); got "
                           f"{tuple(x.shape)} and {tuple(topk_ids.shape)}")
    T, K = x.shape
    topk = topk_ids.shape[1]
    if (x.dtype != torch.bfloat16 or (K > 1 and x.stride(1) != 1) or (T > 1 and x.stride(0) < K)
            or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous()):
        raise InvalidInput("tlx.ops.moe_mxfp4_sort_quant expects bf16 x with unit column stride and rows that do not "
                           "overlap, and contiguous int32 topk_ids")
    for name, value in (("num_local_experts", num_local_experts), ("local_expert_start", local_expert_start),
                        ("num_experts", num_experts), ("block_m", block_m)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise InvalidInput(f"tlx.ops.moe_mxfp4_sort_quant expects an int {name}; got {value!r}")
    if not 1 <= num_local_experts <= num_experts or not 0 <= local_expert_start <= num_experts - num_local_experts:
        raise InvalidInput(f"tlx.ops.moe_mxfp4_sort_quant expects local experts within [0, {num_experts}); got start "
                           f"{local_expert_start} and count {num_local_experts}")
    if topk_ids.device != x.device:
        raise InvalidInput("tlx.ops.moe_mxfp4_sort_quant expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("moe_mxfp4_sort_quant", space)
    _check_single_config_space("moe_mxfp4_sort_quant", space_name)
    fn, spec = impl_for("moe_mxfp4_sort_quant", device=x.device)
    check_inputs(spec, dtype=x.dtype, T=T, K=K, topk=topk, E_local=num_local_experts, block_m=block_m)
    check_backward(spec, x)
    _check_enforced("moe_mxfp4_sort_quant", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, topk_ids, local_expert_start, num_local_experts, num_experts, block_m)


def qk_norm_rope_kv_cache(q, k, v, k_cache, v_cache, slot_mapping, *, eps, q_scale=1.0, positions=None,
                          cos_sin_cache=None, rope_bf16=True, slot_remap=None, k_scale=None, v_scale=None,
                          q_out_scale=None, q_out=None, space=None):
    """Attention input preparation in one launch: q/k head RMSNorm, RoPE, the paged FP8 KV cache write and the q cast.
    Forward only.

    Per token ``t``, with ``D`` the head dim:

    - every head of ``q`` and ``k`` gets a weightless RMSNorm in FP32 (``x * rsqrt(mean(x * x) + eps)``), rounded to
      BF16; ``q`` is then multiplied by ``q_scale`` and rounded to BF16 again;
    - with ``positions``, RoPE on interleaved pairs ``(x[2i], x[2i + 1])`` of every head, ``cos``/``sin`` taken from
      row ``positions[t]`` of the FP32 table ``cos_sin_cache (max_position, D)`` (``cos`` in the first ``D / 2``
      columns). ``rope_bf16=True`` rounds ``cos``, ``sin`` and every product and sum to BF16, as rotary-embedding
      kernels that compute in the activation dtype do; ``rope_bf16=False`` computes each output in FP32 and rounds
      once;
    - ``k`` (normed and rotated) and ``v`` are divided by ``k_scale``/``v_scale`` (if given) in FP32, converted to
      ``float8_e4m3fn`` (round to nearest even, saturating at +-448) and written to ``cache[s // page, s % page]``
      with ``s = slot_mapping[t]``, or ``s = slot_remap[slot_mapping[t]]`` with ``slot_remap``. A negative slot, before
      or after the remap, writes nothing;
    - returns ``q`` in BF16, or with ``q_out_scale`` in ``float8_e4m3fn`` as ``clamp(q * rcp(q_out_scale), -448,
      448)`` rounded to nearest even, ``rcp`` being the hardware reciprocal.

    Shapes: ``q (T, HQ * D)``, ``k`` and ``v (T, HK * D)`` BF16 with unit column stride and any row stride (column
    slices of a fused QKV projection work); ``k_cache`` and ``v_cache (num_blocks, page, HK, D)`` ``float8_e4m3fn``,
    contiguous within a block and with one block stride: a token-major pool, so a flat ``(num_slots, HK * D)`` pool
    (any slot stride) is passed as ``view(-1, 1, HK, D)``; ``slot_mapping (T,)``, ``positions (T,)`` and ``slot_remap``
    int32 or int64; ``k_scale``, ``v_scale`` and ``q_out_scale`` one-element FP32 tensors. ``HQ``, ``HK`` and ``D`` are
    powers of two with ``16 <= D <= 256`` and ``HQ * D``, ``HK * D`` at most 4096. Slots are not range checked; nothing
    is read on the host, so the call is graph-capturable. Every token is computed alike, so a token's results do not
    depend on the batch. Only ``space="heuristic"`` is provided.
    """
    import torch

    tensors = dict(q=q, k=k, v=v, k_cache=k_cache, v_cache=v_cache, slot_mapping=slot_mapping)
    if not all(isinstance(t, torch.Tensor) for t in tensors.values()):
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects tensors q, k, v, k_cache, v_cache and slot_mapping")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects k_cache and v_cache of one shape (num_blocks, page, "
                           f"HK, D); got {tuple(k_cache.shape)} and {tuple(v_cache.shape)}")
    _, page, HK, D = k_cache.shape
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or D == 0 or q.shape[1] % D or k.shape != (q.shape[0], HK * D) or (
            v.shape != k.shape) or slot_mapping.shape != (q.shape[0], ):
        raise InvalidInput(
            "tlx.ops.qk_norm_rope_kv_cache expects q (T, HQ * D), k and v (T, HK * D) and "
            f"slot_mapping (T,) for caches of {HK} heads of {D}; got {tuple(q.shape)}, {tuple(k.shape)}, "
            f"{tuple(v.shape)} and {tuple(slot_mapping.shape)}")
    T, HQ = q.shape[0], q.shape[1] // D
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dtype != torch.bfloat16 or (t.shape[1] > 1 and t.stride(1) != 1) or (T > 1 and t.stride(0) < t.shape[1]):
            raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects {name} in bfloat16 with unit column stride and "
                               "rows that do not overlap")
    for name, t in (("k_cache", k_cache), ("v_cache", v_cache)):
        if t.dtype != torch.float8_e4m3fn or t.stride()[1:] != (HK * D, D, 1) or t.stride(0) < page * HK * D:
            raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects {name} in float8_e4m3fn, contiguous within a "
                               "block")
    if v_cache.stride(0) != k_cache.stride(0):
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects k_cache and v_cache with one block stride")
    index_dtypes = (torch.int32, torch.int64)
    if slot_mapping.dtype not in index_dtypes or (T > 1 and slot_mapping.stride(0) != 1):
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects a contiguous int32/int64 slot_mapping")
    if slot_remap is not None:
        if (not isinstance(slot_remap, torch.Tensor) or slot_remap.ndim != 1 or slot_remap.dtype not in index_dtypes
                or (slot_remap.numel() > 1 and slot_remap.stride(0) != 1)):
            raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects slot_remap as a contiguous 1-D int32/int64 "
                               "tensor")
        tensors["slot_remap"] = slot_remap
    if (positions is None) != (cos_sin_cache is None):
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects positions and cos_sin_cache together")
    if positions is not None:
        if (not isinstance(positions, torch.Tensor) or positions.shape != (T, ) or positions.dtype not in index_dtypes
                or (T > 1 and positions.stride(0) != 1)):
            raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects positions as a contiguous int32/int64 ({T},) "
                               "tensor")
        if (not isinstance(cos_sin_cache, torch.Tensor) or cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != D
                or cos_sin_cache.dtype != torch.float32 or cos_sin_cache.stride(1) != 1):
            raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects cos_sin_cache as an fp32 (max_position, {D}) "
                               "tensor with unit column stride")
        tensors.update(positions=positions, cos_sin_cache=cos_sin_cache)
    if (k_scale is None) != (v_scale is None):
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects k_scale and v_scale together")
    for name, t in (("k_scale", k_scale), ("v_scale", v_scale), ("q_out_scale", q_out_scale)):
        if t is not None:
            if not isinstance(t, torch.Tensor) or t.numel() != 1 or t.dtype != torch.float32:
                raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects {name} as a one-element fp32 tensor")
            tensors[name] = t
    for name, value in (("eps", eps), ("q_scale", q_scale)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects a Python number for {name}; got {value!r}")
    if q_out is not None:
        dtype = torch.float8_e4m3fn if q_out_scale is not None else torch.bfloat16
        if (not isinstance(q_out, torch.Tensor) or q_out.shape != (T, HQ * D) or q_out.dtype != dtype
                or not q_out.is_contiguous()):
            raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache expects q_out as a contiguous {dtype} ({T}, {HQ * D}) "
                               "tensor")
        tensors["q_out"] = q_out
    if not torch.compiler.is_compiling():  # overlap checks do not trace
        for out_name in ("k_cache", "v_cache", "q_out"):
            for name, t in tensors.items():
                if out_name in tensors and name != out_name and torch._C._overlaps(tensors[out_name], t):
                    raise InvalidInput(f"tlx.ops.qk_norm_rope_kv_cache {out_name} must not alias {name}")
    if any(t.device != q.device for t in tensors.values()):
        raise InvalidInput("tlx.ops.qk_norm_rope_kv_cache expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("qk_norm_rope_kv_cache", space)
    _check_single_config_space("qk_norm_rope_kv_cache", space_name)
    fn, spec = impl_for("qk_norm_rope_kv_cache", device=q.device)
    check_inputs(spec, dtype=q.dtype, HQ=HQ, HK=HK, D=D)
    check_backward(spec, *tensors.values())
    _check_enforced("qk_norm_rope_kv_cache", spec, invariance)
    with torch.cuda.device(q.device):
        return fn(q, k, v, k_cache, v_cache, slot_mapping, eps, q_scale, positions, cos_sin_cache, rope_bf16,
                  slot_remap, k_scale, v_scale, q_out_scale, q_out)


def qk_norm_rope(qkv, *, num_q_heads, num_kv_heads, head_dim, eps, q_scale=1.0, positions=None, cos_sin_cache=None,
                 gate=False, split_seq_len=None, fp64_rstd=False, space=None):
    """Attention input preparation for training, from a fused projection: q/k head RMSNorm, the query scale and RoPE.
    Differentiable.

    ``qkv (T, (HQ + 2 * HK + G) * D)`` holds per token the ``HQ`` query heads, ``HK`` key heads, ``HK`` value heads
    and, with ``gate``, ``G = HQ`` gate heads of ``D`` elements. For every head of q and k, in FP32:

    - a weightless RMSNorm ``x * rstd`` with ``rstd = rsqrt(sum(x * x) / D + eps)``, rounded to BF16. The sum is FP32
      in the order of a Triton row reduction with 8 elements per thread (``fp64_rstd=True``: the FP32 sum, then the
      mean, ``rstd`` and ``x * rstd`` in FP64);
    - q only: times ``q_scale``, rounded to BF16;
    - with ``cos_sin_cache``: RoPE on the interleaved pairs ``(x[2i], x[2i + 1])``,
      ``(fma(x0, c, -(x1 * s)), fma(x0, s, x1 * c))`` with ``c``/``s`` from row ``positions[t]`` of the FP32 table
      ``cos_sin_cache (max_position, D)`` (``cos`` in the first ``D / 2`` columns), rounded to BF16 once.

    These are the rounding points and reductions of the unfused chain of Triton RMSNorm, ``* q_scale`` and RoPE
    kernels; built with the same Triton, the forward and backward reproduce that chain bit for bit.

    Returns ``(q, k, v, g)``: ``q (T, HQ * D)``, ``k`` and ``v (T, HK * D)`` contiguous BF16, and ``g``, the gate
    columns of ``qkv`` as a view (``None`` without ``gate``). With ``split_seq_len=S``, ``qkv`` holds sequences of ``S``
    tokens and ``q`` is the pair of their halves ``(T / 2, HQ * D)``, the first ``S / 2`` tokens of every sequence and
    the last ``S / 2``, the layout context-parallel attention takes. The backward returns the gradient of the whole
    projection, gate columns included, in one launch.

    ``qkv`` BF16 with unit column stride and any row stride; ``positions (T,)`` int32/int64 with values in
    ``[0, max_position)`` (not checked: that would read them on the host); ``D`` a power of two in [16, 128]; ``S`` a
    multiple of 64 that divides ``T``. Nothing is read on the host, so the call is graph-capturable; the results are
    deterministic and a token's results do not depend on the batch. Only ``space="heuristic"`` is provided.

    The unfused training kernels add the FP32 sum of squares into FP64 on GB200 and stay in FP32 on GB300: pass
    ``fp64_rstd=True`` to reproduce them on GB200.

    Under ``torch.compile`` the op is not registered as a custom op: the catalog lookup is a graph break and the op runs
    eagerly there, with the same bits as in eager mode.
    """
    import torch

    if not isinstance(qkv, torch.Tensor):
        raise InvalidInput("tlx.ops.qk_norm_rope expects a tensor qkv")
    for name, value in (("num_q_heads", num_q_heads), ("num_kv_heads", num_kv_heads), ("head_dim", head_dim)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise InvalidInput(f"tlx.ops.qk_norm_rope expects a positive int {name}; got {value!r}")
    HQ, HK, D = num_q_heads, num_kv_heads, head_dim
    width = (HQ + 2 * HK + (HQ if gate else 0)) * D
    if qkv.ndim != 2 or qkv.shape[1] != width or qkv.dtype != torch.bfloat16 or qkv.stride(1) != 1 or (
            qkv.shape[0] > 1 and qkv.stride(0) < width):
        raise InvalidInput(f"tlx.ops.qk_norm_rope expects qkv as a bfloat16 (T, {width}) tensor with unit column "
                           f"stride and rows that do not overlap; got {tuple(qkv.shape)} {qkv.dtype}")
    T = qkv.shape[0]
    tensors = dict(qkv=qkv)
    if (positions is None) != (cos_sin_cache is None):
        raise InvalidInput("tlx.ops.qk_norm_rope expects positions and cos_sin_cache together")
    if positions is not None:
        if (not isinstance(positions, torch.Tensor) or positions.shape != (T, )
                or positions.dtype not in (torch.int32, torch.int64) or (T > 1 and positions.stride(0) != 1)):
            raise InvalidInput(f"tlx.ops.qk_norm_rope expects positions as a contiguous int32/int64 ({T},) tensor")
        if (not isinstance(cos_sin_cache, torch.Tensor) or cos_sin_cache.ndim != 2 or cos_sin_cache.shape[1] != D
                or cos_sin_cache.dtype != torch.float32 or cos_sin_cache.stride(1) != 1):
            raise InvalidInput(f"tlx.ops.qk_norm_rope expects cos_sin_cache as an fp32 (max_position, {D}) tensor "
                               "with unit column stride")
        if cos_sin_cache.requires_grad:
            raise InvalidInput("tlx.ops.qk_norm_rope does not differentiate cos_sin_cache")
        tensors.update(positions=positions, cos_sin_cache=cos_sin_cache)
    for name, value in (("eps", eps), ("q_scale", q_scale)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidInput(f"tlx.ops.qk_norm_rope expects a Python number for {name}; got {value!r}")
    if split_seq_len is not None and (isinstance(split_seq_len, bool) or not isinstance(split_seq_len, int)
                                      or split_seq_len <= 0 or split_seq_len % 64 or T % split_seq_len):
        raise InvalidInput(f"tlx.ops.qk_norm_rope expects split_seq_len as a positive multiple of 64 that divides "
                           f"the {T} tokens; got {split_seq_len!r}")
    if any(t.device != qkv.device for t in tensors.values()):
        raise InvalidInput("tlx.ops.qk_norm_rope expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("qk_norm_rope", space)
    _check_single_config_space("qk_norm_rope", space_name)
    fn, spec = impl_for("qk_norm_rope", device=qkv.device)
    check_inputs(spec, dtype=qkv.dtype, HQ=HQ, HK=HK, D=D)
    check_backward(spec, *tensors.values())
    _check_enforced("qk_norm_rope", spec, invariance)
    with torch.cuda.device(qkv.device):
        q, q_second, k, v, g = fn(qkv, HQ, HK, D, bool(gate), eps, q_scale, positions, cos_sin_cache, split_seq_len,
                                  bool(fp64_rstd))
    return (q, q_second) if split_seq_len is not None else q, k, v, g


def rmsnorm_gate(x, gate, *, head_dim=64, eps=1e-6, out=None, space=None):
    """Per-head RMSNorm without a weight, times a sigmoid gate. Forward only.

    For each token and each ``head_dim``-element head of ``x``, in FP32:
    ``out = bf16(x * rstd * sigmoid(gate))`` with ``rstd = 1 / sqrt(sum(x * x) / head_dim + eps)``. The sum adds
    adjacent element pairs and then folds the pair sums in halves (pair ``i`` plus pair ``i + 16``, then ``+ 8``,
    ``+ 4``, ``+ 2``, ``+ 1``), the order of a plain Triton kernel with 32 two-element lanes per head, so the result
    is bitwise that kernel's. A row's result does not depend on the batch.

    Shapes: ``x`` and ``gate`` BF16 ``(T, H * head_dim)``, each with a contiguous last dimension and any row stride
    (``gate`` can be a column slice of a wider projection output). ``head_dim`` must be 64 and ``H`` a multiple of 8.
    Returns a BF16 ``(T, H * head_dim)`` tensor; ``out`` (contiguous last dimension, any row stride, not overlapping
    the inputs) is filled and returned when passed. Only ``space="heuristic"`` is provided.
    """
    import torch

    if not isinstance(x, torch.Tensor) or not isinstance(gate, torch.Tensor):
        raise InvalidInput("tlx.ops.rmsnorm_gate expects tensor x and gate")
    if (x.ndim != 2 or gate.shape != x.shape or x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16
            or x.stride(1) != 1 or gate.stride(1) != 1):
        raise InvalidInput("tlx.ops.rmsnorm_gate expects BF16 x and gate of one (T, N) shape with contiguous rows; "
                           f"got {tuple(x.shape)} {x.dtype} and {tuple(gate.shape)} {gate.dtype}")
    T, N = x.shape
    if not isinstance(head_dim, int) or head_dim <= 0 or N % head_dim:
        raise InvalidInput(f"tlx.ops.rmsnorm_gate expects head_dim to divide the row width {N}; got {head_dim!r}")
    if not 0 < eps < math.inf:
        raise InvalidInput(f"tlx.ops.rmsnorm_gate expects a positive finite eps; got {eps!r}")
    outputs = []
    if out is not None:
        if (not isinstance(out, torch.Tensor) or out.shape != (T, N) or out.dtype != torch.bfloat16
                or out.stride(1) != 1):
            raise InvalidInput(f"tlx.ops.rmsnorm_gate expects a BF16 out of shape ({T}, {N}) with contiguous rows")
        if any(torch._C._overlaps(out, t) for t in (x, gate)):
            raise InvalidInput("tlx.ops.rmsnorm_gate out must not alias x or gate")
        outputs.append(out)
    if any(t.device != x.device for t in (gate, *outputs)):
        raise InvalidInput("tlx.ops.rmsnorm_gate expects all tensors on one device")

    space_name, invariance = _normalize_space_arg("rmsnorm_gate", space)
    _check_single_config_space("rmsnorm_gate", space_name)
    fn, spec = impl_for("rmsnorm_gate", device=x.device)
    check_inputs(spec, dtype=x.dtype, head_dim=head_dim, H=N // head_dim)
    check_backward(spec, x, gate, *outputs)
    _check_enforced("rmsnorm_gate", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, gate, float(eps), out)


def addmm(input, a, b, *, out=None, space=None):
    """Fused ``input + a @ b`` for two-dimensional fp16/bf16 matrices.

    ``input`` may be ``(N,)`` or two-dimensional and broadcastable to the
    ``(M, N)`` result. Matrix and input scale factors are both one. This op is
    currently forward-only.

    `space=None` uses the implementation's default: "full" on sm90, otherwise
    "heuristic". ``space=`` also accepts a ``Space``; its invariance request is
    validated but not enforced yet.
    """
    space_name, invariance = _normalize_space_arg("addmm", space)
    fn, spec = impl_for("addmm", device=a.device)
    if space_name is None:
        space_name = spec.default_space
    if space_name not in ("heuristic", "full", "smoke", "heuristic_2cta"):
        raise InvalidInput(f"tlx.ops.addmm does not provide space={space_name!r}")
    check_inputs(spec, dtype=a.dtype)
    check_backward(spec, input, a, b)
    _check_enforced("addmm", spec, invariance)
    return fn(input, a, b, out=out, space=space_name)


def addmm_mul_add(bias, a, b, x0, res=None, *, out=None, space="heuristic"):
    """Fused ``x0 * (bias + a @ b) + res`` (``res`` defaults to ``x0``).

    The cross layer of a low-rank DCN: ``a`` is ``(M, K)``, ``b`` is
    ``(K, N)`` (``linear.weight.t()`` for an ``nn.Linear``), ``bias`` is
    ``(N,)`` or ``None``, and ``x0``, ``res`` and ``out`` are ``(M, N)``.
    ``out`` may alias ``x0`` or ``res``. The linear output is rounded to the
    input dtype before the mul/add, as in the unfused sequence. fp16/bf16,
    forward-only.
    """
    space_name, invariance = _normalize_space_arg("addmm_mul_add", space)
    if space_name not in ("heuristic", "full"):
        raise InvalidInput(f"tlx.ops.addmm_mul_add does not provide space={space_name!r}")
    fn, spec = impl_for("addmm_mul_add", device=a.device)
    check_inputs(spec, dtype=a.dtype)
    check_backward(spec, bias, a, b, x0, res)
    _check_enforced("addmm_mul_add", spec, invariance)
    return fn(bias, a, b, x0, res, out=out, space=space_name)


def addmm_mul_add_launch(bias, a, b, x0, res=None, *, out):
    """The heuristic launch of ``addmm_mul_add`` as ``(kernel, grid, args, kwargs)``.

    For callers that must launch the Triton kernel themselves, e.g. a
    ``torch.library.triton_op`` that runs ``wrap_triton(kernel)[grid](*args,
    **kwargs)`` so that AOTInductor compiles it into the exported artifact.
    Same operands and result as ``addmm_mul_add(..., out=out)``; ``out`` is
    required. Works on fake tensors with a symbolic M.
    """
    fn, spec = impl_for("addmm_mul_add_launch", device=a.device)
    check_inputs(spec, dtype=a.dtype)
    check_backward(spec, bias, a, b, x0, res)
    return fn(bias, a, b, x0, res, out=out)


def _flash_attn_dispatch(q, k, v, *, space, target=None):
    """``flash_attn`` validation and dispatch, shared by the op and its launch plan."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise InvalidInput("tlx.ops.flash_attn expects rank-4 Q/K/V tensors")
    _check_explicit_target(target, (q, k, v))
    space_name, invariance = _normalize_space_arg("flash_attn", space)
    fn, spec = impl_for("flash_attn", device=q.device) if target is None else impl_for("flash_attn", target=target)
    if space_name is None:
        space_name = spec.default_space
    if space_name not in ("full", "smoke", spec.default_space):
        raise InvalidInput(f"tlx.ops.flash_attn does not provide space={space_name!r}")
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1], KEY_DIM=k.shape[-1], VALUE_DIM=v.shape[-1])
    if spec.arch == "sm100" and q.shape[-1] == 192 and not (q.shape == k.shape and q.shape[:-1] == v.shape[:-1]
                                                            and q.dtype == k.dtype == v.dtype
                                                            and q.device == k.device == v.device):
        raise InvalidInput("sm100 mixed-width flash_attn requires matching B/H/S, dtype and device")
    check_backward(spec, q, k, v)
    _check_enforced("flash_attn", spec, invariance)
    return fn, spec, space_name


def flash_attn(q, k, v, causal=False, sm_scale=None, *, space=None):
    """Fused BHSD attention with architecture-specific dtype and shape support.

    gfx1250 supports noncausal D128 FP16/BF16 inference, including cross attention.
    sm80 supports D64/D128 FP16/BF16 inference, causal or not; noncausal calls may
    use a KV length different from the query length.
    On both, the default space is "heuristic"; "smoke" selects the same configuration.
    sm90, sm100, and gfx950 support backward and retain the "full" default.
    `sm_scale` defaults to `HEAD_DIM ** -0.5`.
    """
    fn, _, space_name = _flash_attn_dispatch(q, k, v, space=space)
    # Triton's launcher uses the process' current device rather than deriving it
    # from pointer arguments. Keep compilation and launch on the input device;
    # the context manager restores the caller's current device afterwards.
    import torch
    with torch.cuda.device(q.device):
        return fn(q, k, v, causal, sm_scale, space=space_name)


def _flash_attn_launch_plan(q, k, v, causal=False, sm_scale=None, *, target, space=None):
    """The ``LaunchPlan`` for ``flash_attn`` on an explicit target; CPU tensors."""
    _, spec, space_name = _flash_attn_dispatch(q, k, v, space=space, target=target)
    return _launch_plan_impl(spec)(q, k, v, causal, sm_scale, space=space_name, target=target)


def prepare_flash_attn_varlen_backward(cu_seqlens_q, cu_seqlens_k, *, space=None):
    """Prepare reusable packed-attention backward metadata from int32 offsets.

    The two rank-1 CUDA tensors must describe the same nonempty batch. Their
    offsets must start at zero and be strictly increasing; empty sequences
    are unsupported. Preparation copies offsets into plan-owned storage and
    synchronizes to validate them and determine compact workspace sizes.
    Call this once outside CUDA graph capture, then reuse the returned plan.

    Prepare and consume the plan on the same CUDA stream. Treat every tensor
    owned by the plan as immutable; the caller's original offsets may be
    modified after preparation. The plan also enables eligible compact dS
    backward implementations without repeating host synchronization.
    ``space=`` takes no search space today; a ``Space`` is accepted only to
    carry a ``BitwiseInvarianceSpec``, which is validated but not enforced yet.
    """
    import torch

    for name, offsets in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if not isinstance(offsets, torch.Tensor) or offsets.ndim != 1 or offsets.numel() < 2:
            raise InvalidInput(f"{name} must be a rank-1 tensor with at least two elements")
        if offsets.dtype is not torch.int32:
            raise InvalidInput(f"{name} must have dtype torch.int32")
    if cu_seqlens_q.device != cu_seqlens_k.device:
        raise InvalidInput("cu_seqlens_q and cu_seqlens_k must be on the same device")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise InvalidInput("cu_seqlens_q and cu_seqlens_k must describe the same batch")
    space_name, invariance = _normalize_space_arg("prepare_flash_attn_varlen_backward", space)
    _check_single_config_space("prepare_flash_attn_varlen_backward", space_name)
    fn, spec = impl_for("prepare_flash_attn_varlen_backward", device=cu_seqlens_q.device)
    check_inputs(spec, dtype=cu_seqlens_q.dtype)
    _check_enforced("prepare_flash_attn_varlen_backward", spec, invariance)
    with torch.cuda.device(cu_seqlens_q.device):
        if torch.cuda.is_current_stream_capturing():
            raise InvalidInput("prepare_flash_attn_varlen_backward must run outside CUDA graph capture")
        try:
            return fn(cu_seqlens_q, cu_seqlens_k)
        except (TypeError, ValueError) as error:
            raise InvalidInput(f"tlx.ops.prepare_flash_attn_varlen_backward: {error}") from error


def flash_attn_varlen_backward(q, k, v, o, do, lse, plan, sm_scale=None, causal=False, *, dq_atomic_fp32=True,
                               space=None):
    """Return explicit first-order dQ/dK/dV for packed BF16 D128 attention.

    Q/K/V use ``(tokens, heads, head_dim)`` order. Supply the existing forward
    output ``o``, its gradient ``do``, and contiguous natural-log softmax LSE
    with shape ``(query_heads, query_tokens)`` and dtype FP32. The forward
    must use the same scale and causal flag, with no dropout or local window.
    ``sm_scale`` defaults to ``head_dim ** -0.5``.

    Use a plan returned by :func:`prepare_flash_attn_varlen_backward` on the
    same device and CUDA stream, and do not modify its tensors. Noncausal
    MHA/GQA allows independent Q/KV lengths. Causal attention requires MHA
    with identical Q/KV sequence offsets. Q/K/O/dO must be contiguous. V must
    be contiguous in noncausal mode; causal V may have a larger token stride
    when its head and head-dimension axes remain dense.

    Inputs may require gradients. This call builds no autograd graph and its
    BF16 gradient outputs do not support higher-order differentiation.
    Deterministic algorithms are unsupported. dQ accumulation uses FP32 by
    default; ``dq_atomic_fp32=False`` selects the BF16 accumulation path.
    Eligible eager calls may allocate an optional materialized-dS workspace;
    CUDA graph capture or its allocation OOM uses the existing atomic route.
    """
    import torch

    tensors = (q, k, v, o, do, lse)
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise InvalidInput("flash_attn_varlen_backward expects tensor Q/K/V/O/dO/LSE inputs")
    if any(tensor.ndim != 3 for tensor in (q, k, v, o, do)):
        raise InvalidInput("flash_attn_varlen_backward expects rank-3 packed THD Q/K/V/O/dO tensors")
    if any(tensor.device != q.device for tensor in tensors):
        raise InvalidInput("flash_attn_varlen_backward inputs must be on the same device")
    if torch.are_deterministic_algorithms_enabled():
        raise UnsupportedOp("flash_attn_varlen_backward does not provide deterministic gradients")
    space_name, invariance = _normalize_space_arg("flash_attn_varlen_backward", space)
    _check_single_config_space("flash_attn_varlen_backward", space_name)
    fn, spec = impl_for("flash_attn_varlen_backward", device=q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1])
    _check_enforced("flash_attn_varlen_backward", spec, invariance)
    scale = q.shape[-1]**-0.5 if sm_scale is None else sm_scale
    with torch.cuda.device(q.device), torch.no_grad():
        try:
            return fn(q, k, v, o, do, lse, plan, scale, causal, dq_atomic_fp32=dq_atomic_fp32)
        except (TypeError, ValueError) as error:
            raise InvalidInput(f"tlx.ops.flash_attn_varlen_backward: {error}") from error


def _flash_attn_mxfp8_dispatch(q, k, v, *, space, target=None):
    """``flash_attn_mxfp8`` validation and dispatch, shared by the op and its launch plan."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise InvalidInput("tlx.ops.flash_attn_mxfp8 expects rank-4 Q/K/V tensors")
    if q.shape != k.shape or q.shape != v.shape:
        raise InvalidInput("tlx.ops.flash_attn_mxfp8 expects Q/K/V to have identical shapes; "
                           f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if any(size == 0 for size in q.shape):
        raise InvalidInput("tlx.ops.flash_attn_mxfp8 expects nonempty Q/K/V dimensions")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.device != k.device or q.device != v.device:
        raise InvalidInput("tlx.ops.flash_attn_mxfp8 expects Q/K/V to have the same dtype and device")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise InvalidInput("tlx.ops.flash_attn_mxfp8 expects contiguous Q/K/V tensors")
    _check_explicit_target(target, (q, k, v))
    space_name, invariance = _normalize_space_arg("flash_attn_mxfp8", space)
    if space_name not in ("full", "smoke"):
        raise InvalidInput(f"tlx.ops.flash_attn_mxfp8 does not provide space={space_name!r}")
    fn, spec = (impl_for("flash_attn_mxfp8", device=q.device) if target is None else impl_for(
        "flash_attn_mxfp8", target=target))
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1], N_CTX=q.shape[-2])
    check_backward(spec, q, k, v)
    _check_enforced("flash_attn_mxfp8", spec, invariance)
    return fn, spec, space_name


def flash_attn_mxfp8(q, k, v, causal=False, sm_scale=None, *, space="full", p_expcast=False):
    """Differentiable MXFP8 attention over contiguous BF16 Q/K/V.

    Inputs have identical [batch, heads, sequence, 128] shapes with sequence
    lengths divisible by 256. Blackwell and gfx950 return BF16 gradients;
    gfx1250 is forward only. Backward computes gradients only for inputs with
    ``requires_grad=True``. It skips unrequested gradient outputs and operations
    used only by those gradients, including quantization used only by them.
    All three use 32x32 Q/K blocks. On gfx950, calls
    where autograd records Q, K or V use a training forward with hardware exp2
    that saves separate row maxima and log2 normalization terms, the statistics
    backward recomputes P from. Other calls use the faster inference ping-pong
    kernel (non-causal, and causal at sequence lengths divisible by 512), whose
    approximate exp2 makes its output differ from the training forward by
    about 0.04 relative RMS, less than either differs from BF16 attention.
    gfx1250 quantizes as Blackwell does and, like gfx950's ping-pong kernel,
    computes P with an approximate exp2. See the kernel module for the recipes.
    ``p_expcast=True`` (Blackwell only) encodes the forward probabilities with
    ExpCast-FP8 instead of exp2 (see kernels/flash_attn_mxfp8/sm100.py).
    """
    fn, _, space_name = _flash_attn_mxfp8_dispatch(q, k, v, space=space)
    import torch
    with torch.cuda.device(q.device):
        return fn(q, k, v, causal, sm_scale, space=space_name, p_expcast=p_expcast)


def _flash_attn_mxfp8_launch_plan(q, k, v, causal=False, sm_scale=None, *, target, space="full", p_expcast=False):
    """The ``LaunchPlan`` for ``flash_attn_mxfp8`` on an explicit target; CPU tensors."""
    _, spec, space_name = _flash_attn_mxfp8_dispatch(q, k, v, space=space, target=target)
    return _launch_plan_impl(spec)(q, k, v, causal, sm_scale, space=space_name, p_expcast=p_expcast, target=target)


def flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, sm_scale=None, causal=False, *,
                      window_size=(-1, -1), space=None):
    """Attention over packed ``(tokens, heads, HEAD_DIM)`` fp16/bf16 sequences.

    Sequence ``b`` owns query rows ``cu_seqlens_q[b]:cu_seqlens_q[b + 1]`` and
    key/value rows ``cu_seqlens_k[b]:cu_seqlens_k[b + 1]``; both offset tensors
    are int32 ``(batch + 1,)``. ``max_seqlen_q`` must bound every query length
    (it sizes the grid); ``max_seqlen_k`` must bound every key length on sm100
    (it sizes the backward grid), sizes the KV split on sm80, and is otherwise
    accepted for flash-attn API parity. K/V may have fewer heads than Q (GQA) if
    they divide its head count.
    Causal masking is bottom-right aligned: query ``i`` sees keys
    ``j <= i + k_len - q_len``, and a query row that sees no key returns zeros.
    ``window_size=(left, right)`` (sm100 and sm80 only) further limits query ``i`` to keys
    ``i + k_len - q_len - left <= j <= i + k_len - q_len + right``, as in
    flash-attn; ``-1`` leaves a side unbounded and ``causal`` sets ``right`` to 0.
    sm100 is differentiable; sm90, sm80 and gfx950 are forward-only.
    `sm_scale` defaults to `HEAD_DIM ** -0.5` and must be positive and finite.
    Returns the output only (no log-sum-exp). Output rows not covered by ``cu_seqlens_q`` are left
    uninitialized.
    """
    import torch
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise InvalidInput("tlx.ops.flash_attn_varlen expects rank-3 (tokens, heads, head_dim) Q/K/V tensors")
    if k.shape != v.shape or q.shape[2] != k.shape[2] or q.shape[1] % k.shape[1] != 0:
        raise InvalidInput("tlx.ops.flash_attn_varlen expects K/V of identical shape, Q's head dim, and a head count "
                           f"dividing Q's; got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise InvalidInput("tlx.ops.flash_attn_varlen expects Q/K/V to have the same dtype")
    if q.stride(2) != 1 or k.stride(2) != 1 or v.stride(2) != 1:
        raise InvalidInput("tlx.ops.flash_attn_varlen expects unit-stride head dims")
    if (cu_seqlens_q.ndim != 1 or cu_seqlens_q.shape != cu_seqlens_k.shape or cu_seqlens_q.shape[0] < 1
            or cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32):
        raise InvalidInput("tlx.ops.flash_attn_varlen expects int32 (batch + 1,) cu_seqlens_q and cu_seqlens_k")
    if any(t.device != q.device for t in (k, v, cu_seqlens_q, cu_seqlens_k)):
        raise InvalidInput("tlx.ops.flash_attn_varlen expects all tensors on one device")
    space_name, invariance = _normalize_space_arg("flash_attn_varlen", space)
    _check_single_config_space("flash_attn_varlen", space_name)
    if sm_scale is not None and not 0 < sm_scale < math.inf:
        raise InvalidInput(f"tlx.ops.flash_attn_varlen expects a positive finite sm_scale; got {sm_scale!r}")
    window_size = tuple(int(w) for w in window_size)
    if len(window_size) != 2 or min(window_size) < -1:
        raise InvalidInput(f"tlx.ops.flash_attn_varlen expects window_size=(left, right) with -1 for unbounded; "
                           f"got {window_size!r}")
    fn, spec = _flash_attn_varlen_impl_for_device(q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[2])
    check_backward(spec, q, k, v)
    _check_enforced("flash_attn_varlen", spec, invariance)
    # Entering torch.cuda.device costs microseconds per call; skip it when q is already on the current device.
    on_current = q.device.index == torch.cuda.current_device()
    with contextlib.nullcontext() if on_current else torch.cuda.device(q.device):
        if spec.supports_window:
            return fn(q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), sm_scale, bool(causal),
                      max_seqlen_k=int(max_seqlen_k), window_size=window_size)
        if window_size != (-1, -1):
            raise UnsupportedOp(f"tlx.ops.flash_attn_varlen does not support window_size on {spec.arch}")
        return fn(q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), sm_scale, bool(causal))


def flash_attn_varlen_mxfp8(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, sm_scale=None,
                            causal=False, *, fast_exp=None, space=None):
    """Forward-only packed MXFP8 attention using the gfx950 4-wave kernel.

    Q/K/V are contiguous BF16 ``(tokens, 4, 128)`` tensors. Sequence ``b`` owns
    query rows ``cu_seqlens_q[b]:cu_seqlens_q[b + 1]`` and key/value rows
    ``cu_seqlens_k[b]:cu_seqlens_k[b + 1]``; both offset tensors are contiguous
    int32 ``(batch + 1,)``. This op is noncausal and requires MHA with exactly
    four heads. ``max_seqlen_q`` and ``max_seqlen_k`` are accepted for API
    parity. ``sm_scale`` defaults to ``128**-0.5`` and ``fast_exp`` selects the
    approximate exponentiation path; by default it is used when the sequences
    average at least 4096 keys. In-place changes to the offset tensors are
    picked up when PyTorch records them; writes through ``.data`` are not.
    Returns the BF16 output only (no log-sum-exp); query rows of a sequence
    with no keys are zero.
    """
    import torch

    if causal:
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 is noncausal")
    if any(t.ndim != 3 for t in (q, k, v)):
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 expects rank-3 Q/K/V tensors")
    if k.shape != v.shape or any(t.shape[1:] != (4, 128) for t in (q, k, v)):
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 expects Q/K/V shape (tokens, 4, 128)")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (q, k, v)):
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 expects contiguous BF16 Q/K/V")
    if (cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1 or cu_seqlens_q.shape != cu_seqlens_k.shape
            or cu_seqlens_q.numel() < 2 or cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32
            or not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous()):
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 expects contiguous int32 sequence offsets")
    if any(t.device != q.device for t in (k, v, cu_seqlens_q, cu_seqlens_k)):
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 expects all tensors on one device")
    if sm_scale is not None and not 0 < sm_scale < math.inf:
        raise InvalidInput("tlx.ops.flash_attn_varlen_mxfp8 expects a positive finite sm_scale")
    space_name, invariance = _normalize_space_arg("flash_attn_varlen_mxfp8", space)
    _check_single_config_space("flash_attn_varlen_mxfp8", space_name)
    fn, spec = impl_for("flash_attn_varlen_mxfp8", device=q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[2], HEADS=q.shape[1])
    check_backward(spec, q, k, v)
    _check_enforced("flash_attn_varlen_mxfp8", spec, invariance)
    scale = 128**-0.5 if sm_scale is None else sm_scale
    with torch.cuda.device(q.device):
        return fn(q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), int(max_seqlen_k), scale, fast_exp=fast_exp)


def window_attn_varlen(q, k, v, cu_seqlens, window_size, sm_scale=None, *, space=None):
    """Forward-only sliding-window self-attention over packed ``(tokens, heads, HEAD_DIM)`` fp16/bf16 sequences.

    Sequence ``b`` owns rows ``cu_seqlens[b]:cu_seqlens[b + 1]`` of Q, K and V (int32, ``(batch + 1,)``, starting at 0
    and ending at ``tokens``; empty sequences are allowed). With ``window_size=(left, right)``, row ``i`` attends the
    keys ``i - left .. i + right`` of its own sequence, both ends inclusive: FlashAttention's ``window_size`` for
    self-attention, without causal masking. K/V may have fewer heads than Q (GQA) if they divide its head count.
    ``sm_scale`` defaults to ``HEAD_DIM ** -0.5`` and must be positive and finite, with ``sm_scale * log2(e)`` finite
    in float32 (the kernel works in base 2); a scale whose ``sm_scale * log2(e)`` is below the smallest normal float32
    is treated as 0, which gives the visible keys equal weight.
    Supported: ``HEAD_DIM`` in (64, 128), ``0 <= left``, ``0 <= right``, ``left + right <= 256``. Returns the output
    only (no log-sum-exp).
    """
    import torch
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise InvalidInput("tlx.ops.window_attn_varlen expects rank-3 (tokens, heads, head_dim) Q/K/V tensors")
    if (k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or k.shape[1] < 1
            or q.shape[1] % k.shape[1] != 0):
        raise InvalidInput("tlx.ops.window_attn_varlen expects K/V of identical shape, Q's tokens and head dim, and a "
                           f"head count dividing Q's; got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise InvalidInput("tlx.ops.window_attn_varlen expects Q/K/V to have the same dtype")
    if q.stride(2) != 1 or k.stride(2) != 1 or v.stride(2) != 1:
        raise InvalidInput("tlx.ops.window_attn_varlen expects unit-stride head dims")
    if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2 or cu_seqlens.dtype != torch.int32:
        raise InvalidInput("tlx.ops.window_attn_varlen expects int32 (batch + 1,) cu_seqlens with batch >= 1")
    if any(t.device != q.device for t in (k, v, cu_seqlens)):
        raise InvalidInput("tlx.ops.window_attn_varlen expects all tensors on one device")
    if (not isinstance(window_size, (tuple, list)) or len(window_size) != 2
            or any(type(w) is not int or w < 0 for w in window_size) or sum(window_size) > 256):
        raise InvalidInput("tlx.ops.window_attn_varlen expects window_size=(left, right) with non-negative ints and "
                           f"left + right <= 256; got {window_size!r}")
    if sm_scale is not None and not 0 < sm_scale < math.inf:
        raise InvalidInput(f"tlx.ops.window_attn_varlen expects a positive finite sm_scale; got {sm_scale!r}")
    if sm_scale is not None and sm_scale * math.log2(math.e) > 3.4028234663852886e38:
        raise InvalidInput(
            f"tlx.ops.window_attn_varlen: sm_scale * log2(e) overflows float32; got sm_scale={sm_scale!r}")
    space_name, invariance = _normalize_space_arg("window_attn_varlen", space)
    _check_single_config_space("window_attn_varlen", space_name)
    fn, spec = impl_for("window_attn_varlen", device=q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[2])
    check_backward(spec, q, k, v)
    _check_enforced("window_attn_varlen", spec, invariance)
    with torch.cuda.device(q.device):
        return fn(q, k, v, cu_seqlens, tuple(window_size), sm_scale)


def flash_attn_window(q, k, v, window=0, sm_scale=None, *, out=None, space=None):
    """Causal self-attention with an optional sliding window and native GQA, forward only.

    Q is ``(B, HQ, T, HEAD_DIM)`` and K/V are ``(B, HK, T, HEAD_DIM)``, or all three without the batch dim. ``HK``
    divides ``HQ``; query head ``h`` uses KV head ``h // (HQ // HK)``, so callers never expand K/V. Query ``i`` sees
    keys ``max(0, i - window + 1) .. i``; ``window=0`` is global. ``sm_scale`` defaults to ``HEAD_DIM ** -0.5``.

    Q, K and V may be views with a unit-stride head dimension. ``out`` must match Q's shape, have disjoint
    strided blocks with a unit-stride head dimension, and not alias any input. Supported on gfx950: BF16,
    ``HEAD_DIM`` 128, ``HQ // HK <= 128``.
    """
    import torch

    op = "tlx.ops.flash_attn_window"
    if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
        raise InvalidInput(f"{op} expects Q/K/V of rank 3 (heads, tokens, head_dim) or 4 (batch first)")
    if (k.shape != v.shape or q.shape[:-3] != k.shape[:-3] or q.shape[-2:] != k.shape[-2:] or k.shape[-3] < 1
            or q.shape[-3] % k.shape[-3] != 0):
        raise InvalidInput(f"{op} expects K/V of one shape with Q's batch, tokens and head dim, and a head count that "
                           f"divides Q's; got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise InvalidInput(f"{op} expects Q/K/V to have the same dtype")
    if k.device != q.device or v.device != q.device:
        raise InvalidInput(f"{op} expects Q/K/V on one device")
    if type(window) is not int or window < 0:
        raise InvalidInput(f"{op} expects a non-negative int window; got {window!r}")
    if sm_scale is not None and not 0 < sm_scale < math.inf:
        raise InvalidInput(f"{op} expects a positive finite sm_scale; got {sm_scale!r}")
    if out is not None:
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
            raise InvalidInput(f"{op} expects out with Q's shape, dtype and device")
        if any(torch._C._overlaps(out, t) for t in (q, k, v)):
            raise InvalidInput(f"{op} expects an out that does not alias an input")
        # A nonzero stride can still overlap. Allow gaps and permutations of whole blocks.
        span = 1
        for stride, size in sorted(zip(out.stride(), out.shape)):
            if size > 1 and out.numel():
                if stride < span:
                    raise InvalidInput(f"{op} expects disjoint output blocks")
                span += (size - 1) * stride
    if any(t.stride(-1) != 1 for t in (q, k, v) + (() if out is None else (out, ))):
        raise InvalidInput(f"{op} expects unit-stride head dims")
    space_name, invariance = _normalize_space_arg("flash_attn_window", space)
    _check_single_config_space("flash_attn_window", space_name)
    fn, spec = impl_for("flash_attn_window", device=q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1], GROUP=q.shape[-3] // k.shape[-3])
    check_backward(spec, q, k, v, *(() if out is None else (out, )))
    _check_enforced("flash_attn_window", spec, invariance)
    with torch.cuda.device(q.device):
        return fn(q, k, v, window, sm_scale, out)


def _check_lora(name, proj, d_model, out_features):
    """Check a low-rank projection ``(down, norm, up)``: ``(rank, d_model)``, ``(rank,)``, ``(out_features, rank)``."""
    if not isinstance(proj, (tuple, list)) or len(proj) != 3:
        raise InvalidInput(f"tlx.ops.mla_window_attn expects {name}=(down, norm, up)")
    down, norm, up = proj
    rank = down.shape[0] if down.ndim == 2 else -1
    if (down.shape != (rank, d_model) or norm.shape != (rank, ) or up.shape != (out_features, rank)
            or rank not in (16, 32, 64, 128)):
        raise InvalidInput(f"tlx.ops.mla_window_attn expects {name} weights of shapes (rank, {d_model}), (rank,) "
                           f"and ({out_features}, rank) with rank in (16, 32, 64, 128); got "
                           f"{[tuple(t.shape) for t in proj]}")


def mla_window_attn(x, cu_seqlens, norm_weight, q_proj, kv_proj, gate_proj, *, num_heads, window_size, norm_eps=1e-6,
                    lora_eps=1e-6, space=None):
    """Gated sliding-window self-attention with low-rank (MLA-style) projections, forward only, fp16.

    ``x`` is ``(tokens, d_model)`` packed sequences; sequence ``b`` owns rows ``cu_seqlens[b]:cu_seqlens[b + 1]``
    (int32, ``(batch + 1,)``, starting at 0 and ending at ``tokens``). Each projection is a tuple
    ``(down, norm, up)`` of ``nn.Linear``/RMS-norm weights, and with ``h = rms_norm(x, norm_weight, norm_eps)``,
    ``lora(p) = rms_norm(h @ p.down.T, p.norm, lora_eps) @ p.up.T``:

    - ``q = lora(q_proj)`` and ``gate = sigmoid(lora(gate_proj))`` have ``d_model`` columns;
    - ``lora(kv_proj)`` has ``2 * d_model`` columns, which hold, for each head in turn, that head's k then v.

    Returns ``x + attention(q, k, v) * gate`` with ``num_heads`` heads of ``d_model // num_heads`` columns, scale
    ``head_dim ** -0.5``, and ``window_size=(left, right)``: query ``i`` sees keys ``i - left .. i + right`` of its own
    sequence. Supported: ``d_model`` in (128, 256), ``head_dim`` in (64, 128), ranks in (16, 32, 64, 128),
    ``0 <= left``, ``0 <= right``, ``left + right <= 32``. The projection weights are read by TMA, so their data must
    start on a 16-byte boundary (fresh allocations and parameters do; a view with an odd element offset does not).
    """
    import torch
    if x.ndim != 2 or norm_weight.shape != (x.shape[1], ):
        raise InvalidInput("tlx.ops.mla_window_attn expects x of shape (tokens, d_model) and norm_weight of "
                           f"shape (d_model,); got {tuple(x.shape)} and {tuple(norm_weight.shape)}")
    d_model = x.shape[1]
    if type(num_heads) is not int or num_heads < 1 or d_model % num_heads != 0:
        raise InvalidInput(f"tlx.ops.mla_window_attn expects num_heads dividing d_model; got {num_heads!r}")
    _check_lora("q_proj", q_proj, d_model, d_model)
    _check_lora("kv_proj", kv_proj, d_model, 2 * d_model)
    _check_lora("gate_proj", gate_proj, d_model, d_model)
    weights = (norm_weight, *q_proj, *kv_proj, *gate_proj)
    if any(t.dtype != x.dtype for t in weights):
        raise InvalidInput("tlx.ops.mla_window_attn expects every weight in x's dtype")
    if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2 or cu_seqlens.dtype != torch.int32:
        raise InvalidInput("tlx.ops.mla_window_attn expects int32 (batch + 1,) cu_seqlens with batch >= 1")
    if any(t.device != x.device for t in (cu_seqlens, *weights)):
        raise InvalidInput("tlx.ops.mla_window_attn expects all tensors on one device")
    if (not isinstance(window_size, (tuple, list)) or len(window_size) != 2
            or any(type(w) is not int or w < 0 for w in window_size) or sum(window_size) > 32):
        raise InvalidInput("tlx.ops.mla_window_attn expects window_size=(left, right) with non-negative ints and "
                           f"left + right <= 32; got {window_size!r}")
    space_name, invariance = _normalize_space_arg("mla_window_attn", space)
    _check_single_config_space("mla_window_attn", space_name)
    fn, spec = impl_for("mla_window_attn", device=x.device)
    check_inputs(spec, dtype=x.dtype, D=d_model, HEAD_DIM=d_model // num_heads,
                 base_ptrs=tuple(p[i].data_ptr() for p in (q_proj, kv_proj, gate_proj) for i in (0, 2)))
    check_backward(spec, x, *weights)
    _check_enforced("mla_window_attn", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, cu_seqlens, norm_weight, tuple(q_proj), tuple(kv_proj), tuple(gate_proj), num_heads,
                  tuple(window_size), float(norm_eps), float(lora_eps))


def linear_rowscale(x, weight, bias=None, row_scale=None, *, space=None):
    """Linear layer with an optional per-row output scale, forward only.

    Returns ``((x @ weight.T + bias) * row_scale[:, None]).to(x.dtype)`` for ``x`` of shape ``(M, K)``, ``weight`` of
    shape ``(N, K)`` (``nn.Linear`` layout), an optional ``bias`` of ``N`` elements in ``x``'s dtype and an optional
    FP32 ``row_scale`` of ``M`` elements, accumulated in FP32 and rounded once. FP16 or BF16, ``K <= 512`` and ``K``,
    ``N`` multiples of 8. The kernel reads ``x`` and ``weight`` through TMA; one that TMA cannot address in place
    (column stride not 1, row stride or base not 16-byte aligned) is copied first. A row's result does not depend on
    ``M`` or on the other rows. The op has one launch configuration, so ``space`` only selects bitwise-invariance
    checking. For ``torch.compile`` and AOTInductor, launch the kernel through :func:`linear_rowscale_launch` from a
    ``torch.library.triton_op``.
    """
    import torch
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[1] != x.shape[1]:
        raise InvalidInput("tlx.ops.linear_rowscale expects x of shape (M, K) and weight of shape (N, K); got "
                           f"{tuple(x.shape)} and {tuple(weight.shape)}")
    M, K = x.shape
    N = weight.shape[0]
    if weight.dtype != x.dtype or (bias is not None and bias.dtype != x.dtype):
        raise InvalidInput("tlx.ops.linear_rowscale expects weight and bias in x's dtype")
    if bias is not None and bias.numel() != N:
        raise InvalidInput(f"tlx.ops.linear_rowscale expects a bias of {N} elements; got {tuple(bias.shape)}")
    if row_scale is not None and (row_scale.numel() != M or row_scale.dtype != torch.float32):
        raise InvalidInput(f"tlx.ops.linear_rowscale expects an FP32 row_scale of {M} elements; got "
                           f"{tuple(row_scale.shape)} {row_scale.dtype}")
    if any(t is not None and t.device != x.device for t in (weight, bias, row_scale)):
        raise InvalidInput("tlx.ops.linear_rowscale expects all tensors on one device")
    space_name, invariance = _normalize_space_arg("linear_rowscale", space)
    _check_single_config_space("linear_rowscale", space_name)
    fn, spec = impl_for("linear_rowscale", device=x.device)
    check_inputs(spec, dtype=x.dtype, M=M, N=N, K=K)
    check_backward(spec, x, weight, bias, row_scale)
    _check_enforced("linear_rowscale", spec, invariance)
    return fn(x, weight, None if bias is None else bias.reshape(N), None if row_scale is None else row_scale.reshape(M))


def linear_rowscale_launch(x, weight, bias=None, row_scale=None, *, out):
    """The launch of ``linear_rowscale`` as ``(kernel, grid, args, kwargs)``.

    For callers that must launch the Triton kernel themselves, e.g. a ``torch.library.triton_op`` that runs
    ``wrap_triton(kernel)[grid](*args, **kwargs)`` so that AOTInductor compiles it into the exported artifact. Same
    operands and result as ``linear_rowscale``, written to the ``(M, N)`` ``out``; ``bias`` is ``(N,)`` and
    ``row_scale`` ``(M,)``, both contiguous. Nothing is copied: ``x``, ``weight`` and ``out`` must have a unit column
    stride and a 16-byte-aligned base and row stride, or ``InvalidInput`` is raised. Works on fake tensors with a
    symbolic M.
    """
    if x.ndim != 2 or weight.ndim != 2:
        raise InvalidInput("tlx.ops.linear_rowscale_launch expects two-dimensional x and weight")
    fn, spec = impl_for("linear_rowscale_launch", device=x.device)
    check_inputs(spec, dtype=x.dtype, N=weight.shape[0], K=x.shape[1])
    check_backward(spec, x, weight, bias, row_scale)
    return fn(x, weight, bias, row_scale, out=out)


def swiglu_ffn(x, norm_weight, w1, w2, w3, *, eps=1e-5, space=None):
    """RMS-normalized SwiGLU feed-forward with residual, forward only, fp16.

    Returns ``x + (silu(n @ w1.T) * (n @ w3.T)) @ w2.T`` with ``n = rms_norm(x, norm_weight, eps)``, for ``x`` of shape
    ``(tokens, d_model)``, ``norm_weight`` of ``d_model`` elements and ``(d_model, d_model)`` weights in ``nn.Linear``
    layout. Supported: ``d_model`` in (128, 256). The weights are read by TMA, so their data must start on a 16-byte
    boundary (fresh allocations and parameters do; a view with an odd element offset does not).
    """
    import torch
    if x.ndim != 2 or norm_weight.numel() != x.shape[1]:
        raise InvalidInput("tlx.ops.swiglu_ffn expects x of shape (tokens, d_model) and a norm_weight of d_model "
                           f"elements; got {tuple(x.shape)} and {tuple(norm_weight.shape)}")
    d_model = x.shape[1]
    if any(w.shape != (d_model, d_model) for w in (w1, w2, w3)):
        raise InvalidInput(f"tlx.ops.swiglu_ffn expects ({d_model}, {d_model}) weights; got "
                           f"{[tuple(w.shape) for w in (w1, w2, w3)]}")
    if any(t.dtype != x.dtype for t in (norm_weight, w1, w2, w3)):
        raise InvalidInput("tlx.ops.swiglu_ffn expects every weight in x's dtype")
    if any(t.device != x.device for t in (norm_weight, w1, w2, w3)):
        raise InvalidInput("tlx.ops.swiglu_ffn expects all tensors on one device")
    space_name, invariance = _normalize_space_arg("swiglu_ffn", space)
    _check_single_config_space("swiglu_ffn", space_name)
    fn, spec = impl_for("swiglu_ffn", device=x.device)
    check_inputs(spec, dtype=x.dtype, D=d_model, base_ptrs=tuple(w.data_ptr() for w in (w1, w2, w3)))
    check_backward(spec, x, norm_weight, w1, w2, w3)
    _check_enforced("swiglu_ffn", spec, invariance)
    with torch.cuda.device(x.device):
        return fn(x, norm_weight.reshape(d_model), w1, w2, w3, float(eps))


def rmsnorm_cat(parts, weights, *, part_weights=None, eps=1e-5, space=None):
    """RMSNorm over the row-wise concatenation of ``parts``, each optionally RMS-normalized first. Forward only.

    ``parts`` are fp16/bf16 ``[B, n_i]`` or ``[B, R_i, C_i]`` tensors on one device, with any strides; a 3-D part is
    flattened row-major and its ``C_i`` must be a power of two. ``part_weights[i]`` (``R_i * C_i`` elements) normalizes
    part ``i`` with its own RMSNorm first; ``None`` (the default for every part) leaves it as is. For each of the one
    to three ``weights`` (``N = sum R_i * C_i`` elements each) the result is a contiguous ``[B, N]`` tensor in the
    parts' dtype::

        cat = concat_i(part_i / sqrt(mean(part_i^2) + eps) * part_weights[i])
        out = cat / sqrt(mean(cat^2) + eps) * weights[k]

    The math is fp32; the normalized parts are rounded to the I/O dtype before the final norm, whose mean is taken
    over the unrounded values. A row may hold at most 32768 elements, at most three parts may be normalized, and the
    parts' row counts must split into at most six power-of-two pieces in all. Returns a list, one tensor per weight.

    A row's outputs do not depend on the batch size or on the other rows. The same values in another memory layout,
    or misaligned, can run another kernel that sums in another order, so its outputs can differ by an ulp.
    """
    import torch
    if not isinstance(parts, (list, tuple)) or not parts:
        raise InvalidInput("tlx.ops.rmsnorm_cat expects a non-empty list of parts")
    if not isinstance(weights, (list, tuple)) or not 1 <= len(weights) <= 3:
        raise InvalidInput("tlx.ops.rmsnorm_cat expects one to three output weights")
    part_weights = [None] * len(parts) if part_weights is None else list(part_weights)
    if len(part_weights) != len(parts):
        raise InvalidInput("tlx.ops.rmsnorm_cat expects one part weight (or None) per part")
    if any(not isinstance(p, torch.Tensor) or p.ndim not in (2, 3) for p in parts):
        raise InvalidInput("tlx.ops.rmsnorm_cat expects rank-2 [B, n] or rank-3 [B, R, C] parts")
    lead = parts[0]
    if any(p.shape[0] != lead.shape[0] or p.dtype != lead.dtype or p.device != lead.device for p in parts):
        raise InvalidInput("tlx.ops.rmsnorm_cat expects parts with one batch size, dtype and device")
    if any(0 in p.shape[1:] for p in parts):
        raise InvalidInput("tlx.ops.rmsnorm_cat expects every part to have at least one element per row")
    if not 0 < eps < math.inf:
        raise InvalidInput(f"tlx.ops.rmsnorm_cat expects a positive finite eps; got {eps!r}")
    # A 2-D part is one row of n columns, or n rows of one column when n is not a power of two.
    parts = [p if p.ndim == 3 else p.unsqueeze(1 if p.shape[1] & (p.shape[1] - 1) == 0 else 2) for p in parts]
    n = sum(p.shape[1] * p.shape[2] for p in parts)
    for p, w in zip(parts, part_weights):
        if w is not None and (w.numel() != p.shape[1] * p.shape[2] or w.device != lead.device):
            raise InvalidInput("tlx.ops.rmsnorm_cat expects each part weight to match its part's row size and device")
    if any(w.numel() != n or w.device != lead.device for w in weights):
        raise InvalidInput(f"tlx.ops.rmsnorm_cat expects every output weight to hold {n} elements on the parts' device")
    space_name, invariance = _normalize_space_arg("rmsnorm_cat", space)
    _check_single_config_space("rmsnorm_cat", space_name)
    fn, spec = impl_for("rmsnorm_cat", device=lead.device)
    check_inputs(spec, dtype=lead.dtype)
    check_backward(spec, *parts, *weights, *(w for w in part_weights if w is not None))
    _check_enforced("rmsnorm_cat", spec, invariance)
    with torch.cuda.device(lead.device):
        try:
            return fn(parts, [w.reshape(-1).contiguous() for w in weights],
                      [w if w is None else w.reshape(-1).contiguous() for w in part_weights], float(eps))
        except ValueError as error:
            raise InvalidInput(f"tlx.ops.rmsnorm_cat: {error}") from error


def hstu_attn_dev(q, k, v, seq_offsets, max_seq_len, attn_scale, alpha=None, causal=True, num_targets=None,
                  max_attn_len=0, contextual_seq_len=0, *, space="full"):
    """HSTU ragged attention over `(total_tokens, H, HEAD_DIM)` fp16/bf16. Differentiable.

    Scores are SiLU-scaled rather than softmaxed, which is why this is its own
    op. `seq_offsets` is `(B + 1,)` prefix offsets; `alpha` defaults to
    `1 / HEAD_DIM`.

    Causal-only: `causal=False` raises `InvalidInput`. The argument is kept so
    the intent is stated at the call site rather than assumed.
    """
    space_name, invariance = _normalize_space_arg("hstu_attn_dev", space)
    fn, spec = impl_for("hstu_attn_dev", device=q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1], causal=causal)
    check_backward(spec, q, k, v)
    _check_enforced("hstu_attn_dev", spec, invariance)
    return fn(q, k, v, seq_offsets, max_seq_len, alpha if alpha is not None else 1.0 / q.shape[-1], causal=causal,
              attn_scale=attn_scale, num_targets=num_targets, max_attn_len=max_attn_len,
              contextual_seq_len=contextual_seq_len, space=space_name)


_HSTU_CROSS_ATTN_IMPLS = {}


@assume_constant_result
def _hstu_cross_attn_impl_key(device):
    # Tensor devices have explicit indices. The catalog and device mapping stay fixed during graph reuse.
    if device not in _HSTU_CROSS_ATTN_IMPLS:
        _HSTU_CROSS_ATTN_IMPLS[device] = impl_for("hstu_cross_attn", device=device)
    return device


def hstu_cross_attn(q, k, v, seq_offsets, max_seq_len, attn_scale, alpha=None, seq_offsets_q=None, max_q_len=None,
                    num_softmax_heads=0, num_targets=None, causal=False, shared_kv=False, *, space="curated"):
    """HSTU cross attention over jagged `q` `(total_q, H, D)` and `k`/`v` `(total_kv, H_kv, D/V)`. Differentiable.

    `seq_offsets` are the `(B + 1,)` KV prefix offsets and `seq_offsets_q` the
    query ones; both default to self-attention style (queries are the KV
    sequence). The first `num_softmax_heads` heads use softmax, the rest SiLU
    scaled by the scalar `attn_scale`. `alpha` defaults to `HEAD_DIM ** -0.5`.
    `shared_kv=True` requires `v is k`.

    On gfx950 the shared-K/V forward builds a schedule from the offsets and
    caches it, reusing it while the offsets keep their tensor identity and
    version counter. Writes by a custom kernel do not bump that counter, so
    callers that rewrite the offsets that way must set
    `TLX_HSTU_CROSS_ATTN_SHARED_KV_SCHEDULE_CACHE=0`; otherwise a stale
    schedule might be reused.
    """
    if (seq_offsets_q is None) != (max_q_len is None):
        raise InvalidInput("tlx.ops.hstu_cross_attn takes seq_offsets_q and max_q_len together")
    if seq_offsets_q is None:
        seq_offsets_q, max_q_len = seq_offsets, max_seq_len
    space_name, invariance = _normalize_space_arg("hstu_cross_attn", space)
    # Read from a global cache so Dynamo can guard the callable and catalog specification.
    fn, spec = _HSTU_CROSS_ATTN_IMPLS[_hstu_cross_attn_impl_key(q.device)]
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1])
    check_backward(spec, q, k, v)
    _check_enforced("hstu_cross_attn", spec, invariance)
    import torch
    with torch.cuda.device(q.device):
        return fn(q, k, v, seq_offsets, seq_offsets_q, max_seq_len, max_q_len, attn_scale,
                  alpha if alpha is not None else q.shape[-1]**-0.5, num_softmax_heads=num_softmax_heads,
                  num_targets=num_targets, causal=causal, shared_kv=shared_kv, space=space_name)


def kimi_delta_attention(q, k, v, g, beta, *, scale=1.0, cu_seqlens=None, cu_seqlens_cpu=None, space="full"):
    """Kimi Delta Attention over packed `[1, T, H, 128]` fp16/bf16 inputs.

    Returns the TritonBench-compatible `(output, None)` pair.
    """
    space_name, invariance = _normalize_space_arg("kimi_delta_attention", space)
    fn, spec = impl_for("kimi_delta_attention", device=q.device)
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[-1])
    check_backward(spec, q, k, v, g, beta)
    _check_enforced("kimi_delta_attention", spec, invariance)
    return fn(q, k, v, g, beta, scale=scale, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, space=space_name)


def kda_paged_prefill(q, k, v, g, beta, *, scale=1.0, initial_state=None, cu_seqlens, A_log=None, dt_bias=None,
                      lower_bound=None, beta_is_raw=False, state_pool=None, state_indices=None, space=None):
    """Chunked KDA prefill for packed `[1, T, H, 128]` tensors.

    By default `g` contains per-channel log decays, `q`/`k` are l2-normalized
    and `beta` is sigmoid-applied. Passing `A_log` and `dt_bias` takes raw
    inputs instead: `q`/`k` are normalized in the kernel and `g` is the gate
    pre-activation, mapped to `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`,
    or to `-exp(A_log) * softplus(g + dt_bias)` without a lower bound.
    `beta_is_raw` applies the sigmoid to `beta`.

    State is FP32 and V-major: a dense `initial_state` `[N, H, 128, 128]`, or a
    `state_pool` `[slots, H, 128, 128]` with `state_indices` `[N]` naming each
    sequence's slot, updated in place. This op is currently forward-only.
    ``space=`` takes no search space today; a ``Space`` is accepted only to
    carry a ``BitwiseInvarianceSpec``, which is validated but not enforced yet.
    """
    space_name, invariance = _normalize_space_arg("kda_paged_prefill", space)
    _check_single_config_space("kda_paged_prefill", space_name)
    fn, spec = impl_for("kda_paged_prefill", device=q.device)
    check_inputs(spec, dtype=q.dtype, KEY_DIM=q.shape[-1], VALUE_DIM=v.shape[-1])
    check_backward(spec, q, k, v, g, beta, initial_state, state_pool, A_log, dt_bias)
    _check_enforced("kda_paged_prefill", spec, invariance)
    return fn(q, k, v, g, beta, scale=scale, initial_state=initial_state, cu_seqlens=cu_seqlens, A_log=A_log,
              dt_bias=dt_bias, lower_bound=lower_bound, beta_is_raw=beta_is_raw, state_pool=state_pool,
              state_indices=state_indices)


def kda_recurrent_decode(q, k, v, g, beta, *, scale=1.0, state_pool, read_indices, write_indices, cu_seqlens,
                         A_log=None, dt_bias=None, lower_bound=None, beta_is_raw=False, space=None):
    """Forward-only indexed KDA recurrence over an FP32 V-major state pool.

    Inputs are prepared (l2-normalized q/k, log decay g, activated beta) unless
    `A_log` and `dt_bias` are passed, in which case they are raw, as for
    `kda_paged_prefill`. ``space=`` takes no search space today; a ``Space`` is
    accepted only to carry a ``BitwiseInvarianceSpec``, which is validated but
    not enforced yet.
    """
    space_name, invariance = _normalize_space_arg("kda_recurrent_decode", space)
    _check_single_config_space("kda_recurrent_decode", space_name)
    fn, spec = impl_for("kda_recurrent_decode", device=q.device)
    check_inputs(spec, dtype=q.dtype, KEY_DIM=q.shape[-1], VALUE_DIM=v.shape[-1])
    check_backward(spec, q, k, v, g, beta, state_pool, A_log, dt_bias)
    _check_enforced("kda_recurrent_decode", spec, invariance)
    return fn(q, k, v, g, beta, scale=scale, state_pool=state_pool, read_indices=read_indices,
              write_indices=write_indices, cu_seqlens=cu_seqlens, A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
              beta_is_raw=beta_is_raw)


def _check_sliding_window(op, sliding_window):
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or sliding_window < 0:
        raise InvalidInput(f"tlx.ops.{op} expects a non-negative int sliding_window; got {sliding_window!r}")


def _check_descale(name, arg, t, heads, device):
    """A float32 descale on ``device``: one element (per tensor) or a contiguous ``[heads]`` vector (per head).
    Returns True for per head."""
    import torch
    if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device != device:
        raise InvalidInput(f"{name} expects {arg} as a float32 tensor on the query's device")
    if t.numel() == 1:
        return False
    if t.shape != (heads, ) or not t.is_contiguous():
        raise InvalidInput(f"{name} expects {arg} with one element or a contiguous [{heads}] per-head vector; got "
                           f"shape {tuple(t.shape)}")
    return True


def _check_kv_descales(name, kv_fp8, k_descale, v_descale, device, kv_heads):
    """Validates K/V descales; returns True when either is per head."""
    if not kv_fp8:
        if k_descale is not None or v_descale is not None:
            raise InvalidInput(f"{name}: k_descale / v_descale apply only to a float8_e4m3fn K/V cache")
        return False
    if k_descale is None or v_descale is None:
        raise InvalidInput(f"{name} expects k_descale and v_descale with an FP8 K/V cache")
    k_per_head = _check_descale(name, "k_descale", k_descale, kv_heads, device)
    return _check_descale(name, "v_descale", v_descale, kv_heads, device) or k_per_head


def _normalize_paged_query_length(op, query_length):
    import operator
    import torch
    # Query length determines launch geometry. Read tensor values only on the
    # CPU: Tensor.__index__ on a GPU scalar synchronizes and breaks capture.
    if isinstance(query_length, torch.Tensor) and query_length.device.type != "cpu":
        raise InvalidInput(f"tlx.ops.{op} expects query_length as a host integer or CPU integer tensor")
    try:
        value = operator.index(query_length)
    except (TypeError, ValueError, RuntimeError) as error:
        raise InvalidInput(f"tlx.ops.{op} expects a positive int query_length") from error
    if isinstance(query_length, bool) or value < 1:
        raise InvalidInput(f"tlx.ops.{op} expects a positive int query_length")
    return value


def _check_paged_kv(query, key_cache, value_cache, context_lens, block_tables, query_length, kv_layout):
    import torch
    if not all(isinstance(t, torch.Tensor) for t in (query, key_cache, value_cache, context_lens, block_tables)):
        raise InvalidInput("tlx.ops.paged_attention_decode expects tensor inputs")
    if isinstance(query_length, bool) or not isinstance(query_length, int) or query_length < 1:
        raise InvalidInput("tlx.ops.paged_attention_decode expects a positive int query_length")
    if query.ndim != 3 or key_cache.ndim != value_cache.ndim or key_cache.ndim not in (4, 5):
        raise InvalidInput("tlx.ops.paged_attention_decode expects (tokens, q_heads, head_dim) query and 4-D or "
                           f"packed 5-D K/V caches; got q={tuple(query.shape)}, k={tuple(key_cache.shape)}, "
                           f"v={tuple(value_cache.shape)}")
    if kv_layout not in ("HND", "NHD") or (kv_layout == "NHD" and key_cache.ndim != 4):
        raise InvalidInput(f"tlx.ops.paged_attention_decode expects kv_layout 'HND', or 'NHD' for a 4-D cache; got "
                           f"{kv_layout!r} with a {key_cache.ndim}-D cache")
    fp8 = torch.float8_e4m3fn
    kv_fp8 = key_cache.dtype == fp8
    if value_cache.dtype != key_cache.dtype or not (kv_fp8 or key_cache.dtype == query.dtype):
        raise InvalidInput("tlx.ops.paged_attention_decode expects K/V caches of the query's dtype, or "
                           "float8_e4m3fn K/V caches")
    if query.dtype == fp8 and not kv_fp8:
        raise InvalidInput("tlx.ops.paged_attention_decode supports a float8_e4m3fn query only with float8_e4m3fn "
                           "K/V")
    if kv_fp8 and key_cache.ndim == 5:
        blocks, kv_heads, groups, page, x = key_cache.shape
        if (x != 16 or groups * x != query.shape[2] or page % 16
                or value_cache.shape != (blocks, kv_heads, page // 16, query.shape[2], 16)
                or not key_cache.is_contiguous() or not value_cache.is_contiguous()):
            raise InvalidInput("tlx.ops.paged_attention_decode expects packed FP8 caches K (blocks, kv_heads, "
                               "head_dim / 16, page, 16) and V (blocks, kv_heads, page / 16, head_dim, 16), "
                               f"contiguous; got k={tuple(key_cache.shape)}, v={tuple(value_cache.shape)}")
    if context_lens.ndim != 1 or context_lens.dtype not in (torch.int32, torch.int64):
        raise InvalidInput("tlx.ops.paged_attention_decode expects 1-D int32 or int64 context_lens")
    if block_tables.dtype not in (torch.int32, torch.int64) or block_tables.ndim != 2 or block_tables.stride(1) != 1:
        raise InvalidInput("tlx.ops.paged_attention_decode expects 2-D int32 or int64 block_tables with contiguous "
                           "rows")
    if any(t.device != query.device for t in (key_cache, value_cache, context_lens, block_tables)):
        raise InvalidInput("tlx.ops.paged_attention_decode expects all tensors on one device")
    num_kv_heads = key_cache.shape[2 if kv_layout == "NHD" else 1]
    if num_kv_heads == 0 or query.shape[1] % num_kv_heads:
        raise InvalidInput(f"tlx.ops.paged_attention_decode: {num_kv_heads} KV heads must divide "
                           f"{query.shape[1]} query heads")
    if query_length < 1 or query.shape[0] % query_length or query.shape[0] // query_length != context_lens.shape[0]:
        raise InvalidInput(f"tlx.ops.paged_attention_decode: {query.shape[0]} query tokens must be "
                           f"{context_lens.shape[0]} sequences x query_length={query_length}")
    return query.shape[1] // num_kv_heads


def _paged_decode_dims(query, key_cache, kv_layout, query_length, group, block_tables, *, per_head=False, causal=True,
                       num_splits=None, out_gate=False):
    """Catalog dims of a paged decode call; each backend's ``accepts`` picks the combinations it runs."""
    import torch
    if key_cache.ndim == 5:
        page = key_cache.shape[3]
    else:
        page = key_cache.shape[1 if kv_layout == "NHD" else 2]
    return dict(HEAD_DIM=query.shape[2], QLEN=query_length, GROUP=group, KV_NDIM=key_cache.ndim, KV_LAYOUT=kv_layout,
                KV_FP8=key_cache.dtype == torch.float8_e4m3fn, PAGE_SIZE=page, PER_HEAD_SCALES=per_head, CAUSAL=causal,
                SPLITS=num_splits, OUT_GATE=out_gate, BT_INT64=block_tables.dtype == torch.int64)


def _decode_compute_dtype(query, out):
    """Output (and MFMA) dtype: the query's, or for an FP8 query ``out``'s dtype, BF16 by default."""
    import torch
    if query.dtype != torch.float8_e4m3fn:
        return query.dtype
    return torch.bfloat16 if out is None else out.dtype


def paged_attention_decode(query, key_cache, value_cache, context_lens, block_tables, *, sm_scale=None, query_length=1,
                           sliding_window=0, max_context_len=None, out=None, workspace=None, kv_layout="HND",
                           k_descale=None, v_descale=None, q_descale=None, out_gate=None, out_norm_eps=1e-6,
                           causal=True, num_splits=None, space=None):
    """Forward-only GQA decode attention over a paged K/V cache.

    ``query`` is ``(num_seqs * query_length, q_heads, head_dim)``; sequence ``s``
    owns ``query_length`` consecutive rows, causal among themselves and ending at
    key ``context_lens[s] - 1``, so speculative verification passes its draft
    rows here. ``block_tables[s, p]`` is the physical block of the sequence's page
    ``p``. K/V caches are 4-D, either head-major ``kv_layout="HND"`` ``(blocks,
    kv_heads, page, head_dim)`` or page-major ``kv_layout="NHD"`` ``(blocks, page,
    kv_heads, head_dim)``, or the AITER-packed 5-D layout from
    ``allocate_paged_kv_cache_5d``. A positive ``sliding_window`` limits each
    query row to its last ``sliding_window`` keys, itself included, and requires
    ``causal``; pages before the earliest window are never read. With
    ``causal=False`` every query row of a sequence attends to its whole context.
    ``context_lens`` and ``block_tables`` may be int32 or int64.
    ``max_context_len`` bounds every context and
    picks the split-K plan; pass it, and a buffer from
    ``paged_attention_decode_workspace``, to keep launches graph-capturable.
    ``num_splits`` overrides the automatic split count.

    On gfx1250, BF16 decode supports GQA8, head_dim=64, page=64,
    query_length in {1, 7, 8}, causal=True and kv_layout="HND", with int32
    metadata. Inputs/output must be contiguous and caches 16-byte aligned.
    The default max_context_len is block_tables.shape[1] * 64 (no device read).
    Supply out and workspace to avoid allocations during graph capture/replay;
    each concurrent stream/graph needs its own output and workspace storage.
    These writable tensors must not share storage with inputs or each other.
    Workspace may be reused across lengths/tables with the same tensor shapes,
    query_length, sliding_window and max_context_len.
    ``query_length`` must be a host integer or CPU integer tensor; GPU tensor
    values are rejected without reading them, including during graph capture.
    BF16 kernels read batch size from the launch grid and take table width and
    physical cache size at runtime. Tile/layout choices and split policies
    remain specialized. Warm each expected plan before graph capture;
    changing only device lengths or page IDs reuses the compiled kernels.

    Callers must ensure used page IDs are in range and device context_lens are
    in [0, max_context_len]; metadata values are not checked on the host. On
    gfx1250, BF16 zero-length sequences and query rows preceding key zero return
    zero. Q and visible K/V must be finite, with finite FP32 dot products and
    accumulations. Unused table entries and cache slots may be uninitialized.

    FP8: ``float8_e4m3fn`` K/V caches take float32 ``k_descale`` / ``v_descale``
    (K/V = stored value * descale), each one element (per tensor) or one per KV
    head. The query may then be BF16/FP16, or ``float8_e4m3fn`` with
    ``q_descale`` (one element or one per query head); an FP8 query writes a
    BF16 output unless ``out`` is FP16. FP8 caches are 4-D, or packed 5-D: K
    ``(blocks, kv_heads, head_dim / 16, page, 16)`` and V ``(blocks, kv_heads,
    page / 16, head_dim, 16)``.

    Not every combination runs on every architecture (layout, scale granularity,
    ``causal=False``, ``num_splits`` and ``out_gate`` depend on the backend); an
    unsupported one raises ``InvalidInput``.

    Output norm and gate: with a BF16 ``out_gate`` of shape ``(tokens, q_heads * 64)`` (contiguous last dimension,
    any row stride, so a column slice of a projection output) and head_dim 64, the result is
    ``rmsnorm_gate(attention, out_gate, eps=out_norm_eps)`` of the BF16 attention output, bitwise, applied in the
    split-K reduce (the plan then has at least two splits; build the workspace with ``norm_gate=True``).
    """
    import torch
    query_length = _normalize_paged_query_length("paged_attention_decode", query_length)
    group = _check_paged_kv(query, key_cache, value_cache, context_lens, block_tables, query_length, kv_layout)
    name = "tlx.ops.paged_attention_decode"
    kv_heads = query.shape[1] // group
    per_head = _check_kv_descales(name, key_cache.dtype == torch.float8_e4m3fn, k_descale, v_descale, query.device,
                                  kv_heads)
    q_fp8 = query.dtype == torch.float8_e4m3fn
    if q_fp8 != (q_descale is not None):
        raise InvalidInput(f"{name} expects q_descale exactly when the query is float8_e4m3fn")
    if q_fp8:
        per_head = _check_descale(name, "q_descale", q_descale, query.shape[1], query.device) or per_head
    if not isinstance(causal, bool) or (sliding_window and not causal):
        raise InvalidInput(f"{name} expects a bool causal, and causal=True with a sliding window")
    if num_splits is not None and (isinstance(num_splits, bool) or not isinstance(num_splits, int)
                                   or not 1 <= num_splits <= 1024):
        raise InvalidInput(f"{name} expects num_splits in [1, 1024]")
    out_dtype = _decode_compute_dtype(query, out)
    space_name, invariance = _normalize_space_arg("paged_attention_decode", space)
    _check_single_config_space("paged_attention_decode", space_name)
    if sm_scale is None:
        sm_scale = query.shape[2]**-0.5
    if not 0 < sm_scale < math.inf:
        raise InvalidInput(f"tlx.ops.paged_attention_decode expects a positive finite sm_scale; got {sm_scale!r}")
    _check_sliding_window("paged_attention_decode", sliding_window)
    if out is not None and (out.shape != query.shape or out.dtype != out_dtype or out.device != query.device
                            or out.dtype not in (torch.bfloat16, torch.float16)):
        raise InvalidInput("tlx.ops.paged_attention_decode expects out to match query's shape, dtype and device "
                           "(BF16/FP16 for an FP8 query)")
    if out_gate is not None:
        rows, q_heads, head_dim = query.shape
        if (not isinstance(out_gate, torch.Tensor) or head_dim != 64 or out_dtype != torch.bfloat16
                or out_gate.dtype != torch.bfloat16 or out_gate.shape != (rows, q_heads * 64) or out_gate.stride(1) != 1
                or out_gate.device != query.device):
            raise InvalidInput(f"{name} expects head_dim 64, a BF16 output and a BF16 out_gate of shape "
                               f"({rows}, {q_heads * 64}) with a contiguous last dimension")
        if not 0 < out_norm_eps < math.inf:
            raise InvalidInput(f"{name} expects a positive finite out_norm_eps; got {out_norm_eps!r}")
        if out is not None and torch._C._overlaps(out, out_gate):
            raise InvalidInput(f"{name} out must not alias out_gate")
    fn, spec = impl_for("paged_attention_decode", device=query.device)
    check_inputs(
        spec, dtype=out_dtype,
        **_paged_decode_dims(query, key_cache, kv_layout, query_length, group, block_tables, per_head=per_head,
                             causal=causal, num_splits=num_splits, out_gate=out_gate is not None))
    check_backward(spec, query, key_cache, value_cache, out, out_gate, k_descale, v_descale, q_descale)
    _check_enforced("paged_attention_decode", spec, invariance)
    gate_kwargs = {} if out_gate is None else dict(out_gate=out_gate, out_norm_eps=float(out_norm_eps))
    with torch.cuda.device(query.device):
        try:
            return fn(query, key_cache, value_cache, context_lens, block_tables, float(sm_scale), int(query_length),
                      int(sliding_window), max_context_len, out, workspace, kv_layout, k_descale=k_descale,
                      v_descale=v_descale, q_descale=q_descale, causal=causal, num_splits=num_splits, **gate_kwargs)
        except ValueError as error:
            raise InvalidInput(f"{name}: {error}") from error


def paged_attention_prefill(q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k, max_seqlen_k, softmax_scale, causal,
                            window_size, block_table, softcap, q_descale, k_descale, v_descale, q_scales=None,
                            alibi_slopes=None, output_scale=None, qq_bias=None, sinks=None, shuffled_kv_cache=False,
                            skip_reduce=False, *, space=None):
    """Forward-only causal GQA prefill over a paged K/V cache; a drop-in for AITER's
    ``aiter.ops.triton.attention.unified_attention`` with the same arguments.

    ``q`` is packed ``(tokens, q_heads, head_dim)``; sequence ``b`` owns rows
    ``cu_seqlens_q[b]:cu_seqlens_q[b + 1]``, which are the last of its
    ``seqused_k[b]`` keys, so any earlier keys are a cached prefix. ``k`` and ``v``
    are ``(blocks, page, kv_heads, head_dim)`` and ``block_table[b, p]`` is the
    physical block of sequence ``b``'s page ``p``. ``window_size=(W - 1, 0)`` limits
    each row to its last ``W`` keys, itself included; ``(-1, -1)`` disables it.
    ``max_seqlen_q`` and ``max_seqlen_k`` bound every sequence's query rows and keys.
    The result is written into ``out``, which is returned.

    On gfx1250, the supported shape is BF16 GQA8, head dimension 64, page 64,
    scale 0.125, and window 0 or 2048. It also accepts AITER's shuffled 5-D
    cache: K ``[blocks, kv_heads, 8, 64, 8]`` and V
    ``[blocks, kv_heads, 8, 64, 8]`` with dimension order
    ``[block, head, D/8, token, D%8]`` and
    ``[block, head, token/8, D, token%8]``, respectively. All tensors must be
    contiguous; Q/K/V/output bases must be 16-byte aligned, and output must
    not share storage with any input. Lengths are read from device metadata;
    they and both host bounds must fit int32. Changing lengths or physical
    cache capacity reuses the compiled kernel for the selected tile/layout.

    Callers provide monotonic, nonnegative ``cu_seqlens_q`` offsets within Q's
    token capacity, with each difference at most ``max_seqlen_q`` and no
    greater than its ``seqused_k`` entry. Each KV length is nonnegative and
    at most ``max_seqlen_k``. Referenced page IDs must be valid and logical
    cache values finite; unused final-page slots are ignored. Metadata values
    are not copied to the host for validation. Empty sequences are skipped;
    output rows outside the packed offsets are left untouched.
    On gfx1250, FP32 dot products and intermediate weighted-value sums must
    remain finite, as for ``paged_prefill``.

    Supported subset: causal, BF16/FP16 Q, no softcap, no Q scales or FP4,
    no ALiBi, ``qq_bias`` or sinks, and ``skip_reduce=False``. On gfx950, the
    linear cache accepts K/V of Q's dtype or FP8 (e4m3fn) K/V with one-element
    float32 ``k_descale`` / ``v_descale`` (stored value * descale). gfx1250 has
    the BF16 restrictions above. Unsupported options raise ``InvalidInput``.
    """
    import torch
    name = "tlx.ops.paged_attention_prefill"
    unsupported = {
        "causal=False": not causal, "softcap": bool(softcap), "q_descale": q_descale is not None, "q_scales": q_scales
        is not None, "alibi_slopes": alibi_slopes is not None, "output_scale": output_scale is not None, "qq_bias":
        qq_bias is not None, "sinks": sinks is not None, "skip_reduce": bool(skip_reduce)
    }
    if any(unsupported.values()):
        raise InvalidInput(f"{name} does not support {[key for key, bad in unsupported.items() if bad]}")
    if q.ndim != 3 or k.ndim != (5 if shuffled_kv_cache else 4):
        layout = "5-D shuffled" if shuffled_kv_cache else "4-D (blocks, page, kv_heads, head_dim)"
        raise InvalidInput(f"{name} does not support these q/k/v shapes; "
                           f"expects (tokens, q_heads, head_dim) q and {layout} k/v; "
                           f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}")
    kv_fp8 = k.dtype == torch.float8_e4m3fn
    if v.dtype != k.dtype or not (kv_fp8 or k.dtype == q.dtype):
        raise InvalidInput(f"{name} expects k/v of q's dtype, or float8_e4m3fn k/v; got q {q.dtype}, k {k.dtype}, "
                           f"v {v.dtype}")
    if kv_fp8 and shuffled_kv_cache:
        raise InvalidInput(f"{name} supports FP8 K/V only in the linear cache")

    # FP8 tiles load through int32 buffer offsets, so bound the largest offset the strides reach, not numel().
    def fp8_loadable(t):
        last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        return t.data_ptr() % 16 == 0 and all(s % 16 == 0 for s in t.stride()[:3]) and last < 2**31

    if kv_fp8 and not (fp8_loadable(k) and fp8_loadable(v)):
        raise InvalidInput(f"{name} expects FP8 k/v with 16-byte aligned base pointers and strides, each spanning "
                           "under 2**31 elements")
    if shuffled_kv_cache:
        x = 16 // q.element_size()
        blocks, num_kv_heads, d_outer, page, inner = k.shape
        if (inner != x or d_outer * x != q.shape[2] or page % x
                or v.shape != (blocks, num_kv_heads, page // x, q.shape[2], x)):
            raise InvalidInput(f"{name} expects matching AITER shuffled 5-D K/V caches")
    else:
        num_kv_heads = k.shape[2]
        if (v.shape != k.shape or k.shape[3] != q.shape[2] or k.stride(3) != 1 or v.stride(3) != 1):
            raise InvalidInput(f"{name} expects one head_dim, contiguous in k/v")
    if q.stride(2) != 1:
        raise InvalidInput(f"{name} expects contiguous head_dim in q")
    if _check_kv_descales(name, kv_fp8, k_descale, v_descale, q.device, num_kv_heads):
        raise InvalidInput(f"{name} expects one-element k_descale / v_descale tensors with an FP8 K/V cache")
    if (cu_seqlens_q.dtype != torch.int32 or cu_seqlens_q.ndim != 1 or block_table.dtype != torch.int32
            or block_table.ndim != 2 or seqused_k.ndim != 1 or seqused_k.dtype not in (torch.int32, torch.int64)):
        raise InvalidInput(f"{name} expects int32 cu_seqlens_q, 2-D int32 block_table and int32/int64 seqused_k")
    if cu_seqlens_q.shape != (seqused_k.shape[0] + 1, ) or block_table.shape[0] != seqused_k.shape[0]:
        raise InvalidInput(f"{name} expects cu_seqlens_q of batch + 1 entries and one seqused_k entry and "
                           "block_table row per sequence")
    if any(t.device != q.device for t in (k, v, out, cu_seqlens_q, seqused_k, block_table)):
        raise InvalidInput(f"{name} expects all tensors on one device")
    if out.shape != q.shape or out.dtype != q.dtype or out.stride(2) != 1:
        raise InvalidInput(f"{name} expects out to match q's shape and dtype")
    if num_kv_heads == 0 or q.shape[1] % num_kv_heads:
        raise InvalidInput(f"{name}: {num_kv_heads} KV heads must divide {q.shape[1]} query heads")
    for arg, value in (("max_seqlen_q", max_seqlen_q), ("max_seqlen_k", max_seqlen_k)):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**31:
            raise InvalidInput(f"{name} expects an int {arg} in [0, 2**31); got {value!r}")
    if not 0 < softmax_scale < math.inf:
        raise InvalidInput(f"{name} expects a positive finite softmax_scale; got {softmax_scale!r}")
    if len(window_size) != 2 or not (tuple(window_size) == (-1, -1) or (window_size[0] >= 0 and window_size[1] == 0)):
        raise InvalidInput(f"{name} expects window_size (W - 1, 0) or (-1, -1); got {window_size!r}")
    space_name, invariance = _normalize_space_arg("paged_attention_prefill", space)
    _check_single_config_space("paged_attention_prefill", space_name)
    fn, spec = impl_for("paged_attention_prefill", device=q.device)
    if kv_fp8 and spec.arch == "gfx1250":
        raise InvalidInput(f"{name} on gfx1250 requires BF16 Q/K/V")
    if shuffled_kv_cache and spec.arch != "gfx1250":
        raise InvalidInput(f"{name} shuffled_kv_cache is supported only on gfx1250")
    check_inputs(spec, dtype=q.dtype, HEAD_DIM=q.shape[2], GROUP=q.shape[1] // num_kv_heads)
    check_backward(spec, q, k, v, out, k_descale, v_descale)
    _check_enforced("paged_attention_prefill", spec, invariance)
    with torch.cuda.device(q.device):
        kwargs = ({"shuffled_kv_cache": shuffled_kv_cache}
                  if spec.arch == "gfx1250" else {"k_descale": k_descale, "v_descale": v_descale})
        lengths = seqused_k if spec.arch == "gfx1250" else seqused_k.to(torch.int32)
        fn(q, k, v, cu_seqlens_q, lengths, block_table, max_seqlen_q, sm_scale=float(softmax_scale),
           sliding_window=int(window_size[0]) + 1, out=out, max_context_len=max_seqlen_k, **kwargs)
    return out


def paged_attention_decode_workspace(query, key_cache, value_cache, block_tables, *, query_length=1, sliding_window=0,
                                     max_context_len=None, kv_layout="HND", norm_gate=False, num_splits=None):
    """Reusable FP32 split-K workspace for ``paged_attention_decode`` with the same
    arguments (``norm_gate=True`` for calls with ``out_gate``), or None when the plan needs none."""
    import torch
    if not all(isinstance(t, torch.Tensor) for t in (query, key_cache, value_cache, block_tables)):
        raise InvalidInput("tlx.ops.paged_attention_decode_workspace expects tensor inputs")
    if query.ndim != 3 or key_cache.ndim != value_cache.ndim or key_cache.ndim not in (4, 5):
        raise InvalidInput("tlx.ops.paged_attention_decode_workspace expects a 3-D query and 4-D or packed 5-D K/V")
    if kv_layout not in ("HND", "NHD"):
        raise InvalidInput("tlx.ops.paged_attention_decode_workspace expects kv_layout HND or NHD")
    query_length = _normalize_paged_query_length("paged_attention_decode_workspace", query_length)
    _check_sliding_window("paged_attention_decode_workspace", sliding_window)
    if key_cache.ndim == 5:
        num_kv_heads = key_cache.shape[1]
    else:
        num_kv_heads = key_cache.shape[2 if kv_layout == "NHD" else 1]
    if num_kv_heads == 0 or query.shape[1] % num_kv_heads:
        raise InvalidInput("tlx.ops.paged_attention_decode_workspace expects KV heads to divide query heads")
    group = query.shape[1] // num_kv_heads
    fn, spec = impl_for("paged_attention_decode_workspace", device=query.device)
    check_inputs(
        spec, dtype=_decode_compute_dtype(query, None),
        **_paged_decode_dims(query, key_cache, kv_layout, query_length, group, block_tables, num_splits=num_splits,
                             out_gate=bool(norm_gate)))
    with torch.cuda.device(query.device):
        try:
            return fn(query, key_cache, value_cache, block_tables, int(query_length), int(sliding_window),
                      max_context_len, kv_layout, bool(norm_gate), num_splits=num_splits)
        except ValueError as error:
            raise InvalidInput(f"tlx.ops.paged_attention_decode_workspace: {error}") from error


def allocate_paged_kv_cache_5d(num_blocks, num_kv_heads, page_size, head_dim, *, dtype, device):
    """Uninitialized packed K/V caches: K ``(blocks, kv_heads, head_dim / X, page, X)`` and V
    ``(blocks, kv_heads, page / X, head_dim, X)``, with X elements per 16 bytes."""
    import torch
    fn, spec = impl_for("allocate_paged_kv_cache_5d", device=torch.device(device))
    check_inputs(spec, dtype=dtype)
    return fn(num_blocks, num_kv_heads, page_size, head_dim, dtype=dtype, device=device)


def reshape_and_cache_5d(key, value, key_cache, value_cache, slot_mapping):
    """Scatter ``(tokens, kv_heads, head_dim)`` K/V into packed 5-D caches at
    ``slot_mapping = block * page_size + offset``; negative slots are skipped."""
    fn, spec = impl_for("reshape_and_cache_5d", device=key.device)
    check_inputs(spec, dtype=key.dtype)
    return fn(key, value, key_cache, value_cache, slot_mapping)


def _check_fp8_paged_kv(query, key_cache, value_cache, block_tables, *, max_context_len, query_length, sliding_window,
                        num_splits):
    import torch
    if query.ndim != 3 or query.shape[0] == 0 or query.shape[1] == 0 or query.shape[2] not in (64, 128):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects nonempty Q [tokens, heads, D64/D128]")
    if query.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects BF16 or E4M3FN Q")
    if key_cache.ndim != 5 or value_cache.ndim != 5:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects packed 5-D K/V caches")
    blocks, kv_heads, groups, page, x = key_cache.shape
    if (blocks == 0 or kv_heads == 0 or query.shape[1] % kv_heads or x != 16 or groups * x != query.shape[2]
            or page < 16 or page % 16):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: invalid packed K layout or head grouping")
    if value_cache.shape != (blocks, kv_heads, page // x, query.shape[2], x):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: invalid packed V layout")
    if key_cache.dtype != torch.float8_e4m3fn or value_cache.dtype != torch.float8_e4m3fn:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 requires plain E4M3FN K/V")
    if not key_cache.is_contiguous() or not value_cache.is_contiguous():
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 requires contiguous packed K/V")
    if isinstance(query_length,
                  bool) or not isinstance(query_length, int) or query_length < 1 or query.shape[0] % query_length:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: query_length must divide the query token count")
    if isinstance(max_context_len, bool) or not isinstance(max_context_len, int) or max_context_len < 1:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects a positive integer max_context_len")
    batch = query.shape[0] // query_length
    if (block_tables.ndim != 2 or block_tables.shape[0] != batch or block_tables.stride(1) != 1
            or block_tables.dtype not in (torch.int32, torch.int64)
            or block_tables.shape[1] < (max_context_len + page - 1) // page):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: block table capacity/layout must cover max_context_len")
    if any(t.device != query.device for t in (key_cache, value_cache, block_tables)):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects all inputs on the query device")
    _check_sliding_window("paged_attention_decode_fp8", sliding_window)
    if num_splits is not None and (isinstance(num_splits, bool) or not isinstance(num_splits, int)
                                   or not 1 <= num_splits <= 1024):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects num_splits in [1, 1024]")
    return batch, kv_heads


def paged_attention_decode_fp8(query, key_cache, value_cache, context_lens, block_tables, k_scale, v_scale, *,
                               max_context_len, q_scale=None, query_length=1, causal=True, sliding_window=0,
                               sm_scale=None, num_splits=None, out=None, workspace=None, space=None):
    """Forward-only attention over packed E4M3FN KV with per-head multipliers.

    The per-head-scale, packed-cache form of ``paged_attention_decode``, which it calls.

    Q is ``[batch * query_length, query_heads, D]``, BF16 or E4M3FN; D is 64/128.
    K is ``[blocks, kv_heads, D/16, page_size, 16]`` and V is
    ``[blocks, kv_heads, page_size/16, D, 16]``, contiguous E4M3FN.
    ``page_size`` counts cached tokens per physical KV block and is a positive
    multiple of 16 (64 or 128 on sm100); the inner 16 is a separate packing factor. ``block_tables``
    maps each sequence's logical page to a physical block id: token t uses
    entry ``t // page_size`` and within-page offset ``t % page_size``.
    Separate FP32 ``k_scale``/``v_scale`` vectors have one multiplier per KV
    head; FP8 Q requires an FP32 ``q_scale`` per query head. Scale values must be positive
    and finite and inputs finite. This is not E8M0 block-scaled MXFP8.

    ``context_lens`` includes the queries' K/V. Causal queries align with the
    context's final positions; noncausal query sets share the whole cache.
    A positive ``sliding_window`` includes the current key and requires causal
    attention. Empty/fully masked rows produce zero. Context lengths must be
    in ``[0, max_context_len]`` and referenced page ids valid; these device-side
    value preconditions are not copied to the host for inspection.

    Returns contiguous BF16 with Q's shape, before output projection. ``out``
    can supply that allocation. Reuse ``paged_attention_decode_fp8_workspace``
    with the same planning arguments for graph capture. Allocate both before
    capture; workspace planning uses the same query/cache shapes, context
    bound, query length, sliding window and optional split override as attention.
    Automatic batched single-token decode may choose active splits per request
    from device context lengths within a fixed graph/workspace capacity. Short
    requests can bypass split scratch and merge while long requests retain
    partition parallelism. Explicit split counts override this policy. Only the
    ``heuristic`` search space is supported; implementation choices remain private.
    """
    import torch
    batch, kv_heads = _check_fp8_paged_kv(query, key_cache, value_cache, block_tables, max_context_len=max_context_len,
                                          query_length=query_length, sliding_window=sliding_window,
                                          num_splits=num_splits)
    if (context_lens.shape != (batch, ) or context_lens.dtype not in (torch.int32, torch.int64)
            or not context_lens.is_contiguous() or context_lens.device != query.device):
        raise InvalidInput(
            "tlx.ops.paged_attention_decode_fp8 expects integer context_lens [batch] on the query device")
    if not isinstance(causal, bool) or (sliding_window and not causal):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: sliding windows require causal=True")
    if query.dtype == torch.float8_e4m3fn and q_scale is None:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: FP8 Q requires per-query-head q_scale")
    if query.dtype == torch.bfloat16 and q_scale is not None:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8: q_scale applies only to FP8 Q")
    for name, scale, heads in (("k_scale", k_scale, kv_heads), ("v_scale", v_scale, kv_heads), ("q_scale", q_scale,
                                                                                                query.shape[1])):
        if name == "q_scale" and scale is None:
            continue
        if (not isinstance(scale, torch.Tensor) or scale.shape != (heads, ) or scale.dtype != torch.float32
                or scale.device != query.device or not scale.is_contiguous()):
            raise InvalidInput(
                f"tlx.ops.paged_attention_decode_fp8: {name} must be contiguous FP32 [{heads}] on the query device")
    sm_scale = query.shape[2]**-.5 if sm_scale is None else sm_scale
    if not isinstance(sm_scale, (int, float)) or isinstance(sm_scale, bool) or not 0 < sm_scale < math.inf:
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects positive finite sm_scale")
    if out is not None and (out.shape != query.shape or out.dtype != torch.bfloat16 or out.device != query.device
                            or not out.is_contiguous()):
        raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects contiguous BF16 out with Q's shape/device")
    if workspace is not None:
        if not isinstance(workspace, (tuple, list)) or len(workspace) != 2:
            raise InvalidInput("tlx.ops.paged_attention_decode_fp8 workspace must be a partial/LSE pair")
        partial, lse = workspace
        if (not isinstance(partial, torch.Tensor) or not isinstance(lse, torch.Tensor) or partial.ndim != 4
                or lse.ndim != 3 or partial.shape[:2] != query.shape[:2] or partial.shape[-1] != query.shape[-1]
                or partial.shape[:-1] != lse.shape
                or any(t.dtype != torch.float32 or t.device != query.device or not t.is_contiguous()
                       for t in workspace)):
            raise InvalidInput("tlx.ops.paged_attention_decode_fp8 expects contiguous FP32 partial/LSE workspace for Q")
    return paged_attention_decode(query, key_cache, value_cache, context_lens, block_tables, sm_scale=float(sm_scale),
                                  query_length=query_length, sliding_window=sliding_window,
                                  max_context_len=max_context_len, out=out, workspace=workspace, k_descale=k_scale,
                                  v_descale=v_scale, q_descale=q_scale, causal=causal, num_splits=num_splits,
                                  space=space)


def paged_attention_decode_fp8_workspace(query, key_cache, value_cache, block_tables, *, max_context_len,
                                         query_length=1, sliding_window=0, num_splits=None, space=None):
    """Allocate reusable opaque FP32 split buffers, or None for a single split.

    Planning arguments must match ``paged_attention_decode_fp8``. Returned
    capacity shapes are ``[tokens, query_heads, S, D]`` for partial values
    and ``[tokens, query_heads, S]`` for log-sum-exp, where S is at least the
    plan's split count and is chosen by the implementation, so allocate
    workspaces with this call. Both partial values and log-sum-exp retain FP32
    precision; treat their contents as opaque.
    No device metadata values are read back and no quantization or attention
    is run. Allocate this workspace and output before graph capture.
    """
    _check_fp8_paged_kv(query, key_cache, value_cache, block_tables, max_context_len=max_context_len,
                        query_length=query_length, sliding_window=sliding_window, num_splits=num_splits)
    name, invariance = _normalize_space_arg("paged_attention_decode_fp8_workspace", space)
    _check_single_config_space("paged_attention_decode_fp8_workspace", name)
    return paged_attention_decode_workspace(query, key_cache, value_cache, block_tables, query_length=query_length,
                                            sliding_window=sliding_window, max_context_len=max_context_len,
                                            num_splits=num_splits)
