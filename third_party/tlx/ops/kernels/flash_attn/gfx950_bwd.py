"""BF16 Flash-Attention backward kernel families for AMD gfx950.

The internal ``fa_backward`` wrapper supports dense contiguous BF16 D64 tensors
with matching positive batches, Hkv dividing Hq, SQ/SKV at least 256 and
aligned to 64, SQ no larger than 8,388,544, and SKV no larger than 16,777,152.
Bottom-right causal D64 additionally requires SQ no larger than SKV. It also
supports the two validated equal-head configurations in ``SUPPORTED_SHAPES``
and the causal/non-causal HipKittens GQA contract: positive B/Hq/Hkv, Hkv dividing
Hq, N a multiple of 256 from 256 to 16,777,216, and D=128.
``GQA_BENCHMARK_SHAPES`` records the published performance series; it is not an
allow-list. Other configurations are not part of this submission's public
contract yet. Focused tests live in
``python/test/unit/language/test_tlx_amd_fa_bwd_gfx950.py``.

Each launch topology has one stable JIT entry.  Constexpr schedule kwargs pick
the tuned split, persistent, staged, peeled, or hoisted implementation behind
that entry; algorithms with different output ownership or launch counts remain
separate instead of being hidden in one monolithic kernel.

The validated short D128 MFMA/LDS path is opt-in for ``(16,27,200,128)`` through
``TLX_FA_BWD_ENABLE_EXACT_D128=1``.  With no D128 opt-in flag, the older split
path is used.  The other fused D128 short-context kernels are narrow, opt-in
experiments selected by ``TLX_FA_BWD_ENABLE_PERSISTENT_D128=1`` (combined) or
``TLX_FA_BWD_ENABLE_PERSISTENT_D128_PIPE=1`` (async Q/dO pipeline); they are
not production dispatches and currently spill on the generic TLX lowering.
"""

import dataclasses
import math
import os

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..flash_attn_varlen.gfx950_bwd import (
    _bm32_load_dq_k,
    _bm32_load_score_prefix,
    _bm32_load_stat_half,
    _bm32_qdo_stage_slice,
    _store_dq_bm32_native,
    _varlen_gqa_dq_bm32,
    _varlen_gqa_phase_bm32,
)

# Public equal-head correctness contract for this submission. The kernels
# have broader D128 and D256 families internally, but these are the two MHA
# tuples validated end-to-end on gfx950.
SUPPORTED_SHAPES = {
    (16, 27, 200, 128),
    (32, 1, 2600, 256),
}
# Published HipKittens performance series. The supported GQA space is defined
# by _is_supported_gqa_shape rather than limited to these benchmark points.
# Signatures are (batch, query heads, KV heads, sequence, dimension).
GQA_BENCHMARK_SHAPES = {
    (16, 64, 8, 1024, 128),
    (16, 64, 8, 2048, 128),
    (16, 64, 8, 4096, 128),
    (16, 64, 8, 8192, 128),
    (15, 64, 8, 16384, 128),
}
# The D128 kernels launch cdiv(N, 256) programs along grid y, which HIP caps at
# 65536. The cap also keeps every in-head element offset N * D within int32.
_D128_MAX_SEQUENCE = 65536 * 256
_GQA_SHAPE_CONSTRAINT = ("B >= 1, Hq >= 1, Hkv >= 1, Hq % Hkv == 0, "
                         f"256 <= N <= {_D128_MAX_SEQUENCE}, N % 256 == 0, and D == 128")


def _is_supported_gqa_shape(shape):
    """Return whether a (B, Hq, Hkv, N, D) signature matches HipKittens."""
    if len(shape) != 5:
        return False
    batch, hq, hk, n_ctx, head_dim = shape
    return (batch >= 1 and hq >= 1 and hk >= 1 and hq % hk == 0 and 256 <= n_ctx <= _D128_MAX_SEQUENCE
            and n_ctx % 256 == 0 and head_dim == 128)


# Gluon pins CDNA4's 16x16x32 MFMA for these BF16 tiles.  Leaving Triton to
# infer the instruction shape selects 32x32x16 on this checkout, which doubles
# register pressure for the D-sliced kernels and prevents the accumulator from
# using AGPRs on gfx950.
_CDNA4_MATRIX_INSTR_NONKDIM = 16


@triton.jit
def _attn_bwd_preprocess_kernel(
    O,
    DO,
    Delta,
    DQ_ACC,
    LSE,
    LSE_LOG2,
    DK_ACC,
    DV_ACC,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ZERO_DQ: tl.constexpr,
    SCALE_LSE: tl.constexpr,
    ZERO_KV: tl.constexpr,
    NATIVE_LSE: tl.constexpr = False,
    DQ_SLICES: tl.constexpr = 1,
    STATS: tl.constexpr = True,
    ZERO_DQ_TAIL_QUARTER: tl.constexpr = False,
    DQ_TAIL_ACC=None,
):
    batch_head = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    # Keep the per-program offsets below the signed 2-GiB buffer boundary.
    # The B=15, H=64, N=16384 HK stress case crosses that boundary at batch
    # eight when batch/head is folded into a 32-bit element offset.
    tensor_base = batch_head.to(tl.int64) * N * D
    delta_base = batch_head.to(tl.int64) * N
    offsets = rows[:, None] * D + cols[None, :]
    mask = rows[:, None] < N
    if STATS:
        o = tl.load(O + tensor_base + offsets, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(DO + tensor_base + offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(Delta + delta_base + rows, tl.sum(o * do, axis=1), mask=rows < N)
    if ZERO_DQ:
        tl.store(DQ_ACC + tensor_base + offsets, 0.0, mask=mask)
        if DQ_SLICES > 1:
            slice_elems = tl.num_programs(1).to(tl.int64) * N * D
            for slice_index in tl.static_range(1, DQ_SLICES):
                tl.store(DQ_ACC + slice_index * slice_elems + tensor_base + offsets, 0.0, mask=mask)
        if ZERO_DQ_TAIL_QUARTER:
            tail_base = (batch_head.to(tl.int64) - 3) * (N // 4) * D
            tl.store(DQ_TAIL_ACC + tail_base + offsets, 0.0, mask=mask & (rows[:, None] >= N * 3 // 4))
    if ZERO_KV:
        kv_head = batch_head % HQ
        if kv_head < HK:
            kv_base = ((batch_head // HQ).to(tl.int64) * HK + kv_head) * N * D
            tl.store(DK_ACC + kv_base + offsets, 0.0, mask=mask)
            tl.store(DV_ACC + kv_base + offsets, 0.0, mask=mask)
    if STATS and SCALE_LSE:
        lse_values = tl.load(LSE + delta_base + rows, mask=rows < N, other=0.0)
        # Preserve the main kernel's scalar FP32 multiply and rounding boundary.
        # This preprocess kernel contains no MFMA that requires an opaque drain.
        if NATIVE_LSE:
            # gfx1250 needs LLVM to see the VALU producer so it inserts the
            # wait before the dependent buffer store. No fusion is possible
            # in this standalone multiply.
            lse_log2 = lse_values * 1.4426950408889634
        else:
            lse_log2 = tl.inline_asm_elementwise(
                "v_mul_f32_e32 $0, 0x3fb8aa3b, $1;",
                "=v,v",
                [lse_values],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        tl.store(LSE_LOG2 + delta_base + rows, lse_log2, mask=rows < N)


def _run_bwd_preprocess(o, do, delta, dq_acc=None, lse=None, lse_log2=None, *, dk_acc=None, dv_acc=None, block_m=64,
                        native_lse=False, dq_slices=1, dq_tail_acc=None):
    if (lse is None) != (lse_log2 is None):
        raise ValueError("LSE preprocessing requires both input and output buffers")
    if (dk_acc is None) != (dv_acc is None):
        raise ValueError("dK/dV accumulation requires both buffers")
    if dq_tail_acc is not None:
        if dq_acc is None:
            raise ValueError("dQ tail preprocessing requires the first accumulator")
        _validate_dq_tail_accumulator(o, dq_tail_acc)
    batch, heads, n_ctx, head_dim = o.shape
    grid = (triton.cdiv(n_ctx, block_m), batch * heads)
    _attn_bwd_preprocess_kernel[grid](
        o,
        do,
        delta,
        dq_acc if dq_acc is not None else delta,
        lse if lse is not None else delta,
        lse_log2 if lse_log2 is not None else delta,
        dk_acc if dk_acc is not None else delta,
        dv_acc if dv_acc is not None else delta,
        HQ=heads,
        HK=dk_acc.shape[1] if dk_acc is not None else heads,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=block_m,
        ZERO_DQ=dq_acc is not None,
        SCALE_LSE=lse is not None,
        ZERO_KV=dk_acc is not None,
        NATIVE_LSE=native_lse,
        DQ_SLICES=dq_slices,
        ZERO_DQ_TAIL_QUARTER=dq_tail_acc is not None,
        DQ_TAIL_ACC=dq_tail_acc,
        num_warps=4,
    )


def _run_bwd_zero_dq(dq_acc, batch_heads, n_ctx, head_dim, *, block_m, dq_slices, dk_acc=None, dv_acc=None, heads=None,
                     kv_heads=None):
    if (dk_acc is None) != (dv_acc is None):
        raise ValueError("dK/dV accumulation requires both buffers")
    grid = (triton.cdiv(n_ctx, block_m), batch_heads)
    _attn_bwd_preprocess_kernel[grid](
        dq_acc,
        dq_acc,
        dq_acc,
        dq_acc,
        dq_acc,
        dq_acc,
        dk_acc if dk_acc is not None else dq_acc,
        dv_acc if dv_acc is not None else dq_acc,
        HQ=heads if dk_acc is not None else batch_heads,
        HK=kv_heads if dk_acc is not None else batch_heads,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=block_m,
        ZERO_DQ=True,
        SCALE_LSE=False,
        ZERO_KV=dk_acc is not None,
        DQ_SLICES=dq_slices,
        STATS=False,
        num_warps=4,
    )


@triton.jit
def _attn_bwd_dkdv_d128_single_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    batch_head = tl.program_id(1)
    n0 = pid_n * BLOCK
    offs_n = n0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    tensor_base = batch_head * N * D
    row_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    row_mask = offs_n[:, None] < N

    if BLOCK == 32:
        # Gluon's BM32 causal schedule drops the row bit at 32 and uses the
        # phase-shifted [16, 0]/[8, 0] bases.  Keeping those bases out of the
        # BM64 descriptor is required: a row bit beyond the logical tile shape
        # makes the memdesc reinterpret verifier reject the layout.
        shared_offset_bases: tl.constexpr = [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [8, 0],
            [1, 0],
            [2, 0],
            [4, 0],
        ]
    else:
        shared_offset_bases: tl.constexpr = [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ]
    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases([(512, 32)], shared_offset_bases,
                                                                               [BLOCK, D])
    k_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 1, layout=shared_layout)
    v_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 1, layout=shared_layout)
    q_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 1, layout=shared_layout)
    do_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 1, layout=shared_layout)

    # Gluon's BM32 causal schedule uses the same eight-value direct-to-LDS
    # ownership as its rectangular full-attention path.  Keep the older
    # register-staged async load for the BM64 fallback used by other lengths.
    if BLOCK == 32:
        qdo_async_layout: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
            stride=((8, 16, 32, 64, 2048, 1024, 128), (1, 2, 4, 512, 256)),
        )
    else:
        qdo_async_layout: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
            stride=((8, 16, 32, 64, 2048, 1024, 128, 256), (1, 2, 4, 512)),
        )

    if BLOCK == 32:
        if (n0 + BLOCK) > N:
            # As with the Q/dO copies below, masked direct-to-LDS K/V copies
            # leave OOB rows unspecified.  Clear the one tail tile before the
            # async transaction so masked MFMA lanes see numerical zeros.
            tlx.local_store(tlx.local_view(k_buffers, 0), tl.zeros((BLOCK, D), tl.bfloat16))
            tlx.local_store(tlx.local_view(v_buffers, 0), tl.zeros((BLOCK, D), tl.bfloat16))
            tl.debug_barrier()
        kv_offsets = row_ptrs.to(tl.int32)
        kv_offsets = tlx.require_layout(kv_offsets, qdo_async_layout)
        kv_load_mask = tl.broadcast_to(row_mask, kv_offsets.shape)
        kv_load_mask = tlx.require_layout(kv_load_mask, qdo_async_layout)
        k_token = tlx.buffer_load_to_local(tlx.local_view(k_buffers, 0), K, kv_offsets, mask=kv_load_mask)
        v_token = tlx.buffer_load_to_local(tlx.local_view(v_buffers, 0), V, kv_offsets, mask=kv_load_mask)
    else:
        k_token = tlx.async_load(K + row_ptrs, tlx.local_view(k_buffers, 0), mask=row_mask, other=0.0)
        v_token = tlx.async_load(V + row_ptrs, tlx.local_view(v_buffers, 0), mask=row_mask, other=0.0)
    tlx.async_load_commit_group([k_token, v_token])
    kv_wait = tlx.async_load_wait_group(0)
    k_tile = tlx.local_load(tlx.local_view(k_buffers, 0), token=kv_wait)
    v_tile = tlx.local_load(tlx.local_view(v_buffers, 0), token=kv_wait)

    dk = tl.zeros((BLOCK, D), tl.float32)
    dv = tl.zeros((BLOCK, D), tl.float32)
    start_m_block = pid_n if IS_CAUSAL else 0
    num_m_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(start_m_block, num_m_blocks):
        tl.debug_barrier()
        offs_m = m_block * BLOCK + tl.arange(0, BLOCK)
        qdo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
        qdo_mask = offs_m[:, None] < N
        if BLOCK == 32:
            if (m_block + 1) * BLOCK > N:
                # Masked direct-to-LDS copies leave OOB rows untouched. Clear
                # the reused Q/dO tile before the final partial causal block
                # so invalid rows cannot feed 0 * NaN into dP, dV, or dK.
                tlx.local_store(tlx.local_view(q_buffers, 0), tl.zeros((BLOCK, D), tl.bfloat16))
                tlx.local_store(tlx.local_view(do_buffers, 0), tl.zeros((BLOCK, D), tl.bfloat16))
                tl.debug_barrier()
            qdo_offsets = qdo_ptrs.to(tl.int32)
            qdo_offsets = tlx.require_layout(qdo_offsets, qdo_async_layout)
            qdo_load_mask = tl.broadcast_to(qdo_mask, qdo_offsets.shape)
            qdo_load_mask = tlx.require_layout(qdo_load_mask, qdo_async_layout)
            q_token = tlx.buffer_load_to_local(tlx.local_view(q_buffers, 0), Q, qdo_offsets, mask=qdo_load_mask)
            do_token = tlx.buffer_load_to_local(tlx.local_view(do_buffers, 0), DO, qdo_offsets, mask=qdo_load_mask)
        else:
            q_token = tlx.async_load(Q + qdo_ptrs, tlx.local_view(q_buffers, 0), mask=qdo_mask, other=0.0)
            do_token = tlx.async_load(DO + qdo_ptrs, tlx.local_view(do_buffers, 0), mask=qdo_mask, other=0.0)
        tlx.async_load_commit_group([q_token, do_token])
        qdo_wait = tlx.async_load_wait_group(0)
        q_tile = tlx.local_load(tlx.local_view(q_buffers, 0), token=qdo_wait)
        do_tile = tlx.local_load(tlx.local_view(do_buffers, 0), token=qdo_wait)
        q_t = tlx.local_load(tlx.local_trans(tlx.local_view(q_buffers, 0)), token=qdo_wait)
        do_t = tlx.local_load(tlx.local_trans(tlx.local_view(do_buffers, 0)), token=qdo_wait)

        scores_t = tl.dot(k_tile, q_t)
        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = (offs_n[:, None] < N) & (offs_m[None, :] < N)
        if IS_CAUSAL:
            valid = valid & (offs_n[:, None] <= offs_m[None, :])
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)
        dp_t = tl.dot(v_tile, do_t)
        ds_t = p_t * (dp_t - delta[None, :])
        dv = tl.dot(p_t.to(tl.bfloat16), do_tile, dv)
        dk = tl.dot(ds_t.to(tl.bfloat16), q_tile, dk)

    dk *= SM_SCALE
    tl.store(DK + row_ptrs, dk.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + row_ptrs, dv.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _attn_bwd_dkdv_d128_pipeline_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    batch_head = tl.program_id(1)
    n0 = pid_n * BLOCK
    offs_n = n0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    tensor_base = batch_head * N * D
    row_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    row_mask = offs_n[:, None] < N
    k_tile = tl.load(K + row_ptrs, mask=row_mask, other=0.0)
    v_tile = tl.load(V + row_ptrs, mask=row_mask, other=0.0)

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK, D],
    )
    q_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 2, layout=shared_layout)
    do_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 2, layout=shared_layout)

    first_m = tl.arange(0, BLOCK)
    first_ptrs = tensor_base + first_m[:, None] * D + offs_d[None, :]
    first_mask = first_m[:, None] < N
    q_token = tlx.async_load(Q + first_ptrs, tlx.local_view(q_buffers, 0), mask=first_mask, other=0.0)
    do_token = tlx.async_load(DO + first_ptrs, tlx.local_view(do_buffers, 0), mask=first_mask, other=0.0)
    tlx.async_load_commit_group([q_token, do_token])

    dk = tl.zeros((BLOCK, D), tl.float32)
    dv = tl.zeros((BLOCK, D), tl.float32)
    num_m_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(0, num_m_blocks):
        tl.debug_barrier()
        current_slot = m_block % 2
        next_slot = 1 - current_slot
        next_m = (m_block + 1) * BLOCK + tl.arange(0, BLOCK)
        next_ptrs = tensor_base + next_m[:, None] * D + offs_d[None, :]
        next_mask = next_m[:, None] < N
        q_token = tlx.async_load(
            Q + next_ptrs,
            tlx.local_view(q_buffers, next_slot),
            mask=next_mask,
            other=0.0,
        )
        do_token = tlx.async_load(
            DO + next_ptrs,
            tlx.local_view(do_buffers, next_slot),
            mask=next_mask,
            other=0.0,
        )
        tlx.async_load_commit_group([q_token, do_token])
        qdo_wait = tlx.async_load_wait_group(1)

        q_view = tlx.local_view(q_buffers, current_slot)
        do_view = tlx.local_view(do_buffers, current_slot)
        q_tile = tlx.local_load(q_view, token=qdo_wait)
        do_tile = tlx.local_load(do_view, token=qdo_wait)
        q_t = tlx.local_load(tlx.local_trans(q_view), token=qdo_wait)
        do_t = tlx.local_load(tlx.local_trans(do_view), token=qdo_wait)

        offs_m = m_block * BLOCK + tl.arange(0, BLOCK)
        scores_t = tl.dot(k_tile, q_t)
        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = (offs_n[:, None] < N) & (offs_m[None, :] < N)
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)
        dp_t = tl.dot(v_tile, do_t)
        ds_t = p_t * (dp_t - delta[None, :])
        dv = tl.dot(p_t.to(tl.bfloat16), do_tile, dv)
        dk = tl.dot(ds_t.to(tl.bfloat16), q_tile, dk)

    tlx.async_load_wait_group(0)
    dk *= SM_SCALE
    tl.store(DK + row_ptrs, dk.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + row_ptrs, dv.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _attn_bwd_dkdv_d128_rect_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """BM32/BN64 short-context dK/dV port of Gluon's rectangular path.

    The existing TLX pipeline uses one square tile for both ownership axes.
    Gluon's short non-causal winner uses a 32-row Q producer with a 64-row KV
    tile instead: K/V stay resident in registers while the smaller Q/dO ring
    reduces the per-CTA live range.  This kernel keeps the same arithmetic and
    async ring, but makes M and N independent so that schedule can be selected
    without changing the 64x64 dQ owner.
    """
    tl.static_assert(BLOCK_M == 32)
    tl.static_assert(BLOCK_N == 64)
    tl.static_assert(D == 128)
    tl.static_assert(not IS_CAUSAL)
    tl.static_assert(0 < N)
    pid_n = tl.program_id(0)
    batch_head = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    tensor_base = batch_head * N * D
    row_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    row_mask = offs_n[:, None] < N
    k_tile = tl.load(K + row_ptrs, mask=row_mask, other=0.0)
    v_tile = tl.load(V + row_ptrs, mask=row_mask, other=0.0)

    # BM32's phase-shifted row bases match Gluon's two/four-wave descriptor;
    # the [32, 0] basis used by BM64 is outside this logical tile.
    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [8, 0],
            [1, 0],
            [2, 0],
            [4, 0],
        ],
        [BLOCK_M, D],
    )
    q_buffers = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=shared_layout)
    do_buffers = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=shared_layout)

    # Match Gluon's CDNA4 direct-to-LDS ownership for BM32/D128.  The register
    # layout gives every lane an 8-value contiguous vector while the two warp
    # bits cover the row dimension.  Keeping offsets in this explicit layout
    # lets gfx950 issue a coalesced global->LDS transaction without first
    # materializing a register-side Q/dO tile.
    qdo_async_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((8, 16, 32, 64, 2048, 1024, 128, 256), (1, 2, 4, 512)),
    )
    zero_qdo = tlx.require_layout(tl.zeros((BLOCK_M, D), tl.bfloat16), qdo_async_layout)

    first_m = tl.arange(0, BLOCK_M)
    first_mask = first_m[:, None] < N
    first_offsets = (tensor_base + first_m[:, None] * D + offs_d[None, :]).to(tl.int32)
    first_offsets = tlx.require_layout(first_offsets, qdo_async_layout)
    first_load_mask = tl.broadcast_to(first_mask, first_offsets.shape)
    first_load_mask = tlx.require_layout(first_load_mask, qdo_async_layout)
    q_token = tlx.buffer_load_to_local(tlx.local_view(q_buffers, 0), Q, first_offsets, mask=first_load_mask)
    do_token = tlx.buffer_load_to_local(tlx.local_view(do_buffers, 0), DO, first_offsets, mask=first_load_mask)
    tlx.async_load_commit_group([q_token, do_token])

    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    num_m_blocks: tl.constexpr = tl.cdiv(N, BLOCK_M)
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(0, num_m_blocks):
        tl.debug_barrier()
        current_slot = m_block % 2
        next_slot = 1 - current_slot
        next_m = (m_block + 1) * BLOCK_M + tl.arange(0, BLOCK_M)
        next_mask = next_m[:, None] < N
        if ((m_block + 1) * BLOCK_M + BLOCK_M) > N:
            # Initialize padding in the reused slot before the next Q/dO copy.
            # Its masked rows also use explicit zero fill so the score/dP
            # products cannot observe stale values.
            tlx.local_store(tlx.local_view(q_buffers, next_slot), tl.zeros((BLOCK_M, D), tl.bfloat16))
            tlx.local_store(tlx.local_view(do_buffers, next_slot), tl.zeros((BLOCK_M, D), tl.bfloat16))
            tl.debug_barrier()
        next_offsets = (tensor_base + next_m[:, None] * D + offs_d[None, :]).to(tl.int32)
        next_offsets = tlx.require_layout(next_offsets, qdo_async_layout)
        next_load_mask = tl.broadcast_to(next_mask, next_offsets.shape)
        next_load_mask = tlx.require_layout(next_load_mask, qdo_async_layout)
        next_q_token = tlx.buffer_load_to_local(tlx.local_view(q_buffers, next_slot), Q, next_offsets,
                                                mask=next_load_mask, other=zero_qdo)
        next_do_token = tlx.buffer_load_to_local(tlx.local_view(do_buffers, next_slot), DO, next_offsets,
                                                 mask=next_load_mask, other=zero_qdo)
        tlx.async_load_commit_group([next_q_token, next_do_token])
        qdo_wait = tlx.async_load_wait_group(1)

        q_view = tlx.local_view(q_buffers, current_slot)
        do_view = tlx.local_view(do_buffers, current_slot)
        q_tile = tlx.local_load(q_view, token=qdo_wait)
        do_tile = tlx.local_load(do_view, token=qdo_wait)
        q_t = tlx.local_load(tlx.local_trans(q_view), token=qdo_wait)
        do_t = tlx.local_load(tlx.local_trans(do_view), token=qdo_wait)

        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        scores_t = tl.dot(k_tile, q_t)
        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = (offs_n[:, None] < N) & (offs_m[None, :] < N)
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)
        dp_t = tl.dot(v_tile, do_t)
        ds_t = p_t * (dp_t - delta[None, :])
        dv = tl.dot(p_t.to(tl.bfloat16), do_tile, dv)
        dk = tl.dot(ds_t.to(tl.bfloat16), q_tile, dk)

    tlx.async_load_wait_group(0)
    dk *= SM_SCALE
    tl.store(DK + row_ptrs, dk.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + row_ptrs, dv.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _attn_bwd_dkdv_d128_split_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PIPELINED: tl.constexpr,
    RECTANGULAR: tl.constexpr,
):
    """Stable KV-owned D128 split entry configured by schedule kwargs."""
    if PIPELINED:
        if RECTANGULAR:
            _attn_bwd_dkdv_d128_rect_impl(
                Q,
                K,
                V,
                DO,
                LSE,
                Delta,
                DK,
                DV,
                SM_SCALE,
                IS_CAUSAL,
                N,
                D,
                BLOCK_M,
                BLOCK_N,
            )
        else:
            tl.static_assert(BLOCK_M == BLOCK_N)
            _attn_bwd_dkdv_d128_pipeline_impl(
                Q,
                K,
                V,
                DO,
                LSE,
                Delta,
                DK,
                DV,
                SM_SCALE,
                IS_CAUSAL,
                N,
                D,
                BLOCK_N,
            )
    else:
        tl.static_assert(not RECTANGULAR and BLOCK_M == BLOCK_N)
        _attn_bwd_dkdv_d128_single_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            BLOCK_N,
        )


@triton.jit
def _attn_bwd_dq_d128_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    batch_head = tl.program_id(1)
    m0 = pid_m * BLOCK
    offs_m = m0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    tensor_base = batch_head * N * D
    qdo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
    qdo_mask = offs_m[:, None] < N
    q_tile = tl.load(Q + qdo_ptrs, mask=qdo_mask, other=0.0)
    do_tile = tl.load(DO + qdo_ptrs, mask=qdo_mask, other=0.0)
    lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
    delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK, D],
    )
    k_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 1, layout=shared_layout)
    v_buffers = tlx.local_alloc((BLOCK, D), tl.bfloat16, 1, layout=shared_layout)
    dq = tl.zeros((BLOCK, D), tl.float32)
    num_n_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    end_n_block = pid_m + 1 if IS_CAUSAL else num_n_blocks
    log2e: tl.constexpr = 1.4426950408889634

    for n_block in range(0, end_n_block):
        tl.debug_barrier()
        offs_n = n_block * BLOCK + tl.arange(0, BLOCK)
        kv_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
        kv_mask = offs_n[:, None] < N
        k_token = tlx.async_load(K + kv_ptrs, tlx.local_view(k_buffers, 0), mask=kv_mask, other=0.0)
        v_token = tlx.async_load(V + kv_ptrs, tlx.local_view(v_buffers, 0), mask=kv_mask, other=0.0)
        tlx.async_load_commit_group([k_token, v_token])
        kv_wait = tlx.async_load_wait_group(0)
        k_tile = tlx.local_load(tlx.local_view(k_buffers, 0), token=kv_wait)
        k_t = tlx.local_load(tlx.local_trans(tlx.local_view(k_buffers, 0)), token=kv_wait)
        v_t = tlx.local_load(tlx.local_trans(tlx.local_view(v_buffers, 0)), token=kv_wait)

        scores = tl.dot(q_tile, k_t)
        scores = scores * (SM_SCALE * log2e) - lse[:, None] * log2e
        valid = (offs_m[:, None] < N) & (offs_n[None, :] < N)
        if IS_CAUSAL:
            valid = valid & (offs_n[None, :] <= offs_m[:, None])
        scores = tl.where(valid, scores, float("-inf"))
        p = tl.math.exp2(scores)
        dp = tl.dot(do_tile, v_t)
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k_tile, dq)

    dq *= SM_SCALE
    tl.store(DQ + qdo_ptrs, dq.to(tl.bfloat16), mask=qdo_mask)


# TODO: Revisit or remove this generic persistent variant once TLX can express
# the CDNA4 Gluon ownership without the current register spills. It is kept
# only as an opt-in correctness/performance experiment; split D128 remains the
# default and the exact MFMA/LDS route is the measured path.
@triton.jit
def _attn_bwd_dkdv_dq_d128_persistent_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fuse D128 dK/dV and dQ for one short, MHA sequence.

    BLOCK_N covers the complete supported short sequence. K/V are loaded once
    into LDS, while each BM16 Q/dO tile produces dS, dQ, dK, and dV. The
    launch uses eight warps because TLX's generic blocked layout otherwise
    spills the full 256-row K/V image on gfx950. This is retained as an
    experimental comparison path; the split implementation is faster on the
    current compiler and remains the default dispatch.
    """
    tl.static_assert(BLOCK_M == 16)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(D == 128)
    tl.static_assert(0 < N and N <= BLOCK_N)
    batch_head = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    tensor_base = batch_head * N * D

    kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(1024, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_N, D],
    )
    k_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    v_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)

    key_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    key_mask = offs_n[:, None] < N
    k_token = tlx.async_load(K + key_ptrs, tlx.local_view(k_buffer, 0), mask=key_mask, other=0.0)
    v_token = tlx.async_load(V + key_ptrs, tlx.local_view(v_buffer, 0), mask=key_mask, other=0.0)
    tlx.async_load_commit_group([k_token, v_token])
    kv_wait = tlx.async_load_wait_group(0)
    k_tile = tlx.local_load(tlx.local_view(k_buffer, 0), token=kv_wait)
    v_tile = tlx.local_load(tlx.local_view(v_buffer, 0), token=kv_wait)

    num_m_blocks: tl.constexpr = tl.cdiv(N, BLOCK_M)
    log2e: tl.constexpr = 1.4426950408889634

    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    for m_block in range(0, num_m_blocks):
        tl.debug_barrier()
        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        qdo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
        qdo_mask = offs_m[:, None] < N
        # A 16-row local-transpose layout is not representable by the current
        # four-warp TLX inference.  Direct register loads preserve the short
        # tile schedule while K/V stream through the resident LDS buffer.
        q_tile = tl.load(Q + qdo_ptrs, mask=qdo_mask, other=0.0)
        do_tile = tl.load(DO + qdo_ptrs, mask=qdo_mask, other=0.0)
        q_t = tl.trans(q_tile)
        do_t = tl.trans(do_tile)
        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = tl.dot(k_tile, q_t)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = key_mask & (offs_m[None, :] < N)
        if IS_CAUSAL:
            valid = valid & (offs_n[:, None] <= offs_m[None, :])
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)
        dp_t = tl.dot(v_tile, do_t)
        ds_t = p_t * (dp_t - delta[None, :])
        ds_bf16 = ds_t.to(tl.bfloat16)

        dq_part = tl.dot(tl.trans(ds_bf16), k_tile) * SM_SCALE
        tl.store(DQ + qdo_ptrs, dq_part.to(tl.bfloat16), mask=qdo_mask)

        dv = tl.dot(p_t.to(tl.bfloat16), do_tile, dv)
        dk = tl.dot(ds_bf16, q_tile, dk)

    dk *= SM_SCALE
    tl.store(DK + key_ptrs, dk.to(tl.bfloat16), mask=key_mask)
    tl.store(DV + key_ptrs, dv.to(tl.bfloat16), mask=key_mask)


# TODO: Re-benchmark this async-ring variant after generic TLX register
# allocation and LDS layout inference improve. Promote it only if it becomes
# competitive with the exact or split D128 route; otherwise remove the
# experiment and its flag together with the combined persistent variant.
@triton.jit
def _attn_bwd_dkdv_dq_d128_persistent_pipeline_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Async-pipelined variant of the short persistent D128 experiment.

    K/V stay resident in one LDS tile. Q and dO use a two-slot async ring, so
    the next BM16 global copy overlaps the current score/dP/dQ/dK/dV MFMA
    chain. This is intentionally a separate opt-in experiment: the measured
    split path remains the production default until this schedule wins.
    """
    tl.static_assert(BLOCK_M == 16)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(D == 128)
    tl.static_assert(0 < N and N <= BLOCK_N)
    batch_head = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    tensor_base = batch_head * N * D
    key_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    key_mask = offs_n[:, None] < N

    kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(1024, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_N, D],
    )
    qdo_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [8, 0],
            [4, 0],
            [1, 0],
            [2, 0],
        ],
        [BLOCK_M, D],
    )
    k_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    v_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    q_buffers = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=qdo_layout)
    do_buffers = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=qdo_layout)

    k_token = tlx.async_load(K + key_ptrs, tlx.local_view(k_buffer, 0), mask=key_mask, other=0.0)
    v_token = tlx.async_load(V + key_ptrs, tlx.local_view(v_buffer, 0), mask=key_mask, other=0.0)
    tlx.async_load_commit_group([k_token, v_token])
    kv_wait = tlx.async_load_wait_group(0)
    k_tile = tlx.local_load(tlx.local_view(k_buffer, 0), token=kv_wait)
    v_tile = tlx.local_load(tlx.local_view(v_buffer, 0), token=kv_wait)

    first_m = tl.arange(0, BLOCK_M)
    first_ptrs = tensor_base + first_m[:, None] * D + offs_d[None, :]
    first_mask = first_m[:, None] < N
    q_token = tlx.async_load(Q + first_ptrs, tlx.local_view(q_buffers, 0), mask=first_mask, other=0.0)
    do_token = tlx.async_load(DO + first_ptrs, tlx.local_view(do_buffers, 0), mask=first_mask, other=0.0)
    tlx.async_load_commit_group([q_token, do_token])

    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    num_m_blocks: tl.constexpr = tl.cdiv(N, BLOCK_M)
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(0, num_m_blocks):
        current_slot = m_block % 2
        next_slot = 1 - current_slot
        next_m = (m_block + 1) * BLOCK_M + tl.arange(0, BLOCK_M)
        next_ptrs = tensor_base + next_m[:, None] * D + offs_d[None, :]
        next_mask = next_m[:, None] < N
        next_q_token = tlx.async_load(
            Q + next_ptrs,
            tlx.local_view(q_buffers, next_slot),
            mask=next_mask,
            other=0.0,
        )
        next_do_token = tlx.async_load(
            DO + next_ptrs,
            tlx.local_view(do_buffers, next_slot),
            mask=next_mask,
            other=0.0,
        )
        tlx.async_load_commit_group([next_q_token, next_do_token])
        qdo_wait = tlx.async_load_wait_group(1)

        q_view = tlx.local_view(q_buffers, current_slot)
        do_view = tlx.local_view(do_buffers, current_slot)
        q_tile = tlx.local_load(q_view, token=qdo_wait)
        do_tile = tlx.local_load(do_view, token=qdo_wait)
        q_t = tlx.local_load(tlx.local_trans(q_view), token=qdo_wait)
        do_t = tlx.local_load(tlx.local_trans(do_view), token=qdo_wait)

        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = tl.dot(k_tile, q_t)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = key_mask & (offs_m[None, :] < N)
        if IS_CAUSAL:
            valid = valid & (offs_n[:, None] <= offs_m[None, :])
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)
        dp_t = tl.dot(v_tile, do_t)
        ds_t = p_t * (dp_t - delta[None, :])
        ds_bf16 = ds_t.to(tl.bfloat16)

        dq_part = tl.dot(tl.trans(ds_bf16), k_tile) * SM_SCALE
        qdo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
        tl.store(DQ + qdo_ptrs, dq_part.to(tl.bfloat16), mask=offs_m[:, None] < N)

        dv = tl.dot(p_t.to(tl.bfloat16), do_tile, dv)
        dk = tl.dot(ds_bf16, q_tile, dk)

    tlx.async_load_wait_group(0)
    dk *= SM_SCALE
    tl.store(DK + key_ptrs, dk.to(tl.bfloat16), mask=key_mask)
    tl.store(DV + key_ptrs, dv.to(tl.bfloat16), mask=key_mask)


@triton.jit
def _attn_bwd_gqa_issue_qdo_async(
    q_outer,
    do_outer,
    lse_outer,
    delta_outer,
    Q,
    DO,
    LSE,
    Delta,
    off_h_kv,
    pid_n,
    step,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUTER_M: tl.constexpr,
    ASYNC_LAYOUT: tl.constexpr,
    STATS_ASYNC_LAYOUT: tl.constexpr,
    Q_BATCH_FITS_BUFFER: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    """Map a compact step to one absolute Q/dO/stats tile and issue it."""
    buffer_base_alignment_bytes: tl.constexpr = 16
    group_size: tl.constexpr = HQ // HK
    n_outer_blocks: tl.constexpr = N // OUTER_M
    first_outer_block = pid_n * (BLOCK_N // OUTER_M) if IS_CAUSAL else 0
    active_outer_blocks = n_outer_blocks - first_outer_block
    total_outer_steps = group_size * active_outer_blocks
    if IS_CAUSAL and HQ != HK and N >= 2048:
        # A prefetch advances by at most two steps beyond the interval.
        # GQA has at least two heads per KV head, so one subtraction wraps it.
        refill_step = tl.where(step >= total_outer_steps, step - total_outer_steps, step).to(tl.uint32)
        active_unsigned = active_outer_blocks.to(tl.uint32)
        group_idx = (refill_step // active_unsigned).to(tl.int32)
        outer_block = first_outer_block + (refill_step % active_unsigned).to(tl.int32)
    else:
        refill_step = step % total_outer_steps
        group_idx = refill_step // active_outer_blocks
        outer_block = first_outer_block + refill_step % active_outer_blocks
    off_h_q = off_h_kv * group_size + group_idx

    outer_slice = tl.arange(0, OUTER_M // BLOCK_M)
    inner_m = tlx.rematerialized_range(0, BLOCK_M, 10, placement=step)
    offs_d = tlx.rematerialized_range(0, D, 11, placement=step)
    if Q_BATCH_FITS_BUFFER:
        offs_m = outer_block * OUTER_M + outer_slice[:, None] * BLOCK_M + inner_m[None, :]
        q_base = off_h_q * N * D
        qdo_offsets = (q_base + offs_m[:, :, None] * D + offs_d[None, None, :]).to(tl.int32)
        stats_base = off_h_q * N
        stats_offsets = (stats_base + outer_block * OUTER_M + tl.arange(0, OUTER_M)).to(tl.int32)
        qdo_offsets = tlx.require_layout(qdo_offsets, ASYNC_LAYOUT, pin=False)
        stats_offsets = tlx.require_layout(stats_offsets, STATS_ASYNC_LAYOUT, pin=False)
        q_token = tlx.buffer_load_to_local(q_outer, Q, qdo_offsets)
        tlx.async_load_commit_group([q_token])
        lse_token = tlx.buffer_load_to_local(lse_outer, LSE, stats_offsets)
        delta_token = tlx.buffer_load_to_local(delta_outer, Delta, stats_offsets)
        do_token = tlx.buffer_load_to_local(do_outer, DO, qdo_offsets)
        tlx.async_load_commit_group([lse_token, delta_token, do_token])
    else:
        offs_m = outer_slice[:, None] * BLOCK_M + inner_m[None, :]
        q_outer_base = (off_h_q.to(tl.int64) * N + outer_block * OUTER_M) * D
        qdo_offsets = (offs_m[:, :, None] * D + offs_d[None, None, :]).to(tl.int32)
        stats_outer_base = off_h_q.to(tl.int64) * N + outer_block * OUTER_M
        stats_offsets = tl.arange(0, OUTER_M).to(tl.int32)
        qdo_offsets = tlx.require_layout(qdo_offsets, ASYNC_LAYOUT, pin=False)
        stats_offsets = tlx.require_layout(stats_offsets, STATS_ASYNC_LAYOUT, pin=False)
        q_outer_ptr = tl.multiple_of(Q + q_outer_base, buffer_base_alignment_bytes)
        do_outer_ptr = tl.multiple_of(DO + q_outer_base, buffer_base_alignment_bytes)
        lse_outer_ptr = tl.multiple_of(LSE + stats_outer_base, buffer_base_alignment_bytes)
        delta_outer_ptr = tl.multiple_of(Delta + stats_outer_base, buffer_base_alignment_bytes)
        q_token = tlx.buffer_load_to_local(q_outer, q_outer_ptr, qdo_offsets)
        tlx.async_load_commit_group([q_token])
        lse_token = tlx.buffer_load_to_local(lse_outer, lse_outer_ptr, stats_offsets)
        delta_token = tlx.buffer_load_to_local(delta_outer, delta_outer_ptr, stats_offsets)
        do_token = tlx.buffer_load_to_local(do_outer, do_outer_ptr, qdo_offsets)
        tlx.async_load_commit_group([lse_token, delta_token, do_token])


@triton.jit
def _attn_bwd_gqa_load_qdo_slice(
    q_tiles,
    do_tiles,
    phase,
):
    """Select one 16-row Q/dO slice without starting wide operand loads."""
    q_slice = tlx.local_view(q_tiles, phase)
    do_slice = tlx.local_view(do_tiles, phase)
    return q_slice, do_slice


@triton.jit
def _attn_bwd_gqa_dv_fragmented_half(
    dv_lhs,
    dv_rhs,
    dv,
    MMA_ND: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    FIRST_HALF: tl.constexpr,
):
    """Update four dV fragments while preserving the native VGPR bank."""
    dv_lhs = tlx.require_layout(dv_lhs, P_ND_LAYOUT, pin=False)
    dv_rhs = tlx.require_layout(dv_rhs, Q_OUT_LAYOUT, pin=False)
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    lhs0 = tlx.extract_slice(dv_lhs, [128, 16], [0, 0])
    lhs1 = tlx.extract_slice(dv_lhs, [128, 16], [128, 0])
    rhs0 = tlx.extract_slice(dv_rhs, [16, 32], [0, 0])
    rhs1 = tlx.extract_slice(dv_rhs, [16, 32], [0, 32])
    rhs2 = tlx.extract_slice(dv_rhs, [16, 32], [0, 64])
    rhs3 = tlx.extract_slice(dv_rhs, [16, 32], [0, 96])

    c00 = tlx.extract_slice(dv, [128, 32], [0, 0])
    c10 = tlx.extract_slice(dv, [128, 32], [128, 0])
    c01 = tlx.extract_slice(dv, [128, 32], [0, 32])
    c11 = tlx.extract_slice(dv, [128, 32], [128, 32])
    c02 = tlx.extract_slice(dv, [128, 32], [0, 64])
    c12 = tlx.extract_slice(dv, [128, 32], [128, 64])
    c03 = tlx.extract_slice(dv, [128, 32], [0, 96])
    c13 = tlx.extract_slice(dv, [128, 32], [128, 96])

    if FIRST_HALF:
        c00 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs0,
            c00,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
        c10 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs0,
            c10,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
        c01 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs1,
            c01,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
        c11 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs1,
            c11,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
    else:
        c02 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs2,
            c02,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
        c12 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs2,
            c12,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
        c03 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs3,
            c03,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )
        c13 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs3,
            c13,
            accumulator_role="persistent",
            accumulator_register_class="vgpr",
        )

    row0 = tl.cat(
        tl.cat(c00, c01, dim=1),
        tl.cat(c02, c03, dim=1),
        dim=1,
    )
    row1 = tl.cat(
        tl.cat(c10, c11, dim=1),
        tl.cat(c12, c13, dim=1),
        dim=1,
    )
    new_dv = tl.cat(row0, row1, dim=0)
    return tlx.require_layout(new_dv, MMA_ND, pin=False)


@triton.jit
def _attn_bwd_gqa_front(
    dv,
    q_slice,
    do_slice,
    k_buffer,
    v_operand,
    ds_stage,
    lse_values,
    delta_values,
    pid_n,
    step,
    SM_SCALE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    MMA_NM: tl.constexpr,
    MMA_ND: tl.constexpr,
    K_NM_LAYOUT: tl.constexpr,
    QT_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    UPDATE_DV_FIRST_HALF: tl.constexpr = True,
    MASK_CAUSAL: tl.constexpr = None,
    SCALE_LSE_IN_MAIN: tl.constexpr = False,
    EARLY_Q_OUT: tl.constexpr = False,
):
    """Publish current dS to LDS and optionally update the first dV fragments."""
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    v_operand = tlx.require_layout(v_operand, K_NM_LAYOUT, pin=False)
    k_nm = tlx.local_load(
        k_buffer,
        layout=K_NM_LAYOUT,
        relaxed=True,
    )
    q_t = tlx.local_load(
        tlx.local_trans(q_slice),
        layout=QT_LAYOUT,
        relaxed=True,
    )
    scores = tl.dot(
        k_nm,
        q_t,
        tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=MMA_NM),
    )
    scores = tlx.amd_register_resident(scores, register_class="vgpr", registers_per_group=16)
    if IS_CAUSAL:
        # Mask after scaling so custom zero or negative scales cannot turn an
        # invalid raw-score sentinel into a NaN or a finite probability.
        lse_log2 = lse_values
        if SCALE_LSE_IN_MAIN:
            lse_log2 = tlx.require_layout(
                lse_values * 1.4426950408889634,
                tlx.slice_layout(MMA_NM, 0),
                pin=False,
            )
            lse_log2 = tlx.amd_register_resident(
                lse_log2,
                register_class="vgpr",
                registers_per_group=2,
            )
        lse_full = tlx.require_layout(
            tl.broadcast_to(lse_log2[None, :], (BLOCK_N, BLOCK_M)),
            MMA_NM,
            pin=False,
        )
        scale_full = tlx.require_layout(
            tl.full(
                (BLOCK_N, BLOCK_M),
                SM_SCALE * 1.4426950408889634,
                tl.float32,
            ),
            MMA_NM,
            pin=False,
        )
        scaled_scores = tl.fma(scores, scale_full, -lse_full)
        n_m_blocks: tl.constexpr = N // BLOCK_M
        m_block = step % n_m_blocks
        query_fragment = m_block - pid_n * (BLOCK_N // BLOCK_M)
        mask_this_tile = query_fragment < BLOCK_N // BLOCK_M if MASK_CAUSAL is None else MASK_CAUSAL
        if mask_this_tile:
            offs_n = pid_n * BLOCK_N + tlx.rematerialized_range(0, BLOCK_N, 32, placement=step)
            offs_m = m_block * BLOCK_M + tlx.rematerialized_range(0, BLOCK_M, 33, placement=step)
            valid = offs_n[:, None] <= offs_m[None, :]
            valid = tlx.require_layout(valid, MMA_NM, pin=False)
            neg_inf = tlx.require_layout(
                tl.full((BLOCK_N, BLOCK_M), float("-inf"), dtype=tl.float32),
                MMA_NM,
                pin=False,
            )
            scaled_scores = tl.where(valid, scaled_scores, neg_inf)
            scaled_scores = tlx.require_layout(scaled_scores, MMA_NM, pin=False)
    if EARLY_Q_OUT:
        q_out = tlx.local_load(q_slice, layout=Q_OUT_LAYOUT, relaxed=True)
        q_out = tlx.amd_register_resident(q_out, register_class="vgpr", registers_per_group=4)

    do_t = tlx.local_load(
        tlx.local_trans(do_slice),
        layout=QT_LAYOUT,
        relaxed=True,
    )
    dp = tl.dot(
        v_operand,
        do_t,
        tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=MMA_NM),
    )
    dp = tlx.amd_register_resident(dp, register_class="vgpr", registers_per_group=16)

    if not EARLY_Q_OUT:
        q_out = tlx.local_load(q_slice, layout=Q_OUT_LAYOUT, relaxed=True)
        q_out = tlx.amd_register_resident(q_out, register_class="vgpr", registers_per_group=4)
    do_out = tlx.local_load(do_slice, layout=Q_OUT_LAYOUT, relaxed=True)
    if not IS_CAUSAL:
        # GQA preprocessing supplies rounded log2 LSE. MHA keeps the native
        # multiply here, with an identity pin preserving its FP32 boundary.
        lse_log2 = lse_values
        if SCALE_LSE_IN_MAIN:
            lse_log2 = tlx.require_layout(
                lse_values * 1.4426950408889634,
                tlx.slice_layout(MMA_NM, 0),
                pin=False,
            )
            lse_log2 = tlx.amd_register_resident(
                lse_log2,
                register_class="vgpr",
                registers_per_group=2,
            )
        # These are soft requirements. Layout propagation does not yet infer
        # the score MFMA layout for broadcast/full operands from elementwise users.
        lse_full = tlx.require_layout(
            tl.broadcast_to(lse_log2[None, :], (BLOCK_N, BLOCK_M)),
            MMA_NM,
            pin=False,
        )
        scale_full = tlx.require_layout(
            tl.full(
                (BLOCK_N, BLOCK_M),
                SM_SCALE * 1.4426950408889634,
                tl.float32,
            ),
            MMA_NM,
            pin=False,
        )
        scaled_scores = tl.fma(scores, scale_full, -lse_full)
    p = tl.math.exp2(scaled_scores)
    delta_full = tlx.require_layout(
        tl.broadcast_to(delta_values[None, :], (BLOCK_N, BLOCK_M)),
        MMA_NM,
        pin=False,
    )
    ds = p * (dp - delta_full)

    p_nd = tl.reshape(p.to(tl.bfloat16), (2, 2, 2, 2, 16, BLOCK_M))
    p_nd = tl.permute(p_nd, (0, 2, 3, 1, 4, 5))
    p_nd = tl.reshape(p_nd, (BLOCK_N, BLOCK_M))
    p_nd = tlx.require_layout(p_nd, P_ND_LAYOUT, pin=False)
    ds_bf16 = ds.to(tl.bfloat16)
    tlx.local_store(ds_stage, tl.trans(ds_bf16))
    ds_nd = tl.reshape(ds_bf16, (2, 2, 2, 2, 16, BLOCK_M))
    ds_nd = tl.permute(ds_nd, (0, 2, 3, 1, 4, 5))
    ds_nd = tl.reshape(ds_nd, (BLOCK_N, BLOCK_M))
    ds_nd = tlx.require_layout(ds_nd, P_ND_LAYOUT, pin=False)

    if UPDATE_DV_FIRST_HALF:
        dv = _attn_bwd_gqa_dv_fragmented_half(
            p_nd,
            do_out,
            dv,
            MMA_ND,
            P_ND_LAYOUT,
            Q_OUT_LAYOUT,
            True,
        )

    return dv, ds_nd, q_out, p_nd, do_out


@triton.jit
def _attn_bwd_gqa_store_dq_native(
    dq,
    DQ_ACC,
    off_h_kv,
    step,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MMA_MD: tl.constexpr,
    Q_BATCH_FITS_BUFFER: tl.constexpr,
):
    """Accumulate one dQ partial in the native MFMA ownership."""
    buffer_base_alignment_bytes: tl.constexpr = 16
    group_size: tl.constexpr = HQ // HK
    n_m_blocks: tl.constexpr = N // BLOCK_M
    group_idx = step // n_m_blocks
    m_block = step % n_m_blocks
    off_h_q = off_h_kv * group_size + group_idx
    start_m = m_block * BLOCK_M

    dq = tlx.require_layout(dq, MMA_MD, pin=False)
    dq_scale = tlx.require_layout(
        tl.full((BLOCK_M, D), SM_SCALE, dtype=tl.float32),
        MMA_MD,
        pin=False,
    )
    dq = dq * dq_scale
    local_m = tlx.rematerialized_range(0, BLOCK_M, 14, placement=step)
    offs_d = tlx.rematerialized_range(0, D, 13, placement=step)
    d_swizzled = ((offs_d & 1)
                  | ((offs_d & 2) << 6)
                  | ((offs_d & 12) << 3)
                  | ((offs_d & 48) << 5)
                  | ((offs_d & 64) << 2))
    if Q_BATCH_FITS_BUFFER:
        row_base = off_h_q * N + start_m
        swizzled = (row_base * D + ((local_m[:, None] << 1) | d_swizzled[None, :])).to(tl.int32)
        swizzled = tl.max_contiguous(swizzled, [1, 2])
        swizzled = tlx.require_layout(swizzled, MMA_MD, pin=False)
        tlx.buffer_atomic_add(
            DQ_ACC,
            swizzled,
            dq.to(tl.bfloat16),
            sem="relaxed",
            contiguity=2,
        )
    else:
        dq_ptr = tl.multiple_of(
            DQ_ACC + (off_h_q.to(tl.int64) * N + start_m) * D,
            buffer_base_alignment_bytes,
        )
        swizzled = ((local_m[:, None] << 1) | d_swizzled[None, :]).to(tl.int32)
        swizzled = tl.max_contiguous(swizzled, [1, 2])
        swizzled = tlx.require_layout(swizzled, MMA_MD, pin=False)
        tlx.buffer_atomic_add(
            dq_ptr,
            swizzled,
            dq.to(tl.bfloat16),
            sem="relaxed",
            contiguity=2,
        )


@triton.jit
def _attn_bwd_gqa_dq_prefetched(
    prev_ds,
    ds0,
    ds1,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    COORDINATE_GROUP: tl.constexpr = None,
    ds2_prefetched=None,
    PREFETCH_DS2: tl.constexpr = False,
):
    """Reduce eight K=32 bands into two independent native dQ chains."""
    ds0 = tlx.require_layout(ds0, DS_MD_LAYOUT, pin=False)
    ds1 = tlx.require_layout(ds1, DS_MD_LAYOUT, pin=False)
    k_resident_lo = tlx.require_layout(k_resident_lo, K_MD_LAYOUT, pin=False)
    k_resident_mid = tlx.require_layout(k_resident_mid, K_MD_LAYOUT, pin=False)
    k_resident_band6 = tlx.require_layout(k_resident_band6, K_MD_LAYOUT, pin=False)
    v_resident = tlx.require_layout(v_resident, V_LAYOUT, pin=False)
    dq0 = tlx.zeros((16, 64), tl.float32, layout=MMA_MD)
    dq1 = tlx.zeros((16, 64), tl.float32, layout=MMA_MD)

    if PREFETCH_DS2:
        ds2 = ds2_prefetched
    else:
        ds2 = tlx.local_load(
            tlx.local_slice(prev_ds, [0, 64], [16, 32]),
            layout=DS_MD_LAYOUT,
            relaxed=True,
            rematerialize_coordinates_group=COORDINATE_GROUP,
        )
    k7 = tlx.local_load(
        tlx.local_slice(k_buffer, [224, 0], [32, 128]),
        layout=K_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k00 = tlx.extract_slice(k_resident_lo, [32, 64], [0, 0])
    k01 = tlx.extract_slice(k_resident_lo, [32, 64], [0, 64])
    k10 = tlx.extract_slice(k_resident_lo, [32, 64], [32, 0])
    k11 = tlx.extract_slice(k_resident_lo, [32, 64], [32, 64])
    dq0 = tlx.amd_scheduled_mfma(
        ds0,
        k00,
        dq0,
        resident_operand=1,
        accumulator_role="transient",
        initialize=True,
    )
    dq1 = tlx.amd_scheduled_mfma(
        ds0,
        k01,
        dq1,
        resident_operand=1,
        accumulator_role="transient",
        initialize=True,
    )

    ds3 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 96], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    dq0 = tlx.amd_scheduled_mfma(ds1, k10, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds1, k11, dq1, resident_operand=1, accumulator_role="transient")
    k20 = tlx.extract_slice(k_resident_lo, [32, 64], [64, 0])
    k21 = tlx.extract_slice(k_resident_lo, [32, 64], [64, 64])
    dq0 = tlx.amd_scheduled_mfma(ds2, k20, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds2, k21, dq1, resident_operand=1, accumulator_role="transient")

    ds4 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 128], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k30 = tlx.extract_slice(k_resident_lo, [32, 64], [96, 0])
    k31 = tlx.extract_slice(k_resident_lo, [32, 64], [96, 64])
    dq0 = tlx.amd_scheduled_mfma(ds3, k30, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds3, k31, dq1, resident_operand=1, accumulator_role="transient")

    ds5 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 160], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k40 = tlx.extract_slice(k_resident_mid, [32, 64], [0, 0])
    k41 = tlx.extract_slice(k_resident_mid, [32, 64], [0, 64])
    dq0 = tlx.amd_scheduled_mfma(ds4, k40, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds4, k41, dq1, resident_operand=1, accumulator_role="transient")

    ds6 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 192], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k50 = tlx.extract_slice(k_resident_mid, [32, 64], [32, 0])
    k51 = tlx.extract_slice(k_resident_mid, [32, 64], [32, 64])
    dq0 = tlx.amd_scheduled_mfma(ds5, k50, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds5, k51, dq1, resident_operand=1, accumulator_role="transient")

    ds7 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 224], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k60 = tlx.extract_slice(k_resident_band6, [32, 64], [0, 0])
    k61 = tlx.extract_slice(k_resident_band6, [32, 64], [0, 64])
    dq0 = tlx.amd_scheduled_mfma(ds6, k60, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds6, k61, dq1, resident_operand=1, accumulator_role="transient")
    k70 = tlx.extract_slice(k7, [32, 64], [0, 0])
    k71 = tlx.extract_slice(k7, [32, 64], [0, 64])
    dq0 = tlx.amd_scheduled_mfma(ds7, k70, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds7, k71, dq1, resident_operand=1, accumulator_role="transient")
    dq0, dq1, v_resident = tlx.amd_mfma_commit((dq0, dq1), v_resident)
    dq = tl.join(dq0, dq1)
    dq = tl.permute(dq, (0, 2, 1))
    dq = tl.reshape(dq, (16, 128))
    dq = tlx.require_layout(dq, MMA_MD, pin=False)
    return dq, v_resident


@triton.jit
def _attn_bwd_gqa_dq(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    COORDINATE_GROUP: tl.constexpr = None,
):
    """Drain entry when no dK work is available to hide the first dS reads."""
    ds0 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 0], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    ds1 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 32], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    return _attn_bwd_gqa_dq_prefetched(
        prev_ds,
        ds0,
        ds1,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_resident,
        MMA_MD,
        DS_MD_LAYOUT,
        K_MD_LAYOUT,
        V_LAYOUT,
        COORDINATE_GROUP,
    )


@triton.jit
def _attn_bwd_gqa_dk_fragmented_prefetch(
    dk_lhs,
    dk_rhs,
    dk,
    prev_ds,
    MMA_ND: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
):
    """Update fragmented dK while prefetching the first three dQ bands."""
    dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
    dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
    dk = tlx.require_layout(dk, MMA_ND, pin=False)
    lhs0 = tlx.extract_slice(dk_lhs, [128, 16], [0, 0])
    lhs1 = tlx.extract_slice(dk_lhs, [128, 16], [128, 0])
    rhs0 = tlx.extract_slice(dk_rhs, [16, 32], [0, 0])
    rhs1 = tlx.extract_slice(dk_rhs, [16, 32], [0, 32])
    rhs2 = tlx.extract_slice(dk_rhs, [16, 32], [0, 64])
    rhs3 = tlx.extract_slice(dk_rhs, [16, 32], [0, 96])

    c00 = tlx.extract_slice(dk, [128, 32], [0, 0])
    c10 = tlx.extract_slice(dk, [128, 32], [128, 0])
    c01 = tlx.extract_slice(dk, [128, 32], [0, 32])
    c11 = tlx.extract_slice(dk, [128, 32], [128, 32])
    c02 = tlx.extract_slice(dk, [128, 32], [0, 64])
    c12 = tlx.extract_slice(dk, [128, 32], [128, 64])
    c03 = tlx.extract_slice(dk, [128, 32], [0, 96])
    c13 = tlx.extract_slice(dk, [128, 32], [128, 96])

    c00 = tlx.amd_scheduled_mfma(lhs0, rhs0, c00, accumulator_role="persistent")
    c10 = tlx.amd_scheduled_mfma(lhs1, rhs0, c10, accumulator_role="persistent")
    ds0 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 0], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
    )
    c01 = tlx.amd_scheduled_mfma(lhs0, rhs1, c01, accumulator_role="persistent")
    c11 = tlx.amd_scheduled_mfma(lhs1, rhs1, c11, accumulator_role="persistent")
    ds2 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 64], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
    )
    c02 = tlx.amd_scheduled_mfma(lhs0, rhs2, c02, accumulator_role="persistent")
    c12 = tlx.amd_scheduled_mfma(lhs1, rhs2, c12, accumulator_role="persistent")
    ds1 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 32], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
    )
    c03 = tlx.amd_scheduled_mfma(lhs0, rhs3, c03, accumulator_role="persistent")
    c13 = tlx.amd_scheduled_mfma(lhs1, rhs3, c13, accumulator_role="persistent")

    row0 = tl.cat(
        tl.cat(c00, c01, dim=1),
        tl.cat(c02, c03, dim=1),
        dim=1,
    )
    row1 = tl.cat(
        tl.cat(c10, c11, dim=1),
        tl.cat(c12, c13, dim=1),
        dim=1,
    )
    new_dk = tl.cat(row0, row1, dim=0)
    new_dk = tlx.require_layout(new_dk, MMA_ND, pin=False)
    return new_dk, ds0, ds1, ds2


@triton.jit
def _attn_bwd_gqa_bridge(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    dk_lhs,
    dk_rhs,
    dk,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
):
    """Interleave independent current-dK and previous-dQ chains."""
    new_dk, ds0, ds1, ds2 = _attn_bwd_gqa_dk_fragmented_prefetch(
        dk_lhs,
        dk_rhs,
        dk,
        prev_ds,
        MMA_ND,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        DS_MD_LAYOUT,
    )
    dq, v_resident = _attn_bwd_gqa_dq_prefetched(
        prev_ds,
        ds0,
        ds1,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_resident,
        MMA_MD,
        DS_MD_LAYOUT,
        K_MD_LAYOUT,
        V_LAYOUT,
        ds2_prefetched=ds2,
        PREFETCH_DS2=True,
    )
    return new_dk, dq, v_resident


@triton.jit
def _attn_bwd_gqa_phase(
    q_tiles,
    do_tiles,
    lse_tiles,
    delta_tiles,
    ds_buffers,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_operand,
    dk,
    dv,
    DQ_ACC,
    off_h_kv,
    pid_n,
    outer_step,
    phase,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    MMA_NM: tl.constexpr,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    K_NM_LAYOUT: tl.constexpr,
    QT_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    DIRECT_DK: tl.constexpr,
    REDIRECT_DUMMY_DQ: tl.constexpr,
    Q_BATCH_FITS_BUFFER: tl.constexpr,
    MASK_CAUSAL: tl.constexpr = None,
    PHASE_IGLP: tl.constexpr = -1,
    SCALE_LSE_IN_MAIN: tl.constexpr = False,
):
    """Run one absolute outer-step phase with direct dK or the lagged bridge.

    ``SCALE_LSE_IN_MAIN`` uses original head counts before KV_SPLITS changes the virtual head topology.
    ``REDIRECT_DUMMY_DQ`` is used only by MHA phase 0, whose seeded zero dS
    produces a harmless dQ before any real previous phase exists.
    """
    tl.static_assert(not (DIRECT_DK and REDIRECT_DUMMY_DQ))
    step = outer_step * 4 + phase
    cur_stage = phase % 2
    q_slice, do_slice = _attn_bwd_gqa_load_qdo_slice(
        q_tiles,
        do_tiles,
        phase,
    )
    # Re-anchor lane/warp coordinates at the adjacent statistics loads and
    # share the copy. The group number is only a local equivalence tag, not a
    # tuning parameter. Entry coordinates otherwise cross the register-heavy
    # phase; rematerializing each load independently duplicates the anchors.
    stats_coordinate_group: tl.constexpr = 20
    lse_values = tlx.local_load(
        tlx.local_view(lse_tiles, phase),
        relaxed=True,
        rematerialize_coordinates_group=stats_coordinate_group,
    )
    delta_values = tlx.local_load(
        tlx.local_view(delta_tiles, phase),
        relaxed=True,
        rematerialize_coordinates_group=stats_coordinate_group,
    )
    dv, dk_lhs, dk_rhs, dv_lhs, dv_rhs = _attn_bwd_gqa_front(
        dv,
        q_slice,
        do_slice,
        k_buffer,
        v_operand,
        tlx.local_view(ds_buffers, cur_stage),
        lse_values,
        delta_values,
        pid_n,
        step,
        SM_SCALE,
        N,
        BLOCK_M,
        BLOCK_N,
        IS_CAUSAL,
        MMA_NM,
        MMA_ND,
        K_NM_LAYOUT,
        QT_LAYOUT,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        MASK_CAUSAL=MASK_CAUSAL,
        SCALE_LSE_IN_MAIN=SCALE_LSE_IN_MAIN,
        EARLY_Q_OUT=DIRECT_DK and not IS_CAUSAL,
    )
    dv = _attn_bwd_gqa_dv_fragmented_half(
        dv_lhs,
        dv_rhs,
        dv,
        MMA_ND,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        False,
    )
    if DIRECT_DK:
        dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
        dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
        dk = tl.dot(dk_lhs, dk_rhs, dk)
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    else:
        prev_stage = 1 - cur_stage
        dk, dq, v_operand = _attn_bwd_gqa_bridge(
            tlx.local_view(ds_buffers, prev_stage),
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            dk_lhs,
            dk_rhs,
            dk,
            MMA_ND,
            MMA_MD,
            DS_MD_LAYOUT,
            K_MD_LAYOUT,
            P_ND_LAYOUT,
            Q_OUT_LAYOUT,
            K_NM_LAYOUT,
        )
        if REDIRECT_DUMMY_DQ:
            # Full attention starts at step zero.  Causal workgroups after KV
            # tile zero start later, so keep the seeded dummy atomic inside
            # this workgroup's first active query tile instead of touching the
            # preceding (wholly masked) tile.
            first_active_dq_step = pid_n * (BLOCK_N // BLOCK_M) if IS_CAUSAL else 0
            dq_step = tl.maximum(step - 1, first_active_dq_step)
        else:
            dq_step = step - 1
        _attn_bwd_gqa_store_dq_native(
            dq,
            DQ_ACC,
            off_h_kv,
            dq_step,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            MMA_MD,
            Q_BATCH_FITS_BUFFER,
        )
    dk = tlx.require_layout(dk, MMA_ND, pin=False)
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    v_operand = tlx.require_layout(v_operand, K_NM_LAYOUT, pin=False)
    if PHASE_IGLP >= 0:
        tlx.amd_iglp_opt(PHASE_IGLP)
    tl.debug_barrier()
    return dk, dv, v_operand


@triton.jit
def _attn_bwd_dkdv_dq_d128_gqa_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr = 1,
    PHASE_IGLP: tl.constexpr = -1,
    PEEL_CAUSAL: tl.constexpr = False,
):
    """Four-wave outer64 causal/full GQA backward bridge.

    KV_SPLITS partitions the mapped query heads among independent owners.
    Split owners read the original K/V tensors and publish FP32 dK/dV partials;
    the caller reduces those partials once before converting to BF16 outputs.
    """
    tl.static_assert(D == 128)
    tl.static_assert(BLOCK_M == 16)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(N % 256 == 0)
    tl.static_assert(HQ % HK == 0)

    # Keep adjacent workgroups on different KV heads for the same batch and
    # N tile to improve the dQ atomic/cache locality of the GQA bridge.
    off_h_kv = tl.program_id(0)
    # Only Q/dQ head mapping uses the virtual HK * KV_SPLITS topology.
    # Original K/V addresses and batch strides continue to use HK.
    original_kv_head = off_h_kv // KV_SPLITS
    tl.static_assert(KV_SPLITS >= 1)
    tl.static_assert((HQ // HK) % KV_SPLITS == 0)
    tl.static_assert(not PEEL_CAUSAL or (IS_CAUSAL and HQ == HK and KV_SPLITS == 1))
    pid_n = tl.program_id(1)
    off_z = tl.program_id(2)
    OUTER_M: tl.constexpr = 64

    # AMD buffer instructions use signed 32-bit byte offsets. Rebase every
    # global tensor to this program's batch with 64-bit pointer arithmetic;
    # individual Q and KV tiles are rebased again below so large head counts
    # cannot push a valid access past the 2-GiB buffer-offset boundary.
    q_batch_base = off_z.to(tl.int64) * HQ * N * D
    kv_batch_base = off_z.to(tl.int64) * HK * N * D
    stats_batch_base = off_z.to(tl.int64) * HQ * N
    Q = Q + q_batch_base
    DO = DO + q_batch_base
    DQ_ACC = DQ_ACC + q_batch_base
    LSE = LSE + stats_batch_base
    Delta = Delta + stats_batch_base

    # Buffer offsets are signed 32-bit byte offsets. Preserve the original
    # batch-relative address schedule whenever a complete Q or KV batch fits;
    # exceptionally large head counts use per-tile 64-bit pointer rebasing.
    max_bf16_buffer_elements: tl.constexpr = 1 << 30
    buffer_base_alignment_bytes: tl.constexpr = 16
    q_batch_fits_buffer: tl.constexpr = HQ * N * D <= max_bf16_buffer_elements
    kv_batch_fits_buffer: tl.constexpr = HK * N * D <= max_bf16_buffer_elements

    # Native score/dP, persistent dK/dV, and delayed-dQ ownerships.
    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_md: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    k_nm_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_nd_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=8)
    q_out_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=8)
    ds_md_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_md, k_width=8)
    k_md_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_md, k_width=8)

    # Inverse producer layouts for one 64-row Q/dO outer tile and K tile.
    qdo_async_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2),
        ),
        stride=(
            (8, 16, 32, 128, 64, 512, 256, 1024),
            (1, 2, 4, 2048, 4096),
        ),
    )
    stats_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), ()),
        stride=((1, 0), ()),
    )
    # Native ownership after inverse-rotating the persistent dK/dV MFMA
    # accumulators.  Store from this layout directly: converting back to the
    # async-load layout lowers through a full LDS write/read transpose.
    kv_native_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (128, 256, 512, 1024, 8192, 4, 2048, 4096),
            (1, 2, 8, 16, 32, 64, 16384),
        ),
    )

    qdo_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 0, 8],
            [0, 0, 16],
            [0, 0, 32],
            [0, 1, 0],
            [0, 0, 64],
            [0, 4, 0],
            [0, 2, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
        ],
        [OUTER_M // BLOCK_M, BLOCK_M, D],
    ))
    qdo_slice_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [1, 0],
            [0, 64],
            [4, 0],
            [2, 0],
            [8, 0],
        ],
        [BLOCK_M, D],
    ))
    stats_smem_layout: tl.constexpr = (tlx.shared_linear_layout_encoding(
        offset_bases=[
            [1],
            [2],
            [4],
            [8],
            [16],
            [32],
        ],
        block_bases=[],
        alignment=16,
    ))
    stats_slice_smem_layout: tl.constexpr = (tlx.shared_linear_layout_encoding(
        offset_bases=[[1], [2], [4], [8]],
        block_bases=[],
        alignment=16,
    ))
    ds_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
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
        [BLOCK_M, BLOCK_N],
    ))
    # Preserve the existing TLX physical K image: a direct-to-LDS rank-3
    # producer is reinterpreted as the bank-rotated rank-2 dQ consumer.
    k_raw_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
            [128, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 64],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 64],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_raw_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (8, 8, 2)),
        stride=((8, 512), (1, 2048, 16384)),
    )

    k_raw_buffer = tlx.local_alloc(
        (BLOCK_N, D // 8, 8),
        tl.bfloat16,
        1,
        layout=k_raw_smem_layout,
    )
    k_buffer = tlx.local_reinterpret(
        tlx.local_view(k_raw_buffer, 0),
        tl.bfloat16,
        [BLOCK_N, D],
        layout=k_smem_layout,
    )
    q_buffers = tlx.local_alloc(
        (OUTER_M // BLOCK_M, BLOCK_M, D),
        tl.bfloat16,
        2,
        layout=qdo_smem_layout,
    )
    do_buffers = tlx.local_alloc(
        (OUTER_M // BLOCK_M, BLOCK_M, D),
        tl.bfloat16,
        2,
        layout=qdo_smem_layout,
    )
    lse_buffers = tlx.local_alloc(
        (OUTER_M, ),
        tl.float32,
        2,
        layout=stats_smem_layout,
    )
    delta_buffers = tlx.local_alloc(
        (OUTER_M, ),
        tl.float32,
        2,
        layout=stats_smem_layout,
    )
    ds_buffers = tlx.local_alloc(
        (BLOCK_M, BLOCK_N),
        tl.bfloat16,
        2,
        layout=ds_smem_layout,
    )

    # K direct-to-LDS group.
    raw_n = tl.arange(0, BLOCK_N)
    raw_dg = tl.arange(0, D // 8)
    raw_v = tl.arange(0, 8)
    k_phys = raw_n[:, None, None] * D + raw_dg[None, :, None] * 8
    k_d_base = ((k_phys & 0x8) | (((k_phys >> 9) & 0x3) << 4) | ((((k_phys >> 4) ^ (k_phys >> 8)) & 0x1) << 6))
    k_n = (((k_phys >> 5) & 0x7) | (((k_phys >> 8) & 0x1) << 3) | (((k_phys >> 11) & 0xf) << 4))
    if kv_batch_fits_buffer:
        K = K + kv_batch_base
        V = V + kv_batch_base
        if KV_SPLITS == 1:
            DK = DK + kv_batch_base
            DV = DV + kv_batch_base
        kv_offset_base = original_kv_head * N * D
        kv_tile_n = pid_n * BLOCK_N
    else:
        kv_program_base = kv_batch_base + (original_kv_head.to(tl.int64) * N + pid_n.to(tl.int64) * BLOCK_N) * D
        # The tile offsets are aligned by D=128 elements. Preserve a concrete
        # byte-alignment proof so direct-to-LDS vectorization remains legal.
        K = tl.multiple_of(K + kv_program_base, buffer_base_alignment_bytes)
        V = tl.multiple_of(V + kv_program_base, buffer_base_alignment_bytes)
        if KV_SPLITS == 1:
            DK = tl.multiple_of(DK + kv_program_base, buffer_base_alignment_bytes)
            DV = tl.multiple_of(DV + kv_program_base, buffer_base_alignment_bytes)
        kv_offset_base = 0
        kv_tile_n = 0
    if KV_SPLITS > 1:
        partial_program_base = (
            (off_z.to(tl.int64) * HK * KV_SPLITS + off_h_kv.to(tl.int64)) * N + pid_n.to(tl.int64) * BLOCK_N) * D
        DK = tl.multiple_of(DK + partial_program_base, buffer_base_alignment_bytes)
        DV = tl.multiple_of(DV + partial_program_base, buffer_base_alignment_bytes)
    k_offsets = kv_offset_base + (kv_tile_n + k_n) * D + k_d_base + raw_v[None, None, :]
    k_offsets = tl.multiple_of(k_offsets, [1, 1, 8])
    k_offsets = tl.max_contiguous(k_offsets, [1, 1, 8])
    k_offsets = tlx.require_layout(k_offsets.to(tl.int32), k_raw_async_layout, pin=False)
    k_token = tlx.buffer_load_to_local(tlx.local_view(k_raw_buffer, 0), K, k_offsets)
    tlx.async_load_commit_group([k_token])

    _attn_bwd_gqa_issue_qdo_async(
        tlx.local_view(q_buffers, 0),
        tlx.local_view(do_buffers, 0),
        tlx.local_view(lse_buffers, 0),
        tlx.local_view(delta_buffers, 0),
        Q,
        DO,
        LSE,
        Delta,
        off_h_kv,
        pid_n,
        0,
        HQ,
        HK * KV_SPLITS,
        N,
        D,
        BLOCK_M,
        BLOCK_N,
        OUTER_M,
        qdo_async_layout,
        stats_async_layout,
        q_batch_fits_buffer,
        IS_CAUSAL,
    )
    _attn_bwd_gqa_issue_qdo_async(
        tlx.local_view(q_buffers, 1),
        tlx.local_view(do_buffers, 1),
        tlx.local_view(lse_buffers, 1),
        tlx.local_view(delta_buffers, 1),
        Q,
        DO,
        LSE,
        Delta,
        off_h_kv,
        pid_n,
        1,
        HQ,
        HK * KV_SPLITS,
        N,
        D,
        BLOCK_M,
        BLOCK_N,
        OUTER_M,
        qdo_async_layout,
        stats_async_layout,
        q_batch_fits_buffer,
        IS_CAUSAL,
    )
    initial_wait = tlx.async_load_wait_group(2)
    tl.debug_barrier()

    offs_n = kv_tile_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    v_offsets = kv_offset_base + offs_n[:, None] * D + offs_d[None, :]
    v_offsets = tlx.require_layout(v_offsets.to(tl.int32), k_nm_layout, pin=False)
    v_operand = tlx.buffer_load(V, v_offsets)
    v_operand = tlx.require_layout(v_operand, k_nm_layout, pin=False)

    k_resident_lo = tlx.local_load(
        tlx.local_slice(k_buffer, [0, 0], [128, D]),
        token=initial_wait,
        layout=k_md_layout,
        relaxed=True,
    )
    k_resident_mid = tlx.local_load(
        tlx.local_slice(k_buffer, [128, 0], [64, D]),
        token=initial_wait,
        layout=k_md_layout,
        relaxed=True,
    )
    k_resident_band6 = tlx.local_load(
        tlx.local_slice(k_buffer, [192, 0], [32, D]),
        token=initial_wait,
        layout=k_md_layout,
        relaxed=True,
    )
    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    n_outer_blocks: tl.constexpr = N // OUTER_M
    first_outer_block = pid_n * (BLOCK_N // OUTER_M) if IS_CAUSAL else 0
    active_outer_blocks = n_outer_blocks - first_outer_block
    total_outer_steps = (HQ // (HK * KV_SPLITS)) * active_outer_blocks
    continuous_bridge: tl.constexpr = HQ == HK * KV_SPLITS
    if continuous_bridge:
        # Seed delayed dQ so MHA phase 0 can use the steady bridge.  The dummy
        # zero dQ is redirected to the first tile and leaves it unchanged.
        tlx.local_store(
            tlx.local_view(ds_buffers, 1),
            tl.zeros((BLOCK_M, BLOCK_N), tl.bfloat16),
        )
        tl.debug_barrier()

    # MHA carries delayed dQ across outer64 boundaries.  Grouped-query shapes
    # retain the per-group prologue/drain, which better overlaps Q/dO refill.
    # The first BLOCK_N query rows intersect this KV tile's diagonal. Later
    # rows see the complete KV tile, so causal MHA can omit the per-phase mask
    # branch there. Keep one async ring and delayed-dQ chain across both regions.
    peel_causal: tl.constexpr = PEEL_CAUSAL
    for region in tl.static_range(2 if peel_causal else 1):
        region_begin = 0 if region == 0 else BLOCK_N // OUTER_M
        region_end = BLOCK_N // OUTER_M if peel_causal and region == 0 else total_outer_steps
        for outer_step in tl.range(region_begin, region_end, loop_unroll_factor=1):
            outer_stage = outer_step % 2
            group_idx = outer_step // active_outer_blocks
            outer_block = first_outer_block + outer_step % active_outer_blocks
            global_outer_step = group_idx * n_outer_blocks + outer_block
            q_outer = tlx.local_view(q_buffers, outer_stage)
            do_outer = tlx.local_view(do_buffers, outer_stage)
            lse_outer = tlx.local_view(lse_buffers, outer_stage)
            delta_outer = tlx.local_view(delta_buffers, outer_stage)
            q_tiles = tlx.local_reinterpret(
                q_outer,
                tl.bfloat16,
                [4, BLOCK_M, D],
                layout=qdo_slice_smem_layout,
            )
            do_tiles = tlx.local_reinterpret(
                do_outer,
                tl.bfloat16,
                [4, BLOCK_M, D],
                layout=qdo_slice_smem_layout,
            )
            lse_tiles = tlx.local_reinterpret(
                lse_outer,
                tl.float32,
                [4, BLOCK_M],
                layout=stats_slice_smem_layout,
            )
            delta_tiles = tlx.local_reinterpret(
                delta_outer,
                tl.float32,
                [4, BLOCK_M],
                layout=stats_slice_smem_layout,
            )
            # Phase 0 publishes stage 0.  MHA consumes seeded/prior stage 1;
            # grouped-query shapes use direct dK and drain at the outer boundary.
            phase0: tl.constexpr = 0
            dk, dv, v_operand = _attn_bwd_gqa_phase(
                q_tiles,
                do_tiles,
                lse_tiles,
                delta_tiles,
                ds_buffers,
                k_buffer,
                k_resident_lo,
                k_resident_mid,
                k_resident_band6,
                v_operand,
                dk,
                dv,
                DQ_ACC,
                off_h_kv,
                pid_n,
                global_outer_step,
                phase0,
                SM_SCALE,
                HQ,
                HK * KV_SPLITS,
                N,
                D,
                BLOCK_M,
                BLOCK_N,
                IS_CAUSAL,
                mma_nm,
                mma_nd,
                mma_md,
                k_nm_layout,
                qt_layout,
                p_nd_layout,
                q_out_layout,
                ds_md_layout,
                k_md_layout,
                not continuous_bridge,
                continuous_bridge,
                q_batch_fits_buffer,
                MASK_CAUSAL=(region == 0) if peel_causal else None,
                PHASE_IGLP=PHASE_IGLP,
                SCALE_LSE_IN_MAIN=HQ == HK,
            )

            for phase in tl.range(1, 4, loop_unroll_factor=1):
                dk, dv, v_operand = _attn_bwd_gqa_phase(
                    q_tiles,
                    do_tiles,
                    lse_tiles,
                    delta_tiles,
                    ds_buffers,
                    k_buffer,
                    k_resident_lo,
                    k_resident_mid,
                    k_resident_band6,
                    v_operand,
                    dk,
                    dv,
                    DQ_ACC,
                    off_h_kv,
                    pid_n,
                    global_outer_step,
                    phase,
                    SM_SCALE,
                    HQ,
                    HK * KV_SPLITS,
                    N,
                    D,
                    BLOCK_M,
                    BLOCK_N,
                    IS_CAUSAL,
                    mma_nm,
                    mma_nd,
                    mma_md,
                    k_nm_layout,
                    qt_layout,
                    p_nd_layout,
                    q_out_layout,
                    ds_md_layout,
                    k_md_layout,
                    False,
                    False,
                    q_batch_fits_buffer,
                    MASK_CAUSAL=(region == 0) if peel_causal else None,
                    PHASE_IGLP=PHASE_IGLP,
                    SCALE_LSE_IN_MAIN=HQ == HK,
                )

            _attn_bwd_gqa_issue_qdo_async(
                q_outer,
                do_outer,
                lse_outer,
                delta_outer,
                Q,
                DO,
                LSE,
                Delta,
                off_h_kv,
                pid_n,
                outer_step + 2,
                HQ,
                HK * KV_SPLITS,
                N,
                D,
                BLOCK_M,
                BLOCK_N,
                OUTER_M,
                qdo_async_layout,
                stats_async_layout,
                q_batch_fits_buffer,
                IS_CAUSAL,
            )
            if not continuous_bridge:
                # Grouped-query reuse makes this drain useful work while the next
                # Q/dO/stats refill is in flight.
                dq, v_operand = _attn_bwd_gqa_dq(
                    tlx.local_view(ds_buffers, 1),
                    k_buffer,
                    k_resident_lo,
                    k_resident_mid,
                    k_resident_band6,
                    v_operand,
                    mma_md,
                    ds_md_layout,
                    k_md_layout,
                    k_nm_layout,
                    # Rematerialize the noncausal drain to avoid an LDS-address spill.
                    # Retain coordinate sharing in the causal drain.
                    COORDINATE_GROUP=None if IS_CAUSAL else 21,
                )
                _attn_bwd_gqa_store_dq_native(
                    dq,
                    DQ_ACC,
                    off_h_kv,
                    global_outer_step * 4 + 3,
                    SM_SCALE,
                    HQ,
                    HK * KV_SPLITS,
                    N,
                    D,
                    BLOCK_M,
                    mma_md,
                    q_batch_fits_buffer,
                )
            tlx.async_load_wait_group(2)
            tl.debug_barrier()

    if continuous_bridge:
        # Only the last MHA dS has no following dK with which to braid dQ.
        # Re-anchor this standalone drain after the causal outer loop; 21 is
        # only a local equivalence tag shared by its LDS loads.
        dq, v_operand = _attn_bwd_gqa_dq(
            tlx.local_view(ds_buffers, 1),
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            mma_md,
            ds_md_layout,
            k_md_layout,
            k_nm_layout,
            21 if IS_CAUSAL else None,
        )
        _attn_bwd_gqa_store_dq_native(
            dq,
            DQ_ACC,
            off_h_kv,
            N // BLOCK_M - 1,
            SM_SCALE,
            HQ,
            HK * KV_SPLITS,
            N,
            D,
            BLOCK_M,
            mma_md,
            q_batch_fits_buffer,
        )
    tlx.async_load_wait_group(0)

    # Store this owner's dK/dV tile after its assigned query heads contribute.
    # Split owners keep FP32 through the separate final reduction.
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    dk = tl.reshape(dk, (2, 2, 2, 2, 16, D))
    dk = tl.permute(dk, (0, 3, 1, 2, 4, 5))
    dk = tl.reshape(dk, (BLOCK_N, D))
    dk = tlx.require_layout(dk, kv_native_layout, pin=False)
    dk = dk * SM_SCALE
    store_n = kv_tile_n + tlx.rematerialized_range(0, BLOCK_N, 30)
    store_d = tlx.rematerialized_range(0, D, 31)
    if KV_SPLITS > 1:
        key_offsets = (store_n[:, None] - kv_tile_n) * D + store_d[None, :]
    else:
        key_offsets = kv_offset_base + store_n[:, None] * D + store_d[None, :]
    key_offsets = tlx.require_layout(key_offsets.to(tl.int32), kv_native_layout, pin=False)
    tlx.buffer_store(dk.to(DK.dtype.element_ty), DK, key_offsets)

    # dK is dead before constructing the dV view, so its temporary registers
    # are available to the dV epilogue.
    dv = tl.reshape(dv, (2, 2, 2, 2, 16, D))
    dv = tl.permute(dv, (0, 3, 1, 2, 4, 5))
    dv = tl.reshape(dv, (BLOCK_N, D))
    dv = tlx.require_layout(dv, kv_native_layout, pin=False)
    tlx.buffer_store(dv.to(DV.dtype.element_ty), DV, key_offsets)


@triton.jit
def _dense_bwd_issue_qdo_bm32_async(q_dst, do_dst, lse_dst, delta_dst, Q, DO, LSE, Delta, q_start, q_len, q_head,
                                    outer_block, TOTAL_Q, D: tl.constexpr, BLOCK_M: tl.constexpr,
                                    ASYNC_LAYOUT: tl.constexpr, STATS_ASYNC_LAYOUT: tl.constexpr,
                                    ZERO_FILL_QDO: tl.constexpr = False, base_q_head=0,
                                    REUSE_HEAD_BASE: tl.constexpr = False):
    outer_slice = tl.arange(0, 1)
    rows = outer_block * BLOCK_M + outer_slice[:, None] * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
    dims = tl.arange(0, D)
    valid = tl.broadcast_to((rows < q_len)[:, :, None], (1, BLOCK_M, D))
    valid = tlx.require_layout(valid, ASYNC_LAYOUT, pin=False)
    head_delta = q_head - base_q_head
    qdo_base = q_head.to(tl.int64) * TOTAL_Q * D
    offsets = (rows[:, :, None] * D + dims[None, None, :]).to(tl.int32)
    offsets = tlx.require_layout(offsets, ASYNC_LAYOUT, pin=False)
    if (outer_block + 1) * BLOCK_M > q_len:
        tlx.local_store(q_dst, tl.zeros((1, BLOCK_M, D), tl.bfloat16))
        tlx.local_store(do_dst, tl.zeros((1, BLOCK_M, D), tl.bfloat16))
        tl.debug_barrier()
    qdo_zero = tlx.zeros((1, BLOCK_M, D), tl.bfloat16, layout=ASYNC_LAYOUT) if ZERO_FILL_QDO else None
    q_token = tlx.buffer_load_to_local(q_dst, tl.multiple_of(Q + qdo_base, 16), offsets, mask=valid, other=qdo_zero)
    tlx.async_load_commit_group([q_token])
    stats_i = tl.arange(0, 64)
    stats_zero = tlx.zeros((64, ), tl.float32, layout=STATS_ASYNC_LAYOUT)
    stats_rows = outer_block * BLOCK_M + stats_i
    stats_valid = tlx.require_layout((stats_i < BLOCK_M) & (stats_rows < q_len), STATS_ASYNC_LAYOUT, pin=False)
    if REUSE_HEAD_BASE:
        lse_offsets = tlx.require_layout((stats_rows + head_delta * TOTAL_Q).to(tl.int32), STATS_ASYNC_LAYOUT,
                                         pin=False)
        delta_offsets = tlx.require_layout((stats_rows + head_delta * TOTAL_Q).to(tl.int32), STATS_ASYNC_LAYOUT,
                                           pin=False)
    else:
        lse_offsets = tlx.require_layout(stats_rows.to(tl.int32), STATS_ASYNC_LAYOUT, pin=False)
        delta_offsets = tlx.require_layout(stats_rows.to(tl.int32), STATS_ASYNC_LAYOUT, pin=False)
    if REUSE_HEAD_BASE:
        lse_token = tlx.buffer_load_to_local(lse_dst, LSE + base_q_head * TOTAL_Q + q_start, lse_offsets,
                                             mask=stats_valid, other=stats_zero)
        delta_token = tlx.buffer_load_to_local(delta_dst, Delta + base_q_head * TOTAL_Q, delta_offsets,
                                               mask=stats_valid, other=stats_zero)
    else:
        lse_token = tlx.buffer_load_to_local(lse_dst, LSE + q_head * TOTAL_Q + q_start, lse_offsets, mask=stats_valid,
                                             other=stats_zero)
        delta_token = tlx.buffer_load_to_local(delta_dst, Delta + q_head * TOTAL_Q, delta_offsets, mask=stats_valid,
                                               other=stats_zero)
    do_token = tlx.buffer_load_to_local(do_dst, tl.multiple_of(DO + qdo_base, 16), offsets, mask=valid, other=qdo_zero)
    tlx.async_load_commit_group([lse_token, delta_token, do_token])


@triton.jit
def _dense_bwd_dkdv_dq_bm32_kernel(Q, K, V, DO, LSE, Delta, DQ_ACC, DK, DV, SM_SCALE: tl.constexpr, TOTAL_Q,
                                   TOTAL_Q_PADDED, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Process masked BN256 KV owners in BM32 phases with two native BM16 dQ chains."""
    tl.static_assert(D == 128)
    tl.static_assert(BLOCK_M == 32)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(HQ % HKV == 0)
    tl.static_assert(HQ // HKV > 1)
    off_z = tl.program_id(2)
    kv_head_split = tl.program_id(0)
    kv_head = kv_head_split
    split = 0
    group_size: tl.constexpr = HQ // HKV
    heads_per_split: tl.constexpr = group_size
    kv_global_start = tl.program_id(1) * BLOCK_N
    q_start = 0
    q_scratch_start = 0
    q_len = TOTAL_Q
    kv_valid_rows = BLOCK_N
    outer_blocks = TOTAL_Q // BLOCK_M
    total_outer_steps = heads_per_split * outer_blocks
    first_q_head = kv_head * group_size + split * heads_per_split
    Q += off_z.to(tl.int64) * HQ * TOTAL_Q * D
    DO += off_z.to(tl.int64) * HQ * TOTAL_Q * D
    LSE += off_z.to(tl.int64) * HQ * TOTAL_Q
    Delta += off_z.to(tl.int64) * HQ * TOTAL_Q
    K += off_z.to(tl.int64) * HKV * TOTAL_Q * D
    V += off_z.to(tl.int64) * HKV * TOTAL_Q * D
    DQ_ACC += off_z.to(tl.int64) * HQ * TOTAL_Q * D
    DK += off_z.to(tl.int64) * HKV * TOTAL_Q * D
    DV += off_z.to(tl.int64) * HKV * TOTAL_Q * D
    mma_nm: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                               warps_per_cta=[4, 1])
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[32, 32, 16], transposed=True,
                                               warps_per_cta=[4, 1])
    mma_md: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                               warps_per_cta=[1, 4])
    k_nm_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_nd_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=8)
    q_out_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=8)
    ds_md_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_md, k_width=8)
    k_md_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_md, k_width=8)
    qdo_async_layout: tl.constexpr = tlx.layout(shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
                                                stride=((8, 16, 32, 128, 64, 512, 256, 1024), (1, 2, 4, 2048)))
    stats_async_layout: tl.constexpr = tlx.layout(shape=((64, 4), ()), stride=((1, 0), ()))
    stats_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(offset_bases=[[1], [2], [4], [8], [16], [32]],
                                                                        block_bases=[], alignment=16)
    qdo_smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)], [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0],
                                  [0, 0, 64], [0, 4, 0], [0, 2, 0], [0, 8, 0], [0, 16, 0]], [1, BLOCK_M, D])
    qdo_slice_smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [0, 64], [4, 0], [2, 0], [8, 0], [16, 0]],
        [BLOCK_M, D])
    ds_smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 16)],
        [[1, 0], [2, 0], [0, 1], [0, 2], [4, 0], [0, 8], [8, 0], [0, 32], [0, 16], [0, 4], [0, 64], [0, 128], [16, 0]],
        [BLOCK_M, BLOCK_N])
    k_raw_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [1, 0, 0], [2, 0, 0],
                      [4, 0, 0], [8, 0, 0], [16, 0, 0], [32, 0, 0], [64, 0, 0], [128, 0, 0]], block_bases=[],
        alignment=16)
    k_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 64], [1, 0], [2, 0], [4, 0], [8, 64], [0, 16], [0, 32],
                      [16, 0], [32, 0], [64, 0], [128, 0]], block_bases=[], alignment=16)
    k_raw_async_layout: tl.constexpr = tlx.layout(shape=((64, 4), (8, 8, 2)), stride=((8, 512), (1, 2048, 16384)))
    kv_native_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2)),
        stride=((128, 256, 512, 1024, 8192, 4, 2048, 4096), (1, 2, 8, 16, 32, 64, 16384)))
    k_raw_buffer = tlx.local_alloc((BLOCK_N, D // 8, 8), tl.bfloat16, 1, layout=k_raw_smem_layout)
    k_buffer = tlx.local_reinterpret(tlx.local_view(k_raw_buffer, 0), tl.bfloat16, [BLOCK_N, D], layout=k_smem_layout)
    q_buffers = tlx.local_alloc((1, BLOCK_M, D), tl.bfloat16, 2, layout=qdo_smem_layout)
    do_buffers = tlx.local_alloc((1, BLOCK_M, D), tl.bfloat16, 2, layout=qdo_smem_layout)
    ds_buffers = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.bfloat16, 1, layout=ds_smem_layout)
    lse_buffers = tlx.local_alloc((64, ), tl.float32, 2, layout=stats_smem_layout)
    delta_buffers = tlx.local_alloc((64, ), tl.float32, 2, layout=stats_smem_layout)
    raw_n = tl.arange(0, BLOCK_N)
    raw_dg = tl.arange(0, D // 8)
    raw_v = tl.arange(0, 8)
    k_phys = raw_n[:, None, None] * D + raw_dg[None, :, None] * 8
    k_d_base = k_phys & 8 | (k_phys >> 9 & 3) << 4 | ((k_phys >> 4 ^ k_phys >> 8) & 1) << 6
    k_n = k_phys >> 5 & 7 | (k_phys >> 8 & 1) << 3 | (k_phys >> 11 & 15) << 4
    kv_tile_base = (kv_head.to(tl.int64) * TOTAL_Q + kv_global_start) * D
    k_ptr = tl.multiple_of(K + kv_tile_base, 16)
    v_ptr = tl.multiple_of(V + kv_tile_base, 16)
    k_offsets = (k_n * D + k_d_base + raw_v[None, None, :]).to(tl.int32)
    k_offsets = tl.multiple_of(k_offsets, [1, 1, 8])
    k_offsets = tl.max_contiguous(k_offsets, [1, 1, 8])
    k_offsets = tlx.require_layout(k_offsets, k_raw_async_layout, pin=False)
    k_valid = tl.broadcast_to(k_n < kv_valid_rows, (BLOCK_N, D // 8, 8))
    k_valid = tlx.require_layout(k_valid, k_raw_async_layout, pin=False)
    k_zero = tlx.zeros((BLOCK_N, D // 8, 8), tl.bfloat16, layout=k_raw_async_layout)
    k_token = tlx.buffer_load_to_local(tlx.local_view(k_raw_buffer, 0), k_ptr, k_offsets, mask=k_valid, other=k_zero)
    tlx.async_load_commit_group([k_token])
    _dense_bwd_issue_qdo_bm32_async(tlx.local_view(q_buffers, 0), tlx.local_view(do_buffers, 0),
                                    tlx.local_view(lse_buffers, 0), tlx.local_view(delta_buffers, 0), Q, DO, LSE, Delta,
                                    q_start, q_len, first_q_head, 0, TOTAL_Q, D, BLOCK_M, qdo_async_layout,
                                    stats_async_layout, base_q_head=first_q_head, REUSE_HEAD_BASE=heads_per_split == 2)
    second_step = tl.minimum(1, total_outer_steps - 1)
    second_group = second_step // outer_blocks
    second_outer = second_step % outer_blocks
    _dense_bwd_issue_qdo_bm32_async(tlx.local_view(q_buffers, 1), tlx.local_view(do_buffers,
                                                                                 1), tlx.local_view(lse_buffers, 1),
                                    tlx.local_view(delta_buffers, 1), Q, DO, LSE, Delta, q_start, q_len,
                                    first_q_head + second_group, second_outer, TOTAL_Q, D, BLOCK_M, qdo_async_layout,
                                    stats_async_layout, base_q_head=first_q_head, REUSE_HEAD_BASE=heads_per_split == 2)
    tlx.async_load_wait_group(2)
    tl.debug_barrier()
    k_prefix32 = tlx.local_load(tlx.local_slice(k_buffer, [0, 0], [BLOCK_N, 32]), layout=k_nm_layout, relaxed=True)
    k_prefix32 = tlx.require_layout(k_prefix32, k_nm_layout, pin=True)
    dq_k_band0_panel0 = _bm32_load_dq_k(k_buffer, 0, 0, k_md_layout)
    dq_k_band0_panel0 = tlx.require_layout(dq_k_band0_panel0, k_md_layout, pin=True)
    dq_k_band0_panel0 = tlx.amd_register_resident(dq_k_band0_panel0, register_class='agpr', registers_per_group=4)
    dq_k_band0_panel1 = _bm32_load_dq_k(k_buffer, 0, 1, k_md_layout)
    dq_k_band0_panel1 = tlx.require_layout(dq_k_band0_panel1, k_md_layout, pin=True)
    dq_k_band0_panel1 = tlx.amd_register_resident(dq_k_band0_panel1, register_class='agpr', registers_per_group=4)
    dq_k_band1_panel0 = _bm32_load_dq_k(k_buffer, 1, 0, k_md_layout)
    dq_k_band1_panel0 = tlx.require_layout(dq_k_band1_panel0, k_md_layout, pin=True)
    dq_k_band1_panel0 = tlx.amd_register_resident(dq_k_band1_panel0, register_class='agpr', registers_per_group=4)
    dq_k_band1_panel1 = _bm32_load_dq_k(k_buffer, 1, 1, k_md_layout)
    dq_k_band1_panel1 = tlx.require_layout(dq_k_band1_panel1, k_md_layout, pin=True)
    dq_k_band1_panel1 = tlx.amd_register_resident(dq_k_band1_panel1, register_class='agpr', registers_per_group=4)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    v_offsets = (offs_n[:, None] * D + offs_d[None, :]).to(tl.int32)
    v_offsets = tlx.require_layout(v_offsets, k_nm_layout, pin=False)
    v_valid = tl.broadcast_to((offs_n < kv_valid_rows)[:, None], (BLOCK_N, D))
    v_valid = tlx.require_layout(v_valid, k_nm_layout, pin=False)
    v_zero = tlx.zeros((BLOCK_N, D), tl.bfloat16, layout=k_nm_layout)
    v_operand = tlx.buffer_load(v_ptr, v_offsets, mask=v_valid, other=v_zero)
    v_operand = tlx.require_layout(v_operand, k_nm_layout, pin=False)
    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    DQ_ACC = DQ_ACC + q_scratch_start * D
    stats_layout: tl.constexpr = tlx.slice_layout(mma_nm, 0)
    initial_q_slice = _bm32_qdo_stage_slice(q_buffers, 0, qdo_slice_smem_layout)
    initial_do_slice = _bm32_qdo_stage_slice(do_buffers, 0, qdo_slice_smem_layout)
    initial_lse_tile = tlx.local_view(lse_buffers, 0)
    initial_delta_tile = tlx.local_view(delta_buffers, 0)
    lse0 = _bm32_load_stat_half(initial_lse_tile, 0, stats_layout)
    lse1 = _bm32_load_stat_half(initial_lse_tile, 1, stats_layout)
    delta0 = _bm32_load_stat_half(initial_delta_tile, 0, stats_layout, BASE_OFFSET=0)
    delta1 = _bm32_load_stat_half(initial_delta_tile, 1, stats_layout, BASE_OFFSET=0)
    q0 = _bm32_load_score_prefix(initial_q_slice, 0, qt_layout)
    q1 = _bm32_load_score_prefix(initial_q_slice, 1, qt_layout)
    do0 = _bm32_load_score_prefix(initial_do_slice, 0, qt_layout)
    do1 = _bm32_load_score_prefix(initial_do_slice, 1, qt_layout)
    for outer_step in tl.range(0, total_outer_steps, loop_unroll_factor=1):
        outer_stage = outer_step % 2
        group_index = outer_step // outer_blocks
        outer_block = outer_step % outer_blocks
        q_head = first_q_head + group_index
        q_outer = tlx.local_view(q_buffers, outer_stage)
        do_outer = tlx.local_view(do_buffers, outer_stage)
        lse_outer = tlx.local_view(lse_buffers, outer_stage)
        delta_outer = tlx.local_view(delta_buffers, outer_stage)
        q_tiles = tlx.local_reinterpret(q_outer, tl.bfloat16, [1, BLOCK_M, D], layout=qdo_slice_smem_layout)
        do_tiles = tlx.local_reinterpret(do_outer, tl.bfloat16, [1, BLOCK_M, D], layout=qdo_slice_smem_layout)
        dq_base = (q_head.to(tl.int64) * TOTAL_Q_PADDED * D).to(tl.int32)
        dk, dv, v_operand = _varlen_gqa_phase_bm32(q_tiles, do_tiles, tlx.local_view(ds_buffers, 0), k_buffer,
                                                   k_prefix32, v_operand, dk, dv, outer_block, lse0, lse1, delta0,
                                                   delta1, q0, q1, do0, do1, q_len, SM_SCALE, D, BLOCK_M, BLOCK_N,
                                                   mma_nm, mma_nd, k_nm_layout, qt_layout, p_nd_layout, q_out_layout)
        next_step = (outer_step + 2) % total_outer_steps
        next_group = next_step // outer_blocks
        next_outer = next_step % outer_blocks
        _dense_bwd_issue_qdo_bm32_async(q_outer, do_outer, lse_outer, delta_outer, Q, DO, LSE, Delta, q_start, q_len,
                                        first_q_head + next_group, next_outer, TOTAL_Q, D, BLOCK_M, qdo_async_layout,
                                        stats_async_layout, ZERO_FILL_QDO=True, base_q_head=first_q_head,
                                        REUSE_HEAD_BASE=heads_per_split == 2)
        next_stage = outer_stage ^ 1
        next_q_slice = _bm32_qdo_stage_slice(q_buffers, next_stage, qdo_slice_smem_layout)
        next_do_slice = _bm32_qdo_stage_slice(do_buffers, next_stage, qdo_slice_smem_layout)
        next_lse_tile = tlx.local_view(lse_buffers, next_stage)
        next_delta_tile = tlx.local_view(delta_buffers, next_stage)
        dq_lo, dq_hi, v_operand, next_lse0, next_lse1, next_delta0, next_delta1, next_q0, next_q1, next_do0, next_do1 = _varlen_gqa_dq_bm32(
            tlx.local_view(ds_buffers, 0), k_buffer, dq_k_band0_panel0, dq_k_band0_panel1, dq_k_band1_panel0,
            dq_k_band1_panel1, v_operand, next_q_slice, next_do_slice, next_lse_tile, next_delta_tile, mma_md,
            ds_md_layout, k_md_layout, k_nm_layout, qt_layout, stats_layout, DELTA_OFFSET=0, LSE_PRESCALED=True)
        _store_dq_bm32_native(dq_lo, dq_hi, DQ_ACC, dq_base, q_len, outer_block, SM_SCALE, D, mma_md, MASK_ROWS=True)
        tlx.async_load_wait_group(2)
        tl.debug_barrier()
        lse0, lse1 = (next_lse0, next_lse1)
        delta0, delta1 = (next_delta0, next_delta1)
        q0, q1 = (next_q0, next_q1)
        do0, do1 = (next_do0, next_do1)
    tlx.async_load_wait_group(0)
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    dk = tl.reshape(dk, (2, 2, 2, 2, 16, D))
    dk = tl.permute(dk, (0, 3, 1, 2, 4, 5))
    dk = tl.reshape(dk, (BLOCK_N, D))
    dk = tlx.require_layout(dk, kv_native_layout, pin=False)
    dk *= SM_SCALE
    dv = tl.reshape(dv, (2, 2, 2, 2, 16, D))
    dv = tl.permute(dv, (0, 3, 1, 2, 4, 5))
    dv = tl.reshape(dv, (BLOCK_N, D))
    dv = tlx.require_layout(dv, kv_native_layout, pin=False)
    store_n = tlx.rematerialized_range(0, BLOCK_N, 30)
    store_d = tlx.rematerialized_range(0, D, 31)
    partial_base = ((kv_head.to(tl.int64)) * TOTAL_Q + kv_global_start) * D
    output_ptr = tl.multiple_of(DK + partial_base, 16)
    output_v_ptr = tl.multiple_of(DV + partial_base, 16)
    output_offsets = (store_n[:, None] * D + store_d[None, :]).to(tl.int32)
    output_offsets = tlx.require_layout(output_offsets, kv_native_layout, pin=False)
    output_mask = tl.broadcast_to((store_n < kv_valid_rows)[:, None], (BLOCK_N, D))
    output_mask = tlx.require_layout(output_mask, kv_native_layout, pin=False)
    tlx.buffer_store(dk.to(DK.dtype.element_ty), output_ptr, output_offsets, mask=output_mask)
    tlx.buffer_store(dv.to(DV.dtype.element_ty), output_v_ptr, output_offsets, mask=output_mask)


def _run_bwd_d128_gqa_bm32(q, k, v, do, lse, delta, dq_acc, dq, dk, dv, sm_scale, dispatch):
    """Run the dense noncausal BM32 schedule with pre-scaled GQA log2 LSE."""
    batch, hq, n_ctx, head_dim = q.shape
    hk = k.shape[1]
    assert n_ctx >= 256 and n_ctx % 256 == 0 and (head_dim == 128)
    assert hq > hk and hq % hk == 0 and (hq * n_ctx * head_dim <= 1 << 30)
    _dense_bwd_dkdv_dq_bm32_kernel[hk, n_ctx // 256,
                                   batch](q, k, v, do, lse, delta, dq_acc, dk, dv, SM_SCALE=sm_scale, TOTAL_Q=n_ctx,
                                          TOTAL_Q_PADDED=n_ctx, HQ=hq, HKV=hk, D=head_dim, BLOCK_M=dispatch.block_m,
                                          BLOCK_N=dispatch.block_n, num_warps=dispatch.num_warps,
                                          num_stages=dispatch.num_stages,
                                          matrix_instr_nonkdim=dispatch.matrix_instr_nonkdim)
    dispatch.convert_entry[triton.cdiv(n_ctx, dispatch.convert_block_m),
                           batch * hq](dq_acc, dq, N=n_ctx, D=head_dim, BLOCK_M=dispatch.convert_block_m,
                                       num_warps=dispatch.convert_num_warps,
                                       matrix_instr_nonkdim=dispatch.matrix_instr_nonkdim)


@triton.jit
def _attn_bwd_dq_native_convert_kernel(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Restore the logical [M,D] order of native-swizzled BF16 dQ."""
    native_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (256, 512, 1024, 8, 2, 2048, 16, 32),
            (1, 128, 4, 64, 4096, 8192),
        ),
    )
    store_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (256, 512, 1024, 8, 128, 2048, 16, 32),
            (1, 2, 4, 64, 4096, 8192),
        ),
    )
    pid_m = tl.program_id(0)
    batch_head = tl.program_id(1)
    max_bf16_buffer_elements: tl.constexpr = 1 << 30
    head_fits_buffer: tl.constexpr = N * D <= max_bf16_buffer_elements
    tensor_base = batch_head.to(tl.int64) * N * D
    if head_fits_buffer:
        tile_m_base = pid_m * BLOCK_M
    else:
        tensor_base += pid_m.to(tl.int64) * BLOCK_M * D
        tile_m_base = 0
    DQ_ACC = DQ_ACC + tensor_base
    DQ = DQ + tensor_base
    native_m = tile_m_base + tl.arange(0, BLOCK_M)
    native_d = tl.arange(0, D)
    local_m = native_m & 15
    tile_m = native_m - local_m
    d_swizzled = ((native_d & 1)
                  | ((native_d & 2) << 6)
                  | ((native_d & 12) << 3)
                  | ((native_d & 48) << 5)
                  | ((native_d & 64) << 2))
    native_offsets = (tile_m[:, None] * D + (local_m[:, None] << 1) + d_swizzled[None, :]).to(tl.int32)
    native_offsets = tl.max_contiguous(native_offsets, [1, 4])
    # Reading the swizzled accumulator needs native MFMA ownership, but this
    # requirement may remain soft and be absorbed by layout propagation.
    native_offsets = tlx.require_layout(native_offsets, native_layout, pin=False)
    values = tlx.buffer_load(DQ_ACC, native_offsets, contiguity=4)
    # Keep this one hard: softening the native-to-store conversion makes the
    # current compiler materialize the transpose through 32 KiB of LDS.
    values = tlx.require_layout(values, store_layout, pin=True)

    store_m = tile_m_base + tl.arange(0, BLOCK_M)
    store_d = tl.arange(0, D)
    store_offsets = (store_m[:, None] * D + store_d[None, :]).to(tl.int32)
    tl.store(DQ + store_offsets, values)


@triton.jit
def _attn_bwd_dkdv_dq_d128_exact_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SCHEDULED_MFMA: tl.constexpr,
):
    """Four-warp MFMA/LDS port of Gluon's short D128 owner.

    This is deliberately a narrow BF16 kernel.  The LDS K/V tile and the
    BM16 Q/dO ring use the same eight-value direct-to-LDS ownership as the
    CDNA4 Gluon kernel.  Explicit MFMA and dot-operand layouts keep score,
    dP, dQ, dK, and dV in their native wave ownership; dS is exchanged through
    LDS so no register transpose is needed between the dQ and dK consumers.
    """
    tl.static_assert(BLOCK_M == 16)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(D == 128)
    tl.static_assert(N == 200)
    batch_head = tl.program_id(1)

    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    offs_d_half = tl.arange(0, D // 2)
    tensor_base = batch_head * N * D
    key_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    key_mask = offs_n[:, None] < N

    # Four warps × 64 lanes own 256 elements of the BM16 Q/dO tile.  The
    # value bits describe the eight contiguous BF16 elements copied by each
    # lane; the first six thread bits are lane bits and the last two are warp
    # bits on gfx950.
    qdo_async_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2)),
        stride=((8, 16, 32, 64, 1024, 512, 128, 256), (1, 2, 4)),
    )
    # K/V use the same cooperative ownership, with seven value bits covering
    # the full 256x128 tile.
    kv_async_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2)),
        stride=((8, 16, 32, 64, 2048, 4096, 128, 256), (1, 2, 4, 1024, 512, 8192, 16384)),
    )

    qdo_smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [8, 0],
            [4, 0],
            [1, 0],
            [2, 0],
        ],
        [BLOCK_M, D],
    )
    v_pad: tl.constexpr = 16 if IS_CAUSAL else 32
    kv_smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(1024, v_pad)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_N, D],
    )
    # The MHA N=200 path uses Gluon's bank-rotated physical K image.  Direct
    # global-to-LDS writes target a rank-3 [N, D/8, 8] image; the subsequent
    # reinterpretation exposes the same bytes as a rank-2 [N, D] tile whose
    # SharedLinear mapping gives the MFMA transpose-read path its bank rotation.
    k_raw_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
            [128, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_tiled_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 64],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 64],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    # Four warps cooperatively populate the rank-3 image.  The shape/stride
    # expands to the same register/lane/warp bases as Gluon's
    # DistributedLinearLayout, including the final eight-contiguous BF16
    # values owned by each lane.
    k_raw_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (8, 8, 2)),
        stride=((8, 512), (1, 2048, 16384)),
    )
    # dS is written as [N,M] and read both in its native ownership for dK and
    # through a descriptor transpose for dQ.  The interval pad keeps the two
    # consumers bank-disjoint, matching Gluon's 0x120-byte stripe pitch.
    ds_smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(128, 16)],
        [
            [0, 1],
            [0, 2],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
            [0, 4],
            [0, 8],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
        ],
        [BLOCK_N, BLOCK_M],
    )

    # These are the exact CDNA4 MFMA ownerships used by Gluon.  The score and
    # dK/dV paths distribute waves over N, while dQ distributes them over D.
    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_md: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    # Q and dO share a two-stage producer cadence. One complete async group
    # remains ahead of the current score/dP consumers without extending the
    # causal Q-address live range by another tile.
    Q_STAGES: tl.constexpr = 2
    Q_LOOKAHEAD: tl.constexpr = 1
    # A direct resident V load removes one LDS round trip and wins for the
    # full-attention schedule. In the causal schedule its VMEM burst competes
    # with the Q/dO producer, so retain async V-to-LDS there.
    DIRECT_V: tl.constexpr = not IS_CAUSAL
    # Preserve each large-dK pair / small-dQ pair as a distinct scheduling
    # group. Mask zero prevents LLVM from dissolving the intended LDS-read,
    # partial-wait, and MFMA grouping while still emitting no runtime barrier.
    MFMA_BRAID_BARRIER_MASK: tl.constexpr = 0
    k_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    v_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    dot_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    pt_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=8)
    do_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=8)
    dst_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=8)
    q_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=8)
    ds_op0_md: tl.constexpr = tlx.dot_operand_layout(0, mma_md, k_width=8)
    k_op1_md: tl.constexpr = tlx.dot_operand_layout(1, mma_md, k_width=8)

    k_raw_buffer = tlx.local_alloc((BLOCK_N, D // 8, 8), tl.bfloat16, 1, layout=k_raw_smem_layout)
    k_buffer = tlx.local_reinterpret(tlx.local_view(k_raw_buffer, 0), tl.bfloat16, [BLOCK_N, D],
                                     layout=k_tiled_smem_layout)
    if not DIRECT_V:
        v_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_smem_layout)
    q_buffers = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, Q_STAGES, layout=qdo_smem_layout)
    do_buffers = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=qdo_smem_layout)
    if DIRECT_V:
        # V is loaded directly into its persistent score/dP MFMA operand.
        # Only the two alternating dS stages need this allocation.
        ds_buffers = tlx.local_alloc(
            (BLOCK_N, BLOCK_M),
            tl.bfloat16,
            2,
            layout=ds_smem_layout,
        )
    else:
        # V is consumed into the persistent v_nm register value before the
        # first dS publish. Reuse its now-dead 64-KiB LDS image for both dS
        # stages, so lagging dQ does not increase the allocation.
        ds_buffers = tlx.local_alloc(
            (BLOCK_N, BLOCK_M),
            tl.bfloat16,
            2,
            layout=ds_smem_layout,
            reuse=v_buffer,
        )

    # Masked direct-to-LDS copies leave OOB rows untouched.  Clear only the
    # aligned K suffix needed by the N=200 tile; this preserves the valid K
    # rows while preventing undefined LDS values from entering dQ MFMA.
    # The current TLX AMD buffer-op conversion cannot lower a rank-3
    # memdesc_subslice in the same pipeline as a direct-to-LDS copy.  Keep the
    # physical image initialized with the same lane ownership for now; the
    # valid K rows are overwritten by the async copy below and the aligned tail
    # remains zero without relying on masked-copy fallback semantics.
    tlx.local_store(
        tlx.local_view(k_raw_buffer, 0),
        tlx.zeros((BLOCK_N, D // 8, 8), tl.bfloat16, layout=k_raw_async_layout),
    )
    if not DIRECT_V:
        tlx.local_store(
            tlx.local_view(v_buffer, 0),
            tlx.zeros((BLOCK_N, D), tl.bfloat16, layout=kv_async_layout),
        )
    tl.debug_barrier()
    # Invert the physical XOR view used by k_tiled_smem_layout.  The final
    # value axis remains eight contiguous BF16 elements, so the compiler can
    # lower one 128-bit direct-to-LDS transaction per lane.
    raw_n = tl.arange(0, BLOCK_N)
    raw_dg = tl.arange(0, D // 8)
    raw_v = tl.arange(0, 8)
    k_phys = raw_n[:, None, None] * D + raw_dg[None, :, None] * 8
    k_d_base = ((k_phys & 0x8) | (((k_phys >> 9) & 0x3) << 4) | ((((k_phys >> 4) ^ (k_phys >> 8)) & 0x1) << 6))
    k_n = (((k_phys >> 5) & 0x7) | (((k_phys >> 8) & 0x1) << 3) | (((k_phys >> 11) & 0xf) << 4))
    k_offsets = (tensor_base + k_n * D + k_d_base + raw_v[None, None, :])
    # The last raw axis is the eight-element BF16 vector issued by each lane.
    # Preserve Gluon's alignment/contiguity facts before lowering the offsets
    # to the direct-to-LDS buffer operation; without them AxisInfo can split
    # the vector and leave an unresolved descriptor conversion in LLIR.
    k_offsets = tl.multiple_of(k_offsets, [1, 1, 8])
    k_offsets = tl.max_contiguous(k_offsets, [1, 1, 8])
    # These exact-path requirements stay soft: they select the transient
    # async/MFMA ownership but do not pin it through the loop-carried dot chain.
    # Fixed output ownership below continues to use the pin=True default.
    k_offsets = tlx.require_layout(k_offsets.to(tl.int32), k_raw_async_layout, pin=False)
    k_load_mask = tlx.require_layout(tl.broadcast_to(k_n < N, k_offsets.shape), k_raw_async_layout, pin=False)
    k_token = tlx.buffer_load_to_local(
        tlx.local_view(k_raw_buffer, 0),
        K,
        k_offsets,
        mask=k_load_mask,
    )
    if DIRECT_V:
        tlx.async_load_commit_group([k_token])
        # Match V's final dot-operand ownership at the global load. It is read
        # once and remains live for the full query walk, so an LDS round trip
        # provides no reuse. Mask the N=200 tail before constructing the
        # resident BF16 fragments.
        v_offsets = tlx.require_layout(key_ptrs.to(tl.int32), v_op0_nm, pin=False)
        v_load_mask = tlx.require_layout(tl.broadcast_to(key_mask, v_offsets.shape), v_op0_nm, pin=False)
        v_zero = tlx.zeros((BLOCK_N, D), tl.bfloat16, layout=v_op0_nm)
        v_nm = tlx.buffer_load(V, v_offsets, mask=v_load_mask, other=v_zero)
        v_nm = tlx.require_layout(v_nm, v_op0_nm, pin=False)
    else:
        key_offsets = tlx.require_layout(key_ptrs.to(tl.int32), kv_async_layout, pin=False)
        key_load_mask = tlx.require_layout(
            tl.broadcast_to(key_mask, key_offsets.shape),
            kv_async_layout,
            pin=False,
        )
        v_token = tlx.buffer_load_to_local(
            tlx.local_view(v_buffer, 0),
            V,
            key_offsets,
            mask=key_load_mask,
        )
        tlx.async_load_commit_group([k_token, v_token])
    kv_wait = tlx.async_load_wait_group(0)
    k_nm = tlx.local_load(k_buffer, token=kv_wait, layout=k_op0_nm)
    if not DIRECT_V:
        v_nm = tlx.local_load(tlx.local_view(v_buffer, 0), token=kv_wait, layout=v_op0_nm)
        # Every wave must finish reading V before its aliased LDS allocation
        # is reused by the first dS stage.
        tl.debug_barrier()

    # The baseline keeps dK as four 32-column groups, each containing two
    # native output tiles per wave. The scheduled-MFMA experiment splits those
    # groups once more along N so each value is exactly one persistent native
    # accumulator per wave and can be braided with one delayed-dQ pair.
    if SCHEDULED_MFMA:
        dk_0_lo = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_0_hi = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_1_lo = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_1_hi = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_2_lo = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_2_hi = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_3_lo = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
        dk_3_hi = tlx.zeros((BLOCK_N // 2, 32), tl.float32, layout=mma_nd)
    else:
        dk_0 = tlx.zeros((BLOCK_N, 32), tl.float32, layout=mma_nd)
        dk_1 = tlx.zeros((BLOCK_N, 32), tl.float32, layout=mma_nd)
        dk_2 = tlx.zeros((BLOCK_N, 32), tl.float32, layout=mma_nd)
        dk_3 = tlx.zeros((BLOCK_N, 32), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    num_m_blocks: tl.constexpr = tl.cdiv(N, BLOCK_M)
    # N=200 has seven live native K=32 reduction bands. Rows 224:255 are
    # entirely out of bounds, so issuing an eighth dQ MFMA pair only
    # accumulates zeros.
    num_dq_bands: tl.constexpr = tl.cdiv(N, 32)
    log2e: tl.constexpr = 1.4426950408889634

    first_m = tl.arange(0, BLOCK_M)
    first_ptrs = tensor_base + first_m[:, None] * D + offs_d[None, :]
    first_mask = first_m[:, None] < N
    first_offsets = tlx.require_layout(first_ptrs.to(tl.int32), qdo_async_layout, pin=False)
    first_load_mask = tlx.require_layout(tl.broadcast_to(first_mask, first_offsets.shape), qdo_async_layout, pin=False)
    first_q_token = tlx.buffer_load_to_local(tlx.local_view(q_buffers, 0), Q, first_offsets, mask=first_load_mask)
    first_do_token = tlx.buffer_load_to_local(tlx.local_view(do_buffers, 0), DO, first_offsets, mask=first_load_mask)
    tlx.async_load_commit_group([first_q_token, first_do_token])

    # Compile phase 0 as a prologue and phases 1..last as the steady bridge.
    # The static outer loop removes the previous-dS path from the prologue.
    for bridge_phase in tl.static_range(0, 2):
        for m_block in range(
                0 if bridge_phase == 0 else 1,
                1 if bridge_phase == 0 else num_m_blocks,
        ):
            if IS_CAUSAL:
                current_slot = m_block % Q_STAGES
                current_do_slot = m_block % 2
                # The final phase consumes the outstanding current group but
                # has no future consumer. Drain it with wait(0) instead of
                # issuing and clearing an unused out-of-range Q/dO refill.
                if m_block + 1 < num_m_blocks:
                    next_slot = (m_block + Q_LOOKAHEAD) % Q_STAGES
                    next_do_slot = 1 - current_do_slot
                    next_q_m = (m_block + Q_LOOKAHEAD) * BLOCK_M + tl.arange(0, BLOCK_M)
                    next_do_m = (m_block + 1) * BLOCK_M + tl.arange(0, BLOCK_M)
                    next_q_ptrs = tensor_base + next_q_m[:, None] * D + offs_d[None, :]
                    next_do_ptrs = tensor_base + next_do_m[:, None] * D + offs_d[None, :]
                    next_q_mask = next_q_m[:, None] < N
                    next_do_mask = next_do_m[:, None] < N
                    if (m_block + Q_LOOKAHEAD + 1) * BLOCK_M > N:
                        tlx.local_store(
                            tlx.local_view(q_buffers, next_slot),
                            tlx.zeros((BLOCK_M, D), tl.bfloat16, layout=qdo_async_layout),
                        )
                    if (m_block + 2) * BLOCK_M > N:
                        tlx.local_store(
                            tlx.local_view(do_buffers, next_do_slot),
                            tlx.zeros((BLOCK_M, D), tl.bfloat16, layout=qdo_async_layout),
                        )
                    if ((m_block + Q_LOOKAHEAD + 1) * BLOCK_M > N or (m_block + 2) * BLOCK_M > N):
                        tl.debug_barrier()
                    next_q_offsets = tlx.require_layout(next_q_ptrs.to(tl.int32), qdo_async_layout, pin=False)
                    next_q_load_mask = tlx.require_layout(
                        tl.broadcast_to(next_q_mask, next_q_offsets.shape),
                        qdo_async_layout,
                        pin=False,
                    )
                    next_do_offsets = tlx.require_layout(next_do_ptrs.to(tl.int32), qdo_async_layout, pin=False)
                    next_do_load_mask = tlx.require_layout(
                        tl.broadcast_to(next_do_mask, next_do_offsets.shape),
                        qdo_async_layout,
                        pin=False,
                    )
                    next_q_token = tlx.buffer_load_to_local(
                        tlx.local_view(q_buffers, next_slot),
                        Q,
                        next_q_offsets,
                        mask=next_q_load_mask,
                    )
                    next_do_token = tlx.buffer_load_to_local(
                        tlx.local_view(do_buffers, next_do_slot),
                        DO,
                        next_do_offsets,
                        mask=next_do_load_mask,
                    )
                    tlx.async_load_commit_group([next_q_token, next_do_token])
                    qdo_wait = tlx.async_load_wait_group(1)
                else:
                    qdo_wait = tlx.async_load_wait_group(0)
                do_slot = current_do_slot
            else:
                current_slot = m_block % 2
                next_slot = 1 - current_slot
                next_m = (m_block + 1) * BLOCK_M + tl.arange(0, BLOCK_M)
                next_ptrs = tensor_base + next_m[:, None] * D + offs_d[None, :]
                next_mask = next_m[:, None] < N
                if (m_block + 2) * BLOCK_M > N:
                    tlx.local_store(
                        tlx.local_view(q_buffers, next_slot),
                        tlx.zeros((BLOCK_M, D), tl.bfloat16, layout=qdo_async_layout),
                    )
                    tlx.local_store(
                        tlx.local_view(do_buffers, next_slot),
                        tlx.zeros((BLOCK_M, D), tl.bfloat16, layout=qdo_async_layout),
                    )
                    tl.debug_barrier()
                next_offsets = tlx.require_layout(next_ptrs.to(tl.int32), qdo_async_layout, pin=False)
                next_load_mask = tlx.require_layout(
                    tl.broadcast_to(next_mask, next_offsets.shape),
                    qdo_async_layout,
                    pin=False,
                )
                next_q_token = tlx.buffer_load_to_local(
                    tlx.local_view(q_buffers, next_slot),
                    Q,
                    next_offsets,
                    mask=next_load_mask,
                )
                next_do_token = tlx.buffer_load_to_local(
                    tlx.local_view(do_buffers, next_slot),
                    DO,
                    next_offsets,
                    mask=next_load_mask,
                )
                tlx.async_load_commit_group([next_q_token, next_do_token])
                qdo_wait = tlx.async_load_wait_group(1)
                do_slot = current_slot

            q_view = tlx.local_view(q_buffers, current_slot)
            do_view = tlx.local_view(do_buffers, do_slot)
            q_t = tlx.local_load(tlx.local_trans(q_view), token=qdo_wait, layout=qt_op1_nm)
            do_t = tlx.local_load(tlx.local_trans(do_view), token=qdo_wait, layout=dot_op1_nm)
            q_nd = tlx.local_load(q_view, token=qdo_wait, layout=q_op1_nd)
            do_nd = tlx.local_load(do_view, token=qdo_wait, layout=do_op1_nd)
            q_nd_0 = tlx.extract_slice(q_nd, [BLOCK_M, 32], [0, 0])
            q_nd_1 = tlx.extract_slice(q_nd, [BLOCK_M, 32], [0, 32])
            q_nd_2 = tlx.extract_slice(q_nd, [BLOCK_M, 32], [0, 64])
            q_nd_3 = tlx.extract_slice(q_nd, [BLOCK_M, 32], [0, 96])

            offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
            lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
            delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
            score_acc = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
            score_acc = tl.dot(k_nm, q_t, acc=score_acc, out_dtype=score_acc.dtype)
            lse_full = tl.broadcast_to(lse[None, :] * log2e, (BLOCK_N, BLOCK_M))
            lse_full = tlx.require_layout(lse_full, mma_nm, pin=False)
            qk_scale_full = tlx.require_layout(
                tl.full((BLOCK_N, BLOCK_M), SM_SCALE * log2e, dtype=tl.float32),
                mma_nm,
                pin=False,
            )
            scores_t = tl.fma(score_acc, qk_scale_full, -lse_full)
            valid = key_mask & (offs_m[None, :] < N)
            if IS_CAUSAL:
                valid = valid & (offs_n[:, None] <= offs_m[None, :])
            valid = tlx.require_layout(valid, mma_nm, pin=False)
            neg_inf = tlx.require_layout(
                tl.full((BLOCK_N, BLOCK_M), float("-inf"), dtype=tl.float32),
                mma_nm,
                pin=False,
            )
            scores_t = tl.where(valid, scores_t, neg_inf)
            p_t = tlx.require_layout(tl.math.exp2(scores_t), mma_nm, pin=False)

            dpt_acc = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
            dpt_acc = tl.dot(v_nm, do_t, acc=dpt_acc, out_dtype=dpt_acc.dtype)
            delta_full = tl.broadcast_to(delta[None, :], (BLOCK_N, BLOCK_M))
            delta_full = tlx.require_layout(delta_full, mma_nm, pin=False)
            ds_t = p_t * (dpt_acc - delta_full)
            # Ordinary casts retain the score MFMA ownership. The LDS store
            # reconciles that transient register layout with its shared consumer.
            ds_bf16 = ds_t.to(tl.bfloat16)

            # Keep the current dS value in dK operand ownership.  Rotate the
            # four 2-way N subdimensions into the native CDNA4 dK operand
            # order before requesting that ownership.  This is the same
            # register-only permutation used by V171; unlike a direct
            # score-layout -> dK-layout conversion, it gives propagation an
            # aligned representation and avoids publishing/reloading current
            # dS merely to redistribute it through LDS.
            pt_nd = tl.reshape(p_t.to(tl.bfloat16), (2, 2, 2, 2, 16, BLOCK_M))
            pt_nd = tl.permute(pt_nd, (0, 2, 3, 1, 4, 5))
            pt_nd = tl.reshape(pt_nd, (BLOCK_N, BLOCK_M))
            pt_nd = tlx.require_layout(pt_nd, pt_op0_nd, pin=False)
            ds_nd = tl.reshape(ds_bf16, (2, 2, 2, 2, 16, BLOCK_M))
            ds_nd = tl.permute(ds_nd, (0, 2, 3, 1, 4, 5))
            ds_nd = tl.reshape(ds_nd, (BLOCK_N, BLOCK_M))
            ds_nd = tlx.require_layout(ds_nd, dst_op0_nd, pin=False)
            if SCHEDULED_MFMA:
                ds_nd_lo = tlx.extract_slice(
                    ds_nd,
                    [BLOCK_N // 2, BLOCK_M],
                    [0, 0],
                )
                ds_nd_hi = tlx.extract_slice(
                    ds_nd,
                    [BLOCK_N // 2, BLOCK_M],
                    [BLOCK_N // 2, 0],
                )

            current_ds_slot = m_block % 2
            tlx.local_store(tlx.local_view(ds_buffers, current_ds_slot), ds_bf16)
            # dV and dK are register-ready while the current publication and
            # previous-dQ LDS reads progress.
            dv = tl.dot(pt_nd, do_nd, acc=dv, out_dtype=dv.dtype)
            if bridge_phase == 1:
                previous_ds_slot = (m_block - 1) % 2
                previous_ds_full = tlx.local_load(
                    tlx.local_trans(tlx.local_view(ds_buffers, previous_ds_slot)),
                    layout=ds_op0_md,
                    relaxed=True,
                )
                previous_ds_0 = tlx.extract_slice(
                    previous_ds_full,
                    [BLOCK_M, 32],
                    [0, 0],
                )
                dq_a = tlx.zeros((BLOCK_M, D // 2), tl.float32, layout=mma_md)
                dq_b = tlx.zeros((BLOCK_M, D // 2), tl.float32, layout=mma_md)

                # Launch the first delayed-dQ band reads before current dK.
                # The two output halves are independent accumulator chains;
                # keeping the K reduction in 32-row bands prevents all of K
                # and previous dS from becoming live at once.
                k_a_0 = tlx.local_load(
                    tlx.local_slice(k_buffer, [0, 0], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
                k_b_0 = tlx.local_load(
                    tlx.local_slice(k_buffer, [0, D // 2], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )

            # Explicit V171-style ready-work braid. Each dK group lowers to
            # two independent 32x32x16 MFMAs per wave. Each dQ band contributes
            # one 16x16x32 update to each of the independent A/B chains. The
            # first four dQ bands are separated by the four current-dK groups;
            # the remaining bands drain after all eight dK updates have issued.
            # Start the next band's K-A read before each current dQ pair. It
            # remains behind the current K-A/K-B operands in the LDS queue, so
            # partial waits can preserve useful read work across both chains.
            if SCHEDULED_MFMA:
                dk_0_lo = tlx.amd_scheduled_mfma(
                    ds_nd_lo,
                    q_nd_0,
                    dk_0_lo,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
                dk_0_hi = tlx.amd_scheduled_mfma(
                    ds_nd_hi,
                    q_nd_0,
                    dk_0_hi,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
            else:
                dk_0 = tl.dot(ds_nd, q_nd_0, acc=dk_0, out_dtype=dk_0.dtype)

            if bridge_phase == 1:
                previous_ds_1 = tlx.extract_slice(
                    previous_ds_full,
                    [BLOCK_M, 32],
                    [0, 32],
                )
                k_a_1 = tlx.local_load(
                    tlx.local_slice(k_buffer, [32, 0], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
                if SCHEDULED_MFMA:
                    dq_a = tlx.amd_scheduled_mfma(
                        previous_ds_0,
                        k_a_0,
                        dq_a,
                        resident_operand=1,
                        accumulator_role="transient",
                        initialize=True,
                    )
                    dq_b = tlx.amd_scheduled_mfma(
                        previous_ds_0,
                        k_b_0,
                        dq_b,
                        resident_operand=1,
                        accumulator_role="transient",
                        initialize=True,
                    )
                else:
                    tlx.amd_sched_barrier(MFMA_BRAID_BARRIER_MASK)
                    dq_a = tl.dot(previous_ds_0, k_a_0, acc=dq_a, out_dtype=dq_a.dtype)
                    dq_b = tl.dot(previous_ds_0, k_b_0, acc=dq_b, out_dtype=dq_b.dtype)
                k_b_1 = tlx.local_load(
                    tlx.local_slice(k_buffer, [32, D // 2], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
                previous_ds_2 = tlx.extract_slice(
                    previous_ds_full,
                    [BLOCK_M, 32],
                    [0, 64],
                )
                k_a_2 = tlx.local_load(
                    tlx.local_slice(k_buffer, [64, 0], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
            if SCHEDULED_MFMA:
                dk_1_lo = tlx.amd_scheduled_mfma(
                    ds_nd_lo,
                    q_nd_1,
                    dk_1_lo,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
                dk_1_hi = tlx.amd_scheduled_mfma(
                    ds_nd_hi,
                    q_nd_1,
                    dk_1_hi,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
            else:
                dk_1 = tl.dot(ds_nd, q_nd_1, acc=dk_1, out_dtype=dk_1.dtype)

            if bridge_phase == 1:
                if SCHEDULED_MFMA:
                    dq_a = tlx.amd_scheduled_mfma(
                        previous_ds_1,
                        k_a_1,
                        dq_a,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                    dq_b = tlx.amd_scheduled_mfma(
                        previous_ds_1,
                        k_b_1,
                        dq_b,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                else:
                    tlx.amd_sched_barrier(MFMA_BRAID_BARRIER_MASK)
                    dq_a = tl.dot(previous_ds_1, k_a_1, acc=dq_a, out_dtype=dq_a.dtype)
                    dq_b = tl.dot(previous_ds_1, k_b_1, acc=dq_b, out_dtype=dq_b.dtype)
                k_b_2 = tlx.local_load(
                    tlx.local_slice(k_buffer, [64, D // 2], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
                previous_ds_3 = tlx.extract_slice(
                    previous_ds_full,
                    [BLOCK_M, 32],
                    [0, 96],
                )
                k_a_3 = tlx.local_load(
                    tlx.local_slice(k_buffer, [96, 0], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
            if SCHEDULED_MFMA:
                dk_2_lo = tlx.amd_scheduled_mfma(
                    ds_nd_lo,
                    q_nd_2,
                    dk_2_lo,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
                dk_2_hi = tlx.amd_scheduled_mfma(
                    ds_nd_hi,
                    q_nd_2,
                    dk_2_hi,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
            else:
                dk_2 = tl.dot(ds_nd, q_nd_2, acc=dk_2, out_dtype=dk_2.dtype)

            if bridge_phase == 1:
                if SCHEDULED_MFMA:
                    dq_a = tlx.amd_scheduled_mfma(
                        previous_ds_2,
                        k_a_2,
                        dq_a,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                    dq_b = tlx.amd_scheduled_mfma(
                        previous_ds_2,
                        k_b_2,
                        dq_b,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                else:
                    tlx.amd_sched_barrier(MFMA_BRAID_BARRIER_MASK)
                    dq_a = tl.dot(previous_ds_2, k_a_2, acc=dq_a, out_dtype=dq_a.dtype)
                    dq_b = tl.dot(previous_ds_2, k_b_2, acc=dq_b, out_dtype=dq_b.dtype)
                k_b_3 = tlx.local_load(
                    tlx.local_slice(k_buffer, [96, D // 2], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
                previous_ds_4 = tlx.extract_slice(
                    previous_ds_full,
                    [BLOCK_M, 32],
                    [0, 128],
                )
                k_a_4 = tlx.local_load(
                    tlx.local_slice(k_buffer, [128, 0], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
            if SCHEDULED_MFMA:
                dk_3_lo = tlx.amd_scheduled_mfma(
                    ds_nd_lo,
                    q_nd_3,
                    dk_3_lo,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
                dk_3_hi = tlx.amd_scheduled_mfma(
                    ds_nd_hi,
                    q_nd_3,
                    dk_3_hi,
                    accumulator_role="persistent",
                    initialize=bridge_phase == 0,
                )
            else:
                dk_3 = tl.dot(ds_nd, q_nd_3, acc=dk_3, out_dtype=dk_3.dtype)

            if bridge_phase == 1:
                if SCHEDULED_MFMA:
                    dq_a = tlx.amd_scheduled_mfma(
                        previous_ds_3,
                        k_a_3,
                        dq_a,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                    dq_b = tlx.amd_scheduled_mfma(
                        previous_ds_3,
                        k_b_3,
                        dq_b,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                else:
                    tlx.amd_sched_barrier(MFMA_BRAID_BARRIER_MASK)
                    dq_a = tl.dot(previous_ds_3, k_a_3, acc=dq_a, out_dtype=dq_a.dtype)
                    dq_b = tl.dot(previous_ds_3, k_b_3, acc=dq_b, out_dtype=dq_b.dtype)
                k_b_4 = tlx.local_load(
                    tlx.local_slice(k_buffer, [128, D // 2], [32, D // 2]),
                    token=kv_wait,
                    layout=k_op1_md,
                    relaxed=True,
                )
                if SCHEDULED_MFMA:
                    dq_a = tlx.amd_scheduled_mfma(
                        previous_ds_4,
                        k_a_4,
                        dq_a,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                    dq_b = tlx.amd_scheduled_mfma(
                        previous_ds_4,
                        k_b_4,
                        dq_b,
                        resident_operand=1,
                        accumulator_role="transient",
                    )
                else:
                    dq_a = tl.dot(previous_ds_4, k_a_4, acc=dq_a, out_dtype=dq_a.dtype)
                    dq_b = tl.dot(previous_ds_4, k_b_4, acc=dq_b, out_dtype=dq_b.dtype)
                for dq_band in tl.static_range(5, num_dq_bands):
                    previous_ds_band = tlx.extract_slice(
                        previous_ds_full,
                        [BLOCK_M, 32],
                        [0, dq_band * 32],
                    )
                    k_a_band = tlx.local_load(
                        tlx.local_slice(
                            k_buffer,
                            [dq_band * 32, 0],
                            [32, D // 2],
                        ),
                        token=kv_wait,
                        layout=k_op1_md,
                        relaxed=True,
                    )
                    k_b_band = tlx.local_load(
                        tlx.local_slice(
                            k_buffer,
                            [dq_band * 32, D // 2],
                            [32, D // 2],
                        ),
                        token=kv_wait,
                        layout=k_op1_md,
                        relaxed=True,
                    )
                    if SCHEDULED_MFMA:
                        dq_a = tlx.amd_scheduled_mfma(
                            previous_ds_band,
                            k_a_band,
                            dq_a,
                            resident_operand=1,
                            accumulator_role="transient",
                        )
                        dq_b = tlx.amd_scheduled_mfma(
                            previous_ds_band,
                            k_b_band,
                            dq_b,
                            resident_operand=1,
                            accumulator_role="transient",
                        )
                    else:
                        dq_a = tl.dot(previous_ds_band, k_a_band, acc=dq_a, out_dtype=dq_a.dtype)
                        dq_b = tl.dot(previous_ds_band, k_b_band, acc=dq_b, out_dtype=dq_b.dtype)

                if SCHEDULED_MFMA:
                    dq_a, dq_b, _ = tlx.amd_mfma_commit(
                        (dq_a, dq_b),
                        k_b_band,
                    )

                dq_scale_half = tlx.require_layout(
                    tl.full((BLOCK_M, D // 2), SM_SCALE, dtype=tl.float32),
                    mma_md,
                    pin=False,
                )
                dq_a = dq_a * dq_scale_half
                dq_b = dq_b * dq_scale_half
                previous_offs_m = (m_block - 1) * BLOCK_M + tl.arange(0, BLOCK_M)
                previous_q_ptrs_a = (tensor_base + previous_offs_m[:, None] * D + offs_d_half[None, :])
                previous_q_ptrs_b = previous_q_ptrs_a + D // 2
                previous_q_ptrs_a = tlx.require_layout(previous_q_ptrs_a, mma_md, pin=False)
                previous_q_ptrs_b = tlx.require_layout(previous_q_ptrs_b, mma_md, pin=False)
                previous_q_mask = tl.broadcast_to(
                    previous_offs_m[:, None] < N,
                    previous_q_ptrs_a.shape,
                )
                previous_q_mask = tlx.require_layout(previous_q_mask, mma_md, pin=False)
                dq_a_ptrs = tlx.require_layout(DQ + previous_q_ptrs_a, mma_md, pin=False)
                dq_b_ptrs = tlx.require_layout(DQ + previous_q_ptrs_b, mma_md, pin=False)
                tl.store(dq_a_ptrs, dq_a.to(tl.bfloat16), mask=previous_q_mask)
                tl.store(dq_b_ptrs, dq_b.to(tl.bfloat16), mask=previous_q_mask)

            # Both relaxed consumers must finish before the next phase can
            # recycle the older alternating stage.
            tl.debug_barrier()

    # Drain dQ for the last phase after the final current-dK/previous-dQ bridge.
    last_m_block: tl.constexpr = num_m_blocks - 1
    last_ds_slot: tl.constexpr = last_m_block % 2
    last_ds_full = tlx.local_load(
        tlx.local_trans(tlx.local_view(ds_buffers, last_ds_slot)),
        layout=ds_op0_md,
        relaxed=True,
    )
    last_dq_a = tlx.zeros((BLOCK_M, D // 2), tl.float32, layout=mma_md)
    last_dq_b = tlx.zeros((BLOCK_M, D // 2), tl.float32, layout=mma_md)
    for dq_band in tl.static_range(0, num_dq_bands):
        last_ds_band = tlx.extract_slice(
            last_ds_full,
            [BLOCK_M, 32],
            [0, dq_band * 32],
        )
        last_k_a_band = tlx.local_load(
            tlx.local_slice(
                k_buffer,
                [dq_band * 32, 0],
                [32, D // 2],
            ),
            token=kv_wait,
            layout=k_op1_md,
            relaxed=True,
        )
        last_k_b_band = tlx.local_load(
            tlx.local_slice(
                k_buffer,
                [dq_band * 32, D // 2],
                [32, D // 2],
            ),
            token=kv_wait,
            layout=k_op1_md,
            relaxed=True,
        )
        last_dq_a = tl.dot(last_ds_band, last_k_a_band, acc=last_dq_a, out_dtype=last_dq_a.dtype)
        last_dq_b = tl.dot(last_ds_band, last_k_b_band, acc=last_dq_b, out_dtype=last_dq_b.dtype)
    last_dq_scale = tlx.require_layout(
        tl.full((BLOCK_M, D // 2), SM_SCALE, dtype=tl.float32),
        mma_md,
        pin=False,
    )
    last_dq_a = last_dq_a * last_dq_scale
    last_dq_b = last_dq_b * last_dq_scale
    last_offs_m = last_m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    last_q_ptrs_a = tensor_base + last_offs_m[:, None] * D + offs_d_half[None, :]
    last_q_ptrs_b = last_q_ptrs_a + D // 2
    last_q_ptrs_a = tlx.require_layout(last_q_ptrs_a, mma_md, pin=False)
    last_q_ptrs_b = tlx.require_layout(last_q_ptrs_b, mma_md, pin=False)
    last_q_mask = tl.broadcast_to(last_offs_m[:, None] < N, last_q_ptrs_a.shape)
    last_q_mask = tlx.require_layout(last_q_mask, mma_md, pin=False)
    last_dq_a_ptrs = tlx.require_layout(DQ + last_q_ptrs_a, mma_md, pin=False)
    last_dq_b_ptrs = tlx.require_layout(DQ + last_q_ptrs_b, mma_md, pin=False)
    tl.store(last_dq_a_ptrs, last_dq_a.to(tl.bfloat16), mask=last_q_mask)
    tl.store(last_dq_b_ptrs, last_dq_b.to(tl.bfloat16), mask=last_q_mask)

    tlx.async_load_wait_group(0)
    # Undo the current-dS operand rotation once, after the persistent dK
    # accumulation is complete. Keeping the inverse outside the phase loop
    # preserves logical [N, D] store order without lengthening the bridge.
    if SCHEDULED_MFMA:
        dk_0 = tl.cat(dk_0_lo, dk_0_hi, dim=0)
        dk_1 = tl.cat(dk_1_lo, dk_1_hi, dim=0)
        dk_2 = tl.cat(dk_2_lo, dk_2_hi, dim=0)
        dk_3 = tl.cat(dk_3_lo, dk_3_hi, dim=0)
    dk = tl.cat(tl.cat(dk_0, dk_1, dim=1), tl.cat(dk_2, dk_3, dim=1), dim=1)
    dk = tl.reshape(dk, (2, 2, 2, 2, 16, D))
    dk = tl.permute(dk, (0, 3, 1, 2, 4, 5))
    dk = tl.reshape(dk, (BLOCK_N, D))
    dk_mma = tlx.require_layout(dk, mma_nd)
    dk_mma *= SM_SCALE
    # Causal and non-causal modes use Gluon's whole-tile epilogue: pin each
    # completed accumulator in native MFMA ownership before narrowing, then
    # pin each final store to eight contiguous BF16 values per lane. The hard
    # ``require_layout`` anchors make each conversion boundary explicit;
    # Coalesce and AMD OptimizeEpilogue lower the ordinary cast to the same
    # MFMA -> BF16 -> vector handoff as a layout-preserving cast.
    # Gluon's newer full-attention D64-half epilogue raised TLX from 496 to 503
    # VGPR for N=200, so the lower-resource whole-tile epilogue remains used.
    # Pinning dV's final store ownership as well removes the non-causal spills
    # without adding causal spills on gfx950.
    dk_bf16 = dk_mma.to(tl.bfloat16)
    dk_vec = tlx.require_layout(dk_bf16, kv_async_layout)
    if IS_CAUSAL:
        # Do not reuse the range fragments from the prologue V load here.
        # Rebuilding each epilogue address gives LLVM/RA short, independent
        # live ranges instead of carrying fourteen VGPR address leaves through
        # the register-heavy dK/dQ bridge.
        dk_offs_n = tlx.rematerialized_range(0, BLOCK_N, 0)
        dk_offs_d = tlx.rematerialized_range(0, D, 1)
        dk_key_ptrs = (tensor_base + dk_offs_n[:, None] * D + dk_offs_d[None, :])
        dk_key_mask = dk_offs_n[:, None] < N
    else:
        dk_key_ptrs = key_ptrs
        dk_key_mask = key_mask
    tl.store(DK + dk_key_ptrs, dk_vec, mask=dk_key_mask)
    dv = tl.reshape(dv, (2, 2, 2, 2, 16, D))
    dv = tl.permute(dv, (0, 3, 1, 2, 4, 5))
    dv = tl.reshape(dv, (BLOCK_N, D))
    dv_mma = tlx.require_layout(dv, mma_nd)
    dv_bf16 = dv_mma.to(tl.bfloat16)
    dv_vec = tlx.require_layout(dv_bf16, kv_async_layout)
    if IS_CAUSAL:
        dv_offs_n = tlx.rematerialized_range(0, BLOCK_N, 2)
        dv_offs_d = tlx.rematerialized_range(0, D, 3)
        dv_key_ptrs = (tensor_base + dv_offs_n[:, None] * D + dv_offs_d[None, :])
        dv_key_mask = dv_offs_n[:, None] < N
    else:
        dv_key_ptrs = key_ptrs
        dv_key_mask = key_mask
    tl.store(DV + dv_key_ptrs, dv_vec, mask=dv_key_mask)


@triton.jit
def _attn_bwd_dkdv_dq_d128_combined_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXACT: tl.constexpr,
    PIPELINED: tl.constexpr,
    SCHEDULED_MFMA: tl.constexpr,
):
    """Stable one-CTA D128 combined entry configured by schedule kwargs."""
    if EXACT:
        tl.static_assert(not PIPELINED)
        _attn_bwd_dkdv_dq_d128_exact_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            DQ,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
            SCHEDULED_MFMA,
        )
    elif PIPELINED:
        _attn_bwd_dkdv_dq_d128_persistent_pipeline_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            DQ,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
        )
    else:
        _attn_bwd_dkdv_dq_d128_persistent_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            DQ,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
        )


def _select_d128_dkdv_config(shape, causal):
    """Choose the dK/dV tile independently from the dQ tile.

    Gluon's short D128 paths use BM32 for the streamed Q/dO rows: a square
    BM32/BN32 tile with two waves for causal attention and a rectangular
    BM32/BN64 tile with four waves for full attention.  Longer sequences keep
    the historical 64x64 fallback.
    """
    if len(shape) == 4 and shape[-1] == 128 and 128 <= shape[-2] < 256:
        if causal:
            return 32, 32, 2
        return 32, 64, 4
    return 64, 64, _d128_num_warps(causal)


_D128_PERSISTENT_EXPERIMENT_SHAPE = (16, 27, 200, 128)
_D128_PERSISTENT_ENABLE_ENV = "TLX_FA_BWD_ENABLE_PERSISTENT_D128"
_D128_PERSISTENT_PIPE_ENABLE_ENV = "TLX_FA_BWD_ENABLE_PERSISTENT_D128_PIPE"
_D128_EXACT_ENABLE_ENV = "TLX_FA_BWD_ENABLE_EXACT_D128"
_D128_SINK_INSTS_ENV = "TLX_FA_BWD_SINK_INSTS_TO_AVOID_SPILLS"
_D128_REGCLASS_PRIORITY_ENV = "TLX_FA_BWD_REGCLASS_PRIORITY_TRUMPS_GLOBALNESS"
_D128_REVERSE_LOCAL_ENV = "TLX_FA_BWD_REVERSE_LOCAL_ASSIGNMENT"
# TODO: Keep these experiment flags out of the production dispatch contract;
# consolidate or delete them when the generic persistent kernels are revisited.


def _d128_persistent_short_supported(shape, causal):
    del causal  # The combined kernel uses the same ownership for both masks.
    return tuple(shape) == _D128_PERSISTENT_EXPERIMENT_SHAPE


def _d128_exact_layout_supported(shape, causal):
    del causal
    return tuple(shape) == (16, 27, 200, 128)


@dataclasses.dataclass(frozen=True)
class _D128Dispatch:
    entry: object
    block_m: int
    block_n: int
    num_warps: int
    pipelined: bool = False
    rectangular: bool = False
    exact: bool = False


def _select_d128_dispatch(shape, causal):
    """Select one stable topology entry plus its constexpr schedule kwargs."""
    # The exact Gluon-derived schedule is validated only for the requested
    # square D128 target and is explicit opt-in because some gfx950 compiler
    # revisions cannot lower its SharedLinear path.  The generic persistent
    # branches below are only exact-shape experiments; they do not widen the
    # public shape contract. Check the exact opt-in first so persistent
    # experiment switches cannot suppress it. There is intentionally no
    # persistent-specific disable switch; legacy disable names are ignored.
    # With no opt-in branch selected, use the split fallback.
    exact_enabled = os.environ.get(_D128_EXACT_ENABLE_ENV, "") == "1"
    if _d128_exact_layout_supported(shape, causal) and exact_enabled:
        return _D128Dispatch(
            _attn_bwd_dkdv_dq_d128_combined_kernel,
            block_m=16,
            block_n=256,
            num_warps=4,
            exact=True,
        )
    if (os.environ.get(_D128_PERSISTENT_PIPE_ENABLE_ENV, "") == "1"
            and _d128_persistent_short_supported(shape, causal)):
        return _D128Dispatch(
            _attn_bwd_dkdv_dq_d128_combined_kernel,
            block_m=16,
            block_n=256,
            num_warps=4,
            pipelined=True,
        )
    if (os.environ.get(_D128_PERSISTENT_ENABLE_ENV, "") == "1" and _d128_persistent_short_supported(shape, causal)):
        return _D128Dispatch(
            _attn_bwd_dkdv_dq_d128_combined_kernel,
            block_m=16,
            block_n=256,
            num_warps=8,
        )
    block_m, block_n, num_warps = _select_d128_dkdv_config(shape, causal)
    return _D128Dispatch(
        _attn_bwd_dkdv_d128_split_kernel,
        block_m=block_m,
        block_n=block_n,
        num_warps=num_warps,
        pipelined=not causal,
        rectangular=block_m != block_n,
    )


def _d128_num_warps(causal=False):
    # The causal triangular loop benefits from the four-wave 16x16x32 layout;
    # the non-causal pipe remains memory-bound and is best at two waves.
    return 4 if causal else 2


def _matrix_instr_nonkdim():
    return _CDNA4_MATRIX_INSTR_NONKDIM


def _d128_regalloc_options():
    """Return cache-keyed LLVM register-allocation experiments for D128."""
    return {
        "sink_insts_to_avoid_spills": os.environ.get(_D128_SINK_INSTS_ENV, "") == "1",
        "regclass_priority_trumps_globalness": os.environ.get(_D128_REGCLASS_PRIORITY_ENV, "") == "1",
        "reverse_local_assignment": os.environ.get(_D128_REVERSE_LOCAL_ENV, "") == "1",
    }


def _run_bwd_d128(q, k, v, do, lse, delta, dq, dk, dv, sm_scale, causal):
    batch, heads, n_ctx, head_dim = q.shape
    dispatch = _select_d128_dispatch(tuple(q.shape), causal)
    if dispatch.entry is _attn_bwd_dkdv_dq_d128_combined_kernel:
        # A single KV-owner CTA covers the complete short key tile.  The
        # combined kernel computes dQ from the same dS tile and stores it
        # directly, so no second Q-parallel launch or reduction is needed.
        dispatch.entry[(1, batch * heads)](
            q,
            k,
            v,
            do,
            lse,
            delta,
            dk,
            dv,
            dq,
            SM_SCALE=sm_scale,
            IS_CAUSAL=causal,
            N=n_ctx,
            D=head_dim,
            BLOCK_M=dispatch.block_m,
            BLOCK_N=dispatch.block_n,
            EXACT=dispatch.exact,
            PIPELINED=dispatch.pipelined,
            # The exact-D128 opt-in selects its validated scheduled-MFMA
            # implementation directly; it has no second hidden opt-in.
            SCHEDULED_MFMA=dispatch.exact,
            num_warps=dispatch.num_warps,
            num_stages=1,
            matrix_instr_nonkdim=_matrix_instr_nonkdim(),
            **_d128_regalloc_options(),
        )
        return
    batch_heads = batch * heads
    assert dispatch.entry is _attn_bwd_dkdv_d128_split_kernel
    dkdv_grid = (triton.cdiv(n_ctx, dispatch.block_n), batch_heads)
    dispatch.entry[dkdv_grid](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dk,
        dv,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=dispatch.block_m,
        BLOCK_N=dispatch.block_n,
        PIPELINED=dispatch.pipelined,
        RECTANGULAR=dispatch.rectangular,
        num_warps=dispatch.num_warps,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )
    dq_block = 64
    dq_grid = (triton.cdiv(n_ctx, dq_block), batch_heads)
    _attn_bwd_dq_d128_kernel[dq_grid](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        N=n_ctx,
        D=head_dim,
        BLOCK=dq_block,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )


@dataclasses.dataclass(frozen=True)
class _D128InterleavedDispatch:
    main_entry: object
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int
    matrix_instr_nonkdim: int
    convert_entry: object
    convert_block_m: int
    convert_num_warps: int
    sink_insts_to_avoid_spills: bool = False
    regclass_priority_trumps_globalness: bool = False
    reverse_local_assignment: bool = False
    split_q: int = 1
    kv_splits: int = 1
    phase_iglp: int = -1
    peel_causal: bool = False
    bf16_kv_partials: bool = False
    disable_unclustered_high_rp_reschedule: bool = False
    # Causal MHA1K folded owners initialize dQ and fuse its conversion; automatic dispatch enables this for
    # that shape only.
    owner_dq: bool = False


def _select_original_d128_interleaved_dispatch(q_shape=None, k_shape=None, causal=False):
    # Retain the original tuning for forced comparison routes in tests.
    regalloc = _d128_regalloc_options()
    main_entry = _attn_bwd_dkdv_dq_d128_gqa_kernel
    block_m = 16
    kv_splits, phase_iglp, peel_causal = 1, -1, False
    if q_shape is not None and k_shape is not None:
        q_shape, k_shape = tuple(q_shape), tuple(k_shape)
        if len(q_shape) == 4 and len(k_shape) == 4:
            batch, hq, n_ctx, head_dim = q_shape
            if k_shape[0] == batch and k_shape[2:] == (n_ctx, head_dim):
                hk = k_shape[1]
                if batch == 16 and head_dim == 128:
                    if hq == hk == 16:
                        if causal and n_ctx in (4096, 8192, 16384):
                            phase_iglp, peel_causal = 3, True
                        elif not causal and n_ctx == 4096:
                            phase_iglp = 3
                    elif hq == 64 and hk == 8:
                        if causal and n_ctx in (2048, 4096):
                            kv_splits = 4
                        elif not causal and n_ctx == 8192 and not any(regalloc.values()):
                            main_entry = _dense_bwd_dkdv_dq_bm32_kernel
                            block_m = 32
    return _D128InterleavedDispatch(
        main_entry=main_entry,
        block_m=block_m,
        block_n=256,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
        convert_entry=_attn_bwd_dq_native_convert_kernel,
        convert_block_m=128,
        convert_num_warps=4,
        kv_splits=kv_splits,
        phase_iglp=phase_iglp,
        peel_causal=peel_causal,
        **regalloc,
    )


@triton.jit
def _attn_bwd_gqa_reduce_dkdv(
    DK_PART,
    DV_PART,
    DK,
    DV,
    ELEMENTS,
    ND: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce contiguous head-owner partials in FP32, then convert once."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    part_base = (idx // ND) * KV_SPLITS * ND + idx % ND
    dk = tl.full((BLOCK, ), 0, tl.float32)
    dv = tl.full((BLOCK, ), 0, tl.float32)
    for split in tl.static_range(KV_SPLITS):
        dk += tl.load(DK_PART + part_base + split * ND, idx < ELEMENTS, 0)
        dv += tl.load(DV_PART + part_base + split * ND, idx < ELEMENTS, 0)
    tl.store(DK + idx, dk.to(DK.dtype.element_ty), idx < ELEMENTS)
    tl.store(DV + idx, dv.to(DV.dtype.element_ty), idx < ELEMENTS)


def _run_bwd_d128_gqa_original(
    q,
    k,
    v,
    do,
    lse,
    delta,
    dq_acc,
    dq,
    dk,
    dv,
    sm_scale,
    causal,
):
    """Run the D128 bridge with raw MHA LSE or pre-scaled GQA log2 LSE."""
    batch, hq, n_ctx, head_dim = q.shape
    hk = k.shape[1]
    assert _is_supported_gqa_shape((batch, hq, hk, n_ctx, head_dim))
    dispatch = _select_original_d128_interleaved_dispatch(q.shape, k.shape, causal)
    if dispatch.main_entry is _dense_bwd_dkdv_dq_bm32_kernel:
        assert not causal
        _run_bwd_d128_gqa_bm32(q, k, v, do, lse, delta, dq_acc, dq, dk, dv, sm_scale, dispatch)
        return
    kv_splits = dispatch.kv_splits
    assert kv_splits >= 1 and (hq // hk) % kv_splits == 0
    dk_out, dv_out = dk, dv
    if kv_splits > 1:
        dk = torch.empty((batch, hk * kv_splits, n_ctx, head_dim), device=k.device, dtype=torch.float32)
        dv = torch.empty_like(dk)
    dispatch.main_entry[(hk * kv_splits, triton.cdiv(n_ctx, dispatch.block_n), batch)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq_acc,
        dk,
        dv,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        HQ=hq,
        HK=hk,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=dispatch.block_m,
        BLOCK_N=dispatch.block_n,
        KV_SPLITS=kv_splits,
        PHASE_IGLP=dispatch.phase_iglp,
        PEEL_CAUSAL=dispatch.peel_causal,
        num_warps=dispatch.num_warps,
        num_stages=dispatch.num_stages,
        matrix_instr_nonkdim=dispatch.matrix_instr_nonkdim,
        # The source bridge directly emits fragmented persistent current-dK
        # and transient delayed-dQ MFMAs. The chains read different alternating
        # dS stages, so they are independent and can be interleaved. No TTGIR
        # dot preset is needed because the bridge contains scheduled fragments
        # rather than a pair of ordinary tt.dot operations.
        # Register-allocation experiments remain independent explicit opt-ins.
        reverse_local_assignment=dispatch.reverse_local_assignment,
        sink_insts_to_avoid_spills=dispatch.sink_insts_to_avoid_spills,
        regclass_priority_trumps_globalness=dispatch.regclass_priority_trumps_globalness,
    )
    dispatch.convert_entry[(triton.cdiv(n_ctx, dispatch.convert_block_m), batch * hq)](
        dq_acc,
        dq,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=dispatch.convert_block_m,
        num_warps=dispatch.convert_num_warps,
        matrix_instr_nonkdim=dispatch.matrix_instr_nonkdim,
    )

    if kv_splits > 1:
        _attn_bwd_gqa_reduce_dkdv[(triton.cdiv(dk_out.numel(), 1024), )](
            dk,
            dv,
            dk_out,
            dv_out,
            ELEMENTS=dk_out.numel(),
            ND=n_ctx * head_dim,
            KV_SPLITS=kv_splits,
            BLOCK=1024,
            num_warps=4,
        )


@triton.jit
def _attn_bwd_dkdv_d256_staged_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DS,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    batch_head = tl.program_id(1)
    num_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    if IS_CAUSAL:
        zigzag_half = pid_n // 2
        pid_n = tl.where(pid_n % 2 == 0, zigzag_half, num_blocks - 1 - zigzag_half)

    n0 = pid_n * BLOCK
    offs_n = n0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HALF_D)
    tensor_base = batch_head * N * D
    scratch_base = batch_head * N_PAD * N_PAD
    row_mask = offs_n[:, None] < N
    lo_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    hi_ptrs = lo_ptrs + HALF_D

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK, HALF_D],
    )
    k_lo_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    k_hi_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    v_lo_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    v_hi_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    q_lo_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    q_hi_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    do_lo_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    do_hi_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)

    kv_tokens = [
        tlx.async_load(K + lo_ptrs, tlx.local_view(k_lo_buffer, 0), mask=row_mask, other=0.0),
        tlx.async_load(K + hi_ptrs, tlx.local_view(k_hi_buffer, 0), mask=row_mask, other=0.0),
        tlx.async_load(V + lo_ptrs, tlx.local_view(v_lo_buffer, 0), mask=row_mask, other=0.0),
        tlx.async_load(V + hi_ptrs, tlx.local_view(v_hi_buffer, 0), mask=row_mask, other=0.0),
    ]
    tlx.async_load_commit_group(kv_tokens)
    tlx.async_load_wait_group(0)

    dk_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dk_hi = tl.zeros((BLOCK, HALF_D), tl.float32)
    dv_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dv_hi = tl.zeros((BLOCK, HALF_D), tl.float32)
    start_m_block = pid_n if IS_CAUSAL else 0
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(start_m_block, num_blocks):
        tl.debug_barrier()
        offs_m = m_block * BLOCK + tl.arange(0, BLOCK)
        qdo_mask = offs_m[:, None] < N
        qdo_lo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
        qdo_hi_ptrs = qdo_lo_ptrs + HALF_D
        qdo_tokens = [
            tlx.async_load(Q + qdo_lo_ptrs, tlx.local_view(q_lo_buffer, 0), mask=qdo_mask, other=0.0),
            tlx.async_load(Q + qdo_hi_ptrs, tlx.local_view(q_hi_buffer, 0), mask=qdo_mask, other=0.0),
            tlx.async_load(DO + qdo_lo_ptrs, tlx.local_view(do_lo_buffer, 0), mask=qdo_mask, other=0.0),
            tlx.async_load(DO + qdo_hi_ptrs, tlx.local_view(do_hi_buffer, 0), mask=qdo_mask, other=0.0),
        ]
        tlx.async_load_commit_group(qdo_tokens)
        qdo_wait = tlx.async_load_wait_group(0)

        k_lo = tlx.local_load(tlx.local_view(k_lo_buffer, 0), token=qdo_wait)
        q_lo_t = tlx.local_load(tlx.local_trans(tlx.local_view(q_lo_buffer, 0)), token=qdo_wait)
        scores_t = tl.dot(k_lo, q_lo_t)
        k_hi = tlx.local_load(tlx.local_view(k_hi_buffer, 0), token=qdo_wait)
        q_hi_t = tlx.local_load(tlx.local_trans(tlx.local_view(q_hi_buffer, 0)), token=qdo_wait)
        scores_t = tl.dot(k_hi, q_hi_t, scores_t)

        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = (offs_n[:, None] < N) & (offs_m[None, :] < N)
        if IS_CAUSAL:
            valid = valid & (offs_n[:, None] <= offs_m[None, :])
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)

        v_lo = tlx.local_load(tlx.local_view(v_lo_buffer, 0), token=qdo_wait)
        do_lo_t = tlx.local_load(tlx.local_trans(tlx.local_view(do_lo_buffer, 0)), token=qdo_wait)
        dp_t = tl.dot(v_lo, do_lo_t)
        v_hi = tlx.local_load(tlx.local_view(v_hi_buffer, 0), token=qdo_wait)
        do_hi_t = tlx.local_load(tlx.local_trans(tlx.local_view(do_hi_buffer, 0)), token=qdo_wait)
        dp_t = tl.dot(v_hi, do_hi_t, dp_t)
        ds_t = p_t * (dp_t - delta[None, :])
        ds_bf16 = ds_t.to(tl.bfloat16)

        scratch_ptrs = scratch_base + offs_n[:, None] * N_PAD + offs_m[None, :]
        tl.store(DS + scratch_ptrs, ds_bf16)

        p_bf16 = p_t.to(tl.bfloat16)
        do_lo = tlx.local_load(tlx.local_view(do_lo_buffer, 0), token=qdo_wait)
        dv_lo = tl.dot(p_bf16, do_lo, dv_lo)
        q_lo = tlx.local_load(tlx.local_view(q_lo_buffer, 0), token=qdo_wait)
        dk_lo = tl.dot(ds_bf16, q_lo, dk_lo)
        do_hi = tlx.local_load(tlx.local_view(do_hi_buffer, 0), token=qdo_wait)
        dv_hi = tl.dot(p_bf16, do_hi, dv_hi)
        q_hi = tlx.local_load(tlx.local_view(q_hi_buffer, 0), token=qdo_wait)
        dk_hi = tl.dot(ds_bf16, q_hi, dk_hi)

    dk_lo *= SM_SCALE
    dk_hi *= SM_SCALE
    tl.store(DK + lo_ptrs, dk_lo.to(tl.bfloat16), mask=row_mask)
    tl.store(DK + hi_ptrs, dk_hi.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + lo_ptrs, dv_lo.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + hi_ptrs, dv_hi.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _attn_bwd_dkdv_d256_peel_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DS,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tl.static_assert(not IS_CAUSAL, "the peeled D256 producer is non-causal only")
    pid_n = tl.program_id(0)
    batch_head = tl.program_id(1)
    n0 = pid_n * BLOCK
    offs_n = n0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HALF_D)
    tensor_base = batch_head * N * D
    scratch_base = batch_head * N_PAD * N_PAD
    row_mask = offs_n[:, None] < N
    lo_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    hi_ptrs = lo_ptrs + HALF_D
    k_lo = tl.load(K + lo_ptrs, mask=row_mask, other=0.0)
    k_hi = tl.load(K + hi_ptrs, mask=row_mask, other=0.0)
    v_lo = tl.load(V + lo_ptrs, mask=row_mask, other=0.0)
    v_hi = tl.load(V + hi_ptrs, mask=row_mask, other=0.0)

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK, HALF_D],
    )
    q_lo_buffers = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 2, layout=shared_layout)
    q_hi_buffers = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 2, layout=shared_layout)
    do_lo_buffers = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 2, layout=shared_layout)
    do_hi_buffers = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 2, layout=shared_layout)

    first_m = tl.arange(0, BLOCK)
    first_mask = first_m[:, None] < N
    first_lo_ptrs = tensor_base + first_m[:, None] * D + offs_d[None, :]
    first_tokens = [
        tlx.async_load(Q + first_lo_ptrs, tlx.local_view(q_lo_buffers, 0), mask=first_mask, other=0.0),
        tlx.async_load(
            Q + first_lo_ptrs + HALF_D,
            tlx.local_view(q_hi_buffers, 0),
            mask=first_mask,
            other=0.0,
        ),
        tlx.async_load(DO + first_lo_ptrs, tlx.local_view(do_lo_buffers, 0), mask=first_mask, other=0.0),
        tlx.async_load(
            DO + first_lo_ptrs + HALF_D,
            tlx.local_view(do_hi_buffers, 0),
            mask=first_mask,
            other=0.0,
        ),
    ]
    tlx.async_load_commit_group(first_tokens)

    dk_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dk_hi = tl.zeros((BLOCK, HALF_D), tl.float32)
    dv_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dv_hi = tl.zeros((BLOCK, HALF_D), tl.float32)
    num_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(0, num_blocks):
        tl.debug_barrier()
        current_slot = m_block % 2
        next_slot = 1 - current_slot
        next_m = (m_block + 1) * BLOCK + tl.arange(0, BLOCK)
        next_mask = next_m[:, None] < N
        next_lo_ptrs = tensor_base + next_m[:, None] * D + offs_d[None, :]
        next_tokens = [
            tlx.async_load(
                Q + next_lo_ptrs,
                tlx.local_view(q_lo_buffers, next_slot),
                mask=next_mask,
                other=0.0,
            ),
            tlx.async_load(
                Q + next_lo_ptrs + HALF_D,
                tlx.local_view(q_hi_buffers, next_slot),
                mask=next_mask,
                other=0.0,
            ),
            tlx.async_load(
                DO + next_lo_ptrs,
                tlx.local_view(do_lo_buffers, next_slot),
                mask=next_mask,
                other=0.0,
            ),
            tlx.async_load(
                DO + next_lo_ptrs + HALF_D,
                tlx.local_view(do_hi_buffers, next_slot),
                mask=next_mask,
                other=0.0,
            ),
        ]
        tlx.async_load_commit_group(next_tokens)
        qdo_wait = tlx.async_load_wait_group(1)

        q_lo_view = tlx.local_view(q_lo_buffers, current_slot)
        q_hi_view = tlx.local_view(q_hi_buffers, current_slot)
        do_lo_view = tlx.local_view(do_lo_buffers, current_slot)
        do_hi_view = tlx.local_view(do_hi_buffers, current_slot)
        q_lo_t = tlx.local_load(tlx.local_trans(q_lo_view), token=qdo_wait)
        scores_t = tl.dot(k_lo, q_lo_t)
        q_hi_t = tlx.local_load(tlx.local_trans(q_hi_view), token=qdo_wait)
        scores_t = tl.dot(k_hi, q_hi_t, scores_t)

        offs_m = m_block * BLOCK + tl.arange(0, BLOCK)
        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = (offs_n[:, None] < N) & (offs_m[None, :] < N)
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)

        do_lo_t = tlx.local_load(tlx.local_trans(do_lo_view), token=qdo_wait)
        dp_t = tl.dot(v_lo, do_lo_t)
        do_hi_t = tlx.local_load(tlx.local_trans(do_hi_view), token=qdo_wait)
        dp_t = tl.dot(v_hi, do_hi_t, dp_t)
        ds_t = p_t * (dp_t - delta[None, :])
        ds_bf16 = ds_t.to(tl.bfloat16)
        scratch_ptrs = scratch_base + offs_n[:, None] * N_PAD + offs_m[None, :]
        tl.store(DS + scratch_ptrs, ds_bf16)

        p_bf16 = p_t.to(tl.bfloat16)
        do_lo = tlx.local_load(do_lo_view, token=qdo_wait)
        dv_lo = tl.dot(p_bf16, do_lo, dv_lo)
        q_lo = tlx.local_load(q_lo_view, token=qdo_wait)
        dk_lo = tl.dot(ds_bf16, q_lo, dk_lo)
        do_hi = tlx.local_load(do_hi_view, token=qdo_wait)
        dv_hi = tl.dot(p_bf16, do_hi, dv_hi)
        q_hi = tlx.local_load(q_hi_view, token=qdo_wait)
        dk_hi = tl.dot(ds_bf16, q_hi, dk_hi)

    tlx.async_load_wait_group(0)
    dk_lo *= SM_SCALE
    dk_hi *= SM_SCALE
    tl.store(DK + lo_ptrs, dk_lo.to(tl.bfloat16), mask=row_mask)
    tl.store(DK + hi_ptrs, dk_hi.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + lo_ptrs, dv_lo.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + hi_ptrs, dv_hi.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _attn_bwd_dkdv_d256_hoist_impl(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DS,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_D: tl.constexpr,
):
    tl.static_assert(IS_CAUSAL, "the AGPR-hoisted D256 producer is causal only")
    pid_n = tl.program_id(0)
    batch_head = tl.program_id(1)
    num_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    zigzag_half = pid_n // 2
    pid_n = tl.where(pid_n % 2 == 0, zigzag_half, num_blocks - 1 - zigzag_half)
    n0 = pid_n * BLOCK
    offs_n = n0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HALF_D)
    tensor_base = batch_head * N * D
    scratch_base = batch_head * N_PAD * N_PAD
    row_mask = offs_n[:, None] < N
    lo_ptrs = tensor_base + offs_n[:, None] * D + offs_d[None, :]
    hi_ptrs = lo_ptrs + HALF_D
    k_lo = tl.load(K + lo_ptrs, mask=row_mask, other=0.0)
    k_hi = tl.load(K + hi_ptrs, mask=row_mask, other=0.0)
    v_lo = tl.load(V + lo_ptrs, mask=row_mask, other=0.0)
    v_hi = tl.load(V + hi_ptrs, mask=row_mask, other=0.0)

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK, HALF_D],
    )
    q_lo_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    q_hi_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    do_lo_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)
    do_hi_buffer = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 1, layout=shared_layout)

    dk_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dk_hi = tl.zeros((BLOCK, HALF_D), tl.float32)
    dv_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dv_hi = tl.zeros((BLOCK, HALF_D), tl.float32)
    log2e: tl.constexpr = 1.4426950408889634

    for m_block in range(pid_n, num_blocks):
        tl.debug_barrier()
        offs_m = m_block * BLOCK + tl.arange(0, BLOCK)
        qdo_mask = offs_m[:, None] < N
        qdo_lo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
        qdo_hi_ptrs = qdo_lo_ptrs + HALF_D
        qdo_tokens = [
            tlx.async_load(Q + qdo_lo_ptrs, tlx.local_view(q_lo_buffer, 0), mask=qdo_mask, other=0.0),
            tlx.async_load(Q + qdo_hi_ptrs, tlx.local_view(q_hi_buffer, 0), mask=qdo_mask, other=0.0),
            tlx.async_load(DO + qdo_lo_ptrs, tlx.local_view(do_lo_buffer, 0), mask=qdo_mask, other=0.0),
            tlx.async_load(DO + qdo_hi_ptrs, tlx.local_view(do_hi_buffer, 0), mask=qdo_mask, other=0.0),
        ]
        tlx.async_load_commit_group(qdo_tokens)
        qdo_wait = tlx.async_load_wait_group(0)

        q_lo_view = q_lo_buffer[0]
        q_hi_view = q_hi_buffer[0]
        do_lo_view = do_lo_buffer[0]
        do_hi_view = do_hi_buffer[0]
        q_lo_t = tlx.local_load(tlx.local_trans(q_lo_view), token=qdo_wait)
        scores_t = tl.dot(k_lo, q_lo_t)
        q_hi_t = tlx.local_load(tlx.local_trans(q_hi_view), token=qdo_wait)
        scores_t = tl.dot(k_hi, q_hi_t, scores_t)

        lse = tl.load(LSE + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        delta = tl.load(Delta + batch_head * N + offs_m, mask=offs_m < N, other=0.0)
        scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
        valid = (offs_n[:, None] < N) & (offs_m[None, :] < N)
        valid = valid & (offs_n[:, None] <= offs_m[None, :])
        scores_t = tl.where(valid, scores_t, float("-inf"))
        p_t = tl.math.exp2(scores_t)

        do_lo_t = tlx.local_load(tlx.local_trans(do_lo_view), token=qdo_wait)
        dp_t = tl.dot(v_lo, do_lo_t)
        do_hi_t = tlx.local_load(tlx.local_trans(do_hi_view), token=qdo_wait)
        dp_t = tl.dot(v_hi, do_hi_t, dp_t)
        ds_t = p_t * (dp_t - delta[None, :])
        ds_bf16 = ds_t.to(tl.bfloat16)
        scratch_ptrs = scratch_base + offs_n[:, None] * N_PAD + offs_m[None, :]
        tl.store(DS + scratch_ptrs, ds_bf16)

        p_bf16 = p_t.to(tl.bfloat16)
        do_lo = tlx.local_load(do_lo_view, token=qdo_wait)
        dv_lo = tl.dot(p_bf16, do_lo, dv_lo)
        q_lo = tlx.local_load(q_lo_view, token=qdo_wait)
        dk_lo = tl.dot(ds_bf16, q_lo, dk_lo)
        do_hi = tlx.local_load(do_hi_view, token=qdo_wait)
        dv_hi = tl.dot(p_bf16, do_hi, dv_hi)
        q_hi = tlx.local_load(q_hi_view, token=qdo_wait)
        dk_hi = tl.dot(ds_bf16, q_hi, dk_hi)

    dk_lo *= SM_SCALE
    dk_hi *= SM_SCALE
    tl.store(DK + lo_ptrs, dk_lo.to(tl.bfloat16), mask=row_mask)
    tl.store(DK + hi_ptrs, dk_hi.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + lo_ptrs, dv_lo.to(tl.bfloat16), mask=row_mask)
    tl.store(DV + hi_ptrs, dv_hi.to(tl.bfloat16), mask=row_mask)


@triton.jit
def _attn_bwd_dkdv_d256_producer_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    DS,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_D: tl.constexpr,
    STAGED: tl.constexpr,
    PIPELINED: tl.constexpr,
):
    """Stable D256 dS-producing entry configured by residency/pipeline kwargs."""
    if STAGED:
        tl.static_assert(not PIPELINED)
        _attn_bwd_dkdv_d256_staged_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            DS,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            N_PAD,
            BLOCK,
            HALF_D,
        )
    elif PIPELINED:
        _attn_bwd_dkdv_d256_peel_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            DS,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            N_PAD,
            BLOCK,
            HALF_D,
        )
    else:
        _attn_bwd_dkdv_d256_hoist_impl(
            Q,
            K,
            V,
            DO,
            LSE,
            Delta,
            DK,
            DV,
            DS,
            SM_SCALE,
            IS_CAUSAL,
            N,
            D,
            N_PAD,
            BLOCK,
            HALF_D,
        )


@triton.jit
def _attn_bwd_dq_from_ds_d256_kernel(
    DS,
    K,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    HALF_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    batch_head = tl.program_id(1)
    m0 = pid_m * BLOCK
    offs_m = m0 + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, HALF_D)
    tensor_base = batch_head * N * D
    scratch_base = batch_head * N_PAD * N_PAD
    num_blocks: tl.constexpr = tl.cdiv(N, BLOCK)
    end_n_block = pid_m + 1 if IS_CAUSAL else num_blocks

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK, HALF_D],
    )
    k_lo_buffers = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 2, layout=shared_layout)
    k_hi_buffers = tlx.local_alloc((BLOCK, HALF_D), tl.bfloat16, 2, layout=shared_layout)

    first_n = tl.arange(0, BLOCK)
    first_mask = first_n[:, None] < N
    first_lo_ptrs = tensor_base + first_n[:, None] * D + offs_d[None, :]
    first_tokens = [
        tlx.async_load(K + first_lo_ptrs, tlx.local_view(k_lo_buffers, 0), mask=first_mask, other=0.0),
        tlx.async_load(
            K + first_lo_ptrs + HALF_D,
            tlx.local_view(k_hi_buffers, 0),
            mask=first_mask,
            other=0.0,
        ),
    ]
    tlx.async_load_commit_group(first_tokens)

    dq_lo = tl.zeros((BLOCK, HALF_D), tl.float32)
    dq_hi = tl.zeros((BLOCK, HALF_D), tl.float32)

    for n_block in range(0, end_n_block):
        tl.debug_barrier()
        current_slot = n_block % 2
        next_slot = 1 - current_slot
        next_n = (n_block + 1) * BLOCK + tl.arange(0, BLOCK)
        next_mask = next_n[:, None] < N
        next_lo_ptrs = tensor_base + next_n[:, None] * D + offs_d[None, :]
        next_tokens = [
            tlx.async_load(
                K + next_lo_ptrs,
                tlx.local_view(k_lo_buffers, next_slot),
                mask=next_mask,
                other=0.0,
            ),
            tlx.async_load(
                K + next_lo_ptrs + HALF_D,
                tlx.local_view(k_hi_buffers, next_slot),
                mask=next_mask,
                other=0.0,
            ),
        ]
        tlx.async_load_commit_group(next_tokens)
        k_wait = tlx.async_load_wait_group(1)

        offs_n = n_block * BLOCK + tl.arange(0, BLOCK)
        ds_ptrs = scratch_base + offs_n[None, :] * N_PAD + offs_m[:, None]
        ds_mask = (offs_m[:, None] < N) & (offs_n[None, :] < N)
        ds = tl.load(DS + ds_ptrs, mask=ds_mask, other=0.0)
        k_lo = tlx.local_load(tlx.local_view(k_lo_buffers, current_slot), token=k_wait)
        k_hi = tlx.local_load(tlx.local_view(k_hi_buffers, current_slot), token=k_wait)
        dq_lo = tl.dot(ds, k_lo, dq_lo)
        dq_hi = tl.dot(ds, k_hi, dq_hi)

    tlx.async_load_wait_group(0)
    dq_lo *= SM_SCALE
    dq_hi *= SM_SCALE
    out_mask = offs_m[:, None] < N
    out_lo_ptrs = tensor_base + offs_m[:, None] * D + offs_d[None, :]
    tl.store(DQ + out_lo_ptrs, dq_lo.to(tl.bfloat16), mask=out_mask)
    tl.store(DQ + out_lo_ptrs + HALF_D, dq_hi.to(tl.bfloat16), mask=out_mask)


@dataclasses.dataclass(frozen=True)
class _D256Dispatch:
    entry: object
    num_warps: int
    staged: bool = False
    pipelined: bool = False


def _select_d256_dispatch(causal):
    """Select the stable dS producer entry plus constexpr schedule kwargs."""
    if not causal:
        return _D256Dispatch(_attn_bwd_dkdv_d256_producer_kernel, num_warps=4, pipelined=True)
    # With the CDNA4 16x16x32 selection below, MFMA accumulators are assigned to
    # AGPRs on gfx950 and the Gluon-matching hoisted K/V schedule wins.  Keep a
    # staged escape hatch for compiler/resource experiments; production dispatch
    # uses the hoisted path for this gfx950-only tutorial.
    if os.environ.get("TLX_FA_BWD_FORCE_STAGED", "") == "1":
        return _D256Dispatch(_attn_bwd_dkdv_d256_producer_kernel, num_warps=2, staged=True)
    return _D256Dispatch(_attn_bwd_dkdv_d256_producer_kernel, num_warps=4)


def _run_bwd_d256(q, k, v, do, lse, delta, dq, dk, dv, sm_scale, causal, poison_scratch=False):
    batch, heads, n_ctx, head_dim = q.shape
    block = 64
    half_d = 128
    n_pad = triton.cdiv(n_ctx, block) * block
    ds = torch.empty((batch, heads, n_pad, n_pad), device=q.device, dtype=q.dtype)
    if poison_scratch:
        ds.fill_(float("nan"))
    grid = (triton.cdiv(n_ctx, block), batch * heads)
    dispatch = _select_d256_dispatch(causal)
    dispatch.entry[grid](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dk,
        dv,
        ds,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        N=n_ctx,
        D=head_dim,
        N_PAD=n_pad,
        BLOCK=block,
        HALF_D=half_d,
        STAGED=dispatch.staged,
        PIPELINED=dispatch.pipelined,
        num_warps=dispatch.num_warps,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )
    _attn_bwd_dq_from_ds_d256_kernel[grid](
        ds,
        k,
        dq,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        N=n_ctx,
        D=head_dim,
        N_PAD=n_pad,
        BLOCK=block,
        HALF_D=half_d,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )


def _fa_backward_support_error(q, k, v, o, do, lse, sm_scale, causal):
    if q.ndim != 4 or k.ndim != 4:
        return "q and k must be rank-4 B,H,N,D tensors"
    if q.device.type != "cuda":
        return "q must be a CUDA tensor"
    batch, hq, n_ctx, head_dim = q.shape
    k_batch, hk, k_ctx, k_dim = k.shape
    mha_shape = (tuple(q.shape) in SUPPORTED_SHAPES and tuple(k.shape) == tuple(q.shape))
    gqa_signature = (batch, hq, hk, n_ctx, head_dim)
    gqa_shape = (_is_supported_gqa_shape(gqa_signature) and (k_batch, k_ctx, k_dim) == (
        batch,
        n_ctx,
        head_dim,
    ))
    d64_shape = _is_supported_d64_shape(tuple(q.shape), tuple(k.shape))
    if not (mha_shape or gqa_shape or d64_shape):
        supported = sorted(SUPPORTED_SHAPES)
        return (f"supported MHA shapes are {supported}; supported GQA shapes "
                f"satisfy {_GQA_SHAPE_CONSTRAINT}; {_D64_SHAPE_CONSTRAINT}; "
                f"got q={tuple(q.shape)}, k={tuple(k.shape)}")
    q_tensors = {"q": q}
    if o is not None:
        q_tensors["o"] = o
    if do is not None:
        q_tensors["do"] = do
    for name, tensor in q_tensors.items():
        if tensor.device != q.device or tensor.shape != q.shape:
            return f"{name} must match q shape and device"
        if tensor.dtype is not torch.bfloat16:
            return f"{name} must be bfloat16"
        if not tensor.is_contiguous():
            return f"{name} must be contiguous B,H,N,D"
    kv_tensors = {"k": k, "v": v}
    for name, tensor in kv_tensors.items():
        if tensor.device != q.device or tensor.shape != k.shape:
            return f"{name} must match k shape and q device"
        if tensor.dtype is not torch.bfloat16:
            return f"{name} must be bfloat16"
        if not tensor.is_contiguous():
            return f"{name} must be contiguous B,H,N,D"
    if lse is not None:
        if lse.device != q.device or lse.shape != q.shape[:-1] or lse.dtype is not torch.float32:
            return "lse must be FP32 B,H,N on the same device"
        if not lse.is_contiguous():
            return "lse must be contiguous B,H,N"
    try:
        arch = torch.cuda.get_device_properties(q.device).gcnArchName
    except (AssertionError, AttributeError, RuntimeError) as error:
        return f"unable to query AMD GPU architecture: {error}"
    if not arch.startswith("gfx950"):
        return f"gfx950 is required, got {arch}"
    try:
        scale = float(sm_scale)
    except (TypeError, ValueError, OverflowError):
        return "sm_scale must be a finite number"
    if not math.isfinite(scale):
        return "sm_scale must be a finite number"
    if d64_shape:
        if scale == 0.0:
            return "D64 sm_scale must be finite and nonzero"
        if causal and q.shape[2] > k.shape[2]:
            return "D64 bottom-right causal attention requires SQ <= SKV"
    return None


def fa_backward_input_support_error(q, k, v, sm_scale, causal):
    """Return why Q/K/V cannot use ``fa_backward``, without allocating state."""
    return _fa_backward_support_error(q, k, v, None, None, None, sm_scale, causal)


def fa_backward_support_error(q, k, v, o, do, lse, sm_scale, causal):
    """Return why ``fa_backward`` cannot run, or ``None`` when supported."""
    if o is None:
        return "o must match q shape and device"
    if do is None:
        return "do must match q shape and device"
    if lse is None:
        return "lse must be FP32 B,H,N on the same device"
    return _fa_backward_support_error(q, k, v, o, do, lse, sm_scale, causal)


def _validate_inputs(q, k, v, o, do, lse, sm_scale, causal):
    error = fa_backward_support_error(q, k, v, o, do, lse, sm_scale, causal)
    if error is not None:
        raise ValueError(error)


def fa_backward_is_deterministic(q, k, v, o, do, lse, sm_scale, causal):
    """Return whether the selected backward route avoids cross-CTA atomics."""
    _validate_inputs(q, k, v, o, do, lse, sm_scale, causal)
    if _is_supported_d64_shape(tuple(q.shape), tuple(k.shape)):
        sm_scale = _validate_d64_sm_scale(sm_scale)
        dispatch = _select_d64_dispatch_for_device(q, k, v, o, do, lse, sm_scale, causal)
        return dispatch.family not in ("noncausal_fused_n256", "causal_fused_n256")
    gqa_signature = (
        q.shape[0],
        q.shape[1],
        k.shape[1],
        q.shape[2],
        q.shape[3],
    )
    return not _is_supported_gqa_shape(gqa_signature)


def _uses_fused_dq_preprocess(shape, causal):
    return causal and shape in ((16, 64, 8, 1024, 128), (16, 16, 16, 4096, 128), (16, 16, 16, 16384, 128))


def _disables_mfma_anti_hints(shape, causal):
    # WORKAROUND: LLVM's MFMA anti-hints (llvm/llvm-project#218075) and compacted slot indexes
    # (llvm/llvm-project#235806) make every causal MHA main kernel spill VGPRs on the AMD codegen LLVM.
    return causal and shape in _MHA_SCORE_CACHE_SHAPES


def _is_causal_mha1k_folded_dispatch(shape, causal, dispatch):
    """The folded MHA1K kernel stores each row's first dQ tile, so its accumulator needs no zeroing."""
    return (causal and shape == (16, 16, 16, 1024, 128) and dispatch.split_q == 1
            and dispatch.main_entry is _attn_bwd_dkdv_dq_d128_gqa_folded_kernel)


def _is_causal_mha1k_owner_dispatch(shape, causal, dispatch):
    return dispatch.owner_dq and _is_causal_mha1k_folded_dispatch(shape, causal, dispatch)


def fa_backward(q, k, v, o, do, lse, sm_scale, causal, *, split_q=None):
    """Run backward with automatic scheduling or a manual noncausal query split.

    split_q=None selects an automatic schedule.
    Automatic causal partitions contain complete query heads.
    split_q=1 forces the unsplit path.
    Larger positive integers divide noncausal query/head traversal and reduce FP32 dK/dV partials.
    """
    if split_q is not None:
        _validate_split_q(split_q)
    _validate_inputs(q, k, v, o, do, lse, sm_scale, causal)
    split_supported = not causal and _is_supported_gqa_shape(
        (q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.shape[3]))
    if split_q is not None and split_q > 1 and not split_supported:
        raise ValueError("split_q > 1 requires the non-causal D128 GQA specialization")
    if split_supported and split_q is not None:
        _validate_split_q(split_q, (q.shape[1] // k.shape[1]) * (q.shape[2] // 64))
    if _is_supported_d64_shape(tuple(q.shape), tuple(k.shape)):
        sm_scale = _validate_d64_sm_scale(sm_scale)
        dispatch = _select_d64_dispatch_for_device(q, k, v, o, do, lse, sm_scale, causal)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        delta = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        _run_bwd_d64(
            q,
            k,
            v,
            o,
            do,
            lse,
            delta,
            dq,
            dk,
            dv,
            sm_scale,
            causal,
            dispatch,
        )
        return dq, dk, dv
    gqa_signature = (
        q.shape[0],
        q.shape[1],
        k.shape[1],
        q.shape[2],
        q.shape[3],
    )
    if _is_supported_gqa_shape(gqa_signature):
        dispatch = _select_d128_interleaved_dispatch(q.shape, k.shape, causal, split_q=split_q)
        owner_dq = _is_causal_mha1k_owner_dispatch(gqa_signature, causal, dispatch)
        dq_acc = _allocate_dq_accumulator(q, k, causal=causal, split_q=split_q)
        inplace_dq = causal and dispatch.convert_entry is _attn_bwd_dq_native_tail_quarter_inplace_convert_kernel
        dq = dq_acc if inplace_dq or owner_dq else torch.empty_like(q)
        dq_tail_acc = _allocate_dq_tail_accumulator(q, dispatch)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        delta = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        optimized = dispatch.main_entry in (
            _attn_bwd_dkdv_dq_d128_gqa_optimized_kernel,
            _attn_bwd_dkdv_dq_d128_gqa_folded_kernel,
            _attn_bwd_dkdv_dq_d128_gqa_bm32_kernel,
        )
        # Optimized kernels scale raw LSE in the main kernel, except for the
        # score-cache shapes. Original GQA kernels require pre-scaled log2 LSE.
        short_mha = _is_short_causal_mha(gqa_signature, causal, dispatch.split_q)
        preprocess_kwargs = {"dq_acc": dq_acc, "block_m": 32} if short_mha else {}
        if _uses_fused_dq_preprocess(gqa_signature, causal):
            preprocess_kwargs = {"dq_acc": dq_acc, "block_m": 128}
        if _is_causal_mha1k_folded_dispatch(gqa_signature, causal, dispatch):
            preprocess_kwargs = {"block_m": 32}
        if inplace_dq:
            preprocess_kwargs["dq_tail_acc"] = dq_tail_acc
        lse_for_main = lse
        if (q.shape[1] == k.shape[1]
                or optimized) and not _optimized_gqa_uses_log2_lse(dispatch, gqa_signature, causal):
            _run_bwd_preprocess(o, do, delta, **preprocess_kwargs)
        else:
            lse_for_main = torch.empty_like(lse)
            _run_bwd_preprocess(o, do, delta, lse=lse, lse_log2=lse_for_main, **preprocess_kwargs)
        _run_bwd_d128_gqa(
            q,
            k,
            v,
            do,
            lse_for_main,
            delta,
            dq_acc,
            dq,
            dk,
            dv,
            sm_scale,
            causal,
            split_q=split_q,
            dq_tail_acc=dq_tail_acc,
        )
        return dq, dk, dv
    if q.shape[-1] == 128:
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        delta = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        _run_bwd_preprocess(o, do, delta)
        _run_bwd_d128(q, k, v, do, lse, delta, dq, dk, dv, sm_scale, causal)
        return dq, dk, dv
    if q.shape[-1] == 256:
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        delta = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        _run_bwd_preprocess(o, do, delta)
        _run_bwd_d256(q, k, v, do, lse, delta, dq, dk, dv, sm_scale, causal)
        return dq, dk, dv
    raise NotImplementedError("TLX Flash-Attention backward kernels are not implemented yet")


_D64_VALIDATION_SHAPES = {
    "mha_square_16k_noncausal": (2, 16384, 16384, 32, 32, 64, False),
    "mha_square_16k_causal": (2, 16384, 16384, 32, 32, 64, True),
    "gqa8_square_16k_noncausal": (2, 16384, 16384, 32, 4, 64, False),
    "gqa8_square_16k_causal": (2, 16384, 16384, 32, 4, 64, True),
    "gqa8_square_4k_causal": (4, 4096, 4096, 48, 6, 64, True),
    "gqa8_rect_4k_16k_causal": (4, 4096, 16384, 48, 6, 64, True),
    "gqa8_rect_4k_8k_causal": (4, 4096, 8192, 48, 6, 64, True),
    "gqa8_rect_4k_12k_causal": (4, 4096, 12288, 48, 6, 64, True),
}
_D64_CAUSAL_GQA8_VALIDATION_CASES = (
    "gqa8_square_16k_causal",
    "gqa8_square_4k_causal",
    "gqa8_rect_4k_16k_causal",
    "gqa8_rect_4k_8k_causal",
    "gqa8_rect_4k_12k_causal",
)

# Explicit AMD buffer operations encode their per-resource byte offset as a
# nonnegative signed i32. Keep every D64 per-head resource within the same
# limit enforced by ConvertToBufferOps. The FP32 dQ accumulator is the widest
# Q-side resource; K/V and their outputs are BF16.
_AMD_BUFFER_MAX_ADDRESSABLE_BYTES = (1 << 31) - 1
_D64_HEAD_DIM = 64
_D64_SEQUENCE_ALIGNMENT = 64


def _max_aligned_d64_sequence(element_size_bytes):
    rows = _AMD_BUFFER_MAX_ADDRESSABLE_BYTES // (_D64_HEAD_DIM * element_size_bytes)
    return rows - rows % _D64_SEQUENCE_ALIGNMENT


_D64_MAX_QUERY_SEQUENCE = _max_aligned_d64_sequence(torch.float32.itemsize)
_D64_MAX_KV_SEQUENCE = _max_aligned_d64_sequence(torch.bfloat16.itemsize)
_D64_SHAPE_CONSTRAINT = ("D64 shapes require matching positive batches, positive Hq/Hkv, "
                         "Hq % Hkv == 0, SQ/SKV >= 256, SQ/SKV multiples of 64, "
                         f"SQ <= {_D64_MAX_QUERY_SEQUENCE}, SKV <= {_D64_MAX_KV_SEQUENCE}, and D == 64")


def _is_supported_d64_shape(q_shape, k_shape):
    """Return whether dense BF16 D64 tensors match the gfx950 contract."""
    if len(q_shape) != 4 or len(k_shape) != 4:
        return False
    batch, hq, sq, d = q_shape
    k_batch, hkv, skv, k_d = k_shape
    return (batch >= 1 and batch == k_batch and hq >= 1 and hkv >= 1 and hq % hkv == 0 and sq >= 256 and skv >= 256
            and sq % 64 == 0 and skv % 64 == 0 and sq <= _D64_MAX_QUERY_SEQUENCE and skv <= _D64_MAX_KV_SEQUENCE
            and d == k_d == 64)


def _is_d64_fused_n256_eligible(q_shape, k_shape, causal, *, arch, cu_count):
    if not _is_supported_d64_shape(q_shape, k_shape):
        return False
    if causal or arch is None or not arch.startswith("gfx950"):
        return False
    if cu_count is None or cu_count < 1:
        return False
    batch, hq, sq, _d = q_shape
    _k_batch, hkv, skv, _k_d = k_shape
    group_size = hq // hkv
    owner_ctas = batch * hq * triton.cdiv(skv, 256)
    return (group_size in (1, 8) and sq >= 4096 and skv >= 4096 and sq % 64 == 0 and skv % 256 == 0
            and owner_ctas >= cu_count)


def _is_d64_fused_causal_eligible(q_shape, k_shape, causal, *, arch, cu_count, sm_scale):
    """Causal MHA owners pair key slab i with NT - 1 - i, so every program does equal work.

    Equal programs make the grid's last wave the only imbalance (3x3x16K: 288 programs on 256 CUs runs 0.78x of
    the scheduled route).
    """
    if not causal or not _is_supported_d64_shape(q_shape, k_shape):
        return False
    if arch is None or not arch.startswith("gfx950") or cu_count is None or cu_count < 2:
        return False
    # Like the scheduled route, leave invalid scales to the retained route's validation.
    try:
        scale = float(sm_scale)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(scale) or scale <= 0.0:
        return False
    batch, hq, sq, _d = q_shape
    _k_batch, hkv, skv, _k_d = k_shape
    if hq != hkv or sq != skv or sq % 256 != 0 or sq < 2048:
        return False
    return _d64_fills_device_waves(batch * hq * triton.cdiv(sq // 256, 2), cu_count)


def _d64_fills_device_waves(programs, cu_count):
    """Whether equal-work programs avoid a nearly empty trailing wave.

    A second or later wave that is at most half full leaves most CUs idle for a whole program.
    """
    tail = programs % cu_count
    return programs <= cu_count or tail == 0 or tail > cu_count // 2


_D64_MHA_POSITIVE = 0
_D64_GQA_SIGNED = 1
_D64_LSE_NATURAL_LOG = 0
_D64_LSE_NEG_LOG2E = 1
_D64_DELTA_POSITIVE = 0
_D64_DELTA_NEGATED = 1
_D64_CAUSAL_GQA8_KV_SPLITS = 4

# With zero QK scores, selected dQ internally represents LSE as
# -log(valid_keys) / scale. Keep that unavoidable entropy term within half
# the FP32 range so the input-dependent score contribution retains headroom.
_D64_RECIP_LSE_ENTROPY_LIMIT = torch.finfo(torch.float32).max / 2.0

_D64_GQA_SPLIT_FAST = "split_fast"
_D64_GQA_XCD = "xcd"
_D64_GQA_XCD_N_FAST = "xcd_n_fast"

_D64_GQA_INTERLEAVED_D32 = "interleaved_d32"
_D64_GQA_DIRECT_D64 = "direct_d64"


@dataclasses.dataclass(frozen=True)
class _D64DQLaunch:
    launch_tiles: int
    skip_owner_tail: bool
    owner_pid_base: int
    launch_q_tiles: int
    owner_fragments: int
    grid_owner_m: int


@dataclasses.dataclass(frozen=True)
class _D64Dispatch:
    family: str
    owner_rows: int
    key_rows: int
    kv_splits: int
    selected_causal: bool = False
    stat_mode: int = _D64_MHA_POSITIVE
    dq_logical_n: int = 64
    dq_use_xcd: bool = False
    dq_launches: tuple[_D64DQLaunch, ...] = ()
    gqa_grid_mode: str | None = None
    cyclic_query_split: bool = False
    dkdv_lifetime: str | None = None


def _d64_q3_register_class(dispatch):
    if dispatch.family == "causal_scheduled_gqa8":
        return "agpr"
    return None


_D64_NONCAUSAL_FAMILIES = frozenset({"noncausal_direct_n256", "noncausal_fused_n256"})
_D64_FUSED_CAUSAL_FAMILIES = frozenset({"causal_fused_n256"})
_D64_RETAINED_CAUSAL_FAMILIES = frozenset({"causal_m192", "causal_m256"})
_D64_SELECTED_CAUSAL_FAMILIES = frozenset({"causal_scheduled_mha", "causal_scheduled_gqa8"})
_D64_DISPATCH_FAMILIES = (_D64_NONCAUSAL_FAMILIES | _D64_FUSED_CAUSAL_FAMILIES | _D64_RETAINED_CAUSAL_FAMILIES
                          | _D64_SELECTED_CAUSAL_FAMILIES)

_D64_DQ_KV_STAGES = 2


def _d64_selected_causal_owner_rows(sq, skv, group_size):
    deep_square = (sq == skv and sq % 256 == 0 and (sq >= 16384 or (group_size == 8 and sq >= 4096)))
    deep_gqa8_rectangle = (group_size == 8 and sq >= 4096 and skv >= 2 * sq and sq % 256 == 0)
    return 256 if deep_square or deep_gqa8_rectangle else 192


def _d64_selected_causal_logical_n(sq, skv, group_size):
    # Deep GQA8 rectangles use two N32 slices to keep the live score/dP
    # footprint of four-fragment M256 owners scratch-free while publishing K/V
    # once per owner; N64 remains better for shallower rectangular recurrences.
    return 32 if sq == skv or (group_size == 8 and skv >= 2 * sq) else 64


def _d64_causal_gqa8_batch_stats4(sq, skv, dispatch):
    """Stage four adjacent statistics tiles for long direct-D64 walks."""
    return (dispatch.dkdv_lifetime == _D64_GQA_DIRECT_D64 and not dispatch.cyclic_query_split and sq % 256 == 0
            and skv >= sq)


def _invalid_d64_dispatch(dispatch, reason):
    raise ValueError(f"invalid D64 dispatch {dispatch.family!r}: {reason}")


def _require_d64_dispatch_variant(dispatch, family, *, stat_mode=None, kv_splits=None):
    if dispatch.family != family:
        _invalid_d64_dispatch(dispatch, f"family must be {family!r} for this route")
    if stat_mode is not None and dispatch.stat_mode != stat_mode:
        _invalid_d64_dispatch(
            dispatch,
            f"stat_mode must be {stat_mode}, got {dispatch.stat_mode}",
        )
    if kv_splits is not None and dispatch.kv_splits != kv_splits:
        _invalid_d64_dispatch(
            dispatch,
            f"kv_splits must be {kv_splits}, got {dispatch.kv_splits}",
        )


def _validate_d64_dispatch(q_shape, k_shape, causal, dispatch):
    """Reject dispatch records that would violate a D64 kernel ABI."""
    if not isinstance(dispatch, _D64Dispatch):
        raise ValueError("D64 dispatch must be a _D64Dispatch record")
    if not _is_supported_d64_shape(q_shape, k_shape):
        raise ValueError(f"unsupported D64 dispatch shapes q={q_shape}, k={k_shape}")

    family = dispatch.family
    if family not in _D64_DISPATCH_FAMILIES:
        raise ValueError(f"unknown D64 dispatch family {family!r}")
    family_is_causal = family not in _D64_NONCAUSAL_FAMILIES
    if causal != family_is_causal:
        requirement = "causal" if family_is_causal else "noncausal"
        _invalid_d64_dispatch(dispatch, f"family requires {requirement} attention")

    _batch, hq, sq, _d = q_shape
    _k_batch, hkv, skv, _k_d = k_shape
    group_size = hq // hkv

    def require_field(name, expected):
        actual = getattr(dispatch, name)
        if actual != expected:
            _invalid_d64_dispatch(dispatch, f"{name} must be {expected!r}, got {actual!r}")

    def require_unselected_defaults():
        require_field("selected_causal", False)
        require_field("stat_mode", _D64_MHA_POSITIVE)
        require_field("dq_logical_n", 64)
        require_field("dq_use_xcd", False)
        require_field("dq_launches", ())
        require_field("gqa_grid_mode", None)
        require_field("cyclic_query_split", False)
        require_field("dkdv_lifetime", None)

    if family in _D64_NONCAUSAL_FAMILIES:
        require_field("owner_rows", 32)
        require_field("key_rows", 256)
        if family == "noncausal_fused_n256" and group_size == 8:
            if dispatch.kv_splits not in (1, 8):
                _invalid_d64_dispatch(dispatch, f"kv_splits must be 1 or 8, got {dispatch.kv_splits!r}")
        else:
            require_field("kv_splits", 8 if group_size == 8 else 1)
        require_unselected_defaults()
        return

    if family in _D64_FUSED_CAUSAL_FAMILIES:
        if not (group_size == 1 and sq == skv and sq % 256 == 0):
            _invalid_d64_dispatch(dispatch, "fused causal requires square MHA with S % 256 == 0")
        require_field("owner_rows", 32)
        require_field("key_rows", 256)
        require_field("kv_splits", 1)
        require_unselected_defaults()
        return

    retained_owner_rows = (256 if sq == skv and sq >= 16384 and sq % 256 == 0 else 192)
    if family in _D64_RETAINED_CAUSAL_FAMILIES:
        expected_family = "causal_m256" if retained_owner_rows == 256 else "causal_m192"
        require_field("family", expected_family)
        require_field("owner_rows", retained_owner_rows)
        require_field("key_rows", 32 if sq == skv else 64)
        require_field("kv_splits", 4 if group_size == 8 else 1)
        require_unselected_defaults()
        return

    expected_family = ("causal_scheduled_gqa8" if group_size == 8 else "causal_scheduled_mha")
    if group_size not in (1, 8):
        _invalid_d64_dispatch(dispatch, "selected causal family requires MHA or GQA8")
    owner_rows = _d64_selected_causal_owner_rows(sq, skv, group_size)
    require_field("family", expected_family)
    require_field("owner_rows", owner_rows)
    require_field("selected_causal", True)
    require_field("dq_logical_n", _d64_selected_causal_logical_n(sq, skv, group_size))
    require_field("dq_use_xcd", _d64_use_dq_xcd(_batch, hkv, sq, skv, owner_rows))

    def require_valid_dq_launches():
        owners = triton.cdiv(sq, owner_rows)
        fragments = owner_rows // 64
        valid_dq_launches = {
            (_D64DQLaunch(owners, True, 0, 0, fragments, 0), ),
        }
        if (owner_rows == 192 and sq >= 8192 and dispatch.dq_use_xcd and sq % 192 == 128 and owners > 1):
            valid_dq_launches.add((
                _D64DQLaunch(owners - 1, False, 0, owners - 1, 3, 0),
                _D64DQLaunch(1, False, owners - 1, 1, 2, 192),
            ))
        if dispatch.dq_launches not in valid_dq_launches:
            _invalid_d64_dispatch(dispatch, "dq_launches must match a full or peeled owner plan")

    if family == "causal_scheduled_mha":
        require_field("key_rows", 64)
        require_field("kv_splits", 1)
        require_field("stat_mode", _D64_MHA_POSITIVE)
        require_field("gqa_grid_mode", None)
        require_field("cyclic_query_split", False)
        require_field("dkdv_lifetime", None)
        require_valid_dq_launches()
        return

    require_field("key_rows", 128)
    require_field("kv_splits", 4)
    require_field("stat_mode", _D64_GQA_SIGNED)
    if dispatch.gqa_grid_mode not in {
            _D64_GQA_SPLIT_FAST,
            _D64_GQA_XCD,
            _D64_GQA_XCD_N_FAST,
    }:
        _invalid_d64_dispatch(dispatch, "unknown GQA grid mode")
    if (dispatch.gqa_grid_mode != _D64_GQA_SPLIT_FAST and (_batch * hkv) % 8 != 0):
        _invalid_d64_dispatch(dispatch, "GQA XCD grid requires B * Hkv divisible by 8")
    require_field("dkdv_lifetime", _d64_gqa_lifetime(sq, skv))
    if dispatch.cyclic_query_split and not (dispatch.gqa_grid_mode == _D64_GQA_XCD_N_FAST and sq == skv and skv >= 16384
                                            and (_batch * hkv) % 8 == 0):
        _invalid_d64_dispatch(dispatch, "cyclic_query_split requires a deep square XCD N-fast grid")
    require_valid_dq_launches()


@triton.jit
def _attn_bwd_gqa_issue_qdo_slice_async(q_dst, do_dst, lse_dst, delta_dst, Q, DO, LSE, Delta, off_h_kv, outer_step,
                                        phase, HQ: tl.constexpr, HK: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
                                        Q_BATCH_FITS_BUFFER: tl.constexpr, pid_n, BLOCK_N: tl.constexpr,
                                        IS_CAUSAL: tl.constexpr):
    tl.static_assert(D == 128 and N % 64 == 0 and HQ % HK == 0)
    tl.static_assert(q_dst.shape == (16, 128) and do_dst.shape == (16, 128))
    tl.static_assert(lse_dst.shape == (64, ) and delta_dst.shape == (64, ))
    # The caller completed all reads of this slice at the existing phase-end
    # CTA barrier. Other phases occupy disjoint physical shared slices.
    q_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2)),
        stride=((8, 16, 32, 128, 64, 512, 256, 1024), (1, 2, 4)),
    )
    stats_layout: tl.constexpr = tlx.layout(shape=((64, 4), ()), stride=((1, 0), ()))
    n_outer: tl.constexpr = N // 64
    first_outer = pid_n * (BLOCK_N // 64) if IS_CAUSAL else 0
    active_outer = n_outer - first_outer
    total = (HQ // HK) * active_outer
    if IS_CAUSAL and HQ != HK and N >= 2048:
        future = tl.where(outer_step >= total, outer_step - total, outer_step).to(tl.uint32)
        active_unsigned = active_outer.to(tl.uint32)
        off_h_q = off_h_kv * (HQ // HK) + (future // active_unsigned).to(tl.int32)
        row = (first_outer + (future % active_unsigned).to(tl.int32)) * 64 + phase * 16
    else:
        future = outer_step % total
        off_h_q = off_h_kv if IS_CAUSAL and HQ == HK else off_h_kv * (HQ // HK) + future // active_outer
        row = (first_outer + future % active_outer) * 64 + phase * 16
    rr = tl.arange(0, 16)
    dd = tl.arange(0, D)
    if Q_BATCH_FITS_BUFFER:
        q_offsets = ((off_h_q * N + row + rr[:, None]) * D + dd[None, :]).to(tl.int32)
    else:
        tile_base = (off_h_q.to(tl.int64) * N + row) * D
        stats_base = off_h_q.to(tl.int64) * N + row - phase * 16
        Q = tl.multiple_of(Q + tile_base, 16)
        DO = tl.multiple_of(DO + tile_base, 16)
        LSE = tl.multiple_of(LSE + stats_base, 16)
        Delta = tl.multiple_of(Delta + stats_base, 16)
        q_offsets = (rr[:, None] * D + dd[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_layout, pin=False)
    tq = tlx.buffer_load_to_local(q_dst, Q, q_offsets)
    tdo = tlx.buffer_load_to_local(do_dst, DO, q_offsets)
    if phase == 3:
        if Q_BATCH_FITS_BUFFER:
            stats_offsets = (off_h_q * N + row - phase * 16 + tl.arange(0, 64)).to(tl.int32)
        else:
            stats_offsets = tl.arange(0, 64).to(tl.int32)
        stats_offsets = tlx.require_layout(stats_offsets, stats_layout, pin=False)
        tlse = tlx.buffer_load_to_local(lse_dst, LSE, stats_offsets)
        td = tlx.buffer_load_to_local(delta_dst, Delta, stats_offsets)
        tlx.async_load_commit_group([tq, tdo, tlse, td])
    else:
        tlx.async_load_commit_group([tq, tdo])


@triton.jit
def _attn_bwd_opt_gqa_dv_fragmented_half(
    dv_lhs,
    dv_rhs,
    dv,
    MMA_ND: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    FIRST_HALF: tl.constexpr,
):
    """Update four dV fragments while preserving the native VGPR bank."""
    query_rows: tl.constexpr = dv_lhs.shape[1]
    tl.static_assert(query_rows == 16 or query_rows == 32)
    tl.static_assert(dv_lhs.shape == (256, query_rows))
    tl.static_assert(dv_rhs.shape == (query_rows, 128))
    dv_lhs = tlx.require_layout(dv_lhs, P_ND_LAYOUT, pin=False)
    dv_rhs = tlx.require_layout(dv_rhs, Q_OUT_LAYOUT, pin=False)
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    lhs0 = tlx.extract_slice(dv_lhs, [128, query_rows], [0, 0])
    lhs1 = tlx.extract_slice(dv_lhs, [128, query_rows], [128, 0])
    rhs0 = tlx.extract_slice(dv_rhs, [query_rows, 32], [0, 0])
    rhs1 = tlx.extract_slice(dv_rhs, [query_rows, 32], [0, 32])
    rhs2 = tlx.extract_slice(dv_rhs, [query_rows, 32], [0, 64])
    rhs3 = tlx.extract_slice(dv_rhs, [query_rows, 32], [0, 96])

    c00 = tlx.extract_slice(dv, [128, 32], [0, 0])
    c10 = tlx.extract_slice(dv, [128, 32], [128, 0])
    c01 = tlx.extract_slice(dv, [128, 32], [0, 32])
    c11 = tlx.extract_slice(dv, [128, 32], [128, 32])
    c02 = tlx.extract_slice(dv, [128, 32], [0, 64])
    c12 = tlx.extract_slice(dv, [128, 32], [128, 64])
    c03 = tlx.extract_slice(dv, [128, 32], [0, 96])
    c13 = tlx.extract_slice(dv, [128, 32], [128, 96])

    # LLVM-visible MFMAs let the backend model operand/result hazards without
    # the conservative padding needed by register-pinned inline assembly.
    if FIRST_HALF:
        c00 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs0,
            c00,
            accumulator_role="transient",
        )
        c10 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs0,
            c10,
            accumulator_role="transient",
        )
        c01 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs1,
            c01,
            accumulator_role="transient",
        )
        c11 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs1,
            c11,
            accumulator_role="transient",
        )
    else:
        c02 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs2,
            c02,
            accumulator_role="transient",
        )
        c12 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs2,
            c12,
            accumulator_role="transient",
        )
        c03 = tlx.amd_scheduled_mfma(
            lhs0,
            rhs3,
            c03,
            accumulator_role="transient",
        )
        c13 = tlx.amd_scheduled_mfma(
            lhs1,
            rhs3,
            c13,
            accumulator_role="transient",
        )

    row0 = tl.cat(
        tl.cat(c00, c01, dim=1),
        tl.cat(c02, c03, dim=1),
        dim=1,
    )
    row1 = tl.cat(
        tl.cat(c10, c11, dim=1),
        tl.cat(c12, c13, dim=1),
        dim=1,
    )
    new_dv = tl.cat(row0, row1, dim=0)
    return tlx.require_layout(new_dv, MMA_ND, pin=False)


@triton.jit
def _attn_bwd_gqa_front_stream(
    k_buffer,
    q_t,
    v_operand,
    do_t,
    MMA_NM: tl.constexpr,
    LEFT_LAYOUT: tl.constexpr,
    RIGHT_LAYOUT: tl.constexpr,
):
    """Interleave independent score/dP chains in ascending K32 bands."""
    tl.static_assert(k_buffer.shape == (256, 128))
    tl.static_assert(q_t.shape == (128, 16))
    tl.static_assert(do_t.shape == (128, 16))
    tl.static_assert(v_operand.shape == (256, 128))
    q_t = tlx.require_layout(q_t, RIGHT_LAYOUT, pin=False)
    v_operand = tlx.require_layout(v_operand, LEFT_LAYOUT, pin=False)
    do_t = tlx.require_layout(do_t, RIGHT_LAYOUT, pin=False)
    s0 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    s1 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    s2 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    s3 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p0 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p1 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p2 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p3 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    for band in tl.static_range(4):
        k_band = tlx.local_load(tlx.local_slice(k_buffer, [0, band * 32], [256, 32]), layout=LEFT_LAYOUT, relaxed=True)
        right_q = tlx.require_layout(tlx.extract_slice(q_t, [32, 16], [band * 32, 0]), RIGHT_LAYOUT, pin=False)
        right_do = tlx.require_layout(tlx.extract_slice(do_t, [32, 16], [band * 32, 0]), RIGHT_LAYOUT, pin=False)
        left_k = tlx.require_layout(tlx.extract_slice(k_band, [64, 32], [0, 0]), LEFT_LAYOUT, pin=False)
        s0 = tlx.amd_scheduled_mfma(left_k, right_q, s0, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [0, band * 32]), LEFT_LAYOUT, pin=False)
        p0 = tlx.amd_scheduled_mfma(left_v, right_do, p0, accumulator_role="transient", initialize=band == 0)
        left_k = tlx.require_layout(tlx.extract_slice(k_band, [64, 32], [64, 0]), LEFT_LAYOUT, pin=False)
        s1 = tlx.amd_scheduled_mfma(left_k, right_q, s1, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [64, band * 32]), LEFT_LAYOUT, pin=False)
        p1 = tlx.amd_scheduled_mfma(left_v, right_do, p1, accumulator_role="transient", initialize=band == 0)
        left_k = tlx.require_layout(tlx.extract_slice(k_band, [64, 32], [128, 0]), LEFT_LAYOUT, pin=False)
        s2 = tlx.amd_scheduled_mfma(left_k, right_q, s2, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [128, band * 32]), LEFT_LAYOUT, pin=False)
        p2 = tlx.amd_scheduled_mfma(left_v, right_do, p2, accumulator_role="transient", initialize=band == 0)
        left_k = tlx.require_layout(tlx.extract_slice(k_band, [64, 32], [192, 0]), LEFT_LAYOUT, pin=False)
        s3 = tlx.amd_scheduled_mfma(left_k, right_q, s3, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [192, band * 32]), LEFT_LAYOUT, pin=False)
        p3 = tlx.amd_scheduled_mfma(left_v, right_do, p3, accumulator_role="transient", initialize=band == 0)
    s_result = tlx.require_layout(tl.cat(tl.cat(s0, s1, dim=0), tl.cat(s2, s3, dim=0), dim=0), MMA_NM, pin=False)
    p_result = tlx.require_layout(tl.cat(tl.cat(p0, p1, dim=0), tl.cat(p2, p3, dim=0), dim=0), MMA_NM, pin=False)
    return s_result, p_result


@triton.jit
def _attn_bwd_gqa_front_stream_cache64(
    k_buffer,
    k_score_cache,
    q_t,
    v_operand,
    do_t,
    MMA_NM: tl.constexpr,
    LEFT_LAYOUT: tl.constexpr,
    RIGHT_LAYOUT: tl.constexpr,
):
    """Use cached K rows 0–63 in the original streamed score and dP sequence."""
    tl.static_assert(k_buffer.shape == (256, 128))
    tl.static_assert(k_score_cache.shape == (64, 128))
    tl.static_assert(q_t.shape == (128, 16))
    tl.static_assert(do_t.shape == (128, 16))
    tl.static_assert(v_operand.shape == (256, 128))
    k_score_cache = tlx.require_layout(k_score_cache, LEFT_LAYOUT, pin=False)
    q_t = tlx.require_layout(q_t, RIGHT_LAYOUT, pin=False)
    v_operand = tlx.require_layout(v_operand, LEFT_LAYOUT, pin=False)
    do_t = tlx.require_layout(do_t, RIGHT_LAYOUT, pin=False)
    s0 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    s1 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    s2 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    s3 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p0 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p1 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p2 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    p3 = tlx.zeros((64, 16), tl.float32, layout=MMA_NM)
    for band in tl.static_range(4):
        k0 = tlx.require_layout(tlx.extract_slice(k_score_cache, [64, 32], [0, band * 32]), LEFT_LAYOUT, pin=False)
        k1 = tlx.local_load(tlx.local_slice(k_buffer, [64, band * 32], [64, 32]), layout=LEFT_LAYOUT, relaxed=True)
        k2 = tlx.local_load(tlx.local_slice(k_buffer, [128, band * 32], [64, 32]), layout=LEFT_LAYOUT, relaxed=True)
        k3 = tlx.local_load(tlx.local_slice(k_buffer, [192, band * 32], [64, 32]), layout=LEFT_LAYOUT, relaxed=True)
        right_q = tlx.require_layout(tlx.extract_slice(q_t, [32, 16], [band * 32, 0]), RIGHT_LAYOUT, pin=False)
        right_do = tlx.require_layout(tlx.extract_slice(do_t, [32, 16], [band * 32, 0]), RIGHT_LAYOUT, pin=False)
        left_k = tlx.require_layout(k0, LEFT_LAYOUT, pin=False)
        s0 = tlx.amd_scheduled_mfma(left_k, right_q, s0, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [0, band * 32]), LEFT_LAYOUT, pin=False)
        p0 = tlx.amd_scheduled_mfma(left_v, right_do, p0, accumulator_role="transient", initialize=band == 0)
        left_k = tlx.require_layout(k1, LEFT_LAYOUT, pin=False)
        s1 = tlx.amd_scheduled_mfma(left_k, right_q, s1, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [64, band * 32]), LEFT_LAYOUT, pin=False)
        p1 = tlx.amd_scheduled_mfma(left_v, right_do, p1, accumulator_role="transient", initialize=band == 0)
        left_k = tlx.require_layout(k2, LEFT_LAYOUT, pin=False)
        s2 = tlx.amd_scheduled_mfma(left_k, right_q, s2, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [128, band * 32]), LEFT_LAYOUT, pin=False)
        p2 = tlx.amd_scheduled_mfma(left_v, right_do, p2, accumulator_role="transient", initialize=band == 0)
        left_k = tlx.require_layout(k3, LEFT_LAYOUT, pin=False)
        s3 = tlx.amd_scheduled_mfma(left_k, right_q, s3, accumulator_role="transient", initialize=band == 0)
        left_v = tlx.require_layout(tlx.extract_slice(v_operand, [64, 32], [192, band * 32]), LEFT_LAYOUT, pin=False)
        p3 = tlx.amd_scheduled_mfma(left_v, right_do, p3, accumulator_role="transient", initialize=band == 0)
    s_result = tlx.require_layout(tl.cat(tl.cat(s0, s1, dim=0), tl.cat(s2, s3, dim=0), dim=0), MMA_NM, pin=False)
    p_result = tlx.require_layout(tl.cat(tl.cat(p0, p1, dim=0), tl.cat(p2, p3, dim=0), dim=0), MMA_NM, pin=False)
    return s_result, p_result


@triton.jit
def _attn_bwd_diagonal_probabilities(
    k_buffer,
    k_score_cache,
    q_t,
    v_operand,
    do_t,
    lse_values,
    delta_values,
    pid_n,
    step,
    SM_SCALE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MMA_NM: tl.constexpr,
    LEFT_LAYOUT: tl.constexpr,
    RIGHT_LAYOUT: tl.constexpr,
    SINGLE_QUERY_HEAD: tl.constexpr = False,
    SKIP_FULL_GROUP_MASK: tl.constexpr = False,
):
    """Skip fully masked key groups and convert each valid group to BF16."""
    tl.static_assert(BLOCK_M == 16 and BLOCK_N == 256)
    group_rows: tl.constexpr = 64
    # Each causal MHA owner processes one query head.
    m_block = step if SINGLE_QUERY_HEAD else step % (N // BLOCK_M)
    query_fragment = m_block - pid_n * (BLOCK_N // BLOCK_M)
    last_group = query_fragment // (group_rows // BLOCK_M)
    q_t = tlx.require_layout(q_t, RIGHT_LAYOUT, pin=False)
    do_t = tlx.require_layout(do_t, RIGHT_LAYOUT, pin=False)
    v_operand = tlx.require_layout(v_operand, LEFT_LAYOUT, pin=False)
    k_score_cache = tlx.require_layout(k_score_cache, LEFT_LAYOUT, pin=False)
    p0 = tlx.zeros((group_rows, BLOCK_M), tl.bfloat16, layout=MMA_NM)
    p1, p2, p3 = p0, p0, p0
    ds0, ds1, ds2, ds3 = p0, p0, p0, p0
    for group in tl.static_range(BLOCK_N // group_rows):
        probability_out = tlx.zeros((group_rows, BLOCK_M), tl.bfloat16, layout=MMA_NM)
        ds_out = probability_out
        if group == 0 or last_group >= group:
            score = tlx.zeros((group_rows, BLOCK_M), tl.float32, layout=MMA_NM)
            dp = tlx.zeros((group_rows, BLOCK_M), tl.float32, layout=MMA_NM)
            for band in tl.static_range(4):
                if group == 0:
                    left_k = tlx.require_layout(tlx.extract_slice(k_score_cache, [group_rows, 32], [0, band * 32]),
                                                LEFT_LAYOUT, pin=False)
                else:
                    left_k = tlx.local_load(
                        tlx.local_slice(k_buffer, [group * group_rows, band * 32], [group_rows, 32]),
                        layout=LEFT_LAYOUT, relaxed=True)
                right_q = tlx.require_layout(tlx.extract_slice(q_t, [32, BLOCK_M], [band * 32, 0]), RIGHT_LAYOUT,
                                             pin=False)
                right_do = tlx.require_layout(tlx.extract_slice(do_t, [32, BLOCK_M], [band * 32, 0]), RIGHT_LAYOUT,
                                              pin=False)
                score = tlx.amd_scheduled_mfma(left_k, right_q, score, accumulator_role="transient",
                                               initialize=band == 0)
                left_v = tlx.require_layout(
                    tlx.extract_slice(v_operand, [group_rows, 32], [group * group_rows, band * 32]), LEFT_LAYOUT,
                    pin=False)
                dp = tlx.amd_scheduled_mfma(left_v, right_do, dp, accumulator_role="transient", initialize=band == 0)
            joint = tlx.require_layout(tl.cat(score, dp, dim=0), MMA_NM, pin=False)
            # Each thread holds eight score/dP registers for one key group.
            joint = tlx.amd_register_resident(joint, register_class="vgpr", registers_per_group=8)
            score = tlx.extract_slice(joint, [group_rows, BLOCK_M], [0, 0])
            dp = tlx.extract_slice(joint, [group_rows, BLOCK_M], [group_rows, 0])
            lse_full = tlx.require_layout(tl.broadcast_to(lse_values[None, :], (group_rows, BLOCK_M)), MMA_NM,
                                          pin=False)
            scale_full = tlx.require_layout(tl.full((group_rows, BLOCK_M), SM_SCALE * 1.4426950408889634, tl.float32),
                                            MMA_NM, pin=False)
            scaled = tl.fma(score, scale_full, -lse_full)
            if not SKIP_FULL_GROUP_MASK or last_group <= group:
                key_rows = pid_n * BLOCK_N + group * group_rows + tlx.rematerialized_range(
                    0, group_rows, 32, placement=step)
                query_rows = m_block * BLOCK_M + tlx.rematerialized_range(0, BLOCK_M, 33, placement=step)
                valid = tlx.require_layout(key_rows[:, None] <= query_rows[None, :], MMA_NM, pin=False)
                neg_inf = tlx.require_layout(tl.full((group_rows, BLOCK_M), float("-inf"), tl.float32), MMA_NM,
                                             pin=False)
                scaled = tlx.require_layout(tl.where(valid, scaled, neg_inf), MMA_NM, pin=False)
            probability = tl.math.exp2(scaled)
            delta = tlx.require_layout(tl.broadcast_to(delta_values[None, :], (group_rows, BLOCK_M)), MMA_NM, pin=False)
            probability_out = probability.to(tl.bfloat16)
            if SKIP_FULL_GROUP_MASK:
                # Fix each BF16 group layout before it crosses the conditional.
                probability_out = tlx.require_layout(probability_out, MMA_NM, pin=True)
            ds_out = (probability * (dp - delta)).to(tl.bfloat16)
            if SKIP_FULL_GROUP_MASK:
                ds_out = tlx.require_layout(ds_out, MMA_NM, pin=True)
        if group == 0:
            p0, ds0 = probability_out, ds_out
        elif group == 1:
            p1, ds1 = probability_out, ds_out
        elif group == 2:
            p2, ds2 = probability_out, ds_out
        else:
            p3, ds3 = probability_out, ds_out
    probability = tl.cat(tl.cat(p0, p1, dim=0), tl.cat(p2, p3, dim=0), dim=0)
    ds = tl.cat(tl.cat(ds0, ds1, dim=0), tl.cat(ds2, ds3, dim=0), dim=0)
    return tlx.require_layout(probability, MMA_NM, pin=False), tlx.require_layout(ds, MMA_NM, pin=False)


@triton.jit
def _attn_bwd_opt_gqa_front(
    dv,
    q_slice,
    do_slice,
    k_buffer,
    v_operand,
    ds_stage,
    lse_values,
    delta_values,
    pid_n,
    step,
    SM_SCALE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    MMA_NM: tl.constexpr,
    MMA_ND: tl.constexpr,
    K_NM_LAYOUT: tl.constexpr,
    QT_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    UPDATE_DV_FIRST_HALF: tl.constexpr = True,
    PIN_SCORES: tl.constexpr = True,
    PIN_DP: tl.constexpr = True,
    USE_STREAM: tl.constexpr = False,
    CACHE_SCORE_K: tl.constexpr = False,
    k_score_cache=None,
    PRUNE_DIAGONAL: tl.constexpr = False,
    SINGLE_QUERY_HEAD: tl.constexpr = False,
    SKIP_FULL_GROUP_MASK: tl.constexpr = False,
):
    """Publish current dS to LDS and optionally update the first dV fragments."""
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    v_operand = tlx.require_layout(v_operand, K_NM_LAYOUT, pin=False)
    if not USE_STREAM:
        k_nm = tlx.local_load(
            k_buffer,
            layout=K_NM_LAYOUT,
            relaxed=True,
        )
    q_t = tlx.local_load(
        tlx.local_trans(q_slice),
        layout=QT_LAYOUT,
        relaxed=True,
    )
    if PRUNE_DIAGONAL and CACHE_SCORE_K and IS_CAUSAL:
        tl.static_assert(USE_STREAM)
        do_t = tlx.local_load(tlx.local_trans(do_slice), layout=QT_LAYOUT, relaxed=True)
        p, ds = _attn_bwd_diagonal_probabilities(k_buffer, k_score_cache, q_t, v_operand, do_t, lse_values,
                                                 delta_values, pid_n, step, SM_SCALE, N, BLOCK_M, BLOCK_N, MMA_NM,
                                                 K_NM_LAYOUT, QT_LAYOUT, SINGLE_QUERY_HEAD=SINGLE_QUERY_HEAD,
                                                 SKIP_FULL_GROUP_MASK=SKIP_FULL_GROUP_MASK)
        q_out = tlx.local_load(q_slice, layout=Q_OUT_LAYOUT, relaxed=True)
        do_out = tlx.local_load(do_slice, layout=Q_OUT_LAYOUT, relaxed=True)
    else:
        if not USE_STREAM:
            tl.static_assert(not CACHE_SCORE_K)
            scores = tl.dot(
                k_nm,
                q_t,
                tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=MMA_NM),
            )
        else:
            do_t = tlx.local_load(tlx.local_trans(do_slice), layout=QT_LAYOUT, relaxed=True)
            if CACHE_SCORE_K:
                scores, dp = _attn_bwd_gqa_front_stream_cache64(k_buffer, k_score_cache, q_t, v_operand, do_t, MMA_NM,
                                                                K_NM_LAYOUT, QT_LAYOUT)
                # One joint register boundary makes score scaling wait for every
                # score and dP update instead of each score band.
                joint = tlx.require_layout(tl.cat(scores, dp, dim=0), MMA_NM, pin=False)
                joint = tlx.amd_register_resident(joint, register_class="vgpr", registers_per_group=32)
                scores = tlx.extract_slice(joint, [256, 16], [0, 0])
                dp = tlx.extract_slice(joint, [256, 16], [256, 0])
            else:
                scores, dp = _attn_bwd_gqa_front_stream(k_buffer, q_t, v_operand, do_t, MMA_NM, K_NM_LAYOUT, QT_LAYOUT)
        if PIN_SCORES:
            scores = tlx.amd_register_resident(scores, register_class="vgpr", registers_per_group=16)
        if IS_CAUSAL:
            # Mask after scaling so custom zero or negative scales cannot turn an
            # invalid raw-score sentinel into a NaN or a finite probability.
            if CACHE_SCORE_K:
                lse_log2 = lse_values
            else:
                lse_log2 = tl.inline_asm_elementwise(
                    "v_mul_f32_e32 $0, 0x3fb8aa3b, $1;",
                    "=v,v",
                    [lse_values],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
            lse_full = tlx.require_layout(
                tl.broadcast_to(lse_log2[None, :], (BLOCK_N, BLOCK_M)),
                MMA_NM,
                pin=False,
            )
            scale_full = tlx.require_layout(
                tl.full(
                    (BLOCK_N, BLOCK_M),
                    SM_SCALE * 1.4426950408889634,
                    tl.float32,
                ),
                MMA_NM,
                pin=False,
            )
            scaled_scores = tl.fma(scores, scale_full, -lse_full)
            n_m_blocks: tl.constexpr = N // BLOCK_M
            m_block = step % n_m_blocks
            query_fragment = m_block - pid_n * (BLOCK_N // BLOCK_M)
            if query_fragment < BLOCK_N // BLOCK_M:
                offs_n = pid_n * BLOCK_N + tlx.rematerialized_range(0, BLOCK_N, 32, placement=step)
                offs_m = m_block * BLOCK_M + tlx.rematerialized_range(0, BLOCK_M, 33, placement=step)
                valid = offs_n[:, None] <= offs_m[None, :]
                valid = tlx.require_layout(valid, MMA_NM, pin=False)
                neg_inf = tlx.require_layout(
                    tl.full((BLOCK_N, BLOCK_M), float("-inf"), dtype=tl.float32),
                    MMA_NM,
                    pin=False,
                )
                scaled_scores = tl.where(valid, scaled_scores, neg_inf)
                scaled_scores = tlx.require_layout(scaled_scores, MMA_NM, pin=False)
        if not USE_STREAM:
            do_t = tlx.local_load(
                tlx.local_trans(do_slice),
                layout=QT_LAYOUT,
                relaxed=True,
            )
            dp = tl.dot(
                v_operand,
                do_t,
                tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=MMA_NM),
            )
        if PIN_DP:
            dp = tlx.amd_register_resident(dp, register_class="vgpr", registers_per_group=16)

        q_out = tlx.local_load(q_slice, layout=Q_OUT_LAYOUT, relaxed=True)
        if not USE_STREAM and IS_CAUSAL:
            q_out = tlx.amd_register_resident(q_out, register_class="vgpr", registers_per_group=4)
        do_out = tlx.local_load(do_slice, layout=Q_OUT_LAYOUT, relaxed=True)
        if not IS_CAUSAL:
            if CACHE_SCORE_K:
                # Score-cache shapes receive log2 LSE from preprocessing.
                # A native multiply here waits on its just-issued LDS load.
                lse_log2 = lse_values
            else:
                lse_log2 = tl.inline_asm_elementwise(
                    "v_mul_f32_e32 $0, 0x3fb8aa3b, $1;",
                    "=v,v",
                    [lse_values],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
            # These are soft requirements. Layout propagation does not yet infer
            # the score MFMA layout for broadcast/full operands from elementwise users.
            lse_full = tlx.require_layout(
                tl.broadcast_to(lse_log2[None, :], (BLOCK_N, BLOCK_M)),
                MMA_NM,
                pin=False,
            )
            scale_full = tlx.require_layout(
                tl.full(
                    (BLOCK_N, BLOCK_M),
                    SM_SCALE * 1.4426950408889634,
                    tl.float32,
                ),
                MMA_NM,
                pin=False,
            )
            scaled_scores = tl.fma(scores, scale_full, -lse_full)
        p = tl.math.exp2(scaled_scores)
        delta_full = tlx.require_layout(
            tl.broadcast_to(delta_values[None, :], (BLOCK_N, BLOCK_M)),
            MMA_NM,
            pin=False,
        )
        ds = p * (dp - delta_full)

    p_nd = tl.reshape(p.to(tl.bfloat16), (2, 2, 2, 2, 16, BLOCK_M))
    p_nd = tl.permute(p_nd, (0, 2, 3, 1, 4, 5))
    p_nd = tl.reshape(p_nd, (BLOCK_N, BLOCK_M))
    p_nd = tlx.require_layout(p_nd, P_ND_LAYOUT, pin=False)
    if UPDATE_DV_FIRST_HALF:
        dv = _attn_bwd_opt_gqa_dv_fragmented_half(
            p_nd,
            do_out,
            dv,
            MMA_ND,
            P_ND_LAYOUT,
            Q_OUT_LAYOUT,
            True,
        )

    ds_bf16 = ds.to(tl.bfloat16)
    tlx.local_store(ds_stage, tl.trans(ds_bf16))
    ds_nd = tl.reshape(ds_bf16, (2, 2, 2, 2, 16, BLOCK_M))
    ds_nd = tl.permute(ds_nd, (0, 2, 3, 1, 4, 5))
    ds_nd = tl.reshape(ds_nd, (BLOCK_N, BLOCK_M))
    ds_nd = tlx.require_layout(ds_nd, P_ND_LAYOUT, pin=False)
    return dv, ds_nd, q_out, p_nd, do_out


@triton.jit
def _attn_bwd_opt_gqa_store_dq_native(
    dq,
    DQ_ACC,
    off_h_kv,
    step,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MMA_MD: tl.constexpr,
    Q_BATCH_FITS_BUFFER: tl.constexpr,
    OWNER_DQ: tl.constexpr = False,
    owner_tile=None,
):
    """Accumulate one dQ partial in the native MFMA ownership."""
    tl.static_assert(BLOCK_M == 16 or BLOCK_M == 32)
    tl.static_assert(D == 128 and dq.shape == (BLOCK_M, D))
    buffer_base_alignment_bytes: tl.constexpr = 16
    group_size: tl.constexpr = HQ // HK
    n_m_blocks: tl.constexpr = N // BLOCK_M
    group_idx = step // n_m_blocks
    m_block = step % n_m_blocks
    off_h_q = off_h_kv * group_size + group_idx
    start_m = m_block * BLOCK_M

    dq = tlx.require_layout(dq, MMA_MD, pin=False)
    dq_scale = tlx.require_layout(
        tl.full((BLOCK_M, D), SM_SCALE, dtype=tl.float32),
        MMA_MD,
        pin=False,
    )
    dq = dq * dq_scale
    local_m = tlx.rematerialized_range(0, BLOCK_M, 14, placement=step)
    offs_d = tlx.rematerialized_range(0, D, 13, placement=step)
    d_swizzled = ((offs_d & 1)
                  | ((offs_d & 2) << 6)
                  | ((offs_d & 12) << 3)
                  | ((offs_d & 48) << 5)
                  | ((offs_d & 64) << 2))
    if Q_BATCH_FITS_BUFFER:
        row_base = off_h_q * N + start_m
        swizzled = (row_base * D + ((local_m[:, None] // 16) * 16 * D +
                                    (((local_m[:, None] & 15) << 1) | d_swizzled[None, :]))).to(tl.int32)
        swizzled = tl.max_contiguous(swizzled, [1, 2])
        swizzled = tlx.require_layout(swizzled, MMA_MD, pin=False)
        if OWNER_DQ:
            tl.static_assert(HQ == 16 and HK == 16 and N == 1024 and BLOCK_M == 16)
            # Tile 0 initializes every query row before later tiles add their partials.
            # The folded program owns all KV tiles for this batch and head.
            offsets = tlx.require_layout(swizzled, MMA_MD, pin=True)
            value = tlx.require_layout(dq.to(tl.bfloat16), MMA_MD, pin=True)
            first_tile = owner_tile == 0
            # Disable the store with an explicit out-of-bounds offset aligned to its 4-byte access. A masked buffer
            # store lowers to the misaligned offset 0xFFFFFFFF, which backs up the memory pipeline and stalls the
            # atomics that follow (+37k cycles in the MHA1K trace, 3.5% of the kernel).
            store_offsets = tlx.require_layout(tl.where(first_tile, offsets, -2), MMA_MD, pin=True)
            tlx.buffer_store(value, DQ_ACC, store_offsets, contiguity=2)
            tlx.buffer_atomic_add(DQ_ACC, offsets, value, mask=~first_tile, sem="relaxed", contiguity=2)
        else:
            tlx.buffer_atomic_add(
                DQ_ACC,
                swizzled,
                dq.to(tl.bfloat16),
                sem="relaxed",
                contiguity=2,
            )
    else:
        dq_ptr = tl.multiple_of(
            DQ_ACC + (off_h_q.to(tl.int64) * N + start_m) * D,
            buffer_base_alignment_bytes,
        )
        swizzled = ((local_m[:, None] // 16) * 16 * D + (((local_m[:, None] & 15) << 1) | d_swizzled[None, :])).to(
            tl.int32)
        swizzled = tl.max_contiguous(swizzled, [1, 2])
        swizzled = tlx.require_layout(swizzled, MMA_MD, pin=False)
        tlx.buffer_atomic_add(
            dq_ptr,
            swizzled,
            dq.to(tl.bfloat16),
            sem="relaxed",
            contiguity=2,
        )


@triton.jit
def _attn_bwd_opt_gqa_dq_prefetched(
    prev_ds,
    ds0,
    ds1,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    COORDINATE_GROUP: tl.constexpr = None,
    INTRINSIC_DQ: tl.constexpr = False,
):
    """Reduce eight K=32 bands into two independent native dQ chains."""
    ds0 = tlx.require_layout(ds0, DS_MD_LAYOUT, pin=False)
    ds1 = tlx.require_layout(ds1, DS_MD_LAYOUT, pin=False)
    k_resident_lo = tlx.require_layout(k_resident_lo, K_MD_LAYOUT, pin=False)
    if k_resident_mid is not None:
        k_resident_mid = tlx.require_layout(k_resident_mid, K_MD_LAYOUT, pin=False)
    k_resident_band6 = tlx.require_layout(k_resident_band6, K_MD_LAYOUT, pin=False)
    v_resident = tlx.require_layout(v_resident, V_LAYOUT, pin=False)
    dq0 = tlx.zeros((16, 64), tl.float32, layout=MMA_MD)
    dq1 = tlx.zeros((16, 64), tl.float32, layout=MMA_MD)

    ds2 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 64], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    tl.static_assert(k_resident_band6.shape[0] == 32 or k_resident_band6.shape[0] == 64)
    if k_resident_band6.shape[0] == 64:
        k7 = tlx.extract_slice(k_resident_band6, [32, 128], [32, 0])
    else:
        k7 = tlx.local_load(
            tlx.local_slice(k_buffer, [224, 0], [32, 128]),
            layout=K_MD_LAYOUT,
            relaxed=True,
            rematerialize_coordinates_group=COORDINATE_GROUP,
        )
    k00 = tlx.extract_slice(k_resident_lo, [32, 64], [0, 0])
    k01 = tlx.extract_slice(k_resident_lo, [32, 64], [0, 64])
    k10 = tlx.extract_slice(k_resident_lo, [32, 64], [32, 0])
    k11 = tlx.extract_slice(k_resident_lo, [32, 64], [32, 64])
    dq0 = tlx.amd_scheduled_mfma(
        ds0,
        k00,
        dq0,
        resident_operand=1,
        accumulator_role="transient",
        initialize=True,
    )
    dq1 = tlx.amd_scheduled_mfma(
        ds0,
        k01,
        dq1,
        resident_operand=1,
        accumulator_role="transient",
        initialize=True,
    )

    ds3 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 96], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    dq0 = tlx.amd_scheduled_mfma(ds1, k10, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds1, k11, dq1, resident_operand=1, accumulator_role="transient")
    k20 = tlx.extract_slice(k_resident_lo, [32, 64], [64, 0])
    k21 = tlx.extract_slice(k_resident_lo, [32, 64], [64, 64])
    dq0 = tlx.amd_scheduled_mfma(ds2, k20, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds2, k21, dq1, resident_operand=1, accumulator_role="transient")

    ds4 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 128], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k30 = tlx.extract_slice(k_resident_lo, [32, 64], [96, 0])
    k31 = tlx.extract_slice(k_resident_lo, [32, 64], [96, 64])
    dq0 = tlx.amd_scheduled_mfma(ds3, k30, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds3, k31, dq1, resident_operand=1, accumulator_role="transient")

    ds5 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 160], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    if k_resident_mid is None:
        k40 = tlx.local_load(tlx.local_slice(k_buffer, [128, 0], [32, 64]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k40 = tlx.extract_slice(k_resident_mid, [32, 64], [0, 0])
    if k_resident_mid is None:
        k41 = tlx.local_load(tlx.local_slice(k_buffer, [128, 64], [32, 64]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k41 = tlx.extract_slice(k_resident_mid, [32, 64], [0, 64])
    dq0 = tlx.amd_scheduled_mfma(ds4, k40, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds4, k41, dq1, resident_operand=1, accumulator_role="transient")

    ds6 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 192], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    if k_resident_mid is None:
        k50 = tlx.local_load(tlx.local_slice(k_buffer, [160, 0], [32, 64]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k50 = tlx.extract_slice(k_resident_mid, [32, 64], [32, 0])
    if k_resident_mid is None:
        k51 = tlx.local_load(tlx.local_slice(k_buffer, [160, 64], [32, 64]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k51 = tlx.extract_slice(k_resident_mid, [32, 64], [32, 64])
    dq0 = tlx.amd_scheduled_mfma(ds5, k50, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds5, k51, dq1, resident_operand=1, accumulator_role="transient")

    ds7 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 224], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    k60 = tlx.extract_slice(k_resident_band6, [32, 64], [0, 0])
    k61 = tlx.extract_slice(k_resident_band6, [32, 64], [0, 64])
    dq0 = tlx.amd_scheduled_mfma(ds6, k60, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds6, k61, dq1, resident_operand=1, accumulator_role="transient")
    k70 = tlx.extract_slice(k7, [32, 64], [0, 0])
    k71 = tlx.extract_slice(k7, [32, 64], [0, 64])
    dq0 = tlx.amd_scheduled_mfma(ds7, k70, dq0, resident_operand=1, accumulator_role="transient")
    dq1 = tlx.amd_scheduled_mfma(ds7, k71, dq1, resident_operand=1, accumulator_role="transient")
    if INTRINSIC_DQ:
        # Transient dQ uses LLVM-visible MFMA intrinsics, so the backend
        # models every result consumer. V remains a readonly dominating SSA
        # value; no physical register alias or residency is promised here.
        v_resident = tlx.require_layout(v_resident, V_LAYOUT, pin=False)
    else:
        dq0, dq1, v_resident = tlx.amd_mfma_commit((dq0, dq1), v_resident)
    dq = tl.join(dq0, dq1)
    dq = tl.permute(dq, (0, 2, 1))
    dq = tl.reshape(dq, (16, 128))
    dq = tlx.require_layout(dq, MMA_MD, pin=False)
    return dq, v_resident


@triton.jit
def _attn_bwd_opt_gqa_dq(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    COORDINATE_GROUP: tl.constexpr = None,
):
    """Drain entry when no dK work is available to hide the first dS reads."""
    ds0 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 0], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    ds1 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 32], [16, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    return _attn_bwd_opt_gqa_dq_prefetched(
        prev_ds,
        ds0,
        ds1,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_resident,
        MMA_MD,
        DS_MD_LAYOUT,
        K_MD_LAYOUT,
        V_LAYOUT,
        COORDINATE_GROUP,
    )


@triton.jit
def _attn_bwd_opt_gqa_dk_fragmented_prefetch(
    dk_lhs,
    dk_rhs,
    dk,
    prev_ds,
    MMA_ND: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    FRAGMENT_CHAIN: tl.constexpr = False,
):
    """Update fragmented dK while prefetching the first two dQ bands."""
    query_rows: tl.constexpr = dk_lhs.shape[1]
    tl.static_assert(query_rows == 16 or query_rows == 32)
    # BM16 dK inputs come straight from LDS; leave their placement to LLVM.
    DK_OPERANDS: tl.constexpr = "unconstrained" if query_rows == 16 else None
    tl.static_assert(dk_lhs.shape == (256, query_rows))
    tl.static_assert(dk_rhs.shape == (query_rows, 128))
    tl.static_assert(prev_ds.shape == (query_rows, 256))
    dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
    dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
    if not FRAGMENT_CHAIN:
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    lhs0 = tlx.extract_slice(dk_lhs, [128, query_rows], [0, 0])
    lhs1 = tlx.extract_slice(dk_lhs, [128, query_rows], [128, 0])
    rhs0 = tlx.extract_slice(dk_rhs, [query_rows, 32], [0, 0])
    rhs1 = tlx.extract_slice(dk_rhs, [query_rows, 32], [0, 32])
    rhs2 = tlx.extract_slice(dk_rhs, [query_rows, 32], [0, 64])
    rhs3 = tlx.extract_slice(dk_rhs, [query_rows, 32], [0, 96])

    if FRAGMENT_CHAIN:
        c00, c10, c01, c11, c02, c12, c03, c13 = dk
        c00 = tlx.require_layout(c00, MMA_ND, pin=False)
        c10 = tlx.require_layout(c10, MMA_ND, pin=False)
        c01 = tlx.require_layout(c01, MMA_ND, pin=False)
        c11 = tlx.require_layout(c11, MMA_ND, pin=False)
        c02 = tlx.require_layout(c02, MMA_ND, pin=False)
        c12 = tlx.require_layout(c12, MMA_ND, pin=False)
        c03 = tlx.require_layout(c03, MMA_ND, pin=False)
        c13 = tlx.require_layout(c13, MMA_ND, pin=False)
    else:
        c00 = tlx.extract_slice(dk, [128, 32], [0, 0])
        c10 = tlx.extract_slice(dk, [128, 32], [128, 0])
        c01 = tlx.extract_slice(dk, [128, 32], [0, 32])
        c11 = tlx.extract_slice(dk, [128, 32], [128, 32])
        c02 = tlx.extract_slice(dk, [128, 32], [0, 64])
        c12 = tlx.extract_slice(dk, [128, 32], [128, 64])
        c03 = tlx.extract_slice(dk, [128, 32], [0, 96])
        c13 = tlx.extract_slice(dk, [128, 32], [128, 96])

    c00 = tlx.amd_scheduled_mfma(lhs0, rhs0, c00, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    c10 = tlx.amd_scheduled_mfma(lhs1, rhs0, c10, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    ds0 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 0], [query_rows, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
    )
    c01 = tlx.amd_scheduled_mfma(lhs0, rhs1, c01, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    c11 = tlx.amd_scheduled_mfma(lhs1, rhs1, c11, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    c02 = tlx.amd_scheduled_mfma(lhs0, rhs2, c02, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    c12 = tlx.amd_scheduled_mfma(lhs1, rhs2, c12, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    ds1 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 32], [query_rows, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
    )
    c03 = tlx.amd_scheduled_mfma(lhs0, rhs3, c03, accumulator_role="persistent", resident_operand=DK_OPERANDS)
    c13 = tlx.amd_scheduled_mfma(lhs1, rhs3, c13, accumulator_role="persistent", resident_operand=DK_OPERANDS)

    if FRAGMENT_CHAIN:
        return (c00, c10, c01, c11, c02, c12, c03, c13), ds0, ds1
    else:
        # Complete the independent AGPR chains together before concatenation.
        # Each fresh fragment has one consumer, so post-RA hazard repair can use
        # the actual schedule instead of draining every scheduled MFMA separately.
        c00, c10, c01, c11, c02, c12, c03, c13 = tlx.amd_mfma_commit((c00, c10, c01, c11, c02, c12, c03, c13))

        row0 = tl.cat(
            tl.cat(c00, c01, dim=1),
            tl.cat(c02, c03, dim=1),
            dim=1,
        )
        row1 = tl.cat(
            tl.cat(c10, c11, dim=1),
            tl.cat(c12, c13, dim=1),
            dim=1,
        )
        new_dk = tl.cat(row0, row1, dim=0)
        new_dk = tlx.require_layout(new_dk, MMA_ND, pin=False)
        return new_dk, ds0, ds1


@triton.jit
def _attn_bwd_opt_gqa_bridge(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    dk_lhs,
    dk_rhs,
    dk,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    FRAGMENT_CHAIN: tl.constexpr = False,
):
    """Interleave independent current-dK and previous-dQ chains."""
    new_dk, ds0, ds1 = _attn_bwd_opt_gqa_dk_fragmented_prefetch(
        dk_lhs,
        dk_rhs,
        dk,
        prev_ds,
        MMA_ND,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        DS_MD_LAYOUT,
        FRAGMENT_CHAIN,
    )
    dq, v_resident = _attn_bwd_opt_gqa_dq_prefetched(
        prev_ds,
        ds0,
        ds1,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_resident,
        MMA_MD,
        DS_MD_LAYOUT,
        K_MD_LAYOUT,
        V_LAYOUT,
        INTRINSIC_DQ=FRAGMENT_CHAIN,
    )
    return new_dk, dq, v_resident


@triton.jit
def _attn_bwd_gqa_dkdv_braid_prefetch(
    dk_lhs,
    dk_rhs,
    dk,
    dv_lhs,
    dv_rhs,
    dv,
    prev_ds,
    MMA_ND: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
):
    """Update persistent dK and transient dV pairs before the unchanged dQ."""
    # Unpinned dK inputs let LLVM wait for each loaded operand at its MFMA.
    tl.static_assert(dk_lhs.shape == (256, 16))
    tl.static_assert(dv_lhs.shape == (256, 16))
    tl.static_assert(dk_rhs.shape == (16, 128))
    tl.static_assert(dv_rhs.shape == (16, 128))
    tl.static_assert(prev_ds.shape == (16, 256))
    dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
    dv_lhs = tlx.require_layout(dv_lhs, P_ND_LAYOUT, pin=False)
    dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
    dv_rhs = tlx.require_layout(dv_rhs, Q_OUT_LAYOUT, pin=False)
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    kl0 = tlx.extract_slice(dk_lhs, [128, 16], [0, 0])
    kl1 = tlx.extract_slice(dk_lhs, [128, 16], [128, 0])
    vl0 = tlx.extract_slice(dv_lhs, [128, 16], [0, 0])
    vl1 = tlx.extract_slice(dv_lhs, [128, 16], [128, 0])
    k00, k10, k01, k11, k02, k12, k03, k13 = dk
    kr0 = tlx.extract_slice(dk_rhs, [16, 32], [0, 0])
    vr0 = tlx.extract_slice(dv_rhs, [16, 32], [0, 0])
    k00 = tlx.require_layout(k00, MMA_ND, pin=False)
    v00 = tlx.extract_slice(dv, [128, 32], [0, 0])
    k10 = tlx.require_layout(k10, MMA_ND, pin=False)
    v10 = tlx.extract_slice(dv, [128, 32], [128, 0])
    kr1 = tlx.extract_slice(dk_rhs, [16, 32], [0, 32])
    vr1 = tlx.extract_slice(dv_rhs, [16, 32], [0, 32])
    k01 = tlx.require_layout(k01, MMA_ND, pin=False)
    v01 = tlx.extract_slice(dv, [128, 32], [0, 32])
    k11 = tlx.require_layout(k11, MMA_ND, pin=False)
    v11 = tlx.extract_slice(dv, [128, 32], [128, 32])
    kr2 = tlx.extract_slice(dk_rhs, [16, 32], [0, 64])
    vr2 = tlx.extract_slice(dv_rhs, [16, 32], [0, 64])
    k02 = tlx.require_layout(k02, MMA_ND, pin=False)
    v02 = tlx.extract_slice(dv, [128, 32], [0, 64])
    k12 = tlx.require_layout(k12, MMA_ND, pin=False)
    v12 = tlx.extract_slice(dv, [128, 32], [128, 64])
    kr3 = tlx.extract_slice(dk_rhs, [16, 32], [0, 96])
    vr3 = tlx.extract_slice(dv_rhs, [16, 32], [0, 96])
    k03 = tlx.require_layout(k03, MMA_ND, pin=False)
    v03 = tlx.extract_slice(dv, [128, 32], [0, 96])
    k13 = tlx.require_layout(k13, MMA_ND, pin=False)
    v13 = tlx.extract_slice(dv, [128, 32], [128, 96])
    v00 = tlx.amd_scheduled_mfma(vl0, vr0, v00, accumulator_role="transient")
    v10 = tlx.amd_scheduled_mfma(vl1, vr0, v10, accumulator_role="transient")
    k00 = tlx.amd_scheduled_mfma(kl0, kr0, k00, accumulator_role="persistent", resident_operand="unconstrained")
    k10 = tlx.amd_scheduled_mfma(kl1, kr0, k10, accumulator_role="persistent", resident_operand="unconstrained")
    ds0 = tlx.local_load(tlx.local_slice(prev_ds, [0, 0], [16, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    v01 = tlx.amd_scheduled_mfma(vl0, vr1, v01, accumulator_role="transient")
    v11 = tlx.amd_scheduled_mfma(vl1, vr1, v11, accumulator_role="transient")
    k01 = tlx.amd_scheduled_mfma(kl0, kr1, k01, accumulator_role="persistent", resident_operand="unconstrained")
    k11 = tlx.amd_scheduled_mfma(kl1, kr1, k11, accumulator_role="persistent", resident_operand="unconstrained")
    v02 = tlx.amd_scheduled_mfma(vl0, vr2, v02, accumulator_role="transient")
    v12 = tlx.amd_scheduled_mfma(vl1, vr2, v12, accumulator_role="transient")
    k02 = tlx.amd_scheduled_mfma(kl0, kr2, k02, accumulator_role="persistent", resident_operand="unconstrained")
    k12 = tlx.amd_scheduled_mfma(kl1, kr2, k12, accumulator_role="persistent", resident_operand="unconstrained")
    ds1 = tlx.local_load(tlx.local_slice(prev_ds, [0, 32], [16, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    v03 = tlx.amd_scheduled_mfma(vl0, vr3, v03, accumulator_role="transient")
    v13 = tlx.amd_scheduled_mfma(vl1, vr3, v13, accumulator_role="transient")
    k03 = tlx.amd_scheduled_mfma(kl0, kr3, k03, accumulator_role="persistent", resident_operand="unconstrained")
    k13 = tlx.amd_scheduled_mfma(kl1, kr3, k13, accumulator_role="persistent", resident_operand="unconstrained")
    row0 = tl.cat(tl.cat(v00, v01, dim=1), tl.cat(v02, v03, dim=1), dim=1)
    row1 = tl.cat(tl.cat(v10, v11, dim=1), tl.cat(v12, v13, dim=1), dim=1)
    new_dv = tlx.require_layout(tl.cat(row0, row1, dim=0), MMA_ND, pin=False)
    return (k00, k10, k01, k11, k02, k12, k03, k13), new_dv, ds0, ds1


@triton.jit
def _attn_bwd_opt_gqa_phase(
    q_tiles,
    do_tiles,
    lse_tiles,
    delta_tiles,
    ds_buffers,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_operand,
    dk,
    dv,
    DQ_ACC,
    off_h_kv,
    pid_n,
    outer_step,
    phase,
    dq_step_floor,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    MMA_NM: tl.constexpr,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    K_NM_LAYOUT: tl.constexpr,
    QT_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    DIRECT_DK: tl.constexpr,
    REDIRECT_DUMMY_DQ: tl.constexpr,
    UNROLL_PHASES: tl.constexpr,
    Q_BATCH_FITS_BUFFER: tl.constexpr,
    FRAGMENT_CHAIN: tl.constexpr = False,
    SKIP_DUMMY_DQ: tl.constexpr = False,
    CACHE_SCORE_K: tl.constexpr = False,
    MASK_CAUSAL: tl.constexpr = True,
    k_score_cache=None,
    TUNED_CAUSAL_GQA: tl.constexpr = False,
    OWNER_DQ: tl.constexpr = False,
):
    """Run one absolute outer-step phase with direct dK or the lagged bridge.

    ``REDIRECT_DUMMY_DQ`` seeds phase 0 for MHA and continuous GQA.
    Its zero dS produces a harmless dQ before a real previous phase exists.
    """
    tl.static_assert(not (DIRECT_DK and REDIRECT_DUMMY_DQ))
    SHORT_CAUSAL_GQA: tl.constexpr = IS_CAUSAL and CACHE_SCORE_K and HQ == 8 * HK and (N == 2048 or N == 4096)
    BRAID_DK_DV: tl.constexpr = not SHORT_CAUSAL_GQA and FRAGMENT_CHAIN and HQ == 8 * HK and (N == 2048 or N == 4096 or
                                                                                              N == 8192 or N == 16384)
    tl.static_assert(not (DIRECT_DK and FRAGMENT_CHAIN))
    tl.static_assert(not SKIP_DUMMY_DQ or (FRAGMENT_CHAIN and REDIRECT_DUMMY_DQ))
    if IS_CAUSAL and (HQ == HK or SHORT_CAUSAL_GQA or TUNED_CAUSAL_GQA):
        tlx.amd_iglp_opt(2 if TUNED_CAUSAL_GQA else 3)
    elif not IS_CAUSAL and (REDIRECT_DUMMY_DQ or (HQ == HK and not UNROLL_PHASES)):
        # Unrolled phases share one hint; rolled MHA needs a hint in each region.
        # The measured GQA1K schedule uses the simple exp/MFMA interleave.
        tlx.amd_iglp_opt(3 if HQ == 8 * HK and N == 1024 else 2)
    step = outer_step * 4 + phase
    cur_stage = (phase & 1) if IS_CAUSAL and HQ != HK else phase % 2
    q_slice, do_slice = _attn_bwd_gqa_load_qdo_slice(
        q_tiles,
        do_tiles,
        phase,
    )
    # The selected causal MHA8K/16K schedules keep the entry coordinates.
    # Other schedules share fresh coordinates at the adjacent statistics loads.
    stats_coordinate_group: tl.constexpr = (None if IS_CAUSAL and CACHE_SCORE_K and HQ == HK and
                                            (N == 8192 or N == 16384) else 20)
    lse_values = tlx.local_load(
        tlx.local_view(lse_tiles, phase),
        relaxed=True,
        rematerialize_coordinates_group=stats_coordinate_group,
    )
    delta_values = tlx.local_load(
        tlx.local_view(delta_tiles, phase),
        relaxed=True,
        rematerialize_coordinates_group=stats_coordinate_group,
    )
    dv, dk_lhs, dk_rhs, dv_lhs, dv_rhs = _attn_bwd_opt_gqa_front(
        dv,
        q_slice,
        do_slice,
        k_buffer,
        v_operand,
        tlx.local_view(ds_buffers, cur_stage),
        lse_values,
        delta_values,
        pid_n,
        step,
        SM_SCALE,
        N,
        BLOCK_M,
        BLOCK_N,
        IS_CAUSAL and MASK_CAUSAL,
        MMA_NM,
        MMA_ND,
        K_NM_LAYOUT,
        QT_LAYOUT,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        UPDATE_DV_FIRST_HALF=not BRAID_DK_DV,
        PIN_SCORES=False,
        PIN_DP=False,
        # GQA and the MHA score-cache shapes stream score and dP bands together.
        USE_STREAM=HQ != HK or CACHE_SCORE_K,
        CACHE_SCORE_K=CACHE_SCORE_K,
        k_score_cache=k_score_cache,
        PRUNE_DIAGONAL=(IS_CAUSAL and CACHE_SCORE_K),
        SINGLE_QUERY_HEAD=IS_CAUSAL and CACHE_SCORE_K and HQ == HK and (N == 4096 or N == 16384),
        SKIP_FULL_GROUP_MASK=IS_CAUSAL and CACHE_SCORE_K and HQ == HK and (N == 1024 or N == 2048 or N == 8192),
    )
    if not BRAID_DK_DV:
        dv = _attn_bwd_opt_gqa_dv_fragmented_half(
            dv_lhs,
            dv_rhs,
            dv,
            MMA_ND,
            P_ND_LAYOUT,
            Q_OUT_LAYOUT,
            False,
        )
    if DIRECT_DK:
        dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
        dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
        dk = tl.dot(dk_lhs, dk_rhs, dk)
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    else:
        prev_stage = 1 - cur_stage
        if BRAID_DK_DV:
            dk, dv, ds0, ds1 = _attn_bwd_gqa_dkdv_braid_prefetch(
                dk_lhs,
                dk_rhs,
                dk,
                dv_lhs,
                dv_rhs,
                dv,
                tlx.local_view(ds_buffers, prev_stage),
                MMA_ND,
                P_ND_LAYOUT,
                Q_OUT_LAYOUT,
                DS_MD_LAYOUT,
            )
        if SKIP_DUMMY_DQ:
            if not BRAID_DK_DV:
                dk, unused_ds0, unused_ds1 = _attn_bwd_opt_gqa_dk_fragmented_prefetch(
                    dk_lhs,
                    dk_rhs,
                    dk,
                    tlx.local_view(ds_buffers, prev_stage),
                    MMA_ND,
                    P_ND_LAYOUT,
                    Q_OUT_LAYOUT,
                    DS_MD_LAYOUT,
                    FRAGMENT_CHAIN,
                )
        else:
            if BRAID_DK_DV:
                dq, v_operand = _attn_bwd_opt_gqa_dq_prefetched(
                    tlx.local_view(ds_buffers, prev_stage),
                    ds0,
                    ds1,
                    k_buffer,
                    k_resident_lo,
                    k_resident_mid,
                    k_resident_band6,
                    v_operand,
                    MMA_MD,
                    DS_MD_LAYOUT,
                    K_MD_LAYOUT,
                    K_NM_LAYOUT,
                    INTRINSIC_DQ=True,
                )
            else:
                dk, dq, v_operand = _attn_bwd_opt_gqa_bridge(
                    tlx.local_view(ds_buffers, prev_stage),
                    k_buffer,
                    k_resident_lo,
                    k_resident_mid,
                    k_resident_band6,
                    v_operand,
                    dk_lhs,
                    dk_rhs,
                    dk,
                    MMA_ND,
                    MMA_MD,
                    DS_MD_LAYOUT,
                    K_MD_LAYOUT,
                    P_ND_LAYOUT,
                    Q_OUT_LAYOUT,
                    K_NM_LAYOUT,
                    FRAGMENT_CHAIN,
                )
            if REDIRECT_DUMMY_DQ:
                # Keep the seeded zero atomic inside this workgroup's interval.
                previous_step = step - 1
                if IS_CAUSAL and HQ != HK and phase == 0:
                    # Commit the previous head's final tile before skipping the next head's masked prefix.
                    outer_rows: tl.constexpr = 4 * BLOCK_M
                    if outer_step % (N // outer_rows) == pid_n * (BLOCK_N // outer_rows):
                        previous_step = (outer_step // (N // outer_rows)) * (N // BLOCK_M) - 1
                dq_step = tl.maximum(previous_step, dq_step_floor)
            else:
                dq_step = step - 1
            _attn_bwd_opt_gqa_store_dq_native(
                dq,
                DQ_ACC,
                off_h_kv,
                dq_step,
                SM_SCALE,
                HQ,
                HK,
                N,
                D,
                BLOCK_M,
                MMA_MD,
                Q_BATCH_FITS_BUFFER,
                OWNER_DQ=OWNER_DQ,
                owner_tile=pid_n if OWNER_DQ else None,
            )
    if not FRAGMENT_CHAIN:
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    v_operand = tlx.require_layout(v_operand, K_NM_LAYOUT, pin=False)
    tl.debug_barrier()
    return dk, dv, v_operand


@triton.jit
def _attn_bwd_gqa_outer_step(
    dk,
    dv,
    v_operand,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    DO,
    DQ_ACC,
    Delta,
    FRAGMENT_CHAIN: tl.constexpr,
    HK: tl.constexpr,
    HQ: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    LSE,
    N: tl.constexpr,
    OUTER_M: tl.constexpr,
    Q,
    SM_SCALE: tl.constexpr,
    active_outer_blocks,
    continuous_bridge: tl.constexpr,
    delta_buffers,
    do_buffers,
    ds_buffers,
    ds_md_layout: tl.constexpr,
    first_dq_step,
    first_outer_block,
    k_buffer,
    k_md_layout: tl.constexpr,
    k_nm_layout: tl.constexpr,
    k_resident_band6,
    k_resident_lo,
    k_resident_mid,
    lse_buffers,
    mma_md: tl.constexpr,
    mma_nd: tl.constexpr,
    mma_nm: tl.constexpr,
    n_outer_blocks: tl.constexpr,
    off_h_kv,
    outer_start,
    outer_step,
    p_nd_layout: tl.constexpr,
    pid_n,
    q_batch_fits_buffer: tl.constexpr,
    q_buffers,
    q_out_layout: tl.constexpr,
    qdo_async_layout: tl.constexpr,
    qdo_slice_smem_layout: tl.constexpr,
    qt_layout: tl.constexpr,
    slice_refill: tl.constexpr,
    stats_async_layout: tl.constexpr,
    stats_slice_smem_layout: tl.constexpr,
    unroll_phases: tl.constexpr,
    SKIP_DUMMY_DQ: tl.constexpr = False,
    CACHE_SCORE_K: tl.constexpr = False,
    MASK_CAUSAL: tl.constexpr = True,
    k_score_cache=None,
    TUNED_CAUSAL_GQA: tl.constexpr = False,
    TUNED_SHORT_MHA: tl.constexpr = False,
    OWNER_DQ: tl.constexpr = False,
):
    # Unroll fully valid MHA and GQA regions after the masked diagonal.
    steady_causal_gqa: tl.constexpr = (IS_CAUSAL and HQ != HK and CACHE_SCORE_K and not MASK_CAUSAL)
    steady_unroll: tl.constexpr = (unroll_phases or steady_causal_gqa
                                   or (IS_CAUSAL and HQ == HK and CACHE_SCORE_K and not MASK_CAUSAL))
    steady_slice_refill: tl.constexpr = slice_refill or steady_causal_gqa
    outer_stage = ((outer_step - outer_start) & 1) if IS_CAUSAL and HQ != HK else (outer_step - outer_start) % 2
    # A causal MHA workgroup visits one head and never crosses a head boundary.
    if IS_CAUSAL and HQ == HK:
        group_idx = 0
        outer_block = first_outer_block + outer_step
    elif IS_CAUSAL and N >= 2048:
        # Causal GQA steps and bounds are nonnegative.
        step_unsigned = outer_step.to(tl.uint32)
        active_unsigned = active_outer_blocks.to(tl.uint32)
        group_idx = (step_unsigned // active_unsigned).to(tl.int32)
        outer_block = first_outer_block + (step_unsigned % active_unsigned).to(tl.int32)
    else:
        group_idx = outer_step // active_outer_blocks
        outer_block = first_outer_block + outer_step % active_outer_blocks
    global_outer_step = group_idx * n_outer_blocks + outer_block
    q_outer = tlx.local_view(q_buffers, outer_stage)
    do_outer = tlx.local_view(do_buffers, outer_stage)
    lse_outer = tlx.local_view(lse_buffers, outer_stage)
    delta_outer = tlx.local_view(delta_buffers, outer_stage)
    q_tiles = tlx.local_reinterpret(
        q_outer,
        tl.bfloat16,
        [4, BLOCK_M, D],
        layout=qdo_slice_smem_layout,
    )
    do_tiles = tlx.local_reinterpret(
        do_outer,
        tl.bfloat16,
        [4, BLOCK_M, D],
        layout=qdo_slice_smem_layout,
    )
    lse_tiles = tlx.local_reinterpret(
        lse_outer,
        tl.float32,
        [4, BLOCK_M],
        layout=stats_slice_smem_layout,
    )
    delta_tiles = tlx.local_reinterpret(
        delta_outer,
        tl.float32,
        [4, BLOCK_M],
        layout=stats_slice_smem_layout,
    )
    # Phase 0 publishes stage 0. Continuous bridges consume seeded/prior
    # stage 1; other GQA shapes use direct dK and drain at the boundary.
    phase0: tl.constexpr = 0
    dk, dv, v_operand = _attn_bwd_opt_gqa_phase(
        q_tiles,
        do_tiles,
        lse_tiles,
        delta_tiles,
        ds_buffers,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_operand,
        dk,
        dv,
        DQ_ACC,
        off_h_kv,
        pid_n,
        global_outer_step,
        phase0,
        first_dq_step,
        SM_SCALE,
        HQ,
        HK,
        N,
        D,
        BLOCK_M,
        BLOCK_N,
        IS_CAUSAL,
        mma_nm,
        mma_nd,
        mma_md,
        k_nm_layout,
        qt_layout,
        p_nd_layout,
        q_out_layout,
        ds_md_layout,
        k_md_layout,
        not continuous_bridge,
        continuous_bridge,
        steady_unroll,
        q_batch_fits_buffer,
        FRAGMENT_CHAIN,
        SKIP_DUMMY_DQ=SKIP_DUMMY_DQ,
        CACHE_SCORE_K=CACHE_SCORE_K,
        MASK_CAUSAL=MASK_CAUSAL,
        k_score_cache=k_score_cache,
        TUNED_CAUSAL_GQA=TUNED_CAUSAL_GQA,
        OWNER_DQ=OWNER_DQ,
    )
    if steady_slice_refill:
        _attn_bwd_gqa_issue_qdo_slice_async(
            tlx.local_view(q_tiles, phase0),
            tlx.local_view(do_tiles, phase0),
            lse_outer,
            delta_outer,
            Q,
            DO,
            LSE,
            Delta,
            off_h_kv,
            outer_step + 2,
            phase0,
            HQ,
            HK,
            N,
            D,
            q_batch_fits_buffer,
            pid_n,
            BLOCK_N,
            IS_CAUSAL,
        )

    for phase in tl.range(1, 4, loop_unroll_factor=(2 if TUNED_SHORT_MHA and N == 2048 else 3) if steady_unroll else 1):
        dk, dv, v_operand = _attn_bwd_opt_gqa_phase(
            q_tiles,
            do_tiles,
            lse_tiles,
            delta_tiles,
            ds_buffers,
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            dk,
            dv,
            DQ_ACC,
            off_h_kv,
            pid_n,
            global_outer_step,
            phase,
            first_dq_step,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
            IS_CAUSAL,
            mma_nm,
            mma_nd,
            mma_md,
            k_nm_layout,
            qt_layout,
            p_nd_layout,
            q_out_layout,
            ds_md_layout,
            k_md_layout,
            False,
            False,
            steady_unroll,
            q_batch_fits_buffer,
            FRAGMENT_CHAIN,
            CACHE_SCORE_K=CACHE_SCORE_K,
            MASK_CAUSAL=MASK_CAUSAL,
            k_score_cache=k_score_cache,
            TUNED_CAUSAL_GQA=TUNED_CAUSAL_GQA,
            OWNER_DQ=OWNER_DQ,
        )
        if steady_slice_refill:
            _attn_bwd_gqa_issue_qdo_slice_async(
                tlx.local_view(q_tiles, phase),
                tlx.local_view(do_tiles, phase),
                lse_outer,
                delta_outer,
                Q,
                DO,
                LSE,
                Delta,
                off_h_kv,
                outer_step + 2,
                phase,
                HQ,
                HK,
                N,
                D,
                q_batch_fits_buffer,
                pid_n,
                BLOCK_N,
                IS_CAUSAL,
            )

    if not steady_slice_refill:
        _attn_bwd_gqa_issue_qdo_async(
            q_outer,
            do_outer,
            lse_outer,
            delta_outer,
            Q,
            DO,
            LSE,
            Delta,
            off_h_kv,
            pid_n,
            outer_step + 2,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
            OUTER_M,
            qdo_async_layout,
            stats_async_layout,
            q_batch_fits_buffer,
            IS_CAUSAL,
        )
    if not continuous_bridge:
        # Grouped-query reuse makes this drain useful work while the next
        # Q/dO/stats refill is in flight.
        dq, v_operand = _attn_bwd_opt_gqa_dq(
            tlx.local_view(ds_buffers, 1),
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            mma_md,
            ds_md_layout,
            k_md_layout,
            k_nm_layout,
        )
        _attn_bwd_opt_gqa_store_dq_native(
            dq,
            DQ_ACC,
            off_h_kv,
            global_outer_step * 4 + 3,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            mma_md,
            q_batch_fits_buffer,
        )
    # Slice refills leave four groups in flight; full-tile refills leave two.
    # Each mode drains the previous mode's groups before the next tile reads them.
    tlx.async_load_wait_group(4 if steady_slice_refill else 2)
    tl.debug_barrier()
    return dk, dv, v_operand


# Tune the program count for the measured 256-CU MI350X configuration.
# The host launch count must equal the scheduling stride. CU placement is unspecified.
_D128_CAUSAL_FOLD_PROGRAMS = tl.constexpr(256)
_CAUSAL_SHORT_MHA_SHAPES = frozenset({(16, 16, 16, 1024, 128), (16, 16, 16, 2048, 128)})


def _is_short_causal_mha(shape, causal, split_q=1):
    return causal and split_q == 1 and shape in _CAUSAL_SHORT_MHA_SHAPES


def _d128_causal_fold_programs(shape):
    # The measured MHA2K route uses twice the persistent launch size.
    return int(_D128_CAUSAL_FOLD_PROGRAMS) * (2 if shape == (16, 16, 16, 2048, 128) else 1)


@triton.jit
def _attn_bwd_gqa_allocate_shared_buffers(BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    """Allocate the shared buffers for one optimized KV tile."""
    OUTER_M: tl.constexpr = 64
    qdo_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 0, 8],
            [0, 0, 16],
            [0, 0, 32],
            [0, 1, 0],
            [0, 0, 64],
            [0, 4, 0],
            [0, 2, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
        ],
        [OUTER_M // BLOCK_M, BLOCK_M, D],
    ))
    stats_smem_layout: tl.constexpr = (tlx.shared_linear_layout_encoding(
        offset_bases=[
            [1],
            [2],
            [4],
            [8],
            [16],
            [32],
        ],
        block_bases=[],
        alignment=16,
    ))
    ds_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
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
        [BLOCK_M, BLOCK_N],
    ))
    # Reinterpret the rank-3 K producer as the bank-rotated rank-2 dQ consumer.
    k_raw_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
            [128, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 64],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 64],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
        ],
        block_bases=[],
        alignment=16,
    )

    k_raw_buffer = tlx.local_alloc(
        (BLOCK_N, D // 8, 8),
        tl.bfloat16,
        1,
        layout=k_raw_smem_layout,
    )
    k_buffer = tlx.local_reinterpret(
        tlx.local_view(k_raw_buffer, 0),
        tl.bfloat16,
        [BLOCK_N, D],
        layout=k_smem_layout,
    )
    q_buffers = tlx.local_alloc(
        (OUTER_M // BLOCK_M, BLOCK_M, D),
        tl.bfloat16,
        2,
        layout=qdo_smem_layout,
    )
    do_buffers = tlx.local_alloc(
        (OUTER_M // BLOCK_M, BLOCK_M, D),
        tl.bfloat16,
        2,
        layout=qdo_smem_layout,
    )
    lse_buffers = tlx.local_alloc(
        (OUTER_M, ),
        tl.float32,
        2,
        layout=stats_smem_layout,
    )
    delta_buffers = tlx.local_alloc(
        (OUTER_M, ),
        tl.float32,
        2,
        layout=stats_smem_layout,
    )
    ds_buffers = tlx.local_alloc(
        (BLOCK_M, BLOCK_N),
        tl.bfloat16,
        2,
        layout=ds_smem_layout,
    )

    return (k_raw_buffer, k_buffer, q_buffers, do_buffers, lse_buffers, delta_buffers, ds_buffers)


@triton.jit
def _attn_bwd_dkdv_dq_d128_gqa_optimized_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BATCH: tl.constexpr = 1,
    SPLIT_Q: tl.constexpr = 1,
    owner_coordinates=None,
    shared_buffers=None,
    PIN_V_COORDINATES: tl.constexpr = False,
    DQ_TAIL_ACC=None,
):
    """Four-wave outer64 causal/full GQA backward bridge."""
    tl.static_assert(D == 128)
    tl.static_assert(BLOCK_M == 16)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(N % 256 == 0)
    tl.static_assert(HQ % HK == 0)
    TUNED_SHORT_MHA: tl.constexpr = IS_CAUSAL and BATCH == 16 and HQ == 16 and HK == 16 and (N == 1024 or N
                                                                                             == 2048) and SPLIT_Q == 1
    OWNER_DQ: tl.constexpr = owner_coordinates is not None and TUNED_SHORT_MHA and N == 1024
    TUNED_CAUSAL_GQA: tl.constexpr = (IS_CAUSAL and HQ == 64 and HK == 8 and SPLIT_Q == 4
                                      and ((BATCH == 16 and N == 8192) or (BATCH == 15 and N == 16384)))

    HEAD_FIRST_PARTITIONS: tl.constexpr = (IS_CAUSAL and HQ == 64 and HK == 8 and SPLIT_Q == 4 and
                                           ((BATCH == 16 and (N == 2048 or N == 8192)) or (BATCH == 15 and N == 16384)))
    if owner_coordinates is None:
        # Decode the KV head from the causal head-partition grid.
        off_h_kv = (tl.program_id(0) % HK if HEAD_FIRST_PARTITIONS else
                    (tl.program_id(0) // SPLIT_Q if IS_CAUSAL else tl.program_id(0)))
        pid_n = tl.program_id(1)
        if SPLIT_Q == 1:
            off_z = tl.program_id(2)
            split_id = 0
        else:
            off_z = tl.program_id(2) if IS_CAUSAL else tl.program_id(2) % BATCH
            split_id = (tl.program_id(0) // HK if HEAD_FIRST_PARTITIONS else
                        (tl.program_id(0) % SPLIT_Q if IS_CAUSAL else tl.program_id(2) // BATCH))
        # Reverse the measured MHA4K batch order within the existing grid.
        if IS_CAUSAL and BATCH == 16 and HQ == 16 and HK == 16 and SPLIT_Q == 1 and N == 4096:
            off_z = BATCH - 1 - tl.program_id(2)
    else:
        off_h_kv, pid_n, off_z, split_id = owner_coordinates
    OUTER_M: tl.constexpr = 64
    n_outer_blocks: tl.constexpr = N // OUTER_M
    first_outer_block = pid_n * (BLOCK_N // OUTER_M) if IS_CAUSAL else 0
    active_outer_blocks = n_outer_blocks - first_outer_block
    total_outer_steps = (HQ // HK) * active_outer_blocks
    tl.static_assert(SPLIT_Q >= 1 and SPLIT_Q <= (HQ // HK) * (N // OUTER_M))
    tl.static_assert(not IS_CAUSAL or (HQ // HK) % SPLIT_Q == 0)
    if SPLIT_Q == 1:
        outer_start = 0
        outer_end = total_outer_steps
    else:
        # The products can exceed i32 even when each interval fits. Widen
        # before multiplication, then keep the loop coordinates in i32.
        outer_start = (total_outer_steps * split_id.to(tl.int64) // SPLIT_Q).to(tl.int32)
        outer_end = (total_outer_steps * (split_id.to(tl.int64) + 1) // SPLIT_Q).to(tl.int32)
    if IS_CAUSAL:
        first_absolute_outer = ((outer_start // active_outer_blocks) * n_outer_blocks + first_outer_block +
                                outer_start % active_outer_blocks)
        first_dq_step = first_absolute_outer * (OUTER_M // BLOCK_M)
    else:
        first_dq_step = outer_start * (OUTER_M // BLOCK_M)

    # AMD buffer instructions use signed 32-bit byte offsets. Rebase every
    # global tensor to this program's batch with 64-bit pointer arithmetic;
    # individual Q and KV tiles are rebased again below so large head counts
    # cannot push a valid access past the 2-GiB buffer-offset boundary.
    q_batch_base = off_z.to(tl.int64) * HQ * N * D
    kv_batch_base = off_z.to(tl.int64) * HK * N * D
    stats_batch_base = off_z.to(tl.int64) * HQ * N
    Q = Q + q_batch_base
    DO = DO + q_batch_base
    if BATCH == 16 and HQ == 16 and HK == 16 and N == 16384 and SPLIT_Q == 1:
        if IS_CAUSAL:
            # Late KV tiles write only to the separate final-query-quarter buffer.
            # All buffer byte offsets remain below 2 GiB for this shape.
            tl.static_assert(BATCH * HQ * N * D * 5 // 4 < (1 << 30))
            batch_head = off_z * HQ + off_h_kv
            tl.static_assert(DQ_TAIL_ACC is not None)
            if pid_n >= (N // BLOCK_N) * 3 // 4:
                DQ_ACC = DQ_TAIL_ACC - (batch_head + 1) * (N * 3 // 4) * D
        else:
            dq_plane = (pid_n // (N // BLOCK_N // 2)).to(tl.int64)
            DQ_ACC = DQ_ACC + dq_plane * BATCH * HQ * N * D
    DQ_ACC = DQ_ACC + q_batch_base
    LSE = LSE + stats_batch_base
    Delta = Delta + stats_batch_base

    # Buffer offsets are signed 32-bit byte offsets. Preserve the original
    # batch-relative address schedule whenever a complete Q or KV batch fits;
    # exceptionally large head counts use per-tile 64-bit pointer rebasing.
    max_bf16_buffer_elements: tl.constexpr = (1 << 30) - 1
    # Measured noncausal MHA and short causal MHA load V before Q/dO.
    # Noncausal 8K retains the measured original order.
    EARLY_V: tl.constexpr = (TUNED_SHORT_MHA or (HQ == HK and not IS_CAUSAL and SPLIT_Q == 1 and
                                                 (N == 1024 or N == 2048 or N == 4096 or N == 16384)))
    buffer_base_alignment_bytes: tl.constexpr = 16
    q_batch_fits_buffer: tl.constexpr = HQ * N * D <= max_bf16_buffer_elements
    kv_batch_fits_buffer: tl.constexpr = HK * N * D <= max_bf16_buffer_elements

    # Native score/dP, persistent dK/dV, and delayed-dQ ownerships.
    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_md: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    k_nm_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_nd_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=8)
    q_out_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=8)
    ds_md_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_md, k_width=8)
    k_md_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_md, k_width=8)

    # Inverse producer layouts for one 64-row Q/dO outer tile and K tile.
    qdo_async_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2),
        ),
        stride=(
            (8, 16, 32, 128, 64, 512, 256, 1024),
            (1, 2, 4, 2048, 4096),
        ),
    )
    stats_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), ()),
        stride=((1, 0), ()),
    )
    # Native ownership after inverse-rotating the persistent dK/dV MFMA
    # accumulators.  Store from this layout directly: converting back to the
    # async-load layout lowers through a full LDS write/read transpose.
    kv_native_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (128, 256, 512, 1024, 8192, 4, 2048, 4096),
            (1, 2, 8, 16, 32, 64, 16384),
        ),
    )

    qdo_slice_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [1, 0],
            [0, 64],
            [4, 0],
            [2, 0],
            [8, 0],
        ],
        [BLOCK_M, D],
    ))
    stats_slice_smem_layout: tl.constexpr = (tlx.shared_linear_layout_encoding(
        offset_bases=[[1], [2], [4], [8]],
        block_bases=[],
        alignment=16,
    ))
    k_raw_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (8, 8, 2)),
        stride=((8, 512), (1, 2048, 16384)),
    )

    if shared_buffers is None:
        shared_buffers = _attn_bwd_gqa_allocate_shared_buffers(BLOCK_M, BLOCK_N, D)
    k_raw_buffer, k_buffer, q_buffers, do_buffers, lse_buffers, delta_buffers, ds_buffers = shared_buffers

    # K direct-to-LDS group.
    raw_n = tl.arange(0, BLOCK_N)
    raw_dg = tl.arange(0, D // 8)
    raw_v = tl.arange(0, 8)
    k_phys = raw_n[:, None, None] * D + raw_dg[None, :, None] * 8
    k_d_base = ((k_phys & 0x8) | (((k_phys >> 9) & 0x3) << 4) | ((((k_phys >> 4) ^ (k_phys >> 8)) & 0x1) << 6))
    k_n = (((k_phys >> 5) & 0x7) | (((k_phys >> 8) & 0x1) << 3) | (((k_phys >> 11) & 0xf) << 4))
    if kv_batch_fits_buffer:
        K = K + kv_batch_base
        V = V + kv_batch_base
        if SPLIT_Q == 1:
            DK = DK + kv_batch_base
            DV = DV + kv_batch_base
        kv_offset_base = off_h_kv * N * D
        kv_tile_n = pid_n * BLOCK_N
    else:
        kv_program_base = kv_batch_base + (off_h_kv.to(tl.int64) * N + pid_n.to(tl.int64) * BLOCK_N) * D
        # The tile offsets are aligned by D=128 elements. Preserve a concrete
        # byte-alignment proof so direct-to-LDS vectorization remains legal.
        K = tl.multiple_of(K + kv_program_base, buffer_base_alignment_bytes)
        V = tl.multiple_of(V + kv_program_base, buffer_base_alignment_bytes)
        if SPLIT_Q == 1:
            DK = tl.multiple_of(DK + kv_program_base, buffer_base_alignment_bytes)
            DV = tl.multiple_of(DV + kv_program_base, buffer_base_alignment_bytes)
        kv_offset_base = 0
        kv_tile_n = 0
    k_offsets = kv_offset_base + (kv_tile_n + k_n) * D + k_d_base + raw_v[None, None, :]
    k_offsets = tl.multiple_of(k_offsets, [1, 1, 8])
    k_offsets = tl.max_contiguous(k_offsets, [1, 1, 8])
    k_offsets = tlx.require_layout(k_offsets.to(tl.int32), k_raw_async_layout, pin=False)
    k_token = tlx.buffer_load_to_local(tlx.local_view(k_raw_buffer, 0), K, k_offsets)
    tlx.async_load_commit_group([k_token])

    if EARLY_V:
        if PIN_V_COORDINATES:
            # Pin narrow V coordinates to avoid a 128-KiB integer layout conversion.
            offs_n = kv_tile_n + tlx.rematerialized_range(0, BLOCK_N, 80, placement=pid_n)
            offs_d = tlx.rematerialized_range(0, D, 81, placement=pid_n)
            offs_n = tlx.require_layout(offs_n, tlx.slice_layout(k_nm_layout, 1), pin=True)
            offs_d = tlx.require_layout(offs_d, tlx.slice_layout(k_nm_layout, 0), pin=True)
        else:
            offs_n = kv_tile_n + tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, D)
        v_offsets = kv_offset_base + offs_n[:, None] * D + offs_d[None, :]
        v_offsets = tlx.require_layout(v_offsets.to(tl.int32), k_nm_layout, pin=False)
        v_operand = tlx.buffer_load(V, v_offsets)
        v_operand = tlx.require_layout(v_operand, k_nm_layout, pin=False)

    _attn_bwd_gqa_issue_qdo_async(
        tlx.local_view(q_buffers, 0),
        tlx.local_view(do_buffers, 0),
        tlx.local_view(lse_buffers, 0),
        tlx.local_view(delta_buffers, 0),
        Q,
        DO,
        LSE,
        Delta,
        off_h_kv,
        pid_n,
        outer_start,
        HQ,
        HK,
        N,
        D,
        BLOCK_M,
        BLOCK_N,
        OUTER_M,
        qdo_async_layout,
        stats_async_layout,
        q_batch_fits_buffer,
        IS_CAUSAL,
    )
    _attn_bwd_gqa_issue_qdo_async(
        tlx.local_view(q_buffers, 1),
        tlx.local_view(do_buffers, 1),
        tlx.local_view(lse_buffers, 1),
        tlx.local_view(delta_buffers, 1),
        Q,
        DO,
        LSE,
        Delta,
        off_h_kv,
        pid_n,
        outer_start + 1,
        HQ,
        HK,
        N,
        D,
        BLOCK_M,
        BLOCK_N,
        OUTER_M,
        qdo_async_layout,
        stats_async_layout,
        q_batch_fits_buffer,
        IS_CAUSAL,
    )
    initial_wait = tlx.async_load_wait_group(2)
    tl.debug_barrier()

    if not EARLY_V:
        if PIN_V_COORDINATES:
            # Pin narrow V coordinates to avoid a 128-KiB integer layout conversion.
            offs_n = kv_tile_n + tlx.rematerialized_range(0, BLOCK_N, 82, placement=pid_n)
            offs_d = tlx.rematerialized_range(0, D, 83, placement=pid_n)
            offs_n = tlx.require_layout(offs_n, tlx.slice_layout(k_nm_layout, 1), pin=True)
            offs_d = tlx.require_layout(offs_d, tlx.slice_layout(k_nm_layout, 0), pin=True)
        else:
            offs_n = kv_tile_n + tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, D)
        v_offsets = kv_offset_base + offs_n[:, None] * D + offs_d[None, :]
        v_offsets = tlx.require_layout(v_offsets.to(tl.int32), k_nm_layout, pin=False)
        v_operand = tlx.buffer_load(V, v_offsets)
        v_operand = tlx.require_layout(v_operand, k_nm_layout, pin=False)
    k_resident_lo = tlx.local_load(
        tlx.local_slice(k_buffer, [0, 0], [128, D]),
        token=initial_wait,
        layout=k_md_layout,
        relaxed=True,
    )
    if TUNED_SHORT_MHA and N == 1024:
        k_resident_mid = None
    else:
        k_resident_mid = tlx.local_load(
            tlx.local_slice(k_buffer, [128, 0], [64, D]),
            token=initial_wait,
            layout=k_md_layout,
            relaxed=True,
        )
    k_resident_band6 = tlx.local_load(
        # Causal GQA and selected MHA shapes load the last K band from LDS.
        tlx.local_slice(k_buffer, [192, 0],
                        [32 if IS_CAUSAL and (HQ != HK or N == 2048 or
                                              (N <= 1024 and not TUNED_SHORT_MHA)) else 64, D]),
        token=initial_wait,
        layout=k_md_layout,
        relaxed=True,
    )
    # Native unpinned dK inputs make the full BM16 GQA specialization faster
    # than the BM32 route on the measured 8K/16K shapes.
    GQA_LONG_BM16: tl.constexpr = (HQ == 64 and HK == 8 and (SPLIT_Q == 1 or IS_CAUSAL)
                                   and ((BATCH == 16 and N == 8192) or (BATCH == 15 and N == 16384)))
    CACHE_SCORE_K: tl.constexpr = (BATCH == 16 and HQ == 16 and HK == 16 and
                                   (N == 1024 or N == 2048 or N == 4096 or N == 8192 or N == 16384) and D == 128
                                   and BLOCK_M == 16 and BLOCK_N == 256 and (SPLIT_Q == 1 or IS_CAUSAL) or
                                   (BATCH == 16 and HQ == 64 and HK == 8 and (N == 1024 or N == 2048 or N == 4096)
                                    and D == 128 and BLOCK_M == 16 and BLOCK_N == 256 and (SPLIT_Q == 1 or IS_CAUSAL))
                                   or (GQA_LONG_BM16 and D == 128 and BLOCK_M == 16 and BLOCK_N == 256))
    if CACHE_SCORE_K:
        k_score_cache = tlx.local_load(
            tlx.local_slice(k_buffer, [0, 0], [64, D]),
            token=initial_wait,
            layout=k_nm_layout,
            relaxed=True,
        )
    else:
        k_score_cache = None
    # Chain dK fragments and skip the initial zero-dQ bridge for MHA and selected GQA partitions.
    # Each owned interval is nonempty.
    FRAGMENT_CHAIN: tl.constexpr = (HQ == HK or (N <= 4096 and (SPLIT_Q == 1 or IS_CAUSAL)) or GQA_LONG_BM16)
    PEEL_ZERO_DQ_SEED: tl.constexpr = (HQ == HK or (N <= 4096 and (SPLIT_Q == 1 or IS_CAUSAL)) or GQA_LONG_BM16)
    if FRAGMENT_CHAIN:
        dk = (
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
        )
    else:
        dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    # Carry delayed dQ across outer/head boundaries within each complete-head partition.
    # Use this bridge for MHA, short unsplit GQA, causal short GQA, and measured long GQA.
    # Other GQA shapes drain each outer tile.
    continuous_gqa: tl.constexpr = HQ != HK and (N <= 4096 or GQA_LONG_BM16) and (SPLIT_Q == 1 or IS_CAUSAL)
    continuous_bridge: tl.constexpr = HQ == HK or continuous_gqa
    unroll_phases: tl.constexpr = not IS_CAUSAL and (continuous_gqa or HQ == HK)
    # Each unrolled phase frees its consumed Q/dO slice at the existing CTA
    # barrier. Refill that slice while later phases compute; phase3 alone
    # refills the full64-row statistics used by all four phases.
    slice_refill: tl.constexpr = unroll_phases
    if continuous_bridge:
        # Seed delayed dQ so phase 0 can use the steady bridge. The dummy
        # zero dQ is redirected to the first tile and leaves it unchanged.
        tlx.local_store(
            tlx.local_view(ds_buffers, 1),
            tl.zeros((BLOCK_M, BLOCK_N), tl.bfloat16),
        )
        tl.debug_barrier()

    # Continuous bridges carry delayed dQ across outer64 and query-head boundaries.
    # Other GQA shapes drain each outer tile to overlap the next Q/dO refill.
    if PEEL_ZERO_DQ_SEED:
        # Skip only the initial known-zero delayed dQ, once per owned
        # interval. Later query-head boundaries commit real previous-head dQ.
        outer_step = outer_start
        dk, dv, v_operand = _attn_bwd_gqa_outer_step(
            dk,
            dv,
            v_operand,
            BLOCK_M,
            BLOCK_N,
            D,
            DO,
            DQ_ACC,
            Delta,
            FRAGMENT_CHAIN,
            HK,
            HQ,
            IS_CAUSAL,
            LSE,
            N,
            OUTER_M,
            Q,
            SM_SCALE,
            active_outer_blocks,
            continuous_bridge,
            delta_buffers,
            do_buffers,
            ds_buffers,
            ds_md_layout,
            first_dq_step,
            first_outer_block,
            k_buffer,
            k_md_layout,
            k_nm_layout,
            k_resident_band6,
            k_resident_lo,
            k_resident_mid,
            lse_buffers,
            mma_md,
            mma_nd,
            mma_nm,
            n_outer_blocks,
            off_h_kv,
            outer_start,
            outer_step,
            p_nd_layout,
            pid_n,
            q_batch_fits_buffer,
            q_buffers,
            q_out_layout,
            qdo_async_layout,
            qdo_slice_smem_layout,
            qt_layout,
            slice_refill,
            stats_async_layout,
            stats_slice_smem_layout,
            unroll_phases,
            SKIP_DUMMY_DQ=True,
            CACHE_SCORE_K=CACHE_SCORE_K,
            k_score_cache=k_score_cache,
            TUNED_CAUSAL_GQA=TUNED_CAUSAL_GQA,
            TUNED_SHORT_MHA=TUNED_SHORT_MHA,
            OWNER_DQ=OWNER_DQ,
        )
        # Only the first 256 query rows of each head intersect this key tile's diagonal.
        # The second region omits mask coordinates and the runtime diagonal branch.
        # Causal MHA owns one head. Remove its redundant loop to avoid spills when unrolling phases.
        head_begin = outer_start // active_outer_blocks if IS_CAUSAL and HQ != HK else 0
        head_end = tl.cdiv(outer_end, active_outer_blocks) if IS_CAUSAL and HQ != HK else 1
        head_loop_start = 0 if TUNED_CAUSAL_GQA else head_begin
        head_loop_end = (HQ // HK) // SPLIT_Q if TUNED_CAUSAL_GQA else head_end
        for head_index in tl.range(head_loop_start, head_loop_end, loop_unroll_factor=2 if TUNED_CAUSAL_GQA else 1):
            head_interval = split_id * ((HQ // HK) // SPLIT_Q) + head_index if TUNED_CAUSAL_GQA else head_index
            for region in tl.static_range(2 if IS_CAUSAL else 1):
                if IS_CAUSAL:
                    head_start = head_interval * active_outer_blocks
                    if region == 0:
                        region_start = tl.maximum(head_start, outer_start + 1)
                        region_end = tl.minimum(head_start + BLOCK_N // OUTER_M, outer_end)
                    else:
                        region_start = tl.maximum(head_start + BLOCK_N // OUTER_M, outer_start + 1)
                        region_end = tl.minimum(head_start + active_outer_blocks, outer_end)
                else:
                    region_start = outer_start + 1
                    region_end = outer_end
                for outer_step in tl.range(region_start, region_end, loop_unroll_factor=1):
                    dk, dv, v_operand = _attn_bwd_gqa_outer_step(
                        dk,
                        dv,
                        v_operand,
                        BLOCK_M,
                        BLOCK_N,
                        D,
                        DO,
                        DQ_ACC,
                        Delta,
                        FRAGMENT_CHAIN,
                        HK,
                        HQ,
                        IS_CAUSAL,
                        LSE,
                        N,
                        OUTER_M,
                        Q,
                        SM_SCALE,
                        active_outer_blocks,
                        continuous_bridge,
                        delta_buffers,
                        do_buffers,
                        ds_buffers,
                        ds_md_layout,
                        first_dq_step,
                        first_outer_block,
                        k_buffer,
                        k_md_layout,
                        k_nm_layout,
                        k_resident_band6,
                        k_resident_lo,
                        k_resident_mid,
                        lse_buffers,
                        mma_md,
                        mma_nd,
                        mma_nm,
                        n_outer_blocks,
                        off_h_kv,
                        outer_start,
                        outer_step,
                        p_nd_layout,
                        pid_n,
                        q_batch_fits_buffer,
                        q_buffers,
                        q_out_layout,
                        qdo_async_layout,
                        qdo_slice_smem_layout,
                        qt_layout,
                        slice_refill,
                        stats_async_layout,
                        stats_slice_smem_layout,
                        unroll_phases,
                        SKIP_DUMMY_DQ=False,
                        CACHE_SCORE_K=CACHE_SCORE_K,
                        MASK_CAUSAL=region == 0,
                        k_score_cache=k_score_cache,
                        TUNED_CAUSAL_GQA=TUNED_CAUSAL_GQA,
                        TUNED_SHORT_MHA=TUNED_SHORT_MHA,
                        OWNER_DQ=OWNER_DQ,
                    )
    else:
        for outer_step in tl.range(outer_start, outer_end, loop_unroll_factor=1):
            dk, dv, v_operand = _attn_bwd_gqa_outer_step(
                dk,
                dv,
                v_operand,
                BLOCK_M,
                BLOCK_N,
                D,
                DO,
                DQ_ACC,
                Delta,
                FRAGMENT_CHAIN,
                HK,
                HQ,
                IS_CAUSAL,
                LSE,
                N,
                OUTER_M,
                Q,
                SM_SCALE,
                active_outer_blocks,
                continuous_bridge,
                delta_buffers,
                do_buffers,
                ds_buffers,
                ds_md_layout,
                first_dq_step,
                first_outer_block,
                k_buffer,
                k_md_layout,
                k_nm_layout,
                k_resident_band6,
                k_resident_lo,
                k_resident_mid,
                lse_buffers,
                mma_md,
                mma_nd,
                mma_nm,
                n_outer_blocks,
                off_h_kv,
                outer_start,
                outer_step,
                p_nd_layout,
                pid_n,
                q_batch_fits_buffer,
                q_buffers,
                q_out_layout,
                qdo_async_layout,
                qdo_slice_smem_layout,
                qt_layout,
                slice_refill,
                stats_async_layout,
                stats_slice_smem_layout,
                unroll_phases,
                SKIP_DUMMY_DQ=False,
                CACHE_SCORE_K=CACHE_SCORE_K,
                k_score_cache=k_score_cache,
                TUNED_CAUSAL_GQA=TUNED_CAUSAL_GQA,
                TUNED_SHORT_MHA=TUNED_SHORT_MHA,
                OWNER_DQ=OWNER_DQ,
            )

    if continuous_bridge:
        # Only the final dS in this workgroup interval has no following dK.
        # Re-anchor this standalone drain after the causal outer loop; 21 is
        # only a local equivalence tag shared by its LDS loads.
        dq, v_operand = _attn_bwd_opt_gqa_dq(
            tlx.local_view(ds_buffers, 1),
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            mma_md,
            ds_md_layout,
            k_md_layout,
            k_nm_layout,
            21 if IS_CAUSAL else None,
        )
        if IS_CAUSAL:
            last_outer = outer_end - 1
            last_absolute_outer = ((last_outer // active_outer_blocks) * n_outer_blocks + first_outer_block +
                                   last_outer % active_outer_blocks)
            last_dq_step = (last_absolute_outer + 1) * (OUTER_M // BLOCK_M) - 1
        else:
            last_dq_step = outer_end * (OUTER_M // BLOCK_M) - 1
        _attn_bwd_opt_gqa_store_dq_native(
            dq,
            DQ_ACC,
            off_h_kv,
            last_dq_step,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            mma_md,
            q_batch_fits_buffer,
            OWNER_DQ=OWNER_DQ,
            owner_tile=pid_n if OWNER_DQ else None,
        )
    tlx.async_load_wait_group(0)

    if FRAGMENT_CHAIN:
        # Every native accumulator reaches only its next scheduled MFMA or
        # this final all-FP32 commit; no concatenate/extract fanout in loop.
        c00, c10, c01, c11, c02, c12, c03, c13 = tlx.amd_mfma_commit(dk)
        row0 = tl.cat(tl.cat(c00, c01, dim=1), tl.cat(c02, c03, dim=1), dim=1)
        row1 = tl.cat(tl.cat(c10, c11, dim=1), tl.cat(c12, c13, dim=1), dim=1)
        dk = tlx.require_layout(tl.cat(row0, row1, dim=0), mma_nd, pin=False)

    # Store the unique dK/dV tile after every query head in the group has
    # contributed.
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    dk = tl.reshape(dk, (2, 2, 2, 2, 16, D))
    dk = tl.permute(dk, (0, 3, 1, 2, 4, 5))
    dk = tl.reshape(dk, (BLOCK_N, D))
    dk = tlx.require_layout(dk, kv_native_layout, pin=False)
    dk = dk * SM_SCALE
    store_n = kv_tile_n + tlx.rematerialized_range(0, BLOCK_N, 30)
    store_d = tlx.rematerialized_range(0, D, 31)
    key_offsets = kv_offset_base + store_n[:, None] * D + store_d[None, :]
    key_offsets = tlx.require_layout(key_offsets.to(tl.int32), kv_native_layout, pin=False)
    # Causal MHA1K converts data within each wave for stores of 16 bytes.
    # Other selected MHA shapes stage stores through the unused Q/dO buffers.
    WAVE_KV_STORE: tl.constexpr = TUNED_SHORT_MHA and N == 1024
    STAGE_KV_STORE: tl.constexpr = (CACHE_SCORE_K and HQ == HK and (N <= 8192 or (IS_CAUSAL and N == 16384))
                                    and not WAVE_KV_STORE)
    if WAVE_KV_STORE:
        _attn_bwd_store_kv_wave(dk.to(tl.bfloat16), DK, kv_offset_base + kv_tile_n * D)
    elif STAGE_KV_STORE:
        _attn_bwd_store_kv_staged(dk.to(tl.bfloat16), DK, kv_offset_base + kv_tile_n * D, q_buffers, do_buffers)
    elif SPLIT_Q == 1:
        tlx.buffer_store(dk.to(tl.bfloat16), DK, key_offsets)
    else:
        # FP32 partials have half the buffer-addressable element range of
        # BF16 inputs. Rebase every output tile independently in 64 bits.
        partial_base = (((split_id.to(tl.int64) * BATCH + off_z) * HK + off_h_kv) * N + pid_n * BLOCK_N) * D
        DK = DK + partial_base
        DV = DV + partial_base
        key_offsets = tlx.require_layout(
            (tlx.rematerialized_range(0, BLOCK_N, 32)[:, None] * D + store_d[None, :]).to(tl.int32),
            kv_native_layout,
            pin=False,
        )
        # Causal GQA2K partitions convert values within each wave for wider stores.
        # Other short BF16 partitions use the unused Q/dO buffers.
        if IS_CAUSAL and BATCH == 16 and HQ == 64 and HK == 8 and N == 2048 and SPLIT_Q == 4 and DK.dtype.element_ty == tl.bfloat16:
            _attn_bwd_store_kv_wave(dk.to(tl.bfloat16), DK, 0)
        elif (N == 2048 or N == 4096) and DK.dtype.element_ty == tl.bfloat16:
            _attn_bwd_store_kv_staged(dk.to(tl.bfloat16), DK, 0, q_buffers, do_buffers)
        else:
            tlx.buffer_store(dk.to(DK.dtype.element_ty), DK, key_offsets)

    # dK is dead before constructing the dV view, so its temporary registers
    # are available to the dV epilogue.
    dv = tl.reshape(dv, (2, 2, 2, 2, 16, D))
    dv = tl.permute(dv, (0, 3, 1, 2, 4, 5))
    dv = tl.reshape(dv, (BLOCK_N, D))
    dv = tlx.require_layout(dv, kv_native_layout, pin=False)
    if WAVE_KV_STORE:
        _attn_bwd_store_kv_wave(dv.to(tl.bfloat16), DV, kv_offset_base + kv_tile_n * D)
    elif STAGE_KV_STORE:
        _attn_bwd_store_kv_staged(dv.to(tl.bfloat16), DV, kv_offset_base + kv_tile_n * D, q_buffers, do_buffers)
    elif SPLIT_Q == 1:
        tlx.buffer_store(dv.to(tl.bfloat16), DV, key_offsets)
    else:
        if IS_CAUSAL and BATCH == 16 and HQ == 64 and HK == 8 and N == 2048 and SPLIT_Q == 4 and DV.dtype.element_ty == tl.bfloat16:
            _attn_bwd_store_kv_wave(dv.to(tl.bfloat16), DV, 0)
        elif (N == 2048 or N == 4096) and DV.dtype.element_ty == tl.bfloat16:
            _attn_bwd_store_kv_staged(dv.to(tl.bfloat16), DV, 0, q_buffers, do_buffers)
        else:
            tlx.buffer_store(dv.to(DV.dtype.element_ty), DV, key_offsets)


@triton.jit
def _attn_bwd_dkdv_dq_d128_gqa_folded_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BATCH: tl.constexpr = 1,
    SPLIT_Q: tl.constexpr = 1,
    FOLD_PROGRAMS: tl.constexpr = _D128_CAUSAL_FOLD_PROGRAMS,
    FUSE_DQ_CONVERT: tl.constexpr = False,
):
    """Process causal KV tiles in balanced pairs with shared buffers."""
    tl.static_assert(IS_CAUSAL)
    tl.static_assert(SPLIT_Q >= 1)
    tl.static_assert(HQ % HK == 0 and (HQ // HK) % SPLIT_Q == 0)
    shared_buffers = _attn_bwd_gqa_allocate_shared_buffers(BLOCK_M, BLOCK_N, D)
    tiles: tl.constexpr = N // BLOCK_N
    pairs: tl.constexpr = tl.cdiv(tiles, 2)
    owners: tl.constexpr = BATCH * HK * SPLIT_Q
    OWNER_LOOP: tl.constexpr = BATCH == 16 and HQ == 16 and HK == 16 and N == 1024 and SPLIT_Q == 1
    if OWNER_LOOP:
        tl.static_assert(owners == FOLD_PROGRAMS)
        owner = tl.program_id(0)
        split_id = owner % SPLIT_Q
        off_h_kv = owner // SPLIT_Q % HK
        off_z = owner // (SPLIT_Q * HK)
    for task in tl.range(0 if OWNER_LOOP else tl.program_id(0), pairs if OWNER_LOOP else owners * pairs,
                         1 if OWNER_LOOP else FOLD_PROGRAMS, loop_unroll_factor=1):
        pair_id = task if OWNER_LOOP else task % pairs
        if not OWNER_LOOP:
            owner = task // pairs
            split_id = owner % SPLIT_Q
            off_h_kv = owner // SPLIT_Q % HK
            off_z = owner // (SPLIT_Q * HK)
        for member in tl.range(0, 2, loop_unroll_factor=1):
            pid_n = tl.where(member == 0, pair_id, tiles - 1 - pair_id)
            if member == 0 or pid_n != pair_id:
                _attn_bwd_dkdv_dq_d128_gqa_optimized_kernel(
                    Q,
                    K,
                    V,
                    DO,
                    LSE,
                    Delta,
                    DQ_ACC,
                    DK,
                    DV,
                    SM_SCALE,
                    IS_CAUSAL,
                    HQ,
                    HK,
                    N,
                    D,
                    BLOCK_M,
                    BLOCK_N,
                    BATCH,
                    SPLIT_Q,
                    owner_coordinates=(off_h_kv, pid_n, off_z, split_id),
                    shared_buffers=shared_buffers,
                    PIN_V_COORDINATES=True,
                )
                # Complete all shared reads before the next tile overwrites these buffers.
                tl.debug_barrier()

    if FUSE_DQ_CONVERT:
        tl.static_assert(OWNER_LOOP)
        # Native and logical storage use the same 16-row intervals.
        # Use the standalone converter's measured 128-row tile.
        for convert_tile in range(N // 128):
            _attn_bwd_dq_native_optimized_convert_impl(DQ_ACC, DQ_ACC, N, D, 128,
                                                       owner_coordinates=(convert_tile, owner), INPLACE=True,
                                                       OPAQUE_COORDINATES=True)


@triton.jit
def _attn_bwd_store_kv_wave(x, PTR, base):
    """Store eight BF16 values per lane after a conversion within each wave."""
    tl.static_assert(x.shape[0] == 256 and x.shape[1] == 128)
    # Exchange the lane and register bits for column offsets 4 and 8.
    # Keep every value in its source wave.
    store_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2, 2)),
        stride=((128, 256, 512, 1024, 8192, 8, 2048, 4096), (1, 2, 4, 16, 32, 64, 16384)),
    )
    x = tlx.require_layout(x, store_layout, pin=False)
    rows = tl.arange(0, 256)
    cols = tl.arange(0, 128)
    offsets = tlx.require_layout((rows[:, None] * 128 + cols[None, :]).to(tl.int32), store_layout, pin=False)
    tlx.buffer_store(x, PTR + base, offsets)


@triton.jit
def _attn_bwd_store_kv_staged(x, PTR, base, q_buffers, do_buffers):
    """Store a native 256x128 BF16 tile through the dead Q/dO stages as 256x32 row chunks.

    Each 32-column chunk is register-local in the native layout. Writing K's
    LDS instead would make every K read in the main loop non-invariant.
    """
    stage_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [128, 0]],
        [256, 32],
    )
    chunk_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2),
        ),
        stride=(
            (8, 16, 32, 64, 128, 256, 512, 1024),
            (1, 2, 4, 2048, 4096),
        ),
    )
    x = tl.permute(tl.reshape(x, (256, 2, 2, 32)), (0, 3, 1, 2))
    a, b = tl.split(x)
    x0, x2 = tl.split(a)
    x1, x3 = tl.split(b)
    v0 = tlx.local_reinterpret(tlx.local_view(q_buffers, 0), tl.bfloat16, [256, 32], layout=stage_layout)
    v1 = tlx.local_reinterpret(tlx.local_view(q_buffers, 1), tl.bfloat16, [256, 32], layout=stage_layout)
    v2 = tlx.local_reinterpret(tlx.local_view(do_buffers, 0), tl.bfloat16, [256, 32], layout=stage_layout)
    v3 = tlx.local_reinterpret(tlx.local_view(do_buffers, 1), tl.bfloat16, [256, 32], layout=stage_layout)
    tl.debug_barrier()
    tlx.local_store(v0, x0)
    tlx.local_store(v1, x1)
    tlx.local_store(v2, x2)
    tlx.local_store(v3, x3)
    tl.debug_barrier()
    rows = tl.arange(0, 256)
    cols = tl.arange(0, 32)
    offs = tlx.require_layout((base + rows[:, None] * 128 + cols[None, :]).to(tl.int32), chunk_layout, pin=False)
    tlx.buffer_store(tlx.local_load(v0, layout=chunk_layout), PTR, offs)
    tlx.buffer_store(tlx.local_load(v1, layout=chunk_layout), PTR, offs + 32)
    tlx.buffer_store(tlx.local_load(v2, layout=chunk_layout), PTR, offs + 64)
    tlx.buffer_store(tlx.local_load(v3, layout=chunk_layout), PTR, offs + 96)


@triton.jit
def _attn_bwd_opaque_i32(x):
    """Copy x through a side-effecting move that LLVM cannot hoist."""
    return tl.inline_asm_elementwise("v_mov_b32 $0, $1", "=v,v", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _attn_bwd_dq_native_optimized_convert_impl(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WIDE_LOADS: tl.constexpr = False,
    owner_coordinates=None,
    INPLACE: tl.constexpr = False,
    OPAQUE_COORDINATES: tl.constexpr = False,
):
    """Restore the logical [M,D] order of native-swizzled BF16 dQ.

    OPAQUE_COORDINATES keeps the lane coordinates inside a fused conversion. LLVM would otherwise hoist them to
    the kernel entry, where they stay live across the main loop and make it spill.
    """
    if INPLACE:
        tl.static_assert(D == 128 and BLOCK_M == 128)
        # Each wave owns complete 16-row groups in both address orders.
        native_layout: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2)),
            stride=((512, 1024, 4, 8, 2, 64, 2048, 4096), (1, 128, 256, 16, 32, 8192)))
        store_layout: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2, 2)),
            stride=((8, 16, 32, 64, 128, 256, 2048, 4096), (1, 2, 4, 512, 1024, 8192)))
    elif WIDE_LOADS:
        tl.static_assert(D == 128 and BLOCK_M == 128)
        native_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2, 2),
            ),
            stride=(
                (2048, 512, 1024, 8, 2, 4, 16, 32),
                (1, 128, 256, 64, 4096, 8192),
            ),
        )
        store_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2, 2),
            ),
            stride=(
                (2048, 512, 1024, 8, 128, 256, 16, 32),
                (1, 2, 4, 64, 4096, 8192),
            ),
        )
        middle_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2, 2),
            ),
            stride=(
                (2048, 512, 1024, 8, 128, 4, 16, 32),
                (1, 2, 256, 64, 4096, 8192),
            ),
        )
    else:
        native_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2, 2),
            ),
            stride=(
                (256, 512, 1024, 8, 2, 2048, 16, 32),
                (1, 128, 4, 64, 4096, 8192),
            ),
        )
        store_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2, 2),
            ),
            stride=(
                (256, 512, 1024, 8, 128, 2048, 16, 32),
                (1, 2, 4, 64, 4096, 8192),
            ),
        )
    if owner_coordinates is None:
        pid_m = tl.program_id(0)
        batch_head = tl.program_id(1)
    else:
        pid_m, batch_head = owner_coordinates
    max_bf16_buffer_elements: tl.constexpr = (1 << 30) - 1
    head_fits_buffer: tl.constexpr = N * D <= max_bf16_buffer_elements
    tensor_base = batch_head.to(tl.int64) * N * D
    if head_fits_buffer:
        tile_m_base = pid_m * BLOCK_M
    else:
        tensor_base += pid_m.to(tl.int64) * BLOCK_M * D
        tile_m_base = 0
    DQ_ACC = DQ_ACC + tensor_base
    DQ = DQ + tensor_base
    # Keep conversion coordinate groups separate from the main loop.
    native_m = tile_m_base + (tlx.rematerialized_range(0, BLOCK_M, 110, placement=pid_m) if INPLACE else tl.arange(
        0, BLOCK_M))
    native_d = (tlx.rematerialized_range(0, D, 111, placement=pid_m) if INPLACE else tl.arange(0, D))
    if OPAQUE_COORDINATES:
        native_m = _attn_bwd_opaque_i32(native_m)
        native_d = _attn_bwd_opaque_i32(native_d)
    local_m = native_m & 15
    tile_m = native_m - local_m
    d_swizzled = ((native_d & 1)
                  | ((native_d & 2) << 6)
                  | ((native_d & 12) << 3)
                  | ((native_d & 48) << 5)
                  | ((native_d & 64) << 2))
    native_offsets = (tile_m[:, None] * D + (local_m[:, None] << 1) + d_swizzled[None, :]).to(tl.int32)
    # Logical columns are contiguous only within each pair.
    native_offsets = tl.max_contiguous(native_offsets, [1, 2])
    # In-place conversion fixes native ownership. Separate outputs permit layout propagation.
    native_offsets = tlx.require_layout(native_offsets, native_layout, pin=INPLACE)
    values = tlx.buffer_load(DQ_ACC, native_offsets, contiguity=8 if WIDE_LOADS or INPLACE else 4)
    if WIDE_LOADS and not INPLACE:
        # Use separate lane/register swaps to keep both conversions in registers.
        values = tlx.require_layout(values, middle_layout, pin=True)
        # Keep this boundary so layout simplification cannot combine the swaps.
        values = tlx.amd_register_resident(values, register_class="vgpr", registers_per_group=4)
    # Pin the measured store ownership for each output contract.
    values = tlx.require_layout(values, store_layout, pin=True)

    store_m = tile_m_base + (tlx.rematerialized_range(0, BLOCK_M, 112, placement=pid_m) if INPLACE else tl.arange(
        0, BLOCK_M))
    store_d = (tlx.rematerialized_range(0, D, 113, placement=pid_m) if INPLACE else tl.arange(0, D))
    if OPAQUE_COORDINATES:
        store_m = _attn_bwd_opaque_i32(store_m)
        # Restore the contiguity the asm hides, or the stores split into 2-byte writes.
        store_d = tl.max_contiguous(tl.multiple_of(_attn_bwd_opaque_i32(store_d), D), D)
    store_offsets = (store_m[:, None] * D + store_d[None, :]).to(tl.int32)
    if INPLACE:
        # Complete all native reads before any wave overwrites this tile.
        tl.debug_barrier()
    tl.store(DQ + store_offsets, values)


@triton.jit
def _attn_bwd_dq_native_optimized_convert_kernel(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    WIDE_LOADS: tl.constexpr = False,
):
    _attn_bwd_dq_native_optimized_convert_impl(DQ_ACC, DQ, N, D, BLOCK_M, WIDE_LOADS)


@triton.jit
def _attn_bwd_dq_native_planes2_convert_kernel(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PLANE_ELEMENTS: tl.constexpr,
):
    _attn_bwd_dq_native_planes2_convert_impl(DQ_ACC, DQ, N, D, BLOCK_M, PLANE_ELEMENTS)


@triton.jit
def _attn_bwd_dq_native_planes2_convert_impl(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PLANE_ELEMENTS: tl.constexpr,
    TAIL_ONLY: tl.constexpr = False,
    INPLACE: tl.constexpr = False,
    DQ_TAIL_ACC=None,
):
    """Merge native dQ buffers and round the logical output to BF16."""
    native_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (256, 512, 1024, 8, 2, 2048, 16, 32),
            (1, 128, 4, 64, 4096, 8192),
        ),
    )
    store_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (256, 512, 1024, 8, 128, 2048, 16, 32),
            (1, 2, 4, 64, 4096, 8192),
        ),
    )
    pid_m = tl.program_id(0)
    batch_head = tl.program_id(1)
    max_buffer_elements: tl.constexpr = (1 << 30) - 1
    head_fits_buffer: tl.constexpr = N * D <= max_buffer_elements
    tensor_base = batch_head.to(tl.int64) * N * D
    if head_fits_buffer:
        tile_m_base = pid_m * BLOCK_M
    else:
        tensor_base += pid_m.to(tl.int64) * BLOCK_M * D
        tile_m_base = 0
    DQ_ACC = DQ_ACC + tensor_base
    DQ = DQ + tensor_base
    native_m = tile_m_base + tl.arange(0, BLOCK_M)
    native_d = tl.arange(0, D)
    local_m = native_m & 15
    tile_m = native_m - local_m
    d_swizzled = ((native_d & 1)
                  | ((native_d & 2) << 6)
                  | ((native_d & 12) << 3)
                  | ((native_d & 48) << 5)
                  | ((native_d & 64) << 2))
    native_offsets = (tile_m[:, None] * D + (local_m[:, None] << 1) + d_swizzled[None, :]).to(tl.int32)
    native_offsets = tl.max_contiguous(native_offsets, [1, 2] if TAIL_ONLY else [1, 4])
    # Reading the swizzled accumulator needs native MFMA ownership, but this
    # requirement may remain soft and be absorbed by layout propagation.
    native_offsets = tlx.require_layout(native_offsets, native_layout, pin=False)
    values = tlx.buffer_load(DQ_ACC, native_offsets, contiguity=4).to(tl.float32)
    for plane in tl.static_range(1, 2):
        plane_base = tl.full((), plane * PLANE_ELEMENTS, tl.int64)
        if TAIL_ONLY:
            if pid_m * BLOCK_M >= N * 3 // 4:
                tail_base = batch_head.to(tl.int64) * (N // 4) * D
                tail_offsets = native_offsets - (N * 3 // 4) * D
                values += tlx.buffer_load(DQ_TAIL_ACC + tail_base, tail_offsets, contiguity=4).to(tl.float32)
        else:
            values += tlx.buffer_load(DQ_ACC + plane_base, native_offsets, contiguity=4).to(tl.float32)
    # Preserve the existing logical output layout contract.
    values = tlx.require_layout(values, store_layout, pin=True)

    store_m = tile_m_base + tl.arange(0, BLOCK_M)
    store_d = tl.arange(0, D)
    store_offsets = (store_m[:, None] * D + store_d[None, :]).to(tl.int32)
    if INPLACE:
        tl.debug_barrier()
    tl.store(DQ + store_offsets, values.to(tl.bfloat16))


@triton.jit
def _attn_bwd_dq_native_tail_quarter_inplace_convert_kernel(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    PLANE_ELEMENTS: tl.constexpr,
    DQ_TAIL_ACC,
):
    tl.static_assert(N % (4 * BLOCK_M) == 0)
    # In-place ownership: each CTA owns one [BLOCK_M, D] row tile of one
    # (batch, head). The native swizzle permutes elements only within a
    # 16-row group, so a CTA reads and writes only its own rows. Within a CTA,
    # every native load completes before the workgroup barrier and every store
    # follows it. The tail accumulator is a separate buffer that is only read.
    if tl.program_id(0) * BLOCK_M < N * 3 // 4:
        _attn_bwd_dq_native_optimized_convert_impl(DQ_ACC, DQ, N, D, BLOCK_M, INPLACE=True)
    else:
        _attn_bwd_dq_native_planes2_convert_impl(DQ_ACC, DQ, N, D, BLOCK_M, PLANE_ELEMENTS, TAIL_ONLY=True,
                                                 INPLACE=True, DQ_TAIL_ACC=DQ_TAIL_ACC)


@triton.jit
def _attn_bwd_gqa_bm32_front(
    dv,
    q_slice,
    do_slice,
    k_buffer,
    v_operand,
    ds_stage,
    lse_values,
    delta_values,
    pid_n,
    step,
    SM_SCALE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    MMA_NM: tl.constexpr,
    MMA_ND: tl.constexpr,
    K_NM_LAYOUT: tl.constexpr,
    QT_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    UPDATE_DV_FIRST_HALF: tl.constexpr = True,
    PIN_FRONT: tl.constexpr = True,
    NATIVE_FRONT: tl.constexpr = False,
    DELAY_FRONT_PINS: tl.constexpr = False,
):
    """Publish current dS to LDS and optionally update the first dV fragments."""
    tl.static_assert(not DELAY_FRONT_PINS or (PIN_FRONT and NATIVE_FRONT and not IS_CAUSAL and N == 16384))
    # Use four-register VGPR tuples for the selected native front.
    NATIVE_FRONT_REGISTERS_PER_GROUP: tl.constexpr = 4
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    v_operand = tlx.require_layout(v_operand, K_NM_LAYOUT, pin=False)
    k_nm = tlx.local_load(
        k_buffer,
        layout=K_NM_LAYOUT,
        relaxed=True,
    )
    q_t = tlx.local_load(
        tlx.local_trans(q_slice),
        layout=QT_LAYOUT,
        relaxed=True,
    )
    scores = tl.dot(
        k_nm,
        q_t,
        tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=MMA_NM),
    )
    if PIN_FRONT and not DELAY_FRONT_PINS:
        scores = tlx.amd_register_resident(
            scores,
            register_class="vgpr",
            registers_per_group=NATIVE_FRONT_REGISTERS_PER_GROUP if NATIVE_FRONT else 16,
        )
    if IS_CAUSAL:
        # Mask after scaling so custom zero or negative scales cannot turn an
        # invalid raw-score sentinel into a NaN or a finite probability.
        lse_log2 = tl.inline_asm_elementwise(
            "v_mul_f32_e32 $0, 0x3fb8aa3b, $1;",
            "=v,v",
            [lse_values],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        lse_full = tlx.require_layout(
            tl.broadcast_to(lse_log2[None, :], (BLOCK_N, BLOCK_M)),
            MMA_NM,
            pin=False,
        )
        scale_full = tlx.require_layout(
            tl.full(
                (BLOCK_N, BLOCK_M),
                SM_SCALE * 1.4426950408889634,
                tl.float32,
            ),
            MMA_NM,
            pin=False,
        )
        scaled_scores = tl.fma(scores, scale_full, -lse_full)
        n_m_blocks: tl.constexpr = N // BLOCK_M
        m_block = step % n_m_blocks
        query_fragment = m_block - pid_n * (BLOCK_N // BLOCK_M)
        if query_fragment < BLOCK_N // BLOCK_M:
            offs_n = pid_n * BLOCK_N + tlx.rematerialized_range(0, BLOCK_N, 32, placement=step)
            offs_m = m_block * BLOCK_M + tlx.rematerialized_range(0, BLOCK_M, 33, placement=step)
            valid = offs_n[:, None] <= offs_m[None, :]
            valid = tlx.require_layout(valid, MMA_NM, pin=False)
            neg_inf = tlx.require_layout(
                tl.full((BLOCK_N, BLOCK_M), float("-inf"), dtype=tl.float32),
                MMA_NM,
                pin=False,
            )
            scaled_scores = tl.where(valid, scaled_scores, neg_inf)
            scaled_scores = tlx.require_layout(scaled_scores, MMA_NM, pin=False)
    do_t = tlx.local_load(
        tlx.local_trans(do_slice),
        layout=QT_LAYOUT,
        relaxed=True,
    )
    dp = tl.dot(
        v_operand,
        do_t,
        tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=MMA_NM),
    )
    if PIN_FRONT and not DELAY_FRONT_PINS:
        dp = tlx.amd_register_resident(
            dp,
            register_class="vgpr",
            registers_per_group=NATIVE_FRONT_REGISTERS_PER_GROUP if NATIVE_FRONT else 16,
        )

    if not IS_CAUSAL:
        if NATIVE_FRONT:
            # Use native LSE scaling for the selected specialization.
            # The empty pin keeps each result in one VGPR.
            lse_log2 = tl.inline_asm_elementwise(
                "",
                "=v,0",
                [lse_values * 1.4426950408889634],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            # Keep LSE scaling on an independent scalar VALU chain.  Broadcasting
            # the multiply lets LLVM pair an LSE lane with a score fragment in a
            # packed multiply and creates a false cross-fragment dependency.
            lse_log2 = tl.inline_asm_elementwise(
                "v_mul_f32_e32 $0, 0x3fb8aa3b, $1;",
                "=v,v",
                [lse_values],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        # These are soft requirements. Layout propagation does not yet infer
        # the score MFMA layout for broadcast/full operands from elementwise users.
        lse_full = tlx.require_layout(
            tl.broadcast_to(lse_log2[None, :], (BLOCK_N, BLOCK_M)),
            MMA_NM,
            pin=False,
        )
        scale_full = tlx.require_layout(
            tl.full(
                (BLOCK_N, BLOCK_M),
                SM_SCALE * 1.4426950408889634,
                tl.float32,
            ),
            MMA_NM,
            pin=False,
        )
        if PIN_FRONT and DELAY_FRONT_PINS:
            scores = tlx.amd_register_resident(
                scores,
                register_class="vgpr",
                registers_per_group=NATIVE_FRONT_REGISTERS_PER_GROUP if NATIVE_FRONT else 16,
            )
        scaled_scores = tl.fma(scores, scale_full, -lse_full)
    p = tl.math.exp2(scaled_scores)
    delta_full = tlx.require_layout(
        tl.broadcast_to(delta_values[None, :], (BLOCK_N, BLOCK_M)),
        MMA_NM,
        pin=False,
    )
    if PIN_FRONT and DELAY_FRONT_PINS:
        dp = tlx.amd_register_resident(
            dp,
            register_class="vgpr",
            registers_per_group=NATIVE_FRONT_REGISTERS_PER_GROUP if NATIVE_FRONT else 16,
        )
    ds = p * (dp - delta_full)

    p_nd = tl.reshape(p.to(tl.bfloat16), (2, 2, 2, 2, 16, BLOCK_M))
    p_nd = tl.permute(p_nd, (0, 2, 3, 1, 4, 5))
    p_nd = tl.reshape(p_nd, (BLOCK_N, BLOCK_M))
    p_nd = tlx.require_layout(p_nd, P_ND_LAYOUT, pin=False)
    do_out = tlx.local_load(do_slice, layout=Q_OUT_LAYOUT, relaxed=True)
    if UPDATE_DV_FIRST_HALF:
        dv = _attn_bwd_opt_gqa_dv_fragmented_half(
            p_nd,
            do_out,
            dv,
            MMA_ND,
            P_ND_LAYOUT,
            Q_OUT_LAYOUT,
            True,
        )

    ds_bf16 = ds.to(tl.bfloat16)
    tlx.local_store(ds_stage, tl.trans(ds_bf16))
    ds_nd = tl.reshape(ds_bf16, (2, 2, 2, 2, 16, BLOCK_M))
    ds_nd = tl.permute(ds_nd, (0, 2, 3, 1, 4, 5))
    ds_nd = tl.reshape(ds_nd, (BLOCK_N, BLOCK_M))
    ds_nd = tlx.require_layout(ds_nd, P_ND_LAYOUT, pin=False)
    return dv, ds_nd, q_slice, p_nd, do_out


@triton.jit
def _attn_bwd_gqa_bm32_dq_prefetched(
    prev_ds,
    ds0,
    ds1,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    COORDINATE_GROUP: tl.constexpr = None,
):
    """Reduce eight K32 bands into one32x128 native dQ chain."""
    ds0 = tlx.require_layout(ds0, DS_MD_LAYOUT, pin=False)
    ds1 = tlx.require_layout(ds1, DS_MD_LAYOUT, pin=False)
    if k_resident_lo is not None:
        k_resident_lo = tlx.require_layout(k_resident_lo, K_MD_LAYOUT, pin=False)
        k_resident_mid = tlx.require_layout(k_resident_mid, K_MD_LAYOUT, pin=False)
        k_resident_band6 = tlx.require_layout(k_resident_band6, K_MD_LAYOUT, pin=False)
    v_resident = tlx.require_layout(v_resident, V_LAYOUT, pin=False)
    dq = tlx.zeros((32, 128), tl.float32, layout=MMA_MD)
    if k_resident_lo is None:
        k0 = tlx.local_load(tlx.local_slice(k_buffer, [0, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                            rematerialize_coordinates_group=COORDINATE_GROUP)
    else:
        k0 = tlx.extract_slice(k_resident_lo, [32, 128], [0, 0])
    dq = tlx.amd_scheduled_mfma(ds0, k0, dq, resident_operand=1, accumulator_role="transient", initialize=True)
    if k_resident_lo is None:
        k1 = tlx.local_load(tlx.local_slice(k_buffer, [32, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                            rematerialize_coordinates_group=COORDINATE_GROUP)
    else:
        k1 = tlx.extract_slice(k_resident_lo, [32, 128], [32, 0])
    dq = tlx.amd_scheduled_mfma(ds1, k1, dq, resident_operand=1, accumulator_role="transient")
    ds2 = tlx.local_load(tlx.local_slice(prev_ds, [0, 64], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True,
                         rematerialize_coordinates_group=COORDINATE_GROUP)
    if k_resident_lo is None:
        k2 = tlx.local_load(tlx.local_slice(k_buffer, [64, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                            rematerialize_coordinates_group=COORDINATE_GROUP)
    elif k_resident_lo.shape[0] == 64:
        k2 = tlx.local_load(tlx.local_slice(k_buffer, [64, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                            rematerialize_coordinates_group=COORDINATE_GROUP)
    else:
        k2 = tlx.extract_slice(k_resident_lo, [32, 128], [64, 0])
    dq = tlx.amd_scheduled_mfma(ds2, k2, dq, resident_operand=1, accumulator_role="transient")
    ds3 = tlx.local_load(tlx.local_slice(prev_ds, [0, 96], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True,
                         rematerialize_coordinates_group=COORDINATE_GROUP)
    if k_resident_lo is None:
        k3 = tlx.local_load(tlx.local_slice(k_buffer, [96, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                            rematerialize_coordinates_group=COORDINATE_GROUP)
    elif k_resident_lo.shape[0] == 64:
        k3 = tlx.local_load(tlx.local_slice(k_buffer, [96, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                            rematerialize_coordinates_group=COORDINATE_GROUP)
    else:
        k3 = tlx.extract_slice(k_resident_lo, [32, 128], [96, 0])
    dq = tlx.amd_scheduled_mfma(ds3, k3, dq, resident_operand=1, accumulator_role="transient")
    ds4 = tlx.local_load(tlx.local_slice(prev_ds, [0, 128], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True,
                         rematerialize_coordinates_group=COORDINATE_GROUP)
    k4 = tlx.local_load(tlx.local_slice(k_buffer, [128, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                        rematerialize_coordinates_group=COORDINATE_GROUP)
    dq = tlx.amd_scheduled_mfma(ds4, k4, dq, resident_operand=1, accumulator_role="transient")
    ds5 = tlx.local_load(tlx.local_slice(prev_ds, [0, 160], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True,
                         rematerialize_coordinates_group=COORDINATE_GROUP)
    k5 = tlx.local_load(tlx.local_slice(k_buffer, [160, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                        rematerialize_coordinates_group=COORDINATE_GROUP)
    dq = tlx.amd_scheduled_mfma(ds5, k5, dq, resident_operand=1, accumulator_role="transient")
    ds6 = tlx.local_load(tlx.local_slice(prev_ds, [0, 192], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True,
                         rematerialize_coordinates_group=COORDINATE_GROUP)
    k6 = tlx.local_load(tlx.local_slice(k_buffer, [192, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                        rematerialize_coordinates_group=COORDINATE_GROUP)
    dq = tlx.amd_scheduled_mfma(ds6, k6, dq, resident_operand=1, accumulator_role="transient")
    ds7 = tlx.local_load(tlx.local_slice(prev_ds, [0, 224], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True,
                         rematerialize_coordinates_group=COORDINATE_GROUP)
    k7 = tlx.local_load(tlx.local_slice(k_buffer, [224, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True,
                        rematerialize_coordinates_group=COORDINATE_GROUP)
    dq = tlx.amd_scheduled_mfma(ds7, k7, dq, resident_operand=1, accumulator_role="transient")
    dq, v_resident = tlx.amd_mfma_commit((dq, ), v_resident)
    return tlx.require_layout(dq, MMA_MD, pin=False), v_resident


@triton.jit
def _attn_bwd_gqa_bm32_dq(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    COORDINATE_GROUP: tl.constexpr = None,
):
    """Drain entry when no dK work is available to hide the first dS reads."""
    ds0 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 0], [32, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    ds1 = tlx.local_load(
        tlx.local_slice(prev_ds, [0, 32], [32, 32]),
        layout=DS_MD_LAYOUT,
        relaxed=True,
        rematerialize_coordinates_group=COORDINATE_GROUP,
    )
    return _attn_bwd_gqa_bm32_dq_prefetched(
        prev_ds,
        ds0,
        ds1,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_resident,
        MMA_MD,
        DS_MD_LAYOUT,
        K_MD_LAYOUT,
        V_LAYOUT,
        COORDINATE_GROUP,
    )


@triton.jit
def _attn_bwd_gqa_bm32_bridge_prefetch2(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    dk_lhs,
    dk_rhs,
    dk,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    FRAGMENT_CHAIN: tl.constexpr = False,
):
    """Alternate eight independent dK fragments with ascending previous-dQ bands."""
    dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
    dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
    if not FRAGMENT_CHAIN:
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    if k_resident_lo is not None:
        k_resident_lo = tlx.require_layout(k_resident_lo, K_MD_LAYOUT, pin=False)
    v_resident = tlx.require_layout(v_resident, V_LAYOUT, pin=False)
    lhs0 = tlx.extract_slice(dk_lhs, [128, 32], [0, 0])
    lhs1 = tlx.extract_slice(dk_lhs, [128, 32], [128, 0])
    dq = tlx.zeros((32, 128), tl.float32, layout=MMA_MD)
    rhs0 = tlx.extract_slice(dk_rhs, [32, 32], [0, 0])
    rhs1 = tlx.extract_slice(dk_rhs, [32, 32], [0, 32])
    rhs2 = tlx.extract_slice(dk_rhs, [32, 32], [0, 64])
    rhs3 = tlx.extract_slice(dk_rhs, [32, 32], [0, 96])
    if FRAGMENT_CHAIN:
        c00, c10, c01, c11, c02, c12, c03, c13 = dk
        c00 = tlx.require_layout(c00, MMA_ND, pin=False)
        c10 = tlx.require_layout(c10, MMA_ND, pin=False)
        c01 = tlx.require_layout(c01, MMA_ND, pin=False)
        c11 = tlx.require_layout(c11, MMA_ND, pin=False)
        c02 = tlx.require_layout(c02, MMA_ND, pin=False)
        c12 = tlx.require_layout(c12, MMA_ND, pin=False)
        c03 = tlx.require_layout(c03, MMA_ND, pin=False)
        c13 = tlx.require_layout(c13, MMA_ND, pin=False)
    else:
        c00 = tlx.extract_slice(dk, [128, 32], [0, 0])
        c10 = tlx.extract_slice(dk, [128, 32], [128, 0])
        c01 = tlx.extract_slice(dk, [128, 32], [0, 32])
        c11 = tlx.extract_slice(dk, [128, 32], [128, 32])
        c02 = tlx.extract_slice(dk, [128, 32], [0, 64])
        c12 = tlx.extract_slice(dk, [128, 32], [128, 64])
        c03 = tlx.extract_slice(dk, [128, 32], [0, 96])
        c13 = tlx.extract_slice(dk, [128, 32], [128, 96])
    ds0 = tlx.local_load(tlx.local_slice(prev_ds, [0, 0], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    if k_resident_lo is None:
        k0 = tlx.local_load(tlx.local_slice(k_buffer, [0, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k0 = tlx.extract_slice(k_resident_lo, [32, 128], [0, 0])
    ds1 = tlx.local_load(tlx.local_slice(prev_ds, [0, 32], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    if k_resident_lo is None:
        k1 = tlx.local_load(tlx.local_slice(k_buffer, [32, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k1 = tlx.extract_slice(k_resident_lo, [32, 128], [32, 0])
    ds2 = tlx.local_load(tlx.local_slice(prev_ds, [0, 64], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    if k_resident_lo is None:
        k2 = tlx.local_load(tlx.local_slice(k_buffer, [64, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    elif k_resident_lo.shape[0] == 64:
        k2 = tlx.local_load(tlx.local_slice(k_buffer, [64, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k2 = tlx.extract_slice(k_resident_lo, [32, 128], [64, 0])
    c00 = tlx.amd_scheduled_mfma(lhs0, rhs0, c00, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds0, k0, dq, resident_operand=1, accumulator_role="transient", initialize=True)
    ds3 = tlx.local_load(tlx.local_slice(prev_ds, [0, 96], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    if k_resident_lo is None:
        k3 = tlx.local_load(tlx.local_slice(k_buffer, [96, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    elif k_resident_lo.shape[0] == 64:
        k3 = tlx.local_load(tlx.local_slice(k_buffer, [96, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    else:
        k3 = tlx.extract_slice(k_resident_lo, [32, 128], [96, 0])
    c10 = tlx.amd_scheduled_mfma(lhs1, rhs0, c10, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds1, k1, dq, resident_operand=1, accumulator_role="transient")
    ds4 = tlx.local_load(tlx.local_slice(prev_ds, [0, 128], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    k4 = tlx.local_load(tlx.local_slice(k_buffer, [128, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    c01 = tlx.amd_scheduled_mfma(lhs0, rhs1, c01, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds2, k2, dq, resident_operand=1, accumulator_role="transient")
    ds5 = tlx.local_load(tlx.local_slice(prev_ds, [0, 160], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    k5 = tlx.local_load(tlx.local_slice(k_buffer, [160, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    c11 = tlx.amd_scheduled_mfma(lhs1, rhs1, c11, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds3, k3, dq, resident_operand=1, accumulator_role="transient")
    ds6 = tlx.local_load(tlx.local_slice(prev_ds, [0, 192], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    k6 = tlx.local_load(tlx.local_slice(k_buffer, [192, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    c02 = tlx.amd_scheduled_mfma(lhs0, rhs2, c02, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds4, k4, dq, resident_operand=1, accumulator_role="transient")
    ds7 = tlx.local_load(tlx.local_slice(prev_ds, [0, 224], [32, 32]), layout=DS_MD_LAYOUT, relaxed=True)
    k7 = tlx.local_load(tlx.local_slice(k_buffer, [224, 0], [32, 128]), layout=K_MD_LAYOUT, relaxed=True)
    c12 = tlx.amd_scheduled_mfma(lhs1, rhs2, c12, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds5, k5, dq, resident_operand=1, accumulator_role="transient")
    c03 = tlx.amd_scheduled_mfma(lhs0, rhs3, c03, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds6, k6, dq, resident_operand=1, accumulator_role="transient")
    c13 = tlx.amd_scheduled_mfma(lhs1, rhs3, c13, accumulator_role="persistent")
    dq = tlx.amd_scheduled_mfma(ds7, k7, dq, resident_operand=1, accumulator_role="transient")
    if not FRAGMENT_CHAIN:
        c00, c10, c01, c11, c02, c12, c03, c13 = tlx.amd_mfma_commit((c00, c10, c01, c11, c02, c12, c03, c13))
    dq, v_resident = tlx.amd_mfma_commit((dq, ), v_resident)
    if FRAGMENT_CHAIN:
        new_dk = (c00, c10, c01, c11, c02, c12, c03, c13)
    else:
        dk0 = tl.cat(tl.cat(c00, c01, dim=1), tl.cat(c02, c03, dim=1), dim=1)
        dk1 = tl.cat(tl.cat(c10, c11, dim=1), tl.cat(c12, c13, dim=1), dim=1)
        new_dk = tlx.require_layout(tl.cat(dk0, dk1, dim=0), MMA_ND, pin=False)
    dq = tlx.require_layout(dq, MMA_MD, pin=False)
    return new_dk, dq, v_resident


@triton.jit
def _attn_bwd_gqa_bm32_bridge(
    prev_ds,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_resident,
    dk_lhs,
    dk_rhs,
    dk,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    V_LAYOUT: tl.constexpr,
    FRAGMENT_CHAIN: tl.constexpr = False,
):
    """Interleave independent current-dK and previous-dQ chains."""
    new_dk, ds0, ds1 = _attn_bwd_opt_gqa_dk_fragmented_prefetch(
        dk_lhs,
        dk_rhs,
        dk,
        prev_ds,
        MMA_ND,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        DS_MD_LAYOUT,
        FRAGMENT_CHAIN=FRAGMENT_CHAIN,
    )
    dq, v_resident = _attn_bwd_gqa_bm32_dq_prefetched(
        prev_ds,
        ds0,
        ds1,
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_resident,
        MMA_MD,
        DS_MD_LAYOUT,
        K_MD_LAYOUT,
        V_LAYOUT,
    )
    return new_dk, dq, v_resident


@triton.jit
def _attn_bwd_gqa_bm32_issue_qdo_slice_async(q_dst, do_dst, lse_dst, delta_dst, Q, DO, LSE, Delta, off_h_kv, outer_step,
                                             phase, HQ: tl.constexpr, HK: tl.constexpr, N: tl.constexpr,
                                             D: tl.constexpr, Q_BATCH_FITS_BUFFER: tl.constexpr):
    # Both phases finish current-slice reads at a pre-overwriteCTA; phase0
    # adds this fence before its bridge. EndDSCTAs remain. Slices are disjoint.
    q_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((8, 16, 32, 128, 64, 512, 256, 1024), (1, 2, 4, 2048)),
    )
    stats_layout: tl.constexpr = tlx.layout(shape=((64, 4), ()), stride=((1, 0), ()))
    n_outer: tl.constexpr = N // 64
    total: tl.constexpr = (HQ // HK) * n_outer
    future = outer_step % total
    off_h_q = off_h_kv * (HQ // HK) + future // n_outer
    row = (future % n_outer) * 64 + phase * 32
    rr = tl.arange(0, 32)
    dd = tl.arange(0, D)
    if Q_BATCH_FITS_BUFFER:
        q_offsets = ((off_h_q * N + row + rr[:, None]) * D + dd[None, :]).to(tl.int32)
    else:
        tile_base = (off_h_q.to(tl.int64) * N + row) * D
        stats_base = off_h_q.to(tl.int64) * N + row - phase * 32
        Q = tl.multiple_of(Q + tile_base, 16)
        DO = tl.multiple_of(DO + tile_base, 16)
        LSE = tl.multiple_of(LSE + stats_base, 16)
        Delta = tl.multiple_of(Delta + stats_base, 16)
        q_offsets = (rr[:, None] * D + dd[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_layout, pin=False)
    tq = tlx.buffer_load_to_local(q_dst, Q, q_offsets)
    tdo = tlx.buffer_load_to_local(do_dst, DO, q_offsets)
    if phase == 1:
        if Q_BATCH_FITS_BUFFER:
            stats_offsets = (off_h_q * N + row - phase * 32 + tl.arange(0, 64)).to(tl.int32)
        else:
            stats_offsets = tl.arange(0, 64).to(tl.int32)
        stats_offsets = tlx.require_layout(stats_offsets, stats_layout, pin=False)
        tlse = tlx.buffer_load_to_local(lse_dst, LSE, stats_offsets)
        td = tlx.buffer_load_to_local(delta_dst, Delta, stats_offsets)
        tlx.async_load_commit_group([tq, tdo, tlse, td])
    else:
        tlx.async_load_commit_group([tq, tdo])


@triton.jit
def _attn_bwd_gqa_bm32_phase(
    q_tiles,
    do_tiles,
    lse_tiles,
    delta_tiles,
    ds_buffers,
    k_buffer,
    k_resident_lo,
    k_resident_mid,
    k_resident_band6,
    v_operand,
    dk,
    dv,
    DQ_ACC,
    off_h_kv,
    pid_n,
    outer_step,
    phase,
    dq_step_floor,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    MMA_NM: tl.constexpr,
    MMA_ND: tl.constexpr,
    MMA_MD: tl.constexpr,
    K_NM_LAYOUT: tl.constexpr,
    QT_LAYOUT: tl.constexpr,
    P_ND_LAYOUT: tl.constexpr,
    Q_OUT_LAYOUT: tl.constexpr,
    DS_MD_LAYOUT: tl.constexpr,
    K_MD_LAYOUT: tl.constexpr,
    DIRECT_DK: tl.constexpr,
    REDIRECT_DUMMY_DQ: tl.constexpr,
    Q_BATCH_FITS_BUFFER: tl.constexpr,
    Q,
    DO,
    LSE,
    Delta,
    q_outer,
    do_outer,
    lse_outer,
    delta_outer,
    outer_refill_step,
    outer_has_next,
    ASYNC_LAYOUT: tl.constexpr,
    STATS_ASYNC_LAYOUT: tl.constexpr,
    REFILL: tl.constexpr,
    REFILL_IS_STATIC: tl.constexpr = False,
    REFILL_HAS_NEXT: tl.constexpr = False,
    SKIP_DUMMY_DQ: tl.constexpr = False,
    FRAGMENT_CHAIN: tl.constexpr = False,
):
    """Run one absolute outer-step phase with direct dK or the lagged bridge.

    ``REDIRECT_DUMMY_DQ`` keeps the first phase seeded zero dS contribution
    within this owner query interval before a real previous phase exists.
    """
    tl.static_assert(not (DIRECT_DK and REDIRECT_DUMMY_DQ))
    tl.static_assert(not (DIRECT_DK and FRAGMENT_CHAIN))
    tl.static_assert(not SKIP_DUMMY_DQ or (REDIRECT_DUMMY_DQ and not DIRECT_DK))
    if N == 16384 and phase == 0:
        tlx.amd_iglp_opt(2)
    elif HQ == HK and N != 16384:
        # Native MFMAs let LLVM cluster each front's exp chain. Interleave it
        # with independent MFMAs in every rolled MHA phase region.
        tlx.amd_iglp_opt(2)
    step = outer_step * 2 + phase
    cur_stage = step % 2
    q_slice, do_slice = _attn_bwd_gqa_load_qdo_slice(
        q_tiles,
        do_tiles,
        phase,
    )
    # Re-anchor lane/warp coordinates at the adjacent statistics loads and
    # share the copy. The group number is only a local equivalence tag, not a
    # tuning parameter. Entry coordinates otherwise cross the register-heavy
    # phase; rematerializing each load independently duplicates the anchors.
    stats_coordinate_group: tl.constexpr = 20
    lse_values = tlx.local_load(
        tlx.local_view(lse_tiles, phase),
        relaxed=True,
        rematerialize_coordinates_group=stats_coordinate_group,
    )
    delta_values = tlx.local_load(
        tlx.local_view(delta_tiles, phase),
        relaxed=True,
        rematerialize_coordinates_group=stats_coordinate_group,
    )
    dv, dk_lhs, dk_rhs, dv_lhs, dv_rhs = _attn_bwd_gqa_bm32_front(
        dv,
        q_slice,
        do_slice,
        k_buffer,
        v_operand,
        tlx.local_view(ds_buffers, cur_stage),
        lse_values,
        delta_values,
        pid_n,
        step,
        SM_SCALE,
        N,
        BLOCK_M,
        BLOCK_N,
        IS_CAUSAL,
        MMA_NM,
        MMA_ND,
        K_NM_LAYOUT,
        QT_LAYOUT,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        PIN_FRONT=HQ == HK or (FRAGMENT_CHAIN),
        NATIVE_FRONT=FRAGMENT_CHAIN,
        DELAY_FRONT_PINS=FRAGMENT_CHAIN and HQ > HK and N == 16384,
    )
    dv = _attn_bwd_opt_gqa_dv_fragmented_half(
        dv_lhs,
        dv_rhs,
        dv,
        MMA_ND,
        P_ND_LAYOUT,
        Q_OUT_LAYOUT,
        False,
    )
    # Keep the Q RHS load after the front to shorten its register lifetime.
    if FRAGMENT_CHAIN:
        tlx.amd_sched_barrier(0)
    dk_rhs = tlx.local_load(dk_rhs, layout=Q_OUT_LAYOUT, relaxed=True)
    dk_rhs = tlx.amd_register_resident(dk_rhs, register_class="vgpr", registers_per_group=4)
    if N == 16384:
        if REFILL_HAS_NEXT if REFILL_IS_STATIC else outer_has_next:
            # Each current Q/dO/stat operand is in registers. Publish dS and
            # finish these reads before the next producer reuses this half.
            # Phase0 adds this fence; all existing endDS barriers remain.
            tl.debug_barrier()
            _attn_bwd_gqa_bm32_issue_qdo_slice_async(
                q_slice,
                do_slice,
                lse_outer,
                delta_outer,
                Q,
                DO,
                LSE,
                Delta,
                off_h_kv,
                outer_refill_step,
                phase,
                HQ,
                HK,
                N,
                D,
                Q_BATCH_FITS_BUFFER,
            )
    else:
        if REFILL:
            if outer_has_next:
                # Each warp has loaded the final current Q/dO operands. Synchronize
                # their shared-memory reads before the next producers reuse storage.
                tl.debug_barrier()
                _attn_bwd_gqa_issue_qdo_async(
                    q_outer,
                    do_outer,
                    lse_outer,
                    delta_outer,
                    Q,
                    DO,
                    LSE,
                    Delta,
                    off_h_kv,
                    pid_n,
                    outer_refill_step,
                    HQ,
                    HK,
                    N,
                    D,
                    BLOCK_M,
                    BLOCK_N,
                    64,
                    ASYNC_LAYOUT,
                    STATS_ASYNC_LAYOUT,
                    Q_BATCH_FITS_BUFFER,
                    IS_CAUSAL,
                )
    if DIRECT_DK:
        dk_lhs = tlx.require_layout(dk_lhs, P_ND_LAYOUT, pin=False)
        dk_rhs = tlx.require_layout(dk_rhs, Q_OUT_LAYOUT, pin=False)
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
        dk = tl.dot(dk_lhs, dk_rhs, dk)
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    else:
        prev_stage = 1 - cur_stage
        if SKIP_DUMMY_DQ:
            # Keep the query32 dK updates unchanged.
            # Omit the initial known-zero dQ and its redirected atomic.
            dk, unused_ds0, unused_ds1 = _attn_bwd_opt_gqa_dk_fragmented_prefetch(
                dk_lhs,
                dk_rhs,
                dk,
                tlx.local_view(ds_buffers, prev_stage),
                MMA_ND,
                P_ND_LAYOUT,
                Q_OUT_LAYOUT,
                DS_MD_LAYOUT,
                FRAGMENT_CHAIN=FRAGMENT_CHAIN,
            )
        else:
            if N == 16384 and HQ == 8 * HK:
                dk, dq, v_operand = _attn_bwd_gqa_bm32_bridge_prefetch2(
                    tlx.local_view(ds_buffers, prev_stage),
                    k_buffer,
                    k_resident_lo,
                    k_resident_mid,
                    k_resident_band6,
                    v_operand,
                    dk_lhs,
                    dk_rhs,
                    dk,
                    MMA_ND,
                    MMA_MD,
                    DS_MD_LAYOUT,
                    K_MD_LAYOUT,
                    P_ND_LAYOUT,
                    Q_OUT_LAYOUT,
                    K_NM_LAYOUT,
                    FRAGMENT_CHAIN=FRAGMENT_CHAIN,
                )
            else:
                dk, dq, v_operand = _attn_bwd_gqa_bm32_bridge(
                    tlx.local_view(ds_buffers, prev_stage),
                    k_buffer,
                    k_resident_lo,
                    k_resident_mid,
                    k_resident_band6,
                    v_operand,
                    dk_lhs,
                    dk_rhs,
                    dk,
                    MMA_ND,
                    MMA_MD,
                    DS_MD_LAYOUT,
                    K_MD_LAYOUT,
                    P_ND_LAYOUT,
                    Q_OUT_LAYOUT,
                    K_NM_LAYOUT,
                    FRAGMENT_CHAIN=FRAGMENT_CHAIN,
                )
            if REDIRECT_DUMMY_DQ:
                # Keep the seeded zero atomic inside this workgroup's interval.
                dq_step = tl.maximum(step - 1, dq_step_floor)
            else:
                dq_step = step - 1
            _attn_bwd_opt_gqa_store_dq_native(
                dq,
                DQ_ACC,
                off_h_kv,
                dq_step,
                SM_SCALE,
                HQ,
                HK,
                N,
                D,
                BLOCK_M,
                MMA_MD,
                Q_BATCH_FITS_BUFFER,
            )
    if not FRAGMENT_CHAIN:
        dk = tlx.require_layout(dk, MMA_ND, pin=False)
    dv = tlx.require_layout(dv, MMA_ND, pin=False)
    v_operand = tlx.require_layout(v_operand, K_NM_LAYOUT, pin=False)
    tl.debug_barrier()
    return dk, dv, v_operand


@triton.jit
def _attn_bwd_dkdv_dq_d128_gqa_bm32_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BATCH: tl.constexpr = 1,
    SPLIT_Q: tl.constexpr = 1,
):
    """Compute dense D128 backward with 32-row query tiles."""
    tl.static_assert(D == 128)
    tl.static_assert(BLOCK_M == 32)
    MHA_BM32: tl.constexpr = (BATCH == 16 and HQ == 16 and HK == 16 and D == 128
                              and (N == 1024 or N == 2048 or N == 4096 or N == 8192 or N == 16384) and not IS_CAUSAL
                              and SPLIT_Q == 1)
    tl.static_assert((HQ > HK and N >= 8192 and SPLIT_Q == 1) or MHA_BM32)
    tl.static_assert(not IS_CAUSAL)
    tl.static_assert(BLOCK_N == 256)
    tl.static_assert(N % 256 == 0)
    tl.static_assert(HQ % HK == 0)

    # Keep adjacent workgroups on different KV heads for the same batch and
    # N tile to improve the dQ atomic/cache locality of the GQA bridge.
    off_h_kv = tl.program_id(0)
    pid_n = tl.program_id(1)
    OUTER_M: tl.constexpr = 64
    n_outer_blocks: tl.constexpr = N // OUTER_M
    first_outer_block = 0
    active_outer_blocks = n_outer_blocks - first_outer_block
    total_outer_steps = (HQ // HK) * active_outer_blocks
    tl.static_assert(SPLIT_Q >= 1 and SPLIT_Q <= (HQ // HK) * (N // OUTER_M))
    off_z = tl.program_id(2)
    outer_start = 0
    outer_end = total_outer_steps
    first_dq_step = outer_start * 2

    # AMD buffer instructions use signed 32-bit byte offsets. Rebase every
    # global tensor to this program's batch with 64-bit pointer arithmetic;
    # individual Q and KV tiles are rebased again below so large head counts
    # cannot push a valid access past the 2-GiB buffer-offset boundary.
    q_batch_base = off_z.to(tl.int64) * HQ * N * D
    kv_batch_base = off_z.to(tl.int64) * HK * N * D
    stats_batch_base = off_z.to(tl.int64) * HQ * N
    Q = Q + q_batch_base
    DO = DO + q_batch_base
    if MHA_BM32 and N == 16384:
        dq_plane = (pid_n // (N // BLOCK_N // 2)).to(tl.int64)
        DQ_ACC = DQ_ACC + dq_plane * BATCH * HQ * N * D
    DQ_ACC = DQ_ACC + q_batch_base
    LSE = LSE + stats_batch_base
    Delta = Delta + stats_batch_base

    # Buffer offsets are signed 32-bit byte offsets. Preserve the original
    # batch-relative address schedule whenever a complete Q or KV batch fits;
    # exceptionally large head counts use per-tile 64-bit pointer rebasing.
    max_bf16_buffer_elements: tl.constexpr = (1 << 30) - 1
    buffer_base_alignment_bytes: tl.constexpr = 16
    q_batch_fits_buffer: tl.constexpr = HQ * N * D <= max_bf16_buffer_elements
    kv_batch_fits_buffer: tl.constexpr = HK * N * D <= max_bf16_buffer_elements

    # Native score/dP, persistent dK/dV, and delayed-dQ ownerships.
    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_md: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, 4],
    )
    k_nm_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_nd_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=8)
    q_out_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=8)
    ds_md_layout: tl.constexpr = tlx.dot_operand_layout(0, mma_md, k_width=8)
    k_md_layout: tl.constexpr = tlx.dot_operand_layout(1, mma_md, k_width=8)

    # Inverse producer layouts for one 64-row Q/dO outer tile and K tile.
    qdo_async_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2),
        ),
        stride=(
            (8, 16, 32, 128, 64, 512, 256, 1024),
            (1, 2, 4, 2048, 4096),
        ),
    )
    stats_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), ()),
        stride=((1, 0), ()),
    )
    # Native ownership after inverse-rotating the persistent dK/dV MFMA
    # accumulators.  Store from this layout directly: converting back to the
    # async-load layout lowers through a full LDS write/read transpose.
    kv_native_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (128, 256, 512, 1024, 8192, 4, 2048, 4096),
            (1, 2, 8, 16, 32, 64, 16384),
        ),
    )

    qdo_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 0, 8],
            [0, 0, 16],
            [0, 0, 32],
            [0, 1, 0],
            [0, 0, 64],
            [0, 4, 0],
            [0, 2, 0],
            [0, 8, 0],
            [0, 16, 0],
            [1, 0, 0],
        ],
        [OUTER_M // BLOCK_M, BLOCK_M, D],
    ))
    qdo_slice_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32), (1024, 16)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [1, 0],
            [0, 64],
            [4, 0],
            [2, 0],
            [8, 0],
            [16, 0],
        ],
        [BLOCK_M, D],
    ))
    stats_smem_layout: tl.constexpr = (tlx.shared_linear_layout_encoding(
        offset_bases=[
            [1],
            [2],
            [4],
            [8],
            [16],
            [32],
        ],
        block_bases=[],
        alignment=16,
    ))
    stats_slice_smem_layout: tl.constexpr = (tlx.shared_linear_layout_encoding(
        offset_bases=[[1], [2], [4], [8], [16]],
        block_bases=[],
        alignment=16,
    ))
    ds_smem_layout: tl.constexpr = (tlx.padded_shared_layout_encoding.with_bases(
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
            [16, 0],
        ],
        [BLOCK_M, BLOCK_N],
    ))
    # Preserve the existing TLX physical K image: a direct-to-LDS rank-3
    # producer is reinterpreted as the bank-rotated rank-2 dQ consumer.
    k_raw_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 0, 1],
            [0, 0, 2],
            [0, 0, 4],
            [0, 1, 0],
            [0, 2, 0],
            [0, 4, 0],
            [0, 8, 0],
            [1, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
            [8, 0, 0],
            [16, 0, 0],
            [32, 0, 0],
            [64, 0, 0],
            [128, 0, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 64],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 64],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    k_raw_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), (8, 8, 2)),
        stride=((8, 512), (1, 2048, 16384)),
    )

    k_raw_buffer = tlx.local_alloc(
        (BLOCK_N, D // 8, 8),
        tl.bfloat16,
        1,
        layout=k_raw_smem_layout,
    )
    k_buffer = tlx.local_reinterpret(
        tlx.local_view(k_raw_buffer, 0),
        tl.bfloat16,
        [BLOCK_N, D],
        layout=k_smem_layout,
    )
    q_buffers = tlx.local_alloc(
        (OUTER_M // BLOCK_M, BLOCK_M, D),
        tl.bfloat16,
        1,
        layout=qdo_smem_layout,
    )
    do_buffers = tlx.local_alloc(
        (OUTER_M // BLOCK_M, BLOCK_M, D),
        tl.bfloat16,
        1,
        layout=qdo_smem_layout,
    )
    lse_buffers = tlx.local_alloc(
        (OUTER_M, ),
        tl.float32,
        1,
        layout=stats_smem_layout,
    )
    delta_buffers = tlx.local_alloc(
        (OUTER_M, ),
        tl.float32,
        1,
        layout=stats_smem_layout,
    )
    ds_buffers = tlx.local_alloc(
        (BLOCK_M, BLOCK_N),
        tl.bfloat16,
        2,
        layout=ds_smem_layout,
    )

    # K direct-to-LDS group.
    raw_n = tl.arange(0, BLOCK_N)
    raw_dg = tl.arange(0, D // 8)
    raw_v = tl.arange(0, 8)
    k_phys = raw_n[:, None, None] * D + raw_dg[None, :, None] * 8
    k_d_base = ((k_phys & 0x8) | (((k_phys >> 9) & 0x3) << 4) | ((((k_phys >> 4) ^ (k_phys >> 8)) & 0x1) << 6))
    k_n = (((k_phys >> 5) & 0x7) | (((k_phys >> 8) & 0x1) << 3) | (((k_phys >> 11) & 0xf) << 4))
    if kv_batch_fits_buffer:
        K = K + kv_batch_base
        V = V + kv_batch_base
        DK = DK + kv_batch_base
        DV = DV + kv_batch_base
        kv_offset_base = off_h_kv * N * D
        kv_tile_n = pid_n * BLOCK_N
    else:
        kv_program_base = kv_batch_base + (off_h_kv.to(tl.int64) * N + pid_n.to(tl.int64) * BLOCK_N) * D
        # The tile offsets are aligned by D=128 elements. Preserve a concrete
        # byte-alignment proof so direct-to-LDS vectorization remains legal.
        K = tl.multiple_of(K + kv_program_base, buffer_base_alignment_bytes)
        V = tl.multiple_of(V + kv_program_base, buffer_base_alignment_bytes)
        DK = tl.multiple_of(DK + kv_program_base, buffer_base_alignment_bytes)
        DV = tl.multiple_of(DV + kv_program_base, buffer_base_alignment_bytes)
        kv_offset_base = 0
        kv_tile_n = 0
    k_offsets = kv_offset_base + (kv_tile_n + k_n) * D + k_d_base + raw_v[None, None, :]
    k_offsets = tl.multiple_of(k_offsets, [1, 1, 8])
    k_offsets = tl.max_contiguous(k_offsets, [1, 1, 8])
    k_offsets = tlx.require_layout(k_offsets.to(tl.int32), k_raw_async_layout, pin=False)
    k_token = tlx.buffer_load_to_local(tlx.local_view(k_raw_buffer, 0), K, k_offsets)
    tlx.async_load_commit_group([k_token])

    _attn_bwd_gqa_issue_qdo_async(
        tlx.local_view(q_buffers, 0),
        tlx.local_view(do_buffers, 0),
        tlx.local_view(lse_buffers, 0),
        tlx.local_view(delta_buffers, 0),
        Q,
        DO,
        LSE,
        Delta,
        off_h_kv,
        pid_n,
        outer_start,
        HQ,
        HK,
        N,
        D,
        BLOCK_M,
        BLOCK_N,
        OUTER_M,
        qdo_async_layout,
        stats_async_layout,
        q_batch_fits_buffer,
        IS_CAUSAL,
    )
    initial_wait = tlx.async_load_wait_group(0)
    tl.debug_barrier()

    offs_n = kv_tile_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    v_offsets = kv_offset_base + offs_n[:, None] * D + offs_d[None, :]
    v_offsets = tlx.require_layout(v_offsets.to(tl.int32), k_nm_layout, pin=False)
    v_operand = tlx.buffer_load(V, v_offsets)
    v_operand = tlx.require_layout(v_operand, k_nm_layout, pin=False)

    FRAGMENT_CHAIN: tl.constexpr = (MHA_BM32 or (HQ == 64 and HK == 8 and not IS_CAUSAL and SPLIT_Q == 1 and
                                                 ((BATCH == 16 and N == 8192) or (BATCH == 15 and N == 16384))))
    # Cache K0/K1 for MHA and selected GQA16K. Reload the other K bands.
    if MHA_BM32 or (FRAGMENT_CHAIN and N == 16384):
        k_resident_lo = tlx.local_load(tlx.local_slice(k_buffer, [0, 0], [64, D]), token=initial_wait,
                                       layout=k_md_layout, relaxed=True)
    elif FRAGMENT_CHAIN:
        k_resident_lo = None
    else:
        k_resident_lo = tlx.local_load(tlx.local_slice(k_buffer, [0, 0], [128, D]), token=initial_wait,
                                       layout=k_md_layout, relaxed=True)
    k_resident_mid = k_resident_lo
    k_resident_band6 = k_resident_lo
    # Peel the final16K outer so its refill is statically disabled; every
    # steady outer refills exactly the next64rows before the delayedbridge.
    PEEL_LAST: tl.constexpr = N == 16384
    # Keep dK fragments across phases for the selected dense shapes.
    if FRAGMENT_CHAIN:
        dk = (
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
            tlx.zeros((128, 32), tl.float32, layout=mma_nd),
        )
    else:
        dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    # Seed previous dS so the first32-row phase can use the steady bridge. The
    # zero dQ is redirected to the first tile and leaves it unchanged.
    tlx.local_store(
        tlx.local_view(ds_buffers, 1),
        tl.zeros((BLOCK_M, BLOCK_N), tl.bfloat16),
    )
    tl.debug_barrier()

    # Carry previous-phase dQ across outer64 boundaries and grouped query heads.
    PEEL_FIRST: tl.constexpr = N == 16384
    if PEEL_FIRST:
        outer_step = outer_start
        outer_stage = 0
        group_idx = outer_step // active_outer_blocks
        outer_block = first_outer_block + outer_step % active_outer_blocks
        global_outer_step = group_idx * n_outer_blocks + outer_block
        q_outer = tlx.local_view(q_buffers, outer_stage)
        do_outer = tlx.local_view(do_buffers, outer_stage)
        lse_outer = tlx.local_view(lse_buffers, outer_stage)
        delta_outer = tlx.local_view(delta_buffers, outer_stage)
        q_tiles = tlx.local_reinterpret(
            q_outer,
            tl.bfloat16,
            [2, BLOCK_M, D],
            layout=qdo_slice_smem_layout,
        )
        do_tiles = tlx.local_reinterpret(
            do_outer,
            tl.bfloat16,
            [2, BLOCK_M, D],
            layout=qdo_slice_smem_layout,
        )
        lse_tiles = tlx.local_reinterpret(
            lse_outer,
            tl.float32,
            [2, BLOCK_M],
            layout=stats_slice_smem_layout,
        )
        delta_tiles = tlx.local_reinterpret(
            delta_outer,
            tl.float32,
            [2, BLOCK_M],
            layout=stats_slice_smem_layout,
        )
        # Phase0 publishes dS slot0 while reducing previous dS slot1 into dQ.
        seed_phase0: tl.constexpr = 0
        dk, dv, v_operand = _attn_bwd_gqa_bm32_phase(
            q_tiles,
            do_tiles,
            lse_tiles,
            delta_tiles,
            ds_buffers,
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            dk,
            dv,
            DQ_ACC,
            off_h_kv,
            pid_n,
            global_outer_step,
            seed_phase0,
            first_dq_step,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
            IS_CAUSAL,
            mma_nm,
            mma_nd,
            mma_md,
            k_nm_layout,
            qt_layout,
            p_nd_layout,
            q_out_layout,
            ds_md_layout,
            k_md_layout,
            False,
            True,
            q_batch_fits_buffer,
            Q,
            DO,
            LSE,
            Delta,
            q_outer,
            do_outer,
            lse_outer,
            delta_outer,
            outer_step + 1,
            outer_step + 1 < outer_end,
            qdo_async_layout,
            stats_async_layout,
            False,
            PEEL_LAST,
            True,
            SKIP_DUMMY_DQ=True,
            FRAGMENT_CHAIN=FRAGMENT_CHAIN,
        )

        for phase in tl.static_range(1, 2):
            dk, dv, v_operand = _attn_bwd_gqa_bm32_phase(
                q_tiles,
                do_tiles,
                lse_tiles,
                delta_tiles,
                ds_buffers,
                k_buffer,
                k_resident_lo,
                k_resident_mid,
                k_resident_band6,
                v_operand,
                dk,
                dv,
                DQ_ACC,
                off_h_kv,
                pid_n,
                global_outer_step,
                phase,
                first_dq_step,
                SM_SCALE,
                HQ,
                HK,
                N,
                D,
                BLOCK_M,
                BLOCK_N,
                IS_CAUSAL,
                mma_nm,
                mma_nd,
                mma_md,
                k_nm_layout,
                qt_layout,
                p_nd_layout,
                q_out_layout,
                ds_md_layout,
                k_md_layout,
                False,
                False,
                q_batch_fits_buffer,
                Q,
                DO,
                LSE,
                Delta,
                q_outer,
                do_outer,
                lse_outer,
                delta_outer,
                outer_step + 1,
                outer_step + 1 < outer_end,
                qdo_async_layout,
                stats_async_layout,
                True,
                PEEL_LAST,
                True,
                FRAGMENT_CHAIN=FRAGMENT_CHAIN,
            )

        tlx.async_load_wait_group(0)
        tl.debug_barrier()

    for outer_step in tl.range(outer_start + 1 if PEEL_FIRST else outer_start,
                               outer_end - 1 if PEEL_LAST else outer_end, loop_unroll_factor=1):
        outer_stage = 0
        group_idx = outer_step // active_outer_blocks
        outer_block = first_outer_block + outer_step % active_outer_blocks
        global_outer_step = group_idx * n_outer_blocks + outer_block
        q_outer = tlx.local_view(q_buffers, outer_stage)
        do_outer = tlx.local_view(do_buffers, outer_stage)
        lse_outer = tlx.local_view(lse_buffers, outer_stage)
        delta_outer = tlx.local_view(delta_buffers, outer_stage)
        q_tiles = tlx.local_reinterpret(
            q_outer,
            tl.bfloat16,
            [2, BLOCK_M, D],
            layout=qdo_slice_smem_layout,
        )
        do_tiles = tlx.local_reinterpret(
            do_outer,
            tl.bfloat16,
            [2, BLOCK_M, D],
            layout=qdo_slice_smem_layout,
        )
        lse_tiles = tlx.local_reinterpret(
            lse_outer,
            tl.float32,
            [2, BLOCK_M],
            layout=stats_slice_smem_layout,
        )
        delta_tiles = tlx.local_reinterpret(
            delta_outer,
            tl.float32,
            [2, BLOCK_M],
            layout=stats_slice_smem_layout,
        )
        # Phase0 publishes dS slot0 while reducing previous dS slot1 into dQ.
        phase0: tl.constexpr = 0
        dk, dv, v_operand = _attn_bwd_gqa_bm32_phase(
            q_tiles,
            do_tiles,
            lse_tiles,
            delta_tiles,
            ds_buffers,
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            dk,
            dv,
            DQ_ACC,
            off_h_kv,
            pid_n,
            global_outer_step,
            phase0,
            first_dq_step,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
            IS_CAUSAL,
            mma_nm,
            mma_nd,
            mma_md,
            k_nm_layout,
            qt_layout,
            p_nd_layout,
            q_out_layout,
            ds_md_layout,
            k_md_layout,
            False,
            True,
            q_batch_fits_buffer,
            Q,
            DO,
            LSE,
            Delta,
            q_outer,
            do_outer,
            lse_outer,
            delta_outer,
            outer_step + 1,
            outer_step + 1 < outer_end,
            qdo_async_layout,
            stats_async_layout,
            False,
            PEEL_LAST,
            True,
            FRAGMENT_CHAIN=FRAGMENT_CHAIN,
        )

        for phase in tl.static_range(1, 2):
            dk, dv, v_operand = _attn_bwd_gqa_bm32_phase(
                q_tiles,
                do_tiles,
                lse_tiles,
                delta_tiles,
                ds_buffers,
                k_buffer,
                k_resident_lo,
                k_resident_mid,
                k_resident_band6,
                v_operand,
                dk,
                dv,
                DQ_ACC,
                off_h_kv,
                pid_n,
                global_outer_step,
                phase,
                first_dq_step,
                SM_SCALE,
                HQ,
                HK,
                N,
                D,
                BLOCK_M,
                BLOCK_N,
                IS_CAUSAL,
                mma_nm,
                mma_nd,
                mma_md,
                k_nm_layout,
                qt_layout,
                p_nd_layout,
                q_out_layout,
                ds_md_layout,
                k_md_layout,
                False,
                False,
                q_batch_fits_buffer,
                Q,
                DO,
                LSE,
                Delta,
                q_outer,
                do_outer,
                lse_outer,
                delta_outer,
                outer_step + 1,
                outer_step + 1 < outer_end,
                qdo_async_layout,
                stats_async_layout,
                True,
                PEEL_LAST,
                True,
                FRAGMENT_CHAIN=FRAGMENT_CHAIN,
            )

        tlx.async_load_wait_group(0)
        tl.debug_barrier()

    if PEEL_LAST:
        # All outer64 tiles remain in ascending order. The penultimate
        # steady outer prepared this final tile and waited before its reads.
        outer_step = outer_end - 1
        outer_stage = 0
        group_idx = outer_step // active_outer_blocks
        outer_block = first_outer_block + outer_step % active_outer_blocks
        global_outer_step = group_idx * n_outer_blocks + outer_block
        q_outer = tlx.local_view(q_buffers, outer_stage)
        do_outer = tlx.local_view(do_buffers, outer_stage)
        lse_outer = tlx.local_view(lse_buffers, outer_stage)
        delta_outer = tlx.local_view(delta_buffers, outer_stage)
        q_tiles = tlx.local_reinterpret(
            q_outer,
            tl.bfloat16,
            [2, BLOCK_M, D],
            layout=qdo_slice_smem_layout,
        )
        do_tiles = tlx.local_reinterpret(
            do_outer,
            tl.bfloat16,
            [2, BLOCK_M, D],
            layout=qdo_slice_smem_layout,
        )
        lse_tiles = tlx.local_reinterpret(
            lse_outer,
            tl.float32,
            [2, BLOCK_M],
            layout=stats_slice_smem_layout,
        )
        delta_tiles = tlx.local_reinterpret(
            delta_outer,
            tl.float32,
            [2, BLOCK_M],
            layout=stats_slice_smem_layout,
        )
        # Phase0 publishes dS slot0 while reducing previous dS slot1 into dQ.
        phase0: tl.constexpr = 0
        dk, dv, v_operand = _attn_bwd_gqa_bm32_phase(
            q_tiles,
            do_tiles,
            lse_tiles,
            delta_tiles,
            ds_buffers,
            k_buffer,
            k_resident_lo,
            k_resident_mid,
            k_resident_band6,
            v_operand,
            dk,
            dv,
            DQ_ACC,
            off_h_kv,
            pid_n,
            global_outer_step,
            phase0,
            first_dq_step,
            SM_SCALE,
            HQ,
            HK,
            N,
            D,
            BLOCK_M,
            BLOCK_N,
            IS_CAUSAL,
            mma_nm,
            mma_nd,
            mma_md,
            k_nm_layout,
            qt_layout,
            p_nd_layout,
            q_out_layout,
            ds_md_layout,
            k_md_layout,
            False,
            True,
            q_batch_fits_buffer,
            Q,
            DO,
            LSE,
            Delta,
            q_outer,
            do_outer,
            lse_outer,
            delta_outer,
            outer_step + 1,
            outer_step + 1 < outer_end,
            qdo_async_layout,
            stats_async_layout,
            False,
            True,
            False,
            FRAGMENT_CHAIN=FRAGMENT_CHAIN,
        )

        for phase in tl.static_range(1, 2):
            dk, dv, v_operand = _attn_bwd_gqa_bm32_phase(
                q_tiles,
                do_tiles,
                lse_tiles,
                delta_tiles,
                ds_buffers,
                k_buffer,
                k_resident_lo,
                k_resident_mid,
                k_resident_band6,
                v_operand,
                dk,
                dv,
                DQ_ACC,
                off_h_kv,
                pid_n,
                global_outer_step,
                phase,
                first_dq_step,
                SM_SCALE,
                HQ,
                HK,
                N,
                D,
                BLOCK_M,
                BLOCK_N,
                IS_CAUSAL,
                mma_nm,
                mma_nd,
                mma_md,
                k_nm_layout,
                qt_layout,
                p_nd_layout,
                q_out_layout,
                ds_md_layout,
                k_md_layout,
                False,
                False,
                q_batch_fits_buffer,
                Q,
                DO,
                LSE,
                Delta,
                q_outer,
                do_outer,
                lse_outer,
                delta_outer,
                outer_step + 1,
                outer_step + 1 < outer_end,
                qdo_async_layout,
                stats_async_layout,
                True,
                True,
                False,
                FRAGMENT_CHAIN=FRAGMENT_CHAIN,
            )

        tlx.async_load_wait_group(0)
        tl.debug_barrier()

    # The final32-row dS tile has no following dK to overlap its dQ chain.
    dq, v_operand = _attn_bwd_gqa_bm32_dq(
        tlx.local_view(ds_buffers, 1),
        k_buffer,
        k_resident_lo,
        k_resident_mid,
        k_resident_band6,
        v_operand,
        mma_md,
        ds_md_layout,
        k_md_layout,
        k_nm_layout,
        None,
    )
    _attn_bwd_opt_gqa_store_dq_native(
        dq,
        DQ_ACC,
        off_h_kv,
        outer_end * 2 - 1,
        SM_SCALE,
        HQ,
        HK,
        N,
        D,
        BLOCK_M,
        mma_md,
        q_batch_fits_buffer,
    )
    tlx.async_load_wait_group(0)

    if FRAGMENT_CHAIN:
        # Commit all eight FP32 dK fragments before the output store.
        c00, c10, c01, c11, c02, c12, c03, c13 = tlx.amd_mfma_commit(dk)
        row0 = tl.cat(tl.cat(c00, c01, dim=1), tl.cat(c02, c03, dim=1), dim=1)
        row1 = tl.cat(tl.cat(c10, c11, dim=1), tl.cat(c12, c13, dim=1), dim=1)
        dk = tlx.require_layout(tl.cat(row0, row1, dim=0), mma_nd, pin=False)

    # Store the unique dK/dV tile after every query head in the group has
    # contributed.
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    dk = tl.reshape(dk, (2, 2, 2, 2, 16, D))
    dk = tl.permute(dk, (0, 3, 1, 2, 4, 5))
    dk = tl.reshape(dk, (BLOCK_N, D))
    dk = tlx.require_layout(dk, kv_native_layout, pin=False)
    dk = dk * SM_SCALE
    store_n = kv_tile_n + tlx.rematerialized_range(0, BLOCK_N, 30)
    store_d = tlx.rematerialized_range(0, D, 31)
    key_offsets = kv_offset_base + store_n[:, None] * D + store_d[None, :]
    key_offsets = tlx.require_layout(key_offsets.to(tl.int32), kv_native_layout, pin=False)
    tlx.buffer_store(dk.to(tl.bfloat16), DK, key_offsets)

    # dK is dead before constructing the dV view, so its temporary registers
    # are available to the dV epilogue.
    dv = tl.reshape(dv, (2, 2, 2, 2, 16, D))
    dv = tl.permute(dv, (0, 3, 1, 2, 4, 5))
    dv = tl.reshape(dv, (BLOCK_N, D))
    dv = tlx.require_layout(dv, kv_native_layout, pin=False)
    tlx.buffer_store(dv.to(tl.bfloat16), DV, key_offsets)


@triton.jit
def _attn_bwd_split_q_reduce_kernel(
    DK_PARTIAL,
    DV_PARTIAL,
    DK,
    DV,
    ELEMENTS: tl.constexpr,
    SPLIT_Q: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
):
    """Combine FP32 partials, rounding dK/dV only after all splits contribute."""
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    dk = tl.full((BLOCK, ), 0, tl.float32)
    dv = tl.full((BLOCK, ), 0, tl.float32)
    # Bound register use even for one-outer-tile chunks at long sequence lengths.
    for start in range(tl.cdiv(SPLIT_Q, SPLIT_BLOCK)):
        splits = start * SPLIT_BLOCK + tl.arange(0, SPLIT_BLOCK)
        partial_offsets = splits.to(tl.int64)[:, None] * ELEMENTS + offsets[None, :]
        mask = (splits[:, None] < SPLIT_Q) & (offsets[None, :] < ELEMENTS)
        dk += tl.sum(tl.load(DK_PARTIAL + partial_offsets, mask=mask, other=0), axis=0)
        dv += tl.sum(tl.load(DV_PARTIAL + partial_offsets, mask=mask, other=0), axis=0)
    tl.store(DK + offsets, dk, offsets < ELEMENTS)
    tl.store(DV + offsets, dv, offsets < ELEMENTS)


@triton.jit
def _attn_bwd_split_q_bf16_reduce_kernel(
    DK_PARTIAL,
    DV_PARTIAL,
    DK,
    DV,
    ELEMENTS: tl.constexpr,
    SPLIT_Q: tl.constexpr,
    BLOCK: tl.constexpr,
    BYPASS_L1: tl.constexpr = False,
):
    """Add BF16 partition gradients in FP32 before the final BF16 conversion."""

    tl.static_assert(BLOCK == 2048 and ELEMENTS % BLOCK == 0 and SPLIT_Q == 4)
    # Each CTA reduces 2,048 elements with eight elements per lane across four waves.
    layout: tl.constexpr = tlx.layout(shape=((64, 4), (8, BLOCK // 2048)), stride=((8, 512), (1, 2048)))
    offsets = tlx.require_layout(tl.arange(0, BLOCK).to(tl.int32), layout, pin=False)
    base = tl.program_id(0).to(tl.int64) * BLOCK
    dk = tlx.zeros((BLOCK, ), tl.float32, layout=layout)
    dv = tlx.zeros((BLOCK, ), tl.float32, layout=layout)
    for split in tl.static_range(SPLIT_Q):
        part = base + split * ELEMENTS
        dk = dk + tlx.buffer_load(DK_PARTIAL + part, offsets, cache=".cg" if BYPASS_L1 else "").to(tl.float32)
        dv = dv + tlx.buffer_load(DV_PARTIAL + part, offsets, cache=".cg" if BYPASS_L1 else "").to(tl.float32)
    tlx.buffer_store(dk.to(DK.dtype.element_ty), DK + base, offsets)
    tlx.buffer_store(dv.to(DV.dtype.element_ty), DV + base, offsets)


def _validate_split_q(split_q, total_outer_steps=None):
    if isinstance(split_q, bool) or not isinstance(split_q, int) or split_q < 1:
        raise ValueError("split_q must be a positive integer")
    if total_outer_steps is not None and split_q > total_outer_steps:
        raise ValueError(f"split_q must be <= {total_outer_steps} outer64 steps")


_GQA_LONG_BM16_SHAPES = ((16, 64, 8, 8192, 128), (15, 64, 8, 16384, 128))
_MHA_SCORE_CACHE_SHAPES = tuple((16, 16, 16, n, 128) for n in (1024, 2048, 4096, 8192, 16384))


def _select_optimized_d128_interleaved_dispatch(shape=None, causal=False, split_q=None):
    """Resolve a manual split or the conservative automatic schedule."""
    if shape is not None and not _is_supported_gqa_shape(shape):
        raise ValueError("split-query dispatch requires a supported D128 GQA shape")
    total_outer_steps = None if shape is None else (shape[1] // shape[2]) * (shape[3] // 64)
    if split_q is None:
        # These causal shapes assign two complete query heads to each KV-tile owner.
        split_q = 4 if causal and shape in ((16, 64, 8, 2048, 128), (16, 64, 8, 4096, 128), (16, 64, 8, 8192, 128),
                                            (15, 64, 8, 16384, 128)) else 1
        if shape is not None and not causal:
            batch, hq, hk, n_ctx, head_dim = shape
            base_workgroups = batch * hk * triton.cdiv(n_ctx, 256)
            # Measured sparse grids benefit from about 256 workgroups. Limit
            # automatic splitting to the measured occupancy range and bound
            # the two FP32 partial-gradient buffers to 64 MiB. Keep at least
            # four outer64 iterations per split to amortize launch/reduction work.
            if base_workgroups <= 64:
                target_workgroups = 256
                max_splits = 32
                max_workspace_bytes = 64 * 1024 * 1024
                bytes_per_split = 2 * batch * hk * n_ctx * head_dim * 4
                split_q = max(
                    1,
                    min(
                        triton.cdiv(target_workgroups, base_workgroups),
                        max_splits,
                        max(1, total_outer_steps // 4),
                        max_workspace_bytes // bytes_per_split,
                    ))
    _validate_split_q(split_q, total_outer_steps)
    if causal and split_q != 1 and (shape is None or (shape[1] // shape[2]) % split_q != 0):
        raise ValueError("causal query partitions must contain complete query heads")
    # The measured GQA8K/16K shapes use the BM16 kernel, like every measured MHA shape.
    measured_gqa_long_bm16 = shape in _GQA_LONG_BM16_SHAPES and split_q == 1
    long_gqa = (shape is not None and not causal and shape[1] > shape[2] and shape[3] >= 8192 and split_q == 1
                and not measured_gqa_long_bm16)
    measured_mha = shape in _MHA_SCORE_CACHE_SHAPES and split_q == 1
    short_gqa = (shape is not None and shape[1] > shape[2] and shape[3] <= 4096 and (split_q == 1 or causal))
    long_8k = long_gqa and shape[3] == 8192
    measured_gqa8k = shape == (16, 64, 8, 8192, 128) and not causal and split_q == 1
    precise_mha16k = shape == (16, 16, 16, 16384, 128) and split_q == 1
    regalloc = _d128_regalloc_options()
    # Causal MHA2K and MHA16K use priority allocation by default.
    priority_default = "1" if (_is_short_causal_mha(shape, causal, split_q) and shape[3] == 2048) or (
        causal and shape == (16, 16, 16, 16384, 128) and split_q == 1) else "0"
    regalloc["regclass_priority_trumps_globalness"] = os.environ.get(_D128_REGCLASS_PRIORITY_ENV,
                                                                     priority_default) == "1"
    # The causal MHA1K route enables instruction sinking to avoid spills.
    # Other measured BM16 shapes disable instruction sinking.
    # Measured MHA and BM16 GQA8K/16K shapes disable reverse assignment.
    # Unmeasured BM32 GQA8K shapes also disable reverse assignment.
    # Explicit environment settings override these defaults.
    reverse_default = "0" if (causal or
                              (long_8k and not measured_gqa8k) or measured_mha or measured_gqa_long_bm16) else "1"
    sink_default = "0" if (short_gqa or long_8k or measured_mha or measured_gqa_long_bm16) else "1"
    if _is_short_causal_mha(shape, causal, split_q) and shape[3] == 1024:
        sink_default = "1"
    regalloc["reverse_local_assignment"] = os.environ.get(_D128_REVERSE_LOCAL_ENV, reverse_default) == "1"
    regalloc["sink_insts_to_avoid_spills"] = os.environ.get(_D128_SINK_INSTS_ENV, sink_default) == "1"
    folded_causal = causal and split_q == 1 and shape in ((16, 16, 16, 1024, 128), (16, 16, 16, 2048, 128),
                                                          (16, 64, 8, 1024, 128), (16, 64, 8, 8192, 128))
    main_entry = (_attn_bwd_dkdv_dq_d128_gqa_folded_kernel if folded_causal else
                  _attn_bwd_dkdv_dq_d128_gqa_bm32_kernel if long_gqa else _attn_bwd_dkdv_dq_d128_gqa_optimized_kernel)
    return _D128InterleavedDispatch(
        main_entry=main_entry,
        owner_dq=folded_causal and shape == (16, 16, 16, 1024, 128),
        block_m=32 if long_gqa else 16,
        block_n=256,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
        convert_entry=(_attn_bwd_dq_native_tail_quarter_inplace_convert_kernel
                       if causal and precise_mha16k else _attn_bwd_dq_native_planes2_convert_kernel
                       if precise_mha16k else _attn_bwd_dq_native_optimized_convert_kernel),
        convert_block_m=128,
        convert_num_warps=4,
        split_q=split_q,
        disable_unclustered_high_rp_reschedule=_is_short_causal_mha(shape, causal, split_q),
        bf16_kv_partials=(causal and split_q == 4 and shape in ((16, 64, 8, 2048, 128), (16, 64, 8, 4096, 128),
                                                                (16, 64, 8, 8192, 128), (15, 64, 8, 16384, 128))),
        **regalloc,
    )


def _run_bwd_d128_gqa_optimized(
    q,
    k,
    v,
    do,
    lse,
    delta,
    dq_acc,
    dq,
    dk,
    dv,
    sm_scale,
    causal,
    split_q=1,
    dq_tail_acc=None,
):
    batch, hq, n_ctx, head_dim = q.shape
    hk = k.shape[1]
    assert _is_supported_gqa_shape((batch, hq, hk, n_ctx, head_dim))
    dispatch = _select_optimized_d128_interleaved_dispatch((batch, hq, hk, n_ctx, head_dim), causal, split_q)
    split_q = dispatch.split_q
    precise_mha16k = dispatch.convert_entry in (_attn_bwd_dq_native_planes2_convert_kernel,
                                                _attn_bwd_dq_native_tail_quarter_inplace_convert_kernel)
    if dispatch.convert_entry is _attn_bwd_dq_native_tail_quarter_inplace_convert_kernel:
        _validate_dq_tail_accumulator(q, dq_tail_acc)
    expected_shape = _d128_dq_accumulator_shape(q, dispatch)
    expected_dtype = q.dtype
    if (tuple(dq_acc.shape) != expected_shape or dq_acc.dtype != expected_dtype or dq_acc.device != q.device
            or not dq_acc.is_contiguous()):
        raise ValueError("dQ accumulator shape, dtype, device, or strides do not match dispatch")
    if split_q == 1:
        dk_partial, dv_partial = dk, dv
    else:
        partial_shape = (split_q, batch, hk, n_ctx, head_dim)
        # Selected causal partitions round each complete two-head gradient to BF16.
        # The reducer adds these partition gradients in FP32.
        partial_dtype = torch.bfloat16 if dispatch.bf16_kv_partials else torch.float32
        dk_partial = torch.empty(partial_shape, device=q.device, dtype=partial_dtype)
        dv_partial = torch.empty_like(dk_partial)
    # Fuse conversion only when the output reuses the accumulator.
    owner_dq = dq is dq_acc and _is_causal_mha1k_owner_dispatch((batch, hq, hk, n_ctx, head_dim), causal, dispatch)
    main_kwargs = {}
    if dq_tail_acc is not None:
        main_kwargs["DQ_TAIL_ACC"] = dq_tail_acc
    if dispatch.main_entry is _attn_bwd_dkdv_dq_d128_gqa_folded_kernel:
        fold_programs = _d128_causal_fold_programs((batch, hq, hk, n_ctx, head_dim))
        grid = (fold_programs, )
        main_kwargs["FOLD_PROGRAMS"] = fold_programs
        if owner_dq:
            main_kwargs["FUSE_DQ_CONVERT"] = True
    else:
        # Causal grids fold head and partition IDs into dimension zero.
        grid = ((hk * split_q, triton.cdiv(n_ctx, dispatch.block_n), batch) if causal else
                (hk, triton.cdiv(n_ctx, dispatch.block_n), batch * split_q))
    if dispatch.disable_unclustered_high_rp_reschedule:
        main_kwargs["disable_unclustered_high_rp_reschedule"] = True
    if _disables_mfma_anti_hints((batch, hq, hk, n_ctx, head_dim), causal):
        # Remove once LLVM allocates these kernels without scratch.
        main_kwargs["llvm_cl_opts"] = (("amdgpu-anti-hints", "false"), ("greedy-compact-slot-indexes", "false"))
    dispatch.main_entry[grid](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq_acc,
        dk_partial,
        dv_partial,
        SM_SCALE=sm_scale,
        BATCH=batch,
        SPLIT_Q=split_q,
        IS_CAUSAL=causal,
        HQ=hq,
        HK=hk,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=dispatch.block_m,
        BLOCK_N=dispatch.block_n,
        num_warps=dispatch.num_warps,
        num_stages=dispatch.num_stages,
        matrix_instr_nonkdim=dispatch.matrix_instr_nonkdim,
        # The source bridge directly emits fragmented persistent current-dK
        # and transient delayed-dQ MFMAs. The chains read different alternating
        # dS stages, so they are independent and can be interleaved. No TTGIR
        # dot preset is needed because the bridge contains scheduled fragments
        # rather than a pair of ordinary tt.dot operations.
        # Interleaved sinking is enabled by default; the environment can
        # override it independently of the other register-allocation options.
        reverse_local_assignment=dispatch.reverse_local_assignment,
        sink_insts_to_avoid_spills=dispatch.sink_insts_to_avoid_spills,
        regclass_priority_trumps_globalness=dispatch.regclass_priority_trumps_globalness,
        **main_kwargs,
    )
    if owner_dq:
        return
    if split_q > 1:
        elements = batch * hk * n_ctx * head_dim
        if dispatch.bf16_kv_partials:
            _attn_bwd_split_q_bf16_reduce_kernel[(triton.cdiv(elements, 2048), )](
                dk_partial,
                dv_partial,
                dk,
                dv,
                ELEMENTS=elements,
                SPLIT_Q=split_q,
                BLOCK=2048,
                BYPASS_L1=causal and (batch, hq, hk, n_ctx, head_dim) == (16, 64, 8, 2048, 128),
                num_warps=4,
            )
        else:
            _attn_bwd_split_q_reduce_kernel[(triton.cdiv(elements, 1024), )](
                dk_partial,
                dv_partial,
                dk,
                dv,
                ELEMENTS=elements,
                SPLIT_Q=split_q,
                BLOCK=1024,
                SPLIT_BLOCK=min(16, triton.next_power_of_2(split_q)),
                num_warps=4,
            )
    convert_kwargs = ({"PLANE_ELEMENTS": batch * hq * n_ctx * head_dim} if precise_mha16k else {})
    if dq_tail_acc is not None:
        convert_kwargs["DQ_TAIL_ACC"] = dq_tail_acc
    if (_is_short_causal_mha((batch, hq, hk, n_ctx, head_dim), causal, split_q)
            or (causal and split_q == 1 and (batch, hq, hk, n_ctx, head_dim) == (16, 64, 8, 1024, 128))):
        convert_kwargs["WIDE_LOADS"] = True
    dispatch.convert_entry[(triton.cdiv(n_ctx, dispatch.convert_block_m), batch * hq)](
        dq_acc,
        dq,
        N=n_ctx,
        D=head_dim,
        BLOCK_M=dispatch.convert_block_m,
        num_warps=dispatch.convert_num_warps,
        matrix_instr_nonkdim=dispatch.matrix_instr_nonkdim,
        **convert_kwargs,
    )


_PR2709_OPTIMIZED_SHAPES = frozenset({
    (16, 64, 8, 1024, 128),
    (16, 64, 8, 2048, 128),
    (16, 64, 8, 4096, 128),
    (16, 64, 8, 8192, 128),
    (15, 64, 8, 16384, 128),
    (16, 16, 16, 1024, 128),
    (16, 16, 16, 2048, 128),
    (16, 16, 16, 4096, 128),
    (16, 16, 16, 8192, 128),
    (16, 16, 16, 16384, 128),
})


def _select_d128_interleaved_dispatch(q_shape=None, k_shape=None, causal=False, *, split_q=None):
    """Select optimized dense shapes and preserve the original fallback routes."""
    if split_q is not None:
        _validate_split_q(split_q)
    shape = None
    if q_shape is not None and k_shape is not None:
        q_shape, k_shape = tuple(q_shape), tuple(k_shape)
        if len(q_shape) == 4 and len(k_shape) == 4 and k_shape[0] == q_shape[0] and k_shape[2:] == q_shape[2:]:
            shape = (q_shape[0], q_shape[1], k_shape[1], q_shape[2], q_shape[3])
    supported = shape is not None and _is_supported_gqa_shape(shape)
    sparse_grid = supported and shape[0] * shape[2] * triton.cdiv(shape[3], 256) <= 64
    if supported and ((not causal and (split_q is not None or sparse_grid)) or shape in _PR2709_OPTIMIZED_SHAPES):
        return _select_optimized_d128_interleaved_dispatch(shape, causal, split_q)
    if split_q is not None and split_q != 1:
        raise ValueError("split_q > 1 requires non-causal D128 attention")
    return _select_original_d128_interleaved_dispatch(q_shape, k_shape, causal)


def _optimized_gqa_uses_log2_lse(dispatch, shape, causal):
    """Match the optimized kernel's score-cache specializations that read log2 LSE."""
    return (dispatch.main_entry
            in (_attn_bwd_dkdv_dq_d128_gqa_optimized_kernel, _attn_bwd_dkdv_dq_d128_gqa_folded_kernel)
            and dispatch.block_m == 16 and dispatch.block_n == 256 and (dispatch.split_q == 1 or causal)
            and tuple(shape) in ((16, 64, 8, 1024, 128), (16, 64, 8, 2048, 128),
                                 (16, 64, 8, 4096, 128), *_GQA_LONG_BM16_SHAPES, *_MHA_SCORE_CACHE_SHAPES))


def _d128_dq_accumulator_shape(q, dispatch):
    if dispatch.convert_entry is _attn_bwd_dq_native_planes2_convert_kernel:
        return (2, *q.shape)
    return tuple(q.shape)


def _allocate_dq_accumulator(q, k, causal=False, split_q=None):
    """Allocate the first accumulator required by the selected conversion kernel."""
    dispatch = _select_d128_interleaved_dispatch(q.shape, k.shape, causal, split_q=split_q)
    if dispatch.convert_entry is _attn_bwd_dq_native_planes2_convert_kernel:
        return torch.zeros(_d128_dq_accumulator_shape(q, dispatch), device=q.device, dtype=q.dtype)
    shape = (q.shape[0], q.shape[1], k.shape[1], q.shape[2], q.shape[3])
    if (_is_short_causal_mha(shape, causal, dispatch.split_q) or _uses_fused_dq_preprocess(shape, causal)):
        return torch.empty_like(q)
    return torch.zeros_like(q)


def _validate_dq_tail_accumulator(q, dq_tail_acc):
    if (dq_tail_acc is None or tuple(dq_tail_acc.shape) != (q.numel() // 4, ) or dq_tail_acc.dtype != q.dtype
            or dq_tail_acc.device != q.device or not dq_tail_acc.is_contiguous()):
        raise ValueError("dQ tail accumulator shape, dtype, device, or strides do not match dispatch")


def _allocate_dq_tail_accumulator(q, dispatch):
    """Allocate temporary native storage for the final query quarter."""
    if dispatch.convert_entry is _attn_bwd_dq_native_tail_quarter_inplace_convert_kernel:
        return q.new_empty((q.numel() // 4, ))
    return None


def _run_bwd_d128_gqa(q, k, v, do, lse, delta, dq_acc, dq, dk, dv, sm_scale, causal, split_q=None, dq_tail_acc=None):
    dispatch = _select_d128_interleaved_dispatch(q.shape, k.shape, causal, split_q=split_q)
    expected_shape = _d128_dq_accumulator_shape(q, dispatch)
    if (tuple(dq_acc.shape) != expected_shape or dq_acc.dtype != q.dtype or dq_acc.device != q.device
            or not dq_acc.is_contiguous()):
        raise ValueError("dQ accumulator shape, dtype, device, or strides do not match dispatch")
    if dispatch.convert_entry is _attn_bwd_dq_native_tail_quarter_inplace_convert_kernel:
        _validate_dq_tail_accumulator(q, dq_tail_acc)
    if dispatch.main_entry in (_attn_bwd_dkdv_dq_d128_gqa_optimized_kernel, _attn_bwd_dkdv_dq_d128_gqa_folded_kernel,
                               _attn_bwd_dkdv_dq_d128_gqa_bm32_kernel):
        return _run_bwd_d128_gqa_optimized(q, k, v, do, lse, delta, dq_acc, dq, dk, dv, sm_scale, causal,
                                           dispatch.split_q, dq_tail_acc=dq_tail_acc)
    return _run_bwd_d128_gqa_original(q, k, v, do, lse, delta, dq_acc, dq, dk, dv, sm_scale, causal)


def _validate_d64_sm_scale(sm_scale):
    try:
        value = float(sm_scale)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("D64 sm_scale must be finite and nonzero") from None
    if not math.isfinite(value) or value == 0.0:
        raise ValueError("D64 sm_scale must be finite and nonzero")
    return value


def _is_d64_scheduled_causal_eligible(
    q_shape,
    k_shape,
    causal,
    *,
    arch,
    cu_count,
    sm_scale,
    bases_aligned_16,
):
    if not _is_supported_d64_shape(q_shape, k_shape) or not causal:
        return False
    if arch is None or not arch.startswith("gfx950"):
        return False
    if cu_count is None or cu_count < 1 or not bases_aligned_16:
        return False
    try:
        scale = float(sm_scale)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(scale) or scale <= 0.0:
        return False

    batch, hq, sq, _d = q_shape
    _k_batch, hkv, skv, _k_d = k_shape
    if sq > skv or sq % 64 != 0 or skv % 64 != 0:
        return False
    if math.log(skv) > scale * _D64_RECIP_LSE_ENTROPY_LIMIT:
        return False
    group_size = hq // hkv
    if group_size == 1:
        if sq < 4096 or skv < 4096:
            return False
    elif group_size == 8:
        if sq < 1024 or skv < 1024 or skv % 128 != 0:
            return False
    else:
        return False

    owner_rows = _d64_selected_causal_owner_rows(sq, skv, group_size)
    if batch * hq * triton.cdiv(sq, owner_rows) < 2 * cu_count:
        return False
    if group_size == 8:
        producer_owners = batch * hkv * 4 * triton.cdiv(skv, 128)
    else:
        producer_owners = batch * hkv * triton.cdiv(skv, 64)
    return producer_owners >= 2 * cu_count


def _select_d64_dispatch(
    q_shape,
    k_shape,
    causal,
    *,
    arch=None,
    cu_count=None,
    sm_scale=None,
    bases_aligned_16=False,
):
    """Select D64 ownership from tensor shape and device structure."""
    if not _is_supported_d64_shape(q_shape, k_shape):
        raise ValueError(f"unsupported D64 dispatch shapes q={q_shape}, k={k_shape}")
    _batch, _hq, sq, _d = q_shape
    _k_batch, hkv, skv, _k_d = k_shape
    group_size = _hq // hkv
    if not causal:
        fused = _is_d64_fused_n256_eligible(q_shape, k_shape, causal, arch=arch, cu_count=cu_count)
        # Fused GQA8 owners loop over their query-head group when the grouped grid still fills at least one wave
        # without a nearly empty tail (2x32/4x16K: 1.03x). Otherwise each query head writes dK/dV partials that a
        # reduction sums: grouping 1x16/2x4K into 32 programs runs 0.15x.
        grouped_programs = _batch * hkv * triton.cdiv(skv, 256)
        grouped = (fused and group_size == 8 and grouped_programs >= cu_count
                   and _d64_fills_device_waves(grouped_programs, cu_count))
        return _D64Dispatch(
            "noncausal_fused_n256" if fused else "noncausal_direct_n256",
            owner_rows=32,
            key_rows=256,
            kv_splits=8 if group_size == 8 and not grouped else 1,
        )
    if _is_d64_fused_causal_eligible(q_shape, k_shape, causal, arch=arch, cu_count=cu_count, sm_scale=sm_scale):
        return _D64Dispatch("causal_fused_n256", owner_rows=32, key_rows=256, kv_splits=1)
    if sq == skv and sq >= 16384 and sq % 256 == 0:
        retained = _D64Dispatch(
            "causal_m256",
            owner_rows=256,
            key_rows=32,
            kv_splits=4 if group_size == 8 else 1,
        )
    else:
        retained = _D64Dispatch(
            "causal_m192",
            owner_rows=192,
            key_rows=32 if sq == skv else 64,
            kv_splits=4 if group_size == 8 else 1,
        )
    if not _is_d64_scheduled_causal_eligible(
            q_shape,
            k_shape,
            causal,
            arch=arch,
            cu_count=cu_count,
            sm_scale=sm_scale,
            bases_aligned_16=bases_aligned_16,
    ):
        return retained

    owner_rows = _d64_selected_causal_owner_rows(sq, skv, group_size)
    dq_logical_n = _d64_selected_causal_logical_n(sq, skv, group_size)
    dq_use_xcd = _d64_use_dq_xcd(_batch, hkv, sq, skv, owner_rows)
    dq_launches = _d64_dq_launch_plan(
        _batch,
        _hq,
        hkv,
        sq,
        skv,
        owner_rows,
        cu_count,
        True,
    )
    if group_size == 8:
        grid_mode, cyclic_query_split = _d64_gqa_grid_policy(_batch, hkv, sq, skv, cu_count)
        return _D64Dispatch(
            "causal_scheduled_gqa8",
            owner_rows=owner_rows,
            key_rows=128,
            kv_splits=_D64_CAUSAL_GQA8_KV_SPLITS,
            selected_causal=True,
            stat_mode=_D64_GQA_SIGNED,
            dq_logical_n=dq_logical_n,
            dq_use_xcd=dq_use_xcd,
            dq_launches=dq_launches,
            gqa_grid_mode=grid_mode,
            cyclic_query_split=cyclic_query_split,
            dkdv_lifetime=_d64_gqa_lifetime(sq, skv),
        )
    return _D64Dispatch(
        "causal_scheduled_mha",
        owner_rows=owner_rows,
        key_rows=64,
        kv_splits=1,
        selected_causal=True,
        stat_mode=_D64_MHA_POSITIVE,
        dq_logical_n=dq_logical_n,
        dq_use_xcd=dq_use_xcd,
        dq_launches=dq_launches,
    )


def _d64_causal_stat_values(o, do, lse, sm_scale, stat_mode):
    positive = torch.sum(o.float() * do.float(), dim=-1)
    if stat_mode == _D64_MHA_POSITIVE:
        return positive, None
    if stat_mode == _D64_GQA_SIGNED:
        return -positive, -lse.float() * math.log2(math.e)
    raise ValueError(f"unknown D64 stat mode {stat_mode!r}")


def _d64_causal_owner_interval(physical_owner, sq, owner_rows):
    owners = triton.cdiv(sq, owner_rows)
    if not 0 <= physical_owner < owners:
        raise ValueError("physical owner is outside the dQ grid")
    pad = owners * owner_rows - sq
    reverse_owner = owners - 1 - physical_owner
    raw = reverse_owner * owner_rows
    return max(raw - pad, 0), min(raw + owner_rows - pad, sq)


def _d64_use_dq_xcd(batch, hkv, sq, skv, owner_rows):
    single_fragment_tail = (owner_rows == 192 and sq == skv and sq % 192 == 64 and 4096 <= sq < 5120 and hkv % 8 == 0)
    return (batch * hkv) % 8 == 0 and not single_fragment_tail


def _d64_gqa_grid_policy(batch, hkv, sq, skv, cu_count):
    cyclic = (sq == skv and skv >= 16384 and batch * hkv * 4 >= cu_count and (batch * hkv) % 8 == 0)
    if cyclic:
        return _D64_GQA_XCD_N_FAST, True
    if (batch * hkv) % 8 != 0:
        return _D64_GQA_SPLIT_FAST, cyclic
    return _D64_GQA_XCD, False


def _d64_decode_gqa_pid(pid, batch, hkv, skv, grid_mode):
    nt = triton.cdiv(skv, 128)
    value = pid
    if grid_mode == _D64_GQA_SPLIT_FAST:
        split = value % 4
        value //= 4
        out_hkv = value % hkv
        value //= hkv
        n = value % nt
        out_batch = value // nt
        return out_batch, out_hkv, split, n
    xcd = value % 8
    value //= 8
    if grid_mode == _D64_GQA_XCD_N_FAST:
        n = value % nt
        value //= nt
        split = value % 4
        bkv_group = value // 4
    elif grid_mode == _D64_GQA_XCD:
        split = value % 4
        value //= 4
        n = value % nt
        bkv_group = value // nt
    else:
        raise ValueError(f"unknown GQA grid mode {grid_mode!r}")
    bkv = bkv_group * 8 + xcd
    return bkv // hkv, bkv % hkv, split, n


def _d64_causal_physical_frontier(n0, sq, skv, block_m, block_n):
    diff = skv - sq
    start_m_blk = max((n0 - diff) // block_m, 0)
    masked = tuple(m_blk for m_blk in range(start_m_blk, triton.cdiv(sq, block_m))
                   if n0 + block_n - 1 > m_blk * block_m + diff)
    return start_m_blk, masked


def _d64_gqa_split_ownership(split, query_blocks, cyclic):
    if not 0 <= split < 4:
        raise ValueError("GQA split must be in [0, 4)")
    if cyclic:
        return tuple((head, m_blk) for head in range(8) for m_blk in range(query_blocks) if m_blk % 4 == split)
    return tuple((head, m_blk) for head in (2 * split, 2 * split + 1) for m_blk in range(query_blocks))


def _d64_gqa_lifetime(sq, skv):
    if skv > sq:
        # Shallow rectangles retain the D32 peel for their frequently odd
        # bottom-right frontier.  At two or more query lengths, the longer
        # recurrence amortizes full-width D64 ownership and avoids the D32
        # split/join schedule without increasing the compiled VGPR footprint.
        if skv < 2 * sq:
            return _D64_GQA_INTERLEAVED_D32
        return _D64_GQA_DIRECT_D64
    if sq == skv and sq >= 1024:
        # Four-tile statistics staging amortizes the full-width recurrence
        # across square walks while avoiding the D32 split/join epilogue.
        return _D64_GQA_DIRECT_D64
    raise ValueError("selected GQA8 shape has no lifetime mode")


def _d64_decode_dq_pid(
    pid,
    batch,
    hq,
    hkv,
    launch_tiles,
    use_xcd,
    owner_pid_base=0,
):
    group = hq // hkv
    value = pid
    if use_xcd:
        xcd = value % 8
        value //= 8
        q_in_group = value % group
        value //= group
        local_owner = value % launch_tiles
        bkv_group = value // launch_tiles
        bkv = bkv_group * 8 + xcd
        out_hkv = bkv % hkv
        out_batch = bkv // hkv
    else:
        out_hkv = value % hkv
        value //= hkv
        q_in_group = value % group
        value //= group
        local_owner = value % launch_tiles
        out_batch = value // launch_tiles
    return out_batch, out_hkv * group + q_in_group, owner_pid_base + local_owner


def _d64_encode_dq_pid(
    batch_id,
    hq_id,
    physical_owner,
    batch,
    hq,
    hkv,
    launch_tiles,
    use_xcd,
    owner_pid_base=0,
):
    group = hq // hkv
    hkv_id, q_in_group = divmod(hq_id, group)
    local_owner = physical_owner - owner_pid_base
    if use_xcd:
        bkv = batch_id * hkv + hkv_id
        bkv_group, xcd = divmod(bkv, 8)
        return (((bkv_group * launch_tiles + local_owner) * group + q_in_group) * 8 + xcd)
    return ((batch_id * launch_tiles + local_owner) * group + q_in_group) * hkv + hkv_id


def _d64_dq_launch_plan(
    batch,
    hq,
    hkv,
    sq,
    skv,
    owner_rows,
    cu_count,
    host_skip_owner_tail,
):
    owners = triton.cdiv(sq, owner_rows)
    fragments = owner_rows // 64
    use_xcd = _d64_use_dq_xcd(batch, hkv, sq, skv, owner_rows)
    peel = (owner_rows == 192 and sq >= 8192 and use_xcd and batch * hq >= cu_count and host_skip_owner_tail
            and sq % 192 == 128 and owners > 1)
    if peel:
        return (
            _D64DQLaunch(owners - 1, False, 0, owners - 1, 3, 0),
            _D64DQLaunch(1, False, owners - 1, 1, 2, 192),
        )
    return (_D64DQLaunch(owners, host_skip_owner_tail, 0, 0, fragments, 0), )


# These intentionally duplicate the scalar formulas in the JIT kernels as
# host-testable Python reference models.  Keep them separate: sharing helpers
# across ordinary Python and TLX JIT control flow would blur that boundary.
def _d64_causal_dq_key_blocks(owner_start, owner_rows, sq, skv, block_n):
    """Python reference model for the JIT dQ bottom-right key frontier."""
    return min(skv, owner_start + owner_rows + skv - sq + block_n - 1) // block_n


def _d64_causal_dkdv_first_query_block(key_start, sq, skv, block_m):
    """Python reference model for the JIT dK/dV bottom-right query frontier."""
    return max(0, key_start - (skv - sq)) // block_m


def _d64_causal_triangular_tail_schedule(owner_fragments, valid_fragments, tail_step):
    """Python reference for one uniform causal-tail fragment visit."""
    return tuple("skip" if fragment < tail_step or fragment >= valid_fragments else "masked" if fragment ==
                 tail_step else "unmasked" for fragment in range(owner_fragments))


@triton.jit
def _attn_bwd_d64_fused_n256_update(
    q_t,
    do_t,
    q_nd,
    do_nd,
    k_nm,
    kt_dm,
    v_nm,
    lse,
    delta,
    offs_m,
    dk,
    dv,
    SM_SCALE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    mma_dm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    ds_op0_nd: tl.constexpr,
    ds_op1_dm: tl.constexpr,
):
    log2e: tl.constexpr = 1.4426950408889634
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    scores = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
    scores = tl.dot(k_nm, q_t, acc=scores, out_dtype=tl.float32)
    scale_full = tlx.require_layout(
        tl.full((BLOCK_N, BLOCK_M), SM_SCALE * log2e, tl.float32),
        mma_nm,
        pin=False,
    )
    lse_full = tlx.require_layout(
        tl.broadcast_to(lse[None, :] * log2e, (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    p = tlx.require_layout(tl.math.exp2(tl.fma(scores, scale_full, -lse_full)), mma_nm, pin=False)

    # Score and dK/dV use compatible CDNA4 16x16x32 MFMA ownership. Preserve
    # that ownership instead of introducing a generic linear permutation.
    p_nd = tlx.require_layout(p.to(tl.bfloat16), p_op0_nd, pin=False)
    dv = tl.dot(p_nd, do_nd, acc=dv, out_dtype=tl.float32)

    dp = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
    dp = tl.dot(v_nm, do_t, acc=dp, out_dtype=tl.float32)
    delta_full = tlx.require_layout(
        tl.broadcast_to(delta[None, :], (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    ds = p * (dp - delta_full)
    ds_bf16 = ds.to(tl.bfloat16)

    ds_nd = tlx.require_layout(ds_bf16, ds_op0_nd, pin=False)
    dk = tl.dot(ds_nd, q_nd, acc=dk, out_dtype=tl.float32)

    ds_dm = tlx.require_layout(ds_bf16, ds_op1_dm, pin=False)
    dq = tlx.zeros((D, BLOCK_M), tl.float32, layout=mma_dm)
    dq = tl.dot(kt_dm, ds_dm, acc=dq, out_dtype=tl.float32)
    dq_scale = tlx.require_layout(tl.full((D, BLOCK_M), SM_SCALE, tl.float32), mma_dm, pin=False)
    dq = dq * dq_scale
    offs_d = tl.arange(0, D)
    dq_offsets = offs_m[None, :] * D + offs_d[:, None]
    dq_offsets = tlx.require_layout(dq_offsets.to(tl.int32), mma_dm, pin=False)
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    return dk, dv, dq, dq_offsets


@triton.jit
def _attn_bwd_d64_fused_n256_causal_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK_OWNER,
    DV_OWNER,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
):
    tl.static_assert(BLOCK_M == 32 and BLOCK_N == 256 and D == 64)
    tl.static_assert(SQ % 64 == 0 and SKV % 256 == 0)
    tl.static_assert(HQ % HKV == 0)
    tl.static_assert(HQ == HKV and KV_SPLITS == 1 and SQ == SKV)
    # Each program owns key slab pid_pair (most queries) and slab NT - 1 - pid_pair (fewest), so every
    # program does the same causal work.
    num_n_blocks: tl.constexpr = SKV // BLOCK_N
    num_m_blocks: tl.constexpr = SQ // BLOCK_M
    diag_blocks: tl.constexpr = BLOCK_N // BLOCK_M
    pid_pair = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_b = tl.program_id(2)
    group_size: tl.constexpr = HQ // HKV
    pid_hkv = pid_hq // group_size
    pid_split = pid_hq % group_size
    q_head = (pid_b * HQ + pid_hq).to(tl.int64)
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    q_base = q_head * SQ * D
    kv_base = kv_head * SKV * D
    stats_base = q_head * SQ
    dq_acc_base = DQ_ACC + q_base

    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_dm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    kv_async_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (8, 16, 32, 64, 128, 256, 4096, 8192),
            (1, 2, 4, 512, 1024, 2048),
        ),
    )
    k_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    v_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    do_t_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=4)
    do_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=4)
    ds_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=4)
    q_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=4)
    kt_op0_dm: tl.constexpr = tlx.dot_operand_layout(0, mma_dm, k_width=4)
    ds_op1_dm: tl.constexpr = tlx.dot_operand_layout(1, mma_dm, k_width=4)

    kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_N, D],
    )
    qdo_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [16, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_M, D],
    )
    k_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    v_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    q_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 8, layout=qdo_layout, reuse=k_buffer)
    do_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 8, layout=qdo_layout, reuse=v_buffer)

    for slab_i in tl.static_range(2):
        if slab_i == 0:
            pid_n = pid_pair
        else:
            pid_n = num_n_blocks - 1 - pid_pair
        if slab_i == 0 or pid_n != pid_pair:
            # The second slab reloads K/V into the shared buffers the Q/dO ring reused.
            tl.debug_barrier()
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, D)
            key_ptrs = kv_base + offs_n[:, None] * D + offs_d[None, :]
            key_mask = offs_n[:, None] < SKV
            k_token = tlx.async_load(
                K + key_ptrs,
                tlx.local_view(k_buffer, 0),
                mask=key_mask,
                other=0.0,
            )
            v_token = tlx.async_load(
                V + key_ptrs,
                tlx.local_view(v_buffer, 0),
                mask=key_mask,
                other=0.0,
            )
            tlx.async_load_commit_group([k_token, v_token])
            kv_wait = tlx.async_load_wait_group(0)
            k_nm = tlx.local_load(tlx.local_view(k_buffer, 0), token=kv_wait, layout=k_op0_nm)
            kt_dm = tlx.local_load(
                tlx.local_trans(tlx.local_view(k_buffer, 0)),
                token=kv_wait,
                layout=kt_op0_dm,
            )
            v_nm = tlx.local_load(tlx.local_view(v_buffer, 0), token=kv_wait, layout=v_op0_nm)
            tl.debug_barrier()

            m_begin = (pid_n * BLOCK_N) // BLOCK_M
            # Walk query blocks from the last back to the diagonal. Every program starts on the same block, which keeps
            # Q/dO reuse in L2, and the masked diagonal blocks come last.
            first_m = (num_m_blocks - 1) * BLOCK_M + tl.arange(0, BLOCK_M)
            first_ptrs = q_base + first_m[:, None] * D + offs_d[None, :]
            first_q_token = tlx.async_load(Q + first_ptrs, tlx.local_view(q_ring, 0))
            first_do_token = tlx.async_load(DO + first_ptrs, tlx.local_view(do_ring, 0))
            tlx.async_load_commit_group([first_q_token, first_do_token])

            dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
            dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
            # The first block of each slab issues a zero tile in place of the deferred dQ atomics.
            pending_dq = tlx.zeros((D, BLOCK_M), tl.float32, layout=mma_dm)
            pending_offsets = tlx.require_layout(
                (tl.arange(0, BLOCK_M)[None, :] * D + tl.arange(0, D)[:, None]).to(tl.int32), mma_dm, pin=False)
            for m_iter in range(m_begin, num_m_blocks - diag_blocks):
                dk, dv, pending_dq, pending_offsets = _attn_bwd_d64_fused_n256_causal_step(
                    q_ring, do_ring, Q, DO, LSE, Delta, q_base, stats_base, offs_d, offs_n, k_nm, kt_dm, v_nm,
                    dq_acc_base, dk, dv, pending_dq, pending_offsets, m_iter, m_begin, SM_SCALE, D, BLOCK_M, BLOCK_N,
                    num_m_blocks, mma_nm, mma_nd, mma_dm, qt_op1_nm, do_t_op1_nm, q_op1_nd, do_op1_nd, p_op0_nd,
                    ds_op0_nd, ds_op1_dm, False)
            for m_iter in range(num_m_blocks - diag_blocks, num_m_blocks):
                dk, dv, pending_dq, pending_offsets = _attn_bwd_d64_fused_n256_causal_step(
                    q_ring, do_ring, Q, DO, LSE, Delta, q_base, stats_base, offs_d, offs_n, k_nm, kt_dm, v_nm,
                    dq_acc_base, dk, dv, pending_dq, pending_offsets, m_iter, m_begin, SM_SCALE, D, BLOCK_M, BLOCK_N,
                    num_m_blocks, mma_nm, mma_nd, mma_dm, qt_op1_nm, do_t_op1_nm, q_op1_nd, do_op1_nd, p_op0_nd,
                    ds_op0_nd, ds_op1_dm, True)

            tlx.buffer_atomic_add(dq_acc_base, pending_offsets, pending_dq, sem="relaxed", contiguity=1)
            output_offsets = offs_n[:, None] * D + offs_d[None, :]
            output_offsets = tlx.require_layout(output_offsets.to(tl.int32), kv_async_layout, pin=False)
            dk_scale = tlx.require_layout(tl.full((BLOCK_N, D), SM_SCALE, tl.float32), mma_nd, pin=False)
            dk_out = tlx.require_layout(
                (dk * dk_scale).to(tl.bfloat16),
                kv_async_layout,
                pin=False,
            )
            dv_out = tlx.require_layout(
                dv.to(tl.bfloat16),
                kv_async_layout,
                pin=False,
            )
            if KV_SPLITS == 1:
                output_head = (pid_b * HKV + pid_hkv).to(tl.int64)
            else:
                output_head = ((pid_b * HKV + pid_hkv) * KV_SPLITS + pid_split).to(tl.int64)
            output_base = output_head * SKV * D
            tlx.buffer_store(dk_out, DK_OWNER + output_base, output_offsets)
            tlx.buffer_store(dv_out, DV_OWNER + output_base, output_offsets)


@triton.jit
def _attn_bwd_d64_fused_n256_causal_update(
    q_t,
    do_t,
    q_nd,
    do_nd,
    k_nm,
    kt_dm,
    v_nm,
    lse,
    delta,
    offs_m,
    offs_n,
    MASKED: tl.constexpr,
    dk,
    dv,
    SM_SCALE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    mma_dm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    ds_op0_nd: tl.constexpr,
    ds_op1_dm: tl.constexpr,
):
    log2e: tl.constexpr = 1.4426950408889634
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    scores = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
    scores = tl.dot(k_nm, q_t, acc=scores, out_dtype=tl.float32)
    scale_full = tlx.require_layout(
        tl.full((BLOCK_N, BLOCK_M), SM_SCALE * log2e, tl.float32),
        mma_nm,
        pin=False,
    )
    lse_full = tlx.require_layout(
        tl.broadcast_to(lse[None, :] * log2e, (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    p = tlx.require_layout(tl.math.exp2(tl.fma(scores, scale_full, -lse_full)), mma_nm, pin=False)
    # Causal: query i attends keys j <= i.
    visible = tlx.require_layout(offs_n[:, None] <= offs_m[None, :], mma_nm, pin=False)
    if MASKED:
        p = tl.where(visible, p, 0.0)

    # Score and dK/dV use compatible CDNA4 16x16x32 MFMA ownership. Preserve
    # that ownership instead of introducing a generic linear permutation.
    p_nd = tlx.require_layout(p.to(tl.bfloat16), p_op0_nd, pin=False)
    dv = tl.dot(p_nd, do_nd, acc=dv, out_dtype=tl.float32)

    dp = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
    dp = tl.dot(v_nm, do_t, acc=dp, out_dtype=tl.float32)
    delta_full = tlx.require_layout(
        tl.broadcast_to(delta[None, :], (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    ds = p * (dp - delta_full)
    ds_bf16 = ds.to(tl.bfloat16)

    ds_nd = tlx.require_layout(ds_bf16, ds_op0_nd, pin=False)
    dk = tl.dot(ds_nd, q_nd, acc=dk, out_dtype=tl.float32)

    ds_dm = tlx.require_layout(ds_bf16, ds_op1_dm, pin=False)
    dq = tlx.zeros((D, BLOCK_M), tl.float32, layout=mma_dm)
    dq = tl.dot(kt_dm, ds_dm, acc=dq, out_dtype=tl.float32)
    dq_scale = tlx.require_layout(tl.full((D, BLOCK_M), SM_SCALE, tl.float32), mma_dm, pin=False)
    dq = dq * dq_scale
    offs_d = tl.arange(0, D)
    dq_offsets = offs_m[None, :] * D + offs_d[:, None]
    dq_offsets = tlx.require_layout(dq_offsets.to(tl.int32), mma_dm, pin=False)
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    return dk, dv, dq, dq_offsets


@triton.jit
def _attn_bwd_d64_fused_n256_causal_step(q_ring, do_ring, Q, DO, LSE, Delta, q_base, stats_base, offs_d, offs_n, k_nm,
                                         kt_dm, v_nm, dq_acc_base, dk, dv, pending_dq, pending_offsets, m_iter, m_begin,
                                         SM_SCALE: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                                         BLOCK_N: tl.constexpr, num_m_blocks: tl.constexpr, mma_nm: tl.constexpr,
                                         mma_nd: tl.constexpr, mma_dm: tl.constexpr, qt_op1_nm: tl.constexpr,
                                         do_t_op1_nm: tl.constexpr, q_op1_nd: tl.constexpr, do_op1_nd: tl.constexpr,
                                         p_op0_nd: tl.constexpr, ds_op0_nd: tl.constexpr, ds_op1_dm: tl.constexpr,
                                         MASKED: tl.constexpr):
    m_block = num_m_blocks - 1 - (m_iter - m_begin)
    # Same memory ordering as the noncausal fused loop: statistics before the prefetch, and the previous block's
    # dQ atomics after this block's Q/dO wait.
    offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    lse = tl.load(LSE + stats_base + offs_m)
    delta = tl.load(Delta + stats_base + offs_m)
    current_slot = (m_iter - m_begin) % 2
    next_slot = 1 - current_slot
    if m_iter + 1 < num_m_blocks:
        next_m = (m_block - 1) * BLOCK_M + tl.arange(0, BLOCK_M)
        next_ptrs = q_base + next_m[:, None] * D + offs_d[None, :]
        next_q_token = tlx.async_load(Q + next_ptrs, tlx.local_view(q_ring, next_slot))
        next_do_token = tlx.async_load(DO + next_ptrs, tlx.local_view(do_ring, next_slot))
        tlx.async_load_commit_group([next_q_token, next_do_token])
        qdo_wait = tlx.async_load_wait_group(1)
    else:
        qdo_wait = tlx.async_load_wait_group(0)

    q_view = tlx.local_view(q_ring, current_slot)
    do_view = tlx.local_view(do_ring, current_slot)
    q_t = tlx.local_load(tlx.local_trans(q_view), token=qdo_wait, layout=qt_op1_nm)
    do_t = tlx.local_load(tlx.local_trans(do_view), token=qdo_wait, layout=do_t_op1_nm)
    q_nd = tlx.local_load(q_view, token=qdo_wait, layout=q_op1_nd)
    do_nd = tlx.local_load(do_view, token=qdo_wait, layout=do_op1_nd)
    tlx.buffer_atomic_add(dq_acc_base, pending_offsets, pending_dq, sem="relaxed", contiguity=1)
    dk, dv, dq, dq_offsets = _attn_bwd_d64_fused_n256_causal_update(
        q_t,
        do_t,
        q_nd,
        do_nd,
        k_nm,
        kt_dm,
        v_nm,
        lse,
        delta,
        offs_m,
        offs_n,
        MASKED,
        dk,
        dv,
        SM_SCALE,
        D,
        BLOCK_M,
        BLOCK_N,
        mma_nm,
        mma_nd,
        mma_dm,
        p_op0_nd,
        ds_op0_nd,
        ds_op1_dm,
    )
    tl.debug_barrier()
    return dk, dv, dq, dq_offsets


@triton.jit
def _attn_bwd_d64_fused_n256_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ_ACC,
    DK_OWNER,
    DV_OWNER,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    GROUP_LOOP: tl.constexpr = False,
):
    tl.static_assert(BLOCK_M == 32 and BLOCK_N == 256 and D == 64)
    tl.static_assert(SQ % 64 == 0 and SKV % 256 == 0)
    tl.static_assert(HQ % HKV == 0)
    tl.static_assert((HQ // HKV == 1 and KV_SPLITS == 1) or (HQ // HKV == 8 and KV_SPLITS == 8)
                     or (GROUP_LOOP and KV_SPLITS == 1))
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(2)
    group_size: tl.constexpr = HQ // HKV
    if GROUP_LOOP:
        # One program owns a KV slab for its whole query-head group, so dK/dV accumulate in registers across the
        # group instead of in per-head partials.
        pid_hkv = tl.program_id(1)
        first_hq = pid_hkv * group_size
        heads_per_program: tl.constexpr = group_size
        pid_split = 0
    else:
        pid_hq = tl.program_id(1)
        pid_hkv = pid_hq // group_size
        pid_split = pid_hq % group_size
        first_hq = pid_hq
        heads_per_program: tl.constexpr = 1
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    kv_base = kv_head * SKV * D

    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_dm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    kv_async_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2, 2, 2),
        ),
        stride=(
            (8, 16, 32, 64, 128, 256, 4096, 8192),
            (1, 2, 4, 512, 1024, 2048),
        ),
    )
    k_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    qt_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    v_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    do_t_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=4)
    do_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=4)
    ds_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=4)
    q_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=4)
    kt_op0_dm: tl.constexpr = tlx.dot_operand_layout(0, mma_dm, k_width=4)
    ds_op1_dm: tl.constexpr = tlx.dot_operand_layout(1, mma_dm, k_width=4)

    kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [16, 0],
            [32, 0],
            [64, 0],
            [128, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_N, D],
    )
    qdo_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [16, 0],
            [1, 0],
            [2, 0],
            [4, 0],
            [8, 0],
        ],
        [BLOCK_M, D],
    )
    k_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    v_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=kv_layout)
    q_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 8, layout=qdo_layout, reuse=k_buffer)
    do_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 8, layout=qdo_layout, reuse=v_buffer)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    key_ptrs = kv_base + offs_n[:, None] * D + offs_d[None, :]
    key_mask = offs_n[:, None] < SKV
    k_token = tlx.async_load(
        K + key_ptrs,
        tlx.local_view(k_buffer, 0),
        mask=key_mask,
        other=0.0,
    )
    v_token = tlx.async_load(
        V + key_ptrs,
        tlx.local_view(v_buffer, 0),
        mask=key_mask,
        other=0.0,
    )
    tlx.async_load_commit_group([k_token, v_token])
    kv_wait = tlx.async_load_wait_group(0)
    k_nm = tlx.local_load(tlx.local_view(k_buffer, 0), token=kv_wait, layout=k_op0_nm)
    kt_dm = tlx.local_load(
        tlx.local_trans(tlx.local_view(k_buffer, 0)),
        token=kv_wait,
        layout=kt_op0_dm,
    )
    v_nm = tlx.local_load(tlx.local_view(v_buffer, 0), token=kv_wait, layout=v_op0_nm)
    tl.debug_barrier()

    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    num_m_blocks: tl.constexpr = SQ // BLOCK_M
    for head_i in range(heads_per_program):
        q_head = (pid_b * HQ + first_hq + head_i).to(tl.int64)
        q_base = q_head * SQ * D
        stats_base = q_head * SQ
        dq_acc_base = DQ_ACC + q_base
        first_m = tl.arange(0, BLOCK_M)
        first_ptrs = q_base + first_m[:, None] * D + offs_d[None, :]
        first_q_token = tlx.async_load(Q + first_ptrs, tlx.local_view(q_ring, 0))
        first_do_token = tlx.async_load(DO + first_ptrs, tlx.local_view(do_ring, 0))
        tlx.async_load_commit_group([first_q_token, first_do_token])

        # vmcnt waits retire in order, so the loop orders its memory operations to keep each wait narrow:
        # - this block's statistics load before the next block's Q/dO prefetch, so waiting on them does not wait for
        #   the prefetch;
        # - each block's dQ atomics issue after the next block's Q/dO wait, so they retire during that block's MFMAs
        #   instead of stalling the wait. The first iteration adds a zero tile.
        pending_dq = tlx.zeros((D, BLOCK_M), tl.float32, layout=mma_dm)
        pending_offsets = tlx.require_layout(
            (tl.arange(0, BLOCK_M)[None, :] * D + tl.arange(0, D)[:, None]).to(tl.int32), mma_dm, pin=False)
        for m_block in range(0, num_m_blocks):
            offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
            lse = tl.load(LSE + stats_base + offs_m)
            delta = tl.load(Delta + stats_base + offs_m)
            current_slot = m_block % 2
            next_slot = 1 - current_slot
            if m_block + 1 < num_m_blocks:
                next_m = (m_block + 1) * BLOCK_M + tl.arange(0, BLOCK_M)
                next_ptrs = q_base + next_m[:, None] * D + offs_d[None, :]
                next_q_token = tlx.async_load(Q + next_ptrs, tlx.local_view(q_ring, next_slot))
                next_do_token = tlx.async_load(DO + next_ptrs, tlx.local_view(do_ring, next_slot))
                tlx.async_load_commit_group([next_q_token, next_do_token])
                qdo_wait = tlx.async_load_wait_group(1)
            else:
                qdo_wait = tlx.async_load_wait_group(0)

            q_view = tlx.local_view(q_ring, current_slot)
            do_view = tlx.local_view(do_ring, current_slot)
            q_t = tlx.local_load(tlx.local_trans(q_view), token=qdo_wait, layout=qt_op1_nm)
            do_t = tlx.local_load(tlx.local_trans(do_view), token=qdo_wait, layout=do_t_op1_nm)
            q_nd = tlx.local_load(q_view, token=qdo_wait, layout=q_op1_nd)
            do_nd = tlx.local_load(do_view, token=qdo_wait, layout=do_op1_nd)
            tlx.buffer_atomic_add(dq_acc_base, pending_offsets, pending_dq, sem="relaxed", contiguity=1)
            dk, dv, dq, dq_offsets = _attn_bwd_d64_fused_n256_update(
                q_t,
                do_t,
                q_nd,
                do_nd,
                k_nm,
                kt_dm,
                v_nm,
                lse,
                delta,
                offs_m,
                dk,
                dv,
                SM_SCALE,
                D,
                BLOCK_M,
                BLOCK_N,
                mma_nm,
                mma_nd,
                mma_dm,
                p_op0_nd,
                ds_op0_nd,
                ds_op1_dm,
            )
            pending_dq = dq
            pending_offsets = dq_offsets
            tl.debug_barrier()

        tlx.buffer_atomic_add(dq_acc_base, pending_offsets, pending_dq, sem="relaxed", contiguity=1)
        # The next head's first Q/dO tile reuses ring slot 0.
        tl.debug_barrier()
    output_offsets = offs_n[:, None] * D + offs_d[None, :]
    output_offsets = tlx.require_layout(output_offsets.to(tl.int32), kv_async_layout, pin=False)
    dk_scale = tlx.require_layout(tl.full((BLOCK_N, D), SM_SCALE, tl.float32), mma_nd, pin=False)
    dk_out = tlx.require_layout(
        (dk * dk_scale).to(tl.bfloat16),
        kv_async_layout,
        pin=False,
    )
    dv_out = tlx.require_layout(
        dv.to(tl.bfloat16),
        kv_async_layout,
        pin=False,
    )
    if KV_SPLITS == 1:
        output_head = kv_head
    else:
        output_head = ((pid_b * HKV + pid_hkv) * KV_SPLITS + pid_split).to(tl.int64)
    output_base = output_head * SKV * D
    tlx.buffer_store(dk_out, DK_OWNER + output_base, output_offsets)
    tlx.buffer_store(dv_out, DV_OWNER + output_base, output_offsets)


@triton.jit
def _attn_bwd_d64_fused_dq_convert_kernel(
    DQ_ACC,
    DQ,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    batch_head = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    base = batch_head.to(tl.int64) * N * D
    offsets = rows[:, None] * D + cols[None, :]
    mask = rows[:, None] < N
    values = tl.load(DQ_ACC + base + offsets, mask=mask, other=0.0)
    tl.store(DQ + base + offsets, values.to(tl.bfloat16), mask=mask)


@triton.jit
def _attn_bwd_dq_d64_causal_load_q64(
    Q,
    O,
    DO,
    LSE,
    DELTA,
    LSE_TERM,
    q_base,
    stats_base,
    row_start,
    store_end,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    D: tl.constexpr,
    STAT_MODE: tl.constexpr,
    q_op0_mn: tl.constexpr,
):
    _D64_GQA_SIGNED_JIT: tl.constexpr = 1
    _D64_MHA_POSITIVE_JIT: tl.constexpr = 0
    rows = row_start + tl.arange(0, 64)
    lse = tl.load(LSE + stats_base + rows, mask=rows < store_end, other=0.0)
    cols = tl.arange(0, D)
    offsets = (rows[:, None] * D + cols[None, :]).to(tl.int32)
    offsets = tlx.require_layout(offsets, q_op0_mn, pin=False)
    mask = tlx.require_layout(tl.broadcast_to(rows[:, None] < store_end, offsets.shape), q_op0_mn, pin=False)
    zero = tlx.zeros((64, D), tl.bfloat16, layout=q_op0_mn)
    do = tlx.buffer_load(DO + q_base, offsets, mask=mask, other=zero, contiguity=8)
    o = tlx.buffer_load(O + q_base, offsets, mask=mask, other=zero, contiguity=8)
    product = o.to(tl.float32) * do.to(tl.float32)
    product = tlx.release_layout(product)
    positive = tl.sum(product, axis=1)
    # Q is independent of the O*dO reduction. Loading it after that short-lived
    # product keeps the scheduler from extending Q's interval through the
    # reduction prologue of every resident owner fragment.
    q = tlx.buffer_load(Q + q_base, offsets, mask=mask, other=zero, contiguity=8)
    stat_mask = rows < store_end
    if STAT_MODE == _D64_MHA_POSITIVE_JIT:
        score_lse_term = -lse * (1.0 / SM_SCALE)
        tl.store(DELTA + stats_base + rows, positive, mask=stat_mask)
    else:
        tl.static_assert(STAT_MODE == _D64_GQA_SIGNED_JIT)
        signed = -positive
        # dQ and the producer share the log2-domain term. Publish it once per
        # row instead of rescaling it in every resident K owner.
        producer_lse_term = -lse * 1.4426950408889634
        # Form both independent statistics before either publication. This
        # keeps their arithmetic available to the scheduler ahead of the
        # side-effecting stores and shortens the dQ epilogue dependency chain.
        tl.store(DELTA + stats_base + rows, signed, mask=stat_mask)
        tl.store(LSE_TERM + stats_base + rows, producer_lse_term, mask=stat_mask)
        score_lse_term = producer_lse_term
        # Q is score-only and remains resident across every owned K slice.
        # Fold the constant log2 softmax scale here once per owner rather
        # than multiplying every score fragment after its MFMA.
        q_scale = tlx.require_layout(
            tl.full((64, D), SM_SCALE * 1.4426950408889634, tl.float32),
            q_op0_mn,
            pin=False,
        )
        q = tlx.require_layout(
            (q.to(tl.float32) * q_scale).to(tl.bfloat16),
            q_op0_mn,
            pin=False,
        )
    q = tlx.require_layout(q, q_op0_mn, pin=False)
    do = tlx.require_layout(do, q_op0_mn, pin=False)
    return q, do, score_lse_term, positive, rows


@triton.jit
def _attn_bwd_dq_d64_causal_step(
    dq,
    q,
    do,
    row_lse,
    row_delta,
    rows,
    k_source,
    v_source,
    kv_source,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    N_OFFSET: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    SCORE_PRE_SCALED: tl.constexpr,
    mma_mn: tl.constexpr,
    mma_md: tl.constexpr,
    kt_op1_mn: tl.constexpr,
    vt_op1_mn: tl.constexpr,
    ds_op0_md: tl.constexpr,
    k_op1_md: tl.constexpr,
):
    log2e: tl.constexpr = 1.4426950408889634
    dq = tlx.require_layout(dq, mma_md, pin=False)
    q = tlx.require_layout(q, tlx.dot_operand_layout(0, mma_mn, k_width=8), pin=False)
    do = tlx.require_layout(do, tlx.dot_operand_layout(0, mma_mn, k_width=8), pin=False)
    kt = tlx.require_layout(k_source, kt_op1_mn, pin=False)
    vt = tlx.require_layout(v_source, vt_op1_mn, pin=False)
    k_nd = tlx.require_layout(kv_source, k_op1_md, pin=False)
    row_lse_full = tlx.require_layout(
        tl.broadcast_to(row_lse[:, None], (64, BLOCK_N)),
        mma_mn,
        pin=False,
    )
    scores = tlx.zeros((64, BLOCK_N), tl.float32, layout=mma_mn)
    scores = scores + row_lse_full
    scores = tl.dot(q, kt, acc=scores, out_dtype=tl.float32)
    if BLOCK_N == 64:
        # Anchor the score value in VGPRs before the exp tail.
        scores = tlx.amd_register_class_anchor(scores, register_class="vgpr")
        scores = tlx.require_layout(scores, mma_mn, pin=False)

    # Match the independent MFMA cadence used by the tuned reference: issue
    # dP while the score recurrence is ready, before its scale/exp tail.
    row_delta_full = tlx.require_layout(
        tl.broadcast_to(row_delta[:, None], (64, BLOCK_N)),
        mma_mn,
        pin=False,
    )
    dp = tlx.zeros((64, BLOCK_N), tl.float32, layout=mma_mn)
    dp = dp - row_delta_full
    dp = tl.dot(do, vt, acc=dp, out_dtype=tl.float32)

    if not SCORE_PRE_SCALED:
        scale = tlx.require_layout(
            tl.full((64, BLOCK_N), SM_SCALE * log2e, tl.float32),
            mma_mn,
            pin=False,
        )
        scores = scores * scale
    if BLOCK_N == 32:
        # This complete-step path consumes the native one-group result directly;
        # unlike the split score/dP/finish path, it has no helper boundary.
        scores = tlx.require_layout(scores, mma_mn, pin=False)
    if APPLY_MASK:
        cols = n0 + N_OFFSET + tl.arange(0, BLOCK_N)
        valid = cols[None, :] <= rows[:, None] + (SKV - SQ)
        valid = tlx.require_layout(valid, mma_mn, pin=False)
        negative_inf = tlx.require_layout(
            tl.full((64, BLOCK_N), float("-inf"), tl.float32),
            mma_mn,
            pin=False,
        )
        scores = tl.where(valid, scores, negative_inf)
    p = tlx.require_layout(tl.math.exp2(scores), mma_mn, pin=False)
    ds = tlx.amd_register_class_anchor(
        p * dp,
        register_class="vgpr",
    )
    ds = tlx.require_layout(ds.to(tl.bfloat16), ds_op0_md, pin=False)
    dq = tl.dot(ds, k_nd, acc=dq, out_dtype=tl.float32)
    return tlx.require_layout(dq, mma_md, pin=False)


@triton.jit
def _attn_bwd_dq_d64_causal_score32(
    q,
    row_lse,
    kt,
    SM_SCALE: tl.constexpr,
    mma_mn: tl.constexpr,
    q_op0_mn: tl.constexpr,
    kt_op1_mn: tl.constexpr,
    SCORE_PRE_SCALED: tl.constexpr,
):
    log2e: tl.constexpr = 1.4426950408889634
    q = tlx.require_layout(q, q_op0_mn, pin=False)
    kt = tlx.require_layout(kt, kt_op1_mn, pin=False)
    row_lse_full = tlx.require_layout(tl.broadcast_to(row_lse[:, None], (64, 32)), mma_mn, pin=False)
    scores = tlx.zeros((64, 32), tl.float32, layout=mma_mn) + row_lse_full
    scores = tl.dot(q, kt, acc=scores, out_dtype=tl.float32)
    if not SCORE_PRE_SCALED:
        scores *= tlx.require_layout(tl.full((64, 32), SM_SCALE * log2e, tl.float32), mma_mn, pin=False)
    return tlx.require_layout(scores, mma_mn, pin=False)


@triton.jit
def _attn_bwd_dq_d64_causal_dp32(
    do,
    row_delta,
    vt,
    mma_mn: tl.constexpr,
    q_op0_mn: tl.constexpr,
    vt_op1_mn: tl.constexpr,
):
    do = tlx.require_layout(do, q_op0_mn, pin=False)
    vt = tlx.require_layout(vt, vt_op1_mn, pin=False)
    row_delta_full = tlx.require_layout(tl.broadcast_to(row_delta[:, None], (64, 32)), mma_mn, pin=False)
    dp = tlx.zeros((64, 32), tl.float32, layout=mma_mn) - row_delta_full
    dp = tl.dot(do, vt, acc=dp, out_dtype=tl.float32)
    return tlx.require_layout(dp, mma_mn, pin=False)


@triton.jit
def _attn_bwd_dq_d64_causal_finish32(
    dq,
    scores,
    dp,
    k_nd,
    mma_mn: tl.constexpr,
    mma_md: tl.constexpr,
    ds_op0_md: tl.constexpr,
    k_op1_md: tl.constexpr,
):
    dq = tlx.require_layout(dq, mma_md, pin=False)
    scores = tlx.require_layout(scores, mma_mn, pin=False)
    dp = tlx.require_layout(dp, mma_mn, pin=False)
    k_nd = tlx.require_layout(k_nd, k_op1_md, pin=False)
    p = tlx.require_layout(tl.math.exp2(scores), mma_mn, pin=False)
    ds = tlx.amd_register_class_anchor(
        p * dp,
        register_class="vgpr",
    )
    ds = tlx.require_layout(ds.to(tl.bfloat16), ds_op0_md, pin=False)
    dq = tl.dot(ds, k_nd, acc=dq, out_dtype=tl.float32)
    return tlx.require_layout(dq, mma_md, pin=False)


@triton.jit
def _attn_bwd_dq_d64_causal_m256_unmasked_n32(
    dq0,
    dq1,
    dq2,
    dq3,
    q0,
    q1,
    q2,
    do0,
    do1,
    do2,
    lse0,
    lse1,
    lse2,
    lse3,
    delta0,
    delta1,
    delta2,
    delta3,
    rows1,
    rows2,
    rows3,
    q3,
    do3,
    k_view,
    v_view,
    kv_wait,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    N_OFFSET: tl.constexpr,
    SCORE_PRE_SCALED: tl.constexpr,
    mma_mn: tl.constexpr,
    mma_md: tl.constexpr,
    q_op0_mn: tl.constexpr,
    kt_op1_mn: tl.constexpr,
    vt_op1_mn: tl.constexpr,
    ds_op0_md: tl.constexpr,
    k_op1_md: tl.constexpr,
):
    """Consume one unmasked N32 half of a four-fragment D64 owner."""
    tl.static_assert(D == 64)
    k_slice = tlx.local_slice(k_view, [N_OFFSET, 0], [32, D])
    v_slice = tlx.local_slice(v_view, [N_OFFSET, 0], [32, D])
    kt = tlx.local_load(tlx.local_trans(k_slice), token=kv_wait, layout=kt_op1_mn)
    k_nd = tlx.local_load(k_slice, token=kv_wait, layout=k_op1_md)
    scores0 = _attn_bwd_dq_d64_causal_score32(q0, lse0, kt, SM_SCALE, mma_mn, q_op0_mn, kt_op1_mn, SCORE_PRE_SCALED)
    vt = tlx.local_load(tlx.local_trans(v_slice), token=kv_wait, layout=vt_op1_mn)
    dp0 = _attn_bwd_dq_d64_causal_dp32(do0, delta0, vt, mma_mn, q_op0_mn, vt_op1_mn)
    dq0 = _attn_bwd_dq_d64_causal_finish32(dq0, scores0, dp0, k_nd, mma_mn, mma_md, ds_op0_md, k_op1_md)
    dq1 = _attn_bwd_dq_d64_causal_step(dq1, q1, do1, lse1, delta1, rows1, kt, vt, k_nd, n0, SM_SCALE, SQ, SKV, D,
                                       N_OFFSET, 32, False, SCORE_PRE_SCALED, mma_mn, mma_md, kt_op1_mn, vt_op1_mn,
                                       ds_op0_md, k_op1_md)
    dq3 = _attn_bwd_dq_d64_causal_step(dq3, q3, do3, lse3, delta3, rows3, kt, vt, k_nd, n0, SM_SCALE, SQ, SKV, D,
                                       N_OFFSET, 32, False, SCORE_PRE_SCALED, mma_mn, mma_md, kt_op1_mn, vt_op1_mn,
                                       ds_op0_md, k_op1_md)
    scores2 = _attn_bwd_dq_d64_causal_score32(q2, lse2, kt, SM_SCALE, mma_mn, q_op0_mn, kt_op1_mn, SCORE_PRE_SCALED)
    dp2 = _attn_bwd_dq_d64_causal_dp32(do2, delta2, vt, mma_mn, q_op0_mn, vt_op1_mn)
    dq2 = _attn_bwd_dq_d64_causal_finish32(dq2, scores2, dp2, k_nd, mma_mn, mma_md, ds_op0_md, k_op1_md)
    return dq0, dq1, dq2, dq3


@triton.jit
def _attn_bwd_dq_d64_causal_nslice(
    dq0,
    dq1,
    dq2,
    dq3,
    q0,
    q1,
    q2,
    do0,
    do1,
    do2,
    lse0,
    lse1,
    lse2,
    lse3,
    delta0,
    delta1,
    delta2,
    delta3,
    rows0,
    rows1,
    rows2,
    rows3,
    q3,
    do3,
    k_view,
    v_view,
    kv_wait,
    valid_fragments,
    tail_step,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    OWNER_FRAGMENTS: tl.constexpr,
    SKIP_OWNER_TAIL: tl.constexpr,
    N_OFFSET: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    TRIANGULAR_TAIL: tl.constexpr,
    SCORE_PRE_SCALED: tl.constexpr,
    mma_mn: tl.constexpr,
    mma_md: tl.constexpr,
    q_op0_mn: tl.constexpr,
    kt_op1_mn: tl.constexpr,
    vt_op1_mn: tl.constexpr,
    ds_op0_md: tl.constexpr,
    k_op1_md: tl.constexpr,
):
    dq0 = tlx.require_layout(dq0, mma_md, pin=False)
    dq1 = tlx.require_layout(dq1, mma_md, pin=False)
    dq2 = tlx.require_layout(dq2, mma_md, pin=False)
    dq3 = tlx.require_layout(dq3, mma_md, pin=False)
    k_slice = tlx.local_slice(k_view, [N_OFFSET, 0], [BLOCK_N, D])
    v_slice = tlx.local_slice(v_view, [N_OFFSET, 0], [BLOCK_N, D])
    k_source = tlx.local_load(tlx.local_trans(k_slice), token=kv_wait, layout=kt_op1_mn)
    kv_source = tlx.local_load(k_slice, token=kv_wait, layout=k_op1_md)
    v_source = tlx.local_load(tlx.local_trans(v_slice), token=kv_wait, layout=vt_op1_mn)
    if TRIANGULAR_TAIL:
        # Tail K/V block j intersects fragment j. Earlier fragments are
        # wholly future and skipped; later valid fragments are fully causal.
        if tail_step == 0:
            dq0 = _attn_bwd_dq_d64_causal_step(
                dq0,
                q0,
                do0,
                lse0,
                delta0,
                rows0,
                k_source,
                v_source,
                kv_source,
                n0,
                SM_SCALE,
                SQ,
                SKV,
                D,
                N_OFFSET,
                BLOCK_N,
                True,
                SCORE_PRE_SCALED,
                mma_mn,
                mma_md,
                kt_op1_mn,
                vt_op1_mn,
                ds_op0_md,
                k_op1_md,
            )
            dq0 = tlx.require_layout(dq0, mma_md, pin=False)
        dq0 = tlx.require_layout(dq0, mma_md, pin=False)

        if not SKIP_OWNER_TAIL or valid_fragments >= 2:
            if tail_step == 0:
                dq1 = _attn_bwd_dq_d64_causal_step(
                    dq1,
                    q1,
                    do1,
                    lse1,
                    delta1,
                    rows1,
                    k_source,
                    v_source,
                    kv_source,
                    n0,
                    SM_SCALE,
                    SQ,
                    SKV,
                    D,
                    N_OFFSET,
                    BLOCK_N,
                    False,
                    SCORE_PRE_SCALED,
                    mma_mn,
                    mma_md,
                    kt_op1_mn,
                    vt_op1_mn,
                    ds_op0_md,
                    k_op1_md,
                )
                dq1 = tlx.require_layout(dq1, mma_md, pin=False)
            elif tail_step == 1:
                dq1 = _attn_bwd_dq_d64_causal_step(
                    dq1,
                    q1,
                    do1,
                    lse1,
                    delta1,
                    rows1,
                    k_source,
                    v_source,
                    kv_source,
                    n0,
                    SM_SCALE,
                    SQ,
                    SKV,
                    D,
                    N_OFFSET,
                    BLOCK_N,
                    True,
                    SCORE_PRE_SCALED,
                    mma_mn,
                    mma_md,
                    kt_op1_mn,
                    vt_op1_mn,
                    ds_op0_md,
                    k_op1_md,
                )
                dq1 = tlx.require_layout(dq1, mma_md, pin=False)
        dq1 = tlx.require_layout(dq1, mma_md, pin=False)

        if OWNER_FRAGMENTS >= 3:
            if not SKIP_OWNER_TAIL or valid_fragments >= 3:
                if tail_step < 2:
                    dq2 = _attn_bwd_dq_d64_causal_step(
                        dq2,
                        q2,
                        do2,
                        lse2,
                        delta2,
                        rows2,
                        k_source,
                        v_source,
                        kv_source,
                        n0,
                        SM_SCALE,
                        SQ,
                        SKV,
                        D,
                        N_OFFSET,
                        BLOCK_N,
                        False,
                        SCORE_PRE_SCALED,
                        mma_mn,
                        mma_md,
                        kt_op1_mn,
                        vt_op1_mn,
                        ds_op0_md,
                        k_op1_md,
                    )
                    dq2 = tlx.require_layout(dq2, mma_md, pin=False)
                elif tail_step == 2:
                    dq2 = _attn_bwd_dq_d64_causal_step(
                        dq2,
                        q2,
                        do2,
                        lse2,
                        delta2,
                        rows2,
                        k_source,
                        v_source,
                        kv_source,
                        n0,
                        SM_SCALE,
                        SQ,
                        SKV,
                        D,
                        N_OFFSET,
                        BLOCK_N,
                        True,
                        SCORE_PRE_SCALED,
                        mma_mn,
                        mma_md,
                        kt_op1_mn,
                        vt_op1_mn,
                        ds_op0_md,
                        k_op1_md,
                    )
                    dq2 = tlx.require_layout(dq2, mma_md, pin=False)
        dq2 = tlx.require_layout(dq2, mma_md, pin=False)

        if OWNER_FRAGMENTS == 4:
            if not SKIP_OWNER_TAIL or valid_fragments >= 4:
                if tail_step < 3:
                    dq3 = _attn_bwd_dq_d64_causal_step(
                        dq3,
                        q3,
                        do3,
                        lse3,
                        delta3,
                        rows3,
                        k_source,
                        v_source,
                        kv_source,
                        n0,
                        SM_SCALE,
                        SQ,
                        SKV,
                        D,
                        N_OFFSET,
                        BLOCK_N,
                        False,
                        SCORE_PRE_SCALED,
                        mma_mn,
                        mma_md,
                        kt_op1_mn,
                        vt_op1_mn,
                        ds_op0_md,
                        k_op1_md,
                    )
                    dq3 = tlx.require_layout(dq3, mma_md, pin=False)
                elif tail_step == 3:
                    dq3 = _attn_bwd_dq_d64_causal_step(
                        dq3,
                        q3,
                        do3,
                        lse3,
                        delta3,
                        rows3,
                        k_source,
                        v_source,
                        kv_source,
                        n0,
                        SM_SCALE,
                        SQ,
                        SKV,
                        D,
                        N_OFFSET,
                        BLOCK_N,
                        True,
                        SCORE_PRE_SCALED,
                        mma_mn,
                        mma_md,
                        kt_op1_mn,
                        vt_op1_mn,
                        ds_op0_md,
                        k_op1_md,
                    )
                    dq3 = tlx.require_layout(dq3, mma_md, pin=False)
        dq3 = tlx.require_layout(dq3, mma_md, pin=False)
    else:
        dq0 = _attn_bwd_dq_d64_causal_step(
            dq0,
            q0,
            do0,
            lse0,
            delta0,
            rows0,
            k_source,
            v_source,
            kv_source,
            n0,
            SM_SCALE,
            SQ,
            SKV,
            D,
            N_OFFSET,
            BLOCK_N,
            APPLY_MASK,
            SCORE_PRE_SCALED,
            mma_mn,
            mma_md,
            kt_op1_mn,
            vt_op1_mn,
            ds_op0_md,
            k_op1_md,
        )
        dq0 = tlx.require_layout(dq0, mma_md, pin=False)
        if not SKIP_OWNER_TAIL or valid_fragments >= 2:
            dq1 = _attn_bwd_dq_d64_causal_step(
                dq1,
                q1,
                do1,
                lse1,
                delta1,
                rows1,
                k_source,
                v_source,
                kv_source,
                n0,
                SM_SCALE,
                SQ,
                SKV,
                D,
                N_OFFSET,
                BLOCK_N,
                APPLY_MASK,
                SCORE_PRE_SCALED,
                mma_mn,
                mma_md,
                kt_op1_mn,
                vt_op1_mn,
                ds_op0_md,
                k_op1_md,
            )
            dq1 = tlx.require_layout(dq1, mma_md, pin=False)
        if OWNER_FRAGMENTS >= 3:
            if not SKIP_OWNER_TAIL or valid_fragments >= 3:
                dq2 = _attn_bwd_dq_d64_causal_step(
                    dq2,
                    q2,
                    do2,
                    lse2,
                    delta2,
                    rows2,
                    k_source,
                    v_source,
                    kv_source,
                    n0,
                    SM_SCALE,
                    SQ,
                    SKV,
                    D,
                    N_OFFSET,
                    BLOCK_N,
                    APPLY_MASK,
                    SCORE_PRE_SCALED,
                    mma_mn,
                    mma_md,
                    kt_op1_mn,
                    vt_op1_mn,
                    ds_op0_md,
                    k_op1_md,
                )
                dq2 = tlx.require_layout(dq2, mma_md, pin=False)
        if OWNER_FRAGMENTS == 4:
            if not SKIP_OWNER_TAIL or valid_fragments >= 4:
                dq3 = _attn_bwd_dq_d64_causal_step(
                    dq3,
                    q3,
                    do3,
                    lse3,
                    delta3,
                    rows3,
                    k_source,
                    v_source,
                    kv_source,
                    n0,
                    SM_SCALE,
                    SQ,
                    SKV,
                    D,
                    N_OFFSET,
                    BLOCK_N,
                    APPLY_MASK,
                    SCORE_PRE_SCALED,
                    mma_mn,
                    mma_md,
                    kt_op1_mn,
                    vt_op1_mn,
                    ds_op0_md,
                    k_op1_md,
                )
                dq3 = tlx.require_layout(dq3, mma_md, pin=False)
    dq0 = tlx.require_layout(dq0, mma_md, pin=False)
    dq1 = tlx.require_layout(dq1, mma_md, pin=False)
    dq2 = tlx.require_layout(dq2, mma_md, pin=False)
    dq3 = tlx.require_layout(dq3, mma_md, pin=False)
    return dq0, dq1, dq2, dq3


@triton.jit
def _attn_bwd_dq_d64_causal_full_tail_block(
    dq0,
    dq1,
    dq2,
    dq3,
    q0,
    q1,
    q2,
    do0,
    do1,
    do2,
    do3,
    lse0,
    lse1,
    lse2,
    lse3,
    delta0,
    delta1,
    delta2,
    delta3,
    rows0,
    rows1,
    rows2,
    rows3,
    q3,
    k_buffers,
    v_buffers,
    K,
    V,
    kv_base,
    bulk_end_block,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    OWNER_FRAGMENTS: tl.constexpr,
    SKIP_OWNER_TAIL: tl.constexpr,
    LOGICAL_N: tl.constexpr,
    KV_PIPELINE_STAGES: tl.constexpr,
    TAIL_STEP: tl.constexpr,
    SCORE_PRE_SCALED: tl.constexpr,
    kv_async_layout: tl.constexpr,
    mma_mn: tl.constexpr,
    mma_md: tl.constexpr,
    q_op0_mn: tl.constexpr,
    kt_op1_mn: tl.constexpr,
    vt_op1_mn: tl.constexpr,
    ds_op0_md: tl.constexpr,
    k_op1_md: tl.constexpr,
):
    """Consume one statically selected triangular block of a full owner."""
    tl.static_assert(KV_PIPELINE_STAGES == 2)
    n_block = bulk_end_block + TAIL_STEP
    offs_n = tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    current_slot = n_block % 2
    next_slot = 1 - current_slot
    tl.debug_barrier()
    if TAIL_STEP + 1 < OWNER_FRAGMENTS:
        next_offsets = ((n_block + 1) * 64 * D + offs_n[:, None] * D + offs_d[None, :]).to(tl.int32)
        next_offsets = tlx.require_layout(next_offsets, kv_async_layout, pin=False)
        next_k = tlx.buffer_load_to_local(tlx.local_view(k_buffers, next_slot), K + kv_base, next_offsets)
        next_v = tlx.buffer_load_to_local(tlx.local_view(v_buffers, next_slot), V + kv_base, next_offsets)
        tlx.async_load_commit_group([next_k, next_v])
        kv_wait = tlx.async_load_wait_group(1)
    else:
        kv_wait = tlx.async_load_wait_group(0)
    k_view = tlx.local_view(k_buffers, current_slot)
    v_view = tlx.local_view(v_buffers, current_slot)
    n0 = n_block * 64
    if LOGICAL_N == 32:
        dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
            dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
            rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, OWNER_FRAGMENTS, TAIL_STEP, n0, SM_SCALE, SQ,
            SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 0, 32, True, True, SCORE_PRE_SCALED, mma_mn, mma_md, q_op0_mn,
            kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
        dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
            dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
            rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, OWNER_FRAGMENTS, TAIL_STEP, n0, SM_SCALE, SQ,
            SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 32, 32, True, True, SCORE_PRE_SCALED, mma_mn, mma_md, q_op0_mn,
            kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
    else:
        dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
            dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
            rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, OWNER_FRAGMENTS, TAIL_STEP, n0, SM_SCALE, SQ,
            SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 0, 64, True, True, SCORE_PRE_SCALED, mma_mn, mma_md, q_op0_mn,
            kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
    return dq0, dq1, dq2, dq3


@triton.jit
def _attn_bwd_dq_d64_causal_store_q64(
    DQ,
    q_base,
    dq,
    row_start,
    store_end,
    SM_SCALE: tl.constexpr,
    D: tl.constexpr,
    out_layout: tl.constexpr,
):
    rows = row_start + tl.arange(0, 64)
    cols = tl.arange(0, D)
    local_rows = tl.arange(0, 64)
    offsets = (local_rows[:, None] * D + cols[None, :]).to(tl.int32)
    offsets = tlx.require_layout(offsets, out_layout, pin=False)
    mask = tl.broadcast_to(rows[:, None] < store_end, offsets.shape)
    mask = tlx.require_layout(mask, out_layout, pin=False)
    dq = tlx.require_layout(
        dq,
        tlx.amd_mfma_layout(
            version=4,
            instr_shape=[16, 16, 32],
            transposed=True,
            warps_per_cta=[4, 1],
        ),
        pin=False,
    )
    scale = tlx.require_layout(
        tl.full((64, D), SM_SCALE, tl.float32),
        tlx.amd_mfma_layout(
            version=4,
            instr_shape=[16, 16, 32],
            transposed=True,
            warps_per_cta=[4, 1],
        ),
        pin=False,
    )
    out = tlx.require_layout((dq * scale).to(tl.bfloat16), out_layout, pin=False)
    tlx.buffer_store(out, DQ + q_base + row_start * D, offsets, mask=mask)


@triton.jit
def _attn_bwd_dq_d64_causal_impl(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    LSE_TERM,
    DQ,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
    LOGICAL_N: tl.constexpr,
    USE_DQ_XCD: tl.constexpr,
    SKIP_OWNER_TAIL: tl.constexpr,
    OWNER_PID_BASE: tl.constexpr,
    LAUNCH_Q_TILES: tl.constexpr,
    OWNER_FRAGMENTS: tl.constexpr,
    GRID_OWNER_M: tl.constexpr,
    KV_PIPELINE_STAGES: tl.constexpr,
    STAT_MODE: tl.constexpr,
    Q3_REGISTER_CLASS: tl.constexpr,
):
    _D64_GQA_SIGNED_JIT: tl.constexpr = 1
    _D64_MHA_POSITIVE_JIT: tl.constexpr = 0
    tl.static_assert(D == 64)
    tl.static_assert(HQ % HKV == 0)
    tl.static_assert(SQ % 64 == 0 and SKV % 64 == 0 and SQ <= SKV)
    tl.static_assert(OWNER_ROWS == 192 or OWNER_ROWS == 256)
    tl.static_assert(OWNER_FRAGMENTS == 2 or OWNER_FRAGMENTS == 3 or OWNER_FRAGMENTS == 4)
    tl.static_assert(LOGICAL_N == 32 or LOGICAL_N == 64)
    tl.static_assert(KV_PIPELINE_STAGES == 2)
    tl.static_assert(STAT_MODE == _D64_MHA_POSITIVE_JIT or STAT_MODE == _D64_GQA_SIGNED_JIT)
    tl.static_assert(Q3_REGISTER_CLASS is None or Q3_REGISTER_CLASS == "vgpr" or Q3_REGISTER_CLASS == "agpr",
                     "Q3_REGISTER_CLASS must be None, 'vgpr', or 'agpr'")
    score_pre_scaled: tl.constexpr = STAT_MODE == _D64_GQA_SIGNED_JIT

    grid_owner_m: tl.constexpr = (OWNER_FRAGMENTS * 64 if GRID_OWNER_M == 0 else GRID_OWNER_M)
    tl.static_assert(grid_owner_m == OWNER_ROWS)
    num_owners: tl.constexpr = tl.cdiv(SQ, grid_owner_m)
    launch_q_tiles: tl.constexpr = (num_owners if LAUNCH_Q_TILES == 0 else LAUNCH_Q_TILES)
    group: tl.constexpr = HQ // HKV
    value = tl.program_id(0)
    if USE_DQ_XCD:
        xcd = value % 8
        value //= 8
        q_in_group = value % group
        value //= group
        local_owner = value % launch_q_tiles
        bkv_group = value // launch_q_tiles
        bkv = bkv_group * 8 + xcd
        pid_hkv = bkv % HKV
        pid_b = bkv // HKV
    else:
        pid_hkv = value % HKV
        value //= HKV
        q_in_group = value % group
        value //= group
        local_owner = value % launch_q_tiles
        pid_b = value // launch_q_tiles
    pid_hq = pid_hkv * group + q_in_group
    physical_owner = OWNER_PID_BASE + local_owner

    reverse_owner = num_owners - 1 - physical_owner
    pad: tl.constexpr = num_owners * grid_owner_m - SQ
    raw_start = reverse_owner * grid_owner_m
    owner_start = tl.maximum(raw_start - pad, 0)
    owner_end = raw_start + grid_owner_m - pad
    store_end = tl.minimum(owner_end, SQ)

    q_head = (pid_b * HQ + pid_hq).to(tl.int64)
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    q_base = q_head * SQ * D
    kv_base = kv_head * SKV * D
    stats_base = q_head * SQ

    mma_mn: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_md: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    q_op0_mn: tl.constexpr = tlx.dot_operand_layout(0, mma_mn, k_width=8)
    kt_op1_mn: tl.constexpr = tlx.dot_operand_layout(1, mma_mn, k_width=8)
    vt_op1_mn: tl.constexpr = tlx.dot_operand_layout(1, mma_mn, k_width=8)
    ds_op0_md: tl.constexpr = tlx.dot_operand_layout(0, mma_md, k_width=4)
    k_op1_md: tl.constexpr = tlx.dot_operand_layout(1, mma_md, k_width=4)

    kv_async_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((8, 64, 128, 256, 512, 16, 32, 2048), (1, 2, 4, 1024)),
    )
    out_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((64, 128, 256, 512, 8, 16, 1024, 2048), (1, 2, 4, 32)),
    )
    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 8)],
        [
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
            [16, 0],
            [32, 0],
        ],
        [64, 64],
    )
    k_buffers = tlx.local_alloc((64, 64), tl.bfloat16, KV_PIPELINE_STAGES, layout=shared_layout)
    v_buffers = tlx.local_alloc((64, 64), tl.bfloat16, KV_PIPELINE_STAGES, layout=shared_layout)

    q0, do0, lse0, delta0, rows0 = _attn_bwd_dq_d64_causal_load_q64(
        Q,
        O,
        DO,
        LSE,
        DELTA,
        LSE_TERM,
        q_base,
        stats_base,
        owner_start,
        store_end,
        SM_SCALE,
        SQ,
        D,
        STAT_MODE,
        q_op0_mn,
    )
    q1, do1, lse1, delta1, rows1 = _attn_bwd_dq_d64_causal_load_q64(
        Q,
        O,
        DO,
        LSE,
        DELTA,
        LSE_TERM,
        q_base,
        stats_base,
        owner_start + 64,
        store_end,
        SM_SCALE,
        SQ,
        D,
        STAT_MODE,
        q_op0_mn,
    )
    if OWNER_FRAGMENTS >= 3:
        q2, do2, lse2, delta2, rows2 = _attn_bwd_dq_d64_causal_load_q64(
            Q,
            O,
            DO,
            LSE,
            DELTA,
            LSE_TERM,
            q_base,
            stats_base,
            owner_start + 128,
            store_end,
            SM_SCALE,
            SQ,
            D,
            STAT_MODE,
            q_op0_mn,
        )
    else:
        q2, do2, lse2, delta2, rows2 = q0, do0, lse0, delta0, rows0
    if OWNER_FRAGMENTS == 4:
        q3, do3, lse3, delta3, rows3 = _attn_bwd_dq_d64_causal_load_q64(
            Q,
            O,
            DO,
            LSE,
            DELTA,
            LSE_TERM,
            q_base,
            stats_base,
            owner_start + 192,
            store_end,
            SM_SCALE,
            SQ,
            D,
            STAT_MODE,
            q_op0_mn,
        )
        q3 = tlx.require_layout(q3, q_op0_mn, pin=False)
        # One 64x64 bf16 fragment over four waves is eight 32-bit registers
        # per thread, so one group covers the complete fragment.
        # None leaves register placement to the compiler.
        if Q3_REGISTER_CLASS is not None:
            q3 = tlx.amd_register_resident(q3, register_class=Q3_REGISTER_CLASS, registers_per_group=8)
    else:
        q3, do3, lse3, delta3, rows3 = q0, do0, lse0, delta0, rows0

    dq0 = tlx.zeros((64, 64), tl.float32, layout=mma_md)
    dq1 = tlx.zeros((64, 64), tl.float32, layout=mma_md)
    dq2 = tlx.zeros((64, 64), tl.float32, layout=mma_md)
    dq3 = tlx.zeros((64, 64), tl.float32, layout=mma_md)

    offs_n = tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    first_offsets = (offs_n[:, None] * D + offs_d[None, :]).to(tl.int32)
    first_offsets = tlx.require_layout(first_offsets, kv_async_layout, pin=False)
    first_k = tlx.buffer_load_to_local(tlx.local_view(k_buffers, 0), K + kv_base, first_offsets)
    first_v = tlx.buffer_load_to_local(tlx.local_view(v_buffers, 0), V + kv_base, first_offsets)
    tlx.async_load_commit_group([first_k, first_v])

    bulk_end_block = (owner_start + (SKV - SQ)) // 64
    end_n_block = tl.minimum(
        (owner_end - 1 + (SKV - SQ)) // 64 + 1,
        SKV // 64,
    )
    valid_fragments = (store_end - owner_start + 63) // 64
    for n_block in range(0, bulk_end_block):
        current_slot = n_block % 2
        next_slot = 1 - current_slot
        tl.debug_barrier()
        # Every bulk block precedes at least one owner-tail block, so the
        # successor is in range and becomes the tail prologue on the final
        # iteration.
        next_offsets = ((n_block + 1) * 64 * D + offs_n[:, None] * D + offs_d[None, :]).to(tl.int32)
        next_offsets = tlx.require_layout(next_offsets, kv_async_layout, pin=False)
        next_k = tlx.buffer_load_to_local(
            tlx.local_view(k_buffers, next_slot),
            K + kv_base,
            next_offsets,
        )
        next_v = tlx.buffer_load_to_local(
            tlx.local_view(v_buffers, next_slot),
            V + kv_base,
            next_offsets,
        )
        tlx.async_load_commit_group([next_k, next_v])
        kv_wait = tlx.async_load_wait_group(1)
        k_view = tlx.local_view(k_buffers, current_slot)
        v_view = tlx.local_view(v_buffers, current_slot)
        n0 = n_block * 64
        if LOGICAL_N == 32 and OWNER_FRAGMENTS == 4:
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_m256_unmasked_n32(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, n0, SM_SCALE, SQ, SKV, D, 0, score_pre_scaled,
                mma_mn, mma_md, q_op0_mn, kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_m256_unmasked_n32(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, n0, SM_SCALE, SQ, SKV, D, 32, score_pre_scaled,
                mma_mn, mma_md, q_op0_mn, kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
        elif LOGICAL_N == 32:
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, valid_fragments, 0, n0, SM_SCALE, SQ, SKV,
                D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 0, 32, False, False, score_pre_scaled, mma_mn, mma_md, q_op0_mn,
                kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, valid_fragments, 0, n0, SM_SCALE, SQ, SKV,
                D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 32, 32, False, False, score_pre_scaled, mma_mn, mma_md, q_op0_mn,
                kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
        else:
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, valid_fragments, 0, n0, SM_SCALE, SQ, SKV,
                D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 0, 64, False, False, score_pre_scaled, mma_mn, mma_md, q_op0_mn,
                kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)

    static_full_tail: tl.constexpr = SQ % OWNER_ROWS == 0 and SKV > SQ
    dynamic_tail_end = bulk_end_block if static_full_tail else end_n_block
    for n_block in range(bulk_end_block, dynamic_tail_end):
        current_slot = n_block % 2
        next_slot = 1 - current_slot
        tl.debug_barrier()
        if n_block + 1 < end_n_block:
            next_offsets = ((n_block + 1) * 64 * D + offs_n[:, None] * D + offs_d[None, :]).to(tl.int32)
            next_offsets = tlx.require_layout(next_offsets, kv_async_layout, pin=False)
            next_k = tlx.buffer_load_to_local(
                tlx.local_view(k_buffers, next_slot),
                K + kv_base,
                next_offsets,
            )
            next_v = tlx.buffer_load_to_local(
                tlx.local_view(v_buffers, next_slot),
                V + kv_base,
                next_offsets,
            )
            tlx.async_load_commit_group([next_k, next_v])
            kv_wait = tlx.async_load_wait_group(1)
        else:
            kv_wait = tlx.async_load_wait_group(0)
        k_view = tlx.local_view(k_buffers, current_slot)
        v_view = tlx.local_view(v_buffers, current_slot)
        n0 = n_block * 64
        if LOGICAL_N == 32:
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, valid_fragments, n_block - bulk_end_block,
                n0, SM_SCALE, SQ, SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 0, 32, True, True, score_pre_scaled, mma_mn,
                mma_md, q_op0_mn, kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, valid_fragments, n_block - bulk_end_block,
                n0, SM_SCALE, SQ, SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 32, 32, True, True, score_pre_scaled,
                mma_mn, mma_md, q_op0_mn, kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
        else:
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_nslice(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, lse0, lse1, lse2, lse3, delta0, delta1, delta2, delta3,
                rows0, rows1, rows2, rows3, q3, do3, k_view, v_view, kv_wait, valid_fragments, n_block - bulk_end_block,
                n0, SM_SCALE, SQ, SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, 0, 64, True, True, score_pre_scaled, mma_mn,
                mma_md, q_op0_mn, kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
    if static_full_tail:
        for tail_step in tl.static_range(0, OWNER_FRAGMENTS):
            dq0, dq1, dq2, dq3 = _attn_bwd_dq_d64_causal_full_tail_block(
                dq0, dq1, dq2, dq3, q0, q1, q2, do0, do1, do2, do3, lse0, lse1, lse2, lse3, delta0, delta1, delta2,
                delta3, rows0, rows1, rows2, rows3, q3, k_buffers, v_buffers, K, V, kv_base, bulk_end_block, SM_SCALE,
                SQ, SKV, D, OWNER_FRAGMENTS, SKIP_OWNER_TAIL, LOGICAL_N, KV_PIPELINE_STAGES, tail_step,
                score_pre_scaled, kv_async_layout, mma_mn, mma_md, q_op0_mn, kt_op1_mn, vt_op1_mn, ds_op0_md, k_op1_md)
    tlx.async_load_wait_group(0)
    tl.debug_barrier()

    _attn_bwd_dq_d64_causal_store_q64(DQ, q_base, dq0, owner_start, store_end, SM_SCALE, D, out_layout)
    if not SKIP_OWNER_TAIL or owner_start + 64 < store_end:
        _attn_bwd_dq_d64_causal_store_q64(DQ, q_base, dq1, owner_start + 64, store_end, SM_SCALE, D, out_layout)
    if OWNER_FRAGMENTS >= 3:
        if not SKIP_OWNER_TAIL or owner_start + 128 < store_end:
            _attn_bwd_dq_d64_causal_store_q64(DQ, q_base, dq2, owner_start + 128, store_end, SM_SCALE, D, out_layout)
    if OWNER_FRAGMENTS == 4:
        if not SKIP_OWNER_TAIL or owner_start + 192 < store_end:
            _attn_bwd_dq_d64_causal_store_q64(DQ, q_base, dq3, owner_start + 192, store_end, SM_SCALE, D, out_layout)


@triton.jit
def _attn_bwd_dq_d64_causal_mha_kernel(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    DQ,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
    LOGICAL_N: tl.constexpr,
    USE_DQ_XCD: tl.constexpr,
    SKIP_OWNER_TAIL: tl.constexpr,
    OWNER_PID_BASE: tl.constexpr,
    LAUNCH_Q_TILES: tl.constexpr,
    OWNER_FRAGMENTS: tl.constexpr,
    GRID_OWNER_M: tl.constexpr,
    KV_PIPELINE_STAGES: tl.constexpr,
    Q3_REGISTER_CLASS: tl.constexpr = None,
):
    _D64_MHA_POSITIVE_JIT: tl.constexpr = 0
    _attn_bwd_dq_d64_causal_impl(Q, K, V, O, DO, LSE, DELTA, DELTA, DQ, SM_SCALE, HQ, HKV, SQ, SKV, D, OWNER_ROWS,
                                 LOGICAL_N, USE_DQ_XCD, SKIP_OWNER_TAIL, OWNER_PID_BASE, LAUNCH_Q_TILES,
                                 OWNER_FRAGMENTS, GRID_OWNER_M, KV_PIPELINE_STAGES, _D64_MHA_POSITIVE_JIT,
                                 Q3_REGISTER_CLASS)


@triton.jit
def _attn_bwd_dq_d64_causal_gqa8_kernel(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    DELTA,
    LSE_TERM,
    DQ,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
    LOGICAL_N: tl.constexpr,
    USE_DQ_XCD: tl.constexpr,
    SKIP_OWNER_TAIL: tl.constexpr,
    OWNER_PID_BASE: tl.constexpr,
    LAUNCH_Q_TILES: tl.constexpr,
    OWNER_FRAGMENTS: tl.constexpr,
    GRID_OWNER_M: tl.constexpr,
    KV_PIPELINE_STAGES: tl.constexpr,
    Q3_REGISTER_CLASS: tl.constexpr = "agpr",
):
    _D64_GQA_SIGNED_JIT: tl.constexpr = 1
    _attn_bwd_dq_d64_causal_impl(Q, K, V, O, DO, LSE, DELTA, LSE_TERM, DQ, SM_SCALE, HQ, HKV, SQ, SKV, D, OWNER_ROWS,
                                 LOGICAL_N, USE_DQ_XCD, SKIP_OWNER_TAIL, OWNER_PID_BASE, LAUNCH_Q_TILES,
                                 OWNER_FRAGMENTS, GRID_OWNER_M, KV_PIPELINE_STAGES, _D64_GQA_SIGNED_JIT,
                                 Q3_REGISTER_CLASS)


@triton.jit
def _d64_mha_issue_stage(
    Q,
    DO,
    LSE,
    Delta,
    q_dst,
    do_dst,
    lse_dst,
    delta_dst,
    m_blk,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    q_async_layout: tl.constexpr,
    stats_async_layout: tl.constexpr,
):
    """Stage one complete BM32 Q/dO/natural-stat tile."""
    rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    q_offsets = (rows[:, None] * D + cols[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_async_layout, pin=False)
    stats_offsets = tlx.require_layout(rows.to(tl.int32), stats_async_layout, pin=False)
    q_token = tlx.buffer_load_to_local(q_dst, Q, q_offsets)
    do_token = tlx.buffer_load_to_local(do_dst, DO, q_offsets)
    lse = tlx.buffer_load(LSE, stats_offsets)
    delta = tlx.buffer_load(Delta, stats_offsets)
    tlx.local_store(lse_dst, lse)
    tlx.local_store(delta_dst, delta)
    tlx.async_load_commit_group([q_token, do_token])


@triton.jit
def _d64_mha_positive_front(
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK: tl.constexpr,
    mma_nm: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
):
    """Reconstruct positive-ABI P and dS from one staged BM32 tile."""
    log2e: tl.constexpr = 1.4426950408889634
    q_t = tlx.local_load(tlx.local_trans(q_view), token=stage_wait, layout=q_t_op1_nm)
    do_t = tlx.local_load(tlx.local_trans(do_view), token=stage_wait, layout=q_t_op1_nm)
    lse = tlx.local_load(lse_view, token=stage_wait, relaxed=True)
    delta = tlx.local_load(delta_view, token=stage_wait, relaxed=True)

    scores = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
    scores = tl.dot(k_nm, q_t, acc=scores, out_dtype=tl.float32)
    score_scale = tlx.require_layout(
        tl.full((BLOCK_N, BLOCK_M), SM_SCALE, tl.float32),
        mma_nm,
        pin=False,
    )
    lse_nm = tlx.require_layout(
        tl.broadcast_to(lse[None, :], (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    log2e_nm = tlx.require_layout(
        tl.full((BLOCK_N, BLOCK_M), log2e, tl.float32),
        mma_nm,
        pin=False,
    )
    # P = exp2((QK * SM_SCALE - LSE) * log2(e)).
    scores = (scores * score_scale - lse_nm) * log2e_nm
    if APPLY_CAUSAL_MASK:
        rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = n0 + tl.arange(0, BLOCK_N)
        valid = cols[:, None] <= rows[None, :] + (SKV - SQ)
        valid = tlx.require_layout(valid, mma_nm, pin=False)
        negative_inf = tlx.require_layout(
            tl.full(
                (BLOCK_N, BLOCK_M),
                float("-inf"),
                tl.float32,
            ),
            mma_nm,
            pin=False,
        )
        scores = tl.where(valid, scores, negative_inf)
    p = tlx.require_layout(tl.math.exp2(scores), mma_nm, pin=False)

    dp = tlx.zeros((BLOCK_N, BLOCK_M), tl.float32, layout=mma_nm)
    dp = tl.dot(v_nm, do_t, acc=dp, out_dtype=tl.float32)
    delta_nm = tlx.require_layout(
        tl.broadcast_to(delta[None, :], (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    # dS = P * (dO @ V.T - Delta).
    ds = p * (dp - delta_nm)
    p_nd = tlx.require_layout(p.to(tl.bfloat16), p_op0_nd, pin=False)
    ds_nd = tlx.require_layout(ds.to(tl.bfloat16), p_op0_nd, pin=False)
    return p_nd, ds_nd


@triton.jit
def _d64_mha_step(
    dk,
    dv,
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    p_nd, ds_nd = _d64_mha_positive_front(
        q_view,
        do_view,
        lse_view,
        delta_view,
        stage_wait,
        k_nm,
        v_nm,
        m_blk,
        n0,
        SM_SCALE,
        SQ,
        SKV,
        BLOCK_M,
        BLOCK_N,
        APPLY_CAUSAL_MASK,
        mma_nm,
        q_t_op1_nm,
        p_op0_nd,
    )
    do_nd = tlx.local_load(do_view, token=stage_wait, layout=q_op1_nd)
    q_nd = tlx.local_load(q_view, token=stage_wait, layout=q_op1_nd)
    dv = tl.dot(p_nd, do_nd, acc=dv, out_dtype=tl.float32)
    dk = tl.dot(ds_nd, q_nd, acc=dk, out_dtype=tl.float32)
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_mha_consume(
    dk,
    dv,
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    if n0 + BLOCK_N - 1 > m_blk * BLOCK_M + (SKV - SQ):
        dk, dv = _d64_mha_step(
            dk,
            dv,
            q_view,
            do_view,
            lse_view,
            delta_view,
            stage_wait,
            k_nm,
            v_nm,
            m_blk,
            n0,
            SM_SCALE,
            SQ,
            SKV,
            D,
            BLOCK_M,
            BLOCK_N,
            True,
            mma_nm,
            mma_nd,
            q_t_op1_nm,
            p_op0_nd,
            q_op1_nd,
        )
        dk = tlx.require_layout(dk, mma_nd, pin=False)
        dv = tlx.require_layout(dv, mma_nd, pin=False)
    else:
        dk, dv = _d64_mha_step(
            dk,
            dv,
            q_view,
            do_view,
            lse_view,
            delta_view,
            stage_wait,
            k_nm,
            v_nm,
            m_blk,
            n0,
            SM_SCALE,
            SQ,
            SKV,
            D,
            BLOCK_M,
            BLOCK_N,
            False,
            mma_nm,
            mma_nd,
            q_t_op1_nm,
            p_op0_nd,
            q_op1_nd,
        )
        dk = tlx.require_layout(dk, mma_nd, pin=False)
        dv = tlx.require_layout(dv, mma_nd, pin=False)
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _attn_bwd_dkdv_d64_causal_mha_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LSE_MODE: tl.constexpr,
    DELTA_MODE: tl.constexpr,
):
    """Two-wave BM32/BN64 causal MHA owner with direct publication."""
    _D64_DELTA_POSITIVE_JIT: tl.constexpr = 0
    _D64_LSE_NATURAL_LOG_JIT: tl.constexpr = 0
    tl.static_assert(HQ == HKV)
    tl.static_assert(D == 64)
    tl.static_assert(BLOCK_M == 32)
    tl.static_assert(BLOCK_N == 64)
    tl.static_assert(SQ % BLOCK_M == 0 and SKV % BLOCK_N == 0)
    tl.static_assert(SQ % 64 == 0 and SKV % 64 == 0)
    tl.static_assert(SQ <= SKV)
    tl.static_assert(LSE_MODE == _D64_LSE_NATURAL_LOG_JIT)
    tl.static_assert(DELTA_MODE == _D64_DELTA_POSITIVE_JIT)

    value = tl.program_id(0)
    nt = SKV // BLOCK_N
    pid_n = value % nt
    value //= nt
    pid_hkv = value % HKV
    pid_b = value // HKV
    n0 = pid_n * BLOCK_N

    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 1],
    )
    k_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    v_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    q_t_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=4)
    q_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=4)

    # Two waves cooperatively copy one BM32xD64 tile with D8 vectors.
    q_async_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
        stride=((8, 64, 128, 256, 512, 16, 32), (1, 2, 4, 1024)),
    )
    stats_async_layout: tl.constexpr = tlx.layout(
        shape=((32, 4), ()),
        stride=((1, 0), ()),
    )
    out_layout: tl.constexpr = tlx.layout(
        shape=((2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
        stride=(
            (64, 128, 256, 512, 8, 16, 1024),
            (1, 2, 4, 32, 2048),
        ),
    )
    qdo_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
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
            [16, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    stats_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[[1], [2], [4], [8], [16]],
        block_bases=[],
        alignment=4,
    )
    q_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=qdo_smem_layout)
    do_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 2, layout=qdo_smem_layout)
    lse_ring = tlx.local_alloc((BLOCK_M, ), tl.float32, 2, layout=stats_smem_layout)
    delta_ring = tlx.local_alloc((BLOCK_M, ), tl.float32, 2, layout=stats_smem_layout)

    # K/V are loaded once in their final MFMA operand layouts and remain
    # resident through the complete bottom-right query frontier.
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    kv_base = kv_head * SKV * D
    kv_rows = n0 + tl.arange(0, BLOCK_N)
    kv_cols = tl.arange(0, D)
    kv_offsets = (kv_rows[:, None] * D + kv_cols[None, :]).to(tl.int32)
    k_offsets = tlx.require_layout(kv_offsets, k_op0_nm, pin=False)
    v_offsets = tlx.require_layout(kv_offsets, v_op0_nm, pin=False)
    k_nm = tlx.buffer_load(K + kv_base, k_offsets)
    k_nm = tlx.require_layout(k_nm, k_op0_nm, pin=False)
    v_nm = tlx.buffer_load(V + kv_base, v_offsets)
    v_nm = tlx.require_layout(v_nm, v_op0_nm, pin=False)

    q_head = (pid_b * HQ + pid_hkv).to(tl.int64)
    q_base = Q + q_head * SQ * D
    do_base = DO + q_head * SQ * D
    stats_base = q_head * SQ
    lse_base = LSE + stats_base
    delta_base = Delta + stats_base
    start_m_blk = tl.maximum((n0 - (SKV - SQ)) // BLOCK_M, 0)

    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    full_pairs: tl.constexpr = SQ // (2 * BLOCK_M)
    _d64_mha_issue_stage(
        q_base,
        do_base,
        lse_base,
        delta_base,
        tlx.local_view(q_ring, 0),
        tlx.local_view(do_ring, 0),
        tlx.local_view(lse_ring, 0),
        tlx.local_view(delta_ring, 0),
        start_m_blk,
        D,
        BLOCK_M,
        q_async_layout,
        stats_async_layout,
    )
    for m_pair in range(start_m_blk // 2, full_pairs):
        m_blk_a = m_pair * 2
        m_blk_b = m_blk_a + 1
        _d64_mha_issue_stage(
            q_base,
            do_base,
            lse_base,
            delta_base,
            tlx.local_view(q_ring, 1),
            tlx.local_view(do_ring, 1),
            tlx.local_view(lse_ring, 1),
            tlx.local_view(delta_ring, 1),
            m_blk_b,
            D,
            BLOCK_M,
            q_async_layout,
            stats_async_layout,
        )
        stage_wait = tlx.async_load_wait_group(1)
        dk, dv = _d64_mha_consume(
            dk,
            dv,
            tlx.local_view(q_ring, 0),
            tlx.local_view(do_ring, 0),
            tlx.local_view(lse_ring, 0),
            tlx.local_view(delta_ring, 0),
            stage_wait,
            k_nm,
            v_nm,
            m_blk_a,
            n0,
            SM_SCALE,
            SQ,
            SKV,
            D,
            BLOCK_M,
            BLOCK_N,
            mma_nm,
            mma_nd,
            q_t_op1_nm,
            p_op0_nd,
            q_op1_nd,
        )
        has_next = m_pair + 1 < full_pairs
        if has_next:
            # Retire every relaxed view before overwriting the ping slot.
            tl.debug_barrier()
            _d64_mha_issue_stage(
                q_base,
                do_base,
                lse_base,
                delta_base,
                tlx.local_view(q_ring, 0),
                tlx.local_view(do_ring, 0),
                tlx.local_view(lse_ring, 0),
                tlx.local_view(delta_ring, 0),
                m_blk_a + 2,
                D,
                BLOCK_M,
                q_async_layout,
                stats_async_layout,
            )
            stage_wait = tlx.async_load_wait_group(1)
        else:
            stage_wait = tlx.async_load_wait_group(0)
        dk, dv = _d64_mha_consume(
            dk,
            dv,
            tlx.local_view(q_ring, 1),
            tlx.local_view(do_ring, 1),
            tlx.local_view(lse_ring, 1),
            tlx.local_view(delta_ring, 1),
            stage_wait,
            k_nm,
            v_nm,
            m_blk_b,
            n0,
            SM_SCALE,
            SQ,
            SKV,
            D,
            BLOCK_M,
            BLOCK_N,
            mma_nm,
            mma_nd,
            q_t_op1_nm,
            p_op0_nd,
            q_op1_nd,
        )
        if has_next:
            # Slot one is reused at the top of the next pair.
            tl.debug_barrier()

    dk_scale = tlx.require_layout(
        tl.full((BLOCK_N, D), SM_SCALE, tl.float32),
        mma_nd,
        pin=False,
    )
    dk = tlx.require_layout(dk, mma_nd, pin=False) * dk_scale
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    output_offsets = (tl.arange(0, BLOCK_N)[:, None] * D + tl.arange(0, D)[None, :]).to(tl.int32)
    output_offsets = tlx.require_layout(output_offsets, out_layout, pin=False)
    dk_out = tlx.require_layout(dk.to(tl.bfloat16), out_layout, pin=False)
    dv_out = tlx.require_layout(dv.to(tl.bfloat16), out_layout, pin=False)
    output_base = kv_head * SKV * D + n0 * D
    tlx.buffer_store(dk_out, DK + output_base, output_offsets)
    tlx.buffer_store(dv_out, DV + output_base, output_offsets)


@triton.jit
def _d64_gqa8_issue_stage(
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_dst,
    do_dst,
    lse_dst,
    delta_dst,
    m_blk,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    q_async_layout: tl.constexpr,
    stats_async_layout: tl.constexpr,
):
    """Issue one complete Q/dO/signed-stat tile as one async group."""
    rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    q_offsets = (rows[:, None] * D + cols[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_async_layout, pin=False)
    stats_offsets = tlx.require_layout(rows.to(tl.int32), stats_async_layout, pin=False)
    q_token = tlx.buffer_load_to_local(q_dst, Q, q_offsets)
    do_token = tlx.buffer_load_to_local(do_dst, DO, q_offsets)
    lse_token = tlx.buffer_load_to_local(lse_dst, LSE_TERM, stats_offsets)
    delta_token = tlx.buffer_load_to_local(delta_dst, Delta, stats_offsets)
    tlx.async_load_commit_group([q_token, do_token, lse_token, delta_token])


@triton.jit
def _d64_gqa8_issue_qdo_stage(
    Q,
    DO,
    q_dst,
    do_dst,
    m_blk,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    q_async_layout: tl.constexpr,
):
    """Issue one Q/dO tile as an async group."""
    rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    q_offsets = (rows[:, None] * D + cols[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_async_layout, pin=False)
    q_token = tlx.buffer_load_to_local(q_dst, Q, q_offsets)
    do_token = tlx.buffer_load_to_local(do_dst, DO, q_offsets)
    tlx.async_load_commit_group([q_token, do_token])


@triton.jit
def _d64_gqa8_issue_stats4_qdo_stage(
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_dst,
    do_dst,
    lse_dst,
    delta_dst,
    qdo_m_blk,
    first_stats_m_blk,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    q_async_layout: tl.constexpr,
    stats4_async_layout: tl.constexpr,
):
    """Issue Q/dO plus four contiguous statistics tiles as one async group."""
    rows = qdo_m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    q_offsets = (rows[:, None] * D + cols[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_async_layout, pin=False)
    stats_offsets = first_stats_m_blk * BLOCK_M + tl.arange(0, 4 * BLOCK_M)
    stats_offsets = tl.reshape(stats_offsets, (4, BLOCK_M)).to(tl.int32)
    stats_offsets = tlx.require_layout(stats_offsets, stats4_async_layout, pin=False)
    q_token = tlx.buffer_load_to_local(q_dst, Q, q_offsets)
    do_token = tlx.buffer_load_to_local(do_dst, DO, q_offsets)
    lse_token = tlx.buffer_load_to_local(lse_dst, LSE_TERM, stats_offsets)
    delta_token = tlx.buffer_load_to_local(delta_dst, Delta, stats_offsets)
    tlx.async_load_commit_group([q_token, do_token, lse_token, delta_token])


@triton.jit
def _d64_gqa8_signed_front(
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK,
    LATE_DO_T: tl.constexpr,
    STATS_RANK2: tl.constexpr,
    mma_nm: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
):
    """Compute signed-ABI P and dS from one staged BM64 query tile."""
    q_t = tlx.local_load(tlx.local_trans(q_view), token=stage_wait, layout=q_t_op1_nm)
    if not LATE_DO_T:
        do_t = tlx.local_load(tlx.local_trans(do_view), token=stage_wait, layout=q_t_op1_nm)
    lse_term = tlx.local_load(lse_view, token=stage_wait, relaxed=True)
    negative_delta = tlx.local_load(delta_view, token=stage_wait, relaxed=True)
    if STATS_RANK2:
        lse_term = tl.reshape(lse_term, (BLOCK_M, ))
        negative_delta = tl.reshape(negative_delta, (BLOCK_M, ))

    # Selected GQA publishes the log2-domain -LSE term. K is resident and
    # pre-scaled once, so no per-score or per-owner scaling remains here.
    scores = tlx.require_layout(
        tl.broadcast_to(lse_term[None, :], (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    scores = tl.dot(k_nm, q_t, acc=scores, out_dtype=tl.float32)
    if APPLY_CAUSAL_MASK:
        rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = n0 + tl.arange(0, BLOCK_N)
        valid = cols[:, None] <= rows[None, :] + (SKV - SQ)
        valid = tlx.require_layout(valid, mma_nm, pin=False)
        negative_inf = tlx.require_layout(
            tl.full(
                (BLOCK_N, BLOCK_M),
                float("-inf"),
                tl.float32,
            ),
            mma_nm,
            pin=False,
        )
        scores = tl.where(valid, scores, negative_inf)
    p = tlx.require_layout(tl.math.exp2(scores), mma_nm, pin=False)

    # Selected GQA publishes negative Delta, so this accumulator is exactly
    # dO@V^T+delta before the P product.
    dp = tlx.require_layout(
        tl.broadcast_to(tl.reshape(negative_delta, (1, BLOCK_M)), (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    if LATE_DO_T:
        # The full-width gradient recurrence benefits when dO starts after the
        # independent score/exp work and does not remain live across it.
        do_t = tlx.local_load(tlx.local_trans(do_view), token=stage_wait, layout=q_t_op1_nm)
    dp = tl.dot(v_nm, do_t, acc=dp, out_dtype=tl.float32)
    ds = p * dp
    ds = tlx.amd_register_class_anchor(
        ds,
        register_class="vgpr",
    )
    p_nd = tlx.require_layout(p.to(tl.bfloat16), p_op0_nd, pin=False)
    ds_nd = tlx.require_layout(ds.to(tl.bfloat16), p_op0_nd, pin=False)
    return p_nd, ds_nd


@triton.jit
def _d64_gqa8_signed_front_loaded_stats(
    q_view,
    do_view,
    lse_values,
    delta_values,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK,
    BATCHED_STATS: tl.constexpr,
    STATS_STEP: tl.constexpr,
    mma_nm: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
):
    """Signed GQA front for register or four-tile shared statistics."""
    q_t = tlx.local_load(tlx.local_trans(q_view), token=stage_wait, layout=q_t_op1_nm)
    if BATCHED_STATS:
        tl.static_assert(STATS_STEP >= 0 and STATS_STEP < 4)
        lse_view = tlx.local_slice(lse_values, [STATS_STEP, 0], [1, BLOCK_M])
        lse_term = tl.reshape(tlx.local_load(lse_view, relaxed=True), (BLOCK_M, ))
    else:
        lse_term = lse_values
    scores = tlx.require_layout(
        tl.broadcast_to(lse_term[None, :], (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    scores = tl.dot(k_nm, q_t, acc=scores, out_dtype=tl.float32)
    if APPLY_CAUSAL_MASK:
        rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = n0 + tl.arange(0, BLOCK_N)
        valid = cols[:, None] <= rows[None, :] + (SKV - SQ)
        valid = tlx.require_layout(valid, mma_nm, pin=False)
        negative_inf = tlx.require_layout(
            tl.full((BLOCK_N, BLOCK_M), float("-inf"), tl.float32),
            mma_nm,
            pin=False,
        )
        scores = tl.where(valid, scores, negative_inf)
    p = tlx.require_layout(tl.math.exp2(scores), mma_nm, pin=False)
    if BATCHED_STATS:
        delta_view = tlx.local_slice(delta_values, [STATS_STEP, 0], [1, BLOCK_M])
        negative_delta = tl.reshape(tlx.local_load(delta_view, relaxed=True), (BLOCK_M, ))
    else:
        negative_delta = delta_values
    dp = tlx.require_layout(
        tl.broadcast_to(tl.reshape(negative_delta, (1, BLOCK_M)), (BLOCK_N, BLOCK_M)),
        mma_nm,
        pin=False,
    )
    do_t = tlx.local_load(tlx.local_trans(do_view), token=stage_wait, layout=q_t_op1_nm)
    dp = tl.dot(v_nm, do_t, acc=dp, out_dtype=tl.float32)
    ds = tlx.amd_register_class_anchor(
        p * dp,
        register_class="vgpr",
    )
    p_nd = tlx.require_layout(p.to(tl.bfloat16), p_op0_nd, pin=False)
    ds_nd = tlx.require_layout(ds.to(tl.bfloat16), p_op0_nd, pin=False)
    return p_nd, ds_nd


@triton.jit
def _d64_gqa8_direct_d64_step(
    dk,
    dv,
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK,
    STATS_RANK2: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    p_nd, ds_nd = _d64_gqa8_signed_front(
        q_view,
        do_view,
        lse_view,
        delta_view,
        stage_wait,
        k_nm,
        v_nm,
        m_blk,
        n0,
        SM_SCALE,
        SQ,
        SKV,
        D,
        BLOCK_M,
        BLOCK_N,
        APPLY_CAUSAL_MASK,
        True,
        STATS_RANK2,
        mma_nm,
        q_t_op1_nm,
        p_op0_nd,
    )
    p_nd = tlx.require_layout(p_nd, p_op0_nd, pin=False)
    ds_nd = tlx.require_layout(ds_nd, p_op0_nd, pin=False)
    do_nd = tlx.local_load(do_view, token=stage_wait, layout=q_op1_nd)
    dv = tl.dot(p_nd, do_nd, acc=dv, out_dtype=tl.float32)
    # Retire the dV operand before materializing Q for the independent dK
    # update. This preserves the algorithmic order while shortening the
    # simultaneous operand lifetime in the full-D recurrence.
    q_nd = tlx.local_load(q_view, token=stage_wait, layout=q_op1_nd)
    dk = tl.dot(ds_nd, q_nd, acc=dk, out_dtype=tl.float32)
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_d32_step(
    dk_d0,
    dk_d1,
    dv_d0,
    dv_d1,
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK,
    INTERLEAVED_D32: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
    dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
    dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
    dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
    p_nd, ds_nd = _d64_gqa8_signed_front(
        q_view,
        do_view,
        lse_view,
        delta_view,
        stage_wait,
        k_nm,
        v_nm,
        m_blk,
        n0,
        SM_SCALE,
        SQ,
        SKV,
        D,
        BLOCK_M,
        BLOCK_N,
        APPLY_CAUSAL_MASK,
        False,
        False,
        mma_nm,
        q_t_op1_nm,
        p_op0_nd,
    )
    if INTERLEAVED_D32:
        # Interleave low dV/dK then high dV/dK recurrences.
        do_d0 = tlx.local_load(
            tlx.local_slice(do_view, [0, 0], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dv_d0 = tl.dot(p_nd, do_d0, acc=dv_d0, out_dtype=tl.float32)
        q_d0 = tlx.local_load(
            tlx.local_slice(q_view, [0, 0], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dk_d0 = tl.dot(ds_nd, q_d0, acc=dk_d0, out_dtype=tl.float32)
        do_d1 = tlx.local_load(
            tlx.local_slice(do_view, [0, D // 2], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dv_d1 = tl.dot(p_nd, do_d1, acc=dv_d1, out_dtype=tl.float32)
        q_d1 = tlx.local_load(
            tlx.local_slice(q_view, [0, D // 2], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dk_d1 = tl.dot(ds_nd, q_d1, acc=dk_d1, out_dtype=tl.float32)
    else:
        # Independent D32 keeps both dV recurrences separate from both dK
        # recurrences, shortening each scheduler-visible chain.
        do_d0 = tlx.local_load(
            tlx.local_slice(do_view, [0, 0], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dv_d0 = tl.dot(p_nd, do_d0, acc=dv_d0, out_dtype=tl.float32)
        do_d1 = tlx.local_load(
            tlx.local_slice(do_view, [0, D // 2], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dv_d1 = tl.dot(p_nd, do_d1, acc=dv_d1, out_dtype=tl.float32)
        q_d0 = tlx.local_load(
            tlx.local_slice(q_view, [0, 0], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dk_d0 = tl.dot(ds_nd, q_d0, acc=dk_d0, out_dtype=tl.float32)
        q_d1 = tlx.local_load(
            tlx.local_slice(q_view, [0, D // 2], [BLOCK_M, D // 2]),
            token=stage_wait,
            layout=q_op1_nd,
        )
        dk_d1 = tl.dot(ds_nd, q_d1, acc=dk_d1, out_dtype=tl.float32)
    return (
        tlx.require_layout(dk_d0, mma_nd, pin=False),
        tlx.require_layout(dk_d1, mma_nd, pin=False),
        tlx.require_layout(dv_d0, mma_nd, pin=False),
        tlx.require_layout(dv_d1, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_direct_consume(
    dk,
    dv,
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STATS_RANK2: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    apply_causal_mask = n0 + BLOCK_N - 1 > m_blk * BLOCK_M + (SKV - SQ)
    dk, dv = _d64_gqa8_direct_d64_step(
        dk,
        dv,
        q_view,
        do_view,
        lse_view,
        delta_view,
        stage_wait,
        k_nm,
        v_nm,
        m_blk,
        n0,
        SM_SCALE,
        SQ,
        SKV,
        D,
        BLOCK_M,
        BLOCK_N,
        apply_causal_mask,
        STATS_RANK2,
        mma_nm,
        mma_nd,
        q_t_op1_nm,
        p_op0_nd,
        q_op1_nd,
    )
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_direct_consume_loaded_stats(
    dk,
    dv,
    q_view,
    do_view,
    lse_values,
    delta_values,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK,
    BATCHED_STATS: tl.constexpr,
    STATS_STEP: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    p_nd, ds_nd = _d64_gqa8_signed_front_loaded_stats(
        q_view,
        do_view,
        lse_values,
        delta_values,
        stage_wait,
        k_nm,
        v_nm,
        m_blk,
        n0,
        SM_SCALE,
        SQ,
        SKV,
        D,
        BLOCK_M,
        BLOCK_N,
        APPLY_CAUSAL_MASK,
        BATCHED_STATS,
        STATS_STEP,
        mma_nm,
        q_t_op1_nm,
        p_op0_nd,
    )
    p_nd = tlx.require_layout(p_nd, p_op0_nd, pin=False)
    ds_nd = tlx.require_layout(ds_nd, p_op0_nd, pin=False)
    do_nd = tlx.local_load(do_view, token=stage_wait, layout=q_op1_nd)
    dv = tl.dot(p_nd, do_nd, acc=dv, out_dtype=tl.float32)
    # Match the ordinary statistics path: Q is independent of dV, so keep it
    # out of the live operand set until the following dK recurrence.
    q_nd = tlx.local_load(
        q_view,
        token=stage_wait,
        layout=q_op1_nd,
        rematerialize_coordinates=True,
    )
    dk = tl.dot(ds_nd, q_nd, acc=dk, out_dtype=tl.float32)
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_d32_consume(
    dk_d0,
    dk_d1,
    dv_d0,
    dv_d1,
    q_view,
    do_view,
    lse_view,
    delta_view,
    stage_wait,
    k_nm,
    v_nm,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INTERLEAVED_D32: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
    dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
    dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
    dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
    apply_causal_mask = n0 + BLOCK_N - 1 > m_blk * BLOCK_M + (SKV - SQ)
    dk_d0, dk_d1, dv_d0, dv_d1 = _d64_gqa8_d32_step(dk_d0, dk_d1, dv_d0, dv_d1, q_view, do_view, lse_view, delta_view,
                                                    stage_wait, k_nm, v_nm, m_blk, n0, SM_SCALE, SQ, SKV, D, BLOCK_M,
                                                    BLOCK_N, apply_causal_mask, INTERLEAVED_D32, mma_nm, mma_nd,
                                                    q_t_op1_nm, p_op0_nd, q_op1_nd)
    dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
    dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
    dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
    dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
    return dk_d0, dk_d1, dv_d0, dv_d1


@triton.jit
def _d64_gqa8_all_head_mblock(
    dk,
    dv,
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_ring,
    do_ring,
    lse_all,
    delta_all,
    k_nm,
    v_nm,
    group_stats_base,
    group_q_base,
    m_blk,
    n0,
    SM_SCALE: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_CAUSAL_MASK: tl.constexpr,
    q_async_layout: tl.constexpr,
    all_head_stats_layout: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    """Consume one query block for all eight heads with a static mask mode."""
    dk = tlx.require_layout(dk, mma_nd, pin=False)
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    rows = m_blk * BLOCK_M + tl.arange(0, BLOCK_M)
    stat_heads = tl.arange(0, 8)
    stats_offsets = stat_heads[:, None] * SQ + rows[None, :]
    stats_offsets = tlx.require_layout(stats_offsets.to(tl.int32), all_head_stats_layout, pin=False)
    lse_values = tlx.buffer_load(LSE_TERM + group_stats_base, stats_offsets, contiguity=2)
    delta_values = tlx.buffer_load(Delta + group_stats_base, stats_offsets, contiguity=2)
    tlx.local_store(lse_all, lse_values)
    tlx.local_store(delta_all, delta_values)

    cols = tl.arange(0, D)
    q_offsets = (rows[:, None] * D + cols[None, :]).to(tl.int32)
    q_offsets = tlx.require_layout(q_offsets, q_async_layout, pin=False)
    q_token = tlx.buffer_load_to_local(tlx.local_view(q_ring, 0), Q + group_q_base, q_offsets)
    do_token = tlx.buffer_load_to_local(tlx.local_view(do_ring, 0), DO + group_q_base, q_offsets)
    tlx.async_load_commit_group([q_token, do_token])
    tl.debug_barrier()

    for local_head in range(0, 8):
        current_slot = local_head % 2
        if local_head + 1 < 8:
            next_head = local_head + 1
            next_slot = 1 - current_slot
            next_head_base = next_head.to(tl.int64) * SQ * D
            next_q_token = tlx.buffer_load_to_local(
                tlx.local_view(q_ring, next_slot),
                Q + group_q_base + next_head_base,
                q_offsets,
            )
            next_do_token = tlx.buffer_load_to_local(
                tlx.local_view(do_ring, next_slot),
                DO + group_q_base + next_head_base,
                q_offsets,
            )
            tlx.async_load_commit_group([next_q_token, next_do_token])
            stage_wait = tlx.async_load_wait_group(1)
        else:
            stage_wait = tlx.async_load_wait_group(0)
        lse_view = tlx.local_slice(lse_all, [local_head, 0], [1, BLOCK_M])
        delta_view = tlx.local_slice(delta_all, [local_head, 0], [1, BLOCK_M])
        lse_term = tl.reshape(tlx.local_load(lse_view, relaxed=True), (BLOCK_M, ))
        negative_delta = tl.reshape(tlx.local_load(delta_view, relaxed=True), (BLOCK_M, ))
        dk, dv = _d64_gqa8_direct_consume_loaded_stats(
            dk,
            dv,
            tlx.local_view(q_ring, current_slot),
            tlx.local_view(do_ring, current_slot),
            lse_term,
            negative_delta,
            stage_wait,
            k_nm,
            v_nm,
            m_blk,
            n0,
            SM_SCALE,
            SQ,
            SKV,
            D,
            BLOCK_M,
            BLOCK_N,
            APPLY_CAUSAL_MASK,
            False,
            0,
            mma_nm,
            mma_nd,
            q_t_op1_nm,
            p_op0_nd,
            q_op1_nd,
        )
        tl.debug_barrier()
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_all_head_direct_d64_impl(
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_ring,
    do_ring,
    lse_all,
    delta_all,
    k_nm,
    v_nm,
    pid_b,
    pid_hkv,
    off_split,
    n0,
    start_m_blk,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    q_async_layout: tl.constexpr,
    all_head_stats_layout: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    """Walk query blocks outside heads and stage all eight heads' statistics."""
    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    num_m_blocks: tl.constexpr = SQ // BLOCK_M
    split_advance = (off_split - (start_m_blk % KV_SPLITS) + KV_SPLITS) % KV_SPLITS
    first_m_blk = start_m_blk + split_advance
    group_head = (pid_b * HQ + pid_hkv * 8).to(tl.int64)
    group_stats_base = group_head * SQ
    group_q_base = group_head * SQ * D

    if first_m_blk < num_m_blocks:
        first_is_masked = n0 + BLOCK_N - 1 > first_m_blk * BLOCK_M + (SKV - SQ)
        if first_is_masked:
            dk, dv = _d64_gqa8_all_head_mblock(dk, dv, Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_all, delta_all,
                                               k_nm, v_nm, group_stats_base, group_q_base, first_m_blk, n0, SM_SCALE,
                                               SQ, SKV, D, BLOCK_M, BLOCK_N, True, q_async_layout,
                                               all_head_stats_layout, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
            dk = tlx.require_layout(dk, mma_nd, pin=False)
            dv = tlx.require_layout(dv, mma_nd, pin=False)
        else:
            dk, dv = _d64_gqa8_all_head_mblock(dk, dv, Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_all, delta_all,
                                               k_nm, v_nm, group_stats_base, group_q_base, first_m_blk, n0, SM_SCALE,
                                               SQ, SKV, D, BLOCK_M, BLOCK_N, False, q_async_layout,
                                               all_head_stats_layout, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
            dk = tlx.require_layout(dk, mma_nd, pin=False)
            dv = tlx.require_layout(dv, mma_nd, pin=False)
        for m_blk in range(first_m_blk + KV_SPLITS, num_m_blocks, KV_SPLITS):
            dk, dv = _d64_gqa8_all_head_mblock(dk, dv, Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_all, delta_all,
                                               k_nm, v_nm, group_stats_base, group_q_base, m_blk, n0, SM_SCALE, SQ, SKV,
                                               D, BLOCK_M, BLOCK_N, False, q_async_layout, all_head_stats_layout,
                                               mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_direct_d64_impl(
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_ring,
    do_ring,
    lse_ring,
    delta_ring,
    k_nm,
    v_nm,
    pid_b,
    pid_hkv,
    off_split,
    n0,
    start_m_blk,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    CYCLIC_QUERY_SPLIT: tl.constexpr,
    q_async_layout: tl.constexpr,
    stats_async_layout: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    """Carry only full-width FP32 dK/dV through the complete owner walk."""
    _D64_CAUSAL_GQA8_KV_SPLITS_JIT: tl.constexpr = 4
    tl.static_assert(KV_SPLITS == _D64_CAUSAL_GQA8_KV_SPLITS_JIT)
    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    num_m_blocks: tl.constexpr = SQ // BLOCK_M
    full_pairs: tl.constexpr = num_m_blocks // 2
    has_odd: tl.constexpr = (num_m_blocks % 2) != 0

    if CYCLIC_QUERY_SPLIT:
        for local_head in range(0, 8):
            q_head = (pid_b * HQ + pid_hkv * 8 + local_head).to(tl.int64)
            q_base = Q + q_head * SQ * D
            do_base = DO + q_head * SQ * D
            stats_base = q_head * SQ
            lse_base = LSE_TERM + stats_base
            delta_base = Delta + stats_base
            split_advance = (off_split - (start_m_blk % KV_SPLITS) + KV_SPLITS) % KV_SPLITS
            first_m_blk = start_m_blk + split_advance
            if first_m_blk < num_m_blocks:
                _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 0),
                                      tlx.local_view(do_ring, 0), tlx.local_view(lse_ring, 0),
                                      tlx.local_view(delta_ring, 0), first_m_blk, D, BLOCK_M, q_async_layout,
                                      stats_async_layout)
                sequence_blocks = (num_m_blocks - first_m_blk + KV_SPLITS - 1) // KV_SPLITS
                sequence_pairs = sequence_blocks // 2
                for sequence_pair in range(0, sequence_pairs):
                    m_blk_a = first_m_blk + sequence_pair * 2 * KV_SPLITS
                    m_blk_b = m_blk_a + KV_SPLITS
                    # Issue the complete next stage before consuming current.
                    _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 1),
                                          tlx.local_view(do_ring, 1), tlx.local_view(lse_ring, 1),
                                          tlx.local_view(delta_ring, 1), m_blk_b, D, BLOCK_M, q_async_layout,
                                          stats_async_layout)
                    stage_wait = tlx.async_load_wait_group(1)
                    dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 0), tlx.local_view(do_ring, 0),
                                                      tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring,
                                                                                                  0), stage_wait, k_nm,
                                                      v_nm, m_blk_a, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N, False,
                                                      mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
                    has_next_pair = sequence_pair + 1 < sequence_pairs
                    has_odd_block = (sequence_blocks % 2) != 0
                    if has_next_pair or has_odd_block:
                        # All relaxed views are retired before slot reuse.
                        tl.debug_barrier()
                        _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 0),
                                              tlx.local_view(do_ring, 0), tlx.local_view(lse_ring, 0),
                                              tlx.local_view(delta_ring, 0), m_blk_a + 2 * KV_SPLITS, D, BLOCK_M,
                                              q_async_layout, stats_async_layout)
                        stage_wait = tlx.async_load_wait_group(1)
                    else:
                        stage_wait = tlx.async_load_wait_group(0)
                    dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 1), tlx.local_view(do_ring, 1),
                                                      tlx.local_view(lse_ring, 1), tlx.local_view(delta_ring,
                                                                                                  1), stage_wait, k_nm,
                                                      v_nm, m_blk_b, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N, False,
                                                      mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
                    if has_next_pair:
                        tl.debug_barrier()
                dk = tlx.require_layout(dk, mma_nd, pin=False)
                dv = tlx.require_layout(dv, mma_nd, pin=False)
                if (sequence_blocks % 2) != 0:
                    stage_wait = tlx.async_load_wait_group(0)
                    m_blk_tail = first_m_blk + (sequence_blocks - 1) * KV_SPLITS
                    dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 0), tlx.local_view(do_ring, 0),
                                                      tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring,
                                                                                                  0), stage_wait, k_nm,
                                                      v_nm, m_blk_tail, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N,
                                                      False, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
                    dk = tlx.require_layout(dk, mma_nd, pin=False)
                    dv = tlx.require_layout(dv, mma_nd, pin=False)
                dk = tlx.require_layout(dk, mma_nd, pin=False)
                dv = tlx.require_layout(dv, mma_nd, pin=False)
            if local_head + 1 < 8:
                tl.debug_barrier()
    else:
        pair_start = (start_m_blk // 2) * 2
        for local_head in tl.static_range(0, 2):
            query_in_group = off_split * 2 + local_head
            q_head = (pid_b * HQ + pid_hkv * 8 + query_in_group).to(tl.int64)
            q_base = Q + q_head * SQ * D
            do_base = DO + q_head * SQ * D
            stats_base = q_head * SQ
            lse_base = LSE_TERM + stats_base
            delta_base = Delta + stats_base
            _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring,
                                                                                        0), tlx.local_view(do_ring, 0),
                                  tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring, 0), pair_start, D, BLOCK_M,
                                  q_async_layout, stats_async_layout)
            for m_pair in range(pair_start // 2, full_pairs):
                m_blk_a = m_pair * 2
                m_blk_b = m_blk_a + 1
                _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 1),
                                      tlx.local_view(do_ring, 1), tlx.local_view(lse_ring, 1),
                                      tlx.local_view(delta_ring, 1), m_blk_b, D, BLOCK_M, q_async_layout,
                                      stats_async_layout)
                stage_wait = tlx.async_load_wait_group(1)
                dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 0), tlx.local_view(do_ring, 0),
                                                  tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring, 0),
                                                  stage_wait, k_nm, v_nm, m_blk_a, n0, SM_SCALE, SQ, SKV, D, BLOCK_M,
                                                  BLOCK_N, False, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
                has_following = (m_pair + 1 < full_pairs) or has_odd
                if has_following:
                    tl.debug_barrier()
                    _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 0),
                                          tlx.local_view(do_ring, 0), tlx.local_view(lse_ring, 0),
                                          tlx.local_view(delta_ring, 0), m_blk_a + 2, D, BLOCK_M, q_async_layout,
                                          stats_async_layout)
                    stage_wait = tlx.async_load_wait_group(1)
                else:
                    stage_wait = tlx.async_load_wait_group(0)
                dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 1), tlx.local_view(do_ring, 1),
                                                  tlx.local_view(lse_ring, 1), tlx.local_view(delta_ring, 1),
                                                  stage_wait, k_nm, v_nm, m_blk_b, n0, SM_SCALE, SQ, SKV, D, BLOCK_M,
                                                  BLOCK_N, False, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
                if m_pair + 1 < full_pairs:
                    tl.debug_barrier()
            if has_odd:
                stage_wait = tlx.async_load_wait_group(0)
                dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 0), tlx.local_view(do_ring, 0),
                                                  tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring,
                                                                                              0), stage_wait, k_nm,
                                                  v_nm, num_m_blocks - 1, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N,
                                                  False, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
            if local_head + 1 < 2:
                tl.debug_barrier()
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_async_stats4_direct_d64_impl(
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_ring,
    do_ring,
    lse_ring,
    delta_ring,
    lse_batch_ring,
    delta_batch_ring,
    k_nm,
    v_nm,
    pid_b,
    pid_hkv,
    off_split,
    n0,
    start_m_blk,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    q_async_layout: tl.constexpr,
    stats_async_layout: tl.constexpr,
    stats4_async_layout: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    """Direct-D64 walk with four-stage Q/dO and double-buffered statistics."""
    tl.static_assert(SQ % (4 * BLOCK_M) == 0)
    dk = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    dv = tlx.zeros((BLOCK_N, D), tl.float32, layout=mma_nd)
    num_m_blocks: tl.constexpr = SQ // BLOCK_M
    pair_start = (start_m_blk // 2) * 2

    for local_head in tl.static_range(0, 2):
        query_in_group = off_split * 2 + local_head
        q_head = (pid_b * HQ + pid_hkv * 8 + query_in_group).to(tl.int64)
        q_base = Q + q_head * SQ * D
        do_base = DO + q_head * SQ * D
        stats_base = q_head * SQ
        lse_base = LSE_TERM + stats_base
        delta_base = Delta + stats_base

        # The causal frontier advances in BM128 units. Peel one pair when it
        # starts halfway through a four-tile vector-statistics batch.
        batch_start = pair_start + (pair_start % 4)
        dk = tlx.require_layout(dk, mma_nd, pin=False)
        dv = tlx.require_layout(dv, mma_nd, pin=False)
        if batch_start != pair_start:
            _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring,
                                                                                        0), tlx.local_view(do_ring, 0),
                                  tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring, 0), pair_start, D, BLOCK_M,
                                  q_async_layout, stats_async_layout)
            _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring,
                                                                                        1), tlx.local_view(do_ring, 1),
                                  tlx.local_view(lse_ring, 1), tlx.local_view(delta_ring, 1), pair_start + 1, D,
                                  BLOCK_M, q_async_layout, stats_async_layout)
            stage_wait = tlx.async_load_wait_group(1)
            dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 0), tlx.local_view(do_ring, 0),
                                              tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring, 0), stage_wait,
                                              k_nm, v_nm, pair_start, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N, False,
                                              mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
            stage_wait = tlx.async_load_wait_group(0)
            dk, dv = _d64_gqa8_direct_consume(dk, dv, tlx.local_view(q_ring, 1), tlx.local_view(do_ring, 1),
                                              tlx.local_view(lse_ring, 1), tlx.local_view(delta_ring, 1), stage_wait,
                                              k_nm, v_nm, pair_start + 1, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N,
                                              False, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
            dk = tlx.require_layout(dk, mma_nd, pin=False)
            dv = tlx.require_layout(dv, mma_nd, pin=False)
            tl.debug_barrier()
        dk = tlx.require_layout(dk, mma_nd, pin=False)
        dv = tlx.require_layout(dv, mma_nd, pin=False)

        if batch_start < num_m_blocks:
            first_quad = batch_start // 4
            initial_stats_slot = first_quad % 2
            _d64_gqa8_issue_stats4_qdo_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 0),
                                             tlx.local_view(do_ring, 0),
                                             tlx.local_view(lse_batch_ring, initial_stats_slot),
                                             tlx.local_view(delta_batch_ring, initial_stats_slot), batch_start,
                                             batch_start, D, BLOCK_M, q_async_layout, stats4_async_layout)
            # Keep the async refill and the dV/dK recurrence in one loop so
            # their overlapping lifetimes remain visible to the scheduler.
            for m_quad in range(first_quad, num_m_blocks // 4):
                m0 = m_quad * 4
                stats_slot = m_quad % 2
                lse_batch = tlx.local_view(lse_batch_ring, stats_slot)
                delta_batch = tlx.local_view(delta_batch_ring, stats_slot)
                for step in tl.static_range(0, 4):
                    current_slot = step
                    has_next_quad = m_quad + 1 < num_m_blocks // 4
                    if step + 1 < 4:
                        next_slot = step + 1
                        _d64_gqa8_issue_qdo_stage(q_base, do_base, tlx.local_view(q_ring, next_slot),
                                                  tlx.local_view(do_ring, next_slot), m0 + step + 1, D, BLOCK_M,
                                                  q_async_layout)
                        stage_wait = tlx.async_load_wait_group(1)
                    elif has_next_quad:
                        next_stats_slot = 1 - stats_slot
                        _d64_gqa8_issue_stats4_qdo_stage(q_base, do_base, lse_base, delta_base,
                                                         tlx.local_view(q_ring, 0), tlx.local_view(do_ring, 0),
                                                         tlx.local_view(lse_batch_ring, next_stats_slot),
                                                         tlx.local_view(delta_batch_ring, next_stats_slot), m0 + 4,
                                                         m0 + 4, D, BLOCK_M, q_async_layout, stats4_async_layout)
                        stage_wait = tlx.async_load_wait_group(1)
                    else:
                        stage_wait = tlx.async_load_wait_group(0)
                    apply_causal_mask = n0 + BLOCK_N - 1 > (m0 + step) * BLOCK_M + (SKV - SQ)
                    dk, dv = _d64_gqa8_direct_consume_loaded_stats(dk, dv, tlx.local_view(q_ring, current_slot),
                                                                   tlx.local_view(do_ring,
                                                                                  current_slot), lse_batch, delta_batch,
                                                                   stage_wait, k_nm, v_nm, m0 + step, n0, SM_SCALE, SQ,
                                                                   SKV, D, BLOCK_M, BLOCK_N, apply_causal_mask, True,
                                                                   step, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
                    if step % 2 == 1:
                        tl.debug_barrier()
            dk = tlx.require_layout(dk, mma_nd, pin=False)
            dv = tlx.require_layout(dv, mma_nd, pin=False)
        if local_head + 1 < 2:
            tl.debug_barrier()
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _d64_gqa8_d32_impl(
    Q,
    DO,
    LSE_TERM,
    Delta,
    q_ring,
    do_ring,
    lse_ring,
    delta_ring,
    k_nm,
    v_nm,
    pid_b,
    pid_hkv,
    off_split,
    n0,
    start_m_blk,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INTERLEAVED_D32: tl.constexpr,
    q_async_layout: tl.constexpr,
    stats_async_layout: tl.constexpr,
    mma_nm: tl.constexpr,
    mma_nd: tl.constexpr,
    q_t_op1_nm: tl.constexpr,
    p_op0_nd: tl.constexpr,
    q_op1_nd: tl.constexpr,
):
    """Carry only the selected low/high FP32 recurrences until epilogue."""
    dk_d0 = tlx.zeros((BLOCK_N, D // 2), tl.float32, layout=mma_nd)
    dk_d1 = tlx.zeros((BLOCK_N, D // 2), tl.float32, layout=mma_nd)
    dv_d0 = tlx.zeros((BLOCK_N, D // 2), tl.float32, layout=mma_nd)
    dv_d1 = tlx.zeros((BLOCK_N, D // 2), tl.float32, layout=mma_nd)
    num_m_blocks: tl.constexpr = SQ // BLOCK_M
    full_pairs: tl.constexpr = num_m_blocks // 2
    has_odd: tl.constexpr = (num_m_blocks % 2) != 0
    peel_frontier = (start_m_blk % 2) != 0
    pair_start = start_m_blk + (start_m_blk % 2)

    for local_head in tl.static_range(0, 2):
        query_in_group = off_split * 2 + local_head
        q_head = (pid_b * HQ + pid_hkv * 8 + query_in_group).to(tl.int64)
        q_base = Q + q_head * SQ * D
        do_base = DO + q_head * SQ * D
        stats_base = q_head * SQ
        lse_base = LSE_TERM + stats_base
        delta_base = Delta + stats_base
        if peel_frontier:
            _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring,
                                                                                        0), tlx.local_view(do_ring, 0),
                                  tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring, 0), start_m_blk, D, BLOCK_M,
                                  q_async_layout, stats_async_layout)
            stage_wait = tlx.async_load_wait_group(0)
            dk_d0, dk_d1, dv_d0, dv_d1 = _d64_gqa8_d32_consume(dk_d0, dk_d1, dv_d0, dv_d1, tlx.local_view(q_ring, 0),
                                                               tlx.local_view(do_ring, 0), tlx.local_view(lse_ring, 0),
                                                               tlx.local_view(delta_ring, 0), stage_wait, k_nm, v_nm,
                                                               start_m_blk, n0, SM_SCALE, SQ, SKV, D, BLOCK_M, BLOCK_N,
                                                               INTERLEAVED_D32, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd,
                                                               q_op1_nd)
            dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
            dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
            dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
            dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
            # Every relaxed view is retired before slot-zero reuse.
            tl.debug_barrier()
        if pair_start < num_m_blocks:
            _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring,
                                                                                        0), tlx.local_view(do_ring, 0),
                                  tlx.local_view(lse_ring, 0), tlx.local_view(delta_ring, 0), pair_start, D, BLOCK_M,
                                  q_async_layout, stats_async_layout)
            for m_pair in range(pair_start // 2, full_pairs):
                m_blk_a = m_pair * 2
                m_blk_b = m_blk_a + 1
                # Issue all next-stage requests before any current-stage read.
                _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 1),
                                      tlx.local_view(do_ring, 1), tlx.local_view(lse_ring, 1),
                                      tlx.local_view(delta_ring, 1), m_blk_b, D, BLOCK_M, q_async_layout,
                                      stats_async_layout)
                stage_wait = tlx.async_load_wait_group(1)
                dk_d0, dk_d1, dv_d0, dv_d1 = _d64_gqa8_d32_consume(dk_d0, dk_d1, dv_d0,
                                                                   dv_d1, tlx.local_view(q_ring, 0),
                                                                   tlx.local_view(do_ring, 0),
                                                                   tlx.local_view(lse_ring, 0),
                                                                   tlx.local_view(delta_ring, 0), stage_wait, k_nm,
                                                                   v_nm, m_blk_a, n0, SM_SCALE, SQ, SKV, D, BLOCK_M,
                                                                   BLOCK_N, INTERLEAVED_D32, mma_nm, mma_nd, q_t_op1_nm,
                                                                   p_op0_nd, q_op1_nd)
                has_following = (m_pair + 1 < full_pairs) or has_odd
                if has_following:
                    # Retire every view before overwriting the ping slot.
                    tl.debug_barrier()
                    _d64_gqa8_issue_stage(q_base, do_base, lse_base, delta_base, tlx.local_view(q_ring, 0),
                                          tlx.local_view(do_ring, 0), tlx.local_view(lse_ring, 0),
                                          tlx.local_view(delta_ring, 0), m_blk_a + 2, D, BLOCK_M, q_async_layout,
                                          stats_async_layout)
                    stage_wait = tlx.async_load_wait_group(1)
                else:
                    stage_wait = tlx.async_load_wait_group(0)
                dk_d0, dk_d1, dv_d0, dv_d1 = _d64_gqa8_d32_consume(dk_d0, dk_d1, dv_d0,
                                                                   dv_d1, tlx.local_view(q_ring, 1),
                                                                   tlx.local_view(do_ring, 1),
                                                                   tlx.local_view(lse_ring, 1),
                                                                   tlx.local_view(delta_ring, 1), stage_wait, k_nm,
                                                                   v_nm, m_blk_b, n0, SM_SCALE, SQ, SKV, D, BLOCK_M,
                                                                   BLOCK_N, INTERLEAVED_D32, mma_nm, mma_nd, q_t_op1_nm,
                                                                   p_op0_nd, q_op1_nd)
                if m_pair + 1 < full_pairs:
                    tl.debug_barrier()
            dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
            dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
            dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
            dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
            if has_odd:
                stage_wait = tlx.async_load_wait_group(0)
                dk_d0, dk_d1, dv_d0, dv_d1 = _d64_gqa8_d32_consume(dk_d0, dk_d1, dv_d0,
                                                                   dv_d1, tlx.local_view(q_ring, 0),
                                                                   tlx.local_view(do_ring, 0),
                                                                   tlx.local_view(lse_ring, 0),
                                                                   tlx.local_view(delta_ring, 0), stage_wait, k_nm,
                                                                   v_nm, num_m_blocks - 1, n0, SM_SCALE, SQ, SKV, D,
                                                                   BLOCK_M, BLOCK_N, INTERLEAVED_D32, mma_nm, mma_nd,
                                                                   q_t_op1_nm, p_op0_nd, q_op1_nd)
                dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
                dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
                dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
                dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
        dk_d0 = tlx.require_layout(dk_d0, mma_nd, pin=False)
        dk_d1 = tlx.require_layout(dk_d1, mma_nd, pin=False)
        dv_d0 = tlx.require_layout(dv_d0, mma_nd, pin=False)
        dv_d1 = tlx.require_layout(dv_d1, mma_nd, pin=False)
        if local_head + 1 < 2:
            tl.debug_barrier()

    # This is the only D32 join: both selected recurrences die in epilogue.
    dk = tl.join(dk_d0, dk_d1)
    dk = tl.permute(dk, (0, 2, 1))
    dk = tl.reshape(dk, (BLOCK_N, D))
    dv = tl.join(dv_d0, dv_d1)
    dv = tl.permute(dv, (0, 2, 1))
    dv = tl.reshape(dv, (BLOCK_N, D))
    return (
        tlx.require_layout(dk, mma_nd, pin=False),
        tlx.require_layout(dv, mma_nd, pin=False),
    )


@triton.jit
def _attn_bwd_dkdv_d64_causal_gqa8_kernel(
    Q,
    K,
    V,
    DO,
    LSE_TERM,
    Delta,
    DK_PART,
    DV_PART,
    SM_SCALE: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    USE_GQA_XCD: tl.constexpr,
    USE_XCD_N_FAST: tl.constexpr,
    CYCLIC_QUERY_SPLIT: tl.constexpr,
    BATCH_STATS4: tl.constexpr,
    LIFETIME_MODE: tl.constexpr,
    LSE_MODE: tl.constexpr,
    DELTA_MODE: tl.constexpr,
):
    """Resident-K/V causal D64 GQA8 producer with four fixed partials."""
    _D64_CAUSAL_GQA8_KV_SPLITS_JIT: tl.constexpr = 4
    _D64_DELTA_NEGATED_JIT: tl.constexpr = 1
    _D64_GQA_DIRECT_D64_JIT: tl.constexpr = 'direct_d64'
    _D64_GQA_INDEPENDENT_D32_JIT: tl.constexpr = 'independent_d32'
    _D64_GQA_INTERLEAVED_D32_JIT: tl.constexpr = 'interleaved_d32'
    _D64_LSE_NEG_LOG2E_JIT: tl.constexpr = 1
    tl.static_assert(D == 64 and BLOCK_M == 64 and (BLOCK_N == 64 or BLOCK_N == 128))
    tl.static_assert(HQ == HKV * 8)
    tl.static_assert(SQ % BLOCK_M == 0 and SKV % BLOCK_N == 0)
    tl.static_assert(SQ <= SKV)
    tl.static_assert(KV_SPLITS == _D64_CAUSAL_GQA8_KV_SPLITS_JIT)
    tl.static_assert(LSE_MODE == _D64_LSE_NEG_LOG2E_JIT)
    tl.static_assert(DELTA_MODE == _D64_DELTA_NEGATED_JIT)
    tl.static_assert(LIFETIME_MODE == _D64_GQA_INDEPENDENT_D32_JIT or LIFETIME_MODE == _D64_GQA_INTERLEAVED_D32_JIT
                     or LIFETIME_MODE == _D64_GQA_DIRECT_D64_JIT)
    if USE_XCD_N_FAST:
        tl.static_assert(USE_GQA_XCD)
    if CYCLIC_QUERY_SPLIT:
        tl.static_assert(USE_GQA_XCD and LIFETIME_MODE == _D64_GQA_DIRECT_D64_JIT)
    if BATCH_STATS4:
        tl.static_assert(not CYCLIC_QUERY_SPLIT and LIFETIME_MODE == _D64_GQA_DIRECT_D64_JIT)

    value = tl.program_id(0)
    num_n: tl.constexpr = SKV // BLOCK_N
    if USE_GQA_XCD:
        xcd = value % 8
        value //= 8
        if USE_XCD_N_FAST:
            pid_n = value % num_n
            value //= num_n
            off_split = value % KV_SPLITS
            bkv_group = value // KV_SPLITS
        else:
            off_split = value % KV_SPLITS
            value //= KV_SPLITS
            pid_n = value % num_n
            bkv_group = value // num_n
        bkv = bkv_group * 8 + xcd
        pid_hkv = bkv % HKV
        pid_b = bkv // HKV
    else:
        off_split = value % KV_SPLITS
        value //= KV_SPLITS
        pid_hkv = value % HKV
        value //= HKV
        pid_n = value % num_n
        pid_b = value // num_n
    n0 = pid_n * BLOCK_N

    mma_nm: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mma_nd: tl.constexpr = tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    k_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    v_op0_nm: tl.constexpr = tlx.dot_operand_layout(0, mma_nm, k_width=8)
    q_t_op1_nm: tl.constexpr = tlx.dot_operand_layout(1, mma_nm, k_width=8)
    p_op0_nd: tl.constexpr = tlx.dot_operand_layout(0, mma_nd, k_width=4)
    q_op1_nd: tl.constexpr = tlx.dot_operand_layout(1, mma_nd, k_width=4)

    q_async_layout: tl.constexpr = tlx.layout(
        shape=(
            (2, 2, 2, 2, 2, 2, 2, 2),
            (2, 2, 2, 2),
        ),
        stride=(
            (8, 64, 128, 256, 512, 16, 32, 2048),
            (1, 2, 4, 1024),
        ),
    )
    stats_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), ()),
        stride=((1, 0), ()),
    )
    all_head_stats_layout: tl.constexpr = tlx.layout(
        shape=((8, 32), (2, )),
        stride=((64, 2), (1, )),
    )
    stats4_async_layout: tl.constexpr = tlx.layout(
        shape=((64, 4), ()),
        stride=((1, 64), ()),
    )
    if BLOCK_N == 64:
        out_layout: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
            stride=((64, 128, 256, 512, 8, 16, 1024, 2048), (1, 2, 4, 32)),
        )
    else:
        out_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2),
            ),
            stride=(
                (64, 128, 256, 512, 8, 16, 1024, 2048),
                (1, 2, 4, 32, 4096),
            ),
        )
    qdo_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[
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
            [16, 0],
            [32, 0],
        ],
        block_bases=[],
        alignment=16,
    )
    stats_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[[1], [2], [4], [8], [16], [32]],
        block_bases=[],
        alignment=4,
    )
    # XOR head ownership into otherwise row-major bank bits.  Fixed-head
    # consumers retain full row rank, while the cooperative all-head store is
    # injective within each 32-lane half-wave.
    all_head_stats_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 8], [4, 16]],
        block_bases=[],
        alignment=8,
    )
    stats4_smem_layout: tl.constexpr = tlx.shared_linear_layout_encoding(
        offset_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0]],
        block_bases=[],
        alignment=16,
    )
    qdo_stages: tl.constexpr = 4 if BATCH_STATS4 else 2
    q_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, qdo_stages, layout=qdo_smem_layout)
    do_ring = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, qdo_stages, layout=qdo_smem_layout)
    if CYCLIC_QUERY_SPLIT:
        lse_buffer = tlx.local_alloc((8, BLOCK_M), tl.float32, 1, layout=all_head_stats_smem_layout)
        delta_buffer = tlx.local_alloc((8, BLOCK_M), tl.float32, 1, layout=all_head_stats_smem_layout)
        lse_all = tlx.local_view(lse_buffer, 0)
        delta_all = tlx.local_view(delta_buffer, 0)
    else:
        lse_ring = tlx.local_alloc((BLOCK_M, ), tl.float32, 2, layout=stats_smem_layout)
        delta_ring = tlx.local_alloc((BLOCK_M, ), tl.float32, 2, layout=stats_smem_layout)
        if BATCH_STATS4:
            lse_batch_ring = tlx.local_alloc((4, BLOCK_M), tl.float32, 2, layout=stats4_smem_layout)
            delta_batch_ring = tlx.local_alloc((4, BLOCK_M), tl.float32, 2, layout=stats4_smem_layout)

    # K/V are loaded once into their final MFMA operand layouts and remain
    # resident through every owned head/BM64 visit. They never round-trip LDS.
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    kv_base = kv_head * SKV * D
    kv_rows = n0 + tl.arange(0, BLOCK_N)
    kv_cols = tl.arange(0, D)
    kv_offsets = (kv_rows[:, None] * D + kv_cols[None, :]).to(tl.int32)
    k_offsets = tlx.require_layout(kv_offsets, k_op0_nm, pin=False)
    v_offsets = tlx.require_layout(kv_offsets, v_op0_nm, pin=False)
    k_nm = tlx.buffer_load(K + kv_base, k_offsets)
    # K participates only in the score MFMA. Folding the constant softmax
    # scale into this resident operand amortizes it over every owned query
    # tile and head.
    k_scale = tlx.require_layout(
        tl.full((BLOCK_N, D), SM_SCALE * 1.4426950408889634, tl.float32),
        k_op0_nm,
        pin=False,
    )
    k_nm = (k_nm.to(tl.float32) * k_scale).to(tl.bfloat16)
    k_nm = tlx.require_layout(k_nm, k_op0_nm, pin=False)
    v_nm = tlx.buffer_load(V + kv_base, v_offsets)
    v_nm = tlx.require_layout(v_nm, v_op0_nm, pin=False)

    # Compute the bottom-right physical frontier once per resident K/V owner.
    start_m_blk = tl.maximum((n0 - (SKV - SQ)) // BLOCK_M, 0)
    # Implementations branch on this exact predicate so an unmasked BM64 has
    # no elementwise causal arithmetic:
    # n0 + BLOCK_N - 1 > m_blk * BLOCK_M + (SKV - SQ)
    if LIFETIME_MODE == _D64_GQA_DIRECT_D64_JIT:
        if CYCLIC_QUERY_SPLIT:
            dk, dv = _d64_gqa8_all_head_direct_d64_impl(Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_all, delta_all,
                                                        k_nm, v_nm, pid_b, pid_hkv, off_split, n0, start_m_blk,
                                                        SM_SCALE, HQ, SQ, SKV, D, BLOCK_M, BLOCK_N, KV_SPLITS,
                                                        q_async_layout, all_head_stats_layout, mma_nm, mma_nd,
                                                        q_t_op1_nm, p_op0_nd, q_op1_nd)
        elif BATCH_STATS4:
            dk, dv = _d64_gqa8_async_stats4_direct_d64_impl(Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_ring,
                                                            delta_ring, lse_batch_ring, delta_batch_ring, k_nm, v_nm,
                                                            pid_b, pid_hkv, off_split, n0, start_m_blk, SM_SCALE, HQ,
                                                            SQ, SKV, D, BLOCK_M, BLOCK_N, q_async_layout,
                                                            stats_async_layout, stats4_async_layout, mma_nm, mma_nd,
                                                            q_t_op1_nm, p_op0_nd, q_op1_nd)
        else:
            dk, dv = _d64_gqa8_direct_d64_impl(Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_ring, delta_ring, k_nm,
                                               v_nm, pid_b, pid_hkv, off_split, n0, start_m_blk, SM_SCALE, HQ, SQ, SKV,
                                               D, BLOCK_M, BLOCK_N, KV_SPLITS, False, q_async_layout,
                                               stats_async_layout, mma_nm, mma_nd, q_t_op1_nm, p_op0_nd, q_op1_nd)
    else:
        tl.static_assert(not CYCLIC_QUERY_SPLIT)
        INTERLEAVED_D32: tl.constexpr = (LIFETIME_MODE == _D64_GQA_INTERLEAVED_D32_JIT)
        dk, dv = _d64_gqa8_d32_impl(Q, DO, LSE_TERM, Delta, q_ring, do_ring, lse_ring, delta_ring, k_nm, v_nm, pid_b,
                                    pid_hkv, off_split, n0, start_m_blk, SM_SCALE, HQ, SQ, SKV, D, BLOCK_M, BLOCK_N,
                                    INTERLEAVED_D32, q_async_layout, stats_async_layout, mma_nm, mma_nd, q_t_op1_nm,
                                    p_op0_nd, q_op1_nd)

    dk_scale = tlx.require_layout(tl.full((BLOCK_N, D), SM_SCALE, tl.float32), mma_nd, pin=False)
    dk = tlx.require_layout(dk, mma_nd, pin=False) * dk_scale
    dv = tlx.require_layout(dv, mma_nd, pin=False)
    output_offsets = (tl.arange(0, BLOCK_N)[:, None] * D + tl.arange(0, D)[None, :]).to(tl.int32)
    output_offsets = tlx.require_layout(output_offsets, out_layout, pin=False)
    dk_out = tlx.require_layout(dk.to(tl.bfloat16), out_layout, pin=False)
    dv_out = tlx.require_layout(dv.to(tl.bfloat16), out_layout, pin=False)
    partial_head = ((pid_b * HKV + pid_hkv) * KV_SPLITS + off_split).to(tl.int64)
    partial_base = partial_head * SKV * D + n0 * D
    tlx.buffer_store(dk_out, DK_PART + partial_base, output_offsets)
    tlx.buffer_store(dv_out, DV_PART + partial_base, output_offsets)


@triton.jit
def _attn_bwd_dkdv_d64_causal_gqa8_reduce_kernel(
    DK_PART,
    DV_PART,
    DK,
    DV,
    HKV: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
):
    """Reduce split 0,1,2,3 in FP32, then narrow exactly once."""
    _D64_CAUSAL_GQA8_KV_SPLITS_JIT: tl.constexpr = 4
    tl.static_assert(D == 64 and (BLOCK_N == 64 or BLOCK_N == 128) and SKV % BLOCK_N == 0)
    tl.static_assert(KV_SPLITS == _D64_CAUSAL_GQA8_KV_SPLITS_JIT)
    pid_n = tl.program_id(0)
    pid_hkv = tl.program_id(1)
    pid_b = tl.program_id(2)
    n0 = pid_n * BLOCK_N
    if BLOCK_N == 64:
        out_layout: tl.constexpr = tlx.layout(
            shape=((2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2)),
            stride=((64, 128, 256, 512, 8, 16, 1024, 2048), (1, 2, 4, 32)),
        )
    else:
        out_layout: tl.constexpr = tlx.layout(
            shape=(
                (2, 2, 2, 2, 2, 2, 2, 2),
                (2, 2, 2, 2, 2),
            ),
            stride=(
                (64, 128, 256, 512, 8, 16, 1024, 2048),
                (1, 2, 4, 32, 4096),
            ),
        )
    offsets = (tl.arange(0, BLOCK_N)[:, None] * D + tl.arange(0, D)[None, :]).to(tl.int32)
    offsets = tlx.require_layout(offsets, out_layout, pin=False)
    owner = (pid_b * HKV + pid_hkv).to(tl.int64)
    split_stride: tl.constexpr = SKV * D
    partial_base = owner * KV_SPLITS * split_stride + n0 * D

    dk_acc = tlx.zeros((BLOCK_N, D), tl.float32, layout=out_layout)
    dv_acc = tlx.zeros((BLOCK_N, D), tl.float32, layout=out_layout)
    for split in tl.static_range(0, KV_SPLITS):
        dk_part = tlx.buffer_load(DK_PART + partial_base + split * split_stride, offsets)
        dv_part = tlx.buffer_load(DV_PART + partial_base + split * split_stride, offsets)
        dk_acc += dk_part.to(tl.float32)
        dv_acc += dv_part.to(tl.float32)

    output_base = owner * SKV * D + n0 * D
    dk_out = tlx.require_layout(dk_acc.to(tl.bfloat16), out_layout, pin=False)
    dv_out = tlx.require_layout(dv_acc.to(tl.bfloat16), out_layout, pin=False)
    tlx.buffer_store(dk_out, DK + output_base, offsets)
    tlx.buffer_store(dv_out, DV + output_base, offsets)


@triton.jit
def _attn_bwd_dq_d64_update(
    q_tile,
    do_tile,
    lse,
    delta,
    dq,
    k_tile,
    k_t,
    v_t,
    offs_m,
    offs_n,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
):
    log2e: tl.constexpr = 1.4426950408889634
    scores = tl.dot(q_tile, k_t)
    scores = scores * (SM_SCALE * log2e) - lse[:, None] * log2e
    valid = (offs_m[:, None] < SQ) & (offs_n[None, :] < SKV)
    if IS_CAUSAL:
        valid = valid & (offs_n[None, :] <= offs_m[:, None] + (SKV - SQ))
    scores = tl.where(valid, scores, float("-inf"))
    p = tl.math.exp2(scores)
    dp = tl.dot(do_tile, v_t)
    ds = p * (dp - delta[:, None])
    return tl.dot(ds.to(tl.bfloat16), k_tile, dq)


@triton.jit
def _attn_bwd_dq_d64_direct_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DQ,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OWNER_ROWS: tl.constexpr,
):
    """Query-owned D64 dQ with shared K/V and direct fragment stores."""
    tl.static_assert(D == 64)
    tl.static_assert(BLOCK_M == 32 or BLOCK_M == 64)
    tl.static_assert(BLOCK_N == 32 or BLOCK_N == 64 or BLOCK_N == 256)
    tl.static_assert(OWNER_ROWS == BLOCK_M or OWNER_ROWS == 192 or OWNER_ROWS == 256)
    tl.static_assert(HQ % HKV == 0)
    pid_owner = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_b = tl.program_id(2)
    group_size: tl.constexpr = HQ // HKV
    pid_hkv = pid_hq // group_size
    offs_d = tl.arange(0, D)
    q_head = (pid_b * HQ + pid_hq).to(tl.int64)
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    q_base = q_head * SQ * D
    kv_base = kv_head * SKV * D
    stats_base = q_head * SQ

    num_owners: tl.constexpr = tl.cdiv(SQ, OWNER_ROWS)
    logical_owner = num_owners - 1 - pid_owner if IS_CAUSAL else pid_owner
    owner_start = logical_owner * OWNER_ROWS
    offs_m0 = owner_start + tl.arange(0, BLOCK_M)
    qdo_ptrs0 = q_base + offs_m0[:, None] * D + offs_d[None, :]
    qdo_mask0 = offs_m0[:, None] < SQ
    q0 = tl.load(Q + qdo_ptrs0, mask=qdo_mask0, other=0.0)
    do0 = tl.load(DO + qdo_ptrs0, mask=qdo_mask0, other=0.0)
    lse0 = tl.load(LSE + stats_base + offs_m0, mask=offs_m0 < SQ, other=0.0)
    delta0 = tl.load(Delta + stats_base + offs_m0, mask=offs_m0 < SQ, other=0.0)
    dq0 = tl.zeros((BLOCK_M, D), tl.float32)
    if OWNER_ROWS >= 128:
        offs_m1 = owner_start + 64 + tl.arange(0, 64)
        qdo_ptrs1 = q_base + offs_m1[:, None] * D + offs_d[None, :]
        qdo_mask1 = offs_m1[:, None] < SQ
        q1 = tl.load(Q + qdo_ptrs1, mask=qdo_mask1, other=0.0)
        do1 = tl.load(DO + qdo_ptrs1, mask=qdo_mask1, other=0.0)
        lse1 = tl.load(LSE + stats_base + offs_m1, mask=offs_m1 < SQ, other=0.0)
        delta1 = tl.load(Delta + stats_base + offs_m1, mask=offs_m1 < SQ, other=0.0)
        dq1 = tl.zeros((64, D), tl.float32)
        offs_m2 = owner_start + 128 + tl.arange(0, 64)
        qdo_ptrs2 = q_base + offs_m2[:, None] * D + offs_d[None, :]
        qdo_mask2 = offs_m2[:, None] < SQ
        q2 = tl.load(Q + qdo_ptrs2, mask=qdo_mask2, other=0.0)
        do2 = tl.load(DO + qdo_ptrs2, mask=qdo_mask2, other=0.0)
        lse2 = tl.load(LSE + stats_base + offs_m2, mask=offs_m2 < SQ, other=0.0)
        delta2 = tl.load(Delta + stats_base + offs_m2, mask=offs_m2 < SQ, other=0.0)
        dq2 = tl.zeros((64, D), tl.float32)
    if OWNER_ROWS == 256:
        offs_m3 = owner_start + 192 + tl.arange(0, 64)
        qdo_ptrs3 = q_base + offs_m3[:, None] * D + offs_d[None, :]
        qdo_mask3 = offs_m3[:, None] < SQ
        q3 = tl.load(Q + qdo_ptrs3, mask=qdo_mask3, other=0.0)
        do3 = tl.load(DO + qdo_ptrs3, mask=qdo_mask3, other=0.0)
        lse3 = tl.load(LSE + stats_base + offs_m3, mask=offs_m3 < SQ, other=0.0)
        delta3 = tl.load(Delta + stats_base + offs_m3, mask=offs_m3 < SQ, other=0.0)
        dq3 = tl.zeros((64, D), tl.float32)

    if BLOCK_N == 32:
        row_bases: tl.constexpr = [[16, 0], [8, 0], [1, 0], [2, 0], [4, 0]]
    else:
        if BLOCK_N == 64:
            row_bases: tl.constexpr = [[16, 0], [32, 0], [1, 0], [2, 0], [4, 0], [8, 0]]
        else:
            row_bases: tl.constexpr = [
                [16, 0],
                [32, 0],
                [64, 0],
                [128, 0],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
            ]
    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]] + row_bases,
        [BLOCK_N, D],
    )
    k_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=shared_layout)
    v_buffer = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=shared_layout)
    if IS_CAUSAL:
        owner_key_end = tl.minimum(SKV, owner_start + OWNER_ROWS + (SKV - SQ))
        num_n_blocks = (owner_key_end + BLOCK_N - 1) // BLOCK_N
    else:
        num_n_blocks: tl.constexpr = tl.cdiv(SKV, BLOCK_N)

    for n_block in range(0, num_n_blocks):
        tl.debug_barrier()
        offs_n = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
        kv_ptrs = kv_base + offs_n[:, None] * D + offs_d[None, :]
        kv_mask = offs_n[:, None] < SKV
        k_token = tlx.async_load(K + kv_ptrs, tlx.local_view(k_buffer, 0), mask=kv_mask, other=0.0)
        v_token = tlx.async_load(V + kv_ptrs, tlx.local_view(v_buffer, 0), mask=kv_mask, other=0.0)
        tlx.async_load_commit_group([k_token, v_token])
        kv_wait = tlx.async_load_wait_group(0)
        k_tile = tlx.local_load(tlx.local_view(k_buffer, 0), token=kv_wait)
        k_t = tlx.local_load(tlx.local_trans(tlx.local_view(k_buffer, 0)), token=kv_wait)
        v_t = tlx.local_load(tlx.local_trans(tlx.local_view(v_buffer, 0)), token=kv_wait)
        dq0 = _attn_bwd_dq_d64_update(q0, do0, lse0, delta0, dq0, k_tile, k_t, v_t, offs_m0, offs_n, SM_SCALE,
                                      IS_CAUSAL, SQ, SKV)
        if OWNER_ROWS >= 128:
            dq1 = _attn_bwd_dq_d64_update(q1, do1, lse1, delta1, dq1, k_tile, k_t, v_t, offs_m1, offs_n, SM_SCALE,
                                          IS_CAUSAL, SQ, SKV)
            dq2 = _attn_bwd_dq_d64_update(q2, do2, lse2, delta2, dq2, k_tile, k_t, v_t, offs_m2, offs_n, SM_SCALE,
                                          IS_CAUSAL, SQ, SKV)
        if OWNER_ROWS == 256:
            dq3 = _attn_bwd_dq_d64_update(q3, do3, lse3, delta3, dq3, k_tile, k_t, v_t, offs_m3, offs_n, SM_SCALE,
                                          IS_CAUSAL, SQ, SKV)

    tl.store(DQ + qdo_ptrs0, (dq0 * SM_SCALE).to(tl.bfloat16), mask=qdo_mask0)
    if OWNER_ROWS >= 128:
        tl.store(DQ + qdo_ptrs1, (dq1 * SM_SCALE).to(tl.bfloat16), mask=qdo_mask1)
        tl.store(DQ + qdo_ptrs2, (dq2 * SM_SCALE).to(tl.bfloat16), mask=qdo_mask2)
    if OWNER_ROWS == 256:
        tl.store(DQ + qdo_ptrs3, (dq3 * SM_SCALE).to(tl.bfloat16), mask=qdo_mask3)


@triton.jit
def _attn_bwd_dkdv_d64_direct_kernel(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DK,
    DV,
    SM_SCALE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    SQ: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_SPLITS: tl.constexpr,
):
    """KV-owned D64 dK/dV with deterministic FP32 GQA accumulation."""
    tl.static_assert(D == 64)
    tl.static_assert(BLOCK_M == 64 and BLOCK_N == 64)
    tl.static_assert(HQ % HKV == 0)
    tl.static_assert((HQ // HKV) % KV_SPLITS == 0)
    pid_n = tl.program_id(0)
    pid_hkv_split = tl.program_id(1)
    pid_b = tl.program_id(2)
    group_size: tl.constexpr = HQ // HKV
    heads_per_split: tl.constexpr = group_size // KV_SPLITS
    pid_hkv = pid_hkv_split // KV_SPLITS
    pid_split = pid_hkv_split % KV_SPLITS
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    kv_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    kv_base = kv_head * SKV * D
    kv_ptrs = kv_base + offs_n[:, None] * D + offs_d[None, :]
    kv_mask = offs_n[:, None] < SKV
    k_tile = tl.load(K + kv_ptrs, mask=kv_mask, other=0.0)
    v_tile = tl.load(V + kv_ptrs, mask=kv_mask, other=0.0)

    shared_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(512, 32)],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [1, 0], [2, 0], [4, 0], [8, 0]],
        [BLOCK_M, D],
    )
    q_buffer = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 1, layout=shared_layout)
    do_buffer = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, 1, layout=shared_layout)
    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    num_m_blocks: tl.constexpr = tl.cdiv(SQ, BLOCK_M)
    if IS_CAUSAL:
        first_m_block = tl.maximum(0, pid_n * BLOCK_N - (SKV - SQ)) // BLOCK_M
    else:
        first_m_block: tl.constexpr = 0
    causal_shift: tl.constexpr = SKV - SQ
    log2e: tl.constexpr = 1.4426950408889634

    for local_group_head in tl.static_range(0, heads_per_split):
        group_head = pid_split * heads_per_split + local_group_head
        pid_hq = pid_hkv * group_size + group_head
        q_head = (pid_b * HQ + pid_hq).to(tl.int64)
        q_base = q_head * SQ * D
        stats_base = q_head * SQ
        for m_block in range(first_m_block, num_m_blocks):
            tl.debug_barrier()
            offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
            qdo_ptrs = q_base + offs_m[:, None] * D + offs_d[None, :]
            qdo_mask = offs_m[:, None] < SQ
            q_token = tlx.async_load(Q + qdo_ptrs, tlx.local_view(q_buffer, 0), mask=qdo_mask, other=0.0)
            do_token = tlx.async_load(DO + qdo_ptrs, tlx.local_view(do_buffer, 0), mask=qdo_mask, other=0.0)
            tlx.async_load_commit_group([q_token, do_token])
            qdo_wait = tlx.async_load_wait_group(0)
            q_tile = tlx.local_load(tlx.local_view(q_buffer, 0), token=qdo_wait)
            do_tile = tlx.local_load(tlx.local_view(do_buffer, 0), token=qdo_wait)
            q_t = tlx.local_load(tlx.local_trans(tlx.local_view(q_buffer, 0)), token=qdo_wait)
            do_t = tlx.local_load(tlx.local_trans(tlx.local_view(do_buffer, 0)), token=qdo_wait)
            lse = tl.load(LSE + stats_base + offs_m, mask=offs_m < SQ, other=0.0)
            delta = tl.load(Delta + stats_base + offs_m, mask=offs_m < SQ, other=0.0)
            scores_t = tl.dot(k_tile, q_t)
            scores_t = scores_t * (SM_SCALE * log2e) - lse[None, :] * log2e
            valid = (offs_n[:, None] < SKV) & (offs_m[None, :] < SQ)
            if IS_CAUSAL:
                valid = valid & (offs_n[:, None] <= offs_m[None, :] + causal_shift)
            scores_t = tl.where(valid, scores_t, float("-inf"))
            p_t = tl.math.exp2(scores_t)
            dp_t = tl.dot(v_tile, do_t)
            ds_t = p_t * (dp_t - delta[None, :])
            dv = tl.dot(p_t.to(tl.bfloat16), do_tile, dv)
            dk = tl.dot(ds_t.to(tl.bfloat16), q_tile, dk)

    dk *= SM_SCALE
    if KV_SPLITS == 1:
        output_ptrs = kv_ptrs
    else:
        partial_head = ((pid_b * HKV + pid_hkv) * KV_SPLITS + pid_split).to(tl.int64)
        output_ptrs = partial_head * SKV * D + offs_n[:, None] * D + offs_d[None, :]
    tl.store(DK + output_ptrs, dk.to(tl.bfloat16), mask=kv_mask)
    tl.store(DV + output_ptrs, dv.to(tl.bfloat16), mask=kv_mask)


@triton.jit
def _attn_bwd_dkdv_d64_reduce_kernel(
    DK_PART,
    DV_PART,
    DK,
    DV,
    HKV: tl.constexpr,
    SKV: tl.constexpr,
    D: tl.constexpr,
    KV_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reduce fixed-order BF16 GQA partials in FP32 and narrow once."""
    tl.static_assert(D == 64 and BLOCK_N == 64)
    pid_n = tl.program_id(0)
    pid_hkv = tl.program_id(1)
    pid_b = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    mask = offs_n[:, None] < SKV
    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    for split in tl.static_range(0, KV_SPLITS):
        partial_head = ((pid_b * HKV + pid_hkv) * KV_SPLITS + split).to(tl.int64)
        partial_ptrs = partial_head * SKV * D + offs_n[:, None] * D + offs_d[None, :]
        dk += tl.load(DK_PART + partial_ptrs, mask=mask, other=0.0).to(tl.float32)
        dv += tl.load(DV_PART + partial_ptrs, mask=mask, other=0.0).to(tl.float32)
    output_head = (pid_b * HKV + pid_hkv).to(tl.int64)
    output_ptrs = output_head * SKV * D + offs_n[:, None] * D + offs_d[None, :]
    tl.store(DK + output_ptrs, dk.to(tl.bfloat16), mask=mask)
    tl.store(DV + output_ptrs, dv.to(tl.bfloat16), mask=mask)


def _launch_bwd_d64_dq(q, k, v, do, lse, delta, dq, sm_scale, causal, dispatch):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    dq_block_m = 32 if dispatch.owner_rows == 32 else 64
    _attn_bwd_dq_d64_direct_kernel[(triton.cdiv(sq, dispatch.owner_rows), hq, batch)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        HQ=hq,
        HKV=hkv,
        SQ=sq,
        SKV=skv,
        D=head_dim,
        BLOCK_M=dq_block_m,
        BLOCK_N=dispatch.key_rows,
        OWNER_ROWS=dispatch.owner_rows,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )


def _launch_bwd_d64_causal_dq(
    q,
    k,
    v,
    o,
    do,
    lse,
    delta,
    lse_term,
    dq,
    sm_scale,
    dispatch,
):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    if dispatch.stat_mode == _D64_MHA_POSITIVE:
        if lse_term is not None:
            raise ValueError("MHA positive dQ must not receive lse_term")
        kernel = _attn_bwd_dq_d64_causal_mha_kernel
    elif dispatch.stat_mode == _D64_GQA_SIGNED:
        if lse_term is None:
            raise ValueError("GQA signed dQ requires lse_term")
        kernel = _attn_bwd_dq_d64_causal_gqa8_kernel
    else:
        raise ValueError(f"unknown dQ stat mode {dispatch.stat_mode!r}")

    for launch in dispatch.dq_launches:
        grid = (batch * hq * launch.launch_tiles, )
        args = (q, k, v, o, do, lse, delta)
        if dispatch.stat_mode == _D64_GQA_SIGNED:
            args += (lse_term, )
        args += (dq, )
        kernel[grid](
            *args,
            SM_SCALE=sm_scale,
            HQ=hq,
            HKV=hkv,
            SQ=sq,
            SKV=skv,
            D=head_dim,
            OWNER_ROWS=dispatch.owner_rows,
            LOGICAL_N=dispatch.dq_logical_n,
            USE_DQ_XCD=dispatch.dq_use_xcd,
            SKIP_OWNER_TAIL=launch.skip_owner_tail,
            OWNER_PID_BASE=launch.owner_pid_base,
            LAUNCH_Q_TILES=launch.launch_q_tiles,
            OWNER_FRAGMENTS=launch.owner_fragments,
            GRID_OWNER_M=launch.grid_owner_m,
            KV_PIPELINE_STAGES=_D64_DQ_KV_STAGES,
            Q3_REGISTER_CLASS=_d64_q3_register_class(dispatch),
            num_warps=4,
            matrix_instr_nonkdim=_matrix_instr_nonkdim(),
        )


def _launch_bwd_d64_causal_mha_dkdv(q, k, v, do, lse, delta, dk, dv, sm_scale, dispatch):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    _require_d64_dispatch_variant(
        dispatch,
        "causal_scheduled_mha",
        stat_mode=_D64_MHA_POSITIVE,
        kv_splits=1,
    )
    grid = (batch * hkv * triton.cdiv(skv, 64), )
    _attn_bwd_dkdv_d64_causal_mha_kernel[grid](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dk,
        dv,
        SM_SCALE=sm_scale,
        HQ=hq,
        HKV=hkv,
        SQ=sq,
        SKV=skv,
        D=head_dim,
        BLOCK_M=32,
        BLOCK_N=64,
        LSE_MODE=_D64_LSE_NATURAL_LOG,
        DELTA_MODE=_D64_DELTA_POSITIVE,
        num_warps=2,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )


def _launch_bwd_d64_causal_gqa8_dkdv(
    q,
    k,
    v,
    do,
    lse_term,
    delta,
    dk_part,
    dv_part,
    sm_scale,
    dispatch,
):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    _require_d64_dispatch_variant(
        dispatch,
        "causal_scheduled_gqa8",
        stat_mode=_D64_GQA_SIGNED,
        kv_splits=_D64_CAUSAL_GQA8_KV_SPLITS,
    )
    use_gqa_xcd = dispatch.gqa_grid_mode != _D64_GQA_SPLIT_FAST
    use_xcd_n_fast = dispatch.gqa_grid_mode == _D64_GQA_XCD_N_FAST
    kv_splits = dispatch.kv_splits
    block_n = 128
    batch_stats4 = _d64_causal_gqa8_batch_stats4(sq, skv, dispatch)
    grid = (batch * hkv * kv_splits * triton.cdiv(skv, block_n), )
    _attn_bwd_dkdv_d64_causal_gqa8_kernel[grid](
        q,
        k,
        v,
        do,
        lse_term,
        delta,
        dk_part,
        dv_part,
        SM_SCALE=sm_scale,
        HQ=hq,
        HKV=hkv,
        SQ=sq,
        SKV=skv,
        D=head_dim,
        BLOCK_M=64,
        BLOCK_N=block_n,
        KV_SPLITS=kv_splits,
        USE_GQA_XCD=use_gqa_xcd,
        USE_XCD_N_FAST=use_xcd_n_fast,
        CYCLIC_QUERY_SPLIT=dispatch.cyclic_query_split,
        BATCH_STATS4=batch_stats4,
        LIFETIME_MODE=dispatch.dkdv_lifetime,
        LSE_MODE=_D64_LSE_NEG_LOG2E,
        DELTA_MODE=_D64_DELTA_NEGATED,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )


def _launch_bwd_d64_causal_gqa8_reduce(dk_part, dv_part, dk, dv):
    batch, hkv, skv, head_dim = dk.shape
    block_n = 64
    _attn_bwd_dkdv_d64_causal_gqa8_reduce_kernel[(triton.cdiv(skv, block_n), hkv, batch)](
        dk_part,
        dv_part,
        dk,
        dv,
        HKV=hkv,
        SKV=skv,
        D=head_dim,
        BLOCK_N=block_n,
        KV_SPLITS=dk_part.shape[2],
        num_warps=4,
    )


def _allocate_bwd_d64_kv_partials(k, kv_splits):
    if kv_splits == 1:
        return None, None
    batch, hkv, skv, head_dim = k.shape
    partial_shape = (batch, hkv, kv_splits, skv, head_dim)
    dk_part = torch.empty(partial_shape, device=k.device, dtype=k.dtype)
    return dk_part, torch.empty_like(dk_part)


def _allocate_bwd_d64_causal_gqa8_workspaces(q, k):
    batch, hq, sq, _d = q.shape
    _kb, hkv, skv, head_dim = k.shape
    lse_term = torch.empty((batch, hq, sq), device=q.device, dtype=torch.float32)
    partial_shape = (batch, hkv, _D64_CAUSAL_GQA8_KV_SPLITS, skv, head_dim)
    dk_part = torch.empty(partial_shape, device=k.device, dtype=torch.bfloat16)
    return lse_term, dk_part, torch.empty_like(dk_part)


def _allocate_bwd_d64_fused_workspaces(q, k, dispatch):
    _require_d64_dispatch_variant(dispatch,
                                  dispatch.family if dispatch.family == "causal_fused_n256" else "noncausal_fused_n256")
    dq_acc = torch.empty_like(q, dtype=torch.float32)
    if dispatch.kv_splits == 1:
        return dq_acc, None, None
    dk_part, dv_part = _allocate_bwd_d64_kv_partials(k, dispatch.kv_splits)
    return dq_acc, dk_part, dv_part


def _launch_bwd_d64_fused_n256(
    q,
    k,
    v,
    do,
    lse,
    delta,
    dq_acc,
    dk_owner,
    dv_owner,
    sm_scale,
    dispatch,
):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    grouped = hq != hkv and dispatch.kv_splits == 1
    _attn_bwd_d64_fused_n256_kernel[(triton.cdiv(skv, 256), hkv if grouped else hq, batch)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq_acc,
        dk_owner,
        dv_owner,
        SM_SCALE=sm_scale,
        HQ=hq,
        HKV=hkv,
        SQ=sq,
        SKV=skv,
        D=head_dim,
        BLOCK_M=32,
        BLOCK_N=256,
        KV_SPLITS=dispatch.kv_splits,
        GROUP_LOOP=grouped,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
        # PERF: gfx950 turns on the AMDGPU register-pressure trackers for every kernel. Here they make the
        # scheduler cut AGPR use at occupancy 1, where the lower pressure buys nothing, and cost 12%. Other
        # kernels keep the default: the D128 causal backward kernel spills without them.
        llvm_cl_opts=(("amdgpu-use-amdgpu-trackers", "false"), ),
    )


def _launch_bwd_d64_fused_n256_causal(q, k, v, do, lse, delta, dq_acc, dk, dv, sm_scale, dispatch):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    _require_d64_dispatch_variant(dispatch, "causal_fused_n256", kv_splits=1)
    _attn_bwd_d64_fused_n256_causal_kernel[(triton.cdiv(skv // 256, 2), hq, batch)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq_acc,
        dk,
        dv,
        SM_SCALE=sm_scale,
        HQ=hq,
        HKV=hkv,
        SQ=sq,
        SKV=skv,
        D=head_dim,
        BLOCK_M=32,
        BLOCK_N=256,
        KV_SPLITS=1,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
        # Matches the noncausal fused kernel: the trackers cut AGPR use at occupancy 1 for no gain.
        llvm_cl_opts=(("amdgpu-use-amdgpu-trackers", "false"), ),
    )


def _launch_bwd_d64_fused_dq_convert(dq_acc, dq):
    batch, hq, sq, head_dim = dq.shape
    block_m = 64
    _attn_bwd_d64_fused_dq_convert_kernel[(triton.cdiv(sq, block_m), batch * hq)](
        dq_acc,
        dq,
        N=sq,
        D=head_dim,
        BLOCK_M=block_m,
        num_warps=4,
    )


def _launch_bwd_d64_dkdv(q, k, v, do, lse, delta, dk_target, dv_target, sm_scale, causal, dispatch):
    batch, hq, sq, head_dim = q.shape
    _k_batch, hkv, skv, _k_head_dim = k.shape
    dkdv_block = 64
    _attn_bwd_dkdv_d64_direct_kernel[(triton.cdiv(skv, dkdv_block), hkv * dispatch.kv_splits, batch)](
        q,
        k,
        v,
        do,
        lse,
        delta,
        dk_target,
        dv_target,
        SM_SCALE=sm_scale,
        IS_CAUSAL=causal,
        HQ=hq,
        HKV=hkv,
        SQ=sq,
        SKV=skv,
        D=head_dim,
        BLOCK_M=dkdv_block,
        BLOCK_N=dkdv_block,
        KV_SPLITS=dispatch.kv_splits,
        num_warps=4,
        matrix_instr_nonkdim=_matrix_instr_nonkdim(),
    )


def _launch_bwd_d64_kv_reduce(dk_part, dv_part, dk, dv, dispatch):
    batch, hkv, skv, head_dim = dk.shape
    block_n = 64
    _attn_bwd_dkdv_d64_reduce_kernel[(triton.cdiv(skv, block_n), hkv, batch)](
        dk_part,
        dv_part,
        dk,
        dv,
        HKV=hkv,
        SKV=skv,
        D=head_dim,
        KV_SPLITS=dispatch.kv_splits,
        BLOCK_N=block_n,
        num_warps=4,
    )


def _run_bwd_d64_direct(q, k, v, do, lse, delta, dq, dk, dv, sm_scale, causal, dispatch):
    _validate_d64_dispatch(tuple(q.shape), tuple(k.shape), causal, dispatch)
    if dispatch.family not in {
            "noncausal_direct_n256",
            "causal_m192",
            "causal_m256",
    }:
        _invalid_d64_dispatch(dispatch, "family cannot use the direct route")
    _launch_bwd_d64_dq(q, k, v, do, lse, delta, dq, sm_scale, causal, dispatch)
    dk_part, dv_part = _allocate_bwd_d64_kv_partials(k, dispatch.kv_splits)
    dk_target = dk if dk_part is None else dk_part
    dv_target = dv if dv_part is None else dv_part
    _launch_bwd_d64_dkdv(q, k, v, do, lse, delta, dk_target, dv_target, sm_scale, causal, dispatch)
    if dk_part is not None:
        _launch_bwd_d64_kv_reduce(dk_part, dv_part, dk, dv, dispatch)


def _select_d64_dispatch_for_device(q, k, v, o, do, lse, sm_scale, causal):
    properties = torch.cuda.get_device_properties(q.device)
    bases_aligned_16 = all(tensor.data_ptr() % 16 == 0 for tensor in (q, k, v, o, do, lse))
    return _select_d64_dispatch(
        tuple(q.shape),
        tuple(k.shape),
        causal,
        arch=properties.gcnArchName,
        cu_count=properties.multi_processor_count,
        sm_scale=sm_scale,
        bases_aligned_16=bases_aligned_16,
    )


def _run_bwd_d64(q, k, v, o, do, lse, delta, dq, dk, dv, sm_scale, causal, dispatch):
    _validate_d64_dispatch(tuple(q.shape), tuple(k.shape), causal, dispatch)
    if dispatch.family == "causal_scheduled_gqa8":
        lse_term, dk_part, dv_part = _allocate_bwd_d64_causal_gqa8_workspaces(q, k)
        _launch_bwd_d64_causal_dq(
            q,
            k,
            v,
            o,
            do,
            lse,
            delta,
            lse_term,
            dq,
            sm_scale,
            dispatch,
        )
        _launch_bwd_d64_causal_gqa8_dkdv(
            q,
            k,
            v,
            do,
            lse_term,
            delta,
            dk_part,
            dv_part,
            sm_scale,
            dispatch,
        )
        _launch_bwd_d64_causal_gqa8_reduce(dk_part, dv_part, dk, dv)
        return
    if dispatch.family == "causal_scheduled_mha":
        _launch_bwd_d64_causal_dq(
            q,
            k,
            v,
            o,
            do,
            lse,
            delta,
            None,
            dq,
            sm_scale,
            dispatch,
        )
        _launch_bwd_d64_causal_mha_dkdv(
            q,
            k,
            v,
            do,
            lse,
            delta,
            dk,
            dv,
            sm_scale,
            dispatch,
        )
        return
    if dispatch.family == "causal_fused_n256":
        dq_acc, _dk_part, _dv_part = _allocate_bwd_d64_fused_workspaces(q, k, dispatch)
        _run_bwd_preprocess(o, do, delta, dq_acc=dq_acc)
        _launch_bwd_d64_fused_n256_causal(q, k, v, do, lse, delta, dq_acc, dk, dv, sm_scale, dispatch)
        _launch_bwd_d64_fused_dq_convert(dq_acc, dq)
        return
    if dispatch.family == "noncausal_fused_n256":
        dq_acc, dk_part, dv_part = _allocate_bwd_d64_fused_workspaces(q, k, dispatch)
        dk_owner = dk if dk_part is None else dk_part
        dv_owner = dv if dv_part is None else dv_part
        _run_bwd_preprocess(o, do, delta, dq_acc=dq_acc)
        _launch_bwd_d64_fused_n256(
            q,
            k,
            v,
            do,
            lse,
            delta,
            dq_acc,
            dk_owner,
            dv_owner,
            sm_scale,
            dispatch,
        )
        _launch_bwd_d64_fused_dq_convert(dq_acc, dq)
        if dk_part is not None:
            _launch_bwd_d64_kv_reduce(dk_part, dv_part, dk, dv, dispatch)
        return

    _run_bwd_preprocess(o, do, delta)
    _run_bwd_d64_direct(q, k, v, do, lse, delta, dq, dk, dv, sm_scale, causal, dispatch)
