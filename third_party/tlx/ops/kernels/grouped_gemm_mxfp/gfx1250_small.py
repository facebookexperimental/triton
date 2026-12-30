"""Small-workgroup grouped W4A4 / A8W4 GEMM for MoE decode on gfx1250, modeled on FlyDSL's decode expert GEMMs: one
(16- or 32-row M tile, N tile) per program, 2 or 4 waves, a 2-4 stage ring (weights by TDM; activations by TDM, or by
direct-to-LDS row copies through a slot table) and a 20-90 KB LDS footprint, so many workgroups share a CU and the
hardware scheduler balances the routed tiles and hides each workgroup's pipeline fill and epilogue (including the
fused SwiGLU + MXFP4 / MXFP8 epilogues). Programs past the routed tile count exit at once. The A8W4 MoE's prefill path
runs it on 128-row tiles (see ``grouped_gemm_mxfp_a8w4_small``)."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.runtime.jit import constexpr_function
from triton.language.extra.libdevice import fast_dividef, fast_tanhf
from triton.tlx.ops.kernels.mm_mxfp.gfx1250 import (
    PIPELINED_COMPILE_OPTIONS,
    _mxgemm_issue_load_b_data,
    mxgemm_issue_load_b_scale,
    _mxgemm_swiglu_mxfp4_rows,
    mxgemm_issue_loads,
    mxgemm_load_a_operand,
    mxgemm_load_b_operand,
    mxgemm_position_load_descriptor,
    operand_shared_layout,
    scale_shared_layout,
)


@triton.jit
def _e8m0_roundup(amax, INV_MAX: tl.constexpr):
    """Biased E8M0 of ceil_pow2(amax * INV_MAX) (RoundUp): no value clips."""
    bits = (amax * INV_MAX).to(tl.int32, bitcast=True)
    e = (bits >> 23) & 0xFF
    return e + ((e < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(tl.int32)


@triton.jit
def _swiglu_mxfp8_interleaved_rows(c_view, c_ptr, c_scale_ptr, M, N, row0, col0, stride_cm, stride_c_scale,
                                   TM: tl.constexpr, TN: tl.constexpr, out_rows=None):
    # FP32 columns with gate and up interleaved (gate j at column 2j, up j at 2j + 1). Writes MXFP8 silu(gate) * up:
    # E4M3 at c_ptr ([M, N / 2]) and one E8M0 per 32 outputs at c_scale_ptr ([M, N / 64]), ceil_pow2(amax / 448).
    v = tlx.local_load(c_view)
    g, u = tl.split(tl.reshape(v, (TM, TN // 2, 2)))
    # silu(g) = g * sigmoid(g) in the tanh form 0.5 * (1 + tanh(g / 2)), as serving computes it.
    y = g * (0.5 * (1.0 + fast_tanhf(g * 0.5))) * u
    yb = tl.reshape(y, (TM, TN // 64, 32))
    e = _e8m0_roundup(tl.max(tl.abs(yb), axis=2), 1.0 / 448.0)
    q = tl.reshape(yb * tl.exp2((127 - e).to(tl.float32))[:, :, None], (TM, TN // 2)).to(tl.float8e4nv)
    if out_rows is None:
        offs_m = row0 + tl.arange(0, TM)
        mask_m = offs_m < M
    else:
        offs_m = out_rows
        mask_m = out_rows >= 0
    offs_n = col0 // 2 + tl.arange(0, TN // 2)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], q,
             mask=mask_m[:, None] & (offs_n[None, :] < N // 2))
    offs_s = col0 // 64 + tl.arange(0, TN // 64)
    tl.store(c_scale_ptr + offs_m[:, None] * stride_c_scale + offs_s[None, :], e.to(tl.uint8),
             mask=mask_m[:, None] & (offs_s[None, :] < N // 64))


@constexpr_function
def _acc_layout(TM, TN):
    """The [TM, TN] FP32 accumulator of the 4-wave WMMA tile with tiles_per_warp (1, 4), as a layout over the row-major
    index m * TN + n: lanes 0-15 hold rows and lane bit 4 adds 8 columns; each lane holds 8 consecutive columns of each
    16-column WMMA tile, 4 consecutive tiles per warp (64 columns), warps along N, 16-row repeats in registers."""
    return tlx.layout(shape=((16, 2, 4), (8, 4, TM // 16)), stride=((TN, 8, 64), (1, 16, 16 * TN)))


@constexpr_function
def _half_layout(TM, TN):
    """``_acc_layout`` with each column pair reduced to one value (row-major index m * TN / 2 + n / 2)."""
    return tlx.layout(shape=((16, 2, 4), (4, 4, TM // 16)), stride=((TN // 2, 4, 32), (1, 8, 8 * TN)))


@triton.jit
def _lds_store_hazard_sleep():
    # gfx1250: a TDM store can read stale LDS data that ds_stores wrote just before it (ROCm/aiter #7202); a barrier
    # and a short sleep let those writes land.
    tlx.workgroup_barrier()
    tl.inline_asm_elementwise("s_sleep 2\ns_mov_b32 $0, 0", constraints="=s,~{memory}", args=[], dtype=tl.int32,
                              is_pure=False, pack=1)


@constexpr_function
def _unpadded_layout():
    return tlx.swizzled_shared_layout_encoding(1, 1, 1, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])


@triton.jit
def _swiglu_mxfp8_acc(v, c_ptr, c_scale_ptr, M, row0, col0, stride_cm, stride_c_scale, TM: tl.constexpr,
                      TN: tl.constexpr, BLOCKED_SCALES: tl.constexpr = False, m_tile=0):
    """``_swiglu_mxfp8_interleaved_rows`` (same math and order) on the accumulator in registers: with the layouts
    above each lane holds whole gate/up pairs and 16 of each 32-output scale group (the other 16 in lane + 16), so the
    SwiGLU, amax and scaling need no LDS staging. The quantized tile goes out in one tensor store from LDS (rows past
    M fall outside the descriptor); the scales [M, TN / 64] row-major, or with BLOCKED_SCALES tile-blocked
    [tile][N / 512][128 rows][8 B] (tile m_tile), which the next GEMM reads as one contiguous block per K step."""
    tl.static_assert(TN == 256 and tlx.num_warps() == 4)
    LA: tl.constexpr = _acc_layout(TM, TN)
    LH: tl.constexpr = _half_layout(TM, TN)
    v = tlx.require_layout(v, LA)
    g, u = tl.split(tlx.require_layout(tl.reshape(v, (TM, TN // 2, 2)), LA))
    g = tlx.require_layout(g, LH)
    u = tlx.require_layout(u, LH)
    y = g * (0.5 * (1.0 + fast_tanhf(g * 0.5))) * u
    yb = tlx.require_layout(tl.reshape(y, (TM, TN // 64, 32)), LH)
    e = _e8m0_roundup(tl.max(tl.abs(yb), axis=2), 1.0 / 448.0)
    q = tl.reshape(tlx.require_layout(yb * tl.exp2((127 - e).to(tl.float32))[:, :, None], LH), (TM, TN // 2))
    q = tlx.require_layout(q, LH).to(tl.float8e4nv)
    offs_m = row0 + tl.arange(0, TM)
    q_buf = tlx.local_alloc((TM, TN // 2), tl.float8e4nv, 1)
    q_view = tlx.local_view(q_buf, 0)
    tlx.local_store(q_view, q)
    _lds_store_hazard_sleep()
    q_desc = tl.make_tensor_descriptor(c_ptr + row0.to(tl.int64) * stride_cm + col0 // 2, shape=[M - row0, TN // 2],
                                       strides=[stride_cm, tl.constexpr(1)], block_shape=[TM, TN // 2])
    tlx.async_amd_descriptor_store(q_desc, q_view)
    offs_s = col0 // 64 + tl.arange(0, TN // 64)
    if BLOCKED_SCALES:
        # Each row's 8 bytes hold two tiles' scales; this tile's 4 bytes are contiguous.
        base = c_scale_ptr + m_tile.to(tl.int64) * (128 * stride_c_scale)
        ptrs = base + (offs_s // 8)[None, :] * 1024 + (offs_m - row0)[:, None] * 8 + (offs_s % 8)[None, :]
        tl.store(ptrs, e.to(tl.uint8), mask=(offs_m < M)[:, None])
    else:
        tl.store(c_scale_ptr + offs_m[:, None] * stride_c_scale + offs_s[None, :], e.to(tl.uint8), mask=(offs_m
                                                                                                         < M)[:, None])
    tlx.async_amd_descriptor_wait(0)


@triton.jit
def _swiglu_mxfp4_interleaved_rows(c_view, c_ptr, c_scale_ptr, M, N, row0, col0, stride_cm, stride_c_scale,
                                   TM: tl.constexpr, TN: tl.constexpr, out_rows=None):
    # FP32 columns with gate and up interleaved (gate j at column 2j, up j at 2j + 1). Writes silu(gate) * up rounded
    # to BF16 and quantized as AITER's dynamic_mxfp4_quant ("even" scales): E2M1 codes packed two per byte at c_ptr
    # ([M, N / 4]) and one E8M0 per 32 outputs at c_scale_ptr ([M, N / 64]), as AITER's Gluon moe_gemm_a4w4 GEMM1 does.
    v = tlx.local_load(c_view)
    g, u = tl.split(tl.reshape(v, (TM, TN // 2, 2)))
    y = (fast_dividef(g, 1.0 + tl.exp2(g * -1.4426950408889634)) * u).to(tl.bfloat16).to(tl.float32)
    yb = tl.reshape(y, (TM, TN // 64, 32))
    amax = tl.max(tl.abs(yb), axis=2)
    e = ((amax.to(tl.int32, bitcast=True) + 0x200000) & 0x7F800000) >> 23
    unb = tl.minimum(tl.maximum(e - 129, -127), 127)
    q = yb * tl.exp2((-unb).to(tl.float32))[:, :, None]
    one = tl.full((TM, TN // 64, 1), 127, tl.uint8)
    packed = tl.reshape(tlx.amd_scaled_downcast_fp4(q, one, axis=2), (TM, TN // 4))
    if out_rows is None:
        offs_m = row0 + tl.arange(0, TM)
        mask_m = offs_m < M
    else:
        offs_m = out_rows
        mask_m = out_rows >= 0
    offs_b = col0 // 4 + tl.arange(0, TN // 4)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_b[None, :], packed,
             mask=mask_m[:, None] & (offs_b[None, :] < N // 4))
    offs_s = col0 // 64 + tl.arange(0, TN // 64)
    tl.store(c_scale_ptr + offs_m[:, None] * stride_c_scale + offs_s[None, :], (unb + 127).to(tl.uint8),
             mask=mask_m[:, None] & (offs_s[None, :] < N // 64))


@triton.jit
def _swiglu_mxfp8_rows(c_view, c_ptr, c_scale_ptr, M, N, row0, col0, stride_cm, stride_c_scale, TM: tl.constexpr,
                       TN: tl.constexpr, out_rows=None):
    # Columns in permute_w13_for_swiglu_mxfp4 order (see _mxgemm_swiglu_mxfp4_rows), BF16-rounded. Writes MXFP8
    # silu(gate) * up: E4M3 at c_ptr ([M, N / 2]) and one E8M0 scale per 32 outputs at c_scale_ptr ([M, N / 64]), the
    # scale 2^(floor(log2(amax rounded to 2 mantissa bits)) - 8).
    tl.static_assert(TN % 256 == 0, "swiglu_mxfp8 small tiles need 256-column blocks")
    NB: tl.constexpr = TN // 256
    v = tlx.local_load(c_view).to(tl.float32)
    g, u = tl.split(tl.reshape(v, (TM, NB, 2, 4, 2, 2, 4, 2)))
    y = tl.permute(fast_dividef(g, 1.0 + tl.exp2(g * -1.4426950408889634)) * u, (0, 1, 3, 5, 2, 4, 6))
    yb = tl.reshape(y, (TM, NB * 4, 32))
    amax = tl.max(tl.abs(yb), axis=2)
    e = ((amax.to(tl.int32, bitcast=True) + 0x200000) & 0x7F800000) >> 23
    unb = tl.minimum(tl.maximum(e - 135, -127), 127)
    q = tl.reshape(yb * tl.exp2((-unb).to(tl.float32))[:, :, None], (TM, NB * 128)).to(tl.float8e4nv)
    if out_rows is None:
        offs_m = row0 + tl.arange(0, TM)
        mask_m = offs_m < M
    else:
        offs_m = out_rows
        mask_m = out_rows >= 0
    offs_n = col0 // 2 + tl.arange(0, NB * 128)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :], q,
             mask=mask_m[:, None] & (offs_n[None, :] < N // 2))
    offs_s = col0 // 64 + tl.arange(0, NB * 4)
    tl.store(c_scale_ptr + offs_m[:, None] * stride_c_scale + offs_s[None, :], (unb + 127).to(tl.uint8),
             mask=mask_m[:, None] & (offs_s[None, :] < N // 64))


@triton.jit
def _weight_pair(b_desc, bs_desc, b_buf, b_scale_buf, k_idx, pred, slot, BLOCK_K_SCALE: tl.constexpr,
                 BLOCK_K_PACKED: tl.constexpr, WEIGHT_CACHE: tl.constexpr, B_SHUFFLE16: tl.constexpr = False):
    # Weights and their scales in one fused TDM op (half the waves each), with the cache policy of a stream read
    # once per tile.
    H0: tl.constexpr = 1 if tlx.num_warps() == 2 else 3
    H1: tl.constexpr = 2 if tlx.num_warps() == 2 else 12
    # Rows per descriptor row: 128 for preshuffled weights and scales; 16 for 16x16-shuffled weights, 32 for n32k4
    # scales.
    WR: tl.constexpr = 16 if B_SHUFFLE16 else 128
    SR: tl.constexpr = 32 if B_SHUFFLE16 else 128
    b_d = mxgemm_position_load_descriptor(b_desc, [0, k_idx * BLOCK_K_PACKED * WR], pred, True)
    bs_d = mxgemm_position_load_descriptor(bs_desc, [0, k_idx * BLOCK_K_SCALE * SR], pred, True)
    # "none": the default cache policy.
    CM: tl.constexpr = "" if WEIGHT_CACHE == "none" else WEIGHT_CACHE
    tlx.async_amd_descriptor_load_fused([(b_d, tlx.local_view(b_buf, slot), H0),
                                         (bs_d, tlx.local_view(b_scale_buf, slot), H1)], cache_modifier=CM)


@triton.jit
def _issue_b_stage(b_desc, bs_desc, b_buf, b_scale_buf, k_idx, pred, slot, BLOCK_K_SCALE: tl.constexpr,
                   BLOCK_K_PACKED: tl.constexpr, NUM_BUFFERS: tl.constexpr, WEIGHT_CACHE: tl.constexpr,
                   B_SHUFFLE16: tl.constexpr = False):
    if WEIGHT_CACHE == "":
        tl.static_assert(not B_SHUFFLE16)
        mxgemm_issue_load_b_scale(bs_desc, b_scale_buf, k_idx, pred, BLOCK_K_SCALE * 128, NUM_BUFFERS, True,
                                  load_slot=slot)
        _mxgemm_issue_load_b_data(b_desc, b_buf, k_idx, pred, BLOCK_K_PACKED, NUM_BUFFERS, True, True, load_slot=slot)
    else:
        _weight_pair(b_desc, bs_desc, b_buf, b_scale_buf, k_idx, pred, slot, BLOCK_K_SCALE, BLOCK_K_PACKED,
                     WEIGHT_CACHE, B_SHUFFLE16)


@triton.jit
def _issue_stage(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf, k_idx, pred, slot,
                 BLOCK_K_A: tl.constexpr, BLOCK_K_PACKED: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
                 NUM_BUFFERS: tl.constexpr, WEIGHT_CACHE: tl.constexpr, B_SHUFFLE16: tl.constexpr = False,
                 SPLIT_TDM: tl.constexpr = False, BLOCKED_SCALES: tl.constexpr = False, BLOCK_M: tl.constexpr = 0,
                 PART: tl.constexpr = 0, SPLIT_A: tl.constexpr = False):
    if SPLIT_TDM:
        # Keep B and its scales separate so all four waves issue weight loads.
        tl.static_assert(tlx.num_warps() == 4 and B_SHUFFLE16)
        CM: tl.constexpr = "" if WEIGHT_CACHE == "none" else WEIGHT_CACHE
        b_d = mxgemm_position_load_descriptor(b_desc, [0, k_idx * BLOCK_K_PACKED * 16], pred, True)
        bs_d = mxgemm_position_load_descriptor(bs_desc, [0, k_idx * BLOCK_K_SCALE * 32], pred, True)
        a_d = mxgemm_position_load_descriptor(a_desc, [0, k_idx * BLOCK_K_A], pred, True)
        if BLOCKED_SCALES:
            # Tile-blocked A scales: K step k is block k, one contiguous row of the tile's rows * 8 bytes.
            as_d = mxgemm_position_load_descriptor(as_desc, [k_idx, 0], pred, True)
            as_view = tlx.local_reinterpret(tlx.local_view(a_scale_buf, slot), tl.uint8, [1, BLOCK_M * 8],
                                            layout=_unpadded_layout())
        else:
            as_d = mxgemm_position_load_descriptor(as_desc, [0, k_idx * BLOCK_K_SCALE], pred, True)
            as_view = tlx.local_view(a_scale_buf, slot)
        # PART 0 primes the full stage, 1 issues B, 2 issues A. A fused pair counts once per wave.
        if PART != 2:
            tlx.async_amd_descriptor_load(b_d, tlx.local_view(b_buf, slot), cache_modifier=CM)
            tlx.async_amd_descriptor_load(bs_d, tlx.local_view(b_scale_buf, slot), cache_modifier=CM)
        if PART != 1:
            if SPLIT_A:
                # Waves 0-1 load activations, waves 2-3 load their scales.
                tlx.async_amd_descriptor_load_fused([(a_d, tlx.local_view(a_buf, slot), 3), (as_d, as_view, 12)])
            else:
                tlx.async_amd_descriptor_load(a_d, tlx.local_view(a_buf, slot))
                tlx.async_amd_descriptor_load(as_d, as_view)
    elif WEIGHT_CACHE == "":
        tl.static_assert(not B_SHUFFLE16)
        mxgemm_issue_loads(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf, k_idx, pred,
                           BLOCK_K_A, BLOCK_K_PACKED, BLOCK_K_SCALE * 128, NUM_BUFFERS, True, False, True, "none",
                           load_slot=slot, CLAMP_BOUNDS=True, B_SCALE_PRESHUFFLE=True, B_PRESHUFFLE=True,
                           SCALE_CLAMP_BOUNDS=True)
    else:
        _weight_pair(b_desc, bs_desc, b_buf, b_scale_buf, k_idx, pred, slot, BLOCK_K_SCALE, BLOCK_K_PACKED,
                     WEIGHT_CACHE, B_SHUFFLE16)
        H0: tl.constexpr = 1 if tlx.num_warps() == 2 else 3
        H1: tl.constexpr = 2 if tlx.num_warps() == 2 else 12
        a_d = mxgemm_position_load_descriptor(a_desc, [0, k_idx * BLOCK_K_A], pred, True)
        as_d = mxgemm_position_load_descriptor(as_desc, [0, k_idx * BLOCK_K_SCALE], pred, True)
        tlx.async_amd_descriptor_load_fused([(a_d, tlx.local_view(a_buf, slot), H0),
                                             (as_d, tlx.local_view(a_scale_buf, slot), H1)])


@triton.jit
def _issue_gather_a(a_ptrs, as_ptrs, a_buf, a_scale_buf, k_idx, slot, BLOCK_K_A: tl.constexpr,
                    BLOCK_K_SCALE: tl.constexpr):
    # A rows (and their scales) come through per-row pointers, so they are copied with async loads; the weight tile
    # and its scales stay on TDM. The copies are unmasked: every row pointer is valid (see the caller) and tail stages
    # re-read the last K step.
    ca = tlx.async_load(a_ptrs + k_idx * BLOCK_K_A, tlx.local_view(a_buf, slot))
    cs = tlx.async_load(as_ptrs + k_idx * (BLOCK_K_SCALE // 4), tlx.local_view(a_scale_buf, slot))
    tlx.async_load_commit_group([ca, cs])


@triton.jit
def _load_b_shuffle16(b_buf, b_scale_buf, slot, BLOCK_N: tl.constexpr, BLOCK_K_PACKED: tl.constexpr,
                      BLOCK_K_SCALE: tl.constexpr):
    """B [BLOCK_K/2, BLOCK_N] and its scales [BLOCK_N, BLOCK_K/32] from a stage in the shuffle16 layouts: weights
    16x16-shuffled (per 16 rows, the rows' 16-byte K chunks in turn), scales n32k4 (per 32 rows, the rows' 4 scales of
    one 128-wide K step in turn). AITER's ``shuffle_weight(layout=(16, 16))`` and ``shuffle_scale_n32k4`` produce
    them."""
    b_view = tlx.local_reshape(tlx.local_view(b_buf, slot), [BLOCK_N // 16, BLOCK_K_PACKED // 16, 16, 16])
    b_view = tlx.local_reshape(tlx.local_trans(b_view, (0, 2, 1, 3)), [BLOCK_N, BLOCK_K_PACKED])
    s_view = tlx.local_reshape(tlx.local_view(b_scale_buf, slot), [BLOCK_N // 32, BLOCK_K_SCALE // 4, 32, 4])
    s_view = tlx.local_reshape(tlx.local_trans(s_view, (0, 2, 1, 3)), [BLOCK_N, BLOCK_K_SCALE])
    return tlx.local_load(tlx.local_trans(b_view)), tlx.local_load(s_view)


@triton.jit
def _load_b_shuffle16_sub(b_buf, b_scale_buf, slot, ks, NSUB: tl.constexpr, BLOCK_N: tl.constexpr,
                          BLOCK_K_PACKED: tl.constexpr, BLOCK_K_SCALE: tl.constexpr):
    """K subtile ks of NSUB of ``_load_b_shuffle16``'s stage: each 16-row weight group's K chunks and each 32-row
    scale group's 128-wide K steps are contiguous, so a K subtile is one column range of the stage."""
    KP: tl.constexpr = BLOCK_K_PACKED // NSUB
    KS: tl.constexpr = BLOCK_K_SCALE // NSUB
    b_view = tlx.local_reshape(tlx.local_view(b_buf, slot), [BLOCK_N // 16, BLOCK_K_PACKED // 16, 16, 16])
    b_view = tlx.local_reshape(tlx.local_trans(b_view, (0, 2, 1, 3)), [BLOCK_N, BLOCK_K_PACKED])
    b_view = tlx.local_slice(b_view, [0, ks * KP], [BLOCK_N, KP])
    s_view = tlx.local_reshape(tlx.local_view(b_scale_buf, slot), [BLOCK_N // 32, BLOCK_K_SCALE // 4, 32, 4])
    s_view = tlx.local_reshape(tlx.local_trans(s_view, (0, 2, 1, 3)), [BLOCK_N, BLOCK_K_SCALE])
    s_view = tlx.local_slice(s_view, [0, ks * KS], [BLOCK_N, KS])
    return tlx.local_load(tlx.local_trans(b_view)), tlx.local_load(s_view)


@triton.jit
def _mma_step(a_buf, a_scale_buf, b_buf, b_scale_buf, i, acc, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              BLOCK_K: tl.constexpr, DIV_A: tl.constexpr, BLOCK_K_PACKED: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
              NUM_BUFFERS: tl.constexpr, DTYPE_A: tl.constexpr, TILES_PER_WARP: tl.constexpr, B_SHUFFLE16: tl.constexpr,
              K_SUBTILES: tl.constexpr = 1, ACTIVATIONS_FIRST: tl.constexpr = False,
              STAGGER_PREFETCH: tl.constexpr = False, BLOCKED_A_SCALES: tl.constexpr = False, a_desc=None, b_desc=None,
              as_desc=None, bs_desc=None):
    """acc += the K step in ring slot i % NUM_BUFFERS (TDM-loaded A and weights). With K_SUBTILES > 1 (shuffle16) the
    step runs as that many K subtiles in order, each read from LDS just before its dot (the WMMAs accumulate in the
    same order either way)."""
    if K_SUBTILES > 1:
        tl.static_assert(B_SHUFFLE16 and BLOCK_K // K_SUBTILES >= 128)
        for ks in tl.static_range(K_SUBTILES):
            a, scale_a = mxgemm_load_a_operand(a_buf, a_scale_buf, i, 0, ks, BLOCK_M, BLOCK_K, DIV_A, 32, BLOCK_K_SCALE,
                                               0, 4, NUM_BUFFERS, 1, K_SUBTILES, False, True)
            b, scale_b = _load_b_shuffle16_sub(b_buf, b_scale_buf, i % NUM_BUFFERS, ks, K_SUBTILES, BLOCK_N,
                                               BLOCK_K_PACKED, BLOCK_K_SCALE)
            acc = tlx.dot_scaled(a, scale_a, DTYPE_A, b, scale_b, "e2m1", acc, tiles_per_warp=TILES_PER_WARP)
            if STAGGER_PREFETCH and ks == 0:
                # Issue the other operand between the two K subtiles.
                tlx.amd_sched_barrier()
                _issue_stage(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf, i + 1, True,
                             (i + 1) % 2, BLOCK_K, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, "none", True, True,
                             BLOCKED_A_SCALES, BLOCK_M, PART=1 if ACTIVATIONS_FIRST else 2, SPLIT_A=ACTIVATIONS_FIRST)
                tlx.amd_sched_barrier()
        return acc
    a, scale_a = mxgemm_load_a_operand(a_buf, a_scale_buf, i, 0, 0, BLOCK_M, BLOCK_K, DIV_A, 32, BLOCK_K_SCALE, 0, 4,
                                       NUM_BUFFERS, 1, 1, False, True)
    if B_SHUFFLE16:
        b, scale_b = _load_b_shuffle16(b_buf, b_scale_buf, i % NUM_BUFFERS, BLOCK_N, BLOCK_K_PACKED, BLOCK_K_SCALE)
    else:
        b, scale_b = mxgemm_load_b_operand(b_buf, b_scale_buf, i, 0, 0, BLOCK_N, BLOCK_K, 2, 32, BLOCK_K_SCALE,
                                           BLOCK_N // 128, 4, NUM_BUFFERS, 1, 1, True, True, B_PRESHUFFLE=True)
    return tlx.dot_scaled(a, scale_a, DTYPE_A, b, scale_b, "e2m1", acc, tiles_per_warp=TILES_PER_WARP)


@triton.jit
def _count_tile(counts_ptr, m_tile, rows_max, GROUPS: tl.constexpr, GROUPS_P2: tl.constexpr, BLOCK_M: tl.constexpr):
    """M tile ``m_tile`` of expert-major tiling over an expert-sorted slot list (expert e's entries follow those of the
    experts below it): (valid, first list entry, rows, expert). No tile is valid if the counts exceed rows_max."""
    offs_e = tl.arange(0, GROUPS_P2)
    sizes = tl.load(counts_ptr + offs_e, mask=offs_e < GROUPS, other=0)
    tiles = tl.cdiv(sizes, BLOCK_M)
    expert = tl.sum((tl.cumsum(tiles, axis=0) <= m_tile).to(tl.int32), axis=0)
    before = offs_e < expert
    local = m_tile - tl.sum(tl.where(before, tiles, 0), axis=0)
    rows = tl.sum(tl.where(offs_e == expert, sizes, 0), axis=0) - local * BLOCK_M
    row0 = tl.sum(tl.where(before, sizes, 0), axis=0).to(tl.int64) + local * BLOCK_M
    return (m_tile < tl.sum(tiles, axis=0)) & (tl.sum(sizes, axis=0) <= rows_max), row0, rows, expert


@triton.jit
def _tile_bases(a_ptr, b_ptr, a_scale, b_scale, row0, expert, n_tile, stride_am, stride_scale, stride_be, stride_bse,
                stride_b_scale, K: tl.constexpr, BLOCK_N: tl.constexpr, B_SHUFFLE16: tl.constexpr = False):
    # 64-bit offsets: the expert weights can exceed 2 GiB (e.g. 256 experts of 8192 x 4096 E2M1).
    expert = expert.to(tl.int64)
    n_tile = n_tile.to(tl.int64)
    row0 = row0.to(tl.int64)
    a_base = a_ptr + row0 * stride_am
    as_base = a_scale + row0 * stride_scale
    b_base = b_ptr + expert * stride_be + n_tile * (BLOCK_N // 128) * (K // 2 * 128)
    bs_base = b_scale + expert * stride_bse + n_tile * (BLOCK_N // (32 if B_SHUFFLE16 else 128)) * stride_b_scale
    return a_base, as_base, b_base, bs_base


@triton.jit
def _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert, n_tile,
                     stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse,
                     N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr, NUM_BUFFERS: tl.constexpr, TILES_PER_WARP: tl.constexpr,
                     EPILOGUE: tl.constexpr, DTYPE_A: tl.constexpr, SLOT_DIV: tl.constexpr, SCATTER_OUT: tl.constexpr,
                     WEIGHT_CACHE: tl.constexpr, B_SHUFFLE16: tl.constexpr = False, PEELED_DRAIN: tl.constexpr = False,
                     K_SUBTILES: tl.constexpr = 1, STORE_LDS: tl.constexpr = False, B_ROW_PAD: tl.constexpr = False,
                     ACC_EPILOGUE: tl.constexpr = False, SPLIT_TDM: tl.constexpr = False,
                     BLOCKED_SCALES: tl.constexpr = False, m_tile=0, ACTIVATIONS_FIRST: tl.constexpr = False,
                     STAGGER_PREFETCH: tl.constexpr = False):
    """One (rows <= BLOCK_M) x BLOCK_N output tile of ``grouped_mxgemm_w4a4_small_kernel``: allocations, K loop and
    epilogue."""
    tl.static_assert(DTYPE_A == "e2m1" or DTYPE_A == "e4m3")
    DIV_A: tl.constexpr = 2 if DTYPE_A == "e2m1" else 1
    BLOCK_K_A: tl.constexpr = BLOCK_K // DIV_A
    BLOCK_K_PACKED: tl.constexpr = BLOCK_K // 2
    BLOCK_K_SCALE: tl.constexpr = BLOCK_K // 32
    BLOCK_K_SCALE_LOAD: tl.constexpr = 16 if BLOCK_K_SCALE < 16 else BLOCK_K_SCALE
    K_ITERS: tl.constexpr = K // BLOCK_K
    GATHER: tl.constexpr = SLOT_DIV > 0
    # TDM ops per stage that each wave waits on: unfused, one per operand; fused, one per pair.
    if WEIGHT_CACHE == "":
        LOADS_IN_BATCH: tl.constexpr = 2 if GATHER else 4
    elif SPLIT_TDM and not GATHER:
        LOADS_IN_BATCH: tl.constexpr = 4
    else:
        LOADS_IN_BATCH: tl.constexpr = 1 if GATHER else 2
    # With BLOCKED_SCALES, the store epilogue reads tile-blocked A scales; the SwiGLU epilogue writes them.
    BLOCKED_A_SCALES: tl.constexpr = BLOCKED_SCALES and EPILOGUE == "store"
    a_base, as_base, b_base, bs_base = _tile_bases(a_ptr, b_ptr, a_scale, b_scale, row0, expert, n_tile, stride_am,
                                                   stride_scale, stride_be, stride_bse, stride_b_scale, K, BLOCK_N,
                                                   B_SHUFFLE16)
    a_layout: tl.constexpr = operand_shared_layout([BLOCK_M, BLOCK_K_A])
    WR: tl.constexpr = 16 if B_SHUFFLE16 else 128
    SR: tl.constexpr = 32 if B_SHUFFLE16 else 128
    b_shape: tl.constexpr = (BLOCK_N // WR, BLOCK_K_PACKED * WR)
    a_scale_shape: tl.constexpr = (BLOCK_M, BLOCK_K_SCALE_LOAD)
    b_scale_shape: tl.constexpr = (BLOCK_N // SR, BLOCK_K_SCALE * SR)
    a_buf = tlx.local_alloc((BLOCK_M, BLOCK_K_A), tlx.dtype_of(a_ptr), NUM_BUFFERS, layout=a_layout)
    if B_ROW_PAD:
        # 16-byte pads per 1024 bytes instead of 8 per 256.
        b_buf = tlx.local_alloc(
            b_shape, tl.uint8, NUM_BUFFERS, layout=tlx.padded_shared_layout_encoding.with_identity_for([[1024, 16]],
                                                                                                       b_shape, [1, 0]))
    else:
        b_buf = tlx.local_alloc(b_shape, tl.uint8, NUM_BUFFERS, layout=scale_shared_layout(b_shape))
    if GATHER:
        a_scale_buf = tlx.local_alloc((BLOCK_M, BLOCK_K_SCALE // 4), tl.int32, NUM_BUFFERS)
    elif BLOCKED_A_SCALES:
        a_scale_buf = tlx.local_alloc((BLOCK_M, BLOCK_K_SCALE), tl.uint8, NUM_BUFFERS, layout=_unpadded_layout())
    else:
        a_scale_buf = tlx.local_alloc(a_scale_shape, tl.uint8, NUM_BUFFERS, layout=scale_shared_layout(a_scale_shape))
    b_scale_buf = tlx.local_alloc(b_scale_shape, tl.uint8, NUM_BUFFERS, layout=scale_shared_layout(b_scale_shape))
    if GATHER or SCATTER_OUT:
        offs_r = tl.arange(0, BLOCK_M)
        in_tile = offs_r < rows
        # Rows past the tile's count read the tile's first slot again; their results are never stored.
        slots = tl.load(slot_table + row0 + tl.where(in_tile, offs_r, 0)).to(tl.int64)
        out_rows = tl.where(in_tile, slots, -1)
    if GATHER:
        a_rows = slots // SLOT_DIV
        a_ptrs = a_ptr + a_rows[:, None] * stride_am + tl.arange(0, BLOCK_K_A)[None, :]
        # Scales travel as 32-bit words (a direct-to-LDS copy moves at least 4 bytes per lane).
        as_ptrs = (a_scale.to(tl.pointer_type(tl.int32), bitcast=True) + a_rows[:, None] * (stride_scale // 4) +
                   tl.arange(0, BLOCK_K_SCALE // 4)[None, :])
    a_desc = tl.make_tensor_descriptor(a_base, shape=[rows, K // DIV_A], strides=[stride_am, tl.constexpr(1)],
                                       block_shape=[BLOCK_M, BLOCK_K_A])
    b_desc = tl.make_tensor_descriptor(b_base, shape=[BLOCK_N // WR,
                                                      K // 2 * WR], strides=[K // 2 * WR, tl.constexpr(1)],
                                       block_shape=[BLOCK_N // WR, BLOCK_K_PACKED * WR])
    if BLOCKED_A_SCALES:
        # Tile-blocked A scales [tile][K / 256][128 rows][8 B].
        tl.static_assert(BLOCK_K_SCALE == 8 and not GATHER and SPLIT_TDM)
        as_desc = tl.make_tensor_descriptor(a_scale + m_tile.to(tl.int64) * (128 * stride_scale),
                                            shape=[K // 256,
                                                   1024], strides=[1024, tl.constexpr(1)], block_shape=[1, BLOCK_M * 8])
    else:
        as_desc = tl.make_tensor_descriptor(as_base, shape=[rows, K // 32], strides=[stride_scale,
                                                                                     tl.constexpr(1)],
                                            block_shape=[BLOCK_M, BLOCK_K_SCALE_LOAD])
    bs_desc = tl.make_tensor_descriptor(bs_base, shape=[BLOCK_N // SR,
                                                        K // 32 * SR], strides=[stride_b_scale,
                                                                                tl.constexpr(1)],
                                        block_shape=[BLOCK_N // SR, BLOCK_K_SCALE * SR])
    for p in tl.static_range(NUM_BUFFERS - 1):
        if GATHER:
            _issue_b_stage(b_desc, bs_desc, b_buf, b_scale_buf, p, True, p, BLOCK_K_SCALE, BLOCK_K_PACKED, NUM_BUFFERS,
                           WEIGHT_CACHE, B_SHUFFLE16)
        else:
            _issue_stage(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf, p, True, p,
                         BLOCK_K_A, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, WEIGHT_CACHE, B_SHUFFLE16, SPLIT_TDM,
                         BLOCKED_A_SCALES, BLOCK_M, SPLIT_A=ACTIVATIONS_FIRST)
    if GATHER:
        # The weight stages go out first: they do not wait on the slot-table lookup that the A addresses need.
        for p in tl.static_range(NUM_BUFFERS - 1):
            _issue_gather_a(a_ptrs, as_ptrs, a_buf, a_scale_buf, p, p, BLOCK_K_A, BLOCK_K_SCALE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    PENDING: tl.constexpr = NUM_BUFFERS - 1
    PEEL: tl.constexpr = PEELED_DRAIN and not GATHER
    if STAGGER_PREFETCH:
        tl.static_assert(PEEL and NUM_BUFFERS == 2 and K_SUBTILES == 2 and K_ITERS >= 2)
    if PEEL:
        FIRST: tl.constexpr = 2 if ACTIVATIONS_FIRST else 1
        PENDING_FIRST: tl.constexpr = 1 if ACTIVATIONS_FIRST else 2
        # Main loop without predicated issues, then the last NUM_BUFFERS - 1 steps unrolled with decreasing waits.
        for i in tl.range(0, K_ITERS - PENDING):
            jl = i + PENDING
            _issue_stage(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf, jl, True,
                         jl % NUM_BUFFERS, BLOCK_K_A, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, WEIGHT_CACHE,
                         B_SHUFFLE16, SPLIT_TDM, BLOCKED_A_SCALES, BLOCK_M, PART=FIRST if STAGGER_PREFETCH else 0,
                         SPLIT_A=ACTIVATIONS_FIRST)
            tlx.async_amd_descriptor_wait(PENDING_FIRST if STAGGER_PREFETCH else PENDING * LOADS_IN_BATCH)
            acc = _mma_step(a_buf, a_scale_buf, b_buf, b_scale_buf, i, acc, BLOCK_M, BLOCK_N, BLOCK_K, DIV_A,
                            BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, DTYPE_A, TILES_PER_WARP, B_SHUFFLE16,
                            K_SUBTILES, ACTIVATIONS_FIRST, STAGGER_PREFETCH, BLOCKED_A_SCALES, a_desc, b_desc, as_desc,
                            bs_desc)
        for d in tl.static_range(PENDING):
            tlx.async_amd_descriptor_wait((PENDING - 1 - d) * LOADS_IN_BATCH)
            acc = _mma_step(a_buf, a_scale_buf, b_buf, b_scale_buf, K_ITERS - PENDING + d, acc, BLOCK_M, BLOCK_N,
                            BLOCK_K, DIV_A, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, DTYPE_A, TILES_PER_WARP,
                            B_SHUFFLE16, K_SUBTILES)
    for i in tl.range(0, 0 if PEEL else K_ITERS):
        jl = i + NUM_BUFFERS - 1
        if GATHER:
            _issue_b_stage(b_desc, bs_desc, b_buf, b_scale_buf, tl.minimum(jl, K_ITERS - 1), jl < K_ITERS,
                           jl % NUM_BUFFERS, BLOCK_K_SCALE, BLOCK_K_PACKED, NUM_BUFFERS, WEIGHT_CACHE, B_SHUFFLE16)
            _issue_gather_a(a_ptrs, as_ptrs, a_buf, a_scale_buf, tl.minimum(jl, K_ITERS - 1), jl % NUM_BUFFERS,
                            BLOCK_K_A, BLOCK_K_SCALE)
            ready = tlx.async_load_wait_group(PENDING)
        else:
            _issue_stage(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf,
                         tl.minimum(jl, K_ITERS - 1), jl < K_ITERS, jl % NUM_BUFFERS, BLOCK_K_A, BLOCK_K_PACKED,
                         BLOCK_K_SCALE, NUM_BUFFERS, WEIGHT_CACHE, B_SHUFFLE16, SPLIT_TDM, BLOCKED_A_SCALES, BLOCK_M)
        tlx.async_amd_descriptor_wait(PENDING * LOADS_IN_BATCH)
        if GATHER:
            slot = i % NUM_BUFFERS
            a = tlx.local_load(tlx.local_view(a_buf, slot), token=ready)
            scale_a = tlx.local_load(
                tlx.local_reinterpret(tlx.local_view(a_scale_buf, slot), tl.uint8, [BLOCK_M, BLOCK_K_SCALE]),
                token=ready)
        else:
            a, scale_a = mxgemm_load_a_operand(a_buf, a_scale_buf, i, 0, 0, BLOCK_M, BLOCK_K, DIV_A, 32, BLOCK_K_SCALE,
                                               0, 4, NUM_BUFFERS, 1, 1, False, True)
        if B_SHUFFLE16:
            b, scale_b = _load_b_shuffle16(b_buf, b_scale_buf, i % NUM_BUFFERS, BLOCK_N, BLOCK_K_PACKED, BLOCK_K_SCALE)
        else:
            b, scale_b = mxgemm_load_b_operand(b_buf, b_scale_buf, i, 0, 0, BLOCK_N, BLOCK_K, 2, 32, BLOCK_K_SCALE,
                                               BLOCK_N // 128, 4, NUM_BUFFERS, 1, 1, True, True, B_PRESHUFFLE=True)
        acc = tlx.dot_scaled(a, scale_a, DTYPE_A, b, scale_b, "e2m1", acc, tiles_per_warp=TILES_PER_WARP)
    if (EPILOGUE == "swiglu_mxfp4" or EPILOGUE == "swiglu_mxfp8" or EPILOGUE == "swiglu_mxfp8_interleaved"
            or EPILOGUE == "swiglu_mxfp4_interleaved"):
        tl.static_assert(BLOCK_N % 256 == 0, "fused SwiGLU epilogues need 256-column blocks")
        rows_out = out_rows if SCATTER_OUT else None
        if EPILOGUE == "swiglu_mxfp8_interleaved" and ACC_EPILOGUE:
            tl.static_assert(not SCATTER_OUT)
            _swiglu_mxfp8_acc(acc, c_ptr, c_scale_ptr, row0 + rows, row0, n_tile * BLOCK_N, stride_cm, stride_c_scale,
                              BLOCK_M, BLOCK_N, BLOCKED_SCALES, m_tile)
        elif EPILOGUE == "swiglu_mxfp8_interleaved" or EPILOGUE == "swiglu_mxfp4_interleaved":
            # Rows padded by 4 floats: the accumulator stores (a row per lane) fall in distinct LDS banks.
            e_buf = tlx.local_alloc(
                (BLOCK_M, BLOCK_N), tl.float32, 1,
                layout=tlx.padded_shared_layout_encoding.with_identity_for([[BLOCK_N, 4]], [BLOCK_M, BLOCK_N], [1, 0]))
            e_view = tlx.local_view(e_buf, 0)
            tlx.local_store(e_view, acc)
            if EPILOGUE == "swiglu_mxfp8_interleaved":
                _swiglu_mxfp8_interleaved_rows(e_view, c_ptr, c_scale_ptr, row0 + rows, N, row0, n_tile * BLOCK_N,
                                               stride_cm, stride_c_scale, BLOCK_M, BLOCK_N, out_rows=rows_out)
            else:
                _swiglu_mxfp4_interleaved_rows(e_view, c_ptr, c_scale_ptr, row0 + rows, N, row0, n_tile * BLOCK_N,
                                               stride_cm, stride_c_scale, BLOCK_M, BLOCK_N, out_rows=rows_out)
        else:
            e_buf = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.bfloat16, 1)
            e_view = tlx.local_view(e_buf, 0)
            tlx.local_store(e_view, acc.to(tl.bfloat16))
            if EPILOGUE == "swiglu_mxfp4":
                _mxgemm_swiglu_mxfp4_rows(e_view, c_ptr, c_scale_ptr, row0 + rows, N, row0, n_tile * BLOCK_N, stride_cm,
                                          stride_c_scale, BLOCK_M, BLOCK_N, out_rows=rows_out)
            else:
                _swiglu_mxfp8_rows(e_view, c_ptr, c_scale_ptr, row0 + rows, N, row0, n_tile * BLOCK_N, stride_cm,
                                   stride_c_scale, BLOCK_M, BLOCK_N, out_rows=rows_out)
    else:
        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        if SCATTER_OUT:
            c_rows = out_rows
            c_mask = out_rows >= 0
        else:
            c_rows = row0 + offs_m
            c_mask = offs_m < rows
        if STORE_LDS:
            # One tensor store per tile from LDS (rows padded by 16 bytes); rows past the tile's count fall outside
            # the descriptor and are dropped.
            tl.static_assert(not SCATTER_OUT)
            c_buf = tlx.local_alloc(
                (BLOCK_M, BLOCK_N), c_ptr.dtype.element_ty, 1,
                layout=tlx.padded_shared_layout_encoding.with_identity_for([[BLOCK_N, 8]], [BLOCK_M, BLOCK_N], [1, 0]))
            c_view = tlx.local_view(c_buf, 0)
            tlx.local_store(c_view, acc.to(c_ptr.dtype.element_ty))
            _lds_store_hazard_sleep()
            c_desc = tl.make_tensor_descriptor(c_ptr + row0.to(tl.int64) * stride_cm + n_tile * BLOCK_N,
                                               shape=[rows, BLOCK_N], strides=[stride_cm, tl.constexpr(1)],
                                               block_shape=[BLOCK_M, BLOCK_N])
            tlx.async_amd_descriptor_store(c_desc, c_view)
            tlx.async_amd_descriptor_wait(0)
        else:
            tl.store(c_ptr + c_rows[:, None] * stride_cm + (n_tile * BLOCK_N + offs_n)[None, :],
                     acc.to(c_ptr.dtype.element_ty), mask=c_mask[:, None])


@triton.jit
def _scalar_i64(ptr):
    return tl.inline_asm_elementwise("s_load_b64 $0, $1, 0x0\n\ts_wait_kmcnt 0x0", "=&s,s", [ptr], dtype=tl.int64,
                                     is_pure=True, pack=1)


@triton.jit
def _scalar_tile_meta3(total_ptr, meta0_ptr, meta1_ptr):
    return tl.inline_asm_elementwise(
        "s_load_b64 $0, $3, 0x0\n\ts_load_b64 $1, $4, 0x0\n\ts_load_b64 $2, $5, 0x0\n\ts_wait_kmcnt 0x0",
        "=&s,=&s,=&s,s,s,s", [total_ptr, meta0_ptr, meta1_ptr], dtype=(tl.int64, tl.int64, tl.int64), is_pure=True,
        pack=1)


@triton.jit
def grouped_mxgemm_w4a4_small_kernel(
        a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, tile_meta0, tile_meta1, tile_count, GM, stride_am,
        stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N: tl.constexpr,
        K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, NUM_BUFFERS: tl.constexpr,
        TILES_PER_WARP: tl.constexpr, EPILOGUE: tl.constexpr, DTYPE_A: tl.constexpr = "e2m1", rows_max=0,
        GROUPS: tl.constexpr = 0, GROUPS_P2: tl.constexpr = 1, slot_table=None, SLOT_DIV: tl.constexpr = 0,
        SCATTER_OUT: tl.constexpr = False, MIXED_M: tl.constexpr = False, WEIGHT_CACHE: tl.constexpr = "",
        B_SHUFFLE16: tl.constexpr = False, M_GROUP: tl.constexpr = 1, PEELED_DRAIN: tl.constexpr = False,
        EAGER_TILE_META: tl.constexpr = False, SCALAR_META: tl.constexpr = False, K_SUBTILES: tl.constexpr = 1,
        STORE_LDS: tl.constexpr = False, B_ROW_PAD: tl.constexpr = False, ACC_EPILOGUE: tl.constexpr = False,
        SPLIT_TDM: tl.constexpr = False, BLOCKED_SCALES: tl.constexpr = False, PERSISTENT: tl.constexpr = False,
        first_m=0, TAIL32: tl.constexpr = False, ACTIVATIONS_FIRST: tl.constexpr = False,
        STAGGER_PREFETCH: tl.constexpr = False):
    """C[rows, N] (BF16) = A[rows, K] (E2M1 or E4M3 by DTYPE_A, per-32 E8M0 scales) x B[expert]^T (E2M1) for the routed
    tile of this program in ``grouped_gemm_mxfp``'s device tile map (tile_count = [tiles, rows]); B and its scales
    preshuffled. With ``EPILOGUE="swiglu_mxfp4"`` or ``"swiglu_mxfp8"`` (B rows in ``permute_w13_for_swiglu_mxfp4``
    order, BLOCK_N a multiple of 256) the tile is staged in LDS as BF16 and written as quantized silu(gate) * up:
    MXFP4 codes at c_ptr [GM, N / 4] or E4M3 at c_ptr [GM, N / 2], and E8M0 scales at c_scale_ptr [GM, N / 64]. With
    B_SHUFFLE16, B is 16x16-shuffled and its scales n32k4 (``_load_b_shuffle16``). ``"swiglu_mxfp8_interleaved"``
    takes gate/up-interleaved B rows and quantizes the FP32 SwiGLU (``_swiglu_mxfp8_interleaved_rows``). With GROUPS
    > 0 the tiles come from per-expert counts instead (tile_meta0 = int32 counts [GROUPS]; see ``_count_tile``) over
    an expert-sorted list of slots, slot_table [rows_max]: tile row r is list entry i = row0 + r, holding slot s. A
    row i is read by TDM, or with SLOT_DIV > 0, A row s // SLOT_DIV is async-copied through a per-row pointer; C row
    i is written, or with SCATTER_OUT, C row s.
    With MIXED_M, a tile of at most BLOCK_M / 2 rows runs the BLOCK_M / 2-row body (tiles stay BLOCK_M-row, so each
    expert's weights are read once per N tile). M_GROUP > 1 orders the programs in groups of M_GROUP consecutive M
    tiles per N tile; PEELED_DRAIN runs the last ring steps of a TDM-fed tile outside the K loop; EAGER_TILE_META
    loads a tile-map entry before knowing whether the tile is valid (the tile map arrays must cover the grid's M
    tiles); with SCALAR_META, empty programs exit after a scalar load of the count alone and valid tiles then load
    the rest by scalar loads. K_SUBTILES, STORE_LDS, B_ROW_PAD, ACC_EPILOGUE, SPLIT_TDM and BLOCKED_SCALES: see
    ``grouped_gemm_mxfp_a8w4_small``."""
    tl.static_assert(DTYPE_A == "e2m1" or DTYPE_A == "e4m3")
    TILES_N: tl.constexpr = N // BLOCK_N
    K_ITERS: tl.constexpr = K // BLOCK_K
    tl.static_assert(N % BLOCK_N == 0 and K % BLOCK_K == 0 and K_ITERS >= NUM_BUFFERS)
    tl.static_assert(GROUPS > 0 or not (SLOT_DIV > 0 or SCATTER_OUT))
    pid = tl.program_id(0)
    if PERSISTENT:
        # Each workgroup visits disjoint tiles. The map changes on each graph replay.
        tl.static_assert(GROUPS == 0 and M_GROUP == 1 and SCALAR_META and BLOCKED_SCALES)
        count = _scalar_i64(tile_count).to(tl.int32)
        n_tile = pid % TILES_N
        for m_tile in tl.range(first_m + pid // TILES_N, count, tl.num_programs(0) // TILES_N, disable_licm=True):
            total, meta0, meta1 = _scalar_tile_meta3(tile_count + 1, tile_meta0 + m_tile, tile_meta1 + m_tile)
            if (total <= GM) & ((meta0 | meta1) >= 0):
                row0 = (meta0 & 0xFFFFFFFF) + (meta1 >> 32) * BLOCK_M
                rows = (meta0 >> 32) - (meta1 >> 32) * BLOCK_M
                expert = meta1 & 0xFFFFFFFF
                if MIXED_M and rows <= BLOCK_M // 2:
                    _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert,
                                     n_tile, stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale,
                                     stride_be, stride_bse, N, K, BLOCK_M // 2, BLOCK_N, BLOCK_K, NUM_BUFFERS,
                                     TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV, SCATTER_OUT, WEIGHT_CACHE,
                                     B_SHUFFLE16, PEELED_DRAIN, K_SUBTILES, STORE_LDS, B_ROW_PAD, ACC_EPILOGUE,
                                     SPLIT_TDM, BLOCKED_SCALES, m_tile, ACTIVATIONS_FIRST, STAGGER_PREFETCH)
                else:
                    _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert,
                                     n_tile, stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale,
                                     stride_be, stride_bse, N, K, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS,
                                     TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV, SCATTER_OUT, WEIGHT_CACHE,
                                     B_SHUFFLE16, PEELED_DRAIN, K_SUBTILES, STORE_LDS, B_ROW_PAD, ACC_EPILOGUE,
                                     SPLIT_TDM, BLOCKED_SCALES, m_tile, ACTIVATIONS_FIRST, STAGGER_PREFETCH)
                # Finish using the shared buffers before reusing them on the next tile.
                tlx.workgroup_barrier()
        return
    if M_GROUP > 1:
        # Contiguous-M swizzle (as DeepGEMM and FlyDSL): up to M_GROUP M tiles run back to back on each weight block.
        grid_m = tl.num_programs(0) // TILES_N
        group = pid // (M_GROUP * TILES_N)
        first_m = group * M_GROUP
        group_size = tl.minimum(grid_m - first_m, M_GROUP)
        r = pid - group * (M_GROUP * TILES_N)
        m_tile = first_m + r % group_size
        n_tile = r // group_size
    else:
        m_tile = pid // TILES_N
        n_tile = pid % TILES_N
    if GROUPS > 0:
        valid, row0, rows, expert = _count_tile(tile_meta0, m_tile, rows_max, GROUPS, GROUPS_P2, BLOCK_M)
        if not valid:
            return
    elif EAGER_TILE_META:
        # The count, row total and entry loads in one round trip. Valid entries are non-negative; testing them keeps
        # their loads ahead of the exit branch.
        if SCALAR_META:
            # Kernels with FP8 conversions get a mode register write at entry that the backend treats as a memory
            # clobber, which turns uniform tl.loads into vector loads with a longer round trip.
            count = _scalar_i64(tile_count)
            if m_tile >= count.to(tl.int32):
                return
            total, meta0, meta1 = _scalar_tile_meta3(tile_count + 1, tile_meta0 + m_tile, tile_meta1 + m_tile)
        else:
            count = tl.load(tile_count)
            total = tl.load(tile_count + 1)
            meta0 = tl.load(tile_meta0 + m_tile)
            meta1 = tl.load(tile_meta1 + m_tile)
        if (m_tile >= count.to(tl.int32)) | (total > GM) | ((meta0 | meta1) < 0):
            return
        row0 = (meta0 & 0xFFFFFFFF) + (meta1 >> 32) * BLOCK_M
        rows = (meta0 >> 32) - (meta1 >> 32) * BLOCK_M
        expert = meta1 & 0xFFFFFFFF
    else:
        if m_tile >= tl.load(tile_count).to(tl.int32):
            return
        if tl.load(tile_count + 1) > GM:
            return
        meta0 = tl.load(tile_meta0 + m_tile)
        meta1 = tl.load(tile_meta1 + m_tile)
        row0 = (meta0 & 0xFFFFFFFF) + (meta1 >> 32) * BLOCK_M
        rows = (meta0 >> 32) - (meta1 >> 32) * BLOCK_M
        expert = meta1 & 0xFFFFFFFF
    if TAIL32 and rows <= 32:
        _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert, n_tile,
                         stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N,
                         K, 32, BLOCK_N, BLOCK_K, NUM_BUFFERS, TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV, SCATTER_OUT,
                         WEIGHT_CACHE, B_SHUFFLE16, PEELED_DRAIN, K_SUBTILES, STORE_LDS, B_ROW_PAD, ACC_EPILOGUE,
                         SPLIT_TDM, BLOCKED_SCALES, m_tile, ACTIVATIONS_FIRST, STAGGER_PREFETCH)
    elif MIXED_M and rows <= BLOCK_M // 2:
        _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert, n_tile,
                         stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N,
                         K, BLOCK_M // 2, BLOCK_N, BLOCK_K, NUM_BUFFERS, TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV,
                         SCATTER_OUT, WEIGHT_CACHE, B_SHUFFLE16, PEELED_DRAIN, K_SUBTILES, STORE_LDS, B_ROW_PAD,
                         ACC_EPILOGUE, SPLIT_TDM, BLOCKED_SCALES, m_tile, ACTIVATIONS_FIRST, STAGGER_PREFETCH)
    else:
        _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert, n_tile,
                         stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N,
                         K, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV,
                         SCATTER_OUT, WEIGHT_CACHE, B_SHUFFLE16, PEELED_DRAIN, K_SUBTILES, STORE_LDS, B_ROW_PAD,
                         ACC_EPILOGUE, SPLIT_TDM, BLOCKED_SCALES, m_tile, ACTIVATIONS_FIRST, STAGGER_PREFETCH)


class SlotTiles(NamedTuple):
    """Expert-major tiles over an expert-sorted slot list: ``slot_table`` (int32, at least ``rows_max`` entries) holds
    expert 0's ``counts[0]`` slots, then expert 1's, and so on; ``rows_max`` bounds the total (sizes the grid and the
    row-indexed operands). List entry i holding slot s reads A row i, or row s // slot_div with ``slot_div`` > 0, and
    writes C row i, or row s with ``scatter_out``."""
    counts: torch.Tensor
    slot_table: torch.Tensor
    rows_max: int
    block_m: int
    slot_div: int
    scatter_out: bool


def _launch_small(x, x_scale, w, w_scale, tile_map, out, out_scale, epilogue, dtype_a, block_n, block_k, num_buffers,
                  num_warps, tiles_per_warp, mixed_m=False, weight_cache="", weight_layout="preshuffled", m_group=1,
                  peeled_drain=False, k_subtiles=1, waves_per_eu=0, store_lds=False, scalar_meta=False, b_row_pad=False,
                  acc_epilogue=False, split_tdm=False, blocked_scales=False, persistent_groups=0, direct_m=0,
                  tail32=False, prefetch=None):
    gm = x.shape[0]
    groups, n, _ = w.shape
    k = x.shape[1] * (2 if dtype_a == "e2m1" else 1)
    block_m = tile_map.block_m
    if mixed_m and block_m < 32:
        raise ValueError(f"mixed_m needs tiles of at least 32 rows; got {block_m}")
    if n % block_n or k % block_k or k // block_k < num_buffers:
        raise ValueError(f"small grouped GEMM needs N divisible by {block_n} and K by {block_k} (at least "
                         f"{num_buffers} K steps); got N={n}, K={k}")
    # With a slot list, C rows are list entries or slots ([rows_max, *]); A rows are entries or slots // slot_div.
    gm_out = tile_map.rows_max if isinstance(tile_map, SlotTiles) else gm
    if isinstance(tile_map, SlotTiles):
        a_rows = triton.cdiv(gm_out, tile_map.slot_div) if tile_map.slot_div else gm_out
        if gm < a_rows:
            raise ValueError(f"SlotTiles: x needs {a_rows} rows; got {gm}")
    out_cols = {
        "store": n, "swiglu_mxfp4": n // 4, "swiglu_mxfp8": n // 2, "swiglu_mxfp8_interleaved": n // 2,
        "swiglu_mxfp4_interleaved": n // 4
    }
    out_dtype = {
        "swiglu_mxfp4": torch.uint8, "swiglu_mxfp8": torch.float8_e4m3fn, "swiglu_mxfp8_interleaved":
        torch.float8_e4m3fn, "swiglu_mxfp4_interleaved": torch.uint8
    }
    if epilogue not in out_cols or tuple(out.shape) != (gm_out, out_cols[epilogue]):
        raise ValueError(f"small grouped GEMM: epilogue must be one of {sorted(out_cols)} with out [{gm_out}, "
                         f"{out_cols.get(epilogue)}]; got {epilogue!r}, out {list(out.shape)}")
    if blocked_scales and not (block_m == 128 and block_k == 256 and k % 512 == 0 and dtype_a == "e4m3" and split_tdm
                               and not isinstance(tile_map, SlotTiles) and
                               (epilogue == "store" or
                                (epilogue == "swiglu_mxfp8_interleaved" and acc_epilogue and n % 512 == 0))):
        raise ValueError("small grouped GEMM: blocked_scales needs E4M3 x, 128-row tiles, block_k=256, K % 512 == 0, "
                         "split_tdm, a device tile map, and the store epilogue or the acc_epilogue "
                         "swiglu_mxfp8_interleaved epilogue with N % 512 == 0")
    # Tile-blocked scales ([tile][row length / 256][128][8]) take a whole 128-row block per possible M tile.
    sc_rows = (triton.cdiv(gm, block_m) + min(groups, gm) - 1) * block_m if blocked_scales else gm_out
    if blocked_scales and epilogue == "store" and (x_scale.shape[0] < sc_rows or x_scale.shape[1] != k // 32):
        raise ValueError(f"small grouped GEMM: blocked x_scale needs at least [{sc_rows}, {k // 32}]")
    if epilogue != "store" and (block_n % 256 or out.dtype != out_dtype[epilogue] or out_scale is None
                                or out_scale.shape[1] != n // 64 or
                                (out_scale.shape[0] < sc_rows if blocked_scales else out_scale.shape[0] != gm_out)):
        sc_shape = f"at least [{sc_rows}, {n // 64}]" if blocked_scales else f"[{gm_out}, {n // 64}]"
        raise ValueError(f"{epilogue} needs block_n % 256 == 0, {out_dtype[epilogue]} out and out_scale {sc_shape}")
    x_scale_u8 = x_scale.view(torch.uint8)
    w_scale_u8 = w_scale.view(torch.uint8)
    if weight_layout not in ("preshuffled", "shuffle16"):
        raise ValueError(f"small grouped GEMM: weight_layout must be 'preshuffled' or 'shuffle16'; got "
                         f"{weight_layout!r}")
    shuffle16 = weight_layout == "shuffle16"
    rows_per_scale_row = 32 if shuffle16 else 128
    if tuple(w_scale_u8.shape) != (groups, n // rows_per_scale_row, k // 32 * rows_per_scale_row):
        raise ValueError(f"small grouped GEMM: {weight_layout} w_scale must be [{groups}, {n // rows_per_scale_row}, "
                         f"{k // 32 * rows_per_scale_row}]; got {list(w_scale_u8.shape)}")
    if shuffle16 and not weight_cache:
        raise ValueError("small grouped GEMM: the shuffle16 weight layout needs a weight_cache policy")
    if isinstance(tile_map, SlotTiles):
        if tile_map.counts.numel() != groups or tile_map.slot_table.numel() < tile_map.rows_max:
            raise ValueError(f"SlotTiles needs {groups} counts and a slot list of {tile_map.rows_max} entries")
        rows_max = tile_map.rows_max
        max_m_tiles = triton.cdiv(rows_max, block_m) + min(groups, rows_max) - 1
        meta = (tile_map.counts, tile_map.counts, tile_map.counts)
        tiles_kw = dict(rows_max=rows_max, GROUPS=groups, GROUPS_P2=triton.next_power_of_2(groups),
                        slot_table=tile_map.slot_table, SLOT_DIV=tile_map.slot_div, SCATTER_OUT=tile_map.scatter_out)
    else:
        max_m_tiles = triton.cdiv(gm, block_m) + min(groups, gm) - 1
        meta = (tile_map.tile_meta0, tile_map.tile_meta1, tile_map.tile_count)
        # Tile maps whose entry arrays cover every M tile of the grid let empty tiles read an entry too.
        eager = min(tile_map.tile_meta0.numel(), tile_map.tile_meta1.numel()) >= max_m_tiles
        tiles_kw = dict(EAGER_TILE_META=eager)
    if m_group < 1:
        raise ValueError(f"small grouped GEMM: m_group must be positive; got {m_group}")
    if max_m_tiles <= 0:
        return out if epilogue == "store" else (out, out_scale)
    if k_subtiles > 1:
        if not (shuffle16 and peeled_drain):
            raise ValueError("small grouped GEMM: k_subtiles needs shuffle16 weights and peeled_drain")
        tiles_kw = dict(tiles_kw, K_SUBTILES=k_subtiles)
    if store_lds:
        if epilogue != "store" or isinstance(tile_map, SlotTiles):
            raise ValueError("small grouped GEMM: store_lds needs the store epilogue and a device tile map")
        tiles_kw = dict(tiles_kw, STORE_LDS=True)
    if split_tdm:
        if not (shuffle16 and num_warps == 4 and weight_cache):
            raise ValueError("small grouped GEMM: split_tdm needs shuffle16 weights, 4 warps and a weight_cache")
        tiles_kw = dict(tiles_kw, SPLIT_TDM=True)
    if acc_epilogue:
        if not (epilogue == "swiglu_mxfp8_interleaved" and num_warps == 4 and block_n == 256
                and tuple(tiles_per_warp) == (1, 4) and not isinstance(tile_map, SlotTiles)):
            raise ValueError("small grouped GEMM: acc_epilogue needs the swiglu_mxfp8_interleaved epilogue, 4 warps, "
                             "256-column blocks, tiles_per_warp (1, 4) and a device tile map")
        tiles_kw = dict(tiles_kw, ACC_EPILOGUE=True)
    if b_row_pad:
        if not shuffle16:
            raise ValueError("small grouped GEMM: b_row_pad needs shuffle16 weights")
        tiles_kw = dict(tiles_kw, B_ROW_PAD=True)
    if blocked_scales:
        tiles_kw = dict(tiles_kw, BLOCKED_SCALES=True)
    if scalar_meta and tiles_kw.get("EAGER_TILE_META"):
        tiles_kw = dict(tiles_kw, SCALAR_META=True)
    if waves_per_eu:
        tiles_kw = dict(tiles_kw, waves_per_eu=waves_per_eu)
    grid = max_m_tiles * (n // block_n)
    if direct_m < 0 or (direct_m and not persistent_groups):
        raise ValueError("direct_m needs a persistent grid and must be nonnegative")
    if persistent_groups:
        if persistent_groups < 0 or persistent_groups % (n // block_n):
            raise ValueError("persistent grid must contain complete rows of N tiles")
        if not (m_group == 1 and tiles_kw.get("SCALAR_META") and blocked_scales):
            raise ValueError("persistent mode requires blocked scales, scalar metadata and m_group=1")

    if tail32:
        if not (mixed_m and blocked_scales and not persistent_groups):
            raise ValueError("tail32 requires direct mixed-M tiles with blocked scales")
        tiles_kw["TAIL32"] = True
    if prefetch is not None:
        if prefetch not in ("weights", "activations"):
            raise ValueError("prefetch must be 'weights' or 'activations'")
        if not (blocked_scales and peeled_drain and k_subtiles == 2 and num_buffers == 2 and weight_cache == "none"):
            raise ValueError("staggered prefetch requires double-buffered prefill with two K subtiles")
        tiles_kw.update(ACTIVATIONS_FIRST=prefetch == "activations", STAGGER_PREFETCH=True)

    def launch(size, **scheduler):
        grouped_mxgemm_w4a4_small_kernel[(size, )](
            x, w, out, out if out_scale is None else out_scale, x_scale_u8, w_scale_u8, *meta, gm, x.stride(0),
            out.stride(0), 0 if out_scale is None else out_scale.stride(0), x_scale_u8.stride(0), w_scale_u8.stride(1),
            w.stride(0), w_scale_u8.stride(0), N=n, K=k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            NUM_BUFFERS=num_buffers, TILES_PER_WARP=tiles_per_warp, EPILOGUE=epilogue, DTYPE_A=dtype_a, MIXED_M=mixed_m,
            num_warps=num_warps, WEIGHT_CACHE=weight_cache, B_SHUFFLE16=shuffle16, M_GROUP=m_group,
            PEELED_DRAIN=peeled_drain, **tiles_kw, **scheduler, **PIPELINED_COMPILE_OPTIONS)

    if persistent_groups:
        if direct_m:
            launch(min(max_m_tiles, direct_m) * (n // block_n))
        if direct_m < max_m_tiles:
            launch(min(grid, persistent_groups), PERSISTENT=True, first_m=direct_m)
    else:
        launch(grid)
    return out if epilogue == "store" else (out, out_scale)


def grouped_gemm_mxfp_w4a4_small(x, x_scale, w, w_scale, tile_map, out, block_n=128, block_k=128, num_buffers=2,
                                 num_warps=2, tiles_per_warp=(1, 1), out_scale=None, epilogue="store", mixed_m=False,
                                 weight_cache="", weight_layout="preshuffled", m_group=1, peeled_drain=False,
                                 k_subtiles=1, waves_per_eu=0, store_lds=False, scalar_meta=False, b_row_pad=False,
                                 acc_epilogue=False, split_tdm=False, blocked_scales=False):
    """``out[r] = x[r] @ w[expert(r)]^T`` for the routed rows of ``tile_map``, with E2M1 ``x`` [GM, K/2] and E8M0
    scales [GM, K/32], preshuffled E2M1 ``w`` [E, N, K/2] and preshuffled scales, into BF16 ``out`` [GM, N]. With a
    ``SlotTiles`` tile map, ``out`` has ``rows_max`` rows. ``mixed_m`` (32-row tiles) runs a tile of at
    most 16 rows with the 16-row body. With ``weight_cache`` (a load cache modifier such as ``".cs"``), each K step loads
    the weight tile and its scales in one fused TDM op with that cache policy. ``epilogue="swiglu_mxfp4_interleaved"``
    takes gate/up-interleaved rows (gate j at row 2j, up j at 2j + 1) and writes the FP32 silu(gate) * up, rounded to
    BF16, as MXFP4 ``out`` [GM, N/4] (uint8) and ``out_scale`` [GM, N/64]. ``weight_layout`` as in
    ``grouped_gemm_mxfp_a8w4_small``. ``m_group`` > 1 runs up to that many consecutive M tiles back to back on each
    weight tile (for experts with several M tiles); ``peeled_drain`` runs the last ring steps of TDM-fed tiles outside
    the K loop. Neither changes the result."""
    return _launch_small(x, x_scale, w, w_scale, tile_map, out, out_scale, epilogue, "e2m1", block_n, block_k,
                         num_buffers, num_warps, tiles_per_warp, mixed_m, weight_cache, weight_layout, m_group,
                         peeled_drain, k_subtiles, waves_per_eu, store_lds, scalar_meta, b_row_pad, acc_epilogue,
                         split_tdm, blocked_scales)


def grouped_gemm_mxfp_a8w4_small(x, x_scale, w, w_scale, tile_map, out, block_n=128, block_k=128, num_buffers=2,
                                 num_warps=2, tiles_per_warp=(1, 1), out_scale=None, epilogue="store", mixed_m=False,
                                 weight_cache="", weight_layout="preshuffled", m_group=1, peeled_drain=False,
                                 k_subtiles=1, waves_per_eu=0, store_lds=False, scalar_meta=False, b_row_pad=False,
                                 acc_epilogue=False, split_tdm=False, blocked_scales=False, persistent_groups=0,
                                 direct_m=0, tail32=False, prefetch=None):
    """``grouped_gemm_mxfp_w4a4_small`` with MXFP8 activations: float8_e4m3fn ``x`` [GM, K] and E8M0 scales
    [GM, K/32]. ``epilogue="swiglu_mxfp8"`` writes float8_e4m3fn ``out`` [GM, N/2] and ``out_scale`` [GM, N/64].
    ``epilogue="swiglu_mxfp8_interleaved"`` does the same for gate/up-interleaved rows (gate j at row 2j, up j at
    2j + 1) from the FP32 accumulators, with silu in the tanh form g * 0.5 * (1 + tanh(g / 2)) and scales
    ceil_pow2(amax / 448). ``weight_layout="shuffle16"`` (with
    ``weight_cache``) reads ``w`` 16x16-shuffled (per 16 rows, the rows' 16-byte K chunks in turn) and ``w_scale``
    [E, N/32, K] in n32k4 order (per 32 rows, the rows' 4 scales of each 128-wide K step in turn), as AITER's
    ``shuffle_weight(layout=(16, 16))`` and ``shuffle_scale_n32k4`` lay them out.

    For 128-row tiles (``moe_mxfp4_a8w4``'s prefill path): ``k_subtiles`` runs each K step as that many K subtiles
    (shuffle16, ``peeled_drain``); ``split_tdm`` (4 warps, shuffle16) issues each operand in its own TDM op;
    ``b_row_pad`` pads the weight ring 16 bytes per 1 KB; ``scalar_meta`` reads the tile map with scalar loads, empty
    programs exiting after the count; ``store_lds`` (store epilogue) writes each BF16 tile in one tensor store from
    LDS; ``acc_epilogue`` (``swiglu_mxfp8_interleaved``, 4 warps, 256-column blocks, ``tiles_per_warp=(1, 4)``)
    quantizes in registers and writes each FP8 tile in one tensor store. ``blocked_scales`` (128-row tiles,
    ``block_k=256``, ``split_tdm``) lays out the E8M0 scales of the FP8 rows tile-blocked, each row's scale bytes in
    8-byte pieces, [tile][row length / 256][128 rows][8 B]: ``acc_epilogue`` writes ``out_scale`` that way (N a
    multiple of 512) and the store epilogue reads ``x_scale`` that way (K a multiple of 512); either holds
    (cdiv(GM, 128) + min(E, GM) - 1) * 128 rows.
    ``waves_per_eu`` is the backend occupancy hint.
    With tail32, a final tile with at most 32 rows uses a 32-row body. With prefetch set to weights or
    activations, issue that operand first and the other after the first K subtile.
    ``persistent_groups`` caps the number of workgroups for a grid-stride pass over the live M tiles. It must
    be a multiple of N / block_n. ``direct_m`` optionally schedules a prefix of M tiles with the usual kernel,
    with the persistent pass covering any overflow. Both launches read the same device-side tile count."""
    if x.dtype != torch.float8_e4m3fn:
        raise ValueError(f"grouped_gemm_mxfp_a8w4_small: x must be float8_e4m3fn; got {x.dtype}")
    return _launch_small(x, x_scale, w, w_scale, tile_map, out, out_scale, epilogue, "e4m3", block_n, block_k,
                         num_buffers, num_warps, tiles_per_warp, mixed_m, weight_cache, weight_layout, m_group,
                         peeled_drain, k_subtiles, waves_per_eu, store_lds, scalar_meta, b_row_pad, acc_epilogue,
                         split_tdm, blocked_scales, persistent_groups, direct_m, tail32, prefetch)
