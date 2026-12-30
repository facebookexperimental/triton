"""Small-workgroup grouped W4A4 / A8W4 GEMM for MoE decode on gfx1250, modeled on FlyDSL's decode expert GEMMs: one
(16- or 32-row M tile, N tile) per program, 2 or 4 waves, a 2-4 stage ring (weights by TDM; activations by TDM, or by
direct-to-LDS row copies through a slot table) and a 20-90 KB LDS footprint, so many workgroups share a CU and the
hardware scheduler balances the routed tiles and hides each workgroup's pipeline fill and epilogue (including the
fused SwiGLU + MXFP4 / MXFP8 epilogues). Programs past the routed tile count exit at once."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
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
    tlx.async_amd_descriptor_load_fused([(b_d, tlx.local_view(b_buf, slot), H0),
                                         (bs_d, tlx.local_view(b_scale_buf, slot), H1)], cache_modifier=WEIGHT_CACHE)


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
                 NUM_BUFFERS: tl.constexpr, WEIGHT_CACHE: tl.constexpr, B_SHUFFLE16: tl.constexpr = False):
    if WEIGHT_CACHE == "":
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
def _mma_step(a_buf, a_scale_buf, b_buf, b_scale_buf, i, acc, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              BLOCK_K: tl.constexpr, DIV_A: tl.constexpr, BLOCK_K_PACKED: tl.constexpr, BLOCK_K_SCALE: tl.constexpr,
              NUM_BUFFERS: tl.constexpr, DTYPE_A: tl.constexpr, TILES_PER_WARP: tl.constexpr,
              B_SHUFFLE16: tl.constexpr):
    """acc += the K step in ring slot i % NUM_BUFFERS (TDM-loaded A and weights)."""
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
                     WEIGHT_CACHE: tl.constexpr, B_SHUFFLE16: tl.constexpr = False, PEELED_DRAIN: tl.constexpr = False):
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
    else:
        LOADS_IN_BATCH: tl.constexpr = 1 if GATHER else 2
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
    b_buf = tlx.local_alloc(b_shape, tl.uint8, NUM_BUFFERS, layout=scale_shared_layout(b_shape))
    if GATHER:
        a_scale_buf = tlx.local_alloc((BLOCK_M, BLOCK_K_SCALE // 4), tl.int32, NUM_BUFFERS)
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
                         BLOCK_K_A, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, WEIGHT_CACHE, B_SHUFFLE16)
    if GATHER:
        # The weight stages go out first: they do not wait on the slot-table lookup that the A addresses need.
        for p in tl.static_range(NUM_BUFFERS - 1):
            _issue_gather_a(a_ptrs, as_ptrs, a_buf, a_scale_buf, p, p, BLOCK_K_A, BLOCK_K_SCALE)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    PENDING: tl.constexpr = NUM_BUFFERS - 1
    PEEL: tl.constexpr = PEELED_DRAIN and not GATHER
    if PEEL:
        # Main loop without predicated issues, then the last NUM_BUFFERS - 1 steps unrolled with decreasing waits.
        for i in tl.range(0, K_ITERS - PENDING):
            jl = i + PENDING
            _issue_stage(a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, a_scale_buf, b_scale_buf, jl, True,
                         jl % NUM_BUFFERS, BLOCK_K_A, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, WEIGHT_CACHE,
                         B_SHUFFLE16)
            tlx.async_amd_descriptor_wait(PENDING * LOADS_IN_BATCH)
            acc = _mma_step(a_buf, a_scale_buf, b_buf, b_scale_buf, i, acc, BLOCK_M, BLOCK_N, BLOCK_K, DIV_A,
                            BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, DTYPE_A, TILES_PER_WARP, B_SHUFFLE16)
        for d in tl.static_range(PENDING):
            tlx.async_amd_descriptor_wait((PENDING - 1 - d) * LOADS_IN_BATCH)
            acc = _mma_step(a_buf, a_scale_buf, b_buf, b_scale_buf, K_ITERS - PENDING + d, acc, BLOCK_M, BLOCK_N,
                            BLOCK_K, DIV_A, BLOCK_K_PACKED, BLOCK_K_SCALE, NUM_BUFFERS, DTYPE_A, TILES_PER_WARP,
                            B_SHUFFLE16)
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
                         BLOCK_K_SCALE, NUM_BUFFERS, WEIGHT_CACHE, B_SHUFFLE16)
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
        if EPILOGUE == "swiglu_mxfp8_interleaved" or EPILOGUE == "swiglu_mxfp4_interleaved":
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
        tl.store(c_ptr + c_rows[:, None] * stride_cm + (n_tile * BLOCK_N + offs_n)[None, :],
                 acc.to(c_ptr.dtype.element_ty), mask=c_mask[:, None])


@triton.jit
def grouped_mxgemm_w4a4_small_kernel(
        a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, tile_meta0, tile_meta1, tile_count, GM, stride_am,
        stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N: tl.constexpr,
        K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, NUM_BUFFERS: tl.constexpr,
        TILES_PER_WARP: tl.constexpr, EPILOGUE: tl.constexpr, DTYPE_A: tl.constexpr = "e2m1", rows_max=0,
        GROUPS: tl.constexpr = 0, GROUPS_P2: tl.constexpr = 1, slot_table=None, SLOT_DIV: tl.constexpr = 0,
        SCATTER_OUT: tl.constexpr = False, MIXED_M: tl.constexpr = False, WEIGHT_CACHE: tl.constexpr = "",
        B_SHUFFLE16: tl.constexpr = False, M_GROUP: tl.constexpr = 1, PEELED_DRAIN: tl.constexpr = False,
        EAGER_TILE_META: tl.constexpr = False):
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
    tiles)."""
    tl.static_assert(DTYPE_A == "e2m1" or DTYPE_A == "e4m3")
    TILES_N: tl.constexpr = N // BLOCK_N
    K_ITERS: tl.constexpr = K // BLOCK_K
    tl.static_assert(N % BLOCK_N == 0 and K % BLOCK_K == 0 and K_ITERS >= NUM_BUFFERS)
    tl.static_assert(GROUPS > 0 or not (SLOT_DIV > 0 or SCATTER_OUT))
    pid = tl.program_id(0)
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
    if MIXED_M and rows <= BLOCK_M // 2:
        _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert, n_tile,
                         stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N,
                         K, BLOCK_M // 2, BLOCK_N, BLOCK_K, NUM_BUFFERS, TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV,
                         SCATTER_OUT, WEIGHT_CACHE, B_SHUFFLE16, PEELED_DRAIN)
    else:
        _small_tile_body(a_ptr, b_ptr, c_ptr, c_scale_ptr, a_scale, b_scale, slot_table, row0, rows, expert, n_tile,
                         stride_am, stride_cm, stride_c_scale, stride_scale, stride_b_scale, stride_be, stride_bse, N,
                         K, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, TILES_PER_WARP, EPILOGUE, DTYPE_A, SLOT_DIV,
                         SCATTER_OUT, WEIGHT_CACHE, B_SHUFFLE16, PEELED_DRAIN)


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
                  peeled_drain=False):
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
    if epilogue != "store" and (block_n % 256 or out.dtype != out_dtype[epilogue] or out_scale is None
                                or tuple(out_scale.shape) != (gm_out, n // 64)):
        raise ValueError(f"{epilogue} needs block_n % 256 == 0, {out_dtype[epilogue]} out and out_scale "
                         f"[{gm_out}, {n // 64}]")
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
    grouped_mxgemm_w4a4_small_kernel[(max_m_tiles * (n // block_n), )](
        x, w, out, out if out_scale is None else out_scale, x_scale_u8, w_scale_u8, *meta, gm, x.stride(0),
        out.stride(0), 0 if out_scale is None else out_scale.stride(0), x_scale_u8.stride(0), w_scale_u8.stride(1),
        w.stride(0), w_scale_u8.stride(0), N=n, K=k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers, TILES_PER_WARP=tiles_per_warp, EPILOGUE=epilogue, DTYPE_A=dtype_a, MIXED_M=mixed_m,
        num_warps=num_warps, WEIGHT_CACHE=weight_cache, B_SHUFFLE16=shuffle16, M_GROUP=m_group,
        PEELED_DRAIN=peeled_drain, **tiles_kw, **PIPELINED_COMPILE_OPTIONS)
    return out if epilogue == "store" else (out, out_scale)


def grouped_gemm_mxfp_w4a4_small(x, x_scale, w, w_scale, tile_map, out, block_n=128, block_k=128, num_buffers=2,
                                 num_warps=2, tiles_per_warp=(1, 1), out_scale=None, epilogue="store", mixed_m=False,
                                 weight_cache="", weight_layout="preshuffled", m_group=1, peeled_drain=False):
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
                         peeled_drain)


def grouped_gemm_mxfp_a8w4_small(x, x_scale, w, w_scale, tile_map, out, block_n=128, block_k=128, num_buffers=2,
                                 num_warps=2, tiles_per_warp=(1, 1), out_scale=None, epilogue="store", mixed_m=False,
                                 weight_cache="", weight_layout="preshuffled", m_group=1, peeled_drain=False):
    """``grouped_gemm_mxfp_w4a4_small`` with MXFP8 activations: float8_e4m3fn ``x`` [GM, K] and E8M0 scales
    [GM, K/32]. ``epilogue="swiglu_mxfp8"`` writes float8_e4m3fn ``out`` [GM, N/2] and ``out_scale`` [GM, N/64].
    ``epilogue="swiglu_mxfp8_interleaved"`` does the same for gate/up-interleaved rows (gate j at row 2j, up j at
    2j + 1) from the FP32 accumulators, with silu in the tanh form g * 0.5 * (1 + tanh(g / 2)) and scales
    ceil_pow2(amax / 448). ``weight_layout="shuffle16"`` (with
    ``weight_cache``) reads ``w`` 16x16-shuffled (per 16 rows, the rows' 16-byte K chunks in turn) and ``w_scale``
    [E, N/32, K] in n32k4 order (per 32 rows, the rows' 4 scales of each 128-wide K step in turn), as AITER's
    ``shuffle_weight(layout=(16, 16))`` and ``shuffle_scale_n32k4`` lay them out."""
    if x.dtype != torch.float8_e4m3fn:
        raise ValueError(f"grouped_gemm_mxfp_a8w4_small: x must be float8_e4m3fn; got {x.dtype}")
    return _launch_small(x, x_scale, w, w_scale, tile_map, out, out_scale, epilogue, "e4m3", block_n, block_k,
                         num_buffers, num_warps, tiles_per_warp, mixed_m, weight_cache, weight_layout, m_group,
                         peeled_drain)
