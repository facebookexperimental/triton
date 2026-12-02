"""Whole-tile forward for gfx950 HSTU cross attention with shared K/V (`v is k`): training's many-sequence batches.

The tile is `_forward_stream_k`'s 8-wave ping-pong (BM256 / BN64 / D128), launched as one workgroup per q tile over
all of its sequence's KV, with no split and no merge. Stream-K's persistent split is for a few long sequences
(at most 64); with hundreds of sequences there are already several waves of whole tiles, and the order below
balances them.

KV staging. `_forward_stream_k` keeps a two-slot K ring and a two-slot V ring, so under shared K/V it copies every
block twice. Here one four-slot ring holds each block once: it is read transposed as K^T for QK and, a step and a
half later, as V for PV. Per steady-state step b (the stages are `_forward_stream_k`'s):

    dot1   QK of block b+1; finish the probabilities of block b
    mem1   read V = block b from slot b % 4; fetch block b+3 into slot (b+3) % 4
    wait   block b+2 has landed (fetched at mem1 of step b-1)
    dot2   PV of block b; start the probabilities of block b+1
    mem2   read K^T = block b+2 from slot (b+2) % 4

Synchronization:

- A block must stay from its K^T read (mem2 of step b-2) to its V read (mem1 of step b), so three blocks are live
  at once and the ring needs a fourth slot to fetch into. Four (64, 128) slots are what the two rings took.
- The fetch of block b+3 is where `_forward_stream_k` fetches K(b+3). The wait that covers it sits before dot2 of
  the next step: a wave waits only for the rows it copied, and the stage barrier after the wait publishes them to
  the other waves before the leading wave group reads them in mem2.
- The fetch overwrites the slot of block b-1, last read (as V) at mem1 of step b-1, four stages earlier for both
  wave groups; `_forward_stream_k`'s closest refill is two stages after the read.
- The drain fetches nothing, so it has no refill and no barrier of its own.

The ring is walked four steps per loop iteration so that every slot index in the loop is static. A tile runs an
even number of steps, so two may be left over; they run as a second loop of at most one iteration. The drain then
starts at slot 0 or 2 and takes that as a run-time value.

Layout: one slot layout serves two reads with different needs (64 LDS banks of 4 bytes, so addresses repeat every
256 bytes; the lane groups are those of `composePaddedLayoutForAsyncCopyCDNA4`). A slot is 16 chunks of 1024 bytes,
chunk c holding rows c, c+16, c+32, c+48, and padding only moves chunks.

- K^T (`ds_read_b128`, 16 lanes at a time, one chunk each): the 16 chunk starts must be the 16 multiples of 16
  bytes. `_forward_stream_k`'s K padding (512, 8) puts chunk c at 16c.
- V (`ds_read_b64_tr_b16`, 32 lanes at a time, 4 chunks of 64 bytes each): chunks 4m..4m+3 must start 64 bytes
  apart. `_forward_stream_k`'s V padding (512, 32) puts chunk c at 64c.
- (512, 32) + (2048, 8) puts chunk c at 64 * (c % 4) + 16 * (c // 4), which is both. A single (512, P) cannot be
  both: on `train_full`, P=8 or P=32 is 5-11% slower and P=4 or P=128 2x slower.

Order (`_schedule`). Workgroups go round-robin to the 8 XCDs, so workgroup p runs on XCD p % 8. The q tiles of a
(sequence, head) read the same KV and stay on one XCD, sharing its L2: by descending cost the (sequence, head)
groups are dealt to the XCDs as 0..7, 7..0, 0..7, ..., and XCD x runs its tiles at slots x, x + 8, ..., longest
KV first, so each XCD gets an equal load and ends on short tiles. As the MXFP8 varlen op's `_metadata`, the table
is built on the GPU by two small kernels that rank by counting (each program reads every group), so the offsets
never go to the host; the grid is an upper bound from host sizes, and workgroups past an XCD's tiles exit.
"""

import weakref
from typing import Optional

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..flash_attn.gfx950 import LAZY_RESCALE_THRESHOLD, SoftmaxState, _attn_dot_pv_mfma, _concat_cols, _split_cols
from ._forward_stream_k import (
    _MFMA_K,
    _MFMA_M,
    _MFMA_N,
    _VGPR_ONLY,
    BLOCK_M,
    BLOCK_N,
    EAGER_PROBABILITY_FRAGMENTS,
    HEAD_DIM,
    LOG2E,
    PIPE_STAGES,
    _anchor_probability_carry,
    _finish_probability_fragments,
    _kt_pieces,
    _lanes,
    _mma,
    _pv_and_start_probability_fragments,
    _pv_and_start_silu_fragment,
    _qk_and_finish_silu_fragment,
    _qk_mfma,
    _qk_pieces,
    _schedule_softmax_mfma_valu,
    _silu,
    _silu_q,
    _start_softmax_tile,
    _v_pieces,
)

# Slot padding of the K/V ring, as (interval, padding) pairs in elements (see "Layout" in the module docstring).
KV_PADS = ((512, 32), (2048, 8))
# int32 fields per order-table entry: first q row, q rows, first KV row, KV rows, head. Zero q rows: an empty slot.
ITEM_FIELDS = 5
# Fixed cost of a q tile (Q load, epilogue), in KV blocks, added to its KV blocks when dealing.
ITEM_FIXED_COST = 3
NUM_XCDS = 8
# Largest (sequence, head) group count ranked by cost; past it the groups go to the XCDs by index, as the MXFP8
# varlen op does past its `_RANK_MAX_BATCH`.
RANK_MAX_GROUPS = 4096
# Which forward a shape this kernel can run takes (`shared_kv_route`): the autotuned tiled kernel (64- or 128-row
# tiles), this kernel, or whichever of the two a timing of both picks. Neither the mean q rows per sequence nor the
# tile fill orders the two kernels on its own. On MI350X, as this kernel's time over the tiled kernel's best config
# (KV 4096, 1024 sequences, softmax / SiLU):
#
#   q lengths spread over 2..2m, mean m:   m=129 1.05/1.10   161 1.07/1.12   192 1.10/1.13   226 1.01/1.06
#                                          254 0.96/1.03     322 0.99/1.06   380 0.94/1.01   513 0.92/1.00
#   all sequences of q rows:               q=128 1.39/1.40   192 0.96/1.01   256 0.88/0.94   320 1.10/1.14
#                                          384 1.07/1.13     512 0.87/0.94
ROUTE_TILED, ROUTE_8W, ROUTE_TIMED = "tiled", "8w", "timed"
# Below this mean of q rows per sequence the tiled kernel is taken untimed: too much of each 256-row tile is empty.
MIN_MEAN_Q_ROWS = 176
# From this fill of the 256-row tiles this kernel is taken untimed. The fill is a lower bound from host sizes, the
# q rows over the tiles of Z sequences of max_q_len rows, so it is this high only for near-equal q lengths that
# nearly fill their tiles.
MIN_TILE_FILL = 0.95

# --- Softmax. ------------------------------------------------------------------------------------------------------


@triton.jit
def _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n, kv_buf, stride_kn, QK_SCALE: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, R: tl.constexpr, RESCALE_THRESHOLD: tl.constexpr):
    """Steady-state step `block_n`, with `R == block_n % 4`."""
    QK_MFMA_PER_WAVE: tl.constexpr = ((BLOCK_M // _MFMA_M * (BLOCK_N // _MFMA_N) // tlx.num_warps()) *
                                      (q.shape[1] // _MFMA_K))
    PV_MFMA_PER_WAVE: tl.constexpr = ((BLOCK_M // _MFMA_M * (q.shape[1] // _MFMA_N) // tlx.num_warps()) *
                                      (BLOCK_N // _MFMA_K))
    S_V: tl.constexpr = R % 4
    S_K: tl.constexpr = (R + 2) % 4
    S_NEW: tl.constexpr = (R + 3) % 4
    with tlx.warp_pipeline_stage("dot1"):
        qk = _qk_pieces(q, kt_dot)
        state, probability_tile = _finish_probability_fragments(state, probability_carry, QK_SCALE, q.dtype,
                                                                EAGER_PROBABILITY_FRAGMENTS)
        _schedule_softmax_mfma_valu(1, QK_MFMA_PER_WAVE)
    with tlx.warp_pipeline_stage("mem1"):
        v_dot = tlx.local_load(tlx.local_view(kv_buf, S_V), relaxed=True)
        tok = tlx.async_load(kv_ptrs + (block_n + 3) * BLOCK_N * stride_kn, tlx.local_view(kv_buf, S_NEW))
        tlx.async_load_commit_group([tok])
    # Block block_n + 2, which mem2 reads: waited for before the barrier into dot2 (see the module docstring).
    tlx.async_load_wait_group(1)
    with tlx.warp_pipeline_stage("dot2"):
        state, probability_carry, score_delta, max_advance = _pv_and_start_probability_fragments(
            state, probability_tile, v_dot, qk, QK_SCALE, RESCALE_THRESHOLD)
        probability_carry = _anchor_probability_carry(probability_carry)
        _schedule_softmax_mfma_valu(2, PV_MFMA_PER_WAVE)
    with tlx.warp_pipeline_stage("mem2"):
        kt_dot = _kt_pieces(kv_buf, S_K)
        state = state.rescale_lazy(score_delta, max_advance)
    return state, probability_carry, kt_dot


@triton.jit
def _softmax_drain(state, probability_carry, q, kt_dot, kv_buf, QK_SCALE: tl.constexpr, RESCALE_THRESHOLD: tl.constexpr,
                   base):
    """The last three blocks, in slots base, base + 1 and base + 2 of the ring; `kt_dot` is the middle one's K^T.
    `base` (0 or 2) is a run-time value: branching between two drains on it instead leaves the accumulator without
    a layout the lazy rescale can use ("cannot form a cross-lane-free warp_predicate layout island")."""
    S0 = base
    S1 = base + 1
    S2 = (base + 2) % 4
    qk = _qk_pieces(q, kt_dot)
    tlx.async_load_wait_group(0)
    v_dot = tlx.local_load(tlx.local_view(kv_buf, S0), relaxed=True)
    state, probability_tile = _finish_probability_fragments(state, probability_carry, QK_SCALE, q.dtype,
                                                            EAGER_PROBABILITY_FRAGMENTS)
    state, probability_carry, score_delta, max_advance = _pv_and_start_probability_fragments(
        state, probability_tile, v_dot, qk, QK_SCALE, RESCALE_THRESHOLD)
    state = state.rescale_lazy(score_delta, max_advance)
    kt_dot = tlx.local_load(tlx.local_trans(tlx.local_view(kv_buf, S2)), relaxed=True)

    qk = tl.dot(q, kt_dot)
    v_dot = tlx.local_load(tlx.local_view(kv_buf, S1), relaxed=True)
    state, probability_tile = _finish_probability_fragments(state, probability_carry, QK_SCALE, q.dtype,
                                                            EAGER_PROBABILITY_FRAGMENTS)
    state, probability_carry, score_delta, max_advance = _pv_and_start_probability_fragments(
        state, probability_tile, v_dot, qk, QK_SCALE, RESCALE_THRESHOLD)
    state = state.rescale_lazy(score_delta, max_advance)

    v_dot = tlx.local_load(tlx.local_view(kv_buf, S2), relaxed=True)
    state, probability_tile = _finish_probability_fragments(state, probability_carry, QK_SCALE, q.dtype,
                                                            EAGER_PROBABILITY_FRAGMENTS)
    acc = _attn_dot_pv_mfma(state.acc, probability_tile, v_dot)
    return SoftmaxState(acc, state.l_i, state.m_i)


@triton.jit
def _softmax_pipelined(state, q_buf, kv_ptrs, n_blocks, kv_buf, stride_kn, QK_SCALE: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, RESCALE_THRESHOLD: tl.constexpr):
    """Lazy-rescale pipeline over an odd `n_blocks` (at least three) of unmasked KV blocks."""
    tok0 = tlx.async_load(kv_ptrs, tlx.local_view(kv_buf, 0))
    tlx.async_load_commit_group([tok0])
    tok1 = tlx.async_load(kv_ptrs + BLOCK_N * stride_kn, tlx.local_view(kv_buf, 1))
    tlx.async_load_commit_group([tok1])

    # Q's copy is the oldest outstanding group.
    wait0 = tlx.async_load_wait_group(1)
    q = tlx.local_load(tlx.local_view(q_buf, 0), token=wait0)
    kt0 = tlx.local_load(tlx.local_trans(tlx.local_view(kv_buf, 0)), token=wait0, relaxed=True)
    qk = tl.dot(q, kt0)
    state, probability_carry, _, _ = _start_softmax_tile(state, qk, QK_SCALE, RESCALE_THRESHOLD)
    # The first frame starts from an empty accumulator, so its correction is a zero denominator.
    state = SoftmaxState(state.acc, tl.zeros([q.shape[0]], tl.float32), state.m_i)
    tok2 = tlx.async_load(kv_ptrs + 2 * BLOCK_N * stride_kn, tlx.local_view(kv_buf, 2))
    tlx.async_load_commit_group([tok2])
    wait1 = tlx.async_load_wait_group(1)
    kt_dot = _kt_pieces(kv_buf, 1, wait1)

    steps = n_blocks - 3
    for quad in tl.range(0, steps // 4, num_stages=1):
        block_n = quad * 4
        state, probability_carry, kt_dot = _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n, kv_buf,
                                                         stride_kn, QK_SCALE, BLOCK_M, BLOCK_N, 0, RESCALE_THRESHOLD)
        state, probability_carry, kt_dot = _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n + 1,
                                                         kv_buf, stride_kn, QK_SCALE, BLOCK_M, BLOCK_N, 1,
                                                         RESCALE_THRESHOLD)
        state, probability_carry, kt_dot = _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n + 2,
                                                         kv_buf, stride_kn, QK_SCALE, BLOCK_M, BLOCK_N, 2,
                                                         RESCALE_THRESHOLD)
        state, probability_carry, kt_dot = _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n + 3,
                                                         kv_buf, stride_kn, QK_SCALE, BLOCK_M, BLOCK_N, 3,
                                                         RESCALE_THRESHOLD)
    left = steps % 4
    for pair in tl.range(0, left // 2, num_stages=1):
        block_n = steps - 2 + pair
        state, probability_carry, kt_dot = _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n, kv_buf,
                                                         stride_kn, QK_SCALE, BLOCK_M, BLOCK_N, 0, RESCALE_THRESHOLD)
        state, probability_carry, kt_dot = _softmax_step(state, probability_carry, q, kt_dot, kv_ptrs, block_n + 1,
                                                         kv_buf, stride_kn, QK_SCALE, BLOCK_M, BLOCK_N, 1,
                                                         RESCALE_THRESHOLD)
    state = _softmax_drain(state, probability_carry, q, kt_dot, kv_buf, QK_SCALE, RESCALE_THRESHOLD, left)
    return state, q


@triton.jit
def _softmax_block_masked(state, q, kv_ptrs, start_n, kv_len, kv_buf, stride_kn, QK_SCALE: tl.constexpr,
                          BLOCK_N: tl.constexpr):
    """One exact (non-lazy) KV block, masked to `kv_len`."""
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = (start_n + offs_n) < kv_len
    tl.debug_barrier()
    tok = tlx.async_load(kv_ptrs + start_n * stride_kn, tlx.local_view(kv_buf, 0), mask=mask_n[:, None])
    tlx.async_load_commit_group([tok])
    wait = tlx.async_load_wait_group(0)
    kt = tlx.local_load(tlx.local_trans(tlx.local_view(kv_buf, 0)), token=wait)
    qk = _qk_mfma(q, kt) * QK_SCALE
    qk = tl.where(mask_n[None, :], qk, float("-inf"))
    m_new = tl.maximum(state.m_i, tl.max(qk, 1))
    # A fully masked row keeps m = -inf; anchor it at 0 so no -inf - -inf forms.
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.math.exp2(qk - m_safe[:, None])
    corr = tl.math.exp2(state.m_i - m_safe)
    l_i = state.l_i * corr + tl.sum(p, 1)
    v = tlx.local_load(tlx.local_view(kv_buf, 0), token=wait)
    acc = _attn_dot_pv_mfma(state.acc * corr[:, None], p.to(q.dtype), v)
    return SoftmaxState(acc, l_i, m_new)


# --- SiLU. ---------------------------------------------------------------------------------------------------------


@triton.jit
def _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs, block_n, kv_buf, stride_kn, ALPHA: tl.constexpr,
               BLOCK_N: tl.constexpr, R: tl.constexpr):
    """Steady-state step `block_n`, with `R == block_n % 4`."""
    S_V: tl.constexpr = R % 4
    S_K: tl.constexpr = (R + 2) % 4
    S_NEW: tl.constexpr = (R + 3) % 4
    with tlx.warp_pipeline_stage("dot1"):
        qk_tile, probability_fragment = _qk_and_finish_silu_fragment(q, kt_dot, qk_hi, ALPHA)
    with tlx.warp_pipeline_stage("mem1"):
        probability_tile = _concat_cols(probability_carry, probability_fragment)
        v_dot = _v_pieces(kv_buf, S_V)
        tok = tlx.async_load(kv_ptrs + (block_n + 3) * BLOCK_N * stride_kn, tlx.local_view(kv_buf, S_NEW))
        tlx.async_load_commit_group([tok])
    tlx.async_load_wait_group(1)
    with tlx.warp_pipeline_stage("dot2"):
        qk_lo, qk_hi = _split_cols(qk_tile)
        acc, probability_carry = _pv_and_start_silu_fragment(acc, probability_tile, v_dot, qk_lo, ALPHA)
    with tlx.warp_pipeline_stage("mem2"):
        kt_dot = _kt_pieces(kv_buf, S_K)
    return acc, probability_carry, qk_hi, kt_dot


@triton.jit
def _silu_drain(acc, probability_carry, qk_hi, q, kt_dot, kv_buf, base):
    S0 = base
    S1 = base + 1
    S2 = (base + 2) % 4
    probability_tile = _concat_cols(probability_carry, _silu(qk_hi).to(q.dtype))
    qk = _qk_pieces(q, kt_dot)
    tlx.async_load_wait_group(0)
    v_dot = tlx.local_load(tlx.local_view(kv_buf, S0), relaxed=True)
    acc = _attn_dot_pv_mfma(acc, probability_tile, v_dot)
    probability_carry = _silu(qk)
    kt_dot = tlx.local_load(tlx.local_trans(tlx.local_view(kv_buf, S2)), relaxed=True)

    qk = tl.dot(q, kt_dot)
    v_dot = tlx.local_load(tlx.local_view(kv_buf, S1), relaxed=True)
    acc = _attn_dot_pv_mfma(acc, probability_carry.to(q.dtype), v_dot)
    probability_carry = _silu(qk)

    v_dot = tlx.local_load(tlx.local_view(kv_buf, S2), relaxed=True)
    return _attn_dot_pv_mfma(acc, probability_carry.to(q.dtype), v_dot)


@triton.jit
def _silu_pipelined(acc, q_buf, kv_ptrs, n_blocks, kv_buf, stride_kn, ALPHA: tl.constexpr, BLOCK_N: tl.constexpr):
    """Pipeline over an odd `n_blocks` (at least three) of unmasked KV blocks. Returns the accumulator and the
    `_silu_q` Q."""
    tok0 = tlx.async_load(kv_ptrs, tlx.local_view(kv_buf, 0))
    tlx.async_load_commit_group([tok0])
    tok1 = tlx.async_load(kv_ptrs + BLOCK_N * stride_kn, tlx.local_view(kv_buf, 1))
    tlx.async_load_commit_group([tok1])

    wait0 = tlx.async_load_wait_group(1)
    q = _silu_q(tlx.local_load(tlx.local_view(q_buf, 0), token=wait0), ALPHA)
    kt0 = tlx.local_load(tlx.local_trans(tlx.local_view(kv_buf, 0)), token=wait0, relaxed=True)
    qk = tl.dot(q, kt0)
    qk_lo, qk_hi = _split_cols(qk)
    probability_carry = _silu(qk_lo).to(q.dtype)
    tok2 = tlx.async_load(kv_ptrs + 2 * BLOCK_N * stride_kn, tlx.local_view(kv_buf, 2))
    tlx.async_load_commit_group([tok2])
    wait1 = tlx.async_load_wait_group(1)
    kt_dot = _kt_pieces(kv_buf, 1, wait1)

    steps = n_blocks - 3
    for quad in tl.range(0, steps // 4, num_stages=1):
        block_n = quad * 4
        acc, probability_carry, qk_hi, kt_dot = _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs, block_n,
                                                           kv_buf, stride_kn, ALPHA, BLOCK_N, 0)
        acc, probability_carry, qk_hi, kt_dot = _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs,
                                                           block_n + 1, kv_buf, stride_kn, ALPHA, BLOCK_N, 1)
        acc, probability_carry, qk_hi, kt_dot = _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs,
                                                           block_n + 2, kv_buf, stride_kn, ALPHA, BLOCK_N, 2)
        acc, probability_carry, qk_hi, kt_dot = _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs,
                                                           block_n + 3, kv_buf, stride_kn, ALPHA, BLOCK_N, 3)
    left = steps % 4
    for pair in tl.range(0, left // 2, num_stages=1):
        block_n = steps - 2 + pair
        acc, probability_carry, qk_hi, kt_dot = _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs, block_n,
                                                           kv_buf, stride_kn, ALPHA, BLOCK_N, 0)
        acc, probability_carry, qk_hi, kt_dot = _silu_step(acc, probability_carry, qk_hi, q, kt_dot, kv_ptrs,
                                                           block_n + 1, kv_buf, stride_kn, ALPHA, BLOCK_N, 1)
    acc = _silu_drain(acc, probability_carry, qk_hi, q, kt_dot, kv_buf, left)
    return acc, q


@triton.jit
def _silu_block_masked(acc, q, kv_ptrs, start_n, kv_len, kv_buf, stride_kn, BLOCK_N: tl.constexpr):
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = (start_n + offs_n) < kv_len
    tl.debug_barrier()
    tok = tlx.async_load(kv_ptrs + start_n * stride_kn, tlx.local_view(kv_buf, 0), mask=mask_n[:, None])
    tlx.async_load_commit_group([tok])
    wait = tlx.async_load_wait_group(0)
    kt = tlx.local_load(tlx.local_trans(tlx.local_view(kv_buf, 0)), token=wait)
    p = tl.where(mask_n[None, :], _silu(_qk_mfma(q, kt)), 0.0)
    v = tlx.local_load(tlx.local_view(kv_buf, 0), token=wait)
    return _attn_dot_pv_mfma(acc, p.to(q.dtype), v)


# --- One q tile per workgroup. -------------------------------------------------------------------------------------


@triton.jit
def _hstu_cross_attn_fwd_shared_kv(
    Q,
    K,
    Out,
    M,
    Sched,
    attn_scale,
    n_items,
    stride_qm: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_om: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_mm: tl.constexpr,
    G: tl.constexpr,
    QK_SCALE: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PIPE_STAGES: tl.constexpr,
    RESCALE_THRESHOLD: tl.constexpr,
    KV_PADS: tl.constexpr,
    FIELDS: tl.constexpr,
):
    slot = tl.program_id(0)
    if slot >= n_items:
        return
    it = Sched + slot.to(tl.int64) * FIELDS
    # An empty slot (see `_schedule`).
    if tl.load(it + 1) == 0:
        return

    kv_offset_bases: tl.constexpr = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0],
                                     [1, 0], [2, 0], [4, 0], [8, 0]]
    # One layout for the K^T read and the V read (see "Layout" in the module docstring).
    kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(KV_PADS, kv_offset_bases,
                                                                           [BLOCK_N, HEAD_DIM])
    q_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [(1024, 8)], [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0], [64, 0], [128, 0],
                      [1, 0], [2, 0], [4, 0], [8, 0]], [BLOCK_M, HEAD_DIM])
    q_buf = tlx.local_alloc((BLOCK_M, HEAD_DIM), tlx.dtype_of(Q), 1, layout=q_layout)
    kv_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), tlx.dtype_of(K), 4, layout=kv_layout)

    offs_n = _lanes(BLOCK_N)
    offs_d = _lanes(HEAD_DIM)
    local_m = _lanes(BLOCK_M)
    # Loaded from memory, the fields (and the loop bounds and addresses derived from them) sit in VGPRs.
    row0 = tlx.assume_uniform(tl.load(it).to(tl.int64))
    q_rows = tlx.assume_uniform(tl.load(it + 1))
    kv_base = tlx.assume_uniform(tl.load(it + 2).to(tl.int64))
    kv_len = tlx.assume_uniform(tl.load(it + 3))
    off_h = tlx.assume_uniform(tl.load(it + 4))
    off_h_kv = off_h // G

    row_ok = local_m < q_rows
    q_ptrs = Q + row0 * stride_qm + off_h * stride_qh + (local_m[:, None] * stride_qm + offs_d[None, :])
    if q_rows == BLOCK_M:
        tok_q = tlx.async_load(q_ptrs, tlx.local_view(q_buf, 0), cache_modifier=".cg")
        tlx.async_load_commit_group([tok_q])
    else:
        tok_q = tlx.async_load(q_ptrs, tlx.local_view(q_buf, 0), mask=row_ok[:, None], other=0.0, cache_modifier=".cg")
        tlx.async_load_commit_group([tok_q])
    kv_ptrs = K + kv_base * stride_kn + off_h_kv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :]
    n_full = kv_len // BLOCK_N
    if IS_SOFTMAX:
        state = SoftmaxState.create(BLOCK_M, HEAD_DIM)
        if n_full >= PIPE_STAGES:
            # The pipeline takes an odd block count; an extra block joins the masked tail.
            n_pipe = n_full - (n_full - 3) % 2
            state, q = _softmax_pipelined(state, q_buf, kv_ptrs, n_pipe, kv_buf, stride_kn, QK_SCALE, BLOCK_M, BLOCK_N,
                                          RESCALE_THRESHOLD)
            for start_n in tl.range(n_pipe * BLOCK_N, kv_len, BLOCK_N, num_stages=1):
                state = _softmax_block_masked(state, q, kv_ptrs, start_n, kv_len, kv_buf, stride_kn, QK_SCALE, BLOCK_N)
        else:
            q = tlx.local_load(tlx.local_view(q_buf, 0), token=tlx.async_load_wait_group(0))
            for start_n in tl.range(0, kv_len, BLOCK_N, num_stages=1):
                state = _softmax_block_masked(state, q, kv_ptrs, start_n, kv_len, kv_buf, stride_kn, QK_SCALE, BLOCK_N)
        mma: tl.constexpr = _mma()
        l_recip = tlx.require_layout(1.0 / state.l_i, tlx.slice_layout(mma, 1))
        acc = state.acc * l_recip[:, None]
        lse = state.m_i + tl.math.log2(state.l_i)
    else:
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        if n_full >= PIPE_STAGES:
            n_pipe = n_full - (n_full - 3) % 2
            acc, q = _silu_pipelined(acc, q_buf, kv_ptrs, n_pipe, kv_buf, stride_kn, QK_SCALE, BLOCK_N)
            n_done = n_pipe
        else:
            q = _silu_q(tlx.local_load(tlx.local_view(q_buf, 0), token=tlx.async_load_wait_group(0)), QK_SCALE)
            n_done = 0
        for start_n in tl.range(n_done * BLOCK_N, kv_len, BLOCK_N, num_stages=1):
            acc = _silu_block_masked(acc, q, kv_ptrs, start_n, kv_len, kv_buf, stride_kn, BLOCK_N)
        acc = acc * tl.load(attn_scale).to(tl.float32)
        lse = tl.zeros([BLOCK_M], dtype=tl.float32)

    local_m = _lanes(BLOCK_M)
    row_ok = local_m < q_rows
    offs_d = _lanes(HEAD_DIM)
    # Register-local store layout (as stream-K's epilogue): no LDS staging, no staging addresses.
    out_layout: tl.constexpr = tlx.layout(shape=((32, 2, 8), (8, 8)), stride=((128, 8, 4096), (1, 16)))
    o_ptrs = Out + row0 * stride_om + off_h * stride_oh + (local_m[:, None] * stride_om + offs_d[None, :])
    o_mask = row_ok[:, None] & (offs_d[None, :] < HEAD_DIM)
    tl.store(tlx.require_layout(o_ptrs, out_layout), tlx.require_layout(acc.to(Out.dtype.element_ty), out_layout),
             mask=tlx.require_layout(o_mask, out_layout))
    if IS_SOFTMAX:
        tl.store(M + row0 * stride_mm + off_h + local_m * stride_mm, lse, mask=row_ok)


# --- Order. --------------------------------------------------------------------------------------------------------


@triton.jit
def _group_shape(CuQ, CuKV, group, valid, H, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """(q tiles, KV blocks) of (sequence, head) groups; a tile of the group costs its KV blocks, at least one."""
    sequence = group // H
    q = tl.load(CuQ + sequence + 1, valid, 0) - tl.load(CuQ + sequence, valid, 0)
    kv = tl.load(CuKV + sequence + 1, valid, 0) - tl.load(CuKV + sequence, valid, 0)
    return (q + BLOCK_M - 1) // BLOCK_M, tl.maximum((kv + BLOCK_N - 1) // BLOCK_N, 1)


@triton.jit
def _xcd_of_groups(CuQ, CuKV, Xcd, G, H, RANKED: tl.constexpr, FIXED_COST: tl.constexpr, NUM_XCDS: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK: tl.constexpr):
    """XCD of every group. By descending cost (q tiles times a tile's cost), the groups go to the XCDs as 0..7,
    7..0, 0..7, ...: each program counts the groups ahead of its own."""
    group = tl.program_id(0)
    rank = group
    if RANKED:
        tiles, blocks = _group_shape(CuQ, CuKV, group, True, H, BLOCK_M, BLOCK_N)
        cost = tiles.to(tl.int64) * (blocks + FIXED_COST)
        rank = 0
        for start in range(0, G, BLOCK):
            other = start + tl.arange(0, BLOCK)
            valid = other < G
            other_tiles, other_blocks = _group_shape(CuQ, CuKV, other, valid, H, BLOCK_M, BLOCK_N)
            other_cost = other_tiles.to(tl.int64) * (other_blocks + FIXED_COST)
            ahead = (other_cost > cost) | ((other_cost == cost) & (other < group))
            rank += tl.sum((ahead & valid).to(tl.int32), 0)
    lane = rank % NUM_XCDS
    tl.store(Xcd + group, tl.where((rank // NUM_XCDS) % 2 == 0, lane, NUM_XCDS - 1 - lane))


@triton.jit
def _place_groups(CuQ, CuKV, Xcd, Sched, G, H, CAPACITY, FIELDS: tl.constexpr, NUM_XCDS: tl.constexpr,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK: tl.constexpr):
    """Each group's tiles in Sched. XCD x runs its groups' q tiles at slots x, x + 8, ..., longest KV first, the
    tiles of a group adjacent: each program sums the tiles of its XCD's groups ahead of its own."""
    group = tl.program_id(0)
    tiles, blocks = _group_shape(CuQ, CuKV, group, True, H, BLOCK_M, BLOCK_N)
    if tiles == 0:
        return
    xcd = tl.load(Xcd + group)
    first = 0
    for start in range(0, G, BLOCK):
        other = start + tl.arange(0, BLOCK)
        valid = other < G
        other_tiles, other_blocks = _group_shape(CuQ, CuKV, other, valid, H, BLOCK_M, BLOCK_N)
        same = tl.load(Xcd + other, valid, -1) == xcd
        ahead = (other_blocks > blocks) | ((other_blocks == blocks) & (other < group))
        first += tl.sum(tl.where(ahead & same & valid, other_tiles, 0).to(tl.int32), 0)
    sequence = group // H
    q0 = tl.load(CuQ + sequence)
    q_len = tl.load(CuQ + sequence + 1) - q0
    kv0 = tl.load(CuKV + sequence)
    kv_len = tl.load(CuKV + sequence + 1) - kv0
    for tile in range(0, tiles):
        slot = xcd + NUM_XCDS * (first + tile)
        # A `max_q_len` below the longest sequence leaves its last tiles out, as the tiled kernel's grid does.
        if slot < CAPACITY:
            it = Sched + slot.to(tl.int64) * FIELDS
            tl.store(it, (q0 + tile * BLOCK_M).to(tl.int32))
            tl.store(it + 1, tl.minimum(q_len - tile * BLOCK_M, BLOCK_M).to(tl.int32))
            tl.store(it + 2, kv0.to(tl.int32))
            tl.store(it + 3, kv_len.to(tl.int32))
            tl.store(it + 4, (group % H).to(tl.int32))


# Order tables per (seq_offsets_q, seq_offsets, sizes): a model's layers reuse the same offsets, so each table is
# built once. Entries hold weak references and are checked against tensor identity and version.
_SCHEDULES = {}


def _schedule(seq_offsets_q: torch.Tensor, seq_offsets: torch.Tensor, H: int, total_q: int, max_q_len: int):
    """The order table [slots, ITEM_FIELDS] (module docstring) and its slot count, built on the GPU.

    The slot count is an upper bound from host sizes: an XCD gets at most ceil(groups / 8) groups of at most
    cdiv(max_q_len, BLOCK_M) tiles, and at most total_q // BLOCK_M + Z tiles per head in all. Unfilled slots keep
    zero q rows. Under graph capture the table is built in the graph, so each replay rebuilds it from the offsets
    as they are then; inference tensors, which keep no version counter, get a new table per call."""
    if (torch.cuda.is_current_stream_capturing() or seq_offsets_q.is_inference() or seq_offsets.is_inference()):
        return _build_schedule(seq_offsets_q, seq_offsets, H, total_q, max_q_len)
    key = (id(seq_offsets_q), seq_offsets_q._version, id(seq_offsets), seq_offsets._version, H, total_q, max_q_len)
    hit = _SCHEDULES.get(key)
    if hit is not None and hit[0]() is seq_offsets_q and hit[1]() is seq_offsets:
        return hit[2]
    result = _build_schedule(seq_offsets_q, seq_offsets, H, total_q, max_q_len)
    if len(_SCHEDULES) >= 64:
        _SCHEDULES.pop(next(iter(_SCHEDULES)))
    _SCHEDULES[key] = (weakref.ref(seq_offsets_q), weakref.ref(seq_offsets), result)
    return result


def _build_schedule(seq_offsets_q, seq_offsets, H, total_q, max_q_len):
    Z = seq_offsets.numel() - 1
    groups = Z * H
    per_xcd = min((total_q // BLOCK_M + Z) * H, triton.cdiv(groups, NUM_XCDS) * triton.cdiv(max_q_len, BLOCK_M))
    slots = NUM_XCDS * per_xcd
    device = seq_offsets.device
    table = torch.zeros((max(slots, 1), ITEM_FIELDS), dtype=torch.int32, device=device)
    if slots == 0:
        return table, slots
    xcd = torch.empty(groups, dtype=torch.int32, device=device)
    _xcd_of_groups[(groups, )](seq_offsets_q, seq_offsets, xcd, groups, H, RANKED=groups <= RANK_MAX_GROUPS,
                               FIXED_COST=ITEM_FIXED_COST, NUM_XCDS=NUM_XCDS, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                               BLOCK=256, num_warps=1)
    _place_groups[(groups, )](seq_offsets_q, seq_offsets, xcd, table, groups, H, slots, FIELDS=ITEM_FIELDS,
                              NUM_XCDS=NUM_XCDS, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK=256, num_warps=1)
    return table, slots


# --- Host. ---------------------------------------------------------------------------------------------------------


def shared_kv_supported(q: torch.Tensor, k: torch.Tensor, Z: int, num_softmax_heads: int, shared_kv: bool, causal: bool,
                        truncate_method: str) -> bool:
    """Whether this kernel can run a forward: shared K/V and the stream-K tile's constraints."""
    H = q.shape[1]
    return (shared_kv and not causal and truncate_method == "none" and Z > 0
            and q.dtype in (torch.float16, torch.bfloat16) and q.shape[2] == HEAD_DIM and k.shape[2] == HEAD_DIM
            and num_softmax_heads in (0, H) and q.stride(2) == 1 and k.stride(2) == 1)


def shared_kv_route(total_q: int, Z: int, max_q_len: int) -> str:
    """The route of a forward `shared_kv_supported` accepts: `ROUTE_TILED` below `MIN_MEAN_Q_ROWS`, `ROUTE_8W` from
    `MIN_TILE_FILL`, and `ROUTE_TIMED` in between, where the caller times both kernels. Both tests use q's row
    count, Z and max_q_len only, so the choice needs no offsets on the host."""
    if total_q < MIN_MEAN_Q_ROWS * Z:
        return ROUTE_TILED
    if total_q >= MIN_TILE_FILL * Z * triton.cdiv(max_q_len, BLOCK_M) * BLOCK_M:
        return ROUTE_8W
    return ROUTE_TIMED


def shared_kv_fwd(q: torch.Tensor, k: torch.Tensor, seq_offsets: torch.Tensor, seq_offsets_q: torch.Tensor,
                  alpha: float, attn_scale: torch.Tensor, G: int, out: torch.Tensor, M: Optional[torch.Tensor],
                  max_q_len: int) -> None:
    """Writes `out` and, for softmax (`M` given), the base-2 LSE `M`, as `_forward_stream_k.stream_k_fwd`. K is
    also V. Launches one workgroup per slot of the order table."""
    H, D = q.shape[1], q.shape[2]
    is_softmax = M is not None
    if not is_softmax and alpha == 0:
        # `_silu` divides by ALPHA; silu(0) is 0 everywhere.
        out.zero_()
        return
    table, slots = _schedule(seq_offsets_q, seq_offsets, H, q.shape[0], max_q_len)
    m_arg = M if is_softmax else torch.empty(1, device=q.device, dtype=torch.float32)
    # Unpacked fp32 keeps the softmax VALU from stalling behind MFMAs; the woven SiLU is faster packed.
    _hstu_cross_attn_fwd_shared_kv[(max(
        slots,
        1), )](q, k, out, m_arg, table, attn_scale, slots, stride_qm=q.stride(0), stride_qh=q.stride(1),
               stride_kn=k.stride(0), stride_kh=k.stride(1), stride_om=out.stride(0), stride_oh=out.stride(1),
               stride_mm=M.stride(0) if is_softmax else 0, G=G, QK_SCALE=alpha * LOG2E.value if is_softmax else alpha,
               IS_SOFTMAX=is_softmax, HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, PIPE_STAGES=PIPE_STAGES,
               RESCALE_THRESHOLD=LAZY_RESCALE_THRESHOLD.value, KV_PADS=KV_PADS, FIELDS=ITEM_FIELDS, num_warps=8,
               waves_per_eu=2, llvm_fn_attrs=_VGPR_ONLY, enable_sched_group_barrier_scheduler=False,
               disable_packed_fp32_ops=is_softmax)
