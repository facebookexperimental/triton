"""Causal attention with an optional sliding window for gfx950 (MI350). BF16, head dim 128, native GQA, forward only.

One work item runs ``BLOCK_M`` MFMA rows: ``BLOCK_M // GROUP`` query rows of the ``GROUP`` query heads that share one
KV head, so every K/V block it loads feeds all of them. It covers a range of 64-key blocks. Blocks that every row sees
in full run through ``tlx.ops.flash_attn``'s pipelined prefix; only the causal diagonal and the window's lower edge
are masked.

A causal tile walks its keys serially, so the last tiles bound the launch while most CUs sit idle. Long tiles are
therefore split along the keys: each segment writes a partial (numerator, row max, denominator), and the segment that
finishes last merges them. ``_plan`` chooses the segments on the host from a small cost model and passes them as an
int32 table.
"""

import heapq
from functools import lru_cache
from typing import NamedTuple

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..flash_attn.gfx950 import SoftmaxState, _attn_dot_pv_mfma, _attn_inner_pipelined

BLOCK_N = 64
HEAD_DIM = 128
# The pipelined prefix takes an even number of blocks, at least this many.
MIN_PIPELINED = 4
PART_DTYPE = torch.bfloat16


# ``getattr``, because a kernel that names a class loses Triton's fast launch path; a layout argument loses it too.
@triton.constexpr_function
def _kv_layout(block_n, head_dim, pad):
    """LDS layout of a 64x128 K/V block, the one ``tlx.ops.flash_attn`` uses: ``pad`` elements follow every 512."""
    bases = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0], [1, 0], [2, 0], [4, 0],
             [8, 0]]
    return getattr(tlx.padded_shared_layout_encoding, "with_bases")([(512, pad)], bases, [block_n, head_dim])


@triton.jit
def _kv_ptrs(K, V, blk, stride_kn, stride_vn, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr):
    kpos = blk * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)[None, :]
    return kpos, K + (kpos * stride_kn)[:, None] + offs_d, V + (kpos * stride_vn)[:, None] + offs_d


@triton.jit
def _copy_masked(K, V, blk, k_lo, k_hi, k_slot, v_slot, stride_kn, stride_vn, BLOCK_N: tl.constexpr,
                 HEAD_DIM: tl.constexpr):
    # Keys no row sees land as zeros, so they never put NaN into the PV dot.
    kpos, k_ptrs, v_ptrs = _kv_ptrs(K, V, blk, stride_kn, stride_vn, BLOCK_N, HEAD_DIM)
    ok = ((kpos >= k_lo) & (kpos < k_hi))[:, None]
    tlx.async_load_commit_group([tlx.async_load(k_ptrs, k_slot, mask=ok)])
    tlx.async_load_commit_group([tlx.async_load(v_ptrs, v_slot, mask=ok)])


@triton.jit
def _masked_step(state, q, k_slot, v_slot, blk, qpos, window, QK_SCALE: tl.constexpr, BLOCK_N: tl.constexpr,
                 HAS_WINDOW: tl.constexpr):
    kpos = blk * BLOCK_N + tl.arange(0, BLOCK_N)
    s = tl.dot(q, tlx.local_load(tlx.local_trans(k_slot), relaxed=True))
    valid = kpos[None, :] <= qpos[:, None]
    if HAS_WINDOW:
        valid = valid & (kpos[None, :] > qpos[:, None] - window)
    s = tl.where(valid, s * QK_SCALE, float("-inf"))
    m_new = tl.maximum(state.m_i, tl.max(s, 1))
    # A row can see no key of this block nor of any block before it.
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.math.exp2(state.m_i - m_use)
    p = tl.math.exp2(s - m_use[:, None])
    l_i = state.l_i * alpha + tl.sum(p, 1)
    v = tlx.local_load(v_slot, relaxed=True)
    acc = _attn_dot_pv_mfma(state.acc * alpha[:, None], p.to(q.dtype), v)
    return SoftmaxState(acc, l_i, m_new)


@triton.jit
def _finish_stores():
    # A workgroup barrier alone does not wait for the other waves' global stores.
    tl.inline_asm_elementwise("s_waitcnt vmcnt(0) lgkmcnt(0)\ns_barrier", "=s", [], dtype=tl.int32, is_pure=False,
                              pack=1)


@triton.jit
def _merge(Part, PartML, first, own, count, acc, m_i, l_i, offs_m, offs_d, BLOCK_M: tl.constexpr,
           HEAD_DIM: tl.constexpr):
    """sum(2^m * acc) and sum(2^m * l) over a tile's segments, both scaled by 2^-max(m)."""
    m_max = m_i
    for i in tl.range(0, count):
        m_max = tl.maximum(m_max, tl.load(PartML + ((first + i) * BLOCK_M + offs_m) * 2))
    w = tl.math.exp2(m_i - m_max)
    acc = acc * w[:, None]
    l_i = l_i * w
    for j in tl.range(1, count, num_stages=1):
        rows = (first + (own + j) % count) * BLOCK_M + offs_m
        w = tl.math.exp2(tl.load(PartML + rows * 2) - m_max) * tl.load(PartML + rows * 2 + 1)
        l_i += w
        mean = tl.load(Part + (rows.to(tl.int64) * HEAD_DIM)[:, None] + offs_d[None, :])
        acc += w[:, None] * mean.to(tl.float32)
    return acc, l_i


@triton.jit
def _flash_attn_window_kernel(Q, K, V, Out, Part, PartML, Done, Items, stride_qz, stride_qh, stride_qt, stride_kz,
                              stride_kh, stride_kt, stride_vz, stride_vh, stride_vt, stride_oz, stride_oh, stride_ot, T,
                              window, num_kv_heads, QK_SCALE: tl.constexpr, GROUP: tl.constexpr, BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr, HAS_WINDOW: tl.constexpr,
                              PIPE_N: tl.constexpr, MIN_PIPELINED: tl.constexpr, I64: tl.constexpr):
    ROWS: tl.constexpr = BLOCK_M // GROUP
    dtype: tl.constexpr = Q.dtype.element_ty
    mma: tl.constexpr = tlx.amd_mfma_layout(version=4, instr_shape=[32, 32, 16], transposed=True,
                                            warps_per_cta=[tlx.num_warps(), 1])
    item = Items + tl.program_id(0) * 8
    m_block = tl.load(item)
    bh = tl.load(item + 1)
    blk_lo = tl.load(item + 2)
    blk_hi = tl.load(item + 3)
    first_part = tl.load(item + 4)
    part = tl.load(item + 5)
    num_parts = tl.load(item + 6)
    merge = tl.load(item + 7)
    kv_head = (bh % num_kv_heads).to(tl.int64)
    b = (bh // num_kv_heads).to(tl.int64)
    if I64:
        stride_kt = stride_kt.to(tl.int64)
        stride_vt = stride_vt.to(tl.int64)

    # MFMA row m is query row m // GROUP of query head kv_head * GROUP + m % GROUP.
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    qpos = m_block * ROWS + offs_m // GROUP
    head = kv_head * GROUP + offs_m % GROUP
    row_ok = (qpos < T) & (offs_m < ROWS * GROUP)
    q = tl.load(Q + (b * stride_qz + head * stride_qh + qpos.to(tl.int64) * stride_qt)[:, None] + offs_d[None, :],
                mask=row_ok[:, None], other=0.0)
    K += b * stride_kz + kv_head * stride_kh
    V += b * stride_vz + kv_head * stride_vh

    first_q = m_block * ROWS
    last_q = tl.minimum(first_q + ROWS, T) - 1
    k_lo = 0
    full_lo = 0
    if HAS_WINDOW:
        k_lo = tl.maximum(first_q - window + 1, 0)
        full_lo = tl.maximum(last_q - window + 1, 0)
    # Blocks [p_lo, p_hi) hold only keys that every row sees.
    p_lo = tl.minimum(tl.maximum(tl.cdiv(full_lo, BLOCK_N), blk_lo), blk_hi)
    p_hi = tl.minimum(tl.maximum((first_q + 1) // BLOCK_N, p_lo), blk_hi)
    n_pipe = (p_hi - p_lo) // 2 * 2
    n_pipe = tl.where(n_pipe < MIN_PIPELINED, 0, n_pipe)
    n_low = p_lo - blk_lo
    n_masked = blk_hi - blk_lo - n_pipe

    # Slots 0 and 1 feed the pipelined prefix. Slots 2 and 3 feed the masked blocks, whose first two are copied early.
    k_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), dtype, 4, layout=_kv_layout(BLOCK_N, HEAD_DIM, 8))
    v_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), dtype, 4, layout=_kv_layout(BLOCK_N, HEAD_DIM, 32))
    for i in tl.static_range(2):
        if i < n_masked:
            blk = blk_lo + i + tl.where(i >= n_low, n_pipe, 0)
            _copy_masked(K, V, blk, k_lo, last_q + 1, tlx.local_view(k_buf, 2 + i), tlx.local_view(v_buf, 2 + i),
                         stride_kt, stride_vt, BLOCK_N, HEAD_DIM)

    state = SoftmaxState(tlx.zeros((BLOCK_M, HEAD_DIM), tl.float32, layout=mma), tl.zeros([BLOCK_M], tl.float32),
                         tl.full([BLOCK_M], float("-inf"), tl.float32))
    if n_pipe > 0:
        _, k_ptrs, v_ptrs = _kv_ptrs(K, V, 0, stride_kt, stride_vt, BLOCK_N, HEAD_DIM)
        state = _attn_inner_pipelined(state, q, k_ptrs, v_ptrs, offs_m, tl.arange(0,
                                                                                  BLOCK_N), p_lo, p_lo + n_pipe, k_buf,
                                      v_buf, stride_kt, stride_vt, PIPE_N, QK_SCALE, 0, BLOCK_N, 2, False, True, False)
    for i in tl.range(0, n_masked, num_stages=1):
        blk = blk_lo + i + tl.where(i >= n_low, n_pipe, 0)
        slot = 2 + i % 2
        tlx.async_load_wait_group(0)
        tl.debug_barrier()
        state = _masked_step(state, q, tlx.local_view(k_buf, slot), tlx.local_view(v_buf, slot), blk, qpos, window,
                             QK_SCALE, BLOCK_N, HAS_WINDOW)
        if i + 2 < n_masked:
            tl.debug_barrier()
            nxt = blk_lo + i + 2 + tl.where(i + 2 >= n_low, n_pipe, 0)
            _copy_masked(K, V, nxt, k_lo, last_q + 1, tlx.local_view(k_buf, slot), tlx.local_view(v_buf, slot),
                         stride_kt, stride_vt, BLOCK_N, HEAD_DIM)

    # No copy is left here, but the compiler cannot prove it and would keep K and V allocated through the epilogue.
    tlx.async_load_wait_group(0)
    acc = tlx.release_layout(state.acc)
    l_i = state.l_i
    store = True
    if num_parts > 1:
        rows = (first_part + part) * BLOCK_M + offs_m
        mean = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
        tl.store(Part + (rows.to(tl.int64) * HEAD_DIM)[:, None] + offs_d[None, :], mean.to(Part.dtype.element_ty))
        tl.store(PartML + rows * 2, state.m_i)
        tl.store(PartML + rows * 2 + 1, l_i)
        _finish_stores()
        # Acquire-release at agent scope: the last arrival sees every other segment's partial, on any XCD.
        store = tl.atomic_add(Done + merge, 1) == num_parts - 1
        if store:
            acc, l_i = _merge(Part, PartML, first_part, part, num_parts, acc, state.m_i, l_i, offs_m, offs_d, BLOCK_M,
                              HEAD_DIM)
            tl.store(Done + merge, 0)
    if store:
        out = acc / l_i[:, None]
        tl.store(Out + (b * stride_oz + head * stride_oh + qpos.to(tl.int64) * stride_ot)[:, None] + offs_d[None, :],
                 out.to(Out.dtype.element_ty), mask=row_ok[:, None])


def _tiles(T, window, rows):
    """Per query tile: its key blocks [lo, hi) and the sub-range [p_lo, p_hi) that every row sees in full."""
    tiles = []
    for m in range(triton.cdiv(T, rows)):
        first_q, last_q = m * rows, min((m + 1) * rows, T) - 1
        lo = max(first_q - window + 1, 0) // BLOCK_N
        hi = last_q // BLOCK_N + 1
        p_lo = min(max(triton.cdiv(max(last_q - window + 1, 0), BLOCK_N), lo), hi)
        p_hi = min(max((first_q + 1) // BLOCK_N, p_lo), hi)
        tiles.append((lo, hi, p_lo, p_hi))
    return tiles


def _split(tile, parts):
    """Cut a tile's blocks into ``parts`` ranges of about equal length, with cuts an even number of blocks into the
    unmasked range so every segment but the last keeps an even pipelined prefix."""
    lo, hi, p_lo, p_hi = tile
    cuts = [lo]
    for i in range(1, parts):
        cut = p_lo + round((lo + (hi - lo) * i / parts - p_lo) / 2) * 2
        if cuts[-1] < cut < min(hi, p_hi + 1):
            cuts.append(cut)
    return list(zip(cuts, cuts[1:] + [hi]))


class _Costs(NamedTuple):
    """Launch-time model in units of one pipelined 256-row block step, fitted to MI350X timings of 4-16 heads and
    2048-8192 tokens."""

    fixed: float  # per launch
    item: float  # per item
    block: float  # per pipelined block
    masked: float  # per masked block
    segment: float  # per item of a split tile
    part: float  # per partial of the launch
    load: float  # a fully loaded GPU hits its power cap and clocks down


# 256-row tiles do the most work per CU and joule; 128-row tiles finish sooner when CUs would idle.
_COSTS = {256: _Costs(4.0, 2.0, 1.0, 1.5, 4.0, 0.028, 1.6), 128: _Costs(0.0, 2.0, 0.7, 1.25, 4.0, 0.007, 1.3)}


def _item_cost(costs, tile, seg):
    pipe = max(min(seg[1], tile[3]) - max(seg[0], tile[2]), 0) // 2 * 2
    pipe = pipe if pipe >= MIN_PIPELINED else 0
    split = seg != tile[:2]
    return costs.item + costs.block * pipe + costs.masked * (seg[1] - seg[0] - pipe) + costs.segment * split


def _launch_cost(costs, item_costs, num_cus, parts):
    """Longest CU when items go to the first free CU, longest first."""
    cus = [0.0] * num_cus
    for cost in sorted(item_costs, reverse=True):
        heapq.heapreplace(cus, cus[0] + cost)
    return costs.fixed + max(max(cus), costs.load * sum(cus) / num_cus) + costs.part * parts


@lru_cache(maxsize=256)
def _plan(T, window, group, n_bh, num_cus, block_m=None, seg_len=None):
    """The MFMA rows per item, the items ``(tile, batch * KVH + kv_head, first block, end block, first partial, own
    partial, partials, merge)``, longest first, and the number of partials and merges."""
    best = None
    for rows in [block_m] if block_m else _COSTS:
        costs = _COSTS[rows]
        tiles = _tiles(T, window, rows // group)
        longest = max(hi - lo for lo, hi, _, _ in tiles)
        for length in [seg_len] if seg_len else range(min(longest, max(6, longest // 16 * 2)), longest +
                                                      2, max(2, longest // 48 * 2)):
            segs = [_split(tile, max(1, round((tile[1] - tile[0]) / length))) for tile in tiles]
            item_costs = [[_item_cost(costs, tile, seg) for seg in tile_segs] for tile, tile_segs in zip(tiles, segs)]
            parts = n_bh * sum(len(tile_segs) for tile_segs in segs if len(tile_segs) > 1)
            total = _launch_cost(costs, sum(item_costs, []) * n_bh, num_cus, parts)
            if best is None or total < best[0]:
                best = (total, rows, segs, item_costs)
    _, block_m, segs, item_costs = best
    items, parts, merges = [], 0, 0
    for m, (tile_segs, tile_costs) in enumerate(zip(segs, item_costs)):
        n = len(tile_segs)
        for bh in range(n_bh):
            items += [(cost, (m, bh, *seg, parts, i, n, merges))
                      for i, (seg, cost) in enumerate(zip(tile_segs, tile_costs))]
            if n > 1:
                parts, merges = parts + n, merges + 1
    items.sort(key=lambda item: -item[0])
    return block_m, [item for _, item in items], parts, merges


@lru_cache(maxsize=256)
def _workspace(device, stream, *key):
    """The item table and the segment counters, which each launch leaves at zero. Launches on one stream run in order,
    so they share the counters; other streams get their own."""
    block_m, items, parts, merges = _plan(*key)
    table = torch.tensor(items, dtype=torch.int32, device=device)
    return block_m, table, torch.zeros(max(merges, 1), dtype=torch.int32, device=device), len(items), parts


@lru_cache(maxsize=None)
def _num_cus(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _strides(x):
    return (x.stride(0) if x.ndim == 4 else 0, *x.stride()[-3:-1])


def flash_attn_window(q, k, v, window=0, sm_scale=None, out=None, *, block_m=None, seg_len=None, waves_per_eu=2):
    """Launch the forward; inputs are validated by ``tlx.ops.flash_attn_window``."""
    num_heads, T = q.shape[-3], q.shape[-2]
    num_kv_heads = k.shape[-3]
    batch = q.shape[0] if q.ndim == 4 else 1
    group = num_heads // num_kv_heads
    if out is None:
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if q.numel() == 0:
        return out
    if sm_scale is None:
        sm_scale = HEAD_DIM**-0.5
    window = T if window == 0 else min(window, T)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    block_m, items, done, n_items, parts = _workspace(q.device, stream, T, window, group, batch * num_kv_heads,
                                                      _num_cus(q.device), block_m, seg_len)
    part = part_ml = out
    if parts:
        part = torch.empty(parts * block_m, HEAD_DIM, dtype=PART_DTYPE, device=q.device)
        part_ml = torch.empty(parts * block_m, 2, dtype=torch.float32, device=q.device)
    i64 = (T + BLOCK_N) * max(k.stride(-2), v.stride(-2)) >= 2**31
    _flash_attn_window_kernel[(n_items, )](q, k, v, out, part, part_ml, done, items, *_strides(q), *_strides(k),
                                           *_strides(v), *_strides(out), T, window, num_kv_heads,
                                           QK_SCALE=sm_scale * 1.4426950408889634, GROUP=group, BLOCK_M=block_m,
                                           BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM, HAS_WINDOW=window < T,
                                           PIPE_N=512 if block_m == 128 else 8192, MIN_PIPELINED=MIN_PIPELINED, I64=i64,
                                           num_warps=block_m // 32, num_stages=1, waves_per_eu=waves_per_eu,
                                           enable_sched_group_barrier_scheduler=False)
    return out
