"""Blackwell (sm100) NVFP4 routed MoE on the TensorRT-LLM contract -- ``tlx.ops.moe_nvfp4``.

The op computes what FlashInfer's ``trtllm_fp4_block_scale_routed_moe(..., do_finalize=False)`` computes with
per-token activation scales and SwiGLU, on the same TensorRT-LLM-prepared weights (read in place): the caller's
NVFP4 activations go through the gate/up GEMM, BF16 ``silu(gate) * up``, a per-row NVFP4 requantization and the down
GEMM, and the op returns the BF16 expert rows, the routing weights and the row of each (token, slot) for the caller's
finalize.

NVFP4: E2M1 values packed two per byte along K, one E4M3 scale per 16 K values. Routing is packed as FlashInfer's
``PackedScoreIdx``: ``(expert_id << 16) | bf16 weight`` per slot; the kernels decode the ids (``packed >> 16``).

The expert GEMMs are swapped: the weight rows are the MMA's M (128-row tiles) and the tokens routed to one expert are
its N (N tiles of 8 to 64 tokens), so decode batches are not padded to 128 tokens. Each N tile of tokens belongs to
one expert and has its own 128-row block of scales, so the scaled MMA always reads its B scales from the start of a
scale block.

Two launches, chained with programmatic dependent launch (PDL): ``_route_gather_kernel`` pads each local expert's
slots to whole N tiles and copies the activations into the padded B operand, then ``_routed_moe_kernel`` runs both GEMMs
and the per-row quantization between them in one persistent warp-specialized launch.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor

# Slots (T * top_k) the one-program routing handles; also the op's limit.
MAX_SLOTS = 2048
# N tiles (tokens per tile).
SUPPORTED_BLOCK_N = (8, 16, 32, 64)
# K step of both GEMMs.
BLOCK_K = 512
# _routed_moe_kernel: stage budget (5 stages at BLOCK_N 8; the rest is scratch for the epilogue's layout changes).
_SMEM_BUDGET = 216 * 1024
# Debug: _routed_moe_kernel's cross-CTA waits trap after this many polls instead of waiting forever. None reads the
# environment variable TLX_MOE_SPIN_LIMIT (0 or unset: no limit).
_SPIN_LIMIT = None


def _spin_limit():
    if _SPIN_LIMIT is not None:
        return _SPIN_LIMIT
    return int(os.environ.get("TLX_MOE_SPIN_LIMIT", "0"))


def _cdiv(a, b):
    return (a + b - 1) // b


def swizzle_scales(scale: torch.Tensor) -> torch.Tensor:
    """``(R, C)`` E4M3 block scales (R % 128 == 0, C % 4 == 0) to the 5D TMA layout ``(1, R/128, C/4, 2, 256)``:
    inside each 128x4 block, row r and column c go to byte ``(r % 32) * 16 + (r // 32) * 4 + c``."""
    R, C = scale.shape
    assert R % 128 == 0 and C % 4 == 0
    raw = scale.view(torch.uint8).reshape(R // 128, 4, 32, C // 4, 4)
    return raw.permute(0, 3, 2, 1, 4).contiguous().view(1, R // 128, C // 4, 2, 256).view(scale.dtype)


@triton.jit
def _pdl_enter(PDL: tl.constexpr):
    """Under PDL: wait for the previous kernel in the stream (its outputs are this kernel's inputs, and it may still
    read the buffers this kernel writes), then let the next kernel launch. Triggering only after the wait means a
    kernel that starts early can rely on every kernel before its predecessor having finished."""
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _pack_e2m1(lo, hi):
    """Round-to-nearest-even E2M1 codes of two FP32 values (already divided by their block scale), ``hi`` in the high
    nibble, saturated to +-6."""
    return tl.inline_asm_elementwise("{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; cvt.u32.u8 $0, p; }",
                                     constraints="=r,f,f", args=[lo, hi], dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def _write_tiles(counts, tile_expert_ptr, num_tiles_ptr, BLOCK_N: tl.constexpr, E: tl.constexpr, max_tiles,
                 TILE_CHUNK: tl.constexpr):
    tiles = (counts + BLOCK_N - 1) // BLOCK_N
    tile_end = tl.cumsum(tiles, 0)
    tl.store(num_tiles_ptr, tl.sum(tiles, 0))
    for t0 in range(0, max_tiles, TILE_CHUNK):
        t = t0 + tl.arange(0, TILE_CHUNK)
        owner = tl.sum((tile_end[None, :] <= t[:, None]).to(tl.int32), axis=1)
        tl.store(tile_expert_ptr + t, tl.minimum(owner, E - 1), mask=t < max_tiles)
    return (tile_end - tiles) * BLOCK_N


@triton.jit
def _route_gather_kernel(packed_ptr, x_ptr, xs_ptr, row_of_slot_ptr, src_row_ptr, tile_expert_ptr, num_tiles_ptr, q_ptr,
                         s_ptr, ew_ptr, sync_ptr, amax_ptr, n, expert_start, max_tiles, E: tl.constexpr,
                         E_POW2: tl.constexpr, BLOCK_N: tl.constexpr, TOPK: tl.constexpr, NP: tl.constexpr,
                         K: tl.constexpr, KSPLIT: tl.constexpr, XW_POW2: tl.constexpr, SW_POW2: tl.constexpr,
                         TILE_CHUNK: tl.constexpr, PDL: tl.constexpr = False):
    """Routing and gather. Every program decodes all ``n`` packed ``(id << 16) | bf16 weight`` slots, counts the slots
    per local expert (ids outside ``[expert_start, expert_start + E)`` belong to other ranks) and pads each expert's
    slots, in slot order, to whole N tiles. Program ``(t, c)`` copies column slice ``c`` of KSPLIT of the packed E2M1
    rows (``x``, int32 words, K/8 per row) and the linear E4M3 scales (``xs``, one int32 word per 4 scales) of N tile
    ``t``'s tokens into the padded B operand and its swizzled scale blocks (zeros for padding rows), and zeroes its
    tile's ``sync`` words (items and shares done) and its rows' ``amax`` for ``_routed_moe_kernel``. Slices are
    K/8/KSPLIT words wide (K/64/KSPLIT for the scales); XW_POW2 and SW_POW2 round these widths up to powers of two.
    Program ``(0, 0)`` also writes the tile list and stores the routing weights the finalize reads: the BF16 in the
    low half of each packed slot."""
    _pdl_enter(PDL)
    i = tl.arange(0, NP)
    w = tl.load(packed_ptr + i, mask=i < n, other=0)
    e = (w >> 16) - expert_start
    valid = (i < n) & (e >= 0) & (e < E)
    counts = tl.histogram(tl.where(valid, e, 0), E_POW2, mask=valid)
    tiles = (counts + BLOCK_N - 1) // BLOCK_N
    tile_end = tl.cumsum(tiles, 0)
    base = (tile_end - tiles) * BLOCK_N
    tile = tl.program_id(0)
    if (tile == 0) & (tl.program_id(1) == 0):
        _write_tiles(counts, tile_expert_ptr, num_tiles_ptr, BLOCK_N, E, max_tiles, TILE_CHUNK)
        tl.store(row_of_slot_ptr + i, -1, mask=(i < n) & ~valid)
        tl.store(ew_ptr + i, (w & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=i < n)
    if tile >= tl.sum(tiles, 0):
        return
    owner = tl.sum((tile_end <= tile).to(tl.int32), 0)
    sel = tl.arange(0, E_POW2) == owner
    r = tl.arange(0, BLOCK_N)
    rows = tile * BLOCK_N + r
    offset = rows - tl.sum(tl.where(sel, base, 0), 0)
    ok = offset < tl.sum(tl.where(sel, counts, 0), 0)
    mine = valid & (e == owner)
    rank = tl.cumsum(mine.to(tl.int32), 0) - 1
    slot = tl.sum(tl.where(mine[None, :] & (rank[None, :] == offset[:, None]), i[None, :], 0), 1)
    src = tl.where(ok, slot // TOPK, 0).to(tl.int64)
    if tl.program_id(1) == 0:
        tl.store(row_of_slot_ptr + slot, rows, mask=ok)
        tl.store(src_row_ptr + rows, tl.where(ok, slot // TOPK, -1))
        tl.store(amax_ptr + rows, tl.zeros((BLOCK_N, ), tl.float32))
        tl.store(sync_ptr + 4 * tile + tl.arange(0, 4), tl.zeros((4, ), tl.int32))
    XW: tl.constexpr = K // 8 // KSPLIT
    cw = tl.program_id(1) * XW + tl.arange(0, XW_POW2)
    q_off = rows.to(tl.int64)[:, None] * (K // 8) + cw[None, :]
    if XW_POW2 == XW:
        xv = tl.load(x_ptr + src[:, None] * (K // 8) + cw[None, :], mask=ok[:, None], other=0)
        tl.store(q_ptr + q_off, xv)
    else:
        # The slice width is not a power of two (K = 1536, 7168, ...): mask the padding columns.
        xin = (tl.arange(0, XW_POW2) < XW)[None, :]
        xv = tl.load(x_ptr + src[:, None] * (K // 8) + cw[None, :], mask=ok[:, None] & xin, other=0)
        tl.store(q_ptr + q_off, xv, mask=xin)
    SW: tl.constexpr = K // 64 // KSPLIT
    kw = tl.program_id(1) * SW + tl.arange(0, SW_POW2)
    s_off = (tile.to(tl.int64) * (K // 64) + kw[None, :]) * 128 + ((r % 32) * 4 + r // 32)[:, None]
    if SW_POW2 == SW:
        sv = tl.load(xs_ptr + src[:, None] * (K // 64) + kw[None, :], mask=ok[:, None], other=0)
        tl.store(s_ptr + s_off, sv)
    else:
        sin = (tl.arange(0, SW_POW2) < SW)[None, :]
        sv = tl.load(xs_ptr + src[:, None] * (K // 64) + kw[None, :], mask=ok[:, None] & sin, other=0)
        tl.store(s_ptr + s_off, sv, mask=sin)


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _routed_swiglu(v, ts, gate_alpha, up_alpha, BLOCK_N: tl.constexpr):
    """``[128 weight rows, BLOCK_N]`` gate/up accumulator of one 128-row tile in TensorRT-LLM's gated layout (gate
    and up rows interleaved, then shuffled in 32-row blocks) to ``silu(gate) * up`` ``[64, BLOCK_N]`` in natural
    intermediate order. Row ``p = 32c + 16b1 + 8b0 + a`` holds intermediate ``16c + 2a + b1``, up if b0 = 0."""
    v = v * ts[None, :]
    x = tl.reshape(tl.permute(tl.reshape(v, (4, 2, 2, 8, BLOCK_N)), (0, 3, 1, 4, 2)), (64, BLOCK_N, 2))
    up, gate = tl.split(x)
    g = gate * gate_alpha
    return (g * tl.sigmoid(g) * (up * up_alpha)).to(tl.bfloat16)


@triton.jit
def _fence_proxy_async_global(x):
    """Orders this thread's generic-proxy global accesses with later async-proxy (TMA) ones (no TLX spelling)."""
    return tl.inline_asm_elementwise("fence.proxy.async.global; mov.u32 $0, $1;", "=r,r", [x], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _quant_chunk(h_ptr, amax_ptr, q_ptr, s_ptr, ts_ptr, tile, c0, I: tl.constexpr, BLOCK_N: tl.constexpr,
                 CW: tl.constexpr, STORE_TS):
    """Per-row NVFP4 quantization of columns ``[c0, c0 + CW)`` of the BF16 gate/up output rows of N tile ``tile``, as
    TensorRT-LLM's nvfp4QuantAndPerTokenScaleKernel (fast math, no 4over6): ``ts = amax(row) / (448 * 6)`` (``amax``
    already reduced over the row) is the row's dequantization scale, its approximate reciprocal the encode scale.
    Writes the packed values and scales in the down GEMM's B layout; ``STORE_TS`` also stores ``ts``."""
    rows = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    x = tl.load(h_ptr + rows.to(tl.int64)[:, None] * I + c0 + tl.arange(0, CW)[None, :],
                cache_modifier=".cg").to(tl.float32)
    ts = tl.load(amax_ptr + rows, cache_modifier=".cg") * (1.0 / 2688.0)
    if STORE_TS:
        tl.store(ts_ptr + rows, ts)
    _quant_rows(x, ts, tile, c0, q_ptr, s_ptr, I, BLOCK_N, CW)


@triton.jit
def _quant_rows(x, ts, tile, c0, q_ptr, s_ptr, I: tl.constexpr, BLOCK_N: tl.constexpr, CW: tl.constexpr):
    """``_quant_chunk``'s quantization of the FP32 values ``x`` ``[BLOCK_N, CW]`` (columns ``[c0, c0 + CW)`` of the
    rows of N tile ``tile``) with the rows' dequantization scales ``ts``."""
    rows = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    r = tl.arange(0, BLOCK_N)
    ges = tl.where(ts != 0.0, _rcp_approx(ts), 0.0)
    inv_ges = _rcp_approx(ges)[:, None]
    x = tl.reshape(x, (BLOCK_N, CW // 16, 8, 2))
    vmax = tl.max(tl.max(tl.abs(x), axis=3), axis=2)
    sf = (ges[:, None] * (vmax * _rcp_approx(6.0))).to(tl.float8e4nv)
    sf32 = sf.to(tl.float32)
    osc = tl.where(sf32 != 0.0, _rcp_approx(sf32 * inv_ges), 0.0)
    x0, x1 = tl.split(x * osc[:, :, None, None])
    byte = tl.reshape(_pack_e2m1(x0, x1).to(tl.uint8), (BLOCK_N, CW // 2))
    tl.store(q_ptr + rows.to(tl.int64)[:, None] * (I // 2) + c0 // 2 + tl.arange(0, CW // 2)[None, :], byte)
    sb = tl.reshape(sf.to(tl.uint8, bitcast=True).to(tl.uint32), (BLOCK_N, CW // 64, 4))
    word = tl.sum(sb << (tl.arange(0, 4) * 8).to(tl.uint32)[None, None, :], axis=2)
    kw = c0 // 64 + tl.arange(0, CW // 64)
    tl.store(s_ptr + (tile.to(tl.int64) * (I // 64) + kw[None, :]) * 128 + ((r % 32) * 4 + r // 32)[:, None],
             word.to(tl.int32, bitcast=True))


@triton.jit
def _poll_acquire(p, target, SPIN_LIMIT: tl.constexpr = 0):
    """CTA-uniform wait until ``*p >= target`` (relaxed polls, then one acquire). With SPIN_LIMIT (debug), traps after
    that many polls instead of spinning forever."""
    spins = 0
    while tl.atomic_add(p, 0, sem="relaxed", scope="gpu") < target:
        if SPIN_LIMIT > 0:
            spins += 1
            if spins > SPIN_LIMIT:
                tl.inline_asm_elementwise("trap; mov.u32 $0, $1;", "=r,r", [spins], dtype=tl.int32, is_pure=False,
                                          pack=1)
    tl.atomic_add(p, 0, sem="acquire", scope="gpu")


@triton.jit
def _routed_load(desc, sdesc, tiles, scales, bar, buf, row, blk, k, BLOCK_K: tl.constexpr, REP_K: tl.constexpr):
    """TMA loads of k-step ``k`` of the rows from ``row`` and of their swizzled scales (128-row block ``blk``)."""
    tlx.async_descriptor_load(desc, tiles[buf], [row, k * (BLOCK_K // 2)], bar[buf])
    tlx.async_descriptor_load(sdesc, scales[buf], [0, blk, k * REP_K, 0, 0], bar[buf])


@triton.jit
def _routed_item(item, ntiles, M1: tl.constexpr, QI: tl.constexpr, M2: tl.constexpr):
    """Kind (0 gate/up, 1 quant, 2 down), N tile and index within the tile of work item ``item``: per N tile its
    gate/up items then its quant items, for every tile, then the down items of every tile."""
    BQ: tl.constexpr = M1 + QI
    j = item - ntiles * BQ
    r = item % BQ
    kind = tl.where(j >= 0, 2, tl.where(r < M1, 0, 1))
    tile = tl.where(j >= 0, j // M2, item // BQ)
    idx = tl.where(j >= 0, j % M2, tl.where(r < M1, r, r - M1))
    return kind, tile, idx


@triton.jit
def _routed_moe_kernel(a1_desc, a1s_desc, b1_desc, b1s_desc, a2_desc, a2s_desc, b2_desc, b2s_desc, packed_ptr, n,
                       expert_start, src_row_ptr, tile_expert_ptr, num_tiles_ptr, sched_ptr, sync_ptr, amax_ptr,
                       ts1_ptr, ga_ptr, ua_ptr, da_ptr, h_ptr, hq_ptr, hs_ptr, ts2_ptr, out_ptr, E: tl.constexpr,
                       E_POW2: tl.constexpr, NP: tl.constexpr, R1: tl.constexpr, R2: tl.constexpr, K1: tl.constexpr,
                       K2: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, NUM_STAGES: tl.constexpr,
                       NUM_ACC: tl.constexpr, CW: tl.constexpr, PDL: tl.constexpr, SPIN_LIMIT: tl.constexpr = 0):
    """Both expert GEMMs of the TensorRT-LLM per-token contract, and the per-row quantization between them, in one
    persistent launch on TensorRT-LLM-layout weights. Work items are claimed from a counter in ``_routed_item`` order:
      gate/up items (R1/128 per N tile t): one 128-row tile of [w3, w1] rows = 64 intermediate columns; the epilogue
        writes BF16 silu(gate) * up to ``h``, folds the rows' amax into ``amax`` and counts itself in ``sync[4t]``;
      quant items (I/CW per tile): the producer hands them to the quant warps, which wait for the tile's gate/up
        items, quantize CW columns of its rows (``_quant_chunk``) and count themselves in ``sync[4t+1]``;
      down items (R2/128 per tile): the producer loads the first weight stages, then waits for the tile's quant items
        before loading the activations.
    A tile is quantized as soon as its gate/up items finish, while the next tiles stream. Every item is claimed from
    a counter (none is assigned to a CTA up front), so an item waits only for items that running CTAs claimed before
    it; every CTA finishes its items in claim order (the quant warps in their own queue), so the earliest unfinished
    item can always proceed and the waits end even when only some CTAs are resident (other kernels hold SMs); CTAs
    that start late find the counter exhausted and exit. ``sched`` persists across calls (``_routed_claims``). The
    producer computes the tile layout from the packed routing itself, so its first weight stages load before the PDL
    wait."""
    M1: tl.constexpr = R1 // 128
    M2: tl.constexpr = R2 // 128
    I: tl.constexpr = R1 // 2
    QI: tl.constexpr = I // CW
    REP_K: tl.constexpr = BLOCK_K // 64
    BYTES: tl.constexpr = 128 * BLOCK_K // 2 + BLOCK_N * BLOCK_K // 2 + 2 * REP_K * 512
    nprog = tl.num_programs(0)

    a_tiles = tlx.local_alloc((128, BLOCK_K // 2), tl.uint8, NUM_STAGES)
    a_scales = tlx.local_alloc((1, 1, REP_K, 2, 256), tlx.dtype_of(a1s_desc), NUM_STAGES)
    b_tiles = tlx.local_alloc((BLOCK_N, BLOCK_K // 2), tl.uint8, NUM_STAGES)
    b_scales = tlx.local_alloc((1, 1, REP_K, 2, 256), tlx.dtype_of(b1s_desc), NUM_STAGES)
    acc = tlx.local_alloc((128, BLOCK_N), tl.float32, NUM_ACC, tlx.storage_kind.tmem)
    full = tlx.alloc_barriers(NUM_STAGES, arrive_count=1)
    empty = tlx.alloc_barriers(NUM_STAGES, arrive_count=1)
    acc_full = tlx.alloc_barriers(NUM_ACC, arrive_count=1)
    acc_empty = tlx.alloc_barriers(NUM_ACC, arrive_count=1)
    NB: tl.constexpr = 4
    item_ids = tlx.local_alloc((1, ), tl.int32, NB)
    item_full = tlx.alloc_barriers(NB, arrive_count=1)
    item_empty = tlx.alloc_barriers(NB, arrive_count=2)
    NQ: tl.constexpr = 8
    q_ids = tlx.local_alloc((1, ), tl.int32, NQ)
    q_full = tlx.alloc_barriers(NQ, arrive_count=1)
    q_empty = tlx.alloc_barriers(NQ, arrive_count=1)

    with tlx.async_tasks():
        with tlx.async_task("default"):
            # Epilogue (the producer hands quant items straight to the quant warps).
            if PDL:
                tl.extra.cuda.gdc_wait()
            ntiles = tl.load(num_tiles_ptr)
            ii = 0
            item = _next_item(item_ids, item_full, item_empty, 0, NB)
            while item >= 0:
                kind, tile, m = _routed_item(item, ntiles, M1, QI, M2)
                offs_n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
                e = tl.load(tile_expert_ptr + tile)
                abuf = ii % NUM_ACC
                if kind == 0:
                    # Everything the epilogue reads but the accumulator, before waiting for it.
                    src = tl.load(src_row_ptr + offs_n)
                    ts = tl.where(src >= 0, tl.load(ts1_ptr + tl.maximum(src, 0)), 0.0)
                    ga = tl.load(ga_ptr + e)
                    ua = tl.load(ua_ptr + e)
                    tlx.barrier_wait(acc_full[abuf], (ii // NUM_ACC) & 1)
                    v = tlx.local_load(acc[abuf])
                    tlx.barrier_arrive(acc_empty[abuf])
                    hb = _routed_swiglu(v, ts, ga, ua, BLOCK_N)
                    tl.store(h_ptr + offs_n.to(tl.int64)[None, :] * I + (m * 64 + tl.arange(0, 64))[:, None], hb)
                    tl.atomic_max(amax_ptr + offs_n, tl.max(tl.abs(hb.to(tl.float32)), axis=0), sem="relaxed")
                    tl.debug_barrier()
                    tl.atomic_add(sync_ptr + 4 * tile, 1, sem="release", scope="gpu")
                else:
                    da = tl.load(da_ptr + e)
                    tlx.barrier_wait(acc_full[abuf], (ii // NUM_ACC) & 1)
                    # The row scales come from the quant items, which finished before the activations loaded.
                    ts2 = tl.load(ts2_ptr + offs_n, cache_modifier=".cg")
                    v = tlx.local_load(acc[abuf])
                    tlx.barrier_arrive(acc_empty[abuf])
                    # This product order gives TensorRT-LLM's bits.
                    o = (v * ts2[None, :]) * da
                    p = tl.arange(0, 128)
                    rows_h = m * 128 + (p // 32) * 32 + (p % 8) * 4 + (p % 32) // 8
                    tl.store(out_ptr + offs_n.to(tl.int64)[None, :] * R2 + rows_h[:, None], o.to(tl.bfloat16))
                ii += 1
                item = _next_item(item_ids, item_full, item_empty, ii, NB)
        with tlx.async_task(num_warps=1, num_regs=64):
            # TMA producer. The tile layout, as the routing kernel computes it.
            i = tl.arange(0, NP)
            el = (tl.load(packed_ptr + i, mask=i < n, other=0) >> 16) - expert_start
            valid = (i < n) & (el >= 0) & (el < E)
            counts = tl.histogram(tl.where(valid, el, 0), E_POW2, mask=valid)
            tile_end = tl.cumsum((counts + BLOCK_N - 1) // BLOCK_N, 0)
            ntiles = tl.sum((counts + BLOCK_N - 1) // BLOCK_N, 0)
            total = ntiles * (M1 + QI + M2)
            kc = 0
            ii = 0
            iq = 0
            # Every item, the first included, is claimed from the counter, so an item only ever waits for items that
            # running CTAs claimed before it: no CTA needs another to be resident. The counter outlives the call
            # (zero on entry): the last claim of the call, every CTA's first claim past the end, resets it.
            item = tl.atomic_add(sched_ptr, 1, sem="relaxed", scope="gpu")
            while item < total:
                kind, tile, m = _routed_item(item, ntiles, M1, QI, M2)
                if kind == 1:
                    _publish_item(q_ids, q_full, q_empty, iq, item, NQ)
                    iq += 1
                else:
                    if ii > 0:
                        _publish_item(item_ids, item_full, item_empty, ii, item, NB)
                    g2 = kind == 2
                    row = tl.sum((tile_end <= tile).to(tl.int32), 0) * tl.where(g2, R2, R1) + m * 128
                    KT = tl.where(g2, K2 // BLOCK_K, K1 // BLOCK_K)
                    npre = tl.minimum(KT, NUM_STAGES)
                    for k in range(npre):
                        buf = (kc + k) % NUM_STAGES
                        if kc + k >= NUM_STAGES:
                            tlx.barrier_wait(empty[buf], (((kc + k) // NUM_STAGES) & 1) ^ 1)
                        tlx.barrier_expect_bytes(full[buf], BYTES)
                        if g2:
                            _routed_load(a2_desc, a2s_desc, a_tiles, a_scales, full, buf, row, row // 128, k, BLOCK_K,
                                         REP_K)
                        else:
                            _routed_load(a1_desc, a1s_desc, a_tiles, a_scales, full, buf, row, row // 128, k, BLOCK_K,
                                         REP_K)
                    if ii == 0:
                        # The first item's weights are in flight; the activations come from the routing kernel.
                        if PDL:
                            tl.extra.cuda.gdc_wait()
                        _publish_item(item_ids, item_full, item_empty, 0, item, NB)
                    ii += 1
                    if g2:
                        _poll_acquire(sync_ptr + 4 * tile + 1, QI, SPIN_LIMIT)
                        _fence_proxy_async_global(tile)
                    for k in range(KT):
                        buf = (kc + k) % NUM_STAGES
                        if k >= npre:
                            tlx.barrier_wait(empty[buf], (((kc + k) // NUM_STAGES) & 1) ^ 1)
                            tlx.barrier_expect_bytes(full[buf], BYTES)
                            if g2:
                                _routed_load(a2_desc, a2s_desc, a_tiles, a_scales, full, buf, row, row // 128, k,
                                             BLOCK_K, REP_K)
                            else:
                                _routed_load(a1_desc, a1s_desc, a_tiles, a_scales, full, buf, row, row // 128, k,
                                             BLOCK_K, REP_K)
                        if g2:
                            _routed_load(b2_desc, b2s_desc, b_tiles, b_scales, full, buf, tile * BLOCK_N, tile, k,
                                         BLOCK_K, REP_K)
                        else:
                            _routed_load(b1_desc, b1s_desc, b_tiles, b_scales, full, buf, tile * BLOCK_N, tile, k,
                                         BLOCK_K, REP_K)
                    kc += KT
                item = tl.atomic_add(sched_ptr, 1, sem="relaxed", scope="gpu")
            if item == total + nprog - 1:
                tl.atomic_xchg(sched_ptr, 0, sem="relaxed", scope="gpu")
            if PDL:
                if ii == 0:
                    tl.extra.cuda.gdc_wait()
                # The next kernel (the finalize) reads everything this one writes: let it launch only now.
                tl.extra.cuda.gdc_launch_dependents()
            # -1 tells the other tasks to stop.
            _publish_item(item_ids, item_full, item_empty, ii, -1, NB)
            _publish_item(q_ids, q_full, q_empty, iq, -1, NQ)
        with tlx.async_task(num_warps=1, num_regs=48):
            # Scaled MMA issuer.
            if PDL:
                tl.extra.cuda.gdc_wait()
            ntiles = tl.load(num_tiles_ptr)
            kc = 0
            ii = 0
            item = _next_item(item_ids, item_full, item_empty, 0, NB)
            while item >= 0:
                kind, tile, m = _routed_item(item, ntiles, M1, QI, M2)
                abuf = ii % NUM_ACC
                tlx.barrier_wait(acc_empty[abuf], ((ii // NUM_ACC) & 1) ^ 1)
                KT = tl.where(kind == 2, K2 // BLOCK_K, K1 // BLOCK_K)
                for k in range(KT):
                    buf = kc % NUM_STAGES
                    tlx.barrier_wait(full[buf], (kc // NUM_STAGES) & 1)
                    tlx.async_dot_scaled(a_tiles[buf], tlx.local_trans(b_tiles[buf]), acc[abuf], a_scales[buf], "e2m1",
                                         b_scales[buf], "e2m1", use_acc=k > 0, out_dtype=tl.float32,
                                         mBarriers=[empty[buf]])
                    kc += 1
                tlx.tcgen05_commit(acc_full[abuf])
                ii += 1
                item = _next_item(item_ids, item_full, item_empty, ii, NB)
        with tlx.async_task(num_warps=4, num_regs=96):
            # Quant items, straight from the producer, in their own warps so a tile that is not finished yet holds
            # nothing up.
            if PDL:
                tl.extra.cuda.gdc_wait()
            ntiles = tl.load(num_tiles_ptr)
            iq = 0
            item = _next_q(q_ids, q_full, q_empty, 0, NQ)
            while item >= 0:
                kind, tile, c = _routed_item(item, ntiles, M1, QI, M2)
                _poll_acquire(sync_ptr + 4 * tile, M1, SPIN_LIMIT)
                _quant_chunk(h_ptr, amax_ptr, hq_ptr, hs_ptr, ts2_ptr, tile, c * CW, I, BLOCK_N, CW, c == 0)
                _fence_proxy_async_global(tile)
                tl.debug_barrier()
                tl.atomic_add(sync_ptr + 4 * tile + 1, 1, sem="release", scope="gpu")
                iq += 1
                item = _next_q(q_ids, q_full, q_empty, iq, NQ)


@triton.jit
def _publish_item(ids, item_full, item_empty, ii, item, NB: tl.constexpr):
    """Producer: hand work item number ``ii`` (``item``) to the MMA and epilogue tasks through slot ``ii % NB``."""
    b = ii % NB
    if ii >= NB:
        tlx.barrier_wait(item_empty[b], ((ii // NB) & 1) ^ 1)
    tlx.local_store(ids[b], tl.full((1, ), item, tl.int32))
    tlx.barrier_arrive(item_full[b])


@triton.jit
def _next_item(ids, item_full, item_empty, ii, NB: tl.constexpr):
    """MMA / epilogue: work item number ``ii`` from the producer."""
    b = ii % NB
    tlx.barrier_wait(item_full[b], (ii // NB) & 1)
    item = tl.sum(tl.reshape(tlx.local_load(ids[b]), (1, )))
    tlx.barrier_arrive(item_empty[b])
    return item


@triton.jit
def _next_q(ids, q_full, q_empty, ii, NQ: tl.constexpr):
    """``_next_item`` for a queue with one consumer task."""
    b = ii % NQ
    tlx.barrier_wait(q_full[b], (ii // NQ) & 1)
    item = tl.sum(tl.reshape(tlx.local_load(ids[b]), (1, )))
    tlx.barrier_arrive(q_empty[b])
    return item


def _pdl(pdl):
    return dict(PDL=True, launch_pdl=True) if pdl else {}


def _scale_buffer(max_tiles, block_n, k, device):
    return torch.empty((max_tiles, _cdiv(block_n, 128), k // 64, 2, 256), dtype=torch.float8_e4m3fn, device=device)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _f32(t):
    return t if t.dtype == torch.float32 and t.is_contiguous() else t.float().contiguous()


# _routed_moe_kernel's work counter, one per device: zeroed once, then reset by the last claim of every call, so it is
# zero whenever a call starts. Calls on one device must not overlap in time (stream order, as SGLang's decode steps
# and CUDA-graph replays are); a counter per stream would put a zero-fill into every CUDA graph captured on a new
# stream.
_ROUTED_CLAIMS = {}


def _routed_claims(dev):
    if dev.index not in _ROUTED_CLAIMS:
        _ROUTED_CLAIMS[dev.index] = torch.zeros((1, ), dtype=torch.int32, device=dev)
    return _ROUTED_CLAIMS[dev.index]


def _pick_block_n(num_slots: int, num_experts: int) -> int:
    """Smallest supported N tile that holds the expected number of slots per expert."""
    per_expert = num_slots / max(num_experts, 1)
    for bn in SUPPORTED_BLOCK_N:
        if per_expert <= bn:
            return bn
    return SUPPORTED_BLOCK_N[-1]


# torch.compile cannot see which arguments the warp-specialized kernels write, so it would copy each mutated argument
# separately and lose writes; the op runs eagerly behind a graph break instead.
@torch.compiler.disable
def moe_nvfp4(hidden_states, hidden_states_scale, per_token_scale, topk_ids, gemm1_weights, gemm1_weights_scale,
              gemm2_weights, gemm2_weights_scale, output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar,
              local_expert_offset=0, num_experts=None, enable_pdl=True, block_n=None):
    """``tlx.ops.moe_nvfp4`` after validation (see there for the contract; arguments keep FlashInfer's
    names). ``hidden_states`` uint8 ``(T, K/2)``, ``hidden_states_scale`` E4M3 ``(T, K/16)`` (linear),
    ``per_token_scale`` FP32 ``(T, )``, ``topk_ids`` int32 ``(T, k)`` packed ``(id << 16) | bf16 weight``; weights
    ``(E, 2I, K/2)`` / ``(E, H, I/2)`` and scales ``(E, 2I, K/16)`` / ``(E, H, I/16)`` as prepared for TensorRT-LLM;
    the three FP32 ``(E, )`` output scales. ``num_experts`` (all ranks) only sizes the N tile (default: every route
    local); ``block_n`` forces the N tile. Returns ``(gemm2_out, expert_weights, expanded_idx_to_permuted_idx)``."""
    T, topk = topk_ids.shape
    E, two_i, half_k = gemm1_weights.shape
    K, I, H = half_k * 2, two_i // 2, gemm2_weights.shape[1]
    n = T * topk
    assert 0 < n <= MAX_SLOTS and K % BLOCK_K == 0 and I % BLOCK_K == 0 and H % 128 == 0
    dev = hidden_states.device
    np2 = max(16, triton.next_power_of_2(n))
    if block_n:
        bn = block_n
    else:
        # Mean + 2 sigma slots per local expert, capped so the routing program's [BLOCK_N, slots] match fits.
        mean = n * E / (num_experts or E) / E
        bn = min(_pick_block_n((mean + 2.0 * mean**0.5) * E, E), 32768 // np2)
    assert bn in SUPPORTED_BLOCK_N and bn * np2 <= 32768
    max_tiles = _cdiv(n, bn) + min(E, n)
    cap = max_tiles * bn
    packed = topk_ids.contiguous()
    row_of_slot = torch.empty((n, ), dtype=torch.int32, device=dev)
    src_row = torch.empty((cap, ), dtype=torch.int32, device=dev)
    tile_expert = torch.empty((max_tiles, ), dtype=torch.int32, device=dev)
    num_tiles = torch.empty((1, ), dtype=torch.int32, device=dev)
    ew = torch.empty((T, topk), dtype=torch.bfloat16, device=dev)
    xq = torch.empty((cap, K // 2), dtype=torch.uint8, device=dev)
    xs = _scale_buffer(max_tiles, bn, K, dev)
    sync = torch.empty((4 * max_tiles, ), dtype=torch.int32, device=dev)
    amax = torch.empty((cap, ), dtype=torch.float32, device=dev)
    ksplit = max(1, min(4, 16 // max(1, bn // 8)))
    _route_gather_kernel[(max_tiles, ksplit)](packed, hidden_states.contiguous().view(torch.int32),
                                              hidden_states_scale.contiguous().view(torch.int32),
                                              row_of_slot, src_row, tile_expert, num_tiles, xq.view(torch.int32),
                                              xs.view(torch.int32), ew, sync, amax, n, local_expert_offset, max_tiles,
                                              E=E, E_POW2=triton.next_power_of_2(E), BLOCK_N=bn, TOPK=topk, NP=np2, K=K,
                                              KSPLIT=ksplit, XW_POW2=triton.next_power_of_2(K // 8 // ksplit),
                                              SW_POW2=triton.next_power_of_2(K // 64 // ksplit), TILE_CHUNK=64,
                                              num_warps=4, **_pdl(enable_pdl))
    h = torch.empty((cap, I), dtype=torch.bfloat16, device=dev)
    hq = torch.empty((cap, I // 2), dtype=torch.uint8, device=dev)
    hs = _scale_buffer(max_tiles, bn, I, dev)
    ts2 = torch.empty((cap, ), dtype=torch.float32, device=dev)
    out = torch.empty((cap, H), dtype=torch.bfloat16, device=dev)
    rep_k = BLOCK_K // 64
    stages = max(2, min(8, _SMEM_BUDGET // (128 * BLOCK_K // 2 + bn * BLOCK_K // 2 + 2 * rep_k * 512)))
    cw = min(I, max(128, 4096 // bn))
    assert I % cw == 0
    d = TensorDescriptor.from_tensor
    sd = lambda t, rows: d(t.contiguous().view(1, rows // 128, -1, 2, 256), [1, 1, rep_k, 2, 256])
    a1 = d(gemm1_weights.contiguous().view(E * two_i, half_k), [128, BLOCK_K // 2])
    a1s = sd(gemm1_weights_scale, E * two_i)
    b1, b1s = d(xq, [bn, BLOCK_K // 2]), sd(xs, max_tiles * 128)
    a2, a2s = d(gemm2_weights.contiguous().view(E * H, -1), [128, BLOCK_K // 2]), sd(gemm2_weights_scale, E * H)
    b2, b2s = d(hq, [bn, BLOCK_K // 2]), sd(hs, max_tiles * 128)
    grid = (min(_num_sms(dev.index), max_tiles * (two_i + H) // 128), )
    # NP: one compiled variant for every decode batch up to 64 tokens at top-8 (the producer's slot histogram).
    _routed_moe_kernel[grid](a1, a1s, b1, b1s, a2, a2s, b2, b2s, packed, n,
                             local_expert_offset, src_row, tile_expert, num_tiles, _routed_claims(dev), sync, amax,
                             _f32(per_token_scale), _f32(output1_scale_gate_scalar), _f32(output1_scale_scalar),
                             _f32(output2_scale_scalar), h, hq, hs.view(torch.int32), ts2, out, E=E,
                             E_POW2=triton.next_power_of_2(E), NP=max(512, np2), R1=two_i, R2=H, K1=K, K2=I, BLOCK_N=bn,
                             BLOCK_K=BLOCK_K, NUM_STAGES=stages, NUM_ACC=2, CW=cw, num_warps=4,
                             SPIN_LIMIT=_spin_limit(), **(_pdl(enable_pdl) or dict(PDL=False)))
    return out, ew, row_of_slot
