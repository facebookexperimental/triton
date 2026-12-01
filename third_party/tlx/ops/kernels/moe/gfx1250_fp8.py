# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Scalar-scaled FP8 routed MoE on gfx1250 with shape-specific WMMA pipelines.

The GEMM schedule and SiLU/FP8 operation boundaries follow the validated
``third_party/amd/python/examples/gluon/moe_cdna5.py`` baseline schedule.
This implementation owns GPU routing and scratch allocations and has no dependency
on examples, experimental runners, or triton_kernels. Model weights are consumed
on every invocation, so graph replay observes updated weight contents as well as
updated activations, route IDs and router weights.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tl_libdevice
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.amd.cdna5 import tdm
from triton.experimental.gluon.language.extra import libdevice

from ..._catalog import InvalidInput


@triton.constexpr_function
def _route_pad_extent(pad):
    # Frameworks may replace triton.next_power_of_2 with a host-only helper.
    return 1 << (pad - 1).bit_length()


@triton.jit
def _pack_weights(W, Packed, D: tl.constexpr, I: tl.constexpr, E: tl.constexpr, ROWS: tl.constexpr,
                  BLOCK: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pair = rows % (2 * I)
    source = rows // (2 * I) * (2 * I) + pair // 2 + (pair % 2) * I
    mask = (rows[:, None] < E * 2 * I) & (cols[None, :] < D)
    value = tl.load(W + source[:, None] * D + cols[None, :], mask, other=0)
    tl.store(Packed + rows[:, None] * D + cols[None, :], value, mask)


def _interleave_weights(w13, out=None):
    e, two_i, d = w13.shape
    if d == 8192:
        rows, block, warps = 64, 256, 8
    elif d == 4096:
        rows, block, warps = 4, 4096, 8
    elif d == 1024:
        rows, block, warps = 16, 1024, 8
    else:
        rows, block, warps = 16, 256, 4
    if out is None:
        out = torch.empty_like(w13)
    _pack_weights[(triton.cdiv(e * two_i, rows), triton.cdiv(d, block))](w13.view(torch.uint8), out.view(torch.uint8),
                                                                         d, two_i // 2, e, rows, block, num_warps=warps)
    return out


@triton.jit
def _route(Ids, Gather, Inverse, Tiles, R: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr, START: tl.constexpr,
           PAD: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr, HIST: tl.constexpr, TILE_BLOCK: tl.constexpr,
           TILE_M: tl.constexpr = 64):
    expert = tl.program_id(0)
    slots = tl.arange(0, BLOCK)
    # Compare in int64 before narrowing: sentinel / remote IDs must not wrap into a local expert.
    ids = tl.load(Ids + slots, slots < R, other=-1).to(tl.int64) - START
    local = (slots < R) & (ids >= 0) & (ids < E)
    hist = tl.histogram(tl.where(local, ids, E).to(tl.int32), HIST)
    experts = tl.arange(0, HIST)
    start = tl.sum(tl.where(experts < expert, hist, 0))
    total = tl.sum(tl.where(experts < E, hist, 0))
    mask = local & (ids == expert)
    count = tl.sum(mask.to(tl.int32))
    within = tl.cumsum(mask.to(tl.int32)) - 1
    tl.store(Gather + start + within, slots // TOPK, mask)
    tl.store(Inverse + slots, start + within, mask)
    if expert == 0:
        tl.store(Tiles + CAP * 4, total)
        tl.store(Inverse + slots, -1, (slots < R) & ~local)
        rows = tl.arange(0, _route_pad_extent(PAD))
        tl.store(Gather + rows, 0, (rows >= total) & (rows < PAD))
    blocks = tl.cdiv(hist, TILE_M)
    tile_start = tl.sum(tl.where(experts < expert, blocks, 0))
    tile_total = tl.sum(tl.where(experts < E, blocks, 0))
    tiles = tl.arange(0, TILE_BLOCK)
    valid = tiles < tl.cdiv(count, TILE_M)
    base = Tiles + (tile_start + tiles) * 4
    tl.store(base, expert, valid)
    tl.store(base + 1, start, valid)
    tl.store(base + 2, count, valid)
    tl.store(base + 3, tiles * TILE_M, valid)
    if expert == 0:
        tail = (tiles >= tile_total) & (tiles < CAP)
        tl.store(Tiles + tiles * 4, -1, tail)


@triton.jit
def _route_counts(Ids, Counts, R: tl.constexpr, E: tl.constexpr, START: tl.constexpr, BLOCK: tl.constexpr,
                  HIST: tl.constexpr):
    chunk = tl.program_id(0)
    slots = chunk * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(Ids + slots, slots < R, other=-1).to(tl.int64) - START
    local = (slots < R) & (ids >= 0) & (ids < E)
    hist = tl.histogram(tl.where(local, ids, E).to(tl.int32), HIST)
    experts = tl.arange(0, HIST)
    tl.store(Counts + chunk * HIST + experts, hist)


@triton.jit
def _route_scatter(Ids, Counts, Gather, Inverse, Tiles, R: tl.constexpr, TOPK: tl.constexpr, E: tl.constexpr,
                   START: tl.constexpr, PAD: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr, HIST: tl.constexpr,
                   CHUNKS: tl.constexpr, CHUNK_BLOCK: tl.constexpr, TILE_BLOCK: tl.constexpr,
                   TILE_M: tl.constexpr = 64):
    chunk = tl.program_id(0)
    expert = tl.program_id(1)
    chunks = tl.arange(0, CHUNK_BLOCK)
    experts = tl.arange(0, HIST)
    counts = tl.load(Counts + chunks[:, None] * HIST + experts[None, :], chunks[:, None] < CHUNKS, other=0)
    hist = tl.sum(counts, axis=0)
    start = tl.sum(tl.where(experts < expert, hist, 0))
    total = tl.sum(tl.where(experts < E, hist, 0))
    count = tl.sum(tl.where(experts == expert, hist, 0))
    chunk_prefix = tl.sum(tl.sum(tl.where((chunks[:, None] < chunk) & (experts[None, :] == expert), counts, 0), axis=0),
                          axis=0)
    slots = chunk * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(Ids + slots, slots < R, other=-1).to(tl.int64) - START
    local = (slots < R) & (ids >= 0) & (ids < E)
    mask = local & (ids == expert)
    within = tl.cumsum(mask.to(tl.int32)) - 1
    row = start + chunk_prefix + within
    tl.store(Gather + row, slots // TOPK, mask)
    tl.store(Inverse + slots, row, mask)
    if expert == 0:
        tl.store(Inverse + slots, -1, (slots < R) & ~local)
        # Cover padding in parallel, including the extra gather tile.
        rows = chunk * BLOCK + tl.arange(0, BLOCK)
        tl.store(Gather + rows, 0, (rows >= total) & (rows < PAD))
        if chunk == CHUNKS - 1:
            tail_rows = CHUNKS * BLOCK + tl.arange(0, BLOCK)
            tl.store(Gather + tail_rows, 0, (tail_rows >= total) & (tail_rows < PAD))
            tl.store(Tiles + CAP * 4, total)
    if chunk == 0:
        blocks = tl.cdiv(hist, TILE_M)
        tile_start = tl.sum(tl.where(experts < expert, blocks, 0))
        tile_total = tl.sum(tl.where(experts < E, blocks, 0))
        tiles = tl.arange(0, TILE_BLOCK)
        valid = tiles < tl.cdiv(count, TILE_M)
        base = Tiles + (tile_start + tiles) * 4
        tl.store(base, expert, valid)
        tl.store(base + 1, start, valid)
        tl.store(base + 2, count, valid)
        tl.store(base + 3, tiles * TILE_M, valid)
        if expert == 0:
            tl.store(Tiles + tiles * 4, -1, (tiles >= tile_total) & (tiles < CAP))


def _chunked_routes(ids, gather, inverse, tiles, experts, expert_start, *, chunk_size=128, tile_m=64):
    """Stable expert grouping: chunk histograms, then prefix-based scatter without atomics."""
    routes = ids.numel()
    hist = triton.next_power_of_2(experts + 1)
    chunks = triton.cdiv(routes, chunk_size)
    counts = torch.empty((chunks, hist), device=ids.device, dtype=torch.int32)
    _route_counts[(chunks, )](ids, counts, routes, experts, expert_start, chunk_size, hist, num_warps=4)
    cap = tiles.shape[0] - 1
    _route_scatter[(chunks, experts)](ids, counts, gather, inverse, tiles, routes, ids.shape[1], experts, expert_start,
                                      gather.numel(), cap, chunk_size, hist, chunks, triton.next_power_of_2(chunks),
                                      triton.next_power_of_2(cap), tile_m, num_warps=4)


@gluon.jit
def _loads(XDesc, WDesc, XBuf, WBuf, GatherRows, Index, PRED, GATHER: gl.constexpr, BK: gl.constexpr = 256,
           STAGES: gl.constexpr = 2):
    if GATHER:
        desc = tdm.update_tensor_descriptor(XDesc, add_offsets=[0, Index * BK], pred=PRED, clamp_bounds=True)
        tdm.async_gather(desc, GatherRows, XBuf.index(Index % STAGES))
    else:
        tdm.async_load(XDesc, [0, Index * BK], XBuf.index(Index % STAGES), pred=PRED)
    tdm.async_load(WDesc, [0, Index * BK], WBuf.index(Index % STAGES), pred=PRED)


@gluon.jit
def _project_acc(XBuf, WBuf, Index, Acc, WARPS: gl.constexpr, STAGES: gl.constexpr):
    mma: gl.constexpr = _dense_mma(WARPS)
    a = XBuf.index(Index % STAGES).load(gl.DotOperandLayout(0, mma, 16))
    b = WBuf.index(Index % STAGES).permute([1, 0]).load(gl.DotOperandLayout(1, mma, 16))
    zero = 0
    zero = zero.to(gl.uint8)
    return gl.amd.cdna5.wmma_scaled(a, zero, "e4m3", b, zero, "e4m3", Acc)


@gluon.jit
def _project(X, W, Gather, Tiles, Y, M: gl.constexpr, K: gl.constexpr, N: gl.constexpr, PAD: gl.constexpr,
             S: gl.constexpr, SH: gl.constexpr, GATE_UP: gl.constexpr, WARPS: gl.constexpr = 4,
             SWIZZLE: gl.constexpr = 1, BM: gl.constexpr = 64, BN: gl.constexpr = 128, BK: gl.constexpr = 256,
             STAGES: gl.constexpr = 2, GROUP: gl.constexpr = 0):
    # Gather remains a 64-row operation. Wider down tiles use contiguous loads
    # and matching routing metadata, with descriptors bounded to the allocation.
    gl.static_assert(not GATE_UP or BM == 64)
    gl.static_assert(STAGES >= 2)
    gl.static_assert(not GATE_UP or (STAGES == 2 and GROUP == 0))
    tile = gl.program_id(0)
    col_tile = gl.program_id(1)
    if SWIZZLE > 1:
        grid_m = gl.num_programs(0)
        domain = grid_m * gl.num_programs(1)
        linear = tile + col_tile * grid_m
        group = linear % SWIZZLE
        linear = group * (domain // SWIZZLE) + gl.minimum(group, domain % SWIZZLE) + linear // SWIZZLE
        tile, col_tile = linear % grid_m, linear // grid_m
    if GROUP > 0:
        grid_m, grid_n = gl.num_programs(0), gl.num_programs(1)
        linear = tile + col_tile * grid_m
        width = GROUP * grid_n
        first_m = linear // width * GROUP
        size_m = gl.minimum(grid_m - first_m, GROUP)
        tile = first_m + (linear % width) % size_m
        col_tile = (linear % width) // size_m
    expert = gl.load(Tiles + tile * 4)
    if expert == -1:
        return
    start = gl.load(Tiles + tile * 4 + 1)
    count = gl.load(Tiles + tile * 4 + 2)
    first = gl.load(Tiles + tile * 4 + 3)
    mma: gl.constexpr = _dense_mma(WARPS)
    x_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[min(BK, 256), 16]], [BM, BK], [1, 0])
    w_shared: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[min(BK, 256), 16]], [BN, BK], [1, 0])
    x_layout: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    w_layout: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    if GATE_UP:
        idx_layout: gl.constexpr = gl.SliceLayout(1, gl.BlockedLayout([BM, 1], [1, 32], [1, WARPS], [1, 0]))
        rows = gl.load(Gather + start + first + gl.arange(0, BM, idx_layout))
        xbase = X
    else:
        rows = gl.constexpr(0)
        xbase = X + (start + first) * K
    xd = tdm.make_tensor_descriptor(xbase, (M if GATE_UP else PAD - start - first, K), (K, 1), (BM, BK), x_shared)
    wd = tdm.make_tensor_descriptor(W + expert * N * K + col_tile * BN * K, (N, K), (K, 1), (BN, BK), w_shared)
    xb = gl.allocate_shared_memory(X.dtype.element_ty, [STAGES, BM, BK], x_shared)
    wb = gl.allocate_shared_memory(W.dtype.element_ty, [STAGES, BN, BK], w_shared)
    acc = gl.zeros((BM, BN), gl.float32, mma)
    if STAGES == 2 and GROUP == 0:
        _loads(xd, wd, xb, wb, rows, 0, True, GATE_UP, BK)
        for i in range(K // BK):
            _loads(xd, wd, xb, wb, rows, i + 1, i + 1 < K // BK, GATE_UP, BK)
            tdm.async_wait(2)
            a = xb.index(i % 2).load(x_layout)
            b = wb.index(i % 2).permute([1, 0]).load(w_layout)
            zero = 0
            zero = zero.to(gl.uint8)
            acc = gl.amd.cdna5.wmma_scaled(a, zero, "e4m3", b, zero, "e4m3", acc)
    else:
        STEPS: gl.constexpr = K // BK
        WARM: gl.constexpr = min(STAGES - 1, STEPS)
        MAIN: gl.constexpr = max(STEPS - STAGES + 1, 0)
        for prefetch in gl.static_range(WARM):
            _loads(xd, wd, xb, wb, rows, prefetch, True, False, BK, STAGES)
        for part in range(MAIN):
            _loads(xd, wd, xb, wb, rows, part + STAGES - 1, True, False, BK, STAGES)
            tdm.async_wait(2 * (STAGES - 1))
            acc = _project_acc(xb, wb, part, acc, WARPS, STAGES)
        # Drain only the valid prefetched tiles, preserving the ordered K sum.
        for tail in gl.static_range(WARM):
            tdm.async_wait(2 * (WARM - tail - 1))
            acc = _project_acc(xb, wb, MAIN + tail, acc, WARPS, STAGES)
    acc = acc + 0.0
    if GATE_UP:
        gate, up = gl.split(gl.reshape(acc, (BM, BN // 2, 2)))
        gate = gate * S
        up = up * S
        silu = gl.div_rn(gate, 1.0 + libdevice.exp(-gate))
        value = gl.div_rn(silu * up, SH)
        WIDTH: gl.constexpr = BN // 2
        # Same store layout as the example's get_blocked_layout([64,64], FP8).
        store_layout: gl.constexpr = gl.BlockedLayout([1, max(BN // 16, 4)], [4, 8], [WARPS // 2, 2], [1, 0])
    else:
        value = acc * S
        WIDTH: gl.constexpr = BN
        store_layout: gl.constexpr = gl.BlockedLayout([1, max(BN // 16, 4)], [4, 8], [WARPS // 2, 2], [1, 0])
    value = gl.convert_layout(value.to(Y.dtype.element_ty), store_layout)
    rr = first + gl.arange(0, BM, gl.SliceLayout(1, store_layout))
    cc = col_tile * WIDTH + gl.arange(0, WIDTH, gl.SliceLayout(0, store_layout))
    out_n: gl.constexpr = N // 2 if GATE_UP else N
    offsets = (start + rr[:, None]) * out_n + cc[None, :]
    gl.amd.cdna5.buffer_store(value, Y, offsets, mask=(rr[:, None] < count) & (cc[None, :] < out_n))
    if GATE_UP:
        # The first actual tile owns the tail; no other tile writes these rows.
        if tile == 0:
            # Store the last valid row count, supplied in a reserved metadata word.
            actual = gl.load(Tiles + gl.num_programs(0) * 4)
            for begin in range(actual, PAD, BM):
                pr = begin + gl.arange(0, BM, gl.SliceLayout(1, store_layout))
                gl.amd.cdna5.buffer_store(gl.full((BM, WIDTH), 0, Y.dtype.element_ty,
                                                  store_layout), Y, pr[:, None] * out_n + cc[None, :],
                                          mask=(pr[:, None] < PAD) & (cc[None, :] < out_n))


@gluon.constexpr_function
def _paired_mma(warps, warp_m):
    assert warps == 4 and warp_m == 1
    return gl.amd.AMDWMMALayout(3, True, [[0, 1], [0, 2]], [], [16, 16, 128])


@gluon.jit
def _paired_load(XD, GD, UD, XB, GB, UB, Rows, Index, Pred, BK: gl.constexpr, STAGES: gl.constexpr):
    desc = tdm.update_tensor_descriptor(XD, add_offsets=[0, Index * BK], pred=Pred, clamp_bounds=True)
    tdm.async_gather(desc, Rows, XB.index(Index % STAGES))
    tdm.async_load(GD, [0, Index * BK], GB.index(Index % STAGES), pred=Pred)
    tdm.async_load(UD, [0, Index * BK], UB.index(Index % STAGES), pred=Pred)


@gluon.jit
def _paired_acc(XB, GB, UB, Index, Gate, Up, WARPS: gl.constexpr, WARP_M: gl.constexpr, STAGES: gl.constexpr):
    mma: gl.constexpr = _paired_mma(WARPS, WARP_M)
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    a = XB.index(Index % STAGES).load(al)
    g = GB.index(Index % STAGES).permute([1, 0]).load(bl)
    u = UB.index(Index % STAGES).permute([1, 0]).load(bl)
    zero = 0
    zero = zero.to(gl.uint8)
    Gate = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', g, zero, 'e4m3', Gate)
    Up = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', u, zero, 'e4m3', Up)
    return Gate, Up


@gluon.jit
def _paired_gate(X, W, Gather, Tiles, Y, M: gl.constexpr, K: gl.constexpr, I: gl.constexpr, PAD: gl.constexpr,
                 S: gl.constexpr, SH: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
                 WARPS: gl.constexpr, WARP_M: gl.constexpr, STAGES: gl.constexpr, GROUP: gl.constexpr,
                 SWIZZLE: gl.constexpr):
    grid_m, grid_n = gl.num_programs(0), gl.num_programs(1)
    linear = gl.program_id(0) + gl.program_id(1) * grid_m
    if SWIZZLE > 1:
        domain = grid_m * grid_n
        g = linear % SWIZZLE
        linear = g * (domain // SWIZZLE) + gl.minimum(g, domain % SWIZZLE) + linear // SWIZZLE
    if GROUP > 0:
        width = GROUP * grid_n
        first_m = linear // width * GROUP
        size_m = gl.minimum(grid_m - first_m, GROUP)
        block_m = first_m + (linear % width) % size_m
        col = (linear % width) // size_m
    else:
        block_m, col = linear % grid_m, linear // grid_m
    SUB: gl.constexpr = 64 // BM
    tile, sub = block_m // SUB, block_m % SUB
    expert = gl.load(Tiles + tile * 4)
    if expert == -1: return
    start = gl.load(Tiles + tile * 4 + 1)
    count = gl.load(Tiles + tile * 4 + 2)
    first = gl.load(Tiles + tile * 4 + 3) + sub * BM
    if first >= count: return
    mma: gl.constexpr = _paired_mma(WARPS, WARP_M)
    xs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[min(BK, 256), 16]], [BM, BK], [1, 0])
    ws: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[min(BK, 256), 16]], [BN, BK], [1, 0])
    idx: gl.constexpr = gl.SliceLayout(1, gl.BlockedLayout([BM, 1], [1, 32], [1, WARPS], [1, 0]))
    rows = gl.load(Gather + start + first + gl.arange(0, BM, idx)).to(gl.int16)
    xd = tdm.make_tensor_descriptor(X, (M, K), (K, 1), (BM, BK), xs)
    gd = tdm.make_tensor_descriptor(W + expert * 2 * I * K + col * BN * K, (I, K), (K, 1), (BN, BK), ws)
    ud = tdm.make_tensor_descriptor(W + expert * 2 * I * K + I * K + col * BN * K, (I, K), (K, 1), (BN, BK), ws)
    xb = gl.allocate_shared_memory(X.dtype.element_ty, [STAGES, BM, BK], xs)
    gb = gl.allocate_shared_memory(W.dtype.element_ty, [STAGES, BN, BK], ws)
    ub = gl.allocate_shared_memory(W.dtype.element_ty, [STAGES, BN, BK], ws)
    gate, up = gl.zeros((BM, BN), gl.float32, mma), gl.zeros((BM, BN), gl.float32, mma)
    STEPS: gl.constexpr = K // BK
    WARM: gl.constexpr = min(STAGES - 1, STEPS)
    MAIN: gl.constexpr = max(STEPS - STAGES + 1, 0)
    for prefetch in gl.static_range(WARM):
        _paired_load(xd, gd, ud, xb, gb, ub, rows, prefetch, True, BK, STAGES)
    for part in range(MAIN):
        _paired_load(xd, gd, ud, xb, gb, ub, rows, part + STAGES - 1, True, BK, STAGES)
        tdm.async_wait(3 * (STAGES - 1))
        gate, up = _paired_acc(xb, gb, ub, part, gate, up, WARPS, WARP_M, STAGES)
    for tail in gl.static_range(WARM):
        index = MAIN + tail
        tdm.async_wait(3 * (WARM - tail - 1))
        gate, up = _paired_acc(xb, gb, ub, index, gate, up, WARPS, WARP_M, STAGES)
    gate, up = (gate + 0.0) * S, (up + 0.0) * S
    value = gl.div_rn(gl.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up, SH)
    store: gl.constexpr = gl.BlockedLayout([1, max(BN // 8, 4)], [4, 8], [WARPS // 2, 2], [1, 0])
    value = gl.convert_layout(value.to(Y.dtype.element_ty), store)
    rr = first + gl.arange(0, BM, gl.SliceLayout(1, store))
    cc = col * BN + gl.arange(0, BN, gl.SliceLayout(0, store))
    gl.amd.cdna5.buffer_store(value, Y, (start + rr[:, None]) * I + cc[None, :],
                              mask=(rr[:, None] < count) & (cc[None, :] < I))
    if tile == 0 and sub == 0:
        actual = gl.load(Tiles + (grid_m // SUB) * 4)
        for begin in range(actual, PAD, BM):
            pr = begin + gl.arange(0, BM, gl.SliceLayout(1, store))
            gl.amd.cdna5.buffer_store(gl.full((BM, BN), 0, Y.dtype.element_ty, store), Y, pr[:, None] * I + cc[None, :],
                                      mask=(pr[:, None] < PAD) & (cc[None, :] < I))


@triton.jit
def _combine(Y, Inverse, Weights, Out, H: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.full((BLOCK, ), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        row = tl.load(Inverse + token * TOPK + slot)
        weight = tl.load(Weights + token * TOPK + slot)
        expert = tl.load(Y + tl.maximum(row, 0) * H + cols, (row >= 0) & (cols < H), other=0).to(tl.float32)
        value = value + expert * tl.where(row >= 0, weight, 0)
    tl.store(Out + token * H + cols, value.to(Out.dtype.element_ty), cols < H)


@triton.jit
def _combine_batched(Y, Inverse, Weights, Out, M: tl.constexpr, H: tl.constexpr, TOPK: tl.constexpr, ROWS: tl.constexpr,
                     BLOCK: tl.constexpr):
    tokens = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.full((ROWS, BLOCK), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        index = tokens * TOPK + slot
        row = tl.load(Inverse + index, tokens < M, other=-1)
        local = (tokens < M) & (row >= 0)
        weight = tl.load(Weights + index, tokens < M, other=0)
        expert = tl.load(Y + tl.maximum(row, 0)[:, None] * H + cols[None, :], local[:, None] & (cols[None, :] < H),
                         other=0).to(tl.float32)
        # Preserve BF16 expert rounding and FP32 accumulation in route-slot order.
        value = value + expert * tl.where(local, weight, 0)[:, None]
    tl.store(Out + tokens[:, None] * H + cols[None, :], value.to(Out.dtype.element_ty),
             (tokens[:, None] < M) & (cols[None, :] < H))


def _run_combine(down, inverse, weights, out, m, d, i, h, experts, topk):
    config = {
        (8192, 256, 256, 256, 4, 2): (16, 128, 2),
        (16384, 256, 256, 256, 4, 2): (8, 128, 2),
        (128, 8192, 2048, 8192, 8, 2): (1, 4096, 4),
        (512, 8192, 2048, 8192, 8, 2): (1, 4096, 8),
        (2048, 8192, 2048, 8192, 8, 2): (1, 8192, 8),
        (2048, 4096, 8192, 4096, 16, 2): (1, 2048, 2),
        (2048, 1024, 2048, 1024, 8, 4): (8, 128, 4),
        (8192, 1024, 2048, 1024, 8, 4): (8, 128, 2),
    }.get((m, d, i, h, experts, topk), (1, 256, 4))
    if 384 <= m <= 640 and (d, i, h, experts, topk) == (8192, 2048, 8192, 8, 2):
        config = (1, 4096, 8)
    elif 1536 <= m <= 2560 and (d, i, h, experts, topk) == (8192, 2048, 8192, 8, 2):
        config = (1, 8192, 8)
    elif 1536 <= m <= 2560 and (d, i, h, experts, topk) == (4096, 8192, 4096, 16, 2):
        config = (1, 2048, 2)
    elif (d, i, h, experts, topk) == (1024, 2048, 1024, 8, 4):
        if 1536 <= m <= 2560:
            config = (8, 128, 4)
        elif 6144 <= m <= 8192:
            config = (8, 128, 2)
    elif (d, i, h, experts, topk) == (256, 256, 256, 4, 2):
        if 12288 <= m <= 16384:
            config = (8, 128, 2)
    rows, block, warps = config
    if rows == 1:
        _combine[(m, triton.cdiv(h, block))](down, inverse, weights, out, h, topk, block, num_warps=warps,
                                             enable_fp_fusion=False)
    else:
        _combine_batched[(triton.cdiv(m, rows), triton.cdiv(h, block))](down, inverse, weights, out, m, h, topk, rows,
                                                                        block, num_warps=warps, enable_fp_fusion=False)


@gluon.constexpr_function
def _dense_mma(warps):
    bases = [[0, 1], [1, 0]] if warps == 4 else [[0, 1], [0, 2], [1, 0]]
    return gl.amd.AMDWMMALayout(3, True, bases, [], [16, 16, 128])


def _decode_dense_schedule(bm, gate, down, *, active=False):
    fields = ('bn', 'bk', 'warps', 'stages')
    return tuple(dict(zip(fields, q), bm=bm, active=active) for q in (gate, down))


def _pick_dense(m, d, i, h, experts, topk):
    shape = (d, i, h, experts, topk)
    if 1 <= m <= 128 and shape == (256, 256, 256, 4, 2):
        return _decode_dense_schedule(32, (32, 256, 4), (64, 256, 4))
    if 5 <= m <= 128 and shape == (512, 768, 512, 8, 2):
        if m <= 16:
            return _decode_dense_schedule(16, (32, 256, 4), (32, 256, 4))
        return _decode_dense_schedule(32 if m <= 32 else 64, (64, 256, 4), (64, 256, 4))
    if 1 <= m <= 64 and shape == (1024, 2048, 1024, 8, 4):
        if m == 1:
            return _decode_dense_schedule(16, (64, 256, 4, 2), (32, 512, 2, 4), active=True)
        if m <= 4:
            return _decode_dense_schedule(16, (32, 256, 2, 2), (32, 256, 2, 4), active=True)
        if m <= 32:
            return _decode_dense_schedule(16 if m <= 16 else 32, (64, 256, 4, 2), (64, 256, 2, 4), active=True)
        return _decode_dense_schedule(64, (64, 256, 4), (64, 256, 4))
    if 1 <= m <= 24 and shape == (4096, 8192, 4096, 16, 2):
        if m == 1:
            return _decode_dense_schedule(16, (64, 256, 2, 2), (32, 512, 2, 3), active=True)
        if m <= 3:
            return _decode_dense_schedule(16, (64, 256, 4), (64, 256, 2), active=True)
        if m <= 7:
            return _decode_dense_schedule(16, (64, 256, 4), (128, 256, 2), active=True)
        if m <= 16:
            return _decode_dense_schedule(16, (32, 256, 2, 3), (64, 256, 4, 3), active=True)
        return _decode_dense_schedule(32, (128, 256, 4), (128, 256, 2), active=True)
    if 1 <= m <= 32 and shape == (8192, 2048, 8192, 8, 2):
        if m == 1:
            return _decode_dense_schedule(16, (16, 512, 1, 4), (64, 256, 2, 4), active=True)
        if m <= 6:
            return _decode_dense_schedule(16, (32, 256, 2, 3), (128, 256, 2, 2), active=True)
        return _decode_dense_schedule(16 if m <= 16 else 32, (64, 256, 2), (64, 256, 2), active=True)
    return None


@gluon.jit
def _dense_load(XDesc, GDesc, UDesc, XBuf, GBuf, UBuf, First, Index, Pred, BK: gl.constexpr, GATE_UP: gl.constexpr):
    tdm.async_load(XDesc, [First, Index * BK], XBuf.index(Index % 2), pred=Pred)
    tdm.async_load(GDesc, [0, Index * BK], GBuf.index(Index % 2), pred=Pred)
    if GATE_UP:
        tdm.async_load(UDesc, [0, Index * BK], UBuf.index(Index % 2), pred=Pred)


@gluon.jit
def _dense_project(X, W, Y, M: gl.constexpr, K: gl.constexpr, N: gl.constexpr, S: gl.constexpr, SH: gl.constexpr,
                   GATE_UP: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, WARPS: gl.constexpr):
    expert = gl.program_id(0) // gl.cdiv(M, BM)
    first = gl.program_id(0) % gl.cdiv(M, BM) * BM
    col = gl.program_id(1)
    mma: gl.constexpr = _dense_mma(WARPS)
    xs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BK, 16]], [BM, BK], [1, 0])
    ws: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BK, 16]], [BN, BK], [1, 0])
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    if GATE_UP:
        xbase = X
        wbase = W + expert * (2 * N * K) + col * BN * K
    else:
        xbase = X + expert * M * K
        wbase = W + expert * N * K + col * BN * K
    xd = tdm.make_tensor_descriptor(xbase, (M, K), (K, 1), (BM, BK), xs)
    gd = tdm.make_tensor_descriptor(wbase, (N, K), (K, 1), (BN, BK), ws)
    xb = gl.allocate_shared_memory(X.dtype.element_ty, [2, BM, BK], xs)
    gb = gl.allocate_shared_memory(W.dtype.element_ty, [2, BN, BK], ws)
    if GATE_UP:
        ud = tdm.make_tensor_descriptor(wbase + N * K, (N, K), (K, 1), (BN, BK), ws)
        ub = gl.allocate_shared_memory(W.dtype.element_ty, [2, BN, BK], ws)
    else:
        ud = None
        ub = None
    _dense_load(xd, gd, ud, xb, gb, ub, first, 0, True, BK, GATE_UP)
    acc = gl.zeros((BM, BN), gl.float32, mma)
    up = gl.zeros((BM, BN), gl.float32, mma)
    for part in range(K // BK):
        _dense_load(xd, gd, ud, xb, gb, ub, first, part + 1, part + 1 < K // BK, BK, GATE_UP)
        tdm.async_wait(3 if GATE_UP else 2)
        a = xb.index(part % 2).load(al)
        b = gb.index(part % 2).permute([1, 0]).load(bl)
        zero = 0
        zero = zero.to(gl.uint8)
        acc = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', b, zero, 'e4m3', acc)
        if GATE_UP:
            u = ub.index(part % 2).permute([1, 0]).load(bl)
            up = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', u, zero, 'e4m3', up)
    value = (acc + 0.0) * S
    if GATE_UP:
        up = (up + 0.0) * S
        value = gl.div_rn(gl.div_rn(value, 1.0 + libdevice.exp(-value)) * up, SH)
    store: gl.constexpr = gl.BlockedLayout([1, max(BN // (8 if GATE_UP else 16), 4)], [4, 8], [WARPS // 2, 2], [1, 0])
    value = gl.convert_layout(value.to(Y.dtype.element_ty), store)
    rows = first + gl.arange(0, BM, gl.SliceLayout(1, store))
    cols = col * BN + gl.arange(0, BN, gl.SliceLayout(0, store))
    gl.amd.cdna5.buffer_store(value, Y, (expert * M + rows[:, None]) * N + cols[None, :],
                              mask=(rows[:, None] < M) & (cols[None, :] < N))


@gluon.jit
def _decode_prefetch(XD, GD, UD, XB, GB, UB, First, Index, BK: gl.constexpr, STAGES: gl.constexpr,
                     GATE_UP: gl.constexpr):
    tdm.async_load(XD, [First, Index * BK], XB.index(Index % STAGES))
    tdm.async_load(GD, [0, Index * BK], GB.index(Index % STAGES))
    if GATE_UP:
        tdm.async_load(UD, [0, Index * BK], UB.index(Index % STAGES))


@gluon.jit
def _decode_mma(XB, GB, UB, Acc, Up, Index, Mma: gl.constexpr, STAGES: gl.constexpr, GATE_UP: gl.constexpr):
    a = XB.index(Index % STAGES).load(gl.DotOperandLayout(0, Mma, 16))
    b = GB.index(Index % STAGES).permute([1, 0]).load(gl.DotOperandLayout(1, Mma, 16))
    zero = 0
    zero = zero.to(gl.uint8)
    Acc = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', b, zero, 'e4m3', Acc)
    if GATE_UP:
        u = UB.index(Index % STAGES).permute([1, 0]).load(gl.DotOperandLayout(1, Mma, 16))
        Up = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', u, zero, 'e4m3', Up)
    return Acc, Up


@gluon.jit
def _decode_experts_project(X, W, Ids, Y, M: gl.constexpr, K: gl.constexpr, N: gl.constexpr, S: gl.constexpr,
                            SH: gl.constexpr, GATE_UP: gl.constexpr, E: gl.constexpr, TOPK: gl.constexpr,
                            START: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
                            WARPS: gl.constexpr, STAGES: gl.constexpr = 2, PIPELINED: gl.constexpr = False):
    item = gl.program_id(0) // gl.cdiv(M, BM)
    first = gl.program_id(0) % gl.cdiv(M, BM) * BM
    col = gl.program_id(1)
    route_layout: gl.constexpr = gl.BlockedLayout([1], [32], [WARPS], [0])
    if M * TOPK < E:
        expert = gl.load(Ids + item).to(gl.int64) - START
        if (expert < 0) | (expert >= E):
            return
        earlier = gl.arange(0, BM * TOPK, route_layout)
        prior = gl.load(Ids + earlier, earlier < item, other=-1).to(gl.int64) - START
        duplicate = gl.sum(((prior == expert) & (earlier < item)).to(gl.int32), 0)
        if duplicate != 0:
            return
    else:
        expert = item
        slots = gl.arange(0, BM * TOPK, route_layout)
        token_rows = first + slots // TOPK
        routed = gl.load(Ids + token_rows * TOPK + slots % TOPK, token_rows < M, other=-1).to(gl.int64) - START
        needed = gl.sum(((routed == expert) & (token_rows < M)).to(gl.int32), 0)
        if needed == 0:
            return
    # The range checks above establish a local expert. Buffer stores require
    # 32-bit element offsets; keep global IDs wide until after validation.
    expert = expert.to(gl.int32)
    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        3, True,
        [] if WARPS == 1 else [[0, 1]] if WARPS == 2 else [[0, 1], [0, 2]] if WARPS == 4 else [[0, 1], [0, 2], [0, 4]],
        [], [16, 16, 128])
    xs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BK, 16]], [BM, BK], [1, 0])
    ws: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BK, 16]], [BN, BK], [1, 0])
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    if GATE_UP:
        xbase = X
        wbase = W + expert * (2 * N * K) + col * BN * K
    else:
        xbase = X + expert * M * K
        wbase = W + expert * N * K + col * BN * K
    xd = tdm.make_tensor_descriptor(xbase, (M, K), (K, 1), (BM, BK), xs)
    gd = tdm.make_tensor_descriptor(wbase, (N, K), (K, 1), (BN, BK), ws)
    xb = gl.allocate_shared_memory(X.dtype.element_ty, [STAGES, BM, BK], xs)
    gb = gl.allocate_shared_memory(W.dtype.element_ty, [STAGES, BN, BK], ws)
    if GATE_UP:
        ud = tdm.make_tensor_descriptor(wbase + N * K, (N, K), (K, 1), (BN, BK), ws)
        ub = gl.allocate_shared_memory(W.dtype.element_ty, [STAGES, BN, BK], ws)
    else:
        ud = None
        ub = None
    gl.static_assert(PIPELINED or STAGES == 2)
    if PIPELINED:
        acc = gl.zeros((BM, BN), gl.float32, mma)
        up = gl.zeros((BM, BN), gl.float32, mma)
        STEPS: gl.constexpr = K // BK
        WARM: gl.constexpr = min(STAGES - 1, STEPS)
        MAIN: gl.constexpr = max(STEPS - STAGES + 1, 0)
        for prefetch in gl.static_range(WARM):
            _decode_prefetch(xd, gd, ud, xb, gb, ub, first, prefetch, BK, STAGES, GATE_UP)
        for part in range(MAIN):
            _decode_prefetch(xd, gd, ud, xb, gb, ub, first, part + STAGES - 1, BK, STAGES, GATE_UP)
            tdm.async_wait((3 if GATE_UP else 2) * (STAGES - 1))
            acc, up = _decode_mma(xb, gb, ub, acc, up, part, mma, STAGES, GATE_UP)
        # Drain only valid prefetched tiles, keeping the ordered K sum.
        for tail in gl.static_range(WARM):
            tdm.async_wait((3 if GATE_UP else 2) * (WARM - tail - 1))
            acc, up = _decode_mma(xb, gb, ub, acc, up, MAIN + tail, mma, STAGES, GATE_UP)
    else:
        _dense_load(xd, gd, ud, xb, gb, ub, first, 0, True, BK, GATE_UP)
        acc = gl.zeros((BM, BN), gl.float32, mma)
        up = gl.zeros((BM, BN), gl.float32, mma)
        for part in range(K // BK):
            _dense_load(xd, gd, ud, xb, gb, ub, first, part + 1, part + 1 < K // BK, BK, GATE_UP)
            tdm.async_wait(3 if GATE_UP else 2)
            a = xb.index(part % 2).load(al)
            b = gb.index(part % 2).permute([1, 0]).load(bl)
            zero = 0
            zero = zero.to(gl.uint8)
            acc = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', b, zero, 'e4m3', acc)
            if GATE_UP:
                u = ub.index(part % 2).permute([1, 0]).load(bl)
                up = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', u, zero, 'e4m3', up)
    value = (acc + 0.0) * S
    if GATE_UP:
        up = (up + 0.0) * S
        value = gl.div_rn(gl.div_rn(value, 1.0 + libdevice.exp(-value)) * up, SH)
    store: gl.constexpr = gl.BlockedLayout([1, max(BN // (8 if GATE_UP else 16), 4)], [4, 8],
                                           [max(WARPS // 2, 1), min(WARPS, 2)], [1, 0])
    value = gl.convert_layout(value.to(Y.dtype.element_ty), store)
    rows = first + gl.arange(0, BM, gl.SliceLayout(1, store))
    cols = col * BN + gl.arange(0, BN, gl.SliceLayout(0, store))
    gl.amd.cdna5.buffer_store(value, Y, (expert * M + rows[:, None]) * N + cols[None, :],
                              mask=(rows[:, None] < M) & (cols[None, :] < N))


@gluon.jit
def _dense_fused_project(X, W1, W2, Y, Hidden, M: gl.constexpr, D: gl.constexpr, I: gl.constexpr, H: gl.constexpr,
                         S1: gl.constexpr, SH: gl.constexpr, S2: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                         WARP_M: gl.constexpr, STORE_N: gl.constexpr, DEBUG: gl.constexpr,
                         OVERLAP: gl.constexpr = False):
    gl.static_assert(D == 256 and I == 256)
    expert = gl.program_id(0) // gl.cdiv(M, BM)
    first = gl.program_id(0) % gl.cdiv(M, BM) * BM
    col = gl.program_id(1) * BN
    gl.static_assert(WARP_M == 1)
    mma: gl.constexpr = gl.amd.AMDWMMALayout(3, True, [[0, 1], [0, 2]], [], [16, 16, 128])
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    xs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [BM, D], [1, 0])
    gs: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [I, D], [1, 0])
    ds: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[256, 16]], [BN, I], [1, 0])
    xd = tdm.make_tensor_descriptor(X, (M, D), (D, 1), (BM, D), xs)
    gd = tdm.make_tensor_descriptor(W1 + expert * 2 * I * D, (I, D), (D, 1), (I, D), gs)
    ud = tdm.make_tensor_descriptor(W1 + (expert * 2 + 1) * I * D, (I, D), (D, 1), (I, D), gs)
    dd = tdm.make_tensor_descriptor(W2 + expert * H * I + col * I, (H, I), (I, 1), (BN, I), ds)
    xb = gl.allocate_shared_memory(X.dtype.element_ty, [BM, D], xs)
    gb = gl.allocate_shared_memory(W1.dtype.element_ty, [I, D], gs)
    ub = gl.allocate_shared_memory(W1.dtype.element_ty, [I, D], gs)
    db = gl.allocate_shared_memory(W2.dtype.element_ty, [BN, I], ds)
    tdm.async_load(xd, [first, 0], xb)
    tdm.async_load(gd, [0, 0], gb)
    tdm.async_load(ud, [0, 0], ub)
    tdm.async_load(dd, [0, 0], db)
    tdm.async_wait(1 if OVERLAP else 0)
    a = xb.load(al)
    b = gb.permute([1, 0]).load(bl)
    u = ub.permute([1, 0]).load(bl)
    zero = 0
    zero = zero.to(gl.uint8)
    gate = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', b, zero, 'e4m3', gl.zeros((BM, I), gl.float32, mma))
    up = gl.amd.cdna5.wmma_scaled(a, zero, 'e4m3', u, zero, 'e4m3', gl.zeros((BM, I), gl.float32, mma))
    gate, up = (gate + 0.0) * S1, (up + 0.0) * S1
    hidden = gl.div_rn(gl.div_rn(gate, 1.0 + libdevice.exp(-gate)) * up, SH).to(X.dtype.element_ty)
    if DEBUG:
        if col == 0:
            hs: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
            hv = gl.convert_layout(hidden, hs)
            hr = first + gl.arange(0, BM, gl.SliceLayout(1, hs))
            hc = gl.arange(0, I, gl.SliceLayout(0, hs))
            gl.amd.cdna5.buffer_store(hv, Hidden, (expert * M + hr[:, None]) * I + hc[None, :], mask=hr[:, None] < M)
    a2 = gl.convert_layout(hidden, al)
    if OVERLAP:
        tdm.async_wait(0)
    b2 = db.permute([1, 0]).load(bl)
    result = gl.amd.cdna5.wmma_scaled(a2, zero, 'e4m3', b2, zero, 'e4m3', gl.zeros((BM, BN), gl.float32, mma))
    store: gl.constexpr = gl.BlockedLayout([1, max(BN // 16, 4)], [4, 8], [4 // STORE_N, STORE_N], [1, 0])
    result = gl.convert_layout(((result + 0.0) * S2).to(Y.dtype.element_ty), store)
    rr = first + gl.arange(0, BM, gl.SliceLayout(1, store))
    cc = col + gl.arange(0, BN, gl.SliceLayout(0, store))
    gl.amd.cdna5.buffer_store(result, Y, (expert * M + rr[:, None]) * H + cc[None, :],
                              mask=(rr[:, None] < M) & (cc[None, :] < H))


@triton.jit
def _dense_combine(Y, Ids, Weights, Out, M: tl.constexpr, H: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr,
                   START: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.full((BLOCK, ), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        expert = tl.load(Ids + token * TOPK + slot).to(tl.int64) - START
        local = (expert >= 0) & (expert < E)
        row = tl.where(local, expert, 0).to(tl.int32) * M + token
        weight = tl.load(Weights + token * TOPK + slot)
        y = tl.load(Y + row * H + cols, local & (cols < H), other=0).to(tl.float32)
        value = value + y * tl.where(local, weight, 0)
    tl.store(Out + token * H + cols, value.to(Out.dtype.element_ty), cols < H)


# Grouped program ordering follows AITER ccc3356b03f1da6dc09ef50055b85f752fbd95b4
# aiter/ops/triton/_triton_kernels/moe/moe_op_gemm_a8w8.py (MIT).
@triton.jit
def _compiled_project(X, W, Gather, Tiles, Y, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, PAD: tl.constexpr,
                      S: tl.constexpr, SH: tl.constexpr, GATE_UP: tl.constexpr, RAW: tl.constexpr, BM: tl.constexpr,
                      BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, SWIZZLE: tl.constexpr,
                      BASE: tl.constexpr):
    grid_m = tl.num_programs(0)
    linear = tl.program_id(0) + tl.program_id(1) * grid_m
    grid_n = tl.num_programs(1)
    if SWIZZLE > 1:
        domain = grid_m * grid_n
        group = linear % SWIZZLE
        linear = group * (domain // SWIZZLE) + tl.minimum(group, domain % SWIZZLE) + linear // SWIZZLE
    if GROUP > 0:
        width = GROUP * grid_n
        group_id = linear // width
        first_m = group_id * GROUP
        size_m = tl.minimum(grid_m - first_m, GROUP)
        pid_m = first_m + (linear % width) % size_m
        col = (linear % width) // size_m
    else:
        pid_m, col = linear % grid_m, linear // grid_m
    tl.static_assert(BASE == BM)
    tile = pid_m
    expert = tl.load(Tiles + tile * 4)
    if expert == -1: return
    start = tl.load(Tiles + tile * 4 + 1)
    count = tl.load(Tiles + tile * 4 + 2)
    first = tl.load(Tiles + tile * 4 + 3)
    if first >= count: return
    rr = first + tl.arange(0, BM)
    cc = col * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    if GATE_UP:
        source = tl.load(Gather + start + rr, rr < count, other=0)
    else:
        source = start + tl.where(rr < count, rr, 0)
    if GATE_UP and RAW:
        wn = cc // 2 + (cc % 2) * (N // 2)
    else:
        wn = cc
    xp = X + source[:, None] * K + kk[None, :]
    wp = W + expert * N * K + wn[None, :] * K + kk[:, None]
    xs = tl.full((BM, BK // 32), 127, tl.uint8)
    ws = tl.full((BN, BK // 32), 127, tl.uint8)
    acc = tl.zeros((BM, BN), tl.float32)
    for part in range(K // BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot_scaled(a, xs, 'e4m3', b, ws, 'e4m3', acc=acc, fast_math=True)
        xp += BK
        wp += BK
    acc = acc + 0.0
    if GATE_UP:
        gate, up = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        gate, up = gate * S, up * S
        value = tl.div_rn(tl.div_rn(gate, 1.0 + tl_libdevice.exp(-gate)) * up, SH)
        WIDTH: tl.constexpr = BN // 2
        OUT_N: tl.constexpr = N // 2
    else:
        value = acc * S
        WIDTH: tl.constexpr = BN
        OUT_N: tl.constexpr = N
    out_cols = col * WIDTH + tl.arange(0, WIDTH)
    tl.store(Y + (start + rr[:, None]) * OUT_N + out_cols[None, :], value.to(Y.dtype.element_ty),
             (rr[:, None] < count) & (out_cols[None, :] < OUT_N))
    if GATE_UP:
        if tile == 0:
            actual = tl.load(Tiles + grid_m * 4)
            for begin in range(actual, PAD, BM):
                pr = begin + tl.arange(0, BM)
                tl.store(Y + pr[:, None] * OUT_N + out_cols[None, :], 0.0,
                         (pr[:, None] < PAD) & (out_cols[None, :] < OUT_N))


@triton.jit
def _decode_project(X, W, Ids, Y, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
                    TOPK: tl.constexpr, START: tl.constexpr, S: tl.constexpr, SH: tl.constexpr, GATE_UP: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr):
    route = tl.program_id(0)
    col = tl.program_id(1)
    expert = tl.load(Ids + route).to(tl.int64) - START
    if (expert < 0) | (expert >= E): return
    BM: tl.constexpr = 16
    rr = tl.arange(0, BM)
    cc = col * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    row = route // TOPK if GATE_UP else route
    # All logical rows are valid replicas. Only row0 is observed/stored.
    source = tl.full((BM, ), row, tl.int32)
    wn = cc // 2 + (cc % 2) * (N // 2) if GATE_UP else cc
    xp = X + source[:, None] * K + kk[None, :]
    wp = W + expert * N * K + wn[None, :] * K + kk[:, None]
    xs = tl.full((BM, BK // 32), 127, tl.uint8)
    ws = tl.full((BN, BK // 32), 127, tl.uint8)
    acc = tl.zeros((BM, BN), tl.float32)
    for part in range(K // BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot_scaled(a, xs, 'e4m3', b, ws, 'e4m3', acc=acc, fast_math=True)
        xp += BK
        wp += BK
    acc = acc + 0.0
    if GATE_UP:
        gate, up = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        gate, up = gate * S, up * S
        value = tl.div_rn(tl.div_rn(gate, 1.0 + tl_libdevice.exp(-gate)) * up, SH)
        WIDTH: tl.constexpr = BN // 2
        OUT_N: tl.constexpr = N // 2
    else:
        value = acc * S
        WIDTH: tl.constexpr = BN
        OUT_N: tl.constexpr = N
    cols = col * WIDTH + tl.arange(0, WIDTH)
    tl.store(Y + (route + rr[:, None]) * OUT_N + cols[None, :], value.to(Y.dtype.element_ty),
             (rr[:, None] == 0) & (cols[None, :] < OUT_N))


@triton.jit
def _decode_combine(Y, Ids, Weights, Out, H: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr, START: tl.constexpr,
                    BLOCK: tl.constexpr):
    token = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.full((BLOCK, ), 0, tl.float32)
    for slot in tl.static_range(TOPK):
        route = token * TOPK + slot
        expert = tl.load(Ids + route).to(tl.int64) - START
        local = (expert >= 0) & (expert < E)
        v = tl.load(Y + route * H + cols, local & (cols < H), other=0).to(tl.float32)
        w = tl.load(Weights + route)
        value = value + v * tl.where(local, w, 0)
    tl.store(Out + token * H + cols, value.to(Out.dtype.element_ty), cols < H)


@triton.jit
def _decode_down_combine(Hq, W2, Ids, Weights, Out, I: tl.constexpr, H: tl.constexpr, E: tl.constexpr,
                         TOPK: tl.constexpr, START: tl.constexpr, S: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1)
    BM: tl.constexpr = 16
    rr = tl.arange(0, BM)
    cc = col * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    xs = tl.full((BM, BK // 32), 127, tl.uint8)
    ws = tl.full((BN, BK // 32), 127, tl.uint8)
    combined = tl.zeros((BM, BN), tl.float32)
    for slot in tl.static_range(TOPK):
        route = token * TOPK + slot
        expert = tl.load(Ids + route).to(tl.int64) - START
        if (expert >= 0) & (expert < E):
            rows = tl.full((BM, ), route, tl.int32)
            xp = Hq + rows[:, None] * I + kk[None, :]
            wp = W2 + expert * H * I + cc[None, :] * I + kk[:, None]
            acc = tl.zeros((BM, BN), tl.float32)
            for part in range(I // BK):
                a = tl.load(xp)
                b = tl.load(wp)
                acc = tl.dot_scaled(a, xs, 'e4m3', b, ws, 'e4m3', acc=acc, fast_math=True)
                xp += BK
                wp += BK
            expert_result = ((acc + 0.0) * S).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(Weights + route)
            combined = combined + expert_result * weight
    tl.store(Out + (token + rr[:, None]) * H + cc[None, :], combined.to(Out.dtype.element_ty),
             (rr[:, None] == 0) & (cc[None, :] < H))


def _prefill_schedule(tile, gate, down, *, gate_group=4, tdm_group=0):
    fields = ('bn', 'bk', 'warps', 'stages')
    g1 = dict(zip(fields, gate), raw=True, group=gate_group, swizzle=1)
    g2 = dict(zip(fields, down[:4]), raw=False, group=4, swizzle=1)
    if down[4]:
        assert tile in (32, 64, 128)
        g2.update(tdm=True, swizzle=down[4], tdm_stages=down[3], tdm_group=tdm_group)
    return tile, g1, g2


# Stage tuples are (N tile, K tile, warps, stages); the down tuple also
# selects TDM swizzle (zero keeps the compiler-selected VMEM path).
_RAW_PREFILL_SCHEDULES = {
    (512, 256, 256, 256, 4, 2): _prefill_schedule(64, (128, 128, 4, 3), (128, 256, 8, 2, 1)),
    (16384, 256, 256, 256, 4, 2): _prefill_schedule(128, (128, 128, 4, 2), (128, 128, 4, 2, 0)),
    (512, 512, 768, 512, 8, 2): _prefill_schedule(64, (128, 128, 4, 2), (128, 256, 4, 2, 1)),
    (2048, 512, 768, 512, 8, 2): _prefill_schedule(64, (128, 128, 4, 2), (128, 256, 4, 2, 1)),
    (8192, 512, 768, 512, 8, 2): _prefill_schedule(64, (256, 128, 4, 2), (128, 256, 4, 2, 1)),
    (16384, 512, 768, 512, 8, 2): _prefill_schedule(64, (256, 128, 4, 2), (128, 256, 4, 2, 1)),
    (128, 1024, 2048, 1024, 8, 4): _prefill_schedule(64, (256, 128, 4, 2), (128, 256, 4, 2, 1)),
    (512, 1024, 2048, 1024, 8, 4): _prefill_schedule(64, (256, 128, 4, 2), (128, 256, 4, 2, 1)),
    (128, 4096, 8192, 4096, 16, 2): _prefill_schedule(32, (256, 128, 4, 2), (256, 128, 4, 2, 1), gate_group=16,
                                                      tdm_group=4),
    (512, 4096, 8192, 4096, 16, 2): _prefill_schedule(64, (256, 128, 4, 3), (512, 256, 8, 2, 1), gate_group=1,
                                                      tdm_group=1),
    (512, 8192, 2048, 8192, 8, 2): _prefill_schedule(128, (128, 128, 4, 3), (256, 128, 4, 2, 1)),
}

# Decode uses canonical weights directly. Gate/up and down have separate
# tiles because their accumulator and memory footprints differ.
_RAW_DECODE_SCHEDULES = {
    "medium_low": _prefill_schedule(16, (32, 128, 2, 3), (64, 256, 4, 3, 0)),
    "medium_high": _prefill_schedule(32, (32, 128, 4, 3), (64, 256, 4, 2, 1)),
    "expanded_low": _prefill_schedule(16, (64, 256, 2, 1), (128, 256, 4, 3, 0)),
    "expanded_mid": _prefill_schedule(32, (64, 256, 2, 1), (128, 256, 4, 3, 0)),
    "expanded_high": _prefill_schedule(64, (64, 256, 2, 1), (128, 256, 4, 3, 0)),
    "wide_low": _prefill_schedule(16, (128, 256, 4, 3), (256, 256, 4, 3, 0)),
    "wide_mid": _prefill_schedule(16, (256, 128, 4, 2), (256, 256, 4, 2, 0)),
    "hidden_low": _prefill_schedule(16, (128, 128, 4, 3), (128, 128, 2, 2, 0)),
    "hidden_mid": _prefill_schedule(32, (128, 128, 4, 3), (128, 128, 2, 2, 0)),
    "hidden_high": _prefill_schedule(64, (128, 128, 4, 3), (128, 128, 2, 2, 0)),
}


def _pick_compiled(m, d, i, h, experts, topk):
    selected = _RAW_PREFILL_SCHEDULES.get((m, d, i, h, experts, topk))
    if selected is not None:
        return selected
    # Preserve the existing 64/128-token and prefill specializations.
    if 1 <= m < 128:
        shape = (d, i, h, experts, topk)
        if shape == (512, 768, 512, 8, 2):
            return _RAW_DECODE_SCHEDULES["medium_low" if m <= 63 else "medium_high"]
        if shape == (1024, 2048, 1024, 8, 4):
            key = "expanded_low" if m <= 32 else "expanded_mid" if m <= 63 else "expanded_high"
            return _RAW_DECODE_SCHEDULES[key]
        if shape == (4096, 8192, 4096, 16, 2) and m < 96:
            return _RAW_DECODE_SCHEDULES["wide_low"]
        if shape == (8192, 2048, 8192, 8, 2):
            key = "hidden_low" if m <= 32 else "hidden_mid" if m <= 96 else "hidden_high"
            return _RAW_DECODE_SCHEDULES[key]
    if 384 <= m <= 640 and (d, i, h, experts, topk) == (8192, 2048, 8192, 8, 2):
        return _RAW_PREFILL_SCHEDULES[(512, 8192, 2048, 8192, 8, 2)]
    if 12288 <= m <= 16384 and (d, i, h, experts, topk) == (256, 256, 256, 4, 2):
        return _RAW_PREFILL_SCHEDULES[(16384, 256, 256, 256, 4, 2)]
    if (d, i, h, experts, topk) == (4096, 8192, 4096, 16, 2):
        if 96 <= m <= 160:
            return _RAW_PREFILL_SCHEDULES[(128, 4096, 8192, 4096, 16, 2)]
        if 384 <= m <= 640:
            return _RAW_PREFILL_SCHEDULES[(512, 4096, 8192, 4096, 16, 2)]
    # Smaller routing tiles avoid launching multiple empty subtiles per expert.
    if (m, d, i, h, experts, topk) == (128, 512, 768, 512, 8, 2):
        return (32, dict(bn=32, bk=128, warps=2, stages=2, raw=True, group=4,
                         swizzle=1), dict(bn=64, bk=256, warps=2, stages=3, raw=False, group=4, swizzle=1))
    if (1536 <= m <= 2560 or 6144 <= m <= 8192) and (d, i, h, experts, topk) == (1024, 2048, 1024, 8, 4):
        if m >= 6144:
            return (128, dict(bn=128, bk=128, warps=4, stages=2, raw=True, group=4, swizzle=1),
                    dict(bn=256, bk=128, warps=8, stages=2, raw=False, group=16, swizzle=1, tdm=True, tdm_group=16))
        return (128, dict(bn=128, bk=128, warps=4, stages=2, raw=True, group=4,
                          swizzle=1), dict(bn=128, bk=128, warps=4, stages=2, raw=False, group=1, swizzle=1))
    if 1536 <= m <= 2560 and (d, i, h, experts, topk) == (4096, 8192, 4096, 16, 2):
        return (128, dict(bn=256, bk=256, warps=8, stages=3, raw=True, group=16, swizzle=1),
                dict(bn=256, bk=256, warps=8, stages=3, raw=False, group=16, swizzle=1, tdm=True, tdm_stages=3,
                     tdm_group=16))
    if 1536 <= m <= 2560 and (d, i, h, experts, topk) == (8192, 2048, 8192, 8, 2):
        return (128, dict(bn=256, bk=256, warps=8, stages=3, raw=True, group=4,
                          swizzle=1), dict(bn=256, bk=128, warps=4, stages=2, raw=False, group=4, swizzle=1, tdm=True))
    if (m, d, i, h, experts, topk) == (128, 8192, 2048, 8192, 8, 2):
        return (64, dict(bn=128, bk=256, warps=4, stages=2, raw=True, group=1, swizzle=1,
                         paired=True), dict(bn=128, bk=256, warps=8, stages=2, raw=False, swizzle=3, tdm=True))
    return None


def _pick_fused(m, d, i, h, experts, topk):
    if 1 <= m <= 128 and (d, i, h, experts, topk) == (256, 256, 256, 4, 2):
        return 64 if m <= 32 else 128 if m <= 64 else 256
    return None


def _pick_direct(m, d, i, h, experts, topk):
    if 1 <= m <= 4 and (d, i, h, experts, topk) == (512, 768, 512, 8, 2):
        return (dict(bn=32, bk=128, warps=2, stages=3), dict(bn=64, bk=256, warps=4, stages=3), True)
    return None


def _run_direct(x, w13, w2, weights, ids, hidden, down, out, fp8_scales, config, expert_start=0):
    m, d = x.shape
    e, i, h, routes = w13.shape[0], w13.shape[1] // 2, w2.shape[1], ids.numel()
    sx, sw13, sh, sw2 = fp8_scales
    g1, g2, fused_down = config
    _decode_project[(routes, triton.cdiv(2 * i,
                                         g1['bn']))](x, w13, ids, hidden, m, d, 2 * i, e, ids.shape[1], expert_start,
                                                     sx * sw13, sh, True, g1['bn'], g1['bk'], num_warps=g1['warps'],
                                                     num_stages=g1['stages'], enable_fp_fusion=False)
    if fused_down:
        # Each expert result still rounds to BF16 before ordered FP32 weighting.
        _decode_down_combine[(m, triton.cdiv(h, g2['bn']))](hidden, w2, ids, weights, out, i, h, e, ids.shape[1],
                                                            expert_start, sh * sw2, g2['bn'], g2['bk'],
                                                            num_warps=g2['warps'], num_stages=g2['stages'],
                                                            enable_fp_fusion=False)
    else:
        _decode_project[(routes, triton.cdiv(h,
                                             g2['bn']))](hidden, w2, ids, down, m, i, h, e, ids.shape[1], expert_start,
                                                         sh * sw2, sh, False, g2['bn'], g2['bk'], num_warps=g2['warps'],
                                                         num_stages=g2['stages'], enable_fp_fusion=False)
        _decode_combine[(m, triton.cdiv(h, 256))](down, ids, weights, out, h, e, ids.shape[1], expert_start, 256,
                                                  num_warps=4, enable_fp_fusion=False)
    return out


def _run_dense(x, w13, w2, weights, ids, hidden, down, out, fp8_scales, config, expert_start=0):
    m, d = x.shape
    e, i, h = w13.shape[0], w13.shape[1] // 2, w2.shape[1]
    if down.shape[0] < e * m:
        raise InvalidInput("Internal dense MoE scratch extent mismatch")
    sx, sw13, sh, sw2 = fp8_scales
    fused_n = _pick_fused(m, d, i, h, e, ids.shape[1])
    if fused_n is not None:
        # FP8 Hq stays on chip between the two products. The down buffer
        # still rounds each expert result to BF16 before ordered route weighting.
        _dense_fused_project[(e * triton.cdiv(m, 16), triton.cdiv(h, fused_n))](x, w13, w2, down, None, m, d, i, h,
                                                                                sx * sw13, sh, sh * sw2, 16, fused_n, 1,
                                                                                2, False, OVERLAP=m > 64, num_warps=4,
                                                                                enable_fp_fusion=False)
    else:
        if hidden is None or hidden.shape[0] < e * m:
            raise InvalidInput("Internal dense MoE scratch extent mismatch")
        g1, g2 = config
        for gate, cfg in ((True, g1), (False, g2)):
            source = x if gate else hidden
            model_weight = w13 if gate else w2
            target = hidden if gate else down
            n, k = (i, d) if gate else (h, i)
            scale = sx * sw13 if gate else sh * sw2
            if cfg.get('active'):
                # A token block reuses each active expert's weights. Tiny
                # route grids suppress duplicate expert CTAs on the device.
                _decode_experts_project[(min(e, ids.numel()) * triton.cdiv(m, cfg['bm']), triton.cdiv(n, cfg['bn']))](
                    source, model_weight, ids, target, m, k, n, scale, sh, gate, e, ids.shape[1], expert_start,
                    cfg['bm'], cfg['bn'], cfg['bk'], cfg['warps'], STAGES=cfg.get('stages', 2), PIPELINED='stages'
                    in cfg, num_warps=cfg['warps'], enable_fp_fusion=False)
            else:
                _dense_project[(e * triton.cdiv(m, cfg['bm']),
                                triton.cdiv(n, cfg['bn']))](source, model_weight, target, m, k, n, scale, sh, gate,
                                                            cfg['bm'], cfg['bn'], cfg['bk'], cfg['warps'],
                                                            num_warps=cfg['warps'], enable_fp_fusion=False)
    _dense_combine[(m, triton.cdiv(h, 256))](down, ids, weights, out, m, h, e, ids.shape[1], expert_start, 256,
                                             num_warps=4, enable_fp_fusion=False)
    return out


def _run_prepared(x, w13, interleaved, w2, gather, inverse, tiles, hidden, down, out, weights, ids, fp8_scales):
    m, d = x.shape
    i, h, cap, pad = w13.shape[1] // 2, w2.shape[1], tiles.shape[0] - 1, hidden.shape[0]
    direct = _pick_direct(m, d, i, h, w13.shape[0], ids.shape[1])
    if direct is not None:
        return _run_direct(x, w13, w2, weights, ids, hidden, down, out, fp8_scales, direct)
    dense = _pick_dense(m, d, i, h, w13.shape[0], ids.shape[1])
    if dense is not None:
        return _run_dense(x, w13, w2, weights, ids, hidden, down, out, fp8_scales, dense)
    sx, sw13, sh, sw2 = fp8_scales
    compiled = _pick_compiled(m, d, i, h, w13.shape[0], ids.shape[1])
    if compiled is not None:
        bm, g1, g2 = compiled
        for gate, cfg in ((True, g1), (False, g2)):
            if gate and cfg.get('paired'):
                _paired_gate[(cap, triton.cdiv(i, 64))](x, w13, gather, tiles, hidden, m, d, i, pad, sx * sw13, sh, 64,
                                                        64, 256, 4, 1, 2, 1, 1, num_warps=4, enable_fp_fusion=False)
                continue
            if not gate and cfg.get('tdm'):
                _project[(cap, triton.cdiv(h, cfg['bn']))](hidden, w2, None, tiles, down, pad, i,
                                                           h, pad, sh * sw2, sh, False, cfg['warps'],
                                                           cfg.get('swizzle', 1), bm, cfg['bn'], cfg['bk'],
                                                           cfg.get('tdm_stages', 2), cfg.get('tdm_group', 0),
                                                           num_warps=cfg['warps'], enable_fp_fusion=False)
                continue
            n, k = (2 * i, d) if gate else (h, i)
            source = x if gate else hidden
            model_weight = (w13 if cfg['raw'] else interleaved) if gate else w2
            target = hidden if gate else down
            _compiled_project[(cap, triton.cdiv(n, cfg['bn']))](source, model_weight, gather if gate else None, tiles,
                                                                target, m, k, n, pad, sx * sw13 if gate else sh * sw2,
                                                                sh, gate, cfg['raw'], bm, cfg['bn'], cfg['bk'],
                                                                cfg.get('group',
                                                                        4), cfg.get('swizzle',
                                                                                    3), bm, num_warps=cfg['warps'],
                                                                num_stages=cfg['stages'], enable_fp_fusion=False)
        _run_combine(down, inverse, weights, out, m, d, i, h, w13.shape[0], ids.shape[1])
        return out
    _project[(cap, triton.cdiv(2 * i, 128))](x, interleaved, gather, tiles, hidden, m, d, 2 * i, pad, sx * sw13, sh,
                                             True, num_warps=4, enable_fp_fusion=False)
    _project[(cap, triton.cdiv(h, 128))](hidden, w2, None, tiles, down, pad, i, h, pad, sh * sw2, sh, False,
                                         num_warps=4, enable_fp_fusion=False)
    _run_combine(down, inverse, weights, out, m, d, i, h, w13.shape[0], ids.shape[1])
    return out


def _route_warps(routes, d, i, h, experts, topk):
    # A wider scan improves expanded prefill without another routing launch.
    return 8 if 6144 <= routes < 8192 and (d, i, h, experts, topk) == (1024, 2048, 1024, 8, 4) else 4


def moe(x, weights, ids, w13, w2, *, expert_start, fp8_scales, out):
    m, d = x.shape
    e, two_i, _ = w13.shape
    i, h, topk = two_i // 2, w2.shape[1], ids.shape[1]
    if not (1 <= e <= 16 and topk in (2, 4) and m * topk <= 32768):
        raise InvalidInput("tlx.ops.moe gfx1250 FP8 requires E<=16, top-k 2/4 and at most 32768 route slots")
    if expert_start > (1 << 62):
        raise InvalidInput("tlx.ops.moe gfx1250 expert_start must be <=2**62")
    if any(not t.is_contiguous() for t in (x, weights, ids, w13, w2)) or weights.dtype != torch.float32:
        raise InvalidInput("tlx.ops.moe gfx1250 FP8 requires contiguous inputs and FP32 router weights")
    if any(t.numel() and t.data_ptr() % 16 for t in (x, w13, w2)):
        raise InvalidInput("tlx.ops.moe gfx1250 FP8 payloads require 16-byte aligned bases")
    if out is None:
        out = torch.empty((m, h), device=x.device, dtype=torch.bfloat16)
    if m == 0:
        return out
    direct = _pick_direct(m, d, i, h, e, topk)
    if direct is not None:
        hidden = torch.empty((m * topk, i), device=x.device, dtype=x.dtype)
        down = None if direct[2] else torch.empty((m * topk, h), device=x.device, dtype=torch.bfloat16)
        return _run_direct(x, w13, w2, weights, ids, hidden, down, out, fp8_scales, direct, expert_start)
    dense = _pick_dense(m, d, i, h, e, topk)
    if dense is not None:
        hidden = None if _pick_fused(m, d, i, h, e, topk) is not None else torch.empty(
            (e * m, i), device=x.device, dtype=x.dtype)
        down = torch.empty((e * m, h), device=x.device, dtype=torch.bfloat16)
        return _run_dense(x, w13, w2, weights, ids, hidden, down, out, fp8_scales, dense, expert_start)
    routes = m * topk
    compiled = _pick_compiled(m, d, i, h, e, topk)
    tile_m = compiled[0] if compiled is not None else 64
    pad = triton.cdiv(routes, tile_m) * tile_m + tile_m
    cap = triton.cdiv(routes, tile_m) + e
    gather = torch.empty(pad, device=x.device, dtype=torch.int32)
    inverse = torch.empty(routes, device=x.device, dtype=torch.int32)
    tiles = torch.empty((cap + 1, 4), device=x.device, dtype=torch.int32)
    if routes >= 8192:
        # Larger expert/count tables favor 256-slot chunks.
        _chunked_routes(ids, gather, inverse, tiles, e, expert_start, chunk_size=256 if
                        (routes > 16384 or e > 8 or (e == 8 and routes >= 16384)) else 128, tile_m=tile_m)
    else:
        _route[(e, )](ids, gather, inverse, tiles, routes, topk, e, expert_start, pad, cap,
                      triton.next_power_of_2(routes), triton.next_power_of_2(e + 1), triton.next_power_of_2(cap),
                      tile_m, num_warps=_route_warps(routes, d, i, h, e, topk))
    interleaved = None
    if compiled is None or not compiled[1]['raw']:
        interleaved = _interleave_weights(w13)
    hidden = torch.empty((pad, i), device=x.device, dtype=x.dtype)
    down = torch.empty((pad, h), device=x.device, dtype=torch.bfloat16)
    return _run_prepared(x, w13, interleaved, w2, gather, inverse, tiles, hidden, down, out, weights, ids, fp8_scales)
