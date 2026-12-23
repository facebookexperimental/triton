"""MXFP4 W4A4 routed MoE on gfx1250: MXFP4 activations x MXFP4 weights on the native scaled FP4 WMMA.

Activations are quantized to MXFP4 (E2M1 + one E8M0 scale per 32 along K, AITER / Quark "even" rounding: scale
2^(floor(log2(amax rounded to 2 mantissa bits)) - 2), E2M1 round to nearest even, saturating at 6) before each GEMM, and
both GEMMs run ``v_wmma_scale_f32_32x16x128_f4`` through ``tlx.dot_scaled(e2m1, e2m1)``. One call runs: a routing kernel
that ranks each slot in its local expert and builds a device tile map (no host readback; see ``_route``), a placement
kernel that quantizes every token row once and writes it to the expert-sorted row of each of its local slots, the
stage-1 gate/up GEMM, the stage-2 down GEMM, and the A16W4 op's finalize (optional post-norm and routing-weighted sum).

Stage 1 rounds gate and up to BF16 (the A16W4 op's rounding point), stages them through LDS into a layout in which every
lane holds whole 32-value groups, and requantizes SiLU(gate) * up to MXFP4 in registers; the E2M1 packing uses
``v_cvt_scalef32_pk8_fp4_f32``. Stage 2 stores each BF16 row at its routing slot.

Each GEMM program owns one (expert, M tile, N tile). Operands stream global -> LDS through a ring of ``NUM_BUFFERS``
fused TDM stages (waves 0-1 load the A tile, waves 2-3 the weight tile; stage 1 loads the gate and up rows into one
stage), the A and weight scale panels are loaded once per tile, and one workgroup barrier per K step makes a stage
visible. Descriptor shapes start at the program's tile, so TDM bounds checks zero-fill rows past the expert's last row.
With ``HALF_TAIL`` an expert's last tile with at most BLOCK_M / 2 rows runs a half-height tile from the same ring.

With ``weights_prepared=True`` the weights come from ``prepare_moe_mxfp4_w4a4_weights``. ``_route_tiles_kernel`` ranks
each local slot in its expert and builds the tile map in one launch (one program per local expert, no atomics or zeroed
buffer; above ``_ROUTE_TILES_MAX_SLOTS`` slots, an atomic count on a zeroed buffer instead), the placement kernel writes
each slot's quantized activations to its expert-sorted row, and up to 512 expected routed rows (and every
``moe_mxfp4_a8w4`` call) run the small-workgroup GEMMs (``grouped_gemm_mxfp_w4a4_small`` / ``_a8w4_small``); more rows
run ``grouped_gemm_mxfp``'s 128-row W4A4 path (its ``swiglu_mxfp4`` epilogue with ``act_quant="aiter"``, the same
numerics). The down GEMM stores rows in expert order, and the finalize gathers each slot's row.

Opt-in (``slot_layout=True``), the small-tile path takes four launches and no prefix-sum kernel: one kernel lists the
local slots in expert order (one program per local expert, no atomics or zeroed state) and quantizes each token once,
the gate/up GEMM gathers token rows through the list and writes the intermediate in list order, the down GEMM reads it
by TDM and writes one row per slot, and the finalize reads the slot rows. ``moe_mxfp4_a8w4`` (the default slot layout
with shuffle16 weights) from ``_LIST_ROWS_MIN_SLOTS`` slots copies the quantized rows into list order instead (one more
launch, which also writes a slot -> row map and the tile map), so both GEMMs read their activations by TDM and write
list-order rows, and the finalize reads each slot's row through the map.

Prefill (``moe_mxfp4_a8w4`` with shuffle16 weights and H % 256 == 0, from ``_PREFILL_MIN_SLOTS`` slots, T >= 1024
at top-8) runs both GEMMs on 128-row tiles with ``_PREFILL_CFG`` (see the comment there). With the default slot
layout it takes the list-row path up to ``_ROUTE_TILES_MAX_SLOTS`` slots when K / 32 is a power of two (otherwise
the small-tile gather path) and the routed path above; with ``slot_layout=False`` it takes the routed path.

The finalize computes each row's mean square for the post-norm with a tree reduction (``enable_tree_reduction``)
and, for top-8 routing, sums each token's weighted terms in serving's order: pairwise over the slots,
((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7)), with zero terms for slots outside the local experts.

Weights are read in the checkpoint's natural (Quark) layout: ``w13`` uint8 ``[E, 2I, K/2]`` with ``w13_scale`` uint8
``[E, 2I, K/32]`` (gate rows first), and ``w2`` uint8 ``[E, H, I/2]`` with ``w2_scale`` uint8 ``[E, H, I/32]``.
Packed bytes hold the even element in the low nibble.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from typing import NamedTuple

from triton.runtime.jit import constexpr_function

from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250 as grouped
from triton.tlx.ops.kernels.grouped_gemm_mxfp import gfx1250_small as small
from triton.tlx.ops.kernels.moe_mxfp import gfx1250 as a16w4
from triton.tlx.ops.kernels.moe_mxfp.gfx950_a16w4 import _check_inputs

_LOG2E = tl.constexpr(1.4426950408889634)
_OP = "moe_mxfp4_w4a4"


def _alloc(shape, dtype, device):
    """Workspace allocation (tests replace it to place guard regions around the op's buffers)."""
    return torch.empty(shape, dtype=dtype, device=device)


@constexpr_function
def _group_layout(R, C, W):
    """[R, C] layout in which every lane holds 32 consecutive columns (one MXFP4 group) in registers, so the group
    amax and the nibble packing need no data exchange."""
    cols = [(0, 1 << i) for i in range(5)]
    spread = [(0, 32 << i) for i in range((C // 32).bit_length() - 1)] + [(1 << i, 0)
                                                                          for i in range(R.bit_length() - 1)]
    nw = W.bit_length() - 1
    lane, warp, rest = spread[:5], spread[5:5 + nw], spread[5 + nw:]
    lane += [(0, 0)] * (5 - len(lane))
    warp += [(0, 0)] * (nw - len(warp))
    return a16w4._linear((R, C), lane, warp, cols + rest)


@constexpr_function
def _pk8_asm(base):
    movs = "".join(f"v_mov_b32 v{base + i}, ${i + 1}\n" for i in range(8))
    return movs + f"v_cvt_scalef32_pk8_fp4_f32 $0, v[{base}:{base + 7}], $9\ns_wait_alu depctr_va_vdst(0)"


@constexpr_function
def _pk8_constraints(base):
    return "=&v," + ",".join(["v"] * 9) + "," + ",".join(f"~{{v{base + i}}}" for i in range(8))


@triton.jit
def _pk8(v0, v1, v2, v3, v4, v5, v6, v7, BASE: tl.constexpr):
    """Eight scaled fp32 values -> one int32 of E2M1 nibbles (v0 lowest): ``v_cvt_scalef32_pk8_fp4_f32`` (round to
    nearest even, saturating) with scale 1. Its source is an 8-VGPR tuple, which inline asm cannot bind, so the values
    are moved into the fixed clobbered tuple v[BASE:BASE+7] first (BASE must be free in the calling kernel). The
    compiler cannot see the conversion's latency, so the asm waits for the VALU write before its result is read;
    without the wait, back-to-back conversions read stale destinations."""
    return tl.inline_asm_elementwise(
        _pk8_asm(BASE), _pk8_constraints(BASE),
        [v0, v1, v2, v3, v4, v5, v6, v7, tl.full(v0.shape, 1.0, tl.float32)], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _quant32(v, R: tl.constexpr, C: tl.constexpr, BASE: tl.constexpr):
    """MXFP4 of fp32 v [R, C]: packed int32 [R, C/8] (byte j = columns 2j, 2j+1, even column in the low nibble) and
    E8M0 uint8 [R, C/32]."""
    vb = tl.reshape(v, (R, C // 32, 32))
    amax = tl.max(tl.abs(vb), axis=2)
    e = ((amax.to(tl.int32, bitcast=True) + 0x200000) & 0x7F800000) >> 23
    unb = tl.minimum(tl.maximum(e - 129, -127), 127)
    q = tl.reshape(vb * tl.exp2((-unb).to(tl.float32))[:, :, None], (R, C // 8, 2, 2, 2))
    s0, s1 = tl.split(q)
    s00, s01 = tl.split(s0)
    s10, s11 = tl.split(s1)
    e0, e4 = tl.split(s00)
    e2, e6 = tl.split(s01)
    e1, e5 = tl.split(s10)
    e3, e7 = tl.split(s11)
    return _pk8(e0, e1, e2, e3, e4, e5, e6, e7, BASE), (unb + 127).to(tl.uint8)


@triton.jit
def _slot_rows(ids_ptr, pos_ptr, group_base, slot, t_ok, expert_start):
    """Expert-sorted row of each slot (local expert e, rank p -> group_base[e] + p) and whether the slot is local."""
    pos = tl.load(pos_ptr + slot, mask=t_ok, other=-1)
    ok = pos >= 0
    local = tl.load(ids_ptr + slot, mask=ok, other=0).to(tl.int32) - expert_start
    return (tl.load(group_base + local, mask=ok, other=0) + pos).to(tl.int64), ok


@triton.jit
def _route_tiles_kernel(ids_ptr, pos_ptr, counts_ptr, group_base, tile_meta0, tile_meta1, tile_count, n, expert_start,
                        E: tl.constexpr, E_P2: tl.constexpr, BLOCK_M: tl.constexpr, MAX_TILES_PER_GROUP: tl.constexpr,
                        BLOCK_S: tl.constexpr):
    """``a16w4._route_count_kernel`` and ``a16w4._tile_map`` in one launch, without atomics or zeroed state. Program e
    counts every local expert's slots (a histogram of the routing), then writes pos[s] for expert e's slots (rank in
    slot order) and -1 for the remote slots s with s % E == e, counts[e], group_base[e], and expert e's entries of the
    tile map (as ``a16w4._tile_map_kernel``)."""
    e = tl.program_id(0)
    offs_e = tl.arange(0, E_P2)
    if n <= BLOCK_S:
        # All slots in one block: one read of the routing.
        s = tl.arange(0, BLOCK_S)
        local = tl.load(ids_ptr + s, mask=s < n, other=-1).to(tl.int32) - expert_start
        is_local = (s < n) & (local >= 0) & (local < E)
        sizes = tl.histogram(tl.where(is_local, local, 0), E_P2, mask=is_local)
        mine = is_local & (local == e)
        tl.store(pos_ptr + s, tl.cumsum(mine.to(tl.int32), axis=0) - 1, mask=mine)
        tl.store(pos_ptr + s, tl.full((BLOCK_S, ), -1, tl.int32), mask=(s < n) & ~is_local & (s % E == e))
    else:
        sizes = tl.zeros((E_P2, ), dtype=tl.int32)
        for s0 in range(0, n, BLOCK_S):
            s = s0 + tl.arange(0, BLOCK_S)
            local = tl.load(ids_ptr + s, mask=s < n, other=-1).to(tl.int32) - expert_start
            is_local = (s < n) & (local >= 0) & (local < E)
            sizes += tl.histogram(tl.where(is_local, local, 0), E_P2, mask=is_local)
        count = 0
        for s0 in range(0, n, BLOCK_S):
            s = s0 + tl.arange(0, BLOCK_S)
            local = tl.load(ids_ptr + s, mask=s < n, other=-1).to(tl.int32) - expert_start
            is_local = (s < n) & (local >= 0) & (local < E)
            mine = is_local & (local == e)
            tl.store(pos_ptr + s, count + tl.cumsum(mine.to(tl.int32), axis=0) - 1, mask=mine)
            tl.store(pos_ptr + s, tl.full((BLOCK_S, ), -1, tl.int32), mask=(s < n) & ~is_local & (s % E == e))
            count += tl.sum(mine.to(tl.int32), axis=0)
    before = offs_e < e
    row_base = tl.sum(tl.where(before, sizes, 0), axis=0)
    tile_base = tl.sum(tl.where(before, tl.cdiv(sizes, BLOCK_M), 0), axis=0)
    rows = tl.sum(tl.where(offs_e == e, sizes, 0), axis=0)
    tl.store(counts_ptr + e, rows)
    tl.store(group_base + e, row_base)
    group_tiles = tl.cdiv(rows, BLOCK_M)
    local_tile = tl.arange(0, MAX_TILES_PER_GROUP)
    in_group = local_tile < group_tiles
    tl.store(tile_meta0 + tile_base + local_tile, row_base.to(tl.int64) | (rows.to(tl.int64) << 32), mask=in_group)
    tl.store(tile_meta1 + tile_base + local_tile, e.to(tl.int64) | (local_tile.to(tl.int64) << 32), mask=in_group)
    if e == E - 1:
        tl.store(tile_count, (tile_base + group_tiles).to(tl.int64))
        tl.store(tile_count + 1, (row_base + rows).to(tl.int64))


@triton.jit
def _fp8_scale_exp(amax, ROUND_UP: tl.constexpr):
    # Unbiased E8M0 exponent of an MXFP8 group: floor(log2(amax rounded to 2 mantissa bits)) - 8, or serving's RoundUp
    # ceil_pow2(amax / 448), which no value clips.
    if ROUND_UP:
        return small._e8m0_roundup(amax, 1.0 / 448.0) - 127
    e = ((amax.to(tl.int32, bitcast=True) + 0x200000) & 0x7F800000) >> 23
    return tl.minimum(tl.maximum(e - 135, -127), 127)


@triton.jit
def _local_quant(x, xq, xs, ids, pos, base, rows, start, stride, K: tl.constexpr, TOP_K: tl.constexpr):
    m = tl.program_id(0)
    slot = m * TOP_K
    js = tl.arange(0, TOP_K)
    ps = tl.load(pos + slot + js)
    keep = ps >= 0
    if tl.max(ps, 0) < 0:
        return
    experts = tl.load(ids + slot + js) - start
    # Resolve all eight slots together. Finalization masks remote slots by expert id.
    places = tl.load(base + experts, mask=keep, other=0) + ps
    tl.store(rows + slot + js, places)
    k = tl.arange(0, K)
    v = tl.load(x + m.to(tl.int64) * stride + k).to(tl.float32)
    vb = tl.reshape(v, (K // 32, 32))
    unb = _fp8_scale_exp(tl.max(tl.abs(vb), axis=1), True)
    q = tl.reshape(vb * tl.exp2((-unb).to(tl.float32))[:, None], (K, )).to(tl.float8e4nv)
    s = (unb + 127).to(tl.uint8)
    for j in tl.static_range(TOP_K):
        r = tl.max(tl.where(js == j, places, -1), axis=0).to(tl.int64)
        if r >= 0:
            tl.store(xq + r * K + k, q)
            tl.store(xs + r * (K // 32) + tl.arange(0, K // 32), s)


@triton.jit
def _quant_place_kernel(x_ptr, xq_ptr, xs_ptr, order_ptr, ids_ptr, pos_ptr, group_base, T, expert_start, stride_xm,
                        K: tl.constexpr, TOP_K: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr,
                        STORE_ORDER: tl.constexpr = True, SKIP_REMOTE: tl.constexpr = False, FP8: tl.constexpr = False,
                        ROUND_UP: tl.constexpr = False):
    """Each token's activations are read and quantized once (MXFP4, or MXFP8 with FP8: E4M3 with scale
    2^(floor(log2(amax rounded to 2 mantissa bits)) - 8), or with ROUND_UP ceil_pow2(amax / 448)), then written to the
    expert-sorted row of each of its local slots; order[row] = slot (stage 2 stores row r at slot order[r]) if
    STORE_ORDER. With SKIP_REMOTE, tokens with no local slot are not read."""
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    k0 = tl.program_id(1) * BLOCK_K
    t_ok = tokens < T
    if SKIP_REMOTE:
        has_local = tl.zeros((BLOCK_T, ), dtype=tl.int1)
        for j in tl.static_range(TOP_K):
            has_local = has_local | (tl.load(pos_ptr + tokens * TOP_K + j, mask=t_ok, other=-1) >= 0)
        t_ld = t_ok & has_local
    else:
        t_ld = t_ok
    if STORE_ORDER and tl.program_id(1) == 0:
        for j in tl.static_range(TOP_K):
            slot = tokens * TOP_K + j
            row, ok = _slot_rows(ids_ptr, pos_ptr, group_base, slot, t_ok, expert_start)
            tl.store(order_ptr + row, slot.to(tl.int64), mask=ok)
    gl: tl.constexpr = _group_layout(BLOCK_T, BLOCK_K, tlx.num_warps())
    offs = tlx.require_layout(tokens.to(tl.int64)[:, None] * stride_xm + (k0 + tl.arange(0, BLOCK_K))[None, :], gl)
    msk = tlx.require_layout(tl.broadcast_to(t_ld[:, None], (BLOCK_T, BLOCK_K)), gl)
    v = tl.load(x_ptr + offs, mask=msk, other=0.0).to(tl.float32)
    so = k0 // 32 + tl.arange(0, BLOCK_K // 32)
    if FP8:
        vb = tl.reshape(v, (BLOCK_T, BLOCK_K // 32, 32))
        unb = _fp8_scale_exp(tl.max(tl.abs(vb), axis=2), ROUND_UP)
        q = tl.reshape(vb * tl.exp2((-unb).to(tl.float32))[:, :, None], (BLOCK_T, BLOCK_K)).to(tl.float8e4nv)
        s = (unb + 127).to(tl.uint8)
        q_ptr = xq_ptr
        qo = k0 + tl.arange(0, BLOCK_K)
        q_cols: tl.constexpr = K
    else:
        q, s = _quant32(v, BLOCK_T, BLOCK_K, 88)
        q_ptr = xq_ptr.to(tl.pointer_type(tl.int32))
        qo = k0 // 8 + tl.arange(0, BLOCK_K // 8)
        q_cols: tl.constexpr = K // 8
    for j in tl.static_range(TOP_K):
        row, ok = _slot_rows(ids_ptr, pos_ptr, group_base, tokens * TOP_K + j, t_ok, expert_start)
        tl.store(q_ptr + row[:, None] * q_cols + qo[None, :], q, mask=ok[:, None])
        tl.store(xs_ptr + row[:, None] * (K // 32) + so[None, :], s, mask=ok[:, None])


@triton.jit
def _list_slots(ids_ptr, slot_ptr, counts_ptr, e, expert_start, n, BLOCK_S: tl.constexpr):
    """Local expert e's slots in slot order at slot_ptr[base + rank] (base = local slots of the experts below e), and
    counts[e]: plain stores, so the list needs no zeroed state and does not depend on scheduling."""
    if n <= BLOCK_S:
        s = tl.arange(0, BLOCK_S)
        local = tl.load(ids_ptr + s, mask=s < n, other=-1).to(tl.int32) - expert_start
        mine = (local == e) & (s < n)
        base = tl.sum(((local >= 0) & (local < e) & (s < n)).to(tl.int32), axis=0)
        tl.store(slot_ptr + base + tl.cumsum(mine.to(tl.int32), axis=0) - 1, s, mask=mine)
        count = tl.sum(mine.to(tl.int32), axis=0)
    else:
        base = 0
        for s0 in range(0, n, BLOCK_S):
            s = s0 + tl.arange(0, BLOCK_S)
            local = tl.load(ids_ptr + s, mask=s < n, other=-1).to(tl.int32) - expert_start
            base += tl.sum(((local >= 0) & (local < e) & (s < n)).to(tl.int32), axis=0)
        count = 0
        for s0 in range(0, n, BLOCK_S):
            s = s0 + tl.arange(0, BLOCK_S)
            local = tl.load(ids_ptr + s, mask=s < n, other=-1).to(tl.int32) - expert_start
            mine = (local == e) & (s < n)
            tl.store(slot_ptr + base + count + tl.cumsum(mine.to(tl.int32), axis=0) - 1, s, mask=mine)
            count += tl.sum(mine.to(tl.int32), axis=0)
    tl.store(counts_ptr + e, count)


@triton.jit
def _route_quant_slots_kernel(x_ptr, xq_ptr, xs_ptr, ids_ptr, slot_ptr, counts_ptr, expert_start, stride_xm, n,
                              E: tl.constexpr, K: tl.constexpr, TOP_K: tl.constexpr, BLOCK_K: tl.constexpr,
                              BLOCK_S: tl.constexpr, FP8: tl.constexpr, ROUND_UP: tl.constexpr = False):
    """Programs 0..E-1 list local expert pid's slots (``_list_slots``); program E + t quantizes token t's activations
    once into row t of xq / xs (MXFP4, or MXFP8 with FP8; scales as in ``_quant_place_kernel``)."""
    pid = tl.program_id(0)
    if pid < E:
        _list_slots(ids_ptr, slot_ptr, counts_ptr, pid, expert_start, n, BLOCK_S)
        return
    t = pid - E
    gl: tl.constexpr = _group_layout(1, BLOCK_K, tlx.num_warps())
    for k0 in tl.static_range(0, K, BLOCK_K):
        offs = tlx.require_layout(k0 + tl.arange(0, BLOCK_K)[None, :], gl)
        v = tl.load(x_ptr + t.to(tl.int64) * stride_xm + offs).to(tl.float32)
        so = k0 // 32 + tl.arange(0, BLOCK_K // 32)[None, :]
        if FP8:
            vb = tl.reshape(v, (1, BLOCK_K // 32, 32))
            unb = _fp8_scale_exp(tl.max(tl.abs(vb), axis=2), ROUND_UP)
            q = tl.reshape(vb * tl.exp2((-unb).to(tl.float32))[:, :, None], (1, BLOCK_K)).to(tl.float8e4nv)
            tl.store(xq_ptr + t.to(tl.int64) * K + offs, q)
            sc = (unb + 127).to(tl.uint8)
        else:
            q, sc = _quant32(v, 1, BLOCK_K, 88)
            tl.store(
                xq_ptr.to(tl.pointer_type(tl.int32)) + t.to(tl.int64) * (K // 8) + k0 // 8 +
                tl.arange(0, BLOCK_K // 8)[None, :], q)
        tl.store(xs_ptr + t.to(tl.int64) * (K // 32) + so, sc)


@triton.jit
def _list_place_kernel(xq_ptr, xs_ptr, slot_ptr, counts_ptr, dst_q, dst_s, row_map, tile_meta0, tile_meta1, tile_count,
                       TOP_K, E: tl.constexpr, E_P2: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                       BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr, MAX_TILES_PER_GROUP: tl.constexpr):
    """List entries pid * R .. + R - 1 (of the counts' total) <- token rows slot // TOP_K of the per-token MXFP8 rows
    (dst_q [T * topk, K]) and scales (dst_s [T * topk, K / 32]), and row_map[slot] = entry. Programs pid < E also
    write local expert pid's entries of the device tile map (as ``_route_tiles_kernel``)."""
    pid = tl.program_id(0)
    offs_e = tl.arange(0, E_P2)
    counts = tl.load(counts_ptr + offs_e, mask=offs_e < E, other=0)
    total = tl.sum(counts, axis=0)
    if pid < E:
        before = offs_e < pid
        row_base = tl.sum(tl.where(before, counts, 0), axis=0)
        tile_base = tl.sum(tl.where(before, tl.cdiv(counts, BLOCK_M), 0), axis=0)
        rows = tl.sum(tl.where(offs_e == pid, counts, 0), axis=0)
        group_tiles = tl.cdiv(rows, BLOCK_M)
        local_tile = tl.arange(0, MAX_TILES_PER_GROUP)
        in_group = local_tile < group_tiles
        tl.store(tile_meta0 + tile_base + local_tile, row_base.to(tl.int64) | (rows.to(tl.int64) << 32), mask=in_group)
        tl.store(tile_meta1 + tile_base + local_tile, pid.to(tl.int64) | (local_tile.to(tl.int64) << 32), mask=in_group)
        if pid == E - 1:
            tl.store(tile_count, (tile_base + group_tiles).to(tl.int64))
            tl.store(tile_count + 1, total.to(tl.int64))
    i0 = pid * R
    if i0 < total:
        i = i0 + tl.arange(0, R)
        ok = i < total
        slot = tl.load(slot_ptr + i, mask=ok, other=0)
        tl.store(row_map + slot, i, mask=ok)
        tok = (slot // TOP_K).to(tl.int64)
        dst = i.to(tl.int64)
        for k0 in tl.static_range(0, K, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            v = tl.load(xq_ptr + tok[:, None] * K + cols[None, :], mask=ok[:, None])
            tl.store(dst_q + dst[:, None] * K + cols[None, :], v, mask=ok[:, None])
        sc = tl.arange(0, K // 32)
        v = tl.load(xs_ptr + tok[:, None] * (K // 32) + sc[None, :], mask=ok[:, None])
        tl.store(dst_s + dst[:, None] * (K // 32) + sc[None, :], v, mask=ok[:, None])


@triton.jit
def _rows(buf, slot, BM: tl.constexpr, BLOCK_M: tl.constexpr, COLS: tl.constexpr):
    v = tlx.local_view(buf, slot)
    if BM < BLOCK_M:
        v = tlx.local_slice(v, [0, 0], [BM, COLS])
    return v


@triton.jit
def _issue_stage(a_desc, b_desc, b2_desc, a_buf, b_buf, k_iter, pred, BM: tl.constexpr, BLOCK_M: tl.constexpr,
                 BN: tl.constexpr, BKP: tl.constexpr, NUM_BUFFERS: tl.constexpr, FUSE_SILU_MUL: tl.constexpr):
    """One fused TDM op for K step ``k_iter``: waves 0-1 load the A tile, waves 2-3 the weight tile (stage 1: the gate
    rows into the first BN rows of the stage, the up rows into the second)."""
    slot = k_iter % NUM_BUFFERS
    # With 8 waves, waves w and w + 4 share each load member.
    REP: tl.constexpr = 0x11 if tlx.num_warps() == 8 else 1
    a_d = tlx.update_tensor_descriptor(a_desc, add_offsets=[0, k_iter * BKP], pred=pred, clamp_bounds=True)
    b_d = tlx.update_tensor_descriptor(b_desc, add_offsets=[0, k_iter * BKP], pred=pred, clamp_bounds=True)
    a_dst = _rows(a_buf, slot, BM, BLOCK_M, BKP)
    if FUSE_SILU_MUL:
        b2_d = tlx.update_tensor_descriptor(b2_desc, add_offsets=[0, k_iter * BKP], pred=pred, clamp_bounds=True)
        bv = tlx.local_view(b_buf, slot)
        tlx.async_amd_descriptor_load_fused([(a_d, a_dst, 3 * REP),
                                             (b_d, tlx.local_slice(bv, [0, 0], [BN, BKP]), 4 * REP),
                                             (b2_d, tlx.local_slice(bv, [BN, 0], [BN, BKP]), 8 * REP)])
    else:
        tlx.async_amd_descriptor_load_fused([(a_d, a_dst, 3 * REP), (b_d, tlx.local_view(b_buf, slot), 12 * REP)])


@triton.jit
def _tile(a_ptr, as_ptr, c_ptr, cs_ptr, store_rows, row0, rows_left, off_n, N, b_desc, bs_desc, b2_desc, bs2_desc,
          a_buf, as_buf, b_buf, bs_buf, K: tl.constexpr, BM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
          BLOCK_K: tl.constexpr, NUM_BUFFERS: tl.constexpr, FUSE_SILU_MUL: tl.constexpr, STORE_ROWS: tl.constexpr):
    """One [BM, BLOCK_N] output tile (BM <= BLOCK_M, the rows of the shared LDS A ring)."""
    K_ITERS: tl.constexpr = K // BLOCK_K
    KP: tl.constexpr = K // 2
    BKP: tl.constexpr = BLOCK_K // 2
    KS: tl.constexpr = K // 32
    BKS: tl.constexpr = BLOCK_K // 32
    NB: tl.constexpr = 2 * BLOCK_N if FUSE_SILU_MUL else BLOCK_N
    a_desc = tl.make_tensor_descriptor(a_ptr + row0 * KP, shape=[rows_left, KP], strides=[KP, tl.constexpr(1)],
                                       block_shape=[BM, BKP])
    as_desc = tl.make_tensor_descriptor(as_ptr + row0 * KS, shape=[rows_left, KS], strides=[KS, tl.constexpr(1)],
                                        block_shape=[BM, KS])
    as_view = _rows(as_buf, 0, BM, BLOCK_M, KS)
    bs_view = tlx.local_view(bs_buf, 0)
    tlx.async_amd_descriptor_load(as_desc, as_view, [0, 0])
    if FUSE_SILU_MUL:
        tlx.async_amd_descriptor_load(bs_desc, tlx.local_slice(bs_view, [0, 0], [BLOCK_N, KS]), [0, 0])
        tlx.async_amd_descriptor_load(bs2_desc, tlx.local_slice(bs_view, [BLOCK_N, 0], [BLOCK_N, KS]), [0, 0])
    else:
        tlx.async_amd_descriptor_load(bs_desc, bs_view, [0, 0])
    for s in tl.static_range(NUM_BUFFERS - 1):
        _issue_stage(a_desc, b_desc, b2_desc, a_buf, b_buf, s, s < K_ITERS, BM, BLOCK_M, BLOCK_N, BKP, NUM_BUFFERS,
                     FUSE_SILU_MUL)
    acc = tl.zeros((BM, NB), dtype=tl.float32)
    for k in range(K_ITERS):
        tlx.async_amd_descriptor_wait(NUM_BUFFERS - 2)
        tlx.workgroup_barrier()
        slot = k % NUM_BUFFERS
        a = tlx.local_load(_rows(a_buf, slot, BM, BLOCK_M, BKP))
        sa = tlx.local_load(tlx.local_slice(as_view, [0, k * BKS], [BM, BKS]))
        b = tlx.local_load(tlx.local_trans(tlx.local_view(b_buf, slot)))
        sb = tlx.local_load(tlx.local_slice(bs_view, [0, k * BKS], [NB, BKS]))
        nk = k + NUM_BUFFERS - 1
        _issue_stage(a_desc, b_desc, b2_desc, a_buf, b_buf, nk, nk < K_ITERS, BM, BLOCK_M, BLOCK_N, BKP, NUM_BUFFERS,
                     FUSE_SILU_MUL)
        acc = tlx.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    tlx.async_amd_descriptor_wait(0)
    if FUSE_SILU_MUL:
        # The BF16-rounded [gate | up] accumulator goes through the (now idle) weight ring and comes back in the
        # group-local layout of the requantization, 32 rows at a time.
        c_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[NB, 8]], [BM, NB], [1, 0])
        c_view = tlx.local_view(tlx.local_alloc((BM, NB), tl.bfloat16, 1, layout=c_layout, reuse=b_buf), 0)
        tlx.workgroup_barrier()
        tlx.local_store(c_view, acc.to(tl.bfloat16))
        tlx.workgroup_barrier()
        QR: tl.constexpr = 32
        gl: tl.constexpr = _group_layout(QR, BLOCK_N, tlx.num_warps())
        qo = off_n // 8 + tl.arange(0, BLOCK_N // 8)
        so = off_n // 32 + tl.arange(0, BLOCK_N // 32)
        for r0 in tl.static_range(0, BM, QR):
            g = tlx.local_load(tlx.local_slice(c_view, [r0, 0], [QR, BLOCK_N]), layout=gl).to(tl.float32)
            u = tlx.local_load(tlx.local_slice(c_view, [r0, BLOCK_N], [QR, BLOCK_N]), layout=gl).to(tl.float32)
            q, s = _quant32(g / (1.0 + tl.exp2(g * -_LOG2E)) * u, QR, BLOCK_N, 240)
            rows = r0 + tl.arange(0, QR)
            rm = rows < rows_left
            dst = (row0 + rows).to(tl.int64)
            tl.store(c_ptr.to(tl.pointer_type(tl.int32)) + dst[:, None] * (N // 8) + qo[None, :], q, mask=rm[:, None])
            tl.store(cs_ptr + dst[:, None] * (N // 32) + so[None, :], s, mask=rm[:, None])
    else:
        offs_m = tl.arange(0, BM)
        offs_n = off_n + tl.arange(0, BLOCK_N)
        rmask = offs_m < rows_left
        if STORE_ROWS:
            dst = tl.load(store_rows + row0 + offs_m, mask=rmask, other=0).to(tl.int64)
        else:
            dst = (row0 + offs_m).to(tl.int64)
        mask = rmask[:, None] & (offs_n[None, :] < N)
        tl.store(c_ptr + dst[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _w4a4_grouped_kernel(
    a_ptr,  # uint8 [rows, K/2]: packed E2M1 activations, rows sorted by expert
    as_ptr,  # uint8 [rows, K/32]: E8M0
    b_ptr,  # uint8 [E, NB, K/2]: packed E2M1 weights
    bs_ptr,  # uint8 [E, NB, K/32]
    c_ptr,  # stage 1: uint8 [rows, N/2] (MXFP4 of SiLU(gate) * up); stage 2: bf16 [slots, N]
    cs_ptr,  # stage 1: uint8 [rows, N/32]
    store_rows,  # stage 2: int64 [rows], the slot of each row
    tile_meta0,
    tile_meta1,
    tile_count,
    N,  # output columns; stage 1 (FUSE_SILU_MUL): I, with the up rows starting at row N of B
    stride_be,
    stride_bse,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    FUSE_SILU_MUL: tl.constexpr,
    STORE_ROWS: tl.constexpr,
    HALF_TAIL: tl.constexpr,
):
    tl.static_assert(K % BLOCK_K == 0 and BLOCK_K % 128 == 0 and BLOCK_N % 64 == 0 and BLOCK_M >= 32)
    tl.static_assert(NUM_BUFFERS >= 2)
    KP: tl.constexpr = K // 2
    KS: tl.constexpr = K // 32
    BKP: tl.constexpr = BLOCK_K // 2

    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    m_tile = pid // num_pid_n
    pid_n = pid % num_pid_n
    if m_tile >= tl.load(tile_count):
        return
    meta0 = tl.load(tile_meta0 + m_tile)
    meta1 = tl.load(tile_meta1 + m_tile)
    row_base = meta0 & 0xFFFFFFFF
    group_rows = meta0 >> 32
    expert = (meta1 & 0xFFFFFFFF).to(tl.int64)
    pid_m = meta1 >> 32
    row0 = row_base + pid_m * BLOCK_M
    rows_left = group_rows - pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    b_base = b_ptr + expert * stride_be
    bs_base = bs_ptr + expert * stride_bse
    b_desc = tl.make_tensor_descriptor(b_base + off_n * KP, shape=[N - off_n, KP], strides=[KP, tl.constexpr(1)],
                                       block_shape=[BLOCK_N, BKP])
    bs_desc = tl.make_tensor_descriptor(bs_base + off_n * KS, shape=[N - off_n, KS], strides=[KS, tl.constexpr(1)],
                                        block_shape=[BLOCK_N, KS])
    if FUSE_SILU_MUL:
        b2_desc = tl.make_tensor_descriptor(b_base + (N + off_n) * KP, shape=[N - off_n, KP],
                                            strides=[KP, tl.constexpr(1)], block_shape=[BLOCK_N, BKP])
        bs2_desc = tl.make_tensor_descriptor(bs_base + (N + off_n) * KS, shape=[N - off_n, KS],
                                             strides=[KS, tl.constexpr(1)], block_shape=[BLOCK_N, KS])
    else:
        b2_desc = b_desc
        bs2_desc = bs_desc

    NB: tl.constexpr = 2 * BLOCK_N if FUSE_SILU_MUL else BLOCK_N
    op_a: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[256, 16]], [BLOCK_M, BKP], [1, 0])
    op_b: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[256, 16]], [NB, BKP], [1, 0])
    sc_a: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[256, 8]], [BLOCK_M, KS], [1, 0])
    sc_b: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[256, 8]], [NB, KS], [1, 0])
    a_buf = tlx.local_alloc((BLOCK_M, BKP), tl.uint8, NUM_BUFFERS, layout=op_a)
    as_buf = tlx.local_alloc((BLOCK_M, KS), tl.uint8, 1, layout=sc_a)
    b_buf = tlx.local_alloc((NB, BKP), tl.uint8, NUM_BUFFERS, layout=op_b)
    bs_buf = tlx.local_alloc((NB, KS), tl.uint8, 1, layout=sc_b)
    if HALF_TAIL and BLOCK_M >= 64 and rows_left <= BLOCK_M // 2:
        _tile(a_ptr, as_ptr, c_ptr, cs_ptr, store_rows, row0, rows_left, off_n, N, b_desc, bs_desc, b2_desc, bs2_desc,
              a_buf, as_buf, b_buf, bs_buf, K, BLOCK_M // 2, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, FUSE_SILU_MUL,
              STORE_ROWS)
    else:
        _tile(a_ptr, as_ptr, c_ptr, cs_ptr, store_rows, row0, rows_left, off_n, N, b_desc, bs_desc, b2_desc, bs2_desc,
              a_buf, as_buf, b_buf, bs_buf, K, BLOCK_M, BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, FUSE_SILU_MUL,
              STORE_ROWS)


@triton.jit
def _finalize_sorted_kernel(y_ptr, w_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, out_ptr, H, local_start, num_local,
                            eps, gain, TOP_K: tl.constexpr, HAS_NORM: tl.constexpr, BLOCK_H: tl.constexpr,
                            SLOT_ROWS: tl.constexpr = False, ROW_MAP: tl.constexpr = False, LIGHT: tl.constexpr = False,
                            TREE_HEAVY: tl.constexpr = False, heavy_ptr=None, LOCAL_ROWS: tl.constexpr = False):
    """The A16W4 op's finalize for expert-sorted stage-2 rows: slot s of local expert e reads row group_base[e] +
    pos[s] (with SLOT_ROWS, row s; with ROW_MAP, row pos[s]). Rounds as serving's FusedPostExpertNormWeightedSum: BF16
    rows times the BF16 norm weight, rounded to BF16; times rsqrt(mean square + eps), rounded to BF16; times the FP32
    routing weight, rounded to BF16; the top-k terms summed in FP32 in slot order (serving's order for at most two
    local slots per token; ``_finalize_tree_kernel`` matches it for any number with top-8 routing). Launched with
    ``enable_tree_reduction=True``, the mean square sums the row as a tree. With LIGHT, only tokens ``_fin_light``
    accepts (for them the slot-order sum equals serving's); each other token takes ``_finalize_tree_kernel``'s path
    in this program with TREE_HEAVY, else is appended to heavy_ptr ([count, tokens...], count zeroed)."""
    m = tl.program_id(0)
    if LIGHT:
        if not _fin_light(scores_ptr, ids_ptr, m, local_start, num_local, TOP_K):
            if TREE_HEAVY:
                _fin_tree_token(y_ptr, w_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, out_ptr, m.to(tl.int64), H,
                                local_start, num_local, eps, gain, TOP_K, HAS_NORM, BLOCK_H, ROW_MAP, SLOT_ROWS)
            else:
                tl.store(heavy_ptr + 1 + tl.atomic_add(heavy_ptr, 1), m)
            return
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    if HAS_NORM:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        scale = (w.to(tl.float32) + gain).to(w_ptr.dtype.element_ty).to(tl.float32)
    acc = tl.zeros((BLOCK_H, ), dtype=tl.float32)
    if LOCAL_ROWS:
        tl.static_assert(LIGHT and TOP_K == 8 and ROW_MAP and not SLOT_ROWS)
        # The light-path predicate proved there are at most two local slots.
        js = tl.arange(0, 8)
        ex = tl.load(ids_ptr + m * 8 + js)
        keep = (ex >= local_start) & (ex < local_start + num_local)
        row_ids = tl.load(pos_ptr + m * 8 + js, mask=keep, other=0)
        first = tl.min(tl.where(keep, js, 8), axis=0)
        last = tl.max(tl.where(keep, js, -1), axis=0)
        for step in tl.static_range(2):
            slot = first if step == 0 else last
            valid = (first < 8) if step == 0 else (last > first)
            if valid:
                ii = m * 8 + slot
                sc = tl.load(scores_ptr + ii).to(tl.float32)
                row = tl.max(tl.where(js == slot, row_ids, 0), axis=0)
                y = tl.load(y_ptr + row.to(tl.int64) * H + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_NORM:
                    y = (y * scale).to(tl.bfloat16).to(tl.float32)
                    y = (y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)).to(tl.bfloat16).to(tl.float32)
                acc += (y * sc).to(tl.bfloat16).to(tl.float32)
    else:
        for j in tl.static_range(TOP_K):
            e = tl.load(ids_ptr + m * TOP_K + j)
            if (e >= local_start) & (e < local_start + num_local):
                sc = tl.load(scores_ptr + m * TOP_K + j).to(tl.float32)
                if SLOT_ROWS:
                    row = m.to(tl.int64) * TOP_K + j
                elif ROW_MAP:
                    row = tl.load(pos_ptr + m * TOP_K + j)
                else:
                    row = tl.load(group_base + e - local_start) + tl.load(pos_ptr + m * TOP_K + j)
                y = tl.load(y_ptr + row.to(tl.int64) * H + offs, mask=mask, other=0.0).to(tl.float32)
                if HAS_NORM:
                    y = (y * scale).to(tl.bfloat16).to(tl.float32)
                    y = (y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)).to(tl.bfloat16).to(tl.float32)
                acc += (y * sc).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + m.to(tl.int64) * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _fin_light(scores_ptr, ids_ptr, m, local_start, num_local, TOP_K: tl.constexpr):
    """Token m sums at most two local terms and every remote slot's weight is finite with a clear sign bit (+0, not
    -0), so its remote zero terms are +0 and the slot-order sum from +0 equals serving's pairwise slot tree bit for bit
    (one rounding at most; +0 terms only turn -0 into +0, as the +0 start does)."""
    j = tl.arange(0, TOP_K)
    e = tl.load(ids_ptr + m * TOP_K + j)
    sc = tl.load(scores_ptr + m * TOP_K + j).to(tl.float32)
    local = (e >= local_start) & (e < local_start + num_local)
    odd = (~local) & ~((sc.to(tl.int32, bitcast=True) >= 0) & (sc < float("inf")))
    return (tl.sum(local.to(tl.int32), axis=0) <= 2) & (tl.sum(odd.to(tl.int32), axis=0) == 0)


@triton.jit
def _fin_add(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, j: tl.constexpr, offs, mask, scale, H, local_start,
             num_local, eps, acc, FIRST: tl.constexpr, TOP_K: tl.constexpr, HAS_NORM: tl.constexpr,
             ROW_MAP: tl.constexpr, SLOT_ROWS: tl.constexpr):
    """acc + slot j's BF16-rounded weighted term of token m (``_finalize_sorted_kernel``'s math), or with FIRST the
    term alone; a slot outside the local experts gives (0 * weight) rounded, the term of the zero row serving's
    finalize reads for it."""
    e = tl.load(ids_ptr + m * TOP_K + j)
    sc = tl.load(scores_ptr + m * TOP_K + j).to(tl.float32)
    z = (0.0 * sc).to(tl.bfloat16).to(tl.float32)
    if FIRST:
        r = tl.zeros(offs.shape, tl.float32) + z
    else:
        r = acc + z
    if (e >= local_start) & (e < local_start + num_local):
        if SLOT_ROWS:
            row = m * TOP_K + j
        elif ROW_MAP:
            row = tl.load(pos_ptr + m * TOP_K + j)
        else:
            row = tl.load(group_base + e - local_start) + tl.load(pos_ptr + m * TOP_K + j)
        y = tl.load(y_ptr + row.to(tl.int64) * H + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_NORM:
            y = (y * scale).to(tl.bfloat16).to(tl.float32)
            y = (y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)).to(tl.bfloat16).to(tl.float32)
        t = (y * sc).to(tl.bfloat16).to(tl.float32)
        if FIRST:
            r = t
        else:
            r = acc + t
    return r


@triton.jit
def _fin_pair(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, j: tl.constexpr, offs, mask, scale, H, local_start,
              num_local, eps, TOP_K: tl.constexpr, HAS_NORM: tl.constexpr, ROW_MAP: tl.constexpr,
              SLOT_ROWS: tl.constexpr):
    """t_j + t_{j+1} of token m, holding one vector."""
    a = _fin_add(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, j, offs, mask, scale, H, local_start, num_local,
                 eps, scale, True, TOP_K, HAS_NORM, ROW_MAP, SLOT_ROWS)
    return _fin_add(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, j + 1, offs, mask, scale, H, local_start,
                    num_local, eps, a, False, TOP_K, HAS_NORM, ROW_MAP, SLOT_ROWS)


@triton.jit
def _fin_tree_token(y_ptr, w_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, out_ptr, m, H, local_start, num_local, eps,
                    gain, TOP_K: tl.constexpr, HAS_NORM: tl.constexpr, BLOCK_H: tl.constexpr, ROW_MAP: tl.constexpr,
                    SLOT_ROWS: tl.constexpr):
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    scale = tl.zeros((BLOCK_H, ), tl.float32)
    if HAS_NORM:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        scale = (w.to(tl.float32) + gain).to(w_ptr.dtype.element_ty).to(tl.float32)
    lo = _fin_pair(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, 0, offs, mask, scale, H, local_start, num_local,
                   eps, TOP_K, HAS_NORM, ROW_MAP, SLOT_ROWS)
    lo = lo + _fin_pair(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, 2, offs, mask, scale, H, local_start,
                        num_local, eps, TOP_K, HAS_NORM, ROW_MAP, SLOT_ROWS)
    hi = _fin_pair(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, 4, offs, mask, scale, H, local_start, num_local,
                   eps, TOP_K, HAS_NORM, ROW_MAP, SLOT_ROWS)
    hi = hi + _fin_pair(y_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, m, 6, offs, mask, scale, H, local_start,
                        num_local, eps, TOP_K, HAS_NORM, ROW_MAP, SLOT_ROWS)
    tl.store(out_ptr + m * H + offs, (lo + hi).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _finalize_tree_kernel(y_ptr, w_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, out_ptr, H, local_start, num_local,
                          eps, gain, TOP_K: tl.constexpr, HAS_NORM: tl.constexpr, BLOCK_H: tl.constexpr,
                          SLOT_ROWS: tl.constexpr = False, ROW_MAP: tl.constexpr = False, heavy_ptr=None):
    """``_finalize_sorted_kernel`` (same rows, roundings and arguments) with the top-8 terms summed as serving's
    finalize sums its [8, H] tile along the slots: pairwise in slot order, ((t0 + t1) + (t2 + t3)) + ((t4 + t5) +
    (t6 + t7)), slots outside the local experts as zero terms. Only local slots read a row. One token per program, or
    with heavy_ptr the programs loop over the token list there ([count, tokens...])."""
    tl.static_assert(TOP_K == 8)
    if heavy_ptr is not None:
        n = tl.load(heavy_ptr)
        nxt = tl.load(heavy_ptr + 1 + tl.program_id(0))
        for i in range(tl.program_id(0), n, tl.num_programs(0)):
            m = nxt.to(tl.int64)
            # The next token id is read ahead of this token's work (list entries past the count are never used).
            nxt = tl.load(heavy_ptr + 1 + tl.minimum(i + tl.num_programs(0), n - 1))
            _fin_tree_token(y_ptr, w_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, out_ptr, m, H, local_start,
                            num_local, eps, gain, TOP_K, HAS_NORM, BLOCK_H, ROW_MAP, SLOT_ROWS)
    else:
        _fin_tree_token(y_ptr, w_ptr, scores_ptr, ids_ptr, pos_ptr, group_base, out_ptr,
                        tl.program_id(0).to(tl.int64), H, local_start, num_local, eps, gain, TOP_K, HAS_NORM, BLOCK_H,
                        ROW_MAP, SLOT_ROWS)


_TREE_PROGRAMS = 1024


def _finalize(T, *args, prefill=False, heavy=None, local_rows=False, **kw):
    """The finalize (one program per token): ``_finalize_tree_kernel`` for top-8 routing, else
    ``_finalize_sorted_kernel``. On the prefill path with top-8 routing, the sorted kernel takes the tokens whose
    slot-order sum equals serving's (``_fin_light``) and the tree path the others: in the same program up to
    ``_ROUTE_TILES_MAX_SLOTS`` slots; above, the light pass lists them in ``heavy`` (int32 [T + 1], first entry zeroed;
    allocated when None) for a ``_TREE_PROGRAMS``-program tree grid."""
    kw = dict(kw, num_warps=8, enable_tree_reduction=True)
    if kw["TOP_K"] != 8:
        _finalize_sorted_kernel[(T, )](*args, **kw)
    elif not prefill:
        _finalize_tree_kernel[(T, )](*args, **kw)
    elif T * kw["TOP_K"] <= _ROUTE_TILES_MAX_SLOTS:
        _finalize_sorted_kernel[(T, )](*args, LIGHT=True, TREE_HEAVY=True, LOCAL_ROWS=local_rows, **kw)
    else:
        if heavy is None:
            heavy = torch.zeros(T + 1, dtype=torch.int32, device=args[0].device)
        _finalize_sorted_kernel[(T, )](*args, LIGHT=True, heavy_ptr=heavy, LOCAL_ROWS=local_rows, **kw)
        _finalize_tree_kernel[(min(T, _TREE_PROGRAMS), )](*args, heavy_ptr=heavy, **kw)


class W4A4Weights(NamedTuple):
    """``grouped_gemm_mxfp``'s layout of the expert weights (see ``prepare_moe_mxfp4_w4a4_weights``)."""
    w13: torch.Tensor
    w13_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor


def prepare_moe_mxfp4_w4a4_weights(w13, w13_scale, w2, w2_scale):
    """Natural-layout expert weights -> ``W4A4Weights`` (gate and up rows permuted for the fused SwiGLU epilogue,
    weights and scales preshuffled), the layout ``moe_mxfp4_w4a4`` and ``moe_mxfp4_w4a4_decode`` read with
    ``weights_prepared=True``. Meant to run once at load time, replacing the natural copy."""
    w13p = grouped.permute_w13_for_swiglu_mxfp4(w13)
    w13sp = grouped.permute_w13_for_swiglu_mxfp4(w13_scale)
    return W4A4Weights(grouped.preshuffle_grouped_weight(w13p), grouped.preshuffle_grouped_weight_scale(w13sp),
                       grouped.preshuffle_grouped_weight(w2), grouped.preshuffle_grouped_weight_scale(w2_scale))


def pick_config(T):
    """Tile choice by token count (rows per expert are ~T * topk / E_total). Keys of ``stage2`` override the stage-2
    (down GEMM) tiles."""
    if T <= 512:
        return dict(BLOCK_M=32, BLOCK_N=128, BLOCK_K=128, NUM_BUFFERS=3, HALF_TAIL=False)
    if T <= 2048:
        return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=128, NUM_BUFFERS=3, HALF_TAIL=True)
    return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=128, NUM_BUFFERS=3, HALF_TAIL=True, stage2=dict(BLOCK_N=256))


def _launch(a, a_s, w, w_s, c, c_s, store_rows, tmap, n_out, k, fuse_silu_mul, cfg):
    meta0, meta1, count, max_tiles = tmap[:4]
    grid = (max_tiles * (n_out // cfg["BLOCK_N"]), )
    _w4a4_grouped_kernel[grid](a, a_s, w, w_s, c, c_s if c_s is not None else count,
                               store_rows if store_rows is not None else count, meta0, meta1, count, n_out, w.stride(0),
                               w_s.stride(0), K=k, BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
                               BLOCK_K=cfg["BLOCK_K"], NUM_BUFFERS=cfg["NUM_BUFFERS"], FUSE_SILU_MUL=fuse_silu_mul,
                               STORE_ROWS=store_rows is not None, HALF_TAIL=cfg.get("HALF_TAIL", False), num_warps=4)


def _check_prepared(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, shuffle16=False):
    T, K = x.shape
    if x.dtype != torch.bfloat16 or topk_ids.ndim != 2 or topk_ids.shape[0] != T or topk_weights.shape != topk_ids.shape:
        raise ValueError(f"{_OP}: x must be bf16 [T, K] with topk_ids and topk_weights [T, topk]")
    E, two_i, _ = w13.shape
    I, H = two_i // 2, w2.shape[1]
    r = 32 if shuffle16 else 128
    want = {
        "w13": (E, two_i, K // 2), "w13_scale": (E, two_i // r, K // 32 * r), "w2": (E, H, I // 2), "w2_scale":
        (E, H // r, I // 32 * r)
    }
    for name, w in (("w13", w13), ("w13_scale", w13_scale), ("w2", w2), ("w2_scale", w2_scale)):
        if w.dtype != torch.uint8 or tuple(w.shape) != want[name]:
            raise ValueError(f"{_OP}: {'shuffle16' if shuffle16 else 'prepared'} {name} must be uint8 "
                             f"{list(want[name])}; got {w.dtype} {list(w.shape)}")


def moe_mxfp4_a8w4(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, expert_start=0, post_norm_weight=None,
                   post_norm_eps=1e-6, post_norm_gain=0.0, out=None, routed_rows=None, slot_layout=None,
                   weight_layout="shuffle16"):
    """``moe_mxfp4_w4a4`` with MXFP8 activations: x and the SiLU(gate) * up intermediate are quantized to E4M3 with
    one E8M0 scale per 32, and both GEMMs run ``grouped_gemm_mxfp_a8w4_small`` (16-row tiles up to 8 expected routed
    rows per local expert, 32-row tiles above) on ``tlx.dot_scaled(e4m3, e2m1)``.

    ``weight_layout="shuffle16"`` (the default) takes the weights as shuffled in place for serving: w13 [E, 2I, K/2]
    with gate and up rows interleaved (gate j at row 2j, up j at 2j + 1) and w2 [E, H, I/2], both 16x16-shuffled (per
    16 rows, the rows' 16-byte K chunks in turn), and their scales [E, 2I/32, K] and [E, H/32, I] in n32k4 order (per 32
    rows, the rows' 4 scales of each 128-wide K step in turn), as AITER's ``moe_shuffle_weight(is_guinterleave=True,
    gate_up=True, layout=(16, 16))`` and ``moe_shuffle_scale`` lay them out. Its numerics are serving's: scales
    ceil_pow2(amax / 448) and an FP32 SwiGLU with silu in the tanh form g * 0.5 * (1 + tanh(g / 2)).
    ``weight_layout="prepared"`` takes the fields of
    ``prepare_moe_mxfp4_w4a4_weights``, with scales 2^(floor(log2(amax rounded to 2 mantissa bits)) - 8) and the gate
    and up products rounded to BF16. ``slot_layout`` as in ``moe_mxfp4_w4a4``; by default (None) the shuffle16 layout
    takes the slot-list path with 32-row tiles (above 8 expected routed rows per local expert), from
    ``_LIST_ROWS_MIN_SLOTS`` slots with the activations copied into list order (see the module docstring)."""
    if weight_layout not in ("shuffle16", "prepared"):
        raise ValueError(f"{_OP}: weight_layout must be 'shuffle16' or 'prepared'; got {weight_layout!r}")
    shuffle16 = weight_layout == "shuffle16"
    if shuffle16:
        # Serving may hold the packed E2M1 weights and E8M0 scales as one-byte dtypes other than uint8.
        w13, w13_scale, w2, w2_scale = (w.view(torch.uint8) if w.element_size() == 1 else w
                                        for w in (w13, w13_scale, w2, w2_scale))
    if slot_layout is None:
        slot_layout = shuffle16 and (topk_ids.numel() if routed_rows is None else routed_rows) > 8 * w13.shape[0]
    return _moe(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight, post_norm_eps,
                post_norm_gain, out, None, True, routed_rows, True, slot_layout, shuffle16)


def moe_mxfp4_w4a4(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, expert_start=0, post_norm_weight=None,
                   post_norm_eps=1e-6, post_norm_gain=0.0, out=None, cfg=None, weights_prepared=False, routed_rows=None,
                   slot_layout=False, weight_layout=None):
    """BF16 x [T, K] through the local experts [expert_start, expert_start + E) with natural-layout MXFP4 weights and
    MXFP4 activations (quantized per token before stage 1; the stage-1 output requantized before stage 2). Returns
    BF16 [T, H]: the routing-weighted sum over local experts (slots routed elsewhere contribute nothing). ``cfg``
    overrides ``pick_config`` (keys BLOCK_M, BLOCK_N, BLOCK_K, NUM_BUFFERS, HALF_TAIL, stage2). With
    ``weights_prepared``, the four weight tensors are the fields of ``prepare_moe_mxfp4_w4a4_weights`` and ``cfg`` is
    ignored. ``routed_rows`` is the expected number of slots routed to the local experts (default T * topk, every slot
    local); with prepared weights, up to 512 expected routed rows run ``grouped_gemm_mxfp_w4a4_small`` (16- or 32-row
    tiles in small workgroups) and more run ``grouped_gemm_mxfp``'s 128-row tiles, both with the SiLU * up
    requantization fused into the gate/up GEMM. The result does not depend on ``routed_rows``, only the speed does.
    By default the small-tile path copies each local slot's activations to its expert-sorted row (one routing launch,
    no zeroed buffer, up to ``_ROUTE_TILES_MAX_SLOTS`` slots). ``slot_layout=True`` (opt-in) runs the four-kernel
    slot-list path instead (see the module docstring), with less workspace and the same result, only with prepared or
    shuffle16 weights, at most 512 expected routed rows (any number with shuffle16) and at most
    ``_ROUTE_TILES_MAX_SLOTS`` slots; otherwise it takes the packed path. A negative ``routed_rows`` raises
    ``ValueError``.

    ``weight_layout="shuffle16"`` takes serving's single weight copy: w13 [E, 2I, K/2] with gate and up rows
    interleaved (gate j at row 2j, up j at 2j + 1) and w2 [E, H, I/2], both 16x16-shuffled (per 16 rows, the rows'
    16-byte K chunks in turn), and their scales [E, 2I/32, K] and [E, H/32, I] in n32k4 order (per 32 rows, the rows'
    4 scales of each 128-wide K step in turn), as AITER's ``moe_shuffle_weight(is_guinterleave=True, gate_up=True,
    layout=(16, 16))`` and ``moe_shuffle_scale`` lay them out. It always runs the small tiles, and its stage-1 epilogue
    follows AITER's Gluon moe_gemm_a4w4: the FP32 silu(gate) * up is rounded to BF16 before the MXFP4 quantization.
    ``weight_layout="prepared"`` is ``weights_prepared=True``."""
    if weight_layout not in (None, "prepared", "shuffle16"):
        raise ValueError(f"{_OP}: weight_layout must be None, 'prepared' or 'shuffle16'; got {weight_layout!r}")
    shuffle16 = weight_layout == "shuffle16"
    if shuffle16:
        w13, w13_scale, w2, w2_scale = (w.view(torch.uint8) if w.element_size() == 1 else w
                                        for w in (w13, w13_scale, w2, w2_scale))
    return _moe(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight, post_norm_eps,
                post_norm_gain, out, cfg, weights_prepared or weight_layout is not None, routed_rows, False,
                slot_layout, shuffle16)


def _moe(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight, post_norm_eps,
         post_norm_gain, out, cfg, weights_prepared, routed_rows, a8, slot_layout, shuffle16=False):
    if weights_prepared:
        _check_prepared(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, shuffle16)
    else:
        _check_inputs(x, topk_weights, topk_ids, w13, w13_scale, w2, w2_scale, op=_OP)
    T, K = x.shape
    E, two_i, _ = w13.shape
    I = two_i // 2
    H = w2.shape[1]
    topk = topk_ids.shape[1]
    num_valid = T * topk
    dev = x.device
    a16w4._check_post_norm(_OP, post_norm_weight, H, dev)
    if out is None:
        out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    elif out.shape != (T, H) or out.dtype != torch.bfloat16 or not out.is_contiguous() or out.device != dev:
        raise ValueError(f"{_OP}: out must be a contiguous bf16 [{T}, {H}] tensor on {dev}")
    if routed_rows is not None and routed_rows < 0:
        raise ValueError(f"{_OP}: routed_rows must be non-negative; got {routed_rows}")
    if T == 0:
        return out
    cfg = cfg or pick_config(T)
    cfg2 = dict(cfg, **cfg.get("stage2", {}))
    for dim, size, block in (("K", K, cfg["BLOCK_K"]), ("I", I, cfg2["BLOCK_K"]), ("I", I, cfg["BLOCK_N"]),
                             ("H", H, cfg2["BLOCK_N"])):
        if size % block:
            raise ValueError(f"{_OP}: {dim}={size} is not a multiple of the tile ({block})")
    for dim, size in (("K", K), ("I", I)):
        if size % 512:
            raise ValueError(f"{_OP}: {dim}={size} is not a multiple of 512 (the TDM-loaded scale rows, {dim} / 32 "
                             f"bytes, must be whole 16-byte units)")
    for name, w in (("w13", w13), ("w13_scale", w13_scale), ("w2", w2), ("w2_scale", w2_scale)):
        if not w.is_contiguous():
            raise ValueError(f"{_OP}: {name} must be contiguous")

    ids = topk_ids.contiguous()
    expected_rows = num_valid if routed_rows is None else routed_rows
    # Each slot-listing program scans every slot, so above _ROUTE_TILES_MAX_SLOTS slots the packed path runs.
    if (slot_layout and weights_prepared and (a8 or shuffle16 or expected_rows <= 512)
            and num_valid <= _ROUTE_TILES_MAX_SLOTS):
        return _run_slots(x, topk_weights, ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight,
                          post_norm_eps, post_norm_gain, out, expected_rows, a8, shuffle16)
    return _run_routed(x, topk_weights, ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight,
                       post_norm_eps, post_norm_gain, out, cfg, cfg2, weights_prepared, routed_rows, a8=a8,
                       shuffle16=shuffle16)


def _run_slots(x, topk_weights, ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight, post_norm_eps,
               post_norm_gain, out, expected_rows, a8, shuffle16=False):
    """Prepared or shuffle16 weights, small tiles: one kernel lists the local slots in expert order (int32
    [T * topk], with per-expert counts) and quantizes each token once ([T, K]); FC1 gathers token rows through the list
    and writes the [T * topk, I] intermediate in list order, FC2 reads it by TDM and writes row s of y for slot s, and
    the finalize reads row t * topk + j. A8W4 with shuffle16 weights from ``_LIST_ROWS_MIN_SLOTS`` slots copies the
    token rows into list order first (``_list_place_kernel``, which also writes the slot -> row map and the tile map),
    so both GEMMs read TDM-loaded list rows and write list rows, and the finalize maps each slot to its row. All
    workspace is per call (no state carried between calls)."""
    T, K = x.shape
    E, two_i, _ = w13.shape
    I = two_i // 2
    H = w2.shape[1]
    topk = ids.shape[1]
    num_valid = T * topk
    dev = x.device
    qdt = torch.float8_e4m3fn if a8 else torch.uint8
    xq = _alloc((T, K if a8 else K // 2), qdt, dev)
    xs = _alloc((T, K // 32), torch.uint8, dev)
    slots = _alloc((num_valid, ), torch.int32, dev)
    counts = _alloc((E, ), torch.int32, dev)
    xg = x if x.stride(1) == 1 else x.contiguous()
    block_k = 4096
    while K % block_k:
        block_k //= 2
    _route_quant_slots_kernel[(E + T, )](xg, xq, xs, ids, slots, counts, expert_start, xg.stride(0), num_valid, E=E,
                                         K=K, TOP_K=topk, BLOCK_K=block_k,
                                         BLOCK_S=min(triton.next_power_of_2(num_valid),
                                                     4096), FP8=a8, ROUND_UP=shuffle16, num_warps=4)
    list_rows = a8 and shuffle16 and num_valid >= _LIST_ROWS_MIN_SLOTS and (K // 32) & (K // 32 - 1) == 0
    prefill = list_rows and _prefill(a8, shuffle16, num_valid, H)
    block_m = _PREFILL_BLOCK_M if prefill else 16 if expected_rows <= 8 * E else 32
    hq = _alloc((num_valid, I if a8 else I // 2), qdt, dev)
    hs = _alloc((_hs_rows(num_valid, E, block_m, prefill), I // 32), torch.uint8, dev)
    y = _alloc((num_valid, H), torch.bfloat16, dev)
    gemm = small.grouped_gemm_mxfp_a8w4_small if a8 else small.grouped_gemm_mxfp_w4a4_small
    lay = dict(weight_layout="shuffle16") if shuffle16 else {}
    has_norm = post_norm_weight is not None
    # The copy kernel moves each row's K / 32 scale bytes as one power-of-two block.
    if list_rows:
        xql = _alloc((num_valid, K), qdt, dev)
        xsl = _alloc((num_valid, K // 32), torch.uint8, dev)
        row_map = _alloc((num_valid, ), torch.int32, dev)
        max_tiles = triton.cdiv(num_valid, block_m) + E
        meta0 = _alloc((max_tiles, ), torch.int64, dev)
        meta1 = _alloc((max_tiles, ), torch.int64, dev)
        count = _alloc((2, ), torch.int64, dev)
        rows_per_program = 16
        grid = (max(triton.cdiv(num_valid, rows_per_program), E), )
        tiles_per_group = triton.next_power_of_2(triton.cdiv(num_valid, block_m))
        _list_place_kernel[grid](xq, xs, slots, counts, xql, xsl, row_map, meta0, meta1, count, topk, E=E,
                                 E_P2=triton.next_power_of_2(E), K=K, R=rows_per_program,
                                 BLOCK_K=1024 if K % 1024 == 0 else 512, BLOCK_M=block_m,
                                 MAX_TILES_PER_GROUP=tiles_per_group, num_warps=4)
        tmap = grouped.GroupedTileMap(meta0, meta1, count, num_valid, block_m)
        configs = _a8w4_prefill_configs(T, K, I, H, E, topk, list_rows=True) if prefill else None
        if prefill:
            cfg1, cfg2 = configs or (_PREFILL_CFG[1], _PREFILL_CFG[2])
        else:
            cfg1 = dict(_small_cfg(1, expected_rows, E, a8, shuffle16), **_schedule(1, a8, shuffle16, num_valid))
            cfg2 = dict(_small_cfg(2, expected_rows, E, a8, shuffle16), **_schedule(2, a8, shuffle16, num_valid))
        gemm(xql, xsl, w13, w13_scale, tmap, hq, out_scale=hs, epilogue=_fc1_epilogue(a8, shuffle16), **cfg1, **lay)
        gemm(hq, hs, w2, w2_scale, tmap, y, **cfg2, **lay)
        _finalize(T, y,
                  post_norm_weight.contiguous() if has_norm else out,
                  topk_weights.to(torch.float32).contiguous(), ids, row_map, counts, out, H, expert_start, E,
                  float(post_norm_eps), float(post_norm_gain), TOP_K=topk, HAS_NORM=has_norm,
                  BLOCK_H=triton.next_power_of_2(H), ROW_MAP=True, prefill=prefill, local_rows=configs is not None)
        return out
    tiles = small.SlotTiles(counts, slots, num_valid, block_m, topk, False)
    gemm(xq, xs, w13, w13_scale, tiles, hq, out_scale=hs, epilogue=_fc1_epilogue(a8, shuffle16),
         **_small_cfg(1, expected_rows, E, a8, shuffle16), **lay)
    gemm(hq, hs, w2, w2_scale, tiles._replace(slot_div=0, scatter_out=True), y,
         **_small_cfg(2, expected_rows, E, a8, shuffle16), **lay)
    # ids and counts stand in for pos_ptr and group_base, which SLOT_ROWS never reads.
    _finalize(T, y,
              post_norm_weight.contiguous() if has_norm else out,
              topk_weights.to(torch.float32).contiguous(), ids, ids, counts, out, H, expert_start, E,
              float(post_norm_eps), float(post_norm_gain), TOP_K=topk, HAS_NORM=has_norm,
              BLOCK_H=triton.next_power_of_2(H), SLOT_ROWS=True)
    return out


def _fc1_epilogue(a8, shuffle16):
    # The shuffle16 layout interleaves gate and up rows; the prepared one permutes them (permute_w13_for_swiglu_mxfp4).
    if shuffle16:
        return "swiglu_mxfp8_interleaved" if a8 else "swiglu_mxfp4_interleaved"
    return "swiglu_mxfp8" if a8 else "swiglu_mxfp4"


def _small_cfg(stage, expected_rows, E, a8=False, shuffle16=False):
    """``grouped_gemm_mxfp_w4a4_small`` / ``_a8w4_small`` tiles of the small-tile paths by stage and expected routed
    rows, from Tier5 EP8 sweeps (32 local experts, top-8, K = I = H = 4096): 16-row tiles up to 8 routed rows per local
    expert; above, 32-row tiles with ``mixed_m`` (a tile of at most 16 rows runs the 16-row body), so an expert's
    weights are read once. Stage 1 runs the fused SwiGLU epilogue, which needs 256-column tiles. Gathered MXFP8 rows
    take 128-wide K steps (256-byte rows per step leave the row copies exposed). The weights, read once per tile, stream
    past L2: non-temporal in stage 1, uncached in stage 2. The shuffle16 layout loads each 16-row group of weights as
    its own run, so it takes four waves to keep enough of them in flight."""
    mixed = expected_rows > 8 * E
    if shuffle16 and stage == 2:
        if 40 < expected_rows <= 48:
            cfg = (128, 256, 4, 4)
        elif 48 < expected_rows <= 96:
            cfg = (256, 128, 2, 4)
        elif 96 < expected_rows <= 128:
            cfg = (128, 128, 4, 4)
        else:
            cfg = (256, 128, 4, 4)
    elif shuffle16 and not mixed and (expected_rows <= 40 or expected_rows > 96):
        cfg = (256, 256, 2, 4) if expected_rows <= 40 else (256, 128, 4, 4)
    elif stage == 2:
        if mixed:
            cfg = (256, 128, 4, 4) if a8 else (128, 256, 2, 2)
        elif expected_rows <= 40:
            cfg = (256, 128, 4, 2)
        elif expected_rows <= 96:
            cfg = (128, 256, 4, 4)
        else:
            cfg = (128, 128, 4, 4)
    elif a8:
        if expected_rows <= 40:
            cfg = (256, 128, 2, 2)
        else:
            cfg = (256, 128, 3, 4)
    else:
        cfg = (256, 128, 3, 4) if 40 < expected_rows <= 96 else (256, 256, 2, 4)
    return dict(block_n=cfg[0], block_k=cfg[1], num_buffers=cfg[2], num_warps=cfg[3], mixed_m=mixed,
                weight_cache=".cs" if stage == 1 else ".cv")


# From this many slots (T * topk), A8W4 with shuffle16 weights copies the slot-list rows into list order and the
# small GEMMs peel their ring drain; from _M_GROUP_MIN_ROWS rows the gate/up GEMM also runs _M_GROUP M tiles per weight
# tile back to back. Below, the extra copy launch and the M grouping cost more than they save (Tier5 EP8 sweeps).
_LIST_ROWS_MIN_SLOTS = 1024
_M_GROUP_MIN_ROWS = 4096
_M_GROUP = 16


def _schedule(stage, a8, shuffle16, num_valid):
    """Schedule-only options (no effect on the result) of the A8W4 shuffle16 small GEMMs over num_valid TDM-read rows:
    peeled drains from ``_LIST_ROWS_MIN_SLOTS`` slots, M-grouped gate/up tiles from ``_M_GROUP_MIN_ROWS`` rows."""
    if not (a8 and shuffle16) or num_valid < _LIST_ROWS_MIN_SLOTS:
        return {}
    return dict(peeled_drain=True, m_group=_M_GROUP if stage == 1 and num_valid >= _M_GROUP_MIN_ROWS else 1)


# Prefill: from _PREFILL_MIN_SLOTS slots (T * topk), A8W4 with shuffle16 weights runs both GEMMs on 128-row tiles (one
# tile map) as FlyDSL's prefill tile, 128 x 256 x 256 with 2 buffers and 4 waves, here as two 128-wide K subtiles
# (<= 512 VGPRs, 2 workgroups per CU); tiles of at most 64 rows run the 64-row body. FC1 quantizes in registers,
# writes the FP8 tile by tensor store and its scales tile-blocked: row-major, the 4 scale bytes per row of a tile
# land in 128 cache lines, and those partial-line writes slowed the TDM loads of the workgroup sharing the CU. FC2
# reads the blocked scales and writes each BF16 tile by tensor store.
_PREFILL_MIN_SLOTS = 8192
_PREFILL_BLOCK_M = 128
_PREFILL_CFG = {
    1:
    dict(block_n=256, block_k=256, num_buffers=2, num_warps=4, mixed_m=True, weight_cache="none", m_group=16,
         peeled_drain=True, k_subtiles=2, waves_per_eu=2, scalar_meta=True, b_row_pad=True, tiles_per_warp=(1, 4),
         acc_epilogue=True, split_tdm=True, blocked_scales=True),
    2:
    dict(block_n=256, block_k=256, num_buffers=2, num_warps=4, mixed_m=True, weight_cache="none", m_group=16,
         peeled_drain=True, k_subtiles=2, waves_per_eu=2, scalar_meta=True, b_row_pad=True, store_lds=True,
         split_tdm=True, blocked_scales=True),
}


def _prefill(a8, shuffle16, num_valid, H):
    # FC2's 256-column tiles need H % 256 (K and I are multiples of 512); other shapes keep the small-tile configs.
    return a8 and shuffle16 and num_valid >= _PREFILL_MIN_SLOTS and H % 256 == 0


def _hs_rows(num_valid, E, block_m, prefill):
    """FC1 output scale rows: one per routed row, or on the prefill path (tile-blocked) a 128-row block per possible
    tile."""
    if prefill:
        return max(num_valid, (triton.cdiv(num_valid, block_m) + min(E, num_valid) - 1) * block_m + 1)
    return num_valid


_ROUTE_TILES_MAX_SLOTS = 16384


def _route(ids, expert_start, E, num_valid, block_m, zeroed=0):
    """Each slot's rank in its local expert (pos, -1 for remote slots), the per-expert counts and the tile map (the
    tuple of ``a16w4._tile_map``). Up to ``_ROUTE_TILES_MAX_SLOTS`` slots, ``_route_tiles_kernel`` (one program per
    local expert reads every slot); above, the atomic count on a zeroed buffer and ``a16w4._tile_map``, the zero fill
    covering ``zeroed`` more int32 after the counts, returned as a fourth value when ``zeroed`` > 0."""
    dev = ids.device
    pos = torch.empty(num_valid, dtype=torch.int32, device=dev)
    if num_valid > _ROUTE_TILES_MAX_SLOTS:
        counts = torch.zeros(E + zeroed, dtype=torch.int32, device=dev)
        extra, counts = counts[E:], counts[:E]
        a16w4._route_count_kernel[(triton.cdiv(num_valid, 1024), )](ids, pos, counts, num_valid, expert_start, E=E,
                                                                    BLOCK=1024, num_warps=4)
        if zeroed:
            return pos, counts, a16w4._tile_map(counts, num_valid, block_m), extra
        return pos, counts, a16w4._tile_map(counts, num_valid, block_m)
    max_tiles = triton.cdiv(num_valid, block_m) + E
    counts = torch.empty(E, dtype=torch.int32, device=dev)
    group_base = torch.empty(E, dtype=torch.int32, device=dev)
    meta0 = torch.empty(max_tiles, dtype=torch.int64, device=dev)
    meta1 = torch.empty_like(meta0)
    count = torch.empty(2, dtype=torch.int64, device=dev)
    _route_tiles_kernel[(E, )](ids, pos, counts, group_base, meta0, meta1, count, num_valid, expert_start, E=E,
                               E_P2=triton.next_power_of_2(E), BLOCK_M=block_m,
                               MAX_TILES_PER_GROUP=triton.next_power_of_2(triton.cdiv(num_valid, block_m)),
                               BLOCK_S=min(triton.next_power_of_2(num_valid), 4096), num_warps=4)
    return pos, counts, (meta0, meta1, count, max_tiles, group_base)


def _a8w4_prefill_configs(T, K, I, H, E, topk, list_rows=False):
    """Specialize only the measured EP8 shapes. Keep the generic prefill path elsewhere."""
    if not (E == 32 and K == I == H == 4096 and topk == 8 and T in (1024, 2048, 4096, 8192, 16384)):
        return None

    # Preserve the list path's M swizzle. On the packed path traverse adjacent
    # N tiles for the same activation rows before changing M.
    fc1, fc2 = _PREFILL_CFG[1].copy(), _PREFILL_CFG[2].copy()
    if not list_rows:
        fc1.update(m_group=1)
        fc2.update(m_group=1)
    if T == 1024:
        fc1.update(tail32=True)
        fc2.update(tail32=True)
    elif T == 8192:
        fc1.update(prefetch="weights")
    elif T == 16384:
        # Budget twice the balanced row count plus per-expert rounding. A
        # grid-stride pass handles any FC1 overflow without a host count read.
        prefix = triton.cdiv(2 * T, _PREFILL_BLOCK_M) + E - 1
        fc1.update(persistent_groups=384, direct_m=prefix, prefetch="activations")
        fc2.update(persistent_groups=1536, prefetch="activations")
    return fc1, fc2


def _run_routed(x, topk_weights, ids, w13, w13_scale, w2, w2_scale, expert_start, post_norm_weight, post_norm_eps,
                post_norm_gain, out, cfg, cfg2, weights_prepared, routed_rows, a8=False, shuffle16=False):
    T, K = x.shape
    E, two_i, _ = w13.shape
    I = two_i // 2
    H = w2.shape[1]
    topk = ids.shape[1]
    num_valid = T * topk
    dev = x.device
    use_grouped = weights_prepared
    expected_rows = num_valid if routed_rows is None else routed_rows
    grouped_block_m = 128 if expected_rows > 512 and not (a8 or shuffle16) else (16 if expected_rows <= 8 * E else 32)
    prefill = use_grouped and _prefill(a8, shuffle16, num_valid, H)
    if prefill:
        grouped_block_m = _PREFILL_BLOCK_M
    # The prefill finalize's heavy-token list ([count, tokens...]) shares the counts' zero fill.
    zeroed = T + 1 if prefill and topk == 8 and num_valid > _ROUTE_TILES_MAX_SLOTS else 0
    routed = _route(ids, expert_start, E, num_valid, grouped_block_m if use_grouped else cfg["BLOCK_M"], zeroed)
    pos, split_sizes, tmap = routed[:3]
    heavy = routed[3] if zeroed else None
    # Expert-sorted prefill can reuse the order buffer for absolute output rows.
    configs = _a8w4_prefill_configs(T, K, I, H, E, topk) if prefill else None
    row_map = configs is not None or (prefill and E == 32 and K == I == H == 4096 and topk == 8
                                      and 2048 < T < 16384)
    order = torch.empty(num_valid, dtype=torch.int32 if row_map else torch.int64, device=dev)
    xq = _alloc((num_valid, K) if a8 else (num_valid, K // 2), torch.float8_e4m3fn if a8 else torch.uint8, dev)
    xs = _alloc((num_valid, K // 32), torch.uint8, dev)
    xg = x if x.stride(1) == 1 else x.contiguous()
    if T <= 512:
        # One token per program over the whole row (up to 4096 columns per step).
        block_t, block_k, place_warps = 1, 4096, 4
    else:
        block_t, block_k, place_warps = (64 if T > 1024 else 16), (256 if T <= 1024 else 512), 0
    block_k = min(K, block_k)
    while K % block_k:
        block_k //= 2
    if row_map:
        _local_quant[(T, )](xg, xq, xs, ids, pos, tmap[4], order, expert_start, xg.stride(0), K=K, TOP_K=8, num_warps=4)
    else:
        _quant_place_kernel[(triton.cdiv(T,
                                         block_t), K // block_k)](xg, xq, xs, order, ids, pos, tmap[4], T, expert_start,
                                                                  xg.stride(0), K=K, TOP_K=topk, BLOCK_T=block_t,
                                                                  BLOCK_K=block_k, STORE_ORDER=not use_grouped,
                                                                  SKIP_REMOTE=T > 128, FP8=a8, ROUND_UP=shuffle16,
                                                                  num_warps=place_warps or block_k // 64)
    hq = _alloc((num_valid, I) if a8 else (num_valid, I // 2), torch.float8_e4m3fn if a8 else torch.uint8, dev)
    hs = _alloc((_hs_rows(num_valid, E, grouped_block_m, prefill), I // 32), torch.uint8, dev)
    y = _alloc((num_valid, H), torch.bfloat16, dev)
    if use_grouped:
        gtm = grouped.GroupedTileMap(tmap[0], tmap[1], tmap[2], num_valid, grouped_block_m)
        kw = dict(tile_map=gtm, w_preshuffled=True, w_scale_preshuffled=True, rows_upper_bound=True)
        lay = dict(weight_layout="shuffle16") if shuffle16 else {}
        if prefill:
            fc1, fc2 = configs or (_PREFILL_CFG[1], _PREFILL_CFG[2])
            small.grouped_gemm_mxfp_a8w4_small(xq, xs, w13, w13_scale, gtm, hq, out_scale=hs,
                                               epilogue=_fc1_epilogue(True, shuffle16), **fc1, **lay)
            small.grouped_gemm_mxfp_a8w4_small(hq, hs, w2, w2_scale, gtm, y, **fc2, **lay)
        elif grouped_block_m == 128:
            grouped.grouped_gemm_mxfp(xq, xs, w13, w13_scale, split_sizes, out=hq, out_scale=hs,
                                      epilogue="swiglu_mxfp4", act_quant="aiter", **kw)
            grouped.grouped_gemm_mxfp(hq, hs, w2, w2_scale, split_sizes, out=y, **kw)
        elif a8:
            small.grouped_gemm_mxfp_a8w4_small(xq, xs, w13, w13_scale, gtm, hq, out_scale=hs,
                                               epilogue=_fc1_epilogue(True, shuffle16),
                                               **_small_cfg(1, expected_rows, E, True, shuffle16),
                                               **_schedule(1, True, shuffle16, num_valid), **lay)
            small.grouped_gemm_mxfp_a8w4_small(hq, hs, w2, w2_scale, gtm, y,
                                               **_small_cfg(2, expected_rows, E, True, shuffle16),
                                               **_schedule(2, True, shuffle16, num_valid), **lay)
        else:
            small.grouped_gemm_mxfp_w4a4_small(xq, xs, w13, w13_scale, gtm, hq, out_scale=hs,
                                               epilogue=_fc1_epilogue(False, shuffle16),
                                               **_small_cfg(1, expected_rows, E, False, shuffle16), **lay)
            small.grouped_gemm_mxfp_w4a4_small(hq, hs, w2, w2_scale, gtm, y,
                                               **_small_cfg(2, expected_rows, E, False, shuffle16), **lay)
        has_norm = post_norm_weight is not None
        _finalize(T, y,
                  post_norm_weight.contiguous() if has_norm else out,
                  topk_weights.to(torch.float32).contiguous(), ids,
                  order if row_map else pos, tmap[4], out, H, expert_start, E, float(post_norm_eps),
                  float(post_norm_gain), TOP_K=topk, HAS_NORM=has_norm, BLOCK_H=triton.next_power_of_2(H),
                  prefill=prefill, heavy=heavy, ROW_MAP=row_map, local_rows=row_map)
        return out
    _launch(xq, xs, w13, w13_scale, hq, hs, None, tmap, I, K, True, cfg)
    tmap2 = tmap if cfg2["BLOCK_M"] == cfg["BLOCK_M"] else a16w4._tile_map(split_sizes, num_valid, cfg2["BLOCK_M"])
    _launch(hq, hs, w2, w2_scale, y, None, order, tmap2, H, I, False, cfg2)

    a16w4._finalize(y, topk_weights, ids, out, expert_start, E, post_norm_weight, post_norm_eps, post_norm_gain)
    return out
