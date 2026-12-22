"""BF16 page64 GQA decode for gfx1250.

One CTA handles a sequence, KV head and context partition. Two or three TDM
stages feed explicitly laid out WMMA operands. Large-capacity plans bound
split work and merging by live lengths while retaining FP32 partial results.
"""

import os
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..._catalog import InvalidInput
from ..._launch_plan import _buffers, _check_explicit_target, _execute, Launch, LaunchPlan


@triton.jit
def _dot(a, b, c, LAYOUT: tl.constexpr):
    a = tlx.require_layout(a, tlx.dot_operand_layout(0, LAYOUT, k_width=8))
    b = tlx.require_layout(b, tlx.dot_operand_layout(1, LAYOUT, k_width=8))
    c = tlx.require_layout(c, LAYOUT)
    return tl.dot(a, b, c)


@triton.jit
def _load_packed_operand(buffer, slot, LAYOUT: tl.constexpr):
    # View the physical [8, 64, 8] page as a matrix before loading it.
    # Keeping the load in the WMMA operand layout avoids a live register copy.
    view = tlx.local_reshape(tlx.local_view(buffer, slot), (8, 64, 8))
    view = tlx.local_reshape(tlx.local_trans(view, (0, 2, 1)), (64, 64))
    return tlx.local_load(view, layout=tlx.dot_operand_layout(1, LAYOUT, k_width=8), relaxed=True)


@triton.jit
def _qk_update(q, k, maximum, denom, base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr):
    pos = base + n
    scores = _dot(q, k, tl.zeros((BM, BN), tl.float32), LAYOUT) * (SCALE * 1.4426950408889634)
    full = base + BN <= length - QLEN + 1
    if WINDOW:
        full &= base >= length - WINDOW
    if not full:
        qpos = length - QLEN + m // 8
        valid = (pos[None, :] <= qpos[:, None]) & (pos[None, :] < length)
        if WINDOW:
            valid &= pos[None, :] > qpos[:, None] - WINDOW
        scores = tl.where(valid, scores, -float('inf'))
    new_max = tl.maximum(maximum, tl.max(scores, 1))
    safe_max = tl.where(new_max == -float('inf'), 0., new_max)
    p = tl.exp2(scores - safe_max[:, None])
    alpha = tl.exp2(maximum - safe_max)
    denom = denom * alpha + tl.sum(p, 1)
    return p, alpha, new_max, denom, full


@triton.jit
def _pv_update(p, v, acc, alpha, base, length, n, full, QLEN: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr,
               PACKED: tl.constexpr, LAYOUT: tl.constexpr):
    pos = base + n
    if PACKED and QLEN > 1:
        needs_v_mask = base + BN > length
        if WINDOW:
            needs_v_mask |= base < tl.maximum(length - QLEN - WINDOW + 1, 0)
        if needs_v_mask:
            valid_v = pos < length
            if WINDOW:
                valid_v &= pos >= tl.maximum(length - QLEN - WINDOW + 1, 0)
            # Convert the small row mask before broadcasting it. All-ones
            # preserves every BF16 bit; zero clears poisoned page padding.
            mask_v = tlx.require_layout(-valid_v.to(tl.int16),
                                        tlx.slice_layout(tlx.dot_operand_layout(1, LAYOUT, k_width=8), 1))
            mask_v = tl.broadcast_to(mask_v[:, None], (BN, 64))
            v = (v.to(tl.int16, bitcast=True) & mask_v).to(tl.bfloat16, bitcast=True)
    elif not full:
        valid_v = pos < length
        if WINDOW:
            valid_v &= pos >= tl.maximum(length - QLEN - WINDOW + 1, 0)
        v = tl.where(valid_v[:, None], v, 0.)
    # BF16 matrix operands, with FP32 score/output and normalizer accumulation.
    return _dot(p.to(tl.bfloat16), v, acc * alpha[:, None], LAYOUT)


@triton.jit
def _prefetched_tile(q, kd, vd, kb, vb, base, slot, next_phys, length, h, m, n, acc, maximum, denom, BN: tl.constexpr,
                     BM: tl.constexpr, QLEN: tl.constexpr, WINDOW: tl.constexpr, PACKED: tl.constexpr,
                     LAYOUT: tl.constexpr, SCALE: tl.constexpr, REG: tl.constexpr, KH: tl.constexpr,
                     REFILL: tl.constexpr):
    if REFILL:
        tlx.async_amd_descriptor_wait(2)
    # This helper is reached only by the packed q1/global specialization.
    tl.static_assert(PACKED and QLEN == 1 and WINDOW == 0)
    kr = tlx.local_load(tlx.local_view(kb, slot), layout=REG, relaxed=True)
    vr = tlx.local_load(tlx.local_view(vb, slot), layout=REG, relaxed=True)
    v = tl.reshape(tl.permute(tl.reshape(vr, (8, 64, 8)), (0, 2, 1)), (64, 64))
    # Every reader has finished current K/V before those stages are refilled.
    if REFILL:
        tlx.workgroup_barrier()
        tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, slot), [(next_phys * KH + h) * (8 if PACKED else 64), 0],
                                      clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
        tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, slot), [(next_phys * KH + h) * (8 if PACKED else 64), 0],
                                      clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
    k = tl.reshape(tl.permute(tl.reshape(kr, (8, 64, 8)), (0, 2, 1)), (64, 64))
    p, alpha, new_max, denom, full = _qk_update(q, k, maximum, denom, base, length, m, n, QLEN, WINDOW, BM, BN, LAYOUT,
                                                SCALE)
    acc = _pv_update(p, v, acc, alpha, base, length, n, full, QLEN, WINDOW, BN, PACKED, LAYOUT)
    maximum = new_max
    return acc, maximum, denom


@triton.jit
def _partition_step(length, tiles, NS: tl.constexpr, CAPS: tl.constexpr):
    step = tl.cdiv(tiles, NS)
    for i in tl.static_range(len(CAPS) - 1, -1, -1):
        bound = CAPS[i][0]
        count = CAPS[i][1]
        step = tl.where(length <= bound, tl.cdiv(tiles, count), step)
    return step


@triton.jit
def _load_kv_fused(kd, vd, k_dest, v_dest, offsets):
    # Four-warp speculative decode gives each load a disjoint pair of warps.
    k_tile = tlx.update_tensor_descriptor(kd, offsets, clamp_bounds=False)
    v_tile = tlx.update_tensor_descriptor(vd, offsets, clamp_bounds=False)
    tlx.async_amd_descriptor_load_fused(((k_tile, k_dest, 3), (v_tile, v_dest, 12)), cache_modifier=".cs")


@triton.jit
def _ring_compute(q, kb, vb, slot, acc, maximum, denom, base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr):
    tl.static_assert(QLEN > 1)
    k = _load_packed_operand(kb, slot, LAYOUT)
    p, alpha, new_max, denom, full = _qk_update(q, k, maximum, denom, base, length, m, n, QLEN, WINDOW, BM, BN, LAYOUT,
                                                SCALE)
    v = _load_packed_operand(vb, slot, LAYOUT)
    acc = _pv_update(p, v, acc, alpha, base, length, n, full, QLEN, WINDOW, BN, True, LAYOUT)
    return acc, new_max, denom


@triton.jit
def _visible(base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr):
    pos = base + n
    qpos = length - QLEN + m // 8
    valid = (pos[None, :] <= qpos[:, None]) & (pos[None, :] < length)
    if WINDOW:
        valid &= pos[None, :] > qpos[:, None] - WINDOW
    return valid


@triton.jit
def _visible_value(v, base, length, n, QLEN: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr,
                   LAYOUT: tl.constexpr):
    # Zero poisoned page padding; masked scores alone do not prevent 0 * NaN.
    needs_v_mask = base + BN > length
    if WINDOW:
        needs_v_mask |= base < tl.maximum(length - QLEN - WINDOW + 1, 0)
    if needs_v_mask:
        pos = base + n
        valid_v = pos < length
        if WINDOW:
            valid_v &= pos >= tl.maximum(length - QLEN - WINDOW + 1, 0)
        mask_v = tlx.require_layout(-valid_v.to(tl.int16),
                                    tlx.slice_layout(tlx.dot_operand_layout(1, LAYOUT, k_width=8), 1))
        mask_v = tl.broadcast_to(mask_v[:, None], (BN, 64))
        v = (v.to(tl.int16, bitcast=True) & mask_v).to(tl.bfloat16, bitcast=True)
    return v


@triton.jit
def _reference_tile(q, kb, vb, slot, base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr, BM: tl.constexpr,
                    BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr):
    # The first consumed tile fixes each row's softmax reference. Later tiles
    # then need no running maximum or accumulator rescaling.
    tl.static_assert(QLEN > 1)
    k = _load_packed_operand(kb, slot, LAYOUT)
    scores = _dot(q, k, tl.zeros((BM, BN), tl.float32), LAYOUT) * (SCALE * 1.4426950408889634)
    full = base + BN <= length - QLEN + 1
    if WINDOW:
        full &= base >= length - WINDOW
    if not full:
        scores = tl.where(_visible(base, length, m, n, QLEN, WINDOW), scores, -float('inf'))
    reference = tl.max(scores, 1)
    center = tl.where(reference == -float('inf'), 0., reference)
    p = tl.exp2(scores - center[:, None]).to(tl.bfloat16)
    v = _visible_value(_load_packed_operand(vb, slot, LAYOUT), base, length, n, QLEN, WINDOW, BN, LAYOUT)
    weight = _dot(p, tl.full((BN, 16), 1.0, tl.bfloat16), tl.zeros((BM, 16), tl.float32), LAYOUT)
    acc = _dot(p, v, tl.zeros((BM, 64), tl.float32), LAYOUT)
    return acc, weight, reference, center


@triton.jit
def _fixed_tile(q, kb, vb, slot, acc, weight, center, base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr):
    tl.static_assert(QLEN > 1)
    k = _load_packed_operand(kb, slot, LAYOUT)
    x = _dot(q, k, tl.zeros((BM, BN), tl.float32), LAYOUT) * (SCALE * 1.4426950408889634) - center[:, None]
    full = base + BN <= length - QLEN + 1
    if WINDOW:
        full &= base >= length - WINDOW
    if not full:
        x = tl.where(_visible(base, length, m, n, QLEN, WINDOW), x, -float('inf'))
    p = tl.exp2(x).to(tl.bfloat16)
    v = _visible_value(_load_packed_operand(vb, slot, LAYOUT), base, length, n, QLEN, WINDOW, BN, LAYOUT)
    # Normalize the same BF16 probabilities that weight V, through the matrix engine.
    weight = _dot(p, tl.full((BN, 16), 1.0, tl.bfloat16), weight, LAYOUT)
    acc = _dot(p, v, acc, LAYOUT)
    return acc, weight


@triton.jit
def _online_replay(q, kd, vd, kb, vb, Table, row, h, first, end, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr, KH: tl.constexpr):
    # Stable online softmax for score ranges the fixed reference cannot hold.
    maximum = tl.full((BM, ), -float('inf'), tl.float32)
    denom = tl.zeros((BM, ), tl.float32)
    acc = tl.zeros((BM, 64), tl.float32)
    for base in range(first, end, BN):
        phys = tl.load(Table + row + base // 64)
        tlx.workgroup_barrier()
        _load_kv_fused(kd, vd, tlx.local_view(kb, 0), tlx.local_view(vb, 0), [(phys * KH + h) * 8, 0])
        tlx.async_amd_descriptor_wait(0)
        acc, maximum, denom = _ring_compute(q, kb, vb, 0, acc, maximum, denom, base, length, m, n, QLEN, WINDOW, BM, BN,
                                            LAYOUT, SCALE)
    return acc, maximum, denom


@triton.jit(do_not_specialize=["TS", "NP"])
def _partition(Q, K, V, Table, Lengths, Part, Stats, Out, QLEN: tl.constexpr, TS, NS: tl.constexpr, BN: tl.constexpr,
               BM: tl.constexpr, WINDOW: tl.constexpr, PACKED: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr,
               NP, REG: tl.constexpr, KH: tl.constexpr, ROTATE: tl.constexpr, HEAD_FIRST: tl.constexpr,
               CAPS: tl.constexpr, LIVE: tl.constexpr, HINT: tl.constexpr, RING: tl.constexpr, DEEP: tl.constexpr,
               DEPTH: tl.constexpr, RING_MIN: tl.constexpr, FIXED: tl.constexpr):
    b = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
    h = tl.program_id(0) if HEAD_FIRST else tl.program_id(1)
    s = tl.program_id(2)
    # Each (head, split) rotates a complete permutation of the batch.
    # Output/workspace addresses always use the resulting logical sequence.
    if ROTATE:
        b = (b + 17 * h + 3 * s) % tl.num_programs(1 if HEAD_FIRST else 0)
    # One-page partitions can use Table[b, s]. Issue that address read
    # beside Lengths; consume it only after the actual step is known.
    if HINT:
        hinted_phys = tl.load(Table + b.to(tl.int64) * TS + s)
    length = tl.load(Lengths + b)
    start = tl.maximum(length - QLEN - WINDOW + 1, 0) // 64 * 64 if WINDOW else 0
    tiles = tl.cdiv(length - start, BN)
    step = _partition_step(length, tiles, NS, CAPS)
    first = start + s * step * BN
    end = tl.minimum(length, first + step * BN)
    if LIVE and QLEN > 1 and not WINDOW and NS > 1 and first >= end:
        # Speculative decode masks inactive splits in its merge. Exit before
        # loading Q or initializing attention state. Keep q1's overlapped Q
        # load: an early exit delayed short requests despite fewer stores.
        return
    m = tl.arange(0, BM)
    d = tl.arange(0, 64)
    n = tl.arange(0, BN)
    qoff = ((b.to(tl.int64) * QLEN + m // 8) * (KH * 8) + h * 8 + m % 8)[:, None] * 64 + d[None, :]
    q = tl.load(Q + qoff, m[:, None] < QLEN * 8, 0)
    maximum = tl.full((BM, ), -float('inf'), tl.float32)
    denom = tl.zeros((BM, ), tl.float32)
    acc = tl.zeros((BM, 64), tl.float32)
    STAGES: tl.constexpr = DEPTH if RING else 2
    if PACKED:
        kd = tl.make_tensor_descriptor(K, [NP.to(tl.int64) * KH * 8, 512], [512, 1], [8, 512])
        vd = tl.make_tensor_descriptor(V, [NP.to(tl.int64) * KH * 8, 512], [512, 1], [8, 512])
        kb = tlx.local_alloc((8, 512), tl.bfloat16, STAGES)
        vb = tlx.local_alloc((8, 512), tl.bfloat16, STAGES)
    else:
        kd = tl.make_tensor_descriptor(K, [NP.to(tl.int64) * KH * 64, 64], [64, 1], [64, 64])
        vd = tl.make_tensor_descriptor(V, [NP.to(tl.int64) * KH * 64, 64], [64, 1], [64, 64])
        kb = tlx.local_alloc((64, 64), tl.bfloat16, STAGES)
        vb = tlx.local_alloc((64, 64), tl.bfloat16, STAGES)
    # Deeper prefetch helps long q1 partitions when the grid is underfilled.
    # Keep the lower-register schedule above four CTAs per gfx1250 CU.
    # Capacity can rule it out; the actual sequence length chooses the path.
    if RING and tl.cdiv(end - first, BN) >= RING_MIN:
        row = b.to(tl.int64) * TS
        # All startup copies dominate the steady loop; no conditional fill.
        for j in tl.static_range(0, DEPTH - 1):
            phys = tl.load(Table + row + (first + j * BN) // 64)
            _load_kv_fused(kd, vd, tlx.local_view(kb, j), tlx.local_view(vb, j), [(phys * KH + h) * 8, 0])
        if FIXED:
            # A window can hide every key of its first tile from the later
            # query rows; its second tile is visible to all of them.
            REF: tl.constexpr = 1 if WINDOW else 0
            START: tl.constexpr = REF + 1
            phys = tl.load(Table + row + (first + (DEPTH - 1) * BN) // 64)
            _load_kv_fused(kd, vd, tlx.local_view(kb, DEPTH - 1), tlx.local_view(vb, DEPTH - 1),
                           [(phys * KH + h) * 8, 0])
            tlx.async_amd_descriptor_wait(DEPTH - 1 - REF)
            acc, weight, reference, center = _reference_tile(q, kb, vb, REF, first + REF * BN, length, m, n, QLEN,
                                                             WINDOW, BM, BN, LAYOUT, SCALE)
            if WINDOW:
                acc, weight = _fixed_tile(q, kb, vb, 0, acc, weight, center, first, length, m, n, QLEN, WINDOW, BM, BN,
                                          LAYOUT, SCALE)
                phys = tl.load(Table + row + (first + DEPTH * BN) // 64)
                # Both consumed stages are free once every wave has read them.
                tlx.workgroup_barrier()
                _load_kv_fused(kd, vd, tlx.local_view(kb, 0), tlx.local_view(vb, 0), [(phys * KH + h) * 8, 0])
            slot = START % DEPTH
            for base in range(first + START * BN, end - (DEPTH - 1) * BN, BN):
                next_slot = tl.where(slot == 0, DEPTH - 1, slot - 1)
                phys = tl.load(Table + row + (base + (DEPTH - 1) * BN) // 64)
                tlx.async_amd_descriptor_wait(DEPTH - 2)
                # The free stage held the preceding iteration, whose readers must finish.
                tlx.workgroup_barrier()
                _load_kv_fused(kd, vd, tlx.local_view(kb, next_slot), tlx.local_view(vb, next_slot),
                               [(phys * KH + h) * 8, 0])
                acc, weight = _fixed_tile(q, kb, vb, slot, acc, weight, center, base, length, m, n, QLEN, WINDOW, BM,
                                          BN, LAYOUT, SCALE)
                slot = tl.where(slot == DEPTH - 1, 0, slot + 1)
            tail = first + (tl.cdiv(end - first, BN) - (DEPTH - 1)) * BN
            for j in tl.static_range(0, DEPTH - 1):
                tlx.async_amd_descriptor_wait(DEPTH - 2 - j)
                acc, weight = _fixed_tile(q, kb, vb, slot, acc, weight, center, tail + j * BN, length, m, n, QLEN,
                                          WINDOW, BM, BN, LAYOUT, SCALE)
                slot = tl.where(slot == DEPTH - 1, 0, slot + 1)
            # Every column of the WMMA-ones product holds the same sum.
            denom = tl.max(weight, 1)
            # Overflowed weights or sums, and rows whose reference is fully
            # masked or too large, replay the partition with online softmax.
            # Fixed tiles fuse the score scale into exp2's argument, so the
            # reference key's exponent is the rounding error of the stored
            # reference: below 2^16 it is at most 2^-9, while a larger one
            # can underflow every weight of the row to zero. The sum bound
            # leaves two decades below FP32 overflow for a later key up to
            # 2^60 above its row's reference; the magnitude bounds also catch
            # NaN, and an overflowing sum of finite values only requests a
            # harmless replay.
            abnormal = ~(tl.abs(reference) < 65536.0) | ~(denom < 1.0e18) | ~(tl.sum(tl.abs(acc), 1) < 3.0e38)
            if tl.sum((abnormal & (m < QLEN * 8)).to(tl.int32), 0) > 0:
                acc, maximum, denom = _online_replay(q, kd, vd, kb, vb, Table, row, h, first, end, length, m, n, QLEN,
                                                     WINDOW, BM, BN, LAYOUT, SCALE, KH)
            else:
                maximum = center
        else:
            for base in range(first, end - (DEPTH - 1) * BN, BN):
                slot = ((base - first) // BN) % DEPTH
                next_slot = (slot + DEPTH - 1) % DEPTH
                phys = tl.load(Table + row + (base + (DEPTH - 1) * BN) // 64)
                tlx.async_amd_descriptor_wait(DEPTH - 2)
                # The free stage held the preceding iteration, whose readers must finish.
                tlx.workgroup_barrier()
                _load_kv_fused(kd, vd, tlx.local_view(kb, next_slot), tlx.local_view(vb, next_slot),
                               [(phys * KH + h) * 8, 0])
                acc, maximum, denom = _ring_compute(q, kb, vb, slot, acc, maximum, denom, base, length, m, n, QLEN,
                                                    WINDOW, BM, BN, LAYOUT, SCALE)
            tail = first + (tl.cdiv(end - first, BN) - (DEPTH - 1)) * BN
            for j in tl.static_range(0, DEPTH - 1):
                base = tail + j * BN
                slot = ((base - first) // BN) % DEPTH
                tlx.async_amd_descriptor_wait(DEPTH - 2 - j)
                acc, maximum, denom = _ring_compute(q, kb, vb, slot, acc, maximum, denom, base, length, m, n, QLEN,
                                                    WINDOW, BM, BN, LAYOUT, SCALE)
    elif DEEP and step >= 8 and first + 2 * BN < end:
        # These four copies dominate the steady loop, so wait(2) keeps the
        # next tile in flight. Conditional startup copies force full waits.
        physical0 = tl.load(Table + b.to(tl.int64) * TS + first // 64)
        tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 0), [(physical0 * KH + h) * (8 if PACKED else 64), 0],
                                      clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
        tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 0), [(physical0 * KH + h) * (8 if PACKED else 64), 0],
                                      clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
        physical1 = tl.load(Table + b.to(tl.int64) * TS + (first + BN) // 64)
        tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 1), [(physical1 * KH + h) * (8 if PACKED else 64), 0],
                                      clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
        tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 1), [(physical1 * KH + h) * (8 if PACKED else 64), 0],
                                      clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
        for base in range(first, end - 2 * BN, BN):
            slot = ((base - first) // BN) % 2
            next_phys = tl.load(Table + b.to(tl.int64) * TS + (base + 2 * BN) // 64)
            acc, maximum, denom = _prefetched_tile(q, kd, vd, kb, vb, base, slot, next_phys, length, h, m, n, acc,
                                                   maximum, denom, BN, BM, QLEN, WINDOW, PACKED, LAYOUT, SCALE, REG, KH,
                                                   True)
        tlx.async_amd_descriptor_wait(0)
        tail = first + tl.maximum(0, tl.cdiv(end - first, BN) - 2) * BN
        for base in range(tail, end, BN):
            slot = ((base - first) // BN) % 2
            acc, maximum, denom = _prefetched_tile(q, kd, vd, kb, vb, base, slot, 0, length, h, m, n, acc, maximum,
                                                   denom, BN, BM, QLEN, WINDOW, PACKED, LAYOUT, SCALE, REG, KH, False)
    else:
        # Packed pages are streamed once per partition; avoid retaining them in
        # preference to the query, page table and reduction workspace.
        if first < end:
            if HINT and step == 1:
                physical = hinted_phys
            else:
                physical = tl.load(Table + b.to(tl.int64) * TS + first // 64)
            tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 0), [(physical * KH + h) * (8 if PACKED else 64), 0],
                                          clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
            tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 0), [(physical * KH + h) * (8 if PACKED else 64), 0],
                                          clamp_bounds=False, cache_modifier=".cs" if PACKED else "")
        # Keep the original unsplit q_len=7 schedule: earlier prefetch regresses
        # some uneven and large windowed batches.
        EARLY: tl.constexpr = QLEN != 7 or NS != 1
        for base in range(first, end, BN):
            slot = ((base - first) // BN) % 2
            if EARLY:
                next_phys = 0
                if base + BN < end:
                    next_phys = tl.load(Table + b.to(tl.int64) * TS + (base + BN) // 64)
            tlx.async_amd_descriptor_wait(0)
            if EARLY:
                # Complete all previous-stage consumers before refilling it.
                # Adjacent waits can share their synchronization.
                tlx.workgroup_barrier()
            else:
                if PACKED and QLEN > 1:
                    kr = _load_packed_operand(kb, slot, LAYOUT)
                elif PACKED:
                    kr = tlx.local_load(tlx.local_view(kb, slot), layout=REG, relaxed=True)
                else:
                    kr = tlx.local_load(tlx.local_view(kb, slot), relaxed=True)
            if base + BN < end:
                if not EARLY:
                    next_phys = tl.load(Table + b.to(tl.int64) * TS + (base + BN) // 64)
                tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 1 - slot),
                                              [(next_phys * KH + h) * (8 if PACKED else 64), 0], clamp_bounds=False,
                                              cache_modifier=".cs" if PACKED else "")
                tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 1 - slot),
                                              [(next_phys * KH + h) * (8 if PACKED else 64), 0], clamp_bounds=False,
                                              cache_modifier=".cs" if PACKED else "")
            if EARLY:
                if PACKED and QLEN > 1:
                    kr = _load_packed_operand(kb, slot, LAYOUT)
                elif PACKED:
                    kr = tlx.local_load(tlx.local_view(kb, slot), layout=REG, relaxed=True)
                else:
                    kr = tlx.local_load(tlx.local_view(kb, slot), relaxed=True)
            if PACKED and QLEN > 1:
                k = kr
            elif PACKED:
                k = tl.reshape(tl.permute(tl.reshape(kr, (8, 64, 8)), (0, 2, 1)), (64, 64))
            else:
                k = tl.trans(kr)
            p, alpha, new_max, denom, full = _qk_update(q, k, maximum, denom, base, length, m, n, QLEN, WINDOW, BM, BN,
                                                        LAYOUT, SCALE)
            # The wait at the top of this iteration orders both K and V loads.
            # Delay reading V into registers until QK and softmax have consumed K.
            if PACKED and QLEN > 1:
                vr = _load_packed_operand(vb, slot, LAYOUT)
            elif PACKED:
                vr = tlx.local_load(tlx.local_view(vb, slot), layout=REG, relaxed=True)
            else:
                vr = tlx.local_load(tlx.local_view(vb, slot), relaxed=True)
            if PACKED and QLEN > 1:
                v = vr
            elif PACKED:
                v = tl.reshape(tl.permute(tl.reshape(vr, (8, 64, 8)), (0, 2, 1)), (64, 64))
            else:
                v = vr
            if not EARLY:
                # The next iteration may refill this stage after all reads finish.
                tlx.workgroup_barrier()
            acc = _pv_update(p, v, acc, alpha, base, length, n, full, QLEN, WINDOW, BN, PACKED, LAYOUT)
            maximum = new_max
    if NS == 1:
        inv = tl.div_rn(1., tl.where(denom > 0, denom, 1.))
        result = acc * inv[:, None]
        if PACKED and QLEN > 1 and WINDOW:
            store_warps: tl.constexpr = REG.thread_shape[2]
            result = tlx.require_layout(
                tlx.release_layout(result.to(tl.bfloat16)),
                tlx.layout(shape=((8, 4, store_warps), (8, 16 // store_warps)),
                           stride=((8, 64, 256), (1, 256 * store_warps))))
        tl.store(Out + qoff, result, m[:, None] < QLEN * 8)
    elif not LIVE or QLEN == 1 or WINDOW or first < end:
        # Store only real query rows, including for the padded q_len=1 tile.
        # Raw FP32 numerators avoid a divide/multiply pair across the merge.
        offset = ((b.to(tl.int64) * KH + h) * NS + s) * (QLEN * 8) + m
        if RING and tl.cdiv(end - first, BN) >= RING_MIN:
            # Amortize the store conversion only on partitions that use the ring.
            stored_acc = tlx.require_layout(tlx.release_layout(acc),
                                            tlx.layout(shape=((8, 4, 4), (8, 4)), stride=((8, 64, 256), (1, 1024))))
            tl.store(Part + offset[:, None] * 64 + d[None, :], stored_acc, m[:, None] < QLEN * 8)
        else:
            tl.store(Part + offset[:, None] * 64 + d[None, :], acc, m[:, None] < QLEN * 8)
        # Keep max and sum separate: max + log2(sum) loses the sum when
        # logits have very large magnitude, causing incorrect split weights.
        tl.store(Stats + offset * 2, maximum, m < QLEN * 8)
        tl.store(Stats + offset * 2 + 1, denom, m < QLEN * 8)


@triton.jit
def _reduce_impl(Part, Stats, Out, QLEN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr, BS: tl.constexpr,
                 RM: tl.constexpr, KH: tl.constexpr, RD: tl.constexpr, ACTIVE: tl.constexpr, used):
    group = tl.program_id(0)
    h = tl.program_id(1) % KH
    b = tl.program_id(1) // KH
    m = group * RM + tl.arange(0, RM)
    s = tl.arange(0, BS)
    valid_s = s < used if ACTIVE else s < NS
    if RD == 64:
        d = tl.arange(0, 64)
    else:
        d = tl.program_id(2) * RD + tl.arange(0, RD)
    offset = ((b.to(tl.int64) * KH + h) * NS + s[None, :]) * BM + m[:, None]
    maxima = tl.load(Stats + offset * 2, valid_s[None, :] & (m[:, None] < QLEN * 8), -float('inf'))
    denom = tl.load(Stats + offset * 2 + 1, valid_s[None, :] & (m[:, None] < QLEN * 8), 0.)
    mx = tl.max(maxima, 1)
    mx = tl.where(mx == -float('inf'), 0., mx)
    weights = tl.exp2(maxima - mx[:, None])
    total = tl.sum(weights * denom, 1)
    part = tl.load(Part + offset[:, :, None] * 64 + d[None, None, :],
                   valid_s[None, :, None] & (m[:, None, None] < QLEN * 8), 0.)
    result = tl.sum(part * weights[:, :, None], 1) / tl.where(total[:, None] > 0, total[:, None], 1.)
    outoff = ((b.to(tl.int64) * QLEN + m // 8) * (KH * 8) + h * 8 + m % 8)[:, None] * 64 + d[None, :]
    tl.store(Out + outoff, result, m[:, None] < QLEN * 8)


@triton.jit
def _reduce(Part, Stats, Out, Lengths, WINDOW: tl.constexpr, QLEN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr,
            BS: tl.constexpr, RM: tl.constexpr, KH: tl.constexpr, RD: tl.constexpr, CAPS: tl.constexpr,
            LIVE: tl.constexpr):
    if not LIVE or WINDOW:
        _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, False, NS)
    elif QLEN == 1:
        # q1 writes neutral values for empty splits, so every lane of the
        # chosen tile is initialized. Avoid a per-lane active mask here.
        length = tl.load(Lengths + tl.program_id(1) // KH)
        bound = tl.minimum(tl.cdiv(length, 64), NS)
        if BS > 16 and bound <= 16:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 16, RM, KH, RD, False, NS)
        elif BS > 32 and bound <= 32:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 32, RM, KH, RD, False, NS)
        elif BS > 64 and bound <= 64:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 64, RM, KH, RD, False, NS)
        elif BS > 128 and bound <= 128:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 128, RM, KH, RD, False, NS)
        elif BS > 256 and bound <= 256:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 256, RM, KH, RD, False, NS)
        else:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, False, NS)
    else:
        length = tl.load(Lengths + tl.program_id(1) // KH)
        tiles = tl.cdiv(length, 64)
        step = _partition_step(length, tiles, NS, CAPS)
        full = (NS - 1) * step < tiles
        if full:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, False, NS)
        else:
            used = tl.cdiv(tiles, tl.maximum(step, 1))
            if BS > 16 and used <= 16:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 16, RM, KH, RD, True, used)
            elif BS > 32 and used <= 32:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 32, RM, KH, RD, True, used)
            elif BS > 64 and used <= 64:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 64, RM, KH, RD, True, used)
            else:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, True, used)


def _select_config(batch, qlen, max_context_len, window=0, kv_heads=2, packed=False):
    """Frozen dispatch rules; no on-device tuning or data-dependent host reads."""
    active = min(max_context_len, window + qlen + 62) if window else max_context_len
    short = active <= 2176
    # Occupancy depends on sequence/head groups, not batch size alone.
    groups = batch * kv_heads
    if qlen == 1:
        if groups <= 4:
            budget = 512 if active > 32768 else 256
        elif groups <= 16:
            budget = 256 if short else (512 if groups == 16 and active <= 16384 else 1024)
        else:
            budget = 1024 if short and groups <= 64 else 2048
        warps = 1
    else:
        if groups <= 4:
            budget = 512 if groups == 4 and active > 32768 else 256
        elif groups <= 16:
            budget = 256 if short else 512
        elif groups <= 64:
            budget = 512 if short else 1024
        else:
            budget = 1024
        warps = 4
    if qlen > 1:
        # Long speculative partitions need more CTAs at small group counts.
        # Short windowed partitions need fewer CTAs to limit reduction overhead.
        if not window and 4 < groups <= 16 and (active >= 98304 or (groups == 16 and active >= 65536)):
            budget = 1024
        elif window and short and 64 < groups <= 128:
            budget = 512
    # Medium global workloads spend a significant fraction of their time writing
    # and merging partials. Limit their CTA count without rounding up to a power
    # of two: that can nearly double the work for intermediate batch sizes.
    medium_global = not window and 16 < groups <= 64 and 2176 < active and groups * active <= 524288
    if medium_global:
        if qlen == 1:
            budget = 1024
        else:
            budget = 1024 if groups == 64 and active > 4096 else 512
        splits = max(1, min(triton.cdiv(active, 64), triton.cdiv(budget, groups)))
    else:
        splits = max(1, min(triton.cdiv(active, 64), triton.next_power_of_2(max(1, budget // groups))))
    if qlen > 1 and not window and splits >= 16:
        # Rounding up for intermediate group counts can exceed the intended
        # work budget by almost 2x.
        splits = min(splits, triton.cdiv(budget, groups))
    if qlen > 1 and not window and splits == 8 and groups > 128:
        # Short dense batches need fewer partials. Longer contexts benefit
        # from more parallel reads once there are over 160 sequence/head groups.
        if short:
            splits = 4
        elif active <= 8192:
            splits = triton.cdiv(1024, groups)
        elif groups > 160:
            splits = triton.cdiv(2048, groups)
    if packed and qlen > 1 and window and short and groups >= 512:
        # A dense window finishes sooner in one fixed-reference ring partition
        # than in split partials that a second launch must merge.
        splits = 1
    reduce_rows = min(8, max(1, 128 // triton.next_power_of_2(splits))) if groups >= 64 and qlen > 1 else 1
    # Pair q1 head rows; each reduction CTA covers 32 output channels.
    if qlen == 1 and 1 < splits <= 128:
        reduce_rows = 2
    reduce_warps = 4 if splits >= 256 else 1
    return splits, warps, reduce_rows, reduce_warps


def _ring_plan(groups, splits, window, tiles):
    """(K/V stages, fixed softmax reference) of the speculative-decode ring.

    A fixed reference drops the running maximum and its accumulator rescaling
    from every tile, at the price of a reference tile per partition. Global
    partitions take it from eight tiles; a windowed ring takes it when it runs
    unsplit, which the plan reserves for dense batches. Deeper staging hides
    copy latency once partitions outnumber the wave slots; it costs LDS, hence
    residency, below that, and it is only used with the fixed reference.
    """
    # TLX_PAGED_DECODE_FIXED_REFERENCE=0 keeps online softmax in every ring,
    # for numerical comparison and tuning; partitioning does not change.
    if os.environ.get("TLX_PAGED_DECODE_FIXED_REFERENCE", "1") == "0":
        return 3, False
    if window:
        if splits == 1 and groups >= 512:
            return (4 if groups >= 1024 else 5), True
        return 3, False
    fixed = tiles >= 8 * splits
    return (4 if groups >= 512 and fixed else 3), fixed


@lru_cache(maxsize=256)
def _runtime_caps(batch, qlen, capacity, window, heads, reserved):
    # Windows take no runtime caps, so the packed window rule in
    # _select_config cannot make these alternatives diverge from the plan.
    if qlen == 1 or window or reserved <= 1 or capacity < 32768:
        return ()
    bounds = sorted({448, 960, 2176, 4096, 8192, 16384, 32768, 65535, 98303, 524288 // (batch * heads)})
    # Short requests benefit from fewer partials; long requests retain parallelism.
    choices = [(bound, min(reserved,
                           _select_config(batch, qlen, bound, window, heads)[0]))
               for bound in bounds
               if 0 < bound < capacity and bound <= 16384]
    # Drop an alternative when its successor uses the same partition count.
    result = []
    following = reserved
    for bound, count in reversed(choices):
        if count != following and triton.cdiv(bound, 64) > min(count, following):
            result.append((bound, count))
            following = count
    return tuple(reversed(result))


def _plan(query, key_cache, value_cache, block_tables, query_length, sliding_window, max_context_len, target=None):
    tensors = (query, key_cache, value_cache, block_tables)
    if not all(isinstance(t, torch.Tensor) for t in tensors):
        raise InvalidInput("paged decode inputs must be tensors")
    if (query_length not in (1, 7, 8) or query.ndim != 3 or query.shape[2] != 64 or query.shape[1] < 8
            or query.shape[1] % 8):
        raise InvalidInput(
            "gfx1250 paged decode requires query [batch * query_length, Q_heads, 64], GQA8, query_length 1, 7 or 8")
    if query.shape[0] == 0 or query.shape[0] % query_length:
        raise InvalidInput("query rows must contain a positive whole number of sequences")
    batch = query.shape[0] // query_length
    kv_heads = query.shape[1] // 8
    if (key_cache.ndim not in (4, 5) or key_cache.shape != value_cache.shape or key_cache.shape[0] < 1
            or key_cache.shape[1:] not in ((kv_heads, 64, 64), (kv_heads, 8, 64, 8))):
        raise InvalidInput("gfx1250 paged decode requires page64, GQA8, D64 in standard 4-D or packed 5-D caches")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch or block_tables.shape[1] < 1:
        raise InvalidInput("block_tables must have shape [batch, capacity_pages >= 1]")
    if any(t.dtype != torch.bfloat16 for t in tensors[:3]) or block_tables.dtype != torch.int32:
        raise InvalidInput("gfx1250 paged decode requires BF16 Q/K/V and int32 block_tables")
    if (target is None and not query.is_cuda) or any(t.device != query.device or not t.is_contiguous()
                                                     for t in tensors):
        raise InvalidInput("paged decode inputs must be contiguous and on one GPU")
    if key_cache.data_ptr() % 16 or value_cache.data_ptr() % 16:
        raise InvalidInput("paged decode cache pointers must be 16-byte aligned")
    if max_context_len is None:
        max_context_len = block_tables.shape[1] * 64
    # Reserve 512 page64 tiles for rounded split ends and inactive partitions.
    if type(max_context_len) is not int or not 0 <= max_context_len <= min(block_tables.shape[1] * 64, 2**31 - 32768):
        raise InvalidInput("max_context_len must fit block_tables and be in [0, 2**31 - 32768]")
    descriptor_rows = key_cache.shape[0] * kv_heads * (8 if key_cache.ndim == 5 else 64)
    if descriptor_rows >= 2**31:
        raise InvalidInput("cache exceeds the tensor descriptor coordinate range")
    if sliding_window >= max_context_len:
        sliding_window = 0
    return batch, sliding_window, _select_config(batch, query_length, max_context_len, sliding_window, kv_heads,
                                                 key_cache.ndim == 5)


def _workspace_shapes(batch, query_length, splits, kv_heads):
    return (batch, kv_heads, splits, query_length * 8, 64), (batch, kv_heads, splits, query_length * 8, 2)


def _allocate_workspace(query, batch, query_length, splits):
    if splits == 1:
        return None
    return tuple(
        torch.empty(shape, dtype=torch.float32, device=query.device)
        for shape in _workspace_shapes(batch, query_length, splits, query.shape[1] // 8))


def paged_attention_decode_workspace(query, key_cache, value_cache, block_tables, query_length, sliding_window,
                                     max_context_len, kv_layout="HND", norm_gate=False, num_splits=None):
    if key_cache.dtype == torch.float8_e4m3fn:
        from ..paged_attn_fp8.gfx1250_decode import paged_attention_decode_workspace as fp8_workspace

        return fp8_workspace(query, key_cache, value_cache, block_tables, query_length, sliding_window, max_context_len,
                             kv_layout, norm_gate, num_splits=num_splits)
    if kv_layout != "HND" or norm_gate or num_splits is not None:
        raise InvalidInput("gfx1250 BF16 decode requires HND caches, automatic splits and no output gate")
    batch, _, config = _plan(query, key_cache, value_cache, block_tables, query_length, sliding_window, max_context_len)
    return _allocate_workspace(query, batch, query_length, config[0])


def _check_writes(out, workspace, query, batch, query_length, splits, inputs):
    if (not isinstance(out, torch.Tensor) or out.shape != query.shape or out.dtype != query.dtype
            or out.device != query.device or not out.is_contiguous() or out.requires_grad):
        raise InvalidInput("out must be a contiguous BF16 inference tensor matching query")
    writes = [out]
    if splits == 1:
        if workspace is not None:
            raise InvalidInput("this decode plan needs no workspace; use paged_attention_decode_workspace")
    else:
        if not isinstance(workspace, (tuple, list)) or len(workspace) != 2:
            raise InvalidInput("workspace must come from paged_attention_decode_workspace with matching arguments")
        for tensor, shape in zip(workspace, _workspace_shapes(batch, query_length, splits, query.shape[1] // 8)):
            if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or tensor.dtype != torch.float32
                    or tensor.device != query.device or not tensor.is_contiguous() or tensor.requires_grad):
                raise InvalidInput(
                    "workspace tensors must match the decode plan, be contiguous FP32 and on query's GPU")
        writes.extend(workspace)
    storage = {t.untyped_storage().data_ptr() for t in inputs}
    for tensor in writes:
        ptr = tensor.untyped_storage().data_ptr()
        if ptr in storage:
            raise InvalidInput("out and workspace must have separate storage from inputs and each other")
        storage.add(ptr)


def _paged_attention_decode_launch_plan(query, key_cache, value_cache, context_lens, block_tables, sm_scale,
                                        query_length, sliding_window, max_context_len, out, workspace, kv_layout="HND",
                                        *, k_descale=None, v_descale=None, q_descale=None, causal=True, num_splits=None,
                                        out_gate=None, out_norm_eps=1e-6, target=None):
    """The launches ``paged_attention_decode`` makes, BF16 or packed FP8.

    Configuration comes from shapes alone in both branches -- neither queries
    a device -- so an explicit target only has to require CPU tensors and
    refuse another architecture. The BF16 plan allocates its split workspace through
    ``_allocate_workspace``, the same function the workspace helper returns,
    when the caller didn't supply one.
    """
    supplied = workspace if isinstance(workspace, (tuple, list)) else ()
    _check_explicit_target(target,
                           (query, key_cache, value_cache, context_lens, block_tables, out, k_descale, v_descale,
                            q_descale, out_gate, *(tensor for tensor in supplied if isinstance(tensor, torch.Tensor))),
                           arch="gfx1250")
    if key_cache.dtype == torch.float8_e4m3fn:
        from ..paged_attn_fp8.gfx1250_decode import _paged_attention_decode_launch_plan as fp8_plan

        if out_gate is not None:
            raise InvalidInput("gfx1250 FP8 decode does not support an output gate")
        return fp8_plan(query, key_cache, value_cache, context_lens, block_tables, sm_scale, query_length,
                        sliding_window, max_context_len, out, workspace, kv_layout, k_descale=k_descale,
                        v_descale=v_descale, q_descale=q_descale, causal=causal, num_splits=num_splits, target=target)
    if (kv_layout != "HND" or not causal or num_splits is not None or out_gate is not None
            or any(scale is not None for scale in (k_descale, v_descale, q_descale))):
        raise InvalidInput("gfx1250 BF16 decode requires causal HND attention, automatic splits and no descales or "
                           "output gate")
    batch, window, config = _plan(query, key_cache, value_cache, block_tables, query_length, sliding_window,
                                  max_context_len, target)
    if (context_lens.shape != (batch, ) or context_lens.dtype != torch.int32 or context_lens.device != query.device
            or not context_lens.is_contiguous()):
        raise InvalidInput("context_lens must be contiguous int32 [batch] on query's GPU")
    splits, warps, reduce_rows, reduce_warps = config
    capacity = block_tables.shape[1] * 64 if max_context_len is None else max_context_len
    # Large capacities can reserve many more splits than a short request uses.
    # Cache the constexpr alternatives; lengths stay on the GPU. Only wide
    # q1 merges amortize the runtime length check.
    live = capacity >= 32768 and (query_length > 1 or splits >= 256)
    caps = _runtime_caps(batch, query_length, capacity, window, key_cache.shape[1], splits)
    if out is None:
        out = torch.empty_like(query)
    if workspace is None:
        workspace = _allocate_workspace(query, batch, query_length, splits)
    _check_writes(out, workspace, query, batch, query_length, splits,
                  (query, key_cache, value_cache, context_lens, block_tables))
    partial, stats = workspace if workspace is not None else (None, None)
    layout = tlx.amd_wmma_layout([[2**i, 0] for i in range(warps.bit_length() - 1)], instr_shape=(16, 16, 32))
    # Inverse of [8,64,8] -> [8,8,64] -> [64,64] packing, in flat offsets.
    # Loads land directly in WMMA B operands; all row waves share K/V.
    registers = tlx.layout(shape=((16, 2, warps), (8, 2, 2, 2, 2)), stride=((8, 512, 0), (1, 1024, 2048, 128, 256)))
    kv_heads = key_cache.shape[1]
    # Spread long sequences over the device without reading lengths on the host.
    # With many heads, dispatch adjacent heads together; with fewer heads,
    # rotate sequences between head/split planes to avoid repeated length order.
    # Keep partial groups of 16 sequences in their original order: adjacent
    # heads can otherwise concentrate the final long sequence on one engine.
    reorder = batch >= 16
    # Windowed head-first dispatch needs enough groups to amortize its cost.
    head_first = reorder and kv_heads >= 16 and batch % 16 == 0 and (window == 0 or batch * kv_heads >= 512)
    # Short q1 windows and incomplete batch groups benefit from the original
    # order; speculative queries have more work to hide the rotation overhead.
    rotate = (reorder and kv_heads < 16 and batch * kv_heads >= 128
              and (query_length > 1 or (window == 0 and batch % 16 == 0)))
    grid = (kv_heads, batch, splits) if head_first else (batch, kv_heads, splits)
    # Specialize scheduling choices, not the tensor dimensions that selected them.
    packed = key_cache.ndim == 5
    table_width = block_tables.shape[1]
    cap_tiles = min(table_width, triton.cdiv(window + query_length + 62, 64)) if window else table_width
    hint = query_length == 1 and live and window == 0 and splits <= table_width
    depth, fixed = _ring_plan(batch * kv_heads, splits, window, cap_tiles)
    # The fixed-reference prologue peels one tile, or two under a window.
    ring_min = max(4, (depth + 1 if window else depth) if fixed else depth - 1)
    ring = packed and query_length > 1 and cap_tiles >= ring_min * splits
    if not ring:
        # Ring parameters are dead without a ring; do not specialize on them.
        depth, ring_min, fixed = 3, 4, False
    # Split rings need room for live operands: a five-wave target spills with
    # the current compiler. A deep ring's LDS already caps the resident CTAs
    # (320 KB per compute unit), so its register target follows that cap.
    if query_length > 1 and packed:
        waves = min(4 if ring and splits > 1 else 5, 320 // (16 * depth + 2)) if ring else 5
    else:
        waves = 0
    deep = (packed and query_length == 1 and batch * kv_heads <= 16 and window == 0 and splits > 1
            and table_width > 7 * splits and batch * kv_heads * splits <= 1024)
    # The partition writes the output directly when it isn't split and the
    # workspace otherwise; its output argument is never read either way. An
    # unsplit plan passes None for the workspace, as the live launch always
    # did, so there is no dead buffer to name.
    inputs = _buffers(("query", query, "in"), ("key_cache", key_cache, "in"), ("value_cache", value_cache, "in"),
                      ("block_tables", block_tables, "in"), ("context_lens", context_lens, "in"))
    scratch = _buffers(("partial", partial, "intermediate"),
                       ("stats", stats, "intermediate")) if workspace is not None else ()
    partition_buffers = (*inputs, *(buffer._replace(role="out") for buffer in scratch), *_buffers(("out", out, "out")))
    launches = [
        Launch(
            kernel=_partition, grid=grid,
            args=(query, key_cache, value_cache, block_tables, context_lens, partial, stats, out, query_length,
                  block_tables.shape[1], splits, 64, max(16, triton.next_power_of_2(query_length * 8)), window,
                  key_cache.ndim == 5, layout, sm_scale, key_cache.shape[0], registers, kv_heads, rotate, head_first,
                  caps, live, hint, ring, deep, depth, ring_min, fixed),
            kwargs=dict(num_warps=warps, waves_per_eu=waves), buffers=partition_buffers)
    ]
    if splits > 1:
        reduce_columns = 32 if query_length == 1 and splits <= 128 else 64
        launches.append(
            Launch(
                kernel=_reduce, grid=(triton.cdiv(query_length * 8,
                                                  reduce_rows), batch * kv_heads, 64 // reduce_columns),
                args=(partial, stats, out, context_lens, window, query_length, query_length * 8, splits,
                      triton.next_power_of_2(splits), reduce_rows, kv_heads, reduce_columns, caps, live),
                kwargs=dict(num_warps=reduce_warps), buffers=_buffers(("partial", partial, "in"),
                                                                      ("stats", stats, "in"), ("out", out, "out"),
                                                                      ("context_lens", context_lens, "in"))))
    return LaunchPlan(tuple(launches), out, (*inputs, *scratch, *_buffers(("out", out, "out"))))


def paged_attention_decode(query, key_cache, value_cache, context_lens, block_tables, sm_scale, query_length,
                           sliding_window, max_context_len, out, workspace, kv_layout="HND", *, k_descale=None,
                           v_descale=None, q_descale=None, causal=True, num_splits=None, out_gate=None,
                           out_norm_eps=1e-6):
    plan = _paged_attention_decode_launch_plan(query, key_cache, value_cache, context_lens, block_tables, sm_scale,
                                               query_length, sliding_window, max_context_len, out, workspace, kv_layout,
                                               k_descale=k_descale, v_descale=v_descale, q_descale=q_descale,
                                               causal=causal, num_splits=num_splits, out_gate=out_gate,
                                               out_norm_eps=out_norm_eps)
    _execute(plan)
    return plan.outputs
