"""BF16 page64 GQA decode for gfx1250, tuned variant.

Kept beside `gfx1250_decode` (facebookexperimental/triton#5675) until the two are unified; the catalog serves this one.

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
               BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr, FMA: tl.constexpr = False):
    pos = base + n
    scores = _dot(q, k, tl.zeros((BM, BN), tl.float32), LAYOUT)
    if not FMA:
        scores = scores * (SCALE * 1.4426950408889634)
    full = base + BN <= length - QLEN + 1
    if WINDOW:
        full &= base >= length - WINDOW
    if not full:
        qpos = length - QLEN + m // 8
        valid = (pos[None, :] <= qpos[:, None]) & (pos[None, :] < length)
        if WINDOW:
            valid &= pos[None, :] > qpos[:, None] - WINDOW
        scores = tl.where(valid, scores, -float('inf'))
    if FMA:
        # Rounding is monotonic, so max(s) * c equals max(s * c). p = exp2(s * c - max) with one rounding keeps
        # the relative weights exact; only its range depends on |max|, which the caller checks.
        new_max = tl.maximum(maximum, tl.max(scores, 1) * (SCALE * 1.4426950408889634))
        safe_max = tl.where(new_max == -float('inf'), 0., new_max)
        p = tl.exp2(tl.fma(scores, SCALE * 1.4426950408889634, -safe_max[:, None]))
    else:
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(new_max == -float('inf'), 0., new_max)
        p = tl.exp2(scores - safe_max[:, None])
    alpha = tl.exp2(maximum - safe_max)
    denom = tl.fma(denom, alpha, tl.sum(p, 1))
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
def _ring_compute(q, kb, vb, slot, acc, maximum, denom, base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr, FMA: tl.constexpr):
    tl.static_assert(QLEN > 1)
    k = _load_packed_operand(kb, slot, LAYOUT)
    p, alpha, new_max, denom, full = _qk_update(q, k, maximum, denom, base, length, m, n, QLEN, WINDOW, BM, BN, LAYOUT,
                                                SCALE, FMA)
    v = _load_packed_operand(vb, slot, LAYOUT)
    acc = _pv_update(p, v, acc, alpha, base, length, n, full, QLEN, WINDOW, BN, True, LAYOUT)
    return acc, new_max, denom


@triton.jit
def _mask_packed_v(v, base, length, n, QLEN: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr,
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
def _fixed_tile(q, kb, vb, slot, acc, weight, center, base, length, m, n, QLEN: tl.constexpr, WINDOW: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr, REFERENCE: tl.constexpr):
    # The reference tile fixes each row's softmax center; later tiles need no running maximum or rescaling.
    k = _load_packed_operand(kb, slot, LAYOUT)
    scores = _dot(q, k, tl.zeros((BM, BN), tl.float32), LAYOUT)
    full = base + BN <= length - QLEN + 1
    if WINDOW:
        full &= base >= length - WINDOW
    if not full:
        pos = base + n
        qpos = length - QLEN + m // 8
        valid = (pos[None, :] <= qpos[:, None]) & (pos[None, :] < length)
        if WINDOW:
            valid &= pos[None, :] > qpos[:, None] - WINDOW
        scores = tl.where(valid, scores, -float('inf'))
    if REFERENCE:
        reference = tl.max(scores, 1) * (SCALE * 1.4426950408889634)
        center = tl.where(reference == -float('inf'), 0., reference)
    else:
        reference = center
    p = tl.exp2(tl.fma(scores, SCALE * 1.4426950408889634, -center[:, None])).to(tl.bfloat16)
    v = _mask_packed_v(_load_packed_operand(vb, slot, LAYOUT), base, length, n, QLEN, WINDOW, BN, LAYOUT)
    # Normalize the same BF16 probabilities that weight V, through the matrix engine.
    weight = _dot(p, tl.full((BN, 16), 1.0, tl.bfloat16), weight, LAYOUT)
    acc = _dot(p, v, acc, LAYOUT)
    return acc, weight, center, reference


@triton.jit
def _attend(q, kd, vd, kb, vb, Table, b, h, first, end, step, length, m, n, hinted_phys, QLEN: tl.constexpr, TS,
            BN: tl.constexpr, BM: tl.constexpr, WINDOW: tl.constexpr, PACKED: tl.constexpr, LAYOUT: tl.constexpr,
            SCALE: tl.constexpr, REG: tl.constexpr, KH: tl.constexpr, RING: tl.constexpr, DEEP: tl.constexpr,
            HINT: tl.constexpr, NS: tl.constexpr, RINGD: tl.constexpr, FMA: tl.constexpr, gfirst, guess,
            FIXED: tl.constexpr = False, MERGE_REPLAY: tl.constexpr = False):
    bad = length * 0
    maximum = tl.full((BM, ), -float('inf'), tl.float32)
    denom = tl.zeros((BM, ), tl.float32)
    acc = tl.zeros((BM, 64), tl.float32)
    if RING and tl.cdiv(end - first, BN) >= max(4, RINGD - 1):
        tl.static_assert(RINGD <= 4)
        row = Table + b.to(tl.int64) * TS
        # Read every startup page index before the first copy: a tensor copy orders all later scalar reads.
        p0, p1, p2, p3 = guess
        if first != gfirst:
            p0 = tl.load(row + first // 64)
            p1 = tl.load(row + (first + BN) // 64)
            p2 = tl.load(row + (first + 2 * BN) // 64)
            p3 = tl.load(row + (first + 3 * BN) // 64)
        # All startup copies dominate the steady loop; no conditional fill.
        for j in tl.static_range(0, RINGD - 1):
            phys = (p0, p1, p2)[j]
            tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, j), [(phys * KH + h) * 8, 0], clamp_bounds=False,
                                          cache_modifier=".cs")
            tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, j), [(phys * KH + h) * 8, 0], clamp_bounds=False,
                                          cache_modifier=".cs")
        # The page index for each refill is loaded one iteration ahead.
        phys_next = (p0, p1, p2, p3)[RINGD - 1]
        # A window can hide every key of its first tile from the later query rows; its second is visible to all.
        REF: tl.constexpr = 1 if WINDOW else 0
        if FIXED and tl.cdiv(end - first, BN) >= max(4, RINGD + REF):
            weight = tl.zeros((BM, 16), tl.float32)
            # Peeled iterations: they refill the empty last stage (and, under a window, the first stage).
            tlx.async_amd_descriptor_wait(2 * (RINGD - 2 - REF))
            phys = phys_next
            tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, RINGD - 1), [(phys * KH + h) * 8, 0],
                                          clamp_bounds=False, cache_modifier=".cs")
            tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, RINGD - 1), [(phys * KH + h) * 8, 0],
                                          clamp_bounds=False, cache_modifier=".cs")
            phys_next = tl.load(row + tl.minimum((first + RINGD * BN) // 64, TS - 1))
            acc, weight, center, reference = _fixed_tile(q, kb, vb, REF, acc, weight, maximum, first + REF * BN, length,
                                                         m, n, QLEN, WINDOW, BM, BN, LAYOUT, SCALE, True)
            if WINDOW:
                acc, weight, center, _ = _fixed_tile(q, kb, vb, 0, acc, weight, center, first, length, m, n, QLEN,
                                                     WINDOW, BM, BN, LAYOUT, SCALE, False)
                phys = phys_next
                tlx.workgroup_barrier()
                tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 0), [(phys * KH + h) * 8, 0], clamp_bounds=False,
                                              cache_modifier=".cs")
                tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 0), [(phys * KH + h) * 8, 0], clamp_bounds=False,
                                              cache_modifier=".cs")
                phys_next = tl.load(row + tl.minimum((first + (RINGD + 1) * BN) // 64, TS - 1))
            for base in range(first + (REF + 1) * BN, end - (RINGD - 1) * BN, BN):
                slot = ((base - first) // BN) % RINGD
                next_slot = (slot + RINGD - 1) % RINGD
                phys = phys_next
                tlx.async_amd_descriptor_wait(2 * (RINGD - 2))
                tlx.workgroup_barrier()
                tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, next_slot), [(phys * KH + h) * 8, 0],
                                              clamp_bounds=False, cache_modifier=".cs")
                tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, next_slot), [(phys * KH + h) * 8, 0],
                                              clamp_bounds=False, cache_modifier=".cs")
                phys_next = tl.load(row + tl.minimum((base + RINGD * BN) // 64, TS - 1))
                acc, weight, center, _ = _fixed_tile(q, kb, vb, slot, acc, weight, center, base, length, m, n, QLEN,
                                                     WINDOW, BM, BN, LAYOUT, SCALE, False)
            tail = first + (tl.cdiv(end - first, BN) - (RINGD - 1)) * BN
            for j in tl.static_range(0, RINGD - 1):
                base = tail + j * BN
                slot = ((base - first) // BN) % RINGD
                tlx.async_amd_descriptor_wait(2 * (RINGD - 2 - j))
                acc, weight, center, _ = _fixed_tile(q, kb, vb, slot, acc, weight, center, base, length, m, n, QLEN,
                                                     WINDOW, BM, BN, LAYOUT, SCALE, False)
            denom = tl.sum(weight, 1) * 0.0625
            maximum = center
            # Overflowed weights or sums, and rows whose reference tile was fully masked, replay online.
            abnormal = (reference == -float('inf')) | ~(denom < 1.0e18) | ~(tl.sum(tl.abs(acc), 1) < 3.0e38)
            if MERGE_REPLAY:
                # The merge replays rows whose maximum is infinite exactly, so the partition keeps a single copy of
                # this loop.
                maximum = tl.where(abnormal, float('inf'), maximum)
            else:
                bad = tl.sum((abnormal & (m < QLEN * 8)).to(tl.int32), 0)
        else:
            for base in range(first, end - (RINGD - 1) * BN, BN):
                slot = ((base - first) // BN) % RINGD
                next_slot = (slot + RINGD - 1) % RINGD
                phys = phys_next
                tlx.async_amd_descriptor_wait(2 * (RINGD - 2))
                # The free stage held the preceding iteration, whose readers must finish.
                tlx.workgroup_barrier()
                tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, next_slot), [(phys * KH + h) * 8, 0],
                                              clamp_bounds=False, cache_modifier=".cs")
                tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, next_slot), [(phys * KH + h) * 8, 0],
                                              clamp_bounds=False, cache_modifier=".cs")
                # Issued after the copies that use phys: a scalar-load wait cannot skip a younger load.
                phys_next = tl.load(row + tl.minimum((base + RINGD * BN) // 64, TS - 1))
                acc, maximum, denom = _ring_compute(q, kb, vb, slot, acc, maximum, denom, base, length, m, n, QLEN,
                                                    WINDOW, BM, BN, LAYOUT, SCALE, FMA)
            tail = first + (tl.cdiv(end - first, BN) - (RINGD - 1)) * BN
            for j in tl.static_range(0, RINGD - 1):
                base = tail + j * BN
                slot = ((base - first) // BN) % RINGD
                tlx.async_amd_descriptor_wait(2 * (RINGD - 2 - j))
                acc, maximum, denom = _ring_compute(q, kb, vb, slot, acc, maximum, denom, base, length, m, n, QLEN,
                                                    WINDOW, BM, BN, LAYOUT, SCALE, FMA)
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
            elif QLEN > 1:
                physical = guess[0]
                if first != gfirst:
                    physical = tl.load(Table + b.to(tl.int64) * TS + first // 64)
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
                                                        LAYOUT, SCALE, FMA)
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
    return acc, maximum, denom, bad


@triton.jit(do_not_specialize=["TS", "NP"])
def _partition(Q, K, V, Table, Lengths, Part, Stats, Out, QLEN: tl.constexpr, TS, NS: tl.constexpr, BN: tl.constexpr,
               BM: tl.constexpr, WINDOW: tl.constexpr, PACKED: tl.constexpr, LAYOUT: tl.constexpr, SCALE: tl.constexpr,
               NP, REG: tl.constexpr, KH: tl.constexpr, ROTATE: tl.constexpr, HEAD_FIRST: tl.constexpr,
               CAPS: tl.constexpr, LIVE: tl.constexpr, HINT: tl.constexpr, RING: tl.constexpr, DEEP: tl.constexpr,
               RINGD: tl.constexpr = 3, FIXED: tl.constexpr = False, MERGE_REPLAY: tl.constexpr = False):
    b = tl.program_id(1) if HEAD_FIRST else tl.program_id(0)
    h = tl.program_id(0) if HEAD_FIRST else tl.program_id(1)
    s = tl.program_id(2)
    # Each (head, split) rotates a complete permutation of the batch.
    # Output/workspace addresses always use the resulting logical sequence.
    if ROTATE == 2:
        # Scatters periodic length patterns across CTA ids; a permutation because 37 does not divide the batch.
        b = (b * 37 + 17 * h + 3 * s) % tl.num_programs(1 if HEAD_FIRST else 0)
    elif ROTATE:
        b = (b + 17 * h + 3 * s) % tl.num_programs(1 if HEAD_FIRST else 0)
    # One-page partitions can use Table[b, s]. Issue that address read
    # beside Lengths; consume it only after the actual step is known.
    if HINT:
        hinted_phys = tl.load(Table + b.to(tl.int64) * TS + s)
    if QLEN > 1:
        # Read the first page indices for a sequence at capacity beside its length; used when the guess holds.
        if WINDOW:
            gstart = tl.maximum(TS * 64 - QLEN - WINDOW + 1, 0) // 64 * 64
        else:
            gstart = 0
        gfirst = gstart + s * (tl.cdiv(tl.cdiv(TS * 64 - gstart, BN), NS) * BN)
        grow = Table + b.to(tl.int64) * TS
        guess = (tl.load(grow + tl.minimum(gfirst // 64, TS - 1)), tl.load(grow + tl.minimum(gfirst // 64 + 1, TS - 1)),
                 tl.load(grow + tl.minimum(gfirst // 64 + 2, TS - 1)),
                 tl.load(grow + tl.minimum(gfirst // 64 + 3, TS - 1)))
    else:
        gfirst = 0
        guess = (0, 0, 0, 0)
    length = tl.load(Lengths + b).to(tl.int32)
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
    STAGES: tl.constexpr = RINGD if RING else 2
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
    if not HINT:
        hinted_phys = 0
    acc, maximum, denom, bad = _attend(q, kd, vd, kb, vb, Table, b, h, first, end, step, length, m, n, hinted_phys,
                                       QLEN, TS, BN, BM, WINDOW, PACKED, LAYOUT, SCALE, REG, KH, RING, DEEP, HINT, NS,
                                       RINGD, QLEN > 1, gfirst, guess, FIXED, MERGE_REPLAY)
    if FIXED and not MERGE_REPLAY:
        if bad != 0:
            tlx.workgroup_barrier()
            acc, maximum, denom, bad = _attend(q, kd, vd, kb, vb, Table, b, h, first, end, step, length, m, n,
                                               hinted_phys, QLEN, TS, BN, BM, WINDOW, PACKED, LAYOUT, SCALE, REG, KH,
                                               RING, DEEP, HINT, NS, RINGD, True, gfirst, guess)
    if QLEN > 1 and NS == 1:
        # The FMA path subtracts the rounded row maximum, so the maximum element keeps a residual up to half its
        # ulp. Past |max| = 2^20 that residual can overflow or underflow p; redo such CTAs with separate rounding.
        # Split launches leave this check to the merge, which sees every partition's maximum and sum.
        unsafe = ((tl.abs(maximum) >= 1048576.) & (maximum != -float('inf'))) | ~(denom < float('inf'))
        if tl.max(unsafe.to(tl.int32), 0) != 0:
            tlx.workgroup_barrier()
            acc, maximum, denom, bad = _attend(q, kd, vd, kb, vb, Table, b, h, first, end, step, length, m, n,
                                               hinted_phys, QLEN, TS, BN, BM, WINDOW, PACKED, LAYOUT, SCALE, REG, KH,
                                               RING, DEEP, HINT, NS, RINGD, False, gfirst, guess)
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
        if QLEN > 1:
            # All waves leave the K/V ring before the store conversion reuses its shared memory.
            tlx.workgroup_barrier()
        if RING and tl.cdiv(end - first, BN) >= max(4, RINGD - 1):
            # Amortize the store conversion only on partitions that use the ring.
            part_warps: tl.constexpr = REG.thread_shape[2]
            stored_acc = tlx.require_layout(
                tlx.release_layout(acc),
                tlx.layout(shape=((8, 4, part_warps), (8, 16 // part_warps)),
                           stride=((8, 64, 256), (1, 256 * part_warps))))
            tl.store(Part + offset[:, None] * 64 + d[None, :], stored_acc, m[:, None] < QLEN * 8)
        else:
            tl.store(Part + offset[:, None] * 64 + d[None, :], acc, m[:, None] < QLEN * 8)
        # Keep max and sum separate: max + log2(sum) loses the sum when
        # logits have very large magnitude, causing incorrect split weights.
        tl.store(Stats + offset * 2, maximum, m < QLEN * 8)
        tl.store(Stats + offset * 2 + 1, denom, m < QLEN * 8)


@triton.jit
def _exact_rows(Q, K, V, Table, Lengths, Out, b, h, m0, QLEN: tl.constexpr, KH: tl.constexpr, TS, WINDOW: tl.constexpr,
                RM: tl.constexpr, SCALE: tl.constexpr, PACKED: tl.constexpr):
    # Row-at-a-time FP32 attention with separately rounded scores, never taken on finite inputs with
    # |max * scale| < 2^20. No matrix instructions: the merge keeps its LDS and register footprint.
    d = tl.arange(0, 64)
    t = tl.arange(0, 16)
    length = tl.load(Lengths + b).to(tl.int32)
    start = tl.maximum(length - QLEN - WINDOW + 1, 0) // 64 * 64 if WINDOW else 0
    for i in range(0, RM):
        m = m0 + i
        if m < QLEN * 8:
            qoff = ((b.to(tl.int64) * QLEN + m // 8) * (KH * 8) + h * 8 + m % 8) * 64 + d
            q = tl.load(Q + qoff).to(tl.float32)
            qpos = length - QLEN + m // 8
            maximum = -float('inf')
            denom = 0.
            acc = tl.zeros((64, ), tl.float32)
            for base in range(start, length, 16):
                page = tl.load(Table + b.to(tl.int64) * TS + base // 64).to(tl.int64) * KH + h
                r = base % 64 + t
                if PACKED:
                    koff = ((page * 8 + d[None, :] // 8) * 64 + r[:, None]) * 8 + d[None, :] % 8
                    voff = ((page * 8 + r[:, None] // 8) * 64 + d[None, :]) * 8 + r[:, None] % 8
                else:
                    koff = (page * 64 + r[:, None]) * 64 + d[None, :]
                    voff = koff
                scores = tl.sum(tl.load(K + koff).to(tl.float32) * q[None, :], 1) * (SCALE * 1.4426950408889634)
                pos = base + t
                valid = (pos <= qpos) & (pos < length)
                if WINDOW:
                    valid &= pos > qpos - WINDOW
                scores = tl.where(valid, scores, -float('inf'))
                new_max = tl.maximum(maximum, tl.max(scores, 0))
                safe_max = tl.where(new_max == -float('inf'), 0., new_max)
                p = tl.exp2(scores - safe_max)
                alpha = tl.exp2(maximum - safe_max)
                denom = tl.fma(denom, alpha, tl.sum(p, 0))
                # Page padding may hold NaN; a zero weight does not clear it.
                v = tl.load(V + voff, mask=valid[:, None], other=0.).to(tl.float32)
                acc = tl.fma(acc, alpha, tl.sum(v * p[:, None], 0))
                maximum = new_max
            tl.store(Out + qoff, acc / tl.where(denom > 0, denom, 1.))


@triton.jit
def _merge_store(Part, Out, maxima, denom, offset, valid_s, m, d, b, h, QLEN: tl.constexpr, KH: tl.constexpr,
                 part=None):
    mx = tl.max(maxima, 1)
    mx = tl.where(mx == -float('inf'), 0., mx)
    weights = tl.exp2(maxima - mx[:, None])
    total = tl.sum(weights * denom, 1)
    if part is None:
        part = tl.load(Part + offset[:, :, None] * 64 + d[None, None, :],
                       valid_s[None, :, None] & (m[:, None, None] < QLEN * 8), 0.)
    result = tl.sum(part * weights[:, :, None], 1) / tl.where(total[:, None] > 0, total[:, None], 1.)
    outoff = ((b.to(tl.int64) * QLEN + m // 8) * (KH * 8) + h * 8 + m % 8)[:, None] * 64 + d[None, :]
    tl.store(Out + outoff, result, m[:, None] < QLEN * 8)


@triton.jit
def _reduce_impl(Part, Stats, Out, QLEN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr, BS: tl.constexpr,
                 RM: tl.constexpr, KH: tl.constexpr, RD: tl.constexpr, ACTIVE: tl.constexpr, used, Q, K, V, Table,
                 Lengths, WINDOW: tl.constexpr, TS, SCALE: tl.constexpr, PACKED: tl.constexpr):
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
    if QLEN > 1:
        # Issue the partial loads with the statistics: they do not depend on them.
        if not ACTIVE and BS == NS and (QLEN * 8) % RM == 0:
            part = tl.load(Part + offset[:, :, None] * 64 + d[None, None, :])
            maxima = tl.load(Stats + offset * 2)
            denom = tl.load(Stats + offset * 2 + 1)
        else:
            part = tl.load(Part + offset[:, :, None] * 64 + d[None, None, :],
                           valid_s[None, :, None] & (m[:, None, None] < QLEN * 8), 0.)
            maxima = tl.load(Stats + offset * 2, valid_s[None, :] & (m[:, None] < QLEN * 8), -float('inf'))
            denom = tl.load(Stats + offset * 2 + 1, valid_s[None, :] & (m[:, None] < QLEN * 8), 0.)
    else:
        maxima = tl.load(Stats + offset * 2, valid_s[None, :] & (m[:, None] < QLEN * 8), -float('inf'))
        denom = tl.load(Stats + offset * 2 + 1, valid_s[None, :] & (m[:, None] < QLEN * 8), 0.)
    if QLEN > 1:
        # Partitions use the FMA softmax (see _partition): recompute the rows if any range check fails.
        # The merge is stored unconditionally so the partial loads stay ahead of the statistics wait.
        _merge_store(Part, Out, maxima, denom, offset, valid_s, m, d, b, h, QLEN, KH, part)
        bad = ((tl.abs(maxima) >= 1048576.) & (maxima != -float('inf'))) | ~(denom < float('inf'))
        if tl.max(tl.max(bad.to(tl.int32), 1), 0) != 0:
            tl.static_assert(RD == 64)
            tl.debug_barrier()
            _exact_rows(Q, K, V, Table, Lengths, Out, b, h, group * RM, QLEN, KH, TS, WINDOW, RM, SCALE, PACKED)
    else:
        _merge_store(Part, Out, maxima, denom, offset, valid_s, m, d, b, h, QLEN, KH)


@triton.jit(do_not_specialize=["TS"])
def _reduce(Part, Stats, Out, Lengths, WINDOW: tl.constexpr, QLEN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr,
            BS: tl.constexpr, RM: tl.constexpr, KH: tl.constexpr, RD: tl.constexpr, CAPS: tl.constexpr,
            LIVE: tl.constexpr, Q, K, V, Table, TS, SCALE: tl.constexpr, PACKED: tl.constexpr):
    if not LIVE or WINDOW:
        _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW, TS,
                     SCALE, PACKED)
    elif QLEN == 1:
        # q1 writes neutral values for empty splits, so every lane of the
        # chosen tile is initialized. Avoid a per-lane active mask here.
        length = tl.load(Lengths + tl.program_id(1) // KH).to(tl.int32)
        bound = tl.minimum(tl.cdiv(length, 64), NS)
        if BS > 16 and bound <= 16:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 16, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW, TS,
                         SCALE, PACKED)
        elif BS > 32 and bound <= 32:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 32, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW, TS,
                         SCALE, PACKED)
        elif BS > 64 and bound <= 64:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 64, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW, TS,
                         SCALE, PACKED)
        elif BS > 128 and bound <= 128:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 128, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW,
                         TS, SCALE, PACKED)
        elif BS > 256 and bound <= 256:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 256, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW,
                         TS, SCALE, PACKED)
        else:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW, TS,
                         SCALE, PACKED)
    else:
        length = tl.load(Lengths + tl.program_id(1) // KH).to(tl.int32)
        tiles = tl.cdiv(length, 64)
        step = _partition_step(length, tiles, NS, CAPS)
        full = (NS - 1) * step < tiles
        if full:
            _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, False, NS, Q, K, V, Table, Lengths, WINDOW, TS,
                         SCALE, PACKED)
        else:
            used = tl.cdiv(tiles, tl.maximum(step, 1))
            if BS > 16 and used <= 16:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 16, RM, KH, RD, True, used, Q, K, V, Table, Lengths,
                             WINDOW, TS, SCALE, PACKED)
            elif BS > 32 and used <= 32:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 32, RM, KH, RD, True, used, Q, K, V, Table, Lengths,
                             WINDOW, TS, SCALE, PACKED)
            elif BS > 64 and used <= 64:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, 64, RM, KH, RD, True, used, Q, K, V, Table, Lengths,
                             WINDOW, TS, SCALE, PACKED)
            else:
                _reduce_impl(Part, Stats, Out, QLEN, BM, NS, BS, RM, KH, RD, True, used, Q, K, V, Table, Lengths,
                             WINDOW, TS, SCALE, PACKED)


def _fixed_reference():
    """TLX_GFX1250_DECODE_FIXED_REFERENCE=0 restores the online softmax in q_len 7/8 rings."""
    return os.environ.get("TLX_GFX1250_DECODE_FIXED_REFERENCE", "1") != "0"


def _speculative_knobs(batch, max_context_len, window, kv_heads, qlen):
    if (_fixed_reference() and window and window < max_context_len and window + qlen + 62 <= 2176
            and batch * kv_heads >= 512):
        # A dense window finishes sooner in one fixed-reference ring partition than in split partials that a second
        # launch must merge.
        return dict(w=4, d=4, wpe=5, s=1)
    return _ring_knobs(batch, max_context_len, window, kv_heads, qlen)


def _ring_knobs(batch, max_context_len, window, kv_heads, qlen):
    """q_len 7/8 launch settings fitted on MI450 against AITER at no higher error.

    w: warps, d: K/V ring depth, wpe: waves per EU. The split count is s, or else the base plan
    raised by sc (waves per SIMD to fill) and pm (most pages per split).
    """
    groups = batch * kv_heads
    wide = dict(w=4, d=3, wpe=4)
    split = dict(w=2, d=3, wpe=2, sc=2)
    if window and window < max_context_len:
        # mr: split windows leave abnormal-row replays to the merge; half the partition code runs faster with
        # serving's cold instruction caches.
        if 16 < groups <= 64 and batch <= 32:
            return dict(wide, s=6, mr=1)
        if 16 < batch <= 64 and groups == 128:
            return dict(wide, s=3, mr=1)
        if groups <= 16:
            return dict(wide, sc=2, mr=1)
        if 128 < groups <= 256:
            return dict(w=4, d=4, wpe=4, s=1)
        return dict(split, mr=1)
    # Ragged batches gain more from extra partials than uniform ones lose.
    if groups == 32 and max_context_len == 32768:
        return dict(w=2, d=3, wpe=2, s=24)
    if batch == 32 and kv_heads == 2 and max_context_len == 8192:
        return dict(wide, s=6)
    # q_len 7 tolerates fewer partials than q_len 8 at the same error.
    if qlen == 7 and max_context_len == 4096 and batch == 12 and kv_heads == 2:
        return dict(wide, s=8)
    if max_context_len == 8192 and groups == 256 and kv_heads == 16 and batch == 16:
        return dict(w=2, d=3, wpe=2, s=3)
    if qlen == 7 and max_context_len == 8192 and batch == 64 and kv_heads in (2, 16):
        return dict(w=2, d=3, wpe=2, s=3)
    if groups == 16 and max_context_len > 8192:
        return dict(split, d=4) if max_context_len > 32768 else split
    if groups == 2 and max_context_len == 8192:
        return dict(wide, sc=1)
    if (groups == 64 and max_context_len == 32768) or (groups == 128 and max_context_len == 8192):
        return dict(w=2, d=4, wpe=2, sf=2, mr=1)
    if groups >= 2048 and 8192 <= max_context_len <= 16384:
        return split
    if groups <= 16:
        # Past 8192 the capacity-based plan would overfill the device: fill one round of four-wave CTAs instead.
        if max_context_len <= 8192:
            return dict(wide, sc=2)
        return dict(wide, sf=4, mr=1) if groups >= 8 else dict(wide)
    if groups <= 64 and max_context_len <= 2048:
        return dict(wide, sc=2)
    if 128 < groups <= 256 and max_context_len <= 2048:
        return dict(w=4, d=4, wpe=4, s=1)
    if groups > 64 and max_context_len > 8192:
        if groups <= 256:
            # sf: the most splits that still fit one round of two-wave CTAs (four per WGP at waves_per_eu 2);
            # with K/V in HBM a second round costs a whole partition time.
            return dict(w=2, d=4, wpe=2, sf=2, mr=1)
        return dict(split, pm=64)
    if groups > 64 and max_context_len == 8192:
        # At least four partials: fewer raise the error above AITER.
        return dict(split, pm=32)
    if 256 < groups <= 512 and kv_heads >= 16 and max_context_len <= 2048:
        # Two partials: one partition's error exceeds AITER here.
        return dict(w=2, d=3, wpe=2, s=2)
    return split


def _select_config(batch, qlen, max_context_len, window=0, kv_heads=2):
    """Frozen dispatch rules; no on-device tuning or data-dependent host reads."""
    splits, warps, reduce_rows, reduce_warps = _base_config(batch, qlen, max_context_len, window, kv_heads)
    if qlen == 1:
        return splits, warps, reduce_rows, reduce_warps
    knobs = _speculative_knobs(batch, max_context_len, window, kv_heads, qlen)
    active = min(max_context_len, window + qlen + 62) if window else max_context_len
    splits = knobs.get("s", splits)
    if knobs.get("sc"):
        # Fill sc waves per SIMD of the 96 WGPs at the chosen warps.
        splits = max(1, min(triton.cdiv(active, 64), triton.cdiv(4 * 96 * knobs["sc"], batch * kv_heads * knobs["w"])))
    if knobs.get("sf"):
        # Whole rounds of CTAs: sf waves per SIMD of the 96 WGPs; take a second round when one is under 3/4 full.
        slots = 4 * 96 * knobs["sf"] // knobs["w"]
        groups = batch * kv_heads
        fill = slots // groups if 4 * (slots // groups) * groups >= 3 * slots else 2 * slots // groups
        splits = max(1, min(triton.cdiv(active, 64), fill))
    if knobs.get("pm"):
        # At most pm pages per split, so the longest sequences do not form the tail.
        splits = max(splits, min(triton.cdiv(active, 64), triton.cdiv(triton.cdiv(active, 64), knobs["pm"])))
    reduce_rows = min(8, max(1, 128 // triton.next_power_of_2(splits))) if batch * kv_heads >= 64 else 1
    return splits, knobs["w"], reduce_rows, 4 if splits >= 256 else 1


def _base_config(batch, qlen, max_context_len, window=0, kv_heads=2):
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
    reduce_rows = min(8, max(1, 128 // triton.next_power_of_2(splits))) if groups >= 64 and qlen > 1 else 1
    # Pair q1 head rows; each reduction CTA covers 32 output channels.
    if qlen == 1 and 1 < splits <= 128:
        reduce_rows = 2
    reduce_warps = 4 if splits >= 256 else 1
    return splits, warps, reduce_rows, reduce_warps


@lru_cache(maxsize=256)
def _runtime_caps(batch, qlen, capacity, window, heads, reserved):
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


def _plan(query, key_cache, value_cache, block_tables, query_length, sliding_window, max_context_len):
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
    if not query.is_cuda or any(t.device != query.device or not t.is_contiguous() for t in tensors):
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
    return batch, sliding_window, _select_config(batch, query_length, max_context_len, sliding_window, kv_heads)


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


def paged_attention_decode(query, key_cache, value_cache, context_lens, block_tables, sm_scale, query_length,
                           sliding_window, max_context_len, out, workspace, kv_layout="HND", *, k_descale=None,
                           v_descale=None, q_descale=None, causal=True, num_splits=None, out_gate=None,
                           out_norm_eps=1e-6):
    if key_cache.dtype == torch.float8_e4m3fn:
        from ..paged_attn_fp8.gfx1250_decode import paged_attention_decode as fp8_decode

        if out_gate is not None:
            raise InvalidInput("gfx1250 FP8 decode does not support an output gate")
        return fp8_decode(query, key_cache, value_cache, context_lens, block_tables, sm_scale, query_length,
                          sliding_window, max_context_len, out, workspace, kv_layout, k_descale=k_descale,
                          v_descale=v_descale, q_descale=q_descale, causal=causal, num_splits=num_splits)
    if (kv_layout != "HND" or not causal or num_splits is not None or out_gate is not None
            or any(scale is not None for scale in (k_descale, v_descale, q_descale))):
        raise InvalidInput("gfx1250 BF16 decode requires causal HND attention, automatic splits and no descales or "
                           "output gate")
    batch, window, config = _plan(query, key_cache, value_cache, block_tables, query_length, sliding_window,
                                  max_context_len)
    if (context_lens.shape != (batch, ) or context_lens.dtype not in (torch.int32, torch.int64)
            or context_lens.device != query.device or not context_lens.is_contiguous()):
        raise InvalidInput("context_lens must be contiguous int32 or int64 [batch] on query's GPU")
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
    ring_depth, waves_per_eu, merge_replay = 3, 0, False
    if query_length > 1:
        knobs = _speculative_knobs(batch, capacity, window, kv_heads, query_length)
        ring_depth = knobs["d"]
        merge_replay = bool(knobs.get("mr")) and splits > 1
        if key_cache.ndim == 5:
            waves_per_eu = knobs["wpe"]
        if not window:
            # A scrambled sequence order spreads ragged lengths over the device; neutral on uniform batches.
            # The multiplier must be coprime to the batch, otherwise the plain rotation.
            rotate = 2 if batch % 37 else 1
    grid = (kv_heads, batch, splits) if head_first else (batch, kv_heads, splits)
    # Specialize scheduling choices, not the tensor dimensions that selected them.
    packed = key_cache.ndim == 5
    table_width = block_tables.shape[1]
    cap_tiles = min(table_width, triton.cdiv(window + query_length + 62, 64)) if window else table_width
    hint = query_length == 1 and live and window == 0 and splits <= table_width
    ring = packed and query_length > 1 and cap_tiles >= 4 * splits
    fixed = ring and _fixed_reference()
    deep = (packed and query_length == 1 and batch * kv_heads <= 16 and window == 0 and splits > 1
            and table_width > 7 * splits and batch * kv_heads * splits <= 1024)
    _partition[grid](query, key_cache, value_cache, block_tables, context_lens,
                     partial, stats, out, query_length, table_width, splits, 64,
                     max(16, triton.next_power_of_2(query_length * 8)), window, packed, layout, sm_scale,
                     key_cache.shape[0], registers, kv_heads, rotate, head_first, caps, live, hint, ring, deep,
                     ring_depth, fixed, merge_replay, num_warps=warps, waves_per_eu=waves_per_eu)
    if splits > 1:
        reduce_columns = 32 if query_length == 1 and splits <= 128 else 64
        _reduce[(triton.cdiv(query_length * 8, reduce_rows), batch * kv_heads,
                 64 // reduce_columns)](partial, stats, out,
                                        context_lens, window, query_length, query_length * 8, splits,
                                        triton.next_power_of_2(splits), reduce_rows, kv_heads, reduce_columns, caps,
                                        live, *((query, key_cache, value_cache, block_tables) if query_length > 1 else
                                                (None, ) * 4), block_tables.shape[1], sm_scale, key_cache.ndim == 5,
                                        num_warps=reduce_warps)
    return out
