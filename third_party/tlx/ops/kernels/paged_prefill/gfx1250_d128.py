"""BF16 paged causal GQA8 prefill with head dimension 128 for gfx1250.

Operands follow AITER's ``unified_attention`` with ``q_prescaled=True``: Q ``[tokens, 8 * KH, 128]`` already multiplied by
``softmax_scale * log2(e)``, the shuffled 5-D page-64 cache K ``[pages, KH, 16, 64, 8]`` and V ``[pages, KH, 8, 128, 8]``,
int32 ``cu_q`` offsets, int32/int64 KV lengths and an int32 page table.

Two kernels, ported from optimized AITER Gluon head-128 kernels (``unified_attention_2d.py``):
- ``full_kernel`` (global attention): 256-row tiles, one wave per SIMD. Fixed softmax center from the first tile and
  the last fully visible ("peek") tile; a cold exact pass replays the block when a row sum overflows. The steady loop
  runs four stages per key tile (QK of key halves 0 and 1, PV of head halves 0 and 1), unrolled by two or four. For one
  sequence after a cached prefix of at least 32K keys whose grid leaves a partial last round, the lightest query
  blocks split their keys three ways (``tail_combine_kernel`` merges them).
- ``window_kernel`` (sliding window): 128-row tiles, two waves per SIMD, a running maximum per tile with an
  all-masked guard, round-toward-zero BF16 probabilities, and the window mask only in the first steady iteration.

Both order query blocks heaviest first (last sequence, last block). Rows past a sequence's queries are never stored.
Additions to the Gluon kernels: page-table reads past a sequence reread its last page, and V rows at or past the KV
length are zeroed in the final tiles, so unused slots of the last page never reach the output (no change otherwise).
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

D = 128
GROUP = 8
FULL_BM = 256
WINDOW_BM = 128
TAIL_SPLITS = 3
TAIL_MIN_PREFIX = 32768


@triton.constexpr_function
def _lay(warps):
    wb = {1: [], 2: [[1, 0]], 4: [[1, 0], [2, 0]], 8: [[1, 0], [2, 0], [4, 0]]}[warps]
    return tlx.amd_wmma_layout(wb, [], instr_shape=(16, 16, 32), version=3, transposed=True)


@triton.constexpr_function
def _lin():
    return tlx.swizzled_shared_layout_encoding(vectorSize=1, perPhase=1, maxPhase=1, order=[1, 0], numCTAs=[1, 1],
                                               numCTAsPerCGA=[1, 1], numCTASplit=[1, 1], numCTAOrder=[1, 0])


@triton.jit
def _wmma(a, b, c):
    L: tl.constexpr = _lay(tlx.num_warps())
    aa = tlx.require_layout(a, tlx.dot_operand_layout(0, L, k_width=8))
    bb = tlx.require_layout(b, tlx.dot_operand_layout(1, L, k_width=8))
    return tl.dot(aa, bb, tlx.require_layout(c, L))


@triton.jit
def _ids(trow, i, hi):
    return tl.load(trow + tl.minimum(i, hi))


@triton.jit
def _tdm(desc, buf, slot, page, KH: tl.constexpr):
    tlx.async_amd_descriptor_load(desc, tlx.local_view(buf, slot), [page * KH * 16, 0])


@triton.jit
def _block_of(CuQ, UsedK, g, NBLK):
    # Query block g of the flattened (sequence, block) order; its sequence's rows, KV length and a validity flag.
    batch = g // NBLK
    block = g % NBLK
    q_beg = tl.load(CuQ + batch)
    sq = tl.load(CuQ + batch + 1) - q_beg
    sk = tl.load(UsedK + batch).to(tl.int32)
    return batch, block, q_beg.to(tl.int64), sq, sk


# --- global attention -------------------------------------------------------------------------------------------------


@triton.jit
def _k_half(kb, slot, h: tl.constexpr):
    # [16, 512] = [D/8, 64 keys, 8] -> [64 keys, 128]; key half h -> [128 dims, 32 keys]
    kv = tlx.local_reshape(tlx.local_trans(tlx.local_reshape(tlx.local_view(kb, slot), [16, 64, 8]), [1, 0, 2]),
                           [64, 128])
    return tlx.local_load(tlx.local_trans(tlx.local_slice(kv, [32 * h, 0], [32, 128])), relaxed=True)


@triton.jit
def _v_piece(vb, slot, kh: tl.constexpr, dh: tl.constexpr):
    # [16, 512] = [8 key groups, 128 dims, 8] -> [64 keys, 128]; keys [32kh, +32), dims [64dh, +64)
    vv = tlx.local_reshape(tlx.local_trans(tlx.local_reshape(tlx.local_view(vb, slot), [8, 128, 8]), [0, 2, 1]),
                           [64, 128])
    return tlx.local_load(tlx.local_slice(vv, [32 * kh, 64 * dh], [32, 64]), relaxed=True)


@triton.jit
def _ld_k2(kb, slot, n: tl.constexpr):
    tlx.async_amd_descriptor_wait(n)
    return _k_half(kb, slot, 0), _k_half(kb, slot, 1)


@triton.jit
def _ld_v4(vb, slot, n: tl.constexpr):
    tlx.async_amd_descriptor_wait(n)
    return (_v_piece(vb, slot, 0, 0), _v_piece(vb, slot, 1, 0), _v_piece(vb, slot, 0, 1), _v_piece(vb, slot, 1, 1))


@triton.jit
def _vrows(v, first, sk):
    # zero V rows at or past the KV length (unused slots of the last page may hold any value), in the WMMA operand
    # layout so the LDS read still lands there directly
    L: tl.constexpr = _lay(tlx.num_warps())
    opl: tl.constexpr = tlx.dot_operand_layout(1, L, k_width=8)
    v = tlx.require_layout(v, opl)
    keys = tlx.require_layout(first + tl.broadcast_to(tl.arange(0, v.shape[0])[:, None], v.shape), opl)
    return tl.where(keys < sk, v, tl.zeros_like(v))


@triton.jit
def _vmask4(va0, vb0, va1, vb1, tile, sk):
    if (tile + 1) * 64 > sk:
        va0 = _vrows(va0, tile * 64, sk)
        vb0 = _vrows(vb0, tile * 64 + 32, sk)
        va1 = _vrows(va1, tile * 64, sk)
        vb1 = _vrows(vb1, tile * 64 + 32, sk)
    return va0, vb0, va1, vb1


@triton.jit
def _pv(p0, p1, va, vb_, acc):
    acc = _wmma(p0, va, acc)
    return _wmma(p1, vb_, acc)


@triton.jit
def _causal(s, tile, h: tl.constexpr, qpos):
    keys = tile * 64 + 32 * h + tl.arange(0, 32)
    return tl.where(keys[None, :] <= qpos[:, None], s, -float("inf"))


@triton.jit
def _step(j, slot, k0, k1, qk1_shifted, p0, Lsum, acc0, acc1, pages, q, seed, kd, vd, kb, vb, trow, hi,
          KH: tl.constexpr, SLOTS: tl.constexpr):
    # Compute QK(j+1) and PV(j). The four-slot ring pairs V(j) with K(j+2) in the same slot, so one
    # wait covers both. With two slots we must wait separately before recycling the current V slot.
    other = (slot + SLOTS - 1) % SLOTS
    # The queued page IDs cover j+2..j+3 with two slots and j+3..j+5 with four.
    page = _ids(trow, j + SLOTS + 2, hi)
    qk0 = _wmma(q, k0, seed)
    va0, vb0, va1, vb1 = _ld_v4(vb, slot, SLOTS)
    if SLOTS == 4:
        _tdm(vd, vb, other, pages[0], KH)
        _tdm(kd, kb, other, pages[2], KH)
    else:
        _tdm(kd, kb, other, pages[1], KH)
    # Overlap the first conversion with QK-0 and the exponentials with QK-1.
    p0b = p0.to(tl.bfloat16)
    tlx.amd_sched_barrier(0)
    p1 = tl.exp2(qk1_shifted)
    qk1 = _wmma(q, k1, seed)
    tlx.amd_sched_barrier(0)
    Lsum = Lsum + tl.sum(p0 + p1, 1)
    p1b = p1.to(tl.bfloat16)
    acc0 = _pv(p0b, p1b, va0, vb0, acc0)
    tlx.amd_sched_barrier(0)
    if SLOTS == 4:
        k0, k1 = _k_half(kb, slot, 0), _k_half(kb, slot, 1)
        pages = (pages[1], pages[2], page)
    else:
        k0, k1 = _ld_k2(kb, slot, 2)
        _tdm(vd, vb, slot, pages[0], KH)
        pages = (pages[1], page)
    acc1 = _pv(p0b, p1b, va1, vb1, acc1)
    p0 = tl.exp2(qk0)
    return k0, k1, qk1, p0, Lsum, acc0, acc1, pages


@triton.jit(do_not_specialize=["NPAGES", "TABLE_STRIDE", "NBLK", "QOFF", "WS_ROWS"])
def full_kernel(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, NBLK, KH: tl.constexpr, QOFF=0,
                NSPLIT: tl.constexpr = 1, W=None, LSE=None, WS_ROWS=0, SLOTS: tl.constexpr = 2):
    tl.static_assert(SLOTS == 2 or SLOTS == 4)
    D: tl.constexpr = 128
    BM: tl.constexpr = 256
    TOK: tl.constexpr = BM // 8
    kv_head = tl.program_id(0)
    g = QOFF + tl.num_programs(1) - 1 - tl.program_id(1)
    batch, block, q_start, SQ, SK = _block_of(CuQ, UsedK, g, NBLK)
    if block * TOK >= SQ:
        return
    head = kv_head * 8

    qd = tl.make_tensor_descriptor(Q + q_start * KH * 8 * D + head * D, [SQ, 8 * D], [KH * 8 * D, 1], [TOK, 8 * D])
    # Pin the padding of each 128-element Q row to keep register allocation stable across compiler layouts.
    q_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(128, 8)], [TOK, 8 * D], [1, 0])
    qb = tlx.local_alloc((TOK, 8 * D), tl.bfloat16, 1, layout=q_layout)
    kd = tl.make_tensor_descriptor(K + kv_head * 64 * D, [NPAGES * KH * 16, 512], [512, 1], [16, 512])
    vd = tl.make_tensor_descriptor(V + kv_head * 64 * D, [NPAGES * KH * 16, 512], [512, 1], [16, 512])
    kb = tlx.local_alloc((16, 512), tl.bfloat16, SLOTS, layout=_lin())
    vb = tlx.local_alloc((16, 512), tl.bfloat16, SLOTS, layout=_lin())
    trow = Tables + batch.to(tl.int64) * TABLE_STRIDE
    # page reads past the sequence (prefetch, padding tiles) reread its last page
    hi = tl.minimum(TABLE_STRIDE - 1, tl.maximum(tl.cdiv(SK, 64) - 1, 0))

    first_q = block * TOK + (SK - SQ)
    qpos = first_q + tl.arange(0, BM) // 8
    t0 = 0
    t_real = tl.cdiv(tl.minimum(first_q + TOK, SK), 64)
    if NSPLIT > 1:
        # [0, t_real) in min(NSPLIT, t_real // 3) contiguous pieces of at least 3 tiles; a split past that count
        # reruns the last 3 tiles and the combine drops it
        split = tl.program_id(2)
        s_eff = tl.maximum(tl.minimum(t_real // 3, NSPLIT), 1)
        empty = split >= s_eff
        lo = (split * t_real) // s_eff
        up = ((split + 1) * t_real) // s_eff
        t0 = tl.where(empty, tl.maximum(t_real - 3, 0), lo)
        t_real = tl.where(empty, t_real, up)
    safe = tl.maximum(tl.minimum((first_q + 1) // 64, t_real - 1), t0)
    tile_end = tl.maximum(t0 + 3, t_real)

    tlx.async_amd_descriptor_load(qd, tlx.local_view(qb, 0), [block * TOK, 0], clamp_bounds=True)
    tlx.async_amd_descriptor_wait(0)
    q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, D]), relaxed=True)

    # V(t) and K(t+2) share the slot index (t - t0) % SLOTS. Use the second K page's slot for the peek.
    first: tl.constexpr = SLOTS - 2
    second: tl.constexpr = SLOTS - 1
    peek = tl.maximum(safe - 1, t0)
    n0 = _ids(trow, t0, hi)
    n1 = _ids(trow, t0 + 1, hi)
    n2 = _ids(trow, t0 + 2, hi)
    n3 = _ids(trow, t0 + 3, hi)
    z = tl.zeros((BM, 32), tl.float32)
    _tdm(kd, kb, second, _ids(trow, peek, hi), KH)
    _tdm(kd, kb, first, n0, KH)
    kp0, kp1 = _ld_k2(kb, second, 1)
    m_peek = tl.maximum(tl.max(_wmma(q, kp0, z), 1), tl.max(_wmma(q, kp1, z), 1))
    m_peek = tl.where(safe > t0, m_peek, -float("inf"))

    _tdm(kd, kb, second, n1, KH)
    _tdm(vd, vb, 0, n0, KH)
    k0, k1 = _ld_k2(kb, first, 2)
    _tdm(kd, kb, 0, n2, KH)
    _tdm(vd, vb, 1, n1, KH)
    qk0 = _wmma(q, k0, z)
    qk1 = _wmma(q, k1, z)
    if t0 >= safe:
        qk0 = _causal(qk0, t0, 0, qpos)
        qk1 = _causal(qk1, t0, 1, qpos)
    M = tl.maximum(tl.maximum(tl.max(qk0, 1), tl.max(qk1, 1)), m_peek)
    k0, k1 = _ld_k2(kb, second, 3)
    if SLOTS == 4:
        n4 = _ids(trow, t0 + 4, hi)
        n5 = _ids(trow, t0 + 5, hi)
        _tdm(kd, kb, 1, n3, KH)
        _tdm(vd, vb, 2, n2, KH)
        _tdm(kd, kb, first, n4, KH)
        pages = (n3, n4, n5)
    else:
        pages = (n2, n3)
    qk1_shifted = qk1 - M[:, None]
    p0 = tl.exp2(qk0 - M[:, None])
    seed = z - M[:, None]
    Lsum = tl.zeros([BM], tl.float32)
    acc0 = tl.zeros([BM, 64], tl.float32)
    acc1 = tl.zeros([BM, 64], tl.float32)

    # Unroll full groups with constant slot indices, then handle the remaining mask-free tiles.
    loop_hi = tile_end - 3
    group_hi = t0 + (loop_hi - t0) // SLOTS * SLOTS
    for j0 in range(t0, group_hi, SLOTS):
        for idx in tl.static_range(SLOTS):
            k0, k1, qk1_shifted, p0, Lsum, acc0, acc1, pages = _step(j0 + idx, idx, k0, k1, qk1_shifted, p0, Lsum, acc0,
                                                                     acc1, pages, q, seed, kd, vd, kb, vb, trow, hi, KH,
                                                                     SLOTS)
            tlx.amd_sched_barrier(0)
    for j in range(group_hi, loop_hi):
        k0, k1, qk1_shifted, p0, Lsum, acc0, acc1, pages = _step(j, (j - t0) % SLOTS, k0, k1, qk1_shifted, p0, Lsum,
                                                                 acc0, acc1, pages, q, seed, kd, vd, kb, vb, trow, hi,
                                                                 KH, SLOTS)

    # Epilogue: tiles tile_end-3 (probabilities pending), tile_end-2 (K in registers) and tile_end-1.
    e2 = tile_end - 2
    e3 = tile_end - 1
    b_cur = (tile_end - 3 - t0) % SLOTS
    b_nxt = (b_cur + 1) % SLOTS
    b_end = (b_cur + 2) % SLOTS
    qk0 = _wmma(q, k0, seed)
    p1 = tl.exp2(qk1_shifted)
    if e2 >= safe:
        qk0 = _causal(qk0, e2, 0, qpos)
    va0, vb0, va1, vb1 = _ld_v4(vb, b_cur, SLOTS)
    qk1 = _wmma(q, k1, seed)
    if e2 >= safe:
        qk1 = _causal(qk1, e2, 1, qpos)
    Lsum = Lsum + tl.sum(p0 + p1, 1)
    p0b = p0.to(tl.bfloat16)
    p1b = p1.to(tl.bfloat16)
    if SLOTS == 4:
        k0, k1 = _k_half(kb, b_cur, 0), _k_half(kb, b_cur, 1)
    else:
        _tdm(vd, vb, b_cur, pages[0], KH)
        k0, k1 = _ld_k2(kb, b_cur, 2)
    acc0 = _pv(p0b, p1b, va0, vb0, acc0)
    acc1 = _pv(p0b, p1b, va1, vb1, acc1)
    p0 = tl.exp2(qk0)
    va0, vb0, va1, vb1 = _ld_v4(vb, b_nxt, 1)
    qk0 = _causal(_wmma(q, k0, seed), e3, 0, qpos)
    p1 = tl.exp2(qk1)
    qk1 = _causal(_wmma(q, k1, seed), e3, 1, qpos)
    Lsum = Lsum + tl.sum(p0 + p1, 1)
    p0b = p0.to(tl.bfloat16)
    p1b = p1.to(tl.bfloat16)
    acc0 = _pv(p0b, p1b, va0, vb0, acc0)
    wa0, wb0, wa1, wb1 = _ld_v4(vb, b_end, 0)
    wa0, wb0, wa1, wb1 = _vmask4(wa0, wb0, wa1, wb1, e3, SK)
    acc1 = _pv(p0b, p1b, va1, vb1, acc1)
    p0 = tl.exp2(qk0)
    p1 = tl.exp2(qk1)
    Lsum = Lsum + tl.sum(p0 + p1, 1)
    p0b = p0.to(tl.bfloat16)
    p1b = p1.to(tl.bfloat16)
    acc0 = _pv(p0b, p1b, wa0, wb0, acc0)
    acc1 = _pv(p0b, p1b, wa1, wb1, acc1)

    # Only tile tile_end-1 can hold keys at or past SK when the walk covers at least 3 real tiles; shorter walks
    # (padding tiles reread the last page) take the masked path below.
    bad = (Lsum > 1.2676506e30) | (Lsum != Lsum) | (t_real < t0 + 3)
    if tl.max(bad.to(tl.int32), 0) > 0:
        # cold path: exact running maximum, one tile at a time through slot 0
        M = tl.full([BM], -float("inf"), tl.float32)
        Lsum = tl.zeros([BM], tl.float32)
        acc0 = tl.zeros([BM, 64], tl.float32)
        acc1 = tl.zeros([BM, 64], tl.float32)
        for t in range(t0, t_real):
            pg = _ids(trow, t, hi)
            _tdm(kd, kb, 0, pg, KH)
            _tdm(vd, vb, 0, pg, KH)
            k0, k1 = _ld_k2(kb, 0, 0)
            s0 = _causal(_wmma(q, k0, z), t, 0, qpos)
            s1 = _causal(_wmma(q, k1, z), t, 1, qpos)
            m_new = tl.maximum(M, tl.maximum(tl.max(s0, 1), tl.max(s1, 1)))
            alpha = tl.exp2(M - m_new)
            p0 = tl.exp2(s0 - m_new[:, None])
            p1 = tl.exp2(s1 - m_new[:, None])
            Lsum = tl.fma(Lsum, alpha, tl.sum(p0 + p1, 1))
            va0, vb0, va1, vb1 = _ld_v4(vb, 0, 0)
            va0, vb0, va1, vb1 = _vmask4(va0, vb0, va1, vb1, t, SK)
            acc0 = _pv(p0.to(tl.bfloat16), p1.to(tl.bfloat16), va0, vb0, acc0 * alpha[:, None])
            acc1 = _pv(p0.to(tl.bfloat16), p1.to(tl.bfloat16), va1, vb1, acc1 * alpha[:, None])
            M = m_new

    rows = block * TOK + tl.arange(0, BM) // 8
    heads = head + tl.arange(0, BM) % 8
    base = ((q_start + rows[:, None]) * (KH * 8) + heads[:, None]) * D
    dims = tl.arange(0, 64)[None, :]
    keep = rows[:, None] < SQ
    if NSPLIT > 1:
        lsafe = tl.where(Lsum > 0, Lsum, 1.0)
        inv = 1.0 / lsafe
        wbase = split.to(tl.int64) * WS_ROWS * D + base
        tl.store(W + wbase + dims, acc0 * inv[:, None], keep)
        tl.store(W + wbase + 64 + dims, acc1 * inv[:, None], keep)
        lrow = (q_start + rows) * (KH * 8) + heads
        lse = tl.where((Lsum > 0) & (~empty), M + tl.log2(lsafe), -float("inf"))
        tl.store(LSE + split.to(tl.int64) * WS_ROWS + lrow, lse, rows < SQ)
    else:
        inv = 1.0 / Lsum
        tl.store(Out + base + dims, (acc0 * inv[:, None]).to(tl.bfloat16), keep)
        tl.store(Out + base + 64 + dims, (acc1 * inv[:, None]).to(tl.bfloat16), keep)


@triton.jit(do_not_specialize=["NSTRIDE", "NCOMB"])
def tail_combine_kernel(W, LSE, Out, NSTRIDE, NCOMB, SPLITS: tl.constexpr, R: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    ok = r < NCOMB
    mx = tl.full([R], -float("inf"), tl.float32)
    for i in tl.static_range(SPLITS):
        mx = tl.maximum(mx, tl.load(LSE + i * NSTRIDE + r, mask=ok, other=-float("inf")))
    mx = tl.where(mx == -float("inf"), 0.0, mx)
    acc = tl.zeros([R, 128], tl.float32)
    den = tl.zeros([R], tl.float32)
    d = tl.arange(0, 128)
    for i in tl.static_range(SPLITS):
        w = tl.exp2(tl.load(LSE + i * NSTRIDE + r, mask=ok, other=-float("inf")) - mx)
        acc = tl.fma(w[:, None], tl.load(W + (i * NSTRIDE + r)[:, None] * 128 + d[None, :], mask=ok[:, None],
                                         other=0.0), acc)
        den += w
    tl.store(Out + r[:, None] * 128 + d[None, :], (acc / den[:, None]).to(tl.bfloat16), mask=ok[:, None])


# --- sliding window ---------------------------------------------------------------------------------------------------


@triton.jit
def _ld_k(kb, slot, n: tl.constexpr):
    tlx.async_amd_descriptor_wait(n)
    kv = tlx.local_reshape(tlx.local_trans(tlx.local_reshape(tlx.local_view(kb, slot), [16, 64, 8]), [1, 0, 2]),
                           [64, 128])
    return tlx.local_load(tlx.local_trans(kv), relaxed=True)


@triton.jit
def _ld_v(vb, slot, n: tl.constexpr):
    tlx.async_amd_descriptor_wait(n)
    vv = tlx.local_reshape(tlx.local_trans(tlx.local_reshape(tlx.local_view(vb, slot), [8, 128, 8]), [0, 2, 1]),
                           [64, 128])
    return tlx.local_load(vv, relaxed=True)


@triton.jit
def _vmask(v, tile, sk):
    if (tile + 1) * 64 > sk:
        v = _vrows(v, tile * 64, sk)
    return v


@triton.jit
def _wmask(S, j, ctxq, WIN: tl.constexpr):
    off = j * 64 + tl.arange(0, 64)[None, :]
    return tl.where((off < ctxq + 1) & ((ctxq - off) < WIN), S, -float("inf"))


@triton.jit
def _part0(S, M, skip, j, tile_start):
    m_ij = tl.maximum(M, tl.max(S, 1))
    m_ij = tl.where(m_ij > -float("inf"), m_ij, 0.0)
    p = tl.exp2(S - m_ij[:, None])
    alpha = tl.exp2(M - m_ij)
    m_ij = tl.where(skip & (j == tile_start), M, m_ij)
    return p, alpha, m_ij


@triton.jit
def _part1(p, L, acc, alpha):
    acc = acc * alpha[:, None]
    l_ij = tl.sum(p, 1)
    pb = p.to(tl.bfloat16, fp_downcast_rounding="rtz")
    L = tl.fma(L, alpha, l_ij)
    return pb, L, acc


@triton.jit
def _wbody(j, k, p, alpha, M, L, acc, n2, n3, b_cur, b_nxt, q, kd, vd, kb, vb, trow, hi, ctxq, wmte, MASK: tl.constexpr,
           KH: tl.constexpr, WIN: tl.constexpr):
    n4 = _ids(trow, j + 4, hi)
    S = _wmma(q, k, tl.zeros((q.shape[0], 64), tl.float32))
    if MASK:
        if j + 1 < wmte:
            S = _wmask(S, j + 1, ctxq, WIN)
    else:
        tlx.amd_sched_barrier(0)
    v = _ld_v(vb, b_cur, 2)
    _tdm(kd, kb, b_nxt, n3, KH)
    pb, L, acc = _part1(p, L, acc, alpha)
    acc = _wmma(pb, v, acc)
    p, alpha, M = _part0(S, M, False, 0, 1)
    k = _ld_k(kb, b_cur, 2)
    _tdm(vd, vb, b_cur, n2, KH)
    return k, p, alpha, M, L, acc, n3, n4


@triton.jit(do_not_specialize=["NPAGES", "TABLE_STRIDE", "NBLK"])
def window_kernel(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, NBLK, KH: tl.constexpr, WIN: tl.constexpr):
    D: tl.constexpr = 128
    BM: tl.constexpr = 128
    TOK: tl.constexpr = BM // 8
    Q8: tl.constexpr = 8
    kv_head = tl.program_id(0)
    g = tl.num_programs(1) - 1 - tl.program_id(1)
    batch, block, q_start, SQ, SK = _block_of(CuQ, UsedK, g, NBLK)
    if block * TOK >= SQ:
        return
    head = kv_head * 8
    ctx = SK - SQ

    qd = tl.make_tensor_descriptor(Q + q_start * KH * 8 * D + head * D, [SQ, 8 * D], [KH * 8 * D, 1], [TOK, 8 * D])
    qb = tlx.local_alloc((TOK, 8 * D), tl.bfloat16, 1)
    kd = tl.make_tensor_descriptor(K + kv_head * 64 * D, [NPAGES * KH * 16, 512], [512, 1], [16, 512])
    vd = tl.make_tensor_descriptor(V + kv_head * 64 * D, [NPAGES * KH * 16, 512], [512, 1], [16, 512])
    kb = tlx.local_alloc((16, 512), tl.bfloat16, 2, layout=_lin())
    vb = tlx.local_alloc((16, 512), tl.bfloat16, 2, layout=_lin())
    trow = Tables + batch.to(tl.int64) * TABLE_STRIDE
    hi = tl.minimum(TABLE_STRIDE - 1, tl.maximum(tl.cdiv(SK, 64) - 1, 0))

    qpos_lo = block * TOK
    qpos_hi = tl.minimum(qpos_lo + (BM - 1) // 8, SQ - 1)
    num_tiles = tl.cdiv(SK, 64)
    tile_start = tl.maximum(0, (ctx + qpos_lo - WIN + 1) // 64)
    tile_end = tl.minimum((ctx + qpos_hi) // 64 + 1, num_tiles)
    wmte = (tl.maximum(ctx + qpos_hi - WIN + 1, 0) + 63) // 64
    safe = tl.maximum(tl.minimum((ctx + qpos_lo + 1) // 64, tile_end - 1), tile_start)
    tok = tl.arange(0, BM) // 8
    ctxq = (ctx + qpos_lo + tok)[:, None]
    # rows whose 8-row group would start after this block's first tile keep M = -inf there
    q8_lo = qpos_lo + (tok // Q8) * Q8
    skip = tl.maximum(0, (ctx + q8_lo - WIN + 1) // 64) > tile_start

    tlx.async_amd_descriptor_load(qd, tlx.local_view(qb, 0), [block * TOK, 0], clamp_bounds=True)
    tlx.async_amd_descriptor_wait(0)
    q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, D]), relaxed=True)

    M = tl.full([BM], -float("inf"), tl.float32)
    L = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    z = tl.zeros((BM, 64), tl.float32)
    if tile_end - tile_start >= 3:
        n0 = _ids(trow, tile_start, hi)
        n1 = _ids(trow, tile_start + 1, hi)
        n2 = _ids(trow, tile_start + 2, hi)
        n3 = _ids(trow, tile_start + 3, hi)
        _tdm(kd, kb, 0, n0, KH)
        _tdm(kd, kb, 1, n1, KH)
        _tdm(vd, vb, 0, n0, KH)
        k = _ld_k(kb, 0, 2)
        _tdm(kd, kb, 0, n2, KH)
        _tdm(vd, vb, 1, n1, KH)
        S = _wmma(q, k, z)
        if tile_start >= safe:
            S = _wmask(S, tile_start, ctxq, WIN)
        else:
            if tile_start < wmte:
                S = _wmask(S, tile_start, ctxq, WIN)
        k = _ld_k(kb, 1, 3)
        p, alpha, M = _part0(S, M, skip, tile_start, tile_start)
        # at most one window-masked iteration, then the branch-free loop
        split = tl.minimum(tl.maximum(wmte - 1, tile_start), tile_end - 3)
        for j in range(tile_start, split):
            b_cur = (j - tile_start) % 2
            k, p, alpha, M, L, acc, n2, n3 = _wbody(j, k, p, alpha, M, L, acc, n2, n3, b_cur, 1 - b_cur, q, kd, vd, kb,
                                                    vb, trow, hi, ctxq, wmte, True, KH, WIN)
        for j in range(split, tile_end - 3):
            b_cur = (j - tile_start) % 2
            k, p, alpha, M, L, acc, n2, n3 = _wbody(j, k, p, alpha, M, L, acc, n2, n3, b_cur, 1 - b_cur, q, kd, vd, kb,
                                                    vb, trow, hi, ctxq, wmte, False, KH, WIN)
        e2 = tile_end - 2
        e3 = tile_end - 1
        b_cur = (tile_end - 3 - tile_start) % 2
        b_nxt = 1 - b_cur
        S = _wmma(q, k, z)
        if e2 >= safe:
            S = _wmask(S, e2, ctxq, WIN)
        else:
            if e2 < wmte:
                S = _wmask(S, e2, ctxq, WIN)
        v = _ld_v(vb, b_cur, 2)
        pb, L, acc = _part1(p, L, acc, alpha)
        _tdm(vd, vb, b_cur, n2, KH)
        k = _ld_k(kb, b_cur, 2)
        acc = _wmma(pb, v, acc)
        p, alpha, M = _part0(S, M, False, 0, 1)
        v = _ld_v(vb, b_nxt, 1)
        S = _wmask(_wmma(q, k, z), e3, ctxq, WIN)
        pb, L, acc = _part1(p, L, acc, alpha)
        acc = _wmma(pb, v, acc)
        v = _vmask(_ld_v(vb, b_cur, 0), e3, SK)
        p, alpha, M = _part0(S, M, False, 0, 1)
        pb, L, acc = _part1(p, L, acc, alpha)
        acc = _wmma(pb, v, acc)
    else:
        # one or two tiles
        _tdm(kd, kb, 0, _ids(trow, tile_start, hi), KH)
        _tdm(vd, vb, 0, _ids(trow, tile_start, hi), KH)
        nxt = _ids(trow, tile_start + 1, hi)
        for j in range(tile_start, tile_end):
            b = (j - tile_start) % 2
            n2s = _ids(trow, j + 2, hi)
            if j < tile_end - 1:
                k = _ld_k(kb, b, 1)
                _tdm(kd, kb, 1 - b, nxt, KH)
                _tdm(vd, vb, 1 - b, nxt, KH)
            else:
                k = _ld_k(kb, b, 1)
            S = _wmma(q, k, z)
            if j < safe:
                if j < wmte:
                    S = _wmask(S, j, ctxq, WIN)
            else:
                S = _wmask(S, j, ctxq, WIN)
            p, alpha, M_new = _part0(S, M, skip, j, tile_start)
            M = M_new
            pb, L, acc = _part1(p, L, acc, alpha)
            if j < tile_end - 1:
                v = _ld_v(vb, b, 2)
            else:
                v = _vmask(_ld_v(vb, b, 0), j, SK)
            acc = _wmma(pb, v, acc)
            nxt = n2s

    inv = 1.0 / L
    rows = qpos_lo + tok
    heads = head + tl.arange(0, BM) % 8
    base = ((q_start + rows[:, None]) * (KH * 8) + heads[:, None]) * D
    dims = tl.arange(0, D)[None, :]
    tl.store(Out + base + dims, (acc * inv[:, None]).to(tl.bfloat16), rows[:, None] < SQ)


# --- FP8 pages with per-token asymmetric qparams ----------------------------------------------------------------------


@triton.jit(do_not_specialize=["TABLE_STRIDE", "OUT_PAGES", "ZERO_PAGE"])
def dequant_kernel(K8, V8, K_PAGE, K_HEAD, V_PAGE, V_HEAD, Tables, TABLE_STRIDE, UsedK, CuQ, KB, VB, TB, OUT_PAGES,
                   ZERO_PAGE, WIN: tl.constexpr):
    D: tl.constexpr = 128
    # One (sequence, page, KV head): FP8 codes K [D/16][64][16] and V [4][D][16], each followed by 64 int32 qparams
    # (fp16 scale | fp16 shift << 16), to BF16 K [D/8][64][8] and V [8][D][8] of compact page b * OUT_PAGES + j.
    # Programs (0, 0, h) also zero head h of page ZERO_PAGE.
    b = tl.program_id(0)
    j = tl.program_id(1)
    h = tl.program_id(2)
    kh = tl.num_programs(2)
    sk = tl.load(UsedK + b).to(tl.int32)
    sq = tl.load(CuQ + b + 1) - tl.load(CuQ + b)
    first = 0
    if WIN > 0:
        first = tl.maximum(sk - sq - WIN + 1, 0) // 64
    dst = b * OUT_PAGES + j
    unread = (j < first) | (j >= tl.cdiv(sk, 64))
    if h == 0:
        tl.store(TB + dst, tl.where(unread, ZERO_PAGE, dst))
    if (b == 0) & (j == 0):
        zrow = (ZERO_PAGE.to(tl.int64) * kh + h) * (64 * D)
        zeros = tl.zeros((64 * D, ), tl.bfloat16)
        tl.store(KB + zrow + tl.arange(0, 64 * D), zeros)
        tl.store(VB + zrow + tl.arange(0, 64 * D), zeros)
    if unread:
        return
    page = tl.load(Tables + b.to(tl.int64) * TABLE_STRIDE + j).to(tl.int64)
    krow = K8 + page * K_PAGE + h * K_HEAD
    vrow = V8 + page * V_PAGE + h * V_HEAD
    orow = (dst.to(tl.int64) * kh + h) * (64 * D)
    tok = tl.arange(0, 64)
    kq = tl.load((krow + 64 * D).to(tl.pointer_type(tl.int32)) + tok)
    vq = tl.load((vrow + 64 * D).to(tl.pointer_type(tl.int32)) + tok)
    e = tl.arange(0, 16)[None, None, :]
    a = tl.arange(0, D // 16)[:, None, None]
    s = tok[None, :, None]
    k_scale = (kq & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)[None, :, None]
    k_shift = ((kq >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)[None, :, None]
    kf = tl.fma(tl.load(krow + a * (64 * 16) + s * 16 + e).to(tl.float32), k_scale, k_shift).to(tl.bfloat16)
    kf = tl.reshape(tl.permute(tl.reshape(kf, (D // 16, 64, 2, 8)), (0, 2, 1, 3)), (64 * D, ))
    tl.store(KB + orow + tl.arange(0, 64 * D), kf)
    g = tl.arange(0, 4)[:, None, None]
    d = tl.arange(0, D)[None, :, None]
    v_scale = tl.reshape((vq & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32), (4, 1, 16))
    v_shift = tl.reshape(((vq >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32), (4, 1, 16))
    vf = tl.fma(tl.load(vrow + g * (D * 16) + d * 16 + e).to(tl.float32), v_scale, v_shift).to(tl.bfloat16)
    vf = tl.reshape(tl.permute(tl.reshape(vf, (4, D, 2, 8)), (0, 2, 1, 3)), (64 * D, ))
    tl.store(VB + orow + tl.arange(0, 64 * D), vf)


def dequant_pages(k, v, tables, used_k, cu_q, max_context_len, window):
    """BF16 copies of the FP8 pages a call reads, as a compact shuffled cache and its page table. Entries the call
    does not read (past a sequence's last page or before its first window page) point at a zeroed page."""
    kh = k.shape[1]
    nseq = used_k.numel()
    pages = triton.cdiv(max_context_len, 64)
    n = nseq * pages
    kb = torch.empty((n + 1, kh, 16, 64, 8), device=k.device, dtype=torch.bfloat16)
    vb = torch.empty((n + 1, kh, 8, 128, 8), device=k.device, dtype=torch.bfloat16)
    tb = torch.empty((nseq, pages), device=k.device, dtype=torch.int32)
    if not n:
        kb.zero_()
        vb.zero_()
    else:
        dequant_kernel[(nseq, pages, kh)](k, v, k.stride(0), k.stride(1), v.stride(0), v.stride(1), tables,
                                          tables.stride(0), used_k, cu_q, kb, vb, tb, pages, n, WIN=window, num_warps=4)
    return kb, vb, tb


# --- launch -----------------------------------------------------------------------------------------------------------

_COMMON = dict(num_warps=4, enable_tree_reduction=True)
_COMPILE = dict(_COMMON, enable_wmma_queuing=True, llvm_fn_attrs="amdgpu-sched-strategy=coexec")
_WINDOW_COMPILE = dict(_COMMON, llvm_fn_attrs="amdgpu-sched-strategy=coexec,amdgpu-hazard-tuple-reassign=true")


def launch(q, k, v, tables, out, cu_q, used_k, max_q, *, window=0, max_context_len=0):
    """``q`` must already be scaled by ``softmax_scale * log2(e)``. ``window`` counts keys including the row itself;
    0 is global attention."""
    kh = q.shape[1] // GROUP
    nseq = used_k.numel()
    window = 0 if window and max_context_len <= window else window
    if window:
        nblk = triton.cdiv(max_q, WINDOW_BM // GROUP)
        window_kernel[(kh, nseq * nblk)](q, k, v, tables, out, cu_q, used_k, k.shape[0], tables.stride(0), nblk, KH=kh,
                                         WIN=window, waves_per_eu=2, **_WINDOW_COMPILE)
        return out
    tok = FULL_BM // GROUP
    nblk = triton.cdiv(max_q, tok)
    items = nseq * nblk
    tail = 0
    # Reuse the split threshold. The extra prefetches and larger loop only paid off on long prefixes.
    long_prefix = max_context_len - max_q >= TAIL_MIN_PREFIX
    if nseq == 1 and long_prefix:
        # One sequence after a long cached prefix: the lightest query blocks of a partial last round split their keys
        # three ways. Without such a prefix the two extra launches cost more than the idle slots.
        slots = torch.cuda.get_device_properties(q.device).multi_processor_count
        if kh * items > slots:
            tail = min((kh * items % slots) // kh, items)
    if items > tail:
        full_kernel[(kh, items - tail)](q, k, v, tables, out, cu_q, used_k, k.shape[0], tables.stride(0), nblk, KH=kh,
                                        QOFF=tail, SLOTS=4 if long_prefix else 2, waves_per_eu=1, **_COMPILE)
    if tail:
        rows = max_q * q.shape[1]
        w_ws = torch.empty(TAIL_SPLITS * rows * D, device=q.device, dtype=torch.float32)
        l_ws = torch.empty(TAIL_SPLITS * rows, device=q.device, dtype=torch.float32)
        full_kernel[(kh, tail, TAIL_SPLITS)](q, k, v, tables, out, cu_q, used_k, k.shape[0], tables.stride(0), nblk,
                                             KH=kh, QOFF=0, NSPLIT=TAIL_SPLITS, SLOTS=4, W=w_ws, LSE=l_ws, WS_ROWS=rows,
                                             waves_per_eu=1, **_COMPILE)
        ncomb = tail * tok * q.shape[1]
        tail_combine_kernel[(triton.cdiv(ncomb, 64), )](w_ws, l_ws, out, rows, ncomb, SPLITS=TAIL_SPLITS, R=64,
                                                        num_warps=4)
    return out
