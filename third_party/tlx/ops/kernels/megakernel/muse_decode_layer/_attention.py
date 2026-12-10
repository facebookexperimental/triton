"""Attention stages of the ``muse_decode_layer`` kernel: q/k head norm, RoPE and FP8 KV-cache write, split-KV paged FP8
decode attention (register path and tcgen05 path), and the split merge with the output norm x gate."""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ...fused.qk_norm_rope_kv_cache.sm100 import _norm_rope_heads
from . import _sync as _S
from ._exchange import _sum_parts
from ._layout import HK, D, NQKV, QD, GATE_OFF, PAGE, TMAX


@triton.jit
def _head_inputs(POS, LOC, COS_SIN, t, ROPE: tl.constexpr):
    """RoPE cos / sin rows and the cache slot of row t (launch inputs: loadable before the qkvg waits)."""
    c = 0.0
    s = 0.0
    if ROPE:
        pos = tl.load(POS + t)
        row = COS_SIN + pos * D + tl.arange(0, D // 2)[None, None, :]
        c = tl.load(row)
        s = tl.load(row + D // 2)
    return c, s, tl.load(LOC + t)


@triton.jit
def _head_fused(QKVP, QKV, Q8, KC, VC, t, h, eps, ROPE: tl.constexpr, live, c, s, slot):
    """q heads [8h, 8h + 8) and KV head h of row t: the in-order sum of the 4 K-quarter partials of their qkv columns
    rounded to BF16 (also stored to QKV), RMSNorm (+ RoPE), FP8 q, FP8 K/V cache rows (the ``qk_norm_rope_kv_cache``
    math; the head norm is a pairwise tree, so the sums can stay in their registers' layout)."""
    c512 = tl.arange(0, 512)
    d = tl.arange(0, D)
    qb = _sum_parts(QKVP + t * NQKV + (h * 512 + c512)[None, :], TMAX * NQKV, 4).to(tl.bfloat16)
    kb = _sum_parts(QKVP + t * NQKV + (QD + h * D + d)[None, :], TMAX * NQKV, 4).to(tl.bfloat16)
    vb = _sum_parts(QKVP + t * NQKV + (QD + HK * D + h * D + d)[None, :], TMAX * NQKV, 4).to(tl.bfloat16)
    tl.store(QKV + t * NQKV + h * 512 + c512, qb, mask=live)
    tl.store(QKV + t * NQKV + QD + h * D + d, kb, mask=live)
    tl.store(QKV + t * NQKV + QD + HK * D + h * D + d, vb, mask=live)
    hq = tl.arange(0, 8)
    q = tl.reshape(qb.to(tl.float32), [1, 8, D])
    k = tl.reshape(kb.to(tl.float32), [1, 1, D])
    qo = _norm_rope_heads(q, c, s, eps, 1.0, 1, 8, D, ROPE, False, False)
    qo = tl.maximum(qo.to(tl.float32), -448.0).to(tl.float8e4nv)
    tl.store(Q8 + t * QD + (h * 8 + hq)[None, :, None] * D + d[None, None, :], qo, mask=live)
    ko = _norm_rope_heads(k, c, s, eps, 1.0, 1, 1, D, ROPE, False, False)
    tl.store(VC + slot * (HK * D) + h * D + d, vb.to(tl.float32).to(tl.float8e4nv), mask=live)
    tl.store(KC + slot * (HK * D) + h * D + tl.arange(0, 1)[None, :, None] * D + d[None, None, :],
             ko.to(tl.float32).to(tl.float8e4nv), mask=live)


@triton.jit
def _attn_pre(KC, VC, PT, pt_stride, SEQ, t, h, s, WIN: tl.constexpr, SPL: tl.constexpr, NPG: tl.constexpr):
    """The part of split ``s`` of (row t, KV head h) that does not depend on this launch's head stage: bounds, page
    ids and the first step's K/V gathers (issued before the head wait; the newest key's row is re-read by
    ``_attn_run`` after the wait)."""
    BLK: tl.constexpr = NPG * PAGE
    d = tl.arange(0, D)
    j = tl.arange(0, BLK)
    L = tl.load(SEQ + t)
    lo = 0
    if WIN > 0:
        lo = tl.maximum(L - WIN, 0)
    b_lo = lo // PAGE
    nb = (L + PAGE - 1) // PAGE - b_lo
    bps = (nb + SPL - 1) // SPL
    b0 = b_lo + s * bps
    b1 = tl.minimum(b0 + bps, b_lo + nb)
    pb = b0 + j // PAGE
    ok = pb < b1
    page = tl.load(PT + t * pt_stride + tl.minimum(pb, b1 - 1), mask=ok, other=0).to(tl.int64)
    kv_off = (page * PAGE + j % PAGE)[:, None] * (HK * D) + h * D + d[None, :]
    kn = tl.load(KC + kv_off, mask=ok[:, None], other=0.0)
    vn = tl.load(VC + kv_off, mask=ok[:, None], other=0.0)
    return L, lo, b0, b1, kv_off, kn, vn


@triton.jit
def _attn_run(Q8, KC, VC, PT, pt_stride, ACC, ML, t, h, s, qk_scale, L, lo, b0, b1, kv_off, kn, vn, SPL: tl.constexpr,
              NPG: tl.constexpr):
    """Split ``s`` of (row t, KV head h) after ``_attn_pre`` and the head wait: online base-2 softmax over steps of NPG
    pages, the next step's K/V gathered before the current step's math; unnormalized FP32 output and (max, sum) to
    scratch. First the newest key's K/V row (written by this launch's head stage) replaces its pre-wait read when it
    lies in the first step."""
    BLK: tl.constexpr = NPG * PAGE
    d = tl.arange(0, D)
    r = tl.arange(0, 16)
    j = tl.arange(0, BLK)
    new = ((b0 * PAGE + j) == L - 1) & (b0 + j // PAGE < b1)
    kn = tl.where(new[:, None], tl.load(KC + kv_off, mask=new[:, None], other=0.0), kn)
    vn = tl.where(new[:, None], tl.load(VC + kv_off, mask=new[:, None], other=0.0), vn)
    q = tl.load(Q8 + t * QD + (h * 8 + r)[:, None] * D + d[None, :], mask=r[:, None] < 8, other=0.0).to(tl.float16)
    m = tl.full([16], -1.0e30, tl.float32)
    l = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, D], tl.float32)
    for b in range(b0, b1, NPG):
        kt = kn.to(tl.float16)
        vt = vn.to(tl.float16)
        pbn = b + NPG + j // PAGE
        okn = pbn < b1
        page = tl.load(PT + t * pt_stride + tl.minimum(pbn, b1 - 1), mask=okn, other=0).to(tl.int64)
        kv_off = (page * PAGE + j % PAGE)[:, None] * (HK * D) + h * D + d[None, :]
        kn = tl.load(KC + kv_off, mask=okn[:, None], other=0.0)
        vn = tl.load(VC + kv_off, mask=okn[:, None], other=0.0)
        sc = tl.dot(q, tl.trans(kt)) * qk_scale
        key = b * PAGE + j
        sc = tl.where(((key >= lo) & (key < L) & (b + j // PAGE < b1))[None, :], sc, float("-inf"))
        m_new = tl.maximum(m, tl.max(sc, 1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(sc - m_new[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vt)
        m = m_new
    idx = (t * HK + h) * SPL + s
    tl.store(ACC + idx * (8 * D) + r[:, None] * D + d[None, :], acc, mask=r[:, None] < 8)
    tl.store(ML + idx * 16 + r, m, mask=r < 8)
    tl.store(ML + idx * 16 + 8 + r, l, mask=r < 8)


@triton.jit
def _tc_rows(PT, pt_stride, t, c0, k_end, TPS: tl.constexpr):
    """Row coordinates ([pages] dimension of the K / V descriptors) of the 2 TPS pages of the chunk at key c0; pages
    past k_end get an out-of-range page (TMA zero fill). All page ids are loaded before any copy."""
    rows = ()
    for i in tl.static_range(2 * TPS):
        p0 = c0 + i * PAGE
        page = tl.load(PT + t * pt_stride + p0 // PAGE, mask=p0 < k_end, other=0)
        rows = rows + (tl.where(p0 < k_end, page, 0x7FFFFFF), )
    return rows


@triton.jit
def _tc_copy(kd, vd, kvt, bar, rows, c0, newp, h, tb, st, PRE: tl.constexpr, TPS: tl.constexpr, NSTG: tl.constexpr):
    """TMA of the chunk's pages into the K tiles st TPS.. and the V tiles (NSTG + st) TPS.. of the ring region that
    starts at tile tb (tile j = ring tile (tb + j) % 16), page i -> half i % 2 of tile i // 2. PRE: only the pages
    before newp (not written by this launch); otherwise only the others."""
    for i in tl.static_range(2 * TPS):
        old = c0 + (i + 1) * PAGE <= newp
        if old == PRE:
            tk = (tb + st * TPS + i // 2) % 16
            tv = (tb + (NSTG + st) * TPS + i // 2) % 16
            tlx.async_descriptor_load(kd, tlx.local_slice(kvt[tk], [i % 2, 0, 0], [1, PAGE, D]), [rows[i], 0, h * D],
                                      bar)
            tlx.async_descriptor_load(vd, tlx.local_slice(kvt[tv], [i % 2, 0, 0], [1, PAGE, D]), [rows[i], 0, h * D],
                                      bar)


@triton.jit
def _attn_task_tc(Q8, KC, VC, kd, vd, kvt, qs, ps, s_t, o_t, tbar, mbar, PT, pt_stride, SEQ, ACC, ML, FLAGS, F_IDX, tag,
                  ERR, t, h, s, qk_scale, it, mit, tb, WIN: tl.constexpr, SPL: tl.constexpr, TPS: tl.constexpr,
                  NSTG: tl.constexpr, TMO: tl.constexpr):
    """Split s of (row t, KV head h) on tcgen05. Chunks of 128 TPS keys (TPS tiles of 128 keys; NSTG stages of K / V
    tiles in the weight ring region that starts at ring tile tb: K tiles first, then V). Every page goes out before the
    head wait; the newest key (written by this launch's head stage) is masked out of the MMA tiles and added in
    registers from its global K / V rows after the wait. Per chunk: S^T = K Q^T (M = 128 keys,
    N = 8) into TMEM, max over the chunk, P^T column 2j = hi = e4m3(256 p_j), 2j + 1 = lo = e4m3(256 p_j - hi) in
    SMEM (_tc_softmax), O^T = V^T P^T (N = 16), so o_j = O^T[:, 2j] + O^T[:, 2j + 1]; chunks combined online in
    registers. Same ACC / ML partials as _attn_task."""
    CH: tl.constexpr = TPS * 128
    L = tl.load(SEQ + t)
    lo = 0
    if WIN > 0:
        lo = tl.maximum(L - WIN, 0)
    b_lo = lo // PAGE
    nb = (L + PAGE - 1) // PAGE - b_lo
    bps = (nb + SPL - 1) // SPL
    b0 = b_lo + s * bps
    b1 = tl.minimum(b0 + bps, b_lo + nb)
    k_end = tl.minimum(b1 * PAGE, L)
    k_beg = tl.maximum(b0 * PAGE, lo)
    nch = tl.maximum(tl.cdiv(k_end - b0 * PAGE, CH), 0)
    has_new = (k_end == L) & (L - 1 >= k_beg)
    k_mma = tl.where(has_new, L - 1, k_end)
    newp = 1 << 30
    rows0 = _tc_rows(PT, pt_stride, t, b0 * PAGE, k_end, TPS)
    if NSTG > 1:
        rows1 = _tc_rows(PT, pt_stride, t, b0 * PAGE + CH, k_end, TPS)
    st0 = it % NSTG
    if nch > 0:
        tlx.barrier_expect_bytes(tbar[st0], 2 * CH * D)
        _tc_copy(kd, vd, kvt, tbar[st0], rows0, b0 * PAGE, newp, h, tb, st0, True, TPS, NSTG)
    if NSTG > 1:
        st1 = (it + 1) % NSTG
        if nch > 1:
            tlx.barrier_expect_bytes(tbar[st1], 2 * CH * D)
            _tc_copy(kd, vd, kvt, tbar[st1], rows1, b0 * PAGE + CH, newp, h, tb, st1, True, TPS, NSTG)
    d = tl.arange(0, D)
    r8 = tl.arange(0, 8)
    nslot = tl.load(PT + t * pt_stride + (L - 1) // PAGE).to(tl.int64) * PAGE + (L - 1) % PAGE
    _S.wait1(FLAGS, F_IDX, tag, ERR, TMO)
    q8 = tl.load(Q8 + t * QD + (h * 8 + r8)[:, None] * D + d[None, :])
    kn = tl.load(KC + nslot * (HK * D) + h * D + d, mask=has_new, other=0.0).to(tl.float32)
    vn = tl.load(VC + nslot * (HK * D) + h * D + d, mask=has_new, other=0.0).to(tl.float32)
    tlx.local_store(qs[0], q8)
    tlx.fence_async_shared()
    m = tl.full([8], -1.0e30, tl.float32)
    l = tl.zeros([8], tl.float32)
    o = tl.zeros([D, 8], tl.float32)
    for c in range(nch):
        st = (it + c) % NSTG
        c0 = b0 * PAGE + c * CH
        if NSTG > 1:
            # The page ids of the chunk this stage takes next, loaded before this chunk's math.
            rows = _tc_rows(PT, pt_stride, t, c0 + NSTG * CH, k_end, TPS)
        tlx.barrier_wait(tbar[st], ((it + c) // NSTG) & 1)
        for i in tl.static_range(TPS):
            tlx.async_dot(tlx.local_reshape(kvt[(tb + st * TPS + i) % 16], [128, D]), tlx.local_trans(qs[0]), s_t[i],
                          use_acc=False, force_async=True)
        tlx.tcgen05_commit(mbar[0])
        tlx.barrier_wait(mbar[0], mit & 1)
        mit += 1
        m_new, lc = _tc_softmax(s_t, ps, m, c0, k_beg, k_mma, qk_scale, TPS)
        alpha = tl.exp2(m - m_new)
        for i in tl.static_range(TPS):
            tlx.async_dot(tlx.local_trans(tlx.local_reshape(kvt[(tb + (NSTG + st) * TPS + i) % 16], [128, D])), ps[i],
                          o_t[0], use_acc=i > 0, force_async=True)
        tlx.tcgen05_commit(mbar[0])
        tlx.barrier_wait(mbar[0], mit & 1)
        mit += 1
        if c + NSTG < nch:
            if NSTG == 1:
                rows = _tc_rows(PT, pt_stride, t, c0 + NSTG * CH, k_end, TPS)
            tlx.barrier_expect_bytes(tbar[st], 2 * CH * D)
            _tc_copy(kd, vd, kvt, tbar[st], rows, c0 + NSTG * CH, 0, h, tb, st, False, TPS, NSTG)
        oa, ob = tl.split(tl.reshape(tlx.local_load(o_t[0]), [D, 8, 2]))
        o = o * alpha[None, :] + (oa + ob)
        l = l * alpha + lc
        m = m_new
    if has_new:
        # The newest key in FP32 (o and l carry the factor 256 of the P terms).
        sn = tl.sum(q8.to(tl.float32) * kn[None, :], 1) * qk_scale
        m_new = tl.maximum(m, sn)
        alpha = tl.exp2(m - m_new)
        pn = tl.exp2(sn - m_new) * 256.0
        o = o * alpha[None, :] + vn[:, None] * pn[None, :]
        l = l * alpha + pn
        m = m_new
    idx = (t * HK + h) * SPL + s
    tl.store(ACC + idx * (8 * D) + r8[None, :] * D + d[:, None], o * (1.0 / 256.0))
    tl.store(ML + idx * 16 + r8, m)
    tl.store(ML + idx * 16 + 8 + r8, l * (1.0 / 256.0))
    return it + nch, mit


@triton.jit
def _tc_softmax(s_t, ps, m, c0, k_beg, k_end, qk_scale, TPS: tl.constexpr):
    """Single-pass softmax of one chunk's S^T tiles s_t[0..TPS) ([128 keys, 8 q heads]) into P^T tiles ps[0..TPS)
    ([128 keys, 16]): column 2j = hi = e4m3(256 p_j), column 2j + 1 = lo = e4m3(256 p_j - hi), so one N = 16 MMA
    against V^T gives both terms. The max and the sums are taken elementwise over the tiles first (one cross-warp
    reduction each per chunk). Returns (new running max, sums of hi + lo per q head)."""
    kk = tl.arange(0, 128)
    mxe = tl.full([128, 8], -1.0e30, tl.float32)
    scs = ()
    for i in tl.static_range(TPS):
        key = c0 + i * 128 + kk
        ok = (key >= k_beg) & (key < k_end)
        sc = tl.where(ok[:, None], tlx.local_load(s_t[i]) * qk_scale, float("-inf"))
        mxe = tl.maximum(mxe, sc)
        scs = scs + (sc, )
    m_new = tl.maximum(m, tl.max(mxe, 0))
    pse = tl.zeros([128, 8], tl.float32)
    for i in tl.static_range(TPS):
        p = tl.exp2(scs[i] - m_new[None, :]) * 256.0
        ph = p.to(tl.float8e4nv)
        pl = (p - ph.to(tl.float32)).to(tl.float8e4nv)
        tlx.local_store(ps[i], tl.reshape(tl.join(ph, pl), [128, 16]))
        pse += ph.to(tl.float32) + pl.to(tl.float32)
    tlx.fence_async_shared()
    return m_new, tl.sum(pse, 0)


@triton.jit
def _merge_task(ACC, ML, QKVP, QKV, Y, ATT_O, t, h, eps, live=True, SPL: tl.constexpr = 32):
    """Merge row t, KV head h's splits; per-head RMSNorm x sigmoid(gate) -> z. The gate is the in-order sum of its 4
    K-quarter partials rounded to BF16 (the caller has waited for the gate tiles; also stored to QKV)."""
    sp = tl.arange(0, SPL)
    r = tl.arange(0, 8)
    d = tl.arange(0, D)
    idx = (t * HK + h) * SPL + sp
    m = tl.load(ML + idx[:, None] * 16 + r[None, :])
    mm = tl.max(m, 0)
    # Split by split in a fixed order with the [8, 64] accumulator in registers (no cross-warp reduction over the
    # split axis; all split loads independent).
    i0 = (t * HK + h) * SPL
    lsum = tl.zeros([8], tl.float32)
    o = tl.zeros([8, D], tl.float32)
    for k in tl.static_range(SPL):
        wk = tl.exp2(tl.load(ML + (i0 + k) * 16 + r) - mm)
        lsum += wk * tl.load(ML + (i0 + k) * 16 + 8 + r)
        o += tl.load(ACC + (i0 + k) * (8 * D) + r[:, None] * D + d[None, :]) * wk[:, None]
    o = o / lsum[:, None]
    ob = o.to(tl.bfloat16)
    col = (h * 8 + r)[:, None] * D + d[None, :]
    tl.store(ATT_O + t * QD + col, ob, mask=live)
    x = ob.to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, 1) / D + eps)
    gp = QKVP + t * NQKV + GATE_OFF + col
    ga = tl.load(gp)
    for part in tl.static_range(1, 4):
        ga += tl.load(gp + part * (TMAX * NQKV))
    gb = ga.to(tl.bfloat16)
    tl.store(QKV + t * NQKV + GATE_OFF + col, gb, mask=live)
    g = gb.to(tl.float32)
    tl.store(Y + t * QD + col, (x * rstd[:, None] * tl.sigmoid(g)).to(tl.bfloat16), mask=live)
