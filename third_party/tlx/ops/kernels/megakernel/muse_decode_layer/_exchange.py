"""Cross-rank exchanges of the ``muse_decode_layer`` kernel (one-shot pushes into the peers' planes, Lamport receives
that re-zero what they read) and the boundary sums of squares exchanged between the CTAs of a row."""

import triton
import triton.language as tl

from . import _sync as _S
from ._layout import H, USL, TMAX, X4W, X4S_OFF, CB, TREE


@triton.jit
def _unp_push(UNPP, SMID, POSTW2, A2, B2, PEERS, rank, tile, phase, X4OFF, T: tl.constexpr, W: tl.constexpr,
              LOOP: tl.constexpr, skip=-1):
    """The K-part sum of unpooler tile ``tile`` (this rank's columns rank * USL + tile * 128 ..) for every row, its
    X4 words, and the FFN boundary's four partial sums over its columns (sum x^2, sum (a s)^2, sum (a s)(b x),
    sum (b x)^2 with x = bf16(branch * post-FFN norm weight)), one copy per receiving chunk, pushed to every rank
    (except ``skip``, see ``_push``)."""
    tr = tl.arange(0, 16)
    c128 = tl.arange(0, 128)
    rm = tr[:, None] < T
    pp = UNPP + tr[:, None] * USL + tile * 128 + c128[None, :]
    ps = tl.load(pp, mask=rm, other=0.0)
    for p in tl.static_range(1, 8):
        ps += tl.load(pp + p * (TMAX * USL), mask=rm, other=0.0)
    ub = ps.to(tl.bfloat16)
    off4 = X4OFF + ((phase * W + rank) * TMAX + tr[:, None]) * X4W + tile * 64 + tl.arange(0, 64)[None, :]
    _push(PEERS, off4, _bf16_words(ub), rm, rank, TMAX * X4W, W, LOOP, True, skip)
    col = rank * USL + tile * 128 + c128
    x = (ub.to(tl.float32) * tl.load(POSTW2 + col).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
    as_ = tl.load(A2 + col)[None, :] * tl.load(SMID + tr[:, None] * H + col[None, :], mask=rm, other=0.0)
    bx = tl.load(B2 + col)[None, :] * x
    s0 = tl.sum(x * x, 1, reduction_ordering=TREE)
    s1 = tl.sum(as_ * as_, 1, reduction_ordering=TREE)
    s2 = tl.sum(as_ * bx, 1, reduction_ordering=TREE)
    s3 = tl.sum(bx * bx, 1, reduction_ordering=TREE)
    j4 = tl.arange(0, 4)[None, :]
    sv = tl.where(j4 == 0, s0[:, None], tl.where(j4 == 1, s1[:, None], tl.where(j4 == 2, s2[:, None], s3[:, None])))
    sw = sv.to(tl.int32, bitcast=True)
    sw = tl.where(sw == 0, -(1 << 31), sw)  # +0.0 -> -0.0: a zero word means "not arrived"
    # [16 rows, CB chunks, 4]: the same four sums for each of the row's receiving chunks.
    cbi = tl.arange(0, CB)
    sw3 = tl.broadcast_to(tl.reshape(sw, [16, 1, 4]), [16, CB, 4])
    off5 = (X4S_OFF + (((phase * W + rank) * TMAX + tr[:, None, None]) * CB + cbi[None, :, None]) * 64 + tile * 4 +
            tl.arange(0, 4)[None, None, :])
    _push(PEERS, off5, sw3, tr[:, None, None] < T, rank, TMAX * CB * 64, W, LOOP, True, skip)


@triton.jit
def _ss4_total(SSW, kind, t, c, p0, p1, p2, p3, tag, ERR, TMO: tl.constexpr, DROP: tl.constexpr = False, rank=0):
    """One exchange of four per-chunk partial sums between row t's CB chunks through value + tag words (one 64-bit
    word per sum: no flag and no fence); returns their balanced-tree totals over the chunks. ``DROP`` (test hook): on
    rank 0, chunk 0 of row 0 does not write its words."""
    base = 4 * TMAX * CB + ((kind * TMAX + t) * CB) * 4
    j = tl.arange(0, 4)
    vals = tl.where(j == 0, p0, tl.where(j == 1, p1, tl.where(j == 2, p2, p3)))
    offs = base + tl.arange(0, CB)[:, None] * 4 + j[None, :]
    # 64-bit atomics: a plain int64 tensor access may be split into 32-bit lanes, so a reader could see this launch's
    # tag with a stale value.
    word = (tag.to(tl.int64) << 32) | (vals.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF)
    if DROP:
        tl.atomic_xchg(SSW + base + c * 4 + j, word, mask=(j >= 0) & ((t + c + rank) > 0), sem="relaxed", scope="gpu")
    else:
        tl.atomic_xchg(SSW + base + c * 4 + j, word, sem="relaxed", scope="gpu")
    w = tl.atomic_add(SSW + offs, 0, sem="relaxed", scope="gpu")
    miss = tl.sum(tl.sum(((w >> 32).to(tl.int32) != tag).to(tl.int32), 1), 0)
    n = 0
    stop = 0
    t0 = _S.start()
    while (miss > 0) & (stop == 0):
        w = tl.atomic_add(SSW + offs, 0, sem="relaxed", scope="gpu")
        miss = tl.sum(tl.sum(((w >> 32).to(tl.int32) != tag).to(tl.int32), 1), 0)
        n += 1
        if (n % _S.CHECK_POLLS) == 0:
            stop = _S.check(ERR, t0, TMO)
    if miss > 0:
        tl.atomic_or(ERR, _S.ERR_SS, sem="relaxed", scope="sys")
    parts = (w & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    tot = tl.sum(parts, 0, reduction_ordering=TREE)
    return (tl.sum(tl.where(j == 0, tot, 0.0), 0), tl.sum(tl.where(j == 1, tot, 0.0),
                                                          0), tl.sum(tl.where(j == 2, tot, 0.0),
                                                                     0), tl.sum(tl.where(j == 3, tot, 0.0), 0))


@triton.jit
def _norm2_one_exchange(x, s, a, b, SSW, kind, t, c, post_eps, pre_eps, tag, ERR, ta_pre, TMO: tl.constexpr,
                        DROP: tl.constexpr = False, rank=0):
    """The boundary's two norms with ONE sum-of-squares exchange: r1 = rsqrt(sum x^2 / H + post_eps),
    new = a s + b bf16(x r1); sum new^2 is expanded as sum (a s)^2 + 2 r1 sum (a s)(b x) + r1^2 sum (b x)^2 from the
    chunks' partial sums. This equals sum new^2 up to the BF16 rounding of x r1, so r2 is within tolerance of, not
    bitwise equal to, a second exchange of sum new^2 (clamped at 0 against cancellation). ``ta_pre``: this chunk's
    sum (a s)^2, which needs no x and is computed before the input wait. ``DROP``: see ``_ss4_total``. Returns (new,
    r2)."""
    as_ = a * s
    bx = b * x
    # The three x-dependent sums stay separate reductions (one [N, 4] INNER_TREE reduction of them is not bitwise
    # equal).
    t0, ta, tb, tc = _ss4_total(SSW, kind, t, c, tl.sum(x * x, 0, reduction_ordering=TREE), ta_pre,
                                tl.sum(as_ * bx, 0, reduction_ordering=TREE),
                                tl.sum(bx * bx, 0, reduction_ordering=TREE), tag, ERR, TMO, DROP, rank)
    r1 = tl.rsqrt(t0 / H + post_eps)
    new = a * s + b * (x * r1).to(tl.bfloat16).to(tl.float32)
    s2 = tl.maximum(ta + 2.0 * r1 * tb + r1 * r1 * tc, 0.0)
    return new, tl.rsqrt(s2 / H + pre_eps)


@triton.jit
def _peer(PEERS, p):
    return tl.load(PEERS + p).to(tl.pointer_type(tl.int32))


@triton.jit
def _bf16_words(v):
    """BF16 ``[..., 2n]`` -> int32 ``[..., n]`` words (element 2i in the low half), +0 pairs as the -0 marker."""
    lo, hi = tl.split(tl.reshape(v, v.shape[:-1] + [v.shape[-1] // 2, 2]))
    w = (lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF) | (hi.to(tl.int16, bitcast=True).to(tl.int32) << 16)
    return tl.where(w == 0, 0x8000, w)


@triton.jit
def _push(PEERS, off, words, mask, rank, src_stride, W: tl.constexpr, LOOP: tl.constexpr, live=True, skip=-1):
    """Store ``words`` at word offset ``off`` (same shape) of every rank's plane, except rank ``skip`` (fault
    injection in tests). ``LOOP`` (one-GPU test): store them into every source slot of this rank's own plane instead
    (``src_stride`` words apart), except slot ``skip``."""
    if LOOP:
        own = _peer(PEERS, 0)
        for p in tl.static_range(W):
            tl.store(own + off + (p - rank) * src_stride, words, mask=mask & live & (p != skip))
    else:
        for p in tl.static_range(W):
            tl.store(_peer(PEERS, p) + off, words, mask=mask & live & (p != skip))


@triton.jit
def _missing(v):
    return tl.sum(tl.sum(tl.where(v == 0, 1, 0), 1), 0)


@triton.jit
def _recv(PEERS, ERR, rank, base, RW: tl.constexpr, W: tl.constexpr, LOOP: tl.constexpr, TMO: tl.constexpr, live=True,
          SRW: tl.constexpr = 0):
    """Wait for all W sources' rows ``[W, RW]`` at word offset ``base`` (source stride ``TMAX * RW``) of this rank's
    plane, return them and write the empty marker back. Block-uniform wait with a deadline (``_sync``)."""
    OWN = _peer(PEERS, rank * (1 - LOOP))
    STRIDE: tl.constexpr = TMAX * (SRW if SRW > 0 else RW)
    offs = base + tl.arange(0, W)[:, None] * STRIDE + tl.arange(0, RW)[None, :]
    v = tl.load(OWN + offs, volatile=True)
    miss = tl.where(live, _missing(v), 0)
    polls = 0
    stop = 0
    t0 = _S.start()
    while (miss > 0) & (stop == 0):
        v = tl.load(OWN + offs, volatile=True)
        miss = _missing(v)
        polls += 1
        if (polls % _S.CHECK_POLLS) == 0:
            stop = _S.check(ERR, t0, TMO)
    if miss > 0:
        _S.fail_all(PEERS, ERR, _S.ERR_RECV)
    tl.store(OWN + offs, tl.zeros([W, RW], tl.int32), mask=live)
    return v


@triton.jit
def _gather_rows(v, W: tl.constexpr, RW: tl.constexpr):
    """The W sources' BF16 pairs side by side: ``[W * 2 * RW]`` BF16 (source p at ``[2 RW p, 2 RW (p + 1))``)."""
    lo = (v << 16).to(tl.float32, bitcast=True).to(tl.bfloat16)
    hi = (v & -65536).to(tl.float32, bitcast=True).to(tl.bfloat16)
    return tl.reshape(tl.join(lo, hi), [W * 2 * RW])


@triton.jit
def _sum_parts(ptr, stride, NP: tl.constexpr):
    """Sum over NP partials ``ptr + p * stride`` (``ptr`` [1, N]), in order: one [1, N] load per partial, so the adds
    stay within each thread (no cross-warp reduction over a [NP, N] tile)."""
    acc = tl.sum(tl.load(ptr), 0)
    # Unrolled: the NP partial loads are issued together.
    for p in tl.static_range(1, NP):
        acc += tl.sum(tl.load(ptr + p * stride), 0)
    return acc
