"""Per-row stages of the ``muse_decode_layer`` kernel: sigmoid + bias top-8 routing and the pre-expert RMSNorm +
per-token NVFP4 quantization of the pooled row, with SGLang's ``muse_spark_norm_fp4_quant_kernel`` thread layout and
reduction order (one thread per 16-element scale block)."""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ._layout import TOPK


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _route_sigmoid(x):
    """SGLang's routing sigmoid: ``rcp.approx.ftz(1 + ex2.approx.ftz(-x log2 e))``."""
    return tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 $0, t; }", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _e4m3(x):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 p; cvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, $1; cvt.u32.u16 $0, p; and.b32 $0, $0, 255; }",
        "=r,f", [x], dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def _output_scale(sf, encode):
    """``rcp.approx(f32(sf) * rcp.approx(encode))``, 0 where the E4M3 ``sf`` is 0."""
    return tl.inline_asm_elementwise(
        "{ .reg .pred z; .reg .b16 p, lo, hi; .reg .b32 h2; .reg .f32 s, r, m;"
        " cvt.u16.u32 p, $1; cvt.rn.f16x2.e4m3x2 h2, p; mov.b32 {lo, hi}, h2; cvt.f32.f16 s, lo;"
        " rcp.approx.ftz.f32 r, $2; mul.rn.f32 m, s, r; rcp.approx.ftz.f32 r, m;"
        " setp.eq.f32 z, s, 0f00000000; selp.f32 $0, 0f00000000, r, z; }", "=f,r,f", [sf, encode], dtype=tl.float32,
        is_pure=True, pack=1)


@triton.jit
def _topk_row(LOGITS, BIAS, RID, RW, t, mult, eps, live=True):
    """SGLang's routing of one row: sigmoid scores, selection by sigmoid + bias (lowest expert among ties),
    weights = score / (sum of picked scores + eps), stored rounded to BF16 (the packed routing's weights)."""
    TAKEN: tl.constexpr = -(1 << 31)
    # Every warp holds the whole row (8 experts per lane, warps replicated), so each pick's reductions stay in one
    # warp (shuffles, no shared memory), as in the moe_routing kernel.
    L: tl.constexpr = tlx.layout(shape=((32, 8), (4, 2)), stride=((4, 0), (1, 128)))
    e = tlx.require_layout(tl.arange(0, 256), L)
    logits = tlx.require_layout(tl.load(tlx.require_layout(LOGITS + t * 256 + e, L)), L)
    scores = _route_sigmoid(logits * mult)
    biased = scores + tlx.require_layout(tl.load(tlx.require_layout(BIAS + e, L)), L)
    bits = biased.to(tl.int32, bitcast=True)
    # Order-preserving int keys. NaN ranks above every number (as torch.topk orders it) and TAKEN below every key, so
    # the 8 picks are always distinct experts; a NaN score reaches the routing weights (NaN-propagating pick).
    key = tl.where(biased == biased, bits ^ ((bits >> 31) & 0x7FFFFFFF), 0x7FFFFFFF)
    slot = tl.arange(0, 8)
    ids = tl.full([8], -1, tl.int32)
    picked = tl.zeros([8], tl.float32)
    score_sum = 0.0
    for k in range(TOPK):
        best = tl.max(key, 0)
        idx = tl.min(tl.where(key == best, e, 256), 0)
        pick = tl.max(tl.where(e == idx, scores, -1.0), 0, propagate_nan=tl.PropagateNan.ALL)
        score_sum += pick
        ids = tl.where(slot == k, idx, ids)
        picked = tl.where(slot == k, pick, picked)
        key = tl.where(e == idx, TAKEN, key)
    w = picked * (1.0 / (score_sum + eps))
    tl.store(RID + t * 8 + slot, ids, mask=live)
    tl.store(RW + t * 8 + slot, w.to(tl.bfloat16).to(tl.float32), mask=live)


@triton.jit
def _q_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7):
    """Eight E2M1 codes in one word, the first in the low nibble."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 b0, b1, b2, b3; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;"
        " cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;"
        " mov.b32 $0, {b0, b1, b2, b3}; }", "=r,f,f,f,f,f,f,f,f", [v0, v1, v2, v3, v4, v5, v6, v7], dtype=tl.uint32,
        is_pure=True, pack=1)


@triton.jit
def _q_halves(x, R: tl.constexpr, N: tl.constexpr):
    """Even and odd columns of an [R, N] tensor whose rows sit in one thread each."""
    return tl.split(tl.reshape(x, [R, N // 2, 2]))


@triton.jit
def _q_columns8(x, R: tl.constexpr):
    """The eight [R] columns of an [R, 8] tensor, in order."""
    e, o = _q_halves(x, R, 8)
    c0, c4 = tl.split(_q_halves(e, R, 4)[0])
    c2, c6 = tl.split(_q_halves(e, R, 4)[1])
    c1, c5 = tl.split(_q_halves(o, R, 4)[0])
    c3, c7 = tl.split(_q_halves(o, R, 4)[1])
    return c0, c1, c2, c3, c4, c5, c6, c7


@triton.jit
def _q_load_block_columns(ptr, offs, L: tl.constexpr, ALIGN32: tl.constexpr, R: tl.constexpr):
    """The 16 BF16 columns (as FP32) of [R, 16] blocks read as [R, 8] words, one 256-bit load per thread."""
    p = ptr + offs
    if ALIGN32:
        p = tl.multiple_of(p, [32, 32])
    u = tlx.require_layout(tl.load(tlx.require_layout(p, L)), L)
    lo = (u << 16).to(tl.float32, bitcast=True)
    hi = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
    e0, e1, e2, e3, e4, e5, e6, e7 = _q_columns8(lo, R)
    o0, o1, o2, o3, o4, o5, o6, o7 = _q_columns8(hi, R)
    return e0, o0, e1, o1, e2, o2, e3, o3, e4, o4, e5, o5, e6, o6, e7, o7


@triton.jit
def _q_normed(c, rstd, w):
    return ((c * rstd) * w).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _q_max16(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15):
    m0 = tl.maximum(tl.maximum(tl.abs(a0), tl.abs(a1)), tl.maximum(tl.abs(a2), tl.abs(a3)))
    m1 = tl.maximum(tl.maximum(tl.abs(a4), tl.abs(a5)), tl.maximum(tl.abs(a6), tl.abs(a7)))
    m2 = tl.maximum(tl.maximum(tl.abs(a8), tl.abs(a9)), tl.maximum(tl.abs(a10), tl.abs(a11)))
    m3 = tl.maximum(tl.maximum(tl.abs(a12), tl.abs(a13)), tl.maximum(tl.abs(a14), tl.abs(a15)))
    return tl.maximum(tl.maximum(m0, m1), tl.maximum(m2, m3))


@triton.jit
def _q_warp_partials(v, R: tl.constexpr, MAX: tl.constexpr):
    """[NW] sums (XOR butterfly 16, 8, 4, 2, 1) or maxima of the 32 lanes of each warp of an [R] tensor."""
    w = tl.reshape(v, [R // 32, 32])
    return tl.max(w, 1) if MAX else tl.sum(w, 1)


@triton.jit
def _q_cta_reduce(v, buf, R: tl.constexpr, MAX: tl.constexpr):
    """Sum or maximum of an [R] tensor over the CTA, with one barrier: the warps store their partials and every
    thread reads all eight and combines them as the SGLang kernel's second butterfly does,
    ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7))."""
    NW: tl.constexpr = R // 32
    tl.static_assert(NW == 8)
    tlx.local_store(buf, _q_warp_partials(v, R, MAX))
    ALL: tl.constexpr = tlx.layout(shape=((32, NW), (NW, )), stride=((0, 0), (1, )))
    p = tlx.local_load(buf, layout=ALL)
    if MAX:
        return tl.max(p, 0)
    lo, hi = tl.split(tl.trans(tl.reshape(p, [2, 4])))  # [w0..w3], [w4..w7]
    a, b = tl.split(tl.trans(tl.reshape(lo + hi, [2, 2])))  # [w0+w4, w1+w5], [w2+w6, w3+w7]
    return tl.sum(a + b, 0)


@triton.jit
def _quant_w_cols(W):
    """The pre-expert norm weight as the 16 block columns of ``_quant_row_fast`` (loadable before the X2 wait)."""
    R: tl.constexpr = 4096 // 16
    NW: tl.constexpr = R // 32
    L: tl.constexpr = tlx.layout(shape=((32, NW), (8, )), stride=((8, 256), (1, )))
    blk = tl.arange(0, R)
    offs = tlx.require_layout(blk[:, None] * 8 + tl.arange(0, 8)[None, :], L)
    return _q_load_block_columns(W.to(tl.pointer_type(tl.uint32), bitcast=True), offs, L, False, R)


@triton.jit
def _quant_row_fast(X, W, FP4, SF, PTS, t, eps, live=True, XW=None, WC=None):
    """Pre-expert RMSNorm + per-token NVFP4 quantization of BF16 row t (H = 4096): the ``rmsnorm_nvfp4_quant``
    sm100 kernel body (thread t of the 8-warp CTA holds scale block t; SGLang's reduction order), linear scales."""
    HQ4: tl.constexpr = 4096
    R: tl.constexpr = HQ4 // 16
    NW: tl.constexpr = R // 32
    L: tl.constexpr = tlx.layout(shape=((32, NW), (8, )), stride=((8, 256), (1, )))
    LS: tl.constexpr = tlx.layout(shape=((32, NW), (2, )), stride=((2, 64), (1, )))
    blk = tl.arange(0, R)
    offs = tlx.require_layout(blk[:, None] * 8 + tl.arange(0, 8)[None, :], L)
    X32 = X.to(tl.pointer_type(tl.uint32), bitcast=True)
    sum_buf = tlx.local_alloc((NW, ), tl.float32, 1)
    max_buf = tlx.local_alloc((NW, ), tl.float32, 1)
    if WC is None:
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15 = _q_load_block_columns(
            W.to(tl.pointer_type(tl.uint32), bitcast=True), offs, L, False, R)
    else:
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15 = WC
    if XW is None:
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15 = _q_load_block_columns(
            X32 + t * (HQ4 // 2), offs, L, False, R)
    else:
        # The row's BF16 pairs already in registers (the gathered X2 words, row-major = the row's word order).
        u = tlx.require_layout(tl.reshape(XW, [R, 8]).to(tl.uint32, bitcast=True), L)
        lo = (u << 16).to(tl.float32, bitcast=True)
        hi = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
        e0, e1, e2, e3, e4, e5, e6, e7 = _q_columns8(lo, R)
        o0, o1, o2, o3, o4, o5, o6, o7 = _q_columns8(hi, R)
        c0, c1, c2, c3, c4, c5, c6, c7 = e0, o0, e1, o1, e2, o2, e3, o3
        c8, c9, c10, c11, c12, c13, c14, c15 = e4, o4, e5, o5, e6, o6, e7, o7
    s = c0 * c0
    s = tl.fma(c1, c1, s)
    s = tl.fma(c2, c2, s)
    s = tl.fma(c3, c3, s)
    s = tl.fma(c4, c4, s)
    s = tl.fma(c5, c5, s)
    s = tl.fma(c6, c6, s)
    s = tl.fma(c7, c7, s)
    s = tl.fma(c8, c8, s)
    s = tl.fma(c9, c9, s)
    s = tl.fma(c10, c10, s)
    s = tl.fma(c11, c11, s)
    s = tl.fma(c12, c12, s)
    s = tl.fma(c13, c13, s)
    s = tl.fma(c14, c14, s)
    s = tl.fma(c15, c15, s)
    rstd = tl.rsqrt(_q_cta_reduce(s, tlx.local_view(sum_buf, 0), R, False) / HQ4 + eps)
    v0 = _q_normed(c0, rstd, w0)
    v1 = _q_normed(c1, rstd, w1)
    v2 = _q_normed(c2, rstd, w2)
    v3 = _q_normed(c3, rstd, w3)
    v4 = _q_normed(c4, rstd, w4)
    v5 = _q_normed(c5, rstd, w5)
    v6 = _q_normed(c6, rstd, w6)
    v7 = _q_normed(c7, rstd, w7)
    v8 = _q_normed(c8, rstd, w8)
    v9 = _q_normed(c9, rstd, w9)
    v10 = _q_normed(c10, rstd, w10)
    v11 = _q_normed(c11, rstd, w11)
    v12 = _q_normed(c12, rstd, w12)
    v13 = _q_normed(c13, rstd, w13)
    v14 = _q_normed(c14, rstd, w14)
    v15 = _q_normed(c15, rstd, w15)
    block_max = _q_max16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    amax = _q_cta_reduce(block_max, tlx.local_view(max_buf, 0), R, True)
    nonzero = amax != 0.0
    pts = tl.where(nonzero, amax * (1.0 / (448.0 * 6.0)), 0.0)
    encode = tl.where(nonzero, _rcp(pts), 3.4028234663852886e38)
    tl.store(PTS + t, pts, mask=live)
    sf = _e4m3(encode * (block_max * _rcp(6.0)))
    osc = _output_scale(sf, encode)
    lo = _q_e2m1x8(v0 * osc, v1 * osc, v2 * osc, v3 * osc, v4 * osc, v5 * osc, v6 * osc, v7 * osc)
    hi = _q_e2m1x8(v8 * osc, v9 * osc, v10 * osc, v11 * osc, v12 * osc, v13 * osc, v14 * osc, v15 * osc)
    FP4_32 = FP4.to(tl.pointer_type(tl.uint32), bitcast=True) + t * (HQ4 // 8)
    soffs = tlx.require_layout(blk[:, None] * 2 + tl.arange(0, 2)[None, :], LS)
    tl.store(tlx.require_layout(FP4_32 + soffs, LS), tlx.require_layout(tl.join(lo, hi), LS), mask=live)
    tl.store(SF + t * R + blk, sf.to(tl.uint8), mask=live)
