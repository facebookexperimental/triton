"""The per-token mode of ``rmsnorm_nvfp4_quantize`` on sm100: RMSNorm of a BF16 row followed by its per-token NVFP4
quantization.

The result is bitwise equal to SGLang's ``fused_norm_fp4_quant`` (JIT kernel, per-token mode, linear scales),
which reproduces FlashInfer's ``nvfp4_quantize(per_token_activation=True, sfLayout=layout_linear)``:

- ``normed = bf16((x * rstd) * weight)`` with ``rstd = rsqrt(sum(x * x) / H + eps)``;
- ``per_token_scale = amax(|normed|) * global_scale_inv`` (0 for an all-zero row) and
  ``encode = rcp.approx(per_token_scale)`` (FLT_MAX for an all-zero row);
- per 16 elements an E4M3 scale ``sf = e4m3_rn_satfinite(encode * (block_max * rcp.approx(6)))`` and E2M1 codes of
  ``normed * rcp.approx(f32(sf) * rcp.approx(encode))`` (0 where ``sf`` is 0), round to nearest even, saturating,
  low nibble first.

One CTA of H / 16 threads takes a row and each thread one 16-element scale block, as in the SGLang kernel; a thread
reads its block as eight 32-bit words in one 256-bit load (a 16-bit layout would be re-laid out through shared
memory for coalescing). The row sum is taken in the SGLang kernel's order: each thread chains ``fma(x, x, s)`` over its
16 elements, the warps sum their lanes with the XOR butterfly (16, 8, 4, 2, 1), and every thread combines the eight
warp partials as ``((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7))``. Each of the two CTA reductions (sum, max)
costs one barrier. The kernel is compiled without floating-point contraction.

With ``pdl`` the call is a programmatic dependent launch: it loads the norm weight, waits for the previous kernel in
the stream, and lets the next kernel launch before it reads its row. The weight must therefore not be written by the
previous kernel, and the next kernel must wait (``griddepcontrol.wait``) before it reads or writes the outputs or
writes ``x``. Without a weight the kernel multiplies by 1.0 and launches nothing else.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

BLOCK = 16
# 1 / (fp8_e4m3_max * fp4_e2m1_max): the global scale of a per-token NVFP4 activation.
PER_TOKEN_SCALE_INV = 1.0 / (448.0 * 6.0)


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _e4m3(x):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 p; cvt.rn.satfinite.e4m3x2.f32 p, 0f00000000, $1; cvt.u32.u16 $0, p; and.b32 $0, $0, 255; }",
        "=r,f", [x], dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def _output_scale(sf, encode):
    """``rcp.approx(f32(sf) * rcp.approx(encode))``, 0 where the E4M3 ``sf`` is 0 (FlashInfer's sequence)."""
    return tl.inline_asm_elementwise(
        "{ .reg .pred z; .reg .b16 p, lo, hi; .reg .b32 h2; .reg .f32 s, r, m;"
        " cvt.u16.u32 p, $1; cvt.rn.f16x2.e4m3x2 h2, p; mov.b32 {lo, hi}, h2; cvt.f32.f16 s, lo;"
        " rcp.approx.ftz.f32 r, $2; mul.rn.f32 m, s, r; rcp.approx.ftz.f32 r, m;"
        " setp.eq.f32 z, s, 0f00000000; selp.f32 $0, 0f00000000, r, z; }", "=f,r,f", [sf, encode], dtype=tl.float32,
        is_pure=True, pack=1)


@triton.jit
def _e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7):
    """Eight E2M1 codes in one word, the first in the low nibble."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 b0, b1, b2, b3; cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;"
        " cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;"
        " mov.b32 $0, {b0, b1, b2, b3}; }", "=r,f,f,f,f,f,f,f,f", [v0, v1, v2, v3, v4, v5, v6, v7], dtype=tl.uint32,
        is_pure=True, pack=1)


@triton.jit
def _halves(x, R: tl.constexpr, N: tl.constexpr):
    """Even and odd columns of an [R, N] tensor whose rows sit in one thread each."""
    return tl.split(tl.reshape(x, [R, N // 2, 2]))


@triton.jit
def _columns8(x, R: tl.constexpr):
    """The eight [R] columns of an [R, 8] tensor, in order."""
    e, o = _halves(x, R, 8)
    c0, c4 = tl.split(_halves(e, R, 4)[0])
    c2, c6 = tl.split(_halves(e, R, 4)[1])
    c1, c5 = tl.split(_halves(o, R, 4)[0])
    c3, c7 = tl.split(_halves(o, R, 4)[1])
    return c0, c1, c2, c3, c4, c5, c6, c7


@triton.jit
def _load_block_columns(ptr, offs, L: tl.constexpr, ALIGN32: tl.constexpr, R: tl.constexpr):
    """The 16 BF16 columns (as FP32) of [R, 16] blocks read as [R, 8] words, one 256-bit load per thread."""
    p = ptr + offs
    if ALIGN32:
        p = tl.multiple_of(p, [32, 32])
    u = tlx.require_layout(tl.load(tlx.require_layout(p, L)), L)
    lo = (u << 16).to(tl.float32, bitcast=True)
    hi = (u & 0xFFFF0000).to(tl.float32, bitcast=True)
    e0, e1, e2, e3, e4, e5, e6, e7 = _columns8(lo, R)
    o0, o1, o2, o3, o4, o5, o6, o7 = _columns8(hi, R)
    return e0, o0, e1, o1, e2, o2, e3, o3, e4, o4, e5, o5, e6, o6, e7, o7


@triton.jit
def _normed(c, rstd, w):
    return ((c * rstd) * w).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _max16(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15):
    m0 = tl.maximum(tl.maximum(tl.abs(a0), tl.abs(a1)), tl.maximum(tl.abs(a2), tl.abs(a3)))
    m1 = tl.maximum(tl.maximum(tl.abs(a4), tl.abs(a5)), tl.maximum(tl.abs(a6), tl.abs(a7)))
    m2 = tl.maximum(tl.maximum(tl.abs(a8), tl.abs(a9)), tl.maximum(tl.abs(a10), tl.abs(a11)))
    m3 = tl.maximum(tl.maximum(tl.abs(a12), tl.abs(a13)), tl.maximum(tl.abs(a14), tl.abs(a15)))
    return tl.maximum(tl.maximum(m0, m1), tl.maximum(m2, m3))


@triton.jit
def _warp_partials(v, R: tl.constexpr, MAX: tl.constexpr):
    """[NW] sums (XOR butterfly 16, 8, 4, 2, 1) or maxima of the 32 lanes of each warp of an [R] tensor."""
    w = tl.reshape(v, [R // 32, 32])
    return tl.max(w, 1) if MAX else tl.sum(w, 1)


@triton.jit
def _cta_reduce(v, buf, R: tl.constexpr, MAX: tl.constexpr):
    """Sum or maximum of an [R] tensor over the CTA, with one barrier: the warps store their partials and every
    thread reads all eight and combines them as the SGLang kernel's second butterfly does,
    ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7))."""
    NW: tl.constexpr = R // 32
    tl.static_assert(NW == 8)
    tlx.local_store(buf, _warp_partials(v, R, MAX))
    ALL: tl.constexpr = tlx.layout(shape=((32, NW), (NW, )), stride=((0, 0), (1, )))
    p = tlx.local_load(buf, layout=ALL)
    if MAX:
        return tl.max(p, 0)
    lo, hi = tl.split(tl.trans(tl.reshape(p, [2, 4])))  # [w0..w3], [w4..w7]
    a, b = tl.split(tl.trans(tl.reshape(lo + hi, [2, 2])))  # [w0+w4, w1+w5], [w2+w6, w3+w7]
    return tl.sum(a + b, 0)


@triton.jit
def _norm_quant_kernel(X, W, FP4, SF, PTS, eps, global_scale_inv, H: tl.constexpr, HAS_W: tl.constexpr,
                       ALIGN32: tl.constexpr, ROW64: tl.constexpr, PDL: tl.constexpr):
    R: tl.constexpr = H // 16
    NW: tl.constexpr = R // 32
    # Thread t of the CTA holds scale block t: 16 BF16 = 8 words.
    L: tl.constexpr = tlx.layout(shape=((32, NW), (8, )), stride=((8, 256), (1, )))
    LS: tl.constexpr = tlx.layout(shape=((32, NW), (2, )), stride=((2, 64), (1, )))
    row = tl.program_id(0).to(tl.int64) if ROW64 else tl.program_id(0)
    eps = eps.to(tl.float32)
    global_scale_inv = global_scale_inv.to(tl.float32)
    blk = tl.arange(0, R)
    offs = tlx.require_layout(blk[:, None] * 8 + tl.arange(0, 8)[None, :], L)
    X32 = X.to(tl.pointer_type(tl.uint32), bitcast=True)
    sum_buf = tlx.local_alloc((NW, ), tl.float32, 1)
    max_buf = tlx.local_alloc((NW, ), tl.float32, 1)
    if HAS_W:
        w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15 = _load_block_columns(
            W.to(tl.pointer_type(tl.uint32), bitcast=True), offs, L, ALIGN32, R)
    else:
        # No weight is the identity: v * 1.0 is exact, so the bytes equal those of a ones weight.
        one = 1.0
        w0, w1, w2, w3, w4, w5, w6, w7 = one, one, one, one, one, one, one, one
        w8, w9, w10, w11, w12, w13, w14, w15 = one, one, one, one, one, one, one, one
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15 = _load_block_columns(
        X32 + row * (H // 2), offs, L, ALIGN32, R)
    # fma(x15, x15, ... fma(x1, x1, x0 * x0)) per thread, as the SGLang kernel chains it.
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
    rstd = tl.rsqrt(_cta_reduce(s, tlx.local_view(sum_buf, 0), R, False) / H + eps)
    v0 = _normed(c0, rstd, w0)
    v1 = _normed(c1, rstd, w1)
    v2 = _normed(c2, rstd, w2)
    v3 = _normed(c3, rstd, w3)
    v4 = _normed(c4, rstd, w4)
    v5 = _normed(c5, rstd, w5)
    v6 = _normed(c6, rstd, w6)
    v7 = _normed(c7, rstd, w7)
    v8 = _normed(c8, rstd, w8)
    v9 = _normed(c9, rstd, w9)
    v10 = _normed(c10, rstd, w10)
    v11 = _normed(c11, rstd, w11)
    v12 = _normed(c12, rstd, w12)
    v13 = _normed(c13, rstd, w13)
    v14 = _normed(c14, rstd, w14)
    v15 = _normed(c15, rstd, w15)
    block_max = _max16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    amax = _cta_reduce(block_max, tlx.local_view(max_buf, 0), R, True)
    nonzero = amax != 0.0
    pts = tl.where(nonzero, amax * global_scale_inv, 0.0)
    encode = tl.where(nonzero, _rcp(pts), 3.4028234663852886e38)  # FLT_MAX for an all-zero row
    tl.store(PTS + row, pts)
    sf = _e4m3(encode * (block_max * _rcp(6.0)))
    osc = _output_scale(sf, encode)
    lo = _e2m1x8(v0 * osc, v1 * osc, v2 * osc, v3 * osc, v4 * osc, v5 * osc, v6 * osc, v7 * osc)
    hi = _e2m1x8(v8 * osc, v9 * osc, v10 * osc, v11 * osc, v12 * osc, v13 * osc, v14 * osc, v15 * osc)
    FP4_32 = FP4.to(tl.pointer_type(tl.uint32), bitcast=True) + row * (H // 8)
    soffs = tlx.require_layout(blk[:, None] * 2 + tl.arange(0, 2)[None, :], LS)
    tl.store(tlx.require_layout(FP4_32 + soffs, LS), tlx.require_layout(tl.join(lo, hi), LS))
    tl.store(SF + row * R + blk, sf.to(tl.uint8))


@torch.compiler.disable
def _check_alignment(x, weight, fp4):
    assert all(t is None or t.data_ptr() % 4 == 0 for t in (x, weight, fp4)), "x, weight and fp4 need 4-byte alignment"
    return x.data_ptr() % 32 == 0 and (weight is None or weight.data_ptr() % 32 == 0)


def rmsnorm_nvfp4_quantize_per_token(x, weight, eps, global_scale_inv=PER_TOKEN_SCALE_INV, *, fp4=None, sf=None,
                                     per_token_scale=None, pdl=False):
    """``(fp4 [M, H/2] uint8, sf [M, H/16] uint8 (E4M3 bits, row-major), per_token_scale [M] fp32)`` of the BF16
    rows ``x`` [M, H] after an RMSNorm with the BF16 ``weight`` [H] (or none). H = 4096. ``x``, ``weight`` and ``fp4``
    are read or written as 32-bit words: their base addresses must be multiples of 4 bytes."""
    assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
    M, H = x.shape
    assert H == 4096, "rmsnorm_nvfp4_quantize per_token: H must be 4096"
    if weight is not None:
        assert weight.dtype == torch.bfloat16 and weight.shape == (H, ) and weight.is_contiguous()
    align32 = _check_alignment(x, weight, fp4)
    if fp4 is None:
        fp4 = torch.empty(M, H // 2, dtype=torch.uint8, device=x.device)
    if sf is None:
        sf = torch.empty(M, H // BLOCK, dtype=torch.uint8, device=x.device)
    if per_token_scale is None:
        per_token_scale = torch.empty(M, dtype=torch.float32, device=x.device)
    if M == 0:
        return fp4, sf, per_token_scale
    has_w = weight is not None
    launch = dict(launch_pdl=True) if pdl else {}
    _norm_quant_kernel[(M, )](x, weight, fp4, sf, per_token_scale, float(eps), float(global_scale_inv), H=H,
                              HAS_W=has_w, ALIGN32=align32, ROW64=M * H >= (1 << 31), PDL=pdl, num_warps=8,
                              num_stages=1, enable_fp_fusion=False, **launch)
    return fp4, sf, per_token_scale
