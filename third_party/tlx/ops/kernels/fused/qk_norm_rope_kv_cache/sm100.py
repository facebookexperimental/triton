"""Attention input preparation on Blackwell (sm100): q/k head RMSNorm, RoPE, q quantization and the FP8 KV cache write.

The computation is the gfx950 kernel's (see ``gfx950.py`` and the public op's docstring); the summation order of the
per-head norms and the reciprocal instruction differ. The work is split into tiles of tokens x heads: the first programs
take ``BT_KV`` tokens x ``HB_KV`` KV heads each and write the key and value rows into the caches, the others ``BT_Q``
tokens x ``HB_Q`` query heads each and write q; a token's position, ``cos``/``sin`` table row and slot are loaded once
per program. Tiles are a few heads of one token while the grid is short (decode) and one token of all query heads with
fewer warps when it is long (prefill); a head's result does not depend on the tile, so a token's result does not depend
on the batch.

The cache is token major: ``cache[slot // page, slot % page]`` is one ``(kv_heads, head_dim)`` row. This is the paged
layout that trtllm-gen attention reads through an HND view (``(num_pages, page, kv_heads, head_dim)`` in memory), and
also a flat ``(num_slots, kv_heads * head_dim)`` pool viewed with ``page = 1``.

Every order is written out, so the results do not depend on how the compiler lays out a tile:

- the sum of squares of a head: the pair sums ``fma(x[2i + 1], x[2i + 1], x[2i] * x[2i])``, then sums of adjacent
  partials, halving the count at each level;
- RoPE on the pair ``(a, b)``: ``fma(a, c, -(b * s))`` and ``fma(b, c, a * s)`` in FP32, rounded once to BF16; with
  ``rope_bf16`` every product and sum is rounded to BF16, as on gfx950;
- ``k / k_scale`` and ``v / v_scale`` are correctly rounded divisions; the FP8 ``q`` uses the hardware reciprocal of
  ``q_out_scale`` (``rcp.approx.ftz.f32``).

The kernel is compiled without FP contraction (``enable_fp_fusion=False``): the FMAs above are explicit, and with
contraction the compiler turns ``(a * c).to(bf16) + (b * s).to(bf16)`` into one BF16 FMA, which drops the rounding
of a product. It is launched with programmatic dependent launch: it waits for the previous kernel before its first
load, and lets the next kernel start launching at once (that kernel waits for this one before it reads q or the cache).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rope_pair(a, b, c, s, ROPE_BF16: tl.constexpr):
    """RoPE of the pairs ``(a, b)`` (BF16 values in FP32) with ``cos`` ``c`` and ``sin`` ``s``; BF16 results."""
    if ROPE_BF16:
        c = c.to(tl.bfloat16).to(tl.float32)
        s = s.to(tl.bfloat16).to(tl.float32)
        ra = (a * c).to(tl.bfloat16).to(tl.float32) - (b * s).to(tl.bfloat16).to(tl.float32)
        rb = (b * c).to(tl.bfloat16).to(tl.float32) + (a * s).to(tl.bfloat16).to(tl.float32)
    else:
        ra = tl.fma(a, c, -(b * s))
        rb = tl.fma(b, c, a * s)
    return ra.to(tl.bfloat16), rb.to(tl.bfloat16)


@triton.jit
def _norm_rope_heads(x, c, s, eps, scale, BT: tl.constexpr, H: tl.constexpr, D: tl.constexpr, ROPE: tl.constexpr,
                     ROPE_BF16: tl.constexpr, SCALE: tl.constexpr):
    """Normed (then times ``scale`` with ``SCALE``; times one is exact, so a unit scale is skipped) and rotated BF16
    heads ``(BT, H, D)`` from FP32 ``x``; ``c`` and ``s`` are each token's ``cos``/``sin`` ``(BT, 1, D / 2)``.

    The sum of squares of a head is the pair sums ``fma(b, b, a * a)``, then sums of adjacent partials, halving the
    width at each level."""
    a, b = tl.split(tl.reshape(x, (BT, H, D // 2, 2)))  # the pairs (x[2i], x[2i + 1])
    p = tl.fma(b, b, a * a)
    for level in tl.static_range(D.bit_length() - 2):
        # A sum of two is one add in either order, so tl.sum (shuffles across lanes, no shared memory) is exact.
        p = tl.sum(tl.reshape(p, (BT, H, D // 4 >> level, 2)), axis=3)
    rstd = tl.rsqrt(tl.reshape(p, (BT, H, 1)) * (1.0 / D) + eps)
    a = (a * rstd).to(tl.bfloat16)
    b = (b * rstd).to(tl.bfloat16)
    if SCALE:
        a = (a.to(tl.float32) * scale).to(tl.bfloat16)
        b = (b.to(tl.float32) * scale).to(tl.bfloat16)
    if ROPE:
        a, b = _rope_pair(a.to(tl.float32), b.to(tl.float32), c, s, ROPE_BF16)
    return tl.reshape(tl.join(a, b), (BT, H, D))


@triton.jit
def _load_cos_sin(COS_SIN, pos, stride_cos_sin, D: tl.constexpr):
    """``cos`` and ``sin`` ``(BT, 1, D / 2)`` of table rows ``pos`` ``(BT, 1, 1)``."""
    row = COS_SIN + pos.to(tl.int64) * stride_cos_sin + tl.arange(0, D // 2)[None, None, :]
    return tl.load(row), tl.load(row + D // 2)


@triton.jit
def _qk_norm_rope_kv_cache_kernel(Q, K, V, POS, COS_SIN, SLOT, SLOT_REMAP, K_SCALE, V_SCALE, Q_OUT_SCALE, QO, KC, VC, T,
                                  kv_programs, stride_q, stride_k, stride_v, stride_cos_sin, stride_block, eps, q_scale,
                                  HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                                  ROPE: tl.constexpr, ROPE_BF16: tl.constexpr, HAS_REMAP: tl.constexpr,
                                  KV_SCALE: tl.constexpr, Q_FP8: tl.constexpr, Q_SCALE: tl.constexpr,
                                  BT_Q: tl.constexpr, HB_Q: tl.constexpr, BT_KV: tl.constexpr, HB_KV: tl.constexpr):
    # The first kv_programs programs take BT_KV tokens x HB_KV KV heads of k and v each (first, so that their longer
    # dependency chain per byte is not left for the tail), the others BT_Q tokens x HB_Q query heads.
    pid = tl.program_id(0)
    # FP32 even when a caller (torch.compile) passes the Python floats as FP64.
    eps = eps.to(tl.float32)
    q_scale = q_scale.to(tl.float32)
    d = tl.arange(0, D)[None, None, :]
    tl.extra.cuda.gdc_wait()  # q, k, v, the slots and the outputs may be in use by earlier kernels
    tl.extra.cuda.gdc_launch_dependents()
    if pid >= kv_programs:
        pid = pid - kv_programs
        # Every independent load is issued before the first use of any of them, so a program waits for one memory
        # round trip (two with RoPE: the table rows follow the positions).
        tile = pid // (HQ // HB_Q)
        t = tile.to(tl.int64) * BT_Q + tl.arange(0, BT_Q)[:, None, None]
        h = (pid % (HQ // HB_Q)) * HB_Q + tl.arange(0, HB_Q)[None, :, None]
        live = t < T
        if ROPE:
            pos = tl.load(POS + t, mask=live, other=0)
        x = tl.load(Q + t * stride_q + h * D + d, mask=live, other=0.0)
        if Q_FP8:
            inv = _rcp(tl.load(Q_OUT_SCALE))
        c = 0.0
        s = 0.0
        if ROPE:
            c, s = _load_cos_sin(COS_SIN, pos, stride_cos_sin, D)
        qo = _norm_rope_heads(x.to(tl.float32), c, s, eps, q_scale, BT_Q, HB_Q, D, ROPE, ROPE_BF16, Q_SCALE)
        if Q_FP8:
            # The conversion saturates (cvt.rn.satfinite: finite and infinite values beyond +-448 become +-448), so only
            # NaN needs the clamp, which maps it to -448 as maxNum does.
            qo = tl.maximum(qo.to(tl.float32) * inv, -448.0).to(tl.float8e4nv)
        tl.store(QO + t * (HQ * D) + h * D + d, qo, mask=live)
    else:
        tile_k = pid // (HK // HB_KV)
        t_k = tile_k.to(tl.int64) * BT_KV + tl.arange(0, BT_KV)[:, None, None]
        h_k = (pid % (HK // HB_KV)) * HB_KV + tl.arange(0, HB_KV)[None, :, None]
        live_k = t_k < T
        if ROPE:
            pos_k = tl.load(POS + t_k, mask=live_k, other=0)
        x_k = tl.load(K + t_k * stride_k + h_k * D + d, mask=live_k, other=0.0)
        vx = tl.load(V + t_k * stride_v + h_k * D + d, mask=live_k, other=0.0)
        slot = tl.load(SLOT + t_k, mask=live_k, other=-1).to(tl.int64)
        if KV_SCALE:
            k_scale = tl.load(K_SCALE)
            v_scale = tl.load(V_SCALE)
        if HAS_REMAP:
            slot = tl.load(SLOT_REMAP + slot, mask=slot >= 0, other=-1).to(tl.int64)
        # v first: its store does not wait for the k math, and it keeps the v and slot loads from being sunk
        # below that math.
        dst = (slot // PAGE) * stride_block + (slot % PAGE) * (HK * D) + h_k * D + d
        keep = slot >= 0
        vf = vx.to(tl.float32)
        if KV_SCALE:
            vf = tl.math.div_rn(vf, v_scale)
        tl.store(VC + dst, vf.to(tl.float8e4nv), mask=keep)
        c_k = 0.0
        s_k = 0.0
        if ROPE:
            c_k, s_k = _load_cos_sin(COS_SIN, pos_k, stride_cos_sin, D)
        kf = _norm_rope_heads(x_k.to(tl.float32), c_k, s_k, eps, 1.0, BT_KV, HB_KV, D, ROPE, ROPE_BF16, False)
        kf = kf.to(tl.float32)
        if KV_SCALE:
            kf = tl.math.div_rn(kf, k_scale)
        tl.store(KC + dst, kf.to(tl.float8e4nv), mask=keep)


# Measured on B200 (148 SMs) at 32 query and 4 KV heads of 64, 64 to 16384 tokens: small tiles win while the grid is
# short, because a program's time is mostly latency; past about 8 query programs per SM larger tiles win.
_Q_TILES = (8, 16, 32, 64)
_Q_PROGRAMS_PER_SM = 8
_MAX_TILE_ELEMENTS = 4096
# Long grids (measured on GB300, 152 SMs, 1024 to 8356 tokens): one token of all query heads per program and 2 warps,
# KV programs of about 1024 elements of k (4 tokens of 4 heads of 64).
_LONG_KV_ELEMENTS = 1024


@functools.lru_cache(maxsize=None)
def _sm_count(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _config(T, HQ, HK, D, sms):
    """``(BT_Q, HB_Q, BT_KV, HB_KV, num_warps)``: tokens and heads of a query and of a KV program.

    Short grids: the smallest query tile (rows of one head) whose grid has at most ``_Q_PROGRAMS_PER_SM`` programs per
    SM (else the largest), and a KV tile of half as many rows (4 to 16), 4 warps. When that query tile would cover a
    whole token, a program takes one token of all query heads with 2 warps instead."""
    tiles = [t for t in _Q_TILES if t * D <= _MAX_TILE_ELEMENTS] or [_Q_TILES[0]]
    block_q = next((t for t in tiles if triton.cdiv(T * HQ, t) <= _Q_PROGRAMS_PER_SM * sms), tiles[-1])
    if block_q >= HQ:
        return 1, HQ, max(1, _LONG_KV_ELEMENTS // (HK * D)), HK, 2
    block_kv = max(4, min(16, block_q // 2))
    hb_kv = min(block_kv, HK)
    return 1, block_q, block_kv // hb_kv, hb_kv, 4


def qk_norm_rope_kv_cache(q, k, v, k_cache, v_cache, slot_mapping, eps, q_scale, positions, cos_sin_cache, rope_bf16,
                          slot_remap, k_scale, v_scale, q_out_scale, q_out):
    T = q.shape[0]
    HK, D = k_cache.shape[2], k_cache.shape[3]
    HQ = q.shape[1] // D
    if q_out is None:
        dtype = torch.float8_e4m3fn if q_out_scale is not None else torch.bfloat16
        q_out = torch.empty(T, HQ * D, device=q.device, dtype=dtype)
    if T == 0:
        return q_out
    rope = positions is not None
    dummy = slot_mapping
    bt_q, hb_q, bt_kv, hb_kv, num_warps = _config(T, HQ, HK, D, _sm_count(q.device.index))
    kv_programs = triton.cdiv(T, bt_kv) * (HK // hb_kv)
    grid = (kv_programs + triton.cdiv(T, bt_q) * (HQ // hb_q), )
    _qk_norm_rope_kv_cache_kernel[grid](
        q, k, v, positions if rope else dummy, cos_sin_cache if rope else dummy, slot_mapping,
        slot_remap if slot_remap is not None else dummy, k_scale if k_scale is not None else dummy,
        v_scale if v_scale is not None else dummy, q_out_scale if q_out_scale is not None else dummy, q_out, k_cache,
        v_cache, T, kv_programs, q.stride(0), k.stride(0), v.stride(0), cos_sin_cache.stride(0) if rope else 0,
        k_cache.stride(0), float(eps), float(q_scale), HQ, HK, D,
        k_cache.shape[1], rope, bool(rope_bf16), slot_remap is not None, k_scale is not None, q_out_scale is not None,
        float(q_scale) != 1.0, bt_q, hb_q, bt_kv, hb_kv, num_warps=num_warps, launch_pdl=True, enable_fp_fusion=False)
    return q_out
