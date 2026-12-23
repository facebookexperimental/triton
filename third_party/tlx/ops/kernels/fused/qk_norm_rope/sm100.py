"""Training attention-input preparation on sm100: q/k head RMSNorm, query scale and RoPE, with backward.

The forward reads the fused projection ``[T, (HQ + 2 * HK + G) * D]`` (``G`` is 0 or ``HQ`` gate heads) once and
writes q (optionally as the two sequence halves that context-parallel attention takes), k and a contiguous v; the gate
is returned as a view of the projection. The backward writes the gradient of the whole projection, gate included.

Both directions round to BF16 at the points of the unfused chain (norm, query scale, RoPE) and reduce each head's row
over D in the order of a plain Triton RMSNorm tile (the forward holds a few heads in one ``(tokens, heads, D)`` tile,
the backward one head per ``(tokens, D)`` tile), so, built with the same Triton, they reproduce a plain Triton RMSNorm
and RoPE bit for bit. In the backward, heads without RoPE go through the RoPE code with the identity rotation: the
values are the same, and it keeps the compiler on the reduction order of the rotated path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# (tokens per program, warps). Measured on GB200 at T = 16384, 48/6 and 64/8 heads of 64.
_FWD = (8, 2)
_BWD = (32, 2)


def _heads_per_program(heads: int, most: int) -> int:
    return next(g for g in (8, 4, 2, 1) if g <= most and heads % g == 0)


@triton.jit
def _rope_transpose(x, cos, sin, bT: tl.constexpr, D: tl.constexpr):
    """Rotate the interleaved pairs ``(x[2i], x[2i + 1])`` by the transpose of the RoPE rotation (the backward)."""
    xr, xi = tl.split(tl.reshape(x, [bT, D // 2, 2]))
    out_r = tl.fma(xr, cos, xi * sin)
    out_i = tl.fma(xi, cos, -(xr * sin))
    return tl.reshape(tl.join(out_r, out_i), [bT, D])


@triton.jit
def _cos_sin(table_ptr, table_stride, pos_ptr, t, tm, bT: tl.constexpr, D: tl.constexpr):
    d = tl.arange(0, D).to(tl.int64)
    pos = tl.load(pos_ptr + t, mask=tm, other=0).to(tl.int64)
    row = tl.load(table_ptr + pos[:, None] * table_stride + d[None, :], mask=tm[:, None], other=0.0)
    # The row holds cos in its first half and sin in its second.
    return tl.split(tl.permute(tl.reshape(row, [bT, 2, D // 2]), (0, 2, 1)))


@triton.jit
def _group_fwd(qkv_ptr, qkv_stride, out_rows, rstd_rows, h0, cos, sin, t, tm, eps, q_scale, IS_Q: tl.constexpr,
               D: tl.constexpr, ROPE: tl.constexpr, FP64: tl.constexpr, bT: tl.constexpr, NH: tl.constexpr):
    # NH consecutive heads as one (tokens, heads, D) tile; each head's row is normalized over D as in a 2D tile.
    # out_rows and rstd_rows point at head 0 of each token's output row.
    h = h0 + tl.arange(0, NH)
    d = tl.arange(0, D)
    col = (h * D)[None, :, None] + d[None, None, :]
    m = tm[:, None, None]
    x = tl.load(qkv_ptr + t[:, None, None] * qkv_stride + col, mask=m, other=0.0).to(tl.float32)
    if FP64:
        sum_sq = tl.zeros([bT, NH], dtype=tl.float64)
        sum_sq += tl.sum(x * x, axis=2)
    else:
        sum_sq = tl.sum(x * x, axis=2)
    rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)
    y = (x * rstd[:, :, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(rstd_rows[:, None] + h[None, :], rstd, mask=tm[:, None])
    if IS_Q:
        y = (y * q_scale).to(tl.bfloat16).to(tl.float32)
    if ROPE:
        yr, yi = tl.split(tl.reshape(y, [bT, NH, D // 2, 2]))
        c = cos[:, None, :]
        s = sin[:, None, :]
        y = tl.reshape(tl.join(tl.fma(yr, c, -(yi * s)), tl.fma(yr, s, yi * c)), [bT, NH, D])
    tl.store(out_rows[:, None, None] + col, y, mask=m)


@triton.jit
def _fwd_kernel(qkv_ptr, qkv_stride, q_ptr, q2_ptr, k_ptr, v_ptr, rstd_q_ptr, rstd_k_ptr, table_ptr, table_stride,
                pos_ptr, T, S, eps, q_scale, HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, HG: tl.constexpr,
                KG: tl.constexpr, NH: tl.constexpr, ROPE: tl.constexpr, FP64: tl.constexpr, SPLIT: tl.constexpr,
                bT: tl.constexpr):
    # Program (token block, head group): HQ / HG query groups of HG heads, then the key heads, then the value heads
    # (both in groups of KG).
    pid = tl.program_id(0)
    gid = tl.program_id(1)
    QG: tl.constexpr = HQ // HG
    t = (pid * bT + tl.arange(0, bT)).to(tl.int64)
    tm = t < T
    if gid <= QG:
        if ROPE:
            cos, sin = _cos_sin(table_ptr, table_stride, pos_ptr, t, tm, bT, D)
        else:
            cos = tl.zeros([bT, D // 2], dtype=tl.float32)
            sin = cos
        if gid < QG:
            if SPLIT:
                # A block lies in one half of its sequence (S / 2 is a multiple of bT).
                b = t // S
                s = t - b * S
                half = S // 2
                if (pid * bT) % S < half:
                    q_rows = q_ptr + (b * half + s) * (HQ * D)
                else:
                    q_rows = q2_ptr + (b * half + s - half) * (HQ * D)
            else:
                q_rows = q_ptr + t * (HQ * D)
            for i in tl.static_range(HG // NH):
                _group_fwd(qkv_ptr, qkv_stride, q_rows, rstd_q_ptr + t * HQ, gid * HG + i * NH, cos, sin, t, tm, eps,
                           q_scale, True, D, ROPE, FP64, bT, NH)
        else:
            for j in tl.static_range(HK // KG):
                _group_fwd(qkv_ptr, qkv_stride, k_ptr + t * (HK * D) - HQ * D, rstd_k_ptr + t * HK - HQ, HQ + j * KG,
                           cos, sin, t, tm, eps, q_scale, False, D, ROPE, FP64, bT, KG)
    else:
        d = tl.arange(0, D)
        for j in tl.static_range(HK // KG):
            col = ((HQ + HK + j * KG + tl.arange(0, KG)) * D)[None, :, None] + d[None, None, :]
            x = tl.load(qkv_ptr + t[:, None, None] * qkv_stride + col, mask=tm[:, None, None])
            tl.store(v_ptr + t[:, None, None] * (HK * D) - (HQ + HK) * D + col, x, mask=tm[:, None, None])


@triton.jit
def _head_bwd(qkv_ptr, qkv_stride, dqkv_rows, g_rows, rstd_ptrs, col, cos, sin, t, tm, q_scale, IS_Q: tl.constexpr,
              D: tl.constexpr, ROPE: tl.constexpr, bT: tl.constexpr):
    d = tl.arange(0, D).to(tl.int64)
    g = tl.load(g_rows + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptrs, mask=tm, other=0.0)
    g = _rope_transpose(g, cos, sin, bT, D)
    if ROPE:
        g = g.to(tl.bfloat16).to(tl.float32)
    if IS_Q:
        g = (g * q_scale).to(tl.bfloat16).to(tl.float32)
    x = tl.load(qkv_ptr + t[:, None] * qkv_stride + col + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    rstd = rstd[:, None]
    x_hat = x * rstd
    dot = tl.sum(g * x_hat, axis=1)
    dx = rstd * (g - x_hat * dot[:, None] * (1.0 / D))
    tl.store(dqkv_rows + col + d[None, :], dx, mask=tm[:, None])


@triton.jit
def _bwd_kernel(qkv_ptr, qkv_stride, dqkv_ptr, dq_ptr, dq2_ptr, dk_ptr, dv_ptr, dg_ptr, dg_stride, rstd_q_ptr,
                rstd_k_ptr, table_ptr, table_stride, pos_ptr, T, S, q_scale, HQ: tl.constexpr, HK: tl.constexpr,
                G: tl.constexpr, D: tl.constexpr, HG: tl.constexpr, ROPE: tl.constexpr, SPLIT: tl.constexpr,
                bT: tl.constexpr):
    # Program (token block, head group): HQ / HG query groups, the key group, the value group, then G / HG gate groups.
    pid = tl.program_id(0)
    gid = tl.program_id(1)
    QG: tl.constexpr = HQ // HG
    W: tl.constexpr = (HQ + 2 * HK + G) * D
    t = (pid * bT + tl.arange(0, bT)).to(tl.int64)
    tm = t < T
    d = tl.arange(0, D).to(tl.int64)
    dqkv_rows = dqkv_ptr + t[:, None] * W
    if gid <= QG:
        if ROPE:
            cos, sin = _cos_sin(table_ptr, table_stride, pos_ptr, t, tm, bT, D)
        else:
            cos = tl.full([bT, D // 2], 1.0, dtype=tl.float32)
            sin = tl.zeros([bT, D // 2], dtype=tl.float32)
        if gid < QG:
            if SPLIT:
                b = t // S
                s = t - b * S
                half = S // 2
                if (pid * bT) % S < half:
                    g_rows = dq_ptr + (b * half + s) * (HQ * D)
                else:
                    g_rows = dq2_ptr + (b * half + s - half) * (HQ * D)
            else:
                g_rows = dq_ptr + t * (HQ * D)
            for i in tl.static_range(HG):
                h = gid * HG + i
                _head_bwd(qkv_ptr, qkv_stride, dqkv_rows, (g_rows + h * D)[:, None], rstd_q_ptr + t * HQ + h, h * D,
                          cos, sin, t, tm, q_scale, True, D, ROPE, bT)
        else:
            for h in tl.static_range(HK):
                _head_bwd(qkv_ptr, qkv_stride, dqkv_rows, (dk_ptr + (t * HK + h) * D)[:, None], rstd_k_ptr + t * HK + h,
                          (HQ + h) * D, cos, sin, t, tm, q_scale, False, D, ROPE, bT)
    elif gid == QG + 1:
        for h in tl.static_range(HK):
            g = tl.load(dv_ptr + (t * HK + h)[:, None] * D + d[None, :], mask=tm[:, None])
            tl.store(dqkv_rows + (HQ + HK + h) * D + d[None, :], g, mask=tm[:, None])
    elif G > 0:
        for i in tl.static_range(HG):
            h = (gid - QG - 2) * HG + i
            g = tl.load(dg_ptr + t[:, None] * dg_stride + h * D + d[None, :], mask=tm[:, None])
            tl.store(dqkv_rows + (HQ + 2 * HK + h) * D + d[None, :], g, mask=tm[:, None])


class _QKNormRope(torch.autograd.Function):

    @staticmethod
    def forward(ctx, qkv, HQ, HK, D, G, eps, q_scale, positions, cos_sin_cache, split_seq_len, fp64_rstd):
        T = qkv.shape[0]
        rope = cos_sin_cache is not None
        split = split_seq_len is not None
        S = split_seq_len if split else max(T, 1)
        # The split kernels place a token block by its first token, so a block must lie in one half of a sequence.
        assert not split or (S // 2) % max(_FWD[0], _BWD[0]) == 0
        dev = qkv.device
        if split:
            q = torch.empty(T // 2, HQ * D, device=dev, dtype=qkv.dtype)
            q2 = torch.empty(T // 2, HQ * D, device=dev, dtype=qkv.dtype)
        else:
            q = torch.empty(T, HQ * D, device=dev, dtype=qkv.dtype)
            q2 = q
        k = torch.empty(T, HK * D, device=dev, dtype=qkv.dtype)
        v = torch.empty(T, HK * D, device=dev, dtype=qkv.dtype)
        rstd_q = torch.empty(T, HQ, device=dev, dtype=torch.float32)
        rstd_k = torch.empty(T, HK, device=dev, dtype=torch.float32)
        bT, warps = _FWD
        hg = _heads_per_program(HQ, 8)
        # Heads per (tokens, heads, D) tile: wider tiles help without RoPE, its pair shuffle prefers narrow ones.
        nh = 2 if rope else 4
        if T:
            _fwd_kernel[(triton.cdiv(T,
                                     bT), HQ // hg + 2)](qkv, qkv.stride(0), q, q2, k, v, rstd_q, rstd_k, cos_sin_cache,
                                                         cos_sin_cache.stride(0) if rope else 0, positions, T, S, eps,
                                                         q_scale, HQ=HQ, HK=HK, D=D, HG=hg, ROPE=rope, FP64=fp64_rstd,
                                                         KG=_heads_per_program(HK, nh), NH=_heads_per_program(hg, nh),
                                                         SPLIT=split, bT=bT, num_warps=warps)
        gate = qkv[:, (HQ + 2 * HK) * D:] if G else None
        ctx.save_for_backward(qkv, rstd_q, rstd_k, positions, cos_sin_cache)
        ctx.meta = (HQ, HK, D, G, S, q_scale, split)
        ctx.set_materialize_grads(False)
        return q, (q2 if split else None), k, v, gate

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dq2, dk, dv, dg):
        qkv, rstd_q, rstd_k, positions, cos_sin_cache = ctx.saved_tensors
        HQ, HK, D, G, S, q_scale, split = ctx.meta
        T = qkv.shape[0]
        rope = cos_sin_cache is not None

        def ready(grad, rows, cols):
            return torch.zeros(rows, cols, device=qkv.device, dtype=qkv.dtype) if grad is None else grad.contiguous()

        q_rows = T // 2 if split else T
        dq = ready(dq, q_rows, HQ * D)
        dq2 = ready(dq2, q_rows, HQ * D) if split else dq
        dk, dv = ready(dk, T, HK * D), ready(dv, T, HK * D)
        if G:
            dg = dg if dg is not None and dg.stride(-1) == 1 else ready(dg, T, G * D)
        dqkv = torch.empty(T, (HQ + 2 * HK + G) * D, device=qkv.device, dtype=qkv.dtype)
        bT, warps = _BWD
        hg = _heads_per_program(HQ, 4)
        if T:
            _bwd_kernel[(triton.cdiv(T, bT), HQ // hg + 2 + G // hg)](qkv, qkv.stride(0), dqkv, dq, dq2, dk, dv, dg,
                                                                      dg.stride(0) if G else 0,
                                                                      rstd_q, rstd_k, cos_sin_cache,
                                                                      cos_sin_cache.stride(0) if rope else 0, positions,
                                                                      T, S, q_scale, HQ=HQ, HK=HK, G=G, D=D, HG=hg,
                                                                      ROPE=rope, SPLIT=split, bT=bT, num_warps=warps)
        return dqkv, None, None, None, None, None, None, None, None, None, None


# Dynamo must not trace the autograd function: with a dynamic token count and the split layout, the traced backward
# gave wrong gradients (Inductor cannot analyze these kernels' mutations). The wrapper's catalog lookup is a graph break
# anyway, so running the op eagerly costs nothing.
@torch.compiler.disable
def qk_norm_rope(qkv, num_q_heads, num_kv_heads, head_dim, gate, eps, q_scale, positions, cos_sin_cache, split_seq_len,
                 fp64_rstd):
    """Validated arguments from ``tlx.ops.qk_norm_rope``; returns ``(q, q_second_half, k, v, gate)``."""
    G = num_q_heads if gate else 0
    return _QKNormRope.apply(qkv, num_q_heads, num_kv_heads, head_dim, G, float(eps), float(q_scale), positions,
                             cos_sin_cache, split_seq_len, fp64_rstd)
