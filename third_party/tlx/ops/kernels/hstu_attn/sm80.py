"""Ampere (sm80) ``tlx.ops.hstu_attn_dev`` forward.

HSTU self-attention over jagged BF16 ``(total_tokens, H, D)`` Q/K/V: ``out_i = sum_j act(alpha * q_i . k_j) v_j`` with
``act(x) = attn_scale * silu(x)`` over the causal mask, where the last ``num_targets`` tokens of a sequence see the
non-target tokens and themselves only. The arithmetic is ``silu(x) = x / (1 + exp(-x))`` through ``__fdividef`` and
``__expf``, with the activation rounded once to BF16 before the PV dot and FP32 accumulation throughout.

There is no TMA, wgmma or warp specialization on sm80, so the kernel is built from cp.async, ldmatrix and mma.sync:
one CTA per (128-row query tile, sequence, head), FA2 style. K and V stream through two-slot swizzled shared-memory
rings with one cp.async commit group per tile, so QK^T waits only for K_j and PV only for V_j. Q stays in shared
memory and is re-read in head-dim slices, so it does not spill at 255 registers. Only KV blocks that cross the
diagonal, the targets boundary or the sequence end compute the mask. Tiles launch heaviest first within a head.
"""

import torch

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..._catalog import InvalidInput

try:
    from triton.language.extra.libdevice import fast_dividef, fast_expf
except ImportError:
    from triton.language.extra.cuda.libdevice import fast_dividef, fast_expf

_FWD_CONFIG = dict(BLOCK_M=128, BLOCK_N=32, NUM_STAGES=2, QK_SPLIT=4, PV_SPLIT=2, num_warps=4)

# ---------------------------------------------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _issue_kv_load(base, offs, buf, slot, start_n, stride_n, offs_r, last_n, N_KV, BLOCK_N: tl.constexpr,
                   HEAD_DIM: tl.constexpr, SUB_ROWS: tl.constexpr):
    # Row slices of SUB_ROWS rows, one 16-byte vector per thread (as flash_attn/sm80.py).
    dst = tlx.local_view(buf, slot)
    # Pipeline-tail refills are clamped onto the last block: in bounds, never consumed.
    start_n = tl.minimum(start_n, last_n)
    if start_n + BLOCK_N <= N_KV:
        for r in tl.static_range(0, BLOCK_N, SUB_ROWS):
            tlx.async_load(base + (offs + (start_n + r) * stride_n), tlx.local_slice(dst, [r, 0], [SUB_ROWS, HEAD_DIM]))
    else:
        for r in tl.static_range(0, BLOCK_N, SUB_ROWS):
            tlx.async_load(base + (offs + (start_n + r) * stride_n), tlx.local_slice(dst, [r, 0], [SUB_ROWS, HEAD_DIM]),
                           mask=(start_n + r + offs_r[:, None]) < N_KV)
    tlx.async_load_commit_group()


@triton.jit
def _qk(q_view, k_view, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr, QK_SPLIT: tl.constexpr):
    DK: tl.constexpr = HEAD_DIM // QK_SPLIT
    qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for c in tl.static_range(QK_SPLIT):
        q = tlx.local_load(tlx.local_slice(q_view, [0, c * DK], [BLOCK_M, DK]))
        k = tlx.local_load(tlx.local_trans(tlx.local_slice(k_view, [0, c * DK], [BLOCK_N, DK])))
        qk = tl.dot(q, k, qk)
    return qk


@triton.jit
def _pv(p, v_view, acc, c: tl.constexpr, BLOCK_N: tl.constexpr, DV: tl.constexpr):
    return tl.dot(p, tlx.local_load(tlx.local_slice(v_view, [0, c * DV], [BLOCK_N, DV])), acc)


@triton.jit
def _store_out(o_base, acc, offs_m, stride_om, seq_len, c: tl.constexpr, DV: tl.constexpr):
    offs_d = c * DV + tl.arange(0, DV)
    tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :], acc.to(o_base.dtype.element_ty),
             mask=offs_m[:, None] < seq_len)


@triton.jit
def _silu(qk, alpha, scale, SCALE_TYPE: tl.constexpr):
    qk = qk * alpha
    silu = fast_dividef(qk, 1.0 + fast_expf(-qk))
    if SCALE_TYPE == "dynamic":
        return silu * scale[:, None]
    else:
        return silu * scale


@triton.jit
def _hstu_fwd_kernel(Q, K, V, Out, seq_offsets, num_targets, attn_scale, stride_qm, stride_qh, stride_kn, stride_kh,
                     stride_vn, stride_vh, stride_om, alpha, max_seq_len, H, num_m, HEAD_DIM: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr, QK_SPLIT: tl.constexpr,
                     PV_SPLIT: tl.constexpr, HAS_TARGETS: tl.constexpr, SCALE_TYPE: tl.constexpr):
    SUB_ROWS: tl.constexpr = 1024 // HEAD_DIM
    DV: tl.constexpr = HEAD_DIM // PV_SPLIT
    pid_m = num_m - 1 - tl.program_id(0)
    off_hz = tl.program_id(1)
    z = off_hz // H
    h = off_hz % H
    seq_start = tl.load(seq_offsets + z)
    seq_len = (tl.load(seq_offsets + z + 1) - seq_start).to(tl.int32)
    m0 = pid_m * BLOCK_M
    if m0 >= seq_len:
        return
    if HAS_TARGETS:
        n_history = seq_len - tl.load(num_targets + z).to(tl.int32)
    else:
        n_history = seq_len
    seq_start = seq_start.to(tl.int64)
    h64 = h.to(tl.int64)

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, SUB_ROWS)
    offs_d = tl.arange(0, HEAD_DIM)
    q_base = Q + seq_start * stride_qm + h64 * stride_qh
    k_base = K + seq_start * stride_kn + h64 * stride_kh
    v_base = V + seq_start * stride_vn + h64 * stride_vh
    k_offs = offs_r[:, None] * stride_kn + offs_d[None, :]
    v_offs = offs_r[:, None] * stride_vn + offs_d[None, :]

    S: tl.constexpr = 3 + HEAD_DIM // 128
    q_buf = tlx.local_alloc((BLOCK_M, HEAD_DIM), Q.dtype.element_ty, 1, layout=tlx.swizzled_layout(3, 3, S))
    k_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), K.dtype.element_ty, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    v_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), V.dtype.element_ty, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    q_view = tlx.local_view(q_buf, 0)

    hi = tl.minimum(m0 + BLOCK_M, seq_len)
    n_blocks = tl.cdiv(hi, BLOCK_N)
    last_n = (n_blocks - 1) * BLOCK_N
    # Blocks [0, full_blocks) are visible to every row of the tile.
    full_blocks = tl.minimum(m0, n_history) // BLOCK_N

    tlx.async_load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], q_view, mask=offs_m[:, None] < seq_len)
    tlx.async_load_commit_group()
    for s in tl.static_range(NUM_STAGES):
        _issue_kv_load(k_base, k_offs, k_buf, s, s * BLOCK_N, stride_kn, offs_r, last_n, seq_len, BLOCK_N, HEAD_DIM,
                       SUB_ROWS)
        _issue_kv_load(v_base, v_offs, v_buf, s, s * BLOCK_N, stride_vn, offs_r, last_n, seq_len, BLOCK_N, HEAD_DIM,
                       SUB_ROWS)

    acc0 = tl.zeros([BLOCK_M, DV], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 1 else None
    ci = tl.minimum(offs_m, n_history)
    if SCALE_TYPE == "none":
        scale = 1.0 / max_seq_len
    elif SCALE_TYPE == "scalar":
        scale = tl.load(attn_scale).to(tl.float32)
    else:
        scale = tl.load(attn_scale + seq_start + offs_m, mask=offs_m < seq_len).to(tl.float32)

    PENDING: tl.constexpr = 2 * NUM_STAGES - 1
    for j in tl.range(0, n_blocks, num_stages=1):
        slot = j % NUM_STAGES
        start_n = j * BLOCK_N
        refill_n = start_n + NUM_STAGES * BLOCK_N

        tlx.async_load_wait_group(PENDING)
        qk = _qk(q_view, tlx.local_view(k_buf, slot), BLOCK_M, BLOCK_N, HEAD_DIM, QK_SPLIT)
        _issue_kv_load(k_base, k_offs, k_buf, slot, refill_n, stride_kn, offs_r, last_n, seq_len, BLOCK_N, HEAD_DIM,
                       SUB_ROWS)
        act = _silu(qk, alpha, scale, SCALE_TYPE)
        if j >= full_blocks:
            cols = start_n + offs_n
            cj = tl.minimum(cols, n_history)
            valid = (cj[None, :] < ci[:, None]) | (cols[None, :] == offs_m[:, None])
            act = tl.where(valid, act, 0.0)
        p = act.to(v_buf.dtype)

        tlx.async_load_wait_group(PENDING)
        v_view = tlx.local_view(v_buf, slot)
        acc0 = _pv(p, v_view, acc0, 0, BLOCK_N, DV)
        if PV_SPLIT > 1:
            acc1 = _pv(p, v_view, acc1, 1, BLOCK_N, DV)
        _issue_kv_load(v_base, v_offs, v_buf, slot, refill_n, stride_vn, offs_r, last_n, seq_len, BLOCK_N, HEAD_DIM,
                       SUB_ROWS)
    tlx.async_load_wait_group(0)

    o_base = Out + seq_start * stride_om + h64 * HEAD_DIM
    _store_out(o_base, acc0, offs_m, stride_om, seq_len, 0, DV)
    if PV_SPLIT > 1:
        _store_out(o_base, acc1, offs_m, stride_om, seq_len, 1, DV)


def _forward(q, k, v, seq_offsets, max_seq_len, alpha, attn_scale, num_targets):
    L, H, D = q.shape
    out = torch.empty((L, H, D), dtype=v.dtype, device=v.device)
    if L == 0:
        return out
    scale_type = "none" if attn_scale is None else "scalar" if attn_scale.ndim == 0 else "dynamic"
    config = dict(_FWD_CONFIG)
    num_warps = config.pop("num_warps")
    num_m = triton.cdiv(max_seq_len, config["BLOCK_M"])
    _hstu_fwd_kernel[(num_m, (seq_offsets.numel() - 1) * H)](q, k, v, out, seq_offsets, num_targets, attn_scale,
                                                             q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                                                             v.stride(0), v.stride(1), H * D, alpha, max_seq_len, H,
                                                             num_m, HEAD_DIM=D, HAS_TARGETS=num_targets is not None,
                                                             SCALE_TYPE=scale_type, num_warps=num_warps, num_stages=1,
                                                             **config)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Envelope and entry points
# ---------------------------------------------------------------------------------------------------------------


def _check(q, k, v, seq_offsets, max_seq_len, alpha, causal, attn_scale, num_targets, max_attn_len, contextual_seq_len):
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, seq_offsets)):
        raise InvalidInput("sm80 hstu_attn_dev expects tensor q, k, v and seq_offsets")
    if not causal:
        raise InvalidInput("sm80 hstu_attn_dev is causal-only; causal=False is not implemented")
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape:
        raise InvalidInput("sm80 hstu_attn_dev expects q, k and v of one (total_tokens, H, D) shape (no GQA, value dim "
                           f"= head dim); got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    L, H, D = q.shape
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise InvalidInput("sm80 hstu_attn_dev expects q, k and v of one dtype")
    if D not in (64, 128):
        raise InvalidInput(f"sm80 hstu_attn_dev supports head dim 64 or 128; got {D}")
    if q.stride(2) != 1 or k.stride(2) != 1 or v.stride(2) != 1:
        raise InvalidInput("sm80 hstu_attn_dev expects unit-stride head dims")
    if (seq_offsets.ndim != 1 or seq_offsets.numel() < 2 or seq_offsets.dtype not in (torch.int32, torch.int64)):
        raise InvalidInput("sm80 hstu_attn_dev expects int32 or int64 (B + 1,) seq_offsets with B >= 1")
    Z = seq_offsets.numel() - 1
    if num_targets is not None and (not isinstance(num_targets, torch.Tensor) or num_targets.shape != (Z, )
                                    or num_targets.dtype not in (torch.int32, torch.int64)):
        raise InvalidInput(f"sm80 hstu_attn_dev expects integer ({Z},) num_targets")
    if attn_scale is not None and (not attn_scale.is_floating_point()
                                   or not (attn_scale.ndim == 0 or attn_scale.shape == (L, ))):
        raise InvalidInput("sm80 hstu_attn_dev supports a 0-dim or per-token (L,) floating attn_scale")
    # The kernels index these with raw pointer arithmetic, so a strided view would read the wrong elements.
    if (seq_offsets.stride(0) != 1 or (num_targets is not None and num_targets.stride(0) != 1)
            or (attn_scale is not None and attn_scale.ndim == 1 and attn_scale.stride(0) != 1)):
        raise InvalidInput("sm80 hstu_attn_dev expects contiguous seq_offsets, num_targets and per-token attn_scale")
    if max_attn_len or contextual_seq_len:
        raise InvalidInput("sm80 hstu_attn_dev does not support max_attn_len or contextual_seq_len")
    if not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise InvalidInput(f"sm80 hstu_attn_dev expects a positive integer max_seq_len; got {max_seq_len!r}")
    if not 0 < alpha < float("inf"):
        raise InvalidInput(f"sm80 hstu_attn_dev expects a positive finite alpha; got {alpha!r}")
    # Row offsets within a sequence are 32-bit.
    if (max_seq_len + 256) * max(q.stride(0), k.stride(0), v.stride(0), H * D) >= 2**31:
        raise InvalidInput("sm80 hstu_attn_dev needs (max_seq_len + 256) * row stride below 2**31")
    tensors = [k, v, seq_offsets] + [t for t in (num_targets, attn_scale) if t is not None]
    if any(t.device != q.device for t in tensors):
        raise InvalidInput("sm80 hstu_attn_dev expects all tensors on one device")


def hstu_attn(q, k, v, seq_offsets, max_seq_len, alpha, causal=True, attn_scale=None, num_targets=None, max_attn_len=0,
              contextual_seq_len=0, *, space="full"):
    """HSTU ragged attention forward on Ampere.

    BF16 MHA with q, k and v of one ``(total_tokens, H, D)`` shape and unit-stride head dims (other strides are free),
    causal, D 64 or 128, ``num_targets`` optional, ``attn_scale`` None (``1 / max_seq_len``), 0-dim or per-token
    ``(total_tokens,)``, and ``max_attn_len = contextual_seq_len = 0``. Other inputs raise ``InvalidInput``.

    Forward only: this entry has no backward, so a call that requires a gradient raises ``UnsupportedBackward``.
    The output is deterministic and batch invariant. There is one configuration, so "full" and "smoke" are the same
    space.
    """
    if space not in ("full", "smoke"):
        raise InvalidInput(f"sm80 hstu_attn_dev does not provide space={space!r}; it offers 'full' and 'smoke'")
    _check(q, k, v, seq_offsets, max_seq_len, alpha, causal, attn_scale, num_targets, max_attn_len, contextual_seq_len)
    with torch.cuda.device(q.device):
        return _forward(q, k, v, seq_offsets, max_seq_len, float(alpha), attn_scale, num_targets)
