"""Ampere (sm80) variable-length Flash Attention forward for ``tlx.ops``.

Packed ``(tokens, heads, HEAD_DIM)`` sequences run the dense sm80 kernel's
cp.async/ldmatrix/mma.sync tile loop (``flash_attn/sm80.py``) on per-sequence
base pointers:

* One CTA owns one BLOCK_M query tile of one (sequence, head) and visits only
  the KV blocks its rows can see. Tiles past a sequence's query length exit.
* Causal masking and sliding windows are one band, bottom-right aligned: query
  ``i`` sees keys ``i + d - left <= j <= i + d + right`` with
  ``d = k_len - q_len``. Only the band's edge blocks and a ragged last block are
  masked, behind a uniform branch. A row that sees no key returns zeros.
* Serving batches of a few sequences with two heads launch fewer tiles than
  the CTA slots of the GPU. ``NUM_SPLITS`` then splits each tile's KV range;
  every split writes an FP32 partial output and its log2-sum-exp, and a second
  kernel merges them.
"""

import functools
import math

import torch

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from torch._library.triton import wrap_triton
from torch._subclasses.fake_tensor import FakeTensor

from ..flash_attn.sm80 import _issue_kv_load, _pv, _qk, _store_chunk

BLOCK_M = 128
BLOCK_N = 64
# Two CTAs fit on an SM at 64KB of shared memory and up to 255 registers per thread.
CTAS_PER_SM = 2
MAX_SPLITS = 8
# Splitting stops paying once a split would own fewer KV blocks than this.
MIN_BLOCKS_PER_SPLIT = 4
# Stands in for an unbounded window side; larger than any 32-bit sequence offset used below.
_UNBOUNDED = 2**30


@triton.jit
def _varlen_fwd(Q, K, V, Out, OPart, LsePart, cu_seqlens_q, cu_seqlens_k, stride_qt, stride_qh, stride_kt, stride_kh,
                stride_vt, stride_vh, stride_ot, stride_oh, tokens_q, heads, num_m, group, qk_scale, window_left,
                window_right, HEAD_DIM: tl.constexpr, BANDED: tl.constexpr, BLOCK_M: tl.constexpr,
                BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr, QK_SPLIT: tl.constexpr, PV_SPLIT: tl.constexpr,
                NUM_SPLITS: tl.constexpr, LAZY: tl.constexpr):
    SUB_ROWS: tl.constexpr = 1024 // HEAD_DIM
    DV: tl.constexpr = HEAD_DIM // PV_SPLIT
    h = tl.program_id(1)
    b = tl.program_id(2) // NUM_SPLITS
    split = tl.program_id(2) % NUM_SPLITS
    # Banded tiles grow with their row index, so the heaviest launch first.
    start_m = num_m - 1 - tl.program_id(0) if BANDED else tl.program_id(0)
    q_start = tl.load(cu_seqlens_q + b)
    q_len = tl.load(cu_seqlens_q + b + 1) - q_start
    m0 = start_m * BLOCK_M
    if m0 >= q_len:
        return
    k_start = tl.load(cu_seqlens_k + b)
    k_len = tl.load(cu_seqlens_k + b + 1) - k_start
    d = k_len - q_len

    n_lo = 0
    n_hi = k_len
    if BANDED:
        n_lo = tl.maximum(m0 + d - window_left, 0)
        n_hi = tl.minimum(m0 + BLOCK_M + d + window_right, k_len)
    blk_lo = n_lo // BLOCK_N
    blk_hi = tl.maximum(tl.cdiv(tl.maximum(n_hi, 0), BLOCK_N), blk_lo)
    if NUM_SPLITS > 1:
        per_split = tl.cdiv(blk_hi - blk_lo, NUM_SPLITS)
        blk_lo = blk_lo + split * per_split
        blk_hi = tl.maximum(tl.minimum(blk_lo + per_split, blk_hi), blk_lo)
    # Blocks in [full_lo, full_hi) lie inside every row's band; the rest need the band mask.
    full_lo = 0
    full_hi = blk_hi
    if BANDED:
        full_lo = tl.cdiv(tl.maximum(m0 + BLOCK_M - 1 + d - window_left, 0), BLOCK_N)
        full_hi = tl.maximum(m0 + d + window_right + 1, 0) // BLOCK_N

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, SUB_ROWS)
    offs_d = tl.arange(0, HEAD_DIM)
    kv_h = h // group
    q_base = Q + q_start.to(tl.int64) * stride_qt + h * stride_qh
    k_base = K + k_start.to(tl.int64) * stride_kt + kv_h * stride_kh
    v_base = V + k_start.to(tl.int64) * stride_vt + kv_h * stride_vh
    k_offs = offs_r[:, None] * stride_kt + offs_d[None, :]
    v_offs = offs_r[:, None] * stride_vt + offs_d[None, :]

    S: tl.constexpr = 3 + HEAD_DIM // 128
    q_buf = tlx.local_alloc((BLOCK_M, HEAD_DIM), Q.dtype.element_ty, 1, layout=tlx.swizzled_layout(3, 3, S))
    k_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), K.dtype.element_ty, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    v_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), V.dtype.element_ty, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    q_view = tlx.local_view(q_buf, 0)
    last_n = (tl.cdiv(tl.maximum(k_len, 1), BLOCK_N) - 1) * BLOCK_N

    tlx.async_load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :], q_view, mask=offs_m[:, None] < q_len)
    tlx.async_load_commit_group()
    for s in tl.static_range(NUM_STAGES):
        start = (blk_lo + s) * BLOCK_N
        _issue_kv_load(k_base, k_offs, k_buf, s, start, stride_kt, offs_r, last_n, k_len, BLOCK_N, HEAD_DIM, SUB_ROWS,
                       False)
        _issue_kv_load(v_base, v_offs, v_buf, s, start, stride_vt, offs_r, last_n, k_len, BLOCK_N, HEAD_DIM, SUB_ROWS,
                       False)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, DV], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 1 else None
    acc2 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 2 else None
    acc3 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 2 else None

    PENDING: tl.constexpr = 2 * NUM_STAGES - 1
    for j in tl.range(blk_lo, blk_hi, num_stages=1):
        slot = (j - blk_lo) % NUM_STAGES
        start_n = j * BLOCK_N
        refill_n = start_n + NUM_STAGES * BLOCK_N

        tlx.async_load_wait_group(PENDING)
        qk = _qk(q_view, tlx.local_view(k_buf, slot), BLOCK_M, BLOCK_N, HEAD_DIM, QK_SPLIT)
        _issue_kv_load(k_base, k_offs, k_buf, slot, refill_n, stride_kt, offs_r, last_n, k_len, BLOCK_N, HEAD_DIM,
                       SUB_ROWS, False)

        if j < full_lo or j >= full_hi or start_n + BLOCK_N > k_len:
            keys = start_n + offs_n[None, :]
            visible = keys < k_len
            if BANDED:
                diag = offs_m[:, None] + d
                visible = visible & (keys >= diag - window_left) & (keys <= diag + window_right)
            qk = tl.where(visible, qk, float("-inf"))
        if LAZY:
            # As in the dense kernel: rescale only when some row's max grows by more than 8 (log2).
            m_new = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            if tl.max((m_new > m_i + 8.0).to(tl.int32), 0) > 0:
                alpha = tl.math.exp2(m_i - m_new)
                l_i = l_i * alpha
                acc0 = acc0 * alpha[:, None]
                if PV_SPLIT > 1:
                    acc1 = acc1 * alpha[:, None]
                if PV_SPLIT > 2:
                    acc2 = acc2 * alpha[:, None]
                    acc3 = acc3 * alpha[:, None]
                m_i = m_new
            p = tl.math.exp2(qk * qk_scale - m_i[:, None])
            l_i += tl.sum(p, 1)
            alpha = None
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            # A banded row may see no key yet; a zero reference keeps its p and alpha at 0 instead of NaN.
            m_ref = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.math.exp2(qk * qk_scale - m_ref[:, None])
            alpha = tl.math.exp2(m_i - m_ref)
            l_i = l_i * alpha + tl.sum(p, 1)
            m_i = m_ij
        p = p.to(v_buf.dtype)

        tlx.async_load_wait_group(PENDING)
        v_view = tlx.local_view(v_buf, slot)
        if not LAZY:
            acc0 = acc0 * alpha[:, None]
            if PV_SPLIT > 1:
                acc1 = acc1 * alpha[:, None]
            if PV_SPLIT > 2:
                acc2 = acc2 * alpha[:, None]
                acc3 = acc3 * alpha[:, None]
        acc0 = _pv(p, v_view, acc0, 0, BLOCK_N, DV)
        if PV_SPLIT > 1:
            acc1 = _pv(p, v_view, acc1, 1, BLOCK_N, DV)
        if PV_SPLIT > 2:
            acc2 = _pv(p, v_view, acc2, 2, BLOCK_N, DV)
            acc3 = _pv(p, v_view, acc3, 3, BLOCK_N, DV)
        _issue_kv_load(v_base, v_offs, v_buf, slot, refill_n, stride_vt, offs_r, last_n, k_len, BLOCK_N, HEAD_DIM,
                       SUB_ROWS, False)
    tlx.async_load_wait_group(0)

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    if NUM_SPLITS == 1:
        o_base = Out + q_start.to(tl.int64) * stride_ot + h * stride_oh
        o_stride = stride_ot
    else:
        part_row = (split * tokens_q + q_start).to(tl.int64) * heads + h
        o_base = OPart + part_row * HEAD_DIM
        o_stride = heads * HEAD_DIM
        lse = tl.where(l_i == 0.0, float("-inf"), m_i + tl.math.log2(l_safe))
        tl.store(LsePart + part_row + offs_m * heads, lse, mask=offs_m < q_len)
    _store_chunk(Out if NUM_SPLITS == 1 else OPart, o_base, acc0, l_safe, offs_m, o_stride, q_len, 0, DV)
    if PV_SPLIT > 1:
        _store_chunk(Out if NUM_SPLITS == 1 else OPart, o_base, acc1, l_safe, offs_m, o_stride, q_len, 1, DV)
    if PV_SPLIT > 2:
        _store_chunk(Out if NUM_SPLITS == 1 else OPart, o_base, acc2, l_safe, offs_m, o_stride, q_len, 2, DV)
        _store_chunk(Out if NUM_SPLITS == 1 else OPart, o_base, acc3, l_safe, offs_m, o_stride, q_len, 3, DV)


@triton.jit
def _combine(OPart, LsePart, Out, tokens_q, heads, stride_ot, stride_oh, HEAD_DIM: tl.constexpr,
             NUM_SPLITS: tl.constexpr, BLOCK_T: tl.constexpr):
    h = tl.program_id(1)
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, HEAD_DIM)
    t_mask = offs_t < tokens_q
    rows = offs_t.to(tl.int64) * heads + h
    split_rows = tokens_q.to(tl.int64) * heads
    lse_max = tl.full([BLOCK_T], float("-inf"), dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        lse_max = tl.maximum(lse_max, tl.load(LsePart + s * split_rows + rows, mask=t_mask, other=float("-inf")))
    lse_ref = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    acc = tl.zeros([BLOCK_T, HEAD_DIM], dtype=tl.float32)
    w_sum = tl.zeros([BLOCK_T], dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        w = tl.math.exp2(tl.load(LsePart + s * split_rows + rows, mask=t_mask, other=float("-inf")) - lse_ref)
        o = tl.load(OPart + (s * split_rows + rows)[:, None] * HEAD_DIM + offs_d[None, :], mask=t_mask[:, None],
                    other=0.0)
        acc += w[:, None] * o
        w_sum += w
    out = acc / tl.where(w_sum == 0.0, 1.0, w_sum)[:, None]
    tl.store(Out + offs_t.to(tl.int64)[:, None] * stride_ot + h * stride_oh + offs_d[None, :],
             out.to(Out.dtype.element_ty), mask=t_mask[:, None])


def _launcher(kernel):
    # wrap_triton lets torch.compile and AOTInductor trace the launch, but costs ~0.5ms of CPU per eager launch.
    return wrap_triton(kernel) if torch.compiler.is_compiling() else kernel


@functools.lru_cache(maxsize=None)
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def num_splits(tiles, kv_blocks, slots):
    """KV splits for a launch of ``tiles`` query tiles over ``slots`` CTA slots.

    ``tiles`` counts query tiles from ``max_seqlen_q``, so shorter sequences leave an underfilled launch emptier
    still; it therefore splits at least twice, then takes the fewest splits whose wave efficiency is within 85% of
    the best, as flash-attn's heuristic does.
    """
    if tiles >= slots:
        return 1
    effs = {}
    for s in range(2, MAX_SPLITS + 1):
        if math.ceil(kv_blocks / s) < MIN_BLOCKS_PER_SPLIT:
            break
        ctas = tiles * s
        effs[s] = ctas / (math.ceil(ctas / slots) * slots)
    if not effs:
        return 1
    best = max(effs.values())
    return min(s for s, e in effs.items() if e >= 0.85 * best)


def flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, sm_scale, causal, *, max_seqlen_k,
                      window_size):
    """Launch the forward; inputs are validated by ``tlx.ops.flash_attn_varlen``."""
    if isinstance(q, FakeTensor):
        return torch.empty_like(q)
    tokens_q, heads, head_dim = q.shape
    batch = cu_seqlens_q.shape[0] - 1
    if sm_scale is None:
        sm_scale = head_dim**-0.5
    # Offsets inside one sequence are 32-bit; bound them by the whole packed tensor.
    if any((t.shape[0] + BLOCK_M) * t.stride(0) >= 2**31 for t in (q, k, v)):
        raise ValueError("sm80 flash_attn_varlen requires packed tensors with fewer than 2**31 elements")
    out = torch.empty_like(q)
    num_m = triton.cdiv(max_seqlen_q, BLOCK_M)
    if tokens_q == 0 or batch == 0 or num_m == 0:
        return out
    left, right = window_size
    if causal:
        right = 0
    banded = left >= 0 or right >= 0
    left = _UNBOUNDED if left < 0 else left
    right = _UNBOUNDED if right < 0 else right
    if head_dim == 128:
        qk_split, pv_split, stages = 4, 2, 1
    else:
        qk_split, pv_split, stages = 2, 1, 2
    # Lazy rescaling spills next to the band mask, as it does next to the dense causal mask.
    lazy = not banded
    kv_span = max_seqlen_k if not banded else min(max_seqlen_k, BLOCK_M + left + right)
    splits = num_splits(num_m * batch * heads, triton.cdiv(max(kv_span, 1), BLOCK_N), CTAS_PER_SM * _num_sms(q.device))
    if splits > 1:
        o_part = torch.empty((splits, tokens_q, heads, head_dim), device=q.device, dtype=torch.float32)
        lse_part = torch.empty((splits, tokens_q, heads), device=q.device, dtype=torch.float32)
    else:
        o_part = lse_part = out
    grid = (num_m, heads, batch * splits)
    _launcher(_varlen_fwd)[grid](q, k, v, out, o_part, lse_part, cu_seqlens_q, cu_seqlens_k, q.stride(0), q.stride(1),
                                 k.stride(0), k.stride(1), v.stride(0), v.stride(1), out.stride(0), out.stride(1),
                                 tokens_q, heads, num_m, heads // k.shape[1], sm_scale * 1.44269504089, left, right,
                                 HEAD_DIM=head_dim, BANDED=banded, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, NUM_STAGES=stages,
                                 QK_SPLIT=qk_split, PV_SPLIT=pv_split, NUM_SPLITS=splits, LAZY=lazy, num_warps=4,
                                 num_stages=1)
    if splits > 1:
        block_t = 32
        grid = (triton.cdiv(tokens_q, block_t), heads)
        _launcher(_combine)[grid](o_part, lse_part, out, tokens_q, heads, out.stride(0), out.stride(1),
                                  HEAD_DIM=head_dim, NUM_SPLITS=splits, BLOCK_T=block_t, num_warps=4)
    return out
