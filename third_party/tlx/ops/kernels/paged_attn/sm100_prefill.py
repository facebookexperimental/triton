"""Paged causal GQA prefill on Blackwell (sm100) for ``tlx.ops.paged_attention_prefill``.

The K/V pages of each sequence are gathered into packed (varlen) K/V and attended by the sm100
``flash_attn_varlen`` forward, whose bottom-right aligned causal mask matches the paged contract
(a sequence's query rows are the last of its keys). Any page size is accepted.
"""

import torch
import triton
import triton.language as tl

from ..flash_attn_varlen.sm100 import _band_bounds, _forward


@triton.jit  # pragma: no cover
def _gather_pages(SRC_K, SRC_V, DST_K, DST_V, TABLE, stride_tb, LENS, CU_K, BATCH, PAGE: tl.constexpr,
                  ROW: tl.constexpr, HEAD_DIM: tl.constexpr, K_BLOCK: tl.constexpr, K_ROW: tl.constexpr,
                  K_HEAD: tl.constexpr, V_BLOCK: tl.constexpr, V_ROW: tl.constexpr, V_HEAD: tl.constexpr,
                  BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr, TAIL: tl.constexpr):
    b = tl.program_id(1)
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_R)
    if b == BATCH:
        # Zero the rows a key tile may read past the last sequence: they would turn masked-out (zero) weights
        # into NaN if the buffer held NaN there.
        if tl.program_id(0) * BLOCK_T < TAIL:
            dst = (tl.load(CU_K + BATCH).to(tl.int64) + t) * ROW
            zero = tl.zeros([BLOCK_T, BLOCK_R], DST_K.dtype.element_ty)
            tl.store(DST_K + dst[:, None] + cols[None, :], zero, mask=cols[None, :] < ROW)
            tl.store(DST_V + dst[:, None] + cols[None, :], zero, mask=cols[None, :] < ROW)
        return
    length = tl.load(LENS + b)
    keep = t < length
    page = tl.load(TABLE + b.to(tl.int64) * stride_tb + t // PAGE, mask=keep, other=0).to(tl.int64)
    row = (t % PAGE).to(tl.int64)
    src_k = page * K_BLOCK + row * K_ROW
    src_v = page * V_BLOCK + row * V_ROW
    k_cols = cols
    if K_HEAD != HEAD_DIM:
        k_cols = (cols // HEAD_DIM) * K_HEAD + cols % HEAD_DIM
    v_cols = cols
    if V_HEAD != HEAD_DIM:
        v_cols = (cols // HEAD_DIM) * V_HEAD + cols % HEAD_DIM
    dst = (tl.load(CU_K + b).to(tl.int64) + t) * ROW
    m = keep[:, None] & (cols[None, :] < ROW)
    tl.store(DST_K + dst[:, None] + cols[None, :], tl.load(SRC_K + src_k[:, None] + k_cols[None, :], mask=m), mask=m)
    tl.store(DST_V + dst[:, None] + cols[None, :], tl.load(SRC_V + src_v[:, None] + v_cols[None, :], mask=m), mask=m)


def paged_attention_prefill(q, k, v, cu_q, used_k, tables, max_q, *, sm_scale, sliding_window, out, max_context_len,
                            k_descale=None, v_descale=None):
    if k_descale is not None or v_descale is not None:
        raise ValueError("sm100 paged prefill takes BF16/FP16 K/V")
    batch = used_k.shape[0]
    _, page, kv_heads, head_dim = k.shape
    cu_q, tables = cu_q.contiguous(), tables.contiguous()
    lens = used_k.to(torch.int32).contiguous()
    cu_k = torch.zeros(batch + 1, device=q.device, dtype=torch.int32)
    torch.cumsum(lens, 0, out=cu_k[1:])
    # An upper bound on the gathered rows keeps the host from reading the device lengths.
    tail = 128
    rows = batch * max_context_len + tail
    kf = torch.empty((rows, kv_heads, head_dim), device=q.device, dtype=k.dtype)
    vf = torch.empty_like(kf)
    block_t = 64
    row = kv_heads * head_dim
    _gather_pages[(max(triton.cdiv(max_context_len, block_t), tail // block_t),
                   batch + 1)](k, v, kf, vf, tables, tables.stride(0), lens, cu_k, batch, PAGE=page, ROW=row,
                               HEAD_DIM=head_dim, K_BLOCK=k.stride(0), K_ROW=k.stride(1), K_HEAD=k.stride(2),
                               V_BLOCK=v.stride(0), V_ROW=v.stride(1), V_HEAD=v.stride(2), BLOCK_T=block_t,
                               BLOCK_R=triton.next_power_of_2(row), TAIL=tail, num_warps=4)
    window = (sliding_window - 1, 0) if sliding_window > 0 else (-1, -1)
    left, right = _band_bounds(True, window)
    # Contiguous, not empty: a strided fallback seeded from out keeps the padding rows the kernel never writes.
    dst = out.contiguous()
    _forward(q.contiguous(), kf, vf, cu_q, cu_k, int(max_q), int(max_context_len), float(sm_scale), left, right,
             out=dst)
    if dst is not out:
        out.copy_(dst)
    return out
