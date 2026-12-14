"""Ampere (sm80) Flash Attention forward for ``tlx.ops``.

There is no TMA, wgmma or warp specialization on sm80, so the schedule is
built from cp.async, ldmatrix and mma.sync:

* K and V each stream through a ``NUM_STAGES``-slot shared-memory ring. Every
  tile is its own cp.async commit group, so QK^T waits only for K_j and PV only
  for V_j. A slot is refilled with block j + NUM_STAGES as soon as block j has
  been read from it, so one slot already overlaps the next tile's load with a
  whole QK^T/softmax/PV step, as FA2 does. Keeping shared memory at 64KB at
  BLOCK_N=64 lets two CTAs share an SM.
* Each K/V tile is loaded as row slices of SUB_ROWS rows, where one slice gives
  every thread exactly one 16-byte vector. Only one offset register per tensor
  stays live and the slice's row offset is a uniform scalar; loading the whole
  tile at once keeps one offset (or 64-bit pointer) per vector live and spills.
* Q stays in shared memory and is re-read every iteration rather than held in
  registers. ``QK_SPLIT`` splits the QK^T reduction and ``PV_SPLIT`` splits the
  output accumulator along the head dimension, so only a slice of Q/K/V
  fragments is live at a time.
* ``LAZY`` keeps a stale row max until some row's max grows by more than 8
  (log2), so most iterations skip rescaling the accumulator. The decision is
  CTA-uniform; P stays below 256, which 16-bit types hold.
* Causal attention runs one loop and masks only from the first diagonal block
  on, behind a uniform branch; a second loop for the diagonal costs about 6% at
  D128. Query tiles launch heaviest first within each head, which keeps a
  head's K/V shared in L2 by the CTAs running at the same time.
"""

import math

import torch

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..._catalog import InvalidInput

_SMEM_BYTES = 166912


@triton.jit
def _issue_kv_load(base, offs, buf, slot, start_n, stride_n, offs_r, last_n, N_KV, BLOCK_N: tl.constexpr,
                   HEAD_DIM: tl.constexpr, SUB_ROWS: tl.constexpr, EVEN_N: tl.constexpr):
    dst = tlx.local_view(buf, slot)
    # Pipeline-tail refills are clamped onto the last block: in bounds, never consumed.
    start_n = tl.minimum(start_n, last_n)
    if EVEN_N or start_n < last_n:
        for r in tl.static_range(0, BLOCK_N, SUB_ROWS):
            # Offsets stay 32-bit until the final add, so no per-vector 64-bit address is loop invariant.
            tlx.async_load(base + (offs + (start_n + r) * stride_n), tlx.local_slice(dst, [r, 0], [SUB_ROWS, HEAD_DIM]))
    else:
        # Only the last block of a ragged KV length needs a mask.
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
    v = tlx.local_load(tlx.local_slice(v_view, [0, c * DV], [BLOCK_N, DV]))
    return tl.dot(p, v, acc)


@triton.jit
def _store_chunk(Out, o_base, acc, l_i, offs_m, stride_om, N_Q, c: tl.constexpr, DV: tl.constexpr):
    offs_d = c * DV + tl.arange(0, DV)
    o = acc / l_i[:, None]
    ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :]
    tl.store(ptrs, o.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_Q)


@triton.jit
def _attn_fwd_sm80(
    Q,
    K,
    V,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_vz,
    stride_vh,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_om,
    H,
    N_Q,
    N_KV,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    QK_SPLIT: tl.constexpr,
    PV_SPLIT: tl.constexpr,
    EVEN_N: tl.constexpr,
    LAZY: tl.constexpr,
):
    tl.static_assert(PV_SPLIT == 1 or PV_SPLIT == 2 or PV_SPLIT == 4)
    tl.static_assert(HEAD_DIM == 64 or HEAD_DIM == 128)
    # One 16B vector per thread at 4 warps; any warp count stays correct.
    SUB_ROWS: tl.constexpr = 1024 // HEAD_DIM
    tl.static_assert(BLOCK_N % SUB_ROWS == 0)
    if IS_CAUSAL:
        tl.static_assert(BLOCK_M % BLOCK_N == 0)
        start_m = tl.num_programs(0) - 1 - tl.program_id(0)
    else:
        start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = (off_hz // H).to(tl.int64)
    off_h = (off_hz % H).to(tl.int64)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_r = tl.arange(0, SUB_ROWS)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
    k_base = K + off_z * stride_kz + off_h * stride_kh
    v_base = V + off_z * stride_vz + off_h * stride_vh
    k_offs = offs_r[:, None] * stride_kn + offs_d[None, :]
    v_offs = offs_r[:, None] * stride_vn + offs_d[None, :]

    # CuTe Swizzle<3,3,S>: the 16B column index of a 2-byte row is XOR-ed across 8 rows, which keeps cp.async
    # stores and ldmatrix reads conflict-free. S = log2(HEAD_DIM / 8) spans one row.
    S: tl.constexpr = 3 + HEAD_DIM // 128
    q_buf = tlx.local_alloc((BLOCK_M, HEAD_DIM), Q.dtype.element_ty, 1, layout=tlx.swizzled_layout(3, 3, S))
    k_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), K.dtype.element_ty, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    v_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), V.dtype.element_ty, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    q_view = tlx.local_view(q_buf, 0)
    last_n = (tl.cdiv(N_KV, BLOCK_N) - 1) * BLOCK_N

    # Q gets its own group, ahead of the K/V prologue.
    tlx.async_load(q_ptrs, q_view, mask=offs_m[:, None] < N_Q)
    tlx.async_load_commit_group()
    for s in tl.static_range(NUM_STAGES):
        _issue_kv_load(k_base, k_offs, k_buf, s, s * BLOCK_N, stride_kn, offs_r, last_n, N_KV, BLOCK_N, HEAD_DIM,
                       SUB_ROWS, EVEN_N)
        _issue_kv_load(v_base, v_offs, v_buf, s, s * BLOCK_N, stride_vn, offs_r, last_n, N_KV, BLOCK_N, HEAD_DIM,
                       SUB_ROWS, EVEN_N)

    DV: tl.constexpr = HEAD_DIM // PV_SPLIT
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, DV], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 1 else None
    acc2 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 2 else None
    acc3 = tl.zeros([BLOCK_M, DV], dtype=tl.float32) if PV_SPLIT > 2 else None
    qk_scale = sm_scale * 1.44269504089

    n_blocks = tl.cdiv(N_KV, BLOCK_N)
    if IS_CAUSAL:
        mask_from = start_m * (BLOCK_M // BLOCK_N)
        n_blocks = tl.minimum(mask_from + BLOCK_M // BLOCK_N, n_blocks)

    # Groups younger than K_j at its wait: V_j and the NUM_STAGES - 1 pairs after it. After K_{j+S} is issued
    # the same count is younger than V_j.
    PENDING: tl.constexpr = 2 * NUM_STAGES - 1
    for j in tl.range(0, n_blocks, num_stages=1):
        slot = j % NUM_STAGES
        start_n = j * BLOCK_N
        refill_n = start_n + NUM_STAGES * BLOCK_N

        tlx.async_load_wait_group(PENDING)
        qk = _qk(q_view, tlx.local_view(k_buf, slot), BLOCK_M, BLOCK_N, HEAD_DIM, QK_SPLIT)
        _issue_kv_load(k_base, k_offs, k_buf, slot, refill_n, stride_kn, offs_r, last_n, N_KV, BLOCK_N, HEAD_DIM,
                       SUB_ROWS, EVEN_N)

        if IS_CAUSAL:
            if j >= mask_from:
                qk = tl.where(offs_m[:, None] >= (start_n + offs_n[None, :]), qk, float("-inf"))
        if not EVEN_N:
            if start_n == last_n:
                qk = tl.where((start_n + offs_n[None, :]) < N_KV, qk, float("-inf"))
        if LAZY:
            # Rescale only when some row's max grows by more than 8 (log2), which keeps p <= 256 safe in 16 bits.
            # The decision is CTA-uniform, so most iterations skip the accumulator multiply.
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
            p = tl.math.exp2(qk * qk_scale - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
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
        _issue_kv_load(v_base, v_offs, v_buf, slot, refill_n, stride_vn, offs_r, last_n, N_KV, BLOCK_N, HEAD_DIM,
                       SUB_ROWS, EVEN_N)
    tlx.async_load_wait_group(0)

    o_base = Out + off_z * stride_oz + off_h * stride_oh
    _store_chunk(Out, o_base, acc0, l_i, offs_m, stride_om, N_Q, 0, DV)
    if PV_SPLIT > 1:
        _store_chunk(Out, o_base, acc1, l_i, offs_m, stride_om, N_Q, 1, DV)
    if PV_SPLIT > 2:
        _store_chunk(Out, o_base, acc2, l_i, offs_m, stride_om, N_Q, 2, DV)
        _store_chunk(Out, o_base, acc3, l_i, offs_m, stride_om, N_Q, 3, DV)


def _config(block_m, block_n, stages, qk_split, pv_split, lazy=False, num_warps=4):
    return triton.Config(
        {
            "BLOCK_M": block_m, "BLOCK_N": block_n, "NUM_STAGES": stages, "QK_SPLIT": qk_split, "PV_SPLIT": pv_split,
            "LAZY": lazy
        }, num_warps=num_warps, num_stages=1)


# 8 warps and BLOCK_M=64 never won a sweep on A100.
_CONFIGS = [
    _config(128, block_n, stages, qk_split, pv_split, lazy)
    for block_n in (32, 64, 128)
    for stages in (1, 2)
    for qk_split in (1, 2, 4)
    for pv_split in (1, 2, 4)
    for lazy in (False, True)
]


def _smem_bytes(config, head_dim, elem_bytes):
    kw = config.kwargs
    return (kw["BLOCK_M"] + 2 * kw["NUM_STAGES"] * kw["BLOCK_N"]) * head_dim * elem_bytes


def _prune_configs(configs, named_args, **kwargs):
    head_dim = kwargs["HEAD_DIM"]
    elem_bytes = named_args["Q"].element_size()

    def keep(c):
        fits = _smem_bytes(c, head_dim, elem_bytes) <= _SMEM_BYTES
        wide = head_dim // c.kwargs["QK_SPLIT"] >= 16 and head_dim // c.kwargs["PV_SPLIT"] >= 16
        # Lazy rescaling spills next to the causal mask branch, so causal only tunes eager configs.
        return fits and wide and not (kwargs["IS_CAUSAL"] and c.kwargs["LAZY"])

    return [c for c in configs if keep(c)]


def heuristic_config(head_dim, causal, seqlen_k):
    """Best measured config on A100."""
    if head_dim > 64:
        # Lazy rescaling is +3% noncausal; next to the causal mask branch it spills and loses 15%.
        return _config(128, 64, 1, 4, 2, lazy=not causal)
    if causal:
        return _config(128, 64, 2, 1, 1)
    # The lazy config is 2-3% faster on whole KV blocks but loses 3% when the last block is ragged.
    return _config(128, 64, 2, 2, 1, lazy=True) if seqlen_k % 64 == 0 else _config(128, 64, 1, 2, 2)


_attn_fwd_heuristic = triton.heuristics({"EVEN_N": lambda a: a["N_KV"] % a["BLOCK_N"] == 0})(_attn_fwd_sm80)
_attn_fwd_autotuned = triton.autotune(configs=_CONFIGS, key=["N_Q", "N_KV", "HEAD_DIM", "IS_CAUSAL"],
                                      prune_configs_by={"early_config_prune": _prune_configs})(_attn_fwd_heuristic)


def _validate_inputs(q, k, v, causal, sm_scale, space):
    if space not in ("heuristic", "full", "smoke"):
        raise InvalidInput(f"sm80 flash_attn does not provide space={space!r}")
    if any(t.ndim != 4 for t in (q, k, v)):
        raise InvalidInput("sm80 flash_attn expects rank-4 BHSD tensors")
    if not q.is_cuda or any(t.device != q.device for t in (k, v)):
        raise InvalidInput("sm80 flash_attn expects Q/K/V on one GPU")
    if q.dtype not in (torch.float16, torch.bfloat16) or any(t.dtype != q.dtype for t in (k, v)):
        raise InvalidInput("sm80 flash_attn expects matching FP16 or BF16 dtypes")
    if q.shape[-1] not in (64, 128) or k.shape[:2] != q.shape[:2] or k.shape[-1] != q.shape[-1] or v.shape != k.shape:
        raise InvalidInput("sm80 flash_attn expects MHA with head dimension 64 or 128 and matching K/V shapes")
    if causal and q.shape[2] != k.shape[2]:
        raise InvalidInput("sm80 flash_attn supports causal attention only for equal Q and KV lengths")
    if any(min(t.shape) <= 0 for t in (q, k, v)):
        raise InvalidInput("sm80 flash_attn expects nonempty tensors")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise InvalidInput("sm80 flash_attn requires contiguous head dimensions")
    # Offsets within one (batch, head) are 32-bit.
    if any((t.shape[2] + 128) * t.stride(2) >= 2**31 for t in (q, k, v)):
        raise InvalidInput("sm80 flash_attn requires each head's sequence extent to fit in 32-bit element offsets")
    if not isinstance(sm_scale, (int, float)) or not math.isfinite(sm_scale) or sm_scale <= 0:
        raise InvalidInput("sm80 flash_attn requires a positive finite sm_scale")


def flash_attn(q, k, v, causal=False, sm_scale=None, *, space="heuristic"):
    """Dense BHSD MHA forward; output has the input shape and dtype.

    "heuristic" and "smoke" select one configuration without autotuning;
    "full" autotunes over the pruned `_CONFIGS` space per shape.
    """
    sm_scale = q.shape[-1]**-0.5 if sm_scale is None and q.ndim == 4 else sm_scale
    _validate_inputs(q, k, v, causal, sm_scale, space)
    batch, heads, n_q, head_dim = q.shape
    out = torch.empty_like(q)
    args = (q, k, v, out, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0),
            v.stride(1), v.stride(2), out.stride(0), out.stride(1), out.stride(2), heads, n_q, k.shape[2], sm_scale)
    grid = lambda meta: (triton.cdiv(n_q, meta["BLOCK_M"]), batch * heads)
    if space == "full":
        _attn_fwd_autotuned[grid](*args, HEAD_DIM=head_dim, IS_CAUSAL=causal)
    else:
        config = heuristic_config(head_dim, causal, k.shape[2])
        _attn_fwd_heuristic[grid](*args, HEAD_DIM=head_dim, IS_CAUSAL=causal, **config.all_kwargs())
    return out
