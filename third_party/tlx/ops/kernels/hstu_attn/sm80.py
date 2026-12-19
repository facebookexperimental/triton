"""Ampere (sm80) ``tlx.ops.hstu_attn_dev`` and ``hstu_attn_dev_backward``.

HSTU self-attention over jagged BF16 ``(total_tokens, H, D)`` Q/K/V: ``out_i = sum_j act(alpha * q_i . k_j) v_j`` with
``act(x) = attn_scale * silu(x)`` over the causal mask, where the last ``num_targets`` tokens of a sequence see the
non-target tokens and themselves only, ``max_attn_len`` bounds the causal band, and ``full_attn_size`` (backward only)
re-opens the band for the last rows of the non-target tokens. The arithmetic is ``silu(x) = x / (1 + exp(-x))`` through
``__fdividef`` and ``__expf``, with the activation rounded once to BF16 before each dot and FP32 accumulation throughout.

There is no TMA, wgmma or warp specialization on sm80, so both kernels are built from cp.async, ldmatrix and mma.sync.

Forward: one CTA per (128-row query tile, sequence, head), FA2 style. K and V stream through two-slot swizzled
shared-memory rings with one cp.async commit group per tile, so QK^T waits only for K_j and PV only for V_j. Q stays
in shared memory and is re-read in head-dim slices, so it does not spill at 255 registers. Only KV blocks that cross
the diagonal, the targets boundary or the sequence end compute the mask. Tiles launch heaviest first within a head.

Backward: KV-stationary, one CTA per (sequence, head, KV block) on a compact grid built by a prefix-sum kernel over
the sequences sorted longest first, so no CTA is launched past a sequence end and the longest sequences start first.
K_j and V_j are copied once into shared memory; Q_i and dO_i stream through a two-slot ring. dK and dV accumulate in
FP32 registers. dS^T goes to shared memory once and feeds dK += dS^T Q from registers and dQ^T += K^T dS^T from shared
memory; dQ^T is added into an FP32 scratch with ``red.global.add.f32`` issued from the MMA accumulator layout, and a
small kernel scales it by alpha and rounds it to BF16. dQ is therefore accumulated in FP32 and is not bitwise
deterministic: the reductions of a sequence's KV blocks land in any order. dK and dV are deterministic.
"""

import torch

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ..._catalog import InvalidInput, UnsupportedOp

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
# Backward
# ---------------------------------------------------------------------------------------------------------------


@triton.jit
def _sigmoid(x):
    return fast_dividef(1.0, 1.0 + fast_expf(-x))


@triton.jit
def _red_add_f32(ptrs, vals):
    # Fire-and-forget FP32 reduction in the value's own (MMA accumulator) layout. Inline PTX keeps Triton's
    # coalescing pass from routing the tile through a shared-memory layout conversion: in the dQ^T accumulator layout
    # the 32 lanes of one RED already cover four full 32-byte sectors. No predicate: rows past the end of a sequence
    # carry exact zeros (their dO rows are zero-filled), and the scratch is padded by BLOCK_M rows for the last one.
    return tl.inline_asm_elementwise(asm="red.global.add.f32 [$1], $2; mov.u32 $0, 0;", constraints="=r,l,r",
                                     args=[ptrs.to(tl.int64, bitcast=True), vals], dtype=tl.int32, is_pure=False,
                                     pack=1)


@triton.jit
def _issue_tile(base, offs, buf, slot, start_row, n_rows, stride, offs_r, ROWS: tl.constexpr, D: tl.constexpr,
                SUB_ROWS: tl.constexpr):
    dst = tlx.local_view(buf, slot)
    for r in tl.static_range(0, ROWS, SUB_ROWS):
        tlx.async_load(base + (offs + (start_row + r) * stride), tlx.local_slice(dst, [r, 0], [SUB_ROWS, D]),
                       mask=(start_row + r + offs_r[:, None]) < n_rows)


@triton.jit
def _dot_nt(a_view, b_view, ROWS_A: tl.constexpr, ROWS_B: tl.constexpr, D: tl.constexpr, SPLIT: tl.constexpr):
    # A [ROWS_A, D] @ B [ROWS_B, D]^T, reduced over D in SPLIT chunks so the operand fragments stay small.
    DK: tl.constexpr = D // SPLIT
    acc = tl.zeros([ROWS_A, ROWS_B], dtype=tl.float32)
    for c in tl.static_range(SPLIT):
        a = tlx.local_load(tlx.local_slice(a_view, [0, c * DK], [ROWS_A, DK]))
        b = tlx.local_load(tlx.local_trans(tlx.local_slice(b_view, [0, c * DK], [ROWS_B, DK])))
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _dot_acc(p, b_view, acc, c: tl.constexpr, ROWS_B: tl.constexpr, DC: tl.constexpr):
    # acc += p @ B[:, c * DC:(c + 1) * DC]
    return tl.dot(p, tlx.local_load(tlx.local_slice(b_view, [0, c * DC], [ROWS_B, DC])), acc)


@triton.jit
def _store_chunk(base, rows, stride, acc, mask, scale, c: tl.constexpr, DC: tl.constexpr):
    offs = c * DC + tl.arange(0, DC)
    tl.store(base + rows[:, None] * stride + offs[None, :], (acc * scale).to(base.dtype.element_ty),
             mask=mask[:, None])


@triton.jit
def _tile_row(it, n1, low, low2, BLOCK_M: tl.constexpr):
    return tl.where(it < n1, low + it * BLOCK_M, low2 + (it - n1) * BLOCK_M)


@triton.jit
def _hstu_bwd_kernel(Q, K, V, DOut, DQacc, DK, DV, seq_offsets, num_targets, sort_idx, attn_scale, tile_cum,
                     stride_qm, stride_qh, stride_kn, stride_kh, stride_vn, stride_vh, stride_dom, stride_doh,
                     stride_dkn, stride_dkh, stride_dvn, stride_dvh, alpha, inv_max_seq_len, max_attn_len,
                     full_attn_size, Z, LOG2_Z: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                     HAS_TARGETS: tl.constexpr, HAS_MAX_ATTN_LEN: tl.constexpr, HAS_FULL_ATTN_SIZE: tl.constexpr,
                     ATTN_SCALE_SCALAR: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     NUM_STAGES: tl.constexpr, DQ_SPLIT: tl.constexpr, QK_SPLIT: tl.constexpr,
                     ACC_SPLIT: tl.constexpr, NUM_WARPS: tl.constexpr, ACC_LAYOUT: tl.constexpr):
    tl.static_assert(ACC_SPLIT == 1 or ACC_SPLIT == 2 or ACC_SPLIT == 4)
    # Program t of head h is KV block j of the r-th longest sequence, where tile_cum[r] <= t < tile_cum[r + 1]
    # (exclusive prefix sum of cdiv(len, BLOCK_N) in sorted order).
    t = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    if t >= tl.load(tile_cum + Z):
        return
    lo = 0
    hi = Z
    for _ in tl.static_range(LOG2_Z):
        mid = (lo + hi) // 2
        go_right = tl.load(tile_cum + mid) <= t
        lo = tl.where(go_right, mid, lo)
        hi = tl.where(go_right, hi, mid)
    start_n = (t - tl.load(tile_cum + lo)) * BLOCK_N
    off_z = tl.load(sort_idx + lo)
    seq_start = tl.load(seq_offsets + off_z).to(tl.int64)
    seq_len = (tl.load(seq_offsets + off_z + 1) - seq_start).to(tl.int32)
    if HAS_TARGETS:
        n_targets = tl.load(num_targets + off_z).to(tl.int32)
        max_ids = seq_len - n_targets
    else:
        max_ids = seq_len
    if ATTN_SCALE_SCALAR:
        scale = tl.load(attn_scale).to(tl.float32)
    else:
        scale = inv_max_seq_len

    Qb = Q + seq_start * stride_qm + off_h * stride_qh
    Kb = K + seq_start * stride_kn + off_h * stride_kh
    Vb = V + seq_start * stride_vn + off_h * stride_vh
    DOb = DOut + seq_start * stride_dom + off_h * stride_doh
    DQb = DQacc + seq_start * (H * D) + off_h * D
    DKb = DK + seq_start * stride_dkn + off_h * stride_dkh
    DVb = DV + seq_start * stride_dvn + off_h * stride_dvh

    # One 16-byte cp.async per thread per row slice.
    SUB_ROWS: tl.constexpr = (NUM_WARPS * 32 * 8) // D
    offs_r = tl.arange(0, SUB_ROWS)
    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    q_offs = offs_r[:, None] * stride_qm + offs_d[None, :]
    do_offs = offs_r[:, None] * stride_dom + offs_d[None, :]
    k_offs = offs_r[:, None] * stride_kn + offs_d[None, :]
    v_offs = offs_r[:, None] * stride_vn + offs_d[None, :]

    S: tl.constexpr = 3 + D // 128
    # dS^T rows are BLOCK_M BF16: CuTe Swizzle<2,3,3> for 64-byte rows, Swizzle<3,3,3> for 128-byte rows
    # (conflict-free stores from the MMA layout and ldmatrix.trans for the dQ^T B operand).
    SWB: tl.constexpr = 2 if BLOCK_M == 32 else 3
    k_buf = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=tlx.swizzled_layout(3, 3, S))
    v_buf = tlx.local_alloc((BLOCK_N, D), tl.bfloat16, 1, layout=tlx.swizzled_layout(3, 3, S))
    q_buf = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    do_buf = tlx.local_alloc((BLOCK_M, D), tl.bfloat16, NUM_STAGES, layout=tlx.swizzled_layout(3, 3, S))
    ds_buf = tlx.local_alloc((BLOCK_N, BLOCK_M), tl.bfloat16, 1, layout=tlx.swizzled_layout(SWB, 3, 3))
    k_view = tlx.local_view(k_buf, 0)
    v_view = tlx.local_view(v_buf, 0)
    ds_view = tlx.local_view(ds_buf, 0)

    # Row-block ranges of this KV block: the causal band [low, high1) and the full_attn_size window [low2, high).
    low = start_n
    if HAS_MAX_ATTN_LEN:
        if HAS_FULL_ATTN_SIZE:
            high1 = (low + max_attn_len + BLOCK_N + BLOCK_M - 1) // BLOCK_M * BLOCK_M
            high1 = tl.minimum(high1, seq_len)
            low2 = tl.maximum(max_ids - full_attn_size, high1)
        else:
            high1 = start_n + max_attn_len + BLOCK_N
            if HAS_TARGETS:
                high1 = tl.where(high1 + n_targets < seq_len, high1, seq_len)
            high1 = tl.minimum(high1, seq_len)
            low2 = seq_len
    else:
        high1 = seq_len
        low2 = seq_len
    high = seq_len
    n1 = tl.cdiv(high1 - low, BLOCK_M)
    n2 = tl.where(high > low2, tl.cdiv(high - low2, BLOCK_M), 0)
    n_tiles = n1 + n2

    _issue_tile(Kb, k_offs, k_buf, 0, start_n, seq_len, stride_kn, offs_r, BLOCK_N, D, SUB_ROWS)
    _issue_tile(Vb, v_offs, v_buf, 0, start_n, seq_len, stride_vn, offs_r, BLOCK_N, D, SUB_ROWS)
    tlx.async_load_commit_group()
    for s in tl.static_range(NUM_STAGES):
        if s < n_tiles:
            sm = _tile_row(s, n1, low, low2, BLOCK_M)
            _issue_tile(Qb, q_offs, q_buf, s, sm, seq_len, stride_qm, offs_r, BLOCK_M, D, SUB_ROWS)
            _issue_tile(DOb, do_offs, do_buf, s, sm, seq_len, stride_dom, offs_r, BLOCK_M, D, SUB_ROWS)
        tlx.async_load_commit_group()

    DC: tl.constexpr = D // ACC_SPLIT
    dk0 = tl.zeros([BLOCK_N, DC], dtype=tl.float32)
    dv0 = tl.zeros([BLOCK_N, DC], dtype=tl.float32)
    dk1 = tl.zeros([BLOCK_N, DC], dtype=tl.float32) if ACC_SPLIT > 1 else None
    dv1 = tl.zeros([BLOCK_N, DC], dtype=tl.float32) if ACC_SPLIT > 1 else None
    dk2 = tl.zeros([BLOCK_N, DC], dtype=tl.float32) if ACC_SPLIT > 2 else None
    dv2 = tl.zeros([BLOCK_N, DC], dtype=tl.float32) if ACC_SPLIT > 2 else None
    dk3 = tl.zeros([BLOCK_N, DC], dtype=tl.float32) if ACC_SPLIT > 2 else None
    dv3 = tl.zeros([BLOCK_N, DC], dtype=tl.float32) if ACC_SPLIT > 2 else None
    pos_n = start_n + offs_n
    if HAS_TARGETS:
        pos_n = tl.minimum(pos_n, max_ids)

    for it in tl.range(0, n_tiles, num_stages=1):
        slot = it % NUM_STAGES
        start_m = _tile_row(it, n1, low, low2, BLOCK_M)
        q_view = tlx.local_view(q_buf, slot)
        do_view = tlx.local_view(do_buf, slot)
        rows_m = start_m + offs_m

        tlx.async_load_wait_group(NUM_STAGES - 1)
        # S^T = K Q^T  [BLOCK_N, BLOCK_M]
        qk = _dot_nt(k_view, q_view, BLOCK_N, BLOCK_M, D, QK_SPLIT) * alpha
        sig = _sigmoid(qk)
        sig_s = sig * scale
        silu = qk * sig_s
        g = sig_s * (1.0 + qk * (1.0 - sig))
        # Tiles that are entirely valid (below the diagonal, off the target rows, inside the band or the window)
        # skip the mask.
        full = start_m >= start_n + BLOCK_N
        if HAS_TARGETS:
            full = full & (start_n + BLOCK_N <= max_ids)
        if HAS_MAX_ATTN_LEN:
            hi_m = start_m + BLOCK_M - 1
            if HAS_TARGETS:
                hi_m = tl.minimum(hi_m, max_ids)
            in_band = (hi_m - start_n) <= max_attn_len
            if HAS_FULL_ATTN_SIZE:
                in_band = in_band | (start_m >= max_ids - full_attn_size)
            full = full & in_band
        if not full:
            pos_m = rows_m
            if HAS_TARGETS:
                pos_m = tl.minimum(pos_m, max_ids)
            dnm = pos_n[:, None] - pos_m[None, :]
            valid = (start_n + offs_n)[:, None] == rows_m[None, :]
            if HAS_MAX_ATTN_LEN:
                valid = valid | ((dnm < 0) & (dnm >= -max_attn_len))
                if HAS_FULL_ATTN_SIZE:
                    valid = valid | ((dnm < 0) & (pos_m[None, :] >= max_ids - full_attn_size))
            else:
                valid = valid | (dnm < 0)
            silu = tl.where(valid, silu, 0.0)
            g = tl.where(valid, g, 0.0)
        silu = silu.to(tl.bfloat16)
        dv0 = _dot_acc(silu, do_view, dv0, 0, BLOCK_M, DC)
        if ACC_SPLIT > 1:
            dv1 = _dot_acc(silu, do_view, dv1, 1, BLOCK_M, DC)
        if ACC_SPLIT > 2:
            dv2 = _dot_acc(silu, do_view, dv2, 2, BLOCK_M, DC)
            dv3 = _dot_acc(silu, do_view, dv3, 3, BLOCK_M, DC)
        # dP^T = V dO^T
        dp = _dot_nt(v_view, do_view, BLOCK_N, BLOCK_M, D, QK_SPLIT)
        ds = (dp * g).to(tl.bfloat16)
        dk0 = _dot_acc(ds, q_view, dk0, 0, BLOCK_M, DC)
        if ACC_SPLIT > 1:
            dk1 = _dot_acc(ds, q_view, dk1, 1, BLOCK_M, DC)
        if ACC_SPLIT > 2:
            dk2 = _dot_acc(ds, q_view, dk2, 2, BLOCK_M, DC)
            dk3 = _dot_acc(ds, q_view, dk3, 3, BLOCK_M, DC)
        tlx.local_store(ds_view, ds)
        # dQ_i^T += K^T dS^T ([D, BLOCK_N] @ [BLOCK_N, BLOCK_M]) in DQ_SPLIT column chunks, added into the FP32
        # scratch; _dq_convert_kernel applies alpha. Computing dQ^T keeps the chain's last dot [M >= N], so Triton
        # gives every dot warps along BLOCK_N, which lets P^T and dS^T feed dV and dK straight from registers.
        MC: tl.constexpr = BLOCK_M // DQ_SPLIT
        NK: tl.constexpr = BLOCK_N // 2
        for c in tl.static_range(DQ_SPLIT):
            dqt = tl.zeros([D, MC], dtype=tl.float32)
            for kk in tl.static_range(2):
                a = tlx.local_load(tlx.local_trans(tlx.local_slice(k_view, [kk * NK, 0], [NK, D])))
                b = tlx.local_load(tlx.local_slice(ds_view, [kk * NK, c * MC], [NK, MC]))
                dqt = tl.dot(a, b, dqt)
            rows_c = start_m + c * MC + tl.arange(0, MC)
            dq_ptrs = DQb + rows_c[None, :] * (H * D) + offs_d[:, None]
            _red_add_f32(tlx.require_layout(dq_ptrs, ACC_LAYOUT), tlx.require_layout(dqt, ACC_LAYOUT))
        # Refill this slot with tile it + NUM_STAGES.
        nxt = it + NUM_STAGES
        if nxt < n_tiles:
            sm2 = _tile_row(nxt, n1, low, low2, BLOCK_M)
            _issue_tile(Qb, q_offs, q_buf, slot, sm2, seq_len, stride_qm, offs_r, BLOCK_M, D, SUB_ROWS)
            _issue_tile(DOb, do_offs, do_buf, slot, sm2, seq_len, stride_dom, offs_r, BLOCK_M, D, SUB_ROWS)
        tlx.async_load_commit_group()
    tlx.async_load_wait_group(0)

    rows_n = start_n + offs_n
    mask_n = rows_n < seq_len
    _store_chunk(DVb, rows_n, stride_dvn, dv0, mask_n, 1.0, 0, DC)
    _store_chunk(DKb, rows_n, stride_dkn, dk0, mask_n, alpha, 0, DC)
    if ACC_SPLIT > 1:
        _store_chunk(DVb, rows_n, stride_dvn, dv1, mask_n, 1.0, 1, DC)
        _store_chunk(DKb, rows_n, stride_dkn, dk1, mask_n, alpha, 1, DC)
    if ACC_SPLIT > 2:
        _store_chunk(DVb, rows_n, stride_dvn, dv2, mask_n, 1.0, 2, DC)
        _store_chunk(DKb, rows_n, stride_dkn, dk2, mask_n, alpha, 2, DC)
        _store_chunk(DVb, rows_n, stride_dvn, dv3, mask_n, 1.0, 3, DC)
        _store_chunk(DKb, rows_n, stride_dkn, dk3, mask_n, alpha, 3, DC)


@triton.jit
def _tile_cum_kernel(seq_offsets, sort_idx, tile_cum, Z, BLOCK_N: tl.constexpr, ZP: tl.constexpr):
    r = tl.arange(0, ZP)
    m = r < Z
    z = tl.load(sort_idx + r, mask=m, other=0)
    lens = tl.load(seq_offsets + z + 1, mask=m, other=0) - tl.load(seq_offsets + z, mask=m, other=0)
    nb = tl.where(m, (lens + BLOCK_N - 1) // BLOCK_N, 0).to(tl.int32)
    inc = tl.cumsum(nb, 0)
    tl.store(tile_cum + r + 1, inc, mask=m)
    tl.store(tile_cum + r, inc - nb, mask=r == 0)


@triton.jit
def _dq_convert_kernel(DQacc, DQ, n_rows, stride_dqm, stride_dqh, alpha, H: tl.constexpr, D: tl.constexpr,
                       ROWS: tl.constexpr):
    # Rows are the (token, head) pairs of the [L, H, D] FP32 scratch.
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    d = tl.arange(0, D)
    mask = (r < n_rows)[:, None]
    acc = tl.load(DQacc + r[:, None].to(tl.int64) * D + d[None, :], mask=mask, other=0.0)
    tok = (r // H).to(tl.int64)
    hh = r % H
    tl.store(DQ + tok[:, None] * stride_dqm + hh[:, None] * stride_dqh + d[None, :],
             (acc * alpha).to(DQ.dtype.element_ty), mask=mask)


def _mma_v2_acc_layout(rows, cols, num_warps):
    """The ``tlx.layout`` of Triton's mma v2 (m16n8) accumulator for an FP32 [rows, cols] tensor with
    warpsPerCTA = [num_warps, 1] (rows a multiple of 16 * num_warps)."""
    wb = num_warps.bit_length() - 1
    tshape = [2, 2, 2, 2, 2] + [2] * wb
    tstride = [2, 4, cols, 2 * cols, 4 * cols] + [16 * cols * (1 << i) for i in range(wb)]
    nrep = (cols // 8).bit_length() - 1
    mrep = (rows // (16 * num_warps)).bit_length() - 1
    vshape = [2, 2] + [2] * nrep + [2] * mrep
    vstride = ([1, 8 * cols] + [8 * (1 << i) for i in range(nrep)] +
               [16 * num_warps * cols * (1 << i) for i in range(mrep)])
    return tlx.layout(shape=(tuple(tshape), tuple(vshape)), stride=(tuple(tstride), tuple(vstride)))


def _bwd_config(max_seq_len, max_attn_len):
    """(BLOCK_M, BLOCK_N, NUM_STAGES, num_warps, DQ_SPLIT, QK_SPLIT, ACC_SPLIT, maxnreg). Long causal sequences take
    128-row KV blocks on 8 warps (half the Q/dO re-reads and dQ reductions per FLOP); everything else 64-row blocks on
    4 warps, two CTAs per SM. maxnreg is always passed: without it ptxas can settle on 32 registers and spill."""
    if max_attn_len == 0 and max_seq_len >= 4096:
        return 32, 128, 2, 8, 1, 4, 4, 240
    return 32, 64, 2, 4, 1, 4, 4, 240


def _backward(dout, q, k, v, dq, dk, dv, seq_offsets, max_seq_len, alpha, attn_scale, num_targets, max_attn_len,
              full_attn_size):
    L, H, D = q.shape
    if L == 0:
        return
    Z = seq_offsets.numel() - 1
    BLOCK_M, BLOCK_N, NUM_STAGES, num_warps, DQ_SPLIT, QK_SPLIT, ACC_SPLIT, maxnreg = _bwd_config(
        max_seq_len, max_attn_len)
    # BLOCK_M rows of padding take the zero rows of the last sequence's tail tile.
    dq_acc = torch.zeros((L + BLOCK_M, H, D), dtype=torch.float32, device=q.device)
    sort_idx = torch.argsort(seq_offsets[1:] - seq_offsets[:-1], descending=True)
    tile_cum = torch.empty(Z + 1, dtype=torch.int32, device=q.device)
    _tile_cum_kernel[(1, )](seq_offsets, sort_idx, tile_cum, Z, BLOCK_N=BLOCK_N, ZP=triton.next_power_of_2(max(Z, 2)),
                            num_warps=4)
    # sum_z cdiv(len_z, BLOCK_N) <= cdiv(L, BLOCK_N) + Z, without a host sync.
    _hstu_bwd_kernel[(triton.cdiv(L, BLOCK_N) + Z, H)](
        q, k, v, dout, dq_acc, dk, dv, seq_offsets, num_targets, sort_idx, attn_scale, tile_cum, q.stride(0),
        q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), dout.stride(0), dout.stride(1), dk.stride(0),
        dk.stride(1), dv.stride(0), dv.stride(1), alpha, 1.0 / max_seq_len, max_attn_len, full_attn_size, Z,
        LOG2_Z=max(1, (Z - 1).bit_length()), H=H, D=D, HAS_TARGETS=num_targets is not None,
        HAS_MAX_ATTN_LEN=max_attn_len > 0, HAS_FULL_ATTN_SIZE=full_attn_size > 0,
        ATTN_SCALE_SCALAR=attn_scale is not None, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, NUM_STAGES=NUM_STAGES,
        DQ_SPLIT=DQ_SPLIT, QK_SPLIT=QK_SPLIT, ACC_SPLIT=ACC_SPLIT, NUM_WARPS=num_warps,
        ACC_LAYOUT=_mma_v2_acc_layout(D, BLOCK_M // DQ_SPLIT, num_warps), num_warps=num_warps, num_stages=1,
        maxnreg=maxnreg)
    ROWS = 32
    _dq_convert_kernel[(triton.cdiv(L * H, ROWS), )](dq_acc, dq, L * H, dq.stride(0), dq.stride(1), alpha, H=H, D=D,
                                                    ROWS=ROWS, num_warps=4)


# ---------------------------------------------------------------------------------------------------------------
# Envelope and entry points
# ---------------------------------------------------------------------------------------------------------------


def _check(q, k, v, seq_offsets, max_seq_len, alpha, causal, attn_scale, num_targets, contextual_seq_len, backward):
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
    if D not in ((128, ) if backward else (64, 128)):
        raise InvalidInput(f"sm80 hstu_attn_dev supports head dim {'128' if backward else '64 or 128'}"
                           f"{' with a backward' if backward else ''}; got {D}")
    if q.stride(2) != 1 or k.stride(2) != 1 or v.stride(2) != 1:
        raise InvalidInput("sm80 hstu_attn_dev expects unit-stride head dims")
    if (seq_offsets.ndim != 1 or seq_offsets.numel() < 2 or seq_offsets.dtype not in (torch.int32, torch.int64)):
        raise InvalidInput("sm80 hstu_attn_dev expects int32 or int64 (B + 1,) seq_offsets with B >= 1")
    Z = seq_offsets.numel() - 1
    if num_targets is not None and (not isinstance(num_targets, torch.Tensor) or num_targets.shape != (Z, )
                                    or num_targets.dtype not in (torch.int32, torch.int64)):
        raise InvalidInput(f"sm80 hstu_attn_dev expects integer ({Z},) num_targets")
    if attn_scale is not None:
        dynamic_ok = not backward and attn_scale.ndim == 1 and attn_scale.shape[0] == L
        if not attn_scale.is_floating_point() or not (attn_scale.ndim == 0 or dynamic_ok):
            raise InvalidInput(f"sm80 hstu_attn_dev supports a 0-dim{'' if backward else ' or per-token (L,)'} "
                               f"floating attn_scale{' with a backward' if backward else ''}")
    if attn_scale is not None and attn_scale.requires_grad and torch.is_grad_enabled():
        raise UnsupportedOp("sm80 hstu_attn_dev does not differentiate attn_scale")
    # The kernels index these with raw pointer arithmetic, so a strided view would read the wrong elements.
    if (seq_offsets.stride(0) != 1 or (num_targets is not None and num_targets.stride(0) != 1)
            or (attn_scale is not None and attn_scale.ndim == 1 and attn_scale.stride(0) != 1)):
        raise InvalidInput("sm80 hstu_attn_dev expects contiguous seq_offsets, num_targets and per-token attn_scale")
    if contextual_seq_len:
        raise InvalidInput("sm80 hstu_attn_dev does not support contextual_seq_len")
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


def _needs_grad(*tensors):
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


class _HSTUAttention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, seq_offsets, max_seq_len, alpha, attn_scale, num_targets):
        ctx.save_for_backward(q, k, v, seq_offsets, attn_scale, num_targets)
        ctx.max_seq_len = max_seq_len
        ctx.alpha = alpha
        return _forward(q, k, v, seq_offsets, max_seq_len, alpha, attn_scale, num_targets)

    @staticmethod
    def backward(ctx, dout):
        q, k, v, seq_offsets, attn_scale, num_targets = ctx.saved_tensors
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        dout = dout if dout.stride(2) == 1 else dout.contiguous()
        _backward(dout, q, k, v, dq, dk, dv, seq_offsets, ctx.max_seq_len, ctx.alpha, attn_scale, num_targets, 0, 0)
        return dq, dk, dv, None, None, None, None, None


def hstu_attn(q, k, v, seq_offsets, max_seq_len, alpha, causal=True, attn_scale=None, num_targets=None, max_attn_len=0,
              contextual_seq_len=0, *, space="full"):
    """HSTU ragged attention on Ampere. Differentiable.

    BF16 MHA with q, k and v of one ``(total_tokens, H, D)`` shape and unit-stride head dims (other strides are free),
    causal, D 64 or 128 (128 when a gradient is required), ``num_targets`` optional, ``attn_scale`` None
    (``1 / max_seq_len``), 0-dim or per-token ``(total_tokens,)`` (0-dim or None when a gradient is required), and
    ``max_attn_len = contextual_seq_len = 0``. Other inputs raise ``InvalidInput``.

    The output is deterministic and batch invariant. Gradients come from ``hstu_attn_backward``: dK and dV are
    deterministic, dQ is not. Deterministic-algorithm mode with a gradient required raises ``UnsupportedOp``, as does
    an ``attn_scale`` that requires a gradient: the backward does not differentiate it.
    There is one configuration, so "full" and "smoke" are the same space.
    """
    if space not in ("full", "smoke"):
        raise InvalidInput(f"sm80 hstu_attn_dev does not provide space={space!r}; it offers 'full' and 'smoke'")
    needs_grad = _needs_grad(q, k, v)
    _check(q, k, v, seq_offsets, max_seq_len, alpha, causal, attn_scale, num_targets, contextual_seq_len, needs_grad)
    if max_attn_len:
        raise InvalidInput("sm80 hstu_attn_dev does not support max_attn_len in the forward")
    if needs_grad and torch.are_deterministic_algorithms_enabled():
        raise UnsupportedOp("sm80 hstu_attn_dev does not provide deterministic gradients")
    with torch.cuda.device(q.device):
        if needs_grad:
            return _HSTUAttention.apply(q, k, v, seq_offsets, max_seq_len, float(alpha), attn_scale, num_targets)
        return _forward(q, k, v, seq_offsets, max_seq_len, float(alpha), attn_scale, num_targets)


def hstu_attn_backward(dout, q, k, v, seq_offsets, max_seq_len, alpha, causal=True, attn_scale=None, num_targets=None,
                       max_attn_len=0, contextual_seq_len=0, full_attn_size=0, *, out=None):
    """dQ, dK and dV of ``hstu_attn`` for the output gradient ``dout``, on Ampere.

    The ``hstu_attn`` envelope with D = 128 and a None or 0-dim ``attn_scale``, plus ``max_attn_len`` and
    ``full_attn_size``. ``dout`` and ``out=(dq, dk, dv)`` take any strides with a unit-stride head dim; the outputs
    may be interleaved views of one buffer but must not share elements with each other or the inputs. dK and dV are
    deterministic; dQ is accumulated in FP32 with atomic reductions and is not.
    """
    _check(q, k, v, seq_offsets, max_seq_len, alpha, causal, attn_scale, num_targets, contextual_seq_len, True)
    if not isinstance(dout, torch.Tensor) or dout.shape != q.shape or dout.dtype != q.dtype or dout.stride(2) != 1:
        raise InvalidInput("sm80 hstu_attn_dev_backward expects dout of q's shape and dtype with a unit-stride head "
                           "dim")
    if not (isinstance(max_attn_len, int) and isinstance(full_attn_size, int) and max_attn_len >= 0
            and full_attn_size >= 0):
        raise InvalidInput("sm80 hstu_attn_dev_backward expects non-negative integer max_attn_len and full_attn_size")
    if out is None:
        out = tuple(torch.empty_like(t) for t in (q, k, v))
    elif (len(out) != 3 or any(not isinstance(o, torch.Tensor) or o.shape != q.shape or o.dtype != q.dtype
                               or o.device != q.device or o.stride(2) != 1 for o in out)):
        raise InvalidInput("sm80 hstu_attn_dev_backward expects out=(dq, dk, dv) of q's shape and dtype with "
                           "unit-stride head dims")
    if dout.device != q.device:
        raise InvalidInput("sm80 hstu_attn_dev_backward expects all tensors on one device")
    dq, dk, dv = out
    with torch.cuda.device(q.device):
        # full_attn_size only widens the max_attn_len band.
        _backward(dout, q, k, v, dq, dk, dv, seq_offsets, max_seq_len, float(alpha), attn_scale, num_targets,
                  max_attn_len, full_attn_size if max_attn_len else 0)
    return dq, dk, dv
