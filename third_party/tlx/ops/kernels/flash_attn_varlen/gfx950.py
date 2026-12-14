"""Packed variable-length flash attention forward for gfx950 (MI350). FP16/BF16, head dim 128, inference only.

Q/K/V are packed ``(tokens, heads, 128)``; sequence ``b`` owns query rows
``cu_seqlens_q[b]:cu_seqlens_q[b + 1]`` and key rows
``cu_seqlens_k[b]:cu_seqlens_k[b + 1]``. Causal masking is bottom-right
aligned: query row ``i`` of a sequence sees keys ``j <= i + k_len - q_len``.

Workgroups use 64-row tiles by default and 32-row tiles for small causal grids
with at least eight 64-row query blocks and fewer than one-eighth as many items
as CUs. The 64-row path overlaps the masked tail with final unmasked PV;
short 32-row chunks retain their independently measured pipeline. Short sequences
give few tiles (B = 10 x 1000 tokens is 160 for 256 CUs), so the tiles stay small
and the time is per-tile latency:

- Workgroups go round-robin to the 8 XCDs; each XCD gets a contiguous run of
  work items, so most tiles of a (sequence, head) share its K/V in that XCD's
  L2 (one can straddle two runs).
- Q, K and V are copied from global memory into LDS. K and V are double
  buffered; Q is staged once in a reused V-buffer slot for 64-row tiles or a
  dedicated allocation for 32-row tiles. In steady state, each iteration
  prefetches the next V block and the K block after that.
- Each steady-state iteration alternates QK and PV MFMA, with K and V read
  from LDS in 32-wide pieces, each read issued one MFMA before its use. Every
  MFMA is paired with that read (and the first two with the V and K prefetch
  copies) in an intra-wave warp-pipeline window, which interleaves MFMA,
  ds_read and buffer_load instruction by instruction instead of in bursts.
  The first QK does the same with the V(0) copy.
- Key blocks that every row of the tile sees in full run unmasked; only the
  sequence's last partial block and the causal diagonal are masked.
- Causal: later query tiles see longer key prefixes, so the last tiles of a
  sequence set the time. When CUs are spare, tile m is split by key range into
  m // SPLIT + 1 work items. The tile's last split merges: the others store
  their unnormalized fp32 partial and release a per-tile counter; the merger
  acquires it, folds the partials in, writes the output and resets the
  counter. A tile's splits are adjacent items of one XCD's run, so the merger
  is dispatched after the splits it waits for. Launches whose split-planner
  parameter is at most BIG_BLOCK_N_MAX_SPLIT walk 128-key blocks instead.
"""

import functools

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

BLOCK_M = 64
BLOCK_N = 64
NUM_WARPS = 4
# Use 128-key blocks when 0 < SPLIT <= BIG_BLOCK_N_MAX_SPLIT. This cutoff
# applies to the split-planner parameter, not a literal key-block count.
# These short split launches benefit from fewer iterations before merging.
BIG_BLOCK_N = 128
BIG_BLOCK_N_MAX_SPLIT = 13
# Causal split: the smallest SPLIT >= 4 that gives every work item its own CU
# and stores at most 64 partials (each partial's release writes back its XCD's
# L2, so more splits than that cost more than they save).
MIN_SPLIT = 4
MAX_PARTIALS = 64
# Each stream gets its own counters; they are zeroed in batches of 16 so that a
# stream first seen while capturing a graph finds some ready.
COUNTER_ROWS = 16


@triton.constexpr_function
def _mma_layout(rows):
    assert rows in (32, 64)
    return tlx.amd_mfma_layout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[2, 2] if rows == 32 else [4, 1],
    )


@triton.constexpr_function
def _shared_layout(rows, head_dim):
    assert rows in (32, 64, 128) and head_dim == 128
    # Offset-bit order is part of the physical mapping. High row bits precede
    # the low row bits so K^T and V chunk reads use the intended bank mapping.
    bases = [[0, 1 << bit] for bit in range(7)] + [[16, 0]]
    if rows >= 64:
        bases += [[32, 0]]
    bases += [[1 << bit, 0] for bit in range(4)]
    if rows == 128:
        bases += [[64, 0]]
    return tlx.padded_shared_layout_encoding.with_bases([(512, 16)], bases, [rows, head_dim])


@triton.jit
def _qk(q0, q1, q2, q3, k_slot, BLOCK_N: tl.constexpr):
    # Q arrives as four 32-wide head-dim chunks: extract_slice on a
    # layout-pinned helper argument crashes the TLX fixup pass.
    BLOCK_M: tl.constexpr = q0.shape[0]
    mma: tl.constexpr = _mma_layout(BLOCK_M)
    kl: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    n: tl.constexpr = k_slot.shape[0]
    s = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=mma)
    k0 = tlx.require_layout(tlx.local_load(tlx.local_trans(tlx.local_slice(k_slot, [0, 0], [n, 32])), relaxed=True), kl,
                            pin=False)
    k1 = tlx.require_layout(tlx.local_load(tlx.local_trans(tlx.local_slice(k_slot, [0, 32], [n, 32])), relaxed=True),
                            kl, pin=False)
    k2 = tlx.require_layout(tlx.local_load(tlx.local_trans(tlx.local_slice(k_slot, [0, 64], [n, 32])), relaxed=True),
                            kl, pin=False)
    k3 = tlx.require_layout(tlx.local_load(tlx.local_trans(tlx.local_slice(k_slot, [0, 96], [n, 32])), relaxed=True),
                            kl, pin=False)
    s = tl.dot(q0, k0, s)
    s = tl.dot(q1, k1, s)
    s = tl.dot(q2, k2, s)
    return tl.dot(q3, k3, s)


@triton.jit
def _pv(p, v_slot, acc0, acc1, acc2, acc3):
    BLOCK_M: tl.constexpr = p.shape[0]
    mma: tl.constexpr = _mma_layout(BLOCK_M)
    vl: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=4)
    n: tl.constexpr = v_slot.shape[0]
    p = tlx.require_layout(p, tlx.dot_operand_layout(0, mma, k_width=4), pin=False)
    v0 = tlx.require_layout(tlx.local_load(tlx.local_slice(v_slot, [0, 0], [n, 32]), relaxed=True), vl, pin=False)
    v1 = tlx.require_layout(tlx.local_load(tlx.local_slice(v_slot, [0, 32], [n, 32]), relaxed=True), vl, pin=False)
    v2 = tlx.require_layout(tlx.local_load(tlx.local_slice(v_slot, [0, 64], [n, 32]), relaxed=True), vl, pin=False)
    v3 = tlx.require_layout(tlx.local_load(tlx.local_slice(v_slot, [0, 96], [n, 32]), relaxed=True), vl, pin=False)
    return tl.dot(p, v0, acc0), tl.dot(p, v1, acc1), tl.dot(p, v2, acc2), tl.dot(p, v3, acc3)


@triton.jit
def _read_k(k_slot, col: tl.constexpr, mma: tl.constexpr):
    # Read the 32 head-dim columns starting at col, for every key of the LDS K
    # block, transposed into the B operand of a QK dot.
    n: tl.constexpr = k_slot.shape[0]
    return tlx.require_layout(tlx.local_load(tlx.local_trans(tlx.local_slice(k_slot, [0, col], [n, 32])), relaxed=True),
                              tlx.dot_operand_layout(1, mma, k_width=8), pin=False)


@triton.jit
def _read_v(v_slot, col: tl.constexpr, mma: tl.constexpr):
    # Read the 32 head-dim columns starting at col, for every key of the LDS V
    # block, as the B operand of the PV dot into the matching accumulator.
    n: tl.constexpr = v_slot.shape[0]
    return tlx.require_layout(tlx.local_load(tlx.local_slice(v_slot, [0, col], [n, 32]), relaxed=True),
                              tlx.dot_operand_layout(1, mma, k_width=4), pin=False)


@triton.jit
def _qk_interleaved(q0, q1, q2, q3, k_slot, v_src, v_dst, BLOCK_N: tl.constexpr):
    # QK of the first key block, with the V(0) copy riding the first dot.
    BLOCK_M: tl.constexpr = q0.shape[0]
    mma: tl.constexpr = _mma_layout(BLOCK_M)
    s = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=mma)
    k0 = _read_k(k_slot, 0, mma)
    with tlx.warp_pipeline_stage("v_copy_read_k1", scope="intra_wave", pair=0):
        tlx.async_load_commit_group([tlx.async_load(v_src, v_dst)])
        k1 = _read_k(k_slot, 32, mma)
    with tlx.warp_pipeline_stage("qk0", scope="intra_wave", pair=0):
        s = tl.dot(q0, k0, s)
    with tlx.warp_pipeline_stage("read_k2", scope="intra_wave", pair=1):
        k2 = _read_k(k_slot, 64, mma)
    with tlx.warp_pipeline_stage("qk1", scope="intra_wave", pair=1):
        s = tl.dot(q1, k1, s)
    with tlx.warp_pipeline_stage("read_k3", scope="intra_wave", pair=2):
        k3 = _read_k(k_slot, 96, mma)
    with tlx.warp_pipeline_stage("qk2", scope="intra_wave", pair=2):
        s = tl.dot(q2, k2, s)
    return tl.dot(q3, k3, s)


@triton.jit
def _qk_pv_interleaved(q0, q1, q2, q3, p, k_slot, v_slot, acc0, acc1, acc2, acc3, v_src, v_dst, k_src, k_dst,
                       BLOCK_N: tl.constexpr):
    # Interleave MFMAs, ds_reads and buffer_loads.
    # QK of the next key block and PV of the current one, each dot paired with
    # the LDS read of the operand the next dot needs; the next V and K copies
    # ride with the first two dots.
    BLOCK_M: tl.constexpr = q0.shape[0]
    mma: tl.constexpr = _mma_layout(BLOCK_M)
    p = tlx.require_layout(p, tlx.dot_operand_layout(0, mma, k_width=4), pin=False)
    s = tlx.zeros((BLOCK_M, BLOCK_N), tl.float32, layout=mma)
    k0 = _read_k(k_slot, 0, mma)
    with tlx.warp_pipeline_stage("v_copy_read_v0", scope="intra_wave", pair=0):
        tlx.async_load_commit_group([tlx.async_load(v_src, v_dst)])
        v0 = _read_v(v_slot, 0, mma)
    with tlx.warp_pipeline_stage("qk0", scope="intra_wave", pair=0):
        s = tl.dot(q0, k0, s)
    with tlx.warp_pipeline_stage("k_copy_read_k1", scope="intra_wave", pair=1):
        tlx.async_load_commit_group([tlx.async_load(k_src, k_dst)])
        k1 = _read_k(k_slot, 32, mma)
    with tlx.warp_pipeline_stage("pv0", scope="intra_wave", pair=1):
        acc0 = tl.dot(p, v0, acc0)
    with tlx.warp_pipeline_stage("read_v1", scope="intra_wave", pair=2):
        v1 = _read_v(v_slot, 32, mma)
    with tlx.warp_pipeline_stage("qk1", scope="intra_wave", pair=2):
        s = tl.dot(q1, k1, s)
    with tlx.warp_pipeline_stage("read_k2", scope="intra_wave", pair=3):
        k2 = _read_k(k_slot, 64, mma)
    with tlx.warp_pipeline_stage("pv1", scope="intra_wave", pair=3):
        acc1 = tl.dot(p, v1, acc1)
    with tlx.warp_pipeline_stage("read_v2", scope="intra_wave", pair=4):
        v2 = _read_v(v_slot, 64, mma)
    with tlx.warp_pipeline_stage("qk2", scope="intra_wave", pair=4):
        s = tl.dot(q2, k2, s)
    with tlx.warp_pipeline_stage("read_k3", scope="intra_wave", pair=5):
        k3 = _read_k(k_slot, 96, mma)
    with tlx.warp_pipeline_stage("pv2", scope="intra_wave", pair=5):
        acc2 = tl.dot(p, v2, acc2)
    with tlx.warp_pipeline_stage("read_v3", scope="intra_wave", pair=6):
        v3 = _read_v(v_slot, 96, mma)
    with tlx.warp_pipeline_stage("qk3", scope="intra_wave", pair=6):
        s = tl.dot(q3, k3, s)
    acc3 = tl.dot(p, v3, acc3)
    return s, acc0, acc1, acc2, acc3


@triton.jit
def _softmax(s, m_i, l_i, acc0, acc1, acc2, acc3, qk_scale, dtype: tl.constexpr):
    # Online softmax on unscaled scores; m_i is in scaled (log2) units, so the
    # scale folds into the exponent's FMA.
    m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale)
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.math.exp2(s * qk_scale - m_safe[:, None])
    alpha = tl.math.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, 1)
    a = alpha[:, None]
    return m_new, l_i, p.to(dtype), acc0 * a, acc1 * a, acc2 * a, acc3 * a


@triton.jit
def _split_item(r, SPLIT: tl.constexpr):
    # Item r of a (sequence, head) -> (query tile, split, splits): tiles
    # [j * SPLIT, (j + 1) * SPLIT) have j + 1 splits each.
    j = 0
    while r >= SPLIT * (j + 1):
        r -= SPLIT * (j + 1)
        j += 1
    return j * SPLIT + r // (j + 1), r % (j + 1), j + 1


@triton.jit
def _tile_start(t, n_items, items_per_bh, SPLIT: tl.constexpr):
    # The first item at or after t that is a tile's first split.
    _, split, n_splits = _split_item(t % items_per_bh, SPLIT)
    return tl.minimum(tl.where(split == 0, t, t + n_splits - split), n_items)


@triton.jit
def _store_partial(Part, slot, m_i, l_i, acc0, acc1, acc2, acc3, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    # Unnormalized accumulator, then the row max (scaled log2 units) and sum.
    base = Part + slot.to(tl.int64) * (BLOCK_M * (HEAD_DIM + 2))
    rows = tl.arange(0, BLOCK_M)
    ptrs = base + rows[:, None] * HEAD_DIM + tl.arange(0, 32)[None, :]
    tl.store(ptrs, tlx.release_layout(acc0))
    tl.store(ptrs + 32, tlx.release_layout(acc1))
    tl.store(ptrs + 64, tlx.release_layout(acc2))
    tl.store(ptrs + 96, tlx.release_layout(acc3))
    tl.store(base + BLOCK_M * HEAD_DIM + rows, m_i)
    tl.store(base + BLOCK_M * (HEAD_DIM + 1) + rows, l_i)


@triton.jit
def _fold_partials(Part, slot0, count, m_i, l_i, acc0, acc1, acc2, acc3, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, 32)
    for s in range(count):
        base = Part + (slot0 + s).to(tl.int64) * (BLOCK_M * (HEAD_DIM + 2))
        m_s = tl.load(base + BLOCK_M * HEAD_DIM + rows)
        l_s = tl.load(base + BLOCK_M * (HEAD_DIM + 1) + rows)
        m_new = tl.maximum(m_i, m_s)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        a = tl.math.exp2(m_i - m_safe)
        w = tl.math.exp2(m_s - m_safe)
        l_i = l_i * a + l_s * w
        ptrs = base + rows[:, None] * HEAD_DIM + cols[None, :]
        acc0 = acc0 * a[:, None] + tl.load(ptrs) * w[:, None]
        acc1 = acc1 * a[:, None] + tl.load(ptrs + 32) * w[:, None]
        acc2 = acc2 * a[:, None] + tl.load(ptrs + 64) * w[:, None]
        acc3 = acc3 * a[:, None] + tl.load(ptrs + 96) * w[:, None]
        m_i = m_new
    return l_i, acc0, acc1, acc2, acc3


@triton.jit
def _flash_attn_varlen_fwd(Q, K, V, Out, CuQ, CuK, Part, Count, stride_qt, stride_qh, stride_kt, stride_kh, stride_vt,
                           stride_vh, stride_ot, stride_oh, qk_scale, H, kv_group, num_m_blocks, items_per_bh, n_items,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
                           IS_CAUSAL: tl.constexpr, SPLIT: tl.constexpr, USE_I64_Q_OFFSETS: tl.constexpr = False,
                           USE_I64_KV_OFFSETS: tl.constexpr = False, USE_I64_O_OFFSETS: tl.constexpr = False):
    tl.static_assert(HEAD_DIM == 128)
    # The launcher sets these when a tensor's element offsets reach 2**31, where int32 offsets wrap.
    if USE_I64_Q_OFFSETS:
        stride_qt = tl.cast(stride_qt, tl.int64)
        stride_qh = tl.cast(stride_qh, tl.int64)
    if USE_I64_KV_OFFSETS:
        stride_kt = tl.cast(stride_kt, tl.int64)
        stride_kh = tl.cast(stride_kh, tl.int64)
        stride_vt = tl.cast(stride_vt, tl.int64)
        stride_vh = tl.cast(stride_vh, tl.int64)
    if USE_I64_O_OFFSETS:
        stride_ot = tl.cast(stride_ot, tl.int64)
        stride_oh = tl.cast(stride_oh, tl.int64)
    pid = tl.program_id(0)
    # Workgroups go round-robin to the 8 XCDs: give each XCD a contiguous run
    # of (sequence, head, query tile[, split]) items.
    per_xcd = tl.cdiv(n_items, 8)
    if SPLIT == 0:
        item = (pid % 8) * per_xcd + pid // 8
        if item >= n_items:
            return
        m_block = item % num_m_blocks
        bh = item // num_m_blocks
        split = 0
        n_splits = 1
    else:
        # Runs start and end on a tile's first split.
        item = _tile_start((pid % 8) * per_xcd, n_items, items_per_bh, SPLIT) + pid // 8
        if item >= _tile_start((pid % 8 + 1) * per_xcd, n_items, items_per_bh, SPLIT):
            return
        bh = item // items_per_bh
        m_block, split, n_splits = _split_item(item % items_per_bh, SPLIT)
    off_h = bh % H
    off_kh = off_h // kv_group
    b = bh // H
    q_start = tl.load(CuQ + b)
    q_len = tl.load(CuQ + b + 1) - q_start
    k_start = tl.load(CuK + b)
    k_len = tl.load(CuK + b + 1) - k_start
    if m_block * BLOCK_M >= q_len:
        return

    mma: tl.constexpr = _mma_layout(BLOCK_M)
    OVERLAP_TAIL: tl.constexpr = BLOCK_M == 64 and (SPLIT == 0 or SPLIT > 4)
    offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < q_len
    q_ptrs = Q + (q_start + offs_m)[:, None] * stride_qt + off_h * stride_qh + offs_d[None, :]
    k_ptrs = K + k_start * stride_kt + off_kh * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :]
    v_ptrs = V + k_start * stride_vt + off_kh * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :]
    k_step = BLOCK_N * stride_kt
    v_step = BLOCK_N * stride_vt

    # Blocks [lo, full) are unmasked for every row of the tile; [full, n_blocks)
    # hold the sequence's partial last block and the causal diagonal.
    causal_off = k_len - q_len
    if IS_CAUSAL:
        hi = tl.maximum(tl.minimum(k_len, (m_block + 1) * BLOCK_M + causal_off), 0)
        full = tl.minimum(k_len, tl.maximum(m_block * BLOCK_M + causal_off + 1, 0)) // BLOCK_N
    else:
        hi = k_len
        full = k_len // BLOCK_N
    n_blocks = tl.cdiv(hi, BLOCK_N)
    full = tl.minimum(full, n_blocks)
    lo = 0
    if SPLIT > 0:
        # Split s of n walks key blocks [s * n_blocks // n, (s + 1) * n_blocks // n).
        lo = split * n_blocks // n_splits
        n_blocks = (split + 1) * n_blocks // n_splits
        full = tl.maximum(tl.minimum(full, n_blocks), lo)

    tl.static_assert(BLOCK_N == 64 or BLOCK_N == 128)
    kv_layout: tl.constexpr = _shared_layout(BLOCK_N, HEAD_DIM)
    k_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), K.dtype.element_ty, 2, layout=kv_layout)
    v_buf = tlx.local_alloc((BLOCK_N, HEAD_DIM), V.dtype.element_ty, 2, layout=kv_layout)
    if BLOCK_M == 32:
        # A genuine 32-row layout avoids the zero lane basis of a 32-row view
        # into the 64-row V allocation, which is not a legal direct-LDS copy.
        q_layout: tl.constexpr = _shared_layout(BLOCK_M, HEAD_DIM)
        q_buf = tlx.local_alloc((BLOCK_M, HEAD_DIM), Q.dtype.element_ty, 1, layout=q_layout)
        q_slot = tlx.local_view(q_buf, 0)
    else:
        q_slot = tlx.local_slice(tlx.local_view(v_buf, 1), [0, 0], [BLOCK_M, HEAD_DIM])
    tok_q = tlx.async_load(q_ptrs, q_slot, mask=row_ok[:, None])
    tlx.async_load_commit_group([tok_q])
    tlx.async_load_wait_group(0)
    tl.debug_barrier()
    q = tlx.require_layout(tlx.local_load(q_slot, relaxed=True), tlx.dot_operand_layout(0, mma, k_width=8), pin=False)
    q0 = tlx.extract_slice(q, [BLOCK_M, 32], [0, 0])
    q1 = tlx.extract_slice(q, [BLOCK_M, 32], [0, 32])
    q2 = tlx.extract_slice(q, [BLOCK_M, 32], [0, 64])
    q3 = tlx.extract_slice(q, [BLOCK_M, 32], [0, 96])
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tlx.zeros((BLOCK_M, 32), tl.float32, layout=mma)
    acc1 = tlx.zeros((BLOCK_M, 32), tl.float32, layout=mma)
    acc2 = tlx.zeros((BLOCK_M, 32), tl.float32, layout=mma)
    acc3 = tlx.zeros((BLOCK_M, 32), tl.float32, layout=mma)
    if full > lo:
        # Counting from lo: K(0) into slot 0, then K(1) and V(0); step b reads
        # K(b + 1) and V(b) and copies K(b + 2) and V(b + 1) into the slots
        # step b - 1 freed. The K copies past the last unmasked block repeat it.
        kp = k_ptrs + lo * k_step
        vp = v_ptrs + lo * v_step
        last = full - lo - 1
        tok = tlx.async_load(kp, tlx.local_view(k_buf, 0))
        tlx.async_load_commit_group([tok])
        tok_k = tlx.async_load(kp + tl.minimum(1, last) * k_step, tlx.local_view(k_buf, 1))
        tlx.async_load_commit_group([tok_k])
        tlx.async_load_wait_group(1)
        tl.debug_barrier()
        s = _qk_interleaved(q0, q1, q2, q3, tlx.local_view(k_buf, 0), vp, tlx.local_view(v_buf, 0), BLOCK_N)
        m_i, l_i, p, acc0, acc1, acc2, acc3 = _softmax(s, m_i, l_i, acc0, acc1, acc2, acc3, qk_scale,
                                                       Q.dtype.element_ty)
        for blk in tl.range(0, last, num_stages=1):
            cur = blk % 2
            nxt = 1 - cur
            tlx.async_load_wait_group(0)
            tl.debug_barrier()
            v_next = vp + (blk + 1) * v_step
            k_next = kp + tl.minimum(blk + 2, last) * k_step
            s, acc0, acc1, acc2, acc3 = _qk_pv_interleaved(q0, q1, q2, q3, p, tlx.local_view(k_buf, nxt),
                                                           tlx.local_view(v_buf, cur), acc0, acc1, acc2, acc3, v_next,
                                                           tlx.local_view(v_buf, nxt), k_next,
                                                           tlx.local_view(k_buf, cur), BLOCK_N)
            m_i, l_i, p, acc0, acc1, acc2, acc3 = _softmax(s, m_i, l_i, acc0, acc1, acc2, acc3, qk_scale,
                                                           Q.dtype.element_ty)
        tlx.async_load_wait_group(0)
        tl.debug_barrier()
        if OVERLAP_TAIL and full < n_blocks:
            tail_slot = 1 - last % 2
            tail_ok = (full * BLOCK_N + offs_n < k_len)[:, None]
            tok_k = tlx.async_load(k_ptrs + full * k_step, tlx.local_view(k_buf, tail_slot), mask=tail_ok)
            tok_v = tlx.async_load(v_ptrs + full * v_step, tlx.local_view(v_buf, tail_slot), mask=tail_ok)
            tlx.async_load_commit_group([tok_k, tok_v])
        acc0, acc1, acc2, acc3 = _pv(p, tlx.local_view(v_buf, last % 2), acc0, acc1, acc2, acc3)
        tl.debug_barrier()

    for blk in tl.range(full, n_blocks, num_stages=1):
        cols = blk * BLOCK_N + offs_n
        kv_ok = (cols < k_len)[:, None]
        slot = 0
        if OVERLAP_TAIL and blk == full and full > lo:
            slot = 1 - (full - lo - 1) % 2
        else:
            tok_k = tlx.async_load(k_ptrs + blk * k_step, tlx.local_view(k_buf, slot), mask=kv_ok)
            tok_v = tlx.async_load(v_ptrs + blk * v_step, tlx.local_view(v_buf, slot), mask=kv_ok)
            tlx.async_load_commit_group([tok_k, tok_v])
        tlx.async_load_wait_group(0)
        tl.debug_barrier()
        s = _qk(q0, q1, q2, q3, tlx.local_view(k_buf, slot), BLOCK_N)
        valid = cols[None, :] < k_len
        if IS_CAUSAL:
            valid = valid & (cols[None, :] <= offs_m[:, None] + causal_off)
        s = tl.where(valid, s, float("-inf"))
        m_i, l_i, p, acc0, acc1, acc2, acc3 = _softmax(s, m_i, l_i, acc0, acc1, acc2, acc3, qk_scale,
                                                       Q.dtype.element_ty)
        acc0, acc1, acc2, acc3 = _pv(p, tlx.local_view(v_buf, slot), acc0, acc1, acc2, acc3)
        tl.debug_barrier()

    if SPLIT > 0:
        tile = bh * num_m_blocks + m_block
        if split < n_splits - 1:
            _store_partial(Part, item, m_i, l_i, acc0, acc1, acc2, acc3, BLOCK_M, HEAD_DIM)
            tl.debug_barrier()
            tl.atomic_add(Count + tile, 1, sem="release", scope="gpu")
        elif n_splits > 1:
            while tl.atomic_add(Count + tile, 0, sem="relaxed", scope="gpu") < n_splits - 1:
                pass
            tl.atomic_add(Count + tile, 0, sem="acquire", scope="gpu")
            tl.store(Count + tile, 0)
            l_i, acc0, acc1, acc2, acc3 = _fold_partials(Part, item - split, n_splits - 1, m_i, l_i, acc0, acc1, acc2,
                                                         acc3, BLOCK_M, HEAD_DIM)

    if split == n_splits - 1:
        # A row that sees no keys (causal, q_len > k_len) has l_i = 0 and writes 0.
        inv = (1.0 / tl.where(l_i == 0.0, 1.0, l_i))[:, None]
        o_ptrs = Out + (q_start + offs_m)[:, None] * stride_ot + off_h * stride_oh + tl.arange(0, 32)[None, :]
        out_ty = Out.dtype.element_ty
        tl.store(o_ptrs, tlx.release_layout((acc0 * inv).to(out_ty)), mask=row_ok[:, None])
        tl.store(o_ptrs + 32, tlx.release_layout((acc1 * inv).to(out_ty)), mask=row_ok[:, None])
        tl.store(o_ptrs + 64, tlx.release_layout((acc2 * inv).to(out_ty)), mask=row_ok[:, None])
        tl.store(o_ptrs + 96, tlx.release_layout((acc3 * inv).to(out_ty)), mask=row_ok[:, None])


def _needs_i64_offsets(shape, stride, block):
    """Whether an element offset the kernel forms into a ``(tokens, heads, 128)`` tensor can reach 2**31.

    ``shape`` and ``stride`` are the tensor's. The kernel addresses whole ``block``-row tiles, so the masked rows of a
    sequence's last tile, up to ``block - 1`` past the last token, count, and it forms the K/V block step
    ``block * stride[0]`` even for a single token.
    """
    rows = max(shape[0], 2) + block - 1
    return (rows - 1) * stride[0] + (shape[1] - 1) * stride[1] + shape[2] - 1 >= 1 << 31


def _run_length(n_items, max_splits):
    # Items per XCD; a run that ends inside a tile extends to the tile's end.
    return triton.cdiv(n_items, 8) + max_splits - 1


@functools.lru_cache(maxsize=None)
def _split_plan(bh, num_m_blocks, cus):
    """``(SPLIT, items per (sequence, head), most splits of a tile)`` of a causal launch; SPLIT 0 is unsplit."""
    # No split fits once the unsplit tiles fill the CUs.
    for split in range(MIN_SPLIT, num_m_blocks if bh * num_m_blocks < cus else 0):
        items_per_bh = sum(m // split + 1 for m in range(num_m_blocks))
        max_splits = (num_m_blocks - 1) // split + 1
        if (_run_length(bh * items_per_bh, max_splits) <= cus // 8
                and bh * (items_per_bh - num_m_blocks) <= MAX_PARTIALS):
            return split, items_per_bh, max_splits
    return 0, num_m_blocks, 1


@functools.lru_cache(maxsize=None)
def _num_cus(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


_free_counters = {}
_scratch = {}


def _split_scratch(device, cus):
    """This stream's fp32 partials and per-tile counters; None if capturing and no zeroed counters are left.

    The counters start at zero and every launch returns them to zero.
    """
    key = (device, triton.runtime.driver.active.get_current_stream(device.index))
    scratch = _scratch.get(key)
    if scratch is None:
        free = _free_counters.setdefault(device, [])
        if not free:
            if torch.cuda.is_current_stream_capturing():
                return None
            free.extend(torch.zeros((COUNTER_ROWS, cus), device=device, dtype=torch.int32).unbind())
        # Per item: accumulator (64 x 128), row max, row sum.
        part = torch.empty((cus, BLOCK_M * (128 + 2)), device=device, dtype=torch.float32)
        scratch = _scratch[key] = (part, free.pop())
    return scratch


def _launch_plan(bh, max_seqlen_q, cus, causal):
    """Return the query tile size, tile count, and split plan."""
    num_m_blocks = triton.cdiv(max_seqlen_q, BLOCK_M)
    if causal and num_m_blocks >= 8 and bh * num_m_blocks < cus // 8:
        small_blocks = triton.cdiv(max_seqlen_q, 32)
        split, items_per_bh, max_splits = _split_plan(bh, small_blocks, cus)
        return 32, small_blocks, split, items_per_bh, max_splits
    split, items_per_bh, max_splits = _split_plan(bh, num_m_blocks, cus) if causal else (0, num_m_blocks, 1)
    return BLOCK_M, num_m_blocks, split, items_per_bh, max_splits


def flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, sm_scale, causal):
    """Launch the forward; inputs are validated by ``tlx.ops.flash_attn_varlen``."""
    heads, head_dim = q.shape[1], q.shape[2]
    if sm_scale is None:
        sm_scale = head_dim**-0.5
    out = torch.empty_like(q)
    bh = (cu_seqlens_q.shape[0] - 1) * heads
    cus = _num_cus(q.device)
    block_m, num_m_blocks, split, items_per_bh, max_splits = _launch_plan(bh, max_seqlen_q, cus, causal)
    if bh * num_m_blocks == 0:
        return out
    part = count = None
    if split:
        scratch = _split_scratch(q.device, cus)
        if scratch is None:
            split, items_per_bh, max_splits = 0, num_m_blocks, 1
        else:
            part, count = scratch
    n_items = bh * items_per_bh
    block_n = BIG_BLOCK_N if 0 < split <= BIG_BLOCK_N_MAX_SPLIT else BLOCK_N
    grid = (_run_length(n_items, max_splits) * 8, )
    q_stride, k_stride, v_stride, o_stride = q.stride(), k.stride(), v.stride(), out.stride()
    # Only the flags that are set are passed: every keyword argument adds host time to each launch.
    i64 = {}
    if _needs_i64_offsets(q.shape, q_stride, block_m):
        i64["USE_I64_Q_OFFSETS"] = True
    if _needs_i64_offsets(k.shape, k_stride, block_n) or _needs_i64_offsets(v.shape, v_stride, block_n):
        i64["USE_I64_KV_OFFSETS"] = True
    if _needs_i64_offsets(out.shape, o_stride, block_m):
        i64["USE_I64_O_OFFSETS"] = True
    _flash_attn_varlen_fwd[grid](q, k, v, out, cu_seqlens_q, cu_seqlens_k, part, count, q_stride[0], q_stride[1],
                                 k_stride[0], k_stride[1], v_stride[0], v_stride[1], o_stride[0], o_stride[1],
                                 sm_scale * 1.4426950408889634, heads, heads // k.shape[1], num_m_blocks, items_per_bh,
                                 n_items, BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=head_dim, IS_CAUSAL=causal,
                                 SPLIT=split, num_warps=NUM_WARPS, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1,
                                 **i64)
    return out
