"""Shared Blackwell GEMM JIT core for TLX.ops and TorchTLX.

The direct ``sm100`` kernel and the Inductor template intentionally keep their
own launch and epilogue shells.  This module owns the common tile mapping,
MMA, and TMA producer implementation so those two entry points cannot drift.
"""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.extra.tlx.warp_spec import get_bufidx_phase


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, CLUSTER_N: tl.constexpr = 1, num_pid_n=None):
    if CLUSTER_N == 2:
        # (2,2) cluster: four consecutive tiles form a 2x2 (M-pair x N-pair)
        # block. rank%2 is M within the MMA pair, rank//2 is N; blocks
        # iterate M-pairs fastest within (M-group x all-N-pairs) groups,
        # mirroring the linear swizzle at block granularity.
        cluster_id = tile_id // 4
        rank = tile_id % 4
        x = rank % 2
        y = rank // 2
        mt2 = num_pid_m // 2
        nt2 = num_pid_n // 2
        ppmg = GROUP_SIZE_M // 2
        group = cluster_id // (ppmg * nt2)
        first_bm2 = group * ppmg
        bsize = min(mt2 - first_bm2, ppmg)
        r = cluster_id % (ppmg * nt2)
        bm2 = first_bm2 + (r % bsize)
        bn2 = r // bsize
        return 2 * bm2 + x, 2 * bn2 + y
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _compute_grid_info(
    M,
    N,
    K,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    GROUP_SIZE_M,
    SPLIT_K,
    NUM_CTAS: tl.constexpr,
    CAST_TO_INT32: tl.constexpr = False,
    CLUSTER_N: tl.constexpr = 1,
):
    """Compute the persistent grid shared by all three async tasks."""
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    if CAST_TO_INT32:
        num_pid_m = num_pid_m.to(tl.int32)
        num_pid_n = num_pid_n.to(tl.int32)
    # Pad M tiles to the cluster width so CTA pairs stay together.
    num_pid_m = (num_pid_m + NUM_CTAS - 1) // NUM_CTAS * NUM_CTAS
    if CLUSTER_N == 2:
        # Pad N tiles so (2,2) clusters cover whole 2x2 blocks.
        num_pid_n = (num_pid_n + 1) // 2 * 2
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    num_mn_tiles = num_pid_m * num_pid_n
    num_tiles = num_mn_tiles * SPLIT_K
    k_tiles_total = tl.cdiv(K, BLOCK_SIZE_K)
    if CAST_TO_INT32:
        k_tiles_total = k_tiles_total.to(tl.int32)
    return start_pid, num_pid_m, num_pid_n, num_pid_in_group, num_mn_tiles, num_tiles, k_tiles_total


@triton.jit
def _compute_k_tile_range(tile_id, num_mn_tiles, k_tiles_total, SPLIT_K: tl.constexpr):
    if SPLIT_K == 1:
        return 0, k_tiles_total
    split_id = tile_id // num_mn_tiles
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    k_tile_start = split_id * k_tiles_per_split
    k_tile_end = min(k_tile_start + k_tiles_per_split, k_tiles_total)
    return k_tile_start, k_tile_end


@triton.jit
def _issue_k_step_mmas(
    a_operand,
    buffers_B,
    buf,
    acc,
    release_bar,
    USE_ACC: tl.constexpr,
    TWO_CTAS: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    buffers_B_tail,
    acc_tail,
    N_TAIL: tl.constexpr,
    buffers_B_tail2,
    acc_tail2,
    N_TAIL2: tl.constexpr,
):
    """One K step of a tile whose N is split into pieces BLOCK_N0 [+ N_TAIL [+ N_TAIL2]].

    Each N piece is its own MMA. Only the last carries ``release_bar``:
    tcgen05 MMAs complete in issue order, so it covers every piece.
    """
    b_operand = tlx.local_trans(buffers_B[buf]) if not B_ROW_MAJOR else buffers_B[buf]
    if N_TAIL == 0:
        tlx.async_dot(a_operand, b_operand, acc, use_acc=USE_ACC, mBarriers=[release_bar], two_ctas=TWO_CTAS,
                      out_dtype=tl.float32)
    else:
        tlx.async_dot(a_operand, b_operand, acc, use_acc=USE_ACC, two_ctas=TWO_CTAS, out_dtype=tl.float32,
                      force_async=True)
        b_tail = tlx.local_trans(buffers_B_tail[buf]) if not B_ROW_MAJOR else buffers_B_tail[buf]
        if N_TAIL2 == 0:
            tlx.async_dot(a_operand, b_tail, acc_tail, use_acc=USE_ACC, mBarriers=[release_bar], two_ctas=TWO_CTAS,
                          out_dtype=tl.float32)
        else:
            tlx.async_dot(a_operand, b_tail, acc_tail, use_acc=USE_ACC, two_ctas=TWO_CTAS, out_dtype=tl.float32,
                          force_async=True)
            b_tail2 = tlx.local_trans(buffers_B_tail2[buf]) if not B_ROW_MAJOR else buffers_B_tail2[buf]
            tlx.async_dot(a_operand, b_tail2, acc_tail2, use_acc=USE_ACC, mBarriers=[release_bar], two_ctas=TWO_CTAS,
                          out_dtype=tl.float32)


@triton.jit
def _issue_composed_k_step(
    buffers_A,
    buffers_B,
    tmem_buffers,
    A_full_bars,
    A_empty_bars,
    release_bar,
    buf,
    k_cnt,
    cur_tmem_buf,
    USE_ACC: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    A_BUFFERS: tl.constexpr,
    N_PIECES: tl.constexpr,
    B_VIEW: tl.constexpr = 0,
    B_VIEW_N: tl.constexpr = 0,
    k_local=0,
    b_slot=0,
):
    """One K step whose A has its own channel (``A_BUFFERS > 0``), whose N is ``N_PIECES`` equal pieces, or
    whose B is a resident buffer read through a per-step view (``B_VIEW > 0``).

    Piece ``p`` of ring slot ``buf`` is ``buffers_B[buf * N_PIECES + p]`` and accumulates into
    ``tmem_buffers[cur_tmem_buf * N_PIECES + p]``. The last piece's MMA carries ``release_bar`` (the B slot).
    An own-channel A slot is the K step's sequence index ``k_cnt`` modulo ``A_BUFFERS``; it is released once
    every MMA of the step has completed.
    """
    if A_BUFFERS > 0:
        a_buf, a_phase = get_bufidx_phase(k_cnt, A_BUFFERS)
        tlx.barrier_wait(A_full_bars[a_buf], a_phase)
    else:
        a_buf = buf
    a_operand = tlx.local_trans(buffers_A[a_buf]) if not A_ROW_MAJOR else buffers_A[a_buf]
    for p in tl.static_range(N_PIECES):
        if B_VIEW > 0:
            # ``buffers_B[b_slot]`` is the caller's resident [K, N] slot; this step reads rows k_local * B_VIEW.
            b_operand = tlx.local_slice(buffers_B[b_slot], [k_local * B_VIEW, 0], [B_VIEW, B_VIEW_N])
        else:
            b_operand = tlx.local_trans(buffers_B[buf * N_PIECES +
                                                  p]) if not B_ROW_MAJOR else buffers_B[buf * N_PIECES + p]
        acc = tmem_buffers[cur_tmem_buf * N_PIECES + p]
        if p == N_PIECES - 1:
            tlx.async_dot(a_operand, b_operand, acc, use_acc=USE_ACC, mBarriers=[release_bar], out_dtype=tl.float32)
        else:
            tlx.async_dot(a_operand, b_operand, acc, use_acc=USE_ACC, out_dtype=tl.float32, force_async=True)
    if A_BUFFERS > 0:
        tlx.tcgen05_commit(A_empty_bars[a_buf])


@triton.jit
def _process_tile_mma_inner(
    k_tile_start,
    k_tile_end,
    NUM_SMEM_BUFFERS,
    NUM_MMA_GROUPS,
    NUM_TMEM_BUFFERS,
    buffers_A,
    buffers_B,
    tmem_buffers,
    A_smem_full_bars,
    B_smem_full_bars,
    A_smem_empty_bars,
    tmem_full_bars,
    cur_tmem_buf,
    tmem_empty_bars,
    tmem_write_phase,
    smem_accum_cnt,
    NUM_CTAS,
    cta_bars=None,
    pred_cta0=None,
    A_ROW_MAJOR: tl.constexpr = True,
    B_ROW_MAJOR: tl.constexpr = True,
    EXPLICIT_CTA_SYNC: tl.constexpr = False,
    pair_cta_base=0,
    buffers_B_tail=None,
    tmem_buffers_tail=None,
    N_TAIL: tl.constexpr = 0,
    buffers_B_tail2=None,
    tmem_buffers_tail2=None,
    N_TAIL2: tl.constexpr = 0,
    A_BUFFERS: tl.constexpr = 0,
    A_empty_bars=None,
    N_PIECES: tl.constexpr = 1,
    B_VIEW: tl.constexpr = 0,
    B_VIEW_N: tl.constexpr = 0,
    B_VIEW_SLOT=0,
):
    """Run one tile's MMA pipeline for either persistent scheduling shell.

    The TLX.ops CLC kernel uses collaborative TMA plus ``tcgen05_commit``.
    TorchTLX's static persistent shell retains its explicit CTA rendezvous and
    completion arrivals.  ``EXPLICIT_CTA_SYNC`` specializes those protocol
    differences away while sharing the actual tile pipeline.

    A non-power-of-two tile N is split into power-of-two pieces: the main
    piece plus ``N_TAIL`` (and ``N_TAIL2``) wide pieces with their own B and
    accumulator buffers, one MMA per piece per K step (``_issue_k_step_mmas``).

    Composition options (single CTA, one MMA group, the CLC protocol, no tails):

    * ``A_BUFFERS > 0``: A comes from its own channel of that depth, not from the B ring slot.
      ``A_smem_full_bars`` and ``A_empty_bars`` are that channel's barriers; ``A_smem_empty_bars``
      releases the B slot only. The A producer publishes one slot per K step, in K-step order.
    * ``N_PIECES > 1``: N is that many equal pieces per ring slot and per TMEM slot, all fed by one A
      (``_issue_composed_k_step``). ``tmem_full_bars`` / ``tmem_empty_bars`` guard the whole slot.
    * ``B_VIEW > 0``: B is slot ``B_VIEW_SLOT`` of a resident ``[K, B_VIEW_N]`` buffer (``buffers_B``), which the
      caller acquired and releases; K step ``k`` reads its rows ``[k * B_VIEW, (k + 1) * B_VIEW)``. The ring
      holds A alone.
    """
    # Any composition option, tested one by one so plain callers stay plain whatever the defaults.
    COMPOSED: tl.constexpr = A_BUFFERS > 0 or N_PIECES > 1 or B_VIEW > 0
    local_k_tiles = k_tile_end - k_tile_start
    buf, phase = get_bufidx_phase(smem_accum_cnt, NUM_SMEM_BUFFERS)

    if not EXPLICIT_CTA_SYNC and NUM_MMA_GROUPS == 1:
        tlx.barrier_wait(tmem_empty_bars[cur_tmem_buf], tmem_write_phase ^ 1)

    if COMPOSED:
        tl.static_assert(NUM_MMA_GROUPS == 1 and NUM_CTAS == 1 and not EXPLICIT_CTA_SYNC and N_TAIL == 0,
                         "A_BUFFERS / N_PIECES / B_VIEW need the single-CTA CLC protocol")
        tl.static_assert(B_VIEW == 0 or (A_BUFFERS == 0 and N_PIECES == 1), "B_VIEW reads A from the ring, one piece")
        tlx.barrier_wait(B_smem_full_bars[buf], phase)
        _issue_composed_k_step(buffers_A, buffers_B, tmem_buffers, A_smem_full_bars, A_empty_bars,
                               A_smem_empty_bars[buf], buf, smem_accum_cnt, cur_tmem_buf, False, A_ROW_MAJOR,
                               B_ROW_MAJOR, A_BUFFERS, N_PIECES, B_VIEW, B_VIEW_N, 0, B_VIEW_SLOT)
        smem_accum_cnt += 1
        for kk in range(1, local_k_tiles):
            buf += 1
            if buf == NUM_SMEM_BUFFERS:
                buf = 0
                phase ^= 1
            tlx.barrier_wait(B_smem_full_bars[buf], phase)
            _issue_composed_k_step(buffers_A, buffers_B, tmem_buffers, A_smem_full_bars, A_empty_bars,
                                   A_smem_empty_bars[buf], buf, smem_accum_cnt, cur_tmem_buf, True, A_ROW_MAJOR,
                                   B_ROW_MAJOR, A_BUFFERS, N_PIECES, B_VIEW, B_VIEW_N, kk, B_VIEW_SLOT)
            smem_accum_cnt += 1
        tlx.tcgen05_commit(tmem_full_bars[cur_tmem_buf])
        return smem_accum_cnt
    # The plain path is the else branch, so a composition option's operands never meet its indexing.
    else:
        # The CLC single-group path aliases B_smem_full_bars to A_smem_full_bars.
        # The static template keeps them separate and therefore waits on both.
        tlx.barrier_wait(B_smem_full_bars[buf], phase)

        for group_id in tl.static_range(NUM_MMA_GROUPS):
            a_buf = group_id * NUM_SMEM_BUFFERS + buf
            acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf

            if EXPLICIT_CTA_SYNC or NUM_MMA_GROUPS > 1:
                tlx.barrier_wait(A_smem_full_bars[a_buf], phase)
                cur_barrier_idx = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf
                tlx.barrier_wait(tmem_empty_bars[cur_barrier_idx], tmem_write_phase ^ 1)

            if EXPLICIT_CTA_SYNC and NUM_CTAS == 2:
                tlx.barrier_arrive(cta_bars[a_buf], arrive_count=1, remote_cta_rank=pair_cta_base)
                tlx.barrier_wait(cta_bars[a_buf], phase=phase, pred=pred_cta0)

            a_operand = tlx.local_trans(buffers_A[a_buf]) if not A_ROW_MAJOR else buffers_A[a_buf]
            _issue_k_step_mmas(
                a_operand,
                buffers_B,
                buf,
                tmem_buffers[acc_buf],
                A_smem_empty_bars[a_buf],
                False,
                NUM_CTAS == 2,
                B_ROW_MAJOR,
                buffers_B_tail,
                tmem_buffers_tail[acc_buf] if N_TAIL > 0 else None,
                N_TAIL,
                buffers_B_tail2,
                tmem_buffers_tail2[acc_buf] if N_TAIL2 > 0 else None,
                N_TAIL2,
            )
            if not EXPLICIT_CTA_SYNC:
                if local_k_tiles == 1:
                    tlx.tcgen05_commit(tmem_full_bars[acc_buf], two_ctas=NUM_CTAS == 2)

        smem_accum_cnt += 1

        # The CLC shell peels the last K step to signal each group's accumulator right after the group's last MMA.
        LAST_PEELED: tl.constexpr = 0 if EXPLICIT_CTA_SYNC else 1
        for _ in range(1, local_k_tiles - LAST_PEELED):
            if EXPLICIT_CTA_SYNC:
                buf, phase = get_bufidx_phase(smem_accum_cnt, NUM_SMEM_BUFFERS)
            else:
                # Avoid a non-power-of-two divide/modulo in the CLC hot loop.
                buf += 1
                if buf == NUM_SMEM_BUFFERS:
                    buf = 0
                    phase ^= 1

            tlx.barrier_wait(B_smem_full_bars[buf], phase)

            for group_id in tl.static_range(NUM_MMA_GROUPS):
                a_buf = group_id * NUM_SMEM_BUFFERS + buf
                acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf

                if EXPLICIT_CTA_SYNC or NUM_MMA_GROUPS > 1:
                    tlx.barrier_wait(A_smem_full_bars[a_buf], phase)

                if EXPLICIT_CTA_SYNC and NUM_CTAS == 2:
                    tlx.barrier_arrive(cta_bars[a_buf], arrive_count=1, remote_cta_rank=pair_cta_base)
                    tlx.barrier_wait(cta_bars[a_buf], phase=phase, pred=pred_cta0)

                a_operand = tlx.local_trans(buffers_A[a_buf]) if not A_ROW_MAJOR else buffers_A[a_buf]
                _issue_k_step_mmas(
                    a_operand,
                    buffers_B,
                    buf,
                    tmem_buffers[acc_buf],
                    A_smem_empty_bars[a_buf],
                    True,
                    NUM_CTAS == 2,
                    B_ROW_MAJOR,
                    buffers_B_tail,
                    tmem_buffers_tail[acc_buf] if N_TAIL > 0 else None,
                    N_TAIL,
                    buffers_B_tail2,
                    tmem_buffers_tail2[acc_buf] if N_TAIL2 > 0 else None,
                    N_TAIL2,
                )

            smem_accum_cnt += 1

        if EXPLICIT_CTA_SYNC:
            last_buf, last_phase = get_bufidx_phase(smem_accum_cnt - 1, NUM_SMEM_BUFFERS)
            for group_id in tl.static_range(NUM_MMA_GROUPS):
                a_buf = group_id * NUM_SMEM_BUFFERS + last_buf
                tlx.barrier_wait(A_smem_empty_bars[a_buf], last_phase)
                acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf
                tlx.barrier_arrive(tmem_full_bars[acc_buf], 1)
        elif local_k_tiles > 1:
            buf += 1
            if buf == NUM_SMEM_BUFFERS:
                buf = 0
                phase ^= 1

            tlx.barrier_wait(B_smem_full_bars[buf], phase)

            for group_id in tl.static_range(NUM_MMA_GROUPS):
                a_buf = group_id * NUM_SMEM_BUFFERS + buf
                acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf

                if NUM_MMA_GROUPS > 1:
                    tlx.barrier_wait(A_smem_full_bars[a_buf], phase)

                a_operand = tlx.local_trans(buffers_A[a_buf]) if not A_ROW_MAJOR else buffers_A[a_buf]
                _issue_k_step_mmas(
                    a_operand,
                    buffers_B,
                    buf,
                    tmem_buffers[acc_buf],
                    A_smem_empty_bars[a_buf],
                    True,
                    NUM_CTAS == 2,
                    B_ROW_MAJOR,
                    buffers_B_tail,
                    tmem_buffers_tail[acc_buf] if N_TAIL > 0 else None,
                    N_TAIL,
                    buffers_B_tail2,
                    tmem_buffers_tail2[acc_buf] if N_TAIL2 > 0 else None,
                    N_TAIL2,
                )
                # Track completion asynchronously, per group: the epilogue can
                # start on this group while the later groups' last MMAs run, and
                # the MMA task can begin its next tile while they drain.
                tlx.tcgen05_commit(tmem_full_bars[acc_buf], two_ctas=NUM_CTAS == 2)

            smem_accum_cnt += 1

        return smem_accum_cnt


@triton.jit
def _expect_and_load(
    desc,
    dst,
    offset0,
    offset1,
    full_bar,
    expected_bytes,
    is_leader,
    MULTICAST_TMA: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    EXPECT_BYTES: tl.constexpr = True,
    USE_MCAST: tl.constexpr = False,
):
    if EXPECT_BYTES:
        if MULTICAST_TMA:
            tlx.barrier_expect_bytes(full_bar, expected_bytes, pred=is_leader)
        else:
            tlx.barrier_expect_bytes(full_bar, expected_bytes)
    # USE_MCAST issues one leader-only TMA with a true data-multicast mask.
    # Under (2,2), the y==0 leader (ranks 0,1) covers its M-row pair ({0,2}
    # or {1,3}); completion lands on every target's barrier, so expects stay
    # unpredicated 1x and no consumer-side forwarding is needed. The pred is
    # derived here (not forwarded) since caller-passed None arrives as
    # tl.constexpr(None) via jit arg specialization.
    # TODO(njriasan): try again later — (2,2) A-multicast is KNOWN-BROKEN
    # on B200. Correct-A groups {0,2},{1,3} span MMA pairs (SMs); cross-SM
    # multicast targets receive completion WITHOUT data (silent
    # corruption), and configs with an issuerless pair fault (Xid 43).
    # Self/within-pair delivery works. Keep MULTICAST_A=False until
    # validated on a fixed stack.
    if USE_MCAST:
        mcast_rank = tlx.cluster_cta_rank()
        issue_pred = mcast_rank < 2
        mcast_targets = [mcast_rank, mcast_rank + 2]
    else:
        issue_pred = None
        mcast_targets = []
    if TRANSPOSED:
        tlx.async_descriptor_load(
            desc,
            dst,
            [offset1, offset0],
            full_bar,
            pred=issue_pred,
            eviction_policy="evict_last",
            multicast_targets=mcast_targets,
            two_ctas=MULTICAST_TMA,
        )
    else:
        tlx.async_descriptor_load(
            desc,
            dst,
            [offset0, offset1],
            full_bar,
            pred=issue_pred,
            eviction_policy="evict_last",
            multicast_targets=mcast_targets,
            two_ctas=MULTICAST_TMA,
        )


@triton.jit
def _process_tile_producer_inner(
    tile_id,
    num_pid_in_group,
    num_pid_m,
    num_mn_tiles,
    GROUP_SIZE_M,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    NUM_MMA_GROUPS,
    k_tile_start,
    k_tile_end,
    NUM_SMEM_BUFFERS,
    a_desc,
    b_desc,
    buffers_A,
    buffers_B,
    A_smem_full_bars,
    B_smem_full_bars,
    A_smem_empty_bars,
    smem_accum_cnt,
    NUM_CTAS,
    cluster_cta_rank,
    SPLIT_K: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr = True,
    B_ROW_MAJOR: tl.constexpr = True,
    MULTICAST_TMA: tl.constexpr = True,
    MULTICAST_A: tl.constexpr = False,
    CLUSTER_N: tl.constexpr = 1,
    num_pid_n=None,
    b_tail_desc=None,
    buffers_B_tail=None,
    N_TAIL: tl.constexpr = 0,
    b_tail2_desc=None,
    buffers_B_tail2=None,
    N_TAIL2: tl.constexpr = 0,
):
    """Load one tile's operands for either persistent scheduling shell.

    ``BLOCK_SIZE_N`` is the tile's main power-of-two N piece. With ``N_TAIL``
    (and ``N_TAIL2``) > 0 each K step also loads those B pieces (the columns
    after the main piece) onto the same full barrier as B.
    """
    mn_tile_id = tile_id if SPLIT_K == 1 else tile_id % num_mn_tiles
    pid_m, pid_n = _compute_pid(mn_tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, CLUSTER_N, num_pid_n)
    dsize: tl.constexpr = tlx.size_of(tlx.dtype_of(b_desc))
    BLOCK_M_SPLIT: tl.constexpr = BLOCK_SIZE_M // NUM_MMA_GROUPS
    # Pair-relative N-half: identical for (2,1)/(1,1); ranks 0..3 split the
    # same halves within each MMA pair under (2,2).
    pair_rank = cluster_cta_rank % 2
    BLOCK_N_TILE: tl.constexpr = BLOCK_SIZE_N + N_TAIL + N_TAIL2
    offs_bn = pid_n * BLOCK_N_TILE + pair_rank * (BLOCK_SIZE_N // NUM_CTAS)
    offs_bn_tail = pid_n * BLOCK_N_TILE + BLOCK_SIZE_N + pair_rank * (N_TAIL // NUM_CTAS)
    offs_bn_tail2 = pid_n * BLOCK_N_TILE + BLOCK_SIZE_N + N_TAIL + pair_rank * (N_TAIL2 // NUM_CTAS)
    b_expected_bytes: tl.constexpr = dsize * BLOCK_N_TILE * BLOCK_SIZE_K // NUM_CTAS
    a_expected_bytes: tl.constexpr = dsize * BLOCK_M_SPLIT * BLOCK_SIZE_K
    use_multicast: tl.constexpr = MULTICAST_TMA and NUM_CTAS == 2
    use_mcast_a: tl.constexpr = MULTICAST_A and NUM_CTAS == 2
    assert not (use_multicast and use_mcast_a), "two_ctas completion routing and data multicast are exclusive"
    is_leader = cluster_cta_rank == 0

    local_k_tiles = k_tile_end - k_tile_start
    buf, phase = get_bufidx_phase(smem_accum_cnt, NUM_SMEM_BUFFERS)

    for k_idx in range(0, local_k_tiles):
        k = k_tile_start + k_idx
        offs_k = k * BLOCK_SIZE_K
        offs_am = pid_m * BLOCK_SIZE_M

        if NUM_MMA_GROUPS == 1 and MULTICAST_TMA:
            tlx.barrier_wait(A_smem_empty_bars[buf], phase ^ 1)
            combined_bytes: tl.constexpr = b_expected_bytes + a_expected_bytes
            _expect_and_load(
                b_desc,
                buffers_B[buf],
                offs_k,
                offs_bn,
                A_smem_full_bars[buf],
                combined_bytes * NUM_CTAS if use_multicast else combined_bytes,
                is_leader,
                use_multicast,
                not B_ROW_MAJOR,
            )
            if N_TAIL > 0:
                _expect_and_load(
                    b_tail_desc,
                    buffers_B_tail[buf],
                    offs_k,
                    offs_bn_tail,
                    A_smem_full_bars[buf],
                    0,
                    is_leader,
                    use_multicast,
                    not B_ROW_MAJOR,
                    EXPECT_BYTES=False,
                )
            if N_TAIL2 > 0:
                _expect_and_load(
                    b_tail2_desc,
                    buffers_B_tail2[buf],
                    offs_k,
                    offs_bn_tail2,
                    A_smem_full_bars[buf],
                    0,
                    is_leader,
                    use_multicast,
                    not B_ROW_MAJOR,
                    EXPECT_BYTES=False,
                )
            _expect_and_load(
                a_desc,
                buffers_A[buf],
                offs_am,
                offs_k,
                A_smem_full_bars[buf],
                combined_bytes * NUM_CTAS if use_multicast else combined_bytes,
                is_leader,
                use_multicast,
                not A_ROW_MAJOR,
                EXPECT_BYTES=False,
                USE_MCAST=use_mcast_a,
            )
        else:
            a0_buf = buf
            tlx.barrier_wait(A_smem_empty_bars[a0_buf], phase ^ 1)
            _expect_and_load(
                a_desc,
                buffers_A[a0_buf],
                offs_am,
                offs_k,
                A_smem_full_bars[a0_buf],
                a_expected_bytes * NUM_CTAS if use_multicast else a_expected_bytes,
                is_leader,
                use_multicast,
                not A_ROW_MAJOR,
                USE_MCAST=use_mcast_a,
            )

            last_a_buf = (NUM_MMA_GROUPS - 1) * NUM_SMEM_BUFFERS + buf
            tlx.barrier_wait(A_smem_empty_bars[last_a_buf], phase ^ 1)
            _expect_and_load(
                b_desc,
                buffers_B[buf],
                offs_k,
                offs_bn,
                B_smem_full_bars[buf],
                b_expected_bytes * NUM_CTAS if use_multicast else b_expected_bytes,
                is_leader,
                use_multicast,
                not B_ROW_MAJOR,
            )
            if N_TAIL > 0:
                _expect_and_load(
                    b_tail_desc,
                    buffers_B_tail[buf],
                    offs_k,
                    offs_bn_tail,
                    B_smem_full_bars[buf],
                    0,
                    is_leader,
                    use_multicast,
                    not B_ROW_MAJOR,
                    EXPECT_BYTES=False,
                )
            if N_TAIL2 > 0:
                _expect_and_load(
                    b_tail2_desc,
                    buffers_B_tail2[buf],
                    offs_k,
                    offs_bn_tail2,
                    B_smem_full_bars[buf],
                    0,
                    is_leader,
                    use_multicast,
                    not B_ROW_MAJOR,
                    EXPECT_BYTES=False,
                )

            for group_id in tl.static_range(1, NUM_MMA_GROUPS):
                a_buf = group_id * NUM_SMEM_BUFFERS + buf
                if not MULTICAST_TMA or group_id != NUM_MMA_GROUPS - 1:
                    tlx.barrier_wait(A_smem_empty_bars[a_buf], phase ^ 1)
                offs_am_group = offs_am + group_id * BLOCK_M_SPLIT
                _expect_and_load(
                    a_desc,
                    buffers_A[a_buf],
                    offs_am_group,
                    offs_k,
                    A_smem_full_bars[a_buf],
                    a_expected_bytes * NUM_CTAS if use_multicast else a_expected_bytes,
                    is_leader,
                    use_multicast,
                    not A_ROW_MAJOR,
                    USE_MCAST=use_mcast_a,
                )

        smem_accum_cnt += 1
        if MULTICAST_TMA:
            # The direct kernel keeps this counter incrementally to avoid
            # non-power-of-two division in the hot loop.
            buf += 1
            if buf == NUM_SMEM_BUFFERS:
                buf = 0
                phase ^= 1
        else:
            buf, phase = get_bufidx_phase(smem_accum_cnt, NUM_SMEM_BUFFERS)

    return smem_accum_cnt


@triton.jit
def _producer_tail(
    A_smem_empty_bars,
    smem_accum_cnt,
    NUM_SMEM_BUFFERS: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
):
    """Wait until the MMA has released every SMEM stage, before a paired CTA's producer exits.

    With two CTAs, CTA0's MMA releases each stage with an asynchronous ``tcgen05_commit`` that arrives on both CTAs'
    barriers. Nothing waits for the releases of the last ``NUM_SMEM_BUFFERS`` stages, so a CTA could exit while one of
    those arrives is still in flight to its shared memory. This is CUTLASS's ``producer_tail``.
    """
    for i in range(NUM_SMEM_BUFFERS):
        buf, phase = get_bufidx_phase(smem_accum_cnt + i, NUM_SMEM_BUFFERS)
        for group_id in tl.static_range(NUM_MMA_GROUPS):
            tlx.barrier_wait(A_smem_empty_bars[group_id * NUM_SMEM_BUFFERS + buf], phase ^ 1)


@triton.jit
def _run_static_mma_task(
    M,
    N,
    K,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    GROUP_SIZE_M,
    SPLIT_K,
    NUM_CTAS,
    NUM_SMS,
    NUM_SMEM_BUFFERS,
    NUM_MMA_GROUPS,
    NUM_TMEM_BUFFERS,
    buffers_A,
    buffers_B,
    tmem_buffers,
    A_smem_full_bars,
    B_smem_full_bars,
    A_smem_empty_bars,
    tmem_full_bars,
    tmem_empty_bars,
    cta_bars,
    pred_cta0,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    CLUSTER_N: tl.constexpr = 1,
    pair_cta_base=0,
):
    (
        start_pid,
        _,
        _,
        _,
        num_mn_tiles,
        num_tiles,
        k_tiles_total,
    ) = _compute_grid_info(
        M,
        N,
        K,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        GROUP_SIZE_M,
        SPLIT_K,
        NUM_CTAS,
        CAST_TO_INT32=True,
        CLUSTER_N=CLUSTER_N,
    )

    tmem_accum_cnt = 0
    smem_accum_cnt = 0
    tile_id = start_pid
    while tile_id < num_tiles:
        k_tile_start, k_tile_end = _compute_k_tile_range(tile_id, num_mn_tiles, k_tiles_total, SPLIT_K)
        if SPLIT_K == 1 or k_tile_end > k_tile_start:
            cur_tmem_buf, tmem_write_phase = get_bufidx_phase(tmem_accum_cnt, NUM_TMEM_BUFFERS)
            smem_accum_cnt = _process_tile_mma_inner(
                k_tile_start,
                k_tile_end,
                NUM_SMEM_BUFFERS,
                NUM_MMA_GROUPS,
                NUM_TMEM_BUFFERS,
                buffers_A,
                buffers_B,
                tmem_buffers,
                A_smem_full_bars,
                B_smem_full_bars,
                A_smem_empty_bars,
                tmem_full_bars,
                cur_tmem_buf,
                tmem_empty_bars,
                tmem_write_phase,
                smem_accum_cnt,
                NUM_CTAS,
                cta_bars,
                pred_cta0,
                A_ROW_MAJOR,
                B_ROW_MAJOR,
                EXPLICIT_CTA_SYNC=True,
                pair_cta_base=pair_cta_base,
            )
            tmem_accum_cnt += 1
        tile_id += NUM_SMS


@triton.jit
def _run_static_producer_task(
    M,
    N,
    K,
    BLOCK_SIZE_M,
    BLOCK_SIZE_N,
    BLOCK_SIZE_K,
    GROUP_SIZE_M,
    SPLIT_K,
    NUM_CTAS,
    NUM_SMS,
    NUM_SMEM_BUFFERS,
    NUM_MMA_GROUPS,
    a_desc,
    b_desc,
    buffers_A,
    buffers_B,
    A_smem_full_bars,
    B_smem_full_bars,
    A_smem_empty_bars,
    cluster_cta_rank,
    A_ROW_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
):
    (
        start_pid,
        num_pid_m,
        _,
        num_pid_in_group,
        num_mn_tiles,
        num_tiles,
        k_tiles_total,
    ) = _compute_grid_info(
        M,
        N,
        K,
        BLOCK_SIZE_M,
        BLOCK_SIZE_N,
        BLOCK_SIZE_K,
        GROUP_SIZE_M,
        SPLIT_K,
        NUM_CTAS,
        CAST_TO_INT32=True,
    )

    smem_accum_cnt = 0
    tile_id = start_pid
    while tile_id < num_tiles:
        k_tile_start, k_tile_end = _compute_k_tile_range(tile_id, num_mn_tiles, k_tiles_total, SPLIT_K)
        if SPLIT_K == 1 or k_tile_end > k_tile_start:
            smem_accum_cnt = _process_tile_producer_inner(
                tile_id,
                num_pid_in_group,
                num_pid_m,
                num_mn_tiles,
                GROUP_SIZE_M,
                BLOCK_SIZE_M,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                NUM_MMA_GROUPS,
                k_tile_start,
                k_tile_end,
                NUM_SMEM_BUFFERS,
                a_desc,
                b_desc,
                buffers_A,
                buffers_B,
                A_smem_full_bars,
                B_smem_full_bars,
                A_smem_empty_bars,
                smem_accum_cnt,
                NUM_CTAS,
                cluster_cta_rank,
                SPLIT_K,
                A_ROW_MAJOR,
                B_ROW_MAJOR,
                MULTICAST_TMA=False,
            )
        tile_id += NUM_SMS
