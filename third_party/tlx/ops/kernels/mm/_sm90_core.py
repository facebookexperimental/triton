"""Shared Hopper cooperative GEMM pipeline for TLX ops and Inductor."""

from __future__ import annotations

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.jit
def _allocate_buffers(a_desc, b_desc, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NUM_STAGES: tl.constexpr,
                      NUM_MMA_GROUPS: tl.constexpr, A_ROW_MAJOR: tl.constexpr, B_ROW_MAJOR: tl.constexpr,
                      SKIP_B: tl.constexpr = False):
    block_m_split: tl.constexpr = BM // NUM_MMA_GROUPS

    if A_ROW_MAJOR:
        a = tlx.local_alloc(
            (block_m_split, BK),
            tlx.dtype_of(a_desc),
            NUM_STAGES * NUM_MMA_GROUPS,
        )
    else:
        a = tlx.local_alloc(
            (BK, block_m_split),
            tlx.dtype_of(a_desc),
            NUM_STAGES * NUM_MMA_GROUPS,
        )
    if SKIP_B:
        b = tlx.local_alloc((BK, 64), tlx.dtype_of(b_desc), 1)
    elif B_ROW_MAJOR:
        b = tlx.local_alloc((BK, BN), tlx.dtype_of(b_desc), NUM_STAGES)
    else:
        b = tlx.local_alloc((BN, BK), tlx.dtype_of(b_desc), NUM_STAGES)
    bars_empty_a = tlx.alloc_barriers(
        num_barriers=NUM_STAGES * NUM_MMA_GROUPS,
        arrive_count=1,
    )
    bars_full_a = tlx.alloc_barriers(
        num_barriers=NUM_STAGES * NUM_MMA_GROUPS,
        arrive_count=1,
    )
    bars_empty_b = tlx.alloc_barriers(
        num_barriers=NUM_STAGES,
        arrive_count=NUM_MMA_GROUPS,
    )
    bars_full_b = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)

    return a, b, bars_empty_a, bars_full_a, bars_empty_b, bars_full_b


@triton.jit
def _k_tile_range(K, split_id, BK: tl.constexpr, SPLIT_K: tl.constexpr):
    k_tiles = tl.cdiv(K, BK)
    if SPLIT_K == 1:
        return 0, k_tiles
    # Callers prune SPLIT_K so that every split owns at least one K tile; an
    # empty split would leave the consumer waiting on a barrier forever.
    k_tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_lo = split_id * k_tiles_per_split
    return k_lo, min(k_lo + k_tiles_per_split, k_tiles)


@triton.jit
def _run_producer(M, N, K, a_desc, b_desc, a, b, bars_empty_a, bars_full_a, bars_empty_b, bars_full_b,
                  NUM_SMS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  GROUP_SIZE_M: tl.constexpr, NUM_STAGES: tl.constexpr, NUM_MMA_GROUPS: tl.constexpr,
                  A_ROW_MAJOR: tl.constexpr, B_ROW_MAJOR: tl.constexpr, A_EVICTION: tl.constexpr,
                  SPLIT_K: tl.constexpr = 1, b_tail_desc=None, b_tail=None, N_TAIL: tl.constexpr = 0, b_tail2_desc=None,
                  b_tail2=None, N_TAIL2: tl.constexpr = 0, b_single=None):
    # BN is the tile's main power-of-two N piece; N_TAIL (and N_TAIL2) > 0 add
    # K-major B pieces after it, loaded onto the same full barrier.
    block_m_split: tl.constexpr = BM // NUM_MMA_GROUPS
    BN_TILE: tl.constexpr = BN + N_TAIL + N_TAIL2
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN_TILE)
    num_mn_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    phase = 1
    buf = 0

    for tile_id in range(start_pid, num_mn_tiles * SPLIT_K, NUM_SMS):
        mn_tile_id = tile_id % num_mn_tiles
        group_id = mn_tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((mn_tile_id % num_pid_in_group) % group_size_m)
        pid_n = (mn_tile_id % num_pid_in_group) // group_size_m
        # TMA coordinates must be int32; a dynamic M/N/K makes these int64.
        offset_am = (pid_m * BM).to(tl.int32)
        offset_bn = (pid_n * BN_TILE).to(tl.int32)
        k_lo, k_hi = _k_tile_range(K, tile_id // num_mn_tiles, BK, SPLIT_K)

        for k in range(k_lo, k_hi):
            offset_k = (k * BK).to(tl.int32)

            empty_a_0 = tlx.local_view(bars_empty_a, buf)
            full_a_0 = tlx.local_view(bars_full_a, buf)
            # Triton TR051: bounded unrolling misses the matching release
            # after the nested persistent loop revisits this ring slot.
            tlx.barrier_wait(empty_a_0, phase)  # noqa: TR051
            tlx.barrier_expect_bytes(
                full_a_0,
                block_m_split * BK * tlx.size_of(tlx.dtype_of(a_desc)),
            )
            data_a_0 = tlx.local_view(a, buf)
            if A_ROW_MAJOR:
                tlx.async_descriptor_load(
                    a_desc,
                    data_a_0,
                    [offset_am, offset_k],
                    full_a_0,
                    eviction_policy=A_EVICTION,
                )
            else:
                tlx.async_descriptor_load(
                    a_desc,
                    data_a_0,
                    [offset_k, offset_am],
                    full_a_0,
                    eviction_policy=A_EVICTION,
                )

            empty_b = tlx.local_view(bars_empty_b, buf)
            full_b = tlx.local_view(bars_full_b, buf)
            tlx.barrier_wait(empty_b, phase)
            tlx.barrier_expect_bytes(
                full_b,
                BN_TILE * BK * tlx.size_of(tlx.dtype_of(b_desc)),
            )
            data_b = tlx.local_view(b, buf)
            if b_single is not None:
                # One uniform-stride B buffer, filled by piece-wise boxes
                # at whole-atom row offsets.
                full = tlx.local_view(b_single, buf)
                tlx.async_descriptor_load(b_desc, tlx.local_slice(full, [0, 0], [BN, BK]), [offset_bn, offset_k],
                                          full_b)
                if N_TAIL > 0:
                    tlx.async_descriptor_load(b_tail_desc, tlx.local_slice(full, [BN, 0], [N_TAIL, BK]),
                                              [offset_bn + BN, offset_k], full_b)
                if N_TAIL2 > 0:
                    tlx.async_descriptor_load(b_tail2_desc, tlx.local_slice(full, [BN + N_TAIL, 0], [N_TAIL2, BK]),
                                              [offset_bn + BN + N_TAIL, offset_k], full_b)
            elif B_ROW_MAJOR:
                tlx.async_descriptor_load(
                    b_desc,
                    data_b,
                    [offset_k, offset_bn],
                    full_b,
                )
                if N_TAIL > 0:
                    tlx.async_descriptor_load(b_tail_desc, tlx.local_view(b_tail, buf), [offset_bn + BN, offset_k],
                                              full_b)
                if N_TAIL2 > 0:
                    tlx.async_descriptor_load(b_tail2_desc, tlx.local_view(b_tail2, buf),
                                              [offset_bn + BN + N_TAIL, offset_k], full_b)
            else:
                tlx.async_descriptor_load(
                    b_desc,
                    data_b,
                    [offset_bn, offset_k],
                    full_b,
                )
                if N_TAIL > 0:
                    tlx.async_descriptor_load(b_tail_desc, tlx.local_view(b_tail, buf), [offset_bn + BN, offset_k],
                                              full_b)
                if N_TAIL2 > 0:
                    tlx.async_descriptor_load(b_tail2_desc, tlx.local_view(b_tail2, buf),
                                              [offset_bn + BN + N_TAIL, offset_k], full_b)

            # The second consumer's A tile; a 64-row tile has a single consumer.
            if NUM_MMA_GROUPS == 2:
                a_1_index = buf + NUM_STAGES
                empty_a_1 = tlx.local_view(bars_empty_a, a_1_index)
                full_a_1 = tlx.local_view(bars_full_a, a_1_index)
                tlx.barrier_wait(empty_a_1, phase)
                tlx.barrier_expect_bytes(
                    full_a_1,
                    block_m_split * BK * tlx.size_of(tlx.dtype_of(a_desc)),
                )
                data_a_1 = tlx.local_view(a, a_1_index)
                if A_ROW_MAJOR:
                    tlx.async_descriptor_load(
                        a_desc,
                        data_a_1,
                        [offset_am + block_m_split, offset_k],
                        full_a_1,
                        eviction_policy=A_EVICTION,
                    )
                else:
                    tlx.async_descriptor_load(
                        a_desc,
                        data_a_1,
                        [offset_k, offset_am + block_m_split],
                        full_a_1,
                        eviction_policy=A_EVICTION,
                    )

            phase = phase ^ (buf == NUM_STAGES - 1)
            buf = (buf + 1) % NUM_STAGES


@triton.jit
def _consume_tile(K, a, b, bars_empty_a, bars_full_a, bars_empty_b, bars_full_b, buf, phase, consumer_id: tl.constexpr,
                  BK: tl.constexpr, NUM_STAGES: tl.constexpr, A_ROW_MAJOR: tl.constexpr, B_ROW_MAJOR: tl.constexpr,
                  B_ROWS: tl.constexpr = 0):
    last_buf = buf
    a_index = buf + NUM_STAGES * consumer_id
    full_a = tlx.local_view(bars_full_a, a_index)
    full_b = tlx.local_view(bars_full_b, buf)
    tlx.barrier_wait(full_a, phase)
    tlx.barrier_wait(full_b, phase)

    data_a = tlx.local_view(a, a_index)
    data_b = tlx.local_view(b, buf)
    if B_ROWS > 0:
        data_b = tlx.local_slice(data_b, [0, 0], [B_ROWS, BK])
    a_operand = data_a if A_ROW_MAJOR else tlx.local_trans(data_a)
    b_operand = data_b if B_ROW_MAJOR else tlx.local_trans(data_b)
    acc = tlx.async_dot(a_operand, b_operand)

    phase = phase ^ (buf == NUM_STAGES - 1)
    buf = (buf + 1) % NUM_STAGES

    for _ in range(1, tl.cdiv(K, BK)):
        a_index = buf + NUM_STAGES * consumer_id
        full_a = tlx.local_view(bars_full_a, a_index)
        full_b = tlx.local_view(bars_full_b, buf)
        tlx.barrier_wait(full_a, phase)
        # Triton TR051: bounded unrolling misses the producer's TMA
        # completion after the shared B ring wraps.
        tlx.barrier_wait(full_b, phase)  # noqa: TR051

        data_a = tlx.local_view(a, a_index)
        data_b = tlx.local_view(b, buf)
        if B_ROWS > 0:
            data_b = tlx.local_slice(data_b, [0, 0], [B_ROWS, BK])
        a_operand = data_a if A_ROW_MAJOR else tlx.local_trans(data_a)
        b_operand = data_b if B_ROW_MAJOR else tlx.local_trans(data_b)
        acc = tlx.async_dot(a_operand, b_operand, acc)
        acc = tlx.async_dot_wait(1, acc)

        empty_a = tlx.local_view(
            bars_empty_a,
            last_buf + NUM_STAGES * consumer_id,
        )
        empty_b = tlx.local_view(bars_empty_b, last_buf)
        tlx.barrier_arrive(empty_a)
        tlx.barrier_arrive(empty_b)

        last_buf = buf
        phase = phase ^ (buf == NUM_STAGES - 1)
        buf = (buf + 1) % NUM_STAGES

    acc = tlx.async_dot_wait(0, acc)
    empty_a = tlx.local_view(
        bars_empty_a,
        last_buf + NUM_STAGES * consumer_id,
    )
    empty_b = tlx.local_view(bars_empty_b, last_buf)
    tlx.barrier_arrive(empty_a)
    tlx.barrier_arrive(empty_b)

    return acc, buf, phase


@triton.jit
def _split_acc(acc, block_m_split: tl.constexpr, BN: tl.constexpr):
    acc = tl.reshape(acc, (block_m_split, 2, BN // 2))
    acc = tl.permute(acc, (0, 2, 1))
    acc_lo, acc_hi = tl.split(acc)
    acc_lo = tl.permute(tl.reshape(acc_lo, (block_m_split, 2, BN // 4)), (0, 2, 1))
    acc_0, acc_1 = tl.split(acc_lo)
    acc_hi = tl.permute(tl.reshape(acc_hi, (block_m_split, 2, BN // 4)), (0, 2, 1))
    acc_2, acc_3 = tl.split(acc_hi)
    return acc_0, acc_1, acc_2, acc_3


@triton.jit
def _split_acc2(acc, block_m_split: tl.constexpr, BN: tl.constexpr):
    acc = tl.permute(tl.reshape(acc, (block_m_split, 2, BN // 2)), (0, 2, 1))
    return tl.split(acc)


@triton.jit
def _store_subtile(c_desc, slot, acc, offset_m, offset_n):
    # A slot is reused every second store; waiting until at most one store is
    # pending guarantees the TMA engine has finished reading this slot.
    tlx.async_descriptor_store_wait(1)
    tlx.local_store(slot, acc.to(tlx.dtype_of(c_desc)))
    tlx.fence("async_shared")
    tlx.async_descriptor_store(c_desc, slot, [offset_m, offset_n])
