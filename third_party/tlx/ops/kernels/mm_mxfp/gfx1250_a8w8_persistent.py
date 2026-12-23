"""Specialized persistent A8W8 GEMM for gfx1250.

The kernel computes ``C = A @ B.T`` from E4M3 operands with one E8M0 scale
per 32 K elements of each row, and stores FP16 or BF16. A and B are packed
in row pairs so one TDM row moves both rows for a K step. The ``wave256``
scale layout gives each wave its scales in one LDS read per operand.

Each four-wave workgroup computes 256x256 tiles with K steps of 128. TDM
loads fill a four-slot LDS ring, and 4x4 clusters share inputs by multicast.
This kernel builds on the tuned row-paired schedule in ``gfx1250.py``:
it reads the next K step from LDS into registers while computing the
current step, and prefetches A into L2 for K >= 8192.

At a tile boundary, the next tile's first K step is already in registers.
The epilogue reuses its freed A and B regions in LDS to stage ``c01`` and
``c10``; ``c00`` and ``c11`` share the dedicated C slot. Each quadrant uses
one TDM store, overlapped with computation of the next tile's first step
when there is a next tile.
"""

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

RING = tl.constexpr(4)  # LDS ring slots, each holding one K step
LOADS = tl.constexpr(2)  # TDM loads per K step: A and B data, then A and B scales
GROUP_M = tl.constexpr(8)  # M tiles per group in the tile order


@triton.jit
def _remap_cluster(cluster, NUM_CLUSTERS: tl.constexpr):
    # Returns the position in the tile order of the cluster launched as number `cluster`.
    # Assumes cluster c runs on XCD c % 8. Of every 16 consecutive clusters, the two that run on
    # the same XCD get adjacent positions, so each XCD works on neighbouring tiles.
    aligned = NUM_CLUSTERS // 16 * 16
    if cluster >= aligned:
        return cluster
    xcd = cluster % 8
    local = cluster // 8
    return (local // 2) * 16 + xcd * 2 + local % 2


@triton.jit
def _tile_origin(tile, num_n):
    # Returns (first A and C row, first B row and C column) of output tile `tile`.
    # Tiles are ordered in groups of 8 M tiles. Within a group, each 4x4 cluster of 16
    # consecutive tiles covers 4 M tiles by 4 N tiles: rank r is M tile r % 4, N tile r // 4.
    group = tile // (GROUP_M * num_n)
    first_m = group * GROUP_M
    local = tile % (GROUP_M * num_n)
    cluster = local // 16
    rank = local % 16
    return (first_m + 4 * (cluster % 2) + rank % 4) * 256, (4 * (cluster // 2) + rank // 4) * 256


@triton.jit
def _descriptors_at(a_desc, b_desc, as_desc, bs_desc, off_m, off_n):
    # Returns the four TDM descriptors moved to the tile at A row off_m and B row off_n.
    ad = tlx.update_tensor_descriptor(a_desc, add_offsets=[off_m // 128, 0, 0], clamp_bounds=False)
    bd = tlx.update_tensor_descriptor(b_desc, add_offsets=[off_n // 128, 0, 0], clamp_bounds=False)
    asd = tlx.update_tensor_descriptor(as_desc, add_offsets=[off_m // 256, 0], clamp_bounds=False)
    bsd = tlx.update_tensor_descriptor(bs_desc, add_offsets=[off_n // 256, 0], clamp_bounds=False)
    return ad, bd, asd, bsd


@triton.jit
def _load_k_step(ad, bd, asd, bsd, a_buf, b_buf, as_buf, bs_buf, k, slot):
    # Issues the two asynchronous TDM loads that copy K step `k` of a tile from global memory
    # into ring slot `slot`. ad, bd, asd, bsd are the descriptors already moved to the tile.
    # Load 1 copies A (issued by waves 0 and 2) and B (waves 1 and 3);
    # load 2 copies their scales.
    # Multicast: the 4 workgroups of the cluster with the same rank % 4 load the same A rows,
    # the 4 with the same rank // 4 the same B rows; the masks name those workgroups.
    rank = tlx.cluster_cta_rank()
    a_mask = 0x1111 << (rank % 4)
    b_mask = 0xF << (4 * (rank // 4))
    # One row pair (2 x 128 bytes) is contiguous in global memory: load it as one 256-byte row.
    a_view = tlx.local_reshape(tlx.local_view(a_buf, slot), [2, 64, 256])
    b_view = tlx.local_reshape(tlx.local_view(b_buf, slot), [2, 64, 256])
    tlx.async_amd_descriptor_load_fused([
        (tlx.update_tensor_descriptor(ad, add_offsets=[0, 0, k * 2 * 128], clamp_bounds=False), a_view, 5),
        (tlx.update_tensor_descriptor(bd, add_offsets=[0, 0, k * 2 * 128], clamp_bounds=False), b_view, 10),
    ], multicast_masks=[a_mask, b_mask])
    tlx.async_amd_descriptor_load_fused([
        (tlx.update_tensor_descriptor(asd, add_offsets=[0, k * 1024], clamp_bounds=False), tlx.local_view(as_buf,
                                                                                                          slot), 5),
        (tlx.update_tensor_descriptor(bsd, add_offsets=[0, k * 1024], clamp_bounds=False), tlx.local_view(bs_buf,
                                                                                                          slot), 10),
    ], multicast_masks=[a_mask, b_mask])


@triton.jit
def _prefetch_a(a_pf, off_m, k, K_STEPS: tl.constexpr):
    # Requests K steps k .. k + 3 of a quarter of the A rows of the tile at A row off_m into the
    # L2 cache, ahead of the TDM loads of those steps. a_pf describes all of A as
    # [tile, row pair, byte].
    # One call is 128 lines of 256 bytes (32 row pairs x 4 K steps): one line per lane, one
    # prefetch instruction per wave. The 4 workgroups of the cluster that load the same A rows
    # (same rank % 4) each take a different quarter, chosen by rank // 4.
    # Only A is prefetched: prefetching B gains nothing, and a second prefetch in a K step
    # delays that step's LDS reads.
    # The prefetch is non-speculative: it looks up the translation of its address even when it
    # is not cached, and an unmapped address is a fault on the host. k is therefore clamped so
    # that the four K steps stay inside the tile's K range, which keeps every address inside A.
    koff = tl.minimum(k, K_STEPS - 4) * 256
    rank = tlx.cluster_cta_rank()
    tlx.amd_descriptor_prefetch_tensor(a_pf, [off_m // 256, (rank // 4) * 32, koff])


@triton.jit
def _a_half_view(a_buf, slot, HALF: tl.constexpr):
    # Returns the LDS view of A rows [HALF * 128, HALF * 128 + 128) of a slot.
    view = tlx.local_reshape(tlx.local_view(a_buf, slot % RING), [256, 128])
    return tlx.local_slice(view, [HALF * 128, 0], [128, 128])


@triton.jit
def _b_half_view(b_buf, slot, HALF: tl.constexpr):
    # Returns the LDS view of B rows [HALF * 128, HALF * 128 + 128) of a slot, transposed to [K, N].
    view = tlx.local_reshape(tlx.local_view(b_buf, slot % RING), [256, 128])
    return tlx.local_trans(tlx.local_slice(view, [HALF * 128, 0], [128, 128]))


@triton.jit
def _scale_view(s_buf, slot):
    # Returns the LDS view [256 rows, 4 scales] of one scale slot.
    view = tlx.local_reshape(tlx.local_view(s_buf, slot % RING), [2, 32, 2, 2, 4])
    view = tlx.local_trans(view, (2, 3, 0, 1, 4))
    return tlx.local_reshape(view, [256, 4])


@triton.jit
def _read_a10(a_buf, slot, RELAXED: tl.constexpr):
    # Reads A rows 128-255 of a slot from LDS into registers (16 ds_load_b128 per wave).
    # RELAXED: the caller has synchronized the workgroup; the compiler adds no barrier for this read.
    tl.assume(slot >= 0)
    tl.assume(slot < RING)
    return tlx.local_load(_a_half_view(a_buf, slot, 1), relaxed=RELAXED)


@triton.jit
def _read_b01(b_buf, slot, RELAXED: tl.constexpr):
    # Reads B rows 128-255 of a slot from LDS into registers (16 ds_load_b128 per wave).
    # RELAXED: the caller has synchronized the workgroup; the compiler adds no barrier for this read.
    tl.assume(slot >= 0)
    tl.assume(slot < RING)
    return tlx.local_load(_b_half_view(b_buf, slot, 1), relaxed=RELAXED)


@triton.jit
def _read_a00_and_tile_scales(a_buf, as_buf, slot, RELAXED: tl.constexpr):
    # Reads from a slot, into registers: the A scales of all 256 tile rows (1 ds_load_b128 per wave),
    # then A rows 0-127. Returns (a00, scales).
    # RELAXED: the caller has synchronized the workgroup; the compiler adds no barrier for these reads.
    tl.assume(slot >= 0)
    tl.assume(slot < RING)
    rows = _a_half_view(a_buf, slot, 0)
    scales = tlx.local_load(_scale_view(as_buf, slot), relaxed=RELAXED)
    scales = tlx.require_layout(scales, tlx.layout(shape=((32, 2, 2), (4, 2, 2)), stride=((4, 0, 128), (1, 256, 512))))
    return tlx.local_load(rows, relaxed=RELAXED), scales


@triton.jit
def _read_b00_and_tile_scales(b_buf, bs_buf, slot, RELAXED: tl.constexpr):
    # Reads from a slot, into registers: the B scales of all 256 tile rows (1 ds_load_b128 per wave),
    # then B rows 0-127. Returns (b00, scales).
    tl.assume(slot >= 0)
    tl.assume(slot < RING)
    rows = _b_half_view(b_buf, slot, 0)
    scales = tlx.local_load(_scale_view(bs_buf, slot), relaxed=RELAXED)
    scales = tlx.require_layout(scales, tlx.layout(shape=((32, 2, 2), (4, 2, 2)), stride=((4, 128, 0), (1, 256, 512))))
    return tlx.local_load(rows, relaxed=RELAXED), scales


@triton.jit
def _split_a_scales(scales):
    # Splits the A scales of 256 rows into (rows 0-127, rows 128-255). Register-only, no LDS access.
    lo, hi = tl.split(tl.permute(tl.reshape(scales, (2, 128, 4)), (1, 2, 0)))
    lay: tl.constexpr = tlx.layout(shape=((32, 2, 2), (4, 2)), stride=((4, 0, 128), (1, 256)))
    return tlx.require_layout(lo, lay), tlx.require_layout(hi, lay)


@triton.jit
def _split_b_scales(scales):
    # Splits the B scales of 256 rows into (rows 0-127, rows 128-255). Register-only, no LDS access.
    lo, hi = tl.split(tl.permute(tl.reshape(scales, (2, 128, 4)), (1, 2, 0)))
    lay: tl.constexpr = tlx.layout(shape=((32, 2, 2), (4, 2)), stride=((4, 128, 0), (1, 256)))
    return tlx.require_layout(lo, lay), tlx.require_layout(hi, lay)


@triton.jit
def _dot(a, sa, b, sb, c):
    # Returns c + a @ b for one 128x128 quadrant, with a and b scaled by sa and sb: 16 WMMAs per wave.
    # Operands and accumulator are pinned to one WMMA register layout, shared by every dot and by
    # the C store, so no layout conversion is inserted between them.
    wmma: tl.constexpr = tlx.amd_wmma_layout(((0, 2), (2, 0)), ((0, 1), (1, 0)), instr_shape=(16, 16, 128))
    a = tlx.require_layout(a, tlx.dot_operand_layout(0, wmma, k_width=16))
    b = tlx.require_layout(b, tlx.dot_operand_layout(1, wmma, k_width=16))
    c = tlx.require_amd_wmma_layout(c, warp_bases=((0, 2), (2, 0)), reg_bases=((0, 1), (1, 0)),
                                    instr_shape=(16, 16, 128))
    return tlx.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", c, tiles_per_warp=[2, 2])


@triton.jit
def _k_step(c00, c01, c10, c11, a00, sa, b00, sb, a10, b01, a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, as_buf,
            bs_buf, off_m, off_n, k, slot, next_slot, MEET_INTERVAL: tl.constexpr):
    # Computes K step `k` of a tile and returns the updated accumulators plus all operands of the
    # next step, read from `next_slot`: (a00, A scales, b00, B scales, a10, b01).
    # This step's operands are already in registers: a00, b00, a10, b01 and the scales sa and sb
    # of all 256 rows. The step issues no read of its own slot `slot`; it refills `slot` with K
    # step k + 4.
    # MEET_INTERVAL: the workgroups of the cluster meet before the refill when k + 4 is a multiple
    # of it. 0 omits the test, for a call site where k + 4 can never be such a multiple.
    sa00, sa10 = _split_a_scales(sa)
    sb00, sb01 = _split_b_scales(sb)

    # C00: 16 WMMAs, no LDS reads.
    c00 = _dot(a00, sa00, b00, sb00, c00)
    tlx.amd_sched_barrier()

    # Workgroup barrier, split around C01. Before signalling, a wave waits until its own TDM
    # loads of step k + 1 have landed (at most steps k + 2 and k + 3 pending) and its reads of
    # `slot`, issued during the previous step, have returned. After the wait, `slot` may be
    # overwritten and `next_slot` may be read.
    tlx.async_amd_descriptor_wait((RING - 2) * LOADS)
    tlx.named_barrier_arrive(0, tlx.num_warps() * 32)
    tlx.amd_sched_barrier()
    c01 = _dot(a00, sa00, b01, sb01, c01)
    tlx.amd_sched_barrier()
    tlx.named_barrier_wait(0, tlx.num_warps() * 32)

    # Refill `slot` with K step k + 4. When that step is a multiple of the interval, all
    # workgroups of the cluster first meet, so that their multicast loads are issued together.
    if MEET_INTERVAL > 0:
        if (k + RING) % MEET_INTERVAL == 0:
            tlx.amd_cluster_arrive()
            tlx.amd_sched_barrier()
    ad, bd, asd, bsd = _descriptors_at(a_desc, b_desc, as_desc, bs_desc, off_m, off_n)
    if MEET_INTERVAL > 0:
        if (k + RING) % MEET_INTERVAL == 0:
            tlx.amd_cluster_wait()
    _load_k_step(ad, bd, asd, bsd, a_buf, b_buf, as_buf, bs_buf, k + RING, slot)

    # C10, while reading the next step's first halves a00 and b00 with their scales (34 LDS
    # reads). The next C00 uses them, a full C11 later.
    a00_next, sa_next = _read_a00_and_tile_scales(a_buf, as_buf, next_slot, True)
    b00_next, sb_next = _read_b00_and_tile_scales(b_buf, bs_buf, next_slot, True)
    c10 = _dot(a10, sa10, b00, sb00, c10)
    # Order: descriptor setup, 1 WMMA, TDM load 1; descriptor setup, 1 WMMA, TDM load 2;
    # (1 WMMA, 3 reads) x 12 (the last group has 1 read); then 2 WMMAs.
    tlx.amd_sched_group_barrier(0x4, 8, 108)
    tlx.amd_sched_group_barrier(0x8, 1, 108)
    tlx.amd_sched_group_barrier(0x10, 1, 108)
    tlx.amd_sched_group_barrier(0x4, 6, 108)
    tlx.amd_sched_group_barrier(0x8, 1, 108)
    tlx.amd_sched_group_barrier(0x10, 1, 108)
    for _ in tl.static_range(12):
        tlx.amd_sched_group_barrier(0x8, 1, 108)
        tlx.amd_sched_group_barrier(0x100, 3, 108)
    tlx.amd_sched_group_barrier(0x8, 2, 108)
    tlx.amd_sched_barrier()

    # C11, while reading the next step's second halves a10 and b01 (32 LDS reads).
    a10_next = _read_a10(a_buf, next_slot, True)
    b01_next = _read_b01(b_buf, next_slot, True)
    c11 = _dot(a10, sa10, b01, sb01, c11)
    # Order: (1 WMMA, 3 reads) x 4, (1 WMMA, 2 reads) x 10, then 2 WMMAs.
    for _ in tl.static_range(4):
        tlx.amd_sched_group_barrier(0x8, 1, 109)
        tlx.amd_sched_group_barrier(0x100, 3, 109)
    for _ in tl.static_range(10):
        tlx.amd_sched_group_barrier(0x8, 1, 109)
        tlx.amd_sched_group_barrier(0x100, 2, 109)
    tlx.amd_sched_group_barrier(0x8, 2, 109)
    tlx.amd_sched_barrier()
    return c00, c01, c10, c11, a00_next, sa_next, b00_next, sb_next, a10_next, b01_next


@triton.jit
def _store_quadrant(c_ptr, acc, off_m, off_n, stride_cm, staging):
    # Stores one 128x128 output quadrant, whose first element is C[off_m, off_n]. The quadrant is
    # converted to C's type, written from registers to the LDS view `staging`, and copied to
    # global memory by one asynchronous TDM store. The caller guarantees that `staging` is free.
    acc = tlx.require_amd_wmma_layout(acc, warp_bases=((0, 2), (2, 0)), reg_bases=((0, 1), (1, 0)),
                                      instr_shape=(16, 16, 128))
    tlx.local_store(staging, acc.to(tlx.dtype_of(c_ptr)))
    # Every wave's writes must have reached LDS before the store reads them.
    tlx.fence("async_shared")
    base = c_ptr + off_m.to(tl.int64) * stride_cm + off_n
    desc = tl.make_tensor_descriptor(base, [128, 128], [stride_cm, tl.constexpr(1)], [128, 128])
    tlx.async_amd_descriptor_store(desc, staging, [0, 0], clamp_bounds=False)


@triton.jit
def _k_step_tail(c00, c01, c10, c11, a00, sa, b00, sb, a10, b01, a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf, as_buf,
                 bs_buf, next_m, next_n, has_next, slot, next_slot, J: tl.constexpr):
    # Computes K step k_steps - 4 + J of a tile (J = 0..3) like _k_step, and returns the same values.
    # Instead of a K step of this tile, `slot` is refilled with K step J of the next tile, whose
    # origin is (next_m, next_n), when has_next. For J = 3, `next_slot` is the slot of the next
    # tile's K step 0 (stale data without a next tile; the values read are then unused).
    sa00, sa10 = _split_a_scales(sa)
    sb00, sb01 = _split_b_scales(sb)

    c00 = _dot(a00, sa00, b00, sb00, c00)
    tlx.amd_sched_barrier()

    # This wave's loads of the next step have landed. With a next tile, the loads issued after
    # them are those of the two following steps; without one, only what is left of this tile.
    if J == 0 or J == RING - 1:
        tlx.async_amd_descriptor_wait((RING - 2) * LOADS)
    else:
        if has_next:
            tlx.async_amd_descriptor_wait((RING - 2) * LOADS)
        else:
            tlx.async_amd_descriptor_wait((RING - J - 2) * LOADS)
    tlx.named_barrier_arrive(0, tlx.num_warps() * 32)
    tlx.amd_sched_barrier()
    c01 = _dot(a00, sa00, b01, sb01, c01)
    tlx.amd_sched_barrier()
    tlx.named_barrier_wait(0, tlx.num_warps() * 32)

    # Refill `slot` with K step J of the next tile. The cluster meets before K step 0.
    if has_next:
        ad, bd, asd, bsd = _descriptors_at(a_desc, b_desc, as_desc, bs_desc, next_m, next_n)
        if J == 0:
            tlx.cluster_barrier()
        _load_k_step(ad, bd, asd, bsd, a_buf, b_buf, as_buf, bs_buf, J, slot)
    tlx.amd_sched_barrier()

    # C10, while reading the next step's first halves a00 and b00 with their scales.
    a00_next, sa_next = _read_a00_and_tile_scales(a_buf, as_buf, next_slot, True)
    b00_next, sb_next = _read_b00_and_tile_scales(b_buf, bs_buf, next_slot, True)
    c10 = _dot(a10, sa10, b00, sb00, c10)
    for _ in tl.static_range(12):
        tlx.amd_sched_group_barrier(0x8, 1, 112)
        tlx.amd_sched_group_barrier(0x100, 3, 112)
    tlx.amd_sched_group_barrier(0x8, 4, 112)
    tlx.amd_sched_barrier()

    # C11, while reading the next step's second halves a10 and b01.
    a10_next = _read_a10(a_buf, next_slot, True)
    b01_next = _read_b01(b_buf, next_slot, True)
    c11 = _dot(a10, sa10, b01, sb01, c11)
    for _ in tl.static_range(4):
        tlx.amd_sched_group_barrier(0x8, 1, 113)
        tlx.amd_sched_group_barrier(0x100, 3, 113)
    for _ in tl.static_range(10):
        tlx.amd_sched_group_barrier(0x8, 1, 113)
        tlx.amd_sched_group_barrier(0x100, 2, 113)
    tlx.amd_sched_group_barrier(0x8, 2, 113)
    tlx.amd_sched_barrier()
    return c00, c01, c10, c11, a00_next, sa_next, b00_next, sb_next, a10_next, b01_next


@triton.jit
def mxgemm_a8w8_persistent_kernel(a_ptr, b_ptr, c_ptr, a_scale, b_scale, M: tl.constexpr, N: tl.constexpr,
                                  K: tl.constexpr, stride_am: tl.constexpr, stride_bn: tl.constexpr,
                                  stride_cm: tl.constexpr, stride_as: tl.constexpr, stride_bs: tl.constexpr,
                                  NUM_PROGRAMS: tl.constexpr):
    # Computes C[M, N] = A[M, K] @ B[N, K].T for MXFP8 A and B. Each program (workgroup) computes
    # tiles first, first + NUM_PROGRAMS, ... one after the other.
    # a_ptr, b_ptr: row-paired data, stride_am / stride_bn bytes between consecutive rows.
    # a_scale, b_scale: wave256 scales, one row per 256 data rows. c_ptr: 16-bit float output.
    tl.static_assert(M % 256 == 0 and N % 256 == 0 and K % 128 == 0 and K // 128 > RING)
    tl.static_assert(NUM_PROGRAMS % 16 == 0)
    tl.static_assert(tlx.dtype_of(c_ptr).primitive_bitwidth == 16)

    # TDM descriptors. One block of each is one K step of one tile.
    # Scales: 1 row (256 data rows) x 1024 bytes. Data: 2 halves x 64 row pairs x 256 bytes.
    as_desc = tl.make_tensor_descriptor(a_scale, [M // 256, K // 32 * 256], [stride_as, tl.constexpr(1)], [1, 1024])
    bs_desc = tl.make_tensor_descriptor(b_scale, [N // 256, K // 32 * 256], [stride_bs, tl.constexpr(1)], [1, 1024])
    a_desc = tl.make_tensor_descriptor(a_ptr, [M // 128, 64, 2 * K],
                                       [128 * stride_am, 2 * stride_am, tl.constexpr(1)], [2, 64, 256])
    b_desc = tl.make_tensor_descriptor(b_ptr, [N // 128, 64, 2 * K],
                                       [128 * stride_bn, 2 * stride_bn, tl.constexpr(1)], [2, 64, 256])

    operand_piece: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[256, 16]], [2, 64, 128],
                                                                                      [2, 1, 0])
    operand_layout: tl.constexpr = tlx.partitioned_shared_layout_encoding(2, 1, 1, operand_piece)
    scale_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[1024, 16]], [1, 1024], [1, 0])
    a_buf = tlx.local_alloc((2, 128, 128), tlx.dtype_of(a_ptr), RING, layout=operand_layout)
    b_buf = tlx.local_alloc((2, 128, 128), tlx.dtype_of(b_ptr), RING, layout=operand_layout)
    as_buf = tlx.local_alloc((1, 1024), tlx.dtype_of(a_scale), RING, layout=scale_layout)
    bs_buf = tlx.local_alloc((1, 1024), tlx.dtype_of(b_scale), RING, layout=scale_layout)
    c_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[128, 8]], [128, 128], [1, 0])
    c_buf = tlx.local_alloc((128, 128), tlx.dtype_of(c_ptr), 1, layout=c_layout)
    # Each 64-row half of C matches the padded byte size of one A or B partition.
    c_piece: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([[128, 8]], [64, 128], [1, 0])
    c_part_layout: tl.constexpr = tlx.partitioned_shared_layout_encoding(2, 1, 0, c_piece)
    ca_buf = tlx.local_alloc((128, 128), tlx.dtype_of(c_ptr), RING, layout=c_part_layout, reuse=a_buf)
    cb_buf = tlx.local_alloc((128, 128), tlx.dtype_of(c_ptr), RING, layout=c_part_layout, reuse=b_buf)

    num_n = N // 256
    total_tiles = (M // 256) * num_n
    k_steps = K // 128
    # The cluster meets before the loads of every K step that is a multiple of this interval.
    CLUSTER_INTERVAL: tl.constexpr = 32 if K // 128 >= 64 else 16
    # A is prefetched into the L2 cache when a tile has 64 K steps or more. With 32 K steps the
    # prefetch gains nothing.
    PREFETCH_A: tl.constexpr = K // 128 >= 64
    if PREFETCH_A:
        # One block is the request of one workgroup: 32 row pairs x 4 K steps.
        a_pf = tl.make_tensor_descriptor(
            a_ptr, [M // 256, 128, 2 * K],
            [256 * stride_am, 2 * stride_am, tl.constexpr(1)], [1, 32, 1024])
    pid = tl.program_id(0)
    tile = 16 * _remap_cluster(pid // 16, NUM_PROGRAMS // 16) + pid % 16
    phase = 0  # ring slot of K step 0 of the current tile
    off_m, off_n = _tile_origin(tile, num_n)

    # ---------------------------------------------------------------- prologue
    # Fill the ring: issue the loads of K steps 0-3 of the first tile. The cluster meets first.
    ad, bd, asd, bsd = _descriptors_at(a_desc, b_desc, as_desc, bs_desc, off_m, off_n)
    tlx.cluster_barrier()
    for p in tl.static_range(RING):
        _load_k_step(ad, bd, asd, bsd, a_buf, b_buf, as_buf, bs_buf, p, p)

    # K step 0 of the first tile, from zero accumulators. Later tiles get their step 0 in the
    # previous tile's epilogue. The operands this step reads ahead for K step 1 are not used:
    # the tile loop reads them itself, and the compiler removes the reads issued here.
    tlx.async_amd_descriptor_wait((RING - 1) * LOADS)  # this wave's loads of K step 0 have landed
    a00, sa = _read_a00_and_tile_scales(a_buf, as_buf, 0, False)
    b00, sb = _read_b00_and_tile_scales(b_buf, bs_buf, 0, False)
    a10 = _read_a10(a_buf, 0, False)
    b01 = _read_b01(b_buf, 0, False)
    c00, c01, c10, c11, a00, sa, b00, sb, a10, b01 = _k_step(tl.zeros((128, 128), tl.float32),
                                                             tl.zeros((128, 128), tl.float32),
                                                             tl.zeros((128, 128), tl.float32),
                                                             tl.zeros((128, 128), tl.float32), a00, sa, b00, sb, a10,
                                                             b01, a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf,
                                                             as_buf, bs_buf, off_m, off_n, 0, 0, 1, CLUSTER_INTERVAL)

    # ---------------------------------------------------------------- tiles
    while tile < total_tiles:
        off_m, off_n = _tile_origin(tile, num_n)
        # Entry: c00..c11 hold K step 0. Read all of K step 1's operands and scales.
        slot1 = tl.where(phase == RING - 1, 0, phase + 1)
        a00, sa = _read_a00_and_tile_scales(a_buf, as_buf, slot1, False)
        b00, sb = _read_b00_and_tile_scales(b_buf, bs_buf, slot1, False)
        a10 = _read_a10(a_buf, slot1, False)
        b01 = _read_b01(b_buf, slot1, False)
        # The four ring slots of this tile: K step k uses slots[k % 4].
        slot2 = tl.where(slot1 == RING - 1, 0, slot1 + 1)
        slot3 = tl.where(slot2 == RING - 1, 0, slot2 + 1)
        slots = (phase, slot1, slot2, slot3)

        # ------------------------------------------------------------ steady K steps
        # K steps 1 .. k_steps - 5: each refills its slot with the K step four ahead.
        # The loop is unrolled by the ring depth so every copy uses a fixed slot.
        STEADY_END: tl.constexpr = K // 128 - RING
        UNROLLED_END: tl.constexpr = 1 + (STEADY_END - 1) - (STEADY_END - 1) % RING
        for i in tl.range(1, UNROLLED_END, RING):
            if PREFETCH_A:
                # The four K steps that the next iteration loads.
                _prefetch_a(a_pf, off_m, i + 2 * RING, K // 128)
            for j in tl.static_range(RING):
                # i = 1 (mod 4): only the last copy refills a K step that can be a multiple of
                # the cluster interval.
                c00, c01, c10, c11, a00, sa, b00, sb, a10, b01 = _k_step(c00, c01, c10, c11, a00, sa, b00, sb, a10, b01,
                                                                         a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf,
                                                                         as_buf, bs_buf, off_m, off_n, i + j,
                                                                         slots[(1 + j) % RING], slots[(2 + j) % RING],
                                                                         CLUSTER_INTERVAL if j == RING - 1 else 0)
        for j in tl.static_range((STEADY_END - 1) % RING):
            c00, c01, c10, c11, a00, sa, b00, sb, a10, b01 = _k_step(c00, c01, c10, c11, a00, sa, b00, sb, a10, b01,
                                                                     a_desc, b_desc, as_desc, bs_desc, a_buf, b_buf,
                                                                     as_buf, bs_buf, off_m, off_n, UNROLLED_END + j,
                                                                     slots[(UNROLLED_END + j) % RING],
                                                                     slots[(UNROLLED_END + j + 1) % RING],
                                                                     CLUSTER_INTERVAL)

        # ------------------------------------------------------------ tail
        # The last four K steps. No K step of this tile is left to load, so each slot is refilled
        # with the next tile's K steps 0-3. The last step reads the next tile's K step 0.
        tlx.amd_sched_barrier()
        next_tile = tile + NUM_PROGRAMS
        has_next = next_tile < total_tiles
        next_m, next_n = _tile_origin(tl.minimum(next_tile, total_tiles - 1), num_n)
        tlx.amd_sched_barrier()
        for j in tl.static_range(RING):
            c00, c01, c10, c11, a00, sa, b00, sb, a10, b01 = _k_step_tail(c00, c01, c10, c11, a00, sa, b00, sb, a10,
                                                                          b01, a_desc, b_desc, as_desc, bs_desc, a_buf,
                                                                          b_buf, as_buf, bs_buf, next_m, next_n,
                                                                          has_next, slots[(STEADY_END + j) % RING],
                                                                          slots[(STEADY_END + j + 1) % RING], j)

        # ------------------------------------------------------------ epilogue
        # Store the four output quadrants, each in one TDM store. The next tile's K step 0 is
        # already in registers, so its ring slot X is free: c01 is staged in the A part of X and
        # c10 in its B part, c00 and c11 in the C staging slot. With a next tile, each quadrant's
        # registers are then reused for that quadrant's dot of the next tile's K step 0.
        tlx.amd_sched_barrier()
        next_phase = (phase + k_steps) % RING  # ring slot of the next tile's K step 0
        x_slot = next_phase
        if has_next:
            sa00, sa10 = _split_a_scales(sa)
            sb00, sb01 = _split_b_scales(sb)
            _store_quadrant(c_ptr, c00, off_m, off_n, stride_cm, c_buf[0])
            tlx.amd_sched_barrier()
            c00 = _dot(a00, sa00, b00, sb00, tl.zeros((128, 128), tl.float32))
            tlx.amd_sched_barrier()
            _store_quadrant(c_ptr, c01, off_m, off_n + 128, stride_cm, tlx.local_view(ca_buf, x_slot))
            tlx.amd_sched_barrier()
            c01 = _dot(a00, sa00, b01, sb01, tl.zeros((128, 128), tl.float32))
            tlx.amd_sched_barrier()
            _store_quadrant(c_ptr, c10, off_m + 128, off_n, stride_cm, tlx.local_view(cb_buf, x_slot))
            tlx.amd_sched_barrier()
            c10 = _dot(a10, sa10, b00, sb00, tl.zeros((128, 128), tl.float32))
            tlx.amd_sched_barrier()
            # This wave's store of c00 is done (the stores of c01 and c10 may be pending): the C
            # staging slot is free.
            tlx.async_amd_descriptor_wait(2)
            _store_quadrant(c_ptr, c11, off_m + 128, off_n + 128, stride_cm, c_buf[0])
            tlx.amd_sched_barrier()
            c11 = _dot(a10, sa10, b01, sb01, tl.zeros((128, 128), tl.float32))
            tlx.amd_sched_barrier()
            # This wave's stores from X are done (the store of c11 may be pending): refill X
            # with the next tile's K step 4.
            tlx.async_amd_descriptor_wait(1)
            ad, bd, asd, bsd = _descriptors_at(a_desc, b_desc, as_desc, bs_desc, next_m, next_n)
            _load_k_step(ad, bd, asd, bsd, a_buf, b_buf, as_buf, bs_buf, RING, x_slot)
            tlx.amd_sched_barrier()
            # This wave's loads of the next tile's K step 1 have landed: K steps 2 and 3, the 4
            # C stores and the refill above were issued later and may still be pending.
            tlx.async_amd_descriptor_wait((RING - 2) * LOADS + 4 + LOADS)
        else:
            _store_quadrant(c_ptr, c00, off_m, off_n, stride_cm, c_buf[0])
            tlx.amd_sched_barrier()
            _store_quadrant(c_ptr, c01, off_m, off_n + 128, stride_cm, tlx.local_view(ca_buf, x_slot))
            tlx.amd_sched_barrier()
            _store_quadrant(c_ptr, c10, off_m + 128, off_n, stride_cm, tlx.local_view(cb_buf, x_slot))
            tlx.amd_sched_barrier()
            # This wave's store of c00 is done: the C staging slot is free.
            tlx.async_amd_descriptor_wait(2)
            _store_quadrant(c_ptr, c11, off_m + 128, off_n + 128, stride_cm, c_buf[0])
            tlx.amd_sched_barrier()
        tlx.amd_sched_barrier()
        phase = next_phase
        tile = next_tile

    # ---------------------------------------------------------------- exit
    # Wait for every TDM store, then meet the cluster one last time.
    tlx.async_amd_descriptor_wait(0)
    tlx.cluster_barrier()
