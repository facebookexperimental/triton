"""gfx950 QKV FP8 GEMM fused with the Ulysses all-to-all of its q|k|v columns, in one launch per call.

Each rank r of a TP group of W ranks projects its token shard x [rows, K] with the gathered QKV weight [N, K]
(N = W groups of q|k|v | gate, per-row x per-column FP32 scales, BF16 out). Rank g receives the q|k|v columns of
group g from every rank: recv [W, rows, q|k|v] (source-major, the all_to_all_single layout); the gate columns stay
on the rank as gate [W, rows, gate].

GEMM programs run a copy of mm_fp8's 256x256 interwave main loop with a grouped epilogue. They never store to a
peer: remote stores from GEMM waves stall their own loads (vmcnt counts loads and stores in order), which made an
epilogue that wrote straight to peers as slow as the GEMM plus the whole all-to-all. Instead each q|k|v tile for
another rank goes to this rank's send buffer [W, rows, q|k|v] (ordinary cached memory), and once the tile's stores
complete one thread stores a ready flag into the consumer's flag array with release semantics at system scope, which
writes this XCD's L2 back first (buffer_wbl2), so the tile is in memory before the flag. Uncached send memory instead
cost the GEMM ~35 us at 2048 rows on TP4.

The first 6 (W - 1) programs of the same launch pull: they copy each peer's tiles into recv as their flags arrive.
Each holds a CU the GEMM cannot use (one workgroup per CU), so 6 per peer is the measured balance on TP4 (2048 rows:
332-340 us at 5-6 per peer, 356 at 3, 366 at 7, 384 at 8). The GEMM computes the remote groups first, rotated by
rank, so every link carries traffic early. Flags hold a per-call epoch (never reset); the last pull program to finish
meets the other ranks so the next call cannot overwrite a send buffer a peer is still reading, then advances the
epoch. A separate pull kernel on a side stream instead started ~220 us after the GEMM and the stream join, end
barrier and epoch kernel added another ~100 us per call (TP4, 2048 rows)."""
from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ....mm_fp8.gfx950 import _TILE_LAYOUT, _store_scaled_quadrant
from ..._hip_ipc import HipIpcWorkspace, _check, _hip

TILE = 256
PULL_PER_PEER = 6


@triton.jit
def _gpu_barrier(slot):
    """Workgroup barrier after which this workgroup's earlier global stores are complete (tlx.ops.mm's
    _iw_gpu_barrier): each wave waits for its own stores, so a flag stored after it cannot become visible first."""
    tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=s,0,~{memory}", [slot], dtype=slot.dtype, is_pure=False, pack=1)
    tl.debug_barrier()


@triton.jit
def _gemm_tile(tile, A, B, AS, BS, GATE, N: tl.constexpr, K: tl.constexpr, tile_layout: tl.constexpr,
               GROUP_W: tl.constexpr, QKV_W: tl.constexpr, ROWS: tl.constexpr, SEND_TAB, RECV, READY_TAB, epoch, RANK):
    """256x256 tile ``tile`` of x @ w^T on 8 waves (mm_fp8's interwave pipeline: four 128x128 quadrants,
    operands double-buffered in LDS through direct global-to-LDS copies). The N columns are W groups of GROUP_W =
    q|k|v (QKV_W) | gate: q|k|v tiles of group g != RANK go to SEND_TAB[RANK] ([W, ROWS, QKV_W]) and then publish
    flag READY_TAB[g][RANK][tile] = epoch; group RANK's go to RECV[RANK]; gate tiles to GATE ([W, ROWS, gate])."""
    tl.static_assert(GROUP_W % 256 == 0 and QKV_W % 256 == 0)
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4])
    dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    a_top_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=tile_layout)
    b_left_s = tlx.local_alloc((128, 128), tlx.dtype_of(B), 2, layout=tile_layout)
    b_right_s = tlx.local_alloc((128, 128), tlx.dtype_of(B), 2, layout=tile_layout)
    pm = tile // (N // 256)
    pn = tile % (N // 256)
    row0 = pm * 256
    a_base = A + row0 * K
    a_bot_base = a_base + 128 * K
    b_base = B + pn * 256 * K
    b_right_base = b_base + 128 * K
    off = tl.arange(0, 128)[:, None] * K + tl.arange(0, 128)[None, :]
    acc_tl = tlx.zeros((128, 128), tl.float32, layout=mma)
    acc_bl = tlx.zeros((128, 128), tl.float32, layout=mma)
    acc_tr = tlx.zeros((128, 128), tl.float32, layout=mma)
    acc_br = tlx.zeros((128, 128), tl.float32, layout=mma)

    for slot in tl.static_range(2):
        tlx.buffer_load_to_local(b_left_s[slot], b_base + slot * 128, off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(a_bot_s[slot], a_bot_base + slot * 128, off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(b_right_s[slot], b_right_base + slot * 128, off)
        tlx.async_load_commit_group()
    a_base += 256
    a_bot_base += 256
    b_base += 256
    b_right_base += 256
    # 2 slots x 4 operands = 8 groups; wait(6) completes slot 0's B-left and A-top.
    tlx.async_load_wait_group(6)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[0]), layout=dot_b, relaxed=True)
    a_top = tlx.local_load(a_top_s[0], layout=dot_a, relaxed=True)

    # Each refill adds one group; wait(5) completes the next operand's group before its LDS read.
    for _ in tl.range(0, K // 128 - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tl = tlx.dot_scaled(a_top, None, "e4m3", b_left, None, "e4m3", acc_tl)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(a_bot_s[slot], layout=dot_a, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(b_left_s[slot], b_base + slot * 128, off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_bl = tlx.dot_scaled(a_bot, None, "e4m3", b_left, None, "e4m3", acc_bl)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_right = tlx.local_load(tlx.local_trans(b_right_s[slot]), layout=dot_b, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tr = tlx.dot_scaled(a_top, None, "e4m3", b_right, None, "e4m3", acc_tr)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_left = tlx.local_load(tlx.local_trans(b_left_s[1 - slot]), layout=dot_b, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(a_bot_s[slot], a_bot_base + slot * 128, off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_br = tlx.dot_scaled(a_bot, None, "e4m3", b_right, None, "e4m3", acc_br)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_top = tlx.local_load(a_top_s[1 - slot], layout=dot_a, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(b_right_s[slot], b_right_base + slot * 128, off)
                tlx.async_load_commit_group()
                if slot == 1:
                    a_base += 256
                    a_bot_base += 256
                    b_base += 256
                    b_right_base += 256

    # Without refills, wait(5), ..., wait(0) drains the remaining groups in issue order.
    acc_tl = tlx.dot_scaled(a_top, None, "e4m3", b_left, None, "e4m3", acc_tl)
    tlx.async_load_wait_group(5)
    a_bot = tlx.local_load(a_bot_s[0], layout=dot_a, relaxed=True)
    acc_bl = tlx.dot_scaled(a_bot, None, "e4m3", b_left, None, "e4m3", acc_bl)
    tlx.async_load_wait_group(4)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[0]), layout=dot_b, relaxed=True)
    acc_tr = tlx.dot_scaled(a_top, None, "e4m3", b_right, None, "e4m3", acc_tr)
    tlx.async_load_wait_group(3)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[1]), layout=dot_b, relaxed=True)
    acc_br = tlx.dot_scaled(a_bot, None, "e4m3", b_right, None, "e4m3", acc_br)
    tlx.async_load_wait_group(2)
    a_top = tlx.local_load(a_top_s[1], layout=dot_a, relaxed=True)
    acc_tl = tlx.dot_scaled(a_top, None, "e4m3", b_left, None, "e4m3", acc_tl)
    tlx.async_load_wait_group(1)
    a_bot = tlx.local_load(a_bot_s[1], layout=dot_a, relaxed=True)
    acc_bl = tlx.dot_scaled(a_bot, None, "e4m3", b_left, None, "e4m3", acc_bl)
    tlx.async_load_wait_group(0)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[1]), layout=dot_b, relaxed=True)
    acc_tr = tlx.dot_scaled(a_top, None, "e4m3", b_right, None, "e4m3", acc_tr)
    acc_br = tlx.dot_scaled(a_bot, None, "e4m3", b_right, None, "e4m3", acc_br)

    GATE_W: tl.constexpr = GROUP_W - QKV_W
    QKV_TILES: tl.constexpr = QKV_W // 256
    col0 = pn * 256
    g = col0 // GROUP_W
    within = col0 % GROUP_W
    cm = row0 + tl.arange(0, 128)
    cn = tl.arange(0, 128)
    if within < QKV_W:
        if g == RANK:
            dst = RECV + RANK * (ROWS * QKV_W) + within
        else:
            dst = tl.load(SEND_TAB + RANK).to(tl.pointer_type(tl.bfloat16)) + g * (ROWS * QKV_W) + within
        _store_scaled_quadrant(acc_tl, dst, AS, BS + col0, cm, cn, QKV_W)
        _store_scaled_quadrant(acc_bl, dst, AS, BS + col0, cm + 128, cn, QKV_W)
        _store_scaled_quadrant(acc_tr, dst, AS, BS + col0, cm, cn + 128, QKV_W)
        _store_scaled_quadrant(acc_br, dst, AS, BS + col0, cm + 128, cn + 128, QKV_W)
        if g != RANK:
            _gpu_barrier(tile)
            ready = tl.load(READY_TAB + g).to(tl.pointer_type(tl.int32))
            flag = RANK * ((ROWS // 256) * QKV_TILES) + pm * QKV_TILES + within // 256
            tl.atomic_xchg(ready + flag, epoch, sem="release", scope="sys")
    else:
        dst = GATE + g * (ROWS * GATE_W) + (within - QKV_W)
        _store_scaled_quadrant(acc_tl, dst, AS, BS + col0, cm, cn, GATE_W)
        _store_scaled_quadrant(acc_bl, dst, AS, BS + col0, cm + 128, cn, GATE_W)
        _store_scaled_quadrant(acc_tr, dst, AS, BS + col0, cm, cn + 128, GATE_W)
        _store_scaled_quadrant(acc_br, dst, AS, BS + col0, cm + 128, cn + 128, GATE_W)


@triton.jit
def _gate_half_tile(half, A, B, AS, BS, GATE, N: tl.constexpr, K: tl.constexpr, tile_layout: tl.constexpr,
                    GROUP_W: tl.constexpr, QKV_W: tl.constexpr, ROWS: tl.constexpr):
    """256x128 tile ``half`` (of the N // 128 column blocks) of gate columns: mm_fp8's 256x128 interwave pipeline (A
    top / bottom x one B block, three operands per K step). The last partial round of 256x256 tiles runs as twice as
    many of these, so it takes half the time."""
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4])
    dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=16)
    dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=16)
    a_top_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tlx.dtype_of(A), 2, layout=tile_layout)
    b_s = tlx.local_alloc((128, 128), tlx.dtype_of(B), 2, layout=tile_layout)
    pm = half // (N // 128)
    pn = half % (N // 128)
    row0 = pm * 256
    a_base = A + row0 * K
    a_bot_base = a_base + 128 * K
    b_base = B + pn * 128 * K
    off = tl.arange(0, 128)[:, None] * K + tl.arange(0, 128)[None, :]
    acc_t = tlx.zeros((128, 128), tl.float32, layout=mma)
    acc_b = tlx.zeros((128, 128), tl.float32, layout=mma)

    for slot in tl.static_range(2):
        tlx.buffer_load_to_local(b_s[slot], b_base + slot * 128, off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, off)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(a_bot_s[slot], a_bot_base + slot * 128, off)
        tlx.async_load_commit_group()
    a_base += 256
    a_bot_base += 256
    b_base += 256
    # 2 slots x 3 operands = 6 groups; wait(4) completes slot 0's B and A-top.
    tlx.async_load_wait_group(4)
    b = tlx.local_load(tlx.local_trans(b_s[0]), layout=dot_b, relaxed=True)
    a_top = tlx.local_load(a_top_s[0], layout=dot_a, relaxed=True)

    for _ in tl.range(0, K // 128 - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            tlx.async_load_wait_group(3)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_t = tlx.dot_scaled(a_top, None, "e4m3", b, None, "e4m3", acc_t)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(a_bot_s[slot], layout=dot_a, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(b_s[slot], b_base + slot * 128, off)
                tlx.async_load_commit_group()
            tlx.async_load_wait_group(2)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_b = tlx.dot_scaled(a_bot, None, "e4m3", b, None, "e4m3", acc_b)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b = tlx.local_load(tlx.local_trans(b_s[1 - slot]), layout=dot_b, relaxed=True)
                a_top = tlx.local_load(a_top_s[1 - slot], layout=dot_a, relaxed=True)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * 128, off)
                tlx.async_load_commit_group()
                tlx.buffer_load_to_local(a_bot_s[slot], a_bot_base + slot * 128, off)
                tlx.async_load_commit_group()
                if slot == 1:
                    a_base += 256
                    a_bot_base += 256
                    b_base += 256

    # In flight: slot 0's A-bottom, then slot 1's B, A-top and A-bottom.
    acc_t = tlx.dot_scaled(a_top, None, "e4m3", b, None, "e4m3", acc_t)
    tlx.async_load_wait_group(3)
    a_bot = tlx.local_load(a_bot_s[0], layout=dot_a, relaxed=True)
    acc_b = tlx.dot_scaled(a_bot, None, "e4m3", b, None, "e4m3", acc_b)
    tlx.async_load_wait_group(1)
    b = tlx.local_load(tlx.local_trans(b_s[1]), layout=dot_b, relaxed=True)
    a_top = tlx.local_load(a_top_s[1], layout=dot_a, relaxed=True)
    acc_t = tlx.dot_scaled(a_top, None, "e4m3", b, None, "e4m3", acc_t)
    tlx.async_load_wait_group(0)
    a_bot = tlx.local_load(a_bot_s[1], layout=dot_a, relaxed=True)
    acc_b = tlx.dot_scaled(a_bot, None, "e4m3", b, None, "e4m3", acc_b)

    GATE_W: tl.constexpr = GROUP_W - QKV_W
    col0 = pn * 128
    dst = GATE + (col0 // GROUP_W) * (ROWS * GATE_W) + (col0 % GROUP_W - QKV_W)
    cm = row0 + tl.arange(0, 128)
    cn = tl.arange(0, 128)
    _store_scaled_quadrant(acc_t, dst, AS, BS + col0, cm, cn, GATE_W)
    _store_scaled_quadrant(acc_b, dst, AS, BS + col0, cm + 128, cn, GATE_W)


@triton.jit
def _pull_program(pid, SEND_TAB, READY_TAB, RECV, epoch, RANK, W: tl.constexpr, ROWS: tl.constexpr, QKV_W: tl.constexpr,
                  PER_PEER: tl.constexpr, SKIP_WAIT: tl.constexpr):
    """Pull programs are split evenly over the W - 1 peers (every link busy at once); one waits for each of its tiles'
    ready flag, which the peer's GEMM stores into this rank's flag array (polled locally: polling peers' flags over
    xGMI flooded the links), and copies the 256 x 256 tile from the peer's send[RANK] into recv[peer]."""
    p = (RANK + 1 + pid % (W - 1)) % W
    lane = pid // (W - 1)
    QKV_TILES: tl.constexpr = QKV_W // 256
    TILES: tl.constexpr = (ROWS // 256) * QKV_TILES
    src = tl.load(SEND_TAB + p).to(tl.pointer_type(tl.bfloat16)) + RANK * (ROWS * QKV_W)
    ready = tl.load(READY_TAB + RANK).to(tl.pointer_type(tl.int32)) + p * TILES
    dst = RECV + p * (ROWS * QKV_W)
    rows = tl.arange(0, 128)[:, None]
    cols = tl.arange(0, 256)[None, :]
    for t in range(lane, TILES, PER_PEER):
        if not SKIP_WAIT:
            while tl.load(ready + t, cache_modifier=".cv", volatile=True) != epoch:
                tl.inline_asm_elementwise("s_sleep 8", "=s,0", [t], dtype=tl.int32, is_pure=False, pack=1)
            # Pair with the peer's system-scope release before reading the published tile.
            tl.atomic_load(ready + t, sem="acquire", scope="sys")
        base = (t // QKV_TILES) * (256 * QKV_W) + (t % QKV_TILES) * 256
        for r0 in tl.static_range(0, 256, 128):
            offs = base + (r0 + rows) * QKV_W + cols
            tl.store(dst + offs, tl.load(src + offs, cache_modifier=".cv"))


@triton.jit
def _end_of_call(SIG_TAB, DONE, EPOCH, epoch, RANK, PULLS: tl.constexpr, W: tl.constexpr):
    """The last pull program of this rank to finish meets the other ranks' (their GEMMs then have published every
    tile, so no program still reads the epoch), so the next call cannot overwrite a send buffer a peer still reads,
    and then advances the epoch. DONE counts finished pull programs across calls (never reset)."""
    tl.debug_barrier()
    if tl.atomic_add(DONE, 1, sem="acq_rel", scope="gpu") == PULLS * epoch - 1:
        peer_sig = tl.load(SIG_TAB + tl.arange(0, W)).to(tl.pointer_type(tl.int32))
        own = tl.load(SIG_TAB + RANK).to(tl.pointer_type(tl.int32))
        tl.atomic_store(peer_sig + RANK, tl.full((W, ), epoch, tl.int32), sem="release", scope="sys")
        seen = tl.load(own + tl.arange(0, W), volatile=True)
        while tl.min(tl.where(seen == epoch, 1, 0)) == 0:
            seen = tl.load(own + tl.arange(0, W), volatile=True)
        tl.atomic_load(own + tl.arange(0, W), sem="acquire", scope="gpu")
        tl.atomic_store(EPOCH, epoch + 1, sem="release", scope="gpu")


@triton.jit
def _qkv_a2a_kernel(A, B, AS, BS, GATE, N: tl.constexpr, K: tl.constexpr, tile_layout: tl.constexpr,
                    GROUP_W: tl.constexpr, QKV_W: tl.constexpr, ROWS: tl.constexpr, TILE_MAP, SEND_TAB, RECV, READY_TAB,
                    SIG_TAB, DONE, EPOCH, RANK, W: tl.constexpr, PER_PEER: tl.constexpr, SKIP_WAIT: tl.constexpr):
    """One launch per call: programs 0 .. PER_PEER * (W - 1) - 1 pull peers' tiles, the rest compute GEMM tiles in
    TILE_MAP order (entry -1 - h: gate half tile h). The pull programs are dispatched first and only they wait (for
    peers' GEMM tiles, which never wait), so the launch cannot deadlock."""
    PULLS: tl.constexpr = PER_PEER * (W - 1)
    pid = tl.program_id(0)
    epoch = tl.load(EPOCH)
    if pid < PULLS:
        _pull_program(pid, SEND_TAB, READY_TAB, RECV, epoch, RANK, W, ROWS, QKV_W, PER_PEER, SKIP_WAIT)
        _end_of_call(SIG_TAB, DONE, EPOCH, epoch, RANK, PULLS, W)
    else:
        tile = tl.load(TILE_MAP + pid - PULLS)
        if tile >= 0:
            _gemm_tile(tile, A, B, AS, BS, GATE, N, K, tile_layout, GROUP_W, QKV_W, ROWS, SEND_TAB, RECV, READY_TAB,
                       epoch, RANK)
        else:
            _gate_half_tile(-1 - tile, A, B, AS, BS, GATE, N, K, tile_layout, GROUP_W, QKV_W, ROWS)


class Workspace(HipIpcWorkspace):
    """IPC-mapped buffers for one TP group: send buffer and uncached ready flags (read by peers), barrier signals,
    and local recv / gate outputs, for up to ``max_rows`` rows per rank. Setup and ``close`` are collective.

    Calls must not overlap (one stream, or ordered streams); each call overwrites the returned recv / gate.
    Every rank must make every call with identical rows, including graph replay. Prepare new row counts eagerly
    on all ranks in the same order: cache misses validate rows collectively, but cache hits do not communicate.
    Skipping a rank or mixing cached and unprepared row counts across ranks can still hang. All ranks must choose
    the same test mode; a workspace used with ``_skip_wait`` must be closed and discarded, never reused."""

    def __init__(self, max_rows: int, q_size: int, kv_size: int, group=None):
        self.group = group or dist.group.WORLD
        self.world = dist.get_world_size(self.group)
        self.rank = dist.get_rank(self.group)
        self.max_rows = max_rows
        self.qkv_width = q_size + 2 * kv_size
        self.gate_width = q_size
        self.group_width = self.qkv_width + self.gate_width
        self.device = torch.device("cuda", torch.cuda.current_device())
        super().__init__(self.device, self.rank, hip=_hip())
        self._skip_wait_used = False
        self._normal_used = False
        w = self.world
        tiles = (max_rows // TILE) * (self.qkv_width // TILE)
        self._send = torch.empty(w * max_rows * self.qkv_width, dtype=torch.bfloat16, device=self.device)
        send_base, send_off = self._allocation_base(self._send.data_ptr())
        ready = self._uncached_alloc(w * tiles * 4)
        sig = self._uncached_alloc(2 * w * 4)
        _check(self._hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
        handles = [None] * w
        dist.all_gather_object(handles,
                               (self._ipc_handle(send_base), send_off, self._ipc_handle(ready), self._ipc_handle(sig)),
                               group=self.group)
        self.send_tab = self._open_peers(send_base, [h[0] for h in handles], [h[1] for h in handles])
        self.ready_tab = self._open_peers(ready, [h[2] for h in handles])
        self.sig_tab = self._open_peers(sig, [h[3] for h in handles])
        self.recv_buf = torch.empty(w * max_rows * self.qkv_width, dtype=torch.bfloat16, device=self.device)
        self.gate_buf = torch.empty(w * max_rows * self.gate_width, dtype=torch.bfloat16, device=self.device)
        self.epoch = torch.ones(1, dtype=torch.int32, device=self.device)
        self.done = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._tile_maps = {}
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)

    def tile_map(self, rows: int) -> torch.Tensor:
        """Tile order of this rank's GEMM: q|k|v tiles of groups rank+1, ..., rank+W-1 (sent, earliest first), then
        its own group's q|k|v, then every gate tile; row-major within each group. One workgroup fits a CU, and the
        pull programs hold PULL_PER_PEER * (W - 1) CUs, so the tiles run in rounds of the remaining CUs; when the last
        round is at most half full, its tiles (gate tiles, the last ones) become twice as many 256x128 tiles
        (entries -1 - h), which fill one round in half the time.

        First use of a row count is collective and must happen eagerly on every rank in the same order; graph
        capture requires a cached map. Cached calls do not check row agreement or detect a skipped rank."""
        if rows not in self._tile_maps:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("qkv_gemm_all_to_all: prepare tile_map(rows) eagerly on every rank before capture")
            rank_rows = [None] * self.world
            dist.all_gather_object(rank_rows, rows, group=self.group)
            if any(peer_rows != rows for peer_rows in rank_rows):
                raise ValueError(f"qkv_gemm_all_to_all: rows must match on every rank, got {rank_rows}")
            if rows <= 0 or rows % TILE or rows > self.max_rows:
                raise ValueError(f"qkv_gemm_all_to_all: unsupported rows={rows}")
            cols = self.world * self.group_width // TILE
            qkv_cols, group_cols = self.qkv_width // TILE, self.group_width // TILE
            order = []
            for j in range(1, self.world + 1):
                g = (self.rank + j) % self.world
                order += [pm * cols + g * group_cols + c for pm in range(rows // TILE) for c in range(qkv_cols)]
            for g in range(self.world):
                order += [
                    pm * cols + g * group_cols + c for pm in range(rows // TILE) for c in range(qkv_cols, group_cols)
                ]
            cus = torch.cuda.get_device_properties(self.device).multi_processor_count - PULL_PER_PEER * (self.world - 1)
            last = len(order) % cus
            if 0 < last <= cus // 2 and last <= rows // TILE * self.world * (group_cols - qkv_cols):
                order[-last:] = [
                    -1 - (t // cols * 2 * cols + 2 * (t % cols) + h) for t in order[-last:] for h in (0, 1)
                ]
            self._tile_maps[rows] = torch.tensor(order, dtype=torch.int32, device=self.device)
        return self._tile_maps[rows]

    def close(self):
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._free()
        self._send = None


def qkv_gemm_all_to_all(xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, workspace: Workspace,
                        _skip_wait: bool = False):
    """(recv [W, rows, q|k|v], gate [W, rows, gate]) BF16 views of the workspace for x = (xq E4M3 [rows, K], xs FP32
    [rows]) and the gathered weight (wq E4M3 [N, K], ws FP32 [N]). ``_skip_wait`` drops the flag waits (tests only:
    proves the flags are what makes the result correct). Its workspace must be closed and discarded afterward:
    skipping waits can poison the epoch/flags. It requires an unused workspace so no previously captured normal
    graph can replay poisoned state; reuse and unsafe graph capture are rejected. Every rank must make
    every call with the same rows and test mode, and prepare new row counts collectively and eagerly before graph
    capture (see Workspace.tile_map)."""
    ws_ = workspace
    if getattr(ws_, "_closed", False):
        raise ValueError("qkv_gemm_all_to_all: workspace is closed")
    if getattr(ws_, "_skip_wait_used", False):
        raise ValueError("qkv_gemm_all_to_all: workspace used with _skip_wait must be closed and discarded")
    if _skip_wait and getattr(ws_, "_normal_used", False):
        raise ValueError("qkv_gemm_all_to_all: _skip_wait requires an unused workspace")
    if _skip_wait and torch.cuda.is_current_stream_capturing():
        raise ValueError("qkv_gemm_all_to_all: _skip_wait cannot be captured")
    for name, tensor, dtype in (("xq", xq, torch.float8_e4m3fn), ("wq", wq, torch.float8_e4m3fn),
                                ("xs", xs, torch.float32), ("ws", ws, torch.float32)):
        if tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"qkv_gemm_all_to_all: {name} must be contiguous {dtype}")
    if xq.ndim != 2 or wq.ndim != 2:
        raise ValueError("qkv_gemm_all_to_all: xq and wq must be matrices")
    rows, k = xq.shape
    w, qkv_w, gate_w = ws_.world, ws_.qkv_width, ws_.gate_width
    n = w * ws_.group_width
    if rows <= 0 or rows % TILE or rows > ws_.max_rows or wq.shape != (n, k) or k % 256 or k < 512:
        raise ValueError(f"qkv_gemm_all_to_all: unsupported rows={rows}, weight {tuple(wq.shape)}, K={k}")
    if xs.shape != (rows, ) or ws.shape != (n, ):
        raise ValueError("qkv_gemm_all_to_all: xs and ws must be scale vectors of length rows and N")
    if any(not tensor.is_cuda or tensor.device != ws_.device for tensor in (xq, xs, wq, ws)):
        raise ValueError("qkv_gemm_all_to_all: inputs must be on the workspace CUDA device")
    for name, tensor, width in (("recv_buf", ws_.recv_buf, qkv_w), ("gate_buf", ws_.gate_buf, gate_w)):
        if (tensor.ndim != 1 or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                or tensor.device != ws_.device or tensor.numel() < w * rows * width):
            raise ValueError(
                f"qkv_gemm_all_to_all: {name} must be contiguous BF16 on the workspace device with capacity")
    tile_map = ws_.tile_map(rows)
    recv = ws_.recv_buf[:w * rows * qkv_w].view(w, rows, qkv_w)
    gate = ws_.gate_buf[:w * rows * gate_w].view(w, rows, gate_w)
    grid = (PULL_PER_PEER * (w - 1) + tile_map.numel(), )
    if _skip_wait:
        ws_._skip_wait_used = True
    else:
        ws_._normal_used = True
    _qkv_a2a_kernel[grid](xq, wq, xs, ws, gate, n, k, _TILE_LAYOUT, ws_.group_width, qkv_w, rows, tile_map,
                          ws_.send_tab, recv, ws_.ready_tab, ws_.sig_tab, ws_.done, ws_.epoch, ws_.rank, w,
                          PULL_PER_PEER, _skip_wait, num_warps=8, num_stages=1, matrix_instr_nonkdim=16)
    return recv, gate
