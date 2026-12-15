"""Mid-size MXFP6 GEMM routes for gfx950 (M in [1024, 2048]).

Long-K shapes with fewer 256x256 tiles than CUs, and grids that end in a partial
wave of them, run the 256x256 interwave core
(``gfx950._iw256_segment``) split along K, with split-major, XCD-aware program
placement, or as Stream-K over K pieces (one or two K phases per XCD,
depending on the tuned entry). Only measured shape/layout cases route here (never mn_major, which wasn't
timed). Natural scales are first repacked, in one launch, into the cuBLAS-blocked layout the core reads
in place; mfma_preshuffled scales are read in place (``_presh_segment``).
Full grids whose N is not a multiple of 256 run whole 256x256 tiles with the
last N tile moved back to end at N. Shapes where the persistent core
(``gfx950_core``) is faster run there, with the same split-K and Stream-K
schedules given to it as work-item hooks (``launch_core``).
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ... import _mfma_preshuffled_b_chunk
from .gfx950 import (_SCALE_A, _SCALE_B, _SCALE_BLK_LDS, _COPY_SCALE_BLK, _finish_partials, _iw256_segment, _iw_load,
                     _iw_load_data, _publish_partial, _reset_lock, _scale_base, _scale_off, _scale_off_blk,
                     _split_locks, _store_partial, _store_quadrant, _wait_partials)
from .gfx950_core import (_COPY_PRESH, _COPY_PRESH_SHIFT, _PRESH_LDS, _PRESH_SHIFT_LDS, _presh_phys)

# LLVM options for the interwave launches here. With ds_read2_b64 combining (the
# default) the 256-VGPR segment loop spills: 1 VGPR for the fused two-way split,
# 4 for Stream-K and 32 for the 96-row preshuffled tail in the AMDGCN of
# 2048x3072x18048; separate ds_read_b64 reads spill 0, 0 and 8.
_LLVM_CL_OPTS = "amdgpu-combine-ds-read-b64=false"


@triton.jit
def _reduce_splits(partials_ptr, out_ptr, MN, SPLIT_K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    """BF16 sum of ``SPLIT_K`` FP32 partials (slot stride ``MN``), added in slot order."""
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < MN
    total = tl.load(partials_ptr + offsets, mask=mask, other=0, cache_modifier=".cg")
    for s in tl.static_range(1, SPLIT_K):
        total += tl.load(partials_ptr + s * MN + offsets, mask=mask, other=0, cache_modifier=".cg")
    tl.store(out_ptr + offsets, total.to(tl.bfloat16), mask=mask, cache_modifier=".cs")


@triton.jit
def _mid_work(program, GM: tl.constexpr, GN: tl.constexpr, SPLIT_K: tl.constexpr, GROUP_M: tl.constexpr,
              XCD: tl.constexpr):
    """(split, pm, pn) of ``program``.

    Work items are ordered split-major, then by GROUP_M-grouped tile order. With
    ``XCD``, XCD x (programs p with p % 8 == x) takes the contiguous item range
    [x * W / 8, (x + 1) * W / 8), so the programs sharing one L2 walk the same K
    range over a compact block of tiles.
    """
    TILES: tl.constexpr = GM * GN
    W: tl.constexpr = TILES * SPLIT_K
    if XCD:
        per_xcd: tl.constexpr = W // 8
        tall: tl.constexpr = W % 8
        xcd = program % 8
        local = program // 8
        if tall == 0:
            w = xcd * per_xcd + local
        else:
            w = tl.where(xcd < tall, xcd * (per_xcd + 1) + local, tall * (per_xcd + 1) + (xcd - tall) * per_xcd + local)
    else:
        w = program
    split_id = w // TILES
    t = w % TILES
    first_m = t // (GROUP_M * GN) * GROUP_M
    group_m = tl.minimum(GM - first_m, GROUP_M)
    pm = first_m + t % (GROUP_M * GN) % group_m
    pn = t % (GROUP_M * GN) // group_m
    return split_id, pm, pn


@triton.jit
def _gemm_mid_iw256(A, B, C, WS, LOCKS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    K_TILES: tl.constexpr, SPLIT_K: tl.constexpr, FUSED: tl.constexpr, GROUP_M: tl.constexpr,
                    XCD: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr, BLOCKED: tl.constexpr,
                    N_SHIFT: tl.constexpr = 0, PRESH: tl.constexpr = False, B_L: tl.constexpr = 128,
                    B_P: tl.constexpr = 128):
    """256x256 interwave tiles, split ``SPLIT_K`` ways along K into whole-K-tile ranges.

    Split s owns ``K_TILES`` = KT // SPLIT_K tiles, plus one more for the first
    KT % SPLIT_K splits; the constexpr count keeps the core's loop static. With
    N not a multiple of 256, the last N tile is moved back by ``N_SHIFT`` rows to
    end at row N: it recomputes the previous tile's last columns, with the same
    K order and so the same values, and needs no masking. Partials
    are combined in split order, by the last-arriving split (``FUSED``) or by
    ``_reduce_splits``, so results do not depend on arrival order.
    """
    tile_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [[1024, 16]],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 0], [32, 0], [64, 0], [2, 0], [4, 0], [8, 0],
         [16, 0]],
        [128, 128],
    )
    a_top_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    b_left_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    b_right_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    sa_s, sb_s = _scale_bufs(BLOCKED, PRESH, B_L != B_P)

    GM: tl.constexpr = M // 256
    GN: tl.constexpr = (N + N_SHIFT) // 256
    KT: tl.constexpr = K // 128
    split_id, pm, pn = _mid_work(tl.program_id(0), GM, GN, SPLIT_K, GROUP_M, XCD)
    if N_SHIFT != 0:
        tl.static_assert(SPLIT_K == 1 and (N + N_SHIFT) % 256 == 0 and N_SHIFT % 4 == 0)
        tl.static_assert(not BLOCKED or N_SHIFT % 128 == 0, "cuBLAS-blocked scales shift by whole 128-row atoms")
        tl.static_assert(not PRESH or N_SHIFT == 0, "shifted tiles can't read mfma_preshuffled scales yet")
        if pn == GN - 1:
            B -= N_SHIFT * K
            if BLOCKED:
                SB -= N_SHIFT // 128 * KT * 512
            else:
                SB -= N_SHIFT * (K // 32)
            C -= N_SHIFT
    tl.static_assert(K_TILES >= 2 and K_TILES == KT // SPLIT_K)
    extra: tl.constexpr = KT % SPLIT_K
    first_tile = split_id * K_TILES + tl.minimum(split_id, extra)
    main_tiles: tl.constexpr = K_TILES - K_TILES % 2
    acc_tl, acc_bl, acc_tr, acc_br = _segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn,
                                              first_tile, main_tiles, M, N, K, A_FORMAT, B_FORMAT, BLOCKED, PRESH, B_L,
                                              B_P)

    # Odd tile count, plus one extra tile for each of the first ``extra`` splits.
    # The loop is emitted even when it never runs: without it the core spills.
    for t in tl.range(0, K_TILES % 2 + (split_id < extra).to(tl.int32), num_stages=1):
        acc_tl, acc_bl, acc_tr, acc_br = _mid_tail_tile(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s,
                                                        pm, pn, first_tile + main_tiles + t, acc_tl, acc_bl, acc_tr,
                                                        acc_br, M, N, K, A_FORMAT, B_FORMAT, BLOCKED, PRESH, B_L, B_P)

    tile_off = pm.to(tl.int64) * 256 * N + pn * 256
    cm = tlx.rematerialized_range(0, 128, 10, placement=K_TILES)
    cn = tlx.rematerialized_range(0, 128, 11, placement=K_TILES)
    tile_id = pm * GN + pn
    if FUSED:
        lock = LOCKS + 2 * tile_id
        arrived = tl.atomic_add(lock, 1, sem="relaxed", scope="gpu")
        if arrived < SPLIT_K - 1:
            ws = WS + split_id.to(tl.int64) * M * N + tile_id.to(tl.int64) * 65536
            _store_partial(acc_tl, ws)
            _store_partial(acc_bl, ws + 16384)
            _store_partial(acc_tr, ws + 32768)
            _store_partial(acc_br, ws + 49152)
            _publish_partial(lock)
        else:
            _wait_partials(lock, SPLIT_K - 1)
            ws = WS + tile_id.to(tl.int64) * 65536
            _finish_partials(acc_tl, ws, C + tile_off, cm, cn, M, N, SPLIT_K, split_id)
            _finish_partials(acc_bl, ws + 16384, C + tile_off, cm + 128, cn, M, N, SPLIT_K, split_id)
            _finish_partials(acc_tr, ws + 32768, C + tile_off, cm, cn + 128, M, N, SPLIT_K, split_id)
            _finish_partials(acc_br, ws + 49152, C + tile_off, cm + 128, cn + 128, M, N, SPLIT_K, split_id)
            _reset_lock(lock)
    else:
        out = C + tile_off
        if SPLIT_K > 1:
            out = WS + split_id.to(tl.int64) * M * N + tile_off
        _store_quadrant(acc_tl, out, cm, cn, N, SPLIT_K > 1)
        _store_quadrant(acc_bl, out, cm + 128, cn, N, SPLIT_K > 1)
        _store_quadrant(acc_tr, out, cm, cn + 128, N, SPLIT_K > 1)
        _store_quadrant(acc_br, out, cm + 128, cn + 128, N, SPLIT_K > 1)


# mfma_preshuffled scales read in place, with the layouts and row arithmetic of
# gfx950_core (imported above). Only the copies differ here: K-tile pairs with a
# first-tile mask, instead of the core's padded-item mask.


@triton.jit
def _presh_off(KT: tl.constexpr):
    """Byte offsets of a K-tile pair's identity-chunk preshuffled scales for 256 rows, and the first-tile mask."""
    r = tl.arange(0, 256)[:, None]
    c = tl.arange(0, 8)[None, :]
    off = (r // 64) * (KT * 256) + (c // 4) * 256 + (c % 2) * 128 + (r % 32) * 4 + (c // 2 % 2) * 2 + r // 32 % 2
    return tlx.require_layout(off, _COPY_PRESH), tlx.require_layout(c + 0 * r < 4, _COPY_PRESH)


@triton.jit
def _presh_b_src(SB, pn, first_tile, K: tl.constexpr, B_L: tl.constexpr, B_P: tl.constexpr):
    """Base address, copy offsets and first-tile mask of B's preshuffled scales for tile ``pn``."""
    KT: tl.constexpr = K // 128
    if B_L == B_P:
        off, mask = _presh_off(KT)
        return SB + pn.to(tl.int64) * KT * 1024 + first_tile * 256, off, mask
    else:
        b0 = _presh_phys(pn * 256, B_L, B_P) // 64
        r = tl.arange(0, 512)[:, None]
        c = tl.arange(0, 8)[None, :]
        p = _presh_phys(pn * 256 + r % 256, B_L, B_P)
        off = ((p // 64 - b0) * (KT * 256) + (c // 4) * 256 + (c % 2) * 128 + (p % 32) * 4 + (c // 2 % 2) * 2 +
               p // 32 % 2 + r // 256)
        mask = tlx.require_layout(c + 0 * r < 4, _COPY_PRESH_SHIFT)
        return SB + b0.to(tl.int64) * KT * 256 + first_tile * 256, tlx.require_layout(off, _COPY_PRESH_SHIFT), mask


@triton.jit
def _presh_load(dst, src, data_off, sdst, ssrc, scale_off, scale_mask):
    """``gfx950._iw_load`` for preshuffled scales, whose 4-byte words the copy offsets do not prove contiguous."""
    tlx.buffer_load_to_local(dst, src, data_off, contiguity=16)
    tlx.buffer_load_to_local(sdst, ssrc, scale_off, mask=scale_mask, contiguity=4)
    tlx.async_load_commit_group()


@triton.jit
def _sa_read(buf, half: tl.constexpr, tile: tl.constexpr):
    return tlx.local_load(tlx.local_slice(buf, [128 * half, 4 * tile], [128, 4]), layout=_SCALE_A, relaxed=True)


@triton.jit
def _sb_read(buf, half: tl.constexpr, tile: tl.constexpr):
    return tlx.local_load(tlx.local_slice(buf, [128 * half, 4 * tile], [128, 4]), layout=_SCALE_B, relaxed=True)


@triton.jit
def _presh_segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn, first_tile, n_tiles,
                   M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
                   B_L: tl.constexpr, B_P: tl.constexpr):
    """``gfx950._iw256_segment`` with mfma_preshuffled scales read in place (same schedule, same order of sums)."""
    TB: tl.constexpr = 96
    KT: tl.constexpr = K // 128
    rows = tl.arange(0, 128)
    slots = tl.arange(0, 128)
    data_off = rows[:, None] * K + ((slots // 32) * 24 + slots % 32)[None, :]
    sa_off, _ = _presh_off(KT)
    sa_base = SA + pm.to(tl.int64) * KT * 1024 + first_tile * 256
    sb_base, sb_off, _ = _presh_b_src(SB, pn, first_tile, K, B_L, B_P)
    a_base = A + pm.to(tl.int64) * 256 * K + first_tile * TB
    a_bot_base = a_base + 128 * K
    b_base = B + pn.to(tl.int64) * 256 * K + first_tile * TB
    b_right_base = b_base + 128 * K
    PAIR: tl.constexpr = 512

    acc_tl = tl.zeros((128, 128), tl.float32)
    acc_bl = tl.zeros((128, 128), tl.float32)
    acc_tr = tl.zeros((128, 128), tl.float32)
    acc_br = tl.zeros((128, 128), tl.float32)
    cur = 0

    _presh_load(b_left_s[0], b_base, data_off, tlx.local_view(sb_s, cur), sb_base, sb_off, None)
    _presh_load(a_top_s[0], a_base, data_off, tlx.local_view(sa_s, cur), sa_base, sa_off, None)
    _iw_load_data(a_bot_s[0], a_bot_base, data_off)
    _iw_load_data(b_right_s[0], b_right_base, data_off)
    _iw_load_data(b_left_s[1], b_base + TB, data_off)
    _iw_load_data(a_top_s[1], a_base + TB, data_off)
    _iw_load_data(a_bot_s[1], a_bot_base + TB, data_off)
    _iw_load_data(b_right_s[1], b_right_base + TB, data_off)
    a_base += 2 * TB
    a_bot_base += 2 * TB
    b_base += 2 * TB
    b_right_base += 2 * TB
    sa_base += PAIR
    sb_base += PAIR

    tlx.async_load_wait_group(6)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[0]), relaxed=True)
    sb_l = _sb_read(tlx.local_view(sb_s, cur), 0, 0)
    a_top = tlx.local_load(a_top_s[0], relaxed=True)
    sa_t = _sa_read(tlx.local_view(sa_s, cur), 0, 0)

    for _ in tl.range(0, n_tiles - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                if slot == 0:
                    _presh_load(b_left_s[slot], b_base, data_off, tlx.local_view(sb_s, 1 - cur), sb_base, sb_off, None)
                else:
                    _iw_load_data(b_left_s[slot], b_base + TB, data_off)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(a_bot_s[slot], relaxed=True)
                sa_b = _sa_read(tlx.local_view(sa_s, cur), 1, slot)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                if slot == 0:
                    _presh_load(a_top_s[slot], a_base, data_off, tlx.local_view(sa_s, 1 - cur), sa_base, sa_off, None)
                else:
                    _iw_load_data(a_top_s[slot], a_base + TB, data_off)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_right = tlx.local_load(tlx.local_trans(b_right_s[slot]), relaxed=True)
                sb_r = _sb_read(tlx.local_view(sb_s, cur), 1, slot)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                _iw_load_data(a_bot_s[slot], a_bot_base + slot * TB, data_off)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_left = tlx.local_load(tlx.local_trans(b_left_s[1 - slot]), relaxed=True)
                if slot == 0:
                    sb_l = _sb_read(tlx.local_view(sb_s, cur), 0, 1)
                else:
                    sb_l = _sb_read(tlx.local_view(sb_s, 1 - cur), 0, 0)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                _iw_load_data(b_right_s[slot], b_right_base + slot * TB, data_off)
                if slot == 1:
                    a_base += 2 * TB
                    a_bot_base += 2 * TB
                    b_base += 2 * TB
                    b_right_base += 2 * TB
                    sa_base += PAIR
                    sb_base += PAIR
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_top = tlx.local_load(a_top_s[1 - slot], relaxed=True)
                if slot == 0:
                    sa_t = _sa_read(tlx.local_view(sa_s, cur), 0, 1)
                else:
                    sa_t = _sa_read(tlx.local_view(sa_s, 1 - cur), 0, 0)
        cur = 1 - cur

    sa_cur = tlx.local_view(sa_s, cur)
    sb_cur = tlx.local_view(sb_s, cur)
    acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
    tlx.async_load_wait_group(5)
    a_bot = tlx.local_load(a_bot_s[0], relaxed=True)
    sa_b = _sa_read(sa_cur, 1, 0)
    acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
    tlx.async_load_wait_group(4)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[0]), relaxed=True)
    sb_r = _sb_read(sb_cur, 1, 0)
    acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
    tlx.async_load_wait_group(3)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[1]), relaxed=True)
    sb_l = _sb_read(sb_cur, 0, 1)
    acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)
    tlx.async_load_wait_group(2)
    a_top = tlx.local_load(a_top_s[1], relaxed=True)
    sa_t = _sa_read(sa_cur, 0, 1)
    acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
    tlx.async_load_wait_group(1)
    a_bot = tlx.local_load(a_bot_s[1], relaxed=True)
    sa_b = _sa_read(sa_cur, 1, 1)
    acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
    tlx.async_load_wait_group(0)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[1]), relaxed=True)
    sb_r = _sb_read(sb_cur, 1, 1)
    acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
    acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)
    return acc_tl, acc_bl, acc_tr, acc_br


@triton.jit
def _scale_bufs(BLOCKED: tl.constexpr, PRESH: tl.constexpr, B_SHIFT: tl.constexpr):
    """The A and B scale pair buffers of the 256x256 routes for this scale layout."""
    if PRESH:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_PRESH_LDS)
        if B_SHIFT:
            sb_s = tlx.local_alloc((512, 8), tl.uint8, 2, layout=_PRESH_SHIFT_LDS)
        else:
            sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_PRESH_LDS)
    elif BLOCKED:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
    else:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2)
    return sa_s, sb_s


@triton.jit
def _segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn, first_tile, n_tiles,
             M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
             BLOCKED: tl.constexpr, PRESH: tl.constexpr, B_L: tl.constexpr, B_P: tl.constexpr):
    if PRESH:
        return _presh_segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn, first_tile,
                              n_tiles, M, N, K, A_FORMAT, B_FORMAT, B_L, B_P)
    else:
        return _iw256_segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn, first_tile,
                              n_tiles, M, N, K, A_FORMAT, B_FORMAT, False, BLOCKED)


@triton.jit
def _mid_tail_tile(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn, tile, acc_tl, acc_bl,
                   acc_tr, acc_br, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, A_FORMAT: tl.constexpr,
                   B_FORMAT: tl.constexpr, BLOCKED: tl.constexpr, PRESH: tl.constexpr = False, B_L: tl.constexpr = 128,
                   B_P: tl.constexpr = 128):
    """Accumulate the single K tile ``tile`` of tile (pm, pn), staged through slot 0."""
    rows = tl.arange(0, 128)
    slots = tl.arange(0, 128)
    data_off = rows[:, None] * K + ((slots // 32) * 24 + slots % 32)[None, :]
    if PRESH:
        sa_off, sa_mask = _presh_off(K // 128)
        sa_src = SA + pm.to(tl.int64) * (K // 128) * 1024 + tile * 256
        sb_src, sb_off, sb_mask = _presh_b_src(SB, pn, tile, K, B_L, B_P)
    else:
        if BLOCKED:
            sa_off, sa_mask = _scale_off_blk(256, _COPY_SCALE_BLK, K)
        else:
            sa_off, sa_mask = _scale_off(K)
        sb_off, sb_mask = sa_off, sa_mask
        sa_src = _scale_base(SA, pm, tile, M, 256, K, False, BLOCKED)
        sb_src = _scale_base(SB, pn, tile, N, 256, K, False, BLOCKED)
    TB: tl.constexpr = 96
    tl.debug_barrier()
    a_t = A + pm.to(tl.int64) * 256 * K + tile * TB
    b_t = B + pn.to(tl.int64) * 256 * K + tile * TB
    if PRESH:
        _presh_load(b_left_s[0], b_t, data_off, sb_s[0], sb_src, sb_off, sb_mask)
        _presh_load(a_top_s[0], a_t, data_off, sa_s[0], sa_src, sa_off, sa_mask)
    else:
        _iw_load(b_left_s[0], b_t, data_off, sb_s[0], sb_src, sb_off, sb_mask)
        _iw_load(a_top_s[0], a_t, data_off, sa_s[0], sa_src, sa_off, sa_mask)
    _iw_load_data(a_bot_s[0], a_t + 128 * K, data_off)
    _iw_load_data(b_right_s[0], b_t + 128 * K, data_off)
    tlx.async_load_wait_group(0)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[0]), relaxed=True)
    sb_l = _sb_read(sb_s[0], 0, 0)
    a_top = tlx.local_load(a_top_s[0], relaxed=True)
    sa_t = _sa_read(sa_s[0], 0, 0)
    a_bot = tlx.local_load(a_bot_s[0], relaxed=True)
    sa_b = _sa_read(sa_s[0], 1, 0)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[0]), relaxed=True)
    sb_r = _sb_read(sb_s[0], 1, 0)
    acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
    acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
    acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
    acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)
    return acc_tl, acc_bl, acc_tr, acc_br


@triton.jit
def _gemm_mid_sk(A, B, C, WS, LOCKS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, PIECES: tl.constexpr,
                 PER_PROGRAM: tl.constexpr, GROUP_M: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
                 BLOCKED: tl.constexpr, PRESH: tl.constexpr = False, B_L: tl.constexpr = 128, B_P: tl.constexpr = 128):
    """Stream-K over 256x256 tiles in K pieces.

    Each tile's K tiles are cut into ``PIECES`` near-equal pieces of at least two
    K tiles, and program p owns pieces [p * PER_PROGRAM, (p + 1) * PER_PROGRAM)
    in tile-major order, run as one segment per tile it touches. Programs are
    not remapped across XCDs. When 8 * PER_PROGRAM is a multiple of PIECES, all
    programs of one XCD (p % 8) start their pieces at the same K offset, so the
    tiles they share panels with stream those panels through L2 together; that
    holds for most tuned entries, but not (16, 7) at 2048x3584x25600, where
    56 pieces is 3 tiles plus 8 pieces and an XCD runs two K phases half the K
    range apart. That entry still measured faster, so it stays.
    Pieces of one tile are combined in piece order by the arrival-counter fixup.
    """
    tile_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [[1024, 16]],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 0], [32, 0], [64, 0], [2, 0], [4, 0], [8, 0],
         [16, 0]],
        [128, 128],
    )
    a_top_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    b_left_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    b_right_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    sa_s, sb_s = _scale_bufs(BLOCKED, PRESH, B_L != B_P)

    GN: tl.constexpr = N // 256
    KT: tl.constexpr = K // 128
    program = tl.program_id(0)
    piece = program * PER_PROGRAM
    end = piece + PER_PROGRAM
    while piece < end:
        tile = piece // PIECES
        first_piece = piece - tile * PIECES
        n_pieces = tl.minimum(PIECES - first_piece, end - piece)
        k0 = first_piece * KT // PIECES
        n_tiles = (first_piece + n_pieces) * KT // PIECES - k0
        main_tiles = n_tiles - n_tiles % 2
        first_m = tile // (GROUP_M * GN) * GROUP_M
        group_m = tl.minimum(M // 256 - first_m, GROUP_M)
        pm = first_m + tile % (GROUP_M * GN) % group_m
        pn = tile % (GROUP_M * GN) // group_m
        # The previous segment's last LDS reads must finish before this one refills the slots.
        tl.debug_barrier()
        acc_tl, acc_bl, acc_tr, acc_br = _segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm,
                                                  pn, k0, main_tiles, M, N, K, A_FORMAT, B_FORMAT, BLOCKED, PRESH, B_L,
                                                  B_P)
        for _ in tl.range(0, n_tiles % 2, num_stages=1):
            acc_tl, acc_bl, acc_tr, acc_br = _mid_tail_tile(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s,
                                                            sb_s, pm, pn, k0 + main_tiles, acc_tl, acc_bl, acc_tr,
                                                            acc_br, M, N, K, A_FORMAT, B_FORMAT, BLOCKED, PRESH, B_L,
                                                            B_P)
        first_program = tile * PIECES // PER_PROGRAM
        programs = (tile * PIECES + PIECES - 1) // PER_PROGRAM - first_program + 1
        tile_off = pm.to(tl.int64) * 256 * N + pn * 256
        cm = tlx.rematerialized_range(0, 128, 10, placement=n_tiles)
        cn = tlx.rematerialized_range(0, 128, 11, placement=n_tiles)
        if programs == 1:
            _store_quadrant(acc_tl, C + tile_off, cm, cn, N, False)
            _store_quadrant(acc_bl, C + tile_off, cm + 128, cn, N, False)
            _store_quadrant(acc_tr, C + tile_off, cm, cn + 128, N, False)
            _store_quadrant(acc_br, C + tile_off, cm + 128, cn + 128, N, False)
        else:
            lock = LOCKS + 2 * tile
            own = program - first_program
            arrived = tl.atomic_add(lock, 1, sem="relaxed", scope="gpu")
            if arrived < programs - 1:
                ws = WS + own.to(tl.int64) * M * N + tile.to(tl.int64) * 65536
                _store_partial(acc_tl, ws)
                _store_partial(acc_bl, ws + 16384)
                _store_partial(acc_tr, ws + 32768)
                _store_partial(acc_br, ws + 49152)
                _publish_partial(lock)
            else:
                _wait_partials(lock, programs - 1)
                ws = WS + tile.to(tl.int64) * 65536
                _finish_partials(acc_tl, ws, C + tile_off, cm, cn, M, N, programs, own)
                _finish_partials(acc_bl, ws + 16384, C + tile_off, cm + 128, cn, M, N, programs, own)
                _finish_partials(acc_tr, ws + 32768, C + tile_off, cm, cn + 128, M, N, programs, own)
                _finish_partials(acc_br, ws + 49152, C + tile_off, cm + 128, cn + 128, M, N, programs, own)
                _reset_lock(lock)
        piece += n_pieces


def launch_sk(a, a_scale, b, b_scale, out, a_format, b_format, *, pieces, per_program, group_m=4, blocked=True,
              presh=None):
    """Stream-K launch; ``presh`` = B's (logical, physical) row chunk for mfma_preshuffled scales read in place."""
    M, K = a.shape
    N = b.shape[0]
    tiles = M // 256 * (N // 256)
    assert tiles * pieces % per_program == 0 and K // 128 // pieces >= 2
    grid = tiles * pieces // per_program
    slots = -(-pieces // per_program) + 1
    workspace = torch.empty((slots, M, N), device=a.device, dtype=torch.float32)
    _gemm_mid_sk[(grid, )](a, b, out, workspace, _split_locks(a.device, tiles), a_scale.view(torch.uint8),
                           b_scale.view(torch.uint8), M, N, K, pieces, per_program, group_m, a_format, b_format, blocked
                           and presh is None, presh is not None, *(presh or (128, 128)), num_warps=8, num_stages=1,
                           matrix_instr_nonkdim=16, disable_unclustered_high_rp_reschedule=True,
                           reverse_local_assignment=True, llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ),
                           llvm_cl_opts=_LLVM_CL_OPTS)
    return out


@triton.jit
def _blocked_from_scales(SA, SB, OA, OB, A_BLOCKS: tl.constexpr, KT: tl.constexpr, TT: tl.constexpr,
                         LAYOUT: tl.constexpr, A_ROWS: tl.constexpr, B_ROWS: tl.constexpr, A_LOGICAL: tl.constexpr,
                         A_PHYSICAL: tl.constexpr, B_LOGICAL: tl.constexpr, B_PHYSICAL: tl.constexpr):
    """cuBLAS-blocked scales of A and B (one launch) from natural, mn_major or ``mfma_preshuffled`` bytes.

    Program (block, tile group) writes the 512-byte atoms of one 128-row block
    for ``TT`` consecutive K tiles. Atom word (q, j) holds row 32 * j + q's
    four group bytes. Natural rows read that word directly and mn_major rows
    gather its bytes from four group rows. Preshuffled 32-row group g of the
    block sits in 64-row band g' // 2, half h = g' % 2, of its physical group
    g', and its bytes for groups (0, 1, 2, 3) are bytes (h, h, 2 + h, 2 + h) of
    the band's words at 4 * q and 128 + 4 * q.
    """
    block = tl.program_id(0)
    tg = tl.program_id(1)
    is_a = block < A_BLOCKS
    rb = tl.where(is_a, block, block - A_BLOCKS)
    src = tl.where(is_a, SA, SB)
    dst = tl.where(is_a, OA, OB).to(tl.pointer_type(tl.uint32))
    # [tile, q, j]: each thread stores 16 contiguous bytes, the four j words of one q.
    t = tg * TT + tl.arange(0, TT)[:, None, None]
    q = tl.arange(0, 32)[None, :, None]
    j = tl.arange(0, 4)[None, None, :]
    valid = t < KT
    out_off = (rb.to(tl.int64) * KT + t) * 128 + q * 4 + j
    if LAYOUT == "mfma_preshuffled":
        g = rb * 4 + j
        logical_groups = tl.where(is_a, A_LOGICAL // 32, B_LOGICAL // 32)
        physical_groups = tl.where(is_a, A_PHYSICAL // 32, B_PHYSICAL // 32)
        pg = g // logical_groups * physical_groups + g % logical_groups
        words = src.to(tl.pointer_type(tl.uint32)) + (pg // 2).to(tl.int64) * KT * 64 + t * 64 + q
        lo = tl.load(words, mask=valid) >> (pg % 2 * 8).to(tl.uint32)
        hi = tl.load(words + 32, mask=valid) >> (pg % 2 * 8).to(tl.uint32)
        word = (lo & 0xFF) | ((hi & 0xFF) << 8) | (((lo >> 16) & 0xFF) << 16) | (((hi >> 16) & 0xFF) << 24)
    elif LAYOUT == "mn_major":
        row = rb * 128 + j * 32 + q
        rows = tl.where(is_a, A_ROWS, B_ROWS)
        word = tl.zeros((TT, 32, 4), tl.uint32)
        for i in tl.static_range(4):
            byte = tl.load(src + (t * 4 + i).to(tl.int64) * rows + row, mask=valid)
            word |= byte.to(tl.uint32) << (8 * i)
    else:
        # Natural rows hold their K tiles' words contiguously: load [q, j, tile], then transpose.
        tn = tg * TT + tl.arange(0, TT)[None, None, :]
        row = rb * 128 + tl.arange(0, 4)[None, :, None] * 32 + tl.arange(0, 32)[:, None, None]
        natural = tl.load(src.to(tl.pointer_type(tl.uint32)) + row.to(tl.int64) * KT + tn, mask=tn < KT)
        word = tl.permute(natural, (2, 0, 1))
    tl.store(dst + out_off, word, mask=valid)


def blocked_scales(a_scale, b_scale, M, N, K, sf_layout, b_chunk=(128, 128), tt=16):
    """cuBLAS-blocked copies of natural, mn_major or mfma_preshuffled scales; M and N are multiples of 128.

    ``b_chunk`` is B's preshuffled (logical, physical) row chunk; A's is always (128, 128).
    """
    kt = K // 128
    oa = torch.empty(M * K // 32, dtype=torch.uint8, device=a_scale.device)
    ob = torch.empty(N * K // 32, dtype=torch.uint8, device=a_scale.device)
    grid = (M // 128 + N // 128, triton.cdiv(kt, tt))
    _blocked_from_scales[grid](a_scale.view(torch.uint8), b_scale.view(torch.uint8), oa, ob, M // 128, kt, tt,
                               sf_layout, M, N, 128, 128, *b_chunk, num_warps=4)
    return oa.view(torch.float8_e8m0fnu), ob.view(torch.float8_e8m0fnu)


def launch_iw256(a, a_scale, b, b_scale, out, a_format, b_format, *, split_k, group_m=4, xcd=True, blocked=True,
                 fused=None, presh=None):
    """Split-K launch; ``presh`` = B's (logical, physical) row chunk for mfma_preshuffled scales read in place."""
    M, K = a.shape
    N = b.shape[0]
    n_shift = -N % 256
    tiles = M // 256 * ((N + n_shift) // 256)
    if fused is None:
        fused = split_k == 2
    locks = _split_locks(a.device, tiles) if fused else out
    workspace = out
    if split_k > 1:
        workspace = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
    _gemm_mid_iw256[(tiles * split_k, )](a, b, out, workspace, locks, a_scale.view(torch.uint8),
                                         b_scale.view(torch.uint8), M, N, K, K // 128 // split_k, split_k, fused,
                                         group_m, xcd, a_format, b_format, blocked and presh is None, n_shift, presh
                                         is not None, *(presh or (128, 128)), num_warps=8, num_stages=1,
                                         matrix_instr_nonkdim=16, disable_unclustered_high_rp_reschedule=True,
                                         reverse_local_assignment=True, llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ),
                                         llvm_cl_opts=_LLVM_CL_OPTS)
    if split_k > 1 and not fused:
        _reduce_splits[(triton.cdiv(M * N, 2048), )](workspace, out, M * N, split_k, 2048, num_warps=8)
    return out


@triton.jit
def _natural_from_blocked(SA, SB, OA, OB, A_ROWS: tl.constexpr, B_ROWS: tl.constexpr, KT: tl.constexpr,
                          BLOCK: tl.constexpr):
    """Natural scales of A and B (one launch) from cuBLAS-blocked atoms: one 4-byte word per (row, K tile)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    is_a = offs < A_ROWS * KT
    word = tl.where(is_a, offs, offs - A_ROWS * KT)
    row = word // KT
    t = word % KT
    src = ((row // 128) * KT + t) * 128 + (row % 32) * 4 + row // 32 % 4
    sa = SA.to(tl.pointer_type(tl.uint32))
    sb = SB.to(tl.pointer_type(tl.uint32))
    oa = OA.to(tl.pointer_type(tl.uint32))
    ob = OB.to(tl.pointer_type(tl.uint32))
    tl.store(oa + word, tl.load(sa + src, mask=is_a), mask=is_a)
    in_b = (~is_a) & (offs < (A_ROWS + B_ROWS) * KT)
    tl.store(ob + word, tl.load(sb + src, mask=in_b), mask=in_b)


def natural_scales(a_scale, b_scale, M, N, K, block=1024):
    """Natural ``[rows, K // 32]`` copies of cuBLAS-blocked scales (rows padded to 128 in the atoms)."""
    kt = K // 128
    oa = torch.empty((M, K // 32), dtype=torch.uint8, device=a_scale.device)
    ob = torch.empty((N, K // 32), dtype=torch.uint8, device=a_scale.device)
    _natural_from_blocked[(triton.cdiv((M + N) * kt, block), )](a_scale.view(torch.uint8), b_scale.view(torch.uint8),
                                                                oa, ob, M, N, kt, block, num_warps=4)
    return oa.view(torch.float8_e8m0fnu), ob.view(torch.float8_e8m0fnu)


# ---- Routes on the persistent core (``gfx950_core``) --------------------------------------------------------
# The core runs work items (a 256x256 tile and a K-tile range) given by COUNT and ITEM hooks and hands each
# item's accumulators to an EPILOGUE hook. These hooks give it the split-K and Stream-K schedules of the
# interwave routes above, with the same K ranges and the same order of partial sums, so a shape gives the
# same bits on either.


@triton.jit
def _split_range(split_id, KT: tl.constexpr, SPLIT_K: tl.constexpr):
    """K tiles [k0, k0 + nk) of split ``split_id``: KT // SPLIT_K each, one more for the first KT % SPLIT_K."""
    per: tl.constexpr = KT // SPLIT_K
    extra: tl.constexpr = KT % SPLIT_K
    return split_id * per + tl.minimum(split_id, extra), per + (split_id < extra).to(tl.int32)


@triton.jit
def _split_of(k0, KT: tl.constexpr, SPLIT_K: tl.constexpr):
    """The split whose range starts at K tile ``k0``."""
    per: tl.constexpr = KT // SPLIT_K
    extra: tl.constexpr = KT % SPLIT_K
    return tl.where(k0 < extra * (per + 1), k0 // (per + 1), extra + (k0 - extra * (per + 1)) // per)


@triton.jit
def core_split_count(cta, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, SPLIT_K: tl.constexpr,
                     GROUP_M: tl.constexpr, XCD: tl.constexpr):
    """Split-K COUNT: items v = cta, cta + GRID, ... of the M // 256 * (N // 256) * SPLIT_K work items."""
    return (M // 256 * (N // 256) * SPLIT_K - cta + GRID - 1) // GRID


@triton.jit
def core_split_item(cta, n, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr,
                    SPLIT_K: tl.constexpr, GROUP_M: tl.constexpr, XCD: tl.constexpr):
    """Split-K ITEM: item v in the split-major, XCD-aware order of ``_mid_work`` (GRID % 8 == 0 or one item per
    program keeps item v on XCD v % 8)."""
    split_id, pm, pn = _mid_work(cta + n * GRID, M // 256, N // 256, SPLIT_K, GROUP_M, XCD)
    k0, nk = _split_range(split_id, K // 128, SPLIT_K)
    return pm, pn, k0, nk


@triton.jit
def _tile_fixup(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, own, parts, n, M: tl.constexpr, N: tl.constexpr):
    """Combine the ``parts`` partial items of a tile: the last to arrive adds all of them in ``own`` order."""
    tile = pm * (N // 256) + pn
    tile_off = pm.to(tl.int64) * 256 * N + pn * 256
    cm = tlx.rematerialized_range(0, 128, 10, placement=n)
    cn = tlx.rematerialized_range(0, 128, 11, placement=n)
    if parts == 1:
        _store_quadrant(acc_tl, C + tile_off, cm, cn, N, False)
        _store_quadrant(acc_bl, C + tile_off, cm + 128, cn, N, False)
        _store_quadrant(acc_tr, C + tile_off, cm, cn + 128, N, False)
        _store_quadrant(acc_br, C + tile_off, cm + 128, cn + 128, N, False)
    else:
        lock = LOCKS + 2 * tile
        arrived = tl.atomic_add(lock, 1, sem="relaxed", scope="gpu")
        if arrived < parts - 1:
            ws = WS + own.to(tl.int64) * M * N + tile.to(tl.int64) * 65536
            _store_partial(acc_tl, ws)
            _store_partial(acc_bl, ws + 16384)
            _store_partial(acc_tr, ws + 32768)
            _store_partial(acc_br, ws + 49152)
            _publish_partial(lock)
        else:
            _wait_partials(lock, parts - 1)
            ws = WS + tile.to(tl.int64) * 65536
            _finish_partials(acc_tl, ws, C + tile_off, cm, cn, M, N, parts, own)
            _finish_partials(acc_bl, ws + 16384, C + tile_off, cm + 128, cn, M, N, parts, own)
            _finish_partials(acc_tr, ws + 32768, C + tile_off, cm, cn + 128, M, N, parts, own)
            _finish_partials(acc_br, ws + 49152, C + tile_off, cm + 128, cn + 128, M, N, parts, own)
            _reset_lock(lock)


@triton.jit
def core_split_fixup(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, k0, nk, cta, n, M: tl.constexpr,
                     N: tl.constexpr, K: tl.constexpr, SPLIT_K: tl.constexpr, GROUP_M: tl.constexpr, XCD: tl.constexpr,
                     buf0, buf1):
    """Split-K EPILOGUE: in-kernel fixup, partials added in split order."""
    _tile_fixup(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, _split_of(k0, K // 128, SPLIT_K), SPLIT_K, n, M,
                N)


@triton.jit
def core_split_slot(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, k0, nk, cta, n, M: tl.constexpr,
                    N: tl.constexpr, K: tl.constexpr, SPLIT_K: tl.constexpr, GROUP_M: tl.constexpr, XCD: tl.constexpr,
                    buf0, buf1):
    """Split-K EPILOGUE: FP32 partial into the split's workspace slot, for ``_reduce_splits``."""
    out = WS + _split_of(k0, K // 128, SPLIT_K).to(tl.int64) * M * N + pm.to(tl.int64) * 256 * N + pn * 256
    cm = tlx.rematerialized_range(0, 128, 10, placement=n)
    cn = tlx.rematerialized_range(0, 128, 11, placement=n)
    _store_quadrant(acc_tl, out, cm, cn, N, True)
    _store_quadrant(acc_bl, out, cm + 128, cn, N, True)
    _store_quadrant(acc_tr, out, cm, cn + 128, N, True)
    _store_quadrant(acc_br, out, cm + 128, cn + 128, N, True)


@triton.jit
def core_sk_count(cta, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, PIECES: tl.constexpr,
                  PER_PROGRAM: tl.constexpr, GROUP_M: tl.constexpr):
    """Stream-K COUNT: the tiles that program ``cta``'s pieces [cta * PER_PROGRAM, + PER_PROGRAM) touch."""
    first = cta * PER_PROGRAM
    return (first + PER_PROGRAM - 1) // PIECES - first // PIECES + 1


@triton.jit
def core_sk_item(cta, n, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, PIECES: tl.constexpr,
                 PER_PROGRAM: tl.constexpr, GROUP_M: tl.constexpr):
    """Stream-K ITEM: the program's pieces of its n-th tile, as in ``_gemm_mid_sk``."""
    first = cta * PER_PROGRAM
    tile = first // PIECES + n
    lo = tl.maximum(first - tile * PIECES, 0)
    hi = tl.minimum(first + PER_PROGRAM - tile * PIECES, PIECES)
    KT: tl.constexpr = K // 128
    k0 = lo * KT // PIECES
    GN: tl.constexpr = N // 256
    first_m = tile // (GROUP_M * GN) * GROUP_M
    group_m = tl.minimum(M // 256 - first_m, GROUP_M)
    pm = first_m + tile % (GROUP_M * GN) % group_m
    pn = tile % (GROUP_M * GN) // group_m
    return pm, pn, k0, hi * KT // PIECES - k0


@triton.jit
def core_sk_fixup(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, k0, nk, cta, n, M: tl.constexpr,
                  N: tl.constexpr, K: tl.constexpr, PIECES: tl.constexpr, PER_PROGRAM: tl.constexpr,
                  GROUP_M: tl.constexpr, buf0, buf1):
    """Stream-K EPILOGUE: the programs of a tile add their pieces' partials in program order."""
    tile = cta * PER_PROGRAM // PIECES + n
    first_program = tile * PIECES // PER_PROGRAM
    parts = (tile * PIECES + PIECES - 1) // PER_PROGRAM - first_program + 1
    _tile_fixup(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, cta - first_program, parts, n, M, N)


def launch_core(a, a_scale, b, b_scale, out, a_format, b_format, route, *, blocked, preshuffled=False, group_m=4):
    """Run ``route`` on the persistent core: ("core", "tiles"), ("core", "split", split_k, fused) or
    ("core", "stream_k", pieces, per_program). Scales are natural, cuBLAS-blocked (``blocked``) or
    mfma_preshuffled (``preshuffled``, read in place with the B chunk ``_mfma_preshuffled_b_chunk`` picks)."""
    from . import gfx950_core  # gfx950_core imports gfx950, which imports this module lazily.

    M, K = a.shape
    N = b.shape[0]
    tiles = M // 256 * (N // 256)
    assert M % 256 == 0 and N % 256 == 0 and K % 128 == 0, route
    assert not (blocked and preshuffled), "scales are natural, cuBLAS-blocked or mfma_preshuffled"
    if route[1] == "split":
        # Every item needs a K tile, and _split_of divides by KT // split_k.
        assert 1 <= route[2] <= K // 128, route
    elif route[1] == "stream_k":
        assert 1 <= route[2] <= K // 128 and route[3] >= 1 and tiles * route[2] % route[3] == 0, route
    else:
        assert route[1] == "tiles", route
    cu_count = torch.cuda.get_device_properties(a.device).multi_processor_count
    if route[1] == "tiles":
        gfx950_core.launch(a, a_scale, b, b_scale, out, a_format, b_format, blocked, group_m, preshuffled=preshuffled)
        return out
    if route[1] == "split":
        split_k, fused = route[2], route[3]
        items = tiles * split_k
        grid = items if items <= cu_count else cu_count
        ws = locks = None
        if split_k == 1:
            epilogue = gfx950_core.store_tile
        elif fused:
            ws = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
            locks, epilogue = _split_locks(a.device, tiles), core_split_fixup
        else:
            ws, epilogue = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32), core_split_slot
        gfx950_core.launch(a, a_scale, b, b_scale, out, a_format, b_format, blocked, preshuffled=preshuffled, grid=grid,
                           count=core_split_count, item=core_split_item, epilogue=epilogue,
                           params=(split_k, group_m, 1), ws=ws, locks=locks)
        if split_k > 1 and not fused:
            _reduce_splits[(triton.cdiv(M * N, 2048), )](ws, out, M * N, split_k, 2048, num_warps=8)
        return out
    pieces, per_program = route[2], route[3]
    # Whole tiles per program means every tile has one owner, so the fixup stores
    # straight to C and needs no workspace (2 x M x N FP32 at N=153600) or locks;
    # the core still wants real pointers for both, so those get one element each.
    if per_program % pieces:
        ws = torch.empty((-(-pieces // per_program) + 1, M, N), device=a.device, dtype=torch.float32)
        locks = _split_locks(a.device, tiles)
    else:
        ws = torch.empty(1, device=a.device, dtype=torch.float32)
        locks = torch.zeros(1, device=a.device, dtype=torch.int32)
    gfx950_core.launch(a, a_scale, b, b_scale, out, a_format, b_format, blocked, preshuffled=preshuffled,
                       grid=tiles * pieces // per_program, count=core_sk_count, item=core_sk_item,
                       epilogue=core_sk_fixup, params=(pieces, per_program, group_m), ws=ws, locks=locks)
    return out


# Modeled 256x256 interwave costs on MI350X (us): a K step of a 256x256 tile
# with operands streamed from HBM (long K, cold L2), the per-tile prologue and
# BF16 store, the fused two-split fixup (per wave), and the HBM rate of the
# split workspace round trip (write + reduce read) for wider splits. The K step
# is the slope of unsplit 2048x6144xK (one wave of 192 programs) between K=16384
# and 32768 on this stack's compiler. The model only picks the split of a
# measured case: it has no base-route or scale-repack term, so routing is the
# exact set below, and every pick in it matches the fastest split measured.
_STEP_US = 1.8
_TILE_US = 6.0
_FUSED_US = 5.0
_WORKSPACE_TBPS = 6.0

# Measured MI350X Stream-K choices, keyed by (M, N, K, scale layout) because only
# the listed layouts were timed (the others may first pay a scale repack):
# ("stream_k", pieces per tile, pieces per program). Each beat the split route (or,
# outside _MEASURED_SPLIT, the base route) in an interleaved A/B.
_TUNED = {
    (2048, 3584, 25600, "natural"): ("stream_k", 16, 7),
    (2048, 3584, 25600, "cublas_blocked"): ("stream_k", 16, 7),
    (1024, 6144, 22656, "mfma_preshuffled"): ("stream_k", 8, 3),
    (1024, 6144, 39936, "cublas_blocked"): ("stream_k", 8, 3),
    (2048, 6144, 22656, "mfma_preshuffled"): ("stream_k", 4, 3),
    (2048, 6144, 39936, "mfma_preshuffled"): ("stream_k", 8, 6),
    (1024, 24576, 6144, "cublas_blocked"): ("stream_k", 2, 3),
    (1024, 36864, 1024, "mfma_preshuffled"): ("stream_k", 2, 6),
    (2048, 24576, 6144, "cublas_blocked"): ("stream_k", 2, 6),
}

# The exact (M, N, K, scale layout) cases timed faster on this route than on the
# base route (in an interleaved A/B of both); natural and mfma_preshuffled timings
# include the repack. mn_major wasn't timed, so it never routes here.
_MEASURED_SPLIT = frozenset({
    (2048, 3584, 25600, "natural"),
    (2048, 3584, 25600, "cublas_blocked"),
    (2048, 3072, 18048, "natural"),
    (2048, 3072, 18048, "cublas_blocked"),
    (1024, 6144, 159744, "mfma_preshuffled"),
    (1024, 6144, 22656, "mfma_preshuffled"),
    (1024, 1024, 159744, "cublas_blocked"),
    (1024, 6144, 67584, "mfma_preshuffled"),
    (1024, 3072, 15360, "cublas_blocked"),
    (1024, 1024, 24576, "natural"),
    (1024, 1024, 24576, "mfma_preshuffled"),
    (1024, 3072, 12416, "cublas_blocked"),
    (2048, 6144, 159744, "mfma_preshuffled"),
    (2048, 6144, 22656, "mfma_preshuffled"),
    (2048, 1024, 159744, "cublas_blocked"),
    (2048, 6144, 67584, "mfma_preshuffled"),
    (2048, 6144, 39936, "mfma_preshuffled"),
    (2048, 3072, 15360, "mfma_preshuffled"),
    (2048, 1024, 24576, "mfma_preshuffled"),
    (2048, 3072, 12416, "mfma_preshuffled"),
})


def _modeled_us(tiles, kt, split_k, mn, cu_count):
    waves = -(-tiles * split_k // cu_count)
    us = waves * (-(-kt // split_k) * _STEP_US + _TILE_US)
    if split_k == 2:
        us += waves * _FUSED_US
    elif split_k > 2:
        us += 2 * split_k * mn * 4 / (_WORKSPACE_TBPS * 1e6)
    return us


def split_k_for(M, N, K, cu_count):
    """split_k of the mid-size 256x256 split route, or None to keep the base route.

    The route takes 256-aligned M in [1024, 2048] and N with long K (at least 64
    K tiles) and picks the split with the lowest modeled time among the splits
    that fill at most one wave or fill whole waves exactly.
    """
    if not 1024 <= M <= 2048 or M % 256 or N % 256 or K % 128 or K // 128 < 64:
        return None
    tiles, kt = M // 256 * (N // 256), K // 128
    candidates = [s for s in range(1, 17) if kt // s >= 2 and (tiles * s <= cu_count or tiles * s % cu_count == 0)]
    if not candidates:
        return None
    split_k = min(candidates, key=lambda s: (_modeled_us(tiles, kt, s, M * N, cu_count), s))
    # An unsplit full grid is the base route's kernel, and an unsplit grid well short of the CUs
    # (below the 192 of 256 programs of the least-full measured case) leaves too much idle against
    # the base route's Stream-K, which this model doesn't price.
    if split_k == 1 and (tiles >= cu_count or tiles * 4 < cu_count * 3):
        return None
    return split_k


# The exact cases timed on the shifted-tile route (2.75 and 1.84 waves of 256x256
# tiles at K=1024). It runs unsplit without pricing the base route, so under-filled
# grids and long-K shapes don't get it until they're measured.
_MEASURED_SHIFT = frozenset({
    (2048, 22464, 1024, "natural"),
    (2048, 22464, 1024, "cublas_blocked"),
    (2048, 14976, 1024, "natural"),
    (2048, 14976, 1024, "cublas_blocked"),
})

# Preshuffled cases with no split that were timed faster unsplit on 256x256 tiles,
# with the scales read in place, than on the base route (in both abx metrics).
# split_k_for also returns None for short K and under-filled grids, so the absence
# of a split alone routes nothing here.
_MEASURED_PRESH_UNSPLIT = frozenset({
    (2048, 32768, 6144),
    (2048, 36864, 1024),
})

# Measured MI350X cases where the persistent core (``gfx950_core``) beat the
# interwave route above (or the base route) in an interleaved A/B, by scale layout,
# with mfma_preshuffled scales read in place by the core:
# ("core", "tiles"), ("core", "split", split_k, fused) or ("core", "stream_k", pieces, per_program).
# Shapes the core's default route takes (four tiles per CU, ahead of this hook in
# mm_mxfp6) aren't here: no mid schedule beat that default on them.
_CORE_ROUTES = {
    (2048, 15360, 3584, "natural"): ("core", "tiles"),
    (2048, 15360, 3584, "cublas_blocked"): ("core", "tiles"),
    (1024, 6144, 159744, "mfma_preshuffled"): ("core", "split", 8, False),
    (1024, 32768, 6144, "cublas_blocked"): ("core", "tiles"),
    (1024, 8192, 3072, "mfma_preshuffled"): ("core", "tiles"),
    (2048, 6144, 159744, "mfma_preshuffled"): ("core", "split", 4, False),
    (2048, 32768, 6144, "mfma_preshuffled"): ("core", "tiles"),
    (2048, 1024, 159744, "cublas_blocked"): ("core", "split", 8, False),
    (2048, 1024, 24576, "mfma_preshuffled"): ("core", "split", 8, False),
    (2048, 36864, 1024, "mfma_preshuffled"): ("core", "tiles"),
}


def mid_route(M, N, K, sf_layout, cu_count):
    """The mid-size route for this problem, or None to keep the base route.

    Returns ("split", split_k), ("stream_k", pieces, per_program), ("shift",)
    (a full grid of 256x256 tiles whose N is not a multiple of 256, with the
    last N tile moved back to end at N) or a ``_CORE_ROUTES`` route.
    """
    if not 1024 <= M <= 2048 or M % 256 or K % 128:
        return None
    if cu_count == 256 and (M, N, K, sf_layout) in _CORE_ROUTES:
        return _CORE_ROUTES[(M, N, K, sf_layout)]
    if N % 256:
        return ("shift", ) if cu_count == 256 and (M, N, K, sf_layout) in _MEASURED_SHIFT else None
    if cu_count != 256:
        return None
    if (M, N, K, sf_layout) in _TUNED:
        return _TUNED[(M, N, K, sf_layout)]
    if sf_layout == "mfma_preshuffled" and (M, N, K) in _MEASURED_PRESH_UNSPLIT:
        return ("split", 1)
    if (M, N, K, sf_layout) not in _MEASURED_SPLIT:
        return None
    split_k = split_k_for(M, N, K, cu_count)
    return None if split_k is None else ("split", split_k)


def mm_mxfp6_mid(a, a_scale, b, b_scale, out, sf_layout, a_format, b_format, b_chunk=None):
    """Run ``a @ b.T`` on the mid-size route into ``out``; False when the shape keeps the base route.

    ``b_chunk`` overrides the (logical, physical) B row chunk of mfma_preshuffled scales.
    """
    M, K = a.shape
    N = b.shape[0]
    route = mid_route(M, N, K, sf_layout, torch.cuda.get_device_properties(a.device).multi_processor_count)
    if route is None:
        return False
    if route[0] == "core":
        blocked, preshuffled = sf_layout == "cublas_blocked", False
        chunk = _mfma_preshuffled_b_chunk(M, N, K) if sf_layout == "mfma_preshuffled" else (128, 128)
        if sf_layout == "mfma_preshuffled" and b_chunk in (None, chunk) and chunk in ((128, 128), (96, 128)):
            # The core reads them in place, with the B chunk _mfma_preshuffled_b_chunk picks.
            preshuffled = True
        elif sf_layout in ("mn_major", "mfma_preshuffled"):
            # mn_major, or a B chunk the core doesn't take: repack to cuBLAS-blocked first.
            a_scale, b_scale = blocked_scales(a_scale, b_scale, M, N, K, sf_layout, b_chunk or chunk)
            blocked = True
        launch_core(a, a_scale, b, b_scale, out, a_format, b_format, route, blocked=blocked, preshuffled=preshuffled)
        return True
    if route[0] == "shift":
        # Blocked scales move with the tile only by whole 128-row atoms; otherwise read natural copies.
        blocked = sf_layout == "cublas_blocked"
        if blocked and N % 256 != 128:
            a_scale, b_scale = natural_scales(a_scale, b_scale, M, N, K)
            blocked = False
        launch_iw256(a, a_scale, b, b_scale, out, a_format, b_format, split_k=1, blocked=blocked)
        return True
    presh = None
    if sf_layout == "mfma_preshuffled":
        presh = _mfma_preshuffled_b_chunk(M, N, K) if b_chunk is None else b_chunk
    elif sf_layout != "cublas_blocked":
        a_scale, b_scale = blocked_scales(a_scale, b_scale, M, N, K, sf_layout)
    if route[0] == "stream_k":
        launch_sk(a, a_scale, b, b_scale, out, a_format, b_format, pieces=route[1], per_program=route[2], presh=presh)
    else:
        launch_iw256(a, a_scale, b, b_scale, out, a_format, b_format, split_k=route[1], presh=presh)
    return True
