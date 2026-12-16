"""AMD TLX grouped GEMM for gfx950 -- 2x2 quadrant inter-wave pipeline.

Storage (both operands row-major with K, the contraction dim, innermost):
  A[i]: [M, K] row-major.
  B[i]: [N, K] row-major, handed to the kernel as a [K, N] .t() view
        (logically column-major [K, N]) -- the natural weight layout.

The B operand keeps the ``[outer=N, K]`` orientation such that B tiles
load coalesced along the contiguous K axis and the transpose the MFMA wants is
folded into the LDS read (``tlx.local_load(tlx.local_trans(smemB))``). Keeping K
innermost is what lets a plain masked K-tail loop handle a partial last K-tile,
so this kernel supports fully ragged M, N and K.

The 256x256 output tile is split into four 128x128 quadrants (2x2 subtiling
along M and N):
  * Each operand half-tile (a_top/a_bot, b_left/b_right) gets its own
    double-buffered LDS allocation so the four MFMAs stay independent.
  * Inter-wave software pipeline (8 warps): the hot loop is 2x-unrolled into 8
    (mfma + local_load + async refill) regions, each ``async_load_wait_group``
    hoisted a stage ahead via ``warp_pipeline_stage`` to keep loads overlapping
    the MFMAs.

Ragged handling (mask-free hot loop):
  * Invalid M and N rows are wrapped or clamped, so hot-loop reads stay in bounds.
    Garbage rows/cols are dropped by the masked C store.
  * The pipeline covers an even number of whole K-tiles (n_pipe). Any leftover
    (an odd whole tile and/or a partial final tile) is a cold masked tl.load
    tail. Small K (< 2 whole tiles) skips the pipeline entirely and runs only
    the tail.
"""

import os
import threading

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

# gfx950 has 8 XCDs
NUM_XCDS = 8
_ENV_LOCK = threading.Lock()
_MAX_BUFFER_BYTES = (1 << 31) - 2


def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _setup_env():
    """Disable post-RA scheduling only while this inter-wave kernel compiles."""
    previous = os.environ.get("TRITON_DISABLE_POST_MISCHED")
    os.environ.setdefault("TRITON_DISABLE_POST_MISCHED", "1")
    return previous


def _teardown_env(previous):
    if previous is None:
        os.environ.pop("TRITON_DISABLE_POST_MISCHED", None)
    else:
        os.environ["TRITON_DISABLE_POST_MISCHED"] = previous


@triton.jit
def chiplet_transform_chunked(pid, num_workgroups, num_xcds: tl.constexpr, chunk_size: tl.constexpr):
    """Permute program ids so adjacent-in-chunk pids land on the same XCD (L2 reuse)."""
    aligned = (num_workgroups // (num_xcds * chunk_size)) * (num_xcds * chunk_size)
    if pid >= aligned:
        return pid
    xcd = pid % num_xcds
    local_pid = pid // num_xcds
    return (local_pid // chunk_size) * num_xcds * chunk_size + xcd * chunk_size + (local_pid % chunk_size)


@triton.jit
def _grouped_gemm_tile(
    # tile identity within this GEMM's [num_m_tiles, num_n_tiles] grid
    pid_m,
    pid_n,
    # this GEMM's base pointers
    a_ptr,
    b_ptr,
    c_ptr,
    # this GEMM's sizes <M, N, K>
    gm,
    gn,
    gk,
    # this GEMM's strides <A row-stride, B N-stride, C row-stride>
    stride_am,
    stride_bn,
    stride_cm,
    # LDS double buffers (one per operand half-tile), allocated once by the scheduler
    smem_a_top,
    smem_a_bot,
    smem_b_left,
    smem_b_right,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    HAS_K_TAIL: tl.constexpr,
    INPUT_CONTIGUITY: tl.constexpr = 8,
    REBASE_INPUTS: tl.constexpr = True,
    WIDE_OUTPUT: tl.constexpr = True,
):
    """Compute one [BLOCK_SIZE_M, BLOCK_SIZE_N] output tile of ``A @ B`` as four
    128x128 quadrants and store it to C."""
    tl.static_assert(NUM_BUFFERS == 2, "the 2x2 quadrant inter-wave pipeline is double-buffered")

    stride_am = tl.multiple_of(stride_am, INPUT_CONTIGUITY)
    stride_bn = tl.multiple_of(stride_bn, INPUT_CONTIGUITY)
    pid_m = pid_m.to(tl.int32)
    pid_n = pid_n.to(tl.int32)
    HALF_M: tl.constexpr = BLOCK_SIZE_M // 2
    HALF_N: tl.constexpr = BLOCK_SIZE_N // 2

    if REBASE_INPUTS:
        # Rebase each operand tile with a scalar i64 product. Direct-to-LDS
        # lane offsets stay i32 and span at most one tile. Clamp invalid rows
        # to a valid row; masked stores discard their results.
        m_top = tl.where(pid_m * BLOCK_SIZE_M < gm, pid_m * BLOCK_SIZE_M, 0)
        n_left = tl.where(pid_n * BLOCK_SIZE_N < gn, pid_n * BLOCK_SIZE_N, 0)
        a_top_ptr = tl.multiple_of(a_ptr + m_top.to(tl.int64) * stride_am, INPUT_CONTIGUITY * 2)
        b_left_ptr = tl.multiple_of(b_ptr + n_left.to(tl.int64) * stride_bn, INPUT_CONTIGUITY * 2)
        offs_am_top = tl.minimum(tl.arange(0, HALF_M), (gm - m_top - 1).to(tl.int32))
        offs_am_bot = tl.minimum(HALF_M + tl.arange(0, HALF_M), gm - m_top - 1)
        offs_bn_left = tl.minimum(tl.arange(0, HALF_N), (gn - n_left - 1).to(tl.int32))
        offs_bn_right = tl.minimum(HALF_N + tl.arange(0, HALF_N), gn - n_left - 1)

    else:
        # A rows and B columns are wrapped so every hot-loop read stays in bounds and
        # keeps vectorized loads along K. Garbage from wrapped lanes is dropped by the
        # masked C store.
        offs_am_top = tl.multiple_of((pid_m * BLOCK_SIZE_M + tl.arange(0, HALF_M)) % gm, HALF_M)
        offs_am_bot = tl.multiple_of((pid_m * BLOCK_SIZE_M + HALF_M + tl.arange(0, HALF_M)) % gm, HALF_M)
        offs_bn_left = tl.multiple_of((pid_n * BLOCK_SIZE_N + tl.arange(0, HALF_N)) % gn, HALF_N)
        offs_bn_right = tl.multiple_of((pid_n * BLOCK_SIZE_N + HALF_N + tl.arange(0, HALF_N)) % gn, HALF_N)

        a_top_ptr = a_ptr
        b_left_ptr = b_ptr

    # K is the contiguous/innermost axis of both A and (col-major) B tiles.
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_SIZE_K), BLOCK_SIZE_K), BLOCK_SIZE_K)

    # These 2-D offsets stay i32. The host guards their byte span against
    # the buffer descriptor limit, including the running K position (ka).
    a_top_off = offs_am_top[:, None] * stride_am + offs_k[None, :]
    a_bot_off = offs_am_bot[:, None] * stride_am + offs_k[None, :]
    b_left_off = offs_bn_left[:, None] * stride_bn + offs_k[None, :]
    b_right_off = offs_bn_right[:, None] * stride_bn + offs_k[None, :]

    # Buffer 1 holds the K+1 tile. We derive it with a scalar (+ BLOCK_K) rather
    # than persisting four more 2-D offset tensors.
    kb1: tl.constexpr = BLOCK_SIZE_K

    ka = tl.zeros([], dtype=tl.int32)  # K position of buffer 0's in-flight tile

    acc_tl = tl.zeros((HALF_M, HALF_N), dtype=tl.float32)
    acc_bl = tl.zeros((HALF_M, HALF_N), dtype=tl.float32)
    acc_tr = tl.zeros((HALF_M, HALF_N), dtype=tl.float32)
    acc_br = tl.zeros((HALF_M, HALF_N), dtype=tl.float32)

    # The pipeline consumes K in pairs of BLOCK_K tiles, so it covers only an EVEN
    # number of whole K-tiles: n_pipe. Any leftover (odd whole tile and/or a
    # partial final tile) is handled by the masked scalar tail below.
    n_full = gk // BLOCK_SIZE_K
    n_pipe = (n_full // 2) * 2

    if n_full >= 2:
        # Prologue: prefetch K-steps 0,1 into buffers 0,1 (8 commits)
        tlx.buffer_load_to_local(smem_b_left[0], b_left_ptr, b_left_off + ka, contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(smem_a_top[0], a_top_ptr, a_top_off + ka, contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(smem_a_bot[0], a_top_ptr, a_bot_off + ka, contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(smem_b_right[0], b_left_ptr, b_right_off + ka, contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()

        tlx.buffer_load_to_local(smem_b_left[1], b_left_ptr, b_left_off + (ka + kb1), contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(smem_a_top[1], a_top_ptr, a_top_off + (ka + kb1), contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(smem_a_bot[1], a_top_ptr, a_bot_off + (ka + kb1), contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()
        tlx.buffer_load_to_local(smem_b_right[1], b_left_ptr, b_right_off + (ka + kb1), contiguity=INPUT_CONTIGUITY)
        tlx.async_load_commit_group()

        ka += BLOCK_SIZE_K * 2

        tlx.async_load_wait_group(6)
        b_left = tlx.local_load(tlx.local_trans(smem_b_left[0]), relaxed=True)
        a_top = tlx.local_load(smem_a_top[0], relaxed=True)

        # Main loop (2x unrolled): 8 (mfma + local_load + async refill) regions
        for k in tl.range(0, n_pipe - 2, 2, num_stages=1):
            # sub-iter 0 (buffer 0, K = ka)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tl = tl.dot(a_top, b_left, acc_tl, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(smem_a_bot[0], relaxed=True)
                tlx.buffer_load_to_local(smem_b_left[0], b_left_ptr, b_left_off + ka, contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_bl = tl.dot(a_bot, b_left, acc_bl, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_right = tlx.local_load(tlx.local_trans(smem_b_right[0]), relaxed=True)
                tlx.buffer_load_to_local(smem_a_top[0], a_top_ptr, a_top_off + ka, contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tr = tl.dot(a_top, b_right, acc_tr, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_left = tlx.local_load(tlx.local_trans(smem_b_left[1]), relaxed=True)
                tlx.buffer_load_to_local(smem_a_bot[0], a_top_ptr, a_bot_off + ka, contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_br = tl.dot(a_bot, b_right, acc_br, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_top = tlx.local_load(smem_a_top[1], relaxed=True)
                tlx.buffer_load_to_local(smem_b_right[0], b_left_ptr, b_right_off + ka, contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            # sub-iter 1 (buffer 1, K = ka + BLOCK_K)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tl = tl.dot(a_top, b_left, acc_tl, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(smem_a_bot[1], relaxed=True)
                tlx.buffer_load_to_local(smem_b_left[1], b_left_ptr, b_left_off + (ka + kb1),
                                         contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_bl = tl.dot(a_bot, b_left, acc_bl, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_right = tlx.local_load(tlx.local_trans(smem_b_right[1]), relaxed=True)
                tlx.buffer_load_to_local(smem_a_top[1], a_top_ptr, a_top_off + (ka + kb1), contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tr = tl.dot(a_top, b_right, acc_tr, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_left = tlx.local_load(tlx.local_trans(smem_b_left[0]), relaxed=True)
                tlx.buffer_load_to_local(smem_a_bot[1], a_top_ptr, a_bot_off + (ka + kb1), contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()

            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_br = tl.dot(a_bot, b_right, acc_br, allow_tf32=False)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_top = tlx.local_load(smem_a_top[0], relaxed=True)
                tlx.buffer_load_to_local(smem_b_right[1], b_left_ptr, b_right_off + (ka + kb1),
                                         contiguity=INPUT_CONTIGUITY)
                tlx.async_load_commit_group()
                ka += BLOCK_SIZE_K * 2

        # Epilogue: last 2 pipelined K-steps, drain LDS loads
        # iter n_pipe-2 (buffer 0)
        acc_tl = tl.dot(a_top, b_left, acc_tl, allow_tf32=False)
        tlx.async_load_wait_group(5)
        l_idx: tl.constexpr = 0  # (n_pipe - 2) % 2, always 0 since n_pipe is even
        a_bot = tlx.local_load(tlx.local_view(smem_a_bot, l_idx), relaxed=True)

        acc_bl = tl.dot(a_bot, b_left, acc_bl, allow_tf32=False)
        tlx.async_load_wait_group(4)
        b_right = tlx.local_load(tlx.local_trans(tlx.local_view(smem_b_right, l_idx)), relaxed=True)

        acc_tr = tl.dot(a_top, b_right, acc_tr, allow_tf32=False)
        tlx.async_load_wait_group(3)
        g_idx: tl.constexpr = 1  # 1 - l_idx
        b_left = tlx.local_load(tlx.local_trans(tlx.local_view(smem_b_left, g_idx)), relaxed=True)

        acc_br = tl.dot(a_bot, b_right, acc_br, allow_tf32=False)
        tlx.async_load_wait_group(2)
        a_top = tlx.local_load(tlx.local_view(smem_a_top, g_idx), relaxed=True)

        # iter n_pipe-1 (buffer 1): finish all four mfmas before the tail/store.
        acc_tl = tl.dot(a_top, b_left, acc_tl, allow_tf32=False)
        tlx.async_load_wait_group(1)
        a_bot = tlx.local_load(tlx.local_view(smem_a_bot, g_idx), relaxed=True)

        acc_bl = tl.dot(a_bot, b_left, acc_bl, allow_tf32=False)
        tlx.async_load_wait_group(0)
        b_right = tlx.local_load(tlx.local_trans(tlx.local_view(smem_b_right, g_idx)), relaxed=True)

        acc_tr = tl.dot(a_top, b_right, acc_tr, allow_tf32=False)
        acc_br = tl.dot(a_bot, b_right, acc_br, allow_tf32=False)

    # Masked scalar tail: whole K-tiles past the pipelined region (an odd
    # leftover tile when n_full is odd) plus a partial final tile (gk % BLOCK_K).
    # Uses the same clamped M/N offsets, only K is masked. Runs 0-2 iterations
    # (and covers the whole GEMM when small K skipped the pipeline).
    #
    # Compiled out entirely when the host can prove no group needs it, which
    # reduces register pressure.
    if HAS_K_TAIL:
        for kk in tl.range(n_pipe * BLOCK_SIZE_K, gk, BLOCK_SIZE_K, num_stages=1):
            k_mask = offs_k < gk - kk
            a_top_t = tl.load(a_top_ptr + a_top_off + kk, mask=k_mask[None, :], other=0.0)
            a_bot_t = tl.load(a_top_ptr + a_bot_off + kk, mask=k_mask[None, :], other=0.0)
            b_left_t = tl.load(b_left_ptr + b_left_off + kk, mask=k_mask[None, :], other=0.0)
            b_right_t = tl.load(b_left_ptr + b_right_off + kk, mask=k_mask[None, :], other=0.0)
            b_left_t = tl.trans(b_left_t)
            b_right_t = tl.trans(b_right_t)
            acc_tl = tl.dot(a_top_t, b_left_t, acc_tl, allow_tf32=False)
            acc_bl = tl.dot(a_bot_t, b_left_t, acc_bl, allow_tf32=False)
            acc_tr = tl.dot(a_top_t, b_right_t, acc_tr, allow_tf32=False)
            acc_br = tl.dot(a_bot_t, b_right_t, acc_br, allow_tf32=False)

    # Store the four quadrants, mask out OOB rows and columns
    offs_cm_top = (pid_m * BLOCK_SIZE_M + tl.arange(0, HALF_M)).to(tl.int64 if WIDE_OUTPUT else tl.int32)
    offs_cm_bot = offs_cm_top + HALF_M
    offs_cn_left = pid_n * BLOCK_SIZE_N + tl.arange(0, HALF_N)
    offs_cn_right = offs_cn_left + HALF_N

    c_tl = acc_tl.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_cm_top[:, None] * stride_cm + offs_cn_left[None, :],
        c_tl,
        mask=(offs_cm_top[:, None] < gm) & (offs_cn_left[None, :] < gn),
    )
    c_bl = acc_bl.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_cm_bot[:, None] * stride_cm + offs_cn_left[None, :],
        c_bl,
        mask=(offs_cm_bot[:, None] < gm) & (offs_cn_left[None, :] < gn),
    )
    c_tr = acc_tr.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_cm_top[:, None] * stride_cm + offs_cn_right[None, :],
        c_tr,
        mask=(offs_cm_top[:, None] < gm) & (offs_cn_right[None, :] < gn),
    )
    c_br = acc_br.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_cm_bot[:, None] * stride_cm + offs_cn_right[None, :],
        c_br,
        mask=(offs_cm_bot[:, None] < gm) & (offs_cn_right[None, :] < gn),
    )


@triton.jit
def _grouped_gemm_tile_generic(
    pid_m,
    pid_n,
    tile_idx,
    a_ptr,
    b_ptr,
    c_ptr,
    gm,
    gn,
    gk,
    stride_am,
    stride_bn,
    stride_cm,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    HAS_K_TAIL: tl.constexpr,
    INPUT_CONTIGUITY: tl.constexpr = 1,
    A_CACHE: tl.constexpr = "",
    B_CACHE: tl.constexpr = "",
    ROTATE_K: tl.constexpr = 0,
):
    """One [BLOCK_SIZE_M, BLOCK_SIZE_N] output tile, compiler-pipelined.

    Tile-shape generic, unlike the 2x2 quadrant path which is pinned to
    256x256/BK=64. Small-M problems (MoE-style) do not have enough 256x256 tiles
    to fill 256 CUs, so they need a tile that actually fits them. This is that
    path. B is read through its column-major [K, N] view, so K is contiguous on
    axis 0, the dot consumes it with no transpose, and the K-tail is a plain
    axis-0 mask.
    """
    pid_m = pid_m.to(tl.int32)
    pid_n = pid_n.to(tl.int32)
    # Widen row indices before stride multiplication, including the K-tail reloads.
    offs_am = ((pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % gm).to(tl.int64)
    offs_bn = ((pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % gn).to(tl.int64)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_SIZE_K), BLOCK_SIZE_K), BLOCK_SIZE_K)

    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] + offs_bn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    n_full = gk // BLOCK_SIZE_K
    if ROTATE_K:
        # Start each tile at a different K step so concurrent tiles, whose
        # streams sit a power-of-two number of rows apart, do not hit the same
        # L2/HBM channels at the same time. The seed is the global tile index,
        # so tiles at the same position in different groups (often the only
        # tile of their group in the streaming config) also start apart.
        n_rot = tl.maximum(n_full, 1)
        rot = (((tile_idx % n_rot) * ROTATE_K) % n_rot).to(tl.int32)
        for i in tl.range(0, n_full, num_stages=NUM_STAGES):
            kk = i + rot
            kk = tl.where(kk >= n_full, kk - n_full, kk) * BLOCK_SIZE_K
            a = tl.load(a_ptrs + kk, cache_modifier=A_CACHE)
            b = tl.load(b_ptrs + kk, cache_modifier=B_CACHE)
            acc = tl.dot(a, b, acc, allow_tf32=False)
    else:
        for _ in tl.range(0, n_full, num_stages=NUM_STAGES):
            a = tl.load(a_ptrs, cache_modifier=A_CACHE)
            b = tl.load(b_ptrs, cache_modifier=B_CACHE)
            acc = tl.dot(a, b, acc, allow_tf32=False)
            a_ptrs += BLOCK_SIZE_K
            b_ptrs += BLOCK_SIZE_K

    # Partial last K-tile. Offsets are rematerialized rather than reusing the
    # loop-carried pointers, to keep them out of the pipelined loop's live set.
    if HAS_K_TAIL and n_full * BLOCK_SIZE_K < gk:
        k_start = n_full * BLOCK_SIZE_K
        k_mask = offs_k < gk - k_start
        a_t = tl.load(a_ptr + offs_am[:, None] * stride_am + (k_start + offs_k[None, :]), mask=k_mask[None, :],
                      other=0.0)
        b_t = tl.load(b_ptr + (k_start + offs_k[:, None]) + offs_bn[None, :] * stride_bn, mask=k_mask[:, None],
                      other=0.0)
        acc = tl.dot(a_t, b_t, acc, allow_tf32=False)

    offs_cm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)).to(tl.int64)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c = acc.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_cm[:, None] * stride_cm + offs_cn[None, :],
        c,
        mask=(offs_cm[:, None] < gm) & (offs_cn[None, :] < gn),
    )


@triton.jit
def grouped_gemm_kernel(
    # device tensor of matrices pointers
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    # device tensor of gemm sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <M, N, K> of each gemm
    group_gemm_sizes,
    # device tensor of leading dimension sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <lda, ldb, ldc> of each gemm
    g_lds,
    # number of gemms
    group_size,
    # number of virtual SM
    NUM_SM: tl.constexpr,
    # tile sizes
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    # how many tiles along M to group by
    GROUP_SIZE_M: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    XCD_CHUNK: tl.constexpr,
    NUM_BUFFERS: tl.constexpr,
    # 0 = 2x2 quadrant inter-wave pipeline (pinned 256x256/BK=64, for large tiles)
    # 1 = tile-shape-generic compiler-pipelined path (for small-M problems)
    TILE_MODE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    # False when the host can prove gk is exactly covered by the pipelined
    # region for every group, letting the masked K-tail be compiled out.
    HAS_K_TAIL: tl.constexpr,
    INPUT_CONTIGUITY: tl.constexpr = 8,
    WIDE_SCHEDULER: tl.constexpr = False,
    OUTPUT_CONTIGUITY: tl.constexpr = 1,
    K_CONTIGUITY: tl.constexpr = 1,
    A_CACHE: tl.constexpr = "",
    B_CACHE: tl.constexpr = "",
    ROTATE_K: tl.constexpr = 0,
    REBASE_INPUTS: tl.constexpr = True,
    WIDE_OUTPUT: tl.constexpr = True,
):
    """Persistent, XCD-grouped scheduler over the whole group of GEMMs.
    The per-tile compute is selected by TILE_MODE."""
    pid = tl.program_id(0)

    # Program id after L2 remapping
    pid = chiplet_transform_chunked(pid, NUM_SM, NUM_XCDS, XCD_CHUNK)

    if TILE_MODE == 0:
        HALF_M: tl.constexpr = BLOCK_SIZE_M // 2
        HALF_N: tl.constexpr = BLOCK_SIZE_N // 2

        # Swizzled (row/col-permuted) LDS layout pinned to kill bank conflicts.
        # All four half-tiles are [128, 64].
        tl.static_assert(
            HALF_M == 128 and HALF_N == 128 and BLOCK_SIZE_K == 64,
            "pinned swizzle bases are hardcoded for [128, 64] half-tiles",
        )
        smem_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
            [(512, 16)],
            [
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 8],
                [0, 16],
                [0, 32],
                [16, 0],
                [32, 0],
                [64, 0],
                [1, 0],
                [2, 0],
                [4, 0],
                [8, 0],
            ],
            [HALF_M, BLOCK_SIZE_K],
        )

        # Four double-buffered LDS allocations, one per operand half-tile, reused for
        # every tile this program computes. Both A and B halves are [outer, K]
        smem_a_top = tlx.local_alloc((HALF_M, BLOCK_SIZE_K), tl.float16, NUM_BUFFERS, layout=smem_layout)
        smem_a_bot = tlx.local_alloc((HALF_M, BLOCK_SIZE_K), tl.float16, NUM_BUFFERS, layout=smem_layout)
        smem_b_left = tlx.local_alloc((HALF_N, BLOCK_SIZE_K), tl.float16, NUM_BUFFERS, layout=smem_layout)
        smem_b_right = tlx.local_alloc((HALF_N, BLOCK_SIZE_K), tl.float16, NUM_BUFFERS, layout=smem_layout)

    # Which global output tile we are computing
    tile_idx = pid.to(tl.int64) if WIDE_SCHEDULER else pid

    # The global tile id for where the current group begins
    last_problem_end = tl.full((), 0, tl.int64 if WIDE_SCHEDULER else tl.int32)

    for g in range(group_size):
        size_index = g.to(tl.int64) * 3
        # Load base pointers. Use assume_uniform to hint to the compiler that the pointers
        # are warp-uniform and can just be broadcasted from the first lane.
        a_ptr = tl.multiple_of(tlx.assume_uniform(tl.load(group_a_ptrs + g).to(tl.pointer_type(tl.float16))),
                               INPUT_CONTIGUITY * 2)
        b_ptr = tl.multiple_of(tlx.assume_uniform(tl.load(group_b_ptrs + g).to(tl.pointer_type(tl.float16))),
                               INPUT_CONTIGUITY * 2)
        # C buffers are allocated by _make_grouped_gemm_args (torch allocations are >= 256 B aligned).
        c_ptr = tl.multiple_of(tlx.assume_uniform(tl.load(group_c_ptrs + g).to(tl.pointer_type(tl.float16))), 16)

        # Load gemm sizes
        gm = tl.load(group_gemm_sizes + size_index)
        gn = tl.load(group_gemm_sizes + size_index + 1)
        gk = tl.load(group_gemm_sizes + size_index + 2)
        # Host-proven divisibility: lets the K-tail mask and the C store mask
        # keep their vector width (otherwise both scalarize to 2-byte accesses).
        gn = tl.multiple_of(gn, OUTPUT_CONTIGUITY)
        gk = tl.multiple_of(gk, K_CONTIGUITY)

        # Load strides
        stride_am = tl.load(g_lds + size_index)  # A row stride
        stride_bn = tl.load(g_lds + size_index + 1)  # B N-stride
        stride_cm = tl.load(g_lds + size_index + 2)  # C row stride
        stride_am = tl.multiple_of(stride_am, INPUT_CONTIGUITY)
        stride_bn = tl.multiple_of(stride_bn, INPUT_CONTIGUITY)
        stride_cm = tl.multiple_of(stride_cm, OUTPUT_CONTIGUITY)

        # How many tiles are necessary to compute this specific gemm
        num_m_tiles = gm // BLOCK_SIZE_M + (gm % BLOCK_SIZE_M != 0)
        num_n_tiles = gn // BLOCK_SIZE_N + (gn % BLOCK_SIZE_N != 0)
        if WIDE_SCHEDULER:
            num_m_tiles = num_m_tiles.to(tl.int64)
            num_n_tiles = num_n_tiles.to(tl.int64)
        num_tiles = num_m_tiles * num_n_tiles

        # This program owns the tiles where tile_idx lies within this group's
        # tiles in the range [last_problem_end, +num_tiles)
        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            # GROUP_SIZE_M swizzle within this group's tile grid
            local = tile_idx - last_problem_end
            num_pid_in_group = GROUP_SIZE_M * num_n_tiles
            group_id = local // num_pid_in_group
            first_pid_m = group_id * GROUP_SIZE_M
            group_size_m = min(num_m_tiles - first_pid_m, GROUP_SIZE_M)
            pid_m = first_pid_m + ((local % num_pid_in_group) % group_size_m)
            pid_n = (local % num_pid_in_group) // group_size_m

            # Compute this (pid_m, pid_n) output tile. Scheduler-agnostic logic.
            if TILE_MODE == 0:
                _grouped_gemm_tile(
                    pid_m,
                    pid_n,
                    a_ptr,
                    b_ptr,
                    c_ptr,
                    gm,
                    gn,
                    gk,
                    stride_am,
                    stride_bn,
                    stride_cm,
                    smem_a_top,
                    smem_a_bot,
                    smem_b_left,
                    smem_b_right,
                    BLOCK_SIZE_M=BLOCK_SIZE_M,
                    BLOCK_SIZE_N=BLOCK_SIZE_N,
                    BLOCK_SIZE_K=BLOCK_SIZE_K,
                    NUM_BUFFERS=NUM_BUFFERS,
                    HAS_K_TAIL=HAS_K_TAIL,
                    INPUT_CONTIGUITY=INPUT_CONTIGUITY,
                    REBASE_INPUTS=REBASE_INPUTS,
                    WIDE_OUTPUT=WIDE_OUTPUT,
                )
            else:
                _grouped_gemm_tile_generic(
                    pid_m,
                    pid_n,
                    tile_idx,
                    a_ptr,
                    b_ptr,
                    c_ptr,
                    gm,
                    gn,
                    gk,
                    stride_am,
                    stride_bn,
                    stride_cm,
                    BLOCK_SIZE_M=BLOCK_SIZE_M,
                    BLOCK_SIZE_N=BLOCK_SIZE_N,
                    BLOCK_SIZE_K=BLOCK_SIZE_K,
                    NUM_STAGES=NUM_STAGES,
                    HAS_K_TAIL=HAS_K_TAIL,
                    INPUT_CONTIGUITY=INPUT_CONTIGUITY,
                    A_CACHE=A_CACHE,
                    B_CACHE=B_CACHE,
                    ROTATE_K=ROTATE_K,
                )

            # Program p owns tiles p, p+NUM_SM, p+2*NUM_SM, and so on
            tile_idx += NUM_SM

        last_problem_end = last_problem_end + num_tiles


# Tuned config for the large-tile quadrant path (TILE_MODE 0).
_CONFIG = {
    "BLOCK_SIZE_M": 256,
    "BLOCK_SIZE_N": 256,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 4,
    "NUM_BUFFERS": 2,
    "XCD_CHUNK": 16,
    "num_warps": 8,
    "TILE_MODE": 0,
    "NUM_STAGES": 1,
}


def _cdiv(a, b):
    return -(-a // b)


def _n_tiles(shapes, bm, bn):
    return sum(_cdiv(M, bm) * _cdiv(N, bn) for (M, N, K) in shapes)


def _needs_k_tail(shapes, cfg):
    """Does any group have K the pipelined region cannot cover exactly?

    Quadrant path consumes K two BLOCK_K tiles at a time, so it covers only an
    even number of whole tiles. The generic path covers every whole tile.
    """
    bk = cfg["BLOCK_SIZE_K"]
    if cfg["TILE_MODE"] == 0:
        return any(K % (2 * bk) for _, _, K in shapes)
    for _, _, K in shapes:
        if K > (K // bk) * bk:
            return True
    return False


# Saturated per-tile throughput in TFLOP/s, measured on 16x4096^3 at a fixed
# 1104 MHz deterministic clock. That shape puts 4096 equal-sized tiles on 256
# CUs, so machine utilization and padding efficiency are both exactly 1.0 and
# the number isolates how fast the tile itself runs. Values are (rate, BLOCK_K,
# num_warps, NUM_STAGES) with the best (BLOCK_K, warps, stages) for that tile.
_QUAD_RATE = 782.7
_GENERIC_RATES = {
    (256, 256): (683.5, 32, 8, 3),
    (128, 256): (567.9, 32, 8, 3),
    (256, 128): (559.6, 64, 8, 3),
    (128, 128): (542.9, 64, 8, 3),
    (128, 64): (441.2, 128, 8, 3),
    (64, 128): (426.5, 128, 8, 3),
    (64, 64): (347.7, 128, 8, 3),
}


def _tile_score(shapes, bm, bn, rate, nsm):
    """Predicted delivered throughput for tiling `shapes` as bm x bn tiles.

    Three independent factors, each measurable:
      rate  -- how fast one tile runs when the machine is saturated.
      util  -- fraction of CUs doing work. A partial final wave leaves CUs idle,
               which is what cripples 256x256 on small-M MoE shapes.
      pad   -- useful FLOPs / computed FLOPs. Rounding M up to bm and N up to bn
               is real MFMA work that is then masked away by the C store.
    """
    tiles = sum(_cdiv(M, bm) * _cdiv(N, bn) for (M, N, _) in shapes)
    if tiles == 0:
        return 0.0
    util = tiles / (_cdiv(tiles, nsm) * nsm)
    useful = sum(M * N * K for (M, N, K) in shapes)
    padded = sum(_cdiv(M, bm) * bm * _cdiv(N, bn) * bn * K for (M, N, K) in shapes)
    return rate * util * (useful / padded)


def _quadrant_input_span_fits(rows, k, row_stride):
    # Direct-to-LDS needs aligned dwords and uses a descriptor capped at
    # INT32_MAX - 1 bytes. A rebased tile reads at most 256 rows.
    span_bytes = ((min(256, rows) - 1) * row_stride + k) * 2
    return row_stride % 2 == 0 and span_bytes <= _MAX_BUFFER_BYTES


def _pick_config(shapes, device, *, allow_quadrant=True):
    """Choose a launch config from the group's shapes.

    The quadrant path is by far the fastest per-tile engine (782.7 vs 683.5
    TFLOP/s for the best generic tile) but it only exists at 256x256. On small-M
    MoE shapes that tile is too coarse in two ways. It leaves most CUs idle, and
    it rounds every M up to 256. Score both engines on the same footing and take
    the winner.
    """
    nsm = _num_sms(device)

    generic = {"GROUP_SIZE_M": 8, "NUM_BUFFERS": 2, "XCD_CHUNK": 16, "TILE_MODE": 1}
    max_m = max(M for M, _, _ in shapes)
    max_n = max(N for _, N, _ in shapes)
    min_k = min(K for _, _, K in shapes)
    max_k = max(K for _, _, K in shapes)

    # Latency regime: every tile fits in one wave even at 32x32 and K is
    # short, so the call is a handful of dependent memory round trips
    # (~1 us each to HBM, MB-cache_model) rather than MFMA work. The smallest
    # MFMA-friendly tile with a 2-stage BK=64 pipeline finishes at the launch
    # floor; 64x64/BK=128/8 warps spends most of its time in prologue/tail.
    if max_k <= 256 and _n_tiles(shapes, 32, 32) <= nsm:
        return {**generic, "BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "num_warps": 4, "NUM_STAGES": 2}

    # Streaming regime (decode-style MoE): one operand fits a single 16/32-row
    # tile, so the other operand is read from HBM exactly once and the call is
    # HBM-bound. Use the thinnest tile that covers the short side (no padded
    # MFMA rows, minimal duplicate loads), a deep BK so each CU keeps many
    # bytes in flight (one wave sustains only ~11-12 B/clk from HBM), and
    # non-temporal loads for the streamed operand (+9.5-16% HBM read BW,
    # MB-buffer nt), with the K loop rotated per tile (ROTATE_K). Only when
    # every K has room for a 256-wide K step.
    if min_k >= 512 and min(max_m, max_n) <= 32:
        short = 16 if min(max_m, max_n) <= 16 else 32
        cfg = {**generic, "BLOCK_SIZE_K": 256, "num_warps": 4, "NUM_STAGES": 3, "ROTATE_K": 1}
        if max_m <= max_n:
            return {**cfg, "BLOCK_SIZE_M": short, "BLOCK_SIZE_N": 64, "B_CACHE": ".cg"}
        return {**cfg, "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": short, "A_CACHE": ".cg"}

    def entry(bm, bn, rate, cfg):
        tiles = sum(_cdiv(M, bm) * _cdiv(N, bn) for (M, N, _) in shapes)
        util = tiles / (_cdiv(tiles, nsm) * nsm) if tiles else 0.0
        return (_tile_score(shapes, bm, bn, rate, nsm), bm * bn / (bm + bn), util, cfg)

    # XCD_CHUNK sets how many consecutive tiles land on one chiplet. When there
    # are many tiles per CU a long chunk keeps an A/B panel resident in that
    # XCD's L2 across several tiles. When there is barely one wave, a long chunk
    # just unbalances the chiplets while a short one spreads the work.
    quad = dict(_CONFIG)
    quad_tiles = sum(_cdiv(M, 256) * _cdiv(N, 256) for (M, N, _) in shapes)
    quad["XCD_CHUNK"] = 32 if quad_tiles >= 2 * nsm else 8
    quad_safe = all(_quadrant_input_span_fits(M, K, K) and _quadrant_input_span_fits(N, K, K) for M, N, K in shapes)
    cands = [entry(256, 256, _QUAD_RATE, quad)] if allow_quadrant and quad_safe else []
    for (bm, bn), (rate, bk, warps, stages) in _GENERIC_RATES.items():
        cands.append(
            entry(
                bm,
                bn,
                rate,
                {
                    "BLOCK_SIZE_M": bm,
                    "BLOCK_SIZE_N": bn,
                    "BLOCK_SIZE_K": bk,
                    "GROUP_SIZE_M": 8,
                    "NUM_BUFFERS": 2,
                    "XCD_CHUNK": 16,
                    "num_warps": warps,
                    "TILE_MODE": 1,
                    "NUM_STAGES": stages,
                },
            ))

    # c[0] = predicted throughput
    # c[1] = arithmetic intensity
    # c[2] = machine utilization
    # c[3] = the config dict
    # The score model carries roughly +-10% error, so keep any candidates within
    # 10% of the top score as selected candidates. Then break the "tie" using:
    #   1. arithmetic intensity bm*bn/(bm+bn): least data moved per FLOP, so the
    #      most headroom against whatever the model is not capturing.
    #   2. machine utilization -- the score charges padding waste and idle CUs
    #      equally, but a padded lane at least keeps its CU busy. 128x256 and
    #      256x128 have identical intensity and score on A_deepK, but the latter
    #      fills every CU and measures 3.7% faster.
    top = max(c[0] for c in cands)
    return max((c for c in cands if c[0] >= 0.9 * top), key=lambda c: (c[1], c[2]))[3]


def _make_grouped_gemm_args(group_A, group_B, config=None):
    """Construct every device tensor the kernel needs (pointer / size / stride
    arrays and output buffers). This is the host-side setup. _bench keeps it out
    of the timed region.

    group_A[i]: fp16 [M_i, K_i] row-major (K contiguous).
    group_B[i]: fp16 [K_i, N_i] column-major (K contiguous) == [N_i, K_i].t().
    """
    device = group_A[0].device
    shapes = [(A.shape[0], B.shape[1], A.shape[1]) for A, B in zip(group_A, group_B)]
    cfg = _pick_config(shapes, device)
    if config:
        cfg.update(config)
    input_contiguity = next(width for width in (8, 4, 2, 1) if all(
        A.stride(0) % width == 0 and B.stride(1) % width == 0 and A.data_ptr() % (width * 2) == 0 and B.data_ptr() %
        (width * 2) == 0 for A, B in zip(group_A, group_B)))
    if cfg["TILE_MODE"] == 0 and (input_contiguity < 2 or not all(
            _quadrant_input_span_fits(A.shape[0], A.shape[1], A.stride(0))
            and _quadrant_input_span_fits(B.shape[1], B.shape[0], B.stride(1)) for A, B in zip(group_A, group_B))):
        cfg = _pick_config(shapes, device, allow_quadrant=False)
    if cfg["TILE_MODE"] == 0 and input_contiguity == 4:
        # The quadrant path's direct-to-LDS loads only exist at 4 and 16 bytes.
        input_contiguity = 2
    cfg["INPUT_CONTIGUITY"] = input_contiguity
    cfg["OUTPUT_CONTIGUITY"] = next(w for w in (8, 4, 2, 1) if all(N % w == 0 for _, N, _ in shapes))
    cfg["K_CONTIGUITY"] = next(w for w in (8, 4, 2, 1) if all(K % w == 0 for _, _, K in shapes))
    cfg["REBASE_INPUTS"] = any(
        ((A.shape[0] - 1) * A.stride(0) + A.shape[1]) *
        2 > _MAX_BUFFER_BYTES or ((B.shape[1] - 1) * B.stride(1) + B.shape[0]) * 2 > _MAX_BUFFER_BYTES
        for A, B in zip(group_A, group_B))
    cfg["WIDE_OUTPUT"] = any(M * N * 2 > _MAX_BUFFER_BYTES for M, N, _ in shapes)
    if not config or "HAS_K_TAIL" not in config:
        cfg["HAS_K_TAIL"] = _needs_k_tail(shapes, cfg)

    # The final persistent step may overshoot the last tile by NUM_SM - 1.
    cfg["WIDE_SCHEDULER"] = _n_tiles(shapes, cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"]) + _num_sms(device) >= 1 << 31
    G = len(group_A)
    assert len(group_B) == G, "group_A / group_B length mismatch"

    A_addrs, B_addrs, C_addrs = [], [], []
    g_sizes, g_lds = [], []
    group_C = []
    for A, B in zip(group_A, group_B):
        M, K = A.shape
        Kb, N = B.shape
        assert K == Kb, f"K mismatch: A has K={K}, B has K={Kb}"
        assert B.stride(0) == 1, "B must be column-major [K, N] (K contiguous, stride(0)==1)"
        C = torch.empty((M, N), device=device, dtype=A.dtype)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        # lda = A row stride (K); ldb = B N-stride (== K for col-major); ldc = C row stride (N)
        g_lds += [A.stride(0), B.stride(1), C.stride(0)]

    d_a_ptrs = torch.tensor(A_addrs, dtype=torch.int64, device=device)
    d_b_ptrs = torch.tensor(B_addrs, dtype=torch.int64, device=device)
    d_c_ptrs = torch.tensor(C_addrs, dtype=torch.int64, device=device)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=device)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=device)

    return d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, G, cfg, group_C


def _perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, G, cfg):
    """Forward already-constructed tensors straight to the kernel (no host-side
    setup), so it can be timed on its own."""
    device = d_a_ptrs.device
    NUM_SM = _num_sms(device)
    with _ENV_LOCK:
        previous_env = _setup_env()
        try:
            with torch.cuda.device(device):
                grouped_gemm_kernel[(NUM_SM, )](
                    d_a_ptrs,
                    d_b_ptrs,
                    d_c_ptrs,
                    d_g_sizes,
                    d_g_lds,
                    G,
                    NUM_SM=NUM_SM,
                    BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
                    BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
                    BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
                    GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
                    NUM_XCDS=NUM_XCDS,
                    XCD_CHUNK=cfg["XCD_CHUNK"],
                    NUM_BUFFERS=cfg["NUM_BUFFERS"],
                    TILE_MODE=cfg["TILE_MODE"],
                    NUM_STAGES=cfg["NUM_STAGES"],
                    HAS_K_TAIL=cfg["HAS_K_TAIL"],
                    INPUT_CONTIGUITY=cfg.get("INPUT_CONTIGUITY", 8),
                    WIDE_SCHEDULER=cfg.get("WIDE_SCHEDULER", False),
                    REBASE_INPUTS=cfg.get("REBASE_INPUTS", True),
                    WIDE_OUTPUT=cfg.get("WIDE_OUTPUT", True),
                    OUTPUT_CONTIGUITY=cfg.get("OUTPUT_CONTIGUITY", 1),
                    K_CONTIGUITY=cfg.get("K_CONTIGUITY", 1),
                    A_CACHE=cfg.get("A_CACHE", ""),
                    B_CACHE=cfg.get("B_CACHE", ""),
                    ROTATE_K=cfg.get("ROTATE_K", 0),
                    num_warps=cfg["num_warps"],
                    num_stages=1,
                    matrix_instr_nonkdim=16,
                )
        finally:
            _teardown_env(previous_env)


def grouped_gemm(group_a, group_b):
    """Run a ragged group of FP16 matrix multiplications on gfx950."""
    args = _make_grouped_gemm_args(group_a, group_b)
    d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size, cfg, outputs = args
    _perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size, cfg)
    return outputs


__all__ = ["grouped_gemm"]
