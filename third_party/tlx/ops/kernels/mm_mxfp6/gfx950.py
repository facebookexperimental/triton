"""MXFP6 GEMM backend for gfx950 (CDNA4): ``a @ b.T`` as BF16.

``a_format`` and ``b_format`` independently select E2M3 or E3M2.
Both operands are dense-packed uint8 (groups of
16 codes per 12 bytes, K padded to the unpacked width; shapes count
logical values in multiples of 16). Shapes with M a multiple of 256,
N a multiple of 128 and at least two K tiles per split use the
LDS-pipelined interwave kernels (256x256 or 256x128 tiles); other shapes use the register-staged native kernel,
whose launch config ``space`` selects ("heuristic" single config,
"full" autotuned). Scales are "natural" ([rows, K // 32]), "mn_major"
([K // 32, rows]) or "cublas_blocked" (128x4 atoms, rows padded to 128);
every kernel reads each layout in place. The interwave kernels read
mn_major A scales, and the 256x256 kernels' B scales, with transposing
LDS reads, and copy cuBLAS-blocked atoms whole into an LDS image that
the natural scale reads address unchanged.

Registered in ``tlx.ops`` for gfx950: the native scaled-MFMA path
produces correct numerics for K=128 tiles, so MI350 callers dispatch
here through the catalog instead of getting ``UnsupportedOp``.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from ... import _mfma_preshuffled_b_chunk
from ..._catalog import InvalidInput
from . import gfx950_short_m


@triton.jit
def _fp6_codes_from_bytes(b0, b1, b2):
    v0 = b0 & 63
    v1 = ((b0 >> 6) & 3) | ((b1 & 15) << 2)
    v2 = ((b1 >> 4) & 15) | ((b2 & 3) << 4)
    v3 = (b2 >> 2) & 63
    return v0, v1, v2, v3


@triton.jit
def _load_tile(a_bptrs, b_bptrs, as_ptrs, bs_ptrs, valid_m, valid_n, K, k_offset, BLOCK_SIZE_K: tl.constexpr):
    valid_k = k_offset + tl.arange(0, BLOCK_SIZE_K) < K
    valid_sk = k_offset + 32 * tl.arange(0, BLOCK_SIZE_K // 32) < K
    a = tl.load(a_bptrs, mask=valid_m[:, None] & valid_k[None, :], other=0)
    b = tl.load(b_bptrs, mask=valid_k[:, None] & valid_n[None, :], other=0)
    # E8M0 byte 127 encodes 1.0, the neutral scale for zero-padded codes.
    unit_scale = tl.full((), 127, tl.uint8).to(tl.float8e8m0fnu, bitcast=True)
    sa = tl.load(as_ptrs, mask=valid_m[:, None] & valid_sk[None, :], other=unit_scale)
    sb = tl.load(bs_ptrs, mask=valid_n[:, None] & valid_sk[None, :], other=unit_scale)
    return a, b, sa, sb


@triton.jit
def _blocked_scale_off(rows, groups, K: tl.constexpr):
    """Byte offsets of (row, K group) scales in the cuBLAS-blocked layout.

    Each 128-row block stores one 512-byte atom per four K groups, the atoms
    of a block consecutive along K, with byte (r, c) of an atom at
    (r % 32) * 16 + (r // 32) * 4 + c.
    """
    return ((rows // 128) * (K // 128) + groups // 4) * 512 + (rows % 32) * 16 + (rows // 32 % 4) * 4 + groups % 4


@triton.jit
def _gemm_mxfp6_native_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
    N,
    K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    SPLIT_K: tl.constexpr = 1,
    A_FORMAT: tl.constexpr = "e2m3",
    B_FORMAT: tl.constexpr = "e3m2",
    MN_MAJOR: tl.constexpr = False,
    BLOCKED: tl.constexpr = False,
):
    tl.static_assert(A_FORMAT == "e2m3" or A_FORMAT == "e3m2", "unsupported A_FORMAT")
    tl.static_assert(B_FORMAT == "e2m3" or B_FORMAT == "e3m2", "unsupported B_FORMAT")
    # Native scaled-MFMA path (manual 96-byte packed K, 128 logical values): load each dense 96-byte
    # tile, unpack its 128 codes in-kernel, and feed unpacked codes to
    # tl.dot_scaled; the compiler dense-packs per lane for the
    # 16x16x128 / 32x32x64 instruction. No padded storage is used.
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_sk = tl.arange(0, BLOCK_SIZE_K // 32)
    valid_m = offs_m < M
    valid_n = offs_n < N
    num_k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    if SPLIT_K > 1:
        pid_k = tl.program_id(axis=1)
        first_k_tile = pid_k * num_k_tiles // SPLIT_K
        last_k_tile = (pid_k + 1) * num_k_tiles // SPLIT_K
        k_start = first_k_tile * BLOCK_SIZE_K
        num_k_tiles = last_k_tile - first_k_tile
    else:
        k_start = 0

    # Per-segment packed loads: slot j holds dense byte
    # (j // 32) * 24 + (j % 32) (24 packed bytes + 8 bytes the
    # lowering ignores per 32-code segment, matching the kWidth=32
    # fragment). No byte->code unpack / code->byte repack.
    byte_offs = k_start * 3 // 4 + (offs_k // 32) * 24 + (offs_k % 32)
    a_bptrs = a_ptr + offs_m[:, None] * K + byte_offs[None, :]
    b_bptrs = b_ptr + offs_n[None, :] * K + byte_offs[:, None]
    if MN_MAJOR:
        as_ptrs = as_ptr + offs_m[:, None] + (k_start // 32 + offs_sk[None, :]) * M
        bs_ptrs = bs_ptr + offs_n[:, None] + (k_start // 32 + offs_sk[None, :]) * N
        sa_step = BLOCK_SIZE_K // 32 * M
        sb_step = BLOCK_SIZE_K // 32 * N
    elif BLOCKED:
        tl.static_assert(BLOCK_SIZE_K == 128, "cuBLAS-blocked scales need 128-deep K tiles")
        as_ptrs = as_ptr + _blocked_scale_off(offs_m[:, None], k_start // 32 + offs_sk[None, :], K)
        bs_ptrs = bs_ptr + _blocked_scale_off(offs_n[:, None], k_start // 32 + offs_sk[None, :], K)
        sa_step: tl.constexpr = 512
        sb_step: tl.constexpr = 512
    else:
        as_ptrs = as_ptr + offs_m[:, None] * (K // 32) + k_start // 32 + offs_sk[None, :]
        bs_ptrs = bs_ptr + offs_n[:, None] * (K // 32) + k_start // 32 + offs_sk[None, :]
        sa_step: tl.constexpr = BLOCK_SIZE_K // 32
        sb_step: tl.constexpr = BLOCK_SIZE_K // 32

    # Manual staging: at most two tiles live (the compiler pipeliner
    # kept three and spilled), so compiler pipelining is off.
    k_offset = k_start
    a_codes, b_codes, sa, sb = _load_tile(a_bptrs, b_bptrs, as_ptrs, bs_ptrs, valid_m, valid_n, K, k_offset,
                                          BLOCK_SIZE_K)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    # Manual unroll x2: two staged steps per body, plus at most one
    # remainder step; the final tile dots after the loop.
    for _ in tl.range(1, num_k_tiles - 1, 2, num_stages=1):
        a_bptrs += BLOCK_SIZE_K * 3 // 4
        b_bptrs += BLOCK_SIZE_K * 3 // 4
        as_ptrs += sa_step
        bs_ptrs += sb_step
        k_offset += BLOCK_SIZE_K
        na_codes, nb_codes, nsa, nsb = _load_tile(a_bptrs, b_bptrs, as_ptrs, bs_ptrs, valid_m, valid_n, K, k_offset,
                                                  BLOCK_SIZE_K)
        acc = tlx.dot_scaled(a_codes, sa, A_FORMAT, b_codes, sb, B_FORMAT, acc, fp6_packed=True)
        a_codes, b_codes, sa, sb = na_codes, nb_codes, nsa, nsb
        a_bptrs += BLOCK_SIZE_K * 3 // 4
        b_bptrs += BLOCK_SIZE_K * 3 // 4
        as_ptrs += sa_step
        bs_ptrs += sb_step
        k_offset += BLOCK_SIZE_K
        na_codes, nb_codes, nsa, nsb = _load_tile(a_bptrs, b_bptrs, as_ptrs, bs_ptrs, valid_m, valid_n, K, k_offset,
                                                  BLOCK_SIZE_K)
        acc = tlx.dot_scaled(a_codes, sa, A_FORMAT, b_codes, sb, B_FORMAT, acc, fp6_packed=True)
        a_codes, b_codes, sa, sb = na_codes, nb_codes, nsa, nsb
    if (num_k_tiles - 1) % 2 == 1:
        a_bptrs += BLOCK_SIZE_K * 3 // 4
        b_bptrs += BLOCK_SIZE_K * 3 // 4
        as_ptrs += sa_step
        bs_ptrs += sb_step
        k_offset += BLOCK_SIZE_K
        na_codes, nb_codes, nsa, nsb = _load_tile(a_bptrs, b_bptrs, as_ptrs, bs_ptrs, valid_m, valid_n, K, k_offset,
                                                  BLOCK_SIZE_K)
        acc = tlx.dot_scaled(a_codes, sa, A_FORMAT, b_codes, sb, B_FORMAT, acc, fp6_packed=True)
        a_codes, b_codes, sa, sb = na_codes, nb_codes, nsa, nsb
    acc = tlx.dot_scaled(a_codes, sa, A_FORMAT, b_codes, sb, B_FORMAT, acc, fp6_packed=True)

    c_ptrs = c_ptr + offs_m.to(tl.int64)[:, None] * N + offs_n[None, :]
    if SPLIT_K > 1:
        tl.store(c_ptrs + pid_k.to(tl.int64) * M * N, acc, mask=valid_m[:, None] & valid_n[None, :])
    else:
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=valid_m[:, None] & valid_n[None, :])


@triton.jit
def _natural_from_preshuffled(S, OUT, ROWS, GROUPS: tl.constexpr, LOGICAL: tl.constexpr, PHYSICAL: tl.constexpr,
                              BLOCK: tl.constexpr):
    """Copy ``mfma_preshuffled`` scales to natural ``[ROWS, GROUPS]`` bytes.

    Logical rows sit in chunks of ``LOGICAL`` rows, each starting a run of
    ``PHYSICAL`` physical rows. Every 64 physical rows by 4 K groups form one
    256-byte block, the blocks of a 64-row band consecutive along K, with
    byte (r, g) of a block at (g % 2) * 128 + (r % 32) * 4 + (g // 2) * 2 + r // 32.
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = offs // GROUPS
    group = offs % GROUPS
    phys = row // LOGICAL * PHYSICAL + row % LOGICAL
    src = (((phys // 64) * (GROUPS // 4) + group // 4) * 256 + (group % 2) * 128 + (phys % 32) * 4 +
           (group // 2 % 2) * 2 + phys // 32 % 2)
    mask = row < ROWS
    tl.store(OUT + offs, tl.load(S + src, mask=mask), mask=mask)


def _natural_scales(scale, rows, k, chunk):
    natural = torch.empty((rows, k // 32), dtype=torch.uint8, device=scale.device)
    _natural_from_preshuffled[(triton.cdiv(natural.numel(), 1024), )](scale.view(torch.uint8), natural, rows, k // 32,
                                                                      *chunk, 1024)
    return natural.view(torch.float8_e8m0fnu)


@triton.jit
def _reduce_split_k(partials_ptr, out_ptr, MN, SPLIT_K: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    splits = tl.arange(0, SPLIT_K)
    partials = tl.load(partials_ptr + splits.to(tl.int64)[:, None] * MN + offsets[None, :], mask=offsets[None, :] < MN,
                       other=0)
    tl.store(out_ptr + offsets, tl.sum(partials, axis=0).to(tl.bfloat16), mask=offsets < MN)


# Interwave 256x256 kernel: four 128x128 quadrants over eight waves, LDS
# double-buffered with direct-to-LDS copies. Each LDS row holds a K tile in the
# per-segment packed form consumed by ``fp6_packed``: 24 data bytes plus the 8
# bytes that follow them for each 32-code segment.
_MMA_LAYOUT = tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4])
# Scale copies carry two K tiles (8 bytes) per row: 256 rows over all 512 lanes,
# or 128 rows with the upper half of the lanes repeating the lower half.
_COPY_SCALE = tlx.layout(shape=((2, 256), (4, )), stride=((4, 8), (1, )))
_COPY_SCALE_B128 = tlx.layout(shape=((2, 128, 2), (4, )), stride=((4, 8, 0), (1, )))
_SCALE_A = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
    stride=((4, 8, 16, 32, 1, 2, 0, 0, 64), (128, 256)),
)
_SCALE_B = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, )),
    stride=((4, 8, 16, 32, 1, 2, 64, 128, 0), (256, )),
)
# mn_major scale pair buffers keep each group's 256 rows contiguous in LDS, so
# eight consecutive rows of one group form the aligned 8-byte chunk a
# ds_read_b64_tr_b8 lane reads. For (row, group), with row = 128 * half + r:
#   offset = 1024 * half + 128 * group + (r ^ 16 * (group >> 2) ^ 32 * half)
# The XOR terms give the 32 lanes of each half-wave distinct 8-byte bank slots.
# A reads one half per instruction, so its buffer drops the half term and each
# half stays a plain 1 KiB slice; B reads both halves in one instruction.
_SCALE_A_MN_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [0, 1], [0, 2], [16, 4], [128, 0]],
    block_bases=[],
    alignment=16,
)
_SCALE_B_MN_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [0, 1], [0, 2], [16, 4], [160, 0]],
    block_bases=[],
    alignment=16,
)
# Each lane copies 4 consecutive rows of one group to its dword of those images.
_COPY_SCALE_A_MN = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
    stride=((32, 64, 128, 256, 512, 1, 2, 132, 1024), (8, 16)),
)
_COPY_SCALE_B_MN = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
    stride=((32, 64, 128, 256, 512, 1, 2, 132, 1280), (8, 16)),
)
# The 256x128 kernel's (128, 8) B pair holds 4 bytes per lane, too few for a
# transposing read, so B is read a byte at a time. Groups 2 and 3 are offset by
# 16 rows so that the four groups a read touches land in distinct banks:
#   offset = 128 * group + (row ^ 16 * (group >> 1 & 1))
# The upper half of the lanes repeats the lower half's copy.
_SCALE_B128_MN_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [0, 1], [16, 2], [0, 4]],
    block_bases=[],
    alignment=16,
)
# cuBLAS-blocked pair buffers hold a K-tile pair's atoms (half, tile)-major,
# each in its global byte order, so a pair copy is one contiguous 1 KiB run
# per 128-row half and the natural (128, 4) slices address the same scales:
#   offset = 1024 * half + 512 * tile + (r % 32) * 16 + (r // 32 % 4) * 4 + c
_SCALE_BLK_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [128, 0]],
    block_bases=[],
    alignment=16,
)
_SCALE_B128_BLK_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]],
    block_bases=[],
    alignment=16,
)
# Each lane copies the 4 scale bytes at its dword of those images; the upper
# half of the lanes repeats the lower half's copy into the (128, 8) buffer.
_COPY_SCALE_BLK = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (4, )),
    stride=((256, 512, 8, 16, 32, 64, 128, 4, 1024), (1, )),
)
_COPY_SCALE_B128_BLK = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (4, )),
    stride=((256, 512, 8, 16, 32, 64, 128, 4, 0), (1, )),
)
_COPY_SCALE_B128_MN = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
    stride=((32, 64, 128, 256, 512, 1, 130, 4, 0), (8, 16)),
)
# One (128, 8) A half or the whole (256, 8) B pair in registers: _SCALE_A or
# _SCALE_B plus register bits for the tile (group 4) and, for B, the half
# (row 128), so one transposing read returns 8 bytes per lane and each
# (half, tile) piece is a register subset.
_SCALE_A_HALF = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2)),
    stride=((8, 16, 32, 64, 1, 2, 0, 0, 128), (256, 512, 4)),
)
_SCALE_B_PAIR = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2)),
    stride=((8, 16, 32, 64, 1, 2, 128, 256, 0), (512, 4, 1024)),
)
_STORE = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
    stride=((8, 16, 32, 64, 128, 256, 512, 1024, 2048), (1, 2, 4, 4096, 8192)),
)
_STORE_F32 = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2, 2, 2)),
    stride=((4, 8, 16, 32, 64, 128, 256, 512, 1024), (1, 2, 2048, 4096, 8192)),
)


@triton.jit
def _store_quadrant(acc, C, rows, cols, N: tl.constexpr, SPLIT: tl.constexpr):
    acc = tlx.require_layout(acc, _MMA_LAYOUT)
    if SPLIT:
        result = tlx.require_layout(acc, _STORE_F32, late_address_compute=True)
        tlx.buffer_store(result, C, rows[:, None] * N + cols[None, :])
    else:
        # Streaming stores: the BF16 output is never re-read by the kernel.
        result = tlx.require_layout(acc.to(tl.bfloat16), _STORE, late_address_compute=True)
        tlx.buffer_store(result, C, rows[:, None] * N + cols[None, :], cache=".cs")


@triton.jit
def _lane_order(rows, cols):
    """Split-K workspace offsets for a 128x128 quadrant held in ``_MMA_LAYOUT``.

    The workspace is private to the fixup, so each 16x16 MFMA tile of a wave's
    64x32 block is one contiguous 1 KiB run in which lane l (row l % 16,
    columns 4 * (l // 16) + 0..3) owns bytes 16 * l .. 16 * l + 15. Partials
    then move as whole 1 KiB stores and loads without a register shuffle.
    """
    r = rows[:, None]
    c = cols[None, :]
    lane = r % 16 + 16 * ((c % 16) // 4)
    tile = ((r // 64) * 4 + c // 32) * 8 + ((r % 64) // 16) * 2 + (c % 32) // 16
    return tlx.require_layout(tile * 256 + lane * 4 + c % 4, _MMA_LAYOUT)


@triton.jit
def _store_partial(acc, WSQ):
    rows = tlx.rematerialized_range(0, 128, 12)
    cols = tlx.rematerialized_range(0, 128, 13)
    tlx.buffer_store(tlx.require_layout(acc, _MMA_LAYOUT), WSQ, _lane_order(rows, cols), cache=".wt", contiguity=4)


@triton.jit
def _finish_partials(acc, WSQ, C, rows, cols, M: tl.constexpr, N: tl.constexpr, NPART, own):
    """Add the ``NPART`` partials of this quadrant (slot stride M * N) in slot order and store BF16.

    ``acc`` stands in for slot ``own``, so the sum does not depend on which
    program arrived last.
    """
    acc = tlx.require_layout(acc, _MMA_LAYOUT)
    offs = _lane_order(tlx.rematerialized_range(0, 128, 12), tlx.rematerialized_range(0, 128, 13))
    if own == 0:
        total = acc
    else:
        total = tlx.buffer_load(WSQ, offs, cache=".cg", contiguity=4)
    for part in tl.range(1, NPART):
        if part == own:
            total += acc
        else:
            total += tlx.buffer_load(WSQ + part.to(tl.int64) * M * N, offs, cache=".cg", contiguity=4)
    _store_quadrant(total, C, rows, cols, N, False)


@triton.jit
def _publish_partial(lock):
    # The release below is issued by one lane and covers only its own wave's
    # stores, and tl.debug_barrier only synchronizes execution. Every wave
    # first waits for its own .wt partial stores, so all of them have reached
    # L2 before the barrier and the release writes them back.
    tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=s,~{memory}", [], dtype=tl.int32, is_pure=False, pack=1)
    tl.debug_barrier()
    tl.atomic_add(lock + 1, 1, sem="release", scope="gpu")


@triton.jit
def _wait_partials(lock, NPART):
    # Only the last split to arrive waits, and only on splits that have already
    # arrived, so co-residency is not required. Spin relaxed and acquire once:
    # an acquiring poll invalidates L2 on every iteration.
    while tl.atomic_add(lock + 1, 0, sem="relaxed", scope="gpu") < NPART:
        pass
    tl.atomic_add(lock + 1, 0, sem="acquire", scope="gpu")
    # Order every wave's partial loads after the acquire: the atomic is
    # not guaranteed to be executed by (or visible to) all waves, so
    # sync the block before _finish_partials reads the workspace. The
    # publish side drains every wave's .wt partial stores before its
    # barrier and release atomic.
    tl.debug_barrier()


@triton.jit
def _reset_lock(lock):
    tl.atomic_xchg(lock, 0, sem="relaxed", scope="gpu")
    tl.atomic_xchg(lock + 1, 0, sem="relaxed", scope="gpu")


@triton.jit
def _scale_off(K: tl.constexpr):
    """Offsets of two K tiles' scales for 256 rows, in a (256, 8) buffer, and the mask for the first tile only."""
    rows = tl.arange(0, 256)[:, None]
    off = tlx.require_layout(rows * (K // 32) + tl.arange(0, 8)[None, :], _COPY_SCALE)
    return off, off - rows * (K // 32) < 4


@triton.jit
def _scale_off_b128(K: tl.constexpr):
    """``_scale_off`` for the 128 B rows of the 256x128 kernel: a (128, 8) buffer, copied by half the lanes."""
    rows = tl.arange(0, 128)[:, None]
    off = tlx.require_layout(rows * (K // 32) + tl.arange(0, 8)[None, :], _COPY_SCALE_B128)
    return off, off - rows * (K // 32) < 4


@triton.jit
def _iw_load(dst, src, data_off, sdst, ssrc, scale_off, scale_mask):
    tlx.buffer_load_to_local(dst, src, data_off, contiguity=16)
    tlx.buffer_load_to_local(sdst, ssrc, scale_off, mask=scale_mask)
    tlx.async_load_commit_group()


@triton.jit
def _iw_load_data(dst, src, data_off):
    tlx.buffer_load_to_local(dst, src, data_off, contiguity=16)
    tlx.async_load_commit_group()


@triton.jit
def _scales(buf, half: tl.constexpr, tile: tl.constexpr = 0):
    """The (128, 4) scales of row half ``half`` and K tile ``tile`` of a scale pair buffer."""
    return tlx.local_slice(buf, [128 * half, 4 * tile], [128, 4])


@triton.jit
def _range(n: tl.constexpr, REMAT: tl.constexpr, identity: tl.constexpr, placement):
    """``tl.arange(0, n)``, or with ``REMAT`` a copy recomputed near ``placement``."""
    if REMAT:
        return tlx.rematerialized_range(0, n, identity, placement=placement)
    else:
        return tl.arange(0, n)


@triton.jit
def _scale_off_mn(ROWS: tl.constexpr, copy_layout: tl.constexpr, TILE_ROWS: tl.constexpr = 256,
                  REMAT: tl.constexpr = False, identity: tl.constexpr = 0, placement=0):
    """``_scale_off`` for mn_major scales with ``ROWS`` rows per group, for a (``TILE_ROWS``, 8) buffer."""
    rows = _range(TILE_ROWS, REMAT, identity, placement)
    groups = _range(8, REMAT, identity + 1, placement)
    off = tlx.require_layout(rows[:, None] + groups[None, :] * ROWS, copy_layout)
    return off, off < 4 * ROWS


@triton.jit
def _scale_off_blk(TILE_ROWS: tl.constexpr, copy_layout: tl.constexpr, K: tl.constexpr):
    """``_scale_off`` for cuBLAS-blocked scales, for a (``TILE_ROWS``, 8) buffer."""
    rows = tl.arange(0, TILE_ROWS)[:, None]
    cols = tl.arange(0, 8)[None, :]
    off = tlx.require_layout(_blocked_scale_off(rows, cols, K), copy_layout)
    return off, tlx.require_layout(cols + 0 * rows < 4, copy_layout)


@triton.jit
def _scale_base(S, p, tile, ROWS: tl.constexpr, TILE_ROWS: tl.constexpr, K: tl.constexpr, MN_MAJOR: tl.constexpr,
                BLOCKED: tl.constexpr = False):
    """Address of K tile ``tile``'s scales for row block ``p`` (``TILE_ROWS`` of ``ROWS`` rows)."""
    if MN_MAJOR:
        return S + tile.to(tl.int64) * 4 * ROWS + p * TILE_ROWS
    elif BLOCKED:
        return S + (p.to(tl.int64) * (TILE_ROWS // 128) * (K // 128) + tile) * 512
    else:
        return S + p.to(tl.int64) * TILE_ROWS * (K // 32) + tile * 4


@triton.jit
def _scale_pair_b(buf, MN_MAJOR: tl.constexpr):
    """All four (128, 4) B scales of an mn_major pair buffer, or Nones for natural scales.

    Returns (left, tile 0), (right, tile 0), (left, tile 1), (right, tile 1).
    """
    if MN_MAJOR:
        pair = tlx.local_load(buf, layout=_SCALE_B_PAIR, relaxed=True)
        # [row, group, tile, half]
        pieces = tl.permute(tl.reshape(pair, (2, 128, 2, 4)), (1, 3, 2, 0))
        half0, half1 = tl.split(pieces)
        h0t0, h0t1 = tl.split(half0)
        h1t0, h1t1 = tl.split(half1)
        return (tlx.require_layout(h0t0, _SCALE_B), tlx.require_layout(h1t0, _SCALE_B),
                tlx.require_layout(h0t1, _SCALE_B), tlx.require_layout(h1t1, _SCALE_B))
    else:
        return None, None, None, None


@triton.jit
def _scale_half(buf, half: tl.constexpr, MN_MAJOR: tl.constexpr):
    """Both tiles' (128, 4) A scales of row half ``half`` of an mn_major pair buffer, or Nones for natural scales."""
    if MN_MAJOR:
        scales = tlx.local_load(tlx.local_slice(buf, [128 * half, 0], [128, 8]), layout=_SCALE_A_HALF, relaxed=True)
        tile0, tile1 = tl.split(tl.permute(tl.reshape(scales, (128, 2, 4)), (0, 2, 1)))
        return tlx.require_layout(tile0, _SCALE_A), tlx.require_layout(tile1, _SCALE_A)
    else:
        return None, None


@triton.jit
def _held_or_load(held, buf, half: tl.constexpr, tile: tl.constexpr, layout: tl.constexpr):
    """``held`` when the pair is already in registers (mn_major), else this piece's LDS read."""
    if held is None:
        return tlx.local_load(_scales(buf, half, tile), layout=layout, relaxed=True)
    else:
        return held


@triton.jit
def _drain_fence(MN_MAJOR: tl.constexpr):
    """Keep the drain's mn_major reads in their own step; hoisted together they spill accumulators."""
    if MN_MAJOR:
        tlx.amd_sched_barrier(0)


@triton.jit
def _iw256_segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm, pn, first_tile, n_tiles,
                   M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
                   MN_MAJOR: tl.constexpr, BLOCKED: tl.constexpr = False):
    """One 256x256 tile over K tiles ``[first_tile, first_tile + n_tiles)``; ``n_tiles`` is even and >= 2.

    Scales move in K-tile pairs: one copy holds both 128-row halves' scales for
    two K tiles, so a natural scale row costs one cache-line request per pair
    instead of one per tile. Pair g lands in buffer g % 2 with the even tile's
    B-left (B scales) or A-top (A scales) copy. Natural pairs are read one
    (128, 4) piece at a time through tile 2g + 1; mn_major pairs are read whole,
    with transposing loads, in the stage that reads the pair's first piece.
    """
    # K-tile byte step and per-segment byte offsets within a K tile.
    TB: tl.constexpr = 96
    # mn_major copies need separate A and B scale offsets, one register more
    # than natural. Recomputing the offsets per segment keeps them from staying
    # live through the Stream-K fixup, where they would be spilled.
    rows = _range(128, MN_MAJOR, 20, first_tile)
    slots = _range(128, MN_MAJOR, 21, first_tile)
    data_off = rows[:, None] * K + ((slots // 32) * 24 + slots % 32)[None, :]
    if MN_MAJOR:
        sa_off, _ = _scale_off_mn(M, _COPY_SCALE_A_MN, 256, True, 22, first_tile)
        sb_off, _ = _scale_off_mn(N, _COPY_SCALE_B_MN, 256, True, 24, first_tile)
    elif BLOCKED:
        sa_off, _ = _scale_off_blk(256, _COPY_SCALE_BLK, K)
        sb_off = sa_off
    else:
        sa_off, _ = _scale_off(K)
        sb_off = sa_off
    a_base = A + pm.to(tl.int64) * 256 * K + first_tile * TB
    a_bot_base = a_base + 128 * K
    b_base = B + pn.to(tl.int64) * 256 * K + first_tile * TB
    b_right_base = b_base + 128 * K
    sa_base = _scale_base(SA, pm, first_tile, M, 256, K, MN_MAJOR, BLOCKED)
    sb_base = _scale_base(SB, pn, first_tile, N, 256, K, MN_MAJOR, BLOCKED)
    SA_PAIR: tl.constexpr = 8 * M if MN_MAJOR else 1024 if BLOCKED else 8
    SB_PAIR: tl.constexpr = 8 * N if MN_MAJOR else 1024 if BLOCKED else 8

    if MN_MAJOR:
        # Pair g of the whole K range lands in scale buffer g % 2, so every
        # scale read, the first included, addresses its buffer from ``cur``.
        # Fixed buffer-0 addresses would be invariant across Stream-K
        # segments, stay live through the fixup and get spilled.
        cur = (first_tile >> 1) & 1
    else:
        cur = 0
    acc_tl = tl.zeros((128, 128), tl.float32)
    acc_bl = tl.zeros((128, 128), tl.float32)
    acc_tr = tl.zeros((128, 128), tl.float32)
    acc_br = tl.zeros((128, 128), tl.float32)

    _iw_load(b_left_s[0], b_base, data_off, tlx.local_view(sb_s, cur), sb_base, sb_off, None)
    _iw_load(a_top_s[0], a_base, data_off, tlx.local_view(sa_s, cur), sa_base, sa_off, None)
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
    sa_base += SA_PAIR
    sb_base += SB_PAIR

    tlx.async_load_wait_group(6)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[0]), relaxed=True)
    # The current pair's mn_major pieces (Nones for natural scales).
    pb_l0, pb_r0, pb_l1, pb_r1 = _scale_pair_b(tlx.local_view(sb_s, cur), MN_MAJOR)
    sb_l = _held_or_load(pb_l0, tlx.local_view(sb_s, cur), 0, 0, _SCALE_B)
    a_top = tlx.local_load(a_top_s[0], relaxed=True)
    pa_t0, pa_t1 = _scale_half(tlx.local_view(sa_s, cur), 0, MN_MAJOR)
    sa_t = _held_or_load(pa_t0, tlx.local_view(sa_s, cur), 0, 0, _SCALE_A)

    for _ in tl.range(0, n_tiles - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            # Each refill targets a slot both wave groups finished reading at
            # least one stage earlier, so it is issued from the MFMA stage,
            # whose issue slots are idle, rather than the LDS-bound mem stage.
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                if slot == 0:
                    _iw_load(b_left_s[slot], b_base, data_off, tlx.local_view(sb_s, 1 - cur), sb_base, sb_off, None)
                else:
                    _iw_load_data(b_left_s[slot], b_base + TB, data_off)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(a_bot_s[slot], relaxed=True)
                if slot == 0:
                    pa_b0, pa_b1 = _scale_half(tlx.local_view(sa_s, cur), 1, MN_MAJOR)
                sa_b = _held_or_load(pa_b0 if slot == 0 else pa_b1, tlx.local_view(sa_s, cur), 1, slot, _SCALE_A)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                if slot == 0:
                    _iw_load(a_top_s[slot], a_base, data_off, tlx.local_view(sa_s, 1 - cur), sa_base, sa_off, None)
                else:
                    _iw_load_data(a_top_s[slot], a_base + TB, data_off)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_right = tlx.local_load(tlx.local_trans(b_right_s[slot]), relaxed=True)
                sb_r = _held_or_load(pb_r0 if slot == 0 else pb_r1, tlx.local_view(sb_s, cur), 1, slot, _SCALE_B)
            tlx.async_load_wait_group(5)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
                tlx.amd_sched_barrier(0)
                _iw_load_data(a_bot_s[slot], a_bot_base + slot * TB, data_off)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_left = tlx.local_load(tlx.local_trans(b_left_s[1 - slot]), relaxed=True)
                if slot == 0:
                    sb_l = _held_or_load(pb_l1, tlx.local_view(sb_s, cur), 0, 1, _SCALE_B)
                else:
                    if MN_MAJOR:
                        pb_l0, pb_r0, pb_l1, pb_r1 = _scale_pair_b(tlx.local_view(sb_s, 1 - cur), MN_MAJOR)
                    sb_l = _held_or_load(pb_l0, tlx.local_view(sb_s, 1 - cur), 0, 0, _SCALE_B)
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
                    sa_base += SA_PAIR
                    sb_base += SB_PAIR
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_top = tlx.local_load(a_top_s[1 - slot], relaxed=True)
                if slot == 0:
                    sa_t = _held_or_load(pa_t1, tlx.local_view(sa_s, cur), 0, 1, _SCALE_A)
                else:
                    if MN_MAJOR:
                        pa_t0, pa_t1 = _scale_half(tlx.local_view(sa_s, 1 - cur), 0, MN_MAJOR)
                    sa_t = _held_or_load(pa_t0, tlx.local_view(sa_s, 1 - cur), 0, 0, _SCALE_A)
        cur = 1 - cur

    # Drain: no refills, wait(5) .. wait(0) completes the remaining groups in issue order.
    # The mn_major B pieces and A top pieces of pair ``cur`` are already in registers.
    sa_cur = tlx.local_view(sa_s, cur)
    sb_cur = tlx.local_view(sb_s, cur)
    acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
    _drain_fence(MN_MAJOR)
    tlx.async_load_wait_group(5)
    a_bot = tlx.local_load(a_bot_s[0], relaxed=True)
    pa_b0, pa_b1 = _scale_half(sa_cur, 1, MN_MAJOR)
    sa_b = _held_or_load(pa_b0, sa_cur, 1, 0, _SCALE_A)
    acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
    _drain_fence(MN_MAJOR)
    tlx.async_load_wait_group(4)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[0]), relaxed=True)
    sb_r = _held_or_load(pb_r0, sb_cur, 1, 0, _SCALE_B)
    acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
    _drain_fence(MN_MAJOR)
    tlx.async_load_wait_group(3)
    b_left = tlx.local_load(tlx.local_trans(b_left_s[1]), relaxed=True)
    sb_l = _held_or_load(pb_l1, sb_cur, 0, 1, _SCALE_B)
    acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)
    _drain_fence(MN_MAJOR)
    tlx.async_load_wait_group(2)
    a_top = tlx.local_load(a_top_s[1], relaxed=True)
    sa_t = _held_or_load(pa_t1, sa_cur, 0, 1, _SCALE_A)
    acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
    _drain_fence(MN_MAJOR)
    tlx.async_load_wait_group(1)
    a_bot = tlx.local_load(a_bot_s[1], relaxed=True)
    sa_b = _held_or_load(pa_b1, sa_cur, 1, 1, _SCALE_A)
    acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
    _drain_fence(MN_MAJOR)
    tlx.async_load_wait_group(0)
    b_right = tlx.local_load(tlx.local_trans(b_right_s[1]), relaxed=True)
    sb_r = _held_or_load(pb_r1, sb_cur, 1, 1, _SCALE_B)
    acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
    acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)

    return acc_tl, acc_bl, acc_tr, acc_br


@triton.jit
def _gemm_mxfp6_interwave(A, B, C, WS, LOCKS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          K_TILES: tl.constexpr, SPLIT_K: tl.constexpr, FUSED_SPLIT: tl.constexpr,
                          GROUP_M: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr, MN_MAJOR: tl.constexpr,
                          BLOCKED: tl.constexpr = False):
    tl.static_assert(K_TILES >= 2)
    # A 16-byte pad per 1024-byte direct-to-LDS chunk spreads the 16 rows of an
    # MFMA tile over distinct 16-byte LDS bank offsets.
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
    if MN_MAJOR:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_A_MN_LDS)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_B_MN_LDS)
    elif BLOCKED:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
    else:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2)

    grid_mn: tl.constexpr = M // 256 * (N // 256)
    program = tl.program_id(0)
    split_id = program // grid_mn
    pid = program % grid_mn
    if grid_mn % 8 == 0:
        # Consecutive programs are dispatched round-robin to the eight XCDs. Give each XCD
        # a contiguous run of tiles so the grouped order below shares panels within one L2.
        pid = (pid % 8) * (grid_mn // 8) + pid // 8
    first_m = pid // (GROUP_M * (N // 256)) * GROUP_M
    group_m = tl.minimum(M // 256 - first_m, GROUP_M)
    pm = first_m + pid % (GROUP_M * (N // 256)) % group_m
    pn = pid % (GROUP_M * (N // 256)) // group_m
    extra: tl.constexpr = (K // 128) % SPLIT_K
    first_tile = split_id * K_TILES + tl.minimum(split_id, extra)

    main_k_tiles: tl.constexpr = K_TILES - K_TILES % 2
    acc_tl, acc_bl, acc_tr, acc_br = _iw256_segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s, pm,
                                                    pn, first_tile, main_k_tiles, M, N, K, A_FORMAT, B_FORMAT, MN_MAJOR,
                                                    BLOCKED)

    rows = tl.arange(0, 128)
    slots = tl.arange(0, 128)
    data_off = rows[:, None] * K + ((slots // 32) * 24 + slots % 32)[None, :]
    if MN_MAJOR:
        sa_off, sa_mask = _scale_off_mn(M, _COPY_SCALE_A_MN)
        sb_off, sb_mask = _scale_off_mn(N, _COPY_SCALE_B_MN)
    elif BLOCKED:
        sa_off, sa_mask = _scale_off_blk(256, _COPY_SCALE_BLK, K)
        sb_off, sb_mask = sa_off, sa_mask
    else:
        sa_off, sa_mask = _scale_off(K)
        sb_off, sb_mask = sa_off, sa_mask
    TB: tl.constexpr = 96
    # Odd tile count, plus one extra tile for each of the first ``extra`` splits.
    tail_tiles = K_TILES % 2 + (split_id < extra).to(tl.int32)
    for t in tl.range(0, tail_tiles, num_stages=1):
        tl.debug_barrier()
        tile = first_tile + main_k_tiles + t
        a_t = A + pm.to(tl.int64) * 256 * K + tile * TB
        b_t = B + pn.to(tl.int64) * 256 * K + tile * TB
        sa_tp = _scale_base(SA, pm, tile, M, 256, K, MN_MAJOR, BLOCKED)
        sb_tp = _scale_base(SB, pn, tile, N, 256, K, MN_MAJOR, BLOCKED)
        _iw_load(b_left_s[0], b_t, data_off, sb_s[0], sb_tp, sb_off, sb_mask)
        _iw_load(a_top_s[0], a_t, data_off, sa_s[0], sa_tp, sa_off, sa_mask)
        _iw_load_data(a_bot_s[0], a_t + 128 * K, data_off)
        _iw_load_data(b_right_s[0], b_t + 128 * K, data_off)
        tlx.async_load_wait_group(0)
        pb_l, pb_r, _, _ = _scale_pair_b(sb_s[0], MN_MAJOR)
        pa_t, _ = _scale_half(sa_s[0], 0, MN_MAJOR)
        pa_b, _ = _scale_half(sa_s[0], 1, MN_MAJOR)
        b_left = tlx.local_load(tlx.local_trans(b_left_s[0]), relaxed=True)
        sb_l = _held_or_load(pb_l, sb_s[0], 0, 0, _SCALE_B)
        a_top = tlx.local_load(a_top_s[0], relaxed=True)
        sa_t = _held_or_load(pa_t, sa_s[0], 0, 0, _SCALE_A)
        a_bot = tlx.local_load(a_bot_s[0], relaxed=True)
        sa_b = _held_or_load(pa_b, sa_s[0], 1, 0, _SCALE_A)
        b_right = tlx.local_load(tlx.local_trans(b_right_s[0]), relaxed=True)
        sb_r = _held_or_load(pb_r, sb_s[0], 1, 0, _SCALE_B)
        acc_tl = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl, fp6_packed=True)
        acc_bl = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl, fp6_packed=True)
        acc_tr = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr, fp6_packed=True)
        acc_br = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br, fp6_packed=True)

    # Buffer-op offsets are 32-bit, so stores are addressed from the tile origin.
    tile_off = pm.to(tl.int64) * 256 * N + pn * 256
    cm = tlx.rematerialized_range(0, 128, 10, placement=K_TILES)
    cn = tlx.rematerialized_range(0, 128, 11, placement=K_TILES)
    if FUSED_SPLIT:
        lock = LOCKS + 2 * (pm * (N // 256) + pn)
        arrived = tl.atomic_add(lock, 1, sem="relaxed", scope="gpu")
        if arrived < SPLIT_K - 1:
            ws = WS + split_id.to(tl.int64) * M * N + (pm * (N // 256) + pn).to(tl.int64) * 65536
            _store_partial(acc_tl, ws)
            _store_partial(acc_bl, ws + 16384)
            _store_partial(acc_tr, ws + 32768)
            _store_partial(acc_br, ws + 49152)
            _publish_partial(lock)
        else:
            _wait_partials(lock, SPLIT_K - 1)
            ws = WS + (pm * (N // 256) + pn).to(tl.int64) * 65536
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


@triton.jit
def _sk_program_of(it, UNITS: tl.constexpr, GRID: tl.constexpr):
    # The Stream-K program whose iteration range holds K-tile iteration ``it``.
    return ((it // 2 + 1) * GRID - 1) // UNITS


@triton.jit
def _gemm_mxfp6_interwave_sk(A, B, C, WS, LOCKS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                             GRID: tl.constexpr, GROUP_M: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
                             MN_MAJOR: tl.constexpr, BLOCKED: tl.constexpr = False):
    # Stream-K over 256x256 tiles. Program p owns an equal contiguous range of
    # the (tile, K tile) iterations, in 2-iteration units, and runs it as one
    # segment per tile it touches. Tile pieces are combined by the same
    # arrival-counter fixup as the fused split-K path, one slot per piece.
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
    if MN_MAJOR:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_A_MN_LDS)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_B_MN_LDS)
    elif BLOCKED:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
    else:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2)

    KT: tl.constexpr = K // 128
    UNITS: tl.constexpr = M // 256 * (N // 256) * KT // 2
    program = tl.program_id(0)
    if GRID % 8 == 0:
        program = (program % 8) * (GRID // 8) + program // 8
    it = program * UNITS // GRID * 2
    end = (program + 1) * UNITS // GRID * 2
    while it < end:
        tile = it // KT
        k0 = it - tile * KT
        n_tiles = tl.minimum(KT - k0, end - it)
        first_m = tile // (GROUP_M * (N // 256)) * GROUP_M
        group_m = tl.minimum(M // 256 - first_m, GROUP_M)
        pm = first_m + tile % (GROUP_M * (N // 256)) % group_m
        pn = tile % (GROUP_M * (N // 256)) // group_m
        # The previous segment's last LDS reads must finish before this one refills the slots.
        tl.debug_barrier()
        acc_tl, acc_bl, acc_tr, acc_br = _iw256_segment(A, B, SA, SB, a_top_s, a_bot_s, b_left_s, b_right_s, sa_s, sb_s,
                                                        pm, pn, k0, n_tiles, M, N, K, A_FORMAT, B_FORMAT, MN_MAJOR,
                                                        BLOCKED)
        pieces = _sk_program_of(tile * KT + KT - 1, UNITS, GRID) - _sk_program_of(tile * KT, UNITS, GRID) + 1
        tile_off = pm.to(tl.int64) * 256 * N + pn * 256
        cm = tlx.rematerialized_range(0, 128, 10, placement=n_tiles)
        cn = tlx.rematerialized_range(0, 128, 11, placement=n_tiles)
        if pieces == 1:
            _store_quadrant(acc_tl, C + tile_off, cm, cn, N, False)
            _store_quadrant(acc_bl, C + tile_off, cm + 128, cn, N, False)
            _store_quadrant(acc_tr, C + tile_off, cm, cn + 128, N, False)
            _store_quadrant(acc_br, C + tile_off, cm + 128, cn + 128, N, False)
        else:
            lock = LOCKS + 2 * tile
            own = program - _sk_program_of(tile * KT, UNITS, GRID)
            arrived = tl.atomic_add(lock, 1, sem="relaxed", scope="gpu")
            if arrived < pieces - 1:
                ws = WS + own.to(tl.int64) * M * N + tile.to(tl.int64) * 65536
                _store_partial(acc_tl, ws)
                _store_partial(acc_bl, ws + 16384)
                _store_partial(acc_tr, ws + 32768)
                _store_partial(acc_br, ws + 49152)
                _publish_partial(lock)
            else:
                _wait_partials(lock, pieces - 1)
                ws = WS + tile.to(tl.int64) * 65536
                _finish_partials(acc_tl, ws, C + tile_off, cm, cn, M, N, pieces, own)
                _finish_partials(acc_bl, ws + 16384, C + tile_off, cm + 128, cn, M, N, pieces, own)
                _finish_partials(acc_tr, ws + 32768, C + tile_off, cm, cn + 128, M, N, pieces, own)
                _finish_partials(acc_br, ws + 49152, C + tile_off, cm + 128, cn + 128, M, N, pieces, own)
                _reset_lock(lock)
        it += n_tiles


@triton.jit
def _gemm_mxfp6_interwave_n128(A, B, C, WS, LOCKS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                               K_TILES: tl.constexpr, SPLIT_K: tl.constexpr, FUSED_SPLIT: tl.constexpr,
                               GROUP_M: tl.constexpr, A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr,
                               MN_MAJOR: tl.constexpr, BLOCKED: tl.constexpr = False):
    # 256x128 variant: two 128x128 quadrants share one B tile. Per K-tile slot, B
    # is one async group and the two A halves are another.
    tl.static_assert(K_TILES >= 2)
    tile_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
        [[1024, 16]],
        [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 0], [32, 0], [64, 0], [2, 0], [4, 0], [8, 0],
         [16, 0]],
        [128, 128],
    )
    a_top_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    a_bot_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    b_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=tile_layout)
    if MN_MAJOR:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_A_MN_LDS)
        sb_s = tlx.local_alloc((128, 8), tl.uint8, 2, layout=_SCALE_B128_MN_LDS)
    elif BLOCKED:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
        sb_s = tlx.local_alloc((128, 8), tl.uint8, 2, layout=_SCALE_B128_BLK_LDS)
    else:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2)
        sb_s = tlx.local_alloc((128, 8), tl.uint8, 2)

    grid_mn: tl.constexpr = M // 256 * (N // 128)
    program = tl.program_id(0)
    split_id = program // grid_mn
    pid = program % grid_mn
    if grid_mn % 8 == 0:
        pid = (pid % 8) * (grid_mn // 8) + pid // 8
    first_m = pid // (GROUP_M * (N // 128)) * GROUP_M
    group_m = tl.minimum(M // 256 - first_m, GROUP_M)
    pm = first_m + pid % (GROUP_M * (N // 128)) % group_m
    pn = pid % (GROUP_M * (N // 128)) // group_m
    extra: tl.constexpr = (K // 128) % SPLIT_K
    first_tile = split_id * K_TILES + tl.minimum(split_id, extra)

    TB: tl.constexpr = 96
    rows = tl.arange(0, 128)
    slots = tl.arange(0, 128)
    data_off = rows[:, None] * K + ((slots // 32) * 24 + slots % 32)[None, :]
    if MN_MAJOR:
        sa_off, sa_mask = _scale_off_mn(M, _COPY_SCALE_A_MN)
        sb_off, sb_mask = _scale_off_mn(N, _COPY_SCALE_B128_MN, 128)
    elif BLOCKED:
        sa_off, sa_mask = _scale_off_blk(256, _COPY_SCALE_BLK, K)
        sb_off, sb_mask = _scale_off_blk(128, _COPY_SCALE_B128_BLK, K)
    else:
        sa_off, sa_mask = _scale_off(K)
        sb_off, sb_mask = _scale_off_b128(K)
    a_base = A + pm.to(tl.int64) * 256 * K + first_tile * TB
    b_base = B + pn.to(tl.int64) * 128 * K + first_tile * TB
    sa_base = _scale_base(SA, pm, first_tile, M, 256, K, MN_MAJOR, BLOCKED)
    sb_base = _scale_base(SB, pn, first_tile, N, 128, K, MN_MAJOR, BLOCKED)
    SA_PAIR: tl.constexpr = 8 * M if MN_MAJOR else 1024 if BLOCKED else 8
    SB_PAIR: tl.constexpr = 8 * N if MN_MAJOR else 1024 if BLOCKED else 8

    acc_t = tl.zeros((128, 128), tl.float32)
    acc_b = tl.zeros((128, 128), tl.float32)
    main_k_tiles: tl.constexpr = K_TILES - K_TILES % 2

    # Scales move in K-tile pairs as in ``_iw256_segment``; pair g lands in buffer g % 2 with the even tile.
    _iw_load(b_s[0], b_base, data_off, sb_s[0], sb_base, sb_off, None)
    tlx.buffer_load_to_local(a_top_s[0], a_base, data_off, contiguity=16)
    _iw_load(a_bot_s[0], a_base + 128 * K, data_off, sa_s[0], sa_base, sa_off, None)
    _iw_load_data(b_s[1], b_base + TB, data_off)
    tlx.buffer_load_to_local(a_top_s[1], a_base + TB, data_off, contiguity=16)
    _iw_load_data(a_bot_s[1], a_base + 128 * K + TB, data_off)
    a_base += 2 * TB
    b_base += 2 * TB
    sa_base += SA_PAIR
    sb_base += SB_PAIR

    tlx.async_load_wait_group(2)
    b_cur = tlx.local_load(tlx.local_trans(b_s[0]), relaxed=True)
    sb_c = tlx.local_load(_scales(sb_s[0], 0, 0), layout=_SCALE_B, relaxed=True)
    a_top = tlx.local_load(a_top_s[0], relaxed=True)
    # The current pair's mn_major A pieces (Nones for natural scales).
    pa_t0, pa_t1 = _scale_half(sa_s[0], 0, MN_MAJOR)
    sa_t = _held_or_load(pa_t0, sa_s[0], 0, 0, _SCALE_A)

    cur = 0
    for _ in tl.range(0, main_k_tiles - 2, 2, num_stages=1):
        for slot in tl.static_range(2):
            tlx.async_load_wait_group(2)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_t = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_t, fp6_packed=True)
            with tlx.warp_pipeline_stage("mem", priority=1):
                a_bot = tlx.local_load(a_bot_s[slot], relaxed=True)
                if slot == 0:
                    pa_b0, pa_b1 = _scale_half(tlx.local_view(sa_s, cur), 1, MN_MAJOR)
                sa_b = _held_or_load(pa_b0 if slot == 0 else pa_b1, tlx.local_view(sa_s, cur), 1, slot, _SCALE_A)
                tlx.amd_sched_barrier(0)
                if slot == 0:
                    _iw_load(b_s[slot], b_base, data_off, tlx.local_view(sb_s, 1 - cur), sb_base, sb_off, None)
                else:
                    _iw_load_data(b_s[slot], b_base + TB, data_off)
            tlx.async_load_wait_group(1)
            with tlx.warp_pipeline_stage("mfma", priority=0):
                acc_b = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_b, fp6_packed=True)
            with tlx.warp_pipeline_stage("mem", priority=1):
                b_cur = tlx.local_load(tlx.local_trans(b_s[1 - slot]), relaxed=True)
                a_top = tlx.local_load(a_top_s[1 - slot], relaxed=True)
                if slot == 0:
                    sb_c = tlx.local_load(_scales(tlx.local_view(sb_s, cur), 0, 1), layout=_SCALE_B, relaxed=True)
                    sa_t = _held_or_load(pa_t1, tlx.local_view(sa_s, cur), 0, 1, _SCALE_A)
                else:
                    sb_c = tlx.local_load(_scales(tlx.local_view(sb_s, 1 - cur), 0, 0), layout=_SCALE_B, relaxed=True)
                    pa_t0, pa_t1 = _scale_half(tlx.local_view(sa_s, 1 - cur), 0, MN_MAJOR)
                    sa_t = _held_or_load(pa_t0, tlx.local_view(sa_s, 1 - cur), 0, 0, _SCALE_A)
                tlx.amd_sched_barrier(0)
                tlx.buffer_load_to_local(a_top_s[slot], a_base + slot * TB, data_off, contiguity=16)
                if slot == 0:
                    _iw_load(a_bot_s[slot], a_base + 128 * K, data_off, tlx.local_view(sa_s, 1 - cur), sa_base, sa_off,
                             None)
                else:
                    _iw_load_data(a_bot_s[slot], a_base + 128 * K + TB, data_off)
                    a_base += 2 * TB
                    b_base += 2 * TB
                    sa_base += SA_PAIR
                    sb_base += SB_PAIR
        cur = 1 - cur

    # Drain the last two tiles: slot 0 is in registers except A-bottom, slot 1 is in LDS.
    tlx.async_load_wait_group(0)
    acc_t = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_t, fp6_packed=True)
    a_bot = tlx.local_load(a_bot_s[0], relaxed=True)
    pa_b0, pa_b1 = _scale_half(tlx.local_view(sa_s, cur), 1, MN_MAJOR)
    sa_b = _held_or_load(pa_b0, tlx.local_view(sa_s, cur), 1, 0, _SCALE_A)
    acc_b = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_b, fp6_packed=True)
    b_cur = tlx.local_load(tlx.local_trans(b_s[1]), relaxed=True)
    sb_c = tlx.local_load(_scales(tlx.local_view(sb_s, cur), 0, 1), layout=_SCALE_B, relaxed=True)
    a_top = tlx.local_load(a_top_s[1], relaxed=True)
    sa_t = _held_or_load(pa_t1, tlx.local_view(sa_s, cur), 0, 1, _SCALE_A)
    acc_t = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_t, fp6_packed=True)
    a_bot = tlx.local_load(a_bot_s[1], relaxed=True)
    sa_b = _held_or_load(pa_b1, tlx.local_view(sa_s, cur), 1, 1, _SCALE_A)
    acc_b = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_b, fp6_packed=True)

    tail_tiles = K_TILES % 2 + (split_id < extra).to(tl.int32)
    for t in tl.range(0, tail_tiles, num_stages=1):
        tl.debug_barrier()
        tile = first_tile + main_k_tiles + t
        a_t = A + pm.to(tl.int64) * 256 * K + tile * TB
        _iw_load(b_s[0], B + pn.to(tl.int64) * 128 * K + tile * TB, data_off, sb_s[0],
                 _scale_base(SB, pn, tile, N, 128, K, MN_MAJOR, BLOCKED), sb_off, sb_mask)
        tlx.buffer_load_to_local(a_top_s[0], a_t, data_off, contiguity=16)
        _iw_load(a_bot_s[0], a_t + 128 * K, data_off, sa_s[0], _scale_base(SA, pm, tile, M, 256, K, MN_MAJOR, BLOCKED),
                 sa_off, sa_mask)
        tlx.async_load_wait_group(0)
        pa_t = _scale_half(sa_s[0], 0, MN_MAJOR)[0]
        pa_b = _scale_half(sa_s[0], 1, MN_MAJOR)[0]
        b_cur = tlx.local_load(tlx.local_trans(b_s[0]), relaxed=True)
        sb_c = tlx.local_load(_scales(sb_s[0], 0), layout=_SCALE_B, relaxed=True)
        a_top = tlx.local_load(a_top_s[0], relaxed=True)
        sa_t = _held_or_load(pa_t, sa_s[0], 0, 0, _SCALE_A)
        a_bot = tlx.local_load(a_bot_s[0], relaxed=True)
        sa_b = _held_or_load(pa_b, sa_s[0], 1, 0, _SCALE_A)
        acc_t = tlx.dot_scaled(a_top, sa_t, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_t, fp6_packed=True)
        acc_b = tlx.dot_scaled(a_bot, sa_b, A_FORMAT, b_cur, sb_c, B_FORMAT, acc_b, fp6_packed=True)

    tile_off = pm.to(tl.int64) * 256 * N + pn * 128
    cm = tlx.rematerialized_range(0, 128, 10, placement=K_TILES)
    cn = tlx.rematerialized_range(0, 128, 11, placement=K_TILES)
    if FUSED_SPLIT:
        lock = LOCKS + 2 * (pm * (N // 128) + pn)
        arrived = tl.atomic_add(lock, 1, sem="relaxed", scope="gpu")
        if arrived < SPLIT_K - 1:
            ws = WS + split_id.to(tl.int64) * M * N + (pm * (N // 128) + pn).to(tl.int64) * 32768
            _store_partial(acc_t, ws)
            _store_partial(acc_b, ws + 16384)
            _publish_partial(lock)
        else:
            _wait_partials(lock, SPLIT_K - 1)
            ws = WS + (pm * (N // 128) + pn).to(tl.int64) * 32768
            _finish_partials(acc_t, ws, C + tile_off, cm, cn, M, N, SPLIT_K, split_id)
            _finish_partials(acc_b, ws + 16384, C + tile_off, cm + 128, cn, M, N, SPLIT_K, split_id)
            _reset_lock(lock)
    else:
        out = C + tile_off
        if SPLIT_K > 1:
            out = WS + split_id.to(tl.int64) * M * N + tile_off
        _store_quadrant(acc_t, out, cm, cn, N, SPLIT_K > 1)
        _store_quadrant(acc_b, out, cm + 128, cn, N, SPLIT_K > 1)


def _interwave_block_n(M, N, K, split_k):
    """Interwave tile width for this problem, or None when only the native kernel applies."""
    if M % 256 or N % 128 or K % 128 or K // 128 // split_k < 2:
        return None
    # 256x128 tiles when 256x256 tiles would occupy at most half of the CUs.
    cu_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if N % 256 or M // 256 * (N // 256) * split_k <= cu_count // 2:
        return 128
    return 256


# Largest split_k whose partials the last-arriving split reduces in-kernel; wider
# splits reduce in ``_reduce_split_k``, as one CTA summing them all is slower.
_FUSED_SPLIT_K_MAX = 4
# Fewest K-tile iterations per program for which split_k=1 uses Stream-K.
_STREAM_K_MIN_ITERS = 32
# Per-(device, stream) tile arrival counters. The reducing split zeroes its
# tile's counters, so a buffer is reusable by every later launch on its stream.
# A buffer only grows, keeping the largest grid seen on its stream; at 8 bytes
# per tile (8 KiB for 1024 tiles) that is cheaper than reallocating.
_SPLIT_LOCKS = {}


def _split_locks(device, tiles):
    # During stream capture, torch.zeros is only recorded, not executed:
    # caching that buffer would hand a later eager launch uninitialized
    # counters if it runs before the graph is replayed. Captured graphs
    # get a fresh (recorded) zeroing on every replay instead, and only
    # eager allocations enter the reusable cache.
    if torch.cuda.is_current_stream_capturing():
        return torch.zeros(2 * tiles, device=device, dtype=torch.int32)
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    locks = _SPLIT_LOCKS.get(key)
    if locks is None or locks.numel() < 2 * tiles:
        locks = torch.zeros(2 * tiles, device=device, dtype=torch.int32)
        _SPLIT_LOCKS[key] = locks
    return locks


def _stream_k_grid(M, N, K, cu_count):
    """Stream-K program count for split_k=1, or None to keep one CTA per tile.

    Stream-K pays when 256x256 tiles leave CUs idle and every program still
    gets enough K iterations to amortize its tile fixups.
    """
    if M % 256 or N % 256 or K % 256:
        return None
    tiles = M // 256 * (N // 256)
    if tiles >= cu_count or tiles * (K // 128) < _STREAM_K_MIN_ITERS * cu_count:
        return None
    return cu_count


def _launch_stream_k(a, a_scale, b, b_scale, out, a_format, b_format, grid, group_m=4, mn_major=False, blocked=False):
    M, K = a.shape
    N = b.shape[0]
    tiles, kt = M // 256 * (N // 256), K // 128
    # Program p owns 2 * (floor((p + 1) * U / grid) - floor(p * U / grid)) >=
    # 2 * floor(U / grid) = min_iters iterations (U = tiles * kt // 2 units), so
    # a tile spans at most ceil(kt / min_iters) + 1 programs, each with its own
    # partial slot. _stream_k_grid guarantees min_iters >= _STREAM_K_MIN_ITERS.
    min_iters = tiles * kt // 2 // grid * 2
    workspace = torch.empty((triton.cdiv(kt, min_iters) + 1, M, N), device=a.device, dtype=torch.float32)
    _gemm_mxfp6_interwave_sk[(grid, )](a, b, out, workspace, _split_locks(a.device, tiles), a_scale.view(torch.uint8),
                                       b_scale.view(torch.uint8), M, N, K, grid, group_m, a_format, b_format, mn_major,
                                       blocked, num_warps=8, num_stages=1, matrix_instr_nonkdim=16,
                                       disable_unclustered_high_rp_reschedule=True, reverse_local_assignment=True,
                                       llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ))


def _launch_interwave(a, a_scale, b, b_scale, out, split_k, a_format, b_format, block_n, group_m=4, mn_major=False,
                      blocked=False):
    M, K = a.shape
    N = b.shape[0]
    if split_k == 1:
        cu_count = torch.cuda.get_device_properties(a.device).multi_processor_count
        grid = _stream_k_grid(M, N, K, cu_count)
        if grid is not None:
            _launch_stream_k(a, a_scale, b, b_scale, out, a_format, b_format, grid, group_m, mn_major, blocked)
            return
    tiles = M // 256 * (N // block_n)
    fused = 1 < split_k <= _FUSED_SPLIT_K_MAX
    locks = _split_locks(a.device, tiles) if fused else out
    workspace = out
    if split_k > 1:
        workspace = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
    args = (a, b, out, workspace, locks, a_scale.view(torch.uint8), b_scale.view(torch.uint8), M, N, K,
            K // 128 // split_k, split_k, fused, group_m, a_format, b_format, mn_major, blocked)
    kernel = _gemm_mxfp6_interwave if block_n == 256 else _gemm_mxfp6_interwave_n128
    kernel[(tiles * split_k, )](*args, num_warps=8, num_stages=1, matrix_instr_nonkdim=16,
                                disable_unclustered_high_rp_reschedule=True, reverse_local_assignment=True,
                                llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ))
    if split_k > 1 and not fused:
        _reduce_split_k[(triton.cdiv(M * N, 1024), )](workspace, out, M * N, split_k, 1024)


def _full_configs():
    configs = []
    for block_m, block_n, block_k in (
        (128, 128, 128),
        (128, 256, 128),
        (256, 128, 128),
    ):
        for num_stages in (1, ):
            configs.append(
                triton.Config(
                    {
                        "BLOCK_SIZE_M": block_m,
                        "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": block_k,
                        "GROUP_SIZE_M": 8,
                    },
                    num_warps=8,
                    num_stages=num_stages,
                ))
    # 128x128x128 is fastest at 4 warps (the heuristic default).
    configs.append(
        triton.Config(
            {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
            },
            num_warps=4,
            num_stages=1,
        ))
    return configs


_kernel_full = triton.autotune(configs=_full_configs(),
                               key=["M", "N", "K", "SPLIT_K", "A_FORMAT", "B_FORMAT", "MN_MAJOR",
                                    "BLOCKED"])(_gemm_mxfp6_native_kernel)


def _launch_full(a, a_scale, b, b_scale, out, split_k=1, a_format="e2m3", b_format="e3m2", mn_major=False,
                 blocked=False):
    M, K = a.shape
    N = b.shape[0]

    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(N, meta["BLOCK_SIZE_N"]), split_k)

    _kernel_full[grid](a, b, out, a_scale, b_scale, M, N, K, SPLIT_K=split_k, A_FORMAT=a_format, B_FORMAT=b_format,
                       MN_MAJOR=mn_major, BLOCKED=blocked)
    return out


# (M, N, K, sf_layout) cases mm_mxfp6 sends to the persistent 256x256 kernel (``gfx950_core``): the cases it won
# against the interwave kernel in an abx A/B on MI350X, in both the per-call and the --delta metric. Keyed on the
# layout because each layout was measured on its own. Other whole-tile shapes run correctly on the core
# (``gfx950_core.supports``) but weren't shown faster, so they keep their routes. The mfma_preshuffled entries are
# the shapes where reading the scales in place beat repacking them to natural scales for the core; other
# preshuffled calls on a natural entry's shape repack first and then take the core.
_CORE_SHAPES = frozenset({
    (65536, 1024, 4096, "natural"),
    (65536, 1024, 4096, "cublas_blocked"),
    (65536, 1024, 4096, "mfma_preshuffled"),
    (65536, 8192, 1024, "natural"),
    (65536, 8192, 1024, "cublas_blocked"),
    (65536, 4096, 1024, "natural"),
    (65536, 4096, 1024, "cublas_blocked"),
    (65536, 3072, 1024, "natural"),
    (65536, 3072, 1024, "cublas_blocked"),
    (65536, 1024, 1024, "natural"),
    (65536, 1024, 1024, "cublas_blocked"),
    (65536, 1024, 1024, "mfma_preshuffled"),
    (264192, 1024, 512, "natural"),
    (264192, 1024, 512, "cublas_blocked"),
    (264192, 1024, 512, "mfma_preshuffled"),
    # Model linears (gfx950_model_linears), measured with cuBLAS-blocked scales only.
    (1024, 159744, 1024, "cublas_blocked"),
    (2048, 159744, 1024, "cublas_blocked"),
    (1024, 153600, 1024, "cublas_blocked"),
    (2048, 153600, 1024, "cublas_blocked"),
    (2048, 64512, 1024, "cublas_blocked"),
})
# The A/B ran on the whole 256-CU device. A partitioned device runs the persistent grid on fewer CUs, which
# changes the tiles per CU the win depends on.
_CORE_CU_COUNT = 256


def _routes_to_core(M, N, K, split_k, sf_layout, device):
    """Whether mm_mxfp6 takes the persistent 256x256 kernel (``gfx950_core``): a case in ``_CORE_SHAPES`` on
    the whole 256-CU device."""
    if split_k != 1 or (M, N, K, sf_layout) not in _CORE_SHAPES:
        return False
    return torch.cuda.get_device_properties(device).multi_processor_count == _CORE_CU_COUNT


def mm_mxfp6(a, a_scale, b, b_scale, *, out=None, sf_layout="natural", space="full", split_k=1, a_format="e2m3",
             b_format="e3m2"):
    """``a @ b.T`` for pre-quantized MXFP6 operands on gfx950, as BF16.

    ``a_format`` and ``b_format`` independently select "e2m3" or "e3m2"
    (defaulting to E2M3 A and E3M2 B), both dense-packed uint8 (groups
    of 16 codes per 12 bytes, K padded to the unpacked width). Inputs
    are validated
    by ``tlx.ops.mm_mxfp6``. ``space`` is "full" (autotune, the
    default) or "heuristic" (one shape-picked config); it applies only
    to shapes the interwave kernel does not cover. ``sf_layout`` is
    "natural" ([M, K // 32] and [N, K // 32] scales), "mn_major"
    ([K // 32, M] and [K // 32, N]), "cublas_blocked" (torchao's
    swizzled 128x4 atoms, rows padded to a multiple of 128) or
    "mfma_preshuffled" (the packed XDL32 layout ``mm_mxfp`` takes, copied
    to natural scales first).

    ``split_k`` partitions whole MFMA K tiles. FP32 partials are
    reduced before the single BF16 conversion. With ``split_k=1``, an
    interwave grid that would leave CUs idle may instead be balanced
    with Stream-K, which splits K at iteration granularity internally.
    With ``split_k=1``, M <= 128 and whole 128-value K tiles (scales not
    "mn_major"), ``gfx950_short_m`` picks its own K split and ``space``
    does not apply.
    """
    if a_format not in ("e2m3", "e3m2") or b_format not in ("e2m3", "e3m2"):
        raise InvalidInput("a_format and b_format must each be 'e2m3' or 'e3m2'")
    if sf_layout not in ("natural", "mn_major", "cublas_blocked", "mfma_preshuffled"):
        raise InvalidInput("gfx950 mm_mxfp6 only supports sf_layout='natural', 'mn_major', 'cublas_blocked' or "
                           f"'mfma_preshuffled'; got {sf_layout!r}")
    if space not in ("heuristic", "full"):
        raise InvalidInput(f"unsupported space {space!r}; expected 'heuristic' or 'full'")
    M, K = a.shape
    N = b.shape[0]
    block_k = 128 if K % 128 == 0 else 64
    if not isinstance(split_k, int) or split_k not in (1, 2, 4, 8, 16) or split_k > K // block_k:
        raise InvalidInput("split_k must be one of (1, 2, 4, 8, 16) and not exceed the number of K tiles")
    # The preshuffled gather also assumes four K groups per block: at K=64,
    # GROUPS // 4 is 0 and its source offset collapses, so a heuristic call
    # straight to this entry point would read wrong scales rather than fail.
    if (space == "full" or sf_layout in ("cublas_blocked", "mfma_preshuffled")) and K % 128:
        raise InvalidInput("space='full', cuBLAS-blocked and mfma_preshuffled scales require K to be a multiple "
                           "of 128")
    mn_major, blocked = sf_layout == "mn_major", sf_layout == "cublas_blocked"
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=torch.bfloat16)
    with torch.cuda.device(a.device):
        if _routes_to_core(M, N, K, split_k, sf_layout, a.device):
            from . import gfx950_core  # gfx950_core imports this module.

            gfx950_core.launch(a, a_scale, b, b_scale, out, a_format, b_format, blocked,
                               preshuffled=sf_layout == "mfma_preshuffled")
            return out
        if split_k == 1:
            # Imported here: the mid-size routes build on this module's kernels.
            from . import gfx950_mid

            if gfx950_mid.mm_mxfp6_mid(a, a_scale, b, b_scale, out, sf_layout, a_format, b_format):
                return out
        if sf_layout == "mfma_preshuffled":
            a_scale = _natural_scales(a_scale, M, K, (128, 128))
            b_scale = _natural_scales(b_scale, N, K, _mfma_preshuffled_b_chunk(M, N, K))
            mn_major = blocked = False
            if _routes_to_core(M, N, K, split_k, "natural", a.device):
                from . import gfx950_core  # gfx950_core imports this module.

                gfx950_core.launch(a, a_scale, b, b_scale, out, a_format, b_format, False)
                return out
        if split_k == 1 and not mn_major and gfx950_short_m.supports(a, a_scale, b, b_scale, out):
            # M <= 128: the short-M kernel (split-K over the CUs, LDS-pipelined operands).
            gfx950_short_m.mm_mxfp6_short_m(a, a_scale, b, b_scale, out, a_format, b_format, blocked=blocked)
            return out
        block_n = _interwave_block_n(M, N, K, split_k)
        if block_n is not None:
            _launch_interwave(a, a_scale, b, b_scale, out, split_k, a_format, b_format, block_n, mn_major=mn_major,
                              blocked=blocked)
            return out
        target = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32) if split_k > 1 else out
        if space == "heuristic":
            # Default from the MI350 warp sweep: 128x128x128 at 4
            # warps spills zero and beats the 256-wide tile; K=64
            # shapes keep the 64-deep tile (whole 32x32x64 steps).
            meta = {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": block_k,
                "GROUP_SIZE_M": 8,
                "num_warps": 4,
            }
            grid = (triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(N, meta["BLOCK_SIZE_N"]), split_k)
            _gemm_mxfp6_native_kernel[grid](
                a,
                b,
                target,
                a_scale,
                b_scale,
                M,
                N,
                K,
                BLOCK_SIZE_M=meta["BLOCK_SIZE_M"],
                BLOCK_SIZE_N=meta["BLOCK_SIZE_N"],
                BLOCK_SIZE_K=meta["BLOCK_SIZE_K"],
                GROUP_SIZE_M=meta["GROUP_SIZE_M"],
                SPLIT_K=split_k,
                A_FORMAT=a_format,
                B_FORMAT=b_format,
                MN_MAJOR=mn_major,
                BLOCKED=blocked,
                num_warps=meta["num_warps"],
                num_stages=1,
            )
        else:
            _launch_full(a, a_scale, b, b_scale, target, split_k, a_format, b_format, mn_major, blocked)
        if split_k > 1:
            _reduce_split_k[(triton.cdiv(M * N, 1024), )](target, out, M * N, split_k, 1024)
        return out
