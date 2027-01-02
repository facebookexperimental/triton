"""gfx950 kernel roles that generated kernels call: GEMM tiles on tlx.ops' mainloops, with FP32 accumulators
returned in registers so a generated epilogue can consume them, and the roles of programs that exchange data with other
ranks (``comm``) through peer-mapped memory.

Cross-program flags and counters live in uncached memory: a flag in cached memory can stay invisible to another XCD
or GPU for milliseconds. They only grow (every call adds one epoch), so nothing has to clear them between calls. An
int32 wraps around after 2**32 steps: waits compare differences, not values."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import tlx
from triton.tlx.ops.kernels.collectives.all_reduce.gfx950 import _barrier, _lane_layout, _peer_bases, _signals
from triton.tlx.ops.kernels.mm import gfx950 as mm

# The wide store layout of a [128, 128] 16-bit quadrant on 8 waves.
STORE_LAYOUT = mm._C_STORE_SIMD_LAYOUT


@triton.jit
def _exp2(x):
    return tl.inline_asm_elementwise("v_exp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rcp(x):
    return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _gauss_tail(t):
    """(``g``, ``r``) with ``g = exp(-t^2 / 2)`` and ``g * r`` the upper tail of the normal distribution at ``t >= 0``,
    to 1.2e-3 relative: ``r`` is a cubic in ``1 / (1 + 0.375 t)`` (minimax over [0, 13])."""
    u = _rcp(1.0 + 0.375 * t)
    return _exp2(t * t * -0.72134752), u * (0.15324587 + u * (0.113626464 + u * 0.233727441))


# Cheap forms of common functions of one bf16 value; ``rewrite.verified_unary`` offers each only after it checked all
# 65536 inputs.
@triton.jit
def gelu(x):
    t = tl.abs(x)
    g, r = _gauss_tail(t)
    # From 14 on the tail is 0 in fp32; at inf it would be inf * 0.
    return tl.where(x > 14.0, x, tl.maximum(x, 0.0) - t * g * r)


@triton.jit
def gelu_grad(x):
    t = tl.abs(x)
    g, r = _gauss_tail(t)
    tail = g * (r - 0.39894228 * t)
    return tl.where(x < 0.0, tail, 1.0 - tail)


@triton.jit
def sigmoid(x):
    return _rcp(1.0 + _exp2(x * -1.44269504))


@triton.jit
def silu(x):
    return x * sigmoid(x)


@triton.jit
def unary_table(X, OUT, FN: tl.constexpr):
    at = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(X + at).to(tl.float32)
    if FN == "gelu_fast":
        y = gelu(x)
    elif FN == "gelu_grad_fast":
        y = gelu_grad(x)
    elif FN == "silu_fast":
        y = silu(x)
    else:
        y = sigmoid(x)
    tl.store(OUT + at, y)


@triton.jit
def xcd_blocks(pid, total):
    """Program ``pid`` runs on XCD ``pid % 8``; give each XCD a contiguous range of the ``total`` tiles, so tiles that
    share operands share an L2."""
    per = (total + 7) // 8
    tall = total % 8
    tall = tl.where(tall == 0, 8, tall)
    xcd = pid % 8
    local = pid // 8
    return tl.where(xcd < tall, xcd * per + local, tall * per + (xcd - tall) * (per - 1) + local)


@triton.jit
def tile_coords(tile, tiles_m, tiles_n, GROUP_M: tl.constexpr):
    """Row and column tile of linear tile ``tile``: groups of ``GROUP_M`` row tiles, rows fastest inside a group."""
    width = GROUP_M * tiles_n
    first = tile // width * GROUP_M
    rows = tl.minimum(tiles_m - first, GROUP_M)
    return first + tile % width % rows, tile % width // rows


# ``getattr``, because a kernel whose source names a global or a class loses Triton's fast launch path.
@triton.constexpr_function
def _lds_layout(operand, block):
    """``matmul_tile``'s LDS layout of a [block / 2, 64] slice of A or a [64, block / 2] slice of B."""
    bases = getattr(mm, f"_{operand}_BASES_{block}")
    shape = [block // 2, 64] if operand == "A" else [64, block // 2]
    return getattr(tlx.padded_shared_layout_encoding, "with_bases")([(512, 16)], bases, shape)


@triton.jit
def lds_tile(A, B, row0, col0, k0, stride_am, stride_bn, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             TAIL_M: tl.constexpr, TAIL_N: tl.constexpr, ready=0, ready_count=0, remote=False,
             READY_STEPS: tl.constexpr = 0):
    """``A[row0 : row0 + BM, k0 : k0 + K] @ B[k0 : k0 + K, col0 : col0 + BN]`` on tlx.ops' direct-to-LDS mainloop, as
    four FP32 quadrants (top-left, bottom-left, top-right, bottom-right). Both operands are K-contiguous; rows and
    columns past ``M`` and ``N`` read valid elements and hold garbage. Base pointers carry the tile origin, so
    offsets stay 32-bit on tensors past 2 GiB. ``ready``, ...: ``matmul_tile``'s wait for rows that still arrive."""
    BK: tl.constexpr = 64
    HM: tl.constexpr = BM // 2
    HN: tl.constexpr = BN // 2
    et: tl.constexpr = A.dtype.element_ty
    a_layout: tl.constexpr = _lds_layout("A", BM)
    b_layout: tl.constexpr = _lds_layout("B", BN)
    a_top_s = tlx.local_alloc((HM, BK), et, 2, layout=a_layout)
    a_bot_s = tlx.local_alloc((HM, BK), et, 2, layout=a_layout)
    b_left_s = tlx.local_alloc((BK, HN), et, 2, layout=b_layout)
    b_right_s = tlx.local_alloc((BK, HN), et, 2, layout=b_layout)
    a_base = A + row0.to(tl.int64) * stride_am + k0
    b_base = B + col0.to(tl.int64) * stride_bn + k0
    ks = tl.arange(0, BK)
    top = tl.arange(0, HM)
    left = tl.arange(0, HN)
    bot = top + HM
    right = left + HN
    if TAIL_M:
        top = tl.where(row0 + top < M, top, 0)
        bot = tl.where(row0 + bot < M, bot, 0)
    if TAIL_N:
        left = tl.where(col0 + left < N, left, 0)
        right = tl.where(col0 + right < N, right, 0)
    a_top = top[:, None] * stride_am + ks[None, :]
    a_bot = bot[:, None] * stride_am + ks[None, :]
    b_left = ks[:, None] + left[None, :] * stride_bn
    b_right = ks[:, None] + right[None, :] * stride_bn
    STEPS: tl.constexpr = K // (2 * BK) * 2
    tl_, bl_, tr_, br_ = mm.matmul_tile(a_base, b_base, a_top_s, a_bot_s, b_left_s, b_right_s, a_top, a_bot, b_left,
                                        b_right, 0, 0, STEPS, 1, 1, BM, BN, BK, ready, ready_count, remote, READY_STEPS)
    if K % (2 * BK) != 0:
        for kk in tl.range(STEPS * BK, K, BK, num_stages=1):
            keep = kk + ks < K
            at = tl.load(a_base + a_top + kk, mask=keep[None, :], other=0.0)
            ab = tl.load(a_base + a_bot + kk, mask=keep[None, :], other=0.0)
            lb = tl.load(b_base + b_left + kk, mask=keep[:, None], other=0.0)
            rb = tl.load(b_base + b_right + kk, mask=keep[:, None], other=0.0)
            tl_ = tl.dot(at, lb, tl_)
            bl_ = tl.dot(ab, lb, bl_)
            tr_ = tl.dot(at, rb, tr_)
            br_ = tl.dot(ab, rb, br_)
    return tl_, bl_, tr_, br_


@triton.jit
def register_tile(A, B, row0, col0, k0, stride_am, stride_ak, stride_bk, stride_bn, M, N, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TAIL_M: tl.constexpr, TAIL_N: tl.constexpr,
                  WIDE_A: tl.constexpr, WIDE_B: tl.constexpr):
    """The same product as one ``[BM, BN]`` FP32 tile on tlx.ops' register mainloop; operands take any strides.
    ``WIDE_A``, ``WIDE_B``: the operand has 2**31 elements or more."""
    rows = tl.arange(0, BM)
    cols = tl.arange(0, BN)
    if TAIL_M:
        rows = tl.where(row0 + rows < M, rows, 0)
    if TAIL_N:
        cols = tl.where(col0 + cols < N, cols, 0)
    k0 = tl.zeros([], tl.int64) + k0
    a_base = A + row0.to(tl.int64) * stride_am + k0 * stride_ak
    b_base = B + col0.to(tl.int64) * stride_bn + k0 * stride_bk
    acc, _ = mm._register_matmul_core(a_base, b_base, b_base, rows, cols, True, N, K, 0, stride_am, stride_ak,
                                      stride_bk, stride_bn, BM, BN, BK, USE_I64_A_OFFSETS=WIDE_A,
                                      USE_I64_B_OFFSETS=WIDE_B)
    return acc


@triton.jit
def enter(SIG_PTRS, COUNTS, rank, W: tl.constexpr):
    """Wait until program ``pid`` of every rank has started this call: what the ranks wrote before it is in memory."""
    count = tl.load(COUNTS + tl.program_id(0))
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 0, count + 1, W, False)
    return count


@triton.jit
def leave(SIG_PTRS, COUNTS, rank, count, W: tl.constexpr):
    """Wait until program ``pid`` of every rank has done its reads, so the next call may overwrite what they read."""
    peer_sig, own = _signals(SIG_PTRS, rank, W)
    _barrier(peer_sig, own, rank, 1, count + 2, W, False)
    tl.store(COUNTS + tl.program_id(0), count + 2)


@triton.jit
def wait_stores(x):
    """Per wave: wait for outstanding global stores (a workgroup barrier alone does not)."""
    return tl.inline_asm_elementwise("s_waitcnt vmcnt(0)", "=v,0", [x], dtype=x.dtype, is_pure=False, pack=1)


@triton.jit
def remote_sum(peers, offs, W: tl.constexpr, BN: tl.constexpr, NW: tl.constexpr):
    """The fp32 sum over the ranks of ``BN`` contiguous BF16 elements at ``offs``. A lane holds one slice of the row and
    loads it from all ``W`` peers at once: one xGMI link moves about 65 GB/s, all seven about 450 GB/s."""
    VEC: tl.constexpr = min(16, BN // (64 * NW))
    layout: tl.constexpr = _lane_layout(W, BN, NW, VEC)
    ptrs = tl.max_contiguous(tl.multiple_of(tlx.require_layout(peers + offs[None, :], layout), [1, 2 * VEC]), [1, VEC])
    return tlx.release_layout(tl.sum(tl.load(ptrs).to(tl.float32), axis=0), relaxed=True)


@triton.jit
def publish(FLAG_PTRS, owner, slot, epoch, x):
    """After write-through stores: once they are in memory, tell ``owner`` that tile ``slot`` of this call is."""
    wait_stores(x)
    tl.debug_barrier()
    flags = tl.load(FLAG_PTRS + owner).to(tl.pointer_type(tl.int32))
    tl.atomic_store(flags + slot, epoch, sem="relaxed", scope="sys")


@triton.jit
def wait_published(flags, epoch, COUNT: tl.constexpr, PAD: tl.constexpr):
    """Spin until the ``COUNT`` flags from ``flags`` on carry this call's epoch."""
    at = tl.arange(0, PAD)
    seen = tl.load(flags + at, volatile=True)
    while tl.min(tl.where(at < COUNT, seen - epoch, 0)) < 0:
        seen = tl.load(flags + at, volatile=True)
    tl.debug_barrier()


@triton.jit
def sum_tiles(OUT, peers, flags, epoch, rows, tiles_m, tiles_n, W: tl.constexpr, COMM: tl.constexpr, BM: tl.constexpr,
              GROUP: tl.constexpr, NW: tl.constexpr):
    """Add up the ranks' ``BM`` x ``BM`` tiles of this rank's ``rows``, each once every rank has published it and in the
    GEMM's tile order. ``peers``: each rank's copy of these rows, contiguous, ``BM * tiles_n`` columns."""
    BLOCK: tl.constexpr = 64 * NW * 8
    lane = tl.arange(0, BLOCK)
    cols = BM * tiles_n
    for t in range(tl.program_id(0), tiles_m * tiles_n, COMM):
        tm, tn = tile_coords(t, tiles_m, tiles_n, GROUP)
        wait_published(flags + (tm * tiles_n + tn) * W, epoch, W, W)
        for sub in range(0, BM * BM, BLOCK):
            r = tm * BM + (sub + lane) // BM
            offs = tl.where(r < rows, r, 0).to(tl.int64) * cols + tn * BM + (sub + lane) % BM
            tl.store(OUT + offs, remote_sum(peers, offs, W, BLOCK, NW).to(tl.bfloat16), mask=r < rows)


@triton.jit
def shard_coords(g, rank, tiles_m, tiles_n, W: tl.constexpr):
    """(rank, row tile, column tile) of tile ``g`` when a GEMM's rows arrive from ``W`` ranks: this rank's own rows,
    which are here already, then row tile by row tile across the peers, in the order ``pull_shards`` fetches them."""
    own = tiles_m * tiles_n
    peers = (W - 1) * tiles_n
    h = tl.maximum(g - own, 0)
    mine = g < own
    q = tl.where(mine, rank, (rank + 1 + h % peers // tiles_n) % W)
    return q, tl.where(mine, g // tiles_n, h // peers), tl.where(mine, g % tiles_n, h % tiles_n)


@triton.jit
def pull_shards(X, BUF_PTRS, base, ready, rank, rows, K: tl.constexpr, W: tl.constexpr, COMM: tl.constexpr,
                BM: tl.constexpr, SEG: tl.constexpr, NW: tl.constexpr, GROUP: tl.constexpr = 1):
    """Copy every peer's ``rows`` x ``K`` shard into its place in ``X`` (this rank's copy of the gathered value, at
    element ``base`` of its symmetric buffer), ``BM`` rows and ``SEG`` columns at a time; the ``COMM`` programs share
    each piece and count themselves into its ``ready`` counter. ``GROUP`` row tiles arrive side by side, segment by
    segment: tiles that run in one wave advance together, and none is left with all of K after the last piece."""
    BLOCK: tl.constexpr = 64 * NW * 8
    SHARE: tl.constexpr = BM // COMM
    SEGS: tl.constexpr = K // SEG
    pid = tl.program_id(0)
    peers = _peer_bases(BUF_PTRS, W) + base
    layout: tl.constexpr = _lane_layout(W, BLOCK, NW, 8)
    q = tl.arange(0, W)[:, None]
    lane = tl.arange(0, BLOCK)[None, :]
    blocks = tl.cdiv(rows, BM)
    for piece in range(0, tl.cdiv(blocks, GROUP) * GROUP * SEGS):
        s = piece // GROUP % SEGS
        b = piece // (GROUP * SEGS) * GROUP + piece % GROUP
        if b < blocks:
            r0 = b * BM + pid * SHARE
            for sub in range(0, SHARE * SEG, BLOCK):
                r = r0 + (sub + lane) // SEG
                offs = tlx.require_layout((q * rows + r).to(tl.int64) * K + s * SEG + (sub + lane) % SEG, layout)
                mask = tlx.require_layout((r < rows) & (q != rank), layout)
                src = tl.max_contiguous(tl.multiple_of(peers + offs, [1, 16]), [1, 8])
                dst = tl.max_contiguous(tl.multiple_of(X + offs, [1, 16]), [1, 8])
                tl.store(dst, tl.load(src, mask=mask), mask=mask)
            wait_stores(tl.arange(0, 64 * NW))
            tl.debug_barrier()
            tl.atomic_add(ready + b * SEGS + s, 1, sem="release", scope="gpu")
