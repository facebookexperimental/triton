"""Ampere (sm80) GEMM for ``tlx.ops.mm``.

Operands are read through explicit strides, so any layout and alignment is
accepted; Triton's software pipeliner turns the loads into a cp.async ring and
prefetches the next K slice's mma.sync fragments, which a hand-written cp.async
loop on this target did not match (184 vs 228 TFLOPS at 128x256x64, 4096^3).

Two schedules fix launches that tile the GPU badly. Below one wave, the K range
is split across CTAs, each writing FP32 partial sums that a second kernel adds
in split order. Past whole waves, stream-K runs those waves data parallel and
spreads the ragged last wave's K blocks evenly over one wave of workers, whose
partials a fixup kernel adds in worker order. Both keep the result independent
of scheduling, but they change the summation order, so a
``BitwiseInvarianceSpec`` that asks for bitwise-stable results turns them off.
A wave-quantization cost model calibrated on A100 ranks the tiles and
schedules. Its estimates can be a few percent off between close candidates, so
the default "curated" space measures its four best, and ten plain tiles and stage
counts, on the first call per shape; "heuristic" takes its first pick without
measuring.

The curated space also measures a TLX kernel with tiles a power-of-two tl.dot
cannot express: cuBLAS's 160x128 and 96x128, and 80x128, which covers 104 of 108
SMs at 1024^3 where 96x128 covers 88. It splits the tile into 16- or 32-row
blocks over one shared B fragment and lays the mma fragments out by hand
(1.12x over the best power-of-two tile at 2048^3 and 1024^3). The same kernel
runs 128x128 for long K loops below one wave, spreading each tile's copy over
its four K slices.
"""

import functools

import torch

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.compiler.errors import CompileTimeAssertionFailure
from triton.runtime.errors import OutOfResources, PTXASError

from ..._catalog import InvalidInput
from ..._invariance import gemm_fixed_split_k


@triton.jit
def _tile_mn(t, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    num_n = tl.cdiv(N, BLOCK_N)
    # Groups of GROUP_M row tiles walk N together, so their B tiles stay in L2.
    group = GROUP_M * num_n
    first_m = (t // group) * GROUP_M
    size_m = tl.minimum(tl.cdiv(M, BLOCK_M) - first_m, GROUP_M)
    return first_m + (t % group) % size_m, (t % group) // size_m


@triton.jit
def _mac(A, B, pid_m, pid_n, k_lo, k_hi, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, BLOCK_M: tl.constexpr,
         BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, NUM_STAGES: tl.constexpr, EVEN_K: tl.constexpr,
         I64: tl.constexpr):
    """The FP32 product of K blocks [k_lo, k_hi) for one output tile."""
    # Rows past M or N wrap onto valid rows: always in bounds, never stored.
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    rk = tl.arange(0, BLOCK_K)
    if I64:
        rm = rm.to(tl.int64)
        rn = rn.to(tl.int64)
        rk = rk.to(tl.int64)
    a_ptrs = A + rm[:, None] * stride_am + (k_lo * BLOCK_K + rk[None, :]) * stride_ak
    b_ptrs = B + (k_lo * BLOCK_K + rk[:, None]) * stride_bk + rn[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in tl.range(k_lo, k_hi, num_stages=NUM_STAGES):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_valid = (kb * BLOCK_K + rk) < K
            a = tl.load(a_ptrs, mask=k_valid[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_valid[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    return acc


@triton.jit
def _store_tile(C, acc, pid_m, pid_n, M, N, stride_cm, stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                I64: tl.constexpr):
    om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (om[:, None] < M) & (on[None, :] < N)
    if I64:
        om = om.to(tl.int64)
        on = on.to(tl.int64)
    tl.store(C + om[:, None] * stride_cm + on[None, :] * stride_cn, acc.to(C.dtype.element_ty), mask=mask)


@triton.jit
def _mm_kernel(A, B, C, Partial, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, dp_tiles,
               sk_iters, sk_total, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               GROUP_M: tl.constexpr, SPLIT_K: tl.constexpr, NUM_STAGES: tl.constexpr, EVEN_K: tl.constexpr,
               I64: tl.constexpr, DIV8: tl.constexpr, STREAM_K: tl.constexpr, MAX_PIECES: tl.constexpr):
    """Programs below `dp_tiles` (all of them without STREAM_K) own a whole tile, or one of its SPLIT_K K ranges.

    With STREAM_K, each later program takes `sk_iters` consecutive K blocks of the remaining tiles' `sk_total`,
    crossing tile boundaries, and writes an FP32 partial per tile it touches for `_stream_k_fixup` to add.
    """
    # DIV8 flags the dims and strides (M, N, K, stride_am, stride_ak, stride_bk, stride_bn) that arrive divided by
    # 8. Multiplying back proves a multiple of 8 that Triton cannot infer from a value like 1000 (it specializes
    # only multiples of 16), so the loads and the edge wrap stay 16-byte vectors.
    if DIV8[0]:
        M = M * 8
    if DIV8[1]:
        N = N * 8
    if DIV8[2]:
        K = K * 8
    if DIV8[3]:
        stride_am = stride_am * 8
    if DIV8[4]:
        stride_ak = stride_ak * 8
    if DIV8[5]:
        stride_bk = stride_bk * 8
    if DIV8[6]:
        stride_bn = stride_bn * 8
    pid = tl.program_id(0)
    blocks = tl.cdiv(K, BLOCK_K)
    if not STREAM_K or pid < dp_tiles:
        pid_m, pid_n = _tile_mn(pid, M, N, BLOCK_M, BLOCK_N, GROUP_M)
        split = tl.program_id(1)
        per_split = tl.cdiv(blocks, SPLIT_K)
        k_lo = split * per_split
        k_hi = tl.minimum(k_lo + per_split, blocks)
        acc = _mac(A, B, pid_m, pid_n, k_lo, k_hi, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, BLOCK_M,
                   BLOCK_N, BLOCK_K, NUM_STAGES, EVEN_K, I64)
        if SPLIT_K == 1:
            _store_tile(C, acc, pid_m, pid_n, M, N, stride_cm, stride_cn, BLOCK_M, BLOCK_N, I64)
        else:
            om = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            mask = (om[:, None] < M) & (on[None, :] < N)
            tl.store(Partial + (split * M + om[:, None]).to(tl.int64) * N + on[None, :], acc, mask=mask)
    else:
        worker = pid - dp_tiles
        it = worker * sk_iters
        it_end = tl.minimum(it + sk_iters, sk_total)
        piece = 0
        offs = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        while it < it_end:
            tile = it // blocks
            k_lo = it - tile * blocks
            k_hi = tl.minimum(blocks, k_lo + it_end - it)
            pid_m, pid_n = _tile_mn(dp_tiles + tile, M, N, BLOCK_M, BLOCK_N, GROUP_M)
            acc = _mac(A, B, pid_m, pid_n, k_lo, k_hi, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, BLOCK_M,
                       BLOCK_N, BLOCK_K, NUM_STAGES, EVEN_K, I64)
            tl.store(Partial + (worker * MAX_PIECES + piece).to(tl.int64) * (BLOCK_M * BLOCK_N) + offs, acc)
            it += k_hi - k_lo
            piece += 1


@triton.jit
def _mm_dp_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                  NUM_STAGES: tl.constexpr, EVEN_K: tl.constexpr, I64: tl.constexpr, DIV8: tl.constexpr):
    """`_mm_kernel` without split-K or stream-K, for the common data-parallel launch.

    The four arguments those schedules need cost a few hundred nanoseconds of launch on a kernel of a few
    microseconds (136x256x128: 8.4 vs 8.0 us), so whole-tile launches use this signature.
    """
    if DIV8[0]:
        M = M * 8
    if DIV8[1]:
        N = N * 8
    if DIV8[2]:
        K = K * 8
    if DIV8[3]:
        stride_am = stride_am * 8
    if DIV8[4]:
        stride_ak = stride_ak * 8
    if DIV8[5]:
        stride_bk = stride_bk * 8
    if DIV8[6]:
        stride_bn = stride_bn * 8
    pid_m, pid_n = _tile_mn(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)
    acc = _mac(A, B, pid_m, pid_n, 0, tl.cdiv(K, BLOCK_K), M, N, K, stride_am, stride_ak, stride_bk, stride_bn, BLOCK_M,
               BLOCK_N, BLOCK_K, NUM_STAGES, EVEN_K, I64)
    _store_tile(C, acc, pid_m, pid_n, M, N, stride_cm, stride_cn, BLOCK_M, BLOCK_N, I64)


@triton.jit
def _stream_k_fixup(Partial, C, M, N, K, stride_cm, stride_cn, dp_tiles, sk_iters, BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, MAX_PIECES: tl.constexpr,
                    FIX_ROWS: tl.constexpr, I64: tl.constexpr):
    """Adds FIX_ROWS rows of a stream-K tile's partials in worker order, so the result never depends on scheduling."""
    tile = tl.program_id(0)
    row0 = tl.program_id(1) * FIX_ROWS
    blocks = tl.cdiv(K, BLOCK_K)
    first = (tile * blocks) // sk_iters
    last = ((tile + 1) * blocks - 1) // sk_iters
    offs = (row0 + tl.arange(0, FIX_ROWS))[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    acc = tl.zeros((FIX_ROWS, BLOCK_N), dtype=tl.float32)
    for worker in range(first, last + 1):
        piece = tile - (worker * sk_iters) // blocks
        acc += tl.load(Partial + (worker * MAX_PIECES + piece).to(tl.int64) * (BLOCK_M * BLOCK_N) + offs)
    pid_m, pid_n = _tile_mn(dp_tiles + tile, M, N, BLOCK_M, BLOCK_N, GROUP_M)
    om = pid_m * BLOCK_M + row0 + tl.arange(0, FIX_ROWS)
    on = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (om[:, None] < M) & (on[None, :] < N)
    if I64:
        om = om.to(tl.int64)
        on = on.to(tl.int64)
    tl.store(C + om[:, None] * stride_cm + on[None, :] * stride_cn, acc.to(C.dtype.element_ty), mask=mask)


@triton.jit
def _reduce_splits(Partial, C, M, N, stride_cm, stride_cn, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # In int64: s * M * N passes 2**31 at M = N = 16384 and split 8, a candidate of the full space.
    mn = tl.cast(M, tl.int64) * N
    mask = offs < mn
    acc = tl.zeros((BLOCK, ), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(Partial + s * mn + offs, mask=mask, other=0.0)
    tl.store(C + (offs // N) * stride_cm + (offs % N) * stride_cn, acc.to(C.dtype.element_ty), mask=mask)


@triton.jit
def _rb_sel(b0, b1, b2, b3, SLOT: tl.constexpr):
    if SLOT == 0:
        return b0
    elif SLOT == 1:
        return b1
    elif SLOT == 2:
        return b2
    else:
        return b3


@triton.jit
def _rb_alloc(SHAPE: tl.constexpr, dtype: tl.constexpr, SB: tl.constexpr, SS: tl.constexpr, SKIP: tl.constexpr, same):
    if SKIP:
        return same
    return tlx.local_alloc(SHAPE, dtype, 1, layout=tlx.swizzled_layout(SB, 3, SS))


@triton.constexpr_function
def _rb_a_layout(rows):
    """The mma.m16n8k16 A fragment of a block: each warp row holds 16 rows, and the warps along N share them. The same
    layout fits a 32-row block viewed as two batches of 16 rows."""
    warps_m = rows // 16
    return tlx.layout(shape=((4, 8, 4 // warps_m, warps_m), (2, 2, 2)), stride=((2, 16, 0, 256), (1, 128, 8)))


@triton.constexpr_function
def _rb_b_layout(rows, block_n, batch_stride=0):
    """The mma.m16n8k16 B fragment: a warp's columns repeat every 8 * warps_n, and the warp rows (or batches) share
    them."""
    warps_m = rows // 16
    warps_n = 4 // warps_m
    return tlx.layout(shape=((4, 8, warps_n, warps_m), (2, 2, block_n // (8 * warps_n))),
                      stride=((2 * block_n, 1, 8, batch_stride), (block_n, 8 * block_n, 8 * warps_n)))


@triton.jit
def _rb_a_frag(buf, r0: tl.constexpr, kk: tl.constexpr, BR: tl.constexpr, A_COL: tl.constexpr):
    view = tlx.local_view(buf, 0)
    if A_COL:
        a = tlx.local_trans(tlx.local_slice(view, [kk * 16, r0], [16, BR]))
    else:
        a = tlx.local_slice(view, [r0, kk * 16], [BR, 16])
    return tlx.local_load(a, layout=_rb_a_layout(BR))


@triton.jit
def _rb_b_frag(buf, kk: tl.constexpr, BLOCK_N: tl.constexpr, BR: tl.constexpr, B_COL: tl.constexpr):
    view = tlx.local_view(buf, 0)
    if B_COL:
        b = tlx.local_trans(tlx.local_slice(view, [0, kk * 16], [BLOCK_N, 16]))
    else:
        b = tlx.local_slice(view, [kk * 16, 0], [16, BLOCK_N])
    return tlx.local_load(b, layout=_rb_b_layout(BR, BLOCK_N))


@triton.jit
def _rb_frags(a0buf, a1buf, bbuf, kk: tl.constexpr, NB: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr,
              A_COL: tl.constexpr, B_COL: tl.constexpr):
    f0 = _rb_a_frag(a0buf, 0, kk, BR, A_COL)
    f1 = _rb_a_frag(a0buf, BR, kk, BR, A_COL)
    if NB >= 4:
        f2 = _rb_a_frag(a0buf, 2 * BR, kk, BR, A_COL)
        f3 = _rb_a_frag(a0buf, 3 * BR, kk, BR, A_COL)
    else:
        f2 = f0
        f3 = f0
    if NB == 4:
        f4 = f0
    else:
        f4 = _rb_a_frag(a1buf, 0, kk, BR, A_COL)
    return f0, f1, f2, f3, f4, _rb_b_frag(bbuf, kk, BLOCK_N, BR, B_COL)


@triton.jit
def _rb_pack(x, K_AXIS: tl.constexpr):
    """Pairs of 16-bit values neighbouring along K as one uint32, so a loop carries a fragment in its registers as they
    are; 16-bit values would be unpacked before the loop's phi and repacked after it (PRMT)."""
    if K_AXIS == 1:
        lo, hi = tl.split(tl.reshape(x, (x.shape[0], x.shape[1] // 2, 2)))
    else:
        lo, hi = tl.split(tl.permute(tl.reshape(x, (x.shape[0] // 2, 2, x.shape[1])), (0, 2, 1)))
    return lo.to(tl.uint16, bitcast=True).to(tl.uint32) | (hi.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)


@triton.jit
def _rb_unpack(q, dtype: tl.constexpr, K_AXIS: tl.constexpr, layout: tl.constexpr):
    lo = (q & 0xFFFF).to(tl.uint16).to(dtype, bitcast=True)
    hi = (q >> 16).to(tl.uint16).to(dtype, bitcast=True)
    if K_AXIS == 1:
        x = tl.reshape(tl.join(lo, hi), (q.shape[0], 2 * q.shape[1]))
    else:
        x = tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (2 * q.shape[0], q.shape[1]))
    return tlx.require_layout(x, layout)


@triton.jit
def _rb_pack_frags(f0, f1, f2, f3, f4, fb):
    return _rb_pack(f0, 1), _rb_pack(f1, 1), _rb_pack(f2, 1), _rb_pack(f3, 1), _rb_pack(f4, 1), _rb_pack(fb, 0)


@triton.jit
def _rb_unpack_frags(q0, q1, q2, q3, q4, qb, dtype: tl.constexpr, BR: tl.constexpr, BLOCK_N: tl.constexpr):
    la: tl.constexpr = _rb_a_layout(BR)
    return (_rb_unpack(q0, dtype, 1, la), _rb_unpack(q1, dtype, 1, la), _rb_unpack(q2, dtype, 1, la),
            _rb_unpack(q3, dtype, 1, la), _rb_unpack(q4, dtype, 1,
                                                     la), _rb_unpack(qb, dtype, 0, _rb_b_layout(BR, BLOCK_N)))


@triton.jit
def _rb_dot(a, b, acc, BR: tl.constexpr, BLOCK_N: tl.constexpr):
    """One block's mma. Accelerate-matmul gives every 2D block 1x4 warps; a 32-row block runs as a batched dot of two
    16-row halves over the same B instead, which gets two warps on the batch and two on N, i.e. 2x2."""
    if BR == 32:
        a = tlx.require_layout(tl.reshape(a, (2, 16, 16)), _rb_a_layout(32))
        b = tl.broadcast_to(tl.reshape(b, (1, 16, BLOCK_N)), (2, 16, BLOCK_N))
        b = tlx.require_layout(b, _rb_b_layout(32, BLOCK_N, 16 * BLOCK_N))
    return tl.dot(a, b, acc)


@triton.jit
def _rb_piece(ptr, buf, c: tl.constexpr, PIECES: tl.constexpr, delta):
    view = tlx.local_view(buf, 0)
    rows: tl.constexpr = view.shape[0] // PIECES
    tlx.async_load(ptr + delta, tlx.local_slice(view, [c * rows, 0], [rows, view.shape[1]]))


@triton.jit
def _rb_load_part(j: tl.constexpr, P, a0buf, bbuf, da, db):
    """Part j of a tile's copy for four 32-row blocks: a quarter of B, and half of A in parts 0 and 2. Part 3 commits
    the group."""
    pb0, pb1, pb2, pb3, pa00, pa01 = P
    if j == 0:
        _rb_piece(pb0, bbuf, 0, 4, db)
        _rb_piece(pa00, a0buf, 0, 2, da)
    elif j == 1:
        _rb_piece(pb1, bbuf, 1, 4, db)
    elif j == 2:
        _rb_piece(pb2, bbuf, 2, 4, db)
        _rb_piece(pa01, a0buf, 1, 2, da)
    else:
        _rb_piece(pb3, bbuf, 3, 4, db)
        tlx.async_load_commit_group()


@triton.jit
def _rb_step(a0buf, a1buf, bbuf, kk: tl.constexpr, LOAD: tl.constexpr, NB: tl.constexpr, BR: tl.constexpr,
             BLOCK_N: tl.constexpr, A_COL: tl.constexpr, B_COL: tl.constexpr, f0, f1, f2, f3, f4, fb, c0, c1, c2, c3,
             c4, PART: tl.constexpr, P, la0, lb, da, db):
    """One K slice's mma per block. With LOAD, the fragments of slice kk come in between, so each block's ldmatrix
    sits next to an mma in the PTX and ptxas interleaves them. Part PART of a tile's copy, if any, follows the second
    block's mma."""
    if LOAD:
        nb = _rb_b_frag(bbuf, kk, BLOCK_N, BR, B_COL)
        n0 = _rb_a_frag(a0buf, 0, kk, BR, A_COL)
    else:
        nb = fb
        n0 = f0
    c0 = _rb_dot(f0, fb, c0, BR, BLOCK_N)
    if LOAD:
        n1 = _rb_a_frag(a0buf, BR, kk, BR, A_COL)
    else:
        n1 = f1
    c1 = _rb_dot(f1, fb, c1, BR, BLOCK_N)
    if PART >= 0:
        _rb_load_part(PART, P, la0, lb, da, db)
    if NB >= 4:
        if LOAD:
            n2 = _rb_a_frag(a0buf, 2 * BR, kk, BR, A_COL)
        else:
            n2 = f2
        c2 = _rb_dot(f2, fb, c2, BR, BLOCK_N)
        if LOAD:
            n3 = _rb_a_frag(a0buf, 3 * BR, kk, BR, A_COL)
        else:
            n3 = f3
        c3 = _rb_dot(f3, fb, c3, BR, BLOCK_N)
    else:
        n2 = f2
        n3 = f3
    if NB == 4:
        n4 = f4
    else:
        if LOAD:
            n4 = _rb_a_frag(a1buf, 0, kk, BR, A_COL)
        else:
            n4 = f4
        c4 = _rb_dot(f4, fb, c4, BR, BLOCK_N)
    return n0, n1, n2, n3, n4, nb, c0, c1, c2, c3, c4


@triton.jit
def _rb_issue(pa0, pa1, pb, a0buf, a1buf, bbuf, kt, k0, stride_ak, stride_bk, BLOCK_K: tl.constexpr, NB: tl.constexpr,
              A_COL: tl.constexpr, B_COL: tl.constexpr, MASKED: tl.constexpr):
    """A whole tile's copy at once. K starts at k0 <= 0, so only the first block, which MASKED zero fills, reaches
    before 0."""
    if MASKED:
        k_ok = kt * BLOCK_K + k0 + tl.arange(0, BLOCK_K) >= 0
        a_ok = k_ok[:, None] if A_COL else k_ok[None, :]
        b_ok = k_ok[None, :] if B_COL else k_ok[:, None]
        tlx.async_load(pa0 + kt * BLOCK_K * stride_ak, tlx.local_view(a0buf, 0), mask=a_ok)
        if NB != 4:
            tlx.async_load(pa1 + kt * BLOCK_K * stride_ak, tlx.local_view(a1buf, 0), mask=a_ok)
        tlx.async_load(pb + kt * BLOCK_K * stride_bk, tlx.local_view(bbuf, 0), mask=b_ok)
    else:
        tlx.async_load(pa0 + kt * BLOCK_K * stride_ak, tlx.local_view(a0buf, 0))
        if NB != 4:
            tlx.async_load(pa1 + kt * BLOCK_K * stride_ak, tlx.local_view(a1buf, 0))
        tlx.async_load(pb + kt * BLOCK_K * stride_bk, tlx.local_view(bbuf, 0))
    tlx.async_load_commit_group()


@triton.jit
def _rb_store(C, acc, r0, on, M, N, stride_cm, stride_cn, BR: tl.constexpr):
    om = r0 + tl.arange(0, BR)
    acc = tl.reshape(acc, (BR, on.shape[0]))
    tl.store(C + om[:, None] * stride_cm + on[None, :] * stride_cn, acc.to(C.dtype.element_ty),
             mask=(om[:, None] < M) & (on[None, :] < N))


@triton.jit
def _rb_rows(base, R: tl.constexpr, M):
    # Rows past M or N wrap onto valid rows: always in bounds, never stored.
    return (base + tl.arange(0, R)) % M


@triton.jit
def _mm_row_blocks_kernel(A, B, C, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                          BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, STAGES: tl.constexpr,
                          A_COL: tl.constexpr, B_COL: tl.constexpr, A0_SB: tl.constexpr, A0_SS: tl.constexpr,
                          A1_SB: tl.constexpr, A1_SS: tl.constexpr, B_SB: tl.constexpr, B_SS: tl.constexpr,
                          DIV8: tl.constexpr, NB: tl.constexpr, BR: tl.constexpr, CARRY: tl.constexpr,
                          PIECES: tl.constexpr, EVEN_K: tl.constexpr):
    """A BLOCK_M = NB * BR tile as NB row blocks of BR rows, each its own dot over one shared B fragment.

    BR=16 places the four warps 1x4 and BR=32 places them 2x2 (see _rb_dot); the hand-laid fragments match.
    A sits in two shared buffers of (NB-1)*BR and BR rows, so the non-power-of-two tiles need no padding (one buffer
    for NB=4). Each operand must have a unit stride. With CARRY, each round of stages ends by loading the next round's
    first fragments, so no ldmatrix waits at the top of the loop; the loop carries them packed (see _rb_pack). With
    PIECES, a tile's copy goes out in four parts, one per K slice, rather than all at once. Without EVEN_K, the partial
    K block goes first.
    """
    if DIV8[0]:
        M = M * 8
    if DIV8[1]:
        N = N * 8
    if DIV8[2]:
        K = K * 8
    if DIV8[3]:
        stride_am = stride_am * 8
    if DIV8[4]:
        stride_ak = stride_ak * 8
    if DIV8[5]:
        stride_bk = stride_bk * 8
    if DIV8[6]:
        stride_bn = stride_bn * 8
    BLOCK_M: tl.constexpr = NB * BR
    A0_ROWS: tl.constexpr = NB * BR if NB == 4 else (NB - 1) * BR
    pid_m, pid_n = _tile_mn(tl.program_id(0), M, N, BLOCK_M, BLOCK_N, GROUP_M)
    m0 = pid_m * BLOCK_M
    n0 = pid_n * BLOCK_N
    # K starts at k0 = K - cdiv(K, BLOCK_K) * BLOCK_K <= 0, so only the prologue's first block needs a mask.
    num_k = tl.cdiv(K, BLOCK_K)
    k0 = 0 if EVEN_K else K - num_k * BLOCK_K
    rk = k0 + tl.arange(0, BLOCK_K)
    rm0 = _rb_rows(m0, A0_ROWS, M)
    rm1 = _rb_rows(m0 + A0_ROWS, BR, M)
    rn = _rb_rows(n0, BLOCK_N, N)
    if A_COL:
        pa0 = A + rk[:, None] * stride_ak + rm0[None, :]
        pa1 = A + rk[:, None] * stride_ak + rm1[None, :]
        A0_SHAPE: tl.constexpr = (BLOCK_K, A0_ROWS)
        A1_SHAPE: tl.constexpr = A0_SHAPE if NB == 4 else (BLOCK_K, BR)
    else:
        pa0 = A + rm0[:, None] * stride_am + rk[None, :]
        pa1 = A + rm1[:, None] * stride_am + rk[None, :]
        A0_SHAPE: tl.constexpr = (A0_ROWS, BLOCK_K)
        A1_SHAPE: tl.constexpr = A0_SHAPE if NB == 4 else (BR, BLOCK_K)
    if B_COL:
        pb = B + rn[:, None] * stride_bn + rk[None, :]
        B_SHAPE: tl.constexpr = (BLOCK_N, BLOCK_K)
    else:
        pb = B + rk[:, None] * stride_bk + rn[None, :]
        B_SHAPE: tl.constexpr = (BLOCK_K, BLOCK_N)
    if PIECES:
        tl.static_assert(NB == 4 and BLOCK_K == 64 and STAGES >= 3, "the copy goes out one part per K slice")
        # Each piece is a row range of its shared buffer: rows of A0 in halves, of B in quarters.
        if A_COL:
            HK: tl.constexpr = BLOCK_K // 2
            pa00 = A + (k0 + tl.arange(0, HK))[:, None] * stride_ak + rm0[None, :]
            pa01 = A + (k0 + HK + tl.arange(0, HK))[:, None] * stride_ak + rm0[None, :]
        else:
            HM: tl.constexpr = A0_ROWS // 2
            pa00 = A + _rb_rows(m0, HM, M)[:, None] * stride_am + rk[None, :]
            pa01 = A + _rb_rows(m0 + HM, HM, M)[:, None] * stride_am + rk[None, :]
        if B_COL:
            QN: tl.constexpr = BLOCK_N // 4
            pb0 = B + _rb_rows(n0, QN, N)[:, None] * stride_bn + rk[None, :]
            pb1 = B + _rb_rows(n0 + QN, QN, N)[:, None] * stride_bn + rk[None, :]
            pb2 = B + _rb_rows(n0 + 2 * QN, QN, N)[:, None] * stride_bn + rk[None, :]
            pb3 = B + _rb_rows(n0 + 3 * QN, QN, N)[:, None] * stride_bn + rk[None, :]
        else:
            QK: tl.constexpr = BLOCK_K // 4
            pb0 = B + (k0 + tl.arange(0, QK))[:, None] * stride_bk + rn[None, :]
            pb1 = B + (k0 + QK + tl.arange(0, QK))[:, None] * stride_bk + rn[None, :]
            pb2 = B + (k0 + 2 * QK + tl.arange(0, QK))[:, None] * stride_bk + rn[None, :]
            pb3 = B + (k0 + 3 * QK + tl.arange(0, QK))[:, None] * stride_bk + rn[None, :]
        P = (pb0, pb1, pb2, pb3, pa00, pa01)
    else:
        P = pa0
    dt: tl.constexpr = A.dtype.element_ty
    # One allocation per slot, so barrier insertion can tell the slot being refilled from the slots being read. NB=4
    # has no small buffer; its slots stand in, unread.
    a00 = _rb_alloc(A0_SHAPE, dt, A0_SB, A0_SS, False, None)
    a01 = _rb_alloc(A0_SHAPE, dt, A0_SB, A0_SS, False, None)
    a02 = _rb_alloc(A0_SHAPE, dt, A0_SB, A0_SS, STAGES < 3, a01)
    a03 = _rb_alloc(A0_SHAPE, dt, A0_SB, A0_SS, STAGES < 4, a02)
    a10 = _rb_alloc(A1_SHAPE, dt, A1_SB, A1_SS, NB == 4, a00)
    a11 = _rb_alloc(A1_SHAPE, dt, A1_SB, A1_SS, NB == 4, a01)
    a12 = _rb_alloc(A1_SHAPE, dt, A1_SB, A1_SS, NB == 4 or STAGES < 3, a02 if NB == 4 else a11)
    a13 = _rb_alloc(A1_SHAPE, dt, A1_SB, A1_SS, NB == 4 or STAGES < 4, a03 if NB == 4 else a12)
    b0 = _rb_alloc(B_SHAPE, dt, B_SB, B_SS, False, None)
    b1 = _rb_alloc(B_SHAPE, dt, B_SB, B_SS, False, None)
    b2 = _rb_alloc(B_SHAPE, dt, B_SB, B_SS, STAGES < 3, b1)
    b3 = _rb_alloc(B_SHAPE, dt, B_SB, B_SS, STAGES < 4, b2)

    # The loop body runs one tile per slot, so each slot is a compile-time buffer.
    num_main = num_k - num_k % STAGES
    KK: tl.constexpr = BLOCK_K // 16
    for i in tl.static_range(STAGES - 1):
        _rb_issue(pa0, pa1, pb, _rb_sel(a00, a01, a02, a03, i), _rb_sel(a10, a11, a12, a13, i),
                  _rb_sel(b0, b1, b2, b3, i), tl.minimum(i, num_k - 1), k0, stride_ak, stride_bk, BLOCK_K, NB, A_COL,
                  B_COL, not EVEN_K)
    tlx.async_load_wait_group(STAGES - 2)
    ACC: tl.constexpr = (BR, BLOCK_N) if BR == 16 else (2, 16, BLOCK_N)
    c0 = tl.zeros(ACC, dtype=tl.float32)
    c1 = tl.zeros(ACC, dtype=tl.float32)
    c2 = tl.zeros(ACC, dtype=tl.float32)
    c3 = tl.zeros(ACC, dtype=tl.float32)
    c4 = tl.zeros(ACC, dtype=tl.float32)
    f0, f1, f2, f3, f4, fb = _rb_frags(a00, a10, b0, 0, NB, BR, BLOCK_N, A_COL, B_COL)
    q0, q1, q2, q3, q4, qb = _rb_pack_frags(f0, f1, f2, f3, f4, fb)
    for g in tl.range(0, num_main, STAGES, num_stages=1):
        if CARRY:
            f0, f1, f2, f3, f4, fb = _rb_unpack_frags(q0, q1, q2, q3, q4, qb, dt, BR, BLOCK_N)
        else:
            f0, f1, f2, f3, f4, fb = _rb_frags(a00, a10, b0, 0, NB, BR, BLOCK_N, A_COL, B_COL)
        for s in tl.static_range(STAGES):
            # Tile t+STAGES-1 refills tile t-1's slot. Past the end it reloads the last tile into a slot nothing reads.
            kt = tl.minimum(g + s + STAGES - 1, num_k - 1)
            la0 = _rb_sel(a00, a01, a02, a03, (s + STAGES - 1) % STAGES)
            la1 = _rb_sel(a10, a11, a12, a13, (s + STAGES - 1) % STAGES)
            lb = _rb_sel(b0, b1, b2, b3, (s + STAGES - 1) % STAGES)
            da = kt * BLOCK_K * stride_ak
            db = kt * BLOCK_K * stride_bk
            if not PIECES:
                _rb_issue(pa0, pa1, pb, la0, la1, lb, kt, k0, stride_ak, stride_bk, BLOCK_K, NB, A_COL, B_COL, False)
            for kk in tl.static_range(KK):
                if kk + 1 < KK:
                    f0, f1, f2, f3, f4, fb, c0, c1, c2, c3, c4 = _rb_step(_rb_sel(a00, a01, a02, a03, s),
                                                                          _rb_sel(a10, a11, a12, a13, s),
                                                                          _rb_sel(b0, b1, b2, b3, s), kk + 1, True, NB,
                                                                          BR, BLOCK_N, A_COL, B_COL, f0, f1, f2, f3, f4,
                                                                          fb, c0, c1, c2, c3, c4, kk if PIECES else -1,
                                                                          P, la0, lb, da, db)
                elif s + 1 < STAGES:
                    # Tile t+1 is the oldest group in flight; with PIECES, tile t+STAGES-1's is not committed yet.
                    tlx.async_load_wait_group(STAGES - 3 if PIECES else STAGES - 2)
                    f0, f1, f2, f3, f4, fb, c0, c1, c2, c3, c4 = _rb_step(_rb_sel(a00, a01, a02, a03, s + 1),
                                                                          _rb_sel(a10, a11, a12, a13, s + 1),
                                                                          _rb_sel(b0, b1, b2, b3, s + 1), 0, True, NB,
                                                                          BR, BLOCK_N, A_COL, B_COL, f0, f1, f2, f3, f4,
                                                                          fb, c0, c1, c2, c3, c4,
                                                                          KK - 1 if PIECES else -1, P, la0, lb, da, db)
                else:
                    # The next round starts at slot 0. Past the last round this reads a slot nothing uses.
                    tlx.async_load_wait_group(STAGES - 3 if PIECES else STAGES - 2)
                    f0, f1, f2, f3, f4, fb, c0, c1, c2, c3, c4 = _rb_step(a00, a10, b0, 0, CARRY, NB, BR, BLOCK_N,
                                                                          A_COL, B_COL, f0, f1, f2, f3, f4, fb, c0, c1,
                                                                          c2, c3, c4, KK - 1 if PIECES else -1, P, la0,
                                                                          lb, da, db)
        q0, q1, q2, q3, q4, qb = _rb_pack_frags(f0, f1, f2, f3, f4, fb)
    # The remaining tiles sit in the leading slots.
    tlx.async_load_wait_group(0)
    for i in tl.static_range(STAGES - 1):
        if num_main + i < num_k:
            for kk in tl.static_range(KK):
                f0, f1, f2, f3, f4, fb = _rb_frags(_rb_sel(a00, a01, a02, a03, i), _rb_sel(a10, a11, a12, a13, i),
                                                   _rb_sel(b0, b1, b2, b3, i), kk, NB, BR, BLOCK_N, A_COL, B_COL)
                f0, f1, f2, f3, f4, fb, c0, c1, c2, c3, c4 = _rb_step(a00, a10, b0, 0, False, NB, BR, BLOCK_N, A_COL,
                                                                      B_COL, f0, f1, f2, f3, f4, fb, c0, c1, c2, c3, c4,
                                                                      -1, P, a00, b0, 0, 0)
    on = n0 + tl.arange(0, BLOCK_N)
    _rb_store(C, c0, m0, on, M, N, stride_cm, stride_cn, BR)
    _rb_store(C, c1, m0 + BR, on, M, N, stride_cm, stride_cn, BR)
    if NB >= 4:
        _rb_store(C, c2, m0 + 2 * BR, on, M, N, stride_cm, stride_cn, BR)
        _rb_store(C, c3, m0 + 3 * BR, on, M, N, stride_cm, stride_cn, BR)
    if NB != 4:
        _rb_store(C, c4, m0 + A0_ROWS, on, M, N, stride_cm, stride_cn, BR)


def _config(block_m, block_n, block_k, stages, warps, split_k=1, stream_k=False):
    return triton.Config(
        {
            "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k, "NUM_STAGES": stages, "SPLIT_K": split_k,
            "STREAM_K": stream_k
        }, num_warps=warps, num_stages=stages)


def _row_block_config(blocks, rows, block_k, stages, carry, pieces=False):
    """A `_mm_row_blocks_kernel` config: `blocks` row blocks of `rows` rows, 128 columns, four warps."""
    config = _config(blocks * rows, 128, block_k, stages, 4)
    config.kwargs["ROW_BLOCK"] = rows
    config.kwargs["CARRY"] = carry
    config.kwargs["PIECES"] = pieces
    return config


# (row blocks, rows per block, BLOCK_K, stages, carry[, pieces]), each measured best somewhere on A100: 160x128x32 at
# 2048^3, 96x128x32 (two CTAs per SM) at 512x4096x1024 and 1000^2, 80x128 at 1024^3, and 128x128x64 on long K loops
# below one wave (706x2048x7040: 98.4 us, cuBLAS 96.9, the pipelined kernel 103.0). Carrying the first fragments
# across the loop is faster for all of them but 80x128x32 at 2048^3 (94.5 vs 86.1 us), so that tile comes both ways;
# copying in pieces pays only for 128x128x64.
_ROW_BLOCK_TILES = (
    (5, 32, 32, 4, True),
    (3, 32, 32, 4, True),
    (5, 16, 32, 4, True),
    (5, 16, 32, 4, False),
    (5, 16, 64, 3, True),
    (4, 32, 64, 4, True, True),
)


def _row_blocks_ok(a, b, out):
    """Whether `_mm_row_blocks_kernel` can take these operands: it has no 64-bit offsets and only 16-byte cp.async,
    so each operand needs an aligned base, a unit stride, and its unit-stride extent and other stride multiples of 8
    (the edge wrap and the partial K block keep whole vectors only then)."""
    if (a.data_ptr() | b.data_ptr()) % 16:
        return False
    for t in (a, b):
        unit = 1 if t.stride(1) == 1 else 0 if t.stride(0) == 1 else None
        if unit is None or t.shape[unit] % 8 or t.stride(1 - unit) % 8:
            return False
    m, k = a.shape
    n = b.shape[1]
    return max(
        (rows + 256) * abs(s0) + (cols + 256) * abs(s1)
        for (rows, cols), (s0, s1) in (((m, k), a.stride()), ((k, n), b.stride()), ((m, n), out.stride()))) < 2**31


def _row_block_configs(k, row_blocks_ok):
    # A partial K block runs first. Unless K is a multiple of 16 that shifts the 16-wide mma steps, so the sums would
    # round differently from the other kernels' and break bitwise invariance across their picks.
    if not row_blocks_ok or k % 16:
        return []
    return [_row_block_config(*tile) for tile in _ROW_BLOCK_TILES]


def _swizzle(contig):
    """The CuTe Swizzle<B, 3, S> bits for a shared tile whose contiguous extent is `contig` halves."""
    bits = contig.bit_length() - 4
    return min(3, bits), max(3, bits)


_TILES = (
    (128, 256, 64, 3, 8),
    (256, 128, 64, 3, 8),
    (128, 128, 32, 5, 4),
    (128, 128, 64, 4, 4),
    (64, 256, 32, 4, 4),
    (256, 64, 32, 4, 4),
    (64, 128, 64, 4, 4),
    (64, 128, 32, 4, 4),
    (128, 64, 64, 4, 4),
    (128, 64, 32, 4, 4),
    (64, 64, 64, 5, 4),
    (32, 128, 128, 3, 4),
    (16, 256, 64, 4, 4),
    (16, 128, 128, 4, 4),
    (16, 64, 256, 3, 4),
)
_SPLITS = (1, 2, 3, 4, 6, 8, 12, 16)


def _div8(shape, strides):
    """Whether a row- or column-major operand's unit-stride extent and other stride are multiples of 8 but not of
    16, where the kernel must be told the multiple of 8 explicitly."""
    unit = 1 if strides[1] == 1 else 0 if strides[0] == 1 else None
    if unit is None:
        return False
    extent, stride = shape[unit], strides[1 - unit]
    return extent % 8 == 0 and stride % 8 == 0 and (extent % 16 or stride % 16) != 0


@functools.lru_cache(maxsize=None)
def _num_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _fits(tile, m):
    block_m = tile[0]
    # Short-M tiles only pay below 64 rows; tall tiles waste most of a short M.
    return block_m <= max(16, triton.next_power_of_2(m)) and (block_m >= 64 or m <= 64)


# Measured on A100 at 8192^3: TFLOPS with every SM full, and CTAs per SM (registers and shared memory).
_TILE_PERF = {
    (128, 256, 64, 3, 8): (233, 1),
    (256, 128, 64, 3, 8): (234, 1),
    (128, 128, 32, 5, 4): (221, 2),
    (128, 128, 64, 4, 4): (217, 1),
    (64, 256, 32, 4, 4): (191, 2),
    (256, 64, 32, 4, 4): (189, 2),
    (64, 128, 64, 4, 4): (172, 2),
    (64, 128, 32, 4, 4): (171, 3),
    (128, 64, 64, 4, 4): (175, 2),
    (128, 64, 32, 4, 4): (170, 3),
    (64, 64, 64, 5, 4): (139, 2),
}
# A tail wave that leaves one CTA per SM runs faster than a full wave when CTAs normally share an SM.
# A wave that leaves one CTA per SM, relative to a full wave, for tiles that normally share an SM. After whole waves
# it overlaps their stragglers (fit to 2048^3 at 128x128x32, whose 40-CTA tail adds a third of a wave); a launch
# under one wave has nothing to overlap, and a lone CTA is at most twice as fast as one of two sharing an SM.
_TAIL_TIME = {1: 1.0, 2: 0.35, 3: 0.3}
_SUB_WAVE_TIME = {1: 1.0, 2: 0.55, 3: 0.4}
_DRAM_BYTES_PER_S = 1.3e12
# Launching the fixup kernel and waiting for its first loads, measured at about 6us on A100.
_FIXUP_SECONDS = 6e-6
_CTA_OVERHEAD_K = 128
# Below this many K blocks per CTA, a 5-stage tile runs as fast or faster with 4 stages.
_DEEP_PIPELINE_BLOCKS = 32
_STREAM_K_MAX_TAIL = 0.75
_STREAM_K_MAX_WAVES = 3


def _ctas_per_sm(block_m, block_n, block_k, warps):
    # Ignores the stage count: the 4-stage form of a 5-stage tile uses less shared memory, so fits as many CTAs.
    return next(per_sm for tile, (_, per_sm) in _TILE_PERF.items()
                if (*tile[:3], tile[4]) == (block_m, block_n, block_k, warps))


def _cost(m, n, k, tile, split, sms):
    """Estimated seconds: whole waves, a possibly lighter tail wave, and the split partials' round trip."""
    block_m, block_n, block_k = tile[:3]
    tflops, per_sm = _TILE_PERF[tile]
    ctas = triton.cdiv(m, block_m) * triton.cdiv(n, block_n) * split
    # Filling the pipeline and storing the tile cost about as much as 128 more K per CTA, whatever BLOCK_K.
    k_per_split = triton.cdiv(triton.cdiv(k, block_k), split) * block_k + _CTA_OVERHEAD_K
    wave = 2 * block_m * block_n * k_per_split / (tflops * 1e12 / (sms * per_sm))
    full, tail = divmod(ctas, sms * per_sm)
    seconds = full * wave
    if tail:
        lone = _TAIL_TIME[per_sm] if full else _SUB_WAVE_TIME[per_sm]
        seconds += wave * (lone if tail <= sms else 1.0)
    if split > 1:
        seconds += split * m * n * 8 / _DRAM_BYTES_PER_S + 4e-6
    return seconds


def _stream_k_cost(m, n, k, tile, sms):
    """Whole data-parallel waves, then the remaining tiles' K blocks spread evenly over one wave of workers."""
    block_m, block_n, block_k = tile[:3]
    tflops, per_sm = _TILE_PERF[tile]
    slots = sms * per_sm
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    blocks = triton.cdiv(k, block_k)
    rest = tiles % slots
    # Below one whole data-parallel wave, workers start at scattered K offsets and the A and B panels stop sharing
    # L2 (149 vs 187 TFLOPS split-K at 706x2560x20992); split-K serves those launches.
    if rest == 0 or tiles < slots:
        return None
    # A nearly full last wave, or one behind many whole waves, wastes too little for the fixup to pay for; there the
    # data-parallel launch also wins the curated measurement more reliably (8192^3).
    if rest > _STREAM_K_MAX_TAIL * slots or tiles // slots > _STREAM_K_MAX_WAVES:
        return None
    seconds_per_block = 2 * block_m * block_n * block_k / (tflops * 1e12 / slots)
    overhead_blocks = _CTA_OVERHEAD_K / block_k
    seconds = (tiles // slots) * (blocks + overhead_blocks) * seconds_per_block
    sk_iters = triton.cdiv(rest * blocks, slots)
    # A worker usually touches two tiles, refilling the pipeline for each.
    seconds += (sk_iters + (triton.cdiv(sk_iters, blocks) + 1) * overhead_blocks) * seconds_per_block
    # Each tile is cut into this many pieces, each an FP32 partial written once and read back by the fixup kernel.
    pieces_per_tile = triton.cdiv(blocks, sk_iters) + 1
    return seconds + 2 * rest * block_m * block_n * 4 * pieces_per_tile / _DRAM_BYTES_PER_S + _FIXUP_SECONDS


def _with_stage_variants(tile, blocks_per_cta):
    """A 5-stage tile and its 4-stage form, the better guess first: a short K loop cannot use the fifth stage."""
    if tile[3] != 5:
        return [tile]
    shallow = tile[:3] + (4, ) + tile[4:]
    return [shallow, tile] if blocks_per_cta < _DEEP_PIPELINE_BLOCKS else [tile, shallow]


@functools.lru_cache(maxsize=4096)
def _ranked(m, n, k, sms, max_split=None):
    """Every candidate config, cheapest first by the cost model."""
    splits = [s for s in _SPLITS if max_split is None or s <= max_split]
    if m <= 32:
        # Short M is bandwidth bound: tiles stream B, and only a launch far below the SM count splits K. The rule's
        # pick leads; the other short tiles follow for the curated space to measure.
        short = ([(16, 256, 64, 4, 4), (16, 64, 256, 3, 4), (16, 128, 128, 4, 4),
                  (32, 128, 64, 4, 4)] if m <= 16 else [(32, 128, 128, 3, 4), (32, 128, 64, 4, 4)])
        if m <= 16 and n < 8192:
            short = short[1:2] + short[:1] + short[2:]
        out = []
        for tile in short:
            tiles = triton.cdiv(m, tile[0]) * triton.cdiv(n, tile[1])
            split = 1
            if tiles < 32:
                split = min(sms // tiles, triton.cdiv(k, tile[2]) // 4)
            split = max([s for s in splits if s <= max(split, 1)])
            out += [_config(*tile, split_k=split)] + ([_config(*tile)] if split > 1 else [])
        return tuple(out)
    scored = []
    for tile in _TILE_PERF:
        for split in splits:
            if split > 1 and triton.cdiv(k, tile[2]) < 4 * split:
                continue
            scored.append((_cost(m, n, k, tile, split, sms), tile, split, False))
        # Stream-K also reorders the K sum, so a bitwise-invariance spec rules it out with splitting.
        cost = _stream_k_cost(m, n, k, tile, sms) if max_split is None else None
        if cost is not None:
            scored.append((cost, tile, 1, True))
    scored.sort(key=lambda entry: entry[0])
    out = []
    for _, tile, split, stream_k in scored:
        for variant in _with_stage_variants(tile, triton.cdiv(triton.cdiv(k, tile[2]), split)):
            out.append(_config(*variant, split_k=split, stream_k=stream_k))
    return tuple(out)


def heuristic_config(m, n, k, sms, max_split=None):
    """One config chosen from the shape alone, by a wave-quantization cost model calibrated on A100."""
    return _ranked(m, n, k, sms, max_split)[0]


def _candidates(m, n, k, max_split, row_blocks_ok=False):
    out = _row_block_configs(k, row_blocks_ok) if m > 32 else []
    for tile in _TILES:
        if not _fits(tile, m):
            continue
        for split in _SPLITS:
            if (max_split is not None and split > max_split) or triton.cdiv(k, tile[2]) < 4 * split:
                continue
            out.append(_config(*tile, split_k=split))
        if max_split is None and tile in _TILE_PERF:
            out.append(_config(*tile, stream_k=True))
    return out or [_config(*_TILES[2])]


@functools.lru_cache(maxsize=4096)
def _plan(m, n, k, a_strides, b_strides, out_strides, config_key, sms):
    """Everything a launch needs for one shape, layout and config, including Triton's per-grid launchers: small
    GEMMs are launch bound, and a cached launcher skips most of the JIT dispatch (14 vs 23 us of CPU per launch)."""
    kw, num_warps, num_stages = dict(config_key[0]), config_key[1], config_key[2]
    row_block = kw.pop("ROW_BLOCK", 0)
    carry = kw.pop("CARRY", False)
    pieces = kw.pop("PIECES", False)
    stream_k = kw.pop("STREAM_K")
    block_m, block_n, block_k, split = kw["BLOCK_M"], kw["BLOCK_N"], kw["BLOCK_K"], kw["SPLIT_K"]
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    blocks = triton.cdiv(k, block_k)
    # Stream-K: whole waves of tiles run data parallel; one wave of workers shares the rest's K blocks.
    dp_tiles, sk_iters, sk_total, workers, max_pieces = tiles, 0, 0, 0, 1
    if stream_k:
        slots = sms * _ctas_per_sm(block_m, block_n, block_k, num_warps)
        rest = tiles % slots
        if rest:
            dp_tiles = tiles - rest
            sk_total = rest * blocks
            workers = slots
            sk_iters = triton.cdiv(sk_total, workers)
            max_pieces = triton.cdiv(sk_iters, blocks) + 1
    # The largest element offset any operand reaches, plus a tile of slack for the wrapped rows and the K tail.
    extent = max((rows + 256) * abs(s0) + (cols + 256) * abs(s1)
                 for (rows, cols), (s0, s1) in (((m, k), a_strides), ((k, n), b_strides), ((m, n), out_strides)))
    i64 = extent >= 2**31
    # An operand whose unit-stride extent and other stride are multiples of 8 (but not both of 16) passes them
    # divided by 8; K may be named by both operands and is divided once.
    div8 = [False] * 7
    for shape, strides, (dim_rows, dim_cols, stride_rows, stride_cols) in (((m, k), a_strides, (0, 2, 3, 4)),
                                                                           ((k, n), b_strides, (2, 1, 5, 6))):
        if _div8(shape, strides):
            row_major = strides[1] == 1
            div8[dim_cols if row_major else dim_rows] = True
            div8[stride_rows if row_major else stride_cols] = True
    values = [m, n, k, *a_strides, *b_strides]
    args = (*(v // 8 if d else v for v, d in zip(values, div8)), *out_strides)
    if row_block:
        a_col, b_col = a_strides[1] != 1, b_strides[1] != 1
        assert not i64 and (not a_col or a_strides[0] == 1) and (not b_col or b_strides[0] == 1)
        blocks = block_m // row_block
        a0_rows = block_m if blocks == 4 else block_m - row_block
        a0_sb, a0_ss = _swizzle(a0_rows if a_col else block_k)
        a1_sb, a1_ss = (a0_sb, a0_ss) if blocks == 4 else _swizzle(row_block if a_col else block_k)
        b_sb, b_ss = _swizzle(block_k if b_col else block_n)
        constexprs = dict(BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, STAGES=kw["NUM_STAGES"], A_COL=a_col,
                          B_COL=b_col, A0_SB=a0_sb, A0_SS=a0_ss, A1_SB=a1_sb, A1_SS=a1_ss, B_SB=b_sb, B_SS=b_ss,
                          DIV8=tuple(div8), NB=blocks, BR=row_block, CARRY=carry, PIECES=pieces,
                          EVEN_K=k % block_k == 0, num_warps=num_warps, num_stages=1)
        main = _mm_row_blocks_kernel[(tiles, )]
        rb_main = lambda a, b, out, partial, *rest, **kw_: main(a, b, out, *rest, **kw_)
        return rb_main, args, constexprs, None, None
    if split == 1 and not workers:
        constexprs = dict(BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, NUM_STAGES=kw["NUM_STAGES"],
                          DIV8=tuple(div8), GROUP_M=8, EVEN_K=k % block_k == 0, I64=i64, num_warps=num_warps,
                          num_stages=num_stages)
        main = _mm_dp_kernel[(tiles, )]
        dp_main = lambda a, b, out, partial, *rest, **kw_: main(a, b, out, *rest, **kw_)
        return dp_main, args, constexprs, None, None
    args = (*args, dp_tiles, sk_iters, sk_total)
    constexprs = dict(kw, DIV8=tuple(div8), GROUP_M=8, EVEN_K=k % block_k == 0, I64=i64, STREAM_K=workers > 0,
                      MAX_PIECES=max_pieces, num_warps=num_warps, num_stages=num_stages)
    main = _mm_kernel[(dp_tiles + workers, split)]
    partial_shape, after = None, None
    if split > 1:
        partial_shape = (split, m, n)
        block = 1024
        reduce = _reduce_splits[(triton.cdiv(m * n, block), )]
        after = lambda partial, out: reduce(partial, out, m, n, *out.stride(), SPLIT_K=split, BLOCK=block, num_warps=4)
    elif workers:
        partial_shape = (workers * max_pieces, block_m * block_n)
        fix_rows = min(32, block_m)
        fixup = _stream_k_fixup[(tiles - dp_tiles, block_m // fix_rows)]
        after = lambda partial, out: fixup(partial, out, m, n, k, *out.stride(
        ), dp_tiles, sk_iters, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, MAX_PIECES=max_pieces,
                                           FIX_ROWS=fix_rows, I64=i64, num_warps=4)
    return main, args, constexprs, partial_shape, after


def _launch(a, b, out, config, strides=None):
    m, k = a.shape
    a_strides, b_strides, out_strides = strides or (a.stride(), b.stride(), out.stride())
    main, args, constexprs, partial_shape, after = _plan(m, b.shape[1], k, a_strides, b_strides, out_strides,
                                                         _key(config), _num_sms(a.device))
    partial = out if partial_shape is None else torch.empty(partial_shape, device=a.device, dtype=torch.float32)
    main(a, b, out, partial, *args, **constexprs)
    if after is not None:
        after(partial, out)
    return out


# The cost model's top picks, measured on the first call per shape: its estimates can be a few percent off between
# close candidates, which a short autotune settles.
_CURATED = 4
# Plain data-parallel tiles the curated space always measures too. The 3-stage forms take a quarter less shared
# memory, which fits a second CTA on an SM for 128x128x64 and 64x128x64: on short K loops that beats the deeper
# pipeline (706x20992x256: 1.12x over 4 stages), and stock Triton's single stage count per tile misses it. A 6-stage
# 64x64x64 hides the latency of long, narrow K loops (64x4096x4096: 1.29x over 4 stages).
_CANONICAL = (
    (128, 256, 64, 3, 8),
    (128, 128, 32, 4, 4),
    (128, 128, 64, 4, 4),
    (64, 128, 32, 4, 4),
    (128, 64, 64, 4, 4),
    (128, 128, 64, 3, 4),
    (128, 128, 32, 3, 4),
    (64, 128, 64, 3, 4),
    (64, 128, 32, 3, 4),
    (64, 64, 64, 6, 4),
)
# Outputs this small finish in a few microseconds; their curated space also measures these tiles.
_SMALL_OUTPUT = 512 * 512
_SMALL_TILES = ((16, 64, 256, 3, 4), (32, 128, 64, 4, 4), (64, 32, 32, 5, 2), (32, 64, 32, 5, 2), (64, 64, 64, 3, 4))
_TUNED = {}


def _curated(m, n, k, sms, max_split, row_blocks_ok=False):
    # Short M has only a handful of candidates; measure them all.
    configs = list(_ranked(m, n, k, sms, max_split)[:None if m <= 32 else _CURATED])
    if m > 32:
        configs += [_config(*tile) for tile in _CANONICAL] + _row_block_configs(k, row_blocks_ok)
    if m * n <= _SMALL_OUTPUT:
        # A few-microsecond launch from cold L2 rewards the smallest tiles, which spread it over the most SMs.
        configs += [_config(*tile) for tile in _SMALL_TILES]
    seen = set()
    return [c for c in configs if not (_key(c) in seen or seen.add(_key(c)))]


def _key(config):
    # Configs come from cached rankings and tuning results, so the key is computed once per object.
    key = getattr(config, "_sm80_key", None)
    if key is None:
        key = (tuple(sorted(config.kwargs.items())), config.num_warps, config.num_stages)
        config._sm80_key = key
    return key


def _tuned(a, b, out, space, max_split, strides=None):
    m, k = a.shape
    n = b.shape[1]
    # The shape and strides are in the key already; only the bases' alignment can change what row blocks accept.
    aligned = (a.data_ptr() | b.data_ptr()) % 16 == 0
    key = (space, m, n, k, *(strides or (a.stride(), b.stride(), out.stride())), a.dtype, max_split, aligned)
    if key not in _TUNED:
        row_blocks_ok = aligned and _row_blocks_ok(a, b, out)
        if space == "full":
            configs = _candidates(m, n, k, max_split, row_blocks_ok)
        else:
            configs = _curated(m, n, k, _num_sms(a.device), max_split, row_blocks_ok)

        errors = []

        def measure(config):
            # The median, not the mean, so one slow sample cannot reorder candidates a few percent apart. As in
            # Triton's autotuner, a candidate that cannot run here (too much shared memory, or split-K partials that
            # do not fit) is skipped rather than failing the call.
            try:
                return triton.testing.do_bench(lambda: _launch(a, b, out, config), warmup=5, rep=50,
                                               return_mode="median")
            except (OutOfResources, CompileTimeAssertionFailure, PTXASError, torch.OutOfMemoryError) as e:
                errors.append(e)
                return float("inf")

        timings = {config: measure(config) for config in configs}
        if len(errors) == len(configs):
            raise errors[-1]
        # Re-measure the three fastest: on a few-microsecond GEMM the first pass alone can misorder them.
        for config in sorted(timings, key=timings.get)[:3]:
            timings[config] = min(timings[config], measure(config))
        _TUNED[key] = min(timings, key=timings.get)
    return _TUNED[key]


def mm(a, b, *, out=None, space="curated", invariance=None, b_static=False):
    """``a @ b`` on sm80; inputs are validated by ``tlx.ops.mm``.

    "heuristic" takes the cost model's pick without measuring; "curated" (the default) measures its four best, the
    `_CANONICAL` tiles and the `_ROW_BLOCK_TILES` on the first call per shape; "full" measures every candidate.
    """
    if space not in ("heuristic", "curated", "full"):
        raise InvalidInput(f"sm80 mm does not provide search space {space!r}; it offers 'heuristic', 'curated' and "
                           "'full'")
    m, k = a.shape
    n = b.shape[1]
    if out is None:
        out = a.new_empty((m, n))
    elif out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device:
        raise InvalidInput(f"sm80 mm out must be a {(m, n)} {a.dtype} tensor on {a.device}")
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    max_split = gemm_fixed_split_k(invariance)
    strides = (a.stride(), b.stride(), out.stride())
    if space == "heuristic":
        config = heuristic_config(m, n, k, _num_sms(a.device), max_split)
    else:
        config = _tuned(a, b, out, space, max_split, strides)
    return _launch(a, b, out, config, strides)
