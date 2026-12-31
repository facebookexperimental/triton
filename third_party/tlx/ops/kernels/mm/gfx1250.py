"""Decode-width ``a @ b`` on gfx1250: BF16, ``M <= 64``, ``b`` the transpose of a row-major ``[N, K]`` weight.

At these widths the GEMM streams the weight once and is bound by that read, so the kernel is built around it:

- One program per (N tile, K split) feeds an ``NB``-deep LDS ring with TDM loads of the x and weight tiles, ``NB - 1``
  K blocks in flight while one is consumed by WMMA on a fixed warp grid. Weight loads are streaming (``.cs``).
- ``ADV``: each program clamps its x and weight descriptors once at its own corner and advances them by ``BK`` per
  refill, instead of clamping a descriptor from the operand base for every load.
- ``CLUSTER > 1``: the programs of a cluster share the x tile through one multicast fused TDM load (``FUSED``).
- Split-K is reduced in the same launch: every split writes its FP32 partial, bumps the tile's counter, and the last
  split to arrive sums the partials in split order and stores the tile, so the result does not depend on arrival
  order. The counters reset themselves, so one zeroed array per device and stream serves every launch.
- ``VEC > 0`` stores straight from the WMMA accumulator layout with buffer ops, ``VEC`` elements per lane; ``VEC == 0``
  converts the accumulator to a blocked layout first.
- Wide-N shapes can instead take ``_subtiled_mm_kernel``: an N tile of up to three power-of-two sub-tiles, so each x
  tile in LDS feeds three times as many columns.

Configs come from tables measured on decode shapes, bucketed by M; other shapes get a heuristic config. The schedule
(tile, split) changes with the M bucket, so results are not invariant across M.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import torch

import triton
import triton.language as tl
from triton.language.extra import tlx
from triton.tlx.ops import InvalidInput

MAX_M = 64
K_ALIGN = 128
_M_BUCKETS = (1, 4, 8, 16, 32, 64)


class _Plan(NamedTuple):
    BM: int
    BN: int
    BK: int
    SK: int  # K splits
    NB: int  # LDS ring depth
    WM: int  # warp grid
    WN: int
    PADK: int  # LDS row padding, elements
    ADV: int  # descriptors clamped once per program, then advanced by BK
    FUSED: int  # x and weight in one fused TDM load (needs ADV)
    CLUSTER: int
    CB: int  # cluster barrier before each refill
    VEC: int
    UNROLL: int  # fully unrolled K loop
    WPE: int  # waves_per_eu, 0 = compiler default
    WQ: int  # enable_wmma_queuing
    SCHED: str  # amdgpu-sched-strategy, "" = compiler default


def _c(m, *fields):
    return m, _Plan(*fields)


# (N, K) -> ((largest M, plan), ...), measured with cold weights under CUDA graph replay.
_TABLE = {
    (2304, 8192): (
        _c(1, 16, 32, 512, 1, 5, 1, 2, 8, 1, 0, 1, 0, 8, 1, 1, 1, ''),
        _c(4, 16, 32, 512, 1, 5, 1, 2, 8, 1, 0, 1, 0, 8, 1, 2, 1, ''),
        _c(8, 16, 32, 512, 1, 5, 1, 2, 0, 0, 0, 1, 0, 8, 0, 2, 1, ''),
        _c(16, 16, 32, 512, 1, 5, 1, 2, 8, 0, 0, 1, 0, 8, 0, 0, 1, ''),
        _c(32, 32, 32, 512, 1, 4, 2, 1, 0, 1, 1, 4, 0, 1, 0, 2, 1, ''),
        _c(64, 64, 64, 256, 2, 4, 2, 2, 0, 1, 1, 4, 0, 8, 1, 0, 1, ''),
    ),
    (8192, 1024): (
        _c(1, 16, 32, 128, 1, 8, 1, 2, 8, 0, 0, 1, 0, 8, 0, 2, 0, ''),
        _c(4, 16, 32, 256, 1, 4, 1, 2, 8, 0, 0, 1, 0, 1, 0, 2, 0, ''),
        _c(8, 16, 32, 256, 1, 4, 1, 2, 8, 0, 0, 1, 0, 1, 1, 0, 1, ''),
        _c(16, 16, 32, 256, 1, 4, 1, 2, 0, 0, 0, 1, 0, 8, 0, 0, 0, ''),
        _c(32, 32, 32, 128, 1, 6, 1, 2, 0, 1, 1, 4, 0, 8, 0, 0, 1, ''),
        _c(64, 64, 64, 128, 1, 4, 1, 2, 0, 1, 1, 4, 1, 8, 0, 0, 1, ''),
    ),
    (4608, 8192): (
        _c(1, 16, 16, 256, 1, 6, 1, 1, 8, 0, 0, 1, 0, 1, 0, 2, 0, ''),
        _c(4, 16, 32, 256, 1, 5, 1, 1, 0, 0, 0, 1, 0, 8, 0, 1, 1, ''),
        _c(8, 16, 64, 256, 1, 6, 1, 4, 0, 1, 1, 4, 0, 8, 0, 0, 0, 'max-ilp'),
        _c(16, 16, 64, 256, 1, 6, 1, 4, 8, 1, 1, 4, 0, 1, 0, 0, 0, 'max-ilp'),
        _c(32, 32, 64, 256, 1, 5, 1, 4, 0, 1, 1, 4, 0, 8, 1, 2, 1, ''),
        _c(64, 64, 64, 256, 1, 4, 2, 2, 0, 1, 1, 4, 0, 0, 1, 0, 1, 'max-ilp'),
    ),
    (8192, 4096): (
        _c(1, 16, 32, 128, 1, 8, 1, 2, 8, 0, 0, 1, 0, 1, 0, 2, 0, ''),
        _c(4, 16, 32, 128, 1, 8, 1, 2, 8, 0, 0, 1, 0, 8, 0, 0, 0, ''),
        _c(8, 16, 64, 128, 1, 7, 1, 4, 0, 1, 0, 1, 0, 8, 1, 0, 0, ''),
        _c(16, 16, 64, 128, 1, 7, 1, 4, 0, 1, 1, 2, 0, 8, 0, 2, 1, ''),
        _c(32, 32, 128, 128, 1, 6, 1, 4, 8, 1, 1, 4, 0, 1, 1, 0, 1, ''),
        _c(64, 64, 64, 128, 1, 4, 2, 1, 0, 1, 0, 1, 0, 8, 1, 1, 1, 'max-ilp'),
    ),
    (25256, 8192): (
        _c(1, 16, 32, 128, 1, 2, 1, 1, 8, 0, 0, 1, 0, 8, 1, 0, 1, 'max-ilp'),
        _c(4, 16, 32, 128, 1, 2, 1, 1, 8, 0, 0, 1, 0, 8, 0, 0, 1, ''),
        _c(8, 16, 64, 128, 1, 2, 1, 2, 0, 0, 0, 1, 0, 8, 0, 0, 1, ''),
        _c(16, 16, 64, 128, 1, 2, 1, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, ''),
        _c(32, 32, 128, 128, 1, 2, 1, 4, 0, 1, 1, 1, 0, 0, 0, 0, 1, ''),
        _c(64, 64, 128, 128, 2, 3, 2, 2, 8, 1, 1, 2, 1, 0, 1, 2, 0, ''),
    ),
    (512, 8192): (
        _c(1, 16, 16, 256, 8, 5, 1, 1, 8, 0, 0, 1, 0, 0, 0, 1, 0, ''),
        _c(4, 16, 16, 128, 16, 5, 1, 1, 0, 0, 0, 1, 0, 0, 1, 2, 0, ''),
        _c(8, 16, 16, 128, 16, 5, 1, 1, 8, 0, 0, 1, 0, 0, 0, 0, 0, ''),
        _c(16, 16, 32, 256, 8, 4, 1, 1, 0, 0, 0, 1, 0, 0, 1, 2, 1, ''),
        _c(32, 32, 32, 128, 8, 6, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, ''),
        _c(64, 64, 32, 128, 8, 6, 2, 1, 0, 1, 1, 4, 1, 0, 1, 2, 1, ''),
    ),
    (1024, 4096): (
        _c(1, 16, 16, 512, 1, 6, 1, 1, 0, 0, 0, 1, 0, 8, 1, 0, 1, ''),
        _c(4, 16, 16, 512, 1, 7, 1, 1, 8, 0, 0, 1, 0, 8, 0, 0, 0, ''),
        _c(8, 16, 16, 128, 8, 5, 1, 1, 8, 0, 0, 1, 0, 0, 0, 2, 0, ''),
        _c(16, 16, 32, 128, 8, 4, 1, 1, 8, 0, 0, 1, 0, 0, 1, 1, 0, ''),
        _c(32, 32, 32, 128, 4, 8, 1, 1, 8, 0, 0, 1, 0, 0, 0, 0, 1, ''),
        _c(64, 64, 32, 128, 8, 4, 4, 1, 8, 1, 1, 4, 1, 0, 0, 0, 0, ''),
    ),
}


class _SubtiledPlan(NamedTuple):
    BM: int
    BNS: int  # sub-tile width, a power of two
    NSUB: int  # sub-tiles per N tile, 1 to 3
    BK: int
    NB: int
    WM: int
    WN: int
    PADK: int
    WPE: int
    WQ: int


# Wide-N shapes where an N tile of three power-of-two sub-tiles beats the main kernel: (N, K) -> ((largest M, plan),
# ...); None keeps the main kernel.
_SUBTILED_TABLE = {
    (25256, 8192): (
        (1, None),
        (4, None),
        (8, None),
        (16, None),
        (32, _SubtiledPlan(32, 64, 3, 128, 2, 1, 2, 8, 1, 0)),
        (64, _SubtiledPlan(64, 64, 3, 128, 2, 1, 2, 0, 1, 1)),
    ),
}


@triton.jit
def _subtiled_issue(x_desc, w_desc, x_buf, w_buf, slot, k, off_n, NSUB: tl.constexpr, BNS: tl.constexpr):
    tlx.async_amd_descriptor_load(x_desc, tlx.local_view(x_buf, slot), [0, k], clamp_bounds=True)
    for j in tl.static_range(NSUB):
        tlx.async_amd_descriptor_load(w_desc, tlx.local_view(w_buf, slot * NSUB + j), [off_n + j * BNS, k],
                                      clamp_bounds=True, cache_modifier=".cs")


@triton.jit
def _subtiled_step(x_buf, w_buf, slot, acc0, acc1, acc2, NSUB: tl.constexpr, LAYOUT: tl.constexpr):
    A_LAYOUT: tl.constexpr = tlx.dot_operand_layout(0, LAYOUT, k_width=8)
    B_LAYOUT: tl.constexpr = tlx.dot_operand_layout(1, LAYOUT, k_width=8)
    a = tlx.local_load(tlx.local_view(x_buf, slot), layout=A_LAYOUT, relaxed=True)
    b = tlx.local_load(tlx.local_trans(tlx.local_view(w_buf, slot * NSUB)), layout=B_LAYOUT, relaxed=True)
    acc0 = tl.dot(a, b, tlx.require_layout(acc0, LAYOUT))
    if NSUB > 1:
        b = tlx.local_load(tlx.local_trans(tlx.local_view(w_buf, slot * NSUB + 1)), layout=B_LAYOUT, relaxed=True)
        acc1 = tl.dot(a, b, tlx.require_layout(acc1, LAYOUT))
    if NSUB > 2:
        b = tlx.local_load(tlx.local_trans(tlx.local_view(w_buf, slot * NSUB + 2)), layout=B_LAYOUT, relaxed=True)
        acc2 = tl.dot(a, b, tlx.require_layout(acc2, LAYOUT))
    return acc0, acc1, acc2


@triton.jit
def _subtiled_store(Y, acc, rows, cols, M, N: tl.constexpr, stride_ym):
    acc = tlx.release_layout(acc)
    tl.store(Y + rows * stride_ym + cols, acc.to(Y.dtype.element_ty), mask=(rows < M) & (cols < N))


@triton.jit
def _subtiled_mm_kernel(X, W, Y, M, stride_xm, stride_wn, stride_ym, N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BNS: tl.constexpr, NSUB: tl.constexpr, BK: tl.constexpr, NB: tl.constexpr,
                        LAYOUT: tl.constexpr, PADK: tl.constexpr, X_SMEM: tl.constexpr, W_SMEM: tl.constexpr):
    """The main kernel without split-K, an N tile of NSUB sub-tiles: one weight TDM load and one accumulator each,
    so one x tile in LDS feeds NSUB * BNS columns."""
    off_n = tl.program_id(0) * (NSUB * BNS)
    ITERS: tl.constexpr = K // BK
    OPS: tl.constexpr = 1 + NSUB
    dtype: tl.constexpr = X.dtype.element_ty

    x_desc = tl.make_tensor_descriptor(X, shape=[M, K], strides=[stride_xm, tl.constexpr(1)], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(W, shape=[N, K], strides=[stride_wn, tl.constexpr(1)], block_shape=[BNS, BK])
    if PADK > 0:
        x_buf = tlx.local_alloc((BM, BK), dtype, NB, layout=X_SMEM)
        w_buf = tlx.local_alloc((BNS, BK), dtype, NB * NSUB, layout=W_SMEM)
    else:
        x_buf = tlx.local_alloc((BM, BK), dtype, NB)
        w_buf = tlx.local_alloc((BNS, BK), dtype, NB * NSUB)

    for i in tl.static_range(NB - 1):
        if i < ITERS:
            _subtiled_issue(x_desc, w_desc, x_buf, w_buf, i, i * BK, off_n, NSUB, BNS)
    acc0 = tlx.require_layout(tl.zeros([BM, BNS], dtype=tl.float32), LAYOUT)
    acc1 = tlx.require_layout(tl.zeros([BM, BNS], dtype=tl.float32), LAYOUT)
    acc2 = tlx.require_layout(tl.zeros([BM, BNS], dtype=tl.float32), LAYOUT)
    STEADY: tl.constexpr = ITERS - (NB - 1) if ITERS > NB - 1 else 0
    for kk in range(STEADY):
        nxt = kk + NB - 1
        _subtiled_issue(x_desc, w_desc, x_buf, w_buf, nxt % NB, nxt * BK, off_n, NSUB, BNS)
        tlx.async_amd_descriptor_wait(OPS * (NB - 1))
        acc0, acc1, acc2 = _subtiled_step(x_buf, w_buf, kk % NB, acc0, acc1, acc2, NSUB, LAYOUT)
        tlx.workgroup_barrier()
    for t in tl.static_range(ITERS - STEADY):
        tlx.async_amd_descriptor_wait(OPS * (ITERS - STEADY - 1 - t))
        acc0, acc1, acc2 = _subtiled_step(x_buf, w_buf, (STEADY + t) % NB, acc0, acc1, acc2, NSUB, LAYOUT)

    rows = tl.arange(0, BM)[:, None]
    cols = off_n + tl.arange(0, BNS)[None, :]
    _subtiled_store(Y, acc0, rows, cols, M, N, stride_ym)
    if NSUB > 1:
        _subtiled_store(Y, acc1, rows, cols + BNS, M, N, stride_ym)
    if NSUB > 2:
        _subtiled_store(Y, acc2, rows, cols + 2 * BNS, M, N, stride_ym)


@triton.jit
def _issue(xd, wd, x_view, w_view, k, off_n, ADV: tl.constexpr, FUSED: tl.constexpr, CLUSTER: tl.constexpr,
           CB: tl.constexpr, XW: tl.constexpr, WW: tl.constexpr):
    if not ADV:
        # A descriptor clamped from the operand base for every load.
        tlx.async_amd_descriptor_load(xd, x_view, [0, k], clamp_bounds=True)
        tlx.async_amd_descriptor_load(wd, w_view, [off_n, k], clamp_bounds=True, cache_modifier=".cs")
    elif FUSED:
        if CLUSTER > 1 and CB:
            tlx.cluster_barrier()
        if CLUSTER > 1:
            masks = [(1 << CLUSTER) - 1, 0]
        else:
            masks = None
        # One cache modifier per fused load: the x tile is small and stays in L2 either way.
        tlx.async_amd_descriptor_load_fused([(xd, x_view, XW), (wd, w_view, WW)], cache_modifier=".cs",
                                            multicast_masks=masks)
    else:
        tlx.async_amd_descriptor_load(xd, x_view, [0, 0])
        tlx.async_amd_descriptor_load(wd, w_view, [0, 0], cache_modifier=".cs")


@triton.jit
def _mma(x_buf, w_buf, slot, acc, LAYOUT: tl.constexpr):
    A_LAYOUT: tl.constexpr = tlx.dot_operand_layout(0, LAYOUT, k_width=8)
    B_LAYOUT: tl.constexpr = tlx.dot_operand_layout(1, LAYOUT, k_width=8)
    a = tlx.local_load(tlx.local_view(x_buf, slot), layout=A_LAYOUT, relaxed=True)
    b = tlx.local_load(tlx.local_trans(tlx.local_view(w_buf, slot)), layout=B_LAYOUT, relaxed=True)
    return tl.dot(a, b, tlx.require_layout(acc, LAYOUT))


@triton.jit
def _advance(xd, wd, BK: tl.constexpr, ADV: tl.constexpr):
    if ADV:
        xd = tlx.update_tensor_descriptor(xd, add_offsets=[0, BK])
        wd = tlx.update_tensor_descriptor(wd, add_offsets=[0, BK])
    return xd, wd


@triton.jit
def _step(xd, wd, x_buf, w_buf, kk, k0, off_n, acc, PRE: tl.constexpr, NB: tl.constexpr, BK: tl.constexpr,
          OPS: tl.constexpr, ADV: tl.constexpr, FUSED: tl.constexpr, CLUSTER: tl.constexpr, CB: tl.constexpr,
          XW: tl.constexpr, WW: tl.constexpr, LAYOUT: tl.constexpr):
    slot_n = (kk + PRE) % NB
    _issue(xd, wd, tlx.local_view(x_buf, slot_n), tlx.local_view(w_buf, slot_n), k0 + (kk + PRE) * BK, off_n, ADV,
           FUSED, CLUSTER, CB, XW, WW)
    xd, wd = _advance(xd, wd, BK, ADV)
    tlx.async_amd_descriptor_wait(OPS * PRE)
    acc = _mma(x_buf, w_buf, kk % NB, acc, LAYOUT)
    tlx.workgroup_barrier()
    return xd, wd, acc


@triton.jit
def _decode_mm_kernel(X, W, Y, P, CNT, M, stride_xm, stride_wn, stride_ym, N: tl.constexpr, K: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr, NB: tl.constexpr,
                      LAYOUT: tl.constexpr, PADK: tl.constexpr, X_SMEM: tl.constexpr, W_SMEM: tl.constexpr,
                      ADV: tl.constexpr, FUSED: tl.constexpr, CLUSTER: tl.constexpr,
                      CB: tl.constexpr, XW: tl.constexpr, WW: tl.constexpr, VEC: tl.constexpr,
                      UNROLL: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    off_n = pid_n * BN
    KS: tl.constexpr = K // SK
    ITERS: tl.constexpr = KS // BK
    OPS: tl.constexpr = 1 if FUSED else 2
    dtype: tl.constexpr = X.dtype.element_ty

    x_desc = tl.make_tensor_descriptor(X, shape=[M, K], strides=[stride_xm, tl.constexpr(1)], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(W, shape=[N, K], strides=[stride_wn, tl.constexpr(1)], block_shape=[BN, BK])
    k0 = pid_k * KS
    if ADV:
        # Clamped once at this program's corner; later refills only add BK (K % (SK * BK) == 0, so K never binds).
        xd = tlx.update_tensor_descriptor(x_desc, add_offsets=[0, k0], clamp_bounds=True)
        wd = tlx.update_tensor_descriptor(w_desc, add_offsets=[off_n, k0], clamp_bounds=True)
    else:
        xd = x_desc
        wd = w_desc
    if PADK > 0:
        x_buf = tlx.local_alloc((BM, BK), dtype, NB, layout=X_SMEM)
        w_buf = tlx.local_alloc((BN, BK), dtype, NB, layout=W_SMEM)
    else:
        x_buf = tlx.local_alloc((BM, BK), dtype, NB)
        w_buf = tlx.local_alloc((BN, BK), dtype, NB)

    PRE: tl.constexpr = NB - 1 if NB - 1 <= ITERS else ITERS
    for i in tl.static_range(PRE):
        _issue(xd, wd, tlx.local_view(x_buf, i), tlx.local_view(w_buf, i), k0 + i * BK, off_n, ADV, FUSED, CLUSTER,
               CB, XW, WW)
        xd, wd = _advance(xd, wd, BK, ADV)

    acc = tlx.require_layout(tl.zeros([BM, BN], dtype=tl.float32), LAYOUT)
    STEADY: tl.constexpr = ITERS - PRE
    if UNROLL:
        for kk in tl.static_range(STEADY):
            xd, wd, acc = _step(xd, wd, x_buf, w_buf, kk, k0, off_n, acc, PRE, NB, BK, OPS, ADV, FUSED, CLUSTER, CB,
                                XW, WW, LAYOUT)
    else:
        for kk in range(STEADY):
            xd, wd, acc = _step(xd, wd, x_buf, w_buf, kk, k0, off_n, acc, PRE, NB, BK, OPS, ADV, FUSED, CLUSTER, CB,
                                XW, WW, LAYOUT)
    for t in tl.static_range(PRE):
        tlx.async_amd_descriptor_wait(OPS * (PRE - 1 - t))
        acc = _mma(x_buf, w_buf, (STEADY + t) % NB, acc, LAYOUT)

    out_ty: tl.constexpr = Y.dtype.element_ty
    if VEC > 0:
        # The WMMA accumulator layout gives each lane VEC consecutive columns of one row, so tiles and partials are
        # row-major; the buffer-op contiguity hints are trusted, not checked.
        acc = tlx.require_layout(acc, LAYOUT)
        rows = tlx.require_layout(tl.arange(0, BM), tlx.slice_layout(LAYOUT, 1))[:, None]
        cols = tlx.require_layout(tl.arange(0, BN), tlx.slice_layout(LAYOUT, 0))[None, :]
        offs = rows * stride_ym + off_n + cols
        mask = (rows < M) & (off_n + cols < N)
        if SK == 1:
            tlx.buffer_store(tlx.require_layout(acc.to(out_ty), LAYOUT), Y, offs, mask=mask, contiguity=VEC)
        else:
            PLANE: tl.constexpr = (N + BN - 1) // BN * (BM * BN)
            loc = rows * BN + cols
            full = (rows >= 0) & (cols >= 0)
            Pt = P + pid_n * (BM * BN)
            tlx.buffer_store(acc, Pt + pid_k * PLANE, loc, mask=full, contiguity=VEC)
            tl.debug_barrier()
            if tl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu") == SK - 1:
                tot = acc * 0.0
                for s in tl.static_range(SK):
                    v = tlx.buffer_load(Pt + s * PLANE, loc, mask=full & (s != pid_k), other=0.0, cache=".cg",
                                        contiguity=4 if VEC > 4 else VEC)
                    tot = tot + tl.where(s == pid_k, acc, tlx.require_layout(v, LAYOUT))
                tot = tlx.require_layout(tot.to(out_ty), LAYOUT)
                tlx.buffer_store(tot, Y, offs, mask=mask, contiguity=VEC)
                tl.atomic_xchg(CNT + pid_n, 0, sem="relaxed", scope="gpu")
        return

    acc = tlx.release_layout(acc)
    rows = tl.arange(0, BM)[:, None]
    cols = off_n + tl.arange(0, BN)[None, :]
    y_ptrs = Y + rows * stride_ym + cols
    mask = (rows < M) & (cols < N)
    if SK == 1:
        tl.store(y_ptrs, acc.to(out_ty), mask=mask)
    else:
        NP: tl.constexpr = (N + BN - 1) // BN * BN
        p_offs = rows * NP + cols
        live = rows < M
        tl.store(P + pid_k * (BM * NP) + p_offs, acc, mask=live)
        tl.debug_barrier()
        if tl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu") == SK - 1:
            tot = tl.zeros([BM, BN], dtype=tl.float32)
            for s in tl.static_range(SK):
                v = tl.load(P + s * (BM * NP) + p_offs, mask=live & (s != pid_k), other=0.0, cache_modifier=".cg")
                tot += tl.where(s == pid_k, acc, v)
            tl.store(y_ptrs, tot.to(out_ty), mask=mask)
            tl.atomic_xchg(CNT + pid_n, 0, sem="relaxed", scope="gpu")


@functools.cache
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def heuristic_plan(M: int, N: int, K: int, num_cus: int) -> _Plan:
    """A config for a shape outside the measured tables."""
    bm = max(16, next(b for b in _M_BUCKETS if M <= b))
    bk = 128 if bm == 64 or K % 256 else 256
    bn = 32 if bm == 16 else 64
    wm, wn = (2, 2) if bm == 64 else (1, 2)
    tiles = triton.cdiv(N, bn)
    sk = 1
    while sk < 8 and 2 * sk * tiles <= num_cus and K % (2 * sk * bk) == 0:
        sk *= 2
    return _Plan(bm, bn, bk, sk, 4, wm, wn, 8, 1, 0, 1, 0, 8, 0, 0, 0, "")


def plan_for(M: int, N: int, K: int, num_cus: int) -> _Plan | _SubtiledPlan:
    for max_m, plan in _SUBTILED_TABLE.get((N, K), ()):
        if M <= max_m:
            if plan is not None:
                return plan
            break
    for max_m, plan in _TABLE.get((N, K), ()):
        if M <= max_m:
            return plan
    return heuristic_plan(M, N, K, num_cus)


def _wmma_layout(wm, wn):
    """WMMA C layout over a WM x WN warp grid; the bases count 16 x 16 instruction tiles."""
    bases = [[2**i, 0] for i in range(wm.bit_length() - 1)] + [[0, 2**j] for j in range(wn.bit_length() - 1)]
    return tlx.amd_wmma_layout(bases, instr_shape=(16, 16, 32))


def _padded_smem(bk, padk, rows):
    if not padk:
        return None
    return tlx.padded_shared_layout_encoding.with_identity_for([[bk, padk]], [rows, bk], [1, 0])


def _compile_options(warps, wpe, wq, sched="", cluster=1):
    options = {"num_warps": warps}
    if wpe:
        options["waves_per_eu"] = wpe
    if wq:
        options["enable_wmma_queuing"] = True
    if sched:
        options["llvm_fn_attrs"] = f"amdgpu-sched-strategy={sched}"
    if cluster > 1:
        options["ctas_per_cga"] = (cluster, 1, 1)
    return options


@functools.cache
def _launch_constants(plan: _Plan):
    warps = plan.WM * plan.WN
    if plan.FUSED:
        # Disjoint warp masks for the fused load's members: x on the first half of the warps, the weight on the rest.
        half = warps // 2
        xw, ww = (1 << half) - 1, ((1 << warps) - 1) & ~((1 << half) - 1)
    else:
        xw = ww = 0
    smem = (_padded_smem(plan.BK, plan.PADK, plan.BM), _padded_smem(plan.BK, plan.PADK, plan.BN))
    return (_wmma_layout(plan.WM, plan.WN), smem, xw, ww,
            _compile_options(warps, plan.WPE, plan.WQ, plan.SCHED, plan.CLUSTER))


@functools.cache
def _subtiled_launch_constants(plan: _SubtiledPlan):
    smem = (_padded_smem(plan.BK, plan.PADK, plan.BM), _padded_smem(plan.BK, plan.PADK, plan.BNS))
    return _wmma_layout(plan.WM, plan.WN), smem, _compile_options(plan.WM * plan.WN, plan.WPE, plan.WQ)


_COUNTERS: dict = {}


def _tile_counters(device, tiles):
    """Zeroed per-tile split-K counters, one array per device and stream; each launch leaves them zeroed."""
    capturing = torch.cuda.is_current_stream_capturing()
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    entry = _COUNTERS.get(key)
    if entry is None or entry[0].numel() < tiles:
        # A zeroing captured into a graph has not run yet when the stream is next used eagerly.
        entry = _COUNTERS[key] = [torch.zeros(max(tiles, 1024), dtype=torch.int32, device=device), capturing]
    elif entry[1] and not capturing:
        entry[0].zero_()
        entry[1] = False
    return entry[0]


def _validate(a, b, out):
    M, K = a.shape
    N = b.shape[1]
    if not 0 < M <= MAX_M:
        raise InvalidInput(f"tlx.ops.mm on gfx1250 takes 1 to {MAX_M} rows of a; got M={M}")
    if N == 0 or K == 0 or K % K_ALIGN:
        raise InvalidInput(f"tlx.ops.mm on gfx1250 needs N > 0 and K a multiple of {K_ALIGN}; got N={N}, K={K}")
    if a.stride(1) != 1 and M > 1:
        raise InvalidInput("tlx.ops.mm on gfx1250 needs a row-major a")
    if b.stride(0) != 1 and N > 1:
        raise InvalidInput("tlx.ops.mm on gfx1250 needs b column-major (the transpose of a row-major [N, K] weight)")
    stride_xm = a.stride(0) if M > 1 else K
    stride_wn = b.stride(1) if N > 1 else K
    if (stride_xm * a.element_size() % 16 or stride_wn * b.element_size() % 16 or a.data_ptr() % 16
            or b.data_ptr() % 16):
        raise InvalidInput("tlx.ops.mm on gfx1250 needs 16-byte-aligned operand bases and row strides")
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    elif out.shape != (M, N) or out.device != a.device or out.dtype != a.dtype or (out.stride(1) != 1 and N > 1):
        raise InvalidInput(f"tlx.ops.mm on gfx1250 needs out of shape {(M, N)} with unit column stride, "
                           f"dtype {a.dtype}, on {a.device}")
    return M, N, K, out


def launch(a, b, out, plan):
    """Run one plan; `a`, `b` and `out` must already satisfy `_validate`."""
    M, K = a.shape
    N = b.shape[1]
    stride_xm = a.stride(0) if M > 1 else K
    stride_wn = b.stride(1) if N > 1 else K
    stride_ym = out.stride(0) if M > 1 else N
    if isinstance(plan, _SubtiledPlan):
        layout, smem, options = _subtiled_launch_constants(plan)
        _subtiled_mm_kernel[(triton.cdiv(N, plan.NSUB * plan.BNS), )](
            a, b, out, M, stride_xm, stride_wn, stride_ym, N, K, plan.BM, plan.BNS, plan.NSUB, plan.BK, plan.NB,
            layout, plan.PADK, *smem, **options)
        return out
    tiles = triton.cdiv(N, plan.BN)
    if tiles % plan.CLUSTER:
        plan = plan._replace(CLUSTER=1, CB=0)
    vec = plan.VEC
    if vec > 1 and (N % vec or stride_ym % vec or out.data_ptr() % 16):
        vec = 1
    if vec and (M * stride_ym >= 2**31 or plan.SK * tiles * plan.BM * plan.BN >= 2**31):
        vec = 0
    if plan.SK > 1:
        partials = torch.empty(plan.SK * plan.BM * tiles * plan.BN, device=a.device, dtype=torch.float32)
        counters = _tile_counters(a.device, tiles)
    else:
        partials = counters = out
    layout, smem, xw, ww, options = _launch_constants(plan)
    _decode_mm_kernel[(tiles, plan.SK)](
        a, b, out, partials, counters, M, stride_xm, stride_wn, stride_ym, N, K, plan.BM, plan.BN, plan.BK, plan.SK,
        plan.NB, layout, plan.PADK, *smem, plan.ADV, plan.FUSED, plan.CLUSTER, plan.CB, xw, ww, vec, plan.UNROLL,
        **options)
    return out


def mm(a, b, *, out=None, space="heuristic", invariance=None, b_static=False):
    """Compute ``a @ b`` for decode widths; see the module docstring."""
    if space != "heuristic":
        raise InvalidInput(f"tlx.ops.mm on gfx1250 provides only the 'heuristic' space; got {space!r}")
    M, N, K, out = _validate(a, b, out)
    return launch(a, b, out, plan_for(M, N, K, _num_cus(a.device.index)))
