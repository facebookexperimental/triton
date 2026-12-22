"""FP32 MoE router logits ``x.float() @ weight.T`` for a BF16 ``x`` and an FP32 ``weight``, on gfx1250.

The method is gfx950's (see that module): each FP32 weight element is the exact sum of three BF16 values, so every
product on the BF16 matrix units is exact and accumulates in FP32, and the weight stays FP32 in memory. The GEMV kernel
(small token counts) is reused unchanged; the tile kernel replaces pointer loads with TDM descriptor loads through LDS
and writes the output via TDM descriptor store. A two-buffer software pipeline issues TDM loads for the next K tile
while consuming the current one, with L2 prefetch hints two tiles ahead.

Two kernels cover the token range:

- Up to ``GEMV_MAX_TOKENS`` tokens a GEMV reads whole FP32 weight rows per token, one program per expert block and
  token, with no cross-program reduction.
- Above that, BF16 tiles split K over programs and a second launch adds the partials in split order, so the result is
  deterministic.

As on gfx950, the accumulation order depends on the token count's bucket.
"""

from __future__ import annotations

import torch

import triton
import triton.language as tl
from triton.language.extra import tlx

from ..._launch_plan import _buffers, _check_explicit_target, _execute, Launch, LaunchPlan
from . import gfx950 as _kernels

GEMV_MAX_TOKENS = 9

_GEMV_CONFIGS = (
    (1, 1, 8192, 4),
    (4, 2, 4096, 4),
    (9, 2, 4096, 2),
)
_MFMA_CONFIGS = (
    (16, 16, 32, 128, 32, 2, 1),
    (32, 32, 16, 128, 16, 2, 1),
    (64, 64, 16, 128, 16, 4, 2),
    (128, 128, 16, 128, 16, 4, 2),
    (256, 128, 16, 64, 16, 4, 2),
    (512, 128, 64, 64, 16, 4, 2),
    (1024, 128, 64, 128, 8, 4, 2),
    (2048, 128, 128, 64, 8, 8, 2),
    (4096, 256, 128, 64, 8, 4, 2),
    (8192, 256, 128, 64, 4, 4, 2),
    (None, 256, 128, 64, 2, 4, 2),
)

NUM_BUFFERS: int = 2


def gemv_config(T: int, E: int, K: int):
    for max_tokens, block_n, block_k, num_warps in _GEMV_CONFIGS:
        if T <= max_tokens:
            return _kernels._largest_divisor(E, block_n, 1), _kernels._largest_divisor(K, block_k, 1024), num_warps
    raise ValueError(f"{T} tokens take the tile kernel")


def mfma_config(T: int, E: int, K: int):
    for max_tokens, block_m, block_n, block_k, splits, num_warps, num_stages in _MFMA_CONFIGS:
        if max_tokens is None or T <= max_tokens:
            block_n = _kernels._largest_divisor(E, block_n, 16)
            while splits > 1 and K % (splits * block_k):
                splits //= 2
            return block_m, block_n, block_k, splits, num_warps, num_stages
    raise AssertionError("unreachable")


@triton.jit
def _tdm_tile_kernel(
    X,
    W,
    P,
    M,
    stride_x,
    N: tl.constexpr,
    K: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ROW64: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    k_base = pid_k * K_PER_SPLIT

    x_desc = tl.make_tensor_descriptor(
        X,
        shape=[M, K],
        strides=[stride_x, tl.constexpr(1)],
        block_shape=[BLOCK_M, BLOCK_K],
    )
    w_desc = tl.make_tensor_descriptor(
        W,
        shape=[N, K],
        strides=[K, tl.constexpr(1)],
        block_shape=[BLOCK_N, BLOCK_K],
    )

    NUM_BUFFERS_: tl.constexpr = 2
    x_buf = tlx.local_alloc((BLOCK_M, BLOCK_K), tl.bfloat16, NUM_BUFFERS_)
    w_buf = tlx.local_alloc((BLOCK_N, BLOCK_K), tl.float32, NUM_BUFFERS_)

    m_mask = (off_m + tl.arange(0, BLOCK_M)) < M

    K_ITERS = K_PER_SPLIT // BLOCK_K

    # Prologue: kick off the first tile.
    # clamp_bounds=True so out-of-bounds M-tail rows read the last valid row
    # instead of faulting; they are zeroed in registers after local_load.
    tlx.async_amd_descriptor_load(x_desc, tlx.local_view(x_buf, 0), [off_m, k_base], clamp_bounds=True)
    tlx.async_amd_descriptor_load(w_desc, tlx.local_view(w_buf, 0), [off_n, k_base], clamp_bounds=False)

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for kk in tl.range(0, K_ITERS - 1):
        next_kk = kk + 1
        next_slot = next_kk % NUM_BUFFERS_
        k_off = k_base + next_kk * BLOCK_K
        tlx.async_amd_descriptor_load(x_desc, tlx.local_view(x_buf, next_slot), [off_m, k_off], clamp_bounds=True)
        tlx.async_amd_descriptor_load(w_desc, tlx.local_view(w_buf, next_slot), [off_n, k_off], clamp_bounds=False)

        tlx.async_amd_descriptor_wait(2)

        cur_slot = kk % NUM_BUFFERS_
        a = tlx.local_load(tlx.local_view(x_buf, cur_slot), relaxed=True)
        a = tl.where(m_mask[:, None], a, 0.0)
        w = tlx.local_load(tlx.local_view(w_buf, cur_slot), relaxed=True)

        hi = w.to(tl.bfloat16)
        rest = w - hi.to(tl.float32)
        mid = rest.to(tl.bfloat16)
        lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(hi), acc)
        acc = tl.dot(a, tl.trans(mid), acc)
        acc = tl.dot(a, tl.trans(lo), acc)

    # Epilogue: drain and consume last tile.
    tlx.async_amd_descriptor_wait(0)
    last_slot = (K_ITERS - 1) % NUM_BUFFERS_
    a = tlx.local_load(tlx.local_view(x_buf, last_slot), relaxed=True)
    a = tl.where(m_mask[:, None], a, 0.0)
    w = tlx.local_load(tlx.local_view(w_buf, last_slot), relaxed=True)

    hi = w.to(tl.bfloat16)
    rest = w - hi.to(tl.float32)
    mid = rest.to(tl.bfloat16)
    lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(a, tl.trans(hi), acc)
    acc = tl.dot(a, tl.trans(mid), acc)
    acc = tl.dot(a, tl.trans(lo), acc)

    # Masked pointer store: avoids writing past T into adjacent split partitions.
    offs_m = off_m + tl.arange(0, BLOCK_M)
    offs_n = off_n + tl.arange(0, BLOCK_N)
    out_rows = (pid_k * M + offs_m).to(tl.int64) if ROW64 else pid_k * M + offs_m
    tl.store(P + out_rows[:, None] * N + offs_n[None, :], acc, mask=m_mask[:, None])


def _tile_launch(x, weight, dest, dest_name, grid, config, k_per_split, row64, use_tdm):
    """The split-K tile launch, TDM or pointer loads, writing ``dest``."""
    T, K = x.shape
    E = weight.shape[0]
    block_m, block_n, block_k, _, num_warps, num_stages = config
    args = (x, weight, dest, T, x.stride(0), E, K, k_per_split, block_m, block_n, block_k, row64)
    if not use_tdm:
        args = (*args, 0)
    return Launch(
        kernel=_tdm_tile_kernel if use_tdm else _kernels._mfma_kernel,
        grid=grid,
        args=args,
        kwargs=dict(num_warps=num_warps, num_stages=num_stages),
        buffers=_buffers(("x", x, "in"), ("weight", weight, "in"), (dest_name, dest, "out")),
    )


def _router_gemm_launch_plan(x, weight, out=None, *, target=None):
    """The launches ``router_gemm`` makes: the GEMV, or the split-K tile
    kernel and its partials reduce.

    The config comes from the shapes alone, so no device query hides
    here and an explicit target's CU count changes nothing. TDM versus
    pointer loads still reads the tensors' alignment, exactly as the live
    call does: a compile-only caller that hands over aligned CPU tensors
    plans the TDM kernel its fresh device allocations would run, and a
    misaligned view plans the fallback. No tokens launches nothing, and the
    plan still carries the output it allocated.
    """
    _check_explicit_target(target, (x, weight, out), arch="gfx1250")
    T, K = x.shape
    E = weight.shape[0]
    if out is None:
        out = torch.empty(T, E, device=x.device, dtype=torch.float32)
    buffers = _buffers(("x", x, "in"), ("weight", weight, "in"), ("out", out, "out"))
    if T == 0:
        return LaunchPlan((), out, buffers)
    row64 = (T - 1) * x.stride(0) + K >= _kernels.INT32_OFFSETS
    if T <= GEMV_MAX_TOKENS:
        block_n, block_k, num_warps = gemv_config(T, E, K)
        launch = Launch(
            kernel=_kernels._gemv_kernel,
            grid=(E // block_n, T),
            args=(x, weight, out, x.stride(0), E, K, block_n, block_k, row64),
            kwargs=dict(num_warps=num_warps),
            buffers=buffers,
        )
        return LaunchPlan((launch, ), out, buffers)
    # TDM descriptors require 16-byte-aligned bases and strides; fall back to
    # pointer loads (the gfx950 kernel) when that is not satisfied.
    use_tdm = (x.stride(1) == 1 and x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0 and weight.stride(1) == 1
               and weight.data_ptr() % 16 == 0 and weight.stride(0) % 4 == 0)
    config = mfma_config(T, E, K)
    block_m, block_n, _, splits, _, _ = config
    grid = (E // block_n, splits, triton.cdiv(T, block_m))
    if splits == 1:
        return LaunchPlan((_tile_launch(x, weight, out, "out", grid, config, K, row64, use_tdm), ), out, buffers)
    partials = torch.empty(splits, T, E, device=x.device, dtype=torch.float32)
    row64 = row64 or splits * T * E >= _kernels.INT32_OFFSETS
    tile = _tile_launch(x, weight, partials, "partials", grid, config, K // splits, row64, use_tdm)
    block = 1024
    row64 = row64 or splits * T * E >= _kernels.INT32_OFFSETS
    reduce = Launch(
        kernel=_kernels._reduce_splits_kernel,
        grid=(triton.cdiv(T * E, block), ),
        args=(partials, out, T * E, splits, block, row64),
        kwargs=dict(num_warps=4),
        buffers=_buffers(("partials", partials, "in"), ("out", out, "out")),
    )
    buffers = (*buffers[:2], *_buffers(("partials", partials, "intermediate")), buffers[2])
    return LaunchPlan((tile, reduce), out, buffers)


def router_gemm(x, weight, out):
    plan = _router_gemm_launch_plan(x, weight, out)
    _execute(plan)
    return plan.outputs
