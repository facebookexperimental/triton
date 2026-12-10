import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import sm100
from .gfx950 import INT32_OFFSETS, _reduce_splits_kernel


@triton.jit
def _pack_weights(W, Packed, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(W + idx, idx < SIZE, other=0.0)
    hi = w.to(tl.bfloat16)
    rest = w - hi.to(tl.float32)
    mid = rest.to(tl.bfloat16)
    lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
    tl.store(Packed + idx, hi, idx < SIZE)
    tl.store(Packed + SIZE + idx, mid, idx < SIZE)
    tl.store(Packed + 2 * SIZE + idx, lo, idx < SIZE)


@triton.jit
def _packed_mma_kernel(X, Packed, P, M, stride_x, E: tl.constexpr, K: tl.constexpr, K_PER_SPLIT: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ROW64: tl.constexpr,
                       ACCUM_K: tl.constexpr):
    pid_n, pid_k, pid_m = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = offs_m.to(tl.int64) if ROW64 else offs_m
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    split_k = pid_k * K_PER_SPLIT + tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    total = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kk in tl.range(0, K_PER_SPLIT, BLOCK_K, num_stages=2):
        offs_k = split_k + kk
        a = tl.load(X + rows[:, None] * stride_x + offs_k[None, :], mask_m[:, None], other=0.0)
        b = Packed + offs_n[None, :] * K + offs_k[:, None]
        hi = tl.load(b)
        mid = tl.load(b + E * K)
        lo = tl.load(b + 2 * E * K)
        acc = tl.dot(a, hi, acc, input_precision="ieee")
        acc = tl.dot(a, mid, acc, input_precision="ieee")
        acc = tl.dot(a, lo, acc, input_precision="ieee")
        if (kk + BLOCK_K) % ACCUM_K == 0:
            total = libdevice.add_rn(total, acc)
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    tl.store(P + (pid_k * M + rows[:, None]) * E + offs_n[None, :], total, mask_m[:, None])


def router_gemm_packed(x, weight, *, packed, partials, out):
    """Experimental sm100 path using caller-owned scratch.

    Inputs follow the router GEMM contract. Use contiguous BF16 ``packed`` of shape (3, E, K) and contiguous FP32
    ``partials`` of shape (splits, T, E). The caller keeps both live for the graph's lifetime and gives overlapping
    calls disjoint scratch. Scratch and output must not alias inputs or one another.
    """
    T, K = x.shape
    E = weight.shape[0]
    assert (E, K) == (256, 8192) and 1024 <= T <= 16384
    block_m, block_n, block_k, splits, num_warps, _ = sm100.mfma_config(T, E, K)
    assert packed.shape == (3, E, K) and packed.dtype == torch.bfloat16 and packed.is_contiguous()
    assert partials.shape == (splits, T, E) and partials.dtype == torch.float32 and partials.is_contiguous()
    assert packed.device == partials.device == x.device
    k_per_split = K // splits
    row64 = max((T - 1) * x.stride(0) + K, splits * T * E) >= INT32_OFFSETS
    grid = (E // block_n, splits, triton.cdiv(T, block_m))
    pack_block = 1024
    _pack_weights[(triton.cdiv(E * K, pack_block), )](weight, packed, E * K, pack_block, num_warps=4)
    _packed_mma_kernel[grid](x, packed, partials, T, x.stride(0), E, K, k_per_split, block_m, block_n, block_k, row64,
                             math.gcd(k_per_split, 256), num_warps=num_warps)
    reduce_block = 1024
    _reduce_splits_kernel[(triton.cdiv(T * E, reduce_block), )](partials, out, T * E, splits, reduce_block, row64,
                                                                num_warps=4)
    return out
