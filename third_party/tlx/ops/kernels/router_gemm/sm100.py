"""FP32 MoE router logits ``x.float() @ weight.T`` for a BF16 ``x`` and an FP32 ``weight``, on Blackwell (sm100).

The method is gfx950's (see that module): each FP32 weight element is the exact sum of three BF16 values, so every
product on the BF16 matrix units is exact and accumulates in FP32, and the weight stays FP32 in memory. Blackwell
natively runs the same Triton kernels with configs tuned at E = 256, K = 8192 and the same two-kernel split:

- Up to ``GEMV_MAX_TOKENS`` tokens a GEMV reads whole FP32 weight rows per token, one program per expert block and
  token, with no cross-program reduction.
- Above that, BF16 matrix tiles split K over programs and a second launch adds the partials in split order, so the
  result is deterministic. Blackwell's tensor cores truncate while accumulating. Each tile uses short tensor-core
  accumulations and combines them with rounded FP32 adds, without increasing the number of split-K partials.

As on gfx950, the accumulation order depends on the token count's bucket.
"""

from __future__ import annotations

import math

import torch
import triton

from . import gfx950 as _kernels

GEMV_MAX_TOKENS = 12

# Up to this many tokens: (experts per program, K per load, num_warps).
_GEMV_CONFIGS = (
    (1, 1, 8192, 8),
    (2, 2, 8192, 4),
    (6, 4, 4096, 4),
    (9, 4, 2048, 4),
    (12, 4, 4096, 4),
)
# Up to this many tokens (None: any): (BLOCK_M, BLOCK_N, BLOCK_K, splits, num_warps, num_stages).
_MFMA_CONFIGS = (
    (32, 16, 64, 128, 16, 8, 3),
    (64, 32, 64, 64, 16, 8, 3),
    (128, 32, 128, 64, 16, 8, 3),
    (512, 128, 64, 64, 16, 8, 3),
    (1024, 128, 64, 64, 8, 8, 3),
    (None, 128, 64, 64, 4, 8, 3),
)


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


def router_gemm(x, weight, out):
    T, K = x.shape
    E = weight.shape[0]
    if out is None:
        out = torch.empty(T, E, device=x.device, dtype=torch.float32)
    if T == 0:
        return out
    row64 = (T - 1) * x.stride(0) + K >= _kernels.INT32_OFFSETS
    if T <= GEMV_MAX_TOKENS:
        block_n, block_k, num_warps = gemv_config(T, E, K)
        _kernels._gemv_kernel[(E // block_n, T)](x, weight, out, x.stride(0), E, K, block_n, block_k, row64,
                                                 num_warps=num_warps)
        return out
    block_m, block_n, block_k, splits, num_warps, num_stages = mfma_config(T, E, K)
    tuned_router = (E, K) == (256, 8192)
    if tuned_router and 256 < T <= 512:
        num_stages = 2
    k_per_split = K // splits
    accum_k = math.gcd(k_per_split, 256)
    grid = (E // block_n, splits, triton.cdiv(T, block_m))
    if splits == 1:
        _kernels._mfma_kernel[grid](x, weight, out, T, x.stride(0), E, K, k_per_split, block_m, block_n, block_k, row64,
                                    accum_k, num_warps=num_warps, num_stages=num_stages)
        return out
    partials = torch.empty(splits, T, E, device=x.device, dtype=torch.float32)
    if (E, K) == (256, 8192) and T in (4096, 16384) and torch.cuda.get_device_name(x.device) == "NVIDIA B200":
        from ._sm100_packed import router_gemm_packed

        packed = torch.empty((3, E, K), device=x.device, dtype=torch.bfloat16)
        return router_gemm_packed(x, weight, packed=packed, partials=partials, out=out)
    row64 = row64 or splits * T * E >= _kernels.INT32_OFFSETS
    _kernels._mfma_kernel[grid](x, weight, partials, T, x.stride(0), E, K, k_per_split, block_m, block_n, block_k,
                                row64, accum_k, num_warps=num_warps, num_stages=num_stages)
    block = 256 if tuned_router and splits == 16 else 1024
    _kernels._reduce_splits_kernel[(triton.cdiv(T * E, block), )](partials, out, T * E, splits, block, row64,
                                                                  num_warps=4)
    return out
