"""FP32 MoE router logits ``x.float() @ weight.T`` for a BF16 ``x`` and an FP32 ``weight``, on gfx950.

gfx950 has no TF32 matrix instruction, and FP32 MFMA runs at a sixteenth of the BF16 rate. Every product here is
exact instead: ``x`` is BF16, and each FP32 weight element is the exact sum of three BF16 values (``hi`` rounds the
weight, ``mid`` the remainder, ``lo`` what is left), so ``x * hi + x * mid + x * lo`` are three exact BF16 products
accumulated in FP32. The weight is split in registers as it is loaded; it stays FP32 in memory, so the op reads the
weight once per call at 4 bytes per element, and an update of the weight needs no refresh.

Two kernels cover the token range:

- Up to ``GEMV_MAX_TOKENS`` tokens the call is a read of the weight. One program owns a few experts and one token,
  loads the whole FP32 rows in one go and reduces them with FP32 FMAs. Every expert row is read by one program per
  token, so all CUs stream the weight and there is no cross-program reduction.
- Above that, BF16 MFMA tiles split K over programs; a second launch adds the per-split partials in split order, so
  the result is deterministic. Small token counts use many splits to keep every CU busy; large ones use few.
  With ``TLX_OPS_NONBITWISE_ROUTER_GEMM_TLX_KERNEL=1``, from ``TLX_MIN_TOKENS`` tokens the MFMA kernel is a TLX kernel
  on 256 x 128 tiles: x and the fp32 weight go to LDS by direct copies in conflict-free layouts, and each of the four
  waves splits only its own 32 weight columns. Its accumulation order differs from the Triton kernel's, so the flag
  is off by default; enabling it needs code-owner approval.

The accumulation order depends on the token count's bucket, so the logits of a token may differ in the last bits
between batch sizes.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.language.extra import libdevice

GEMV_MAX_TOKENS = 9
# Element offsets at or past this need 64-bit row offsets.
INT32_OFFSETS = 1 << 31

# Up to this many tokens: (experts per program, K per load, num_warps). Measured on MI350X at E=256, K=8192.
_GEMV_CONFIGS = (
    (1, 1, 8192, 4),
    (4, 2, 4096, 4),
    (9, 2, 4096, 2),
)
# Up to this many tokens (None: any): (BLOCK_M, BLOCK_N, BLOCK_K, splits, num_warps, num_stages).
_MFMA_CONFIGS = (
    (16, 16, 32, 256, 32, 2, 1),
    (32, 32, 16, 256, 16, 2, 1),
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


def _largest_divisor(value: int, cap: int, floor: int) -> int:
    """Largest power of two in ``[floor, cap]`` dividing ``value``."""
    d = cap
    while d > floor and value % d:
        d //= 2
    return d


def gemv_config(T: int, E: int, K: int):
    for max_tokens, block_n, block_k, num_warps in _GEMV_CONFIGS:
        if T <= max_tokens:
            return _largest_divisor(E, block_n, 1), _largest_divisor(K, block_k, 1024), num_warps
    raise ValueError(f"{T} tokens take the MFMA kernel")


def mfma_config(T: int, E: int, K: int):
    for max_tokens, block_m, block_n, block_k, splits, num_warps, num_stages in _MFMA_CONFIGS:
        if max_tokens is None or T <= max_tokens:
            block_n = _largest_divisor(E, block_n, 16)
            while splits > 1 and K % (splits * block_k):
                splits //= 2
            return block_m, block_n, block_k, splits, num_warps, num_stages
    raise AssertionError("unreachable")


@triton.jit
def gemv_tile(X, W, row, offs_n, stride_x, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """The logits of the experts ``offs_n`` for one row: whole fp32 weight rows reduced with fp32 FMAs."""
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :])
        x = tl.load(X + row * stride_x + offs_k).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    return acc


@triton.jit
def mfma_tile(X, W, rows, m_mask, offs_n, pid_k, stride_x, K: tl.constexpr, K_PER_SPLIT: tl.constexpr,
              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """Split ``pid_k``'s partial logits of a row tile: three exact bf16 products per weight element on the MFMA."""
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for kk in range(0, K_PER_SPLIT, BLOCK_K):
        offs_k = pid_k * K_PER_SPLIT + kk + tl.arange(0, BLOCK_K)
        a = tl.load(X + rows[:, None] * stride_x + offs_k[None, :], mask=m_mask[:, None], other=0.0)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None])
        hi = w.to(tl.bfloat16)
        rest = w - hi.to(tl.float32)
        mid = rest.to(tl.bfloat16)
        lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(a, hi, acc)
        acc = tl.dot(a, mid, acc)
        acc = tl.dot(a, lo, acc)
    return acc


@triton.jit
def _gemv_kernel(X, W, OUT, stride_x, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                 ROW64: tl.constexpr):
    pid_n = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64) if ROW64 else tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(OUT + row * N + offs_n, gemv_tile(X, W, row, offs_n, stride_x, K, BLOCK_N, BLOCK_K))


@triton.jit
def _mfma_kernel(X, W, P, M, stride_x, N: tl.constexpr, K: tl.constexpr, K_PER_SPLIT: tl.constexpr,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, ROW64: tl.constexpr,
                 ACCUM_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    rows = offs_m.to(tl.int64) if ROW64 else offs_m
    if ACCUM_K:
        groups: tl.constexpr = K_PER_SPLIT // ACCUM_K
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for group in range(groups):
            partial = mfma_tile(X, W, rows, m_mask, offs_n, pid_k * groups + group, stride_x, K, ACCUM_K, BLOCK_M,
                                BLOCK_N, BLOCK_K)
            acc = libdevice.add_rn(acc, partial)
    else:
        acc = mfma_tile(X, W, rows, m_mask, offs_n, pid_k, stride_x, K, K_PER_SPLIT, BLOCK_M, BLOCK_N, BLOCK_K)
    out_rows = (pid_k * M + rows).to(tl.int64) if ROW64 else pid_k * M + rows
    tl.store(P + out_rows[:, None] * N + offs_n[None, :], acc, mask=m_mask[:, None])


@triton.jit
def _reduce_splits_kernel(P, OUT, MN, SPLITS: tl.constexpr, BLOCK: tl.constexpr, ROW64: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64) if ROW64 else tl.program_id(0)
    mn = MN.to(tl.int64) if ROW64 else MN
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < mn
    acc = tl.load(P + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLITS):
        acc += tl.load(P + s * mn + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, acc, mask=mask)


# Above this many tokens (with E a multiple of 128) the MFMA kernel is the TLX kernel below, when TLX_KERNEL_FLAG is
# "1". Read per call. The TLX kernel's logits are not bitwise equal to the Triton kernel's (another K step and MFMA
# shape, so another accumulation order), so it is off by default.
TLX_MIN_TOKENS = 4096
TLX_KERNEL_FLAG = "TLX_OPS_NONBITWISE_ROUTER_GEMM_TLX_KERNEL"


def _nonbitwise_enabled(flag):
    """True when the env var ``flag`` is "1": it enables a change that is not bitwise identical to the default path."""
    return os.environ.get(flag) == "1"


# x tile [128 tokens, 32 K] bf16, 64-byte rows. A 1 KB direct copy holds 16 rows; the 16 rows one MFMA A-operand read
# (ds_read_b128, 16 lanes per pass) touches sit 4 per block in 4 consecutive blocks, and 16 bytes of padding per block
# shift each block by 4 banks, so the 16 lanes hit 16 distinct 4-bank groups.
_X_LAYOUT = tlx.padded_shared_layout_encoding.with_bases(
    [[512, 8]],
    [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [16, 0], [32, 0], [4, 0], [8, 0], [64, 0]],
    [128, 32],
)
# Weight tile [128 experts, 32 K] fp32, 128-byte rows, 8 per 1 KB block: the 16 rows of one B-operand pass sit 2 per
# block in 8 consecutive blocks, again shifted 4 banks per block.
_W_LAYOUT = tlx.padded_shared_layout_encoding.with_bases(
    [[256, 4]],
    [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [16, 0], [32, 0], [2, 0], [4, 0], [8, 0], [64, 0]],
    [128, 32],
)


@triton.jit
def _tlx_load(X, W, xt_s, xb_s, w_s, slot: tl.constexpr, k, xt_off, xb_off, w_off):
    tlx.buffer_load_to_local(xt_s[slot], X + k, xt_off)
    tlx.buffer_load_to_local(xb_s[slot], X + k, xb_off)
    tlx.buffer_load_to_local(w_s[slot], W + k, w_off)
    tlx.async_load_commit_group()


@triton.jit
def _tlx_step(xt_s, xb_s, w_s, slot: tl.constexpr, acc_t, acc_b, dot_a: tl.constexpr, dot_b: tl.constexpr):
    """One 32-wide K step: the weight tile is split into its exact three bf16 parts in registers (as mfma_tile) and
    both 128-row halves of x accumulate hi, mid and lo in that order."""
    w = tlx.local_load(tlx.local_trans(w_s[slot]), layout=dot_b, relaxed=True)
    a_t = tlx.local_load(xt_s[slot], layout=dot_a, relaxed=True)
    hi = w.to(tl.bfloat16)
    rest = w - hi.to(tl.float32)
    mid = rest.to(tl.bfloat16)
    lo = (rest - mid.to(tl.float32)).to(tl.bfloat16)
    acc_t = tl.dot(a_t, hi, acc_t)
    acc_t = tl.dot(a_t, mid, acc_t)
    acc_t = tl.dot(a_t, lo, acc_t)
    a_b = tlx.local_load(xb_s[slot], layout=dot_a, relaxed=True)
    acc_b = tl.dot(a_b, hi, acc_b)
    acc_b = tl.dot(a_b, mid, acc_b)
    acc_b = tl.dot(a_b, lo, acc_b)
    return acc_t, acc_b


@triton.jit
def _tlx_mfma_kernel(X, W, P, M, stride_x, N: tl.constexpr, K: tl.constexpr, K_PER_SPLIT: tl.constexpr,
                     NBUF: tl.constexpr, x_layout: tl.constexpr, w_layout: tl.constexpr):
    """Split ``pid_k``'s partial logits of a 256-token x 128-expert tile on 4 waves, one per SIMD, each owning all 256
    rows and 32 experts ([1, 4] MFMA layout), so each wave splits only its own 32 weight columns. x (two 128-row
    halves) and the fp32 weight go to LDS by direct copies, NBUF slots filled NBUF - 1 steps ahead. Programs are
    numbered so that each XCD (workgroup i -> XCD i % 8) holds consecutive tiles of one K split: the split's x and
    weight slices are read into one L2."""
    BN: tl.constexpr = 128
    BK: tl.constexpr = 32
    NN: tl.constexpr = N // BN
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    xcd = pid % 8
    # The first grid % 8 XCDs hold one program more than the rest, so their runs of tiles are one longer.
    q = xcd * (grid // 8) + tl.minimum(xcd, grid % 8) + pid // 8
    num_m = tl.cdiv(M, 256)
    pid_n = q % NN
    pid_m = (q // NN) % num_m
    pid_k = q // (NN * num_m)
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 32], True, [1, 4])
    dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=8)
    dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    xt_s = tlx.local_alloc((128, BK), tl.bfloat16, NBUF, layout=x_layout)
    xb_s = tlx.local_alloc((128, BK), tl.bfloat16, NBUF, layout=x_layout)
    w_s = tlx.local_alloc((BN, BK), tl.float32, NBUF, layout=w_layout)
    row0 = pid_m * 256
    kk = tl.arange(0, BK)
    # Rows past M read row M - 1; their results are not stored.
    xt_off = tl.minimum(row0 + tl.arange(0, 128), M - 1)[:, None] * stride_x + kk[None, :]
    xb_off = tl.minimum(row0 + 128 + tl.arange(0, 128), M - 1)[:, None] * stride_x + kk[None, :]
    w_off = (pid_n * BN + tl.arange(0, BN))[:, None] * K + kk[None, :]
    k = pid_k * K_PER_SPLIT
    acc_t = tlx.zeros((128, BN), tl.float32, layout=mma)
    acc_b = tlx.zeros((128, BN), tl.float32, layout=mma)
    STEPS: tl.constexpr = K_PER_SPLIT // BK
    for s in tl.static_range(NBUF - 1):
        _tlx_load(X, W, xt_s, xb_s, w_s, s, k, xt_off, xb_off, w_off)
        k += BK
    # Each step refills the slot read in the previous step (one group), then wait(NBUF - 1) completes its own slot.
    for _ in tl.range(0, STEPS - NBUF, NBUF, num_stages=1):
        for s in tl.static_range(NBUF):
            _tlx_load(X, W, xt_s, xb_s, w_s, (s + NBUF - 1) % NBUF, k, xt_off, xb_off, w_off)
            k += BK
            tlx.async_load_wait_group(NBUF - 1)
            acc_t, acc_b = _tlx_step(xt_s, xb_s, w_s, s, acc_t, acc_b, dot_a, dot_b)
    for s in tl.static_range(NBUF):
        if s == 0:
            _tlx_load(X, W, xt_s, xb_s, w_s, NBUF - 1, k, xt_off, xb_off, w_off)
            tlx.async_load_wait_group(NBUF - 1)
        else:
            tlx.async_load_wait_group(NBUF - 1 - s)
        acc_t, acc_b = _tlx_step(xt_s, xb_s, w_s, s, acc_t, acc_b, dot_a, dot_b)
    cols = pid_n * BN + tl.arange(0, BN)
    rows_t = row0 + tl.arange(0, 128)
    tl.store(P + (pid_k * M + rows_t)[:, None] * N + cols[None, :], acc_t, mask=(rows_t < M)[:, None])
    rows_b = rows_t + 128
    tl.store(P + (pid_k * M + rows_b)[:, None] * N + cols[None, :], acc_b, mask=(rows_b < M)[:, None])


def tlx_config(T: int, E: int, K: int):
    """(splits, slots) of the TLX kernel, or None for the Triton MFMA kernel. Splits: the largest power of two that
    keeps the 256 x 128 tiles within one wave of the 256 CUs; 4 LDS slots once a split is 4096 wide or more."""
    if T < TLX_MIN_TOKENS or E % 128 or (T - 1) * K + K >= INT32_OFFSETS:
        return None
    tiles = triton.cdiv(T, 256) * (E // 128)
    splits = 1
    while tiles * splits * 2 <= 256 and K % (splits * 2 * 32 * 4) == 0:
        splits *= 2
    nbuf = 4 if K // splits >= 4096 else 2
    if K % (splits * 32 * nbuf) or splits * T * E >= INT32_OFFSETS:
        return None
    return splits, nbuf


def router_gemm_partials(x, weight, out=None):
    """The MFMA kernel's output for ``T > GEMV_MAX_TOKENS``: ``(out, 1)`` when the bucket does not split K, else
    ``(partials, splits)`` with ``partials`` fp32 ``(splits, T, E)``, to be added in split order."""
    T, K = x.shape
    E = weight.shape[0]
    tlx_cfg = tlx_config(T, E, K) if _nonbitwise_enabled(TLX_KERNEL_FLAG) else None
    # The direct copies of x need rows the compiler can prove are 16 elements apart and a 16-byte-aligned base;
    # other row layouts keep the Triton kernel.
    if (tlx_cfg is not None and (T - 1) * x.stride(0) + K < INT32_OFFSETS and x.data_ptr() % 16 == 0
            and x.stride(0) % 16 == 0):
        splits, nbuf = tlx_cfg
        if splits == 1:
            partials = out if out is not None else torch.empty(T, E, device=x.device, dtype=torch.float32)
        else:
            partials = torch.empty(splits, T, E, device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(T, 256) * (E // 128) * splits, )
        _tlx_mfma_kernel[grid](x, weight, partials, T, x.stride(0), E, K, K // splits, nbuf, _X_LAYOUT, _W_LAYOUT,
                               num_warps=4, num_stages=1, schedule_hint="mfma-schedule")
        return partials, splits
    block_m, block_n, block_k, splits, num_warps, num_stages = mfma_config(T, E, K)
    grid = (E // block_n, splits, triton.cdiv(T, block_m))
    row64 = (T - 1) * x.stride(0) + K >= INT32_OFFSETS
    if splits == 1:
        if out is None:
            out = torch.empty(T, E, device=x.device, dtype=torch.float32)
        _mfma_kernel[grid](x, weight, out, T, x.stride(0), E, K, K, block_m, block_n, block_k, row64, 0,
                           num_warps=num_warps, num_stages=num_stages)
        return out, 1
    partials = torch.empty(splits, T, E, device=x.device, dtype=torch.float32)
    row64 = row64 or splits * T * E >= INT32_OFFSETS
    _mfma_kernel[grid](x, weight, partials, T, x.stride(0), E, K, K // splits, block_m, block_n, block_k, row64, 0,
                       num_warps=num_warps, num_stages=num_stages)
    return partials, splits


def router_gemm(x, weight, out):
    T, K = x.shape
    E = weight.shape[0]
    if out is None:
        out = torch.empty(T, E, device=x.device, dtype=torch.float32)
    if T == 0:
        return out
    row64 = (T - 1) * x.stride(0) + K >= INT32_OFFSETS
    if T <= GEMV_MAX_TOKENS:
        block_n, block_k, num_warps = gemv_config(T, E, K)
        _gemv_kernel[(E // block_n, T)](x, weight, out, x.stride(0), E, K, block_n, block_k, row64, num_warps=num_warps)
        return out
    partials, splits = router_gemm_partials(x, weight, out)
    if splits == 1:
        return out
    row64 = row64 or splits * T * E >= INT32_OFFSETS
    block = 1024
    _reduce_splits_kernel[(triton.cdiv(T * E, block), )](partials, out, T * E, splits, block, row64, num_warps=4)
    return out
