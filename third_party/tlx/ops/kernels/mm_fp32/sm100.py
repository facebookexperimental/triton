"""Blackwell (sm100) FP32-accurate GEMM from bf16 planes -- the `tlx.ops.mm_fp32` implementation.

An FP32 matrix X is split into bf16 planes X = X0 + X1 + X2 (each plane holds the next 8 mantissa
bits of the residual). C = A @ B is then sum_{(i, j) in pairs} A_i @ B_j with one FP32 TMEM
accumulator. Choosing the pairs per operand structure keeps FP32-level accuracy at a fraction of
the work of a 9-product emulation:

* a bf16 operand is exact in a single plane, so bf16 @ bf16 needs 1 product and bf16 @ fp32 needs 3;
* two FP32 operands use the 6 products with i + j <= 2 (the dropped terms are below 2^-24 relative).

The kernel is warp-specialized and persistent: a TMA producer warp loads all planes of one K-tile
into one SMEM stage, an MMA warp issues one tcgen05 MMA per pair, and the default warpgroup moves
the TMEM accumulator to global memory while the next tile accumulates in a second TMEM buffer.
Tensor-core accumulation drops low bits over a long K, so the MMA warp commits every CHUNK K-tiles
and the epilogue adds the chunks into an FP32 running sum with round-to-nearest.

Tile order and split-K ranges come from the `mm` core; the producer, MMA and epilogue differ
from `mm` because every stage holds several planes and every K-step issues several MMAs.
"""

import functools

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton.tools.tensor_descriptor import TensorDescriptor

from triton.tlx.ops.kernels.mm import _sm100_core as _core

PAIRS_A_EXACT = ((0, 0), (0, 1), (0, 2))
PAIRS_B_EXACT = ((0, 0), (1, 0), (2, 0))
PAIRS_FP32 = ((0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0))

_SMEM_LIMIT = 232448
_TMEM_COLS = 512
_EPI_N = 64


@triton.jit
def _pick(d0, d1, d2, i: tl.constexpr):
    if i == 0:
        return d0
    elif i == 1:
        return d1
    else:
        return d2


@triton.jit
def _tile(tile, num_pid_m, num_pid_n, num_mn, k_tiles, SPLIT_K: tl.constexpr, GROUP_M: tl.constexpr):
    pm, pn = _core._compute_pid(tile % num_mn, GROUP_M * num_pid_n, num_pid_m, GROUP_M)
    k0, k1 = _core._compute_k_tile_range(tile, num_mn, k_tiles, SPLIT_K)
    return pm, pn, tile // num_mn, k0, k1


@triton.jit
def _fp32_planes_mm_kernel(  # noqa: C901
    a0,
    a1,
    a2,
    b0,
    b1,
    b2,  # host TMA descriptors, one per plane (unused planes repeat plane 0)
    c_ptr,
    M,
    N,
    K,
    stride_cs,
    stride_cm,
    stride_cn,
    NA: tl.constexpr,
    NB: tl.constexpr,
    NPAIR: tl.constexpr,
    PAIR_A: tl.constexpr,
    PAIR_B: tl.constexpr,
    A_KMAJOR: tl.constexpr,
    B_KMAJOR: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_TMEM: tl.constexpr,
    EPI_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    if A_KMAJOR:
        bufA = tlx.local_alloc((BM, BK), tl.bfloat16, NUM_STAGES * NA)
    else:
        bufA = tlx.local_alloc((BK, BM), tl.bfloat16, NUM_STAGES * NA)
    if B_KMAJOR:
        bufB = tlx.local_alloc((BN, BK), tl.bfloat16, NUM_STAGES * NB)
    else:
        bufB = tlx.local_alloc((BK, BN), tl.bfloat16, NUM_STAGES * NB)
    acc = tlx.local_alloc((BM, BN), tl.float32, NUM_TMEM, tlx.storage_kind.tmem)
    if CHUNK > 0:
        tsum = tlx.local_alloc((BM, BN), tl.float32, 1, tlx.storage_kind.tmem)
    full = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
    empty = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=NPAIR)
    tfull = tlx.alloc_barriers(num_barriers=NUM_TMEM, arrive_count=1)
    tempty = tlx.alloc_barriers(num_barriers=NUM_TMEM, arrive_count=1)

    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_mn = num_pid_m * num_pid_n
    num_tiles = num_mn * SPLIT_K
    k_tiles = tl.cdiv(K, BK)
    pid = tl.program_id(0)

    with tlx.async_tasks():
        with tlx.async_task("default", num_regs=192):  # epilogue: TMEM -> registers -> global
            t = 0
            for tile in range(pid, num_tiles, NUM_SMS):
                pm, pn, split, k0, k1 = _tile(tile, num_pid_m, num_pid_n, num_mn, k_tiles, SPLIT_K, GROUP_M)
                if CHUNK > 0:
                    n_chunks = tl.cdiv(k1 - k0, CHUNK)
                else:
                    n_chunks = 1
                offs_m = pm * BM + tl.arange(0, BM)
                for c in range(n_chunks):
                    tb = t % NUM_TMEM
                    tlx.barrier_wait(tfull[tb], (t // NUM_TMEM) & 1)
                    for s in tl.static_range(BN // EPI_N):
                        r = tlx.local_load(tlx.local_slice(acc[tb], [0, s * EPI_N], [BM, EPI_N]))
                        if CHUNK > 0:
                            sum_slice = tlx.local_slice(tsum[0], [0, s * EPI_N], [BM, EPI_N])
                            if c > 0:
                                r = r + tlx.local_load(sum_slice)
                            if c < n_chunks - 1:
                                tlx.local_store(sum_slice, r)
                        if c == n_chunks - 1:
                            offs_n = pn * BN + s * EPI_N + tl.arange(0, EPI_N)
                            ptrs = (c_ptr + split.to(tl.int64) * stride_cs + offs_m[:, None].to(tl.int64) * stride_cm +
                                    offs_n[None, :] * stride_cn)
                            tl.store(ptrs, r.to(c_ptr.dtype.element_ty),
                                     mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
                    tlx.barrier_arrive(tempty[tb], 1)
                    t += 1

        with tlx.async_task(num_warps=1, num_regs=48):  # MMA issuer
            t = 0
            it = 0
            for tile in range(pid, num_tiles, NUM_SMS):
                _, _, _, k0, k1 = _tile(tile, num_pid_m, num_pid_n, num_mn, k_tiles, SPLIT_K, GROUP_M)
                for kk in range(k0, k1):
                    if CHUNK > 0:
                        kc = (kk - k0) % CHUNK
                    else:
                        kc = kk - k0
                    tb = t % NUM_TMEM
                    if kc == 0:
                        tlx.barrier_wait(tempty[tb], ((t // NUM_TMEM) & 1) ^ 1)
                    st = it % NUM_STAGES
                    tlx.barrier_wait(full[st], (it // NUM_STAGES) & 1)
                    for p in tl.static_range(NPAIR):
                        a_op = bufA[st * NA + ((PAIR_A >> (2 * p)) & 3)]
                        b_op = bufB[st * NB + ((PAIR_B >> (2 * p)) & 3)]
                        if not A_KMAJOR:
                            a_op = tlx.local_trans(a_op)
                        if B_KMAJOR:
                            b_op = tlx.local_trans(b_op)
                        tlx.async_dot(a_op, b_op, acc[tb], use_acc=(kc + p) > 0, mBarriers=[empty[st]],
                                      out_dtype=tl.float32)
                    it += 1
                    chunk_end = kk == k1 - 1
                    if CHUNK > 0:
                        chunk_end = chunk_end or (kc == CHUNK - 1)
                    if chunk_end:
                        tlx.tcgen05_commit(tfull[tb])
                        t += 1

        with tlx.async_task(num_warps=1, num_regs=48):  # TMA producer
            it = 0
            for tile in range(pid, num_tiles, NUM_SMS):
                pm, pn, _, k0, k1 = _tile(tile, num_pid_m, num_pid_n, num_mn, k_tiles, SPLIT_K, GROUP_M)
                for kk in range(k0, k1):
                    st = it % NUM_STAGES
                    tlx.barrier_wait(empty[st], ((it // NUM_STAGES) & 1) ^ 1)
                    tlx.barrier_expect_bytes(full[st], 2 * BK * (NA * BM + NB * BN))
                    for i in tl.static_range(NA):
                        if A_KMAJOR:
                            tlx.async_descriptor_load(_pick(a0, a1, a2, i), bufA[st * NA + i], [pm * BM, kk * BK],
                                                      full[st])
                        else:
                            tlx.async_descriptor_load(_pick(a0, a1, a2, i), bufA[st * NA + i], [kk * BK, pm * BM],
                                                      full[st])
                    for j in tl.static_range(NB):
                        if B_KMAJOR:
                            tlx.async_descriptor_load(_pick(b0, b1, b2, j), bufB[st * NB + j], [pn * BN, kk * BK],
                                                      full[st])
                        else:
                            tlx.async_descriptor_load(_pick(b0, b1, b2, j), bufB[st * NB + j], [kk * BK, pn * BN],
                                                      full[st])
                    it += 1


@triton.jit
def _split3_kernel(x_ptr, p_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    h0 = x.to(tl.bfloat16)
    r = x - h0.to(tl.float32)
    h1 = r.to(tl.bfloat16)
    r = r - h1.to(tl.float32)
    h2 = r.to(tl.bfloat16)
    tl.store(p_ptr + offs, h0, mask=m)
    tl.store(p_ptr + n + offs, h1, mask=m)
    tl.store(p_ptr + n + n + offs, h2, mask=m)


def split3(x):
    """[3, *x.shape] bf16 planes with x == p0 + p1 + p2.

    The split is exact for zero and for every |x| >= 2^-110, whose lowest bit is at least the smallest bf16
    subnormal 2^-133. Below that the low planes round to the bf16 subnormal grid (absolute error <= 2^-134).
    """
    x = x.contiguous()
    p = torch.empty((3, ) + tuple(x.shape), dtype=torch.bfloat16, device=x.device)
    n = x.numel()
    _split3_kernel[(triton.cdiv(n, 4096), )](x, p, n, BLOCK=4096, num_warps=8)
    return p


def _code(idx):
    c = 0
    for k, v in enumerate(idx):
        c |= v << (2 * k)
    return c


@functools.lru_cache(maxsize=None)
def _num_sms(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


def _max_stages(BM, BN, BK, na, nb):
    """Most SMEM stages beside the barriers and the epilogue's BM x EPI_N fp32 layout-conversion scratch."""
    return (_SMEM_LIMIT - 1024 - BM * _EPI_N * 4) // (2 * BK * (na * BM + nb * BN))


def planes_mm(a_planes, b_planes, pairs, *, a_kmajor, b_kmajor, out_dtype=torch.float32, BM=None, BN=None, BK=None,
              num_stages=None, num_tmem=None, epi_n=_EPI_N, split_k=None, group_m=8, chunk_k=None):
    """C[M, N] = sum over pairs of A_i @ B_j.

    a_planes: list of bf16 [M, K] (a_kmajor) or [K, M] tensors; b_planes: list of bf16 [K, N] or [N, K] (b_kmajor).
    Parameters left as None take the `heuristic_config` value, with the stage count and the number of TMEM
    accumulators capped to what fits the tile (at least one of each, so a tile too large for the SM fails to
    compile with `OutOfResources`). TMEM holds `num_tmem` BM x BN fp32 accumulators plus, when
    `chunk_k` is nonzero, the chunk sum.
    """
    NA, NB = len(a_planes), len(b_planes)
    A0 = a_planes[0]
    dev = A0.device
    M, K = A0.shape if a_kmajor else A0.shape[::-1]
    N = b_planes[0].shape[0 if b_kmajor else 1]
    if None in (BM, BN, BK, num_stages, num_tmem, split_k, chunk_k):
        cfg = heuristic_config(M, N, K, NA, NB, a_kmajor, b_kmajor, _num_sms(dev))
        BM, BN, BK, split_k, chunk_k = (cfg[k] if v is None else v
                                        for k, v in (("BM", BM), ("BN", BN), ("BK", BK), ("split_k", split_k),
                                                     ("chunk_k", chunk_k)))
        if num_stages is None:
            num_stages = max(1, min(cfg["num_stages"], _max_stages(BM, BN, BK, NA, NB)))
        if num_tmem is None:
            num_tmem = max(1, min(cfg["num_tmem"], _TMEM_COLS // BN - (1 if chunk_k else 0)))
    a_block = [BM, BK] if a_kmajor else [BK, BM]
    b_block = [BN, BK] if b_kmajor else [BK, BN]
    for t in list(a_planes) + list(b_planes):
        if t.dtype != torch.bfloat16 or t.stride(-1) != 1 or t.shape[-1] % 8 or t.stride(0) % 8:
            raise ValueError("planes must be bf16 with unit inner stride and the inner dimension and row stride "
                             "multiples of 8 (TMA alignment)")
    da = [TensorDescriptor.from_tensor(t, a_block) for t in a_planes]
    db = [TensorDescriptor.from_tensor(t, b_block) for t in b_planes]
    da += [da[0]] * (3 - NA)
    db += [db[0]] * (3 - NB)
    k_tiles = triton.cdiv(K, BK)
    split_k = max(1, min(split_k, k_tiles))
    split_k = triton.cdiv(k_tiles, triton.cdiv(k_tiles, split_k))  # every split owns >= 1 K-tile
    if split_k == 1:
        c = torch.empty((M, N), dtype=out_dtype, device=dev)
        stride_cs = 0
    else:
        c = torch.empty((split_k, M, N), dtype=torch.float32, device=dev)
        stride_cs = c.stride(0)
    num_tiles = triton.cdiv(M, BM) * triton.cdiv(N, BN) * split_k
    nsm = _num_sms(dev)
    grid = (min(nsm, num_tiles), )
    _fp32_planes_mm_kernel[grid](*da, *db, c, M, N, K, stride_cs, c.stride(-2), c.stride(-1), NA=NA, NB=NB,
                                 NPAIR=len(pairs), PAIR_A=_code([p[0] for p in pairs]),
                                 PAIR_B=_code([p[1] for p in pairs]), A_KMAJOR=a_kmajor, B_KMAJOR=b_kmajor, BM=BM,
                                 BN=BN, BK=BK, NUM_STAGES=num_stages, NUM_TMEM=num_tmem, EPI_N=epi_n, SPLIT_K=split_k,
                                 GROUP_M=group_m, NUM_SMS=nsm, CHUNK=(chunk_k // BK if chunk_k else 0), num_warps=4)
    if split_k > 1:
        c = c.sum(0).to(out_dtype)
    return c


def _rows(t):
    """`t` or `t.T`, whichever has a unit inner stride (a contiguous copy if neither), and whether it is `t.T`."""
    if t.stride(-1) == 1:
        return t, False
    if t.stride(0) == 1:
        return t.T, True
    return t.contiguous(), False


def _pairs(na, nb):
    if na == 1 and nb == 1:
        return ((0, 0), )
    if na == 1:
        return PAIRS_A_EXACT
    if nb == 1:
        return PAIRS_B_EXACT
    return PAIRS_FP32


def heuristic_config(M, N, K, na, nb, a_kmajor, b_kmajor, num_sms):
    """Launch config for `planes_mm`, tuned on MoE router GEMMs (T = 16384 tokens, model dim D, E = 256 experts).

    The operand layout selects the tile: row-major A and B (logits x @ W: long K, narrow N) take a 128x256 tile
    with one TMEM buffer (with the chunk sum this fills TMEM); every other layout (dgrad dL @ W^T, wgrad x^T @ dL)
    takes 128x128 with two. FP32 @ FP32 operands issue six MMAs per K-step, so their chunks are shorter. Split-K
    fills the SMs when there are fewer output tiles than SMs, and the stage count is the most that fits shared memory.
    """
    npair = len(_pairs(na, nb))
    if a_kmajor and not b_kmajor:
        cfg = {"BM": 128, "BN": 256, "num_tmem": 1}
        cfg.update({"BK": 64, "num_stages": 4, "chunk_k": 512} if npair ==
                   1 else {"BK": 32, "num_stages": 3, "chunk_k": 256})
    elif a_kmajor:
        cfg = {"BM": 128, "BN": 128, "BK": 32, "num_stages": 4 if npair <= 3 else 3, "num_tmem": 2, "chunk_k": 64}
    else:
        cfg = {"BM": 128, "BN": 128, "BK": 64, "num_stages": 3, "num_tmem": 2, "chunk_k": 256}
    if npair == 6:
        # Six MMAs per K-step: a 256-wide chunk accumulates up to 48 MMAs in TMEM, ~2e-6 relative error at K=1032
        # against ~7e-7 with 64.
        cfg["chunk_k"] = 64
    cfg["num_stages"] = min(cfg["num_stages"], _max_stages(cfg["BM"], cfg["BN"], cfg["BK"], na, nb))
    tiles = triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"])
    cfg["split_k"] = max(1, min(num_sms // tiles, triton.cdiv(K, cfg["BK"]) // 4))
    return cfg


def mm_fp32(a, b, *, out_dtype=torch.float32, space="heuristic"):
    """FP32-accurate `a @ b` for float32 or bfloat16 operands; see `triton.tlx.ops.mm_fp32`."""
    del space  # one analytically chosen config
    a_rows, a_t = _rows(a)
    b_rows, b_t = _rows(b)
    a_planes = [a_rows] if a.dtype == torch.bfloat16 else list(split3(a_rows))
    b_planes = [b_rows] if b.dtype == torch.bfloat16 else list(split3(b_rows))
    a_kmajor, b_kmajor = not a_t, b_t
    M, K = a.shape
    N = b.shape[1]
    cfg = heuristic_config(M, N, K, len(a_planes), len(b_planes), a_kmajor, b_kmajor, _num_sms(a.device))
    return planes_mm(a_planes, b_planes, _pairs(len(a_planes), len(b_planes)), a_kmajor=a_kmajor, b_kmajor=b_kmajor,
                     out_dtype=out_dtype, **cfg)
