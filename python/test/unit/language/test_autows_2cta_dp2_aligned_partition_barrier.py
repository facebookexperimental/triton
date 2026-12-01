"""autoWS 2-CTA, data-partition-2 persistent TMA addmm (BM256 BN256 BK64, ES8) returns NaN when its
partition-local named barriers use the non-aligned `barrier.sync` form and ptxas >= 13.0 assembles it.
Kernel source is Inductor's Blackwell WS template output for bias + A @ B, M=2048 N=4096 K=16384 bf16."""

import os

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_blackwell


@triton.jit
def g105_2cta_dp2_addmm(in_ptr0, arg_A, arg_B, out_ptr0, ws_ptr):
    EVEN_K : tl.constexpr = True
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 256
    BLOCK_K : tl.constexpr = 64
    GROUP_M : tl.constexpr = 8
    EPILOGUE_SUBTILE : tl.constexpr = 8
    WARP_SPECIALIZE : tl.constexpr = True
    FLATTEN : tl.constexpr = False
    USE_META_WS : tl.constexpr = True
    DATA_PARTITION_FACTOR : tl.constexpr = 2
    SEPARATE_EPILOGUE_STORE : tl.constexpr = False
    TWO_CTAS : tl.constexpr = True
    A_ROW_MAJOR : tl.constexpr = True
    B_ROW_MAJOR : tl.constexpr = False
    NUM_SMS : tl.constexpr = 148
    TMA_SIZE : tl.constexpr = 128
    TMA_EXPERIMENTAL_API : tl.constexpr = False
    HOST_SIDE_TMA : tl.constexpr = False
    ctas_per_cga : tl.constexpr = (2, 1, 1)
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    A = arg_A
    B = arg_B
    XBLOCK: tl.constexpr = BLOCK_M
    YBLOCK: tl.constexpr = BLOCK_N // EPILOGUE_SUBTILE
    tma_descriptor0 = tl.make_tensor_descriptor(in_ptr0, shape=[4096], strides=[1], block_shape=[YBLOCK])
    tma_descriptor1 = tl.make_tensor_descriptor(out_ptr0, shape=[2048, 4096], strides=[4096, 1], block_shape=[XBLOCK, YBLOCK])

    M = 2048
    N = 4096
    K = 16384
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    start_pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    # even M-tile count so CTAs pair into clusters; must match blackwell_persistent_mm_grid
    grid_m = (grid_m + 1) // 2 * 2
    grid_n = tl.cdiv(N, BLOCK_N)
    k_tiles = tl.cdiv(K, BLOCK_K)
    num_tiles = grid_m * grid_n

    a_desc = tl.make_tensor_descriptor(base=A, shape=[2048, 16384], strides=[16384, 1], block_shape=[256, 64])
    b_desc = tl.make_tensor_descriptor(base=B, shape=[4096, 16384], strides=[16384, 1], block_shape=[256, 64])

    # tile_id_c is used in the epilogue to break the dependency between
    # the prologue and the epilogue
    tile_id_c = start_pid - NUM_SMS
    num_pid_in_group = GROUP_M * grid_n
    for tile_id in tl.range(
        start_pid,
        num_tiles,
        NUM_SMS,
        flatten=FLATTEN,
        warp_specialize=WARP_SPECIALIZE,
        data_partition_factor=DATA_PARTITION_FACTOR,
        separate_epilogue_store=SEPARATE_EPILOGUE_STORE,
    ):
        pid_m, pid_n = _compute_pid_g105_2cta_dp2_addmm(
            tile_id, num_pid_in_group, grid_m, GROUP_M
        )
        offs_am = pid_m * BLOCK_M
        offs_bn = pid_n * BLOCK_N
        offs_am_desc = offs_am.to(tl.int32)
        offs_bn_desc = offs_bn.to(tl.int32)

        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_K
            offs_k_desc = offs_k.to(tl.int32)
            a = a_desc.load(
                [offs_am_desc, offs_k_desc]
                if A_ROW_MAJOR
                else [offs_k_desc, offs_am_desc],
            )
            b = b_desc.load(
                [offs_k_desc, offs_bn_desc]
                if B_ROW_MAJOR
                else [offs_bn_desc, offs_k_desc],
            )
            accumulator += tl.dot(
                a if A_ROW_MAJOR else a.T,
                b if B_ROW_MAJOR else b.T,
                allow_tf32=ALLOW_TF32,
                two_ctas=True,
            )

        tile_id_c += NUM_SMS
        pid_m, pid_n = _compute_pid_g105_2cta_dp2_addmm(
            tile_id_c, num_pid_in_group, grid_m, GROUP_M
        )
        offs_cm = pid_m * BLOCK_M
        offs_cn = pid_n * BLOCK_N
        subtiles = _subtile_accumulator_g105_2cta_dp2_addmm(accumulator, BLOCK_M, BLOCK_N, EPILOGUE_SUBTILE)
        for i in tl.static_range(EPILOGUE_SUBTILE):
            subtile = subtiles[i]
            offs_cn_i = offs_cn + i * (BLOCK_N // EPILOGUE_SUBTILE)
            xoffset = offs_cm
            xindex = (xoffset + tl.arange(0, XBLOCK))[:, None]
            xmask = xindex < 2048
            yoffset = offs_cn_i
            yindex = (yoffset + tl.arange(0, YBLOCK))[None, :, ]
            ymask = yindex < 4096
            tmp0 = tl.trans(tma_descriptor0.load([yoffset])[:, None], [1, 0]).to(tl.float32)
            tmp1 = subtile + tmp0
            tma_descriptor1.store([xoffset, yoffset], tl.broadcast_to(tmp1, [XBLOCK, YBLOCK]).to(tl.bfloat16))

@triton.jit
def _compute_pid_g105_2cta_dp2_addmm(tile_id, num_pid_in_group, grid_m, GROUP_M: tl.constexpr):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    GROUP_M = min(grid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (tile_id % GROUP_M)
    pid_n = (tile_id % num_pid_in_group) // GROUP_M
    return pid_m, pid_n


@triton.jit
def _subtile_accumulator_g105_2cta_dp2_addmm(
    acc,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUBTILE_FACTOR: tl.constexpr,
):
    """
    Recursively split an accumulator into SUBTILE_FACTOR pieces using
    reshape + permute + split operations.

    Args:
        acc: The accumulator tensor of shape (BLOCK_M, BLOCK_N)
        BLOCK_M: The M dimension size (constexpr)
        BLOCK_N: The N dimension size (constexpr)
        SUBTILE_FACTOR: Must be a power of 2. The number of pieces to split into (constexpr)

    Returns:
        A tuple of SUBTILE_FACTOR tensors, each of shape (BLOCK_M, BLOCK_N // SUBTILE_FACTOR)
    """
    # SUBTILE_FACTOR must be a power of 2
    tl.static_assert(SUBTILE_FACTOR > 0, "SUBTILE_FACTOR must be positive")
    tl.static_assert((SUBTILE_FACTOR & (SUBTILE_FACTOR - 1)) == 0, "SUBTILE_FACTOR must be a power of 2")

    if SUBTILE_FACTOR == 1:
        # Base case: no subtiling needed, return the input as a single-element tuple
        return (acc,)
    else:
        # Recursive case: split into 2 halves, then recursively split each half
        tl.static_assert(BLOCK_N % 2 == 0)
        acc = tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2))
        acc = tl.permute(acc, (0, 2, 1))
        left, right = tl.split(acc)
        # Recursively split each half
        left_subtiles = _subtile_accumulator_g105_2cta_dp2_addmm(left, BLOCK_M, BLOCK_N // 2, SUBTILE_FACTOR // 2)
        right_subtiles = _subtile_accumulator_g105_2cta_dp2_addmm(right, BLOCK_M, BLOCK_N // 2, SUBTILE_FACTOR // 2)
        # Concatenate the tuples
        return left_subtiles + right_subtiles

@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_autows_2cta_dp2_addmm_no_nan(monkeypatch):
    monkeypatch.setenv("TRITON_USE_META_WS", "1")
    triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    M, N, K = 2048, 4096, 16384
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(M, K, generator=g, device="cuda").bfloat16()
    b = torch.randn(N, K, generator=g, device="cuda").bfloat16().t()  # column-major B
    bias = torch.randn(N, generator=g, device="cuda").bfloat16()
    ref = (bias.float() + a.float() @ b.float())
    for _ in range(3):
        out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
        ws = torch.empty(37888, dtype=torch.uint8, device="cuda")
        g105_2cta_dp2_addmm[(128, 1, 1)](bias, a, b, out, ws, num_warps=4, num_stages=6, ctas_per_cga=(2, 1, 1))
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"{(~torch.isfinite(out)).sum().item()} non-finite outputs"
        rel = ((out.float() - ref).abs().max() / ref.abs().max()).item()
        assert rel < 2e-2, rel
