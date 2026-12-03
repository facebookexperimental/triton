"""autoWS fused RMSNorm + GEMM: one TMA-loaded tile feeds both registers and an MMA.

out = rsqrt(mean(x^2) + eps) * (x @ w^T). The x tile is read into registers for
the sum of squares and is also the MMAv5 A operand, so warp specialization has
to give one SMEM buffer two consumers (a register consumer and an MMA) and
release it only after both are done.
"""

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_blackwell


@triton.jit
def rmsnorm_matmul_kernel(x_ptr, w_ptr, out_ptr, M, N, K, eps, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          NUM_SMS: tl.constexpr):
    x_desc = tl.make_tensor_descriptor(x_ptr, [M, K], [K, 1], [BM, BK])
    w_desc = tl.make_tensor_descriptor(w_ptr, [N, K], [K, 1], [BN, BK])
    num_pid_n = tl.cdiv(N, BN)
    num_tiles = tl.cdiv(M, BM) * num_pid_n
    for tile_id in tl.range(tl.program_id(0), num_tiles, NUM_SMS, warp_specialize=True):
        om = (tile_id // num_pid_n) * BM
        on = (tile_id % num_pid_n) * BN
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        sum_sq = tl.zeros((BM, ), dtype=tl.float32)
        for k in range(0, K, BK):
            x = x_desc.load([om, k])
            w = w_desc.load([on, k])
            acc = tl.dot(x, w.T, acc)
            xf = x.to(tl.float32)
            sum_sq += tl.sum(xf * xf, axis=1)
        rstd = 1.0 / tl.sqrt_rn(sum_sq / K + eps)
        out = acc * rstd[:, None]
        rm = om + tl.arange(0, BM)
        rn = on + tl.arange(0, BN)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        tl.store(out_ptr + rm[:, None] * N + rn[None, :], out, mask=mask)


@pytest.mark.parametrize("num_stages", [2, 3])
@pytest.mark.parametrize("M, N, K", [(1024, 1024, 512), (1000, 768, 128), (2048, 512, 64)])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_autows_rmsnorm_matmul(M, N, K, num_stages):
    with triton.knobs.nvidia.scope():
        triton.knobs.nvidia.use_meta_ws = True
        BM, BN, BK = 128, 128, 64
        NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
        triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
        torch.manual_seed(0)
        # Small integers are exact in bf16, and their products and sums are
        # exact in FP32, so x @ w^T and the sum of squares are exact. Only the
        # reciprocal square root rounds.
        x = torch.randint(-4, 5, (M, K), device="cuda").to(torch.bfloat16)
        w = torch.randint(-4, 5, (N, K), device="cuda").to(torch.bfloat16)
        eps = 1e-6
        out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
        kernel = rmsnorm_matmul_kernel[(NUM_SMS, )](x, w, out, M, N, K, eps, BM, BN, BK, NUM_SMS, num_warps=4,
                                                    num_stages=num_stages)
        ttgir = kernel.asm["ttgir"]
        assert "ttg.warp_specialize" in ttgir, "Expected warp specialization in IR"
        # x is loaded once and shared by the register consumer and the MMA.
        assert ttgir.count("ttng.async_tma_copy_global_to_local") == 2, "Expected one TMA load each for x and w"
        x32 = x.float()
        rstd = 1.0 / torch.sqrt(x32.square().sum(dim=1, keepdim=True) / K + eps)
        ref = (x32.double() @ w.double().T).float() * rstd
        torch.testing.assert_close(out, ref, atol=0, rtol=2e-7)
