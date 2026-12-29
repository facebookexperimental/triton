"""autoWS data partitioning with an epilogue that loads back what it just stored."""

import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_blackwell
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def matmul_reload_kernel(a_desc, b_desc, C, D, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                         NUM_SMS: tl.constexpr, DP: tl.constexpr):
    num_pid_n = tl.cdiv(N, BN)
    for tile_id in tl.range(tl.program_id(0),
                            tl.cdiv(M, BM) * num_pid_n, NUM_SMS, flatten=False, warp_specialize=True,
                            data_partition_factor=DP):
        pid_m = tile_id // num_pid_n
        pid_n = tile_id % num_pid_n
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(tl.cdiv(K, BK)):
            a = a_desc.load([pid_m * BM, ki * BK])
            b = b_desc.load([pid_n * BN, ki * BK])
            acc = tl.dot(a, b.T, acc)
        offs_m = (pid_m * BM + tl.arange(0, BM))[:, None]
        offs_n = (pid_n * BN + tl.arange(0, BN))[None, :]
        c_ptrs = C + offs_m * N + offs_n
        tl.store(c_ptrs, tl.load(c_ptrs) + acc)
        tl.store(D + offs_m * N + offs_n, tl.load(c_ptrs) * 2.0)


@pytest.mark.parametrize("use_meta_ws", [False, True])
@pytest.mark.parametrize("dp, BM", [(1, 128), (2, 256)])
@pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell")
def test_autows_data_partition_reload(dp, BM, use_meta_ws):
    """With two data partitions, the second load of C used to move above the
    store to C, so D was computed from the old values."""
    with triton.knobs.nvidia.scope():
        triton.knobs.nvidia.use_meta_ws = use_meta_ws
        M, N, K, BN, BK = 512, 512, 256, 128, 64
        NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
        torch.manual_seed(0)
        A = torch.randn(M, K, device="cuda", dtype=torch.float16)
        B = torch.randn(N, K, device="cuda", dtype=torch.float16)
        C = torch.full((M, N), 3.0, device="cuda")
        D = torch.full((M, N), 5.0, device="cuda")
        num_tiles = triton.cdiv(M, BM) * triton.cdiv(N, BN)
        kernel = matmul_reload_kernel[(min(NUM_SMS,
                                           num_tiles), )](TensorDescriptor.from_tensor(A, [BM, BK]),
                                                          TensorDescriptor.from_tensor(B, [BN, BK]), C, D, M, N, K, BM,
                                                          BN, BK, NUM_SMS, dp, num_warps=4, num_stages=3)
        assert "ttg.warp_specialize" in kernel.asm["ttgir"], "Expected warp specialization in IR"
        ref = A.float() @ B.float().T + 3.0
        torch.testing.assert_close(C, ref, atol=1e-3, rtol=1e-5)
        torch.testing.assert_close(D, ref * 2.0, atol=1e-3, rtol=1e-5)
