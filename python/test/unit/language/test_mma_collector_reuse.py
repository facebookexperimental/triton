import pytest
import torch
import triton
import triton.language as tl
from triton._internal_testing import is_blackwell

pytestmark = pytest.mark.skipif(not is_blackwell(), reason="Requires Blackwell (sm100)")


@triton.jit
def _shared_a_dots_kernel(a_ptr, b1_ptr, b2_ptr, c1_ptr, c2_ptr, K, BM: tl.constexpr, BN: tl.constexpr,
                          BK: tl.constexpr):
    # Two dots per K step read the same shared-memory A tile, so their tcgen05.mma
    # instructions are candidates for A-collector reuse.
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[BM, K], strides=[K, 1], block_shape=[BM, BK])
    b1_desc = tl.make_tensor_descriptor(b1_ptr, shape=[BN, K], strides=[K, 1], block_shape=[BN, BK])
    b2_desc = tl.make_tensor_descriptor(b2_ptr, shape=[BN, K], strides=[K, 1], block_shape=[BN, BK])
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, num_stages=2):
        a = a_desc.load([0, k])
        b1 = b1_desc.load([0, k])
        b2 = b2_desc.load([0, k])
        acc1 = tl.dot(a, tl.trans(b1), acc1)
        acc2 = tl.dot(a, tl.trans(b2), acc2)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    tl.store(c1_ptr + offs_m[:, None] * BN + offs_n[None, :], acc1)
    tl.store(c2_ptr + offs_m[:, None] * BN + offs_n[None, :], acc2)


@pytest.mark.parametrize("BM, BN, BK", [(64, 64, 64), (64, 32, 64), (64, 64, 128), (128, 64, 64), (128, 64, 128)])
def test_shared_a_dots(BM, BN, BK, device):
    triton.set_allocator(lambda size, align, stream: torch.empty(size, device=device, dtype=torch.int8))
    torch.manual_seed(0)
    K = 512
    a = torch.randn(BM, K, device=device, dtype=torch.bfloat16)
    b1 = torch.randn(BN, K, device=device, dtype=torch.bfloat16)
    b2 = torch.randn(BN, K, device=device, dtype=torch.bfloat16)
    c1 = torch.empty(BM, BN, device=device, dtype=torch.float32)
    c2 = torch.empty_like(c1)
    kernel = _shared_a_dots_kernel[(1, )](a, b1, b2, c1, c2, K, BM=BM, BN=BN, BK=BK, num_warps=4)
    torch.testing.assert_close(c1, a.float() @ b1.float().T, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(c2, a.float() @ b2.float().T, atol=1e-3, rtol=1e-3)
    # The A collector is only used by 128-row instructions; an M=64 instruction
    # that reuses A from it computes a wrong result.
    ptx = kernel.asm["ptx"]
    if BM == 128:
        assert ".collector::a::fill" in ptx and ".collector::a::lastuse" in ptx
    else:
        assert ".collector::a" not in ptx
