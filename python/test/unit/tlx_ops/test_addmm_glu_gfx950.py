"""gfx950 correctness coverage for the fused addmm + GLU kernels.

Ported from the former tutorial suite's ``test_amd_addmm_glu`` case.
"""

import pytest
import torch

import triton
from triton._internal_testing import is_hip_cdna4
from triton.tlx.ops.kernels.fused.addmm_glu.gfx950 import KERNEL_REGISTRY, M, N, pytorch_baseline

KERNELS = ("tlx_baseline", "tlx_simple_async", "tlx_optimized_async", "tlx_optimized", "tlx_persistent")


def test_registry_matches_parametrize_list():
    assert tuple(KERNEL_REGISTRY) == KERNELS


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950 hardware (CDNA4)")
@pytest.mark.parametrize("K", [256, 512, 1024])
@pytest.mark.parametrize("kernel_name", KERNELS)
def test_addmm_glu_gfx950(kernel_name, K):
    device = triton.runtime.driver.active.get_active_torch_device()
    torch.manual_seed(0)
    a = torch.randn(M, K, device=device, dtype=torch.float16)
    b = torch.randn(K, N, device=device, dtype=torch.float16)
    bias = torch.randn(N, device=device, dtype=torch.float16)
    y = torch.randn(M, N, device=device, dtype=torch.float16)
    ref = pytorch_baseline(bias, a, b, y)
    out = KERNEL_REGISTRY[kernel_name](a, b, bias, y)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
