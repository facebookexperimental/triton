"""sm80 L1 correctness for ``tlx.ops.addmm``."""

import pytest
import torch
from triton._internal_testing import is_cuda
from triton.tlx.ops import InvalidInput
from triton.tlx.ops import addmm as tlx_addmm
from triton.tlx.ops.kernels.addmm import sm80

pytestmark = pytest.mark.skipif(not (is_cuda() and torch.cuda.get_device_capability() == (8, 0)),
                                reason="requires an sm80 GPU")


def _inputs(m, n, k, a_row_stride=None, seed=0, scale=1.0):
    torch.manual_seed(seed)
    a = torch.randn((m, a_row_stride or k), device="cuda", dtype=torch.bfloat16)[:, :k] * scale
    b = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((n, ), device="cuda", dtype=torch.bfloat16)
    return bias, a, b


def _reference(bias, a, b):
    # One BF16 rounding of the FP32 sum, as the kernel does; only the summation order differs.
    return torch.addmm(bias.float(), a.float(), b.float()).to(torch.bfloat16)


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=8e-3 * expected.abs().max().item(), rtol=8e-3)


@pytest.mark.parametrize(
    "m, n, k",
    [(128, 128, 128),  # one tile
        (129, 256, 320),  # the last row block shifted back 127 rows
        (200, 128, 256),  # BLOCK_K 32, fewer tiles than CTAs
     (1000, 768, 384), (4096, 1536, 96),  # 64 does not divide K: three k-steps of 32
     (12345, 1280, 448), (65536, 1536, 320),  # tiles handed out by the counter past the first wave
    ],
)
def test_addmm(m, n, k):
    bias, a, b = _inputs(m, n, k, seed=m + n + k)
    actual = tlx_addmm(bias, a, b)
    _assert_close(actual, _reference(bias, a, b))
    torch.testing.assert_close(tlx_addmm(bias, a, b), actual, atol=0, rtol=0)


def test_addmm_out_and_strided_a():
    m, n, k = 3000, 384, 192
    bias, a, b = _inputs(m, n, k, a_row_stride=k + 64, scale=8.0)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    actual = tlx_addmm(bias, a, b, out=out)
    assert actual is out
    _assert_close(actual, _reference(bias, a, b))


@pytest.mark.parametrize(
    "case",
    ["bias_2d", "fp16", "small_m", "ragged_n", "one_k_step", "ragged_k", "b_col_major", "space"],
)
def test_addmm_rejects(case):
    bias, a, b = _inputs(512, 256, 256)
    kwargs = {}
    if case == "bias_2d":
        bias = bias.expand(512, 256).contiguous()
    elif case == "fp16":
        bias, a, b = bias.half(), a.half(), b.half()
    elif case == "small_m":
        a = a[:100]
    elif case == "ragged_n":
        b, bias = b[:, :200], bias[:200]
    elif case == "one_k_step":
        a, b = a[:, :64], b[:64]
    elif case == "ragged_k":
        a, b = a[:, :200], b[:200]
    elif case == "b_col_major":
        b = b.t().contiguous().t()
    elif case == "space":
        kwargs["space"] = "smoke"
    with pytest.raises(InvalidInput):
        tlx_addmm(bias, a, b, **kwargs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_addmm_direct_rejects_non_bf16(dtype):
    # The importable entry point bypasses the catalog's dtype guard, so it checks BF16 itself.
    bias, a, b = _inputs(512, 256, 256)
    with pytest.raises(InvalidInput):
        sm80.addmm(bias.to(dtype), a.to(dtype), b.to(dtype))


def test_block_k():
    assert [sm80.block_k(k) for k in (96, 128, 256, 384, 640, 1024)] == [32, 64, 32, 64, 64, 64]
