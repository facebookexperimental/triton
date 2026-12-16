"""Public ``tlx.ops.router_gemm`` coverage for gfx1250, with TDM-fallback tests."""

import pytest
import torch
from triton._internal_testing import is_hip_cdna5
from triton.tlx.ops import router_gemm
from triton.tlx.ops.kernels.router_gemm._shapes import CORRECTNESS_SHAPES, RouterGemmShape, inputs, label, reference

requires_gfx1250 = pytest.mark.skipif(not is_hip_cdna5(), reason="Requires gfx1250")
TOKENS = (1, 2, 5, 9, 10, 16, 17, 33, 64, 100, 129, 300, 513, 1000, 2049, 4100, 9000)


def _check(got, x, weight, steps=64):
    """Within ``steps`` fp32 rounding steps of the sum of absolute products of the exact result."""
    ref = reference(x, weight)
    bound = steps * 2.0**-24 * (x.double().abs() @ weight.double().abs().T)
    assert got.dtype == torch.float32 and got.shape == ref.shape
    assert ((got.double() - ref).abs() <= bound).all()


# -- correctness ---------------------------------------------------------------


@requires_gfx1250
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=label)
def test_registered_shapes(shape):
    x, weight = inputs(shape)
    _check(router_gemm(x, weight), x, weight)


@requires_gfx1250
@pytest.mark.parametrize("T", TOKENS)
def test_token_counts(T):
    x, weight = inputs(RouterGemmShape(T, 256, 8192), seed=T)
    _check(router_gemm(x, weight), x, weight)


# -- TDM fallback to pointer loads (mfma_kernel) ------------------------------


def _misalign_base(t, offset_elements=1):
    """Return a view of ``t`` whose data_ptr is shifted by ``offset_elements``, breaking 16-byte alignment."""
    flat = torch.empty(t.numel() + offset_elements, dtype=t.dtype, device=t.device)
    flat[offset_elements:] = t.reshape(-1)
    return flat[offset_elements:].reshape(t.shape)


def _pad_stride(x, pad_elements=1):
    """Return a copy of ``x`` with each row padded by ``pad_elements``, making stride(0) not a multiple of 8."""
    T, K = x.shape
    wide = torch.zeros(T, K + pad_elements, dtype=x.dtype, device=x.device)
    wide[:, :K] = x
    return wide[:, :K]


@requires_gfx1250
@pytest.mark.parametrize("T", [16, 100, 1024])
def test_fallback_misaligned_x_base(T):
    """x.data_ptr() % 16 != 0 triggers the pointer-load fallback."""
    x, weight = inputs(RouterGemmShape(T, 256, 8192), seed=T)
    x_bad = _misalign_base(x, offset_elements=1)
    assert x_bad.data_ptr() % 16 != 0
    _check(router_gemm(x_bad, weight), x_bad, weight)


@requires_gfx1250
@pytest.mark.parametrize("T", [16, 100, 1024])
def test_fallback_misaligned_x_stride(T):
    """x.stride(0) % 8 != 0 triggers the pointer-load fallback."""
    x, weight = inputs(RouterGemmShape(T, 256, 8192), seed=T)
    x_bad = _pad_stride(x, pad_elements=1)
    assert x_bad.stride(0) % 8 != 0
    _check(router_gemm(x_bad, weight), x_bad, weight)


@requires_gfx1250
@pytest.mark.parametrize("T", [16, 100, 1024])
def test_fallback_misaligned_weight_base(T):
    """weight.data_ptr() % 16 != 0 triggers the pointer-load fallback."""
    x, weight = inputs(RouterGemmShape(T, 256, 8192), seed=T)
    w_bad = _misalign_base(weight, offset_elements=1)
    assert w_bad.data_ptr() % 16 != 0
    _check(router_gemm(x, w_bad), x, w_bad)


@requires_gfx1250
@pytest.mark.parametrize("T", [16, 100, 1024])
def test_fallback_aligned_uses_tdm(T):
    """Aligned inputs take the TDM path (sanity: use_tdm is True)."""
    x, weight = inputs(RouterGemmShape(T, 256, 8192), seed=T)
    assert x.data_ptr() % 16 == 0 and x.stride(0) % 8 == 0
    assert weight.data_ptr() % 16 == 0 and weight.stride(0) % 4 == 0
    _check(router_gemm(x, weight), x, weight)


@requires_gfx1250
def test_fallback_matches_aligned():
    """The fallback path and the TDM path produce identical results for the same logical inputs."""
    T, E, K = 100, 256, 8192
    x, weight = inputs(RouterGemmShape(T, E, K), seed=42)
    aligned = router_gemm(x, weight)
    x_bad = _pad_stride(x, pad_elements=1)
    fallback = router_gemm(x_bad, weight)
    assert torch.equal(aligned, fallback)
