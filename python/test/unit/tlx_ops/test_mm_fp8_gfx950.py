"""gfx950 public-API coverage for ``tlx.ops.mm_fp8``."""

from __future__ import annotations

import pytest
import torch

from triton._internal_testing import is_hip_cdna4

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")


def _inputs(m, n, k, *, seed=43):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    a = (torch.randn(m, k, device="cuda", generator=generator) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device="cuda", generator=generator) * 0.5).to(torch.float8_e4m3fn)
    a_scale = torch.rand(m, device="cuda", generator=generator) * 0.02 + 0.01
    b_scale = torch.rand(n, device="cuda", generator=generator) * 0.02 + 0.01
    return a, a_scale, b, b_scale


def _reference(a, a_scale, b, b_scale):
    # FP32 products of E4M3 values are exact; the kernel differs only in the order of the FP32 additions.
    return (a.float() @ b.float().T) * a_scale.view(-1, 1) * b_scale.view(1, -1)


def _check(out, reference):
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), reference, rtol=2**-7, atol=1e-3)


def test_mm_fp8_gfx950_catalog_entry():
    from triton.tlx.ops._catalog import CATALOG, has_impl, impl_for
    from triton.tlx.ops.kernels.mm_fp8.gfx950 import mm_fp8

    specs = [spec for spec in CATALOG if (spec.op, spec.arch) == ("mm_fp8", "gfx950")]
    assert len(specs) == 1
    assert specs[0].dtypes == frozenset({"float8_e4m3fn"})
    assert not specs[0].supports_backward
    assert specs[0].accepts({"K": 8192}) and not specs[0].accepts({"K": 96})
    assert has_impl("mm_fp8", "gfx950")
    implementation, _ = impl_for("mm_fp8", arch="gfx950")
    assert implementation is mm_fp8


def _correctness_shapes():
    from triton.tlx.ops.kernels.mm_fp8._shapes import CORRECTNESS_SHAPES

    return CORRECTNESS_SHAPES


@pytest.mark.parametrize("shape", _correctness_shapes())
def test_mm_fp8_gfx950_public_numerics(shape):
    from triton.tlx.ops import mm_fp8

    inputs = _inputs(*shape)
    _check(mm_fp8(*inputs), _reference(*inputs))


@pytest.mark.parametrize("shape", [(1, 64, 128), (130, 200, 384), (257, 1000, 1024)])
def test_mm_fp8_gfx950_ragged_m_n(shape):
    from triton.tlx.ops import mm_fp8

    inputs = _inputs(*shape)
    _check(mm_fp8(*inputs), _reference(*inputs))


def test_mm_fp8_gfx950_column_scales_and_out():
    from triton.tlx.ops import mm_fp8

    a, a_scale, b, b_scale = _inputs(300, 512, 1024)
    storage = torch.full((300, 600), -1.0, dtype=torch.bfloat16, device="cuda")
    out = storage[:, 40:552]
    result = mm_fp8(a, a_scale.view(-1, 1), b, b_scale.view(-1, 1), out=out)
    assert result is out
    _check(out, _reference(a, a_scale, b, b_scale))
    assert (storage[:, :40] == -1).all() and (storage[:, 552:] == -1).all()


def test_mm_fp8_gfx950_buffer_range_guard():
    from triton.tlx.ops.kernels.mm_fp8 import gfx950

    assert gfx950._buffer_addressable(2048, 18432, 8192, 18432)
    # Row 58368 of a 65536 x 18432 output starts 2,151,677,952 bytes in, past the descriptor.
    assert not gfx950._buffer_addressable(65536, 18432, 8192, 18432)
    assert not gfx950._buffer_addressable(262144 + 256, 4096, 8192, 4096)  # A beyond 2 GiB


def test_mm_fp8_gfx950_output_beyond_buffer_range():
    from triton.tlx.ops import mm_fp8

    # 4096 x 4096 x 512 takes the 256x256 interwave kernel; with this row stride the last rows of the output lie
    # past 2 GiB from its base, so it must take the simple kernel instead of dropping their stores.
    m, n, k, stride = 4096, 4096, 512, 266240
    a, a_scale, b, b_scale = _inputs(m, n, k)
    storage = torch.full((m, stride), -1.0, dtype=torch.bfloat16, device="cuda")
    out = storage[:, :n]
    mm_fp8(a, a_scale, b, b_scale, out=out)
    _check(out, _reference(a, a_scale, b, b_scale))


def test_mm_fp8_gfx950_matches_rowwise_scaled_mm():
    from triton.tlx.ops import mm_fp8

    a, a_scale, b, b_scale = _inputs(512, 768, 2048)
    expected = torch._scaled_mm(a, b.T, scale_a=a_scale.view(-1, 1), scale_b=b_scale.view(1, -1),
                                out_dtype=torch.bfloat16)
    torch.testing.assert_close(mm_fp8(a, a_scale, b, b_scale).float(), expected.float(), rtol=2**-7, atol=1e-3)


@pytest.mark.parametrize(
    "case",
    ["k_not_multiple", "bf16_operands", "bf16_scale", "scale_shape", "noncontiguous", "out_dtype", "space"],
)
def test_mm_fp8_gfx950_rejects_invalid_inputs(case):
    from triton.tlx.ops import InvalidInput, mm_fp8

    a, a_scale, b, b_scale = _inputs(128, 128, 256)
    kwargs = {}
    if case == "k_not_multiple":
        a, a_scale, b, b_scale = _inputs(128, 128, 96)
    elif case == "bf16_operands":
        a = a.to(torch.bfloat16)
    elif case == "bf16_scale":
        a_scale = a_scale.to(torch.bfloat16)
    elif case == "scale_shape":
        b_scale = b_scale[:64]
    elif case == "noncontiguous":
        b = torch.cat([b, b], dim=1)[:, ::2]
    elif case == "out_dtype":
        kwargs["out"] = torch.empty(128, 128, dtype=torch.float32, device="cuda")
    elif case == "space":
        kwargs["space"] = "full"
    with pytest.raises(InvalidInput):
        mm_fp8(a, a_scale, b, b_scale, **kwargs)
