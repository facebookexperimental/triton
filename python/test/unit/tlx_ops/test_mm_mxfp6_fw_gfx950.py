"""gfx950 coverage for the four-wave ``mm_mxfp6`` kernel (``kernels/mm_mxfp6/gfx950_fw.py``).

``supports`` runs anywhere; kernel numerics require a gfx950 (CDNA4) device.
"""

from __future__ import annotations

import pytest
import torch
from triton._internal_testing import is_hip_cdna4, swizzle_scale_to_5d

FORMATS = {"e2m3": (2, 1), "e3m2": (3, 3)}


def test_mm_mxfp6_fw_supports():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_fw import supports

    assert supports(65536, 1024, 4096, "natural")
    assert supports(8192, 8192, 8192, "cublas_blocked")
    assert supports(2048, 1024, 1024, "natural")
    # Partial tiles, K steps short of two K pairs per loop trip, split-K, other scale layouts and tile counts the
    # XCD remap cannot spread evenly go to the base kernels.
    assert not supports(65536 + 128, 1024, 4096, "natural")
    assert not supports(65536, 1024 + 128, 4096, "natural")
    assert not supports(264192, 1024, 512, "natural")
    assert not supports(65536, 1024, 4096 + 512, "natural")
    assert not supports(65536, 1024, 4096, "natural", split_k=2)
    assert not supports(65536, 1024, 4096, "mn_major")
    assert not supports(768, 768, 1024, "natural")


def _pack_fp6_dense(codes):
    rows, K = codes.shape
    quads = codes.reshape(rows, K // 4, 4).to(torch.int64)
    v0, v1, v2, v3 = (quads[..., i] for i in range(4))
    triples = torch.stack([v0 | ((v1 & 3) << 6), ((v1 >> 2) & 15) | ((v2 & 15) << 4), ((v2 >> 4) & 3) | (v3 << 2)],
                          dim=-1).reshape(rows, -1)
    packed = torch.zeros((rows, K), dtype=torch.uint8, device=codes.device)
    packed[:, :triples.shape[-1]] = triples.to(torch.uint8)
    return packed


def _decode_fp6(codes, ebits, bias):
    mbits = 5 - ebits
    sign = (codes >> 5) & 1
    exponent = (codes >> mbits) & ((1 << ebits) - 1)
    mantissa = (codes & ((1 << mbits) - 1)).to(torch.float64) / 2**mbits
    normal = (1.0 + mantissa) * torch.exp2(exponent.to(torch.float64) - bias)
    denormal = mantissa * 2.0**(1 - bias)
    magnitude = torch.where(exponent == 0, denormal, normal)
    return torch.where(sign == 1, -magnitude, magnitude)


def _to_blocked(scale):
    rows, groups = scale.shape
    padded = torch.nn.functional.pad(scale.view(torch.uint8), (0, 0, 0, -rows % 128), value=127)
    return swizzle_scale_to_5d(padded[None], padded.shape[0] // 128, groups // 4).view(torch.float8_e8m0fnu)


def _random_case(M, N, K, a_format, b_format, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    ref_a = _decode_fp6(a_codes, *FORMATS[a_format]) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    ref_b = _decode_fp6(b_codes, *FORMATS[b_format]) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    operands = (_pack_fp6_dense(a_codes), sa.view(torch.float8_e8m0fnu), _pack_fp6_dense(b_codes),
                sb.view(torch.float8_e8m0fnu))
    return operands, ref_a, ref_b


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(2048, 1024, 1024), (2048, 2048, 2048), (4096, 1024, 4096)])
@pytest.mark.parametrize("a_format,b_format", [("e2m3", "e3m2"), ("e3m2", "e2m3")])
def test_mm_mxfp6_fw_random(M, N, K, a_format, b_format):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_fw import mm_mxfp6, supports

    assert supports(M, N, K, "natural")
    (a, sa, b, sb), ref_a, ref_b = _random_case(M, N, K, a_format, b_format)
    reference = ref_a @ ref_b.T
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, sa, b, sb, out=out, a_format=a_format, b_format=b_format)
    assert result is out
    # Native MFMA can lose small terms while aligning products with widely differing exponents. Bound cancellation
    # error by the sum of magnitudes.
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (ref_a.abs() @ ref_b.abs().T)
    error = (result.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    blocked = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), out=blocked, sf_layout="cublas_blocked", a_format=a_format,
             b_format=b_format)
    assert torch.equal(blocked, result)
    assert torch.equal(mm_mxfp6(a, sa, b, sb, a_format=a_format, b_format=b_format), result)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(2048, 1024, 512), (2048 + 64, 1024, 1024), (768, 768, 1024)])
def test_mm_mxfp6_fw_falls_back(M, N, K):
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_fw import mm_mxfp6, supports

    assert not supports(M, N, K, "natural")
    (a, sa, b, sb), _, _ = _random_case(M, N, K, "e2m3", "e3m2")
    assert torch.equal(mm_mxfp6(a, sa, b, sb), gfx950.mm_mxfp6(a, sa, b, sb))


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_fw_clock_breakdown():
    """The timing build records each tile's prologue, K-loop and epilogue clocks and computes the same result."""
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_fw import launch, mm_mxfp6

    M, N, K = 2048, 1024, 2048
    (a, sa, b, sb), _, _ = _random_case(M, N, K, "e2m3", "e3m2")
    clk = torch.zeros((M // 256 * (N // 256), 4), dtype=torch.int64, device="cuda")
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    launch(a, sa, b, sb, out, "e2m3", "e3m2", False, clk=clk)
    assert torch.all(clk[:, :3] > 0)
    assert torch.equal(out, mm_mxfp6(a, sa, b, sb))


def test_mm_mxfp6_fw_routes():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _FW_SHAPES, _routes_to_fw

    for M, N, K in _FW_SHAPES:
        assert _routes_to_fw(M, N, K, 1, "natural")
        assert _routes_to_fw(M, N, K, 1, "cublas_blocked")
        assert not _routes_to_fw(M, N, K, 1, "mfma_preshuffled")
        assert not _routes_to_fw(M, N, K, 2, "natural")
    # Shapes the kernel supports but where another route is faster stay off it.
    assert not _routes_to_fw(65536, 8192, 1024, 1, "natural")
    assert not _routes_to_fw(2048, 64512, 1024, 1, "cublas_blocked")


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp6_fw_route_matches_core(sf_layout):
    """`tlx.ops.mm_mxfp6` sends a routed shape to the four-wave kernel; it sums in the persistent core's order."""
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    M, N, K = 2048, 8192, 3072
    (a, sa, b, sb), _, _ = _random_case(M, N, K, "e2m3", "e3m2")
    if sf_layout == "cublas_blocked":
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    routed = mm_mxfp6(a, sa, b, sb, sf_layout=sf_layout, a_format="e2m3", b_format="e3m2")
    core = torch.empty_like(routed)
    gfx950_core.launch(a, sa, b, sb, core, "e2m3", "e3m2", sf_layout == "cublas_blocked")
    assert torch.equal(routed, core)
