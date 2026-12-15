"""gfx950 coverage for the short-M (M <= 128) ``tlx.ops.mm_mxfp6`` kernel.

Routing checks run anywhere; kernel numerics require a gfx950 (CDNA4) device.
"""

from __future__ import annotations

import pytest
import torch
from triton._internal_testing import is_hip_cdna4, swizzle_scale_to_5d

_FORMATS = {"e2m3": (2, 1), "e3m2": (3, 3)}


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


def _problem(M, N, K, a_format="e2m3", b_format="e3m2", seed=0):
    """Random packed operands, natural E8M0 scales and the FP64 reference with its error bound."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    reference_a = _decode_fp6(a_codes, *_FORMATS[a_format]) * torch.exp2(sa.double() - 127).repeat_interleave(32, 1)
    reference_b = _decode_fp6(b_codes, *_FORMATS[b_format]) * torch.exp2(sb.double() - 127).repeat_interleave(32, 1)
    reference = reference_a @ reference_b.T
    # Native MFMA can lose small terms while aligning products with widely
    # differing exponents. Bound cancellation error by the sum of magnitudes.
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    operands = (_pack_fp6_dense(a_codes), sa.view(torch.float8_e8m0fnu), _pack_fp6_dense(b_codes),
                sb.view(torch.float8_e8m0fnu))
    return operands, reference, tolerance


def _assert_matches(result, reference, tolerance):
    error = (result.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"


def test_mm_mxfp6_gfx950_short_m_supports():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import _plan, supports

    def tensors(M, N, K):
        a, b = torch.zeros((M, K), dtype=torch.uint8), torch.zeros((N, K), dtype=torch.uint8)
        sa, sb = torch.zeros((M, K // 32), dtype=torch.uint8), torch.zeros((N, K // 32), dtype=torch.uint8)
        return a, sa, b, sb, torch.empty((M, N), dtype=torch.bfloat16)

    assert supports(*tensors(85, 23040, 1792))
    assert supports(*tensors(128, 3584, 25600))
    assert supports(*tensors(1, 64, 128))
    assert not supports(*tensors(129, 256, 1024))
    assert not supports(*tensors(128, 256, 192))
    a, sa, b, sb, out = tensors(128, 256, 1024)
    assert not supports(a, sa, b, sb, torch.empty((256, 128), dtype=torch.bfloat16).T)
    # Tuned long-K shapes split K into at most 64 tiles per program.
    for N, K in ((3584, 25600), (3072, 18048)):
        bn, tiles, nbuf, split, wm, kts = _plan(128, N, K)
        assert split > 1 and kts <= 64 and kts * split >= K // 128 > kts * (split - 1)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,config", [
    # Default (untuned) configs: ragged M and N, one K tile, split K.
    (1, 64, 128, None),
    (64, 200, 512, None),
    (85, 448, 1024, None),
    (128, 1000, 4096, None),
    # Tuned table entries' code paths at small N: 96 columns as three 32-column dots, a 128-column split-K
    # program with a ragged last split (141 K tiles in 10 splits), two K tiles per stage, two waves.
    (85, 300, 1792, (96, 1, 4, 1)),
    (128, 256, 18048, (128, 1, 3, 10)),
    # Four 128-column stages leave no room for separate scale images: they share the ring's last slot.
    (85, 256, 25600, (128, 1, 4, 9)),
    (128, 192, 1024, (64, 2, 3, 1)),
    (85, 192, 2048, (64, 1, 4, 1, 2)),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_short_m_random(M, N, K, config, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    (a, sa, b, sb), reference, tolerance = _problem(M, N, K)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6_short_m(a, sa, b, sb, out, blocked=blocked, config=config)
    assert result is out
    _assert_matches(result, reference, tolerance)
    # Split-K partials are reduced in split order: repeated calls are bitwise equal.
    repeat = mm_mxfp6_short_m(a, sa, b, sb, torch.empty_like(out), blocked=blocked, config=config)
    assert torch.equal(repeat, result)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
def test_mm_mxfp6_gfx950_short_m_formats(a_format, b_format):
    from triton.tlx.ops import mm_mxfp6

    M, N, K = 85, 320, 1536
    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, a_format, b_format, seed=1)
    result = mm_mxfp6(a, sa, b, sb, a_format=a_format, b_format=b_format)
    _assert_matches(result, reference, tolerance)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(85, 448, 1024), (128, 192, 3584), (128, 256, 18048)])
def test_mm_mxfp6_gfx950_short_m_route_matches_native(M, N, K):
    """``mm_mxfp6`` routes M <= 128 to the short-M kernel; it agrees with the native kernel (split_k=2 keeps
    ``mm_mxfp6`` on the native path) within MFMA rounding, and natural and cuBLAS-blocked scales agree bitwise."""
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6 as gfx950_mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=2)
    routed = mm_mxfp6(a, sa, b, sb)
    direct = mm_mxfp6_short_m(a, sa, b, sb, torch.empty_like(routed))
    assert torch.equal(routed, direct)
    _assert_matches(routed, reference, tolerance)
    native = gfx950_mm_mxfp6(a, sa, b, sb, split_k=2, space="heuristic")
    _assert_matches(native, reference, tolerance)
    blocked = mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), sf_layout="cublas_blocked")
    assert torch.equal(blocked, routed)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_short_m_preserves_rows_outside_out():
    from triton.tlx.ops import mm_mxfp6

    M, N, K = 85, 384, 1792
    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=3)
    backing = torch.full((M + 64, N), -17, device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, sa, b, sb, out=backing[:M])
    _assert_matches(result, reference, tolerance)
    torch.testing.assert_close(backing[M:], torch.full_like(backing[M:], -17), rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,config,packed", [
    # A rows past M are not copied; three pair stages refill in turn.
    (85, 192, 3584, (64, 3, 1), (64, 1, 4, 1)),
    # Ragged N (the last column block has 8 rows); two stages.
    (128, 200, 1024, (64, 2, 1), (64, 1, 4, 1)),
    # 96 columns, split K with an odd tile count in the last split (a half-masked pair), and scale images
    # without padding (the padded ones do not fit next to the ring).
    (85, 96, 18048, (96, 2, 8), (96, 1, 4, 8)),
    # The 3072x18048 config: five splits of 30 K tiles (the last one 21), three stages (packed: pairs of K tiles,
    # so the splits match).
    (128, 128, 18048, (64, 3, 5), (64, 2, 3, 5)),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_short_m_dense(M, N, K, config, packed, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import mm_mxfp6_short_m

    (a, sa, b, sb), reference, tolerance = _problem(M, N, K, seed=4)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6_short_m(a, sa, b, sb, out, blocked=blocked, config=config, dense=True)
    assert result is out
    _assert_matches(result, reference, tolerance)
    # Same K tiles, splits and MFMA order as the packed-stage kernel: bitwise equal.
    expected = mm_mxfp6_short_m(a, sa, b, sb, torch.empty_like(out), blocked=blocked, config=packed, dense=False)
    assert torch.equal(result, expected)


def test_mm_mxfp6_gfx950_short_m_dense_routing():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_short_m import _dense_config

    assert _dense_config(85, 15360, 3584) == (64, 3, 1)
    assert _dense_config(128, 15360, 3584) == (64, 2, 1)
    assert _dense_config(128, 3072, 18048) == (64, 3, 5)
    assert _dense_config(128, 3584, 25600) is None
    assert _dense_config(128, 1000, 4096) is None
