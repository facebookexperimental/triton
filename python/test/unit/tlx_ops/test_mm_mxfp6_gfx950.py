"""gfx950 coverage for ``tlx.ops.mm_mxfp6``.

Catalog and validation coverage runs anywhere; kernel numerics require
a gfx950 (CDNA4) device.
"""

from __future__ import annotations

import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx
from triton._internal_testing import is_hip_cdna4, swizzle_scale_to_5d


def test_mm_mxfp6_gfx950_catalog_entry():
    from triton.tlx.ops._catalog import CATALOG, has_impl

    specs = [spec for spec in CATALOG if spec.op == "mm_mxfp6" and spec.arch == "gfx950"]
    assert len(specs) == 1
    assert specs[0].impl == "triton.tlx.ops.kernels.mm_mxfp6.gfx950:mm_mxfp6"
    assert has_impl("mm_mxfp6", "gfx950")


def test_mm_mxfp6_gfx950_catalog_resolves_implementation():
    from triton.tlx.ops._catalog import impl_for

    impl, spec = impl_for("mm_mxfp6", arch="gfx950")
    assert impl.__name__ == "mm_mxfp6"
    assert spec.arch == "gfx950"


def test_mm_mxfp6_gfx950_rejects_unknown_scales_and_bad_space():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    a = torch.zeros((128, 128), dtype=torch.uint8)
    b = torch.zeros((128, 128), dtype=torch.uint8)
    scale = torch.zeros((128, 4), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="only supports sf_layout='natural'"):
        mm_mxfp6(a, scale, b, scale, sf_layout="bogus")
    with pytest.raises(ValueError, match="unsupported space"):
        mm_mxfp6(a, scale, b, scale, space="bogus")


def _pack_fp6_dense(codes):
    rows, K = codes.shape
    quads = codes.reshape(rows, K // 4, 4).to(torch.int64)
    v0, v1, v2, v3 = (quads[..., i] for i in range(4))
    triples = torch.stack([v0 | ((v1 & 3) << 6), ((v1 >> 2) & 15) | ((v2 & 15) << 4), ((v2 >> 4) & 3) | (v3 << 2)],
                          dim=-1).reshape(rows, -1)
    packed = torch.zeros((rows, K), dtype=torch.uint8, device=codes.device)
    packed[:, :triples.shape[-1]] = triples.to(torch.uint8)
    return packed


def _packed_ones(rows, K, code, device):
    return _pack_fp6_dense(torch.full((rows, K), code, dtype=torch.uint8, device=device))


def _decode_fp6(codes, ebits, bias):
    mbits = 5 - ebits
    sign = (codes >> 5) & 1
    exponent = (codes >> mbits) & ((1 << ebits) - 1)
    mantissa = (codes & ((1 << mbits) - 1)).to(torch.float64) / 2**mbits
    normal = (1.0 + mantissa) * torch.exp2(exponent.to(torch.float64) - bias)
    denormal = mantissa * 2.0**(1 - bias)
    magnitude = torch.where(exponent == 0, denormal, normal)
    return torch.where(sign == 1, -magnitude, magnitude)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("space", ["heuristic", "full"])
@pytest.mark.parametrize("K", [128, 256, 1024])
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
def test_mm_mxfp6_gfx950_ones(space, K, a_format, b_format):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    device = "cuda"
    M = N = 128
    # E2M3 code 8 and E3M2 code 12 both decode to 1.0; E8M0 127 is 1.0.
    a = _packed_ones(M, K, 8 if a_format == "e2m3" else 12, device)
    b = _packed_ones(N, K, 8 if b_format == "e2m3" else 12, device)
    scales_a = torch.full((M, K // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    scales_b = torch.full((N, K // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    out = mm_mxfp6(a, scales_a, b, scales_b, space=space, a_format=a_format, b_format=b_format)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), torch.full((M, N), float(K), device=device))


@pytest.mark.parametrize("split_k", [0, 3, 32])
def test_mm_mxfp6_gfx950_rejects_invalid_split_k(split_k):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    a = torch.zeros((128, 128), dtype=torch.uint8)
    scales = torch.zeros((128, 4), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="split_k must"):
        mm_mxfp6(a, scales, a, scales, split_k=split_k)
    with pytest.raises(ValueError, match="not exceed"):
        mm_mxfp6(a, scales, a, scales, split_k=2)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,split_k", [
    (256, 256, 192, 1),
    (256, 256, 512, 1),
    (256, 256, 640, 1),
    (256, 256, 192, 2),
    (256, 256, 640, 4),
    (256, 256, 896, 2),
    (256, 256, 6144, 4),
    (256, 256, 16128, 8),
    (128, 256, 640, 4),
    (256, 128, 896, 2),
    # Enough 256x256 tiles to select the 256x256 interwave kernel.
    (4096, 4096, 384, 1),
    (4096, 2048, 1280, 2),
    (4096, 2048, 1664, 4),
])
@pytest.mark.parametrize("space", ["heuristic", "full"])
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
def test_mm_mxfp6_gfx950_split_k_random(M, N, K, split_k, space, a_format, b_format):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    if space == "full" and K % 128:
        pytest.skip("full configs require K=128 tiles")
    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    formats = {"e2m3": (2, 1), "e3m2": (3, 3)}
    reference_a = _decode_fp6(a_codes, *formats[a_format]) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, *formats[b_format]) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, sa.view(torch.float8_e8m0fnu), b, sb.view(torch.float8_e8m0fnu), out=out, space=space,
                      split_k=split_k, a_format=a_format, b_format=b_format)
    assert result is out
    # Native MFMA can lose small terms while aligning products with widely
    # differing exponents. Bound cancellation error by the sum of magnitudes.
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (result.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    repeat = mm_mxfp6(a, sa.view(torch.float8_e8m0fnu), b, sb.view(torch.float8_e8m0fnu), space=space, split_k=split_k,
                      a_format=a_format, b_format=b_format)
    assert torch.equal(repeat, result)
    b.zero_()
    mm_mxfp6(a, sa.view(torch.float8_e8m0fnu), b, sb.view(torch.float8_e8m0fnu), out=out, space=space, split_k=split_k,
             a_format=a_format, b_format=b_format)
    assert torch.count_nonzero(out) == 0


def test_mm_mxfp6_ragged_rows_rejected_on_cpu():
    # Only the device.type != "cuda" short-circuit: this passes the same way
    # on an MI350 box. test_mm_mxfp6_sm100_rejects_ragged_rows covers a real
    # non-gfx950 GPU.
    from triton.tlx.ops import mm_mxfp6

    a, b = torch.zeros((85, 128), dtype=torch.uint8), torch.zeros((128, 128), dtype=torch.uint8)
    sa = torch.zeros((85, 4), dtype=torch.float8_e8m0fnu)
    sb = torch.zeros((128, 4), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="requires M and N divisible by 128 outside gfx950"):
        mm_mxfp6(a, sa, b, sb)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [
    (85, 384, 1792),
    (1, 128, 128),
    (128, 1088, 1024),
    (85, 1088, 512),
    (2048, 1088, 256),
])
@pytest.mark.parametrize("space", ["heuristic", "full"])
def test_mm_mxfp6_gfx950_ragged_rows(M, N, K, space):
    from triton.tlx.ops import mm_mxfp6

    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    reference_a = _decode_fp6(a_codes, 2, 1) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, 3, 3) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    # The public API requires a contiguous out, so there's no padded-column
    # sentinel to be had. The extra rows still catch a store that loses its
    # column mask on the ragged-N shapes: the last row's overflow lands in
    # backing[M] (as zeros, since the B loads stay masked), and no program
    # with a valid row writes there.
    backing = torch.full((M + 64, N), -17, device="cuda", dtype=torch.bfloat16)
    out = backing[:M]
    result = mm_mxfp6(_pack_fp6_dense(a_codes), sa.view(torch.float8_e8m0fnu), _pack_fp6_dense(b_codes),
                      sb.view(torch.float8_e8m0fnu), out=out, space=space)
    assert result is out
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (result.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    torch.testing.assert_close(backing[M:], torch.full_like(backing[M:], -17), rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("space", ["heuristic", "full"])
def test_mm_mxfp6_gfx950_ragged_mn_major(space):
    from triton.tlx.ops import mm_mxfp6

    # Ragged shapes became legal for every layout gfx950 accepts, and
    # mn_major is where a ragged mistake shows up: its scale pointers stride
    # by M and N themselves, not by an aligned width. K=512 gives four K
    # tiles, so a wrong per-tile step can't hide in the first one. The fp64
    # reference, rather than bitwise equality with natural, keeps the test
    # about the layout: a later route may legitimately send one layout to a
    # kernel that splits K differently from the other.
    M, N, K = 85, 1088, 512
    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    reference_a = _decode_fp6(a_codes, 2, 1) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, 3, 3) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(_pack_fp6_dense(a_codes),
                      sa.view(torch.float8_e8m0fnu).T.contiguous(), _pack_fp6_dense(b_codes),
                      sb.view(torch.float8_e8m0fnu).T.contiguous(), out=out, sf_layout="mn_major", space=space)
    assert result is out
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (result.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,grid", [
    # Uneven ranges: tiles split two or three ways at varying K offsets.
    (512, 768, 2048, 5),
    (256, 512, 4096, 3),
    # Two programs per tile, with the XCD program remap.
    (512, 512, 1024, 8),
])
@pytest.mark.parametrize("a_format,b_format", [("e2m3", "e3m2"), ("e3m2", "e3m2")])
def test_mm_mxfp6_gfx950_stream_k(M, N, K, grid, a_format, b_format):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _launch_stream_k

    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    formats = {"e2m3": (2, 1), "e3m2": (3, 3)}
    reference_a = _decode_fp6(a_codes, *formats[a_format]) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, *formats[b_format]) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    sa, sb = sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu)
    _launch_stream_k(a, sa, b, sb, out, a_format, b_format, grid)
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    # A second launch on the same stream reuses the tile counters the first one reset.
    b.zero_()
    _launch_stream_k(a, sa, b, sb, out, a_format, b_format, grid)
    assert torch.count_nonzero(out) == 0


def test_mm_mxfp6_gfx950_stream_k_grid():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _stream_k_grid

    assert _stream_k_grid(2048, 6144, 16128, 256) == 256
    assert _stream_k_grid(2048, 4096, 8192, 256) == 256
    # Too few K iterations per program, a full grid, or K tiles that are odd or not 256-aligned.
    assert _stream_k_grid(2048, 6144, 4096, 256) is None
    assert _stream_k_grid(4096, 4096, 8192, 256) is None
    assert _stream_k_grid(2048, 6144, 16000, 256) is None
    assert _stream_k_grid(2048, 6016, 16128, 256) is None


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("scale", [124, 127, 128])
def test_mm_mxfp6_gfx950_all_code_products(a_format, b_format, scale):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    M = K = 128
    codes = (torch.arange(M, device="cuda") % 64).to(torch.uint8)[:, None].expand(M, K).contiguous()
    a, b = _pack_fp6_dense(codes), _pack_fp6_dense(codes)
    scales = torch.full((M, K // 32), scale, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    formats = {"e2m3": (2, 1), "e3m2": (3, 3)}
    reference = (_decode_fp6(codes, *formats[a_format]) @ _decode_fp6(codes, *formats[b_format]).T) * 2**(2 *
                                                                                                          (scale - 127))
    result = mm_mxfp6(a, scales, b, scales, space="heuristic", a_format=a_format, b_format=b_format)
    torch.testing.assert_close(result, reference.to(torch.bfloat16), atol=0, rtol=0)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("mma", [16, 32])
@pytest.mark.parametrize("split_k", [1, 4])
def test_mm_mxfp6_gfx950_split_k_native_mfma(a_format, b_format, mma, split_k):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _gemm_mxfp6_native_kernel, _reduce_split_k

    M = N = 128
    K = 640
    a = _packed_ones(M, K, 8 if a_format == "e2m3" else 12, "cuda")
    b = _packed_ones(N, K, 8 if b_format == "e2m3" else 12, "cuda")
    sa = torch.full((M, K // 32), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    sb = torch.full((N, K // 32), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
    target = torch.empty((split_k, M, N), dtype=torch.float32, device="cuda") if split_k > 1 else out
    kernel = _gemm_mxfp6_native_kernel[(1, split_k)](a, b, target, sa, sb, M, N, K, BLOCK_SIZE_M=128, BLOCK_SIZE_N=128,
                                                     BLOCK_SIZE_K=128, GROUP_SIZE_M=8, SPLIT_K=split_k,
                                                     A_FORMAT=a_format, B_FORMAT=b_format, num_warps=4,
                                                     matrix_instr_nonkdim=mma)
    instructions = [line for line in kernel.asm["amdgcn"].splitlines() if "v_mfma" in line]
    assert instructions
    # The transposed MFMA layout places B in cbsz and A in blgp.
    cbsz = 2 if b_format == "e2m3" else 3
    blgp = 2 if a_format == "e2m3" else 3
    shape = "16x16x128" if mma == 16 else "32x32x64"
    assert all(f"v_mfma_scale_f32_{shape}_f8f6f4" in line and f"cbsz:{cbsz}" in line and f"blgp:{blgp}" in line
               for line in instructions)
    if split_k > 1:
        _reduce_split_k[(16, )](target, out, M * N, split_k, 1024)
    torch.testing.assert_close(out, torch.full_like(out, K), atol=0, rtol=0)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_split_k_large_workspace():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    M, N, K = 32768, 8192, 2048
    a = _packed_ones(M, K, 8, "cuda")
    b = _packed_ones(N, K, 12, "cuda")
    sa = torch.full((M, K // 32), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    sb = torch.full((N, K // 32), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    out = mm_mxfp6(a, sa, b, sb, space="heuristic", split_k=16)
    assert torch.all(out == K).item()


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,split_k", [
    # 2.1 GB BF16 output.
    (524544, 2048, 256, 1),
    # 2 GiB FP32 partial per split.
    (16384, 32768, 2048, 8),
])
def test_mm_mxfp6_gfx950_interwave_large_output(M, N, K, split_k):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    a = _packed_ones(M, K, 8, "cuda")
    b = _packed_ones(N, K, 12, "cuda")
    sa = torch.full((M, K // 32), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    sb = torch.full((N, K // 32), 127, dtype=torch.uint8, device="cuda").view(torch.float8_e8m0fnu)
    out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    mm_mxfp6(a, sa, b, sb, out=out, space="heuristic", split_k=split_k)
    assert torch.all(out == K).item()


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M, N", [(128, 128), (128, 256), (256, 128), (256, 256), (384, 384)])
def test_mm_mxfp6_gfx950_full_ones_preserves_output_guard(M, N):
    from triton.tlx import ops
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _kernel_full

    _kernel_full.cache.clear()
    device = "cuda"
    K = 128
    a = _packed_ones(M, K, 8, device)
    b = _packed_ones(N, K, 12, device)
    scales_a = torch.full((M, K // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    scales_b = torch.full((N, K // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    backing = torch.full((M + 256, N), -17, dtype=torch.bfloat16, device=device)
    out = backing[:M]
    assert ops.mm_mxfp6(a, scales_a, b, scales_b, out=out, space="full") is out
    torch.testing.assert_close(out.float(), torch.full((M, N), float(K), device=device))
    torch.testing.assert_close(backing[M:], torch.full_like(backing[M:], -17), rtol=0, atol=0)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M, N, K", [
    (128, 128, 128),
    (128, 384, 256),
    (384, 128, 384),
    (384, 384, 1024),
    (1152, 128, 128),
    (13, 29, 64),
    (13, 29, 192),
    (13, 29, 320),
])
def test_mm_mxfp6_gfx950_all_configs_partial_tiles(M, N, K):
    import triton
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _full_configs, _gemm_mxfp6_native_kernel

    generator = torch.Generator().manual_seed(0)
    a_codes = torch.randint(16, (M, K), dtype=torch.uint8, generator=generator)
    b_codes = torch.randint(16, (N, K), dtype=torch.uint8, generator=generator)
    a_codes |= torch.randint(2, (M, K), dtype=torch.uint8, generator=generator) << 5
    b_codes |= torch.randint(2, (N, K), dtype=torch.uint8, generator=generator) << 5
    a_scale_bytes = torch.randint(126, 129, (M, K // 32), dtype=torch.uint8, generator=generator)
    b_scale_bytes = torch.randint(126, 129, (N, K // 32), dtype=torch.uint8, generator=generator)
    a_ref = _decode_fp6(a_codes, 2, 1) * torch.exp2(a_scale_bytes.to(torch.float64) - 127).repeat_interleave(32, dim=1)
    b_ref = _decode_fp6(b_codes, 3, 3) * torch.exp2(b_scale_bytes.to(torch.float64) - 127).repeat_interleave(32, dim=1)
    expected = (a_ref @ b_ref.T).to(device="cuda", dtype=torch.bfloat16)
    a = _pack_fp6_dense(a_codes).cuda()
    b = _pack_fp6_dense(b_codes).cuda()
    a_scale = a_scale_bytes.cuda().view(torch.float8_e8m0fnu)
    b_scale = b_scale_bytes.cuda().view(torch.float8_e8m0fnu)

    for config in _full_configs():
        backing = torch.full((M + 256, N), -17, dtype=torch.bfloat16, device="cuda")
        out = backing[:M]
        grid = (triton.cdiv(M, config.kwargs["BLOCK_SIZE_M"]) * triton.cdiv(N, config.kwargs["BLOCK_SIZE_N"]), )
        _gemm_mxfp6_native_kernel[grid](a, b, out, a_scale, b_scale, M, N, K, **config.all_kwargs())
        torch.testing.assert_close(out, expected, rtol=0, atol=0, msg=lambda message: f"{config}\n{message}")
        torch.testing.assert_close(backing[M:], torch.full_like(backing[M:], -17), rtol=0, atol=0,
                                   msg=lambda message: f"{config}\n{message}")


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("K", [64, 128, 192, 256, 320, 384, 1024])
def test_mm_mxfp6_gfx950_native_ones(K):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    device = "cuda"
    M = N = 128
    a = _packed_ones(M, K, 8, device)
    b = _packed_ones(N, K, 12, device)
    scales_a = torch.full((M, K // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    scales_b = torch.full((N, K // 32), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)
    out = mm_mxfp6(a, scales_a, b, scales_b, space="heuristic")
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), torch.full((M, N), float(K), device=device))


def test_mm_mxfp6_mn_major_scale_shapes():
    from triton.tlx.ops import _check_mm_mxfp6_scales

    M, N, K = 256, 512, 1024
    natural_a, natural_b = torch.empty((M, K // 32)), torch.empty((N, K // 32))
    _check_mm_mxfp6_scales(natural_a.T.contiguous(), natural_b.T.contiguous(), M=M, N=N, K=K, sf_layout="mn_major")
    with pytest.raises(ValueError, match="mn_major scales must have exact shapes"):
        _check_mm_mxfp6_scales(natural_a, natural_b, M=M, N=N, K=K, sf_layout="mn_major")
    with pytest.raises(ValueError, match="sf_layout must be 'natural', 'mn_major', 'cublas_blocked' or"):
        _check_mm_mxfp6_scales(natural_a, natural_b, M=M, N=N, K=K, sf_layout="bogus")


def test_mm_mxfp6_mn_major_rejects_transposed_views():
    from triton.tlx.ops import mm_mxfp6

    M, N, K = 256, 512, 1024
    a, b = torch.zeros((M, K), dtype=torch.uint8), torch.zeros((N, K), dtype=torch.uint8)
    natural_a = torch.zeros((M, K // 32), dtype=torch.float8_e8m0fnu)
    natural_b = torch.zeros((N, K // 32), dtype=torch.float8_e8m0fnu)
    with pytest.raises(ValueError, match="expects all inputs to be contiguous"):
        mm_mxfp6(a, natural_a.T, b, natural_b.T, sf_layout="mn_major")
    # Contiguous transposes pass the contiguity check; these CPU inputs then stop at the device check.
    with pytest.raises(ValueError, match="expects all inputs on the same CUDA device"):
        mm_mxfp6(a, natural_a.T.contiguous(), b, natural_b.T.contiguous(), sf_layout="mn_major")


def _random_operands(M, N, K):
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = _pack_fp6_dense(torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator))
    b = _pack_fp6_dense(torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator))
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    return a, sa.view(torch.float8_e8m0fnu), b, sb.view(torch.float8_e8m0fnu)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,split_k", [
    # 256x256 kernel: one odd tail tile, then fused split-K with odd and uneven splits.
    (4096, 4096, 384, 1),
    (4096, 2048, 1280, 2),
    (4096, 2048, 1664, 4),
    # Unfused split-K.
    (4096, 2048, 2048, 8),
    # Stream-K.
    (2048, 4096, 8192, 1),
    # 256x128 kernel: the main loop alone, an odd tail tile plus an extra one,
    # an extra tile under fused split-K, and unfused split-K.
    (2048, 512, 6144, 1),
    (256, 128, 896, 2),
    (512, 384, 3200, 4),
    (1024, 640, 4224, 8),
    # Native kernel, with 128- and 64-deep K tiles.
    (128, 256, 640, 4),
    (192, 320, 704, 1),
])
@pytest.mark.parametrize("space", ["heuristic", "full"])
def test_mm_mxfp6_gfx950_mn_major_matches_natural(M, N, K, split_k, space):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _interwave_block_n, mm_mxfp6

    if space == "full" and (K % 128 or _interwave_block_n(M, N, K, split_k) is not None):
        pytest.skip("space only selects the native kernel's config, and 'full' needs K % 128 == 0")
    a, sa, b, sb = _random_operands(M, N, K)
    natural = mm_mxfp6(a, sa, b, sb, space=space, split_k=split_k)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, sa.T.contiguous(), b, sb.T.contiguous(), out=out, sf_layout="mn_major", space=space,
                      split_k=split_k)
    assert result is out
    assert torch.equal(result, natural)


def _to_blocked(scale):
    rows, groups = scale.shape
    padded = torch.nn.functional.pad(scale.view(torch.uint8), (0, 0, 0, -rows % 128), value=127)
    return swizzle_scale_to_5d(padded[None], padded.shape[0] // 128, groups // 4).view(torch.float8_e8m0fnu)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [
    # One tile per program, more programs than tiles per program, and a long K loop.
    (2048, 1024, 512),
    (2048, 2048, 1024),
    (4096, 512, 2048),
])
@pytest.mark.parametrize("a_format", ["e2m3", "e3m2"])
@pytest.mark.parametrize("b_format", ["e2m3", "e3m2"])
def test_mm_mxfp6_gfx950_core_random(M, N, K, a_format, b_format):
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    assert gfx950_core.supports(M, N, K, "natural")
    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    formats = {"e2m3": (2, 1), "e3m2": (3, 3)}
    reference_a = _decode_fp6(a_codes, *formats[a_format]) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, *formats[b_format]) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    sa, sb = sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    gfx950_core.launch(a, sa, b, sb, out, a_format, b_format, False)
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    repeat = torch.full_like(out, float("nan"))
    gfx950_core.launch(a, sa, b, sb, repeat, a_format, b_format, False)
    assert torch.equal(repeat, out)
    blocked = torch.full_like(out, float("nan"))
    gfx950_core.launch(a, _to_blocked(sa), b, _to_blocked(sb), blocked, a_format, b_format, True)
    assert torch.equal(blocked, out)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [
    (16384, 1024, 1024),
    (16384, 1024, 2048),
    (32768, 1024, 512),
    # 33x8 tiles: the M-tile count leaves a one-tile tail group at GROUP_M=4, and the
    # 264 tiles don't divide over the persistent programs, so some CTAs run two tiles
    # while most run one. Every shape above divides evenly on both counts.
    (8448, 2048, 1024),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_core_matches_interwave(M, N, K, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _launch_interwave

    a, sa, b, sb = _random_operands(M, N, K)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    expected = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    _launch_interwave(a, sa, b, sb, expected, 1, "e2m3", "e3m2", 256, blocked=blocked)
    out = torch.full_like(expected, float("nan"))
    gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", blocked)
    assert torch.equal(out, expected)


def test_mm_mxfp6_gfx950_core_route_table(monkeypatch):
    """mm_mxfp6 takes the core for exactly the measured cases, on the whole 256-CU device only."""
    import types

    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950, gfx950_core
    from triton.tlx.ops.kernels.mm_mxfp6._shapes import FOCUS

    routed = [(65536, 1024, 4096), (65536, 8192, 1024), (65536, 4096, 1024), (65536, 3072, 1024), (65536, 1024, 1024),
              (264192, 1024, 512)]
    in_place = [(65536, 1024, 4096), (65536, 1024, 1024), (264192, 1024, 512)]
    expected = {(M, N, K, layout) for M, N, K in routed for layout in ("natural", "cublas_blocked")}
    model_linears = [(1024, 159744, 1024), (2048, 159744, 1024), (1024, 153600, 1024), (2048, 153600, 1024),
                     (2048, 64512, 1024)]
    expected |= {(M, N, K, "cublas_blocked") for M, N, K in model_linears}
    expected |= {(M, N, K, "mfma_preshuffled") for M, N, K in in_place}
    assert gfx950._CORE_SHAPES == expected
    assert all(gfx950_core.supports(M, N, K, layout) for M, N, K, layout in expected)
    cus = {"count": 256}
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device=None: types.SimpleNamespace(multi_processor_count=cus["count"]))
    # Every benchmark shape, including whole-tile ones the core supports but wasn't measured faster on.
    shapes = {(M, N, K) for suite in FOCUS.suites for M, N, K in suite.shapes} | {(32768, 1024, 1024)}
    for M, N, K in shapes:
        for layout in ("natural", "cublas_blocked", "mfma_preshuffled", "mn_major"):
            assert gfx950._routes_to_core(M, N, K, 1, layout, "cuda") == ((M, N, K, layout) in expected)
            assert not gfx950._routes_to_core(M, N, K, 2, layout, "cuda")
    cus["count"] = 32
    assert not gfx950._routes_to_core(65536, 1024, 1024, 1, "natural", "cuda")


# Work-item hooks for the persistent core: split-K items with K ranges [s * KT // S, (s + 1) * KT // S), which
# have uneven lengths and starts, and an epilogue that writes each split's fp32 partial to its own slot.
_CORE_MMA = tlx.amd_mfma_layout(4, [16, 16, 128], True, [2, 4])


@triton.jit
def _split_count(cta, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, P0: tl.constexpr,
                 P1: tl.constexpr, P2: tl.constexpr):
    return (M // 256 * (N // 256) * P0 - cta + GRID - 1) // GRID


@triton.jit
def _split_item(cta, n, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, P0: tl.constexpr,
                P1: tl.constexpr, P2: tl.constexpr):
    v = cta + n * GRID
    tile = v // P0
    s = v % P0
    k0 = s * (K // 128) // P0
    return tile // (N // 256), tile % (N // 256), k0, (s + 1) * (K // 128) // P0 - k0


@triton.jit
def _slot_store(acc, W, row0, col0, N: tl.constexpr):
    rows = row0 + tl.arange(0, 128)
    cols = col0 + tl.arange(0, 128)
    offsets = tlx.require_layout(rows[:, None].to(tl.int64) * N + cols[None, :], _CORE_MMA)
    tl.store(W + offsets, tlx.require_layout(acc, _CORE_MMA))


@triton.jit
def _slot_epilogue(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, k0, nk, cta, n, M: tl.constexpr,
                   N: tl.constexpr, K: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr, buf0, buf1):
    # Use the hook's LDS buffers, and make the result depend on what comes back.
    # The kernel barriers before calling us, so no wave still holds these slots,
    # and the next item's in-flight copies are aimed elsewhere: a broken contract
    # on either side shows up as a wrong sum rather than passing unnoticed.
    tlx.local_store(buf0, tl.full((64, 128), 1, tl.bfloat16))
    tlx.local_store(buf1, tl.full((64, 128), 2, tl.bfloat16))
    tl.debug_barrier()
    staged = tl.sum(tlx.local_load(buf0).to(tl.float32)) + tl.sum(tlx.local_load(buf1).to(tl.float32))
    acc_tl = acc_tl + (staged - 3 * 64 * 128)
    split = (k0 * P0 + P0 - 1) // (K // 128)
    W = WS + split.to(tl.int64) * M * N
    _slot_store(acc_tl, W, pm * 256, pn * 256, N)
    _slot_store(acc_bl, W, pm * 256 + 128, pn * 256, N)
    _slot_store(acc_tr, W, pm * 256, pn * 256 + 128, N)
    _slot_store(acc_br, W, pm * 256 + 128, pn * 256 + 128, N)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(1024, 1024, 1664), (1024, 2048, 896), (2048, 1024, 4096)])
@pytest.mark.parametrize("splits", [1, 3, 7])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_core_work_items(M, N, K, splits, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    reference_a = _decode_fp6(a_codes, 2, 1) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, 3, 3) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    sa, sb = sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    slots = torch.full((splits, M, N), float("nan"), device="cuda", dtype=torch.float32)
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", blocked, grid=64, count=_split_count, item=_split_item,
                       epilogue=_slot_epilogue, params=(splits, 0, 0), ws=slots)
    total = slots.double().sum(0)
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (total - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    if splits == 1:
        gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", blocked)
        assert torch.equal(slots[0].to(torch.bfloat16), out)


# One K tile per tile, with far more programs than tiles. An idle program's item
# deliberately reports a large nk, which the contract allows: ITEM(cta, 0) runs in
# the prologue whatever COUNT said, and the kernel has to zero nk along with the
# tile, or the scale copy's mask lets reads run past a one-tile K.
@triton.jit
def _one_tile_count(cta, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, P0: tl.constexpr,
                    P1: tl.constexpr, P2: tl.constexpr):
    return tl.where(cta < M // 256 * (N // 256), 1, 0)


@triton.jit
def _one_tile_item(cta, n, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, P0: tl.constexpr,
                   P1: tl.constexpr, P2: tl.constexpr):
    tiles: tl.constexpr = M // 256 * (N // 256)
    tile = tl.minimum(cta, tiles - 1)
    return tile // (N // 256), tile % (N // 256), 0, tl.where(cta < tiles, K // 128, 32)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_core_one_k_tile(blocked):
    """K=128, which the contract allows and nothing else here reaches.

    Three of the four K tiles in the group are padding clamped to tile 0, and the
    fourth is pad-first: keeping its -8 shift after the clamp copied row 0 of
    block 0 from eight bytes before the operand. The grid is four times the tile
    count, so idle programs run the same prologue with a garbage nk.
    """
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    M, N, K = 1024, 1024, 128
    generator = torch.Generator(device="cuda").manual_seed(0)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    reference_a = _decode_fp6(a_codes, 2, 1) * torch.exp2(sa.double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(b_codes, 3, 3) * torch.exp2(sb.double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    sa, sb = sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    slots = torch.full((1, M, N), float("nan"), device="cuda", dtype=torch.float32)
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", blocked, grid=64, count=_one_tile_count, item=_one_tile_item,
                       epilogue=_slot_epilogue, params=(1, 0, 0), ws=slots)
    tolerance = 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)
    error = (slots[0].double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", blocked)
    assert torch.equal(slots[0].to(torch.bfloat16), out)


@pytest.mark.parametrize("M,N,K,kwargs", [
    (1024 + 128, 1024, 128, {}),
    (1024, 1024 + 128, 128, {}),
    (1024, 1024, 192, {}),
    (256, 256, 128, {}),  # the default schedule wants a multiple of 8 tiles
    (1024, 1024, 128, {"grid": 0}),
    (1024, 1024, 128, {"params": (1, 0)}),
])
def test_mm_mxfp6_gfx950_core_launch_rejects_bad_shapes(M, N, K, kwargs):
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    a = torch.zeros((M, K), dtype=torch.uint8)
    b = torch.zeros((N, K), dtype=torch.uint8)
    sa = torch.zeros((M, K // 32), dtype=torch.float8_e8m0fnu)
    sb = torch.zeros((N, K // 32), dtype=torch.float8_e8m0fnu)
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="gfx950_core"):
        gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", False, **kwargs)


def test_mm_mxfp6_gfx950_core_custom_epilogue_needs_workspace():
    """A hook that forgets its workspace should fail here, not compile against out."""
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    M = N = 1024
    K = 128
    a = b = torch.zeros((M, K), dtype=torch.uint8)
    sa = sb = torch.zeros((M, K // 32), dtype=torch.float8_e8m0fnu)
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must pass ws"):
        gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", False, count=_split_count, item=_split_item,
                           epilogue=_slot_epilogue, params=(1, 0, 0))


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(1024, 1024, 1664), (2048, 2048, 512), (1024, 1024, 24576)])
@pytest.mark.parametrize("splits", [1, 3])
def test_mm_mxfp6_gfx950_core_preshuffled(M, N, K, splits):
    """mfma_preshuffled scales read in place (96- and 128-row B chunks) give the natural-scale result bitwise."""
    from triton.tlx.ops import _mfma_preshuffled_b_chunk
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    a, sa, b, sb = _random_operands(M, N, K)
    b_repeat = {(128, 128): 4, (96, 128): 3}[_mfma_preshuffled_b_chunk(M, N, K)]
    psa, psb = _preshuffle(sa, 4), _preshuffle(sb, b_repeat)
    natural = torch.full((splits, M, N), float("nan"), device="cuda", dtype=torch.float32)
    preshuffled = torch.full_like(natural, float("nan"))
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    hooks = dict(grid=64, count=_split_count, item=_split_item, epilogue=_slot_epilogue, params=(splits, 0, 0))
    gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", False, ws=natural, **hooks)
    gfx950_core.launch(a, psa, b, psb, out, "e2m3", "e3m2", False, preshuffled=True, ws=preshuffled, **hooks)
    assert torch.equal(preshuffled, natural)
    expected = torch.full_like(out, float("nan"))
    gfx950_core.launch(a, sa, b, sb, expected, "e2m3", "e3m2", False)
    gfx950_core.launch(a, psa, b, psb, out, "e2m3", "e3m2", False, preshuffled=True)
    assert torch.equal(out, expected)


def test_mm_mxfp6_gfx950_core_launch_rejects_two_scale_layouts():
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    M = N = 1024
    K = 512
    a = b = torch.zeros((M, K), dtype=torch.uint8)
    sa = sb = torch.zeros((M, K // 32), dtype=torch.float8_e8m0fnu)
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not two at once"):
        gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", True, preshuffled=True)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,in_place", [(65536, 1024, 1024, True), (65536, 3072, 1024, False)])
def test_mm_mxfp6_gfx950_routes_preshuffled_to_core(M, N, K, in_place, monkeypatch):
    """A measured in-place shape reads the preshuffled scales directly; another routed shape repacks them to
    natural scales first. Both run the core and match its natural-scale result bitwise."""
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    a, sa, b, sb = _random_operands(M, N, K)
    natural = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    gfx950_core.launch(a, sa, b, sb, natural, "e2m3", "e3m2", False)
    calls = []
    launch = gfx950_core.launch

    def spy(*args, **kwargs):
        calls.append(kwargs.get("preshuffled", False))
        return launch(*args, **kwargs)

    monkeypatch.setattr(gfx950_core, "launch", spy)
    preshuffled = mm_mxfp6(a, _preshuffle(sa, 4), b, _preshuffle(sb, 3), sf_layout="mfma_preshuffled")
    assert calls == [in_place]
    assert torch.equal(preshuffled, natural)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,routed", [(65536, 3072, 1024, True), (32768, 1024, 1024, False)])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_routes_table_shapes_to_core(M, N, K, routed, blocked, monkeypatch):
    """The kernel that runs: the core for a table case, the interwave kernel for a supported shape outside it."""
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950, gfx950_core
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    assert gfx950_core.supports(M, N, K, "cublas_blocked" if blocked else "natural")
    ran = []
    core, interwave = gfx950_core.launch, gfx950._launch_interwave

    def spy(name, fn):

        def wrapped(*args, **kwargs):
            ran.append(name)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(gfx950_core, "launch", spy("core", core))
    monkeypatch.setattr(gfx950, "_launch_interwave", spy("interwave", interwave))
    a, sa, b, sb = _random_operands(M, N, K)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    out = mm_mxfp6(a, sa, b, sb, sf_layout="cublas_blocked" if blocked else "natural")
    assert ran == (["core"] if routed else ["interwave"])
    expected = torch.full_like(out, float("nan"))
    interwave(a, sa, b, sb, expected, 1, "e2m3", "e3m2", 256, blocked=blocked)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("M,N,K", [(8448 + 128, 2048, 1024), (8192, 2048 + 128, 1024), (8192, 2048, 640 + 64)])
def test_mm_mxfp6_gfx950_core_launch_rejects_unsupported(M, N, K):
    """A direct launch must not compute a truncated tile grid in silence."""
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    a = torch.zeros((M, K), dtype=torch.uint8)
    b = torch.zeros((N, K), dtype=torch.uint8)
    sa = torch.zeros((M, K // 32), dtype=torch.float8_e8m0fnu)
    sb = torch.zeros((N, K // 32), dtype=torch.float8_e8m0fnu)
    out = torch.zeros((M, N), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not support"):
        gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", False)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_core_codegen(blocked, fresh_triton_cache):
    """The codegen the performance rests on: full-width operand reads, no spills.

    ``_keep`` is an inline-asm retention trick, and nothing would notice a later
    compiler change defeating it except the narrowed reads coming back: a chunk
    whose padding word stops being live turns its second 16-byte read into an
    8-byte one that pairs into ``ds_read2_b64``, at four times the LDS cost.
    """
    import re

    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_core

    # Go through launch(), so the check compiles whatever the default schedule
    # actually is rather than a copy of its arguments that can drift.
    M, N, K = 8192, 1024, 1024
    a, sa, b, sb = _random_operands(M, N, K)
    if blocked:
        sa, sb = _to_blocked(sa), _to_blocked(sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    amdgcn = gfx950_core.launch(a, sa, b, sb, out, "e2m3", "e3m2", blocked).asm["amdgcn"]

    def count(pattern):
        return len(re.findall(pattern, amdgcn, re.MULTILINE))

    assert count(r"^\s*ds_read_b128\b") > 0
    assert count(r"^\s*ds_read2_b64\b") == 0, "operand reads narrowed: _keep no longer holds"
    assert count(r"^\s*ds_read2st64_b64\b") == 0
    assert count(r"^\s*ds_read_b64\b") == 0, "operand reads narrowed to 8 bytes"
    assert re.search(r"^\s*\.private_segment_fixed_size:\s*0\s*$", amdgcn, re.MULTILINE)
    assert ".vgpr_spill_count: 0" in amdgcn
    assert ".sgpr_spill_count: 0" in amdgcn


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,split_k", [
    # 256x256 kernel: one odd tail tile, then fused split-K with odd and uneven splits.
    (4096, 4096, 384, 1),
    (4096, 2048, 1280, 2),
    (4096, 2048, 1664, 4),
    # Unfused split-K.
    (4096, 2048, 2048, 8),
    # Stream-K.
    (2048, 4096, 8192, 1),
    # 256x128 kernel: the main loop alone, an odd tail tile plus an extra one,
    # an extra tile under fused split-K, and unfused split-K.
    (2048, 512, 6144, 1),
    (256, 128, 896, 2),
    (512, 384, 3200, 4),
    (1024, 640, 4224, 8),
    # Native kernel, including ragged rows whose last scale atom is padded.
    (128, 256, 640, 4),
    (85, 384, 1792, 1),
    (2048, 1088, 256, 1),
])
@pytest.mark.parametrize("space", ["heuristic", "full"])
def test_mm_mxfp6_gfx950_blocked_matches_natural(M, N, K, split_k, space):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _interwave_block_n, mm_mxfp6

    if space == "full" and _interwave_block_n(M, N, K, split_k) is not None:
        pytest.skip("space only selects the native kernel's config")
    a, sa, b, sb = _random_operands(M, N, K)
    natural = mm_mxfp6(a, sa, b, sb, space=space, split_k=split_k)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), out=out, sf_layout="cublas_blocked", space=space,
                      split_k=split_k)
    assert result is out
    assert torch.equal(result, natural)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,grid", [(512, 768, 2048, 5), (512, 512, 1024, 8)])
def test_mm_mxfp6_gfx950_stream_k_blocked_matches_natural(M, N, K, grid):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _launch_stream_k

    a, sa, b, sb = _random_operands(M, N, K)
    natural = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    _launch_stream_k(a, sa, b, sb, natural, "e2m3", "e3m2", grid)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    _launch_stream_k(a, _to_blocked(sa), b, _to_blocked(sb), out, "e2m3", "e3m2", grid, blocked=True)
    assert torch.equal(out, natural)


def _preshuffle(scale, repeat):
    rows, groups = scale.shape
    logical_rows, physical_rows = repeat * 32, (repeat + 1) // 2 * 64
    padded_rows = -(-rows // logical_rows) * physical_rows
    padded = torch.full((padded_rows, groups), 127, dtype=torch.uint8, device=scale.device)
    row = torch.arange(rows, device=scale.device)
    padded[row // logical_rows * physical_rows + row % logical_rows] = scale.view(torch.uint8)
    return padded.view(padded_rows // 64, 2, 32, groups // 4, 2, 2).permute(0, 3, 5, 2, 4, 1).contiguous()


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,b_repeat", [
    # 96-row B chunks, through the 256x256, 256x128 and native kernels.
    (4096, 4096, 384, 3),
    (2048, 512, 6144, 3),
    (192, 320, 1024, 3),
    # 128-row B chunks.
    (1024, 1024, 24576, 4),
    # Short M: 32-row B chunks.
    (85, 384, 1792, 1),
    # Short M with N % 32 != 0 falls through to the 96-row chunk instead.
    (85, 336, 512, 3),
])
def test_mm_mxfp6_gfx950_preshuffled_matches_natural(M, N, K, b_repeat):
    from triton.tlx.ops import mm_mxfp6

    a, sa, b, sb = _random_operands(M, N, K)
    natural = mm_mxfp6(a, sa, b, sb, space="heuristic")
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, _preshuffle(sa, 4), b, _preshuffle(sb, b_repeat), out=out, sf_layout="mfma_preshuffled",
                      space="heuristic")
    assert result is out
    assert torch.equal(result, natural)


def test_mm_mxfp6_preshuffled_scale_sizes():
    from triton.tlx.ops import _check_mm_mxfp6_scales

    M, N, K = 256, 384, 256
    _check_mm_mxfp6_scales(torch.empty(M * K // 32), torch.empty(512 * K // 32), M=M, N=N, K=K,
                           sf_layout="mfma_preshuffled")
    with pytest.raises(ValueError, match="mfma_preshuffled scales must contain exactly"):
        _check_mm_mxfp6_scales(torch.empty(M * K // 32), torch.empty(N * K // 32), M=M, N=N, K=K,
                               sf_layout="mfma_preshuffled")


def test_mm_mxfp6_preshuffled_b_chunk_boundaries():
    from triton.tlx.ops import _mfma_preshuffled_b_chunk

    assert _mfma_preshuffled_b_chunk(85, 384, 1792) == (32, 64)
    # Each short-M condition on its own drops the shape to the 96-row chunk.
    assert _mfma_preshuffled_b_chunk(85, 336, 512) == (96, 128)
    assert _mfma_preshuffled_b_chunk(85, 384, 192) == (96, 128)
    assert _mfma_preshuffled_b_chunk(129, 384, 512) == (96, 128)
    assert _mfma_preshuffled_b_chunk(1024, 1024, 24576) == (128, 128)


@pytest.mark.parametrize("K", [64, 192])
def test_mm_mxfp6_gfx950_preshuffled_needs_whole_k_tiles(K):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import mm_mxfp6

    # Straight to the backend, which the public op's K check doesn't cover:
    # the gather assumes four K groups per block, so heuristic space at
    # K=64 or 192 has to raise here rather than read wrong scales. CPU
    # tensors are enough, because the guard runs before any device work.
    a = torch.zeros((128, K), dtype=torch.uint8)
    scale = torch.zeros((128 * K // 32, ), dtype=torch.uint8)
    with pytest.raises(ValueError, match="mfma_preshuffled scales require K to be a multiple of 128"):
        mm_mxfp6(a, scale, a, scale, sf_layout="mfma_preshuffled", space="heuristic")


def test_mm_mxfp6_blocked_scale_sizes():
    from triton.tlx.ops import _check_mm_mxfp6_scales

    M, N, K = 85, 384, 256
    _check_mm_mxfp6_scales(torch.empty(128 * K // 32), torch.empty(N * K // 32), M=M, N=N, K=K,
                           sf_layout="cublas_blocked")
    with pytest.raises(ValueError, match="cublas_blocked scales must contain exactly"):
        _check_mm_mxfp6_scales(torch.empty(M * K // 32), torch.empty(N * K // 32), M=M, N=N, K=K,
                               sf_layout="cublas_blocked")


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("space", ["heuristic", "full"])
def test_mm_mxfp6_gfx950_ragged_blocked_public_api(space):
    from triton.tlx.ops import mm_mxfp6

    # The kernel tests above call the gfx950 entry point directly, and the
    # size-check test above only pads A. Ragged in both dims through the
    # public API is where _check_mm_mxfp6_scales' padded B atom (1088 rows
    # padded to 1152) and the kernel's padded atom have to agree.
    M, N, K = 85, 1088, 512
    a, sa, b, sb = _random_operands(M, N, K)
    natural = mm_mxfp6(a, sa, b, sb, space=space)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    result = mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), out=out, sf_layout="cublas_blocked", space=space)
    assert result is out
    assert torch.equal(result, natural)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,grid", [(512, 768, 2048, 5), (512, 512, 1024, 8)])
def test_mm_mxfp6_gfx950_stream_k_mn_major_matches_natural(M, N, K, grid):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _launch_stream_k

    a, sa, b, sb = _random_operands(M, N, K)
    natural = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    _launch_stream_k(a, sa, b, sb, natural, "e2m3", "e3m2", grid)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    _launch_stream_k(a, sa.T.contiguous(), b, sb.T.contiguous(), out, "e2m3", "e3m2", grid, mn_major=True)
    assert torch.equal(out, natural)


def _compile_interwave(M, N, K, mn_major, block_n=256, blocked=False):
    from triton import knobs
    from triton.runtime.jit import MockTensor
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _gemm_mxfp6_interwave, _gemm_mxfp6_interwave_n128

    kernel = _gemm_mxfp6_interwave if block_n == 256 else _gemm_mxfp6_interwave_n128
    a, b = MockTensor(torch.uint8, (M, K)), MockTensor(torch.uint8, (N, K))
    c = MockTensor(torch.bfloat16, (M, N))
    # Blocked scales hold the same bytes as natural at these aligned shapes;
    # the kernel reads them through the pointer either way.
    sa = MockTensor(torch.uint8, (K // 32, M) if mn_major else (M, K // 32))
    sb = MockTensor(torch.uint8, (K // 32, N) if mn_major else (N, K // 32))
    with knobs.runtime.scope():
        knobs.runtime.override_arch = "gfx950"
        return kernel.warmup(a, b, c, c, c, sa, sb, M, N, K, K // 128, 1, False, 4, "e2m3", "e3m2", mn_major, blocked,
                             grid=(M // 256 * (N // block_n), ), num_warps=8, num_stages=1, matrix_instr_nonkdim=16,
                             disable_unclustered_high_rp_reschedule=True, reverse_local_assignment=True,
                             llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ))


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mn_major_scale_codegen(fresh_triton_cache):
    import re

    def count(pattern, amdgcn):
        return len(re.findall(pattern, amdgcn, re.MULTILINE))

    natural = _compile_interwave(8192, 8192, 8192, False).asm["amdgcn"]
    compiled = _compile_interwave(8192, 8192, 8192, True)
    amdgcn = compiled.asm["amdgcn"]
    # Natural scales are read one byte per lane per instruction and packed for the MFMA.
    assert count(r"^\s*ds_read_u8\b", natural) == 60
    assert count(r"^\s*ds_read_b64_tr_b8\b", natural) == 0
    # mn_major reads each scale pair with transposing loads (A twice, B once) in
    # the prologue, the loop and the odd-tile tail. Each 4-byte register already
    # holds one MFMA's scales, so no byte packing is left, and splitting the
    # pair into per-tile pieces adds no LDS writes or permutes.
    assert count(r"^\s*ds_read_b64_tr_b8\b", amdgcn) == 9
    assert "ds_read_u8" not in amdgcn
    assert "v_perm_b32" not in amdgcn
    assert "ds_bpermute" not in amdgcn
    assert count(r"^\s*ds_write", amdgcn) == count(r"^\s*ds_write", natural)
    assert count(r"^\s*v_mfma_scale_f32_16x16x128_f8f6f4\b",
                 amdgcn) == count(r"^\s*v_mfma_scale_f32_16x16x128_f8f6f4\b", natural)
    assert re.search(r"^\s*\.private_segment_fixed_size:\s*0\s*$", amdgcn, re.MULTILINE)
    assert ".vgpr_spill_count: 0" in amdgcn


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_n128_mn_major_scale_codegen(fresh_triton_cache):
    import re

    def count(pattern, amdgcn):
        return len(re.findall(pattern, amdgcn, re.MULTILINE))

    natural = _compile_interwave(2048, 512, 6144, False, block_n=128).asm["amdgcn"]
    amdgcn = _compile_interwave(2048, 512, 6144, True, block_n=128).asm["amdgcn"]
    assert count(r"^\s*ds_read_u8\b", natural) == 50
    # The (256, 8) A pair is read like the 256x256 kernel's, one half per
    # transposing load. The (128, 8) B pair holds only 4 bytes per lane, so B
    # keeps its 10 byte reads.
    assert count(r"^\s*ds_read_b64_tr_b8\b", amdgcn) == 6
    assert count(r"^\s*ds_read_u8\b", amdgcn) == 10
    assert "ds_bpermute" not in amdgcn
    assert count(r"^\s*ds_write", amdgcn) == count(r"^\s*ds_write", natural)
    assert count(r"^\s*v_mfma_scale_f32_16x16x128_f8f6f4\b",
                 amdgcn) == count(r"^\s*v_mfma_scale_f32_16x16x128_f8f6f4\b", natural)
    assert re.search(r"^\s*\.private_segment_fixed_size:\s*0\s*$", amdgcn, re.MULTILINE)
    assert ".vgpr_spill_count: 0" in amdgcn


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,block_n", [(8192, 8192, 8192, 256), (2048, 512, 6144, 128)])
def test_mm_mxfp6_gfx950_blocked_scale_codegen(fresh_triton_cache, M, N, K, block_n):
    import re

    def count(pattern, amdgcn):
        return len(re.findall(pattern, amdgcn, re.MULTILINE))

    natural = _compile_interwave(M, N, K, False, block_n=block_n).asm["amdgcn"]
    blocked = _compile_interwave(M, N, K, False, block_n=block_n, blocked=True).asm["amdgcn"]

    # The pair buffer's shared layout is the atom order itself, so each lane's
    # four scale bytes stay one dword of a direct-to-LDS copy: blocked issues
    # exactly the global-to-LDS loads natural does, at the same widths, and no
    # byte load appears. _iw_load passes no contiguity hint for the scale
    # copy, so this is the check that notices if layout inference stops
    # seeing the contiguity -- the counts below would move long before a
    # nightly bench did. Widths are compared as a multiset rather than pinned
    # to numbers, since the operand copies dominate them and belong to other
    # tests.
    def lds_load_widths(amdgcn):
        return sorted(re.findall(r"^\s*(buffer_load_\w+)[^\n]*\blds\s*$", amdgcn, re.MULTILINE))

    assert lds_load_widths(blocked) == lds_load_widths(natural)
    assert not any("ubyte" in width or "sbyte" in width for width in lds_load_widths(blocked))
    # The natural (128, 4) slice reads address the blocked image unchanged,
    # so the read side can't cost more than natural's byte-at-a-time reads,
    # and nothing takes a trip through registers on the way into LDS.
    assert count(r"^\s*ds_read", blocked) <= count(r"^\s*ds_read", natural)
    assert count(r"^\s*ds_write", blocked) == count(r"^\s*ds_write", natural)
    assert count(r"^\s*v_mfma_scale_f32_16x16x128_f8f6f4\b",
                 blocked) == count(r"^\s*v_mfma_scale_f32_16x16x128_f8f6f4\b", natural)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_stream_k_mn_major_spills(fresh_triton_cache):
    import re

    from triton import knobs
    from triton.runtime.jit import MockTensor
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950 import _gemm_mxfp6_interwave_sk

    M, N, K = 2048, 4096, 8192
    a, b = MockTensor(torch.uint8, (M, K)), MockTensor(torch.uint8, (N, K))
    with knobs.runtime.scope():
        knobs.runtime.override_arch = "gfx950"
        compiled = _gemm_mxfp6_interwave_sk.warmup(a, b, MockTensor(torch.bfloat16, (M, N)),
                                                   MockTensor(torch.float32, (3, M, N)),
                                                   MockTensor(torch.int32, (1024, )),
                                                   MockTensor(torch.uint8, (K // 32, M)),
                                                   MockTensor(torch.uint8, (K // 32, N)), M, N, K, 256, 4, "e2m3",
                                                   "e3m2", True, grid=(256, ), num_warps=8, num_stages=1,
                                                   matrix_instr_nonkdim=16, disable_unclustered_high_rp_reschedule=True,
                                                   reverse_local_assignment=True,
                                                   llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ))
    amdgcn = compiled.asm["amdgcn"]
    # The segment loop runs at the 256-VGPR limit. Spilled segment invariants are
    # reloaded behind the segment's in-flight tile copies and stall on all of them.
    assert int(re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn).group(1)) <= 2


def _reference(a_codes, sa, b_codes, sb, a_format="e2m3", b_format="e3m2"):
    formats = {"e2m3": (2, 1), "e3m2": (3, 3)}
    reference_a = _decode_fp6(
        a_codes, *formats[a_format]) * torch.exp2(sa.view(torch.uint8).double() - 127).repeat_interleave(32, dim=1)
    reference_b = _decode_fp6(
        b_codes, *formats[b_format]) * torch.exp2(sb.view(torch.uint8).double() - 127).repeat_interleave(32, dim=1)
    reference = reference_a @ reference_b.T
    return reference, 1e-1 + 1e-2 * reference.abs() + 2**-14 * (reference_a.abs() @ reference_b.abs().T)


def _random_codes(M, N, K, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a_codes = torch.randint(0, 64, (M, K), dtype=torch.uint8, device="cuda", generator=generator)
    b_codes = torch.randint(0, 64, (N, K), dtype=torch.uint8, device="cuda", generator=generator)
    sa = torch.randint(124, 129, (M, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    sb = torch.randint(124, 129, (N, K // 32), dtype=torch.uint8, device="cuda", generator=generator)
    return a_codes, sa.view(torch.float8_e8m0fnu), b_codes, sb.view(torch.float8_e8m0fnu)


def _mid_dispatch(monkeypatch, M, N, K, sf_layout):
    """The launch ``mm_mxfp6`` makes for this problem on 256 CUs, recorded instead of run.

    Routes give the same bits, so the tests check which kernel ran by replacing every launch (and the scale
    repacks feeding them) with a recorder; the operands are uninitialized and never read.
    """
    from types import SimpleNamespace

    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950, gfx950_core, gfx950_mid

    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=256))
    spies = {
        "launch_iw256":
        lambda *args, **kwargs: calls.append(("shift", ) if args[2].shape[0] % 256 else
                                             ("split", kwargs["split_k"], kwargs.get("presh"))),
        "launch_sk":
        lambda *args, **kwargs: calls.append(
            ("stream_k", kwargs["pieces"], kwargs["per_program"], kwargs.get("presh"))),
        "launch_core":
        lambda *args, **kwargs: calls.append((*args[7], kwargs.get("preshuffled", False))),
    }
    for name, spy in spies.items():
        if hasattr(gfx950_mid, name):
            monkeypatch.setattr(gfx950_mid, name, spy)
    for name in ("blocked_scales", "natural_scales"):
        if hasattr(gfx950_mid, name):
            monkeypatch.setattr(gfx950_mid, name, lambda sa, sb, *args, **kwargs: (sa, sb))
    monkeypatch.setattr(gfx950, "_natural_scales", lambda scale, *args: scale)
    monkeypatch.setattr(gfx950, "_launch_interwave", lambda *args, **kwargs: calls.append(("base", "interwave")))
    monkeypatch.setattr(gfx950, "_launch_full", lambda *args, **kwargs: calls.append(("base", "native")))
    monkeypatch.setattr(gfx950_core, "launch", lambda *args, **kwargs: calls.append(("base", "core")))
    a = torch.empty((M, K), device="cuda", dtype=torch.uint8)
    b = torch.empty((N, K), device="cuda", dtype=torch.uint8)
    scale = torch.empty(1, device="cuda", dtype=torch.uint8)
    out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    gfx950.mm_mxfp6(a, scale, b, scale, out=out, sf_layout=sf_layout)
    assert len(calls) == 1, calls
    return calls[0]


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,split_k", [
    # Fewer tiles than XCDs (uneven XCD shares), even and odd K tiles.
    (512, 512, 1024, 1),
    (512, 768, 1152, 1),
    # Fused two-way split with an odd tile count per split.
    (512, 768, 2304, 2),
    # Reduced splits: uneven (one extra tile for the first split), odd count, and 16-way.
    (512, 512, 2688, 5),
    (256, 512, 3200, 3),
    (256, 512, 4608, 16),
    # Two tail tiles: an odd count per split plus an extra one.
    (256, 512, 2944, 3),
])
@pytest.mark.parametrize("xcd", [False, True])
def test_mm_mxfp6_gfx950_mid_split_k(M, N, K, split_k, xcd):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import launch_iw256

    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_iw256(a, _to_blocked(sa), b, _to_blocked(sb), out, "e2m3", "e3m2", split_k=split_k, xcd=xcd)
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    # Partials are added in split order whatever the arrival order, and a
    # second launch on the stream reuses the counters the first one reset.
    repeat = torch.full_like(out, float("nan"))
    launch_iw256(a, _to_blocked(sa), b, _to_blocked(sb), repeat, "e2m3", "e3m2", split_k=split_k, xcd=xcd)
    assert torch.equal(repeat, out)
    natural = torch.full_like(out, float("nan"))
    launch_iw256(a, sa, b, sb, natural, "e2m3", "e3m2", split_k=split_k, xcd=xcd, blocked=False)
    assert torch.equal(natural, out)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [(256, 384, 512), (512, 1024, 2048)])
@pytest.mark.parametrize("b_repeat", [1, 2, 3, 4])
def test_mm_mxfp6_gfx950_mid_blocked_scales(M, N, K, b_repeat):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import blocked_scales

    _, sa, _, sb = _random_codes(M, N, K)
    want_a, want_b = _to_blocked(sa).view(torch.uint8).reshape(-1), _to_blocked(sb).view(torch.uint8).reshape(-1)
    chunk = (b_repeat * 32, (b_repeat + 1) // 2 * 64)
    for layout, (xa, xb) in (("natural", (sa, sb)), ("mn_major", (sa.T.contiguous(), sb.T.contiguous())),
                             ("mfma_preshuffled", (_preshuffle(sa, 4), _preshuffle(sb, b_repeat)))):
        got_a, got_b = blocked_scales(xa, xb, M, N, K, layout, chunk if layout == "mfma_preshuffled" else (128, 128))
        assert torch.equal(got_a.view(torch.uint8), want_a), layout
        assert torch.equal(got_b.view(torch.uint8), want_b), layout


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,b_repeat", [(1024, 512, 8192, 3), (1024, 768, 12416, 4)])
def test_mm_mxfp6_gfx950_mid_route_layouts(M, N, K, b_repeat, monkeypatch):
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_mid as mid
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import split_k_for

    assert split_k_for(M, N, K, torch.cuda.get_device_properties(0).multi_processor_count) is not None
    # Production routing is the exact measured set; admit this reduced shape in
    # every layout so the dispatch and conversions still get numerics coverage.
    layouts = ("natural", "mn_major", "cublas_blocked", "mfma_preshuffled")
    monkeypatch.setattr(mid, "_MEASURED_SPLIT", mid._MEASURED_SPLIT | {(M, N, K, layout) for layout in layouts})
    assert all(mid.mid_route(M, N, K, layout, 256)[0] == "split" for layout in layouts)
    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    blocked = mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), sf_layout="cublas_blocked")
    error = (blocked.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    assert torch.equal(mm_mxfp6(a, sa, b, sb), blocked)
    assert torch.equal(mm_mxfp6(a, sa.T.contiguous(), b, sb.T.contiguous(), sf_layout="mn_major"), blocked)
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_mid

    chunk = (b_repeat * 32, (b_repeat + 1) // 2 * 64)
    out = torch.full_like(blocked, float("nan"))
    assert gfx950_mid.mm_mxfp6_mid(a, _preshuffle(sa, 4), b, _preshuffle(sb, b_repeat), out, "mfma_preshuffled", "e2m3",
                                   "e3m2", b_chunk=chunk)
    assert torch.equal(out, blocked)


def test_mm_mxfp6_gfx950_mid_split_k_for():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import split_k_for

    expected = {
        (2048, 3072, 18048):
        2,
        (2048, 3584, 25600):
        2,
        (1024, 6144, 22656):
        2,
        (1024, 1024, 159744):
        16,
        (1024, 6144, 159744):
        8,
        (2048, 6144, 159744):
        4,
        (2048, 6144, 22656):
        1,
        (1024, 3072, 15360):
        5,
        (2048, 1024, 24576):
        8,
        # Full unsplit grids, short K and ragged or unaligned shapes keep the base route.
        (2048, 24576, 6144):
        None,
        (2048, 8192, 3072):
        None,
        (65536, 1024, 4096):
        None,
        (2048, 22464, 1024):
        None,
        (128, 3584, 25600):
        None,
        # No candidate at all (264 tiles), and only an under-filled unsplit
        # grid (132 tiles): the base route, not a crash or 132 programs.
        (2048, 8448, 16384):
        None,
        (2048, 8448, 8192):
        None,
        (1024, 8448, 159744):
        None,
    }
    assert {shape: split_k_for(*shape, 256) for shape in expected} == expected


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_dispatch(monkeypatch):
    # The kernel mm_mxfp6 launches for each gfx950 suite case with M in [1024, 2048] on
    # 256 CUs: (route..., B chunk of preshuffled scales read in place), or the base route.
    expected = {
        (2048, 23040, 1792, 'natural'): ('base', 'interwave'),
        (2048, 23040, 1792, 'cublas_blocked'): ('base', 'interwave'),
        (2048, 22464, 1024, 'natural'): ('shift', ),
        (2048, 22464, 1024, 'cublas_blocked'): ('shift', ),
        (2048, 15360, 3584, 'natural'): ('core', 'tiles', False),
        (2048, 15360, 3584, 'cublas_blocked'): ('core', 'tiles', False),
        (2048, 14976, 1024, 'natural'): ('shift', ),
        (2048, 14976, 1024, 'cublas_blocked'): ('shift', ),
        (2048, 3584, 25600, 'natural'): ('stream_k', 16, 7, None),
        (2048, 3584, 25600, 'cublas_blocked'): ('stream_k', 16, 7, None),
        (2048, 3072, 18048, 'natural'): ('split', 2, None),
        (2048, 3072, 18048, 'cublas_blocked'): ('split', 2, None),
        (1024, 6144, 159744, 'mfma_preshuffled'): ('core', 'split', 8, False, True),
        (1024, 6144, 22656, 'mfma_preshuffled'): ('stream_k', 8, 3, (96, 128)),
        (1024, 32768, 6144, 'cublas_blocked'): ('core', 'tiles', False),
        (1024, 1024, 159744, 'cublas_blocked'): ('split', 16, None),
        (1024, 159744, 1024, 'cublas_blocked'): ('base', 'core'),
        (1024, 153600, 1024, 'cublas_blocked'): ('base', 'core'),
        (1024, 6144, 67584, 'mfma_preshuffled'): ('split', 8, (96, 128)),
        (1024, 6144, 39936, 'cublas_blocked'): ('stream_k', 8, 3, None),
        (1024, 3072, 15360, 'cublas_blocked'): ('split', 5, None),
        (1024, 24576, 6144, 'cublas_blocked'): ('stream_k', 2, 3, None),
        (1024, 1024, 24576, 'mfma_preshuffled'): ('split', 16, (128, 128)),
        (1024, 64512, 1024, 'cublas_blocked'): ('base', 'interwave'),
        (1024, 36864, 1024, 'mfma_preshuffled'): ('stream_k', 2, 6, (96, 128)),
        (1024, 3072, 12416, 'cublas_blocked'): ('split', 5, None),
        (1024, 8192, 3072, 'mfma_preshuffled'): ('core', 'tiles', True),
        (2048, 6144, 159744, 'mfma_preshuffled'): ('core', 'split', 4, False, True),
        (2048, 6144, 22656, 'mfma_preshuffled'): ('stream_k', 4, 3, (96, 128)),
        (2048, 32768, 6144, 'mfma_preshuffled'): ('core', 'tiles', True),
        (2048, 1024, 159744, 'cublas_blocked'): ('core', 'split', 8, False, False),
        (2048, 159744, 1024, 'cublas_blocked'): ('base', 'core'),
        (2048, 153600, 1024, 'cublas_blocked'): ('base', 'core'),
        (2048, 6144, 67584, 'mfma_preshuffled'): ('split', 4, (96, 128)),
        (2048, 6144, 39936, 'mfma_preshuffled'): ('stream_k', 8, 6, (96, 128)),
        (2048, 3072, 15360, 'mfma_preshuffled'): ('split', 2, (96, 128)),
        (2048, 24576, 6144, 'cublas_blocked'): ('stream_k', 2, 6, None),
        (2048, 1024, 24576, 'mfma_preshuffled'): ('core', 'split', 8, False, True),
        (2048, 64512, 1024, 'cublas_blocked'): ('base', 'core'),
        (2048, 36864, 1024, 'mfma_preshuffled'): ('core', 'tiles', True),
        (2048, 3072, 12416, 'mfma_preshuffled'): ('split', 2, (96, 128)),
        (2048, 8192, 3072, 'cublas_blocked'): ('base', 'interwave'),
    }
    got = {}
    for key in expected:
        with monkeypatch.context() as patch:
            got[key] = _mid_dispatch(patch, *key)
    assert got == expected


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K,pieces,per_program", [
    # Programs spanning two tiles; tiles split two and three ways.
    (256, 768, 2048, 4, 3),
    # Odd-length pieces (single-tile tails) over 16 programs.
    (512, 768, 2944, 8, 3),
    # Seven pieces per program over 16-piece tiles.
    (512, 1792, 4096, 16, 7),
    # More pieces per program than per tile: 1.5 tiles per program.
    (512, 768, 2048, 2, 3),
])
def test_mm_mxfp6_gfx950_mid_stream_k(M, N, K, pieces, per_program):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import launch_sk

    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_sk(a, _to_blocked(sa), b, _to_blocked(sb), out, "e2m3", "e3m2", pieces=pieces, per_program=per_program)
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    repeat = torch.full_like(out, float("nan"))
    launch_sk(a, _to_blocked(sa), b, _to_blocked(sb), repeat, "e2m3", "e3m2", pieces=pieces, per_program=per_program)
    assert torch.equal(repeat, out)
    natural = torch.full_like(out, float("nan"))
    launch_sk(a, sa, b, sb, natural, "e2m3", "e3m2", pieces=pieces, per_program=per_program, blocked=False)
    assert torch.equal(natural, out)


def test_mm_mxfp6_gfx950_mid_route():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import _MEASURED_SPLIT, _modeled_us, mid_route, split_k_for

    # The measured cases, each with the split the model picks for it (the fastest split timed).
    expected = {
        (2048, 3584, 25600, "natural"): 2,
        (2048, 3584, 25600, "cublas_blocked"): 2,
        (2048, 3072, 18048, "natural"): 2,
        (2048, 3072, 18048, "cublas_blocked"): 2,
        (1024, 6144, 159744, "mfma_preshuffled"): 8,
        (1024, 6144, 22656, "mfma_preshuffled"): 2,
        (1024, 1024, 159744, "cublas_blocked"): 16,
        (1024, 6144, 67584, "mfma_preshuffled"): 8,
        (1024, 3072, 15360, "cublas_blocked"): 5,
        (1024, 1024, 24576, "natural"): 16,
        (1024, 1024, 24576, "mfma_preshuffled"): 16,
        (1024, 3072, 12416, "cublas_blocked"): 5,
        (2048, 6144, 159744, "mfma_preshuffled"): 4,
        (2048, 6144, 22656, "mfma_preshuffled"): 1,
        (2048, 1024, 159744, "cublas_blocked"): 8,
        (2048, 6144, 67584, "mfma_preshuffled"): 4,
        (2048, 6144, 39936, "mfma_preshuffled"): 4,
        (2048, 3072, 15360, "mfma_preshuffled"): 2,
        (2048, 1024, 24576, "mfma_preshuffled"): 8,
        (2048, 3072, 12416, "mfma_preshuffled"): 2,
    }
    assert _MEASURED_SPLIT == frozenset(expected)
    assert {key: split_k_for(*key[:3], 256) for key in expected} == expected
    # Exact measured cases only: an untimed layout of a measured shape, mn_major,
    # the under-filled and no-candidate shapes, and another CU count all keep the
    # base route (test_mm_mxfp6_gfx950_mid_dispatch checks what mm_mxfp6 launches).
    for args in [(2048, 3072, 18048, "mfma_preshuffled", 256), (2048, 3072, 18048, "mn_major", 256),
                 (1024, 6144, 39936, "natural", 256), (1024, 8448, 159744, "cublas_blocked", 256),
                 (2048, 8448, 16384, "natural", 256), (2048, 3072, 18048, "natural", 128)]:
        assert mid_route(*args) is None, args
    # The fused fixup is paid per wave: two waves of a two-way split cost the
    # fixup twice, not once.
    one = _modeled_us(128, 64, 2, 1024 * 1024, 256)
    two = _modeled_us(256, 64, 2, 1024 * 1024, 256)
    assert two == 2 * one


def test_mm_mxfp6_gfx950_mid_stream_k_route():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import _TUNED, mid_route

    expected = {
        (2048, 3584, 25600, "natural"): ("stream_k", 16, 7),
        (2048, 3584, 25600, "cublas_blocked"): ("stream_k", 16, 7),
        (1024, 6144, 22656, "mfma_preshuffled"): ("stream_k", 8, 3),
        (1024, 6144, 39936, "cublas_blocked"): ("stream_k", 8, 3),
        (2048, 6144, 22656, "mfma_preshuffled"): ("stream_k", 4, 3),
        (2048, 6144, 39936, "mfma_preshuffled"): ("stream_k", 8, 6),
        (1024, 24576, 6144, "cublas_blocked"): ("stream_k", 2, 3),
        (1024, 36864, 1024, "mfma_preshuffled"): ("stream_k", 2, 6),
        (2048, 24576, 6144, "cublas_blocked"): ("stream_k", 2, 6),
    }
    assert _TUNED == expected
    # Untimed layouts don't inherit a Stream-K entry.
    for key in expected:
        for layout in ("natural", "mn_major", "cublas_blocked", "mfma_preshuffled"):
            if (*key[:3], layout) not in expected:
                route = mid_route(*key[:3], layout, 256)
                assert route is None or route[0] != "stream_k", (key, layout, route)

    # K phases per XCD: (16, 7) runs two, the rest one.
    def phases(pieces, per_program):
        counts = {len({(p * per_program) % pieces for p in range(xcd, 256, 8)}) for xcd in range(8)}
        assert len(counts) == 1
        return counts.pop()

    assert {key: phases(*route[1:])
            for key, route in expected.items()
            } == {key: 2 if route == ("stream_k", 16, 7) else 1
                  for key, route in expected.items()}


def test_mm_mxfp6_gfx950_mid_shift_route():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import _MEASURED_SHIFT, mid_route

    assert _MEASURED_SHIFT == frozenset({
        (2048, 22464, 1024, "natural"),
        (2048, 22464, 1024, "cublas_blocked"),
        (2048, 14976, 1024, "natural"),
        (2048, 14976, 1024, "cublas_blocked"),
    })
    assert all(mid_route(*key, 256) == ("shift", ) for key in _MEASURED_SHIFT)
    # Nothing else with N not a multiple of 256 routes here: under-filled grids,
    # long K, the measured shapes at another K or layout, and another CU count.
    for args in [(1024, 4224, 159744, "natural", 256), (1024, 4160, 1024, "natural", 256),
                 (1024, 4224, 1024, "cublas_blocked", 256), (2048, 22464, 8192, "natural", 256),
                 (2048, 22464, 1024, "mn_major", 256), (2048, 14976, 1024, "mfma_preshuffled", 256),
                 (2048, 22464, 1024, "natural", 128)]:
        assert mid_route(*args) is None, args


def test_mm_mxfp6_gfx950_mid_preshuffled_unsplit_route():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import _MEASURED_PRESH_UNSPLIT, mid_route

    assert _MEASURED_PRESH_UNSPLIT == frozenset({(2048, 32768, 6144), (2048, 36864, 1024)})
    # No split doesn't mean a full grid: only the measured cases, preshuffled only, 256 CUs.
    for args in [(1024, 9472, 7936, "mfma_preshuffled", 256), (1024, 768, 2048, "mfma_preshuffled", 256),
                 (2048, 36864, 1024, "natural", 256), (2048, 36864, 1024, "mfma_preshuffled", 128),
                 (2048, 36864, 1024, "mfma_preshuffled", 304)]:
        assert mid_route(*args) is None, args


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
# N % 256 of 128, 192 and 64 (the 192-row shift, with the blocked-to-natural copy).
@pytest.mark.parametrize("M,N,K", [(1024, 4224, 1024), (1024, 4288, 1152), (1024, 4160, 1152)])
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp6_gfx950_mid_shifted_last_tile(M, N, K, sf_layout, monkeypatch):
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_mid as mid

    # Production routing is the exact measured set; admit this reduced shape.
    monkeypatch.setattr(mid, "_MEASURED_SHIFT", mid._MEASURED_SHIFT | {(M, N, K, sf_layout), (M, N, K, "natural")})
    assert mid.mid_route(M, N, K, sf_layout, 256) == ("shift", )
    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    backing = torch.full((M + 64, N), -17, device="cuda", dtype=torch.bfloat16)
    out = backing[:M]
    scales = (sa, sb) if sf_layout == "natural" else (_to_blocked(sa), _to_blocked(sb))
    assert mm_mxfp6(_pack_fp6_dense(a_codes), scales[0], _pack_fp6_dense(b_codes), scales[1], out=out,
                    sf_layout=sf_layout) is out
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    torch.testing.assert_close(backing[M:], torch.full_like(backing[M:], -17), rtol=0, atol=0)
    # The overlapping tile recomputes the same bits, so both layouts agree exactly.
    natural = mm_mxfp6(_pack_fp6_dense(a_codes), sa, _pack_fp6_dense(b_codes), sb)
    assert torch.equal(out, natural)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_natural_scales():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import natural_scales

    M, N, K = 384, 4288, 1152
    _, sa, _, sb = _random_codes(M, N, K)
    got_a, got_b = natural_scales(_to_blocked(sa), _to_blocked(sb), M, N, K)
    assert torch.equal(got_a.view(torch.uint8), sa.view(torch.uint8))
    assert torch.equal(got_b.view(torch.uint8), sb.view(torch.uint8))


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
@pytest.mark.parametrize("M,N,K", [
    # Three N tiles: every phase of the 96-row B chunks against the 256-row tiles.
    (256, 768, 2304),
    # Odd K tile count (a tail tile) and an uneven split.
    (512, 768, 2944),
])
@pytest.mark.parametrize("b_repeat", [2, 3, 4])
@pytest.mark.parametrize("route", [("split", 1), ("split", 2), ("split", 5), ("stream_k", 4, 3)])
def test_mm_mxfp6_gfx950_mid_preshuffled_in_place(M, N, K, b_repeat, route):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import launch_iw256, launch_sk

    a, sa, b, sb = _random_operands(M, N, K)
    chunk = (b_repeat * 32, (b_repeat + 1) // 2 * 64)
    psa, psb = _preshuffle(sa, 4), _preshuffle(sb, b_repeat)

    def run(xa, xb, **kwargs):
        out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
        if route[0] == "stream_k":
            if M // 256 * (N // 256) * route[1] % route[2]:
                pytest.skip("pieces do not divide over programs")
            launch_sk(a, xa, b, xb, out, "e2m3", "e3m2", pieces=route[1], per_program=route[2], **kwargs)
        else:
            launch_iw256(a, xa, b, xb, out, "e2m3", "e3m2", split_k=route[1], **kwargs)
        return out

    blocked = run(_to_blocked(sa), _to_blocked(sb))
    assert torch.equal(run(psa, psb, presh=chunk), blocked)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_preshuffled_route(monkeypatch):
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_mid as mid

    M, N, K = 1024, 768, 2048
    # 12 tiles: production routing doesn't take it, so admit it for the numerics.
    monkeypatch.setattr(mid, "_MEASURED_PRESH_UNSPLIT", mid._MEASURED_PRESH_UNSPLIT | {(M, N, K)})
    assert mid.mid_route(M, N, K, "mfma_preshuffled", 256) == ("split", 1)
    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    natural = mm_mxfp6(a, sa, b, sb)
    error = (natural.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    # B chunks of 96 logical rows (mfma_preshuffled scales for this shape), read in place.
    out = torch.full_like(natural, float("nan"))
    assert mm_mxfp6(a, _preshuffle(sa, 4), b, _preshuffle(sb, 3), out=out, sf_layout="mfma_preshuffled") is out
    assert torch.equal(out, natural)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_preshuffled_96_spills(fresh_triton_cache):
    import re

    from triton import knobs
    from triton.runtime.jit import MockTensor
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import _LLVM_CL_OPTS, _gemm_mid_iw256

    # A measured unsplit case with 96-row B chunks: the largest LDS footprint here.
    M, N, K = 2048, 36864, 1024
    a, b = MockTensor(torch.uint8, (M, K)), MockTensor(torch.uint8, (N, K))
    c = MockTensor(torch.bfloat16, (M, N))
    scales = MockTensor(torch.uint8, (M * K // 32, ))
    with knobs.runtime.scope():
        knobs.runtime.override_arch = "gfx950"
        compiled = _gemm_mid_iw256.warmup(a, b, c, c, c, scales, scales, M, N, K, K // 128, 1, False, 4, True, "e2m3",
                                          "e3m2", False, 0, True, 96, 128, grid=(M // 256 * (N // 256), ), num_warps=8,
                                          num_stages=1, matrix_instr_nonkdim=16,
                                          disable_unclustered_high_rp_reschedule=True, reverse_local_assignment=True,
                                          llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ), llvm_cl_opts=_LLVM_CL_OPTS)
    assert int(re.search(r"\.vgpr_spill_count:\s*(\d+)", compiled.asm["amdgcn"]).group(1)) == 0


@pytest.mark.parametrize("M,N,K,route,iw_route", [
    # Whole tiles: eight tiles, K tiles not a multiple of four.
    (512, 1024, 1408, ("core", "tiles"), ("split", 1)),
    # Fused two-way split with odd splits; reduced 3- and 5-way splits, uneven, one item per program.
    (512, 768, 2944, ("core", "split", 2, True), ("split", 2)),
    (256, 512, 3200, ("core", "split", 3, False), ("split", 3)),
    (512, 512, 2688, ("core", "split", 5, False), ("split", 5)),
    # Stream-K: programs spanning two tiles, odd pieces; 1.5 tiles per program.
    (512, 768, 2944, ("core", "stream_k", 8, 3), ("stream_k", 8, 3)),
    (512, 768, 2048, ("core", "stream_k", 2, 3), ("stream_k", 2, 3)),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_mm_mxfp6_gfx950_mid_core_routes(M, N, K, route, iw_route, blocked):
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import launch_core, launch_iw256, launch_sk

    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    xa, xb = (_to_blocked(sa), _to_blocked(sb)) if blocked else (sa, sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_core(a, xa, b, xb, out, "e2m3", "e3m2", route, blocked=blocked)
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    # The same K ranges and order of partial sums as the interwave route: the same bits.
    interwave = torch.full_like(out, float("nan"))
    if iw_route[0] == "stream_k":
        launch_sk(a, xa, b, xb, interwave, "e2m3", "e3m2", pieces=iw_route[1], per_program=iw_route[2], blocked=blocked)
    else:
        launch_iw256(a, xa, b, xb, interwave, "e2m3", "e3m2", split_k=iw_route[1], blocked=blocked)
    assert torch.equal(out, interwave)
    repeat = torch.full_like(out, float("nan"))
    launch_core(a, xa, b, xb, repeat, "e2m3", "e3m2", route, blocked=blocked)
    assert torch.equal(repeat, out)


def test_mm_mxfp6_gfx950_mid_core_route_table():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import _CORE_ROUTES, mid_route

    expected = {
        (2048, 15360, 3584, "natural"): ("core", "tiles"),
        (2048, 15360, 3584, "cublas_blocked"): ("core", "tiles"),
        (1024, 6144, 159744, "mfma_preshuffled"): ("core", "split", 8, False),
        (1024, 32768, 6144, "cublas_blocked"): ("core", "tiles"),
        (1024, 8192, 3072, "mfma_preshuffled"): ("core", "tiles"),
        (2048, 6144, 159744, "mfma_preshuffled"): ("core", "split", 4, False),
        (2048, 32768, 6144, "mfma_preshuffled"): ("core", "tiles"),
        (2048, 1024, 159744, "cublas_blocked"): ("core", "split", 8, False),
        (2048, 1024, 24576, "mfma_preshuffled"): ("core", "split", 8, False),
        (2048, 36864, 1024, "mfma_preshuffled"): ("core", "tiles"),
    }
    assert _CORE_ROUTES == expected
    assert {key: mid_route(*key, 256) for key in expected} == expected
    # Untimed layouts and other CU counts keep their interwave or base routes.
    assert mid_route(2048, 15360, 3584, "natural", 304) is None
    assert mid_route(2048, 15360, 3584, "mn_major", 256) is None
    assert mid_route(1024, 1024, 24576, "mfma_preshuffled", 256) == ("split", 16)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_core_whole_tile_stream_k(monkeypatch):
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_mid as mid

    # Whole tiles per program (per_program a multiple of pieces): one owner per
    # tile, so the core gets placeholder workspace and locks, end to end through mm_mxfp6.
    M, N, K = 1024, 768, 2048
    route = ("core", "stream_k", 2, 2)
    monkeypatch.setattr(mid, "_CORE_ROUTES", {**mid._CORE_ROUTES, (M, N, K, "cublas_blocked"): route})
    assert mid.mid_route(M, N, K, "cublas_blocked", 256) == route
    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    out = mm_mxfp6(a, _to_blocked(sa), b, _to_blocked(sb), sf_layout="cublas_blocked")
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    unsplit = torch.full_like(out, float("nan"))
    mid.launch_iw256(a, _to_blocked(sa), b, _to_blocked(sb), unsplit, "e2m3", "e3m2", split_k=1)
    assert torch.equal(out, unsplit)


def test_mm_mxfp6_gfx950_mid_core_route_ranges():
    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import launch_core

    a = torch.empty((512, 1024), dtype=torch.uint8)
    b = torch.empty((512, 1024), dtype=torch.uint8)
    out = torch.empty((512, 512), dtype=torch.bfloat16)
    for route in [("core", "split", 9, False), ("core", "split", 0, False), ("core", "stream_k", 9, 3),
                  ("core", "stream_k", 4, 3), ("core", "bogus")]:
        with pytest.raises(AssertionError):
            launch_core(a, a, b, b, out, "e2m3", "e3m2", route, blocked=True)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_core_split_several_waves(monkeypatch):
    from types import SimpleNamespace

    from triton.tlx.ops.kernels.mm_mxfp6.gfx950_mid import launch_core, launch_iw256

    # 30 split items on an 8-program grid, so programs take several items.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=8))
    M, N, K = 512, 768, 3200
    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    out = torch.full((M, N), float("nan"), device="cuda", dtype=torch.bfloat16)
    launch_core(a, _to_blocked(sa), b, _to_blocked(sb), out, "e2m3", "e3m2", ("core", "split", 5, False), blocked=True)
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    interwave = torch.full_like(out, float("nan"))
    launch_iw256(a, _to_blocked(sa), b, _to_blocked(sb), interwave, "e2m3", "e3m2", split_k=5)
    assert torch.equal(out, interwave)


@pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")
def test_mm_mxfp6_gfx950_mid_core_preshuffled_route(monkeypatch):
    from triton.tlx.ops import mm_mxfp6
    from triton.tlx.ops.kernels.mm_mxfp6 import gfx950_mid as mid

    M, N, K = 1024, 512, 2048
    route = ("core", "split", 2, True)
    monkeypatch.setattr(mid, "_CORE_ROUTES", {**mid._CORE_ROUTES, (M, N, K, "mfma_preshuffled"): route})
    assert mid.mid_route(M, N, K, "mfma_preshuffled", 256) == route
    calls = []
    launch_core = mid.launch_core
    monkeypatch.setattr(mid, "launch_core", lambda *args, **kwargs: calls.append(
        (args[7], kwargs)) or launch_core(*args, **kwargs))
    a_codes, sa, b_codes, sb = _random_codes(M, N, K)
    a, b = _pack_fp6_dense(a_codes), _pack_fp6_dense(b_codes)
    reference, tolerance = _reference(a_codes, sa, b_codes, sb)
    # Default 96-row B chunks end to end (read in place by the core), then a
    # non-default identity chunk through mm_mxfp6_mid: the repack has to honor b_chunk.
    out = mm_mxfp6(a, _preshuffle(sa, 4), b, _preshuffle(sb, 3), sf_layout="mfma_preshuffled")
    error = (out.double() - reference).abs()
    assert torch.all(error <= tolerance), f"maximum error/tolerance: {(error / tolerance).max().item()}"
    override = torch.full_like(out, float("nan"))
    assert mid.mm_mxfp6_mid(a, _preshuffle(sa, 4), b, _preshuffle(sb, 4), override, "mfma_preshuffled", "e2m3", "e3m2",
                            b_chunk=(128, 128))
    assert torch.equal(override, out)
    # The default chunk is read in place; the override is repacked to cuBLAS-blocked.
    assert calls == [(route, {"blocked": False, "preshuffled": True}), (route, {"blocked": True, "preshuffled": False})]
