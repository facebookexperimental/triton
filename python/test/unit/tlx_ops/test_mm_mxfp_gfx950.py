"""gfx950 public-API coverage for ``tlx.ops.mm_mxfp``."""

from __future__ import annotations

import pytest
import torch

from triton._internal_testing import is_hip_cdna4, swizzle_scale_to_5d

pytestmark = pytest.mark.skipif(not is_hip_cdna4(), reason="Requires gfx950")


def _inputs(m, n, k, *, sf_layout, fp4=False):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(43)
    if fp4:
        a = torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8, generator=generator)
        b = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8, generator=generator)
    else:
        a = torch.randint(-2, 3, (m, k), device="cuda", generator=generator).to(torch.float8_e4m3fn)
        b = torch.randint(-2, 3, (n, k), device="cuda", generator=generator).to(torch.float8_e4m3fn)
    a_scale_bytes = torch.randint(125, 128, (m, k // 32), device="cuda", dtype=torch.uint8, generator=generator)
    b_scale_bytes = torch.randint(125, 128, (n, k // 32), device="cuda", dtype=torch.uint8, generator=generator)
    if sf_layout == "cublas_blocked":
        a_padded = torch.nn.functional.pad(a_scale_bytes, (0, 0, 0, -m % 128))
        b_padded = torch.nn.functional.pad(b_scale_bytes, (0, 0, 0, -n % 128))
        a_scale = swizzle_scale_to_5d(a_padded[None], (m + 127) // 128, k // 128).view(torch.float8_e8m0fnu)
        b_scale = swizzle_scale_to_5d(b_padded[None], (n + 127) // 128, k // 128).view(torch.float8_e8m0fnu)
    else:
        a_scale = a_scale_bytes.view(torch.float8_e8m0fnu)
        b_scale = b_scale_bytes.view(torch.float8_e8m0fnu)
    return (a, a_scale, b, b_scale), (a_scale_bytes, b_scale_bytes)


def _check_sample(out, inputs, scale_bytes):
    a, _, b, _ = inputs
    a_scales, b_scales = scale_bytes
    rows = min(128, a.shape[0])
    cols = min(128, b.shape[0])
    a_dequant = a[:rows].float() * torch.exp2(a_scales[:rows].float() - 127).repeat_interleave(32, dim=1)
    b_dequant = b[:cols].float() * torch.exp2(b_scales[:cols].float() - 127).repeat_interleave(32, dim=1)
    reference = a_dequant @ b_dequant.T
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:rows, :cols].float(), reference, rtol=0.03, atol=0.5)


def _reference_slice(inputs, scale_bytes, row_slice, col_slice):
    a, _, b, _ = inputs
    a_scales, b_scales = scale_bytes
    a_dequant = a[row_slice].float() * torch.exp2(a_scales[row_slice].float() - 127).repeat_interleave(32, dim=1)
    b_dequant = b[col_slice].float() * torch.exp2(b_scales[col_slice].float() - 127).repeat_interleave(32, dim=1)
    return a_dequant @ b_dequant.T


def test_mm_mxfp_gfx950_catalog_entry():
    from triton.tlx.ops._catalog import CATALOG, has_impl, impl_for
    from triton.tlx.ops.kernels.mm_mxfp.gfx950 import mm_mxfp

    specs = [spec for spec in CATALOG if (spec.op, spec.arch) == ("mm_mxfp", "gfx950")]
    assert len(specs) == 1
    assert specs[0].dtypes == frozenset({"float8_e4m3fn", "float4_e2m1fn_x2", "uint8"})
    assert not specs[0].supports_backward
    assert has_impl("mm_mxfp", "gfx950")
    implementation, _ = impl_for("mm_mxfp", arch="gfx950")
    assert implementation is mm_mxfp


@pytest.mark.parametrize("shape", [(128, 128, 128), (256, 384, 512), (1024, 1024, 1024), (2048, 2048, 2048),
                                   (4096, 4096, 4096)])
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp_gfx950_public_numerics(shape, sf_layout):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(*shape, sf_layout=sf_layout)
    out = torch.empty((shape[0], shape[1]), dtype=torch.bfloat16, device="cuda")
    assert mm_mxfp(*inputs, out=out, sf_layout=sf_layout, space="heuristic") is out
    _check_sample(out, inputs, scale_bytes)


@pytest.mark.parametrize("shape", [(1, 1, 128), (128, 128, 384), (129, 257, 512)])
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp_gfx950_e2m1_numerics(shape, sf_layout):
    from triton.tlx.ops import mm_mxfp

    (a, a_scale, b, b_scale), (a_bytes, b_bytes) = _inputs(*shape, sf_layout=sf_layout, fp4=True)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda")

    def dequantize(data, scale):
        indices = torch.stack((data & 15, data >> 4), dim=-1).flatten(1).long()
        return values[indices] * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=1)

    reference = (dequantize(a, a_bytes) @ dequantize(b, b_bytes).T).to(torch.bfloat16)
    out = torch.empty(shape[:2], dtype=torch.bfloat16, device="cuda")
    assert mm_mxfp(
        a.view(torch.float4_e2m1fn_x2),
        a_scale,
        b,
        b_scale,
        a_dtype="e2m1",
        b_dtype="e2m1",
        out=out,
        sf_layout=sf_layout,
    ) is out
    torch.testing.assert_close(out, reference, rtol=0, atol=0)


def test_mm_mxfp_gfx950_e2m1_rejects_invalid_inputs():
    from triton.tlx.ops import InvalidInput, mm_mxfp

    (a, a_scale, b, b_scale), _ = _inputs(64, 128, 128, sf_layout="natural", fp4=True)
    formats = dict(a_dtype="e2m1", b_dtype="e2m1")
    with pytest.raises(InvalidInput, match="expects packed E2M1"):
        mm_mxfp(a.view(torch.float8_e4m3fn), a_scale, b, b_scale, **formats)
    with pytest.raises(InvalidInput, match="K divisible by 128"):
        mm_mxfp(a[:, :32].contiguous(), a_scale, b[:, :32].contiguous(), b_scale, **formats)
    with pytest.raises(InvalidInput, match="natural scales must have exact shapes"):
        mm_mxfp(a, a_scale[:, :2].contiguous(), b, b_scale, **formats)
    with pytest.raises(InvalidInput, match="natural or cublas_blocked scales for E2M1"):
        mm_mxfp(a, a_scale, b, b_scale, sf_layout="mfma_preshuffled", **formats)


@pytest.mark.parametrize("shape", [(1, 1, 128), (65, 73, 128), (128, 129, 128), (129, 128, 128), (129, 257, 256),
                                   (255, 130, 128)])
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp_gfx950_ragged_mn(shape, sf_layout):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(*shape, sf_layout=sf_layout)
    out = mm_mxfp(*inputs, sf_layout=sf_layout)
    reference = _reference_slice(inputs, scale_bytes, slice(None), slice(None))
    assert out.shape == shape[:2]
    torch.testing.assert_close(out.float(), reference, rtol=0.03, atol=0.5)


@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp_gfx950_quad_odd_k_tail(sf_layout):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(4096, 4096, 4224, sf_layout=sf_layout)
    # Only the 33rd K tile contributes; skipping or misaddressing the cold tail
    # must produce the wrong output rather than being masked by the first 32.
    inputs[0][:, :4096] = 0
    inputs[2][:, :4096] = 0
    out = mm_mxfp(*inputs, sf_layout=sf_layout)
    for rows, cols in ((slice(0, 128), slice(0, 128)), (slice(-128, None), slice(-128, None))):
        reference = _reference_slice(inputs, scale_bytes, rows, cols)
        torch.testing.assert_close(out[rows, cols].float(), reference, rtol=0.03, atol=0.5)


def test_mm_mxfp_gfx950_default_space_and_blocked_parity():
    from triton.tlx.ops import mm_mxfp

    natural, scale_bytes = _inputs(256, 384, 512, sf_layout="natural")
    a, a_scale, b, b_scale = natural
    blocked_a = swizzle_scale_to_5d(a_scale.view(torch.uint8).view(1, 256, 16), 2, 4).view(torch.float8_e8m0fnu)
    blocked_b = swizzle_scale_to_5d(b_scale.view(torch.uint8).view(1, 384, 16), 3, 4).view(torch.float8_e8m0fnu)
    natural_out = mm_mxfp(*natural)
    blocked_out = mm_mxfp(a, blocked_a, b, blocked_b, sf_layout="cublas_blocked")
    _check_sample(natural_out, natural, scale_bytes)
    assert torch.equal(natural_out, blocked_out)


def test_mm_mxfp_gfx950_rejects_invalid_scales_and_output():
    from triton.tlx.ops import InvalidInput, mm_mxfp

    inputs, _ = _inputs(128, 256, 128, sf_layout="natural")
    a, a_scale, b, b_scale = inputs
    with pytest.raises(InvalidInput, match="natural scales must have exact shapes"):
        mm_mxfp(a, a_scale[:, :-1].contiguous(), b, b_scale)
    with pytest.raises(InvalidInput, match="expects E8M0"):
        mm_mxfp(a, a_scale.view(torch.uint8), b, b_scale)
    with pytest.raises(InvalidInput, match="out must be contiguous BF16"):
        mm_mxfp(*inputs, out=torch.empty((128, 256), dtype=torch.float16, device="cuda"))


def test_mm_mxfp_gfx950_unaligned_operand_uses_generic_fallback():
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(4096, 4096, 4096, sf_layout="natural")
    a, a_scale, b, b_scale = inputs
    backing = torch.empty(a.numel() + 1, dtype=a.dtype, device=a.device)
    unaligned_a = backing[1:].view_as(a)
    unaligned_a.copy_(a)
    assert unaligned_a.data_ptr() % 16 != 0
    out = mm_mxfp(unaligned_a, a_scale, b, b_scale, space="heuristic")
    _check_sample(out, (unaligned_a, a_scale, b, b_scale), scale_bytes)


@pytest.mark.parametrize("k", [384, 512])
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp_gfx950_generic_scale_word_parity(k, sf_layout):
    from triton.tlx.ops import mm_mxfp
    from triton.tlx.ops.kernels.mm_mxfp.gfx950 import _pack_scale_words

    inputs, scale_bytes = _inputs(256, 384, k, sf_layout=sf_layout)
    a, a_scale, b, b_scale = inputs
    # K512 would use packed words with aligned scales; K384 retains the measured scalar path.
    assert _pack_scale_words(k, a_scale, b_scale) == (k == 512)
    a_scale_backing = torch.empty(a_scale.numel() + 1, dtype=torch.uint8, device=a_scale.device)
    b_scale_backing = torch.empty(b_scale.numel() + 1, dtype=torch.uint8, device=b_scale.device)
    unaligned_a_scale = a_scale_backing[1:].view(a_scale.dtype).view_as(a_scale)
    unaligned_b_scale = b_scale_backing[1:].view(b_scale.dtype).view_as(b_scale)
    unaligned_a_scale.copy_(a_scale)
    unaligned_b_scale.copy_(b_scale)
    assert unaligned_a_scale.data_ptr() % 4 and unaligned_b_scale.data_ptr() % 4
    assert not _pack_scale_words(k, unaligned_a_scale, unaligned_b_scale)
    out = mm_mxfp(a, unaligned_a_scale, b, unaligned_b_scale, sf_layout=sf_layout)
    _check_sample(out, (a, unaligned_a_scale, b, unaligned_b_scale), scale_bytes)


def _mfma_preshuffled(scale, repeat):
    rows, groups = scale.shape
    logical_row_chunk = repeat * 32
    physical_row_chunk = ((repeat + 1) // 2) * 64
    padded_rows = (rows + logical_row_chunk - 1) // logical_row_chunk * physical_row_chunk
    padded = torch.full((padded_rows, groups), 127, dtype=torch.uint8, device=scale.device)
    logical_rows = torch.arange(rows, device=scale.device)
    physical_rows = (logical_rows // logical_row_chunk * physical_row_chunk + logical_rows % logical_row_chunk)
    padded[physical_rows] = scale
    return (padded.view(padded_rows // 64, 2, 32, groups // 4, 2, 2).permute(0, 3, 5, 2, 4,
                                                                             1).contiguous().view(padded_rows, groups))


@pytest.mark.parametrize(
    "shape,a_repeat,b_repeat",
    [
        ((1024, 36864, 1024), 2, 3),
        ((1024, 6144, 67584), 4, 3),
        ((2048, 1024, 24576), 2, 4),
    ],
)
def test_mm_mxfp_gfx950_mfma_preshuffled_scales_are_bitwise_equal(shape, a_repeat, b_repeat):
    from triton.tlx.ops import mm_mxfp

    blocked_inputs, _ = _inputs(*shape, sf_layout="cublas_blocked")
    expected = mm_mxfp(*blocked_inputs, sf_layout="cublas_blocked")
    natural_inputs, scale_bytes = _inputs(*shape, sf_layout="natural")
    a, _, b, _ = natural_inputs
    scale_a, scale_b = scale_bytes
    actual = mm_mxfp(
        a,
        _mfma_preshuffled(scale_a, a_repeat),
        b,
        _mfma_preshuffled(scale_b, b_repeat),
        sf_layout="mfma_preshuffled",
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "shape,a_repeat,b_repeat",
    [
        ((85, 22464, 1024), 2, 1),
        ((85, 3584, 25600), 2, 1),
        ((85, 3072, 18048), 2, 1),
        ((2048, 22464, 1024), 2, 3),
        ((2048, 15360, 3584), 4, 3),
        ((2048, 3584, 25600), 4, 3),
        ((2048, 3072, 18048), 4, 3),
        ((1024, 8192, 3072), 2, 2),
        ((2048, 3072, 15360), 4, 3),
        ((1024, 6144, 22656), 4, 3),
        ((2048, 6144, 22656), 4, 3),
        ((2048, 3072, 12416), 2, 3),
        ((2048, 32768, 6144), 4, 4),
    ],
)
def test_mm_mxfp_gfx950_production_preshuffled_scales(shape, a_repeat, b_repeat):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(*shape, sf_layout="natural")
    a, _, b, _ = inputs
    scale_a, scale_b = scale_bytes
    out = mm_mxfp(
        a,
        _mfma_preshuffled(scale_a, a_repeat),
        b,
        _mfma_preshuffled(scale_b, b_repeat),
        sf_layout="mfma_preshuffled",
    )
    for cols in (slice(0, 128), slice(-128, None)):
        reference = _reference_slice(inputs, scale_bytes, slice(None), cols)
        torch.testing.assert_close(out[:, cols].float(), reference, rtol=0.03, atol=0.5)


def test_mm_mxfp_gfx950_long_k_split12():
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(1024, 1024, 159744, sf_layout="cublas_blocked")
    out = mm_mxfp(*inputs, sf_layout="cublas_blocked")
    _check_sample(out, inputs, scale_bytes)


@pytest.mark.parametrize(
    "shape",
    [
        (1024, 1024, 159744),
        (1024, 6144, 159744),
        (2048, 6144, 159744),
        (2048, 3072, 12416),
        (1024, 1024, 24576),
        (2048, 1024, 24576),
        (1024, 3072, 15360),
        (2048, 3072, 15360),
        (1024, 6144, 22656),
        (2048, 6144, 22656),
    ],
)
def test_mm_mxfp_gfx950_blocked_scale_routes(shape):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(*shape, sf_layout="cublas_blocked")
    out = mm_mxfp(*inputs, sf_layout="cublas_blocked")
    assert torch.isfinite(out).all()
    for rows, cols in ((slice(0, 256), slice(0, 128)), (slice(-256, None), slice(-128, None))):
        reference = _reference_slice(inputs, scale_bytes, rows, cols)
        torch.testing.assert_close(out[rows, cols].float(), reference, rtol=0.03, atol=0.5)


def test_mm_mxfp_gfx950_compact_blocked_route():
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(1024, 36864, 1024, sf_layout="cublas_blocked")
    out = mm_mxfp(*inputs, sf_layout="cublas_blocked")
    _check_sample(out, inputs, scale_bytes)


@pytest.mark.parametrize(
    "shape",
    [
        (1024, 32768, 6144),
        (2048, 8192, 3072),
    ],
)
def test_mm_mxfp_gfx950_balanced_route(shape):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(*shape, sf_layout="cublas_blocked")
    out = mm_mxfp(*inputs, sf_layout="cublas_blocked")
    _check_sample(out, inputs, scale_bytes)


@pytest.mark.parametrize(
    "shape",
    [
        (85, 23040, 1792),
        (85, 22464, 1024),
        (128, 23040, 1792),
        (128, 22464, 1024),
        (85, 3584, 25600),
        (128, 3584, 25600),
        (85, 3072, 18048),
        (128, 3072, 18048),
        (128, 15360, 3584),
        (2048, 23040, 1792),
        (2048, 22464, 1024),
        (2048, 14976, 1024),
        (2048, 3584, 25600),
        (2048, 15360, 3584),
        (2048, 3072, 18048),
    ],
)
@pytest.mark.parametrize("sf_layout", ["natural", "cublas_blocked"])
def test_mm_mxfp_gfx950_production_scale_contracts(shape, sf_layout):
    from triton.tlx.ops import mm_mxfp

    inputs, scale_bytes = _inputs(*shape, sf_layout=sf_layout)
    out = mm_mxfp(*inputs, sf_layout=sf_layout)
    for cols in (slice(0, 128), slice(-128, None)):
        reference = _reference_slice(inputs, scale_bytes, slice(None), cols)
        torch.testing.assert_close(out[:, cols].float(), reference, rtol=0.03, atol=0.5)


@pytest.mark.parametrize("shape", [(16384, 1024, 1024), (16384, 1024, 4096)])
def test_mm_mxfp_gfx950_tall_blocked_route(shape):
    from triton.tlx.ops import mm_mxfp

    blocked, scale_bytes = _inputs(*shape, sf_layout="cublas_blocked")
    natural, _ = _inputs(*shape, sf_layout="natural")
    blocked_out = mm_mxfp(*blocked, sf_layout="cublas_blocked")
    _check_sample(blocked_out, blocked, scale_bytes)
    for rows in (slice(0, 256), slice(-256, None)):
        reference = _reference_slice(blocked, scale_bytes, rows, slice(-128, None))
        torch.testing.assert_close(blocked_out[rows, -128:].float(), reference, rtol=0.03, atol=0.5)
    assert torch.equal(blocked_out, mm_mxfp(*natural, sf_layout="natural"))


@pytest.mark.parametrize("shape", [(2048, 23040, 1792), (2048, 22464, 1024), (2048, 3072, 18048)])
def test_mm_mxfp_gfx950_natural_scales_take_blocked_route(shape):
    from triton.tlx.ops import mm_mxfp

    natural, scale_bytes = _inputs(*shape, sf_layout="natural")
    blocked, _ = _inputs(*shape, sf_layout="cublas_blocked")
    natural_out = mm_mxfp(*natural, sf_layout="natural")
    _check_sample(natural_out, natural, scale_bytes)
    assert torch.equal(natural_out, mm_mxfp(*blocked, sf_layout="cublas_blocked"))


def _pad_rows(tensor, multiple):
    rows = -tensor.shape[0] % multiple
    return torch.nn.functional.pad(tensor.view(torch.uint8), (0, 0, 0, rows)).view(tensor.dtype)


def _run_config(a, a_scale, b, b_scale, config, *, out=None, sf_layout="natural"):
    from triton.tlx.ops import mm_mxfp_launch

    if out is None:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device)
    for launch in mm_mxfp_launch(a, a_scale, b, b_scale, out=out, config=config, sf_layout=sf_layout):
        launch.kernel[launch.grid](*launch.args, **launch.kwargs)
    return out


def test_mm_mxfp_gfx950_launch_catalog_entries():
    from triton.tlx.ops._catalog import impl_for
    from triton.tlx.ops.kernels.mm_mxfp import gfx950

    for op in ("mm_mxfp_launch", "mm_mxfp_configs"):
        implementation, _ = impl_for(op, arch="gfx950")
        assert implementation is getattr(gfx950, op)


@pytest.mark.parametrize("n, k", [(768, 1536), (416, 640)])
def test_mm_mxfp_gfx950_launch_runs_every_config_at_any_padded_m(n, k):
    from triton.tlx.ops import mm_mxfp_configs

    configs = list(mm_mxfp_configs(300, n, k))
    kernels = {config.name.partition(":")[0] for config in configs}
    # N=416 is not a multiple of 128, which leaves only the row-masked kernels.
    expected = {"generic", "m_masked", "skinny", "interwave", "short_m"} if n == 768 else {"m_masked", "short_m"}
    assert kernels == expected
    for kernel in ("generic", "skinny", "interwave"):
        first = next((config for config in configs if config.name.startswith(kernel)), None)
        if first is not None:
            configs += mm_mxfp_configs(300, n, k, around=first.name)[1:]
    for config in configs:
        for m in (300, 77):
            inputs, scale_bytes = _inputs(m, n, k, sf_layout="natural")
            a, a_scale, b, b_scale = inputs
            out = _run_config(_pad_rows(a, config.row_multiple), _pad_rows(a_scale, config.row_multiple), b, b_scale,
                              config.name)
            assert out.shape == (m + (-m % config.row_multiple), n)
            reference = _reference_slice(inputs, scale_bytes, slice(None), slice(None))
            torch.testing.assert_close(out[:m].float(), reference, rtol=0.03, atol=0.5, msg=config.name)


@pytest.mark.parametrize(
    "shape, config",
    [
        ((1024, 3072, 15360), "skinny:split_k=2:group_m=4:waves=0"),
        ((2048, 3072, 15360), "skinny:split_k=1:group_m=4:waves=0"),
        ((1024, 36864, 1024), "interwave:split_k=1:group_m=4:xcd=1:waves=1"),
        ((2048, 36864, 1024), "interwave:split_k=1:group_m=4:xcd=1:waves=0"),
    ],
)
def test_mm_mxfp_gfx950_launch_matches_op_on_model_linears(shape, config):
    from triton.tlx.ops import mm_mxfp

    # Compare natural-scale MODEL_LINEAR_SHAPES through the two independent launch paths.
    inputs, _ = _inputs(*shape, sf_layout="natural")
    expected = mm_mxfp(*inputs)
    out = torch.full_like(expected, float("nan"))
    actual = _run_config(*inputs, config, out=out)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_mm_mxfp_gfx950_launch_keeps_m_symbolic_under_compile():
    from torch._higher_order_ops import triton_kernel_wrap
    from torch.library import triton_op, wrap_triton
    from triton.tlx.ops import mm_mxfp_launch

    # Inductor's mutation analysis does not know the AMD buffer ops; without their registration it drops the writes
    # to `out`, and the short_m config returns an unwritten output. Drop any earlier registration, so the compile
    # relies on the one mm_mxfp_launch makes.
    for name in ("amdg.buffer_load", "amdg.buffer_store", "amdg.buffer_load_to_local",
                 "ttg.async_copy_global_to_local"):
        triton_kernel_wrap.unregister_kernel_access_op(name)

    # Inductor compiles the kernels a triton_op launches through wrap_triton into the graph.
    @triton_op("tlx_ops_test::mm_mxfp_launch", mutates_args=())
    def gemm(a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor,
             config: str) -> torch.Tensor:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device)
        for launch in mm_mxfp_launch(a, a_scale, b, b_scale, out=out, config=config):
            wrap_triton(launch.kernel)[launch.grid](*launch.args, **launch.kwargs)
        return out

    # A cached compile of a triton_op is keyed on the op, not on the kernels it launches or their memory effects.
    with torch._inductor.config.patch(force_disable_caches=True):
        for config in ("skinny:split_k=2:group_m=4:waves=0", "short_m:split_k=1:block_m=64"):
            torch._dynamo.reset()
            compiled = torch.compile(gemm, fullgraph=True, dynamic=True)
            for index, m in enumerate((256, 640)):
                inputs, _ = _inputs(m, 768, 1536, sf_layout="natural")
                # A specialized M would recompile for the second row count.
                with torch.compiler.set_stance("fail_on_recompile" if index else "default"):
                    out = compiled(*inputs, config)
                torch.testing.assert_close(out, _run_config(*inputs, config))


def test_mm_mxfp_gfx950_launch_raises_while_tracing_without_kernel_access_registration(monkeypatch):
    from torch._higher_order_ops import triton_kernel_wrap
    from torch._subclasses.fake_tensor import FakeTensorMode
    from triton.tlx.ops import UnsupportedOp, mm_mxfp_launch

    # Under a torch without the registration API, a traced call would compile to a graph that drops the writes.
    monkeypatch.delattr(triton_kernel_wrap, "register_kernel_access_op")
    with FakeTensorMode():
        a = torch.empty((256, 1536), dtype=torch.float8_e4m3fn, device="cuda")
        a_scale = torch.empty((256, 48), dtype=torch.float8_e8m0fnu, device="cuda")
        b = torch.empty((768, 1536), dtype=torch.float8_e4m3fn, device="cuda")
        b_scale = torch.empty((768, 48), dtype=torch.float8_e8m0fnu, device="cuda")
        out = torch.empty((256, 768), dtype=torch.bfloat16, device="cuda")
        with pytest.raises(UnsupportedOp, match="register_kernel_access_op"):
            mm_mxfp_launch(a, a_scale, b, b_scale, out=out, config="short_m:split_k=1:block_m=64")


def test_mm_mxfp_gfx950_launch_runs_eagerly_without_kernel_access_registration(monkeypatch):
    from torch._higher_order_ops import triton_kernel_wrap

    # Inductor never analyzes an eager call, so it does not need the registration API.
    monkeypatch.delattr(triton_kernel_wrap, "register_kernel_access_op")
    inputs, scale_bytes = _inputs(256, 768, 1536, sf_layout="natural")
    out = _run_config(*inputs, "short_m:split_k=1:block_m=64")
    reference = _reference_slice(inputs, scale_bytes, slice(None), slice(None))
    torch.testing.assert_close(out.float(), reference, rtol=0.03, atol=0.5)


def test_mm_mxfp_gfx950_launch_rejects_invalid_requests():
    from triton.tlx.ops import InvalidInput, mm_mxfp_configs

    inputs, _ = _inputs(256, 768, 1536, sf_layout="natural")
    a, a_scale, b, b_scale = inputs
    misaligned = torch.empty(a.numel() + 8, dtype=a.dtype, device=a.device)[8:].view(a.shape)
    misaligned.copy_(a)
    cases = [
        ("no config kernel", inputs, "tiled"),
        ("cannot parse", inputs, "skinny:split_k=two"),
        ("cannot parse", inputs, "skinny:tile=128"),
        ("slices of at least two tiles", inputs, "skinny:split_k=7"),
        ("every K slice", inputs, "short_m:split_k=8:block_m=64"),
        ("multiple of 256", (a[:128], a_scale[:128], b, b_scale), "interwave"),
        ("multiple of 128", _inputs(300, 768, 1536, sf_layout="natural")[0], "skinny"),
        ("divisible by 256", _inputs(256, 640, 1536, sf_layout="natural")[0], "interwave"),
        ("16-byte aligned", (misaligned, a_scale, b, b_scale), "interwave"),
    ]
    for message, operands, name in cases:
        with pytest.raises(InvalidInput, match=message):
            _run_config(*operands, name)
    with pytest.raises(InvalidInput, match="BF16"):
        _run_config(*inputs, "skinny", out=torch.empty((256, 768), dtype=torch.float16, device="cuda"))
    with pytest.raises(InvalidInput, match="natural scales"):
        _run_config(*_inputs(256, 768, 1536, sf_layout="cublas_blocked")[0], "skinny", sf_layout="cublas_blocked")
    with pytest.raises(InvalidInput, match="divisible by 128"):
        mm_mxfp_configs(256, 768, 1000)
    assert mm_mxfp_configs(256, 768, 1536, around="skinny")[0].name == "skinny:split_k=1:group_m=4:waves=0"


def test_mm_mxfp_gfx950_launch_bounds_a_symbolic_m():
    from torch._dynamo.source import ConstantSource
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv
    from triton.tlx.ops import InvalidInput, mm_mxfp_launch

    # Pads M to 128 rows and, with split-K, needs 4 * M * 768 below 2**31, so M below 699051.
    config = "skinny:split_k=2:group_m=4:waves=0"

    def launch(m, shape_env):
        rows = m
        if shape_env is not None:
            symbol = shape_env.create_symbol(m, source=ConstantSource("m"), dynamic_dim=DimDynamic.DYNAMIC)
            rows = shape_env.create_symintnode(symbol, hint=m)
        with FakeTensorMode(shape_env=shape_env):
            a = torch.empty((rows, 1536), dtype=torch.float8_e4m3fn, device="cuda")
            a_scale = torch.empty((rows, 48), dtype=torch.float8_e8m0fnu, device="cuda")
            b = torch.empty((768, 1536), dtype=torch.float8_e4m3fn, device="cuda")
            b_scale = torch.empty((768, 48), dtype=torch.float8_e8m0fnu, device="cuda")
            out = torch.empty((rows, 768), dtype=torch.bfloat16, device="cuda")
            mm_mxfp_launch(a, a_scale, b, b_scale, out=out, config=config)
        return rows

    # The guards accept another padded M, so M stays symbolic, and reject the others.
    shape_env = ShapeEnv()
    guards = shape_env.produce_guards_expression([launch(256, shape_env)])
    assert [shape_env.evaluate_guards_expression(guards, [m]) for m in (640, 300, 2**21)] == [True, False, False]
    # A symbolic M traced with a value outside the bounds, or a concrete one, raises.
    for m, message in ((300, "multiple of 128"), (2**21, r"below 2\*\*31")):
        for shape_env in (ShapeEnv(), None):
            with pytest.raises(InvalidInput, match=message):
                launch(m, shape_env)


@pytest.mark.parametrize("config, max_m", [
    ("interwave:split_k=2:group_m=4:xcd=0:waves=0", 14336),
    ("short_m:split_k=2:block_m=128", 14563),
])
def test_mm_mxfp_gfx950_launch_bounds_the_split_k_workspace(config, max_m):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from triton.tlx.ops import InvalidInput, mm_mxfp_launch

    # These kernels write each split's FP32 partial with buffer stores, whose byte offsets must stay below
    # INT_MAX - 1, so 4 * M * 36864 must be below 2**31: M below 14564, rounded down to the config's row multiple.
    def launch(m):
        with FakeTensorMode():
            a = torch.empty((m, 512), dtype=torch.float8_e4m3fn, device="cuda")
            a_scale = torch.empty((m, 16), dtype=torch.float8_e8m0fnu, device="cuda")
            b = torch.empty((36864, 512), dtype=torch.float8_e4m3fn, device="cuda")
            b_scale = torch.empty((36864, 16), dtype=torch.float8_e8m0fnu, device="cuda")
            out = torch.empty((m, 36864), dtype=torch.bfloat16, device="cuda")
            return mm_mxfp_launch(a, a_scale, b, b_scale, out=out, config=config)

    assert len(launch(max_m)) == 2
    with pytest.raises(InvalidInput, match=r"below 2\*\*31"):
        launch(16384)


@pytest.mark.parametrize("m,n,k,config,repeat_a,repeat_b", [
    (384, 25088, 5888, "cadence160", 3, 5),
    (256, 14336, 5120, "cadence224", 2, 7),
])
def test_mm_mxfp_gfx950_launch_preshuffled(m, n, k, config, repeat_a, repeat_b):
    from triton.tlx.ops import InvalidInput
    from triton.tlx.ops.kernels.mm_mxfp.gfx950 import wukong_mxfp8_launch

    def run(a, sa, b, sb, sf_layout="natural"):
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        for launch in wukong_mxfp8_launch(a, sa, b, sb, out=out, config=config, sf_layout=sf_layout):
            launch.kernel[launch.grid](*launch.args, **launch.kwargs)
        return out

    inputs, scale_bytes = _inputs(m, n, k, sf_layout="natural")
    a, sa, b, sb = inputs

    def pack(scale, repeat):
        rows, groups = scale.shape
        width = repeat * 32
        padded = torch.nn.functional.pad(scale.view(torch.uint8), (0, 0, 0, -rows % width)).view(-1, width, groups)
        padded = torch.nn.functional.pad(padded, (0, 0, 0, -width % 64))
        return padded.view(-1, 2, 32, groups // 4, 2, 2).permute(0, 3, 5, 2, 4, 1).contiguous().view(scale.dtype)

    pa, pb = pack(sa, repeat_a), pack(sb, repeat_b)
    expected = run(*inputs)
    actual = run(a, pa, b, pb, sf_layout="mfma_preshuffled")
    assert torch.equal(actual, expected)
    reference = _reference_slice(inputs, scale_bytes, slice(-128, None), slice(-128, None))
    torch.testing.assert_close(actual[-128:, -128:].float(), reference, rtol=0.03, atol=0.5)
    for bad_a, bad_b in [(pa[:-1], pb), (pa, pb[:-1])]:
        with pytest.raises(InvalidInput, match="Invalid packed scales"):
            run(a, bad_a, b, bad_b, sf_layout="mfma_preshuffled")
