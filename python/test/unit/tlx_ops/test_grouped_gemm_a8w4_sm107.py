"""Numerical coverage for the Rubin (SM107) A8W4 grouped GEMM: MXFP8 activations times MXFP4 weights."""

from __future__ import annotations

import gc
import math

import pytest
import torch
from triton._internal_testing import is_cuda, is_rubin
from triton.backends.nvidia.compiler import get_ptxas, ptx_get_version

# The kernel targets Rubin but runs on any SM10x device, so CI covers it on B200.
requires_sm10x = pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] != 10,
                                    reason="Requires an SM10x device")
requires_rubin = pytest.mark.skipif(not is_rubin(), reason="Requires Rubin (SM107)")
requires_ptx95 = pytest.mark.skipif(is_rubin() and ptx_get_version(get_ptxas(107).version) < 95,
                                    reason="Need a PTX 9.5 ptxas for %locality_domain_id")

_FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _patterned_e4m3(shape, *, salt, device):
    values = torch.arange(math.prod(shape), device=device, dtype=torch.int64)
    values = (((values * (salt * 2 + 1)) % 17) - 8).to(torch.float32) / 4
    return values.reshape(shape).to(torch.float8_e4m3fn)


def _patterned_e2m1_packed(shape, *, salt, device):
    """``shape`` is the logical [..., K]; returns [..., K // 2] uint8, low nibble first."""
    values = torch.arange(math.prod(shape) // 2, device=device, dtype=torch.int64)
    return ((values * (salt * 2 + 1) + values // 7) % 256).to(torch.uint8).reshape(*shape[:-1], shape[-1] // 2)


def _patterned_e8m0(shape, *, salt, device):
    values = torch.arange(math.prod(shape), device=device, dtype=torch.int64)
    return (124 + (values * 3 + salt) % 5).to(torch.uint8).reshape(shape).view(torch.float8_e8m0fnu)


def _scale_to_float(scale):
    return torch.exp2(scale.view(torch.uint8).to(torch.float32) - 127).repeat_interleave(32, dim=-1)


def _dequantize_e2m1(packed, scale):
    table = torch.tensor(_FP4_E2M1, device=packed.device)
    nibbles = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)
    return table[nibbles.long()] * _scale_to_float(scale)


def _make_inputs(split_sizes, *, n, k, device="cuda"):
    gm, groups = sum(split_sizes), len(split_sizes)
    x = _patterned_e4m3((gm, k), salt=1, device=device)
    x_scale = _patterned_e8m0((gm, k // 32), salt=1, device=device)
    w = _patterned_e2m1_packed((groups, n, k), salt=2, device=device)
    w_scale = _patterned_e8m0((groups, n, k // 32), salt=2, device=device)
    x_dequantized = x.to(torch.float32) * _scale_to_float(x_scale)
    reference, row = [], 0
    for group, rows in enumerate(split_sizes):
        reference.append(x_dequantized[row:row + rows] @ _dequantize_e2m1(w[group], w_scale[group]).T)
        row += rows
    splits = torch.tensor(split_sizes, device=device, dtype=torch.int32)
    return (x, x_scale, w, w_scale, splits), torch.cat(reference)


def _assert_correct(actual, reference):
    assert actual.shape == reference.shape and actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), reference, atol=1.0, rtol=2e-2)


@requires_sm10x
@pytest.mark.parametrize(
    ("split_sizes", "n", "k", "num_sms", "config"),
    [((128, 128), 512, 512, None, "1cta"),  # too few tiles to fill the clusters
     ((256, 384), 1024, 2048, 2, "2cta"),  # one cluster walks every tile
     ((512, 256, 768), 2304, 1408, 8, "2cta_short_k"),  # 2-CTA below Blackwell's N and K thresholds
     ((256, 512, 256), 768, 8192, 4, "2cta_long_k"),  # dynamic cluster tiles over a long K
     ((128, 256), 768, 512, 3, "1cta"),  # an odd SM count cannot form clusters
     ((128, 128), 512, 512, 2, "swap"),  # 128-row groups swap A and B
     ((128, 128, 128), 640, 1024, 4, "swap"),  # a partial weight tile per group
     ((128, 256), 2304, 1408, 6, "swap"),  # average under 256 rows, one 256-row group
     ((256, 0, 384), 1024, 1024, 4, "swap"),  # an empty group between two others
     ],
)
def test_grouped_gemm_a8w4_matches_dequantized_reference(split_sizes, n, k, num_sms, config):
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107

    inputs, reference = _make_inputs(split_sizes, n=n, k=k)
    launch_sms = num_sms or torch.cuda.get_device_properties(0).multi_processor_count
    expected = {
        "1cta": sm107._CONFIG_SPEC, "2cta": sm107._CONFIG_2CTA_SPEC, "2cta_short_k": sm107._CONFIG_2CTA_SHORT_K_SPEC,
        "2cta_long_k": sm107._CONFIG_2CTA_LONG_K_SPEC, "swap": sm107._CONFIG_2CTA_SWAP_SPEC
    }
    packed_fp4 = is_rubin()
    assert sm107._select_config(gm=sum(split_sizes), g=len(split_sizes), n=n, k=k, launch_sms=launch_sms,
                                packed_fp4=packed_fp4) is sm107._device_config(expected[config], packed_fp4)
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs, num_sms=num_sms), reference)


@requires_rubin
@requires_ptx95
@pytest.mark.parametrize(
    ("split_sizes", "n", "k", "num_sms"),
    [((256, 512, 256, 512), 768, 1024, 4),  # few clusters: domains rarely get equal shares
     ((256, 512, 256, 512), 768, 1024, 8), ((256, 512, 256, 512), 768, 1024, 12),
     ((128, 128, 128, 128), 640, 1024, 4),  # swapped tiles
     ((256, 512, 256, 512), 768, 8192, 4),  # dynamic long-K claims
     ((768, 512, 256, 0), 768, 1024, 8),  # skewed: most tiles on domain 0
     ((256, 256, 0, 0), 640, 1024, 4),  # swapped, domain 1's groups empty
     ((256, 512, 256, 512), 768, 8192, 6),  # dynamic claims with an odd cluster count
     ],
)
def test_grouped_gemm_a8w4_locality_covers_every_tile(split_sizes, n, k, num_sms):
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107

    inputs, reference = _make_inputs(split_sizes, n=n, k=k)
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs, num_sms=num_sms, locality=True), reference)


@requires_rubin
def test_grouped_gemm_a8w4_locality_needs_ptx95(monkeypatch):
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107

    sm107._check_locality_ptxas.cache_clear()
    monkeypatch.setattr(sm107, "ptx_get_version", lambda version: 90)
    inputs, _ = _make_inputs((256, 512, 256, 512), n=768, k=1024)
    with pytest.raises(ValueError, match="PTX 9.5"):
        sm107.grouped_gemm_a8w4(*inputs, num_sms=8, locality=True)
    sm107._check_locality_ptxas.cache_clear()


@requires_sm10x
def test_grouped_gemm_a8w4_weight_scale_cache():
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107

    inputs, reference = _make_inputs((256, 256), n=512, k=512)
    x, x_scale, w, w_scale, splits = inputs
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference)
    assert id(w_scale) in sm107._W_SCALE_CACHE
    # A cache hit with new activations swizzles only the activation scales.
    x2 = _patterned_e4m3(tuple(x.shape), salt=3, device=x.device)
    expected = (x2.to(torch.float32) * _scale_to_float(x_scale)).reshape(2, 256, 512)
    expected = torch.cat([expected[g] @ _dequantize_e2m1(w[g], w_scale[g]).T for g in range(2)])
    _assert_correct(sm107.grouped_gemm_a8w4(x2, x_scale, w, w_scale, splits), expected)
    # A hit on another stream reads the swizzle made on the default stream.
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        out = sm107.grouped_gemm_a8w4(*inputs)
    side.synchronize()
    _assert_correct(out, reference)
    # An in-place update of the weight scales invalidates the cached swizzle.
    w_scale.view(torch.uint8).add_(1)
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference * 2)
    # A write through .data does not bump the version; clearing the cache picks it up.
    w_scale.data.view(torch.uint8).add_(1)
    sm107.clear_weight_scale_cache()
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference * 4)
    key = id(w_scale)
    del inputs, w_scale
    gc.collect()
    assert key not in sm107._W_SCALE_CACHE


@requires_sm10x
def test_grouped_gemm_a8w4_weight_scale_cache_inference_tensors():
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107

    with torch.inference_mode():
        inputs, reference = _make_inputs((256, 128), n=512, k=512)
    w_scale = inputs[3]
    assert w_scale.is_inference()
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference)
    assert id(w_scale) in sm107._W_SCALE_CACHE
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference)
    # Inference tensors have no version counter: refits clear the cache.
    with torch.inference_mode():
        w_scale.view(torch.uint8).add_(1)
    sm107.clear_weight_scale_cache()
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference * 2)


@requires_sm10x
@pytest.mark.parametrize("warm_up", [True, False])
def test_grouped_gemm_a8w4_cuda_graph(warm_up, monkeypatch):
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107

    sm107.clear_weight_scale_cache()
    inputs, reference = _make_inputs((256, 128, 128), n=640, k=1024)
    # The eager call compiles the kernels and caches the weight-scale swizzle.
    _assert_correct(sm107.grouped_gemm_a8w4(*inputs), reference)
    torch.cuda.synchronize()
    x, x_scale, w, w_scale, splits = inputs
    if warm_up:
        # The capture reuses the cached swizzle instead of swizzling again.
        monkeypatch.setattr(sm107, "_swizzle_w_scale", None)
    else:
        # A weight-scale tensor never seen eagerly: the capture records its swizzle.
        w_scale = w_scale.clone()
        inputs = (x, x_scale, w, w_scale, splits)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sm107.grouped_gemm_a8w4(*inputs)
    graph.replay()
    _assert_correct(out, reference)
    # New activations copied into the captured inputs are picked up on replay.
    x.copy_(_patterned_e4m3(tuple(x.shape), salt=3, device=x.device))
    graph.replay()
    expected, row = [], 0
    for group, rows in enumerate((256, 128, 128)):
        dequantized = x[row:row + rows].to(torch.float32) * _scale_to_float(x_scale[row:row + rows])
        expected.append(dequantized @ _dequantize_e2m1(w[group], w_scale[group]).T)
        row += rows
    _assert_correct(out, torch.cat(expected))


@requires_sm10x
@pytest.mark.parametrize(("gm", "k", "pad"), [(128, 128, 0), (384, 1408, 0), (2048, 4096, 0), (1024, 12288, 0),
                                              (65536, 4096, 0), (384, 1408, 1)])
def test_grouped_gemm_a8w4_activation_scale_swizzle(gm, k, pad):
    from triton.tlx.ops.kernels.grouped_gemm_mxfp import sm107
    from triton.tlx.ops.kernels.grouped_gemm_mxfp._scales import _swizzle_scale_to_5d

    # pad=1 gives rows a stride that is not a multiple of 4 bytes.
    scale = _patterned_e8m0((gm, k // 32 + pad), salt=5, device="cuda")[:, :k // 32]
    expected = _swizzle_scale_to_5d(scale, batch=1, rows=gm, outer_chunks=gm // 128, k_groups=k // 32,
                                    k_chunks=k // 128)
    assert torch.equal(sm107._swizzle_x_scale(scale, gm, k), expected)
