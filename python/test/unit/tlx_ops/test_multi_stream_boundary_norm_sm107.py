"""``tlx.ops.multi_stream_boundary_norm`` on Rubin (sm107) against the FP64 reference."""

import pytest
import torch

from triton._internal_testing import is_rubin
from triton.tlx.ops import InvalidInput, multi_stream_boundary_norm
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.fused.multi_stream_norm import sm107
from triton.tlx.ops.kernels.fused.multi_stream_norm._shapes import (CORRECTNESS_SHAPES, MultiStreamNormShape, inputs,
                                                                    label, reference)

requires_rubin = pytest.mark.skipif(not is_rubin(), reason="Requires Rubin (SM107)")


def _check(got, ref):
    """FP32 outputs within 1e-5 (FP32 sums in another order, the approximate rsqrt); the BF16 output within two of its
    rounding steps, plus 1e-5 for pool values near zero, where the FP32 sum of the streams cancels."""
    for g, r, name in zip(got[:2], ref[:2], ("new_streams", "out_a")):
        assert g.dtype == r.dtype and g.shape == r.shape, name
        torch.testing.assert_close(g, r, rtol=1e-5, atol=1e-5, msg=name)
    assert got[2].dtype == torch.bfloat16 and got[2].shape == ref[2].shape
    torch.testing.assert_close(got[2].float(), ref[2].float(), rtol=2.0**-7, atol=1e-5, msg="out_b")


def test_catalog_entry():
    spec, = [spec for spec in CATALOG if spec.op == "multi_stream_boundary_norm"]
    assert spec.arch == "sm107" and spec.dtypes == frozenset({"bfloat16"})
    assert spec.accepts({"S": 4, "D": 8192}) and not spec.accepts({"S": 9, "D": 8192})


def test_clusters():
    for D in (8, 1000, 2048, 4096, 7168, 8192, 16384):
        c, bn = sm107._clusters(D)
        assert 1 <= c <= 8 and bn & (bn - 1) == 0 and triton_cdiv(D, bn) == c


def triton_cdiv(a, b):
    return -(-a // b)


@requires_rubin
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=label)
def test_shapes(shape):
    args = inputs(shape)
    _check(multi_stream_boundary_norm(**args), reference(**args))


@requires_rubin
@pytest.mark.parametrize("S", [1, 3, 8])
@pytest.mark.parametrize("D", [1000, 4096, 16384])
def test_stream_counts_and_widths(S, D):
    args = inputs(MultiStreamNormShape(17, S, D), seed=S + D)
    _check(multi_stream_boundary_norm(**args), reference(**args))


@requires_rubin
@pytest.mark.parametrize("plan", sorted({plan[1:] for plan in sm107.RING_PLANS}))
@pytest.mark.parametrize("T", [17, 100, 999])
def test_persistent_rows(T, plan, monkeypatch):
    """Rows the persistent clusters share unevenly, on each plan, at an 11k-wide hidden."""
    monkeypatch.setattr(sm107, "RING_PLANS", ((None, ) + plan, ))
    args = inputs(MultiStreamNormShape(T, 4, 11264), seed=T)
    fits = sm107._ring_fits(args["streams"], args["branch"], args["write_gain"], args["pool_weight"], args["gain_a"],
                            args["gain_b"], args["streams"], torch.empty(T, 11264, device="cuda"),
                            torch.empty(T, 11264, device="cuda", dtype=torch.bfloat16), T, 11264, 4)
    assert sm107._ring_plan(fits, T)[:2] == plan
    _check(multi_stream_boundary_norm(**args), reference(**args))


@requires_rubin
def test_in_place_streams():
    args = inputs(MultiStreamNormShape(64, 4, 8192))
    ref = reference(**args)
    streams = args["streams"].clone()
    out = (streams, torch.empty(64, 8192, device="cuda"), torch.empty(64, 8192, device="cuda", dtype=torch.bfloat16))
    got = multi_stream_boundary_norm(**dict(args, streams=streams), out=out)
    assert got[0].data_ptr() == streams.data_ptr()
    _check(got, ref)


@requires_rubin
def test_tiny_pool_uses_the_eps_floor():
    args = inputs(MultiStreamNormShape(4, 4, 2048))
    args["streams"].zero_()
    args["branch"].zero_()
    got = multi_stream_boundary_norm(**args)
    assert torch.isfinite(got[1]).all() and (got[1] == 0).all()


@requires_rubin
def test_graph_capture():
    shape = MultiStreamNormShape(32, 4, 8192)
    args = inputs(shape)
    multi_stream_boundary_norm(**args)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = multi_stream_boundary_norm(**args)
    fresh = inputs(shape, seed=9)
    args["streams"].copy_(fresh["streams"])
    args["branch"].copy_(fresh["branch"])
    graph.replay()
    _check(got, reference(**args))


@requires_rubin
def test_invalid_inputs():
    args = inputs(MultiStreamNormShape(4, 4, 2048))
    for bad in (dict(branch=args["branch"].float()), dict(streams=args["streams"][:, :4096]),
                dict(write_gain=args["write_gain"][:, :1024]), dict(pool_weight=args["pool_weight"].t()),
                dict(gain_a=args["gain_a"].half()), dict(pool_scale="2")):
        with pytest.raises(InvalidInput):
            multi_stream_boundary_norm(**dict(args, **bad))
