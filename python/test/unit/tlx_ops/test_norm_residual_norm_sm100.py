"""Public ``tlx.ops.norm_residual_norm`` coverage for sm100."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F

from triton._internal_testing import is_blackwell
from triton.tlx import ops
from triton.tlx.ops import InvalidInput, UnsupportedBackward, UnsupportedOp
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.fused.norm_residual_norm import sm100 as impl
from triton.tlx.ops.kernels.fused.norm_residual_norm._shapes import (CORRECTNESS_SHAPES, NormResidualNormShape, inputs,
                                                                     label, reference)

requires_sm100 = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")
KERNELS = ("early", "late", "persistent", "cluster")


def _check(got, kw):
    out, new_stream = got
    ref_out, ref_stream = reference(**kw)
    # The branch norm rounds to BF16 before the add: a different reduction order can move it by one BF16 ulp,
    # which moves the stream by beta times that ulp.
    torch.testing.assert_close(new_stream, ref_stream, atol=4e-2, rtol=1e-5)
    assert ((new_stream - ref_stream).abs() > 1e-5 * ref_stream.abs() + 1e-6).float().mean() < 1e-3
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2e-2, rtol=1e-2)
    assert (out != ref_out).float().mean() < 1e-3


def _router_reference(kw):
    """The FP32 pre-norm output of the unfused sequence, before its rounding to BF16."""
    _, new_stream = reference(**kw)
    q = new_stream.to(torch.bfloat16).float() if kw["pre_norm_bf16"] else new_stream
    r = F.rms_norm(q, (q.shape[1], ), None, kw["pre_eps"])
    return r if kw["pre_weight"] is None else r * kw["pre_weight"].float()


def _check_router(router_out, out, kw):
    """``out`` is ``router_out`` rounded to BF16, and ``router_out`` is the unrounded FP32 value: a BF16-rounded copy
    would differ from the FP32 reference by up to 2**-9 relative at almost every element."""
    assert torch.equal(router_out.to(torch.bfloat16).view(torch.int16), out.view(torch.int16))
    ref = _router_reference(kw)
    # Where the BF16 branch norm lands on another ulp than the reference's, the stream moves slightly, and with
    # pre_norm_bf16 its rounding can move by one BF16 ulp.
    torch.testing.assert_close(router_out, ref, atol=1e-2, rtol=1e-5)
    assert ((router_out - ref).abs() > 1e-5 * ref.abs() + 1e-6).float().mean() < 1e-3


def _router_buffer(kw):
    return torch.full(kw["branch"].shape, float("nan"), device=kw["branch"].device)


def _force(monkeypatch, kind):
    monkeypatch.setattr(impl, "pick_kernel", lambda rows, H, num_sms: kind)


def _assert_bitwise(a, b):
    assert torch.equal(a[0].view(torch.int16), b[0].view(torch.int16))
    for x, y in zip(a[1:], b[1:]):
        assert torch.equal(x.view(torch.int32), y.view(torch.int32))


def _variant(kw, variant):
    if variant == "scalar_gate":
        kw.update(alpha=kw["alpha"][:1].clone(), beta=kw["beta"][:1].clone())
    elif variant == "no_gate":
        kw.update(alpha=None, beta=None)
    elif variant == "no_weights":
        kw.update(post_weight=None, pre_weight=None)
    elif variant == "no_gate_no_weights":
        kw.update(alpha=None, beta=None, post_weight=None, pre_weight=None)
    elif variant == "post_weight_not_input_scale":
        kw.update(post_norm_input_scale=False)
    return kw


def test_catalog_entries():
    specs = {spec.op: spec for spec in CATALOG if spec.arch == "sm100"}
    spec = specs["norm_residual_norm"]
    assert spec.dtypes == frozenset({"bfloat16"}) and not spec.supports_backward
    for H in (4096, 8192, 16384):
        assert spec.accepts(dict(H=H))
    # A row is H // 512 warps of two 8-element runs per thread, in one tl.arange.
    for H in (2048, 6144, 12288, 20480):
        assert not spec.accepts(dict(H=H))
    for shape in CORRECTNESS_SHAPES:
        assert spec.accepts(dict(H=shape.H)), label(shape)
    assert spec.supports_router_out
    others = [s for s in CATALOG if s.op == "norm_residual_norm" and s.arch != "sm100"]
    assert others and not any(s.supports_router_out for s in others)


def test_ops_are_exported():
    assert "norm_residual_norm" in ops.__all__


def test_kernel_choice_follows_sm_count_and_call_size():
    for sms in (132, 148, 152, 160):
        for rows in (1, sms, sms + 1, 2 * sms, 2 * sms + 1, 100 * sms):
            assert impl.pick_kernel(rows, 4096, sms) == "early"
        assert impl.pick_kernel(1, 16384, sms) == "early"
        assert impl.pick_kernel(sms, 16384, sms) == "early"
        assert impl.pick_kernel(1, 8192, sms) == "cluster"
        assert impl.pick_kernel(sms, 8192, sms) == "cluster"
        for H in (8192, 16384):
            assert impl.pick_kernel(sms + 1, H, sms) == "late"
            assert impl.pick_kernel(4 * sms, H, sms) == "late"
            assert impl.pick_kernel(4 * sms + 1, H, sms) == ("persistent" if H == 8192 else "late")
            assert impl.pick_kernel(12 * sms, H, sms) == ("persistent" if H == 8192 else "late")
            assert impl.pick_kernel(12 * sms + 1, H, sms) == "late"
            assert impl.pick_kernel(100 * sms, H, sms) == "late"


def test_cluster_config_fits_the_layout():
    """A cluster CTA holds a power-of-two chunk of at least 256 elements (8 per lane) in at most 4 warps."""
    for H in (4096, 8192, 16384):
        for rows in (1, 50, 100, 200):
            C, nwc = impl.cluster_config(rows, H, lambda C, nwc: 148)
            assert C in (4, 8) and 1 <= nwc <= 4
            assert H // C >= 256 * nwc and (H // C) % (256 * nwc) == 0


def test_cluster_size_follows_the_clusters_that_run_at_once():
    """Eight CTAs per row while one wave of 8-CTA clusters holds every row, then four."""
    asked = []

    def max_active(C, nwc):
        asked.append((C, nwc))
        return 148 if C == 8 else 184

    assert impl.cluster_config(1, 8192, max_active) == (8, 4)
    assert impl.cluster_config(148, 8192, max_active) == (8, 4)
    assert impl.cluster_config(149, 8192, max_active) == (4, 4)
    assert asked == [(8, 4)] * 3


@requires_sm100
def test_cluster_size_uses_the_device_cluster_occupancy(monkeypatch):
    """The launcher asks the driver how many 8-CTA clusters of the kernel it compiled run at once, and takes 8 CTAs
    up to that many rows."""
    launches = []
    monkeypatch.setattr(impl, "_cluster_kernel", _Spy(impl._cluster_kernel, launches, "cluster"))
    monkeypatch.setattr(impl, "_MAX_ACTIVE_CLUSTERS", {})
    kw = inputs(NormResidualNormShape(1, 8192, "attn"), seed=43)
    ops.norm_residual_norm(**kw)
    (key, n8), = impl._MAX_ACTIVE_CLUSTERS.items()
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    assert key[1:3] == (8, 4) and sms // 8 <= n8 <= 4 * sms
    for T, C in ((min(n8, sms), 8), (n8 + 1, 4)):
        if T > sms:
            continue
        kw = inputs(NormResidualNormShape(T, 8192, "attn"), seed=T)
        _check(ops.norm_residual_norm(**kw), kw)
        assert launches[-1][:2] == ("cluster", (T * C, )), T


class _Props:
    """Device properties with another SM count."""

    def __init__(self, real, sms):
        self._real, self.multi_processor_count = real, sms

    def __getattr__(self, name):
        return getattr(self._real, name)


class _Spy:
    """Records the grid and the constexpr flags of each launch of a Triton kernel, then launches it."""

    def __init__(self, kernel, launches, name):
        self.kernel, self.launches, self.name = kernel, launches, name

    def __getitem__(self, grid):

        def launch(*args, **kwargs):
            self.launches.append((self.name, grid, kwargs.get("EARLY")))
            return self.kernel[grid](*args, **kwargs)

        return launch

    def warmup(self, *args, **kwargs):
        return self.kernel.warmup(*args, **kwargs)


@requires_sm100
@pytest.mark.parametrize("sms", [100, 148, 160])
def test_launch_follows_patched_sm_count(monkeypatch, sms):
    real = torch.cuda.get_device_properties
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: _Props(real(device), sms))
    launches = []
    monkeypatch.setattr(impl, "_row_kernel", _Spy(impl._row_kernel, launches, "row"))
    monkeypatch.setattr(impl, "_persistent_kernel", _Spy(impl._persistent_kernel, launches, "persistent"))
    monkeypatch.setattr(impl, "_cluster_kernel", _Spy(impl._cluster_kernel, launches, "cluster"))
    # A device that runs sms // 2 clusters of 8 CTAs at once.
    monkeypatch.setattr(impl, "_max_active_clusters", lambda args, flags, C, nwc: sms // 2 if C == 8 else 4 * sms)
    expected = {
        1: ("cluster", (8, ), None),
        sms // 2: ("cluster", (8 * (sms // 2), ), None),
        sms // 2 + 1: ("cluster", (4 * (sms // 2 + 1), ), None),
        sms: ("cluster", (4 * sms, ), None),
        sms + 1: ("row", (sms + 1, ), False),
        4 * sms: ("row", (4 * sms, ), False),
        4 * sms + 1: ("persistent", (sms, ), None),
        12 * sms: ("persistent", (sms, ), None),
        12 * sms + 1: ("row", (12 * sms + 1, ), False),
    }
    for T, launch in expected.items():
        kw = inputs(NormResidualNormShape(T, 8192, "ffn"), seed=T)
        _check(ops.norm_residual_norm(**kw), kw)
        assert launches[-1] == launch, T
    kw = inputs(NormResidualNormShape(2 * sms + 1, 4096, "ffn"))
    _check(ops.norm_residual_norm(**kw), kw)
    assert launches[-1] == ("row", (2 * sms + 1, ), True)


@requires_sm100
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=label)
def test_matches_reference_registered_shapes(shape):
    kw = inputs(shape)
    _check(ops.norm_residual_norm(**kw), kw)


@requires_sm100
@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("T,H", [(1, 4096), (37, 8192), (300, 8192), (300, 16384)])
@pytest.mark.parametrize("boundary", ["attn", "ffn", "final"])
def test_each_kernel_matches_reference(monkeypatch, kind, T, H, boundary):
    if kind == "persistent" and H > 8192:
        pytest.skip("the persistent kernel holds the weights in registers up to H = 8192")
    _force(monkeypatch, kind)
    kw = inputs(NormResidualNormShape(T, H, boundary))
    _check(ops.norm_residual_norm(**kw), kw)


@requires_sm100
@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("boundary", ["attn", "ffn", "final"])
def test_eps_on_small_rows(monkeypatch, kind, boundary):
    # Mean squares close to each eps, and a different post and pre eps: dropping or swapping either one moves the
    # outputs far outside the tolerance.
    _force(monkeypatch, kind)
    kw = inputs(NormResidualNormShape(37, 8192, boundary), seed=4)
    kw.update(branch=(kw["branch"].float() * 1e-3).to(torch.bfloat16), stream=kw["stream"] * 1e-2, post_eps=2e-5,
              pre_eps=5e-2)
    got = ops.norm_residual_norm(**kw)
    _check(got, kw)
    for eps in (dict(post_eps=kw["pre_eps"], pre_eps=kw["post_eps"]), dict(post_eps=0.0), dict(pre_eps=0.0)):
        assert not torch.allclose(got[0].float(), reference(**{**kw, **eps})[0].float(), atol=2e-2, rtol=1e-2)


@requires_sm100
@pytest.mark.parametrize("kind", ["early", "late", "cluster"])
def test_64bit_row_offsets(monkeypatch, kind):
    _force(monkeypatch, kind)
    kw = inputs(NormResidualNormShape(300, 8192, "final"), seed=9)
    router = _router_buffer(kw)
    expected = (*ops.norm_residual_norm(**kw, router_out=router), router.clone())
    monkeypatch.setattr(impl, "INT32_OFFSETS", 0)
    router = _router_buffer(kw)
    got = (*ops.norm_residual_norm(**kw, router_out=router), router)
    _check(got[:2], kw)
    _assert_bitwise(got, expected)


@requires_sm100
@pytest.mark.parametrize("boundary", ["attn", "ffn", "final"])
@pytest.mark.parametrize("T,H", [(5, 8192), (300, 8192), (1000, 8192), (300, 4096), (301, 16384)])
@pytest.mark.parametrize("variant", ["full", "scalar_gate", "no_gate_no_weights"])
def test_all_kernels_are_bitwise_equal(monkeypatch, boundary, T, H, variant):
    kw = _variant(inputs(NormResidualNormShape(T, H, boundary), seed=3), variant)
    results = []
    for kind in KERNELS:
        if kind == "persistent" and H > 8192:
            continue
        _force(monkeypatch, kind)
        results.append(ops.norm_residual_norm(**kw))
    for other in results[1:]:
        _assert_bitwise(results[0], other)


@requires_sm100
@pytest.mark.parametrize("C", [2, 4, 8])
@pytest.mark.parametrize("T,H", [(1, 8192), (13, 8192), (3, 4096), (5, 16384)])
@pytest.mark.parametrize("boundary", ["attn", "ffn", "final"])
def test_cluster_sizes_are_bitwise_equal_to_one_cta(monkeypatch, C, T, H, boundary):
    """Every CTA count of the cluster kernel gives the bits of the one-CTA kernel: each CTA sums a contiguous chunk
    with the row's tree order, and the chunk sums are combined with the same tree."""
    kw = inputs(NormResidualNormShape(T, H, boundary), seed=21)
    _force(monkeypatch, "early")
    expected = ops.norm_residual_norm(**kw)
    _force(monkeypatch, "cluster")
    nwc = max(1, min(4, H // C // 256))
    monkeypatch.setattr(impl, "cluster_config", lambda rows, H, num_sms: (C, nwc))
    got = ops.norm_residual_norm(**kw)
    _check(got, kw)
    _assert_bitwise(got, expected)


@requires_sm100
@pytest.mark.parametrize("boundary", ["ffn", "final"])
def test_rows_do_not_depend_on_the_batch(boundary):
    """Slices that take the cluster (8 and 4 CTAs per row), late and persistent kernels match the full batch row for
    row."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    T = 16 * sms + 77
    assert impl.pick_kernel(T, 8192, sms) == "late"
    kw = inputs(NormResidualNormShape(T, 8192, boundary), seed=11)
    full = ops.norm_residual_norm(**kw)
    for start, stop in ((0, 1), (5, 5 + sms // 2), (9, 9 + sms), (100, 100 + sms + 3), (7, 7 + 3 * sms),
                        (3, 3 + 8 * sms), (0, T - 1), (1, T)):
        part = {k: v[start:stop] if k in ("stream", "branch") else v for k, v in kw.items()}
        got = ops.norm_residual_norm(**part)
        _assert_bitwise(got, (full[0][start:stop], full[1][start:stop]))


@requires_sm100
@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("T,H", [(1, 4096), (37, 8192), (300, 8192), (300, 16384)])
@pytest.mark.parametrize("boundary", ["attn", "ffn", "final"])
def test_router_out_is_the_unrounded_output(monkeypatch, kind, T, H, boundary):
    """``router_out`` holds the FP32 value ``out`` is rounded from; ``out`` and ``new_stream`` keep their bits."""
    if kind == "persistent" and H > 8192:
        pytest.skip("the persistent kernel holds the weights in registers up to H = 8192")
    _force(monkeypatch, kind)
    kw = inputs(NormResidualNormShape(T, H, boundary), seed=23)
    expected = ops.norm_residual_norm(**kw)
    router = _router_buffer(kw)
    got = ops.norm_residual_norm(**kw, router_out=router)
    _check(got, kw)
    _check_router(router, got[0], kw)
    _assert_bitwise(got, expected)


@requires_sm100
@pytest.mark.parametrize("T,H", [(5, 8192), (300, 8192), (1000, 8192), (300, 4096), (301, 16384)])
@pytest.mark.parametrize("variant", ["full", "scalar_gate", "no_gate_no_weights"])
def test_router_out_is_bitwise_equal_across_kernels(monkeypatch, T, H, variant):
    kw = _variant(inputs(NormResidualNormShape(T, H, "attn"), seed=29), variant)
    results = []
    for kind in KERNELS:
        if kind == "persistent" and H > 8192:
            continue
        _force(monkeypatch, kind)
        router = _router_buffer(kw)
        results.append((*ops.norm_residual_norm(**kw, router_out=router), router))
    for other in results[1:]:
        _assert_bitwise(results[0], other)


@requires_sm100
def test_router_out_rows_do_not_depend_on_the_batch():
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    T = 16 * sms + 77
    kw = inputs(NormResidualNormShape(T, 8192, "attn"), seed=31)
    router = _router_buffer(kw)
    full = (*ops.norm_residual_norm(**kw, router_out=router), router)
    for start, stop in ((0, 1), (5, 5 + sms // 2), (9, 9 + sms), (100, 100 + sms + 3), (7, 7 + 3 * sms),
                        (3, 3 + 8 * sms), (1, T)):
        part = {k: v[start:stop] if k in ("stream", "branch") else v for k, v in kw.items()}
        router = _router_buffer(part)
        got = (*ops.norm_residual_norm(**part, router_out=router), router)
        _assert_bitwise(got, tuple(t[start:stop] for t in full))


@requires_sm100
@pytest.mark.parametrize("kind", KERNELS)
def test_router_out_without_32_byte_alignment(monkeypatch, kind):
    _force(monkeypatch, kind)
    T, H = 40, 8192
    kw = inputs(NormResidualNormShape(T, H, "attn"), seed=37)
    router = _router_buffer(kw)
    expected = (*ops.norm_residual_norm(**kw, router_out=router), router)
    flat = torch.empty(T * H + 4, device="cuda")
    shifted = flat[4:].view(T, H)
    assert shifted.data_ptr() % 32 == 16
    _assert_bitwise((*ops.norm_residual_norm(**kw, router_out=shifted), shifted), expected)


@requires_sm100
def test_router_out_needs_an_implementation_that_supports_it(monkeypatch):
    """An arch entry without router_out support (gfx950) raises before launching anything."""
    kw = inputs(NormResidualNormShape(4, 8192, "attn"))
    real = ops.impl_for

    def impl_for(op, device=None):
        fn, spec = real(op, device=device)
        return (lambda *a, **k: pytest.fail("launched")), dataclasses.replace(spec, supports_router_out=False)

    monkeypatch.setattr(ops, "impl_for", impl_for)
    with pytest.raises(UnsupportedOp):
        ops.norm_residual_norm(**kw, router_out=_router_buffer(kw))


@requires_sm100
@pytest.mark.parametrize("kind", KERNELS)
@pytest.mark.parametrize("variant", ["no_gate", "scalar_gate", "no_weights", "post_weight_not_input_scale"])
def test_optional_features(monkeypatch, kind, variant):
    _force(monkeypatch, kind)
    kw = _variant(inputs(NormResidualNormShape(19, 8192, "ffn"), seed=5), variant)
    _check(ops.norm_residual_norm(**kw), kw)


@requires_sm100
@pytest.mark.parametrize("kind", KERNELS)
def test_fp32_tensors_without_32_byte_alignment(monkeypatch, kind):
    """FP32 bases 16 bytes past a 32-byte boundary take 128-bit accesses and give the same bits."""
    _force(monkeypatch, kind)
    T, H = 40, 8192
    kw = inputs(NormResidualNormShape(T, H, "final"), seed=13)
    expected = ops.norm_residual_norm(**kw)

    def shifted(t):
        flat = torch.empty(t.numel() + 4, device=t.device, dtype=t.dtype)
        view = flat[4:].view(t.shape)
        view.copy_(t)
        assert view.data_ptr() % 32 == 16
        return view

    unaligned = dict(kw, stream=shifted(kw["stream"]), alpha=shifted(kw["alpha"]), beta=shifted(kw["beta"]))
    new_stream = shifted(torch.empty(T, H, device="cuda"))
    got = ops.norm_residual_norm(**unaligned, new_stream=new_stream)
    assert got[1] is new_stream
    _assert_bitwise(got, expected)


@requires_sm100
@pytest.mark.parametrize("shift", ["branch", "stream"])
def test_rows_off_16_byte_boundaries_skip_the_bulk_copies(monkeypatch, shift):
    """A branch or stream base off a 16-byte boundary cannot be copied with cp.async.bulk: a call that would take the
    persistent kernel takes the late one, with the same bits."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    T, H = 4 * sms + 1, 8192
    kw = inputs(NormResidualNormShape(T, H, "ffn"), seed=17)
    expected = ops.norm_residual_norm(**kw)
    t = kw[shift]
    flat = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
    kw[shift] = flat[1:].view(t.shape)
    kw[shift].copy_(t)
    assert kw[shift].data_ptr() % 16
    launches = []
    monkeypatch.setattr(impl, "_row_kernel", _Spy(impl._row_kernel, launches, "row"))
    monkeypatch.setattr(impl, "_persistent_kernel", _Spy(impl._persistent_kernel, launches, "persistent"))
    _assert_bitwise(ops.norm_residual_norm(**kw), expected)
    assert launches == [("row", (T, ), False)]


@requires_sm100
def test_inputs_are_not_mutated_and_buffers_are_filled():
    kw = inputs(NormResidualNormShape(40, 8192, "final"), seed=7)
    before = {k: v.clone() for k, v in kw.items() if isinstance(v, torch.Tensor)}
    out = torch.full((40, 8192), float("nan"), device="cuda", dtype=torch.bfloat16)
    new_stream = torch.full((40, 8192), float("nan"), device="cuda")
    got = ops.norm_residual_norm(**kw, out=out, new_stream=new_stream)
    assert got[0] is out and got[1] is new_stream
    _check(got, kw)
    for k, v in before.items():
        assert torch.equal(kw[k], v), k


@requires_sm100
def test_empty_batch():
    kw = inputs(NormResidualNormShape(0, 8192, "attn"))
    out, new_stream = ops.norm_residual_norm(**kw)
    assert out.shape == (0, 8192) and new_stream.shape == (0, 8192)


@requires_sm100
@pytest.mark.parametrize("T", [9, 2000])
def test_graph_capture_replays_with_new_inputs(T):
    kw = inputs(NormResidualNormShape(T, 8192, "ffn"), seed=1)
    out = torch.empty(T, 8192, device="cuda", dtype=torch.bfloat16)
    new_stream = torch.empty(T, 8192, device="cuda")
    router = torch.empty(T, 8192, device="cuda")
    ops.norm_residual_norm(**kw, out=out, new_stream=new_stream, router_out=router)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.norm_residual_norm(**kw, out=out, new_stream=new_stream, router_out=router)
    fresh = inputs(NormResidualNormShape(T, 8192, "ffn"), seed=2)
    kw["stream"].copy_(fresh["stream"])
    kw["branch"].copy_(fresh["branch"])
    graph.replay()
    _check((out, new_stream), kw)
    _check_router(router, out, kw)


@requires_sm100
@pytest.mark.parametrize("T", [9, 2000])
def test_repeated_calls_on_a_side_stream(T):
    kw = inputs(NormResidualNormShape(T, 8192, "ffn"), seed=4)
    expected = ops.norm_residual_norm(**kw)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        results = [ops.norm_residual_norm(**kw) for _ in range(3)]
    torch.cuda.current_stream().wait_stream(side)
    for got in results:
        _assert_bitwise(got, expected)


@requires_sm100
@pytest.mark.parametrize("kind", ["cluster", "late", "persistent"])
def test_torch_compile_matches_eager(kind):
    """Under torch.compile the kernels must still get FP32 eps (Inductor passes Python floats to the kernels it
    launches as FP64). Today the launcher graph-breaks and runs eagerly; this keeps the bits equal if that changes."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    T = {"cluster": 5, "late": sms + 1, "persistent": 4 * sms + 1}[kind]
    assert impl.pick_kernel(T, 8192, sms) == kind
    kw = inputs(NormResidualNormShape(T, 8192, "final"), seed=41)
    router = _router_buffer(kw)
    expected = (*ops.norm_residual_norm(**kw, router_out=router), router.clone())
    torch._dynamo.reset()

    @torch.compile(dynamic=False)
    def fn(stream, branch, router_out):
        return ops.norm_residual_norm(**dict(kw, stream=stream, branch=branch), router_out=router_out)

    router = _router_buffer(kw)
    _assert_bitwise((*fn(kw["stream"], kw["branch"], router), router), expected)


@requires_sm100
def test_rejects_invalid_inputs():
    kw = inputs(NormResidualNormShape(4, 8192, "ffn"))
    call = ops.norm_residual_norm
    with pytest.raises(InvalidInput):
        call(**dict(kw, branch=kw["branch"].float()))
    with pytest.raises(InvalidInput):
        call(**dict(kw, stream=kw["stream"][:, :4096]))
    with pytest.raises(InvalidInput):
        call(**dict(kw, beta=None))
    with pytest.raises(InvalidInput):
        call(**dict(kw, pre_weight=kw["pre_weight"].float()))
    with pytest.raises(InvalidInput):
        call(**kw, new_stream=kw["stream"])
    with pytest.raises(InvalidInput):
        call(**kw, space="full")
    for H in (6144, 12288):
        with pytest.raises(InvalidInput):
            call(**inputs(NormResidualNormShape(4, H, "attn")))
    with pytest.raises(InvalidInput):
        call(**kw, router_out=torch.empty_like(kw["branch"]))
    with pytest.raises(InvalidInput):
        call(**kw, router_out=torch.empty(4, 4096, device="cuda"))
    with pytest.raises(InvalidInput):
        call(**kw, router_out=torch.empty(8192, 4, device="cuda").t())
    with pytest.raises(InvalidInput):
        call(**kw, router_out=kw["stream"])
    new_stream = torch.empty_like(kw["stream"])
    with pytest.raises(InvalidInput):
        call(**kw, new_stream=new_stream, router_out=new_stream)
    for name, like in (("out", kw["branch"]), ("new_stream", kw["stream"]), ("router_out", kw["stream"])):
        with pytest.raises(UnsupportedBackward):
            call(**kw, **{name: torch.empty_like(like, requires_grad=True)})
    with pytest.raises(UnsupportedBackward):
        call(**dict(kw, branch=kw["branch"].requires_grad_()))
