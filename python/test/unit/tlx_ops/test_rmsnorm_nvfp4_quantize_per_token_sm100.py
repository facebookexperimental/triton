"""`rmsnorm_nvfp4_quantize(..., per_token=True)`: RMSNorm + per-token NVFP4 quantization (`norm._fp4_per_token`)."""

import pytest
import torch

import triton
import triton.language as tl
from triton._internal_testing import is_blackwell
from triton.tlx.ops import InvalidInput, UnsupportedBackward, layernorm_nvfp4_quantize, rmsnorm_nvfp4_quantize
from triton.tlx.ops._catalog import spec_for
from triton.tlx.ops.kernels.norm import _fp4_per_token as impl

requires_sm100 = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")
H = 4096
EPS = 1e-5


def _inputs(T, seed=0, scale=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(T, H, device="cuda", generator=g) * scale).to(torch.bfloat16)
    w = (1 + 0.5 * torch.randn(H, device="cuda", generator=g)).to(torch.bfloat16)
    return x, w


def _reference(x, w):
    """IEEE version of the recipe: the kernel's rcp.approx can put a value on the other side of a rounding boundary,
    so codes may differ by one step."""
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS) * w.float()).to(torch.bfloat16).float()
    amax = normed.abs().amax(-1)
    pts = torch.where(amax != 0, amax * impl.PER_TOKEN_SCALE_INV, 0.0)
    enc = torch.where(amax != 0, 1.0 / pts, torch.finfo(torch.float32).max)
    blocks = normed.view(x.shape[0], H // 16, 16)
    sf = (enc[:, None] * (blocks.abs().amax(-1) * (1.0 / 6.0))).clamp(max=448.0).to(torch.float8_e4m3fn)
    out_scale = torch.where(sf.float() == 0, 0.0, 1.0 / (sf.float() / enc[:, None]))
    return blocks * out_scale[..., None], sf, pts


def _codes(fp4):
    """Signed E2M1 magnitude indices (0..7) of packed nibbles, low nibble first."""
    c = torch.stack([fp4 & 15, fp4 >> 4], -1).flatten(-2).long()
    return (c & 7) * torch.where(c >= 8, -1, 1)


def _nearest(v):
    """Round-to-nearest-even, saturating E2M1 index of ``v`` (ties go to the even index)."""
    a = v.abs()
    idx = ((a > 0.25).long() + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0))
    return idx * torch.where(v < 0, -1, 1)


@requires_sm100
@pytest.mark.parametrize("T", [1, 2, 7, 64, 300])
@pytest.mark.parametrize("pdl", [False, True])
def test_matches_reference(T, pdl):
    x, w = _inputs(T, seed=T)
    fp4, sf, pts = impl.rmsnorm_nvfp4_quantize_per_token(x, w, EPS, pdl=pdl)
    scaled, ref_sf, ref_pts = _reference(x, w)
    assert fp4.shape == (T, H // 2) and sf.shape == (T, H // 16) and pts.shape == (T, )
    assert torch.equal(pts, ref_pts)
    # E4M3 codes of positive scales are monotonic: one step apart at most, and rarely.
    step = (sf.int() - ref_sf.view(torch.uint8).int()).abs()
    assert step.max() <= 1 and step.float().mean() < 1e-3
    got = _codes(fp4).view(T, H // 16, 16)
    # Where both sides agree on the scale, every code is the nearest E2M1 value (one step off near a boundary).
    same = (step == 0).view(T, H // 16)[..., None].expand_as(got)
    diff = (got - _nearest(scaled))[same].abs()
    assert diff.max() <= 1 and diff.float().mean() < 1e-3


@requires_sm100
def test_zero_rows_and_no_weight():
    x, w = _inputs(6, seed=3)
    x[1] = 0
    x[4, :H // 2] = 0
    fp4, sf, pts = impl.rmsnorm_nvfp4_quantize_per_token(x, None, EPS)
    ones = impl.rmsnorm_nvfp4_quantize_per_token(x, torch.ones(H, device="cuda", dtype=torch.bfloat16), EPS)
    for a, b in zip((fp4, sf, pts), ones):
        assert torch.equal(a, b)
    assert pts[1] == 0 and not sf[1].any() and not fp4[1].any()
    assert not sf[4, :H // 32].any() and sf[4, H // 32:].all()
    for empty in (impl.rmsnorm_nvfp4_quantize_per_token(x[:0], w, EPS),
                  rmsnorm_nvfp4_quantize(x[:0], w, EPS, per_token=True, pdl=True)):
        assert [t.shape for t in empty] == [(0, H // 2), (0, H // 16), (0, )]


@requires_sm100
@pytest.mark.parametrize("pdl", [False, True])
def test_no_weight_launches_only_the_kernel(pdl):
    """Without a weight the call launches one kernel: a ones weight filled on the stream in front of it would, with
    ``pdl``, be a buffer written by the previous kernel and read before the in-kernel wait."""
    x, _ = _inputs(4, seed=16)
    want = impl.rmsnorm_nvfp4_quantize_per_token(x, torch.ones(H, device="cuda", dtype=torch.bfloat16), EPS)
    impl.rmsnorm_nvfp4_quantize_per_token(x, None, EPS, pdl=pdl)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        got = rmsnorm_nvfp4_quantize(x, None, EPS, per_token=True, pdl=pdl)
        torch.cuda.synchronize()
    kernels = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert kernels == ["_norm_quant_kernel"], kernels
    for a, b in zip(got, want):
        assert torch.equal(a, b)


@requires_sm100
def test_rows_are_independent_of_the_batch():
    x, w = _inputs(129, seed=5, scale=30.0)
    whole = impl.rmsnorm_nvfp4_quantize_per_token(x, w, EPS)
    for r in (0, 64, 128):
        one = impl.rmsnorm_nvfp4_quantize_per_token(x[r:r + 1].contiguous(), w, EPS)
        for a, b in zip(whole, one):
            assert torch.equal(a[r:r + 1], b)


@triton.jit
def _late_copy_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    """Lets the next kernel in the stream launch at once, then copies ``src`` to ``dst`` about 200 us later."""
    tl.extra.cuda.gdc_launch_dependents()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + offs, mask=offs < n)
    delay = tl.inline_asm_elementwise("nanosleep.u32 200000; mov.u32 $0, $1;", "=r,r", [offs], dtype=tl.int32,
                                      is_pure=False, pack=1)
    tl.store(dst_ptr + offs + (delay - offs), v, mask=offs < n)


def _late_copy(src, dst):
    _late_copy_kernel[(triton.cdiv(src.numel(), 1024), )](src, dst, src.numel(), BLOCK=1024)


@requires_sm100
@pytest.mark.parametrize("T", [1, 37])
def test_pdl_waits_for_the_previous_kernel(T):
    """The previous kernel lets the call launch at once and writes ``x`` 200 us later: a call that read ``x`` before
    its in-kernel wait would quantize zeros."""
    x, w = _inputs(T, seed=7)
    want = impl.rmsnorm_nvfp4_quantize_per_token(x, w, EPS)
    late = torch.empty_like(x)
    for _ in range(3):
        late.zero_()
        _late_copy(x, late)
        got = impl.rmsnorm_nvfp4_quantize_per_token(late, w, EPS, pdl=True)
        torch.cuda.synchronize()
        for a, b in zip(got, want):
            assert torch.equal(a, b)


@requires_sm100
def test_pdl_graph_replay_with_new_inputs():
    T = 8
    x, w = _inputs(T, seed=8)
    late = torch.zeros_like(x)
    outs = (torch.empty(T, H // 2, dtype=torch.uint8,
                        device="cuda"), torch.empty(T, H // 16, dtype=torch.uint8,
                                                    device="cuda"), torch.empty(T, device="cuda"))
    run = lambda: impl.rmsnorm_nvfp4_quantize_per_token(late, w, EPS, fp4=outs[0], sf=outs[1], per_token_scale=outs[2],
                                                        pdl=True)
    _late_copy(x, late)
    run()
    torch.cuda.synchronize()
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        late.zero_()
        _late_copy(x, late)
        run()
    for i in range(3):
        x.copy_(_inputs(T, seed=9 + i)[0])
        want = impl.rmsnorm_nvfp4_quantize_per_token(x.clone(), w, EPS)
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(outs, want):
            assert torch.equal(a, b)


def _offset_view(t, shape):
    """A contiguous ``shape`` view of ``t``'s dtype that starts one element (2 bytes or 1 byte) past an aligned base."""
    n = 1
    for d in shape:
        n *= d
    return torch.empty(n + 1, dtype=t.dtype, device=t.device)[1:].view(shape)


@requires_sm100
@pytest.mark.parametrize("operand", ["x", "weight", "fp4"])
def test_misaligned_words_are_rejected(operand):
    """x, weight and fp4 move as 32-bit words: an odd base address is rejected instead of faulting on the GPU."""
    x, w = _inputs(4, seed=10)
    args = dict(x=x, weight=w, fp4=None)
    args[operand] = _offset_view(
        args[operand] if operand != "fp4" else torch.empty(0, dtype=torch.uint8, device="cuda"),
        {"x": x.shape, "weight": w.shape, "fp4": (4, H // 2)}[operand])
    if operand != "fp4":
        args[operand].copy_(x if operand == "x" else w)
    with pytest.raises(AssertionError, match="4-byte alignment"):
        impl.rmsnorm_nvfp4_quantize_per_token(args["x"], args["weight"], EPS, fp4=args["fp4"])
    with pytest.raises(InvalidInput):
        rmsnorm_nvfp4_quantize(args["x"], args["weight"], eps=EPS, per_token=True, out_fp4=args["fp4"])
    torch.cuda.synchronize()


@requires_sm100
@pytest.mark.parametrize("pdl", [False, True])
def test_public_op_matches_the_kernel(pdl):
    x, w = _inputs(19, seed=11, scale=4.0)
    want = impl.rmsnorm_nvfp4_quantize_per_token(x, w, EPS, impl.PER_TOKEN_SCALE_INV)
    outs = (torch.empty(19, H // 2, dtype=torch.uint8,
                        device="cuda"), torch.empty(19, H // 16, dtype=torch.uint8,
                                                    device="cuda"), torch.empty(19, device="cuda"))
    got = rmsnorm_nvfp4_quantize(x, w, EPS, per_token=True, pdl=pdl, out_fp4=outs[0], out_scales=outs[1],
                                 out_per_token_scale=outs[2])
    assert all(a is b for a, b in zip(got, outs))
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    for a, b in zip(rmsnorm_nvfp4_quantize(x, None, per_token=True),
                    impl.rmsnorm_nvfp4_quantize_per_token(x, None, EPS)):
        assert torch.equal(a, b)


@requires_sm100
def test_public_op_rejects_unsupported_inputs():
    x, w = _inputs(3, seed=12)
    u8 = lambda *shape: torch.empty(*shape, dtype=torch.uint8, device="cuda")  # noqa: E731
    bad = [
        dict(x=x[:, :2048].contiguous(), weight=None),  # H != 4096
        dict(x=x.float()),
        dict(x=torch.empty(H, 3, dtype=torch.bfloat16, device="cuda").t()),  # not contiguous
        dict(weight=w[:2048]),
        dict(weight=w.float()),
        dict(eps=-1.0),
        dict(eps=float("nan")),
        dict(out_fp4=u8(3, H // 4)),
        dict(out_scales=u8(3, H // 16).float()),
        dict(out_scales=u8(3, H // 32)),
        dict(out_per_token_scale=torch.empty(4, device="cuda")),
        dict(out_fp4=x.view(torch.uint8)[:, :H // 2]),  # not contiguous
        dict(pdl=1),
        dict(per_token=1),
        dict(space="full"),
        # pdl and the output buffers belong to the per-token mode
        dict(per_token=False, pdl=True),
        dict(per_token=False, out_per_token_scale=torch.empty(3, device="cuda")),
    ]
    for change in bad:
        kw = dict(x=x, weight=w, eps=EPS, per_token=True)
        kw.update(change)
        with pytest.raises(InvalidInput):
            rmsnorm_nvfp4_quantize(kw.pop("x"), kw.pop("weight"), **kw)
    alias = x.view(torch.uint8).view(-1)[:3 * H // 2].view(3, H // 2)
    with pytest.raises(InvalidInput, match="alias"):
        rmsnorm_nvfp4_quantize(x, w, per_token=True, out_fp4=alias)


@requires_sm100
@pytest.mark.parametrize("change, message", [
    (dict(global_scale=1.0), "global_scale must be None"),
    (dict(global_scale=impl.PER_TOKEN_SCALE_INV), "global_scale must be None"),
    (dict(quant_block_shape=(16, 16)), r"quant_block_shape must be \(1, 16\)"),
    (dict(save_rstd=True), "save_rstd must be False"),
])
def test_per_token_rejects_per_tensor_arguments(change, message):
    """The per-tensor arguments have no meaning in the per-token contract: each one raises instead of being ignored."""
    x, w = _inputs(2, seed=14)
    with pytest.raises(InvalidInput, match=message):
        rmsnorm_nvfp4_quantize(x, w, per_token=True, **change)


@requires_sm100
@pytest.mark.parametrize("tracked", ["x", "weight", "out_per_token_scale"])
def test_per_token_rejects_autograd(tracked):
    """The per-token mode has its own catalog entry, forward only: a grad-tracked input or output buffer raises
    UnsupportedBackward with grad enabled, and the same call runs under torch.no_grad()."""
    spec = spec_for("rmsnorm_nvfp4_quantize_per_token", "sm100")
    assert not spec.supports_backward and spec.dtypes == {"bfloat16"}
    x, w = _inputs(3, seed=15)
    args = dict(x=x, weight=w, out_per_token_scale=torch.empty(3, device="cuda"))
    args[tracked] = args[tracked].clone().requires_grad_()
    with pytest.raises(UnsupportedBackward):
        rmsnorm_nvfp4_quantize(args["x"], args["weight"], per_token=True,
                               out_per_token_scale=args["out_per_token_scale"])
    with torch.no_grad():
        got = rmsnorm_nvfp4_quantize(args["x"], args["weight"], per_token=True,
                                     out_per_token_scale=args["out_per_token_scale"])
    for a, b in zip(got, impl.rmsnorm_nvfp4_quantize_per_token(x, w, EPS)):
        assert torch.equal(a, b)


@requires_sm100
@pytest.mark.parametrize("dynamic", [False, True])
def test_torch_compile(dynamic):
    """Under torch.compile (the catalog lookup is a graph break) the Python float eps still reaches the kernel as
    FP32: the result is bitwise equal to eager, also for an eps that differs between calls."""
    fn = torch.compile(lambda x, w, eps: rmsnorm_nvfp4_quantize(x, w, eps, per_token=True, pdl=True), dynamic=dynamic)
    for T in (5, 7, 1):
        x, w = _inputs(T, seed=13, scale=3.0)
        for eps in (EPS, 3e-5):
            for a, b in zip(fn(x, w, eps), impl.rmsnorm_nvfp4_quantize_per_token(x, w, eps)):
                assert torch.equal(a, b)


@requires_sm100
@pytest.mark.parametrize("shape", [(1, 4096), (37, 4096), (300, 2048), (128, 384)])
@pytest.mark.parametrize("kw", [{}, dict(global_scale=32.0, save_rstd=True), dict(quant_block_shape=(16, 16))])
def test_per_tensor_mode_is_unchanged(shape, kw):
    """``per_token=False`` (the default) is the per-tensor path: bitwise the RMS form of ``layernorm_nvfp4_quantize``,
    with the swizzled scale layout and the same return tuple."""
    g = torch.Generator(device="cuda").manual_seed(shape[0])
    x = (torch.randn(shape, device="cuda", generator=g) * 3).to(torch.bfloat16)
    w = (1 + 0.5 * torch.randn(shape[1], device="cuda", generator=g)).to(torch.bfloat16)
    want = layernorm_nvfp4_quantize(x, w, use_layernorm=False, **kw)
    for got in (rmsnorm_nvfp4_quantize(x, w, **kw), rmsnorm_nvfp4_quantize(x, w, per_token=False, **kw)):
        assert len(got) == len(want)
        for a, b in zip(got, want):
            assert a.shape == b.shape and torch.equal(a, b)
