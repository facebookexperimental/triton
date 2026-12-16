"""Public ``tlx.ops.qk_norm_rope`` coverage for sm100."""

import pytest
import torch
import triton
import triton.language as tl
from torch._dynamo import compiled_autograd
from torch._dynamo.utils import counters

from triton._internal_testing import is_blackwell
from triton.tlx.ops import InvalidInput, qk_norm_rope
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.fused.qk_norm_rope._shapes import (CORRECTNESS_SHAPES, EPS, Q_SCALE, QKNormRopeShape,
                                                               flatten, inputs, label, output_grads, reference)

requires_sm100 = pytest.mark.skipif(not is_blackwell(), reason="Requires sm100")

# The unfused chain the op replaces: a plain Triton RMSNorm (forward and input-gradient kernels on (128 rows, D) tiles,
# FP32 Kahan or FP64 sum of squares), the query scale in torch, a RoPE kernel, and the query split by slicing.


@triton.jit
def _fast2sum(a, b):
    s = a + b
    z = s - a
    return s, b - z


@triton.jit
def _rmsnorm_fwd_kernel(X, Y, RSTD, T, eps, D: tl.constexpr, bT: tl.constexpr, FP64: tl.constexpr):
    t = (tl.program_id(0) * bT + tl.arange(0, bT)).to(tl.int64)
    tm = t < T
    d = tl.arange(0, D).to(tl.int64)
    x = tl.load(X + t[:, None] * D + d[None, :], mask=tm[:, None], other=0.0,
                eviction_policy="evict_last").to(tl.float32)
    if FP64:
        sum_sq = tl.zeros([bT], dtype=tl.float64)
        sum_sq += tl.sum(x * x, axis=1)
    else:
        sum_sq = tl.zeros([bT], dtype=tl.float32)
        compensation = tl.zeros([bT], dtype=tl.float32)
        sum_sq, compensation = _fast2sum(sum_sq, tl.sum(x * x, axis=1) + compensation)
    rstd = tl.rsqrt(sum_sq * (1.0 / D) + eps)
    tl.store(RSTD + t, rstd, mask=tm)
    x = tl.load(X + t[:, None] * D + d[None, :], mask=tm[:, None], other=0.0,
                eviction_policy="evict_first").to(tl.float32)
    w = tl.full([D], 1.0, dtype=tl.float32)
    tl.store(Y + t[:, None] * D + d[None, :], x * rstd[:, None] * w[None, :], mask=tm[:, None])


@triton.jit
def _rmsnorm_bwd_kernel(DY, X, RSTD, DX, T, D: tl.constexpr, bT: tl.constexpr):
    t = (tl.program_id(0) * bT + tl.arange(0, bT)).to(tl.int64)
    tm = t < T
    d = tl.arange(0, D).to(tl.int64)
    rstd = tl.load(RSTD + t, mask=tm, other=0.0)[:, None]
    w = tl.full([D], 1.0, dtype=tl.float32)
    dy = tl.load(DY + t[:, None] * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    x = tl.load(X + t[:, None] * D + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    correction = tl.zeros([bT], dtype=tl.float32) + tl.sum(dy * w * (x * rstd), axis=-1)
    dx = rstd * (dy * w - x * rstd * correction[:, None] * (1.0 / D))
    tl.store(DX + t[:, None] * D + d[None, :], dx, mask=tm[:, None])


@triton.jit
def _rope_kernel(X, OUT, COS_SIN, POS, H, D: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)  # one (token, head) row of D elements
    j = tl.arange(0, D // 2)
    pos = tl.load(POS + row // H).to(tl.int64)
    c = tl.load(COS_SIN + pos * D + j)
    s = tl.load(COS_SIN + pos * D + D // 2 + j)
    xr = tl.load(X + row * D + 2 * j).to(tl.float32)
    xi = tl.load(X + row * D + 2 * j + 1).to(tl.float32)
    if BACKWARD:
        out_r = tl.fma(xr, c, xi * s)
        out_i = tl.fma(xi, c, -(xr * s))
    else:
        out_r = tl.fma(xr, c, -(xi * s))
        out_i = tl.fma(xr, s, xi * c)
    tl.store(OUT + row * D + 2 * j, out_r)
    tl.store(OUT + row * D + 2 * j + 1, out_i)


class _RMSNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, eps, fp64):
        rows, D = x.shape
        y = torch.empty_like(x)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        bT = 8192 // D
        _rmsnorm_fwd_kernel[(triton.cdiv(rows, bT), )](x, y, rstd, rows, eps, D=D, bT=bT, FP64=fp64, num_warps=8)
        ctx.save_for_backward(x, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, rstd = ctx.saved_tensors
        rows, D = x.shape
        dx = torch.empty_like(x)
        bT = 8192 // D
        _rmsnorm_bwd_kernel[(triton.cdiv(rows, bT), )](dy.contiguous(), x, rstd, dx, rows, D=D, bT=bT, num_warps=8)
        return dx, None, None


class _Rope(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, cos_sin_cache, positions, heads):
        out = torch.empty_like(x)
        _rope_kernel[(x.shape[0], )](x, out, cos_sin_cache, positions, heads, D=x.shape[1], BACKWARD=False)
        ctx.save_for_backward(cos_sin_cache, positions)
        ctx.heads = heads
        return out

    @staticmethod
    def backward(ctx, dy):
        cos_sin_cache, positions = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(dy)
        _rope_kernel[(dy.shape[0], )](dy, dx, cos_sin_cache, positions, ctx.heads, D=dy.shape[1], BACKWARD=True)
        return dx, None, None, None


def _unfused(args):
    """``(outputs, dqkv)`` of the unfused chain for the op's arguments and the gradients the op test uses."""
    qkv = args["qkv"].detach().clone().requires_grad_(True)
    HQ, HK, D, T = args["num_q_heads"], args["num_kv_heads"], args["head_dim"], qkv.shape[0]
    fp64 = args.get("fp64_rstd", False)
    heads = []
    for col, H, scale in ((0, HQ, args["q_scale"]), (HQ * D, HK, None)):
        y = _RMSNorm.apply(qkv[:, col:col + H * D].reshape(T * H, D).contiguous(), args["eps"], fp64)
        if scale is not None:
            y = y * scale
        if args["cos_sin_cache"] is not None:
            y = _Rope.apply(y, args["cos_sin_cache"], args["positions"], H)
        heads.append(y.view(T, H * D))
    q, k = heads
    if args["split_seq_len"] is not None:
        S = args["split_seq_len"]
        halves = q.view(T // S, 2, S // 2, HQ * D)
        q = (halves[:, 0].reshape(T // 2, -1), halves[:, 1].reshape(T // 2, -1))
    v = qkv[:, (HQ + HK) * D:(HQ + 2 * HK) * D]
    g = qkv[:, (HQ + 2 * HK) * D:] if args["gate"] else None
    outs = flatten((q, k, v, g))
    return outs, qkv


def _bits(x):
    return x.contiguous().view(torch.int16)


def _forward_backward(args, grads=None):
    qkv = args["qkv"].detach().clone().requires_grad_(True)
    out = qk_norm_rope(**dict(args, qkv=qkv))
    grads = output_grads(out) if grads is None else grads
    torch.autograd.backward(flatten(out), grads)
    return [t.detach() for t in flatten(out)], qkv.grad, grads


def _exact(args, grads):
    outs, qkv = _unfused(args)
    torch.autograd.backward(outs, grads)
    return [t.detach().contiguous() for t in outs], qkv.grad


def _assert_equal(got, ref, name):
    assert got.shape == ref.shape and got.dtype == ref.dtype, name
    diff = int((_bits(got) != _bits(ref)).sum())
    assert diff == 0, f"{name}: {diff} of {got.numel()} differ"


def _assert_close(got, ref, name, max_fraction=1e-3):
    """Equal up to one BF16 step relative to the largest element of the head, in at most ``max_fraction``."""
    assert got.shape == ref.shape and got.dtype == ref.dtype, name
    differ = _bits(got) != _bits(ref)
    assert differ.float().mean() <= max_fraction, f"{name}: {int(differ.sum())} of {got.numel()} differ"
    rows = ref.float().reshape(ref.shape[0], -1, 16)
    scale = rows.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    err = (got.float().reshape(rows.shape) - rows).abs() / scale
    assert err.max() <= 2**-7, f"{name}: off by {err.max().item()} of the row scale"


def test_catalog_entry():
    specs = [spec for spec in CATALOG if (spec.op, spec.arch) == ("qk_norm_rope", "sm100")]
    assert len(specs) == 1
    spec, = specs
    assert spec.dtypes == frozenset({"bfloat16"})
    assert spec.supports_backward
    assert spec.accepts({"HQ": 48, "HK": 6, "D": 64}) and spec.accepts({"HQ": 3, "HK": 1, "D": 128})
    assert not spec.accepts({"HQ": 3, "HK": 1, "D": 256})
    for dims in ({"HQ": 48, "HK": 6, "D": 96}, {"HQ": 48, "HK": 6, "D": 8}, {"HQ": 4, "HK": 1, "D": 512}):
        assert not spec.accepts(dims)


@requires_sm100
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=label)
def test_matches_the_unfused_chain(shape):
    """Forward outputs and projection gradient are bitwise those of the unfused chain, both RMSNorm modes."""
    for fp64_rstd in (False, True):
        args = dict(inputs(shape), fp64_rstd=fp64_rstd)
        outs, dqkv, grads = _forward_backward(args)
        ref_outs, ref_dqkv = _exact(args, grads)
        for i, (got, ref) in enumerate(zip(outs, ref_outs)):
            _assert_equal(got, ref, f"output {i} fp64_rstd={fp64_rstd}")
        _assert_equal(dqkv, ref_dqkv, f"dqkv fp64_rstd={fp64_rstd}")


@requires_sm100
@pytest.mark.parametrize("shape", [s for s in CORRECTNESS_SHAPES if s.tokens <= 300], ids=label)
@pytest.mark.parametrize("fp64_rstd", [False, True])
def test_close_to_eager_torch(shape, fp64_rstd):
    args = inputs(shape)
    outs, dqkv, grads = _forward_backward(dict(args, fp64_rstd=fp64_rstd))
    qkv = args["qkv"].detach().clone().requires_grad_(True)
    ref = reference(**dict(args, qkv=qkv))
    torch.autograd.backward(flatten(ref), grads)
    for i, (got, r) in enumerate(zip(outs, flatten(ref))):
        _assert_close(got, r.detach(), f"output {i}", max_fraction=0.02)
    _assert_close(dqkv, qkv.grad, "dqkv", max_fraction=0.05)


@requires_sm100
def test_unused_outputs_and_row_strided_input():
    shape = QKNormRopeShape(256, 128, 16, 2, 64, True, True, True)
    args = inputs(shape)
    width = args["qkv"].shape[1]
    wide = torch.zeros(256, width + 64, device="cuda", dtype=torch.bfloat16)
    wide[:, :width] = args["qkv"]
    strided = wide[:, :width].detach().requires_grad_(True)
    out = qk_norm_rope(**dict(args, qkv=strided))
    (q1, q2), k, v, g = out
    # Only k and the gate get gradients: q and v gradients are zero. The gate gradient is row-strided.
    gk = torch.randn_like(k)
    gg = torch.randn(g.shape[0], 2 * g.shape[1], device="cuda", dtype=g.dtype)[:, :g.shape[1]]
    torch.autograd.backward([k, g], [gk, gg])
    grads = [torch.zeros_like(q1), torch.zeros_like(q2), gk, torch.zeros_like(v), gg]
    _, ref_dqkv = _exact(args, grads)
    # Equal values; a zero query gradient may come out as -0 where the chain gives +0.
    assert torch.equal(strided.grad, ref_dqkv)
    assert g.data_ptr() == strided.data_ptr() + (16 + 4) * 64 * 2


@requires_sm100
def test_cuda_graph_capture():
    shape = QKNormRopeShape(256, 128, 16, 2, 64, True, True, True)
    args = inputs(shape)
    qkv = args["qkv"].clone()
    out = qk_norm_rope(**dict(args, qkv=qkv))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = qk_norm_rope(**dict(args, qkv=qkv))
    qkv.copy_(inputs(shape, seed=3)["qkv"])
    graph.replay()
    fresh = qk_norm_rope(**dict(args, qkv=qkv))
    for got, ref in zip(flatten(captured), flatten(fresh)):
        _assert_equal(got, ref, "graph replay")
    assert not torch.equal(flatten(out)[0], flatten(fresh)[0])


@requires_sm100
def test_torch_compile():
    shape = QKNormRopeShape(256, 128, 16, 2, 64, True, True, True)
    args = inputs(shape)
    eager_outs, eager_dqkv, grads = _forward_backward(args)

    # Not fullgraph: the catalog lookup in the wrapper imports the implementation, a graph break.
    @torch.compile
    def fn(qkv, positions, cos_sin_cache):
        out = qk_norm_rope(qkv, num_q_heads=16, num_kv_heads=2, head_dim=64, eps=args["eps"], q_scale=args["q_scale"],
                           positions=positions, cos_sin_cache=cos_sin_cache, gate=True, split_seq_len=128)
        return flatten(out)

    qkv = args["qkv"].detach().clone().requires_grad_(True)
    outs = fn(qkv, args["positions"], args["cos_sin_cache"])
    torch.autograd.backward(outs, grads)
    for got, ref in zip(outs, eager_outs):
        _assert_equal(got.detach(), ref, "compiled output")
    _assert_equal(qkv.grad, eager_dqkv, "compiled dqkv")


@requires_sm100
def test_torch_compile_dynamic_tokens():

    @torch.compile(dynamic=True)
    def fn(qkv, positions, cos_sin_cache):
        out = qk_norm_rope(qkv, num_q_heads=16, num_kv_heads=2, head_dim=64, eps=EPS, q_scale=Q_SCALE,
                           positions=positions, cos_sin_cache=cos_sin_cache, gate=True, split_seq_len=128)
        return flatten(out)

    for tokens in (256, 384, 640):
        args = inputs(QKNormRopeShape(tokens, 128, 16, 2, 64, True, True, True), seed=tokens)
        eager_outs, eager_dqkv, grads = _forward_backward(args)
        qkv = args["qkv"].detach().clone().requires_grad_(True)
        outs = fn(qkv, args["positions"], args["cos_sin_cache"])
        torch.autograd.backward(outs, grads)
        for got, ref in zip(outs, eager_outs):
            _assert_equal(got.detach(), ref, f"compiled output, T={tokens}")
        _assert_equal(qkv.grad, eager_dqkv, f"compiled dqkv, T={tokens}")


@requires_sm100
def test_compiled_autograd_dynamic_tokens():
    torch._dynamo.reset()
    counters.clear()
    for tokens in (256, 384, 640):
        args = inputs(QKNormRopeShape(tokens, 128, 16, 2, 64, True, True, True), seed=tokens)
        eager_outs, eager_dqkv, grads = _forward_backward(args)
        qkv = args["qkv"].detach().clone().requires_grad_(True)
        outs = flatten(qk_norm_rope(**dict(args, qkv=qkv)))
        with compiled_autograd._enable(torch.compile(dynamic=True)):
            torch.autograd.backward(outs, grads)
        _assert_equal(qkv.grad, eager_dqkv, f"compiled-autograd dqkv, T={tokens}")
    assert counters["compiled_autograd"]["captures"] > 0
    torch._dynamo.reset()


@requires_sm100
def test_invalid_inputs():
    args = inputs(QKNormRopeShape(256, 128, 16, 2, 64, True, True, True))
    bad = [
        dict(qkv=args["qkv"].float()),
        dict(qkv=args["qkv"][:, :-64]),
        dict(qkv=args["qkv"].t().contiguous().t()),
        dict(num_q_heads=16.0),
        dict(head_dim=0),
        dict(gate=False),
        dict(positions=None),
        dict(positions=args["positions"].float()),
        dict(positions=args["positions"][:8]),
        dict(cos_sin_cache=args["cos_sin_cache"][:, :32]),
        dict(cos_sin_cache=args["cos_sin_cache"].bfloat16()),
        dict(eps=torch.tensor(1e-5)),
        dict(split_seq_len=96),
        dict(split_seq_len=192),
        dict(space="full"),
    ]
    for override in bad:
        with pytest.raises(InvalidInput):
            qk_norm_rope(**dict(args, **override))
    with pytest.raises(InvalidInput):
        qk_norm_rope(**inputs(QKNormRopeShape(64, 64, 4, 1, 96, False, False, False)))
