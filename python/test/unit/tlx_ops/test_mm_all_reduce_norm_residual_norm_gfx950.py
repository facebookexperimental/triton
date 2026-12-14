"""``tlx.ops.mm_all_reduce_norm_residual_norm`` on gfx950: a row-parallel projection, its all-reduce and the
residual-stream boundary in one launch, bitwise against the chain of separate kernels it replaces."""

from __future__ import annotations

import functools
import importlib
import os
import pathlib
import random
import socket
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.multiprocessing as mp
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from triton._internal_testing import is_hip_cdna4
from triton.tlx import ops
from triton.tlx.ops import InvalidInput, UnsupportedBackward
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm import gfx950 as impl
from triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm._shapes import (
    CORRECTNESS_SHAPES, MmAllReduceNormResidualNormShape)

_SPAWN_TIMEOUT_SECONDS = 1800


def _count_gfx950(queue):
    queue.put(torch.cuda.device_count() if is_hip_cdna4() else 0)


@functools.lru_cache(maxsize=None)
def _gpus():
    if torch.cuda.is_initialized():
        return torch.cuda.device_count() if is_hip_cdna4() else 0
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    probe = ctx.Process(target=_count_gfx950, args=(queue, ))
    probe.start()
    count = queue.get(timeout=120)
    probe.join()
    return count


def test_catalog_entry():
    spec = next(s for s in CATALOG if s.op == "mm_all_reduce_norm_residual_norm" and s.arch == "gfx950")
    assert spec.dtypes == frozenset({"bfloat16"}) and not spec.supports_backward
    for T, H, K, world in ((64, 8192, 1024, 8), (1, 4096, 512, 2), (37, 4096, 1024, 4)):
        assert spec.accepts(dict(T=T, H=H, K=K, world=world))
    for T, H, K, world in ((65, 8192, 1024, 8), (0, 8192, 1024, 8), (8, 8192, 512, 8), (8, 8192, 768, 8),
                           (8, 6144, 1024, 8), (8, 16384, 1024, 8), (8, 8192, 1024, 6), (8, 8192, 1024, 16)):
        assert not spec.accepts(dict(T=T, H=H, K=K, world=world)), (T, H, K, world)
    assert spec.accepts(dict(T=1, H=8192, K=1024, world=2, route=True))
    assert not spec.accepts(dict(T=8, H=4096, K=1024, world=8, route=True))
    assert not spec.accepts(dict(T=8, H=4096, K=512, world=8, route=True))
    assert {"mm_all_reduce_norm_residual_norm", "mm_all_reduce_norm_residual_norm_workspace"} <= set(ops.__all__)


class _Workspace:
    world = 8
    rank = 0
    H = 4096
    closed = False
    err_ptrs = None


def test_rejects_bad_inputs():
    x = torch.zeros(4, 512, dtype=torch.bfloat16)
    weight = torch.zeros(4096, 512, dtype=torch.bfloat16)
    stream = torch.zeros(4, 4096)
    for kw in (dict(x=x.float()), dict(x=x[:, :256]), dict(weight=weight[:2048]), dict(weight=weight.t()),
               dict(stream=stream[:3]), dict(stream=stream.double()), dict(alpha=torch.zeros(4096)),
               dict(pre_weight=torch.zeros(4096)), dict(out_fp8=torch.zeros(4, 4096, dtype=torch.float8_e4m3fn)),
               dict(fp8_out=True, out_scale=torch.zeros(3)), dict(out=torch.zeros(4, 4096)), dict(timeout_s=0.0),
               dict(out=weight.view(-1)[:4 * 4096].view(4, 4096)),
               dict(new_stream=weight.view(torch.float32).view(-1)[:4 * 4096].view(4, 4096))):
        args = dict(x=x, weight=weight, stream=stream, workspace=_Workspace())
        args.update(kw)
        with pytest.raises(InvalidInput):
            ops.mm_all_reduce_norm_residual_norm(**args)
    with pytest.raises(InvalidInput, match="workspace"):
        ops.mm_all_reduce_norm_residual_norm(x, weight, stream, object())
    # The wrapper rejects an infinite timeout itself, as the kernel-level entry point does.
    with pytest.raises(InvalidInput, match=r"tlx\.ops\.mm_all_reduce_norm_residual_norm expects a positive finite"):
        ops.mm_all_reduce_norm_residual_norm(x, weight, stream, _Workspace(), timeout_s=float("inf"))
    # The boundary validation the op shares with norm_residual_norm still requires that op's branch.
    with pytest.raises(InvalidInput):
        ops.norm_residual_norm(stream, None)


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_pack_rewrites_the_empty_mark():
    """A BF16 0xFFFF (a NaN with the receive buffers' empty mark) is exchanged as 0x7FFF; every other value as is."""

    @triton.jit
    def pack_kernel(LO, HI, OUT, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(OUT + i, impl._pack(tl.load(LO + i), tl.load(HI + i)))

    bits = torch.tensor([0xFFFF, 0x7FFF, 0x7FC0, 0xFFC0, 0x0000, 0x8000, 0x3F80, 0xFF80] * 2, dtype=torch.int32)
    lo = bits.to(torch.int16).view(torch.bfloat16).cuda()
    hi = bits.flip(0).to(torch.int16).view(torch.bfloat16).cuda()
    out = torch.empty(16, dtype=torch.int32, device="cuda")
    pack_kernel[(1, )](lo, hi, out, N=16)
    canon = lambda b: torch.where(b == 0xFFFF, 0x7FFF, b)  # noqa: E731
    want = canon(bits) | (canon(bits.flip(0)) << 16)
    assert torch.equal(out.cpu(), want.to(torch.int32))


def test_rejects_bad_route():
    x = torch.zeros(4, 1024, dtype=torch.bfloat16)
    weight = torch.zeros(8192, 1024, dtype=torch.bfloat16)
    stream = torch.zeros(4, 8192)

    class Ws(_Workspace):
        H = 8192
        route = True

    class NoRoute(_Workspace):
        H = 8192

    good = _route_operands("cpu")
    for ws, fp8, change in ((NoRoute(), True, {}), (Ws(), False, {}), (Ws(), True, dict(eps=0.0)),
                            (Ws(), True, dict(bias=good["bias"].bfloat16())), (Ws(), True, dict(extra=1)),
                            (Ws(), True, dict(router=good["router"][:256])),
                            (Ws(), True, dict(pooler_fp8=(good["pooler_fp8"][0].bfloat16(), good["pooler_fp8"][1]))),
                            (Ws(), True, dict(norm_weight=good["norm_weight"][:2048]))):
        with pytest.raises(InvalidInput, match="route"):
            ops.mm_all_reduce_norm_residual_norm(x, weight, stream, ws, fp8_out=fp8, route=dict(good, **change))
    with pytest.raises(InvalidInput, match="route"):
        ops.mm_all_reduce_norm_residual_norm(x, weight, stream, Ws(), fp8_out=True, route=good, out=good["router"][:4])


def _allowed_global(val):
    """What Triton's code generator accepts as a global read without ``allow_non_constexpr_globals``."""
    return isinstance(val, (tl.constexpr, tl.dtype)) or getattr(val, "__module__", "").startswith("triton.language")


def test_kernels_read_only_constexpr_globals():
    """Upstream Triton raises NameError for a non-constexpr global read in a kernel. fbcode's Triton enables
    ``allow_non_constexpr_globals`` when it is imported, so a GPU test here compiles such a kernel without error."""
    from triton.runtime.jit import JITFunction

    kernels = [v for v in vars(impl).values() if isinstance(v, JITFunction) and v.__module__ == impl.__name__]
    assert kernels
    for fn in kernels:
        fn.cache_key  # noqa: B018 (records the globals read by fn and by every function it calls)
        bad = {name: val for (name, _), (val, _) in fn.used_global_vals.items() if not _allowed_global(val)}
        assert not bad, (fn.__name__, bad)


def test_residency_counts_granules_and_agprs(monkeypatch):
    from types import SimpleNamespace

    def compiled(vgpr, agpr=0, n_regs=None, lds=0):
        asm = (f".amdhsa_next_free_vgpr {vgpr + agpr}\n.amdhsa_accum_offset {(vgpr + 3) // 4 * 4}\n"
               f".agpr_count: {agpr}\n.vgpr_count: {vgpr + agpr}\n")
        return SimpleNamespace(asm={"amdgcn": asm}, n_regs=vgpr if n_regs is None else n_regs,
                               metadata=SimpleNamespace(shared=lds))

    monkeypatch.setattr(impl, "_num_cus", lambda device: 256)
    # 8 waves a CTA over 4 SIMDs. 129 VGPRs allocate 136: three waves of a SIMD, one CTA a CU (not two at 128).
    assert impl.resident_ctas(compiled(128), None) == 2 * 256
    assert impl.resident_ctas(compiled(129), None) == 1 * 256
    # AGPRs come after the 4-aligned architectural registers in the same file, even when n_regs leaves them out.
    assert impl.resident_ctas(compiled(64, agpr=64), None) == 2 * 256
    assert impl.resident_ctas(compiled(64, agpr=66, n_regs=64), None) == 1 * 256
    # LDS bound: 160 KB a CU.
    assert impl.resident_ctas(compiled(64, lds=96 * 1024), None) == 1 * 256


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_launcher_validates():
    """The kernel-level entry point (the one a serving stack calls) raises InvalidInput / UnsupportedBackward."""

    class Ws(_Workspace):
        H = 8192
        err_ptrs = torch.zeros(8, dtype=torch.int64, device="cuda")
        device = torch.device("cuda", torch.cuda.current_device())

    class OtherDevice(Ws):
        device = torch.device("cuda", torch.cuda.current_device() + 1)

    dev = "cuda"
    x = torch.zeros(4, 1024, dtype=torch.bfloat16, device=dev)
    weight = torch.zeros(8192, 1024, dtype=torch.bfloat16, device=dev)
    stream = torch.zeros(4, 8192, device=dev)
    ch = torch.ones(8192, device=dev)
    for kw in (dict(x=x[:, :512]), dict(x=x.float()), dict(x=torch.zeros(0, 1024, dtype=torch.bfloat16, device=dev)),
               dict(x=torch.zeros(65, 1024, dtype=torch.bfloat16, device=dev)), dict(x=x.cpu()),
               dict(weight=weight[:4096]), dict(weight=weight[:, :512]), dict(stream=stream[:3]),
               dict(stream=stream.bfloat16()), dict(stream=torch.zeros(8192, 4, device=dev).t()), dict(alpha=ch),
               dict(alpha=ch, beta=ch[:1]), dict(alpha=ch[:5], beta=ch[:5]),
               dict(alpha=ch.bfloat16(), beta=ch.bfloat16()), dict(pre_weight=ch), dict(post_weight=ch.bfloat16()[:8]),
               dict(out=torch.zeros(4, 8192, device=dev)), dict(new_stream=torch.zeros(4, 8192, device=dev).bfloat16()),
               dict(out_fp8=torch.zeros(4, 8192, device=dev).to(torch.float8_e4m3fn)),
               dict(fp8_out=True, out_scale=torch.zeros(3, device=dev)), dict(timeout_s=0.0), dict(max_spins=0),
               dict(timeout_s=None,
                    max_spins=1 << 31), dict(timeout_s=float("inf")), dict(fault=9), dict(workspace=object()),
               dict(workspace=OtherDevice()), dict(post_weight=torch.zeros(8193, dtype=torch.bfloat16, device=dev)[1:]),
               dict(stream=torch.zeros(4 * 8192 + 1, device=dev)[1:].view(4, 8192))):
        args = dict(x=x, weight=weight, stream=stream, workspace=Ws())
        args.update(kw)
        with pytest.raises(InvalidInput):
            impl.mm_all_reduce_norm_residual_norm(**args)
    for kw in (dict(x=x.clone().requires_grad_()), dict(alpha=ch.clone().requires_grad_(), beta=ch),
               dict(out=torch.zeros(4, 8192, dtype=torch.bfloat16, device=dev, requires_grad=True)),
               dict(fp8_out=True, out_scale=torch.zeros(4, device=dev, requires_grad=True))):
        args = dict(x=x, weight=weight, stream=stream, workspace=Ws())
        args.update(kw)
        with pytest.raises(UnsupportedBackward):
            impl.mm_all_reduce_norm_residual_norm(**args)
    with pytest.raises(UnsupportedBackward):
        ops.mm_all_reduce_norm_residual_norm(x.clone().requires_grad_(), weight, stream, Ws())

    class RouteWs(Ws):
        route = True

    good = _route_operands(dev)
    for ws, kw in ((Ws(), dict(fp8_out=True, route=good)), (RouteWs(), dict(route=good)),
                   (RouteWs(), dict(fp8_out=True,
                                    route=dict(good, scale=None))), (RouteWs(),
                                                                     dict(fp8_out=True,
                                                                          route=dict(good, bias=good["bias"].cpu()))),
                   (RouteWs(), dict(fp8_out=True, route=dict(good, router=good["router"].t().contiguous().t())))):
        with pytest.raises(InvalidInput, match="route"):
            impl.mm_all_reduce_norm_residual_norm(x, weight, stream, ws, **kw)
    with pytest.raises(UnsupportedBackward):
        impl.mm_all_reduce_norm_residual_norm(x, weight, stream, RouteWs(), fp8_out=True,
                                              route=dict(good, bias=good["bias"].clone().requires_grad_()))
    with pytest.raises(InvalidInput, match="aligned"):
        impl.mm_all_reduce_norm_residual_norm(x, weight, stream, RouteWs(), fp8_out=True,
                                              route=dict(good, bias=torch.zeros(257, device=dev)[1:]))


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_refuses_grid_above_residency(monkeypatch):
    """The launcher compiles once per configuration and refuses a grid that cannot be co-resident (the first wait
    would deadlock)."""

    class Ws:
        world, rank, H, closed = 8, 0, 4096, False
        device = torch.device("cuda", torch.cuda.current_device())
        rs_ptrs = ag_ptrs = err_ptrs = torch.zeros(8, dtype=torch.int64, device="cuda")
        err = torch.zeros(1, dtype=torch.int32, device="cuda")
        cnt = torch.zeros(128, dtype=torch.int64, device="cuda")

    monkeypatch.setattr(impl, "_num_cus", lambda device: 8)
    monkeypatch.setattr(impl, "_checked", {})
    x = torch.zeros(4, 512, dtype=torch.bfloat16, device="cuda")
    weight = torch.zeros(4096, 512, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(InvalidInput, match="co-resident"):
        ops.mm_all_reduce_norm_residual_norm(x, weight, torch.zeros(4, 4096, device="cuda"), Ws())


@triton.jit
def _sq(x):
    return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _reference_boundary(BRANCH, STREAM, OUT, NEW_STREAM, OUT_FP8, OUT_SCALE, POST_W, PRE_W, ALPHA, BETA, post_eps,
                        pre_eps, H: tl.constexpr, POST_INPUT_SCALE: tl.constexpr, GATE: tl.constexpr,
                        GATE_PER_CHANNEL: tl.constexpr, HAS_POST_WEIGHT: tl.constexpr, HAS_PRE_WEIGHT: tl.constexpr,
                        PRE_NORM_BF16: tl.constexpr, PINNED: tl.constexpr):
    """The boundary as a one-program-per-row kernel over ``tl.arange(0, H)`` (run with 8 warps, with the FP8 copy).
    ``PINNED`` rounds every square on its own and computes the gate as ``fma(alpha, stream, beta * normed)``; without
    it the compiler chooses the contraction."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, H)
    branch = tl.load(BRANCH + row * H + offs).to(tl.float32)
    if POST_INPUT_SCALE:
        post_input = branch
        if HAS_POST_WEIGHT:
            post_input = (post_input * tl.load(POST_W + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        if PINNED:
            post_sum = tl.sum(_sq(post_input))
        else:
            post_sum = tl.sum(post_input * post_input)
        normed_branch = post_input * tl.rsqrt(post_sum / H + post_eps)
    else:
        if PINNED:
            post_sum = tl.sum(_sq(branch))
        else:
            post_sum = tl.sum(branch * branch)
        normed_branch = branch * tl.rsqrt(post_sum / H + post_eps)
        if HAS_POST_WEIGHT:
            normed_branch = normed_branch * tl.load(POST_W + offs).to(tl.float32)
    normed_branch = normed_branch.to(tl.bfloat16).to(tl.float32)
    stream = tl.load(STREAM + row * H + offs)
    if GATE:
        if GATE_PER_CHANNEL:
            alpha = tl.load(ALPHA + offs)
            beta = tl.load(BETA + offs)
        else:
            alpha = tl.load(ALPHA)
            beta = tl.load(BETA)
        if PINNED:
            new_stream = tl.fma(alpha, stream, beta * normed_branch)
        else:
            new_stream = alpha * stream + beta * normed_branch
    else:
        new_stream = stream + normed_branch
    tl.store(NEW_STREAM + row * H + offs, new_stream)
    pre_input = new_stream
    if PRE_NORM_BF16:
        pre_input = pre_input.to(tl.bfloat16).to(tl.float32)
    if PINNED:
        pre_sum = tl.sum(_sq(pre_input))
    else:
        pre_sum = tl.sum(pre_input * pre_input)
    normed = pre_input * tl.rsqrt(pre_sum / H + pre_eps)
    if HAS_PRE_WEIGHT:
        normed = normed * tl.load(PRE_W + offs).to(tl.float32)
    if PRE_NORM_BF16:
        normed = normed.to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + row * H + offs, normed)
    scale = tl.maximum(tl.max(tl.abs(normed)), 1e-20) / 448.0
    tl.store(OUT_FP8 + row * H + offs, (normed / scale).to(tl.float8e4nv))
    tl.store(OUT_SCALE + row, scale)


# The boundary configurations: the attention boundary of a served model (no post-norm weight, per-channel gate,
# pre-norm weight, FP8 copy for the next GEMM), then every gate form with both pre_norm_bf16 modes and the other flags.
_SERVED = dict(post=False, input_scale=False, gate="channel", pre=True, pre_bf16=False, fp8=True)
_VARIANTS = (
    _SERVED,
    dict(_SERVED, pre_bf16=True),
    dict(post=True, input_scale=True, gate="scalar", pre=True, pre_bf16=True, fp8=False),
    dict(post=True, input_scale=True, gate="scalar", pre=True, pre_bf16=False, fp8=True),
    dict(post=True, input_scale=False, gate=None, pre=False, pre_bf16=False, fp8=True),
    dict(post=False, input_scale=False, gate=None, pre=True, pre_bf16=True, fp8=False),
    dict(post=True, input_scale=False, gate="channel", pre=False, pre_bf16=False, fp8=True),
)


def _inputs(shape, variant, rank, seed):
    """Replicated stream and boundary weights, this rank's x and weight slices."""
    T, H, K = shape
    g = torch.Generator().manual_seed(seed)
    stream = torch.randn(T, H, generator=g) * 2.0
    post = (1.0 + 0.1 * torch.randn(H, generator=g)).bfloat16() if variant["post"] else None
    pre = (1.0 + 0.1 * torch.randn(H, generator=g)).bfloat16() if variant["pre"] else None
    n = H if variant["gate"] == "channel" else 1
    alpha = (0.9 + 0.1 * torch.rand(n, generator=g)) if variant["gate"] else None
    beta = (0.3 + 0.1 * torch.rand(n, generator=g)) if variant["gate"] else None
    gr = torch.Generator().manual_seed(seed * 1009 + rank + 1)
    x = (torch.randn(T, K, generator=gr) * 0.5).bfloat16()
    weight = (torch.randn(H, K, generator=gr) * K**-0.5).bfloat16()
    dev = torch.device("cuda", torch.cuda.current_device())
    to = (lambda t: t.to(dev) if t is not None else None)
    kw = dict(post_weight=to(post), post_norm_input_scale=variant["input_scale"], pre_weight=to(pre), alpha=to(alpha),
              beta=to(beta), post_eps=1e-8, pre_eps=1e-5, pre_norm_bf16=variant["pre_bf16"], fp8_out=variant["fp8"])
    return x.to(dev), weight.to(dev), stream.to(dev), kw


def _boundary(branch, stream, kw, pinned=True):
    T, H = stream.shape
    out = torch.empty(T, H, dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    fp8 = torch.empty(T, H, dtype=torch.float8_e4m3fn, device=stream.device)
    scale = torch.empty(T, dtype=torch.float32, device=stream.device)
    dummy = stream
    _reference_boundary[(T, )](branch, stream, out, new_stream, fp8, scale,
                               kw["post_weight"] if kw["post_weight"] is not None else dummy,
                               kw["pre_weight"] if kw["pre_weight"] is not None else dummy,
                               kw["alpha"] if kw["alpha"] is not None else dummy,
                               kw["beta"] if kw["beta"] is not None else dummy, kw["post_eps"], kw["pre_eps"], H=H,
                               POST_INPUT_SCALE=kw["post_norm_input_scale"], GATE=kw["alpha"] is not None,
                               GATE_PER_CHANNEL=kw["alpha"] is not None and kw["alpha"].numel() == H,
                               HAS_POST_WEIGHT=kw["post_weight"] is not None, HAS_PRE_WEIGHT=kw["pre_weight"]
                               is not None, PRE_NORM_BF16=kw["pre_norm_bf16"], PINNED=pinned, num_warps=8, num_stages=1)
    return out, new_stream, (fp8 if kw["fp8_out"] else None), (scale if kw["fp8_out"] else None)


def _branch(x, weight):
    """tlx.ops.mm partial, then the rank-ordered FP32 sum of the gathered partials rounded to BF16."""
    import torch.distributed as dist

    part = ops.mm(x, weight.t())
    parts = [torch.empty_like(part) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, part)
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc.bfloat16()


def _reference(x, weight, stream, kw):
    """The chain: mm partial, rank-ordered all-reduce, the row-kernel boundary (always with the FP8 copy: the
    compiler picks the row kernel's layout from the whole kernel, and the one with the FP8 copy, as served, sums in the
    op's order)."""
    return _boundary(_branch(x, weight), stream, kw)


def _bits(t):
    return None if t is None else t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t


def _assert_bitwise(got, want, what):
    assert len(got) == len(want), what
    for name, g, w in zip(("out", "new_stream", "out_fp8", "out_scale"), got, want):
        assert (g is None) == (w is None), (what, name)
        if g is not None:
            bad = int((_bits(g) != _bits(w)).sum())
            assert bad == 0, f"{what}: {name} differs in {bad} elements"


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn(worker, world, *args):
    if torch.cuda.is_initialized():
        here = str(pathlib.Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.append(here)
        worker = getattr(importlib.import_module(pathlib.Path(__file__).stem), worker.__name__)
        mp.set_forkserver_preload(["torch", "triton"])
        method = "forkserver"
    else:
        method = "fork"
    context = mp.start_processes(worker, args=(world, _free_port(), *args), nprocs=world, join=False,
                                 start_method=method)
    deadline = time.monotonic() + _SPAWN_TIMEOUT_SECONDS
    try:
        while not context.join(timeout=max(deadline - time.monotonic(), 1), grace_period=5):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{worker.__name__} exceeded {_SPAWN_TIMEOUT_SECONDS} s")
    except BaseException:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        raise


def _init(rank, world, port):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=10))


def _run(shape, variant, rank, seed, workspace, **extra):
    x, weight, stream, kw = _inputs(shape, variant, rank, seed)
    got = ops.mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, **kw, **extra)
    return got, (x, weight, stream, kw)


def _worker(rank, world, port):
    import torch.distributed as dist

    _init(rank, world, port)
    try:
        # Setup outside the envelope raises on every rank before it allocates.
        for H, route in ((2048, False), (4096, True)):
            with pytest.raises(InvalidInput, match="envelope"):
                ops.mm_all_reduce_norm_residual_norm_workspace(H, route=route)
        workspaces = {H: ops.mm_all_reduce_norm_residual_norm_workspace(H) for H in (4096, 8192)}
        # The served boundary at every row count 1-64 (both row blocks, odd counts), the registered shapes, then every
        # boundary variant on a few row counts; the calls of different widths run back to back on the same counters.
        cases = [(MmAllReduceNormResidualNormShape(t, 8192, 1024), _SERVED) for t in range(1, 65)]
        cases += [(s, _SERVED) for s in CORRECTNESS_SHAPES if s.H == 4096]
        cases += [(MmAllReduceNormResidualNormShape(t, H, K), v)
                  for t, H, K in ((1, 8192, 1024), (19, 8192, 1024), (64, 8192, 1024), (5, 4096, 1024), (37, 4096, 512))
                  for v in _VARIANTS[1:]]
        cases += [(MmAllReduceNormResidualNormShape(t, 4096, 1024), _SERVED) for t in (37, 64)]
        cases += [(MmAllReduceNormResidualNormShape(t, H, K), v)
                  for t, H, K in ((64, 4096, 1024), )
                  for v in _VARIANTS[1:]]
        for i, (shape, variant) in enumerate(cases):
            got, inputs = _run(shape, variant, rank, 100 + i, workspaces[shape.H])
            _assert_bitwise(got, _reference(*inputs), f"{shape} {variant}")
            if variant["fp8"] and shape.tokens in (1, 19, 37, 64):
                # The FP8 copy does not change the other outputs.
                x, weight, stream, kw = inputs
                plain = ops.mm_all_reduce_norm_residual_norm(x, weight, stream, workspaces[shape.H],
                                                             **dict(kw, fp8_out=False))
                _assert_bitwise(plain[:2] + (None, None), got[:2] + (None, None), f"{shape} without FP8 copy")
        # The served row kernel, left to the compiler, rounds as the pinned one for the served boundary (and wherever
        # the squares are exact): the op matches the chain as it runs.
        for variant in (_SERVED, _VARIANTS[1], _VARIANTS[2], _VARIANTS[5]):
            x, weight, stream, kw = _inputs(MmAllReduceNormResidualNormShape(64, 8192, 1024), variant, rank, 300)
            branch = _branch(x, weight)
            _assert_bitwise(_boundary(branch, stream, kw, pinned=False), _boundary(branch, stream, kw),
                            f"row kernel contraction {variant}")
        # Calls without a host sync in between, then one check of all.
        seq = [MmAllReduceNormResidualNormShape(t, 8192, 1024) for t in (24, 64, 1, 17, 64, 33, 2, 24)]
        outs = [_run(s, _SERVED, rank, 500 + i, workspaces[8192]) for i, s in enumerate(seq)]
        for (got, inputs), s in zip(outs, seq):
            _assert_bitwise(got, _reference(*inputs), f"sequence {s}")
        # Counters around 2^31 and 2^32, with a late rank each call.
        for start in (2**31 - 2, 2**32 - 2):
            torch.cuda.synchronize()
            dist.barrier()
            workspaces[8192].cnt.fill_(start)
            for i, t in enumerate((24, 64, 40, 1)):
                if rank == i % world:
                    torch.cuda._sleep(20_000_000)
                got, inputs = _run(MmAllReduceNormResidualNormShape(t, 8192, 1024), _SERVED, rank, 600 + i,
                                   workspaces[8192])
                _assert_bitwise(got, _reference(*inputs), f"counter {start} T={t}")
        assert int(workspaces[8192].err.item()) == 0 and int(workspaces[4096].err.item()) == 0
        _first_launch_barrier_once(rank, workspaces[8192])
        _replay(rank, world, workspaces[8192])
        _fault_checks(rank, workspaces[8192])
        for ws in workspaces.values():
            ws.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _first_launch_barrier_once(rank, workspace):
    """The launcher barriers the group only before the first launch of a variant: calls with new tensors of a variant
    already launched do not barrier (a barrier keyed on the tensors would run on every call), and a variant that
    differs only in a constexpr barriers once (one keyed on a coarser key would skip it)."""
    import torch.distributed as dist

    count = [0]
    barrier = dist.barrier

    def counting(*args, **kwargs):
        count[0] += 1
        return barrier(*args, **kwargs)

    dist.barrier = counting
    try:
        for i in range(3):
            _run(MmAllReduceNormResidualNormShape(24, 8192, 1024), _SERVED, rank, 650 + i, workspace)
        torch.cuda.synchronize()
        assert count[0] == 0, f"{count[0]} host barriers in 3 calls of a launched variant"
        # A variant that differs only in a constexpr (the timeout) barriers once.
        for i in range(3):
            _run(MmAllReduceNormResidualNormShape(24, 8192, 1024), _SERVED, rank, 660 + i, workspace, timeout_s=7.0)
        torch.cuda.synchronize()
        assert count[0] == 1, f"{count[0]} host barriers in 3 calls of a new timeout variant"
    finally:
        dist.barrier = barrier


def _replay(rank, world, workspace):
    """One CUDA graph with calls at two widths, replayed with new inputs copied in and a random late rank: bitwise
    against eager calls on the same inputs every time."""
    import torch.distributed as dist

    shapes = [MmAllReduceNormResidualNormShape(24, 8192, 1024), MmAllReduceNormResidualNormShape(64, 8192, 1024)]
    fixed = [_inputs(s, _SERVED, rank, 700 + k) for k, s in enumerate(shapes)]
    # New rows and streams each set; the weights and boundary parameters are those captured.
    sets = []
    for j in range(3):
        per = []
        for k, s in enumerate(shapes):
            x, _, st, _ = _inputs(s, _SERVED, rank, 710 + 10 * j + k)
            per.append((x, fixed[k][1], st, fixed[k][3]))
        sets.append(per)
    want = [[ops.mm_all_reduce_norm_residual_norm(x, w, st, workspace, **kw) for x, w, st, kw in per] for per in sets]
    want = [[tuple(t.clone() if t is not None else None for t in o) for o in per] for per in want]
    bufs = [(x.clone(), w, st.clone(), kw) for x, w, st, kw in sets[0]]
    outs = [ops.mm_all_reduce_norm_residual_norm(x, w, st, workspace, **kw) for x, w, st, kw in bufs]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for (x, w, st, kw), o in zip(bufs, outs):
            ops.mm_all_reduce_norm_residual_norm(x, w, st, workspace, **kw, out=o[0], new_stream=o[1], out_fp8=o[2],
                                                 out_scale=o[3])
    rng = random.Random(1234)
    for rep in range(20):
        j = rep % len(sets)
        for (xb, _, sb, _), (x, _, st, _) in zip(bufs, sets[j]):
            xb.copy_(x)
            sb.copy_(st)
        torch.cuda.synchronize()
        dist.barrier()
        if rank == rng.randrange(world):
            time.sleep(rng.uniform(0.0005, 0.003))
        graph.replay()
        torch.cuda.synchronize()
        for o, w_ in zip(outs, want[j]):
            _assert_bitwise(o, w_, f"replay {rep}")
    assert int(workspace.err.item()) == 0


_MARK = -0x5A5A  # int16 bits of a BF16 NaN that the op never stores


def _fault_checks(rank, workspace):
    """Through the kernel-level entry point, trap off. A dropped partial (rank 0's CTA 0 never sends it), under the
    poll bound and under timeout_s: every rank's error word is set within the bound instead of a hang; calls that
    start with it set return at once and store nothing; after reset() a call on new inputs (so a word left over from
    the faulted calls would show) is exact. Then one CTA's wait gives up while every input exists (rank 0's first
    reducer polls a buffer no rank writes): no rank stores a boundary output built from its missing words. Each fault
    runs twice, timed the second time (the first compiles its variant), and the poll-bound ones ten times more: a
    CTA's waves see the error word land at different polls and must still leave their wait together."""
    import torch.distributed as dist

    shape = MmAllReduceNormResidualNormShape(24, 8192, 1024)
    x, weight, stream, kw = _inputs(shape, _SERVED, rank, 800)
    T, H, _ = shape

    def call(**more):
        out = torch.full((T, H), _MARK, dtype=torch.int16, device=x.device).view(torch.bfloat16)
        new_stream = torch.full((T, H), _MARK, dtype=torch.int32, device=x.device).view(torch.float32)
        out_fp8 = torch.full((T, H), 0x7F, dtype=torch.uint8, device=x.device).view(torch.float8_e4m3fn)
        out_scale = torch.full((T, ), _MARK, dtype=torch.int32, device=x.device).view(torch.float32)
        impl.mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, **kw, out=out, new_stream=new_stream,
                                              out_fp8=out_fp8, out_scale=out_scale, trap=False, **more)
        return out, new_stream, out_fp8, out_scale

    def untouched(out, new_stream, out_fp8, out_scale):
        return (bool((out.view(torch.int16) == _MARK).all()) and bool((new_stream.view(torch.int32) == _MARK).all())
                and bool((out_fp8.view(torch.uint8) == 0x7F).all()) and bool(
                    (out_scale.view(torch.int32) == _MARK).all()))

    cases = [(1, dict(max_spins=1 << 12, timeout_s=None), timed) for timed in (False, True)]
    cases += [(1, dict(timeout_s=0.5), timed) for timed in (False, True)]
    cases += [(2, dict(timeout_s=0.5), timed) for timed in (False, True)]
    cases += [(fault, dict(max_spins=1 << 12, timeout_s=None), False) for fault in (1, 2) for _ in range(5)]
    for fault, bound, timed in cases:
        start = time.monotonic()
        got = call(fault=fault, **bound)
        torch.cuda.synchronize()
        # Every rank's launch has ended (the error words the others raised have landed).
        dist.barrier()
        assert int(workspace.err.item()) == 1, (fault, bound, "the failure did not reach every rank")
        assert not timed or time.monotonic() - start < 30, (fault, bound)
        assert untouched(*got), (fault, bound, "a boundary row stored outputs built from a failed CTA's words")
        # Calls with the error word set return at once and store nothing.
        start = time.monotonic()
        for _ in range(3):
            assert untouched(*call(**bound))
        torch.cuda.synchronize()
        assert int(workspace.err.item()) == 1 and (not timed or time.monotonic() - start < 5), (fault, bound)
        dist.barrier()
        workspace.reset()
        assert int(workspace.err.item()) == 0
        got, inputs = _run(shape, _SERVED, rank, 801 + timed, workspace)
        _assert_bitwise(got, _reference(*inputs), f"after reset {fault} {bound}")


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
@pytest.mark.parametrize("world", [2, 4, 8])
def test_matches_chain(world):
    _spawn(_worker, world)


def _stress_worker(rank, world, port, replays):
    import torch.distributed as dist

    _init(rank, world, port)
    LAYERS = 8
    try:
        ws = ops.mm_all_reduce_norm_residual_norm_workspace(8192, route=True)
        route = _route_operands(torch.device("cuda", rank))
        # Two graphs without the route, one with it on alternate calls.
        graphs_widths = (((1, 17, 24, 32, 33, 48, 63, 64), ()), ((64, 2, 40, 16, 56, 8, 31, 64), ()),
                         ((24, 64, 17, 64, 40, 1, 33, 48), (0, 2, 4, 6)))
        weights = [
            _inputs(MmAllReduceNormResidualNormShape(1, 8192, 1024), _SERVED, rank, 900 + i)[1] for i in range(LAYERS)
        ]
        kw = _inputs(MmAllReduceNormResidualNormShape(1, 8192, 1024), _SERVED, rank, 900)[3]

        def layers(inputs, routed, outs=None):
            # Calls of different widths back to back on one workspace, as the layers of a decoder make them.
            got = []
            for i, (x, stream) in enumerate(inputs):
                o = outs[i] if outs is not None else (None, ) * 4
                got.append(
                    ops.mm_all_reduce_norm_residual_norm(x, weights[i], stream, ws, **kw, out=o[0], new_stream=o[1],
                                                         out_fp8=o[2], out_scale=o[3], timeout_s=20.0,
                                                         route=route if i in routed else None))
            return got

        # Each graph replays one of three input sets, copied into its inputs before the replay, so a word read from
        # an earlier call of the same layer gives a wrong row. The eager results are checked against the chain once.
        cases = []
        for g, (widths, routed) in enumerate(graphs_widths):
            variants = []
            for v in range(3):
                inputs = []
                for i, t in enumerate(widths):
                    x, _, stream, _ = _inputs(MmAllReduceNormResidualNormShape(t, 8192, 1024), _SERVED, rank,
                                              1000 + 100 * g + 10 * v + i)
                    inputs.append((x, stream))
                variants.append(inputs)
            wants = []
            for inputs in variants:
                got = layers(inputs, routed)
                for i, ((x, stream), o) in enumerate(zip(inputs, got)):
                    if i in routed:
                        _assert_route_bitwise(o, _route_reference((x, weights[i], stream, kw), route),
                                              f"stress eager {g} {i}")
                    else:
                        _assert_bitwise(o, _reference(x, weights[i], stream, kw), f"stress eager {g} {i}")
                wants.append([tuple(t.clone() for t in o) for o in got])
            static = [(x.clone(), s.clone()) for x, s in variants[0]]
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = layers(static, routed)
            cases.append((graph, static, variants, outs, wants))
        torch.cuda.synchronize()
        assert int(ws.err.item()) == 0
        # The replays start just below 2^31 calls of the counters and cross it, and at half the replays 2^32.
        for start in (2**31 - 200, 2**32 - 200):
            torch.cuda.synchronize()
            dist.barrier()
            ws.cnt.fill_(start)
            torch.cuda.synchronize()
            dist.barrier()
            # Replays back to back without a host barrier; random ranks start each replay late (a device-side
            # delay), so ranks are early and late in both directions. Every output row of every call is compared.
            rng = random.Random(4243 + start)
            bad = torch.zeros((), dtype=torch.int64, device="cuda")
            for _ in range(replays // 2):
                graph, static, variants, outs, wants = cases[rng.randrange(len(cases))]
                v = rng.randrange(len(variants))
                for (xd, sd), (xs, ss) in zip(static, variants[v]):
                    xd.copy_(xs)
                    sd.copy_(ss)
                delays = [rng.randrange(200_000) if rng.random() < 0.3 else 0 for _ in range(world)]
                if delays[rank]:
                    torch.cuda._sleep(delays[rank])
                graph.replay()
                for got, want in zip(outs, wants[v]):
                    for a, b in zip(got, want):
                        bad += (_bits(a) != _bits(b)).reshape(a.shape[0], -1).any(1).sum()
            torch.cuda.synchronize()
            assert int(bad.item()) == 0, f"{int(bad.item())} wrong rows in {replays // 2 * LAYERS} calls on rank {rank}"
            assert int(ws.err.item()) == 0
            assert int(ws.cnt.min().item()) == int(ws.cnt.max().item()) == start + replays // 2 * LAYERS
        del cases
        ws.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
def test_replay_stress():
    # Rare cross-CTA races show up only over many calls: 104,000 calls (a sixth of them with the route) in graph
    # replays of widths 1-64 with random late ranks and inputs that change from replay to replay, across 2^31 and 2^32
    # calls of the counters.
    _spawn(_stress_worker, 8, 13000)


@triton.jit
def _reference_split_mm(A, B, OUT, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """OUT[s] = A[:, K s / 4 : K (s + 1) / 4] @ B[:, same].T in FP32 for the 4 K splits s: one accumulation in K
    order (the bits of any K-sequential GEMM with the same matrix instructions)."""
    pn, s, pm = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(s * (K // 4), (s + 1) * (K // 4), BK):
        a = tl.load(A + m[:, None] * K + k0 + kk[None, :], mask=m[:, None] < M, other=0.0)
        b = tl.load(B + n[None, :].to(tl.int64) * K + k0 + kk[:, None])
        acc = tl.dot(a, b, acc)
    tl.store(OUT + s * M * N + m[:, None] * N + n[None, :], acc, mask=m[:, None] < M)


@triton.jit
def _reference_pool_norm(PP, XS, WSC, NORM, Y, M, EPS: tl.constexpr):
    """The joint epilogue's pooled row (split sums in order, row and channel scales, BF16) and its RMSNorm, with the
    row sum in its 4-warp layout (8 contiguous elements a lane, 2 repetitions 2048 apart)."""
    row = tl.program_id(0)
    lay: tl.constexpr = tlx.layout(shape=((64, 4), (8, 2)), stride=((8, 512), (1, 2048)))
    c = tlx.require_layout(tl.arange(0, 4096), lay)
    value = tl.load(PP + row * 4096 + c)
    for s in tl.static_range(1, 4):
        value += tl.load(PP + (s * M + row) * 4096 + c)
    full = (value * tl.load(XS + row) * tl.load(WSC + c)).to(tl.bfloat16).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(full * full, axis=0) / 4096 + EPS)
    tl.store(Y + row * 4096 + c, full * rstd * tl.load(NORM + c).to(tl.float32))


@triton.jit
def _reference_top8(RP, BIAS, SCORES, IDS, M, MULT: tl.constexpr, SCALE: tl.constexpr):
    """The joint epilogue's top-8 of 4 rows: logit = high + low, each (s0 + s2) + (s1 + s3) of the K-split parts; the
    8 largest sigmoid(MULT logit) + bias by iterative argmax (lowest expert on ties), scores times SCALE / sum."""
    lay: tl.constexpr = tlx.layout(shape=((64, 4), (4, )), stride=((4, 256), (1, )))
    rr = 4 * tl.program_id(0) + tl.arange(0, 4)
    rc = tl.minimum(rr, M - 1)
    nn = tlx.require_layout(tl.broadcast_to(tl.arange(0, 256)[None, :], (4, 256)), lay)
    hp = RP + rc[:, None] * 512 + nn
    st = M * 512
    high = (tl.load(hp) + tl.load(hp + 2 * st)) + (tl.load(hp + st) + tl.load(hp + 3 * st))
    low = (tl.load(hp + 256) + tl.load(hp + 256 + 2 * st)) + (tl.load(hp + 256 + st) + tl.load(hp + 256 + 3 * st))
    scores = tl.sigmoid((high + low) * MULT)
    biased = scores + tl.load(BIAS + nn)
    slots = tl.arange(0, 8)
    ids = tl.full((4, 8), 0, tl.int32)
    selected = tl.full((4, 8), 0, tl.float32)
    denominator = tl.full((4, ), 0, tl.float32)
    for k in tl.static_range(8):
        idx = tl.argmax(biased, axis=1)
        hit = nn == idx[:, None]
        score = tl.sum(tl.where(hit, scores, 0), axis=1)
        denominator += score
        biased = tl.where(hit, -float("inf"), biased)
        ids = tl.where(slots[None, :] == k, idx[:, None], ids)
        selected = tl.where(slots[None, :] == k, score[:, None], selected)
    om = (rr < M)[:, None] & (slots[None, :] >= 0)
    tl.store(IDS + rr[:, None] * 8 + slots[None, :], ids, mask=om)
    tl.store(SCORES + rr[:, None] * 8 + slots[None, :], selected * (SCALE / (denominator[:, None] + 1e-15)), mask=om)


def _route_operands(device, multiplier=0.17677669529663687, scale=1.0):
    """The routing weights of one MoE layer (the same on every rank): an FP8 pooler with channel scales, FP32 router
    weights as BF16 high / low rows, the expert bias and the pre-expert norm weight; by default the logit multiplier
    and score scale of a served model (1 / sqrt(32) and 1)."""
    g = torch.Generator().manual_seed(4321)
    wq = (torch.randn(4096, 8192, generator=g) * 0.25).to(torch.float8_e4m3fn)
    wsc = 0.002 + 0.002 * torch.rand(4096, generator=g)
    router = torch.randn(256, 8192, generator=g) * 0.02
    high = router.bfloat16()
    low = (router - high.float()).bfloat16()
    bias = 0.01 * torch.randn(256, generator=g)
    norm = (1.0 + 0.1 * torch.randn(4096, generator=g)).bfloat16()
    to = (lambda t: t.to(device))
    return dict(pooler_fp8=(to(wq), to(wsc)), router=to(torch.cat([high, low])), bias=to(bias), norm_weight=to(norm),
                multiplier=multiplier, scale=scale, eps=1e-5)


def _reference_route(out, out_fp8, out_scale, route):
    """The FP8 joint router / pooler and its epilogue on the boundary's outputs: (expert input, scores, ids)."""
    T = out.shape[0]
    dev = out.device
    wq, wsc = route["pooler_fp8"]
    pp = torch.empty(4, T, 4096, device=dev)
    rp = torch.empty(4, T, 512, device=dev)
    _reference_split_mm[(4096 // 32, 4, triton.cdiv(T, 32))](out_fp8, wq, pp, T, 4096, K=8192, BM=32, BN=32, BK=256,
                                                             num_warps=4, num_stages=1, matrix_instr_nonkdim=16)
    _reference_split_mm[(512 // 32, 4, triton.cdiv(T, 16))](out, route["router"], rp, T, 512, K=8192, BM=16, BN=32,
                                                            BK=128, num_warps=4, num_stages=1, matrix_instr_nonkdim=16)
    y = torch.empty(T, 4096, dtype=torch.bfloat16, device=dev)
    scores = torch.empty(T, 8, device=dev)
    ids = torch.empty(T, 8, dtype=torch.int32, device=dev)
    _reference_pool_norm[(T, )](pp, out_scale, wsc, route["norm_weight"], y, T, EPS=route["eps"], num_warps=4)
    _reference_top8[(triton.cdiv(T, 4), )](rp, route["bias"], scores, ids, T, MULT=route["multiplier"],
                                           SCALE=route["scale"], num_warps=4)
    return y, scores, ids


def _assert_route_bitwise(got, want, what):
    _assert_bitwise(got[:4], want[:4], what)
    for name, g, w in zip(("expert_input", "scores", "ids"), got[4:], want[4:]):
        bad = int((g != w).sum())
        assert bad == 0, f"{what}: {name} differs in {bad} elements"


def _run_route(T, rank, seed, workspace, route, variant=_SERVED, **extra):
    x, weight, stream, kw = _inputs(MmAllReduceNormResidualNormShape(T, 8192, 1024), variant, rank, seed)
    got = ops.mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, **dict(kw, fp8_out=True), route=route,
                                               **extra)
    return got, (x, weight, stream, dict(kw, fp8_out=True))


def _route_reference(inputs, route):
    want = _reference(*inputs)
    return want + _reference_route(want[0], want[2], want[3], route)


def _route_worker(rank, world, port):
    import torch.distributed as dist

    _init(rank, world, port)
    try:
        workspace = ops.mm_all_reduce_norm_residual_norm_workspace(8192, route=True)
        route = _route_operands(torch.device("cuda", rank))
        # Every row count 1-64 (both row blocks, odd counts), then the other boundary variants on a few.
        for t in range(1, 65):
            got, inputs = _run_route(t, rank, 900 + t, workspace, route)
            _assert_route_bitwise(got, _route_reference(inputs, route), f"route T={t}")
        for i, (t, variant) in enumerate((t, v) for t in (3, 40) for v in _VARIANTS[1:]):
            got, inputs = _run_route(t, rank, 980 + i, workspace, route, variant)
            _assert_route_bitwise(got, _route_reference(inputs, route), f"route T={t} {variant}")
        # Another multiplier and scale (a multiplier of 1 is folded away).
        other = _route_operands(torch.device("cuda", rank), multiplier=1.0, scale=2.5)
        for i, t in enumerate((1, 24, 64)):
            got, inputs = _run_route(t, rank, 940 + i, workspace, other)
            _assert_route_bitwise(got, _route_reference(inputs, other), f"route multiplier 1 T={t}")
        # Calls without a host sync in between, with and without the route on the same counters.
        seq = ((24, True), (64, False), (1, True), (17, True), (64, True), (33, False), (40, True), (2, False))
        outs = [(_run_route(t, rank, 950 + i, workspace, route if r else None), r) for i, (t, r) in enumerate(seq)]
        for i, ((got, inputs), r) in enumerate(outs):
            if r:
                _assert_route_bitwise(got, _route_reference(inputs, route), f"route sequence {i}")
            else:
                _assert_bitwise(got, _reference(*inputs), f"route sequence {i}")
        # Counters around 2^31 and 2^32 (the row tags are the counts plus one), with a late rank each call.
        for start in (2**31 - 2, 2**32 - 2):
            torch.cuda.synchronize()
            dist.barrier()
            workspace.cnt.fill_(start)
            for i, t in enumerate((24, 64, 40, 1)):
                if rank == i % world:
                    torch.cuda._sleep(20_000_000)
                got, inputs = _run_route(t, rank, 960 + i, workspace, route)
                _assert_route_bitwise(got, _route_reference(inputs, route), f"route counter {start} T={t}")
        assert int(workspace.err.item()) == 0
        _route_ties(rank, workspace)
        _route_replay(rank, world, workspace, route)
        _route_fault(rank, workspace, route)
        workspace.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _route_replay(rank, world, workspace, route):
    """A CUDA graph with route calls at two widths, replayed with new inputs and a random late rank: bitwise against
    eager calls on the same inputs every time."""
    import torch.distributed as dist

    widths = (24, 64)
    sets = [[
        _inputs(MmAllReduceNormResidualNormShape(t, 8192, 1024), _SERVED, rank, 960 + 10 * j + k)
        for k, t in enumerate(widths)
    ]
            for j in range(3)]
    # The weights and boundary parameters stay those of the first set.
    sets = [[(x, sets[0][k][1], st, sets[0][k][3]) for k, (x, _, st, _) in enumerate(per)] for per in sets]
    want = [[ops.mm_all_reduce_norm_residual_norm(x, w, st, workspace, **kw, route=route)
             for x, w, st, kw in per]
            for per in sets]
    want = [[tuple(t.clone() for t in o) for o in per] for per in want]
    bufs = [(x.clone(), w, st.clone(), kw) for x, w, st, kw in sets[0]]
    for x, w, st, kw in bufs:
        ops.mm_all_reduce_norm_residual_norm(x, w, st, workspace, **kw, route=route)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = [ops.mm_all_reduce_norm_residual_norm(x, w, st, workspace, **kw, route=route) for x, w, st, kw in bufs]
    rng = random.Random(4321)
    for rep in range(20):
        j = rep % len(sets)
        for (xb, _, sb, _), (x, _, st, _) in zip(bufs, sets[j]):
            xb.copy_(x)
            sb.copy_(st)
        torch.cuda.synchronize()
        dist.barrier()
        if rank == rng.randrange(world):
            time.sleep(rng.uniform(0.0005, 0.003))
        graph.replay()
        torch.cuda.synchronize()
        for o, w_ in zip(outs, want[j]):
            _assert_route_bitwise(o, w_, f"route replay {rep}")
    assert int(workspace.err.item()) == 0


class _MarkedEmpty:
    """``torch`` for the launcher of one call, with every tensor it allocates (all outputs) filled with 0x7F bytes."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def empty(*args, **kwargs):
        t = torch.empty(*args, **kwargs)
        t.view(torch.uint8).fill_(0x7F)
        return t


def _marked(t, rows=None):
    """Whether the 0x7F marker is untouched in ``t`` (in ``rows`` of it if given)."""
    t = t if rows is None else t[rows]
    return bool((t.contiguous().view(torch.uint8) == 0x7F).all())


def _route_fault(rank, workspace, route):
    """Through the kernel-level entry point, trap off, every output filled with a marker. A dropped partial on a route
    call: every wait downstream of it gives up instead of hanging, every rank's error word is set, and no output is
    stored on any rank. Then one route CTA of rank 0 gives up while every input exists: its first top-8 CTA (3) or its
    first norm CTA (5) waits in a buffer no rank writes, or its first pooler split-3 unit waits for rows no unit writes
    (4); the failed CTA stores none of its outputs (and with 4 no rank stores an expert input row, as they all wait for
    the missing pooled columns), every other output is stored. Calls that start with the error word set store nothing;
    after reset() route calls are exact again."""
    import torch.distributed as dist

    T = 40
    x, weight, stream, kw = _inputs(MmAllReduceNormResidualNormShape(T, 8192, 1024), _SERVED, rank, 990)

    def call(**more):
        impl.torch = _MarkedEmpty()
        try:
            return impl.mm_all_reduce_norm_residual_norm(x, weight, stream, workspace, **kw, trap=False, route=route,
                                                         timeout_s=0.5, **more)
        finally:
            impl.torch = torch

    for fault, timed in ((1, False), (1, True), (3, False), (3, True), (4, False), (5, False)):
        start = time.monotonic()
        got = call(fault=fault)
        torch.cuda.synchronize()
        dist.barrier()
        assert int(workspace.err.item()) == 1, (fault, "the failure did not reach every rank")
        assert not timed or time.monotonic() - start < 30
        boundary, expert_input, scores, ids = got[:4], got[4], got[5], got[6]
        if fault == 1:
            assert all(_marked(t) for t in got), "an output was stored without its inputs"
        else:
            assert not any(_marked(t, slice(2, None)) for t in boundary), (fault, "a boundary row was not stored")
            first = rank == 0 and fault in (3, 5)
            failed_rows = {3: (scores, ids), 5: (expert_input, )}.get(fault, ()) if rank == 0 else ()
            for t in failed_rows:
                assert _marked(t, slice(0, 2)), (fault, "the failed CTA stored outputs built from missing words")
            for t in (scores, ids, expert_input):
                if any(t is u for u in failed_rows) or (fault == 4 and t is expert_input):
                    continue
                assert not _marked(t, slice(2 if first else 0, None)), (fault,
                                                                        "a CTA with all its inputs did not store")
            if fault == 4:
                assert _marked(expert_input), "an expert input row was stored without its pooled columns"
        start = time.monotonic()
        assert all(_marked(t) for t in call()), "a call that started with the error word set stored an output"
        torch.cuda.synchronize()
        assert int(workspace.err.item()) == 1 and (not timed or time.monotonic() - start < 5)
        dist.barrier()
        workspace.reset()
        assert int(workspace.err.item()) == 0
        got, inputs = _run_route(T, rank, 991 + timed, workspace, route)
        _assert_route_bitwise(got, _route_reference(inputs, route), f"route after reset {fault}")


def _route_ties(rank, workspace):
    """Zero router weights and bias: every logit is 0 and every expert ties, so the top 8 are experts 0-7 in order."""
    route = _route_operands(torch.device("cuda", rank))
    route["router"] = torch.zeros_like(route["router"])
    route["bias"] = torch.zeros_like(route["bias"])
    got, inputs = _run_route(24, rank, 995, workspace, route)
    want = _route_reference(inputs, route)
    _assert_route_bitwise(got, want, "route ties")
    assert torch.equal(got[6].cpu(), torch.arange(8, dtype=torch.int32).expand(24, 8))


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
@pytest.mark.parametrize("world", [2, 4, 8])
def test_route_matches_chain(world):
    _spawn(_route_worker, world)


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
@pytest.mark.parametrize("world", [2, 4])
def test_replay_stress_small_worlds(world):
    # The route's roles run in passes at 2 ranks and in one pass at 4: 32,000 calls of the same graphs.
    _spawn(_stress_worker, world, 4000)
