"""``tlx.ops.tpmoe_mxfp4`` on gfx950: the one-launch MoE block of tensor-parallel MXFP4 experts."""

from __future__ import annotations

import functools
import importlib
import os
import pathlib
import socket
import sys
import time
from datetime import timedelta

import pytest
import torch
import torch.multiprocessing as mp
import triton
import triton.language as tl

from triton._internal_testing import is_hip_cdna4
from triton.tlx import ops
from triton.tlx.ops import InvalidInput
from triton.tlx.ops._catalog import CATALOG
import triton.language.extra.tlx as tlx
from triton.tlx.ops.kernels.collectives.all_reduce.gfx950 import clock
from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4.gfx950 import (_mids_quant, _peek, _respin, _routing)

_SPAWN_TIMEOUT_SECONDS = 1800
H = 4096
EXPERTS = 64
TOPK = 8
EPS = 1e-6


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
    spec = next(s for s in CATALOG if s.op == "tpmoe_mxfp4" and s.arch == "gfx950")
    assert spec.dtypes == frozenset({"bfloat16"}) and not spec.supports_backward
    assert spec.accepts(dict(T=64, H=4096, topk=8, experts=256, world=8))
    assert spec.accepts(dict(T=1, H=4096, topk=1, experts=32, world=2))
    assert not spec.accepts(dict(T=65, H=4096, topk=8, experts=256, world=8))
    assert not spec.accepts(dict(T=1, H=8192, topk=8, experts=256, world=8))
    assert not spec.accepts(dict(T=1, H=4096, topk=8, experts=512, world=8))
    assert not spec.accepts(dict(T=1, H=4096, topk=9, experts=256, world=8))
    assert not spec.accepts(dict(T=1, H=4096, topk=8, experts=96, world=8))
    assert not spec.accepts(dict(T=1, H=4096, topk=8, experts=256, world=6))
    for name in ("tpmoe_mxfp4", "tpmoe_mxfp4_workspace", "tpmoe_mxfp4_prepare_weights"):
        assert name in ops.__all__


class _Workspace:
    world = 8
    closed = False
    mid_ptrs = None
    K = H
    device = torch.device("cpu")


def test_rejects_bad_inputs():
    x = torch.zeros(2, H, dtype=torch.bfloat16)
    ids = torch.zeros(2, TOPK, dtype=torch.int32)
    wts = torch.zeros(2, TOPK)
    w13 = torch.zeros(4, 2 * H // 8, H // 2, dtype=torch.uint8)
    s13 = torch.zeros(4, H // 512, 2 * H // 8, 16, dtype=torch.uint8)
    w2 = torch.zeros(4, H // 8, H // 2, dtype=torch.uint8)
    s2 = torch.zeros(4, H // 512, H // 8, 16, dtype=torch.uint8)
    good = dict(x=x, topk_ids=ids, topk_weights=wts, w13=w13, w13_scale=s13, w2=w2, w2_scale=s2, workspace=_Workspace())
    for kw in (dict(x=x.float()), dict(topk_ids=ids.long()), dict(topk_weights=wts.double()), dict(w13=w13[:, :8]),
               dict(w2_scale=s2[:, :1]), dict(w13_scale=s13.to(torch.int32)), dict(w2_scale=s2.to(torch.int32)),
               dict(x=torch.zeros(2, 2048, dtype=torch.bfloat16))):
        args = dict(good)
        args.update(kw)
        with pytest.raises(InvalidInput):
            ops.tpmoe_mxfp4(**args)
    with pytest.raises(InvalidInput, match="gain_center"):
        ops.tpmoe_mxfp4(**good, gain_center=1.0)
    with pytest.raises(InvalidInput, match="mids_quant"):
        ops.tpmoe_mxfp4(**good, mids_quant="fp32")
    with pytest.raises(InvalidInput, match="accumulate"):
        ops.tpmoe_mxfp4(**good, accumulate="fp64")
    with pytest.raises(InvalidInput, match="workspace"):
        ops.tpmoe_mxfp4(**dict(good, workspace=object()))


def _allowed_global(val):
    """What Triton's code generator accepts as a global read without ``allow_non_constexpr_globals``."""
    return isinstance(val, (tl.constexpr, tl.dtype)) or getattr(val, "__module__", "").startswith("triton.language")


@pytest.mark.parametrize("module", ["tpmoe_mxfp4", "moe_finalize_sharded", "moe_mxfp4_mids_all_gather", "all_reduce"])
def test_kernels_read_only_constexpr_globals(module):
    """Upstream Triton raises NameError for a non-constexpr global read in a kernel. fbcode's Triton enables
    ``allow_non_constexpr_globals`` when it is imported, so a GPU test here compiles such a kernel without error."""
    from triton.runtime.jit import JITFunction

    path = "collectives.all_reduce" if module == "all_reduce" else f"collectives.fused.{module}"
    mod = importlib.import_module(f"triton.tlx.ops.kernels.{path}.gfx950")
    kernels = [v for v in vars(mod).values() if isinstance(v, JITFunction) and v.__module__ == mod.__name__]
    assert kernels
    for fn in kernels:
        fn.cache_key  # noqa: B018 (records the globals read by fn and by every function it calls)
        bad = {name: val for (name, _), (val, _) in fn.used_global_vals.items() if not _allowed_global(val)}
        assert not bad, (fn.__name__, bad)


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _e2m1_codes(q):
    """fp32 values already divided by their group scale -> E2M1 codes (RNE, saturating), in torch."""
    mag = q.abs()
    grid = torch.tensor(_E2M1, device=q.device)
    d = (mag[..., None] - grid).abs()
    cand = (d == d.min(-1, keepdim=True).values).float()
    code = (cand * (1 + (torch.arange(8, device=q.device) % 2 == 0).float())).argmax(-1)
    code = torch.where(mag >= 6.0, torch.full_like(code, 7), code)
    return code | ((q.view(torch.int32) < 0).long() << 3)


def _mids_quant_reference(h, rule):
    """The ``mids_quant`` rules on fp32 rows h [M, N] -> (packed uint8 [M, N / 2], E8M0 uint8 [M, N / 32])."""
    M, N = h.shape
    if rule == "aiter":
        g = h.to(torch.bfloat16).float().reshape(M, N // 32, 32)
        bits = g.abs().amax(-1).view(torch.int32).to(torch.int64) + 0x200000
        biased = (bits >> 23) & 0xFF
        e = torch.where(biased == 255, torch.full_like(biased, 127), (biased - 129).clamp(min=-127))
    else:
        g = h.reshape(M, N // 32, 32)
        bits = g.abs().amax(-1).view(torch.int32).to(torch.int64) + 0x400000
        e = (((bits >> 23) & 0xFF) - 2).clamp(min=0) - 127
    code = _e2m1_codes(g * torch.exp2(-e.double()).float()[..., None])
    if rule == "aiter":
        code = torch.where((e == 127)[..., None], torch.zeros_like(code), code)
    code = code.reshape(M, N).to(torch.uint8)
    return code[:, 0::2] | (code[:, 1::2] << 4), (e + 127).to(torch.uint8)


@triton.jit
def _mids_quant_kernel(H, Q, S, N: tl.constexpr, MIDS_FLYDSL: tl.constexpr):
    r = tl.program_id(0) * 16 + tl.arange(0, 16)[:, None]
    q, s = _mids_quant(tl.load(H + r * N + tl.arange(0, N)[None, :]), 16, N, MIDS_FLYDSL)
    tl.store(Q + r * (N // 2) + tl.arange(0, N // 2)[None, :], q)
    tl.store(S + r * (N // 32) + tl.arange(0, N // 32)[None, :], s)


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
@pytest.mark.parametrize("rule", ["aiter", "flydsl"])
def test_mids_quant_matches_reference(rule):
    """Each ``mids_quant`` rule byte for byte against its torch reference, over group maxima at and around the
    rounding thresholds of both rules, zero and tiny groups, ties and saturating values."""
    g = torch.Generator().manual_seed(5)
    M, N = 4096, 128
    h = torch.randn(M, N, generator=g) * torch.exp2(torch.randint(-20, 21, (M, 1), generator=g).float())
    groups = h.view(M, N // 32, 32)
    # Group maxima with every mantissa near the thresholds (0x200000 / 0x400000 below the next power of two).
    mant = torch.tensor([0x1FFFFF, 0x200000, 0x3FFFFF, 0x400000, 0x5FFFFF, 0x600000, 0x7FFFFF, 0])
    for i, m in enumerate(mant.tolist()):
        for ex in (-120, -3, 0, 7, 60):
            row = 64 * i + (ex + 120) % 64
            amax = torch.tensor([(127 + ex) << 23 | m], dtype=torch.int32).view(torch.float32)
            groups[row, 0, 0] = amax
            groups[row, 0, 1:] = groups[row, 0, 1:].clamp(-amax.item(), amax.item())
    groups[1000, 1] = 0.0
    groups[1001, 2] = 2.0**-125 * torch.linspace(0.5, 1, 32) * torch.tensor([1.0, -1.0]).repeat(16)
    groups[1002, 3] = torch.tensor([6.0, 5.0, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25] * 4) * 2.0**-2
    groups[1003, 0] = 3.0e38 * torch.linspace(-1, 1, 32)
    h = h.cuda()
    q = torch.empty(M, N // 2, dtype=torch.uint8, device="cuda")
    s = torch.empty(M, N // 32, dtype=torch.uint8, device="cuda")
    _mids_quant_kernel[(M // 16, )](h, q, s, N=N, MIDS_FLYDSL=rule == "flydsl")
    rq, rs = _mids_quant_reference(h, rule)
    assert torch.equal(s, rs), int((s != rs).sum())
    assert torch.equal(q, rq), int((q != rq).sum())


@triton.jit
def _routing_kernel(IDS, TAB_OUT, N_ACT, S, E: tl.constexpr, S_PAD: tl.constexpr, TAB: tl.constexpr):
    s = tl.arange(0, S_PAD)
    ids = tl.load(IDS + s, mask=s < S, other=E)
    tab = tlx.local_alloc((TAB, ), tl.int32, 1)[0]
    n = _routing(ids, tab, E, S_PAD)
    tl.store(TAB_OUT + tl.arange(0, TAB), tlx.local_load(tab))
    tl.store(N_ACT, n)


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
@pytest.mark.parametrize("T", [1, 3, 8, 16, 64])
def test_routing_tables(T):
    """The routing tables (slots sorted by (expert, slot), each active expert's sorted range, the active experts in
    ascending order) against torch, for uniform and concentrated routing."""
    E = 256
    S_PAD = max(triton.next_power_of_2(T * TOPK), 64)
    TAB = triton.next_power_of_2(S_PAD + 6 * E)
    g = torch.Generator().manual_seed(T)
    for pool in (E, 12, 9):
        ids = torch.stack([torch.randperm(pool, generator=g)[:TOPK] for _ in range(T)]).to(torch.int32).flatten()
        tab = torch.empty(TAB, dtype=torch.int32, device="cuda")
        n_act = torch.empty(1, dtype=torch.int32, device="cuda")
        _routing_kernel[(1, )](ids.cuda(), tab, n_act, T * TOPK, E=E, S_PAD=S_PAD, TAB=TAB, num_warps=4)
        tab = tab.cpu()
        order = torch.argsort(ids.long() * S_PAD + torch.arange(T * TOPK))
        act, counts = torch.unique(ids, return_counts=True)
        first = torch.cumsum(counts, 0) - counts
        assert int(n_act) == act.numel()
        assert torch.equal(tab[:T * TOPK], order.to(torch.int32))
        assert torch.equal(tab[S_PAD + act.long()], first.to(torch.int32))
        assert torch.equal(tab[S_PAD + 2 * E + act.long()], (first + counts).to(torch.int32))
        assert torch.equal(tab[S_PAD + 4 * E:S_PAD + 4 * E + act.numel()], act)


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


def _expert(e):
    """Natural full weights of expert e, the same on every rank."""
    g = torch.Generator(device="cuda").manual_seed(1009 + e)
    w13 = torch.randint(0, 256, (2 * H, H // 2), generator=g, device="cuda", dtype=torch.uint8)
    s13 = torch.randint(119, 124, (2 * H, H // 32), generator=g, device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (H, H // 2), generator=g, device="cuda", dtype=torch.uint8)
    s2 = torch.randint(119, 124, (H, H // 32), generator=g, device="cuda", dtype=torch.uint8)
    return w13, s13, w2, s2


def _rank_weights(rank, world, E=EXPERTS):
    ir = H // world
    parts = [[], [], [], []]
    for e in range(E):
        w13, s13, w2, s2 = _expert(e)
        parts[0].append(torch.cat([w13[rank * ir:(rank + 1) * ir], w13[H + rank * ir:H + (rank + 1) * ir]]))
        parts[1].append(torch.cat([s13[rank * ir:(rank + 1) * ir], s13[H + rank * ir:H + (rank + 1) * ir]]))
        parts[2].append(w2[rank * ir:(rank + 1) * ir])
        parts[3].append(s2[rank * ir:(rank + 1) * ir])
    return ops.tpmoe_mxfp4_prepare_weights(*(torch.stack(p) for p in parts))


def _inputs(T, seed, E=EXPERTS):
    g = torch.Generator().manual_seed(31 + 1000 * T + seed)
    x = torch.randn(T, H, generator=g).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:TOPK] for _ in range(T)]).to(torch.int32)
    wts = torch.rand(T, TOPK, generator=g)
    pen = (torch.randn(H, generator=g) * 0.1 + 1.0).to(torch.bfloat16)
    return x.cuda(), ids.cuda(), wts.cuda(), pen.cuda()


@functools.lru_cache(maxsize=1)
def _full_weights(E):
    """``moe_mxfp4``'s prepared weights of the full (unsplit) experts 0 .. E - 1."""
    from triton.tlx.ops.kernels.moe_mxfp import gfx950 as mx

    full = [_expert(e) for e in range(E)]
    w13, s13 = mx.prepare_w13(torch.stack([f[0] for f in full]), torch.stack([f[1] for f in full]))
    w2, s2 = mx.prepare_w2(torch.stack([f[2] for f in full]), torch.stack([f[3] for f in full]))
    return w13, s13, w2, s2


def _reference_slots(x, ids, E=EXPERTS):
    """Full slot rows from ``moe_mxfp4``'s own stage kernels on the full (unsplit) experts."""
    from triton.tlx.ops.kernels.moe.gfx950 import _align
    from triton.tlx.ops.kernels.moe_mxfp import gfx950 as mx

    T, topk = ids.shape
    w13, s13, w2, s2 = _full_weights(E)
    nv = T * topk
    cfg = dict(BLOCK_M=32, WN=8, A_LDS=False)
    sorted_ids, expert_ids, num_post = _align(ids, E, 0, 32)
    xq, xs = mx.quantize_rows(x, packed=True)
    iq = torch.empty((nv, H // 2), dtype=torch.uint8, device=x.device)
    isc = torch.empty((H // 512, nv, 16), dtype=torch.uint8, device=x.device)
    mx._launch(xq, xs, w13, s13, iq, isc, sorted_ids, expert_ids, num_post, H, H, nv, T, topk, True, True, cfg)
    y = torch.empty((nv, H), dtype=torch.bfloat16, device=x.device)
    mx._launch(iq, isc, w2, s2, y, None, sorted_ids, expert_ids, num_post, H, H, nv, nv, topk, False, False, cfg)
    return y


def _chain(x, ids, wts, pen, weights, ar, world, mids_quant="aiter", accumulate="bf16", gain=0.0):
    """The same work as separate ops: sort and quantize, stage 1, all-gather, stage 2, sharded finalize."""
    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    T, topk = ids.shape
    xq, sids, seids, nv, xs = ops.moe_mxfp4_sort_quant(x, ids, num_local_experts=EXPERTS, num_experts=EXPERTS)
    mids, ms = tb.stage1(xq, xs, sids, seids, nv, weights[0], weights[1], T, topk, mids_quant=mids_quant)
    a, a_s = ops.moe_mxfp4_mids_all_gather(mids, ms, torch.full((2, ), T * topk, dtype=torch.int32, device=x.device),
                                           ar)
    y = tb.stage2(a.view(T * topk, -1), a_s, sids, seids, nv, weights[2], weights[3], T, topk, world)
    return ops.moe_finalize_sharded(y, wts, ar, norm_weight=pen, eps=EPS, accumulate=accumulate, gain_center=gain), y


def _worker(rank, world, port):
    import torch.distributed as dist

    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=10))
    try:
        weights = _rank_weights(rank, world)
        ws = ops.tpmoe_mxfp4_workspace(H)
        ar = ops.all_reduce_workspace(1 << 16, gather_bytes=64 * TOPK * (H // 2 // world) + 512 * (H // 32 // world))
        cols = H // world

        # Every rank is set up before the first call; the launcher itself barriers after a variant's first compile,
        # so no wait below times out on a rank that is still compiling (err stays 0 from the first call on).
        dist.barrier()

        def block(x, ids, wts, pen, out=None, mids_quant="aiter", accumulate="bf16"):
            return ops.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS, out=out, mids_quant=mids_quant,
                                   accumulate=accumulate)

        # Against the separate-op chain under each mids rule and finalize contract, and with the defaults against
        # moe_mxfp4's stage kernels plus moe_finalize_sharded.
        # T = 1 and 2 run one CTA per CU with the activation operand read ahead, larger T two CTAs per CU.
        for T in (1, 2, 5, 16, 64):
            x, ids, wts, pen = _inputs(T, 0)
            got = {}
            for mq, acc in (("aiter", "bf16"), ("flydsl", "bf16"), ("flydsl", "fp32")):
                got[mq, acc] = block(x, ids, wts, pen, mids_quant=mq, accumulate=acc)
                want, y = _chain(x, ids, wts, pen, weights, ar, world, mids_quant=mq, accumulate=acc)
                assert torch.equal(got[mq, acc], want), (T, mq, acc)
                if (mq, acc) == ("aiter", "bf16") and T in (5, 16):
                    ref = _reference_slots(x, ids)[:, rank * cols:(rank + 1) * cols].contiguous()
                    assert torch.equal(y, ref), T
                    fin = ops.moe_finalize_sharded(ref, wts, ar, norm_weight=pen, eps=EPS)
                    assert torch.equal(got[mq, acc], fin), T
                assert int(ws.err.item()) == 0
            if T >= 16:
                assert not torch.equal(got["aiter", "bf16"], got["flydsl", "bf16"]), T
                assert not torch.equal(got["flydsl", "bf16"], got["flydsl", "fp32"]), T
        # Both CTA layouts at one T, against each other and the chain.
        x, ids, wts, pen = _inputs(5, 3)
        want = _chain(x, ids, wts, pen, weights, ar, world)[0]
        for cpc in (1, 2):
            got1 = tb.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS, ctas_per_cu=cpc)
            assert torch.equal(got1, want), cpc
        # A graph replayed with new inputs and one rank late each time; the call count lives on the device.
        T = 16
        sx, sids, swts, spen = _inputs(T, 1)
        sout = torch.empty(T, cols, dtype=torch.bfloat16, device="cuda")
        block(sx, sids, swts, spen, sout)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            block(sx, sids, swts, spen, sout)
        for seed in range(20):
            new = _inputs(T, 100 + seed)
            for dst, src in zip((sx, sids, swts, spen), new):
                dst.copy_(src)
            if rank == seed % world:
                torch.cuda._sleep(2_000_000)
            graph.replay()
            got = sout.clone()
            assert torch.equal(got, _chain(*new, weights, ar, world)[0]), seed
        assert int(ws.err.item()) == 0

        def unsplit(x, ids, wts, pen):
            # moe_finalize_sharded of this rank's columns of moe_mxfp4's slot rows on the unsplit experts.
            ref = _reference_slots(x, ids)[:, rank * cols:(rank + 1) * cols].contiguous()
            return ops.moe_finalize_sharded(ref, wts, ar, norm_weight=pen, eps=EPS)

        _more_checks(ws, weights, block, lambda *a, **k: _chain(*a, weights, ar, world, **k)[0], unsplit, rank, world)
        _fault_checks(ws, weights, block, lambda *a: _chain(*a, weights, ar, world)[0])
        ws.close()
        with pytest.raises(ValueError, match="closed"):
            ws.reset()
        ar.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _more_checks(ws, weights, block, chain, unsplit, rank, world):
    """Top 4 of the experts; experts with 16, 20 and 32 rows at T = 4 (repeated ids in a token, against ``unsplit``:
    ``moe_mxfp4_sort_quant`` keeps one slot per expert and token, so the separate-op chain does not cover them); the tag
    skipping 0 after 2^32 calls with a late rank; one CTA's wait giving up while every input exists: its words never
    carry the call's tag (they would be built from a stale A tile); the norm-weight options and a top-k that is not a
    power of two; and eager calls of a compiled variant without a host barrier (one for a new variant)."""
    import torch.distributed as dist

    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    x, ids, wts, pen = _inputs(5, 11)
    for k in (4, 6):
        idk, wtk = ids[:, :k].contiguous(), wts[:, :k].contiguous()
        assert torch.equal(block(x, idk, wtk, pen), chain(x, idk, wtk, pen)), k
    for nw, gain in ((pen, 1.0), (None, 0.0), (pen.float(), 0.0), (pen.float(), 1.0)):
        got = ops.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=nw, eps=EPS, gain_center=gain)
        assert torch.equal(got, chain(x, ids, wts, nw, gain=gain)), (nw is None, gain)
    # A compiled variant's eager calls do not barrier the group (the first-launch key holds no tensor).
    calls = []
    real = dist.barrier
    dist.barrier = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        for i in range(5):
            x, ids, wts, pen = _inputs(5, 30 + i)
            block(x, ids, wts, pen)
        # A new constexpr (here TIMEOUT) is a new binary: its first launch barriers the group once.
        for i in range(3):
            ops.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS, timeout_s=7.0)
    finally:
        dist.barrier = real
    assert len(calls) == 1, len(calls)
    x, ids, wts, pen = _inputs(4, 12)
    for n in (4, 5, 8):
        rep = ids.clone()
        rep[:, :n] = 7
        rep[:, n:] = torch.arange(1, 1 + TOPK - n, dtype=torch.int32, device=ids.device)
        assert torch.equal(block(x, rep, wts, pen), unsplit(x, rep, wts, pen)), n
    # After 2^32 calls the tag skips 0 (a cleared word's tag): a late rank must still be waited for.
    dist.barrier()
    ws.reset()
    ws.epoch.fill_(-1)
    torch.cuda.synchronize()
    dist.barrier()
    for i in range(3):
        x, ids, wts, pen = _inputs(4, 20 + i)
        if rank == i % world:
            torch.cuda._sleep(20_000_000)
        assert torch.equal(block(x, ids, wts, pen), chain(x, ids, wts, pen)), i
    assert int(ws.epoch[0].item()) == 4 and int(ws.err.item()) == 0
    # Rank 0's first stage-2 unit waits for a tag that no word carries; every input exists.
    x, ids, wts, pen = _inputs(4, 14)
    tb.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS, fault=2, trap=False, timeout_s=0.5)
    torch.cuda.synchronize()
    dist.barrier()
    assert int(ws.err.item()) == 1
    if rank == 0:
        tag = int(ws.epoch[0].item()) & 0xFFFFFFFF
        e0 = int(ids.min().item())
        slots = (ids.flatten() == e0).nonzero().flatten()
        words = ws.ys.view(tb.MAX_SLOTS, -1)[slots, :32]
        assert not bool(((words & 0xFFFFFFFF) == tag).any()), "a failed CTA stored words with the call's tag"
    dist.barrier()
    ws.reset()


def _fault_checks(ws, weights, block, chain, **kw):
    """A dropped signal (rank 0 never sends one stage-1 group) and routing ids outside [0, E): every rank's error word
    is set within the bound instead of a hang; while it is set, calls skip their waits; after reset() a call (with new
    inputs, so a word left over from the faulted calls would show) matches the chain. Each case runs twice, timed the
    second time (the first compiles its variants)."""
    import torch.distributed as dist

    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    def call(x, ids, wts, pen, **more):
        return tb.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS, trap=False, **more, **kw)

    x, ids, wts, pen = _inputs(4, 2)
    E = weights[0].shape[0]
    for bound in (dict(max_spins=1 << 10, timeout_s=None), dict(timeout_s=0.5)):
        for timed in (False, True):
            start = time.monotonic()
            call(x, ids, wts, pen, fault=True, **bound)
            torch.cuda.synchronize()
            # Every rank's launch has ended (the error words the others set have landed).
            dist.barrier()
            assert int(ws.err.item()) == 1 and (not timed or time.monotonic() - start < 30), bound
            # Calls with the error word set return at once, without waiting and without writing out.
            start = time.monotonic()
            mark = torch.full((x.shape[0], weights[2].shape[1]), -1, dtype=torch.int16, device="cuda")
            for _ in range(3):
                call(x, ids, wts, pen, out=mark.view(torch.bfloat16), **bound)
            torch.cuda.synchronize()
            assert int(ws.err.item()) == 1 and (not timed or time.monotonic() - start < 5), bound
            assert bool((mark == -1).all()), bound
            dist.barrier()
            ws.reset()
            x2, ids2, wts2, pen2 = _inputs(4, 7 + timed)
            assert torch.equal(block(x2, ids2, wts2, pen2), chain(x2, ids2, wts2, pen2)), bound
            assert int(ws.err.item()) == 0
    for bad in (-1, E, -1):
        ids_bad = ids.clone()
        ids_bad[1, 2] = bad
        start = time.monotonic()
        call(x, ids_bad, wts, pen, timeout_s=0.5)
        torch.cuda.synchronize()
        assert int(ws.err.item()) == 2 and time.monotonic() - start < 5, bad
        dist.barrier()
        ws.reset()
    assert torch.equal(block(x, ids, wts, pen), chain(x, ids, wts, pen))
    assert int(ws.err.item()) == 0


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
@pytest.mark.parametrize("world", [2, 4, 8])
def test_matches_chain(world):
    _spawn(_worker, world)


def _setup_failure_worker(rank, world, port):
    import torch.distributed as dist

    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(seconds=60))
    try:
        # One rank fails in its allocations, then in its peer mappings: every rank raises at once (a rank that raised
        # alone would leave the others in the next collective until the process-group timeout).
        for stage in ("_alloc", "_open"):
            real = getattr(tb.TpExpertsWorkspace, stage)
            if rank == 1:

                def broken(self, *args):
                    raise RuntimeError("injected")

                setattr(tb.TpExpertsWorkspace, stage, broken)
            start = time.monotonic()
            with pytest.raises(RuntimeError, match="injected" if rank == 1 else "setup failed on rank"):
                tb.TpExpertsWorkspace(H, H // world)
            setattr(tb.TpExpertsWorkspace, stage, real)
            assert time.monotonic() - start < 30, stage
        ws = tb.TpExpertsWorkspace(H, H // world)
        assert int(ws.err.item()) == 0
        ws.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 2, reason="Requires 2 gfx950 GPUs")
def test_setup_failure_raises_on_every_rank():
    _spawn(_setup_failure_worker, 2)


def _experts_worker(rank, world, port, E):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=10))
    try:
        weights = _rank_weights(rank, world, E)
        ws = ops.tpmoe_mxfp4_workspace(H)
        ar = ops.all_reduce_workspace(1 << 16)
        cols = H // world
        dist.barrier()
        # Bitwise against moe_finalize_sharded of this rank's columns of moe_mxfp4's slot rows on the unsplit experts.
        for T in (1, 5, 16, 64):
            x, ids, wts, pen = _inputs(T, 40, E)
            got = ops.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS)
            ref = _reference_slots(x, ids, E)[:, rank * cols:(rank + 1) * cols].contiguous()
            assert torch.equal(got, ops.moe_finalize_sharded(ref, wts, ar, norm_weight=pen, eps=EPS)), T
        assert int(ws.err.item()) == 0
        ws.close()
        ar.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
@pytest.mark.parametrize("E", [32, 256])
def test_matches_reference_experts(E):
    # The expert counts at the ends of the catalog's range (256 is the served model's), at 1 to 64 tokens.
    _spawn(_experts_worker, 8, E)


def test_residency_counts_granules_and_agprs():
    from types import SimpleNamespace

    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    def compiled(vgpr, agpr=0, n_regs=None):
        asm = (f".amdhsa_next_free_vgpr {vgpr + agpr}\n.amdhsa_accum_offset {(vgpr + 3) // 4 * 4}\n"
               f".agpr_count: {agpr}\n.vgpr_count: {vgpr + agpr}\n")
        return SimpleNamespace(asm={"amdgcn": asm}, n_regs=vgpr if n_regs is None else n_regs,
                               metadata=SimpleNamespace(shared=0))

    # 169 VGPRs allocate 176: two waves of a SIMD, not three; 128 allocate 128: four.
    assert tb.resident_ctas(compiled(169), 4, 256) == 2 * 256
    assert tb.resident_ctas(compiled(128), 4, 256) == 4 * 256
    # AGPRs come after the 4-aligned architectural registers in the same file, even when n_regs leaves them out.
    assert tb.resident_ctas(compiled(108, agpr=108), 4, 256) == 2 * 256
    assert tb.resident_ctas(compiled(107, agpr=150, n_regs=107), 4, 256) == 1 * 256
    # Without .amdhsa_next_free_vgpr the count would rest on n_regs, which leaves out the AGPRs: refuse.
    no_count = SimpleNamespace(asm={"amdgcn": ".vgpr_count: 107\n"}, n_regs=107, metadata=SimpleNamespace(shared=0))
    with pytest.raises(RuntimeError, match="next_free_vgpr"):
        tb.resident_ctas(no_count, 4, 256)


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_launcher_validates():
    from triton.tlx.ops import UnsupportedBackward
    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    class _Ws:
        world, rank, K, C, closed = 8, 0, H, H // 8, False
        mid_ptrs = torch.zeros(8, dtype=torch.int64, device="cuda")
        epoch = torch.zeros(1024, dtype=torch.int32, device="cuda")
        device = torch.device("cuda", 0)

    class _OtherWs(_Ws):
        device = torch.device("cuda", 1)

    x, ids, wts, pen = _inputs(3, 0)
    unaligned = torch.zeros(3 * H + 1, dtype=torch.bfloat16, device="cuda")[1:].view(3, H)
    w13 = torch.zeros(32, 2 * H // 8, H // 2, dtype=torch.uint8, device="cuda")
    s13 = torch.zeros(32, H // 512, 2 * H // 8, 16, dtype=torch.uint8, device="cuda")
    w2 = torch.zeros(32, H // 8, H // 2, dtype=torch.uint8, device="cuda")
    s2 = torch.zeros(32, H // 512, H // 8, 16, dtype=torch.uint8, device="cuda")
    good = (x, ids % 32, wts, w13, s13, w2, s2, _Ws())
    for args, kw in (((x[:, :2048], ) + good[1:], {}), ((x.float(), ) + good[1:], {}),
                     ((torch.zeros(0, H, dtype=torch.bfloat16, device="cuda"), ) + good[1:],
                      {}), ((x.cpu(), ) + good[1:], {}), (good[:1] + (ids.long(), ) + good[2:], {}),
                     (good[:3] + (w13[:16], ) + good[4:], {}), (good[:6] + (s2[:, :1], ) + good[7:], {}),
                     (good, dict(out=torch.empty(3, 256, dtype=torch.bfloat16, device="cuda"))),
                     (good, dict(norm_weight=pen[:100])), (good, dict(max_spins=0)), (good, dict(timeout_s=0)),
                     (good, dict(grid=2048)), (good, dict(ctas_per_cu=3)), (good, dict(mids_quant="x")),
                     (good[:7] + (object(), ), {}), (good, dict(gain=1.0)), (good, dict(timeout_s=float("inf"))),
                     (good, dict(grid=2)), ((unaligned, ) + good[1:],
                                            {}), (good[:7] + (_OtherWs(), ),
                                                  {}), (good[:4] + (s13.to(torch.int32), ) + good[5:],
                                                        {}), (good[:6] + (s2.to(torch.int32), ) + good[7:], {})):
        with pytest.raises(InvalidInput):
            tb.tpmoe_mxfp4(*args, **kw)
    with pytest.raises(UnsupportedBackward):
        tb.tpmoe_mxfp4(x.clone().requires_grad_(), *good[1:])
    with pytest.raises(UnsupportedBackward):
        tb.tpmoe_mxfp4(*good, out=torch.empty(3, H // 8, dtype=torch.bfloat16, device="cuda", requires_grad=True))


@triton.jit
def _poll_kernel(WORDS, ERRS, OUT, tag, DELAY: tl.constexpr):
    offs = tl.arange(0, 4)[:, None] * 512 + tl.arange(0, 512)[None, :]
    z = tl.arange(0, 256)
    if tl.program_id(0) == 1:
        # Every word gets the tag DELAY ticks after the start (long after the poll's first error-word check).
        t0 = tl.max(clock(z))
        n = 0
        while tl.max(clock(z)) - t0 < DELAY:
            n += 1
        tl.store(WORDS + offs, tl.full(offs.shape, 0, tl.int64) + tag)
    else:
        # The error word is set only where the last 64 elements of the program's error-word read point.
        mask = offs >= 0
        t0 = tl.max(clock(z))
        _, failed = _respin(_peek(WORDS, offs, mask), WORDS, offs, mask, tag, tl.to_tensor(0),
                            ERRS + (z >= 192).to(tl.int32), 1 << 22, 0)
        us = ((tl.max(clock(z)) - t0) // 100).to(tl.int32)
        tl.store(OUT + z, z * 0 + failed + us * 16)


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_poll_leaves_at_the_first_error_check():
    # The error word enters a poll's state wherever the program reads it: the whole poll leaves at its first check
    # (poll 64) and reports the wait as failed, although the words arrive 2 ms later. A poll that takes the error word
    # from one read (as a scalar) misses it here and returns success after 2 ms.
    words = torch.zeros(4 * 512, dtype=torch.int64, device="cuda")
    errs = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    out = torch.full((256, ), -1, dtype=torch.int32, device="cuda")
    _poll_kernel[(2, )](words, errs, out, 5, DELAY=200_000, num_warps=4, num_stages=1)
    torch.cuda.synchronize()
    failed, us = set((out & 15).tolist()), set((out >> 4).tolist())
    assert failed == {1} and len(us) == 1 and max(us) < 1000, (failed, us)


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_refuses_grid_above_residency(monkeypatch):
    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    class _Ws:
        world, rank, K, C, closed = 8, 0, H, H // 8, False
        xq = ys = mid_ptrs = word_ptrs = err_ptrs = torch.zeros(8, dtype=torch.int64, device="cuda")
        epoch = err = torch.zeros(1024, dtype=torch.int32, device="cuda")
        device = torch.device("cuda", 0)

    monkeypatch.setattr(tb, "resident_ctas", lambda compiled, num_warps, num_cus: num_cus // 2)
    monkeypatch.setattr(tb, "_checked", {})
    x, ids, wts, _ = _inputs(1, 0)
    w13 = torch.zeros(32, 2 * H // 8, H // 2, dtype=torch.uint8, device="cuda")
    s13 = torch.zeros(32, H // 512, 2 * H // 8, 16, dtype=torch.uint8, device="cuda")
    w2 = torch.zeros(32, H // 8, H // 2, dtype=torch.uint8, device="cuda")
    s2 = torch.zeros(32, H // 512, H // 8, 16, dtype=torch.uint8, device="cuda")
    ids = ids % 32
    with pytest.raises(InvalidInput, match="co-resident"):
        tb.tpmoe_mxfp4(x, ids, wts, w13, s13, w2, s2, _Ws())


def _replay_stress_worker(rank, world, port, replays):
    import random

    import torch.distributed as dist

    from triton.tlx.ops.kernels.collectives.fused.tpmoe_mxfp4 import gfx950 as tb

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=10))
    LAYERS = 8
    try:
        weights = _rank_weights(rank, world)
        ws = tb.TpExpertsWorkspace(H, H // world)

        def layers(inputs, sync=False):
            # Calls back to back on one workspace, as the layers of a decoder make them.
            outs = []
            for x, ids, wts, pen in inputs:
                outs.append(
                    tb.tpmoe_mxfp4(x, ids, wts, *weights, ws, norm_weight=pen, eps=EPS, mids_quant="flydsl",
                                   accumulate="fp32"))
                if sync:
                    torch.cuda.synchronize()
            return outs

        # T = 2 runs one CTA per CU, 24 and 64 two. Each graph replays one of three input sets, copied into its
        # inputs before the replay, so a word read from an earlier call of the same layer gives a wrong row.
        dist.barrier()
        sets = [[[_inputs(T, 200 + 100 * v + i) for i in range(LAYERS)] for v in range(3)] for T in (2, 24, 64)]
        cases = []
        for variants in sets:
            wants = [[o.clone() for o in layers(inputs, sync=True)] for inputs in variants]
            static = [tuple(t.clone() for t in layer) for layer in variants[0]]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = layers(static)
            cases.append((graph, static, variants, got, wants))
        torch.cuda.synchronize()
        assert int(ws.err.item()) == 0
        dist.barrier()
        # The replays start just below the int32 wrap of the call counters and cross it (and, at half the replays, the
        # skip over tag 0 at 2^32).
        ws.epoch.fill_(2**31 - 200)
        torch.cuda.synchronize()
        dist.barrier()
        # Replays back to back without a host barrier; random ranks start each replay late (a device-side delay),
        # so ranks are early and late in both directions. Every output row of every call is compared bitwise.
        rng = random.Random(4243)
        bad = torch.zeros((), dtype=torch.int64, device="cuda")
        for r in range(replays):
            if r == replays // 2:
                torch.cuda.synchronize()
                dist.barrier()
                ws.epoch.fill_(-200)
                torch.cuda.synchronize()
                dist.barrier()
            graph, static, variants, got, wants = cases[rng.randrange(len(cases))]
            v = rng.randrange(len(variants))
            for dst, src in zip(static, variants[v]):
                for d, s_ in zip(dst, src):
                    d.copy_(s_)
            delays = [rng.randrange(200_000) if rng.random() < 0.3 else 0 for _ in range(world)]
            if delays[rank]:
                torch.cuda._sleep(delays[rank])
            graph.replay()
            for a, b in zip(got, wants[v]):
                bad += (a.view(torch.int16) != b.view(torch.int16)).any(1).sum()
        torch.cuda.synchronize()
        assert int(bad.item()) == 0, f"{int(bad.item())} wrong rows in {replays * LAYERS} calls on rank {rank}"
        assert int(ws.err.item()) == 0
        del cases
        ws.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
def test_replay_stress():
    # Rare cross-CTA races show up only over many calls: 104,000 calls in graph replays with random late ranks and
    # inputs that change from replay to replay, across the int32 wrap of the call counters and the skip over tag 0.
    _spawn(_replay_stress_worker, 8, 13000)
