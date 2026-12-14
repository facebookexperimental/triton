"""``tlx.ops.moe_finalize_sharded`` on gfx950: each rank's columns of the finalize of column-sharded slot rows."""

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

from triton._internal_testing import is_hip_cdna4
from triton.tlx import ops
from triton.tlx.ops import InvalidInput, UnsupportedBackward
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.collectives.fused.moe_finalize_sharded._shapes import (CORRECTNESS_SHAPES,
                                                                                   MoeFinalizeShardedShape, full_inputs,
                                                                                   reference, shard)

_SPAWN_TIMEOUT_SECONDS = 900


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
    spec = next(s for s in CATALOG if s.op == "moe_finalize_sharded" and s.arch == "gfx950")
    assert spec.dtypes == frozenset({"bfloat16"}) and not spec.supports_backward
    assert spec.accepts(dict(T=64, K=8, C=512, world=8)) and spec.accepts(dict(T=1, K=16, C=4096, world=2))
    assert not spec.accepts(dict(T=65, K=8, C=512, world=8)) and not spec.accepts(dict(T=1, K=17, C=512, world=8))
    assert not spec.accepts(dict(T=1, K=8, C=768, world=8)) and not spec.accepts(dict(T=1, K=8, C=512, world=6))
    assert "moe_finalize_sharded" in ops.__all__


class _Workspace:
    world = 8
    closed = False
    word_ptrs = None
    device = torch.device("cuda", 0)


def test_rejects_bad_inputs():
    slots = torch.zeros(16, 512, dtype=torch.bfloat16)
    weights = torch.zeros(2, 8)
    for kw in (dict(slots=slots.float()), dict(slots=slots[:15]), dict(topk_weights=weights.double()),
               dict(norm_weight=torch.zeros(512, dtype=torch.bfloat16)), dict(gain_center=1.0),
               dict(out=torch.zeros(2, 256, dtype=torch.bfloat16)), dict(accumulate="fp64"), dict(timeout_s=0),
               dict(timeout_s=float("inf"))):
        args = dict(slots=slots, topk_weights=weights, workspace=_Workspace())
        args.update(kw)
        with pytest.raises(InvalidInput):
            ops.moe_finalize_sharded(**args)
    with pytest.raises(InvalidInput, match="all_reduce_workspace"):
        ops.moe_finalize_sharded(slots, weights, object())


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_rejects_other_device_or_unaligned():

    class _Ws(_Workspace):
        pass

    slots = torch.zeros(16 * 512 + 1, dtype=torch.bfloat16, device="cuda")
    weights = torch.zeros(2, 8, device="cuda")
    with pytest.raises(InvalidInput, match="aligned"):
        ops.moe_finalize_sharded(slots[1:].view(16, 512), weights, _Ws())
    _Ws.device = torch.device("cuda", 1)
    with pytest.raises(InvalidInput, match="device"):
        ops.moe_finalize_sharded(slots[:-1].view(16, 512), weights, _Ws())


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_rejects_grad_tracked_inputs():
    slots = torch.zeros(16, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    with pytest.raises(UnsupportedBackward):
        ops.moe_finalize_sharded(slots, torch.zeros(2, 8, device="cuda"), _Workspace())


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
                            timeout=timedelta(minutes=5))


def _close(got, want, magnitude):
    """Equal up to the order of the FP32 sums of squares. A different order can move a slot's normalized value by one
    BF16 ulp, so an element may differ by two BF16 ulps of the sum of its terms' magnitudes (more than two ulps of the
    result when the terms cancel); and differ in under 2% of the elements."""
    got, want = got.float(), want.float()
    diff = (got - want).abs()
    bound = 2**-7 * magnitude + 2**-7 * want.abs()
    assert bool((diff <= bound).all()), float((diff / bound).max())
    assert float((diff > 0).float().mean()) < 0.02, float((diff > 0).float().mean())


def _check(got, slots, weights, norm_weight, rank, world, gain_center=0.0, accumulate="bf16"):
    want, magnitude = reference(slots, weights, norm_weight, gain_center=gain_center, magnitude=True,
                                accumulate=accumulate)
    _close(got, shard(want, rank, world), shard(magnitude, rank, world))


def _worker(rank, world, port):
    import torch.distributed as dist

    _init(rank, world, port)
    try:
        workspace = ops.all_reduce_workspace(1 << 16)
        # The registered shapes, then the same token rows again with a different count in between: the per-token
        # tags must stay in step on every rank.
        shapes = list(CORRECTNESS_SHAPES) + [MoeFinalizeShardedShape(2, 4096, 8), MoeFinalizeShardedShape(7, 4096, 8)]
        for i, shape in enumerate(shapes):
            for gain, with_weight in ((0.0, True), (1.0, True), (0.0, False)):
                slots, weights, norm_weight = full_inputs(shape, seed=i)
                nw = norm_weight if with_weight else None
                got = {}
                for acc in ("bf16", "fp32"):
                    got[acc] = ops.moe_finalize_sharded(shard(slots, rank, world), weights, workspace, norm_weight=nw,
                                                        gain_center=gain if with_weight else 0.0, accumulate=acc)
                    _check(got[acc], slots, weights, nw if nw is not None else torch.ones_like(norm_weight), rank,
                           world, gain_center=gain if with_weight else 0.0, accumulate=acc)
                if shape.topk > 1:
                    # The contracts differ: rounding each contribution moves a sizable fraction of the outputs.
                    assert float((got["bf16"] != got["fp32"]).float().mean()) > 0.05
        # A new constexpr (here TIMEOUT) is a new binary: its first launch barriers the group once, later ones do not.
        slots, weights, norm_weight = full_inputs(shapes[0], seed=0)
        calls = []
        real = dist.barrier
        dist.barrier = lambda *a, **k: calls.append(1) or real(*a, **k)
        try:
            for _ in range(3):
                ops.moe_finalize_sharded(shard(slots, rank, world), weights, workspace, norm_weight=norm_weight,
                                         timeout_s=7.0)
        finally:
            dist.barrier = real
        assert len(calls) == 1, len(calls)
        # Every rank returns the columns of one full result: gather and compare whole rows.
        shape = MoeFinalizeShardedShape(16, 4096, 8)
        slots, weights, norm_weight = full_inputs(shape, seed=99)
        for acc in ("bf16", "fp32"):
            got = ops.moe_finalize_sharded(shard(slots, rank, world), weights, workspace, norm_weight=norm_weight,
                                           accumulate=acc)
            parts = [torch.empty_like(got) for _ in range(world)]
            dist.all_gather(parts, got)
            want, magnitude = reference(slots, weights, norm_weight, magnitude=True, accumulate=acc)
            _close(torch.cat(parts, dim=1), want, magnitude)
        # Graph capture: the tags live on the device, so replays stay in step. Each replay takes new slot rows and
        # weights (copied into the captured inputs) with one rank late, and must return exactly the eager result.
        inputs = [full_inputs(shape, seed=200 + i) for i in range(20)]
        wants = [
            ops.moe_finalize_sharded(shard(sl, rank, world), wt, workspace, norm_weight=nw) for sl, wt, nw in inputs
        ]
        part = shard(inputs[0][0], rank, world).clone()
        wts, nws = inputs[0][1].clone(), inputs[0][2].clone()
        out = torch.empty_like(wants[0])
        ops.moe_finalize_sharded(part, wts, workspace, norm_weight=nws, out=out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ops.moe_finalize_sharded(part, wts, workspace, norm_weight=nws, out=out)
        for i, (sl, wt, nw) in enumerate(inputs):
            part.copy_(shard(sl, rank, world))
            wts.copy_(wt)
            nws.copy_(nw)
            if rank == i % world:
                torch.cuda._sleep(2_000_000)
            graph.replay()
            assert torch.equal(out, wants[i]), i
        del graph
        # The per-token tags are int32 counters: calls continue across their wrap to negative values.
        torch.cuda.synchronize()
        dist.barrier()
        workspace.word_tags.fill_(2**31 - 3)
        torch.cuda.synchronize()
        dist.barrier()
        for i in range(4):
            sl, wt, nw = inputs[i]
            got = ops.moe_finalize_sharded(shard(sl, rank, world), wt, workspace, norm_weight=nw)
            assert torch.equal(got, wants[i]), i
        tag = int(workspace.word_tags[0].item())
        assert tag == -2**31 + 1
        # The last call's words (an odd tag) are in the odd half of this rank's buffer: (rank, token, slot) of every
        # source rank, the tag in the low 32 bits.
        from triton.tlx.ops.kernels.collectives.all_reduce.gfx950 import WORD_TOKENS, WORD_TOPK

        class _Words:
            __cuda_array_interface__ = {
                "shape": (2, world, WORD_TOKENS, WORD_TOPK), "typestr": "<i8", "version": 3, "data":
                (int(workspace.word_ptrs[rank].item()), False)
            }

        torch.cuda.synchronize()
        dist.barrier()
        words = torch.as_tensor(_Words(), device=slots.device)
        T, K = weights.shape
        assert bool(((words[1, :, :T, :K] & 0xFFFFFFFF) == (tag & 0xFFFFFFFF)).all())
        # After 2^32 calls the tag skips 0, the tag of a cleared word: right after reset() a rank that is late must
        # still be waited for (with tag 0 the others took its cleared words as partials of 0).
        workspace.reset()
        workspace.word_tags.fill_(-1)
        torch.cuda.synchronize()
        dist.barrier()
        for i in range(3):
            if rank == i % world:
                torch.cuda._sleep(20_000_000)
            sl, wt, nw = inputs[4 + i]
            got = ops.moe_finalize_sharded(shard(sl, rank, world), wt, workspace, norm_weight=nw)
            assert torch.equal(got, wants[4 + i]), i
        assert int(workspace.word_tags[0].item()) == 4
        # A rank that does not make a call: the others give up after timeout_s and set the error word of every rank;
        # while it is set, calls return at once (no wait, no output); reset() recovers. The variant is compiled (and
        # its first launch barriered) by a call of every rank first.
        part = shard(slots, rank, world)
        ops.moe_finalize_sharded(part, weights, workspace, norm_weight=norm_weight, timeout_s=0.5, trap=False)
        torch.cuda.synchronize()
        dist.barrier()
        start = time.monotonic()
        if rank != 0:
            ops.moe_finalize_sharded(part, weights, workspace, norm_weight=norm_weight, timeout_s=0.5, trap=False)
        torch.cuda.synchronize()
        dist.barrier()
        assert int(workspace.err.item()) == 1 and time.monotonic() - start < 30
        start = time.monotonic()
        mark = torch.full((weights.shape[0], part.shape[1]), -1, dtype=torch.int16, device="cuda")
        for _ in range(3):
            ops.moe_finalize_sharded(part, weights, workspace, norm_weight=norm_weight, timeout_s=0.5, trap=False,
                                     out=mark.view(torch.bfloat16))
        torch.cuda.synchronize()
        assert int(workspace.err.item()) == 1 and time.monotonic() - start < 5
        assert bool((mark == -1).all())
        workspace.reset()
        got = ops.moe_finalize_sharded(part, weights, workspace, norm_weight=norm_weight)
        _check(got, slots, weights, norm_weight, rank, world)
        # An FP32 norm weight (not representable in BF16: rounded with the gain, as a BF16 one) and a large eps.
        nw32 = torch.randn(norm_weight.shape, generator=torch.Generator().manual_seed(5)).cuda() * 0.1
        for acc in ("bf16", "fp32"):
            got = ops.moe_finalize_sharded(shard(slots, rank, world), weights, workspace, norm_weight=nw32, eps=1e-2,
                                           gain_center=1.0, accumulate=acc)
            want, magnitude = reference(slots, weights, nw32, eps=1e-2, gain_center=1.0, magnitude=True, accumulate=acc)
            _close(got, shard(want, rank, world), shard(magnitude, rank, world))
        assert int(workspace.err.item()) == 0
        workspace.close()
        with pytest.raises(ValueError, match="closed"):
            workspace.reset()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
@pytest.mark.parametrize("world", [2, 4, 8])
def test_matches_reference(world):
    _spawn(_worker, world)


def _stress_worker(rank, world, port, replays):
    import random

    import torch.distributed as dist

    _init(rank, world, port)
    try:
        workspace = ops.all_reduce_workspace(1 << 16)
        LAYERS = 8
        # Graphs of 8 calls (T = 2, 16 or 64), each replayed with one of three input sets copied in first, so a word
        # taken from an earlier call gives a wrong row; every output compared bitwise with eager calls.
        cases = []
        for T in (2, 16, 64):
            shape = MoeFinalizeShardedShape(T, 4096, 8)
            sets = [[full_inputs(shape, seed=1000 * T + 10 * v + i) for i in range(LAYERS)] for v in range(3)]
            wants = [[
                ops.moe_finalize_sharded(shard(sl, rank, world), wt, workspace, norm_weight=nw) for sl, wt, nw in layer
            ] for layer in sets]
            static = [(shard(sl, rank, world).clone(), wt.clone(), nw.clone()) for sl, wt, nw in sets[0]]
            outs = [torch.empty_like(w) for w in wants[0]]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for (sl, wt, nw), o in zip(static, outs):
                    ops.moe_finalize_sharded(sl, wt, workspace, norm_weight=nw, out=o)
            cases.append((graph, static, sets, outs, wants))
        torch.cuda.synchronize()
        dist.barrier()
        # The replays start just below the int32 wrap of the tags and cross it.
        workspace.word_tags.fill_(2**31 - 100)
        torch.cuda.synchronize()
        dist.barrier()
        rng = random.Random(77)
        bad = torch.zeros((), dtype=torch.int64, device="cuda")
        for _ in range(replays):
            graph, static, sets, outs, wants = cases[rng.randrange(len(cases))]
            v = rng.randrange(3)
            for (sl, wt, nw), (fs, fw, fn) in zip(static, sets[v]):
                sl.copy_(shard(fs, rank, world))
                wt.copy_(fw)
                nw.copy_(fn)
            delays = [rng.randrange(200_000) if rng.random() < 0.3 else 0 for _ in range(world)]
            if delays[rank]:
                torch.cuda._sleep(delays[rank])
            graph.replay()
            for o, w in zip(outs, wants[v]):
                bad += (o.view(torch.int16) != w.view(torch.int16)).any(1).sum()
        torch.cuda.synchronize()
        assert int(bad.item()) == 0, f"{int(bad.item())} wrong rows in {replays * LAYERS} calls on rank {rank}"
        assert int(workspace.err.item()) == 0
        del cases
        workspace.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
def test_replay_stress():
    # A cross-rank race shows up only over many calls: 104,000 calls in graph replays, inputs changing from replay to
    # replay, random late ranks, across the int32 wrap of the tags.
    _spawn(_stress_worker, 8, 13000)
