"""``tlx.ops.moe_mxfp4_mids_all_gather`` on gfx950: the tensor-parallel experts' MXFP4 intermediate, gathered."""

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
from triton.tlx.ops import InvalidInput
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.collectives.fused.moe_mxfp4_mids_all_gather._shapes import (CORRECTNESS_SHAPES,
                                                                                        MoeMxfp4MidsAllGatherShape,
                                                                                        inputs, rank_bytes, reference)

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
    spec = next(s for s in CATALOG if s.op == "moe_mxfp4_mids_all_gather" and s.arch == "gfx950")
    assert spec.dtypes == frozenset({"uint8"}) and not spec.supports_backward
    assert spec.accepts(dict(T=64, K=8, B=256, S=16, world=8)) and spec.accepts(dict(T=1, K=4, B=16, S=2, world=2))
    assert not spec.accepts(dict(T=1, K=8, B=24, S=16, world=8)) and not spec.accepts(
        dict(T=1, K=8, B=256, S=3, world=8))
    assert not spec.accepts(dict(T=1, K=8, B=256, S=16, world=6))
    assert "moe_mxfp4_mids_all_gather" in ops.__all__


class _Workspace:
    world = 8
    closed = False
    gather_ptrs = None
    gather_bytes = 1 << 20
    device = torch.device("cuda", 0)


def test_rejects_bad_inputs():
    mids = torch.zeros(2, 8, 256, dtype=torch.uint8)
    scales = torch.zeros(320, 16, dtype=torch.uint8)
    valid = torch.zeros(2, dtype=torch.int32)
    for kw in (dict(mids=mids.float()), dict(mids=mids[..., :24]), dict(mids=mids[:, :, ::2]),
               dict(mid_scales=scales[:300]), dict(mid_scales=scales[:, :3]), dict(num_valid_ids=valid.long()),
               dict(mid_scales=torch.zeros(1 << 16, 16, dtype=torch.uint8)), dict(timeout_s=-1.0),
               dict(timeout_s=float("inf"))):
        args = dict(mids=mids, mid_scales=scales, num_valid_ids=valid, workspace=_Workspace())
        args.update(kw)
        with pytest.raises(InvalidInput):
            ops.moe_mxfp4_mids_all_gather(**args)
    with pytest.raises(InvalidInput, match="all_reduce_workspace"):
        ops.moe_mxfp4_mids_all_gather(mids, scales, valid, object())


@pytest.mark.skipif(_gpus() < 1, reason="Requires a gfx950 GPU")
def test_rejects_other_device_or_unaligned():

    class _Ws(_Workspace):
        pass

    mids = torch.zeros(2 * 8 * 256 + 16, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(320, 16, dtype=torch.uint8, device="cuda")
    valid = torch.zeros(2, dtype=torch.int32, device="cuda")
    with pytest.raises(InvalidInput, match="aligned"):
        ops.moe_mxfp4_mids_all_gather(mids[1:-15].view(2, 8, 256), scales, valid, _Ws())
    _Ws.device = torch.device("cuda", 1)
    with pytest.raises(InvalidInput, match="device"):
        ops.moe_mxfp4_mids_all_gather(mids[:-16].view(2, 8, 256), scales, valid, _Ws())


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


def _check(got, shape, rank, world, seed):
    out, out_scales = got
    parts = [inputs(shape, r, seed)[:2] for r in range(world)]
    want, want_scales, blocks = reference(parts, int(inputs(shape, rank, seed)[2][0]))
    assert torch.equal(out, want)
    valid = blocks * world * 32 * shape.S
    assert torch.equal(out_scales.view(-1)[:valid], want_scales.view(-1)[:valid])


def _worker(rank, world, port):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=5))
    try:
        workspace = ops.all_reduce_workspace(1 << 16, gather_bytes=max(rank_bytes(s) for s in CORRECTNESS_SHAPES))
        # Shapes in a row with different program counts and halves, three rounds of different bytes.
        for seed in range(3):
            for shape in CORRECTNESS_SHAPES:
                _check(ops.moe_mxfp4_mids_all_gather(*inputs(shape, rank, seed), workspace), shape, rank, world, seed)
        # A graph of one call replays it into the same half every time: the started-flag barrier must keep a fast
        # rank from overwriting results that a slower rank still reads.
        shape = MoeMxfp4MidsAllGatherShape(16, 8, 256, 256, 16)
        mids, scales, valid = inputs(shape, rank, 0)
        ops.moe_mxfp4_mids_all_gather(mids, scales, valid, workspace)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = ops.moe_mxfp4_mids_all_gather(mids, scales, valid, workspace)
        seeds = range(4)
        new = [inputs(shape, rank, seed) for seed in seeds]
        results = []
        for seed in seeds:
            for dst, src in zip((mids, scales, valid), new[seed]):
                dst.copy_(src)
            graph.replay()
            # One rank reads its results late, while the others already replay again.
            if rank == seed % world:
                torch.cuda._sleep(2_000_000)
            results.append(tuple(t.clone() for t in got))
        for seed in seeds:
            _check(results[seed], shape, rank, world, seed)
        # Across the int32 wrap of the call counts, with program counts that change from call to call and one rank
        # late each time: no wait may pass on a flag of another call or of another program.
        workspace.reset()
        workspace.gather_state.fill_(2**31 - 3)
        torch.cuda.synchronize()
        dist.barrier()
        cycle = [MoeMxfp4MidsAllGatherShape(t, 8, 256, 256, 16) for t in (64, 1, 16, 64, 4, 32)]
        for i, shape in enumerate(cycle):
            if rank == i % world:
                torch.cuda._sleep(20_000_000)
            got = ops.moe_mxfp4_mids_all_gather(*inputs(shape, rank, 10 + i), workspace)
            torch.cuda.synchronize()
            _check(got, shape, rank, world, 10 + i)
        assert int(workspace.gather_state[0].item()) == -2**31 + 3
        # A same-half call whose started flags were last written long ago (here: cleared by reset() while the counts are
        # 2^32 - 10 calls on): the barrier must wait for the slow rank's flag of this call, not pass on the old one.
        workspace.reset()
        state = workspace.gather_state.view(-1, 3)
        state[:, 0] = -11
        state[:, 1:] = -13
        # The done flags hold the last call's count, as every call writes them; the started flags keep their old value.
        workspace._gflags.view(torch.int32)[:world * 64] = -11
        torch.cuda.synchronize()
        dist.barrier()
        shape = MoeMxfp4MidsAllGatherShape(16, 8, 256, 256, 16)
        got = ops.moe_mxfp4_mids_all_gather(*inputs(shape, rank, 30), workspace)
        if rank == 1:
            torch.cuda._sleep(50_000_000)
        first = tuple(t.clone() for t in got)
        workspace.gather_calls -= 1
        second = ops.moe_mxfp4_mids_all_gather(*inputs(shape, rank, 31), workspace)
        torch.cuda.synchronize()
        _check(first, shape, rank, world, 30)
        _check(second, shape, rank, world, 31)
        # A rank that does not make a call: the others give up after timeout_s and set the error word of every rank;
        # while it is set, calls return at once (no wait); reset() recovers.
        shape = MoeMxfp4MidsAllGatherShape(16, 8, 256, 256, 16)
        args = inputs(shape, rank, 20)
        # The variant is compiled (and its first launch barriered) by a call of every rank first.
        ops.moe_mxfp4_mids_all_gather(*args, workspace, timeout_s=0.5, trap=False)
        torch.cuda.synchronize()
        dist.barrier()
        start = time.monotonic()
        if rank != 0:
            ops.moe_mxfp4_mids_all_gather(*args, workspace, timeout_s=0.5, trap=False)
        torch.cuda.synchronize()
        dist.barrier()
        assert int(workspace.err.item()) == 1 and time.monotonic() - start < 30
        start = time.monotonic()
        for _ in range(3):
            ops.moe_mxfp4_mids_all_gather(*args, workspace, timeout_s=0.5, trap=False)
        torch.cuda.synchronize()
        assert int(workspace.err.item()) == 1 and time.monotonic() - start < 5
        workspace.reset()
        _check(ops.moe_mxfp4_mids_all_gather(*args, workspace), shape, rank, world, 20)
        assert int(workspace.err.item()) == 0
        workspace.close()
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

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=5))
    try:
        shapes = [MoeMxfp4MidsAllGatherShape(T, 8, 256, 256, 16) for T in (2, 16, 64)]
        workspace = ops.all_reduce_workspace(1 << 16, gather_bytes=max(rank_bytes(s) for s in shapes))
        LAYERS = 8
        # Graphs of 8 calls, each result copied out inside the graph (a result is valid until the next call), each
        # graph replayed with one of three input sets copied in first; every result compared bitwise with eager calls.
        cases = []
        for shape in shapes:
            sets = [[inputs(shape, rank, 1000 * shape.tokens + 10 * v + i) for i in range(LAYERS)] for v in range(3)]
            wants = []
            for layer in sets:
                wants.append([tuple(t.clone() for t in ops.moe_mxfp4_mids_all_gather(*a, workspace)) for a in layer])
            static = [tuple(t.clone() for t in a) for a in sets[0]]
            outs = [tuple(torch.empty_like(t) for t in w) for w in wants[0]]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for a, o in zip(static, outs):
                    for dst, src in zip(o, ops.moe_mxfp4_mids_all_gather(*a, workspace)):
                        dst.copy_(src)
            # Scale blocks past the sort's valid rows hold stale bytes: only the valid ones are compared.
            sizes = [[-(-int(a[2][0]) // 32) * world * 32 * shape.S for a in layer] for layer in sets]
            cases.append((graph, static, sets, outs, wants, sizes))
        torch.cuda.synchronize()
        dist.barrier()
        # The replays start just below the int32 wrap of the call counts and cross it.
        workspace.gather_state.fill_(2**31 - 100)
        torch.cuda.synchronize()
        dist.barrier()
        rng = random.Random(78)
        bad = torch.zeros((), dtype=torch.int64, device="cuda")
        for _ in range(replays):
            graph, static, sets, outs, wants, sizes = cases[rng.randrange(len(cases))]
            v = rng.randrange(3)
            for dst, src in zip(static, sets[v]):
                for d, s_ in zip(dst, src):
                    d.copy_(s_)
            delays = [rng.randrange(200_000) if rng.random() < 0.3 else 0 for _ in range(world)]
            if delays[rank]:
                torch.cuda._sleep(delays[rank])
            graph.replay()
            for o, w, n in zip(outs, wants[v], sizes[v]):
                bad += (o[0] != w[0]).sum() + (o[1].view(-1)[:n] != w[1].view(-1)[:n]).sum()
        torch.cuda.synchronize()
        assert int(bad.item()) == 0, f"{int(bad.item())} wrong bytes in {replays * LAYERS} calls on rank {rank}"
        assert int(workspace.err.item()) == 0
        del cases
        workspace.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_gpus() < 8, reason="Requires 8 gfx950 GPUs")
def test_replay_stress():
    # A cross-rank race shows up only over many calls: 104,000 calls in graph replays, inputs changing from replay to
    # replay, random late ranks, across the int32 wrap of the call counts.
    _spawn(_stress_worker, 8, 13000)
