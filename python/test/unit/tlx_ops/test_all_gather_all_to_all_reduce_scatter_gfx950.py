"""Public ``tlx.ops.all_gather``, ``tlx.ops.all_to_all`` and ``tlx.ops.reduce_scatter`` coverage for gfx950."""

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
from triton.tlx.ops.kernels.collectives.all_reduce.gfx950 import Workspace

_SPAWN_TIMEOUT_SECONDS = 900
OPS = ("all_gather", "all_to_all", "reduce_scatter")
# Sequence-parallel prefill shapes (rows per rank, width) and decode-sized ones, with widths that are and are not
# powers of two; the byte collectives also run FP8 and FP32 rows.
GATHER_SHAPES = ((1, 8), (3, 4096), (64, 1280), (2048, 1280), (17, 24))
A2A_SHAPES = ((1, 8), (5, 1280), (256, 1024), (2048, 1280))
RS_SHAPES = ((1, 4096), (4, 8192), (300, 4096), (2048, 1024))


def _count_gfx950(queue):
    queue.put(torch.cuda.device_count() if is_hip_cdna4() else 0)


@functools.lru_cache(maxsize=None)
def _gpus():
    """gfx950 device count, probed in a child so this process can still fork GPU workers."""
    if torch.cuda.is_initialized():
        return torch.cuda.device_count() if is_hip_cdna4() else 0
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    probe = ctx.Process(target=_count_gfx950, args=(queue, ))
    probe.start()
    count = queue.get(timeout=120)
    probe.join()
    return count


def test_catalog_entries():
    specs = {spec.op: spec for spec in CATALOG if spec.arch == "gfx950"}
    for op in OPS:
        spec = specs[op]
        assert not spec.supports_backward
        assert all(spec.accepts(dict(world=w)) for w in (2, 4, 8))
        assert not spec.accepts(dict(world=3)) and not spec.accepts(dict(world=16))
    assert not specs["all_gather"].dtypes and not specs["all_to_all"].dtypes
    assert specs["reduce_scatter"].dtypes == frozenset({"bfloat16"})


def test_ops_are_exported():
    for name in OPS:
        assert name in ops.__all__


class _OtherWorkspace:
    world = 8

    def holds(self, x):
        return False

    def offset(self, x):
        return None


class _HoldingWorkspace(_OtherWorkspace):

    def holds(self, x):
        return True

    def offset(self, x):
        return 0


def test_rejects_invalid_inputs():
    x = torch.zeros(8, 16, dtype=torch.bfloat16)
    for op in OPS:
        with pytest.raises(InvalidInput, match="workspace.input"):
            getattr(ops, op)(x, _OtherWorkspace())
    with pytest.raises(InvalidInput, match="16-byte"):
        ops.all_gather(torch.zeros(1, 4, dtype=torch.bfloat16), _HoldingWorkspace())
    with pytest.raises(InvalidInput, match="8 blocks"):
        ops.all_to_all(torch.zeros(4, 16, dtype=torch.bfloat16), _HoldingWorkspace())
    with pytest.raises(InvalidInput, match="16-byte"):
        ops.all_to_all(torch.zeros(8, 4, dtype=torch.bfloat16), _HoldingWorkspace())
    with pytest.raises(InvalidInput, match="multiple of 8"):
        ops.reduce_scatter(torch.zeros(12, 16, dtype=torch.bfloat16), _HoldingWorkspace())
    with pytest.raises(InvalidInput, match="BF16"):
        ops.reduce_scatter(x.float(), _HoldingWorkspace())
    with pytest.raises(InvalidInput, match="contiguous input"):
        ops.all_gather(torch.zeros(16, 16, dtype=torch.bfloat16)[:, :8], _HoldingWorkspace())
    with pytest.raises(InvalidInput, match="out of shape"):
        ops.all_gather(x, _HoldingWorkspace(), out=torch.zeros(8, 16, dtype=torch.bfloat16))
    # Each out[p] must be contiguous: a column slice is not.
    out = torch.zeros(8, 2, 32, dtype=torch.bfloat16)[:, :, :16]
    with pytest.raises(InvalidInput, match="out of shape"):
        ops.all_to_all(torch.zeros(8, 2, 16, dtype=torch.bfloat16), _HoldingWorkspace(), out=out)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn(worker, world, *args):
    if torch.cuda.is_initialized():
        # A forkserver child unpickles the worker by module name, which must not depend on pytest's import mode.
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


def _block(shape, rank, seed, dtype):
    """Rank ``rank``'s distinct block of ``shape`` in ``dtype`` (random bits for the byte collectives)."""
    gen = torch.Generator(device="cuda").manual_seed(seed * 1000 + rank)
    if dtype == torch.bfloat16:
        return (torch.randn(shape, device="cuda", generator=gen) * 2).to(dtype)
    if dtype == torch.float32:
        return torch.randn(shape, device="cuda", generator=gen)
    return torch.randint(0, 256, shape, device="cuda", generator=gen, dtype=torch.uint8).view(dtype)


def _same_bits(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _collectives_worker(rank, world, port):
    import torch.distributed as dist

    _init(rank, world, port)
    try:
        largest = max(world * r * w for r, w in (*GATHER_SHAPES, *A2A_SHAPES, *RS_SHAPES)) * 2
        workspace = ops.all_reduce_workspace(largest)
        for seed, dtype in enumerate((torch.bfloat16, torch.float8_e4m3fn, torch.float32)):
            for rows, width in GATHER_SHAPES:
                if rows * width * dtype.itemsize % 16:
                    continue
                x = workspace.input(rows, width, dtype=dtype)
                x.copy_(_block((rows, width), rank, seed, dtype))
                got = ops.all_gather(x, workspace)
                want = torch.cat([_block((rows, width), r, seed, dtype) for r in range(world)])
                assert _same_bits(got, want), f"all_gather rank {rank} {dtype} {rows}x{width}"
            for rows, width in A2A_SHAPES:
                if rows * width * dtype.itemsize % 16:
                    continue
                x = workspace.input(world, rows, width, dtype=dtype)
                x.copy_(_block((world, rows, width), rank, seed, dtype))
                want = torch.stack([_block((world, rows, width), p, seed, dtype)[rank] for p in range(world)])
                assert _same_bits(ops.all_to_all(x, workspace), want), f"all_to_all rank {rank} {dtype} {rows}x{width}"
                # Received into a row range of a larger tensor: every block lands there and nothing else is written.
                recv = torch.full((world, rows + 3, width * dtype.itemsize), 7, device="cuda",
                                  dtype=torch.uint8).view(dtype)
                ops.all_to_all(x, workspace, out=recv[:, 1:rows + 1])
                assert _same_bits(recv[:, 1:rows + 1], want), f"strided all_to_all rank {rank} {dtype}"
                untouched = torch.cat([recv[:, :1], recv[:, rows + 1:]], dim=1)
                assert bool((untouched.view(torch.uint8) == 7).all()), f"all_to_all wrote outside out, rank {rank}"
        # Inputs at an offset inside the workspace (the same view on every rank), and all_to_all input blocks that
        # are a row range of a larger symmetric tensor.
        rows, width = 64, 1280
        big = workspace.input(world, rows + 5, width)
        big.copy_(_block((world, rows + 5, width), rank, 7, torch.bfloat16))
        want = torch.stack(
            [_block((world, rows + 5, width), p, 7, torch.bfloat16)[rank, 2:rows + 2] for p in range(world)])
        assert torch.equal(ops.all_to_all(big[:, 2:rows + 2], workspace), want), f"strided input rank {rank}"
        buf = workspace.input(2 * rows, width)
        buf[rows:].copy_(_block((rows, width), rank, 8, torch.bfloat16))
        want = torch.cat([_block((rows, width), r, 8, torch.bfloat16) for r in range(world)])
        assert torch.equal(ops.all_gather(buf[rows:], workspace), want), f"offset all_gather rank {rank}"
        buf = workspace.input(2 * world * rows, width)
        parts = [_block((world * rows, width), r, 9, torch.bfloat16) for r in range(world)]
        buf[world * rows:].copy_(parts[rank])
        got = ops.reduce_scatter(buf[world * rows:], workspace)
        buf[:world * rows].copy_(parts[rank])
        assert torch.equal(got, ops.reduce_scatter(buf[:world * rows], workspace)), f"offset reduce_scatter rank {rank}"
        for seed, (rows, width) in enumerate(RS_SHAPES):
            x = workspace.input(world * rows, width)
            parts = [_block((world * rows, width), r, seed, torch.bfloat16) for r in range(world)]
            x.copy_(parts[rank])
            got = ops.reduce_scatter(x, workspace)
            total = parts[0].float()
            for p in parts[1:]:
                total = total + p.float()
            want = total.to(torch.bfloat16)[rank * rows:(rank + 1) * rows]
            # The in-register sum over the ranks may associate as a tree (stock Triton does for 4 ranks), so an
            # element can sit one BF16 ulp from the sequential reference; all_reduce shares the sum, so the bitwise
            # contract is against it.
            torch.testing.assert_close(got.float(), want.float(), rtol=2**-7, atol=0)
            x.copy_(parts[rank])
            assert torch.equal(ops.all_reduce(x, workspace)[rank * rows:(rank + 1) * rows], got), \
                f"reduce_scatter differs from all_reduce, rank {rank} {rows}x{width}"
        workspace.close()
        # Without the scratch buffer everything but the two-shot all-reduce works.
        rows, width = 64, 1280
        lean = Workspace(world * rows * width, scratch=False)
        x = lean.input(world * rows, width)
        parts = [_block((world * rows, width), r, 11, torch.bfloat16) for r in range(world)]
        x.copy_(parts[rank])
        assert torch.equal(ops.all_gather(x[:rows], lean), torch.cat([p[:rows] for p in parts]))
        assert ops.reduce_scatter(x, lean).isfinite().all()
        with pytest.raises(ValueError, match="scratch"):
            ops.all_reduce(x, lean)
        lean.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _graph_worker(rank, world, port):
    import torch.distributed as dist

    _init(rank, world, port)
    try:
        rows, width = 64, 1280
        workspace = ops.all_reduce_workspace(world * rows * width, scratch=False)
        assert not workspace.scratch
        x = workspace.input(world, rows, width)
        gathered = torch.empty(world * world, rows, width, dtype=torch.bfloat16, device="cuda")
        exchanged = torch.empty_like(x)
        scattered = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ops.all_to_all(x, workspace, out=exchanged)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ops.all_gather(x, workspace, out=gathered)
            ops.all_to_all(x, workspace, out=exchanged)
            ops.reduce_scatter(x.view(world * rows, width), workspace, out=scattered)
        for seed in range(3):
            parts = [_block((world, rows, width), r, seed, torch.bfloat16) for r in range(world)]
            x.copy_(parts[rank])
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(gathered, torch.cat(parts)), f"graph all_gather rank {rank} seed {seed}"
            assert torch.equal(exchanged, torch.stack([p[rank] for p in parts])), f"graph all_to_all rank {rank}"
            total = parts[0].float()
            for p in parts[1:]:
                total = total + p.float()
            want = total.to(torch.bfloat16).view(world * rows, width)[rank * rows:(rank + 1) * rows]
            torch.testing.assert_close(scattered.float(), want.float(), rtol=2**-7, atol=0)
        workspace.close()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4, 8])
def test_collectives(world):
    if _gpus() < world:
        pytest.skip(f"Requires {world} gfx950 GPUs")
    _spawn(_collectives_worker, world)


@pytest.mark.parametrize("world", [4, 8])
def test_graph_capture(world):
    if _gpus() < world:
        pytest.skip(f"Requires {world} gfx950 GPUs")
    _spawn(_graph_worker, world)
