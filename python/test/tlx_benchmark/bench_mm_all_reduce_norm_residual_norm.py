"""Eight-rank timing of ``tlx.ops.mm_all_reduce_norm_residual_norm``.

The single-process harness cannot drive a collective: ``supported()`` is false there, and running this file forks
one process per GPU instead. Every side is the replay of a graph of 20 calls, timed per rank and reduced by max over
ranks, median over rounds. Before each replay the ranks queue a device sleep, so the graph launch is off the clock, then
run one aligning call, so they start together: the times exclude rank skew. The boundary is the one after attention
(per-channel gate, pre-norm weight). Columns, in us per call:

- ``fused``: ``tlx.ops.mm_all_reduce_norm_residual_norm``; ``unfused``: ``tlx.ops.mm`` of the rank's slice into the
  all-reduce input, then ``tlx.ops.all_reduce_norm_residual_norm``.

    python python/test/tlx_benchmark/bench_mm_all_reduce_norm_residual_norm.py [--suite gfx950_1] [--world 8]
"""

from __future__ import annotations

import argparse
import datetime
import multiprocessing as mp
import os
import pathlib
import queue as queue_module
import statistics
import sys
import tempfile
import traceback

from triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm._shapes import FOCUS as SHAPE_SUITES
from triton.tlx.ops.kernels.collectives.fused.mm_all_reduce_norm_residual_norm._shapes import (
    SYNTHETIC, MmAllReduceNormResidualNormShape, label)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _harness import Case, driver  # noqa: E402

OP = "mm_all_reduce_norm_residual_norm"
REF_NAME = "tlx.ops.mm then tlx.ops.all_reduce_norm_residual_norm, timed by this file's multi-rank main"
EXTRA_COLUMNS = ()


def cases(synthetic: bool = False, suites=None) -> list[Case]:
    shapes = SYNTHETIC if synthetic else SHAPE_SUITES.shapes(driver.arch(), suites)
    return [Case(op=OP, arch=driver.arch(), dtype="bfloat16", shape=tuple(s), label=label(s)) for s in shapes]


def prepare(case: Case, space: str):
    raise NotImplementedError(f"{OP} is a collective; run {pathlib.Path(__file__).name} directly "
                              f"({label(MmAllReduceNormResidualNormShape(*case.shape))})")


def _time(fn, iters=20, rounds=15):
    import torch
    import torch.distributed as dist

    for _ in range(3):
        fn()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    samples = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda._sleep(4_000_000)
        fn()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        t = torch.tensor(start.elapsed_time(end) * 1e3 / iters, device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        samples.append(t.item())
    return statistics.median(samples)


def _worker(rank, world, init_file, suites, queue):
    try:
        import torch
        import torch.distributed as dist
        from triton.tlx import ops
        from triton.tlx.ops.kernels.fused.norm_residual_norm._shapes import NormResidualNormShape, inputs

        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world,
                                device_id=torch.device("cuda", rank), timeout=datetime.timedelta(minutes=10))
        shapes = SHAPE_SUITES.shapes("gfx950", suites)
        workspaces = {H: ops.mm_all_reduce_norm_residual_norm_workspace(H) for H in sorted({s.H for s in shapes})}
        ar_workspace = ops.all_reduce_workspace(max(s.tokens * s.H for s in shapes))
        gen = torch.Generator(device="cuda").manual_seed(1 + rank)
        if rank == 0:
            print(f"{'shape':<52}{'fused':>9}{'unfused':>9}", flush=True)
        for shape in shapes:
            x = torch.randn(shape.tokens, shape.K, device="cuda", generator=gen).to(torch.bfloat16)
            weight = (torch.randn(shape.H, shape.K, device="cuda", generator=gen) * 0.02).to(torch.bfloat16)
            kw = inputs(NormResidualNormShape(shape.tokens, shape.H, "attn"))
            kw.pop("branch")
            stream = kw.pop("stream")
            partial = ar_workspace.input(shape.tokens, shape.H)
            out = torch.empty(shape.tokens, shape.H, device="cuda", dtype=torch.bfloat16)
            new_stream = torch.empty(shape.tokens, shape.H, device="cuda")

            def unfused():
                ops.mm(x, weight.t(), out=partial, b_static=True)
                ops.all_reduce_norm_residual_norm(stream, partial, ar_workspace, **kw, out=out, new_stream=new_stream)

            def fused():
                ops.mm_all_reduce_norm_residual_norm(x, weight, stream, workspaces[shape.H], **kw, out=out,
                                                     new_stream=new_stream)

            row = (_time(fused), _time(unfused))
            if rank == 0:
                print(f"{label(shape):<52}" + "".join(f"{t:9.2f}" for t in row), flush=True)
        for workspace in (*workspaces.values(), ar_workspace):
            workspace.close()
        dist.barrier()
        dist.destroy_process_group()
        queue.put((rank, None))
    except Exception:
        queue.put((rank, traceback.format_exc()))


def supported() -> bool:
    return False


_, default_json, run, _ = driver.bind(sys.modules[__name__])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", action="append", help="focus suite; repeat to combine (default: gfx950_all)")
    parser.add_argument("--world", type=int, default=8)
    args = parser.parse_args()
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    fd, init_file = tempfile.mkstemp(prefix="tlx_mm_all_reduce_norm_residual_norm_")
    os.close(fd)
    procs = [ctx.Process(target=_worker, args=(r, args.world, init_file, args.suite, queue)) for r in range(args.world)]
    for proc in procs:
        proc.start()
    failed = False
    pending = set(range(args.world))
    while pending:
        try:
            rank, error = queue.get(timeout=10)
        except queue_module.Empty:
            # A rank that died without reporting (a trap or a signal) leaves the others waiting: stop them.
            crashed = [r for r in sorted(pending) if procs[r].exitcode not in (None, 0)]
            if crashed:
                failed = True
                for r in crashed:
                    print(f"rank {r} exited with code {procs[r].exitcode} without a result", flush=True)
                for proc in procs:
                    proc.terminate()
                break
            continue
        pending.discard(rank)
        if error:
            failed = True
            print(f"rank {rank} failed:\n{error}", flush=True)
    for proc in procs:
        proc.join()
    pathlib.Path(init_file).unlink(missing_ok=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
