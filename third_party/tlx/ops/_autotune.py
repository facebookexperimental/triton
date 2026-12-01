"""Opt-in autotuning helpers for `tlx.ops` kernels.

`refining_autotune` builds a Triton autotuner that times configs the way
kernels are benchmarked against vendor libraries, and re-times the closest
finishers before keeping one. A kernel opts in by constructing its autotuner
with it instead of `triton.autotune`:

    kernel = refining_autotune(my_kernel, configs, key=["M", "N", "K"])

Use it for large search spaces with many near-ties, or for short kernels whose
host launch overhead would otherwise dominate the timing.
"""

from __future__ import annotations

import copy
import functools
import math
from typing import Callable, Iterable

import torch
from triton.runtime.autotuner import Autotuner

__all__ = ["RefiningAutotuner", "bench_graph_read_flush", "refining_autotune", "with_kwargs"]


@functools.lru_cache(maxsize=None)
def _l2_flush_buffers(device):
    scratch = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=device).view(-1, 4096)
    return scratch, torch.empty(4096, dtype=torch.float32, device=device)


def bench_graph_read_flush(kernel_call, quantiles, rep_ms=100, reps=10):
    """Autotuner benchmark: CUDA graphs of [L2 flush, kernel] minus the flushes.

    Triton's default benchmarker zeroes its flush buffer, leaving L2 full of
    dirty lines whose write-back each timed call then pays, and it times each
    launch from the host, which charges launch overhead to short kernels (an
    80 us GEMM timed 95-127 us). Both skew the ranking of configs. The kernel
    call must be capturable in a CUDA graph.
    """
    scratch, sink = _l2_flush_buffers(torch.cuda.current_device())

    def flush():
        torch.sum(scratch, dim=0, out=sink)

    def capture(body):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            body()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(reps):
                    body()
        torch.cuda.current_stream().wait_stream(stream)
        return graph

    def replay_ms(graph):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    kernel_call()
    torch.cuda.synchronize()
    both = capture(lambda: (flush(), kernel_call()))
    flushes = capture(flush)
    both.replay()
    estimate_ms = replay_ms(both) / reps
    times = []
    for _ in range(max(5, int(rep_ms / max(estimate_ms * reps, 1e-3)))):
        times.append(max(replay_ms(both) - replay_ms(flushes), 0.0) / reps)
    return torch.quantile(torch.tensor(times), torch.tensor(quantiles)).tolist()


def with_kwargs(config, **kwargs):
    """A copy of `config` with `kwargs` merged into its meta-parameters."""
    variant = copy.copy(config)
    variant.kwargs = {**config.kwargs, **kwargs}
    return variant


class RefiningAutotuner(Autotuner):
    """Re-times the closest finishers of a fresh tuning before keeping one.

    A large space can leave hundreds of configs within a few percent of each
    other, so the minimum of one timing each mostly selects measurement luck.
    The configs within `refine_window` of the best (at most `refine_top`) are
    timed again in `refine_rounds` alternating rounds and the lowest median
    wins. `extra_finalists(config)` may return variants of a finalist to time
    alongside it, for knobs not worth searching over the whole space.
    """

    def __init__(self, *args, refine_window: float = 1.03, refine_top: int = 8, refine_rounds: int = 3,
                 extra_finalists: Callable[[object], Iterable[object]] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.refine_window = refine_window
        self.refine_top = refine_top
        self.refine_rounds = refine_rounds
        self.extra_finalists = extra_finalists

    def run(self, *args, **kwargs):
        known = set(self.cache)
        ret = super().run(*args, **kwargs)
        fresh = [key for key in self.cache if key not in known]
        timings = getattr(self, "configs_timings", None)
        if not fresh or not timings:
            return ret
        ranked = sorted((c for c in timings if math.isfinite(timings[c][0])), key=lambda c: timings[c][0])
        finalists = [c for c in ranked if timings[c][0] <= timings[ranked[0]][0] * self.refine_window]
        finalists = finalists[:self.refine_top]
        if self.extra_finalists is not None:
            finalists += [variant for c in list(finalists) for variant in self.extra_finalists(c)]
        if len(finalists) < 2:
            return ret
        samples = {c: [] for c in finalists}
        # `run` clears the named arguments `_bench` reads once it returns.
        self.nargs = dict(zip(self.arg_names, args))
        try:
            for r in range(self.refine_rounds):
                for config in finalists if r % 2 == 0 else finalists[::-1]:
                    samples[config].append(self._bench(*args, config=config, **kwargs)[0])
        finally:
            self.nargs = None
        self.cache[fresh[0]] = min(finalists, key=lambda c: sorted(samples[c])[len(samples[c]) // 2])
        # Leave the outputs and workspace as the kept config writes them.
        return super().run(*args, **kwargs)


def refining_autotune(fn, configs, key, *, prune_configs_by=None, reset_to_zero=None, restore_value=None, pre_hook=None,
                      post_hook=None, do_bench=bench_graph_read_flush, **refine_kwargs):
    """A `RefiningAutotuner` for `fn` timed with `bench_graph_read_flush` by default."""
    return RefiningAutotuner(fn, fn.arg_names, configs, key, reset_to_zero, restore_value, pre_hook=pre_hook,
                             post_hook=post_hook, prune_configs_by=prune_configs_by, do_bench=do_bench, **refine_kwargs)
