"""Compile one ATen GEMM op under a fixed ``tlx_mode``, for tests and benchmarks."""

from __future__ import annotations

import functools

import torch
from torch._inductor import config

_OPS = {"mm": torch.mm, "addmm": torch.addmm, "bmm": torch.bmm}


@functools.lru_cache(maxsize=None)
def _compiled(op, mode):
    # Keep force and reference graphs distinct: otherwise Dynamo can reuse the
    # artifact compiled under whichever tlx_mode happened to run first.
    fn = _OPS[op]

    def f(*args):
        return fn(*args)

    return torch.compile(f, dynamic=False)


def run(op, *args, mode="allow"):
    """Run ``op`` with the TLX templates on; ``force`` keeps only TLX candidates."""
    # torchTLX is independent of max_autotune: TLX configs come from the
    # template heuristics.
    with config.patch({"triton.tlx_mode": mode, "max_autotune": False, "max_autotune_gemm": False}):
        return _compiled(op, mode)(*args)


def ref(op, *args):
    """Run the same graph through stock Inductor, with TLX disabled."""
    with config.patch({"triton.tlx_mode": None}):
        return _compiled(op, None)(*args)
