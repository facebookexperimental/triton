"""Perf and compile-time reporting for ``tlx.ops.grouped_mm``.

The reference is ``torch._grouped_mm`` on the same operands, which ``tlx.ops.grouped_mm`` matches bitwise. Both sides
are timed as a replay of a CUDA graph holding one call, so neither pays a Python launch per measurement.
"""

from __future__ import annotations

import pathlib
import sys

import torch
from triton.tlx.ops.kernels.grouped_mm._shapes import FOCUS as SHAPE_SUITES
from triton.tlx.ops.kernels.grouped_mm._shapes import SYNTHETIC, flops, inputs, label, reference

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _harness import Case, Prepared, close_enough, driver  # noqa: E402

OP = "grouped_mm"
REF_NAME = "torch._grouped_mm"
DEFAULT_SPACE = "heuristic"
EXTRA_COLUMNS = ()

DTYPES = {"bf16": torch.bfloat16}
REL_PRECISION = 1e-2


def shapes(synthetic: bool = False, suites=None) -> list:
    return list(SYNTHETIC if synthetic else SHAPE_SUITES.shapes(driver.arch(), suites))


def cases(synthetic: bool = False, suites=None) -> list[Case]:
    return [
        Case(op=OP, arch=driver.arch(), dtype=str(DTYPES[shape.dtype]).removeprefix("torch."), shape=tuple(shape[:-1]),
             label=label(*shape)) for shape in shapes(synthetic, suites)
    ]


def _graphed(fn):
    """A zero-argument callable whose first call runs ``fn`` eagerly (so the harness's cold-compile pass times the
    real first call, compilation included) and captures it in a CUDA graph; later calls replay the graph."""
    replay = []

    def call():
        if replay:
            return replay[0]()
        fn()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        replay.append(graph.replay)

    return call


def prepare(case: Case, space: str) -> Prepared:
    from triton.tlx.ops import grouped_mm

    groups, rows, k, n, b_layout, routing = case.shape
    a, b, offs = inputs(groups, rows, k, n, b_layout, routing, getattr(torch, case.dtype))

    def tlx_call():
        return grouped_mm(a, b, offs, space=space)

    ref_fn = _graphed(lambda: reference(a, b, offs))
    ref_fn()
    return Prepared(
        tlx_fn=_graphed(tlx_call),
        ref_fn=ref_fn,
        flop_count=flops(rows, k, n),
        check=lambda: close_enough(tlx_call(), reference(a, b, offs), REL_PRECISION),
    )


supported, default_json, run, main = driver.bind(sys.modules[__name__])

if __name__ == "__main__":
    raise SystemExit(main())
