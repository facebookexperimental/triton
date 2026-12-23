"""Perf and compile-time reporting for ``tlx.ops.qk_norm_rope``, forward and backward.

The reference is the same computation (head RMSNorm, query scale, RoPE, query split) in eager torch compiled by
``torch.compile``, differentiated by autograd: what a model gets without a fused kernel. The op is memory bound, so
the case's ``flop_count`` is its compulsory traffic in bytes (see ``_shapes.traffic_bytes``) and the ``TF/s`` columns
read as TB/s of achieved bandwidth.
"""

from __future__ import annotations

import pathlib
import sys

import torch
from triton.tlx.ops.kernels.fused.qk_norm_rope._shapes import FOCUS as SHAPE_SUITES
from triton.tlx.ops.kernels.fused.qk_norm_rope._shapes import (SYNTHETIC, QKNormRopeShape, flatten, inputs, label,
                                                               output_grads, reference, traffic_bytes)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _harness import Case, Prepared, driver  # noqa: E402

OP = "qk_norm_rope"
REF_NAME = "torch.compile of the eager norm, scale and RoPE"
DEFAULT_SPACE = "heuristic"
EXTRA_COLUMNS = (("MB", "mb"), )
COLD_COMPILE = "first"
DIRECTIONS = ("fwd", "bwd")


def shapes(synthetic: bool = False, suites=None) -> list:
    return list(SYNTHETIC if synthetic else SHAPE_SUITES.shapes(driver.arch(), suites))


def cases(synthetic: bool = False, suites=None) -> list[Case]:
    return [
        Case(op=OP, arch=driver.arch(), dtype="bfloat16", shape=tuple(shape), direction=direction,
             label=f"{label(shape)} {direction}") for shape in shapes(synthetic, suites) for direction in DIRECTIONS
    ]


def prepare(case: Case, space: str) -> Prepared:
    from triton.tlx.ops import qk_norm_rope

    shape = QKNormRopeShape(*case.shape)
    backward = case.direction == "bwd"
    args = inputs(shape, requires_grad=backward)
    ref_args = dict(args, qkv=args["qkv"].detach().clone().requires_grad_(backward))
    ref_compiled = torch.compile(reference, dynamic=False)
    traffic = traffic_bytes(shape, backward)
    extra = {"mb": round(traffic / 1e6, 2)}

    tlx_fwd = lambda: qk_norm_rope(**args, space=space)  # noqa: E731
    ref_fwd = lambda: ref_compiled(**ref_args)  # noqa: E731

    if not backward:

        def check():
            for got, ref in zip(flatten(tlx_fwd()), flatten(reference(**args))):
                differ = got.view(torch.int16) != ref.contiguous().view(torch.int16)
                # The reference sums each head in torch's order, so an element may round one step apart.
                if differ.float().mean() > 0.02:
                    return False, f"{int(differ.sum())} of {got.numel()} elements differ from the reference"
            return True, ""

        ref_fwd()  # compiled here, ahead of the harness's cold-compile pass, which times only the op
        return Prepared(tlx_fn=tlx_fwd, ref_fn=ref_fwd, flop_count=traffic, check=check, extra=extra)

    tlx_raw = tlx_fwd()
    tlx_out, ref_out = flatten(tlx_raw), flatten(ref_fwd())
    grads = output_grads(tlx_raw)
    return Prepared(
        tlx_fn=lambda: torch.autograd.backward(tlx_out, grads, retain_graph=True),
        ref_fn=lambda: torch.autograd.backward(ref_out, grads, retain_graph=True),
        flop_count=traffic,
        grad_to_none=[args["qkv"], ref_args["qkv"]],
        check=None,
        extra=extra,
    )


supported, default_json, run, main = driver.bind(sys.modules[__name__])

if __name__ == "__main__":
    raise SystemExit(main())
