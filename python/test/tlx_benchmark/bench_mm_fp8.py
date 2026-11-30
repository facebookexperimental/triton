"""Nightly performance coverage for ``tlx.ops.mm_fp8`` on gfx950.

The reference is ``torch._scaled_mm`` with the same E4M3 operands and row-wise FP32 scales (hipBLASLt), the
storage- and instruction-equivalent PyTorch comparator.
"""

from __future__ import annotations

import pathlib
import sys

import torch

from triton.tlx.ops.kernels.mm_fp8._shapes import FOCUS as SHAPE_SUITES
from triton.tlx.ops.kernels.mm_fp8._shapes import SYNTHETIC, flops, label

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from _harness import Case, Prepared, driver  # noqa: E402

OP = "mm_fp8"
REF_NAME = "torch._scaled_mm (row-wise FP32 scales)"
REFERENCE_GATE = True
DEFAULT_SPACE = "heuristic"
COLD_COMPILE = "all"
EXTRA_COLUMNS = ()


def shapes(synthetic: bool = False, suites=None) -> tuple[tuple[int, int, int], ...]:
    return SYNTHETIC if synthetic else SHAPE_SUITES.shapes(driver.arch(), suites)


def cases(synthetic: bool = False, suites=None) -> list[Case]:
    return [
        Case(op=OP, arch=driver.arch(), dtype="float8_e4m3fn", shape=(m, n, k), label=label(m, n, k))
        for m, n, k in shapes(synthetic, suites)
    ]


def _inputs(m: int, n: int, k: int):
    generator = torch.Generator(device="cuda").manual_seed(43)
    a = (torch.randn(m, k, device="cuda", generator=generator) * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn(n, k, device="cuda", generator=generator) * 0.5).to(torch.float8_e4m3fn)
    a_scale = torch.rand(m, device="cuda", generator=generator) * 0.02 + 0.01
    b_scale = torch.rand(n, device="cuda", generator=generator) * 0.02 + 0.01
    return a, a_scale, b, b_scale


def prepare(case: Case, space: str) -> Prepared:
    from triton.tlx.ops import mm_fp8

    m, n, k = case.shape
    a, a_scale, b, b_scale = _inputs(m, n, k)
    tlx_out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    a_scale_col, b_scale_row = a_scale.view(-1, 1), b_scale.view(1, -1)

    tlx_fn = lambda: mm_fp8(a, a_scale, b, b_scale, out=tlx_out, space=space)  # noqa: E731
    ref_fn = lambda: torch._scaled_mm(a, b.T, scale_a=a_scale_col, scale_b=b_scale_row,  # noqa: E731
                                      out_dtype=torch.bfloat16)

    def check() -> tuple[bool, str]:
        actual, expected = tlx_fn(), ref_fn()
        try:
            torch.testing.assert_close(actual.float(), expected.float(), rtol=2**-7, atol=1e-3)
        except AssertionError as mismatch:
            return False, f"output does not match torch._scaled_mm: {str(mismatch).splitlines()[0]}"
        return True, ""

    return Prepared(tlx_fn=tlx_fn, ref_fn=ref_fn, flop_count=flops(m, n, k), check=check)


supported, default_json, run, main = driver.bind(sys.modules[__name__])

if __name__ == "__main__":
    raise SystemExit(main())
