from __future__ import annotations

from .._shape_suites import FocusRegistry, FocusSuite
from ..mm_mxfp import _shapes as _mxfp8

# The MXFP6 suites mirror mm_mxfp's shape for shape, so every MXFP6 case has an
# MXFP8 case with the same M, N, K and scale layout to compare against.
PRODUCTION_SHAPES: tuple[tuple[int, int, int], ...] = _mxfp8.PRODUCTION_SHAPES
PRODUCTION_SHORT_M_SHAPES: tuple[tuple[int, int, int], ...] = _mxfp8.PRODUCTION_SHORT_M_SHAPES
MODEL_LINEAR_SHAPES: tuple[tuple[int, int, int], ...] = _mxfp8.MODEL_LINEAR_SHAPES
MODEL_LINEAR_PRESHUFFLE_REPEATS: dict[tuple[int, int, int], tuple[int, int]] = _mxfp8.MODEL_LINEAR_PRESHUFFLE_REPEATS
LOGICAL_K = _mxfp8.LOGICAL_K
SYNTHETIC_SHAPES: tuple[tuple[int, int, int], ...] = _mxfp8.SYNTHETIC_SHAPES

FOCUS_SUITES = (
    FocusSuite(name="gfx950_1", op="mm_mxfp6", shapes=PRODUCTION_SHAPES),
    FocusSuite(name="gfx950_short_m", op="mm_mxfp6", shapes=PRODUCTION_SHORT_M_SHAPES),
    FocusSuite(name="gfx950_model_linears", op="mm_mxfp6", shapes=MODEL_LINEAR_SHAPES),
)
# No sm100 default yet: the bench's reference is hipBLASLt and nobody has run
# it on sm100. Add the suite with that run, not before it.
DEFAULT_SUITES = {
    "gfx950": ("gfx950_1", "gfx950_short_m", "gfx950_model_linears"),
}
FOCUS = FocusRegistry("mm_mxfp6", FOCUS_SUITES, DEFAULT_SUITES)


def label(m: int, n: int, k: int, sf_layout: str, a_format: str = "e2m3", b_format: str = "e3m2") -> str:
    logical_k = LOGICAL_K.get(k, k)
    kernel_k = f", 'K_kernel': '{k}'" if logical_k != k else ""
    return (f"((), {{'dtype': 'fp6{a_format}xfp6{b_format}', 'sf_layout': '{sf_layout}', "
            f"'M': '{m}', 'N': '{n}', 'K': '{logical_k}'{kernel_k}}})")


def flops(m: int, n: int, k: int) -> int:
    return _mxfp8.flops(m, n, k)
