from __future__ import annotations

from typing import NamedTuple

from ...._shape_suites import FocusRegistry, FocusSuite


class MmAllReduceNormResidualNormShape(NamedTuple):
    """``tokens`` rows of a rank's ``(tokens, K)`` BF16 input slice, projected to ``H`` columns by the rank's
    ``(H, K)`` weight slice, summed over the ranks of one node and fed to an attention boundary of
    ``norm_residual_norm``."""
    tokens: int
    H: int
    K: int


SYNTHETIC: tuple[MmAllReduceNormResidualNormShape, ...] = (
    MmAllReduceNormResidualNormShape(1, 4096, 512),
    MmAllReduceNormResidualNormShape(5, 4096, 1024),
    MmAllReduceNormResidualNormShape(37, 4096, 512),
)

# The attention output projection of 8-way tensor-parallel attention with hidden size 8192 (1024 of the 8192 attention
# columns a rank) at decode widths 1-64, plus odd widths.
GFX950_1 = FocusSuite(
    name="gfx950_1", op="mm_all_reduce_norm_residual_norm", shapes=tuple(
        MmAllReduceNormResidualNormShape(t, 8192, 1024)
        for t in (1, 2, 4, 8, 16, 17, 24, 31, 32, 33, 40, 48, 56, 63, 64)))
GFX950_ALL = FocusSuite(name="gfx950_all", op="mm_all_reduce_norm_residual_norm", includes=("gfx950_1", ))

FOCUS_SUITES = (GFX950_1, GFX950_ALL)
DEFAULT_SUITES = {"gfx950": ("gfx950_all", )}
FOCUS = FocusRegistry("mm_all_reduce_norm_residual_norm", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(shape: MmAllReduceNormResidualNormShape) -> str:
    return f"(({shape.tokens}, {shape.H}), {{'dtype': 'bf16', 'K': '{shape.K}'}})"
