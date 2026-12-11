from __future__ import annotations

from .._shape_suites import FocusRegistry, FocusSuite

# Muse Spark's dense prefill projections under TP4 sequence parallelism, (N, K) of the FP8 weight: the Ulysses
# QKV + output gate (4 head groups x 4608), the O projection over all heads, the expert pooler and unpooler.
MUSE_PROJECTIONS: tuple[tuple[int, int], ...] = (
    (18432, 8192),
    (8192, 8192),
    (4096, 8192),
    (8192, 4096),
)

# Rows per GPU for 4K-, 8K- and 16K-token prefills, plus ragged shards (prompts of 4400, 8220, 8400, 8960 and
# 16600 tokens) whose rows past a multiple of 256 take the leftover-row paths.
MUSE_PREFILL_SHAPES: tuple[tuple[int, int, int], ...] = tuple(
    (m, n, k) for m in (1024, 1100, 2048, 2055, 2100, 2240, 4096, 4150) for n, k in MUSE_PROJECTIONS)

SYNTHETIC: tuple[tuple[int, int, int], ...] = (
    (128, 128, 128),
    (200, 312, 256),
    (1024, 1024, 1024),
)

FOCUS_SUITES = (FocusSuite(name="gfx950_1", op="mm_fp8", shapes=MUSE_PREFILL_SHAPES), )
DEFAULT_SUITES = {"gfx950": ("gfx950_1", )}
FOCUS = FocusRegistry("mm_fp8", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES: tuple[tuple[int, int, int], ...] = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(m: int, n: int, k: int) -> str:
    return f"((), {{'dtype': 'fp8e4m3_rowwise', 'M': '{m}', 'N': '{n}', 'K': '{k}'}})"


def flops(m: int, n: int, k: int) -> int:
    return 2 * m * n * k
