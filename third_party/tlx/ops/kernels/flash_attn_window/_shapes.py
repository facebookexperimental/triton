from __future__ import annotations

from typing import NamedTuple

from .._shape_suites import FocusRegistry, FocusSuite


class FlashAttentionWindowShape(NamedTuple):
    """Query ``i`` attends keys ``max(0, i - window + 1) .. i``; ``window=0`` is global."""

    batch: int
    heads: int
    kv_heads: int
    context: int
    head_dim: int
    window: int
    dtype: str


SYNTHETIC: tuple[FlashAttentionWindowShape, ...] = (
    FlashAttentionWindowShape(1, 4, 1, 1024, 128, 0, "bf16"),
    FlashAttentionWindowShape(1, 4, 1, 1000, 128, 100, "bf16"),
    FlashAttentionWindowShape(2, 8, 2, 700, 128, 65, "bf16"),
    FlashAttentionWindowShape(1, 6, 1, 500, 128, 0, "bf16"),
    FlashAttentionWindowShape(1, 2, 2, 1500, 128, 512, "bf16"),
)

# One rank's heads of a 32-head decoder with 8 KV heads at tensor-parallel degree 8, 4 and 2 (the KV head is
# replicated or shared), for its global and its sliding-window layers.
GFX950_1 = FocusSuite(
    name="gfx950_1",
    op="flash_attn_window",
    shapes=tuple(
        FlashAttentionWindowShape(1, heads, 1, context, 128, window, "bf16")
        for heads in (4, 8, 16)
        for context in (2048, 4096, 8192)
        for window in (0, 2048)
        if window < context),
)
FOCUS_SUITES = (GFX950_1, )
DEFAULT_SUITES = {"gfx950": ("gfx950_1", )}
FOCUS = FocusRegistry("flash_attn_window", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))
