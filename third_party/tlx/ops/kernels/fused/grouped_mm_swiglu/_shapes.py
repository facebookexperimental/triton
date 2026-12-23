from __future__ import annotations

from typing import NamedTuple

from ..._shape_suites import FocusRegistry, FocusSuite
from ...grouped_mm._shapes import offsets


class GroupedMmSwigluShape(NamedTuple):
    groups: int
    rows: int
    k: int
    f: int  # SwiGLU width: b is [groups, k, 2 * f]
    routing: str  # see `grouped_mm._shapes.group_sizes`
    dtype: str


SYNTHETIC: tuple[GroupedMmSwigluShape, ...] = (GroupedMmSwigluShape(8, 4096, 512, 256, "uniform", "bf16"), )

# The first expert GEMM of a production MoE ranking model (128 experts, top-2 of 32,768 tokens, d_model and d_ff 512).
SM90_1 = FocusSuite(
    name="sm90_1",
    op="grouped_mm_swiglu",
    shapes=tuple(GroupedMmSwigluShape(128, 65536, 512, 512, routing, "bf16") for routing in ("uniform", "skewed")),
)

FOCUS_SUITES = (SM90_1, )
DEFAULT_SUITES = {"sm90": ("sm90_1", )}
FOCUS = FocusRegistry("grouped_mm_swiglu", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(groups: int, rows: int, k: int, f: int, routing: str, dtype: str) -> str:
    return f"(({groups}, {rows}, {k}, {f}), {{'routing': '{routing}', 'dtype': '{dtype}'}})"


def flops(rows: int, k: int, f: int) -> int:
    return 2 * rows * k * 2 * f


def inputs(groups: int, rows: int, k: int, f: int, routing: str, dtype, device="cuda"):
    """`a`, `b`, `offs`; ``b`` is scaled so the products, and so the gates, are of order 1."""
    import torch

    gen = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(rows, k, generator=gen, device=device).to(dtype)
    b = (torch.randn(groups, k, 2 * f, generator=gen, device=device) * k**-0.5).to(dtype)
    return a, b, offsets(rows, groups, routing, device)


def reference(a, b, offs):
    """``torch._grouped_mm``, then SiLU on the rounded gate, rounded, times the rounded up half, rounded."""
    import torch

    h = torch._grouped_mm(a, b, offs=offs)
    up, gate = h.float().chunk(2, dim=1)
    return h, (torch.nn.functional.silu(gate).to(h.dtype).float() * up).to(h.dtype)
