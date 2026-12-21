from __future__ import annotations

from typing import NamedTuple

from .._shape_suites import FocusRegistry, FocusSuite


class GroupedMmShape(NamedTuple):
    groups: int
    rows: int
    k: int
    n: int
    b_layout: str  # "kn": b is a contiguous [groups, k, n]; "nk": the transposed view of a contiguous [groups, n, k]
    routing: str  # see `group_sizes`
    dtype: str


# Rank 0's share of a production MoE layer's 65,536 routed rows per block of 16 experts (128 experts in all).
_BLOCK_SHARES = (20407, 32910, 3639, 0, 853, 355, 7371, 1)


def group_sizes(rows: int, groups: int, routing: str) -> list[int]:
    """Rows per group, summing to ``rows``. "uniform": equal. "skewed": the production routing above, halving from
    each block's first expert to its last, so most groups are small or empty and a few hold thousands of rows."""
    if routing == "uniform":
        weights = [1.0] * groups
    elif routing == "skewed":
        weights = [_BLOCK_SHARES[(g // 16) % len(_BLOCK_SHARES)] * 0.5**(g % 16) for g in range(groups)]
    else:
        raise ValueError(f"unknown routing {routing!r}")
    sizes = [int(rows * w / sum(weights)) for w in weights]
    sizes[max(range(groups), key=weights.__getitem__)] += rows - sum(sizes)
    return sizes


SYNTHETIC: tuple[GroupedMmShape, ...] = (
    GroupedMmShape(8, 4096, 512, 512, "kn", "uniform", "bf16"),
    GroupedMmShape(8, 4096, 512, 512, "nk", "uniform", "bf16"),
)

# The expert GEMMs of a production MoE ranking model (128 experts, top-2 of 32,768 tokens, d_model and d_ff 512):
# the first expert GEMM, the second, and the input gradients through the second and the first.
SM90_1 = FocusSuite(
    name="sm90_1",
    op="grouped_mm",
    shapes=tuple(
        GroupedMmShape(128, 65536, k, n, layout, routing, "bf16")
        for routing in ("uniform", "skewed")
        for k, n, layout in ((512, 1024, "kn"), (512, 512, "kn"), (512, 512, "nk"), (1024, 512, "nk"))),
)

FOCUS_SUITES = (SM90_1, )
DEFAULT_SUITES = {"sm90": ("sm90_1", )}
FOCUS = FocusRegistry("grouped_mm", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(groups: int, rows: int, k: int, n: int, b_layout: str, routing: str, dtype: str) -> str:
    return f"(({groups}, {rows}, {k}, {n}), {{'b': '{b_layout}', 'routing': '{routing}', 'dtype': '{dtype}'}})"


def flops(rows: int, k: int, n: int) -> int:
    return 2 * rows * k * n


def offsets(rows: int, groups: int, routing: str, device="cuda"):
    """``offs`` for ``torch._grouped_mm``: int32 group ends."""
    import torch

    return torch.tensor(group_sizes(rows, groups, routing), device=device).cumsum(0).to(torch.int32)


def inputs(groups: int, rows: int, k: int, n: int, b_layout: str, routing: str, dtype, device="cuda"):
    """`a`, `b`, `offs`; ``b`` is scaled so the products are of order 1."""
    import torch

    gen = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(rows, k, generator=gen, device=device).to(dtype)
    shape = (groups, k, n) if b_layout == "kn" else (groups, n, k)
    b = (torch.randn(shape, generator=gen, device=device) * k**-0.5).to(dtype)
    if b_layout == "nk":
        b = b.transpose(-2, -1)
    return a, b, offsets(rows, groups, routing, device)


def reference(a, b, offs):
    import torch

    return torch._grouped_mm(a, b, offs=offs)
