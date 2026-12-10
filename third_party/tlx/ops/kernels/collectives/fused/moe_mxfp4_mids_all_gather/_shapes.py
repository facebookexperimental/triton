from __future__ import annotations

from typing import NamedTuple

from ...._shape_suites import FocusRegistry, FocusSuite


class MoeMxfp4MidsAllGatherShape(NamedTuple):
    """``tokens`` tokens routed to ``topk`` of ``experts`` experts; each rank holds ``B`` bytes of every slot's packed
    FP4 intermediate and ``S`` scales of every sorted row."""
    tokens: int
    topk: int
    experts: int
    B: int
    S: int


SYNTHETIC: tuple[MoeMxfp4MidsAllGatherShape, ...] = (
    MoeMxfp4MidsAllGatherShape(1, 8, 256, 256, 16),
    MoeMxfp4MidsAllGatherShape(3, 4, 64, 64, 4),
    MoeMxfp4MidsAllGatherShape(37, 8, 256, 128, 8),
)

# Decode batches of a TP8 Muse Spark Open server with tensor-parallel experts: an intermediate of 4096 FP4 values per
# slot (512 per rank, 16 E8M0 scales), top 8 of 256 experts, 1 to 64 requests.
GFX950_1 = FocusSuite(name="gfx950_1", op="moe_mxfp4_mids_all_gather",
                      shapes=tuple(MoeMxfp4MidsAllGatherShape(t, 8, 256, 256, 16) for t in (1, 2, 4, 8, 16, 32, 64)))
GFX950_ALL = FocusSuite(name="gfx950_all", op="moe_mxfp4_mids_all_gather", includes=("gfx950_1", ))

FOCUS_SUITES = (GFX950_1, GFX950_ALL)
DEFAULT_SUITES = {"gfx950": ("gfx950_all", )}
FOCUS = FocusRegistry("moe_mxfp4_mids_all_gather", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(shape: MoeMxfp4MidsAllGatherShape) -> str:
    return f"(({shape.tokens}, {shape.topk}, {shape.B}), {{'experts': '{shape.experts}', 'S': '{shape.S}'}})"


def sorted_rows(shape: MoeMxfp4MidsAllGatherShape) -> int:
    """Rows of the sort's padded layout: every expert may open a 32-row block."""
    rows = shape.tokens * shape.topk + shape.experts * 32 - shape.topk
    return (rows + 31) // 32 * 32


def rank_bytes(shape: MoeMxfp4MidsAllGatherShape) -> int:
    return shape.tokens * shape.topk * shape.B + sorted_rows(shape) * shape.S


def inputs(shape: MoeMxfp4MidsAllGatherShape, rank: int, seed: int = 0, device="cuda"):
    """One rank's ``(mids, mid_scales, num_valid_ids)``: random bytes, and the valid row count of a random routing
    (identical on every rank)."""
    import torch

    g = torch.Generator().manual_seed(1000 * shape.tokens + seed)
    ids = torch.stack([torch.randperm(shape.experts, generator=g)[:shape.topk] for _ in range(shape.tokens)])
    counts = torch.bincount(ids.flatten(), minlength=shape.experts)
    num_valid = int(((counts + 31) // 32 * 32).sum())
    g.manual_seed(1000 * shape.tokens + seed + 7919 * (rank + 1))
    mids = torch.randint(0, 256, (shape.tokens, shape.topk, shape.B), generator=g, dtype=torch.uint8)
    scales = torch.randint(0, 256, (sorted_rows(shape), shape.S), generator=g, dtype=torch.uint8)
    return mids.to(device), scales.to(device), torch.tensor([num_valid, 0], dtype=torch.int32, device=device)


def reference(parts, num_valid: int):
    """The gathered ``(mids, scales)`` from every rank's ``(mids, mid_scales)``, and the number of scale blocks the
    op gathers (it leaves the later ones as they were)."""
    import torch

    mids = torch.cat([m for m, _ in parts], dim=-1)
    R, S = parts[0][1].shape
    blocks = torch.stack([s.view(R // 32, 32 * S) for _, s in parts], dim=1).reshape(R, len(parts) * S)
    return mids, blocks, (num_valid + 31) // 32
