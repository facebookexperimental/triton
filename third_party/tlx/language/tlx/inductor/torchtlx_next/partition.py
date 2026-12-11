"""Partial results and their combine: the realization split-K and the STREAM H split share.

A ``Partial`` is the contract between the kernel that writes partial results and every realization that
combines them (the generated row kernel, the H-split combine kernel, Inductor): workspace identity and layout,
dtype, combine op, post-combine scale and numerics. ``reference_combine`` states it in torch. A
``Partition`` records one decision: which axis was split into how many parts, how parts map onto programs,
which kernel combines and what runs after; ``check`` verifies that producer and consumer agree.

This is shared partial-result *realization*, not a general decomposition framework: where each family is
offered (split-K among standalone GEMM options, H split among STREAM options), the mapping of parts onto
programs and the placement of the combine stay family-specific. Only fp32 partials and a fixed-order sum are
implemented; other dtypes and combine ops are rejected, not assumed.
"""

from __future__ import annotations

import dataclasses
import math

import torch

from .schedule import Writer

# Combine ops with an implementation, and what each preserves relative to the Program's contract.
_COMBINES = {
    # The parts are sums over disjoint slices of the reduced axis; summing them in a fixed order
    # (q = 0, 1, ...) changes only the fp32 accumulation order, which the contract leaves unspecified
    # (``rewrite.Numerics.ACCUMULATION_ORDER``). The value is rounded once, after the combine.
    "sum": "accumulation_order",
}


@dataclasses.dataclass(frozen=True)
class Partial:
    """The partial results of ``value``: part ``q`` writes ``workspace[q]``, a row-major block of ``extents``."""

    value: str
    # Host workspace; each kernel names its pointer (``store`` / ``combined`` take it).
    workspace: str
    parts: int
    # Extents of one part's block: (m, n) for a tile value, (m, ) for a row vector.
    extents: tuple[int, ...]
    dtype: str = "fp32"
    combine: str = "sum"
    # Applied once after the combine (a mean over the partitioned axis: 1 / its extent).
    scale: int | None = None

    def __post_init__(self) -> None:
        if self.parts < 2:
            raise ValueError(f"partial {self.value}: a partition has at least two parts")
        if self.combine not in _COMBINES or self.dtype != "fp32":
            raise NotImplementedError(f"partial {self.value}: only fp32 partials combined by sum are implemented")
        if len(self.extents) not in (1, 2):
            raise NotImplementedError(f"partial {self.value}: blocks are [m, n] tiles or [m] row vectors")

    @property
    def numerics(self) -> str:
        return _COMBINES[self.combine]

    def spec(self) -> tuple[int, str, bool]:
        """Workspace numel, torch dtype and zeroing: every slot is written before it is read, so no zeroing."""
        return self.parts * math.prod(self.extents), "torch.float32", False

    def bytes(self) -> int:
        return self.parts * math.prod(self.extents) * 4

    def reference_combine(self, ws: torch.Tensor) -> torch.Tensor:
        """The contract in torch: the combined value (value-axis order) from a workspace. Every realization must
        compute this, up to fp32 accumulation order."""
        if ws.dtype != torch.float32 or ws.numel() != self.parts * math.prod(self.extents):
            raise ValueError(f"partial {self.value}: workspace {tuple(ws.shape)} {ws.dtype}, expected "
                             f"{self.parts} x {self.extents} float32")
        out = ws.reshape(self.parts, *self.extents).sum(0)
        return out / self.scale if self.scale else out

    def check_value(self, dtype: torch.dtype, extents: tuple[int, ...]) -> None:
        """The value a combine reconstructs must have the partial's dtype and block extents."""
        if dtype != torch.float32 or tuple(extents) != self.extents:
            raise NotImplementedError(f"partial {self.value}: a {dtype} value of extents {tuple(extents)} is not "
                                      f"the combine of {self.dtype} blocks of {self.extents}")

    def _offset(self, part: str, dims: tuple[str, ...]) -> str:
        if len(dims) == 1:
            return f"{part} * {dims[0]} + rows[:, None]"
        return f"({part} * {dims[0]} + rows[:, None]) * {dims[1]} + cols[None, :]"

    def store(self, w: Writer, ptr: str, part: str, expr: str, dims: tuple[str, ...] | None = None) -> None:
        """Part ``part`` writes its block at ``rows`` (and ``cols``); ``dims`` names the extents in the kernel."""
        dims = dims or tuple(str(e) for e in self.extents)
        w(f"tl.store({ptr} + {self._offset(part, dims)}, {expr})")

    def combined(self, w: Writer, ptr: str, var: str, mask: str = "") -> str:
        """Load and combine every part's block into ``var`` (fixed order); returns the combined value's expression."""
        shape = "[BM, BN]" if len(self.extents) == 2 else "[BM, 1]"
        other = ", other=0.0" if mask else ""
        w(f"{var} = tl.zeros({shape}, tl.float32)")
        with w.block(f"for q in tl.static_range({self.parts}):"):
            w(f"{var} += tl.load({ptr} + {self._offset('q', tuple(map(str, self.extents)))}{mask}{other})")
        return f"({var} / {self.scale}.0)" if self.scale else var


@dataclasses.dataclass(frozen=True)
class Partition:
    """A domain split into parts: the decision and its obligations, recorded on the launch that produces it."""

    # The partitioned axis and its extent.
    axis: str
    extent: int
    parts: int
    partials: tuple[Partial, ...]
    # How parts map onto programs (realized by the producing kernel).
    mapping: str
    # The kernel that combines the partials, and the ops it runs on the combined values.
    combine_kernel: str
    downstream: tuple[str, ...]

    def check(self, producer: object, consumer: object) -> None:
        """Producer and consumer agree on every partial: the producer allocates the workspace with the partial's
        numel and dtype; the consumer receives it, combines exactly these partials, and declares the traffic of
        each pass over it (several passes are legitimate, e.g. a chunked multi-sweep row kernel)."""
        combines = {p.workspace: p for p in getattr(consumer, "combines", ())}
        for p in self.partials:
            if producer.workspaces.get(p.workspace) != p.spec():
                raise ValueError(f"partition: {p.workspace} is allocated as {producer.workspaces.get(p.workspace)}, "
                                 f"the partial needs {p.spec()}")
            if combines.get(p.workspace) != p:
                raise ValueError(f"partition: the combine does not realize partial {p.value} as declared")
            passes, nbytes = consumer.workspace_reads.get(p.workspace, (0, 0))
            if p.workspace not in consumer.args or passes < 1 or nbytes != p.bytes():
                raise ValueError(f"partition: {consumer.kernel.name} reads {p.workspace} as {(passes, nbytes)}, "
                                 f"one pass is {p.bytes()} bytes")
        if set(combines) - {p.workspace for p in self.partials}:
            raise ValueError("partition: the combine reads partials the producer does not write")

    def text(self) -> str:
        blocks = ", ".join(f"{p.value} [{self.parts}, {', '.join(map(str, p.extents))}] {p.dtype} {p.combine}" +
                           (f" / {p.scale}" if p.scale else "") for p in self.partials)
        after = ", ".join(self.downstream) or "nothing"
        return (f"partition {self.axis}={self.extent} into {self.parts} parts ({self.mapping}); partials {blocks}; "
                f"combined in {self.combine_kernel} (fixed order, {self.partials[0].numerics}), then {after}")
