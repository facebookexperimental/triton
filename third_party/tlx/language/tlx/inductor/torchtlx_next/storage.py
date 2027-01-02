"""Storage/lifetime view: on-chip buffers and the budget they must fit."""

from __future__ import annotations

import dataclasses
import enum
import math

from ...hw.resources import MBARRIER_BYTES, DeviceLimits

_ELEM_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8e4nv": 1, "u8": 1}
_TL_DTYPE = {
    "bf16": "tl.bfloat16", "fp16": "tl.float16", "fp32": "tl.float32", "fp8e4nv": "tl.float8e4nv", "u8": "tl.uint8"
}


class Space(enum.Enum):
    SMEM = "smem"
    TMEM = "tmem"
    # A register accumulator (targets without TMEM): one role holds it, so nothing is allocated or shared.
    REG = "reg"


@dataclasses.dataclass(frozen=True)
class Buffer:
    name: str
    shape: tuple[int, ...]
    dtype: str
    space: Space
    depth: int = 1
    # Lifetime-disjoint reuse: this buffer is a view of another buffer's storage.
    alias: str | None = None

    @property
    def slot_bytes(self) -> int:
        return math.prod(self.shape) * _ELEM_BYTES[self.dtype]

    @property
    def tl_dtype(self) -> str:
        return _TL_DTYPE[self.dtype]

    @property
    def tmem_columns(self) -> int:
        # One fp32 column per output column; 128 lanes per column.
        rows, cols = self.shape[-2], self.shape[-1]
        return self.depth * cols * max(1, rows // 128)


@dataclasses.dataclass(frozen=True)
class Usage:
    smem_bytes: int
    tmem_columns: int

    def fits(self, limits: DeviceLimits) -> bool:
        if self.smem_bytes > limits.on_chip_bytes:
            return False
        if self.tmem_columns and (limits.tmem_columns is None or self.tmem_columns > limits.tmem_columns):
            return False
        return True


def usage(buffers: list[Buffer], num_barriers: int) -> Usage:
    own = [b for b in buffers if b.alias is None]
    smem = sum(b.slot_bytes * b.depth for b in own if b.space is Space.SMEM)
    tmem = sum(b.tmem_columns for b in own if b.space is Space.TMEM)
    return Usage(smem + num_barriers * MBARRIER_BYTES, tmem)
