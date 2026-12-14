"""Muse Spark Ulysses QKV projection shapes for ``qkv_gemm_all_to_all``.

Attention: hidden 8192, q 8192 (64 heads x 128), k = v 1024 (8 KV heads x 128). On a TP group of W ranks the
gathered QKV weight has W groups of q | k | v | gate with q = gate = 8192 / W and k = v = 1024 / W, so N = 18432 for
any W; rank g receives the q|k|v columns of group g from every rank."""
from __future__ import annotations

from typing import NamedTuple

HIDDEN = 8192
Q_TOTAL = 8192
KV_TOTAL = 1024


class QKVShape(NamedTuple):
    world: int
    rows: int

    @property
    def q_size(self) -> int:
        return Q_TOTAL // self.world

    @property
    def kv_size(self) -> int:
        return KV_TOTAL // self.world

    @property
    def qkv_width(self) -> int:
        return self.q_size + 2 * self.kv_size

    @property
    def group_width(self) -> int:
        return self.qkv_width + self.q_size

    @property
    def n(self) -> int:
        return self.world * self.group_width


# Rows per rank of 4K-32K-token prefills on TP4 and TP8.
FOCUS = tuple(QKVShape(world, rows) for world in (4, 8) for rows in (1024, 2048, 4096, 8192))
CORRECTNESS = tuple(QKVShape(world, rows) for world in (4, 8) for rows in (256, 1024, 2048))
