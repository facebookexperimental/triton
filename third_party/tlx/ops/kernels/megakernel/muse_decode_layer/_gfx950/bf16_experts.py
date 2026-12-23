# SPDX-License-Identifier: Apache-2.0
"""Packing of the BF16 experts (Muse Spark Open layers 0 and 61) for gfx950: every rank holds 1/8 of every expert.

Each rank passes its 32 consecutive experts whole, w13 ``[32, 8192, 4096]`` (gate rows 0 .. 4095, then up rows
4096 .. 8191) and w2 ``[32, 4096, 4096]``, and keeps column slices of all 256 experts, in expert order and in the BF16
GEMV tile order (``kernels.weights.bf16_tiles``). Rank ``r``'s slices:

    w13 [256 * 1024, 4096]: per expert, its gate rows 512 r .. 512 r + 511, then its up rows 512 r .. 512 r + 511
    w2  [256 * 512, 4096]:  per expert, its output rows 512 r .. 512 r + 511 (the pooled columns rank r owns)

``bf16_tiles`` moves values within 16-row blocks only, and every slice starts and ends on a block, so each slice's
tiles are those rows of the tiled whole experts, bit for bit.
"""

from __future__ import annotations

import torch

from . import experts
from .experts import EXPERTS, INTER, MOE_HIDDEN
from .kernels.weights import bf16_tile_view
from .packing import WORLD


def stored_shapes() -> dict:
    """The BF16 experts a rank passes in, ``[EXPERTS / WORLD, rows, K]`` by name (its consecutive experts)."""
    return {"w13": (EXPERTS // WORLD, 2 * INTER, MOE_HIDDEN), "w2": (EXPERTS // WORLD, MOE_HIDDEN, INTER)}


def prepared_layout(world: int) -> dict:
    """:func:`build`'s outputs, (shape, strides) by name: the slices, contiguous, and one-element scale stand-ins with
    the MXFP4 layout's strides. The launch takes four expert operands and its compile depends on their strides; it
    reads no scales on a BF16 layer."""
    mx = experts.prepared_layout(world)
    w13, w2 = (EXPERTS * 2 * INTER // world, MOE_HIDDEN), (EXPERTS * MOE_HIDDEN // world, INTER)
    return {
        "w13": (w13, (w13[1], 1)),
        "s13": ((1, ) * len(mx["s13"][1]), mx["s13"][1]),
        "w2": (w2, (w2[1], 1)),
        "s2": ((1, ) * len(mx["s2"][1]), mx["s2"][1]),
    }


def scale_stand_in(stride: tuple, device) -> torch.Tensor:
    """A one-element uint8 stand-in with strides ``stride``, for an expert scale operand that the launch never reads."""
    return torch.zeros(64, dtype=torch.uint8, device=device).as_strided((1, ) * len(stride), stride)


def stand_ins(world: int, device) -> tuple:
    """Stand-ins of :func:`build`'s outputs for a compile without the slices, with their strides. On AMD a storage
    over 2 GiB - 1 bytes changes the compile key (the buffer ops' reach), and the w13 slices are exactly 2 GiB: the
    w13 stand-in has their size (allocated, never written); w2 (1 GiB) and the scales are one element."""
    lay = prepared_layout(world)
    (n13, k13), st13 = lay["w13"]
    w13 = torch.empty(n13 * k13, dtype=torch.bfloat16, device=device).as_strided((1, 1), st13)
    w2 = torch.zeros(64, dtype=torch.bfloat16, device=device).as_strided((1, 1), lay["w2"][1])
    return w13, scale_stand_in(lay["s13"][1], device), w2, scale_stand_in(lay["s2"][1], device)


def _tile_w13(dst: torch.Tensor, w13: torch.Tensor, dest: int, world: int) -> None:
    """Rank ``dest``'s slices of the experts ``w13`` ``[E, 2 R, K]`` (gate rows, then up rows), tiled into the flat
    ``dst``: per expert, the tiles of its gate rows ``R dest / world ..``, then of its up rows."""
    e, rows, k = w13.shape
    half, s = rows // 2, rows // 2 // world
    out = dst.view(e, 2, s, k)
    for j in range(2):
        tiles = bf16_tile_view(w13[:, j * half + dest * s:j * half + (dest + 1) * s])
        out[:, j].view(tiles.shape).copy_(tiles)


def _tile_w2(dst: torch.Tensor, w2: torch.Tensor, dest: int, world: int) -> None:
    """Rank ``dest``'s slices of the experts ``w2`` ``[E, R, K]`` (its rows ``R dest / world ..``), tiled into the
    flat ``dst``."""
    e, rows, k = w2.shape
    s = rows // world
    tiles = bf16_tile_view(w2[:, dest * s:(dest + 1) * s])
    dst.view(tiles.shape).copy_(tiles)


def all_to_all_exchange(group, world: int):
    """:func:`column_slices`' exchange over the device group ``group``: one ``all_to_all_single`` a call, with one
    non-empty split each way. Every rank of the group makes the same calls."""
    import torch.distributed as dist

    def exchange(recv: torch.Tensor, send: torch.Tensor, dest: int, src: int) -> None:
        recv, send = recv.view(torch.uint8), send.view(torch.uint8)
        recv_splits, send_splits = [0] * world, [0] * world
        recv_splits[src], send_splits[dest] = recv.numel(), send.numel()
        dist.all_to_all_single(recv, send, recv_splits, send_splits, group=group)

    return exchange


@torch.no_grad()
def column_slices(w13: torch.Tensor, w2: torch.Tensor, *, rank: int, world: int, exchange) -> tuple:
    """Rank ``rank``'s tiled column slices of every rank's experts, ``(w13, w2)`` as in the module docstring, from this
    rank's experts ``w13`` ``[E, 2 R, K]`` and ``w2`` ``[E, R2, K2]`` (experts ``E rank ..``; tests reduce K).

    Collective, one peer a round: in round ``k`` (1 .. world - 1) a rank tiles rank ``(rank + k) % world``'s slices
    of its experts into one buffer and sends them there, while it receives rank ``(rank - k) % world``'s straight into
    those experts' rows of the outputs; first it tiles its own slices in place. ``exchange(recv, send, dest, src)``
    sends the flat ``send`` to rank ``dest`` and fills the flat ``recv`` from rank ``src``. Beyond the outputs, the
    one buffer holds one rank's w13 slices of ``E`` experts (256 MiB at the model's sizes)."""
    e, rows13, k13 = w13.shape
    e2, rows2, k2 = w2.shape
    if (e2 != e or rows13 % (32 * world) or rows2 % (16 * world) or k13 % 32 or k2 % 32
            or w2.dtype != w13.dtype):  # fmt: skip
        raise ValueError(f"experts w13 {w13.dtype} {tuple(w13.shape)} and w2 {w2.dtype} {tuple(w2.shape)} have no "
                         f"{world}-way column slices")
    n13, n2 = e * rows13 // world * k13, e * rows2 // world * k2  # values of one rank's slices of the E experts
    out13 = torch.empty(world * n13, dtype=w13.dtype, device=w13.device)
    out2 = torch.empty(world * n2, dtype=w2.dtype, device=w2.device)
    _tile_w13(out13[rank * n13:(rank + 1) * n13], w13, rank, world)
    _tile_w2(out2[rank * n2:(rank + 1) * n2], w2, rank, world)
    send = torch.empty(max(n13, n2), dtype=w13.dtype, device=w13.device) if world > 1 else None
    for k in range(1, world):
        dest, src = (rank + k) % world, (rank - k) % world
        # Rank src's experts are experts E src ..: its slices go to their rows of the outputs.
        _tile_w13(send[:n13], w13, dest, world)
        exchange(out13[src * n13:(src + 1) * n13], send[:n13], dest, src)
        _tile_w2(send[:n2], w2, dest, world)
        exchange(out2[src * n2:(src + 1) * n2], send[:n2], dest, src)
    return out13.view(-1, k13), out2.view(-1, k2)


def build(w13: torch.Tensor, w2: torch.Tensor, *, world: int, group=None, exchange=None) -> tuple:
    """This rank's operands of a BF16 expert layer, ``(w13, w13 scales, w2, w2 scales)`` with
    :func:`prepared_layout`'s shapes and strides, from its stored experts (:func:`stored_shapes`, BF16, on the
    device). Collective over the TP device group ``group``: every rank calls it for every BF16 layer in the same
    order."""
    import torch.distributed as dist

    want = stored_shapes()
    for t, name in ((w13, "w13"), (w2, "w2")):
        if t.dtype != torch.bfloat16 or tuple(t.shape) != want[name]:
            raise ValueError(f"BF16 experts {name}: {t.dtype} {tuple(t.shape)}, expected BF16 {want[name]}")
    rank = dist.get_rank(group) if world > 1 else 0
    if exchange is None:
        exchange = all_to_all_exchange(group, world)
    t13, t2 = column_slices(w13, w2, rank=rank, world=world, exchange=exchange)
    lay = prepared_layout(world)
    return t13, scale_stand_in(lay["s13"][1], w13.device), t2, scale_stand_in(lay["s2"][1], w13.device)
