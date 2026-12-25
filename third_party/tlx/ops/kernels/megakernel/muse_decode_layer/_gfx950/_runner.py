# SPDX-License-Identifier: Apache-2.0
"""Private gfx950 host-side packing, mailbox state, and launch helpers."""

from __future__ import annotations

import dataclasses
import logging

import torch

from . import bf16_experts
from .experts import prepare, prepared_layout, slice_shapes
from .kernels.muse_spark.widths import MAX_ROWS, VERIFY_Q, VERIFY_WIDTHS, WIDTHS, mirrors_residual
from .packing import HIDDEN, OWNED, WORLD, LayerWeights

logger = logging.getLogger(__name__)

# A verify step (speculative decoding) runs 1 or 2 requests of VERIFY_Q consecutive tokens.
SHAPES = frozenset({(rows, 1) for rows in WIDTHS} | {(rows, VERIFY_Q) for rows in VERIFY_WIDTHS})  # (rows, q)
PAGE_SIZE = 16
# SGLang passes the model's 2048 span as 2047 to AITER decode, which includes the new key in that span.
WINDOW = 2047
LAYER_SLOTS = 64  # the mailbox tag of a launch is step * LAYER_SLOTS + layer + 1
FP8 = torch.float8_e4m3fn
KV_FORMATS = frozenset({(FP8, 16), (torch.bfloat16, 64)})
HEAD_DIM = 64
LOCAL_KV_HEADS = 2
QKVG_ROWS = 2304  # this rank's q (1024) | k (128) | v (128) | gate (1024) rows
# A single request's page table is read at row 0 only, so its row stride is passed as this constant; tables of
# several requests use a row stride that is a multiple of 16. Triton keys an int on its divisibility by 16, so
# all of them share the compiled variants.
TABLE_STRIDE = 16
RETRY_S = 0.12e-6  # a mailbox poll's retry takes at least this long on MI350X
DEFAULT_RETRIES = 1 << 26  # about 8 s


def kv_format(dtype, page_size: int) -> tuple[torch.dtype, int]:
    """Validate a KV cache format ``(dtype, tokens per page)``."""
    if (dtype, int(page_size)) not in KV_FORMATS:
        raise ValueError(f"KV cache {dtype} in {page_size}-token pages; supported: {sorted(map(str, KV_FORMATS))}")
    return dtype, int(page_size)


def retries_for(seconds) -> int:
    """Poll retries before a wait traps: the kernel default (about 8 s), or fewer for a shorter deadline."""
    if seconds is None:
        return DEFAULT_RETRIES
    return max(1, min(DEFAULT_RETRIES, int(seconds / RETRY_S)))


def row_lengths(seq_lens: torch.Tensor, rows: int, q: int = 1) -> torch.Tensor:
    """Each row's key count, its own key included, as a 16-byte-aligned int32 vector. ``seq_lens`` holds a request's
    key count including its ``q`` rows, so row ``t`` of request ``r`` has ``seq_lens[r] - q + 1 + t``. Device ops
    only (graph safe)."""
    if q == 1:
        lens = seq_lens[:rows].to(torch.int32)
        return lens.clone() if lens.data_ptr() % 16 else lens
    lens = seq_lens[:rows // q].to(torch.int32)
    steps = torch.arange(1 - q, 1, dtype=torch.int32, device=lens.device)
    return (lens[:, None] + steps[None, :]).reshape(-1)  # a new tensor: aligned


def map_slots(slots: torch.Tensor, rows: int, index_map: torch.Tensor | None = None) -> torch.Tensor:
    """The rows' KV write slots (int32 ``[rows]``) in a layer's cache: ``slots`` as given, or translated through
    ``index_map`` (for example a full-to-sliding-window pool table). Device ops only."""
    slots = slots[:rows]
    if index_map is not None:
        slots = index_map[slots.clamp_min(0)]
    slots = slots.to(torch.int32)
    return slots.clone() if slots.data_ptr() % 16 else slots


def _check(t: torch.Tensor, name: str, dtype, shape) -> torch.Tensor:
    if t.dtype != dtype or tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: {t.dtype} {tuple(t.shape)}, expected {dtype} {tuple(shape)}")
    return t


def w13_part(t: torch.Tensor, dest: int, world: int = WORLD) -> torch.Tensor:
    """Rank ``dest``'s rows of a gate | up concatenated w13 (or its scales) ``[E, 2 INTER, *]``: the gate rows of
    its ``INTER / world`` intermediate values, then their up rows."""
    rows = t.shape[1] // 2
    rs = rows // world
    return torch.cat([t[:, dest * rs:(dest + 1) * rs], t[:, rows + dest * rs:rows + (dest + 1) * rs]], dim=1)


def w2_part(t: torch.Tensor, dest: int, world: int = WORLD) -> torch.Tensor:
    """Rank ``dest``'s K slice of w2 (or its scales) ``[E, MOE_HIDDEN, K]``: its intermediate values' columns."""
    k = t.shape[2] // world
    return t[:, :, dest * k:(dest + 1) * k]


def expert_parts(w13, s13, w2, s2, world: int = WORLD) -> tuple:
    """What this rank sends each rank: per tensor, ``[world, local experts, ...]`` contiguous."""
    return tuple(
        torch.stack([part(t, d, world)
                     for d in range(world)]).contiguous()
        for part, t in ((w13_part, w13), (w13_part, s13), (w2_part, w2), (w2_part, s2)))


@torch.no_grad()
def build_experts(w13, s13, w2, s2, *, world: int = WORLD, group=None, device=None) -> tuple:
    """This rank's slices of every expert in the kernels' MXFP4 layout, from its EP-local stored experts.

    Args:
        w13, s13: uint8 ``[256 / world, 8192, 2048]`` / ``[256 / world, 8192, 128]``, E2M1 gate | up rows and
            their E8M0 scales (Quark MXFP4 layout), experts ``32 rank ..``.
        w2, s2: uint8 ``[256 / world, 4096, 2048]`` / ``[256 / world, 4096, 128]``.
        group: the TP device group; collective: every rank calls this for every layer in the same order.
        device: where host-staged experts go before the exchange (None: they are on the device already).

    Returns ``(w13, w13 scales, w2, w2 scales)`` with ``prepared_layout(world)``'s shapes and strides.
    """
    import torch.distributed as dist

    if device is not None:
        w13, s13, w2, s2 = (t.to(device) for t in (w13, s13, w2, s2))
    gathered = []
    for sent in expert_parts(w13, s13, w2, s2, world):
        if world > 1:
            got = torch.empty_like(sent)
            dist.all_to_all_single(got, sent, group=group)
            sent = got
        # Rank d sent its experts 32 d ..: the received slices are in global expert order.
        gathered.append(sent.flatten(0, 1))
    shapes = slice_shapes(world)
    for t, name in zip(gathered, ("w13", "s13", "w2", "s2")):
        _check(t, name, torch.uint8, shapes[name])
    return prepare(*gathered)


def _kernels():
    """The TLX layer module (imports TLX)."""
    from .kernels import mailbox
    from .kernels.muse_spark import layer

    return layer, mailbox


def launch_rows(scratch, step, layer_idx: int, addresses, weights: LayerWeights, *, rank: int, full: bool, rows: int,
                whole_rows: int, h, a, h_out, a_out, seq_len, slots, page_table, table_stride: int, k_cache, v_cache,
                kv_page: int = PAGE_SIZE, window: int = WINDOW, compile_only: bool = False, bf16_experts: bool = False,
                chain: int = 1):
    """One layer launch on the current stream: the operands as the kernel reads them (``Runner.launch`` derives
    them from per-request inputs). ``h`` is the FP32 residual: whole ``[rows, 8192]`` rows where the launch mirrors
    the residual (``widths.mirrors_residual``), else this rank's ``[rows, 1024]`` columns; ``a`` the BF16
    ``[rows, 8192]`` attention input; ``seq_len`` and ``slots`` are per row (int32). ``whole_rows``: 0, 1, or 2 for
    whole rows and the model's final norm (``layer.launch_layer``); ``bf16_experts``: ``weights.experts`` are BF16
    column slices (``bf16_experts.build``); ``chain``: tokens a request (1, or ``VERIFY_Q`` in a verify step)."""
    layer, _ = _kernels()
    cols = None if mirrors_residual(rows) else slice(rank * OWNED, (rank + 1) * OWNED)
    attn_ops, moe_ops = weights.kernel_args(h=h, a=a, seq_len=seq_len, slot=slots, page_table=page_table,
                                            table_stride=table_stride, k_cache=k_cache, v_cache=v_cache, h_out=h_out,
                                            a_out=a_out, cols=cols)
    return layer.launch_layer(scratch, step, layer_idx, addresses, attn_ops, moe_ops, None, None, rank=rank, full=full,
                              rows=rows, whole_rows=whole_rows, bf16_experts=bf16_experts, compile_only=compile_only,
                              kv_page=kv_page, window=window, chain=chain)


def scratch_pairs() -> int:
    """Int64 mailbox entries for every launch: each shape in ``SHAPES``, both attention kinds, both expert kinds."""
    layer, _ = _kernels()
    return max(
        layer.layer_plan(full, rows, bf16, layer.served_multi_req(full, rows, q), chain=q).scratch_pairs
        for full in (False, True)
        for bf16 in (False, True)
        for rows, q in sorted(SHAPES))


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@dataclasses.dataclass
class _Layer:
    weights: LayerWeights
    full: bool
    bf16: bool = False  # BF16 experts (``bf16_experts``), else MXFP4


class Runner:
    """One TP8 rank's layer launches.

    Args:
        rank, world: this rank and the TP size (8).
        cpu_group: a CPU (gloo) group of the TP ranks, for the mailbox handshake.
        device_group: the TP device group (``build_experts`` and the caller's collectives).
        device: this rank's GPU.
        kv: ``(cache dtype, tokens per page)``, FP8 E4M3 in 16-token pages or BF16 in 64-token pages.
        window: keys a sliding-window layer attends to, its own included.
        deadline_s: a wait traps after about this long (default about 8 s).
        peer: an object with ``scratch`` (int64 mailboxes, at least ``scratch_pairs()``) and ``addresses`` (int64
            ``[world]`` peer bases); by default ``peer.PeerScratch`` allocates them (collective).
    """

    def __init__(self, *, rank: int, world: int = WORLD, cpu_group=None, device_group=None, device, kv=(FP8, PAGE_SIZE),
                 window: int = WINDOW, deadline_s: float | None = None, peer=None):
        if world != WORLD:
            raise ValueError(f"the layer launch runs on TP{WORLD}, got {world}")
        self.rank, self.world, self.device = rank, world, torch.device(device)
        self.cpu_group, self.device_group = cpu_group, device_group
        self.kv, self.window = kv_format(*kv), int(window)
        self.layers: dict[int, _Layer] = {}
        _, mailbox = _kernels()
        # Read when a poll's asm is generated, so it applies to the compiles that follow.
        mailbox.MAX_RETRIES = retries_for(deadline_s)
        if peer is None:
            from .peer import PeerScratch

            peer = PeerScratch(scratch_pairs(), rank, cpu_group, self.device)
        self.peer = peer
        self.step = torch.zeros(1, dtype=torch.int32, device=self.device)
        # Residual hand-off by layer parity: a launch's outputs never alias its inputs. Launches that mirror the
        # residual (widths.mirrors_residual: up to 8 rows) hand off whole rows, wider ones the rank's columns.
        self._own = torch.zeros(2, MAX_ROWS, OWNED, dtype=torch.float32, device=self.device)
        mirror_rows = max(w for w in WIDTHS if mirrors_residual(w))
        self._mirror = torch.zeros(2, mirror_rows, HIDDEN, dtype=torch.float32, device=self.device)
        self._attn = torch.zeros(2, MAX_ROWS, HIDDEN, dtype=torch.bfloat16, device=self.device)
        self._tables = None  # [2, MAX_ROWS, pages]: several requests' tables at a fixed row stride
        self._memo: dict = {}  # this step's derived inputs, made at their first launch
        self._compiled: set = set()
        self._caches: dict = {}
        self._jit_entries = None
        # The layer whose whole-rows launches compute the model's final norm (a BF16 expert layer), or None.
        self.final_norm_layer: int | None = None

    @property
    def scratch(self) -> torch.Tensor:
        return self.peer.scratch

    def add_layer(self, layer_idx: int, weights: LayerWeights, *, full: bool, bf16: bool = False) -> None:
        """Register (or replace) layer ``layer_idx``'s packed weights; ``full``: a full-attention layer; ``bf16``: its
        experts are BF16 column slices (``bf16_experts.build``), else MXFP4 (``build_experts``)."""
        if not 0 <= layer_idx < LAYER_SLOTS - 1:
            raise ValueError(f"layer index {layer_idx} outside the mailbox tags' {LAYER_SLOTS - 1} slots")
        self.layers[layer_idx] = _Layer(weights, bool(full), bool(bf16))

    def set_experts(self, layer_idx: int, experts: tuple) -> None:
        """Attach ``build_experts``'s slices (``bf16_experts.build``'s on a BF16 expert layer) to a registered
        layer."""
        entry = self.layers[layer_idx]
        lay = (bf16_experts.prepared_layout if entry.bf16 else prepared_layout)(self.world)
        for t, (name, (shape, stride)) in zip(experts, lay.items()):
            if tuple(t.shape) != shape or t.stride() != stride:
                raise ValueError(f"layer {layer_idx} {name}: {tuple(t.shape)} {t.stride()}, want {shape} {stride}")
        entry.weights = dataclasses.replace(entry.weights, experts=tuple(experts))

    # ------------------------------------------------------------------ compiles
    def _layer_variants(self, layer_idx: int, rows: int, q: int = 1) -> set:
        """Layer ``layer_idx``'s launch variants at ``rows`` rows of requests of ``q`` tokens: ``(full, bf16, rows, q,
        whole rows)``, whole rows 0 or 1, or 2 only (the final norm) on the final-norm layer. A launch that mirrors the
        residual (``widths.mirrors_residual``) writes whole rows either way: one variant."""
        entry = self.layers[layer_idx]
        if layer_idx == self.final_norm_layer:
            wholes = (2, )
        else:
            wholes = (True, ) if mirrors_residual(rows) else (True, False)
        return {(entry.full, entry.bf16, rows, q, whole) for whole in wholes}

    def variants(self, rows: int, q: int = 1) -> set:
        """Launch variants a step of ``rows`` rows of requests of ``q`` tokens can run: ``(full, bf16, rows, q, whole
        rows)``."""
        if (rows, q) not in SHAPES:
            return set()
        return set().union(*(self._layer_variants(i, rows, q) for i in self.layers))

    def _compile(self, key: tuple, layer_idx: int | None = None, bound: bool = False) -> None:
        full, bf16, rows, q, whole = key
        if layer_idx is None:
            layer_idx = next(i for i in sorted(self.layers) if key in self._layer_variants(i, rows, q))
        w, dev = self.layers[layer_idx].weights, self.device

        def stand_in(dtype, stride=(1, )):
            return torch.zeros(64, dtype=dtype, device=dev).as_strided((1, ) * len(stride), stride)

        # BF16 experts compile on the layer's slices when it has them: the w13 slices are exactly 2 GiB, and a storage
        # over 2 GiB - 1 bytes changes the compile key on AMD (the buffer ops' reach).
        experts = w.experts if (bound or bf16) and w.experts is not None else None
        if experts is None and bf16:
            experts = bf16_experts.stand_ins(self.world, dev)
        elif experts is None:
            experts = tuple(stand_in(torch.uint8, stride) for _, stride in prepared_layout(self.world).values())
        k_cache, v_cache = self._caches.get(layer_idx) if bound and layer_idx in self._caches else (stand_in(
            self.kv[0]), stand_in(self.kv[0]))
        kernel = launch_rows(self.scratch, self.step, layer_idx, self.peer.addresses,
                             dataclasses.replace(w, experts=experts), rank=self.rank, full=full, rows=rows,
                             whole_rows=whole, bf16_experts=bf16, h=stand_in(torch.float32), a=stand_in(torch.bfloat16),
                             h_out=stand_in(torch.float32), a_out=stand_in(torch.bfloat16),
                             seq_len=stand_in(torch.int32), slots=stand_in(torch.int32),
                             page_table=stand_in(torch.int32), table_stride=TABLE_STRIDE, k_cache=k_cache,
                             v_cache=v_cache, kv_page=self.kv[1], window=self.window, compile_only=True, chain=q)
        if dev.type == "cuda":
            from .peer import check_residency

            layer, _ = _kernels()
            check_residency(kernel, dev, layer.GRID)

    def precompile(self, rows: int, q: int = 1) -> None:
        """Compile every launch variant of a width (rows of requests of ``q`` tokens). Startup only, before the
        ranks' first launch."""
        if _capturing():
            raise RuntimeError("Runner.precompile inside a graph capture")
        for key in sorted(self.variants(rows, q) - self._compiled):
            self._compile(key)
            self._compiled.add(key)

    def jit_entries(self) -> int:
        """The layer kernel's compiled binaries in this process; a launch with an uncompiled key adds one."""
        layer, _ = _kernels()
        return sum(len(c[0]) for c in layer.tlx_muse_spark_layer_gfx950.device_caches.values())

    def bind(self, *, caches: dict | None = None, max_pages: int | None = None) -> None:
        """After the framework allocated its KV caches (eager, not in a capture).

        ``caches``: per layer, its ``(k_cache, v_cache)``. The compiled variants are compiled again on them and
        on the expert slices (a cache hit unless a storage over 2 GiB changes the key on AMD). ``max_pages``: the
        widest page table a request can have; reserves the fixed-stride tables several requests' tables are copied
        into when their row stride is not a multiple of 16.
        """
        if _capturing():
            raise RuntimeError("Runner.bind inside a graph capture")
        if max_pages is not None:
            pages = -(-int(max_pages) // 16) * 16
            self._tables = torch.zeros(2, MAX_ROWS, pages, dtype=torch.int32, device=self.device)
        self._caches = dict(caches or {})
        before = self.jit_entries()
        for key in sorted(self._compiled):
            for i in sorted(self.layers):
                if key in self._layer_variants(i, key[2], key[3]):
                    self._compile(key, i, bound=True)
        self._jit_entries = self.jit_entries()
        if self._jit_entries != before:
            logger.warning("Muse Spark TLX: rank %d compiled %d variants again at bind (a storage over 2 GiB)",
                           self.rank, self._jit_entries - before)

    # ------------------------------------------------------------------ launches
    def _memoized(self, key, make):
        # A capture derives its own tensors (in the graph's pool): one made eagerly would be freed under the graph.
        key = (*key, _capturing())
        if key not in self._memo:
            self._memo[key] = make()
        return self._memo[key]

    def _table(self, page_table: torch.Tensor, requests: int) -> tuple[torch.Tensor, int]:
        """A layer's page tables as the launch reads them, and their row stride."""
        if (page_table.dtype != torch.int32 or page_table.dim() != 2 or page_table.shape[0] < requests
                or page_table.stride(1) != 1):
            raise ValueError(f"page table {page_table.dtype} {tuple(page_table.shape)} {page_table.stride()}: "
                             f"want int32 [>= {requests}, pages] with unit column stride")
        if requests == 1:
            return page_table[:1], TABLE_STRIDE
        if page_table.stride(0) % 16 == 0:
            return page_table[:requests], page_table.stride(0)

        def copy():
            # A step reads at most two distinct tables (full and sliding-window layers).
            slot = sum(1 for key in self._memo if key[0] == "table" and key[-1] == _capturing())
            if self._tables is None or slot >= self._tables.shape[0] or page_table.shape[1] > self._tables.shape[2]:
                raise RuntimeError("page tables need Runner.bind(max_pages=...) (two distinct tables a step at most)")
            dst = self._tables[slot, :requests]
            dst[:, :page_table.shape[1]].copy_(page_table[:requests])
            return dst

        dst = self._memoized(("table", page_table.data_ptr(), tuple(page_table.shape), requests), copy)
        return dst, self._tables.stride(1)

    def launch(self, layer_idx: int, residual: torch.Tensor, attn_input: torch.Tensor, *, seq_lens: torch.Tensor,
               k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor, write_slots: torch.Tensor,
               rows: int, positions: torch.Tensor | None = None, whole_rows: bool | None = None,
               out: torch.Tensor | None = None, cos_sin: torch.Tensor | None = None,
               attn_out: torch.Tensor | None = None, final_norm: bool = False,
               query_length: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Run layer ``layer_idx`` on ``rows`` rows on the current stream: requests of ``query_length`` consecutive
        tokens (1: a decode step; ``VERIFY_Q``: a verify step of 1 or 2 requests).

        Args:
            residual: FP32 ``[rows, 8192]`` whole rows, or ``[rows, 1024]`` this rank's columns as a previous
                launch with ``whole_rows=False`` returned them. Launches of up to 8 rows take whole rows only.
            attn_input: BF16 ``[rows, 8192]``, this layer's normalized attention input.
            seq_lens: each request's key count including its ``query_length`` rows (int32 or int64 ``[requests]``).
            k_cache, v_cache: the layer's caches ``[slots, 2, 64]`` in ``kv``'s format.
            page_table: int32 ``[requests, pages]`` page ids of the layer's cache, by absolute position.
            write_slots: this step's rows' cache slots (``[rows]``, see ``map_slots``).
            positions: unused; the launch derives each row's position as its key count minus one.
            whole_rows: write the residual's whole rows (default: unless layer ``layer_idx + 1`` is registered).
            out: where whole rows go (default: ``residual`` in place, when it holds whole rows).
            attn_out: where the next layer's attention input goes (default: a runner buffer, valid for two launches).
            final_norm: return the model's final norm of the BF16-rounded residual instead of the next attention
                input (whole rows, on ``final_norm_layer`` only).

        Returns ``(residual, next attention input)``: the residual is whole rows (with ``whole_rows=False`` up to 8
        rows, a runner buffer valid for two launches), or past 8 rows without ``whole_rows`` this rank's columns, to
        pass to the next launch. Per-step inputs derived from ``seq_lens``, ``page_table`` and ``write_slots`` are made
        once a step (keyed by the tensors) and reused by the step's other launches until ``end_step``.
        """
        del positions
        if layer_idx not in self.layers:
            raise KeyError(f"layer {layer_idx} is not registered")
        if (rows, query_length) not in SHAPES:
            raise ValueError(f"{rows} rows of {query_length}-token requests: a launch takes one of {sorted(SHAPES)}")
        entry = self.layers[layer_idx]
        if entry.weights.experts is None:
            raise RuntimeError(f"layer {layer_idx} has no expert slices (Runner.set_experts)")
        _check(attn_input, "attention input", torch.bfloat16, (rows, HIDDEN))
        if residual.dtype != torch.float32 or residual.shape[0] != rows or residual.shape[1] not in (HIDDEN, OWNED):
            raise ValueError(f"residual {residual.dtype} {tuple(residual.shape)}: want FP32 [{rows}, 8192 or 1024]")
        whole = (layer_idx + 1 not in self.layers) if whole_rows is None else bool(whole_rows)
        if final_norm and (not whole or layer_idx != self.final_norm_layer):
            raise ValueError(f"layer {layer_idx}: the final norm takes whole rows on the final-norm layer "
                             f"({self.final_norm_layer})")
        parity = layer_idx & 1
        if mirrors_residual(rows):
            # A mirrored residual: whole rows in and out, and every rank forms the MoE input of all columns from them.
            if residual.shape[1] != HIDDEN:
                raise ValueError(f"residual {tuple(residual.shape)}: a launch of {rows} rows takes whole rows")
            h_out = (out if out is not None else residual) if whole else self._mirror[parity, :rows]
            if whole:
                _check(h_out, "residual out", torch.float32, (rows, HIDDEN))
            h = residual
            if not residual.is_contiguous() or residual.data_ptr() == h_out.data_ptr():
                # A copy of the rows in: the launch writes the residual in place.
                h = self._mirror[parity ^ 1, :rows]
                h.copy_(residual)
        else:
            if residual.shape[1] == OWNED and residual.is_contiguous():
                h = residual
            else:
                h = self._own[parity ^ 1, :rows]
                h.copy_(residual[:, self.rank * OWNED:(self.rank + 1) * OWNED])
            if whole:
                h_out = out if out is not None else residual
                _check(h_out, "residual out", torch.float32, (rows, HIDDEN))
            else:
                h_out = self._own[parity, :rows]
        a_out = self._attn[parity, :rows] if attn_out is None else attn_out
        if h_out.data_ptr() == h.data_ptr() or a_out.data_ptr() == attn_input.data_ptr():
            raise RuntimeError(f"layer {layer_idx}: outputs alias inputs (launch consecutive layers between hand-offs)")
        q = query_length
        seq_len = self._memoized(("lens", seq_lens.data_ptr(), rows, q), lambda: row_lengths(seq_lens, rows, q))
        slots = self._memoized(("slots", write_slots.data_ptr(), rows), lambda: map_slots(write_slots, rows))
        table, stride = self._table(page_table, rows // q)
        weights = entry.weights
        if cos_sin is not None and cos_sin is not weights.cos_sin:
            weights = dataclasses.replace(weights, cos_sin=cos_sin)
        launch_rows(self.scratch, self.step, layer_idx, self.peer.addresses, weights, rank=self.rank, full=entry.full,
                    rows=rows, whole_rows=2 if final_norm else whole, h=h, a=attn_input, h_out=h_out, a_out=a_out,
                    seq_len=seq_len, slots=slots, page_table=table, table_stride=stride, k_cache=k_cache,
                    v_cache=v_cache, kv_page=self.kv[1], window=self.window, bf16_experts=entry.bf16, chain=q)
        return h_out, a_out

    def end_step(self) -> None:
        """Advance the mailbox tag after a step's last launch (enqueued, so a graph replays it) and forget the
        step's derived inputs. Outside a capture, logs an error when a launch compiled while serving."""
        self.step.add_(1)
        self._memo.clear()
        if self._jit_entries is not None and not _capturing():
            n = self.jit_entries()
            if n != self._jit_entries:
                logger.error("Muse Spark TLX: rank %d compiled %d launch variants while serving", self.rank,
                             n - self._jit_entries)
                self._jit_entries = n

    def close(self) -> None:
        """Release the peer mailboxes (collective)."""
        close = getattr(self.peer, "close", None)
        if close is not None:
            close()
