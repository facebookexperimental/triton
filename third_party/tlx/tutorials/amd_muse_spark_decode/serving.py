# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral serving interface for the Muse Spark Open decode layer.

A serving framework drives the layer launch through three steps, using plain
PyTorch tensors only:

1. ``pack_layer`` packs one decoder layer's checkpoint tensors on one TP8 rank
   (BF16 projections in N16 tiles, this rank's router columns, FP32 norm gains
   and residual-gate coefficients). ``build_experts`` gathers this rank's
   slices of every MXFP4 expert from the EP8 layout a checkpoint loader keeps
   (32 whole experts a rank). It is collective over the TP device group.
2. ``Runner`` owns the peer mailboxes, the residual hand-off buffers and the
   compiled launch variants. ``precompile`` compiles every variant of a width
   at startup. ``bind`` recompiles on the real caches and expert slices and
   reserves fixed-stride page tables. ``launch`` then only launches, and is
   CUDA-graph capturable.
3. After a step's last launch, ``end_step`` advances the mailbox tag.

A launch runs a whole MXFP4 layer: q | k | v | gate, the KV write and the
attention, o_proj and its TP reduction, the residual gate, the router and
top-8, the pooler, the experts, the unpooler and the FFN boundary. It takes up
to 16 one-token decode requests, or up to two DFlash2 verify requests of up
to 8 rows (16 rows in all). The KV cache is FP8 E4M3 in 16-token pages (or
BF16 in 64-token pages). Sliding-window layers attend to ``WINDOW`` keys
including their own.

Between two consecutive launches each rank keeps only its 1024 residual
columns (``whole_rows=False``). A launch whose output the framework reads
writes whole rows instead.
"""

from __future__ import annotations

import dataclasses
import logging

import torch

from .experts import EXPERTS, prepare, prepared_layout, slice_shapes
from .kernels.weights import bf16_tiles
from .packing import HIDDEN, OWNED, POOL_OWNED, WORLD, LayerWeights

logger = logging.getLogger(__name__)

WIDTHS = (1, 2, 4, 8, 16)  # the rows a served step pads to; any rows up to MAX_ROWS also launch
MAX_ROWS = 16
MAX_REQUESTS = 16  # one-token decode requests a launch takes
MAX_VERIFY_REQUESTS = 2  # DFlash2 verify requests a launch takes
MAX_Q_LEN = 8  # rows a verify request (DFlash2's draft block)
PAGE_SIZE = 16
WINDOW = 2047  # keys a sliding-window layer attends to, its own included (SGLang's sliding_window - 1)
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


def max_requests(q_len: int) -> int:
    """Requests a launch takes: ``MAX_REQUESTS`` one-token requests, or verify requests of ``q_len`` rows."""
    if q_len == 1:
        return MAX_REQUESTS
    return min(MAX_VERIFY_REQUESTS, MAX_ROWS // q_len) if q_len <= MAX_Q_LEN else 0


def supports(rows: int, q_len: int) -> bool:
    """Whether one launch takes ``rows`` rows of requests of ``q_len`` rows each."""
    return 1 <= q_len and 1 <= rows <= MAX_ROWS and rows % q_len == 0 and rows // q_len <= max_requests(q_len)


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


def row_lengths(seq_lens: torch.Tensor, rows: int, q_len: int) -> torch.Tensor:
    """Each row's key count, its own key included (int32 ``[rows]``). ``seq_lens`` counts each request's keys
    including all ``q_len`` rows of this step; row ``j`` of a request has ``seq_len - q_len + 1 + j`` keys.
    Device ops only (graph safe); a view for one-token requests in int32."""
    lens = seq_lens[:rows // q_len]
    if q_len == 1:
        return lens.to(torch.int32)
    steps = torch.arange(1 - q_len, 1, dtype=lens.dtype, device=lens.device)
    return (lens[:, None] + steps[None, :]).reshape(-1).to(torch.int32)


def map_slots(slots: torch.Tensor, rows: int, index_map: torch.Tensor | None = None) -> torch.Tensor:
    """The rows' KV write slots (int32 ``[rows]``) in a layer's cache: ``slots`` as given, or translated through
    ``index_map`` (for example a full-to-sliding-window pool table). Device ops only."""
    slots = slots[:rows]
    if index_map is not None:
        slots = index_map[slots.clamp_min(0)]
    return slots.to(torch.int32)


def _flat_f32(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).float().contiguous()


def _check(t: torch.Tensor, name: str, dtype, shape) -> torch.Tensor:
    if t.dtype != dtype or tuple(t.shape) != tuple(shape):
        raise ValueError(f"{name}: {t.dtype} {tuple(t.shape)}, expected {dtype} {tuple(shape)}")
    return t


@torch.no_grad()
def pack_layer(*, rank: int, qkvg, o, attn_gate, pre_ffn_norm, router, router_bias, pre_expert_proj, pre_expert_norm,
               post_expert_norm, post_expert_proj, post_ffn_norm, ffn_gate, next_attn_norm, cos_sin,
               experts=None) -> LayerWeights:
    """Pack one decoder layer for rank ``rank`` of TP8 from checkpoint tensors.

    Args:
        qkvg: BF16 ``[2304, 8192]``, this rank's q | k | v | output-gate rows (attention TP shard).
        o: BF16 ``[8192, 1024]``, this rank's o_proj input columns.
        attn_gate, ffn_gate: ``(alpha, beta)`` of the post-attention and post-FFN residual gates, ``[8192]`` each
            (any float dtype; flattened to FP32).
        pre_ffn_norm, post_ffn_norm, next_attn_norm: effective RMSNorm gains ``weight + gain_center``, ``[8192]``.
            ``next_attn_norm`` is the next layer's input norm, folded into this launch's output.
        router: FP32 ``[8192, 256]`` (the checkpoint's ``[hidden, experts]``). router_bias: FP32 ``[256]``.
        pre_expert_proj: BF16 ``[4096, 8192]`` pooler. post_expert_proj: BF16 ``[8192, 4096]`` unpooler.
        pre_expert_norm, post_expert_norm: effective gains, ``[4096]``.
        cos_sin: FP32 ``[positions, 64]`` rotary table (any table on a NoPE layer).
        experts: ``build_experts``'s output, or None to add it later with ``dataclasses.replace``.
    """
    own = slice(rank * OWNED, (rank + 1) * OWNED)
    pool_own = slice(rank * POOL_OWNED, (rank + 1) * POOL_OWNED)
    _check(qkvg, "qkvg", torch.bfloat16, (QKVG_ROWS, HIDDEN))
    _check(o, "o", torch.bfloat16, (HIDDEN, OWNED))
    _check(router, "router", torch.float32, (HIDDEN, EXPERTS))
    alpha1, beta1 = (_flat_f32(t) for t in attn_gate)
    alpha2, beta2 = (_flat_f32(t) for t in ffn_gate)
    return LayerWeights(
        qkvg=bf16_tiles(qkvg),
        o=bf16_tiles(o),
        alpha1=alpha1[own],
        beta1=beta1[own],
        pre_gain=pre_ffn_norm.float()[own].contiguous(),
        router=router[own].t().contiguous(),
        router_bias=router_bias.contiguous(),
        pool=bf16_tiles(pre_expert_proj[pool_own]),
        pre_exp_gain=pre_expert_norm.float().contiguous(),
        pen_gain=post_expert_norm.float()[pool_own].contiguous(),
        post=bf16_tiles(post_expert_proj[own]),
        post_gain=post_ffn_norm.float().contiguous(),
        alpha2=alpha2[own],
        beta2=beta2,
        in_gain=next_attn_norm.float().contiguous(),
        cos_sin=cos_sin,
        experts=experts,
    )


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


def layer_bytes(world: int = WORLD) -> int:
    """One layer's prepared expert slices on one rank, in bytes."""
    return sum(shape[0] * stride[0] for shape, stride in prepared_layout(world).values())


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
                q_len: int, whole_rows: bool, h, a, h_out, a_out, seq_len, slots, page_table, table_stride: int,
                k_cache, v_cache, kv_page: int = PAGE_SIZE, window: int = WINDOW, compile_only: bool = False):
    """One layer launch on the current stream: the operands as the kernel reads them (``Runner.launch`` derives
    them from per-request inputs). ``h`` is this rank's FP32 ``[rows, 1024]`` residual columns, ``a`` the BF16
    ``[rows, 8192]`` attention input; ``seq_len`` and ``slots`` are per row (int32)."""
    layer, _ = _kernels()
    attn_ops, moe_ops = weights.kernel_args(h=h, a=a, seq_len=seq_len, slot=slots, page_table=page_table,
                                            table_stride=table_stride, k_cache=k_cache, v_cache=v_cache, h_out=h_out,
                                            a_out=a_out)
    return layer.launch_layer(scratch, step, layer_idx, addresses, attn_ops, moe_ops, None, None, None, None, None,
                              rank=rank, full=full, rows=rows, chain=q_len, whole_rows=whole_rows, bf16_experts=False,
                              compile_only=compile_only, kv_page=kv_page, window=window)


def scratch_pairs(max_rows: int = MAX_ROWS) -> int:
    """Int64 mailbox entries for every launch of up to ``max_rows`` rows (both kinds of layer)."""
    layer, _ = _kernels()
    return max(
        layer.layer_plan(full, rows, q, True, False, False, layer.served_multi_req(full, rows, q)).scratch_pairs
        for full in (False, True)
        for rows in range(1, max_rows + 1)
        for q in range(1, rows + 1)
        if supports(rows, q))


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@dataclasses.dataclass
class _Layer:
    weights: LayerWeights
    full: bool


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
        # Residual hand-off by layer parity: a launch's outputs never alias its inputs.
        self._own = torch.zeros(2, MAX_ROWS, OWNED, dtype=torch.float32, device=self.device)
        self._attn = torch.zeros(2, MAX_ROWS, HIDDEN, dtype=torch.bfloat16, device=self.device)
        self._tables = None  # [2, MAX_REQUESTS, pages]: several requests' tables at a fixed row stride
        self._memo: dict = {}  # this step's derived inputs, made at their first launch
        self._compiled: set = set()
        self._caches: dict = {}
        self._jit_entries = None

    @property
    def scratch(self) -> torch.Tensor:
        return self.peer.scratch

    def add_layer(self, layer_idx: int, weights: LayerWeights, *, full: bool) -> None:
        """Register (or replace) layer ``layer_idx``'s packed weights; ``full``: a full-attention layer."""
        if not 0 <= layer_idx < LAYER_SLOTS - 1:
            raise ValueError(f"layer index {layer_idx} outside the mailbox tags' {LAYER_SLOTS - 1} slots")
        self.layers[layer_idx] = _Layer(weights, bool(full))

    def set_experts(self, layer_idx: int, experts: tuple) -> None:
        """Attach ``build_experts``'s slices to a registered layer."""
        lay = prepared_layout(self.world)
        for t, (name, (shape, stride)) in zip(experts, lay.items()):
            if tuple(t.shape) != shape or t.stride() != stride:
                raise ValueError(f"layer {layer_idx} {name}: {tuple(t.shape)} {t.stride()}, want {shape} {stride}")
        entry = self.layers[layer_idx]
        entry.weights = dataclasses.replace(entry.weights, experts=tuple(experts))

    # ------------------------------------------------------------------ compiles
    def variants(self, rows: int, q_len: int = 1) -> set:
        """Launch variants a step of ``rows`` rows can run: ``(full, rows, q_len, whole rows)``."""
        if not supports(rows, q_len):
            return set()
        kinds = {entry.full for entry in self.layers.values()}
        return {(full, rows, q_len, whole) for full in kinds for whole in (True, False)}

    def _compile(self, key: tuple, layer_idx: int | None = None, bound: bool = False) -> None:
        full, rows, q_len, whole = key
        if layer_idx is None:
            layer_idx = next(i for i, e in sorted(self.layers.items()) if e.full == full)
        w, dev = self.layers[layer_idx].weights, self.device

        def stand_in(dtype, stride=(1, )):
            return torch.zeros(64, dtype=dtype, device=dev).as_strided((1, ) * len(stride), stride)

        experts = w.experts if bound and w.experts is not None else None
        if experts is None:
            experts = tuple(stand_in(torch.uint8, stride) for _, stride in prepared_layout(self.world).values())
        k_cache, v_cache = self._caches.get(layer_idx) if bound and layer_idx in self._caches else (stand_in(
            self.kv[0]), stand_in(self.kv[0]))
        launch_rows(self.scratch, self.step, layer_idx, self.peer.addresses, dataclasses.replace(w, experts=experts),
                    rank=self.rank, full=full, rows=rows, q_len=q_len, whole_rows=whole, h=stand_in(torch.float32),
                    a=stand_in(torch.bfloat16), h_out=stand_in(torch.float32), a_out=stand_in(torch.bfloat16),
                    seq_len=stand_in(torch.int32), slots=stand_in(torch.int32), page_table=stand_in(torch.int32),
                    table_stride=TABLE_STRIDE, k_cache=k_cache, v_cache=v_cache, kv_page=self.kv[1], window=self.window,
                    compile_only=True)

    def precompile(self, rows: int, q_len: int = 1) -> None:
        """Compile every launch variant of a width. Startup only, before the ranks' first launch."""
        if _capturing():
            raise RuntimeError("Runner.precompile inside a graph capture")
        for key in sorted(self.variants(rows, q_len) - self._compiled):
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
            self._tables = torch.zeros(2, MAX_REQUESTS, pages, dtype=torch.int32, device=self.device)
        self._caches = dict(caches or {})
        before = self.jit_entries()
        for key in sorted(self._compiled):
            for i, entry in sorted(self.layers.items()):
                if entry.full == key[0]:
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
               rows: int, q_len: int = 1, positions: torch.Tensor | None = None, whole_rows: bool | None = None,
               out: torch.Tensor | None = None,
               attn_out: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run layer ``layer_idx`` on ``rows`` rows (``q_len`` rows a request) on the current stream.

        Args:
            residual: FP32 ``[rows, 8192]`` whole rows, or ``[rows, 1024]`` this rank's columns as a previous
                launch with ``whole_rows=False`` returned them.
            attn_input: BF16 ``[rows, 8192]``, this layer's normalized attention input.
            seq_lens: each request's key count including this step's rows (int32 or int64 ``[requests]``).
            k_cache, v_cache: the layer's caches ``[slots, 2, 64]`` in ``kv``'s format.
            page_table: int32 ``[requests, pages]`` page ids of the layer's cache, by absolute position.
            write_slots: this step's rows' cache slots (``[rows]``, see ``map_slots``).
            positions: unused; the launch derives each row's position as its key count minus one.
            whole_rows: write the residual's whole rows (default: unless layer ``layer_idx + 1`` is registered).
            out: where whole rows go (default: ``residual`` in place, when it holds whole rows).
            attn_out: where the next layer's attention input goes (default: a runner buffer, valid for two launches).

        Returns ``(residual, next attention input)``: the residual is whole rows, or this rank's columns to pass
        to the next launch. Per-step inputs derived from ``seq_lens``, ``page_table`` and ``write_slots`` are made
        once a step (keyed by the tensors) and reused by the step's other launches until ``end_step``.
        """
        del positions
        if layer_idx not in self.layers:
            raise KeyError(f"layer {layer_idx} is not registered")
        if not supports(rows, q_len):
            raise ValueError(f"{rows} rows of {q_len}: a launch takes {MAX_ROWS} rows, "
                             f"{MAX_REQUESTS} one-token or {MAX_VERIFY_REQUESTS} verify requests of {MAX_Q_LEN}")
        entry = self.layers[layer_idx]
        if entry.weights.experts is None:
            raise RuntimeError(f"layer {layer_idx} has no expert slices (Runner.set_experts)")
        _check(attn_input, "attention input", torch.bfloat16, (rows, HIDDEN))
        if residual.dtype != torch.float32 or residual.shape[0] != rows or residual.shape[1] not in (HIDDEN, OWNED):
            raise ValueError(f"residual {residual.dtype} {tuple(residual.shape)}: want FP32 [{rows}, 8192 or 1024]")
        whole = (layer_idx + 1 not in self.layers) if whole_rows is None else bool(whole_rows)
        parity = layer_idx & 1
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
        requests = rows // q_len
        seq_len = self._memoized(("lens", seq_lens.data_ptr(), rows, q_len), lambda: row_lengths(seq_lens, rows, q_len))
        slots = self._memoized(("slots", write_slots.data_ptr(), rows), lambda: map_slots(write_slots, rows))
        table, stride = self._table(page_table, requests)
        launch_rows(self.scratch, self.step, layer_idx, self.peer.addresses, entry.weights, rank=self.rank,
                    full=entry.full, rows=rows, q_len=q_len, whole_rows=whole, h=h, a=attn_input, h_out=h_out,
                    a_out=a_out, seq_len=seq_len, slots=slots, page_table=table, table_stride=stride, k_cache=k_cache,
                    v_cache=v_cache, kv_page=self.kv[1], window=self.window)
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
