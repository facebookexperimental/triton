"""gfx950 backend for the Muse Spark Open decode layer."""

import dataclasses
import hashlib

import torch
import torch.distributed as dist

from ...._catalog import InvalidInput
from ._gfx950 import _runner
from ._gfx950.packing import HIDDEN, OWNED, POOL_OWNED, POOLED, WORLD, LayerWeights
from ._gfx950.peer import agree_on_errors


@dataclasses.dataclass(frozen=True)
class _Weights:
    packed: LayerWeights
    full: bool


def _launch_shapes(shapes):
    """``prepare``'s shapes as sorted ``(rows, q)`` pairs: an int ``T`` is the decode width ``(T, 1)``."""
    pairs = set()
    for entry in shapes:
        rows, q = tuple(entry) if isinstance(entry, (tuple, list)) and len(entry) == 2 else (entry, 1)
        if any(not isinstance(v, int) or isinstance(v, bool) for v in (rows, q)) or (rows, q) not in _runner.SHAPES:
            raise InvalidInput(f"unsupported gfx950 Muse decode shapes {shapes}: each is a width in {_runner.WIDTHS} "
                               f"or a (rows, q) pair in {sorted(_runner.SHAPES)}")
        pairs.add((rows, q))
    return tuple(sorted(pairs))


def _all_columns(t, group):
    """The TP group's slices of a vector, in rank order: rank ``r`` holds columns ``r * len(t) ..``."""
    parts = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(parts, t, group=group)
    return torch.cat(parts)


def prepare_weights(weights, consts, full, device, *, group):
    """Pack unshuffled expert and dense tensors on the caller's device."""
    if consts:
        raise InvalidInput("tlx.ops.muse_decode_monokernel_weights has fixed model constants on gfx950")
    shapes = {
        "qkvg": (2304, HIDDEN),
        "o": (HIDDEN, OWNED),
        "alpha1": (OWNED, ),
        "beta1": (OWNED, ),
        "pre_gain": (OWNED, ),
        "router": (256, OWNED),
        "router_bias": (256, ),
        "pool": (POOL_OWNED, HIDDEN),
        "pre_exp_gain": (POOLED, ),
        "pen_gain": (POOL_OWNED, ),
        "post": (OWNED, POOLED),
        "post_gain": (HIDDEN, ),
        "alpha2": (OWNED, ),
        "beta2": (HIDDEN, ),
        "in_gain": (HIDDEN, ),
    }
    if not dist.is_initialized() or dist.get_world_size(group) != WORLD or dist.get_rank(group) < 0:
        raise InvalidInput("tlx.ops.muse_decode_monokernel_weights expects a TP8 group for EP-local experts")
    expert_shapes = dict(w13=(32, 8192, 2048), s13=(32, 8192, 128), w2=(32, 4096, 2048), s2=(32, 4096, 128))
    fields = {}
    for name, shape in {**shapes, **expert_shapes, "cos_sin": (None, 64)}.items():
        t = weights.get(name)
        dtype = (torch.uint8 if name in expert_shapes else torch.bfloat16 if name in ("qkvg", "o", "pool",
                                                                                      "post") else torch.float32)
        valid_shape = isinstance(t, torch.Tensor) and (t.ndim == 2 and t.shape[0] > 0 and t.shape[1] == 64
                                                       if name == "cos_sin" else tuple(t.shape) == shape)
        if not valid_shape or t.dtype != dtype or t.device != device:
            raise InvalidInput(f"tlx.ops.muse_decode_monokernel_weights expects {name} {shape} {dtype} on {device}")
        fields[name] = t.contiguous()
    # A row's owner rank combines all of the row's pooled columns, so every rank needs the whole post-expert norm.
    # Up to 8 rows every rank forms the MoE input of all 8192 columns from whole residual rows, so it needs the
    # whole attention residual gate and pre-FFN norm too.
    for name in ("pen_gain", "alpha1", "beta1", "pre_gain"):
        fields[name] = _all_columns(fields[name], group)
    experts = _runner.build_experts(*(fields[k] for k in ("w13", "s13", "w2", "s2")), group=group)
    return _Weights(LayerWeights.prepare(**fields, experts=experts), bool(full))


class Workspace(_runner.Runner):
    """Peer mailboxes and precompiled layer variants on one gfx950 rank."""

    def __init__(self, device, *, group, cpu_group, timeout_s):
        if (not dist.is_initialized() or dist.get_world_size(group) != WORLD or cpu_group is None
                or dist.get_backend(cpu_group) != "gloo"
                or dist.get_process_group_ranks(group or dist.group.WORLD) != dist.get_process_group_ranks(cpu_group)
                or dist.get_rank(group) < 0):
            raise InvalidInput("tlx.ops.muse_decode_monokernel_workspace expects matching TP8 device and Gloo groups")
        super().__init__(device=device, rank=dist.get_rank(group), cpu_group=cpu_group, device_group=group,
                         deadline_s=timeout_s)
        self._op_weights = {}
        self._layer_order = ()
        self._next_layer = 0
        self._prepare_failed = False

    def _select_kv(self, k, v):
        if (not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor) or k.shape != v.shape or k.ndim != 3
                or k.shape[1:] != (2, 64) or k.dtype != v.dtype or k.dtype not in (_runner.FP8, torch.bfloat16)
                or k.device != self.device or v.device != self.device or not k.is_contiguous()
                or not v.is_contiguous()):
            raise InvalidInput(
                "tlx.ops.muse_decode_monokernel expects matching contiguous FP8 or BF16 KV tensors [slots, 2, 64]")
        return k.dtype, 16 if k.dtype == _runner.FP8 else 64

    def prepare(self, layers, *, caches, max_pages, shapes):
        """Collectively agree on the launch protocol, then prepare the actual KV tensors for graph capture."""
        if _runner._capturing():
            raise InvalidInput("prepare the Muse decode workspace before entering a graph capture")
        try:
            config, error = self._prepare_config(layers, caches, max_pages, shapes), None
        except (TypeError, ValueError) as exc:
            config, error = None, str(exc)
        reports = [None] * self.world
        dist.all_gather_object(reports, (config, error), group=self.cpu_group)
        errors = [f"TP rank {rank}: {message}" for rank, (_, message) in enumerate(reports) if message is not None]
        if errors:
            raise InvalidInput("Muse decode workspace preparation failed\n" + "\n".join(errors))
        expected = reports[0][0]
        for rank, (actual, _) in enumerate(reports[1:], start=1):
            differences = [
                field for field in sorted(expected.keys() | actual.keys()) if actual.get(field) != expected.get(field)
            ]
            if differences:
                raise InvalidInput(f"Muse decode TP rank {rank} differs from TP rank 0 in {', '.join(differences)}")

        selected_kv = config["KV format"]
        if self.kv != selected_kv or self._prepare_failed:
            self._compiled.clear()
        self.kv = selected_kv
        self._prepare_failed = True
        error = None
        try:
            with torch.cuda.device(self.device):
                self.layers.clear()
                for idx, weights in layers.items():
                    self.add_layer(idx, weights.packed, full=weights.full)
                for rows, q in config["launch shapes"]:
                    self.precompile(rows, q)
                self.bind(caches=caches, max_pages=max_pages)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        # Wait for every rank to finish compilation and surface failures collectively.
        errors = agree_on_errors(self.cpu_group, error)
        if errors:
            raise InvalidInput("Muse decode workspace compilation failed\n" + "\n".join(errors))
        self._op_weights = dict(layers)
        self._layer_order = tuple(idx for idx, _ in config["layer order and kinds"])
        self._prepare_failed = False

    def _prepare_config(self, layers, caches, max_pages, shapes):
        if len(layers) == 0 or set(layers) != set(caches) or max_pages <= 0:
            raise InvalidInput("prepare expects a cache pair per layer and a positive maximum page count")
        if self._next_layer:
            raise InvalidInput("finish the current Muse decode step before preparing the workspace again")
        kv = {self._select_kv(*pair) for pair in caches.values()}
        if len(kv) != 1:
            raise InvalidInput("all layers in a Muse decode workspace must use the same KV format")
        shapes = _launch_shapes(tuple(shapes))
        if not shapes:
            raise InvalidInput("prepare expects at least one launch shape")
        for idx, weights in layers.items():
            if (not isinstance(idx, int) or not 0 <= idx < _runner.LAYER_SLOTS - 1 or not isinstance(weights, _Weights)
                    or weights.packed.qkvg.device != self.device):
                raise InvalidInput("prepare expects valid layer indices and gfx950 weights on the workspace device")
        order = tuple((idx, layers[idx].full) for idx in sorted(layers))
        (selected_kv, ) = kv
        if any(q != 1 for _, q in shapes) and selected_kv != (_runner.FP8, _runner.PAGE_SIZE):
            raise InvalidInput("gfx950 Muse verify shapes (q = 8) take FP8 E4M3 KV caches in 16-token pages")
        layer, mailbox = _runner._kernels()
        plans = "\n".join(
            str(
                layer.layer_plan(full, rows, False, layer.served_multi_req(full, rows, q), chain=q,
                                 kv_page=selected_kv[1]).key)
            for full in sorted({full
                                for _, full in order})
            for rows, q in shapes)
        return {
            "layer order and kinds": order,
            "launch shapes": shapes,
            "KV format": selected_kv,
            "maximum page-table width": max_pages,
            "sliding window": self.window,
            "poll retry limit": mailbox.MAX_RETRIES,
            "kernel source": layer.tlx_muse_spark_layer_gfx950.cache_key,
            "mailbox protocol": (_runner.LAYER_SLOTS, hashlib.sha256(plans.encode()).hexdigest()),
        }


def launch(x, stream, out, new_stream, meta, weights, workspace, layer, *, keep_residual_cols, query_length=1):
    if not isinstance(workspace, Workspace) or workspace.device != x.device:
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects a gfx950 workspace on x's device")
    if workspace._prepare_failed:
        raise InvalidInput("prepare the gfx950 Muse decode workspace successfully before launching again")
    if not isinstance(weights, _Weights) or weights.packed.qkvg.device != x.device:
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects gfx950 weights on x's device")
    rows, _ = x.shape
    q = query_length
    if (rows, q) not in _runner.SHAPES:
        raise InvalidInput(f"unsupported gfx950 Muse decode shape: {rows} rows of {q}-token requests")
    requests = rows // q
    if not isinstance(layer, int) or not 0 <= layer < _runner.LAYER_SLOTS - 1:
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects a gfx950 layer index in [0, 62]")

    order = workspace._layer_order
    if not order and _runner._capturing():
        raise InvalidInput("prepare the Muse decode workspace before entering a graph capture")
    if order and layer != order[workspace._next_layer]:
        raise InvalidInput(f"gfx950 Muse decode expected layer {order[workspace._next_layer]}, got {layer}")
    finish_step = not order or workspace._next_layer == len(order) - 1
    if keep_residual_cols and finish_step:
        raise InvalidInput("the last gfx950 Muse decode layer must return whole residual rows")
    whole_rows = not keep_residual_cols
    device = x.device

    def check(t, dtype, shape, *, contiguous=True, aligned=True):
        return (isinstance(t, torch.Tensor) and t.device == device and t.dtype == dtype and t.ndim == len(shape)
                and all(dim is None or dim == actual for dim, actual in zip(shape, t.shape))
                and (t.is_contiguous() if contiguous else t.stride(-1) == 1)
                and (not aligned or t.data_ptr() % 16 == 0))

    lengths, slots, pages = (meta[k] for k in ("seq", "loc", "pt"))
    if (not check(x, torch.bfloat16,
                  (rows, HIDDEN)) or not any(check(stream, torch.float32, (rows, n)) for n in (HIDDEN, OWNED))
            or not check(out, torch.bfloat16,
                         (rows, HIDDEN)) or (whole_rows and not check(new_stream, torch.float32, (rows, HIDDEN)))):
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects contiguous BF16 activations and FP32 residuals")
    if (not any(check(lengths, dtype, (None, ), aligned=False) for dtype in (torch.int32, torch.int64))
            or not any(check(slots, dtype, (None, ), aligned=False) for dtype in (torch.int32, torch.int64))
            or not check(pages, torch.int32,
                         (None, None), contiguous=False) or not check(meta["cos_sin"], torch.float32, (None, 64))
            or len(lengths) < requests or len(slots) < rows or len(pages) < requests):
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects request lengths and page tables, and per-row slots")
    if stream.shape[1] != HIDDEN and _runner.mirrors_residual(rows):
        raise InvalidInput(f"tlx.ops.muse_decode_monokernel takes whole residual rows at width {rows}")
    kv = workspace._select_kv(meta["k_cache"], meta["v_cache"])
    if order and kv != workspace.kv:
        raise InvalidInput("gfx950 Muse decode KV format differs from the prepared workspace")
    if q != 1 and kv != (_runner.FP8, _runner.PAGE_SIZE):
        raise InvalidInput("gfx950 Muse verify steps take FP8 E4M3 KV caches in 16-token pages")
    if not order:
        workspace.kv = kv
    if out.data_ptr() == x.data_ptr():
        raise InvalidInput("tlx.ops.muse_decode_monokernel requires distinct input and output activations")

    if workspace._op_weights.get(layer) is not weights:
        if order:
            raise InvalidInput("the gfx950 Muse decode weights differ from the prepared layer")
        workspace.add_layer(layer, weights.packed, full=weights.full)
        workspace._op_weights[layer] = weights
    if requests > 1 and pages.stride(0) % 16:
        if workspace._tables is None or workspace._tables.shape[-1] < pages.shape[1]:
            raise InvalidInput("prepare the Muse decode workspace with enough pages for the page table")
    residual, activation = workspace.launch(layer, stream, x, seq_lens=lengths, k_cache=meta["k_cache"],
                                            v_cache=meta["v_cache"], page_table=pages, write_slots=slots, rows=rows,
                                            whole_rows=whole_rows, out=new_stream, attn_out=out,
                                            cos_sin=meta["cos_sin"], query_length=q)
    if finish_step:
        workspace.end_step()
        workspace._next_layer = 0
    else:
        workspace._next_layer += 1
    return activation, residual
