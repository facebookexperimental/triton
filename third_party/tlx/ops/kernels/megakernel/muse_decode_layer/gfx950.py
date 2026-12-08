"""gfx950 backend for the Muse Spark Open decode layer."""

import dataclasses

import torch
import torch.distributed as dist

from ...._catalog import InvalidInput
from ._gfx950 import _runner
from ._gfx950.packing import HIDDEN, OWNED, POOL_OWNED, POOLED, WORLD, LayerWeights


@dataclasses.dataclass(frozen=True)
class _Weights:
    packed: LayerWeights
    full: bool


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

    def _select_kv(self, k, v):
        if (not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor) or k.shape != v.shape or k.ndim != 3
                or k.shape[1:] != (2, 64) or k.dtype != v.dtype or k.dtype not in (_runner.FP8, torch.bfloat16)
                or k.device != self.device or v.device != self.device or not k.is_contiguous()
                or not v.is_contiguous()):
            raise InvalidInput(
                "tlx.ops.muse_decode_monokernel expects matching contiguous FP8 or BF16 KV tensors [slots, 2, 64]")
        return k.dtype, 16 if k.dtype == _runner.FP8 else 64

    def prepare(self, layers, *, caches, max_pages, shapes):
        """Register layer weights and compile for the actual KV tensors before using graph capture."""
        if _runner._capturing():
            raise InvalidInput("prepare the Muse decode workspace before entering a graph capture")
        if len(layers) == 0 or set(layers) != set(caches) or max_pages <= 0:
            raise InvalidInput("prepare expects a cache pair per layer and a positive maximum page count")
        if self._next_layer:
            raise InvalidInput("finish the current Muse decode step before preparing the workspace again")
        kv = {self._select_kv(*pair) for pair in caches.values()}
        if len(kv) != 1:
            raise InvalidInput("all layers in a Muse decode workspace must use the same KV format")
        shapes = sorted(set(shapes))
        if not shapes or any(not supports(*shape) for shape in shapes):
            raise InvalidInput(f"unsupported gfx950 Muse decode shapes {shapes}")
        for idx, weights in layers.items():
            if (not isinstance(idx, int) or not 0 <= idx < _runner.LAYER_SLOTS - 1 or not isinstance(weights, _Weights)
                    or weights.packed.qkvg.device != self.device):
                raise InvalidInput("prepare expects valid layer indices and gfx950 weights on the workspace device")
        selected_kv, = kv
        if self.kv != selected_kv:
            self._compiled.clear()
        self.kv = selected_kv
        self.layers.clear()
        for idx, weights in layers.items():
            self.add_layer(idx, weights.packed, full=weights.full)
        self._op_weights = dict(layers)
        self._layer_order = tuple(sorted(layers))
        for rows, q_len in shapes:
            self.precompile(rows, q_len)
        self.bind(caches=caches, max_pages=max_pages)
        # A first launch must not wait on a rank that is still compiling.
        dist.barrier(group=self.cpu_group)


def supports(rows, q_len):
    return (q_len == 1 and rows in _runner.WIDTHS) or (q_len == 8 and rows in (8, 16))


def launch(x, stream, out, new_stream, meta, weights, workspace, layer, *, q_len, keep_residual_cols):
    if not isinstance(workspace, Workspace) or workspace.device != x.device:
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects a gfx950 workspace on x's device")
    if not isinstance(weights, _Weights) or weights.packed.qkvg.device != x.device:
        raise InvalidInput("tlx.ops.muse_decode_monokernel expects gfx950 weights on x's device")
    rows, _ = x.shape
    if not supports(rows, q_len):
        raise InvalidInput(f"unsupported gfx950 Muse decode shape {(rows, q_len)}")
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
    requests = rows // q_len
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
    kv = workspace._select_kv(meta["k_cache"], meta["v_cache"])
    if order and kv != workspace.kv:
        raise InvalidInput("gfx950 Muse decode KV format differs from the prepared workspace")
    if not order:
        workspace.kv = kv
    if out.data_ptr() == x.data_ptr():
        raise InvalidInput("tlx.ops.muse_decode_monokernel requires distinct input and output activations")

    if workspace._op_weights.get(layer) is not weights:
        if order:
            raise InvalidInput("the gfx950 Muse decode weights differ from the prepared layer")
        workspace.add_layer(layer, weights.packed, full=weights.full)
        workspace._op_weights[layer] = weights
    if rows // q_len > 1 and pages.stride(0) % 16:
        if workspace._tables is None or workspace._tables.shape[-1] < pages.shape[1]:
            raise InvalidInput("prepare the Muse decode workspace with enough pages for the page table")
    residual, activation = workspace.launch(layer, stream, x, seq_lens=lengths, k_cache=meta["k_cache"],
                                            v_cache=meta["v_cache"], page_table=pages, write_slots=slots, rows=rows,
                                            q_len=q_len, whole_rows=whole_rows, out=new_stream, attn_out=out,
                                            cos_sin=meta["cos_sin"])
    if finish_step:
        workspace.end_step()
        workspace._next_layer = 0
    else:
        workspace._next_layer += 1
    return activation, residual
