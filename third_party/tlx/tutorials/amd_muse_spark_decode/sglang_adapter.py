# SPDX-License-Identifier: Apache-2.0
"""Reference SGLang adapter for the Muse Spark Open decode monokernel. Copy it into SGLang.

The tutorial does not import this file. Copy it to ``python/sglang/srt/rocm_muse_spark/tlx_monokernel.py`` in
SGLang (``zztbit/sglang`` branch ``muse-fbtriton-tlx``), next to ``tlx_ops.py``. It launches the layer from the
installed fbtriton (``triton.tlx.ops.muse_decode_monokernel``) and maps SGLang's ROCm
Muse Spark modules, ``forward_batch`` and the aiter sliding-window KV pool onto that API.

Switch: ``SGLANG_TLX_MONOKERNEL=1`` (off by default; when it is off, nothing here runs).

Three edits in ``rocm_muse_spark/model.py``:

1. ``_a4w4_keeps_native``: also keep the stored MXFP4 experts when ``tlx_monokernel.ENABLED``.
2. In ``MuseSparkTextForCausalLM.load_weights``, after the ``prepare_a4w4_weights`` loop (every TP rank, the
   same order)::

       if tlx_monokernel.ENABLED:
           tlx_monokernel.attach(self)

   ``attach`` sets ``tlx_monokernel`` on the decoder, ``self.model.language_model``: ``self.model`` is the
   ``MuseSparkModel`` wrapper, which forwards attribute reads only.

3. In ``MuseSpark1xModel.forward``, around the fused-boundary layer loop::

       mono = getattr(self, "tlx_monokernel", None)
       shape = mono.step_shape(forward_batch, stream.shape[0]) if mono is not None and sp is None else None
       for i, layer in enumerate(self.layers):
           if shape is not None and i in mono.layers:
               stream, attn_input = mono.launch(i, stream, attn_input, forward_batch, shape,
                                                whole_rows=i in self.layers_to_capture)
               attn_input_fp8 = None
           else:
               stream, attn_input, attn_input_fp8 = layer(...)  # unchanged
           ...
       if shape is not None:
           mono.end_step()

Eligibility: the kernels run layers 1-60 (MXFP4 experts) of a decode step of 1, 2, 4, 8 or 16 requests, or of a
DFlash2 verify of one or two requests of 8 draft tokens. These fall back to SGLang's own code: layers 0 and 61
(BF16 experts), prefill, extend and mixed batches, more than 16 requests, widths that were not precompiled, sequence
parallelism, and any KV format other than FP8 E4M3 in 16-token pages on the aiter backend's sliding-window pool.

Expert memory: SGLang's stored MXFP4 experts stay as they are until ``bind`` (the first eligible eager step) has
checked the caches and the free memory on every rank. Only then are the kernels' expert slices built, one layer at
a time. SGLang keeps each layer's stored copy if the preshuffled fallback is unavailable or
``SGLANG_TLX_MOE_A16W4=1`` uses it. If an eligibility check fails, the monokernel stays off and SGLang keeps
everything it loaded.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_TLX_MONOKERNEL", "0") == "1"
WIDTHS = (1, 2, 4, 8, 16)
WINDOW = 2047
HIDDEN = 8192
POOLED = 4096
WORLD = 8
FP8 = torch.float8_e4m3fn


def serving():
    """The framework-neutral layer API shipped with fbtriton."""
    from triton.tlx import ops as api

    return api


def current_backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend()


def effective_gain(norm) -> torch.Tensor:
    """A weighted RMSNorm's ``weight + gain_center``: the model's cache when present, else BF16."""
    cached = getattr(norm, "_effective_weight_cache", None)
    if cached is not None:
        return cached.data
    return norm._get_effective_weight().detach().to(torch.bfloat16)


def gate_coefficients(gate) -> tuple[torch.Tensor, torch.Tensor]:
    """A norm-preserving residual gate's ``(alpha, beta)``: the precomputed buffers, else computed."""
    if gate._alpha is not None and gate._beta is not None:
        return gate._alpha, gate._beta
    alpha, beta = gate._coefficients(gate.gate.view(1, -1).float() / gate.temperature)
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.full_like(beta, float(alpha))
    return alpha, beta


def is_full(layer) -> bool:
    return layer.self_attn.attn.sliding_window_size in (None, -1, 0)


def kernel_layers(layers) -> list[int]:
    """The layers the kernels run: every MXFP4-expert MoE layer but the first and last."""
    out = []
    for i, layer in enumerate(layers):
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if (0 < i < len(layers) - 1 and getattr(layer, "is_moe_layer", False)
                and type(experts).__name__ == "MuseSpark1xMxfp4Experts" and not experts.native_dropped):
            out.append(i)
    return out


def expert_tensors(experts):
    return (experts.w13_weight, experts.w13_weight_scale, experts.w2_weight, experts.w2_weight_scale)


def layer_tensors(layers, i: int, rank: int, cos_sin) -> dict:
    """Extract rank-local dense tensors and the stored EP-local experts."""
    layer = layers[i]
    attn, moe = layer.self_attn, layer.mlp
    own = slice(rank * (HIDDEN // WORLD), (rank + 1) * (HIDDEN // WORLD))
    pooled = slice(rank * (POOLED // WORLD), (rank + 1) * (POOLED // WORLD))
    a1, b1 = (t.reshape(-1).float() for t in gate_coefficients(layer.post_attention_residual_gate))
    a2, b2 = (t.reshape(-1).float() for t in gate_coefficients(layer.post_feedforward_residual_gate))
    w13, s13, w2, s2 = (t.data for t in expert_tensors(moe.experts))
    return dict(qkvg=attn.qkv_proj.weight.data, o=attn.o_proj.weight.data, alpha1=a1[own], beta1=b1[own],
                pre_gain=effective_gain(layer.pre_feedforward_layernorm).float()[own],
                router=moe.router.weight.data[own].T.contiguous(), router_bias=moe.expert_bias.data,
                pool=moe.pre_expert_proj.weight.data[pooled], pre_exp_gain=effective_gain(moe.pre_expert_norm).float(),
                pen_gain=effective_gain(moe.post_expert_norm).float()[pooled],
                post=moe.post_expert_proj.weight.data[own],
                post_gain=effective_gain(layer.post_feedforward_layernorm).float(), alpha2=a2[own], beta2=b2,
                in_gain=effective_gain(layers[i + 1].self_attn.pre_attn_norm).float(),
                cos_sin=attn.rotary_emb.cos_sin_cache.data if attn.rotary_emb is not None else cos_sin, w13=w13,
                s13=s13, w2=w2, s2=s2)


def config_reasons(parallel, kv_cache_dtype, page_size, q_len) -> list[str]:
    """Why the server's configuration cannot run the kernels (empty: it can)."""
    why = []
    if parallel.tp_size != 8 or parallel.attn_tp_size != 8 or parallel.moe_ep_size != 8:
        why.append(f"TP {parallel.tp_size} / attention TP {parallel.attn_tp_size} / EP {parallel.moe_ep_size}: "
                   "the kernels run TP8 EP8")
    if (kv_cache_dtype, int(page_size)) != ("fp8_e4m3", 16):
        why.append(f"KV cache {kv_cache_dtype} in {page_size}-token pages: the kernels read fp8_e4m3 in 16")
    if q_len not in (1, 8):
        why.append(f"{q_len} draft tokens: a verify launch takes 8")
    return why


def cache_reasons(backend, pool, layers, indices, window) -> list[str]:
    """Why the kernels cannot read this backend's caches (empty: they can)."""
    if type(backend).__name__ != "AiterAttnBackend":
        return [f"attention backend {type(backend).__name__}: the kernels read the aiter backend's caches"]
    why = []
    if (backend.kv_cache_dtype, backend.page_size) != (FP8, 16):
        why.append(f"KV cache {backend.kv_cache_dtype} in {backend.page_size}-token pages")
    if not getattr(backend, "decode_uses_page_table", False):
        why.append("the aiter decode metadata holds no page table (unified attention off)")
    if not backend.use_sliding_window_kv_pool or type(pool).__name__ != "SWAKVPool":
        return why + [f"KV pool {type(pool).__name__}: the kernels read the sliding-window pool"]
    m = pool.full_to_swa_index_mapping
    if m is None or m.dtype not in (torch.int32, torch.int64) or not m.is_contiguous():
        why.append("no contiguous full-to-SWA slot table")
    for name in ("k_scale", "v_scale"):
        s = getattr(backend, name, None)
        if s is not None and (not isinstance(s, torch.Tensor) or s.numel() != 1 or float(s) != 1.0):
            why.append(f"backend {name} {s}: the kernels read FP8 at unit scale")
    for i in indices:
        attn = layers[i].self_attn.attn
        _, is_swa = pool.layers_mapping[attn.layer_id]
        if is_swa != (attn.sliding_window_size == window):
            why.append(f"layer {i}: pool {'sliding' if is_swa else 'full'} vs window {attn.sliding_window_size}")
        for t, what in zip(pool.get_kv_buffer(attn.layer_id), "KV"):
            if not (t.is_contiguous() and t.dim() == 3 and tuple(t.shape[1:]) == (2, 64) and t.dtype == FP8):
                why.append(f"layer {i} {what} cache {t.dtype} {tuple(t.shape)}: want contiguous FP8 [*, 2, 64]")
    return why


def attach(causal_lm) -> None:
    """The ``load_weights`` hook: build on the decoder and set it where ``MuseSpark1xModel.forward`` reads it."""
    decoder = causal_lm.model.language_model
    decoder.tlx_monokernel = build(decoder)


def keeps_stored_experts(experts) -> bool:
    """Whether SGLang's fallback needs the stored copy after the monokernel's expert slices exist."""
    return getattr(experts, "a4w4_weights", None) is None or os.environ.get("SGLANG_TLX_MOE_A16W4", "0") == "1"


def build(model):
    """The monokernel of a loaded ``MuseSpark1xModel`` on this rank, or None (logged). Collective over TP."""
    from sglang.srt.runtime_context import get_model, get_parallel, get_schedule, get_spec

    p, spec = get_parallel(), get_spec()
    q_len = int(spec.speculative_num_draft_tokens or 1) if spec.speculative_algorithm == "DFLASH" else 1
    why = config_reasons(p, get_model().kv_cache_dtype, get_schedule().page_size, q_len)
    if spec.speculative_algorithm not in (None, "DFLASH"):
        why.append(f"speculative algorithm {spec.speculative_algorithm}")
    if why:
        logger.warning("TLX monokernel off: %s", "; ".join(why))
        return None
    if not kernel_layers(list(model.layers)):
        logger.warning("TLX monokernel off: no layer kept its stored MXFP4 experts")
        return None
    return TlxMonokernel(model, p, q_len)


class TlxMonokernel:
    """One rank's monokernel layers and the per-step mapping from SGLang's batch."""

    def __init__(self, model, parallel, q_len: int):
        import time

        api, t0 = serving(), time.time()
        self.api, self.q_len, self.rank = api, q_len, parallel.tp_rank
        self.cpu_group, self.device_group = parallel.tp_group.cpu_group, parallel.tp_group.device_group
        layers = self.modules = list(model.layers)
        self.layers = frozenset(kernel_layers(layers))
        device = layers[0].self_attn.qkv_proj.weight.device
        self.workspace = api.muse_decode_monokernel_workspace(device, group=self.device_group, cpu_group=self.cpu_group)
        self.cos_sin = next(m.self_attn.rotary_emb.cos_sin_cache.data
                            for m in layers
                            if m.self_attn.rotary_emb is not None)
        for i in self.layers:
            experts = layers[i].mlp.experts
            if int(layers[i].mlp.local_expert_start) != self.rank * experts.w13_weight.shape[0]:
                raise ValueError(f"layer {i}: the slices take EP's contiguous experts a rank")
        self.shapes = {(rows, 1) for rows in WIDTHS}
        if q_len == 8:
            self.shapes.update(((8, 8), (16, 8)))
        self.weights = {}
        self.bound, self.disabled, self._ops, self._owned = False, None, None, None
        logger.info("TLX monokernel: rank %d, layers %d-%d, shapes %s, built in %.1f s", self.rank, min(self.layers),
                    max(self.layers), sorted(self.shapes),
                    time.time() - t0)

    def _agree(self, ok: bool) -> bool:
        """Whether every TP rank passes a check."""
        import torch.distributed as dist

        flag = torch.tensor([int(ok)], dtype=torch.int32)
        if dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.cpu_group)
        return bool(flag.item())

    def _memory_reasons(self) -> list[str]:
        """The expert build swaps each layer's stored copy for its slices; it needs room for one layer's
        temporaries (and every layer's slices when the stored copies stay)."""
        device = self.modules[min(self.layers)].self_attn.qkv_proj.weight.device
        if device.type != "cuda":
            return []
        per_layer = sum(t.numel() * t.element_size()
                        for t in expert_tensors(self.modules[min(self.layers)].mlp.experts))
        retained = sum(keeps_stored_experts(self.modules[i].mlp.experts) for i in self.layers)
        need = (4 + retained) * per_layer
        free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device)
        return [] if free >= need else [f"expert slices need {need / 2**30:.1f} GiB free, {free / 2**30:.1f} GiB"]

    def _prepare_weights(self) -> None:
        """Pack one layer at a time so its stored expert copy can be reclaimed."""
        for i in sorted(self.layers):
            tensors = layer_tensors(self.modules, i, self.rank, self.cos_sin)
            self.weights[i] = self.api.muse_decode_monokernel_weights(tensors, full=is_full(self.modules[i]),
                                                                      group=self.device_group)
            experts = self.modules[i].mlp.experts
            if not keeps_stored_experts(experts):
                del tensors
                for tensor in expert_tensors(experts):
                    tensor.data = tensor.data.new_empty(0)
                experts.native_dropped = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def bind(self, backend=None) -> None:
        """At the first eligible eager step (collective): check the caches and memory on every rank, then build
        the expert slices and bind the caches. On any failure the monokernel stays off and nothing is dropped."""
        if backend is None:
            backend = current_backend()
        pool = backend.token_to_kv_pool
        why = cache_reasons(backend, pool, self.modules, sorted(self.layers), WINDOW)
        why = why or self._memory_reasons()
        self.bound = True
        if not self._agree(not why):
            self.disabled = why or ["another rank's check"]
            logger.warning("TLX monokernel off: %s", "; ".join(self.disabled))
            return
        self.backend, self.swa_map = backend, pool.full_to_swa_index_mapping
        self.caches = {}
        for i in self.layers:
            attn = self.modules[i].self_attn.attn
            self.caches[i] = (*pool.get_kv_buffer(attn.layer_id), bool(pool.layers_mapping[attn.layer_id][1]))
        self._prepare_weights()
        self.workspace.prepare(self.weights, caches={i: c[:2]
                                                     for i, c in self.caches.items()}, max_pages=backend.max_num_pages,
                               shapes=self.shapes)

    def step_shape(self, forward_batch, rows: int):
        """``(rows, q_len)`` when the kernels run this step, else None (SGLang's own layers)."""
        mode = forward_batch.forward_mode
        q_len = 1 if mode.is_decode() else self.q_len if mode.is_target_verify() else 0
        if self.disabled or (rows, q_len) not in self.shapes:
            return None
        backend = current_backend()
        meta = getattr(backend, "forward_metadata", None)
        if getattr(meta, "kv_indices", None) is None or getattr(meta, "swa_page_table", None) is None:
            return None
        if not self.bound:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("TLX monokernel: bind before the first capture (an eager decode step)")
            self.bind(backend)
            if self.disabled:
                return None
        # Alternate decode graph runners can share the KV pool but own their
        # page tables. The bound cache tensors only apply to that same pool.
        elif (type(backend) is not type(self.backend) or backend.token_to_kv_pool is not self.backend.token_to_kv_pool
              or backend.max_num_pages > self.backend.max_num_pages):
            return None
        return rows, q_len

    def _step_ops(self, forward_batch, rows: int, q_len: int) -> tuple:
        """This step's key counts, (full, SWA) write slots and page tables, made at its first launch."""
        if self._ops is None:
            meta = current_backend().forward_metadata
            seq_lens = forward_batch.seq_lens[:rows // q_len]
            if forward_batch.forward_mode.is_target_verify():  # SGLang's verify lengths exclude the draft rows
                seq_lens = seq_lens + q_len
            loc = forward_batch.out_cache_loc
            self._ops = (seq_lens, loc[:rows], self.swa_map[loc[:rows].clamp_min(0)], meta.kv_indices,
                         meta.swa_page_table)
        return self._ops

    def launch(self, i: int, stream, attn_input, forward_batch, shape, whole_rows: bool = False):
        """Layer ``i``: (stream, next attention input). Between two kernel layers the stream is not updated."""
        rows, q_len = shape
        seq_lens, slot_full, slot_swa, table_full, table_swa = self._step_ops(forward_batch, rows, q_len)
        k_cache, v_cache, is_swa = self.caches[i]
        residual = self._owned if self._owned is not None else stream
        whole_rows = whole_rows or i + 1 not in self.layers
        attn_out, out = self.api.muse_decode_monokernel(
            attn_input,
            residual,
            self.weights[i],
            self.workspace,
            i,
            positions=None,
            seq_lens=seq_lens,
            cache_loc=slot_swa if is_swa else slot_full,
            page_table=table_swa if is_swa else table_full,
            k_cache=k_cache,
            v_cache=v_cache,
            cos_sin=self.cos_sin,
            new_stream=stream,
            q_len=q_len,
            keep_residual_cols=not whole_rows,
        )
        self._owned = None if out is stream else out
        return stream, attn_out

    def end_step(self) -> None:
        """After the step's layers (in the graph when capturing)."""
        assert self._owned is None, "TLX monokernel: the last kernel layer kept its residual columns"
        self._ops = None
