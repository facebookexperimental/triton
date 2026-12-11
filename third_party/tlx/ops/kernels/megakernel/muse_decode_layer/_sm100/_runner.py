"""Host internals of the sm100 Muse Spark decode layer: the workspace (scratch, flags, counters and the push plane),
the cross-rank protocol digest, the TMA descriptors of the weights and KV caches, and the compile and launch of the
layer kernel (``layer._mono_layer_kernel``). The backend entry ``sm100.py`` validates the inputs and calls these."""

from __future__ import annotations

import functools
import hashlib
import inspect
import re
import threading

import torch
from triton import knobs
from triton.runtime import driver
from triton.tools.tensor_descriptor import TensorDescriptor

from ....._catalog import InvalidInput
from . import plan as _plan
from . import sync as _S
from .layer import _mono_layer_kernel
from .layout import (
    ATT_SPLITS,
    BK,
    D,
    HK,
    KT,
    MIN_GRID,
    N_FLAGS,
    NUM_WARPS,
    PAGE,
    POISON_OFF,
    TMAX,
    TOPK,
    X1W,
    X2W,
    X3T_OFF,
    X3T_WORDS,
    X3W,
    X4S_OFF,
    X4S_WORDS,
    X4W,
)
from .plan import DIMS


@functools.lru_cache(maxsize=None)
def num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


DEFAULT_TIMEOUT_NS = 20_000_000_000


def plane_words(world=DIMS.world):
    """32-bit words of one rank's push plane (X1..X4, two phases each, 16 poison words, the expert partial rows and the
    FFN boundary partial sums)."""
    if world != DIMS.world:
        raise InvalidInput(f"muse_decode_layer: world {world} != {DIMS.world}")
    return 2 * world * TMAX.value * (X1W.value + X2W.value + X3W.value + X4W.value) + 16 + X3T_WORDS + X4S_WORDS


def _plane_layout():
    return (plane_words(), POISON_OFF.value, X3T_OFF.value, X4S_OFF.value, N_FLAGS, MIN_GRID.value)


def protocol_digest(timeout_ns=DEFAULT_TIMEOUT_NS):
    """Hash of the cross-rank protocol of this build: model dimensions, the per-width plans, the plane layout, the
    deadline and the kernel source (Triton's cache key of the layer kernel covers its source, the functions it calls
    and the globals they read). Ranks whose digests differ would wait for words that never come."""
    return protocol_digest_of(_mono_layer_kernel.cache_key, timeout_ns)


def protocol_digest_of(kernel_key, timeout_ns=DEFAULT_TIMEOUT_NS):
    return _plan.protocol_digest("sm100", DIMS.world, extra=(_plane_layout(), timeout_ns, kernel_key))


def check_protocol_agreement(digests):
    """Raise ``InvalidInput`` unless every rank's ``protocol_digest()`` (``digests[r]``) is the same."""
    bad = [r for r, d in enumerate(digests) if d != digests[0]]
    if bad:
        raise InvalidInput(f"muse_decode_layer: ranks {bad} run a different kernel or plan than rank 0 (protocol "
                           f"digests {sorted(set(digests))}); every rank must run the same build")


class Workspace:
    """Per-rank state of the layer kernel: scratch buffers, flags, counters, the launch counter and the push plane.

    ``group`` (a ``torch.distributed`` process group of ``DIMS.world`` ranks, one GPU each, on one node): the plane is a
    symmetric-memory allocation peer-mapped over the group (collective), and every rank checks that all ranks run the
    same protocol (``protocol_digest``). ``group=None``: one GPU stands in for all ranks (for tests): this rank's pushes
    fill every source slot of its own plane, so each exchange sums ``world`` copies of this rank's partials. Calls on
    one workspace must not overlap (one stream, or ordered streams). ``timeout_s``: the deadline of every wait.

    Each launch takes its tag from a device-side launch counter that the launch itself advances, so CUDA-graph replays
    and repeated calls need no host action. ``err`` (int32, a word of this rank's plane) is 0 while healthy; a wait
    that gives up ORs in its bit (``sync.ERR_*``: 2 a cross-rank receive, 4 a flag wait, 8 a sum-of-squares exchange,
    16 an expert handoff), and a cross-rank receive that gives up ORs 256 into every rank's ``err``. After that the
    outputs of every launch, on every rank, are undefined (every wait stops at its next check, so launches still
    complete) until ``reset()``. ``error()`` returns this rank's word, with 256 added when another rank's word is
    non-zero, so every rank reports every failure; once it has returned a non-zero value, ``launch`` raises until
    ``reset()``."""

    def __init__(self, device, *, group=None, timeout_s=DEFAULT_TIMEOUT_NS / 1e9, max_slots=64):
        device = torch.device(device)
        if device.type != "cuda":
            raise InvalidInput(f"muse_decode_layer: workspace device {device} is not a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if max_slots < TMAX.value * TOPK.value:
            raise InvalidInput(f"muse_decode_layer: max_slots {max_slots} < {TMAX.value * TOPK.value}")
        if not 0.001 <= timeout_s <= 3600:
            raise InvalidInput(f"muse_decode_layer: timeout_s {timeout_s} must be in [0.001, 3600]")
        self.device, self.world, self.group = device, DIMS.world, group
        self.timeout_ns = int(timeout_s * 1e9)
        self._needs_reset = False
        with torch.cuda.device(device):
            if group is None:
                self.rank, self.single_gpu = 0, True
                self.plane = torch.zeros(plane_words(), dtype=torch.int32, device=device)
                peers = [self.plane.data_ptr()] * self.world
                self._peer_err = []
            else:
                import torch.distributed as dist
                import torch.distributed._symmetric_memory as symm_mem

                if dist.get_world_size(group) != self.world:
                    raise InvalidInput(f"muse_decode_layer: group of {dist.get_world_size(group)} ranks, "
                                       f"expected {self.world}")
                self.rank, self.single_gpu = dist.get_rank(group), False
                self.plane = symm_mem.empty(plane_words(), dtype=torch.int32, device=device)
                self.plane.zero_()
                handle = symm_mem.rendezvous(self.plane, group)
                peers = [int(p) for p in handle.buffer_ptrs]
                self._handle = handle
                self._peer_err = [
                    handle.get_buffer(r, (1, ), torch.int32, POISON_OFF.value)
                    for r in range(self.world)
                    if r != self.rank
                ]
                torch.cuda.synchronize(device)
                digests = [None] * self.world
                dist.all_gather_object(digests, protocol_digest(self.timeout_ns), group=group)
                check_protocol_agreement(digests)
            if len(peers) != self.world or any(p % 16 for p in peers):
                raise InvalidInput(f"muse_decode_layer: plane base addresses {peers} must be 16-byte aligned")
            self._alloc(device, peers, max_slots)

    def _alloc(self, device, peers, max_slots):
        f = dict(device=device)
        t, d = TMAX.value, DIMS
        self.qkv = torch.zeros(t, d.qkv_rows, dtype=torch.bfloat16, **f)
        self.q8 = torch.zeros(t, d.q_width, dtype=torch.float8_e4m3fn, **f)
        self.att_acc = torch.zeros(t * d.kv_heads * ATT_SPLITS.value, 8, d.head_dim, dtype=torch.float32, **f)
        self.att_ml = torch.zeros(t * d.kv_heads * ATT_SPLITS.value, 16, dtype=torch.float32, **f)
        self.att_o = torch.zeros(t, d.q_width, dtype=torch.bfloat16, **f)
        self.y = torch.zeros(t, d.q_width, dtype=torch.bfloat16, **f)
        self.xf = torch.zeros(t, d.hidden, dtype=torch.bfloat16, **f)
        self.smid = torch.zeros(t, d.hidden, dtype=torch.float32, **f)
        self.rin = torch.zeros(t, d.hidden, dtype=torch.float32, **f)
        self.logits = torch.zeros(t, d.experts, dtype=torch.float32, **f)
        self.rid = torch.full((t * d.top_k, ), -1, dtype=torch.int32, **f)
        self.rwt = torch.zeros(t * d.top_k, dtype=torch.float32, **f)
        self.pooled = torch.zeros(t, d.pooled, dtype=torch.bfloat16, **f)
        self.xq = torch.zeros(t, d.pooled // 2, dtype=torch.uint8, **f)
        self.xs = torch.zeros(t, d.pooled // 16, dtype=torch.uint8, **f)
        self.pts = torch.zeros(t, dtype=torch.float32, **f)
        self.h1 = torch.zeros(max_slots, d.pooled, dtype=torch.bfloat16, **f)
        self.hq = torch.zeros(max_slots, d.pooled // 2, dtype=torch.uint8, **f)
        self.hs = torch.zeros(max_slots, d.pooled // 16, dtype=torch.uint8, **f)
        self.ts2 = torch.zeros(max_slots, dtype=torch.float32, **f)
        self.eo = torch.zeros(max_slots, d.pooled, dtype=torch.bfloat16, **f)
        self.comb = torch.zeros(t, d.pooled, dtype=torch.bfloat16, **f)
        self.unp = torch.zeros(2 * t, d.hidden, dtype=torch.bfloat16, **f)
        self.qkvp = torch.zeros(4, t, d.qkv_rows, dtype=torch.float32, **f)
        self.poolp = torch.zeros(8, t, d.pool_rows, dtype=torch.float32, **f)
        self.rlp = torch.zeros(64, t, d.experts, dtype=torch.float32, **f)
        self.unpp = torch.zeros(8, t, d.unpool_rows, dtype=torch.float32, **f)
        self.err = self.plane[POISON_OFF.value:POISON_OFF.value + 1]
        self.peers = torch.tensor([int(p) for p in peers], dtype=torch.int64, **f)
        self.epoch = torch.zeros(1, dtype=torch.int64, **f)  # launches << LAUNCH_SHIFT
        self.flags = torch.zeros(N_FLAGS, dtype=torch.int32, **f)
        self.ecnt = torch.zeros(max_slots, dtype=torch.int32, **f)
        self.opp = torch.zeros(t, d.hidden, dtype=torch.float32, **f)
        self.acnt = torch.zeros(2 * 5 * t * 4, dtype=torch.int32, **f)
        self.ssw = torch.zeros(4 * t * 8 * 5, dtype=torch.int64, **f)
        self.ssx = torch.zeros(6 * t * 8 * 8, dtype=torch.float32, **f)
        self.red = torch.zeros(t * 8, d.pooled, dtype=torch.bfloat16, **f)
        self.gtab = torch.zeros(num_sms(device.index) * 576, dtype=torch.int32, **f)  # expert group table per CTA

    def error(self):
        """This rank's error word, with ``sync.ERR_PEER`` (256) added when another rank's word is non-zero (read over
        the plane mapping); 0 when healthy. A non-zero value makes ``launch`` raise until ``reset()``."""
        e = int(self.err.item())
        if any(int(w.item()) for w in self._peer_err):
            e |= _S.ERR_PEER.value
        if e:
            self._needs_reset = True
        return e

    def reset(self):
        """Clear the error word, the planes, the flags and the counters after a failure. Collective over the group:
        every rank synchronizes its device, the ranks meet, each clears its own state (so no word of an earlier launch
        is left in any plane), and the ranks meet again before anyone launches."""
        torch.cuda.synchronize(self.device)
        if self.group is not None:
            import torch.distributed as dist

            dist.barrier(group=self.group)
        with torch.cuda.device(self.device):
            for t in (self.plane, self.flags, self.ecnt, self.acnt, self.ssw, self.ssx, self.epoch):
                t.zero_()
        torch.cuda.synchronize(self.device)
        if self.group is not None:
            dist.barrier(group=self.group)
        self._needs_reset = False

    def scratch_args(self):
        return (self.qkv, self.q8, self.att_acc, self.att_ml, self.att_o, self.y, self.xf, self.smid, self.rin,
                self.logits, self.rid, self.rwt, self.pooled, self.xq, self.xs, self.pts, self.h1, self.hq, self.hs,
                self.ts2, self.eo, self.comb, self.unp, self.qkvp, self.poolp, self.rlp, self.unpp, self.err,
                self.peers, self.epoch, self.flags, self.ecnt, self.opp, self.acnt, self.ssw, self.ssx, self.red,
                self.gtab)


class LayerWeights:
    """One layer's validated weights, their TMA descriptors and scalar constants (``prepare_weights``)."""

    def __init__(self, tensors, consts, full, device):
        self.tensors, self.consts, self.full, self.device = tensors, consts, full, device
        t = tensors

        def dense(w, cols):
            return TensorDescriptor.from_tensor(w, [128, cols])

        self.dense = (dense(t["wqkv"], 128), dense(t["wo"], 128), dense(t["wp"], 128), dense(t["wr"],
                                                                                             64), dense(t["wu"], 128))

        def scales(s):
            rows = s.shape[0] * s.shape[1]
            return TensorDescriptor.from_tensor(s.view(1, rows // 128, -1, 2, 256), [1, 1, KT.value, 2, 256])

        w13, w2 = t["w13"], t["w2"]
        self.experts = (TensorDescriptor.from_tensor(w13.view(-1, w13.shape[2]),
                                                     [128, BK.value // 2]), scales(t["s13"]),
                        TensorDescriptor.from_tensor(w2.view(-1, w2.shape[2]), [128, BK.value // 2]), scales(t["s2"]))


def _kv_descriptors(k_cache, v_cache):
    """TMA descriptors of the FP8 K / V caches as [pages, 64 tokens, 256 bytes], one KV head of one page per box (a
    trailing partial page of slots is never a valid page id)."""
    out = []
    for c in (k_cache, v_cache):
        n = c.shape[0] // PAGE.value
        v = c[:n * PAGE.value].view(n, PAGE.value, HK.value * D.value)
        out.append(TensorDescriptor(v, shape=list(v.shape), strides=list(v.stride()), block_shape=[1, 64, D.value]))
    return out


# The warp-specialize lowering emits the default warp group's CTA barriers (reductions, layout conversions,
# debug_barrier: `barrier.sync 0, 256`) without `.aligned`, because a partition barrier counts only that partition's
# threads. ptxas then treats the whole kernel as possibly warp-divergent: every shuffle and barrier gets a divergence
# check and an out-of-line copy (about twice the SASS instructions, and slower). This kernel's default group always runs
# whole, converged warps (block programming model), so its warp-specialized builds rewrite those barriers to the aligned
# `bar.sync 0, 256` (``_align_default_barriers``). A compile-stage hook does it; it is installed only around the one
# compile of each specialization of this kernel (``_compiled``, under a lock), and it touches only the PTX of this
# kernel's warp-specialized builds. Launches use the compiled kernel directly and never touch the global hook. While a
# compile of this kernel runs, kernels that other threads compile get the hook's key in their cache keys (a separate
# cache entry, same code) and other threads' launches take Triton's Python dispatch path. The rewrite is not needed
# once the lowering emits aligned barriers for warp-uniform partitions.
_HOOK_KEY = "muse_decode_layer.aligned_default_barriers.v2"
_ENTRY = re.compile(r"\.entry\s+_mono_layer_kernel\s*\(")
_WS_BUILD = re.compile(r"\bsetmaxnreg\.")
# The default partition's non-aligned CTA barrier (barrier 0, its NUM_WARPS warps), whatever the spacing.
_DEFAULT_BARRIER = re.compile(rf"(?<![\w.])barrier(?:\.cta)?\.sync\s+0\s*,\s*{NUM_WARPS * 32}\s*;")
_ALIGNED_DEFAULT_BARRIER = re.compile(rf"(?<![\w.])(?:bar(?:\.cta)?\.sync|barrier(?:\.cta)?\.sync\.aligned)\s+0\s*,"
                                      rf"\s*{NUM_WARPS * 32}\s*;")


def _align_default_barriers(ptx):
    """``ptx`` with the default partition's non-aligned CTA barriers of a warp-specialized build of this kernel
    rewritten to ``bar.sync 0, 256``; other PTX unchanged. Raises if a warp-specialized build has no default-partition
    barrier in either form (the lowering or the PTX printer changed: the rewrite would silently do nothing)."""
    if not (_ENTRY.search(ptx) and _WS_BUILD.search(ptx)):
        return ptx
    out, n = _DEFAULT_BARRIER.subn(f"bar.sync \t0, {NUM_WARPS * 32};", ptx)
    if n == 0 and not _ALIGNED_DEFAULT_BARRIER.search(ptx):
        raise RuntimeError("muse_decode_layer: the warp-specialized build has no default-partition CTA barrier "
                           f"(`barrier.sync 0, {NUM_WARPS * 32}`) to align; check the PTX rewrite")
    return out


def _stages_hook(prev):

    def hook(backend=None, stages=None, options=None, language=None, capability=None):
        if backend is None:
            key, digest = prev() if prev is not None else ("", "")
            return key + _HOOK_KEY, hashlib.sha256((digest + _HOOK_KEY).encode()).hexdigest()
        if prev is not None:
            prev(backend, stages, options, language, capability)
        make_ptx = stages["ptx"]
        stages["ptx"] = lambda src, metadata: _align_default_barriers(make_ptx(src, metadata))

    return hook


_COMPILE_LOCK = threading.Lock()
_COMPILED = {}
_PARAMS = list(inspect.signature(_mono_layer_kernel.fn).parameters.values())


def _compiled(args, kwargs, G, device, spec):
    """The compiled kernel of a launch and the values of its trailing (keyword) parameters, compiled on first use. The
    key holds everything Triton specializes the kernel on: the constexprs, and ``spec`` for the runtime arguments that
    can differ between launches (``launch``). The first compile of a key also checks that the persistent grid is
    co-resident: with one CTA per SM, the compiled kernel's registers and shared memory must fit an SM and G must not
    exceed the SM count (there is no cooperative launch)."""
    key = (device.index, G, tuple(sorted(kwargs.items())), spec)
    hit = _COMPILED.get(key)
    if hit is not None:
        return hit
    with _COMPILE_LOCK:
        hit = _COMPILED.get(key)
        if hit is not None:
            return hit
        prev = knobs.runtime.add_stages_inspection_hook
        knobs.runtime.add_stages_inspection_hook = _stages_hook(prev)
        try:
            k = _mono_layer_kernel.warmup(*args, grid=(G, ), **kwargs)
        finally:
            knobs.runtime.add_stages_inspection_hook = prev
        if hasattr(k, "result"):
            k = k.result()
        ptx = k.asm.get("ptx", "")
        if _WS_BUILD.search(ptx) and _DEFAULT_BARRIER.search(ptx):
            raise RuntimeError("muse_decode_layer: a warp-specialized build kept non-aligned default-partition "
                               "barriers")
        k._init_handles()
        props = torch.cuda.get_device_properties(device)
        threads = k.metadata.num_warps * 32
        regs_ok = k.n_regs * threads <= props.regs_per_multiprocessor
        smem_ok = k.metadata.shared <= props.shared_memory_per_block_optin
        if not (regs_ok and smem_ok and G <= props.multi_processor_count):
            raise InvalidInput(f"muse_decode_layer: grid {G} is not co-resident (regs {k.n_regs} x {threads} threads, "
                               f"shared {k.metadata.shared} B, {props.multi_processor_count} SMs)")
        tail = tuple(kwargs[p.name] if p.name in kwargs else p.default for p in _PARAMS[len(args):])
        _COMPILED[key] = (k, tail)
        return k, tail


def _launch_compiled(k, G, vals):
    """Launch compiled kernel ``k`` on G CTAs of the current stream with the values of all its parameters (Triton's
    launcher path)."""
    stream = driver.active.get_current_stream(torch.cuda.current_device())
    k.run(G, 1, 1, stream, k.function, k.packed_metadata, k.launch_metadata((G, 1, 1), stream, *vals),
          knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *vals)
