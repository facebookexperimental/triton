"""``tlx.ops.muse_decode_monokernel`` on gfx950: one persistent launch per Muse Spark Open decode layer on TP8 (eight
xGMI-connected GPUs), for decode steps and for verify steps of speculative decoding (``query_length=8``). The plan,
protocol and packing checks run on the CPU (eight Gloo ranks, or eight threads), the mailbox stores, a compile of the
BF16 expert layers and the verify variants' compile on one gfx950 GPU. The layer checks spawn eight ranks and compare
every stage of a launch with an unfused PyTorch reference computed from the kernel's own input to that stage, so that a
difference upstream does not propagate. Layers 1 .. 60 hold MXFP4 experts, layers 0 and 61 BF16 experts (every rank
holds 1/8 of every expert); the last layer can also compute the model's final norm."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import math
import os
import pathlib
import random
import re
import socket
import sys
import threading
import time
import traceback
from datetime import timedelta
from queue import Empty
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import triton
import triton.language as tl

from triton._internal_testing import is_hip_cdna4
from triton.tlx import ops
from triton.tlx.ops import InvalidInput, UnsupportedOp
from triton.tlx.ops._catalog import CATALOG
from triton.tlx.ops.kernels.megakernel.muse_decode_layer import gfx950
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950 import _runner, bf16_experts, packing, peer
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels import mailbox, plan
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels._tlx import linear_layout
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.muse_spark import layer, moe_tail, widths
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.weights import bf16_tiles

_WORLD = 8
_HIDDEN, _OWNED, _POOLED, _POOL_OWNED = 8192, 1024, 4096, 512
_EXPERTS = 256
_PAGES = dict(_runner.KV_FORMATS)  # tokens a page: FP8 E4M3 16, BF16 64
_WINDOW = _runner.WINDOW  # keys a sliding layer attends to, its own included
_SEED = 67
_CONTEXT = 70000  # cos_sin rows: the longest context of any cell
# Request lengths of the stage cells: page and window edges in the first rows of every width.
_LENGTHS = (2049, 16, 2047, 17, 1, 2048, 15, 2046, 4100, 33, 2050, 64, 2, 3000, 31, 2045)
# Long contexts on a full layer. One row splits its keys 128 ways: more than 256 keys a split take the ring's copies of
# the chunk after next (once a split at 33,000 keys, three times at 70,000). Of two rows, the long one takes 127 splits
# of 315 keys: more than two chunks a split take the key groups.
_LONG_LENGTHS = ((33000, ), (70000, ), (40000, 16))
# z's cosine bound in those cells, whose keys hold similar shares of the softmax (_flatten_keys): one chunk of 128
# keys read from a wrong ring slot costs at least 1.4e-3 of cosine at 70,000 keys, the kernel's roundings at most
# about 6e-5 (a CPU model of its softmax and merge).
_LONG_Z_COS = 0.9998
_SPAWN_TIMEOUT_SECONDS = 1800
_NO_GFX950 = "requires a gfx950 GPU (is_hip_cdna4)"


def _least_free(count):
    return min((torch.cuda.mem_get_info(i)[0] for i in range(count)), default=0)


def _probe(queue):
    try:
        count = torch.cuda.device_count() if is_hip_cdna4() else 0
        queue.put((count, peer.topology_issue() if count else _NO_GFX950, _least_free(count), None))
    except Exception:
        queue.put((0, None, 0, traceback.format_exc()))


@functools.lru_cache(maxsize=None)
def _hardware():
    """``(gfx950 GPUs, why the tests that need them cannot run or None, the least free memory of a GPU in bytes)``.
    They skip only without a gfx950 GPU, with fewer than eight or with another ``peer.topology_issue()`` (the
    eight-rank tests), or with less than ``_BF16_FREE_GIB`` free on a GPU (the eight-rank BF16 expert tests); a probe
    that fails or does not answer raises. A child process probes, so that this process keeps CUDA uninitialized for
    the forked ranks."""
    if torch.cuda.is_initialized():
        count = torch.cuda.device_count() if is_hip_cdna4() else 0
        return count, (peer.topology_issue() if count else _NO_GFX950), _least_free(count)
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    probe = ctx.Process(target=_probe, args=(queue, ))
    probe.start()
    try:
        count, issue, free, error = queue.get(timeout=120)
    except Empty:
        raise RuntimeError("the GPU probe did not answer in 120 s") from None
    finally:
        probe.join(timeout=10)
        if probe.is_alive():
            probe.kill()
    if error is not None:
        raise RuntimeError(f"the GPU probe failed:\n{error}")
    return count, issue, free


requires_gfx950 = pytest.mark.skipif(_hardware()[0] < 1, reason=str(_hardware()[1]))
requires_tp8 = pytest.mark.skipif(_hardware()[1] is not None, reason=str(_hardware()[1]))
# A rank of a BF16 expert layer holds its 32 stored experts (3 GiB) and its column slices of all 256 (3 GiB), with the
# packing buffer and the reference's whole experts besides.
_BF16_FREE_GIB = 12
requires_tp8_bf16 = pytest.mark.skipif(
    _hardware()[1] is not None or _hardware()[2] < _BF16_FREE_GIB * 2**30,
    reason=str(_hardware()[1]) if _hardware()[1] is not None else f"needs {_BF16_FREE_GIB} GiB free on every GPU")


def _bits(t):
    return t.contiguous().view(torch.uint8).clone()


# --- Ranks ------------------------------------------------------------------------------------------------------------


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn(worker, world, *args, timeout_s=_SPAWN_TIMEOUT_SECONDS):
    if torch.cuda.is_initialized():
        here = str(pathlib.Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.append(here)
        worker = getattr(importlib.import_module(pathlib.Path(__file__).stem), worker.__name__)
        mp.set_forkserver_preload(["torch", "triton"])
        method = "forkserver"
    else:
        method = "fork"
    context = mp.start_processes(worker, args=(world, _free_port(), *args), nprocs=world, join=False,
                                 start_method=method)
    deadline = time.monotonic() + timeout_s
    try:
        while not context.join(timeout=max(deadline - time.monotonic(), 1), grace_period=5):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{worker.__name__} exceeded {timeout_s} s")
    except BaseException:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        raise


def _init_cpu(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(minutes=5))
    torch.set_num_threads(1)


def _init(rank, world, port):
    """This rank's GPU, the TP8 NCCL group (the default group) and a Gloo group of the same ranks."""
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank),
                            timeout=timedelta(minutes=10))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device("cuda", rank), dist.new_group(backend="gloo", timeout=timedelta(minutes=10))


def _advance(cpu_group):
    """Every rank is done with the last launch (and with reading its mailbox) before the next one."""
    torch.cuda.synchronize()
    dist.barrier(group=cpu_group)


def _finish(ws, cpu_group, failures, what):
    """Raise on every rank when any rank failed, with every rank's failures."""
    reports = [None] * _WORLD
    dist.all_gather_object(reports, failures, group=cpu_group)
    ws.close()
    dist.destroy_process_group(cpu_group)
    dist.destroy_process_group()
    bad = [f"rank {rank}: {failure}" for rank, report in enumerate(reports) for failure in report]
    assert not bad, f"{what}:\n" + "\n".join(bad[:60])


def _rank_differences(cpu_group, outputs):
    """The outputs (``{name: tensor}``, whole rows that every rank holds) whose bits differ from rank 0's."""
    mine = {name: _bits(t).cpu() for name, t in outputs.items()}
    every = [None] * _WORLD
    dist.all_gather_object(every, mine, group=cpu_group)
    return [f"{name} differs from rank 0's" for name in mine if not torch.equal(mine[name], every[0][name])]


# --- Reference: the layer's equations, one stage at a time, on TP8 ----------------------------------------------------

_TOP_K = 8
_ROUTE_TOLERANCE = 1e-5  # relative: how close to the 8th biased score an expert may swap with it
_Q_GAIN = 5.473006248474121
_ROUTER_SCALE = 0.17677669529663687
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _rms(x, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _rotary(x, cos_sin, *, stock_rounding):
    if stock_rounding:
        cos_sin = cos_sin.bfloat16().float()
        x = x.bfloat16().float()
    c, s = cos_sin.chunk(2, dim=-1)
    even, odd = x[..., ::2], x[..., 1::2]
    ec, os_, oc, es = even * c, odd * s, odd * c, even * s
    if stock_rounding:
        ec, os_, oc, es = (p.bfloat16().float() for p in (ec, os_, oc, es))
    return torch.stack((ec - os_, oc + es), dim=-1).flatten(-2)


def _dequantize_mxfp4(packed, scales):
    """FP32 values of a packed ``[N, K/2]`` E2M1 weight (two codes a byte, the low one first) and its E8M0 scales."""
    values = torch.tensor(_E2M1, device=packed.device)
    codes = torch.stack([packed & 15, packed >> 4], -1).view(packed.shape[0], -1).long()
    out = values[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    return out * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)


def _to_cache(x, dtype):
    """The cache bytes of ``x``: FP8 saturates at 448."""
    return (x.clamp(-448, 448) if dtype == _runner.FP8 else x).to(dtype).view(torch.uint8)


def _kv_projection(weights, a):
    """``((k, k_size), (v, v_size))``: the rows' exact K and V projections and the sums of their products' magnitudes
    (float64 ``[rows, 2, 64]`` each)."""
    w, a = weights["qkvg"][1024:1280].double(), a.double()
    exact, size = (x.reshape(-1, 2, 2, 64).unbind(1) for x in (a @ w.T, a.abs() @ w.abs().T))
    return tuple(zip(exact, size))


def _cache_reference(k, v, cos_sin, positions, *, full, dtype):
    """The new K / V cache bytes from the K and V projections ``k``, ``v`` (BF16 ``[rows, 2, 64]``), with the kernel's
    one BF16 rounding after the K norm and RoPE."""
    k = _rms(k.double(), 1e-5)
    if not full:
        k = _rotary(k, cos_sin[positions].double().unsqueeze(1), stock_rounding=False)
    return _to_cache(k.bfloat16().float(), dtype), _to_cache(v.float(), dtype)


def _rank_gather(x):
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return parts


def _rank_sum(x):
    total = torch.zeros_like(x, dtype=torch.float32)
    for part in _rank_gather(x):
        total.add_(part)
    return total


def _rms_gate(path, residual, alpha, beta):
    return torch.addcmul(alpha * residual, _rms(path, 1e-8).bfloat16().float(), beta)


def _mxfp4_roundtrip(x):
    """The per-32 scaling and E2M1 round-to-nearest-even of the expert input."""
    groups = x.bfloat16().float().reshape(-1, 32)
    peak = groups.abs().amax(dim=1)
    exponent = ((peak.view(torch.int32) + 0x200000) & 0x7F800000) >> 23
    scale = torch.exp2((exponent - 2).clamp(0, 254).float() - 127)
    scale = torch.where(peak == 0, 1.0, scale)[:, None]
    magnitudes = groups.abs() / scale
    levels = groups.new_tensor(_E2M1)
    midpoints = (levels[1:] + levels[:-1]) * 0.5
    bucket = torch.bucketize(magnitudes, midpoints)
    # A midpoint belongs to the even code; bucketize returns its lower code.
    upper = bucket.clamp(max=len(_E2M1) - 2)
    tie_up = (bucket % 2 == 1) & (magnitudes == midpoints[upper])
    rounded = levels[bucket + tie_up.to(bucket.dtype)].copysign(groups)
    return (rounded * scale).reshape(x.shape)


def _attention(weights, a, lengths, slots, page_table, k_cache, v_cache, *, full, window):
    """This rank's 16 gated heads (BF16 ``[rows, 1024]``) with the kernel's Q / K norm and RoPE rounding points. Writes
    the rows' new keys and values into ``k_cache`` / ``v_cache`` (copies of the caches before the launch)."""
    projection = (a.double() @ weights["qkvg"].double().T).bfloat16().float()
    q, k, v, gate = projection.split((1024, 128, 128, 1024), dim=-1)
    queries, keys, values = [], [], []
    for row, length in enumerate(lengths):
        q_heads = _rms(q[row].reshape(16, 64), 1e-5) * _Q_GAIN
        k_heads = _rms(k[row].reshape(2, 64), 1e-5)
        if not full:
            cos_sin = weights["cos_sin"][length - 1]
            q_heads = _rotary(q_heads, cos_sin, stock_rounding=False)
            k_heads = _rotary(k_heads, cos_sin, stock_rounding=False)
        queries.append(q_heads.bfloat16().float().reshape(2, 8, 64))
        keys.append(_to_cache(k_heads.bfloat16().float(), k_cache.dtype))
        values.append(_to_cache(v[row].reshape(2, 64), v_cache.dtype))
    slots = slots.long()
    k_cache.view(torch.uint8)[slots] = torch.stack(keys)
    v_cache.view(torch.uint8)[slots] = torch.stack(values)
    rows, page = [], _PAGES[k_cache.dtype]
    for row, length in enumerate(lengths):
        first = 0 if full else max(0, length - window)
        index = torch.arange(first, length, device=a.device)
        cached = page_table[row, index // page].long() * page + index % page
        # Through bytes: GPU advanced indexing of FP8 tensors varies by PyTorch build.
        all_k = k_cache.view(torch.uint8)[cached].view(k_cache.dtype).float().transpose(0, 1)
        all_v = v_cache.view(torch.uint8)[cached].view(v_cache.dtype).float().transpose(0, 1)
        probabilities = (queries[row] @ all_k.transpose(1, 2) * 0.125).softmax(dim=-1).bfloat16().float()
        out = (probabilities @ all_v).reshape(16, 64).bfloat16().float()
        rows.append((_rms(out, 1e-5) * gate[row].reshape(16, 64).sigmoid()).flatten().bfloat16())
    return torch.stack(rows)


def _attention_residual(weights, z, h, *, rank):
    """This rank's residual columns after attention (FP32 ``[rows, 1024]``) from the gated heads of the ranks."""
    owned = slice(rank * _OWNED, (rank + 1) * _OWNED)
    projected = _rank_sum((z.float() @ weights["o"].float().T).bfloat16()).bfloat16().float()
    normed = _rms(projected, 1e-8).bfloat16().float()
    return torch.addcmul(weights["alpha1"] * h[:, owned], weights["beta1"], normed[:, owned])


def _route_reference(weights, h1, *, rank):
    """``(ids, scores, biased)``: the top-8 experts (descending biased score, the lowest id first on a tie), and every
    expert's score and biased score."""
    owned = slice(rank * _OWNED, (rank + 1) * _OWNED)
    logits = _rank_sum((_rms(h1, 1e-5)[:, owned] * weights["pre_gain"]) @ weights["router"].T)
    scores = torch.sigmoid(logits * _ROUTER_SCALE)
    biased = scores + weights["router_bias"]
    return torch.argsort(biased, dim=-1, descending=True, stable=True)[:, :_TOP_K], scores, biased


def _route_failures(got_ids, got_weights, ids, scores, biased, *, exact):
    """The route against the reference's ``(ids, scores, biased)``. ``exact``: the reference's ids in its order (the
    tie cell). Otherwise each row's ids as a set: the kernel sums the router logits in another order than the
    reference, so an id may differ from the reference's only at the 8th / 9th boundary, where its biased score is
    within ``_ROUTE_TOLERANCE`` (relative) of the reference's 8th. The weights are compared id by id, with the
    reference's scores of the kernel's ids."""
    failures = []
    if exact:
        if not torch.equal(got_ids, ids):
            failures.append(f"route ids {got_ids.tolist()}, reference {ids.tolist()}")
    else:
        edge = biased.topk(_TOP_K + 1, dim=-1).values[:, _TOP_K - 1:]  # the 8th and 9th biased scores
        for row, (mine, theirs) in enumerate(zip(got_ids.tolist(), ids.tolist())):
            eighth, ninth = edge[row].tolist()
            slack = _ROUTE_TOLERANCE * abs(eighth)
            if len(set(mine)) == _TOP_K and all(
                    abs(float(biased[row, e]) - eighth) <= slack for e in set(mine) ^ set(theirs)):
                continue
            failures.append(f"row {row}: route ids {sorted(mine)}, reference {sorted(theirs)} (the reference's 8th "
                            f"and 9th biased scores {eighth:.9g}, {ninth:.9g})")
    selected = scores.gather(1, got_ids)
    want = selected / (selected.sum(dim=-1, keepdim=True) + 1e-15)
    error = float((got_weights - want).abs().amax())
    if not error <= 1e-6 * float(want.abs().amax()):
        failures.append(f"route weights differ by {error:.3g}")
    return failures


def _pool_reference(weights, h1, *, rank):
    """The pooled rows (BF16 ``[rows, 4096]``) from the residual after attention."""
    owned = slice(rank * _OWNED, (rank + 1) * _OWNED)
    moe_input = torch.cat(_rank_gather((_rms(h1, 1e-5)[:, owned] * weights["pre_gain"]).bfloat16()), dim=-1)
    return torch.cat(_rank_gather((moe_input.float() @ weights["pool"].float().T).bfloat16()), dim=-1)


def _expert_paths(weights, x, ids):
    """This rank's partial down projections (its 512 intermediate values) of the selected expert paths."""
    partial = torch.empty((*ids.shape, x.shape[-1]), dtype=torch.bfloat16, device=x.device)
    positions = {}
    for row, picks in enumerate(ids.tolist()):
        for route, expert in enumerate(picks):
            positions.setdefault(expert, []).append((row, route))
    for expert, picks in positions.items():
        rows, routes = zip(*picks)
        up_weight = _dequantize_mxfp4(weights["w13"][expert], weights["s13"][expert])
        down_weight = _dequantize_mxfp4(weights["w2"][expert], weights["s2"][expert])
        gate, up = (x[list(rows)] @ up_weight.T).chunk(2, dim=-1)
        intermediate = _mxfp4_roundtrip(F.silu(gate) * up)
        partial[list(rows), list(routes)] = (intermediate @ down_weight.T).bfloat16()
    return partial


def _expert_reference(weights, pooled, ids):
    """The selected experts' outputs (``[rows, 8, 4096]``, summed over the ranks) for the given pooled rows."""
    x = _mxfp4_roundtrip(_rms(pooled.float(), 1e-5) * weights["pre_exp_gain"])
    return _rank_sum(_expert_paths(weights, x, ids)).bfloat16().float()


def _bf16_expert_reference(weights, pooled, ids):
    """The selected BF16 experts' outputs (``[rows, 8, 4096]``, whole experts) for the given pooled rows, with the
    kernel's BF16 roundings: the expert input, the gate and up products, SiLU(gate) * up, and the outputs."""
    x = (_rms(pooled.float(), 1e-5) * weights["pre_exp_gain"]).bfloat16().float()
    out = torch.empty((*ids.shape, x.shape[-1]), device=x.device)
    for expert in sorted(set(ids.flatten().tolist())):
        w13, w2 = weights["expert"](expert)
        rows, routes = (ids == expert).nonzero(as_tuple=True)
        gate, up = (x[rows] @ w13.float().T).bfloat16().float().chunk(2, dim=-1)
        out[rows, routes] = ((F.silu(gate) * up).bfloat16().float() @ w2.float().T).bfloat16().float()
    return out


def _ffn_tail(weights, h1, experts, route_weights, final_norm=False):
    """The expert combine and the layer's boundary: the new residual rows and the next attention input
    (``final_norm``: the model's final norm, of the BF16-rounded residual)."""
    gains = torch.cat(_rank_gather(weights["pen_gain"]))
    scaled = (experts * gains).bfloat16().float()
    combined = (_rms(scaled, 1e-8) * route_weights[..., None]).sum(dim=1).bfloat16()
    p = torch.cat(_rank_gather((combined.float() @ weights["post"].float().T).bfloat16()), dim=-1).float()
    y = (p * weights["post_gain"]).bfloat16().float()
    h_out = _rms_gate(y, h1, torch.cat(_rank_gather(weights["alpha2"])), weights["beta2"])
    q = h_out.bfloat16().float() if final_norm else h_out
    return h_out, (_rms(q, 1e-5) * weights["in_gain"]).bfloat16()


def _steps(actual, expected):
    """Steps between finite encodings of one sign-magnitude float format (int8 or int16 views), both zeros as zero."""
    magnitude = 2**(8 * actual.element_size() - 1) - 1

    def ordered(bits):
        bits = bits.int()
        return torch.where(bits >= 0, bits, -(bits & magnitude))

    return (ordered(actual) - ordered(expected)).abs()


def _step_failures(actual, expected, bound, projection=None):
    """The failure of the values ``actual`` against ``expected`` (one float format, ``[rows, heads, 64]``) when one is
    more than ``bound`` steps away: the largest distance, how many values are at each distance, and the first value past
    ``bound`` (row, head, column) with ``projection``'s value there, when given."""
    distance = _steps(*(t.view(torch.int8 if t.element_size() == 1 else torch.int16) for t in (actual, expected)))
    largest = int(distance.amax())
    if largest <= bound:
        return []
    counts = torch.bincount(distance.flatten().clamp(max=4).long(), minlength=5).tolist()
    spread = ", ".join(f"{n} at {d if d < 4 else '4 or more'}" for d, n in enumerate(counts) if d and n)
    at = tuple(int(i) for i in (distance > bound).nonzero()[0])
    first = f"{float(actual[at].float()):.6g}, reference {float(expected[at].float()):.6g}"
    if projection is not None:
        first += f", projection {float(projection[at].float()):.6g}"
    count = int((distance > bound).sum())
    where = f"row {at[0]} head {at[1]} column {at[2]}"
    return [f"{count} values past {bound} step (largest {largest}; {spread}); the first at {where}: {first}"]


# An FP32 sum of BF16 products (exact in FP32) is off the exact sum by a few 2**-24 of the sum of the products'
# magnitudes: an add rounds by at most 2**-24 of its result, no partial sum is larger, and the kernels add in short
# chains. Near zero that is many of a value's BF16 steps, so the bound is one BF16 step (the final rounding) plus this
# many 2**-24 of that sum.
_FP32_SUM_ERROR = 16


def _bf16_step(x):
    """One BF16 step at the magnitude of each value of ``x`` (float64): the subnormal step below the normal range."""
    step = torch.ldexp(torch.ones_like(x), torch.frexp(x.abs()).exponent - 8)
    return torch.where(x == 0, 2.0**-133, step).clamp(min=2.0**-133)


def _sum_failures(actual, exact, size):
    """The failure of ``actual`` (BF16 ``[rows, heads, 64]``, FP32 sums rounded once) against the exact sums ``exact``
    (float64) of products whose magnitudes sum to ``size``, when a value is past ``_bf16_step(exact) +
    _FP32_SUM_ERROR * 2**-24 * size``: how many, the largest error in bounds, and the first one (row, head, column)."""
    error = (actual.double() - exact).abs()
    bound = _bf16_step(exact) + _FP32_SUM_ERROR * 2.0**-24 * size
    past = ~(error <= bound)  # a NaN is past the bound
    if not bool(past.any()):
        return []
    at = tuple(int(i) for i in past.nonzero()[0])
    return [
        f"{int(past.sum())} values past the bound (largest {float((error / bound).amax()):.3g} bounds); the first at "
        f"row {at[0]} head {at[1]} column {at[2]}: {float(actual[at].float()):.6g}, exact {float(exact[at]):.6g}, "
        f"bound {float(bound[at]):.3g}"
    ]


def _compare_cache(actual, expected, previous, slots, bound, projection=None):
    """A cache after a launch: unwritten slots byte-identical, no written NaN, the written values within ``bound`` steps
    of ``expected`` (the reference's bytes of the new rows)."""
    dtype = actual.dtype
    actual = actual.view(torch.uint8)
    unchanged = torch.ones(actual.shape[0], dtype=torch.bool, device=actual.device)
    unchanged[slots] = False
    failures = []
    if not torch.equal(actual[unchanged], previous[unchanged]):
        failures.append("an unwritten slot changed")
    written = actual[slots].view(dtype)
    if bool(written.float().isnan().any()):
        failures.append("a written value is a NaN")
    return failures + _step_failures(written, expected.view(dtype), bound, projection)


def _min_cos(actual, expected):
    """The smallest cosine over the rows of the last dimension; a pair of zero rows counts as 1."""
    a = actual.double().reshape(-1, actual.shape[-1])
    b = expected.double().reshape(-1, expected.shape[-1])
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    cos = F.cosine_similarity(a, b, dim=-1)
    both_zero = (a.norm(dim=-1) == 0) & (b.norm(dim=-1) == 0)
    return float(torch.where(both_zero, 1.0, cos).min())


# --- Fixtures ---------------------------------------------------------------------------------------------------------


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _expert_block(device, seed, block):
    """Experts ``32 block ..`` as rank ``block`` stores them (E2M1 codes and E8M0 scales of all 4096 intermediate
    values), the same on every rank."""
    g = _generator(device, seed * 1000 + 500 + block)
    codes = lambda *shape: torch.randint(0, 256, shape, dtype=torch.uint8, device=device, generator=g)
    # Uniform E2M1 codes with E8M0 exponents -9, -8 and -7 have RMS 0.0151, close to 1 / sqrt(4096).
    scales = lambda *shape: torch.randint(118, 121, shape, dtype=torch.uint8, device=device, generator=g)
    return dict(w13=codes(32, 8192, 2048), s13=scales(32, 8192, 128), w2=codes(32, 4096, 2048),
                s2=scales(32, 4096, 128))


def _rank_slice(experts, rank):
    """Rank ``rank``'s 512 intermediate values of the experts: its gate and up rows of ``w13`` and their columns of
    ``w2`` (two codes a byte, one scale per 32 values)."""
    inter = 4096 // _WORLD
    rows = lambda t: torch.cat((t[:, rank * inter:(rank + 1) * inter], t[:, 4096 + rank * inter:4096 +
                                                                         (rank + 1) * inter]), dim=1)
    cols = lambda t: t[:, :, rank * t.shape[2] // _WORLD:(rank + 1) * t.shape[2] // _WORLD].contiguous()
    return dict(w13=rows(experts["w13"]), s13=rows(experts["s13"]), w2=cols(experts["w2"]), s2=cols(experts["s2"]))


def _dense_weights(device, rank, seed):
    """This rank's dense slices, gains and RoPE table, as both the reference and the op read them."""
    shard, shared = _generator(device, seed + rank + 1), _generator(device, seed)

    def normal(shape, scale, *, dtype=torch.float32, generator=shard):
        return (torch.randn(shape, generator=generator, device=device) * scale).to(dtype)

    def matrix(n, k):
        return normal((n, k), 1 / math.sqrt(k), dtype=torch.bfloat16)

    def gain(size, base=1.0, generator=shard):
        return base + normal((size, ), 0.04, generator=generator)

    position = torch.arange(_CONTEXT, device=device, dtype=torch.float32)
    inverse_frequency = 10000.0**(-torch.arange(32, device=device, dtype=torch.float32) / 32)
    angle = position[:, None] * inverse_frequency
    return dict(
        qkvg=matrix(2304, _HIDDEN),
        o=matrix(_HIDDEN, 1024),
        alpha1=gain(_OWNED, 0.7),
        beta1=gain(_OWNED, 0.5),
        pre_gain=gain(_OWNED),
        router=normal((_EXPERTS, _OWNED), 1 / math.sqrt(_HIDDEN)),
        router_bias=normal((_EXPERTS, ), 0.045, generator=shared),
        pool=matrix(_POOL_OWNED, _HIDDEN),
        pre_exp_gain=gain(_POOLED, generator=shared),
        pen_gain=gain(_POOL_OWNED),
        post=matrix(_OWNED, _POOLED),
        post_gain=gain(_HIDDEN, generator=shared),
        alpha2=gain(_OWNED, 0.7),
        beta2=gain(_HIDDEN, 0.5, generator=shared),
        in_gain=gain(_HIDDEN, generator=shared),
        cos_sin=torch.cat((angle.cos(), angle.sin()), dim=-1),
    )


def _layer_weights(device, rank, seed):
    """``(logical, stored)``: this rank's weights as the reference reads them (its dense slices, its 512 intermediate
    values of every expert) and as the op takes them (the same dense slices, its 32 stored experts)."""
    dense = _dense_weights(device, rank, seed)
    slices, stored = {name: [] for name in ("w13", "s13", "w2", "s2")}, None
    for block in range(_WORLD):
        experts = _expert_block(device, seed, block)
        for name, t in _rank_slice(experts, rank).items():
            slices[name].append(t)
        if block == rank:
            stored = experts
        del experts
    return dict(dense, **{name: torch.cat(parts) for name, parts in slices.items()}), dict(dense, **stored)


def _stored_weights(device, rank, seed):
    """The op's tensors of :func:`_layer_weights` alone (no reference slices)."""
    return dict(_dense_weights(device, rank, seed), **_expert_block(device, seed, rank))


def _bf16_expert(device, seed, expert):
    """Expert ``expert``'s BF16 ``w13`` (its 4096 gate rows, then its 4096 up rows) and ``w2``, RMS 1 / 64, the same
    on every rank."""
    g = _generator(device, seed * 1000 + 700 + expert)
    w13 = (torch.randn(8192, 4096, device=device, generator=g) / 64).bfloat16()
    return w13, (torch.randn(4096, 4096, device=device, generator=g) / 64).bfloat16()


def _bf16_layer_weights(device, rank, seed):
    """``(logical, stored)`` of a BF16 expert layer (Muse Spark Open's layers 0 and 61): the dense slices with, for the
    reference, ``expert(e)`` (expert ``e`` whole, made on demand), and the op's dense slices with this rank's 32
    stored experts (experts ``32 rank ..``)."""
    dense = _dense_weights(device, rank, seed)
    w13 = torch.empty(32, 8192, 4096, dtype=torch.bfloat16, device=device)
    w2 = torch.empty(32, 4096, 4096, dtype=torch.bfloat16, device=device)
    for local in range(32):
        w13[local], w2[local] = _bf16_expert(device, seed, 32 * rank + local)
    return dict(dense, expert=functools.partial(_bf16_expert, device, seed)), dict(dense, w13=w13, w2=w2)


@dataclasses.dataclass
class _Batch:
    h: torch.Tensor  # FP32 residual rows, the same on every rank
    a: torch.Tensor  # BF16 attention input rows
    lengths: tuple
    seq_len: torch.Tensor
    slots: torch.Tensor
    page_table: torch.Tensor
    k_cache: torch.Tensor  # this rank's two KV heads
    v_cache: torch.Tensor
    index: torch.dtype = torch.int32  # of the lengths and slots the op takes
    q: int = 1  # rows a request: its last q tokens (``lengths`` is then each row's, ``seq_len`` each request's)

    def meta(self, k_cache=None, v_cache=None, seq_len=None):
        """The op's attention keywords for these rows (a step ``seq_len`` of later lengths writes their slots)."""
        seq_len = self.seq_len if seq_len is None else seq_len
        slots = _slots(self.page_table, seq_len, _PAGES[self.k_cache.dtype], self.q)
        return dict(seq_lens=seq_len.to(self.index), cache_loc=slots.to(self.index), page_table=self.page_table,
                    k_cache=self.k_cache if k_cache is None else k_cache,
                    v_cache=self.v_cache if v_cache is None else v_cache, query_length=self.q)

    def positions(self):
        """Each row's position (its own key's)."""
        return torch.tensor(self.lengths, device=self.seq_len.device) - 1

    def row_tables(self):
        """Each row's page-table row (its request's)."""
        return self.page_table.repeat_interleave(self.q, dim=0)


def _slots(table, seq_len, page, q=1):
    """Each row's cache slot of its token: request ``r``'s rows hold its last ``q`` tokens."""
    pos = (seq_len.long()[:, None] - q + torch.arange(q, device=table.device)).flatten()
    rows = torch.arange(len(seq_len), device=table.device).repeat_interleave(q)
    return (table[rows, pos // page].long() * page + pos % page).to(torch.int32)


def _make_batch(device, rank, lengths, seed, spare=0, kv=_runner.FP8, padded=True, index=torch.int32):
    """One-token requests of ``lengths`` keys (the new one included) in flipped pages with room for ``spare`` more
    tokens a request, and random caches of dtype ``kv`` (FP8 E4M3 or BF16). ``padded``: page-table rows of a multiple
    of 16 pages (else the op copies the tables to such a row stride); ``index``: the dtype of the lengths and slots
    that ``meta`` gives the op."""
    rows, page = len(lengths), _PAGES[kv]
    shared, shard = _generator(device, seed), _generator(device, seed + rank + 1)
    h = torch.randn((rows, _HIDDEN), device=device, generator=shared)
    max_pages = (max(lengths) + spare + page - 1) // page
    pages = torch.arange(rows * max_pages, device=device, dtype=torch.int32).flip(0).reshape(rows, max_pages)
    table = torch.empty((rows, -(-max_pages // 16) * 16 if padded else max_pages), device=device, dtype=torch.int32)
    table[:, :max_pages] = pages
    table[:, max_pages:] = pages[:, -1:]
    seq_len = torch.tensor(lengths, dtype=torch.int32, device=device)
    shape = (rows * max_pages * page, 2, 64)
    k, v = (torch.randn(shape, device=device, generator=shard).to(kv) for _ in range(2))
    a = _rms(h, 1e-5).bfloat16()
    return _Batch(h, a, tuple(lengths), seq_len, _slots(table, seq_len, page), table, k, v, index)


def _flatten_keys(batch):
    """Scale the cached keys by 1/32: a row's scores then spread by about 0.17, not 5.5, so every key holds a similar
    share of the softmax, and one chunk of keys read from a wrong ring slot moves z past ``_LONG_Z_COS``."""
    batch.k_cache.copy_((batch.k_cache.float() / 32).to(batch.k_cache.dtype))


def _mark_window_edges(batch):
    """Make adding or dropping a key at the window's edge visible: the key just past the window (stale) holds
    K = V = 448, the first key inside it V = +-32 (alternating)."""
    dtype, page, device = batch.k_cache.dtype, _PAGES[batch.k_cache.dtype], batch.k_cache.device
    expired = torch.full((64, ), 448.0, device=device).to(dtype).view(torch.uint8)
    edge = (32.0 * (torch.arange(64, device=device).remainder(2) * 2 - 1)).to(dtype).view(torch.uint8)
    k, v = batch.k_cache.view(torch.uint8), batch.v_cache.view(torch.uint8)
    for row, length in enumerate(batch.lengths):
        first = length - _WINDOW
        if first <= 0:
            continue
        positions = torch.tensor((first - 1, first), device=k.device)
        stale, inside = (batch.page_table[row, positions // page].long() * page + positions % page).tolist()
        k[stale] = expired
        v[stale] = expired
        v[inside] = edge


# --- A launch's stages against the reference --------------------------------------------------------------------------


def _snapshot(ws, step, layer_idx, full, rows, q=1, bf16=False):
    """The stage outputs that the launch of ``layer_idx`` at ``step`` (``rows`` rows of requests of ``q`` tokens) left
    in this rank's mailbox, and the regions that do not carry that launch's tag. Peer regions alternate their copy by
    layer parity. ``bf16``: a layer with BF16 experts."""
    p = layer.layer_plan(full, rows, bf16, layer.served_multi_req(full, rows, q), chain=q)
    tag = plan.launch_tag(step, layer_idx)
    scratch = ws.scratch
    at = torch.arange(rows, device=scratch.device)[:, None] * p.row_pairs
    stale = []

    def read(region, pairs, dtype, written=None):
        """``written``: the pairs that the launch writes (default: all of them)."""
        start = p.offset(region) + ((layer_idx & 1) * p.peer_copy(region) if p.is_peer(region) else 0)
        words = scratch[at + start + torch.arange(pairs, device=scratch.device)]
        fresh = ((words >> 32) & 0xFFFFFFFF) == tag
        if not bool((fresh if written is None else fresh[written]).all()):
            stale.append(region)
        return words.view(torch.int32)[..., 0::2].contiguous().view(dtype)

    route = read("route", 2 * _TOP_K, torch.int32)
    # The projection's FP32 partial sums [K half][q | k | v], 1280 values a half. The kernel's K and V projections
    # (values 1024 .. 1151 and 1152 .. 1279) are half 0 plus half 1 rounded to BF16: one FP32 add, then round to
    # nearest even, as it rounds them.
    qkv = read("qkvg", 2 * 1280, torch.float32).view(rows, 2, 1280)
    kv = (qkv[:, 0, 1024:] + qkv[:, 1, 1024:]).bfloat16()
    got = dict(
        z=read("z", 512, torch.bfloat16),  # this rank's 16 gated heads
        hp=read("hp", _OWNED, torch.float32),  # this rank's residual columns after attention
        pooled=read("cg", _POOLED // 2, torch.bfloat16),
        ids=route[:, :_TOP_K].long(),
        weights=route[:, _TOP_K:].contiguous().view(torch.float32),
        kv=tuple(x.reshape(rows, 2, 64) for x in kv.split(128, dim=-1)),
    )
    if bf16:
        # Each (row, pick)'s expert outputs in this rank's 512 output columns, at every width: source slot e // 32 of
        # ``rr`` holds expert e's (the launch writes no other slot).
        row_at, picks = torch.arange(rows, device=scratch.device)[:, None], torch.arange(_TOP_K, device=scratch.device)
        source = got["ids"].clamp(0, _EXPERTS - 1) // 32
        written = torch.zeros(rows, _WORLD, _TOP_K, 256, dtype=torch.bool, device=scratch.device)
        written[row_at, source, picks] = True
        parts = read("rr", _WORLD * _TOP_K * 256, torch.bfloat16, written.view(rows, -1))
        got["experts"] = parts.view(rows, _WORLD, _TOP_K, 512)[row_at, source, picks].float()
    elif not widths.partials_in_rz(rows, bf16):
        # One row's expert partials of this rank's 512 output columns, from every source rank and pick (wider
        # launches combine them in another region).
        parts = read("rr", _WORLD * _TOP_K * 256, torch.bfloat16).view(rows, _WORLD, _TOP_K, 512)
        experts = torch.zeros(rows, _TOP_K, 512, device=scratch.device)
        for part in parts.unbind(1):
            experts.add_(part)
        got["experts"] = experts.bfloat16().float()
    return got, stale


def _verify(ws, rank, cpu_group, layer_idx, full, batch, weights, h_out, a_out, before, *, step, exact, z_cos=0.998,
            final_norm=False):
    """The failures of the stages of the launch of ``layer_idx`` at mailbox step ``step``, each against the reference
    fed with the kernel's own input to it.
    ``exact``: the route ids in the reference's order and K with no step (the tie cell); ``z_cos``: z's cosine
    bound; ``final_norm``: a launch with the model's final norm (``pre_norm_bf16``), each value of ``a_out`` within one
    BF16 step of the final norm of the kernel's own ``h_out``."""
    rows = len(batch.lengths)
    slots = batch.slots.long()
    bf16 = "expert" in weights
    torch.cuda.synchronize()
    got, stale = _snapshot(ws, step, layer_idx, full, rows, batch.q, bf16)
    failures = [f"stale mailbox tags in {stale}"] if stale else []

    def close(name, actual, expected, bound):
        cos = _min_cos(actual, expected)
        if not cos >= bound:
            failures.append(f"{name} cosine {cos:.6f} < {bound}")

    ref_k, ref_v = (t.clone().view(batch.k_cache.dtype) for t in before)
    z = _attention(weights, batch.a, batch.lengths, slots, batch.row_tables(), ref_k, ref_v, full=full, window=_WINDOW)
    close("z", got["z"].view(rows, 16, 64), z.view(rows, 16, 64), z_cos)
    close("hp", got["hp"], _attention_residual(weights, got["z"], batch.h, rank=rank), 0.99995)
    usable = torch.tensor(int(bool(((got["ids"] >= 0) & (got["ids"] < _EXPERTS)).all())), dtype=torch.int32)
    dist.all_reduce(usable, op=dist.ReduceOp.MIN, group=cpu_group)
    if usable.item():
        h1 = torch.cat(_rank_gather(got["hp"]), dim=-1)
        failures += _route_failures(got["ids"], got["weights"], *_route_reference(weights, h1, rank=rank), exact=exact)
        close("pooled", got["pooled"], _pool_reference(weights, h1, rank=rank), 0.9999)
        experts = (_bf16_expert_reference if bf16 else _expert_reference)(weights, got["pooled"], got["ids"])
        if "experts" in got:
            close("experts", got["experts"], experts[..., rank * 512:(rank + 1) * 512], 0.999)
            experts = torch.cat(_rank_gather(got["experts"]), dim=-1)
        tail_h, tail_a = _ffn_tail(weights, h1, experts, got["weights"], final_norm)
        close("tail_h", h_out, tail_h, 0.999)
        close("tail_a", a_out, tail_a, 0.999)
    else:
        failures.append("a route id outside the 256 experts")
    if final_norm:
        # As in the final-norm test: the cosine bounds above cannot see the norm's scale.
        want = (_rms(h_out.bfloat16().float(), 1e-5) * weights["in_gain"]).bfloat16()
        steps = _steps(a_out.view(torch.int16), want.view(torch.int16))
        if int(steps.amax()) > 1:
            failures.append(f"final norm: {int((steps > 1).sum())} values more than one BF16 step from the reference")
    # The K / V rows come from the kernel's own projection, which is checked by itself (``_sum_failures``). The kernel
    # rounds the FP32 sum of its two K halves, and near a midpoint that sum and the exact one round to different sides.
    # The head norm can make such a flip two steps of k: where a step of x times inv is m steps of k (1 < m < 2), it
    # does so with probability m - 1. In d16-full-bf16 (rank 5, row 15, head 1, column 53) the kernel's projection was
    # 184 steps of 2**-17 and the exact one 185 (0.0094 steps from the midpoint); inv = 1.17119, so 184 inv = 215.499
    # rounds to 215 and 185 inv = 216.670 to 217. So the K rows are checked against the reference built from the
    # kernel's projection (within one step: its FP32 norm and RoPE), and the V rows exactly.
    for name, mine, (exact_projection, size) in zip("KV", got["kv"], _kv_projection(weights, batch.a)):
        failures += [f"{name} projection: {f}" for f in _sum_failures(mine, exact_projection, size)]
    positions = batch.positions()
    want_k, want_v = _cache_reference(*got["kv"], weights["cos_sin"], positions, full=full, dtype=batch.k_cache.dtype)
    failures += [
        f"K cache: {f}"
        for f in _compare_cache(batch.k_cache, want_k, before[0], slots, 0 if exact else 1, got["kv"][0])
    ]
    failures += [f"V cache: {f}" for f in _compare_cache(batch.v_cache, want_v, before[1], slots, 0)]
    return failures, got


def _replicated(named):
    """The failures of ``(name, bits)`` pairs that should be the same on every rank: those that differ from rank 0's."""
    failures = []
    for name, bits in named:
        if not torch.equal(bits, _rank_gather(bits)[0]):
            failures.append(f"{name} differs from rank 0's")
    return failures


def _run_case(ws, rank, cpu_group, full, batch, weights, packed, *, exact=False, replay=True, layer_idx=1, z_cos=0.998):
    """Prepare ``packed`` as the workspace's one layer, launch it eagerly and verify every stage; with ``replay``, also
    capture the launch, replay it, change the inputs in place, launch and replay again: each replay gives the bits of
    the eager launch before it. Every launch's whole rows and next attention input are the same bits on every rank.
    Returns the failures and the eager launch's mailbox snapshot."""
    rows = len(batch.lengths)
    ws.prepare({layer_idx: packed}, caches={layer_idx: (batch.k_cache, batch.v_cache)},
               max_pages=batch.page_table.shape[1], shapes=((rows, batch.q), ))
    h_out, a_out = torch.empty_like(batch.h), torch.empty_like(batch.a)
    before = tuple(t.view(torch.uint8).clone() for t in (batch.k_cache, batch.v_cache))
    slots = batch.slots.long()

    def call():
        ops.muse_decode_monokernel(batch.a, batch.h, packed, ws, layer_idx, positions=None, cos_sin=weights["cos_sin"],
                                   out=a_out, new_stream=h_out, **batch.meta())

    def bits():
        torch.cuda.synchronize()
        caches = (batch.k_cache.view(torch.uint8)[slots], batch.v_cache.view(torch.uint8)[slots])
        return [_bits(t) for t in (h_out, a_out, *caches)]

    def eager(label):
        _advance(cpu_group)
        call()
        # The layer is the step's only one, so the step ended with it.
        failures, got = _verify(ws, rank, cpu_group, layer_idx, full, batch, weights, h_out, a_out, before,
                                step=int(ws.step.item()) - 1, exact=exact, z_cos=z_cos)
        failures += _replicated((("h_out", _bits(h_out)), ("a_out", _bits(a_out))))
        return [f"{label}: {f}" for f in failures], got

    failures, got = eager("eager")
    if replay:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        for label in ("replay", "replay after the inputs changed"):
            if label != "replay":
                batch.h.mul_(0.75)
                batch.a.mul_(0.75)
                failures += eager("eager after the inputs changed")[0]
            want = bits()
            for t in (h_out, a_out):
                t.zero_()
            batch.k_cache.view(torch.uint8)[slots] = 0
            batch.v_cache.view(torch.uint8)[slots] = 0
            _advance(cpu_group)
            graph.replay()
            got_bits = bits()
            if not all(torch.equal(g, w) for g, w in zip(got_bits, want)):
                failures.append(f"{label}: other bits than the eager launch")
            failures += [f"{label}: {f}" for f in _replicated(zip(("h_out", "a_out"), got_bits[:2]))]
        del graph
    return failures, got


def _spilled_variants():
    """The layer variants this process compiled that use scratch memory."""
    out = []
    for kernel_cache, *_ in layer.tlx_muse_spark_layer_gfx950.device_caches.values():
        for kernel in kernel_cache.values():
            kernel._init_handles()
            if kernel.n_spills:
                out.append(f"a layer variant uses {4 * kernel.n_spills} bytes of scratch")
    return out


@dataclasses.dataclass(frozen=True)
class _Cell:
    """A stage cell: the layer kind, the rows' key counts and cache format, page-table rows of a multiple of 16 pages
    (``padded``), the dtype of the lengths and slots the op takes, and long keys (``_flatten_keys``, z's cosine bound
    ``_LONG_Z_COS``)."""
    full: bool
    lengths: tuple
    kv: torch.dtype = _runner.FP8
    padded: bool = True
    index: torch.dtype = torch.int32
    long: bool = False

    def __str__(self):
        kind, kv = "full" if self.full else "sliding", "fp8" if self.kv == _runner.FP8 else "bf16"
        label = f"d{len(self.lengths)}-{kind}-{kv}"
        if self.lengths != _LENGTHS[:len(self.lengths)]:
            label += f" of {'/'.join(map(str, self.lengths))} keys"
        if not self.padded:
            label += ", unpadded page table"
        if self.index != torch.int32:
            label += ", int64 lengths and slots"
        return label


# --- CPU: plans and protocol agreement -----------------------------------------------------------------


def test_plans_are_valid_and_validated():
    """Every plan of a launch shape in ``SHAPES`` (a width in ``WIDTHS``, or a verify shape; both layer kinds, MXFP4 or
    BF16 experts) runs on the 256-CTA grid on TP8, and its regions fit the mailbox that ``_runner.scratch_pairs`` sizes,
    the tail regions at one offset past every plan's other regions; a BF16 expert plan holds the final norm's parts, a
    pair for each out task of every row a launch may serve, as a tail region after cz (whose offset stays), and the out
    tasks run in one round. The plan checks reject broken plans."""
    assert layer.GRID == 256
    assert plan.LAYER_SLOTS == _runner.LAYER_SLOTS == mailbox.LAYER_SLOTS.value == 64
    assert _runner.WIDTHS == (1, 2, 4, 8, 16) and _runner.MAX_ROWS == 16
    assert _runner.SHAPES == {(rows, 1) for rows in _runner.WIDTHS} | {(8, 8), (16, 8)}
    assert _runner.WINDOW == 2047
    total = _runner.scratch_pairs()
    tail_at = layer.layer_plan(False, 1, False).tail_at
    for full, bf16 in ((False, False), (True, False), (False, True), (True, True)):
        for rows, q in sorted(_runner.SHAPES):
            p = layer.layer_plan(full, rows, bf16, layer.served_multi_req(full, rows, q), chain=q,
                                 kv_page=_PAGES[_runner.FP8])
            assert (p.grid, p.rows, p.world, p.chain) == (layer.GRID, rows, _WORLD, q)
            assert p.scratch_pairs <= total, (full, bf16, rows, q)
            for name, pairs in p.regions:
                end = p.offset(name) + (p.peer_copy(name) if p.is_peer(name) else 0) + pairs
                if not p.is_fixed(name):
                    end += (rows - 1) * p.row_pairs
                assert end <= p.scratch_pairs, (full, bf16, rows, q, name)
            assert p.tail and p.tail_at == tail_at >= p.fixed_pairs + rows * p.row_pairs, (full, bf16, rows, q)
            assert all(p.offset(name) >= tail_at for name in p.tail), (full, bf16, rows, q)
            out = next(stage for stage in p.stages if stage.name == "out")
            assert out.tasks == int(moe_tail.OUT_TASKS) * rows <= p.grid, (full, bf16, rows, q)
            assert p.tail == (("cz", "fnsum") if bf16 else
                              ("cz", )) and p.offset("cz") == tail_at, (full, bf16, rows, q)
            fnsum = _runner.MAX_ROWS * out.tasks // rows if bf16 else None  # a pair per out task of every row
            assert dict(p.regions).get("fnsum") == fnsum, (full, bf16, rows, q)
    base = layer.layer_plan(True, 4, False, layer.served_multi_req(True, 4))
    first = base.stages[0]
    broken = [
        dict(rows=0),
        dict(world=1),
        dict(stages=base.stages[::-1]),
        dict(stages=base.stages + (first, )),
        dict(stages=(dataclasses.replace(first, base=base.grid), ) + base.stages[1:]),
        dict(peers=base.peers + ("nope", )),
        dict(tail_at=0),
    ]
    for change in broken:
        with pytest.raises(ValueError):
            dataclasses.replace(base, **change)
    for rows in (0, 3, _runner.MAX_ROWS + 1):
        with pytest.raises(ValueError):
            layer.layer_plan(False, rows, False)
    for rows, q, kwargs in ((4, 8, {}), (24, 8, {}), (8, 4, {}), (8, 8, dict(kv_page=64)), (16, 8,
                                                                                            dict(multi_req=True))):
        with pytest.raises(ValueError, match="a verify launch takes"):
            layer.layer_plan(True, rows, False, chain=q, **kwargs)


class _CpuPeer:
    """Stands in for the HIP IPC mailboxes: the host-side checks never touch them."""

    def __init__(self, pairs, rank, group, device):
        self.scratch = torch.zeros(1, dtype=torch.int64)
        self.addresses = torch.zeros(_WORLD, dtype=torch.int64)

    def close(self):
        pass


def _host_weights():
    """One rank's ``muse_decode_monokernel_weights`` tensors on the CPU: zero dense slices and untouched stored
    experts (the CPU tests skip the expert exchange)."""
    bf16 = torch.bfloat16
    w = dict(qkvg=torch.zeros(2304, _HIDDEN, dtype=bf16), o=torch.zeros(_HIDDEN, _OWNED, dtype=bf16),
             pool=torch.zeros(_POOL_OWNED, _HIDDEN, dtype=bf16), post=torch.zeros(_OWNED, _POOLED, dtype=bf16),
             router=torch.zeros(_EXPERTS, _OWNED), router_bias=torch.zeros(_EXPERTS), cos_sin=torch.zeros(16, 64))
    gains = dict(alpha1=_OWNED, beta1=_OWNED, pre_gain=_OWNED, alpha2=_OWNED, pre_exp_gain=_POOLED,
                 pen_gain=_POOL_OWNED, post_gain=_HIDDEN, beta2=_HIDDEN, in_gain=_HIDDEN)
    for name, n in gains.items():
        w[name] = torch.ones(n)
    experts = dict(w13=(32, 8192, 2048), s13=(32, 8192, 128), w2=(32, 4096, 2048), s2=(32, 4096, 128))
    for name, shape in experts.items():
        w[name] = torch.empty(shape, dtype=torch.uint8)
    return w


def _digest_worker(rank, world, port):
    _init_cpu(rank, world, port)
    peer.PeerScratch = _CpuPeer
    _runner.build_experts = lambda *tensors, **kwargs: ()
    cpu, cpu_group = torch.device("cpu"), dist.new_group(backend="gloo")
    sliding = gfx950.prepare_weights(_host_weights(), None, False, cpu, group=None)
    full = dataclasses.replace(sliding, full=True)
    last = dataclasses.replace(full, bf16=True)  # a layer with BF16 experts, as the model's last one
    fp8 = tuple(torch.zeros(64, 2, 64, dtype=torch.uint8).view(torch.float8_e4m3fn) for _ in range(2))
    bf16 = tuple(torch.zeros(64, 2, 64, dtype=torch.bfloat16) for _ in range(2))
    ws = gfx950.Workspace(cpu, group=None, cpu_group=cpu_group, timeout_s=20.0)
    agreed = dict(layers={1: sliding, 2: full}, caches={1: fp8, 2: fp8}, max_pages=257, shapes=(1, 2, 4))
    # Identical inputs: every rank derives the same protocol.
    config = ws._prepare_config(**agreed)
    configs = [None] * world
    dist.all_gather_object(configs, config, group=cpu_group)
    assert all(c == configs[0] for c in configs)
    assert config["poll retry limit"] == _runner.retries_for(20.0) and config["sliding window"] == 2047
    assert config["mailbox protocol"][0] == 64
    assert gfx950._layer_indices(config) == (1, 2)  # as prepare reads the layer order from the agreed config
    # Launch shapes in any spelling: an int T is (T, 1), in any order. Verify shapes add their plans to the mailbox
    # protocol, and take FP8 caches in 16-token pages only.
    assert ws._prepare_config(**dict(agreed, shapes=((4, 1), 2, (1, 1), 4))) == config
    verify = ws._prepare_config(**dict(agreed, shapes=(1, 2, 4, (8, 8), (16, 8))))
    assert verify["launch shapes"] == ((1, 1), (2, 1), (4, 1), (8, 8), (16, 8))
    assert verify["mailbox protocol"] != config["mailbox protocol"]
    with pytest.raises(InvalidInput, match="verify shapes"):
        ws._prepare_config(**dict(agreed, caches={1: bf16, 2: bf16}, shapes=((8, 8), )))
    # One rank deviates: every rank raises, naming the rank and what differs, before any compile. (The mailbox
    # protocol digests the plans of every prepared width and kind of layer.)
    odd = 5
    for fields, change in (
        ("maximum page-table width", dict(max_pages=300)),
        ("launch shapes, mailbox protocol", dict(shapes=(1, 2))),
        ("launch shapes, mailbox protocol", dict(shapes=(1, 2, 4, (8, 8)))),
        ("KV format", dict(caches={1: bf16, 2: bf16})),
        ("layer order and kinds", dict(layers={1: sliding, 3: full}, caches={1: fp8, 3: fp8})),
        ("layer order and kinds, mailbox protocol", dict(layers={1: sliding, 2: last})),
    ):
        args = dict(agreed, **(change if rank == odd else {}))
        with pytest.raises(InvalidInput, match=f"TP rank {odd} differs from TP rank 0 in {fields}$"):
            ws.prepare(args.pop("layers"), **args)
    args = dict(agreed, layers={1: sliding, 2: last}, pre_norm_bf16=rank == odd)
    with pytest.raises(InvalidInput, match=f"TP rank {odd} differs from TP rank 0 in final norm in the last layer$"):
        ws.prepare(args.pop("layers"), **args)
    args = dict(agreed, shapes=(3, ) if rank == odd else (1, 2, 4))
    with pytest.raises(InvalidInput, match=f"preparation failed\nTP rank {odd}: unsupported gfx950 Muse decode shapes"):
        ws.prepare(args.pop("layers"), **args)
    args = dict(agreed, pre_norm_bf16=rank == odd)  # with an MXFP4 last layer
    with pytest.raises(InvalidInput, match=f"preparation failed\nTP rank {odd}: pre_norm_bf16 computes the final norm"):
        ws.prepare(args.pop("layers"), **args)
    # The poll retry limit (from timeout_s) is compiled into the kernel's waits: the ranks must agree on it too.
    ws = gfx950.Workspace(cpu, group=None, cpu_group=cpu_group, timeout_s=5.0 if rank == odd else 20.0)
    args = dict(agreed)
    with pytest.raises(InvalidInput, match=f"TP rank {odd} differs from TP rank 0 in poll retry limit$"):
        ws.prepare(args.pop("layers"), **args)
    dist.destroy_process_group(cpu_group)
    dist.destroy_process_group()


def test_protocol_digests_must_agree():
    """Eight Gloo ranks on the CPU: identical inputs give one launch protocol (layer order and kinds, MXFP4 or BF16
    experts included, launch shapes, KV format, page-table width, window, poll retry limit, kernel source, mailbox
    plans, the final norm in the last layer); one rank that deviates in any of them, or whose inputs ``prepare``
    rejects, makes every rank raise ``InvalidInput`` naming it, before anything compiles."""
    _spawn(_digest_worker, _WORLD, timeout_s=300)


# --- CPU: verify steps (query_length = 8) -----------------------------------------------------------------------------

# Verify cells: each request's cached keys before its 8 rows (``seq_lens`` = cached + 8). At 2043 the window edge falls
# inside the rows: rows 0-3 attend key 0, rows 4-7 start past it. Full layers split a request's keys 128 ways alone and
# 64 ways with two requests; 40000 keys take many steps a split, 17 almost none.
_VERIFY_CACHED = ((3000, ), (40000, ), (2043, ), (3000, 40000), (8184, 8184), (40000, 17), (2043, 3004))
# Of those, only a request of 40000 keys takes 3 or more of aog_stage's 64-key steps a split on a full layer (5 alone,
# 10 with another request), so only it reuses the 2-slot ring: a full layer's cells with such a request run on
# flattened keys (_flatten_keys) with z within _LONG_Z_COS, as test_stages_match_an_unfused_reference's long cells do.
_VERIFY_LONG = 40000


def test_query_length_is_validated():
    """``query_length`` is a positive host int: a device tensor, a bool, 0 and a float are rejected before the launch
    looks at anything else. The gfx950 catalog entry takes 1 at every decode width and 8 at T = 8 and 16 only; sm100's
    takes 1 only."""
    from triton.tlx.ops._catalog import CATALOG, check_inputs

    x = torch.zeros(8, _HIDDEN, dtype=torch.bfloat16)
    meta = dict.fromkeys(("positions", "seq_lens", "cache_loc", "page_table", "k_cache", "v_cache", "cos_sin"))
    for bad in (torch.tensor(8, device="meta"), True, 0, 8.0):
        with pytest.raises(InvalidInput, match="query_length"):
            ops.muse_decode_monokernel(x, None, None, None, 1, query_length=bad, **meta)
    specs = {spec.arch: spec for spec in CATALOG if spec.op == "muse_decode_monokernel"}
    dims = dict(dtype=torch.bfloat16, H=_HIDDEN)
    for T, Q in [(T, 1) for T in _runner.WIDTHS] + [(T, widths.VERIFY_Q) for T in widths.VERIFY_WIDTHS]:
        check_inputs(specs["gfx950"], T=T, Q=Q, world=_WORLD, **dims)
    for T, Q in ((8, 3), (8, 4), (4, 8), (12, 8), (24, 8), (8, 16), (3, 1)):
        with pytest.raises(InvalidInput, match="does not support"):
            check_inputs(specs["gfx950"], T=T, Q=Q, world=_WORLD, **dims)
    check_inputs(specs["sm100"], T=8, Q=1, world=4, **dims)
    with pytest.raises(InvalidInput, match="does not support"):
        check_inputs(specs["sm100"], T=8, Q=8, world=4, **dims)


def test_verify_shapes_are_normalized():
    """``prepare``'s launch shapes: an int ``T`` is the decode width ``(T, 1)``, and ints and pairs in any order give
    one sorted tuple. An unsupported shape, or an entry that is not one, raises ``InvalidInput``."""
    assert gfx950._launch_shapes((8, (8, 1))) == ((8, 1), )
    mixed = gfx950._launch_shapes(((16, 8), 1, [8, 8], 16))
    assert mixed == gfx950._launch_shapes((16, (8, 8), (16, 8), (1, 1))) == ((1, 1), (8, 8), (16, 1), (16, 8))
    for bad in ((8, 4), (24, 8), (4, 8), (8, 16), (3, 1), 3, (8, True), (True, 1), (8, ), (8, 8, 1), "8", None):
        with pytest.raises(InvalidInput, match="unsupported gfx950 Muse decode shapes"):
            gfx950._launch_shapes((bad, ))


def _prepared_shapes_worker(rank, world, port):
    _init_cpu(rank, world, port)
    peer.PeerScratch = _CpuPeer
    _runner.build_experts = lambda *tensors, **kwargs: ()
    torch.cuda.device = contextlib.nullcontext  # prepare's device context, on the CPU
    cpu, cpu_group = torch.device("cpu"), dist.new_group(backend="gloo")
    full = gfx950.prepare_weights(_host_weights(), None, True, cpu, group=None)
    layers = {1: dataclasses.replace(full, full=False), 2: full}
    caches = tuple(torch.zeros(64, 2, 64, dtype=torch.uint8).view(torch.float8_e4m3fn) for _ in range(2))

    def workspace(shapes=None):
        """A workspace prepared for ``shapes`` (``None``: not prepared), without prepare's compiles and mailbox
        binding, that records the ``(layer, rows, q)`` of its launches in ``ws.launched``."""
        ws = gfx950.Workspace(cpu, group=None, cpu_group=cpu_group, timeout_s=20.0)
        ws.launched = []

        def record(layer, stream, x, **kwargs):
            ws.launched.append((layer, kwargs["rows"], kwargs["query_length"]))
            return kwargs["out"], kwargs["attn_out"]

        ws.precompile, ws.bind, ws.launch = (lambda rows, q=1: None), (lambda **kwargs: None), record
        if shapes is not None:
            ws.prepare(layers, caches={i: caches for i in layers}, max_pages=1, shapes=shapes)
        return ws

    def call(ws, layer, rows, q):
        """Launch ``layer`` on ``rows`` rows of ``q``-token requests."""
        x, stream = torch.zeros(rows, _HIDDEN, dtype=torch.bfloat16), torch.zeros(rows, _HIDDEN)
        lengths, pages = torch.full((rows, ), 64, dtype=torch.int32), torch.zeros(rows, 16, dtype=torch.int32)
        meta = dict(seq=lengths, loc=torch.arange(rows), pt=pages, cos_sin=torch.zeros(16, 64), k_cache=caches[0],
                    v_cache=caches[1])
        gfx950.launch(x, stream, torch.empty_like(x), torch.empty_like(stream), meta, layers[layer], ws, layer,
                      keep_residual_cols=False, query_length=q)

    def rejects(ws, layer, prepared, *shapes):
        """Each ``(rows, q)`` in ``shapes`` raises at ``layer``, naming the workspace's ``prepared`` launch shapes."""
        for rows, q in shapes:
            message = (f"gfx950 Muse decode launch shape ({rows}, {q}) is not one of the workspace's prepared launch "
                       f"shapes {prepared}")
            with pytest.raises(InvalidInput, match=f"^{re.escape(message)}$"):
                call(ws, layer, rows, q)

    # Each rejection below happens at the step's first layer, or after it, before the workspace launches or moves its
    # layer cursor. Prepared for one verify request of 8 tokens: a step of two requests (16 rows) raises.
    verify = workspace(shapes=((8, 8), ))
    rejects(verify, 1, [(8, 8)], (16, 8))
    assert verify._next_layer == 0 and verify.launched == []
    call(verify, 1, 8, 8)
    rejects(verify, 2, [(8, 8)], (16, 8))
    assert verify._next_layer == 1 and verify.launched == [(1, 8, 8)]
    call(verify, 2, 8, 8)
    assert verify._next_layer == 0
    # Prepared for decode steps of 8 rows: a verify launch of 8 rows raises, and so does a decode width it did not
    # prepare.
    decode = workspace(shapes=(8, ))
    rejects(decode, 1, [(8, 1)], (8, 8), (1, 1), (16, 1))
    assert decode._next_layer == 0 and decode.launched == []
    call(decode, 1, 8, 1)
    rejects(decode, 2, [(8, 1)], (8, 8), (1, 1), (16, 1))
    assert decode._next_layer == 1 and decode.launched == [(1, 8, 1)]
    call(decode, 2, 8, 1)
    assert decode._next_layer == 0
    # Prepared for (1, 1) and (8, 8): (8, 1) raises, though its rows and its q each appear in a prepared shape.
    pair = workspace(shapes=(1, (8, 8)))
    rejects(pair, 1, [(1, 1), (8, 8)], (8, 1))
    assert pair._next_layer == 0 and pair.launched == []
    # Prepared for (8, 1) and (8, 8): both launch.
    both = workspace(shapes=(8, (8, 8)))
    for q in (8, 1):
        call(both, 1, 8, q)
        call(both, 2, 8, q)
    assert both._next_layer == 0 and both.launched == [(1, 8, 8), (2, 8, 8), (1, 8, 1), (2, 8, 1)]
    # Not prepared: a launch of a supported shape runs as before.
    eager = workspace()
    call(eager, 2, 8, 8)
    assert eager.launched == [(2, 8, 8)]
    dist.destroy_process_group(cpu_group)
    dist.destroy_process_group()


def test_prepared_workspace_takes_only_its_launch_shapes():
    """Eight Gloo ranks on the CPU, ``prepare``'s compiles and mailbox binding stubbed out. A prepared workspace
    launches only the ``(rows, q)`` launch shapes it was prepared with. Any other supported shape raises
    ``InvalidInput`` naming the prepared shapes, before it launches and without moving the layer cursor: a verify
    step of another request count, a verify step on a workspace prepared for decode, a decode width it did not
    prepare, and a shape whose rows and q each appear in a different prepared shape. A workspace prepared for
    ``(8, 1)`` and ``(8, 8)`` launches both; an unprepared workspace launches a supported shape as before."""
    _spawn(_prepared_shapes_worker, _WORLD, timeout_s=300)


def test_verify_row_lengths():
    """A verify launch's row lengths (``_runner.row_lengths``, device ops only): row ``t`` of a request of ``n`` cached
    keys counts ``n + 1 + t`` keys, its own included. At 2043 cached keys, rows 0-3 attend key 0 and rows 4-7 start
    past it (the 2047-key window)."""
    q = widths.VERIFY_Q
    for cached in _VERIFY_CACHED:
        got = _runner.row_lengths(torch.tensor([n + q for n in cached], dtype=torch.int32), q * len(cached), q)
        assert got.dtype == torch.int32 and got.data_ptr() % 16 == 0
        assert got.tolist() == [n + 1 + t for n in cached for t in range(q)], cached
    first_key = _runner.row_lengths(torch.tensor([2043 + q]), q, q) - _WINDOW
    assert first_key.clamp(min=0).tolist() == [0, 0, 0, 0, 1, 2, 3, 4]
    # Decode rows (q = 1) are each a request: their lengths as given.
    assert _runner.row_lengths(torch.tensor(_LENGTHS), len(_LENGTHS)).tolist() == list(_LENGTHS)


def test_verify_plans_are_valid():
    """The verify plans (q = 8) of both kinds at T = 8 and 16: a full layer's attention on CTAs 128..255 beside one
    128-task gate stage at the qkvg stage's base; a sliding launch takes the step's own tokens as a separate part, 2
    tasks a request (CTAs 160..161 at 1x8, 226..229 at 2x8), and a 1x8 launch's code warm runs 56 tasks from CTA 200.
    Every verify plan differs from the decode plan of its width. (The region and tail checks of every launch shape are
    in ``test_plans_are_valid_and_validated``.)"""
    q = widths.VERIFY_Q
    assert widths.VERIFY_WIDTHS == (8, 16)
    for full in (False, True):
        for rows in widths.VERIFY_WIDTHS:
            p = layer.layer_plan(full, rows, False, layer.served_multi_req(full, rows, q), chain=q,
                                 kv_page=_PAGES[_runner.FP8])
            stages = {s.name: (s.tasks, s.base) for s in p.stages}
            if full:
                assert stages["attn"] == (128, 128), rows
                assert stages["gate"] == (128, stages["qkvg"][1]) and "gate2" not in stages, rows
            elif rows == 8:
                assert stages["own8"] == (2, 160) and stages["code"] == (56, 200)
            else:
                assert stages["own8"] == (4, 226)
            assert p.key != layer.layer_plan(full, rows, False, layer.served_multi_req(full, rows)).key


# The vectors that every rank needs whole: each rank passes its own slice, and the packed weights hold all of them.
_GATHERED = (("alpha1", _OWNED), ("beta1", _OWNED), ("pre_gain", _OWNED), ("pen_gain", _POOL_OWNED))


def _gains_worker(rank, world, port):
    _init_cpu(rank, world, port)
    _runner.build_experts = lambda *tensors, **kwargs: ()
    w = _host_weights()
    for i, (name, n) in enumerate(_GATHERED):
        # Each value is its global column (rank r owns columns r n ..), offset per vector.
        w[name] = (rank * n + torch.arange(n) + 100000 * i).float()
    packed = gfx950.prepare_weights(w, None, False, torch.device("cpu"), group=None).packed
    for i, (name, n) in enumerate(_GATHERED):
        assert torch.equal(getattr(packed, name), torch.arange(world * n).float() + 100000 * i), name
    dist.destroy_process_group()


def test_owned_gains_gather_in_rank_order():
    """``alpha1``, ``beta1``, ``pre_gain`` (1024 columns a rank) and ``pen_gain`` (512) on eight Gloo ranks: the
    packed weights hold every rank's slice in rank order, as the launches that form the MoE input from whole residual
    rows and the row owners' combines read them."""
    _spawn(_gains_worker, _WORLD, timeout_s=300)


def test_bf16_slices_match_whole_expert_rows():
    """``bf16_experts.column_slices`` on eight threads that exchange in process, at reduced sizes (2 experts a rank,
    256 intermediate values, K 64): each rank's slices are its rows of the BF16 tiles of every rank's whole experts, in
    expert order, bit for bit."""
    world, local, inter, k = _WORLD, 2, 256, 64
    g = torch.Generator().manual_seed(_SEED)
    experts = [(torch.randn(local, 2 * inter, k, generator=g).bfloat16(), torch.randn(local, inter, k,
                                                                                      generator=g).bfloat16())
               for _ in range(world)]
    mail, barrier = {}, threading.Barrier(world, timeout=60)
    results, errors = [None] * world, []

    def run(rank):
        calls = iter(range(2 * world))

        def exchange(recv, send, dest, src):
            # Every rank makes the same calls: call n's sends are all posted before any rank takes its receive.
            call = next(calls)
            mail[rank, dest, call] = send.clone()
            barrier.wait()
            recv.copy_(mail.pop((src, rank, call)))

        try:
            results[rank] = bf16_experts.column_slices(*experts[rank], rank=rank, world=world, exchange=exchange)
        except Exception as exc:
            errors.append(f"rank {rank}: {exc!r}")
            barrier.abort()  # the other ranks stop waiting

    threads = [threading.Thread(target=run, args=(rank, )) for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    whole13, whole2 = (torch.cat([pair[i] for pair in experts]) for i in (0, 1))  # every expert, in expert order
    s13, s2 = inter // world, whole2.shape[1] // world
    for rank, (w13, w2) in enumerate(results):
        # Per expert: the tiles of its gate rows s13 rank .., then of its up rows inter + s13 rank ..
        want13 = torch.cat(
            [bf16_tiles(e[j * inter + rank * s13:j * inter + (rank + 1) * s13]) for e in whole13 for j in (0, 1)])
        want2 = torch.cat([bf16_tiles(e[rank * s2:(rank + 1) * s2]) for e in whole2])
        assert torch.equal(w13.view(torch.int16), want13.view(torch.int16)), rank
        assert torch.equal(w2.view(torch.int16), want2.view(torch.int16)), rank


def _bf16_weights_worker(rank, world, port):
    _init_cpu(rank, world, port)
    _runner.build_experts = lambda *tensors, **kwargs: ()
    built = []
    bf16_experts.build = lambda w13, w2, **kwargs: built.append((w13, w2, kwargs)) or ()
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    host = _host_weights()
    mxfp4 = {name: host.pop(name) for name in ("w13", "s13", "w2", "s2")}
    # A rank's 32 BF16 experts, never written (the packing is stubbed out).
    w13, w2 = torch.empty(32, 8192, 4096, dtype=bf16), torch.empty(32, 4096, 4096, dtype=bf16)
    expects = "tlx.ops.muse_decode_monokernel_weights expects {} ".format
    for change, message in (
        (dict(w13=torch.empty(32, 8192, 2048, dtype=bf16)), expects("w13")),  # the MXFP4 codes' shape
        (dict(w2=mxfp4["w2"]), expects("w2")),  # BF16 w13 with MXFP4 w2 codes
        (dict(s13=mxfp4["s13"]), "takes no s13 with BF16 experts"),
        (dict(s2=mxfp4["s2"]), "takes no s2 with BF16 experts"),
        (dict(w2=torch.empty(32, 4096, 4096, dtype=torch.float16)), expects("w2")),
        (dict(w13=torch.empty(32, 8192, 4096, dtype=bf16, device="meta")), expects("w13")),
    ):
        with pytest.raises(InvalidInput, match=message):
            gfx950.prepare_weights({**host, "w13": w13, "w2": w2, **change}, None, False, cpu, group=None)
    # MXFP4 w13 codes with BF16 w2: the MXFP4 form, whose w2 holds codes.
    with pytest.raises(InvalidInput, match=expects("w2")):
        gfx950.prepare_weights({**host, **mxfp4, "w2": w2}, None, False, cpu, group=None)
    assert not built
    packed = gfx950.prepare_weights(dict(host, w13=w13, w2=w2), None, True, cpu, group=None)
    assert packed.bf16 and packed.full
    ((got13, got2, kwargs), ) = built
    assert got13 is w13 and got2 is w2 and kwargs == dict(world=_WORLD, group=None)
    assert not gfx950.prepare_weights(dict(host, **mxfp4), None, False, cpu, group=None).bf16
    dist.destroy_process_group()


def test_bf16_weights_are_validated():
    """Eight Gloo ranks on the CPU (the TP8 group check comes first): BF16 ``w13`` selects BF16 experts, whose stored
    tensors must be BF16 ``w13 [32, 8192, 4096]`` and ``w2 [32, 4096, 4096]`` on the device, without scales. A wrong
    shape, dtype or device and a mix of the two forms raise ``InvalidInput`` naming the tensor; valid BF16 experts go
    to ``bf16_experts.build`` on the TP8 group."""
    _spawn(_bf16_weights_worker, _WORLD, timeout_s=300)


def _agree_worker(rank, world, port):
    _init_cpu(rank, world, port)
    built = []  # the packing calls (stubbed out), by kind of experts
    _runner.build_experts = lambda *tensors, **kwargs: built.append("MXFP4") or ()
    bf16_experts.build = lambda w13, w2, **kwargs: built.append("BF16") or ()
    cpu, bf16 = torch.device("cpu"), torch.bfloat16
    host = _host_weights()
    mxfp4 = {name: host.pop(name) for name in ("w13", "s13", "w2", "s2")}
    # BF16 experts (never written) on rank 3, MXFP4 experts on the others.
    experts = (dict(w13=torch.empty(32, 8192, 4096, dtype=bf16), w2=torch.empty(32, 4096, 4096, dtype=bf16))
               if rank == 3 else mxfp4)
    mixed = (r"expects the same kind of experts on every TP rank, got BF16 on TP ranks \[3\] and MXFP4 on TP ranks "
             r"\[0, 1, 2, 4, 5, 6, 7\]$")
    with pytest.raises(InvalidInput, match=mixed):
        gfx950.prepare_weights({**host, **experts}, None, False, cpu, group=None)
    # A w13 of the wrong shape (31 experts) on rank 5.
    w13 = torch.empty(31, 8192, 2048, dtype=torch.uint8) if rank == 5 else mxfp4["w13"]
    message = "tlx.ops.muse_decode_monokernel_weights expects w13 " if rank == 5 else r"weights of TP ranks \[5\]$"
    with pytest.raises(InvalidInput, match=message):
        gfx950.prepare_weights({**host, **mxfp4, "w13": w13}, None, False, cpu, group=None)
    assert not built
    # Every rank made the same collectives in both: a valid call after them still packs on every rank.
    assert not gfx950.prepare_weights({**host, **mxfp4}, None, False, cpu, group=None).bf16
    assert built == ["MXFP4"]
    dist.destroy_process_group()


def test_ranks_agree_on_the_experts_before_packing():
    """Eight Gloo ranks on the CPU: before the packing collectives, the ranks agree in one collective on whether any
    rank's inputs are invalid and on the kind of experts (BF16 and MXFP4 experts pack in different exchanges), so that
    all ranks raise ``InvalidInput`` or none does. BF16 experts on rank 3 among MXFP4 experts raise on every rank,
    naming the ranks of each kind; a ``w13`` of the wrong shape on rank 5 raises its own error there and one naming
    TP rank 5 on the others. Neither packs, and a valid call after them packs on every rank."""
    _spawn(_agree_worker, _WORLD, timeout_s=300)


def _pre_norm_worker(rank, world, port):
    _init_cpu(rank, world, port)
    peer.PeerScratch = _CpuPeer
    _runner.build_experts = lambda *tensors, **kwargs: ()
    torch.cuda.device = contextlib.nullcontext  # prepare's device context, on the CPU
    cpu, cpu_group = torch.device("cpu"), dist.new_group(backend="gloo")
    mxfp4 = gfx950.prepare_weights(_host_weights(), None, True, cpu, group=None)
    sliding = dataclasses.replace(mxfp4, full=False)
    first, last = (dataclasses.replace(mxfp4, full=full, bf16=True) for full in (False, True))
    caches = tuple(torch.zeros(64, 2, 64, dtype=torch.uint8).view(torch.float8_e4m3fn) for _ in range(2))
    ws = gfx950.Workspace(cpu, group=None, cpu_group=cpu_group, timeout_s=20.0)
    # prepare without its compiles and mailbox binding, and launches recorded.
    compiled, launched = [], []
    ws.precompile, ws.bind = (lambda rows, q=1: compiled.append(rows)), lambda **kwargs: None

    def record(layer, stream, x, **kwargs):
        launched.append((layer, kwargs["final_norm"]))
        return kwargs["out"], kwargs["attn_out"]

    ws.launch = record

    def prepare(layers, pre_norm):
        ws.prepare(layers, caches={i: caches for i in layers}, max_pages=1, shapes=(1, ), pre_norm_bf16=pre_norm)
        assert compiled == [1]
        compiled.clear()

    # The last prepared layer must hold BF16 experts.
    with pytest.raises(InvalidInput, match="TP rank 0: pre_norm_bf16 computes the final norm in the last prepared"):
        prepare({0: first, 1: mxfp4}, True)
    assert not compiled
    x, stream = torch.zeros(1, _HIDDEN, dtype=torch.bfloat16), torch.zeros(1, _HIDDEN)
    one = torch.ones(1, dtype=torch.int32)
    meta = dict(seq=one, loc=one - 1, pt=one[None] - 1, cos_sin=torch.zeros(16, 64), k_cache=caches[0],
                v_cache=caches[1])

    def call(layer, *, keep=False, pre_norm=False, workspace=ws, weights=None):
        weights = workspace._op_weights[layer] if weights is None else weights
        gfx950.launch(x, stream, torch.empty_like(x), None if keep else torch.empty_like(stream), meta, weights,
                      workspace, layer, keep_residual_cols=keep, pre_norm_bf16=pre_norm)

    wrong = ("pre_norm_bf16 takes whole residual rows on the last layer of a gfx950 Muse decode workspace prepared "
             "with pre_norm_bf16=True")
    missing = "the last layer of a gfx950 Muse decode workspace prepared with pre_norm_bf16=True takes pre_norm_bf16"
    columns = "the last gfx950 Muse decode layer must return whole residual rows"
    # Prepared with the final norm in layer 61.
    prepare({0: first, 1: mxfp4, 61: last}, True)
    assert ws._layer_order == (0, 1, 61) and ws.final_norm_layer == 61 and not ws._prepare_failed
    call(0, keep=True)
    for kwargs in (dict(keep=True), {}):  # the residual's columns; whole rows on a layer before the last
        with pytest.raises(InvalidInput, match=wrong):
            call(1, pre_norm=True, **kwargs)
    call(1, keep=True)
    with pytest.raises(InvalidInput, match=missing):
        call(61)
    with pytest.raises(InvalidInput, match=columns):  # the residual's columns on the last layer
        call(61, keep=True, pre_norm=True)
    call(61, pre_norm=True)
    # Prepared without it.
    prepare({0: first, 1: mxfp4, 61: last}, False)
    assert ws._layer_order == (0, 1, 61) and ws.final_norm_layer is None and not ws._prepare_failed
    call(0, keep=True)
    call(1, keep=True)
    with pytest.raises(InvalidInput, match=wrong):
        call(61, pre_norm=True)
    call(61)
    # MXFP4 layers only, without it.
    prepare({1: sliding, 2: mxfp4}, False)
    assert ws._layer_order == (1, 2) and ws.final_norm_layer is None and not ws._prepare_failed
    call(1, keep=True)
    with pytest.raises(InvalidInput, match=wrong):
        call(2, pre_norm=True)
    call(2)
    # Not prepared: a single launch.
    fresh = gfx950.Workspace(cpu, group=None, cpu_group=cpu_group, timeout_s=20.0)
    with pytest.raises(InvalidInput, match=wrong):
        call(61, pre_norm=True, workspace=fresh, weights=last)
    assert launched == [(0, False), (1, False), (61, True), (0, False), (1, False), (61, False), (1, False), (2, False)]
    dist.destroy_process_group(cpu_group)
    dist.destroy_process_group()


def test_pre_norm_bf16_needs_whole_rows_and_the_last_layer():
    """Eight Gloo ranks on the CPU. ``prepare`` runs to completion, its compiles, mailbox binding and device context
    stubbed out, for layers 0, 1 and 61 (BF16, MXFP4 and BF16 experts) with and without ``pre_norm_bf16`` and for
    MXFP4 layers alone without it: it leaves the layer order, the final-norm layer and a workspace that launches. The
    op's launch checks on the state it leaves: ``pre_norm_bf16`` raises ``InvalidInput`` with the residual's columns,
    on a layer before the last, on a workspace prepared without it and on an unprepared one; on a workspace prepared
    with it, the last layer needs it and whole rows. ``prepare`` with it raises when the last prepared layer holds
    MXFP4 experts."""
    _spawn(_pre_norm_worker, _WORLD, timeout_s=300)


def test_pre_norm_bf16_is_a_catalog_capability(monkeypatch):
    """Of the op's catalog entries only gfx950's declares ``supports_pre_norm_bf16``. An entry without it rejects
    ``pre_norm_bf16=True`` with ``UnsupportedOp`` before it launches anything (CPU only)."""
    specs = {spec.arch: spec for spec in CATALOG if spec.op == "muse_decode_monokernel"}
    assert {arch for arch, spec in specs.items() if spec.supports_pre_norm_bf16} == {"gfx950"}
    without = dataclasses.replace(specs["gfx950"], supports_pre_norm_bf16=False)
    monkeypatch.setattr(ops, "_muse_decode_monokernel_impl", lambda device:
                        ((lambda *args, **kwargs: pytest.fail("launched")), without))
    x = torch.zeros(1, _HIDDEN, dtype=torch.bfloat16)
    unused = dict.fromkeys(("seq_lens", "cache_loc", "page_table", "k_cache", "v_cache", "cos_sin"))
    with pytest.raises(UnsupportedOp, match="does not support pre_norm_bf16 on gfx950"):
        ops.muse_decode_monokernel(x, x.float(), None, SimpleNamespace(world=_WORLD), 61, positions=None,
                                   pre_norm_bf16=True, **unused)


# --- One GPU: mailbox stores -----------------------------------------------------------------------------------------

# Each thread holds both elements, and all lanes and warps replicate them.
_MASKED_MAILBOX_LAYOUT = tl.constexpr(linear_layout([[1]], [[0]] * 6, [[0]] * 3, [2]))


@triton.jit
def _masked_mailbox_store(out):
    index = tl.arange(0, 2)
    tag = tl.full((), 13, tl.int32)
    mailbox._put_pinned(out + index, index + 7, tag, index == 1, "sys", _MASKED_MAILBOX_LAYOUT)


@requires_gfx950
def test_packed_mailbox_store_masks_each_element():
    out = torch.full((2, ), -1, dtype=torch.int64, device="cuda:0")
    with torch.cuda.device(out.device):
        _masked_mailbox_store[(1, )](out, num_warps=8)
    assert out.tolist() == [-1, (13 << 32) | 8]


# Each thread holds all 16 words, in runs of 4 along the only dimension, and all lanes and warps replicate them.
_RUN_LAYOUT = tl.constexpr(linear_layout([[1], [2], [4], [8]], [[0]] * 6, [[0]] * 3, [16]))


@triton.jit
def _run_store(out, MASKED: tl.constexpr, RUN4: tl.constexpr):
    index = tl.arange(0, 16)
    if MASKED:
        # One mask value a run of 4: runs 0 and 2 store.
        mailbox._zs_store_pinned(out + index, index + 100, (index // 4) % 2 == 0, _RUN_LAYOUT, RUN4=RUN4, UNIFORM=RUN4)
    else:
        mailbox._zs_store_pinned(out + index, index + 100, None, _RUN_LAYOUT, RUN4=RUN4)


@requires_gfx950
@pytest.mark.parametrize("run4", [False, True])
def test_run_store_masks_whole_runs(run4):
    """The word store with a mask that is uniform across each run of 4 (``UNIFORM``): one 16-byte store a run, under
    the run's mask, gives the words of the store of one word at a time."""
    runs = [100 + i if (i // 4) % 2 == 0 else -1 for i in range(16)]
    for masked, want in ((True, runs), (False, list(range(100, 116)))):
        out = torch.full((16, ), -1, dtype=torch.int32, device="cuda:0")
        with torch.cuda.device(out.device):
            _run_store[(1, )](out, MASKED=masked, RUN4=run4, num_warps=8)
        assert out.tolist() == want, masked


# Each thread holds all 8 words, and all lanes and warps replicate them.
_WORD_LAYOUT = tl.constexpr(linear_layout([[1], [2], [4]], [[0]] * 6, [[0]] * 3, [8]))
# Zero, all ones (a BF16 NaN pair), SENT_NAN and other NaN, infinity and -0 pairs, and the complements of 1 and -2.
_ZS_WORDS = (0, 1, -1, mailbox.SENT_NAN.value, 0x7FC07FC0, -2, 0x7F807F80, 0x80008000 - (1 << 32))


@triton.jit
def _zs_encode(out, words):
    index = tl.arange(0, 8)
    mailbox._zs_store_pinned(out + index, mailbox.zs_enc(tl.load(words + index)), None, _WORD_LAYOUT)


@triton.jit
def _zs_decode(out, encoded):
    index = tl.arange(0, 8)
    mailbox._zs_store_pinned(out + index, mailbox._zs_poll_pinned(encoded + index, _WORD_LAYOUT), None, _WORD_LAYOUT)


@requires_gfx950
def test_zero_sentinel_words_round_trip():
    """``zs_enc`` never gives 0, the word of a mailbox not yet written: all ones (a BF16 NaN pair) becomes
    ``~SENT_NAN``, every other word its complement. The poll gives back each word, and ``SENT_NAN`` for all ones."""
    sent = mailbox.SENT_NAN.value
    words = torch.tensor(_ZS_WORDS, dtype=torch.int32, device="cuda:0")
    encoded, decoded = torch.zeros_like(words), torch.zeros_like(words)
    with torch.cuda.device(words.device):
        _zs_encode[(1, )](encoded, words, num_warps=8)
        # A 0 would make the poll spin until its trap: check the words before polling them.
        assert 0 not in encoded.tolist()
        assert encoded.tolist() == [~(sent if w == -1 else w) for w in _ZS_WORDS]
        _zs_decode[(1, )](decoded, encoded, num_warps=8)
    assert decoded.tolist() == [sent if w == -1 else w for w in _ZS_WORDS]


@requires_gfx950
def test_bf16_variants_compile():
    """Compile only, one GPU, rank 0: the one-row launches of a layer like the model's first (sliding, BF16 experts)
    and of one like its last (full, BF16 experts, with the final norm), as the runner compiles them before the slices
    exist: on a w13 stand-in of their 2 GiB (a storage over 2 GiB - 1 bytes changes the compile key on AMD). Two
    kernels, neither of which uses scratch."""
    device = torch.device("cuda", 0)
    tiles = ("qkvg", "o", "pool", "post")  # BF16 tiles; the other dense operands are FP32
    with torch.cuda.device(device):
        dense = (field.name for field in dataclasses.fields(packing.LayerWeights) if field.name != "experts")
        weights = packing.LayerWeights(
            experts=None, **{
                name: torch.zeros(1, dtype=torch.bfloat16 if name in tiles else torch.float32, device=device)
                for name in dense
            })
        mailboxes = SimpleNamespace(scratch=torch.zeros(_runner.scratch_pairs(), dtype=torch.int64, device=device),
                                    addresses=torch.zeros(_WORLD, dtype=torch.int64, device=device))
        runner = _runner.Runner(rank=0, device=device, peer=mailboxes)
        runner.add_layer(0, weights, full=False, bf16=True)
        runner.add_layer(61, weights, full=True, bf16=True)
        runner.final_norm_layer = 61
        before = runner.jit_entries()
        runner.precompile(1)
        assert runner.jit_entries() - before == 2
    assert not _spilled_variants()


class _GpuPeer:
    """Stands in for the HIP IPC mailboxes of a compile, which reads only their dtypes."""

    def __init__(self, device):
        self.scratch = torch.zeros(1, dtype=torch.int64, device=device)
        self.addresses = torch.zeros(_WORLD, dtype=torch.int64, device=device)


@requires_gfx950
def test_verify_variants_compile():
    """Rank 0's verify variants at ``(8, 8)`` and ``(16, 8)`` compile on one gfx950 GPU, fit 256 resident CTAs and use
    no scratch memory: both layer kinds with MXFP4 experts (whole and part rows), and layers like the model's first
    (sliding) and last (full, with the final norm) with BF16 experts, compiled before their slices exist as in
    :func:`test_bf16_variants_compile`. A compile needs no peers, so a one-GPU run guards the verify forms of the
    kernel."""
    device = torch.device("cuda", torch.cuda.current_device())
    dense = {name: t.to(device) for name, t in _host_weights().items() if name not in ("w13", "s13", "w2", "s2")}
    for name in ("pen_gain", "alpha1", "beta1", "pre_gain"):
        dense[name] = dense[name].repeat(_WORLD)  # every rank's columns, as prepare_weights gathers them
    packed = packing.LayerWeights.prepare(**dense, w13=None, s13=None, w2=None, s2=None, experts=())
    runner = _runner.Runner(rank=0, device=device, peer=_GpuPeer(device))
    runner.add_layer(1, packed, full=False)
    runner.add_layer(2, packed, full=True)
    runner.add_layer(0, dataclasses.replace(packed, experts=None), full=False, bf16=True)
    runner.add_layer(61, dataclasses.replace(packed, experts=None), full=True, bf16=True)
    runner.final_norm_layer = 61
    for rows in widths.VERIFY_WIDTHS:
        runner.precompile(rows, widths.VERIFY_Q)
    assert runner._compiled == runner.variants(8, 8) | runner.variants(16, 8)
    # Layers 1 and 2: 1 + 1 at 8 rows, 2 + 2 at 16. Layer 0: 1 + 2. Layer 61: one with the final norm at each shape.
    assert len(runner._compiled) == 11
    assert _spilled_variants() == []


# --- Eight GPUs: the op on TP8 ----------------------------------------------------------------------------------------


def _workspace(device, cpu_group):
    return ops.muse_decode_monokernel_workspace(device, cpu_group=cpu_group)


def _adapter_step(ws, weights, stream, x, metas, *, whole=(), check=True, replicated=None, pre_norm=False):
    """One decode step over the prepared layers as SGLang's adapter makes it: the residual a call returns goes to the
    next call unchanged, ``new_stream`` is always the step's stream, an intermediate layer keeps its residual unless
    listed in ``whole``, and the last layer hands whole rows back in ``stream`` (``pre_norm``: with the model's final
    norm). ``check``: also check (with a synchronization) that a call that keeps its residual leaves ``stream`` alone.
    ``replicated``: a list to append ``(name, bits)`` to for each call's outputs that every rank holds whole: the next
    attention input, and the rows a call keeps when they are whole rows."""
    owned, order = None, sorted(weights)
    for i in order:
        keep = i != order[-1] and i not in whole
        before = _bits(stream) if check and keep else None
        final = pre_norm and i == order[-1]  # the model's final norm
        x, out = ops.muse_decode_monokernel(x, stream if owned is None else owned, weights[i], ws, i, positions=None,
                                            new_stream=stream, keep_residual_cols=keep, pre_norm_bf16=final, **metas[i])
        if before is not None:
            assert torch.equal(_bits(stream), before), f"layer {i} wrote new_stream while keeping its residual"
        assert keep or out is stream, f"layer {i} returned whole rows elsewhere than new_stream"
        if replicated is not None:
            replicated.append((f"layer {i}'s attention output", _bits(x)))
            if keep and out.shape[-1] == stream.shape[-1]:
                replicated.append((f"layer {i}'s kept rows", _bits(out)))
        owned = None if out is stream else out
    assert owned is None
    return stream, x


def _whole_rows_step(ws, weights, stream, x, metas, *, pre_norm=False):
    """One decode step that hands whole residual rows between the layers: the first in place, the others into new
    buffers (``pre_norm``: the last layer with the model's final norm)."""
    order = sorted(weights)
    for i in order:
        new = stream if i == order[0] else torch.empty_like(stream)
        positions = metas[i]["seq_lens"].long() - 1
        x, out = ops.muse_decode_monokernel(x, stream, weights[i], ws, i, positions=positions, new_stream=new,
                                            out=torch.empty_like(x), pre_norm_bf16=pre_norm and i == order[-1],
                                            **metas[i])
        assert out is new
        stream = out
    return stream, x


def _host_layer(stream, x):
    """A layer the caller runs itself (SGLang's first and last): it updates the residual rows in place and returns the
    next attention input."""
    stream.add_(x.float(), alpha=0.25)
    return _rms(stream, 1e-5).bfloat16()


def _stage_worker(rank, world, port, cells, tie, bf16=False):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    weights, stored = (_bf16_layer_weights if bf16 else _layer_weights)(device, rank, _SEED)
    packed, failures = ops.muse_decode_monokernel_weights(stored, full=False), []
    for full in sorted({cell.full for cell in cells}):
        packed = dataclasses.replace(packed, full=full)
        # BF16 experts: as the model's first (sliding) and last (full) layers hold them.
        layer_idx = (61 if full else 0) if bf16 else 1
        for cell in (cell for cell in cells if cell.full == full):
            batch = _make_batch(device, rank, cell.lengths, _SEED, kv=cell.kv, padded=cell.padded, index=cell.index)
            if not full:
                _mark_window_edges(batch)
            if cell.long:
                _flatten_keys(batch)
            more, _ = _run_case(ws, rank, cpu_group, full, batch, weights, packed, layer_idx=layer_idx,
                                z_cos=_LONG_Z_COS if cell.long else 0.998)
            failures += [f"{cell}: {f}" for f in more]
    if tie:
        # Zero projections and router: equal scores pick experts 0-7 (the lowest ids), and the K / V rows are exact.
        zero = {name: torch.zeros_like(stored[name]) for name in ("qkvg", "router", "router_bias")}
        packed = ops.muse_decode_monokernel_weights(dict(stored, **zero), full=False)
        batch = _make_batch(device, rank, (1, ), _SEED + 1)
        more, _ = _run_case(ws, rank, cpu_group, False, batch, dict(weights, **zero), packed, exact=True, replay=False)
        failures += [f"tie: {f}" for f in more]
    failures += _spilled_variants()
    _finish(ws, cpu_group, failures, "stages")


@requires_tp8
def test_stages_match_an_unfused_reference():
    """Both layer kinds at every width (1, 2, 4, 8, 16) with each cache format (FP8 in 16-key pages, BF16 in 64-key
    pages); full layers with long contexts (``_LONG_LENGTHS``) in each format; four sliding rows in an unpadded page
    table (5 pages a row); eight full rows with int64 lengths and slots; and the tie cell. z, hp, the route, the pooled
    rows, the experts (one row; wider launches through the tail), the layer's outputs and the K / V rows against the
    unfused reference, each fed with the kernel's own input to the stage. Cosine bounds: 0.998 for z (``_LONG_Z_COS``
    with long contexts, whose keys are flattened), 0.99995 for hp, 0.9999 for the pooled rows, 0.999 for the experts
    and both outputs. The route: each row's 8 ids as a set (an id may differ only at the 8th / 9th boundary, within
    ``_ROUTE_TOLERANCE``; in the tie cell the ids in order), its weights within 1e-6 of the largest, id by id. K / V:
    the kernel's projection within one BF16 step plus the FP32 sum's error of the exact one (``_sum_failures``); from
    it, the K rows within one step of the cache format (none in the tie cell) and the V rows exact; unwritten slots
    unchanged. Every rank's outputs are the same bits. A CUDA graph replay gives the eager bits, before and after the
    inputs change in place. No variant uses scratch."""
    cells = _stage_cells()
    cells += [_Cell(True, lengths, kv, long=True) for kv in (_runner.FP8, torch.bfloat16) for lengths in _LONG_LENGTHS]
    cells += [_Cell(False, (80, 33, 65, 17), padded=False), _Cell(True, _LENGTHS[:8], index=torch.int64)]
    _spawn(_stage_worker, _WORLD, cells, True, timeout_s=3600)


def _stage_cells():
    """Both layer kinds at every width (1, 2, 4, 8, 16) with each cache format."""
    return [
        _Cell(full, _LENGTHS[:width], kv)
        for kv in (_runner.FP8, torch.bfloat16)
        for full in (False, True)
        for width in _runner.WIDTHS
    ]


@requires_tp8_bf16
def test_bf16_layer_matches_an_unfused_reference():
    """As :func:`test_stages_match_an_unfused_reference` on its cells of every width with each cache (the same bounds;
    no long-context, unpadded-table, int64 or tie cells), with BF16 experts, as the model's layers 0 (sliding) and 61
    (full) hold them: every rank holds 1/8 of every expert. The experts are checked at every width: each (row, pick)'s
    outputs in a rank's 512 output columns, cosine >= 0.999 against whole experts with the kernel's BF16 roundings. No
    variant uses scratch."""
    _spawn(_stage_worker, _WORLD, _stage_cells(), False, True)


def _ends(device, rank):
    """A model's two ends around two MXFP4 layers, ``({0: BF16 experts, sliding; 1: MXFP4, full; 2: MXFP4, sliding;
    61: BF16 experts, full}, cos_sin)``: the final norm goes in layer 61."""
    stored = _stored_weights(device, rank, _SEED)
    _, bf16 = _bf16_layer_weights(device, rank, _SEED + 1)
    first = ops.muse_decode_monokernel_weights(bf16, full=False)
    del bf16
    kinds = {
        0: first,
        1: ops.muse_decode_monokernel_weights(stored, full=True),
        2: ops.muse_decode_monokernel_weights(stored, full=False),
        61: dataclasses.replace(first, full=True),
    }
    return kinds, stored["cos_sin"]


# The model's two ends (BF16 expert layers 0 and 61, the final norm) around the MXFP4 layers, as well.
_ENDS = [False, pytest.param(True, marks=requires_tp8_bf16)]


def _chain_worker(rank, world, port, ends=False):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    if ends:
        kinds, cos_sin = _ends(device, rank)
    else:
        weights, stored = _layer_weights(device, rank, _SEED)
        sliding, full = (ops.muse_decode_monokernel_weights(stored, full=kind) for kind in (False, True))
        kinds, cos_sin = {1: sliding, 2: full, 3: sliding}, weights["cos_sin"]
    failures = []
    kvs = (_runner.FP8, torch.bfloat16) if ends else (_runner.FP8, )  # the BF16 expert layers with both caches
    for kv, width in ((kv, width) for kv in kvs for width in _runner.WIDTHS):
        batch = _make_batch(device, rank, _LENGTHS[:width], _SEED + width, spare=1, kv=kv)
        caches = {i: (batch.k_cache.clone(), batch.v_cache.clone()) for i in kinds}
        start = {i: tuple(t.clone() for t in pair) for i, pair in caches.items()}
        ws.prepare(kinds, caches=caches, max_pages=batch.page_table.shape[1], shapes=(width, ), pre_norm_bf16=ends)
        # Two steps (the second one token later), with a layer of the caller's before each.
        steps = [{i: dict(batch.meta(*caches[i], seq_len=batch.seq_len + s), cos_sin=cos_sin)
                  for i in kinds}
                 for s in (0, 1)]
        results, replicated = {}, []
        for name in ("adapter", "whole rows"):
            for i, pair in caches.items():
                for t, t0 in zip(pair, start[i]):
                    t.copy_(t0)
            stream = batch.h.clone()
            x = _host_layer(stream, batch.a)
            for s, metas in enumerate(steps):
                if name == "adapter":
                    # The second step also returns whole rows mid-step, as for a layer whose output is captured.
                    outputs = []
                    stream, x = _adapter_step(ws, kinds, stream, x, metas, whole=(2, ) if s else (), replicated=outputs,
                                              pre_norm=ends)
                    replicated += [(f"step {s}: {what}", bits) for what, bits in outputs]
                else:
                    stream, x = _whole_rows_step(ws, kinds, stream, x, metas, pre_norm=ends)
                x = _host_layer(stream, x)
            results[name] = [_bits(stream), _bits(x)] + [_bits(t) for pair in caches.values() for t in pair]
        if not all(torch.equal(a, b) for a, b in zip(*results.values())):
            failures.append(f"d{width}, {kv} cache: the adapter's hand-off gives other bits than whole rows")
        replicated += [("the residual rows", results["adapter"][0]), ("the attention input", results["adapter"][1])]
        failures += [f"d{width}, {kv} cache: {f}" for f in _replicated(replicated)]
    _finish(ws, cpu_group, failures, "residual hand-off")


@requires_tp8
def test_residual_hand_off_chain():
    """At every width, three layers (sliding, full, sliding) and a layer of the caller's around them, two steps: the
    adapter's hand-off (each call's residual passed on unchanged, ``keep_residual_cols`` on intermediate layers, whole
    rows back in ``new_stream`` on the last one and on a captured layer) gives the bits of whole-row hand-offs. Every
    rank holds the same bits of each call's attention output, of the rows a call keeps when they are whole rows, and
    of the steps' residual rows and attention input."""
    _spawn(_chain_worker, _WORLD, timeout_s=1200)


@requires_tp8_bf16
def test_steps_run_both_ends():
    """As :func:`test_residual_hand_off_chain`, with the model's two ends: layers 0 (BF16 experts, sliding), 1 and 2
    (MXFP4, full then sliding) and 61 (BF16 experts, full), the last one with the model's final norm
    (``pre_norm_bf16``): at every width, with each cache, the adapter's hand-off gives the bits of whole-row
    hand-offs."""
    _spawn(_chain_worker, _WORLD, True, timeout_s=1800)


def _final_norm_worker(rank, world, port):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    weights, stored = _bf16_layer_weights(device, rank, _SEED)
    packed = ops.muse_decode_monokernel_weights(stored, full=True)
    del stored
    failures, shares = [], []
    for kv, width in ((kv, width) for kv in (_runner.FP8, torch.bfloat16) for width in _runner.WIDTHS):
        batch = _make_batch(device, rank, _LENGTHS[:width], _SEED + width, kv=kv)
        cell, got = _Cell(True, batch.lengths, kv), {}
        for pre_norm in (False, True):
            # Layer 61 as the model's last layer, prepared without and with the final norm; the second launch writes
            # the first one's K / V rows again.
            ws.prepare({61: packed}, caches={61: (batch.k_cache, batch.v_cache)}, max_pages=batch.page_table.shape[1],
                       shapes=(width, ), pre_norm_bf16=pre_norm)
            h_out, a_out = torch.empty_like(batch.h), torch.empty_like(batch.a)
            _advance(cpu_group)
            ops.muse_decode_monokernel(batch.a, batch.h, packed, ws, 61, positions=None, cos_sin=weights["cos_sin"],
                                       out=a_out, new_stream=h_out, pre_norm_bf16=pre_norm, **batch.meta())
            torch.cuda.synchronize()
            got[pre_norm] = h_out, a_out
        h_out, a_out = got[True]
        if not torch.equal(_bits(h_out), _bits(got[False][0])):
            failures.append(f"{cell}: the final norm changes the residual")
        # norm_residual_norm(..., pre_norm_bf16=True)'s final norm, in FP32.
        q = h_out.bfloat16().float()
        want = (q * torch.rsqrt((q * q).mean(dim=-1, keepdim=True) + 1e-5) * weights["in_gain"]).bfloat16()
        steps = _steps(a_out.view(torch.int16), want.view(torch.int16))
        if int(steps.amax()) > 1:
            failures.append(f"{cell}: {int((steps > 1).sum())} values of the final norm exceed one BF16 step")
        shares.append(f"{cell} {float((steps > 0).float().mean()):.3%}")
        failures += [f"{cell}: {f}" for f in _rank_differences(cpu_group, dict(new_stream=h_out, out=a_out))]
    if rank == 0:
        print("final norm values one BF16 step from the reference:", ", ".join(shares), flush=True)
    failures += _spilled_variants()
    _finish(ws, cpu_group, failures, "final norm")


@requires_tp8_bf16
def test_final_norm_matches_the_bf16_rounded_norm():
    """The last layer (BF16 experts, full) at every width with each cache, prepared and launched with
    ``pre_norm_bf16``: ``out`` is the model's final norm of the BF16-rounded residual, within one BF16 step of
    ``bf16(q * rsqrt(mean(q * q) + 1e-5) * in_gain)`` for ``q = bf16(new_stream)`` in FP32 (the share one step off is
    printed); ``new_stream`` holds the bits of the launch without the final norm, and both are the same bits on every
    rank."""
    _spawn(_final_norm_worker, _WORLD, timeout_s=1800)


def _unchanged_worker(rank, world, port):
    device, cpu_group = _init(rank, world, port)
    kinds, cos_sin = _ends(device, rank)
    mxfp4 = {i: kinds[i] for i in (1, 2)}
    ws, alone = _workspace(device, cpu_group), _workspace(device, cpu_group)  # alone: no BF16 expert layer
    failures = []
    for width in _runner.WIDTHS:
        batch = _make_batch(device, rank, _LENGTHS[:width], _SEED + width, spare=1)
        caches = {i: (batch.k_cache.clone(), batch.v_cache.clone()) for i in kinds}
        own = {i: (batch.k_cache.clone(), batch.v_cache.clone()) for i in mxfp4}
        prepared = dict(max_pages=batch.page_table.shape[1], shapes=(width, ))
        ws.prepare(kinds, caches=caches, pre_norm_bf16=True, **prepared)
        alone.prepare(mxfp4, caches=own, **prepared)
        stream, x = batch.h.clone(), batch.a
        for s in (0, 1):  # two steps, the second one token later: layer 61's mailbox words precede layer 1's
            seq_len = batch.seq_len + s
            seen = {}
            for i in sorted(kinds):
                meta = dict(batch.meta(*caches[i], seq_len=seq_len), cos_sin=cos_sin)
                seen[i] = (stream, x)
                x, stream = ops.muse_decode_monokernel(x, stream, kinds[i], ws, i, positions=None,
                                                       new_stream=torch.empty_like(stream), out=torch.empty_like(x),
                                                       pre_norm_bf16=i == 61, **meta)
                seen[i] += (_bits(stream), _bits(x))
            # The MXFP4 layers alone, from layer 0's outputs.
            stream_1, x_1 = seen[1][:2]
            for i in sorted(mxfp4):
                meta = dict(batch.meta(*own[i], seq_len=seq_len), cos_sin=cos_sin)
                x_1, stream_1 = ops.muse_decode_monokernel(x_1, stream_1, mxfp4[i], alone, i, positions=None,
                                                           new_stream=torch.empty_like(stream_1),
                                                           out=torch.empty_like(x_1), **meta)
                if not _same([_bits(stream_1), _bits(x_1)], list(seen[i][2:])):
                    failures.append(f"d{width} step {s}: layer {i} gives other bits than without BF16 expert layers")
        for i in mxfp4:
            if not _same([_bits(t) for t in caches[i]], [_bits(t) for t in own[i]]):
                failures.append(f"d{width}: layer {i}'s K / V rows differ from those without BF16 expert layers")
    alone.close()
    _finish(ws, cpu_group, failures, "MXFP4 layers")


@requires_tp8_bf16
def test_mxfp4_layers_unchanged():
    """At every width, two whole-row steps through the model's two ends (:func:`_ends`): MXFP4 layers 1 and 2 give
    the bits (outputs and K / V rows) of a workspace without BF16 expert layers, on the same inputs."""
    _spawn(_unchanged_worker, _WORLD, timeout_s=1800)


# The most a rank's packing of a BF16 expert layer may allocate beyond what it keeps (3 GiB of slices, dense tiles).
_BF16_PACKING_GIB = 0.6


def _packing_memory_worker(rank, world, port):
    device, cpu_group = _init(rank, world, port)
    _, stored = _bf16_layer_weights(device, rank, _SEED)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    packed = ops.muse_decode_monokernel_weights(stored, full=False)
    torch.cuda.synchronize()
    kept = torch.cuda.memory_allocated(device) - base
    temporary = torch.cuda.max_memory_allocated(device) - base - kept
    slices = sum(t.numel() * t.element_size() for t in packed.packed.experts)
    failures = []
    if not 3 * 2**30 <= slices <= kept <= slices + 2**27:  # the slices and the dense tiles (68 MiB)
        failures.append(f"the packed layer keeps {kept / 2**20:.0f} MiB, its expert slices {slices / 2**20:.0f} MiB")
    if temporary > _BF16_PACKING_GIB * 2**30:
        failures.append(f"the packing needs {temporary / 2**20:.0f} MiB beyond what it keeps")
    if rank == 0:
        report = f"keeps {kept / 2**20:.0f} MiB, a temporary of {temporary / 2**20:.0f} MiB (PyTorch allocations)"
        print("BF16 expert layer packing on rank 0:", report, flush=True)
    dist.destroy_process_group(cpu_group)
    dist.destroy_process_group()
    assert not failures, failures


@requires_tp8_bf16
def test_bf16_packing_memory():
    """``muse_decode_monokernel_weights`` of a BF16 expert layer on TP8: a rank keeps its 3 GiB of column slices and
    its dense tiles, and needs at most 0.6 GiB more while it packs (PyTorch's allocations: the exchange's NCCL buffers
    are not counted)."""
    _spawn(_packing_memory_worker, _WORLD, timeout_s=600)


# --- A multi-layer chain, layer by layer, against the reference ------------------------------------------------------

# The chain's layers: sliding, full, sliding (as SGLang interleaves them), each with its own weights.
_CHAIN_KINDS = {1: False, 2: True, 3: False}
# With the model's two ends, as in :func:`_ends`: layers 0 (BF16 experts, sliding), 1 and 2 (MXFP4, full then sliding)
# and 61 (layer 0's BF16 experts, full) with the model's final norm.
_CHAIN_ENDS = {0: False, 1: True, 2: False, 61: True}
_CHAIN_WIDTHS = (1, 8, 16)
# Bounds of the independent check: the reference layer computes every stage itself from the kernel's inputs to the
# layer (its own z, hp, route, pooled rows and experts). The kernel and the reference sum in other orders, so their hp
# differ slightly (min row cosine 0.99999 at widths 1 and 16). A row whose 8th and 9th biased scores are close can
# then pick the other expert in the reference: one such row at width 16 had a relative gap of 2.6e-4 between them,
# and swapping one of its 8 experts lowered its cosine to 0.94. A route that differs from the reference's only at
# that boundary, within ``_CHAIN_ROUTE_GAP`` (about 4x that gap), leaves the row out of the cosine check; any other
# difference fails. The other rows' whole residual rows and next attention input measured a min cosine of 0.9947 at
# widths 1, 8 and 16 (the error starts in z, whose bound is 0.998 in the stage test); ``_CHAIN_COS`` leaves 2x that
# error. With the model's two ends (``_CHAIN_ENDS``), the MXFP4 layers measured 0.9949 and the BF16 layers 0 and 61
# 0.99997. A chain of reference layers is not a usable reference: with these random weights, the reference chain
# started from inputs one BF16 step apart in 1 % of their values reaches a row cosine of 0.32 against itself by the
# third layer, so per layer is how the kernel's error stays measurable.
_CHAIN_ROUTE_GAP = 1e-3
_CHAIN_COS = 0.99


def _reference_layer(weights, h, a, batch, k_cache, v_cache, *, full, rank, final_norm=False):
    """``(h_out, a_out, ids, biased)``: the reference layer from the residual rows ``h`` and attention input ``a``,
    every stage computed by itself (no kernel value but the inputs enters), with the K / V rows written into
    ``k_cache`` / ``v_cache``; and its route ids and every expert's biased score. A layer with BF16 experts uses
    :func:`_bf16_expert_reference`; ``final_norm``: ``a_out`` is the model's final norm."""
    z = _attention(weights, a, batch.lengths, batch.slots.long(), batch.page_table, k_cache, v_cache, full=full,
                   window=_WINDOW)
    h1 = torch.cat(_rank_gather(_attention_residual(weights, z, h, rank=rank)), dim=-1)
    ids, scores, biased = _route_reference(weights, h1, rank=rank)
    selected = scores.gather(1, ids)
    route_weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-15)
    expert_reference = _bf16_expert_reference if "expert" in weights else _expert_reference
    experts = expert_reference(weights, _pool_reference(weights, h1, rank=rank), ids)
    h_out, a_out = _ffn_tail(weights, h1, experts, route_weights, final_norm)
    return h_out, a_out, ids, biased


def _boundary_swaps(got_ids, ids, biased):
    """The rows whose ids differ from the reference's (``(ids, biased)``) and the failures among them: an id may differ
    only where its reference biased score is within ``_CHAIN_ROUTE_GAP`` (relative) of the reference's 8th."""
    eighth = biased.topk(_TOP_K, dim=-1).values[:, -1]
    swapped, failures = [], []
    for row, (mine, theirs) in enumerate(zip(got_ids.tolist(), ids.tolist())):
        differ = set(mine) ^ set(theirs)
        if not differ:
            continue
        swapped.append(row)
        edge = float(eighth[row])
        far = [e for e in sorted(differ) if abs(float(biased[row, e]) - edge) > _CHAIN_ROUTE_GAP * abs(edge)]
        if far:
            failures.append(f"row {row}: route ids {sorted(mine)}, reference {sorted(theirs)}; experts {far} are not "
                            f"within {_CHAIN_ROUTE_GAP} of the reference's 8th biased score")
    return swapped, failures


def _layer_chain_worker(rank, world, port, ends=False):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    kinds = _CHAIN_ENDS if ends else _CHAIN_KINDS
    layers = {}
    for i, full in kinds.items():
        if i == 61:
            logical, packed = layers[0]
            layers[i] = (logical, dataclasses.replace(packed, full=full))
            continue
        logical, stored = (_bf16_layer_weights if i == 0 else _layer_weights)(device, rank, _SEED + 10 * i)
        layers[i] = (logical, ops.muse_decode_monokernel_weights(stored, full=full))
        del stored
    failures, report = [], []
    for width in _CHAIN_WIDTHS:
        batch = _make_batch(device, rank, _LENGTHS[:width], _SEED + width)
        caches = {i: (batch.k_cache.clone(), batch.v_cache.clone()) for i in layers}
        ws.prepare({i: packed
                    for i, (_, packed) in layers.items()}, caches=caches, max_pages=batch.page_table.shape[1],
                   shapes=(width, ), pre_norm_bf16=ends)
        _advance(cpu_group)
        stream, x = batch.h.clone(), batch.a.clone()
        positions = batch.seq_len.long() - 1
        for i, full in kinds.items():
            logical, packed = layers[i]
            final = ends and i == 61  # the model's final norm
            kind = ("full" if full else "sliding") + (", BF16 experts" if "expert" in logical else "")
            label = f"d{width} layer {i} ({kind})"
            # The layer's inputs: the previous layer's whole rows and attention input (the batch's for the first).
            inputs = dataclasses.replace(batch, h=stream, a=x, k_cache=caches[i][0], v_cache=caches[i][1])
            # The mailbox step advances after a step's last layer, so the launch's tag is the step before it.
            tag_step = int(ws.step.item())
            before = tuple(t.view(torch.uint8).clone() for t in caches[i])
            x, stream = ops.muse_decode_monokernel(x, stream, packed, ws, i, positions=positions,
                                                   new_stream=torch.empty_like(stream), out=torch.empty_like(x),
                                                   cos_sin=logical["cos_sin"], pre_norm_bf16=final,
                                                   **batch.meta(*caches[i]))
            # Every stage against the reference fed the kernel's own input to it, as in the stage test.
            more, got = _verify(ws, rank, cpu_group, i, full, inputs, logical, stream, x, before, step=tag_step,
                                exact=False, final_norm=final)
            failures += [f"{label}: {f}" for f in more]
            failures += [f"{label}: {f}" for f in _replicated((("h_out", _bits(stream)), ("a_out", _bits(x))))]
            # The whole layer against the reference computing every stage itself from the same inputs.
            ref_k, ref_v = (t.clone().view(caches[i][0].dtype) for t in before)
            ref_h, ref_a, ids, biased = _reference_layer(logical, inputs.h, inputs.a, batch, ref_k, ref_v, full=full,
                                                         rank=rank, final_norm=final)
            swapped, more = _boundary_swaps(got["ids"], ids, biased)
            failures += [f"{label}: {f}" for f in more]
            keep = torch.ones(width, dtype=torch.bool, device=device)
            keep[swapped] = False
            if not bool(keep.any()):
                failures.append(f"{label}: every row picks another expert than the reference")
                continue
            for name, got_rows, want in (("h_out", stream, ref_h), ("a_out", x, ref_a)):
                cos = _min_cos(got_rows[keep], want[keep])
                report.append(f"{label} {name}: min cosine {cos:.7f} against the reference layer"
                              f"{f' ({len(swapped)} rows with a boundary swap left out)' if swapped else ''}")
                if not cos >= _CHAIN_COS:
                    failures.append(f"{label}: {name} cosine {cos:.7f} < {_CHAIN_COS} against the reference layer")
            _advance(cpu_group)
    if rank == 0:
        print("\n".join(report))
    _finish(ws, cpu_group, failures, "layer chain against the reference")


@requires_tp8
@pytest.mark.parametrize("ends", _ENDS)
def test_layer_chain_matches_the_reference_layer_by_layer(ends):
    """Three layers (sliding, full, sliding; each its own weights) at widths 1, 8 and 16, whole rows handed from each
    layer to the next. Each layer is checked against the reference fed that layer's inputs from the kernel: every
    stage as in the stage test (``_verify``: the reference fed the kernel's own input to each stage), and the whole
    layer against the reference computing every stage itself (``_CHAIN_COS``, with routes that may differ only at the
    8th / 9th boundary within ``_CHAIN_ROUTE_GAP``). Every rank holds the same bits of each layer's outputs.
    ``ends``: four layers (``_CHAIN_ENDS``) instead: 0 (BF16 experts, sliding), 1 and 2 (MXFP4, full then sliding)
    and 61 (layer 0's BF16 experts, full). The reference uses :func:`_bf16_expert_reference` for layers 0 and 61, and
    layer 61's ``out`` is the model's final norm."""
    _spawn(_layer_chain_worker, _WORLD, ends, timeout_s=1800)


def _expert_override(device, rank):
    """The expert-count router: expert e scores the 32 hidden columns 32 e .. (no bias), so a row picks the 8 experts
    whose columns carry it."""
    router = torch.zeros(_EXPERTS, _OWNED, device=device)
    for local in range(32):
        router[32 * rank + local, 32 * local:32 * (local + 1)] = 0.125
    return dict(router=router, router_bias=torch.zeros(_EXPERTS, device=device))


def _expert_count_batch(device, rank, width, distinct):
    """``(batch, sets)``: ``width`` rows whose residual columns carry 8 experts a row, ``distinct`` experts in all, for
    :func:`_expert_override`'s router; row t carries the sorted ids ``sets[t]``."""
    experts = torch.randperm(_EXPERTS, generator=torch.Generator().manual_seed(1000 * width + distinct)).tolist()
    sets = [sorted(experts[(8 * t + j) % distinct] for j in range(8)) for t in range(width)]
    batch = _make_batch(device, rank, _LENGTHS[:width], _SEED + distinct)
    h = 0.05 * torch.randn(width, _HIDDEN, device=device, generator=_generator(device, _SEED + distinct))
    for t, chosen in enumerate(sets):
        for e in chosen:
            h[t, 32 * e:32 * (e + 1)] += 64.0
    batch.h, batch.a = h, _rms(h, 1e-5).bfloat16()
    return batch, sets


def _expert_count_worker(rank, world, port, cases, bf16=False):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    weights, stored = (_bf16_layer_weights if bf16 else _layer_weights)(device, rank, _SEED)
    override = _expert_override(device, rank)
    weights = dict(weights, **override)
    packed = ops.muse_decode_monokernel_weights(dict(stored, **override), full=False)
    failures = []
    for width, distinct in cases:
        batch, sets = _expert_count_batch(device, rank, width, distinct)
        more, got = _run_case(ws, rank, cpu_group, False, batch, weights, packed, replay=False,
                              layer_idx=0 if bf16 else 1)
        picked = [sorted(row) for row in got["ids"].tolist()]
        if picked != sets:
            more.append(f"picked {picked}, built {sets}")
        if len({e for row in picked for e in row}) != distinct:
            more.append(f"{len({e for row in picked for e in row})} distinct experts")
        failures += [f"d{width} with {distinct} distinct experts: {f}" for f in more]
    _finish(ws, cpu_group, failures, "expert counts")


# (width, distinct experts U of the launch), and the ex2 lanes' slots each one targets. Four rows pick 32 experts at
# most. Up to 8 rows (one batch a lane):
#   (4, 16): every lane on the two-position path (two slots in the plain order). (8, 20): lanes 4-7 on it, lanes 0-3
#   (three slots) on the full one. (4, 32): four slots a lane. (8, 33), (8, 44): slots by readiness.
# 16 rows (a second batch of a lane's slots past 64 distinct experts; the short one, EX2_TAIL, for up to two slots):
#   (16, 8): no second batch. Up to 16 second-batch slots, the rebalance gives them to 8 - ceil((U - 64) / 4) lanes:
#   (16, 65) one slot to one of seven (the one-slot gather); (16, 72) eight to six (the one-slot gather on four, the
#   short batch on two); (16, 80) sixteen to four (the whole batch). (16, 84): 20 slots, no rebalance: the short batch
#   on four lanes, the whole batch on four.
#   (16, 96), (16, 97): the whole batch on every lane; ex1's 512 tail items in pairs (EX1_PAIR_MAX), 528 in the plain
#   order.
_EXPERT_COUNTS = ((4, 16), (4, 32), (8, 20), (8, 33), (8, 44), (16, 8), (16, 65), (16, 72), (16, 80), (16, 84),
                  (16, 96), (16, 97))


@requires_tp8
def test_expert_count_fixtures():
    """Routes that pick a chosen number of distinct experts in a launch: 33 and 44 at 8 rows; 65, 72, 80, 84, 96 and 97
    at 16; the most that 4 rows pick (32); one set of 8 for all 16 rows; and 16 at 4 rows and 20 at 8 rows (w2 lanes
    with at most two positions in the plain order). Every stage matches the reference, and every row picks its
    experts."""
    _spawn(_expert_count_worker, _WORLD, _EXPERT_COUNTS, timeout_s=1200)


@requires_tp8_bf16
def test_bf16_expert_count_fixtures():
    """As :func:`test_expert_count_fixtures` with BF16 experts (a sliding layer, as the model's first), at 16 rows:
    one set of 8 experts for all rows (the fewest union slots, each with every row: a slot's 32 dn tasks run a block
    each) and 128 distinct experts (the most: every ug task runs 16 slots, every dn task 16 blocks)."""
    _spawn(_expert_count_worker, _WORLD, ((16, 8), (16, 128)), True, timeout_s=1200)


def _two_layer_steps(rank, world, port, ends=False):
    """This rank's workspace with a sliding layer 1 and a full layer 2 (``ends``: the model's two ends, :func:`_ends`,
    with the final norm), prepared for two-row steps, and ``step()``: one adapter step from the batch's residual rows,
    returning the bits of the residual and the next attention input."""
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    if ends:
        kinds, cos_sin = _ends(device, rank)
    else:
        stored = _stored_weights(device, rank, _SEED)
        kinds, cos_sin = {i: ops.muse_decode_monokernel_weights(stored, full=i == 2) for i in (1, 2)}, stored["cos_sin"]
    batch = _make_batch(device, rank, _LENGTHS[:2], _SEED)
    caches = {i: (batch.k_cache.clone(), batch.v_cache.clone()) for i in kinds}
    prepared = dict(caches=caches, max_pages=batch.page_table.shape[1], shapes=(2, ), pre_norm_bf16=ends)
    ws.prepare(kinds, **prepared)
    metas = {i: dict(batch.meta(*caches[i]), cos_sin=cos_sin) for i in kinds}
    stream = torch.empty_like(batch.h)

    def step():
        stream.copy_(batch.h)
        return [_bits(t) for t in _adapter_step(ws, kinds, stream, batch.a, metas, pre_norm=ends)]

    return SimpleNamespace(device=device, cpu_group=cpu_group, ws=ws, kinds=kinds, batch=batch, prepared=prepared,
                           metas=metas, stream=stream, step=step, pre_norm=ends)


def _same(got, want):
    return len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want))


def _graph_worker(rank, world, port, ends=False):
    s = _two_layer_steps(rank, world, port, ends)
    ref = s.step()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        s.step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stream, x = _adapter_step(s.ws, s.kinds, s.stream, s.batch.a, s.metas, check=False, pre_norm=s.pre_norm)
    start = int(s.ws.step.item())
    rng = random.Random(rank)
    failures = []
    for i in range(24):
        s.stream.copy_(s.batch.h)
        x.zero_()
        graph.replay()
        if i % 3 == 0:
            time.sleep(rng.random() * 0.002)
        torch.cuda.synchronize()
        if not _same([_bits(stream), _bits(x)], ref):
            failures.append(f"replay {i} gives other bits than the eager step")
    if int(s.ws.step.item()) != start + 24:
        failures.append(f"the step counter moved from {start} to {int(s.ws.step.item())} in 24 replays")
    del graph
    _finish(s.ws, s.cpu_group, failures, "graph replays")


@requires_tp8
@pytest.mark.parametrize("ends", _ENDS)
def test_graph_replays_need_no_host_state(ends):
    """A CUDA graph of one adapter step (a sliding and a full layer, two rows; ``ends``: :func:`_ends`), replayed 24
    times with jittered host gaps on every rank: the step counter advances on the device, so every replay gives the
    eager bits and the counter counts every step."""
    _spawn(_graph_worker, _WORLD, ends, timeout_s=1200)


# Widths a replay sequence alternates in one workspace: every move between them changes which mailbox words a launch
# writes, so a word another width left behind would read as arrived if the re-arming missed it.
_REPLAY_ORDER = (16, 1, 8, 2, 16, 4, 1, 16, 2, 8, 16)


def _width_graph_worker(rank, world, port, ends=False):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    if ends:
        kinds, cos_sin = _ends(device, rank)
    else:
        weights, stored = _layer_weights(device, rank, _SEED)
        kinds = {i: ops.muse_decode_monokernel_weights(stored, full=i == 2) for i in (1, 2)}
        cos_sin = weights["cos_sin"]
    full = _make_batch(device, rank, _LENGTHS, _SEED)
    caches = {i: (full.k_cache.clone(), full.v_cache.clone()) for i in kinds}
    ws.prepare(kinds, caches=caches, max_pages=full.page_table.shape[1], shapes=sorted(set(_REPLAY_ORDER)),
               pre_norm_bf16=ends)
    steps = {}
    for width in sorted(set(_REPLAY_ORDER)):
        # The first ``width`` rows of one batch: every width writes its own rows' cache slots, so the widths' steps
        # do not change each other's keys.
        batch = dataclasses.replace(full, h=full.h[:width].clone(), a=full.a[:width].clone(),
                                    lengths=full.lengths[:width], seq_len=full.seq_len[:width].clone(),
                                    slots=full.slots[:width].clone(), page_table=full.page_table[:width].clone())
        metas = {i: dict(batch.meta(*caches[i]), cos_sin=cos_sin) for i in kinds}
        stream = torch.empty_like(batch.h)

        def eager(batch=batch, metas=metas, stream=stream):
            stream.copy_(batch.h)
            return [_bits(t) for t in _adapter_step(ws, kinds, stream, batch.a, metas, pre_norm=ends)]

        steps[width] = SimpleNamespace(batch=batch, metas=metas, stream=stream, ref=eager())
    _advance(cpu_group)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for s in steps.values():
            _adapter_step(ws, kinds, s.stream, s.batch.a, s.metas, check=False, pre_norm=ends)
    torch.cuda.current_stream().wait_stream(side)
    for s in steps.values():
        s.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(s.graph):
            s.out = _adapter_step(ws, kinds, s.stream, s.batch.a, s.metas, check=False, pre_norm=ends)
    start = int(ws.step.item())
    rng = random.Random(rank)
    failures = []
    for n, width in enumerate(_REPLAY_ORDER):
        s = steps[width]
        stream, x = s.out
        s.stream.copy_(s.batch.h)
        x.zero_()
        # Rank skew: each rank starts its replay after its own host delay, up to 2 ms.
        time.sleep(rng.random() * 0.002)
        s.graph.replay()
        torch.cuda.synchronize()
        if not _same([_bits(stream), _bits(x)], s.ref):
            failures.append(f"replay {n} (width {width}, after width {_REPLAY_ORDER[n - 1] if n else None}) gives "
                            f"other bits than the eager step")
    if int(ws.step.item()) != start + len(_REPLAY_ORDER):
        failures.append(f"the step counter moved from {start} to {int(ws.step.item())} in {len(_REPLAY_ORDER)} replays")
    for s in steps.values():
        del s.graph
    _finish(ws, cpu_group, failures, "graph replays across widths")


@requires_tp8
@pytest.mark.parametrize("ends", _ENDS)
def test_graph_replays_alternate_widths(ends):
    """One workspace prepared for widths 1, 2, 4, 8 and 16 with a sliding and a full layer (``ends``: the four layers
    of :func:`_ends`, the last with the final norm), a CUDA graph of one adapter step at each width, replayed in an
    order that moves between narrow and wide launches (``_REPLAY_ORDER``), each rank after its own random host delay:
    every replay gives the eager step's bits for its width, so no zero-sentinel word that a launch of another width
    left behind reads as arrived, and the counter counts every step."""
    _spawn(_width_graph_worker, _WORLD, ends, timeout_s=1800)


def _wrap_worker(rank, world, port, ends=False):
    s = _two_layer_steps(rank, world, port, ends)
    ref = s.step()
    failures = []
    for start in (2**25 - 2, 2**31 - 2):
        # Across the int32 wrap of step * 64 (the tag) and of the step counter itself.
        s.ws.step.fill_(start)
        for i in range(4):
            if not _same(s.step(), ref):
                failures.append(f"step {i} after {start} gives other bits")
        want = (start + 4 + 2**31) % 2**32 - 2**31
        if int(s.ws.step.item()) != want:
            failures.append(f"the counter is {int(s.ws.step.item())} after 4 steps from {start}, want {want}")
    _finish(s.ws, s.cpu_group, failures, "counter wrap")


@requires_tp8
@pytest.mark.parametrize("ends", _ENDS)
def test_launch_counter_wraps(ends):
    """Steps across the int32 wrap of the launch tag (step * 64 + layer + 1) and of the step counter give the same bits
    as the first step, and each step advances the counter by one (``ends``: :func:`_ends`)."""
    _spawn(_wrap_worker, _WORLD, ends, timeout_s=1200)


def _rejects_worker(rank, world, port):
    s = _two_layer_steps(rank, world, port)
    ref = s.step()
    batch, stream, m = s.batch, s.stream, s.metas[1]

    def call(i=1, x=batch.a, residual=stream, packed=None, **kwargs):
        args = dict(s.metas[i], positions=None, new_stream=stream)
        args.update(kwargs)
        return ops.muse_decode_monokernel(x, residual, s.kinds[i] if packed is None else packed, s.ws, i, **args)

    stream.copy_(batch.h)
    for kwargs, match in (
        (dict(x=torch.zeros(3, _HIDDEN, dtype=torch.bfloat16, device=s.device)), "does not support these inputs"),
        (dict(residual=stream.bfloat16()), "FP32 residuals"),
        (dict(out=batch.a), "distinct input and output"),
        (dict(i=2), "expected layer 1, got 2"),
        (dict(packed=s.kinds[2]), "weights differ from the prepared layer"),
        (dict(k_cache=m["k_cache"].view(torch.uint8)), "FP8 or BF16 KV tensors"),
        (dict(residual=stream[:, :_OWNED].contiguous()), "takes whole residual rows at width 2"),
    ):
        with pytest.raises(InvalidInput, match=match):
            call(**kwargs)
    # Mid-step (after layer 1): the last layer must hand back whole rows, and the workspace cannot be prepared again.
    x, kept = call(keep_residual_cols=True)
    with pytest.raises(InvalidInput, match="last gfx950 Muse decode layer must return whole residual rows"):
        call(2, x=x, residual=kept, keep_residual_cols=True)
    with pytest.raises(InvalidInput, match="finish the current Muse decode step"):
        s.ws.prepare(s.kinds, **s.prepared)
    x, out = call(2, x=x, residual=kept)
    failures = [] if _same([_bits(out), _bits(x)], ref) else ["the step around the rejected calls gives other bits"]
    if not _same(s.step(), ref):
        failures.append("a step after the rejected calls gives other bits")
    _finish(s.ws, s.cpu_group, failures, "rejected inputs")


@requires_tp8
def test_rejects_bad_inputs():
    """Bad activations, residuals (rank columns too, up to 8 rows), outputs, layer order, weights and caches raise
    ``InvalidInput`` on every rank before any launch; mid-step, the last layer must hand back whole residual rows and
    the workspace cannot be prepared again. The step around the rejected calls, and the step after them, give the bits
    of the first step."""
    _spawn(_rejects_worker, _WORLD, timeout_s=1200)


# --- Eight GPUs: verify steps (query_length = 8) ----------------------------------------------------------------------

_POISON = 448.0  # FP8 E4M3's largest value: a key or value that no row may attend
_EDGE_V = 32.0
# A full layer's z of a request in a verify launch of two requests against the request launched alone, in BF16 steps
# at the head's largest |z| (``_head_steps``): the layer splits a request's keys 64 ways with two requests and 128 ways
# alone, so the same terms are summed in another order and P rounds to BF16 against another running maximum, before z
# rounds once before and once after the head norm. On a sliding layer every output of the request is the same bits
# alone and batched: its attention takes the same parts at both widths (own8_stage), and every later stage computes a
# row the same way at 8 and 16 rows. The router runs the same row form at both widths (only a launch of 1 row takes
# another); the MoE stages' width-dependent forms change only where a row's work runs (its rank, CTA and MFMA row).
_ALONE_Z_STEPS = 8


def _verify_label(full, cached):
    return f"{'full' if full else 'sliding'} {len(cached)}x8@{','.join(map(str, cached))}"


def _head_steps(actual, expected):
    """The largest ``|actual - expected|`` (``[rows, heads, 64]``) in BF16 steps at each head's largest ``|expected|``:
    the scale of an FP32 sum's rounding, where a small value's own step would inflate it."""
    scale = expected.double().abs().amax(dim=-1, keepdim=True)
    return float(((actual.double() - expected.double()).abs() / _bf16_step(scale)).amax())


def _make_verify_batch(device, rank, cached, seed):
    """Requests of ``cached`` keys before their 8 rows (``seq_lens`` = cached + 8) in ``_make_batch``'s pages and
    caches. Request r's rows are 8 r .. 8 r + 7, and ``lengths`` holds each row's key count, its own key included."""
    q = widths.VERIFY_Q
    batch = _make_batch(device, rank, [n + q for n in cached], seed)
    h = torch.randn((q * len(cached), _HIDDEN), device=device, generator=_generator(device, seed + 1))
    lengths = tuple(n + 1 + t for n in cached for t in range(q))
    slots = _slots(batch.page_table, batch.seq_len, _PAGES[batch.k_cache.dtype], q)
    return dataclasses.replace(batch, h=h, a=_rms(h, 1e-5).bfloat16(), lengths=lengths, slots=slots, q=q)


def _poison_verify(batch, full):
    """Every key that no row may attend holds K = V = 448: each request's pages past its cached keys (where its rows
    go) and, on a sliding layer, the keys before its first row's window. The first and last cached keys that the
    first row attends hold V = +-32. A row that reads a key it may not, or drops an edge key, is then far off."""
    page, q = _PAGES[batch.k_cache.dtype], batch.q
    k, v = batch.k_cache.view(torch.uint8), batch.v_cache.view(torch.uint8)
    poison = torch.full((2, 64), _POISON, device=k.device).to(batch.k_cache.dtype).view(torch.uint8)
    edge = (_EDGE_V * (torch.arange(2 * 64, device=k.device).remainder(2) * 2 - 1)).reshape(2, 64)
    edge = edge.to(batch.k_cache.dtype).view(torch.uint8)
    pages = -(-int(batch.seq_len.max()) // page)  # every request's own pages
    for r, length in enumerate(batch.seq_len.tolist()):
        first_row = length - q
        lo = 0 if full else max(0, first_row - (_WINDOW - 1))
        positions = torch.cat((torch.arange(lo), torch.arange(first_row, pages * page))).to(k.device)
        stale = batch.page_table[r, positions // page].long() * page + positions % page
        k[stale] = poison
        v[stale] = poison
        for e in (sorted({lo, first_row - 1}) if first_row > lo else ()):
            v[int(batch.page_table[r, e // page]) * page + e % page] = edge


def _verify_request(batch, r):
    """Request ``r`` of a verify batch as a launch of its own: its rows, length, page-table row and slots, on the same
    caches."""
    rows = slice(r * batch.q, (r + 1) * batch.q)
    return dataclasses.replace(batch, h=batch.h[rows].clone(), a=batch.a[rows].clone(), lengths=batch.lengths[rows],
                               seq_len=batch.seq_len[r:r + 1].clone(), slots=batch.slots[rows].clone(),
                               page_table=batch.page_table[r:r + 1].clone())


def _launch_outputs(ws, cpu_group, full, batch, weights, packed, layer_idx=1):
    """One eager launch of ``batch`` as the prepared workspace's one layer: its K / V rows (cache bytes), this rank's
    z, hp, route ids and weights (its mailbox), and the new residual rows and next attention input; and the mailbox
    regions that do not carry the launch's tag."""
    h_out, a_out = torch.empty_like(batch.h), torch.empty_like(batch.a)
    _advance(cpu_group)
    ops.muse_decode_monokernel(batch.a, batch.h, packed, ws, layer_idx, positions=None, cos_sin=weights["cos_sin"],
                               out=a_out, new_stream=h_out, **batch.meta())
    torch.cuda.synchronize()
    got, stale = _snapshot(ws, int(ws.step.item()) - 1, layer_idx, full, len(batch.lengths), batch.q)
    slots = batch.slots.long()
    k, v = (c.view(torch.uint8)[slots] for c in (batch.k_cache, batch.v_cache))
    rows = len(batch.lengths)
    return dict(k=k, v=v, z=got["z"].view(rows, 16, 64), hp=got["hp"], ids=got["ids"], weights=got["weights"], h=h_out,
                a=a_out), stale


def _verify_worker(rank, world, port, cells, bf16=False):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    weights, stored = (_bf16_layer_weights if bf16 else _layer_weights)(device, rank, _SEED)
    packed, failures = ops.muse_decode_monokernel_weights(stored, full=False), []
    for full in (False, True):
        packed = dataclasses.replace(packed, full=full)
        # BF16 experts: as the model's first (sliding) and last (full) layers hold them.
        layer_idx = (61 if full else 0) if bf16 else 1
        for cached in cells:
            batch = _make_verify_batch(device, rank, cached, _SEED + len(cached))
            long = full and _VERIFY_LONG in cached
            if long:
                _flatten_keys(batch)
            _poison_verify(batch, full)
            more, _ = _run_case(ws, rank, cpu_group, full, batch, weights, packed, layer_idx=layer_idx,
                                z_cos=_LONG_Z_COS if long else 0.998)
            failures += [f"{_verify_label(full, cached)}: {f}" for f in more]
    failures += _spilled_variants()
    _finish(ws, cpu_group, failures, "BF16 verify steps" if bf16 else "verify steps")


@requires_tp8
def test_verify_matches_an_unfused_reference():
    """Verify steps (``query_length=8``) of every cell in ``_VERIFY_CACHED``, both layer kinds, FP8 caches in 16-key
    pages: every stage against the unfused reference, whose row ``t`` attends its request's cached keys in its window
    and the request's rows ``0 .. t``, with the bounds of ``test_stages_match_an_unfused_reference``: a full layer's
    cells with a request of ``_VERIFY_LONG`` keys run on flattened keys with z within ``_LONG_Z_COS``, as that test's
    long cells do. Keys that no row may attend hold K = V = 448, and the edges of the attended range V = +-32
    (``_poison_verify``). Every rank's outputs are the same bits. A CUDA graph replay gives the eager bits, before and
    after the inputs change in place. No variant uses scratch."""
    _spawn(_verify_worker, _WORLD, _VERIFY_CACHED, timeout_s=3600)


@requires_tp8_bf16
def test_bf16_verify_matches_an_unfused_reference():
    """As :func:`test_verify_matches_an_unfused_reference` on its cells of one request (3000 cached keys) and of two
    (2043 and 3004), with BF16 experts, as the model's layers 0 (sliding) and 61 (full) hold them: the experts of every
    row and pick are checked as in :func:`test_bf16_layer_matches_an_unfused_reference`."""
    _spawn(_verify_worker, _WORLD, ((3000, ), (2043, 3004)), True, timeout_s=3600)


def _alone_worker(rank, world, port, cells):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    weights, stored = _layer_weights(device, rank, _SEED)
    q, failures = widths.VERIFY_Q, []
    for full in (False, True):
        packed = ops.muse_decode_monokernel_weights(stored, full=full)
        for cached in cells:
            label = _verify_label(full, cached)
            batch = _make_verify_batch(device, rank, cached, _SEED + len(cached))
            _poison_verify(batch, full)
            ws.prepare({1: packed}, caches={1: (batch.k_cache, batch.v_cache)}, max_pages=batch.page_table.shape[1],
                       shapes=((q, q), (q * len(cached), q)))
            start = tuple(t.clone() for t in (batch.k_cache, batch.v_cache))
            both, stale = _launch_outputs(ws, cpu_group, full, batch, weights, packed)
            failures += [f"{label}: stale mailbox tags in {stale}"] if stale else []
            for r in range(len(cached)):
                for t, t0 in zip((batch.k_cache, batch.v_cache), start):
                    t.copy_(t0)
                one, stale = _launch_outputs(ws, cpu_group, full, _verify_request(batch, r), weights, packed)
                failures += [f"{label}, request {r} alone: stale mailbox tags in {stale}"] if stale else []
                rows = slice(r * q, (r + 1) * q)
                for name in ("k", "v"):
                    if not torch.equal(both[name][rows], one[name]):
                        failures.append(f"{label}, request {r}: its {name.upper()} rows differ from the request alone")
                if full:
                    steps = _head_steps(both["z"][rows], one["z"])
                    if not steps <= _ALONE_Z_STEPS:
                        failures.append(f"{label}, request {r}: z {steps:.3g} BF16 steps from the request alone (bound "
                                        f"{_ALONE_Z_STEPS})")
                else:
                    for name in ("z", "hp", "ids", "weights", "h", "a"):
                        if not torch.equal(_bits(both[name][rows]), _bits(one[name])):
                            failures.append(f"{label}, request {r}: {name} differs from the request alone")
    _finish(ws, cpu_group, failures, "verify requests alone")


@requires_tp8
def test_verify_requests_match_each_request_alone():
    """Each two-request cell of ``_VERIFY_CACHED`` (both layer kinds) against each request's own verify launch: the
    request's K / V rows are the same bits. On a full layer its z is within ``_ALONE_Z_STEPS`` BF16 steps at each
    head's scale. On a sliding layer its z, hp, route ids and weights, residual rows and next attention input are the
    same bits."""
    _spawn(_alone_worker, _WORLD, tuple(c for c in _VERIFY_CACHED if len(c) == 2), timeout_s=3600)


def _rows_worker(rank, world, port, cells):
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    weights, stored = _layer_weights(device, rank, _SEED)
    q, failures = widths.VERIFY_Q, []
    for full in (False, True):
        packed = ops.muse_decode_monokernel_weights(stored, full=full)
        for cached in cells:
            label = _verify_label(full, cached)
            batch = _make_verify_batch(device, rank, cached, _SEED)
            _flatten_keys(batch)
            _poison_verify(batch, full)
            ws.prepare({1: packed}, caches={1: (batch.k_cache, batch.v_cache)}, max_pages=batch.page_table.shape[1],
                       shapes=(1, (q, q)))
            verify, _ = _launch_outputs(ws, cpu_group, full, batch, weights, packed)
            after = tuple(t.clone() for t in (batch.k_cache, batch.v_cache))
            for t in range(q):
                for c, c0 in zip((batch.k_cache, batch.v_cache), after):
                    c.copy_(c0)
                token = dataclasses.replace(batch, h=batch.h[t:t + 1].clone(), a=batch.a[t:t + 1].clone(),
                                            lengths=batch.lengths[t:t + 1], seq_len=batch.seq_len - (q - 1 - t),
                                            slots=batch.slots[t:t + 1].clone(), q=1)
                one, stale = _launch_outputs(ws, cpu_group, full, token, weights, packed)
                failures += [f"{label}, row {t}'s decode step: stale mailbox tags in {stale}"] if stale else []
                for name, bound in (("z", 0.998), ("hp", 0.99995)):
                    cos = _min_cos(verify[name][t:t + 1], one[name])
                    if not cos >= bound:
                        failures.append(f"{label}, row {t}: {name} cosine {cos:.6f} against its decode step (bound "
                                        f"{bound})")
    _finish(ws, cpu_group, failures, "verify rows against decode steps")


@requires_tp8
def test_verify_rows_match_decode_steps():
    """Row ``t`` of a one-request verify launch (3000 cached keys, and 2043, where the window edge falls inside the
    rows; both layer kinds) against a decode step (``query_length=1``) of the same token after rows ``0 .. t - 1`` are
    in the cache, as the verify launch wrote them: z (cosine >= 0.998 a head) and hp (>= 0.99995). The cached keys are
    flattened (``_flatten_keys``), so the step's own keys hold a large share of each row's softmax: a row that attends
    a later row, or takes another position or length, is far off."""
    _spawn(_rows_worker, _WORLD, ((3000, ), (2043, )), timeout_s=2400)


def _mixed_steps(rank, world, port, ends=False):
    """This rank's workspace with a sliding layer 1 and a full layer 2 (``ends``: the model's two ends, :func:`_ends`,
    with the final norm), prepared for decode steps of 8 rows and verify steps of 1 and 2 requests, and
    ``step(shape)``: one adapter step of that launch shape from its batch's residual rows, returning the bits of the
    residual and the next attention input."""
    device, cpu_group = _init(rank, world, port)
    ws = _workspace(device, cpu_group)
    if ends:
        kinds, cos_sin = _ends(device, rank)
    else:
        weights, stored = _layer_weights(device, rank, _SEED)
        kinds, cos_sin = {i: ops.muse_decode_monokernel_weights(stored, full=i == 2)
                          for i in (1, 2)}, weights["cos_sin"]
    q = widths.VERIFY_Q
    batches = {(8, 1): _make_batch(device, rank,
                                   _LENGTHS[:8], _SEED), (q, q): _make_verify_batch(device, rank, (3000, ), _SEED),
               (2 * q, q): _make_verify_batch(device, rank, (2043, 3004), _SEED)}
    caches = {shape: {i: (b.k_cache.clone(), b.v_cache.clone()) for i in kinds} for shape, b in batches.items()}
    ws.prepare(kinds, caches=caches[(q, q)], max_pages=max(b.page_table.shape[1] for b in batches.values()),
               shapes=tuple(batches), pre_norm_bf16=ends)
    metas = {
        shape: {i: dict(b.meta(*caches[shape][i]), cos_sin=cos_sin)
                for i in kinds}
        for shape, b in batches.items()
    }
    streams = {shape: torch.empty_like(b.h) for shape, b in batches.items()}

    def step(shape):
        streams[shape].copy_(batches[shape].h)
        return [
            _bits(t) for t in _adapter_step(ws, kinds, streams[shape], batches[shape].a, metas[shape], pre_norm=ends)
        ]

    return SimpleNamespace(cpu_group=cpu_group, ws=ws, kinds=kinds, batches=batches, metas=metas, streams=streams,
                           step=step, pre_norm=ends)


def _mixed_worker(rank, world, port, ends=False):
    s = _mixed_steps(rank, world, port, ends)
    q = widths.VERIFY_Q
    order = ((q, q), (8, 1), (2 * q, q), (8, 1))
    ref, failures = {}, []
    for shape in order:
        bits = s.step(shape)
        if shape not in ref:
            ref[shape] = bits
        elif not _same(bits, ref[shape]):
            failures.append(f"first round: the second eager {shape} step gives other bits than the first")
    for i in range(2):
        for shape in order:
            if not _same(s.step(shape), ref[shape]):
                failures.append(f"eager round {i}: the {shape} step gives other bits after the other shapes")
    graphs, outs = {}, {}
    for shape in ((q, q), (2 * q, q)):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            s.step(shape)
        torch.cuda.current_stream().wait_stream(side)
        graphs[shape] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[shape]):
            outs[shape] = _adapter_step(s.ws, s.kinds, s.streams[shape], s.batches[shape].a, s.metas[shape],
                                        check=False, pre_norm=s.pre_norm)
    start = int(s.ws.step.item())
    for i in range(4):
        for shape in order:
            if shape in graphs:
                s.streams[shape].copy_(s.batches[shape].h)
                outs[shape][1].zero_()
                graphs[shape].replay()
                torch.cuda.synchronize()
                got = [_bits(t) for t in outs[shape]]
            else:
                got = s.step(shape)
            if not _same(got, ref[shape]):
                failures.append(f"round {i}: the {shape} step ({'replayed' if shape in graphs else 'eager'}) gives "
                                "other bits than its first eager step")
    if int(s.ws.step.item()) != start + 4 * len(order):
        failures.append(f"the step counter moved from {start} to {int(s.ws.step.item())} in {4 * len(order)} steps")
    del graphs
    for start in (2**25 - 2, 2**31 - 2):
        # Across the int32 wrap of step * 64 (the tag) and of the step counter itself.
        s.ws.step.fill_(start)
        for shape in order:
            if not _same(s.step(shape), ref[shape]):
                failures.append(f"the {shape} step after {start} gives other bits")
        want = (start + len(order) + 2**31) % 2**32 - 2**31
        if int(s.ws.step.item()) != want:
            failures.append(
                f"the counter is {int(s.ws.step.item())} after {len(order)} steps from {start}, want {want}")
    _finish(s.ws, s.cpu_group, failures, "verify and decode steps")


@requires_tp8
@pytest.mark.parametrize("ends", _ENDS)
def test_verify_graph_replay(ends):
    """Verify steps of 1 and 2 requests alternate with decode steps of 8 rows in one prepared workspace (a sliding and
    a full layer, adapter hand-offs; ``ends``: :func:`_ends`, whose BF16 expert layers 0 and 61 run the verify steps
    too, 61 with the final norm): every step gives the bits of its first eager step, whether it runs eagerly or as a
    replayed CUDA graph, and also across the int32 wraps of the launch tag and of the step counter."""
    _spawn(_mixed_worker, _WORLD, ends, timeout_s=1800)
