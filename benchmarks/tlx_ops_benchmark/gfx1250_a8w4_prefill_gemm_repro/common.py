"""Shared inputs and timing for the gfx1250 A8W4 prefill grouped-GEMM repro (TLX vs FlyDSL).

Problem: one EP8 rank of a top-8-of-256 MoE, H = I = 4096, 32 local experts.
  FC1: A fp8 E4M3 [M, 4096] (E8M0 scale per 32) x W13 mxfp4 [32, 8192, 4096] (gate/up interleaved, shuffle16)
       -> SwiGLU -> fp8 E4M3 [M, 4096] + E8M0 scales (ceil_pow2(amax / 448))
  FC2: A fp8 [M, 4096] + scales x W2 mxfp4 [32, 4096, 4096] (shuffle16) -> bf16 [M, 4096]
M = the slots routed to the 32 local experts (routing.py), rows grouped by expert. Both benches build the same
tokens, routing, quantized activations and weight bytes.
"""
import collections
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from routing import route  # noqa: E402

H = I = 4096
EG, EL, TOPK = 256, 32, 8
SHAPES = [(T, r) for T in (1024, 4096, 8192, 16384) for r in ("uniform", "zipf0.8-hot", "zipf1.2-hot")]


def parse_shapes(args):
    """'T:routing' strings -> [(T, routing)]; empty -> SHAPES."""
    return [(int(s.split(":")[0]), s.split(":")[1]) for s in args] or SHAPES


def weights(device="cuda"):
    """Random A8W4 expert weights in serving's layout, the same bytes in both benches: w13 uint8 [32, 8192, 2048]
    (gate/up row-interleaved, 16x16-shuffled), w13_scale uint8 [32, 256, 4096] (n32k4), w2 uint8 [32, 4096, 2048],
    w2_scale uint8 [32, 128, 4096]. Any byte is a valid E2M1 pair; scales in [118, 122) keep values O(0.1)."""
    g = torch.Generator(device="cpu").manual_seed(1216)

    def rb(*s):
        return torch.randint(0, 256, s, dtype=torch.uint8, generator=g)

    def rs(*s):
        return torch.randint(118, 122, s, dtype=torch.uint8, generator=g)

    return tuple(
        t.to(device) for t in (rb(EL, 2 * I, H // 2), rs(EL, 2 * I // 32, H), rb(EL, H, I // 2), rs(EL, H // 32, I)))


def tokens(T, routing, device="cuda"):
    """bf16 x [T, 4096] (randn, seed 7) and global expert ids [T, 8] (local = 0..31)."""
    ids = torch.tensor(route(T, routing), device=device, dtype=torch.int32)
    x = torch.randn((T, H), device=device, dtype=torch.bfloat16,
                    generator=torch.Generator(device=device).manual_seed(7))
    return x, ids


def quant_mxfp8_roundup(x):
    """Serving's RoundUp MXFP8: per 32 values, E8M0 e = ceil_pow2(amax * (1/448)) (biased), q = x * 2^(127 - e) in
    E4M3. Returns (q float8_e4m3fn [R, C], e uint8 [R, C / 32])."""
    v = x.float().reshape(x.shape[0], -1, 32)
    bits = (v.abs().amax(-1) * torch.tensor(1.0 / 448.0, dtype=torch.float32)).view(torch.int32)
    e = (bits >> 23) & 0xFF
    e = e + ((e < 0xFF) & ((bits & 0x7FFFFF) != 0)).to(torch.int32)
    q = (v * torch.exp2((127 - e).float())[..., None]).reshape(x.shape).to(torch.float8_e4m3fn)
    return q, e.to(torch.uint8)


def problem(T, routing):
    """Quantized tokens and the local slots in expert order (slot order within an expert): (xq, xs, tok, counts),
    tok[i] = the token row of the i-th local slot."""
    x, ids = tokens(T, routing)
    xq, xs = quant_mxfp8_roundup(x)
    flat = ids.flatten().long()
    slots = torch.nonzero(flat < EL).flatten()
    slots = slots[torch.argsort(flat[slots] * flat.numel() + slots)]
    counts = torch.bincount(flat[slots], minlength=EL)
    return xq, xs, slots // TOPK, counts


def shape_stats(counts):
    c = sorted(counts.tolist())
    return dict(M=sum(c), e_min=c[0], e_med=c[len(c) // 2], e_max=c[-1])


class Guard:
    """With REPRO_GUARD=N, each buffer sits between two N-byte bands of 0x5A and check() lists any band a kernel
    wrote; REPRO_GUARD=0 (default) allocates plainly."""

    def __init__(self, device="cuda"):
        self.nb = int(os.environ.get("REPRO_GUARD", "0"))
        self.device = device
        self.bufs = []

    def __call__(self, shape, dtype, fill=None):
        if not self.nb:
            t = torch.empty(shape, dtype=dtype, device=self.device)
        else:
            n = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()
            buf = torch.full((n + 2 * self.nb, ), 0x5A, dtype=torch.uint8, device=self.device)
            self.bufs.append((tuple(shape), str(dtype), buf))
            t = buf[self.nb:self.nb + n].view(dtype).view(shape)
        if fill is not None:
            t.view(torch.uint8).fill_(fill)
        return t

    def check(self):
        return [(s, d)
                for s, d, b in self.bufs
                if not (bool((b[:self.nb] == 0x5A).all()) and bool((b[-self.nb:] == 0x5A).all()))]


def time_graph(fns, reps, flush_mb, label):
    """One CUDA graph of [a read-modify-write of flush_mb MiB] + fns, 2 s of warm replays, then reps replays timed
    with events and reps replays under the profiler. label(name, i) names the i-th kernel launch of a replay.
    Returns (objects to keep alive, us per replay without the flush, {label: device us per replay})."""
    flush = torch.ones(flush_mb * 262144, device="cuda", dtype=torch.float32) if flush_mb else None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        if flush is not None:
            flush.mul_(1.0)
        for f in fns:
            f()
    t0 = time.time()
    while time.time() - t0 < 2.0:
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    e1.synchronize()
    total = e0.elapsed_time(e1) * 1000 / reps
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
    evs = sorted((e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA),
                 key=lambda e: e.time_range.start)
    flush_us = sum(e.device_time_total for e in evs if "MulFunctor" in e.name) / reps
    evs = [e for e in evs if "MulFunctor" not in e.name]
    per_replay = len(evs) // reps
    assert per_replay * reps == len(evs), (len(evs), reps)
    per = collections.Counter()
    for j, e in enumerate(evs):
        per[label(e.name, j % per_replay)] += e.device_time_total
    k = {n: round(v / reps, 2) for n, v in per.items()}
    return (g, flush), round(total - flush_us, 1), k
