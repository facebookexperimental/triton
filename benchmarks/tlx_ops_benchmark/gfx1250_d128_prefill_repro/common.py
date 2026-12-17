"""Shapes, seeded inputs, guard bands, reference rows and graph timing shared by the TLX and asm benches.

The call is one head-128 paged causal prefill attention launch with 16 query heads and 2 KV heads (GQA 8), pages of
64 tokens and the shuffled BF16 KV cache layout:
  q        [T, 16, 128] bf16, already multiplied by softmax_scale * log2(e) (softmax_scale = 1/sqrt(128))
  k_cache  [P, 2, 16, 64, 8] bf16: element (p, h, a, s, e) = K[token s of page p, head h, dim 8a + e]
  v_cache  [P, 2, 8, 128, 8] bf16: element (p, h, j, d, e) = V[token 8j + e of page p, head h, dim d]
  cu_q [S + 1] int32, seq_lens [S] int32 (cached prefix + new tokens), block_table [S, max_pages] int32.
Each sequence's queries are its last q_len tokens (causal over the whole context). Page ids are a seeded random
permutation, so both benches read the same scattered pages.
"""
import collections
import math
import os
import time

import torch

HQ, HKV, D, PAGE = 16, 2, 128, 64
LOG2E = 1.4426950408889634
QSCALE = LOG2E / math.sqrt(D)
SEED = 1234

# name -> [(q_len, cached_prefix)] per sequence
SHAPES = {
    "fresh_2x8k": [(8192, 0), (8192, 0)],
    "fresh_1x16k": [(16384, 0)],
    "4k_on_124k": [(4096, 126976)],
    "8k_on_120k": [(8192, 122880)],
    "16k_on_112k": [(16384, 114688)],
}


def parse_shapes(args):
    names = list(args) or list(SHAPES)
    bad = [n for n in names if n not in SHAPES]
    assert not bad, f"unknown shapes {bad}; known: {list(SHAPES)}"
    return names


class Guard:
    """With REPRO_GUARD=N, each buffer sits between two N-byte bands of 0x5A and check() lists any band a kernel
    wrote; REPRO_GUARD=0 (default) allocates plainly."""

    def __init__(self, device="cuda"):
        self.nb = int(os.environ.get("REPRO_GUARD", "0"))
        self.device = device
        self.bufs = []

    def __call__(self, shape, dtype):
        if not self.nb:
            return torch.empty(shape, dtype=dtype, device=self.device)
        n = torch.Size(shape).numel() * torch.empty(0, dtype=dtype).element_size()
        buf = torch.full((n + 2 * self.nb, ), 0x5A, dtype=torch.uint8, device=self.device)
        self.bufs.append((tuple(shape), str(dtype), buf))
        return buf[self.nb:self.nb + n].view(dtype).view(shape)

    def check(self):
        return [(s, d)
                for s, d, b in self.bufs
                if not (bool((b[:self.nb] == 0x5A).all()) and bool((b[-self.nb:] == 0x5A).all()))]


def problem(name, guard):
    """Seeded inputs of one shape (identical on both sides) and the output buffer (filled with NaN)."""
    seqs = SHAPES[name]
    g = torch.Generator(device="cpu").manual_seed(SEED)
    T = sum(q for q, _ in seqs)
    ctx = [q + p for q, p in seqs]
    npg = [(c + PAGE - 1) // PAGE for c in ctx]
    P = sum(npg) + 1
    width = max(npg)
    q = guard((T, HQ, D), torch.bfloat16)
    q.copy_((torch.randn((T, HQ, D), generator=g) * QSCALE).to(torch.bfloat16))
    kc = guard((P, HKV, D // 8, PAGE, 8), torch.bfloat16)
    kc.copy_(torch.randn(kc.shape, generator=g).to(torch.bfloat16))
    vc = guard((P, HKV, PAGE // 8, D, 8), torch.bfloat16)
    vc.copy_(torch.randn(vc.shape, generator=g).to(torch.bfloat16))
    perm = torch.randperm(P, generator=g)
    bt_h = torch.zeros((len(seqs), width), dtype=torch.int32)
    o = 0
    for i, n in enumerate(npg):
        bt_h[i, :n] = perm[o:o + n]
        bt_h[i, n:] = perm[o + n - 1]  # entries past the last page repeat it
        o += n
    bt = guard(bt_h.shape, torch.int32)
    bt.copy_(bt_h)
    cu = guard((len(seqs) + 1, ), torch.int32)
    cu.copy_(torch.tensor([0] + [sum(q for q, _ in seqs[:i + 1]) for i in range(len(seqs))], dtype=torch.int32))
    sl = guard((len(seqs), ), torch.int32)
    sl.copy_(torch.tensor(ctx, dtype=torch.int32))
    out = guard((T, HQ, D), torch.bfloat16)
    out.fill_(float("nan"))
    return dict(name=name, seqs=seqs, T=T, P=P, q=q, kc=kc, vc=vc, bt=bt, cu=cu, sl=sl, out=out,
                max_q=max(q for q, _ in seqs), max_ctx=max(ctx))


def check_extents(pb):
    """Host-side range checks of the index tensors against their buffers (both kernels trust them)."""
    cu, sl, bt = pb["cu"].tolist(), pb["sl"].tolist(), pb["bt"].cpu()
    assert cu[0] == 0 and cu[-1] == pb["T"] and all(a <= b for a, b in zip(cu, cu[1:]))
    for i, c in enumerate(sl):
        assert c >= cu[i + 1] - cu[i] >= 0
        n = (c + PAGE - 1) // PAGE
        assert n <= bt.shape[1] and 0 <= int(bt[i].min()) and int(bt[i].max()) < pb["P"]
    assert pb["q"].numel() * 2 < 2**31 and pb["bt"].numel() * 4 < 2**31


def ref_rows(pb, n=48):
    """fp32 reference for n seeded (token, head) rows: exp2 softmax of the prescaled scores over the causal keys."""
    g = torch.Generator(device="cpu").manual_seed(SEED + 1)
    cu, sl, bt = pb["cu"].tolist(), pb["sl"].tolist(), pb["bt"].cpu()
    rows = []
    for _ in range(n):
        t = int(torch.randint(pb["T"], (1, ), generator=g))
        rows.append((t, int(torch.randint(HQ, (1, ), generator=g))))
    out = []
    for t, h in rows:
        s = max(i for i in range(len(sl)) if cu[i] <= t)
        pos = sl[s] - (cu[s + 1] - cu[s]) + (t - cu[s])  # key position of this query; keys 0..pos are visible
        kh = h // (HQ // HKV)
        pages = bt[s, :pos // PAGE + 1].tolist()
        k = pb["kc"][pages, kh].float().permute(0, 2, 1, 3).reshape(-1, D)[:pos + 1]
        v = pb["vc"][pages, kh].float().permute(0, 1, 3, 2).reshape(-1, D)[:pos + 1]
        sc = k @ pb["q"][t, h].float()
        p = torch.exp2(sc - sc.max())
        out.append(((p @ v) / p.sum()))
    return rows, torch.stack(out)


def time_graph(fn, reps, flush_mb, kernel_name):
    """One CUDA graph of [a read-modify-write of flush_mb MiB] + fn(), 2 s of warm replays, then reps replays under
    the profiler. Returns (objects to keep alive, device us per replay of the kernel whose name contains
    kernel_name, number of its launches per replay)."""
    flush = torch.ones(flush_mb * 262144, device="cuda", dtype=torch.float32) if flush_mb else None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        if flush is not None:
            flush.mul_(1.0)
        fn()
    t0 = time.time()
    while time.time() - t0 < 2.0:
        g.replay()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            g.replay()
        torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and kernel_name in e.name]
    names = collections.Counter(e.name for e in evs)
    assert len(evs) and len(evs) % reps == 0, (kernel_name, len(evs), reps, names)
    return (g, flush), round(sum(e.device_time_total for e in evs) / reps, 1), len(evs) // reps
