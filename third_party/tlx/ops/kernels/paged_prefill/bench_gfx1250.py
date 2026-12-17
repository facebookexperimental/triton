"""Reproducible gfx1250 paged prefill benchmark: TLX packed kernels, optional AITER baseline, compiler A/B.

Every shape builds BF16 Q and AITER's shuffled page-64 K/V cache, checks each provider against an FP64 reference on
sampled rows, then times CUDA-graph replays. One 8192^3 BF16 GEMM runs before every replay: back-to-back attention
launches lower the gfx1250 clock, while the GEMMs between them keep it near what a model forward sees. Providers
alternate order every round; the first two rounds are discarded and the median is reported.

Examples:
    # head 128, 16 query / 2 KV heads: global 2 x 8K and 4K on a 124K prefix, window 2047 2 x 8K and 16K on 112K
    python bench_gfx1250.py --head-dim 128 --preset d128
    # head 64: both packed kernels, the tuned one and facebookexperimental/triton#5674's
    python bench_gfx1250.py --head-dim 64 --preset d64 --providers tlx_tuned,tlx_5674
    # compiler A/B: run once as is and once with the VA_VDST WAR bound disabled (separate processes)
    python bench_gfx1250.py --head-dim 128 --preset d128 --llvm-cl-opts \
        amdgpu-va-vdst-war-ordered-xdl=false,amdgpu-va-vdst-class-bound=false
    # AITER baseline (needs `aiter` importable)
    python bench_gfx1250.py --head-dim 128 --preset d128 --providers tlx,aiter

Shapes are 'query_rows,cached_prefix' per sequence, ';'-separated.
"""

import argparse
import math
import os
import statistics
import tempfile

PRESETS = {
    "d128": [("8192,0;8192,0", 0), ("4096,126976", 0), ("8192,0;8192,0", 2047), ("16384,114688", 2047)],
    "d64": [("2048,0;2048,0;2048,0;2048,0", 0), ("16384,0", 0), ("4096,126976", 0), ("8192,0;8192,0", 2048),
            ("16384,114688", 2048)],
}
LOG2E = 1.4426950408889634


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--head-dim", type=int, choices=(64, 128), default=128)
    p.add_argument("--q-heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--preset", choices=sorted(PRESETS))
    p.add_argument("--seqs", action="append", default=[], help="'rows,prefix;...' (repeatable)")
    p.add_argument("--window", type=int, default=0, help="window for --seqs shapes, keys including the row")
    p.add_argument("--providers", default="tlx", help="tlx, tlx_tuned, tlx_5674 (head 64), aiter")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--check-rows", type=int, default=64, help="reference rows at each end of every sequence")
    p.add_argument("--llvm-cl-opts", default="", help="extra LLVM options for every compile, 'name=value,...'")
    return p.parse_args()


def add_llvm_options(opts):
    # Extra LLVM options are not part of Triton's cache key, so compile into a private cache.
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="tlx_bench_cache_")
    from triton.backends.amd import compiler

    base = compiler.get_llvm_flags
    compiler.get_llvm_flags = lambda options: base(options) + [o.strip() for o in opts.split(",") if o.strip()]


def make_case(seqs, q_heads, kv_heads, dim, device):
    import torch
    import triton

    gen = torch.Generator(device=device).manual_seed(1234)
    tokens = sum(s for s, _ in seqs)
    q = torch.randn((tokens, q_heads, dim), generator=gen, device=device).to(torch.bfloat16)
    pages = [triton.cdiv(s + p, 64) for s, p in seqs]
    blocks = sum(pages) + 1
    k = torch.randn((blocks, 64, kv_heads, dim), generator=gen, device=device).to(torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.zeros((len(seqs), max(pages)), dtype=torch.int32, device=device)
    order = torch.randperm(blocks - 1, generator=torch.Generator().manual_seed(7)).to(device=device,
                                                                                      dtype=torch.int32) + 1
    used = 0
    for b, n in enumerate(pages):
        table[b, :n] = order[used:used + n]
        used += n
    x = 16 // q.element_size()
    kp = k.reshape(blocks, 64, kv_heads, dim // x, x).permute(0, 2, 3, 1, 4).contiguous()
    vp = v.reshape(blocks, 64 // x, x, kv_heads, dim).permute(0, 3, 1, 4, 2).contiguous()
    cu = torch.tensor([0] + [sum(s for s, _ in seqs[:i + 1]) for i in range(len(seqs))], dtype=torch.int32,
                      device=device)
    lengths = torch.tensor([s + p for s, p in seqs], dtype=torch.int32, device=device)
    return dict(q=q, k=k, v=v, kp=kp, vp=vp, table=table, cu=cu, lengths=lengths, max_q=max(s for s, _ in seqs),
                max_k=table.shape[1] * 64)


def provider(name, case, window, dim):
    import torch
    from triton.tlx.ops import paged_attention_prefill

    scale = dim**-0.5
    ws = (window - 1, 0) if window else (-1, -1)
    c = case
    if name == "aiter":
        from aiter.ops.triton.attention.unified_attention import unified_attention

        return lambda out: unified_attention(c["q"], c["kp"], c["vp"], out, c["cu"], c["max_q"], c["lengths"], c[
            "max_k"], scale, True, ws, c["table"], 0, None, None, None, shuffled_kv_cache=True, backend="gluon")
    if name in ("tlx_tuned", "tlx_5674"):
        assert dim == 64, "the two packed kernels are head-64 kernels"
        from triton.tlx.ops.kernels.paged_prefill import gfx1250

        def call(out, tuned=name == "tlx_tuned"):
            saved = gfx1250._use_tuned
            gfx1250._use_tuned = lambda *args: tuned
            try:
                paged_attention_prefill(c["q"], c["kp"], c["vp"], out, c["cu"], c["max_q"], c["lengths"], c["max_k"],
                                        scale, True, ws, c["table"], 0, None, None, None, shuffled_kv_cache=True)
            finally:
                gfx1250._use_tuned = saved

        return call
    assert name == "tlx", name
    if dim == 128:
        # Q pre-multiplied by softmax_scale * log2(e) once, as callers that use AITER's q_prescaled convention do.
        qs = (c["q"].float() * (scale * LOG2E)).to(torch.bfloat16)
        return lambda out: paged_attention_prefill(qs, c["kp"], c["vp"], out, c["cu"], c["max_q"], c["lengths"], c[
            "max_k"], scale, True, ws, c["table"], 0, None, None, None, shuffled_kv_cache=True, q_prescaled=True)
    return lambda out: paged_attention_prefill(c["q"], c["kp"], c["vp"], out, c["cu"], c["max_q"], c["lengths"], c[
        "max_k"], scale, True, ws, c["table"], 0, None, None, None, shuffled_kv_cache=True)


def check(case, seqs, window, dim, out, rows):
    """Worst absolute error and relative RMS error against FP64 on the first and last `rows` rows of each sequence."""
    import torch

    c = case
    kvh = c["k"].shape[2]
    group = c["q"].shape[1] // kvh
    worst, err2, ref2, start = 0.0, 0.0, 0.0, 0
    for b, (s, p) in enumerate(seqs):
        sk = s + p
        kk = c["k"][c["table"][b].long()].reshape(-1, kvh, dim)[:sk].double()
        vv = c["v"][c["table"][b].long()].reshape(-1, kvh, dim)[:sk].double()
        r = torch.arange(s, device=out.device)
        if s > 2 * rows:
            r = torch.cat([r[:rows], r[-rows:]])
        keys = torch.arange(sk, device=out.device)
        for h in range(c["q"].shape[1]):
            sc = c["q"][start + r, h].double() @ kk[:, h // group].T * dim**-0.5
            end = r[:, None] + p
            m = keys[None, :] <= end
            if window:
                m &= keys[None, :] > end - window
            ref = sc.masked_fill(~m, -float("inf")).softmax(-1) @ vv[:, h // group]
            got = out[start + r, h].double()
            worst = max(worst, (got - ref).abs().max().item())
            err2 += (got - ref).square().sum().item()
            ref2 += ref.square().sum().item()
        start += s
    return worst, math.sqrt(err2 / max(ref2, 1e-30))


def bench(fns, outs, rounds):
    import torch

    ga = torch.randn(8192, 8192, device=outs[0].device, dtype=torch.bfloat16)
    gb = torch.randn_like(ga)
    graphs = []
    for fn, out in zip(fns, outs):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn(out)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn(out)
        graphs.append(graph)
    times = [[] for _ in fns]
    order = list(range(len(fns)))
    for r in range(rounds + 2):
        for i in (order if r % 2 == 0 else order[::-1]):
            ga @ gb
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[i].replay()
            end.record()
            torch.cuda.synchronize()
            if r >= 2:
                times[i].append(start.elapsed_time(end) * 1000)
    return [statistics.median(t) for t in times]


def main():
    args = parse_args()
    if args.llvm_cl_opts:
        add_llvm_options(args.llvm_cl_opts)
    import torch

    device = torch.device("cuda")
    shapes = list(PRESETS[args.preset]) if args.preset else []
    shapes += [(s, args.window) for s in args.seqs]
    names = [n.strip() for n in args.providers.split(",") if n.strip()]
    print(f"# {torch.cuda.get_device_name(device)}, head {args.head_dim}, {args.q_heads} query / {args.kv_heads} KV "
          f"heads, BF16, shuffled page-64 cache, llvm options '{args.llvm_cl_opts}'")
    print("shape | window | " + " | ".join(f"{n} us" for n in names) + " | max abs err | rel rms err")
    for spec, window in shapes:
        seqs = [tuple(map(int, s.split(","))) for s in spec.split(";")]
        case = make_case(seqs, args.q_heads, args.kv_heads, args.head_dim, device)
        fns = [provider(n, case, window, args.head_dim) for n in names]
        outs = [torch.full_like(case["q"], float("nan")) for _ in names]
        errors = []
        for fn, out in zip(fns, outs):
            fn(out)
            torch.cuda.synchronize()
            errors.append(check(case, seqs, window, args.head_dim, out, args.check_rows))
        times = bench(fns, outs, args.rounds)
        err = " / ".join(f"{e[0]:.4f}" for e in errors)
        rms = " / ".join(f"{e[1]:.5f}" for e in errors)
        print(f"{spec} | {window} | " + " | ".join(f"{t:.1f}" for t in times) + f" | {err} | {rms}", flush=True)


if __name__ == "__main__":
    main()
