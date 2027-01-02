"""Tensor-parallel decoder layers, ordinary PyTorch code: stock Inductor + RCCL against TorchTLX Next (gfx950).

Prefill of one sequence. The shapes of ``llama70b`` derive from Llama 3.3 70B; ``gated`` adds what other dense decoders
have: a sliding window, an output gate, sandwich norms and few key/value heads. Weights are synthetic. Two forms of the
stock code are timed, because which one is faster depends on the length: tensor parallel (an all-reduce after each
sublayer) and sequence parallel (a reduce-scatter after it and an all-gather before the next).

One process drives one GPU::

    python python/test/torchtlx_benchmark/bench_tensor_parallel_decoder.py [--tokens 2048 8192] [--gpus 8] [--layers 4]
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import statistics
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

BF16 = torch.bfloat16


@dataclasses.dataclass(frozen=True)
class Shape:
    hidden: int
    heads: int
    kv_heads: int
    ffn: int
    window: int = 0  # of every other layer; 0: all layers are global
    gate: bool = False
    post_norm: bool = False
    head_dim: int = 128


SHAPES = {
    "llama70b": Shape(8192, 64, 8, 28672),
    "gated": Shape(6656, 32, 2, 19968, window=2048, gate=True, post_norm=True),
}


def _rmsnorm(x, scale=None):
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5)
    return (y if scale is None else y * scale).to(x.dtype)


def _rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return (x * cos + torch.cat((-b, a), -1) * sin).to(x.dtype)


class Decoder(torch.nn.Module):

    def __init__(self, s: Shape, layers: int, tokens: int, rank: int, world: int):
        super().__init__()
        self.s, self.layers, self.rank, self.world = s, layers, rank, world
        self.heads, self.kv = s.heads // world, max(1, s.kv_heads // world)
        shared, own = (torch.Generator("cuda").manual_seed(seed) for seed in (0, rank + 1))

        def weight(out, inp, gen=own):
            return torch.nn.Parameter(
                torch.randn(out, inp, dtype=BF16, device="cuda", generator=gen) / inp**0.5, requires_grad=False)

        q, kv, ffn = self.heads * s.head_dim, self.kv * s.head_dim, s.ffn // world
        sizes = {
            "q": (q, s.hidden), "k": (kv, s.hidden), "v": (kv, s.hidden), "o": (s.hidden, q), "gate": (ffn, s.hidden),
            "up": (ffn, s.hidden), "down": (s.hidden, ffn)
        }
        if s.gate:
            sizes["out_gate"] = (q, s.hidden)
        self.w = torch.nn.ModuleList(
            torch.nn.ParameterDict({k: weight(*v)
                                    for k, v in sizes.items()})
            for _ in range(layers))
        self.norms = torch.nn.Parameter(
            torch.rand(layers, 4, s.hidden, device="cuda", generator=shared) + 0.5, requires_grad=False)
        angle = torch.outer(torch.arange(tokens), 10000.0**(-torch.arange(0, s.head_dim, 2) / s.head_dim))
        angle = torch.cat((angle, angle), -1)
        self.cos, self.sin = angle.cos().to("cuda"), angle.sin().to("cuda")
        self.group = dist.group.WORLD.group_name

    def attention(self, x, w, window):
        n, d = x.shape[0], self.s.head_dim
        q = F.linear(x, w["q"]).view(1, n, self.heads, d).transpose(1, 2)
        k, v = (F.linear(x, w[i]).view(1, n, self.kv, d).transpose(1, 2) for i in "kv")
        q, k = (_rotate(z, self.cos, self.sin) for z in (q, k))
        k, v = (z[:, :, None].expand(1, self.kv, self.heads // self.kv, n, d).reshape(1, self.heads, n, d)
                for z in (k, v))
        mask = None
        if window and window < n:
            i = torch.arange(n, device=x.device)
            ago = i[:, None] - i
            mask = (ago >= 0) & (ago < window)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        a = a.transpose(1, 2).reshape(n, -1)
        if self.s.gate:
            a = torch.sigmoid(F.linear(x, w["out_gate"])) * a
        return F.linear(a, w["o"])

    def forward(self, h, sequence_parallel: bool):
        c10d, group, world = torch.ops._c10d_functional, self.group, self.world

        def gather(x):
            return c10d.wait_tensor(c10d.all_gather_into_tensor(x, world, group)) if sequence_parallel else x

        def total(x):
            if sequence_parallel:
                return c10d.wait_tensor(c10d.reduce_scatter_tensor(x, "sum", world, group))
            return c10d.wait_tensor(c10d.all_reduce(x, "sum", group))

        if sequence_parallel:
            h = h.chunk(world)[self.rank]
        for i in range(self.layers):
            w, norm = self.w[i], self.norms[i]
            y = total(self.attention(gather(_rmsnorm(h, norm[0])), w, self.s.window if i % 2 else 0))
            h = h + (_rmsnorm(y, norm[1]) if self.s.post_norm else y)
            x = gather(_rmsnorm(h, norm[2]))
            y = total(F.linear(F.silu(F.linear(x, w["gate"])) * F.linear(x, w["up"]), w["down"]))
            h = h + (_rmsnorm(y, norm[3]) if self.s.post_norm else y)
        return gather(h)


def _time(fn, rounds: int) -> float:
    """Median milliseconds of a call on the slowest rank."""
    times = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t = torch.tensor(time.perf_counter() - start, dtype=torch.float64, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        times.append(t.item() * 1e3)
    return statistics.median(times)


def _worker(rank: int, init: str, args: argparse.Namespace) -> None:
    import triton.language.extra.tlx.inductor.registry  # noqa: F401  registers the passes
    from triton.language.extra.tlx.inductor import tlx_config

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init}", rank=rank, world_size=args.gpus)
    arms = {
        "stock, tensor parallel": (False, False), "stock, sequence parallel": (True, False), "torchTLX Next":
        (False, True)
    }
    for name in args.shape:
        for tokens in args.tokens:
            torch._dynamo.reset()
            model = Decoder(SHAPES[name], args.layers, tokens, rank, args.gpus)
            h = torch.randn(tokens, SHAPES[name].hidden, dtype=BF16, device="cuda",
                            generator=torch.Generator("cuda").manual_seed(0))
            fns, outs, build = {}, {}, {}
            with torch.no_grad():
                for arm, (sequence_parallel, on) in arms.items():
                    start = time.perf_counter()
                    with tlx_config.patch(next_autofuse=on, next_attention=on, next_shard_rows=on):
                        torch._dynamo.reset()
                        fn = torch.compile(model.forward, dynamic=False,
                                           options={"triton.tlx_mode": "allow" if on else None})
                        outs[arm] = [fn(h, sequence_parallel) for _ in range(2)][-1].float()
                    fns[arm], build[arm] = (lambda fn=fn, sp=sequence_parallel: fn(h, sp)), time.perf_counter() - start
                want = outs["stock, tensor parallel"]
                ms = {arm: [] for arm in arms}
                for _ in range(3):
                    for arm, fn in fns.items():
                        ms[arm].append(_time(fn, args.rounds))
            best = min(statistics.median(ms[arm]) for arm in arms if arm.startswith("stock"))
            if rank == 0:
                print(f"{name}, {tokens} tokens, {args.layers} layers, {args.gpus} GPUs")
                for arm in arms:
                    t = statistics.median(ms[arm])
                    error = ((outs[arm] - want).norm() / want.norm()).item()
                    print(f"  {arm:<26} {t:8.2f} ms  {best / t:5.2f}x  error {error:.1e}  compile {build[arm]:.0f} s",
                          flush=True)
            del model, fns, outs, want
            torch.cuda.empty_cache()
    dist.barrier()
    os._exit(0)  # no collective teardown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--shape", nargs="+", choices=sorted(SHAPES), default=sorted(SHAPES))
    parser.add_argument("--tokens", nargs="+", type=int, default=[2048, 8192])
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(_worker, args=(os.path.join(d, "pg"), args), nprocs=args.gpus, start_method="spawn")


if __name__ == "__main__":
    main()
