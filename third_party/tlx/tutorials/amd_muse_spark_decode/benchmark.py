"""Run the Muse Spark Open decode tutorial on eight local MI350X GPUs.

From the repository root:
    torchrun --standalone --nproc-per-node=8 -m \
        third_party.tlx.tutorials.amd_muse_spark_decode.benchmark --mode correctness
"""

import argparse
import csv
import math
import os
import statistics
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from triton import knobs
from triton.tlx.ops import muse_decode_monokernel, muse_decode_monokernel_workspace
from triton.tlx.ops.kernels.megakernel.muse_decode_layer.gfx950 import _Weights
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.packing import LayerWeights

from .fixtures import logical_weights, make_batch, make_verify_batch, mark_sliding_window_edges
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.muse_spark import layer
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.plan import launch_tag
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.peer import WORLD, topology_issue
from .reference import attention, attention_residual, cache_reference, expert_reference, ffn_tail, layer_reference
from .reference import moe_input_reference, pool_accumulation_reference, pool_reference, rank_gather, route_reference
from .runtime import WINDOW
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950._runner import MAX_Q_LEN as VERIFY_ROWS
from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950._runner import WIDTHS


def fp8_distance(actual, expected):
    """Count e4m3fn steps between finite encodings, treating both signed zeros as zero."""

    def ordered(bits):
        magnitude = (bits & 127).to(torch.int16)
        return torch.where(bits < 128, magnitude, -magnitude)

    return (ordered(actual) - ordered(expected)).abs()


def bf16_distance(actual, expected):
    """Count representable BF16 steps, treating both signed zeros as zero."""

    def ordered(tensor):
        bits = tensor.view(torch.int16).int()
        magnitude = bits & 0x7FFF
        return torch.where(bits < 0, -magnitude, magnitude)

    return (ordered(actual) - ordered(expected)).abs()


def compare_cache(actual, expected, previous, slots, exact):
    actual = actual.view(torch.uint8)
    unchanged = torch.ones(actual.shape[0], dtype=torch.bool, device=actual.device)
    unchanged[slots] = False
    torch.testing.assert_close(actual[unchanged], previous[unchanged], rtol=0, atol=0)
    written = actual[slots]
    assert ((written & 127) < 127).all().item(), "cache write contains an FP8 NaN"
    # The source checker allows one FP8 step at a BF16 rounding tie.
    bound = 0 if exact else 1
    distance = fp8_distance(written, expected)
    assert distance.amax().item() <= bound, f"{(distance > bound).sum().item()} bytes exceeded {bound} FP8 ULP"


def mailbox_snapshot(scratch, step, full, rows, chain=1):
    multi = layer.served_multi_req(full, rows, chain)
    plan = layer.layer_plan(full, rows, chain, True, False, False, multi)
    tag = launch_tag(step.item(), 1)
    bad_tags = []

    row_offsets = torch.arange(rows, device=scratch.device)[:, None] * plan.row_pairs

    def pairs(region, count):
        start = plan.offset(region)
        if plan.is_peer(region):
            start += plan.peer_copy(region)  # The tutorial uses layer-parity slot 1.
        return scratch[row_offsets + start + torch.arange(count, device=scratch.device)]

    def read(region, count, dtype):
        words = pairs(region, count)
        if not (((words >> 32) & 0xFFFFFFFF) == tag).all().item():
            bad_tags.append(region)
        return words.to(torch.int32).contiguous().view(dtype)

    def plain(region, count, dtype=torch.float32):
        start = plan.offset(region)
        if plan.is_peer(region):
            start += plan.peer_copy(region)
        words = scratch.view(torch.int32)[2 * (row_offsets + start) + torch.arange(count, device=scratch.device)]
        return words.contiguous().view(dtype)

    splits = layer.attn_splits(full, rows, multi)
    request_flags = pairs("pflag", 2 * splits)[::chain]
    # Each attention task publishes its flag on the first row of the request.
    flags = request_flags.repeat_interleave(chain, dim=0).reshape(rows, 2, splits).transpose(1, 2)
    live = (((flags >> 32) & 0xFFFFFFFF) == tag).repeat_interleave(8, dim=-1)
    if not live.any(dim=1).all().item():
        bad_tags.append("pflag")
    lse = plain("lse", splits * 16).reshape(rows, splits, 16).masked_fill(~live, float("-inf"))
    partial = plain("part", splits * 1024).reshape(rows, splits, 16, 64).masked_fill(~live[..., None], 0)
    attention = ((lse * math.log(2.0)).softmax(dim=1)[..., None] * partial).sum(dim=1).bfloat16()
    route = read("route", 16, torch.int32)
    read("xflag", WORLD * 8, torch.int32)
    parts = read("rr", WORLD * 8 * 256, torch.bfloat16).reshape(rows, WORLD, 8, 512)
    experts = torch.zeros_like(parts[:, 0], dtype=torch.float32)
    for part in parts.unbind(1):
        experts.add_(part)
    return {
        "attention": attention,
        "z": read("z", 512, torch.bfloat16),
        "hp": read("hp", 1024, torch.float32),
        "xin": plain("xin", 8192 // 2, torch.bfloat16),
        "pooled": read("cg", 4096 // 2, torch.bfloat16),
        "ids": route[:, :8].long(),
        "weights": route[:, 8:].contiguous().view(torch.float32),
        "experts": experts.bfloat16().float(),
    }, bad_tags


def error_stats(actual, expected, group_width):
    """Row error, magnitude ULPs and the concentration of squared residuals."""
    mantissa = 7 if expected.dtype == torch.bfloat16 else 23
    actual, expected = actual.double(), expected.double()
    finite = torch.isfinite(actual).all() & torch.isfinite(expected).all()
    if not finite.item():
        return {"finite": False, "relative_l2": float("inf")}
    diff = actual - expected
    reference_norm = expected.norm(dim=-1).clamp_min(1e-6)
    rel = diff.norm(dim=-1) / reference_norm
    magnitude = torch.maximum(actual.abs(), expected.abs()).clamp_min(2.0**-126)
    cosines = torch.nn.functional.cosine_similarity(actual, expected, dim=-1)
    both_zero = (actual.norm(dim=-1) == 0) & (expected.norm(dim=-1) == 0)
    return {
        "finite":
        True,
        "relative_l2":
        rel.max().item(),
        "cosine":
        torch.where(both_zero, 1.0, cosines).min().item(),
        "max_abs":
        diff.abs().amax().item(),
        "top16_sq_share": (diff.square().topk(min(16, diff.shape[-1]), dim=-1).values.sum(-1) /
                           diff.square().sum(-1).clamp_min(1e-30)).amax().item(),
        "largest_group_sq_share":
        (diff.square().reshape(-1, diff.shape[-1] // group_width, group_width).sum(-1).amax(-1) /
         diff.square().sum(-1).reshape(-1).clamp_min(1e-30)).amax().item(),
        "max_ulp": (diff.abs() / torch.exp2(magnitude.log2().floor() - mantissa)).amax().item(),
    }


def prepare_case(workspace, packed, batch, *, q_len):
    workspace.prepare({1: packed}, caches={1: (batch.k_cache, batch.v_cache)}, max_pages=batch.page_table.shape[1],
                      shapes=((len(batch.lengths), q_len), ))


def launch(workspace, packed, batch, h_out, a_out, *, q_len=1, cos_sin):
    """One public op launch and its automatic mailbox generation advance."""
    muse_decode_monokernel(
        batch.a,
        batch.h_owned,
        packed,
        workspace,
        1,
        positions=None,
        seq_lens=batch.seq_len[q_len - 1::q_len].contiguous(),
        k_cache=batch.k_cache,
        v_cache=batch.v_cache,
        page_table=batch.page_table[::q_len],
        cache_loc=batch.slots,
        q_len=q_len,
        cos_sin=cos_sin,
        out=a_out,
        new_stream=h_out,
    )


def check_case(runner, rank, full, batch, logical, packed, group, *, exact=False, replay=True, diagnostics_dir=None,
               q_len=1):
    h_out, a_out = torch.empty_like(batch.h), torch.empty_like(batch.a)
    before_k, before_v = (t.view(torch.uint8).clone() for t in (batch.k_cache, batch.v_cache))
    slots = batch.slots.long()
    width = len(batch.lengths)
    kind = "full" if full else "sliding"
    cell = "tie" if exact else f"d{width}-{kind}" if q_len == 1 else f"v{width // q_len}x{q_len}-{kind}"
    cell_cosines = []
    prepare_case(runner, packed, batch, q_len=q_len)

    def call():
        launch(runner, packed, batch, h_out, a_out, q_len=q_len, cos_sin=logical["cos_sin"])

    def compare_close(label, check, failures):
        try:
            check()
        except AssertionError as exc:
            failures.append(f"{label}: {exc}")

    def outputs():
        return h_out.clone(), a_out.clone(), batch.k_cache.view(torch.uint8)[slots], batch.v_cache.view(
            torch.uint8)[slots]

    def verify(mode, eager=None, *, triton_launches=None):
        ref_k = before_k.clone().view(batch.k_cache.dtype)
        ref_v = before_v.clone().view(batch.v_cache.dtype)
        trace = {}
        exp_h, exp_a, exp_ids = layer_reference(
            logical,
            batch.h,
            batch.a,
            batch.lengths,
            batch.slots,
            batch.page_table,
            ref_k,
            ref_v,
            rank=rank,
            full=full,
            trace=trace,
        )
        actual, bad_tags = mailbox_snapshot(runner.scratch, runner.step - 1, full, width, q_len)
        failures = []
        if triton_launches is not None and triton_launches != [layer.tlx_muse_spark_layer_gfx950.__name__]:
            failures.append(f"expected exactly one fused layer launch, saw {triton_launches}")
        if bad_tags:
            failures.append(f"unexpected mailbox tags: {bad_tags}")
        valid_ids = ((actual["ids"] >= 0) & (actual["ids"] < logical["w13"].shape[0])).all().item()
        usable = torch.tensor(int(valid_ids), dtype=torch.int32)
        dist.all_reduce(usable, op=dist.ReduceOp.MIN, group=group)
        output_stats = [error_stats(got, wanted, 1024) for got, wanted in ((h_out, exp_h), (a_out, exp_a))]
        expected = {"hp": attention_residual(logical, actual["z"], batch.h, rank=rank)}
        # The independent attention equations use the launch's Q/K norm
        # and RoPE rounding points for the per-head bound.
        expected["z"] = attention(
            logical,
            batch.a,
            batch.lengths,
            slots,
            batch.page_table,
            ref_k,
            ref_v,
            full=full,
            window=WINDOW,
            trace=expected,
            stock_rounding=False,
        )
        diagnostics = {
            "end_to_end_cosine": min(stats.get("cosine", -1.0) for stats in output_stats),
            "attention": error_stats(actual["attention"], expected["attention"], 64),
            "z": error_stats(actual["z"].reshape(width, 16, 64), expected["z"].reshape(width, 16, 64), 64),
            "z_stock": error_stats(actual["z"], trace["z"], 64),
            "actual_ids": actual["ids"].tolist(),
            "reference_ids": exp_ids.tolist(),
        }
        diagnostics["hp"] = error_stats(actual["hp"], expected["hp"], 1024)
        if usable.item():
            residual = torch.cat(rank_gather(actual["hp"]), dim=-1)
            ids, weights = route_reference(logical, residual, rank=rank, round_input=False)
            expected.update(ids=ids, weights=weights)
            diagnostics["forced_reference_ids"] = ids.tolist()
            compare_close("route IDs", lambda: torch.testing.assert_close(actual["ids"], ids, rtol=0, atol=0), failures)
            diagnostics["route_weights"] = error_stats(actual["weights"], weights, 8)
            if diagnostics["route_weights"].get("max_abs", float("inf")) > 1e-6 * weights.abs().amax().item():
                failures.append("route weights exceeded the unrounded-router bound")

            expected["xin"] = moe_input_reference(logical, residual, rank=rank)
            xin_steps = bf16_distance(actual["xin"], expected["xin"])
            diagnostics["xin"] = {"max_bf16_ulp": xin_steps.amax().item()}
            if diagnostics["xin"]["max_bf16_ulp"] > 1 or not torch.isfinite(actual["xin"]).all().item():
                failures.append("xin exceeded 1 BF16 ULP or contained nonfinite values")
            owned = slice(rank * 512, (rank + 1) * 512)
            observed_pooled = actual["pooled"][..., owned]
            expected["pooled"], expected["pool_limit"] = pool_accumulation_reference(
                actual["xin"],
                logical["pool"],
                observed_pooled,
            )
            pool_error = (observed_pooled.double() - expected["pooled"]).abs()
            diagnostics["pooled"] = {
                "max_abs": pool_error.amax().item(),
                "max_fraction_of_bound": (pool_error / expected["pool_limit"]).amax().item(),
            }
            if not (pool_error <= expected["pool_limit"]).all().item():
                failures.append("pooled exceeded the FP32 dot and BF16 rounding bound")

            unconditioned_pool = pool_reference(logical, expected["xin"])
            raw = expert_reference(logical, unconditioned_pool, actual["ids"])[..., owned]
            expected["experts"] = expert_reference(logical, actual["pooled"], actual["ids"])[..., owned].contiguous()
            diff = actual["experts"] - expected["experts"]
            diagnostics["experts"] = error_stats(actual["experts"], expected["experts"].bfloat16(), 512)
            diagnostics["experts_unconditioned"] = error_stats(actual["experts"], raw.bfloat16(), 512)
            diagnostics["expert_sq_error_by_pick"] = diff.square().sum(dim=-1).tolist()

            experts = torch.cat(rank_gather(actual["experts"]), dim=-1)
            tail_h, tail_a = ffn_tail(logical, residual, experts, actual["weights"])
            expected.update(h=tail_h, a=tail_a)
            diagnostics["tail_h"] = error_stats(h_out, tail_h, 1024)
            diagnostics["tail_a"] = error_stats(a_out, tail_a, 1024)
        else:
            failures.append("expert ID outside the logical bank")

        # Start with the source check_layer's rounding envelope. Attention
        # and expert diagnostics also expose the actual error per head/pick.
        for name, cosine in (("attention", 0.998), ("z", 0.998), ("hp", 0.99995), ("experts", 0.999), ("tail_h", 0.999),
                             ("tail_a", 0.999)):
            stats = diagnostics.get(name, {})
            if name in diagnostics and stats.get("cosine", -1.0) < cosine:
                failures.append(f"{name} cosine below {cosine}")
        got = outputs()
        cache_trace = {}
        expected_k, expected_v = cache_reference(
            logical,
            batch.a,
            batch.seq_len.long() - 1,
            full=full,
            dtype=batch.k_cache.dtype,
            trace=cache_trace,
        )
        for name, cache, old, written, target in (
            ("K", batch.k_cache, before_k, got[2], expected_k),
            ("V", batch.v_cache, before_v, got[3], expected_v),
        ):
            compare_close(name, lambda: compare_cache(cache, target, old, slots, exact), failures)
            distance = fp8_distance(written, target)
            diagnostics[f"{name}_cache"] = {
                "nonidentical_bytes": (written != target).sum().item(),
                "max_fp8_ulp": distance.amax().item(),
            }
        if eager is not None:
            for name, actual_output, expected_output in zip(("h", "a", "K", "V"), got, eager):
                assert actual_output.is_contiguous()
                actual_bits = actual_output.view(torch.uint8)
                expected_bits = expected_output.view(torch.uint8)
                compare_close(f"replay {name}",
                              lambda: torch.testing.assert_close(actual_bits, expected_bits, rtol=0, atol=0), failures)
        if diagnostics_dir is not None:
            alternate_windows = {}
            if cell == "d1-sliding" and mode == "eager":
                for window in (WINDOW - 1, WINDOW + 1):
                    alt_h, alt_a, alt_ids = layer_reference(
                        logical,
                        batch.h,
                        batch.a,
                        batch.lengths,
                        batch.slots,
                        batch.page_table,
                        before_k.clone().view(batch.k_cache.dtype),
                        before_v.clone().view(batch.v_cache.dtype),
                        rank=rank,
                        full=full,
                        window=window,
                    )
                    diagnostics[f"window_{window}_h"] = error_stats(h_out, alt_h, 1024)
                    diagnostics[f"window_{window}_a"] = error_stats(a_out, alt_a, 1024)
                    alternate_windows[window] = (alt_h.cpu(), alt_a.cpu(), alt_ids.cpu())
            path = diagnostics_dir / f"{cell}-{mode}-rank{rank}.pt"
            torch.save(
                {
                    "h": h_out.cpu(),
                    "a": a_out.cpu(),
                    "expected_h": exp_h.cpu(),
                    "expected_a": exp_a.cpu(),
                    "expected_ids": exp_ids.cpu(),
                    "reference": {key: val.cpu()
                                  for key, val in trace.items()},
                    "observed": {key: val.cpu()
                                 for key, val in actual.items()},
                    "conditioned": {key: val.cpu()
                                    for key, val in expected.items()},
                    "cache": {
                        "k": got[2].cpu(), "v": got[3].cpu(), "expected_k": expected_k.cpu(), "expected_v":
                        expected_v.cpu(), **{key: val.cpu()
                                             for key, val in cache_trace.items()}
                    },
                    "alternate_windows": alternate_windows,
                }, path)

        outcomes = [None] * WORLD
        dist.all_gather_object(outcomes, (diagnostics, failures), group=group)
        passed = all(not failed for _, failed in outcomes)
        cell_cosines.append(min(stats["end_to_end_cosine"] for stats, _ in outcomes))
        if rank == 0:
            for source_rank, (stats, failed) in enumerate(outcomes):
                print(f"diagnostics {cell} {mode} rank{source_rank} {stats} failures={failed}", flush=True)
            print(f"correctness {cell} {mode}: {'PASS' if passed else 'FAIL'}", flush=True)
        return passed

    def report_end_to_end():
        if rank == 0:
            print(f"end-to-end {cell} minimum cosine: {min(cell_cosines):.9f}", flush=True)

    advance(runner, group)
    triton_launches = []

    def record_launch(metadata):
        triton_launches.append(metadata.get()["name"])

    launch_hook = knobs.runtime.launch_enter_hook
    launch_hook.add(record_launch)
    try:
        call()
    finally:
        launch_hook.remove(record_launch)
    eager_pass = verify("eager", triton_launches=triton_launches)
    if not replay:
        report_end_to_end()
        return eager_pass

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        call()
    eager = outputs()
    advance(runner, group)
    graph.replay()
    replay_pass = verify("graph", eager)

    batch.h.mul_(0.75)
    batch.h_owned.mul_(0.75)
    batch.a.mul_(0.75)
    advance(runner, group)
    call()
    changed_eager = outputs()
    changed_eager_pass = verify("eager-changed")
    advance(runner, group)
    graph.replay()
    changed_pass = verify("graph-changed", changed_eager)
    report_end_to_end()
    return eager_pass and replay_pass and changed_eager_pass and changed_pass


def advance(runner, group):
    torch.cuda.synchronize()
    dist.barrier(group=group)


def run_correctness(runner, device, rank, group, logical, args):
    passes = []
    if args.diagnostics_dir is not None:
        args.diagnostics_dir.mkdir(parents=True, exist_ok=True)
    for full in args.kinds:
        packed = _Weights(LayerWeights.prepare(**logical), full)
        for width in args.widths:
            lengths = (2049, 16, 2047, 17, 1, 2048, 15, 2046, 4100, 33, 2050, 64, 2, 3000, 31, 2045)[:width]
            batch = make_batch(device, rank, lengths, args.seed)
            if not full:
                mark_sliding_window_edges(batch)
            passes.append(
                check_case(runner, rank, full, batch, logical, packed, group, diagnostics_dir=args.diagnostics_dir))
        for requests in args.verify_requests:
            # DFlash2 verify: rows of one request attend causally to the request's earlier draft rows.
            batch = make_verify_batch(device, rank, (2055, 24)[:requests], VERIFY_ROWS, args.seed)
            if not full:
                # The first row's window edges: its stale key is outside every row's window.
                mark_sliding_window_edges(
                    replace(batch, lengths=batch.lengths[::VERIFY_ROWS], page_table=batch.page_table[::VERIFY_ROWS]))
            passes.append(
                check_case(runner, rank, full, batch, logical, packed, group, diagnostics_dir=args.diagnostics_dir,
                           q_len=VERIFY_ROWS))
    # Equal router logits exercise the lowest-ID rule and deterministic cache rounding.
    zero = dict(logical, qkvg=torch.zeros_like(logical["qkvg"]), router=torch.zeros_like(logical["router"]),
                router_bias=torch.zeros_like(logical["router_bias"]))
    tie = _Weights(LayerWeights.prepare(**zero), False)
    batch = make_batch(device, rank, (1, ), args.seed + 1)
    passes.append(
        check_case(runner, rank, False, batch, zero, tie, group, exact=True, replay=False,
                   diagnostics_dir=args.diagnostics_dir))
    passed = all(passes)
    if rank == 0:
        print(f"correctness {'PASS' if passed else 'FAIL'}: ranks={WORLD}", flush=True)
    return passed


def measure(fn, runner, group):
    advance(runner, group)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    stop.record()
    stop.synchronize()
    elapsed = torch.tensor(start.elapsed_time(stop) * 1e3, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=group)
    return elapsed.item()


def run_benchmarks(runner, device, rank, group, logical, args):
    records = []
    if rank == 0:
        print(
            f"environment torch={torch.__version__} hip={torch.version.hip} "
            f"gpu={torch.cuda.get_device_name(device)} ranks={WORLD}", flush=True)
    for full in args.kinds:
        packed = _Weights(LayerWeights.prepare(**logical), full)
        for width in args.widths:
            for context in args.contexts:
                batch = make_batch(device, rank, (context, ) * width, args.seed)
                h_out, a_out = torch.empty_like(batch.h), torch.empty_like(batch.a)

                def fused():
                    launch(runner, packed, batch, h_out, a_out, cos_sin=logical["cos_sin"])

                def staged():
                    layer_reference(logical, batch.h, batch.a, batch.lengths, batch.slots, batch.page_table,
                                    batch.k_cache, batch.v_cache, rank=rank, full=full)

                cell = f"d{width} {'full' if full else 'sliding'} ctx={context}"
                warm_start = time.monotonic()
                prepare_case(runner, packed, batch, q_len=1)
                advance(runner, group)
                fused()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    fused()
                methods = {"fused": graph.replay, "staged": staged}
                for fn in methods.values():
                    for _ in range(args.warmup):
                        measure(fn, runner, group)
                if rank == 0:
                    print(f"{cell} untimed setup and warm-up: {time.monotonic() - warm_start:.3f} s", flush=True)
                samples = {name: [] for name in methods}
                for _ in range(args.samples):
                    for name in ("staged", "fused", "fused", "staged"):
                        samples[name].append(measure(methods[name], runner, group))
                if rank == 0:
                    for name, times in samples.items():
                        deciles = statistics.quantiles(times, n=10, method="inclusive")
                        print(
                            f"{cell} {name}: {statistics.median(times):.3f} us/layer "
                            f"[{deciles[0]:.3f}, {deciles[-1]:.3f}] n={len(times)}", flush=True)
                        records.extend((width, "full" if full else "sliding", context, name, i, elapsed)
                                       for i, elapsed in enumerate(times, 1))
    if rank == 0 and args.samples_csv is not None:
        with args.samples_csv.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("width", "attention", "context", "implementation", "sample", "max_rank_us"))
            writer.writerows(records)


def args_for_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("correctness", "benchmark"), required=True)
    parser.add_argument("--widths", type=int, choices=WIDTHS, nargs="+", default=WIDTHS)
    parser.add_argument("--layer", choices=("full", "sliding", "both"), default="both")
    parser.add_argument("--contexts", type=int, nargs="+", default=(8192, 32768))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=25,
                        help="interleaved rounds with two samples per implementation")
    parser.add_argument("--samples-csv", type=Path, help="write the max-rank timings for each sample")
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--verify-requests", type=int, choices=(1, 2), nargs="*", default=(1, 2),
                        help="correctness: DFlash2 verify cells of 8 rows a request (none to skip)")
    parser.add_argument("--diagnostics-dir", type=Path, help="save per-cell correctness tensors")
    args = parser.parse_args()
    if min(args.contexts) < 1 or args.warmup < 1 or args.samples < 1:
        parser.error("contexts, warmup and samples must be positive")
    args.kinds = (False, True) if args.layer == "both" else (args.layer == "full", )
    return args


def main():
    args = args_for_cli()
    torch.set_num_threads(1)
    if int(os.environ.get("WORLD_SIZE", "1")) != WORLD or int(os.environ.get("LOCAL_WORLD_SIZE", "1")) != WORLD:
        raise SystemExit("Launch with torchrun --standalone --nproc-per-node=8")
    issue = topology_issue()
    if issue:
        raise SystemExit(issue)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    timeout = timedelta(minutes=5)
    dist.init_process_group("nccl", timeout=timeout)
    group = dist.new_group(backend="gloo", timeout=timeout)
    runner = muse_decode_monokernel_workspace(device, cpu_group=group)
    logical = logical_weights(device, rank, args.seed, max(4100, *args.contexts))
    passed = True
    if args.mode == "correctness":
        passed = run_correctness(runner, device, rank, group, logical, args)
    else:
        run_benchmarks(runner, device, rank, group, logical, args)
    runner.close()
    dist.destroy_process_group(group)
    dist.destroy_process_group()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
