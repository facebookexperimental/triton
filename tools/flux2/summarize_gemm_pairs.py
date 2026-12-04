#!/usr/bin/env python3
"""Pair process medians by case/pass, requiring stable-GPU posthealth.

Six AB/BA process pairs form the campaign. A ratio above one means grouped is
faster. Conditioning results are direct kernel diagnostics, not SGLang routes.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

from gemm_shapes import SHAPES

COMPILER = "4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d"
BDF = "0001:01:00.0"


def accepted(root, provider, case, trial):
    label = f"{provider}-{case}-benchmark-pass{trial}"
    path = root / "results" / f"{label}.json"
    before, after = (root / "health" / f"{label}-{suffix}.json" for suffix in ("before", "after"))
    if not all(p.exists() for p in (path, before, after)):
        return None
    record = json.loads(path.read_text())
    shape = next(s for s in SHAPES if s.name == case)
    if (record.get("status") != "correctness and graph passed; measured"
            or record.get("mode") != "benchmark" or record.get("dtype") != "bf16"
            or record.get("compiler_sha256") != COMPILER or record.get("bdf") != BDF
            or record.get("compute_units") != 256):
        return None
    if (record.get("provider") != provider or tuple(record.get("shape", [])) != (shape.m, shape.n, shape.k)
            or record.get("source_sha256") != "491262080a139d64d1ef49d4ffa2f35cd270cee664d30f06cb57974573d60073"):
        return None
    if not all(json.loads(p.read_text()).get("idle") is True for p in (before, after)):
        return None
    if not math.isfinite(record["median_us"]) or record["median_us"] <= 0:
        raise ValueError(f"Invalid timing in {path}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--plots", type=Path)
    parser.add_argument("--inference-steps", type=int, default=50,
                        help="DiT forwards per image; documented reference uses 50 steps and no extra CFG forward")
    args = parser.parse_args()
    if args.inference_steps < 1:
        parser.error("--inference-steps must be positive")
    report = []
    for shape in SHAPES:
        if shape.k < 256 or shape.k % 256:
            continue
        pairs = []
        for trial in range(6):
            grouped = accepted(args.root, "grouped", shape.name, trial)
            aiter = accepted(args.root, "aiter", shape.name, trial)
            if grouped is not None and aiter is not None:
                pairs.append(dict(trial=trial,
                                  order=["grouped", "aiter"] if trial % 2 == 0 else ["aiter", "grouped"],
                                  grouped_us=grouped["median_us"], aiter_us=aiter["median_us"],
                                  speedup=aiter["median_us"] / grouped["median_us"]))
        row = dict(shape.record(), pairs=pairs, complete=len(pairs) == 6,
                   direct_diagnostic=not shape.flydsl_selected,
                   calls_per_model_run=shape.calls_per_forward * args.inference_steps)
        if pairs:
            row.update(grouped_us=statistics.median(p["grouped_us"] for p in pairs),
                       aiter_us=statistics.median(p["aiter_us"] for p in pairs),
                       paired_speedup=statistics.median(p["speedup"] for p in pairs),
                       min_pair_speedup=min(p["speedup"] for p in pairs),
                       max_pair_speedup=max(p["speedup"] for p in pairs))
            row.update(grouped_tflops=shape.useful_flops / row["grouped_us"] / 1e6,
                       aiter_tflops=shape.useful_flops / row["aiter_us"] / 1e6,
                       baseline_weighted_ms=shape.calls_per_forward * row["aiter_us"] / 1000)
        report.append(row)
    eligible = [r for r in report if not r["direct_diagnostic"]]
    aggregate = None
    if all(r["complete"] for r in eligible):
        aggregate = {p: sum(r[f"{p}_us"] * r["calls_per_forward"] for r in eligible) / 1000
                     for p in ("grouped", "aiter")}
    result = dict(shapes=report, production_eligible_kernel_sum_ms=aggregate,
                  caveat="hot-cache GEMM-only sum, not end-to-end DiT latency or rotating weights",
                  baseline="AITER SGLang tile-M policy; M1 rows are direct diagnostics",
                  inference_steps=args.inference_steps,
                  invocation_scope="calls per DiT forward; per-model-run counts assume one forward per denoising step",
                  importance_metric="calls_per_forward * measured AITER median latency; diagnostics ranked separately")
    (args.root / "pairwise-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    text = "# Grouped BF16 versus AITER: supported-shape pairwise comparison\n\n"
    text += "Six AB/BA pairs per shape; correctness and stable-GPU pre/posthealth required. Speedup is median(AITER/grouped) within matched process pairs. Values above1 favor grouped. Partial results remain provisional.\n\n"
    text += (f"Invocation counts are per DiT forward and per {args.inference_steps}-step image generation, assuming one forward per step and no additional CFG forward. "
             "Rows are ranked by calls × measured AITER latency, with M1 diagnostics listed separately.\n\n")
    text += f"| Projection | M×N×K | Calls/DiT | Calls/{args.inference_steps}-step run | AITER time/DiT ms | TLX µs / TFLOP/s | AITER µs / TFLOP/s | TLX speedup | Pairs |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
    ranked = sorted(report, key=lambda r: (r["direct_diagnostic"], -r.get("baseline_weighted_ms", 0)))
    for row in ranked:
        name = row["name"] + (" (direct diagnostic)" if row["direct_diagnostic"] else "")
        if row["pairs"]:
            values = [f'{row["grouped_us"]:.2f} / {row["grouped_tflops"]:.1f}',
                      f'{row["aiter_us"]:.2f} / {row["aiter_tflops"]:.1f}',
                      f'{row["paired_speedup"]:.3f}×', f'{len(row["pairs"])}/6']
        else:
            values = ["pending", "pending", "pending", "0/6"]
        weighted = f'{row["baseline_weighted_ms"]:.3f}' if row["pairs"] else "pending"
        text += (f'| {name} | {row["m"]}×{row["n"]}×{row["k"]} | {row["calls_per_forward"]} | '
                 f'{row["calls_per_model_run"]} | {weighted} | ' + " | ".join(values) + " |\n")
    if aggregate:
        text += f'\nTen production-eligible shapes, weighted by calls: grouped {aggregate["grouped"]:.2f} ms; AITER {aggregate["aiter"]:.2f} ms. This is an isolated hot-kernel sum.\n'
    text += "\nImage embedding3600×6144×128 is unsupported by the grouped depth-2 schedule and excluded. M1 conditioning results do not compare against SGLang's fused fallback.\n"
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(text)
    if args.plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        args.plots.mkdir(parents=True, exist_ok=True)
        for row in report:
            if not row["complete"]:
                continue
            fig, ax = plt.subplots(figsize=(5.8, 3.8))
            midpoints = [row["aiter_tflops"], row["grouped_tflops"]]
            throughputs = [[row["useful_flops"] / p[f"{provider}_us"] / 1e6 for p in row["pairs"]]
                           for provider in ("aiter", "grouped")]
            errors = [[mid - min(values) for mid, values in zip(midpoints, throughputs)],
                      [max(values) - mid for mid, values in zip(midpoints, throughputs)]]
            bars = ax.bar(["AITER", "Grouped BF16"], midpoints, yerr=errors, capsize=4,
                          color=["#777777", "#2878b5"])
            ax.axhline(row["aiter_tflops"], color="#444444", linestyle="--", linewidth=1)
            ax.bar_label(bars, fmt="%.1f", padding=3)
            ax.set_ylim(0, max(row["aiter_tflops"], row["grouped_tflops"]) * 1.18)
            ax.set_ylabel("Useful TFLOP/s")
            ax.set_title(f'{row["name"]}: {row["m"]}×{row["n"]}×{row["k"]}')
            fig.text(.5, .01, "256-CU MI450 · BF16→FP32→BF16 · hot graphs · bars: six-process range", ha="center", fontsize=8)
            fig.tight_layout(rect=[0, .04, 1, 1])
            fig.savefig(args.plots / f'{row["name"]}.png', dpi=180)
            fig.savefig(args.plots / f'{row["name"]}.svg')
            plt.close(fig)
    print(f'{sum(r["complete"] for r in report)}/15 shapes have six accepted pairs')


if __name__ == "__main__":
    main()
