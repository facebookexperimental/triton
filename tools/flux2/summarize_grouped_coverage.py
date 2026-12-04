#!/usr/bin/env python3
"""Report the complete FLUX inventory, including unsupported/pending cases.

Performance is accepted only from correctness-gated benchmark records on the
stable GPU. Development correctness records never become timing samples.
"""
import argparse
import json
from pathlib import Path
import statistics

from gemm_shapes import SHAPES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(p.read_text()) for p in sorted(args.results.glob("*.json"))]
    rows = []
    for shape in SHAPES:
        row = dict(shape.record(), providers={})
        for provider in ("grouped", "aiter", "torch-fallback"):
            if provider == "torch-fallback" and shape.flydsl_selected:
                continue
            matching = [r for r in records if r.get("case", {}).get("name") == shape.name
                        and r.get("provider") == provider]
            if provider == "grouped" and (shape.k < 256 or shape.k % 256):
                row["providers"][provider] = dict(status="unsupported", reason="requires even K128 panel count")
                continue
            measurements = [r for r in matching
                            if r.get("mode") == "benchmark"
                            and r.get("bdf") == "0001:01:00.0"
                            and r.get("compute_units") == 256
                            and r.get("dtype") == "bf16"
                            and r.get("compiler_sha256") == "4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d"
                            and r.get("status") == "correctness and graph passed; measured"]
            if measurements:
                medians = [r["median_us"] for r in measurements]
                latency = statistics.median(medians)
                row["providers"][provider] = dict(
                    status="measured", processes=len(medians), median_us=latency,
                    min_process_us=min(medians), max_process_us=max(medians),
                    useful_tflops=shape.useful_flops / latency / 1e6,
                    process_medians_us=medians,
                    complete_campaign=len(medians) == 6,
                    direct_diagnostic=provider == "aiter" and not shape.flydsl_selected)
            else:
                correct = [r for r in matching if r.get("status") == "correctness passed"]
                row["providers"][provider] = dict(
                    status="correctness passed; stable timing pending" if correct else "pending",
                    correctness_processes=len(correct),
                    correctness_bdfs=sorted({r["bdf"] for r in correct}))
        grouped, aiter = (row["providers"][p] for p in ("grouped", "aiter"))
        if grouped["status"] == aiter["status"] == "measured":
            row["grouped_speedup_vs_aiter"] = aiter["median_us"] / grouped["median_us"]
            row["grouped_latency_reduction_pct"] = 100 * (1 - grouped["median_us"] / aiter["median_us"])
        rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(scope="batch1 720p TP1/SP1 DiT", shapes=rows), indent=2) + "\n")
    text = "# Full-shape measurement status\n\n"
    text += "Only stable-host, correctness-gated benchmark records supply timings. AITER entries for fallback shapes are direct diagnostics.\n\n"
    text += "| Shape | M×N×K | Grouped | AITER | F.linear proxy |\n|---|---|---|---|---|\n"
    for row in rows:
        values = []
        for provider in ("grouped", "aiter", "torch-fallback"):
            r = row["providers"].get(provider)
            if r is None:
                values.append("—")
            elif r["status"] == "measured":
                values.append(f'{r["median_us"]:.2f} µs / {r["useful_tflops"]:.1f} TFLOP/s ({r["processes"]} processes)')
            else:
                values.append(r["status"])
        text += f'| {row["name"]} | {row["m"]}×{row["n"]}×{row["k"]} | ' + " | ".join(values) + " |\n"
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(text)
    print(f"Reported {len(rows)} shapes; timings require six processes for a complete campaign")


if __name__ == "__main__":
    main()
