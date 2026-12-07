#!/usr/bin/env python3
"""Summarize ATT at equal issued work, respecting persistent output tiles.

No cycle count here is a device utilization or wall-time fraction. Decode one
dispatch first, then supply its actual per-wave geometry. Each output tile's
first/last K panel is excluded separately; persistent tile handoffs therefore
cannot silently become 'interior' stalls.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def percentile(values, fraction):
    values = sorted(values)
    return values[round((len(values) - 1) * fraction)]


def analyze(directory, panel_wmma, k_panels):
    ui_dirs = list(directory.glob("ui_output*"))
    if len(ui_dirs) != 1:
        raise ValueError("Expected exactly one decoded dispatch")
    ui = ui_dirs[0]
    code = json.loads((ui / "code.json").read_text())["code"]
    if not code or not list(ui.glob("se*_sm*_sl*_wv*.json")):
        raise ValueError("ATT has occupancy but no instruction samples; check the selected WGP/shader-array coverage")
    instructions = {row[2]: row[0] for row in code}
    tile_wmma = panel_wmma * k_panels
    hits, stalls, gaps = Counter(), Counter(), []
    wave_records = []
    matrix_work = 0
    for path in sorted(ui.glob("se*_sm*_sl*_wv*.json")):
        wave = json.loads(path.read_text())["wave"]
        inst = wave["instructions"]
        mma = [v for v in inst if instructions[v[4]].startswith("v_wmma_")]
        if not mma:
            continue
        if len(mma) % tile_wmma:
            raise ValueError(f"{path}: {len(mma)} WMMAs is not complete output tiles; check geometry/trace loss")
        spans = []
        for base in range(0, len(mma), tile_wmma):
            first = base + panel_wmma
            stop = base + tile_wmma - panel_wmma
            interior = mma[first:stop]
            begin, end = interior[0][0], mma[stop][0]
            for entry in inst:
                if begin <= entry[0] < end:
                    text = instructions[entry[4]]
                    mnemonic = text.split()[0]
                    # Readiness counts, output waits and compiler throttles
                    # must remain distinguishable.
                    key = text if mnemonic.startswith("s_wait_") else mnemonic
                    hits[key] += 1
                    stalls[key] += entry[2]
            gaps.extend(b[0] - a[0] for a, b in zip(interior, interior[1:]))
            matrix_work += len(interior)
            spans.append((end - begin) / len(interior))
        wave_records.append(dict(file=path.name, simd=wave["simd"],
                                 tiles=len(mma) // tile_wmma,
                                 cycles_per_wmma_by_tile=spans))
    if not gaps:
        raise ValueError("No complete interior panels")
    normalized = {key: dict(hits_per_128_wmma=value * 128 / matrix_work,
                           stall_cycles_per_wmma=stalls[key] / matrix_work)
                  for key, value in hits.items()}
    return dict(directory=str(directory), panel_wmma=panel_wmma, k_panels=k_panels,
                sampled_waves=len(wave_records), interior_wmma=matrix_work,
                excluded_panels_each_tile_end=1,
                median_gap=statistics.median(gaps), p90_gap=percentile(gaps, .9),
                p99_gap=percentile(gaps, .99), normalized_instructions=normalized,
                waves=wave_records,
                interpretation="sampled wave issue timestamps/stalls, not whole-device utilization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--panel-wmma", type=int, required=True)
    parser.add_argument("--k-panels", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.panel_wmma < 1 or args.k_panels < 3:
        parser.error("Need positive panel size and at least three K panels")
    result = analyze(args.directory, args.panel_wmma, args.k_panels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: result[key] for key in ("sampled_waves", "interior_wmma", "median_gap", "p90_gap", "p99_gap")})


if __name__ == "__main__":
    main()
