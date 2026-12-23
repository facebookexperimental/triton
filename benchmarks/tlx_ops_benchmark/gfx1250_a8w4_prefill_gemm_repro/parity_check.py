"""Bitwise comparison of the REPRO_SAVE dumps of bench_tlx.py and bench_fly.py, per local slot (expert order): FC1's
fp8 output bytes, FC1's E8M0 output scales and FC2's bf16 output bits. Both benches feed the GEMMs the same
quantized A, A scales and weight bytes.
Usage: parity_check.py DIR   (exit 1 if any shape differs)"""
import glob
import json
import os
import sys

import torch


def main():
    d, bad = sys.argv[1], 0
    for f in sorted(glob.glob(f"{d}/tlx_*.pt")):
        tag = os.path.basename(f)[4:-3]
        g = f"{d}/fly_{tag}.pt"
        if not os.path.exists(g):
            print("[parity]", json.dumps(dict(shape=tag, missing="fly")), flush=True)
            bad += 1
            continue
        t, y = torch.load(f), torch.load(g)
        rec = dict(shape=tag, rows=int(t["counts"].sum()), same_counts=bool(torch.equal(t["counts"], y["counts"])))
        for k in ("h", "h_s", "y"):
            a, b = t[k], y[k]
            if a.dtype == torch.bfloat16:
                a, b = a.view(torch.int16), b.view(torch.int16)
            rec[f"{k}_mismatches"] = int(
                (a != b).sum()) if a.shape == b.shape else f"{list(a.shape)} vs {list(b.shape)}"
        rec["bitwise_equal"] = rec["same_counts"] and all(rec[f"{k}_mismatches"] == 0 for k in ("h", "h_s", "y"))
        bad += not rec["bitwise_equal"]
        print("[parity]", json.dumps(rec), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
