"""table.py LOG... : kernel us, TLX vs asm, per (shape, flush) from bench.py logs. Several logs per side (rounds) are
averaged; the ratio's range over rounds is shown (round i of TLX vs round i of asm)."""
import collections
import json
import sys

import common

r = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    for line in open(f):
        if line.startswith(("[tlx] ", "[asm] ")):
            j = json.loads(line.split(" ", 1)[1])
            if "kernel_us" in j:
                r[(j["shape"], j["flush_mb"])][j["side"]].append(j["kernel_us"])
order = list(common.SHAPES)
print("| shape | L2 | rounds | TLX us | asm us | TLX / asm (range) |")
print("|---|---|---|---|---|---|")
for k in sorted(r, key=lambda k: (order.index(k[0]), k[1])):
    t, a = r[k].get("tlx"), r[k].get("asm")
    if not (t and a):
        continue
    n = min(len(t), len(a))
    mt, ma = sum(t[:n]) / n, sum(a[:n]) / n
    rs = [x / y for x, y in zip(t, a)]
    l2 = f"flushed ({k[1]} MiB)" if k[1] else "warm"
    print(f"| {k[0]} | {l2} | {n} | {mt:.1f} | {ma:.1f} | {mt / ma:.3f} ({min(rs):.3f}-{max(rs):.3f}) |")
