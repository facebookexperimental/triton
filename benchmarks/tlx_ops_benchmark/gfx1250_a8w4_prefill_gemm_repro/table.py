"""table.py OUT... : FC1 / FC2 kernel us, TLX vs FlyDSL, per (T, routing, flush, context) from bench_tlx/bench_fly logs.
Several logs per side (rounds) are averaged; the ratio's range over rounds is shown (round i of TLX vs round i of FLY)."""
import json, sys, collections

r = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith(("[tlx] ", "[fly] ")):
            j = json.loads(l.split(" ", 1)[1])
            r[(j["T"], j["routing"], j["flush_mb"], j.get("context", "gemm"))][j["lib"]].append(j)
print(
    "| T | routing | flush MiB | context | M | rounds | FC1 TLX / FLY | FC1 ratio (range) | FC2 TLX / FLY | FC2 ratio (range) |"
)
print("|---|---|---|---|---|---|---|---|---|---|")
for k in sorted(r):
    t, f = r[k].get("TLX"), r[k].get("FLY")
    if not (t and f):
        continue
    n = min(len(t), len(f))

    def c(key):
        a = [x[key] for x in t[:n]]
        b = [x[key] for x in f[:n]]
        ma, mb = sum(a) / n, sum(b) / n
        rs = [x / y for x, y in zip(a, b)]
        return f"{ma:.1f} / {mb:.1f} | {ma / mb:.3f} ({min(rs):.3f}-{max(rs):.3f})"

    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {t[0]['M']} | {n} | {c('fc1_us')} | {c('fc2_us')} |")
