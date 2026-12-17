"""parity_check.py DIR: compare the saved TLX and asm outputs of each shape (bench.py with REPRO_SAVE=DIR).
Prints bitwise-equal elements, max |difference| and mean |difference| per shape; exit 1 if a pair is missing or not
finite."""
import glob
import json
import os
import sys

import torch

d = sys.argv[1]
ok = True
for f in sorted(glob.glob(os.path.join(d, "*__tlx.pt"))):
    name = os.path.basename(f)[:-len("__tlx.pt")]
    g = os.path.join(d, f"{name}__asm.pt")
    if not os.path.exists(g):
        print(f"{name}: no asm output")
        ok = False
        continue
    a, b = torch.load(f), torch.load(g)
    fin = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    diff = (a.float() - b.float()).abs()
    eq = int((a.view(torch.int16) == b.view(torch.int16)).sum())
    rec = dict(shape=name, elements=a.numel(), bitwise_equal=eq, max_abs_diff=float(diff.max()),
               mean_abs_diff=float(diff.mean()), finite=fin)
    print(json.dumps(rec))
    ok &= fin
sys.exit(0 if ok else 1)
