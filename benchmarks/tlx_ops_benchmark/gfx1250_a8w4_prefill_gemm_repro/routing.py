"""Seeded routing for one EP8 rank (local experts 0..31 of 256, top-8), shared by the TLX and FlyDSL benches.
Modes: uniform; zipf<s>-hot (expert popularity ~ 1/rank^s, the most-loaded of the 8 ranks made local: it sets the
step time); zipf<s>-med (the median-loaded rank made local)."""
import random

EG, EL, TOPK = 256, 32, 8


def route(T, mode, seed=1209):
    rng = random.Random(seed * 1000 + T)
    if mode == "uniform":
        return [rng.sample(range(EG), TOPK) for _ in range(T)]
    kind, which = mode.split("-")
    s = float(kind[4:])
    perm = list(range(EG))
    rng.shuffle(perm)
    weight = [0.0] * EG
    for rank, e in enumerate(perm):
        weight[e] = 1.0 / (rank + 1)**s
    ids = []
    for _ in range(T):
        w = weight[:]
        row = []
        for _ in range(TOPK):  # weighted sampling without replacement
            e = rng.choices(range(EG), weights=w)[0]
            row.append(e)
            w[e] = 0.0
        ids.append(row)
    load = [sum(1 for r in ids for e in r if e // EL == g) for g in range(EG // EL)]
    order = sorted(range(EG // EL), key=lambda g: load[g])
    g = order[-1] if which == "hot" else order[len(order) // 2]
    return [[(e - g * EL) % EG for e in r] for r in ids]
