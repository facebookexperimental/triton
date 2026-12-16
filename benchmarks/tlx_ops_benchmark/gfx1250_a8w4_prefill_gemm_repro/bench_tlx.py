"""TLX side: FC1 and FC2 of ``moe_mxfp4_a8w4``'s prefill path as two grouped-GEMM launches, the installed
``triton.tlx.ops`` kernels with the op's ``_PREFILL_CFG``.

Per shape: the problem from common.py; A copied into the op's list order (local slots grouped by expert, no
padding); the op's device tile map (one entry per 128-row tile); then one CUDA graph [flush] + FC1 + FC2.

Usage: bench_tlx.py REPS [T:routing ...]   (default: the 12 shapes of common.SHAPES)
Env: REPRO_FLUSH_MB=N  read-modify-write N MiB before FC1 in each replay (flushes L2); default 0
     REPRO_SMOKE=1     one eager call per shape and a guard check, no timing (with REPRO_GUARD=2097152)
     REPRO_SAVE=DIR    save FC1 / FC2 outputs in slot order for parity_check.py
Prints one '[tlx]' JSON line per shape."""
import json
import os
import sys

import torch

import common as C
from triton.tlx.ops.kernels.grouped_gemm_mxfp.gfx1250_small import grouped_gemm_mxfp_a8w4_small
from triton.tlx.ops.kernels.moe_mxfp.gfx1250_w4a4 import _PREFILL_BLOCK_M as BM
from triton.tlx.ops.kernels.moe_mxfp.gfx1250_w4a4 import _PREFILL_CFG, _hs_rows


class TileMap:
    """The op's device tile map (``_list_place_kernel``): per 128-row tile in expert order, meta0 = first row |
    rows << 32, meta1 = expert | tile-in-expert << 32; count = [tiles, rows]. Arrays have cdiv(rows_max, 128) + 32
    entries, as in the op."""

    def __init__(self, counts, rows_max, alloc):
        m0, m1, base = [], [], 0
        for e, c in enumerate(counts.tolist()):
            for t in range(-(-c // BM)):
                m0.append(base | (c << 32))
                m1.append(e | (t << 32))
            base += c
        n = -(-rows_max // BM) + C.EL
        self.tile_meta0, self.tile_meta1 = alloc((n, ), torch.int64, 0), alloc((n, ), torch.int64, 0)
        self.tile_meta0[:len(m0)] = torch.tensor(m0, dtype=torch.int64)
        self.tile_meta1[:len(m1)] = torch.tensor(m1, dtype=torch.int64)
        self.tile_count = alloc((2, ), torch.int64)
        self.tile_count.copy_(torch.tensor([len(m0), base], dtype=torch.int64))
        self.gm, self.block_m, self.tiles = rows_max, BM, len(m0)
        assert base <= rows_max and len(m0) <= n


def unblock_scales(hs, counts, rows):
    """FC1's tile-blocked output scales [tile][I / 256][128 rows][8 B] -> row-major [rows, I / 32], slot order."""
    flat, c = hs.reshape(-1), torch.arange(C.I // 32, device=hs.device)
    out = torch.empty((rows, C.I // 32), dtype=torch.uint8, device=hs.device)
    tile_base = row_base = 0
    for n in counts.tolist():
        p = torch.arange(n, device=hs.device)
        tile = tile_base + p // BM
        addr = (tile[:, None] * (BM * (C.I // 32)) + (c // 8)[None, :] * 1024 + (p % BM)[:, None] * 8 +
                (c % 8)[None, :])
        out[row_base:row_base + n] = flat[addr]
        tile_base += -(-n // BM)
        row_base += n
    return out


def build(T, routing, W, alloc):
    """Buffers sized as in the op: T * 8 rows (every slot, local or not); the grid covers cdiv(T * 8, 128) + 31 M
    tiles, and tiles past the tile count exit after reading it."""
    xq, xs, tok, counts = C.problem(T, routing)
    nv, rows = T * C.TOPK, tok.numel()
    a, a_s = alloc((nv, C.H), torch.float8_e4m3fn, 0), alloc((nv, C.H // 32), torch.uint8, 0)
    a[:rows], a_s[:rows] = xq[tok], xs[tok]
    tmap = TileMap(counts, nv, alloc)
    h, h_s = alloc((nv, C.I), torch.float8_e4m3fn), alloc((_hs_rows(nv, C.EL, BM, True), C.I // 32), torch.uint8)
    y = alloc((nv, C.H), torch.bfloat16)
    assert tmap.tiles * BM * (C.I // 32) <= h_s.numel()
    w13, w13s, w2, w2s = W

    def fc1():
        grouped_gemm_mxfp_a8w4_small(a, a_s, w13, w13s, tmap, h, out_scale=h_s, epilogue="swiglu_mxfp8_interleaved",
                                     weight_layout="shuffle16", **_PREFILL_CFG[1])

    def fc2():
        grouped_gemm_mxfp_a8w4_small(h, h_s, w2, w2s, tmap, y, weight_layout="shuffle16", **_PREFILL_CFG[2])

    return dict(fc1=fc1, fc2=fc2, h=h, h_s=h_s, y=y, counts=counts, rows=rows,
                stats=dict(C.shape_stats(counts), tiles=tmap.tiles), keep=(a, a_s, tmap))


def main():
    reps, shapes = int(sys.argv[1]), C.parse_shapes(sys.argv[2:])
    smoke, save = os.environ.get("REPRO_SMOKE") == "1", os.environ.get("REPRO_SAVE")
    flush_mb = int(os.environ.get("REPRO_FLUSH_MB", "0"))
    alloc = C.Guard()
    W = tuple(alloc(tuple(w.shape), w.dtype).copy_(w) for w in C.weights())
    keep = []
    for T, routing in shapes:
        b = build(T, routing, W, alloc)
        b["fc1"]()
        b["fc2"]()
        torch.cuda.synchronize()
        r = b["rows"]
        rec = dict(lib="TLX", T=T, routing=routing, flush_mb=flush_mb, **b["stats"],
                   finite=bool(torch.isfinite(b["y"][:r].float()).all()))
        if smoke:
            rec["guard_bad"] = alloc.check()
            print("[tlx-smoke]", json.dumps(rec), flush=True)
            if rec["guard_bad"] or not rec["finite"]:
                sys.exit(3)
            continue
        if save:
            os.makedirs(save, exist_ok=True)
            torch.save(
                dict(counts=b["counts"].cpu(), h=b["h"][:r].view(torch.uint8).cpu(),
                     h_s=unblock_scales(b["h_s"], b["counts"], r).cpu(), y=b["y"][:r].cpu()),
                f"{save}/tlx_{T}_{routing}.pt")
        g, total, k = C.time_graph([b["fc1"], b["fc2"]], reps, flush_mb, lambda n, i: ("fc1_us", "fc2_us")[i])
        rec.update(k, graph_us=total)
        print("[tlx]", json.dumps(rec), flush=True)
        keep.append((b, g))
    if alloc.nb and not smoke:
        bad = alloc.check()
        print("[tlx-guard]", json.dumps(bad), flush=True)
        sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
