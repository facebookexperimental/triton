"""FlyDSL side (baseline): AITER's FlyDSL A8W4 grouped GEMM (``flydsl_grouped_gemm_a8w4_masked``, kernel
``a8w4_tdm_fp8_t{tile_m}x256x256...``) for FC1 and FC2, from the vendored AITER subset in flydsl_vendor/ (needs only
torch and the ``flydsl`` 0.5.0 package).

Per shape: the problem from common.py in FlyDSL's contiguous layout (expert e's rows start at the tile-aligned
exclusive prefix sum of the counts; padding rows zero), A's E8M0 scales preshuffled as AITER's
``_grouped_a8w4_preshuffle_e8m0_scale`` does, the per-expert end rows (``psum``) as AITER's ``contiguous_psum``
computes them, and the tile configuration serving's A8W4 table picks for each token count. Then one CUDA graph
[flush] + FC1 + FC2. FC1 runs the SwiGLU epilogue with the fused MXFP8 quantization of its output, as in serving.

Usage: bench_fly.py REPS [T:routing ...]   (T in 1024, 4096, 8192, 16384)
Env: REPRO_FLUSH_MB, REPRO_SMOKE, REPRO_SAVE as in bench_tlx.py. Prints one '[fly]' JSON line per shape."""
import json
import os
import sys

import torch

import common as C

# Serving's setting for these kernels (read when the kernel module is imported): an s_sleep before each TDM store
# from LDS, AITER's fix for a gfx1250 TDM store reading stale LDS data.
os.environ.setdefault("AITER_GFX1250_TDM_STORE_SLEEP", "2")
sys.path.insert(0, os.path.join(C.HERE, "flydsl_vendor"))
import aiter  # noqa: E402

assert aiter.__file__.startswith(os.path.join(C.HERE, "flydsl_vendor")), aiter.__file__
from aiter.ops.flydsl.grouped_gemm_mxfp4 import flydsl_grouped_gemm_a8w4_masked  # noqa: E402

# Serving's A8W4 tile table (gfx1250, TP8/EP8) for these token counts: tile_m and num_buffers of both GEMMs; tile
# 256 x 256 in N x K, 1 x 4 waves. Captured from the serving op's launches.
TILE_CFG = {1024: (64, 2), 4096: (64, 3), 8192: (128, 2), 16384: (128, 2)}
GEMM_KW = dict(tile_n=256, tile_k=256, m_warp=1, n_warp=4, out_is_f16=0, a_is_fp4=0, bias=None, persistent_workers=0,
               cluster_m=-1, cluster_n=-1, waves_per_tensor_tdm=-1, next_stage_prefetch=0, tdm_as_in_prologue=0,
               tdm_b_th=0, lds_soa_load_interleave=0, rolled_drain=0)


def preshuffle_e8m0_scale(scale, warp_tile, scale_k_per_tile):
    """AITER ``_grouped_a8w4_preshuffle_e8m0_scale`` (aiter/ops/flydsl/grouped_moe_gfx1250.py), verbatim logic:
    keep one WMMA's 16 scale dwords contiguous. scale uint8 [E, rows, K / 32]."""
    E, _, k_scale = scale.shape
    wmma_rep = int(warp_tile) // 16
    k_groups = k_scale // scale_k_per_tile
    k_wmma_steps = scale_k_per_tile // 4
    g = scale.contiguous().view(E, -1, wmma_rep, 16, k_groups, k_wmma_steps, 4)
    g = g.permute(0, 1, 4, 5, 2, 3, 6).contiguous()
    return g.reshape(E, -1, k_groups * k_wmma_steps * wmma_rep * 4)


def unshuffle_e8m0_scale(scale, rows, k_scale, warp_tile, scale_k_per_tile):
    """Inverse of preshuffle_e8m0_scale: [1, rows / rep, ...] -> row-major [rows, k_scale]."""
    wmma_rep = int(warp_tile) // 16
    k_groups = k_scale // scale_k_per_tile
    k_wmma_steps = scale_k_per_tile // 4
    g = scale.contiguous().view(1, rows // (wmma_rep * 16), k_groups, k_wmma_steps, wmma_rep, 16, 4)
    return g.permute(0, 1, 4, 5, 2, 3, 6).reshape(rows, k_scale)


def build(T, routing, W, alloc):
    if T not in TILE_CFG:
        raise SystemExit(f"bench_fly.py: T must be one of {sorted(TILE_CFG)} (serving's tile table); got {T}")
    tile_m, nbuf = TILE_CFG[T]
    rep = tile_m // 16
    xq, xs, tok, counts = C.problem(T, routing)
    # Static row bound of serving's contiguous layout: T * topk slots + one partial tile per expert, tile-aligned.
    cm = -(-(T * C.TOPK + C.EL * tile_m - C.TOPK) // tile_m) * tile_m
    aligned = (counts + tile_m - 1) // tile_m * tile_m
    starts = torch.cumsum(aligned, 0) - aligned
    psum = alloc((C.EL, ), torch.int32)
    psum.copy_((starts + counts).to(torch.int32))
    rows = torch.cat([torch.arange(int(s), int(s) + int(c), device="cuda") for s, c in zip(starts, counts)])
    assert int(starts[-1] + aligned[-1]) <= cm and rows.numel() == tok.numel()
    a = alloc((1, cm, C.H), torch.uint8, 0)
    a[0, rows] = xq[tok].view(torch.uint8)
    a_s_raw = torch.zeros((1, cm, C.H // 32), dtype=torch.uint8, device="cuda")
    a_s_raw[0, rows] = xs[tok]
    a_s = alloc((1, cm // rep, (C.H // 32) * rep), torch.uint8)
    a_s.copy_(preshuffle_e8m0_scale(a_s_raw, tile_m, 256 // 32))
    h = alloc((1, cm, C.I), torch.uint8)
    h_s = alloc((1, cm // rep, (C.I // 32) * rep), torch.uint8)
    y = alloc((1, cm, C.H), torch.bfloat16)
    w13, w13s, w2, w2s = W
    w13s_i32, w2s_i32 = w13s.view(torch.int32).reshape(-1), w2s.view(torch.int32).reshape(-1)
    kw = dict(GEMM_KW, n_experts=C.EL, contiguous_m=cm, tile_m=tile_m, num_buffers=nbuf)

    def fc1():
        flydsl_grouped_gemm_a8w4_masked(h, a, w13, a_s, w13s_i32, psum, N=2 * C.I, K=C.H, stage1_act=1,
                                        swiglu_limit=float("inf"), stage1_quant_out=1, quant_scale=h_s,
                                        quant_wmma_rep=rep, row_major_ascale=0, situ_beta=1.0, situ_linear_beta=1.0,
                                        **kw)

    def fc2():
        flydsl_grouped_gemm_a8w4_masked(y, h, w2, h_s, w2s_i32, psum, N=C.H, K=C.I, stage1_act=0, **kw)

    return dict(fc1=fc1, fc2=fc2, h=h, h_s=h_s, y=y, rows=rows, counts=counts, cm=cm, tile_m=tile_m,
                stats=dict(C.shape_stats(counts), tile_m=tile_m, contiguous_m=cm), keep=(a, a_s, psum))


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
        rows = b["rows"]
        rec = dict(lib="FLY", T=T, routing=routing, flush_mb=flush_mb, **b["stats"],
                   finite=bool(torch.isfinite(b["y"][0, rows].float()).all()))
        if smoke:
            rec["guard_bad"] = alloc.check()
            print("[fly-smoke]", json.dumps(rec), flush=True)
            if rec["guard_bad"] or not rec["finite"]:
                sys.exit(3)
            continue
        if save:
            os.makedirs(save, exist_ok=True)
            hs = unshuffle_e8m0_scale(b["h_s"], b["cm"], C.I // 32, b["tile_m"], 256 // 32)
            torch.save(
                dict(counts=b["counts"].cpu(), h=b["h"][0, rows].cpu(), h_s=hs[rows].cpu(), y=b["y"][0, rows].cpu()),
                f"{save}/fly_{T}_{routing}.pt")
        g, total, k = C.time_graph([b["fc1"], b["fc2"]], reps, flush_mb, lambda n, i: ("fc1_us", "fc2_us")[i])
        rec.update(k, graph_us=total)
        print("[fly]", json.dumps(rec), flush=True)
        keep.append((b, g))
    if alloc.nb and not smoke:
        bad = alloc.check()
        print("[fly-guard]", json.dumps(bad), flush=True)
        sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()
