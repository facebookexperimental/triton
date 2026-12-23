# Hopper GEMM Tile Selection

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX GEMM-class kernels (`C[M×N] = A[M×K] · B[K×N]`) when choosing `(BM, BN, BK)` and stage depth. Budget all candidates against the 232,448-byte cap in `hopper-machine-limits.md`.

## Maximize Output-Tile Area First

For fixed `BK`, arithmetic intensity grows with `BM` and `BN`:

```
AI = 2·BM·BN·BK / [BK·(BM + BN) × bytes_per_elem]
```

Total FLOPs per tile are `2·BM·BN·BK`; bytes loaded are `(BM·BK + BK·BN) × bytes_per_elem`. Each A element is reused `BN` times, each B element `BM` times — so maximize `BM·BN` (output-tile area) first, then back-fit `BK` and stages into the SMEM budget. Doubling `BM` or `BN` (128→256) buys reuse (about 1.33× at BM=BN=128, approaching 1.5× only for near-square growth); doubling `BK` (64→128) buys no arithmetic-intensity gain at all — BK cancels in the formula — its benefit is fewer K iterations.

## Budget Every Candidate Against The SMEM Cap

Compute per-stage cost before proposing geometry:

```
bytes_per_buffer = (BM·BK + BK·BN) × bytes_per_elem
bytes_smem       = stages × bytes_per_buffer + epilogue_scratch
```

Require `bytes_smem ≤ 232,448` with a 2–4 KB safety margin. For warp-spec scaffolds use the manual-ring formula in `hopper-warp-spec-producer-consumer.md` instead of `stages` — it sizes the rings the rewrite actually allocates.

Run the register check beside it, because a tile can fit SMEM and still spill its accumulator. For an fp32 accumulator, count the rows one consumer warpgroup owns after any M split:

```
acc_regs_per_thread = BM_wg·BN / 128
```

Here `BM_wg` is that warpgroup's share of `BM`, 128 is its thread count, and a design that also splits N uses the warpgroup's share of `BN`. Sum every accumulator that's live at once; splitting one tile between two accumulator variables in the same warpgroup doesn't reduce the total. The result must sit well under the consumer's `num_regs`, with real headroom left for addresses, descriptors, loop state, and the epilogue, so "accumulator alone fits" isn't a pass. This rejects a 256×256 tile on eight consumer warps immediately: each of two warpgroups owns 128 rows and needs 256 accumulator registers per thread before anything else. The producer-consumer guide's warp and register accounting supplies the `num_regs` side of the comparison.

## Start From The Per-Dtype Table

| dtype | BM, BN | BK |
|---|---|---|
| FP16 / BF16 / FP8 | {128, 256} | {64, 128} |
| FP32 | {128, 256} | {32, 64} |

These are starting points, not destinations: autotune the `(BM, BN, BK, stages)` cube within the budget. Keep `stages` in 2–5 for software-pipelined kernels; never drop to 1 to free SMEM (all async overlap dies). Never shrink `BM` below 64 or `BK` below the WGMMA minimum (16 for fp16/bf16, 32 for fp8) — the dot falls off the WGMMA pipe.

## Reject BK=K For Large K

Setting `BK=K` when K is large (e.g., 4096) constrains `BM`/`BN` to tiny values (32×32 at fp16, stages=2) and destroys the AI win: more K iterations at much better reuse per iteration wins, and software pipelining hides the latency. Use moderate `BK` (64–128) and maximize `BM×BN` (128–256 each). Prefer `BK=K` only when K < 256, where the whole K fits cheaply and K-loop overhead drops.

## Check Occupancy Against The Tile Size

- **1 block / SM** — acceptable for large tiles (>100 KB SMEM). Requires ≥4 warps (128 threads) for tensor-core saturation; fine when memory-bound or tensor cores are fully utilized.
- **2+ blocks / SM** — preferred when SMEM < 100 KB; CTA-level parallelism hides latency.

If occupancy is low AND the kernel is compute-bound, shrink tiles. If occupancy is low BUT memory-bound, keep the large tiles — they are already optimal. When `Block_Limit_Shared_Mem == 1` with single-wave starvation, apply `hopper-warp-spec-geometry-retune.md` (halve `BLOCK_N` first) before any pipeline change.

## Avoid The Tile Failure Modes

- `BK=K` at large K: `BM·BN` collapses, AI collapses — back off to moderate `BK`.
- Below-floor `BM`/`BK`: HMMA fallback or compile failure, tensor-pipe utilization collapses — floor `BM` at 64.
- SMEM over cap: `OutOfResources` at codegen, unrecoverable by retry — shrink `BN` first, `BM` last.
- Accumulator registers near or above `num_regs`: the tile spills despite fitting SMEM — shrink the warpgroup's M or N share, or give the consumer more warpgroups and recount.
- Chasing occupancy by shrinking a memory-bound tile: loses reuse for no gain — keep the tile.

## Validate The Tile

Verify correctness at the kernel's standard dtype tolerance across shapes and boundary tiles. Confirm the candidate fits the SMEM cap with margin and that the compiled consumer reports no accumulator spills, then re-run NCU to confirm the limiter/occupancy signature improved. Promote only on a stable multi-trial median win.
