# Blackwell Machine Limits

Use this guidance only for NVIDIA Blackwell (GB200/B200, sm_100) targets. Consult these limits before proposing tile sizes, stage counts, warp budgets, TMEM accumulator geometry, or persistent-grid geometry, and prove the candidate fits them.

## Recognize When The Budget Binds

Route to this document when any of these hold:

- Codegen fails with `OutOfResources: shared memory required X > 232448`.
- NCU names `Block_Limit_Shared_Mem` or `Block_Limit_Regs` as the binding limiter while occupancy sits well below the 32-block and 64-warp ceilings.
- NCU shows HMMA instead of tcgen05 on a sm_100 dot, or tensor-pipe utilization collapses after a tile shrink.
- `total_tiles / NUM_SMS` is near 1.0 with the long-scoreboard stall dominant: per-CTA footprint, not pipeline depth, is the lever.
- The kernel is SMEM-comfortable yet spills or shrinks accumulators: TMEM, not SMEM, is the binding budget.

Do not deepen the pipeline or widen the tile until the binding budget is relieved.

## Check The Hard Limits First

These limits fail codegen when exceeded. They are preconditions, not tuning knobs.

| Limit | Value |
|---|---|
| Dynamic SMEM cap (per CTA, opt-in) | 232,448 bytes (227 KB usable) — same hard cap as Hopper |
| TMEM capacity (per SM) | 128 lanes x 512 columns x 32-bit = 256 KB (confirm against the TLX runtime; the allocator may reserve columns) |
| tcgen05 operand rule | B must be SMEM; accumulator lives in TMEM |

Failure modes:

- SMEM over budget fails codegen with `OutOfResources: shared memory required X > 232448`; not recoverable by retry. Keep a 2-4 KB safety margin below the cap when budgeting GEMM-style tiles.
- TMEM over budget (large accumulator tiles, multiple live accumulators) caps the kernel independently of SMEM; relieve with accumulator reuse (`overlapping-tmem-accumulators.md`), not more stages. Fitting TMEM is necessary but not sufficient; promotion still requires a measured win.
- A dot that violates the tcgen05 operand rule does not use the tensor pipe: it falls back or fails to compile. Never move B out of SMEM to relieve SMEM pressure.

## Budget The Soft Limits

These limits reduce occupancy when exceeded, but the kernel still runs.

| Limit | Value |
|---|---|
| Compute capability | 10.0 (sm_100) |
| Unified SMEM pool (per SM) | 233,472 bytes (228 KB); default per block without opt-in is 49,152 bytes |
| SMEM bank structure | 32 banks x 4 bytes |
| Register file (per SM) | 65,536 32-bit registers |
| Max threads (per SM / per block) | 2048 (64 warps) / 1024 |
| Max blocks (per SM) | 32 |
| Warp size | 32 |
| HBM3e (per GPU) | ~184 GB; GB200 pairs two dies over NVLink-C2C |
| tcgen05 CTA grouping | 1-CTA and 2-CTA (`MMA_2SM`): the 2-CTA op splits N across an SM pair |

Size every multi-stage SMEM ring against the per-stage budget before picking tiles:

```
bytes_smem = stages x bytes_per_buffer + epilogue_scratch <= 232,448 - margin
```

`bytes_per_buffer = (M*K + K*N) x bytes_per_elem` for two-operand dot tiles (M/N output tile, K reduction tile), `BLOCK_SIZE x bytes_per_elem` for single-tile reductions; `stages` is typically 2-5; `margin` is 2-4 KB for compiler scratch and barriers. Show the occupancy math in the candidate rationale: per-CTA registers, per-CTA SMEM, per-SM TMEM, and the resulting resident-block count against these ceilings.

Failure modes:

- Register over budget spills to local memory or binds `Block_Limit_Regs`, cutting resident blocks; relieve it before deepening the pipeline. Introspect compiled usage via `kernel.warmup()` + `_init_handles()` (`n_regs`, `metadata.shared`) per the Triton-track `host_launch_introspection_observability` skill — the one registry skill with non-overlapping machine-limits guidance.
- SMEM over budget binds `Block_Limit_Shared_Mem` at one resident block; halve the largest buffer axis before adding stages.
- Unswizzled accesses to the 32-bank SMEM collide and serialize; swizzle or transpose the layout instead of shrinking the tile.
- Dialect note: plain Triton-DSL `tl.dot` keeps its accumulator in registers, so the TMEM row does not apply to non-TLX kernels; the SMEM/register/occupancy rows do.

## Handle SKU Variance

SM count, memory capacity, and per-SM SMEM vary across GB200 / B200 / MIG partitions. Never hardcode them.

- Query the SM count at runtime (`torch.cuda.get_device_properties(...).multi_processor_count`, 152 on the probed GB200 SKU) for wave-count math (`total_tiles / NUM_SMS`); a hardcoded count oversubscribes smaller parts and idles SMs on larger ones.
- One SKU reports 128 KB/SM (~99 KB per block); treat the 227 KB opt-in cap as the sm_100 datacenter ceiling and re-probe the cap on any new part before budgeting.
- Measure effective bandwidth on the target with the profiler instead of assuming a nameplate number; roofline claims require measured bytes and measured time from the same run.

## Validate The Budget

For every candidate that changes tile geometry, stage depth, warp budget, or accumulator footprint, retain evidence that the budget holds: per-CTA SMEM, register, and TMEM totals with the safety margin applied, NCU limiter and occupancy readings before and after with the trigger signature cleared, and stable end-to-end benchmark latency. This document covers budgets only; transfer legality lives in `blackwell-tensor-memory-layout.md` and persistent scheduling overhead in `persistent-clc-scheduling.md`. Treat fitting the limits as necessary but not sufficient; promotion still requires a measured win with passing correctness.
