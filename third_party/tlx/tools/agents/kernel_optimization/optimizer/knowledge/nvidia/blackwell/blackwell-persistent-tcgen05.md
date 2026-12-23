# Blackwell Persistent tcgen05 GEMM

Use this guidance only for NVIDIA Blackwell (sm_100+) tcgen05 GEMM kernels that accumulate into a TMEM buffer via `tlx.async_dot` and currently launch one CTA per output tile, so every tile re-pays descriptor builds, SMEM/TMEM allocation, and accumulator zeroing.

## Skip Kernels That Are Already Persistent

Do not re-apply when ALL hold: the grid is 1D and SM-bounded (`(min(NUM_SMS, num_tiles),)`); the kernel loops `for tile_id in range(start_pid, num_tiles, tl.num_programs(0))`; `tl.program_id(0)` feeds the loop start, never a tile index directly. Re-applying double-strides the loop and drops tiles. (Shared with the Triton-track `persistent_kernel` skill; what follows is the TLX tcgen05 specialization: TMEM accumulator reuse with per-tile re-init, SMEM-ring phase carried across tiles, and TMA-descriptor hoisting.)

## Gate On Wave Count And Tile Uniformity

Convert only when `num_tiles > NUM_SMS` (otherwise the walk is a single-wave no-op) AND (`num_tiles <= 4 * NUM_SMS` OR the per-tile prologue is expensive OR the kernel is long-running). The 4x threshold is a starting heuristic, not a hard rule — A/B it with `do_bench` (see Validate) before committing. Reject when `num_tiles > 4 * NUM_SMS` with a cheap prologue (the hardware wave queue already hides launch cost; persistence serializes prologues and regresses) and when per-tile cost is imbalanced across waves (grouped/ragged GEMM, skewed K) — a static `tile_id += NUM_SMS` round-robin idles fast SMs. Route imbalanced multi-wave launches to dynamic CLC scheduling instead; see `persistent-clc-scheduling.md`, which owns CLC overhead and coordinate handling — this doc owns only the static walk CLC is layered on.

## Shrink The Grid And Walk Tiles

Launch one CTA per SM, query `NUM_SMS` at runtime (GB200/B200/MIG differ), stride by `tl.num_programs(0)` (correct when the grid caps to `num_tiles < NUM_SMS`), and decode `(pid_m, pid_n)` with the `GROUP_M` swizzle so each CTA's tiles cluster in L2:

```python
grid = (min(NUM_SMS, num_tiles),)   # NUM_SMS from device properties
start_pid = tl.program_id(0)
num_progs = tl.num_programs(0)
for tile_id in range(start_pid, num_tiles, num_progs):
    group_id = tile_id // (GROUP_M * num_pid_n)
    ...
```

## Hoist Descriptors And Reuse The Accumulator

Build TMA descriptors, the SMEM operand ring + barriers, and the single `BLOCK_M x BLOCK_N` fp32 TMEM accumulator ONCE before the tile loop; only per-tile offsets move. Re-initialize the reused accumulator every tile with `use_acc=False` on the first K-iter (`D = A @ B`), `use_acc=True` after — forgetting this bleeds tile N-1's result into tile N. Drain each tile's last MMA with `barrier_wait(dot_bar)` before `local_load`:

```python
for k in range(0, tl.cdiv(K, BLOCK_K)):
    ...
    tlx.async_dot(a_smem, b_smem, acc_tmem, use_acc=k > 0,
                  mBarriers=[dot_bars[0]], out_dtype=OUT_DTYPE)
    tlx.barrier_wait(dot_bars[0], phase)
    phase = phase ^ 1
result = tlx.local_load(acc_tmem)   # per tile, after the drain
```

## Carry Phase Continuously Across Tiles

Declare `phase` once before the tile loop and only ever `phase = phase ^ 1` per K-iter; the SMEM-ring and dot barriers persist across tiles, so resetting `phase = 0` per tile desyncs the expected phase and deadlocks. With a multi-stage ring, carry the monotonic `accum_cnt` counter across tiles and derive `(buf, phase)` from it.

## Avoid The Persistent Failure Modes

- Always-`use_acc=True` on a reused accumulator: tile 0 correct, every later tile adds the previous tile's sum.
- Per-tile `phase = 0` reset: deadlock or wrong results after tile 0.
- Allocations inside the tile loop: no speedup (prologue still per tile).
- Grid left at `num_tiles`: every tile computed `NUM_SMS` times.
- Stride from a Python `NUM_SMS` constant instead of `tl.num_programs(0)`: wrong stride when capped.
- `local_load` before the dot-bar drain: reads a still-flying accumulator.

## Validate The Conversion

Check output against the non-persistent baseline at workload tolerance (`atol=1e-1, rtol=1e-1` for fp16 randn GEMM) on multi-tile and tail shapes, then A/B `do_bench` at the deployment shape — identical output with a wall-time regression means the wave-count gate misjudged, so keep native. On a tie, keep native for simplicity.
