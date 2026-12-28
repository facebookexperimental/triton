# Blackwell Enable CLC

Use this guidance only for NVIDIA Blackwell (sm_100+) persistent TLX kernels that use `tlx.async_tasks()` warp specialization with `for idx in range(0, tiles_per_sm):` tile loops and a grid capped at `min(NUM_SMS, total_ctas)`. For scheduling-overhead reduction and structured CLC coordinates once CLC is enabled, see `persistent-clc-scheduling.md`.

## Gate Enablement On The Persistent Pattern

Apply only when ALL hold: the kernel uses `tlx.async_tasks()`; compute/load tasks iterate tiles with `for idx in range(0, tiles_per_sm):` plus `tile_idx += num_progs`; the grid function limits CTAs to `min(NUM_SMS, total_ctas)`. CLC composes WITH software load balancing — best results come from SW LB + CLC together, and the win is largest without SW LB. Requires sm_100+.

## Add The USE_CLC Autotune Flag

Thread a `USE_CLC: tl.constexpr` flag through the autotune config generator (default `use_clc=[False]`, sweep `use_clc=[True]` at the call site) and add it to the kernel signature. Keep the non-CLC path as the fallback; gate every CLC edit below on `USE_CLC` so one binary serves both schedulers.

## Create The CLC Context Before async_tasks

Insert before `with tlx.async_tasks()`:

```python
if USE_CLC:
    clc_context = tlx.clc_create_context(<num_warp_groups>)
```

Count consumer tasks — the argument is the number of tasks that call `clc_consumer` (in the tutorials, every task including the epilogue), with `replicate=N` counted as N: five tasks where one has `replicate=2` gives 4 + 2 = 6. Under-counting starves the CLC mbarrier pool; over-counting wastes SMEM on unused barriers.

## Convert Tile Loops To While Plus Consumer

Replace each `for idx in range(0, tiles_per_sm):` loop in compute/load tasks:

```python
clc_phase_consumer = 0
idx = 0
has_more_tile = True
while has_more_tile:
    # ... existing tile logic ...
    if USE_CLC:
        tile_idx = tlx.clc_consumer(clc_context, clc_phase_consumer)
        clc_phase_consumer = clc_phase_consumer ^ 1
        has_more_tile = tile_idx != -1
    else:
        tile_idx += num_progs
        idx += 1
        has_more_tile = idx < tiles_per_sm
```

In the epilogue (default) task only, add the producer at the START of each iteration and the `clc_consumer` call at the END — the epilogue controls tile distribution and also consumes its next tile there; only one task may produce:

```python
if USE_CLC:
    tlx.clc_producer(clc_context, clc_phase_producer)
    clc_phase_producer = clc_phase_producer ^ 1
```

Producer phase starts at 1, consumer phase starts at 0; both toggle with `phase ^ 1`. Every task must advance the CLC phase exactly once per consumed response or phases diverge and tiles are skipped or duplicated.

## Open The Grid And Guard Tile -1

Remove the CTA cap when CLC is on — CLC needs full grid residency to coordinate across blocks:

```python
def grid_persistent(META):
    total_ctas = compute_total_tiles(META)
    if not META["USE_CLC"]:
        total_ctas = min(NUM_SMS, total_ctas)
    return (total_ctas, 1, 1)
```

`tlx.clc_consumer` returns -1 when no tiles remain. Guard tile processing with the existing per-tile validity predicate: `if tile_idx != -1 and <existing predicate>:`. An unguarded -1 indexes tile -1 and corrupts the tail.

## Avoid The CLC Failure Modes

- Producer in a non-epilogue task: tiles are distributed twice; keep the producer in the epilogue only.
- Consumer phase not toggled per iteration: the mbarrier handshake replays the same tile.
- Grid left capped at `NUM_SMS`: CLC cannot establish full residency and the win disappears.
- Missing -1 guard: negative tile index on the drained tail.
- `USE_CLC` not constexpr-gated: dead scheduler branches survive into the binary and bloat the loop.

Triton-track note: no same-topic Triton-DSL skill exists (`persistent_kernel` covers the persistent scaffold, `triton_dsl_warp_spec_adoption` covers compiler-managed warp-spec; neither touches CLC). The `tlx.clc_*` API is TLX-only with no Triton-DSL equivalent.

## Validate The CLC Conversion

Verify correctness across multi-wave and single-wave shapes, uneven tile counts, and repeated launches; confirm the non-CLC fallback path is bit-identical to baseline. Promotion requires a stable end-to-end win with `USE_CLC=True` over both the plain persistent baseline and SW LB alone.
