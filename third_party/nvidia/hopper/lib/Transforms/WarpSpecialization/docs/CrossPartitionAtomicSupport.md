# Cross-Partition Run-Once Atomic Support (Dynamic Persistent)

**Files**: `WSAtomicBroadcast.cpp` (the pass), `WarpSpecialization.cpp`
(pipeline wiring), with supporting fixes in `WSCodePartition.cpp` and
`lib/Dialect/TritonGPU/Transforms/WarpSpecialization/OptimizePartitionWarps.cpp`.

## Problem

A dynamic (work-stealing) persistent kernel claims its next tile from a global
counter inside a persistent `scf.while`:

```python
tile_id = tl.program_id(0)
while tile_id < num_tiles:
    ... compute tile ...
    tile_id = tl.atomic_add(tile_counter, 1)   # claim next tile
```

AutoWS clones the persistent `scf.while` once per partition. That is correct for
the *pure* static update (`tile_id += NUM_SMS`) but **wrong** for the
side-effecting `tl.atomic_add`: task-id propagation assigns the atomic (whose
result is the loop-carried value used by every partition) to **all** partitions,
so each warp group bumps the counter independently, diverges onto a different
tile, and the producer/consumer barriers never match → **runtime deadlock**.

## Pass: `doDynamicTileBroadcast`

> Also handles the CLC tile scheduler. The same run-once + broadcast idea applies
> to `tl.clc_tile_scheduler`, whose fetch is the token pair
> `ttng.clc_try_cancel_async` (→ `!ttg.async.token`) + `ttng.clc_read` (→
> `{isValid, x, y, z}`). Those decoded results are the loop-carried values used by
> every partition, so — exactly like the atomic counter — the pass runs the fetch
> once in the owner (producer) partition and broadcasts the decoded results
> through SMEM (the `is_valid` i1 is widened to i32 for the SMEM round-trip). The
> CLC response and completion mbarriers are materialized separately, after
> AutoWS, by the `clc-materialize` pass (see
> `docs/design/triton-clc-tile-scheduler.md`). For clustered launches this state
> is hoisted before the enclosing specialization and threaded through every
> isolated worker region as an explicit capture. The backend's function-entry
> barrier-init publication rendezvous then makes the shared/cluster state
> visible to every CTA without executing a cluster rendezvous from only one
> worker partition.
> `doDynamicTileBroadcast` is the single merged entry that processes both
> `tt.atomic_rmw` and `ttng.clc_read`.

Runs in `WarpSpecialization.cpp::runOnFuncOp` immediately **after**
`doTaskIdPropagate` (so partitions are materialized as `async_task_id`) and
before `doBufferAllocation`. For each `tt.atomic_rmw` it classifies into one of
three cases:

| Case | Condition | Action |
|------|-----------|--------|
| **1. Pass-through** | mapped to a single partition | leave unchanged |
| **2. Transform** | scalar, mapped to *every* partition, and its result is the loop-carried value of an enclosing persistent `scf.while` | run once + broadcast (below) |
| **3. Reject** | any other shape (non-scalar/scatter, strict-subset replication, or not loop-carried) | bail out of WS gracefully |

### Case 2 — transform

`transformAtomic` installs only the **data path** and lets the existing AutoWS
channel machinery provide synchronization:

1. Retag the atomic to the **owner** partition alone (the TMA-load/producer
   partition, located via the loop's `tt.descriptor_load` /
   `async_tma_copy_global_to_local`).
2. In the owner: `tt.splat` the scalar result into a single-element SMEM slot
   (`ttg.local_alloc` at function scope) via `ttg.local_store`.
3. In every partition: `ttg.local_load` the slot and `tt.unsplat` back to a
   scalar.
4. Rewire the `scf.while`'s loop-carried tile id to the broadcast (unsplat)
   value, so the atomic now feeds only the slot store and is cloned into the
   owner partition alone.

The producer→consumer synchronization is **not** hand-synthesized. Because the
`local_store` (owner) and `local_load` (all partitions) form an ordinary
cross-partition SMEM dependency, `doCodePartition` turns it into (N) SMEM
channels with the correct full/empty mbarriers and phase — i.e. the broadcast is
expressed in terms of an existing, tested AutoWS channel rather than a bespoke
handshake. The slot `local_alloc` carries `ttg.tile_broadcast_slot`: since every
consumer reads each slot use exactly once at the same point of the loop,
`createToken` gives all consumers one shared token, i.e. one full/empty mbarrier
pair per slot whose empty barrier counts one arrival per consumer partition
(`ttg.token_num_consumers`), and the owner publishes each tile id with one empty
wait and one full arrive.

### Case 3 — graceful reject

`doDynamicTileBroadcast` returns `failure()`. The caller then calls the canonical
`removeWarpSpecMetadata(funcOp)`, which strips **both** the partition ids
(`ttg.partition`) and the task ids (`async_task_id`) from every op, plus the WS
loop attributes (`tt.warp_specialize`, `ttg.partition.stages`,
`ttg.partition.types`, `ttg.warp_specialize.tag`). The kernel is left
unspecialized-but-compilable (never a crash/assert). This is the same teardown —
one shared helper — used by the other AutoWS bail-outs (`numWarps < 4`, `scf.if`
else-block) and by `PartitionSchedulingMeta`'s warp-budget reject;
`removeWarpSpecMetadata` clears `async_task_id` too because this reject runs
*after* propagation, unlike the earlier bail-outs.

## Two supporting fixes this feature required

1. **`scf.while` phase for a direct channel producer** (`WSCodePartition.cpp`).
   The broadcast channel's producer (`local_store`) lives directly in the
   persistent `scf.while` after-region. The buffer-index/phase computation only
   handled a producer inside an `scf.for`; a producer directly in a `scf.while`
   fell back to a **constant phase**, so the channel's mbarrier parity did not
   toggle across persistent iterations → deadlock. The fix routes a
   `scf::WhileOp`-parented producer through `getBufferIdxAndPhase` (which, via
   `getAccumCount`, resolves the counter from the while's after-region args),
   exactly as for `scf.for`.

2. **Single-element tensors excluded from register-class estimation**
   (`OptimizePartitionWarps.cpp`). The scalar round-trips through SMEM as a
   single-element `tensor<1xi32>`. Counting it would flip an otherwise
   non-tensor partition into the "tensor" register class (request `-1` instead
   of the fixed minimum), which shifts warp-group register budgeting. The fix
   ignores single-element tensors for the register estimate while still
   relayouting them when a partition's warp count changes.

## Tunable: broadcast depth

The broadcast-channel depth is a compile-time knob, not an env var:

- Python: `knobs.nvidia.ws_tile_prefetch_depth` (default 1).
- Threaded to the `nvgpu-warp-specialization` pass as the `tile-prefetch-depth`
  option (`Passes.td` → `triton_nvidia.cc` → `compiler.py`).

`depth` is the number of buffer slots the tile-id broadcast channel is
multi-buffered with. Depth 1 is the single-stage broadcast (producer and
consumers move in lockstep on the tile id). For `depth > 1`, `transformAtomic`
stamps the requested count (`kAtomicBroadcastCopiesAttrName`, defined in
`CodePartitionUtility.h`) on the broadcast slot's `local_alloc`, and the memory
planner (`allocateSmemBuffers`, phase 1) **pins** that buffer to `depth` copies —
so the otherwise non-innermost (`P4_Other`) broadcast channel is not left
single-buffered. The alloc becomes shape `{depth, 1}` and the accumCnt already
threaded through the persistent `scf.while` rotates the slot/phase across
iterations, exactly as for any other multi-buffered while-region channel. This
lets the owner/producer claim and publish up to `depth` tile ids ahead of the
slower consumer partitions (e.g. the epilogue), so the persistent loop does not
serialize on the tile-id handoff. (`depth <= 1` is treated as the single-stage
broadcast.)

No explicit drain-on-exit is required: the terminating tile id (the first claim
`>= num_tiles`) flows through the *same* broadcast channel and must be loaded by
every partition to evaluate its own `while` condition, so the producer's store
count and each consumer's load count stay balanced across the loop exit
regardless of `depth` — the multi-buffer only adds bounded run-ahead
backpressure, never an unconsumed slot.

Only the atomic tile-counter path multi-buffers on `depth`; the CLC fetch
broadcast (`transformCLC`) is single-stage.

## Tests

- E2E: `test_tutorial09_matmul_tma_dynamic_persistent_while_loop_warp_specialize`
  (un-xfailed; runs on Hopper or Blackwell) asserts correctness for
  `EPILOGUE_SUBTILE ∈ {1,2,4}`.
- LIT: `test/Hopper/WarpSpecialization/ws_atomic_broadcast_transform.mlir`
  (case 2 — exactly one atomic + broadcast) and `ws_atomic_broadcast_reject.mlir`
  (case 3 — no WS / no partition ids / no task ids left, atomic preserved).
