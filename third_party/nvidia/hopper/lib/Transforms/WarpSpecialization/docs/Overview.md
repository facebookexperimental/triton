# AutoWS Overview

Automatic Warp Specialization (AutoWS) is a compiler optimization that
partitions a kernel's operations into specialized warp groups — typically a
**producer** group that handles memory loads and a **consumer** group that
handles computation (MMA/tensor core ops). By assigning different hardware
resources to each group, warp specialization enables overlap of memory
transfers, CUDA core work, and tensor core work, improving SM utilization.

## Pipeline

The AutoWS pipeline is defined in the adjacent `WarpSpecialization.cpp`. It
orchestrates sub-passes as function calls within a single monolithic pass:

```
doTaskPartition          (Hopper only; skipped on Blackwell)
  → doTaskIdPropagate
  → doDynamicTileBroadcast  (run-once tile-id: atomic counter + CLC fetch)
  → doDataPartition      (via nvgpu-ws-data-partition when requested)
  → doPingPongPrep       (optional, if pingpongAutoWS is set)
  → doConvertDescriptorLoadsToNVWS
  → doBufferAllocation
  → doMemoryPlanner
  → doCodePartition
  → doPingPongSync       (optional)
  → doTokenLowering
  → doLoopSchedulePreprocessing + scheduleLoops  (external, not in this directory)
  → SoftwarePipeliner::lowerLoops
  → peelPartitionLoops   (first masked tile vs. unmasked remainder)
  → SoftwarePipeliner::expandLoops
```

`TRITON_USE_META_WS` is decided per module. `make_ttgir` enables the Meta WS
pipeline only for a module that requests warp specialization (a
`tt.warp_specialize` loop, an op with a partition or async task id, or an
existing `ttg.warp_specialize` region), or that uses the modulo or LLM
scheduler, and records the result as the module's `ttg.use_meta_ws`
attribute. C++ passes read that attribute through `isMetaWSEnabled` and fall
back to the environment variable only when it is absent. Because the decision
is per module, a kernel with a warp-specialized loop also gets the Meta WS
pipeline choices on its other, non-warp-specialized loops.

On Blackwell, task assignments are expected to come from an earlier partition
scheduling pass (`PartitionSchedulingMeta`) rather than `doTaskPartition`.
Data partitioning is not Hopper-only; it can run as the separate
`nvgpu-ws-data-partition` pass when an explicit data partition factor or warp
group configuration requires per-consumer slices.

For a non-persistent unified scheduler, the single-trip `scf.while` is kept
through data partitioning and the initial loop schedule. The
`triton-simplify-single-trip-while` pass then forwards the outer AutoWS
attributes to the scheduled inner `scf.for` loop and inlines the while before
`PartitionSchedulingMeta` assigns partitions. Physical `ttg.warp_specialize`
regions are created later by `specializeRegion` during `doCodePartitionPost`.

Before `PartitionSchedulingMeta`, the Meta WS backend runs
`nvgpu-sink-broadcast` to move `tt.broadcast` producer chains next to their
elementwise users. This keeps broadcasts and their value materialization, such
as a descriptor load followed by an extend, associated with their use after
other operands, such as TMEM loads, have been prepared. A pointer `tt.load`
whose result holds at most four distinct values per thread (for example a
`[BLOCK_M, 1]` per-row statistic) is left in place, so it is issued before the
accumulator wait; only the cast/broadcast chain above it moves.

After physical AutoWS lowering, `triton-nvidia-interleave-tmem` chooses TMEM
load locations for latency and register liveness. The immediately following
`triton-nvidia-unify-ws-barrier-locations` pass can then co-locate a related
TMA-ready wait and TMEM-ready wait and order their operands for register
materialization. Waiting first means the operand reorder does not move the
TMEM acquire earlier or extend the asynchronous producer interval. See
[WS Barrier Location Unification](WSBarrierLocationUnification.md).

For explicitly enabled dependent 2-CTA matmul graphs, the backend runs
`nvgpu-analyze-2cta-dependencies` after matmul acceleration and before 2-CTA
descriptor-load rewriting. It follows the SSA chain into each collaborative
MMA and marks collective contractions separately from operands that require a
peer gather. `nvgpu-plan-2cta-exchange` then inserts an abstract gather before
buffer allocation. After AutoWS and software pipelining,
`nvgpu-materialize-2cta-exchange` reuses the planned dQ shared buffer for the
local and remote halves and lowers the gather to DSMEM stores and barriers.

The TMA store wait pipeline is enabled by default and can be disabled with the
`nvgpu-warp-specialization` pass option `tma-store-pipelining=false`. Disabling
it skips wait annotation, annotation validation, and wait reordering; it does
not disable early TMA store lowering.

## Register Budgets

`minRegAutoWS` and `maxRegAutoWS` control the per-thread register budgets used
when AutoWS assigns registers to non-tensor and tensor partitions. If either
knob is provided from the Python frontend, its value must be divisible by 8 so
the emitted register allocation matches the backend warp-group granularity.
Relay partitions contain no register-resident tensors, so they use the same
`minRegAutoWS` budget as other non-tensor partitions. A separate relay-specific
tuning knob can be added if future performance measurements justify one.

How these knobs and the `maxnreg` compile option turn into per-partition
`setmaxnreg` values, and when that allocation silently does not happen, is
described in [Register Budgets](RegisterBudgets.md).

## Persistent loops (`scf.for` and `scf.while`)

A static-persistent kernel's outer (tile) loop may be either an `scf.for` or an
`scf.while` (e.g. `while tile_id < num_tiles: ... tile_id += NUM_SMS`). Both are
first-class: warp-group cloning (`SpecializeWhileOp`), task-id propagation, data
partitioning, and barrier handling all accept `scf::WhileOp`. The cross-tile
accumulation-counter threading — seeding/carrying `accumCnt` through the while's
init operands, before/after block args, `scf.condition`, and `scf.yield`,
including the direct accumulator channel and reuse-group (subtiled-epilogue
staging) counters — is described in
[Accumulation Counters](AccumulationCounters.md#persistent-scfwhile-loops). The
redundant accumulator zero-store removal that avoids a cross-tile race also
recognizes the `scf.while` outer loop (same doc).

## File Map

| File | Function / Pass | Description |
|------|----------------|-------------|
| `WarpSpecialization.cpp` | `NVGPUWarpSpecialization` | Top-level pipeline orchestration |
| `SinkBroadcast.cpp` | `nvgpu-sink-broadcast` | Pre-partition peephole that sinks `tt.broadcast` producer chains to elementwise users |
| `PartitionSchedulingMeta.cpp` | `nvgpu-partition-scheduling-meta` | Partition scheduling for Blackwell (assigns `ttg.partition` attributes), including ordered-subset-carry `scf.while`. See [PartitionSchedulingMeta.md](PartitionSchedulingMeta.md); downstream dynamic/CLC validation is tracked in [WarpSpecializeWhileLoops.md](WarpSpecializeWhileLoops.md) |
| `Analyze2CTADependencies.cpp` | `nvgpu-analyze-2cta-dependencies` | Classifies dependent 2-CTA MMA operand chains as collective contractions or peer gathers before AutoWS; see [AutoWS2CTABackwardPlan.md](AutoWS2CTABackwardPlan.md) |
| `Plan2CTAExchange.cpp` | `nvgpu-plan-2cta-exchange` | Inserts an abstract peer-gather SSA dependency before AutoWS scheduling and memory planning |
| `Materialize2CTAExchange.cpp` | `nvgpu-materialize-2cta-exchange` | Lowers planned peer gathers after pipelining; BM64 completes on the existing AutoWS full barrier, while BM128 uses the relay design documented in [AutoWS2CTABackwardPlan.md](AutoWS2CTABackwardPlan.md) |
| (frontend) | `tl.range` / `tl.condition` → `tt.*` loop attrs | The user-facing AutoWS/pipelining annotations, their IR attributes and consumers, and what works on `scf.while` today: [AutoWSAnnotations.md](AutoWSAnnotations.md) |
| `WSTaskPartition.cpp` | `doTaskPartition` | Assigns `async_task_id` to anchor ops (loads, dots, stores) — Hopper only |
| `TaskIdPropagation.cpp` | — | `TaskIdBackwardPropagation` sparse dataflow analysis |
| `WSTaskIdPropagate.cpp` | `doTaskIdPropagate` | Runs analysis and materializes task IDs |
| `WSAtomicBroadcast.cpp` | `doDynamicTileBroadcast` | Cross-partition run-once "claim next tile" support: run a dynamic-persistent tile-id producer once and broadcast it, for both a `tt.atomic_rmw` counter and a CLC tile-scheduler fetch (`ttng.clc_read`) — or gracefully reject unsupported shapes. See [CrossPartitionAtomicSupport.md](CrossPartitionAtomicSupport.md) |
| `WSDataPartition.cpp` | `doDataPartition` / `nvgpu-ws-data-partition` | Splits ops along M/N dimensions across warp groups |
| `PingPong.cpp` | `doPingPongPrep` / `doPingPongSync` | mbarrier-pair insertion for ping-pong scheduling |
| `WSCodePartition.cpp` | `doBufferAllocation` | Channel discovery and SMEM/TMEM allocation hoisting (pre-pass) |
| `WSBuffer.cpp` | `appendAccumCntsForOps` | Accumulation counter infrastructure for multi-buffer indexing |
| `WSMemoryPlanner.cpp` | `doMemoryPlanner` | Plans SMEM and TMEM allocation (multi-buffering, liveness) |
| `WSCodePartition.cpp` | `doCodePartition` | Creates channels, inserts async copies and barriers |
| `PartitionLoopPeeling.cpp` | `peelPartitionLoops` | After scheduled-load lowering, peels a partition-local first iteration when `iv < lb + step`, folding the masked prologue and unmasked remainder predicates |
| `WSLowerMem.cpp` | `doConvertDescriptorLoadsToNVWS` / `optimizeTMALoads` | Converts `tt.descriptor_load` to buffered `nvws.descriptor_load` before buffer hoisting, then lowers it to async TMA copies after planning |
| `WSSpecialize.cpp` | `specializeRegion` | Clones ops into `ttg.WarpSpecializeOp` regions |
| `WSLowerToken.cpp` | `doTokenLowering` | Lowers `ProducerAcquireOp`/`ConsumerWaitOp` to hardware barriers |
| `WSTMAStoreLowering.cpp` | `doTMAStoreLowering` | Pre-pass lowering of `tt.descriptor_store` for WS visibility |
| `WSTMAStoreLowering.cpp` | `doAnnotateTMAStoreWaits` | Annotate TMA store waits with multi-buffer rotation count |
| `WSTMAStoreLowering.cpp` | `doValidateTMAStoreAnnotations` | Safety check: strip invalid annotations |
| `WSTMAStoreLowering.cpp` | `doTMAStoreWaitReorder` | Reschedule TMA store waits using SWP CoarseSchedule |
| `TMEMAlloc1D.cpp` | `TMEM1DAllocator` | 1D tensor memory allocation for cross-partition values |
| `TMemBarrierInsertion.cpp` | `triton-nvidia-gpu-tmem-barrier-insertion` | Inserts CTA barriers for TMEM reuse and elides hazards proven warp-local; see [TMEMBarrierInsertion.md](TMEMBarrierInsertion.md) |
| `InterleaveTMem.cpp` | `triton-nvidia-interleave-tmem` | Sinks TMEM allocations and loads, then restores their WS barriers |
| `UnifyWSBarrierLocations.cpp` | `triton-nvidia-unify-ws-barrier-locations` | Co-locates related AutoWS TMA/TMEM waits, then orders TMEM before streamable SMEM broadcast operands |
| `CodePartitionUtility.cpp` | — | Channel data structures, operand D handling, barrier fusion, buffer management |
| `Utility.cpp` | — | `AsyncTaskId` helpers, `OpBuilderWithAsyncTaskIds` |

### Headers

| File | Description |
|------|-------------|
| `Utility.h` | `AsyncTaskId` typedef, `OpBuilderWithAsyncTaskIds`, `LoopScheduleInfo`, task ID helpers |
| `TaskIdPropagation.h` | `TaskId` lattice, `TaskIdLattice`, `TaskIdBackwardPropagation` analysis |
| `CodePartitionUtility.h` | `Channel`, `AllocChannel`, `TmemAllocChannel`, `ReuseGroup`, `ReuseConfig`, `CommChannel` |
| `TMEMUtils.h` | `TMEM1DAllocator`, `sliceAndReinterpretMDTMEM`, `createTMEMDesc` |
| `WSBarrierAnalysis.h` | `WSBarrierAttr`, `buildChannelGraph`, `buildWSBarrierOrderedRegionRanges`, `injectChannelGraph` — channel graph and ordered-region construction for barrier constraints |
| `WSBarrierReorder.h` | `canAdvanceWSBarrier`, `canAdvanceWSBarrierArrivePastWait`, `sinkWSArrives`, `raiseWSWaits`, `buildBarrierToMemoryOpMap`, `optimizeWSBarrierLocations` — barrier reordering utilities consumed by `InterleaveTMem` |

## Glossary

| Term | Definition |
|------|-----------|
| **Partition** | A group of operations assigned to run on the same warp group. Identified by a partition ID (integer). |
| **Async Task** | Synonym for partition. Identified by `async_task_id` attribute on ops. |
| **Channel** | A producer-consumer data dependency between partitions. Can be SMEM-backed (`AllocChannel`) or TMEM-backed (`TmemAllocChannel`). |
| **Reuse Group** | A set of channels sharing a single physical buffer (`buffer.id`). See [ReuseGroups.md](ReuseGroups.md). |
| **Multi-buffering** | Allocating N copies of a buffer so the producer can fill copy N+1 while the consumer reads copy N. Controlled by `buffer.copy`. |
| **Operand D** | The MMA accumulator — the TMEM allocation that both receives MMA output and carries accumulated results across loop iterations. |
| **Ping-pong** | mbarrier-pair-based mutual exclusion between two consumer partitions executing expensive ops. |
| **Stage / Phase** | Pipeline stage index (which buffer slot) and phase (parity bit for mbarrier wait/arrive). |
| **Token** | Abstract synchronization primitive (`CreateTokenOp`) that is lowered to hardware mbarrier pairs. |
| **AccumCnt** | Accumulation counter — a loop-carried value that tracks the current buffer slot for multi-buffered channels. |

## Further Reading

- [Task Partitioning & ID Propagation](TaskPartitionAndPropagation.md) — how ops are assigned to partitions
- [Cross-Partition Run-Once Atomic Support](CrossPartitionAtomicSupport.md) — dynamic-persistent tile-id `atomic_add` broadcast
- [Dynamic Persistent AutoWS Gaps](DynamicPersistentAutoWSGaps.md) — current inner-loop support, outer-while blockers, and completion criteria
- [Data Partitioning](DataPartition.md) — splitting tensor dimensions across consumer warp groups
- [Code Partitioning](CodePartition.md) — channel discovery, buffer creation, sync insertion
- [Code Specialization](CodeSpecialization.md) — how ops are cloned into WarpSpecializeOp regions
- [Partition Loop Peeling](PartitionLoopPeeling.md) — first-tile control-flow peeling after physical specialization
- [Memory Lowering](MemoryLowering.md) — async copy creation and TMA store lowering
- [Register Budgets](RegisterBudgets.md) — `minRegAutoWS` / `maxRegAutoWS` / `maxnreg` → per-partition `setmaxnreg`
- [TMA Descriptors](TMADescriptors.md) — host-side `TensorDescriptor` vs device-side `tl.make_tensor_descriptor` under AutoWS
- [Auto-TMA Promotion](AutoTMAPromotion.md) — `auto_tma`: TTIR rewrite of pointer loads/stores into TMA descriptor ops before AutoWS
- [Token & Barrier Lowering](TokenBarrierLowering.md) — lowering abstract tokens to hardware mbarriers
- [Buffer Allocation](BufferAllocation.md) — channel discovery and SMEM/TMEM allocation hoisting
- [Accumulation Counters](AccumulationCounters.md) — accumulation counter infrastructure for multi-buffering
- [Operand D Handling](OperandDHandling.md) — MMA accumulator lifecycle through WS
- [TMEM Allocation Heuristics](TMEMAllocationHeuristics.md) — TMEM memory planning algorithms
- [TMEM Barrier Insertion](TMEMBarrierInsertion.md) — physical-address ownership rules for warp-local barrier elision
- [SMEM Allocation Design](SmemAllocationDesign.md) — SMEM budget-aware allocation
- [Memory Planner Search](MemoryPlannerSearch.md) — high-level guide to the TMEM/SMEM plan-space allocator (heuristics → search → post-pass, module seams, knobs)
- [Barrier Fusion](BarrierFusion.md) — TMA fusion, tcgen05_commit combining
- [Barrier Constraints](BarrierConstraints.md) — generic barrier constraints and WSBarrier reordering metadata
- [WS Barrier Ordered Region Tracking](WSBarrierOrderedRegionTracking.md) — V2 ordered-region metadata for overlapping channel graphs
- [WS Barrier Location Unification](WSBarrierLocationUnification.md) — post-interleave co-location of related TMA-ready and TMEM-ready waits
- [Reuse Groups](ReuseGroups.md) — buffer sharing mechanics
- [Ping-Pong Scheduling](PingPongScheduling.md) — mbarrier-pair insertion for expensive ops
- [Utilities](Utilities.md) — `OpBuilderWithAsyncTaskIds`, task ID helpers, location utilities
- [Memory Planner Visualization](MemoryPlannerVisualization.md) — debug DOT graph tools
- [TMA Store Wait Pipeline](TMAStoreWaitPipeline.md) — annotation, reordering, and lowering of TMA store waits
- [Debugging Accuracy / Deadlocks](DebuggingAccuracyAndDeadlocks.md) — triage process for AutoWS wrong-results / hang bugs (tools, skills, methodology)
