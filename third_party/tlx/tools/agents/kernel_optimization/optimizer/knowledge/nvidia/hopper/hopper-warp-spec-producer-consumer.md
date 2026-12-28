# Hopper Warp-Spec Producer-Consumer

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels with an inner loop that loads tiles into SMEM and consumes them in compute. It builds the 2-task producer/consumer scaffold that all other Hopper warp-spec patterns extend.

## Recognize When Warp Specialization Wins

Run NCU on the baseline first (Tier-1, a single launch). Apply only when BOTH hold:

- The tensor pipe sits idle a majority of cycles, AND
- the long-scoreboard stall is the top stall component (warps spend a meaningful fraction of issue cycles waiting on DRAM).

Confirming signal: the NCU bottleneck verdict names memory or latency as dominant. Either signal alone is insufficient.

Reject when ANY holds (the rewrite regresses at bit-exact correctness):

- Tensor pipe at or near peak: compute-saturated; the split removes per-CTA registers and adds a starving handshake.
- NCU verdict "well-balanced": no slack to fill.
- Small long-scoreboard share with the tensor pipe on the critical path: grey zone, no headroom.
- Small wall time with multiple resident blocks per SM at the SMEM-binding ceiling and mid-saturation: barrier-amortization trap; consumer register demand exceeds budget and occupancy drops.
- Small wall time with fewer than 2 blocks per SM on a mostly idle SM and HMMA far below peak: every barrier wait lands on the critical path.

Low occupancy alone decides nothing: tensor pipe near peak plus small long-scoreboard means high-register WGMMA (reject; relieve registers instead), while tensor pipe idle plus long-scoreboard on top means memory-bound underutilization (allow).

Without NCU, use the safer-side fallback: `Block_Limit_Regs` binding with regs/thread near the ceiling rejects. Otherwise prefer the simpler chain (software pipelining, PID swizzle, `num_warps` widening) until NCU evidence exists.

## Require Persistent Style First

Warp specialization requires a persistent kernel: a single 1D grid with `for tile_id in range(pid, total_tiles, NUM_SMS)`, grid `(min(NUM_SMS, total_tiles),)`, and `NUM_SMS` from `torch.cuda.get_device_properties(device).multi_processor_count`. Producer and consumer share SMEM and barriers that persist across tiles. If the kernel uses a 2D grid (one CTA per tile), convert it to persistent style first; do not bundle the conversion silently into the warp-spec rewrite.

## Size The Consumer Register Budget

Probe whether the installed TLX supports a default-task budget first, as Calculate Partition Warps And Registers describes; the version string doesn't separate the builds. Where the probe fails, the default can't take an explicit budget, so the consumer budget comes from the table below. Where it succeeds, never leave the default partition on leftover registers: set `num_regs=` explicitly on every partition, the default included, and calculate the values directly as described after the table.

Pick the consumer `num_regs=` value from this table (Hopper warp-spec FA / GEMM, no default-task support):

| Family | Single consumer (`replicate=1`) | Pingpong consumer (`replicate=2`) |
|---|---|---|
| Attention (FA-WS) | 224 | 232 |
| GEMM (GEMM-WS) | 232 | 232 |

```python
with tlx.async_task(num_warps=4, replicate=2, num_regs=232):
```

Sanity-check the table against a per-thread lower bound — normalize warpgroup-wide accumulator storage by the consumer thread count before comparing with the per-thread `num_regs=` budget:

```
per_thread_regs ~= (BLOCK_M_SPLIT * HEAD_DIM * acc_regs) / (consumer_num_warps * 32) + per_thread_softmax_overhead
```

where `BLOCK_M_SPLIT = BLOCK_M / replicate`, `acc_regs` is 1 for fp32 (0.5 for fp16/bf16), and per-thread softmax overhead is ~16/24/40 regs for HEAD_DIM 64/128/256. If this lower bound exceeds the table default, the default under-budgets the consumer — raise it and audit for exotic accumulator dtype or softmax overhead. If the bound sits below the default, the default stands (it is a cap, not a prediction).

Don't overwrite an explicit consumer `num_regs=` that already matches the plan — re-emitting a table value over it is a no-op at best and an override at worst — but don't skip the rest of the check either. Non-default tasks are all-or-none, and an omitted default still needs a value wherever the probe succeeds. Use the canonical keyword `num_regs=N` (`registers=N` is accepted as a compatibility alias).

Where the probe succeeds, don't use the table as the plan; calculate every partition's `num_regs=` directly:

1. Start from full utilization of the register budget: give each explicit partition its calculated requirement, then assign the default partition the remainder of the per-CTA budget instead of accepting whatever is left over implicitly. State the arithmetic in the candidate so the split is auditable.
2. Check the result in NCU before accepting it: read register spills and achieved occupancy together with the kernel's desired usage. If the kernel spills, trade registers back from the partition with slack; if it does not spill and occupancy leaves SMs idle, consider whether the freed budget lets an additional kernel run concurrently, and only keep the split when that concurrency is real.
3. Persistent kernels are the exception: a statically persistent kernel already owns its SMs for the launch lifetime, so do not tune its register split for occupancy without a broader context (what else runs on the device, and whether concurrent kernels are even expected). Non-persistent kernels should tune for occupancy: their CTAs come and go, so headroom left on the table is occupancy another kernel could have used.

## Partition Warps Around The Default Task

Declare exactly one `tlx.async_task("default")`: it owns warps `[0, N)` with `N` = the `num_warps` from the kernel's autotune `triton.Config`. Explicit partitions add warps on top of the default, so always place the task that scales with warp count in the default — in this scaffold, the consumer — and size every explicit partition from its ops' warp minimums:

- WGMMA: at least 4 warps (one warpgroup, 128 threads) per dot group.
- TMA descriptor issue: 1 warp (single-thread issue; elect one thread).

```python
with tlx.async_tasks():  # num_warps=4 in the autotune config
    with tlx.async_task("default"):  # consumer: 4 warps (one WGMMA group)
        ...
    with tlx.async_task(num_warps=1):  # producer: TMA issue only
        ...
```

The default partition is always at least 4 warps: keep the autotune `num_warps` at or above the default task's minimum (a WGMMA default needs 4).

Duplicate the default role with `replicate=N` on the default task: codegen keeps one default region and materializes N-1 additional partitions, each using the kernel config's `num_warps`, preserving `async_task_replica_id()` semantics. Reserve separate task bodies for roles that genuinely differ — do not copy the default body into explicit `async_task(num_warps=4)` blocks just to replicate it.

## Account For Empty Partitions

Total warps must be a multiple of 4. Task `num_warps` sum across the default and every explicit partition: the 4+1 split above totals 5, so 3 empty warps pad the CTA to 8 — allocated but unused, and requesting 24 registers each when the non-default tasks request registers.

Since the empty warps and their registers are paid for anyway, experiment with assigning the spare warps real work: an additional warp group doing redundant work (e.g., recompute over reload) can save SMEM or bandwidth at no extra warp cost.

Budget total allocated warps against 16 as a guideline (no hard warp-specialize cap is enforced in the TLX compiler; Hopper CTAs allow far more) — count the default, explicit partitions, and empty padding against it.

## Calculate Partition Warps And Registers

These formulas describe the backend's allocation (`AllocateWarpGroups`) when some task requests registers; if no task sets `num_regs=`, the compiler emits no `setmaxnreg` at all. Whether the default task accepts an explicit `num_regs=` is a capability of the installed TLX, so check it with a small compile probe rather than trusting the version string — default-task support landed while Beta still reported 3.8.0. When the probe passes, run the arithmetic below to derive each partition's value and write every value explicitly, the default included (see Size The Consumer Register Budget). When it doesn't, the same arithmetic predicts the implicit split the kernel will run with.

Expand replicas before counting anything, and take the maximum across regions:

```
# 1. Warps, per async_tasks region
explicit(region) = sum(num_warps * replicate for non-default tasks)
                 + (default_replicate - 1) * config_num_warps
explicit = max over regions          # the module pads every region to the largest
total    = config_num_warps + ceil(explicit / 4) * 4
empty(region) = total - config_num_warps - explicit(region)
```

A 4-warp default replicated twice plus a 1-warp producer has `explicit = 5` and launches 12 warps, not 8, and several `async_tasks` regions share that one total instead of adding up. Treat 16 total warps as a budgeting guideline, not a cap: nothing in the compiler rejects a larger total, it just pads to whole warpgroups.

```
# 2. Launch budget: maxnreg defaults to None in triton.Config
maxnreg = the Config/launch override if set, else floor8(65536 / (total * 32))
pool    = maxnreg * total * 32
```

The fallback is 256 at 8 warps, 168 at 12, and 128 only at 16, so never budget an 8- or 12-warp kernel against 128. Rounding down to 8 also shrinks the pool below the 65,536-register file — 64,512 at 12 warps — and `pool` is the bound the requests have to fit. On current Beta, a fully explicit split with no override instead derives the launch `maxnreg` from the requested total, clamped to that fallback, so checking the requests against `pool` is still the check that matters.

```
# 3. Registers: warpgroups take their largest request, the rest share what's left
group_regs  = max request among the partitions in each 4-warp group
remaining   = pool - sum(group_regs * threads_g for groups with a request)
                   - (default_regs * default_threads if the default sets num_regs=)
shared_regs = floor8(remaining / sharing_threads)
```

Sharing threads are the default's when it omits `num_regs=`, plus any warpgroup without a request. TLX rejects mixing `num_regs=` across non-default tasks (all or none), so an unbudgeted group arises only when just an unreplicated default sets it — in that case the producer and the padding warps share the remainder and don't drop to 24. Padding partitions request 24 whenever the non-default tasks request registers, and the warpgroup max then decides what their group actually gets.

The common implicit case is the reverse: the non-default tasks set `num_regs=` and the default takes the remainder, `floor8((maxnreg * total_threads - sum(group_regs * threads_g)) / default_threads)`. The tutorial layout shows why the general form matters. With the producer in a 4-warp default and consumers at `replicate=2, num_regs=232`, 12 warps launch with `maxnreg = 168` and the default runs with 40 registers inside its region. Don't substitute `maxnreg + (maxnreg - 24) * worker_warps / default_warps`: that's only the transient value the default reaches at kernel entry if every worker warpgroup surrenders to 24, and it gives 256 (capped) for that same layout.

Placement follows from that, not from a rule that the default must be the consumer. The default absorbs the remainder only when it has no `num_regs=`, which is why putting the producer there and giving the consumers an explicit 232 is valid and fast; once every count is explicit, the placement is a free choice. Decide requests from NCU evidence — cut where the profiler shows registers can be avoided, and where spills are unavoidable put them where they cost least (off the critical path; a spilling producer hurts less than a spilling WGMMA consumer).

Two bounds decide whether any of this takes effect: the fixed requests must fit `pool`, and `shared_regs` must reach 24 (32 when the sharing default has assert or print). A 240/240/32 split at 12 warps adds up to exactly 65,536 and still misses the 64,512 pool. Triton 3.8 drops register optimization silently in both cases, emitting no `setmaxnreg` at all; current Beta reports an error instead. Explicit requests aren't rounded for you either — the frontend rejects a `num_regs=` that isn't a multiple of 8, and only inferred, minimum, and shared values get rounded in the backend — so step any change by 8. Lowering `maxnreg` to trade registers for occupancy is a non-persistent move: a statically persistent kernel already owns its SMs for the launch lifetime, so do not make that trade for one without a broader context (what else runs on the device, and whether concurrent kernels are even expected).

## Check The SMEM Precondition Before Rewriting

Compute this lower bound (bytes) for every autotune config BEFORE rewriting, sizing the manual rings the rewrite will actually allocate — NOT `num_stages` (which is 1 in this scaffold):

```
operand_per_buffer = (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * dtype_bytes
producer_smem      = NUM_BUFFERS * operand_per_buffer
barrier_bytes      ~= 2 * NUM_BUFFERS * 16 + 4 * 16
output_smem        ~= BLOCK_M * BLOCK_N * out_dtype_bytes
extension_smem     += BLOCK_M * BLOCK_N * 4 * ACC_STAGES   # when adding a sink-writer acc ring
smem_bytes         ~= producer_smem + output_smem + barrier_bytes + extension_smem + margin
```

Sum every planned `tlx.local_alloc` (shape × dtype × depth) plus barriers, padding, and a 2–4 KB margin, against the 232,448-byte H100 cap (see `hopper-machine-limits.md`): if the smallest config exceeds the cap, stop and shrink first — `NUM_BUFFERS` (3→2) first, then `BLOCK_N` (256→128), then `BLOCK_M` last. If some configs fit, use the smallest fitting config, not the largest. Default to `NUM_BUFFERS=2` for warp-spec attention; `NUM_BUFFERS=3` adds SMEM pressure without a stable win and belongs only as an extra autotune config.

## Build The Scaffold

Set `num_stages=1` in the `triton.Config` (staging is manual), allocate per-iteration operands as multi-stage rings via `tlx.local_alloc(..., NUM_BUFFERS)` with full/empty barrier pairs, and give per-tile operands single-slot barriers. Pre-compute every `tlx.barrier_expect_bytes` size as `tl.constexpr` BEFORE `tlx.async_tasks()` — arithmetic inside task scope loses constexpr status and fails.

Scoping rules (violations are compile errors or silent corruption):

- `RankedTensorType` producers (`tl.arange`, `tl.zeros`, `tl.load`, tensor arithmetic) go INSIDE the consuming `tlx.async_task`; each task recomputes its own scalars and offsets.
- `tlx.local_alloc`, `tlx.alloc_barriers`, and constexprs go at kernel scope BEFORE `tlx.async_tasks()`.
- Producer and consumer iterate tiles in identical order.

The producer waits empty `phase ^ 1`, expects bytes, and issues `tlx.async_descriptor_load` per operand; the consumer waits full `phase`, computes, and arrives empty. Do not introduce TMA into a kernel that uses pointer loads — keep `tl.load` + `tlx.local_store` + `tlx.fence("async_shared")` + `barrier_arrive`.

## Track Phase With Monotonic Counters

Derive `(buf_id, phase)` from a counter initialized OUTSIDE the tile loop and never reset inside it:

```python
buf_id = accum_cnt % NUM_BUFFERS
phase = (accum_cnt // NUM_BUFFERS) & 1
```

Producer and consumer advance identical counters. Resetting phase per tile deadlocks as soon as per-tile trip counts vary, because the barrier's internal phase no longer matches. Per-tile single-slot barriers use a tile-index counter with depth 1. In multi-phase loops, give different-shaped tensors phase-suffixed names (`_p1`, `_p2`); Triton requires shape consistency per variable.

## Avoid The Known Failure Modes

- Deadlock on tile 2+: phase or counter reset inside the tile loop.
- `WarpSpecializeOp captures RankedTensorType`: tensor op outside `async_task` scope.
- `'tensor' has no attribute 'value'` at `barrier_expect_bytes`: byte size not constexpr.
- SMEM overflow: shape stored into a buffer allocated for another shape.
- Wrong results: producer/consumer tile-order mismatch.
- Sharp regression at bit-exact output on a compute-saturated baseline: the gate misjudged — revert.
- Undersized default: autotune `num_warps` below 4 starves a WGMMA default — raise `num_warps` to at least one warpgroup.
- Copying the default body into explicit warp-group tasks to replicate it: duplicated work and lost `async_task_replica_id()` semantics — use `replicate=N` on the default task instead.
- Sub-multiple-of-4 warp total: the shortfall is allocated as empty warps — size up deliberately or assign the spares redundant work.
- Over 16 total warps: not a cap, but recount with replicas expanded before accepting it — a replicated default is the usual surprise.
- Producer sharing the remainder: when only the default sets `num_regs=`, the producer and padding don't drop to 24 — set `num_regs=` on every task instead.
- Over-reserved pool: requests above `floor8(65536 / total_threads) * total_threads`, or a shared remainder below 24, skip register optimization silently on 3.8 — shrink a request.
- Non-multiple-of-8 `num_regs=`: rejected outright, not rounded up — step all register counts by 8.

## Validate The Rewrite

Verify correctness at the kernel's standard dtype tolerance across shapes, boundary tiles, and repeated launches. Re-run NCU: the long-scoreboard share must fall, the tensor pipe must rise, and `Stall_Barrier` must not balloon. Check the PTX for `setmaxnreg` before trusting any register split, since 3.8 drops the whole optimization without a diagnostic when the pool bounds miss. Promotion requires a stable end-to-end win; fitting the budget is necessary but not sufficient.
