# Hopper Advanced Orchestration

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels that already have working orchestration (pipelined SMEM ring, warp-spec scaffold, persistent grid, or all three) and need an incremental transform. For cold-start rewrites from vanilla Triton, use `hopper-warp-spec-producer-consumer.md` instead.

## Promote cp.async Loads To TMA

Apply when the loop uses `tlx.async_load` + commit/wait groups (PTX `cp.async`), tile shapes are `tl.constexpr`, outer strides are 16-byte aligned, both operands feed `tlx.async_dot` directly from SMEM (no `tlx.local_load` register round-trip), and there are no iteration-dependent mask shape changes.

Preserve `NUM_STAGES` and `buf = k % NUM_STAGES` indexing. Replace pointer bumps and commit/wait groups with one descriptor per operand, an mbarrier ring, and phase toggling:

```python
desc_x = tl.make_tensor_descriptor(x_ptr, [M, K], [stride_xm, stride_xk], [BM, BK])
barriers = tlx.alloc_barriers(NUM_STAGES)
# prefill: tlx.barrier_expect_bytes(bar, 2*BM*BK + 2*BK*BN)  # INLINE arithmetic
#          tlx.async_descriptor_load(desc_x, x, [pid_m*BM, i*BK], bar)
# loop: barrier_wait(bar, phase); bounds-guard prefetch with `if i < tl.cdiv(K, BK):`
```

Delete every `async_load_commit_group`, every pointer bump, and every dynamic mask (TMA zero-fills OOB), and add `phase` init + toggle. Don't add `triton.set_allocator(...)` to a library launcher, because that replaces the allocator the caller configured. Prefer host-built descriptors when launch-time shapes allow them, since they need no allocator at all (see `hopper-host-tma.md`). If the kernel genuinely needs device descriptors, including `tlx.make_tensor_descriptor(desc_ptr=...)` over `tlx.allocate_tensor_descriptor` slots, say plainly that the application or test harness must configure an allocator for the kernel's global scratch; keep the `set_allocator` call itself in tests and benchmarks that own their context. Apply this promotion BEFORE the warp-spec migration below, which requires the register-staging pattern gone.

## Migrate A Pipelined Kernel To Warp-Spec

Apply when the kernel is pipelined (single warp group, `NUM_STAGES >= 2`, no `tlx.async_tasks()` block) with trivial cleavage: only loads in the producer half, only `async_dot` + drain in the consumer half. REFUSE when ANY holds: input contains `tlx.async_dot_wait(N>=1, ...)` chained-wait (the destination consumer must drain `wait(0)` before `barrier_arrive(empty)`); the reduction loop is too shallow to amortize per-iter barrier overhead; cleavage is non-trivial (intra-loop reductions, dual interleaved dots — full rewrite instead).

Preserve `NUM_STAGES`. Rename the existing ring to `full_bars`, add parallel `empty_bars`, hoist byte-count constexprs ABOVE `with tlx.async_tasks():`, and recompute `pid`/offsets independently inside each task (cross-task capture is forbidden). The consumer allocates `acc` inside its own task, drains `async_dot_wait(0, acc)`, and owns the epilogue.

Count warps additively, because explicit tasks don't subdivide the launch. The default task owns `[0, config num_warps)`, every explicit task and replica adds warps beyond it, and the compiler pads those explicit warps up to whole warpgroups. Keeping a config `num_warps=8` while adding an explicit four-warp consumer therefore launches 12 warps, not 8. Prefer the producer-consumer scaffold's placement instead: put the WGMMA consumer in the default task, set the config `num_warps` to the warps that consumer actually needs, and make the TMA producer a one-warp explicit task. A four-warp consumer then launches eight warps after padding, while an eight-warp consumer launches twelve. Work through the warp and register accounting in `hopper-warp-spec-producer-consumer.md` before accepting either shape, including the empty warps and their registers.

For vanilla Triton DSL kernels (`tl.dot` + `desc.load`) in the small-epilogue domain with `num_warps in {4, 8}`, use the same 2-task shape directly: producer issues TMA only, consumer runs WGMMA + epilogue, and `acc` plus reduction state are initialized inside the consumer. REFUSE large-epilogue kernels here — they need a sink-writer (see `hopper-warp-spec-consumer-patterns.md`).

## Recompute The Tile Walk In Every Task

In persistent warp-spec kernels (`while tile_id < num_tiles: tile_id += NUM_SMS`) with two or more sibling `tlx.async_task` blocks, bindings created OUTSIDE `tlx.async_tasks()` are NOT live inside any task body. Recompute the FULL tile-walk preamble — group-major PID decode, `tile_id += NUM_SMS`, counter increments — byte-for-byte inside EACH task body, so producer and consumer derive identical `(buf, phase)` without a handshake. Diff the two preambles at review time; they must match line-for-line. Never hoist the tile walk above the `async_tasks()` block.

## Retune The Barrier And Ring Topology

**Warp-barrier empties.** When EMPTY barriers (consumer→producer release) are mbarriers, all arrivals come from in-CTA consumer warps, and NCU shows mbarrier wait/arrive overhead on the release path: switch ONLY the empties to `tlx.alloc_warp_barrier` (single-cycle `bar.sync`, no phase serialization). Keep FULL barriers as mbarriers — TMA hardware arrives on mbarriers only. `num_warps` must match the consumer task's `num_warps` exactly (a mismatch deadlocks the barrier); bump `num_arrivals` to `NUM_MMA_GROUPS` for rings shared across replicas.

**NUM_STAGES expansion.** When the TLX kernel-body `NUM_STAGES` constexpr (not the Triton DSL `num_stages` kwarg) is ≤ 3, producer-starvation (`async_load_wait_group` or `barrier_wait(full)`) dominates K-loop stalls, `Block_Limit_Shared_Mem >= 2`, registers sit well below the cap, and MFU is well below peak: bump `NUM_STAGES` one step in `triton.Config` (cap at 5). Roll back when ANY holds: post-bump registers approach the cap or the compiler spills (`Stack Frame Size > 0`); `Block_Limit_Shared_Mem` drops to 1; no measurable latency win. Apply LAST, after TMA promotion and warp-spec migration; skip on SMEM-bound kernels.

## Overlap With Niche Mechanisms

**Intra-consumer named-barrier fence.** In two-dot consumers (first dot → reduce-renormalize → second dot) with `replicate == 1` and `Stall_Barrier` dominant: reserve a barrier ID ≥ 8, and insert `tlx.named_barrier_arrive/wait` right BEFORE the second WGMMA so the reduce-renormalize (pure register/shuffle work) overlaps the producer's next TMA copy. Arrive AND wait from the same consumer task — the producer is not a participant.

**Cluster DSM partial reduce.** In `ctas_per_cga=(1, NUM_CTAS, 1)` clusters with associative+commutative per-row reductions currently combined via DRAM or atomics: each CTA computes a local partial, broadcasts it to every peer's SMEM slot via `tlx.async_remote_shmem_store`, rendezvouses on `tlx.barrier_wait`, then combines locally. Call `tlx.barrier_expect_bytes(bar, payload * (NUM_CTAS - 1))` before the first remote store and `tlx.cluster_barrier()` once at kernel start. REFUSE on `NUM_CTAS == 1`.

**lg-throttle widening.** When `Block Limit Shared Mem == 1` at the 232,448-byte cap, `lg_throttle` tops warp-state causes above `long_scoreboard`/`wait`/`barrier`, and the kernel is neither compute- nor DRAM-bound: double `BLOCK_SIZE_K` in the autotune config (halves per-tile TMA descriptor count, freeing L1 LSU slots). Re-check the SMEM budget `(BM*BK + BK*BN) * elem_bytes * num_stages` against the cap; if it overflows, shrink another axis first (see `hopper-warp-spec-geometry-retune.md`).

**Period-gated constant loads.** When the reduction loop reloads a per-block constant that is invariant for `k_multiple = scale_block_k // BLOCK_K >= 2` iters: gate the load on the CLOSING boundary `((pid_k + 1) % k_multiple == 0) or (k_remaining < BLOCK_K * SPLIT_K)` (the `+1` and the tail-K guard are both mandatory). Keep A/B pointer bumps in the inner loop, and prune configs where `scale_block_k % BLOCK_K != 0`.

**Half-split paired rotation.** When an inner axis holds `(first, second)` pairs (half-and-half or pairwise-interleave) and the naive lowering chains reshape/permute (which forces SMEM staging): compute two offset tensors and load the halves as separate `(BLOCK, D//2)` tiles, rotating in registers. Pick the encoding that matches the data — the two layouts are NOT numerically equivalent.

## Split The Accumulator Only By Contract

Section-D-class relief — duplicating the outer reduction loop so only one half-accumulator (e.g. `[128, 64]` instead of `[128, 128]`) is live per pass — is HIGH-BLAST-RADIUS and REFUSE-BY-CONTRACT. Proceed ONLY when ALL hold: NCU shows registers/thread at the 255 cap AND the register limiter binding at its low tier AND theoretical occupancy at the architectural cliff (SMem and Warps NOT binding); the split-axis dimension is ≥ 128 (at 64 the loop-doubling cost dominates); the accumulator product `BLOCK_M * SPLIT_DIM` is ≥ 8192. Otherwise return the kernel unchanged.

When admitted: the outer reduction loop MUST appear LITERALLY TWICE in the consumer body (two sequential passes; M stored once in pass 1; `acc_lo` dead before pass 2). The single-loop two-parallel-`async_dot` variant keeps both halves live and does NOT relieve the cliff — count loop occurrences at review time; exactly two or the rewrite is wrong. The producer pre-loads the second-dot operand into two half-width SMEM allocations while the first-dot operand stays full-width.

## Avoid The Orchestration Failure Modes

- TMA promotion with iteration-dependent masks: silent wrong bounds — refuse, keep `async_load`.
- Warp-spec migration onto a chained-wait consumer: destination must drain `wait(0)` first — full rewrite instead.
- Explicit tasks treated as a sub-allocation of config `num_warps`: the CTA launches more warps than the budget assumed, and registers follow — recount default, explicit tasks, replicas, and padding.
- `set_allocator` added to library code: the launcher silently replaces its caller's allocator — use host descriptors, or state the device-descriptor requirement and let the harness configure it.
- Tile walk hoisted above `async_tasks()`: bindings not live in tasks — recompute byte-for-byte per task.
- FULL barriers switched to warp barriers: TMA arrives on mbarriers only — empties only.
- `NUM_STAGES` bump on an SMEM-bound kernel or past the register cap: OOM/spills — roll back.
- Accumulator split without the full contract: high-blast-radius regression — refuse.

## Validate The Transform

Verify correctness at the kernel's standard dtype tolerance across shapes, boundary tiles, and repeated launches. Re-run NCU: the signature that admitted the transform (producer starvation, barrier overhead, register cliff, lg-throttle) must clear without a new limiter binding. Promotion requires a stable end-to-end win; structural change alone is not evidence.
