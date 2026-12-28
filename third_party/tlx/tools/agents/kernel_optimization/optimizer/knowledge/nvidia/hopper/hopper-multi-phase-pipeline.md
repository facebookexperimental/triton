# Hopper Multi-Phase Pipeline

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels chaining 2 or more inner-loop pipeline phases that share one SMEM ring plus barrier rings. Every phase loop trip count must be at least `NUM_STAGES`; with a single inner-loop phase, use plain software pipelining instead.

## Gate On The Trip-Count Precondition

Verify every phase loop's trip count is `>= NUM_STAGES` before applying anything below. When any phase has fewer iterations than the pipeline depth, the tail prefetch under-fills the next phase and the offset buffer index reads stale slots: 99%+ elements wrong. In that case leave the kernel's per-phase pipelining as is; no phase-chaining optimization is possible.

## Offset Buffer Indices Per Phase

Index Phase N's ring slot by the sum of all previous phases' iteration counts, so phases interleave instead of colliding on the same slots:

```python
for k in range(num_iter_p1):
    buf = k % NUM_STAGES
for k in range(num_iter_p2):
    buf = (k + num_iter_p1) % NUM_STAGES
for k in range(num_iter_pN):
    buf = (k + num_iter_p1 + num_iter_p2 + ...) % NUM_STAGES
```

Name the counts `num_iter_p<N>` exactly. This arithmetic is independent of the if-else prefetch structure (see `hopper-pipeline-else-prefetch.md`) and of the barrier phase variable. Forgetting the offset corrupts data in proportion to `NUM_STAGES` depth and deadlocks barriers.

## Give Each Phase Its Own Offset Variable

When two or more phases independently traverse the same matrix from the start, declare a separate offset per phase, each initialized to zero (or to the same batch base for batched kernels). Sharing one offset makes Phase 2 start where Phase 1 ended: the compiler accepts it and the output is silently wrong.

Exception: a pointer already advanced by the previous phase's else-branch prefetch continues into the next phase — never reset it. See `hopper-pipeline-else-prefetch.md` for the continuity rule.

## Carry The Phase Variable Across Phases

When phases reuse the same barrier ring under manual phase management, initialize `phase = 0` once at kernel start and never reset it between phases; Phase 2's wait must see the phase state Phase 1 last signaled. Keep the identical flip predicate in every stage:

```python
phase = phase if (buf < NUM_STAGES - 1) else (phase ^ 1)
```

A reset or a diverging predicate deadlocks on the first wait of the next stage. The phase variable tracks the producer/consumer hand-off generation and is independent of the buffer index.

## Match Reuse Buffer Block Shapes

Every `tlx.local_alloc(..., reuse=other)` must use a block shape and dtype matching `other`'s: the frontend checks that the storage kind matches, and matching shape/dtype is the safe rule. Either match the shapes or allocate separate buffers. See `hopper-shared-memory-buffer.md` for the full reuse rules.

## Never Drain Prefetches At Phase Boundaries

Between phases, wait only for compute results (`async_dot_wait`). Never call `async_load_wait_group(0)` there: Phase N's else-branch prefetched Phase N+1's loads and they are still in flight; draining them is correct but collapses wall-clock to the un-pipelined baseline. Wait for prefetched data at the top of the next phase loop instead.

## Fence Generic-Proxy Stores Before Async-Proxy Reads

When a phase transition stores intermediates to SMEM via the generic proxy (`tlx.local_store`, `tl.store`) and the next phase reads them via the async proxy (`tlx.async_dot`, WGMMA), insert `tlx.fence("async_shared")` between the store and the read. A missing fence races: `async_dot` reads stale data and produces ~0.1% non-deterministic errors that pass smoke tests and fail at scale.

## Avoid The Multi-Phase Failure Modes

- `phase = 0` reset between stages: deadlock at the second stage's first wait.
- Shared offset across phases on the same matrix: Phase 2 reads from row N > 0.
- `reuse=` shape mismatch: compile error, not a warning.
- `k % NUM_STAGES` in Phase N >= 2: slot collision with Phase 1's in-flight data.
- `async_load_wait_group(0)` between phases: correct output at baseline speed.
- If-else in the last phase: hang — the last phase uses unconditional masked prefetch (see `hopper-pipeline-else-prefetch.md`).

## Validate The Chain

Verify correctness across shapes, boundary tiles, and repeated launches at the kernel's standard dtype tolerance. Confirm zero-bubble transitions: intermediate work between phases must overlap the prefetched next-phase loads, and a benchmark must show a stable end-to-end win over per-phase-only pipelining — fitting the structure is necessary but not sufficient.
