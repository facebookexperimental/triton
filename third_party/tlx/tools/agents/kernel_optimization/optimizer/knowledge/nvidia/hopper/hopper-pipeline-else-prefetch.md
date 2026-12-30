# Hopper Pipeline Else-Branch Prefetching

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels chaining 2 or more pipeline phases that share a SMEM ring plus barrier rings, where every phase trip count is at least `NUM_STAGES`. It builds the per-phase loop structure that the multi-phase buffer-offset arithmetic indexes into (see `hopper-multi-phase-pipeline.md`).

## Exploit The Tail Iterations

The last `NUM_STAGES - 1` iterations of Phase N have no more Phase N blocks to prefetch — spend them prefetching Phase N+1. Initialize ALL phase pointers before the Phase 1 loop, including the next phase's:

```python
x_ptrs_p1 = X_ptr + offset_p1 + index_calcs
x_ptrs_p2 = X_ptr + offset_p2 + index_calcs  # BEFORE Phase 1!
```

Initializing a next-phase pointer inside an else-branch starts it at the wrong position.

## Shape Each Phase Correctly

| Phase | Pre-fetch loop? | If-else? |
|---|---|---|
| First | Yes (`NUM_STAGES - 1` blocks) | Yes (if: current, else: next) |
| Middle | No (previous phase did it) | Yes (if: current, else: next) |
| Last | No | No — unconditional prefetch with masking |

First and middle phases branch on `i = k + NUM_STAGES - 1 < num_blocks`: the if-arm prefetches the current phase's next block, the else-arm prefetches the next phase into `(j + prev_iters) % NUM_STAGES` where `j = i - num_blocks`. Middle phases additionally offset their own read index: `buf_idx = (k + prev_iters) % NUM_STAGES`.

## Prefetch The Last Phase Unconditionally

The last phase has no next phase, so an if-else would commit nothing on the tail iterations and hang. Prefetch every iteration with a bounds mask instead:

```python
for k in tl.range(0, num_blocks_pN, num_stages=1):
    buf_idx = (k + num_prev_iters) % NUM_STAGES
    tlx.async_load_wait_group(NUM_STAGES - 2)
    x_k = tlx.local_view(buffers_x, buf_idx)
    result = compute_phaseN(x_k)
    tl.store(output_pN, result, mask=...)
    i = k + NUM_STAGES - 1
    buf_next = (i + num_prev_iters) % NUM_STAGES
    mask = (i * BLOCK_K_PN + offs_k) < K_pN
    token = tlx.async_load(x_ptrs_pN, buffers_x[buf_next], mask=mask)
    x_ptrs_pN += BLOCK_K_PN * stride_k
    tlx.async_load_commit_group([token])
```

Early iterations load real data (`mask=True`); the last `NUM_STAGES - 1` commit empty groups that keep synchronization correct. Never add a final `barrier_wait` after the last phase: it waits on prefetched data that will never be consumed.

## Advance Pointers, Never Reset Them

Advance the prefetch pointer inside the else-branch (`x_ptrs_p2 += BLOCK_K_P2 * stride_k`) and continue from that position in the next phase. A missing advance corrupts outputs; re-initializing the pointer at the next phase start throws the prefetch away.

## Commit Exactly One Group Per Iteration

Put `tlx.async_load_commit_group` in BOTH arms of every if-else. Never guard a commit with a nested `if j < limit`: iterations that commit nothing desynchronize the load group and cause races or hangs.

## Let In-Flight Prefetches Run Past Phase Boundaries

After a phase loop ends, the next phase's loads are in flight. Wait only for the compute result (`async_dot_wait`), do the intermediate work while those loads run in the background, and wait for them at the top of the next phase loop (`async_load_wait_group(NUM_STAGES - 2)`). An `async_load_wait_group(0)` immediately after a phase loop is wrong nearly always in continuous pipelines: it blocks the prefetches the else-branch just issued.

## Avoid The Prefetch Failure Modes

- Pointer not advanced in else: wrong outputs.
- Pointer reset at phase start: wrong data.
- If-else in last phase: hang or deadlock.
- Nested if around commit: races from skipped commits.
- Bare `k % NUM_STAGES` read index in Phase N >= 2: slot corruption.
- Final `barrier_wait` after the last phase: waits on unconsumed prefetch.
- `async_load_wait_group(0)` between phases: correct output at baseline speed.

## Validate The Prefetch

Verify correctness across shapes, boundary tiles, and repeated launches at the kernel's standard dtype tolerance. Confirm every loop iteration commits exactly one load group on all paths, and that phase-boundary intermediate work overlaps the in-flight next-phase loads. Promotion requires a stable end-to-end win over per-phase-only pipelining.
