# Blackwell Same-Warp MMA Barrier Elision

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX kernels where the same warp both issues tcgen05 MMAs into a TMEM accumulator and reads it back — a non-warp-specialized kernel, or MMA and `local_load` inside one `tlx.async_task` — yet the code carries a cross-task accumulator hand-off (`tmem_full`/`tmem_empty` mbarrier pair, or `tcgen05_commit` + `barrier_wait` round-trip).

## Confirm Same-Warp Issuer and Consumer

Elide only when ALL hold; otherwise keep the hand-off:

1. `tlx.async_dot(..., acc_tmem, ...)` and the matching `tlx.local_load(acc_tmem)` are issued by one warp (same `tlx.async_task` block, or no `tlx.async_tasks` at all).
2. The barriers in question exist to rendezvous a *separate* consumer: a `tmem_full`/`tmem_empty` pair the warp self-arrives then self-waits, or a `tcgen05_commit(full_bar)` + wait modeled as if an epilogue task existed.
3. No `tlx.async_task` boundary sits between the MMA and the read. A different task reading the accumulator is a genuine cross-task hand-off and MUST keep `tcgen05_commit` (see also `overlapping-tmem-accumulators.md`, where the hand-off is required).

## Elide the Hand-Off Pair

tcgen05 MMAs from one warp into one TMEM accumulator complete in issue order, so program order plus one completion drain replaces the rendezvous:

```python
# BEFORE: same warp talks to itself through a full/empty pair.
tlx.tcgen05_commit(tmem_full)
tlx.barrier_wait(tmem_full, 0)
result = tlx.local_load(acc_tmem)
tlx.barrier_arrive(tmem_empty, 1)
tlx.barrier_wait(tmem_empty, 0)

# AFTER: delete the pair AND its alloc_barriers; keep one drain.
tlx.barrier_wait(dot_bar, phase)   # last MMA's completion barrier
result = tlx.local_load(acc_tmem)
```

Remove the `tcgen05_commit` AND its waits together, plus the now-unused `alloc_barriers` (each wasted barrier costs SMEM bytes). For a pipelined loop with deferred drain, keep the single post-loop drain of the final MMA's completion barrier, then read — still no full/empty pair. Never insert a completion barrier *between* consecutive `use_acc=True` MMAs into the same accumulator; drain only where the warp reads the accumulator or recycles the operand buffer.

## Keep the Operand-Recycle Barrier

The `mBarriers=[smem_empty_bar]` (or `dot_bar`) completion barrier that frees the SMEM A/B buffer for the next tile load is NOT a same-warp hand-off — it gates the producer against the tensor core still reading operands. Keep every such barrier and its wait; eliding it lets the producer overwrite SMEM mid-MMA.

## Avoid the Elision Failure Modes

- Different `async_task` reads the accumulator after elision: stale/partial TMEM read scaling with in-flight MMA count — restore `tcgen05_commit` + cross-task wait.
- Operand-recycle barrier elided too: producer overwrites SMEM mid-MMA — keep the `smem_empty`/`dot_bar` wait.
- All completion waits dropped: `local_load` before the last MMA retires — keep exactly ONE drain before the read.
- `tcgen05_commit` kept but its wait removed: armed barrier nobody waits — later phase desync; remove commit and waits together.

Triton-DSL note: no same-topic Triton-track skill exists. The DSL equivalent distinction is compiler-managed: plain `tl.dot` in `@triton.jit` has no explicit barrier to elide; this guidance applies only to explicit TLX `tlx.async_dot` + mbarrier code.

## Validate the Elision

Verify bit-identical output against the pre-elision baseline across shapes and repeated launches. Confirm in TTGIR that no `tmem_full`/`tmem_empty` arrive/wait pair remains on the accumulator path and exactly one completion wait precedes the TMEM read.
