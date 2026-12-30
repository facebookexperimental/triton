# Blackwell Accumulator Orchestration

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX warp-specialized kernels whose inner loop drives `tlx.async_dot` into a TMEM-resident accumulator (`tlx.local_alloc(..., tlx.storage_kind.tmem)`). For the single-accumulator overlap layout when a second full buffer does not fit, see `overlapping-tmem-accumulators.md`.

## Recognize TMEM Hand-Off As The Bottleneck

Apply when the profile shows TCGEN05-pipe serialization, register-bank stalls on the rescale path, or silent numerical corruption after moving an accumulator across `tlx.async_task` blocks. On Blackwell `tlx.async_dot` leaves the result in TMEM and a separate task must `tlx.local_load` it — unlike Hopper, where the accumulator returns in registers. Two TMEM allocations with disjoint live ranges (fp32 accumulator plus a bf16/fp16 operand) are a second trigger.

## Build A Two-Slot TMEM Accumulator Ring

For three-task kernels (producer, dot-consumer, writer) running at least 2 spatial tiles per CTA with per-tile drain costing 20-30%+ of per-tile MMA, allocate the accumulator as a ring of `NUM_TMEM_BUFFERS = 2` — larger sizes waste TMEM because the TCGEN05 issue port serializes at warp-group level:

```python
NUM_TMEM_BUFFERS: tl.constexpr = 2
tmem_buffers   = tlx.local_alloc((BM, BN), tl.float32, NUM_TMEM_BUFFERS, tlx.storage_kind.tmem)
tmem_full_bars = tlx.alloc_barriers(num_barriers=NUM_TMEM_BUFFERS, arrive_count=1)
tmem_empty_bars = tlx.alloc_barriers(num_barriers=NUM_TMEM_BUFFERS, arrive_count=1)
```

Both tasks initialize `accum_cnt_tmem = 0`, index slots with `_get_bufidx_phase(accum_cnt_tmem, NUM_TMEM_BUFFERS)`, and advance the counter ONCE PER SPATIAL TILE — never per K-iter; the whole K-loop writes one slot. The consumer waits `tmem_empty` phase `^ 1`, runs all K-iters with `use_acc=kk > 0`, then commits (next section). Mismatched cadence between tasks diverges phases and deadlocks.

## Commit With tcgen05_commit, Never barrier_arrive

`tlx.async_dot` issues TCGEN05 MMAs asynchronously — after the call returns they are issued but NOT retired, so TMEM contents are not yet correct. Firing `tlx.barrier_arrive(tmem_full_bars[buf], 1)` directly after the K-loop lets the writer's `barrier_wait` pass while MMAs are still in flight: silent deterministic corruption scaling with in-flight MMA count, no deadlock, no error.

```python
# WRONG: fires before MMAs retire
tlx.barrier_arrive(tmem_full_bars[tmem_buf], 1)
# CORRECT: hardware auto-arrives on TCGEN05 retirement
tlx.tcgen05_commit(tmem_full_bars[tmem_buf])
```

Place `tcgen05_commit` once per spatial tile at the END of the K-loop. Keep its mbarrier SEPARATE from `async_dot`'s `mBarriers=[...]` (those are SMEM-empty barriers released when MMA finishes reading A/B). Never drain the K-loop MMAs before the commit — it blocks the consumer and kills fire-and-forget overlap. Never use the Hopper `local_store -> fence("async_shared") -> barrier_arrive` pattern: TMEM cannot `local_store` to SMEM without register materialization.

## Alias Dead Donors With reuse=

When one TMEM allocation (donor, e.g. fp32 accumulator) is dead after a downstream computation produces a second (alias, e.g. bf16 operand) overwritten next iteration, overlay them:

```python
alias0 = tlx.local_alloc((D0, D1), dtype, 1, tlx.storage_kind.tmem, reuse=donor0)
```

Enforce: TMEM-only (never SMEM); disjoint live ranges within each iteration; alias bytes `prod(shape) * sizeof(dtype)` at most donor bytes; per-replica aliasing only — never `alias0` onto `donor1`, pipelined replicas overlap lifetimes. Keep donor and alias commit barriers separate; the compiler handles physical sync.

## Avoid The TMEM Failure Modes

- Per-K-iter ring advance: MMAs land in the wrong slot — increment after the K-loop.
- Static `tmem_buffers[0]` indexing with a 2-slot ring: no overlap, single-slot semantics.
- `tcgen05_commit` inside the K-loop: barrier flips per K-iter, writer reads partial results.
- Same mbarrier for `mBarriers=[...]` and `tcgen05_commit`: phase divergence, deadlock or stale reads.
- Reading the donor after the alias write (e.g. diagnostics): garbage, bf16-interpreted-as-fp32.
- `tlx.tcgen05_commit` on sm_90: TCGEN05 is sm_100+ only.

Triton-track note: no same-topic Triton-DSL skill exists — plain Triton has no TMEM allocation or inter-task hand-off; `tl.dot(a, b, acc)` keeps a register accumulator in one program. The ring, `reuse=`, and `tcgen05_commit` are TLX-dialect-only.

## Validate Accumulator Orchestration

Verify numerical correctness at workload tolerance across shapes, boundary tiles, replica counts, and repeated launches. Re-run NCU: the TCGEN05 pipe must rise and consumer stalls must fall. Promotion requires a stable end-to-end win; fitting the ring discipline is necessary but not sufficient.
