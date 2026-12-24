# Blackwell TMEM Accumulator Loop

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX kernels constructing the inner K-loop of a tcgen05 tensor-core kernel, where the MMA accumulator must live in TMEM. This is the single-task construction scaffold; for multi-slot accumulator rings and cross-task hand-off layered on top, see `overlapping-tmem-accumulators.md`.

## Allocate the TMEM Accumulator

The accumulator is an allocation, not an SSA value — `tlx.async_dot` returns void on Blackwell. Never write `acc = tlx.async_dot(...)` (Hopper style):

```python
buffers = tlx.local_alloc((BLOCK_M, BLOCK_N), tl.float32, tl.constexpr(1),
                          tlx.storage_kind.tmem)
acc_tmem = tlx.local_view(buffers, 0)
```

Zero the accumulator ONE of two ways: overwrite-first (`use_acc=(k > 0)`: `D = A @ B` on iter 0, `D = A @ B + D` after — cheaper, the common form) or explicit init (`tlx.local_store(acc_tmem, tl.zeros(...))` then `use_acc=True` throughout — only when a non-MMA writer must observe a zeroed accumulator first). `use_acc=True` on iter 0 without zeroing accumulates uninitialized TMEM.

## Drive the Loop With the Completion Handshake

Gate every MMA with its dot-completion mbarrier — the call returning means issued, not retired. In the snippets below, `issue_load(t, buf)` stands for one inline sequence: `tlx.barrier_expect_bytes(load_bars[buf], <exact constexpr A+B bytes>)`, followed by the A and B descriptor loads of tile `t` into `a_bufs[buf]` and `b_bufs[buf]`. Inline it or make it a `@triton.jit` helper that takes the descriptors, buffers, and offsets; TLX doesn't provide it. The unpipelined form loads, waits, issues, and drains once per iteration:

```python
load_bars = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
dot_bars = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
for k in range(num_iter):
    buf, phase = get_bufidx_phase(k, NUM_STAGES)
    issue_load(k, buf)
    tlx.barrier_wait(load_bars[buf], phase)  # operands ready
    tlx.async_dot(a_bufs[buf], b_bufs[buf], acc_tmem, use_acc=(k > 0),
                  mBarriers=[dot_bars[buf]], out_dtype=tl.float32)
    tlx.barrier_wait(dot_bars[buf], phase)  # MMA retired: TMEM valid, SMEM free
```

`get_bufidx_phase(cnt, N)` returns `buf = cnt % N` and `phase = (cnt // N) & 1`, so a slot's phase advances only when the ring wraps back to that slot. Never toggle a shared phase every iteration: with `NUM_STAGES=2`, the correct phases for iterations 0 to 3 are 0, 0, 1, 1, while a per-iteration toggle waits on parity 1 for slot 1 before its first phase has even completed. A hand-rolled counter is fine only when it toggles on ring wrap. The load and dot barriers share `phase` here because each slot's pair completes once per visit, and the drain above is what makes a later refill of the slot safe. Keep `out_dtype=tl.float32`, B in SMEM (`async_dot(A: SMEM|TMEM, B: SMEM, acc: TMEM)`), and the dot-bar, load-bar, and A/B buffer rings at the same `NUM_STAGES` — mismatched depths diverge phases into deadlock or wrong overlap.

## Pipeline the Handshake to Overlap Load and MMA

Don't wait on the current slot's MMA immediately; drain the previous MMA, because its slot is the one being refilled. Prefetching `NUM_STAGES - 1` tiles leaves one slot of slack, so iteration `k` can refill tile `k + NUM_STAGES - 1`, which lands in the same slot as tile `k - 1` with the opposite phase. This form needs `NUM_STAGES >= 2` and `num_iter >= 1`:

```python
for t in range(min(NUM_STAGES - 1, num_iter)):
    issue_load(t, t)
for k in range(num_iter):
    buf, phase = get_bufidx_phase(k, NUM_STAGES)
    tlx.barrier_wait(load_bars[buf], phase)
    tlx.async_dot(a_bufs[buf], b_bufs[buf], acc_tmem, use_acc=(k > 0),
                  mBarriers=[dot_bars[buf]], out_dtype=tl.float32)
    if k > 0:
        prev_buf, prev_phase = get_bufidx_phase(k - 1, NUM_STAGES)
        tlx.barrier_wait(dot_bars[prev_buf], prev_phase)  # frees the refill slot
    prefetch_idx = k + NUM_STAGES - 1
    if prefetch_idx < num_iter:
        prefetch_buf, _ = get_bufidx_phase(prefetch_idx, NUM_STAGES)
        issue_load(prefetch_idx, prefetch_buf)
last_buf, last_phase = get_bufidx_phase(num_iter - 1, NUM_STAGES)
tlx.barrier_wait(dot_bars[last_buf], last_phase)  # only the final MMA remains
```

Three details carry the schedule. At `k=0` the refill slot has never been used, so there's no previous MMA to drain and the guard is required, not defensive. `prev_phase` comes from tile `k - 1`'s own counter value rather than from flipping the current phase, and the same rule covers the final drain. Draining `k - 1` happens whether or not a refill follows, which is what leaves exactly the final MMA for the post-loop wait; the prefetch guard also keeps the tail from arming an expect-bytes for a load that will never arrive. A warp-specialized kernel shouldn't copy this dot ring: there the MMA carries the slot's empty barrier in `mBarriers`, the producer waits that barrier before refilling, and a `tcgen05_commit` hands the accumulator to the epilogue.

## Read Back Through Registers Only

TMEM has no direct path to SMEM or GMEM. Read it only after the final MMA is known complete — the unpipelined loop already drained it in its last iteration, while the pipelined loop needs the post-loop wait shown above:

```python
result = tlx.local_load(acc_tmem)   # TMEM -> REGISTER (only legal drain)
c = result.to(tlx.dtype_of(c_ptr))
```

Then REGISTER → GMEM directly, or REGISTER → SMEM → GMEM via TMA store.

## Avoid the Accumulator Failure Modes

- No `barrier_wait(dot_bar)` before `local_load`: stale/partial accumulator scaling with in-flight MMA count — drain the last MMA first.
- SMEM A/B slot refilled before its MMA retired: producer overwrites operands mid-MMA — wait the slot's dot bar before refilling.
- One shared phase toggled every iteration: each slot's barrier gets the wrong parity on most visits, which hangs or races depending on the stage count. Derive `(buf, phase)` from the tile's counter value on every use, including drains.
- The just-issued MMA drained in the pipelined loop, or the drain described as `NUM_STAGES - 1` behind: the prefetch distance isn't the drain distance, and waiting on slot `k` drains the MMA pipe every iteration. Drain tile `k - 1` instead.
- `tl.store(gmem, acc_tmem)` or TMEM→SMEM direct: unsupported path — `local_load` to registers first.
- Different `async_task` consumes the accumulator with a plain `barrier_wait`: wrong primitive — use `tcgen05_commit` for the cross-task hand-off (`overlapping-tmem-accumulators.md`).

Triton-DSL note: no same-topic Triton-track skill exists. In plain `@triton.jit`, `tl.dot` keeps a register accumulator with no TMEM or mbarrier scaffolding; this construction applies only to explicit TLX `tlx.async_dot` code.

## Validate the Accumulator Loop

Verify correctness at workload tolerance across shapes, repeated launches, and K lengths chosen to exercise the ring: `num_iter` of 1, below `NUM_STAGES`, equal to it, and enough iterations for several wraps, at more than one stage count. A single-wrap test can't distinguish a correct phase derivation from a per-iteration toggle. Confirm the final MMA is drained before the single `local_load`, and that phase/allocation counts match `NUM_STAGES` on every ring.
