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

Gate every MMA with its dot-completion mbarrier — the call returning means issued, not retired:

```python
dot_bars = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
phase = 0
for k in range(num_iter):
    buf = k % NUM_STAGES
    tlx.barrier_wait(tlx.local_view(load_bars, buf), phase)  # operands ready
    dot_bar = tlx.local_view(dot_bars, buf)
    tlx.async_dot(a_smem, b_smem, acc_tmem, use_acc=(k > 0),
                  mBarriers=[dot_bar], out_dtype=tl.float32)
    tlx.barrier_wait(dot_bar, phase)  # MMA retired: TMEM valid, SMEM free
    phase = phase ^ 1
```

Keep `out_dtype=tl.float32`, B in SMEM (`async_dot(A: SMEM|TMEM, B: SMEM, acc: TMEM)`), and the dot-bar, load-bar, and A/B buffer rings at the same `NUM_STAGES` with one shared phase discipline — mismatched depths diverge phases into deadlock or wrong overlap.

## Pipeline the Handshake to Overlap Load and MMA

Do not wait on the current slot's MMA immediately; drain only the slot being refilled. Prefetch `NUM_STAGES - 1` tiles, then per iteration wait the current load bar, issue the MMA, drain the MMA `NUM_STAGES - 1` behind (the drained slot is `k`, waited via `barrier_wait(dot_bars[k % NUM_STAGES], prev_phase)`), and prefetch slot `prefetch_idx = k + NUM_STAGES - 1` (as `prefetch_idx % NUM_STAGES`) when `prefetch_idx < num_iter`. After the loop, drain the final MMA once before reading the accumulator.

## Read Back Through Registers Only

TMEM has no direct path to SMEM or GMEM. Drain exactly once, post-loop:

```python
result = tlx.local_load(acc_tmem)   # TMEM -> REGISTER (only legal drain)
c = result.to(tlx.dtype_of(c_ptr))
```

Then REGISTER → GMEM directly, or REGISTER → SMEM → GMEM via TMA store.

## Avoid the Accumulator Failure Modes

- No `barrier_wait(dot_bar)` before `local_load`: stale/partial accumulator scaling with in-flight MMA count — drain the last MMA first.
- SMEM A/B slot refilled before its MMA retired: producer overwrites operands mid-MMA — wait the slot's dot bar before refilling.
- `tl.store(gmem, acc_tmem)` or TMEM→SMEM direct: unsupported path — `local_load` to registers first.
- Different `async_task` consumes the accumulator with a plain `barrier_wait`: wrong primitive — use `tcgen05_commit` for the cross-task hand-off (`overlapping-tmem-accumulators.md`).

Triton-DSL note: no same-topic Triton-track skill exists. In plain `@triton.jit`, `tl.dot` keeps a register accumulator with no TMEM or mbarrier scaffolding; this construction applies only to explicit TLX `tlx.async_dot` code.

## Validate the Accumulator Loop

Verify correctness at workload tolerance across K lengths (including `num_iter < NUM_STAGES`), shapes, and repeated launches. Confirm one post-loop drain precedes the single `local_load`, and that phase/allocation counts match `NUM_STAGES` on every ring.
