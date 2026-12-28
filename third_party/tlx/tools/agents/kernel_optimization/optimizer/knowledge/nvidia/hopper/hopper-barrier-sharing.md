# Hopper Barrier Sharing

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels with 2 or more independent TMA loads in the same pipeline stage, sharing one buffer lifetime and all required to complete before consumption. It consolidates N per-load barriers into one shared barrier with a single wait per stage.

## Recognize When Sharing Wins

Decide from the kernel's barrier structure, not from its load count alone. Any same-stage set of 2 or more loads that still carries a full barrier and a wait per load qualifies: consolidating drops N waits per consumed tile to one, so 3 or more loads is the obvious case, but an unshared 2-load stage isn't a no-op merely because it's small. Report a no-op only after inspecting the kernel — the loads already share one barrier, which is the common 2-operand GEMM convention but not something the TMA APIs arrange for you, or there's a single load with nothing to share. Loads in different pipeline stages, or with different producer/consumer lifetimes, need independent timing and must keep separate barriers (below); don't apply this guidance to them at any count. Fewer waits doesn't guarantee a faster kernel, so the validation at the end still decides promotion.

## Inline The Exact Byte Total

`barrier_expect_bytes` requires a compile-time constant expression: inline the full arithmetic sum directly in the call. Never store the total in a variable — it becomes a Triton tensor and fails with `'tensor' has no attribute 'value'`.

```python
tlx.barrier_expect_bytes(load_bar, bytes_0 + bytes_1 + bytes_2)  # inline sum
tlx.async_descriptor_load(desc_0, buf_0, [...], load_bar)
tlx.async_descriptor_load(desc_1, buf_1, [...], load_bar)
tlx.async_descriptor_load(desc_2, buf_2, [...], load_bar)
```

Pre-compute per-load byte counts as `tl.constexpr` BEFORE `tlx.async_tasks()` (see `hopper-warp-spec-producer-consumer.md`): arithmetic inside task scope loses constexpr status and fails identically.

## Compute Per-Load Bytes From First Principles

The expected total MUST equal the exact sum of per-load byte counts: `bytes_i = product(shape_i) * sizeof(dtype_i)` per load, with sizeof 1/2/4/8 for 8/16/32/64-bit dtypes. Tally EVERY load issued against the shared barrier. Over-counting never lets the transaction count reach zero, so the phase hangs; under-counting completes the phase while bytes are still landing, so the consumer reads stale data and the leftover bytes make the next phase complete early too. Never propagate a same-dtype `2 *` shortcut to mixed-dtype or heterogeneous-shape sets, and never drop one load's term:

```python
# WRONG on mixed dtypes: uniform multiplier over-counts or under-counts
tlx.barrier_expect_bytes(load_bar, 2 * (elems_0 + elems_1 + elems_2))
# WRONG: bytes_2 missing while desc_2 loads against load_bar -> completes early
tlx.barrier_expect_bytes(load_bar, bytes_0 + bytes_1)
```

Each SMEM buffer's dtype must match its descriptor's dtype AND the term in the sum — a mismatch over- or under-counts identically.

## Consolidate To One Barrier Per Stage

Allocate ONE barrier set sized to the pipeline depth (`num_barriers=NUM_STAGES, arrive_count=1`), issue all loads against it, and wait once per stage — the TMA engine runs the loads in parallel while the kernel synchronizes once. Delete every stale per-load barrier allocation when consolidating: a leftover barrier is never satisfied and hangs the stage.

Sharing changes which barrier the loads use, never when they're issued or waited on. Issue the set in the prologue and the prefetch, and wait only when the slot is consumed; a loop over stages that issues one stage's loads and then waits on that same barrier keeps a single stage in flight and throws the pipeline away. The template below is the non-warp-specialized `async_dot` ring from `hopper-device-tma.md` with three loads on one barrier, so its phase and tail guard come from there.

```python
load_bar = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
phase = 0                                           # the ring needs NUM_STAGES >= 2
for i in range(NUM_STAGES - 1):                     # prologue: the loop's prefetch can't reach these tiles
    if i < num_iter:
        tlx.barrier_expect_bytes(load_bar[i], BYTES_0 + BYTES_1 + BYTES_2)
        tlx.async_descriptor_load(desc_0, buf_0[i], [base_0 + i * STEP_0, 0], load_bar[i])
        tlx.async_descriptor_load(desc_1, buf_1[i], [base_1 + i * STEP_1, 0], load_bar[i])
        tlx.async_descriptor_load(desc_2, buf_2[i], [base_2 + i * STEP_2, 0], load_bar[i])
for k in range(num_iter):
    buf = k % NUM_STAGES
    tlx.barrier_wait(load_bar[buf], phase)          # the only wait: every load in the slot has landed
    <consume buf_0[buf], buf_1[buf], buf_2[buf] with async_dot>
    i = k + NUM_STAGES - 1
    acc = tlx.async_dot_wait(1, acc)                # slot i % NUM_STAGES held tile k-1: finish the dot reading it
    if i < num_iter:                                # never arm a barrier nothing will consume
        nxt = i % NUM_STAGES
        tlx.barrier_expect_bytes(load_bar[nxt], BYTES_0 + BYTES_1 + BYTES_2)
        tlx.async_descriptor_load(desc_0, buf_0[nxt], [base_0 + i * STEP_0, 0], load_bar[nxt])
        tlx.async_descriptor_load(desc_1, buf_1[nxt], [base_1 + i * STEP_1, 0], load_bar[nxt])
        tlx.async_descriptor_load(desc_2, buf_2[nxt], [base_2 + i * STEP_2, 0], load_bar[nxt])
    phase = phase if (buf < NUM_STAGES - 1) else phase ^ 1   # XOR toggle ONLY on wrap
acc = tlx.async_dot_wait(0, acc)
```

Two pieces of notation there are the kernel's, not the template's. `[base_j + i * STEP_j, 0]` stands for descriptor `j`'s offsets for tile `i`, at that descriptor's own rank and axes — derive them from `i`, or keep a separate advancing offset per load, but don't share one variable across loads that step differently. `<consume ...>` is the stage's dot and anything that reads the auxiliary tile with it. In a kernel that's already warp-specialized, don't transplant this loop: keep the producer's empty wait before the load set and the consumer's empty arrives after consumption, derive phase from the monotonic counter in `hopper-warp-spec-producer-consumer.md`, and change only the per-load full barriers into one.

## Keep Separate Barriers For Independent Timing

Use per-load empty/full barrier pairs only when loads need independent timing control — different pipeline stages or different producer/consumer lifetimes (asymmetric release in `hopper-warp-spec-pipeline-overlap.md` explicitly forbids one shared barrier). A unified barrier across stages lets the producer overrun the consumer or stall on an unrelated load.

## Avoid The Sharing Failure Modes

- Byte total in a Python variable: `'tensor' has no attribute 'value'` — inline the sum.
- Uniform multiplier on mixed dtypes, or a dropped load term: over-count hangs, under-count corrupts this stage and the next — sum per-load `product(shape) * sizeof(dtype)`.
- Buffer/descriptor dtype mismatch: same hang/corruption signature — align all three.
- Stale separate barrier left allocated: stage hangs — delete on consolidate.
- One barrier across different stages: producer overrun/stall — split per stage.
- A 2-load stage reported as a no-op without inspecting its barriers: per-load full barriers stay in the kernel — already-shared is the no-op, not the count.
- Loads issued and waited on in the same stage iteration, or a `phase` that's undefined or never flips: one stage in flight, then stale-data reads on reuse — issue in the prologue and prefetch, wait at consumption, and flip the phase on wrap.

## Validate The Sharing

Verify correctness at the kernel's standard dtype tolerance across stage counts and mixed-dtype load sets, checking specifically for hangs (over-count) and stale data in this stage and the next (under-count). Confirm via profiler that per-stage wait count drops N→1 with no barrier-stall regression, and promote only on a stable end-to-end win.
