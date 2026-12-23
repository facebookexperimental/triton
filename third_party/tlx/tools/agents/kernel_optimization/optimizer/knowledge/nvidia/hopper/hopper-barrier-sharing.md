# Hopper Barrier Sharing

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels with 3 or more independent TMA loads in the same pipeline stage that must all complete before consumption. It consolidates N per-load barriers into one shared barrier with a single wait per stage.

## Recognize When Sharing Wins

Apply only at 3+ same-stage loads — an N-load, S-stage inner loop saves roughly `(N-1) * S` barrier waits per iteration. Report the rest as no-ops without rewriting: the common 2-operand GEMM already uses one shared barrier by convention (sharing is not automatic — a 2-load kernel with per-load barriers still benefits), a single load has nothing to share, and loads in different pipeline stages need independent timing and must keep separate barriers (below).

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

```python
load_bar = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
for stage in tl.range(NUM_STAGES):
    tlx.barrier_expect_bytes(load_bar[stage], BYTES_0 + BYTES_1 + BYTES_2)
    tlx.async_descriptor_load(desc_0, buf_0[stage], [...], load_bar[stage])
    tlx.async_descriptor_load(desc_1, buf_1[stage], [...], load_bar[stage])
    tlx.async_descriptor_load(desc_2, buf_2[stage], [...], load_bar[stage])
    tlx.barrier_wait(load_bar[stage], phase)  # single wait
```

## Keep Separate Barriers For Independent Timing

Use per-load empty/full barrier pairs only when loads need independent timing control — different pipeline stages or different producer/consumer lifetimes (asymmetric release in `hopper-warp-spec-pipeline-overlap.md` explicitly forbids one shared barrier). A unified barrier across stages lets the producer overrun the consumer or stall on an unrelated load.

## Avoid The Sharing Failure Modes

- Byte total in a Python variable: `'tensor' has no attribute 'value'` — inline the sum.
- Uniform multiplier on mixed dtypes, or a dropped load term: over-count hangs, under-count corrupts this stage and the next — sum per-load `product(shape) * sizeof(dtype)`.
- Buffer/descriptor dtype mismatch: same hang/corruption signature — align all three.
- Stale separate barrier left allocated: stage hangs — delete on consolidate.
- One barrier across different stages: producer overrun/stall — split per stage.

## Validate The Sharing

Verify correctness at the kernel's standard dtype tolerance across stage counts and mixed-dtype load sets, checking specifically for hangs (over-count) and stale data in this stage and the next (under-count). Confirm via profiler that per-stage wait count drops N→1 with no barrier-stall regression, and promote only on a stable end-to-end win.
