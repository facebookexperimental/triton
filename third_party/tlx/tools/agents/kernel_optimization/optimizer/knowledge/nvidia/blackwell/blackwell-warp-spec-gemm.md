# Blackwell Warp-Spec GEMM

Use this guidance only for NVIDIA Blackwell (sm_100+) tcgen05 GEMMs with a TMEM-resident accumulator that today run as a single task (one warp group executes TMA-load -> MMA -> epilogue in program order) and whose profile shows the tensor-core pipe bubbling on TMA-load latency or epilogue drain. Requires a persistent kernel (1D grid, `tile_id += NUM_SMS` in every partition). Triton-DSL alternative: `triton_dsl_warp_spec_adoption` (compiler-managed `tl.range(warp_specialize=True)`) — mutually exclusive with this hand-rolled TLX split. For single-accumulator epilogue overlap instead of a 3-way split, see `overlapping-tmem-accumulators.md`.

## Split Into Three Partitions

Hoist the SMEM ring, TMEM accumulator, epilogue SMEM staging, and every barrier above `tlx.async_tasks()`; put the tile loop inside each partition:

```python
with tlx.async_tasks():
    with tlx.async_task("default"):            # epilogue consumer (num_warps=4)
        # wait tmem_full -> local_load(acc) -> arrive tmem_empty ASAP
        # -> cast -> local_store(c_smem) -> async_descriptor_store
    with tlx.async_task(num_warps=1, num_regs=24):  # MMA consumer
        # wait tmem_empty -> per-K: wait A/B_smem_full -> async_dot(use_acc=k>0,
        #   mBarriers=[smem_empty]) -> arrive tmem_full
    with tlx.async_task(num_warps=1, num_regs=24):  # TMA producer
        # per-K: wait smem_empty -> barrier_expect_bytes -> async_descriptor_load A,B
```

In the GEMM template, single-warp tasks take `num_regs=24` and the register surplus goes to the 4-warp epilogue; treat 24 as the template default, not a universal budget — register needs are kernel-specific (the attention path budgets far more for softmax).

## Wire The Two Barrier Handshakes

Producer<->MMA (SMEM ring): `A/B_smem_full` signal "slot loaded" (via `barrier_expect_bytes` + TMA completion); `smem_empty` signals "MMA drained the slot" — arrived by hardware through `async_dot`'s `mBarriers=[smem_empty[buf]]`, never by manual arrive. MMA<->epilogue (TMEM accumulator): `tmem_full_bars` signals "accumulator complete"; `tmem_empty_bars` signals "epilogue done reading". This TMEM hand-off is MANDATORY across partitions — elision is valid only when issuer and reader are the same warp.

## Follow The Phase Discipline

Drive every ring/handoff phase with `get_bufidx_phase(cnt, num_buffers)`. Wait full/ready barriers on `phase`; wait empty/free barriers on `phase ^ 1` (a fresh barrier has parity 0, so the inverted wait passes on round 0 — the buffer starts available). Swapping these deadlocks or reads uninitialized memory. Keep `use_acc=(k > 0)`: first K-iter clears, rest accumulate.

## Release The Accumulator Early

Arrive `tmem_empty_bars` immediately after `local_load`, before cast/store — that early release is what lets the next tile's MMA overlap the epilogue. Arriving after the store re-serializes MMA behind the epilogue and perf collapses to the single-task baseline.

## Avoid The GEMM Failure Modes

- Dropped `tmem_full`/`tmem_empty`: epilogue reads a half-written accumulator — sporadic wrong output.
- Full waited on `phase ^ 1` (or empty on `phase`): deadlock or garbage.
- Manual `barrier_arrive(smem_empty)`: recycles operands before the MMA drained them — pass `mBarriers` to `async_dot`.
- Buffers/barriers allocated inside a task: private copies per task — deadlock.
- Non-persistent 2D grid kept: no cross-tile overlap — use 1D `min(NUM_SMS, num_tiles)`.
- Producer omits `barrier_expect_bytes`: full bar never completes — MMA hangs.

## Validate The Split

Confirm output matches the single-task baseline (fp16 randn GEMM, `atol=1e-2`), MMA-pipe utilization rises, and the kernel is not barrier-bound (short K-loops can invert the win — fold tiles or deepen `NUM_SMEM_BUFFERS`).
