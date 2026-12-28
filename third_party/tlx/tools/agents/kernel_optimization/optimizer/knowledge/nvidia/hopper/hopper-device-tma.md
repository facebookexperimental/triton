# Hopper Device TMA

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels converting pointer-based loads to device-side TMA descriptors (`tl.make_tensor_descriptor` + `tlx.async_descriptor_load`). For static launch-time shapes prefer `hopper-host-tma.md`; use device TMA when shapes are dynamic or per-CTA regions differ.

## Gate The Conversion On Three Conditions

Apply only when ALL hold; otherwise skip and fix the real bottleneck first:

1. **Long-scoreboard dominates** the baseline CPI breakdown (the TMA-conversion fingerprint is global-load latency).
2. **Multi-wave queue depth OR large per-tile MMA work**, so descriptor latency amortizes. Single-wave + small per-tile means single-wave starvation, not load latency — route to `hopper-warp-spec-geometry-retune.md` first, then re-evaluate.
3. **Per-launch wall time amortizes** the per-group descriptor build cost; tiny kernels drown in wrapper overhead.

If the kernel already uses TMA, this guidance is a no-op.

## Satisfy The Hard Correctness Constraints

Violations corrupt silently with no error:

- **Stride alignment**: every non-contiguous stride must satisfy `stride * element_size % 16 == 0`. Pad non-power-of-2 inner dims in the launch function: `K_padded = ((K + ALIGN - 1) // ALIGN) * ALIGN` with `ALIGN = 16 // element_size`.
- **Shape floor**: every `shape[dim] >= block_shape[dim]` at runtime for 2D+ descriptors. When `n_cols < BLOCK_SIZE`, pad in the launch function (preferred) or use a 1D descriptor with a per-row offset base pointer — only 1D descriptors zero-fill safely below the floor.

Both 1D and 2D descriptors zero-fill OOB on normal tail tiles; only the below-floor case differs.

## Follow The Barrier API Rules

```python
bars = tlx.alloc_barriers(NUM_STAGES)
bar = tlx.local_view(bars, i)                       # barrier view uses local_view; barrier_view does NOT exist
tlx.barrier_expect_bytes(bar, 2 * BLOCK_M * BLOCK_K)  # inline arithmetic ONLY; a variable becomes a tensor
tlx.async_descriptor_load(desc, buf, [offset, 0], bar)
```

Call `barrier_expect_bytes` once per barrier arming, before the loads it covers and with their total — never once for a whole loop, and never repeat the total for each load on a shared barrier, because the call is also the arrival. Recompute the count whenever operand sizes change between stages: `2 * total_elements` for fp16/bf16, inline. `block_shape` must be constexpr.

Don't install an allocator from a library launcher, since `triton.set_allocator` replaces the caller's allocator in the current context. Device descriptors still need one configured by the application: `tl.make_tensor_descriptor` and `tlx.make_tensor_descriptor(desc_ptr=...)` with slots from `tlx.allocate_tensor_descriptor` both put descriptor storage in global scratch, so `desc_ptr=` buys explicit slots rather than an exemption. Tests and benchmarks that own the process may set an allocator; host descriptors need none for the descriptor itself.

## Track Phase And Guard The Prefetch

Copy the whole ring, not the main loop alone. The loop's prefetch only arms tile `k + NUM_STAGES - 1`, so without a prologue the first `NUM_STAGES - 1` slots are never loaded and the first `barrier_wait` hangs on a phase nothing will complete. Guard the prologue with the same bounds check as the prefetch, so a loop shorter than the ring doesn't arm barriers it won't consume.

```python
phase = 0                                           # the ring needs NUM_STAGES >= 2; off starts at the first tile
for i in range(NUM_STAGES - 1):                     # prologue: arm the tiles the loop's prefetch can't reach
    if i < num_iter:
        bar = tlx.local_view(bars, i)
        tlx.barrier_expect_bytes(bar, 2 * BM * BK)
        tlx.async_descriptor_load(desc, tlx.local_view(buf_smem, i), [off, 0], bar)
        off += BM
for k in range(num_iter):
    buf = k % NUM_STAGES
    tlx.barrier_wait(tlx.local_view(bars, buf), phase)
    acc = tlx.async_dot(tlx.local_view(buf_smem, buf), other, acc)
    i = k + NUM_STAGES - 1
    acc = tlx.async_dot_wait(1, acc)                # slot i % NUM_STAGES is (k-1) % NUM_STAGES: finish the dot reading it
    if i < num_iter:                                # tail guard only; the wait above is the race protection
        next_bar = tlx.local_view(bars, i % NUM_STAGES)
        tlx.barrier_expect_bytes(next_bar, 2 * BM * BK)
        tlx.async_descriptor_load(desc, tlx.local_view(buf_smem, i % NUM_STAGES), [off, 0], next_bar)
        off += BM
    phase = phase if (buf < NUM_STAGES - 1) else phase ^ 1   # XOR toggle ONLY on wrap
acc = tlx.async_dot_wait(0, acc)                    # epilogue: drain the last dot
```

Without the XOR toggle, `barrier_wait` on a reused buffer passes immediately on stale arrival and reads stale data. Without the bounds guard, past-end iterations re-arm barriers that are never consumed, poisoning the next reuse. Never use unbounded `phase = k // NUM_STAGES`. In multi-stage loops, give each stage its own offset variable — sharing one corrupts the second stage's addresses.

## Convert Pointer Patterns To TMA-Native Form

When replacing `tlx.async_load` + commit groups: swap the wait to `barrier_wait(bar, phase)`, feed ALL tensor-core operands from SMEM directly into `async_dot` (TMA stores WGMMA-swizzled layout; `tlx.local_load` through registers assumes the non-swizzled layout and corrupts outputs), and drop post-load `tl.where` masking — TMA zero-fills OOB.

## Offset Batches By Base Pointer

Default batched pattern (one CTA per batch, grid `(B,)`): offset the BASE pointer by the batch stride, keep `shape` per-batch (never flatten), and start `offset_row = 0` relative to the offset base. Flattening the batch dim, double-offsetting with `pid_batch * N_ROWS`, or leaving the base un-offset each corrupt a different subset of batches. See `hopper-host-tma.md` for the flattened host-side variant.

## Avoid The TMA Failure Modes

- Unaligned outer stride or below-floor 2D shape: silent 100% wrong output — pad at launch.
- `barrier_expect_bytes` once for a loop, or with a stored variable: missing arrivals / `'tensor' has no attribute 'value'`.
- Shared offset variable across stages: second-stage garbage addresses.
- `local_load` staging a TMA operand through registers: silent mismatch.
- A main loop copied without its prologue: the first `barrier_wait` hangs, because nothing armed or loaded the first `NUM_STAGES - 1` slots — prefill them under the same bounds guard as the prefetch.
- Unbounded or missing phase toggle, or unguarded past-end prefetch: stale-data reads.
- Gated conversion skipped on single-wave starvation: retune geometry first, then re-evaluate.

## Validate The Conversion

Verify correctness across shapes, non-power-of-2 and below-floor dims, batch counts, and repeated launches. Re-run NCU: the long-scoreboard share must fall and the tensor pipe must rise. Promotion requires a stable end-to-end win; fitting the constraints is necessary but not sufficient.
