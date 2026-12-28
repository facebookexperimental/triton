# Hopper Software Pipelining Sync

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels that pipeline `tlx.async_load`/`tlx.async_descriptor_load` with `tlx.async_dot` through an SMEM ring. It sets the load pattern, the cp.async vectorizability rule, and the commit/wait placement that keep every iteration's fills and drains consistent.

## Keep Pattern A Commit Groups Unconditional

Pattern A (pointer-based) commits exactly one group per iteration, because `async_load_wait_group(N)` counts commit groups rather than iterations and a skipped group shifts every later wait. Never guard that load or its commit with an `if` on the loop index; mask out-of-bounds tiles instead, so an all-false tail still commits its group.

Pattern B (descriptor-based) has the opposite tail rule: don't arm a barrier that nothing will consume. Guard `barrier_expect_bytes` and the `async_descriptor_load` calls it covers together, or pass the same `pred=` to all of them. Splitting the guard leaves the barrier's arrival and transaction count mismatched.

## Pick One Load Pattern And Never Mix

Match the pattern to the input kernel's load shape and use only its APIs:

- **Pattern A (pointer-based)**: input uses `tl.load(ptr, mask=...)`. Load with `tlx.async_load(ptr, smem_buf, mask=...)`, commit with `tlx.async_load_commit_group([token])`, wait with `tlx.async_load_wait_group(N)`.
- **Pattern B (descriptor-based)**: input uses `desc.load([offsets])` / `tl.make_tensor_descriptor`. Expect bytes with `tlx.barrier_expect_bytes(bar, BYTES)`, load with `tlx.async_descriptor_load(desc, buf, offsets, bar)`, wait with `tlx.barrier_wait(bar, phase)`.

`async_load` with `barrier_wait`, or `async_descriptor_load` with `commit_group`, is a compile error or silent corruption. `barrier_wait` always takes the phase argument; the byte size for `barrier_expect_bytes` must be a `tl.constexpr` (inline the arithmetic — assignment kills constexpr; see the TMA docs for the full idiom).

## Make Pattern A cp.async Vectorizable

Conversion rejects a Pattern A load when `vecBytes < 4`, where the vector length is the smaller of pointer contiguity (which includes alignment) and mask alignment, scaled by element size. There is no `BLOCK_K`/16 floor and no WGMMA-partitioning gate, so never refuse Pattern A just because `BLOCK_K >= 128` and `num_warps >= 4`. Pattern B (TMA) is exempt.

Make the contiguous dimension provably vectorizable instead: unit stride along that dimension, true `tl.multiple_of`/`tl.max_contiguous` hints on the offsets, and a mask that's uniform across each vector. The shortest uniform contiguous run is 4 elements for fp8, 2 for fp16/bf16, and 1 for fp32. Hints have to be facts the launch guarantees — if a stride or a boundary mask genuinely splits the vector, use TMA, or fall back to sync `tl.load` + `tlx.local_store` + `tlx.fence("async_shared")`.

## Structure The Ring: Prefill, Main Loop, Epilogue

Recompute the bounds mask from the tile index `i` every time you issue a load. The pointers advance on every iteration, so a mask computed once describes tile 0 forever: it lets the partial final tile and the past-end tail read out of bounds. Below, `offs_k` holds the in-tile offsets along the loop dimension, `K` is that dimension's extent, and the skeleton shows the loop dimension as the trailing axis — use `offs_k[:, None]` when it leads instead, and AND in masks for any other dimension that isn't wrapped or known to be in bounds. Repeat the load per operand with that operand's own orientation and pointer step, then commit the tokens together.

```python
for i in range(NUM_STAGES - 1):                       # pre-fill NUM_STAGES-1, not NUM_STAGES; the ring needs NUM_STAGES >= 2
    mask = offs_k[None, :] < K - i * BLOCK_K          # this tile's mask, all-false when i is past the end
    token = tlx.async_load(ptrs, tlx.local_view(bufs, i), mask=mask)
    tlx.async_load_commit_group([token])
    ptrs += BLOCK_K * stride_k
for k in range(num_blocks):
    tlx.async_load_wait_group(NUM_STAGES - 2)         # wait for current buffer
    acc = tlx.async_dot(tlx.local_view(bufs, k % NUM_STAGES), other, acc)
    i = k + NUM_STAGES - 1                            # prefetch index uses i, not k
    acc = tlx.async_dot_wait(1, acc)                  # BEFORE prefetch: protects the buffer from overwrite
    mask = offs_k[None, :] < K - i * BLOCK_K          # recompute: the last NUM_STAGES-1 prefetches are past the end
    token = tlx.async_load(ptrs, tlx.local_view(bufs, i % NUM_STAGES), mask=mask)
    tlx.async_load_commit_group([token])              # ALWAYS commit, even when the mask is all-false
    ptrs += BLOCK_K * stride_k
acc = tlx.async_dot_wait(0, acc)                      # epilogue: drain all pending ops
```

Pattern B mirrors this with `barrier_expect_bytes` + `async_descriptor_load` in prefill/prefetch and `barrier_wait(bar, phase)` in the loop (see `hopper-device-tma.md` for phase tracking and the bounds-guarded prefetch).

## Mask After local_load For Elementwise Consumers

Masked lanes of `async_load` always hold zero on NVIDIA: the lowering masks with the copy's ignore-source predicate and ignores `other`, so a nonzero `other=` doesn't choose the fill and no stale buffer contents survive. Zero padding suits `async_dot`, but it isn't every elementwise op's neutral element. After `tlx.local_load`, apply `tl.where(mask, data, fill)` whenever the neutral value isn't zero (`-inf` for max/softmax, `1.0` for products); sums can keep the zeros. Skip the mask only when the tile always divides the dimension evenly or when consuming via `async_dot`/TMA.

## Keep Ring Indices int32 And Element Offsets Wide

`tlx.local_view` indices require int32, so keep stage, buffer, and tile math (`k % NUM_STAGES`, `i = k + NUM_STAGES - 1`) pure int32 from the loop counter and constexprs. Element offsets are a different matter: inputs that each fit in int32 can still produce a `row * stride` that doesn't, once a tensor passes 2^31 elements, and the kernel then faults or writes out of bounds. When a tensor can be that large, cast before multiplying (`row.to(tl.int64) * stride`) or add an int64 tile base to the pointer and keep only the in-tile offsets in int32. Never feed a wide offset back into the loop-carried ring index.

## Defer The Buffer Release In Ws Consumers

In an already warp-specialized consumer loop (`wait full → dot → wait(0) → arrive empty`), overlap iterations by peeling a prologue, switching the in-loop drain to `async_dot_wait(1, acc)`, and arriving the PRIOR iteration's `empty` buffer instead of the current one; drain with `wait(0)` and arrive the final buffer in the epilogue. With `NUM_BUFFERS >= 2` the producer refills while the current WGMMA stays in flight. Replicate this in EVERY consumer-loop stage, never defer the arrive on the producer side, and see `hopper-warp-spec-pipeline-overlap.md` for the full chained-dot skeleton.

## Avoid The Sync Failure Modes

- `barrier_wait(bar)` without phase, or `async_descriptor_load` without a barrier: add both.
- Mixed patterns: pick pointer-based OR descriptor-based, never both.
- Pre-fill of `NUM_STAGES` buffers: pre-fill `NUM_STAGES - 1`.
- `async_dot_wait(1)` after the prefetch loads: move it before them.
- Prefetch indexed by `k`: use `i = k + NUM_STAGES - 1`.
- A loop-invariant `mask` reused while `ptrs` advances: the partial and past-end tiles read out of bounds — recompute the mask from `i` at every issue, and still commit the all-false tail group.
- Barriers allocated inside a helper: allocate at kernel scope and pass as args.
- Missing post-`local_load` mask where the neutral element isn't zero: masked lanes are zero, not `-inf` or `1.0`.
- int32 ring indices mixed with int64 offsets, or `row * stride` left in int32: compile error, or overflow on large tensors.
- cp.async below 4 vector bytes, or Pattern A refused from `BLOCK_K` and `num_warps` alone: fix contiguity, hints, and mask uniformity instead.
- Tier-B deferred arrive applied to the producer warp: breaks fill-then-arrive and races the consumer.

## Validate The Pipeline

Verify correctness across shapes, partial/boundary tiles, and repeated launches at the kernel's standard dtype tolerance. Re-run the profiler: global-load latency must hide behind compute without barrier-stall ballooning. Promotion requires a stable end-to-end win; a compiling pipeline that adds stalls is a regression.
