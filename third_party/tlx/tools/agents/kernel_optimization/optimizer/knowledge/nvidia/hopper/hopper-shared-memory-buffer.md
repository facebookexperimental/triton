# Hopper Shared Memory Buffer

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels whose phases use same-shaped SMEM buffers with non-overlapping lifetimes. It cuts per-CTA SMEM via `reuse=` so more blocks fit under the 232,448-byte cap (see `hopper-machine-limits.md`).

## Reuse Dead Buffers With `reuse=`

When Stage 1 is fully done before Stage 2 starts, point Stage 2's allocation at Stage 1's dead buffer. The reuse is purely compile-time: no runtime overhead, and the freed bytes raise occupancy.

```python
buffers_X = tlx.local_alloc((BLOCK_M, BLOCK_K), dtype, NUM_STAGES)
# ... compute stage 1 ...
buffers_X2 = tlx.local_alloc((BLOCK_M, BLOCK_K), dtype, NUM_STAGES, reuse=buffers_X)
# ... compute stage 2 ...
```

## Match Shape And Dtype By Default

Keep the reused buffer identical to the original in shape and dtype, and never casually cross-reuse buffers of different types. That sameness is the conservative default, not a compiler requirement: the frontend checks only that the storage kind matches, and the compiler sizes shared backing to the largest physical view, so reuse across different shapes or dtypes compiles. Once shapes differ, though, byte extents and slot mapping become part of correctness, and an implicit legacy `reuse=<buffer>` hides both. Make that sharing explicit with `tlx.storage_alias_spec` plus `set_buffer_overlap`, or allocate separately and pay the SMEM.

```python
# Default: identical shape and dtype
buffers_X2 = tlx.local_alloc((BLOCK_M, BLOCK_K), dtype, NUM_STAGES, reuse=buffers_X)

# Cross-shape sharing: declare the alias and its overlap explicitly
spec = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
buffers_A = tlx.local_alloc((BLOCK_M, BLOCK_K), dtype_a, NUM_STAGES, reuse=spec)
buffers_B = tlx.local_alloc((BLOCK_N, BLOCK_K), dtype_b, NUM_STAGES, reuse=spec)
spec.set_buffer_overlap(tlx.reuse_group(buffers_A, buffers_B,
                                        group_type=tlx.reuse_group_type.shared))
```

## Prove Lifetimes Do Not Overlap

Apply `reuse=` only when Stage 1's last consumer (compute plus any async drain) completes before Stage 2's first producer issues. Concurrent execution needs separate buffers; when the lifetime analysis is unclear, keep separate buffers rather than risk silent data corruption.

## Hunt The Multi-Pass Shape

Any kernel shaped like `f(x) = g(reduce(x), x)` is a candidate: pass 1 reads a tile to produce a register-held statistic, pass 2 consumes a same-shaped tile again after pass 1's SMEM is dead. At the call site, pass 1 allocates the tile SMEM and pass 2 issues a second `tlx.local_alloc` of the same shape with `reuse=` pointing at pass 1's allocation, so both passes share the same physical SMEM.

```python
# Pass 1: read (BLOCK_M, D) tile, reduce to a register statistic
buffers_X = tlx.local_alloc((BLOCK_M, D), dtype, NUM_STAGES)
# ... pass 1 ...
# Pass 2: read same-shaped tile again on the same physical SMEM
buffers_X_s2 = tlx.local_alloc((BLOCK_M, D), dtype, NUM_STAGES, reuse=buffers_X)
# ... pass 2 ...
```

In multi-phase continuous pipelines the same default governs cross-phase sharing, with an explicit alias spec for deliberate cross-shape cases; see `hopper-multi-phase-pipeline.md` for the buffer-index and phase-continuity rules that compose with reuse.

## Avoid The Reuse Failure Modes

- Overlapping lifetimes: Stage 2 overwrites data Stage 1 still reads — silent corruption.
- Mismatched shapes or dtypes through implicit `reuse=<buffer>`: this compiles while hiding the slot mapping — use `storage_alias_spec` and state the overlap, or don't share.
- Unclear lifetimes: keep separate buffers; the SMEM saving is not worth the corruption risk.
- Reuse across phases that still share live barrier state without the multi-phase rules: apply `hopper-multi-phase-pipeline.md` first.

## Validate The Reuse

Verify correctness across shapes, boundary tiles, and repeated launches at the kernel's standard dtype tolerance. Show the per-CTA SMEM total before and after against the 232,448-byte cap with a 2–4 KB margin, confirm the expected resident-block lift in NCU, and require a stable end-to-end win — fitting the budget is necessary but not sufficient.
