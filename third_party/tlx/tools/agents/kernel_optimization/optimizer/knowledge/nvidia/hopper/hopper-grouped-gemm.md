# Hopper Grouped GEMM

Use this guidance only for NVIDIA Hopper (H100, sm_90+) workloads that are a batch of N >= 2 independent GEMM sub-problems with distinct device addresses, currently dispatched as one kernel launch per sub-problem. It composes a single persistent launch sweeping every sub-problem, with warp-spec extensions for cross-group pipelining.

## Require The Grouped Shape

Apply only when ALL hold: N >= 2 independent sub-problems with per-problem `(M_i, N_i, K_i)`; dispatch is a host `for i in range(group_size)` loop with one launch per problem; per-problem launch overhead (5–20 us each) is measurable against per-problem compute. Reject when all shapes are identical on one contiguous batched tensor (use a `BATCH`-strided kernel), `group_size == 1`, or sub-problems are strided views of one tensor (use jagged-stride indexing). The monotonic SMEM ring and descriptor ring below apply only to TLX warp-specialized kernels (`tlx.async_tasks` producer/consumer; see `hopper-warp-spec-producer-consumer.md`).

## Pack The Pointer-Array ABI

Build five device tensors host-side and launch ONE persistent grid `(NUM_SM,)`:

```python
d_a_ptrs  = torch.tensor(A_addrs, device=DEVICE)                    # int64 [N]
d_b_ptrs, d_c_ptrs = ...                                            # int64 [N]
d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE) # int32 [N*3]: M,N,K per group
d_g_lds   = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)   # int32 [N*3]: lda,ldb,ldc
```

Inside the kernel, unpack six int32 shape/stride loads plus three int64 pointer loads, each followed by the mandatory `.to(tl.pointer_type(dtype))` cast — without it the int64 stays an integer and pointer arithmetic faults. Each leading dimension is the stride of the outer dimension of the descriptor as the kernel builds it, not a copy of `M`, `N`, or `K`: for an A descriptor shaped `[gm, gk]`, `lda` is the distance between A rows, and `ldb` and `ldc` play the same role for the B and C descriptors in whatever orientation the kernel uses. The ABI carries no inner-dimension stride, so the host must also check that each descriptor's inner dimension has unit stride and meets TMA alignment. Pre-allocate outputs host-side; pass `group_size` as a runtime arg, never constexpr.

## Walk The Linearized Tile Space

Each persistent CTA carries a `tile_idx` cursor from `tl.program_id(0)` over the concatenated per-group tile ranges, advancing `tile_idx += NUM_SMS` per tile. Cross-group work-stealing is automatic — CTAs that overshoot a small group fall through to the next:

```python
tile_idx, last_problem_end = tl.program_id(0), 0  # init ONCE before the loop
for g in range(group_size):
    gm = tl.load(group_gemm_sizes + g * 3); gn = ...; gk = ...
    num_tiles = tl.cdiv(gm, BLOCK_M) * tl.cdiv(gn, BLOCK_N)
    while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
        t = tile_idx - last_problem_end
        tile_m_idx, tile_n_idx = t // num_n_tiles, t % num_n_tiles
        # ... per-tile load + MMA + store ...
        tile_idx += NUM_SMS          # inside the while, after per-tile work
    last_problem_end += num_tiles    # inside for-g, outside the while
```

Keep the two-sided `while` predicate — dropping the lower bound lets a CTA re-enter a passed group. Never re-initialize `tile_idx` inside the `for g` loop.

## Amortize Per-Group Descriptors

When the body builds expensive per-group state (TMA descriptors, per-group SMEM init), hoist it into an `if (CTA touches g)` gate whose predicate is byte-identical to the `while` predicate, with the consume loop nested inside:

```python
for g in range(group_size):
    ...
    if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
        lda = tl.load(group_lds + g * 3)
        ldb = tl.load(group_lds + g * 3 + 1)
        a_desc = tlx.make_tensor_descriptor(desc_ptr, a_ptr, [gm, gk], [lda, 1], [BM, BK])  # once per CTA-touch
        # b_desc uses [ldb, 1]; the task that builds c_desc loads ldc and uses [ldc, 1]
        while tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            ...  # descriptors REUSED across all tiles of group g
            tile_idx += NUM_SMS
    last_problem_end += num_tiles
```

This pays the build at most `group_size` times per CTA instead of once per tile. Building descriptors inside the `while`, or using inner `if` instead of `while` (consumes one tile per group), are both wrong. The shape and the stride aren't interchangeable here: `[gm, gk]` bounds the descriptor, while `lda` locates its rows, so writing `[gk, 1]` silently assumes every group's A is contiguous and reads the wrong rows for a padded group.

## Keep One SMEM Ring Monotonic Across Groups

For warp-spec grouped GEMM, keep one SMEM ring with one `full`/`empty` barrier pair per slot, and initialize the producer's and consumer's `accum_cnt` once, before the `for g` loop. Derive `buf, phase = get_bufidx_phase(accum_cnt, NUM_STAGES)` at every K iteration and increment the counter exactly once there, no matter which tile or group the iteration belongs to. The producer waits for that slot's `empty` before it expects bytes and issues TMA, while the consumer releases `empty` only after the matching `async_dot_wait`.

That ordinary backpressure is what lets the producer run ahead safely. As the consumer frees slots, the producer can fill them with the next tile or the next group, up to the depth of the ring; it doesn't need a second barrier set to cross a group boundary. Don't split barriers without splitting the storage they guard, and don't reset `p` or `buf` per group. Either move lets group `g+1` believe a slot is free while group `g` may still be reading it, and a reset also desynchronizes the software phase from each mbarrier's internal phase once trip counts vary. Use the descriptor ring below when descriptor construction, rather than SMEM capacity, is what blocks cross-group overlap.

## Ring Device-Side Descriptors

When the kernel builds per-group TMA descriptors device-side, allocate a ring of `NUM_SMEM_BUFFERS + 1` global-scratch slots so group `g+1` builds overlap group `g` loads:

```python
desc_a_ptrs = tlx.allocate_tensor_descriptor(num=NUM_SMEM_BUFFERS + 1)  # +1 headroom mandatory
...
desc_buf, _ = get_bufidx_phase(accum_cnt_outer, NUM_SMEM_BUFFERS + 1)
tlx.make_tensor_descriptor(desc_ptr=desc_a_ptrs[desc_buf], base=a_ptr, ...)  # void write
a_desc = tlx.reinterpret_tensor_descriptor(desc_ptr=desc_a_ptrs[desc_buf],
                                           block_shape=[BLOCK_M, BLOCK_K], dtype=DTYPE)
```

`tlx.make_tensor_descriptor(desc_ptr, base, shape, strides, block_shape)` returns the typed descriptor handle — capture it (or use `reinterpret_tensor_descriptor` with identical `block_shape` per slot when the descriptor storage is pre-allocated). Drive the ring with a separate per-group counter `accum_cnt_outer`, advanced exactly once per CTA-touch-of-group inside the `if`; reusing the per-K-iter SMEM counter desyncs the cadence. The descriptor ring composes with the single monotonic SMEM ring above, because the two rings gate different resources.

## Avoid The Grouped Failure Modes

- Pointer tensor as int32: truncation past 4 GB. Keep int64; keep shape/stride tensors int32.
- Descriptor stride hardcoded from the shape (`[gk, 1]` for A, and the analogous forms for B and C): contiguous groups pass, while a padded group reads wrong rows with no fault, because the bad addresses still land inside the allocation. Always pass the group's loaded `lda`, `ldb`, or `ldc`.
- `tile_idx += NUM_SMS` outside the `while` or `last_problem_end += num_tiles` inside it: scrambled coverage. Placement is load-bearing.
- `if` predicate diverging from `while` predicate, or descriptor built above the `if`: wasted or faulting setup on untouched groups.
- A second barrier set over the same SMEM ring: the new barriers remove backpressure, so group `g+1` can overwrite slots group `g` hasn't consumed. Split storage and barriers together in a separately proven design, or keep one ring.
- `accum_cnt`, `p`, or `buf` reset per tile or group: the software phase drifts from the mbarriers once K trip counts vary, and the kernel hangs or reads stale slots.
- Descriptor ring depth without `+1`: producer wrap races in-flight loads — intermittent corruption.

## Validate The Grouping

Verify correctness across mixed per-group shapes, boundary tiles, degenerate groups, and repeated launches at the kernel's standard dtype tolerance. Include padded groups whose leading dimensions differ from their shapes — at least one `lda > gk` case, plus the B and C equivalents the ABI allows — since a contiguous-only test can't tell a loaded stride from a hardcoded one. Confirm single-launch launch-overhead elimination and that per-CTA tile coverage is complete (no unwritten tiles). Promotion requires a stable end-to-end win over the per-problem launch baseline.
