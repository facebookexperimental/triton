# Hopper Accumulator Orchestration

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX warp-specialized kernels whose inner loop drives `tlx.async_dot` into a register-resident `acc` and the WGMMA pipe is the serialization point. Pick the section(s) that match the symptom; recipes compose on one kernel.

## Recognize When The Accumulator Serializes

Apply when any of these hold: NCU shows the WGMMA tensor pipe well below peak with `Stall_Wait` or `Stall_Long_Scoreboard` dominant on the consumer task; SASS contains an in-loop `BAR.SYNC.DEFER_BLOCKING` (the sm_90 lowering of `wgmma.wait_group 0`) immediately followed by a per-element FMUL chain; a blockwise-FP8 kernel runs the slow-acc form `acc += tl.dot(a, b) * scale` per K-iter; the B operand is register-transposed (`tl.trans`) after a TMA load before the dot.

## Pingpong Two Accumulators With Distance-1 Drain

When the consumer K-loop emits exactly one `acc = tlx.async_dot(...)` plus `wait(0, acc)` per iteration (zero-distance drain), AND `BLOCK_M / (2 * replicate) >= 64`, AND `NUM_STAGES >= 2`: split the per-tile work into two accumulators `acc0`/`acc1` (halve M), issue both dots back-to-back, then drain only the older wave:

```python
for k in range(num_k_tiles):
    buf = k % NUM_STAGES
    # ... wait full_bars[buf]; split data_a_top / data_a_bot / data_b ...
    acc0 = tlx.async_dot(data_a_top, data_b, acc0)   # issue wave 0
    acc1 = tlx.async_dot(data_a_bot, data_b, acc1)   # issue wave 1
    acc0 = tlx.async_dot_wait(1, acc0)               # wave 1 still reads buf
    if k > 0:
        tlx.barrier_arrive(empty_bars[(k - 1) % NUM_STAGES], 1)
acc1 = tlx.async_dot_wait(0, acc1)
if num_k_tiles > 0:
    tlx.barrier_arrive(empty_bars[(num_k_tiles - 1) % NUM_STAGES], 1)
```

Wait distance must equal `(num_accumulators - 1)` and the waited tensor must be the older one. Crucially, `wait(1)` doesn't make the current slot empty, because wave 1 still reads its A half and B; arriving `empty` for `buf` there lets the producer overwrite live operands. Release lagging slots instead, as above, and release the final slot only after the trailing `wait(0)`. With separate A and B empties, lag both arrives the same way, and keep each barrier's existing `arrive_count` when replicas share a slot. Split A via `tlx.local_slice` on the producer-loaded SMEM tile (no new TMA descriptor); halve the C descriptor `block_shape` in M and emit two epilogue stores. In a persistent kernel, run the trailing wait and final release at the end of every tile's K-loop, not just once at kernel exit.

## Defer A Common Alpha Factor To The Epilogue

Deferral is exact only when the intended math gives every dot term the same factor. The accumulator must start at zero, the factor must stay loop-invariant, and no predicate or scale change may distinguish one term from another. Under exactly those conditions, keep the WGMMA chain unscaled and apply one post-multiply after the loop:

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(k_tiles):
    acc = tl.dot(a, b, acc)       # every term carries the same alpha
acc = acc * alpha                 # one FMUL chain at end-of-K
# add bias or other unscaled terms only after this multiply
```

An in-loop `acc *= alpha` on a running accumulator usually doesn't meet that gate, even when the alphas themselves multiply cleanly. Terms already present get every later rescale, while terms added afterward don't get the earlier ones, so replacing the statements with a product of all alphas changes the answer. Refuse deferral for predicated, per-iteration, or state-dependent scales, and for a nonzero initial accumulator that shouldn't be scaled. Rescale at the point where the term set changes instead: the FP8 `s_i / s_{i+1}` rule below is the model, because it converts the running accumulator into the next block's units before that block's terms arrive. Deferred and in-loop forms also round differently in floating point, so treat this as an algebraic rewrite and validate it, not as a bitwise one.

## Rescale FP8 Fast-Accumulate Only At Scale Boundaries

For blockwise-FP8 MMA with per-K-block scales and `BLOCK_K <= scale_block_k`: use the 3-arg `tl.dot(a, b, acc, out_dtype=tl.float32)` (single WGMMA, fast-accumulate in the tensor core) and rescale via `acc *= s_i / s_{i+1}` only every `k_multiple = scale_block_k // BLOCK_K` MMA-iters. The final-boundary close `s_{k+1} := 1` is mandatory (without it the last block divides by an OOB scale → NaN); add a tail-K guard for ragged K; prune autotune configs to `scale_block_k % BLOCK_K == 0`. Never use the 2-arg form `acc + tl.dot(a, b)` here.

## Transpose The B Operand In SMEM, Not Registers

When B is loaded by TMA in `[D0, D1]` and immediately `tl.trans`-posed before the dot (fp16/bf16 only): replace the register transpose with `b_buf_t = tlx.local_trans(b_buf)` on a `tlx.local_alloc` swizzled SMEM buffer — a metadata-only change with zero data movement — and pass the SMEM view directly into `tlx.async_dot`. Never `tlx.local_load` the swizzled tile to registers first (silent mismatch at deterministic indices). When B is stored axes-swapped relative to the dot instead, write `tl.dot(a, b.T, acc)` — the compiler folds `.T` into the WGMMA operand descriptor's transpose bit for free; never pre-transpose on the host or emit a SMEM transpose for typing. Skip both recipes on FP8 operands (different swizzle stride — reorganize the descriptor instead).

## Avoid The Orchestration Failure Modes

- `wait(0)` after issuing 2 waves: drains both, no win — use `wait(1)` on the older tensor.
- `wait(1)` on the newer tensor: wrong op returned, silent corruption.
- Arriving the current slot's `empty` after `wait(1)`: wave 1 still reads it, so the producer can overwrite live operands — release the previous slot.
- A missing final release after `wait(0)`: the producer stalls when the ring wraps, including on the next persistent tile.
- A common alpha left in the loop: an avoidable drain plus FMUL chain — defer it per above.
- Predicated or per-iteration alpha deferred as one product: later terms pick up factors they never had — rescale at each scale boundary instead.
- `local_load` of swizzled SMEM before the dot: silent mismatch — pass the view directly.
- Missing `s_{k+1} := 1` close or missing tail-K guard: NaN / skipped boundaries.

## Validate The Orchestration

Verify correctness at the kernel's standard dtype tolerance across shapes, boundary tiles, and repeated launches (FP8 fastacc may need `atol=1e-2, rtol=1e-2`). Re-dump SASS to confirm `BAR.SYNC.DEFER_BLOCKING` is gone from the K-loop where deferral applied; re-run NCU to confirm the WGMMA pipe rose and the consumer stall fell. Promotion requires a stable end-to-end win (typically ≥ +5% for pingpong and alpha-defer on the right shape).
