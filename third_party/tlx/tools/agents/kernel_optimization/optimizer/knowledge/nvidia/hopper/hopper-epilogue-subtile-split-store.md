# Hopper Epilogue Subtile Split Store

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels whose per-tile epilogue emits a single full-tile cast + store of a finished `(BLOCK_X, BLOCK_Y)` accumulator AFTER the inner MMA loop, with `BLOCK_Y >= 128` and a narrowing cast (fp32 → fp16/bf16/fp8/int8).

## Respect The Post-MMA-Only Scope

Split ONLY the finished `acc` (output of `tlx.async_dot`) along the output Y axis into K pieces for K smaller TMA stores. Never split an MMA operand and feed half-tiles into a new `tlx.async_dot` — Hopper MMA requires M to be a multiple of 64, N a multiple of 8 in [8, 256], and K ≥ 16, so a half-tile that drops M below a 64-multiple fails at JIT time with `AssertionError: M must be a multiple of 64 on Hopper`. If a downstream MMA re-consumes the tile, this guidance does not apply. Require `BLOCK_Y % K == 0` and (as a heuristic floor) `BLOCK_Y // K >= 64`; add both as `tl.static_assert`s. Skip when `BLOCK_Y < 128`, when the cast does not narrow, when the consumer is register-bound in the inner loop rather than the epilogue, or when stores use acquire/release or atomic semantics.

## Peel Subtiles With Reshape-Permute-Split

`tl.split` always splits the LAST axis, so permute the split axis to the end first. Peel without a register copy or SMEM round-trip:

```python
acc = tl.reshape(acc, (BLOCK_X, 2, BLOCK_Y // 2))
acc = tl.permute(acc, (0, 2, 1))
acc0, acc1 = tl.split(acc)

out0 = acc0.to(out_dtype)
out_desc.store([off_x, off_y],                out0)  # async — in flight during out1 cast
out1 = acc1.to(out_dtype)
out_desc.store([off_x, off_y + BLOCK_Y // 2], out1)
```

Cast AFTER the split so each `(BLOCK_X, BLOCK_Y/K)` cast pipelines into its own store; casting before the split forces the full-tile peak and defeats the relief. For K=4, recurse the triplet on each half. Compensate with an `EPILOGUE_SUBTILE ∈ {1, 2, 4}` constexpr toggle in the autotune sweep so the variant is selected per shape.

## Shrink The Output Descriptor And Free SMEM

Set the output TMA descriptor `block_shape` to `[BLOCK_X, BLOCK_Y // K]` — via the host pre-hook branched on `EPILOGUE_SUBTILE`, or device-side `tl.make_tensor_descriptor` directly. All K stores share the SAME descriptor; only offsets differ (`[off_x, off_y + k * BLOCK_Y // K]`, issued in increasing order). The epilogue staging buffer shrinks to `BLOCK_X * (BLOCK_Y/K) * out_dtype_bytes`, freeing `(K-1)/K` of its SMEM for deeper producer staging — then add the deeper `num_stages` configs to the autotune grid. The win comes from `num_stages++` reducing producer-wait time, not from subtiling itself (roughly neutral alone). Never bump `num_stages` without subtiling first — SMEM OOM at codegen.

## Decouple The Persistent Epilogue Tile-ID

In persistent kernels, deriving both load and store offsets from the same `tile_id` chains `prologue_{t+1} → epilogue_t`, blocking the next tile's TMA loads until the current store retires. Maintain two cursors:

```python
tile_id_c = start_pid - NUM_SMS
for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, warp_specialize=WS):
    # ... loads + inner reduction loop producing acc ...
    tile_id_c += NUM_SMS   # after compute, before the epilogue
    pid_x, pid_y = _compute_pid(tile_id_c, ...)  # identical args to the prologue decode
    # ... split-store epilogue at (off_x, off_y) ...
```

The lag is pure dataflow decoupling — decoded coordinates are byte-identical (`torch.allclose(rtol=0, atol=0)`). Initialize to `start_pid - NUM_SMS` (not `start_pid`), place the increment after compute, and pass identical `_compute_pid` args to both decodes.

## Avoid The Split-Store Failure Modes

- Split applied to an MMA operand: JIT-time `M must be at least 64` assert — split post-MMA only.
- Skipped `tl.permute`: wrong-axis peel, scrambled columns, `max_abs_diff` over tolerance.
- Cast before split: full-tile register peak — cast each `accN` after the peel.
- `block_shape` left at `[BLOCK_X, BLOCK_Y]`: TMA OOB / overlapping half writes.
- `tile_id_c = start_pid`: off-by-one, whole output shifted.
- `tile_id_c += NUM_SMS` placed before compute: last tile of the slice unwritten.
- Mismatched `_compute_pid` args between prologue and epilogue: output scrambled.

## Validate The Split Store

Verify correctness against the unsplit reference at the kernel's standard tolerance (byte-identical with `rtol=0, atol=0` for the decoupled tile-ID). Confirm SMEM accounting shows the freed staging bytes and the deeper `num_stages` config selected, and re-run NCU to confirm producer-wait fell without a barrier-stall balloon. Promotion requires a stable end-to-end win.
