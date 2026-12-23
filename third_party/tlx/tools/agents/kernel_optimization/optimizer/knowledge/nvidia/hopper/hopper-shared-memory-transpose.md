# Hopper Shared-Memory Transpose

Use this guidance only for NVIDIA Hopper (H100, sm_90) TLX kernels where a downstream tensor-core op (e.g., `tlx.async_dot`) consumes the transpose of a tile loaded into SMEM in its natural (non-transposed) layout.

## Transpose In SMEM With local_trans

Load the source tile normally into SMEM, then take the transposed view as a zero-copy view:

```python
buffers_X = tlx.local_alloc((BLOCK_M, BLOCK_K), dtype, NUM_STAGES)
buffer_x = tlx.local_view(buffers_X, k % NUM_STAGES)
<load buffer_x>                    # natural layout, coalesced GMEM access
buffer_xt = tlx.local_trans(buffer_x)
acc = tlx.async_dot(buffer_xt, buffer_y, acc)
```

`tlx.local_trans()` produces the `nv_mma_shared_layout` tensor cores require, avoids bank conflicts on the 32-bank SMEM (see `hopper-machine-limits.md`), and keeps GMEM accesses coalesced. Prefer masking BEFORE the transpose, not after — simpler and safer.

Check the resulting majorness before using the view, because `local_trans` moves no data and dtype decides which physical layouts WGMMA accepts. For 8-bit and tf32 operands the post-transpose view must be K-major, meaning the dot's reduction dimension stays contiguous in SMEM; MN-major views, where an output dimension is contiguous instead, are fp16/bf16-only. The snippet above is one of those restricted cases: transposing `(BLOCK_M, BLOCK_K)` and feeding it as the first operand makes `BLOCK_M` the reduction dimension while `BLOCK_K` stays contiguous, so copy it as written only for fp16 or bf16. The broadly safe shape is B loaded `[N, K]` followed by `local_trans` to `[K, N]`, as in attention's K^T, because K remains contiguous and the pattern holds for every dtype.

## Never Load The Transposed View Directly

Do not load the transpose by swapping indices in pointer arithmetic:

```python
# WRONG: strided GMEM access, wrong SMEM layout, bank conflicts
xt_ptrs = X_ptr + offs_k[:, None] * stride_xm + offs_m[None, :] * stride_xk
tl.async_load(xt_ptrs, buffer_xt)
```

This breaks coalescing (bandwidth collapse), creates the wrong SMEM layout for tensor cores, causes bank conflicts, and defeats hardware swizzling. The transpose belongs in SMEM, never in the GMEM access pattern.

## Avoid The Transpose Failure Modes

- Swapped-index loads: uncoalesced GMEM + wrong layout — load natural, then `local_trans`.
- An MN-major 8-bit or tf32 operand: WGMMA doesn't accept that physical layout — load the tile so the reduction dimension stays contiguous, as B `[N, K]` does.
- Mask after transpose: fragile masking on the transposed view — mask first.
- Tile too large for SMEM: budget `(BLOCK_M × BLOCK_K) × bytes × stages` against the 232,448-byte cap before adopting the pattern.

## Validate The Transpose

Verify bit-correct results against the non-transposed reference across shapes and boundary tiles. Confirm via NCU that GMEM coalescing holds and tensor-pipe utilization does not regress; promote only on a stable end-to-end win or parity with cleaner layout.
