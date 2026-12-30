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

Do not load the transpose by swapping axes in pointer arithmetic. The recognition pattern below addresses the right elements for a K-contiguous `X` (`offs_m` and `offs_k` are absolute) — each offset keeps its own dimension's stride, and only the broadcast axes swap — and it's still the pattern to replace:

```python
# WRONG PATTERN: the addresses are X[m, k], but the transpose lives in the GMEM access pattern
buffers_XT = tlx.local_alloc((BLOCK_K, BLOCK_M), dtype, NUM_STAGES)
buffer_xt = tlx.local_view(buffers_XT, k % NUM_STAGES)
xt_ptrs = X_ptr + offs_k[:, None] * stride_xk + offs_m[None, :] * stride_xm
xt_mask = (offs_k[:, None] < K) & (offs_m[None, :] < M)
token = tlx.async_load(xt_ptrs, buffer_xt, mask=xt_mask)
```

Swapping the strides along with the axes (`offs_k * stride_xm + offs_m * stride_xk`) is a different and worse bug: it addresses `X[k, m]`, so it reads the wrong elements and can leave the allocation when a swapped coordinate runs past the dimension it's now indexing. Even written correctly, the transposed load puts contiguous K elements down the tile's rows while the trailing M axis steps by `stride_xm`, so the copy loses the natural load's unit-stride trailing dimension and commonly its vectorization and coalescing with it. A separate `(BLOCK_K, BLOCK_M)` allocation also changes the physical SMEM layout and majorness relative to the `local_trans` view, so the dtype check above has to be redone rather than assumed. The transpose belongs in SMEM, never in the GMEM access pattern.

## Avoid The Transpose Failure Modes

- Transposed-axis loads: the GMEM copy loses its unit-stride trailing dimension, and swapped strides on top of swapped axes read `X[k, m]` instead of `X[m, k]` — load natural, then `local_trans`.
- An MN-major 8-bit or tf32 operand: WGMMA doesn't accept that physical layout — load the tile so the reduction dimension stays contiguous, as B `[N, K]` does.
- Mask after transpose: fragile masking on the transposed view — mask first.
- Tile too large for SMEM: budget `(BLOCK_M × BLOCK_K) × bytes × stages` against the 232,448-byte cap before adopting the pattern.

## Validate The Transpose

Verify bit-correct results against the non-transposed reference across shapes and boundary tiles. Confirm via NCU that GMEM coalescing holds and tensor-pipe utilization does not regress; promote only on a stable end-to-end win or parity with cleaner layout.
