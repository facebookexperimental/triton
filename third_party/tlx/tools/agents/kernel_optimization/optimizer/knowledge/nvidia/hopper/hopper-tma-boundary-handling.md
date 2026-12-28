# Hopper TMA Boundary Handling

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels whose TMA load tiles may extend past tensor boundaries, or whose reductions need a non-zero fill for out-of-bounds elements. For descriptor construction and store-side trailing tiles, see `hopper-tma-descriptor-shapes.md`.

## Rely On Hardware OOB Behavior

TMA handles boundary tiles in hardware with no software masking: loads zero-fill OOB elements by default (`padding="zero"`, or `padding="nan"` for NaN-fill), and stores silently drop OOB writes. `block_shape` is constexpr and cannot change at runtime — always issue the full block size on tail tiles and let the hardware absorb the excess. Where zero is the accumulation identity (`0 × anything = 0`), use TMA as-is with no fixup:

```python
for k in range(tl.cdiv(N, BLOCK_N)):
    tile = desc.load([m_offset, k * BLOCK_N])  # OOB -> zero, harmless
    acc = accumulate(tile, acc)
```

Never emit a 2D descriptor with `shape[dim] < block_shape[dim]` unguarded: some Hopper configurations produce silent data corruption (compiles clean, outputs garbage). Pad the tensor in the launch function or restructure to 1D (below).

## Apply Register Fixup For Reductions

Zero-fill corrupts reductions whose identity is not zero (inflated sums, shifted mean/variance). Load the full tile via TMA, then replace padded lanes in registers with `tl.where` — one select instruction, negligible cost, uniform control flow, warp-spec compatible, no full/tail loop split:

```python
tile = desc.load([m_offset, n_offset])  # OOB -> zero
offs_n = n_offset + tl.arange(0, BLOCK_N)
oob_mask = offs_n[None, :] >= N
tile = tl.where(oob_mask, FILL_VALUE, tile)  # -inf for max, 0 for sum
```

For mean-style reductions, zero-fill alone underestimates the mean: divide by the valid-lane count (`tl.sum((~oob_mask).to(tl.float32))`), never by `BLOCK_SIZE`. When real data is guaranteed NaN-free, the alternative is `padding_option="nan"` plus `tl.where(tl.math.isnan(tile), FILL_VALUE, tile)`.

## Choose 1D Vs 2D Descriptors

Prefer 2D TMA for multi-dimensional tile access (single descriptor; zero-fill usually fine). Use 1D TMA for per-row processing or whenever a dim may be smaller than the block — 1D OOB is well-defined where 2D risks silent corruption:

```python
row_desc = tl.make_tensor_descriptor(
    ptr + row_idx * stride_row, shape=[n_cols], strides=[1],
    block_shape=[BLOCK_SIZE])  # 1D: TMA zero-fills OOB gracefully
```

Offset the base pointer per row; 2D shapes guaranteed `>= block_shape` stay 2D.

## Fall Back To Block Pointers When Fixup Collides

Revert to `tl.make_block_ptr` plus `boundary_check` (deprecated — prefer masked `tl.load` where it expresses the same masking) only when register fixup cannot distinguish padding from data: real data contains zeros colliding with zero-fill AND NaN-fill also collides, custom per-element masking exceeds what offset-based `tl.where` expresses, or a mostly-OOB tail wastes more ALU plus fixup than one masked pointer load costs. The last case is rare — TMA's async-copy advantage usually outweighs padding ALU — so demand profiler timing (e.g. Proton intra-kernel) before falling back; never decide it from static reasoning. In practice, register fixup covers the vast majority of cases.

## Avoid The Boundary Failure Modes

- Unpadded 2D descriptor with `shape[dim] < block_shape[dim]`: silent garbage on reductions.
- Raw `tl.sum(tile)` over zero-padded lanes: inflated sums — fix up with the reduction identity first.
- Mean divided by `BLOCK_SIZE`: underestimated — divide by the valid-lane count.
- Fixup mask built from values instead of offsets: indistinguishable from real zeros — mask on `offs >= N`.
- Full/tail loop split for TMA: unnecessary divergence — one uniform loop with fixup.
- Pointer-style masking applied on top of TMA: redundant — TMA already bounds the transfer.

## Validate The Boundaries

Verify correctness at the kernel's standard dtype tolerance across exact-multiple and non-multiple shapes, degenerate `shape < block` dims, every reduction identity in the kernel (sum, max, mean), and repeated launches. Confirm the tail iteration produces no NaN/garbage lanes and that any block-pointer fallback carries profiler evidence of a win.
