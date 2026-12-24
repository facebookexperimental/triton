# Hopper Output Pointer Increment

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels that store outputs inside a loop using pointer arithmetic (`tl.store` to computed pointers). It does not apply to TMA stores, which handle addressing via descriptors.

## Check For The Recalculation Pattern First

Scan the store loop before touching anything. This guidance applies ONLY when you see per-iteration recalculation from base:

```python
# RED FLAG — recalculation per iteration; this guidance applies
for k in range(num_blocks):
    offs = k * BLOCK + tl.arange(0, BLOCK)
    ptrs = ptr + base + offs[:, None] * stride_row + cols[None, :] * stride_col
    tl.store(ptrs, val)
```

Report as no-op and skip when ANY holds: the loop already uses `ptrs += BLOCK * stride`; all stores go through TMA descriptors (no pointer to increment); there is a single store outside any loop.

## Hoist The Pointer And Increment Per Iteration

Compute the full pointer expression ONCE before the loop, then advance it by one block-stride per iteration:

```python
# FAST: calculate once, increment per iteration
ptrs = ptr + batch_offset + tl.arange(0, BLOCK)[:, None] * stride_row + cols[None, :] * stride_col

for k in range(num_blocks):
    out_mask = (k * BLOCK + tl.arange(0, BLOCK))[:, None] < NUM_ROWS
    # ... compute val ...
    tl.store(ptrs, val, mask=out_mask)
    ptrs += BLOCK * stride_row  # cheaper than full recalculation
```

Rules: initialize the complete expression (base + row offsets + column offsets) before the loop; keep the mask expression per-iteration (bounds checking is unavoidable); increment AFTER the store by exactly one block of the advanced axis.

## Avoid The Increment Failure Modes

- Incrementing before the store instead of after: every tile lands one block off — silent corruption.
- Incrementing by the wrong stride (column stride on a row walk, or byte count instead of element stride): misaligned stores.
- Hoisting the mask alongside the pointer: the mask still depends on `k`; hoisting it breaks boundary tiles.
- Applying to TMA descriptor stores: descriptors take coordinates, not pointers — there is nothing to increment.

## Validate The Increment

Verify correctness across boundary tiles (non-divisible dimensions) and repeated launches at the kernel's standard dtype tolerance, comparing against the pre-change baseline bit-for-bit where the dtype is exact. Confirm the win with a multi-trial median benchmark; promotion requires a stable end-to-end improvement.
