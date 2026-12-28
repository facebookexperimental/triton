# Hopper Pointer Even Masking

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels using manual pointer arithmetic (`tl.load`/`tl.store` on computed pointers) where a tensor dimension is not evenly divisible by its block size. TMA and block-pointer loads handle bounds automatically and must NOT be converted to manual masking.

## Skip Masking When Bounds Are Automatic

Do NOT apply edge masking when ANY holds: loads use `tl.make_tensor_descriptor` + `tlx.async_descriptor_load` (bounds come from `shape`/`block_shape`, OOB zero-filled); loads use `tl.make_block_ptr` (bounds come from `boundary_check`). Replacing either with manual pointer arithmetic + masking degrades performance. Preserve existing TMA or block-pointer optimizations as-is.

Apply ONLY to manual `tl.load(ptr + offsets, mask=...)` / `tl.store` where no automatic bounds checking exists.

## Specialize On Evenness At Compile Time

Compute an `EVEN` constexpr via a launch heuristic so divisible shapes pay zero masking cost:

```python
@triton.heuristics({
    "EVEN": lambda args: (args["DIM"] % args["BLOCK"]) == 0,
})
@triton.jit
def kernel(..., EVEN: tl.constexpr):
    if not EVEN:
        mask = tl.arange(0, BLOCK) < (DIM % BLOCK)  # pre-compute ONCE, outside loop

    for i in range(num_iter):
        if not EVEN and i == num_iter - 1:
            data = tl.load(ptrs, mask=mask)
        else:
            data = tl.load(ptrs)
```

Rules: pre-compute the mask ONCE outside the loop; apply it only on the last iteration when not even; every other iteration loads unmasked. This shape covers the dimension the loop itself walks. A row dimension fixed by `pid_m` needs different placement, which the next section spells out.

## Start With The Absolute Mask

The absolute mask is correct for every program and every iteration, so it's the default an agent should generate:

```python
offs = pid * BLOCK + tl.arange(0, BLOCK)
mask = offs < DIM

# WRONG — this drops pid, so it stays all-true on a partial last tile
mask = tl.arange(0, BLOCK) < DIM
```

A remainder mask is only a cheaper spelling for the one partial tile, and only when the dimension isn't even. With `DIM=2433, BLOCK=128`, the last tile holds `2433 % 128 = 33` valid elements; every earlier tile is full, so applying `tl.arange(0, BLOCK) < 33` there would throw away most of the tile. When `DIM % BLOCK == 0`, the remainder is zero and there is no partial tile at all. Use the remainder only behind a test that names the partial tile, and keep the absolute form whenever that test isn't obvious.

Match the test to the axis that owns the dimension. The K-loop shape above masks its last iteration, because the loop walks K inside every program. Rows don't work that way: `M % BLOCK_M` belongs to the last `pid_m` program, or to the last M tile in a persistent walk, and that program needs its row mask on every K iteration and on the store. Moving the row mask to the K-loop's last iteration leaves earlier loads out of bounds. The safe two-dimensional patterns therefore stay absolute: `mask_row = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M) < M)[:, None]`, `mask_col = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N) < N)[None, :]`, and `mask_2d = mask_row & mask_col`. Specialize a dimension away with its own evenness or last-tile test, never with another axis's test.

## Keep Mask Types Out Of The Pipelined Loop Index

When adding masking to a software-pipelined loop, never let int64 mask arithmetic infect the int32 loop counter or buffer index (block pointers and `local_view` indices require 32-bit):

```python
# CORRECT: separate int64 mask computation from the int32 loop index
for k in tl.range(0, num_blocks, num_stages=1):
    stage = k % NUM_STAGES
    buf = tlx.local_view(buffers, stage)              # int32 index OK
    block_offset = base_offset + (k * BLOCK_SIZE).to(tl.int64)
    mask = (block_offset + tl.arange(0, BLOCK_SIZE)) < end_offset

# WRONG: reusing the loop variable for int64 offsets
for k in tl.range(0, num_blocks, num_stages=1):
    k_offset = base_offset + k * BLOCK_SIZE           # int64!
    stage = k_offset % NUM_STAGES                     # ERROR in local_view
```

Rules: loop-carried variables keep consistent types across ALL iterations; compute masks in dedicated variables; never feed mask offsets back into `k` or the prefetch index.

## Avoid The Masking Failure Modes

- Manual masking over TMA/block-pointer loads: degrades automatic bounds — preserve as-is.
- A loop-axis mask recomputed every iteration: wasted ALU — pre-compute it once and apply it on that loop's last iteration only.
- A remainder mask applied to every program: full tiles lose everything past the remainder — use the absolute mask, or test for the partial tile explicitly.
- The `M % BLOCK_M` row mask hung on the K-loop's last iteration: the last row program still loads out of bounds on earlier iterations — mask rows by `pid_m`, on every iteration and the store.
- int64 mask math fed into the loop index: `local_view` type error — separate mask variables.

## Validate The Masking

Verify correctness at the kernel's standard dtype tolerance on BOTH divisible and non-divisible shapes, making M, N, and K ragged one at a time so a mask hung on the wrong axis can't hide. Include full tiles before the partial one, single-block edge cases (`DIM < BLOCK`), and repeated launches. Confirm the `EVEN=True` specialization generates the unmasked path (no mask overhead on divisible shapes). Promotion requires passing correctness with no regression on already-even shapes.
