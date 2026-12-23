# Hopper Block-Sparse K-Loop

Use this guidance only for NVIDIA Hopper (H100, sm_90+) kernels that walk a block-sparse pattern over one loop dimension, where the host classifies sparse blocks at a coarse granularity and the kernel must iterate at a finer compute-tile grain. It decouples the two grains with an indirect-jump loop plus a constexpr fast-path for contiguous cases.

## Require The Two-Grain Mismatch

Apply only when the host mask granularity `SPARSE_BLOCK_SIZE` (e.g. 128) exceeds the kernel-grain `BLOCK` (e.g. 32–64, the native compute-tile size), with a runtime-supplied `block_indices[]` array enumerating the active sparse blocks. Enforce `tl.static_assert(SPARSE_BLOCK_SIZE >= BLOCK and SPARSE_BLOCK_SIZE % BLOCK == 0)` at kernel entry and derive `SPARSE_BLOCK_MULTIPLE = SPARSE_BLOCK_SIZE // BLOCK` as `tl.constexpr`. Reject `SPARSE_BLOCK_SIZE == BLOCK` — the multiple collapses to 1, the loop degrades to always-jump, and the indirect load fires every iteration. Keep `SPARSE_BLOCK_SIZE >= 2 * BLOCK`.

## Build The Indirect-Jump Loop

Advance `BLOCK` per iteration; at every `SPARSE_BLOCK_MULTIPLE`-th iteration, jump to the next sparse block via the precomputed index delta. Keep the advance branchless so the warp stays on one code path:

```python
@triton.jit
def get_offset_for_next_block(loop_iter, idx_array, total_blocks,
                              SPARSE_BLOCK, SPARSE_BLOCK_MULTIPLE, BLOCK,
                              BLOCKS_ARE_CONTIGUOUS: tl.constexpr):
    if BLOCKS_ARE_CONTIGUOUS:
        return BLOCK
    cur = loop_iter // SPARSE_BLOCK_MULTIPLE
    cur_block = tl.load(idx_array + cur, eviction_policy="evict_last")
    next_block = tl.load(idx_array + cur + 1, eviction_policy="evict_last",
                         mask=cur + 1 < total_blocks)
    needs_jump = (loop_iter + 1) % SPARSE_BLOCK_MULTIPLE == 0
    jump_to = (next_block - cur_block) * SPARSE_BLOCK - (SPARSE_BLOCK_MULTIPLE - 1) * BLOCK
    return jump_to * needs_jump + (1 - needs_jump) * BLOCK
```

Caller shape: `block_start = tl.load(block_indices) * SPARSE_BLOCK_SIZE`, `loop_end = min(num_blocks * MULTIPLE, max(cdiv(N_TOTAL, BLOCK), 1))`, then per iteration load at `block_start + block_off`, compute, and add the returned offset to both the index vector and `block_off`. Pass the same `BLOCK` the loop advances with, or offsets drift.

## Gate The Contiguous Fast-Path

Plumb `BLOCKS_ARE_CONTIGUOUS: tl.constexpr` from the host through the kernel signature into the helper. It MUST be constexpr so contiguous-mask cases DCE the entire indirect-load machinery and the loop degenerates into dense `+= BLOCK` advance. Without the annotation both branches emit and the fast-path win is lost. Never invoke the helper inside a dense `range(0, N_TOTAL, BLOCK)` loop — it assumes the loop variable is a sparse-iteration count, not a token offset.

## Protect The Index Loads

Both `block_indices` loads MUST carry `eviction_policy="evict_last"` — the small index array thrashes against the main tile loads otherwise. The lookahead load MUST carry `mask=cur_block_idx + 1 < total_blocks` — an unmasked OOB read at the last sparse block reads out of bounds and feeds garbage indices into the loop and surfaces as sporadic NaNs. Use Python-bool-free arithmetic for `needs_jump`: a Python `if needs_jump:` diverges the warp and costs ~2×.

## Avoid The Sparse-Loop Failure Modes

- Missing lookahead mask: sporadic NaNs at some CTAs' last sparse block.
- `SPARSE_BLOCK_SIZE == BLOCK`: always-jump degradation with per-iteration indirect loads.
- Omitted `evict_last`: elevated L2 miss rate as tile loads evict the index array.
- Non-constexpr contiguity flag: both branches emit; contiguous cases pay full indirect cost.
- Helper `BLOCK` mismatched with the loop stride: `block_off` drifts and tiles land on wrong rows.

## Validate The Sparse Loop

Verify correctness across sparse and contiguous masks, boundary blocks, single-block and empty-block edge cases, and repeated launches. Confirm the contiguous case emits no index loads (inspect the IR) and the sparse case matches dense-reference outputs on active blocks exactly. Promotion requires a stable end-to-end win over the dense loop at the target sparsity.
