# Hopper Host TMA

Use this guidance only for NVIDIA Hopper (H100, sm_90) kernels with static shapes known at launch time. It pre-computes tensor descriptors on the host to remove per-launch overhead. For dynamic or runtime-dependent shapes use `hopper-device-tma.md` instead.

## Refuse The Unsuitable Shapes

Host TMA needs static, regular ≥2D tile loads. Refuse when ANY holds:

- **1D-only loads** (reductions, elementwise): descriptors need `[BLOCK_M, BLOCK_K]` tiles. Fused kernels may still use TMA for their 2D portion.
- **Iteration-dependent masking**: per-iteration valid-region changes cannot fit a static descriptor — use `tlx.async_load` with dynamic masks instead.
- **Highly irregular access**: sparse, scattered, or per-element conditional loads.
- **Already-efficient `async_load`**: good pipelining converts at added complexity with no guaranteed win.

## Build The Descriptor With A Dummy Block Shape

Construct from `triton.tools.tensor_descriptor.TensorDescriptor` (`triton.tools.experimental_descriptor` still exists but is legacy — do not use it). Pass `block_shape=[1, 1]` in the constructor so autotuning stays live, then set the real shape in a `pre_hook`:

```python
from triton.tools.tensor_descriptor import TensorDescriptor
desc = TensorDescriptor(tensor, shape=[M, K], strides=[K, 1], block_shape=[1, 1])

def hook(nargs):
    nargs["desc"].block_shape = [nargs["BLOCK_M"], nargs["BLOCK_K"]]

configs = [triton.Config({'BLOCK_M': 128, 'BLOCK_K': 64}, num_stages=4, pre_hook=hook)]
```

Row-major 2D strides are `[num_cols, 1]`; col-major `[1, num_rows]`. Keep `block_shape` power-of-2: non-power-of-2 shapes are rejected by default and only pass with `TRITON_ALLOW_NPOT` enabled. Only SMEM buffers must be power-of-2 in any case (pad the buffer, load the true size).

## Load Into SMEM With Inline Byte Counts

```python
buf = tlx.local_alloc((BLOCK_M, BLOCK_K), tlx.dtype_of(desc))
bars = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=1)
bar = tlx.local_view(bars, idx)
tlx.barrier_expect_bytes(bar, 2 * BLOCK_M * BLOCK_K)   # inline: assignment kills constexpr
tlx.async_descriptor_load(desc, buf, [offset_m, offset_k], bar)
tlx.barrier_wait(bar, phase=0)
```

The byte-count multiplier is the element size (2 for fp16/bf16, 1 for fp8, 4 for fp32): `2 * BLOCK_M * BLOCK_K`. Keep the base pointer static across loop trips — the offset field `[offset_m, offset_k]` already handles advance. Never load into a register buffer. The host descriptor itself needs no `triton.set_allocator`, so don't install one from a library launcher; a kernel that also builds device descriptors still needs the application to have configured an allocator.

## Flatten Batches Only For Static Autotuned Cases

Rarely used: only when the batch size is compile-time known AND autotune sweeps block shapes; otherwise default to `hopper-device-tma.md` batch handling. Flatten on the host (`shape=[B * NUM_ITEMS, DIM]`) and offset by the dimension count in-kernel (`offset_row = pid_batch * NUM_ITEMS`), keeping the `pre_hook` block-shape update. Dynamic batch sizes, no-autotune kernels, and runtime shapes all route to device TMA.

## Avoid The Host-TMA Failure Modes

- `block_shape` set in the constructor: breaks autotuning — dummy plus `pre_hook`.
- `set_allocator()` added for the host descriptor: unnecessary, and it replaces the caller's allocator — remove it.
- Byte count stored in a variable: `'tensor' object has no attribute 'value'` — always inline.
- Base pointer advanced in the loop: double-advance — keep it static, use offsets.
- TMA load into registers: hardware restriction — target `tlx.local_alloc` SMEM.
- Static descriptor on iteration-dependent masks: silently wrong bounds — use `async_load`.
- Host batch flattening on dynamic batches: switch to the device-TMA per-batch pattern.

## Validate The Rewrite

Verify correctness across autotune configs, block shapes (including non-power-of-2), batch counts, and repeated launches. Confirm descriptor overhead vanishes from the profile and per-launch latency drops versus the `async_load` baseline. Promotion requires a stable end-to-end win.
