# Blackwell TMEM Epilogue Fusion

Use this guidance only for NVIDIA Blackwell (sm_100+) tcgen05 GEMM kernels whose accumulator lives in TMEM (written by `tlx.async_dot`, read back via `tlx.local_load`) and are immediately followed by a memory-bound tile-local pass — silu / sigmoid-gate / GELU / bias-add / elementwise gate / per-row/col scale — currently implemented as a separate kernel re-reading the `[M, N]` product from DRAM.

## Gate On Tile-Local Memory-Bound Work

Fuse only when ALL hold: the accumulator is already in registers at the store site; the downstream op streams `[M, N]` with O(1) arithmetic per element (a standalone second kernel costs 3x `[M, N]` DRAM traffic: GEMM write + activation read + activation write, versus one fused store); its other inputs are the accumulator itself, small per-row/col vectors (bias/gamma `[N]`), or one cheap TMA-loadable tile. Reject ops needing a cross-tile reduction the GEMM tile does not own (softmax denominator or layernorm stats spanning N-tiles — that needs the cross-CTA reduce pattern in `blackwell-multi-cta-reduction.md`), fusions that spill epilogue fp32 registers (peel the store along N first), and operands produced by a separately-scheduled kernel.

## Consume The Accumulator Before The Store

TMEM has no direct path to SMEM or GMEM: the only legal path is `TMEM -> register (local_load) -> SMEM (local_store) -> GMEM (TMA)`, and the fused op lives in the register stage. In a warp-specialized kernel the epilogue task consumes the accumulator through the MMA task's `tmem_full`/`tmem_empty` handoff — wait, load, release the TMEM buffer *before* computing so the next MMA overlaps the fused math:

```python
tlx.barrier_wait(tmem_full_bars[buf], phase)   # MMA filled this buffer
result = tlx.local_load(acc_sub)               # TMEM -> regs, fp32
tlx.barrier_arrive(tmem_empty_bars[buf], 1)    # release BEFORE the math
z = _add_f32x2(result, bias_slice)
out = _mul_f32x2(z, sigmoid_approx_fp32(z))    # silu gate
tlx.local_store(c_smem, out.to(out_dtype))
tlx.fence_async_shared()
tlx.async_descriptor_store(c_desc, c_smem, [offs_m, offs_n])
```

Bound in-flight stores with `async_descriptor_store_wait` against the SMEM bounce-buffer count, and drain with `wait(0)` before exit. When the accumulator fills TMEM and one buffer stalls the MMA behind the whole epilogue, the fix is the overlapped 2-slot layout in `overlapping-tmem-accumulators.md` — that doc owns the layout; this doc owns what the epilogue computes.

## Fuse With SFU And Packed Math

Compute `sigmoid`/`tanh`/`gelu` via the `tanh.approx.f32` unit and run gate/bias math two fp32 lanes per instruction. (Pseudocode below: `sigmoid_approx_fp32(z) = 0.5 + 0.5*tanh(0.5*z)` and the `_mul_f32x2` / `_add_f32x2` / `_fma_f32x2` lane-pair helpers are illustrative names, not TLX APIs — implement them with the kernel's existing packed-math helpers.) Menu on the `result` register tile: `silu(z) = z*sigmoid(z)`; SE gate `2*x*sigmoid(z)` with a separately-loaded `x`; tanh GELU `0.5*z*(1+tanh(0.79788456*(z+0.044715*z^3)))`; bias+ReLU; per-col gamma scale. Source any extra fused tile (gate `x`) in the producer task with its own full/empty barriers — never block the MMA on it. A pre-gate value needed for backward (e.g. `s = sigmoid(z)`) ships as a second `async_descriptor_store` from its own SMEM buffer and still beats a separate kernel.

## Adopt The Triton-Track Store Discipline

Merge the Triton-track `epilogue_store_idioms` rules at the fused store site. Snapshot-then-gate: when emitting both a pre-gate snapshot and a gated result, store the raw accumulator tile BEFORE the in-register gate — after means both outputs hold the gated value. Residual fold: apply `acc += x_residual * D` (fp32, `D` hoisted once per CTA) BEFORE any snapshot/gate/store so the saved value includes it. Dtype polymorphism: cast the fp32 result once, directly to the destination's element type — `out.to(out_dtype)` for a descriptor output, `out_ptr.dtype.element_ty` when there's a pointer — and never write a `.to(tl.float16)` literal on a kernel that may see bf16 output. Range is the reason, not mantissa width: fp16 has more mantissa bits than bf16, but its largest finite value is 65504, so an epilogue value of 1.0e5 becomes `+inf` in fp16 and stays infinite through the bf16 cast, where a direct cast would have kept it finite. Small magnitudes take the same kind of damage at the other end, losing bits in fp16 subnormals and then flushing to zero. Double rounding can also move a value sitting just past a bf16 midpoint by one bf16 ULP, although that's minor next to producing infinities. Dialect difference: Triton DSL stores with `tl.store`/`block_ptr` directly, while TLX must bounce through `local_store` + `fence_async_shared` + `async_descriptor_store`.

## Avoid The Fusion Failure Modes

- Storing the raw accumulator then re-loading it for the op: the round-trip this fusion removes.
- Fused math before `barrier_arrive(tmem_empty)`: MMA stalls behind the epilogue.
- Cross-tile op fused per-tile: each tile normalizes by its own partial — wrong result.
- `tl.sigmoid`/`tl.exp` in the hot epilogue: the epilogue becomes the new bottleneck.
- Bias indexed by global `n` instead of tile `offs_bn + slice`: shifted bias per tile.
- Missing `fence_async_shared()` before the TMA store: sporadic torn output.
- `.to(tl.float16)` literal at a dtype-polymorphic store: bf16 outputs gain infinities wherever the epilogue exceeds fp16's range, and zeros where it falls below. Tests whose values stay inside fp16 range won't catch either one.

## Validate The Fusion

Check output against the two-kernel baseline at workload tolerance, and when the kernel is dtype-polymorphic, include a bf16-output run whose epilogue magnitudes exceed fp16's finite range wherever the fused op can produce them, checking that the result stays finite rather than only checking tolerance on comfortable values. Confirm exactly ONE `[M, N]` store remains with the intermediate DRAM tensor and second launch gone, and confirm the epilogue is not the new bottleneck (SFU/packed-math, subtiled along N if register-heavy).
