# Blackwell Block-Scaled MMA

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX GEMM or attention MMAs whose operands are microscaled sub-byte floats — mxfp8 (E4M3 data, one E8M0 scale per 32 K-elements) or nvfp4 (E2M1 data, one scale per 16) — currently dequantized in software before a plain MMA.

## Gate on Genuine Per-Block Scales

Apply only when ALL hold: the MMA is `tlx.async_dot` / `tlx.async_dot_scaled` into a TMEM accumulator; operands carry per-K-block scales (mxfp8/nvfp4); and the alternative is a software dequant multiply plus a bf16/fp16 MMA. Skip on sm_90 (no scaled tcgen05 MMA — dequantize and use plain `async_dot`), skip single per-tensor/per-row scales (apply in the epilogue instead; the tensor core need not see them), and skip plain fp8 casts that need no scale.

Triton-track unification: `fp8_gemm_scaling_recipes` owns the per-tensor/per-row granularity choice and epilogue-dequant scaffolds — reuse its granularity decision and quantize host-side the same way. `fp8_subbyte_quantization_idioms` owns software bit-level encode/decode and packed scale transport — use it to *produce* fp8 data plus E8M0 scales. This document owns only the hardware fold-in: handing encoded values plus scales to the tensor core so no software decode runs at all. In Triton DSL there is no scaled-MMA call; the DSL path stays dequant-plus-plain-`tl.dot`.

## Quantize Host-Side Into the Preshuffled Scale Layout

Quantize each operand per format — mxfp8 uses E8M0 scales per 32 elements; NVFP4 data is e2m1 with block-16 scales (typically E4M3FN) — then reshape scales to the TMA-preshuffled 5D layout `[batch, REP_outer, REP_HEAD, 2, 256]`:

```python
B = (rows + 127) // 128
C = ((cols // block_size) + 3) // 4          # block_size 32 (mxfp8) or 16 (nvfp4)
scale_5d = swizzled.view(batch, B, C, 512).view(batch, B, C, 2, 256)
```

Build TMA descriptors for data and scales; size scale tiles in-kernel from `VEC_SIZE` (32 mxfp8, 16 nvfp4): `REP_M = cdiv(BLOCK_M, 128)`, `REP_K = cdiv(BLOCK_K, 128)`, `REP_HEAD = cdiv(cdiv(BLOCK_K, VEC_SIZE), 4)`, `SCALE_BYTES = REP * REP_HEAD * 2 * 256`.

## Stage Scales to TMEM and Fold Them Into the MMA

Allocate SMEM landing buffers `(1, REP, REP_HEAD, 2, 256)` uint8 plus TMEM staging `(rows, SCALE_BYTES // rows)` next to the fp32 TMEM accumulator, then replace the dequant-then-plain-MMA sequence:

```python
A_FMT = tlx.get_fp8_format_name(tlx.dtype_of(a_ptr))   # "e4m3" | "e5m2" only; pass literal "e2m1" for FP4
B_FMT = tlx.get_fp8_format_name(tlx.dtype_of(b_ptr))
tlx.tmem_copy(a_scale_smem[buf], a_scale_tmem[0])      # (smem_src, tmem_dst)
tlx.tmem_copy(b_scale_smem[buf], b_scale_tmem[0])
tlx.async_dot_scaled(a_fp8, b_fp8, acc,
                     a_scale_tmem[0], A_FMT, b_scale_tmem[0], B_FMT,
                     use_acc=(k > 0), mBarriers=[dot_bar])
```

Feed the fp8 bytes directly — delete the bf16 dequant tile and its SMEM store. B must be SMEM (A may be SMEM or TMEM); derive format strings from the pointer dtype, never hard-code them. MMA minimums: `M == 128` (or `M == 64` with a 64-row accumulator under 2-CTA), `K >= 16`, `N` a multiple of 8 in [8, 256]. For the 2-SM variant pass `two_ctas=True` (see `blackwell-2cta-gemm.md`); staged scale buffers compete with the accumulator for TMEM columns — see `overlapping-tmem-accumulators.md` for column accounting, not repeated here.

## Avoid the Block-Scaled Failure Modes

- Manual fp8→bf16 dequant kept alongside the scaled MMA: correct but pays 2x SMEM and loses fp8 rate — delete it.
- `tmem_copy` args swapped: scales never reach TMEM — order is `(smem_src, tmem_dst)`.
- Hard-coded format string mismatching the dtype, or raw non-preshuffled scales: silent numeric corruption — derive the format, preshuffle host-side.
- Wrong `VEC_SIZE` in `REP_HEAD`/`SCALE_BYTES`: scale-tile size mismatch — 32 for mxfp8, 16 for nvfp4.
- `use_acc=True` on the first K-iter: accumulates uninitialized TMEM — gate on `k > 0`.

## Validate the Fold-In

Verify the preshuffled layout arithmetic against the canonical reference (`ops/kernels/mm_mxfp8/sm100.py`, the `_scale_5d` reshape) for the exact tile shape before trusting numerics (mechanism transcribed, not GPU-validated at authoring). Check output at workload tolerance across tiles and K-tails, confirm the bf16 operand footprint is gone, and re-run NCU: the dequant ALU must vanish and tensor-pipe utilization must rise. Promotion requires a stable end-to-end win.
