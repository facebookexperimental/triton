# Blackwell Block-Scaled MMA

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX GEMM or attention MMAs whose operands are microscaled sub-byte floats — mxfp8 (E4M3 or E5M2 data, one E8M0 scale per 32 K-elements) or nvfp4 (E2M1 data packed two values per byte along K, one E4M3FN scale per 16 K-elements) — currently dequantized in software before a plain MMA. Those are different data formats, scale formats, and block sizes; no step below may borrow the other format's.

## Gate on Genuine Per-Block Scales

Apply only when ALL hold: the MMA is `tlx.async_dot` / `tlx.async_dot_scaled` into a TMEM accumulator; operands carry per-K-block scales (mxfp8/nvfp4); and the alternative is a software dequant multiply plus a bf16/fp16 MMA. Skip on sm_90 (no scaled tcgen05 MMA — dequantize and use plain `async_dot`), skip operands whose only scale is a single per-tensor/per-row one (apply it in the epilogue instead; the tensor core need not see it), and skip plain fp8 casts that need no scale. NVFP4 often carries both kinds at once: the block-16 E4M3FN scales go to the MMA, while any FP32 global or per-token scale in the quantization contract stays in the epilogue.

Triton-track unification: `fp8_gemm_scaling_recipes` owns the per-tensor/per-row granularity choice and epilogue-dequant scaffolds for FP8 — reuse its granularity decision there, but don't apply its FP8 encoding to NVFP4. `fp8_subbyte_quantization_idioms` owns software bit-level encode/decode and packed scale transport — use it to *produce* each format as defined above (FP8 data plus E8M0 scales for mxfp8; packed E2M1 plus E4M3FN scales for NVFP4). This document owns only the hardware fold-in: handing encoded values plus scales to the tensor core so no software decode runs at all. Plain Triton can express a compiler-managed version with `tl.dot_scaled`; use this document for the hand-rolled TLX pipeline, where buffer placement, TMA descriptors, and barriers are explicit.

## Quantize Host-Side Into the Preshuffled Scale Layout

Quantize each operand per format, then pack its natural scales — `[rows, K // VEC_SIZE]`, with `VEC_SIZE` 32 for mxfp8 and 16 for NVFP4 — into the 5D TMA layout `[batch, cdiv(rows, 128), cdiv(K, VEC_SIZE * 4), 2, 256]`. A reshape to that shape isn't a preshuffle and leaves the scales in the wrong places: each 512-byte atom covers 128 rows by 4 scale columns, and inside an atom the natural `(row, col)` scale belongs at byte `(row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4`, so the packing has to pad both axes to whole atoms and permute, not just view.

Don't reimplement that permutation. Start from the production helper for the shape you're in, adapting it into the kernel's host code when the helper is private to another op:

- Dense mxfp8: `_scale_5d(scale, rows, K, sf_layout)` in `third_party/tlx/ops/kernels/mm_mxfp/sm100.py`. Its `natural` path pads ragged rows and permutes (that op already requires K in whole atoms); `cublas_blocked` only views scales the caller already packed, so don't use it to launder raw scales. It produces batch 1.
- Grouped or batched mxfp8: `prepare_scales` (with `_swizzle_scale_to_5d`) in `third_party/tlx/ops/kernels/grouped_gemm_mxfp/_scales.py`, whose `natural` path pads rows and scale columns and carries the batch axis.
- NVFP4: `swizzle_scales(scale)` in `third_party/tlx/ops/kernels/moe_nvfp4/sm100.py`. It requires a row count that's a multiple of 128 and a scale-column count that's a multiple of 4, so pad to whole atoms first. It restores the scale dtype after swizzling the bytes, which the next section depends on.

Preserve the semantic scale dtype through packing: E8M0 scales travel as uint8, while NVFP4 scales stay `torch.float8_e4m3fn`. Lowering infers the scale kind and vector size from the scale tensor's element type and shape, and integer block-16 scales select UE5M3 rather than E4M3FN, so viewing NVFP4 scales as uint8 changes the MMA you're asking for.

Size each operand's scale tile from its own outer axis. Here `BLOCK_M` is one MMA group, `BLOCK_N` is the logical N tile (B scales aren't split in 2-CTA mode, below), and `BLOCK_K` is the logical, unpacked K step:

```python
REP_M: tl.constexpr = triton.cdiv(BLOCK_M, 128)
REP_N: tl.constexpr = triton.cdiv(BLOCK_N, 128)
REP_K: tl.constexpr = triton.cdiv(BLOCK_K, VEC_SIZE * 4)  # VEC_SIZE 32 mxfp8, 16 nvfp4
A_SCALE_BYTES: tl.constexpr = REP_M * REP_K * 2 * 256
B_SCALE_BYTES: tl.constexpr = REP_N * REP_K * 2 * 256
```

There's no shared `REP`, and `REP_K` is the K term itself. Don't define a second K term from `BLOCK_K` alone, because `cdiv(BLOCK_K, 128)` happens to match it for mxfp8 and undercounts NVFP4 by half. Use whole atoms for a pipelined step — `BLOCK_K` a multiple of `VEC_SIZE * 4` (128 for mxfp8, 64 for NVFP4), as production mxfp8 asserts with `BLOCK_SIZE_K % 128 == 0` — since the TMA scale offset advances `k * REP_K` and `cdiv` alone doesn't make a sub-atom K step addressable. The same caution applies on the outer axis: `cdiv` sizes a sub-128 tile as one atom, but neighbouring sub-128 tiles aren't independently addressable that way, so pad each such tile to its own 128-row atom, as the NVFP4 MoE and the small-N test do, or keep the outer tile at 128 or more. Attention maps the same atoms per MMA rather than reusing the GEMM names: in `third_party/tlx/ops/kernels/flash_attn_mxfp8/sm100.py`, `REP_HEAD` is the head-dim analogue of `REP_K` for Q/K, and the V scales swap the two axes.

## Stage The Scales And Fold Them Into The MMA

Allocate SMEM landing buffers `(1, REP_M, REP_K, 2, 256)` for A and `(1, REP_N, REP_K, 2, 256)` for B, each in `tlx.dtype_of(...)` of its own scale descriptor, and give the TMA descriptors the same block shapes. Load A scales at `[0, pid_m * REP_M, k * REP_K, 0, 0]` and B scales at `[0, pid_n * REP_N, k * REP_K, 0, 0]` (a batch index replaces the leading 0 when there is one), and arm the barrier with the data bytes plus `A_SCALE_BYTES + B_SCALE_BYTES`, remembering that packed NVFP4 data is `BLOCK_K // 2` bytes along K. `async_dot_scaled` accepts scales in SMEM or TMEM, so explicit TMEM staging isn't a required step: it's the mxfp8 pattern for kernels that want the scale columns placed deliberately, while the plain dense mxfp8 path and production NVFP4 pass the SMEM tiles directly. When you do stage mxfp8 scales explicitly, take the TMEM shapes from the reference kernel for your CTA mode rather than deriving row counts by eye — the production overlapped GEMM uses `(BLOCK_M, A_SCALE_BYTES // BLOCK_M)` and `(BLOCK_N_PER_CTA, B_SCALE_BYTES // BLOCK_N_PER_CTA)`, where `BLOCK_N_PER_CTA = BLOCK_N // NUM_CTAS` — and don't extrapolate either shape to a sub-128 NVFP4 tile. Then replace the dequant-then-plain-MMA sequence:

```python
# mxfp8 with explicit TMEM staging
A_FMT = tlx.get_fp8_format_name(tlx.dtype_of(a_desc))  # "e4m3" | "e5m2" only
B_FMT = tlx.get_fp8_format_name(tlx.dtype_of(b_desc))
tlx.tmem_copy(a_scale_smem[buf], a_scale_tmem[0])     # (smem_src, tmem_dst)
tlx.tmem_copy(b_scale_smem[buf], b_scale_tmem[0])
tlx.async_dot_scaled(a_tile[buf], b_tile[buf], acc,
                     a_scale_tmem[0], A_FMT, b_scale_tmem[0], B_FMT,
                     use_acc=(k > 0), mBarriers=[dot_bar])

# nvfp4: packed uint8 data, E4M3FN scales in SMEM, literal format strings
tlx.async_dot_scaled(a_packed[buf], b_packed[buf], acc,
                     a_scale_smem[buf], "e2m1", b_scale_smem[buf], "e2m1",
                     use_acc=(k > 0), mBarriers=[dot_bar])
```

Feed the encoded bytes directly — delete the bf16 dequant tile and its SMEM store. B data must be SMEM and already in MMA layout (`tlx.local_trans` it when it's stored `[N, K]`, or `[N, K // 2]` packed); A may be SMEM or TMEM. Derive FP8 format strings from the descriptor dtype, because `get_fp8_format_name` accepts only E4M3/E5M2 and raises on anything else; packed FP4 has no FP4 tensor dtype to derive from, so the literal `"e2m1"` that TLX and its tests use isn't a hard-coding mistake. TLX asserts `M == 128`, or `M == 64` with a matching 64-row accumulator under 2-CTA; outside that M64 case the operand K dimension is at least 16 and per-CTA N is a multiple of 8 in [8, 256]. The formulas above describe the standard M128 tile, so follow the reference kernel for M64 2-CTA scale groups rather than scaling them down by eye. For the 2-SM variant pass `two_ctas=True` (see `blackwell-2cta-gemm.md`): each CTA loads half of the B data but the full logical B scale tile, which is why `REP_N` comes from `BLOCK_N` and not `BLOCK_N_PER_CTA`. Explicitly staged scale buffers compete with the accumulator for TMEM columns — see `overlapping-tmem-accumulators.md` for column accounting, not repeated here.

## Avoid the Block-Scaled Failure Modes

- Manual dequant to bf16 kept alongside the scaled MMA: correct but pays for the wider operand and loses the scaled-MMA rate — delete it.
- `tmem_copy` args swapped, when staging explicitly: scales never reach TMEM — order is `(smem_src, tmem_dst)`.
- Raw scales reshaped to the 5D shape, NVFP4 scales viewed as uint8, or a format string mismatching the data: silent numeric corruption, or a different MMA scale kind altogether — use the canonical packing, preserve the scale dtype, and derive FP8 formats while spelling `"e2m1"` literally.
- One `REP` for both operands, B scales sized from `REP_M`, or `REP_K` taken as `cdiv(BLOCK_K, 128)` for NVFP4: the B tile under-allocates when `BLOCK_N` exceeds 128, or half the K scales never load — size A from `REP_M`, B from `REP_N`, and K from `VEC_SIZE`.
- `use_acc=True` on the first K-iter: accumulates uninitialized TMEM — gate on `k > 0`.

## Validate the Fold-In

Verify the packing against the canonical helper above for the exact shape, including ragged rows and a sub-128 N tile if the kernel has one (mechanism transcribed, not GPU-validated at authoring). The mxfp8 reference is `third_party/tlx/ops/kernels/mm_mxfp/sm100.py`; for NVFP4 it's `third_party/tlx/ops/kernels/moe_nvfp4/sm100.py` plus `test_async_dot_scaled_fp4` and its small-N companion in `python/test/unit/language/test_tlx_dot_sm100.py`. Check the scale kind in TTGIR or PTX as well as the numerics, because uint8 NVFP4 scales can select another kind, then check output at workload tolerance across tiles and padded K-tails, confirm the bf16 operand footprint is gone, and re-run NCU: the dequant ALU must vanish and tensor-pipe utilization must rise. Promotion requires a stable end-to-end win.
