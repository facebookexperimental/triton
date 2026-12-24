# Blackwell Tensor Memory Layout

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX kernels that allocate a new tensor (`tlx.local_alloc(..., tlx.storage_kind.tmem)` for TMEM) or pass a tensor between TLX ops. TLX rejects wrong-space operands at compile time, so identify every operand's storage class before invoking any op.

## Identify The Storage Class First

```python
REGISTER: tl.tensor[op_result]                                  # tl.zeros, tl.load, arithmetic
SMEM:     tlx.buffered_tensor[storage=tlx.storage_kind.smem]   # TMA-capable
TMEM:     tlx.buffered_tensor[storage=tlx.storage_kind.tmem]   # Blackwell only

isinstance(x, tlx.buffered_tensor) -> check x.type.storage (SMEM|TMEM)
isinstance(x, tl.tensor) -> REGISTER
isinstance(x.type.layout, tlx.nv_mma_shared_layout_encoding) -> SMEM feeding MMA
isinstance(x.type.layout, tlx.tensor_memory_layout_encoding) -> TMEM
```

Suffix every tensor variable with its location (`_rmem`, `_smem`, `_tmem`) and check call-site arguments against the callee's required space before launching.

## Allocate Each Space Explicitly

```python
tlx.local_alloc(shape, dtype, num)                           # SMEM
tlx.local_alloc(shape, dtype, num, tlx.storage_kind.smem)   # SMEM
tlx.local_alloc(shape, dtype, num, tlx.storage_kind.tmem)   # TMEM (Blackwell only)
```

`tl.zeros`, `tl.load`, and arithmetic ops produce REGISTER tensors only. Allocate SMEM for every TMA operand and TMEM for every tcgen05 accumulator; never rely on an implicit space.

## Route Loads Through The Legal Path

```
GMEM --async_descriptor_load--> SMEM     (TMA descriptor + barrier)
GMEM --async_load--------------> SMEM     (pointer + mask)
GMEM --tl.load-----------------> REGISTER (pointer + mask)
SMEM --local_load--------------> REGISTER
TMEM --local_load--------------> REGISTER
```

Feed tensor-core operands from SMEM directly. Staging a TMA-loaded SMEM tile through registers into `async_dot` is a compile error on Blackwell (register operands are rejected), because the TMA swizzle differs from the plain layout.

## Feed tcgen05 With SMEM B And A TMEM Accumulator

```python
tlx.async_dot(A_smem_or_tmem, B_smem, acc_tmem, use_acc) -> void  # result lands in acc
```

Rules: `A` is SMEM (`nv_mma_shared`) or TMEM; `B` is SMEM (`nv_mma_shared`), mandatory; `acc` is TMEM. (The implementation distinguishes A and acc by column stride, not by an `unpacked` flag.) `use_acc` selects `D=A@B+D` vs `D=A@B`. `B` in REGISTER or TMEM is a compile error. When the accumulator footprint itself is TMEM-capped, route reuse strategy to `overlapping-tmem-accumulators.md` instead of shrinking the tile here.

## Store From The Matching Source Space

```python
tl.store(gmem_ptr, val_rmem, mask)              # REGISTER -> GMEM
desc.store(offsets, val_rmem)                   # REGISTER -> GMEM
tlx.local_store(dst_smem_or_tmem, src_rmem)     # REGISTER -> SMEM|TMEM
tlx.async_descriptor_store(desc, src_smem, off) # SMEM -> GMEM (TMA)
```

Multi-hop conversions (no direct path exists): `TMEM -> REGISTER -> SMEM`, `TMEM -> REGISTER -> GMEM`, `REGISTER -> SMEM -> GMEM` (via TMA). Direct `TMEM->SMEM` and direct `TMEM->GMEM` are NOT supported; `SMEM->TMEM` is direct via `tlx.tmem_copy`.

## Slice And Transpose Without Changing Storage

```python
tlx.local_view(buffers, idx)                        # subview, same storage
tlx.subslice(buffer_tmem, offset, size)             # TMEM-only slice
tlx.local_trans(input_smem_or_tmem, dims)           # transpose, same storage
tlx.local_reinterpret(src_smem_or_tmem, dtype, shape)  # reinterpret, layout preserved
```

Views never cross storage classes. Budget SMEM against `blackwell-machine-limits.md` before widening any view.

## Avoid The Memory-Space Failure Modes

- `tl.store` on an SMEM view, `local_store` on a GMEM pointer, or `async_descriptor_store` on a REGISTER source: each raises at compile time — match the op to the destination/source space.
- `async_dot` with `B` in REGISTER or TMEM: compile error; re-stage `B` into SMEM.
- Missing `_smem`/`_tmem` suffixes: wrong-space operands slip through review into compile failures — suffix every tensor.
- Dialect trap (Triton DSL vs TLX): plain Triton `tl.dot` returns a REGISTER accumulator, while TLX `async_dot` returns void into a TMEM `acc`. No Triton-track skill covers explicit storage classes (the registry's `pointer_alignment_and_layout_idioms` and `epilogue_store_idioms` assume register-resident dots); port their masking/dtype guidance, not their accumulator shape.

## Validate The Layout

For every new allocation or space-crossing op, retain evidence that each operand's space matches its consumer: the typed space annotation per tensor, a compile pass with no wrong-space error, and correctness across boundary tiles. A clean compile is necessary but not sufficient; promotion still requires a measured win with passing correctness.
