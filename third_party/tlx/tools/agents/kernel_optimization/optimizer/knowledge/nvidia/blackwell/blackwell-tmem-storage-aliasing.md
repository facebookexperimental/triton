# Blackwell TMEM Storage Aliasing

Use this guidance only for NVIDIA Blackwell (sm_100+) TLX kernels that allocate two or more TMEM tensors whose live ranges are disjoint, with summed TMEM demand near or over the per-SM budget (128 lanes x 512 32-bit columns, ~256 KB soft ceiling). Complements `overlapping-tmem-accumulators.md`, which overlaps two slots of one logical accumulator; this doc overlays distinct logical tensors. Triton-DSL counterpart: `pointer_alignment_and_layout_idioms` section F covers register/SMEM buffer aliasing — the mechanism below is TLX-only (`reuse=` on TMEM `local_alloc`).

## Recognize TMEM Budget Pressure

Alias when TMEM, not SMEM, is the binding budget: codegen fails with a TMEM-exhaustion error (e.g. "640 vs 512" columns), or `NUM_TMEM_BUFFERS` / accumulator tile size cannot grow because TMEM is full. Skip when live ranges overlap (aliasing clobbers live data), when SMEM binds (use SMEM buffer-stage rotation), or on sm_90 and older (no TMEM).

## Overlay One Alloc On A Dead Donor

Pass the dead donor as `reuse=` when allocating the later tensor; footprint drops from sum to max:

```python
qk_tiles = tlx.local_alloc((BM, BN), tl.float32, NUM_BUF, tlx.storage_kind.tmem)
p_tiles  = tlx.local_alloc((BM, BN), p_dtype, NUM_BUF, tlx.storage_kind.tmem,
                           reuse=qk_tiles)  # p overlays the dead qk region
```

Contract: MMA writes donor -> consumer reads donor and writes alias -> next consumer reads alias -> next iteration overwrites donor. Enforce alias bytes <= donor bytes per slot (`prod(shape) * sizeof(dtype)`).

## Group Several Tensors With storage_alias_spec

When several TMEM tensors share one region (attention QK / P / alpha / l / m), declare one spec, pass it as `reuse=` to every member, then describe the layout:

```python
spec = tlx.storage_alias_spec(storage=tlx.storage_kind.tmem)
qk_tiles = tlx.local_alloc((BM_SPLIT, BN), tl.float32, G, tlx.storage_kind.tmem, reuse=spec)
p_tiles  = tlx.local_alloc((BM_SPLIT, BN // S), p_dtype, G * S, tlx.storage_kind.tmem, reuse=spec)
# ... alpha_tiles, l_tiles, m_tiles likewise
spec.set_buffer_overlap(tlx.reuse_group(
    qk_tiles,
    tlx.reuse_group(tlx.reuse_group(p_tiles, group_size=S),
                    alpha_tiles, l_tiles, m_tiles,
                    group_type=tlx.reuse_group_type.distinct),
    group_type=tlx.reuse_group_type.shared))
```

`shared` = members overlay the same columns (disjoint lifetimes); `distinct` = members occupy non-overlapping sub-ranges (simultaneously live). Swapping them over-allocates or corrupts. Keep the loop-carried output accumulator in its own region (no `reuse=`).

## Obey The Lifetime Contract

`reuse=`/`storage_alias_spec` work for both SMEM and TMEM (the storage kinds must match); this doc scopes itself to TMEM aliasing. Alias only within one slot's lifetime chain; never across pipelined slots whose lifetimes overlap. Keep separate producer/commit barriers for donor and alias. The compiler allocates the physical TMEM offsets for the alias; synchronization between donor and alias remains the kernel's responsibility through those barriers. Verify the donor's last read precedes the alias's first write in every slot and iteration — a late donor read (even a diagnostic `local_load`) returns alias bytes reinterpreted as the donor dtype.

## Avoid The Aliasing Failure Modes

- Donor read after alias write: garbage (bf16-as-fp32) — remove the late read or drop the alias.
- Aliased the live accumulator: output corrupted on first alias write — give it its own region.
- `group_type` swapped for co-live members: mutual clobbering — use `distinct`.
- Still TMEM-OOM after aliasing: a still-live tensor is un-aliasable — shrink tile or `NUM_TMEM_BUFFERS`.

## Validate The Alias

Confirm output bit-identical to the non-aliased baseline (aliasing is placement-only), the exhaustion error is gone, and freed columns buy more buffers or a larger tile.
