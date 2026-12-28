# Blackwell Grouped GEMM

Use this guidance only for NVIDIA Blackwell (sm_100+) batches of N >= 2 independent GEMMs with distinct (M_i, N_i, K_i) at distinct device addresses, currently dispatched as one tcgen05 GEMM launch per group from a host loop.

## Gate on Launch-Dominated Batches

Apply only when ALL hold: sub-problems cannot merge into one contiguous batched tensor; the baseline is a host `for` loop with one launch per group; the MMA is (or will be) `tlx.async_dot` into a TMEM accumulator; and per-group launch latency (5–20 us) plus descriptor rebuild is a measurable wall-time fraction. Skip when one batched BATCH-strided kernel fits, when group_size == 1 (plain persistent GEMM), or when each group alone saturates the GPU.

No Triton-track skill covers grouped GEMM; `splitk_decomposition_strategy` and `streamk_decomposition_strategy` are alternative decompositions for different regimes (under-utilized outer grid; wave-quantized tail), not this topic. Reuse `persistent_kernel` / `host_orchestration_idioms` only for generic persistent-grid mechanics. In Triton DSL the same cursor walk applies with `tl.dot` replacing `tlx.async_dot`.

## Collapse the Host Loop to One Persistent Launch

Pack per-problem metadata into device tensors and launch once with `grid = (NUM_SM,)`, `NUM_SM` queried at runtime:

```python
d_a = torch.tensor(A_addrs, device=DEV)                    # int64 [N]; stays int64
d_sizes = torch.tensor(sizes, dtype=torch.int32, device=DEV)  # [N*3]
triton.set_allocator(alloc_fn)                             # TMA descriptors need it
grouped_kernel[(NUM_SM,)](d_a, d_b, d_c, d_sizes, d_lds, group_size, ...)
```

In-kernel cast every pointer load: `a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(dtype))`.

## Sweep Groups With One Reused TMEM Accumulator

Walk the linearized cross-problem tile space (`tile_idx = program_id(0)`, stride `tile_idx += NUM_SM` inside the per-group `while`, `last_problem_end += num_tiles` unconditionally). Allocate the `BLOCK_M x BLOCK_N` fp32 TMEM accumulator plus the SMEM ring and barriers ONCE above the `for g` loop; re-init per tile with `use_acc=False` on each tile's first K-iter, then `use_acc=True`. Build `a/b/c_desc` once per CTA-touch-of-group inside `if (tile_idx in group g)`, never per tile. Drain every tile with `barrier_wait(dot_bar)`, then `local_load` (TMEM→registers) and `c_desc.store` — there is no direct TMEM→GMEM. Declare `phase` once before `for g` and only `^= 1` per K-iter across tiles AND groups; resetting it per tile or group deadlocks the reused barriers.

## Extend to 2-CTA and CLC Without Re-deriving Them

For the 2-SM variant launch with `ctas_per_cga=(2, 1, 1)`, round each group's `num_m_tiles` up to even so no pair straddles two `pid_n`, halve B per CTA, and use `tcgen05_commit(..., two_ctas=True)` for the warp-spec hand-off — see `blackwell-2cta-gemm.md` for the rendezvous and invariants. Uneven per-group tile counts leave SMs idle at group tails under the static stride; when `total_tiles > NUM_SMS` route the sweep to dynamic work-stealing — see `persistent-clc-scheduling.md` for coordinates and overhead, not repeated here.

## Avoid the Grouped Failure Modes

- Missing per-tile `use_acc=False`: later tiles accumulate prior tiles' sums — gate on each tile's first K-iter.
- Allocations inside `for g` or the `while`: no amortization — hoist all above `for g`.
- Per-tile or unconditional descriptor build: wasted rebuilds or faults on untouched groups — gate on the touch predicate.
- `phase` reset per tile/group, or `tile_idx += NUM_SM` outside the `while`: deadlock or one-tile-per-group skip.
- int32 pointer arrays: >4 GB truncation (the cast itself belongs at the load site, above).
- 2-CTA without even `num_m_tiles` per group: wrong results at group boundaries.

## Validate the Sweep

Check every `C_i` against `torch.matmul(A_i, B_i)` at workload tolerance (`atol=1e-2, rtol=1e-2` for fp16 randn), including uneven and zero-size groups plus multi-wave and CUDA-graph replay. Confirm `group_size` launches collapsed to one and `do_bench` shows a win at the deployment batch; otherwise keep the host loop or escalate to CLC. Promotion requires a stable end-to-end win.
