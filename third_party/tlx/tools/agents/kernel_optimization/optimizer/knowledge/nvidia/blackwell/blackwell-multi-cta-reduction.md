# Blackwell Multi-CTA Cluster Reduction

Use this guidance only for NVIDIA Blackwell (sm_100+) kernels that reduce each row over a wide feature dimension `N` to a scalar-per-row (layernorm mean/variance, rmsnorm `sum(x^2)`, softmax denominator, L2-norm) where one CTA cannot stage the full row or the single-CTA reduction is the latency bottleneck.

## Gate On Wide N And Cluster Reuse

Apply only when ALL hold: the reduction axis is the feature dimension `N`; `N` exceeds one CTA's SMEM/register staging budget or one warp group serially reducing the row dominates latency; `N` splits into `K = num_reduction_ctas` contiguous slices with `K <= 8` (guideline — the portable cluster limit), typically `K = next_pow2(N / BLOCK_SIZE_N)`. Skip when `N` fits one CTA and the kernel is bandwidth-bound (a single-CTA-per-row kernel is simpler and at least as fast), or below sm_100 (no `tlx.async_remote_shmem_store`). Tiny grids are the judgement call: cluster launch is pure overhead when each cluster does one row-block, so either skip the cluster or amortize the launch with a persistent loop over many row-blocks, using the reuse protocol below rather than a single-round setup copied into a loop (see `persistent-clc-scheduling.md` for the CLC variant). Either way the scheduler has to give the whole cluster the same row-block and the same exchange sequence — a static stride on grid axis 0, or CLC with `multi_ctas=True`. Per-CTA work stealing separates reduction partners no matter how the buffers are banked.

## Launch A Cluster And Split N

Declare the cluster on the autotune `Config` with `ctas_per_cga=(1, K, 1)` and put the CTA axis on grid axis 1. Derive each CTA's slice as `BLOCK_SIZE_N = next_pow2(N / K)` in an `early_config_prune` hook, and prune configs where `cdiv(N, BLOCK_SIZE_N) != K` (a tail CTA would have no work). A persistent kernel changes only axis 0 and adds the row-block loop; every rank in a cluster then walks the same row-blocks in the same order:

```python
triton.Config({"BLOCK_SIZE_M": m, "BLOCK_SIZE_N": bn, "num_reduction_ctas": ctas},
              num_warps=nw, ctas_per_cga=(1, ctas, 1))
def grid(meta):
    return (triton.cdiv(M, meta["BLOCK_SIZE_M"]), meta["num_reduction_ctas"])
# persistent: (min(n_row_blocks, max(1, NUM_SMS // ctas)), ctas), then
# for it in range(tl.program_id(0), n_row_blocks, tl.num_programs(0)):
```

## Allocate Two Reduction Banks And Their Barriers

Allocate the buffers and barriers at kernel entry, outside the persistent loop and before `tlx.async_tasks()` if the kernel is warp-specialized, but allocate two banks and don't arm anything yet. Each bank holds one fp32 partial slot per reduction CTA, indexed by writer rank, and exchanges alternate banks. `scope="cluster"` makes the compiler publish the barrier initialization and rendezvous the cluster at entry, which covers initialization only and doesn't make later reuse safe:

```python
cta_rank = tlx.cluster_cta_rank()
red_bars = tlx.alloc_barriers(num_barriers=2, arrive_count=1, scope="cluster")
redbuf = tlx.local_alloc((BLOCK_SIZE_M, 1), tl.float32, 2 * num_reduction_ctas)
xc = 0  # monotonic exchange counter, in the task that exchanges; never reset it in the loop
```

Count exchanges, not row-blocks. Mean and variance are consecutive exchanges, so they land in different banks without named buffers; if one exchange carries several partials under one barrier, give each partial its own slot within the bank and multiply the expect-bytes count accordingly. A single-round kernel is just the `xc == 0` case of the same protocol, which is why the setup shouldn't have a separate single-round form.

## Scatter Partials Over DSMEM And Recombine

Reduce the local slice, store the partial into the writer-rank slot locally, push a copy into every peer's same-rank slot (~30-cycle DSMEM latency), wait, then sum all `K` slots in rank order (deterministic, branch-free). Divide by the full `N`, never the slice width:

```python
# Inside the persistent loop, repeated for every exchange:
bank = xc % 2
tlx.barrier_expect_bytes(red_bars[bank], BLOCK_SIZE_M * 4 * (num_reduction_ctas - 1))
partial = tl.sum(x, axis=1, keep_dims=True)   # this CTA's slice only
tlx.local_store(redbuf[bank * num_reduction_ctas + cta_rank], partial)
for i in tl.static_range(num_reduction_ctas):
    if cta_rank != i:
        tlx.async_remote_shmem_store(dst=redbuf[bank * num_reduction_ctas + cta_rank],
                                     src=partial, remote_cta_rank=i, barrier=red_bars[bank])
tlx.barrier_wait(red_bars[bank], phase=(xc // 2) & 1)
xc += 1
total = sum(tlx.local_load(redbuf[bank * num_reduction_ctas + i])
            for i in tl.static_range(num_reduction_ctas))
mean = total / N
```

All `K` CTAs must reach the symmetric `barrier_wait`; gating it behind a rank predicate leaves peers reading stale SMEM. Two banks are enough for this all-to-all exchange, because every CTA reads exchange `e` before issuing `e + 1`: before a CTA can reuse a bank for `e + 2` it has waited for `e + 1`, which means every peer issued `e + 1` and therefore already read `e`. One bank has no such proof — a fast CTA's next remote store can overwrite a slot a slow peer hasn't read — so depth 1 needs a `cluster_barrier()` after the recombine and before the next store, or explicit acknowledgements from the readers. Prefer banks in a persistent or warp-specialized kernel, since a cluster barrier serializes the whole cluster and every participating thread and CTA has to execute the same sequence, so it doesn't belong in just the compute task. Arm the expect-bytes at the start of each exchange, before this CTA's own remote stores. A peer's completion may still land before the local arm, and the mbarrier transaction count handles that because the pending arrival keeps the phase open; no transaction count can protect a reused data slot, which is what the banks are for. The persistent LayerNorm tutorial spells the same idea with named buffers — `redbuf_mean`/`redbuf_var`, both barriers re-armed each iteration, `phase_red = it & 1` because each barrier is used once per iteration — so don't mix that phase with the exchange counter above. After the combine, every CTA finishes its own slice (normalize + affine + store) with no further cross-CTA traffic.

## Note The Triton-Track Difference

Triton-track cross-CTA reduction (`wave_count_gated_restructuring`, `atomic_add_membar_amortization`, `splitk_decomposition_strategy`) combines via DRAM atomics or multi-kernel tree-reduce, and `single_cta_collapse` moves the opposite direction (one CTA per unit to delete atomics). None uses DSMEM. On sm_100+, prefer `async_remote_shmem_store` over atomics when the row splits across one cluster; keep atomics only for combines that span clusters. This doc's sibling for broadcast operand reads (not reductions) is the TMA-multicast / `remote_view` idiom.

## Avoid The Cross-CTA Failure Modes

- Dividing by `BLOCK_SIZE_N` instead of `N`: output off by factor `K`.
- `barrier_expect_bytes` counting `K` or `1` instead of `K - 1`, or arming it once outside the persistent loop: `barrier_wait` hangs, or later phases complete without the bytes they were meant to track.
- One bank shared by consecutive exchanges — mean and variance, or successive row-blocks in a single-reduction loop — without a cluster rendezvous after the recombine: sporadic run-to-run wrong sums.
- Phase left at 0, or derived from the row-block while the barriers are banked by exchange: later waits pass immediately on a phase that already completed.
- Barriers allocated without cluster-scope initialization: a remote store can reach a barrier before its initialization is visible.
- `redbuf` in input dtype (fp16/bf16): precision drift — accumulate in fp32.
- `ctas_per_cga` left at `(1, 1, 1)`: rank always 0, peers never written.

## Validate The Reduction

Verify bit-close match to the single-CTA baseline (same math, different partition) across shapes including non-divisible `N` and tail-pruned configs, and crucially with many row-blocks per cluster and a single-reduction case such as rmsnorm: LayerNorm's two exchanges can mask a depth-1 reuse bug that rmsnorm exposes. Add repeated launches on top of that. A hang points at the expect-bytes count or the phase, wrong sums that appear only in the persistent loop point at bank reuse, and a factor-`K` error points at the denominator.
