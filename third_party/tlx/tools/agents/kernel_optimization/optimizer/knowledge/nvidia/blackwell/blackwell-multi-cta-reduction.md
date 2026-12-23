# Blackwell Multi-CTA Cluster Reduction

Use this guidance only for NVIDIA Blackwell (sm_100+) kernels that reduce each row over a wide feature dimension `N` to a scalar-per-row (layernorm mean/variance, rmsnorm `sum(x^2)`, softmax denominator, L2-norm) where one CTA cannot stage the full row or the single-CTA reduction is the latency bottleneck.

## Gate On Wide N And Cluster Reuse

Apply only when ALL hold: the reduction axis is the feature dimension `N`; `N` exceeds one CTA's SMEM/register staging budget or one warp group serially reducing the row dominates latency; `N` splits into `K = num_reduction_ctas` contiguous slices with `K <= 8` (guideline — the portable cluster limit), typically `K = next_pow2(N / BLOCK_SIZE_N)`. Skip when `N` fits one CTA and the kernel is bandwidth-bound (a single-CTA-per-row kernel is simpler and at least as fast), on tiny grids with no per-row reuse (cluster launch is pure overhead — amortize with a persistent loop, see `persistent-clc-scheduling.md` for the CLC variant), or below sm_100 (no `tlx.async_remote_shmem_store`).

## Launch A Cluster And Split N

Declare the cluster on the autotune `Config` with `ctas_per_cga=(1, K, 1)` and put the CTA axis on grid axis 1. Derive each CTA's slice as `BLOCK_SIZE_N = next_pow2(N / K)` in an `early_config_prune` hook, and prune configs where `cdiv(N, BLOCK_SIZE_N) != K` (a tail CTA would have no work):

```python
triton.Config({"BLOCK_SIZE_M": m, "BLOCK_SIZE_N": bn, "num_reduction_ctas": ctas},
              num_warps=nw, ctas_per_cga=(1, ctas, 1))
def grid(meta):
    return (triton.cdiv(M, meta["BLOCK_SIZE_M"]), meta["num_reduction_ctas"])
```

## Allocate The Reduction Buffer And Barrier

Allocate one fp32 partial slot per reduction CTA indexed by writer rank, arm the barrier with the bytes this CTA *receives* (`K - 1` peers), then `cluster_barrier()` once so every buffer and barrier is live before any remote store lands:

```python
cta_rank = tlx.cluster_cta_rank()
bar = tlx.alloc_barriers(num_barriers=1)  # one completion barrier per reduction
phase = 0  # barrier phase counter, toggled per reduction round
redbuf = tlx.local_alloc((BLOCK_SIZE_M, 1), tl.float32, num_reduction_ctas)
tlx.barrier_expect_bytes(bar, BLOCK_SIZE_M * 4 * (num_reduction_ctas - 1))
tlx.cluster_barrier()
```

Use a separate `redbuf` + barrier per concurrent reduction (mean and variance must not share one: a fast peer's second-reduction store can land before you read the first partial).

## Scatter Partials Over DSMEM And Recombine

Reduce the local slice, store the partial into the writer-rank slot locally, push a copy into every peer's same-rank slot (~30-cycle DSMEM latency), wait, then sum all `K` slots in rank order (deterministic, branch-free). Divide by the full `N`, never the slice width:

```python
partial = tl.sum(x, axis=1, keep_dims=True)   # this CTA's slice only
tlx.local_store(tlx.local_view(redbuf, cta_rank), partial)
for i in tl.static_range(num_reduction_ctas):
    if cta_rank != i:
        tlx.async_remote_shmem_store(dst=tlx.local_view(redbuf, cta_rank), src=partial,
                                     remote_cta_rank=i, barrier=bar)
tlx.barrier_wait(bar, phase=phase)
total = sum(tlx.local_load(tlx.local_view(redbuf, i)) for i in tl.static_range(num_reduction_ctas))
mean = total / N
```

All `K` CTAs must reach the symmetric `barrier_wait`; gating it behind a rank predicate leaves peers reading stale SMEM. After the combine, every CTA finishes its own slice (normalize + affine + store) with no further cross-CTA traffic.

## Note The Triton-Track Difference

Triton-track cross-CTA reduction (`wave_count_gated_restructuring`, `atomic_add_membar_amortization`, `splitk_decomposition_strategy`) combines via DRAM atomics or multi-kernel tree-reduce, and `single_cta_collapse` moves the opposite direction (one CTA per unit to delete atomics). None uses DSMEM. On sm_100+, prefer `async_remote_shmem_store` over atomics when the row splits across one cluster; keep atomics only for combines that span clusters. This doc's sibling for broadcast operand reads (not reductions) is the TMA-multicast / `remote_view` idiom.

## Avoid The Cross-CTA Failure Modes

- Dividing by `BLOCK_SIZE_N` instead of `N`: output off by factor `K`.
- `barrier_expect_bytes` counting `K` or `1` instead of `K - 1`: `barrier_wait` hangs.
- Shared `redbuf` for mean and variance: sporadic run-to-run accuracy failures.
- Missing `cluster_barrier()` before remote stores: intermittent hang or corruption.
- `redbuf` in input dtype (fp16/bf16): precision drift — accumulate in fp32.
- `ctas_per_cga` left at `(1, 1, 1)`: rank always 0, peers never written.

## Validate The Reduction

Verify bit-close match to the single-CTA baseline (same math, different partition) across shapes including non-divisible `N` and tail-pruned configs, plus repeated launches. A hang points at the expect-bytes count or a missing `cluster_barrier`; a factor-`K` error points at the denominator.
