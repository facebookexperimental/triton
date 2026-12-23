# Blackwell 2-CTA GEMM

Use this guidance only for NVIDIA Blackwell (sm_100+) GEMM kernels whose tcgen05 MMA is operand-bandwidth or SMEM-capacity bound, where two CTAs paired on the same output tile sharing one B tile can be paired into a size-2 cluster.

## Gate the Conversion on Four Conditions

Apply only when ALL hold:

1. The MMA is `tlx.async_dot` into a TMEM accumulator, and raising `NUM_SMEM_BUFFERS` is blocked by B's footprint.
2. Two CTAs paired on the same output tile (same `pid_m`/`pid_n`) split B along N.
3. `num_pid_m` pads to a multiple of 2 and `GROUP_SIZE_M % 2 == 0`, so no pair straddles two `pid_n` values.
4. `BLOCK_M / NUM_MMA_GROUPS >= 64` (prefer 128; some toolchains reject exactly 64 under 2-CTA).

Skip when M cannot fill paired clusters, the MMA is compute-bound (2-CTA saves bandwidth and SMEM, not FLOPs), or the target is sm_90 or older (no MMA_2SM; Hopper uses TMA multicast / DSMEM sharing instead).

## Launch a Size-2 Cluster and Split B

Declare the cluster on the launch and halve B per CTA; A stays whole and the accumulator stays full `BLOCK_M x BLOCK_N` in TMEM:

```python
kernel[grid](..., num_stages=1, ctas_per_cga=(2, 1, 1))
cluster_cta_rank = tlx.cluster_cta_rank()  # 0 or 1
offs_bn = pid_n * BLOCK_N + (cluster_cta_rank % 2) * (BLOCK_N // 2)
desc_b = tl.make_tensor_descriptor(b_ptr, [K, N], [stride_bk, stride_bn],
                                   [BLOCK_K, BLOCK_N // 2])
b_smem = tlx.local_view(tlx.local_alloc((BLOCK_K, BLOCK_N // 2), b_dtype, 1), 0)
```

Pad the M grid (`num_pid_m = (num_pid_m + 1) // 2 * 2`) and prune autotune configs to `GROUP_SIZE_M % 2 == 0`.

## Rendezvous Before the Cluster MMA

The leader CTA (even rank) issues the MMA and must observe both B halves. Allocate a cluster barrier with `arrive_count=2`; both CTAs arrive (one local, one remote), only the leader waits:

```python
bar_cta = tlx.alloc_barriers(1, arrive_count=2)
bar_leader = tlx.local_view(bar_cta, 0)
tlx.barrier_arrive(bar_leader, 1, remote_cta_rank=cluster_cta_rank & ~1)
tlx.barrier_wait(bar_leader, phase=k % 2, pred=(cluster_cta_rank % 2 == 0))
tlx.async_dot(a_smem, b_smem, acc_tmem, use_acc=k > 0,
              mBarriers=[dot_bar], two_ctas=True, out_dtype=tl.float32)
```

In warp-specialized kernels the B-half load lives in the producer task and the rendezvous plus `two_ctas=True` MMA in the MMA task. The leader-only issue plus cross-CTA completion also shapes the epilogue handshake; see `overlapping-tmem-accumulators.md` for the 2CTA barrier-count consequences, not repeated here.

## Note the Triton-DSL Dialect Difference

No Triton-track skill covers this topic (it is tcgen05-native). In TLX split B and place the rendezvous by hand as above. (Only `tlx.async_dot` takes `two_ctas=True`; there is no verified plain-Triton `tl.dot` equivalent.)

## Avoid the 2-CTA Failure Modes

- `two_ctas=True` without `ctas_per_cga=(2, 1, 1)`: rank is always 0 and the MMA reads half of B — wrong result.
- B descriptor or SMEM left at full `BLOCK_N`: over-fetch or multicast-size mismatch — halve both.
- Missing `(rank % 2) * (BLOCK_N // 2)` in `offs_bn`: both CTAs load the same half — wrong result.
- `arrive_count=1`, or the wait unpredicated on both ranks: peer-B race (sporadic mismatch) or deadlock — arrive on both, wait on the leader only.
- Unpadded `num_pid_m` or odd `GROUP_SIZE_M`: straddling pairs read mismatched B at group boundaries.
- `BLOCK_M / NUM_MMA_GROUPS < 64`: invalid tensor-core M tile — retune to 128.

## Validate the Conversion

Check output against the 1-CTA baseline at workload tolerance (`atol=1e-1, rtol=1e-1` for fp16 randn GEMM), confirm per-CTA B SMEM bytes roughly halved (room for deeper `NUM_SMEM_BUFFERS`), and confirm B DRAM traffic falls. Promotion requires a stable end-to-end win: the per-K-iter rendezvous adds barrier traffic that can offset the saving when warp specialization already pipelines well.
