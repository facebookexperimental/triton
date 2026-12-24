# Hopper Cluster Operand Sharing

Use this guidance only for NVIDIA Hopper (H100, sm_90+) kernels where multiple CTAs in the launch grid read bit-identical operand tiles. It replaces K independent TMA loads with one cross-CTA shared fetch, eliminating redundant DRAM traffic and dispatch+barrier round-trips.

## Detect Identical Operand Tiles

Trace operand `O`'s index arithmetic against `tl.program_id(...)`. Apply only when a group of `K <= 8` CTAs computes byte-identical addresses for `O`; carry `K` as the kernel constexpr `NUM_CTAS`, and form the cluster with `ctas_per_cga` as described below, never with the Config's `num_ctas`. Match on the address arithmetic, not the application:

- Floor-divide collapse: `op_idx = pid_axis // K` — K adjacent CTAs fold to one tile.
- Constant collapse: `op_idx` independent of `pid_axis` — cluster size is the axis extent, capped at 8.
- Modular collapse: `op_idx = pid_axis % M` with `M < grid_axis`.
- Cooperative pair: 2 CTAs own disjoint outputs but read the same tile — cluster size 2, split-multicast shape.

Reject when no redundancy exists, the kernel is compute-bound, `grid_axis % K != 0`, or the per-CTA working set exceeds the 232,448-byte per-CTA SMEM cap (see `hopper-machine-limits.md`). A cluster doesn't divide that cap, because cluster CTAs sit on different SMs; size resident-block counts from measured occupancy rather than naive division. For collapsed axes wider than 8, partition into multiple clusters of 8.

## Select The Sharing Primitive

- TMA multicast when the load is descriptor-shaped and multicast codegen is available — fastest, single-shot fan-out.
- No DSMEM data fallback in TLX: `tlx.remote_view` supports mbarriers only, not data buffers, so non-descriptor-shaped sharing must either be reshaped into a multicast load or fall back to per-CTA independent loads.
- Symmetric 2-CTA split-multicast when two CTAs each fetch a disjoint half of the same tile and both need the full tile; each half must be a useful TMA tile (≥ 64 elements along the split axis).

Multicast composes with split-multicast on a different operand.

## Build The Multicast Fan-Out

Form the cluster in the launcher with `ctas_per_cga`, which regroups existing grid CTAs while each CTA keeps its own program and `program_id`:

```python
triton.Config({"NUM_CTAS": K, ...}, num_warps=..., ctas_per_cga=(K, 1, 1))  # Config num_ctas stays 1
```

Put `K` in the tuple position of the collapsed grid dimension; the form above covers the usual 1D grid and an x-collapsed grid, and every grid dimension must divide evenly by its cluster dimension. Don't set the Config's `num_ctas=K`: that's Triton's other cluster model, where one program spans the CTAs, its tensors are distributed across them, and the launcher multiplies the grid, so it doesn't match a pattern proven from per-CTA `program_id` arithmetic. Beta rejects a config that requests both models. A `pre_hook`, when present, only sets descriptor `block_shape` values before the call; it doesn't group CTAs into a cluster. Allocate the shared buffer with `tlx.local_alloc`, arm and wait symmetrically, and gate only the load:

```python
cluster_rank = tlx.cluster_cta_rank()
tlx.barrier_expect_bytes(bar, payload_bytes)  # every receiver, local bytes
if cluster_rank == 0:
    tlx.async_descriptor_load(op_desc, op_buf, [off, ...], bar,
                              multicast_targets=[0, 1, ..., K - 1])
tlx.barrier_wait(bar, phase)  # ALL K CTAs wait — never gate this
```

Multicast completes `payload_bytes` on each receiver's own local barrier, so every CTA expects that payload exactly once and only rank 0 issues the descriptor load. `multicast_targets` lists the receiver ranks, while per-CTA distinct operands stay non-multicast. In a reused ring, the empty or rendezvous protocol must also prove every receiver has drained the previous phase before rank 0 reissues into the slot; rank 0's local empty says nothing about a peer that may still be reading.

## When Multicast Is Unavailable

There is no TLX DSMEM data path to fall back to: `tlx.remote_view` asserts on anything but an mbarrier, so peers cannot read rank-0's SMEM data buffer through it. Either reshape the load into a descriptor-shaped multicast (above), use the split-multicast below when two CTAs can each fetch half, or keep per-CTA independent loads and drop the sharing for that operand.

## Build The Symmetric Split-Multicast

Each CTA owns half the tile along the split axis; multicast replicates both halves into both CTAs' SMEM, halving per-cluster DRAM traffic at unchanged per-CTA footprint. The launcher uses the same cluster model as the fan-out above — `ctas_per_cga=(NUM_CTAS, 1, 1)` with `NUM_CTAS` as a kernel constexpr and the Config's `num_ctas` left at 1 — and its `pre_hook` must set the descriptor `block_shape` to the per-CTA half-tile shape (e.g. `[D0, D1 // NUM_CTAS]`), never the full tile:

```python
cta_bars = tlx.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=2)  # REQUIRED
cta_id, cta_bar = tlx.cluster_cta_rank(), tlx.local_view(cta_bars, buf)
tlx.barrier_expect_bytes(full_op, payload_bytes)  # both halves land locally
tlx.barrier_arrive(cta_bar, 1)                              # local arrive
tlx.barrier_arrive(cta_bar, 1, remote_cta_rank=cta_id ^ 1)  # remote arrive
tlx.barrier_wait(cta_bar, p)
half = tlx.local_slice(data_op, [cta_id * HALF_OFF, ...], [HALF_M, HALF_N])
tlx.async_descriptor_load(op_desc, half, [off + cta_id * HALF_STRIDE, ...], full_op,
                          multicast_targets=[cta_id, cta_id ^ 1])  # symmetric
```

The rendezvous barrier is mandatory — without it, peer multicast writes race local consumer reads. Keep the TMA-completion barrier `arrive_count` at 1 and the `NUM_CTAS == 2` branch `tl.constexpr`-driven. The load slots into the producer task body (see `hopper-warp-spec-producer-consumer.md`).

## Avoid The Sharing Failure Modes

- Fan-out load ungated: every CTA multicasts the same tile — DRAM traffic unchanged, barrier double-count corruption. Gate that load on `cluster_rank == 0` (split-multicast is the exception, since each CTA owns a different half), but never gate the expect or the wait.
- `barrier_expect_bytes(bar, payload * K)`, or the expect gated behind rank 0: each local barrier receives only `payload`, so the multiplied count hangs and unarmed peers have nothing sound to wait on. Every receiver expects `payload` once, before the issue gate.
- `barrier_wait` gated behind rank 0: non-issuing CTAs read stale SMEM. The wait is always symmetric.
- Split-multicast `arrive_count=1`: wait falls through before the peer arrives — sporadic wrong results. Declare 2 with local + remote arrives.
- Asymmetric `multicast_targets=[cta_id]`: half the tile never lands. Always name self + peer.
- Descriptor `block_shape` left at full tile: TMA over-fetch per CTA. Set the half-tile shape in the `pre_hook`.
- No cluster requested at all: the kernel runs without a cluster, rank is always 0, and every CTA passes the rank-0 gate.
- Config `num_ctas=K` instead of `ctas_per_cga`: the wrong cluster model — one distributed program over a multiplied grid, not independent CTAs sharing an operand. Requesting both models makes the compiler reject the config, so keep `K` in the `NUM_CTAS` constexpr and leave `num_ctas` at 1.
- Using `remote_view` on a data buffer: it is mbarrier-only and asserts — share data via multicast or not at all.

## Validate The Sharing

Verify bit-identical output (transport-only change), then confirm DRAM read bytes on the shared operand drop ~K× (multicast) or ~2× (split) via NCU `dram__bytes_read.sum`, with barrier+dispatch stall mass down on that path. Promotion requires a stable end-to-end win.
