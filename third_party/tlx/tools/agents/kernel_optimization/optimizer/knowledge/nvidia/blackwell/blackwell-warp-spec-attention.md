# Blackwell Warp-Spec Attention

Use this guidance only for NVIDIA Blackwell (sm_100+) flash-attention forward kernels (`Q@Kᵀ` -> online softmax -> `P@V`) where the QK/PV matmuls issue as async tcgen05 MMAs into TMEM and overlap softmax/correction in separate warp partitions. For the Hopper register-accumulator analog see `hopper-warp-spec-producer-consumer.md`; for persistent tile scheduling see `persistent-clc-scheduling.md`. Triton-DSL alternative: `triton_dsl_warp_spec_adoption` (compiler-managed `tl.range(warp_specialize=True)`) — mutually exclusive with this hand-rolled TLX construction.

## Lay Out The Four Partitions

Allocate all `local_alloc` / `alloc_barriers` / constexprs at kernel scope before `tlx.async_tasks()`; every tensor op goes inside the owning task. Partition map:

```
load (num_warps=1, num_regs=24)                     TMA: Q once per tile, K/V streamed into SMEM ring
mma (num_warps=1, num_regs=24)                      async_dot(Q,Kᵀ)->qk TMEM ; async_dot(P,V)->acc TMEM
softmax (num_warps=4, num_regs=152, replicate=N)    qk(TMEM)->regs; m/l/alpha/p; p,alpha->TMEM
correction+epilogue ("default", num_regs=EPI_REGS)  acc *= alpha (TMEM); final acc/=l; TMA store O
```

Data crosses partitions only through SMEM/TMEM buffers plus mbarriers — never registers. Register budgets mirror workload: softmax is SFU-heavy (152), MMA/load are issue-only (24), and non-default tasks are all-or-none, so the load task's 24 isn't optional. Compute `EPI_REGS` from the usable register pool after charging the expanded softmax replicas and the worker warpgroups, capped at 256 and a multiple of 8; omit the default's `num_regs=` only on a TLX that doesn't support a default-task budget, which you establish by probing whether the request reaches TTGIR as `defaultRequestedRegisters` rather than by reading the version string.

## Drive Counters Monotonically

Derive every `(buf, phase)` from `get_bufidx_phase(accum_cnt, NUM_BUFFERS)` (`buf = cnt % N`, `phase = (cnt // N) & 1`). Initialize counters once before the K loop, never reset; KV advances by 2 per block (one K + one V slot), QK by 1. Pre-compute `barrier_expect_bytes` sizes as `tl.constexpr` (bytes = numel x element size, e.g. `BLOCK_N * HEAD_DIM * 2` for fp16).

## Issue The Two tcgen05 MMAs

`tlx.async_dot` returns void — the result lands in the TMEM accumulator and completion signals via `mBarriers=[...]`; read back with `tlx.local_load`. B must be SMEM (transpose K with metadata-only `tlx.local_trans`); A may be SMEM or TMEM. Use `use_acc=False` for fresh QK each block and the first PV block, `use_acc=(i > 0)` after. The correction partition's `acc *= alpha` must run before that block's accumulating PV dot — enforced by `acc_fulls`/`acc_empties`. When `NUM_MMA_GROUPS > 1`, only the last group's dot arrives on `kv_empties`.

## Compute Softmax In The exp2 Domain

Work entirely in exp2/log2: `qk_scale = sm_scale * 1.44269504`; never mix natural-base `exp`/`log` (Triton-track `log2_domain_softmax` folds the `1/ln2` FFMA into the upstream scale for free). Subtract the running max before `exp2`, rebase BOTH `l_i` and `acc` by `alpha = exp2(m_old - m_new)`, broadcast row scalars with `[:, None]`. Initialize `l_i = zeros + 1.0` (not `+ 0.0`) so fully-masked rows divide safely, and emit the constexpr-gated LSE sidecar `M_i = m_i + log2(l_i)` only when a downstream consumer needs it (Triton-track `online_softmax_epilogue_safety`).

## Avoid The Attention Failure Modes

- Expecting a return value from `async_dot`: Hopper-ism — result is in TMEM, completion on the mbarrier.
- Late `acc *= alpha`: accumulating PV dot reads the un-rebased accumulator — gate on `acc_fulls`.
- Counter reset per tile: barrier phase mismatch, deadlock from tile 2 on.
- TMEM footprint over budget: alias short-lived TMEM (`p`/`alpha`/`l`/`m` reuse `qk`) — see `blackwell-tmem-storage-aliasing.md`.

## Validate The Kernel

Check QK fresh each block, PV accumulation from block 1, all-exp2 math, constexpr barrier sizes, and TMEM/SMEM budgets (SMEM ring under the 227 KB opt-in cap). Verify correctness at standard dtype tolerance across shapes and repeated launches; promotion needs the MMA pipe saturated while softmax of the previous tile overlaps.
