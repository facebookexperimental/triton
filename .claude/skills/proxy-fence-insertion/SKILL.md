---
name: proxy-fence-insertion
description: >
  Use when working on fence-related compiler passes, TMA store lowering, proxy
  fence insertion, investigating missing or spurious fences, or debugging
  correctness issues in TLX kernels that use tlx.async_descriptor_store or MMA
  operations. Also use when writing or reviewing a warp-specialized TLX kernel
  in which one task reads a shared-memory slot with local_load and another task
  refills it with a TMA or bulk copy.
---

# Proxy Fence Insertion

Use when working on fence-related compiler passes, TMA store lowering, proxy
fence insertion, investigating missing or spurious fences, or debugging correctness
issue in TLX kernels that use tlx.async_descriptor_store or MMA operations.

---

## Why fences are needed

Hopper+ (sm90+) has separate **generic** and **async** memory proxies. Writes
through one proxy are not visible to reads through the other without an explicit
proxy fence (`fence.proxy.async.shared::cta`). For example, a register→SMEM
store (generic proxy) followed by a TMA store from SMEM (async proxy) requires
a fence between the two.

## TLX DSL API

Source: `third_party/tlx/language/tlx/mem_ops.py`

### `tlx.fence(scope)`

Unified fence entry point.

| `scope`          | PTX emitted                        | Use case |
|------------------|------------------------------------|----------|
| `"async_shared"` | `fence.proxy.async.shared::cta`    | Bridge generic↔async proxy (e.g. between `local_store` and TMA store) |
| `"gpu"`          | `fence.acq_rel.gpu`                | Device-scope ordering of global/shared memory |
| `"sys"`          | `fence.acq_rel.sys`                | System-scope ordering (visible to host CPU) |

### `tlx.fence_async_shared()`

Deprecated alias for `tlx.fence("async_shared")`.

### Canonical TMA store pattern

```python
tlx.local_store(smem, data)
tlx.fence("async_shared")           # proxy fence
tlx.async_descriptor_store(desc, smem)
tlx.async_descriptor_store_wait(0)
```

## Common proxy-crossing patterns

### 1. Register → SMEM → TMA store

`local_store` (generic proxy write) followed by `async_descriptor_store` (async
proxy read). The TMA hardware reads SMEM via the async proxy, so a fence is
needed after the generic-proxy store. This is handled by **TMALowering** and
covered by the canonical TMA store pattern above.

### 2. Register → SMEM → MMA (wgmma / tcgen5)

When MMA operands are populated by writing registers to SMEM (via `LocalAllocOp`
with a source or `LocalStoreOp`), the write goes through the generic proxy.
wgmma and tcgen5 MMA instructions read their SMEM operands through the async
proxy. A proxy fence is required between the register→SMEM copy and the MMA.
This is handled automatically by **FenceInsertionPass**.

In TLX kernels this shows up when, for example, scales or other data are
written to SMEM from registers and then consumed by a `wgmma` — the compiler
inserts the fence, but understanding the pattern helps when debugging
correctness issues where the fence might be missing.

## Compiler fence insertion

Three passes insert proxy fences at different stages of the compilation
pipeline. They are listed in the order they run.

### 1. FenceInsertionPass (optimization phase)

**File:** `lib/Dialect/TritonNvidiaGPU/Transforms/FenceInsertion.cpp`

Walks every `DotOpInterface` op (wgmma / tcgen5 MMA), TMA store and TMA
reduce. If a shared-memory operand traces back to a register→SMEM copy (generic
proxy write feeding an async proxy read), inserts a `FenceAsyncSharedOp` before
it. Can hoist the fence out of loops when safe.

It also walks every TMA load, TMA gather and bulk `async_load`. If the
destination's allocation is accessed through the generic proxy anywhere,
including in another `async_tasks` partition, and that access is not fenced
before it is published, it inserts a fence right before the copy, after the
wait that acquired the buffer. It is never hoisted. An existing fence between
the last wait and the copy is reused.

Both rules follow buffers through memdesc views, warp_specialize captures and
loop-carried values that stay in one allocation. Only runs on sm90+.

### 2. TMALowering (TTGIR → TTGIR rewrite)

**File:** `lib/Dialect/TritonNvidiaGPU/Transforms/TMALowering.cpp`

Rewrites high-level TMA store ops. Unconditionally inserts a
`FenceAsyncSharedOp` between the `LocalAllocOp` (register→SMEM) and the
lowered TMA store:

```
LocalAllocOp  →  FenceAsyncSharedOp  →  TMA store  →  TMAStoreWaitOp
```

### 3. ProxyFenceInsertionPass (post-allocation safety net)

**File:** `lib/Dialect/TritonNvidiaGPU/Transforms/ProxyFenceInsertion.cpp`

Runs **after** shared memory allocation. Uses alias analysis over allocated
buffers to find remaining generic↔async proxy conflicts not caught by earlier
passes. Conservatively inserts fences to avoid races. Only runs on sm90+
(`computeCapability >= 90`).

### Turning the passes off

Two launch options, both in `third_party/nvidia/backend/compiler.py`:
- `disable_nv_fence_insertion=True` (deprecated; it warns once per process) skips `FenceInsertion`. `ProxyFenceInsertion` still runs and fences hazards within one partition, so the kernel must fence every handoff between partitions, including the ones `FenceInsertion` would add before MMAs and TMA stores. Kernels in fbcode (the GEO kernel library, Ads KDA, the sm100 flash-attention backward) rely on this meaning.
- `disable_all_nv_fence_insertion=True` skips both `FenceInsertion` and `ProxyFenceInsertion`. The kernel then owns every generic/async shared-memory fence.

`TMALowering` (which lowers `tt.descriptor_store`, not TLX's `async_descriptor_store`) and the CLC lowering fences are not affected by either option.

## PTX lowering chain

```
FenceAsyncSharedOp (TritonNvidiaGPU dialect)
  → NVVM::FenceProxyOp (NVVM dialect)
    → fence.proxy.async.shared::cta  (PTX)
```

Lowering lives in
`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/BarrierOpToLLVM.cpp`
(`FenceAsyncSharedOpConversion`). The `bCluster` attribute selects
`shared::cluster` vs `shared::cta` scope.

## Which fences a TLX kernel must write

For each handoff on the same shared-memory bytes. This is the same table as `third_party/tlx/doc/tlx_barriers.md`, section "Proxy Fences Across Async Tasks".

| Handoff | Default | `disable_nv_fence_insertion=True` (deprecated) | `disable_all_nv_fence_insertion=True` |
|----|----|----|----|
| `local_store`, then an `async_dot`, TMA store or reduce reads it, same task | No (`FenceInsertion`, `ProxyFenceInsertion`) | No (`ProxyFenceInsertion`) | Yes |
| `local_store`, then an `async_dot`, TMA store or reduce reads it, another task | No (`FenceInsertion`) | Yes | Yes |
| `local_load`/`local_store`, then a TMA or bulk copy writes it, same task | No (`FenceInsertion`, `ProxyFenceInsertion`) | No (`ProxyFenceInsertion`) | Yes |
| `local_load`/`local_store`, then a TMA or bulk copy writes it, another task | No (`FenceInsertion`) | Yes | Yes |
| An async op, then a generic access after waiting for its completion (mbarrier, MMA commit, store wait) | No | No | No |

`FenceInsertion` gives up when it cannot find the allocation: a destination that comes out of an `scf.if`, a loop that carries different allocations, or a view of a remote CTA's buffer. Those handoffs need a hand-written fence.

A multicast TMA load also writes the other CTAs' copies of the slot, so the fence `FenceInsertion` puts before it is cluster-scoped (`fence.proxy.async.shared::cluster`), and only a cluster-scope fence between the last wait and the copy counts. A reader's CTA-scope fence before its release arrive still counts: it covers that CTA's own shared memory.

A hand-written cross-task fence goes either right before the reader's release arrive, or right after the refiller's empty-barrier wait. The compiler recognizes both and adds nothing. Prefer the task off the critical path. In the sm100 flash-attention backward, it cost 2% in the compute warps and nothing measurable in the load task.

A missing fence usually passes tests and compute-sanitizer. It shows up as occasional wrong results, more often with 2-slot rings. To verify, dump PTX (`TRITON_KERNEL_DUMP=1`) and check for `fence.proxy.async` between each generic access and the async access that follows.

## When a fence is NOT needed

- **Async→async** (same proxy domain) — no proxy crossing
- **Pre-Hopper** (< sm90) — no separate async proxy
- **Fence already present** between the conflicting ops (all three passes check
  for existing `FenceAsyncSharedOp`)
