# Barrier Support in TLX

## Introduction

### Barriers

Barriers are primitives that allow synchronization between the warps of
a kernel. There are full synchronous barriers like `__syncthreads()`,
which require a warp to wait at the barrier until all other warps have
also reached the barrier. This blocking behavior makes them less
efficient for implementing patterns like warp-specialized
producer-consumer, where *producer* warps can fill *buffer0*, notify
*consumers* waiting for *buffer0*, then go on to fill *buffer1* without
waiting for consumers to finish consuming *buffer0*.

### Asynchronous Barriers

Asynchronous barriers allow semaphore-like *Arrive()* and *Wait()* based
coordination between warps. Asynchronous barriers also provide the
ability to perform synchronization only between a subset of the warps
(*participating warps*). A warp that does an Arrive() on a barrier does
not have to wait for other participating warps. The non-participating
warps can execute independent of the participating warps. The
participating warps use hardware barrier instructions, over unique
pre-allocated hardware barrier objects or shared-memory (*shmem*)
allocated barrier objects, to achieve fine-grained synchronization. On
certain NVIDIA platforms, asynchronous barriers can also be used to
track the completion of asynchronous transactions, like TMA loads.

**Note:** In the remainder of this doc we will refer to asynchronous
barriers as just barriers.

**Note:** AMD hardware does not support asynchronous barriers, but most
of the TLX barrier operations are implemented in software using
shared-memory variables.

<p align="center">
  <img src="/third_party/tlx/media/image2.PNG"
  style="width:6.5in;height:4.45833in" />

  Figure 1. Producer Consumer example with Synchronous vs Asynchronous
  barriers. Producer wave0/wave1 load the first/second half of bufferA and
  bufferB. Consumer waves use the full buffers. For each wave, the first
  instruction is assumed to start at the same time, across both scenarios.
</p>

### Barrier Operations

Barrier operations can be classified into three categories: a)
*Alloc/Init*, b) *Arrive*, and c) *Wait*.

*Alloc/Init*

- Allocate barrier objects in shmem.

- Initialize barriers with the count of threads that are expected to
  perform an Arrive operation on the barrier.

- **Note:** These allocation and initialization steps are not required
  for hardware pre-allocated barriers.

- Barriers can also be used to track completion of asynchronous memory
  transactions (like TMA) and can be initialized with an *expected
  transaction count*, like bytes transferred in a TMA.

*Arrive*

- A warp performs an Arrive on a barrier to indicate completion of some
  work.

- Arrive is non-blocking and the warp can proceed as soon as it performs
  an Arrive.

- Once the expected number of threads perform an Arrive on the barrier,
  warps waiting on the barrier become unblocked.

- In cases where a barrier is used to track one or more transactions,
  the Arrive happens implicitly when the transaction is completed. Some
  examples include:

  - A TMA op will arrive on a barrier when it has transferred an expected
    amount of bytes

  - A Blackwell tcgen05 commit op will have a barrier to track all prior
    async tcgen05 ops initiated by the calling thread. When those ops
    are done, they will arrive on the barrier.

*Wait*

- A warp performing a Wait is blocked at a barrier until the specified
  number of arriving warps reach the barrier or until the expected
  transaction count is reached.

- A warp that performs a Wait on a barrier executes independent of other
  warps waiting at the barrier and such warps can enter and exit the
  Wait at different times.

## TLX Barriers

TLX provides three categories of barriers: a) named barriers, b) memory
barriers, and c) workgroup barriers (AMD).

### Named Barriers

- **Note:** Named barriers are only supported on NVIDIA.

- Named barriers are hardware pre-allocated barrier objects that are
  referenced by a number (name of the barrier). The supported range for
  this number is 0-15 per CTA.

- Named barriers do not have to be allocated or initialized.

- Wait and Arrive are called with the total number of threads required
  to flip the barrier phase. This includes threads that execute Wait
  and threads that execute Arrive: *num_waiting_threads +
  num_arriving_threads*. Wait and Arrive calls for the same barrier
  phase must use the same thread count.

- All threads in the warp participate in the arrive operation, so the
  thread count should be *number of warps \* threads per warp*.

- Suitable for achieving execution patterns like PingPong where a
  mutually exclusive execution order is desired.

#### APIs

- ***tlx.named_barrier_wait(bar_id, num_threads)***
  Wait until *num_threads* total threads have reached the phase of the
  *bar_id* named barrier. The waiting threads contribute to this total,
  so *num_threads* is the number of waiting threads plus the number of
  arriving threads. It must match the count passed to Arrive and be a
  multiple of warp size, i.e., a multiple of 32.

- ***tlx.named_barrier_arrive(bar_id, num_threads)***
  Signal arrival at the *bar_id* named barrier. *num_threads* is the
  total number of threads required to flip the barrier phase, including
  both waiting and arriving threads. It must match the count passed to
  Wait and be a multiple of warp size, i.e., a multiple of 32.

| TLX | MLIR | PTX |
|----|----|----|
| tlx.named_barrier_wait | ttng::wait_barrier_named | [<u>bar.sync</u>](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar) |
| tlx.named_barrier_arrive | ttng::arrive_barrier_named | [<u>bar.arrive</u>](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar) |

#### Code generation: `.aligned` selection

`bar.sync`/`bar.arrive` are the `.aligned` spellings of
`barrier.sync`/`barrier.arrive`. Per NVIDIA, `.aligned` only requires
warp-level alignment: all threads in a warp must execute the same barrier
instruction (same barrier ID and participant count). A branch condition may
itself be data-dependent so long as it is warp-uniform (e.g. an iteration
count). Divergence across warps is legal -- e.g. different warp-specialize
partitions executing the `sync` and `arrive` halves of a ping-pong phase, or
branches on warp IDs.

The backend emits `.aligned` only when it can prove this property: the
barrier must execute in a warp-uniform control context (no reaching branches
on thread/lane IDs or on data-dependent values that can vary by thread
within a warp) with warp-uniform barrier-ID and count operands. Straight-line code, warp-specialize partitions, and
branches on constants, program IDs, or warp IDs all qualify. When uniformity
cannot be proven, the backend falls back to the non-aligned
`barrier.sync`/`barrier.arrive` forms, which carry no uniformity requirement.

#### Example (PingPong Schedule)

PingPong scheduling creates mutually exclusive ‘Ping’ and ‘Pong’
execution patterns between warps in order to reduce contention on shared
hardware resources. To achieve this pattern, code is clustered into Ping
and Pong clusters, barriers are placed around these clusters, and then a
subset of the waves are held back from execution behind a conditional
barrier. The following code snippet, taken from the
[<u>ws-pipelined-pingpong-flash-attention-fwd
kernel</u>](https://www.internalfb.com/code/fbsource/third-party/triton/beta/triton/third_party/tlx/tutorials/test_flash-attention-WS-pipelined-pingpong-hopper.py?lines=38)
illustrates this idea.

```python
if cid == 0:
  # Consumer 0 waits for Consumer 1 to reach synchronization point at barrier 9.
  tlx.named_barrier_wait(9, 256)
else:
  # Consumer 1 signals its arrival at barrier 9.
  tlx.named_barrier_arrive(9, 256)
  # Then waits at barrier 10 until Consumer 0 finishes issuing its async_dot.
  tlx.named_barrier_wait(10, 256)
  qk = tlx.async_dot(q_tile, k_tile)
if cid == 0:
  # After issuing async_dot, Consumer 0 signals barrier 10 to unblock Consumer 1.
  tlx.named_barrier_arrive(10, 256)
  # Wait for the MMA op to complete.
  qk = tlx.async_dot_wait(0, qk)
```

The PingPong schedule is achieved using *named barriers* 9 and 10.

This pattern prevents *cid=0* and *cid=1* from executing the
*tlx.async_dot* at the same time and contending on the Tensor Core
units. In this kernel, there are 2 consumer warp-groups, with 4 warps
each, with 32 threads per warp, so the arrive/wait count is set to
2\*4\*32 = 256.

### Memory Barriers

- The kernel has to allocate the *shmem* barrier object and initialize
  it with an integer *expected* *count* value.

- The barrier object implicitly tracks the *phase* of the barrier.
  Phase is a 0-initialized boolean value that is toggled every time the
  following conditions are met:

  - The expected count of threads have arrived at the barrier and

  - The expected transaction count is reached

- A phase flip is an indication to the waiting warps that the
  arriving warps have completed the work that the waiting warps are
  blocked on.

- CUDA [<u>documentation on
  phase</u>](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion)

- Waiting warps have to maintain the barrier’s phase in a local
  variable and pass it to the Wait call. The Wait will block until the
  passed-in phase is not equal to the barrier’s phase, i.e., until a
  barrier phase flip has occurred.

- Pseudocode for *arrive*

```python
arrive(Barrier barrier, int arrive_count = 1):
  barrier.count -= arrive_count # atomic decrement
  if barrier.count == 0:
    barrier.phase ^= 1
    barrier.count = barrier.expected_count
```

- Pseudocode for *wait*

```python
wait(Barrier barrier, bool local_phase):
  while local_phase == barrier.phase:
    pass

```

- Pseudocode for *Producer Consumer* with Memory Barriers

```python
# Producer Consumer
# Barrier init will set barrier phase to 0
barrierFull = Barrier(expected_count = num_producer_threads)
barrierEmpty = Barrier(expected_count = num_consumer_threads)
# The following local phase initialization will ensure that the first
# bufferEmpty.wait() in the producer will be a noop. This will
# ensure that the producer is ahead of the consumer by one phase
buffer_empty_phase = 1
buffer_full_phase = 0
while !done:
  if is_producer_thread():
    # first producer wait will be a noop
    bufferEmpty.wait(buffer_empty_phase)
    buffer_empty_phase ^= 1
    do_load(mem_buffer)
    bufferFull.arrive()
```

#### Barrier APIs

- ***tlx.alloc_barrier(num_barriers, arrive_count=1)***
  Allocates a buffer in shared memory for *num_barriers* barrier objects
  and initializes them with *arrive_count*. *arrive_count* should be
  initialized based on the context in which this barrier is executed.

| Context of arrive | arrive_count | Notes |
|:---|:---|:---|
| Implicit arrive of an *tlx.barrier_expect_bytes* | 1 | Only one thread modifies the barrier arrival count after completion of a transaction |
| *tlx.barrier_arrive* on NV within a *tlx.async_task* region | Number of warp groups | Only one thread per MMA group modifies the barrier arrival count on arrive |
| *tlx.barrier_arrive* on NV outside a *tlx.async_task* region | 1 | Only tid == 0 modifies the barrier arrival count on arrive |
| *tlx.barrier_arrive(..., per_warp=True)* on NV | Warps of the arriving task | One lane of each warp arrives after a warp-local sync |
| *tlx.barrier_arrive* on AMD | num_warps that execute *tlx.barrier_arrive* | One thread per wave(warp) increments the barrier count |

- ***tlx.barrier_expect_bytes(bar, bytes)***
  Specifies that *bytes* amount of data is expected to be copied before
  a *barrier_wait* on *bar* can be unblocked. An implicit arrive will
  happen on *bar* when the corresponding transaction completes reading
  *bytes* amount of data.

- ***tlx.barrier_wait(bar, phase)***
  Wait until the *bar*’s phase has moved ahead of the *phase* argument.

  On Blackwell (compute capability 100 or newer), waits inside
  `tlx.async_tasks(mbarrier_try_wait_suspend_ns=N)` use the four-operand
  `mbarrier.try_wait.parity` form. The suspend hint lets ptxas emit
  `NANOSLEEP.SYNCS`, allowing a waiting warp to yield instead of busy-spinning.

  `None` leaves the policy unspecified and does not participate when a kernel
  contains multiple `async_tasks` regions. An explicit `0` disables the fused
  suspend hint. Positive values are combined module-wide by selecting the
  minimum explicit value. If no region specifies a value, waits use the default
  busy-spin lowering.

- ***tlx.barrier_arrive(bar, arrive_count=1)***
  Performs an arrive operation on *bar*, by decrementing *arrive_count*
  from the *bar*’s arrival count. The phase of *bar* is flipped if
  bar’s arrival count becomes 0. **Note:** It is recommended to use the
  barrier_arrive() with *arrive_count=1*. The *arrive_count* of
  *tlx.alloc_barrier* can be set to achieve the desired phase change
  behavior.

  By default (NVIDIA) the arrive is task-collective: one thread of the
  calling task arrives, and the compiler orders every earlier shared- and
  tensor-memory access of the task's threads before it, inserting a
  task-wide barrier and `tcgen05.wait` where needed. A task that reads a
  TMEM or SMEM buffer and then releases it with *barrier_arrive* needs no
  barrier of its own. Global-memory writes are not ordered for other CTAs;
  use a GPU-scope fence or release atomic for those.

  With *per_warp=True* (NVIDIA), each warp of the arriving task
  synchronizes its own lanes and one of its lanes arrives with
  *arrive_count*, instead of the whole task synchronizing before one
  thread arrives, as FA4 does. The barrier then counts *arrive_count*
  for each warp of the task, and per-warp and leader arrives can share a
  barrier. Not supported on warp barriers or with *cta_mask*.

  The three arrival styles:

  | Style | Allocate | Arrive | Barrier counts per arrive |
  |:---|:---|:---|:---|
  | Leader | `tlx.alloc_barriers(n, arrive_count=N)` | `tlx.barrier_arrive(bar, c)` | c; the task synchronizes, then one thread arrives |
  | Per warp | `tlx.alloc_barriers(n, arrive_count=N)` | `tlx.barrier_arrive(bar, c, per_warp=True)` | c * task warps; each warp synchronizes, then one lane arrives |
  | Per thread | `tlx.alloc_warp_barrier(n, num_warps=W, num_arrivals=A)` | `tlx.barrier_arrive(bar, c)` | c * task threads; every thread arrives, the barrier counts W * 32 * A |

  For leader and per-warp arrives, N is the sum over a phase of what each
  arrive counts, times the number of CTAs for a barrier signalled from
  every CTA of a cluster. A barrier released by a 4-warp task per warp and
  by a leader arrive in each of two CTAs is allocated with
  `arrive_count=(4 + 1) * 2`. All three wait with `tlx.barrier_wait`.

  `tlx.async_task(..., nvptx_cmp_sink_workaround=True)` (NVIDIA) is a
  temporary workaround for an NVPTX backend issue. It changes where leader
  and per-warp arrives in that task compute their `tid == 0` and
  `lane == 0` predicates, not what the arrives do. NVPTX lets
  CodeGenPrepare sink compares into the blocks of their users, so the
  compare of a leader arrive after a loop moves back next to the arrive
  and keeps the 32-bit thread id live across the loop. A per-warp
  arrive's lane predicate is instead hoisted out of the loop by LICM and
  stays live across it. Either can perturb the ptxas schedule of a hot
  loop: the FA forward softmax is about 3% faster with both avoided, and
  avoiding only one gains little. With the flag, the task's per-warp
  arrives test `%laneid` inside their own asm and its leader arrives share
  one predicate built at the task entry. Only that task's arrives are
  affected. Remove the flag once NVPTX stops sinking compares.

  | TLX [<u>barriers</u>](https://github.com/facebookexperimental/triton/blob/tlx/third_party/tlx/language/tlx/barrier.py) | MLIR | PTX |
  |----|----|----|
  | tlx.alloc_barriers | ttng::InitBarrierOp | [<u>mbarrier.init</u>](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier-init) |
  | tlx.barrier_expect_bytes | ttng::BarrierExpectOp | [<u>mbarrier.expect_tx</u>](http://mbarrier.expect_tx) |
  | tlx.barrier_wait | ttng::WaitBarrierOp | [<u>mbarrier.try_wait</u>](http://mbarrier.try_wait) |
  | tlx.barrier_arrive | ttng::ArriveBarrierOp | [<u>mbarrier.arrive</u>](http://mbarrier.arrive) |

### Proxy Fences Across Async Tasks (NVIDIA SM90+)

Shared memory is accessed through two proxies:
- **Generic proxy:** `tlx.local_load` and `tlx.local_store`.
- **Async proxy:** TMA and bulk copies (`tlx.async_descriptor_load`, `tlx.async_load(..., bulk=True)`), TMA stores and reductions, and `tlx.async_dot` operands.

When a generic access is followed by an async access to the same bytes, a `tlx.fence("async_shared")` has to order them. An mbarrier arrive/wait pair is not enough: it orders memory only within the generic proxy.

**Do I add the fence?** By default, no: the compiler adds every fence in the table below. Two launch options turn its passes off. `disable_all_nv_fence_insertion=True` skips both passes, and the kernel must write every fence itself. `disable_nv_fence_insertion=True` is deprecated and kept for kernels that already set it: it skips only `FenceInsertion`, while the post-allocation `ProxyFenceInsertion` still fences handoffs within one task, so the kernel must fence the handoffs between tasks.

| Handoff on the same shared-memory bytes | Default | `disable_nv_fence_insertion=True` (deprecated) | `disable_all_nv_fence_insertion=True` |
|----|----|----|----|
| `local_store`, then an `async_dot`, TMA store or reduce reads it, in the same task | No | No | **Yes** |
| `local_store`, then an `async_dot`, TMA store or reduce reads it, in another task | No | **Yes** | **Yes** |
| `local_load` or `local_store`, then a TMA or bulk copy writes it, in the same task | No | No | **Yes** |
| `local_load` or `local_store`, then a TMA or bulk copy writes it, in another task | No | **Yes** | **Yes** |
| A TMA or bulk copy, MMA or TMA store, then `local_load` or `local_store` after waiting for its completion (mbarrier, MMA commit, `async_descriptor_store_wait`) | No | No | No |

The third row is the usual warp-specialized consumer pattern: a compute task `local_load`s a slot that a producer filled with TMA, arrives on the slot's empty barrier, and the producer waits and refills the slot. The compiler puts that fence in the producer, right before the copy.

The compiler skips a fence the kernel already wrote, in either of the places below. In default mode, a hand-written fence is only worth it to move it somewhere cheaper. Either side of the barrier handoff works:

```python
# In the task that read the slot, before releasing it:
x = tlx.local_load(buf[slot])
tlx.fence("async_shared")
tlx.barrier_arrive(empty[slot])

# Or in the task that refills it, after the wait and before the copy:
tlx.barrier_wait(empty[slot], phase ^ 1)
tlx.fence("async_shared")
tlx.barrier_expect_bytes(full[slot], nbytes)
tlx.async_descriptor_load(desc, buf[slot], offsets, full[slot])
```

The fence stalls the issuing warp until its own outstanding memory operations finish, so it belongs in whichever task is off the critical path. Usually that is the producer. In the sm100 flash-attention backward (B4 H48 S8192 D128), the fence cost 2% in the compute warps, where it ran every inner iteration. In the load task it cost nothing measurable.

**When the compiler cannot help.** It finds the buffer by following the copy's destination back to its `local_alloc`, through `local_view`, `subslice`, `local_reinterpret` and `storage_alias_spec` views, `async_tasks` captures and loop-carried buffers that stay in one allocation. If the destination comes out of an `if`, a loop carries different allocations, or the destination is a view of another CTA's buffer, it adds no fence, and you must.

**Multicast refills.** A multicast TMA load also writes the other CTAs' copies of the slot. A fence in the issuing CTA then has to be `fence.proxy.async.shared::cluster`, because a `shared::cta` fence there does not cover the other CTAs' shared memory, and that is what the compiler inserts. A reader's own `tlx.fence("async_shared")` before its release arrive is enough, though: it orders that CTA's accesses to its own shared memory, so the compiler adds nothing. That is also the cheaper choice for a hand-written fence, since a cluster-scope fence costs far more.

**When to use the options.** Only when a compiler-added fence costs time and you can place it more cheaply by hand. A common example: `FenceInsertion` puts its fence right before an MMA, in the single MMA-issuing warp, every iteration; `disable_all_nv_fence_insertion=True` removes it, and you then place the within-task fences too. New kernels should not use the deprecated `disable_nv_fence_insertion`. Each option makes you responsible for every row marked **Yes** in its column. The fences the compiler adds around cluster launch control (CLC) are not affected by either option.

**Checking a kernel.** A missing fence usually still passes tests and compute-sanitizer, and shows up as occasional wrong results, more often with shallow rings such as 2 slots. Dump the PTX (`TRITON_KERNEL_DUMP=1`) and confirm a `fence.proxy.async` sits between each generic access and the async access that follows it.

### Cluster-Scoped Initialization (NVIDIA SM90+)

Use `tlx.alloc_barriers(num_barriers, arrive_count=1, scope="cluster")` when a
barrier needs initialization visibility across CTAs. The returned object is
still an mbarrier handle. Scope does not change its storage/layout, arrival
count, phase protocol, or launch dimensions, and it does not create a cluster.
The default is `scope="cta"`, which preserves legacy compiler synchronization
for recognized remote/multicast and paired-MMA consumers.

#### Compiler-Owned Initialization Region

A local `mbarrier.init` is not enough for safe remote arrival: the initializing
thread must publish initialization and the cluster must rendezvous before
remote use. Explicit cluster scope requests that guarantee independently of
which consumers appear in the IR. The initialization "region" is a designated
kernel-entry prologue segment constructed by the compiler, not a new user-facing
region API.

![Compiler-owned entry initialization followed by TMEM setup and barrier use, with covered-init and WS integration](../../../website/assets/cluster-barrier-initialization.svg)

With multiple physical CTAs, any eligible cluster-scoped entry initialization
triggers a batch of all eligible entry initializations, including CTA/default
scope. Safe dependencies and initialization operations retain their original
block order and move before the first TMEM allocation/setup operation. The
compiler performs this transformation before shared-memory allocation analysis,
so liveness reflects the actual entry schedule. One initialization release
fence and one relaxed cluster arrive/wait sequence protect the whole batch.
A single physical CTA needs no cluster rendezvous, under either the logical or
physical cluster model.

#### Default-Scope Triggers

Kernels that use only default-scope barriers get the same entry batch, with
the same "barrier inits before the first TMEM allocation" requirement, when
there are multiple physical CTAs and the module contains any of:

- a remote barrier arrive: an explicit remote `mapa` (e.g. `barrier_arrive`
  with `remote_cta_rank`, or `async_remote_shmem_store(..., barrier=...)`), a
  multicast TMA load, or a CLC try-cancel;
- a multicast `barrier_arrive`;
- paired 2-CTA MMA (`two_ctas=True`).

This is not limited to 2-CTA MMA. For example, a K-split cluster whose peers
reduce partial results onto rank 0's barrier with `async_remote_shmem_store`
(`tlx.ops.mm` `sm100_skinny.py` with `CLUSTER > 1`) is covered even though its
MMAs are 1-CTA. The compiler hoists movable initialization ahead of TMEM
allocation; if an init depends on something it cannot hoist, compilation fails
with "Barrier init is not before TMEM allocation. Cannot insert cluster sync
between them." By convention, allocate all barriers before any SMEM/TMEM
allocation in the kernel prologue so the source matches the compiled order.
See `ensureEarlyEntryBarInit` and its caller in
`third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/TritonGPUToLLVM.cpp`.

After inlining, initialization must be unconditional in the kernel entry block
and before effectful execution. The compiler rejects cluster initialization in
branches, loops, or WS tasks, later-phase initialization, reinitialization, and
dependencies that cannot be safely hoisted. It does not pull later local
pipeline initialization into the entry batch. Barrier consumers may still be
inside loops or WS tasks.

#### Compiler Versus User Responsibility

Initialization and application communication are different synchronization
requirements. Cluster scope makes the barrier ready for remote use; it does
not decide when application data or later barrier phases are ready.

| Synchronization requirement | Owner | Guarantee or required action |
|---|---|---|
| Entry mbarrier initialization visibility | Compiler | `scope="cluster"` supplies the initialization fence and cluster rendezvous for multiple physical CTAs. |
| Internal synchronization of compiler-managed cross-CTA operations and scratch dependencies | Compiler | Supported lowering and dependency analysis arrange internal synchronization; this is not a guarantee for arbitrary user-written remote accesses. |
| Expected-byte and application data-ready publication | User | Establish the required ordering before a remote sender can start or complete its transaction. |
| Asynchronous completion and pipeline phases | User | Arrange the arrive/expect/wait protocol. `cluster_barrier()` alone is not an asynchronous completion wait. |
| Remote shared-memory reuse or owner exit | User | Confirm remote use has completed before reuse or exit, using a cluster rendezvous or a completion/acknowledgment protocol as needed. The compiler emits an exit rendezvous only before the TMEM dealloc of TLX paired-MMA (2-CTA) kernels; kernels without it (e.g. Hopper with multicast TMA or remote `barrier_arrive`) can otherwise have a CTA exit while its peer still arrives on its barriers, which faults as `unspecified launch failure` only when the CTAs drift apart (e.g. under concurrent NCCL traffic). |

For example, after setting `barrier_expect_bytes()` on a receiving CTA, an
application may still need `cluster_barrier()` to publish that readiness before
a peer issues an asynchronous remote store/copy. The receiver then uses
`barrier_wait()` before consuming the data. A final cluster rendezvous or
acknowledgment may be needed to keep remote shared-memory owners alive. Generic
stores consumed by the asynchronous proxy still require the appropriate proxy
fence. The relaxed initialization rendezvous replaces none of these later
application requirements.

#### Integration With Existing Compiler Infrastructure

TLX owns the initialization-region boundary, batching, and placement policy.
It expresses synchronization through existing Triton NVIDIA fence/arrive/wait
IR and lowering, rather than calling the Gluon Python API or implementing a
separate hardware barrier path. This does not mean upstream already provides
the TLX scope contract or the TLX bootstrap participation scheme.

The bootstrap returns an exact `coveredInitOps` set to the later allocation-backed
`runCrossCTAMBarrierInitSyncInsertion` analysis. That analysis skips only
initializations already protected by the entry batch and remains responsible
for other initializations it recognizes. Independent DSM-hazard and runtime
synchronization analysis stay active; the bootstrap does not disable them at
module scope.

For WS, the existing TLX header makes non-default worker warps contribute one
bootstrap arrive. Default warps perform initialization, the release fence,
arrive, and wait. Workers do not gain an additional bootstrap cluster wait.
The module kernel-init marker enables header participation; per-operation
`tlx.cluster_sync_bootstrap` tags identify only this initialization sequence.
Those operations bypass ordinary all-warps synthetic-WS wrapping because
header participation is already arranged. Wrapping again would duplicate
worker arrivals and could deadlock. Later synchronization retains its normal
lowering; WS-aware execution does not infer the application's communication
protocol.

### Workgroup Barriers (AMD)

- **Note:** Workgroup barriers are only supported on AMD (CDNA).

- Unlike the NVIDIA named/memory barriers above, these are the plain CDNA
  workgroup rendezvous used at hand-rolled ping-pong cluster borders. They are
  synchronous and take no phase or arrival count.

#### APIs

- ***tlx.workgroup_barrier()***
  Full-workgroup barrier with an LDS (shared-memory) memory fence. Lowers to a
  local `s_barrier` bracketed by scheduler barriers so instructions cannot be
  hoisted across it. This is the barrier used at hand-rolled ping-pong cluster
  borders (pairs with *tlx.cond_barrier* for the phase shift).

- ***tlx.cond_barrier(pred)***
  Conditionally execute a workgroup barrier. Threads for which *pred* is true
  participate in an `s_barrier`; the rest fall through without waiting. This
  deliberately diverges the two halves of a workgroup to phase-shift warp groups
  for hand-rolled block ping-pong, and sets no memory fence. The caller MUST
  guarantee reconvergence: pair a *cond_barrier(pred)* before a loop with a
  *cond_barrier(~pred)* after it so every thread crosses the same total number of
  barriers.

  | TLX [<u>barriers</u>](https://github.com/facebookexperimental/triton/blob/tlx/third_party/tlx/language/tlx/barrier.py) | MLIR | AMDGPU |
  |----|----|----|
  | tlx.workgroup_barrier | rocdl::SchedBarrier + ttg::BarrierOp (local) + rocdl::SchedBarrier | s_barrier |
  | tlx.cond_barrier | amdgpu::CondBarrierOp | s_barrier (conditional) |

### Examples

#### WS-GEMM [<u>https://github.com/facebookexperimental/triton/blob/tlx/third_party/tlx/tutorials/gemm-WS-hopper.py</u>](https://github.com/facebookexperimental/triton/blob/tlx/third_party/tlx/tutorials/gemm-WS-hopper.py)

<p align="center">
  <img src="/third_party/tlx/media/image3.PNG"
  style="width:2.92696in;height:2.21978in" /><img src="/third_party/tlx/media/image4.PNG"
  style="width:3.20541in;height:2.44647in" />
</p>

In the above diagram of GEMM, we have warp specialization with 1
producer warp group (aka async task in TLX) for TMA load and 2 consumer
warp groups for MMA. The target tile BMxBN (in green) is computed by
BMxK (in blue) and KxBN (in yellow) and requires 8 MMA of smaller tiles
with sizes of (BM/2) x BK and BK x BN. (Dividing BM by 2 because we have
2 consumer groups.)

TLX mbarriers are used by WS-GEMM for asynchronous communication
between warp groups. In the simplest case, when TMA WG issues a TMA load
bound to barFull, the MMA WG waits for barFull before doing MMA. Once the
TMA load finishes, barFull will arrive and MMA op begins. Once MMA is
completed, a barEmpty will be marked 'arrived' so that the other waiting
WG can proceed.

Mbarrier contains 'phase' in its opaque object. We flip phase values
between 0 and 1 each time the current phase completes. In our GEMM
example, the current phase completes when either TMA load finishes or
tlx.barrier_arrive is called. To overlap the TMA and MMA operations of
multiple iterations for latency hiding, we flip phase every 2 (number of
consumers) iterations as below. TMA load in iter 0 (barFull\[0\]) blocks
the MMA in iter 0. MMA in iter 0 blocks the TMA load in iter 2 but
doesn't block the TMA load in iter 1.

<p align="center">
  <img src="/third_party/tlx/media/image5.PNG"
  style="width:6.38315in;height:3.11992in" />
</p>

Now assemble everything together to
[<u>illustrate</u>](https://www.internalfb.com/excalidraw/EX486624) how
a BMxBN target tile is calculated. Recall we have (1) 8 (BM/2)xBK
sub-tiles from A and 4 BKxBN sub-tiles from B (2) 1 TMA WG (producer)
and 2 MMA WGs (consumer) (3) 4 EmptyA bars, 4 FullA bars, 2 EmptyB bars
and 2 FullB bars because each WGMMA operation needs two 'full' bars for
both operands and each TMA load needs one 'empty' bar to proceed.

<p align="center">
<img src="/third_party/tlx/media/image1.PNG" style="width:6.5in;height:2.5in" />
</p>
