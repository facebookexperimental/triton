// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx942' | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx942' | FileCheck %s --check-prefix=SCF
// RUN: triton-opt %s -split-input-file --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx942' --triton-amdgpu-membar='gfx-arch=gfx942' | FileCheck %s --check-prefix=SCF
// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory --triton-amdgpu-membar='gfx-arch=gfx1250' | FileCheck %s --check-prefix=NOMARKS

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#A_SHARED_T = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [0, 1]}>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// Check that we only get a single barrier when using AsyncWait
// CHECK-LABEL: pipelined_async_copy_local_to_global
tt.func @pipelined_async_copy_local_to_global(%A: !tt.ptr<f16>) {
  %index_0 = arith.constant 0 : i32
  %index_1 = arith.constant 1 : i32
  %a_ptr = tt.splat %A : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_a = ttg.memdesc_index %alloc[%index_0] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_b = ttg.memdesc_index %alloc[%index_1] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Load TileA
  %1 = ttg.async_copy_global_to_local %a_ptr, %tile_a: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Wait for TileA
  %2 = ttg.async_wait %1 {num = 4 : i32}
  // Read TileA
  %4 = ttg.local_load %tile_a token %2 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
  // Load into TileB
  %3 = ttg.async_copy_global_to_local %a_ptr, %tile_b : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // There should be a single barrier after async_wait
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NOT: ttg.barrier local
  // CHECK: tt.return
  tt.return
}
// Same as above but different order of ops
// CHECK-LABEL: pipelined_async_copy_local_to_global_2
tt.func @pipelined_async_copy_local_to_global_2(%A: !tt.ptr<f16>) {
  %index_0 = arith.constant 0 : i32
  %index_1 = arith.constant 1 : i32
  %a_ptr = tt.splat %A : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_a = ttg.memdesc_index %alloc[%index_0] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_b = ttg.memdesc_index %alloc[%index_1] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Load Tile
  %1 = ttg.async_copy_global_to_local %a_ptr, %tile_a: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Wait for TileA
  %2 = ttg.async_wait %1 {num = 4 : i32}
  // Load into TileB
  %3 = ttg.async_copy_global_to_local %a_ptr, %tile_b : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Read TileA
  %4 = ttg.local_load %tile_a token %2 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
  // There should be a single barrier after async_wait
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NOT: ttg.barrier local
  // CHECK: tt.return
  tt.return
}
// Check that multiple LocalLoads waiting on the same AsyncWait produce one barrier
// CHECK-LABEL: pipelined_async_copy_local_to_global_3
tt.func @pipelined_async_copy_local_to_global_3(%A: !tt.ptr<f16>, %B: !tt.ptr<f16>) {
  %index_0 = arith.constant 0 : i32
  %index_1 = arith.constant 1 : i32
  %a_ptr = tt.splat %A : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #AL>
  %b_ptr = tt.splat %B : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #AL>

  %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_a_1 = ttg.memdesc_index %alloc_a[%index_0] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_a_2 = ttg.memdesc_index %alloc_a[%index_1] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %alloc_b = ttg.local_alloc : () -> !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_b_1 = ttg.memdesc_index %alloc_b[%index_0] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %tile_b_2 = ttg.memdesc_index %alloc_b[%index_1] : !ttg.memdesc<2x16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  // Load TileA_1
  %1 = ttg.async_copy_global_to_local %a_ptr, %tile_a_1: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Load TileB_1
  %2 = ttg.async_copy_global_to_local %b_ptr, %tile_b_1: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Wait for TileA
  %3 = ttg.async_wait %1, %2 {num = 4 : i32}
  // Read TileA_1
  %4 = ttg.local_load %tile_a_1 token %3 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
  // Read TileB_1
  %5 = ttg.local_load %tile_b_1 token %3 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
  // Load into TileA_2
  %6 = ttg.async_copy_global_to_local %a_ptr, %tile_a_2 : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // Load into TileB_2
  %7 = ttg.async_copy_global_to_local %b_ptr, %tile_b_2 : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  // There should be a single barrier after async_wait
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NOT: ttg.barrier local
  // CHECK: tt.return
  tt.return
}

// A wait only orders the async producer before the local consumer. It does not
// release the consumed LDS slot for a later cooperative refill. Reusing the
// same ring slot therefore needs a second workgroup barrier after local_load.
// CHECK-LABEL: same_slot_refill_after_async_wait
tt.func @same_slot_refill_after_async_wait(%A: !tt.ptr<f16>, %B: !tt.ptr<f16>) {
  %c0_i32 = arith.constant 0 : i32
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot0 = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %async0 = amdg.buffer_load_to_local %A[%offset] into %slot0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit0 = ttg.async_commit_group tokens %async0
  %wait0 = amdg.async_wait %commit0 {num_inst = 0 : i32}
  // CHECK: amdg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: amdg.buffer_load_to_local
  %value = ttg.local_load %slot0 {ttg.amdg.syncedViaAsyncWait = true} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  %async1 = amdg.buffer_load_to_local %B[%offset] into %slot0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A different constant ring slot is independently owned, so precise allocation
// slices must avoid a false release barrier after local_load.
// CHECK-LABEL: distinct_slot_prefetch_after_async_wait
tt.func @distinct_slot_prefetch_after_async_wait(%A: !tt.ptr<f16>, %B: !tt.ptr<f16>) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot0 = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot1 = ttg.memdesc_index %alloc[%c1_i32] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot0_t = ttg.memdesc_trans %slot0 {order=array<i32: 1,0>} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<32x128xf16, #A_SHARED_T, #ttg.shared_memory, mutable>

  %async0 = amdg.buffer_load_to_local %A[%offset] into %slot0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit0 = ttg.async_commit_group tokens %async0
  %wait0 = amdg.async_wait %commit0 {num_inst = 0 : i32}
  // CHECK: amdg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  // CHECK-NEXT: amdg.buffer_load_to_local
  %value = ttg.local_load %slot0_t {ttg.amdg.syncedViaAsyncWait = true} : !ttg.memdesc<32x128xf16, #A_SHARED_T, #ttg.shared_memory, mutable> -> tensor<32x128xf16, #AL>
  %async1 = amdg.buffer_load_to_local %B[%offset] into %slot1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A barrier between an async copy and a read cannot order the copy's LDS write,
// which only an async wait completes, so reads right after a copy into a slot
// the analysis cannot tell apart get none, marked or not.
// CHECK-LABEL: read_after_async_copy_needs_no_barrier
// NOMARKS-LABEL: read_after_async_copy_needs_no_barrier
tt.func @read_after_async_copy_needs_no_barrier(%A: !tt.ptr<f16>, %i: i32, %j: i32) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot_i = ttg.memdesc_index %alloc[%i] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot_j = ttg.memdesc_index %alloc[%j] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: amdg.buffer_load_to_local
  // CHECK-NEXT: ttg.local_gather
  // CHECK-NEXT: ttg.local_load
  // CHECK-NEXT: ttg.local_gather
  // CHECK-NEXT: tt.return
  // NOMARKS: amdg.buffer_load_to_local
  // NOMARKS-NEXT: ttg.barrier local
  // NOMARKS-NEXT: ttg.local_gather
  %async = amdg.buffer_load_to_local %A[%offset] into %slot_i : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %gather = ttg.local_gather %slot_j[%offset] {axis = 0 : i32} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>, tensor<128x32xi32, #AL> -> tensor<128x32xf16, #AL>
  %load = ttg.local_load %slot_j : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  %marked = ttg.local_gather %slot_j[%offset] {axis = 0 : i32, ttg.amdg.syncedViaAsyncWait = true} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>, tensor<128x32xi32, #AL> -> tensor<128x32xf16, #AL>
  tt.return
}

// The async wait still publishes the copy before an unmarked read of the slot.
// CHECK-LABEL: async_wait_publishes_copy_before_unmarked_read
tt.func @async_wait_publishes_copy_before_unmarked_read(%A: !tt.ptr<f16>) {
  %c0_i32 = arith.constant 0 : i32
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot0 = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async = amdg.buffer_load_to_local %A[%offset] into %slot0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit = ttg.async_commit_group tokens %async
  %wait = amdg.async_wait %commit {num_inst = 0 : i32}
  // CHECK: amdg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_gather
  %gather = ttg.local_gather %slot0[%offset] {axis = 0 : i32} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>, tensor<128x32xi32, #AL> -> tensor<128x32xf16, #AL>
  tt.return
}

// A refill of a slot the analysis cannot tell apart from one just read still
// waits for the read.
// CHECK-LABEL: refill_after_unmarked_gather
tt.func @refill_after_unmarked_gather(%A: !tt.ptr<f16>, %i: i32, %j: i32) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot_i = ttg.memdesc_index %alloc[%i] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slot_j = ttg.memdesc_index %alloc[%j] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_gather
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: amdg.buffer_load_to_local
  %gather = ttg.local_gather %slot_j[%offset] {axis = 0 : i32} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>, tensor<128x32xi32, #AL> -> tensor<128x32xf16, #AL>
  %async = amdg.buffer_load_to_local %A[%offset] into %slot_i : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A copy can still be writing a buffer after the buffer dies. Before another
// buffer reuses those bytes, every wave waits for its copies and then meets the
// others: a barrier alone does not complete a copy.
// CHECK-LABEL: in_flight_copy_before_buffer_reuse
// NOMARKS-LABEL: in_flight_copy_before_buffer_reuse
tt.func @in_flight_copy_before_buffer_reuse(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async = amdg.buffer_load_to_local %A[%offset] into %alloc1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit = ttg.async_commit_group tokens %async
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  // NOMARKS: ttg.local_dealloc
  // NOMARKS-NEXT: ttg.barrier local
  // NOMARKS-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A copy completed by an async wait needs nothing more than the barrier that
// publishes the wait.
// CHECK-LABEL: drained_copy_before_buffer_reuse
tt.func @drained_copy_before_buffer_reuse(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async = amdg.buffer_load_to_local %A[%offset] into %alloc1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit = ttg.async_commit_group tokens %async
  %wait = ttg.async_wait %commit {num = 0 : i32}
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// wait(1) completes every group but the newest, so the copy into %alloc1 is
// done; wait(2) leaves it outstanding.
// CHECK-LABEL: older_group_completed_before_buffer_reuse
tt.func @older_group_completed_before_buffer_reuse(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %alloc3 = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async1 = amdg.buffer_load_to_local %A[%offset] into %alloc1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit1 = ttg.async_commit_group tokens %async1
  %async3 = amdg.buffer_load_to_local %A[%offset] into %alloc3 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit3 = ttg.async_commit_group tokens %async3
  %wait = ttg.async_wait %commit3 {num = 1 : i32}
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NOT: ttg.async_wait
  // CHECK: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %wait3 = ttg.async_wait %commit3 {num = 0 : i32}
  %value = ttg.local_load %alloc3 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  tt.return
}

// CHECK-LABEL: older_group_outstanding_before_buffer_reuse
tt.func @older_group_outstanding_before_buffer_reuse(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %alloc3 = ttg.local_alloc {allocation.offset = 8192 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async1 = amdg.buffer_load_to_local %A[%offset] into %alloc1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit1 = ttg.async_commit_group tokens %async1
  %async3 = amdg.buffer_load_to_local %A[%offset] into %alloc3 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit3 = ttg.async_commit_group tokens %async3
  %wait = ttg.async_wait %commit3 {num = 2 : i32}
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %value = ttg.local_load %alloc3 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  tt.return
}

// A wait completes only committed copies, so an uncommitted one is committed
// first.
// CHECK-LABEL: uncommitted_copy_before_buffer_reuse
tt.func @uncommitted_copy_before_buffer_reuse(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async = amdg.buffer_load_to_local %A[%offset] into %alloc1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.async_commit_group
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// The last prefetch of a pipelined loop is still in flight at the exit.
// CHECK-LABEL: in_flight_prefetch_after_loop
tt.func @in_flight_prefetch_after_loop(%A: !tt.ptr<f16>, %n: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %zero = arith.constant dense<0.000000e+00> : tensor<128x32xf16, #AL>
  %ring = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  scf.for %i = %c0_i32 to %n step %c1_i32 : i32 {
    %index = arith.remsi %i, %c2_i32 : i32
    %slot = ttg.memdesc_index %ring[%index] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %async = amdg.buffer_load_to_local %A[%offset] into %slot : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %commit = ttg.async_commit_group tokens %async
    %wait = ttg.async_wait %commit {num = 1 : i32}
    scf.yield
  }
  ttg.local_dealloc %ring : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_dealloc
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_alloc %
  %alloc2 = ttg.local_alloc %zero {allocation.offset = 0 : i32} : (tensor<128x32xf16, #AL>) -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}

// A new copy into reused bytes must not race an old one, even though Membar
// needs no barrier between two copies otherwise.
// CHECK-LABEL: in_flight_copy_before_copy_into_reused_bytes
tt.func @in_flight_copy_before_copy_into_reused_bytes(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async1 = amdg.buffer_load_to_local %A[%offset] into %alloc1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit1 = ttg.async_commit_group tokens %async1
  ttg.local_dealloc %alloc1 : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %alloc2 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: ttg.local_alloc
  // CHECK: ttg.local_alloc
  // CHECK-NEXT: ttg.async_wait {num = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: amdg.buffer_load_to_local
  %async2 = amdg.buffer_load_to_local %A[%offset] into %alloc2 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %commit2 = ttg.async_commit_group tokens %async2
  %wait2 = ttg.async_wait %commit2 {num = 0 : i32}
  tt.return
}

// The wait's publication barrier follows its token across the loop boundary.
// The refill also waits for the local load to finish.
// CHECK-LABEL: async_wait_in_previous_loop_iteration
tt.func @async_wait_in_previous_loop_iteration(%a_ptr: tensor<16x16x!tt.ptr<f16>, #AL>, %loopIterCount: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %1 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %2 = ttg.async_wait %1 {num = 4 : i32}

  // CHECK: ttg.async_wait
  // CHECK-NOT: ttg.barrier local
  // CHECK: cf.br
  %loop_result:1 = scf.for %arg14 = %c0_i32 to %loopIterCount step %c1_i32 iter_args(%arg10 = %2) -> (!ttg.async.token)  : i32 {
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.async_copy_global_to_local
    %6 = ttg.local_load %alloc token %arg10 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    %7 = ttg.async_copy_global_to_local %a_ptr, %alloc : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

    // CHECK: ttg.async_wait
    %8 = ttg.async_wait %7 {num = 4 : i32}
    // CHECK-NOT: ttg.barrier local
    // CHECK: cf.br
    scf.yield %8: !ttg.async.token
  }
  // CHECK: ttg.barrier local
  // CHECK-NEXT: tt.return
  tt.return
}

// Check we do get a barrier for LocalLoad if the initial loop token does not come from AsyncWait
// CHECK-LABEL: intial_loop_token_is_not_from_async_wait
tt.func @intial_loop_token_is_not_from_async_wait(%a_ptr: tensor<16x16x!tt.ptr<f16>, #AL>, %loopIterCount: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %1 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %loop_result:1 = scf.for %arg14 = %c0_i32 to %loopIterCount step %c1_i32 iter_args(%arg10 = %1) -> (!ttg.async.token)  : i32 {
    %6 = ttg.local_load %alloc token %arg10 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    // CHECK: ttg.local_load
    // CHECK: ttg.barrier local
    // CHECK: ttg.async_copy_global_to_local
    %7 = ttg.async_copy_global_to_local %a_ptr, %alloc : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %8 = ttg.async_wait %7 {num = 4 : i32}
    scf.yield %8: !ttg.async.token
  }
  // CHECK: tt.return
  tt.return
}

// Same as above but the loop carried token does not come from AsyncWait
// CHECK-LABEL: loop_carried_token_not_from_async_wait
tt.func @loop_carried_token_not_from_async_wait(%a_ptr: tensor<16x16x!tt.ptr<f16>, #AL>, %loopIterCount: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %1 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %2 = ttg.async_wait %1 {num = 4 : i32}
  %loop_result:1 = scf.for %arg14 = %c0_i32 to %loopIterCount step %c1_i32 iter_args(%arg10 = %2) -> (!ttg.async.token)  : i32 {
    %6 = ttg.local_load %alloc token %arg10 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    // CHECK: ttg.local_load
    // CHECK: ttg.barrier local
    // CHECK: ttg.async_copy_global_to_local
    %7 = ttg.async_copy_global_to_local %a_ptr, %alloc : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    scf.yield %7: !ttg.async.token
  }
  // CHECK: tt.return
  tt.return
}


// Waits from both branches are published before the next local load.
// The refill also waits for the local load to finish.
// CHECK-LABEL: async_wait_inside_if
tt.func @async_wait_inside_if(%cond: i1, %a_ptr: tensor<16x16x!tt.ptr<f16>, #AL>, %loopIterCount: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %1 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %2 = ttg.async_wait %1 {num = 4 : i32}

  // CHECK: cf.br
  %loop_result:1 = scf.for %arg14 = %c0_i32 to %loopIterCount step %c1_i32 iter_args(%arg10 = %2) -> (!ttg.async.token)  : i32 {
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.async_copy_global_to_local
    %6 = ttg.local_load %alloc token %arg10 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    %7 = ttg.async_copy_global_to_local %a_ptr, %alloc : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %103 = scf.if %cond -> (!ttg.async.token) {
      %8 = ttg.async_wait %7 {num = 4 : i32}
      scf.yield %8 : !ttg.async.token
    } else {
      %9 = ttg.async_wait %7 {num = 4 : i32}
      scf.yield %9 : !ttg.async.token
    }
    scf.yield %103: !ttg.async.token
  }
  // CHECK: tt.return
  tt.return
}

// Check that we do get a barrier for an if where one branch does not yield an token from AsyncWait
// CHECK-LABEL: non_async_wait_token_from_then
tt.func @non_async_wait_token_from_then(%cond: i1, %a_ptr: tensor<16x16x!tt.ptr<f16>, #AL>, %loopIterCount: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %1 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %2 = ttg.async_wait %1 {num = 4 : i32}

  %loop_result:1 = scf.for %arg14 = %c0_i32 to %loopIterCount step %c1_i32 iter_args(%arg10 = %2) -> (!ttg.async.token)  : i32 {
    %6 = ttg.local_load %alloc token %arg10 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    // We should get a barrier because the then branch does not yield an token from AsyncWait
    // CHECK: ttg.local_load
    // CHECK: ttg.barrier local
    // CHECK: ttg.async_copy_global_to_local
    %7 = ttg.async_copy_global_to_local %a_ptr, %alloc : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %103 = scf.if %cond -> (!ttg.async.token) {
      scf.yield %7 : !ttg.async.token
    } else {
      %8 = ttg.async_wait %7 {num = 4 : i32}
      scf.yield %8 : !ttg.async.token
    }
    scf.yield %103: !ttg.async.token
  }
  // CHECK: tt.return
  tt.return
}

// See above
// CHECK-LABEL: non_async_wait_token_from_else
tt.func @non_async_wait_token_from_else(%cond: i1, %a_ptr: tensor<16x16x!tt.ptr<f16>, #AL>, %loopIterCount: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %1 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %2 = ttg.async_wait %1 {num = 4 : i32}

  %loop_result:1 = scf.for %arg14 = %c0_i32 to %loopIterCount step %c1_i32 iter_args(%arg10 = %2) -> (!ttg.async.token)  : i32 {
    %6 = ttg.local_load %alloc token %arg10 : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    // We should get a barrier because the else branch does not yield an token from AsyncWait
    // CHECK: ttg.local_load
    // CHECK: ttg.barrier local
    // CHECK: ttg.async_copy_global_to_local
    %7 = ttg.async_copy_global_to_local %a_ptr, %alloc : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %103 = scf.if %cond -> (!ttg.async.token) {
      %8 = ttg.async_wait %7 {num = 4 : i32}
      scf.yield %8 : !ttg.async.token
    } else {
      %9 = ttg.async_copy_global_to_local %a_ptr, %alloc: tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
      scf.yield %9 : !ttg.async.token
    }
    scf.yield %103: !ttg.async.token
  }
  // CHECK: tt.return
  tt.return
}

// CHECK-LABEL: missing_barrier_reused_allocation
tt.func @missing_barrier_reused_allocation(%A: !tt.ptr<f16>, %B: !tt.ptr<f16>) {
  %c0_i32 = arith.constant 0 : i32
  %alloc1 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>

  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>

  %slice1_0 = ttg.memdesc_index %alloc1[%c0_i32] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async1 = amdg.buffer_load_to_local %A[%offset] into %slice1_0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %token1 = ttg.async_commit_group tokens %async1
  %wait1 = amdg.async_wait %token1 {num_inst = 0 : i32}
  // CHECK: ttg.barrier local
  // CHECK: ttg.local_load
  %local_load = ttg.local_load %slice1_0 token %wait1 {ttg.amdg.syncedViaAsyncWait = true} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  ttg.local_dealloc %alloc1 : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %alloc2 = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %slice2_0 = ttg.memdesc_index %alloc2[%c0_i32] : !ttg.memdesc<2x128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // op2: Async load into alloc2 (overlapping with the dealloc'd alloc1 that is still being local_load'd from)
  // CHECK: ttg.barrier local
  // CHECK-NEXT: amdg.buffer_load_to_local
  %async2 = amdg.buffer_load_to_local %B[%offset] into %slice2_0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %token2 = ttg.async_commit_group tokens %async2
  %wait2 = amdg.async_wait %token2 {num_inst = 0 : i32}
  // CHECK: ttg.barrier local
  tt.return
}

// tlx.workgroup_barrier lowers to `rocdl.sched.barrier none; ttg.barrier local;
// rocdl.sched.barrier none`. When Membar scans forward from an async wait for a
// sync point it must look THROUGH the scheduling-only sched fences to reach the
// real ttg.barrier; otherwise it treats the first sched fence as a stopping
// point and inserts a redundant barrier right after the wait, doubling the
// workgroup barrier in a hand-rolled ping-pong. Here the wait is immediately
// followed by the sched/barrier bracket, so the forward scan actually reaches
// the sched fences (this fails without the look-through: an extra
// `ttg.barrier local` appears between the async_wait and the first sched fence).
// CHECK-LABEL: workgroup_barrier_after_async_wait_needs_no_barrier
tt.func @workgroup_barrier_after_async_wait_needs_no_barrier(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async1 = amdg.buffer_load_to_local %A[%offset] into %alloc : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %token1 = ttg.async_commit_group tokens %async1
  %wait1 = amdg.async_wait %token1 {num_inst = 0 : i32}
  // No barrier is inserted between the async wait and the workgroup barrier; the
  // wait's deferred barrier is satisfied by the real ttg.barrier below.
  // CHECK: amdg.async_wait
  // CHECK-NOT: ttg.barrier local
  // CHECK: rocdl.sched.barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: rocdl.sched.barrier
  // CHECK-NOT: ttg.barrier local
  rocdl.sched.barrier none
  ttg.barrier local
  rocdl.sched.barrier none
  %read = ttg.local_load %alloc token %wait1 {ttg.amdg.syncedViaAsyncWait = true} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  tt.return
}

// A lone scheduling fence is NOT a sync point. After looking through the sched
// fence the forward scan reaches the local_load's memory effect with no real
// ttg.barrier in between, so Membar must still insert a barrier after the wait.
// This guards the look-through against over-suppressing genuinely needed
// barriers.
// CHECK-LABEL: lone_sched_fence_still_needs_barrier
tt.func @lone_sched_fence_still_needs_barrier(%A: !tt.ptr<f16>) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %async1 = amdg.buffer_load_to_local %A[%offset] into %alloc : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #A_SHARED, #ttg.shared_memory, mutable>
  %token1 = ttg.async_commit_group tokens %async1
  %wait1 = amdg.async_wait %token1 {num_inst = 0 : i32}
  // The wait's deferred barrier is inserted at the demand (the load); the
  // scheduling-only sched fence is transparent to the analysis.
  // CHECK: amdg.async_wait
  // CHECK: rocdl.sched.barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  rocdl.sched.barrier none
  %read = ttg.local_load %alloc token %wait1 {ttg.amdg.syncedViaAsyncWait = true} : !ttg.memdesc<128x32xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<128x32xf16, #AL>
  tt.return
}

}

// -----

#src = #ttg.linear<{register = [[0, 1], [0, 2], [0, 8], [0, 16], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4]], warp = [[0, 32], [32, 0]], block = []}>
#dst = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [0, 64]], lane = [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0]], warp = [[0, 32], [32, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // Differently sized live buffers put the identical conversions at overlapping
  // but unequal scratch intervals. Do not infer physical wave ownership from
  // logical tensor types when the scratch bases differ.
  // CHECK-LABEL: @warp_local_scratch_reuse_reject_different_interval
  // CHECK: ttg.local_alloc{{.*}}allocation.offset = 0
  // CHECK: ttg.convert_layout{{.*}}allocation.offset = 24576
  // CHECK: ttg.local_dealloc
  // CHECK: ttg.local_alloc{{.*}}allocation.offset = 0
  // CHECK: ttg.barrier local
  // CHECK-NEXT: {{.*}}ttg.convert_layout{{.*}}allocation.offset = 16384
  // CHECK: tt.return
  tt.func @warp_local_scratch_reuse_reject_different_interval(%a: tensor<64x128xbf16, #src>, %b: tensor<64x128xbf16, #src>, %out: tensor<64x128x!tt.ptr<bf16>, #dst>) {
    %large = ttg.local_alloc : () -> !ttg.memdesc<3x64x64xbf16, #shared, #smem, mutable>
    %x = ttg.convert_layout %a : tensor<64x128xbf16, #src> -> tensor<64x128xbf16, #dst>
    tt.store %out, %x : tensor<64x128x!tt.ptr<bf16>, #dst>
    ttg.local_dealloc %large : !ttg.memdesc<3x64x64xbf16, #shared, #smem, mutable>
    %small = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable>
    %y = ttg.convert_layout %b : tensor<64x128xbf16, #src> -> tensor<64x128xbf16, #dst>
    tt.store %out, %y : tensor<64x128x!tt.ptr<bf16>, #dst>
    ttg.local_dealloc %small : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable>
    tt.return
  }

  // In structured IR the false path retains the same-block x -> z dependency,
  // which qualifies for a wave fence. The true path contributes y -> z from a
  // different block, which needs a CTA barrier. The CTA barrier must win over
  // the qualifying dependency, including when the analysis is run again.
  // CHECK-LABEL: @warp_local_scratch_reuse_mixed_control_flow
  // CHECK-NOT: llvm.amdgcn.wave.barrier
  // CHECK: ttg.convert_layout{{.*}}allocation.offset = 0
  // CHECK-NOT: llvm.amdgcn.wave.barrier
  // CHECK: ttg.barrier local
  // CHECK-NEXT: {{.*}}ttg.convert_layout{{.*}}allocation.offset = 0
  // CHECK-NOT: llvm.amdgcn.wave.barrier
  // CHECK: ttg.barrier local
  // CHECK-NEXT: {{.*}}ttg.convert_layout{{.*}}allocation.offset = 0
  // CHECK-NOT: llvm.amdgcn.wave.barrier
  // CHECK: tt.return
  // SCF-LABEL: @warp_local_scratch_reuse_mixed_control_flow
  // SCF-NOT: llvm.amdgcn.wave.barrier
  // SCF-NOT: ttg.barrier local
  // SCF: ttg.convert_layout{{.*}}allocation.offset = 0
  // SCF-NEXT: tt.store
  // SCF-NEXT: scf.if
  // SCF-NEXT: ttg.barrier local
  // SCF-NEXT: {{.*}}ttg.convert_layout{{.*}}allocation.offset = 0
  // SCF-NEXT: tt.store
  // SCF-NEXT: }
  // SCF-NEXT: ttg.barrier local
  // SCF-NEXT: {{.*}}ttg.convert_layout{{.*}}allocation.offset = 0
  // SCF-NEXT: tt.store
  // SCF-NEXT: tt.return
  tt.func @warp_local_scratch_reuse_mixed_control_flow(%a: tensor<64x128xbf16, #src>, %b: tensor<64x128xbf16, #src>, %c: tensor<64x128xbf16, #src>, %out: tensor<64x128x!tt.ptr<bf16>, #dst>, %cond: i1) {
    %x = ttg.convert_layout %a : tensor<64x128xbf16, #src> -> tensor<64x128xbf16, #dst>
    tt.store %out, %x : tensor<64x128x!tt.ptr<bf16>, #dst>
    scf.if %cond {
      %y = ttg.convert_layout %b : tensor<64x128xbf16, #src> -> tensor<64x128xbf16, #dst>
      tt.store %out, %y : tensor<64x128x!tt.ptr<bf16>, #dst>
    }
    %z = ttg.convert_layout %c : tensor<64x128xbf16, #src> -> tensor<64x128xbf16, #dst>
    tt.store %out, %z : tensor<64x128x!tt.ptr<bf16>, #dst>
    tt.return
  }
}

// -----
#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: must_barrier_tdm_copy_select_cmpi_unbounded_base
// The select/cmpi modular-wrap idiom only equals (base + 1) % N when
// -1 <= base < N. Here the base is a plain function argument with no
// provable bound, so the matcher must reject the modular form and a barrier
// must be emitted between the TDM copy and the local_load.
// Positive coverage for the iter_arg path lives in
// test/Analysis/test-membar.mlir.
tt.func @must_barrier_tdm_copy_select_cmpi_unbounded_base(%desc: !tt.tensordesc<128x128xf16, #shared>, %phase: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c3_i32 = arith.constant 3 : i32
  %c_pred = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>

  %write_sum = arith.addi %phase, %c1_i32 : i32
  %write_cmp = arith.cmpi slt, %write_sum, %c3_i32 : i32
  %write_idx = arith.select %write_cmp, %write_sum, %c0_i32 : i32
  %write_view = ttg.memdesc_index %alloc[%write_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

  %read_idx = arith.remsi %phase, %c3_i32 : i32
  %read_view = ttg.memdesc_index %alloc[%read_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

  // CHECK: amdg.async_tdm_copy_global_to_local
  %copy_desc = amdg.update_tensor_descriptor %desc add_offsets = [%c0_i32, %c0_i32] pred = %c_pred {clamp_bounds} : !tt.tensordesc<128x128xf16, #shared>
  %token = amdg.async_tdm_copy_global_to_local %copy_desc into %write_view : !tt.tensordesc<128x128xf16, #shared> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  // CHECK: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  %load = ttg.local_load %read_view : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #AL>
  tt.return
}
}

// -----
#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: disjoint_tdm_copy_remsi
// Test that TDM copy and local_load with provably disjoint dynamic indices
// using arith.remsi (gluon/canonical modular wrap) do not require a barrier.
tt.func @disjoint_tdm_copy_remsi(%desc: !tt.tensordesc<128x128xf16, #shared>, %phase: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c2_i32 = arith.constant 2 : i32
  %c3_i32 = arith.constant 3 : i32
  %c_pred = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>

  // Write index: (phase + 2) % 3
  %write_phase = arith.addi %phase, %c2_i32 : i32
  %write_idx = arith.remsi %write_phase, %c3_i32 : i32
  %write_view = ttg.memdesc_index %alloc[%write_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

  // Read index: phase % 3
  %read_idx = arith.remsi %phase, %c3_i32 : i32
  %read_view = ttg.memdesc_index %alloc[%read_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

  // CHECK: amdg.async_tdm_copy_global_to_local
  %copy_desc = amdg.update_tensor_descriptor %desc add_offsets = [%c0_i32, %c0_i32] pred = %c_pred {clamp_bounds} : !tt.tensordesc<128x128xf16, #shared>
  %token = amdg.async_tdm_copy_global_to_local %copy_desc into %write_view : !tt.tensordesc<128x128xf16, #shared> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.local_load
  %load = ttg.local_load %read_view : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #AL>
  tt.return
}

// CHECK-LABEL: disjoint_select_cmpi_iter_arg_cf
// After scf-to-cf, the loop-carried phase is a cf block argument. The analysis
// proves the select/cmpi wrap is bounded from the incoming init and backedge
// operands.
tt.func @disjoint_select_cmpi_iter_arg_cf(%cst: tensor<128x128xf16, #AL>, %ub: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c3_i32 = arith.constant 3 : i32
  %init = arith.constant -1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>

  // CHECK: cf.br
  %res = scf.for %i = %c0_i32 to %ub step %c1_i32 iter_args(%phase = %init) -> (i32) : i32 {
    %w_sum = arith.addi %phase, %c1_i32 : i32
    %w_cmp = arith.cmpi sge, %w_sum, %c3_i32 : i32
    %w_idx = arith.select %w_cmp, %c0_i32, %w_sum : i32
    %w_view = ttg.memdesc_index %alloc[%w_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

    %r_idx = arith.remsi %phase, %c3_i32 : i32
    %r_view = ttg.memdesc_index %alloc[%r_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

    // CHECK: ttg.barrier local
    // CHECK: ttg.local_store
    ttg.local_store %cst, %w_view : tensor<128x128xf16, #AL> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
    // CHECK: ttg.local_load
    %load = ttg.local_load %r_view : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #AL>

    scf.yield %w_idx : i32
  }
  tt.return
}

// CHECK-LABEL: disjoint_remsi_loop_carried_cf
// Next-iteration hazard after scf-to-cf lowering:
//   read_i  = phase_i % 3
//   write_i = (phase_i + 1) % 3
//   phase_{i+1} = phase_i + 1
// Dynamic index comparisons are disabled across the cf backedge, so the
// carried write cannot be proven disjoint from read_{i+1}.
tt.func @disjoint_remsi_loop_carried_cf(%cst: tensor<128x128xf16, #AL>, %ub: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c3_i32 = arith.constant 3 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable>

  // CHECK: cf.br
  %res = scf.for %i = %c0_i32 to %ub step %c1_i32 iter_args(%phase = %c0_i32) -> (i32) : i32 {
    %r_idx = arith.remsi %phase, %c3_i32 : i32
    %r_view = ttg.memdesc_index %alloc[%r_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    %load = ttg.local_load %r_view : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #AL>

    %w_sum = arith.addi %phase, %c1_i32 : i32
    %w_idx = arith.remsi %w_sum, %c3_i32 : i32
    %w_view = ttg.memdesc_index %alloc[%w_idx] : !ttg.memdesc<3x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
    // CHECK: ttg.local_store
    ttg.local_store %cst, %w_view : tensor<128x128xf16, #AL> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

    %next_phase = arith.addi %phase, %c1_i32 : i32
    scf.yield %next_phase : i32
  }
  tt.return
}

// CHECK-LABEL: must_barrier_remsi_loop_carried_future_disjoint_cf
// Future-precision case after scf-to-cf lowering. The current analysis
// invalidates dynamic indices across the cf backedge, so it still requires a
// conservative barrier before the read.
tt.func @must_barrier_remsi_loop_carried_future_disjoint_cf(%cst: tensor<128x128xf16, #AL>, %ub: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c4_i32 = arith.constant 4 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<4x128x128xf16, #shared, #smem, mutable>

  // CHECK: cf.br
  %res = scf.for %i = %c0_i32 to %ub step %c1_i32 iter_args(%phase = %c0_i32) -> (i32) : i32 {
    %r_idx = arith.remsi %phase, %c4_i32 : i32
    %r_view = ttg.memdesc_index %alloc[%r_idx] : !ttg.memdesc<4x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    %load = ttg.local_load %r_view : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #AL>

    %w_sum = arith.addi %phase, %c1_i32 : i32
    %w_idx = arith.remsi %w_sum, %c4_i32 : i32
    %w_view = ttg.memdesc_index %alloc[%w_idx] : !ttg.memdesc<4x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
    // CHECK: ttg.local_store
    ttg.local_store %cst, %w_view : tensor<128x128xf16, #AL> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>

    %next_phase = arith.addi %phase, %c2_i32 : i32
    scf.yield %next_phase : i32
  }
  tt.return
}
}

// -----

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: no_barrier_between_async_loads
tt.func @no_barrier_between_async_loads(%A: !tt.ptr<f16>, %i: i32, %j: i32) {
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x32xf16, #shared, #smem, mutable>
  %tile_a = ttg.memdesc_index %alloc[%i] : !ttg.memdesc<2x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
  %tile_b = ttg.memdesc_index %alloc[%j] : !ttg.memdesc<2x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
  // CHECK: amdg.buffer_load_to_local
  // CHECK-NOT: ttg.barrier local
  // CHECK: amdg.buffer_load_to_local
  %async_a = amdg.buffer_load_to_local %A[%offset] into %tile_a : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
  %async_b = amdg.buffer_load_to_local %A[%offset] into %tile_b : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
  // CHECK: tt.return
  tt.return
}
}

// -----

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// Three-buffer pipelined loop
//   prologue: load buf[0]; load buf[1]
//   loop i:   load buf[i]; wait(2); j = (i+1)%3; read buf[j]; load buf[j]
// no barrier between async loads
// barrier before the first read after the async_wait
// barrier before the refill of the same buf
// CHECK-LABEL: no_barrier_between_async_loads_in_pipelined_loop
tt.func @no_barrier_between_async_loads_in_pipelined_loop(%A: !tt.ptr<f16>, %ub: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c3_i32 = arith.constant 3 : i32
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable>

  %s0 = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
  // CHECK: amdg.buffer_load_to_local
  // CHECK-NOT: ttg.barrier local
  %ld0 = amdg.buffer_load_to_local %A[%offset] into %s0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
  ttg.async_commit_group

  %s1 = ttg.memdesc_index %alloc[%c1_i32] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
  // CHECK: amdg.buffer_load_to_local
  // CHECK-NOT: ttg.barrier local
  %ld1 = amdg.buffer_load_to_local %A[%offset] into %s1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
  ttg.async_commit_group

  // CHECK: cf.br
  %res = scf.for %iv = %c0_i32 to %ub step %c1_i32 iter_args(%i = %c2_i32) -> (i32) : i32 {
    %si = ttg.memdesc_index %alloc[%i] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
    // CHECK: amdg.buffer_load_to_local
    %ldi = amdg.buffer_load_to_local %A[%offset] into %si : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
    ttg.async_commit_group

    // CHECK: ttg.async_wait
    // CHECK-NOT: ttg.barrier local
    ttg.async_wait {num = 2 : i32}

    %ip1 = arith.addi %i, %c1_i32 : i32
    %j = arith.remsi %ip1, %c3_i32 : i32
    %sj = ttg.memdesc_index %alloc[%j] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK: ttg.memdesc_index
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: amdg.buffer_load_to_local
    %v = ttg.local_load %sj : !ttg.memdesc<128x32xf16, #shared, #smem, mutable> -> tensor<128x32xf16, #AL>
    %ldj = amdg.buffer_load_to_local %A[%offset] into %sj : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
    ttg.async_commit_group

    scf.yield %j : i32
  }
  tt.return
}
}

// -----
#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: tdm_refill_after_synced_local_load
tt.func @tdm_refill_after_synced_local_load(%desc: !tt.tensordesc<128x128xf16, #shared>, %i: i32, %j: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c_pred = arith.constant 1 : i32
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x128xf16, #shared, #smem, mutable>
  %r = ttg.memdesc_index %alloc[%i] : !ttg.memdesc<2x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  %w = ttg.memdesc_index %alloc[%j] : !ttg.memdesc<2x128x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  %d = amdg.update_tensor_descriptor %desc add_offsets = [%c0_i32, %c0_i32] pred = %c_pred {clamp_bounds} : !tt.tensordesc<128x128xf16, #shared>
  // CHECK: amdg.async_tdm_copy_global_to_local
  %tok0 = amdg.async_tdm_copy_global_to_local %d into %r : !tt.tensordesc<128x128xf16, #shared> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  // CHECK: amdg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NOT: ttg.barrier local
  %wait = amdg.async_wait %tok0 {num_inst = 0 : i32}
  // CHECK: ttg.local_load
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
  %v = ttg.local_load %r token %wait : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> tensor<128x128xf16, #AL>
  %tok1 = amdg.async_tdm_copy_global_to_local %d into %w : !tt.tensordesc<128x128xf16, #shared> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  tt.return
}
}

// -----
#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// Same three-buffer loop as no_barrier_between_async_loads_in_pipelined_loop,
// except the local_load is synced through async_wait, as a pipelined kernel's
// is. The sync covers the read, not the refill of the same buffer that follows
// it, so the barrier before the refill must stay.
// CHECK-LABEL: pipelined_loop_refill_after_synced_local_load
tt.func @pipelined_loop_refill_after_synced_local_load(%A: !tt.ptr<f16>, %ub: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c3_i32 = arith.constant 3 : i32
  %offset = arith.constant dense<0> : tensor<128x32xi32, #AL>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable>

  %s0 = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
  // CHECK: amdg.buffer_load_to_local
  // CHECK-NOT: ttg.barrier local
  %ld0 = amdg.buffer_load_to_local %A[%offset] into %s0 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
  %cg0 = ttg.async_commit_group tokens %ld0

  %s1 = ttg.memdesc_index %alloc[%c1_i32] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
  // CHECK: amdg.buffer_load_to_local
  // CHECK-NOT: ttg.barrier local
  %ld1 = amdg.buffer_load_to_local %A[%offset] into %s1 : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
  %cg1 = ttg.async_commit_group tokens %ld1

  // CHECK: cf.br
  %res = scf.for %iv = %c0_i32 to %ub step %c1_i32 iter_args(%i = %c2_i32) -> (i32) : i32 {
    %si = ttg.memdesc_index %alloc[%i] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
    // CHECK: amdg.buffer_load_to_local
    %ldi = amdg.buffer_load_to_local %A[%offset] into %si : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
    %cgi = ttg.async_commit_group tokens %ldi

    // CHECK: ttg.async_wait
    // CHECK-NOT: ttg.barrier local
    %w = ttg.async_wait %cgi {num = 2 : i32}

    %ip1 = arith.addi %i, %c1_i32 : i32
    %j = arith.remsi %ip1, %c3_i32 : i32
    %sj = ttg.memdesc_index %alloc[%j] : !ttg.memdesc<3x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    // CHECK: ttg.memdesc_index
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: amdg.buffer_load_to_local
    %v = ttg.local_load %sj token %w : !ttg.memdesc<128x32xf16, #shared, #smem, mutable> -> tensor<128x32xf16, #AL>
    %ldj = amdg.buffer_load_to_local %A[%offset] into %sj : !tt.ptr<f16>[tensor<128x32xi32, #AL>] -> <128x32xf16, #shared, #smem, mutable>
    %cgj = ttg.async_commit_group tokens %ldj

    // CHECK-NOT: ttg.barrier local
    // CHECK: cf.br
    scf.yield %j : i32
  }
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A split workgroup barrier synchronizes accesses before its signal with
  // those after its wait. The TDM wait defers to the signal.
  // CHECK-LABEL: split_workgroup_barrier_orders_tdm_and_reads
  tt.func @split_workgroup_barrier_orders_tdm_and_reads(
      %a: !tt.tensordesc<64x64xf16, #shared>, %x: f32) -> f32 {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %load = amdg.async_tdm_copy_global_to_local %a into %buf : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: amdg.async_tdm_wait
    // CHECK-NEXT: amdg.workgroup_barrier_signal
    // CHECK-NEXT: arith.mulf
    // CHECK-NEXT: amdg.workgroup_barrier_wait
    // CHECK-NEXT: ttg.local_load
    // CHECK-NOT: ttg.barrier local
    // CHECK: amdg.workgroup_barrier_signal
    // CHECK-NEXT: amdg.workgroup_barrier_wait
    // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
    %wait = amdg.async_tdm_wait %load {num = 0 : i32}
    amdg.workgroup_barrier_signal
    %y = arith.mulf %x, %x : f32
    amdg.workgroup_barrier_wait
    %value = ttg.local_load %buf : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> tensor<64x64xf16, #blocked>
    amdg.workgroup_barrier_signal
    amdg.workgroup_barrier_wait
    %refill = amdg.async_tdm_copy_global_to_local %a into %buf : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return %y : f32
  }
}

// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: no_barrier_between_tdm_copies_with_mbarrier
// TDM copies that carry an mbarrier operand send an LDS atomic arrive on
// completion, so the mbarrier already orders them across the workgroup and a
// ttg.barrier between them synchronizes nothing.
tt.func @no_barrier_between_tdm_copies_with_mbarrier(
    %in: !tt.tensordesc<128x128xf16, #shared>,
    %out: !tt.tensordesc<128x128xf16, #shared>) {
  %c0_i32 = arith.constant 0 : i32
  %smem = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  amdg.init_barrier %bar, 8 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  // CHECK-NOT: ttg.barrier local
  // CHECK: amdg.async_tdm_copy_global_to_local
  %token = amdg.async_tdm_copy_global_to_local %in into %smem, barrier = %bar : !tt.tensordesc<128x128xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  // CHECK-NOT: ttg.barrier local
  // CHECK: amdg.wait_barrier
  amdg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  // CHECK-NOT: ttg.barrier local
  // CHECK: amdg.async_tdm_copy_local_to_global
  amdg.async_tdm_copy_local_to_global %out from %smem, barrier = %bar : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !tt.tensordesc<128x128xf16, #shared>
  // CHECK-NOT: ttg.barrier local
  // CHECK: tt.return
  tt.return
}
}

// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: must_barrier_tdm_copy_without_mbarrier
// The store carries no mbarrier operand, so it is not part of the mbarrier
// synchronization and the RAW on the tile is not covered by wait_barrier for
// accesses issued by other waves. The barrier must stay.
tt.func @must_barrier_tdm_copy_without_mbarrier(
    %in: !tt.tensordesc<128x128xf16, #shared>,
    %out: !tt.tensordesc<128x128xf16, #shared>) {
  %c0_i32 = arith.constant 0 : i32
  %smem = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  amdg.init_barrier %bar, 8 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  %token = amdg.async_tdm_copy_global_to_local %in into %smem, barrier = %bar : !tt.tensordesc<128x128xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  // CHECK: amdg.wait_barrier
  amdg.wait_barrier %bar, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: amdg.async_tdm_copy_local_to_global
  amdg.async_tdm_copy_local_to_global %out from %smem : !ttg.memdesc<128x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<128x128xf16, #shared>
  tt.return
}
}

// -----
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: no_barrier_tdm_mbarrier_in_loop
// Collective shape: load a tile, wait, fan it out to several descriptors, wait
// again at the back edge. Both the in-body RAW and the loop-carried WAR are
// ordered by the mbarriers, so no barrier is needed in the loop body.
tt.func @no_barrier_tdm_mbarrier_in_loop(
    %in: !tt.tensordesc<128x128xf16, #shared>,
    %o0: !tt.tensordesc<128x128xf16, #shared>,
    %o1: !tt.tensordesc<128x128xf16, #shared>,
    %ub: i32) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %smem = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
  %barL = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  %barS = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  // A TDM copy arrives once per warp, so the expected count is num-warps times
  // the number of copies on that barrier: one load on barL, two stores on barS.
  amdg.init_barrier %barL, 8 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  amdg.init_barrier %barS, 16 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
  // CHECK: cf.br
  scf.for %i = %c0_i32 to %ub step %c1_i32 : i32 {
    // CHECK-NOT: ttg.barrier local
    // CHECK: amdg.async_tdm_copy_global_to_local
    %t = amdg.async_tdm_copy_global_to_local %in into %smem, barrier = %barL : !tt.tensordesc<128x128xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
    amdg.wait_barrier %barL, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
    // CHECK: amdg.async_tdm_copy_local_to_global
    amdg.async_tdm_copy_local_to_global %o0 from %smem, barrier = %barS : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !tt.tensordesc<128x128xf16, #shared>
    amdg.async_tdm_copy_local_to_global %o1 from %smem, barrier = %barS : !ttg.memdesc<128x128xf16, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !tt.tensordesc<128x128xf16, #shared>
    amdg.wait_barrier %barS, %c0_i32 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK-NOT: ttg.barrier local
  }
  // CHECK: tt.return
  tt.return
}
}

// -----

// AMD membar keeps ttg.warp_predicate bodies opaque (see the TODO in
// AMDMembarAnalysis), so LDS accesses inside them add no barrier on either
// side; AMD kernels synchronize them themselves. NVIDIA membar walks in.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: warp_predicate_read_then_store
  // CHECK: ttg.barrier local
  // CHECK-NEXT: ttg.warp_predicate
  // CHECK-NOT: ttg.barrier
  // CHECK: ttg.local_store
  tt.func @warp_predicate_read_then_store(%pred: i1, %v: tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked> {
    %buf = ttg.local_alloc %v : (tensor<256xf32, #blocked>) -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    ttg.barrier local
    %r = ttg.warp_predicate %pred (%v) {
      %x = ttg.local_load %buf : !ttg.memdesc<256xf32, #shared, #smem, mutable> -> tensor<256xf32, #blocked>
      ttg.predicate_yield %x : tensor<256xf32, #blocked>
    } {wave_uniform} : (i1, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    ttg.local_store %v, %buf : tensor<256xf32, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    tt.return %r : tensor<256xf32, #blocked>
  }

  // CHECK-LABEL: warp_predicate_store_then_read
  // CHECK: ttg.local_store
  // CHECK-NEXT: ttg.warp_predicate
  // CHECK-NOT: ttg.barrier
  // CHECK: ttg.predicate_yield
  tt.func @warp_predicate_store_then_read(%pred: i1, %v: tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked> {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    ttg.local_store %v, %buf : tensor<256xf32, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
    %r = ttg.warp_predicate %pred (%v) {
      %x = ttg.local_load %buf : !ttg.memdesc<256xf32, #shared, #smem, mutable> -> tensor<256xf32, #blocked>
      ttg.predicate_yield %x : tensor<256xf32, #blocked>
    } {wave_uniform} : (i1, tensor<256xf32, #blocked>) -> tensor<256xf32, #blocked>
    tt.return %r : tensor<256xf32, #blocked>
  }
}

// -----

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  // A TDM wait before the use stops the search for an insertion point.
  // CHECK-LABEL: @schedule_mixed_waits
  tt.func @schedule_mixed_waits(%ptr: !tt.ptr<i32>) -> i32 {
    ttg.async_wait {num = 0 : i32}
    %loaded = tt.load %ptr : !tt.ptr<i32>
    // CHECK: tt.load
    // CHECK-NEXT: amdg.async_tdm_intrinsic_wait
    amdg.async_tdm_intrinsic_wait {count = 0 : i32}
    %sum = arith.addi %loaded, %loaded : i32
    // CHECK: arith.addi
    // CHECK-NEXT: ttg.barrier local
    ttg.barrier local
    tt.return %sum : i32
  }

  // Forwarded global-load results do not stop deferral at loop branches.
  // CHECK-LABEL: @schedule_loop_paths
  tt.func @schedule_loop_paths(%ptr: !tt.ptr<i32>, %condition: i1) -> i32 {
    %first = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 2 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.br
    cf.br ^header(%first : i32)
  ^header(%value: i32):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    // CHECK: ttg.barrier local
    // CHECK-NEXT: {{.*}} = tt.load
    ttg.barrier local
    %next = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 2 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.br
    cf.br ^header(%next : i32)
  ^exit:
    // CHECK: ttg.barrier local
    // CHECK-NEXT: tt.return
    ttg.barrier local
    tt.return %value : i32
  }

  // A join barrier also serves the path without a wait and must remain in place.
  // CHECK-LABEL: @schedule_uncovered_join
  tt.func @schedule_uncovered_join(%ptr: !tt.ptr<i32>, %condition: i1) -> i32 {
    cf.cond_br %condition, ^waiting, ^other
  ^waiting:
    ttg.async_wait {num = 0 : i32}
    %loaded = tt.load %ptr : !tt.ptr<i32>
    // CHECK: tt.load
    // CHECK-NEXT: cf.br
    cf.br ^join(%loaded : i32)
  ^other:
    %zero = arith.constant 0 : i32
    cf.br ^join(%zero : i32)
  ^join(%value: i32):
    // CHECK: arith.addi
    // CHECK-NEXT: ttg.barrier local
    %sum = arith.addi %value, %value : i32
    ttg.barrier local
    tt.return %sum : i32
  }

  // A loaded branch condition is still a use, even when also forwarded.
  // CHECK-LABEL: @schedule_branch_condition
  tt.func @schedule_branch_condition(%ptr: !tt.ptr<i1>) -> i1 {
    %condition = tt.load %ptr : !tt.ptr<i1>
    ttg.async_wait {num = 0 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.cond_br
    cf.cond_br %condition, ^left(%condition : i1), ^right(%condition : i1)
  ^left(%lhs: i1):
    // CHECK-NOT: ttg.barrier local
    ttg.barrier local
    tt.return %lhs : i1
  ^right(%rhs: i1):
    // CHECK-NOT: ttg.barrier local
    ttg.barrier local
    tt.return %rhs : i1
  }

  // Do not replace barriers when paths have different first uses.
  // CHECK-LABEL: @schedule_different_successor_uses
  tt.func @schedule_different_successor_uses(%ptr: !tt.ptr<i32>, %condition: i1) -> i32 {
    %loaded = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 0 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.cond_br
    cf.cond_br %condition, ^left(%loaded : i32), ^right(%loaded : i32)
  ^left(%lhs: i32):
    // CHECK: arith.addi
    // CHECK-NEXT: ttg.barrier local
    %sum = arith.addi %lhs, %lhs : i32
    ttg.barrier local
    tt.return %sum : i32
  ^right(%rhs: i32):
    // CHECK: arith.subi
    // CHECK-NEXT: ttg.barrier local
    %difference = arith.subi %rhs, %rhs : i32
    ttg.barrier local
    tt.return %difference : i32
  }

  // Preserve an older scale while advancing a new load into its loop argument.
  // Both entry and latch rendezvous must precede the possible register copies.
  // CHECK-LABEL: @schedule_scale_rotation
  tt.func @schedule_scale_rotation(%ptr: !tt.ptr<i32>, %condition: i1) -> i32 {
    %first = tt.load %ptr : !tt.ptr<i32>
    %second = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 2 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.br
    cf.br ^header(%first, %second : i32, i32)
  ^header(%older: i32, %newer: i32):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    // CHECK-NOT: ttg.barrier local
    ttg.barrier local
    %next = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 2 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.br
    cf.br ^header(%newer, %next : i32, i32)
  ^exit:
    // CHECK-NOT: ttg.barrier local
    ttg.barrier local
    tt.return %older : i32
  }

  // Both paths forward a load to the same block-argument use without crossing
  // shared-memory effects. Keep deferring through the branches to that use.
  // CHECK-LABEL: @schedule_common_successor_use
  tt.func @schedule_common_successor_use(%ptr: !tt.ptr<i32>, %condition: i1) -> i32 {
    %loaded = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 0 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.cond_br
    cf.cond_br %condition, ^left, ^right
  ^left:
    cf.br ^join(%loaded : i32)
  ^right:
    cf.br ^join(%loaded : i32)
  ^join(%value: i32):
    // CHECK: ttg.barrier local
    // CHECK-NEXT: {{.*}} = arith.addi
    %sum = arith.addi %value, %value : i32
    // CHECK-NOT: ttg.barrier local
    // CHECK: tt.return
    ttg.barrier local
    tt.return %sum : i32
  }

  // A path may loop without reaching the use, so keep the original barrier.
  // CHECK-LABEL: @schedule_cycle_before_use
  tt.func @schedule_cycle_before_use(%ptr: !tt.ptr<i32>, %condition: i1) -> i32 {
    %loaded = tt.load %ptr : !tt.ptr<i32>
    ttg.async_wait {num = 0 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.br
    cf.br ^loop
  ^loop:
    cf.cond_br %condition, ^loop, ^exit
  ^exit:
    // CHECK: arith.addi
    // CHECK-NEXT: ttg.barrier local
    %sum = arith.addi %loaded, %loaded : i32
    ttg.barrier local
    tt.return %sum : i32
  }

  // Finding a use is insufficient when another completion precedes the barrier.
  // CHECK-LABEL: @schedule_completion_after_use
  tt.func @schedule_completion_after_use(%ptr: !tt.ptr<i32>) -> i32 {
    ttg.async_wait {num = 0 : i32}
    %loaded = tt.load %ptr : !tt.ptr<i32>
    // CHECK: tt.load
    // CHECK-NEXT: {{.*}} = arith.addi
    %sum = arith.addi %loaded, %loaded : i32
    // CHECK-NEXT: amdg.async_tdm_intrinsic_wait
    amdg.async_tdm_intrinsic_wait {count = 0 : i32}
    // CHECK-NEXT: ttg.barrier local
    ttg.barrier local
    tt.return %sum : i32
  }
}

// -----

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

// The scheduler also moves a barrier inserted by Membar for a local load.
// CHECK-LABEL: @schedule_inserted_barrier
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func @schedule_inserted_barrier(%ptr: !tt.ptr<f16>) -> f16 {
    %ptrs = tt.splat %ptr : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #AL>
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %copy = ttg.async_copy_global_to_local %ptrs, %buffer : tensor<16x16x!tt.ptr<f16>, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %wait = ttg.async_wait %copy {num = 0 : i32}
    %loaded = tt.load %ptr : !tt.ptr<f16>
    // CHECK: ttg.async_wait
    // CHECK: tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = arith.addf
    %sum = arith.addf %loaded, %loaded : f16
    %tile = ttg.local_load %buffer token %wait : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    // CHECK-NOT: ttg.barrier local
    // CHECK: tt.return
    tt.return %sum : f16
  }
}

// -----

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
#A_SHARED = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

// Move the wait/store barrier before the arithmetic use, while retaining the
// store/load barrier needed by the subsequent load.
// CHECK-LABEL: @schedule_shared_effect_use
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func @schedule_shared_effect_use(%ptr: !tt.ptr<f16>) -> tensor<16x16xf16, #AL> {
    %ptrs = tt.splat %ptr : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>, #AL>
    %buffer = ttg.local_alloc : () -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    %loaded = tt.load %ptrs : tensor<16x16x!tt.ptr<f16>, #AL>
    ttg.async_wait {num = 0 : i32}
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = arith.addf
    %sum = arith.addf %loaded, %loaded : tensor<16x16xf16, #AL>
    // CHECK-NEXT: ttg.local_store
    ttg.local_store %sum, %buffer : tensor<16x16xf16, #AL> -> !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
    // CHECK-NEXT: ttg.barrier local
    ttg.barrier local
    %result = ttg.local_load %buffer : !ttg.memdesc<16x16xf16, #A_SHARED, #ttg.shared_memory, mutable> -> tensor<16x16xf16, #AL>
    tt.return %result : tensor<16x16xf16, #AL>
  }
}

// -----

#cross = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @completion_scope_shared_global_read(
tt.func @completion_scope_shared_global_read(%desc: !tt.tensordesc<512xf32>, %bias: !tt.ptr<f32>) -> tensor<512xf32, #cross> {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<512xf32, #shared, #smem, mutable>
  %copy = amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<512xf32> -> !ttg.memdesc<512xf32, #shared, #smem, mutable>
  // CHECK: amdg.async_tdm_intrinsic_wait
  // CHECK-NEXT: {{.*}} = tt.load
  // CHECK: ttg.barrier local
  // CHECK-NEXT: {{.*}} = ttg.local_load
  %wait = amdg.async_tdm_intrinsic_wait %copy {amdg.completion_scope = "shared", count = 0 : i32}
  %sum = tt.load %bias : !tt.ptr<f32>
  %v = ttg.local_load %buf token %wait : !ttg.memdesc<512xf32, #shared, #smem, mutable> -> tensor<512xf32, #cross>
  %bcast = tt.splat %sum : f32 -> tensor<512xf32, #cross>
  %result = arith.addf %v, %bcast : tensor<512xf32, #cross>
  tt.return %result : tensor<512xf32, #cross>
}
}

// -----

#cross = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @completion_scope_all_global_read(
tt.func @completion_scope_all_global_read(%desc: !tt.tensordesc<512xf32>, %bias: !tt.ptr<f32>) -> tensor<512xf32, #cross> {
  %buf = ttg.local_alloc : () -> !ttg.memdesc<512xf32, #shared, #smem, mutable>
  %copy = amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<512xf32> -> !ttg.memdesc<512xf32, #shared, #smem, mutable>
  // CHECK: amdg.async_tdm_intrinsic_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}} = tt.load
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.local_load
  %wait = amdg.async_tdm_intrinsic_wait %copy {amdg.completion_scope = "all", count = 0 : i32}
  %sum = tt.load %bias : !tt.ptr<f32>
  %v = ttg.local_load %buf token %wait : !ttg.memdesc<512xf32, #shared, #smem, mutable> -> tensor<512xf32, #cross>
  %bcast = tt.splat %sum : f32 -> tensor<512xf32, #cross>
  %result = arith.addf %v, %bcast : tensor<512xf32, #cross>
  tt.return %result : tensor<512xf32, #cross>
}
}

// -----

#own = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#cross = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @completion_scope_retained_ttg_wait(
tt.func @completion_scope_retained_ttg_wait(%ptr: !tt.ptr<f32>, %bias: !tt.ptr<f32>) -> tensor<512xf32, #cross> {
  %offsets = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32, #own>
  %buf = ttg.local_alloc : () -> !ttg.memdesc<512xf32, #shared, #smem, mutable>
  %copy = amdg.buffer_load_to_local %ptr[%offsets] into %buf : !tt.ptr<f32>[tensor<512xi32, #own>] -> <512xf32, #shared, #smem, mutable>
  %group = ttg.async_commit_group tokens %copy
  // CHECK: ttg.async_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}} = tt.load
  // CHECK-NOT: ttg.barrier local
  // CHECK: ttg.local_load
  %wait = ttg.async_wait %group {amdg.completion_scope = "all", num = 0 : i32}
  %sum = tt.load %bias : !tt.ptr<f32>
  %v = ttg.local_load %buf token %wait : !ttg.memdesc<512xf32, #shared, #smem, mutable> -> tensor<512xf32, #cross>
  %bcast = tt.splat %sum : f32 -> tensor<512xf32, #cross>
  %result = arith.addf %v, %bcast : tensor<512xf32, #cross>
  tt.return %result : tensor<512xf32, #cross>
}
}
