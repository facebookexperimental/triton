// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory -test-print-membar | FileCheck %s
// RUN: triton-opt %s -split-input-file --convert-scf-to-cf --allocate-shared-memory -test-print-membar -test-print-membar | FileCheck %s
// RUN: triton-opt %s -split-input-file --allocate-shared-memory -test-print-membar | FileCheck %s --check-prefix=SCF

#AL = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @async_store_wait
tt.func @async_store_wait(%arg: tensor<32x16xf16, #AL>) {
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  // CHECK: async_tma_store_wait
  ttng.async_tma_store_wait {pendings = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_store
  ttg.local_store %arg, %alloc : tensor<32x16xf16, #AL> -> !ttg.memdesc<32x16xf16, #A_SHARED, #ttg.shared_memory, mutable>
  tt.return
}
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @warpgroup_wait_followed_by_cta_barrier
tt.func @warpgroup_wait_followed_by_cta_barrier(%acc: tensor<256xf32, #blocked>, %value: i32) {
  %c1 = arith.constant 1 : i32
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: arith.addi
  // CHECK-NEXT: ttg.barrier local
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  %next = arith.addi %value, %c1 : i32
  ttg.barrier local
  tt.return
}

// CHECK-LABEL: @warpgroup_wait_followed_by_barrier_expect
tt.func @warpgroup_wait_followed_by_barrier_expect(%acc: tensor<256xf32, #blocked>, %value: i32) {
  %true = arith.constant true
  %c1 = arith.constant 1 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: arith.addi
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  %next = arith.addi %value, %c1 : i32
  ttng.barrier_expect %barrier, 8, %true : !ttg.memdesc<1xi64, #shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @warpgroup_wait_before_memory_effect
tt.func @warpgroup_wait_before_memory_effect(%acc: tensor<256xf32, #blocked>) {
  %allocation = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_store
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  ttg.local_store %acc, %allocation : tensor<256xf32, #blocked> -> !ttg.memdesc<256xf32, #shared, #smem, mutable>
  ttg.barrier local
  tt.return
}

// CHECK-LABEL: @warpgroup_wait_before_barrier_invalidation
tt.func @warpgroup_wait_before_barrier_invalidation(%acc: tensor<256xf32, #blocked>) {
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
  // CHECK: ttng.warp_group_dot_wait {{.*}} {pendings = 0 : i32}
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  %wait = ttng.warp_group_dot_wait %acc {pendings = 0 : i32} : tensor<256xf32, #blocked>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #shared, #smem, mutable>
  tt.return
}
}

// -----

#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#load = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#tma_shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// CHECK-LABEL: @wait_then_arrive_barrier
tt.func @wait_then_arrive_barrier(%phase: i32) {
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @arrive_then_wait_barrier
tt.func @arrive_then_wait_barrier() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.tc_gen5_commit
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.tc_gen5_commit %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// A wait does not publish unrelated shared writes.
// CHECK-LABEL: @waits_preserve_shared_writes
tt.func @waits_preserve_shared_writes(%data: tensor<128xi32, #blocked>) -> tensor<128xi32, #load> {
  %c0 = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttg.local_alloc %{{.*}}
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  %mem = ttg.local_alloc %data : (tensor<128xi32, #blocked>) -> !ttg.memdesc<128xi32, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %result = ttg.local_load %mem : !ttg.memdesc<128xi32, #barrier_shared, #smem, mutable> -> tensor<128xi32, #load>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return %result : tensor<128xi32, #load>
}

// CHECK-LABEL: @clc_then_wait
tt.func @clc_then_wait(%desc: !tt.tensordesc<16x64xf16, #tma_shared>) -> i128 {
  %c0 = arith.constant 0 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %response = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>
  %payload = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.init_barrier %barrier, 2 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 2064, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.tc_gen5_commit
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.clc_try_cancel
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}ttng.clc_load_result
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  ttng.tc_gen5_commit %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %payload, %barrier, %true : !tt.tensordesc<16x64xf16, #tma_shared>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.clc_try_cancel %response, %barrier : !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 deps %response, %payload : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  %result = ttng.clc_load_result %response : !ttg.memdesc<2xi64, #barrier_shared, #smem, mutable> -> i128
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return %result : i128
}

// CHECK-LABEL: @async_copy_arrive_then_wait_barrier
tt.func @async_copy_arrive_then_wait_barrier() {
  %phase = arith.constant 0 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.init_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_copy_mbarrier_arrive
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  // Expect contributes one arrival, followed by one async arrival per thread.
  ttng.init_barrier %barrier, 129 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_copy_mbarrier_arrive %barrier {noIncrement} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @incrementing_arrive_before_tma
tt.func @incrementing_arrive_before_tma(%desc: !tt.tensordesc<16x64xf16, #tma_shared>) {
  %c0 = arith.constant 0 : i32
  %true = arith.constant true
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %payload = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %barrier, 2048, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // Register every thread before the TMA completion can finish this phase.
  // CHECK: ttng.async_copy_mbarrier_arrive
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  ttng.async_copy_mbarrier_arrive %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %payload, %barrier, %true : !tt.tensordesc<16x64xf16, #tma_shared>, !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 deps %payload : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>, !ttg.memdesc<16x64xf16, #tma_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// CHECK-LABEL: @incrementing_async_copy_arrive_then_wait_barrier
tt.func @incrementing_async_copy_arrive_then_wait_barrier() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // Polling phase 0 may overlap phase-1 registration; completing phase 1 may not.
  // CHECK: ttng.async_copy_mbarrier_arrive
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  ttng.async_copy_mbarrier_arrive %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %barrier, %c1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// Distinct descriptors of the same barrier need no extra rendezvous.
// CHECK-LABEL: @arrive_then_wait_barrier_alias
tt.func @arrive_then_wait_barrier_alias() {
  %phase = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %alias = ttg.memdesc_subslice %barrier [0] : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %alias, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// SCF-LABEL: @arrive_then_wait_nested
tt.func @arrive_then_wait_nested(%pred: i1) {
  %phase = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // SCF: scf.if
  // SCF-NEXT: ttng.wait_barrier
  // SCF-NEXT: }
  scf.if %pred {
    ttng.wait_barrier %barrier, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  }
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// Batched expects use thread zero; invalidation can use another elected lane.
// The second expect must preserve the first barrier's pending write.
// CHECK-LABEL: @batched_expect_preserves_earlier_barrier
tt.func @batched_expect_preserves_earlier_barrier() {
  %true = arith.constant true
  %a = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %b = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.init_barrier [[A:%.*]], 1
  // CHECK-NEXT: ttng.init_barrier [[B:%.*]], 1
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect [[A]], 0,
  // CHECK-NEXT: ttng.barrier_expect [[B]], 0,
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier [[A]]
  // CHECK-NEXT: ttng.inval_barrier [[B]]
  ttng.init_barrier %a, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.init_barrier %b, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %a, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.barrier_expect %b, 0, %true : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %a : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.inval_barrier %b : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 18944 : i32} {
// An async-proxy read of one stage does not conflict with a generic-proxy write
// to a disjoint stage. The store wait still synchronizes subsequent accesses.
// CHECK-LABEL: @tma_store_disjoint_footprints
tt.func @tma_store_disjoint_footprints(%desc: !tt.tensordesc<64x64xf16, #shared>, %input: tensor<64x64xf16, #blocked>) -> tensor<64x64xf16, #blocked> {
  %c0 = arith.constant 0 : i32
  %allocation = ttg.local_alloc : () -> !ttg.memdesc<3x64x64xf16, #shared, #ttg.shared_memory, mutable>
  %low = ttg.memdesc_index %allocation[%c0] : !ttg.memdesc<3x64x64xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  %prefix = ttg.memdesc_subslice %allocation [2, 0, 0] : !ttg.memdesc<3x64x64xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<1x64x64xf16, #shared, #ttg.shared_memory, mutable, 3x64x64>
  %high = ttg.memdesc_index %prefix[%c0] : !ttg.memdesc<1x64x64xf16, #shared, #ttg.shared_memory, mutable, 3x64x64> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttg.local_store %input, %low : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttg.barrier local
  ttng.fence_async_shared {bCluster = false}
  // CHECK: ttng.async_tma_copy_local_to_global
  // CHECK-NEXT: ttg.local_store
  // CHECK-NEXT: ttng.async_tma_store_wait
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: {{.*}} = ttg.local_load
  ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %low : !tt.tensordesc<64x64xf16, #shared>, !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttg.local_store %input, %high : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.async_tma_store_wait {pendings = 0 : i32}
  %output = ttg.local_load %high : !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable> -> tensor<64x64xf16, #blocked>
  tt.return %output : tensor<64x64xf16, #blocked>
}

// CHECK-LABEL: tma_special_cases
tt.func @tma_special_cases(%arg1: !tt.tensordesc<256x64xf16, #shared>, %arg2: !tt.tensordesc<1x64xf16, #shared>) -> (tensor<256x64xf16, #blocked>){
  %true = arith.constant 1 : i1
  %cx = arith.constant dense<1> : tensor<32xi32>
  %c0 = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  %gather_alloc = ttg.local_alloc : () -> !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable>
  //      CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.init_barrier
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.init_barrier %barrier, 1 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.wait_barrier
  ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.local_load
  %t = ttg.local_load %alloc : !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable> -> tensor<256x64xf16, #blocked>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_tma_copy_global_to_local
  // CHECK-NEXT: ttng.wait_barrier
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: memdesc_subslice
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.barrier_expect
  // CHECK-NEXT: ttng.async_tma_gather
  // CHECK-NEXT: ttng.wait_barrier
  %view = ttg.memdesc_subslice %gather_alloc [0, 0]  : !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable>
  ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.async_tma_gather %arg2[%cx, %c0] %view, %barrier, %true : !tt.tensordesc<1x64xf16, #shared>, tensor<32xi32>, i32, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>, !ttg.memdesc<32x64xf16, #shared, #ttg.shared_memory, mutable>, i1
  ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.inval_barrier
  // CHECK-NEXT: ttng.inval_barrier
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  ttng.inval_barrier %barrier : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>

  tt.return %t : tensor<256x64xf16, #blocked>
}
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 18944 : i32} {
// CHECK-LABEL: tma_special_cases_cf
tt.func @tma_special_cases_cf(%arg1: !tt.tensordesc<256x64xf16, #shared>, %i1 : i1, %arg2: tensor<256x64xf16, #blocked>) -> (tensor<256x64xf16, #blocked>){
  %true = arith.constant 1 : i1
  %c0 = arith.constant 0 : i32
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  // CHECK: cf.cond_br
  scf.if %i1 {
    //  CHECK-NOT: ttg.barrier local
    //      CHECK: ttng.async_tma_copy_global_to_local
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.barrier_expect
    // CHECK-NEXT: ttng.wait_barrier
    // CHECK-NEXT: cf.br
    ttng.async_tma_copy_global_to_local %arg1[%c0, %c0] %alloc, %barrier, %true : !tt.tensordesc<256x64xf16, #shared>, !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
    ttng.barrier_expect %barrier, 49152, %true : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
    ttng.wait_barrier %barrier, %c0 : !ttg.memdesc<1xi64, #shared1, #ttg.shared_memory, mutable>
  } else {
    //  CHECK-NOT: ttg.barrier local
    //      CHECK: ttg.local_store
    // CHECK-NEXT: cf.br
    ttg.local_store %arg2, %alloc : tensor<256x64xf16, #blocked> -> !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable>
  }
  //      CHECK: ttg.barrier local
  // CHECK-NEXT: ttg.local_load
  %t = ttg.local_load %alloc : !ttg.memdesc<256x64xf16, #shared, #ttg.shared_memory, mutable> -> tensor<256x64xf16, #blocked>
  tt.return %t : tensor<256x64xf16, #blocked>
}
}

// -----

// Verify that init_barrier followed by inval_barrier on *different* constant
// indices of the same barrier array does NOT insert a spurious barrier.
// canSkipBarSync skips init_barrier + inval_barrier pairs since these mbarrier
// ops are single threaded and always synchronized wrt. each other.

#shared_bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 1024 : i32} {
// CHECK-LABEL: @no_barrier_between_different_index_init_inval
tt.func @no_barrier_between_different_index_init_inval() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %bars = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared_bar, #ttg.shared_memory, mutable>
  %bar0 = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<2xi64, #shared_bar, #ttg.shared_memory, mutable> -> !ttg.memdesc<1xi64, #shared_bar, #ttg.shared_memory, mutable>
  %bar1 = ttg.memdesc_index %bars[%c1] : !ttg.memdesc<2xi64, #shared_bar, #ttg.shared_memory, mutable> -> !ttg.memdesc<1xi64, #shared_bar, #ttg.shared_memory, mutable>
  //      CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.inval_barrier
  //  CHECK-NOT: ttg.barrier local
  //      CHECK: tt.return
  ttng.init_barrier %bar0, 1 : !ttg.memdesc<1xi64, #shared_bar, #ttg.shared_memory, mutable>
  ttng.inval_barrier %bar1 : !ttg.memdesc<1xi64, #shared_bar, #ttg.shared_memory, mutable>
  tt.return
}
}

// -----

// Verify that init_barrier followed by inval_barrier on the SAME index
// also does NOT insert a barrier, since canSkipBarSync skips all
// init_barrier + inval_barrier pairs.

#shared_bar_same = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 1024 : i32} {
// CHECK-LABEL: @no_barrier_between_same_index_init_inval
tt.func @no_barrier_between_same_index_init_inval() {
  %c0 = arith.constant 0 : i32
  %bars = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared_bar_same, #ttg.shared_memory, mutable>
  %bar0a = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<2xi64, #shared_bar_same, #ttg.shared_memory, mutable> -> !ttg.memdesc<1xi64, #shared_bar_same, #ttg.shared_memory, mutable>
  %bar0b = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<2xi64, #shared_bar_same, #ttg.shared_memory, mutable> -> !ttg.memdesc<1xi64, #shared_bar_same, #ttg.shared_memory, mutable>
  //      CHECK: ttng.init_barrier
  // CHECK-NEXT: ttng.inval_barrier
  ttng.init_barrier %bar0a, 1 : !ttg.memdesc<1xi64, #shared_bar_same, #ttg.shared_memory, mutable>
  ttng.inval_barrier %bar0b : !ttg.memdesc<1xi64, #shared_bar_same, #ttg.shared_memory, mutable>
  tt.return
}
}

// -----

// CHECK-LABEL: tmem_copy_after_alloc
#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 8}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem_scales = #ttng.tensor_memory_scales_encoding<>
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @tmem_copy_after_alloc(%arg0: tensor<1x2048xi8, #blocked>) {
    %phase = arith.constant 0 : i32
    %done = ttg.local_alloc : () -> !barrier
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.tc_gen5_commit
    ttng.init_barrier %done, 2 : !barrier
    ttng.tc_gen5_commit %done : !barrier
    // CHECK: local_alloc
    %0 = ttg.local_alloc %arg0 {allocation.offset = 53248 : i32} : (tensor<1x2048xi8, #blocked>) -> !ttg.memdesc<1x2048xi8, #shared, #smem>
    // CHECK: tmem_alloc
    %1 = ttng.tmem_alloc  {tensor_memory_col_offset = 256 : i32, tensor_memory_row_offset = 0 : i32} : () -> !ttg.memdesc<128x16xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    ttng.fence_async_shared {bCluster = false}
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttng.tmem_copy
    // CHECK-NEXT: ttng.tc_gen5_commit
    ttng.tmem_copy %0, %1 : !ttg.memdesc<1x2048xi8, #shared, #smem>, !ttg.memdesc<128x16xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    ttng.tc_gen5_commit %done : !barrier
    ttng.wait_barrier %done, %phase deps %0, %1 : !barrier, !ttg.memdesc<1x2048xi8, #shared, #smem>, !ttg.memdesc<128x16xi8, #tmem_scales, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

// Verify that a perThread arrive after a shared memory write does NOT get a
// ttg.barrier inserted before it. The perThread attribute opts out of the
// CTA-wide fence because each thread's program order guarantees its own SMEM
// ops complete before its arrive.

#shared_pt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked_pt = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED_pt = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 1024 : i32} {
// CHECK-LABEL: @no_barrier_before_perthread_arrive
tt.func @no_barrier_before_perthread_arrive(%arg: tensor<32x16xf16, #blocked_pt>) {
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x16xf16, #A_SHARED_pt, #ttg.shared_memory, mutable>
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_pt, #ttg.shared_memory, mutable>
  //      CHECK: ttg.local_store
  // CHECK-NEXT: ttng.arrive_barrier
  //  CHECK-NOT: ttg.barrier local
  //      CHECK: tt.return
  ttg.local_store %arg, %alloc : tensor<32x16xf16, #blocked_pt> -> !ttg.memdesc<32x16xf16, #A_SHARED_pt, #ttg.shared_memory, mutable>
  ttng.arrive_barrier %barrier, 1 {perThread} : !ttg.memdesc<1xi64, #shared_pt, #ttg.shared_memory, mutable>
  tt.return
}
}

// -----

// A regular arrive is scheduled centrally: membar inserts the CTA barrier
// before it (lowering no longer emits one).

#shared_reg = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked_reg = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#A_SHARED_reg = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 4, order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.shared = 1024 : i32} {
// CHECK-LABEL: @membar_before_regular_arrive
tt.func @membar_before_regular_arrive(%arg: tensor<32x16xf16, #blocked_reg>) {
  %alloc = ttg.local_alloc : () -> !ttg.memdesc<32x16xf16, #A_SHARED_reg, #ttg.shared_memory, mutable>
  %barrier = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared_reg, #ttg.shared_memory, mutable>
  //      CHECK: ttg.local_store
  // CHECK-NEXT: ttg.barrier local
  // CHECK-NEXT: ttng.arrive_barrier
  ttg.local_store %arg, %alloc : tensor<32x16xf16, #blocked_reg> -> !ttg.memdesc<32x16xf16, #A_SHARED_reg, #ttg.shared_memory, mutable>
  ttng.arrive_barrier %barrier, 1 : !ttg.memdesc<1xi64, #shared_reg, #ttg.shared_memory, mutable>
  tt.return
}

}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
  // CHECK-LABEL: @unused_integer_atomic_adds
  tt.func @unused_integer_atomic_adds(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>,
      %mask: tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked> {
    %zero = arith.constant dense<0> : tensor<128xi32, #blocked>
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: ttg.local_store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_load
    ttg.local_store %zero, %shared : tensor<128xi32, #blocked> -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    %first = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values, %mask {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xi32, #blocked>
    %third = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %final = ttg.local_load %shared : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> tensor<128xi32, #blocked>
    tt.return %final : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @first_atomic_result_used
  tt.func @first_atomic_result_used(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    %first = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return %first : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @second_atomic_result_used
  tt.func @second_atomic_result_used(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked> {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    %first = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return %second : tensor<128xi32, #blocked>
  }

  // CHECK-LABEL: @unused_commutative_integer_atomics
  tt.func @unused_commutative_integer_atomics(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw and
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw and
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw or
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw or
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw xor
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw xor
    // CHECK-NEXT: ttg.barrier local
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw max
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw max
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw min
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw min
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umax
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umax
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umin
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw umin
    %and0 = ttg.local_atomic_scatter_rmw and, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %and1 = ttg.local_atomic_scatter_rmw and, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %or0 = ttg.local_atomic_scatter_rmw or, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %or1 = ttg.local_atomic_scatter_rmw or, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %xor0 = ttg.local_atomic_scatter_rmw xor, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %xor1 = ttg.local_atomic_scatter_rmw xor, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %max0 = ttg.local_atomic_scatter_rmw max, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %max1 = ttg.local_atomic_scatter_rmw max, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %min0 = ttg.local_atomic_scatter_rmw min, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %min1 = ttg.local_atomic_scatter_rmw min, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umax0 = ttg.local_atomic_scatter_rmw umax, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umax1 = ttg.local_atomic_scatter_rmw umax, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umin0 = ttg.local_atomic_scatter_rmw umin, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %umin1 = ttg.local_atomic_scatter_rmw umin, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_mixed_integer_atomics
  tt.func @unused_mixed_integer_atomics(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw max
    %add = ttg.local_atomic_scatter_rmw add, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %max = ttg.local_atomic_scatter_rmw max, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_atomic_exchanges
  tt.func @unused_atomic_exchanges(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xi32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw exch
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw exch
    %first = ttg.local_atomic_scatter_rmw exch, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %second = ttg.local_atomic_scatter_rmw exch, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_mixed_width_integer_atomic_adds
  tt.func @unused_mixed_width_integer_atomic_adds(
      %indices32: tensor<128xi32, #blocked>,
      %values32: tensor<128xi32, #blocked>,
      %indices64: tensor<64xi32, #blocked>,
      %values64: tensor<64xi64, #blocked>) {
    %shared32 = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #shared, #smem, mutable>
    %shared64 = ttg.memdesc_reinterpret %shared32 : !ttg.memdesc<128xi32, #shared, #smem, mutable> -> !ttg.memdesc<64xi64, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw add
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw add
    %narrow = ttg.local_atomic_scatter_rmw add, %shared32[%indices32], %values32 {axis = 0 : i32} : (!ttg.memdesc<128xi32, #shared, #smem, mutable>, tensor<128xi32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xi32, #blocked>
    %wide = ttg.local_atomic_scatter_rmw add, %shared64[%indices64], %values64 {axis = 0 : i32} : (!ttg.memdesc<64xi64, #shared, #smem, mutable>, tensor<64xi64, #blocked>, tensor<64xi32, #blocked>) -> tensor<64xi64, #blocked>
    tt.return
  }

  // CHECK-LABEL: @unused_floating_atomic_adds
  tt.func @unused_floating_atomic_adds(
      %indices: tensor<128xi32, #blocked>,
      %values: tensor<128xf32, #blocked>) {
    %shared = ttg.local_alloc : () -> !ttg.memdesc<128xf32, #shared, #smem, mutable>
    // CHECK: {{.*}}ttg.local_atomic_scatter_rmw fadd
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}}ttg.local_atomic_scatter_rmw fadd
    %first = ttg.local_atomic_scatter_rmw fadd, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xf32, #shared, #smem, mutable>, tensor<128xf32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xf32, #blocked>
    %second = ttg.local_atomic_scatter_rmw fadd, %shared[%indices], %values {axis = 0 : i32} : (!ttg.memdesc<128xf32, #shared, #smem, mutable>, tensor<128xf32, #blocked>, tensor<128xi32, #blocked>) -> tensor<128xf32, #blocked>
    tt.return
  }
}

// -----

#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#cols = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // The conversion reuses capture storage. The second launch rendezvous
  // completes capture reads before the conversion starts writing its scratch.
  // CHECK-LABEL: @capture_scratch_reused_in_default
  tt.func @capture_scratch_reused_in_default(%ptr: !tt.ptr<i32>, %input: tensor<16x16xf32, #rows>) -> tensor<16x16xf32, #cols> {
    // CHECK: ttg.warp_specialize{{.*}}allocation.offset = [[CAPTURE:[0-9]+]]
    %result = ttg.warp_specialize(%ptr)
    default {
      // CHECK-NEXT: default {
      // CHECK-NEXT: {{.*}} = ttg.convert_layout{{.*}}allocation.offset = [[CAPTURE]]
      %converted = ttg.convert_layout %input : tensor<16x16xf32, #rows> -> tensor<16x16xf32, #cols>
      ttg.warp_yield %converted : tensor<16x16xf32, #cols>
    }
    partition0(%address: !tt.ptr<i32>) num_warps(4) {
      %value = tt.load %address : !tt.ptr<i32>
      ttg.warp_return
    } : (!tt.ptr<i32>) -> tensor<16x16xf32, #cols>
    tt.return %result : tensor<16x16xf32, #cols>
  }
}

// -----

#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32} {
// A three-slot mbarrier ring has no linear layout, but its accesses still cover
// only its own bytes: a wait on another barrier after an arrive on the ring
// needs no CTA barrier.
// CHECK-LABEL: @npot_barrier_ring_disjoint_from_other_barrier
tt.func @npot_barrier_ring_disjoint_from_other_barrier(%phase: i32) {
  %c0 = arith.constant 0 : i32
  %ring = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable>
  %other = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %slot = ttg.memdesc_index %ring[%c0] : !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  ttng.arrive_barrier %slot, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %other, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// A signal and wait on the same ring slot share the live barrier; no CTA
// rendezvous is inserted between them.
// CHECK-LABEL: @npot_barrier_ring_same_slot
tt.func @npot_barrier_ring_same_slot(%phase: i32) {
  %c0 = arith.constant 0 : i32
  %ring = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable>
  %slot = ttg.memdesc_index %ring[%c0] : !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  ttng.arrive_barrier %slot, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %slot, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}

// A slot picked at run time may be any slot of the ring, but signals and
// waits never need a CTA rendezvous between them, and waits on disjoint
// barriers are independent.
// CHECK-LABEL: @npot_barrier_ring_dynamic_slot
tt.func @npot_barrier_ring_dynamic_slot(%index: i32, %phase: i32) {
  %c0 = arith.constant 0 : i32
  %ring = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable>
  %other = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %any = ttg.memdesc_index %ring[%index] : !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %slot = ttg.memdesc_index %ring[%c0] : !ttg.memdesc<3xi64, #barrier_shared, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.arrive_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: ttng.wait_barrier
  ttng.arrive_barrier %any, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %other, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  ttng.wait_barrier %slot, %phase : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  tt.return
}
}

// -----

// Private functions model callable Gluon helpers. Their barrier arguments are
// initialized by callers; waits may complete groups issued by those callers.
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#cols = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
!barrier = !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>
!ptrs = tensor<128x!tt.ptr<i32>, #blocked>
!values = tensor<128xi32, #blocked>
!row_tile = tensor<16x16xf32, #rows>
!col_tile = tensor<16x16xf32, #cols>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Counter waits do not require known allocation origins.
  // CHECK-LABEL: @consecutive_waits_argument
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: tt.return
  tt.func private @consecutive_waits_argument(%barrier: !barrier, %phase: i32) {
    ttng.wait_barrier %barrier, %phase : !barrier
    ttng.wait_barrier %barrier, %phase : !barrier
    tt.return
  }

  // Same-thread publications share one rendezvous even with pure work and
  // runtime predicates between them. Each barrier starts with count one.
  // CHECK-LABEL: @same_thread_publications
  tt.func private @same_thread_publications(%ptr: !tt.ptr<i32>, %first: !barrier, %second: !barrier, %pred: i1) -> i32 {
    // CHECK: tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: arith.addi
    // CHECK-NEXT: ttng.barrier_expect
    %value = tt.load %ptr : !tt.ptr<i32>
    ttng.arrive_barrier %first, 1, %pred : !barrier
    %twice = arith.addi %value, %value : i32
    ttng.barrier_expect %second, 0, %pred : !barrier
    tt.return %twice : i32
  }

  // Fixed issuers in different function regions cannot share a rendezvous.
  // CHECK-LABEL: @callee_thread_publication
  tt.func private @callee_thread_publication(%done: !barrier) attributes {noinline = true} {
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // CHECK-LABEL: @call_thread_publications
  tt.func private @call_thread_publications(%first: !barrier, %second: !barrier, %third: !barrier) {
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.call @callee_thread_publication
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %first, 1 : !barrier
    tt.call @callee_thread_publication(%second) : (!barrier) -> ()
    ttng.arrive_barrier %third, 1 : !barrier
    tt.return
  }

  // Reads need completion before handing storage back, just as writes need
  // publication before handing their results to another partition.
  // CHECK-LABEL: @global_reads_and_writes
  tt.func private @global_reads_and_writes(%src: !ptrs, %dst: !ptrs, %read_done: !barrier, %write_done: !barrier) {
    // CHECK: tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    %value = tt.load %src : !ptrs
    ttng.arrive_barrier %read_done, 1 : !barrier
    tt.store %dst, %value : !ptrs
    ttng.arrive_barrier %write_done, 1 : !barrier
    tt.return
  }

  // A global read leaves the wait pending. Finish it on every thread before
  // the store can notify a peer that advances the barrier's phase.
  // CHECK-LABEL: @mbarrier_wait_before_global_notification
  tt.func private @mbarrier_wait_before_global_notification(%ready: !barrier, %phase: i32, %src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) {
    // CHECK: ttng.wait_barrier
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.store
    ttng.wait_barrier %ready, %phase : !barrier
    %value = tt.load %src : !tt.ptr<i32>
    tt.store %dst, %value : !tt.ptr<i32>
    tt.return
  }

  // Prints and asserts cannot notify a peer. Under a thread-zero branch, a
  // barrier would deadlock.
  // CHECK-LABEL: @mbarrier_wait_before_print
  tt.func private @mbarrier_wait_before_print(%ready: !barrier, %phase: i32, %value: i32, %thread0: i1) {
    // CHECK: ttng.wait_barrier
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.print
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.assert
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    ttng.wait_barrier %ready, %phase : !barrier
    scf.if %thread0 {
      tt.print " value: " {hex = false, isSigned = array<i32: 1>} : %value : i32
      tt.assert %thread0, "assert text" : i1
    }
    tt.return
  }

  // Publish an external completion before entering the loop, so its first
  // load does not acquire a rendezvous on every iteration or on the exit path.
  // CHECK-LABEL: @completion_before_loop
  tt.func private @completion_before_loop(%desc: !tt.ptr<i8>, %src: !tt.ptr<i32>, %count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    // CHECK: ttng.tensormap_fenceproxy_acquire
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.load
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
    %sum = scf.for %i = %zero to %count step %one iter_args(%sum = %zero) -> (i32) : i32 {
      %ptr = tt.addptr %src, %i : !tt.ptr<i32>, i32
      %value = tt.load %ptr : !tt.ptr<i32>
      %next = arith.addi %sum, %value : i32
      scf.yield %next : i32
    }
    tt.return %sum : i32
  }

  // A completion produced inside the loop still needs a rendezvous in each
  // iteration, after the acquire and before its following memory demand.
  // CHECK-LABEL: @completion_inside_loop
  tt.func private @completion_inside_loop(%desc: !tt.ptr<i8>, %src: !tt.ptr<i32>, %count: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    // CHECK: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: ttng.tensormap_fenceproxy_acquire
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    %sum = scf.for %i = %zero to %count step %one iter_args(%sum = %zero) -> (i32) : i32 {
      %ptr = tt.addptr %src, %i : !tt.ptr<i32>, i32
      ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
      %value = tt.load %ptr : !tt.ptr<i32>
      %next = arith.addi %sum, %value : i32
      scf.yield %next : i32
    }
    tt.return %sum : i32
  }

  // Shared-copy completion can overlap independent global reads in a loop.
  // Keep its rendezvous at the later publication.
  // CHECK-LABEL: @shared_completion_before_global_loop
  tt.func private @shared_completion_before_global_loop(%src: !tt.ptr<i32>, %count: i32, %done: !barrier) -> i32 {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.load
    // CHECK-NOT: ttg.barrier
    // CHECK: cf.br
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttg.async_wait {num = 0 : i32}
    %sum = scf.for %i = %zero to %count step %one iter_args(%sum = %zero) -> (i32) : i32 {
      %ptr = tt.addptr %src, %i : !tt.ptr<i32>, i32
      %value = tt.load %ptr : !tt.ptr<i32>
      %next = arith.addi %sum, %value : i32
      scf.yield %next : i32
    }
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return %sum : i32
  }

  // Read-only bulk waits complete shared-source reads; independent global
  // reads can overlap, but publication still waits for every thread.
  // CHECK-LABEL: @readonly_tma_wait_before_global_read
  tt.func private @readonly_tma_wait_before_global_read(%src: !tt.ptr<i32>, %done: !barrier) -> i32 {
    // CHECK: ttng.async_tma_store_wait
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    %value = tt.load %src : !tt.ptr<i32>
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return %value : i32
  }

  // A full bulk wait can publish global writes to a following global read.
  // CHECK-LABEL: @full_tma_wait_before_global_read
  tt.func private @full_tma_wait_before_global_read(%src: !tt.ptr<i32>) -> i32 {
    // CHECK: ttng.async_tma_store_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: {{.*}} = tt.load
    ttng.async_tma_store_wait {pendings = 0 : i32}
    %value = tt.load %src : !tt.ptr<i32>
    tt.return %value : i32
  }

  // Each thread can fence its own completed copies before all threads
  // rendezvous for publication.
  // CHECK-LABEL: @async_wait_through_proxy_fence
  tt.func private @async_wait_through_proxy_fence(%done: !barrier) {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttg.async_wait {num = 0 : i32}
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // The fence itself must finish on every thread before one thread publishes.
  // CHECK-LABEL: @proxy_fence_before_publication
  tt.func private @proxy_fence_before_publication(%done: !barrier) {
    // CHECK: ttng.fence_async_shared
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.fence_async_shared {bCluster = false}
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // Completion-only operations can publish together, but return cannot leave
  // their completion visible to only the issuing threads.
  // CHECK-LABEL: @completion_batch_at_return
  tt.func private @completion_batch_at_return(%desc: !tt.ptr<i8>) {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.tensormap_fenceproxy_acquire
    // CHECK-NEXT: ttng.async_tma_store_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.return
    ttg.async_wait {num = 0 : i32}
    ttng.tensormap_fenceproxy_acquire %desc : !tt.ptr<i8>
    ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
    tt.return
  }

  // Liveness dependencies and global reads do not consume a shared completion.
  // Keep it pending through the acquire and the load until the return.
  // CHECK-LABEL: @completion_before_wait_dependencies
  tt.func private @completion_before_wait_dependencies(%ready: !barrier, %payload: !ttg.memdesc<128xi32, #bar, #ttg.shared_memory, mutable>, %phase: i32, %ptr: !tt.ptr<i32>) -> i32 {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.wait_barrier {{.*}} deps
    // CHECK-NEXT: {{.*}} = tt.load
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.return
    ttg.async_wait {num = 0 : i32}
    ttng.wait_barrier %ready, %phase deps %payload : !barrier, !ttg.memdesc<128xi32, #bar, #ttg.shared_memory, mutable>
    %value = tt.load %ptr : !tt.ptr<i32>
    tt.return %value : i32
  }

  // The conversion's interior barrier follows its initial scratch writes.
  // Its final scratch reads also need ordering before the subsequent arrive.
  // CHECK-LABEL: @completion_before_scratch
  tt.func private @completion_before_scratch(%input: !row_tile, %done: !barrier) -> !col_tile {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.convert_layout
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttg.async_wait {num = 0 : i32}
    %converted = ttg.convert_layout %input : !row_tile -> !col_tile
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return %converted : !col_tile
  }

  // A completion on just one incoming path is still a demand at the join.
  // CHECK-LABEL: @completion_through_cfg_join
  tt.func private @completion_through_cfg_join(%pred: i1, %dst: !ptrs, %value: !values) {
    cf.cond_br %pred, ^wait, ^skip
  ^wait:
    // CHECK: ttg.async_wait
    // CHECK-NEXT: cf.br
    ttg.async_wait {num = 0 : i32}
    cf.br ^join
  ^skip:
    cf.br ^join
  ^join:
    // CHECK: ttg.barrier local
    // CHECK-NEXT: tt.store
    tt.store %dst, %value : !ptrs
    tt.return
  }

  // Each barrier starts with count one.
  // CHECK-LABEL: @same_issuer_through_cfg_join
  tt.func private @same_issuer_through_cfg_join(%pred: i1, %first: !barrier, %second: !barrier, %done: !barrier) {
    cf.cond_br %pred, ^first, ^second
  ^first:
    ttng.arrive_barrier %first, 1 : !barrier
    cf.br ^join
  ^second:
    ttng.arrive_barrier %second, 1 : !barrier
    cf.br ^join
  ^join:
    // CHECK: cf.br ^[[JOIN:bb[0-9]+]]
    // CHECK: ^[[JOIN]]:
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // The load remains pending when joined with a fixed-thread publication.
  // CHECK-LABEL: @mixed_issuers_through_cfg_join
  tt.func private @mixed_issuers_through_cfg_join(%pred: i1, %src: !tt.ptr<i32>, %first: !barrier, %done: !barrier) {
    cf.cond_br %pred, ^read, ^publish
  ^read:
    // CHECK: tt.load
    // CHECK-NEXT: cf.br
    %value = tt.load %src : !tt.ptr<i32>
    cf.br ^join
  ^publish:
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: cf.br
    ttng.arrive_barrier %first, 1 : !barrier
    cf.br ^join
  ^join:
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttng.arrive_barrier %done, 1 : !barrier
    tt.return
  }

  // The preheader is synchronized, but iteration two follows a global store.
  // The caller initializes the barrier with count two for this two-trip loop.
  // CHECK-LABEL: @release_after_backedge
  tt.func private @release_after_backedge(%done: !barrier, %dst: !ptrs, %value: !values) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    ttg.barrier local
    // CHECK: cf.br ^[[LOOP:bb[0-9]+]]
    cf.br ^loop(%zero : i32)
    // CHECK: ^[[LOOP]](
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
  ^loop(%iteration: i32):
    ttng.arrive_barrier %done, 1 : !barrier
    tt.store %dst, %value : !ptrs
    %next = arith.addi %iteration, %one : i32
    %again = arith.cmpi slt, %next, %two : i32
    cf.cond_br %again, ^loop(%next : i32), ^exit
  ^exit:
    tt.return
  }

  // Capture writes must follow completion, and each partition has its own
  // completion/publication state. The two destination pointers are disjoint.
  // CHECK-LABEL: @partition_scopes
  tt.func @partition_scopes(%default_ptr: !tt.ptr<i32>, %worker_ptr: !tt.ptr<i32>) {
    %one = arith.constant 1 : i32
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.warp_specialize
    ttg.async_wait {num = 0 : i32}
    ttg.warp_specialize(%worker_ptr)
    default {
      // CHECK: default {
      // CHECK-NEXT: ttg.async_wait
      // CHECK-NEXT: ttg.async_wait
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: tt.store
      ttg.async_wait {num = 0 : i32}
      ttg.async_wait {num = 0 : i32}
      tt.store %default_ptr, %one : !tt.ptr<i32>
      ttg.warp_yield
    }
    partition0(%ptr: !tt.ptr<i32>) num_warps(4) {
      %two = arith.constant 2 : i32
      // CHECK: partition0
      // CHECK: ttg.async_wait
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: tt.store
      ttg.async_wait {num = 0 : i32}
      tt.store %ptr, %two : !tt.ptr<i32>
      ttg.warp_return
    } : (!tt.ptr<i32>) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[1]]}>
#store_layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0], CGALayout = [[0]]}>
#payload_layout = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0], CGALayout = [[0]]}>
!barrier = !ttg.memdesc<2xi64, #bar, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 2 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Complete-tx updates commute, and the wait completes both generic stores.
  // CHECK-LABEL: @async_store_payload
  // CHECK: ttng.async_shared_store
  // CHECK-NEXT: ttng.async_shared_store
  // CHECK-NEXT: ttng.wait_barrier
  // CHECK-NEXT: {{.*}}ttg.local_load
  // CHECK-NEXT: {{.*}}ttg.local_load
  tt.func @async_store_payload(%data: tensor<128xi32, #store_layout>) -> tensor<128xi32, #store_layout> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %barrier = ttg.local_alloc : () -> !barrier
    %first = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>
    %second = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>
    ttng.init_barrier %barrier, 1 : !barrier
    ttng.barrier_expect %barrier, 1024, %true : !barrier
    ttng.async_shared_store %data, %first, %barrier : tensor<128xi32, #store_layout> -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>, !barrier
    ttng.async_shared_store %data, %second, %barrier : tensor<128xi32, #store_layout> -> !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>, !barrier
    ttng.wait_barrier %barrier, %c0 deps %first, %second : !barrier, !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>, !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable>
    %a = ttg.local_load %first : !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable> -> tensor<128xi32, #store_layout>
    %b = ttg.local_load %second : !ttg.memdesc<128xi32, #payload_layout, #ttg.shared_memory, mutable> -> tensor<128xi32, #store_layout>
    %result = arith.addi %a, %b : tensor<128xi32, #store_layout>
    ttng.inval_barrier %barrier : !barrier
    tt.return %result : tensor<128xi32, #store_layout>
  }

  // CHECK-LABEL: @arrive_then_wait_barrier_multicta
  tt.func @arrive_then_wait_barrier_multicta() {
    %phase = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !barrier
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttng.cluster_barrier
    // CHECK-NEXT: ttng.arrive_barrier {{.*}} {fromCTA = 0 : i32}
    // CHECK-NEXT: ttng.wait_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.inval_barrier
    ttng.init_barrier %barrier, 1 : !barrier
    ttng.cluster_barrier
    ttng.arrive_barrier %barrier, 1 {fromCTA = 0 : i32} : !barrier
    ttng.wait_barrier %barrier, %phase : !barrier
    ttng.inval_barrier %barrier : !barrier
    tt.return
  }

  // A relaxed cluster rendezvous preserves pending work. A global read can pass
  // a shared completion, but the later publication needs a CTA rendezvous.
  // CHECK-LABEL: @relaxed_cluster_preserves_thread_state
  tt.func private @relaxed_cluster_preserves_thread_state(%src: !tt.ptr<i32>, %read_done: !barrier, %next_done: !barrier) -> i32 {
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
    // CHECK-NEXT: tt.load
    // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: ttng.cluster_barrier {relaxed = true}
    // CHECK-NEXT: ttng.arrive_barrier
    // CHECK-NEXT: tt.return
    ttg.async_wait {num = 0 : i32}
    ttng.cluster_barrier {relaxed = true}
    %value = tt.load %src : !tt.ptr<i32>
    ttng.cluster_barrier {relaxed = true}
    ttng.arrive_barrier %read_done, 1 : !barrier
    ttng.cluster_barrier {relaxed = true}
    ttng.arrive_barrier %next_done, 1 : !barrier
    tt.return %value : i32
  }

  // Nonidentity routing has an unknown issuer set and cannot share the
  // surrounding fixed-thread publications' rendezvous.
  // CHECK-LABEL: @different_issuers
  tt.func private @different_issuers(%barrier: !barrier) attributes {noinline = true} {
    // CHECK: ttng.arrive_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier {{.*}} {fromCTA = 0 : i32}
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.arrive_barrier %barrier, 1 : !barrier
    ttng.arrive_barrier %barrier, 1 {fromCTA = 0 : i32} : !barrier
    ttng.arrive_barrier %barrier, 1 : !barrier
    tt.return
  }

  // A callee's entry publication demand orders the caller's prior effects.
  // Each local barrier receives three arrivals, including the routed arrival.
  // CHECK-LABEL: @call_publication
  tt.func @call_publication() {
    %phase = arith.constant 0 : i32
    %barrier = ttg.local_alloc : () -> !barrier
    ttng.init_barrier %barrier, 3 : !barrier
    // CHECK: ttg.async_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: tt.call @different_issuers
    ttg.async_wait {num = 0 : i32}
    tt.call @different_issuers(%barrier) : (!barrier) -> ()
    ttng.wait_barrier %barrier, %phase : !barrier
    ttng.inval_barrier %barrier : !barrier
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#warp = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
!lhs = !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
!rhs = !ttg.memdesc<128x128xf16, #shared1, #smem, mutable>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!scratch = !ttg.memdesc<32xi32, #bar, #smem, mutable>
!desc = !tt.tensordesc<128x128xf16, #shared>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // MMAs and commits issue from one elected lane of warp zero, so a commit
  // needs no rendezvous after the MMAs it tracks. Their election, like a TMA
  // copy's, waits for every lane, which in a single-warp partition also
  // finishes pending waits. A thread-zero arrive or a wider partition still
  // needs a barrier, and so do shared writes, because the election does not
  // order memory.
  // CHECK-LABEL: @elected_issue_after_waits
  tt.func @elected_issue_after_waits(%acc: !acc, %desc: !desc, %phase: i32) {
    %lhs = ttg.local_alloc : () -> !lhs
    %payload = ttg.local_alloc : () -> !lhs
    %rhs = ttg.local_alloc : () -> !rhs
    %ready = ttg.local_alloc : () -> !barrier
    %done = ttg.local_alloc : () -> !barrier
    %scratch = ttg.local_alloc : () -> !scratch
    ttg.warp_specialize(%ready, %done, %lhs, %rhs, %acc, %scratch, %desc, %payload, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %d: !barrier, %a: !lhs, %b: !rhs, %c: !acc, %s: !scratch, %t: !desc, %l: !lhs, %p: i32) num_warps(1) {
      %true = arith.constant true
      %c0 = arith.constant 0 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttng.tc_gen5_mma
      // CHECK-NEXT: ttng.tc_gen5_mma
      // CHECK-NEXT: ttng.tc_gen5_commit
      // CHECK-NEXT: ttng.async_tma_copy_global_to_local
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.arrive_barrier
      ttng.wait_barrier %r, %p : !barrier
      ttng.tc_gen5_mma %a, %b, %c, %true, %true {is_async} : !lhs, !rhs, !acc
      ttng.tc_gen5_mma %a, %b, %c, %true, %true, %d[%true] {is_async} : !lhs, !rhs, !acc, !barrier
      ttng.tc_gen5_commit %d : !barrier
      ttng.async_tma_copy_global_to_local %t[%c0, %c0] %l, %r, %true : !desc, !barrier -> !lhs
      ttng.arrive_barrier %d, 1 : !barrier
      ttg.warp_return
    }
    partition1(%r: !barrier, %d: !barrier, %a: !lhs, %b: !rhs, %c: !acc, %s: !scratch, %t: !desc, %l: !lhs, %p: i32) num_warps(4) {
      %true = arith.constant true
      // CHECK: partition1
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.tc_gen5_mma
      // CHECK-NEXT: ttng.tc_gen5_commit
      ttng.wait_barrier %r, %p : !barrier
      ttng.tc_gen5_mma %a, %b, %c, %true, %true {is_async} : !lhs, !rhs, !acc
      ttng.tc_gen5_commit %d : !barrier
      ttg.warp_return
    }
    partition2(%r: !barrier, %d: !barrier, %a: !lhs, %b: !rhs, %c: !acc, %s: !scratch, %t: !desc, %l: !lhs, %p: i32) num_warps(1) {
      %zero = arith.constant dense<0> : tensor<32xi32, #warp>
      // CHECK: partition2
      // CHECK: ttg.local_store
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.tc_gen5_commit
      ttg.local_store %zero, %s : tensor<32xi32, #warp> -> !scratch
      ttng.tc_gen5_commit %d : !barrier
      ttg.warp_return
    } : (!barrier, !barrier, !lhs, !rhs, !acc, !scratch, !desc, !lhs, i32) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#rows = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#vec = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
!lhs = !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
!rhs = !ttg.memdesc<128x128xf16, #shared1, #smem, mutable>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!alpha = !ttg.memdesc<128xf32, #bar, #smem, mutable>
!response = !ttg.memdesc<1xui128, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Weak shared and tensor memory stores cannot release a peer, and a named
  // barrier completes only after every warp arrives, so neither needs pending
  // waits finished. A leader arrive still does. Reading a CLC response does
  // not notify a peer either. In a single-warp partition, a proxy fence or a
  // thread-zero arrive needs no barrier before an elected MMA.
  // CHECK-LABEL: @notifications_after_waits
  tt.func @notifications_after_waits(%acc: !acc, %phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    %done = ttg.local_alloc : () -> !barrier
    %alpha = ttg.local_alloc : () -> !alpha
    %lhs = ttg.local_alloc : () -> !lhs
    %rhs = ttg.local_alloc : () -> !rhs
    %response = ttg.local_alloc : () -> !response
    ttg.warp_specialize(%ready, %done, %alpha, %acc, %lhs, %rhs, %response, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %d: !barrier, %s: !alpha, %c: !acc, %a: !lhs, %b: !rhs, %q: !response, %p: i32) num_warps(4) {
      %true = arith.constant true
      %c12 = arith.constant 12 : i32
      %c256 = arith.constant 256 : i32
      %id = ttng.user_named_barrier_id %c12 : i32
      %scale = arith.constant dense<1.0> : tensor<128xf32, #vec>
      %probs = arith.constant dense<0.0> : tensor<128x128xf32, #rows>
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.local_store
      // CHECK-NEXT: ttng.arrive_barrier_named
      // CHECK-NEXT: ttng.tmem_store
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.arrive_barrier
      ttng.wait_barrier %r, %p : !barrier
      ttg.local_store %scale, %s : tensor<128xf32, #vec> -> !alpha
      ttng.arrive_barrier_named %id, %c256 : !ttng.named_barrier_id, i32
      ttng.tmem_store %probs, %c, %true : tensor<128x128xf32, #rows> -> !acc
      ttng.arrive_barrier %d, 1 : !barrier
      ttg.warp_return
    }
    partition1(%r: !barrier, %d: !barrier, %s: !alpha, %c: !acc, %a: !lhs, %b: !rhs, %q: !response, %p: i32) num_warps(1) {
      %true = arith.constant true
      // CHECK: partition1
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttng.fence_async_shared
      // CHECK-NEXT: ttng.tc_gen5_mma
      // CHECK-NEXT: ttng.clc_query_cancel
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.arrive_barrier
      // CHECK-NEXT: ttng.tc_gen5_mma
      ttng.wait_barrier %r, %p : !barrier
      ttng.fence_async_shared {bCluster = true}
      ttng.tc_gen5_mma %a, %b, %c, %true, %true, %d[%true] {is_async} : !lhs, !rhs, !acc, !barrier
      %x, %y, %z = ttng.clc_query_cancel %q : (!response) -> (i32, i32, i32)
      ttng.arrive_barrier %r, 1 : !barrier
      ttng.tc_gen5_mma %a, %b, %c, %true, %true, %d[%true] {is_async} : !lhs, !rhs, !acc, !barrier
      ttg.warp_return
    } : (!barrier, !barrier, !alpha, !acc, !lhs, !rhs, !response, i32) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#vec = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
!lhs = !ttg.memdesc<128x128xf16, #shared, #smem, mutable>
!rhs = !ttg.memdesc<128x128xf16, #shared1, #smem, mutable>
!acc = !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
!scratch = !ttg.memdesc<128xi32, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Warp zero's elected lane initializes the barrier and issues the MMA, but
  // every warp waits on the barrier. Publish the initialization before the
  // MMA, which is modeled as completing every earlier access.
  // CHECK-LABEL: @init_before_mma_completion
  tt.func @init_before_mma_completion(%acc: !acc) {
    %true = arith.constant true
    %c0 = arith.constant 0 : i32
    %lhs = ttg.local_alloc : () -> !lhs
    %rhs = ttg.local_alloc : () -> !rhs
    %bar = ttg.local_alloc : () -> !barrier
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.tc_gen5_mma
    // CHECK-NEXT: ttng.wait_barrier
    ttng.init_barrier %bar, 1 : !barrier
    ttng.tc_gen5_mma %lhs, %rhs, %acc, %true, %true, %bar[%true] {is_async} : !lhs, !rhs, !acc, !barrier
    ttng.wait_barrier %bar, %c0 : !barrier
    tt.return
  }

  // Every thread arrives on a warp barrier, so all of them must observe its
  // initialization first.
  // CHECK-LABEL: @init_before_perthread_arrive
  tt.func @init_before_perthread_arrive() {
    %c0 = arith.constant 0 : i32
    %bar = ttg.local_alloc : () -> !barrier
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier
    ttng.init_barrier %bar, 128 : !barrier
    ttng.arrive_barrier %bar, 1 {perThread} : !barrier
    ttng.wait_barrier %bar, %c0 : !barrier
    tt.return
  }

  // A predicated per-thread arrive does not publish the stores of threads that
  // skip it. A constant-true predicate does not skip any thread.
  // CHECK-LABEL: @predicated_perthread_arrive
  tt.func @predicated_perthread_arrive(%pred: i1) {
    %true = arith.constant true
    %value = arith.constant dense<0> : tensor<128xi32, #vec>
    %buf0 = ttg.local_alloc : () -> !scratch
    %buf1 = ttg.local_alloc : () -> !scratch
    %bar = ttg.local_alloc : () -> !barrier
    ttng.init_barrier %bar, 128 : !barrier
    ttg.barrier local
    // CHECK: ttg.local_store
    // CHECK-NEXT: ttng.arrive_barrier {{.*}}, %true {perThread}
    // CHECK-NEXT: ttg.local_store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttng.arrive_barrier {{.*}}, %{{.*}} {perThread}
    ttg.local_store %value, %buf0 : tensor<128xi32, #vec> -> !scratch
    ttng.arrive_barrier %bar, 1, %true {perThread} : !barrier
    ttg.local_store %value, %buf1 : tensor<128xi32, #vec> -> !scratch
    ttng.arrive_barrier %bar, 1, %pred {perThread} : !barrier
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#vec = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
!scratch = !ttg.memdesc<128xi32, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A store can release a peer, so every thread finishes the pending wait
  // first. Only thread zero takes the branch, so the barrier goes before it.
  // A uniform branch keeps the barrier at the store.
  // CHECK-LABEL: @wait_before_divergent_notification
  // SCF-LABEL: @wait_before_divergent_notification
  tt.func @wait_before_divergent_notification(%ptr: !tt.ptr<i32>, %flag: i1, %phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    %buf = ttg.local_alloc : () -> !scratch
    ttg.warp_specialize(%ready, %buf, %ptr, %flag, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %b: !scratch, %p: !tt.ptr<i32>, %f: i1, %ph: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %value = arith.constant dense<0> : tensor<128xi32, #vec>
      %tid = gpu.thread_id x
      %tid_i32 = arith.index_cast %tid : index to i32
      %thread0 = arith.cmpi eq, %tid_i32, %c0 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.local_store
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      // SCF: partition0
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.local_store
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: scf.if
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      ttg.local_store %value, %b : tensor<128xi32, #vec> -> !scratch
      scf.if %thread0 {
        tt.store %p, %c1 : !tt.ptr<i32>
      }
      ttg.warp_return
    }
    partition1(%r: !barrier, %b: !scratch, %p: !tt.ptr<i32>, %f: i1, %ph: i32) num_warps(4) {
      %c1 = arith.constant 1 : i32
      %value = arith.constant dense<0> : tensor<128xi32, #vec>
      // CHECK: partition1
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.local_store
      // CHECK-NEXT: cf.cond_br
      // CHECK: ttg.barrier local
      // CHECK-NEXT: tt.store
      // SCF: partition1
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.local_store
      // SCF-NEXT: scf.if
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      ttg.local_store %value, %b : tensor<128xi32, #vec> -> !scratch
      scf.if %f {
        tt.store %p, %c1 : !tt.ptr<i32>
      }
      ttg.warp_return
    }
    partition2(%r: !barrier, %b: !scratch, %p: !tt.ptr<i32>, %f: i1, %ph: i32) num_warps(1) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %lane = gpu.lane_id
      %lane_i32 = arith.index_cast %lane : index to i32
      %lane0 = arith.cmpi eq, %lane_i32, %c0 : i32
      // CHECK: partition2
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      // SCF: partition2
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: scf.if
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      scf.if %lane0 {
        tt.store %p, %c1 : !tt.ptr<i32>
      }
      ttg.warp_return
    } : (!barrier, !scratch, !tt.ptr<i32>, i1, i32) -> ()
    tt.return
  }

  // Prints and asserts do not read shared memory or notify a peer, so a
  // pending completion does not put a barrier before them.
  // CHECK-LABEL: @completion_before_divergent_print
  // SCF-LABEL: @completion_before_divergent_print
  tt.func @completion_before_divergent_print(%value: i32) {
    %c0 = arith.constant 0 : i32
    %tid = gpu.thread_id x
    %tid_i32 = arith.index_cast %tid : index to i32
    %thread0 = arith.cmpi eq, %tid_i32, %c0 : i32
    // CHECK: ttng.async_tma_store_wait
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.print
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.assert
    // SCF: ttng.async_tma_store_wait
    // SCF-NEXT: scf.if
    // SCF-NEXT: tt.print
    // SCF-NEXT: tt.assert
    ttng.async_tma_store_wait {pendings = 0 : i32}
    scf.if %thread0 {
      tt.print " value: " {hex = false, isSigned = array<i32: 1>} : %value : i32
      tt.assert %thread0, "assert text" : i1
    }
    tt.return
  }

  // A named barrier is a rendezvous of the region only if every thread of the
  // region reaches it. Under a thread-dependent branch, finish the pending
  // wait before the branch.
  // CHECK-LABEL: @wait_before_divergent_named_barrier
  // SCF-LABEL: @wait_before_divergent_named_barrier
  tt.func @wait_before_divergent_named_barrier(%phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    %done = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %done, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %d: !barrier, %ph: i32) num_warps(4) {
      %c12 = arith.constant 12 : i32
      %c64 = arith.constant 64 : i32
      %c128 = arith.constant 128 : i32
      %id = ttng.user_named_barrier_id %c12 : i32
      %tid = gpu.thread_id x
      %tid_i32 = arith.index_cast %tid : index to i32
      %low = arith.cmpi slt, %tid_i32, %c64 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // SCF: partition0
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: scf.if
      ttng.wait_barrier %r, %ph : !barrier
      scf.if %low {
        ttng.arrive_barrier_named %id, %c128 : !ttng.named_barrier_id, i32
      } else {
        ttng.wait_barrier_named %id, %c128 : !ttng.named_barrier_id, i32
      }
      ttng.arrive_barrier %d, 1 : !barrier
      ttg.warp_return
    } : (!barrier, !barrier, i32) -> ()
    tt.return
  }

  // A thread-dependent branch at the top of a loop condition is not the loop
  // exit branch.
  // CHECK-LABEL: @wait_before_divergent_branch_in_loop_header
  tt.func @wait_before_divergent_branch_in_loop_header(%ptr: !tt.ptr<i32>, %n: i32, %phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %ptr, %n, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: !tt.ptr<i32>, %count: i32, %ph: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %tid = gpu.thread_id x
      %tid_i32 = arith.index_cast %tid : index to i32
      %thread0 = arith.cmpi eq, %tid_i32, %c0 : i32
      ttng.wait_barrier %r, %ph : !barrier
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      %result = scf.while (%i = %c0) : (i32) -> i32 {
        scf.if %thread0 {
          tt.store %p, %i : !tt.ptr<i32>
        }
        %more = arith.cmpi slt, %i, %count : i32
        scf.condition(%more) %i : i32
      } do {
      ^bb0(%j: i32):
        %next = arith.addi %j, %c1 : i32
        scf.yield %next : i32
      }
      ttg.warp_return
    } : (!barrier, !tt.ptr<i32>, i32, i32) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#vec = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
!scratch = !ttg.memdesc<128xi32, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Every thread finishes a completion before the store, a thread-zero arrive
  // publishes every thread's stores, and every thread observes a barrier
  // initialization before its arrival. Synchronize before each thread-dependent
  // branch, not inside it.
  // CHECK-LABEL: @sync_before_divergent_branches
  // SCF-LABEL: @sync_before_divergent_branches
  tt.func @sync_before_divergent_branches(%ptr: !tt.ptr<i32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c64 = arith.constant 64 : i32
    %value = arith.constant dense<0> : tensor<128xi32, #vec>
    %buf = ttg.local_alloc : () -> !scratch
    %bar = ttg.local_alloc : () -> !barrier
    %tid = gpu.thread_id x
    %tid_i32 = arith.index_cast %tid : index to i32
    %thread0 = arith.cmpi eq, %tid_i32, %c0 : i32
    %low = arith.cmpi slt, %tid_i32, %c64 : i32
    // CHECK: ttng.async_tma_store_wait
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.cond_br
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.store
    // SCF: ttng.async_tma_store_wait
    // SCF-NEXT: ttg.barrier local
    // SCF-NEXT: scf.if
    // SCF-NEXT: tt.store
    ttng.async_tma_store_wait {pendings = 0 : i32}
    scf.if %thread0 {
      tt.store %ptr, %c1 : !tt.ptr<i32>
    }
    // CHECK: ttg.local_store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.cond_br
    // CHECK-NOT: ttg.barrier
    // CHECK: ttng.arrive_barrier
    // SCF: ttg.local_store
    // SCF-NEXT: ttg.barrier local
    // SCF-NEXT: scf.if
    // SCF-NEXT: ttng.arrive_barrier
    ttg.local_store %value, %buf : tensor<128xi32, #vec> -> !scratch
    scf.if %thread0 {
      ttng.arrive_barrier %bar, 1 : !barrier
    }
    // CHECK: ttng.init_barrier
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: cf.cond_br
    // CHECK-NOT: ttg.barrier
    // CHECK: ttng.arrive_barrier {{.*}} {perThread}
    // SCF: ttng.init_barrier
    // SCF-NEXT: ttg.barrier local
    // SCF-NEXT: scf.if
    // SCF-NEXT: ttng.arrive_barrier {{.*}} {perThread}
    ttng.init_barrier %bar, 64 : !barrier
    scf.if %low {
      ttng.arrive_barrier %bar, 1 {perThread} : !barrier
    }
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Canonicalization threads the empty merge block of an if at the end of a
  // loop body into the loop header. The branch that is left still skips the
  // store for every thread but thread zero, so the barrier that the store
  // needs after the wait goes before the branch.
  // CHECK-LABEL: @divergent_branch_to_loop_header
  // SCF-LABEL: @divergent_branch_to_loop_header
  tt.func public @divergent_branch_to_loop_header(%ptr: !tt.ptr<i32>, %n: i32, %phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %ptr, %n, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: !tt.ptr<i32>, %count: i32, %ph: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %tid = gpu.thread_id x
      %tid_i32 = arith.index_cast %tid : index to i32
      %thread0 = arith.cmpi eq, %tid_i32, %c0 : i32
      cf.br ^header(%c0 : i32)
    ^header(%i: i32):
      %more = arith.cmpi slt, %i, %count : i32
      cf.cond_br %more, ^body, ^exit
    ^body:
      %next = arith.addi %i, %c1 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      // SCF: partition0
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: cf.cond_br
      // SCF-NOT: ttg.barrier
      // SCF: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      cf.cond_br %thread0, ^store, ^header(%next : i32)
    ^store:
      tt.store %p, %i : !tt.ptr<i32>
      cf.br ^header(%next : i32)
    ^exit:
      ttg.warp_return
    } : (!barrier, !tt.ptr<i32>, i32, i32) -> ()
    tt.return
  }

  // A uniform branch to the header can keep the barrier on the path that
  // needs it.
  // CHECK-LABEL: @uniform_branch_to_loop_header
  // SCF-LABEL: @uniform_branch_to_loop_header
  tt.func public @uniform_branch_to_loop_header(%ptr: !tt.ptr<i32>, %n: i32, %phase: i32, %flag: i1) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %ptr, %n, %phase, %flag)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: !tt.ptr<i32>, %count: i32, %ph: i32, %f: i1) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      cf.br ^header(%c0 : i32)
    ^header(%i: i32):
      %more = arith.cmpi slt, %i, %count : i32
      cf.cond_br %more, ^body, ^exit
    ^body:
      %next = arith.addi %i, %c1 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: cf.cond_br
      // CHECK: ttg.barrier local
      // CHECK-NEXT: tt.store
      // SCF: partition0
      // SCF: ttng.wait_barrier
      // SCF-NEXT: cf.cond_br
      // SCF: ttg.barrier local
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      cf.cond_br %f, ^store, ^header(%next : i32)
    ^store:
      tt.store %p, %i : !tt.ptr<i32>
      cf.br ^header(%next : i32)
    ^exit:
      ttg.warp_return
    } : (!barrier, !tt.ptr<i32>, i32, i32, i1) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#vec = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#smem = #ttg.shared_memory
!barrier = !ttg.memdesc<1xi64, #bar, #smem, mutable>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A warp vote or ballot is the same in every lane of a warp but can differ
  // between warps, so the warps whose vote is false skip what a branch on it
  // guards. Synchronize before the branch, not inside it.
  // CHECK-LABEL: @sync_before_warp_vote_branches
  // SCF-LABEL: @sync_before_warp_vote_branches
  tt.func public @sync_before_warp_vote_branches(%ptr: !tt.ptr<i32>, %phase: i32, %limit: tensor<128xi32, #vec>) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %ptr, %phase, %limit)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: !tt.ptr<i32>, %ph: i32, %lim: tensor<128xi32, #vec>) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %all_lanes = arith.constant -1 : i32
      %rows = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #vec>
      %pred = arith.cmpi slt, %rows, %lim : tensor<128xi32, #vec>
      %any = ttg.warp_vote %pred "any" : tensor<128xi1, #vec> -> i1
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      // SCF: partition0
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: scf.if
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      scf.if %any {
        tt.store %p, %c1 : !tt.ptr<i32>
      }
      %odd = arith.cmpi ne, %ph, %c0 : i32
      %mask = ttng.vote_ballot_sync %all_lanes, %odd : i1 -> i32
      %has_lane = arith.cmpi ne, %mask, %c0 : i32
      // CHECK: ttng.vote_ballot_sync
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      // SCF: ttng.vote_ballot_sync
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: scf.if
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      scf.if %has_lane {
        tt.store %p, %c0 : !tt.ptr<i32>
      }
      ttg.warp_return
    } : (!barrier, !tt.ptr<i32>, i32, tensor<128xi32, #vec>) -> ()
    tt.return
  }
}

// -----

#store_layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#store_layout_x2 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#rows = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#lane_copies = #ttg.slice<{dim = 1, parent = #rows}>
#register_copies = #ttg.linear<{register = [[0]], lane = [[1], [2], [4], [8], [16]], warp = [[32], [64]], block = []}>
#store_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!store_buf = !ttg.memdesc<128xf32, #store_shared, #ttg.shared_memory, mutable>
!store_bufs = !ttg.memdesc<2x128xf32, #store_shared, #ttg.shared_memory, mutable>
!small_buf = !ttg.memdesc<32xf32, #store_shared, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // Every execution of one register-to-shared store writes each address from
  // the same thread. Into a view fixed for the whole kernel, the next
  // iteration's write needs no rendezvous.
  // CHECK-LABEL: @repeated_local_store
  tt.func @repeated_local_store(%value: tensor<128xf32, #store_layout>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !store_buf
    // CHECK-NOT: ttg.barrier
    // CHECK: ttg.local_store
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    scf.for %i = %zero to %count step %one : i32 {
      ttg.local_store %value, %buf : tensor<128xf32, #store_layout> -> !store_buf
    }
    tt.return
  }

  // Two stores with different layouts map an address to different threads.
  // CHECK-LABEL: @alternating_local_stores
  tt.func @alternating_local_stores(%a: tensor<128xf32, #store_layout>, %b: tensor<128xf32, #store_layout_x2>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !store_buf
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_store %{{.*}} : tensor<128xf32, #{{.*}}> -> !ttg.memdesc
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.local_store
    scf.for %i = %zero to %count step %one : i32 {
      ttg.local_store %a, %buf : tensor<128xf32, #store_layout> -> !store_buf
      ttg.local_store %b, %buf : tensor<128xf32, #store_layout_x2> -> !store_buf
    }
    tt.return
  }

  // A device function can be called with different views, so its repeated
  // store keeps the rendezvous.
  // CHECK-LABEL: @repeated_local_store_device
  tt.func private @repeated_local_store_device(%value: tensor<128xf32, #store_layout>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !store_buf
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_store
    scf.for %i = %zero to %count step %one : i32 {
      ttg.local_store %value, %buf : tensor<128xf32, #store_layout> -> !store_buf
    }
    tt.return
  }

  // A view computed inside the loop is not proven fixed.
  // CHECK-LABEL: @repeated_local_store_view_in_loop
  tt.func @repeated_local_store_view_in_loop(%value: tensor<128xf32, #store_layout>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %bufs = ttg.local_alloc : () -> !ttg.memdesc<1x128xf32, #store_shared, #ttg.shared_memory, mutable>
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_store
    scf.for %i = %zero to %count step %one : i32 {
      %view = ttg.memdesc_index %bufs[%zero] : !ttg.memdesc<1x128xf32, #store_shared, #ttg.shared_memory, mutable> -> !store_buf
      ttg.local_store %value, %view : tensor<128xf32, #store_layout> -> !store_buf
    }
    tt.return
  }

  // Only the barrier between two executions of one store is dropped. A load in
  // another layout reads what other threads wrote, so it still waits for the
  // store, and the next store still waits for the load.
  // CHECK-LABEL: @repeated_local_store_then_load
  tt.func @repeated_local_store_then_load(%value: tensor<128xf32, #store_layout>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %init = arith.constant dense<0.0> : tensor<128xf32, #store_layout_x2>
    %buf = ttg.local_alloc : () -> !store_buf
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_store
    // CHECK-NEXT: ttg.barrier local
    // CHECK-NEXT: ttg.local_load
    %sum = scf.for %i = %zero to %count step %one iter_args(%acc = %init) -> (tensor<128xf32, #store_layout_x2>) : i32 {
      ttg.local_store %value, %buf : tensor<128xf32, #store_layout> -> !store_buf
      %x = ttg.local_load %buf : !store_buf -> tensor<128xf32, #store_layout_x2>
      %next = arith.addf %acc, %x : tensor<128xf32, #store_layout_x2>
      scf.yield %next : tensor<128xf32, #store_layout_x2>
    }
    tt.return
  }

  // A view computed at the top of a warp-specialized region is fixed for that
  // region, as in the FA kernels. Both the default region and a partition
  // qualify.
  // CHECK-LABEL: @repeated_local_store_warp_specialize
  tt.func @repeated_local_store_warp_specialize(%count: i32) {
    %bufs = ttg.local_alloc : () -> !store_bufs
    // CHECK: default
    // CHECK-NOT: ttg.barrier
    // CHECK: ttg.local_store
    // CHECK-NOT: ttg.barrier
    // CHECK: partition0
    // CHECK-NOT: ttg.barrier
    // CHECK: ttg.local_store
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    ttg.warp_specialize(%bufs, %count)
    default {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %value = arith.constant dense<1.0> : tensor<128xf32, #store_layout>
      %view = ttg.memdesc_index %bufs[%zero] : !store_bufs -> !store_buf
      scf.for %i = %zero to %count step %one : i32 {
        ttg.local_store %value, %view : tensor<128xf32, #store_layout> -> !store_buf
      }
      ttg.warp_yield
    }
    partition0(%b: !store_bufs, %n: i32) num_warps(4) {
      %zero = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %value = arith.constant dense<2.0> : tensor<128xf32, #store_layout>
      %view = ttg.memdesc_index %b[%one] : !store_bufs -> !store_buf
      scf.for %i = %zero to %n step %one : i32 {
        ttg.local_store %value, %view : tensor<128xf32, #store_layout> -> !store_buf
      }
      ttg.warp_return
    } : (!store_bufs, i32) -> ()
    tt.return
  }

  // Every thread that holds a copy of an element writes it. One warp's write
  // from an earlier execution can land after another warp's write from a
  // later one, so the barrier stays.
  // CHECK-LABEL: @repeated_local_store_copies_in_warps
  tt.func @repeated_local_store_copies_in_warps(%value: tensor<32xf32, #store_layout>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !small_buf
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_store
    scf.for %i = %zero to %count step %one : i32 {
      ttg.local_store %value, %buf : tensor<32xf32, #store_layout> -> !small_buf
    }
    tt.return
  }

  // The same holds for copies in different lanes of one warp.
  // CHECK-LABEL: @repeated_local_store_copies_in_lanes
  tt.func @repeated_local_store_copies_in_lanes(%value: tensor<32xf32, #lane_copies>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !small_buf
    // CHECK: ttg.barrier local
    // CHECK-NEXT: ttg.local_store
    scf.for %i = %zero to %count step %one : i32 {
      ttg.local_store %value, %buf : tensor<32xf32, #lane_copies> -> !small_buf
    }
    tt.return
  }

  // Copies that one thread holds are stored once, by that thread.
  // CHECK-LABEL: @repeated_local_store_copies_in_registers
  tt.func @repeated_local_store_copies_in_registers(%value: tensor<128xf32, #register_copies>, %count: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !store_buf
    // CHECK-NOT: ttg.barrier
    // CHECK: ttg.local_store
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    scf.for %i = %zero to %count step %one : i32 {
      ttg.local_store %value, %buf : tensor<128xf32, #register_copies> -> !store_buf
    }
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!barrier = !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A named barrier that counts fewer threads than its region can complete
  // before some of them leave an earlier wait, so the wait still needs a
  // rendezvous before it.
  // CHECK-LABEL: @partial_named_barrier_after_wait
  tt.func @partial_named_barrier_after_wait(%phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: i32) num_warps(4) {
      %c12 = arith.constant 12 : i32
      %c64 = arith.constant 64 : i32
      %id = ttng.user_named_barrier_id %c12 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: ttng.arrive_barrier_named
      ttng.wait_barrier %r, %p : !barrier
      ttng.arrive_barrier_named %id, %c64 : !ttng.named_barrier_id, i32
      ttg.warp_return
    } : (!barrier, i32) -> ()
    tt.return
  }
}

// -----

#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!barrier = !ttg.memdesc<1xi64, #bar, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // The synchronization before an outer divergent branch accounts for
  // everything a nested divergent branch may skip, so neither branch needs
  // another one.
  // CHECK-LABEL: @wait_before_nested_divergent_branches
  // SCF-LABEL: @wait_before_nested_divergent_branches
  tt.func public @wait_before_nested_divergent_branches(%ptr: !tt.ptr<i32>, %phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %ptr, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: !tt.ptr<i32>, %ph: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c64 = arith.constant 64 : i32
      %tid = gpu.thread_id x
      %tid_i32 = arith.index_cast %tid : index to i32
      %low = arith.cmpi slt, %tid_i32, %c64 : i32
      %first = arith.cmpi eq, %tid_i32, %c0 : i32
      // CHECK: partition0
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK-NOT: ttg.barrier
      // CHECK: tt.store
      // SCF: partition0
      // SCF: ttng.wait_barrier
      // SCF-NEXT: ttg.barrier local
      // SCF-NEXT: scf.if
      // SCF-NEXT: scf.if
      // SCF-NEXT: tt.store
      ttng.wait_barrier %r, %ph : !barrier
      scf.if %low {
        scf.if %first {
          tt.store %p, %c1 : !tt.ptr<i32>
        }
      }
      ttg.warp_return
    } : (!barrier, !tt.ptr<i32>, i32) -> ()
    tt.return
  }

  // Not handled yet. Only the threads that take the outer branch wait, and no
  // CTA barrier is reached by exactly those threads. Membar puts the
  // rendezvous inside the outer branch, which the other threads never reach,
  // so a kernel must not wait and then notify a peer under nested
  // thread-dependent branches.
  // CHECK-LABEL: @wait_inside_divergent_branch
  tt.func public @wait_inside_divergent_branch(%ptr: !tt.ptr<i32>, %phase: i32) {
    %ready = ttg.local_alloc : () -> !barrier
    ttg.warp_specialize(%ready, %ptr, %phase)
    default {
      ttg.warp_yield
    }
    partition0(%r: !barrier, %p: !tt.ptr<i32>, %ph: i32) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c64 = arith.constant 64 : i32
      %tid = gpu.thread_id x
      %tid_i32 = arith.index_cast %tid : index to i32
      %low = arith.cmpi slt, %tid_i32, %c64 : i32
      %first = arith.cmpi eq, %tid_i32, %c0 : i32
      // CHECK: partition0
      // CHECK: cf.cond_br
      // CHECK: ttng.wait_barrier
      // CHECK-NEXT: ttg.barrier local
      // CHECK-NEXT: cf.cond_br
      // CHECK: tt.store
      scf.if %low {
        ttng.wait_barrier %r, %ph : !barrier
        scf.if %first {
          tt.store %p, %c1 : !tt.ptr<i32>
        }
      }
      ttg.warp_return
    } : (!barrier, !tt.ptr<i32>, i32) -> ()
    tt.return
  }
}

// -----

#one = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#part_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#bar_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
!part = !ttg.memdesc<1x1xf32, #part_shared, #ttg.shared_memory, mutable>
!parts = !ttg.memdesc<4x1x1xf32, #part_shared, #ttg.shared_memory, mutable>
!xbar = !ttg.memdesc<1xi64, #bar_shared, #ttg.shared_memory, mutable>

module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // A cluster exchange: a CTA stores its partial into its own slot, then into
  // that slot of every peer. Each write to the slot carries the same value, so
  // the peers' stores need no rendezvous after the local one or each other.
  // CHECK-LABEL: @remote_stores_of_stored_value
  tt.func @remote_stores_of_stored_value(%v: tensor<1x1xf32, #one>, %rank: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %parts = ttg.local_alloc : () -> !parts
    %bar = ttg.local_alloc : () -> !xbar
    %mine = ttg.memdesc_index %parts[%rank] : !parts -> !part
    // CHECK: ttg.local_store
    // CHECK-NOT: ttg.barrier
    // CHECK: ttg.async_remote_shmem_store
    // CHECK-NOT: ttg.barrier
    // CHECK: ttg.async_remote_shmem_store
    // CHECK-NOT: ttg.barrier
    // CHECK: tt.return
    ttg.local_store %v, %mine : tensor<1x1xf32, #one> -> !part
    %to0 = arith.cmpi ne, %rank, %c0 : i32
    scf.if %to0 {
      ttg.async_remote_shmem_store %v, rank %c0, %mine barrier %bar : tensor<1x1xf32, #one> -> !part barrier_ty !xbar
    }
    %to1 = arith.cmpi ne, %rank, %c1 : i32
    scf.if %to1 {
      ttg.async_remote_shmem_store %v, rank %c1, %mine barrier %bar : tensor<1x1xf32, #one> -> !part barrier_ty !xbar
    }
    tt.return
  }

  // Another value: the executing CTA's slot may receive both, from different
  // threads, so the remote store waits for the local one.
  // CHECK-LABEL: @remote_store_of_other_value
  tt.func @remote_store_of_other_value(%v: tensor<1x1xf32, #one>, %w: tensor<1x1xf32, #one>, %rank: i32) {
    %c0 = arith.constant 0 : i32
    %parts = ttg.local_alloc : () -> !parts
    %bar = ttg.local_alloc : () -> !xbar
    %mine = ttg.memdesc_index %parts[%rank] : !parts -> !part
    // CHECK: ttg.local_store
    // CHECK: ttg.barrier local
    // CHECK: ttg.async_remote_shmem_store
    ttg.local_store %v, %mine : tensor<1x1xf32, #one> -> !part
    ttg.async_remote_shmem_store %w, rank %c0, %mine barrier %bar : tensor<1x1xf32, #one> -> !part barrier_ty !xbar
    tt.return
  }

  // A view computed under the branch is not proven to be the stored one.
  // CHECK-LABEL: @remote_store_view_in_branch
  tt.func @remote_store_view_in_branch(%v: tensor<1x1xf32, #one>, %rank: i32, %cond: i1) {
    %c0 = arith.constant 0 : i32
    %parts = ttg.local_alloc : () -> !parts
    %bar = ttg.local_alloc : () -> !xbar
    %mine = ttg.memdesc_index %parts[%rank] : !parts -> !part
    // CHECK: ttg.local_store
    // CHECK: ttg.barrier local
    // CHECK: ttg.async_remote_shmem_store
    ttg.local_store %v, %mine : tensor<1x1xf32, #one> -> !part
    scf.if %cond {
      %view = ttg.memdesc_index %parts[%rank] : !parts -> !part
      ttg.async_remote_shmem_store %v, rank %c0, %view barrier %bar : tensor<1x1xf32, #one> -> !part barrier_ty !xbar
    }
    tt.return
  }
}
