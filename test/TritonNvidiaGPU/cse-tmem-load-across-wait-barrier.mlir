// RUN: triton-opt %s -cse -allow-unregistered-dialect | FileCheck %s
// RUN: triton-opt %s -triton-loop-aware-cse -allow-unregistered-dialect | FileCheck %s

// After TMEM tokens are removed, a tmem_load is ordered only by its memory
// effects. An mbarrier wait makes TMEM written by another partition's async
// MMA visible, so two loads of the same accumulator on either side of a wait
// read different values and must not be merged.

#linear64 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {

// CHECK-LABEL: @tmem_load_after_wait_not_merged
tt.func public @tmem_load_after_wait_not_merged(
    %acc: !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>,
    %full: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
    %empty: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: [[FIRST:%.+]] = ttng.tmem_load
  ttng.wait_barrier %full, %c0_i32 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %first = ttng.tmem_load %acc : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %empty, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  // CHECK: ttng.wait_barrier
  // CHECK-NEXT: [[SECOND:%.+]] = ttng.tmem_load
  ttng.wait_barrier %full, %c1_i32 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %second = ttng.tmem_load %acc : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear64>
  // CHECK: "use"([[FIRST]], [[SECOND]])
  "use"(%first, %second) : (tensor<128x64xf32, #linear64>, tensor<128x64xf32, #linear64>) -> ()
  tt.return
}

// Without a wait in between, the second load is still redundant.
// CHECK-LABEL: @tmem_load_without_wait_merged
tt.func public @tmem_load_without_wait_merged(
    %acc: !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>,
    %empty: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>) {
  // CHECK: [[LOAD:%.+]] = ttng.tmem_load
  // CHECK-NOT: ttng.tmem_load
  // CHECK: "use"([[LOAD]], [[LOAD]])
  %first = ttng.tmem_load %acc : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear64>
  ttng.arrive_barrier %empty, 1 : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
  %second = ttng.tmem_load %acc : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear64>
  "use"(%first, %second) : (tensor<128x64xf32, #linear64>, tensor<128x64xf32, #linear64>) -> ()
  tt.return
}

}
