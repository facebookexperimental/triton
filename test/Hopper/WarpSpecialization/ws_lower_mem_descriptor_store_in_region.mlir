// RUN: triton-opt %s -split-input-file --nvgpu-test-ws-buffer-allocation | FileCheck %s

// The descriptor load's only user is a local_store inside an scf.if. The TMA
// copy must not take over the conditional store, which stays in the branch.

// CHECK-LABEL: @store_in_if
// CHECK: %[[BUF:.*]] = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16
// CHECK: %[[TMP:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<128x64xbf16
// CHECK: nvws.descriptor_load {{.*}} %[[TMP]]
// CHECK: %[[V:.*]] = ttg.local_load %[[TMP]]
// CHECK: scf.if
// CHECK-NEXT: ttg.local_store %[[V]], %[[BUF]]
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @store_in_if(%desc: !tt.tensordesc<128x64xbf16, #shared>, %c: i1) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    %v = tt.descriptor_load %desc[%c0, %c0] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
    scf.if %c {
      ttg.local_store %v, %buf {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #blocked> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    } {async_task_id = array<i32: 0>}
    tt.return
  }
}

// -----

// The destination view is defined inside the branch.
// CHECK-LABEL: @store_dst_in_if
// CHECK: %[[TMP:.*]] = ttg.local_alloc {{.*}} -> !ttg.memdesc<128x64xbf16
// CHECK: nvws.descriptor_load {{.*}} %[[TMP]]
// CHECK: %[[V:.*]] = ttg.local_load %[[TMP]]
// CHECK: scf.if
// CHECK-NEXT: %[[VIEW:.*]] = ttg.memdesc_index
// CHECK-NEXT: ttg.local_store %[[V]], %[[VIEW]]
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @store_dst_in_if(%desc: !tt.tensordesc<128x64xbf16, #shared>, %c: i1, %i: i32) {
    %c0 = arith.constant 0 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable>
    %v = tt.descriptor_load %desc[%c0, %c0] {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
    scf.if %c {
      %view = ttg.memdesc_index %buf[%i] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
      ttg.local_store %v, %view {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #blocked> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    } {async_task_id = array<i32: 0>}
    tt.return
  }
}
