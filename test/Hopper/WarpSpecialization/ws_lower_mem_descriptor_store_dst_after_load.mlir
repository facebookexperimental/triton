// RUN: triton-opt %s --nvgpu-test-ws-buffer-allocation | FileCheck %s

// The local_store destination is a memdesc_index whose index is computed after
// the descriptor load. The TMA copy is issued at the store, after the index and
// in the store's pipeline stage, instead of hoisting the memdesc_index above its
// operand.
// CHECK-LABEL: @dst_index_after_load
// CHECK: arith.remsi
// CHECK-NEXT: %[[VIEW:.*]] = ttg.memdesc_index
// CHECK-NEXT: nvws.descriptor_load {{.*}} %[[VIEW]] {{.*}}loop.stage = 1 : i32
// CHECK-NOT: ttg.local_store
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dst_index_after_load(%desc: !tt.tensordesc<128x64xbf16, #shared>, %i: i32) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable>
    %v = tt.descriptor_load %desc[%c0, %c0] {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
    %idx = arith.remsi %i, %c2 {async_task_id = array<i32: 0>} : i32
    %view = ttg.memdesc_index %buf[%idx] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    ttg.local_store %v, %view {async_task_id = array<i32: 0>, loop.cluster = 1 : i32, loop.stage = 1 : i32} : tensor<128x64xbf16, #blocked> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}
