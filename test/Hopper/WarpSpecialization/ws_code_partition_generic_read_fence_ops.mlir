// RUN: triton-opt %s -split-input-file --nvgpu-test-ws-buffer-allocation '--nvgpu-test-ws-memory-planner=num-buffers=2 smem-budget=200000' '--nvgpu-test-ws-code-partition=num-buffers=2' | FileCheck %s

// A generic-proxy reader that is not a LocalLoadTrait op still gets the fence mark.

// CHECK-LABEL: @tma_filled_buffer_scatter_rmw_reader
// CHECK: ttg.local_atomic_scatter_rmw {{.*}}async_task_id = array<i32: 1>
// CHECK: nvws.consumer_release {{.*}}async_task_id = array<i32: 1>{{.*}}ttng.fence_generic_reads

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory

module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_filled_buffer_scatter_rmw_reader(%desc: !tt.tensordesc<64x32xf32, #shared>, %out0: !tt.ptr<f32>) attributes {noinline = false} {
    %c0 = arith.constant {async_task_id = array<i32: 0, 1>} 0 : i32
    %idx = arith.constant {async_task_id = array<i32: 1>} dense<0> : tensor<64x32xi32, #blocked>
    %vals = arith.constant {async_task_id = array<i32: 1>} dense<1.000000e+00> : tensor<64x32xf32, #blocked>
    %ptrs0 = tt.splat %out0 {async_task_id = array<i32: 1>} : !tt.ptr<f32> -> tensor<64x32x!tt.ptr<f32>, #blocked>
    %tile = tt.descriptor_load %desc[%c0, %c0] {async_task_id = array<i32: 0>} : !tt.tensordesc<64x32xf32, #shared> -> tensor<64x32xf32, #blocked>
    %alloc0 = ttg.local_alloc %tile {async_task_id = array<i32: 0, 1>} : (tensor<64x32xf32, #blocked>) -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
    %old = ttg.local_atomic_scatter_rmw fadd, %alloc0[%idx], %vals {async_task_id = array<i32: 1>, axis = 0 : i32} : (!ttg.memdesc<64x32xf32, #shared, #smem, mutable>, tensor<64x32xf32, #blocked>, tensor<64x32xi32, #blocked>) -> tensor<64x32xf32, #blocked>
    tt.store %ptrs0, %old {async_task_id = array<i32: 1>} : tensor<64x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
