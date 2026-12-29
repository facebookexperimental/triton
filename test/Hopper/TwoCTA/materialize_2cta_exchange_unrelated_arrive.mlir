// RUN: triton-opt %s --nvgpu-materialize-2cta-exchange | FileCheck %s

// An unrelated arrive sits between the gather store and the channel's own
// arrive. The peer's bytes must complete on the barrier the consumer waits on,
// and only that barrier may expect a second arrival.
//
// CHECK-LABEL: @unrelated_arrive
// CHECK: %[[FULLS:.*]] = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64
// CHECK: %[[FULL:.*]] = ttg.memdesc_index %[[FULLS]]
// CHECK: ttng.init_barrier %[[FULL]], 2
// CHECK: ttng.init_barrier {{.*}}, 1
// CHECK: partition0({{.*}}, %[[FULLS0:.*]]: !ttg.memdesc<1x1xi64{{.*}}, %{{.*}}: !ttg.memdesc<1x1xi64
// CHECK: %[[FULL0:.*]] = ttg.memdesc_index %[[FULLS0]]
// CHECK: ttng.barrier_expect %[[FULL0]], 8192
// CHECK: ttg.async_remote_shmem_store
// CHECK: ttg.async_remote_shmem_store

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @unrelated_arrive() attributes {noinline = false} {
    %c0 = arith.constant 0 : i32
    %buffers = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %fulls = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %full = ttg.memdesc_index %fulls[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %others = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %other = ttg.memdesc_index %others[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %other, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttg.warp_specialize(%buffers, %fulls, %others)
    default {
      ttg.warp_yield
    }
    partition0(%buffers0: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_0 = arith.constant 0 : i32
      %src = arith.constant dense<1.000000e+00> : tensor<128x64xf16, #blocked>
      %gather = ttng.two_cta_peer_gather %src split_dim = 0 num_ctas = 2 : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #blocked>
      %buffer0 = ttg.memdesc_index %buffers0[%c0_0] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttg.local_store %gather, %buffer0 : tensor<128x64xf16, #blocked> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %other0 = ttg.memdesc_index %others0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %other0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %full0 = ttg.memdesc_index %fulls0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %full0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttg.warp_return
    }
    partition1(%buffers1: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_1 = arith.constant 0 : i32
      %buffer1 = ttg.memdesc_index %buffers1[%c0_1] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %full1 = ttg.memdesc_index %fulls1[%c0_1] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.wait_barrier %full1, %c0_1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %value = ttg.local_load %buffer1 : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
      ttg.warp_return
    } : (!ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) -> ()
    tt.return
  }
}
