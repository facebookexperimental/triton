// RUN: env TRITON_USE_META_WS=1 triton-opt %s '--nvgpu-warp-specialization=capability=100 num-stages=3 smem-budget=200000' | FileCheck %s

// A descriptor load with no users in a function with two partitions. The
// conversion to nvws.descriptor_load read the schedule of the load's first
// user, which does not exist. The dead load is dropped instead.

// CHECK-LABEL: @zero_use_descriptor_load
// CHECK: ttg.warp_specialize
// CHECK-COUNT-1: ttng.async_tma_copy_global_to_local
// CHECK-NOT: ttng.async_tma_copy_global_to_local
// CHECK-NOT: descriptor_load
// CHECK: tt.return

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @zero_use_descriptor_load(%desc: !tt.tensordesc<128x64xf16, #shared>, %out: !tt.ptr<f16>) attributes {noinline = false} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %ptrs = tt.splat %out : !tt.ptr<f16> -> tensor<128x64x!tt.ptr<f16>, #blocked>
    scf.for %iv = %c0 to %c4 step %c1 : i32 {
      %tile = tt.descriptor_load %desc[%c0, %iv] {loop.cluster = 0 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked>
      %dead = tt.descriptor_load %desc[%iv, %c0] {loop.cluster = 0 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked>
      %sum = arith.addf %tile, %tile {loop.cluster = 1 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 0>} : tensor<128x64xf16, #blocked>
      tt.store %ptrs, %sum {loop.cluster = 1 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 0>} : tensor<128x64x!tt.ptr<f16>, #blocked>
    } {tt.scheduled_max_stage = 1 : i32, tt.warp_specialize, ttg.partition = array<i32: 0, 1>, ttg.partition.stages = [0 : i32, 0 : i32], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
