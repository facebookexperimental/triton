// RUN: not triton-opt %s --nvgpu-test-ws-code-partition=num-buffers=2 2>&1 | FileCheck %s

// Both operands of the dot share one barrier. A cooperative load and a per-CTA
// load complete it differently, so the pass must fail on a mixed group.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 256, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tma_2cta_mixed_group(%desc_a: !tt.tensordesc<128x64xf16, #shared>, %desc_b: !tt.tensordesc<64x256xf16, #shared>, %out: !tt.ptr<f32>) attributes {noinline = false} {
    %c0 = arith.constant {async_task_id = array<i32: 0, 1>} 0 : i32
    %acc = arith.constant {async_task_id = array<i32: 1>} dense<0.000000e+00> : tensor<128x256xf32, #mma>
    %ptrs = tt.splat %out {async_task_id = array<i32: 1>} : !tt.ptr<f32> -> tensor<128x256x!tt.ptr<f32>, #blocked>
    %i0 = arith.constant {async_task_id = array<i32: 0, 1>} 0 : index
    %i1 = arith.constant {async_task_id = array<i32: 0, 1>} 1 : index
    %i4 = arith.constant {async_task_id = array<i32: 0, 1>} 4 : index
    %buffer_a = ttg.local_alloc {buffer.copy = 2 : i32, buffer.id = 0 : i32} : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %buffer_b = ttg.local_alloc {buffer.copy = 2 : i32, buffer.id = 0 : i32} : () -> !ttg.memdesc<64x256xf16, #shared, #smem, mutable>
    %res = scf.for %iv = %i0 to %i4 step %i1 iter_args(%arg = %acc) -> (tensor<128x256xf32, #mma>) {
      // CHECK: error: TMA barrier fusion cannot mix cooperative and per-CTA loads
      %a = tt.descriptor_load %desc_a[%c0, %c0] {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 0 : i32, two_cta_load} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked>
      ttg.local_store %a, %buffer_a {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<128x64xf16, #blocked> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %b = tt.descriptor_load %desc_b[%c0, %c0] {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 0 : i32} : !tt.tensordesc<64x256xf16, #shared> -> tensor<64x256xf16, #blocked>
      ttg.local_store %b, %buffer_b {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<64x256xf16, #blocked> -> !ttg.memdesc<64x256xf16, #shared, #smem, mutable>
      %dot = ttng.warp_group_dot %buffer_a, %buffer_b, %arg {async_task_id = array<i32: 1>, inputPrecision = 0 : i32, loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> * !ttg.memdesc<64x256xf16, #shared, #smem, mutable> -> tensor<128x256xf32, #mma>
      scf.yield {async_task_id = array<i32: 0, 1>} %dot : tensor<128x256xf32, #mma>
    } {async_task_id = array<i32: 0, 1>, tt.warp_specialize}
    %cvt = ttg.convert_layout %res {async_task_id = array<i32: 1>} : tensor<128x256xf32, #mma> -> tensor<128x256xf32, #blocked>
    tt.store %ptrs, %cvt {async_task_id = array<i32: 1>} : tensor<128x256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
