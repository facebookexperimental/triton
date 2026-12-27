// RUN: env TRITON_USE_META_WS=1 triton-opt %s -split-input-file --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448" 2>/dev/null | FileCheck %s
// RUN: env TRITON_USE_META_WS=1 triton-opt %s -split-input-file --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448" 2>&1 >/dev/null | FileCheck %s --check-prefix=WARN

// A register-MMA GEMM (mma v2 tt.dot, no TMEM) whose K-loop accumulator feeds
// a reduction epilogue in a separate partition. Buffer allocation stores the
// K-loop result to SMEM with the task ids of the loop, which carries every
// partition, so several partitions would write the buffer the epilogue reads.
// createAllocChannel cannot express that; release builds used to keep one
// arbitrary producer and miscompile, debug builds asserted. Warp
// specialization must now be rejected before the descriptor loads are
// rewritten, leaving a plain kernel.
//
// The input is already partitioned, so the test does not depend on partition
// scheduling: the dot is in partition 0 and the K loop, its yield and the
// epilogue in partition 1. Partition scheduling no longer produces this split
// for this kernel (it keeps a register tt.dot with its K loop), but warp
// specialization must still reject it.

// Only the first function is rejected.
// WARN-COUNT-1: warning: warp specialization disabled: this value would be written to shared memory by more than one partition
// WARN-NOT: warning: warp specialization disabled
// CHECK-LABEL: tt.func public @gemm_reduction_epilogue_register_mma(
// CHECK-NOT: ttg.warp_specialize
// CHECK-NOT: nvws.descriptor_load
// CHECK-NOT: async_task_id
// CHECK: tt.descriptor_load
// CHECK: tt.descriptor_load
// CHECK: tt.dot
// CHECK: tt.reduce
// CHECK: ttng.async_tma_copy_local_to_global
// CHECK-NOT: ttg.warp_specialize
// CHECK: tt.return

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#slice = #ttg.slice<{dim = 1, parent = #mma}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {

tt.func public @gemm_reduction_epilogue_register_mma(
  %a_desc: !tt.tensordesc<32x32xbf16, #shared>,
  %b_desc: !tt.tensordesc<32x64xbf16, #shared>,
  %y_desc: !tt.tensordesc<32x64xf32, #shared1>,
  %n_tiles: i32
) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c32_i32 = arith.constant 32 : i32
  %zero = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
  scf.for %i = %c0_i32 to %n_tiles step %c1_i32 : i32 {
    %offs = arith.muli %i, %c32_i32 {ttg.partition = array<i32: 2, 3>} : i32
    %acc = scf.for %k = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%acc_k = %zero) -> (tensor<32x64xf32, #mma>) : i32 {
      %offs_k = arith.muli %k, %c32_i32 {ttg.partition = array<i32: 3>} : i32
      %a = tt.descriptor_load %a_desc[%offs, %offs_k] {ttg.partition = array<i32: 3>} : !tt.tensordesc<32x32xbf16, #shared> -> tensor<32x32xbf16, #blocked>
      %b = tt.descriptor_load %b_desc[%offs_k, %c0_i32] {ttg.partition = array<i32: 3>} : !tt.tensordesc<32x64xbf16, #shared> -> tensor<32x64xbf16, #blocked>
      %a_op = ttg.convert_layout %a {ttg.partition = array<i32: 0>} : tensor<32x32xbf16, #blocked> -> tensor<32x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %b_op = ttg.convert_layout %b {ttg.partition = array<i32: 0>} : tensor<32x64xbf16, #blocked> -> tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %d = tt.dot %a_op, %b_op, %acc_k {ttg.partition = array<i32: 0>} : tensor<32x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield {ttg.partition = array<i32: 1>} %d : tensor<32x64xf32, #mma>
    } {ttg.partition = array<i32: 1>}
    %sum = "tt.reduce"(%acc) <{axis = 1 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y {ttg.partition = array<i32: 1>} : f32
      tt.reduce.return %s {ttg.partition = array<i32: 1>} : f32
    }) {ttg.partition = array<i32: 1>} : (tensor<32x64xf32, #mma>) -> tensor<32xf32, #slice>
    %sum_e = tt.expand_dims %sum {axis = 1 : i32, ttg.partition = array<i32: 1>} : tensor<32xf32, #slice> -> tensor<32x1xf32, #mma>
    %sum_b = tt.broadcast %sum_e {ttg.partition = array<i32: 1>} : tensor<32x1xf32, #mma> -> tensor<32x64xf32, #mma>
    %centered = arith.subf %acc, %sum_b {ttg.partition = array<i32: 1>} : tensor<32x64xf32, #mma>
    %stage = ttg.local_alloc %centered {ttg.partition = array<i32: 1>} : (tensor<32x64xf32, #mma>) -> !ttg.memdesc<32x64xf32, #shared1, #smem, mutable>
    %tok = ttng.async_tma_copy_local_to_global %y_desc[%offs, %c0_i32] %stage {ttg.partition = array<i32: 2>} : !tt.tensordesc<32x64xf32, #shared1>, !ttg.memdesc<32x64xf32, #shared1, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok {ttg.partition = array<i32: 2>} : !ttg.async.token
    scf.yield
  } {tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["reduction", "epilogue", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
  tt.return
}
}

// -----

// The same kernel with the dot, its K loop and the epilogue in one partition
// (as tt.merge_epilogue schedules it): no buffer has more than one producer,
// so warp specialization must still apply.

// CHECK-LABEL: tt.func public @gemm_reduction_epilogue_register_mma_merged
// CHECK: ttg.warp_specialize

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#slice = #ttg.slice<{dim = 1, parent = #mma}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {

tt.func public @gemm_reduction_epilogue_register_mma_merged(
  %a_desc: !tt.tensordesc<32x32xbf16, #shared>,
  %b_desc: !tt.tensordesc<32x64xbf16, #shared>,
  %y_desc: !tt.tensordesc<32x64xf32, #shared1>,
  %n_tiles: i32
) {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %c32_i32 = arith.constant 32 : i32
  %zero = arith.constant dense<0.000000e+00> : tensor<32x64xf32, #mma>
  scf.for %i = %c0_i32 to %n_tiles step %c1_i32 : i32 {
    %offs = arith.muli %i, %c32_i32 {ttg.partition = array<i32: 1, 2>} : i32
    %acc = scf.for %k = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%acc_k = %zero) -> (tensor<32x64xf32, #mma>) : i32 {
      %offs_k = arith.muli %k, %c32_i32 {ttg.partition = array<i32: 2>} : i32
      %a = tt.descriptor_load %a_desc[%offs, %offs_k] {ttg.partition = array<i32: 2>} : !tt.tensordesc<32x32xbf16, #shared> -> tensor<32x32xbf16, #blocked>
      %b = tt.descriptor_load %b_desc[%offs_k, %c0_i32] {ttg.partition = array<i32: 2>} : !tt.tensordesc<32x64xbf16, #shared> -> tensor<32x64xbf16, #blocked>
      %a_op = ttg.convert_layout %a {ttg.partition = array<i32: 0>} : tensor<32x32xbf16, #blocked> -> tensor<32x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %b_op = ttg.convert_layout %b {ttg.partition = array<i32: 0>} : tensor<32x64xbf16, #blocked> -> tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
      %d = tt.dot %a_op, %b_op, %acc_k {ttg.partition = array<i32: 0>} : tensor<32x32xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<32x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<32x64xf32, #mma>
      scf.yield {ttg.partition = array<i32: 0>} %d : tensor<32x64xf32, #mma>
    } {ttg.partition = array<i32: 0>}
    %sum = "tt.reduce"(%acc) <{axis = 1 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y {ttg.partition = array<i32: 0>} : f32
      tt.reduce.return %s {ttg.partition = array<i32: 0>} : f32
    }) {ttg.partition = array<i32: 0>} : (tensor<32x64xf32, #mma>) -> tensor<32xf32, #slice>
    %sum_e = tt.expand_dims %sum {axis = 1 : i32, ttg.partition = array<i32: 0>} : tensor<32xf32, #slice> -> tensor<32x1xf32, #mma>
    %sum_b = tt.broadcast %sum_e {ttg.partition = array<i32: 0>} : tensor<32x1xf32, #mma> -> tensor<32x64xf32, #mma>
    %centered = arith.subf %acc, %sum_b {ttg.partition = array<i32: 0>} : tensor<32x64xf32, #mma>
    %stage = ttg.local_alloc %centered {ttg.partition = array<i32: 0>} : (tensor<32x64xf32, #mma>) -> !ttg.memdesc<32x64xf32, #shared1, #smem, mutable>
    %tok = ttng.async_tma_copy_local_to_global %y_desc[%offs, %c0_i32] %stage {ttg.partition = array<i32: 1>} : !tt.tensordesc<32x64xf32, #shared1>, !ttg.memdesc<32x64xf32, #shared1, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok {ttg.partition = array<i32: 1>} : !ttg.async.token
    scf.yield
  } {tt.merge_epilogue = true, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["reduction", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
  tt.return
}
}
