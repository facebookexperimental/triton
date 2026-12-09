// RUN: triton-opt %s --nvgpu-partition-scheduling-meta | FileCheck %s

// Two warp-specialized loops in the two branches of an scf.if (a kernel that
// picks a tile shape at runtime, e.g. a smaller tile for the last block).
// Each loop is scheduled on its own and its partitions may be renumbered so
// that a partition with TMEM ops becomes the default partition. Renumbering
// the second loop must not relabel the first loop's ops: in both loops the
// MMA must land in the partition typed "gemm" and the accumulator load in the
// default partition.

#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {

// CHECK-LABEL: @two_ws_loops_in_if
// CHECK: scf.if
// CHECK: scf.for
// CHECK: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 1>
// CHECK: } {{.*}}ttg.partition.types = ["epilogue", "gemm", "load"]
// CHECK: ttng.tmem_load {{.*}}ttg.partition = array<i32: 0>
// CHECK: } else {
// CHECK: scf.for
// CHECK: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 1>
// CHECK: } {{.*}}ttg.partition.types = ["epilogue", "gemm", "load"]
// CHECK: ttng.tmem_load {{.*}}ttg.partition = array<i32: 0>
tt.func public @two_ws_loops_in_if(
  %a_desc: !tt.tensordesc<128x64xf16, #shared>,
  %b_desc: !tt.tensordesc<128x64xf16, #shared>,
  %c_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
  %K: i32 {tt.divisibility = 16 : i32},
  %small: i1
) {
  %false = arith.constant false
  %true = arith.constant true
  %c64_i32 = arith.constant 64 : i32
  %c0_i32 = arith.constant 0 : i32
  %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
  %c_ptrs = tt.splat %c_ptr : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #blocked>
  scf.if %small {
    %acc, %acc_tok = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %init_tok = ttng.tmem_store %cst, %acc[%acc_tok], %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %out:2 = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%use_acc = %false, %tok = %init_tok) -> (i1, !ttg.async.token) : i32 {
      %a = tt.descriptor_load %a_desc[%c0_i32, %k] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked1>
      %a_smem = ttg.local_alloc %a {loop.cluster = 0 : i32, loop.stage = 1 : i32} : (tensor<128x64xf16, #blocked1>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
      %b = tt.descriptor_load %b_desc[%c0_i32, %k] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked1>
      %b_smem = ttg.local_alloc %b {loop.cluster = 0 : i32, loop.stage = 1 : i32} : (tensor<128x64xf16, #blocked1>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
      %b_trans = ttg.memdesc_trans %b_smem {loop.cluster = 0 : i32, loop.stage = 1 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xf16, #shared, #smem> -> !ttg.memdesc<64x128xf16, #shared1, #smem>
      %mma_tok = ttng.tc_gen5_mma %a_smem, %b_trans, %acc[%tok], %use_acc, %true {loop.cluster = 0 : i32, loop.stage = 1 : i32, tt.self_latency = 1 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem>, !ttg.memdesc<64x128xf16, #shared1, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      scf.yield %true, %mma_tok : i1, !ttg.async.token
    } {tt.scheduled_max_stage = 1 : i32, tt.warp_specialize}
    %res, %res_tok = ttng.tmem_load %acc[%out#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.store %c_ptrs, %res : tensor<128x128x!tt.ptr<f32>, #blocked>
  } else {
    %acc, %acc_tok = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %init_tok = ttng.tmem_store %cst, %acc[%acc_tok], %true : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %out:2 = scf.for %k = %c0_i32 to %K step %c64_i32 iter_args(%use_acc = %false, %tok = %init_tok) -> (i1, !ttg.async.token) : i32 {
      %a = tt.descriptor_load %a_desc[%c0_i32, %k] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked1>
      %a_smem = ttg.local_alloc %a {loop.cluster = 0 : i32, loop.stage = 1 : i32} : (tensor<128x64xf16, #blocked1>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
      %b = tt.descriptor_load %b_desc[%c0_i32, %k] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xf16, #shared> -> tensor<128x64xf16, #blocked1>
      %b_smem = ttg.local_alloc %b {loop.cluster = 0 : i32, loop.stage = 1 : i32} : (tensor<128x64xf16, #blocked1>) -> !ttg.memdesc<128x64xf16, #shared, #smem>
      %b_trans = ttg.memdesc_trans %b_smem {loop.cluster = 0 : i32, loop.stage = 1 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xf16, #shared, #smem> -> !ttg.memdesc<64x128xf16, #shared1, #smem>
      %mma_tok = ttng.tc_gen5_mma %a_smem, %b_trans, %acc[%tok], %use_acc, %true {loop.cluster = 0 : i32, loop.stage = 1 : i32, tt.self_latency = 1 : i32} : !ttg.memdesc<128x64xf16, #shared, #smem>, !ttg.memdesc<64x128xf16, #shared1, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      scf.yield %true, %mma_tok : i1, !ttg.async.token
    } {tt.scheduled_max_stage = 1 : i32, tt.warp_specialize}
    %res, %res_tok = ttng.tmem_load %acc[%out#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
    tt.store %c_ptrs, %res : tensor<128x128x!tt.ptr<f32>, #blocked>
  }
  tt.return
}

}
