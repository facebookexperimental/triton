// RUN: triton-opt %s --nvgpu-partition-scheduling-meta | FileCheck %s

// Post-loop ops that are reached from the loop's results only through an
// scf.if result, or that do not depend on the loop's results at all, must
// still be scheduled. Without a partition, task-id propagation never tags
// them: a top-level store stays outside the warp_specialize region (with its
// producers) and runs before the loop has produced the accumulator, and an
// op nested in a partitioned scf.if is dropped from every partition.

#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {

// Both results of a two-result post-loop scf.if are followed. An atomic whose
// result is used (e.g. a tile-claim counter) is left for task-id propagation.

// CHECK-LABEL: @store_after_if_result
// CHECK: ttng.tmem_load {{.*}}ttg.partition = array<i32: [[EPI:[0-9]+]]>
// CHECK: scf.if
// CHECK: arith.mulf {{.*}}ttg.partition = array<i32: [[EPI]]>
// CHECK: } else {
// CHECK: tt.store {{.*}}ttg.partition = array<i32: [[EPI]]>
// CHECK: tt.store {{.*}}ttg.partition = array<i32: [[EPI]]>
// CHECK: tt.atomic_rmw {{.*}}ttg.partition = array<i32: [[EPI]]>
// CHECK: tt.atomic_rmw add, acq_rel, gpu, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}} : (
tt.func public @store_after_if_result(
  %a_desc: !tt.tensordesc<128x64xf16, #shared>,
  %b_desc: !tt.tensordesc<128x64xf16, #shared>,
  %c_ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32},
  %cnt_ptr: !tt.ptr<i32>,
  %claim_ptr: !tt.ptr<i32>,
  %K: i32 {tt.divisibility = 16 : i32}
) {
  %false = arith.constant false
  %true = arith.constant true
  %c1_i32 = arith.constant 1 : i32
  %c64_i32 = arith.constant 64 : i32
  %c0_i32 = arith.constant 0 : i32
  %c_offs = arith.constant dense<16384> : tensor<128x128xi32, #blocked>
  %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
  %two = arith.constant dense<2.000000e+00> : tensor<128x128xf32, #blocked>
  %flag = arith.cmpi sgt, %K, %c64_i32 : i32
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
  %scaled:2 = scf.if %flag -> (tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>) {
    %m = arith.mulf %res, %two : tensor<128x128xf32, #blocked>
    scf.yield %m, %res : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>
  } else {
    scf.yield %res, %res : tensor<128x128xf32, #blocked>, tensor<128x128xf32, #blocked>
  }
  %c_ptrs = tt.splat %c_ptr : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #blocked>
  tt.store %c_ptrs, %scaled#0 : tensor<128x128x!tt.ptr<f32>, #blocked>
  %d_ptrs = tt.addptr %c_ptrs, %c_offs : tensor<128x128x!tt.ptr<f32>, #blocked>, tensor<128x128xi32, #blocked>
  tt.store %d_ptrs, %scaled#1 : tensor<128x128x!tt.ptr<f32>, #blocked>
  scf.if %flag {
    %old = tt.atomic_rmw add, acq_rel, gpu, %cnt_ptr, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
  }
  %claimed = tt.atomic_rmw add, acq_rel, gpu, %cnt_ptr, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
  tt.store %claim_ptr, %claimed : !tt.ptr<i32>
  tt.return
}

}
