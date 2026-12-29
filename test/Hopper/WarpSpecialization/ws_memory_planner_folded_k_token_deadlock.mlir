// RUN: triton-opt %s --nvgpu-test-ws-memory-planner="num-buffers=3 smem-budget=232448" | FileCheck %s

// Persistent tf32 addmm at K == BLOCK_K (128x256x128, num_stages=3) with a
// TMA-loaded bias and a TMA store. The epilogue reads the bias of tile i+1 at
// stage 0, before the stores of tile i at stage 2, while the load task loads
// that bias only after the cross-tile WAR token that would order a staging
// reuse: the token would deadlock, so the staging must not reuse operand SMEM.

// CHECK-LABEL: tt.func public @addmm_tma_bias_store
// CHECK-NOT: allocation.reuseTarget

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 2], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0], [0, 128]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 32, rank = 1}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 32}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @addmm_tma_bias_store(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c4_i32 = arith.constant {async_task_id = array<i32: 0, 2>} 4 : i32
    %c5588_i32 = arith.constant {async_task_id = array<i32: 0, 2>} 5588 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 2>} 128 : i32
    %c128_i64 = arith.constant {async_task_id = array<i32: 2>} 128 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0, 2>} 1 : i64
    %c1024_i32 = arith.constant {async_task_id = array<i32: 0, 2>} 1024 : i32
    %c1024_i64 = arith.constant {async_task_id = array<i32: 0>} 1024 : i64
    %c256_i32 = arith.constant {async_task_id = array<i32: 0, 2>} 256 : i32
    %c176_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 176 : i32
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3>} 148 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 2>} 0 : i32
    %true = arith.constant {async_task_id = array<i32: 0, 1>} true
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<256x128xf32, #shared, #smem, mutable>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<256xf32, #shared1, #smem, mutable>
    %3 = tt.make_tensor_descriptor %arg1, [%c5588_i32, %c128_i32], [%c128_i64, %c1_i64] {async_task_id = array<i32: 2>} : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared>
    %4 = tt.make_tensor_descriptor %arg2, [%c1024_i32, %c128_i32], [%c128_i64, %c1_i64] {async_task_id = array<i32: 2>} : !tt.ptr<f32>, !tt.tensordesc<256x128xf32, #shared>
    %5 = tt.make_tensor_descriptor %arg3, [%c5588_i32, %c1024_i32], [%c1024_i64, %c1_i64] {async_task_id = array<i32: 0>} : !tt.ptr<f32>, !tt.tensordesc<128x256xf32, #shared>
    %6 = tt.make_tensor_descriptor %arg0, [%c1024_i32], [%c1_i64] {async_task_id = array<i32: 2>} : !tt.ptr<f32>, !tt.tensordesc<256xf32, #shared1>
    %7 = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3>} : i32
    %result, %token = ttng.tmem_alloc {async_task_id = array<i32: 0, 1, 3>} : () -> (!ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %8 = ttg.local_alloc : () -> !ttg.memdesc<128x256xf32, #shared, #smem, mutable>
    %9 = scf.for %arg4 = %7 to %c176_i32 step %c148_i32 iter_args(%arg5 = %token) -> (!ttg.async.token)  : i32 {
      %10 = arith.divsi %arg4, %c4_i32 {async_task_id = array<i32: 0, 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      %11 = arith.remsi %arg4, %c4_i32 {async_task_id = array<i32: 0, 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      %12 = arith.muli %10, %c128_i32 {async_task_id = array<i32: 0, 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      nvws.descriptor_load %3[%12, %c0_i32] 65536 %0 {async_task_id = array<i32: 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<128x128xf32, #shared>, i32, i32, !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
      %13 = arith.muli %11, %c256_i32 {async_task_id = array<i32: 0, 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
      nvws.descriptor_load %4[%13, %c0_i32] 131072 %1 {async_task_id = array<i32: 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<256x128xf32, #shared>, i32, i32, !ttg.memdesc<256x128xf32, #shared, #smem, mutable>
      %14 = ttg.memdesc_trans %1 {async_task_id = array<i32: 1>, loop.cluster = 2 : i32, loop.stage = 0 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<256x128xf32, #shared, #smem, mutable> -> !ttg.memdesc<128x256xf32, #shared2, #smem, mutable>
      nvws.descriptor_load %6[%13] 1024 %2 {async_task_id = array<i32: 2>, loop.cluster = 2 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<256xf32, #shared1>, i32, !ttg.memdesc<256xf32, #shared1, #smem, mutable>
      %15 = ttg.local_load %2 {async_task_id = array<i32: 0>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : !ttg.memdesc<256xf32, #shared1, #smem, mutable> -> tensor<256xf32, #blocked>
      %16 = ttg.convert_layout %15 {async_task_id = array<i32: 0>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<256xf32, #blocked> -> tensor<256xf32, #ttg.slice<{dim = 0, parent = #linear}>>
      %17 = tt.expand_dims %16 {async_task_id = array<i32: 0>, axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<256xf32, #ttg.slice<{dim = 0, parent = #linear}>> -> tensor<1x256xf32, #linear>
      %18 = tt.broadcast %17 {async_task_id = array<i32: 0>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x256xf32, #linear> -> tensor<128x256xf32, #linear>
      %19 = ttng.tmem_store %18, %result[%arg5], %true {async_task_id = array<i32: 0>, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x256xf32, #linear> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
      %20 = ttng.tc_gen5_mma %0, %14, %result[%19], %true, %true {async_task_id = array<i32: 1>, loop.cluster = 2 : i32, loop.stage = 0 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x128xf32, #shared, #smem, mutable>, !ttg.memdesc<128x256xf32, #shared2, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
      %result_0, %token_1 = ttng.tmem_load %result[%20] {async_task_id = array<i32: 3>, loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x256xf32, #linear>
      %21 = ttg.convert_layout %result_0 {async_task_id = array<i32: 3>, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x256xf32, #linear> -> tensor<128x256xf32, #blocked1>
      ttg.local_store %21, %8 {async_task_id = array<i32: 3>, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x256xf32, #blocked1> -> !ttg.memdesc<128x256xf32, #shared, #smem, mutable>
      %22 = ttng.async_tma_copy_local_to_global %5[%12, %13] %8 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 2 : i32} : !tt.tensordesc<128x256xf32, #shared>, !ttg.memdesc<128x256xf32, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %22   {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 0>} %token_1 : !ttg.async.token
    } {async_task_id = array<i32: 0, 1, 2, 3>, tt.data_partition_factor = 1 : i32, tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "load", "computation"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
