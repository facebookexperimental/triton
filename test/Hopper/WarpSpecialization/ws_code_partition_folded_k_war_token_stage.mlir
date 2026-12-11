// RUN: triton-opt %s '--nvgpu-test-ws-code-partition=num-buffers=2' | FileCheck %s
// RUN: triton-opt %s '--nvgpu-test-ws-code-partition=num-buffers=2' | FileCheck %s --check-prefix=DRAIN

// Memory-planner output for the persistent 2CTA fp32 GEMM of
// ws_memory_planner_folded_k_staging_reuse.mlir: K == BLOCK_K, so the tile
// loop has no inner loop and is software-pipelined, and the TMA store staging
// reuses the A operand's SMEM. The cross-tile WAR token must take the stage of
// the ops it brackets in its own task: the acquire (load task 1) the operand
// loads' stage 0, the release (store task 0) the staging stores' stage 1.

// CHECK-DAG: nvws.producer_acquire {{.*}}async_task_id = array<i32: 1>{{.*}}guardedBufferIds = array<i32: 0, 2>{{.*}}loop.stage = 0
// CHECK-DAG: nvws.consumer_release {{.*}}async_task_id = array<i32: 0>{{.*}}guardedBufferIds = array<i32: 0, 2>{{.*}}loop.stage = 1

// The store-wait reorder can move the last stores' waits into the next
// iteration, past the release, so the release follows a drain of the stores'
// shared-memory reads.
// DRAIN: ttng.async_tma_store_wait {async_task_id = array<i32: 0>{{.*}}pendings = 0 : i32, read_only}
// DRAIN-NEXT: nvws.consumer_release {{.*}}guardedBufferIds = array<i32: 0, 2>

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [4, 1, 4], threadsPerWarp = [1, 1, 32], warpsPerCTA = [2, 2, 1], order = [2, 1, 0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [4, 4, 1], threadsPerWarp = [1, 32, 1], warpsPerCTA = [2, 1, 2], order = [1, 2, 0]}>
#blocked5 = #ttg.blocked<{sizePerThread = [1, 2, 4], threadsPerWarp = [2, 1, 16], warpsPerCTA = [4, 1, 1], order = [1, 2, 0]}>
#blocked6 = #ttg.blocked<{sizePerThread = [1, 4, 2], threadsPerWarp = [2, 16, 1], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#blocked7 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 0, 1], [0, 64, 0], [0, 1, 0], [0, 2, 0], [8, 0, 0], [16, 0, 0], [32, 0, 0], [64, 0, 0]], lane = [[0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [1, 0, 0]], warp = [[2, 0, 0], [4, 0, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 64], [0, 1], [0, 2], [8, 0], [16, 0], [32, 0], [64, 0]], lane = [[0, 4], [0, 8], [0, 16], [0, 32], [1, 0]], warp = [[2, 0], [4, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1_i64 = arith.constant {async_task_id = array<i32: 0, 1>} 1 : i64
    %c8192_i64 = arith.constant {async_task_id = array<i32: 0, 1>} 8192 : i64
    %c8192_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 8192 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 128 : i32
    %c128_i64 = arith.constant {async_task_id = array<i32: 1>} 128 : i64
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 148 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 8 : i32
    %c256_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 256 : i32
    %c64_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 64 : i32
    %c192_i32 = arith.constant {async_task_id = array<i32: 0>} 192 : i32
    %c2048_i32 = arith.constant {async_task_id = array<i32: 0, 1>} 2048 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
    %cst = arith.constant {async_task_id = array<i32: 0>} dense<0.000000e+00> : tensor<128x256xf32, #blocked>
    %0 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 0 : i32} : () -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
    %1 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 1 : i32} : () -> !ttg.memdesc<128x256xf32, #shared, #smem, mutable>
    %2 = tt.make_tensor_descriptor %arg2, [%c8192_i32, %c8192_i32], [%c8192_i64, %c1_i64] {async_task_id = array<i32: 0>} : !tt.ptr<f32>, !tt.tensordesc<128x64xf32, #shared>
    %3 = tt.get_program_id x {async_task_id = array<i32: 0, 1>} : i32
    %4 = tt.make_tensor_descriptor %arg0, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] {async_task_id = array<i32: 1>} : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared>
    %5 = tt.make_tensor_descriptor %arg1, [%c128_i32, %c8192_i32], [%c8192_i64, %c1_i64] {async_task_id = array<i32: 1>} : !tt.ptr<f32>, !tt.tensordesc<128x256xf32, #shared>
    %6 = arith.subi %3, %c148_i32 {async_task_id = array<i32: 0>} : i32
    %7 = ttg.local_alloc {allocation.reuseTarget = 0 : i32, allocation.shareGroup = 2 : i32, buffer.copy = 1 : i32, buffer.id = 2 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
    %8 = ttg.local_alloc {allocation.reuseTarget = 0 : i32, allocation.shareGroup = 2 : i32, buffer.copy = 1 : i32, buffer.id = 2 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
    %9 = ttg.local_alloc {allocation.reuseTarget = 0 : i32, allocation.shareGroup = 2 : i32, buffer.copy = 1 : i32, buffer.id = 2 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
    %10 = ttg.local_alloc {allocation.reuseTarget = 0 : i32, allocation.shareGroup = 2 : i32, buffer.copy = 1 : i32, buffer.id = 2 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
    %11 = scf.for %arg4 = %3 to %c2048_i32 step %c148_i32 iter_args(%arg5 = %6) -> (i32)  : i32 {
      %12 = arith.divsi %arg4, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %13 = arith.muli %12, %c8_i32 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %14 = arith.subi %c64_i32, %13 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %15 = arith.minsi %14, %c8_i32 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %16 = arith.remsi %arg4, %15 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %17 = arith.addi %13, %16 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %18 = arith.remsi %arg4, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %19 = arith.divsi %18, %15 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %20 = arith.muli %17, %c128_i32 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %21 = arith.muli %19, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      nvws.descriptor_load %4[%20, %c0_i32] 65536 %0 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<128x128xf32, #shared>, i32, i32, !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
      %22 = ttg.local_load %0 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<128x128xf32, #shared, #smem, mutable> -> tensor<128x128xf32, #blocked1>
      nvws.descriptor_load %5[%c0_i32, %21] 131072 %1 {async_task_id = array<i32: 1>, loop.cluster = 1 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<128x256xf32, #shared>, i32, i32, !ttg.memdesc<128x256xf32, #shared, #smem, mutable>
      %23 = ttg.local_load %1 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<128x256xf32, #shared, #smem, mutable> -> tensor<128x256xf32, #blocked2>
      %24 = ttg.convert_layout %22 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x128xf32, #blocked1> -> tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
      %25 = ttg.convert_layout %23 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xf32, #blocked2> -> tensor<128x256xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
      %26 = tt.dot %24, %25, %cst {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32, two_ctas} : tensor<128x128xf32, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> * tensor<128x256xf32, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<128x256xf32, #blocked>
      %27 = arith.addi %arg5, %c148_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %28 = arith.divsi %27, %c256_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %29 = arith.muli %28, %c8_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %30 = arith.subi %c64_i32, %29 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %31 = arith.minsi %30, %c8_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %32 = arith.remsi %27, %31 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %33 = arith.addi %29, %32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %34 = arith.remsi %27, %c256_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %35 = arith.divsi %34, %31 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %36 = arith.muli %33, %c128_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %37 = arith.muli %35, %c256_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %38 = tt.reshape %26 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xf32, #blocked> -> tensor<128x2x128xf32, #blocked3>
      %39 = tt.trans %38 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32, order = array<i32: 0, 2, 1>} : tensor<128x2x128xf32, #blocked3> -> tensor<128x128x2xf32, #blocked4>
      %40 = ttg.convert_layout %39 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x128x2xf32, #blocked4> -> tensor<128x128x2xf32, #linear>
      %outLHS, %outRHS = tt.split %40 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x128x2xf32, #linear> -> tensor<128x128xf32, #linear1>
      %41 = tt.reshape %outLHS {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x128xf32, #linear1> -> tensor<128x2x64xf32, #blocked5>
      %42 = tt.trans %41 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #blocked5> -> tensor<128x64x2xf32, #blocked6>
      %outLHS_0, %outRHS_1 = tt.split %42 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64x2xf32, #blocked6> -> tensor<128x64xf32, #blocked7>
      %43 = tt.reshape %outRHS {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x128xf32, #linear1> -> tensor<128x2x64xf32, #blocked5>
      %44 = tt.trans %43 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32, order = array<i32: 0, 2, 1>} : tensor<128x2x64xf32, #blocked5> -> tensor<128x64x2xf32, #blocked6>
      %outLHS_2, %outRHS_3 = tt.split %44 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64x2xf32, #blocked6> -> tensor<128x64xf32, #blocked7>
      ttg.local_store %outLHS_0, %7 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64xf32, #blocked7> -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
      %45 = ttng.async_tma_copy_local_to_global %2[%36, %37] %7 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !tt.tensordesc<128x64xf32, #shared>, !ttg.memdesc<128x64xf32, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %45   {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.async.token
      %46 = arith.addi %37, %c64_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      ttg.local_store %outRHS_1, %8 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64xf32, #blocked7> -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
      %47 = ttng.async_tma_copy_local_to_global %2[%36, %46] %8 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !tt.tensordesc<128x64xf32, #shared>, !ttg.memdesc<128x64xf32, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %47   {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.async.token
      %48 = arith.addi %37, %c128_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      ttg.local_store %outLHS_2, %9 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64xf32, #blocked7> -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
      %49 = ttng.async_tma_copy_local_to_global %2[%36, %48] %9 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !tt.tensordesc<128x64xf32, #shared>, !ttg.memdesc<128x64xf32, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %49   {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.async.token
      %50 = arith.addi %37, %c192_i32 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      ttg.local_store %outRHS_3, %10 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x64xf32, #blocked7> -> !ttg.memdesc<128x64xf32, #shared, #smem, mutable>
      %51 = ttng.async_tma_copy_local_to_global %2[%36, %50] %10 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !tt.tensordesc<128x64xf32, #shared>, !ttg.memdesc<128x64xf32, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %51   {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 0>} %27 : i32
    } {async_task_id = array<i32: 0, 1>, tt.data_partition_factor = 1 : i32, tt.scheduled_max_stage = 1 : i32, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
