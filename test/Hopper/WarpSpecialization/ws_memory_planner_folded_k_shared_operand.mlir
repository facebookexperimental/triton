// RUN: triton-opt %s --nvgpu-test-ws-memory-planner="num-buffers=2 smem-budget=232448" | FileCheck %s

// Persistent bf16 GEMM at K == BLOCK_K (256x256x128, DATA_PARTITION_FACTOR=2,
// EPILOGUE_SUBTILE=1): both data partitions' MMAs read the B operand. Each
// partition's TMA store staging is fed by only one of them, so aliasing B would
// let one partition's staging write overwrite B while the other partition's MMA
// still reads it. The staging must not reuse B.

// CHECK-LABEL: tt.func public @gemm
// CHECK-NOT: allocation.reuseTarget

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @gemm(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1_i64 = arith.constant {async_task_id = array<i32: 1, 2>} 1 : i64
    %c8192_i64 = arith.constant {async_task_id = array<i32: 1, 2>} 8192 : i64
    %c8192_i32 = arith.constant {async_task_id = array<i32: 1, 2>} 8192 : i32
    %c32_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 32 : i32
    %c128_i32 = arith.constant {async_task_id = array<i32: 1, 2>} 128 : i32
    %c128_i64 = arith.constant {async_task_id = array<i32: 2>} 128 : i64
    %c148_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3, 4>} 148 : i32
    %c256_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 256 : i32
    %c1024_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2, 3, 4>} 1024 : i32
    %c0_i32 = arith.constant {async_task_id = array<i32: 2>} 0 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 0, 1, 2>} 8 : i32
    %true = arith.constant {async_task_id = array<i32: 3>} true
    %false = arith.constant {async_task_id = array<i32: 3>} false
    %0 = ttg.local_alloc : () -> !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    %2 = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    %3 = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2, 3, 4>} : i32
    %4 = tt.make_tensor_descriptor %arg1, [%c128_i32, %c8192_i32], [%c8192_i64, %c1_i64] {async_task_id = array<i32: 2>} : !tt.ptr<bf16>, !tt.tensordesc<128x256xbf16, #shared>
    %5 = arith.subi %3, %c148_i32 {async_task_id = array<i32: 1>} : i32
    %6 = tt.make_tensor_descriptor %arg2, [%c8192_i32, %c8192_i32], [%c8192_i64, %c1_i64] {async_task_id = array<i32: 1>} : !tt.ptr<bf16>, !tt.tensordesc<128x256xbf16, #shared>
    %7 = tt.make_tensor_descriptor %arg0, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] {async_task_id = array<i32: 2>} : !tt.ptr<bf16>, !tt.tensordesc<128x128xbf16, #shared>
    %result, %token = ttng.tmem_alloc {async_task_id = array<i32: 3, 4>} : () -> (!ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %8 = ttg.local_alloc : () -> !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>
    %9 = tt.make_tensor_descriptor %arg2, [%c8192_i32, %c8192_i32], [%c8192_i64, %c1_i64] {async_task_id = array<i32: 1>} : !tt.ptr<bf16>, !tt.tensordesc<128x256xbf16, #shared>
    %10 = tt.make_tensor_descriptor %arg0, [%c8192_i32, %c128_i32], [%c128_i64, %c1_i64] {async_task_id = array<i32: 2>} : !tt.ptr<bf16>, !tt.tensordesc<128x128xbf16, #shared>
    %result_0, %token_1 = ttng.tmem_alloc {async_task_id = array<i32: 0, 3>} : () -> (!ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %11 = ttg.local_alloc : () -> !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>
    %12:3 = scf.for %arg4 = %3 to %c1024_i32 step %c148_i32 iter_args(%arg5 = %5, %arg6 = %token, %arg7 = %token_1) -> (i32, !ttg.async.token, !ttg.async.token)  : i32 {
      %13 = arith.divsi %arg4, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %14 = arith.divsi %arg4, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %15 = arith.divsi %arg4, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %16 = arith.divsi %arg4, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %17 = arith.divsi %arg4, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %18 = arith.muli %14, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %19 = arith.muli %13, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %20 = arith.muli %16, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %21 = arith.muli %15, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %22 = arith.muli %17, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %23 = arith.subi %c32_i32, %19 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %24 = arith.subi %c32_i32, %21 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %25 = arith.subi %c32_i32, %22 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %26 = arith.minsi %23, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %27 = arith.minsi %24, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %28 = arith.minsi %25, %c8_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %29 = arith.remsi %arg4, %26 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %30 = arith.remsi %arg4, %27 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %31 = arith.addi %18, %29 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %32 = arith.addi %20, %30 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %33 = arith.remsi %arg4, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %34 = arith.divsi %33, %28 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %35 = arith.muli %31, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %36 = arith.muli %32, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %37 = arith.addi %35, %c128_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      %38 = arith.muli %34, %c256_i32 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
      nvws.descriptor_load %4[%c0_i32, %38] 65536 %0 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<128x256xbf16, #shared>, i32, i32, !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>
      nvws.descriptor_load %7[%36, %c0_i32] 32768 %1 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<128x128xbf16, #shared>, i32, i32, !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
      nvws.descriptor_load %10[%37, %c0_i32] 32768 %2 {async_task_id = array<i32: 2>, loop.cluster = 1 : i32, loop.stage = 0 : i32, multicast = false} : !tt.tensordesc<128x128xbf16, #shared>, i32, i32, !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
      %39 = arith.addi %arg5, %c148_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %40 = arith.divsi %39, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %41 = arith.muli %40, %c8_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %42 = arith.subi %c32_i32, %41 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %43 = arith.minsi %42, %c8_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %44 = arith.remsi %39, %43 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %45 = arith.addi %41, %44 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %46 = arith.remsi %39, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %47 = arith.divsi %46, %43 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %48 = arith.muli %45, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %49 = arith.addi %48, %c128_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %50 = arith.muli %47, %c256_i32 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : i32
      %51 = ttng.tc_gen5_mma %1, %0, %result[%arg6], %false, %true {async_task_id = array<i32: 3>, loop.cluster = 1 : i32, loop.stage = 0 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
      %result_2, %token_3 = ttng.tmem_load %result[%51] {async_task_id = array<i32: 4>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x256xf32, #linear>
      %52 = ttg.convert_layout %result_2 {async_task_id = array<i32: 4>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xf32, #linear> -> tensor<128x256xf32, #linear1>
      %53 = arith.truncf %52 {async_task_id = array<i32: 4>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xf32, #linear1> to tensor<128x256xbf16, #linear1>
      %54 = ttg.convert_layout %53 {async_task_id = array<i32: 4>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xbf16, #linear1> -> tensor<128x256xbf16, #blocked>
      ttg.local_store %54, %8 {async_task_id = array<i32: 4>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xbf16, #blocked> -> !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>
      %55 = ttng.async_tma_copy_local_to_global %6[%48, %50] %8 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !tt.tensordesc<128x256xbf16, #shared>, !ttg.memdesc<128x256xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %55   {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.async.token
      %56 = ttng.tc_gen5_mma %2, %0, %result_0[%arg7], %false, %true {async_task_id = array<i32: 3>, loop.cluster = 1 : i32, loop.stage = 0 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
      %result_4, %token_5 = ttng.tmem_load %result_0[%56] {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x256xf32, #linear>
      %57 = ttg.convert_layout %result_4 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xf32, #linear> -> tensor<128x256xf32, #linear1>
      %58 = arith.truncf %57 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xf32, #linear1> to tensor<128x256xbf16, #linear1>
      %59 = ttg.convert_layout %58 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xbf16, #linear1> -> tensor<128x256xbf16, #blocked>
      ttg.local_store %59, %11 {async_task_id = array<i32: 0>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : tensor<128x256xbf16, #blocked> -> !ttg.memdesc<128x256xbf16, #shared, #smem, mutable>
      %60 = ttng.async_tma_copy_local_to_global %9[%49, %50] %11 {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !tt.tensordesc<128x256xbf16, #shared>, !ttg.memdesc<128x256xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %60   {async_task_id = array<i32: 1>, loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.async.token
      scf.yield {async_task_id = array<i32: 1, 3>} %39, %token_3, %token_5 : i32, !ttg.async.token, !ttg.async.token
    } {async_task_id = array<i32: 0, 1, 2, 3, 4>, tt.data_partition_factor = 2 : i32, tt.scheduled_max_stage = 1 : i32, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32, 0 : i32, 1 : i32, 0 : i32], ttg.partition.types = ["computation", "epilogue", "load", "gemm", "computation"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
