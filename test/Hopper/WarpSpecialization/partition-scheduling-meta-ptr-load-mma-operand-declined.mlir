// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta | FileCheck %s
// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta="merge-epilogue-to-computation=true" | FileCheck %s --check-prefix=MERGE

// Pointer-loaded MMA operand chains that schedulePtrLoadOperandChains must
// leave alone (real pre-PSM IR). Each keeps the partitions of the pass without
// that step: a chain op it moved would show the accumulator consumer's
// partition.

// The A operand adds a TMA-loaded tile to the pointer-loaded one. The
// descriptor-load user walk puts the chain in the epilogue; under
// merge-epilogue-to-computation the chain stays unscheduled.
// CHECK-LABEL: @gemm_ptr_a_mixed_desc
// CHECK: tt.load %{{[0-9]+}} {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>
// CHECK: arith.addf {{.*}}ttg.partition = array<i32: 0>
// CHECK: ttng.tmem_alloc {{.*}}ttg.partition = array<i32: 0>{{.*}} -> !ttg.memdesc<128x64xbf16
// CHECK: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 1>
// MERGE-LABEL: @gemm_ptr_a_mixed_desc
// MERGE: tt.load %{{[0-9]+}} {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>
// MERGE: arith.addf %{{[0-9]+}}, %{{[0-9]+}} {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32
// MERGE: ttng.tmem_alloc %{{[0-9]+}} {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16
// MERGE: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 0>

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @gemm_ptr_a_mixed_desc(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<f32>) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c256_i64 = arith.constant 256 : i64
    %c256_i32 = arith.constant 256 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<256> : tensor<128x1xi32, #blocked>
    %c4_i32 = arith.constant 4 : i32
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %1 = tt.make_tensor_descriptor %arg2, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<64x128xbf16, #shared>
    %2 = tt.make_tensor_descriptor %arg3, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared1>
    %3 = tt.get_program_id x : i32
    %4 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    scf.for %arg4 = %3 to %c4_i32 step %c148_i32  : i32 {
      %7 = arith.divsi %arg4, %c2_i32 : i32
      %8 = arith.muli %7, %c128_i32 : i32
      %9 = arith.remsi %arg4, %c2_i32 : i32
      %10 = arith.muli %9, %c128_i32 : i32
      %11 = tt.splat %8 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %12 = arith.addi %11, %4 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %13 = tt.expand_dims %12 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
      %14 = arith.muli %13, %cst : tensor<128x1xi32, #blocked>
      %15 = tt.addptr %6, %14 : tensor<128x1x!tt.ptr<f32>, #blocked>, tensor<128x1xi32, #blocked>
      %16 = tt.broadcast %15 : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x64x!tt.ptr<f32>, #blocked>
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %17 = ttng.tmem_store %cst_0, %result[%token], %true : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %18:2 = scf.for %arg5 = %c0_i32 to %c256_i32 step %c64_i32 iter_args(%arg6 = %false, %arg7 = %17) -> (i1, !ttg.async.token)  : i32 {
        %22 = tt.splat %arg5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %23 = arith.addi %22, %5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %24 = tt.expand_dims %23 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
        %25 = tt.broadcast %24 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x64xi32, #blocked> -> tensor<128x64xi32, #blocked>
        %26 = tt.addptr %16, %25 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>, #blocked>, tensor<128x64xi32, #blocked>
        %27 = tt.load %26 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>, #blocked>
        %28 = tt.descriptor_load %0[%8, %arg5] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
        %29 = ttg.convert_layout %28 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xbf16, #blocked1> -> tensor<128x64xbf16, #blocked>
        %30 = arith.extf %29 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xbf16, #blocked> to tensor<128x64xf32, #blocked>
        %31 = arith.addf %27, %30 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32, #blocked>
        %32 = ttg.convert_layout %31 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32, #blocked> -> tensor<128x64xf32, #blocked1>
        %33 = arith.truncf %32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32, #blocked1> to tensor<128x64xbf16, #blocked1>
        %34 = ttg.convert_layout %33 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xbf16, #blocked1> -> tensor<128x64xbf16, #linear1>
        %result_3 = ttng.tmem_alloc %34 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #linear1>) -> !ttg.memdesc<128x64xbf16, #tmem1, #ttng.tensor_memory>
        %35 = tt.descriptor_load %1[%arg5, %10] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<64x128xbf16, #shared> -> tensor<64x128xbf16, #blocked2>
        %36 = ttg.local_alloc %35 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<64x128xbf16, #blocked2>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
        %37 = ttng.tc_gen5_mma %result_3, %36, %result[%arg7], %arg6, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x64xbf16, #tmem1, #ttng.tensor_memory>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %37 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_1, %token_2 = ttng.tmem_load %result[%18#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %19 = ttg.convert_layout %result_1 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked3>
      %20 = ttg.local_alloc %19 : (tensor<128x128xf32, #blocked3>) -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
      %21 = ttng.async_tma_copy_local_to_global %2[%8, %10] %20 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %21   : !ttg.async.token
    } {tt.warp_specialize}
    tt.return
  }
}


// -----

// The loaded fp32 tile also feeds a row sum, a user outside the chain.
// CHECK-LABEL: @gemm_ptr_a_extra_user
// CHECK: tt.load %{{[0-9]+}} {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>
// CHECK: arith.truncf %{{[0-9]+}} {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32
// CHECK: ttng.tmem_alloc %{{[0-9]+}} {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16
// CHECK: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 1>
// MERGE-LABEL: @gemm_ptr_a_extra_user
// MERGE: tt.load %{{[0-9]+}} {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>
// MERGE: arith.truncf %{{[0-9]+}} {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32
// MERGE: ttng.tmem_alloc %{{[0-9]+}} {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16
// MERGE: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 0>

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @gemm_ptr_a_extra_user(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<f32>, %arg3: !tt.ptr<f32>) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c256_i64 = arith.constant 256 : i64
    %c256_i32 = arith.constant 256 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<256> : tensor<128x1xi32, #blocked>
    %c4_i32 = arith.constant 4 : i32
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg1, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<64x128xbf16, #shared>
    %1 = tt.make_tensor_descriptor %arg2, [%c256_i32, %c256_i32], [%c256_i64, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared1>
    %2 = tt.get_program_id x : i32
    %3 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #blocked1>
    %5 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    scf.for %arg4 = %2 to %c4_i32 step %c148_i32  : i32 {
      %7 = arith.divsi %arg4, %c2_i32 : i32
      %8 = arith.muli %7, %c128_i32 : i32
      %9 = arith.remsi %arg4, %c2_i32 : i32
      %10 = arith.muli %9, %c128_i32 : i32
      %11 = tt.splat %8 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %12 = tt.splat %8 : i32 -> tensor<128xi32, #blocked1>
      %13 = arith.addi %11, %3 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %14 = arith.addi %12, %4 : tensor<128xi32, #blocked1>
      %15 = tt.expand_dims %13 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
      %16 = arith.muli %15, %cst : tensor<128x1xi32, #blocked>
      %17 = tt.addptr %6, %16 : tensor<128x1x!tt.ptr<f32>, #blocked>, tensor<128x1xi32, #blocked>
      %18 = tt.broadcast %17 : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x64x!tt.ptr<f32>, #blocked>
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %19 = ttng.tmem_store %cst_1, %result[%token], %true : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %20:3 = scf.for %arg5 = %c0_i32 to %c256_i32 step %c64_i32 iter_args(%arg6 = %cst_0, %arg7 = %false, %arg8 = %19) -> (tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, i1, !ttg.async.token)  : i32 {
        %30 = tt.splat %arg5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %31 = arith.addi %30, %5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %32 = tt.expand_dims %31 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x64xi32, #blocked>
        %33 = tt.broadcast %32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x64xi32, #blocked> -> tensor<128x64xi32, #blocked>
        %34 = tt.addptr %18, %33 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>, #blocked>, tensor<128x64xi32, #blocked>
        %35 = tt.load %34 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x64x!tt.ptr<f32>, #blocked>
        %36 = "tt.reduce"(%35) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
        ^bb0(%arg9: f32, %arg10: f32):
          %43 = arith.addf %arg9, %arg10 : f32
          tt.reduce.return %43 : f32
        }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %37 = arith.addf %arg6, %36 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %38 = arith.truncf %35 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32, #blocked> to tensor<128x64xbf16, #blocked>
        %39 = ttg.convert_layout %38 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xbf16, #blocked> -> tensor<128x64xbf16, #linear1>
        %result_4 = ttng.tmem_alloc %39 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #linear1>) -> !ttg.memdesc<128x64xbf16, #tmem1, #ttng.tensor_memory>
        %40 = tt.descriptor_load %0[%arg5, %10] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<64x128xbf16, #shared> -> tensor<64x128xbf16, #blocked2>
        %41 = ttg.local_alloc %40 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<64x128xbf16, #blocked2>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
        %42 = ttng.tc_gen5_mma %result_4, %41, %result[%arg8], %arg7, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x64xbf16, #tmem1, #ttng.tensor_memory>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %37, %true, %42 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_2, %token_3 = ttng.tmem_load %result[%20#2] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %21 = ttg.convert_layout %result_2 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked3>
      %22 = ttg.local_alloc %21 : (tensor<128x128xf32, #blocked3>) -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
      %23 = ttng.async_tma_copy_local_to_global %1[%8, %10] %22 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %23   : !ttg.async.token
      %24 = arith.divsi %10, %c128_i32 : i32
      %25 = arith.muli %24, %c256_i32 : i32
      %26 = tt.addptr %arg3, %25 : !tt.ptr<f32>, i32
      %27 = tt.splat %26 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #blocked1>
      %28 = tt.addptr %27, %14 : tensor<128x!tt.ptr<f32>, #blocked1>, tensor<128xi32, #blocked1>
      %29 = ttg.convert_layout %20#0 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128xf32, #blocked1>
      tt.store %28, %29 : tensor<128x!tt.ptr<f32>, #blocked1>
    } {tt.warp_specialize}
    tt.return
  }
}


// -----

// Attention forward with a pointer-loaded score bias: P comes from the QK
// MMA's tmem_load and the bias. P stays in the computation partition rather
// than moving to the PV accumulator's correction partition.
// CHECK-LABEL: @attn_ptr_bias
// CHECK: tt.load %{{[0-9]+}} {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x128x!tt.ptr<f32>
// CHECK: arith.addf {{.*}}ttg.partition = array<i32: 4>{{.*}} : tensor<128x128xf32
// CHECK: arith.truncf {{.*}}ttg.partition = array<i32: 4>{{.*}} to tensor<128x128xbf16
// CHECK: ttng.tmem_alloc {{.*}}ttg.partition = array<i32: 4>{{.*}} -> !ttg.memdesc<128x128xbf16
// CHECK: ttg.partition.types = ["correction", "gemm", "epilogue", "load", "computation"]
// MERGE-LABEL: @attn_ptr_bias
// MERGE: tt.load %{{[0-9]+}} {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x128x!tt.ptr<f32>
// MERGE: arith.addf {{.*}}ttg.partition = array<i32: 3>{{.*}} : tensor<128x128xf32
// MERGE: arith.truncf {{.*}}ttg.partition = array<i32: 3>{{.*}} to tensor<128x128xbf16
// MERGE: ttng.tmem_alloc {{.*}}ttg.partition = array<i32: 3>{{.*}} -> !ttg.memdesc<128x128xbf16
// MERGE: ttg.partition.types = ["correction", "gemm", "load", "computation"]

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @attn_ptr_bias(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<f32>, %arg4: !tt.ptr<bf16>) attributes {noinline = false} {
    %false = arith.constant false
    %cst = arith.constant dense<0xFF800000> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<0xFF800000> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>
    %cst_1 = arith.constant dense<0xFF800000> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>>
    %cst_2 = arith.constant dense<1.000000e+00> : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_3 = arith.constant dense<1024> : tensor<128x1xi32, #blocked>
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c64_i32 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %true = arith.constant true
    %cst_4 = arith.constant dense<1.250000e-01> : tensor<128x128xf32, #linear1>
    %cst_5 = arith.constant dense<0.000000e+00> : tensor<128x64xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg0, [%c1024_i32, %c64_i32], [%c64_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %1 = tt.make_tensor_descriptor %arg1, [%c1024_i32, %c64_i32], [%c64_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %2 = tt.make_tensor_descriptor %arg2, [%c1024_i32, %c64_i32], [%c64_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %3 = tt.make_tensor_descriptor %arg4, [%c1024_i32, %c64_i32], [%c64_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %4 = tt.get_program_id x : i32
    %5 = arith.muli %4, %c128_i32 : i32
    %6 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %7 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %8 = tt.splat %5 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %9 = arith.addi %8, %6 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %10 = tt.descriptor_load %0[%5, %c0_i32] : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
    %11 = ttg.local_alloc %10 : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
    %12 = tt.expand_dims %9 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
    %13 = arith.muli %12, %cst_3 : tensor<128x1xi32, #blocked>
    %14 = tt.splat %arg3 : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    %15 = tt.addptr %14, %13 : tensor<128x1x!tt.ptr<f32>, #blocked>, tensor<128x1xi32, #blocked>
    %16 = tt.broadcast %15 : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x128x!tt.ptr<f32>, #blocked>
    %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %result_6, %token_7 = ttng.tmem_alloc : () -> (!ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %17 = ttng.tmem_store %cst_5, %result_6[%token_7], %true : tensor<128x64xf32, #linear> -> !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable>
    %18:7 = scf.for %arg5 = %c0_i32 to %c1024_i32 step %c128_i32 iter_args(%arg6 = %cst, %arg7 = %cst_2, %arg8 = %cst_1, %arg9 = %cst_0, %arg10 = %false, %arg11 = %token, %arg12 = %17) -> (tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>, i1, !ttg.async.token, !ttg.async.token)  : i32 {
      %28 = tt.descriptor_load %1[%arg5, %c0_i32] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
      %29 = ttg.local_alloc %28 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
      %30 = ttg.memdesc_trans %29 {loop.cluster = 2 : i32, loop.stage = 0 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared, #smem> -> !ttg.memdesc<64x128xbf16, #shared1, #smem>
      %31 = ttng.tc_gen5_mma %11, %30, %result[%arg11], %false, %true {loop.cluster = 2 : i32, loop.stage = 0 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared1, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %32 = tt.splat %arg5 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %33 = arith.addi %32, %7 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %34 = tt.expand_dims %33 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
      %35 = tt.broadcast %34 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x128xi32, #blocked> -> tensor<128x128xi32, #blocked>
      %36 = tt.addptr %16, %35 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x128x!tt.ptr<f32>, #blocked>, tensor<128x128xi32, #blocked>
      %37 = tt.load %36 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x128x!tt.ptr<f32>, #blocked>
      %result_10, %token_11 = ttng.tmem_load %result[%31] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear1>
      %38 = arith.mulf %result_10, %cst_4 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #linear1>
      %39 = ttg.convert_layout %38 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #linear1> -> tensor<128x128xf32, #blocked>
      %40 = arith.addf %39, %37 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #blocked>
      %41 = ttg.convert_layout %40 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #blocked> -> tensor<128x128xf32, #linear>
      %42 = ttg.convert_layout %40 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #blocked> -> tensor<128x128xf32, #linear1>
      %43 = "tt.reduce"(%40) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
      ^bb0(%arg13: f32, %arg14: f32):
        %72 = arith.maxnumf %arg13, %arg14 : f32
        tt.reduce.return %72 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %44 = "tt.reduce"(%41) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
      ^bb0(%arg13: f32, %arg14: f32):
        %72 = arith.maxnumf %arg13, %arg14 : f32
        tt.reduce.return %72 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xf32, #linear>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>
      %45 = "tt.reduce"(%42) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
      ^bb0(%arg13: f32, %arg14: f32):
        %72 = arith.maxnumf %arg13, %arg14 : f32
        tt.reduce.return %72 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xf32, #linear1>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>>
      %46 = arith.maxnumf %arg6, %43 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %47 = arith.maxnumf %arg9, %44 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>
      %48 = arith.maxnumf %arg8, %45 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>>
      %49 = tt.expand_dims %46 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xf32, #blocked>
      %50 = tt.expand_dims %48 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>> -> tensor<128x1xf32, #linear1>
      %51 = tt.broadcast %49 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x1xf32, #blocked> -> tensor<128x128xf32, #blocked>
      %52 = tt.broadcast %50 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x1xf32, #linear1> -> tensor<128x128xf32, #linear1>
      %53 = arith.subf %40, %51 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #blocked>
      %54 = arith.subf %42, %52 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #linear1>
      %55 = math.exp2 %53 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #blocked>
      %56 = math.exp2 %54 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #linear1>
      %57 = arith.subf %arg9, %47 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>
      %58 = arith.subf %arg6, %46 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %59 = math.exp2 %57 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>
      %60 = math.exp2 %58 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %61 = arith.mulf %arg7, %60 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %62 = "tt.reduce"(%55) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
      ^bb0(%arg13: f32, %arg14: f32):
        %72 = arith.addf %arg13, %arg14 : f32
        tt.reduce.return %72 : f32
      }) {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xf32, #blocked>) -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %63 = arith.addf %61, %62 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %64 = tt.expand_dims %59 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>> -> tensor<128x1xf32, #linear>
      %65 = tt.broadcast %64 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x1xf32, #linear> -> tensor<128x64xf32, #linear>
      %result_12, %token_13 = ttng.tmem_load %result_6[%arg12] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear>
      %66 = arith.mulf %result_12, %65 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32, #linear>
      %67 = tt.descriptor_load %2[%arg5, %c0_i32] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
      %68 = ttg.local_alloc %67 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
      %69 = arith.truncf %56 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #linear1> to tensor<128x128xbf16, #linear1>
      %result_14 = ttng.tmem_alloc %69 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xbf16, #linear1>) -> !ttg.memdesc<128x128xbf16, #tmem, #ttng.tensor_memory>
      %70 = ttng.tmem_store %66, %result_6[%token_13], %true {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x64xf32, #linear> -> !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable>
      %71 = ttng.tc_gen5_mma %result_14, %68, %result_6[%70], %arg10, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x128xbf16, #tmem, #ttng.tensor_memory>, !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable>
      scf.yield %46, %63, %48, %47, %true, %token_11, %71 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>>, tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear}>>, i1, !ttg.async.token, !ttg.async.token
    } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize}
    %result_8, %token_9 = ttng.tmem_load %result_6[%18#6] : !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable> -> tensor<128x64xf32, #linear>
    %19 = ttg.convert_layout %result_8 : tensor<128x64xf32, #linear> -> tensor<128x64xf32, #linear1>
    %20 = ttg.convert_layout %18#1 : tensor<128xf32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>>
    %21 = tt.expand_dims %20 {axis = 1 : i32} : tensor<128xf32, #ttg.slice<{dim = 1, parent = #linear1}>> -> tensor<128x1xf32, #linear1>
    %22 = tt.broadcast %21 : tensor<128x1xf32, #linear1> -> tensor<128x64xf32, #linear1>
    %23 = arith.divf %19, %22 : tensor<128x64xf32, #linear1>
    %24 = arith.truncf %23 : tensor<128x64xf32, #linear1> to tensor<128x64xbf16, #linear1>
    %25 = ttg.convert_layout %24 : tensor<128x64xbf16, #linear1> -> tensor<128x64xbf16, #blocked1>
    %26 = ttg.local_alloc %25 : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    %27 = ttng.async_tma_copy_local_to_global %3[%5, %c0_i32] %26 : !tt.tensordesc<128x64xbf16, #shared>, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %27   : !ttg.async.token
    tt.return
  }
}

