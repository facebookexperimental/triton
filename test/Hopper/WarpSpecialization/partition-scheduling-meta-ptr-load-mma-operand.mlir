// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta | FileCheck %s --check-prefix=PSM
// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448" | FileCheck %s --check-prefix=WS
// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta="merge-epilogue-to-computation=true" | FileCheck %s --check-prefix=MERGE
// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta="merge-epilogue-to-computation=true" --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448" | FileCheck %s --check-prefix=MERGEWS

// Persistent GEMM whose A operand is a masked pointer tt.load of fp32,
// truncated to bf16 and placed in TMEM for the MMA (B comes through TMA).
// The pointer load is not a TMA producer, so partition scheduling used to
// leave the load, its truncf and the operand tmem_alloc unscheduled, and
// task-id propagation then put them in the MMA's partition. The async MMA
// read a same-partition TMEM buffer that the next iteration rewrote with no
// barrier in between, and the TMEM memory planner found no channel for it and
// asserted (`Start <= End` in Allocation.h). The chain must instead go to the
// partition that consumes the MMA's accumulator (the default/epilogue
// partition here, the computation partition under
// merge-epilogue-to-computation, where no default partition exists), so the
// operand reaches the MMA through a TMEM channel.

// PSM-LABEL: @gemm_ptr_a
// PSM: tt.load {{.*}}ttg.partition = array<i32: 0>{{.*}} : tensor<128x128x!tt.ptr<f32>
// PSM: arith.truncf {{.*}}ttg.partition = array<i32: 0>
// PSM: ttng.tmem_alloc {{.*}}ttg.partition = array<i32: 0>{{.*}} -> !ttg.memdesc<128x128xbf16
// PSM: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 1>

// The operand buffer is a 2-copy channel: the default task waits for the slot
// to be released (backward), stores, and signals it full; the MMA task waits
// for it full and the async MMA releases it on completion (its second
// completion barrier).
// WS-LABEL: @gemm_ptr_a
// WS: ttng.tmem_alloc {buffer.copy = 2 : i32, buffer.id = [[AID:[0-9]+]] : i32} : () -> (!ttg.memdesc<2x128x128xbf16
// WS: ttg.warp_specialize
// WS: default
// WS: ttng.wait_barrier {{.*}}async_task_id = array<i32: 0>{{.*}}direction = "backward"{{.*}}guardedBufferIds = array<i32: [[AID]]>
// WS: ttng.tmem_store {{.*}}async_task_id = array<i32: 0>{{.*}} : tensor<128x128xbf16
// WS: ttng.arrive_barrier {{.*}}async_task_id = array<i32: 0>{{.*}}guardedBufferIds = array<i32: [[AID]]>
// WS: partition0
// WS: ttng.wait_barrier {{.*}}async_task_id = array<i32: 1>{{.*}}guardedBufferIds = array<i32: [[AID]]>
// WS-NEXT: ttng.tc_gen5_mma {{.*}}, %{{[a-z0-9_]+}}[%{{[a-z0-9_]+}}], %{{[a-z0-9_]+}}[%{{[a-z0-9_]+}}] {async_task_id = array<i32: 1>

// MERGE-LABEL: @gemm_ptr_a
// MERGE: tt.load {{.*}}ttg.partition = array<i32: 2>{{.*}} : tensor<128x128x!tt.ptr<f32>
// MERGE: ttng.tmem_alloc {{.*}}ttg.partition = array<i32: 2>{{.*}} -> !ttg.memdesc<128x128xbf16
// MERGE: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 0>
// MERGE: ttng.tmem_load {{.*}}ttg.partition = array<i32: 2>
// MERGE: ttg.partition.types = ["gemm", "load", "computation"]

// Under merge-epilogue-to-computation the MMA is in the default region (gemm,
// task 0) and the computation task 2 produces the operand.
// MERGEWS-LABEL: @gemm_ptr_a
// MERGEWS: ttng.tmem_alloc {buffer.copy = 2 : i32, buffer.id = [[MAID:[0-9]+]] : i32} : () -> (!ttg.memdesc<2x128x128xbf16
// MERGEWS: ttg.warp_specialize
// MERGEWS: default
// MERGEWS: ttng.wait_barrier {{.*}}async_task_id = array<i32: 0>{{.*}}guardedBufferIds = array<i32: [[MAID]]>
// MERGEWS-NEXT: ttng.tc_gen5_mma {{.*}}, %{{[a-z0-9_]+}}[%{{[a-z0-9_]+}}], %{{[a-z0-9_]+}}[%{{[a-z0-9_]+}}] {async_task_id = array<i32: 0>
// MERGEWS: partition1
// MERGEWS: ttng.wait_barrier {{.*}}async_task_id = array<i32: 2>{{.*}}direction = "backward"{{.*}}guardedBufferIds = array<i32: [[MAID]]>
// MERGEWS: ttng.tmem_store {{.*}}async_task_id = array<i32: 2>{{.*}} : tensor<128x128xbf16
// MERGEWS: ttng.arrive_barrier {{.*}}async_task_id = array<i32: 2>{{.*}}guardedBufferIds = array<i32: [[MAID]]>

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @gemm_ptr_a(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %c1024_i32 = arith.constant 1024 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c5248_i32 = arith.constant 5248 : i32
    %c16_i32 = arith.constant 16 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<2048> : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %cst_0 = arith.constant dense<5248> : tensor<128x1xi64, #blocked>
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %c41_i32 = arith.constant 41 : i32
    %c0_i32 = arith.constant 0 : i32
    %c148_i32 = arith.constant 148 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #blocked>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg2, [%c2048_i32, %c1024_i32], [%c1024_i64, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared>
    %1 = tt.make_tensor_descriptor %arg1, [%c5248_i32, %c1024_i32], [%c1024_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x128xbf16, #shared1>
    %2 = tt.get_program_id x : i32
    %3 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %4 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked>
    scf.for %arg3 = %2 to %c128_i32 step %c148_i32  : i32 {
      %6 = arith.divsi %arg3, %c64_i32 : i32
      %7 = arith.muli %6, %c8_i32 : i32
      %8 = arith.subi %c16_i32, %7 : i32
      %9 = arith.minsi %8, %c8_i32 : i32
      %10 = arith.remsi %arg3, %9 : i32
      %11 = arith.addi %7, %10 : i32
      %12 = arith.remsi %arg3, %c64_i32 : i32
      %13 = arith.divsi %12, %9 : i32
      %14 = arith.muli %11, %c128_i32 : i32
      %15 = arith.muli %13, %c128_i32 : i32
      %16 = tt.splat %14 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %17 = arith.addi %16, %3 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %18 = arith.cmpi slt, %17, %cst : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %19 = tt.expand_dims %18 {axis = 1 : i32} : tensor<128xi1, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi1, #blocked>
      %20 = tt.expand_dims %17 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<128x1xi32, #blocked>
      %21 = arith.extsi %20 : tensor<128x1xi32, #blocked> to tensor<128x1xi64, #blocked>
      %22 = arith.muli %21, %cst_0 : tensor<128x1xi64, #blocked>
      %23 = tt.addptr %5, %22 : tensor<128x1x!tt.ptr<f32>, #blocked>, tensor<128x1xi64, #blocked>
      %24 = tt.broadcast %23 : tensor<128x1x!tt.ptr<f32>, #blocked> -> tensor<128x128x!tt.ptr<f32>, #blocked>
      %25 = tt.broadcast %19 : tensor<128x1xi1, #blocked> -> tensor<128x128xi1, #blocked>
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %26 = ttng.tmem_store %cst_2, %result[%token], %true : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %27:2 = scf.for %arg4 = %c0_i32 to %c41_i32 step %c1_i32 iter_args(%arg5 = %false, %arg6 = %26) -> (i1, !ttg.async.token)  : i32 {
        %31 = arith.muli %arg4, %c128_i32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
        %32 = tt.descriptor_load %1[%31, %15] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x128xbf16, #shared1> -> tensor<128x128xbf16, #blocked1>
        %33 = ttg.local_alloc %32 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xbf16, #blocked1>) -> !ttg.memdesc<128x128xbf16, #shared1, #smem>
        %34 = tt.splat %31 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %35 = arith.addi %34, %4 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
        %36 = tt.expand_dims %35 {axis = 0 : i32, loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
        %37 = tt.broadcast %36 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<1x128xi32, #blocked> -> tensor<128x128xi32, #blocked>
        %38 = tt.addptr %24, %37 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x128x!tt.ptr<f32>, #blocked>, tensor<128x128xi32, #blocked>
        %39 = tt.load %38, %25, %cst_1 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x128x!tt.ptr<f32>, #blocked>
        %40 = arith.truncf %39 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xf32, #blocked> to tensor<128x128xbf16, #blocked>
        %41 = ttg.convert_layout %40 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<128x128xbf16, #blocked> -> tensor<128x128xbf16, #linear>
        %result_5 = ttng.tmem_alloc %41 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x128xbf16, #linear>) -> !ttg.memdesc<128x128xbf16, #tmem, #ttng.tensor_memory>
        %42 = ttng.tc_gen5_mma %result_5, %33, %result[%arg6], %arg5, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x128xbf16, #tmem, #ttng.tensor_memory>, !ttg.memdesc<128x128xbf16, #shared1, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %42 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_3, %token_4 = ttng.tmem_load %result[%27#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %28 = ttg.convert_layout %result_3 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked2>
      %29 = ttg.local_alloc %28 : (tensor<128x128xf32, #blocked2>) -> !ttg.memdesc<128x128xf32, #shared, #smem, mutable>
      %30 = ttng.async_tma_copy_local_to_global %0[%14, %15] %29 : !tt.tensordesc<128x128xf32, #shared>, !ttg.memdesc<128x128xf32, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %30   : !ttg.async.token
    } {tt.data_partition_factor = 1 : i32, tt.warp_specialize}
    tt.return
  }
}

// -----

// Same persistent GEMM shape with the B operand pointer-loaded (bf16) and
// placed in SMEM through a local_alloc (A comes through TMA). On the unfixed
// pass the load and its local_alloc stayed in the MMA partition: the 3-slot
// SMEM ring had no barrier ordering the next local_store after the async MMA's
// read. Now the default task produces it through an SMEM channel.

// PSM-LABEL: @gemm_ptr_b
// PSM: tt.load {{.*}}ttg.partition = array<i32: 0>{{.*}} : tensor<64x128x!tt.ptr<bf16>
// PSM: ttg.local_alloc {{.*}}ttg.partition = array<i32: 0>{{.*}} -> !ttg.memdesc<64x128xbf16
// PSM: ttng.tc_gen5_mma {{.*}}ttg.partition = array<i32: 1>

// WS-LABEL: @gemm_ptr_b
// WS: ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = [[BID:[0-9]+]] : i32} : () -> !ttg.memdesc<3x64x128xbf16
// WS: ttg.warp_specialize
// WS: default
// WS: ttng.wait_barrier {{.*}}async_task_id = array<i32: 0>{{.*}}direction = "backward"{{.*}}guardedBufferIds = array<i32: [[BID]]>
// WS: ttg.local_store {{.*}}async_task_id = array<i32: 0>{{.*}} : tensor<64x128xbf16
// WS: ttng.arrive_barrier {{.*}}async_task_id = array<i32: 0>{{.*}}guardedBufferIds = array<i32: [[BID]]>
// WS: partition0
// WS: ttng.wait_barrier {{.*}}async_task_id = array<i32: 1>{{.*}}guardedBufferIds = array<i32: [[BID]]>
// WS: ttng.tc_gen5_mma {{.*}}, %{{[a-z0-9_]+}}[%{{[a-z0-9_]+}}], %{{[a-z0-9_]+}}[%{{[a-z0-9_]+}}] {async_task_id = array<i32: 1>

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @gemm_ptr_b(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c4096_i64 = arith.constant 4096 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst = arith.constant dense<1024> : tensor<64x1xi64, #blocked>
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg0, [%c2048_i32, %c4096_i32], [%c4096_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %1 = tt.make_tensor_descriptor %arg2, [%c2048_i32, %c1024_i32], [%c1024_i64, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared1>
    %2 = tt.get_program_id x : i32
    %3 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %4 = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.splat %arg1 : !tt.ptr<bf16> -> tensor<64x1x!tt.ptr<bf16>, #blocked>
    scf.for %arg3 = %2 to %c128_i32 step %c148_i32  : i32 {
      %6 = arith.divsi %arg3, %c8_i32 : i32
      %7 = arith.remsi %arg3, %c8_i32 : i32
      %8 = arith.muli %7, %c128_i32 : i32
      %9 = tt.splat %8 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %10 = arith.addi %9, %3 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %11 = arith.muli %6, %c128_i32 : i32
      %12 = tt.expand_dims %10 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
      %13 = tt.broadcast %12 : tensor<1x128xi32, #blocked> -> tensor<64x128xi32, #blocked>
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %14 = ttng.tmem_store %cst_0, %result[%token], %true : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %15:2 = scf.for %arg4 = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%arg5 = %false, %arg6 = %14) -> (i1, !ttg.async.token)  : i32 {
        %19 = arith.muli %arg4, %c64_i32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
        %20 = tt.descriptor_load %0[%11, %19] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked1>
        %21 = ttg.local_alloc %20 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #blocked1>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %22 = tt.splat %19 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32 -> tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %23 = arith.addi %22, %4 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
        %24 = tt.expand_dims %23 {axis = 1 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xi32, #blocked>
        %25 = arith.extsi %24 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x1xi32, #blocked> to tensor<64x1xi64, #blocked>
        %26 = arith.muli %25, %cst {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x1xi64, #blocked>
        %27 = tt.addptr %5, %26 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x1x!tt.ptr<bf16>, #blocked>, tensor<64x1xi64, #blocked>
        %28 = tt.broadcast %27 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x1x!tt.ptr<bf16>, #blocked> -> tensor<64x128x!tt.ptr<bf16>, #blocked>
        %29 = tt.addptr %28, %13 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x128x!tt.ptr<bf16>, #blocked>, tensor<64x128xi32, #blocked>
        %30 = tt.load %29 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : tensor<64x128x!tt.ptr<bf16>, #blocked>
        %31 = ttg.local_alloc %30 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<64x128xbf16, #blocked>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
        %32 = ttng.tc_gen5_mma %21, %31, %result[%arg6], %arg5, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %32 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_1, %token_2 = ttng.tmem_load %result[%15#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %16 = ttg.convert_layout %result_1 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked2>
      %17 = ttg.local_alloc %16 : (tensor<128x128xf32, #blocked2>) -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
      %18 = ttng.async_tma_copy_local_to_global %1[%11, %8] %17 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %18   : !ttg.async.token
    } {tt.warp_specialize}
    tt.return
  }
}
