// RUN: triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta | FileCheck %s --check-prefix=PSM
// RUN: env TRITON_USE_META_WS=1 triton-opt %s -split-input-file --nvgpu-partition-scheduling-meta --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448" | FileCheck %s --check-prefix=WS

// Split-K fixup in a persistent autoWS GEMM (real pre-PSM IR): each (tile,
// split) item TMA-reduce-adds its fp32 partial into a workspace, bumps a
// per-tile arrival counter, and the last arriver reloads the reduced tile and
// TMA-stores it:
//
//   ws_desc.atomic_add([m, n], acc)
//   old = tl.atomic_add(cnt + tile, 1, sem="acq_rel")
//   if old == S - 1:
//       c_desc.store([m, n], tl.load(ws + offs).to(bf16))
//
// The conditional, its condition and the store it guards must share the
// epilogue partition. Before the fix the conditional got its own
// "computation" partition while the store stayed in the epilogue partition;
// code partitioning then copied the atomic into both tasks and every split
// counted twice, so the last arriver never stored the tile.

// PSM-LABEL: @sk_kernel(
// PSM: tt.atomic_rmw {{.*}}{ttg.partition = array<i32: [[EPI:[0-9]+]]>}
// PSM-NEXT: arith.cmpi eq, {{.*}}{ttg.partition = array<i32: [[EPI]]>}
// PSM-NEXT: scf.if
// PSM: tt.load {{.*}}{ttg.partition = array<i32: [[EPI]]>}
// PSM: ttng.async_tma_copy_local_to_global {{.*}}{ttg.partition = array<i32: [[EPI]]>}
// PSM: } {ttg.partition = array<i32: [[EPI]]>}
// No extra partition for the conditional.
// PSM: ttg.partition.types = ["reduction", "gemm", "epilogue", "load"]

// The atomic runs once, in the epilogue task, after the reduce-add's wait: the
// wait must not rotate into the next iteration past the atomic that publishes
// the reduce's completion.
// WS-LABEL: @sk_kernel(
// WS: ttg.warp_specialize
// WS-NOT: tt.atomic_rmw
// WS: ttng.async_tma_reduce add
// WS-NEXT: ttng.async_tma_store_token_wait {{.*}}can_rotate_by_buffer_count
// WS-NOT: loop.stage = 1
// WS: tt.atomic_rmw add, acq_rel, gpu
// WS-NOT: tt.atomic_rmw

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @sk_kernel(%arg0: !tt.tensordesc<128x64xbf16, #shared>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %arg5: !tt.tensordesc<128x64xbf16, #shared>, %arg6: i32, %arg7: i32, %arg8: i64, %arg9: i64, %arg10: !tt.tensordesc<128x128xf32, #shared1>, %arg11: i32, %arg12: i32, %arg13: i64, %arg14: i64, %arg15: !tt.tensordesc<128x128xbf16, #shared>, %arg16: i32, %arg17: i32, %arg18: i64, %arg19: i64, %arg20: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg21: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg22: i32 {tt.divisibility = 16 : i32}, %arg23: i32 {tt.divisibility = 16 : i32}, %arg24: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %false = arith.constant false
    %c4_i32 = arith.constant 4 : i32
    %c128_i32 = arith.constant 128 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %true = arith.constant true
    %c3_i32 = arith.constant 3 : i32
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c127_i32 = arith.constant 127 : i32
    %c63_i32 = arith.constant 63 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = tt.get_program_id x : i32
    %1 = arith.addi %arg23, %c127_i32 : i32
    %2 = arith.divsi %1, %c128_i32 : i32
    %3 = arith.addi %arg22, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.muli %4, %2 : i32
    %6 = arith.addi %arg24, %c63_i32 : i32
    %7 = arith.divsi %6, %c64_i32 : i32
    %8 = arith.divsi %7, %c4_i32 : i32
    %9 = arith.muli %5, %c4_i32 : i32
    scf.for %arg25 = %0 to %9 step %c148_i32  : i32 {
      %10 = arith.divsi %arg25, %c4_i32 : i32
      %11 = arith.remsi %arg25, %c4_i32 : i32
      %12 = arith.divsi %10, %2 : i32
      %13 = arith.muli %12, %c128_i32 : i32
      %14 = arith.remsi %10, %2 : i32
      %15 = arith.muli %14, %c128_i32 : i32
      %16 = arith.muli %11, %8 : i32
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %17 = ttng.tmem_store %cst, %result[%token], %true : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %18:2 = scf.for %arg26 = %c0_i32 to %8 step %c1_i32 iter_args(%arg27 = %false, %arg28 = %17) -> (i1, !ttg.async.token)  : i32 {
        %25 = arith.addi %16, %arg26 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
        %26 = arith.muli %25, %c64_i32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
        %27 = tt.descriptor_load %arg0[%13, %26] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
        %28 = ttg.local_alloc %27 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %29 = tt.descriptor_load %arg5[%15, %26] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
        %30 = ttg.local_alloc %29 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %31 = ttg.memdesc_trans %30 {loop.cluster = 0 : i32, loop.stage = 2 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared, #smem> -> !ttg.memdesc<64x128xbf16, #shared2, #smem>
        %32 = ttng.tc_gen5_mma %28, %31, %result[%arg28], %arg27, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared2, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %32 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_0, %token_1 = ttng.tmem_load %result[%18#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %19 = ttg.convert_layout %result_0 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked1>
      %20 = ttg.local_alloc %19 : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
      %21 = ttng.async_tma_reduce add, %arg10[%13, %15] %20 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %21   : !ttg.async.token
      %22 = tt.addptr %arg21, %10 : !tt.ptr<i32>, i32
      %23 = tt.atomic_rmw add, acq_rel, gpu, %22, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
      %24 = arith.cmpi eq, %23, %c3_i32 : i32
      scf.if %24 {
        %25 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %26 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %27 = tt.splat %13 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %28 = arith.addi %27, %25 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %29 = tt.splat %15 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %30 = arith.addi %29, %26 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %31 = tt.expand_dims %28 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<128x1xi32, #blocked1>
        %32 = tt.splat %arg23 : i32 -> tensor<128x1xi32, #blocked1>
        %33 = arith.muli %31, %32 : tensor<128x1xi32, #blocked1>
        %34 = tt.splat %arg20 : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked1>
        %35 = tt.addptr %34, %33 : tensor<128x1x!tt.ptr<f32>, #blocked1>, tensor<128x1xi32, #blocked1>
        %36 = tt.expand_dims %30 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x128xi32, #blocked1>
        %37 = tt.broadcast %35 : tensor<128x1x!tt.ptr<f32>, #blocked1> -> tensor<128x128x!tt.ptr<f32>, #blocked1>
        %38 = tt.broadcast %36 : tensor<1x128xi32, #blocked1> -> tensor<128x128xi32, #blocked1>
        %39 = tt.addptr %37, %38 : tensor<128x128x!tt.ptr<f32>, #blocked1>, tensor<128x128xi32, #blocked1>
        %40 = tt.load %39 : tensor<128x128x!tt.ptr<f32>, #blocked1>
        %41 = arith.truncf %40 : tensor<128x128xf32, #blocked1> to tensor<128x128xbf16, #blocked1>
        %42 = ttg.convert_layout %41 : tensor<128x128xbf16, #blocked1> -> tensor<128x128xbf16, #blocked2>
        %43 = ttg.local_alloc %42 : (tensor<128x128xbf16, #blocked2>) -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
        %44 = ttng.async_tma_copy_local_to_global %arg15[%13, %15] %43 : !tt.tensordesc<128x128xbf16, #shared>, !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %44   : !ttg.async.token
      }
    } {tt.warp_specialize}
    tt.return
  }
}


// -----

// Same kernel, but the conditional yields a value, so it is left to the
// default scheduling and its condition would be cloned into every task that
// runs it. Warp specialization is rejected instead of running the atomic once
// per task.
// PSM-LABEL: @sk_kernel_if_result(
// WS-LABEL: @sk_kernel_if_result(
// WS-NOT: ttg.warp_specialize
// WS: tt.atomic_rmw add, acq_rel, gpu
// WS-NOT: tt.atomic_rmw

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @sk_kernel_if_result(%arg0: !tt.tensordesc<128x64xbf16, #shared>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %arg5: !tt.tensordesc<128x64xbf16, #shared>, %arg6: i32, %arg7: i32, %arg8: i64, %arg9: i64, %arg10: !tt.tensordesc<128x128xf32, #shared1>, %arg11: i32, %arg12: i32, %arg13: i64, %arg14: i64, %arg15: !tt.tensordesc<128x128xbf16, #shared>, %arg16: i32, %arg17: i32, %arg18: i64, %arg19: i64, %arg20: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg21: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %arg22: i32 {tt.divisibility = 16 : i32}, %arg23: i32 {tt.divisibility = 16 : i32}, %arg24: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %false = arith.constant false
    %c4_i32 = arith.constant 4 : i32
    %c128_i32 = arith.constant 128 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %true = arith.constant true
    %c3_i32 = arith.constant 3 : i32
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c127_i32 = arith.constant 127 : i32
    %c63_i32 = arith.constant 63 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = tt.get_program_id x : i32
    %1 = arith.addi %arg23, %c127_i32 : i32
    %2 = arith.divsi %1, %c128_i32 : i32
    %3 = arith.addi %arg22, %c127_i32 : i32
    %4 = arith.divsi %3, %c128_i32 : i32
    %5 = arith.muli %4, %2 : i32
    %6 = arith.addi %arg24, %c63_i32 : i32
    %7 = arith.divsi %6, %c64_i32 : i32
    %8 = arith.divsi %7, %c4_i32 : i32
    %9 = arith.muli %5, %c4_i32 : i32
    scf.for %arg25 = %0 to %9 step %c148_i32  : i32 {
      %10 = arith.divsi %arg25, %c4_i32 : i32
      %11 = arith.remsi %arg25, %c4_i32 : i32
      %12 = arith.divsi %10, %2 : i32
      %13 = arith.muli %12, %c128_i32 : i32
      %14 = arith.remsi %10, %2 : i32
      %15 = arith.muli %14, %c128_i32 : i32
      %16 = arith.muli %11, %8 : i32
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %17 = ttng.tmem_store %cst, %result[%token], %true : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %18:2 = scf.for %arg26 = %c0_i32 to %8 step %c1_i32 iter_args(%arg27 = %false, %arg28 = %17) -> (i1, !ttg.async.token)  : i32 {
        %25 = arith.addi %16, %arg26 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
        %26 = arith.muli %25, %c64_i32 {loop.cluster = 2 : i32, loop.stage = 0 : i32} : i32
        %27 = tt.descriptor_load %arg0[%13, %26] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
        %28 = ttg.local_alloc %27 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %29 = tt.descriptor_load %arg5[%15, %26] {loop.cluster = 2 : i32, loop.stage = 0 : i32} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
        %30 = ttg.local_alloc %29 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %31 = ttg.memdesc_trans %30 {loop.cluster = 0 : i32, loop.stage = 2 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared, #smem> -> !ttg.memdesc<64x128xbf16, #shared2, #smem>
        %32 = ttng.tc_gen5_mma %28, %31, %result[%arg28], %arg27, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared2, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %32 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_0, %token_1 = ttng.tmem_load %result[%18#1] : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %19 = ttg.convert_layout %result_0 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked1>
      %20 = ttg.local_alloc %19 : (tensor<128x128xf32, #blocked1>) -> !ttg.memdesc<128x128xf32, #shared1, #smem, mutable>
      %21 = ttng.async_tma_reduce add, %arg10[%13, %15] %20 : !tt.tensordesc<128x128xf32, #shared1>, !ttg.memdesc<128x128xf32, #shared1, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %21   : !ttg.async.token
      %22 = tt.addptr %arg21, %10 : !tt.ptr<i32>, i32
      %23 = tt.atomic_rmw add, acq_rel, gpu, %22, %c1_i32, %true : (!tt.ptr<i32>, i32, i1) -> i32
      %24 = arith.cmpi eq, %23, %c3_i32 : i32
      %ifr = scf.if %24 -> (i32) {
        %25 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %26 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %27 = tt.splat %13 : i32 -> tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %28 = arith.addi %27, %25 : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>>
        %29 = tt.splat %15 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %30 = arith.addi %29, %26 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>>
        %31 = tt.expand_dims %28 {axis = 1 : i32} : tensor<128xi32, #ttg.slice<{dim = 1, parent = #blocked1}>> -> tensor<128x1xi32, #blocked1>
        %32 = tt.splat %arg23 : i32 -> tensor<128x1xi32, #blocked1>
        %33 = arith.muli %31, %32 : tensor<128x1xi32, #blocked1>
        %34 = tt.splat %arg20 : !tt.ptr<f32> -> tensor<128x1x!tt.ptr<f32>, #blocked1>
        %35 = tt.addptr %34, %33 : tensor<128x1x!tt.ptr<f32>, #blocked1>, tensor<128x1xi32, #blocked1>
        %36 = tt.expand_dims %30 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked1}>> -> tensor<1x128xi32, #blocked1>
        %37 = tt.broadcast %35 : tensor<128x1x!tt.ptr<f32>, #blocked1> -> tensor<128x128x!tt.ptr<f32>, #blocked1>
        %38 = tt.broadcast %36 : tensor<1x128xi32, #blocked1> -> tensor<128x128xi32, #blocked1>
        %39 = tt.addptr %37, %38 : tensor<128x128x!tt.ptr<f32>, #blocked1>, tensor<128x128xi32, #blocked1>
        %40 = tt.load %39 : tensor<128x128x!tt.ptr<f32>, #blocked1>
        %41 = arith.truncf %40 : tensor<128x128xf32, #blocked1> to tensor<128x128xbf16, #blocked1>
        %42 = ttg.convert_layout %41 : tensor<128x128xbf16, #blocked1> -> tensor<128x128xbf16, #blocked2>
        %43 = ttg.local_alloc %42 : (tensor<128x128xbf16, #blocked2>) -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
        %44 = ttng.async_tma_copy_local_to_global %arg15[%13, %15] %43 : !tt.tensordesc<128x128xbf16, #shared>, !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %44   : !ttg.async.token
        scf.yield %c1_i32 : i32
      } else {
        scf.yield %c0_i32 : i32
      }
    } {tt.warp_specialize}
    tt.return
  }
}
