// RUN: env TRITON_USE_META_WS=1 triton-opt %s --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448 tma-store-pipelining=true" 2>/dev/null | FileCheck %s
// RUN: env TRITON_USE_META_WS=1 triton-opt %s --nvgpu-warp-specialization="capability=100 num-stages=3 smem-budget=232448 tma-store-pipelining=true tile-prefetch-depth=2" 2>/dev/null | FileCheck %s --check-prefix=DEPTH2

// A CLC persistent GEMM (load, gemm, epilogue, epilogue_store partitions)
// broadcasts its tile id from the load partition to the three other
// partitions. They share one token for the broadcast slot: its empty barrier
// expects one arrival per consumer, and the owner publishes each tile id with
// one empty wait and one full arrive instead of one pair per consumer.
// CHECK-LABEL: @clc_gemm
// CHECK: ttng.init_barrier %{{.*}}, 3 : !ttg.memdesc<1xi64
// CHECK: ttng.clc_read
// CHECK: ttng.wait_barrier
// CHECK-NOT: ttng.wait_barrier
// CHECK: ttg.local_store
// CHECK: ttng.arrive_barrier
// CHECK-NOT: ttng.arrive_barrier
// CHECK: ttg.local_load
// CHECK: scf.yield
// With two slots, each slot's empty barrier counts the three consumers.
// DEPTH2-LABEL: @clc_gemm
// DEPTH2-COUNT-2: ttng.init_barrier %{{.*}}, 3 : !ttg.memdesc<1xi64
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @clc_gemm(%arg0: !tt.tensordesc<128x64xbf16, #shared>, %arg1: i32, %arg2: i32, %arg3: i64, %arg4: i64, %arg5: !tt.tensordesc<128x64xbf16, #shared>, %arg6: i32, %arg7: i32, %arg8: i64, %arg9: i64, %arg10: !tt.tensordesc<128x128xbf16, #shared>, %arg11: i32, %arg12: i32, %arg13: i64, %arg14: i64, %arg15: i32, %arg16: i32, %arg17: i32) attributes {noinline = false} {
    %false = arith.constant false
    %c127_i32 = arith.constant 127 : i32
    %true = arith.constant true
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c63_i32 = arith.constant 63 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %0 = arith.addi %arg16, %c127_i32 : i32
    %1 = arith.divsi %0, %c128_i32 : i32
    %2 = arith.addi %arg17, %c63_i32 : i32
    %3 = arith.divsi %2, %c64_i32 : i32
    %4 = tt.get_program_id x : i32
    %5 = scf.while (%arg18 = %true, %arg19 = %4) : (i1, i32) -> i32 {
      scf.condition(%arg18) %arg19 : i32
    } do {
    ^bb0(%arg18: i32):
      %6 = ttng.clc_try_cancel_async : !ttg.async.token
      %7 = arith.divsi %arg18, %1 {ttg.partition = array<i32: 2, 3>} : i32
      %8 = arith.remsi %arg18, %1 {ttg.partition = array<i32: 2, 3>} : i32
      %9 = arith.muli %7, %c128_i32 {ttg.partition = array<i32: 2, 3>} : i32
      %10 = arith.muli %8, %c128_i32 {ttg.partition = array<i32: 2, 3>} : i32
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %11 = ttng.tmem_store %cst, %result[%token], %true {ttg.partition = array<i32: 0>} : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %12:2 = scf.for %arg19 = %c0_i32 to %3 step %c1_i32 iter_args(%arg20 = %false, %arg21 = %11) -> (i1, !ttg.async.token)  : i32 {
        %17 = arith.muli %arg19, %c64_i32 {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 3>} : i32
        %18 = tt.descriptor_load %arg0[%9, %17] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
        %19 = ttg.local_alloc %18 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 3>} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %20 = tt.descriptor_load %arg5[%10, %17] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared> -> tensor<128x64xbf16, #blocked>
        %21 = ttg.local_alloc %20 {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 3>} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %22 = ttg.memdesc_trans %21 {loop.cluster = 0 : i32, loop.stage = 2 : i32, order = array<i32: 1, 0>, ttg.partition = array<i32: 1>} : !ttg.memdesc<128x64xbf16, #shared, #smem> -> !ttg.memdesc<64x128xbf16, #shared1, #smem>
        %23 = ttng.tc_gen5_mma %19, %22, %result[%arg21], %arg20, %true {loop.cluster = 0 : i32, loop.stage = 2 : i32, tt.self_latency = 0 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared1, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %23 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 2 : i32}
      %result_0, %token_1 = ttng.tmem_load %result[%12#1] {ttg.partition = array<i32: 0>} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %13 = arith.truncf %result_0 {ttg.partition = array<i32: 0>} : tensor<128x128xf32, #linear> to tensor<128x128xbf16, #linear>
      %14 = ttg.convert_layout %13 {ttg.partition = array<i32: 0>} : tensor<128x128xbf16, #linear> -> tensor<128x128xbf16, #blocked1>
      %15 = ttg.local_alloc %14 {ttg.partition = array<i32: 0>} : (tensor<128x128xbf16, #blocked1>) -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
      %16 = ttng.async_tma_copy_local_to_global %arg10[%9, %10] %15 {ttg.partition = array<i32: 2>} : !tt.tensordesc<128x128xbf16, #shared>, !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %16   {ttg.partition = array<i32: 2>} : !ttg.async.token
      %isValid, %x, %y, %z = ttng.clc_read %6 : !ttg.async.token -> i1, i32, i32, i32
      scf.yield %isValid, %x : i1, i32
    } attributes {tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}

