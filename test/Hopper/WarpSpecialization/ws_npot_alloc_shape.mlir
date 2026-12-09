// RUN: env TRITON_ALLOW_NPOT=1 TRITON_USE_META_WS=1 triton-opt %s --nvgpu-warp-specialization="capability=100 num-stages=4 smem-budget=232448 tma-store-pipelining=true" | FileCheck %s

// A persistent TMA GEMM with BLOCK_N=96 under TRITON_ALLOW_NPOT (pre-WS IR of
// the Inductor Blackwell template, 128x96x64, 4 stages). The 128x96
// accumulator is held by a 128x128 (pow2) TMEM allocation. The buffers and
// per-stage views that warp specialization creates must keep that alloc shape;
// rebuilding them from the logical shape fails the memdesc verifier.

// CHECK: ttng.tmem_alloc {{.*}} : () -> (!ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128>, !ttg.async.token)
// CHECK: ttg.memdesc_index {{.*}} : !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128> -> !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 96]}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [0, 32]], lane = [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [64, 96]}>
#linear2 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [64, 0], [0, 32]], lane = [[0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 96]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_tem_fused_mm_0(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c6144_i64 = arith.constant 6144 : i64
    %c6144_i32 = arith.constant 6144 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c4096_i64 = arith.constant 4096 : i64
    %c148_i32 = arith.constant 148 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c96_i32 = arith.constant 96 : i32
    %c64_i32 = arith.constant 64 : i32
    %c512_i32 = arith.constant 512 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x96xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg2, [%c4096_i32, %c6144_i32], [%c6144_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x96xbf16, #shared>
    %1 = tt.get_program_id x : i32
    %2 = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c4096_i32], [%c4096_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared1>
    %3 = tt.make_tensor_descriptor %arg1, [%c4096_i32, %c6144_i32], [%c6144_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<64x96xbf16, #shared>
    %4 = arith.subi %1, %c148_i32 : i32
    %5 = scf.for %arg4 = %1 to %c2048_i32 step %c148_i32 iter_args(%arg5 = %4) -> (i32)  : i32 {
      %6 = arith.divsi %arg4, %c512_i32 {ttg.partition = array<i32: 3>} : i32
      %7 = arith.muli %6, %c8_i32 {ttg.partition = array<i32: 3>} : i32
      %8 = arith.subi %c32_i32, %7 {ttg.partition = array<i32: 3>} : i32
      %9 = arith.minsi %8, %c8_i32 {ttg.partition = array<i32: 3>} : i32
      %10 = arith.remsi %arg4, %9 {ttg.partition = array<i32: 3>} : i32
      %11 = arith.addi %7, %10 {ttg.partition = array<i32: 3>} : i32
      %12 = arith.remsi %arg4, %c512_i32 {ttg.partition = array<i32: 3>} : i32
      %13 = arith.divsi %12, %9 {ttg.partition = array<i32: 3>} : i32
      %14 = arith.muli %11, %c128_i32 {ttg.partition = array<i32: 3>} : i32
      %15 = arith.muli %13, %c96_i32 {ttg.partition = array<i32: 3>} : i32
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>, !ttg.async.token)
      %16 = ttng.tmem_store %cst, %result[%token], %true {ttg.partition = array<i32: 0>} : tensor<128x96xf32, #linear> -> !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
      %17:2 = scf.for %arg6 = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%arg7 = %false, %arg8 = %16) -> (i1, !ttg.async.token)  : i32 {
        %33 = arith.muli %arg6, %c64_i32 {loop.cluster = 3 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 3>} : i32
        %34 = tt.descriptor_load %2[%14, %33] {loop.cluster = 3 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared1> -> tensor<128x64xbf16, #blocked>
        %35 = ttg.local_alloc %34 {loop.cluster = 0 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 3>} : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared1, #smem>
        %36 = tt.descriptor_load %3[%33, %15] {loop.cluster = 3 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 3>} : !tt.tensordesc<64x96xbf16, #shared> -> tensor<64x96xbf16, #linear1>
        %37 = ttg.local_alloc %36 {loop.cluster = 0 : i32, loop.stage = 3 : i32, ttg.partition = array<i32: 3>} : (tensor<64x96xbf16, #linear1>) -> !ttg.memdesc<64x96xbf16, #shared, #smem>
        %38 = ttng.tc_gen5_mma %35, %37, %result[%arg8], %arg7, %true {loop.cluster = 0 : i32, loop.stage = 3 : i32, tt.self_latency = 0 : i32, ttg.partition = array<i32: 1>} : !ttg.memdesc<128x64xbf16, #shared1, #smem>, !ttg.memdesc<64x96xbf16, #shared, #smem>, !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
        scf.yield %true, %38 : i1, !ttg.async.token
      } {tt.scheduled_max_stage = 3 : i32}
      %18 = arith.addi %arg5, %c148_i32 {ttg.partition = array<i32: 2>} : i32
      %19 = arith.divsi %18, %c512_i32 {ttg.partition = array<i32: 2>} : i32
      %20 = arith.muli %19, %c8_i32 {ttg.partition = array<i32: 2>} : i32
      %21 = arith.subi %c32_i32, %20 {ttg.partition = array<i32: 2>} : i32
      %22 = arith.minsi %21, %c8_i32 {ttg.partition = array<i32: 2>} : i32
      %23 = arith.remsi %18, %22 {ttg.partition = array<i32: 2>} : i32
      %24 = arith.addi %20, %23 {ttg.partition = array<i32: 2>} : i32
      %25 = arith.remsi %18, %c512_i32 {ttg.partition = array<i32: 2>} : i32
      %26 = arith.divsi %25, %22 {ttg.partition = array<i32: 2>} : i32
      %27 = arith.muli %24, %c128_i32 {ttg.partition = array<i32: 2>} : i32
      %28 = arith.muli %26, %c96_i32 {ttg.partition = array<i32: 2>} : i32
      %result_0, %token_1 = ttng.tmem_load %result[%17#1] {ttg.partition = array<i32: 0>} : !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x96xf32, #linear>
      %29 = arith.truncf %result_0 {ttg.partition = array<i32: 0>} : tensor<128x96xf32, #linear> to tensor<128x96xbf16, #linear>
      %30 = ttg.convert_layout %29 {ttg.partition = array<i32: 0>} : tensor<128x96xbf16, #linear> -> tensor<128x96xbf16, #linear2>
      %31 = ttg.local_alloc %30 {ttg.partition = array<i32: 0>} : (tensor<128x96xbf16, #linear2>) -> !ttg.memdesc<128x96xbf16, #shared, #smem, mutable>
      %32 = ttng.async_tma_copy_local_to_global %0[%27, %28] %31 {ttg.partition = array<i32: 2>} : !tt.tensordesc<128x96xbf16, #shared>, !ttg.memdesc<128x96xbf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %32   {ttg.partition = array<i32: 2>} : !ttg.async.token
      scf.yield %18 : i32
    } {tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}
