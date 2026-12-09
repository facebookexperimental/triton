// RUN: env TRITON_ALLOW_NPOT=1 TRITON_USE_META_WS=1 triton-opt %s --nvgpu-2cta-transform-loads | FileCheck %s

// A 2-CTA GEMM with BLOCK_N=192 under TRITON_ALLOW_NPOT (real IR before this
// pass). Each CTA loads half of B, a 64x96 tile. The full B load carries a
// mixed-radix linear encoding, not a Blocked one, and the 96-element half can't
// keep the 128-byte swizzle: a 64-element TMA box doesn't tile 96 columns. The
// half takes the 64-byte swizzle (32-element boxes) instead.

// CHECK-DAG: #[[SW64:shared[0-9]*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
// CHECK: tt.make_tensor_descriptor {{.*}} : !tt.ptr<bf16>, !tt.tensordesc<64x96xbf16>
// CHECK: tt.descriptor_load {{.*}} {two_cta_b, two_cta_load} : !tt.tensordesc<64x96xbf16> -> tensor<64x96xbf16, #{{.*}}>
// CHECK: ttg.local_alloc {{.*}} : (tensor<64x96xbf16, #{{.*}}>) -> !ttg.memdesc<64x96xbf16, #[[SW64]], #smem>

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 192]}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [32, 0], [0, 64]], lane = [[0, 8], [0, 16], [0, 32], [1, 0], [2, 0]], warp = [[4, 0], [8, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [64, 192]}>
#linear2 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [16, 0], [32, 0], [64, 0], [0, 64]], lane = [[0, 8], [0, 16], [0, 32], [1, 0], [2, 0]], warp = [[4, 0], [8, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 192]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @triton_tem_fused_mm_0(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c6144_i64 = arith.constant 6144 : i64
    %c6144_i32 = arith.constant 6144 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4096_i64 = arith.constant 4096 : i64
    %c148_i32 = arith.constant 148 : i32
    %c8_i32 = arith.constant 8 : i32
    %c128_i32 = arith.constant 128 : i32
    %c192_i32 = arith.constant 192 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x192xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg2, [%c4096_i32, %c6144_i32], [%c6144_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x192xbf16>
    %1 = tt.get_program_id x : i32
    %2 = tt.make_tensor_descriptor %arg0, [%c4096_i32, %c4096_i32], [%c4096_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16>
    %3 = tt.make_tensor_descriptor %arg1, [%c4096_i32, %c6144_i32], [%c6144_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<64x192xbf16>
    %4 = arith.subi %1, %c148_i32 : i32
    %5 = scf.for %arg4 = %1 to %c1024_i32 step %c148_i32 iter_args(%arg5 = %4) -> (i32)  : i32 {
      %6 = arith.divsi %arg4, %c256_i32 : i32
      %7 = arith.muli %6, %c8_i32 : i32
      %8 = arith.subi %c32_i32, %7 : i32
      %9 = arith.minsi %8, %c8_i32 : i32
      %10 = arith.remsi %arg4, %9 : i32
      %11 = arith.addi %7, %10 : i32
      %12 = arith.remsi %arg4, %c256_i32 : i32
      %13 = arith.divsi %12, %9 : i32
      %14 = arith.muli %11, %c128_i32 : i32
      %15 = arith.muli %13, %c192_i32 : i32
      %16 = scf.for %arg6 = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%arg7 = %cst) -> (tensor<128x192xf32, #linear>)  : i32 {
        %30 = arith.muli %arg6, %c64_i32 : i32
        %31 = tt.descriptor_load %2[%14, %30] : !tt.tensordesc<128x64xbf16> -> tensor<128x64xbf16, #blocked>
        %32 = ttg.local_alloc %31 : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared, #smem>
        %33 = tt.descriptor_load %3[%30, %15] : !tt.tensordesc<64x192xbf16> -> tensor<64x192xbf16, #linear1>
        %34 = ttg.local_alloc %33 : (tensor<64x192xbf16, #linear1>) -> !ttg.memdesc<64x192xbf16, #shared, #smem>
        %result, %token = ttng.tmem_alloc %arg7 : (tensor<128x192xf32, #linear>) -> (!ttg.memdesc<128x192xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>, !ttg.async.token)
        %35 = ttng.tc_gen5_mma %32, %34, %result[%token], %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x192xbf16, #shared, #smem>, !ttg.memdesc<128x192xf32, #tmem, #ttng.tensor_memory, mutable, 128x256>
        %result_0, %token_1 = ttng.tmem_load %result[%35] : !ttg.memdesc<128x192xf32, #tmem, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x192xf32, #linear>
        scf.yield %result_0 : tensor<128x192xf32, #linear>
      }
      %17 = arith.addi %arg5, %c148_i32 : i32
      %18 = arith.divsi %17, %c256_i32 : i32
      %19 = arith.muli %18, %c8_i32 : i32
      %20 = arith.subi %c32_i32, %19 : i32
      %21 = arith.minsi %20, %c8_i32 : i32
      %22 = arith.remsi %17, %21 : i32
      %23 = arith.addi %19, %22 : i32
      %24 = arith.remsi %17, %c256_i32 : i32
      %25 = arith.divsi %24, %21 : i32
      %26 = arith.muli %23, %c128_i32 : i32
      %27 = arith.muli %25, %c192_i32 : i32
      %28 = arith.truncf %16 : tensor<128x192xf32, #linear> to tensor<128x192xbf16, #linear>
      %29 = ttg.convert_layout %28 : tensor<128x192xbf16, #linear> -> tensor<128x192xbf16, #linear2>
      tt.descriptor_store %0[%26, %27], %29 : !tt.tensordesc<128x192xbf16>, tensor<128x192xbf16, #linear2>
      scf.yield %17 : i32
    } {tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.warp_specialize}
    tt.return
  }
}
