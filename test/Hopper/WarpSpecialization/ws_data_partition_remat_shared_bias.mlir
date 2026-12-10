// RUN: triton-opt %s -split-input-file --nvgpu-ws-data-partition=num-warp-groups=1 | FileCheck %s
// RUN: triton-opt %s -split-input-file --nvgpu-ws-data-partition=num-warp-groups=1 | FileCheck %s --check-prefix=CNT

// Real pre-data-partition IR of a persistent 2-CTA addmm (256x256x64 tile,
// EPILOGUE_SUBTILE=8, data_partition_factor=2). The epilogue adds a broadcast
// bias row to each of the 8 accumulator subtiles; the bias has no row
// dimension, so data partitioning does not slice it and both partitions use
// it. Serialization used to emit such shared ops first and
// reorderLoadsToFirstUse then grouped all loads together, so all 8 bias
// vectors (256 fp32 registers per thread) stayed live through both partitions'
// epilogues, and ptxas -O1 and above miscompiled the packed f32x2 adds (odd
// columns took another column's bias). Each partition now gets its own copy of
// the bias chain, right before the add that uses it.
// First input: pointer bias ([1, 32] tt.load). Second input: TMA bias
// ([32] tt.descriptor_load, then expand_dims + trans).

// CHECK-LABEL: @ws_addmm
// Partition 0.
// CHECK: ttng.tmem_load
// CHECK: tt.load %[[P0:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P1:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P2:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P3:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P4:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P5:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P6:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P7:[0-9]+]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// Partition 1: reloads the addresses partition 0 used.
// CHECK: ttng.tmem_load
// CHECK: tt.load %[[P0]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P1]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P2]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P3]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P4]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P5]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P6]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.load %[[P7]] {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CHECK-NEXT: arith.extf
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CNT-COUNT-16: tt.load {{.*}}: tensor<1x32x!tt.ptr<bf16>
// CNT-NOT: tt.load {{.*}}: tensor<1x32x!tt.ptr<bf16>

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 0, 64], [0, 1, 0], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 64, 0], [0, 0, 1], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear7 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear8 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear9 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @ws_addmm(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>, %arg4: !tt.ptr<bf16>) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %c2048_i32 = arith.constant 2048 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c148_i32 = arith.constant 148 : i32
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c224_i32 = arith.constant 224 : i32
    %c192_i32 = arith.constant 192 : i32
    %c160_i32 = arith.constant 160 : i32
    %c96_i32 = arith.constant 96 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg3, [%c2048_i32, %c2048_i32], [%c2048_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<256x32xbf16, #shared>
    %1 = tt.get_program_id x : i32
    %2 = tt.make_tensor_descriptor %arg1, [%c2048_i32, %c128_i32], [%c128_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<256x64xbf16, #shared1>
    %3 = tt.make_tensor_descriptor %arg2, [%c2048_i32, %c128_i32], [%c128_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared1>
    %4 = arith.subi %1, %c148_i32 : i32
    %5 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
    %6 = tt.splat %arg0 : !tt.ptr<bf16> -> tensor<1x32x!tt.ptr<bf16>, #linear1>
    %7 = nvg.cluster_id
    %8 = arith.remsi %7, %c2_i32 : i32
    %9 = arith.muli %8, %c128_i32 : i32
    %10 = scf.for %arg5 = %1 to %c64_i32 step %c148_i32 iter_args(%arg6 = %4) -> (i32)  : i32 {
      %11 = arith.divsi %arg5, %c64_i32 : i32
      %12 = arith.muli %11, %c8_i32 : i32
      %13 = arith.subi %c8_i32, %12 : i32
      %14 = arith.minsi %13, %c8_i32 : i32
      %15 = arith.remsi %arg5, %14 : i32
      %16 = arith.addi %12, %15 : i32
      %17 = arith.remsi %arg5, %c64_i32 : i32
      %18 = arith.divsi %17, %14 : i32
      %19 = arith.muli %16, %c256_i32 : i32
      %20 = arith.muli %18, %c256_i32 : i32
      %21 = arith.addi %20, %9 : i32
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %22 = ttng.tmem_store %cst, %result[%token], %true : tensor<256x256xf32, #linear> -> !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>
      %23:2 = scf.for %arg7 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg8 = %false, %arg9 = %22) -> (i1, !ttg.async.token)  : i32 {
        %136 = arith.muli %arg7, %c64_i32 : i32
        %137 = tt.descriptor_load %2[%19, %136] {two_cta_load} : !tt.tensordesc<256x64xbf16, #shared1> -> tensor<256x64xbf16, #blocked>
        %138 = ttg.local_alloc %137 : (tensor<256x64xbf16, #blocked>) -> !ttg.memdesc<256x64xbf16, #shared1, #smem>
        %139 = tt.descriptor_load %3[%21, %136] {two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared1> -> tensor<128x64xbf16, #blocked>
        %140 = ttg.local_alloc %139 : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared1, #smem>
        %141 = ttg.memdesc_trans %140 {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared1, #smem> -> !ttg.memdesc<64x128xbf16, #shared2, #smem>
        %142 = ttng.tc_gen5_mma %138, %141, %result[%arg9], %arg8, %true {two_ctas} : !ttg.memdesc<256x64xbf16, #shared1, #smem>, !ttg.memdesc<64x128xbf16, #shared2, #smem>, !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %142 : i1, !ttg.async.token
      }
      %24 = arith.addi %arg6, %c148_i32 : i32
      %25 = arith.divsi %24, %c64_i32 : i32
      %26 = arith.muli %25, %c8_i32 : i32
      %27 = arith.subi %c8_i32, %26 : i32
      %28 = arith.minsi %27, %c8_i32 : i32
      %29 = arith.remsi %24, %28 : i32
      %30 = arith.addi %26, %29 : i32
      %31 = arith.remsi %24, %c64_i32 : i32
      %32 = arith.divsi %31, %28 : i32
      %33 = arith.muli %30, %c256_i32 : i32
      %34 = arith.muli %32, %c256_i32 : i32
      %result_0, %token_1 = ttng.tmem_load %result[%23#1] : !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<256x256xf32, #linear>
      %35 = tt.reshape %result_0 : tensor<256x256xf32, #linear> -> tensor<256x2x128xf32, #linear2>
      %36 = tt.trans %35 {order = array<i32: 0, 2, 1>} : tensor<256x2x128xf32, #linear2> -> tensor<256x128x2xf32, #linear3>
      %outLHS, %outRHS = tt.split %36 : tensor<256x128x2xf32, #linear3> -> tensor<256x128xf32, #linear4>
      %37 = tt.reshape %outLHS : tensor<256x128xf32, #linear4> -> tensor<256x2x64xf32, #linear5>
      %38 = tt.trans %37 {order = array<i32: 0, 2, 1>} : tensor<256x2x64xf32, #linear5> -> tensor<256x64x2xf32, #linear6>
      %outLHS_2, %outRHS_3 = tt.split %38 : tensor<256x64x2xf32, #linear6> -> tensor<256x64xf32, #linear7>
      %39 = tt.reshape %outLHS_2 : tensor<256x64xf32, #linear7> -> tensor<256x2x32xf32, #linear8>
      %40 = tt.trans %39 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear8> -> tensor<256x32x2xf32, #linear9>
      %outLHS_4, %outRHS_5 = tt.split %40 : tensor<256x32x2xf32, #linear9> -> tensor<256x32xf32, #linear1>
      %41 = tt.reshape %outRHS_3 : tensor<256x64xf32, #linear7> -> tensor<256x2x32xf32, #linear8>
      %42 = tt.trans %41 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear8> -> tensor<256x32x2xf32, #linear9>
      %outLHS_6, %outRHS_7 = tt.split %42 : tensor<256x32x2xf32, #linear9> -> tensor<256x32xf32, #linear1>
      %43 = tt.reshape %outRHS : tensor<256x128xf32, #linear4> -> tensor<256x2x64xf32, #linear5>
      %44 = tt.trans %43 {order = array<i32: 0, 2, 1>} : tensor<256x2x64xf32, #linear5> -> tensor<256x64x2xf32, #linear6>
      %outLHS_8, %outRHS_9 = tt.split %44 : tensor<256x64x2xf32, #linear6> -> tensor<256x64xf32, #linear7>
      %45 = tt.reshape %outLHS_8 : tensor<256x64xf32, #linear7> -> tensor<256x2x32xf32, #linear8>
      %46 = tt.trans %45 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear8> -> tensor<256x32x2xf32, #linear9>
      %outLHS_10, %outRHS_11 = tt.split %46 : tensor<256x32x2xf32, #linear9> -> tensor<256x32xf32, #linear1>
      %47 = tt.reshape %outRHS_9 : tensor<256x64xf32, #linear7> -> tensor<256x2x32xf32, #linear8>
      %48 = tt.trans %47 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear8> -> tensor<256x32x2xf32, #linear9>
      %outLHS_12, %outRHS_13 = tt.split %48 : tensor<256x32x2xf32, #linear9> -> tensor<256x32xf32, #linear1>
      %49 = tt.splat %34 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %50 = arith.addi %49, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %51 = tt.expand_dims %50 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %52 = tt.addptr %6, %51 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %53 = tt.load %52 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %54 = arith.extf %53 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %55 = tt.broadcast %54 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %56 = arith.addf %outLHS_4, %55 : tensor<256x32xf32, #linear1>
      %57 = arith.truncf %56 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %58 = ttg.convert_layout %57 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %34], %58 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %59 = arith.addi %34, %c32_i32 : i32
      %60 = tt.splat %59 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %61 = arith.addi %60, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %62 = tt.expand_dims %61 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %63 = tt.addptr %6, %62 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %64 = tt.load %63 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %65 = arith.extf %64 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %66 = tt.broadcast %65 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %67 = arith.addf %outRHS_5, %66 : tensor<256x32xf32, #linear1>
      %68 = arith.truncf %67 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %69 = ttg.convert_layout %68 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %59], %69 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %70 = arith.addi %34, %c64_i32 : i32
      %71 = tt.splat %70 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %72 = arith.addi %71, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %73 = tt.expand_dims %72 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %74 = tt.addptr %6, %73 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %75 = tt.load %74 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %76 = arith.extf %75 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %77 = tt.broadcast %76 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %78 = arith.addf %outLHS_6, %77 : tensor<256x32xf32, #linear1>
      %79 = arith.truncf %78 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %80 = ttg.convert_layout %79 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %70], %80 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %81 = arith.addi %34, %c96_i32 : i32
      %82 = tt.splat %81 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %83 = arith.addi %82, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %84 = tt.expand_dims %83 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %85 = tt.addptr %6, %84 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %86 = tt.load %85 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %87 = arith.extf %86 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %88 = tt.broadcast %87 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %89 = arith.addf %outRHS_7, %88 : tensor<256x32xf32, #linear1>
      %90 = arith.truncf %89 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %91 = ttg.convert_layout %90 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %81], %91 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %92 = arith.addi %34, %c128_i32 : i32
      %93 = tt.splat %92 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %94 = arith.addi %93, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %95 = tt.expand_dims %94 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %96 = tt.addptr %6, %95 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %97 = tt.load %96 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %98 = arith.extf %97 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %99 = tt.broadcast %98 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %100 = arith.addf %outLHS_10, %99 : tensor<256x32xf32, #linear1>
      %101 = arith.truncf %100 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %102 = ttg.convert_layout %101 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %92], %102 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %103 = arith.addi %34, %c160_i32 : i32
      %104 = tt.splat %103 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %105 = arith.addi %104, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %106 = tt.expand_dims %105 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %107 = tt.addptr %6, %106 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %108 = tt.load %107 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %109 = arith.extf %108 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %110 = tt.broadcast %109 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %111 = arith.addf %outRHS_11, %110 : tensor<256x32xf32, #linear1>
      %112 = arith.truncf %111 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %113 = ttg.convert_layout %112 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %103], %113 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %114 = arith.addi %34, %c192_i32 : i32
      %115 = tt.splat %114 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %116 = arith.addi %115, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %117 = tt.expand_dims %116 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %118 = tt.addptr %6, %117 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %119 = tt.load %118 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %120 = arith.extf %119 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %121 = tt.broadcast %120 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %122 = arith.addf %outLHS_12, %121 : tensor<256x32xf32, #linear1>
      %123 = arith.truncf %122 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %124 = ttg.convert_layout %123 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %114], %124 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      %125 = arith.addi %34, %c224_i32 : i32
      %126 = tt.splat %125 : i32 -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %127 = arith.addi %126, %5 : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>>
      %128 = tt.expand_dims %127 {axis = 0 : i32} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #linear1}>> -> tensor<1x32xi32, #linear1>
      %129 = tt.addptr %6, %128 : tensor<1x32x!tt.ptr<bf16>, #linear1>, tensor<1x32xi32, #linear1>
      %130 = tt.load %129 {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_last>} : tensor<1x32x!tt.ptr<bf16>, #linear1>
      %131 = arith.extf %130 : tensor<1x32xbf16, #linear1> to tensor<1x32xf32, #linear1>
      %132 = tt.broadcast %131 : tensor<1x32xf32, #linear1> -> tensor<256x32xf32, #linear1>
      %133 = arith.addf %outRHS_13, %132 : tensor<256x32xf32, #linear1>
      %134 = arith.truncf %133 : tensor<256x32xf32, #linear1> to tensor<256x32xbf16, #linear1>
      %135 = ttg.convert_layout %134 : tensor<256x32xbf16, #linear1> -> tensor<256x32xbf16, #blocked1>
      tt.descriptor_store %0[%33, %125], %135 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked1>
      scf.yield %24 : i32
    } {tt.data_partition_factor = 2 : i32, tt.warp_specialize}
    tt.return
  }
}

// -----

// CHECK-LABEL: @ws_addmm
// Partition 0.
// CHECK: ttng.tmem_load
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C0:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C1:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C2:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C3:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C4:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C5:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C6:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C7:[0-9]+]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// Partition 1.
// CHECK: ttng.tmem_load
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C0]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C1]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C2]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C3]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C4]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C5]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C6]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CHECK: tt.descriptor_load %{{[0-9]+}}[%[[C7]]] {{.*}}-> tensor<32xbf16
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.expand_dims
// CHECK-NEXT: tt.trans
// CHECK-NEXT: arith.extf
// CHECK-NEXT: ttg.convert_layout
// CHECK-NEXT: tt.broadcast
// CHECK-NEXT: arith.addf
// CNT-COUNT-16: tt.descriptor_load {{.*}}-> tensor<32xbf16
// CNT-NOT: tt.descriptor_load {{.*}}-> tensor<32xbf16

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked4 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 0, 64], [0, 1, 0], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 64, 0], [0, 0, 1], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear3 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear4 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 0, 32], [0, 1, 0], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear5 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 32, 0], [0, 0, 1], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear6 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#linear7 = #ttg.linear<{register = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear8 = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0], [0, 16, 0], [0, 0, 1], [128, 0, 0]], lane = [[1, 0, 0], [2, 0, 0], [4, 0, 0], [8, 0, 0], [16, 0, 0]], warp = [[32, 0, 0], [64, 0, 0]], block = []}>
#linear9 = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 1}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @ws_addmm(%arg0: !tt.ptr<bf16>, %arg1: !tt.ptr<bf16>, %arg2: !tt.ptr<bf16>, %arg3: !tt.ptr<bf16>, %arg4: !tt.ptr<bf16>) attributes {noinline = false} {
    %false = arith.constant false
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %c2048_i64 = arith.constant 2048 : i64
    %c2048_i32 = arith.constant 2048 : i32
    %c128_i32 = arith.constant 128 : i32
    %c128_i64 = arith.constant 128 : i64
    %c148_i32 = arith.constant 148 : i32
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c224_i32 = arith.constant 224 : i32
    %c192_i32 = arith.constant 192 : i32
    %c160_i32 = arith.constant 160 : i32
    %c96_i32 = arith.constant 96 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #linear>
    %0 = tt.make_tensor_descriptor %arg3, [%c2048_i32, %c2048_i32], [%c2048_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<256x32xbf16, #shared>
    %1 = tt.make_tensor_descriptor %arg0, [%c2048_i32], [%c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<32xbf16, #shared1>
    %2 = tt.get_program_id x : i32
    %3 = tt.make_tensor_descriptor %arg1, [%c2048_i32, %c128_i32], [%c128_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<256x64xbf16, #shared2>
    %4 = tt.make_tensor_descriptor %arg2, [%c2048_i32, %c128_i32], [%c128_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared2>
    %5 = arith.subi %2, %c148_i32 : i32
    %6 = nvg.cluster_id
    %7 = arith.remsi %6, %c2_i32 : i32
    %8 = arith.muli %7, %c128_i32 : i32
    %9 = scf.for %arg5 = %2 to %c64_i32 step %c148_i32 iter_args(%arg6 = %5) -> (i32)  : i32 {
      %10 = arith.divsi %arg5, %c64_i32 : i32
      %11 = arith.muli %10, %c8_i32 : i32
      %12 = arith.subi %c8_i32, %11 : i32
      %13 = arith.minsi %12, %c8_i32 : i32
      %14 = arith.remsi %arg5, %13 : i32
      %15 = arith.addi %11, %14 : i32
      %16 = arith.remsi %arg5, %c64_i32 : i32
      %17 = arith.divsi %16, %13 : i32
      %18 = arith.muli %15, %c256_i32 : i32
      %19 = arith.muli %17, %c256_i32 : i32
      %20 = arith.addi %19, %8 : i32
      %result, %token = ttng.tmem_alloc : () -> (!ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
      %21 = ttng.tmem_store %cst, %result[%token], %true : tensor<256x256xf32, #linear> -> !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>
      %22:2 = scf.for %arg7 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg8 = %false, %arg9 = %21) -> (i1, !ttg.async.token)  : i32 {
        %135 = arith.muli %arg7, %c64_i32 : i32
        %136 = tt.descriptor_load %3[%18, %135] {two_cta_load} : !tt.tensordesc<256x64xbf16, #shared2> -> tensor<256x64xbf16, #blocked>
        %137 = ttg.local_alloc %136 : (tensor<256x64xbf16, #blocked>) -> !ttg.memdesc<256x64xbf16, #shared2, #smem>
        %138 = tt.descriptor_load %4[%20, %135] {two_cta_b, two_cta_load} : !tt.tensordesc<128x64xbf16, #shared2> -> tensor<128x64xbf16, #blocked>
        %139 = ttg.local_alloc %138 : (tensor<128x64xbf16, #blocked>) -> !ttg.memdesc<128x64xbf16, #shared2, #smem>
        %140 = ttg.memdesc_trans %139 {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared2, #smem> -> !ttg.memdesc<64x128xbf16, #shared3, #smem>
        %141 = ttng.tc_gen5_mma %137, %140, %result[%arg9], %arg8, %true {two_ctas} : !ttg.memdesc<256x64xbf16, #shared2, #smem>, !ttg.memdesc<64x128xbf16, #shared3, #smem>, !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable>
        scf.yield %true, %141 : i1, !ttg.async.token
      }
      %23 = arith.addi %arg6, %c148_i32 : i32
      %24 = arith.divsi %23, %c64_i32 : i32
      %25 = arith.muli %24, %c8_i32 : i32
      %26 = arith.subi %c8_i32, %25 : i32
      %27 = arith.minsi %26, %c8_i32 : i32
      %28 = arith.remsi %23, %27 : i32
      %29 = arith.addi %25, %28 : i32
      %30 = arith.remsi %23, %c64_i32 : i32
      %31 = arith.divsi %30, %27 : i32
      %32 = arith.muli %29, %c256_i32 : i32
      %33 = arith.muli %31, %c256_i32 : i32
      %result_0, %token_1 = ttng.tmem_load %result[%22#1] : !ttg.memdesc<256x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<256x256xf32, #linear>
      %34 = tt.reshape %result_0 : tensor<256x256xf32, #linear> -> tensor<256x2x128xf32, #linear1>
      %35 = tt.trans %34 {order = array<i32: 0, 2, 1>} : tensor<256x2x128xf32, #linear1> -> tensor<256x128x2xf32, #linear2>
      %outLHS, %outRHS = tt.split %35 : tensor<256x128x2xf32, #linear2> -> tensor<256x128xf32, #linear3>
      %36 = tt.reshape %outLHS : tensor<256x128xf32, #linear3> -> tensor<256x2x64xf32, #linear4>
      %37 = tt.trans %36 {order = array<i32: 0, 2, 1>} : tensor<256x2x64xf32, #linear4> -> tensor<256x64x2xf32, #linear5>
      %outLHS_2, %outRHS_3 = tt.split %37 : tensor<256x64x2xf32, #linear5> -> tensor<256x64xf32, #linear6>
      %38 = tt.reshape %outLHS_2 : tensor<256x64xf32, #linear6> -> tensor<256x2x32xf32, #linear7>
      %39 = tt.trans %38 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear7> -> tensor<256x32x2xf32, #linear8>
      %outLHS_4, %outRHS_5 = tt.split %39 : tensor<256x32x2xf32, #linear8> -> tensor<256x32xf32, #linear9>
      %40 = tt.reshape %outRHS_3 : tensor<256x64xf32, #linear6> -> tensor<256x2x32xf32, #linear7>
      %41 = tt.trans %40 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear7> -> tensor<256x32x2xf32, #linear8>
      %outLHS_6, %outRHS_7 = tt.split %41 : tensor<256x32x2xf32, #linear8> -> tensor<256x32xf32, #linear9>
      %42 = tt.reshape %outRHS : tensor<256x128xf32, #linear3> -> tensor<256x2x64xf32, #linear4>
      %43 = tt.trans %42 {order = array<i32: 0, 2, 1>} : tensor<256x2x64xf32, #linear4> -> tensor<256x64x2xf32, #linear5>
      %outLHS_8, %outRHS_9 = tt.split %43 : tensor<256x64x2xf32, #linear5> -> tensor<256x64xf32, #linear6>
      %44 = tt.reshape %outLHS_8 : tensor<256x64xf32, #linear6> -> tensor<256x2x32xf32, #linear7>
      %45 = tt.trans %44 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear7> -> tensor<256x32x2xf32, #linear8>
      %outLHS_10, %outRHS_11 = tt.split %45 : tensor<256x32x2xf32, #linear8> -> tensor<256x32xf32, #linear9>
      %46 = tt.reshape %outRHS_9 : tensor<256x64xf32, #linear6> -> tensor<256x2x32xf32, #linear7>
      %47 = tt.trans %46 {order = array<i32: 0, 2, 1>} : tensor<256x2x32xf32, #linear7> -> tensor<256x32x2xf32, #linear8>
      %outLHS_12, %outRHS_13 = tt.split %47 : tensor<256x32x2xf32, #linear8> -> tensor<256x32xf32, #linear9>
      %48 = tt.descriptor_load %1[%33] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %49 = ttg.convert_layout %48 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %50 = tt.expand_dims %49 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %51 = tt.trans %50 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %52 = arith.extf %51 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %53 = ttg.convert_layout %52 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %54 = tt.broadcast %53 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %55 = arith.addf %outLHS_4, %54 : tensor<256x32xf32, #linear9>
      %56 = arith.truncf %55 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %57 = ttg.convert_layout %56 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %33], %57 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %58 = arith.addi %33, %c32_i32 : i32
      %59 = tt.descriptor_load %1[%58] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %60 = ttg.convert_layout %59 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %61 = tt.expand_dims %60 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %62 = tt.trans %61 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %63 = arith.extf %62 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %64 = ttg.convert_layout %63 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %65 = tt.broadcast %64 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %66 = arith.addf %outRHS_5, %65 : tensor<256x32xf32, #linear9>
      %67 = arith.truncf %66 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %68 = ttg.convert_layout %67 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %58], %68 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %69 = arith.addi %33, %c64_i32 : i32
      %70 = tt.descriptor_load %1[%69] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %71 = ttg.convert_layout %70 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %72 = tt.expand_dims %71 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %73 = tt.trans %72 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %74 = arith.extf %73 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %75 = ttg.convert_layout %74 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %76 = tt.broadcast %75 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %77 = arith.addf %outLHS_6, %76 : tensor<256x32xf32, #linear9>
      %78 = arith.truncf %77 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %79 = ttg.convert_layout %78 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %69], %79 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %80 = arith.addi %33, %c96_i32 : i32
      %81 = tt.descriptor_load %1[%80] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %82 = ttg.convert_layout %81 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %83 = tt.expand_dims %82 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %84 = tt.trans %83 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %85 = arith.extf %84 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %86 = ttg.convert_layout %85 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %87 = tt.broadcast %86 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %88 = arith.addf %outRHS_7, %87 : tensor<256x32xf32, #linear9>
      %89 = arith.truncf %88 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %90 = ttg.convert_layout %89 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %80], %90 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %91 = arith.addi %33, %c128_i32 : i32
      %92 = tt.descriptor_load %1[%91] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %93 = ttg.convert_layout %92 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %94 = tt.expand_dims %93 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %95 = tt.trans %94 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %96 = arith.extf %95 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %97 = ttg.convert_layout %96 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %98 = tt.broadcast %97 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %99 = arith.addf %outLHS_10, %98 : tensor<256x32xf32, #linear9>
      %100 = arith.truncf %99 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %101 = ttg.convert_layout %100 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %91], %101 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %102 = arith.addi %33, %c160_i32 : i32
      %103 = tt.descriptor_load %1[%102] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %104 = ttg.convert_layout %103 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %105 = tt.expand_dims %104 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %106 = tt.trans %105 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %107 = arith.extf %106 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %108 = ttg.convert_layout %107 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %109 = tt.broadcast %108 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %110 = arith.addf %outRHS_11, %109 : tensor<256x32xf32, #linear9>
      %111 = arith.truncf %110 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %112 = ttg.convert_layout %111 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %102], %112 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %113 = arith.addi %33, %c192_i32 : i32
      %114 = tt.descriptor_load %1[%113] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %115 = ttg.convert_layout %114 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %116 = tt.expand_dims %115 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %117 = tt.trans %116 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %118 = arith.extf %117 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %119 = ttg.convert_layout %118 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %120 = tt.broadcast %119 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %121 = arith.addf %outLHS_12, %120 : tensor<256x32xf32, #linear9>
      %122 = arith.truncf %121 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %123 = ttg.convert_layout %122 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %113], %123 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      %124 = arith.addi %33, %c224_i32 : i32
      %125 = tt.descriptor_load %1[%124] : !tt.tensordesc<32xbf16, #shared1> -> tensor<32xbf16, #blocked1>
      %126 = ttg.convert_layout %125 : tensor<32xbf16, #blocked1> -> tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>>
      %127 = tt.expand_dims %126 {axis = 1 : i32} : tensor<32xbf16, #ttg.slice<{dim = 1, parent = #blocked2}>> -> tensor<32x1xbf16, #blocked2>
      %128 = tt.trans %127 {order = array<i32: 1, 0>} : tensor<32x1xbf16, #blocked2> -> tensor<1x32xbf16, #blocked3>
      %129 = arith.extf %128 : tensor<1x32xbf16, #blocked3> to tensor<1x32xf32, #blocked3>
      %130 = ttg.convert_layout %129 : tensor<1x32xf32, #blocked3> -> tensor<1x32xf32, #linear9>
      %131 = tt.broadcast %130 : tensor<1x32xf32, #linear9> -> tensor<256x32xf32, #linear9>
      %132 = arith.addf %outRHS_13, %131 : tensor<256x32xf32, #linear9>
      %133 = arith.truncf %132 : tensor<256x32xf32, #linear9> to tensor<256x32xbf16, #linear9>
      %134 = ttg.convert_layout %133 : tensor<256x32xbf16, #linear9> -> tensor<256x32xbf16, #blocked4>
      tt.descriptor_store %0[%32, %124], %134 : !tt.tensordesc<256x32xbf16, #shared>, tensor<256x32xbf16, #blocked4>
      scf.yield %23 : i32
    } {tt.data_partition_factor = 2 : i32, tt.warp_specialize}
    tt.return
  }
}
