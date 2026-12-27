// RUN: env TRITON_USE_META_WS=1 triton-opt %s '--nvgpu-warp-specialization=capability=100 num-stages=4 smem-budget=232448' | FileCheck %s --implicit-check-not=nvws.descriptor_load --implicit-check-not=async_task_id --implicit-check-not=ttg.warp_specialize --implicit-check-not=tt.warp_specialize --implicit-check-not=ttg.partition

// Inductor's Blackwell WS persistent TMA mm at M=1 (BLOCK_M=16): the dot is a
// register MMA and partition scheduling puts everything in one partition. The
// A/B descriptor loads feed registers in that same task, so there is no
// channel to build; converting them asserted in getAccumCount. The pass now
// leaves the function as a plain non-WS kernel.

// CHECK-LABEL: @triton_blackwell_ws_persistent_tma
// CHECK: scf.for
// CHECK: tt.descriptor_load
// CHECK-NEXT: tt.descriptor_load
// CHECK: tt.dot

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 0, 1], [8, 0, 0], [0, 0, 64], [0, 1, 0]], lane = [[0, 0, 2], [0, 0, 4], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[0, 0, 8], [0, 0, 16], [0, 0, 32]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 1, 0], [8, 0, 0], [0, 64, 0], [0, 0, 1]], lane = [[0, 2, 0], [0, 4, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]], warp = [[0, 8, 0], [0, 16, 0], [0, 32, 0]], block = []}>
#linear2 = #ttg.linear<{register = [[0, 1], [8, 0], [0, 64]], lane = [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]], warp = [[0, 8], [0, 16], [0, 32]], block = []}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 8], instrShape = [16, 8]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32
    %c512_i32 = arith.constant 512 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %c1_i64 = arith.constant 1 : i64
    %c512_i64 = arith.constant 512 : i64
    %c148_i32 = arith.constant 148 : i32
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %c256_i32 = arith.constant 256 : i32
    %c64_i32 = arith.constant 64 : i32
    %c2_i32 = arith.constant 2 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst = arith.constant dense<512> : tensor<16x1xi32, #blocked>
    %cst_0 = arith.constant dense<512> : tensor<1x128xi32, #blocked>
    %cst_1 = arith.constant dense<1> : tensor<16x1xi32, #blocked>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<16x256xf32, #mma>
    %0 = tt.get_program_id x : i32
    %1 = tt.make_tensor_descriptor %arg0, [%c1_i32, %c1024_i32], [%c1024_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<16x64xf16, #shared>
    %2 = tt.make_tensor_descriptor %arg1, [%c1024_i32, %c512_i32], [%c512_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<64x256xf16, #shared>
    %3 = arith.subi %0, %c148_i32 : i32
    %4 = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
    %5 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
    %6 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<16x128x!tt.ptr<f16>, #blocked>
    %7 = scf.for %arg4 = %0 to %c2_i32 step %c148_i32 iter_args(%arg5 = %3) -> (i32)  : i32 {
      %8 = arith.divsi %arg4, %c16_i32 {ttg.partition = array<i32: 0>} : i32
      %9 = arith.muli %8, %c8_i32 {ttg.partition = array<i32: 0>} : i32
      %10 = arith.subi %c1_i32, %9 {ttg.partition = array<i32: 0>} : i32
      %11 = arith.minsi %10, %c8_i32 {ttg.partition = array<i32: 0>} : i32
      %12 = arith.remsi %arg4, %11 {ttg.partition = array<i32: 0>} : i32
      %13 = arith.addi %9, %12 {ttg.partition = array<i32: 0>} : i32
      %14 = arith.remsi %arg4, %c16_i32 {ttg.partition = array<i32: 0>} : i32
      %15 = arith.divsi %14, %11 {ttg.partition = array<i32: 0>} : i32
      %16 = arith.muli %13, %c16_i32 {ttg.partition = array<i32: 0>} : i32
      %17 = arith.muli %15, %c256_i32 {ttg.partition = array<i32: 0>} : i32
      %18 = scf.for %arg6 = %c0_i32 to %c16_i32 step %c1_i32 iter_args(%arg7 = %cst_2) -> (tensor<16x256xf32, #mma>)  : i32 {
        %62 = arith.muli %arg6, %c64_i32 {loop.cluster = 3 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 0>} : i32
        %63 = tt.descriptor_load %1[%16, %62] {loop.cluster = 3 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 0>} : !tt.tensordesc<16x64xf16, #shared> -> tensor<16x64xf16, #blocked1>
        %64 = tt.descriptor_load %2[%62, %17] {loop.cluster = 3 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 0>} : !tt.tensordesc<64x256xf16, #shared> -> tensor<64x256xf16, #blocked2>
        %65 = ttg.convert_layout %63 {loop.cluster = 0 : i32, loop.stage = 3 : i32} : tensor<16x64xf16, #blocked1> -> tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
        %66 = ttg.convert_layout %64 {loop.cluster = 0 : i32, loop.stage = 3 : i32} : tensor<64x256xf16, #blocked2> -> tensor<64x256xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>>
        %67 = tt.dot %65, %66, %arg7 {loop.cluster = 0 : i32, loop.stage = 3 : i32} : tensor<16x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * tensor<64x256xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>> -> tensor<16x256xf32, #mma>
        scf.yield {ttg.partition = array<i32: 0>} %67 : tensor<16x256xf32, #mma>
      } {tt.scheduled_max_stage = 3 : i32, ttg.partition = array<i32: 0>}
      %19 = arith.addi %arg5, %c148_i32 : i32
      %20 = arith.divsi %19, %c16_i32 : i32
      %21 = arith.muli %20, %c8_i32 : i32
      %22 = arith.subi %c1_i32, %21 : i32
      %23 = arith.minsi %22, %c8_i32 : i32
      %24 = arith.remsi %19, %23 : i32
      %25 = arith.addi %21, %24 : i32
      %26 = arith.remsi %19, %c16_i32 : i32
      %27 = arith.divsi %26, %23 : i32
      %28 = arith.muli %25, %c16_i32 : i32
      %29 = arith.muli %27, %c256_i32 : i32
      %30 = tt.reshape %18 {ttg.partition = array<i32: 0>} : tensor<16x256xf32, #mma> -> tensor<16x2x128xf32, #linear>
      %31 = tt.trans %30 {order = array<i32: 0, 2, 1>, ttg.partition = array<i32: 0>} : tensor<16x2x128xf32, #linear> -> tensor<16x128x2xf32, #linear1>
      %outLHS, %outRHS = tt.split %31 {ttg.partition = array<i32: 0>} : tensor<16x128x2xf32, #linear1> -> tensor<16x128xf32, #linear2>
      %32 = tt.splat %28 : i32 -> tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %33 = arith.addi %32, %4 : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>>
      %34 = tt.expand_dims %33 {axis = 1 : i32} : tensor<16xi32, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<16x1xi32, #blocked>
      %35 = arith.cmpi slt, %34, %cst_1 : tensor<16x1xi32, #blocked>
      %36 = tt.splat %29 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %37 = arith.addi %36, %5 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %38 = tt.expand_dims %37 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
      %39 = arith.cmpi slt, %38, %cst_0 : tensor<1x128xi32, #blocked>
      %40 = tt.broadcast %35 : tensor<16x1xi1, #blocked> -> tensor<16x128xi1, #blocked>
      %41 = tt.broadcast %39 : tensor<1x128xi1, #blocked> -> tensor<16x128xi1, #blocked>
      %42 = arith.andi %40, %41 : tensor<16x128xi1, #blocked>
      %43 = arith.muli %34, %cst : tensor<16x1xi32, #blocked>
      %44 = tt.broadcast %38 : tensor<1x128xi32, #blocked> -> tensor<16x128xi32, #blocked>
      %45 = tt.broadcast %43 : tensor<16x1xi32, #blocked> -> tensor<16x128xi32, #blocked>
      %46 = arith.addi %44, %45 : tensor<16x128xi32, #blocked>
      %47 = tt.addptr %6, %46 : tensor<16x128x!tt.ptr<f16>, #blocked>, tensor<16x128xi32, #blocked>
      %48 = arith.truncf %outLHS {ttg.partition = array<i32: 0>} : tensor<16x128xf32, #linear2> to tensor<16x128xf16, #linear2>
      %49 = ttg.convert_layout %48 {ttg.partition = array<i32: 0>} : tensor<16x128xf16, #linear2> -> tensor<16x128xf16, #blocked>
      tt.store %47, %49, %42 {ttg.partition = array<i32: 0>} : tensor<16x128x!tt.ptr<f16>, #blocked>
      %50 = arith.addi %29, %c128_i32 : i32
      %51 = tt.splat %50 : i32 -> tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %52 = arith.addi %51, %5 : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>>
      %53 = tt.expand_dims %52 {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #blocked}>> -> tensor<1x128xi32, #blocked>
      %54 = arith.cmpi slt, %53, %cst_0 : tensor<1x128xi32, #blocked>
      %55 = tt.broadcast %54 : tensor<1x128xi1, #blocked> -> tensor<16x128xi1, #blocked>
      %56 = arith.andi %40, %55 : tensor<16x128xi1, #blocked>
      %57 = tt.broadcast %53 : tensor<1x128xi32, #blocked> -> tensor<16x128xi32, #blocked>
      %58 = arith.addi %57, %45 : tensor<16x128xi32, #blocked>
      %59 = tt.addptr %6, %58 : tensor<16x128x!tt.ptr<f16>, #blocked>, tensor<16x128xi32, #blocked>
      %60 = arith.truncf %outRHS {ttg.partition = array<i32: 0>} : tensor<16x128xf32, #linear2> to tensor<16x128xf16, #linear2>
      %61 = ttg.convert_layout %60 {ttg.partition = array<i32: 0>} : tensor<16x128xf16, #linear2> -> tensor<16x128xf16, #blocked>
      tt.store %59, %61, %56 {ttg.partition = array<i32: 0>} : tensor<16x128x!tt.ptr<f16>, #blocked>
      scf.yield %19 : i32
    } {tt.warp_specialize, ttg.partition.stages = [0 : i32], ttg.partition.types = ["load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return
  }
}

