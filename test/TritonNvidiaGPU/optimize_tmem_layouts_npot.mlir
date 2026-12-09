// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --triton-nvidia-optimize-tmem-layouts | FileCheck %s

// The epilogue of a warp-specialized GEMM with BLOCK_N=96 under
// TRITON_ALLOW_NPOT (real IR before this pass). The 128x96 accumulator is an
// NPOT view of a 128x128 TMEM allocation. TMemToSharedMemPattern doesn't
// handle NPOT tiles, so the TMEM load keeps its layout instead of aborting.

// CHECK-NOT: ttg.convert_layout
// CHECK: %[[ACC:.*]] = ttng.tmem_load {{.*}} : !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x96xf32, #linear>
// CHECK-NOT: ttg.convert_layout
// CHECK: arith.truncf %[[ACC]] {{.*}} : tensor<128x96xf32, #linear> to tensor<128x96xbf16, #linear>

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 96]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_tem_fused_mm_0(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %true = arith.constant true
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
    %c0_i64 = arith.constant {async_task_id = array<i32: 0>} 0 : i64
    %c148_i32 = arith.constant {async_task_id = array<i32: 0>} 148 : i32
    %c2048_i32 = arith.constant {async_task_id = array<i32: 0>} 2048 : i32
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %2 = ttg.memdesc_index %0[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %2, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %3 = ttg.memdesc_index %0[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %4 = ttg.memdesc_index %0[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %4, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %5 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %6 = ttg.memdesc_index %5[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %6, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %7 = ttg.memdesc_index %5[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %7, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %8 = ttg.memdesc_index %5[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %8, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %9 = ttg.memdesc_index %5[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %9, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %10 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %11 = ttg.memdesc_index %10[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %12 = ttg.memdesc_index %10[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %12, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %13 = ttg.memdesc_index %10[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %14 = ttg.memdesc_index %10[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %14, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %15 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %16 = ttg.memdesc_index %15[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %16, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %15[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %15[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.memdesc_index %15[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %20 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %20[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %20[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %20[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %20[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %25 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %26 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %25[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %26[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %25[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.memdesc_index %26[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %30, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %25[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.memdesc_index %26[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %32, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %25[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %34 = ttg.memdesc_index %26[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %34, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %35 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %36 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %35[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.memdesc_index %36[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %38, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 4 : i32, buffer.id = 3 : i32} : () -> !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128>
    %39 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable>
    %40 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 1 : i32} : () -> !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable>
    %41 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 2 : i32} : () -> !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable>
    ttg.warp_specialize(%result, %40, %41, %10, %15, %0, %5, %20, %arg2, %39, %arg0, %arg1, %26, %35, %36) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"]}
    default {
      %42 = tt.get_program_id x {async_task_id = array<i32: 0>} : i32
      %43 = scf.for %arg4 = %42 to %c2048_i32 step %c148_i32 iter_args(%arg5 = %c0_i64) -> (i64)  : i32 {
        %44 = arith.divui %arg5, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %45 = arith.muli %44, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %46 = arith.subi %arg5, %45 {async_task_id = array<i32: 0>} : i64
        %47 = arith.trunci %46 {async_task_id = array<i32: 0>} : i64 to i32
        %48 = arith.andi %44, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %49 = arith.trunci %48 {async_task_id = array<i32: 0>} : i64 to i1
        %50 = ttg.memdesc_index %result[%47] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128> -> !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
        %51 = ttg.memdesc_index %20[%47] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %52 = arith.extui %49 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %51, %52 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %result_0 = ttng.tmem_load %50 {async_task_id = array<i32: 0>, tmem.end = array<i32: 0>} : !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x96xf32, #linear>
        %53 = ttg.memdesc_index %26[%47] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %53, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 4 : i32, minRegionId = 4 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %54 = arith.truncf %result_0 {async_task_id = array<i32: 0>} : tensor<128x96xf32, #linear> to tensor<128x96xbf16, #linear>
        %55 = ttg.memdesc_index %39[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x96xbf16, #shared1, #smem, mutable>
        %56 = arith.andi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %57 = arith.trunci %56 {async_task_id = array<i32: 0>} : i64 to i1
        %58 = ttg.memdesc_index %36[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %59 = arith.xori %57, %true : i1
        %60 = arith.extui %59 : i1 to i32
        ttng.wait_barrier %58, %60 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 4 : i32, minRegionId = 4 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %54, %55 {async_task_id = array<i32: 0>} : tensor<128x96xbf16, #linear> -> !ttg.memdesc<128x96xbf16, #shared1, #smem, mutable>
        %61 = ttg.memdesc_index %35[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %61, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %62 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %62 : i64
      } {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg4: !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128>, %arg5: !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg12: !tt.ptr<bf16>, %arg13: !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !tt.ptr<bf16>, %arg16: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg17: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c1_i64_0 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c0_i64_2 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c0_i32_3 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c1_i32_4 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %c2048_i32_5 = arith.constant {async_task_id = array<i32: 1>} 2048 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 1>} 64 : i32
      %c148_i32_6 = arith.constant {async_task_id = array<i32: 1>} 148 : i32
      %true_7 = arith.constant {async_task_id = array<i32: 1>} true
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %42 = tt.get_program_id x {async_task_id = array<i32: 1>} : i32
      %43:2 = scf.for %arg19 = %42 to %c2048_i32_5 step %c148_i32_6 iter_args(%arg20 = %c0_i64_2, %arg21 = %c0_i64_2) -> (i64, i64)  : i32 {
        %44 = arith.divui %arg20, %c4_i64_1 {async_task_id = array<i32: 1>} : i64
        %45 = arith.muli %44, %c4_i64_1 {async_task_id = array<i32: 1>} : i64
        %46 = arith.subi %arg20, %45 {async_task_id = array<i32: 1>} : i64
        %47 = arith.trunci %46 {async_task_id = array<i32: 1>} : i64 to i32
        %48 = arith.andi %44, %c1_i64_0 {async_task_id = array<i32: 1>} : i64
        %49 = arith.trunci %48 {async_task_id = array<i32: 1>} : i64 to i1
        %50 = ttg.memdesc_index %arg16[%47] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %51 = arith.xori %49, %true_7 : i1
        %52 = arith.extui %51 : i1 to i32
        ttng.wait_barrier %50, %52 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %53:2 = scf.for %arg22 = %c0_i32_3 to %c64_i32 step %c1_i32_4 iter_args(%arg23 = %false, %arg24 = %arg21) -> (i1, i64)  : i32 {
          %56 = arith.divui %arg24, %c4_i64_1 {async_task_id = array<i32: 1>} : i64
          %57 = arith.muli %56, %c4_i64_1 {async_task_id = array<i32: 1>} : i64
          %58 = arith.subi %arg24, %57 {async_task_id = array<i32: 1>} : i64
          %59 = arith.trunci %58 {async_task_id = array<i32: 1>} : i64 to i32
          %60 = arith.andi %56, %c1_i64_0 {async_task_id = array<i32: 1>} : i64
          %61 = arith.trunci %60 {async_task_id = array<i32: 1>} : i64 to i1
          %62 = ttg.memdesc_index %arg4[%47] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128> -> !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>
          %63 = ttg.memdesc_index %arg5[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %64 = ttg.memdesc_index %arg6[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x96xbf16, #shared1, #smem, mutable>
          %65 = ttg.memdesc_index %arg7[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %66 = ttg.memdesc_index %arg8[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %67 = arith.extui %61 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %66, %67, %true_7 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 1>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %68 = ttg.memdesc_index %arg9[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %69 = ttg.memdesc_index %arg10[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %69, %67, %true_7 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %63, %64, %62, %arg23, %true_7, %65[%true_7], %68[%true_7] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>} : !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<64x96xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x96xf32, #tmem, #ttng.tensor_memory, mutable, 128x128>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %70 = arith.addi %arg24, %c1_i64_0 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_7, %70 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %54 = ttg.memdesc_index %arg11[%47] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %54 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %55 = arith.addi %arg20, %c1_i64_0 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %55, %53#1 : i64, i64
      } {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg4: !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128>, %arg5: !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg12: !tt.ptr<bf16>, %arg13: !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !tt.ptr<bf16>, %arg16: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg17: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c2195_i32 = arith.constant 2195 : i32
      %42 = ub.poison : !ttg.async.token
      %c1900_i32 = arith.constant 1900 : i32
      %c1_i32_0 = arith.constant 1 : i32
      %c0_i32_1 = arith.constant 0 : i32
      %true_2 = arith.constant true
      %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
      %c2048_i32_3 = arith.constant {async_task_id = array<i32: 2>} 2048 : i32
      %c512_i32 = arith.constant {async_task_id = array<i32: 2>} 512 : i32
      %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %c8_i32 = arith.constant {async_task_id = array<i32: 2>} 8 : i32
      %c148_i32_4 = arith.constant {async_task_id = array<i32: 2>} 148 : i32
      %c4096_i32 = arith.constant {async_task_id = array<i32: 2>} 4096 : i32
      %c6144_i32 = arith.constant {async_task_id = array<i32: 2>} 6144 : i32
      %c6144_i64 = arith.constant {async_task_id = array<i32: 2>} 6144 : i64
      %c1_i64_5 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %43 = tt.make_tensor_descriptor %arg12, [%c4096_i32, %c6144_i32], [%c6144_i64, %c1_i64_5] {async_task_id = array<i32: 2>} : !tt.ptr<bf16>, !tt.tensordesc<128x96xbf16, #shared1>
      %44 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %45 = arith.cmpi slt, %44, %c2048_i32_3 : i32
      %46 = arith.divsi %44, %c512_i32 {async_task_id = array<i32: 2>} : i32
      %47 = arith.muli %46, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %48 = arith.subi %c32_i32, %47 {async_task_id = array<i32: 2>} : i32
      %49 = arith.minsi %48, %c8_i32 {async_task_id = array<i32: 2>} : i32
      %50 = arith.remsi %44, %49 {async_task_id = array<i32: 2>} : i32
      %51 = arith.addi %47, %50 {async_task_id = array<i32: 2>} : i32
      %52 = arith.remsi %44, %c512_i32 {async_task_id = array<i32: 2>} : i32
      %53 = arith.divsi %52, %49 {async_task_id = array<i32: 2>} : i32
      %54 = arith.muli %51, %c128_i32 {async_task_id = array<i32: 2>} : i32
      %55 = arith.muli %53, %c96_i32 {async_task_id = array<i32: 2>} : i32
      %56 = ttg.memdesc_index %arg13[%c0_i32_1] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x96xbf16, #shared1, #smem, mutable>
      %57 = ttg.memdesc_index %arg17[%c0_i32_1] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.wait_barrier %57, %c0_i32_1, %45 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %58 = scf.if %45 -> (!ttg.async.token) {
        %64 = ttng.async_tma_copy_local_to_global %43[%54, %55] %56 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x96xbf16, #shared1>, !ttg.memdesc<128x96xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        scf.yield %64 : !ttg.async.token
      } else {
        scf.yield %42 : !ttg.async.token
      }
      %59 = ttg.memdesc_index %arg18[%c0_i32_1] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %60:3 = scf.for %arg19 = %44 to %c1900_i32 step %c148_i32_4 iter_args(%arg20 = %44, %arg21 = %c1_i64_5, %arg22 = %58) -> (i32, i64, !ttg.async.token)  : i32 {
        %64 = arith.addi %arg20, %c148_i32_4 {async_task_id = array<i32: 2>} : i32
        %65 = arith.divsi %64, %c512_i32 {async_task_id = array<i32: 2>} : i32
        %66 = arith.muli %65, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %67 = arith.subi %c32_i32, %66 {async_task_id = array<i32: 2>} : i32
        %68 = arith.minsi %67, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %69 = arith.remsi %64, %68 {async_task_id = array<i32: 2>} : i32
        %70 = arith.addi %66, %69 {async_task_id = array<i32: 2>} : i32
        %71 = arith.remsi %64, %c512_i32 {async_task_id = array<i32: 2>} : i32
        %72 = arith.divsi %71, %68 {async_task_id = array<i32: 2>} : i32
        %73 = arith.muli %70, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %74 = arith.muli %72, %c96_i32 {async_task_id = array<i32: 2>} : i32
        %75 = arith.andi %arg21, %c1_i64_5 {async_task_id = array<i32: 2>} : i64
        %76 = arith.trunci %75 {async_task_id = array<i32: 2>} : i64 to i1
        %77 = arith.extui %76 : i1 to i32
        ttng.async_tma_store_token_wait %arg22 , %59[%true_2]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %57, %77 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %78 = ttng.async_tma_copy_local_to_global %43[%73, %74] %56 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x96xbf16, #shared1>, !ttg.memdesc<128x96xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %79 = arith.addi %arg21, %c1_i64_5 {async_task_id = array<i32: 2>} : i64
        scf.yield %64, %79, %78 : i32, i64, !ttg.async.token
      } {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      %61 = arith.subi %c2195_i32, %44 : i32
      %62 = arith.divsi %61, %c148_i32_4 : i32
      %63 = arith.cmpi sge, %62, %c1_i32_0 : i32
      scf.if %63 {
        ttng.async_tma_store_token_wait %60#2 , %59[%true_2]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
      }
      ttg.warp_return
    }
    partition2(%arg4: !ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128>, %arg5: !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg12: !tt.ptr<bf16>, %arg13: !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !tt.ptr<bf16>, %arg16: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg17: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %true_0 = arith.constant {async_task_id = array<i32: 3>} true
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c0_i64_2 = arith.constant {async_task_id = array<i32: 3>} 0 : i64
      %c0_i32_3 = arith.constant {async_task_id = array<i32: 3>} 0 : i32
      %c1_i32_4 = arith.constant {async_task_id = array<i32: 3>} 1 : i32
      %c32_i32 = arith.constant {async_task_id = array<i32: 3>} 32 : i32
      %c2048_i32_5 = arith.constant {async_task_id = array<i32: 3>} 2048 : i32
      %c512_i32 = arith.constant {async_task_id = array<i32: 3>} 512 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 3>} 64 : i32
      %c96_i32 = arith.constant {async_task_id = array<i32: 3>} 96 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 3>} 128 : i32
      %c8_i32 = arith.constant {async_task_id = array<i32: 3>} 8 : i32
      %c148_i32_6 = arith.constant {async_task_id = array<i32: 3>} 148 : i32
      %c4096_i64 = arith.constant {async_task_id = array<i32: 3>} 4096 : i64
      %c4096_i32 = arith.constant {async_task_id = array<i32: 3>} 4096 : i32
      %c6144_i32 = arith.constant {async_task_id = array<i32: 3>} 6144 : i32
      %c6144_i64 = arith.constant {async_task_id = array<i32: 3>} 6144 : i64
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 3>} 1 : i64
      %42 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %43 = tt.make_tensor_descriptor %arg14, [%c4096_i32, %c4096_i32], [%c4096_i64, %c1_i64_7] {async_task_id = array<i32: 3>} : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared2>
      %44 = tt.make_tensor_descriptor %arg15, [%c4096_i32, %c6144_i32], [%c6144_i64, %c1_i64_7] {async_task_id = array<i32: 3>} : !tt.ptr<bf16>, !tt.tensordesc<64x96xbf16, #shared1>
      %45 = scf.for %arg19 = %42 to %c2048_i32_5 step %c148_i32_6 iter_args(%arg20 = %c0_i64_2) -> (i64)  : i32 {
        %46 = arith.divsi %arg19, %c512_i32 {async_task_id = array<i32: 3>} : i32
        %47 = arith.muli %46, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %48 = arith.subi %c32_i32, %47 {async_task_id = array<i32: 3>} : i32
        %49 = arith.minsi %48, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %50 = arith.remsi %arg19, %49 {async_task_id = array<i32: 3>} : i32
        %51 = arith.addi %47, %50 {async_task_id = array<i32: 3>} : i32
        %52 = arith.remsi %arg19, %c512_i32 {async_task_id = array<i32: 3>} : i32
        %53 = arith.divsi %52, %49 {async_task_id = array<i32: 3>} : i32
        %54 = arith.muli %51, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %55 = arith.muli %53, %c96_i32 {async_task_id = array<i32: 3>} : i32
        %56 = scf.for %arg21 = %c0_i32_3 to %c64_i32 step %c1_i32_4 iter_args(%arg22 = %arg20) -> (i64)  : i32 {
          %57 = arith.muli %arg21, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %58 = arith.divui %arg22, %c4_i64_1 {async_task_id = array<i32: 3>} : i64
          %59 = arith.muli %58, %c4_i64_1 {async_task_id = array<i32: 3>} : i64
          %60 = arith.subi %arg22, %59 {async_task_id = array<i32: 3>} : i64
          %61 = arith.trunci %60 {async_task_id = array<i32: 3>} : i64 to i32
          %62 = arith.andi %58, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          %63 = arith.trunci %62 {async_task_id = array<i32: 3>} : i64 to i1
          %64 = ttg.memdesc_index %arg7[%61] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %65 = arith.xori %63, %true_0 {async_task_id = array<i32: 3>} : i1
          %66 = arith.extui %65 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %64, %66 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 1>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %67 = ttg.memdesc_index %arg8[%61] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %67, 16384 {async_task_id = array<i32: 3>}, %true_0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %68 = ttg.memdesc_index %arg5[%61] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %43[%54, %57] %68, %67, %true_0 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %69 = ttg.memdesc_index %arg9[%61] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %69, %66 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %70 = ttg.memdesc_index %arg10[%61] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %70, 12288 {async_task_id = array<i32: 3>}, %true_0 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %71 = ttg.memdesc_index %arg6[%61] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x96xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %44[%57, %55] %71, %70, %true_0 {async_task_id = array<i32: 3>} : !tt.tensordesc<64x96xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64x96xbf16, #shared1, #smem, mutable>
          %72 = arith.addi %arg22, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %72 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        scf.yield {async_task_id = array<i32: 3>} %56 : i64
      } {async_task_id = array<i32: 3>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.warp_specialize, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    } : (!ttg.memdesc<4x128x96xf32, #tmem, #ttng.tensor_memory, mutable, 4x128x128>, !ttg.memdesc<4x128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<4x64x96xbf16, #shared1, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<1x128x96xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %12 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %14 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %16 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %8 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %9 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %30 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %32 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %38 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
