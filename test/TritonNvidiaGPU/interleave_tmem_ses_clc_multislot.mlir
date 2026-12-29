// RUN: triton-opt %s --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=SINK
// RUN: env TRITON_DISABLE_SES_CLC_SINK=1 triton-opt %s --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=NOSINK

// Pre-InterleaveTMem IR of Inductor's persistent TMA Blackwell WS mm template (1-CTA 128x256x64, 4 epilogue subtiles,
// SEPARATE_EPILOGUE_STORE, CLC tile loop, no bias) with a 3-slot staging ring (buffer 0). With the sink, each subtile's load
// moves after the previous subtile's store; the accumulator release (buffer 7) follows the last load.

// SINK: ttg.warp_specialize
// SINK: ttng.tmem_load
// SINK-NOT: ttng.tmem_load
// SINK: ttg.local_store
// SINK: ttng.tmem_load
// SINK-NOT: ttng.tmem_load
// SINK: ttg.local_store
// SINK: ttng.tmem_load
// SINK-NOT: ttng.tmem_load
// SINK: ttg.local_store
// SINK: ttng.tmem_load
// SINK-NOT: ttg.local_store
// SINK: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 7>
// SINK: ttg.local_store

// NOSINK: ttg.warp_specialize
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.tmem_load
// NOSINK-NOT: ttg.local_store
// NOSINK: ttng.arrive_barrier {{.*}}guardedBufferIds = array<i32: 7>

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem2 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
    %c3_i64 = arith.constant {async_task_id = array<i32: 0>} 3 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
    %c2_i64 = arith.constant {async_task_id = array<i32: 0>} 2 : i64
    %c0_i64 = arith.constant {async_task_id = array<i32: 0>} 0 : i64
    %true = arith.constant {async_task_id = array<i32: 0>} true
    %c63_i64 = arith.constant {async_task_id = array<i32: 0>} 63 : i64
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %2 = ttg.memdesc_index %0[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %2, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %3 = ttg.memdesc_index %0[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %4 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %5 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %6 = ttg.memdesc_index %4[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %6, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %7 = ttg.memdesc_index %4[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %7, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %8 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %9 = ttg.memdesc_index %8[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %9, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %10 = ttg.memdesc_index %8[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %10, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %11 = ttg.memdesc_index %8[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %12 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %13 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %14 = ttg.memdesc_index %12[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %14, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %15 = ttg.memdesc_index %12[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %15, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %16 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %16[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %16[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %20 = ttg.memdesc_index %19[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %20, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %19[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %23 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %23[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %25, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %26 = ttg.memdesc_index %22[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %26, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %23[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %22[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %23[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %31 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %32 = ttg.memdesc_index %30[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %32, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %31[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %34 = ttg.memdesc_index %30[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %34, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %35 = ttg.memdesc_index %31[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %35, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %36 = ttg.memdesc_index %30[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %36, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %31[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.memdesc_index %30[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %38, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %39 = ttg.memdesc_index %31[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %39, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 2 : i32, buffer.id = 7 : i32} : () -> !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %40 = ttg.local_alloc {allocation.shareGroup = 0 : i32, buffer.copy = 3 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>
    %41 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>
    %42 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable>
    %43 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 6 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%result, %41, %42, %8, %12, %0, %4, %16, %43, %arg2, %40, %arg0, %arg1, %19, %22, %23, %30, %31) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"]}
    default {
      %44:2 = scf.while (%arg4 = %true, %arg5 = %c0_i64, %arg6 = %c0_i64) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg4) {async_task_id = array<i32: 0>} %arg5, %arg6 : i64, i64
      } do {
      ^bb0(%arg4: i64, %arg5: i64):
        %45 = arith.divui %arg4, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %46 = arith.muli %45, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %47 = arith.subi %arg4, %46 {async_task_id = array<i32: 0>} : i64
        %48 = arith.trunci %47 {async_task_id = array<i32: 0>} : i64 to i32
        %49 = arith.andi %45, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %50 = arith.trunci %49 {async_task_id = array<i32: 0>} : i64 to i1
        %51 = ttg.memdesc_index %result[%48] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
        %52 = ttg.memdesc_index %16[%48] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %53 = arith.extui %50 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %52, %53 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %54 = ttng.tmem_subslice %51 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %55 = ttng.tmem_subslice %54 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_0 = ttng.tmem_load %55 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %56 = ttng.tmem_subslice %54 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_1 = ttng.tmem_load %56 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %57 = ttng.tmem_subslice %51 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %58 = ttng.tmem_subslice %57 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_2 = ttng.tmem_load %58 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %59 = ttng.tmem_subslice %57 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_3 = ttng.tmem_load %59 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %60 = ttg.memdesc_index %19[%48] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %60, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %61 = arith.truncf %result_0 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %62 = arith.divui %arg5, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %63 = arith.muli %62, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %64 = arith.subi %arg5, %63 {async_task_id = array<i32: 0>} : i64
        %65 = arith.trunci %64 {async_task_id = array<i32: 0>} : i64 to i32
        %66 = ttg.memdesc_index %40[%65] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %67 = arith.andi %62, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %68 = arith.trunci %67 {async_task_id = array<i32: 0>} : i64 to i1
        %69 = ttg.memdesc_index %23[%65] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %70 = arith.xori %68, %true : i1
        %71 = arith.extui %70 : i1 to i32
        ttng.wait_barrier %69, %71 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %61, %66 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %72 = ttg.memdesc_index %22[%65] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %72, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %73 = arith.truncf %result_1 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %74 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %75 = arith.divui %74, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %76 = arith.muli %75, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %77 = arith.subi %74, %76 {async_task_id = array<i32: 0>} : i64
        %78 = arith.trunci %77 {async_task_id = array<i32: 0>} : i64 to i32
        %79 = ttg.memdesc_index %40[%78] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %80 = arith.andi %75, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %81 = arith.trunci %80 {async_task_id = array<i32: 0>} : i64 to i1
        %82 = ttg.memdesc_index %23[%78] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %83 = arith.xori %81, %true : i1
        %84 = arith.extui %83 : i1 to i32
        ttng.wait_barrier %82, %84 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %73, %79 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %85 = ttg.memdesc_index %22[%78] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %85, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %86 = arith.truncf %result_2 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %87 = arith.addi %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %88 = arith.divui %87, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %89 = arith.muli %88, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %90 = arith.subi %87, %89 {async_task_id = array<i32: 0>} : i64
        %91 = arith.trunci %90 {async_task_id = array<i32: 0>} : i64 to i32
        %92 = ttg.memdesc_index %40[%91] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %93 = arith.andi %88, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %94 = arith.trunci %93 {async_task_id = array<i32: 0>} : i64 to i1
        %95 = ttg.memdesc_index %23[%91] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %96 = arith.xori %94, %true : i1
        %97 = arith.extui %96 : i1 to i32
        ttng.wait_barrier %95, %97 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %86, %92 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %98 = ttg.memdesc_index %22[%91] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %98, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %99 = arith.truncf %result_3 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %100 = arith.addi %arg5, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %101 = arith.divui %100, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %102 = arith.muli %101, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %103 = arith.subi %100, %102 {async_task_id = array<i32: 0>} : i64
        %104 = arith.trunci %103 {async_task_id = array<i32: 0>} : i64 to i32
        %105 = ttg.memdesc_index %40[%104] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %106 = arith.andi %101, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %107 = arith.trunci %106 {async_task_id = array<i32: 0>} : i64 to i1
        %108 = ttg.memdesc_index %23[%104] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %109 = arith.xori %107, %true : i1
        %110 = arith.extui %109 : i1 to i32
        ttng.wait_barrier %108, %110 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %99, %105 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %111 = ttg.memdesc_index %22[%104] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %111, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %112 = arith.addi %arg5, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %113 = arith.divui %arg4, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %114 = arith.muli %113, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %115 = arith.subi %arg4, %114 {async_task_id = array<i32: 0>} : i64
        %116 = arith.trunci %115 {async_task_id = array<i32: 0>} : i64 to i32
        %117 = arith.andi %113, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %118 = arith.trunci %117 {async_task_id = array<i32: 0>} : i64 to i1
        %119 = ttg.memdesc_index %43[%116] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = ttg.memdesc_index %30[%116] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %121 = arith.extui %118 : i1 to i32
        ttng.wait_barrier %120, %121 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %122 = ttg.local_load %119 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
        %123 = ttg.memdesc_index %31[%116] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %123, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %124 = tt.unsplat %122 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked>
        %125 = arith.shrui %124, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %126 = arith.trunci %125 {async_task_id = array<i32: 0>} : i64 to i1
        %127 = arith.addi %arg4, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %126, %127, %112 : i1, i64, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg4: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c3_i64_1 = arith.constant {async_task_id = array<i32: 1>} 3 : i64
      %c1_i64_2 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c2_i64_3 = arith.constant {async_task_id = array<i32: 1>} 2 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_6 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c206_i32 = arith.constant {async_task_id = array<i32: 1>} 206 : i32
      %true_7 = arith.constant {async_task_id = array<i32: 1>} true
      %c1_i32_8 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %44:2 = scf.while (%arg22 = %true_7, %arg23 = %c0_i64_4, %arg24 = %c0_i64_4) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 1>} %arg23, %arg24 : i64, i64
      } do {
      ^bb0(%arg22: i64, %arg23: i64):
        %45 = arith.divui %arg22, %c2_i64_3 {async_task_id = array<i32: 1>} : i64
        %46 = arith.muli %45, %c2_i64_3 {async_task_id = array<i32: 1>} : i64
        %47 = arith.subi %arg22, %46 {async_task_id = array<i32: 1>} : i64
        %48 = arith.trunci %47 {async_task_id = array<i32: 1>} : i64 to i32
        %49 = arith.andi %45, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        %50 = arith.trunci %49 {async_task_id = array<i32: 1>} : i64 to i1
        %51 = ttg.memdesc_index %arg17[%48] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %52 = arith.xori %50, %true_7 : i1
        %53 = arith.extui %52 : i1 to i32
        ttng.wait_barrier %51, %53 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %54:2 = scf.for %arg24 = %c0_i32_6 to %c206_i32 step %c1_i32_8 iter_args(%arg25 = %false, %arg26 = %arg23) -> (i1, i64)  : i32 {
          %71 = arith.divui %arg26, %c3_i64_1 {async_task_id = array<i32: 1>} : i64
          %72 = arith.muli %71, %c3_i64_1 {async_task_id = array<i32: 1>} : i64
          %73 = arith.subi %arg26, %72 {async_task_id = array<i32: 1>} : i64
          %74 = arith.trunci %73 {async_task_id = array<i32: 1>} : i64 to i32
          %75 = arith.andi %71, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
          %76 = arith.trunci %75 {async_task_id = array<i32: 1>} : i64 to i1
          %77 = ttg.memdesc_index %arg4[%48] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
          %78 = ttg.memdesc_index %arg5[%74] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %79 = ttg.memdesc_index %arg6[%74] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x256xbf16, #shared1, #smem, mutable>
          %80 = ttg.memdesc_index %arg7[%74] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %81 = ttg.memdesc_index %arg8[%74] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %82 = arith.extui %76 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %81, %82, %true_7 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %83 = ttg.memdesc_index %arg9[%74] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %84 = ttg.memdesc_index %arg10[%74] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %84, %82, %true_7 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %78, %79, %77, %arg25, %true_7, %80[%true_7], %83[%true_7] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>} : !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<64x256xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %85 = arith.addi %arg26, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_7, %85 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %55 = ttg.memdesc_index %arg11[%48] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %55 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %56 = arith.divui %arg22, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %57 = arith.muli %56, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %58 = arith.subi %arg22, %57 {async_task_id = array<i32: 1>} : i64
        %59 = arith.trunci %58 {async_task_id = array<i32: 1>} : i64 to i32
        %60 = arith.andi %56, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        %61 = arith.trunci %60 {async_task_id = array<i32: 1>} : i64 to i1
        %62 = ttg.memdesc_index %arg12[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %63 = ttg.memdesc_index %arg20[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %64 = arith.extui %61 : i1 to i32
        ttng.wait_barrier %63, %64 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %65 = ttg.local_load %62 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %66 = ttg.memdesc_index %arg21[%59] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %66, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %67 = tt.unsplat %65 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked1>
        %68 = arith.shrui %67, %c63_i64_5 {async_task_id = array<i32: 1>} : i64
        %69 = arith.trunci %68 {async_task_id = array<i32: 1>} : i64 to i1
        %70 = arith.addi %arg22, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %69, %70, %54#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg4: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c14848_i64 = arith.constant 14848 : i64
      %c1_i32_0 = arith.constant 1 : i32
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c2_i64_2 = arith.constant {async_task_id = array<i32: 2>} 2 : i64
      %c3_i64_3 = arith.constant {async_task_id = array<i32: 2>} 3 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 2>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 2>} 2147483647 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 2>} 63 : i64
      %c192_i32 = arith.constant {async_task_id = array<i32: 2>} 192 : i32
      %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
      %c464_i32 = arith.constant {async_task_id = array<i32: 2>} 464 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 2>} 64 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 2>} 256 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %true_6 = arith.constant {async_task_id = array<i32: 2>} true
      %c16_i32 = arith.constant {async_task_id = array<i32: 2>} 16 : i32
      %c4096_i32 = arith.constant {async_task_id = array<i32: 2>} 4096 : i32
      %c7424_i32 = arith.constant {async_task_id = array<i32: 2>} 7424 : i32
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %44 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %44, %arg13, [%c64_i32, %c128_i32], [%c7424_i32, %c4096_i32], [%c14848_i64], [%c1_i32_0, %c1_i32_0] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %44 : !tt.ptr<i8>
      %45 = ttng.reinterpret_tensor_descriptor %44 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      %46 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %47:3 = scf.while (%arg22 = %true_6, %arg23 = %46, %arg24 = %c0_i64_4, %arg25 = %c0_i64_4) : (i1, i32, i64, i64) -> (i32, i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 2>} %arg23, %arg24, %arg25 : i32, i64, i64
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64):
        %48 = arith.divsi %arg22, %c464_i32 {async_task_id = array<i32: 2>} : i32
        %49 = arith.muli %48, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %50 = arith.subi %c32_i32, %49 {async_task_id = array<i32: 2>} : i32
        %51 = arith.minsi %50, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %52 = arith.remsi %arg22, %51 {async_task_id = array<i32: 2>} : i32
        %53 = arith.addi %49, %52 {async_task_id = array<i32: 2>} : i32
        %54 = arith.remsi %arg22, %c464_i32 {async_task_id = array<i32: 2>} : i32
        %55 = arith.divsi %54, %51 {async_task_id = array<i32: 2>} : i32
        %56 = arith.muli %53, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %57 = arith.muli %55, %c256_i32 {async_task_id = array<i32: 2>} : i32
        %58 = arith.divui %arg24, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %59 = arith.muli %58, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %60 = arith.subi %arg24, %59 {async_task_id = array<i32: 2>} : i64
        %61 = arith.trunci %60 {async_task_id = array<i32: 2>} : i64 to i32
        %62 = arith.andi %58, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %63 = arith.trunci %62 {async_task_id = array<i32: 2>} : i64 to i1
        %64 = ttg.memdesc_index %arg14[%61] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %65 = ttg.memdesc_index %arg18[%61] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %66 = arith.extui %63 : i1 to i32
        ttng.wait_barrier %65, %66 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %67 = ttng.async_tma_copy_local_to_global %45[%56, %57] %64 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %68 = ttg.memdesc_index %arg19[%61] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %69 = arith.addi %57, %c64_i32 {async_task_id = array<i32: 2>} : i32
        %70 = arith.addi %arg24, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %71 = arith.divui %70, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %72 = arith.muli %71, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %73 = arith.subi %70, %72 {async_task_id = array<i32: 2>} : i64
        %74 = arith.trunci %73 {async_task_id = array<i32: 2>} : i64 to i32
        %75 = arith.andi %71, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %76 = arith.trunci %75 {async_task_id = array<i32: 2>} : i64 to i1
        %77 = ttg.memdesc_index %arg14[%74] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %78 = ttg.memdesc_index %arg18[%74] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %79 = arith.extui %76 : i1 to i32
        ttng.wait_barrier %78, %79 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %80 = ttng.async_tma_copy_local_to_global %45[%56, %69] %77 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %81 = ttg.memdesc_index %arg19[%74] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %82 = arith.addi %57, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %83 = arith.addi %arg24, %c2_i64_2 {async_task_id = array<i32: 2>} : i64
        %84 = arith.divui %83, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %85 = arith.muli %84, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %86 = arith.subi %83, %85 {async_task_id = array<i32: 2>} : i64
        %87 = arith.trunci %86 {async_task_id = array<i32: 2>} : i64 to i32
        %88 = arith.andi %84, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %89 = arith.trunci %88 {async_task_id = array<i32: 2>} : i64 to i1
        %90 = ttg.memdesc_index %arg14[%87] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %91 = ttg.memdesc_index %arg18[%87] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %92 = arith.extui %89 : i1 to i32
        ttng.wait_barrier %91, %92 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %93 = ttng.async_tma_copy_local_to_global %45[%56, %82] %90 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %94 = ttg.memdesc_index %arg19[%87] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %95 = arith.addi %57, %c192_i32 {async_task_id = array<i32: 2>} : i32
        %96 = arith.addi %arg24, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %97 = arith.divui %96, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %98 = arith.muli %97, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %99 = arith.subi %96, %98 {async_task_id = array<i32: 2>} : i64
        %100 = arith.trunci %99 {async_task_id = array<i32: 2>} : i64 to i32
        %101 = arith.andi %97, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %102 = arith.trunci %101 {async_task_id = array<i32: 2>} : i64 to i1
        %103 = arith.addi %arg24, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %104 = ttg.memdesc_index %arg14[%100] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %105 = ttg.memdesc_index %arg18[%100] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %106 = arith.extui %102 : i1 to i32
        ttng.async_tma_store_token_wait %67 , %68[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %105, %106 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %107 = ttng.async_tma_copy_local_to_global %45[%56, %95] %104 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %80 , %81[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %93 , %94[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %108 = ttg.memdesc_index %arg19[%100] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %107 , %108[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %109 = arith.divui %arg23, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %110 = arith.muli %109, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %111 = arith.subi %arg23, %110 {async_task_id = array<i32: 2>} : i64
        %112 = arith.trunci %111 {async_task_id = array<i32: 2>} : i64 to i32
        %113 = arith.andi %109, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %114 = arith.trunci %113 {async_task_id = array<i32: 2>} : i64 to i1
        %115 = ttg.memdesc_index %arg12[%112] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = ttg.memdesc_index %arg20[%112] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %117 = arith.extui %114 : i1 to i32
        ttng.wait_barrier %116, %117 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = ttg.local_load %115 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %119 = ttg.memdesc_index %arg21[%112] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %119, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = tt.unsplat %118 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked1>
        %121 = arith.shrui %120, %c63_i64_5 {async_task_id = array<i32: 2>} : i64
        %122 = arith.trunci %121 {async_task_id = array<i32: 2>} : i64 to i1
        %123 = arith.andi %120, %c2147483647_i64 {async_task_id = array<i32: 2>} : i64
        %124 = arith.trunci %123 {async_task_id = array<i32: 2>} : i64 to i32
        %125 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %122, %124, %125, %103 : i1, i32, i64, i64
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.async_tma_store_wait {async_task_id = array<i32: 2>, pendings = 0 : i32}
      ttg.warp_return
    }
    partition2(%arg4: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c14848_i64 = arith.constant 14848 : i64
      %c26368_i64 = arith.constant 26368 : i64
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c3_i64_1 = arith.constant {async_task_id = array<i32: 3>} 3 : i64
      %c0_i64_2 = arith.constant {async_task_id = array<i32: 3>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 3>} 2147483647 : i64
      %c63_i64_3 = arith.constant {async_task_id = array<i32: 3>} 63 : i64
      %c0_i32_4 = arith.constant {async_task_id = array<i32: 3>} 0 : i32
      %c32_i32 = arith.constant {async_task_id = array<i32: 3>} 32 : i32
      %c206_i32 = arith.constant {async_task_id = array<i32: 3>} 206 : i32
      %c464_i32 = arith.constant {async_task_id = array<i32: 3>} 464 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 3>} 64 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 3>} 256 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 3>} 128 : i32
      %true_5 = arith.constant {async_task_id = array<i32: 3>} true
      %c16_i32 = arith.constant {async_task_id = array<i32: 3>} 16 : i32
      %c1_i32_6 = arith.constant {async_task_id = array<i32: 3>} 1 : i32
      %c13184_i32 = arith.constant {async_task_id = array<i32: 3>} 13184 : i32
      %c4096_i32 = arith.constant {async_task_id = array<i32: 3>} 4096 : i32
      %c7424_i32 = arith.constant {async_task_id = array<i32: 3>} 7424 : i32
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 3>} 1 : i64
      %44 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %44, %arg15, [%c64_i32, %c128_i32], [%c13184_i32, %c4096_i32], [%c26368_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %45 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %45, %arg16, [%c64_i32, %c64_i32], [%c7424_i32, %c13184_i32], [%c14848_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %44 : !tt.ptr<i8>
      %46 = ttng.reinterpret_tensor_descriptor %44 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      ttng.tensormap_fenceproxy_acquire %45 : !tt.ptr<i8>
      %47 = ttng.reinterpret_tensor_descriptor %45 : !tt.ptr<i8> to !tt.tensordesc<64x256xbf16, #shared1>
      %48 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %49 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
      %50 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      %51 = ttg.memdesc_index %50[%c0_i32_4] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.init_barrier %51, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %52:4 = scf.while (%arg22 = %true_5, %arg23 = %48, %arg24 = %c0_i64_2, %arg25 = %c0_i64_2, %arg26 = %c0_i32_4) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg22) {async_task_id = array<i32: 3>} %arg23, %arg24, %arg25, %arg26 : i32, i64, i64, i32
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64, %arg25: i32):
        ttng.barrier_expect %51, 16, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %49, %51 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %53 = arith.divsi %arg22, %c464_i32 {async_task_id = array<i32: 3>} : i32
        %54 = arith.muli %53, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %55 = arith.subi %c32_i32, %54 {async_task_id = array<i32: 3>} : i32
        %56 = arith.minsi %55, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %57 = arith.remsi %arg22, %56 {async_task_id = array<i32: 3>} : i32
        %58 = arith.addi %54, %57 {async_task_id = array<i32: 3>} : i32
        %59 = arith.remsi %arg22, %c464_i32 {async_task_id = array<i32: 3>} : i32
        %60 = arith.divsi %59, %56 {async_task_id = array<i32: 3>} : i32
        %61 = arith.muli %58, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %62 = arith.muli %60, %c256_i32 {async_task_id = array<i32: 3>} : i32
        %63 = scf.for %arg26 = %c0_i32_4 to %c206_i32 step %c1_i32_6 iter_args(%arg27 = %arg24) -> (i64)  : i32 {
          %91 = arith.muli %arg26, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %92 = arith.divui %arg27, %c3_i64_1 {async_task_id = array<i32: 3>} : i64
          %93 = arith.muli %92, %c3_i64_1 {async_task_id = array<i32: 3>} : i64
          %94 = arith.subi %arg27, %93 {async_task_id = array<i32: 3>} : i64
          %95 = arith.trunci %94 {async_task_id = array<i32: 3>} : i64 to i32
          %96 = arith.andi %92, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          %97 = arith.trunci %96 {async_task_id = array<i32: 3>} : i64 to i1
          %98 = ttg.memdesc_index %arg7[%95] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %99 = arith.xori %97, %true_5 {async_task_id = array<i32: 3>} : i1
          %100 = arith.extui %99 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %98, %100 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %101 = ttg.memdesc_index %arg8[%95] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %101, 16384 {async_task_id = array<i32: 3>}, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %102 = ttg.memdesc_index %arg5[%95] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %46[%61, %91] %102, %101, %true_5 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %103 = ttg.memdesc_index %arg9[%95] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %103, %100 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %104 = ttg.memdesc_index %arg10[%95] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %104, 32768 {async_task_id = array<i32: 3>}, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %105 = ttg.memdesc_index %arg6[%95] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x256xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %47[%91, %62] %105, %104, %true_5 {async_task_id = array<i32: 3>} : !tt.tensordesc<64x256xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64x256xbf16, #shared1, #smem, mutable>
          %106 = arith.addi %arg27, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %106 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        ttng.wait_barrier %51, %arg25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %64 = ttng.clc_load_result %49 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %65 = ttng.clc_is_canceled %64 : i128 -> i1
        %66 = ttng.clc_get_program_id %64, x : i128 -> i32
        %67 = arith.extui %65 {async_task_id = array<i32: 3>} : i1 to i64
        %68 = arith.shli %67, %c63_i64_3 {async_task_id = array<i32: 3>} : i64
        %69 = arith.extui %66 {async_task_id = array<i32: 3>} : i32 to i64
        %70 = arith.ori %68, %69 {async_task_id = array<i32: 3>} : i64
        %71 = tt.splat %70 {async_task_id = array<i32: 3>} : i64 -> tensor<1xi64, #blocked1>
        %72 = arith.divui %arg23, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %73 = arith.muli %72, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %74 = arith.subi %arg23, %73 {async_task_id = array<i32: 3>} : i64
        %75 = arith.trunci %74 {async_task_id = array<i32: 3>} : i64 to i32
        %76 = ttg.memdesc_index %arg12[%75] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %77 = arith.andi %72, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %78 = arith.trunci %77 {async_task_id = array<i32: 3>} : i64 to i1
        %79 = ttg.memdesc_index %arg21[%75] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %80 = arith.xori %78, %true_5 : i1
        %81 = arith.extui %80 : i1 to i32
        ttng.wait_barrier %79, %81 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %71, %76 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %82 = ttg.memdesc_index %arg20[%75] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %82, 1 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %83 = ttg.local_load %76 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %84 = tt.unsplat %83 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1>
        %85 = arith.shrui %84, %c63_i64_3 {async_task_id = array<i32: 3>} : i64
        %86 = arith.trunci %85 {async_task_id = array<i32: 3>} : i64 to i1
        %87 = arith.andi %84, %c2147483647_i64 {async_task_id = array<i32: 3>} : i64
        %88 = arith.trunci %87 {async_task_id = array<i32: 3>} : i64 to i32
        %89 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %90 = arith.xori %arg25, %c1_i32_6 : i32
        scf.yield {async_task_id = array<i32: 3>} %86, %88, %89, %63, %90 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 3>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.inval_barrier %51 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.local_dealloc %50 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<3x64x256xbf16, #shared1, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<3x128x64xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %9 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %14 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %15 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %20 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %26 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %32 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %38 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %35 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %39 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
