// RUN: triton-opt %s --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=SINK
// RUN: env TRITON_DISABLE_SES_CLC_SINK=1 triton-opt %s --triton-nvidia-interleave-tmem | FileCheck %s --check-prefix=NOSINK

// Pre-InterleaveTMem IR of Inductor's persistent TMA Blackwell WS mm template (1-CTA 128x256x64, 4 epilogue subtiles,
// SEPARATE_EPILOGUE_STORE, CLC tile loop, no bias) with a 2-slot staging ring (buffer 0). With the sink, each subtile's load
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
    %0 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %2 = ttg.memdesc_index %0[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %2, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %3 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %4 = ttg.memdesc_index %3[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %4, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %5 = ttg.memdesc_index %3[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %6 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %7 = ttg.memdesc_index %6[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %7, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %8 = ttg.memdesc_index %6[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %8, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %9 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %10 = ttg.memdesc_index %9[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %10, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %11 = ttg.memdesc_index %9[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %12 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %13 = ttg.memdesc_index %12[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %14 = ttg.memdesc_index %12[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %14, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %15 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %16 = ttg.memdesc_index %15[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %16, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %15[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %19 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %20 = ttg.memdesc_index %18[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %20, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %19[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %18[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %19[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %25 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %26 = ttg.memdesc_index %24[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %26, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %25[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %24[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %25[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.memdesc_index %24[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %30, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %25[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.memdesc_index %24[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %32, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %25[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 2 : i32, buffer.id = 7 : i32} : () -> !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %34 = ttg.local_alloc {allocation.shareGroup = 0 : i32, buffer.copy = 2 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable>
    %35 = ttg.local_alloc {buffer.copy = 2 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable>
    %36 = ttg.local_alloc {buffer.copy = 2 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable>
    %37 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 6 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%result, %35, %36, %6, %9, %0, %3, %12, %37, %arg2, %34, %arg0, %arg1, %15, %18, %19, %24, %25) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"]}
    default {
      %38:2 = scf.while (%arg4 = %true, %arg5 = %c0_i64, %arg6 = %c0_i64) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg4) {async_task_id = array<i32: 0>} %arg5, %arg6 : i64, i64
      } do {
      ^bb0(%arg4: i64, %arg5: i64):
        %39 = arith.divui %arg4, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %40 = arith.muli %39, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %41 = arith.subi %arg4, %40 {async_task_id = array<i32: 0>} : i64
        %42 = arith.trunci %41 {async_task_id = array<i32: 0>} : i64 to i32
        %43 = arith.andi %39, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %44 = arith.trunci %43 {async_task_id = array<i32: 0>} : i64 to i1
        %45 = ttg.memdesc_index %result[%42] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
        %46 = ttg.memdesc_index %12[%42] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %47 = arith.extui %44 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %46, %47 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %48 = ttng.tmem_subslice %45 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %49 = ttng.tmem_subslice %48 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_0 = ttng.tmem_load %49 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %50 = ttng.tmem_subslice %48 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_1 = ttng.tmem_load %50 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %51 = ttng.tmem_subslice %45 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %52 = ttng.tmem_subslice %51 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_2 = ttng.tmem_load %52 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %53 = ttng.tmem_subslice %51 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_3 = ttng.tmem_load %53 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %54 = ttg.memdesc_index %15[%42] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %54, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %55 = arith.truncf %result_0 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %56 = arith.divui %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %57 = arith.muli %56, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %58 = arith.subi %arg5, %57 {async_task_id = array<i32: 0>} : i64
        %59 = arith.trunci %58 {async_task_id = array<i32: 0>} : i64 to i32
        %60 = ttg.memdesc_index %34[%59] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %61 = arith.andi %56, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %62 = arith.trunci %61 {async_task_id = array<i32: 0>} : i64 to i1
        %63 = ttg.memdesc_index %19[%59] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %64 = arith.xori %62, %true : i1
        %65 = arith.extui %64 : i1 to i32
        ttng.wait_barrier %63, %65 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %55, %60 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %66 = ttg.memdesc_index %18[%59] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %66, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %67 = arith.truncf %result_1 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %68 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %69 = arith.divui %68, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %70 = arith.muli %69, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %71 = arith.subi %68, %70 {async_task_id = array<i32: 0>} : i64
        %72 = arith.trunci %71 {async_task_id = array<i32: 0>} : i64 to i32
        %73 = ttg.memdesc_index %34[%72] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %74 = arith.andi %69, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %75 = arith.trunci %74 {async_task_id = array<i32: 0>} : i64 to i1
        %76 = ttg.memdesc_index %19[%72] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %77 = arith.xori %75, %true : i1
        %78 = arith.extui %77 : i1 to i32
        ttng.wait_barrier %76, %78 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %67, %73 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %79 = ttg.memdesc_index %18[%72] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %79, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %80 = arith.truncf %result_2 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %81 = arith.addi %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %82 = arith.divui %81, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %83 = arith.muli %82, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %84 = arith.subi %81, %83 {async_task_id = array<i32: 0>} : i64
        %85 = arith.trunci %84 {async_task_id = array<i32: 0>} : i64 to i32
        %86 = ttg.memdesc_index %34[%85] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %87 = arith.andi %82, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %88 = arith.trunci %87 {async_task_id = array<i32: 0>} : i64 to i1
        %89 = ttg.memdesc_index %19[%85] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %90 = arith.xori %88, %true : i1
        %91 = arith.extui %90 : i1 to i32
        ttng.wait_barrier %89, %91 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %80, %86 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %92 = ttg.memdesc_index %18[%85] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %92, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %93 = arith.truncf %result_3 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %94 = arith.addi %arg5, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %95 = arith.divui %94, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %96 = arith.muli %95, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %97 = arith.subi %94, %96 {async_task_id = array<i32: 0>} : i64
        %98 = arith.trunci %97 {async_task_id = array<i32: 0>} : i64 to i32
        %99 = ttg.memdesc_index %34[%98] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %100 = arith.andi %95, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %101 = arith.trunci %100 {async_task_id = array<i32: 0>} : i64 to i1
        %102 = ttg.memdesc_index %19[%98] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = arith.xori %101, %true : i1
        %104 = arith.extui %103 : i1 to i32
        ttng.wait_barrier %102, %104 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %93, %99 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %105 = ttg.memdesc_index %18[%98] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %105, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %106 = arith.addi %arg5, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %107 = arith.divui %arg4, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %108 = arith.muli %107, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %109 = arith.subi %arg4, %108 {async_task_id = array<i32: 0>} : i64
        %110 = arith.trunci %109 {async_task_id = array<i32: 0>} : i64 to i32
        %111 = arith.andi %107, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %112 = arith.trunci %111 {async_task_id = array<i32: 0>} : i64 to i1
        %113 = ttg.memdesc_index %37[%110] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %114 = ttg.memdesc_index %24[%110] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %115 = arith.extui %112 : i1 to i32
        ttng.wait_barrier %114, %115 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = ttg.local_load %113 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
        %117 = ttg.memdesc_index %25[%110] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %117, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = tt.unsplat %116 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked>
        %119 = arith.shrui %118, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %120 = arith.trunci %119 {async_task_id = array<i32: 0>} : i64 to i1
        %121 = arith.addi %arg4, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %120, %121, %106 : i1, i64, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg4: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c1_i64_1 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c2_i64_2 = arith.constant {async_task_id = array<i32: 1>} 2 : i64
      %c0_i64_3 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_4 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_5 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c206_i32 = arith.constant {async_task_id = array<i32: 1>} 206 : i32
      %true_6 = arith.constant {async_task_id = array<i32: 1>} true
      %c1_i32_7 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %38:2 = scf.while (%arg22 = %true_6, %arg23 = %c0_i64_3, %arg24 = %c0_i64_3) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 1>} %arg23, %arg24 : i64, i64
      } do {
      ^bb0(%arg22: i64, %arg23: i64):
        %39 = arith.divui %arg22, %c2_i64_2 {async_task_id = array<i32: 1>} : i64
        %40 = arith.muli %39, %c2_i64_2 {async_task_id = array<i32: 1>} : i64
        %41 = arith.subi %arg22, %40 {async_task_id = array<i32: 1>} : i64
        %42 = arith.trunci %41 {async_task_id = array<i32: 1>} : i64 to i32
        %43 = arith.andi %39, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        %44 = arith.trunci %43 {async_task_id = array<i32: 1>} : i64 to i1
        %45 = ttg.memdesc_index %arg17[%42] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %46 = arith.xori %44, %true_6 : i1
        %47 = arith.extui %46 : i1 to i32
        ttng.wait_barrier %45, %47 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %48:2 = scf.for %arg24 = %c0_i32_5 to %c206_i32 step %c1_i32_7 iter_args(%arg25 = %false, %arg26 = %arg23) -> (i1, i64)  : i32 {
          %65 = arith.divui %arg26, %c2_i64_2 {async_task_id = array<i32: 1>} : i64
          %66 = arith.muli %65, %c2_i64_2 {async_task_id = array<i32: 1>} : i64
          %67 = arith.subi %arg26, %66 {async_task_id = array<i32: 1>} : i64
          %68 = arith.trunci %67 {async_task_id = array<i32: 1>} : i64 to i32
          %69 = arith.andi %65, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          %70 = arith.trunci %69 {async_task_id = array<i32: 1>} : i64 to i1
          %71 = ttg.memdesc_index %arg4[%42] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
          %72 = ttg.memdesc_index %arg5[%68] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
          %73 = ttg.memdesc_index %arg6[%68] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x256xbf16, #shared1, #smem, mutable>
          %74 = ttg.memdesc_index %arg7[%68] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %75 = ttg.memdesc_index %arg8[%68] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %76 = arith.extui %70 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %75, %76, %true_6 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %77 = ttg.memdesc_index %arg9[%68] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %78 = ttg.memdesc_index %arg10[%68] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %78, %76, %true_6 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %72, %73, %71, %arg25, %true_6, %74[%true_6], %77[%true_6] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>} : !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x256xbf16, #shared1, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %79 = arith.addi %arg26, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_6, %79 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %49 = ttg.memdesc_index %arg11[%42] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %49 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %50 = arith.divui %arg22, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %51 = arith.muli %50, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %52 = arith.subi %arg22, %51 {async_task_id = array<i32: 1>} : i64
        %53 = arith.trunci %52 {async_task_id = array<i32: 1>} : i64 to i32
        %54 = arith.andi %50, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        %55 = arith.trunci %54 {async_task_id = array<i32: 1>} : i64 to i1
        %56 = ttg.memdesc_index %arg12[%53] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %57 = ttg.memdesc_index %arg20[%53] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %58 = arith.extui %55 : i1 to i32
        ttng.wait_barrier %57, %58 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %59 = ttg.local_load %56 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %60 = ttg.memdesc_index %arg21[%53] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %60, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %61 = tt.unsplat %59 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked1>
        %62 = arith.shrui %61, %c63_i64_4 {async_task_id = array<i32: 1>} : i64
        %63 = arith.trunci %62 {async_task_id = array<i32: 1>} : i64 to i1
        %64 = arith.addi %arg22, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %63, %64, %48#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg4: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c14848_i64 = arith.constant 14848 : i64
      %c1_i32_0 = arith.constant 1 : i32
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c3_i64_2 = arith.constant {async_task_id = array<i32: 2>} 3 : i64
      %c2_i64_3 = arith.constant {async_task_id = array<i32: 2>} 2 : i64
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
      %38 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %38, %arg13, [%c64_i32, %c128_i32], [%c7424_i32, %c4096_i32], [%c14848_i64], [%c1_i32_0, %c1_i32_0] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %38 : !tt.ptr<i8>
      %39 = ttng.reinterpret_tensor_descriptor %38 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      %40 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %41:3 = scf.while (%arg22 = %true_6, %arg23 = %40, %arg24 = %c0_i64_4, %arg25 = %c0_i64_4) : (i1, i32, i64, i64) -> (i32, i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 2>} %arg23, %arg24, %arg25 : i32, i64, i64
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64):
        %42 = arith.divsi %arg22, %c464_i32 {async_task_id = array<i32: 2>} : i32
        %43 = arith.muli %42, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %44 = arith.subi %c32_i32, %43 {async_task_id = array<i32: 2>} : i32
        %45 = arith.minsi %44, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %46 = arith.remsi %arg22, %45 {async_task_id = array<i32: 2>} : i32
        %47 = arith.addi %43, %46 {async_task_id = array<i32: 2>} : i32
        %48 = arith.remsi %arg22, %c464_i32 {async_task_id = array<i32: 2>} : i32
        %49 = arith.divsi %48, %45 {async_task_id = array<i32: 2>} : i32
        %50 = arith.muli %47, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %51 = arith.muli %49, %c256_i32 {async_task_id = array<i32: 2>} : i32
        %52 = arith.divui %arg24, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %53 = arith.muli %52, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %54 = arith.subi %arg24, %53 {async_task_id = array<i32: 2>} : i64
        %55 = arith.trunci %54 {async_task_id = array<i32: 2>} : i64 to i32
        %56 = arith.andi %52, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %57 = arith.trunci %56 {async_task_id = array<i32: 2>} : i64 to i1
        %58 = ttg.memdesc_index %arg14[%55] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %59 = ttg.memdesc_index %arg18[%55] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %60 = arith.extui %57 : i1 to i32
        ttng.wait_barrier %59, %60 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %61 = ttng.async_tma_copy_local_to_global %39[%50, %51] %58 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %62 = ttg.memdesc_index %arg19[%55] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %63 = arith.addi %51, %c64_i32 {async_task_id = array<i32: 2>} : i32
        %64 = arith.addi %arg24, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %65 = arith.divui %64, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %66 = arith.muli %65, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %67 = arith.subi %64, %66 {async_task_id = array<i32: 2>} : i64
        %68 = arith.trunci %67 {async_task_id = array<i32: 2>} : i64 to i32
        %69 = arith.andi %65, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %70 = arith.trunci %69 {async_task_id = array<i32: 2>} : i64 to i1
        %71 = ttg.memdesc_index %arg14[%68] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %72 = ttg.memdesc_index %arg18[%68] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %73 = arith.extui %70 : i1 to i32
        ttng.wait_barrier %72, %73 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %74 = ttng.async_tma_copy_local_to_global %39[%50, %63] %71 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %75 = ttg.memdesc_index %arg19[%68] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %76 = arith.addi %51, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %77 = arith.addi %arg24, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %78 = arith.divui %77, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %79 = arith.muli %78, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %80 = arith.subi %77, %79 {async_task_id = array<i32: 2>} : i64
        %81 = arith.trunci %80 {async_task_id = array<i32: 2>} : i64 to i32
        %82 = arith.andi %78, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %83 = arith.trunci %82 {async_task_id = array<i32: 2>} : i64 to i1
        %84 = ttg.memdesc_index %arg14[%81] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %85 = ttg.memdesc_index %arg18[%81] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %86 = arith.extui %83 : i1 to i32
        ttng.async_tma_store_token_wait %61 , %62[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %85, %86 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %87 = ttng.async_tma_copy_local_to_global %39[%50, %76] %84 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %88 = ttg.memdesc_index %arg19[%81] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %89 = arith.addi %51, %c192_i32 {async_task_id = array<i32: 2>} : i32
        %90 = arith.addi %arg24, %c3_i64_2 {async_task_id = array<i32: 2>} : i64
        %91 = arith.divui %90, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %92 = arith.muli %91, %c2_i64_3 {async_task_id = array<i32: 2>} : i64
        %93 = arith.subi %90, %92 {async_task_id = array<i32: 2>} : i64
        %94 = arith.trunci %93 {async_task_id = array<i32: 2>} : i64 to i32
        %95 = arith.andi %91, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %96 = arith.trunci %95 {async_task_id = array<i32: 2>} : i64 to i1
        %97 = arith.addi %arg24, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %98 = ttg.memdesc_index %arg14[%94] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %99 = ttg.memdesc_index %arg18[%94] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %100 = arith.extui %96 : i1 to i32
        ttng.async_tma_store_token_wait %74 , %75[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %99, %100 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %101 = ttng.async_tma_copy_local_to_global %39[%50, %89] %98 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %87 , %88[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %102 = ttg.memdesc_index %arg19[%94] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %101 , %102[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = arith.divui %arg23, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %104 = arith.muli %103, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %105 = arith.subi %arg23, %104 {async_task_id = array<i32: 2>} : i64
        %106 = arith.trunci %105 {async_task_id = array<i32: 2>} : i64 to i32
        %107 = arith.andi %103, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %108 = arith.trunci %107 {async_task_id = array<i32: 2>} : i64 to i1
        %109 = ttg.memdesc_index %arg12[%106] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %110 = ttg.memdesc_index %arg20[%106] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %111 = arith.extui %108 : i1 to i32
        ttng.wait_barrier %110, %111 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %112 = ttg.local_load %109 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %113 = ttg.memdesc_index %arg21[%106] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %113, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %114 = tt.unsplat %112 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked1>
        %115 = arith.shrui %114, %c63_i64_5 {async_task_id = array<i32: 2>} : i64
        %116 = arith.trunci %115 {async_task_id = array<i32: 2>} : i64 to i1
        %117 = arith.andi %114, %c2147483647_i64 {async_task_id = array<i32: 2>} : i64
        %118 = arith.trunci %117 {async_task_id = array<i32: 2>} : i64 to i32
        %119 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %116, %118, %119, %97 : i1, i32, i64, i64
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.async_tma_store_wait {async_task_id = array<i32: 2>, pendings = 0 : i32}
      ttg.warp_return
    }
    partition2(%arg4: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable>, %arg7: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c14848_i64 = arith.constant 14848 : i64
      %c26368_i64 = arith.constant 26368 : i64
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c2_i64_1 = arith.constant {async_task_id = array<i32: 3>} 2 : i64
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
      %38 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %38, %arg15, [%c64_i32, %c128_i32], [%c13184_i32, %c4096_i32], [%c26368_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %39 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %39, %arg16, [%c64_i32, %c128_i32], [%c7424_i32, %c13184_i32], [%c14848_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %38 : !tt.ptr<i8>
      %40 = ttng.reinterpret_tensor_descriptor %38 : !tt.ptr<i8> to !tt.tensordesc<128x128xbf16, #shared1>
      ttng.tensormap_fenceproxy_acquire %39 : !tt.ptr<i8>
      %41 = ttng.reinterpret_tensor_descriptor %39 : !tt.ptr<i8> to !tt.tensordesc<128x256xbf16, #shared1>
      %42 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %43 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
      %44 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      %45 = ttg.memdesc_index %44[%c0_i32_4] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.init_barrier %45, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %46:4 = scf.while (%arg22 = %true_5, %arg23 = %42, %arg24 = %c0_i64_2, %arg25 = %c0_i64_2, %arg26 = %c0_i32_4) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg22) {async_task_id = array<i32: 3>} %arg23, %arg24, %arg25, %arg26 : i32, i64, i64, i32
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64, %arg25: i32):
        ttng.barrier_expect %45, 16, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %43, %45 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %47 = arith.divsi %arg22, %c464_i32 {async_task_id = array<i32: 3>} : i32
        %48 = arith.muli %47, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %49 = arith.subi %c32_i32, %48 {async_task_id = array<i32: 3>} : i32
        %50 = arith.minsi %49, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %51 = arith.remsi %arg22, %50 {async_task_id = array<i32: 3>} : i32
        %52 = arith.addi %48, %51 {async_task_id = array<i32: 3>} : i32
        %53 = arith.remsi %arg22, %c464_i32 {async_task_id = array<i32: 3>} : i32
        %54 = arith.divsi %53, %50 {async_task_id = array<i32: 3>} : i32
        %55 = arith.muli %52, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %56 = arith.muli %54, %c256_i32 {async_task_id = array<i32: 3>} : i32
        %57 = scf.for %arg26 = %c0_i32_4 to %c206_i32 step %c1_i32_6 iter_args(%arg27 = %arg24) -> (i64)  : i32 {
          %85 = arith.muli %arg26, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %86 = arith.divui %arg27, %c2_i64_1 {async_task_id = array<i32: 3>} : i64
          %87 = arith.muli %86, %c2_i64_1 {async_task_id = array<i32: 3>} : i64
          %88 = arith.subi %arg27, %87 {async_task_id = array<i32: 3>} : i64
          %89 = arith.trunci %88 {async_task_id = array<i32: 3>} : i64 to i32
          %90 = arith.andi %86, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          %91 = arith.trunci %90 {async_task_id = array<i32: 3>} : i64 to i1
          %92 = ttg.memdesc_index %arg7[%89] {async_task_id = array<i32: 3>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %93 = arith.xori %91, %true_5 {async_task_id = array<i32: 3>} : i1
          %94 = arith.extui %93 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %92, %94 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %95 = ttg.memdesc_index %arg8[%89] {async_task_id = array<i32: 3>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %95, 32768 {async_task_id = array<i32: 3>}, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %96 = ttg.memdesc_index %arg5[%89] {async_task_id = array<i32: 3>} : !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %40[%55, %85] %96, %95, %true_5 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x128xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared1, #smem, mutable>
          %97 = ttg.memdesc_index %arg9[%89] {async_task_id = array<i32: 3>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %97, %94 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %98 = ttg.memdesc_index %arg10[%89] {async_task_id = array<i32: 3>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %98, 65536 {async_task_id = array<i32: 3>}, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %99 = ttg.memdesc_index %arg6[%89] {async_task_id = array<i32: 3>} : !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x256xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %41[%85, %56] %99, %98, %true_5 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x256xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x256xbf16, #shared1, #smem, mutable>
          %100 = arith.addi %arg27, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %100 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        ttng.wait_barrier %45, %arg25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %58 = ttng.clc_load_result %43 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %59 = ttng.clc_is_canceled %58 : i128 -> i1
        %60 = ttng.clc_get_program_id %58, x : i128 -> i32
        %61 = arith.extui %59 {async_task_id = array<i32: 3>} : i1 to i64
        %62 = arith.shli %61, %c63_i64_3 {async_task_id = array<i32: 3>} : i64
        %63 = arith.extui %60 {async_task_id = array<i32: 3>} : i32 to i64
        %64 = arith.ori %62, %63 {async_task_id = array<i32: 3>} : i64
        %65 = tt.splat %64 {async_task_id = array<i32: 3>} : i64 -> tensor<1xi64, #blocked1>
        %66 = arith.divui %arg23, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %67 = arith.muli %66, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %68 = arith.subi %arg23, %67 {async_task_id = array<i32: 3>} : i64
        %69 = arith.trunci %68 {async_task_id = array<i32: 3>} : i64 to i32
        %70 = ttg.memdesc_index %arg12[%69] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %71 = arith.andi %66, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %72 = arith.trunci %71 {async_task_id = array<i32: 3>} : i64 to i1
        %73 = ttg.memdesc_index %arg21[%69] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %74 = arith.xori %72, %true_5 : i1
        %75 = arith.extui %74 : i1 to i32
        ttng.wait_barrier %73, %75 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %65, %70 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %76 = ttg.memdesc_index %arg20[%69] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %76, 1 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %77 = ttg.local_load %70 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %78 = tt.unsplat %77 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1>
        %79 = arith.shrui %78, %c63_i64_3 {async_task_id = array<i32: 3>} : i64
        %80 = arith.trunci %79 {async_task_id = array<i32: 3>} : i64 to i1
        %81 = arith.andi %78, %c2147483647_i64 {async_task_id = array<i32: 3>} : i64
        %82 = arith.trunci %81 {async_task_id = array<i32: 3>} : i64 to i32
        %83 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %84 = arith.xori %arg25, %c1_i32_6 : i32
        scf.yield {async_task_id = array<i32: 3>} %80, %82, %83, %57, %84 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 3>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.inval_barrier %45 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.local_dealloc %44 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<2x128x128xbf16, #shared1, #smem, mutable>, !ttg.memdesc<2x128x256xbf16, #shared1, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<2x128x64xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %8 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %14 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %16 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %20 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %26 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %30 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %32 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
