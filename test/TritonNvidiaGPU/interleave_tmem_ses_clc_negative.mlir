// RUN: triton-opt %s -split-input-file --triton-nvidia-interleave-tmem -o %t.on.mlir
// RUN: env TRITON_DISABLE_SES_CLC_SINK=1 triton-opt %s -split-input-file --triton-nvidia-interleave-tmem -o %t.off.mlir
// RUN: diff %t.on.mlir %t.off.mlir

// Pre-InterleaveTMem IR of Inductor's persistent TMA Blackwell WS mm/addmm template under a CLC tile loop, in cases where the
// SES staging sink (interleave_tmem_ses_clc.mlir) must not fire: the output is the same with the sink disabled.

// addmm without SEPARATE_EPILOGUE_STORE (2-CTA 128x256x64, 4 subtiles): the epilogue TMA-stores its own staging buffer.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [2, 2], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [2, 2], order = [1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 1}>
#shared3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1, twoCTAs = true>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
#tmem2 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = true} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c6144_i64 = arith.constant 6144 : i64
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
    %c2_i64 = arith.constant {async_task_id = array<i32: 0>} 2 : i64
    %c0_i64 = arith.constant {async_task_id = array<i32: 0>} 0 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
    %c3072_i32 = arith.constant {async_task_id = array<i32: 0>} 3072 : i32
    %c25344_i32 = arith.constant {async_task_id = array<i32: 0>} 25344 : i32
    %c8_i32 = arith.constant {async_task_id = array<i32: 0>} 8 : i32
    %true = arith.constant {async_task_id = array<i32: 0>} true
    %c128_i32 = arith.constant {async_task_id = array<i32: 0>} 128 : i32
    %c256_i32 = arith.constant {async_task_id = array<i32: 0>} 256 : i32
    %c64_i32 = arith.constant {async_task_id = array<i32: 0>} 64 : i32
    %c96_i32 = arith.constant {async_task_id = array<i32: 0>} 96 : i32
    %c198_i32 = arith.constant {async_task_id = array<i32: 0>} 198 : i32
    %c192_i32 = arith.constant {async_task_id = array<i32: 0>} 192 : i32
    %c63_i64 = arith.constant {async_task_id = array<i32: 0>} 63 : i64
    %c2147483647_i64 = arith.constant {async_task_id = array<i32: 0>} 2147483647 : i64
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %2 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %3 = ttg.memdesc_index %2[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %4 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %5 = ttg.memdesc_index %4[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %6 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %7 = ttg.memdesc_index %6[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %7, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %8 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %9 = ttg.memdesc_index %8[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %9, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %10 = ttg.memdesc_index %8[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %10, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %11 = ttg.memdesc_index %8[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %12 = ttg.memdesc_index %8[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %12, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %13 = ttg.memdesc_index %8[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %14 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %15 = ttg.memdesc_index %14[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %15, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %16 = ttg.memdesc_index %14[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %16, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %14[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %14[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.memdesc_index %14[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %20 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %20[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %20[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %20[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %20[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %20[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %25, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %26 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %26[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %26[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %26[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.memdesc_index %26[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %30, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %26[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %32[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %34 = ttg.memdesc_index %32[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %34, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %35 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %36 = ttg.memdesc_index %35[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %36, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %35[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %39 = ttg.memdesc_index %38[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %39, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %40 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %41 = ttg.memdesc_index %40[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %41, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %42 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %43 = ttg.memdesc_index %42[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %43, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %44 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %45 = ttg.memdesc_index %44[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %45, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %46 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %47 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %48 = ttg.memdesc_index %46[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %48, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %49 = ttg.memdesc_index %47[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %49, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %50 = ttg.memdesc_index %46[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %50, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %51 = ttg.memdesc_index %47[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %51, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %52 = ttg.memdesc_index %46[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %52, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %53 = ttg.memdesc_index %47[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %53, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %54 = ttg.memdesc_index %46[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %54, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %55 = ttg.memdesc_index %47[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %55, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 2 : i32, buffer.id = 11 : i32} : () -> !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %56 = ttg.local_alloc {buffer.copy = 5 : i32, buffer.id = 0 : i32} : () -> !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>
    %57 = ttg.local_alloc {buffer.copy = 5 : i32, buffer.id = 1 : i32} : () -> !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>
    %58 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 2 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %59 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 3 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %60 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %61 = ttg.local_alloc {buffer.copy = 1 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>
    %62 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 6 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %63 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
    %64 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %65 = ttg.memdesc_index %64[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %65, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %66 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %67 = ttg.memdesc_index %66[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %67, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %68 = ttg.local_alloc : () -> !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    %69 = ttg.memdesc_index %68[%c0_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %69, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %70 = ttg.memdesc_index %68[%c1_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %70, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %71 = ttg.memdesc_index %68[%c2_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %71, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %72 = ttg.memdesc_index %68[%c3_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %72, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %73 = ttg.memdesc_index %68[%c4_i32] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %73, 2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%57, %14, %result, %56, %20, %26, %8, %32, %62, %arg0, %arg1, %arg2, %6, %58, %4, %59, %2, %60, %0, %61, %35, %38, %40, %42, %44, %46, %47, %63, %65, %67, %68) attributes {requestedRegisters = array<i32: 24, 24>, ttg.partition.types = ["epilogue", "gemm", "load"]}
    default {
      %74 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %74, %arg3, [%c64_i32, %c128_i32], [%c3072_i32, %c25344_i32], [%c6144_i64], [%c1_i32, %c1_i32] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %74 : !tt.ptr<i8>
      %75 = ttng.reinterpret_tensor_descriptor %74 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      %76 = tt.get_program_id x {async_task_id = array<i32: 0>} : i32
      %77:2 = scf.while (%arg5 = %true, %arg6 = %76, %arg7 = %c0_i64) : (i1, i32, i64) -> (i32, i64) {
        scf.condition(%arg5) {async_task_id = array<i32: 0>} %arg6, %arg7 : i32, i64
      } do {
      ^bb0(%arg5: i32, %arg6: i64):
        %78 = arith.divsi %arg5, %c96_i32 {async_task_id = array<i32: 0>} : i32
        %79 = arith.muli %78, %c8_i32 {async_task_id = array<i32: 0>} : i32
        %80 = arith.subi %c198_i32, %79 {async_task_id = array<i32: 0>} : i32
        %81 = arith.minsi %80, %c8_i32 {async_task_id = array<i32: 0>} : i32
        %82 = arith.remsi %arg5, %81 {async_task_id = array<i32: 0>} : i32
        %83 = arith.addi %79, %82 {async_task_id = array<i32: 0>} : i32
        %84 = arith.remsi %arg5, %c96_i32 {async_task_id = array<i32: 0>} : i32
        %85 = arith.divsi %84, %81 {async_task_id = array<i32: 0>} : i32
        %86 = arith.muli %83, %c128_i32 {async_task_id = array<i32: 0>} : i32
        %87 = arith.muli %85, %c256_i32 {async_task_id = array<i32: 0>} : i32
        %88 = arith.divui %arg6, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %89 = arith.muli %88, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %90 = arith.subi %arg6, %89 {async_task_id = array<i32: 0>} : i64
        %91 = arith.trunci %90 {async_task_id = array<i32: 0>} : i64 to i32
        %92 = arith.andi %88, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %93 = arith.trunci %92 {async_task_id = array<i32: 0>} : i64 to i1
        %94 = ttg.memdesc_index %result[%91] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
        %95 = ttg.memdesc_index %32[%91] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %96 = arith.extui %93 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %95, %96 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 11>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %97 = ttng.tmem_subslice %94 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %98 = ttng.tmem_subslice %97 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_0 = ttng.tmem_load %98 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %99 = ttng.tmem_subslice %97 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_1 = ttng.tmem_load %99 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %100 = ttng.tmem_subslice %94 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %101 = ttng.tmem_subslice %100 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_2 = ttng.tmem_load %101 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %102 = ttng.tmem_subslice %100 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %result_3 = ttng.tmem_load %102 : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x64xf32, #linear>
        %103 = ttg.memdesc_index %35[%91] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %103, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 1 : i32, guardedBufferIds = array<i32: 11>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %104 = arith.andi %arg6, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %105 = arith.trunci %104 {async_task_id = array<i32: 0>} : i64 to i1
        %106 = ttg.memdesc_index %58[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %107 = ttg.memdesc_index %6[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %108 = arith.extui %105 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %107, %108, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, direction = "forward", dstTask = 2 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %109 = ttg.local_load %106 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %110 = ttg.memdesc_index %38[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %110, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %111 = tt.expand_dims %109 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %112 = tt.trans %111 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %113 = arith.extf %112 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %114 = ttg.convert_layout %113 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %115 = tt.broadcast %114 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %116 = arith.addf %result_0, %115 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %117 = arith.truncf %116 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        %118 = ttg.local_alloc {allocation.shareGroup = 0 : i32, async_task_id = array<i32: 0>, buffer.copy = 1 : i32, buffer.id = 7 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable>
        %119 = ttg.memdesc_index %118[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        ttg.local_store %117, %119 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %120 = ttng.async_tma_copy_local_to_global %75[%86, %87] %119 {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %121 = arith.addi %87, %c64_i32 {async_task_id = array<i32: 0>} : i32
        %122 = ttg.memdesc_index %59[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %123 = ttg.memdesc_index %4[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %123, %108, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, direction = "forward", dstTask = 2 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %124 = ttg.local_load %122 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %125 = ttg.memdesc_index %40[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %125, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %126 = tt.expand_dims %124 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %127 = tt.trans %126 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %128 = arith.extf %127 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %129 = ttg.convert_layout %128 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %130 = tt.broadcast %129 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %131 = arith.addf %result_1, %130 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %132 = arith.truncf %131 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        ttng.async_tma_store_token_wait %120   {async_task_id = array<i32: 0>, can_rotate_by_buffer_count = 1 : i32, planned_pending_count = 0 : i32} : !ttg.async.token
        ttg.local_store %132, %119 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %133 = ttng.async_tma_copy_local_to_global %75[%86, %121] %119 {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %134 = arith.addi %87, %c128_i32 {async_task_id = array<i32: 0>} : i32
        %135 = ttg.memdesc_index %60[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %136 = ttg.memdesc_index %2[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %136, %108, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, direction = "forward", dstTask = 2 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %137 = ttg.local_load %135 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %138 = ttg.memdesc_index %42[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %138, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %139 = tt.expand_dims %137 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %140 = tt.trans %139 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %141 = arith.extf %140 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %142 = ttg.convert_layout %141 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %143 = tt.broadcast %142 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %144 = arith.addf %result_2, %143 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %145 = arith.truncf %144 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        ttng.async_tma_store_token_wait %133   {async_task_id = array<i32: 0>, can_rotate_by_buffer_count = 1 : i32, planned_pending_count = 0 : i32} : !ttg.async.token
        ttg.local_store %145, %119 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %146 = ttng.async_tma_copy_local_to_global %75[%86, %134] %119 {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %147 = arith.addi %87, %c192_i32 {async_task_id = array<i32: 0>} : i32
        %148 = ttg.memdesc_index %61[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %149 = ttg.memdesc_index %0[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %149, %108, %true {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, direction = "forward", dstTask = 2 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %150 = ttg.local_load %148 {async_task_id = array<i32: 0>} : !ttg.memdesc<64xbf16, #shared2, #smem, mutable> -> tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>>
        %151 = ttg.memdesc_index %44[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %151, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}, ttng.fence_generic_reads} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %152 = tt.expand_dims %150 {async_task_id = array<i32: 0>, axis = 1 : i32} : tensor<64xbf16, #ttg.slice<{dim = 1, parent = #blocked}>> -> tensor<64x1xbf16, #blocked>
        %153 = tt.trans %152 {async_task_id = array<i32: 0>, order = array<i32: 1, 0>} : tensor<64x1xbf16, #blocked> -> tensor<1x64xbf16, #blocked1>
        %154 = arith.extf %153 {async_task_id = array<i32: 0>} : tensor<1x64xbf16, #blocked1> to tensor<1x64xf32, #blocked1>
        %155 = ttg.convert_layout %154 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #blocked1> -> tensor<1x64xf32, #linear>
        %156 = tt.broadcast %155 {async_task_id = array<i32: 0>} : tensor<1x64xf32, #linear> -> tensor<128x64xf32, #linear>
        %157 = arith.addf %result_3, %156 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear>
        %158 = arith.truncf %157 {async_task_id = array<i32: 0>} : tensor<128x64xf32, #linear> to tensor<128x64xbf16, #linear>
        ttng.async_tma_store_token_wait %146   {async_task_id = array<i32: 0>, can_rotate_by_buffer_count = 1 : i32, planned_pending_count = 0 : i32} : !ttg.async.token
        ttg.local_store %158, %119 {async_task_id = array<i32: 0>} : tensor<128x64xbf16, #linear> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
        %159 = ttng.async_tma_copy_local_to_global %75[%86, %147] %119 {async_task_id = array<i32: 0>} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %159   {async_task_id = array<i32: 0>, can_rotate_by_buffer_count = 1 : i32, planned_pending_count = 0 : i32} : !ttg.async.token
        %160 = arith.divui %arg6, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %161 = arith.muli %160, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %162 = arith.subi %arg6, %161 {async_task_id = array<i32: 0>} : i64
        %163 = arith.trunci %162 {async_task_id = array<i32: 0>} : i64 to i32
        %164 = arith.andi %160, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %165 = arith.trunci %164 {async_task_id = array<i32: 0>} : i64 to i1
        %166 = ttg.memdesc_index %62[%163] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %167 = ttg.memdesc_index %46[%163] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %168 = arith.extui %165 : i1 to i32
        ttng.wait_barrier %167, %168 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %169 = ttg.local_load %166 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked2>
        %170 = ttg.memdesc_index %47[%163] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %170, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %171 = tt.unsplat %169 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked2>
        %172 = arith.shrui %171, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %173 = arith.trunci %172 {async_task_id = array<i32: 0>} : i64 to i1
        %174 = arith.andi %171, %c2147483647_i64 {async_task_id = array<i32: 0>} : i64
        %175 = arith.trunci %174 {async_task_id = array<i32: 0>} : i64 to i32
        %176 = arith.addi %arg6, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %173, %175, %176 : i1, i32, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg5: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg7: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg8: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg9: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg19: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg21: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg22: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg25: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg27: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<2xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c-2_i32 = arith.constant -2 : i32
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c2_i32_1 = arith.constant {async_task_id = array<i32: 1>} 2 : i32
      %c5_i64 = arith.constant {async_task_id = array<i32: 1>} 5 : i64
      %c1_i64_2 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c2_i64_3 = arith.constant {async_task_id = array<i32: 1>} 2 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_6 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c12_i32 = arith.constant {async_task_id = array<i32: 1>} 12 : i32
      %true_7 = arith.constant {async_task_id = array<i32: 1>} true
      %c1_i32_8 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %74:2 = scf.while (%arg36 = %true_7, %arg37 = %c0_i64_4, %arg38 = %c0_i64_4) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg36) {async_task_id = array<i32: 1>} %arg37, %arg38 : i64, i64
      } do {
      ^bb0(%arg36: i64, %arg37: i64):
        %75 = arith.divui %arg36, %c2_i64_3 {async_task_id = array<i32: 1>} : i64
        %76 = arith.muli %75, %c2_i64_3 {async_task_id = array<i32: 1>} : i64
        %77 = arith.subi %arg36, %76 {async_task_id = array<i32: 1>} : i64
        %78 = arith.trunci %77 {async_task_id = array<i32: 1>} : i64 to i32
        %79 = arith.andi %75, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        %80 = arith.trunci %79 {async_task_id = array<i32: 1>} : i64 to i1
        %81 = ttg.memdesc_index %arg25[%78] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %82 = arith.xori %80, %true_7 : i1
        %83 = arith.extui %82 : i1 to i32
        ttng.wait_barrier %81, %83 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 11>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %84 = arith.remui %arg36, %c5_i64 : i64
        %85 = arith.divui %arg36, %c5_i64 : i64
        %86 = arith.andi %85, %c1_i64_2 : i64
        %87 = arith.trunci %84 : i64 to i32
        %88 = arith.trunci %86 : i64 to i32
        %89 = ttg.memdesc_index %arg35[%87] : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %90 = nvg.cluster_id
        %91 = arith.andi %90, %c-2_i32 : i32
        %92 = ttng.map_to_remote_buffer %89, %91 : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        ttng.arrive_barrier %92, 1 : !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        %93 = arith.remui %90, %c2_i32_1 : i32
        %94 = arith.cmpi eq, %93, %c0_i32_6 : i32
        ttng.wait_barrier %89, %88, %94 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %95:2 = scf.for %arg38 = %c0_i32_6 to %c12_i32 step %c1_i32_8 iter_args(%arg39 = %false, %arg40 = %arg37) -> (i1, i64)  : i32 {
          %112 = arith.divui %arg40, %c5_i64 {async_task_id = array<i32: 1>} : i64
          %113 = arith.muli %112, %c5_i64 {async_task_id = array<i32: 1>} : i64
          %114 = arith.subi %arg40, %113 {async_task_id = array<i32: 1>} : i64
          %115 = arith.trunci %114 {async_task_id = array<i32: 1>} : i64 to i32
          %116 = arith.andi %112, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
          %117 = arith.trunci %116 {async_task_id = array<i32: 1>} : i64 to i1
          %118 = ttg.memdesc_index %arg5[%115] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %119 = ttg.memdesc_index %arg6[%115] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %120 = arith.extui %117 {async_task_id = array<i32: 1>} : i1 to i32
          %121 = nvg.cluster_id {async_task_id = array<i32: 1>}
          %122 = arith.remui %121, %c2_i32_1 {async_task_id = array<i32: 1>} : i32
          %123 = arith.cmpi eq, %122, %c0_i32_6 {async_task_id = array<i32: 1>} : i32
          ttng.wait_barrier %119, %120, %123 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2>, direction = "forward", dstTask = 2 : i32, guardedBufferIds = array<i32: 1>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %124 = ttg.memdesc_trans %118 {async_task_id = array<i32: 1>, order = array<i32: 1, 0>} : !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<64x128xbf16, #shared3, #smem, mutable>
          %125 = ttg.memdesc_index %arg7[%78] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
          %126 = ttg.memdesc_index %arg8[%115] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %127 = ttg.memdesc_index %arg9[%115] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %128 = ttg.memdesc_index %arg10[%115] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %128, %120, %123 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2>, direction = "forward", dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %129 = ttg.memdesc_index %arg11[%115] {async_task_id = array<i32: 1>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %126, %124, %125, %arg39, %true_7, %127[%true_7], %129[%true_7] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>, two_ctas} : !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<64x128xbf16, #shared3, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %130 = arith.addi %arg40, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_7, %130 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %96 = ttg.memdesc_index %arg12[%78] {async_task_id = array<i32: 1>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %96 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %97 = arith.divui %arg36, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %98 = arith.muli %97, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %99 = arith.subi %arg36, %98 {async_task_id = array<i32: 1>} : i64
        %100 = arith.trunci %99 {async_task_id = array<i32: 1>} : i64 to i32
        %101 = arith.andi %97, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        %102 = arith.trunci %101 {async_task_id = array<i32: 1>} : i64 to i1
        %103 = ttg.memdesc_index %arg13[%100] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %104 = ttg.memdesc_index %arg30[%100] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = arith.extui %102 : i1 to i32
        ttng.wait_barrier %104, %105 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %106 = ttg.local_load %103 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked3>
        %107 = ttg.memdesc_index %arg31[%100] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %107, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2>, dstTask = 2 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %108 = tt.unsplat %106 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked3>
        %109 = arith.shrui %108, %c63_i64_5 {async_task_id = array<i32: 1>} : i64
        %110 = arith.trunci %109 {async_task_id = array<i32: 1>} : i64 to i1
        %111 = arith.addi %arg36, %c1_i64_2 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %110, %111, %95#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg5: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg6: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg7: !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg8: !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, %arg9: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg14: !tt.ptr<bf16>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg19: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg21: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg22: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, %arg25: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg27: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<2xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c1536_i64 = arith.constant 1536 : i64
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c-2_i32 = arith.constant {async_task_id = array<i32: 2>} -2 : i32
      %c5_i64 = arith.constant {async_task_id = array<i32: 2>} 5 : i64
      %c0_i64_1 = arith.constant {async_task_id = array<i32: 2>} 0 : i64
      %c2147483647_i64_2 = arith.constant {async_task_id = array<i32: 2>} 2147483647 : i64
      %c63_i64_3 = arith.constant {async_task_id = array<i32: 2>} 63 : i64
      %c192_i32_4 = arith.constant {async_task_id = array<i32: 2>} 192 : i32
      %c0_i32_5 = arith.constant {async_task_id = array<i32: 2>} 0 : i32
      %c198_i32_6 = arith.constant {async_task_id = array<i32: 2>} 198 : i32
      %c12_i32 = arith.constant {async_task_id = array<i32: 2>} 12 : i32
      %c96_i32_7 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
      %c64_i32_8 = arith.constant {async_task_id = array<i32: 2>} 64 : i32
      %c256_i32_9 = arith.constant {async_task_id = array<i32: 2>} 256 : i32
      %c128_i32_10 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %true_11 = arith.constant {async_task_id = array<i32: 2>} true
      %c8_i32_12 = arith.constant {async_task_id = array<i32: 2>} 8 : i32
      %c1_i32_13 = arith.constant {async_task_id = array<i32: 2>} 1 : i32
      %c768_i32 = arith.constant {async_task_id = array<i32: 2>} 768 : i32
      %c25344_i32_14 = arith.constant {async_task_id = array<i32: 2>} 25344 : i32
      %c3072_i32_15 = arith.constant {async_task_id = array<i32: 2>} 3072 : i32
      %c1_i64_16 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %c2_i32_17 = arith.constant {async_task_id = array<i32: 2>} 2 : i32
      %74 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %74, %arg14, [%c64_i32_8], [%c3072_i32_15], [], [%c1_i32_13] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 0 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32) -> ()
      %75 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %75, %arg15, [%c64_i32_8, %c128_i32_10], [%c768_i32, %c25344_i32_14], [%c1536_i64], [%c1_i32_13, %c1_i32_13] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %76 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %76, %arg16, [%c64_i32_8, %c128_i32_10], [%c768_i32, %c3072_i32_15], [%c1536_i64], [%c1_i32_13, %c1_i32_13] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %74 : !tt.ptr<i8>
      %77 = ttng.reinterpret_tensor_descriptor %74 : !tt.ptr<i8> to !tt.tensordesc<64xbf16, #shared2>
      ttng.tensormap_fenceproxy_acquire %75 : !tt.ptr<i8>
      %78 = ttng.reinterpret_tensor_descriptor %75 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      ttng.tensormap_fenceproxy_acquire %76 : !tt.ptr<i8>
      %79 = ttng.reinterpret_tensor_descriptor %76 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared1>
      %80 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %81 = nvg.cluster_id {async_task_id = array<i32: 2>}
      %82 = arith.remsi %81, %c2_i32_17 {async_task_id = array<i32: 2>} : i32
      %83 = arith.muli %82, %c128_i32_10 {async_task_id = array<i32: 2>} : i32
      %84:4 = scf.while (%arg36 = %true_11, %arg37 = %80, %arg38 = %c0_i64_1, %arg39 = %c0_i64_1, %arg40 = %c0_i32_5) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg36) {async_task_id = array<i32: 2>} %arg37, %arg38, %arg39, %arg40 : i32, i64, i64, i32
      } do {
      ^bb0(%arg36: i32, %arg37: i64, %arg38: i64, %arg39: i32):
        %85 = nvg.cluster_id
        %86 = arith.cmpi eq, %85, %c0_i32_5 : i32
        %87 = arith.xori %arg39, %c1_i32_13 : i32
        ttng.wait_barrier %arg34, %87, %86 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %arg33, 16, %true_11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %arg32, %arg33 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %88 = arith.divsi %arg36, %c96_i32_7 {async_task_id = array<i32: 2>} : i32
        %89 = arith.muli %88, %c8_i32_12 {async_task_id = array<i32: 2>} : i32
        %90 = arith.subi %c198_i32_6, %89 {async_task_id = array<i32: 2>} : i32
        %91 = arith.minsi %90, %c8_i32_12 {async_task_id = array<i32: 2>} : i32
        %92 = arith.remsi %arg36, %91 {async_task_id = array<i32: 2>} : i32
        %93 = arith.addi %89, %92 {async_task_id = array<i32: 2>} : i32
        %94 = arith.remsi %arg36, %c96_i32_7 {async_task_id = array<i32: 2>} : i32
        %95 = arith.divsi %94, %91 {async_task_id = array<i32: 2>} : i32
        %96 = arith.muli %93, %c128_i32_10 {async_task_id = array<i32: 2>} : i32
        %97 = arith.muli %95, %c256_i32_9 {async_task_id = array<i32: 2>} : i32
        %98 = arith.addi %97, %83 {async_task_id = array<i32: 2>} : i32
        %99 = scf.for %arg40 = %c0_i32_5 to %c12_i32 step %c1_i32_13 iter_args(%arg41 = %arg38) -> (i64)  : i32 {
          %146 = arith.muli %arg40, %c64_i32_8 {async_task_id = array<i32: 2>} : i32
          %147 = arith.divui %arg41, %c5_i64 {async_task_id = array<i32: 2>} : i64
          %148 = arith.muli %147, %c5_i64 {async_task_id = array<i32: 2>} : i64
          %149 = arith.subi %arg41, %148 {async_task_id = array<i32: 2>} : i64
          %150 = arith.trunci %149 {async_task_id = array<i32: 2>} : i64 to i32
          %151 = arith.andi %147, %c1_i64_16 {async_task_id = array<i32: 2>} : i64
          %152 = arith.trunci %151 {async_task_id = array<i32: 2>} : i64 to i1
          %153 = ttg.memdesc_index %arg9[%150] {async_task_id = array<i32: 2>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %154 = arith.xori %152, %true_11 {async_task_id = array<i32: 2>} : i1
          %155 = arith.extui %154 {async_task_id = array<i32: 2>} : i1 to i32
          ttng.wait_barrier %153, %155 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %156 = ttg.memdesc_index %arg10[%150] {async_task_id = array<i32: 2>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %157 = arith.andi %81, %c-2_i32 {async_task_id = array<i32: 2>} : i32
          %158 = ttng.map_to_remote_buffer %156, %157 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
          %159 = arith.remui %81, %c2_i32_17 {async_task_id = array<i32: 2>} : i32
          %160 = arith.cmpi eq, %159, %c0_i32_5 {async_task_id = array<i32: 2>} : i32
          ttng.barrier_expect %156, 32768 {async_task_id = array<i32: 2>}, %160 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %161 = ttg.memdesc_index %arg8[%150] {async_task_id = array<i32: 2>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %78[%96, %146] %161, %158, %true_11 {async_task_id = array<i32: 2>, two_cta = true} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %162 = ttg.memdesc_index %arg11[%150] {async_task_id = array<i32: 2>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %162, %155 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 1>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %163 = ttg.memdesc_index %arg6[%150] {async_task_id = array<i32: 2>} : !ttg.memdesc<5x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %164 = ttng.map_to_remote_buffer %163, %157 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
          ttng.barrier_expect %163, 32768 {async_task_id = array<i32: 2>}, %160 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %165 = ttg.memdesc_index %arg5[%150] {async_task_id = array<i32: 2>} : !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          ttng.async_tma_copy_global_to_local %79[%98, %146] %165, %164, %true_11 {async_task_id = array<i32: 2>, two_cta = true} : !tt.tensordesc<128x64xbf16, #shared1>, !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable> -> !ttg.memdesc<128x64xbf16, #shared1, #smem, mutable>
          %166 = arith.addi %arg41, %c1_i64_16 {async_task_id = array<i32: 2>} : i64
          scf.yield {async_task_id = array<i32: 2>} %166 : i64
        } {async_task_id = array<i32: 2>, tt.warp_specialize}
        %100 = arith.andi %arg37, %c1_i64_16 {async_task_id = array<i32: 2>} : i64
        %101 = arith.trunci %100 {async_task_id = array<i32: 2>} : i64 to i1
        %102 = ttg.memdesc_index %arg26[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = arith.xori %101, %true_11 : i1
        %104 = arith.extui %103 : i1 to i32
        ttng.wait_barrier %102, %104 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, dstTask = 0 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = ttg.memdesc_index %arg17[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %105, 128 {async_task_id = array<i32: 2>}, %true_11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %106 = ttg.memdesc_index %arg18[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %77[%97] %106, %105, %true_11 {async_task_id = array<i32: 2>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %107 = arith.addi %97, %c64_i32_8 {async_task_id = array<i32: 2>} : i32
        %108 = ttg.memdesc_index %arg27[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %108, %104 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, dstTask = 0 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %109 = ttg.memdesc_index %arg19[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %109, 128 {async_task_id = array<i32: 2>}, %true_11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %110 = ttg.memdesc_index %arg20[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %77[%107] %110, %109, %true_11 {async_task_id = array<i32: 2>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %111 = arith.addi %97, %c128_i32_10 {async_task_id = array<i32: 2>} : i32
        %112 = ttg.memdesc_index %arg28[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %112, %104 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, dstTask = 0 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %113 = ttg.memdesc_index %arg21[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %113, 128 {async_task_id = array<i32: 2>}, %true_11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %114 = ttg.memdesc_index %arg22[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %77[%111] %114, %113, %true_11 {async_task_id = array<i32: 2>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        %115 = arith.addi %97, %c192_i32_4 {async_task_id = array<i32: 2>} : i32
        %116 = ttg.memdesc_index %arg29[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %116, %104 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, dstTask = 0 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %117 = ttg.memdesc_index %arg23[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.barrier_expect %117, 128 {async_task_id = array<i32: 2>}, %true_11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = ttg.memdesc_index %arg24[%c0_i32_5] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.async_tma_copy_global_to_local %77[%115] %118, %117, %true_11 {async_task_id = array<i32: 2>} : !tt.tensordesc<64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64xbf16, #shared2, #smem, mutable>
        ttng.wait_barrier %arg33, %arg39 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %119 = ttng.clc_load_result %arg32 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %120 = ttng.clc_is_canceled %119 : i128 -> i1
        %121 = ttng.clc_get_program_id %119, x : i128 -> i32
        ttng.fence_async_shared {bCluster = false}
        %122 = ttng.map_to_remote_buffer %arg34, %c0_i32_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        ttng.arrive_barrier %122, 1, %120 : !ttg.memdesc<1xi64, #shared, #ttng.shared_cluster_memory, mutable>
        %123 = arith.extui %120 {async_task_id = array<i32: 2>} : i1 to i64
        %124 = arith.shli %123, %c63_i64_3 {async_task_id = array<i32: 2>} : i64
        %125 = arith.extui %121 {async_task_id = array<i32: 2>} : i32 to i64
        %126 = arith.ori %124, %125 {async_task_id = array<i32: 2>} : i64
        %127 = tt.splat %126 {async_task_id = array<i32: 2>} : i64 -> tensor<1xi64, #blocked3>
        %128 = arith.divui %arg37, %c4_i64_0 {async_task_id = array<i32: 2>} : i64
        %129 = arith.muli %128, %c4_i64_0 {async_task_id = array<i32: 2>} : i64
        %130 = arith.subi %arg37, %129 {async_task_id = array<i32: 2>} : i64
        %131 = arith.trunci %130 {async_task_id = array<i32: 2>} : i64 to i32
        %132 = ttg.memdesc_index %arg13[%131] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %133 = arith.andi %128, %c1_i64_16 {async_task_id = array<i32: 2>} : i64
        %134 = arith.trunci %133 {async_task_id = array<i32: 2>} : i64 to i1
        %135 = ttg.memdesc_index %arg31[%131] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %136 = arith.xori %134, %true_11 : i1
        %137 = arith.extui %136 : i1 to i32
        ttng.wait_barrier %135, %137 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %127, %132 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked3> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %138 = ttg.memdesc_index %arg30[%131] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %138, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %139 = ttg.local_load %132 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked3>
        %140 = tt.unsplat %139 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked3>
        %141 = arith.shrui %140, %c63_i64_3 {async_task_id = array<i32: 2>} : i64
        %142 = arith.trunci %141 {async_task_id = array<i32: 2>} : i64 to i1
        %143 = arith.andi %140, %c2147483647_i64_2 {async_task_id = array<i32: 2>} : i64
        %144 = arith.trunci %143 {async_task_id = array<i32: 2>} : i64 to i32
        %145 = arith.addi %arg37, %c1_i64_16 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %142, %144, %145, %99, %87 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    } : (!ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<5x128x64xbf16, #shared1, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<5x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %69 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %70 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %71 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %72 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %73 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_dealloc %68 : !ttg.memdesc<5x1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %67 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_dealloc %66 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %65 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.local_dealloc %64 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %15 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %16 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %30 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %9 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %12 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %39 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %41 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %43 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %45 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %48 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %50 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %52 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %54 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %49 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %51 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %53 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %55 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// One accumulator buffer (1-CTA 256x256x64, 8 subtiles, DATA_PARTITION_FACTOR=2, two staging buffers): a later release would
// stall the next tile's MMA.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 256, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem2 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#tmem3 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c8_i64 = arith.constant {async_task_id = array<i32: 0>} 8 : i64
    %c7_i64 = arith.constant {async_task_id = array<i32: 0>} 7 : i64
    %c6_i64 = arith.constant {async_task_id = array<i32: 0>} 6 : i64
    %c5_i64 = arith.constant {async_task_id = array<i32: 0>} 5 : i64
    %c3_i64 = arith.constant {async_task_id = array<i32: 0>} 3 : i64
    %c2_i64 = arith.constant {async_task_id = array<i32: 0>} 2 : i64
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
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
    %16 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %16[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %16[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.memdesc_index %16[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %20 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %20[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %20[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %20[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %24[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %25, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %26 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %26[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %28[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %30[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %33 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<2x1xi64, #shared, #smem, mutable>
    %34 = ttg.memdesc_index %32[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %34, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %35 = ttg.memdesc_index %33[%c0_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %35, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %36 = ttg.memdesc_index %32[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %36, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %33[%c1_i32] : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %39 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %40 = ttg.memdesc_index %38[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %40, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %41 = ttg.memdesc_index %39[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %41, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %42 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %43 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %44 = ttg.memdesc_index %42[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %44, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %45 = ttg.memdesc_index %43[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %45, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %46 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %47 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %48 = ttg.memdesc_index %46[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %48, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %49 = ttg.memdesc_index %47[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %49, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %50 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %51 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %52 = ttg.memdesc_index %50[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %52, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %53 = ttg.memdesc_index %51[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %53, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %54 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %55 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %56 = ttg.memdesc_index %54[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %56, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %57 = ttg.memdesc_index %55[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %57, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %58 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %59 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %60 = ttg.memdesc_index %58[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %60, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %61 = ttg.memdesc_index %59[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %61, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %62 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %63 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %64 = ttg.memdesc_index %62[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %64, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %65 = ttg.memdesc_index %63[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %65, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %66 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %67 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
    %68 = ttg.memdesc_index %66[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %68, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %69 = ttg.memdesc_index %67[%c0_i32] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %69, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %70 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %71 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %72 = ttg.memdesc_index %70[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %72, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %73 = ttg.memdesc_index %71[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %73, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %74 = ttg.memdesc_index %70[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %74, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %75 = ttg.memdesc_index %71[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %75, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %76 = ttg.memdesc_index %70[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %76, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %77 = ttg.memdesc_index %71[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %77, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %78 = ttg.memdesc_index %70[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %78, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %79 = ttg.memdesc_index %71[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %79, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 1 : i32, buffer.id = 20 : i32} : () -> !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %result_0 = ttng.tmem_alloc {buffer.copy = 1 : i32, buffer.id = 21 : i32} : () -> !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>
    %80 = ttg.local_alloc {allocation.shareGroup = 0 : i32, buffer.copy = 2 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable>
    %81 = ttg.local_alloc {allocation.shareGroup = 1 : i32, buffer.copy = 1 : i32, buffer.id = 8 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable>
    %82 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 16 : i32} : () -> !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable>
    %83 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 17 : i32} : () -> !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>
    %84 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 18 : i32} : () -> !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>
    %85 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 19 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%result, %82, %83, %20, %8, %12, %result_0, %84, %16, %0, %4, %24, %26, %85, %arg2, %80, %81, %arg1, %arg0, %28, %30, %32, %33, %38, %39, %42, %43, %46, %47, %50, %51, %54, %55, %58, %59, %62, %63, %66, %67, %70, %71) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load", "computation"]}
    default {
      %86:2 = scf.while (%arg4 = %true, %arg5 = %c0_i64, %arg6 = %c0_i64) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg4) {async_task_id = array<i32: 0>} %arg5, %arg6 : i64, i64
      } do {
      ^bb0(%arg4: i64, %arg5: i64):
        %87 = arith.andi %arg4, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %88 = arith.trunci %87 {async_task_id = array<i32: 0>} : i64 to i1
        %89 = arith.divui %arg4, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %90 = arith.muli %89, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %91 = arith.subi %arg4, %90 {async_task_id = array<i32: 0>} : i64
        %92 = arith.trunci %91 {async_task_id = array<i32: 0>} : i64 to i32
        %93 = arith.andi %89, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %94 = arith.trunci %93 {async_task_id = array<i32: 0>} : i64 to i1
        %95 = ttg.memdesc_index %85[%92] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %96 = ttg.memdesc_index %70[%92] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %97 = arith.extui %94 : i1 to i32
        ttng.wait_barrier %96, %97 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %98 = ttg.local_load %95 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
        %99 = ttg.memdesc_index %71[%92] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %99, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %100 = tt.unsplat %98 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked>
        %101 = arith.shrui %100, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %102 = arith.trunci %101 {async_task_id = array<i32: 0>} : i64 to i1
        %103 = ttg.memdesc_index %result[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
        %104 = ttg.memdesc_index %26[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = arith.extui %88 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %104, %105 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 20>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %106 = ttng.tmem_subslice %103 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %107 = ttng.tmem_subslice %106 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %108 = ttng.tmem_subslice %107 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_1 = ttng.tmem_load %108 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %109 = ttng.tmem_subslice %107 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_2 = ttng.tmem_load %109 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %110 = ttng.tmem_subslice %106 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %111 = ttng.tmem_subslice %110 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_3 = ttng.tmem_load %111 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %112 = ttng.tmem_subslice %110 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_4 = ttng.tmem_load %112 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %113 = ttng.tmem_subslice %103 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %114 = ttng.tmem_subslice %113 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %115 = ttng.tmem_subslice %114 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_5 = ttng.tmem_load %115 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %116 = ttng.tmem_subslice %114 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_6 = ttng.tmem_load %116 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %117 = ttng.tmem_subslice %113 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %118 = ttng.tmem_subslice %117 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_7 = ttng.tmem_load %118 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %119 = ttng.tmem_subslice %117 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_8 = ttng.tmem_load %119 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %120 = ttg.memdesc_index %28[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %120, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 20>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %121 = arith.truncf %result_1 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %122 = arith.divui %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %123 = arith.muli %122, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %124 = arith.subi %arg5, %123 {async_task_id = array<i32: 0>} : i64
        %125 = arith.trunci %124 {async_task_id = array<i32: 0>} : i64 to i32
        %126 = ttg.memdesc_index %80[%125] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %127 = arith.andi %122, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %128 = arith.trunci %127 {async_task_id = array<i32: 0>} : i64 to i1
        %129 = ttg.memdesc_index %33[%125] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %130 = arith.xori %128, %true : i1
        %131 = arith.extui %130 : i1 to i32
        ttng.wait_barrier %129, %131 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %121, %126 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %132 = ttg.memdesc_index %32[%125] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %132, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %133 = arith.truncf %result_2 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %134 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %135 = arith.divui %134, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %136 = arith.muli %135, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %137 = arith.subi %134, %136 {async_task_id = array<i32: 0>} : i64
        %138 = arith.trunci %137 {async_task_id = array<i32: 0>} : i64 to i32
        %139 = ttg.memdesc_index %80[%138] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %140 = arith.andi %135, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %141 = arith.trunci %140 {async_task_id = array<i32: 0>} : i64 to i1
        %142 = ttg.memdesc_index %33[%138] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %143 = arith.xori %141, %true : i1
        %144 = arith.extui %143 : i1 to i32
        ttng.wait_barrier %142, %144 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %133, %139 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %145 = ttg.memdesc_index %32[%138] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %145, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %146 = arith.truncf %result_3 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %147 = arith.addi %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %148 = arith.divui %147, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %149 = arith.muli %148, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %150 = arith.subi %147, %149 {async_task_id = array<i32: 0>} : i64
        %151 = arith.trunci %150 {async_task_id = array<i32: 0>} : i64 to i32
        %152 = ttg.memdesc_index %80[%151] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %153 = arith.andi %148, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %154 = arith.trunci %153 {async_task_id = array<i32: 0>} : i64 to i1
        %155 = ttg.memdesc_index %33[%151] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %156 = arith.xori %154, %true : i1
        %157 = arith.extui %156 : i1 to i32
        ttng.wait_barrier %155, %157 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %146, %152 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %158 = ttg.memdesc_index %32[%151] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %158, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %159 = arith.truncf %result_4 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %160 = arith.addi %arg5, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %161 = arith.divui %160, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %162 = arith.muli %161, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %163 = arith.subi %160, %162 {async_task_id = array<i32: 0>} : i64
        %164 = arith.trunci %163 {async_task_id = array<i32: 0>} : i64 to i32
        %165 = ttg.memdesc_index %80[%164] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %166 = arith.andi %161, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %167 = arith.trunci %166 {async_task_id = array<i32: 0>} : i64 to i1
        %168 = ttg.memdesc_index %33[%164] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %169 = arith.xori %167, %true : i1
        %170 = arith.extui %169 : i1 to i32
        ttng.wait_barrier %168, %170 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %159, %165 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %171 = ttg.memdesc_index %32[%164] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %171, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %172 = arith.truncf %result_5 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %173 = arith.addi %arg5, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %174 = arith.divui %173, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %175 = arith.muli %174, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %176 = arith.subi %173, %175 {async_task_id = array<i32: 0>} : i64
        %177 = arith.trunci %176 {async_task_id = array<i32: 0>} : i64 to i32
        %178 = ttg.memdesc_index %80[%177] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %179 = arith.andi %174, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %180 = arith.trunci %179 {async_task_id = array<i32: 0>} : i64 to i1
        %181 = ttg.memdesc_index %33[%177] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %182 = arith.xori %180, %true : i1
        %183 = arith.extui %182 : i1 to i32
        ttng.wait_barrier %181, %183 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %172, %178 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %184 = ttg.memdesc_index %32[%177] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %184, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %185 = arith.truncf %result_6 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %186 = arith.addi %arg5, %c5_i64 {async_task_id = array<i32: 0>} : i64
        %187 = arith.divui %186, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %188 = arith.muli %187, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %189 = arith.subi %186, %188 {async_task_id = array<i32: 0>} : i64
        %190 = arith.trunci %189 {async_task_id = array<i32: 0>} : i64 to i32
        %191 = ttg.memdesc_index %80[%190] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %192 = arith.andi %187, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %193 = arith.trunci %192 {async_task_id = array<i32: 0>} : i64 to i1
        %194 = ttg.memdesc_index %33[%190] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %195 = arith.xori %193, %true : i1
        %196 = arith.extui %195 : i1 to i32
        ttng.wait_barrier %194, %196 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %185, %191 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %197 = ttg.memdesc_index %32[%190] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %197, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %198 = arith.truncf %result_7 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %199 = arith.addi %arg5, %c6_i64 {async_task_id = array<i32: 0>} : i64
        %200 = arith.divui %199, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %201 = arith.muli %200, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %202 = arith.subi %199, %201 {async_task_id = array<i32: 0>} : i64
        %203 = arith.trunci %202 {async_task_id = array<i32: 0>} : i64 to i32
        %204 = ttg.memdesc_index %80[%203] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %205 = arith.andi %200, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %206 = arith.trunci %205 {async_task_id = array<i32: 0>} : i64 to i1
        %207 = ttg.memdesc_index %33[%203] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %208 = arith.xori %206, %true : i1
        %209 = arith.extui %208 : i1 to i32
        ttng.wait_barrier %207, %209 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %198, %204 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %210 = ttg.memdesc_index %32[%203] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %210, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %211 = arith.truncf %result_8 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %212 = arith.addi %arg5, %c7_i64 {async_task_id = array<i32: 0>} : i64
        %213 = arith.divui %212, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %214 = arith.muli %213, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %215 = arith.subi %212, %214 {async_task_id = array<i32: 0>} : i64
        %216 = arith.trunci %215 {async_task_id = array<i32: 0>} : i64 to i32
        %217 = ttg.memdesc_index %80[%216] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %218 = arith.andi %213, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %219 = arith.trunci %218 {async_task_id = array<i32: 0>} : i64 to i1
        %220 = ttg.memdesc_index %33[%216] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %221 = arith.xori %219, %true : i1
        %222 = arith.extui %221 : i1 to i32
        ttng.wait_barrier %220, %222 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %211, %217 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %223 = ttg.memdesc_index %32[%216] {async_task_id = array<i32: 0>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %223, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %224 = arith.addi %arg5, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %225 = ttg.memdesc_index %result_0[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
        %226 = ttg.memdesc_index %24[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %226, %105 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 21>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %227 = ttng.tmem_subslice %225 {offset = 0 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %228 = ttng.tmem_subslice %227 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %229 = ttng.tmem_subslice %228 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_9 = ttng.tmem_load %229 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %230 = ttng.tmem_subslice %228 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_10 = ttng.tmem_load %230 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %231 = ttng.tmem_subslice %227 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %232 = ttng.tmem_subslice %231 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_11 = ttng.tmem_load %232 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %233 = ttng.tmem_subslice %231 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_12 = ttng.tmem_load %233 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %234 = ttng.tmem_subslice %225 {offset = 128 : i32} : !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256>
        %235 = ttng.tmem_subslice %234 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %236 = ttng.tmem_subslice %235 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_13 = ttng.tmem_load %236 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %237 = ttng.tmem_subslice %235 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_14 = ttng.tmem_load %237 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %238 = ttng.tmem_subslice %234 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem1, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256>
        %239 = ttng.tmem_subslice %238 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_15 = ttng.tmem_load %239 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %240 = ttng.tmem_subslice %238 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem2, #ttng.tensor_memory, mutable, 128x256> -> !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256>
        %result_16 = ttng.tmem_load %240 : !ttg.memdesc<128x32xf32, #tmem3, #ttng.tensor_memory, mutable, 128x256> -> tensor<128x32xf32, #linear>
        %241 = ttg.memdesc_index %30[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %241, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 21>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %242 = arith.truncf %result_9 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %243 = ttg.memdesc_index %81[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %244 = ttg.memdesc_index %39[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %245 = arith.xori %88, %true : i1
        %246 = arith.extui %245 : i1 to i32
        ttng.wait_barrier %244, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %247 = ttg.memdesc_index %67[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %247, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %248 = ttg.memdesc_index %43[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %248, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %242, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %249 = ttg.memdesc_index %38[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %249, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %250 = arith.truncf %result_10 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %251 = arith.extui %88 : i1 to i32
        ttng.wait_barrier %244, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %252 = ttg.memdesc_index %47[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %252, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %250, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %253 = ttg.memdesc_index %42[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %253, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %254 = arith.truncf %result_11 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        ttng.wait_barrier %248, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %255 = ttg.memdesc_index %51[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %255, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %254, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %256 = ttg.memdesc_index %46[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %256, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %257 = arith.truncf %result_12 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        ttng.wait_barrier %252, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %258 = ttg.memdesc_index %55[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %258, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %257, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %259 = ttg.memdesc_index %50[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %259, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %260 = arith.truncf %result_13 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        ttng.wait_barrier %255, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %261 = ttg.memdesc_index %59[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %261, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %260, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %262 = ttg.memdesc_index %54[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %262, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %263 = arith.truncf %result_14 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        ttng.wait_barrier %258, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %264 = ttg.memdesc_index %63[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %264, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %263, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %265 = ttg.memdesc_index %58[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %265, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %266 = arith.truncf %result_15 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        ttng.wait_barrier %261, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %247, %246 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %266, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %267 = ttg.memdesc_index %62[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %267, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %268 = arith.truncf %result_16 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        ttng.wait_barrier %264, %251 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %268, %243 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %269 = ttg.memdesc_index %66[%c0_i32] {async_task_id = array<i32: 0>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %269, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %270 = arith.addi %arg4, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %102, %270, %224 : i1, i64, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load", "computation"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg4: !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg11: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg12: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg14: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg15: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg16: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg17: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg18: !tt.ptr<bf16>, %arg19: !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable>, %arg20: !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable>, %arg21: !tt.ptr<bf16>, %arg22: !tt.ptr<bf16>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg25: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg27: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg36: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg37: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg38: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg39: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg40: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg41: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg42: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg43: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg44: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c3_i64_2 = arith.constant {async_task_id = array<i32: 1>} 3 : i64
      %c1_i64_3 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_6 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c1_i32_7 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %c4_i32 = arith.constant {async_task_id = array<i32: 1>} 4 : i32
      %true_8 = arith.constant {async_task_id = array<i32: 1>} true
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %86:2 = scf.while (%arg45 = %true_8, %arg46 = %c0_i64_4, %arg47 = %c0_i64_4) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg45) {async_task_id = array<i32: 1>} %arg46, %arg47 : i64, i64
      } do {
      ^bb0(%arg45: i64, %arg46: i64):
        %87 = arith.andi %arg45, %c1_i64_3 {async_task_id = array<i32: 1>} : i64
        %88 = arith.trunci %87 {async_task_id = array<i32: 1>} : i64 to i1
        %89 = ttg.memdesc_index %arg23[%c0_i32_6] {async_task_id = array<i32: 1>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %90 = arith.xori %88, %true_8 : i1
        %91 = arith.extui %90 : i1 to i32
        ttng.wait_barrier %89, %91 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 20>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %92 = ttg.memdesc_index %arg24[%c0_i32_6] {async_task_id = array<i32: 1>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %92, %91 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 21>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %93:2 = scf.for %arg47 = %c0_i32_6 to %c4_i32 step %c1_i32_7 iter_args(%arg48 = %false, %arg49 = %arg46) -> (i1, i64)  : i32 {
          %111 = arith.divui %arg49, %c3_i64_2 {async_task_id = array<i32: 1>} : i64
          %112 = arith.muli %111, %c3_i64_2 {async_task_id = array<i32: 1>} : i64
          %113 = arith.subi %arg49, %112 {async_task_id = array<i32: 1>} : i64
          %114 = arith.trunci %113 {async_task_id = array<i32: 1>} : i64 to i32
          %115 = arith.andi %111, %c1_i64_3 {async_task_id = array<i32: 1>} : i64
          %116 = arith.trunci %115 {async_task_id = array<i32: 1>} : i64 to i1
          %117 = ttg.memdesc_index %arg4[%c0_i32_6] {async_task_id = array<i32: 1>} : !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
          %118 = ttg.memdesc_index %arg5[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x256xbf16, #shared2, #smem, mutable>
          %119 = ttg.memdesc_index %arg6[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %120 = ttg.memdesc_index %arg7[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %121 = arith.extui %116 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %120, %121, %true_8 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 16>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %122 = ttg.memdesc_index %arg8[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %123 = ttg.memdesc_index %arg9[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %123, %121, %true_8 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 17>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %119, %118, %117, %arg48, %true_8, %122[%true_8] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>} : !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<64x256xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %124 = ttg.memdesc_index %arg10[%c0_i32_6] {async_task_id = array<i32: 1>} : !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>
          %125 = ttg.memdesc_index %arg11[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %126 = ttg.memdesc_index %arg12[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %127 = ttg.memdesc_index %arg13[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %128 = ttg.memdesc_index %arg14[%114] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %128, %121, %true_8 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 18>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %125, %118, %124, %arg48, %true_8, %126[%true_8], %127[%true_8] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 1>} : !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<64x256xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %129 = arith.addi %arg49, %c1_i64_3 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_8, %129 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %94 = ttg.memdesc_index %arg15[%c0_i32_6] {async_task_id = array<i32: 1>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %94 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %95 = ttg.memdesc_index %arg16[%c0_i32_6] {async_task_id = array<i32: 1>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %95 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %96 = arith.divui %arg45, %c4_i64_1 {async_task_id = array<i32: 1>} : i64
        %97 = arith.muli %96, %c4_i64_1 {async_task_id = array<i32: 1>} : i64
        %98 = arith.subi %arg45, %97 {async_task_id = array<i32: 1>} : i64
        %99 = arith.trunci %98 {async_task_id = array<i32: 1>} : i64 to i32
        %100 = arith.andi %96, %c1_i64_3 {async_task_id = array<i32: 1>} : i64
        %101 = arith.trunci %100 {async_task_id = array<i32: 1>} : i64 to i1
        %102 = ttg.memdesc_index %arg17[%99] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = ttg.memdesc_index %arg43[%99] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %104 = arith.extui %101 : i1 to i32
        ttng.wait_barrier %103, %104 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = ttg.local_load %102 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %106 = ttg.memdesc_index %arg44[%99] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %106, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %107 = tt.unsplat %105 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked1>
        %108 = arith.shrui %107, %c63_i64_5 {async_task_id = array<i32: 1>} : i64
        %109 = arith.trunci %108 {async_task_id = array<i32: 1>} : i64 to i1
        %110 = arith.addi %arg45, %c1_i64_3 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %109, %110, %93#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load", "computation"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg4: !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg11: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg12: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg14: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg15: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg16: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg17: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg18: !tt.ptr<bf16>, %arg19: !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable>, %arg20: !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable>, %arg21: !tt.ptr<bf16>, %arg22: !tt.ptr<bf16>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg25: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg27: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg36: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg37: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg38: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg39: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg40: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg41: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg42: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg43: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg44: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c1024_i64 = arith.constant 1024 : i64
      %c1_i32_1 = arith.constant 1 : i32
      %c8_i64_2 = arith.constant {async_task_id = array<i32: 2>} 8 : i64
      %c7_i64_3 = arith.constant {async_task_id = array<i32: 2>} 7 : i64
      %c6_i64_4 = arith.constant {async_task_id = array<i32: 2>} 6 : i64
      %c5_i64_5 = arith.constant {async_task_id = array<i32: 2>} 5 : i64
      %c3_i64_6 = arith.constant {async_task_id = array<i32: 2>} 3 : i64
      %c2_i64_7 = arith.constant {async_task_id = array<i32: 2>} 2 : i64
      %c4_i64_8 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c0_i64_9 = arith.constant {async_task_id = array<i32: 2>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 2>} 2147483647 : i64
      %c63_i64_10 = arith.constant {async_task_id = array<i32: 2>} 63 : i64
      %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
      %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %c160_i32 = arith.constant {async_task_id = array<i32: 2>} 160 : i32
      %c192_i32 = arith.constant {async_task_id = array<i32: 2>} 192 : i32
      %c224_i32 = arith.constant {async_task_id = array<i32: 2>} 224 : i32
      %c0_i32_11 = arith.constant {async_task_id = array<i32: 2>} 0 : i32
      %c2048_i32 = arith.constant {async_task_id = array<i32: 2>} 2048 : i32
      %c16_i32 = arith.constant {async_task_id = array<i32: 2>} 16 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 2>} 64 : i32
      %true_12 = arith.constant {async_task_id = array<i32: 2>} true
      %c8_i32 = arith.constant {async_task_id = array<i32: 2>} 8 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 2>} 256 : i32
      %c524288_i32 = arith.constant {async_task_id = array<i32: 2>} 524288 : i32
      %c512_i32 = arith.constant {async_task_id = array<i32: 2>} 512 : i32
      %c1_i64_13 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %86 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %87 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %87, %arg18, [%c32_i32, %c128_i32], [%c512_i32, %c524288_i32], [%c1024_i64], [%c1_i32_1, %c1_i32_1] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %87 : !tt.ptr<i8>
      %88 = ttng.reinterpret_tensor_descriptor %87 : !tt.ptr<i8> to !tt.tensordesc<128x32xbf16, #shared1>
      %89:3 = scf.while (%arg45 = %true_12, %arg46 = %86, %arg47 = %c0_i64_9, %arg48 = %c0_i64_9) : (i1, i32, i64, i64) -> (i32, i64, i64) {
        scf.condition(%arg45) {async_task_id = array<i32: 2>} %arg46, %arg47, %arg48 : i32, i64, i64
      } do {
      ^bb0(%arg45: i32, %arg46: i64, %arg47: i64):
        %90 = arith.divsi %arg45, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %91 = arith.muli %90, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %92 = arith.subi %c2048_i32, %91 {async_task_id = array<i32: 2>} : i32
        %93 = arith.minsi %92, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %94 = arith.remsi %arg45, %93 {async_task_id = array<i32: 2>} : i32
        %95 = arith.addi %91, %94 {async_task_id = array<i32: 2>} : i32
        %96 = arith.remsi %arg45, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %97 = arith.divsi %96, %93 {async_task_id = array<i32: 2>} : i32
        %98 = arith.muli %95, %c256_i32 {async_task_id = array<i32: 2>} : i32
        %99 = arith.addi %98, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %100 = arith.muli %97, %c256_i32 {async_task_id = array<i32: 2>} : i32
        %101 = arith.addi %100, %c32_i32 {async_task_id = array<i32: 2>} : i32
        %102 = arith.addi %100, %c64_i32 {async_task_id = array<i32: 2>} : i32
        %103 = arith.addi %100, %c96_i32 {async_task_id = array<i32: 2>} : i32
        %104 = arith.addi %100, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %105 = arith.addi %100, %c160_i32 {async_task_id = array<i32: 2>} : i32
        %106 = arith.addi %100, %c192_i32 {async_task_id = array<i32: 2>} : i32
        %107 = arith.addi %100, %c224_i32 {async_task_id = array<i32: 2>} : i32
        %108 = arith.divui %arg46, %c4_i64_8 {async_task_id = array<i32: 2>} : i64
        %109 = arith.muli %108, %c4_i64_8 {async_task_id = array<i32: 2>} : i64
        %110 = arith.subi %arg46, %109 {async_task_id = array<i32: 2>} : i64
        %111 = arith.trunci %110 {async_task_id = array<i32: 2>} : i64 to i32
        %112 = arith.andi %108, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %113 = arith.trunci %112 {async_task_id = array<i32: 2>} : i64 to i1
        %114 = ttg.memdesc_index %arg17[%111] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %115 = ttg.memdesc_index %arg43[%111] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = arith.extui %113 : i1 to i32
        ttng.wait_barrier %115, %116 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %117 = ttg.local_load %114 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %118 = ttg.memdesc_index %arg44[%111] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %118, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %119 = tt.unsplat %117 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked1>
        %120 = arith.shrui %119, %c63_i64_10 {async_task_id = array<i32: 2>} : i64
        %121 = arith.trunci %120 {async_task_id = array<i32: 2>} : i64 to i1
        %122 = arith.andi %119, %c2147483647_i64 {async_task_id = array<i32: 2>} : i64
        %123 = arith.trunci %122 {async_task_id = array<i32: 2>} : i64 to i32
        %124 = arith.divui %arg47, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %125 = arith.muli %124, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %126 = arith.subi %arg47, %125 {async_task_id = array<i32: 2>} : i64
        %127 = arith.trunci %126 {async_task_id = array<i32: 2>} : i64 to i32
        %128 = arith.andi %124, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %129 = arith.trunci %128 {async_task_id = array<i32: 2>} : i64 to i1
        %130 = ttg.memdesc_index %arg19[%127] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %131 = ttg.memdesc_index %arg25[%127] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %132 = arith.extui %129 : i1 to i32
        ttng.wait_barrier %131, %132 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %133 = ttng.async_tma_copy_local_to_global %88[%98, %100] %130 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %134 = ttg.memdesc_index %arg26[%127] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %135 = arith.addi %arg47, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %136 = arith.divui %135, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %137 = arith.muli %136, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %138 = arith.subi %135, %137 {async_task_id = array<i32: 2>} : i64
        %139 = arith.trunci %138 {async_task_id = array<i32: 2>} : i64 to i32
        %140 = arith.andi %136, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %141 = arith.trunci %140 {async_task_id = array<i32: 2>} : i64 to i1
        %142 = ttg.memdesc_index %arg19[%139] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %143 = ttg.memdesc_index %arg25[%139] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %144 = arith.extui %141 : i1 to i32
        ttng.wait_barrier %143, %144 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %145 = ttng.async_tma_copy_local_to_global %88[%98, %101] %142 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %146 = ttg.memdesc_index %arg26[%139] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %147 = arith.addi %arg47, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %148 = arith.divui %147, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %149 = arith.muli %148, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %150 = arith.subi %147, %149 {async_task_id = array<i32: 2>} : i64
        %151 = arith.trunci %150 {async_task_id = array<i32: 2>} : i64 to i32
        %152 = arith.andi %148, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %153 = arith.trunci %152 {async_task_id = array<i32: 2>} : i64 to i1
        %154 = ttg.memdesc_index %arg19[%151] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %155 = ttg.memdesc_index %arg25[%151] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %156 = arith.extui %153 : i1 to i32
        ttng.async_tma_store_token_wait %133 , %134[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %155, %156 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %157 = ttng.async_tma_copy_local_to_global %88[%98, %102] %154 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %158 = ttg.memdesc_index %arg26[%151] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %159 = arith.addi %arg47, %c3_i64_6 {async_task_id = array<i32: 2>} : i64
        %160 = arith.divui %159, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %161 = arith.muli %160, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %162 = arith.subi %159, %161 {async_task_id = array<i32: 2>} : i64
        %163 = arith.trunci %162 {async_task_id = array<i32: 2>} : i64 to i32
        %164 = arith.andi %160, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %165 = arith.trunci %164 {async_task_id = array<i32: 2>} : i64 to i1
        %166 = ttg.memdesc_index %arg19[%163] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %167 = ttg.memdesc_index %arg25[%163] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %168 = arith.extui %165 : i1 to i32
        ttng.async_tma_store_token_wait %145 , %146[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %167, %168 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %169 = ttng.async_tma_copy_local_to_global %88[%98, %103] %166 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %170 = ttg.memdesc_index %arg26[%163] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %171 = arith.addi %arg47, %c4_i64_8 {async_task_id = array<i32: 2>} : i64
        %172 = arith.divui %171, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %173 = arith.muli %172, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %174 = arith.subi %171, %173 {async_task_id = array<i32: 2>} : i64
        %175 = arith.trunci %174 {async_task_id = array<i32: 2>} : i64 to i32
        %176 = arith.andi %172, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %177 = arith.trunci %176 {async_task_id = array<i32: 2>} : i64 to i1
        %178 = ttg.memdesc_index %arg19[%175] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %179 = ttg.memdesc_index %arg25[%175] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %180 = arith.extui %177 : i1 to i32
        ttng.async_tma_store_token_wait %157 , %158[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %179, %180 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %181 = ttng.async_tma_copy_local_to_global %88[%98, %104] %178 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %182 = ttg.memdesc_index %arg26[%175] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %183 = arith.addi %arg47, %c5_i64_5 {async_task_id = array<i32: 2>} : i64
        %184 = arith.divui %183, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %185 = arith.muli %184, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %186 = arith.subi %183, %185 {async_task_id = array<i32: 2>} : i64
        %187 = arith.trunci %186 {async_task_id = array<i32: 2>} : i64 to i32
        %188 = arith.andi %184, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %189 = arith.trunci %188 {async_task_id = array<i32: 2>} : i64 to i1
        %190 = ttg.memdesc_index %arg19[%187] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %191 = ttg.memdesc_index %arg25[%187] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %192 = arith.extui %189 : i1 to i32
        ttng.async_tma_store_token_wait %169 , %170[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %191, %192 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %193 = ttng.async_tma_copy_local_to_global %88[%98, %105] %190 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %194 = ttg.memdesc_index %arg26[%187] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %195 = arith.addi %arg47, %c6_i64_4 {async_task_id = array<i32: 2>} : i64
        %196 = arith.divui %195, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %197 = arith.muli %196, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %198 = arith.subi %195, %197 {async_task_id = array<i32: 2>} : i64
        %199 = arith.trunci %198 {async_task_id = array<i32: 2>} : i64 to i32
        %200 = arith.andi %196, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %201 = arith.trunci %200 {async_task_id = array<i32: 2>} : i64 to i1
        %202 = ttg.memdesc_index %arg19[%199] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %203 = ttg.memdesc_index %arg25[%199] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %204 = arith.extui %201 : i1 to i32
        ttng.async_tma_store_token_wait %181 , %182[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %203, %204 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %205 = ttng.async_tma_copy_local_to_global %88[%98, %106] %202 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %206 = ttg.memdesc_index %arg26[%199] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %207 = arith.addi %arg47, %c7_i64_3 {async_task_id = array<i32: 2>} : i64
        %208 = arith.divui %207, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %209 = arith.muli %208, %c2_i64_7 {async_task_id = array<i32: 2>} : i64
        %210 = arith.subi %207, %209 {async_task_id = array<i32: 2>} : i64
        %211 = arith.trunci %210 {async_task_id = array<i32: 2>} : i64 to i32
        %212 = arith.andi %208, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %213 = arith.trunci %212 {async_task_id = array<i32: 2>} : i64 to i1
        %214 = arith.addi %arg47, %c8_i64_2 {async_task_id = array<i32: 2>} : i64
        %215 = ttg.memdesc_index %arg19[%211] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %216 = ttg.memdesc_index %arg25[%211] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %217 = arith.extui %213 : i1 to i32
        ttng.async_tma_store_token_wait %193 , %194[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %216, %217 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %218 = ttng.async_tma_copy_local_to_global %88[%98, %107] %215 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %219 = ttg.memdesc_index %arg26[%211] {async_task_id = array<i32: 2>} : !ttg.memdesc<2x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %220 = arith.andi %arg46, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        %221 = arith.trunci %220 {async_task_id = array<i32: 2>} : i64 to i1
        %222 = ttg.memdesc_index %arg20[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %223 = ttg.memdesc_index %arg27[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %224 = arith.extui %221 : i1 to i32
        ttng.async_tma_store_token_wait %205 , %206[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %223, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %225 = ttng.async_tma_copy_local_to_global %88[%99, %100] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %226 = ttg.memdesc_index %arg28[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %225 , %226[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %227 = ttg.memdesc_index %arg29[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %218 , %219[%true_12]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %227, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %228 = ttng.async_tma_copy_local_to_global %88[%99, %101] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %229 = ttg.memdesc_index %arg30[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %228 , %229[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %230 = ttg.memdesc_index %arg31[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %230, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %231 = ttng.async_tma_copy_local_to_global %88[%99, %102] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %232 = ttg.memdesc_index %arg32[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %231 , %232[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %233 = ttg.memdesc_index %arg33[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %233, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %234 = ttng.async_tma_copy_local_to_global %88[%99, %103] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %235 = ttg.memdesc_index %arg34[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %234 , %235[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %236 = ttg.memdesc_index %arg35[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %236, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %237 = ttng.async_tma_copy_local_to_global %88[%99, %104] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %238 = ttg.memdesc_index %arg36[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %237 , %238[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %239 = ttg.memdesc_index %arg37[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %239, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %240 = ttng.async_tma_copy_local_to_global %88[%99, %105] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %241 = ttg.memdesc_index %arg38[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %240 , %241[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %242 = ttg.memdesc_index %arg39[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %242, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %243 = ttng.async_tma_copy_local_to_global %88[%99, %106] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %244 = ttg.memdesc_index %arg40[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %243 , %244[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %245 = ttg.memdesc_index %arg41[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %245, %224 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 8>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %246 = ttng.async_tma_copy_local_to_global %88[%99, %107] %222 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %247 = ttg.memdesc_index %arg42[%c0_i32_11] {async_task_id = array<i32: 2>} : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %246 , %247[%true_12]  {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 1 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %248 = arith.addi %arg46, %c1_i64_13 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %121, %123, %248, %214 : i1, i32, i64, i64
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load", "computation"], ttg.warp_specialize.tag = 0 : i32}
      ttng.async_tma_store_wait {async_task_id = array<i32: 2>, pendings = 0 : i32}
      ttg.warp_return
    }
    partition2(%arg4: !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, %arg11: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg12: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg13: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg14: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg15: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg16: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg17: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg18: !tt.ptr<bf16>, %arg19: !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable>, %arg20: !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable>, %arg21: !tt.ptr<bf16>, %arg22: !tt.ptr<bf16>, %arg23: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg24: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg25: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg26: !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, %arg27: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg28: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg29: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg30: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg31: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg32: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg33: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg34: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg35: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg36: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg37: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg38: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg39: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg40: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg41: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg42: !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, %arg43: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg44: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c512_i64 = arith.constant 512 : i64
      %c1024_i64 = arith.constant 1024 : i64
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c3_i64_2 = arith.constant {async_task_id = array<i32: 3>} 3 : i64
      %c0_i64_3 = arith.constant {async_task_id = array<i32: 3>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 3>} 2147483647 : i64
      %c63_i64_4 = arith.constant {async_task_id = array<i32: 3>} 63 : i64
      %c128_i32 = arith.constant {async_task_id = array<i32: 3>} 128 : i32
      %c0_i32_5 = arith.constant {async_task_id = array<i32: 3>} 0 : i32
      %c1_i32_6 = arith.constant {async_task_id = array<i32: 3>} 1 : i32
      %c2048_i32 = arith.constant {async_task_id = array<i32: 3>} 2048 : i32
      %c4_i32 = arith.constant {async_task_id = array<i32: 3>} 4 : i32
      %c16_i32 = arith.constant {async_task_id = array<i32: 3>} 16 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 3>} 64 : i32
      %true_7 = arith.constant {async_task_id = array<i32: 3>} true
      %c8_i32 = arith.constant {async_task_id = array<i32: 3>} 8 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 3>} 256 : i32
      %c524288_i32 = arith.constant {async_task_id = array<i32: 3>} 524288 : i32
      %c512_i32 = arith.constant {async_task_id = array<i32: 3>} 512 : i32
      %c1_i64_8 = arith.constant {async_task_id = array<i32: 3>} 1 : i64
      %86 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %86, %arg21, [%c64_i32, %c64_i32], [%c512_i32, %c256_i32], [%c1024_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %87 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %88 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %88, %arg22, [%c64_i32, %c128_i32], [%c256_i32, %c524288_i32], [%c512_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %86 : !tt.ptr<i8>
      %89 = ttng.reinterpret_tensor_descriptor %86 : !tt.ptr<i8> to !tt.tensordesc<64x256xbf16, #shared2>
      ttng.tensormap_fenceproxy_acquire %88 : !tt.ptr<i8>
      %90 = ttng.reinterpret_tensor_descriptor %88 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared2>
      %91 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
      %92 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      %93 = ttg.memdesc_index %92[%c0_i32_5] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.init_barrier %93, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %94:4 = scf.while (%arg45 = %true_7, %arg46 = %87, %arg47 = %c0_i64_3, %arg48 = %c0_i64_3, %arg49 = %c0_i32_5) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg45) {async_task_id = array<i32: 3>} %arg46, %arg47, %arg48, %arg49 : i32, i64, i64, i32
      } do {
      ^bb0(%arg45: i32, %arg46: i64, %arg47: i64, %arg48: i32):
        ttng.barrier_expect %93, 16, %true_7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %91, %93 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %95 = arith.divsi %arg45, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %96 = arith.muli %95, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %97 = arith.subi %c2048_i32, %96 {async_task_id = array<i32: 3>} : i32
        %98 = arith.minsi %97, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %99 = arith.remsi %arg45, %98 {async_task_id = array<i32: 3>} : i32
        %100 = arith.addi %96, %99 {async_task_id = array<i32: 3>} : i32
        %101 = arith.remsi %arg45, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %102 = arith.divsi %101, %98 {async_task_id = array<i32: 3>} : i32
        %103 = arith.muli %100, %c256_i32 {async_task_id = array<i32: 3>} : i32
        %104 = arith.addi %103, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %105 = arith.muli %102, %c256_i32 {async_task_id = array<i32: 3>} : i32
        %106 = scf.for %arg49 = %c0_i32_5 to %c4_i32 step %c1_i32_6 iter_args(%arg50 = %arg47) -> (i64)  : i32 {
          %134 = arith.muli %arg49, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %135 = arith.divui %arg50, %c3_i64_2 {async_task_id = array<i32: 3>} : i64
          %136 = arith.muli %135, %c3_i64_2 {async_task_id = array<i32: 3>} : i64
          %137 = arith.subi %arg50, %136 {async_task_id = array<i32: 3>} : i64
          %138 = arith.trunci %137 {async_task_id = array<i32: 3>} : i64 to i32
          %139 = arith.andi %135, %c1_i64_8 {async_task_id = array<i32: 3>} : i64
          %140 = arith.trunci %139 {async_task_id = array<i32: 3>} : i64 to i1
          %141 = ttg.memdesc_index %arg12[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %142 = arith.xori %140, %true_7 {async_task_id = array<i32: 3>} : i1
          %143 = arith.extui %142 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %141, %143 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 16>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %144 = ttg.memdesc_index %arg7[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %144, 32768 {async_task_id = array<i32: 3>}, %true_7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %145 = ttg.memdesc_index %arg5[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x256xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %89[%134, %105] %145, %144, %true_7 {async_task_id = array<i32: 3>} : !tt.tensordesc<64x256xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64x256xbf16, #shared2, #smem, mutable>
          %146 = ttg.memdesc_index %arg8[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %146, %143 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 17>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %147 = ttg.memdesc_index %arg9[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %147, 16384 {async_task_id = array<i32: 3>}, %true_7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %148 = ttg.memdesc_index %arg6[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %90[%103, %134] %148, %147, %true_7 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %149 = ttg.memdesc_index %arg13[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %149, %143 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 18>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %150 = ttg.memdesc_index %arg14[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %150, 16384 {async_task_id = array<i32: 3>}, %true_7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %151 = ttg.memdesc_index %arg11[%138] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %90[%104, %134] %151, %150, %true_7 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %152 = arith.addi %arg50, %c1_i64_8 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %152 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        ttng.wait_barrier %93, %arg48 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %107 = ttng.clc_load_result %91 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %108 = ttng.clc_is_canceled %107 : i128 -> i1
        %109 = ttng.clc_get_program_id %107, x : i128 -> i32
        %110 = arith.extui %108 {async_task_id = array<i32: 3>} : i1 to i64
        %111 = arith.shli %110, %c63_i64_4 {async_task_id = array<i32: 3>} : i64
        %112 = arith.extui %109 {async_task_id = array<i32: 3>} : i32 to i64
        %113 = arith.ori %111, %112 {async_task_id = array<i32: 3>} : i64
        %114 = tt.splat %113 {async_task_id = array<i32: 3>} : i64 -> tensor<1xi64, #blocked1>
        %115 = arith.divui %arg46, %c4_i64_1 {async_task_id = array<i32: 3>} : i64
        %116 = arith.muli %115, %c4_i64_1 {async_task_id = array<i32: 3>} : i64
        %117 = arith.subi %arg46, %116 {async_task_id = array<i32: 3>} : i64
        %118 = arith.trunci %117 {async_task_id = array<i32: 3>} : i64 to i32
        %119 = ttg.memdesc_index %arg17[%118] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = arith.andi %115, %c1_i64_8 {async_task_id = array<i32: 3>} : i64
        %121 = arith.trunci %120 {async_task_id = array<i32: 3>} : i64 to i1
        %122 = ttg.memdesc_index %arg44[%118] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %123 = arith.xori %121, %true_7 : i1
        %124 = arith.extui %123 : i1 to i32
        ttng.wait_barrier %122, %124 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %114, %119 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %125 = ttg.memdesc_index %arg43[%118] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %125, 1 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 19>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %126 = ttg.local_load %119 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %127 = tt.unsplat %126 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1>
        %128 = arith.shrui %127, %c63_i64_4 {async_task_id = array<i32: 3>} : i64
        %129 = arith.trunci %128 {async_task_id = array<i32: 3>} : i64 to i1
        %130 = arith.andi %127, %c2147483647_i64 {async_task_id = array<i32: 3>} : i64
        %131 = arith.trunci %130 {async_task_id = array<i32: 3>} : i64 to i32
        %132 = arith.addi %arg46, %c1_i64_8 {async_task_id = array<i32: 3>} : i64
        %133 = arith.xori %arg48, %c1_i32_6 : i32
        scf.yield {async_task_id = array<i32: 3>} %129, %131, %132, %106, %133 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 3>, tt.data_partition_factor = 2 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load", "computation"], ttg.warp_specialize.tag = 0 : i32}
      ttng.inval_barrier %93 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.local_dealloc %92 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<3x64x256xbf16, #shared2, #smem, mutable>, !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x128x256xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<2x128x32xbf16, #shared1, #smem, mutable>, !ttg.memdesc<1x128x32xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<2x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %9 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %14 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %15 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %7 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %35 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %40 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %41 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %44 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %45 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %48 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %49 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %52 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %53 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %56 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %57 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %60 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %61 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %64 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %65 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %68 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %69 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %72 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %74 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %76 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %78 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %73 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %75 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %77 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %79 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// A 128x64 accumulator (64 registers per thread, under the 128 threshold), with 8 accumulator buffers and an 8-slot staging ring.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
    %c2_i64 = arith.constant {async_task_id = array<i32: 0>} 2 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
    %c8_i64 = arith.constant {async_task_id = array<i32: 0>} 8 : i64
    %c0_i64 = arith.constant {async_task_id = array<i32: 0>} 0 : i64
    %true = arith.constant {async_task_id = array<i32: 0>} true
    %c63_i64 = arith.constant {async_task_id = array<i32: 0>} 63 : i64
    %c7_i32 = arith.constant 7 : i32
    %c6_i32 = arith.constant 6 : i32
    %c5_i32 = arith.constant 5 : i32
    %c4_i32 = arith.constant 4 : i32
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<6x1xi64, #shared, #smem, mutable>
    %1 = ttg.memdesc_index %0[%c0_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %1, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %2 = ttg.memdesc_index %0[%c1_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %2, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %3 = ttg.memdesc_index %0[%c2_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %3, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %4 = ttg.memdesc_index %0[%c3_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %4, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %5 = ttg.memdesc_index %0[%c4_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %5, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %6 = ttg.memdesc_index %0[%c5_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %6, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %7 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<6x1xi64, #shared, #smem, mutable>
    %8 = ttg.memdesc_index %7[%c0_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %8, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %9 = ttg.memdesc_index %7[%c1_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %9, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %10 = ttg.memdesc_index %7[%c2_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %10, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %11 = ttg.memdesc_index %7[%c3_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %11, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %12 = ttg.memdesc_index %7[%c4_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %12, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %13 = ttg.memdesc_index %7[%c5_i32] : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %13, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %14 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<7x1xi64, #shared, #smem, mutable>
    %15 = ttg.memdesc_index %14[%c0_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %15, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %16 = ttg.memdesc_index %14[%c1_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %16, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %14[%c2_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %14[%c3_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.memdesc_index %14[%c4_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %20 = ttg.memdesc_index %14[%c5_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %20, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %21 = ttg.memdesc_index %14[%c6_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %21, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %22 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<7x1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %22[%c0_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %22[%c1_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %22[%c2_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %25, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %26 = ttg.memdesc_index %22[%c3_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %26, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %27 = ttg.memdesc_index %22[%c4_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %27, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %22[%c5_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %22[%c6_i32] : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<8x1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %30[%c0_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.memdesc_index %30[%c1_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %32, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %30[%c2_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %34 = ttg.memdesc_index %30[%c3_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %34, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %35 = ttg.memdesc_index %30[%c4_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %35, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %36 = ttg.memdesc_index %30[%c5_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %36, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %30[%c6_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.memdesc_index %30[%c7_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %38, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %39 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<8x1xi64, #shared, #smem, mutable>
    %40 = ttg.memdesc_index %39[%c0_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %40, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %41 = ttg.memdesc_index %39[%c1_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %41, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %42 = ttg.memdesc_index %39[%c2_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %42, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %43 = ttg.memdesc_index %39[%c3_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %43, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %44 = ttg.memdesc_index %39[%c4_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %44, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %45 = ttg.memdesc_index %39[%c5_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %45, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %46 = ttg.memdesc_index %39[%c6_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %46, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %47 = ttg.memdesc_index %39[%c7_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %47, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %48 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<8x1xi64, #shared, #smem, mutable>
    %49 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<8x1xi64, #shared, #smem, mutable>
    %50 = ttg.memdesc_index %48[%c0_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %50, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %51 = ttg.memdesc_index %49[%c0_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %51, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %52 = ttg.memdesc_index %48[%c1_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %52, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %53 = ttg.memdesc_index %49[%c1_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %53, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %54 = ttg.memdesc_index %48[%c2_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %54, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %55 = ttg.memdesc_index %49[%c2_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %55, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %56 = ttg.memdesc_index %48[%c3_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %56, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %57 = ttg.memdesc_index %49[%c3_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %57, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %58 = ttg.memdesc_index %48[%c4_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %58, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %59 = ttg.memdesc_index %49[%c4_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %59, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %60 = ttg.memdesc_index %48[%c5_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %60, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %61 = ttg.memdesc_index %49[%c5_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %61, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %62 = ttg.memdesc_index %48[%c6_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %62, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %63 = ttg.memdesc_index %49[%c6_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %63, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %64 = ttg.memdesc_index %48[%c7_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %64, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %65 = ttg.memdesc_index %49[%c7_i32] : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %65, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %66 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %67 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %68 = ttg.memdesc_index %66[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %68, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %69 = ttg.memdesc_index %67[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %69, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %70 = ttg.memdesc_index %66[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %70, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %71 = ttg.memdesc_index %67[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %71, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %72 = ttg.memdesc_index %66[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %72, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %73 = ttg.memdesc_index %67[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %73, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %74 = ttg.memdesc_index %66[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %74, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %75 = ttg.memdesc_index %67[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %75, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 8 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %76 = ttg.local_alloc {allocation.shareGroup = 0 : i32, buffer.copy = 8 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable>
    %77 = ttg.local_alloc {buffer.copy = 7 : i32, buffer.id = 2 : i32} : () -> !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable>
    %78 = ttg.local_alloc {buffer.copy = 6 : i32, buffer.id = 3 : i32} : () -> !ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable>
    %79 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%78, %7, %result, %77, %14, %22, %0, %30, %79, %arg2, %76, %arg0, %arg1, %39, %48, %49, %66, %67) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"]}
    default {
      %80:2 = scf.while (%arg4 = %true, %arg5 = %c0_i64, %arg6 = %c0_i64) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg4) {async_task_id = array<i32: 0>} %arg5, %arg6 : i64, i64
      } do {
      ^bb0(%arg4: i64, %arg5: i64):
        %81 = arith.divui %arg4, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %82 = arith.muli %81, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %83 = arith.subi %arg4, %82 {async_task_id = array<i32: 0>} : i64
        %84 = arith.trunci %83 {async_task_id = array<i32: 0>} : i64 to i32
        %85 = arith.andi %81, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %86 = arith.trunci %85 {async_task_id = array<i32: 0>} : i64 to i1
        %87 = ttg.memdesc_index %result[%84] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
        %88 = ttg.memdesc_index %30[%84] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %89 = arith.extui %86 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %88, %89 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %90 = ttng.tmem_subslice %87 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x32xf32, #tmem1, #ttng.tensor_memory, mutable, 128x64>
        %result_0 = ttng.tmem_load %90 : !ttg.memdesc<128x32xf32, #tmem1, #ttng.tensor_memory, mutable, 128x64> -> tensor<128x32xf32, #linear>
        %91 = ttng.tmem_subslice %87 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x32xf32, #tmem1, #ttng.tensor_memory, mutable, 128x64>
        %result_1 = ttng.tmem_load %91 : !ttg.memdesc<128x32xf32, #tmem1, #ttng.tensor_memory, mutable, 128x64> -> tensor<128x32xf32, #linear>
        %92 = ttg.memdesc_index %39[%84] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %92, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %93 = arith.truncf %result_0 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %94 = arith.divui %arg5, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %95 = arith.muli %94, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %96 = arith.subi %arg5, %95 {async_task_id = array<i32: 0>} : i64
        %97 = arith.trunci %96 {async_task_id = array<i32: 0>} : i64 to i32
        %98 = ttg.memdesc_index %76[%97] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %99 = arith.andi %94, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %100 = arith.trunci %99 {async_task_id = array<i32: 0>} : i64 to i1
        %101 = ttg.memdesc_index %49[%97] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %102 = arith.xori %100, %true : i1
        %103 = arith.extui %102 : i1 to i32
        ttng.wait_barrier %101, %103 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %93, %98 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %104 = ttg.memdesc_index %48[%97] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %104, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = arith.truncf %result_1 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %106 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %107 = arith.divui %106, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %108 = arith.muli %107, %c8_i64 {async_task_id = array<i32: 0>} : i64
        %109 = arith.subi %106, %108 {async_task_id = array<i32: 0>} : i64
        %110 = arith.trunci %109 {async_task_id = array<i32: 0>} : i64 to i32
        %111 = ttg.memdesc_index %76[%110] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %112 = arith.andi %107, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %113 = arith.trunci %112 {async_task_id = array<i32: 0>} : i64 to i1
        %114 = ttg.memdesc_index %49[%110] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %115 = arith.xori %113, %true : i1
        %116 = arith.extui %115 : i1 to i32
        ttng.wait_barrier %114, %116 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %105, %111 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %117 = ttg.memdesc_index %48[%110] {async_task_id = array<i32: 0>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %117, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = arith.addi %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %119 = arith.divui %arg4, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %120 = arith.muli %119, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %121 = arith.subi %arg4, %120 {async_task_id = array<i32: 0>} : i64
        %122 = arith.trunci %121 {async_task_id = array<i32: 0>} : i64 to i32
        %123 = arith.andi %119, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %124 = arith.trunci %123 {async_task_id = array<i32: 0>} : i64 to i1
        %125 = ttg.memdesc_index %79[%122] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %126 = ttg.memdesc_index %66[%122] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %127 = arith.extui %124 : i1 to i32
        ttng.wait_barrier %126, %127 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %128 = ttg.local_load %125 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
        %129 = ttg.memdesc_index %67[%122] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %129, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %130 = tt.unsplat %128 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked>
        %131 = arith.shrui %130, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %132 = arith.trunci %131 {async_task_id = array<i32: 0>} : i64 to i1
        %133 = arith.addi %arg4, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %132, %133, %118 : i1, i64, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg4: !ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable>, %arg5: !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, %arg6: !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable>, %arg8: !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c6_i64 = arith.constant {async_task_id = array<i32: 1>} 6 : i64
      %c7_i64 = arith.constant {async_task_id = array<i32: 1>} 7 : i64
      %c1_i64_1 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c8_i64_2 = arith.constant {async_task_id = array<i32: 1>} 8 : i64
      %c0_i64_3 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_4 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_5 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c1_i32_6 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %c4_i32_7 = arith.constant {async_task_id = array<i32: 1>} 4 : i32
      %true_8 = arith.constant {async_task_id = array<i32: 1>} true
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %80:2 = scf.while (%arg22 = %true_8, %arg23 = %c0_i64_3, %arg24 = %c0_i64_3) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 1>} %arg23, %arg24 : i64, i64
      } do {
      ^bb0(%arg22: i64, %arg23: i64):
        %81 = arith.divui %arg22, %c8_i64_2 {async_task_id = array<i32: 1>} : i64
        %82 = arith.muli %81, %c8_i64_2 {async_task_id = array<i32: 1>} : i64
        %83 = arith.subi %arg22, %82 {async_task_id = array<i32: 1>} : i64
        %84 = arith.trunci %83 {async_task_id = array<i32: 1>} : i64 to i32
        %85 = arith.andi %81, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        %86 = arith.trunci %85 {async_task_id = array<i32: 1>} : i64 to i1
        %87 = ttg.memdesc_index %arg17[%84] {async_task_id = array<i32: 1>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %88 = arith.xori %86, %true_8 : i1
        %89 = arith.extui %88 : i1 to i32
        ttng.wait_barrier %87, %89 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %90:2 = scf.for %arg24 = %c0_i32_5 to %c4_i32_7 step %c1_i32_6 iter_args(%arg25 = %false, %arg26 = %arg23) -> (i1, i64)  : i32 {
          %107 = arith.divui %arg26, %c7_i64 {async_task_id = array<i32: 1>} : i64
          %108 = arith.muli %107, %c7_i64 {async_task_id = array<i32: 1>} : i64
          %109 = arith.subi %arg26, %108 {async_task_id = array<i32: 1>} : i64
          %110 = arith.trunci %109 {async_task_id = array<i32: 1>} : i64 to i32
          %111 = arith.andi %107, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          %112 = arith.trunci %111 {async_task_id = array<i32: 1>} : i64 to i1
          %113 = arith.divui %arg26, %c6_i64 {async_task_id = array<i32: 1>} : i64
          %114 = arith.muli %113, %c6_i64 {async_task_id = array<i32: 1>} : i64
          %115 = arith.subi %arg26, %114 {async_task_id = array<i32: 1>} : i64
          %116 = arith.trunci %115 {async_task_id = array<i32: 1>} : i64 to i32
          %117 = arith.andi %113, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          %118 = arith.trunci %117 {async_task_id = array<i32: 1>} : i64 to i1
          %119 = ttg.memdesc_index %arg4[%116] {async_task_id = array<i32: 1>} : !ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared2, #smem, mutable>
          %120 = ttg.memdesc_index %arg5[%116] {async_task_id = array<i32: 1>} : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %121 = arith.extui %118 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %120, %121, %true_8 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %122 = ttg.memdesc_trans %119 {async_task_id = array<i32: 1>, order = array<i32: 1, 0>} : !ttg.memdesc<64x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared3, #smem, mutable>
          %123 = ttg.memdesc_index %arg6[%84] {async_task_id = array<i32: 1>} : !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
          %124 = ttg.memdesc_index %arg7[%110] {async_task_id = array<i32: 1>} : !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %125 = ttg.memdesc_index %arg8[%110] {async_task_id = array<i32: 1>} : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %126 = ttg.memdesc_index %arg9[%110] {async_task_id = array<i32: 1>} : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %127 = arith.extui %112 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %126, %127, %true_8 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %128 = ttg.memdesc_index %arg10[%116] {async_task_id = array<i32: 1>} : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %124, %122, %123, %arg25, %true_8, %125[%true_8], %128[%true_8] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>} : !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared3, #smem, mutable>, !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %129 = arith.addi %arg26, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_8, %129 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %91 = ttg.memdesc_index %arg11[%84] {async_task_id = array<i32: 1>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %91 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %92 = arith.divui %arg22, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %93 = arith.muli %92, %c4_i64_0 {async_task_id = array<i32: 1>} : i64
        %94 = arith.subi %arg22, %93 {async_task_id = array<i32: 1>} : i64
        %95 = arith.trunci %94 {async_task_id = array<i32: 1>} : i64 to i32
        %96 = arith.andi %92, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        %97 = arith.trunci %96 {async_task_id = array<i32: 1>} : i64 to i1
        %98 = ttg.memdesc_index %arg12[%95] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %99 = ttg.memdesc_index %arg20[%95] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %100 = arith.extui %97 : i1 to i32
        ttng.wait_barrier %99, %100 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %101 = ttg.local_load %98 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %102 = ttg.memdesc_index %arg21[%95] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %102, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = tt.unsplat %101 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked1>
        %104 = arith.shrui %103, %c63_i64_4 {async_task_id = array<i32: 1>} : i64
        %105 = arith.trunci %104 {async_task_id = array<i32: 1>} : i64 to i1
        %106 = arith.addi %arg22, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %105, %106, %90#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg4: !ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable>, %arg5: !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, %arg6: !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable>, %arg8: !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c512_i64 = arith.constant 512 : i64
      %c1_i32_0 = arith.constant 1 : i32
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c2_i64_2 = arith.constant {async_task_id = array<i32: 2>} 2 : i64
      %c8_i64_3 = arith.constant {async_task_id = array<i32: 2>} 8 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 2>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 2>} 2147483647 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 2>} 63 : i64
      %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
      %c8192_i32 = arith.constant {async_task_id = array<i32: 2>} 8192 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 2>} 64 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %true_6 = arith.constant {async_task_id = array<i32: 2>} true
      %c8_i32 = arith.constant {async_task_id = array<i32: 2>} 8 : i32
      %c1048576_i32 = arith.constant {async_task_id = array<i32: 2>} 1048576 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 2>} 256 : i32
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %80 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %80, %arg13, [%c32_i32, %c128_i32], [%c256_i32, %c1048576_i32], [%c512_i64], [%c1_i32_0, %c1_i32_0] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %80 : !tt.ptr<i8>
      %81 = ttng.reinterpret_tensor_descriptor %80 : !tt.ptr<i8> to !tt.tensordesc<128x32xbf16, #shared1>
      %82 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %83:3 = scf.while (%arg22 = %true_6, %arg23 = %82, %arg24 = %c0_i64_4, %arg25 = %c0_i64_4) : (i1, i32, i64, i64) -> (i32, i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 2>} %arg23, %arg24, %arg25 : i32, i64, i64
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64):
        %84 = arith.divsi %arg22, %c32_i32 {async_task_id = array<i32: 2>} : i32
        %85 = arith.muli %84, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %86 = arith.subi %c8192_i32, %85 {async_task_id = array<i32: 2>} : i32
        %87 = arith.minsi %86, %c8_i32 {async_task_id = array<i32: 2>} : i32
        %88 = arith.remsi %arg22, %87 {async_task_id = array<i32: 2>} : i32
        %89 = arith.addi %85, %88 {async_task_id = array<i32: 2>} : i32
        %90 = arith.remsi %arg22, %c32_i32 {async_task_id = array<i32: 2>} : i32
        %91 = arith.divsi %90, %87 {async_task_id = array<i32: 2>} : i32
        %92 = arith.muli %89, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %93 = arith.muli %91, %c64_i32 {async_task_id = array<i32: 2>} : i32
        %94 = arith.divui %arg24, %c8_i64_3 {async_task_id = array<i32: 2>} : i64
        %95 = arith.muli %94, %c8_i64_3 {async_task_id = array<i32: 2>} : i64
        %96 = arith.subi %arg24, %95 {async_task_id = array<i32: 2>} : i64
        %97 = arith.trunci %96 {async_task_id = array<i32: 2>} : i64 to i32
        %98 = arith.andi %94, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %99 = arith.trunci %98 {async_task_id = array<i32: 2>} : i64 to i1
        %100 = ttg.memdesc_index %arg14[%97] {async_task_id = array<i32: 2>} : !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %101 = ttg.memdesc_index %arg18[%97] {async_task_id = array<i32: 2>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %102 = arith.extui %99 : i1 to i32
        ttng.wait_barrier %101, %102 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = ttng.async_tma_copy_local_to_global %81[%92, %93] %100 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %104 = ttg.memdesc_index %arg19[%97] {async_task_id = array<i32: 2>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %105 = arith.addi %93, %c32_i32 {async_task_id = array<i32: 2>} : i32
        %106 = arith.addi %arg24, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %107 = arith.divui %106, %c8_i64_3 {async_task_id = array<i32: 2>} : i64
        %108 = arith.muli %107, %c8_i64_3 {async_task_id = array<i32: 2>} : i64
        %109 = arith.subi %106, %108 {async_task_id = array<i32: 2>} : i64
        %110 = arith.trunci %109 {async_task_id = array<i32: 2>} : i64 to i32
        %111 = arith.andi %107, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %112 = arith.trunci %111 {async_task_id = array<i32: 2>} : i64 to i1
        %113 = arith.addi %arg24, %c2_i64_2 {async_task_id = array<i32: 2>} : i64
        %114 = ttg.memdesc_index %arg14[%110] {async_task_id = array<i32: 2>} : !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %115 = ttg.memdesc_index %arg18[%110] {async_task_id = array<i32: 2>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = arith.extui %112 : i1 to i32
        ttng.wait_barrier %115, %116 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %117 = ttng.async_tma_copy_local_to_global %81[%92, %105] %114 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %103 , %104[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = ttg.memdesc_index %arg19[%110] {async_task_id = array<i32: 2>} : !ttg.memdesc<8x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %117 , %118[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %119 = arith.divui %arg23, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %120 = arith.muli %119, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %121 = arith.subi %arg23, %120 {async_task_id = array<i32: 2>} : i64
        %122 = arith.trunci %121 {async_task_id = array<i32: 2>} : i64 to i32
        %123 = arith.andi %119, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %124 = arith.trunci %123 {async_task_id = array<i32: 2>} : i64 to i1
        %125 = ttg.memdesc_index %arg12[%122] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %126 = ttg.memdesc_index %arg20[%122] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %127 = arith.extui %124 : i1 to i32
        ttng.wait_barrier %126, %127 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %128 = ttg.local_load %125 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %129 = ttg.memdesc_index %arg21[%122] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %129, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %130 = tt.unsplat %128 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked1>
        %131 = arith.shrui %130, %c63_i64_5 {async_task_id = array<i32: 2>} : i64
        %132 = arith.trunci %131 {async_task_id = array<i32: 2>} : i64 to i1
        %133 = arith.andi %130, %c2147483647_i64 {async_task_id = array<i32: 2>} : i64
        %134 = arith.trunci %133 {async_task_id = array<i32: 2>} : i64 to i32
        %135 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %132, %134, %135, %113 : i1, i32, i64, i64
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.async_tma_store_wait {async_task_id = array<i32: 2>, pendings = 0 : i32}
      ttg.warp_return
    }
    partition2(%arg4: !ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable>, %arg5: !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, %arg6: !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable>, %arg7: !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable>, %arg8: !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c512_i64 = arith.constant 512 : i64
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c6_i64 = arith.constant {async_task_id = array<i32: 3>} 6 : i64
      %c7_i64 = arith.constant {async_task_id = array<i32: 3>} 7 : i64
      %c0_i64_1 = arith.constant {async_task_id = array<i32: 3>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 3>} 2147483647 : i64
      %c63_i64_2 = arith.constant {async_task_id = array<i32: 3>} 63 : i64
      %c32_i32 = arith.constant {async_task_id = array<i32: 3>} 32 : i32
      %c0_i32_3 = arith.constant {async_task_id = array<i32: 3>} 0 : i32
      %c1_i32_4 = arith.constant {async_task_id = array<i32: 3>} 1 : i32
      %c8192_i32 = arith.constant {async_task_id = array<i32: 3>} 8192 : i32
      %c4_i32_5 = arith.constant {async_task_id = array<i32: 3>} 4 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 3>} 64 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 3>} 128 : i32
      %true_6 = arith.constant {async_task_id = array<i32: 3>} true
      %c8_i32 = arith.constant {async_task_id = array<i32: 3>} 8 : i32
      %c1048576_i32 = arith.constant {async_task_id = array<i32: 3>} 1048576 : i32
      %c256_i32 = arith.constant {async_task_id = array<i32: 3>} 256 : i32
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 3>} 1 : i64
      %80 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %80, %arg15, [%c64_i32, %c128_i32], [%c256_i32, %c1048576_i32], [%c512_i64], [%c1_i32_4, %c1_i32_4] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %81 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %81, %arg16, [%c64_i32, %c64_i32], [%c256_i32, %c256_i32], [%c512_i64], [%c1_i32_4, %c1_i32_4] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %80 : !tt.ptr<i8>
      %82 = ttng.reinterpret_tensor_descriptor %80 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared2>
      ttng.tensormap_fenceproxy_acquire %81 : !tt.ptr<i8>
      %83 = ttng.reinterpret_tensor_descriptor %81 : !tt.ptr<i8> to !tt.tensordesc<64x64xbf16, #shared2>
      %84 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %85 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
      %86 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      %87 = ttg.memdesc_index %86[%c0_i32_3] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.init_barrier %87, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %88:4 = scf.while (%arg22 = %true_6, %arg23 = %84, %arg24 = %c0_i64_1, %arg25 = %c0_i64_1, %arg26 = %c0_i32_3) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg22) {async_task_id = array<i32: 3>} %arg23, %arg24, %arg25, %arg26 : i32, i64, i64, i32
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64, %arg25: i32):
        ttng.barrier_expect %87, 16, %true_6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %85, %87 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %89 = arith.divsi %arg22, %c32_i32 {async_task_id = array<i32: 3>} : i32
        %90 = arith.muli %89, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %91 = arith.subi %c8192_i32, %90 {async_task_id = array<i32: 3>} : i32
        %92 = arith.minsi %91, %c8_i32 {async_task_id = array<i32: 3>} : i32
        %93 = arith.remsi %arg22, %92 {async_task_id = array<i32: 3>} : i32
        %94 = arith.addi %90, %93 {async_task_id = array<i32: 3>} : i32
        %95 = arith.remsi %arg22, %c32_i32 {async_task_id = array<i32: 3>} : i32
        %96 = arith.divsi %95, %92 {async_task_id = array<i32: 3>} : i32
        %97 = arith.muli %94, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %98 = arith.muli %96, %c64_i32 {async_task_id = array<i32: 3>} : i32
        %99 = scf.for %arg26 = %c0_i32_3 to %c4_i32_5 step %c1_i32_4 iter_args(%arg27 = %arg24) -> (i64)  : i32 {
          %127 = arith.muli %arg26, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %128 = arith.divui %arg27, %c7_i64 {async_task_id = array<i32: 3>} : i64
          %129 = arith.muli %128, %c7_i64 {async_task_id = array<i32: 3>} : i64
          %130 = arith.subi %arg27, %129 {async_task_id = array<i32: 3>} : i64
          %131 = arith.trunci %130 {async_task_id = array<i32: 3>} : i64 to i32
          %132 = arith.andi %128, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          %133 = arith.trunci %132 {async_task_id = array<i32: 3>} : i64 to i1
          %134 = ttg.memdesc_index %arg8[%131] {async_task_id = array<i32: 3>} : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %135 = arith.xori %133, %true_6 {async_task_id = array<i32: 3>} : i1
          %136 = arith.extui %135 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %134, %136 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 2>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %137 = ttg.memdesc_index %arg9[%131] {async_task_id = array<i32: 3>} : !ttg.memdesc<7x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %137, 16384 {async_task_id = array<i32: 3>}, %true_6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %138 = ttg.memdesc_index %arg7[%131] {async_task_id = array<i32: 3>} : !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %82[%97, %127] %138, %137, %true_6 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %139 = arith.divui %arg27, %c6_i64 {async_task_id = array<i32: 3>} : i64
          %140 = arith.muli %139, %c6_i64 {async_task_id = array<i32: 3>} : i64
          %141 = arith.subi %arg27, %140 {async_task_id = array<i32: 3>} : i64
          %142 = arith.trunci %141 {async_task_id = array<i32: 3>} : i64 to i32
          %143 = arith.andi %139, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          %144 = arith.trunci %143 {async_task_id = array<i32: 3>} : i64 to i1
          %145 = ttg.memdesc_index %arg10[%142] {async_task_id = array<i32: 3>} : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %146 = arith.xori %144, %true_6 {async_task_id = array<i32: 3>} : i1
          %147 = arith.extui %146 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %145, %147 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 3>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %148 = ttg.memdesc_index %arg5[%142] {async_task_id = array<i32: 3>} : !ttg.memdesc<6x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %148, 8192 {async_task_id = array<i32: 3>}, %true_6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %149 = ttg.memdesc_index %arg4[%142] {async_task_id = array<i32: 3>} : !ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %83[%98, %127] %149, %148, %true_6 {async_task_id = array<i32: 3>} : !tt.tensordesc<64x64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared2, #smem, mutable>
          %150 = arith.addi %arg27, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %150 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        ttng.wait_barrier %87, %arg25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %100 = ttng.clc_load_result %85 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %101 = ttng.clc_is_canceled %100 : i128 -> i1
        %102 = ttng.clc_get_program_id %100, x : i128 -> i32
        %103 = arith.extui %101 {async_task_id = array<i32: 3>} : i1 to i64
        %104 = arith.shli %103, %c63_i64_2 {async_task_id = array<i32: 3>} : i64
        %105 = arith.extui %102 {async_task_id = array<i32: 3>} : i32 to i64
        %106 = arith.ori %104, %105 {async_task_id = array<i32: 3>} : i64
        %107 = tt.splat %106 {async_task_id = array<i32: 3>} : i64 -> tensor<1xi64, #blocked1>
        %108 = arith.divui %arg23, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %109 = arith.muli %108, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %110 = arith.subi %arg23, %109 {async_task_id = array<i32: 3>} : i64
        %111 = arith.trunci %110 {async_task_id = array<i32: 3>} : i64 to i32
        %112 = ttg.memdesc_index %arg12[%111] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %113 = arith.andi %108, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %114 = arith.trunci %113 {async_task_id = array<i32: 3>} : i64 to i1
        %115 = ttg.memdesc_index %arg21[%111] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = arith.xori %114, %true_6 : i1
        %117 = arith.extui %116 : i1 to i32
        ttng.wait_barrier %115, %117 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %107, %112 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = ttg.memdesc_index %arg20[%111] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %118, 1 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %119 = ttg.local_load %112 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %120 = tt.unsplat %119 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1>
        %121 = arith.shrui %120, %c63_i64_2 {async_task_id = array<i32: 3>} : i64
        %122 = arith.trunci %121 {async_task_id = array<i32: 3>} : i64 to i1
        %123 = arith.andi %120, %c2147483647_i64 {async_task_id = array<i32: 3>} : i64
        %124 = arith.trunci %123 {async_task_id = array<i32: 3>} : i64 to i32
        %125 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %126 = arith.xori %arg25, %c1_i32_4 : i32
        scf.yield {async_task_id = array<i32: 3>} %122, %124, %125, %99, %126 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 3>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.inval_barrier %87 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.local_dealloc %86 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<6x64x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, !ttg.memdesc<8x128x64xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<7x128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, !ttg.memdesc<7x1xi64, #shared, #smem, mutable>, !ttg.memdesc<6x1xi64, #shared, #smem, mutable>, !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<8x128x32xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, !ttg.memdesc<8x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) -> ()
    ttng.inval_barrier %8 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %9 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %10 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %11 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %12 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %13 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %15 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %16 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %17 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %18 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %20 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %21 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %26 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %27 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %2 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %4 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %6 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %32 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %34 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %35 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %38 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %40 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %41 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %42 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %43 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %44 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %45 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %46 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %47 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %50 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %52 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %54 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %56 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %58 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %60 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %62 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %64 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %51 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %53 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %55 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %57 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %59 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %61 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %63 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %65 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %68 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %70 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %72 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %74 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %69 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %71 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %73 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %75 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// A 128x128 accumulator: exactly 128 registers per thread, not above the threshold (4 accumulator buffers, 3-slot staging ring).
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
#tmem2 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 32, colStride = 1>
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func public @triton_blackwell_ws_persistent_tma(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: !tt.ptr<i8> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %c2_i64 = arith.constant {async_task_id = array<i32: 0>} 2 : i64
    %c3_i64 = arith.constant {async_task_id = array<i32: 0>} 3 : i64
    %c1_i64 = arith.constant {async_task_id = array<i32: 0>} 1 : i64
    %c4_i64 = arith.constant {async_task_id = array<i32: 0>} 4 : i64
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
    %16 = ttg.local_alloc {alignment = 8 : i32, ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %17 = ttg.memdesc_index %16[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %17, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %18 = ttg.memdesc_index %16[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %18, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %19 = ttg.memdesc_index %16[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %19, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %20 = ttg.memdesc_index %16[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %20, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %21 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %22 = ttg.memdesc_index %21[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %22, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %23 = ttg.memdesc_index %21[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %23, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %24 = ttg.memdesc_index %21[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %24, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %25 = ttg.memdesc_index %21[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %25, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %26 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %27 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<3x1xi64, #shared, #smem, mutable>
    %28 = ttg.memdesc_index %26[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %28, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %29 = ttg.memdesc_index %27[%c0_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %29, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %30 = ttg.memdesc_index %26[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %30, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %31 = ttg.memdesc_index %27[%c1_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %31, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %32 = ttg.memdesc_index %26[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %32, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %33 = ttg.memdesc_index %27[%c2_i32] : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %33, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %34 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %35 = ttg.local_alloc {ttg.ws_generated_barrier} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    %36 = ttg.memdesc_index %34[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %36, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %37 = ttg.memdesc_index %35[%c0_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %37, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %38 = ttg.memdesc_index %34[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %38, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %39 = ttg.memdesc_index %35[%c1_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %39, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %40 = ttg.memdesc_index %34[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %40, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %41 = ttg.memdesc_index %35[%c2_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %41, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %42 = ttg.memdesc_index %34[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %42, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    %43 = ttg.memdesc_index %35[%c3_i32] : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.init_barrier %43, 3 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttg.barrier local
    %result = ttng.tmem_alloc {buffer.copy = 4 : i32, buffer.id = 7 : i32} : () -> !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %44 = ttg.local_alloc {allocation.shareGroup = 0 : i32, buffer.copy = 3 : i32, buffer.id = 0 : i32, buffer.tmaStaging = 1 : i32} : () -> !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable>
    %45 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 4 : i32} : () -> !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>
    %46 = ttg.local_alloc {buffer.copy = 3 : i32, buffer.id = 5 : i32} : () -> !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable>
    %47 = ttg.local_alloc {buffer.copy = 4 : i32, buffer.id = 6 : i32} : () -> !ttg.memdesc<4x1xi64, #shared, #smem, mutable>
    ttg.warp_specialize(%result, %45, %46, %8, %12, %0, %4, %16, %47, %arg2, %44, %arg0, %arg1, %21, %26, %27, %34, %35) attributes {requestedRegisters = array<i32: 24, 24, 24>, ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"]}
    default {
      %48:2 = scf.while (%arg4 = %true, %arg5 = %c0_i64, %arg6 = %c0_i64) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg4) {async_task_id = array<i32: 0>} %arg5, %arg6 : i64, i64
      } do {
      ^bb0(%arg4: i64, %arg5: i64):
        %49 = arith.divui %arg4, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %50 = arith.muli %49, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %51 = arith.subi %arg4, %50 {async_task_id = array<i32: 0>} : i64
        %52 = arith.trunci %51 {async_task_id = array<i32: 0>} : i64 to i32
        %53 = arith.andi %49, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %54 = arith.trunci %53 {async_task_id = array<i32: 0>} : i64 to i1
        %55 = ttg.memdesc_index %result[%52] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        %56 = ttg.memdesc_index %16[%52] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %57 = arith.extui %54 {async_task_id = array<i32: 0>} : i1 to i32
        ttng.wait_barrier %56, %57 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, direction = "forward", dstTask = 1 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %58 = ttng.tmem_subslice %55 {offset = 0 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable, 128x128>
        %59 = ttng.tmem_subslice %58 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable, 128x128> -> !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128>
        %result_0 = ttng.tmem_load %59 : !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x32xf32, #linear>
        %60 = ttng.tmem_subslice %58 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable, 128x128> -> !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128>
        %result_1 = ttng.tmem_load %60 : !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x32xf32, #linear>
        %61 = ttng.tmem_subslice %55 {offset = 64 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable, 128x128>
        %62 = ttng.tmem_subslice %61 {offset = 0 : i32} : !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable, 128x128> -> !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128>
        %result_2 = ttng.tmem_load %62 : !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x32xf32, #linear>
        %63 = ttng.tmem_subslice %61 {offset = 32 : i32} : !ttg.memdesc<128x64xf32, #tmem1, #ttng.tensor_memory, mutable, 128x128> -> !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128>
        %result_3 = ttng.tmem_load %63 : !ttg.memdesc<128x32xf32, #tmem2, #ttng.tensor_memory, mutable, 128x128> -> tensor<128x32xf32, #linear>
        %64 = ttg.memdesc_index %21[%52] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %64, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 1 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %65 = arith.truncf %result_0 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %66 = arith.divui %arg5, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %67 = arith.muli %66, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %68 = arith.subi %arg5, %67 {async_task_id = array<i32: 0>} : i64
        %69 = arith.trunci %68 {async_task_id = array<i32: 0>} : i64 to i32
        %70 = ttg.memdesc_index %44[%69] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %71 = arith.andi %66, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %72 = arith.trunci %71 {async_task_id = array<i32: 0>} : i64 to i1
        %73 = ttg.memdesc_index %27[%69] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %74 = arith.xori %72, %true : i1
        %75 = arith.extui %74 : i1 to i32
        ttng.wait_barrier %73, %75 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %65, %70 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %76 = ttg.memdesc_index %26[%69] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %76, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %77 = arith.truncf %result_1 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %78 = arith.addi %arg5, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %79 = arith.divui %78, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %80 = arith.muli %79, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %81 = arith.subi %78, %80 {async_task_id = array<i32: 0>} : i64
        %82 = arith.trunci %81 {async_task_id = array<i32: 0>} : i64 to i32
        %83 = ttg.memdesc_index %44[%82] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %84 = arith.andi %79, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %85 = arith.trunci %84 {async_task_id = array<i32: 0>} : i64 to i1
        %86 = ttg.memdesc_index %27[%82] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %87 = arith.xori %85, %true : i1
        %88 = arith.extui %87 : i1 to i32
        ttng.wait_barrier %86, %88 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %77, %83 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %89 = ttg.memdesc_index %26[%82] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %89, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %90 = arith.truncf %result_2 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %91 = arith.addi %arg5, %c2_i64 {async_task_id = array<i32: 0>} : i64
        %92 = arith.divui %91, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %93 = arith.muli %92, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %94 = arith.subi %91, %93 {async_task_id = array<i32: 0>} : i64
        %95 = arith.trunci %94 {async_task_id = array<i32: 0>} : i64 to i32
        %96 = ttg.memdesc_index %44[%95] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %97 = arith.andi %92, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %98 = arith.trunci %97 {async_task_id = array<i32: 0>} : i64 to i1
        %99 = ttg.memdesc_index %27[%95] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %100 = arith.xori %98, %true : i1
        %101 = arith.extui %100 : i1 to i32
        ttng.wait_barrier %99, %101 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %90, %96 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %102 = ttg.memdesc_index %26[%95] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %102, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %103 = arith.truncf %result_3 {async_task_id = array<i32: 0>} : tensor<128x32xf32, #linear> to tensor<128x32xbf16, #linear>
        %104 = arith.addi %arg5, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %105 = arith.divui %104, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %106 = arith.muli %105, %c3_i64 {async_task_id = array<i32: 0>} : i64
        %107 = arith.subi %104, %106 {async_task_id = array<i32: 0>} : i64
        %108 = arith.trunci %107 {async_task_id = array<i32: 0>} : i64 to i32
        %109 = ttg.memdesc_index %44[%108] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %110 = arith.andi %105, %c1_i64 {async_task_id = array<i32: 0>} : i64
        %111 = arith.trunci %110 {async_task_id = array<i32: 0>} : i64 to i1
        %112 = ttg.memdesc_index %27[%108] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %113 = arith.xori %111, %true : i1
        %114 = arith.extui %113 : i1 to i32
        ttng.wait_barrier %112, %114 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %103, %109 {async_task_id = array<i32: 0>} : tensor<128x32xbf16, #linear> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %115 = ttg.memdesc_index %26[%108] {async_task_id = array<i32: 0>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %115, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 2 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %116 = arith.addi %arg5, %c4_i64 {async_task_id = array<i32: 0>} : i64
        %117 = ttg.memdesc_index %47[%52] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %118 = ttg.memdesc_index %34[%52] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %119 = arith.extui %54 : i1 to i32
        ttng.wait_barrier %118, %119 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = ttg.local_load %117 {async_task_id = array<i32: 0>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked>
        %121 = ttg.memdesc_index %35[%52] {async_task_id = array<i32: 0>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %121, 1 {async_task_id = array<i32: 0>, constraints = {WSBarrier = {channelGraph = array<i32: 1, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %122 = tt.unsplat %120 {async_task_id = array<i32: 0>} : tensor<1xi64, #blocked>
        %123 = arith.shrui %122, %c63_i64 {async_task_id = array<i32: 0>} : i64
        %124 = arith.trunci %123 {async_task_id = array<i32: 0>} : i64 to i1
        %125 = arith.addi %arg4, %c1_i64 {async_task_id = array<i32: 0>} : i64
        scf.yield {async_task_id = array<i32: 0>} %124, %125, %116 : i1, i64, i64
      } attributes {async_task_id = array<i32: 0>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_yield
    }
    partition0(%arg4: !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c3_i64_0 = arith.constant {async_task_id = array<i32: 1>} 3 : i64
      %c1_i64_1 = arith.constant {async_task_id = array<i32: 1>} 1 : i64
      %c4_i64_2 = arith.constant {async_task_id = array<i32: 1>} 4 : i64
      %c0_i64_3 = arith.constant {async_task_id = array<i32: 1>} 0 : i64
      %c63_i64_4 = arith.constant {async_task_id = array<i32: 1>} 63 : i64
      %c0_i32_5 = arith.constant {async_task_id = array<i32: 1>} 0 : i32
      %c206_i32 = arith.constant {async_task_id = array<i32: 1>} 206 : i32
      %true_6 = arith.constant {async_task_id = array<i32: 1>} true
      %c1_i32_7 = arith.constant {async_task_id = array<i32: 1>} 1 : i32
      %false = arith.constant {async_task_id = array<i32: 1>} false
      %48:2 = scf.while (%arg22 = %true_6, %arg23 = %c0_i64_3, %arg24 = %c0_i64_3) : (i1, i64, i64) -> (i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 1>} %arg23, %arg24 : i64, i64
      } do {
      ^bb0(%arg22: i64, %arg23: i64):
        %49 = arith.divui %arg22, %c4_i64_2 {async_task_id = array<i32: 1>} : i64
        %50 = arith.muli %49, %c4_i64_2 {async_task_id = array<i32: 1>} : i64
        %51 = arith.subi %arg22, %50 {async_task_id = array<i32: 1>} : i64
        %52 = arith.trunci %51 {async_task_id = array<i32: 1>} : i64 to i32
        %53 = arith.andi %49, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        %54 = arith.trunci %53 {async_task_id = array<i32: 1>} : i64 to i1
        %55 = ttg.memdesc_index %arg17[%52] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %56 = arith.xori %54, %true_6 : i1
        %57 = arith.extui %56 : i1 to i32
        ttng.wait_barrier %55, %57 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 7>, maxRegionId = 6 : i32, minRegionId = 5 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %58:2 = scf.for %arg24 = %c0_i32_5 to %c206_i32 step %c1_i32_7 iter_args(%arg25 = %false, %arg26 = %arg23) -> (i1, i64)  : i32 {
          %69 = arith.divui %arg26, %c3_i64_0 {async_task_id = array<i32: 1>} : i64
          %70 = arith.muli %69, %c3_i64_0 {async_task_id = array<i32: 1>} : i64
          %71 = arith.subi %arg26, %70 {async_task_id = array<i32: 1>} : i64
          %72 = arith.trunci %71 {async_task_id = array<i32: 1>} : i64 to i32
          %73 = arith.andi %69, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          %74 = arith.trunci %73 {async_task_id = array<i32: 1>} : i64 to i1
          %75 = ttg.memdesc_index %arg4[%52] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
          %76 = ttg.memdesc_index %arg5[%72] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %77 = ttg.memdesc_index %arg6[%72] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x128xbf16, #shared2, #smem, mutable>
          %78 = ttg.memdesc_index %arg7[%72] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %79 = ttg.memdesc_index %arg8[%72] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %80 = arith.extui %74 {async_task_id = array<i32: 1>} : i1 to i32
          ttng.wait_barrier %79, %80, %true_6 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %81 = ttg.memdesc_index %arg9[%72] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %82 = ttg.memdesc_index %arg10[%72] {async_task_id = array<i32: 1>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %82, %80, %true_6 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, direction = "forward", dstTask = 3 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 1 : i32, minRegionId = 1 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.tc_gen5_mma %76, %77, %75, %arg25, %true_6, %78[%true_6], %81[%true_6] {async_task_id = array<i32: 1>, is_async, tmem.start = array<i32: 0>} : !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<64x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %83 = arith.addi %arg26, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
          scf.yield {async_task_id = array<i32: 1>} %true_6, %83 : i1, i64
        } {async_task_id = array<i32: 1>, tt.warp_specialize}
        %59 = ttg.memdesc_index %arg11[%52] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.tc_gen5_commit %59 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %60 = ttg.memdesc_index %arg12[%52] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %61 = ttg.memdesc_index %arg20[%52] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %62 = arith.extui %54 : i1 to i32
        ttng.wait_barrier %61, %62 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %63 = ttg.local_load %60 {async_task_id = array<i32: 1>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %64 = ttg.memdesc_index %arg21[%52] {async_task_id = array<i32: 1>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %64, 1 {async_task_id = array<i32: 1>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 2, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %65 = tt.unsplat %63 {async_task_id = array<i32: 1>} : tensor<1xi64, #blocked1>
        %66 = arith.shrui %65, %c63_i64_4 {async_task_id = array<i32: 1>} : i64
        %67 = arith.trunci %66 {async_task_id = array<i32: 1>} : i64 to i1
        %68 = arith.addi %arg22, %c1_i64_1 {async_task_id = array<i32: 1>} : i64
        scf.yield {async_task_id = array<i32: 1>} %67, %68, %58#1 : i1, i64, i64
      } attributes {async_task_id = array<i32: 1>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttg.warp_return
    }
    partition1(%arg4: !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c14848_i64 = arith.constant 14848 : i64
      %c1_i32_0 = arith.constant 1 : i32
      %c4_i64_1 = arith.constant {async_task_id = array<i32: 2>} 4 : i64
      %c2_i64_2 = arith.constant {async_task_id = array<i32: 2>} 2 : i64
      %c3_i64_3 = arith.constant {async_task_id = array<i32: 2>} 3 : i64
      %c0_i64_4 = arith.constant {async_task_id = array<i32: 2>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 2>} 2147483647 : i64
      %c63_i64_5 = arith.constant {async_task_id = array<i32: 2>} 63 : i64
      %c32_i32 = arith.constant {async_task_id = array<i32: 2>} 32 : i32
      %c96_i32 = arith.constant {async_task_id = array<i32: 2>} 96 : i32
      %c928_i32 = arith.constant {async_task_id = array<i32: 2>} 928 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 2>} 64 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 2>} 128 : i32
      %true_6 = arith.constant {async_task_id = array<i32: 2>} true
      %c16_i32 = arith.constant {async_task_id = array<i32: 2>} 16 : i32
      %c4096_i32 = arith.constant {async_task_id = array<i32: 2>} 4096 : i32
      %c7424_i32 = arith.constant {async_task_id = array<i32: 2>} 7424 : i32
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 2>} 1 : i64
      %48 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %48, %arg13, [%c32_i32, %c128_i32], [%c7424_i32, %c4096_i32], [%c14848_i64], [%c1_i32_0, %c1_i32_0] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 2 : i32} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %48 : !tt.ptr<i8>
      %49 = ttng.reinterpret_tensor_descriptor %48 : !tt.ptr<i8> to !tt.tensordesc<128x32xbf16, #shared1>
      %50 = tt.get_program_id x {async_task_id = array<i32: 2>} : i32
      %51:3 = scf.while (%arg22 = %true_6, %arg23 = %50, %arg24 = %c0_i64_4, %arg25 = %c0_i64_4) : (i1, i32, i64, i64) -> (i32, i64, i64) {
        scf.condition(%arg22) {async_task_id = array<i32: 2>} %arg23, %arg24, %arg25 : i32, i64, i64
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64):
        %52 = arith.divsi %arg22, %c928_i32 {async_task_id = array<i32: 2>} : i32
        %53 = arith.muli %52, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %54 = arith.subi %c32_i32, %53 {async_task_id = array<i32: 2>} : i32
        %55 = arith.minsi %54, %c16_i32 {async_task_id = array<i32: 2>} : i32
        %56 = arith.remsi %arg22, %55 {async_task_id = array<i32: 2>} : i32
        %57 = arith.addi %53, %56 {async_task_id = array<i32: 2>} : i32
        %58 = arith.remsi %arg22, %c928_i32 {async_task_id = array<i32: 2>} : i32
        %59 = arith.divsi %58, %55 {async_task_id = array<i32: 2>} : i32
        %60 = arith.muli %57, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %61 = arith.muli %59, %c128_i32 {async_task_id = array<i32: 2>} : i32
        %62 = arith.divui %arg24, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %63 = arith.muli %62, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %64 = arith.subi %arg24, %63 {async_task_id = array<i32: 2>} : i64
        %65 = arith.trunci %64 {async_task_id = array<i32: 2>} : i64 to i32
        %66 = arith.andi %62, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %67 = arith.trunci %66 {async_task_id = array<i32: 2>} : i64 to i1
        %68 = ttg.memdesc_index %arg14[%65] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %69 = ttg.memdesc_index %arg18[%65] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %70 = arith.extui %67 : i1 to i32
        ttng.wait_barrier %69, %70 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %71 = ttng.async_tma_copy_local_to_global %49[%60, %61] %68 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %72 = ttg.memdesc_index %arg19[%65] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %73 = arith.addi %61, %c32_i32 {async_task_id = array<i32: 2>} : i32
        %74 = arith.addi %arg24, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %75 = arith.divui %74, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %76 = arith.muli %75, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %77 = arith.subi %74, %76 {async_task_id = array<i32: 2>} : i64
        %78 = arith.trunci %77 {async_task_id = array<i32: 2>} : i64 to i32
        %79 = arith.andi %75, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %80 = arith.trunci %79 {async_task_id = array<i32: 2>} : i64 to i1
        %81 = ttg.memdesc_index %arg14[%78] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %82 = ttg.memdesc_index %arg18[%78] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %83 = arith.extui %80 : i1 to i32
        ttng.wait_barrier %82, %83 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %84 = ttng.async_tma_copy_local_to_global %49[%60, %73] %81 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %85 = ttg.memdesc_index %arg19[%78] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %86 = arith.addi %61, %c64_i32 {async_task_id = array<i32: 2>} : i32
        %87 = arith.addi %arg24, %c2_i64_2 {async_task_id = array<i32: 2>} : i64
        %88 = arith.divui %87, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %89 = arith.muli %88, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %90 = arith.subi %87, %89 {async_task_id = array<i32: 2>} : i64
        %91 = arith.trunci %90 {async_task_id = array<i32: 2>} : i64 to i32
        %92 = arith.andi %88, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %93 = arith.trunci %92 {async_task_id = array<i32: 2>} : i64 to i1
        %94 = ttg.memdesc_index %arg14[%91] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %95 = ttg.memdesc_index %arg18[%91] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %96 = arith.extui %93 : i1 to i32
        ttng.wait_barrier %95, %96 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %97 = ttng.async_tma_copy_local_to_global %49[%60, %86] %94 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        %98 = ttg.memdesc_index %arg19[%91] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %99 = arith.addi %61, %c96_i32 {async_task_id = array<i32: 2>} : i32
        %100 = arith.addi %arg24, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %101 = arith.divui %100, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %102 = arith.muli %101, %c3_i64_3 {async_task_id = array<i32: 2>} : i64
        %103 = arith.subi %100, %102 {async_task_id = array<i32: 2>} : i64
        %104 = arith.trunci %103 {async_task_id = array<i32: 2>} : i64 to i32
        %105 = arith.andi %101, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %106 = arith.trunci %105 {async_task_id = array<i32: 2>} : i64 to i1
        %107 = arith.addi %arg24, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %108 = ttg.memdesc_index %arg14[%104] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable> -> !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable>
        %109 = ttg.memdesc_index %arg18[%104] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %110 = arith.extui %106 : i1 to i32
        ttng.async_tma_store_token_wait %71 , %72[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.wait_barrier %109, %110 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 0 : i32, guardedBufferIds = array<i32: 0>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %111 = ttng.async_tma_copy_local_to_global %49[%60, %99] %108 {async_task_id = array<i32: 2>} : !tt.tensordesc<128x32xbf16, #shared1>, !ttg.memdesc<128x32xbf16, #shared1, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %84 , %85[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %97 , %98[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %112 = ttg.memdesc_index %arg19[%104] {async_task_id = array<i32: 2>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.async_tma_store_token_wait %111 , %112[%true_6]  {async_task_id = array<i32: 2>} : !ttg.async.token, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %113 = arith.divui %arg23, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %114 = arith.muli %113, %c4_i64_1 {async_task_id = array<i32: 2>} : i64
        %115 = arith.subi %arg23, %114 {async_task_id = array<i32: 2>} : i64
        %116 = arith.trunci %115 {async_task_id = array<i32: 2>} : i64 to i32
        %117 = arith.andi %113, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        %118 = arith.trunci %117 {async_task_id = array<i32: 2>} : i64 to i1
        %119 = ttg.memdesc_index %arg12[%116] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %120 = ttg.memdesc_index %arg20[%116] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %121 = arith.extui %118 : i1 to i32
        ttng.wait_barrier %120, %121 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %122 = ttg.local_load %119 {async_task_id = array<i32: 2>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %123 = ttg.memdesc_index %arg21[%116] {async_task_id = array<i32: 2>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %123, 1 {async_task_id = array<i32: 2>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 3>, dstTask = 3 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %124 = tt.unsplat %122 {async_task_id = array<i32: 2>} : tensor<1xi64, #blocked1>
        %125 = arith.shrui %124, %c63_i64_5 {async_task_id = array<i32: 2>} : i64
        %126 = arith.trunci %125 {async_task_id = array<i32: 2>} : i64 to i1
        %127 = arith.andi %124, %c2147483647_i64 {async_task_id = array<i32: 2>} : i64
        %128 = arith.trunci %127 {async_task_id = array<i32: 2>} : i64 to i32
        %129 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 2>} : i64
        scf.yield {async_task_id = array<i32: 2>} %126, %128, %129, %107 : i1, i32, i64, i64
      } attributes {async_task_id = array<i32: 2>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.async_tma_store_wait {async_task_id = array<i32: 2>, pendings = 0 : i32}
      ttg.warp_return
    }
    partition2(%arg4: !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %arg5: !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, %arg6: !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable>, %arg7: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg8: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg9: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg10: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg11: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg12: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg13: !tt.ptr<bf16>, %arg14: !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable>, %arg15: !tt.ptr<bf16>, %arg16: !tt.ptr<bf16>, %arg17: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg18: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg19: !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, %arg20: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, %arg21: !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) num_warps(1) {
      %c14848_i64 = arith.constant 14848 : i64
      %c26368_i64 = arith.constant 26368 : i64
      %c4_i64_0 = arith.constant {async_task_id = array<i32: 3>} 4 : i64
      %c3_i64_1 = arith.constant {async_task_id = array<i32: 3>} 3 : i64
      %c0_i64_2 = arith.constant {async_task_id = array<i32: 3>} 0 : i64
      %c2147483647_i64 = arith.constant {async_task_id = array<i32: 3>} 2147483647 : i64
      %c63_i64_3 = arith.constant {async_task_id = array<i32: 3>} 63 : i64
      %c32_i32 = arith.constant {async_task_id = array<i32: 3>} 32 : i32
      %c0_i32_4 = arith.constant {async_task_id = array<i32: 3>} 0 : i32
      %c206_i32 = arith.constant {async_task_id = array<i32: 3>} 206 : i32
      %c928_i32 = arith.constant {async_task_id = array<i32: 3>} 928 : i32
      %c64_i32 = arith.constant {async_task_id = array<i32: 3>} 64 : i32
      %c128_i32 = arith.constant {async_task_id = array<i32: 3>} 128 : i32
      %true_5 = arith.constant {async_task_id = array<i32: 3>} true
      %c16_i32 = arith.constant {async_task_id = array<i32: 3>} 16 : i32
      %c1_i32_6 = arith.constant {async_task_id = array<i32: 3>} 1 : i32
      %c13184_i32 = arith.constant {async_task_id = array<i32: 3>} 13184 : i32
      %c4096_i32 = arith.constant {async_task_id = array<i32: 3>} 4096 : i32
      %c7424_i32 = arith.constant {async_task_id = array<i32: 3>} 7424 : i32
      %c1_i64_7 = arith.constant {async_task_id = array<i32: 3>} 1 : i64
      %48 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %48, %arg15, [%c64_i32, %c128_i32], [%c13184_i32, %c4096_i32], [%c26368_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.defer_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      %49 = ttg.global_scratch_alloc {alignment = 128 : i32, nbytes = 128 : i32} : !tt.ptr<i8>
      ttng.tensormap_create %49, %arg16, [%c64_i32, %c64_i32], [%c7424_i32, %c13184_i32], [%c14848_i64], [%c1_i32_6, %c1_i32_6] {elem_type = 10 : i32, fill_mode = 0 : i32, interleave_layout = 0 : i32, swizzle_mode = 3 : i32, ttng.batched_release} : (!tt.ptr<i8>, !tt.ptr<bf16>, i32, i32, i32, i32, i64, i32, i32) -> ()
      ttng.tensormap_fenceproxy_acquire %48 : !tt.ptr<i8>
      %50 = ttng.reinterpret_tensor_descriptor %48 : !tt.ptr<i8> to !tt.tensordesc<128x64xbf16, #shared2>
      ttng.tensormap_fenceproxy_acquire %49 : !tt.ptr<i8>
      %51 = ttng.reinterpret_tensor_descriptor %49 : !tt.ptr<i8> to !tt.tensordesc<64x128xbf16, #shared2>
      %52 = tt.get_program_id x {async_task_id = array<i32: 3>} : i32
      %53 = ttg.local_alloc : () -> !ttg.memdesc<2xi64, #shared, #smem, mutable>
      %54 = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      %55 = ttg.memdesc_index %54[%c0_i32_4] : !ttg.memdesc<1x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttng.init_barrier %55, 1 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      %56:4 = scf.while (%arg22 = %true_5, %arg23 = %52, %arg24 = %c0_i64_2, %arg25 = %c0_i64_2, %arg26 = %c0_i32_4) : (i1, i32, i64, i64, i32) -> (i32, i64, i64, i32) {
        scf.condition(%arg22) {async_task_id = array<i32: 3>} %arg23, %arg24, %arg25, %arg26 : i32, i64, i64, i32
      } do {
      ^bb0(%arg22: i32, %arg23: i64, %arg24: i64, %arg25: i32):
        ttng.barrier_expect %55, 16, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.clc_try_cancel %53, %55 : !ttg.memdesc<2xi64, #shared, #smem, mutable>, !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %57 = arith.divsi %arg22, %c928_i32 {async_task_id = array<i32: 3>} : i32
        %58 = arith.muli %57, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %59 = arith.subi %c32_i32, %58 {async_task_id = array<i32: 3>} : i32
        %60 = arith.minsi %59, %c16_i32 {async_task_id = array<i32: 3>} : i32
        %61 = arith.remsi %arg22, %60 {async_task_id = array<i32: 3>} : i32
        %62 = arith.addi %58, %61 {async_task_id = array<i32: 3>} : i32
        %63 = arith.remsi %arg22, %c928_i32 {async_task_id = array<i32: 3>} : i32
        %64 = arith.divsi %63, %60 {async_task_id = array<i32: 3>} : i32
        %65 = arith.muli %62, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %66 = arith.muli %64, %c128_i32 {async_task_id = array<i32: 3>} : i32
        %67 = scf.for %arg26 = %c0_i32_4 to %c206_i32 step %c1_i32_6 iter_args(%arg27 = %arg24) -> (i64)  : i32 {
          %95 = arith.muli %arg26, %c64_i32 {async_task_id = array<i32: 3>} : i32
          %96 = arith.divui %arg27, %c3_i64_1 {async_task_id = array<i32: 3>} : i64
          %97 = arith.muli %96, %c3_i64_1 {async_task_id = array<i32: 3>} : i64
          %98 = arith.subi %arg27, %97 {async_task_id = array<i32: 3>} : i64
          %99 = arith.trunci %98 {async_task_id = array<i32: 3>} : i64 to i32
          %100 = arith.andi %96, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          %101 = arith.trunci %100 {async_task_id = array<i32: 3>} : i64 to i1
          %102 = ttg.memdesc_index %arg7[%99] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %103 = arith.xori %101, %true_5 {async_task_id = array<i32: 3>} : i1
          %104 = arith.extui %103 {async_task_id = array<i32: 3>} : i1 to i32
          ttng.wait_barrier %102, %104 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 4>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %105 = ttg.memdesc_index %arg8[%99] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %105, 16384 {async_task_id = array<i32: 3>}, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %106 = ttg.memdesc_index %arg5[%99] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %50[%65, %95] %106, %105, %true_5 {async_task_id = array<i32: 3>} : !tt.tensordesc<128x64xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared2, #smem, mutable>
          %107 = ttg.memdesc_index %arg9[%99] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.wait_barrier %107, %104 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, direction = "backward", dstTask = 1 : i32, guardedBufferIds = array<i32: 5>, maxRegionId = 2 : i32, minRegionId = 2 : i32, parentId = 2 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %108 = ttg.memdesc_index %arg10[%99] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
          ttng.barrier_expect %108, 16384 {async_task_id = array<i32: 3>}, %true_5 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
          %109 = ttg.memdesc_index %arg6[%99] {async_task_id = array<i32: 3>} : !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x128xbf16, #shared2, #smem, mutable>
          ttng.async_tma_copy_global_to_local %51[%95, %66] %109, %108, %true_5 {async_task_id = array<i32: 3>} : !tt.tensordesc<64x128xbf16, #shared2>, !ttg.memdesc<1xi64, #shared, #smem, mutable> -> !ttg.memdesc<64x128xbf16, #shared2, #smem, mutable>
          %110 = arith.addi %arg27, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
          scf.yield {async_task_id = array<i32: 3>} %110 : i64
        } {async_task_id = array<i32: 3>, tt.warp_specialize}
        ttng.wait_barrier %55, %arg25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %68 = ttng.clc_load_result %53 : !ttg.memdesc<2xi64, #shared, #smem, mutable> -> i128
        %69 = ttng.clc_is_canceled %68 : i128 -> i1
        %70 = ttng.clc_get_program_id %68, x : i128 -> i32
        %71 = arith.extui %69 {async_task_id = array<i32: 3>} : i1 to i64
        %72 = arith.shli %71, %c63_i64_3 {async_task_id = array<i32: 3>} : i64
        %73 = arith.extui %70 {async_task_id = array<i32: 3>} : i32 to i64
        %74 = arith.ori %72, %73 {async_task_id = array<i32: 3>} : i64
        %75 = tt.splat %74 {async_task_id = array<i32: 3>} : i64 -> tensor<1xi64, #blocked1>
        %76 = arith.divui %arg23, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %77 = arith.muli %76, %c4_i64_0 {async_task_id = array<i32: 3>} : i64
        %78 = arith.subi %arg23, %77 {async_task_id = array<i32: 3>} : i64
        %79 = arith.trunci %78 {async_task_id = array<i32: 3>} : i64 to i32
        %80 = ttg.memdesc_index %arg12[%79] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %81 = arith.andi %76, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %82 = arith.trunci %81 {async_task_id = array<i32: 3>} : i64 to i1
        %83 = ttg.memdesc_index %arg21[%79] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %84 = arith.xori %82, %true_5 : i1
        %85 = arith.extui %84 : i1 to i32
        ttng.wait_barrier %83, %85 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 6 : i32, minRegionId = 6 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttg.local_store %75, %80 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %86 = ttg.memdesc_index %arg20[%79] {async_task_id = array<i32: 3>} : !ttg.memdesc<4x1xi64, #shared, #smem, mutable> -> !ttg.memdesc<1xi64, #shared, #smem, mutable>
        ttng.arrive_barrier %86, 1 {async_task_id = array<i32: 3>, constraints = {WSBarrier = {channelGraph = array<i32: 0, 1, 2>, dstTask = 0 : i32, guardedBufferIds = array<i32: 6>, maxRegionId = 3 : i32, minRegionId = 3 : i32, parentId = 1 : i32}}} : !ttg.memdesc<1xi64, #shared, #smem, mutable>
        %87 = ttg.local_load %80 {async_task_id = array<i32: 3>} : !ttg.memdesc<1xi64, #shared, #smem, mutable> -> tensor<1xi64, #blocked1>
        %88 = tt.unsplat %87 {async_task_id = array<i32: 3>} : tensor<1xi64, #blocked1>
        %89 = arith.shrui %88, %c63_i64_3 {async_task_id = array<i32: 3>} : i64
        %90 = arith.trunci %89 {async_task_id = array<i32: 3>} : i64 to i1
        %91 = arith.andi %88, %c2147483647_i64 {async_task_id = array<i32: 3>} : i64
        %92 = arith.trunci %91 {async_task_id = array<i32: 3>} : i64 to i32
        %93 = arith.addi %arg23, %c1_i64_7 {async_task_id = array<i32: 3>} : i64
        %94 = arith.xori %arg25, %c1_i32_6 : i32
        scf.yield {async_task_id = array<i32: 3>} %90, %92, %93, %67, %94 : i1, i32, i64, i64, i32
      } attributes {async_task_id = array<i32: 3>, tt.data_partition_factor = 1 : i32, tt.separate_epilogue_store = true, tt.smem_operand_ring_first = true, tt.tile_prefetch_depth = 4 : i32, tt.warp_specialize, ttg.clc_persistent, ttg.partition.stages = [0 : i32, 1 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["epilogue", "gemm", "epilogue_store", "load"], ttg.warp_specialize.tag = 0 : i32}
      ttng.inval_barrier %55 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
      ttg.local_dealloc %54 : !ttg.memdesc<1x1xi64, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<3x128x64xbf16, #shared2, #smem, mutable>, !ttg.memdesc<3x64x128xbf16, #shared2, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !tt.ptr<bf16>, !ttg.memdesc<3x128x32xbf16, #shared1, #smem, mutable>, !tt.ptr<bf16>, !tt.ptr<bf16>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<3x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>, !ttg.memdesc<4x1xi64, #shared, #smem, mutable>) -> ()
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
    ttng.inval_barrier %19 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %20 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %22 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %23 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %24 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %25 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %28 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %30 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %32 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %29 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %31 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %33 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %36 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %38 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %40 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %42 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %37 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %39 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %41 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    ttng.inval_barrier %43 : !ttg.memdesc<1xi64, #shared, #smem, mutable>
    tt.return
  }
}
