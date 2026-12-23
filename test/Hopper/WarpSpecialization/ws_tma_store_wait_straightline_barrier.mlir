// RUN: triton-opt %s --nvgpu-test-tma-store-token-wait-reorder | FileCheck %s

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// A wait that also arrives on a barrier keeps its place: delaying it to the
// next staging write would hold that release past the unrelated wait_barrier.
// CHECK-LABEL: straight_line_barrierful_wait_stays_before_wait_barrier
// CHECK: ttng.async_tma_store_token_wait %{{.*}}, %{{.*}}[%{{.*}}]
// CHECK-NEXT: ttng.wait_barrier
// CHECK-NEXT: ttg.local_store
  tt.func public @straight_line_barrierful_wait_stays_before_wait_barrier(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>,
      %i: i32, %phase: i32) {
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %released = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %awaited = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src0, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0, %released[%true] : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.wait_barrier %awaited, %phase : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src1, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}
