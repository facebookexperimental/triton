// RUN: triton-opt --tlx-insert-require-layout --tlx-propagate-layout --canonicalize %s | FileCheck %s

// The consumer-row padding picked for a row-split TDM buffer reaches both the
// allocation and the reshaped view.

// A [16, 1024] TDM tile read as a [128, 128] row-split view: padding follows
// the 128-element consumer rows, not the 1024-element buffer rows.
// CHECK-DAG: #[[$BUF:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [16, 1024]}>
// CHECK-DAG: #[[$VIEW:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 128]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_row_split_reshape
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x16x1024xbf16, #[[$BUF]], #smem, mutable>
  // CHECK: ttg.memdesc_reshape {{.*}} -> !ttg.memdesc<128x128xbf16, #[[$VIEW]], #smem, mutable>
  tt.func public @tdm_row_split_reshape(%desc: !tt.tensordesc<16x1024xbf16>, %m: i32) -> tensor<128x128xbf16, #dot0> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant 1 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %positioned = amdg.update_tensor_descriptor %desc add_offsets = [%m, %c0] pred = %true : !tt.tensordesc<16x1024xbf16>
    %tok = amdg.async_tdm_copy_global_to_local %positioned into %buf : !tt.tensordesc<16x1024xbf16> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %view = ttg.memdesc_reshape %buf : !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    %t = ttg.local_load %view : !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> tensor<128x128xbf16, #blocked>
    %d = tlx.require_layout %t : tensor<128x128xbf16, #blocked> -> tensor<128x128xbf16, #dot0>
    tt.return %d : tensor<128x128xbf16, #dot0>
  }
}
