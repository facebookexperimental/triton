// RUN: triton-opt -split-input-file --tlx-insert-require-layout %s | FileCheck %s

// TDM dot-operand padding when the consumer reads a row-splitting reshaped
// view of the TDM buffer and states the dot requirement as a tensor-level
// require_layout on the loaded value. Every other case keeps the encoding
// chosen without consumer views.

// A [16, 1024] TDM tile read as a [128, 128] row-split view: padding follows
// the 128-element consumer rows, not the 1024-element buffer rows.
// CHECK-DAG: #[[$SPLIT:.*]] = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [16, 1024]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_row_split_reshape
  // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<16x1024xbf16, #[[$SPLIT]], #smem, mutable>
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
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

// -----

// No reshape: the tensor-level dot requirement alone keeps the descriptor
// default.
// CHECK-DAG: #[[$TUNED:.*]] = #ttg.padded_shared<[32:+8] {order = [1, 0], shape = [128, 32]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_tensor_require_dot
  // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<128x32xf16, #[[$TUNED]], #smem, mutable>
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
  tt.func public @tdm_tensor_require_dot(%desc: !tt.tensordesc<128x32xf16>, %m: i32) -> tensor<128x32xf16, #dot0> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant 1 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x128x32xf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<1x128x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    %positioned = amdg.update_tensor_descriptor %desc add_offsets = [%m, %c0] pred = %true : !tt.tensordesc<128x32xf16>
    %tok = amdg.async_tdm_copy_global_to_local %positioned into %buf : !tt.tensordesc<128x32xf16> -> !ttg.memdesc<128x32xf16, #shared, #smem, mutable>
    %t = ttg.local_load %buf : !ttg.memdesc<128x32xf16, #shared, #smem, mutable> -> tensor<128x32xf16, #blocked>
    %d = tlx.require_layout %t : tensor<128x32xf16, #blocked> -> tensor<128x32xf16, #dot0>
    tt.return %d : tensor<128x32xf16, #dot0>
  }
}

// -----

// A transposed view of the reshape is not a row split: the encoding is
// unchanged.
// CHECK-DAG: #[[$TRANS:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot1 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared_t = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_reshape_then_trans
  // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<16x1024xbf16, #[[$TRANS]], #smem, mutable>
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
  tt.func public @tdm_reshape_then_trans(%desc: !tt.tensordesc<16x1024xbf16>, %m: i32) -> tensor<128x128xbf16, #dot1> {
    %c0 = arith.constant 0 : i32
    %true = arith.constant 1 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %positioned = amdg.update_tensor_descriptor %desc add_offsets = [%m, %c0] pred = %true : !tt.tensordesc<16x1024xbf16>
    %tok = amdg.async_tdm_copy_global_to_local %positioned into %buf : !tt.tensordesc<16x1024xbf16> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %view = ttg.memdesc_reshape %buf : !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    %trans = ttg.memdesc_trans %view {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared_t, #smem, mutable>
    %t = ttg.local_load %trans : !ttg.memdesc<128x128xbf16, #shared_t, #smem, mutable> -> tensor<128x128xbf16, #blocked>
    %d = tlx.require_layout %t : tensor<128x128xbf16, #blocked> -> tensor<128x128xbf16, #dot1>
    tt.return %d : tensor<128x128xbf16, #dot1>
  }
}

// -----

// Consumers reading different views of one buffer: no single consumer row
// length, so the encoding is unchanged.
// CHECK-DAG: #[[$MIXED:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_mixed_views
  // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<16x1024xbf16, #[[$MIXED]], #smem, mutable>
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
  tt.func public @tdm_mixed_views(%desc: !tt.tensordesc<16x1024xbf16>, %m: i32) -> (tensor<128x128xbf16, #dot0>, tensor<16x1024xbf16, #dot0>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant 1 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0] : !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %positioned = amdg.update_tensor_descriptor %desc add_offsets = [%m, %c0] pred = %true : !tt.tensordesc<16x1024xbf16>
    %tok = amdg.async_tdm_copy_global_to_local %positioned into %buf : !tt.tensordesc<16x1024xbf16> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %view = ttg.memdesc_reshape %buf : !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    %t = ttg.local_load %view : !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> tensor<128x128xbf16, #blocked>
    %d = tlx.require_layout %t : tensor<128x128xbf16, #blocked> -> tensor<128x128xbf16, #dot0>
    %u = ttg.local_load %buf : !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable> -> tensor<16x1024xbf16, #blocked>
    %e = tlx.require_layout %u : tensor<16x1024xbf16, #blocked> -> tensor<16x1024xbf16, #dot0>
    tt.return %d, %e : tensor<128x128xbf16, #dot0>, tensor<16x1024xbf16, #dot0>
  }
}

// -----

// One descriptor feeding a row-split view and a buffer without a dot consumer:
// the copies must share one descriptor encoding, so both keep the encoding the
// pass picks without consumer-view tuning.
// CHECK-DAG: #[[$SHARED_DESC:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#dot0 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tdm_shared_descriptor_fallback
  // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<16x1024xbf16, #[[$SHARED_DESC]], #smem, mutable>
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
  // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<16x1024xbf16, #[[$SHARED_DESC]], #smem, mutable>
  // CHECK-NEXT: amdg.async_tdm_copy_global_to_local
  tt.func public @tdm_shared_descriptor_fallback(%desc: !tt.tensordesc<16x1024xbf16>, %m: i32) -> (tensor<128x128xbf16, #dot0>, tensor<16x1024xbf16, #blocked>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant 1 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable>
    %abuf = ttg.memdesc_index %a[%c0] : !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %bbuf = ttg.memdesc_index %b[%c0] : !ttg.memdesc<1x16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %p0 = amdg.update_tensor_descriptor %desc add_offsets = [%m, %c0] pred = %true : !tt.tensordesc<16x1024xbf16>
    %t0 = amdg.async_tdm_copy_global_to_local %p0 into %abuf : !tt.tensordesc<16x1024xbf16> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %p1 = amdg.update_tensor_descriptor %p0 add_offsets = [%m, %c0] pred = %true : !tt.tensordesc<16x1024xbf16>
    %t1 = amdg.async_tdm_copy_global_to_local %p1 into %bbuf : !tt.tensordesc<16x1024xbf16> -> !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable>
    %view = ttg.memdesc_reshape %abuf : !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x128xbf16, #shared, #smem, mutable>
    %x = ttg.local_load %view : !ttg.memdesc<128x128xbf16, #shared, #smem, mutable> -> tensor<128x128xbf16, #blocked>
    %d = tlx.require_layout %x : tensor<128x128xbf16, #blocked> -> tensor<128x128xbf16, #dot0>
    %y = ttg.local_load %bbuf : !ttg.memdesc<16x1024xbf16, #shared, #smem, mutable> -> tensor<16x1024xbf16, #blocked>
    tt.return %d, %y : tensor<128x128xbf16, #dot0>, tensor<16x1024xbf16, #blocked>
  }
}
