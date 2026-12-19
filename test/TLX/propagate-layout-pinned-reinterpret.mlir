// RUN: triton-opt -split-input-file --tlx-propagate-layout %s | FileCheck %s

// A rank-changing local_reinterpret with an explicit layout is an independent
// view of the same bytes: the 3D TMA tile keeps its unswizzled NVMMA layout,
// and the pinned 2D shared_linear view feeds the MMA unchanged.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 3}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared3 = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0], [0, 8], [0, 16], [0, 32]]}, alignment = 16>
#shared4 = #tlx.user_layout<#shared3>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-DAG: #[[$NVMMA3D:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 3}>
  // CHECK-DAG: #[[$LINEAR:.*]] = #ttg.shared_linear<{offset = {{\[\[}}0, 1], [0, 2], [0, 4], [1, 0]
  // CHECK-LABEL: @pinned_rank_changing_view
  tt.func public @pinned_rank_changing_view(%a_desc: !tt.tensordesc<8x128x8xf16>) {
    %false = arith.constant false
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x8x128x8xf16, #[[$NVMMA3D]]
    %a_box = ttg.local_alloc : () -> !ttg.memdesc<1x8x128x8xf16, #shared, #smem, mutable>
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %bar_0 = ttg.memdesc_index %bar[%c0_i32] : !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.init_barrier %bar_0, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    ttng.barrier_expect %bar_0, 16384, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    // CHECK: %[[TILE:.*]] = ttg.memdesc_index {{.*}} -> !ttg.memdesc<8x128x8xf16, #[[$NVMMA3D]]
    %0 = ttg.memdesc_index %a_box[%c0_i32] : !ttg.memdesc<1x8x128x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<8x128x8xf16, #shared, #smem, mutable>
    // CHECK: ttng.async_tma_copy_global_to_local {{.*}} -> !ttg.memdesc<8x128x8xf16, #[[$NVMMA3D]]
    ttng.async_tma_copy_global_to_local %a_desc[%c0_i32, %c0_i32, %c0_i32] %0, %bar_0, %true : !tt.tensordesc<8x128x8xf16>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<8x128x8xf16, #shared, #smem, mutable>
    %b_s = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xf16, #shared2, #smem, mutable>
    %1 = ttg.memdesc_index %b_s[%c0_i32] : !ttg.memdesc<1x64x64xf16, #shared2, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared2, #smem, mutable>
    ttng.wait_barrier %bar_0, %c0_i32, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %acc = ttng.tmem_alloc : () -> !ttg.memdesc<1x128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    // CHECK: ttg.memdesc_reinterpret %[[TILE]] : !ttg.memdesc<8x128x8xf16, #[[$NVMMA3D]], #smem, mutable> -> !ttg.memdesc<128x64xf16, #[[$LINEAR]], #smem, mutable>
    %a = ttg.memdesc_reinterpret %0 : !ttg.memdesc<8x128x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared4, #smem, mutable>
    %2 = ttg.memdesc_index %acc[%c0_i32] : !ttg.memdesc<1x128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %3 = tlx.require_layout %a : !ttg.memdesc<128x64xf16, #shared4, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared3, #smem, mutable>
    // CHECK: ttng.tc_gen5_mma {{.*}} : !ttg.memdesc<128x64xf16, #[[$LINEAR]]
    %4 = ttng.tc_gen5_mma %3, %1, %2[], %false, %true : !ttg.memdesc<128x64xf16, #shared3, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared2, #smem, mutable>, !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

// A pinned local_reinterpret that keeps the rank but changes the shape (int32
// [8, 4, 16] words read as bf16 [8, 4, 32]) with a padded layout is an
// independent view too: a padded layout carries its shape, so the bf16 layout
// is not valid on the words. The words' padded layout, required where they are
// written in row groups, does not reach the bf16 view, and the view's transpose
// keeps the layout derived from the pinned bf16 layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 4, 16], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 32], warpsPerCTA = [2, 4, 1], order = [2, 1, 0]}>
#words = #ttg.padded_shared<[64:+8] {order = [2, 1, 0], shape = [8, 4, 16]}>
#bf16 = #ttg.padded_shared<[128:+16] {order = [2, 1, 0], shape = [8, 4, 32]}>
#bf16_t = #ttg.padded_shared<[128:+16] {order = [2, 0, 1], shape = [4, 8, 32]}>
#words_pin = #tlx.user_layout<#words>
#bf16_pin = #tlx.user_layout<#bf16>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$WORDS:.*]] = #ttg.padded_shared<[64:+8] {order = [2, 1, 0], shape = [8, 4, 16]}>
  // CHECK-DAG: #[[$BF16:.*]] = #ttg.padded_shared<[128:+16] {order = [2, 1, 0], shape = [8, 4, 32]}>
  // CHECK-DAG: #[[$BF16_T:.*]] = #ttg.padded_shared<[128:+16] {order = [2, 0, 1], shape = [4, 8, 32]}>
  // CHECK-LABEL: @pinned_same_rank_view_of_sliced_words
  tt.func public @pinned_same_rank_view_of_sliced_words(%lo: tensor<4x4x16xi32, #blocked>, %hi: tensor<4x4x16xi32, #blocked>) -> tensor<4x8x32xbf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #[[$WORDS]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable>
    %words = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable>
    %req = tlx.require_layout %words : !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x4x16xi32, #words, #smem, mutable>
    %rows0 = ttg.memdesc_subslice %req[0, 0, 0] : !ttg.memdesc<8x4x16xi32, #words, #smem, mutable> -> !ttg.memdesc<4x4x16xi32, #words, #smem, mutable, 8x4x16>
    ttg.local_store %lo, %rows0 : tensor<4x4x16xi32, #blocked> -> !ttg.memdesc<4x4x16xi32, #words, #smem, mutable, 8x4x16>
    %rows1 = ttg.memdesc_subslice %req[4, 0, 0] : !ttg.memdesc<8x4x16xi32, #words, #smem, mutable> -> !ttg.memdesc<4x4x16xi32, #words, #smem, mutable, 8x4x16>
    ttg.local_store %hi, %rows1 : tensor<4x4x16xi32, #blocked> -> !ttg.memdesc<4x4x16xi32, #words, #smem, mutable, 8x4x16>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<8x4x16xi32, #[[$WORDS]], #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #[[$BF16]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %words : !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #bf16_pin, #smem, mutable>
    // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<4x8x32xbf16, #[[$BF16_T]], #smem, mutable>
    %t = ttg.memdesc_trans %view {order = array<i32: 1, 0, 2>} : !ttg.memdesc<8x4x32xbf16, #bf16_pin, #smem, mutable> -> !ttg.memdesc<4x8x32xbf16, #bf16_t, #smem, mutable>
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<4x8x32xbf16, #[[$BF16_T]], #smem, mutable>
    %x = ttg.local_load %t : !ttg.memdesc<4x8x32xbf16, #bf16_t, #smem, mutable> -> tensor<4x8x32xbf16, #blocked1>
    tt.return %x : tensor<4x8x32xbf16, #blocked1>
  }
}

// -----

// The other direction: the bf16 view's linear layout carries its shape, so a
// requirement below the view does not reach the unpinned int32 source, and the
// source keeps its own layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 4, 16], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 32], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#words = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#bf16 = #ttg.shared_linear<{offset = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]]}, alignment = 16>
#bf16_pin = #tlx.user_layout<#bf16>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
  // CHECK-DAG: #[[$LIN:.*]] = #ttg.shared_linear<{offset = {{\[\[}}0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 1, 0]
  // CHECK-LABEL: @pinned_same_rank_view_requirement_stays_on_view
  tt.func public @pinned_same_rank_view_requirement_stays_on_view(%w: tensor<8x4x16xi32, #blocked>) -> tensor<8x4x32xbf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #[[$SWZ]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #words, #smem, mutable>
    %words = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x8x4x16xi32, #words, #smem, mutable> -> !ttg.memdesc<8x4x16xi32, #words, #smem, mutable>
    ttg.local_store %w, %words : tensor<8x4x16xi32, #blocked> -> !ttg.memdesc<8x4x16xi32, #words, #smem, mutable>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<8x4x16xi32, #[[$SWZ]], #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #[[$LIN]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %words : !ttg.memdesc<8x4x16xi32, #words, #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #bf16_pin, #smem, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<8x4x32xbf16, #bf16_pin, #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #bf16, #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<8x4x32xbf16, #bf16, #smem, mutable> -> tensor<8x4x32xbf16, #blocked1>
    tt.return %x : tensor<8x4x32xbf16, #blocked1>
  }
}

// -----

// The boundary: a pinned view that keeps the shape and the element width (f16
// read as bf16) still shares its layout with the source, so the unpinned source
// takes the layout that the view's reader requires.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#padded = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#padded_pin = #tlx.user_layout<#padded>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$PAD:.*]] = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
  // CHECK-LABEL: @pinned_same_shape_view_shares_layout
  tt.func public @pinned_same_shape_view_shares_layout(%v: tensor<64x64xf16, #blocked>) -> tensor<64x64xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x64x64xf16, #[[$PAD]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    // CHECK: ttg.local_store {{.*}} -> !ttg.memdesc<64x64xf16, #[[$PAD]], #smem, mutable>
    ttg.local_store %v, %buf : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<64x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #padded_pin, #smem, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<64x64xbf16, #padded_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #padded, #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<64x64xbf16, #padded, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    tt.return %x : tensor<64x64xbf16, #blocked>
  }
}

// -----

// A pinned swizzled view that changes the shape but orders the source's bytes
// the same way (bf16 [2, 64, 64] read as [4, 32, 64]: the same row length, and
// the 8-row swizzle period divides both row counts) is the source in another
// shape: the unpinned source takes the view's layout, as for a view that keeps
// the shape.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 8, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#dflt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
#swz_pin = #tlx.user_layout<#swz>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
  // CHECK-LABEL: @pinned_view_with_same_byte_order
  tt.func public @pinned_view_with_same_byte_order(%v: tensor<2x64x64xbf16, #blocked>) -> tensor<4x32x64xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xbf16, #[[$SWZ]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xbf16, #dflt, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable>
    ttg.local_store %v, %buf : tensor<2x64x64xbf16, #blocked> -> !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<2x64x64xbf16, #[[$SWZ]], #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #[[$SWZ]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz_pin, #smem, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<4x32x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz, #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<4x32x64xbf16, #swz, #smem, mutable> -> tensor<4x32x64xbf16, #blocked>
    tt.return %x : tensor<4x32x64xbf16, #blocked>
  }
}

// -----

// local_reinterpret without a layout keeps its source's encoding, so a reshape
// of a pinned view (here a same-shape f16 -> bf16 view) inherits the pin and is
// handled like the view above: the unpinned source takes the layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 8, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#dflt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
#swz_pin = #tlx.user_layout<#swz>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
  // CHECK-LABEL: @reshape_inherits_pin
  tt.func public @reshape_inherits_pin(%v: tensor<2x64x64xf16, #blocked>) -> tensor<4x32x64xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xf16, #[[$SWZ]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xf16, #dflt, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xf16, #dflt, #smem, mutable> -> !ttg.memdesc<2x64x64xf16, #dflt, #smem, mutable>
    ttg.local_store %v, %buf : tensor<2x64x64xf16, #blocked> -> !ttg.memdesc<2x64x64xf16, #dflt, #smem, mutable>
    %view1 = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xf16, #dflt, #smem, mutable> -> !ttg.memdesc<2x64x64xbf16, #swz_pin, #smem, mutable>
    // CHECK: ttg.memdesc_reinterpret {{.*}} -> !ttg.memdesc<4x32x64xbf16, #[[$SWZ]], #smem, mutable>
    %view2 = ttg.memdesc_reinterpret %view1 : !ttg.memdesc<2x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz_pin, #smem, mutable>
    %req = tlx.require_layout %view2 : !ttg.memdesc<4x32x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz, #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<4x32x64xbf16, #swz, #smem, mutable> -> tensor<4x32x64xbf16, #blocked>
    tt.return %x : tensor<4x32x64xbf16, #blocked>
  }
}

// -----

// A swizzled layout counts elements: int32 words [8, 64] with vec 4 and a bf16
// view [8, 128] with vec 8 put the bytes in the same order, but the view's
// attribute on the words would not. The view is independent: the words'
// layout does not reach it, and its transpose keeps the layout derived from the
// pinned bf16 layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#words = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#bf16 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#bf16_t = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#words_pin = #tlx.user_layout<#words>
#bf16_pin = #tlx.user_layout<#bf16>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$BF16_T:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
  // CHECK-LABEL: @swizzled_view_across_width_change
  tt.func public @swizzled_view_across_width_change(%w: tensor<8x64xi32, #blocked>) -> tensor<128x8xbf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x8x64xi32, #words_pin, #smem, mutable>
    %words = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x8x64xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x64xi32, #words_pin, #smem, mutable>
    %req = tlx.require_layout %words : !ttg.memdesc<8x64xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x64xi32, #words, #smem, mutable>
    ttg.local_store %w, %req : tensor<8x64xi32, #blocked> -> !ttg.memdesc<8x64xi32, #words, #smem, mutable>
    %view = ttg.memdesc_reinterpret %words : !ttg.memdesc<8x64xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x128xbf16, #bf16_pin, #smem, mutable>
    // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<128x8xbf16, #[[$BF16_T]], #smem, mutable>
    %t = ttg.memdesc_trans %view {order = array<i32: 1, 0>} : !ttg.memdesc<8x128xbf16, #bf16_pin, #smem, mutable> -> !ttg.memdesc<128x8xbf16, #bf16_t, #smem, mutable>
    %x = ttg.local_load %t : !ttg.memdesc<128x8xbf16, #bf16_t, #smem, mutable> -> tensor<128x8xbf16, #blocked1>
    tt.return %x : tensor<128x8xbf16, #blocked1>
  }
}

// -----

// NVMMA layouts take the same byte-order check. A 128-byte NVMMA view
// [4, 32, 64] of an f16 [2, 64, 64] buffer has the same 128-byte rows, so the
// unpinned buffer takes the layout. A [2, 32, 128] view has 256-byte rows,
// which the layout splits into two 128-byte column blocks, so that view is
// independent and the buffer keeps its layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 4, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 2, 16], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#plain = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 3}>
#nv = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, rank = 3}>
#nv_pin = #tlx.user_layout<#nv>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-DAG: #[[$PLAIN:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 3}>
  // CHECK-DAG: #[[$NV:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, rank = 3}>
  // CHECK-LABEL: @nvmma_view_with_same_byte_order
  tt.func public @nvmma_view_with_same_byte_order(%v: tensor<2x64x64xf16, #blocked>) -> tensor<4x32x64xf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xf16, #[[$NV]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xf16, #plain, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xf16, #plain, #smem, mutable> -> !ttg.memdesc<2x64x64xf16, #plain, #smem, mutable>
    ttg.local_store %v, %buf : tensor<2x64x64xf16, #blocked> -> !ttg.memdesc<2x64x64xf16, #plain, #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xf16, #plain, #smem, mutable> -> !ttg.memdesc<4x32x64xf16, #nv_pin, #smem, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<4x32x64xf16, #nv_pin, #smem, mutable> -> !ttg.memdesc<4x32x64xf16, #nv, #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<4x32x64xf16, #nv, #smem, mutable> -> tensor<4x32x64xf16, #blocked>
    tt.return %x : tensor<4x32x64xf16, #blocked>
  }
  // CHECK-LABEL: @nvmma_view_with_other_row_length
  tt.func public @nvmma_view_with_other_row_length(%v: tensor<2x64x64xf16, #blocked>) -> tensor<2x32x128xf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xf16, #[[$PLAIN]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xf16, #plain, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xf16, #plain, #smem, mutable> -> !ttg.memdesc<2x64x64xf16, #plain, #smem, mutable>
    ttg.local_store %v, %buf : tensor<2x64x64xf16, #blocked> -> !ttg.memdesc<2x64x64xf16, #plain, #smem, mutable>
    // CHECK: ttg.memdesc_reinterpret {{.*}} -> !ttg.memdesc<2x32x128xf16, #[[$NV]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xf16, #plain, #smem, mutable> -> !ttg.memdesc<2x32x128xf16, #nv_pin, #smem, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<2x32x128xf16, #nv_pin, #smem, mutable> -> !ttg.memdesc<2x32x128xf16, #nv, #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<2x32x128xf16, #nv, #smem, mutable> -> tensor<2x32x128xf16, #blocked1>
    tt.return %x : tensor<2x32x128xf16, #blocked1>
  }
}

// -----

// A shared layout describes the whole allocation, and a reinterpret starts its
// layout again at the first byte of a subview. So a pinned view of a slice is
// independent even when it keeps the shape: the slice keeps its parent's
// layout, and the view keeps its own.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 4, 16], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#lin8 = #ttg.shared_linear<{offset = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]]}, alignment = 16>
#lin4 = #ttg.shared_linear<{offset = [[0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0]]}, alignment = 16>
#lin8_pin = #tlx.user_layout<#lin8>
#lin4_pin = #tlx.user_layout<#lin4>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$LIN8:.*]] = #ttg.shared_linear<{offset = {{\[\[}}0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]]}
  // CHECK-DAG: #[[$LIN4:.*]] = #ttg.shared_linear<{offset = {{\[\[}}0, 0, 1], [0, 0, 2], [0, 0, 4], [0, 0, 8], [0, 1, 0], [0, 2, 0], [1, 0, 0], [2, 0, 0]]}
  // CHECK-LABEL: @pinned_same_shape_view_of_slice
  tt.func public @pinned_same_shape_view_of_slice() -> tensor<2x4x16xf32, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #lin8_pin, #smem, mutable>
    %words = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x8x4x16xi32, #lin8_pin, #smem, mutable> -> !ttg.memdesc<8x4x16xi32, #lin8_pin, #smem, mutable>
    %rw = tlx.require_layout %words : !ttg.memdesc<8x4x16xi32, #lin8_pin, #smem, mutable> -> !ttg.memdesc<8x4x16xi32, #lin8, #smem, mutable>
    // CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<4x4x16xi32, #[[$LIN8]], #smem, mutable, 8x4x16>
    %half = ttg.memdesc_subslice %rw[4, 0, 0] : !ttg.memdesc<8x4x16xi32, #lin8, #smem, mutable> -> !ttg.memdesc<4x4x16xi32, #lin8, #smem, mutable, 8x4x16>
    // CHECK: ttg.memdesc_reinterpret {{.*}} -> !ttg.memdesc<4x4x16xf32, #[[$LIN4]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %half : !ttg.memdesc<4x4x16xi32, #lin8, #smem, mutable, 8x4x16> -> !ttg.memdesc<4x4x16xf32, #lin4_pin, #smem, mutable>
    %rv = tlx.require_layout %view : !ttg.memdesc<4x4x16xf32, #lin4_pin, #smem, mutable> -> !ttg.memdesc<4x4x16xf32, #lin4, #smem, mutable>
    %q = ttg.memdesc_subslice %rv[0, 0, 0] : !ttg.memdesc<4x4x16xf32, #lin4, #smem, mutable> -> !ttg.memdesc<2x4x16xf32, #lin4, #smem, mutable, 4x4x16>
    %x = ttg.local_load %q : !ttg.memdesc<2x4x16xf32, #lin4, #smem, mutable, 4x4x16> -> tensor<2x4x16xf32, #blocked>
    tt.return %x : tensor<2x4x16xf32, #blocked>
  }
}

// -----

// An independent view does not constrain its source: the unpinned source takes
// the layout its direct reader requires, and the pinned int32 view keeps its
// linear layout. The pin is trusted to describe the bytes the source holds, so
// a source whose other readers could change its layout must be pinned too.

#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#swizzled2 = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#lin = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]]}, alignment = 16>
#lin_pin = #tlx.user_layout<#lin>
#smem2 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ2:.*]] = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>
  // CHECK-DAG: #[[$LIN:.*]] = #ttg.shared_linear<{offset = {{\[\[}}0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0]
  // CHECK-LABEL: @independent_view_beside_direct_reader
  tt.func public @independent_view_beside_direct_reader(%v: tensor<64x64xbf16, #blocked2>) -> (tensor<64x64xbf16, #blocked2>, tensor<64x32xi32, #blocked3>) {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #[[$SWZ2]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared2, #smem2, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable>
    ttg.local_store %v, %buf : tensor<64x64xbf16, #blocked2> -> !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable>
    %req2 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x64xbf16, #swizzled2, #smem2, mutable>
    %b = ttg.local_load %req2 : !ttg.memdesc<64x64xbf16, #swizzled2, #smem2, mutable> -> tensor<64x64xbf16, #blocked2>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<64x64xbf16, #[[$SWZ2]], #smem, mutable> -> !ttg.memdesc<64x32xi32, #[[$LIN]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x32xi32, #lin_pin, #smem2, mutable>
    %reqw = tlx.require_layout %view : !ttg.memdesc<64x32xi32, #lin_pin, #smem2, mutable> -> !ttg.memdesc<64x32xi32, #lin, #smem2, mutable>
    %c = ttg.local_load %reqw : !ttg.memdesc<64x32xi32, #lin, #smem2, mutable> -> tensor<64x32xi32, #blocked3>
    tt.return %b, %c : tensor<64x64xbf16, #blocked2>, tensor<64x32xi32, #blocked3>
  }
}

// -----

// An unpinned reinterpret carries no statement about its bytes, so it still
// takes its source's layout across a shape change, as before (here an
// unswizzled layout, which orders the bytes of both shapes alike).

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 8, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 4, 16], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#dflt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#rows = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$ROWS:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
  // CHECK-LABEL: @unpinned_view_follows_source
  tt.func public @unpinned_view_follows_source(%v: tensor<2x64x64xbf16, #blocked>) -> (tensor<2x64x64xbf16, #blocked>, tensor<4x16x128xbf16, #blocked1>) {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xbf16, #dflt, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable>
    ttg.local_store %v, %buf : tensor<2x64x64xbf16, #blocked> -> !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable>
    %req = tlx.require_layout %buf : !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<2x64x64xbf16, #rows, #smem, mutable>
    %a = ttg.local_load %req : !ttg.memdesc<2x64x64xbf16, #rows, #smem, mutable> -> tensor<2x64x64xbf16, #blocked>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<2x64x64xbf16, #[[$ROWS]], #smem, mutable> -> !ttg.memdesc<4x16x128xbf16, #[[$ROWS]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<4x16x128xbf16, #swz, #smem, mutable>
    %x = ttg.local_load %view : !ttg.memdesc<4x16x128xbf16, #swz, #smem, mutable> -> tensor<4x16x128xbf16, #blocked1>
    tt.return %a, %x : tensor<2x64x64xbf16, #blocked>, tensor<4x16x128xbf16, #blocked1>
  }
}
