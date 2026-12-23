// RUN: triton-opt -split-input-file --tlx-propagate-layout %s | FileCheck %s

// A pinned local_reinterpret (a #tlx.user_layout result) is independent when it
// changes the rank, or when its source is pinned to a different
// #tlx.user_layout: two explicit pins are two anchors, and layout propagation
// does not cross the view in either direction. Every other reinterpret crosses
// as before. Pins never seed propagation.
//
// Known limit: an unpinned view on a side of a two-pin view that no requirement
// reaches keeps the layout the frontend gave it, even where propagation used to
// carry a layout across the view. The tests below access each side of a two-pin
// view through its pin, a requirement of it, or a view derived from it.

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

// A pinned local_reinterpret of a buffer pinned to another layout (int32
// [8, 4, 16] words read as bf16 [8, 4, 32]) is an independent view: each side
// keeps its pin. The words' padded layout, required where they are written in
// row groups, does not reach the bf16 view, and the view's transpose keeps the
// layout derived from the pinned bf16 layout.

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

// The other direction, with the same two pins (both order the bytes as 256-byte
// rows followed by 32 bytes of padding): a requirement below the bf16 view
// stays on the view's side. The words are written through their pin, and the
// words' transpose keeps the layout derived from the pinned words layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 4, 16], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 2, 32], warpsPerCTA = [8, 1, 1], order = [2, 1, 0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 1, 1], threadsPerWarp = [1, 4, 16], warpsPerCTA = [1, 8, 1], order = [2, 1, 0]}>
#words = #ttg.padded_shared<[64:+8] {order = [2, 1, 0], shape = [8, 4, 16]}>
#words_t = #ttg.padded_shared<[64:+8] {order = [2, 0, 1], shape = [4, 8, 16]}>
#bf16 = #ttg.padded_shared<[128:+16] {order = [2, 1, 0], shape = [8, 4, 32]}>
#words_pin = #tlx.user_layout<#words>
#bf16_pin = #tlx.user_layout<#bf16>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$WORDS:.*]] = #ttg.padded_shared<[64:+8] {order = [2, 1, 0], shape = [8, 4, 16]}>
  // CHECK-DAG: #[[$WORDS_T:.*]] = #ttg.padded_shared<[64:+8] {order = [2, 0, 1], shape = [4, 8, 16]}>
  // CHECK-DAG: #[[$BF16:.*]] = #ttg.padded_shared<[128:+16] {order = [2, 1, 0], shape = [8, 4, 32]}>
  // CHECK-LABEL: @two_pin_view_requirement_stays_on_view
  tt.func public @two_pin_view_requirement_stays_on_view(%w: tensor<8x4x16xi32, #blocked>) -> (tensor<8x4x32xbf16, #blocked1>, tensor<4x8x16xi32, #blocked2>) {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable>
    %words = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable>
    // CHECK: ttg.local_store {{.*}} -> !ttg.memdesc<8x4x16xi32, #[[$WORDS]], #smem, mutable>
    ttg.local_store %w, %words : tensor<8x4x16xi32, #blocked> -> !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable>
    // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<4x8x16xi32, #[[$WORDS_T]], #smem, mutable>
    %t = ttg.memdesc_trans %words {order = array<i32: 1, 0, 2>} : !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<4x8x16xi32, #words_t, #smem, mutable>
    %y = ttg.local_load %t : !ttg.memdesc<4x8x16xi32, #words_t, #smem, mutable> -> tensor<4x8x16xi32, #blocked2>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<8x4x16xi32, #[[$WORDS]], #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #[[$BF16]], #smem, mutable>
    %view = ttg.memdesc_reinterpret %words : !ttg.memdesc<8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #bf16_pin, #smem, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<8x4x32xbf16, #bf16_pin, #smem, mutable> -> !ttg.memdesc<8x4x32xbf16, #bf16, #smem, mutable>
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<8x4x32xbf16, #[[$BF16]], #smem, mutable>
    %x = ttg.local_load %req : !ttg.memdesc<8x4x32xbf16, #bf16, #smem, mutable> -> tensor<8x4x32xbf16, #blocked1>
    tt.return %x, %y : tensor<8x4x32xbf16, #blocked1>, tensor<4x8x16xi32, #blocked2>
  }
}

// -----

// Two pins that order the same bytes differently (#swz on the bf16 buffer,
// #oth on the f16 view) are independent anchors too, and each side reads and
// writes with its own pin: the buffer's requirement stays on its side, and the
// f16 view's transpose keeps the layout derived from the view's pin. Which
// order is right is the kernel's choice.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#oth = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#oth_t = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [0, 1]}>
#swz_pin = #tlx.user_layout<#swz>
#oth_pin = #tlx.user_layout<#oth>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
  // CHECK-DAG: #[[$OTH:.*]] = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0]}>
  // CHECK-DAG: #[[$OTH_T:.*]] = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [0, 1]}>
  // CHECK-LABEL: @two_pins_order_bytes_differently
  tt.func public @two_pins_order_bytes_differently(%v: tensor<64x64xbf16, #blocked>) -> tensor<64x64xf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #swz_pin, #smem, mutable>
    %b = ttg.memdesc_index %a[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable>
    %rb = tlx.require_layout %b : !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swz, #smem, mutable>
    // CHECK: ttg.local_store {{.*}} -> !ttg.memdesc<64x64xbf16, #[[$SWZ]], #smem, mutable>
    ttg.local_store %v, %rb : tensor<64x64xbf16, #blocked> -> !ttg.memdesc<64x64xbf16, #swz, #smem, mutable>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<64x64xbf16, #[[$SWZ]], #smem, mutable> -> !ttg.memdesc<64x64xf16, #[[$OTH]], #smem, mutable>
    %w = ttg.memdesc_reinterpret %b : !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>
    // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<64x64xf16, #[[$OTH_T]], #smem, mutable>
    %t = ttg.memdesc_trans %w {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth_t, #smem, mutable>
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<64x64xf16, #[[$OTH_T]], #smem, mutable>
    %x = ttg.local_load %t : !ttg.memdesc<64x64xf16, #oth_t, #smem, mutable> -> tensor<64x64xf16, #blocked1>
    tt.return %x : tensor<64x64xf16, #blocked1>
  }
}

// -----

// A pinned view of an unpinned buffer is not independent: propagation crosses
// it as on main, so the unpinned source takes the layout that the view's reader
// requires.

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

// It also crosses when the view changes the shape (bf16 [2, 64, 64] read as
// [4, 32, 64]): the unpinned buffer takes the view's swizzled layout.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 8, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#dflt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
#swz_pin = #tlx.user_layout<#swz>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
  // CHECK-LABEL: @pinned_view_of_unpinned_buffer_changes_shape
  tt.func public @pinned_view_of_unpinned_buffer_changes_shape(%v: tensor<2x64x64xbf16, #blocked>) -> tensor<4x32x64xbf16, #blocked> {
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
// of a pinned view (here a same-shape f16 -> bf16 view) inherits the pin. It is
// not independent: propagation crosses both views, and the unpinned source takes
// the layout.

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

// A pinned view that repeats its source's pin (the same #swz on the bf16
// [2, 64, 64] buffer and on its [4, 32, 64] view) is not independent either:
// propagation crosses it, and the unpinned view below it takes the pin.

#blocked = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 8, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#dflt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
#swz_pin = #tlx.user_layout<#swz>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
  // CHECK-LABEL: @view_repeating_source_pin
  tt.func public @view_repeating_source_pin(%v: tensor<2x64x64xbf16, #blocked>) -> tensor<4x32x64xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xbf16, #swz_pin, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<2x64x64xbf16, #swz_pin, #smem, mutable>
    %req = tlx.require_layout %buf : !ttg.memdesc<2x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<2x64x64xbf16, #swz, #smem, mutable>
    ttg.local_store %v, %req : tensor<2x64x64xbf16, #blocked> -> !ttg.memdesc<2x64x64xbf16, #swz, #smem, mutable>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz_pin, #smem, mutable>
    %u = ttg.memdesc_reinterpret %view : !ttg.memdesc<4x32x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<4x32x64xbf16, #dflt, #smem, mutable>
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<4x32x64xbf16, #[[$SWZ]], #smem, mutable>
    %x = ttg.local_load %u : !ttg.memdesc<4x32x64xbf16, #dflt, #smem, mutable> -> tensor<4x32x64xbf16, #blocked>
    tt.return %x : tensor<4x32x64xbf16, #blocked>
  }
}

// -----

// Two pins that order the same bytes alike but are different attributes (a
// swizzled layout counts elements: int32 words [8, 64] with vec 4 and a bf16
// view [8, 128] with vec 8) are independent anchors: the words' layout does not
// reach the view, and its transpose keeps the layout derived from the pinned
// bf16 layout.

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

// A chain of two pinned views over an unpinned buffer: the f16 view pins the
// buffer's bytes as #swz (a pinned view of an unpinned buffer, so propagation
// crosses it, as before), and a bf16 view of it pins another layout, #linA (two
// pins). The requirement of the f16 view's writer reaches the buffer, and the
// requirement below the bf16 view stays on its side.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#dflt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#linA = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 8], [2, 16], [4, 32], [8, 0], [16, 0], [32, 0]]}, alignment = 16>
#swz_pin = #tlx.user_layout<#swz>
#linA_pin = #tlx.user_layout<#linA>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
  // CHECK-DAG: #[[$LINA:.*]] = #ttg.shared_linear<{offset = {{\[\[}}0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 8]
  // CHECK-LABEL: @chain_of_two_pinned_views
  tt.func public @chain_of_two_pinned_views(%v: tensor<64x64xf16, #blocked>) -> tensor<64x64xbf16, #blocked> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #[[$SWZ]], #smem, mutable>
    %a = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #dflt, #smem, mutable>
    %b = ttg.memdesc_index %a[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #dflt, #smem, mutable>
    %v1 = ttg.memdesc_reinterpret %b : !ttg.memdesc<64x64xbf16, #dflt, #smem, mutable> -> !ttg.memdesc<64x64xf16, #swz_pin, #smem, mutable>
    %r1 = tlx.require_layout %v1 : !ttg.memdesc<64x64xf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #swz, #smem, mutable>
    // CHECK: ttg.local_store {{.*}} -> !ttg.memdesc<64x64xf16, #[[$SWZ]], #smem, mutable>
    ttg.local_store %v, %r1 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #swz, #smem, mutable>
    // CHECK: ttg.memdesc_reinterpret {{.*}} : !ttg.memdesc<64x64xf16, #[[$SWZ]], #smem, mutable> -> !ttg.memdesc<64x64xbf16, #[[$LINA]], #smem, mutable>
    %v2 = ttg.memdesc_reinterpret %v1 : !ttg.memdesc<64x64xf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #linA_pin, #smem, mutable>
    %r = tlx.require_layout %v2 : !ttg.memdesc<64x64xbf16, #linA_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #linA, #smem, mutable>
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<64x64xbf16, #[[$LINA]], #smem, mutable>
    %x = ttg.local_load %r : !ttg.memdesc<64x64xbf16, #linA, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    tt.return %x : tensor<64x64xbf16, #blocked>
  }
}

// -----

// The rule does not depend on where the pinned buffer comes from: here the
// words are reached through tlx.local_alias (tlx.local_alloc(..., reuse=...)),
// and the bf16 view is independent as above.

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
  // CHECK-LABEL: @pinned_view_of_local_alias
  tt.func public @pinned_view_of_local_alias(%lo: tensor<4x4x16xi32, #blocked>, %hi: tensor<4x4x16xi32, #blocked>) -> tensor<4x8x32xbf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    %base = ttg.local_alloc : () -> !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable>
    // CHECK: tlx.local_alias {{.*}} -> !ttg.memdesc<1x8x4x16xi32, #[[$WORDS]], #smem, mutable>
    %alloc = tlx.local_alias %base : !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable> -> !ttg.memdesc<1x8x4x16xi32, #words_pin, #smem, mutable>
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
    %x = ttg.local_load %t : !ttg.memdesc<4x8x32xbf16, #bf16_t, #smem, mutable> -> tensor<4x8x32xbf16, #blocked1>
    tt.return %x : tensor<4x8x32xbf16, #blocked1>
  }
}

// -----

// A two-pin f16 view (#oth on a bf16 buffer pinned to #swz) captured by a
// warp_specialize: the partitions read and write it through its pin, and their
// requirement reaches the capture but stays on the view's side, so the
// buffer's transpose keeps the layout derived from the buffer's pin.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#swz_t = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#oth = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#swz_pin = #tlx.user_layout<#swz>
#oth_pin = #tlx.user_layout<#oth>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ_T:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
  // CHECK-DAG: #[[$OTH:.*]] = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0]}>
  // CHECK-LABEL: @two_pin_view_captured_by_warp_specialize
  tt.func public @two_pin_view_captured_by_warp_specialize(%v: tensor<64x64xbf16, #blocked>) -> tensor<64x64xbf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #swz_pin, #smem, mutable>
    %b = ttg.memdesc_index %a[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable>
    ttg.local_store %v, %b : tensor<64x64xbf16, #blocked> -> !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable>
    // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<64x64xbf16, #[[$SWZ_T]], #smem, mutable>
    %tb = ttg.memdesc_trans %b {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swz_t, #smem, mutable>
    %y = ttg.local_load %tb : !ttg.memdesc<64x64xbf16, #swz_t, #smem, mutable> -> tensor<64x64xbf16, #blocked1>
    %w = ttg.memdesc_reinterpret %b : !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>
    ttg.warp_specialize(%w)
    default {
      ttg.warp_yield
    }
    // CHECK: partition0
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<64x64xf16, #[[$OTH]], #smem, mutable>
    partition0(%arg0: !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>) num_warps(4) {
      %r0 = tlx.require_layout %arg0 : !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth, #smem, mutable>
      %x0 = ttg.local_load %r0 : !ttg.memdesc<64x64xf16, #oth, #smem, mutable> -> tensor<64x64xf16, #blocked>
      ttg.local_store %x0, %r0 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #oth, #smem, mutable>
      ttg.warp_return
    }
    // CHECK: partition1
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<64x64xf16, #[[$OTH]], #smem, mutable>
    partition1(%arg1: !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>) num_warps(4) {
      %r1 = tlx.require_layout %arg1 : !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth, #smem, mutable>
      %x1 = ttg.local_load %r1 : !ttg.memdesc<64x64xf16, #oth, #smem, mutable> -> tensor<64x64xf16, #blocked>
      ttg.local_store %x1, %r1 : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #oth, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>) -> ()
    tt.return %y : tensor<64x64xbf16, #blocked1>
  }
}

// -----

// The same through an scf.if that yields the two-pin view: the requirement
// below the scf.if stays on the view's side, and the buffer's transpose keeps
// the layout derived from the buffer's pin.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#swz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#swz_t = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#oth = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0]}>
#swz_pin = #tlx.user_layout<#swz>
#oth_pin = #tlx.user_layout<#oth>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-DAG: #[[$SWZ_T:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
  // CHECK-DAG: #[[$OTH:.*]] = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [1, 0]}>
  // CHECK-LABEL: @two_pin_view_through_scf_if
  tt.func public @two_pin_view_through_scf_if(%v: tensor<64x64xbf16, #blocked>, %c: i1) -> tensor<64x64xbf16, #blocked1> {
    %c0_i32 = arith.constant 0 : i32
    %a = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #swz_pin, #smem, mutable>
    %b = ttg.memdesc_index %a[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable>
    ttg.local_store %v, %b : tensor<64x64xbf16, #blocked> -> !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable>
    // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<64x64xbf16, #[[$SWZ_T]], #smem, mutable>
    %tb = ttg.memdesc_trans %b {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swz_t, #smem, mutable>
    %y = ttg.local_load %tb : !ttg.memdesc<64x64xbf16, #swz_t, #smem, mutable> -> tensor<64x64xbf16, #blocked1>
    %w = ttg.memdesc_reinterpret %b : !ttg.memdesc<64x64xbf16, #swz_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>
    %r = scf.if %c -> (!ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>) {
      scf.yield %w : !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>
    } else {
      scf.yield %w : !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable>
    }
    %rr = tlx.require_layout %r : !ttg.memdesc<64x64xf16, #oth_pin, #smem, mutable> -> !ttg.memdesc<64x64xf16, #oth, #smem, mutable>
    // CHECK: scf.if
    // CHECK: ttg.local_load {{.*}} : !ttg.memdesc<64x64xf16, #[[$OTH]], #smem, mutable>
    %x = ttg.local_load %rr : !ttg.memdesc<64x64xf16, #oth, #smem, mutable> -> tensor<64x64xf16, #blocked>
    ttg.local_store %x, %rr : tensor<64x64xf16, #blocked> -> !ttg.memdesc<64x64xf16, #oth, #smem, mutable>
    tt.return %y : tensor<64x64xbf16, #blocked1>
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
