// RUN: triton-opt -split-input-file --tlx-propagate-layout --verify-diagnostics %s | FileCheck %s

// Two readers of one allocation require shared layouts that no single layout
// satisfies (a kWidth 4 read wants the padded layout, a kWidth 2 read a
// swizzled one): the pass names the allocation and both readers.

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#padded = #ttg.padded_shared<[512:+32] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [2, 0], [4, 0], [8, 0], [1, 0], [16, 0], [32, 0]], block = []}>
#swizzled = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @conflicting_requirements(%ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked>) -> (tensor<64x64xbf16, #blocked>, tensor<64x64xbf16, #blocked>) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{readers of this shared memory allocation require conflicting layouts; pin its layout with `tlx.local_alloc(..., layout=...)`}}
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked> -> <64x64xbf16, #shared, #smem, mutable>
    %req4 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #padded, #smem, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.padded_shared<[512:+32]}}
    %a = ttg.local_load %req4 : !ttg.memdesc<64x64xbf16, #padded, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    %req2 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #swizzled, #smem, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>}}
    %b = ttg.local_load %req2 : !ttg.memdesc<64x64xbf16, #swizzled, #smem, mutable> -> tensor<64x64xbf16, #blocked>
    tt.return %a, %b : tensor<64x64xbf16, #blocked>, tensor<64x64xbf16, #blocked>
  }
}

// -----

// Readers that go through a transposed view and a subslice of the allocation
// ask for the same layout once their requirements are mapped back onto the
// allocation, so they do not conflict: the allocation takes that layout.

#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared1_t = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#rowmajor = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#colmajor = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
#smem1 = #ttg.shared_memory
// CHECK-DAG: #[[$ROW:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
// CHECK-DAG: #[[$COL:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [0, 1]}>
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @compatible_sibling_views
  // CHECK-NOT: tlx.require_layout
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #[[$ROW]], #smem, mutable>
  // CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<64x64xbf16, #[[$COL]], #smem, mutable>
  // CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<32x64xbf16, #[[$ROW]], #smem, mutable, 64x64>
  // CHECK-NOT: tlx.require_layout
  // CHECK: tt.return
  tt.func public @compatible_sibling_views() -> (tensor<64x64xbf16, #blocked1>, tensor<64x64xbf16, #blocked1>, tensor<32x64xbf16, #blocked1>) {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared1, #smem1, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared1, #smem1, mutable> -> !ttg.memdesc<64x64xbf16, #shared1, #smem1, mutable>
    %req = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared1, #smem1, mutable> -> !ttg.memdesc<64x64xbf16, #rowmajor, #smem1, mutable>
    %a = ttg.local_load %req : !ttg.memdesc<64x64xbf16, #rowmajor, #smem1, mutable> -> tensor<64x64xbf16, #blocked1>
    %trans = ttg.memdesc_trans %buf {order = array<i32: 1, 0>} : !ttg.memdesc<64x64xbf16, #shared1, #smem1, mutable> -> !ttg.memdesc<64x64xbf16, #shared1_t, #smem1, mutable>
    %req_t = tlx.require_layout %trans : !ttg.memdesc<64x64xbf16, #shared1_t, #smem1, mutable> -> !ttg.memdesc<64x64xbf16, #colmajor, #smem1, mutable>
    %b = ttg.local_load %req_t : !ttg.memdesc<64x64xbf16, #colmajor, #smem1, mutable> -> tensor<64x64xbf16, #blocked1>
    %sub = ttg.memdesc_subslice %buf[0, 0] : !ttg.memdesc<64x64xbf16, #shared1, #smem1, mutable> -> !ttg.memdesc<32x64xbf16, #shared1, #smem1, mutable, 64x64>
    %req_s = tlx.require_layout %sub : !ttg.memdesc<32x64xbf16, #shared1, #smem1, mutable, 64x64> -> !ttg.memdesc<32x64xbf16, #rowmajor, #smem1, mutable, 64x64>
    %c = ttg.local_load %req_s : !ttg.memdesc<32x64xbf16, #rowmajor, #smem1, mutable, 64x64> -> tensor<32x64xbf16, #blocked1>
    tt.return %a, %b, %c : tensor<64x64xbf16, #blocked1>, tensor<64x64xbf16, #blocked1>, tensor<32x64xbf16, #blocked1>
  }
}

// -----

// A reader behind an independent pinned view of the allocation does not count:
// the view's int32 [64, 32] linear layout carries its shape and is not valid on
// the bf16 [64, 64] allocation. Only the two conflicting direct readers are
// named.

#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#padded2 = #ttg.padded_shared<[512:+32] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [2, 0], [4, 0], [8, 0], [1, 0], [16, 0], [32, 0]], block = []}>
#swizzled2 = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#words2 = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]]}, alignment = 16>
#words2_pin = #tlx.user_layout<#words2>
#smem2 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @conflicting_requirements_beside_pinned_view(%ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked2>) -> (tensor<64x64xbf16, #blocked2>, tensor<64x64xbf16, #blocked2>, tensor<64x32xi32, #blocked3>) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{readers of this shared memory allocation require conflicting layouts; pin its layout with `tlx.local_alloc(..., layout=...)`}}
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared2, #smem2, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked2> -> <64x64xbf16, #shared2, #smem2, mutable>
    %req4 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x64xbf16, #padded2, #smem2, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.padded_shared<[512:+32]}}
    %a = ttg.local_load %req4 : !ttg.memdesc<64x64xbf16, #padded2, #smem2, mutable> -> tensor<64x64xbf16, #blocked2>
    %req2 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x64xbf16, #swizzled2, #smem2, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>}}
    %b = ttg.local_load %req2 : !ttg.memdesc<64x64xbf16, #swizzled2, #smem2, mutable> -> tensor<64x64xbf16, #blocked2>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<64x64xbf16, #shared2, #smem2, mutable> -> !ttg.memdesc<64x32xi32, #words2_pin, #smem2, mutable>
    %reqw = tlx.require_layout %view : !ttg.memdesc<64x32xi32, #words2_pin, #smem2, mutable> -> !ttg.memdesc<64x32xi32, #words2, #smem2, mutable>
    %c = ttg.local_load %reqw : !ttg.memdesc<64x32xi32, #words2, #smem2, mutable> -> tensor<64x32xi32, #blocked3>
    tt.return %a, %b, %c : tensor<64x64xbf16, #blocked2>, tensor<64x64xbf16, #blocked2>, tensor<64x32xi32, #blocked3>
  }
}

// -----

// A pinned view of a slice starts its layout at the slice's first byte, so it
// is independent even when it keeps the shape: its reader does not count, and
// only the two conflicting direct readers are named.

#blocked5 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared5 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#padded5 = #ttg.padded_shared<[512:+32] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [2, 0], [4, 0], [8, 0], [1, 0], [16, 0], [32, 0]], block = []}>
#swizzled5 = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#half5 = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0]]}, alignment = 16>
#half5_pin = #tlx.user_layout<#half5>
#smem5 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @conflicting_requirements_beside_pinned_view_of_slice(%ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked5>) -> (tensor<64x64xbf16, #blocked5>, tensor<64x64xbf16, #blocked5>, tensor<32x64xf16, #blocked5>) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{readers of this shared memory allocation require conflicting layouts; pin its layout with `tlx.local_alloc(..., layout=...)`}}
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared5, #smem5, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared5, #smem5, mutable> -> !ttg.memdesc<64x64xbf16, #shared5, #smem5, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked5> -> <64x64xbf16, #shared5, #smem5, mutable>
    %req4 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared5, #smem5, mutable> -> !ttg.memdesc<64x64xbf16, #padded5, #smem5, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.padded_shared<[512:+32]}}
    %a = ttg.local_load %req4 : !ttg.memdesc<64x64xbf16, #padded5, #smem5, mutable> -> tensor<64x64xbf16, #blocked5>
    %req2 = tlx.require_layout %buf : !ttg.memdesc<64x64xbf16, #shared5, #smem5, mutable> -> !ttg.memdesc<64x64xbf16, #swizzled5, #smem5, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>}}
    %b = ttg.local_load %req2 : !ttg.memdesc<64x64xbf16, #swizzled5, #smem5, mutable> -> tensor<64x64xbf16, #blocked5>
    %half = ttg.memdesc_subslice %buf[32, 0] : !ttg.memdesc<64x64xbf16, #shared5, #smem5, mutable> -> !ttg.memdesc<32x64xbf16, #shared5, #smem5, mutable, 64x64>
    %view = ttg.memdesc_reinterpret %half : !ttg.memdesc<32x64xbf16, #shared5, #smem5, mutable, 64x64> -> !ttg.memdesc<32x64xf16, #half5_pin, #smem5, mutable>
    %rv = tlx.require_layout %view : !ttg.memdesc<32x64xf16, #half5_pin, #smem5, mutable> -> !ttg.memdesc<32x64xf16, #half5, #smem5, mutable>
    %c = ttg.local_load %rv : !ttg.memdesc<32x64xf16, #half5, #smem5, mutable> -> tensor<32x64xf16, #blocked5>
    tt.return %a, %b, %c : tensor<64x64xbf16, #blocked5>, tensor<64x64xbf16, #blocked5>, tensor<32x64xf16, #blocked5>
  }
}

// -----

// A reader behind a pinned view that orders the allocation's bytes the same way
// (bf16 [2, 64, 64] read as [4, 32, 64] with one swizzled layout) reads the
// allocation's layout, so its requirement conflicts with the direct reader's.

#blocked4 = #ttg.blocked<{sizePerThread = [1, 1, 8], threadsPerWarp = [1, 8, 8], warpsPerCTA = [4, 1, 1], order = [2, 1, 0]}>
#dflt4 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#swz4 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>
#other4 = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [2, 1, 0]}>
#swz4_pin = #tlx.user_layout<#swz4>
#smem4 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @conflict_through_view_with_same_byte_order(%v: tensor<2x64x64xbf16, #blocked4>) -> (tensor<2x64x64xbf16, #blocked4>, tensor<4x32x64xbf16, #blocked4>) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{readers of this shared memory allocation require conflicting layouts; pin its layout with `tlx.local_alloc(..., layout=...)`}}
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x2x64x64xbf16, #dflt4, #smem4, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x2x64x64xbf16, #dflt4, #smem4, mutable> -> !ttg.memdesc<2x64x64xbf16, #dflt4, #smem4, mutable>
    ttg.local_store %v, %buf : tensor<2x64x64xbf16, #blocked4> -> !ttg.memdesc<2x64x64xbf16, #dflt4, #smem4, mutable>
    %rd = tlx.require_layout %buf : !ttg.memdesc<2x64x64xbf16, #dflt4, #smem4, mutable> -> !ttg.memdesc<2x64x64xbf16, #other4, #smem4, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 4, order = [2, 1, 0]}>}}
    %a = ttg.local_load %rd : !ttg.memdesc<2x64x64xbf16, #other4, #smem4, mutable> -> tensor<2x64x64xbf16, #blocked4>
    %view = ttg.memdesc_reinterpret %buf : !ttg.memdesc<2x64x64xbf16, #dflt4, #smem4, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz4_pin, #smem4, mutable>
    %req = tlx.require_layout %view : !ttg.memdesc<4x32x64xbf16, #swz4_pin, #smem4, mutable> -> !ttg.memdesc<4x32x64xbf16, #swz4, #smem4, mutable>
    // expected-note @+1 {{this 'ttg.local_load' requires the allocation layout #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [2, 1, 0]}>}}
    %x = ttg.local_load %req : !ttg.memdesc<4x32x64xbf16, #swz4, #smem4, mutable> -> tensor<4x32x64xbf16, #blocked4>
    tt.return %a, %x : tensor<2x64x64xbf16, #blocked4>, tensor<4x32x64xbf16, #blocked4>
  }
}
