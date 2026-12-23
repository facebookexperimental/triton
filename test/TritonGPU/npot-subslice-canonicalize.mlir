// RUN: env TRITON_ALLOW_NPOT=1 triton-opt --canonicalize --split-input-file %s | FileCheck %s

#shared = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [1, 0], [2, 0], [6, 0], [12, 0]]}, alignment = 16>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // The inner slice verifies at offset 0, but offset 4 would touch its tile.
  // CHECK-LABEL: tt.func private @nested_subslice(
  // CHECK: %[[OUTER:.*]] = ttg.memdesc_subslice %arg0[4, 0]
  // CHECK-NEXT: %[[INNER:.*]] = ttg.memdesc_subslice %[[OUTER]][0, 0]
  // CHECK-NEXT: tt.return %[[INNER]]
  tt.func private @nested_subslice(%arg: !ttg.memdesc<16x8xf16, #shared, #smem, mutable>) -> !ttg.memdesc<6x8xf16, #shared, #smem, mutable, 16x8> {
    %outer = ttg.memdesc_subslice %arg [4, 0] : !ttg.memdesc<16x8xf16, #shared, #smem, mutable> -> !ttg.memdesc<12x8xf16, #shared, #smem, mutable, 16x8>
    %inner = ttg.memdesc_subslice %outer [0, 0] : !ttg.memdesc<12x8xf16, #shared, #smem, mutable, 16x8> -> !ttg.memdesc<6x8xf16, #shared, #smem, mutable, 16x8>
    tt.return %inner : !ttg.memdesc<6x8xf16, #shared, #smem, mutable, 16x8>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // Three pipeline stages don't make the layout dimensions NPOT.
  // CHECK-LABEL: tt.func private @nested_subslice_pow2
  // CHECK: %[[FOLDED:.*]] = ttg.memdesc_subslice %arg0[0, 0, 64]
  // CHECK-NEXT: tt.return %[[FOLDED]]
  tt.func private @nested_subslice_pow2(%arg: !ttg.memdesc<3x64x128xf16, #shared, #smem, mutable>) -> !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable, 3x64x128> {
    %outer = ttg.memdesc_subslice %arg [0, 0, 64] : !ttg.memdesc<3x64x128xf16, #shared, #smem, mutable> -> !ttg.memdesc<3x64x64xf16, #shared, #smem, mutable, 3x64x128>
    %inner = ttg.memdesc_subslice %outer [0, 0, 0] : !ttg.memdesc<3x64x64xf16, #shared, #smem, mutable, 3x64x128> -> !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable, 3x64x128>
    tt.return %inner : !ttg.memdesc<3x64x32xf16, #shared, #smem, mutable, 3x64x128>
  }
}
