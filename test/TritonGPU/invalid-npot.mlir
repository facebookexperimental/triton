// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -verify-diagnostics
// Flag-on counterpart of invalid.mlir, which runs with the flag off.

#shared_linear_rows = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [1, 0], [2, 0]]}, alignment = 16>
#smem = #ttg.shared_memory
// expected-error @+1 {{shared linear encoding needs power-of-two layout dimensions}}
tt.func public @shared_linear_npot_rows(%arg0: !ttg.memdesc<3x4xf16, #shared_linear_rows, #smem>) {
  tt.return
}

// -----

// 80x192's 64-column panels sit 5120 elements apart. A 16x128 view's offsets
// span two panels, so its origin (1024 at row 16) can't XOR in; the NPOT
// 16x192 k-slice's loads add it.
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
// Control: the NPOT view of the same buffer is admitted.
tt.func public @npot_view_of_mixed_radix_alloc(%arg0: !ttg.memdesc<16x192xf16, #shared, #smem, 80x192>) {
  tt.return
}
// expected-error @+1 {{NPOT radix-2 access to a view of a buffer with a mixed-radix layout is not yet supported}}
tt.func public @pow2_view_of_mixed_radix_alloc(%arg0: !ttg.memdesc<16x128xf16, #shared, #smem, 80x192>) {
  tt.return
}

// -----

// NVMMA 80x128 passes hasPow2MemDescLayoutShape (only its first dim is NPOT),
// but its two 64-column panels sit 5120 elements apart, so a row view's origin
// can't XOR into its offsets. The same view of a 128x128 buffer is the control.
#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @row_view_of_pow2_alloc() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x128xf16, #nvmma, #smem, mutable>
    %s = ttg.memdesc_subslice %a[16, 0] : !ttg.memdesc<128x128xf16, #nvmma, #smem, mutable> -> !ttg.memdesc<16x128xf16, #nvmma, #smem, mutable, 128x128>
    tt.return
  }
  tt.func public @row_view_of_first_dim_npot_alloc() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<80x128xf16, #nvmma, #smem, mutable>
    // expected-error @+1 {{NPOT radix-2 access to a view of a buffer with a mixed-radix layout is not yet supported}}
    %s = ttg.memdesc_subslice %a[16, 0] : !ttg.memdesc<80x128xf16, #nvmma, #smem, mutable> -> !ttg.memdesc<16x128xf16, #nvmma, #smem, mutable, 80x128>
    tt.return
  }
}

// -----

// invalid.mlir's flag-dependent case, with the flag on: a pow2 view of an NPOT
// allocation is legal.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
tt.func public @memdesc_non_power_of_two_layout_allocation(%arg0: !ttg.memdesc<2x2xi32, #shared, #smem, mutable, 4x3>) {
  tt.return
}

// -----

// A view's origin is only a multiple of its extents' pow2 parts: a 48x144 view
// of 64x192 may sit at column 16, so a 128-wide view of it would read across
// the 64-column panels. Control: a 16-row view keeps the alignment.
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dynamic_view_of_view(%v: !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x192>, %i: i32) {
    // expected-error @+1 {{NPOT subslice of a mixed-radix view to an extent with a larger pow2 part is not yet supported}}
    %d = ttg.memdesc_dynamic_subslice %v [%i, %i] : !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x192> -> !ttg.memdesc<48x128xf16, #shared, #smem, mutable, 64x192>
    tt.return
  }
  tt.func public @static_view_of_view(%v: !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x192>) {
    // expected-error @+1 {{NPOT subslice of a mixed-radix view to an extent with a larger pow2 part is not yet supported}}
    %s = ttg.memdesc_subslice %v [0, 0] : !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x192> -> !ttg.memdesc<48x128xf16, #shared, #smem, mutable, 64x192>
    tt.return
  }
  tt.func public @row_view_of_view(%v: !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x192>) {
    %r = ttg.memdesc_subslice %v [16, 0] : !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x192> -> !ttg.memdesc<16x144xf16, #shared, #smem, mutable, 64x192>
    tt.return
  }
  // A pow2 buffer XORs the origin in, so a 48x144 view of 64x256 at column 16
  // misreads alike. Control: a pow2 view of a pow2 view keeps the alignment.
  tt.func public @view_of_view_pow2_alloc(%v: !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x256>) {
    // expected-error @+1 {{NPOT subslice of a mixed-radix view to an extent with a larger pow2 part is not yet supported}}
    %s = ttg.memdesc_subslice %v [0, 0] : !ttg.memdesc<48x144xf16, #shared, #smem, mutable, 64x256> -> !ttg.memdesc<48x128xf16, #shared, #smem, mutable, 64x256>
    tt.return
  }
  tt.func public @pow2_view_of_view(%v: !ttg.memdesc<32x128xf16, #shared, #smem, mutable, 64x256>) {
    %s = ttg.memdesc_subslice %v [0, 64] : !ttg.memdesc<32x128xf16, #shared, #smem, mutable, 64x256> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable, 64x256>
    tt.return
  }
}
