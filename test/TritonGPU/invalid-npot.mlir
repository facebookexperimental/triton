// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -verify-diagnostics
// Flag-on counterpart of invalid.mlir, which runs with the flag off.

#shared_linear_rows = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [1, 0], [2, 0]]}, alignment = 16>
#smem = #ttg.shared_memory
// expected-error @+1 {{shared linear encoding needs power-of-two layout dimensions}}
tt.func public @shared_linear_npot_rows(%arg0: !ttg.memdesc<3x4xf16, #shared_linear_rows, #smem>) {
  tt.return
}

// -----

// 80x192's dense layout has an odd row digit (stride 1024) and an odd panel
// digit (stride 5120), so a view's origin doesn't XOR into its offsets.
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
// expected-error @+1 {{NPOT mixed-radix access to a view of a buffer with a mixed-radix layout is not yet supported}}
tt.func public @pow2_view_of_mixed_radix_alloc(%arg0: !ttg.memdesc<16x64xf16, #shared, #smem, 80x192>) {
  tt.return
}

// -----

// NVMMA 80x128 passes the upstream shape rule (only its first dim is NPOT), but
// its dense layout has an odd row digit, so a row view's origin doesn't XOR
// into its offsets. The same view of a 128x128 buffer is the control.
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
    // expected-error @+1 {{NPOT mixed-radix access to a view of a buffer with a mixed-radix layout is not yet supported}}
    %s = ttg.memdesc_subslice %a[16, 0] : !ttg.memdesc<80x128xf16, #nvmma, #smem, mutable> -> !ttg.memdesc<16x128xf16, #nvmma, #smem, mutable, 80x128>
    tt.return
  }
}

// -----

// invalid.mlir's flag-dependent cases, with the flag on. An NPOT shape on a
// pow2 alloc shape is legal, and so is a pow2 view of an NPOT allocation.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
tt.func public @memdesc_non_power_of_two_layout_dimension(%arg0: !ttg.memdesc<4x3xi32, #shared, #smem, mutable, 4x4>) {
  tt.return
}
tt.func public @memdesc_non_power_of_two_layout_allocation(%arg0: !ttg.memdesc<2x2xi32, #shared, #smem, mutable, 4x3>) {
  tt.return
}

// -----

#piece_npot = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#part_npot = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #piece_npot}>
#dst_npot = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32} {
  tt.func @memdesc_reshape_partitioned_npot(%d : !ttg.memdesc<192x128xi8, #part_npot, #smem, mutable>) {
    // expected-error @+1 {{NPOT reshape is not yet supported}}
    %0 = ttg.memdesc_reshape %d : !ttg.memdesc<192x128xi8, #part_npot, #smem, mutable> -> !ttg.memdesc<192x2x64xi8, #dst_npot, #smem, mutable>
    tt.return
  }
}
