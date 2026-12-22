// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -verify-diagnostics

// i8 K48's power-of-two part, 16, holds no whole k32 atom.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 32]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 8}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = true, elementBitWidth = 8}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @k48_i8(%a: !ttg.memdesc<128x48xi8, #a, #smem>, %b: !ttg.memdesc<48x128xi8, #b, #smem>, %c: tensor<128x128xi32, #mma>) {
    // expected-error @+1 {{NPOT K 48 doesn't hold whole k32 WGMMA atoms}}
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<128x48xi8, #a, #smem> * !ttg.memdesc<48x128xi8, #b, #smem> -> tensor<128x128xi32, #mma>
    tt.return
  }
}

// -----

// Control: f16 K96's power-of-two part, 32, holds whole k16 atoms.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @k96_f16(%a: !ttg.memdesc<128x96xf16, #a, #smem>, %b: !ttg.memdesc<96x128xf16, #b, #smem>, %c: tensor<128x128xf32, #mma>) {
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<128x96xf16, #a, #smem> * !ttg.memdesc<96x128xf16, #b, #smem> -> tensor<128x128xf32, #mma>
    tt.return
  }
}

// -----

// A pow2 k-slice of an NPOT buffer as an operand: its descriptor would walk
// the allocation's NPOT layout, as for tcgen05.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @k_slice_of_npot_alloc(%a: !ttg.memdesc<128x16xf16, #a, #smem, 128x80>, %b: !ttg.memdesc<16x128xf16, #b, #smem>, %c: tensor<128x128xf32, #mma>) {
    // expected-error @+1 {{NPOT WGMMA operand that is a pow2 view of an NPOT allocation is not yet supported}}
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<128x16xf16, #a, #smem, 128x80> * !ttg.memdesc<16x128xf16, #b, #smem> -> tensor<128x128xf32, #mma>
    tt.return
  }
}

// -----

// A k-slice of an 80x128 B has panels 80 x 64 elements apart, so the view
// cannot be passed to WGMMA as an ordinary power-of-two layout.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @k_slice_of_first_dim_npot_alloc(%a: !ttg.memdesc<64x16xf16, #a, #smem>, %b: !ttg.memdesc<16x128xf16, #b, #smem, 80x128>, %c: tensor<64x128xf32, #mma>) {
    // expected-error @+1 {{NPOT radix-2 access to a view of a buffer with a mixed-radix layout is not yet supported}}
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<64x16xf16, #a, #smem> * !ttg.memdesc<16x128xf16, #b, #smem, 80x128> -> tensor<64x128xf32, #mma>
    tt.return
  }
}

// -----

// Control: an 80x64 B is one radix-2 panel, so its k-slice is admitted.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @k_slice_of_first_dim_npot_radix2_alloc(%a: !ttg.memdesc<64x16xf16, #a, #smem>, %b: !ttg.memdesc<16x64xf16, #b, #smem, 80x64>, %c: tensor<64x64xf32, #mma>) {
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<64x16xf16, #a, #smem> * !ttg.memdesc<16x64xf16, #b, #smem, 80x64> -> tensor<64x64xf32, #mma>
    tt.return
  }
}

// -----

// An N-major B of N 48 without a swizzle: an even count of 16-byte columns
// keeps the row-major pow2 cover, which no descriptor tiles into n48
// instructions.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 48, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @n48_unswizzled_n_major_b(%a: !ttg.memdesc<128x64xf16, #a, #smem>) {
    %b = ttg.local_alloc : () -> !ttg.memdesc<64x48xf16, #b, #smem, mutable>
    %c = arith.constant dense<0.0> : tensor<128x48xf32, #mma>
    // expected-error @+1 {{WGMMA B operand has no shared-memory descriptor for k16 x n48 tiles}}
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<128x64xf16, #a, #smem> * !ttg.memdesc<64x48xf16, #b, #smem, mutable> -> tensor<128x48xf32, #mma>
    tt.return
  }
}

// -----

// Control: N 24 without a swizzle is three 16-byte core-matrix panels
// (INTERLEAVE), which one descriptor steps with its SBO.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 24, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @n24_unswizzled_n_major_b(%a: !ttg.memdesc<128x64xf16, #a, #smem>) {
    %b = ttg.local_alloc : () -> !ttg.memdesc<64x24xf16, #b, #smem, mutable>
    %c = arith.constant dense<0.0> : tensor<128x24xf32, #mma>
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<128x64xf16, #a, #smem> * !ttg.memdesc<64x24xf16, #b, #smem, mutable> -> tensor<128x24xf32, #mma>
    tt.return
  }
}

// -----

// Control: a K-major B of N 80 with the 128B swizzle has its descriptor.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 80, 16]}>
#a = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @n80_k_major_b(%a: !ttg.memdesc<64x64xf16, #a, #smem>) {
    %b = ttg.local_alloc : () -> !ttg.memdesc<64x80xf16, #b, #smem, mutable>
    %c = arith.constant dense<0.0> : tensor<64x80xf32, #mma>
    %d = ttng.warp_group_dot %a, %b, %c : !ttg.memdesc<64x64xf16, #a, #smem> * !ttg.memdesc<64x80xf16, #b, #smem, mutable> -> tensor<64x80xf32, #mma>
    tt.return
  }
}
