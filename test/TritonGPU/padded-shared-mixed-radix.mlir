// RUN: split-file %s %t
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t/mixed.mlir | env TRITON_ALLOW_NPOT=1 triton-opt | FileCheck %s --check-prefix=MIXED
// RUN: env -u TRITON_ALLOW_NPOT triton-opt %t/radix2.mlir | FileCheck %s --check-prefix=RADIX2
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t/multi-cta.mlir --split-input-file --verify-diagnostics | FileCheck %s --check-prefix=MULTI-CTA
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t/mismatched-alloc.mlir --split-input-file --verify-diagnostics

//--- mixed.mlir
// MIXED{LITERAL}: #ttg.padded_shared<[8:+4] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]], block = [], inputRadices = {offset = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3], block = []}, outDimSizes = [192, 256]}>
#layout = #ttg.padded_shared<[8:+4] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]], block = [], inputRadices = {offset = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3], block = []}, outDimSizes = [192, 256]}>
module attributes {test.layout = #layout} {}

//--- radix2.mlir
// RADIX2{LITERAL}: #ttg.padded_shared<[8:+4] {order = [1, 0], shape = [128, 256]}>
#layout = #ttg.padded_shared<[8:+4] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]], block = []}>
module attributes {test.layout = #layout} {}

//--- multi-cta.mlir
// expected-error @+1 {{mixed-radix padded shared layouts require a single CTA}}
#layout = #ttg.padded_shared<[1:+1] {offset = [[1, 0]], block = [[0, 1]], inputRadices = {offset = [3]}, outDimSizes = [3, 2]}>
module attributes {test.layout = #layout} {}

// -----

// MULTI-CTA{LITERAL}: #ttg.padded_shared<[1:+1] {offset = [[1, 0]], block = [[0, 1]]}>
#layout = #ttg.padded_shared<[1:+1] {offset = [[1, 0]], block = [[0, 1]], inputRadices = {offset = [2]}, outDimSizes = [2, 2]}>
module attributes {test.layout = #layout} {}

//--- mismatched-alloc.mlir
// The odd digit's 2048-offset stride is not a multiple of the padding
// interval. Allocation rounds to 64x128, but the fixed layout addresses 64x96.
#pad = #ttg.padded_shared<[4096:+16] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [0, 32]], block = [], inputRadices = {offset = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3], block = []}, outDimSizes = [64, 96]}>
#smem = #ttg.shared_memory
module attributes {ttg.target = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_64x96() {
    // expected-error @+1 {{padded shared layout does not match the per-CTA allocation shape; expected 64, 128, got 64, 96}}
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #pad, #smem, mutable>
    tt.return
  }
}

// -----

// The interval divides the odd digit stride, so the exact allocation stays legal.
#pad = #ttg.padded_shared<[2048:+16] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [0, 32]], block = [], inputRadices = {offset = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3], block = []}, outDimSizes = [64, 96]}>
#smem = #ttg.shared_memory
module attributes {ttg.target = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @padded_64x96_aligned() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #pad, #smem, mutable>
    tt.return
  }
}
