// RUN: split-file %s %t
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t/mixed.mlir | env TRITON_ALLOW_NPOT=1 triton-opt | FileCheck %s --check-prefix=MIXED
// RUN: env -u TRITON_ALLOW_NPOT triton-opt %t/radix2.mlir | FileCheck %s --check-prefix=RADIX2
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t/multi-cta.mlir --split-input-file --verify-diagnostics | FileCheck %s --check-prefix=MULTI-CTA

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
