// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --convert-triton-to-tritongpu="target=cuda:80 num-warps=4" --tritongpu-accelerate-matmul --mlir-print-local-scope | FileCheck %s

// pid links two exact NPOT dots no placement suits both of, as when a pass
// after NpotPad links them: 16x96 takes 1x4 first, which would split 80's 16
// over 4 warps, so 64x80 takes the nearest placement it supports, 2x2.
// CHECK: tt.dot {{.*}} -> tensor<16x96xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4]
// CHECK: tt.dot {{.*}} -> tensor<64x80xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]
tt.func @nearest_64x80(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %pc: !tt.ptr<f16>, %pd: !tt.ptr<f16>, %po1: !tt.ptr<f32>, %po2: !tt.ptr<f32>) {
  %pid = tt.get_program_id x : i32
  %pa1 = tt.addptr %pa, %pid : !tt.ptr<f16>, i32
  %sa = tt.splat %pa1 : !tt.ptr<f16> -> tensor<16x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<16x64x!tt.ptr<f16>>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x96x!tt.ptr<f16>>
  %z1 = arith.constant dense<0.0> : tensor<16x96xf32>
  %d1 = tt.dot %a, %b, %z1 : tensor<16x64xf16> * tensor<64x96xf16> -> tensor<16x96xf32>
  %so1 = tt.splat %po1 : !tt.ptr<f32> -> tensor<16x96x!tt.ptr<f32>>
  tt.store %so1, %d1 : tensor<16x96x!tt.ptr<f32>>
  %pc1 = tt.addptr %pc, %pid : !tt.ptr<f16>, i32
  %sc = tt.splat %pc1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
  %c = tt.load %sc : tensor<64x64x!tt.ptr<f16>>
  %sd = tt.splat %pd : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %d = tt.load %sd : tensor<64x80x!tt.ptr<f16>>
  %z2 = arith.constant dense<0.0> : tensor<64x80xf32>
  %d2 = tt.dot %c, %d, %z2 : tensor<64x64xf16> * tensor<64x80xf16> -> tensor<64x80xf32>
  %so2 = tt.splat %po2 : !tt.ptr<f32> -> tensor<64x80x!tt.ptr<f32>>
  tt.store %so2, %d2 : tensor<64x80x!tt.ptr<f32>>
  tt.return
}

// CHECK-LABEL: tt.func @pow2_control
// CHECK: tt.dot {{.*}} -> tensor<16x16xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]
tt.func @pow2_control(%a: tensor<16x64xf16>, %b: tensor<64x16xf16>) -> tensor<16x16xf32> {
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %dot = tt.dot %a, %b, %zero : tensor<16x64xf16> * tensor<64x16xf16> -> tensor<16x16xf32>
  tt.return %dot : tensor<16x16xf32>
}
