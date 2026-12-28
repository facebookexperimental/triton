// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --triton-npot-pad=target=cuda:80 --convert-triton-to-tritongpu="target=cuda:80 num-warps=4" --tritongpu-accelerate-matmul --mlir-print-local-scope | FileCheck %s
// RUN: sed -n '/^tt.func @pow2_control/,/^}$/p' %s | env -u TRITON_ALLOW_NPOT triton-opt --convert-triton-to-tritongpu="target=cuda:80 num-warps=4" --tritongpu-accelerate-matmul --mlir-print-local-scope | FileCheck %s --check-prefix=OFF

// The shared program id links two stored dots. The later 64x80 dot converts
// first at 2x2. The 16x96 dot cannot reuse that split and picks 1x4.
// CHECK-LABEL: @nearest_64x80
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

// Batched dots use their own M/N preference even when they share a program id.
// CHECK-LABEL: @batched_peers
// CHECK: tt.dot {{.*}} -> tensor<2x48x64xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 1, 2]
// CHECK: tt.dot {{.*}} -> tensor<2x128x48xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2, 1]
tt.func @batched_peers(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
  %id = tt.get_program_id x : i32
  %a = arith.constant dense<1.0> : tensor<2x48x64xf16>
  %b = arith.constant dense<1.0> : tensor<2x64x64xf16>
  %c = arith.constant dense<0.0> : tensor<2x48x64xf32>
  %d = tt.dot %a, %b, %c : tensor<2x48x64xf16> * tensor<2x64x64xf16> -> tensor<2x48x64xf32>
  %pp = tt.addptr %p, %id : !tt.ptr<f32>, i32
  %s = tt.splat %pp : !tt.ptr<f32> -> tensor<2x48x64x!tt.ptr<f32>>
  tt.store %s, %d : tensor<2x48x64x!tt.ptr<f32>>
  %e = arith.constant dense<1.0> : tensor<2x128x64xf16>
  %f = arith.constant dense<1.0> : tensor<2x64x48xf16>
  %g = arith.constant dense<0.0> : tensor<2x128x48xf32>
  %h = tt.dot %e, %f, %g : tensor<2x128x64xf16> * tensor<2x64x48xf16> -> tensor<2x128x48xf32>
  %qq = tt.addptr %q, %id : !tt.ptr<f32>, i32
  %u = tt.splat %qq : !tt.ptr<f32> -> tensor<2x128x48x!tt.ptr<f32>>
  tt.store %u, %h : tensor<2x128x48x!tt.ptr<f32>>
  tt.return
}

// OFF-LABEL: @pow2_control
// OFF-COUNT-2: tt.dot {{.*}} -> tensor<32x32xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1]
// CHECK-LABEL: @pow2_control
// CHECK-COUNT-2: tt.dot {{.*}} -> tensor<32x32xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1]
tt.func @pow2_control(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>) -> tensor<32x32xf32> {
  %zero = arith.constant dense<0.0> : tensor<32x32xf32>
  %first = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
  %next = arith.truncf %first : tensor<32x32xf32> to tensor<32x32xf16>
  %second = tt.dot %next, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
  tt.return %second : tensor<32x32xf32>
}
