// RUN: triton-opt %s -split-input-file --tritonamdgpu-accelerate-matmul="gfx-arch=gfx950 matrix-instruction-size=32" | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [2, 4], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [8, 1], order = [1, 0]}>

// CHECK: #mma = #ttg.amd_mfma<{{.*}}warpsPerCTA = [8, 1], instrShape = [32, 32,
// CHECK-LABEL: tt.func public @scaled_dot_narrow_n
// CHECK: tt.dot_scaled
// CHECK-SAME: -> tensor<256x16xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @scaled_dot_narrow_n(
      %a: tensor<256x256xf8E4M3FN, #blocked>, %b: tensor<256x16xf8E4M3FN, #blocked>,
      %sa: tensor<256x8xi8, #scale>, %sb: tensor<16x8xi8, #scale>,
      %out: tensor<256x16x!tt.ptr<f32>, #blocked>) {
    %zero = arith.constant dense<0.0> : tensor<256x16xf32, #blocked>
    %acc = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x256xf8E4M3FN, #blocked>, tensor<256x8xi8, #scale> * tensor<256x16xf8E4M3FN, #blocked>, tensor<16x8xi8, #scale> -> tensor<256x16xf32, #blocked>
    tt.store %out, %acc : tensor<256x16x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [2, 4], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [8, 1], order = [1, 0]}>

// CHECK: #mma = #ttg.amd_mfma<{{.*}}warpsPerCTA = [4, 2], instrShape = [32, 32,
// CHECK-LABEL: tt.func public @scaled_dot_full_n
// CHECK: tt.dot_scaled
// CHECK-SAME: -> tensor<256x64xf32, #mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @scaled_dot_full_n(
      %a: tensor<256x256xf8E4M3FN, #blocked>, %b: tensor<256x64xf8E4M3FN, #blocked>,
      %sa: tensor<256x8xi8, #scale>, %sb: tensor<64x8xi8, #scale>,
      %out: tensor<256x64x!tt.ptr<f32>, #blocked>) {
    %zero = arith.constant dense<0.0> : tensor<256x64xf32, #blocked>
    %acc = tt.dot_scaled %a scale %sa, %b scale %sb, %zero lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x256xf8E4M3FN, #blocked>, tensor<256x8xi8, #scale> * tensor<256x64xf8E4M3FN, #blocked>, tensor<64x8xi8, #scale> -> tensor<256x64xf32, #blocked>
    tt.store %out, %acc : tensor<256x64x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
