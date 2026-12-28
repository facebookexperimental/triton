// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -tritonamdgpu-optimize-epilogue | FileCheck %s

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 32], isTransposed = true}>
#store = #ttg.linear<{register = [[0, 1], [0, 2], [32, 0], [64, 0], [0, 32]], lane = [[0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 96]}>
#blocked_exact = #ttg.linear<{register = [[0, 1], [0, 2], [8, 0], [64, 0], [0, 32]], lane = [[0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[16, 0], [32, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [128, 96]}>
module attributes {ttg.target = "hip:gfx950", "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @store_mfma(
  // CHECK: tt.store {{.*}} : tensor<128x96x!tt.ptr<f32>, #mma>
  tt.func @store_mfma(%p: !tt.ptr<f32>) {
    %acc = arith.constant dense<0.0> : tensor<128x96xf32, #mma>
    %val = ttg.convert_layout %acc : tensor<128x96xf32, #mma> -> tensor<128x96xf32, #store>
    %ptr = tt.splat %p : !tt.ptr<f32> -> tensor<128x96x!tt.ptr<f32>, #store>
    tt.store %ptr, %val : tensor<128x96x!tt.ptr<f32>, #store>
    tt.return
  }

  // CHECK-LABEL: @store_non_mfma(
  // CHECK: %[[VAL:.*]] = ttg.convert_layout {{.*}} -> tensor<128x96xf32, #[[STORE:linear[0-9]*]]>
  // CHECK: tt.store {{.*}}, %[[VAL]] : tensor<128x96x!tt.ptr<f32>, #[[STORE]]>
  tt.func @store_non_mfma(%p: !tt.ptr<f32>) {
    %acc = arith.constant dense<0.0> : tensor<128x96xf32, #blocked_exact>
    %val = ttg.convert_layout %acc : tensor<128x96xf32, #blocked_exact> -> tensor<128x96xf32, #store>
    %ptr = tt.splat %p : !tt.ptr<f32> -> tensor<128x96x!tt.ptr<f32>, #store>
    tt.store %ptr, %val : tensor<128x96x!tt.ptr<f32>, #store>
    tt.return
  }
}
