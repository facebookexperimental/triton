// RUN: triton-opt %s -split-input-file --tritonamdgpu-accelerate-matmul="gfx-arch=gfx950 matrix-instruction-size=0" | FileCheck %s

// A scaled dot whose result layout is an MFMA layout behind a TLX wrapper is
// left for the TLX layout passes instead of being decomposed.

// CHECK-LABEL: tlx_no_verify_mfma_dot_scaled
// CHECK-NOT: tt.dot {{.*}}
// CHECK: tt.dot_scaled {{.*}} lhs = e4m3 rhs = e4m3 {{.*}} -> tensor<256x256xf32, #tlx.no_verify_layout<#mma>>
// CHECK-NOT: tt.dot {{.*}}
#linear = #ttg.linear<{register = [[0, 4], [32, 0], [64, 0], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [[0, 0], [0, 0], [16, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 4], [64, 0], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [[16, 0], [32, 0], [0, 0]], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 4], instrShape = [16, 16, 128], isTransposed = true}>
#nv = #tlx.no_verify_layout<#mma>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @tlx_no_verify_mfma_dot_scaled(%a: tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 32}>>, %a_scale: tensor<256x8xi8, #linear>, %b: tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 32}>>, %b_scale: tensor<256x8xi8, #linear1>) -> tensor<256x256xf32, #nv> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #nv>
    %d = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %cst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 32}>>, tensor<256x8xi8, #linear> * tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 32}>>, tensor<256x8xi8, #linear1> -> tensor<256x256xf32, #nv>
    tt.return %d : tensor<256x256xf32, #nv>
  }
}

// -----

// CHECK: #[[USER:.*]] = #tlx.user_layout<#mma>
// CHECK-LABEL: tlx_user_mfma_dot_scaled
// CHECK-NOT: tt.dot {{.*}}
// CHECK: tt.dot_scaled {{.*}} lhs = e4m3 rhs = e4m3 {{.*}} -> tensor<256x256xf32, #[[USER]]>
// CHECK-NOT: tt.dot {{.*}}
#linear = #ttg.linear<{register = [[0, 4], [32, 0], [64, 0], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [[0, 0], [0, 0], [16, 0]], block = []}>
#linear1 = #ttg.linear<{register = [[0, 4], [64, 0], [128, 0]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp = [[16, 0], [32, 0], [0, 0]], block = []}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 4], instrShape = [16, 16, 128], isTransposed = true}>
#user = #tlx.user_layout<#mma>
#nested = #tlx.no_verify_layout<#user>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @tlx_user_mfma_dot_scaled(%a: tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 32}>>, %a_scale: tensor<256x8xi8, #linear>, %b: tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 32}>>, %b_scale: tensor<256x8xi8, #linear1>) -> tensor<256x256xf32, #user> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #user>
    %d = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %cst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 32}>>, tensor<256x8xi8, #linear> * tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 32}>>, tensor<256x8xi8, #linear1> -> tensor<256x256xf32, #user>
    tt.return %d : tensor<256x256xf32, #user>
  }

  // CHECK-LABEL: tlx_nested_mfma_dot_scaled
  // CHECK-NOT: tt.dot {{.*}}
  // CHECK: tt.dot_scaled {{.*}} lhs = e4m3 rhs = e4m3 {{.*}} -> tensor<256x256xf32, #tlx.no_verify_layout<#[[USER]]>>
  // CHECK-NOT: tt.dot {{.*}}
  tt.func public @tlx_nested_mfma_dot_scaled(%a: tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 32}>>, %a_scale: tensor<256x8xi8, #linear>, %b: tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 32}>>, %b_scale: tensor<256x8xi8, #linear1>) -> tensor<256x256xf32, #nested> {
    %cst = arith.constant dense<0.000000e+00> : tensor<256x256xf32, #nested>
    %d = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %cst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 32}>>, tensor<256x8xi8, #linear> * tensor<256x256xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 32}>>, tensor<256x8xi8, #linear1> -> tensor<256x256xf32, #nested>
    tt.return %d : tensor<256x256xf32, #nested>
  }
}
