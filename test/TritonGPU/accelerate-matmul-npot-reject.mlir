// RUN: env TRITON_ALLOW_NPOT=1 not triton-opt %s --convert-triton-to-tritongpu="target=cuda:80 num-warps=4" --tritongpu-accelerate-matmul 2>&1 | FileCheck %s

// accelerate-matmul fails, once, on an exact NPOT dot that no mma.sync warp
// placement supports, which NpotPad would have padded (16 rows hold 1 warp, and
// 80's 16 columns 2), though converting the dot feeding it revisits it.
// CHECK-NOT: error:
// CHECK: error: exact NPOT dot has no mma.sync placement of its 4 warps; with 1x4: NPOT dot is not yet supported with 4 warps of 8 on dim 1, whose power-of-two part is 16
// CHECK-NOT: error:
tt.func @dot_16x80(%pb: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
  %x = arith.constant dense<1.0> : tensor<16x64xf16>
  %y = arith.constant dense<1.0> : tensor<64x64xf16>
  %c0 = arith.constant dense<0.0> : tensor<16x64xf32>
  %s = tt.dot %x, %y, %c0 : tensor<16x64xf16> * tensor<64x64xf16> -> tensor<16x64xf32>
  %a = arith.truncf %s : tensor<16x64xf32> to tensor<16x64xf16>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x80x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<16x80xf32>
  %d = tt.dot %a, %b, %c : tensor<16x64xf16> * tensor<64x80xf16> -> tensor<16x80xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<16x80x!tt.ptr<f32>>
  tt.store %so, %d : tensor<16x80x!tt.ptr<f32>>
  tt.return
}
