// RUN: not triton-opt %s --nvgpu-2cta-transform-loads 2>&1 | FileCheck %s

// release/3.8.x reshapes may carry allow_reorder, which leaves the element
// order unspecified, so a register-built B through one is not split.
// CHECK: error: two_ctas dot: cannot split the B operand across the CTA pair
#blocked1 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked3 = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 1, 32], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttng.two-ctas" = true} {
  tt.func public @allow_reorder_b(%a: !ttg.memdesc<128x64xbf16, #shared, #smem>, %bp: !tt.ptr<f32>, %n: i32, %s64: i64, %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, %i: i32, %j: i32) {
    %true = arith.constant true
    %c1 = arith.constant 1 : i64
    %bd = tt.make_tensor_descriptor %bp, [%n, %n], [%s64, %c1] : !tt.ptr<f32>, !tt.tensordesc<64x128xf32>
    %b = tt.descriptor_load %bd[%i, %j] : !tt.tensordesc<64x128xf32> -> tensor<64x128xf32, #blocked1>
    %r1 = tt.reshape %b allow_reorder : tensor<64x128xf32, #blocked1> -> tensor<1x64x128xf32, #blocked3>
    %r2 = tt.reshape %r1 allow_reorder : tensor<1x64x128xf32, #blocked3> -> tensor<64x128xf32, #blocked1>
    %t = arith.truncf %r2 : tensor<64x128xf32, #blocked1> to tensor<64x128xbf16, #blocked1>
    %s = ttg.local_alloc %t : (tensor<64x128xbf16, #blocked1>) -> !ttg.memdesc<64x128xbf16, #shared, #smem>
    ttng.tc_gen5_mma %a, %s, %acc, %true, %true {two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem>, !ttg.memdesc<64x128xbf16, #shared, #smem>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    tt.return
  }
}
