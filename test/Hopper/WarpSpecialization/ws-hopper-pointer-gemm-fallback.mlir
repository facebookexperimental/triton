// RUN: split-file %s %t
// RUN: cat %t/layouts.mlir %t/prefetch-init.mlir %t/for-open %t/prefetch-dot %t/for-close | triton-opt --nvgpu-warp-specialization="capability=90 num-stages=3 smem-budget=232448" --verify-diagnostics | FileCheck %s --check-prefix=PREFETCH --implicit-check-not=ttg.warp_specialize
// RUN: cat %t/layouts.mlir %t/prefetch-init.mlir %t/while-open %t/prefetch-dot %t/while-close | triton-opt --nvgpu-warp-specialization="capability=90 num-stages=3 smem-budget=232448" --verify-diagnostics | FileCheck %s --check-prefix=PREFETCH --implicit-check-not=ttg.warp_specialize
// RUN: cat %t/layouts.mlir %t/descriptor.mlir | triton-opt --nvgpu-warp-specialization="capability=90 num-stages=3 smem-budget=232448" 2>&1 | FileCheck %s --check-prefix=WS --implicit-check-not="Hopper AutoWS does not support pointer-loaded shared"
// RUN: sed -e 's/@descriptor_gemm/@mixed_gemm/' -e 's/%b: !tt.tensordesc<32x128xf16, #shared1>/%b: tensor<32x128x!tt.ptr<f16>, #blocked>/' -e '/%lb = tt.descriptor_load/r %t/pointer-b.mlir' -e '/%lb = tt.descriptor_load/d' -e '/sb = ttg.local_alloc/s/, ttg.partition = array<i32: 1>//' %t/descriptor.mlir > %t/mixed.mlir
// RUN: cat %t/layouts.mlir %t/mixed.mlir | triton-opt --nvgpu-warp-specialization="capability=90 num-stages=3 smem-budget=232448" 2>&1 | FileCheck %s --check-prefix=WS --implicit-check-not="Hopper AutoWS does not support pointer-loaded shared"
// WS: ttg.warp_specialize
// PREFETCH: ttng.warp_group_dot
//--- layouts.mlir
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
//--- descriptor.mlir
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true} {
  tt.func public @descriptor_gemm(%a: !tt.tensordesc<128x32xf16, #shared>, %b: !tt.tensordesc<32x128xf16, #shared1>, %K: i32, %out: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %r = scf.for %iv = %c0 to %K step %c32 iter_args(%acc = %zero) -> (tensor<128x128xf32, #mma>)  : i32 {
      %la = tt.descriptor_load %a[%c0, %iv] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<128x32xf16, #shared> -> tensor<128x32xf16, #blocked1>
      %sa = ttg.local_alloc %la {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : (tensor<128x32xf16, #blocked1>) -> !ttg.memdesc<128x32xf16, #shared, #smem>
      %lb = tt.descriptor_load %b[%iv, %c0] {loop.cluster = 2 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<32x128xf16, #shared1> -> tensor<32x128xf16, #blocked>
      %sb = ttg.local_alloc %lb {loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 1>} : (tensor<32x128xf16, #blocked>) -> !ttg.memdesc<32x128xf16, #shared1, #smem>
      %d = ttng.warp_group_dot %sa, %sb, %acc {inputPrecision = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 0>} : !ttg.memdesc<128x32xf16, #shared, #smem> * !ttg.memdesc<32x128xf16, #shared1, #smem> -> tensor<128x128xf32, #mma>
      scf.yield %d : tensor<128x128xf32, #mma>
    } {tt.num_stages = 3 : i32, tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32], ttg.partition.types = ["computation", "load"], ttg.warp_specialize.tag = 0 : i32}
    %pc = tt.splat %out : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #mma>
    tt.store %pc, %r {ttg.partition = array<i32: 0>} : tensor<128x128x!tt.ptr<f32>, #mma>
    tt.return
  }
}
//--- pointer-b.mlir
      %lb = tt.load %b {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<32x128x!tt.ptr<f16>, #blocked>
//--- prefetch-init.mlir
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true} {
  tt.func private @pointer_prefetch(%pa: tensor<128x32x!tt.ptr<f16>, #blocked1>, %first: tensor<128x32xf16, #blocked1>, %b: !tt.tensordesc<32x128xf16, #shared1>, %K: i32) -> tensor<128x128xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %zero = arith.constant dense<0.0> : tensor<128x128xf32, #mma>
    %bval = tt.descriptor_load %b[%c0, %c0] : !tt.tensordesc<32x128xf16, #shared1> -> tensor<32x128xf16, #blocked>
    %sb = ttg.local_alloc %bval : (tensor<32x128xf16, #blocked>) -> !ttg.memdesc<32x128xf16, #shared1, #smem>
    // expected-warning @+1 {{Hopper AutoWS does not support pointer-loaded shared WGMMA operands: the loop has no descriptor-fed WGMMA}}
//--- for-open
    %r:2 = scf.for %iv = %c0 to %K step %c32 iter_args(%acc = %zero, %a_tile = %first) -> (tensor<128x128xf32, #mma>, tensor<128x32xf16, #blocked1>) : i32 {
//--- prefetch-dot
      %sa = ttg.local_alloc %a_tile {loop.cluster = 0 : i32, loop.stage = 2 : i32} : (tensor<128x32xf16, #blocked1>) -> !ttg.memdesc<128x32xf16, #shared, #smem>
      %dot = ttng.warp_group_dot %sa, %sb, %acc {inputPrecision = 0 : i32, loop.cluster = 0 : i32, loop.stage = 2 : i32, ttg.partition = array<i32: 0>} : !ttg.memdesc<128x32xf16, #shared, #smem> * !ttg.memdesc<32x128xf16, #shared1, #smem> -> tensor<128x128xf32, #mma>
//--- for-close
      %an = tt.load %pa {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x32x!tt.ptr<f16>, #blocked1>
      scf.yield %dot, %an : tensor<128x128xf32, #mma>, tensor<128x32xf16, #blocked1>
    } {tt.num_stages = 3 : i32, tt.scheduled_max_stage = 2 : i32, tt.warp_specialize, ttg.partition.stages = [0 : i32, 0 : i32], ttg.partition.types = ["computation", "load"], ttg.warp_specialize.tag = 0 : i32}
    tt.return %r#0 : tensor<128x128xf32, #mma>
  }
}
//--- while-open
    %r:3 = scf.while (%i = %c0, %bound = %K, %old = %zero, %tile = %first) : (i32, i32, tensor<128x128xf32, #mma>, tensor<128x32xf16, #blocked1>) -> (i32, tensor<128x128xf32, #mma>, tensor<128x32xf16, #blocked1>) {
      %go = arith.cmpi slt, %i, %bound : i32
      scf.condition(%go) %i, %old, %tile : i32, tensor<128x128xf32, #mma>, tensor<128x32xf16, #blocked1>
    } do {
    ^bb0(%iv: i32, %acc: tensor<128x128xf32, #mma>, %a_tile: tensor<128x32xf16, #blocked1>):
//--- while-close
      %next = arith.addi %iv, %c32 : i32
      %an = tt.load %pa {loop.cluster = 2 : i32, loop.stage = 0 : i32} : tensor<128x32x!tt.ptr<f16>, #blocked1>
      scf.yield %next, %K, %dot, %an : i32, i32, tensor<128x128xf32, #mma>, tensor<128x32xf16, #blocked1>
    } attributes {tt.warp_specialize}
    tt.return %r#1 : tensor<128x128xf32, #mma>
  }
}
