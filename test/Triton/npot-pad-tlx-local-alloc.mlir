// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad='num-warps=4' -verify-diagnostics | FileCheck %s

#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#unswizzled = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>

// An explicit shared allocation keeps its exact dense shape where a
// shared encoding for it is legal (unswizzled 104 here).
// CHECK-LABEL: @local_alloc_104_exact
tt.func @local_alloc_104_exact(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: ttg.local_alloc %{{.*}} : (tensor<128x104xf16>) -> !ttg.memdesc<128x104xf16, #{{.*}}, #{{.*}}, mutable>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<128x104x!tt.ptr<f16>>
  %m = ttg.local_alloc %a : (tensor<128x104xf16>) -> !ttg.memdesc<128x104xf16, #unswizzled, #smem, mutable>
  %v = ttg.local_load %m : !ttg.memdesc<128x104xf16, #unswizzled, #smem, mutable> -> tensor<128x104xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  tt.store %so, %v : tensor<128x104x!tt.ptr<f16>>
  tt.return
}

// -----

#smem2 = #ttg.shared_memory
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>

// Where the encoding forces whole atoms (128B swizzle on 104), the
// allocation takes the pow2 cover.
// CHECK-LABEL: @local_alloc_104_cover
tt.func @local_alloc_104_cover(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: ttg.local_alloc %{{.*}} : (tensor<128x128xf16>) -> !ttg.memdesc<128x128xf16, #{{.*}}, #{{.*}}, mutable>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<128x104x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation rows do not tile whole swizzle atoms}}
  %m = ttg.local_alloc %a : (tensor<128x104xf16>) -> !ttg.memdesc<128x104xf16, #swizzled128, #smem2, mutable>
  %v = ttg.local_load %m : !ttg.memdesc<128x104xf16, #swizzled128, #smem2, mutable> -> tensor<128x104xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  tt.store %so, %v : tensor<128x104x!tt.ptr<f16>>
  tt.return
}

// -----

#smem3 = #ttg.shared_memory
#unswizzled3 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>

// Unswizzled rows must still span a multiple of 16B (100 x 2B = 200B does
// not), so this allocation pads to the pow2 cover.
// CHECK-LABEL: @local_alloc_100_cover
tt.func @local_alloc_100_cover(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: ttg.local_alloc %{{.*}} : (tensor<128x128xf16>) -> !ttg.memdesc<128x128xf16, #{{.*}}, #{{.*}}, mutable>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x100x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<128x100x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation rows do not tile whole swizzle atoms}}
  %m = ttg.local_alloc %a : (tensor<128x100xf16>) -> !ttg.memdesc<128x100xf16, #unswizzled3, #smem3, mutable>
  %v = ttg.local_load %m : !ttg.memdesc<128x100xf16, #unswizzled3, #smem3, mutable> -> tensor<128x100xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<128x100x!tt.ptr<f16>>
  tt.store %so, %v : tensor<128x100x!tt.ptr<f16>>
  tt.return
}

// -----

#smem = #ttg.shared_memory
#swz = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#swzT = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>

// A memdesc trans whose result tiles whole swizzle atoms is a legal
// view: the [104,64] slice of the [128,64] cover transposes to
// [64,104] and keeps its exact shape.
// CHECK-LABEL: @memdesc_trans_104
tt.func @memdesc_trans_104(%v: !ttg.memdesc<104x64xf16, #swz, #smem, mutable, 128x64>) {
  // CHECK: ttg.memdesc_trans %{{.*}} : !ttg.memdesc<104x64xf16, #{{.*}}, #{{.*}}, mutable, 128x64> -> !ttg.memdesc<64x104xf16, #{{.*}}, #{{.*}}, mutable, 64x128>
  %t = ttg.memdesc_trans %v {order = array<i32: 1, 0>} : !ttg.memdesc<104x64xf16, #swz, #smem, mutable, 128x64> -> !ttg.memdesc<64x104xf16, #swzT, #smem, mutable, 64x128>
  tt.return
}

// -----

#smem = #ttg.shared_memory
#swz = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#swzT = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>

// Control: the transposed rows (100) are not a multiple of 8, so the
// result does not tile whole swizzle atoms and the view still pads.
tt.func @memdesc_trans_100(%v: !ttg.memdesc<100x64xf16, #swz, #smem, mutable, 128x64>) {
  // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported on ttg.memdesc_trans}}
  // expected-error @+1 {{on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
  %t = ttg.memdesc_trans %v {order = array<i32: 1, 0>} : !ttg.memdesc<100x64xf16, #swz, #smem, mutable, 128x64> -> !ttg.memdesc<64x100xf16, #swzT, #smem, mutable, 64x128>
  tt.return
}

// -----

// A memdesc whose NPOT dim is the first tile dim (no buffer
// count) pads with its tensor: 100 rows take the pow2 cover.
// CHECK-LABEL: @alloc_dim0_npot
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<128x64xf16
// CHECK: ttg.local_load {{.*}} -> tensor<128x64xf16>
#smem = #ttg.shared_memory
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @alloc_dim0_npot(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation rows do not tile whole swizzle atoms}}
  %m = ttg.local_alloc %a : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable>
  %v = ttg.local_load %m : !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable> -> tensor<100x64xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  tt.store %so, %v : tensor<100x64x!tt.ptr<f16>>
  tt.return
}

// -----

// Padding a multi-buffered memdesc pads the tile extents but
// never the buffer count: 3 buffers stay 3.
// CHECK-LABEL: @pipe_dim
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<3x64x128xf16
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64x128xf16
#smem = #ttg.shared_memory
#unswz = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @pipe_dim(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %m = ttg.local_alloc : () -> !ttg.memdesc<3x64x96xf16, #unswz, #smem, mutable>
  %c0 = arith.constant 0 : i32
  %s = ttg.memdesc_index %m[%c0] : !ttg.memdesc<3x64x96xf16, #unswz, #smem, mutable> -> !ttg.memdesc<64x96xf16, #unswz, #smem, mutable>
  %v = ttg.local_load %s : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable> -> tensor<64x96xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation rows do not tile whole swizzle atoms}}
  %ma = ttg.local_alloc %a : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable>
  %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable> -> tensor<100x64xf16>
  %e = tt.expand_dims %v {axis = 0 : i32} : tensor<64x96xf16> -> tensor<1x64x96xf16>
  %b = tt.broadcast %e : tensor<1x64x96xf16> -> tensor<100x64x96xf16>
  %e2 = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
  %b2 = tt.broadcast %e2 : tensor<100x64x1xf16> -> tensor<100x64x96xf16>
  %sum = arith.addf %b, %b2 : tensor<100x64x96xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x96x!tt.ptr<f16>>
  tt.store %so, %sum : tensor<100x64x96x!tt.ptr<f16>>
  tt.return
}

// -----

// Two views of one dense NPOT allocation that pads: every
// descriptor's allocShape is re-derived from the padded source,
// following views of views.
// CHECK-LABEL: @two_views_padded_alloc
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<128x128xf16
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<32x128xf16, #{{.*}}, #{{.*}}, mutable, 128x128>
#smem = #ttg.shared_memory
#unswz = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @two_views_padded_alloc(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %a = ttg.local_alloc : () -> !ttg.memdesc<128x96xf16, #unswz, #smem, mutable>
  %s1 = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<128x96xf16, #unswz, #smem, mutable> -> !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 128x96>
  %s2 = ttg.memdesc_subslice %s1 [32, 0] : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 128x96> -> !ttg.memdesc<32x96xf16, #unswz, #smem, mutable, 128x96>
  %v1 = ttg.local_load %s1 : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 128x96> -> tensor<64x96xf16>
  %v2 = ttg.local_load %s2 : !ttg.memdesc<32x96xf16, #unswz, #smem, mutable, 128x96> -> tensor<32x96xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %ta = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation rows do not tile whole swizzle atoms}}
  %ma = ttg.local_alloc %ta : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable>
  %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable> -> tensor<100x64xf16>
  %e1 = tt.expand_dims %v1 {axis = 0 : i32} : tensor<64x96xf16> -> tensor<1x64x96xf16>
  %b1 = tt.broadcast %e1 : tensor<1x64x96xf16> -> tensor<100x64x96xf16>
  %ea = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
  %ba = tt.broadcast %ea : tensor<100x64x1xf16> -> tensor<100x64x96xf16>
  %sum = arith.addf %b1, %ba : tensor<100x64x96xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x96x!tt.ptr<f16>>
  tt.store %so, %sum : tensor<100x64x96x!tt.ptr<f16>>
  %so2 = tt.splat %po : !tt.ptr<f16> -> tensor<32x96x!tt.ptr<f16>>
  tt.store %so2, %v2 : tensor<32x96x!tt.ptr<f16>>
  tt.return
}
