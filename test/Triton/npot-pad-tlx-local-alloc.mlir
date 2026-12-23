// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad='num-warps=4' -verify-diagnostics | FileCheck %s

#smem = #ttg.shared_memory
#unswizzled = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>

// An explicit shared allocation keeps its exact dense shape where
// the encoding's dense rule holds it; 104 is not a whole number of
// pow2 panels, so even unswizzled it takes the cover here.
// CHECK-LABEL: @local_alloc_104_exact
tt.func @local_alloc_104_exact(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: ttg.local_alloc %{{.*}} : (tensor<128x128xf16>) -> !ttg.memdesc<128x128xf16, #{{.*}}, #{{.*}}, mutable>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<128x104x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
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
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
  %m = ttg.local_alloc %a : (tensor<128x104xf16>) -> !ttg.memdesc<128x104xf16, #swizzled128, #smem2, mutable>
  %v = ttg.local_load %m : !ttg.memdesc<128x104xf16, #swizzled128, #smem2, mutable> -> tensor<128x104xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  tt.store %so, %v : tensor<128x104x!tt.ptr<f16>>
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
  // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
  %m = ttg.local_alloc : () -> !ttg.memdesc<3x64x96xf16, #unswz, #smem, mutable>
  %c0 = arith.constant 0 : i32
  %s = ttg.memdesc_index %m[%c0] : !ttg.memdesc<3x64x96xf16, #unswz, #smem, mutable> -> !ttg.memdesc<64x96xf16, #unswz, #smem, mutable>
  %v = ttg.local_load %s : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable> -> tensor<64x96xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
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
// descriptor's allocShape is taken from the padded source,
// following views of views.
// CHECK-LABEL: @two_views_padded_alloc
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<128x128xf16
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<32x128xf16, #{{.*}}, #{{.*}}, mutable, 128x128>
#smem = #ttg.shared_memory
#unswz = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @two_views_padded_alloc(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
  %a = ttg.local_alloc : () -> !ttg.memdesc<128x96xf16, #unswz, #smem, mutable>
  %s1 = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<128x96xf16, #unswz, #smem, mutable> -> !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 128x96>
  %s2 = ttg.memdesc_subslice %s1 [32, 0] : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 128x96> -> !ttg.memdesc<32x96xf16, #unswz, #smem, mutable, 128x96>
  %v1 = ttg.local_load %s1 : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 128x96> -> tensor<64x96xf16>
  %v2 = ttg.local_load %s2 : !ttg.memdesc<32x96xf16, #unswz, #smem, mutable, 128x96> -> tensor<32x96xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %ta = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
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

// -----

// A trans in a padded component: its result type is taken
// from the padded source, so its alloc shape is the permuted
// padded alloc, not a verbatim copy of the source's.
// CHECK-LABEL: @trans_permutes_padded_alloc
// CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<256x64xf16, #{{.*}}, #{{.*}}, mutable, 256x128>
#smem = #ttg.shared_memory
#unswz = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#unswzT = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 16}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @trans_permutes_padded_alloc(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %st = tt.splat %pa : !tt.ptr<f16> -> tensor<128x160x!tt.ptr<f16>>
  %tt = tt.load %st : tensor<128x160x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
  %a = ttg.local_alloc %tt : (tensor<128x160xf16>) -> !ttg.memdesc<128x160xf16, #unswz, #smem, mutable, 128x256>
  %s1 = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<128x160xf16, #unswz, #smem, mutable, 128x256> -> !ttg.memdesc<64x160xf16, #unswz, #smem, mutable, 128x256>
  %t = ttg.memdesc_trans %s1 {order = array<i32: 1, 0>} : !ttg.memdesc<64x160xf16, #unswz, #smem, mutable, 128x256> -> !ttg.memdesc<160x64xf16, #unswzT, #smem, mutable, 256x128>
  %v = ttg.local_load %t : !ttg.memdesc<160x64xf16, #unswzT, #smem, mutable, 256x128> -> tensor<160x64xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<25x128x!tt.ptr<f16>>
  %ta = tt.load %sa : tensor<25x128x!tt.ptr<f16>>
  %ma = ttg.local_alloc %ta : (tensor<25x128xf16>) -> !ttg.memdesc<25x128xf16, #swizzled128, #smem, mutable>
  %va = ttg.local_load %ma : !ttg.memdesc<25x128xf16, #swizzled128, #smem, mutable> -> tensor<25x128xf16>
  %e = tt.expand_dims %tt {axis = 0 : i32} : tensor<128x160xf16> -> tensor<1x128x160xf16>
  %b = tt.broadcast %e : tensor<1x128x160xf16> -> tensor<25x128x160xf16>
  %e2 = tt.expand_dims %va {axis = 2 : i32} : tensor<25x128xf16> -> tensor<25x128x1xf16>
  %b2 = tt.broadcast %e2 : tensor<25x128x1xf16> -> tensor<25x128x160xf16>
  %sum = arith.addf %b, %b2 : tensor<25x128x160xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<25x128x160x!tt.ptr<f16>>
  tt.store %so, %sum : tensor<25x128x160x!tt.ptr<f16>>
  %so2 = tt.splat %po : !tt.ptr<f16> -> tensor<160x64x!tt.ptr<f16>>
  tt.store %so2, %v : tensor<160x64x!tt.ptr<f16>>
  tt.return
}

// -----

// A pow2 subslice of a padded alloc keeps the padded allocation:
// its allocShape is taken from the padded source, not left at
// the NPOT shape it was typed with.
// CHECK-LABEL: @view_join_pow2_alloc
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<64x64xf16, #{{.*}}, #{{.*}}, mutable, 128x64>
#smem = #ttg.shared_memory
#unswz = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @view_join_pow2_alloc(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %sa0 = tt.splat %pa : !tt.ptr<f16> -> tensor<104x64x!tt.ptr<f16>>
  %a0 = tt.load %sa0 : tensor<104x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
  %alloc = ttg.local_alloc %a0 : (tensor<104x64xf16>) -> !ttg.memdesc<104x64xf16, #unswz, #smem, mutable>
  %s = ttg.memdesc_subslice %alloc [0, 0] : !ttg.memdesc<104x64xf16, #unswz, #smem, mutable> -> !ttg.memdesc<64x64xf16, #unswz, #smem, mutable, 104x64>
  %v = ttg.local_load %s : !ttg.memdesc<64x64xf16, #unswz, #smem, mutable, 104x64> -> tensor<64x64xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %ta = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
  %ma = ttg.local_alloc %ta : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable>
  %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable> -> tensor<100x64xf16>
  %e1 = tt.expand_dims %v {axis = 0 : i32} : tensor<64x64xf16> -> tensor<1x64x64xf16>
  %b1 = tt.broadcast %e1 : tensor<1x64x64xf16> -> tensor<100x64x64xf16>
  %ea = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
  %ba = tt.broadcast %ea : tensor<100x64x1xf16> -> tensor<100x64x64xf16>
  %sum = arith.addf %b1, %ba : tensor<100x64x64xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x64x!tt.ptr<f16>>
  tt.store %so, %sum : tensor<100x64x64x!tt.ptr<f16>>
  tt.return
}

// -----

// Runtime slices keep logical offsets. Row alignment is unchanged, as is
// alignment for a 16-column slice. The final cover aliases the whole source.
// CHECK-LABEL: tt.func @runtime_subslice
// CHECK-SAME: (%[[R:[^:]+]]: i32, %[[C:[^:]+]]: i32,
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[SRC:.*]] = ttg.memdesc_index {{.*}} -> !ttg.memdesc<8x64xf16,
// CHECK: %[[ROW:.*]] = ttg.memdesc_dynamic_subslice %[[SRC]][%[[R]], %[[ZERO]]] {{.*}} -> !ttg.memdesc<1x64xf16, {{.*}}, mutable, 8x64>
// CHECK: ttg.local_load %[[ROW]] {{.*}} -> tensor<1x64xf16>
// CHECK: %[[COL:.*]] = ttg.memdesc_dynamic_subslice %[[SRC]][%[[ZERO]], %[[C]]] {{.*}} -> !ttg.memdesc<8x16xf16, {{.*}}, mutable, 8x64>
// CHECK: ttg.local_load %[[COL]] {{.*}} -> tensor<8x16xf16>
// CHECK-NOT: ttg.memdesc_dynamic_subslice
// CHECK: ttg.local_load %[[SRC]] {{.*}} -> tensor<8x64xf16>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @runtime_subslice(%row: i32, %col: i32, %x: f16, %out: !tt.ptr<f16>) {
    %zero = arith.constant 0 : i32
    %cover = arith.constant 64 : i32
    %tile = tt.splat %x : f16 -> tensor<8x48xf16>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<1x8x48xf16, #shared, #smem, mutable>
    %src = ttg.memdesc_index %buf[%zero] : !ttg.memdesc<1x8x48xf16, #shared, #smem, mutable> -> !ttg.memdesc<8x48xf16, #shared, #smem, mutable>
    ttg.local_store %tile, %src : tensor<8x48xf16> -> !ttg.memdesc<8x48xf16, #shared, #smem, mutable>
    %r = ttg.memdesc_dynamic_subslice %src[%row, %zero] : !ttg.memdesc<8x48xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x48xf16, #shared, #smem, mutable, 8x48>
    %rv = ttg.local_load %r : !ttg.memdesc<1x48xf16, #shared, #smem, mutable, 8x48> -> tensor<1x48xf16>
    %c = ttg.memdesc_dynamic_subslice %src[%zero, %col] : !ttg.memdesc<8x48xf16, #shared, #smem, mutable> -> !ttg.memdesc<8x16xf16, #shared, #smem, mutable, 8x48>
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_load}}
    %cv = ttg.local_load %c : !ttg.memdesc<8x16xf16, #shared, #smem, mutable, 8x48> -> tensor<8x16xf16>
    %prefixCol = arith.muli %col, %cover : i32
    %prefix = ttg.memdesc_dynamic_subslice %src[%zero, %prefixCol] : !ttg.memdesc<8x48xf16, #shared, #smem, mutable> -> !ttg.memdesc<8x40xf16, #shared, #smem, mutable, 8x48>
    %pv = ttg.local_load %prefix : !ttg.memdesc<8x40xf16, #shared, #smem, mutable, 8x48> -> tensor<8x40xf16>
    %i = tt.make_range {start = 0 : i32, end = 48 : i32} : tensor<48xi32>
    %ix = tt.expand_dims %i {axis = 0 : i32} : tensor<48xi32> -> tensor<1x48xi32>
    %rp = tt.splat %out : !tt.ptr<f16> -> tensor<1x48x!tt.ptr<f16>>
    %p = tt.addptr %rp, %ix : tensor<1x48x!tt.ptr<f16>>, tensor<1x48xi32>
    tt.store %p, %rv : tensor<1x48x!tt.ptr<f16>>
    tt.return
  }
}

// -----
// A dynamic column offset can be aligned to the logical tile but not its
// padded cover. Reject before retyping the view.
#smem = #ttg.shared_memory
#unswz = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @dyn_subslice_chain(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>, %off: i32) {
  %a = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 64x128>
  %s = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<64x96xf16, #unswz, #smem, mutable, 64x128> -> !ttg.memdesc<32x96xf16, #unswz, #smem, mutable, 64x128>
  // expected-error @+1 {{offset on axis 1 is not aligned to the padded subslice extent 64}}
  %v = ttg.memdesc_dynamic_subslice %s[%off, %off] : !ttg.memdesc<32x96xf16, #unswz, #smem, mutable, 64x128> -> !ttg.memdesc<32x40xf16, #unswz, #smem, mutable, 64x128>
  %x = ttg.local_load %v : !ttg.memdesc<32x40xf16, #unswz, #smem, mutable, 64x128> -> tensor<32x40xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<25x40x!tt.ptr<f16>>
  %ta = tt.load %sa : tensor<25x40x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
  %ma = ttg.local_alloc %ta : (tensor<25x40xf16>) -> !ttg.memdesc<25x40xf16, #swizzled128, #smem, mutable>
  %va = ttg.local_load %ma : !ttg.memdesc<25x40xf16, #swizzled128, #smem, mutable> -> tensor<25x40xf16>
  %e = tt.expand_dims %x {axis = 0 : i32} : tensor<32x40xf16> -> tensor<1x32x40xf16>
  %b = tt.broadcast %e : tensor<1x32x40xf16> -> tensor<25x32x40xf16>
  %e2 = tt.expand_dims %va {axis = 1 : i32} : tensor<25x40xf16> -> tensor<25x1x40xf16>
  %b2 = tt.broadcast %e2 : tensor<25x1x40xf16> -> tensor<25x32x40xf16>
  %sum = arith.addf %b, %b2 : tensor<25x32x40xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<25x32x40x!tt.ptr<f16>>
  tt.store %so, %sum : tensor<25x32x40x!tt.ptr<f16>>
  tt.return
}

// -----

// A local_store whose memdesc and tensor pad identically is
// admitted in a padded component and retyped with it.
// CHECK-LABEL: @store_padded_component
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<128x64xf16
// CHECK: ttg.local_store {{.*}} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16
#smem = #ttg.shared_memory
#swizzled128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
tt.func @store_padded_component(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
  %tile = ttg.local_alloc %a : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable>
  ttg.local_store %a, %tile : tensor<100x64xf16> -> !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable>
  %v = ttg.local_load %tile : !ttg.memdesc<100x64xf16, #swizzled128, #smem, mutable> -> tensor<100x64xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  tt.store %so, %v : tensor<100x64x!tt.ptr<f16>>
  tt.return
}

// -----

// A rank-1 index of a padded alloc, carried through an scf.for:
// on the init, the iter arg and the result its alloc shape is its
// own shape, as memdesc_index's verifier requires of a pow2 parent.
// CHECK-LABEL: @index_rank1_loop_init
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<64x128xf16
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<128xf16, #{{[^,]*}}, #smem, mutable>
// CHECK: scf.for {{.*}} -> (!ttg.memdesc<128xf16, #{{[^,]*}}, #smem, mutable>)
// CHECK: ttg.local_load {{.*}} : !ttg.memdesc<128xf16, #{{[^,]*}}, #smem, mutable> -> tensor<128xf16>
#smem = #ttg.shared_memory
#nvmma128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#r1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
tt.func @index_rank1_loop_init(%po: !tt.ptr<f16>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
  %a = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #nvmma128, #smem, mutable>
  %r = ttg.memdesc_index %a[%c0] : !ttg.memdesc<64x96xf16, #nvmma128, #smem, mutable> -> !ttg.memdesc<96xf16, #r1, #smem, mutable, 64x96>
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%v = %r) -> (!ttg.memdesc<96xf16, #r1, #smem, mutable, 64x96>) : i32 {
    scf.yield %v : !ttg.memdesc<96xf16, #r1, #smem, mutable, 64x96>
  }
  %x = ttg.local_load %res : !ttg.memdesc<96xf16, #r1, #smem, mutable, 64x96> -> tensor<96xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<96x!tt.ptr<f16>>
  tt.store %so, %x : tensor<96x!tt.ptr<f16>>
  tt.return
}

// -----

// A local_load into an illegal encoded NPOT tensor rejects at the
// load: a store or sourced alloc consuming the tensor judges only its
// memdesc, so the tensor would otherwise retype unchecked.
#lin40 = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16]], warp = [[0], [0]], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [96]}>
#sw40 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem40 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @load_illegal_encoded_in_padded(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<96x!tt.ptr<f16>>
    %a = tt.load %s : tensor<96x!tt.ptr<f16>>
    %m = ttg.local_alloc %a : (tensor<96xf16>) -> !ttg.memdesc<96xf16, #sw40, #smem40, mutable>
    // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported for tensor<96xf16, #ttg.linear}}
    // expected-error @+1 {{'ttg.local_load' op on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
    %v = ttg.local_load %m : !ttg.memdesc<96xf16, #sw40, #smem40, mutable> -> tensor<96xf16, #lin40>
    ttg.local_store %v, %m : tensor<96xf16, #lin40> -> !ttg.memdesc<96xf16, #sw40, #smem40, mutable>
    tt.return
  }
}

// -----

// An illegal encoded NPOT tensor yielded through a loop is rejected:
// no op that forwards it, terminator or loop, is exempt, so the first
// op the pass reaches, its producer, takes the error.
#lin41 = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16]], warp = [[0], [0]], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [96]}>
#sw41 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem41 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @yield_illegal_tensor(%p: !tt.ptr<f16>, %n: i32) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<96x!tt.ptr<f16>>
    %a = tt.load %s : tensor<96x!tt.ptr<f16>>
    %m = ttg.local_alloc %a : (tensor<96xf16>) -> !ttg.memdesc<96xf16, #sw41, #smem41, mutable>
    // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported for tensor<96xf16, #ttg.linear}}
    // expected-error @+1 {{'ttg.local_load' op on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
    %v = ttg.local_load %m : !ttg.memdesc<96xf16, #sw41, #smem41, mutable> -> tensor<96xf16, #lin41>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %v) -> (tensor<96xf16, #lin41>) : i32 {
      scf.yield %x : tensor<96xf16, #lin41>
    }
    ttg.local_store %r, %m : tensor<96xf16, #lin41> -> !ttg.memdesc<96xf16, #sw41, #smem41, mutable>
    tt.return
  }
}

// -----

// A padded memdesc carried through scf.for is admitted, and so are
// loads from it: the loop only forwards it, so its init, region
// argument and result pad together.
// CHECK-LABEL: @loop_carried_padded_memdesc
// CHECK: scf.for {{.*}} -> (!ttg.memdesc<64x128xf16, #{{.*}}, #{{.*}}, mutable>)
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#nv42 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem42 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @loop_carried_padded_memdesc(%p: !tt.ptr<f16>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %m = ttg.local_alloc : () -> !ttg.memdesc<64x104xf16, #nv42, #smem42, mutable>
    %so = tt.splat %p : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %m) -> (!ttg.memdesc<64x104xf16, #nv42, #smem42, mutable>) : i32 {
      %w = ttg.local_load %x : !ttg.memdesc<64x104xf16, #nv42, #smem42, mutable> -> tensor<64x104xf16>
      tt.store %so, %w : tensor<64x104x!tt.ptr<f16>>
      scf.yield %x : !ttg.memdesc<64x104xf16, #nv42, #smem42, mutable>
    }
    %v = ttg.local_load %r : !ttg.memdesc<64x104xf16, #nv42, #smem42, mutable> -> tensor<64x104xf16>
    tt.store %so, %v : tensor<64x104x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// A padded memdesc carried through scf.while is admitted, and so are
// a view and a load of its region argument: the while only forwards
// it, so its init, both regions' arguments and its result pad together.
// CHECK-LABEL: @while_carried_padded_memdesc
// CHECK: scf.while {{.*}} : (!ttg.memdesc<2x64x128xf16, #{{.*}}, #{{.*}}, mutable>, i32)
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#nv43 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem43 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @while_carried_padded_memdesc(%p: !tt.ptr<f16>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %m = ttg.local_alloc : () -> !ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable>
    %so = tt.splat %p : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
    %r:2 = scf.while (%x = %m, %i = %c0) : (!ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable>, i32) -> (!ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable>, i32) {
      %go = arith.cmpi slt, %i, %n : i32
      scf.condition(%go) %x, %i : !ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable>, i32
    } do {
    ^bb0(%y: !ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable>, %j: i32):
      %t = ttg.memdesc_index %y[%c0] : !ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable> -> !ttg.memdesc<64x104xf16, #nv43, #smem43, mutable>
      %w = ttg.local_load %t : !ttg.memdesc<64x104xf16, #nv43, #smem43, mutable> -> tensor<64x104xf16>
      tt.store %so, %w : tensor<64x104x!tt.ptr<f16>>
      %j1 = arith.addi %j, %c1 : i32
      scf.yield %y, %j1 : !ttg.memdesc<2x64x104xf16, #nv43, #smem43, mutable>, i32
    }
    tt.return
  }
}

// -----

// A padded memdesc carried into a nested loop is admitted: the inner
// iter arg's init is the outer iter arg, a block argument that pads
// with its component like the alloc it forwards.
// CHECK-LABEL: @nested_loop_padded_memdesc
// CHECK: scf.for {{.*}} -> (!ttg.memdesc<2x64x128xf16
// CHECK: scf.for {{.*}} -> (!ttg.memdesc<2x64x128xf16
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#nv44 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem44 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @nested_loop_padded_memdesc(%p: !tt.ptr<f16>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %m = ttg.local_alloc : () -> !ttg.memdesc<2x64x104xf16, #nv44, #smem44, mutable>
    %so = tt.splat %p : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%x = %m) -> (!ttg.memdesc<2x64x104xf16, #nv44, #smem44, mutable>) : i32 {
      %r2 = scf.for %k = %c0 to %n step %c1 iter_args(%y = %x) -> (!ttg.memdesc<2x64x104xf16, #nv44, #smem44, mutable>) : i32 {
        %t = ttg.memdesc_index %y[%c1] : !ttg.memdesc<2x64x104xf16, #nv44, #smem44, mutable> -> !ttg.memdesc<64x104xf16, #nv44, #smem44, mutable>
        %w = ttg.local_load %t : !ttg.memdesc<64x104xf16, #nv44, #smem44, mutable> -> tensor<64x104xf16>
        tt.store %so, %w : tensor<64x104x!tt.ptr<f16>>
        scf.yield %y : !ttg.memdesc<2x64x104xf16, #nv44, #smem44, mutable>
      }
      scf.yield %r2 : !ttg.memdesc<2x64x104xf16, #nv44, #smem44, mutable>
    }
    tt.return
  }
}

// -----

// A padded buffer captured into a warp_specialize partition is
// admitted, with a view and a load of the partition argument: the
// capture only forwards it, so both sides pad together.
// CHECK-LABEL: @ws_capture_padded_memdesc
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x64x128xf16
// CHECK: partition0(%{{.*}}: !ttg.memdesc<2x64x128xf16
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#nv45 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem45 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_capture_padded_memdesc(%p: !tt.ptr<f16>) {
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %m = ttg.local_alloc : () -> !ttg.memdesc<2x64x104xf16, #nv45, #smem45, mutable>
    ttg.warp_specialize(%m, %p)
    default {
      ttg.warp_yield
    }
    partition0(%b: !ttg.memdesc<2x64x104xf16, #nv45, #smem45, mutable>, %pi: !tt.ptr<f16>) num_warps(4) {
      %c0 = arith.constant 0 : i32
      %t = ttg.memdesc_index %b[%c0] : !ttg.memdesc<2x64x104xf16, #nv45, #smem45, mutable> -> !ttg.memdesc<64x104xf16, #nv45, #smem45, mutable>
      %w = ttg.local_load %t : !ttg.memdesc<64x104xf16, #nv45, #smem45, mutable> -> tensor<64x104xf16>
      %so = tt.splat %pi : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
      tt.store %so, %w : tensor<64x104x!tt.ptr<f16>>
      ttg.warp_return
    } : (!ttg.memdesc<2x64x104xf16, #nv45, #smem45, mutable>, !tt.ptr<f16>) -> ()
    tt.return
  }
}

// -----

// A WS barrier array with an NPOT stage count, captured with a
// descriptor that pads the capture, pads to pow2 with its slots.
// CHECK-LABEL: @ws_barrier_array_3
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<4xi64
// CHECK: ttg.memdesc_index {{.*}} : !ttg.memdesc<4xi64, {{.*}}> -> !ttg.memdesc<1xi64
// CHECK: ttng.init_barrier
// CHECK: partition0(%{{.*}}: !ttg.memdesc<4xi64
#bar46 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem46 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_barrier_array_3(%desc: !tt.tensordesc<128x32xbf16>) {
    %c0 = arith.constant 0 : i32
    %bars = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #bar46, #smem46, mutable>
    %b0 = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<3xi64, #bar46, #smem46, mutable> -> !ttg.memdesc<1xi64, #bar46, #smem46, mutable>
    ttng.init_barrier %b0, 1 : !ttg.memdesc<1xi64, #bar46, #smem46, mutable>
    ttg.warp_specialize(%bars, %desc)
    default {
      ttg.warp_yield
    }
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.warp_specialize.partitions}}
    partition0(%a: !ttg.memdesc<3xi64, #bar46, #smem46, mutable>, %d: !tt.tensordesc<128x32xbf16>) num_warps(4) {
      %c0i = arith.constant 0 : i32
      %bi = ttg.memdesc_index %a[%c0i] : !ttg.memdesc<3xi64, #bar46, #smem46, mutable> -> !ttg.memdesc<1xi64, #bar46, #smem46, mutable>
      ttng.wait_barrier %bi, %c0i : !ttg.memdesc<1xi64, #bar46, #smem46, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<3xi64, #bar46, #smem46, mutable>, !tt.tensordesc<128x32xbf16>) -> ()
    tt.return
  }
}

// -----

// Control: a pow2 barrier array (4 stages) is left as it is.
// CHECK-LABEL: @ws_barrier_array_4
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<4xi64
// CHECK: partition0(%{{.*}}: !ttg.memdesc<4xi64
#bar47 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem47 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_barrier_array_4(%desc: !tt.tensordesc<128x32xbf16>) {
    %c0 = arith.constant 0 : i32
    %bars = ttg.local_alloc : () -> !ttg.memdesc<4xi64, #bar47, #smem47, mutable>
    %b0 = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<4xi64, #bar47, #smem47, mutable> -> !ttg.memdesc<1xi64, #bar47, #smem47, mutable>
    ttng.init_barrier %b0, 1 : !ttg.memdesc<1xi64, #bar47, #smem47, mutable>
    ttg.warp_specialize(%bars, %desc)
    default {
      ttg.warp_yield
    }
    partition0(%a: !ttg.memdesc<4xi64, #bar47, #smem47, mutable>, %d: !tt.tensordesc<128x32xbf16>) num_warps(4) {
      %c0i = arith.constant 0 : i32
      %bi = ttg.memdesc_index %a[%c0i] : !ttg.memdesc<4xi64, #bar47, #smem47, mutable> -> !ttg.memdesc<1xi64, #bar47, #smem47, mutable>
      ttng.wait_barrier %bi, %c0i : !ttg.memdesc<1xi64, #bar47, #smem47, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<4xi64, #bar47, #smem47, mutable>, !tt.tensordesc<128x32xbf16>) -> ()
    tt.return
  }
}

// -----

// A local_store into an index slot of the whole allocation is
// admitted in a padded component: the slot pads as the allocation
// does, so the store stays in its own extent (cf. @store_narrower_view).
// CHECK-LABEL: @store_index_slot
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<64x128xf16
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<128xf16
// CHECK: ttg.local_store {{.*}} : tensor<128xf16> -> !ttg.memdesc<128xf16
#smem = #ttg.shared_memory
#nvmma128 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#r1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
tt.func @store_index_slot(%pa: !tt.ptr<f16>) {
  %c0 = arith.constant 0 : i32
  // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
  %a = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #nvmma128, #smem, mutable>
  %r = ttg.memdesc_index %a[%c0] : !ttg.memdesc<64x96xf16, #nvmma128, #smem, mutable> -> !ttg.memdesc<96xf16, #r1, #smem, mutable, 64x96>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<96x!tt.ptr<f16>>
  %v = tt.load %sa : tensor<96x!tt.ptr<f16>>
  ttg.local_store %v, %r : tensor<96xf16> -> !ttg.memdesc<96xf16, #r1, #smem, mutable, 64x96>
  tt.return
}

// -----

// A local_load whose result is a legal encoded NPOT tensor in a
// padded component rejects: the legal-encoded guard runs before the
// shared-memory admission, which would admit and retype the load.
#mma2 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8, 16]}>
#s26 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @load_legal_encoded_in_padded(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %pf: !tt.ptr<f32>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<64x64x!tt.ptr<f16>>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
    %b = tt.load %sb : tensor<64x104x!tt.ptr<f16>>
    %sf = tt.splat %pf : !tt.ptr<f32> -> tensor<64x104x!tt.ptr<f32>>
    %f = tt.load %sf : tensor<64x104x!tt.ptr<f32>>
    %buf = ttg.local_alloc %f : (tensor<64x104xf32>) -> !ttg.memdesc<64x104xf32, #s26, #smem, mutable>
    // expected-error @+1 {{'ttg.local_load' op with a legal encoded NPOT tensor in a padded component is unsupported}}
    %v = ttg.local_load %buf : !ttg.memdesc<64x104xf32, #s26, #smem, mutable> -> tensor<64x104xf32, #mma2>
    // expected-remark @+1 {{NPOT dot is not yet supported without an MMA target}}
    %d = tt.dot %a, %b, %v : tensor<64x64xf16> * tensor<64x104xf16> -> tensor<64x104xf32, #mma2>
    tt.return
  }
}
