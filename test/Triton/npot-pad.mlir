// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad -verify-diagnostics | FileCheck %s

// CHECK-LABEL: @copy
tt.func @copy(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  // CHECK: %[[RANGE:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  // CHECK: %[[N:.*]] = arith.constant dense<96> : tensor<128xi32>
  // CHECK: %[[LIVE:.*]] = arith.cmpi slt, %[[RANGE]], %[[N]] : tensor<128xi32>
  // CHECK: tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 3072 registers x lanes x warps, their pow2 layouts 1024}}
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %sp = tt.splat %src : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %p = tt.addptr %sp, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  // CHECK: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<128xf32>
  // CHECK: %[[X:.*]] = tt.load %{{[^, ]+}}, %[[LIVE]], %[[ZERO]] : tensor<128x!tt.ptr<f32>>
  %x = tt.load %p : tensor<96x!tt.ptr<f32>>
  // CHECK: %[[Y:.*]] = arith.addf %[[X]], %{{.*}} : tensor<128xf32>
  %one = arith.constant dense<1.0> : tensor<96xf32>
  %y = arith.addf %x, %one : tensor<96xf32>
  %dp = tt.splat %dst : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %q = tt.addptr %dp, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  // CHECK: tt.store %{{.*}}, %[[Y]], %[[LIVE]] : tensor<128x!tt.ptr<f32>>
  tt.store %q, %y : tensor<96x!tt.ptr<f32>>
  tt.return
}

// -----

// A user mask is and-ed with the live mask; `other` is kept. [4,48] pads at four
// warps: its mixed-radix layout takes a larger total in-dim size than the
// padded one (384 vs 256).
// CHECK-LABEL: @user_mask
tt.func @user_mask(%ptr: !tt.ptr<f16>, %c: i1) {
  // CHECK: %[[RANGE:.*]] = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  // CHECK: %[[CMP:.*]] = arith.cmpi slt, %[[RANGE]]
  // CHECK: %[[ROW:.*]] = tt.expand_dims %[[CMP]] {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
  // CHECK: %[[LIVE:.*]] = tt.broadcast %[[ROW]] : tensor<1x64xi1> -> tensor<4x64xi1>
  // CHECK: %[[USER:.*]] = arith.constant dense<2.000000e+00> : tensor<4x64xf16>
  // CHECK: %[[MASK:.*]] = arith.andi %{{.*}}, %[[LIVE]] : tensor<4x64xi1>
  // CHECK: tt.load %{{[^, ]+}}, %[[MASK]], %[[USER]] : tensor<4x64x!tt.ptr<f16>>
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 1536 registers x lanes x warps, their pow2 layouts 1024}}
  %p = tt.splat %ptr : !tt.ptr<f16> -> tensor<4x48x!tt.ptr<f16>>
  %m = tt.splat %c : i1 -> tensor<4x48xi1>
  %other = arith.constant dense<2.0> : tensor<4x48xf16>
  %x = tt.load %p, %m, %other : tensor<4x48x!tt.ptr<f16>>
  tt.return
}

// -----

// Two padded dims: one compare per dim, and-ed.
// CHECK-LABEL: @two_dims
tt.func @two_dims(%ptr: !tt.ptr<f32>) {
  // CHECK: tt.make_range {end = 4 : i32, start = 0 : i32}
  // CHECK: %[[ROWS:.*]] = tt.broadcast %{{.*}} : tensor<4x1xi1> -> tensor<4x128xi1>
  // CHECK: tt.make_range {end = 128 : i32, start = 0 : i32}
  // CHECK: %[[COLS:.*]] = tt.broadcast %{{.*}} : tensor<1x128xi1> -> tensor<4x128xi1>
  // CHECK: %[[LIVE:.*]] = arith.andi %[[ROWS]], %[[COLS]] : tensor<4x128xi1>
  // CHECK: tt.store %{{.*}}, %{{.*}}, %[[LIVE]] : tensor<4x128x!tt.ptr<f32>>
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 2304 registers x lanes x warps, their pow2 layouts 1024}}
  %p = tt.splat %ptr : !tt.ptr<f32> -> tensor<3x96x!tt.ptr<f32>>
  %v = arith.constant dense<1.0> : tensor<3x96xf32>
  tt.store %p, %v : tensor<3x96x!tt.ptr<f32>>
  tt.return
}

// -----

// Loop-carried values are retyped.
// CHECK-LABEL: @loop
tt.func @loop(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 1536 registers x lanes x warps, their pow2 layouts 512}}
  %init = arith.constant dense<0.0> : tensor<96xf32>
  // CHECK: scf.for {{.*}} iter_args(%{{.*}} = %{{.*}}) -> (tensor<128xf32>)
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<96xf32>) : i32 {
    %next = arith.addf %acc, %acc : tensor<96xf32>
    scf.yield %next : tensor<96xf32>
  }
  tt.return
}

// -----

// [3,32] -> [96] pads only the group's leading dim.
// CHECK-LABEL: @reshape_lead
tt.func @reshape_lead(%x: !tt.ptr<f32>) {
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 1152 registers x lanes x warps, their pow2 layouts 384}}
  %s = tt.splat %x : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
  %v = tt.load %s : tensor<3x32x!tt.ptr<f32>>
  // CHECK: tt.reshape %{{.*}} : tensor<4x32xf32> -> tensor<128xf32>
  %r = tt.reshape %v : tensor<3x32xf32> -> tensor<96xf32>
  tt.return
}

// -----

// Packed FP4 loads are legal, but have no scalar zero attribute.
// CHECK-LABEL: @copy_packed_fp4
// CHECK: %[[PACKED_LIVE:.*]] = arith.cmpi slt
// CHECK: tt.load %{{[^, ]+}}, %[[PACKED_LIVE]] : tensor<128x!tt.ptr<!tt.fp4e2m1x2>>
tt.func @copy_packed_fp4(%src: !tt.ptr<!tt.fp4e2m1x2>, %dst: !tt.ptr<!tt.fp4e2m1x2>) {
  // expected-remark @+1 {{NPOT tensors pad:}}
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %s = tt.splat %src : !tt.ptr<!tt.fp4e2m1x2> -> tensor<96x!tt.ptr<!tt.fp4e2m1x2>>
  %p = tt.addptr %s, %r : tensor<96x!tt.ptr<!tt.fp4e2m1x2>>, tensor<96xi32>
  %x = tt.load %p : tensor<96x!tt.ptr<!tt.fp4e2m1x2>>
  %d = tt.splat %dst : !tt.ptr<!tt.fp4e2m1x2> -> tensor<96x!tt.ptr<!tt.fp4e2m1x2>>
  %q = tt.addptr %d, %r : tensor<96x!tt.ptr<!tt.fp4e2m1x2>>, tensor<96xi32>
  tt.store %q, %x : tensor<96x!tt.ptr<!tt.fp4e2m1x2>>
  tt.return
}

// -----

// A pow2 kernel is unchanged.
// CHECK-LABEL: @pow2
tt.func @pow2(%p: tensor<128x!tt.ptr<f32>>) {
  // CHECK-NOT: arith.cmpi
  // CHECK: tt.load %{{[^, ]+}} : tensor<128x!tt.ptr<f32>>
  %x = tt.load %p : tensor<128x!tt.ptr<f32>>
  tt.return
}

// -----

// [32,3] pads to [32,4], which moves element k to lane 4*(k/3) + k%3, so live
// lane k of the result gathers that lane and the pad lanes gather lane 0.
// CHECK-LABEL: @reshape_trailing
// CHECK: %[[LOAD:.*]] = tt.load {{.*}} : tensor<32x4x!tt.ptr<f32>>
// CHECK: %[[K:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32}
// CHECK: arith.constant dense<96>
// CHECK: %[[LIVE:.*]] = arith.cmpi ult, %[[K]]
// CHECK: arith.constant dense<3>
// CHECK: %[[J:.*]] = arith.remui %[[K]]
// CHECK: arith.constant dense<3>
// CHECK: %[[I:.*]] = arith.divui %[[K]]
// CHECK: arith.constant dense<4>
// CHECK: %[[I4:.*]] = arith.muli %[[I]]
// CHECK: %[[IDX:.*]] = arith.addi %[[J]], %[[I4]]
// CHECK: %[[SEL:.*]] = arith.select %[[LIVE]], %[[IDX]]
// CHECK: %[[FLAT:.*]] = tt.reshape %[[LOAD]] : tensor<32x4xf32> -> tensor<128xf32>
// CHECK: tt.gather %[[FLAT]][%[[SEL]]] {axis = 0 : i32}
tt.func @reshape_trailing(%x: !tt.ptr<f32>) {
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 1152 registers x lanes x warps, their pow2 layouts 384}}
  %s = tt.splat %x : !tt.ptr<f32> -> tensor<32x3x!tt.ptr<f32>>
  %v = tt.load %s : tensor<32x3x!tt.ptr<f32>>
  %r = tt.reshape %v : tensor<32x3xf32> -> tensor<96xf32>
  tt.return
}

// -----

// An exact connected component keeps the reshape that @reshape_trailing turns
// into a gather: at four warps the 384 range and its 128x3 view fill a total
// in-dim size of 384, where padded wastes 128.
// CHECK-LABEL: @reshape_trailing_exact
tt.func @reshape_trailing_exact() {
  %r = tt.make_range {end = 384 : i32, start = 0 : i32} : tensor<384xi32>
  // CHECK: tt.reshape %{{.*}} : tensor<384xi32> -> tensor<128x3xi32>
  %s = tt.reshape %r : tensor<384xi32> -> tensor<128x3xi32>
  tt.return
}

// -----

// A reshape of a padded dim pads with its source group.
// CHECK-LABEL: @reshape_reorder
tt.func @reshape_reorder(%x: !tt.ptr<f32>) {
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 1152 registers x lanes x warps, their pow2 layouts 384}}
  %s = tt.splat %x : !tt.ptr<f32> -> tensor<3x32x!tt.ptr<f32>>
  // CHECK: %[[V:.*]] = tt.load
  %v = tt.load %s : tensor<3x32x!tt.ptr<f32>>
  // CHECK: tt.reshape %[[V]] : tensor<4x32xf32> -> tensor<128xf32>
  %r = tt.reshape %v : tensor<3x32xf32> -> tensor<96xf32>
  tt.return
}

// -----

// Lane 4i+j of the [32,4] result gathers element 3i+j when j < 3, and the
// gathered order is kept.
// CHECK-LABEL: @reshape_reorder_trailing
// CHECK: %[[LOAD:.*]] = tt.load
// CHECK: %[[L:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32}
// CHECK: arith.constant dense<4>
// CHECK: %[[J:.*]] = arith.remui %[[L]]
// CHECK: arith.constant dense<3>
// CHECK: %[[LIVE:.*]] = arith.cmpi ult, %[[J]]
// CHECK: arith.constant dense<4>
// CHECK: %[[I:.*]] = arith.divui %[[L]]
// CHECK: arith.constant dense<3>
// CHECK: %[[I3:.*]] = arith.muli %[[I]]
// CHECK: %[[IDX:.*]] = arith.addi %[[J]], %[[I3]]
// CHECK: %[[SEL:.*]] = arith.select %[[LIVE]], %[[IDX]]
// CHECK: %[[G:.*]] = tt.gather %[[LOAD]][%[[SEL]]] {axis = 0 : i32}
// CHECK: tt.reshape %[[G]] : tensor<128xf32> -> tensor<32x4xf32>
tt.func @reshape_reorder_trailing(%x: !tt.ptr<f32>) {
  // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 1152 registers x lanes x warps, their pow2 layouts 384}}
  %s = tt.splat %x : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %v = tt.load %s : tensor<96x!tt.ptr<f32>>
  %r = tt.reshape %v : tensor<96xf32> -> tensor<32x3xf32>
  tt.return
}

// -----

// A pow2 reshape is unchanged.
// CHECK-LABEL: @reshape_reorder_pow2
tt.func @reshape_reorder_pow2(%v: tensor<4x32xf32>) {
  // CHECK: tt.reshape %{{.*}} : tensor<4x32xf32> -> tensor<128xf32>
  %r = tt.reshape %v : tensor<4x32xf32> -> tensor<128xf32>
  tt.return
}

// -----

tt.func @range_overflow() {
  // expected-remark @+2 {{NPOT tensors pad: their mixed-radix layouts take 384 registers x lanes x warps, their pow2 layouts 128}}
  // expected-error @+1 {{'tt.make_range' op with an NPOT extent whose padded end overflows i32 is unsupported}}
  %r = tt.make_range {end = 2147483643 : i32, start = 2147483547 : i32} : tensor<96xi32>
  tt.return
}

// -----

tt.func @non_splat() {
  // expected-remark @+2 {{NPOT tensors pad: their mixed-radix layouts take 384 registers x lanes x warps, their pow2 layouts 128}}
  // expected-error @+1 {{'arith.constant' op with a non-splat NPOT value is unsupported}}
  %c = arith.constant dense<[0, 1, 2]> : tensor<3xi32>
  tt.return
}

// -----

// expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on tt.func}}
tt.func @impure_asm(%x: tensor<96xi32>) {
  // expected-error @+1 {{'tt.elementwise_inline_asm' op with side effects on an NPOT tensor is unsupported}}
  %y = tt.elementwise_inline_asm "mov.b32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = false} %x : tensor<96xi32> -> tensor<96xi32>
  tt.return
}

// -----

// expected-remark @+2 {{NPOT mixed-radix layout is not yet supported on tt.func}}
// expected-error @+1 {{'tt.func' op with an NPOT tensor or memdesc in its signature is unsupported}}
tt.func @signature(%x: tensor<96xf32>) {
  tt.return
}

// -----

// The converter keeps a given encoding, so the pad pass rejects an encoded NPOT
// tensor, even a mixed-radix one at a size whose exact connected component it
// would allow.
#linear = #ttg.linear<{register = [[128], [256], [512]], lane = [[1], [2], [4], [8], [16]], warp = [[32], [64]], block = [], inputRadices = {register = [2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [1536]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
tt.func @encoded(%x: !tt.ptr<f32>) {
  // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported for tensor<1536x!tt.ptr<f32>, #ttg.linear}}
  // expected-error @+1 {{'tt.splat' op on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
  %s = tt.splat %x : !tt.ptr<f32> -> tensor<1536x!tt.ptr<f32>, #linear>
  %v = tt.load %s : tensor<1536x!tt.ptr<f32>, #linear>
  tt.store %s, %v : tensor<1536x!tt.ptr<f32>, #linear>
  tt.return
}
}

// -----

// expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on tt.func}}
tt.func @unknown_op(%a: tensor<48xf32>) {
  // expected-error @+1 {{'tt.print' op on an NPOT tensor is unsupported}}
  tt.print " a: " {hex = false, isSigned = array<i32: 0>} : %a : tensor<48xf32>
  tt.return
}

// -----

// A memdesc's first dim counts buffers: 3 barriers, and three 64 tiles.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
// CHECK-LABEL: @multi_buffer
tt.func @multi_buffer(%x: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<3xi64
  %bars = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #shared, #smem, mutable>
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<3x64xf32
  %a = ttg.local_alloc : () -> !ttg.memdesc<3x64xf32, #shared, #smem, mutable>
  // CHECK-COUNT-2: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64xf32
  %b0 = ttg.memdesc_index %a[%c0] : !ttg.memdesc<3x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
  %b1 = ttg.memdesc_index %a[%c1] : !ttg.memdesc<3x64xf32, #shared, #smem, mutable> -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
  // CHECK: ttg.local_store %{{.*}} : tensor<64xf32> -> !ttg.memdesc<64xf32
  ttg.local_store %x, %b0 : tensor<64xf32> -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
  // CHECK: ttg.local_load %{{.*}} -> tensor<64xf32>
  %y = ttg.local_load %b1 : !ttg.memdesc<64xf32, #shared, #smem, mutable> -> tensor<64xf32>
  tt.return %y : tensor<64xf32>
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
tt.func @multi_buffer_npot_tile() {
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x96xf32
  %a = ttg.local_alloc : () -> !ttg.memdesc<2x96xf32, #shared, #smem, mutable>
  tt.return
}

// -----

// A local_store into an exact swizzled alloc keeps the stored tensor exact:
// mixed-radix runs lower it.
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
// CHECK-LABEL: @local_store_exact
tt.func @local_store_exact() {
  %x = arith.constant dense<1.0> : tensor<96x128xf16>
  // CHECK: ttg.local_alloc : () -> !ttg.memdesc<96x128xf16
  %a = ttg.local_alloc : () -> !ttg.memdesc<96x128xf16, #shared, #smem, mutable>
  // CHECK: ttg.local_store %{{.*}} : tensor<96x128xf16> -> !ttg.memdesc<96x128xf16
  ttg.local_store %x, %a : tensor<96x128xf16> -> !ttg.memdesc<96x128xf16, #shared, #smem, mutable>
  tt.return
}

// -----

// A lone descriptor has no priced tensor: both layout sums are
// zero, so the cost comparison must not pad it.
// CHECK-LABEL: @desc_only
// CHECK: tt.make_tensor_descriptor %{{.*}} : !tt.ptr<f32>, !tt.tensordesc<128x96xf32>
tt.func @desc_only(%ptr: !tt.ptr<f32>, %m: i32, %n: i32, %s: i64) {
  %c1 = arith.constant 1 : i64
  %desc = tt.make_tensor_descriptor %ptr, [%m, %n], [%s, %c1] : !tt.ptr<f32>, !tt.tensordesc<128x96xf32>
  tt.return
}

// -----

// Pin: a swizzle-0 NVMMA tile is dense at any row count under
// the encoding's own rule, so 100 rows stay exact. The parent
// keeps this exact too; it pins the rule, not this diff.
// CHECK-LABEL: @alloc_swizzle0_rows100
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<100x64xf16
// CHECK: ttg.local_load {{.*}} -> tensor<100x64xf16>
#smem100 = #ttg.shared_memory
#unswz100 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
tt.func @alloc_swizzle0_rows100(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
  %m = ttg.local_alloc %a : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #unswz100, #smem100, mutable>
  %v = ttg.local_load %m : !ttg.memdesc<100x64xf16, #unswz100, #smem100, mutable> -> tensor<100x64xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
  tt.store %so, %v : tensor<100x64x!tt.ptr<f16>>
  tt.return
}

// -----

// The swizzled span is judged on the tile (buffer dim dropped):
// the span of 8 divides 96, so the buffered shape stays exact.
// CHECK-LABEL: @swz_span_dividing
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<3x100x96xf16
#swz8 = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem8 = #ttg.shared_memory
tt.func @swz_span_dividing() {
  %a = ttg.local_alloc : () -> !ttg.memdesc<3x100x96xf16, #swz8, #smem8, mutable>
  tt.return
}

// -----

// The swizzle is wider than the pow2 part of 100, so the tile
// is not exact and the buffer pads to the cover.
// CHECK-LABEL: @swz_span_nondividing
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<3x128x128xf16
#swz9 = #ttg.swizzled_shared<{vec = 2, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smem9 = #ttg.shared_memory
tt.func @swz_span_nondividing() {
  // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
  %a = ttg.local_alloc : () -> !ttg.memdesc<3x96x100xf16, #swz9, #smem9, mutable>
  tt.return
}

// -----

// A shared_linear allocation that does not match its layout pads
// with a layout message, not a swizzle one.
#sl12 = #ttg.shared_linear<{offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]]}, alignment = 16>
#smem12 = #ttg.shared_memory
tt.func @shared_linear_alloc_message(%po: !tt.ptr<f32>) {
  %c = arith.constant dense<0.0> : tensor<64x104xf32>
  // CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<64x128xf32
  // expected-remark @+1 {{NPOT shared allocation does not match its exact layout}}
  %buf = ttg.local_alloc %c : (tensor<64x104xf32>) -> !ttg.memdesc<64x104xf32, #sl12, #smem12, mutable, 64x128>
  %v = ttg.local_load %buf : !ttg.memdesc<64x104xf32, #sl12, #smem12, mutable, 64x128> -> tensor<64x104xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x104x!tt.ptr<f32>>
  tt.store %so, %v : tensor<64x104x!tt.ptr<f32>>
  tt.return
}

// -----

// A TMEM memdesc has no exact-shape rule: it is judged by the
// shared-tile rule without asking its layout for an order.
#tmem13 = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
tt.func @tmem_npot_alloc() {
  // CHECK: ttng.tmem_alloc {{.*}} -> !ttg.memdesc<128x96xf32
  %a = ttng.tmem_alloc : () -> !ttg.memdesc<128x96xf32, #tmem13, #ttng.tensor_memory, mutable, 128x128>
  tt.return
}

// -----

// A pow2 dummy-TMEM ring: the leading 3 is a stage count, so the
// ring stays exact and keeps its shape.
// Pin: a dummy-TMEM ring buffer argument stays exact.
// CHECK-LABEL: @dummy_tmem_ring
// CHECK: ttng.tmem_alloc {{.*}} -> !ttg.memdesc<3x128x64xf32
#dummy13 = #tlx.dummy_tmem_layout<>
tt.func @dummy_tmem_ring() {
  %a = ttng.tmem_alloc : () -> !ttg.memdesc<3x128x64xf32, #dummy13, #ttng.tensor_memory, mutable>
  tt.return
}

// -----

// Pin: a barrier array has no tensor to lay out: its component
// stays exact, so the array keeps its shape.
// CHECK-LABEL: @barrier_array_exact
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<3xi64
#b22 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem22 = #ttg.shared_memory
tt.func @barrier_array_exact() {
  %c0 = arith.constant 0 : i32
  %bars = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #b22, #smem22, mutable>
  %bar = ttg.memdesc_index %bars[%c0] : !ttg.memdesc<3xi64, #b22, #smem22, mutable> -> !ttg.memdesc<1xi64, #b22, #smem22, mutable>
  %v = ttg.local_load %bar : !ttg.memdesc<1xi64, #b22, #smem22, mutable> -> tensor<1xi64>
  tt.return
}

// -----

// Pin: a view whose pow2 cover spans its allocation is legal,
// so a tensorless component holding only it stays exact.
// CHECK-LABEL: @legal_view_tensorless
// CHECK: !ttg.memdesc<100x64xf16, #{{.*}}, #{{.*}}, mutable, 128x64>
#nvmma14 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem14 = #ttg.shared_memory
tt.func @legal_view_tensorless(%v: !ttg.memdesc<100x64xf16, #nvmma14, #smem14, mutable, 128x64>) {
  tt.return
}

// -----

// An i32 MMAv3 accumulator takes the same exact-layout
// judgment as any other element type; it must not crash the
// legality check.
// CHECK-LABEL: @mma_i32_acc
// CHECK: arith.constant {{.*}} : tensor<64x96xi32, #{{.*}}>
#mma15 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 96, 32]}>
tt.func @mma_i32_acc() {
  %c = arith.constant dense<0> : tensor<64x96xi32, #mma15>
  tt.return
}

// -----

// Pin: a memdesc-only require_layout on an NPOT legal tile is
// layout-fixed like an allocation: it does not pad its
// component, so the load and store keep their shapes.
// CHECK-LABEL: @require_layout_memdesc_legal
// CHECK: tlx.require_layout {{.*}} : !ttg.memdesc<104x128xf16
// CHECK: ttg.local_load {{.*}} -> tensor<104x128xf16>
// CHECK: tt.store {{.*}} : tensor<104x128x!tt.ptr<f16>>
#s31 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem31 = #ttg.shared_memory
tt.func @require_layout_memdesc_legal(%v: !ttg.memdesc<104x128xf16, #s31, #smem31, mutable>, %po: !tt.ptr<f16>) {
  %r = tlx.require_layout %v : !ttg.memdesc<104x128xf16, #s31, #smem31, mutable> -> !ttg.memdesc<104x128xf16, #s31, #smem31, mutable>
  %x = ttg.local_load %r : !ttg.memdesc<104x128xf16, #s31, #smem31, mutable> -> tensor<104x128xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<104x128x!tt.ptr<f16>>
  tt.store %so, %x : tensor<104x128x!tt.ptr<f16>>
  tt.return
}

// -----

// Pin: a dummy-TMEM view is judged on its tile against the
// allocation's trailing dims of the same rank; it must not
// abort the legality check.
// CHECK-LABEL: @dummy_tmem_view_arg
// CHECK: !ttg.memdesc<96xi8, #{{.*}}, #{{.*}}, mutable, 128x128>
#dummy31 = #tlx.dummy_tmem_layout<>
tt.func @dummy_tmem_view_arg(%v: !ttg.memdesc<96xi8, #dummy31, #ttng.tensor_memory, mutable, 128x128>) {
  tt.return
}

// -----

// A tensorless TMA copy whose box the target can move is
// admitted and stays exact.
// CHECK-LABEL: @tma_desc_only
// CHECK: ttng.async_tma_copy_global_to_local
#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_desc_only(%desc: !tt.tensordesc<96x128xf16>, %alloc: !ttg.memdesc<96x128xf16, #nvmma, #smem, mutable>, %barrier: !ttg.memdesc<1xi64, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>, #smem>, %x: i32, %pred: i1) {
    ttng.async_tma_copy_global_to_local %desc[%x, %x] %alloc, %barrier, %pred : !tt.tensordesc<96x128xf16>, !ttg.memdesc<1xi64, #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>, #smem> -> !ttg.memdesc<96x128xf16, #nvmma, #smem, mutable>
    tt.return
  }
}

// -----

// A function argument whose memdesc's alloc tile is NPOT joins a
// padded component by that tile; a signature never retypes, so the
// func rejects rather than retype a loop's block argument under it.
// expected-error @+3 {{'tt.func' op with an NPOT tensor or memdesc in its signature is unsupported}}
#sigswz = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#sigsmem = #ttg.shared_memory
tt.func @sig_memdesc_alloc_npot(%arg: !ttg.memdesc<64x64xf16, #sigswz, #sigsmem, mutable, 104x64>, %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
  %buf = ttg.local_alloc : () -> !ttg.memdesc<104x64xf16, #sigswz, #sigsmem, mutable>
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%m = %arg) -> (!ttg.memdesc<64x64xf16, #sigswz, #sigsmem, mutable, 104x64>) : i32 {
    %s = ttg.memdesc_subslice %buf[0, 0] : !ttg.memdesc<104x64xf16, #sigswz, #sigsmem, mutable> -> !ttg.memdesc<64x64xf16, #sigswz, #sigsmem, mutable, 104x64>
    scf.yield %s : !ttg.memdesc<64x64xf16, #sigswz, #sigsmem, mutable, 104x64>
  }
  tt.return
}

// -----

// Pin: a signature holding a legal NPOT memdesc cannot retype, so its
// component takes no cost pad and stays exact; with a local_alloc in
// the argument's place, the same body pads on its cost.
// CHECK-LABEL: @signature_memdesc_no_cost_pad
// CHECK: ttg.local_load {{.*}} -> tensor<96xf32>
#sigsw1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#sigsmem1 = #ttg.shared_memory
tt.func @signature_memdesc_no_cost_pad(%m: !ttg.memdesc<96xf32, #sigsw1, #sigsmem1, mutable>, %po: !tt.ptr<f32>) {
  %v = ttg.local_load %m : !ttg.memdesc<96xf32, #sigsw1, #sigsmem1, mutable> -> tensor<96xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %p = tt.addptr %so, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  tt.store %p, %v : tensor<96x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @bound_excludes_pad
// CHECK: %[[RANGE:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
// CHECK: %[[MASK:.*]] = arith.cmpi slt, %[[RANGE]], %{{.*}} : tensor<128xi32>
// CHECK-NOT: arith.andi
// CHECK: %[[X:.*]] = tt.load %{{.*}}, %[[MASK]], %{{.*}} : tensor<128x!tt.ptr<f32>>
// CHECK-NOT: arith.andi
// CHECK: tt.store %{{.*}}, %[[X]], %[[MASK]] : tensor<128x!tt.ptr<f32>>
tt.func @bound_excludes_pad(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  // expected-remark @+1 {{NPOT tensors pad}}
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %bound = arith.constant dense<64> : tensor<96xi32>
  %m = arith.cmpi slt, %r, %bound : tensor<96xi32>
  %sp = tt.splat %src : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %p = tt.addptr %sp, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  %zero = arith.constant dense<0.0> : tensor<96xf32>
  %x = tt.load %p, %m, %zero : tensor<96x!tt.ptr<f32>>
  %dp = tt.splat %dst : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %q = tt.addptr %dp, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  tt.store %q, %x, %m : tensor<96x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @predicate_forms
// CHECK: %[[SGT:.*]] = arith.cmpi sgt, %{{.*}}, %[[RANGE:[0-9a-zA-Z_]+]] : tensor<128xi32>
// CHECK: %[[SLE:.*]] = arith.cmpi sle, %[[RANGE]]
// CHECK: %[[UGT:.*]] = arith.cmpi ugt, %{{.*}}, %[[RANGE]]
// CHECK: %[[ULT:.*]] = arith.cmpi ult, %[[RANGE]]
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[SGT]] : tensor<128x!tt.ptr<f32>>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[SLE]] : tensor<128x!tt.ptr<f32>>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[UGT]] : tensor<128x!tt.ptr<f32>>
// CHECK: %[[KEPT:.*]] = arith.andi %[[ULT]], %{{.*}} : tensor<128xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[KEPT]] : tensor<128x!tt.ptr<f32>>
tt.func @predicate_forms(%dst: !tt.ptr<f32>) {
  // expected-remark @+1 {{NPOT tensors pad}}
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %c96 = arith.constant dense<96> : tensor<96xi32>
  %c95 = arith.constant 95 : i32
  %c95s = tt.splat %c95 : i32 -> tensor<96xi32>
  %cmax = arith.constant dense<-1> : tensor<96xi32>
  %sgt = arith.cmpi sgt, %c96, %r : tensor<96xi32>
  %sle = arith.cmpi sle, %r, %c95s : tensor<96xi32>
  %ugt = arith.cmpi ugt, %c96, %r : tensor<96xi32>
  %ult = arith.cmpi ult, %r, %cmax : tensor<96xi32>
  %sp = tt.splat %dst : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %p = tt.addptr %sp, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  %v = arith.constant dense<1.0> : tensor<96xf32>
  tt.store %p, %v, %sgt : tensor<96x!tt.ptr<f32>>
  tt.store %p, %v, %sle : tensor<96x!tt.ptr<f32>>
  tt.store %p, %v, %ugt : tensor<96x!tt.ptr<f32>>
  tt.store %p, %v, %ult : tensor<96x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @runtime_bound_keeps_live
// CHECK: %[[MASK:.*]] = arith.andi %{{.*}}, %{{.*}} : tensor<128xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[MASK]] : tensor<128x!tt.ptr<f32>>
tt.func @runtime_bound_keeps_live(%dst: !tt.ptr<f32>, %n: i32) {
  // expected-remark @+1 {{NPOT tensors pad}}
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %bound = tt.splat %n : i32 -> tensor<96xi32>
  %m = arith.cmpi slt, %r, %bound : tensor<96xi32>
  %sp = tt.splat %dst : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
  %p = tt.addptr %sp, %r : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
  %v = arith.constant dense<1.0> : tensor<96xf32>
  tt.store %p, %v, %m : tensor<96x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @rows_bound_excludes_pad
// CHECK: %[[OFF:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[IN:.*]] = arith.cmpi slt, %[[OFF]], %{{.*}} : tensor<4x64xi32>
// CHECK: %[[COND:.*]] = tt.splat %arg1 : i1 -> tensor<4x64xi1>
// CHECK: %[[USER:.*]] = arith.andi %[[COND]], %[[IN]] : tensor<4x64xi1>
// CHECK-NOT: arith.andi
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[USER]] : tensor<4x64x!tt.ptr<f32>>
tt.func @rows_bound_excludes_pad(%dst: !tt.ptr<f32>, %c: i1) {
  // expected-remark @+1 {{NPOT tensors pad}}
  %rows = tt.make_range {end = 3 : i32, start = 0 : i32} : tensor<3xi32>
  %cols = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %r2 = tt.expand_dims %rows {axis = 1 : i32} : tensor<3xi32> -> tensor<3x1xi32>
  %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %scale = tt.make_range {end = 65 : i32, start = 64 : i32} : tensor<1xi32>
  %scale2 = tt.expand_dims %scale {axis = 1 : i32} : tensor<1xi32> -> tensor<1x1xi32>
  %stride = tt.broadcast %scale2 : tensor<1x1xi32> -> tensor<3x1xi32>
  %rs = arith.muli %r2, %stride : tensor<3x1xi32>
  %rb = tt.broadcast %rs : tensor<3x1xi32> -> tensor<3x64xi32>
  %cb = tt.broadcast %c2 : tensor<1x64xi32> -> tensor<3x64xi32>
  %off = arith.addi %rb, %cb : tensor<3x64xi32>
  %bound = arith.constant dense<192> : tensor<3x64xi32>
  %in = arith.cmpi slt, %off, %bound : tensor<3x64xi32>
  %run = tt.splat %c : i1 -> tensor<3x64xi1>
  %m = arith.andi %run, %in : tensor<3x64xi1>
  %sp = tt.splat %dst : !tt.ptr<f32> -> tensor<3x64x!tt.ptr<f32>>
  %p = tt.addptr %sp, %off : tensor<3x64x!tt.ptr<f32>>, tensor<3x64xi32>
  %v = arith.constant dense<1.0> : tensor<3x64xf32>
  tt.store %p, %v, %m : tensor<3x64x!tt.ptr<f32>>
  tt.return
}

// -----

// Padded columns alias the next row, so the linear bound is not sufficient.
// CHECK-LABEL: @bound_aliases_pad
// CHECK: %[[OFF:.*]] = arith.addi {{.*}} : tensor<4x64xi32>
// CHECK: %[[USER:.*]] = arith.cmpi slt, %[[OFF]], %{{.*}} : tensor<4x64xi32>
// CHECK: %[[MASK:.*]] = arith.andi %[[USER]], %{{.*}} : tensor<4x64xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[MASK]] : tensor<4x64x!tt.ptr<f32>>
tt.func @bound_aliases_pad(%dst: !tt.ptr<f32>) {
  // expected-remark @+2 {{NPOT tensors pad}}
  %rows = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %cols = tt.make_range {end = 48 : i32, start = 0 : i32} : tensor<48xi32>
  %r2 = tt.expand_dims %rows {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
  %c2 = tt.expand_dims %cols {axis = 0 : i32} : tensor<48xi32> -> tensor<1x48xi32>
  %stride = arith.constant dense<48> : tensor<4x1xi32>
  %rs = arith.muli %r2, %stride : tensor<4x1xi32>
  %rb = tt.broadcast %rs : tensor<4x1xi32> -> tensor<4x48xi32>
  %cb = tt.broadcast %c2 : tensor<1x48xi32> -> tensor<4x48xi32>
  %off = arith.addi %rb, %cb : tensor<4x48xi32>
  %bound = arith.constant dense<191> : tensor<4x48xi32>
  %m = arith.cmpi slt, %off, %bound : tensor<4x48xi32>
  %sp = tt.splat %dst : !tt.ptr<f32> -> tensor<4x48x!tt.ptr<f32>>
  %p = tt.addptr %sp, %off : tensor<4x48x!tt.ptr<f32>>, tensor<4x48xi32>
  %v = arith.constant dense<1.0> : tensor<4x48xf32>
  tt.store %p, %v, %m : tensor<4x48x!tt.ptr<f32>>
  tt.return
}

// -----

// An unproved index cannot justify dropping the live mask.
// CHECK-LABEL: @unproven_index_keeps_live
// CHECK: tt.splat %arg1 : i32 -> tensor<4xi32>
// CHECK: %[[NONLINEAR:.*]] = arith.cmpi slt, {{.*}} : tensor<4xi32>
// CHECK: %[[MUL_OV:.*]] = arith.cmpi slt, {{.*}} : tensor<4xi32>
// CHECK: %[[ADD_OV:.*]] = arith.cmpi slt, {{.*}} : tensor<4xi32>
// CHECK: %[[DYNAMIC:.*]] = arith.cmpi slt, {{.*}} : tensor<4xi32>
// CHECK: %[[M0:.*]] = arith.andi %[[NONLINEAR]], %{{.*}} : tensor<4xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[M0]] : tensor<4x!tt.ptr<f32>>
// CHECK: %[[M1:.*]] = arith.andi %[[MUL_OV]], %{{.*}} : tensor<4xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[M1]] : tensor<4x!tt.ptr<f32>>
// CHECK: %[[M2:.*]] = arith.andi %[[ADD_OV]], %{{.*}} : tensor<4xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[M2]] : tensor<4x!tt.ptr<f32>>
// CHECK: %[[M3:.*]] = arith.andi %[[DYNAMIC]], %{{.*}} : tensor<4xi1>
// CHECK: tt.store %{{.*}}, %{{.*}}, %[[M3]] : tensor<4x!tt.ptr<f32>>
tt.func @unproven_index_keeps_live(%dst: !tt.ptr<f32>, %offset: i32) {
  // expected-remark @+1 {{NPOT tensors pad}}
  %r = tt.make_range {end = 3 : i32, start = 0 : i32} : tensor<3xi32>
  %s = tt.make_range {end = 4 : i32, start = 1 : i32} : tensor<3xi32>
  %square = arith.muli %s, %s : tensor<3xi32>
  %scale = arith.constant dense<1073741824> : tensor<3xi32>
  %p30 = arith.muli %r, %scale : tensor<3xi32>
  %p60 = arith.muli %p30, %scale : tensor<3xi32>
  %p90 = arith.muli %p60, %scale : tensor<3xi32>
  %p61 = arith.addi %p60, %p60 : tensor<3xi32>
  %p62 = arith.addi %p61, %p61 : tensor<3xi32>
  %p63 = arith.addi %p62, %p62 : tensor<3xi32>
  %p64 = arith.addi %p63, %p63 : tensor<3xi32>
  %mul = arith.addi %p90, %r : tensor<3xi32>
  %add = arith.addi %p64, %r : tensor<3xi32>
  %base = tt.splat %offset : i32 -> tensor<3xi32>
  %dynamic = arith.addi %r, %base : tensor<3xi32>
  %bound = arith.constant dense<3> : tensor<3xi32>
  %m0 = arith.cmpi slt, %square, %bound : tensor<3xi32>
  %m1 = arith.cmpi slt, %mul, %bound : tensor<3xi32>
  %m2 = arith.cmpi slt, %add, %bound : tensor<3xi32>
  %m3 = arith.cmpi slt, %dynamic, %bound : tensor<3xi32>
  %ptr = tt.splat %dst : !tt.ptr<f32> -> tensor<3x!tt.ptr<f32>>
  %p = tt.addptr %ptr, %r : tensor<3x!tt.ptr<f32>>, tensor<3xi32>
  %v = arith.constant dense<1.0> : tensor<3xf32>
  tt.store %p, %v, %m0 : tensor<3x!tt.ptr<f32>>
  tt.store %p, %v, %m1 : tensor<3x!tt.ptr<f32>>
  tt.store %p, %v, %m2 : tensor<3x!tt.ptr<f32>>
  tt.store %p, %v, %m3 : tensor<3x!tt.ptr<f32>>
  tt.return
}
