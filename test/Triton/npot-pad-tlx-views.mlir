// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad='target=cuda:90 num-warps=4' -verify-diagnostics | FileCheck %s

// A memdesc index into a legal shared tile and an async TMA copy
// into it are views of the alloc layout: both keep the exact shape.
#s0 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b0 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem0 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @index_copy_192
  tt.func @index_copy_192(%desc: !tt.tensordesc<64x192xf16>, %bar: !ttg.memdesc<1xi64, #b0, #smem0>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x192xf16, #s0, #smem0, mutable>
    // CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64x192xf16
    %tile = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x64x192xf16, #s0, #smem0, mutable> -> !ttg.memdesc<64x192xf16, #s0, #smem0, mutable>
    // CHECK: ttng.async_tma_copy_global_to_local {{.*}} -> !ttg.memdesc<64x192xf16
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %tile, %bar, %true : !tt.tensordesc<64x192xf16>, !ttg.memdesc<1xi64, #b0, #smem0> -> !ttg.memdesc<64x192xf16, #s0, #smem0, mutable>
    %v = ttg.local_load %tile : !ttg.memdesc<64x192xf16, #s0, #smem0, mutable> -> tensor<64x192xf16>
    tt.return
  }
}

// -----

// An async TMA copy into a legal tile whose component pads for
// another reason rejects: its box would pad and load in-bounds
// neighbours into the pad lanes.
#s9 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b9 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem9 = #ttg.shared_memory
#mma9 = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8]}>
#swz9 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @copy_padded_component(%desc: !tt.tensordesc<64x192xf16>, %bar: !ttg.memdesc<1xi64, #b9, #smem9>, %pb: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x192xf16, #s9, #smem9, mutable>
    %tile = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x64x192xf16, #s9, #smem9, mutable> -> !ttg.memdesc<64x192xf16, #s9, #smem9, mutable>
    // expected-error @+1 {{'ttng.async_tma_copy_global_to_local' op on an NPOT tensor is unsupported}}
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %tile, %bar, %true : !tt.tensordesc<64x192xf16>, !ttg.memdesc<1xi64, #b9, #smem9> -> !ttg.memdesc<64x192xf16, #s9, #smem9, mutable>
    %v = ttg.local_load %tile : !ttg.memdesc<64x192xf16, #s9, #smem9, mutable> -> tensor<64x192xf16>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<192x104x!tt.ptr<f16>>
    %bb = tt.load %sb : tensor<192x104x!tt.ptr<f16>>
    %accbuf = ttg.local_alloc : () -> !ttg.memdesc<64x104xf32, #swz9, #smem9, mutable>
    %c = ttg.local_load %accbuf : !ttg.memdesc<64x104xf32, #swz9, #smem9, mutable> -> tensor<64x104xf32, #mma9>
    // expected-remark @+1 {{NPOT wgmma N 104 is not yet supported: B's shared layout has no core-matrix form}}
    %d = tt.dot %v, %bb, %c : tensor<64x192xf16> * tensor<192x104xf16> -> tensor<64x104xf32, #mma9>
    tt.return
  }
}

// -----

// Control: an async TMA copy into a tile whose rows do not tile
// whole swizzle atoms verifies, then rejects at the pass gate.
#s2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b2 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem2 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @copy_100(%desc: !tt.tensordesc<100x192xf16>, %buf: !ttg.memdesc<100x192xf16, #s2, #smem2, mutable>, %bar: !ttg.memdesc<1xi64, #b2, #smem2>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported on ttng.async_tma_copy_global_to_local}}
    // expected-error @+1 {{'ttng.async_tma_copy_global_to_local' op on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %buf, %bar, %true : !tt.tensordesc<100x192xf16>, !ttg.memdesc<1xi64, #b2, #smem2> -> !ttg.memdesc<100x192xf16, #s2, #smem2, mutable>
    tt.return
  }
}

// -----

// A dot on a shared-memory tile whose rows do not tile whole
// swizzle atoms is not exact: the component pads, and its legal
// MMA accumulator rejects first.
#s3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#mma3 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 96, 16]}>
#smem3 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @dot_illegal_tile(%a: !ttg.memdesc<64x64xf16, #s3, #smem3>, %b: !ttg.memdesc<64x96xf16, #s3, #smem3>) {
    // expected-error @+1 {{'arith.constant' op with a legal encoded NPOT tensor in a padded component is unsupported}}
    %cst = arith.constant dense<0.000000e+00> : tensor<64x96xf32, #mma3>
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported for !ttg.memdesc<64x96xf16}}
    %acc = ttng.warp_group_dot %a, %b, %cst : !ttg.memdesc<64x64xf16, #s3, #smem3> * !ttg.memdesc<64x96xf16, #s3, #smem3> -> tensor<64x96xf32, #mma3>
    tt.return
  }
}

// -----

// A view of an iter arg whose init is a function argument is
// admitted (the iter arg retypes), so the error lands on the
// signature, which cannot retype.
#s4 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem4 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{'tt.func' op with an NPOT tensor or memdesc in its signature is unsupported}}
  tt.func @index_loop_arg(%buf: !ttg.memdesc<2x64x96xf16, #s4, #smem4, mutable>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%b = %buf) -> (!ttg.memdesc<2x64x96xf16, #s4, #smem4, mutable>) : i32 {
      // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.memdesc_index}}
      %tile = ttg.memdesc_index %b[%c0] : !ttg.memdesc<2x64x96xf16, #s4, #smem4, mutable> -> !ttg.memdesc<64x96xf16, #s4, #smem4, mutable>
      scf.yield %b : !ttg.memdesc<2x64x96xf16, #s4, #smem4, mutable>
    }
    tt.return
  }
}

// -----

// A reinterpret of a padded source rejects: only index, subslice
// and trans views of a padded source are admitted.
#s8 = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem8 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @reinterpret_padded(%pa: !tt.ptr<f16>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<104x64x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<104x64x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %m = ttg.local_alloc %a : (tensor<104x64xf16>) -> !ttg.memdesc<104x64xf16, #s8, #smem8, mutable>
    // expected-error @+1 {{'ttg.memdesc_reinterpret' op on an NPOT view of a padded source is unsupported}}
    %r = ttg.memdesc_reinterpret %m : !ttg.memdesc<104x64xf16, #s8, #smem8, mutable> -> !ttg.memdesc<64x104xf16, #s8, #smem8, mutable>
    %v = ttg.local_load %r : !ttg.memdesc<64x104xf16, #s8, #smem8, mutable> -> tensor<64x104xf16>
    tt.return
  }
}

// -----

// A store-side TMA copy whose values are all legal takes no
// part in the pad choice: its component stays exact and the
// copy keeps its [104,128] box.
#s17 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem17 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_store_exact(%desc: !tt.tensordesc<104x128xf16>, %pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<104x128x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<104x128x!tt.ptr<f16>>
    %buf = ttg.local_alloc %a : (tensor<104x128xf16>) -> !ttg.memdesc<104x128xf16, #s17, #smem17, mutable>
    %v = ttg.local_load %buf : !ttg.memdesc<104x128xf16, #s17, #smem17, mutable> -> tensor<104x128xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<104x128x!tt.ptr<f16>>
    tt.store %so, %v : tensor<104x128x!tt.ptr<f16>>
    // CHECK-LABEL: @tma_store_exact
    // CHECK: ttng.async_tma_copy_local_to_global {{.*}} : !tt.tensordesc<104x128xf16>, !ttg.memdesc<104x128xf16
    ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf : !tt.tensordesc<104x128xf16>, !ttg.memdesc<104x128xf16, #s17, #smem17, mutable>
    tt.return
  }
}

// -----

// cp.async into its own allocation in a padded component is
// admitted: the live mask covers its pad lanes, and the
// destination pads with the tensor.
// CHECK-LABEL: @cp_async_admitted
// CHECK: ttg.async_copy_global_to_local {{.*}} mask {{.*}}<128x128xf16
#s20 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem20 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @cp_async_admitted(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<128x104x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %buf = ttg.local_alloc %a : (tensor<128x104xf16>) -> !ttg.memdesc<128x104xf16, #s20, #smem20, mutable>
    %sp = tt.splat %pa : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
    %tok = ttg.async_copy_global_to_local %sp, %buf : tensor<128x104x!tt.ptr<f16>> -> !ttg.memdesc<128x104xf16, #s20, #smem20, mutable>
    ttg.async_wait %tok {num = 0 : i32}
    %v = ttg.local_load %buf : !ttg.memdesc<128x104xf16, #s20, #smem20, mutable> -> tensor<128x104xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
    tt.store %so, %v : tensor<128x104x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// A TMA copy into a legal tile in a component with an illegal
// swizzled alloc: the copy rejects (a TMA box takes no pad),
// while the alloc pads on its own reason.
#s26 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b26 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem26 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_with_illegal_alloc(%desc: !tt.tensordesc<64x192xf16>, %bar: !ttg.memdesc<1xi64, #b26, #smem26>, %pa: !tt.ptr<f16>, %po: !tt.ptr<f16>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x192xf16, #s26, #smem26, mutable>
    %tile = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x64x192xf16, #s26, #smem26, mutable> -> !ttg.memdesc<64x192xf16, #s26, #smem26, mutable>
    // expected-error @+1 {{'ttng.async_tma_copy_global_to_local' op on an NPOT tensor is unsupported}}
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %tile, %bar, %true : !tt.tensordesc<64x192xf16>, !ttg.memdesc<1xi64, #b26, #smem26> -> !ttg.memdesc<64x192xf16, #s26, #smem26, mutable>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
    %ta = tt.load %sa : tensor<64x104x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %ma = ttg.local_alloc %ta : (tensor<64x104xf16>) -> !ttg.memdesc<64x104xf16, #s26, #smem26, mutable>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %tile, %m = %ma) -> (!ttg.memdesc<64x192xf16, #s26, #smem26, mutable>, !ttg.memdesc<64x104xf16, #s26, #smem26, mutable>) : i32 {
      %v = ttg.local_load %t : !ttg.memdesc<64x192xf16, #s26, #smem26, mutable> -> tensor<64x192xf16>
      %so = tt.splat %po : !tt.ptr<f16> -> tensor<64x192x!tt.ptr<f16>>
      tt.store %so, %v : tensor<64x192x!tt.ptr<f16>>
      scf.yield %t, %m : !ttg.memdesc<64x192xf16, #s26, #smem26, mutable>, !ttg.memdesc<64x104xf16, #s26, #smem26, mutable>
    }
    tt.return
  }
}

// -----

// Pin of the gate rejection: a TMA copy into an illegal tile
// is not exempt; its component pads and the copy rejects at
// the gated check.
#s27 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#b27 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem27 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_illegal_tile(%desc: !tt.tensordesc<100x64xf16>, %bar: !ttg.memdesc<1xi64, #b27, #smem27>, %pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %tile = ttg.local_alloc %a : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #s27, #smem27, mutable>
    // expected-error @+1 {{'ttng.async_tma_copy_global_to_local' op on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
    ttng.async_tma_copy_global_to_local %desc[%c0, %c0] %tile, %bar, %true : !tt.tensordesc<100x64xf16>, !ttg.memdesc<1xi64, #b27, #smem27> -> !ttg.memdesc<100x64xf16, #s27, #smem27, mutable>
    %v = ttg.local_load %tile : !ttg.memdesc<100x64xf16, #s27, #smem27, mutable> -> tensor<100x64xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    tt.store %so, %v : tensor<100x64x!tt.ptr<f16>>
    tt.return
  }
}
// -----

// A rank-1 memdesc carried through a loop retypes on all three
// of init, region argument and result: <96> -> <128>.
// CHECK-LABEL: @rank1_loop_carry
// CHECK: scf.for {{.*}} iter_args(%{{.*}} = %{{.*}}) -> (!ttg.memdesc<128xf32
// CHECK: ttg.local_load {{.*}} -> tensor<128xf32>
#s28 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#s28b = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem28 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @rank1_loop_carry(%pa: !tt.ptr<f32>, %po: !tt.ptr<f32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %buf = ttg.local_alloc : () -> !ttg.memdesc<96xf32, #s28, #smem28, mutable>
    %sa = tt.splat %pa : !tt.ptr<f32> -> tensor<100x96x!tt.ptr<f32>>
    %ta = tt.load %sa : tensor<100x96x!tt.ptr<f32>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %ma = ttg.local_alloc %ta : (tensor<100x96xf32>) -> !ttg.memdesc<100x96xf32, #s28b, #smem28, mutable>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%b = %buf) -> (!ttg.memdesc<96xf32, #s28, #smem28, mutable>) : i32 {
      %v = ttg.local_load %b : !ttg.memdesc<96xf32, #s28, #smem28, mutable> -> tensor<96xf32>
      %va = ttg.local_load %ma : !ttg.memdesc<100x96xf32, #s28b, #smem28, mutable> -> tensor<100x96xf32>
      %e = tt.expand_dims %v {axis = 0 : i32} : tensor<96xf32> -> tensor<1x96xf32>
      %bc = tt.broadcast %e : tensor<1x96xf32> -> tensor<100x96xf32>
      %sum = arith.addf %bc, %va : tensor<100x96xf32>
      %so = tt.splat %po : !tt.ptr<f32> -> tensor<100x96x!tt.ptr<f32>>
      tt.store %so, %sum : tensor<100x96x!tt.ptr<f32>>
      scf.yield %b : !ttg.memdesc<96xf32, #s28, #smem28, mutable>
    }
    tt.return
  }
}

// -----

// A TMA gather with an NPOT offsets tensor is not exempt: the
// offsets have no legal layout, so the gather rejects in the
// pass instead of being carried into lowering.
#s29 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#b29 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem29 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tma_gather_npot_offsets(%desc: !tt.tensordesc<1x64xf16>, %bar: !ttg.memdesc<1xi64, #b29, #smem29>, %io: i32, %po: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %true = arith.constant true
    %xoff = tt.splat %io : i32 -> tensor<24xi32>
    %dst = ttg.local_alloc : () -> !ttg.memdesc<24x64xf16, #s29, #smem29, mutable>
    // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported on ttng.async_tma_gather}}
    // expected-error @+1 {{'ttng.async_tma_gather' op on an NPOT tensor is unsupported}}
    ttng.async_tma_gather %desc[%xoff, %c0] %dst, %bar, %true : !tt.tensordesc<1x64xf16>, tensor<24xi32>, i32, !ttg.memdesc<1xi64, #b29, #smem29>, !ttg.memdesc<24x64xf16, #s29, #smem29, mutable>, i1
    %v = ttg.local_load %dst : !ttg.memdesc<24x64xf16, #s29, #smem29, mutable> -> tensor<24x64xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<24x64x!tt.ptr<f16>>
    tt.store %so, %v : tensor<24x64x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// A padded local_store into a view narrower than its allocation (96 of
// 192 columns) rejects: its padded columns would land past the view,
// where the store has no mask to keep them off.
#s32 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#smem32 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @store_narrower_view(%pa: !tt.ptr<f16>) {
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %v = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #s32, #smem32, mutable, 64x192>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<64x96x!tt.ptr<f16>>
    // expected-error @+1 {{'ttg.local_store' op on an NPOT tensor is unsupported}}
    ttg.local_store %x, %v : tensor<64x96xf16> -> !ttg.memdesc<64x96xf16, #s32, #smem32, mutable, 64x192>
    tt.return
  }
}

// -----

// cp.async into a view narrower than its allocation rejects: its
// masked lanes zero-fill shared memory past the view.
#s33 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#smem33 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @cp_async_narrower_view(%pa: !tt.ptr<f16>) {
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %v = ttg.local_alloc : () -> !ttg.memdesc<64x96xf16, #s33, #smem33, mutable, 64x192>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<64x96x!tt.ptr<f16>>
    // expected-error @+1 {{'ttg.async_copy_global_to_local' op on an NPOT tensor is unsupported}}
    %tok = ttg.async_copy_global_to_local %sa, %v : tensor<64x96x!tt.ptr<f16>> -> !ttg.memdesc<64x96xf16, #s33, #smem33, mutable, 64x192>
    ttg.async_wait %tok {num = 0 : i32}
    tt.return
  }
}

// -----

// tlx.local_alias reinterprets a buffer without the view trait, so
// it has no padded form: its own generic pad pads the component, and
// it rejects there.
#s34 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#s34f = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem34 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @local_alias_padded(%pa: !tt.ptr<f16>, %pf: !tt.ptr<f32>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<96x64x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<96x64x!tt.ptr<f16>>
    %m = ttg.local_alloc %x : (tensor<96x64xf16>) -> !ttg.memdesc<96x64xf16, #s34, #smem34, mutable>
    // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported on tlx.local_alias}}
    // expected-error @+1 {{'tlx.local_alias' op on an NPOT tensor is unsupported}}
    %a = tlx.local_alias %m : !ttg.memdesc<96x64xf16, #s34, #smem34, mutable> -> !ttg.memdesc<96x32xf32, #s34f, #smem34, mutable>
    %y = ttg.local_load %a : !ttg.memdesc<96x32xf32, #s34f, #smem34, mutable> -> tensor<96x32xf32>
    %so = tt.splat %pf : !tt.ptr<f32> -> tensor<96x32x!tt.ptr<f32>>
    tt.store %so, %y : tensor<96x32x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Control: a listed view (memdesc_trans) of the same buffer in the
// same kind of padded component is admitted and pads with it.
// CHECK-LABEL: @trans_padded_control
// CHECK: ttg.memdesc_trans {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#s35 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#s35t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem35 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @trans_padded_control(%pa: !tt.ptr<f16>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<96x64x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<96x64x!tt.ptr<f16>>
    %m = ttg.local_alloc %x : (tensor<96x64xf16>) -> !ttg.memdesc<96x64xf16, #s35, #smem35, mutable>
    %a = ttg.memdesc_trans %m {order = array<i32: 1, 0>} : !ttg.memdesc<96x64xf16, #s35, #smem35, mutable> -> !ttg.memdesc<64x96xf16, #s35t, #smem35, mutable>
    %y = ttg.local_load %a : !ttg.memdesc<64x96xf16, #s35t, #smem35, mutable> -> tensor<64x96xf16>
    %sb = tt.splat %pa : !tt.ptr<f16> -> tensor<100x96x!tt.ptr<f16>>
    %t = tt.load %sb : tensor<100x96x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %mb = ttg.local_alloc %t : (tensor<100x96xf16>) -> !ttg.memdesc<100x96xf16, #s35, #smem35, mutable>
    %vb = ttg.local_load %mb : !ttg.memdesc<100x96xf16, #s35, #smem35, mutable> -> tensor<100x96xf16>
    %e1 = tt.expand_dims %y {axis = 0 : i32} : tensor<64x96xf16> -> tensor<1x64x96xf16>
    %b1 = tt.broadcast %e1 : tensor<1x64x96xf16> -> tensor<100x64x96xf16>
    %e2 = tt.expand_dims %vb {axis = 1 : i32} : tensor<100x96xf16> -> tensor<100x1x96xf16>
    %b2 = tt.broadcast %e2 : tensor<100x1x96xf16> -> tensor<100x64x96xf16>
    %sum = arith.addf %b1, %b2 : tensor<100x64x96xf16>
    %so = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x96x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x64x96x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// tlx.require_layout keeps its operand's shape, so it retypes
// with it: on a padded memdesc it is admitted and pads alike.
// CHECK-LABEL: @require_layout_padded
// CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<128x64xf16
// CHECK: ttg.local_load {{.*}} -> tensor<128x64xf16>
#s36 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#s36b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#smem36 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @require_layout_padded(%pa: !tt.ptr<f16>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<96x64x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<96x64x!tt.ptr<f16>>
    %m = ttg.local_alloc %x : (tensor<96x64xf16>) -> !ttg.memdesc<96x64xf16, #s36, #smem36, mutable>
    %r = tlx.require_layout %m : !ttg.memdesc<96x64xf16, #s36, #smem36, mutable> -> !ttg.memdesc<96x64xf16, #s36b, #smem36, mutable>
    %y = ttg.local_load %r : !ttg.memdesc<96x64xf16, #s36b, #smem36, mutable> -> tensor<96x64xf16>
    %sb = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    %t = tt.load %sb : tensor<100x64x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %mb = ttg.local_alloc %t : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #s36, #smem36, mutable>
    %vb = ttg.local_load %mb : !ttg.memdesc<100x64xf16, #s36, #smem36, mutable> -> tensor<100x64xf16>
    %e1 = tt.expand_dims %y {axis = 0 : i32} : tensor<96x64xf16> -> tensor<1x96x64xf16>
    %b1 = tt.broadcast %e1 : tensor<1x96x64xf16> -> tensor<100x96x64xf16>
    %e2 = tt.expand_dims %vb {axis = 1 : i32} : tensor<100x64xf16> -> tensor<100x1x64xf16>
    %b2 = tt.broadcast %e2 : tensor<100x1x64xf16> -> tensor<100x96x64xf16>
    %sum = arith.addf %b1, %b2 : tensor<100x96x64xf16>
    %so = tt.splat %pa : !tt.ptr<f16> -> tensor<100x96x64x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x96x64x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// The same on a buffer that is not legal at its exact shape (192B
// rows in a 128B swizzle): require_layout is admitted and pads with it.
// CHECK-LABEL: @require_layout_illegal_padded
// CHECK: ttg.local_alloc {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<64x128xf16
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#s48 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#s48b = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#smem48 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @require_layout_illegal_padded(%pa: !tt.ptr<f16>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<64x96x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %m = ttg.local_alloc %x : (tensor<64x96xf16>) -> !ttg.memdesc<64x96xf16, #s48, #smem48, mutable>
    %r = tlx.require_layout %m : !ttg.memdesc<64x96xf16, #s48, #smem48, mutable> -> !ttg.memdesc<64x96xf16, #s48b, #smem48, mutable>
    %y = ttg.local_load %r : !ttg.memdesc<64x96xf16, #s48b, #smem48, mutable> -> tensor<64x96xf16>
    %so = tt.splat %pa : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    tt.store %so, %y : tensor<64x96x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// An index slot of a view narrower than its allocation along a
// tile dim (32x256 of 64x256 once padded) breaks memdesc_index's
// multibuffer-prefix rule, so it rejects.
#s37 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#smem37 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @index_rowsplit_subslice(%p: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %m = ttg.local_alloc : () -> !ttg.memdesc<2x64x208xf16, #s37, #smem37, mutable>
    %s = ttg.memdesc_subslice %m [0, 0, 0] : !ttg.memdesc<2x64x208xf16, #s37, #smem37, mutable> -> !ttg.memdesc<2x32x208xf16, #s37, #smem37, mutable, 2x64x208>
    // expected-error @+1 {{'ttg.memdesc_index' op on an NPOT tensor is unsupported}}
    %t = ttg.memdesc_index %s[%c0] : !ttg.memdesc<2x32x208xf16, #s37, #smem37, mutable, 2x64x208> -> !ttg.memdesc<32x208xf16, #s37, #smem37, mutable, 64x208>
    %w = ttg.local_load %t : !ttg.memdesc<32x208xf16, #s37, #smem37, mutable, 64x208> -> tensor<32x208xf16>
    %so = tt.splat %p : !tt.ptr<f16> -> tensor<32x208x!tt.ptr<f16>>
    tt.store %so, %w : tensor<32x208x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// Control: an index slot whose padded tile spans its allocation
// (104 of 128 pads to 128) is admitted and pads.
// CHECK-LABEL: @index_spanning_view
// CHECK: ttg.memdesc_index {{.*}} -> !ttg.memdesc<64x128xf16, #{{.*}}, #{{.*}}, mutable>
// CHECK: ttg.local_load {{.*}} -> tensor<64x128xf16>
#s38 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#s38b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem38 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @index_spanning_view(%pa: !tt.ptr<f16>) {
    %c0 = arith.constant 0 : i32
    %m = ttg.local_alloc : () -> !ttg.memdesc<2x64x104xf16, #s38, #smem38, mutable, 2x64x128>
    %t = ttg.memdesc_index %m[%c0] : !ttg.memdesc<2x64x104xf16, #s38, #smem38, mutable, 2x64x128> -> !ttg.memdesc<64x104xf16, #s38, #smem38, mutable, 64x128>
    %y = ttg.local_load %t : !ttg.memdesc<64x104xf16, #s38, #smem38, mutable, 64x128> -> tensor<64x104xf16>
    %sb = tt.splat %pa : !tt.ptr<f16> -> tensor<100x104x!tt.ptr<f16>>
    %u = tt.load %sb : tensor<100x104x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %mb = ttg.local_alloc %u : (tensor<100x104xf16>) -> !ttg.memdesc<100x104xf16, #s38b, #smem38, mutable>
    %vb = ttg.local_load %mb : !ttg.memdesc<100x104xf16, #s38b, #smem38, mutable> -> tensor<100x104xf16>
    %e1 = tt.expand_dims %y {axis = 0 : i32} : tensor<64x104xf16> -> tensor<1x64x104xf16>
    %b1 = tt.broadcast %e1 : tensor<1x64x104xf16> -> tensor<100x64x104xf16>
    %e2 = tt.expand_dims %vb {axis = 1 : i32} : tensor<100x104xf16> -> tensor<100x1x104xf16>
    %b2 = tt.broadcast %e2 : tensor<100x1x104xf16> -> tensor<100x64x104xf16>
    %sum = arith.addf %b1, %b2 : tensor<100x64x104xf16>
    %so = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x104x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x64x104x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// cp.async into the second row half of a 128x96 allocation is
// admitted: only its columns grow, where the view spans the
// allocation, and the live mask covers the pad columns.
// CHECK-LABEL: @cp_async_rowsplit_half
// CHECK: ttg.async_copy_global_to_local {{.*}} mask {{.*}} -> <64x128xf16, #{{.*}}, #{{.*}}, mutable, 128x128>
#s31 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#s31b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem31 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @cp_async_rowsplit_half(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x96xf16, #s31, #smem31, mutable>
    %s1 = ttg.memdesc_subslice %a [64, 0] : !ttg.memdesc<128x96xf16, #s31, #smem31, mutable> -> !ttg.memdesc<64x96xf16, #s31, #smem31, mutable, 128x96>
    %sp = tt.splat %pa : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    %x = tt.load %sp : tensor<64x96x!tt.ptr<f16>>
    %sa2 = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    %ta = tt.load %sa2 : tensor<100x64x!tt.ptr<f16>>
    %ma = ttg.local_alloc %ta : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #s31b, #smem31, mutable>
    %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #s31b, #smem31, mutable> -> tensor<100x64xf16>
    %e1 = tt.expand_dims %x {axis = 0 : i32} : tensor<64x96xf16> -> tensor<1x64x96xf16>
    %b1 = tt.broadcast %e1 : tensor<1x64x96xf16> -> tensor<100x64x96xf16>
    %e2 = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
    %b2 = tt.broadcast %e2 : tensor<100x64x1xf16> -> tensor<100x64x96xf16>
    %sum = arith.addf %b1, %b2 : tensor<100x64x96xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x96x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x64x96x!tt.ptr<f16>>
    %tok = ttg.async_copy_global_to_local %sp, %s1 : tensor<64x96x!tt.ptr<f16>> -> !ttg.memdesc<64x96xf16, #s31, #smem31, mutable, 128x96>
    ttg.async_wait %tok {num = 0 : i32}
    tt.return
  }
}

// -----

// A padded local_store into a row-split view is admitted: its
// columns grow where the view spans the allocation, so the write
// lands in the allocation's pad, not in the neighbour rows.
// CHECK-LABEL: @store_growing_rowsplit
// CHECK: ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<64x128xf16, #{{.*}}, #{{.*}}, mutable, 128x128>
// CHECK: ttg.local_store {{.*}} : tensor<64x128xf16> -> !ttg.memdesc<64x128xf16
#s30 = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#s30b = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem30 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @store_growing_rowsplit(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.local_alloc}}
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x96xf16, #s30, #smem30, mutable>
    %s1 = ttg.memdesc_subslice %a [0, 0] : !ttg.memdesc<128x96xf16, #s30, #smem30, mutable> -> !ttg.memdesc<64x96xf16, #s30, #smem30, mutable, 128x96>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    %x = tt.load %sa : tensor<64x96x!tt.ptr<f16>>
    %sa2 = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    %ta = tt.load %sa2 : tensor<100x64x!tt.ptr<f16>>
    %ma = ttg.local_alloc %ta : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #s30b, #smem30, mutable>
    %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #s30b, #smem30, mutable> -> tensor<100x64xf16>
    %e1 = tt.expand_dims %x {axis = 0 : i32} : tensor<64x96xf16> -> tensor<1x64x96xf16>
    %b1 = tt.broadcast %e1 : tensor<1x64x96xf16> -> tensor<100x64x96xf16>
    %e2 = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
    %b2 = tt.broadcast %e2 : tensor<100x64x1xf16> -> tensor<100x64x96xf16>
    %sum = arith.addf %b1, %b2 : tensor<100x64x96xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x96x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x64x96x!tt.ptr<f16>>
    ttg.local_store %x, %s1 : tensor<64x96xf16> -> !ttg.memdesc<64x96xf16, #s30, #smem30, mutable, 128x96>
    tt.return
  }
}

// -----

// A padded local_store into a subslice whose padded extent grows
// (64x160 over a 64x256 allocation) rejects: the store has no mask
// to keep it off the neighbour columns.
#s15 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem15 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @store_growing_subslice(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<64x160x!tt.ptr<f16>>
    %slot = ttg.local_alloc : () -> !ttg.memdesc<64x256xf16, #s15, #smem15, mutable>
    %v = ttg.memdesc_subslice %slot [0, 0] : !ttg.memdesc<64x256xf16, #s15, #smem15, mutable> -> !ttg.memdesc<64x160xf16, #s15, #smem15, mutable, 64x256>
    // expected-error @+1 {{'ttg.local_store' op on an NPOT tensor is unsupported}}
    ttg.local_store %a, %v : tensor<64x160xf16> -> !ttg.memdesc<64x160xf16, #s15, #smem15, mutable, 64x256>
    %sa2 = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    %ta = tt.load %sa2 : tensor<100x64x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %ma = ttg.local_alloc %ta : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #s15, #smem15, mutable>
    %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #s15, #smem15, mutable> -> tensor<100x64xf16>
    %e = tt.expand_dims %a {axis = 0 : i32} : tensor<64x160xf16> -> tensor<1x64x160xf16>
    %bc = tt.broadcast %e : tensor<1x64x160xf16> -> tensor<100x64x160xf16>
    %e2 = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
    %b2 = tt.broadcast %e2 : tensor<100x64x1xf16> -> tensor<100x64x160xf16>
    %sum = arith.addf %bc, %b2 : tensor<100x64x160xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x160x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x64x160x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// cp.async into a destination view whose padded extent grows
// (64x160 inside a 64x256 allocation) rejects: its masked lanes
// zero-fill shared memory past the view's own extent.
#s18 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem18 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @cp_async_growing_dst(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
    %slot = ttg.local_alloc : () -> !ttg.memdesc<64x256xf16, #s18, #smem18, mutable>
    %dst = ttg.memdesc_subslice %slot [0, 0] : !ttg.memdesc<64x256xf16, #s18, #smem18, mutable> -> !ttg.memdesc<64x160xf16, #s18, #smem18, mutable, 64x256>
    %sp = tt.splat %pa : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>>
    %x = tt.load %sp : tensor<64x160x!tt.ptr<f16>>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<100x64x!tt.ptr<f16>>
    %ta = tt.load %sa : tensor<100x64x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT shared allocation is not exact in its shared layout}}
    %ma = ttg.local_alloc %ta : (tensor<100x64xf16>) -> !ttg.memdesc<100x64xf16, #s18, #smem18, mutable>
    %va = ttg.local_load %ma : !ttg.memdesc<100x64xf16, #s18, #smem18, mutable> -> tensor<100x64xf16>
    %e1 = tt.expand_dims %x {axis = 0 : i32} : tensor<64x160xf16> -> tensor<1x64x160xf16>
    %b1 = tt.broadcast %e1 : tensor<1x64x160xf16> -> tensor<100x64x160xf16>
    %e2 = tt.expand_dims %va {axis = 2 : i32} : tensor<100x64xf16> -> tensor<100x64x1xf16>
    %b2 = tt.broadcast %e2 : tensor<100x64x1xf16> -> tensor<100x64x160xf16>
    %sum = arith.addf %b1, %b2 : tensor<100x64x160xf16>
    %so = tt.splat %po : !tt.ptr<f16> -> tensor<100x64x160x!tt.ptr<f16>>
    tt.store %so, %sum : tensor<100x64x160x!tt.ptr<f16>>
    // expected-error @+1 {{'ttg.async_copy_global_to_local' op on an NPOT tensor is unsupported}}
    %tok = ttg.async_copy_global_to_local %sp, %dst : tensor<64x160x!tt.ptr<f16>> -> !ttg.memdesc<64x160xf16, #s18, #smem18, mutable, 64x256>
    ttg.async_wait %tok {num = 0 : i32}
    tt.return
  }
}

// -----

#tile = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @warp_capture_independent_tma
  tt.func @warp_capture_independent_tma(%desc: !tt.tensordesc<64x192xf16>, %p: !tt.ptr<f32>) {
    %i = arith.constant 0 : i32
    %c = arith.constant dense<0.0> : tensor<96x128xf32>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x192xf16, #tile, #smem, mutable>
    %bars = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #bar, #smem, mutable>
    %b = ttg.memdesc_index %bars[%i] : !ttg.memdesc<3xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.init_barrier %b, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    // CHECK: ttg.warp_specialize(
    // CHECK: partition0({{.*}}: tensor<128x128xf32>, {{.*}}: !ttg.memdesc<2x64x192xf16, {{.*}}: !ttg.memdesc<3xi64, {{.*}}: !tt.tensordesc<64x192xf16>)
    ttg.warp_specialize(%c, %p, %buf, %bars, %desc)
    default {
      ttg.warp_yield
    }
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on ttg.warp_specialize.partitions}}
    partition0(%value: tensor<96x128xf32>, %ptr: !tt.ptr<f32>, %tiles: !ttg.memdesc<2x64x192xf16, #tile, #smem, mutable>, %barriers: !ttg.memdesc<3xi64, #bar, #smem, mutable>, %d: !tt.tensordesc<64x192xf16>) num_warps(4) {
      %zero = arith.constant 0 : i32
      %true = arith.constant true
      %s = tt.splat %ptr : !tt.ptr<f32> -> tensor<96x128x!tt.ptr<f32>>
      // CHECK: tt.store {{[^,]+}}, {{[^,]+}}, {{.*}} : tensor<128x128x!tt.ptr<f32>>
      tt.store %s, %value : tensor<96x128x!tt.ptr<f32>>
      %dst = ttg.memdesc_index %tiles[%zero] : !ttg.memdesc<2x64x192xf16, #tile, #smem, mutable> -> !ttg.memdesc<64x192xf16, #tile, #smem, mutable>
      %mbar = ttg.memdesc_index %barriers[%zero] : !ttg.memdesc<3xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.barrier_expect %mbar, 24576, %true : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      // CHECK: ttng.async_tma_copy_global_to_local {{.*}} : !tt.tensordesc<64x192xf16>, {{.*}} -> !ttg.memdesc<64x192xf16,
      ttng.async_tma_copy_global_to_local %d[%zero, %zero] %dst, %mbar, %true : !tt.tensordesc<64x192xf16>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<64x192xf16, #tile, #smem, mutable>
      ttng.wait_barrier %mbar, %zero : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttg.warp_return
    } : (tensor<96x128xf32>, !tt.ptr<f32>, !ttg.memdesc<2x64x192xf16, #tile, #smem, mutable>, !ttg.memdesc<3xi64, #bar, #smem, mutable>, !tt.tensordesc<64x192xf16>) -> ()
    tt.return
  }
}

// -----

// A local_load of an NPOT prefix (16x96) of a pow2 swizzled allocation
// (16x128) pads to the allocation's extent; the store masks the pad columns.
#s20 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem20 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_npot_prefix
  tt.func @load_npot_prefix(%po: !tt.ptr<f16>) {
    // CHECK: %[[COLS:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    // CHECK: %[[N:.*]] = arith.constant dense<96> : tensor<128xi32>
    // CHECK: %[[LIVE:.*]] = arith.cmpi slt, %[[COLS]], %[[N]] : tensor<128xi32>
    // CHECK: %[[ROW:.*]] = tt.expand_dims %[[LIVE]] {axis = 0 : i32}
    // CHECK: %[[MASK:.*]] = tt.broadcast %[[ROW]] : tensor<1x128xi1> -> tensor<16x128xi1>
    %slot = ttg.local_alloc : () -> !ttg.memdesc<16x128xf16, #s20, #smem20, mutable>
    // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %{{.*}}[0, 0] : {{.*}} -> !ttg.memdesc<16x128xf16, #{{.*}}, #{{.*}}, mutable>{{$}}
    %v = ttg.memdesc_subslice %slot [0, 0] : !ttg.memdesc<16x128xf16, #s20, #smem20, mutable> -> !ttg.memdesc<16x96xf16, #s20, #smem20, mutable, 16x128>
    // CHECK: %[[LD:.*]] = ttg.local_load %[[VIEW]] : {{.*}} -> tensor<16x128xf16>
    // expected-remark @+1 {{NPOT mixed-radix local_load of an allocation prefix is not yet supported}}
    %x = ttg.local_load %v : !ttg.memdesc<16x96xf16, #s20, #smem20, mutable, 16x128> -> tensor<16x96xf16>
    %p = tt.splat %po : !tt.ptr<f16> -> tensor<16x96x!tt.ptr<f16>>
    // CHECK: tt.store %{{.*}}, %[[LD]], %[[MASK]] : tensor<16x128x!tt.ptr<f16>>
    tt.store %p, %x : tensor<16x96x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// Control: a pow2 prefix (16x64) of the same allocation keeps its shape.
#s21 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem21 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_pow2_prefix
  tt.func @load_pow2_prefix(%po: !tt.ptr<f16>) {
    %slot = ttg.local_alloc : () -> !ttg.memdesc<16x128xf16, #s21, #smem21, mutable>
    // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %{{.*}}[0, 0] : {{.*}} -> !ttg.memdesc<16x64xf16, {{.*}}, 16x128>
    %v = ttg.memdesc_subslice %slot [0, 0] : !ttg.memdesc<16x128xf16, #s21, #smem21, mutable> -> !ttg.memdesc<16x64xf16, #s21, #smem21, mutable, 16x128>
    // CHECK: %[[LD:.*]] = ttg.local_load %[[VIEW]] : {{.*}} -> tensor<16x64xf16>
    %x = ttg.local_load %v : !ttg.memdesc<16x64xf16, #s21, #smem21, mutable, 16x128> -> tensor<16x64xf16>
    %p = tt.splat %po : !tt.ptr<f16> -> tensor<16x64x!tt.ptr<f16>>
    // CHECK: tt.store %{{.*}}, %[[LD]] : tensor<16x64x!tt.ptr<f16>>
    tt.store %p, %x : tensor<16x64x!tt.ptr<f16>>
    tt.return
  }
}

// -----

// A local_load of a transposed NPOT prefix (96x16 of a 16x96 prefix of a
// 16x128 allocation) pads to the transposed cover; the store masks pad rows.
#s22 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#s22t = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem22 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_npot_prefix_trans
  tt.func @load_npot_prefix_trans(%po: !tt.ptr<f16>) {
    // CHECK: %[[ROWS:.*]] = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    // CHECK: %[[N:.*]] = arith.constant dense<96> : tensor<128xi32>
    // CHECK: %[[LIVE:.*]] = arith.cmpi slt, %[[ROWS]], %[[N]] : tensor<128xi32>
    // CHECK: %[[COL:.*]] = tt.expand_dims %[[LIVE]] {axis = 1 : i32}
    // CHECK: %[[MASK:.*]] = tt.broadcast %[[COL]] : tensor<128x1xi1> -> tensor<128x16xi1>
    %slot = ttg.local_alloc : () -> !ttg.memdesc<16x128xf16, #s22, #smem22, mutable>
    // CHECK: %[[VIEW:.*]] = ttg.memdesc_subslice %{{.*}}[0, 0] : {{.*}} -> !ttg.memdesc<16x128xf16, #{{.*}}, #{{.*}}, mutable>{{$}}
    %v = ttg.memdesc_subslice %slot [0, 0] : !ttg.memdesc<16x128xf16, #s22, #smem22, mutable> -> !ttg.memdesc<16x96xf16, #s22, #smem22, mutable, 16x128>
    // CHECK: %[[T:.*]] = ttg.memdesc_trans %[[VIEW]] {{.*}} -> !ttg.memdesc<128x16xf16, #{{.*}}, #{{.*}}, mutable>{{$}}
    %t = ttg.memdesc_trans %v {order = array<i32: 1, 0>} : !ttg.memdesc<16x96xf16, #s22, #smem22, mutable, 16x128> -> !ttg.memdesc<96x16xf16, #s22t, #smem22, mutable, 128x16>
    // CHECK: %[[LD:.*]] = ttg.local_load %[[T]] : {{.*}} -> tensor<128x16xf16>
    // expected-remark @+1 {{NPOT mixed-radix local_load of an allocation prefix is not yet supported}}
    %x = ttg.local_load %t : !ttg.memdesc<96x16xf16, #s22t, #smem22, mutable, 128x16> -> tensor<96x16xf16>
    %p = tt.splat %po : !tt.ptr<f16> -> tensor<96x16x!tt.ptr<f16>>
    // CHECK: tt.store %{{.*}}, %[[LD]], %[[MASK]] : tensor<128x16x!tt.ptr<f16>>
    tt.store %p, %x : tensor<96x16x!tt.ptr<f16>>
    tt.return
  }
}
