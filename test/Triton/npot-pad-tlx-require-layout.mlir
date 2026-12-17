// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad='target=cuda:90 num-warps=4' -verify-diagnostics | FileCheck %s

// A layout anchor forwards its shape: an NPOT tile through
// tlx.require_layout keeps its exact size instead of padding the whole
// connected component.
// CHECK-LABEL: @require_layout_96
tt.func @require_layout_96(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: tlx.require_layout %{{.*}} : tensor<96x32xf16> -> tensor<96x32xf16>
  // CHECK: tt.store %{{.*}} : tensor<96x32x!tt.ptr<f16>>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<96x32x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<96x32x!tt.ptr<f16>>
  %r = tlx.require_layout %a : tensor<96x32xf16> -> tensor<96x32xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<96x32x!tt.ptr<f16>>
  tt.store %so, %r : tensor<96x32x!tt.ptr<f16>>
  tt.return
}

// -----

// Control: a power-of-two tile is unchanged.
// CHECK-LABEL: @require_layout_128
tt.func @require_layout_128(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: tlx.require_layout %{{.*}} : tensor<128x32xf16> -> tensor<128x32xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x32x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<128x32x!tt.ptr<f16>>
  %r = tlx.require_layout %a : tensor<128x32xf16> -> tensor<128x32xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<128x32x!tt.ptr<f16>>
  tt.store %so, %r : tensor<128x32x!tt.ptr<f16>>
  tt.return
}

// -----

// A strict release anchor forwards its shape the same way.
// CHECK-LABEL: @release_layout_96
tt.func @release_layout_96(%pa: !tt.ptr<f16>, %po: !tt.ptr<f16>) {
  // CHECK: tlx.release_layout %{{.*}} : tensor<96x32xf16> -> tensor<96x32xf16>
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<96x32x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<96x32x!tt.ptr<f16>>
  %r = tlx.release_layout %a : tensor<96x32xf16> -> tensor<96x32xf16>
  %so = tt.splat %po : !tt.ptr<f16> -> tensor<96x32x!tt.ptr<f16>>
  tt.store %so, %r : tensor<96x32x!tt.ptr<f16>>
  tt.return
}

// -----

// An anchor whose encoded result is legal for its NPOT shape (the
// instruction shape divides the tensor shape) is admitted and
// keeps its exact size.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8, 16]}>
tt.func @require_layout_mma_104() {
  %c = arith.constant dense<0.0> : tensor<64x104xf32>
  // CHECK: tlx.require_layout %{{.*}} : tensor<64x104xf32> -> tensor<64x104xf32, #mma>
  %r = tlx.require_layout %c : tensor<64x104xf32> -> tensor<64x104xf32, #mma>
  tt.return
}

// -----

// Control: the same anchor at N=100 rejects; the layout is not
// exact at that shape.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8, 16]}>
tt.func @require_layout_mma_100() {
  %c = arith.constant dense<0.0> : tensor<64x100xf32>
  // expected-remark @+2 {{NPOT mixed-radix layout is not yet supported for tensor<64x100xf32}}
  // expected-error @+1 {{on an NPOT pointer-to-tensor, descriptor, memory descriptor or encoded tensor is unsupported}}
  %r = tlx.require_layout %c : tensor<64x100xf32> -> tensor<64x100xf32, #mma>
  tt.return
}

// -----

// A legal MMA-encoded tensor in a component that pads rejects at
// the first op the pass checks, not at the op-specific branch
// that would otherwise admit it.
#mma2 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @mma_acc_in_padded(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
    // expected-error @+1 {{'arith.constant' op with a legal encoded NPOT tensor in a padded component is unsupported}}
    %c = arith.constant dense<0.0> : tensor<64x104xf32, #mma2>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x40x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<64x40x!tt.ptr<f16>>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<40x104x!tt.ptr<f16>>
    %b = tt.load %sb : tensor<40x104x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT dot is not yet supported on wgmma with K 40, whose power-of-two part 8 is less than k16}}
    %d = tt.dot %a, %b, %c : tensor<64x40xf16> * tensor<40x104xf16> -> tensor<64x104xf32, #mma2>
    %r = tlx.release_layout %d : tensor<64x104xf32, #mma2> -> tensor<64x104xf32>
    %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x104x!tt.ptr<f32>>
    tt.store %so, %r : tensor<64x104x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// In a layout-fixed component an alloc whose rows tile no whole
// swizzle atom can neither pad nor stay: it rejects.
#mma3 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 8, 16]}>
#swz3 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem3 = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @fixed_alloc_104(%po: !tt.ptr<f32>) {
    %c = arith.constant dense<0.0> : tensor<64x104xf32>
    %cr = tlx.require_layout %c : tensor<64x104xf32> -> tensor<64x104xf32, #mma3>
    %rel = tlx.release_layout %cr {relaxed = true} : tensor<64x104xf32, #mma3> -> tensor<64x104xf32>
    // expected-error @+1 {{'ttg.local_alloc' op with a source that is not exact in its shared layout is unsupported}}
    %buf = ttg.local_alloc %rel : (tensor<64x104xf32>) -> !ttg.memdesc<64x104xf32, #swz3, #smem3, mutable, 64x128>
    %v = ttg.local_load %buf : !ttg.memdesc<64x104xf32, #swz3, #smem3, mutable, 64x128> -> tensor<64x104xf32>
    %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x104x!tt.ptr<f32>>
    tt.store %so, %v : tensor<64x104x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Pin: one op holding both a pow2 encoded tensor and an NPOT type in
// a padding component: the pow2 tensor is not itself rejected.
// CHECK-LABEL: @pow2_const_in_padded
// CHECK: tt.dot {{.*}} : tensor<64x128xf16> * tensor<128x128xf16> -> tensor<64x128xf32, #{{.*}}>
#mma6 = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @pow2_const_in_padded(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %n: i32) {
    %x = arith.constant dense<0.0> : tensor<64x128xf32, #mma6>
    %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x100x!tt.ptr<f16>>
    %a = tt.load %sa : tensor<64x100x!tt.ptr<f16>>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<100x128x!tt.ptr<f16>>
    %b = tt.load %sb : tensor<100x128x!tt.ptr<f16>>
    %y = arith.constant dense<0.0> : tensor<64x100xf32>
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %x, %yy = %y) -> (tensor<64x128xf32, #mma6>, tensor<64x100xf32>) : i32 {
      // expected-remark @+1 {{NPOT dot is not yet supported}}
      %d = tt.dot %a, %b, %acc : tensor<64x100xf16> * tensor<100x128xf16> -> tensor<64x128xf32, #mma6>
      scf.yield %d, %yy : tensor<64x128xf32, #mma6>, tensor<64x100xf32>
    }
    tt.return
  }
}

// -----

// Negative control: a memdesc require_layout onto a tile that is
// not a legal shared tile (104 is not a multiple of vec * maxPhase)
// pads its component, so the signature holding its source rejects.
#nvmmaR = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#swzR = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [1, 0]}>
#smemR = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // expected-error @+1 {{'tt.func' op with an NPOT tensor or memdesc in its signature is unsupported}}
  tt.func @require_layout_memdesc_illegal(%buf: !ttg.memdesc<64x104xf32, #nvmmaR, #smemR, mutable>) {
    // expected-remark @+1 {{NPOT mixed-radix layout is not yet supported on tlx.require_layout}}
    %r = tlx.require_layout %buf : !ttg.memdesc<64x104xf32, #nvmmaR, #smemR, mutable> -> !ttg.memdesc<64x104xf32, #swzR, #smemR, mutable>
    tt.return
  }
}

// -----

// With one warp, the 96 elements fit exactly at three per thread.
// CHECK-LABEL: @ws_partition_1warp_tensor
// CHECK: tt.load {{.*}} : tensor<96x!tt.ptr<f32>>
// CHECK: tt.store {{.*}} : tensor<96x!tt.ptr<f32>>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_partition_1warp_tensor(%pa: !tt.ptr<f32>) {
    ttg.warp_specialize(%pa)
    default {
      ttg.warp_yield
    }
    partition0(%pi: !tt.ptr<f32>) num_warps(1) {
      %s = tt.splat %pi : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
      %v = tt.load %s : tensor<96x!tt.ptr<f32>>
      tt.store %s, %v : tensor<96x!tt.ptr<f32>>
      ttg.warp_return
    } : (!tt.ptr<f32>) -> ()
    tt.return
  }
}

// -----

// Outside a worker partition, the four-warp pass option wins over the module.
// CHECK-LABEL: @module_1warp_pass_4warp_tensor
// CHECK: tt.load {{.*}} : tensor<128x!tt.ptr<f32>>
// CHECK: tt.store {{.*}} : tensor<128x!tt.ptr<f32>>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @module_1warp_pass_4warp_tensor(%pa: !tt.ptr<f32>) {
    // expected-remark @+1 {{NPOT tensors pad: their mixed-radix layouts take 768 registers x lanes x warps, their pow2 layouts 256}}
    %s = tt.splat %pa : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
    %v = tt.load %s : tensor<96x!tt.ptr<f32>>
    tt.store %s, %v : tensor<96x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// At two warps the padded tile can vectorize, even in a nested block.
// CHECK-LABEL: @ws_partition_vector
// CHECK: tt.load {{.*}} : tensor<128x!tt.ptr<f32>>
// CHECK: tt.store {{.*}} : tensor<128x!tt.ptr<f32>>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_partition_vector(%pa: !tt.ptr<f32>, %pred: i1) {
    ttg.warp_specialize(%pa, %pred)
    default {
      ttg.warp_yield
    }
    partition0(%pi: !tt.ptr<f32>, %p: i1) num_warps(2) {
      scf.if %p {
        %i = tt.make_range {start = 0 : i32, end = 96 : i32} : tensor<96xi32>
        %s = tt.splat %pi : !tt.ptr<f32> -> tensor<96x!tt.ptr<f32>>
        %ptr = tt.addptr %s, %i {tt.divisibility = 16 : i32} : tensor<96x!tt.ptr<f32>>, tensor<96xi32>
        // expected-remark @+1 {{NPOT loads and stores pad: exact takes 192 vector accesses, padded 128}}
        %v = tt.load %ptr : tensor<96x!tt.ptr<f32>>
        tt.store %ptr, %v : tensor<96x!tt.ptr<f32>>
      }
      ttg.warp_return
    } : (!tt.ptr<f32>, i1) -> ()
    tt.return
  }
}

// -----

// WGMMA can take this exact N at four warps, but not in a one-warp worker.
// CHECK-LABEL: @ws_partition_dot
// CHECK: tt.dot {{.*}} -> tensor<64x128xf32>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @ws_partition_dot(%pb: !tt.ptr<f16>) {
    ttg.warp_specialize(%pb)
    default {
      ttg.warp_yield
    }
    partition0(%pi: !tt.ptr<f16>) num_warps(1) {
      %a = arith.constant dense<1.0> : tensor<64x64xf16>
      %sb = tt.splat %pi : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
      %b = tt.load %sb : tensor<64x96x!tt.ptr<f16>>
      %c = arith.constant dense<0.0> : tensor<64x96xf32>
      // expected-remark @+1 {{NPOT dot is not yet supported on cuda:90: wgmma needs M a multiple of 64 and a multiple of 4 warps, got M 64 with 1 warps}}
      %d = tt.dot %a, %b, %c : tensor<64x64xf16> * tensor<64x96xf16> -> tensor<64x96xf32>
      ttg.warp_return
    } : (!tt.ptr<f16>) -> ()
    tt.return
  }
}
