// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -tritongpu-prefetch | env TRITON_ALLOW_NPOT=1 triton-opt | FileCheck %s

// An exact K80 mma.sync dot prefetches five k16 slices of the NPOT 64x80 A
// buffer; the second triton-opt re-verifies those pow2 views.
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#A = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>
#B = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
#A4 = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#B4 = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

// CHECK-LABEL: tt.func @k80(
// CHECK: ttg.memdesc_subslice %{{.*}}[0, 0] : !ttg.memdesc<64x80xf16, #shared, #smem> -> !ttg.memdesc<64x16xf16, #shared, #smem, 64x80>
// CHECK: scf.for
// CHECK: ttg.memdesc_subslice %{{.*}}[0, 16] : !ttg.memdesc<64x80xf16, #shared, #smem> -> !ttg.memdesc<64x16xf16, #shared, #smem, 64x80>
// CHECK: ttg.memdesc_subslice %{{.*}}[0, 64] : !ttg.memdesc<64x80xf16, #shared, #smem> -> !ttg.memdesc<64x16xf16, #shared, #smem, 64x80>

// At kWidth 4 the slice is 32 wide and doesn't tile K80, so the dot stays
// whole (Prefetch has no remainder slice; slicing it never terminated).
// CHECK-LABEL: tt.func @k80_kwidth4
// CHECK-NOT: ttg.memdesc_subslice
// CHECK: tt.return

// B's k-slices are NPOT 16x192 row views of the mixed-radix 80x192 buffer,
// whose loads add the origin, so this dot is sliced too.
// CHECK-LABEL: tt.func @k80_n192
// CHECK: ttg.memdesc_subslice %{{.*}}[0, 0] : !ttg.memdesc<80x192xf16, #shared, #smem> -> !ttg.memdesc<16x192xf16, #shared, #smem, 80x192>
// CHECK: scf.for
// CHECK: ttg.memdesc_subslice %{{.*}}[64, 0] : !ttg.memdesc<80x192xf16, #shared, #smem> -> !ttg.memdesc<16x192xf16, #shared, #smem, 80x192>

// B's k-slices of an NVMMA 80x128 buffer would be pow2 row views across its
// two panels, which the view type rejects, so the dot stays whole.
// CHECK-LABEL: tt.func @k80_nvmma_n128
// CHECK-NOT: ttg.memdesc_subslice
// CHECK: tt.return

module attributes {"ttg.num-warps" = 4 : i32} {
tt.func @k80(%lb: index, %ub: index, %step: index, %a0: !ttg.memdesc<64x80xf16, #shared, #smem>, %b0: !ttg.memdesc<80x64xf16, #shared, #smem>) -> tensor<64x64xf32, #mma> {
  %c0 = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
  %r:3 = scf.for %iv = %lb to %ub step %step iter_args(%a = %a0, %b = %b0, %acc = %c0) -> (!ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x64xf16, #shared, #smem>, tensor<64x64xf32, #mma>) {
    %ao = ttg.local_load %a : !ttg.memdesc<64x80xf16, #shared, #smem> -> tensor<64x80xf16, #A>
    %bo = ttg.local_load %b : !ttg.memdesc<80x64xf16, #shared, #smem> -> tensor<80x64xf16, #B>
    %d = tt.dot %ao, %bo, %acc : tensor<64x80xf16, #A> * tensor<80x64xf16, #B> -> tensor<64x64xf32, #mma>
    scf.yield %a, %b, %d : !ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x64xf16, #shared, #smem>, tensor<64x64xf32, #mma>
  }
  tt.return %r#2 : tensor<64x64xf32, #mma>
}

tt.func @k80_kwidth4(%lb: index, %ub: index, %step: index, %a0: !ttg.memdesc<64x80xf16, #shared, #smem>, %b0: !ttg.memdesc<80x64xf16, #shared, #smem>) -> tensor<64x64xf32, #mma> {
  %c0 = arith.constant dense<0.0> : tensor<64x64xf32, #mma>
  %r:3 = scf.for %iv = %lb to %ub step %step iter_args(%a = %a0, %b = %b0, %acc = %c0) -> (!ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x64xf16, #shared, #smem>, tensor<64x64xf32, #mma>) {
    %ao = ttg.local_load %a : !ttg.memdesc<64x80xf16, #shared, #smem> -> tensor<64x80xf16, #A4>
    %bo = ttg.local_load %b : !ttg.memdesc<80x64xf16, #shared, #smem> -> tensor<80x64xf16, #B4>
    %d = tt.dot %ao, %bo, %acc : tensor<64x80xf16, #A4> * tensor<80x64xf16, #B4> -> tensor<64x64xf32, #mma>
    scf.yield %a, %b, %d : !ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x64xf16, #shared, #smem>, tensor<64x64xf32, #mma>
  }
  tt.return %r#2 : tensor<64x64xf32, #mma>
}

tt.func @k80_n192(%lb: index, %ub: index, %step: index, %a0: !ttg.memdesc<64x80xf16, #shared, #smem>, %b0: !ttg.memdesc<80x192xf16, #shared, #smem>, %p: !tt.ptr<f32>) {
  %c0 = arith.constant dense<0.0> : tensor<64x192xf32, #mma>
  %r:3 = scf.for %iv = %lb to %ub step %step iter_args(%a = %a0, %b = %b0, %acc = %c0) -> (!ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x192xf16, #shared, #smem>, tensor<64x192xf32, #mma>) {
    %ao = ttg.local_load %a : !ttg.memdesc<64x80xf16, #shared, #smem> -> tensor<64x80xf16, #A>
    %bo = ttg.local_load %b : !ttg.memdesc<80x192xf16, #shared, #smem> -> tensor<80x192xf16, #B>
    %d = tt.dot %ao, %bo, %acc : tensor<64x80xf16, #A> * tensor<80x192xf16, #B> -> tensor<64x192xf32, #mma>
    scf.yield %a, %b, %d : !ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x192xf16, #shared, #smem>, tensor<64x192xf32, #mma>
  }
  %q = tt.splat %p : !tt.ptr<f32> -> tensor<64x192x!tt.ptr<f32>, #mma>
  tt.store %q, %r#2 : tensor<64x192x!tt.ptr<f32>, #mma>
  tt.return
}

tt.func @k80_nvmma_n128(%lb: index, %ub: index, %step: index, %a0: !ttg.memdesc<64x80xf16, #shared, #smem>, %b0: !ttg.memdesc<80x128xf16, #nvmma, #smem>) -> tensor<64x128xf32, #mma> {
  %c0 = arith.constant dense<0.0> : tensor<64x128xf32, #mma>
  %r:3 = scf.for %iv = %lb to %ub step %step iter_args(%a = %a0, %b = %b0, %acc = %c0) -> (!ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x128xf16, #nvmma, #smem>, tensor<64x128xf32, #mma>) {
    %ao = ttg.local_load %a : !ttg.memdesc<64x80xf16, #shared, #smem> -> tensor<64x80xf16, #A>
    %bo = ttg.local_load %b : !ttg.memdesc<80x128xf16, #nvmma, #smem> -> tensor<80x128xf16, #B>
    %d = tt.dot %ao, %bo, %acc : tensor<64x80xf16, #A> * tensor<80x128xf16, #B> -> tensor<64x128xf32, #mma>
    scf.yield %a, %b, %d : !ttg.memdesc<64x80xf16, #shared, #smem>, !ttg.memdesc<80x128xf16, #nvmma, #smem>, tensor<64x128xf32, #mma>
  }
  tt.return %r#2 : tensor<64x128xf32, #mma>
}
}
