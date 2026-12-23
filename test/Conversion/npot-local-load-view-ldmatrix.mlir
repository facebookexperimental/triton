// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --allocate-shared-memory-nv=compute-capability=80 --convert-triton-gpu-to-llvm=compute-capability=80 | FileCheck %s
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --allocate-shared-memory-nv=compute-capability=80 --convert-triton-gpu-to-llvm=compute-capability=80 --convert-nv-gpu-to-llvm | mlir-translate --mlir-to-llvmir | opt -O3 -S | llc -mtriple nvptx64-nvidia-cuda -mcpu=sm_80 | FileCheck %s --check-prefix=PTX

// Prefetch's 16-row k-slices of B, loaded by ldmatrix a 16x64 chunk at a time.
// An 80x192 or 96x192 buffer is mixed-radix: a 16x64 or 32x64 box, an odd row
// digit and 64-column panels 80 x 64 or 96 x 64 elements apart.
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#s = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
#B = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 2}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
  // The origin, row 16, is element 1024 and adds to each panel's offset:
  // panels at bytes 2048, 12288 and 22528 (XOR gives 8192 for the second).
  // CHECK-LABEL: @b_80x192_view_row16
  // PTX-LABEL: .entry b_80x192_view_row16(
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+2048];
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+12288];
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+22528];
  // PTX-NOT: ldmatrix
  tt.func @b_80x192_view_row16() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<80x192xf16, #s, #smem, mutable>
    %v = ttg.memdesc_subslice %a [16, 0] : !ttg.memdesc<80x192xf16, #s, #smem, mutable> -> !ttg.memdesc<16x192xf16, #s, #smem, mutable, 80x192>
    %l = ttg.local_load %v : !ttg.memdesc<16x192xf16, #s, #smem, mutable, 80x192> -> tensor<16x192xf16, #B>
    tt.return
  }
  // Row 48 is row 16 of the second 32-row box: 1024 + 2048 elements. Its
  // ldmatrix rows stay 16-byte aligned.
  // CHECK-LABEL: @b_96x192_view_row48
  // PTX-LABEL: .entry b_96x192_view_row48(
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+6144];
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+18432];
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+30720];
  // PTX-NOT: ldmatrix
  tt.func @b_96x192_view_row48() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<96x192xf16, #s, #smem, mutable>
    %v = ttg.memdesc_subslice %a [48, 0] : !ttg.memdesc<96x192xf16, #s, #smem, mutable> -> !ttg.memdesc<16x192xf16, #s, #smem, mutable, 96x192>
    %l = ttg.local_load %v : !ttg.memdesc<16x192xf16, #s, #smem, mutable, 96x192> -> tensor<16x192xf16, #B>
    tt.return
  }
  // Control: 64 rows keep the radix-2 cover, so the origin still XORs in.
  // CHECK-LABEL: @b_64x192_view_row16
  // CHECK: %[[ORIGIN:.*]] = llvm.mul
  // CHECK-NEXT: llvm.xor %{{.*}}, %[[ORIGIN]] : i32
  // CHECK: nvvm.ldmatrix
  // PTX-LABEL: .entry b_64x192_view_row16(
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+2048];
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+10240];
  // PTX-COUNT-2: ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{.*}}+18432];
  // PTX-NOT: ldmatrix
  tt.func @b_64x192_view_row16() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<64x192xf16, #s, #smem, mutable>
    %v = ttg.memdesc_subslice %a [16, 0] : !ttg.memdesc<64x192xf16, #s, #smem, mutable> -> !ttg.memdesc<16x192xf16, #s, #smem, mutable, 64x192>
    %l = ttg.local_load %v : !ttg.memdesc<16x192xf16, #s, #smem, mutable, 64x192> -> tensor<16x192xf16, #B>
    tt.return
  }
  // An 80x144 view at a runtime origin, a multiple of 16 (144's pow2 part).
  // getPow2Chunks caps each box at that part, so its 16x16 chunks start
  // box-aligned and stay within one 64-column panel.
  // CHECK-LABEL: @b_80x144_runtime_view
  // CHECK-COUNT-45: nvvm.ldmatrix
  // CHECK-NOT: nvvm.ldmatrix
  // PTX-LABEL: .entry b_80x144_runtime_view(
  // PTX-COUNT-45: ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16
  // PTX-NOT: ldmatrix
  tt.func @b_80x144_runtime_view(%o0: i32, %o1: i32) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<80x192xf16, #s, #smem, mutable>
    %v = ttg.memdesc_dynamic_subslice %a [%o0, %o1] : !ttg.memdesc<80x192xf16, #s, #smem, mutable> -> !ttg.memdesc<80x144xf16, #s, #smem, mutable, 80x192>
    %l = ttg.local_load %v : !ttg.memdesc<80x144xf16, #s, #smem, mutable, 80x192> -> tensor<80x144xf16, #B>
    tt.return
  }
  // A 32-row chunk spans two 16-row boxes, so the view loads run by run, from
  // element 2048 (row 32) on.
  // CHECK-LABEL: @b_80x192_view_32_rows
  // CHECK-NOT: nvvm.ldmatrix
  // CHECK-COUNT-96: llvm.load {{.*}}ptr<3>
  // CHECK-NOT: nvvm.ldmatrix
  // PTX-LABEL: .entry b_80x192_view_32_rows(
  // PTX-NOT: ldmatrix
  // PTX: ld.shared.b16 {{.*}}+4096];
  tt.func @b_80x192_view_32_rows(%q: !tt.ptr<f16>) {
    %a = ttg.local_alloc : () -> !ttg.memdesc<80x192xf16, #s, #smem, mutable>
    %v = ttg.memdesc_subslice %a [32, 0] : !ttg.memdesc<80x192xf16, #s, #smem, mutable> -> !ttg.memdesc<32x192xf16, #s, #smem, mutable, 80x192>
    %l = ttg.local_load %v : !ttg.memdesc<32x192xf16, #s, #smem, mutable, 80x192> -> tensor<32x192xf16, #B>
    %qs = tt.splat %q : !tt.ptr<f16> -> tensor<32x192x!tt.ptr<f16>, #B>
    tt.store %qs, %l : tensor<32x192x!tt.ptr<f16>, #B>
    tt.return
  }
}
