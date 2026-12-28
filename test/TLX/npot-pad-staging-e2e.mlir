// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad='target=cuda:90 num-warps=8' -convert-triton-to-tritongpu='num-warps=8 target=cuda:90' -tritongpu-accelerate-matmul -tlx-insert-require-layout -tlx-propagate-layout -tlx-resolve-placeholder-layouts -tlx-finalize-user-layouts | FileCheck %s
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad='target=cuda:90 num-warps=8' -convert-triton-to-tritongpu='num-warps=8 target=cuda:90' -tritongpu-accelerate-matmul -tlx-insert-require-layout -tlx-propagate-layout -tlx-resolve-placeholder-layouts -tlx-finalize-user-layouts --allocate-shared-memory | FileCheck %s --check-prefix=B2

// Pin: an NPOT-N dot whose staged operand pads keeps the padded
// memdesc shape through TTGIR conversion, layout propagation and
// placeholder resolution.
// CHECK-LABEL: @staging_e2e_n192
// CHECK: ttng.warp_group_dot {{.*}} !ttg.memdesc<64x256xf16, {{.*}} -> tensor<64x256xf32
module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  tt.func @staging_e2e_n192(%pb: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
    %a = arith.constant dense<1.0> : tensor<64x64xf16>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x192x!tt.ptr<f16>>
    %b = tt.load %sb : tensor<64x192x!tt.ptr<f16>>
    %cst = arith.constant dense<0.000000e+00> : tensor<64x192xf32>
    %acc = tt.dot %a, %b, %cst : tensor<64x64xf16> * tensor<64x192xf16> -> tensor<64x192xf32>
    %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x192x!tt.ptr<f32>>
    tt.store %so, %acc : tensor<64x192x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// Pin, control: a power-of-two N takes the same chain unchanged.
// CHECK-LABEL: @staging_e2e_n128
// CHECK: ttng.warp_group_dot {{.*}} !ttg.memdesc<64x128xf16, {{.*}} -> tensor<64x128xf32
module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  tt.func @staging_e2e_n128(%pb: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
    %a = arith.constant dense<1.0> : tensor<64x64xf16>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>>
    %b = tt.load %sb : tensor<64x128x!tt.ptr<f16>>
    %cst = arith.constant dense<0.000000e+00> : tensor<64x128xf32>
    %acc = tt.dot %a, %b, %cst : tensor<64x64xf16> * tensor<64x128xf16> -> tensor<64x128xf32>
    %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    tt.store %so, %acc : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// The non-TMA route: a source-less 2x64x104 alloc stages a masked
// cp.async into a K=104 dot; the padded alloc, the masked copy, the
// K select before the dot and the shared allocation all survive.
// CHECK-LABEL: @staging_e2e_b2
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<2x64x128xf16
// CHECK: ttg.async_copy_global_to_local {{.*}} mask {{.*}} -> <64x128xf16
// CHECK: arith.select {{.*}} : tensor<64x128xi1
// CHECK: ttng.warp_group_dot {{.*}} tensor<64x128xf16
// B2: ttg.shared = 65536
// B2-LABEL: @staging_e2e_b2
// B2: ttg.local_alloc {allocation.offset = 0 : i32} : () -> !ttg.memdesc<2x64x128xf16
#nvmma_b2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem_b2 = #ttg.shared_memory
module attributes {"ttg.num-warps" = 8 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32, ttg.target = "cuda:90"} {
  tt.func @staging_e2e_b2(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %po: !tt.ptr<f32>, %kbound: i32) {
    %c0 = arith.constant 0 : i32
    %cst0 = arith.constant dense<0.0> : tensor<64x104xf16>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<2x64x104xf16, #nvmma_b2, #smem_b2, mutable>
    %tile = ttg.memdesc_index %buf[%c0] : !ttg.memdesc<2x64x104xf16, #nvmma_b2, #smem_b2, mutable> -> !ttg.memdesc<64x104xf16, #nvmma_b2, #smem_b2, mutable>
    %rk = tt.make_range {end = 104 : i32, start = 0 : i32} : tensor<104xi32>
    %ek = tt.expand_dims %rk {axis = 0 : i32} : tensor<104xi32> -> tensor<1x104xi32>
    %bc = tt.broadcast %ek : tensor<1x104xi32> -> tensor<64x104xi32>
    %kb = tt.splat %kbound : i32 -> tensor<64x104xi32>
    %mask = arith.cmpi slt, %bc, %kb : tensor<64x104xi32>
    %sp = tt.splat %pa : !tt.ptr<f16> -> tensor<64x104x!tt.ptr<f16>>
    %tok = ttg.async_copy_global_to_local %sp, %tile mask %mask other %cst0 : tensor<64x104x!tt.ptr<f16>> -> !ttg.memdesc<64x104xf16, #nvmma_b2, #smem_b2, mutable>
    %group = ttg.async_commit_group tokens %tok
    ttg.async_wait %group {num = 0 : i32}
    %a = ttg.local_load %tile : !ttg.memdesc<64x104xf16, #nvmma_b2, #smem_b2, mutable> -> tensor<64x104xf16>
    %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<104x128x!tt.ptr<f16>>
    %b = tt.load %sb : tensor<104x128x!tt.ptr<f16>>
    %cst = arith.constant dense<0.0> : tensor<64x128xf32>
    %d = tt.dot %a, %b, %cst : tensor<64x104xf16> * tensor<104x128xf16> -> tensor<64x128xf32>
    %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x128x!tt.ptr<f32>>
    tt.store %so, %d : tensor<64x128x!tt.ptr<f32>>
    tt.return
  }
}
