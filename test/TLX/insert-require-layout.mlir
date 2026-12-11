// RUN: triton-opt -split-input-file --tlx-insert-require-layout %s | FileCheck %s

// Test 1: direct local_load -> convert_layout -> dot.
// InsertRequireLayout should synthesize explicit memdesc and tensor TLX
// constraints, but it should not retag the local_load result directly.

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #{{.*}} = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 8, order = [1, 0]}>
// CHECK-DAG: #{{.*}} = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @local_store_local_load_dot
  tt.func public @local_store_local_load_dot(%arg0: !tt.ptr<f16>, %arg1: tensor<64x32x!tt.ptr<f16>, #blocked>, %arg2: tensor<32x64x!tt.ptr<f16>, #blocked>) -> tensor<64x64xf32, #mma> {
    %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable>
    %alloc_b = ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable>
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked>
    // CHECK: %[[DESC_A:.*]] = ttg.memdesc_index
    %buf_a = ttg.memdesc_index %alloc_a[%c0_i32] : !ttg.memdesc<1x64x32xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    // CHECK: %[[DESC_B:.*]] = ttg.memdesc_index
    %buf_b = ttg.memdesc_index %alloc_b[%c0_i32] : !ttg.memdesc<1x32x64xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    %a_val = tt.load %arg1 : tensor<64x32x!tt.ptr<f16>, #blocked>
    %b_val = tt.load %arg2 : tensor<32x64x!tt.ptr<f16>, #blocked>
    ttg.local_store %a_val, %buf_a : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #shared, #smem, mutable>
    ttg.local_store %b_val, %buf_b : tensor<32x64xf16, #blocked> -> !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>
    // CHECK: %[[REQ_A_MEM:.*]] = tlx.require_layout %[[DESC_A]] {{.*}} -> !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[A_LOAD:.*]] = ttg.local_load %[[REQ_A_MEM]] : !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    %a = ttg.local_load %buf_a : !ttg.memdesc<64x32xf16, #shared, #smem, mutable> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>>
    // CHECK: %[[REQ_B_MEM:.*]] = tlx.require_layout %[[DESC_B]] {{.*}} -> !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[B_LOAD:.*]] = ttg.local_load %[[REQ_B_MEM]] : !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %b = ttg.local_load %buf_b : !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>>
    %acc = ttg.convert_layout %cst : tensor<64x64xf32, #blocked> -> tensor<64x64xf32, #mma>
    // CHECK: %[[A_REQ:.*]] = tlx.require_layout %[[A_LOAD]] : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %a_dot = ttg.convert_layout %a : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #blocked}>> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    // CHECK: %[[B_REQ:.*]] = tlx.require_layout %[[B_LOAD]] : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %b_dot = ttg.convert_layout %b : tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #blocked}>> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    // CHECK: tt.dot %[[A_REQ]], %[[B_REQ]], %{{.*}}
    %dot = tt.dot %a_dot, %b_dot, %acc, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x64xf32, #mma>
    tt.return %dot : tensor<64x64xf32, #mma>
  }
}

// -----
// Test 1b: async direct-to-LDS producer feeding local_load -> dot on CDNA4.
// InsertRequireLayout should prefer AMD's async-copy padded shared layout
// instead of the dot-derived swizzled fallback.

#blocked_6 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_6 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
#shared_6 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_6 = #ttg.shared_memory
// CHECK-DAG: #{{.*}} = #ttg.padded_shared<[512:+32] {{.*}}>
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @async_copy_local_load_dot_uses_padded
  tt.func public @async_copy_local_load_dot_uses_padded(
      %ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked_6>,
      %lhs: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma_6, kWidth = 4}>>,
      %acc: tensor<256x64xf32, #mma_6>) -> tensor<256x64xf32, #mma_6> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared_6, #smem_6, mutable>
    // CHECK: %[[BUF:.*]] = ttg.memdesc_index
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared_6, #smem_6, mutable> -> !ttg.memdesc<64x64xbf16, #shared_6, #smem_6, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked_6> -> <64x64xbf16, #shared_6, #smem_6, mutable>
    // CHECK: %[[REQ:.*]] = tlx.require_layout %[[BUF]] {{.*}} -> !ttg.memdesc<64x64xbf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[RHS_LOAD:.*]] = ttg.local_load %[[REQ]] : !ttg.memdesc<64x64xbf16, #{{.*}}, #smem, mutable> -> tensor<64x64xbf16, #{{.*}}>
    %rhs = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared_6, #smem_6, mutable> -> tensor<64x64xbf16, #blocked_6>
    // CHECK: %[[RHS_REQ:.*]] = tlx.require_layout %[[RHS_LOAD]] : tensor<64x64xbf16, #{{.*}}> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %rhs_dot = ttg.convert_layout %rhs : tensor<64x64xbf16, #blocked_6> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma_6, kWidth = 4}>>
    // CHECK: tt.dot %{{.*}}, %[[RHS_REQ]], %{{.*}}
    %dot = tt.dot %lhs, %rhs_dot, %acc : tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma_6, kWidth = 4}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma_6, kWidth = 4}>> -> tensor<256x64xf32, #mma_6>
    tt.return %dot : tensor<256x64xf32, #mma_6>
  }
}

// -----
// A dot operand constrained with `require_layout(..., pin=False)` reaches the
// dot through tlx.require_layout to a #tlx.no_verify_layout-wrapped dot
// encoding. Its allocation gets the same padded layout as a plain dot operand.

#blocked_nv = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_nv = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
#shared_nv = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_nv = #ttg.shared_memory
// CHECK-DAG: #{{.*}} = #ttg.padded_shared<[512:+32] {{.*}}>
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @no_verify_dot_operand_uses_padded
  tt.func public @no_verify_dot_operand_uses_padded(
      %ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked_nv>,
      %lhs: tensor<256x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 0, parent = #mma_nv, kWidth = 4}>>>,
      %acc: tensor<256x64xf32, #tlx.no_verify_layout<#mma_nv>>) -> tensor<256x64xf32, #tlx.no_verify_layout<#mma_nv>> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared_nv, #smem_nv, mutable>
    // CHECK: %[[BUF:.*]] = ttg.memdesc_index
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared_nv, #smem_nv, mutable> -> !ttg.memdesc<64x64xbf16, #shared_nv, #smem_nv, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked_nv> -> <64x64xbf16, #shared_nv, #smem_nv, mutable>
    // CHECK: %[[REQ:.*]] = tlx.require_layout %[[BUF]] {{.*}} -> !ttg.memdesc<64x64xbf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: ttg.local_load %[[REQ]]
    %rhs = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared_nv, #smem_nv, mutable> -> tensor<64x64xbf16, #blocked_nv>
    %rhs_dot = tlx.require_layout %rhs : tensor<64x64xbf16, #blocked_nv> -> tensor<64x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 1, parent = #mma_nv, kWidth = 4}>>>
    %dot = tt.dot %lhs, %rhs_dot, %acc : tensor<256x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 0, parent = #mma_nv, kWidth = 4}>>> * tensor<64x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 1, parent = #mma_nv, kWidth = 4}>>> -> tensor<256x64xf32, #tlx.no_verify_layout<#mma_nv>>
    tt.return %dot : tensor<256x64xf32, #tlx.no_verify_layout<#mma_nv>>
  }
}

// -----
// Two loads of one allocation that need different shared layouts (kWidth 4
// transposed reads and kWidth 2 reads) each get their constraint;
// tlx-propagate-layout reports the conflict.

#blocked_nc = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_nc = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
#shared_nc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_nc = #ttg.shared_memory
// CHECK-DAG: #[[$PADDED_NC:.*]] = #ttg.padded_shared<[512:+32] {{.*}}>
// CHECK-DAG: #[[$SWIZZLED_NC:.*]] = #ttg.swizzled_shared<{vec = 2, perPhase = 2, maxPhase = 8, order = [1, 0]}>
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @conflicting_shared_layouts_insert_both
  tt.func public @conflicting_shared_layouts_insert_both(
      %ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked_nc>,
      %lhs4: tensor<256x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 0, parent = #mma_nc, kWidth = 4}>>>,
      %lhs2: tensor<256x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 0, parent = #mma_nc, kWidth = 2}>>>,
      %acc4: tensor<256x64xf32, #tlx.no_verify_layout<#mma_nc>>,
      %acc2: tensor<256x64xf32, #tlx.no_verify_layout<#mma_nc>>) -> tensor<256x64xf32, #tlx.no_verify_layout<#mma_nc>> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #shared_nc, #smem_nc, mutable>
    // CHECK: %[[BUF:.*]] = ttg.memdesc_index
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #shared_nc, #smem_nc, mutable> -> !ttg.memdesc<64x64xbf16, #shared_nc, #smem_nc, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked_nc> -> <64x64xbf16, #shared_nc, #smem_nc, mutable>
    // CHECK: %[[REQ4:.*]] = tlx.require_layout %[[BUF]] {{.*}} -> !ttg.memdesc<64x64xbf16, #[[$PADDED_NC]], #smem, mutable>
    // CHECK-NEXT: ttg.local_load %[[REQ4]]
    %a = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared_nc, #smem_nc, mutable> -> tensor<64x64xbf16, #blocked_nc>
    %a_dot = tlx.require_layout %a : tensor<64x64xbf16, #blocked_nc> -> tensor<64x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 1, parent = #mma_nc, kWidth = 4}>>>
    %dot4 = tt.dot %lhs4, %a_dot, %acc4 : tensor<256x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 0, parent = #mma_nc, kWidth = 4}>>> * tensor<64x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 1, parent = #mma_nc, kWidth = 4}>>> -> tensor<256x64xf32, #tlx.no_verify_layout<#mma_nc>>
    // CHECK: %[[REQ2:.*]] = tlx.require_layout %[[BUF]] {{.*}} -> !ttg.memdesc<64x64xbf16, #[[$SWIZZLED_NC]], #smem, mutable>
    // CHECK-NEXT: ttg.local_load %[[REQ2]]
    %b = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #shared_nc, #smem_nc, mutable> -> tensor<64x64xbf16, #blocked_nc>
    %b_dot = tlx.require_layout %b : tensor<64x64xbf16, #blocked_nc> -> tensor<64x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 1, parent = #mma_nc, kWidth = 2}>>>
    %dot2 = tt.dot %lhs2, %b_dot, %acc2 : tensor<256x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 0, parent = #mma_nc, kWidth = 2}>>> * tensor<64x64xbf16, #tlx.no_verify_layout<#ttg.dot_op<{opIdx = 1, parent = #mma_nc, kWidth = 2}>>> -> tensor<256x64xf32, #tlx.no_verify_layout<#mma_nc>>
    tt.return %dot2 : tensor<256x64xf32, #tlx.no_verify_layout<#mma_nc>>
  }
}

// -----
// Test 2: local_load feeds scf.for iter_args that eventually reach a dot.
// InsertRequireLayout keeps the loop-carried values in their original type and
// materializes tensor constraints at the dot use.

#blocked_1 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_1 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
#shared_1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
// CHECK-DAG: #{{.*}} = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#smem_1 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @local_load_through_iter_arg
  tt.func public @local_load_through_iter_arg(%arg0: !tt.ptr<f16>) -> tensor<64x64xf32, #mma_1> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma_1>
    %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16, #shared_1, #smem_1, mutable>
    %buf_a0 = ttg.memdesc_index %alloc_a[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared_1, #smem_1, mutable> -> !ttg.memdesc<64x32xf16, #shared_1, #smem_1, mutable>
    // CHECK: %[[REQ_A_MEM:.*]] = tlx.require_layout %{{.*}} {{.*}} -> !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[A_INIT:.*]] = ttg.local_load %[[REQ_A_MEM]] : !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable> -> tensor<64x32xf16, #{{.*}}>
    %a_init = ttg.local_load %buf_a0 : !ttg.memdesc<64x32xf16, #shared_1, #smem_1, mutable> -> tensor<64x32xf16, #blocked_1>
    %alloc_b = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared_1, #smem_1, mutable>
    %buf_b0 = ttg.memdesc_index %alloc_b[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared_1, #smem_1, mutable> -> !ttg.memdesc<32x64xf16, #shared_1, #smem_1, mutable>
    // CHECK: %[[REQ_B_MEM:.*]] = tlx.require_layout %{{.*}} {{.*}} -> !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[B_INIT:.*]] = ttg.local_load %[[REQ_B_MEM]] : !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable> -> tensor<32x64xf16, #{{.*}}>
    %b_init = ttg.local_load %buf_b0 : !ttg.memdesc<32x64xf16, #shared_1, #smem_1, mutable> -> tensor<32x64xf16, #blocked_1>
    // CHECK: scf.for {{.*}} iter_args({{.*}} = {{.*}}, %[[A_ARG:.*]] = %[[A_INIT]], %[[B_ARG:.*]] = %[[B_INIT]])
    %result:3 = scf.for %i = %c0_i32 to %c4_i32 step %c1_i32
        iter_args(%acc = %cst, %a_reg = %a_init, %b_reg = %b_init)
        -> (tensor<64x64xf32, #mma_1>, tensor<64x32xf16, #blocked_1>, tensor<32x64xf16, #blocked_1>) : i32 {
      // CHECK: %[[A_REQ:.*]] = tlx.require_layout %[[A_ARG]] : tensor<64x32xf16, #{{.*}}> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
      %a_dot = ttg.convert_layout %a_reg : tensor<64x32xf16, #blocked_1> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_1, kWidth = 4}>>
      // CHECK: %[[B_REQ:.*]] = tlx.require_layout %[[B_ARG]] : tensor<32x64xf16, #{{.*}}> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
      %b_dot = ttg.convert_layout %b_reg : tensor<32x64xf16, #blocked_1> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_1, kWidth = 4}>>
      // CHECK: tt.dot %[[A_REQ]], %[[B_REQ]]
      %dot = tt.dot %a_dot, %b_dot, %acc : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_1, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_1, kWidth = 4}>> -> tensor<64x64xf32, #mma_1>
      %buf_a1 = ttg.memdesc_index %alloc_a[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared_1, #smem_1, mutable> -> !ttg.memdesc<64x32xf16, #shared_1, #smem_1, mutable>
      // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable>
      // CHECK-NEXT: ttg.local_load {{.*}} -> tensor<64x32xf16, #{{.*}}>
      %a_next = ttg.local_load %buf_a1 : !ttg.memdesc<64x32xf16, #shared_1, #smem_1, mutable> -> tensor<64x32xf16, #blocked_1>
      %buf_b1 = ttg.memdesc_index %alloc_b[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared_1, #smem_1, mutable> -> !ttg.memdesc<32x64xf16, #shared_1, #smem_1, mutable>
      // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable>
      // CHECK-NEXT: ttg.local_load {{.*}} -> tensor<32x64xf16, #{{.*}}>
      %b_next = ttg.local_load %buf_b1 : !ttg.memdesc<32x64xf16, #shared_1, #smem_1, mutable> -> tensor<32x64xf16, #blocked_1>
      scf.yield %dot, %a_next, %b_next : tensor<64x64xf32, #mma_1>, tensor<64x32xf16, #blocked_1>, tensor<32x64xf16, #blocked_1>
    }
    tt.return %result#0 : tensor<64x64xf32, #mma_1>
  }
}

// -----
// Test 3: user-specified order=[0,1] on the source memdesc is preserved.
// The pass should still synthesize explicit tensor constraints at the dot use.

#blocked_2 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_2 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
#shared_k_contig = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#shared_default = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
// CHECK-DAG: #{{.*}} = #ttg.swizzled_shared<{vec = 8, perPhase = 2, maxPhase = 8, order = [1, 0]}>
// CHECK-DAG: #{{.*}} = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 16, order = [0, 1]}>
#smem_2 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @user_specified_order_preserved_insert
  tt.func public @user_specified_order_preserved_insert(%arg0: !tt.ptr<f16>) -> tensor<128x128xf32, #mma_2> {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma_2>
    %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #shared_default, #smem_2, mutable>
    %alloc_b = ttg.local_alloc : () -> !ttg.memdesc<1x64x128xf16, #shared_k_contig, #smem_2, mutable>
    %buf_a = ttg.memdesc_index %alloc_a[%c0_i32] : !ttg.memdesc<1x128x64xf16, #shared_default, #smem_2, mutable> -> !ttg.memdesc<128x64xf16, #shared_default, #smem_2, mutable>
    %buf_b = ttg.memdesc_index %alloc_b[%c0_i32] : !ttg.memdesc<1x64x128xf16, #shared_k_contig, #smem_2, mutable> -> !ttg.memdesc<64x128xf16, #shared_k_contig, #smem_2, mutable>
    // CHECK: %[[A_REQ_MEM:.*]] = tlx.require_layout %{{.*}} {{.*}} -> !ttg.memdesc<128x64xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[A_LOAD:.*]] = ttg.local_load %[[A_REQ_MEM]] : !ttg.memdesc<128x64xf16, #{{.*}}, #smem, mutable> -> tensor<128x64xf16, #{{.*}}>
    %a = ttg.local_load %buf_a : !ttg.memdesc<128x64xf16, #shared_default, #smem_2, mutable> -> tensor<128x64xf16, #blocked_2>
    // CHECK: %[[B_REQ_MEM:.*]] = tlx.require_layout %{{.*}} {{.*}} -> !ttg.memdesc<64x128xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[B_LOAD:.*]] = ttg.local_load %[[B_REQ_MEM]] : !ttg.memdesc<64x128xf16, #{{.*}}, #smem, mutable> -> tensor<64x128xf16, #{{.*}}>
    %b = ttg.local_load %buf_b : !ttg.memdesc<64x128xf16, #shared_k_contig, #smem_2, mutable> -> tensor<64x128xf16, #blocked_2>
    // CHECK: tlx.require_layout %[[A_LOAD]] : tensor<128x64xf16, #{{.*}}> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    %a_dot = ttg.convert_layout %a : tensor<128x64xf16, #blocked_2> -> tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_2, kWidth = 8}>>
    // CHECK: tlx.require_layout %[[B_LOAD]] : tensor<64x128xf16, #{{.*}}> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
    %b_dot = ttg.convert_layout %b : tensor<64x128xf16, #blocked_2> -> tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_2, kWidth = 8}>>
    %dot = tt.dot %a_dot, %b_dot, %cst : tensor<128x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_2, kWidth = 8}>> * tensor<64x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_2, kWidth = 8}>> -> tensor<128x128xf32, #mma_2>
    tt.return %dot : tensor<128x128xf32, #mma_2>
  }
}

// -----
// Test 4: local_load inside scf.if branches.
// InsertRequireLayout should leave the scf.if result types alone and rewrite
// the downstream dot-path conversions into explicit tensor TLX constraints.

#blocked_3 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_3 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
#shared_3 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
// CHECK-DAG: #{{.*}} = #ttg.swizzled_shared<{vec = 4, perPhase = 2, maxPhase = 8, order = [1, 0]}>
#smem_3 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @local_load_through_scf_if
  tt.func public @local_load_through_scf_if(%arg0: !tt.ptr<f16>, %cond: i1) -> tensor<64x64xf32, #mma_3> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma_3>
    %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<2x64x32xf16, #shared_3, #smem_3, mutable>
    %alloc_b = ttg.local_alloc : () -> !ttg.memdesc<2x32x64xf16, #shared_3, #smem_3, mutable>
    %buf_a0 = ttg.memdesc_index %alloc_a[%c0_i32] : !ttg.memdesc<2x64x32xf16, #shared_3, #smem_3, mutable> -> !ttg.memdesc<64x32xf16, #shared_3, #smem_3, mutable>
    %buf_b0 = ttg.memdesc_index %alloc_b[%c0_i32] : !ttg.memdesc<2x32x64xf16, #shared_3, #smem_3, mutable> -> !ttg.memdesc<32x64xf16, #shared_3, #smem_3, mutable>
    %buf_a1 = ttg.memdesc_index %alloc_a[%c1_i32] : !ttg.memdesc<2x64x32xf16, #shared_3, #smem_3, mutable> -> !ttg.memdesc<64x32xf16, #shared_3, #smem_3, mutable>
    %buf_b1 = ttg.memdesc_index %alloc_b[%c1_i32] : !ttg.memdesc<2x32x64xf16, #shared_3, #smem_3, mutable> -> !ttg.memdesc<32x64xf16, #shared_3, #smem_3, mutable>
    // CHECK: scf.if {{.*}} -> (tensor<64x32xf16, #{{.*}}>, tensor<32x64xf16, #{{.*}}>)
    %if_result:2 = scf.if %cond -> (tensor<64x32xf16, #blocked_3>, tensor<32x64xf16, #blocked_3>) {
      // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable>
      // CHECK-NEXT: ttg.local_load {{.*}} -> tensor<64x32xf16, #{{.*}}>
      %a = ttg.local_load %buf_a0 : !ttg.memdesc<64x32xf16, #shared_3, #smem_3, mutable> -> tensor<64x32xf16, #blocked_3>
      // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable>
      // CHECK-NEXT: ttg.local_load {{.*}} -> tensor<32x64xf16, #{{.*}}>
      %b = ttg.local_load %buf_b0 : !ttg.memdesc<32x64xf16, #shared_3, #smem_3, mutable> -> tensor<32x64xf16, #blocked_3>
      scf.yield %a, %b : tensor<64x32xf16, #blocked_3>, tensor<32x64xf16, #blocked_3>
    } else {
      // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable>
      // CHECK-NEXT: ttg.local_load {{.*}} -> tensor<64x32xf16, #{{.*}}>
      %a = ttg.local_load %buf_a1 : !ttg.memdesc<64x32xf16, #shared_3, #smem_3, mutable> -> tensor<64x32xf16, #blocked_3>
      // CHECK: tlx.require_layout {{.*}} -> !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable>
      // CHECK-NEXT: ttg.local_load {{.*}} -> tensor<32x64xf16, #{{.*}}>
      %b = ttg.local_load %buf_b1 : !ttg.memdesc<32x64xf16, #shared_3, #smem_3, mutable> -> tensor<32x64xf16, #blocked_3>
      scf.yield %a, %b : tensor<64x32xf16, #blocked_3>, tensor<32x64xf16, #blocked_3>
    }
    // CHECK: %[[IF_A_REQ:.*]] = tlx.require_layout %{{.*}}#0 : tensor<64x32xf16, #{{.*}}> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %a_dot = ttg.convert_layout %if_result#0 : tensor<64x32xf16, #blocked_3> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_3, kWidth = 4}>>
    // CHECK: %[[IF_B_REQ:.*]] = tlx.require_layout %{{.*}}#1 : tensor<32x64xf16, #{{.*}}> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %b_dot = ttg.convert_layout %if_result#1 : tensor<32x64xf16, #blocked_3> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_3, kWidth = 4}>>
    // CHECK: tt.dot %[[IF_A_REQ]], %[[IF_B_REQ]], %{{.*}}
    %dot = tt.dot %a_dot, %b_dot, %cst : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_3, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_3, kWidth = 4}>> -> tensor<64x64xf32, #mma_3>
    tt.return %dot : tensor<64x64xf32, #mma_3>
  }
}

// -----
// Test 5: one local_load feeds both a dot path and a sibling convert_layout
// path into a non-dot user. Mixed-use should block memdesc-side rewriting for
// A, but explicit tensor constraints can still model the dot uses.

#blocked_4 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#blocked_4_alt = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [0, 1]}>
#mma_4 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
#shared_4 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_4 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @mixed_use_local_load_stays_blocked
  tt.func public @mixed_use_local_load_stays_blocked(%arg0: !tt.ptr<f16>) -> tensor<64x64xf32, #mma_4> {
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #blocked_4>
    %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared_4, #smem_4, mutable>
    %alloc_b = ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16, #shared_4, #smem_4, mutable>
    %alloc_sink = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared_4, #smem_4, mutable>
    // CHECK: %[[DESC_A:.*]] = ttg.memdesc_index
    %buf_a = ttg.memdesc_index %alloc_a[%c0_i32] : !ttg.memdesc<1x64x32xf16, #shared_4, #smem_4, mutable> -> !ttg.memdesc<64x32xf16, #shared_4, #smem_4, mutable>
    // CHECK: %[[DESC_B:.*]] = ttg.memdesc_index
    %buf_b = ttg.memdesc_index %alloc_b[%c0_i32] : !ttg.memdesc<1x32x64xf16, #shared_4, #smem_4, mutable> -> !ttg.memdesc<32x64xf16, #shared_4, #smem_4, mutable>
    %buf_sink = ttg.memdesc_index %alloc_sink[%c0_i32] : !ttg.memdesc<1x64x32xf16, #shared_4, #smem_4, mutable> -> !ttg.memdesc<64x32xf16, #shared_4, #smem_4, mutable>
    // CHECK: %[[A_LOAD:.*]] = ttg.local_load %[[DESC_A]] : !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable> -> tensor<64x32xf16, #{{.*}}>
    %a = ttg.local_load %buf_a : !ttg.memdesc<64x32xf16, #shared_4, #smem_4, mutable> -> tensor<64x32xf16, #blocked_4>
    // CHECK: %[[A_ALT:.*]] = ttg.convert_layout %[[A_LOAD]] : tensor<64x32xf16, #{{.*}}> -> tensor<64x32xf16, #{{.*}}>
    %a_alt = ttg.convert_layout %a : tensor<64x32xf16, #blocked_4> -> tensor<64x32xf16, #blocked_4_alt>
    // CHECK: ttg.local_store %[[A_ALT]],
    ttg.local_store %a_alt, %buf_sink : tensor<64x32xf16, #blocked_4_alt> -> !ttg.memdesc<64x32xf16, #shared_4, #smem_4, mutable>
    // CHECK: %[[REQ_B_MEM:.*]] = tlx.require_layout %[[DESC_B]] {{.*}} -> !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable>
    // CHECK-NEXT: %[[B_LOAD:.*]] = ttg.local_load %[[REQ_B_MEM]] : !ttg.memdesc<32x64xf16, #{{.*}}, #smem, mutable> -> tensor<32x64xf16, #{{.*}}>
    %b = ttg.local_load %buf_b : !ttg.memdesc<32x64xf16, #shared_4, #smem_4, mutable> -> tensor<32x64xf16, #blocked_4>
    %acc = ttg.convert_layout %cst : tensor<64x64xf32, #blocked_4> -> tensor<64x64xf32, #mma_4>
    // CHECK: %[[A_REQ:.*]] = tlx.require_layout %[[A_LOAD]] : tensor<64x32xf16, #{{.*}}> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %a_dot = ttg.convert_layout %a : tensor<64x32xf16, #blocked_4> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_4, kWidth = 4}>>
    // CHECK: %[[B_REQ:.*]] = tlx.require_layout %[[B_LOAD]] : tensor<32x64xf16, #{{.*}}> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    %b_dot = ttg.convert_layout %b : tensor<32x64xf16, #blocked_4> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_4, kWidth = 4}>>
    // CHECK: tt.dot %[[A_REQ]], %[[B_REQ]], %{{.*}}
    %dot = tt.dot %a_dot, %b_dot, %acc, inputPrecision = tf32 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_4, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_4, kWidth = 4}>> -> tensor<64x64xf32, #mma_4>
    tt.return %dot : tensor<64x64xf32, #mma_4>
  }
}

// -----
// Test 6: one local_load feeds two dot paths that demand different dot operand
// encodings. Conflicting dot requirements should block memdesc-side rewriting,
// while still materializing explicit tensor constraints for both dot uses.

#blocked_5 = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_5 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [32, 32, 8], isTransposed = true}>
#mma_5_alt = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 4], instrShape = [32, 32, 8], isTransposed = true}>
#shared_5 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_5 = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @conflicting_dot_operands_stay_explicit
  tt.func public @conflicting_dot_operands_stay_explicit() -> tensor<64x64xf32, #mma_5> {
    %c0_i32 = arith.constant 0 : i32
    %acc0 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma_5>
    %acc1 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma_5_alt>
    %alloc_a = ttg.local_alloc : () -> !ttg.memdesc<1x64x32xf16, #shared_5, #smem_5, mutable>
    %alloc_b0 = ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16, #shared_5, #smem_5, mutable>
    %alloc_b1 = ttg.local_alloc : () -> !ttg.memdesc<1x32x64xf16, #shared_5, #smem_5, mutable>
    // CHECK: %[[DESC_A:.*]] = ttg.memdesc_index
    %buf_a = ttg.memdesc_index %alloc_a[%c0_i32] : !ttg.memdesc<1x64x32xf16, #shared_5, #smem_5, mutable> -> !ttg.memdesc<64x32xf16, #shared_5, #smem_5, mutable>
    %buf_b0 = ttg.memdesc_index %alloc_b0[%c0_i32] : !ttg.memdesc<1x32x64xf16, #shared_5, #smem_5, mutable> -> !ttg.memdesc<32x64xf16, #shared_5, #smem_5, mutable>
    %buf_b1 = ttg.memdesc_index %alloc_b1[%c0_i32] : !ttg.memdesc<1x32x64xf16, #shared_5, #smem_5, mutable> -> !ttg.memdesc<32x64xf16, #shared_5, #smem_5, mutable>
    // CHECK: %[[A_LOAD:.*]] = ttg.local_load %[[DESC_A]] : !ttg.memdesc<64x32xf16, #{{.*}}, #smem, mutable> -> tensor<64x32xf16, #{{.*}}>
    %a = ttg.local_load %buf_a : !ttg.memdesc<64x32xf16, #shared_5, #smem_5, mutable> -> tensor<64x32xf16, #blocked_5>
    %b0 = ttg.local_load %buf_b0 : !ttg.memdesc<32x64xf16, #shared_5, #smem_5, mutable> -> tensor<32x64xf16, #blocked_5>
    %b1 = ttg.local_load %buf_b1 : !ttg.memdesc<32x64xf16, #shared_5, #smem_5, mutable> -> tensor<32x64xf16, #blocked_5>
    // CHECK: %[[A_REQ0:.*]] = tlx.require_layout %[[A_LOAD]] : tensor<64x32xf16, #{{.*}}> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>
    %a_dot0 = ttg.convert_layout %a : tensor<64x32xf16, #blocked_5> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_5, kWidth = 4}>>
    %b_dot0 = ttg.convert_layout %b0 : tensor<32x64xf16, #blocked_5> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_5, kWidth = 4}>>
    // CHECK: %[[A_REQ1:.*]] = tlx.require_layout %[[A_LOAD]] : tensor<64x32xf16, #{{.*}}> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 4}>>
    %a_dot1 = ttg.convert_layout %a : tensor<64x32xf16, #blocked_5> -> tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_5_alt, kWidth = 4}>>
    %b_dot1 = ttg.convert_layout %b1 : tensor<32x64xf16, #blocked_5> -> tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_5_alt, kWidth = 4}>>
    // CHECK: tt.dot %[[A_REQ0]], %{{.*}}, %{{.*}}
    %dot0 = tt.dot %a_dot0, %b_dot0, %acc0 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_5, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_5, kWidth = 4}>> -> tensor<64x64xf32, #mma_5>
    // CHECK: tt.dot %[[A_REQ1]], %{{.*}}, %{{.*}}
    %dot1 = tt.dot %a_dot1, %b_dot1, %acc1 : tensor<64x32xf16, #ttg.dot_op<{opIdx = 0, parent = #mma_5_alt, kWidth = 4}>> * tensor<32x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma_5_alt, kWidth = 4}>> -> tensor<64x64xf32, #mma_5_alt>
    tt.return %dot0 : tensor<64x64xf32, #mma_5>
  }
}

// -----
// A user-pinned shared alloc -- #tlx.user_layout wrapping a padded_shared -- is
// a hard constraint: the author picked the exact LDS layout (e.g. to kill bank
// conflicts), so InsertRequireLayout must NOT synthesize a memdesc-side
// require_layout that overrides it, and must not crash querying getOrder on the
// pinned wrapper (before this change getOrder on the #tlx.user_layout wrapper hit
// report_fatal_error; it now unwraps PinnedEncodingTrait to the concrete layout).
// Contrast with @async_copy_local_load_dot_uses_padded above, where the same
// async producer *does* get a synthesized padded require_layout.

#blocked_p = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_p = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
#padded_p = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#user_p = #tlx.user_layout<#padded_p>
#smem_p = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @user_pinned_alloc_not_overridden
  // The pinned padded_shared reaches the local_load untouched -- no memdesc-side
  // require_layout is inserted between the alloc and the load.
  // CHECK-NOT: tlx.require_layout %{{.*}} -> !ttg.memdesc
  tt.func public @user_pinned_alloc_not_overridden(
      %ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked_p>,
      %lhs: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma_p, kWidth = 4}>>,
      %acc: tensor<256x64xf32, #mma_p>) -> tensor<256x64xf32, #mma_p> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #user_p, #smem_p, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #user_p, #smem_p, mutable> -> !ttg.memdesc<64x64xbf16, #user_p, #smem_p, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked_p> -> <64x64xbf16, #user_p, #smem_p, mutable>
    %rhs = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #user_p, #smem_p, mutable> -> tensor<64x64xbf16, #blocked_p>
    %rhs_dot = ttg.convert_layout %rhs : tensor<64x64xbf16, #blocked_p> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma_p, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs_dot, %acc : tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma_p, kWidth = 4}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma_p, kWidth = 4}>> -> tensor<256x64xf32, #mma_p>
    tt.return %dot : tensor<256x64xf32, #mma_p>
  }
}

// -----
// The headline capability: pin a *swizzled* padded_shared given as an explicit
// {offset = ..., block = ...} linear component (row/col-permuted bases), NOT the
// identity {order, shape} form above. This is the form `with_bases` emits, and
// mirrors the Gluon a16w16 LDS layout (cf. the inter_wave/a16w16 kernel's
// `a_shared`) that drops CDNA4 LDS bank conflicts to zero. Like the identity
// case it must survive InsertRequireLayout untouched -- no synthesized memdesc
// require_layout -- with getOrder unwrapping the pinned wrapper rather than
// faulting on the {offset, block} form.

#blocked_sw = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma_sw = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
#padded_sw = #ttg.padded_shared<[64:+4] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [16, 0], [32, 0], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}>
#user_sw = #tlx.user_layout<#padded_sw>
#smem_sw = #ttg.shared_memory
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @user_pinned_swizzled_alloc_not_overridden
  // The pinned swizzled padded_shared reaches the local_load untouched.
  // CHECK-NOT: tlx.require_layout %{{.*}} -> !ttg.memdesc
  tt.func public @user_pinned_swizzled_alloc_not_overridden(
      %ptrs: tensor<64x64x!tt.ptr<bf16>, #blocked_sw>,
      %lhs: tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma_sw, kWidth = 4}>>,
      %acc: tensor<256x64xf32, #mma_sw>) -> tensor<256x64xf32, #mma_sw> {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<1x64x64xbf16, #user_sw, #smem_sw, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<1x64x64xbf16, #user_sw, #smem_sw, mutable> -> !ttg.memdesc<64x64xbf16, #user_sw, #smem_sw, mutable>
    %tok = ttg.async_copy_global_to_local %ptrs, %buf {contiguity = 8 : i32} : tensor<64x64x!tt.ptr<bf16>, #blocked_sw> -> <64x64xbf16, #user_sw, #smem_sw, mutable>
    %rhs = ttg.local_load %buf : !ttg.memdesc<64x64xbf16, #user_sw, #smem_sw, mutable> -> tensor<64x64xbf16, #blocked_sw>
    %rhs_dot = ttg.convert_layout %rhs : tensor<64x64xbf16, #blocked_sw> -> tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma_sw, kWidth = 4}>>
    %dot = tt.dot %lhs, %rhs_dot, %acc : tensor<256x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma_sw, kWidth = 4}>> * tensor<64x64xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma_sw, kWidth = 4}>> -> tensor<256x64xf32, #mma_sw>
    tt.return %dot : tensor<256x64xf32, #mma_sw>
  }
}

// -----
// A trusted contiguity hint may supply mask-alignment information that
// AxisInfo cannot prove. The dynamic mask is conservatively scalar, but the
// contiguity=2 contract lets InsertRequireLayout select a legal 32-bit bf16
// direct-to-LDS layout and pins offsets and mask together.

#blocked_hint = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [2, 1], order = [1, 0]}>
#padded_hint = #ttg.padded_shared<[512:+16] {order = [1, 0], shape = [32, 16]}>
#user_hint = #tlx.user_layout<#padded_hint>
#smem_hint = #ttg.shared_memory
// CHECK-DAG: #[[$HINT_LINEAR:.*]] = #ttg.linear<{register = {{\[\[}}0, 1], [16, 0]],
// CHECK-DAG: #[[$PINNED_HINT_OFFSET:.*]] = #tlx.user_layout<#[[$HINT_LINEAR]]>
module attributes {tlx.has_explicit_local_mem_access = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @buffer_load_to_pinned_alloc_honors_trusted_contiguity
  tt.func public @buffer_load_to_pinned_alloc_honors_trusted_contiguity(
      %ptr: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
      %offsets: tensor<32x16xi32, #blocked_hint> {tt.contiguity = dense<[1, 16]> : tensor<2xi32>, tt.divisibility = dense<[1, 16]> : tensor<2xi32>},
      %mask: tensor<32x16xi1, #blocked_hint> {tt.contiguity = dense<[1, 1]> : tensor<2xi32>, tt.divisibility = dense<[1, 1]> : tensor<2xi32>, tt.constancy = dense<[1, 1]> : tensor<2xi32>}) {
    %c0_i32 = arith.constant 0 : i32
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x32x16xbf16, #user_hint, #smem_hint, mutable>
    %buf = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<2x32x16xbf16, #user_hint, #smem_hint, mutable> -> !ttg.memdesc<32x16xbf16, #user_hint, #smem_hint, mutable>
    // CHECK: %[[PINNED_HINT_OFFSETS:.*]] = tlx.require_layout %{{.*}} : tensor<32x16xi32, #{{.*}}> -> tensor<32x16xi32, #[[$PINNED_HINT_OFFSET]]>
    // CHECK: %[[PINNED_HINT_MASK:.*]] = tlx.require_layout %{{.*}} : tensor<32x16xi1, #{{.*}}> -> tensor<32x16xi1, #[[$PINNED_HINT_OFFSET]]>
    // CHECK: amdg.buffer_load_to_local %{{.*}}{{\[}}%[[PINNED_HINT_OFFSETS]]{{\]}} mask = %[[PINNED_HINT_MASK]] into %{{.*}} {contiguity = 2 : i32}
    %tok = amdg.buffer_load_to_local %ptr[%offsets] mask = %mask into %buf {contiguity = 2 : i32} : !tt.ptr<bf16>[tensor<32x16xi32, #blocked_hint>] -> <32x16xbf16, #user_hint, #smem_hint, mutable>
    tt.return
  }
}
