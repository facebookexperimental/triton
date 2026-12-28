// RUN: triton-opt -split-input-file --tlx-propagate-layout %s | FileCheck %s

// A pinned, rank-preserving bf16 -> u32 local_reinterpret is an independent
// view of the same bytes. The static local_slice in the first case is what
// the frontend emits for a pinned buffer: materializeConcreteMemDesc inserts
// tlx.require_layout with the concrete u32 encoding, and that requirement is
// the only seed the dataflow analysis sees. It must not retag the bf16
// allocation with a 32-bit NVMMA encoding.

#bf16_bw = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#u32_bw = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#user_bw = #tlx.user_layout<#u32_bw>
#blocked_bw = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#smem_bw = #ttg.shared_memory

// CHECK-DAG: #[[$BF16_BW:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$U32_BW:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @pinned_u32_requirement_does_not_retag_bf16
  tt.func public @pinned_u32_requirement_does_not_retag_bf16() -> tensor<16x64xi32, #blocked_bw> {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: %[[ALLOC_BW:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x128x128xbf16, #[[$BF16_BW]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x128xbf16, #bf16_bw, #smem_bw, mutable>
    // CHECK: %[[SLOT_BW:.*]] = ttg.memdesc_index %[[ALLOC_BW]][%c0_i32] : !ttg.memdesc<2x128x128xbf16, #[[$BF16_BW]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$BF16_BW]], #smem, mutable>
    %slot = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<2x128x128xbf16, #bf16_bw, #smem_bw, mutable> -> !ttg.memdesc<128x128xbf16, #bf16_bw, #smem_bw, mutable>
    // CHECK: %[[U32_VIEW_BW:.*]] = ttg.memdesc_reinterpret %[[SLOT_BW]] : !ttg.memdesc<128x128xbf16, #[[$BF16_BW]], #smem, mutable> -> !ttg.memdesc<128x64xi32, #[[$U32_BW]], #smem, mutable>
    %u32 = ttg.memdesc_reinterpret %slot : !ttg.memdesc<128x128xbf16, #bf16_bw, #smem_bw, mutable> -> !ttg.memdesc<128x64xi32, #user_bw, #smem_bw, mutable>
    %concrete = tlx.require_layout %u32 : !ttg.memdesc<128x64xi32, #user_bw, #smem_bw, mutable> -> !ttg.memdesc<128x64xi32, #u32_bw, #smem_bw, mutable>
    // CHECK: %[[SLICE_BW:.*]] = ttg.memdesc_subslice {{.*}} -> !ttg.memdesc<16x64xi32, #[[$U32_BW]], #smem, mutable, 128x64>
    %slice = ttg.memdesc_subslice %concrete[0, 0] : !ttg.memdesc<128x64xi32, #u32_bw, #smem_bw, mutable> -> !ttg.memdesc<16x64xi32, #u32_bw, #smem_bw, mutable, 128x64>
    // CHECK: ttg.local_load %[[SLICE_BW]] : !ttg.memdesc<16x64xi32, #[[$U32_BW]], #smem, mutable, 128x64> -> tensor<16x64xi32, #blocked>
    %val = ttg.local_load %slice : !ttg.memdesc<16x64xi32, #u32_bw, #smem_bw, mutable, 128x64> -> tensor<16x64xi32, #blocked_bw>
    tt.return %val : tensor<16x64xi32, #blocked_bw>
  }
}

// -----

// The same boundary in the forward direction. An MMA-style requirement
// retags the bf16 allocation from unswizzled to 128B-swizzled; the
// transposed u32 view, whose pin memdesc_trans drops, must keep the 32-bit
// transposed encoding instead of inheriting the bf16 one.

#bf16_0_fw = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#bf16_fw = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#u32_fw = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#u32_t_fw = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 32}>
#user_fw = #tlx.user_layout<#u32_fw>
#blocked_fw = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#smem_fw = #ttg.shared_memory

// CHECK-DAG: #[[$BF16_FW:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$U32_FW:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
// CHECK-DAG: #[[$U32_T_FW:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 32}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @bf16_requirement_does_not_retag_pinned_u32_trans
  tt.func public @bf16_requirement_does_not_retag_pinned_u32_trans() -> (tensor<128x128xbf16, #blocked_fw>, tensor<64x128xi32, #blocked_fw>) {
    %c0_i32 = arith.constant 0 : i32
    // CHECK: %[[ALLOC_FW:.*]] = ttg.local_alloc : () -> !ttg.memdesc<2x128x128xbf16, #[[$BF16_FW]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<2x128x128xbf16, #bf16_0_fw, #smem_fw, mutable>
    // CHECK: %[[SLOT_FW:.*]] = ttg.memdesc_index %[[ALLOC_FW]][%c0_i32] : !ttg.memdesc<2x128x128xbf16, #[[$BF16_FW]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$BF16_FW]], #smem, mutable>
    %slot = ttg.memdesc_index %alloc[%c0_i32] : !ttg.memdesc<2x128x128xbf16, #bf16_0_fw, #smem_fw, mutable> -> !ttg.memdesc<128x128xbf16, #bf16_0_fw, #smem_fw, mutable>
    // CHECK: %[[U32_VIEW_FW:.*]] = ttg.memdesc_reinterpret %[[SLOT_FW]] : !ttg.memdesc<128x128xbf16, #[[$BF16_FW]], #smem, mutable> -> !ttg.memdesc<128x64xi32, #[[$U32_FW]], #smem, mutable>
    %u32 = ttg.memdesc_reinterpret %slot : !ttg.memdesc<128x128xbf16, #bf16_0_fw, #smem_fw, mutable> -> !ttg.memdesc<128x64xi32, #user_fw, #smem_fw, mutable>
    // CHECK: %[[TRANS_FW:.*]] = ttg.memdesc_trans %[[U32_VIEW_FW]] {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xi32, #[[$U32_FW]], #smem, mutable> -> !ttg.memdesc<64x128xi32, #[[$U32_T_FW]], #smem, mutable>
    %trans = ttg.memdesc_trans %u32 {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xi32, #user_fw, #smem_fw, mutable> -> !ttg.memdesc<64x128xi32, #u32_t_fw, #smem_fw, mutable>
    %req = tlx.require_layout %slot : !ttg.memdesc<128x128xbf16, #bf16_0_fw, #smem_fw, mutable> -> !ttg.memdesc<128x128xbf16, #bf16_fw, #smem_fw, mutable>
    // CHECK: ttg.local_load %[[SLOT_FW]] : !ttg.memdesc<128x128xbf16, #[[$BF16_FW]], #smem, mutable> -> tensor<128x128xbf16, #blocked>
    %bf16_val = ttg.local_load %req : !ttg.memdesc<128x128xbf16, #bf16_fw, #smem_fw, mutable> -> tensor<128x128xbf16, #blocked_fw>
    // CHECK: ttg.local_load %[[TRANS_FW]] : !ttg.memdesc<64x128xi32, #[[$U32_T_FW]], #smem, mutable> -> tensor<64x128xi32, #blocked>
    %u32_val = ttg.local_load %trans : !ttg.memdesc<64x128xi32, #u32_t_fw, #smem_fw, mutable> -> tensor<64x128xi32, #blocked_fw>
    tt.return %bf16_val, %u32_val : tensor<128x128xbf16, #blocked_fw>, tensor<64x128xi32, #blocked_fw>
  }
}

// -----

// Conflicting requirements on a transposed view widen its lattice to
// unknown. Backward propagation must poison the source the same way rather
// than dereferencing the null encoding, so neither side is retagged and
// the memdesc_trans stays verifier-compatible. The concrete requirement
// on the source is what makes this discriminating: a guard that merely
// skips the unknown transpose would retag the allocation to 128B swizzle
// while leaving the transposed view unswizzled.

#sw0_uk = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#sw0_t_uk = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 16}>
#sw128_uk = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#sw64_t_uk = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 16}>
#sw128_t_uk = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#blocked_uk = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#smem_uk = #ttg.shared_memory

// CHECK-DAG: #[[$SW0_UK:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$SW0_T_UK:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 16}>
// CHECK-DAG: #[[$SW128_UK:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$SW64_T_UK:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 16}>
// CHECK-DAG: #[[$SW128_T_UK:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @unknown_transpose_lattice_poisons_source
  tt.func public @unknown_transpose_lattice_poisons_source() -> (tensor<128x128xbf16, #blocked_uk>, tensor<128x128xbf16, #blocked_uk>, tensor<128x128xbf16, #blocked_uk>) {
    // CHECK: %[[ALLOC_UK:.*]] = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #[[$SW0_UK]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #sw0_uk, #smem_uk, mutable>
    // CHECK: %[[TRANS_UK:.*]] = ttg.memdesc_trans %[[ALLOC_UK]] {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #[[$SW0_UK]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$SW0_T_UK]], #smem, mutable>
    %trans = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #sw0_uk, #smem_uk, mutable> -> !ttg.memdesc<128x128xbf16, #sw0_t_uk, #smem_uk, mutable>
    // CHECK: tlx.require_layout %[[ALLOC_UK]] : !ttg.memdesc<128x128xbf16, #[[$SW0_UK]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$SW128_UK]], #smem, mutable>
    %req_src = tlx.require_layout %alloc : !ttg.memdesc<128x128xbf16, #sw0_uk, #smem_uk, mutable> -> !ttg.memdesc<128x128xbf16, #sw128_uk, #smem_uk, mutable>
    // CHECK: tlx.require_layout %[[TRANS_UK]] : !ttg.memdesc<128x128xbf16, #[[$SW0_T_UK]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$SW64_T_UK]], #smem, mutable>
    %req_64 = tlx.require_layout %trans : !ttg.memdesc<128x128xbf16, #sw0_t_uk, #smem_uk, mutable> -> !ttg.memdesc<128x128xbf16, #sw64_t_uk, #smem_uk, mutable>
    // CHECK: tlx.require_layout %[[TRANS_UK]] : !ttg.memdesc<128x128xbf16, #[[$SW0_T_UK]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$SW128_T_UK]], #smem, mutable>
    %req_128 = tlx.require_layout %trans : !ttg.memdesc<128x128xbf16, #sw0_t_uk, #smem_uk, mutable> -> !ttg.memdesc<128x128xbf16, #sw128_t_uk, #smem_uk, mutable>
    %a = ttg.local_load %req_src : !ttg.memdesc<128x128xbf16, #sw128_uk, #smem_uk, mutable> -> tensor<128x128xbf16, #blocked_uk>
    %b = ttg.local_load %req_64 : !ttg.memdesc<128x128xbf16, #sw64_t_uk, #smem_uk, mutable> -> tensor<128x128xbf16, #blocked_uk>
    %c = ttg.local_load %req_128 : !ttg.memdesc<128x128xbf16, #sw128_t_uk, #smem_uk, mutable> -> tensor<128x128xbf16, #blocked_uk>
    tt.return %a, %b, %c : tensor<128x128xbf16, #blocked_uk>, tensor<128x128xbf16, #blocked_uk>, tensor<128x128xbf16, #blocked_uk>
  }
}

// -----

// Beta also walks every requirement back to its allocation when it reports
// conflicting readers, and that walk has to stop at the same boundary. Here
// the allocation is unknown for the transpose reason above, so counting the
// pinned u32 reader as a requirement on the allocation would report a
// conflict that no bf16 reader asked for.

#sw0_vf = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
#sw0_t_vf = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 16}>
#sw128_vf = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#sw64_t_vf = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = true, elementBitWidth = 16}>
#sw128_t_vf = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#u32_vf = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#user_vf = #tlx.user_layout<#u32_vf>
#blocked_vf = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#smem_vf = #ttg.shared_memory

// CHECK-DAG: #[[$SW0_VF:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$SW0_T_VF:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = true, elementBitWidth = 16}>
// CHECK-DAG: #[[$U32_VF:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @pinned_u32_reader_is_not_an_allocation_requirement
  tt.func public @pinned_u32_reader_is_not_an_allocation_requirement() -> (tensor<128x128xbf16, #blocked_vf>, tensor<128x128xbf16, #blocked_vf>, tensor<128x128xbf16, #blocked_vf>, tensor<128x64xi32, #blocked_vf>) {
    // CHECK: %[[ALLOC_VF:.*]] = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #[[$SW0_VF]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #sw0_vf, #smem_vf, mutable>
    // CHECK: ttg.memdesc_trans %[[ALLOC_VF]] {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #[[$SW0_VF]], #smem, mutable> -> !ttg.memdesc<128x128xbf16, #[[$SW0_T_VF]], #smem, mutable>
    %trans = ttg.memdesc_trans %alloc {order = array<i32: 1, 0>} : !ttg.memdesc<128x128xbf16, #sw0_vf, #smem_vf, mutable> -> !ttg.memdesc<128x128xbf16, #sw0_t_vf, #smem_vf, mutable>
    // CHECK: %[[U32_VIEW_VF:.*]] = ttg.memdesc_reinterpret %[[ALLOC_VF]] : !ttg.memdesc<128x128xbf16, #[[$SW0_VF]], #smem, mutable> -> !ttg.memdesc<128x64xi32, #[[$U32_VF]], #smem, mutable>
    %u32 = ttg.memdesc_reinterpret %alloc : !ttg.memdesc<128x128xbf16, #sw0_vf, #smem_vf, mutable> -> !ttg.memdesc<128x64xi32, #user_vf, #smem_vf, mutable>
    %req_src = tlx.require_layout %alloc : !ttg.memdesc<128x128xbf16, #sw0_vf, #smem_vf, mutable> -> !ttg.memdesc<128x128xbf16, #sw128_vf, #smem_vf, mutable>
    %req_64 = tlx.require_layout %trans : !ttg.memdesc<128x128xbf16, #sw0_t_vf, #smem_vf, mutable> -> !ttg.memdesc<128x128xbf16, #sw64_t_vf, #smem_vf, mutable>
    %req_128 = tlx.require_layout %trans : !ttg.memdesc<128x128xbf16, #sw0_t_vf, #smem_vf, mutable> -> !ttg.memdesc<128x128xbf16, #sw128_t_vf, #smem_vf, mutable>
    // CHECK: tlx.require_layout %[[U32_VIEW_VF]] : !ttg.memdesc<128x64xi32, #[[$U32_VF]], #smem, mutable> -> !ttg.memdesc<128x64xi32, #[[$U32_VF]], #smem, mutable>
    %req_u32 = tlx.require_layout %u32 : !ttg.memdesc<128x64xi32, #user_vf, #smem_vf, mutable> -> !ttg.memdesc<128x64xi32, #u32_vf, #smem_vf, mutable>
    %a = ttg.local_load %req_src : !ttg.memdesc<128x128xbf16, #sw128_vf, #smem_vf, mutable> -> tensor<128x128xbf16, #blocked_vf>
    %b = ttg.local_load %req_64 : !ttg.memdesc<128x128xbf16, #sw64_t_vf, #smem_vf, mutable> -> tensor<128x128xbf16, #blocked_vf>
    %c = ttg.local_load %req_128 : !ttg.memdesc<128x128xbf16, #sw128_t_vf, #smem_vf, mutable> -> tensor<128x128xbf16, #blocked_vf>
    %d = ttg.local_load %req_u32 : !ttg.memdesc<128x64xi32, #u32_vf, #smem_vf, mutable> -> tensor<128x64xi32, #blocked_vf>
    tt.return %a, %b, %c, %d : tensor<128x128xbf16, #blocked_vf>, tensor<128x128xbf16, #blocked_vf>, tensor<128x128xbf16, #blocked_vf>, tensor<128x64xi32, #blocked_vf>
  }
}

// -----

// The boundary stops at user pins. An unpinned bitwidth-changing view still
// propagates, so the swizzled requirement on the i32 view retags the bf16
// allocation it came from. A swizzled_shared encoding bakes in no element
// bitwidth, which is what makes that retag meaningful here.

#plain_up = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#swizz_up = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#blocked_up = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#smem_up = #ttg.shared_memory

// CHECK: #[[$SWIZZ_UP:.*]] = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @unpinned_bitwidth_view_still_propagates
  tt.func public @unpinned_bitwidth_view_still_propagates() -> tensor<128x64xi32, #blocked_up> {
    // CHECK: %[[ALLOC_UP:.*]] = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #[[$SWIZZ_UP]], #smem, mutable>
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x128xbf16, #plain_up, #smem_up, mutable>
    // CHECK: %[[U32_VIEW_UP:.*]] = ttg.memdesc_reinterpret %[[ALLOC_UP]] : !ttg.memdesc<128x128xbf16, #[[$SWIZZ_UP]], #smem, mutable> -> !ttg.memdesc<128x64xi32, #[[$SWIZZ_UP]], #smem, mutable>
    %u32 = ttg.memdesc_reinterpret %alloc : !ttg.memdesc<128x128xbf16, #plain_up, #smem_up, mutable> -> !ttg.memdesc<128x64xi32, #plain_up, #smem_up, mutable>
    %req = tlx.require_layout %u32 : !ttg.memdesc<128x64xi32, #plain_up, #smem_up, mutable> -> !ttg.memdesc<128x64xi32, #swizz_up, #smem_up, mutable>
    // CHECK: ttg.local_load %[[U32_VIEW_UP]] : !ttg.memdesc<128x64xi32, #[[$SWIZZ_UP]], #smem, mutable> -> tensor<128x64xi32, #blocked>
    %val = ttg.local_load %req : !ttg.memdesc<128x64xi32, #swizz_up, #smem_up, mutable> -> tensor<128x64xi32, #blocked_up>
    tt.return %val : tensor<128x64xi32, #blocked_up>
  }
}
