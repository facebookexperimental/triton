// RUN: env TRITON_ALLOW_NPOT=1 triton-opt --split-input-file %s --triton-amdgpu-finalize-scheduled-mfma-operands --verify-diagnostics

// Reject truncated tile vectors before querying native MFMA ownership.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true, tilesPerWarp = [1, 1]}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_short_tiles_per_warp_rank3(
      %a: tensor<2x16x32xbf16, #lhs>, %b: tensor<2x32x16xbf16, #rhs>, %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{MFMA tilesPerWarp must have at least 3 entries}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent" register_class "agpr" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<2x32x16xbf16, #rhs>, tensor<2x16x16xf32, #mma>
          -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true, tilesPerWarp = [1, 1]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_short_tiles_per_warp_rank3(%acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{input 0 MFMA tilesPerWarp must have at least 3 entries}}
    %result = amdg.mfma_commit %acc : tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#bad_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true, tilesPerWarp = [1, 1]}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #bad_mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_short_tiles_per_warp_bf16_dependency_rank3(
      %acc: tensor<2x16x16xf32, #mma>, %b: tensor<2x32x16xbf16, #rhs>) {
    // expected-error @+1 {{input 1 MFMA tilesPerWarp must have at least 3 entries}}
    %result, %preserved = amdg.mfma_commit %acc, %b
        : tensor<2x16x16xf32, #mma>, tensor<2x32x16xbf16, #rhs>
    tt.return
  }
}

// -----

// Reject zero warp counts before querying native MFMA fragment ownership.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [0, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_zero_batch_warps(
      %a: tensor<2x16x32xbf16, #lhs>, %b: tensor<2x32x16xbf16, #rhs>, %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{MFMA warpsPerCTA entries must be positive}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent" register_class "agpr" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<2x32x16xbf16, #rhs>, tensor<2x16x16xf32, #mma>
          -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 0, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_zero_m_warps_rank3(
      %a: tensor<2x16x32xbf16, #lhs>, %b: tensor<2x32x16xbf16, #rhs>, %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{MFMA warpsPerCTA entries must be positive}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent" register_class "agpr" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<2x32x16xbf16, #rhs>, tensor<2x16x16xf32, #mma>
          -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 0], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_zero_n_warps_rank3(
      %a: tensor<2x16x32xbf16, #lhs>, %b: tensor<2x32x16xbf16, #rhs>, %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{MFMA warpsPerCTA entries must be positive}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent" register_class "agpr" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<2x32x16xbf16, #rhs>, tensor<2x16x16xf32, #mma>
          -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [0, 1], instrShape = [16, 16, 16], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_zero_m_warps_rank2(
      %a: tensor<16x32xf16, #lhs>, %b: tensor<32x16xf16, #rhs>, %acc: tensor<16x16xf32, #mma>) {
    // expected-error @+1 {{MFMA warpsPerCTA entries must be positive}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<16x32xf16, #lhs>, tensor<32x16xf16, #rhs>, tensor<16x16xf32, #mma>
          -> tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 0], instrShape = [16, 16, 16], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_zero_n_warps_rank2(
      %a: tensor<16x32xf16, #lhs>, %b: tensor<32x16xf16, #rhs>, %acc: tensor<16x16xf32, #mma>) {
    // expected-error @+1 {{MFMA warpsPerCTA entries must be positive}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<16x32xf16, #lhs>, tensor<32x16xf16, #rhs>, tensor<16x16xf32, #mma>
          -> tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [0, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_zero_batch_warps(%acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{input 0 MFMA warpsPerCTA entries must be positive}}
    %result = amdg.mfma_commit %acc : tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#bad_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [0, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #bad_mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_zero_batch_warps_bf16_dependency(
      %acc: tensor<2x16x16xf32, #mma>, %b: tensor<2x32x16xbf16, #rhs>) {
    // expected-error @+1 {{input 1 MFMA warpsPerCTA entries must be positive}}
    %result, %preserved = amdg.mfma_commit %acc, %b
        : tensor<2x16x16xf32, #mma>, tensor<2x32x16xbf16, #rhs>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#bad_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [0, 1], instrShape = [16, 16, 16], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #bad_mma, kWidth = 4}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_zero_m_warps_f16_dependency(
      %acc: tensor<16x16xf32, #mma>, %a: tensor<16x32xf16, #lhs>) {
    // expected-error @+1 {{input 1 MFMA warpsPerCTA entries must be positive}}
    %result, %preserved = amdg.mfma_commit %acc, %a
        : tensor<16x16xf32, #mma>, tensor<16x32xf16, #lhs>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.cluster-dim-x" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tdm_multicast_missing_member(%a: !tt.tensordesc<64x64xf16>, %dst: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, %mask: i32) {
    // expected-error @+1 {{requires one multicast mask per member}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %a into %dst, %dst multicast %mask {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.cluster-dim-x" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tdm_multicast_outside_cluster(%a: !tt.tensordesc<64x64xf16>, %dst: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>) {
    %mask = arith.constant 16 : i32
    // expected-error @+1 {{multicast mask names a CTA outside the cluster}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %a into %dst, %dst multicast %mask, %mask {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.cluster-dim-x" = 8 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tdm_multicast_too_many_recipients(%a: !tt.tensordesc<64x64xf16>, %dst: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>) {
    %mask = arith.constant 63 : i32
    // expected-error @+1 {{multicast masks support at most 5 recipients}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %a into %dst, %dst multicast %mask, %mask {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1], [0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tdm_distributed_multicast_outside_cluster(%a: !tt.tensordesc<64x64xf16, #shared>, %dst: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>) {
    %mask = arith.constant 16 : i32
    // expected-error @+1 {{multicast mask names a CTA outside the cluster}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %a into %dst, %dst multicast %mask, %mask {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 0], [0, 0], [0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 8 : i32, "ttg.num-warps" = 4 : i32} {
  tt.func @tdm_distributed_multicast_too_many_recipients(%a: !tt.tensordesc<64x64xf16, #shared>, %dst: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>) {
    %mask = arith.constant 63 : i32
    // expected-error @+1 {{multicast masks support at most 5 recipients}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %a into %dst, %dst multicast %mask, %mask {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// A descriptor that describes only one piece of a partitioned allocation
// cannot place the other pieces, so it must carry the partitioned layout.
#piece_layout = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [64, 64]}>
#part_layout = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #piece_layout}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_partitioned_alloc_piece_descriptor(%desc: !tt.tensordesc<128x64xf16, #piece_layout>, %buf: !ttg.memdesc<128x64xf16, #part_layout, #smem, mutable>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<128x64xf16, #piece_layout> -> !ttg.memdesc<128x64xf16, #part_layout, #smem, mutable>
    tt.return
  }
}

// -----

// Matching padding alone does not make a transposed view TDM-compatible.
#desc_layout = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 64]}>
#view_layout = #ttg.padded_shared<[128:+8] {order = [0, 1], shape = [128, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_incompatible_transpose(%desc: !tt.tensordesc<128x64xf16, #desc_layout>, %buf: !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<128x64xf16, #desc_layout> -> !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable>
    tt.return
  }
}

// -----

// Matching padding alone does not make a transposed view TDM-compatible.
#desc_layout = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [128, 64]}>
#view_layout = #ttg.padded_shared<[128:+8] {order = [0, 1], shape = [128, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_fused_incompatible_transpose(%desc: !tt.tensordesc<128x64xf16, #desc_layout>, %buf: !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %buf, %buf {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<128x64xf16, #desc_layout>, !tt.tensordesc<128x64xf16, #desc_layout> -> !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable>, !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable>
    tt.return
  }
}

// -----

// Matching padding alone does not make a transposed view TDM-compatible.
#desc_layout = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [128, 64]}>
#view_layout = #ttg.padded_shared<[64:+8] {order = [0, 1], shape = [128, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_incompatible_transpose(%desc: !tt.tensordesc<128x64xf16, #desc_layout>, %buf: !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_copy_local_to_global %desc from %buf : !ttg.memdesc<128x64xf16, #view_layout, #smem, mutable> -> !tt.tensordesc<128x64xf16, #desc_layout>
    tt.return
  }
}

// -----

// An unpadded inner slice still has the allocation's wider physical row pitch.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_unpadded_incompatible_row_pitch(%desc: !tt.tensordesc<64x64xf16, #shared>, %buf: !ttg.memdesc<64x64xf16, #shared, #smem, mutable, 64x128>) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<64x64xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable, 64x128>
    tt.return
  }
}

// -----

// A pinned layout is still subject to the physical TDM layout constraints.
#tdm_bad_swizzle = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 2, order = [1, 0]}>
#tdm_bad_pinned = #tlx.user_layout<#tdm_bad_swizzle>
#tdm_bad_smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_pinned_layout_still_validated(
      %desc: !tt.tensordesc<32x32xf16>,
      %buf: !ttg.memdesc<32x32xf16, #tdm_bad_pinned, #tdm_bad_smem, mutable>) {
    // expected-error @+1 {{TDM does not support swizzling}}
    %token = amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x32xf16> -> !ttg.memdesc<32x32xf16, #tdm_bad_pinned, #tdm_bad_smem, mutable>
    tt.return
  }
}

// -----

// expected-error @+1 {{WMMA version must be in the [1, 3] range}}
#wmma = #ttg.amd_wmma<{version = 0, isTranspose = false, ctaLayout = {warp = [[0, 1], [1, 0]]}}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
    tt.func public @fn(%arg0: !tt.ptr<i32>) {
        %t = tt.splat %arg0 : !tt.ptr<i32> -> tensor<32x32x!tt.ptr<i32>, #wmma>
        tt.return
    }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [1, 0], [2, 0]], lane = [[0, 4], [0, 8], [0, 16], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_in_thread_transpose_wrong_output_encoding(%arg0: tensor<32x32xf16, #blocked>) {
// expected-error-re @+15 {{Expect output layout to be transposed per thread:{{.*}}- register=1 -> (1, 0){{.*}}register=2 -> (2, 0){{.*}}register=4 -> (0, 1){{.*}}register=8 -> (0, 2)}}
// Full expected layout is following:
// - register=1 -> (1, 0)
//   register=2 -> (2, 0)
//   register=4 -> (0, 1)
//   register=8 -> (0, 2)}}
// - lane=1 -> (0, 4)
//   lane=2 -> (0, 8)
//   lane=4 -> (0, 16)
//   lane=8 -> (4, 0)
//   lane=16 -> (8, 0)
//   lane=32 -> (16, 0)
// - warp is a size 1 dimension
// - block is a size 1 dimension
// where out dims are: [dim0 (size 32), dim1 (size 32)]
    %0 = amdg.in_thread_transpose %arg0 : tensor<32x32xf16, #blocked> -> tensor<32x32xf16, #linear>
    tt.return
  }
}

// -----

#mfma = #ttg.amd_mfma<{version = 2, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = true}>
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [0, 1], [0, 2]], lane = [[0, 4], [0, 8], [0, 16], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_in_thread_transpose_wrong_input_encoding(%arg0: tensor<32x32xf16, #mfma>) {
// expected-error @+1 {{Expect input tensor in Blocked encoding}}
    %0 = amdg.in_thread_transpose %arg0 : tensor<32x32xf16, #mfma> -> tensor<32x32xf16, #linear>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [0, 1], [0, 2]], lane = [[0, 4], [0, 8], [0, 16], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_in_thread_transpose_wrong_shape(%arg0: tensor<64x64xf16, #blocked>) {
// expected-error @+1 {{Expect equal input and output shapes}}
    %0 = amdg.in_thread_transpose %arg0 : tensor<64x64xf16, #blocked> -> tensor<32x32xf16, #linear>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[1, 0], [2, 0], [0, 1], [0, 2]], lane = [[0, 4], [0, 8], [0, 16], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_in_thread_transpose_wrong_dtype(%arg0: tensor<32x32xf16, #blocked>) {
// expected-error @+1 {{Expect input and output tensor to have same dtype}}
    %0 = amdg.in_thread_transpose %arg0 : tensor<32x32xf16, #blocked> -> tensor<32x32xf32, #linear>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4, 4], threadsPerWarp = [1, 8, 8], warpsPerCTA = [1, 1, 1], order = [2, 1, 0]}>
#linear = #ttg.linear<{register = [[0, 1, 0], [0, 2, 0], [0, 0, 1], [0, 0, 2]], lane = [[0, 0, 4], [0, 0, 8], [0, 0, 16], [0, 4, 0], [0, 8, 0], [0, 16, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx942", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @amd_in_thread_transpose_3d_shape(%arg0: tensor<2x32x32xf16, #blocked>) {
// expected-error @+1 {{Expect 2d tensor}}
    %0 = amdg.in_thread_transpose %arg0 : tensor<2x32x32xf16, #blocked> -> tensor<2x32x32xf16, #linear>
    tt.return
  }
}

// -----

#mma32 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
#blocked = #ttg.blocked<{sizePerThread = [4, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @local_load_packed_transposed_wrong_op_idx(%arg0: !ttg.memdesc<16x64xi8, #shared, #smem, mutable>, %arg1: !ttg.memdesc<64x16xi8, #shared1, #smem, mutable>) {
// expected-error @+1 {{Order of dimensions don't match expected}}
    %1 = amdg.local_load_packed_transposed %arg0 : !ttg.memdesc<16x64xi8, #shared, #smem, mutable> -> tensor<32x32xi8, #ttg.dot_op<{opIdx = 1, parent = #mma32, kWidth = 16}>>
    tt.return
  }

  tt.func @local_load_packed_transposed_wrong_op_idx2(%arg0: !ttg.memdesc<64x16xi8, #shared, #smem, mutable>) {
// expected-error @+1 {{Input and output dimensions don't match after packing changes}}
    %1 = amdg.local_load_packed_transposed %arg0 : !ttg.memdesc<64x16xi8, #shared, #smem, mutable> -> tensor<32x32xi8, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    tt.return
  }
  //  CHECK-LABEL: ds_transpose_t_fp4_mfma16
  tt.func @local_load_packed_transposed_wrong_shape(%arg0: !ttg.memdesc<8x128xi8, #shared, #smem, mutable>, %arg1: !ttg.memdesc<128x8xi8, #shared1, #smem, mutable>) {
// expected-error @+1 {{only works with DotOperandEncodingAttr dst encoding}}
    %1 = amdg.local_load_packed_transposed %arg0 : !ttg.memdesc<8x128xi8, #shared, #smem, mutable> -> tensor<256x128xi32, #blocked>
    tt.return
  }

}

// -----

#wmma_v3 = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#wmma_v2 = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 32]}>
#wmma_diff_warp = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [0, 0]]}, instrShape = [16, 16, 32]}>
#wmma_diff_shape = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64]}>
#wmma_diff_transpose = #ttg.amd_wmma<{version = 3, ctaLayout = {warp = [[0, 1], [1, 0]]}, instrShape = [16, 16, 64], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @wmma_dot_incompatible_versions(
              %arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>>,
              %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_v2, kWidth = 8}>>,
              %dst: tensor<16x16xf32, #wmma_v3>
  ) {
    // expected-error @+2 {{'tt.dot' op failed to infer returned types}}
    // expected-error @+1 {{Incompatible parent encoding}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_v2, kWidth = 8}>> -> tensor<16x16xf32, #wmma_v3>
    tt.return
  }

  tt.func @wmma_dot_incompatible_warp_layouts(
              %arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>>,
              %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_diff_warp, kWidth = 8}>>,
              %dst: tensor<16x16xf32, #wmma_v3>
  ) {
    // expected-error @+2 {{'tt.dot' op failed to infer returned types}}
    // expected-error @+1 {{Incompatible parent encoding}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_diff_warp, kWidth = 8}>> -> tensor<16x16xf32, #wmma_v3>
    tt.return
  }

  tt.func @wmma_dot_incomptible_shapes(
              %arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>>,
              %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_diff_shape, kWidth = 8}>>,
              %dst: tensor<16x16xf32, #wmma_v3>
  ) {
    // expected-error @+2 {{'tt.dot' op failed to infer returned types}}
    // expected-error @+1 {{Incompatible parent encoding}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_diff_shape, kWidth = 8}>> -> tensor<16x16xf32, #wmma_v3>
    tt.return
  }

  tt.func @wmma_dot_incomptible_transpose(
              %arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>>,
              %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_diff_transpose, kWidth = 8}>>,
              %dst: tensor<16x16xf32, #wmma_v3>
  ) {
    // expected-error @+2 {{'tt.dot' op failed to infer returned types}}
    // expected-error @+1 {{Incompatible parent encoding}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v3, kWidth = 8}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_diff_transpose, kWidth = 8}>> -> tensor<16x16xf32, #wmma_v3>
    tt.return
  }
}

// -----

#wmma_v2 = #ttg.amd_wmma<{version = 2, ctaLayout = {warp = [[0, 1], [1, 0]]}}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @wmma_v2_dot_kwidth_exceeds_k(
              %arg0: tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v2, kWidth = 16}>>,
              %arg1: tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_v2, kWidth = 16}>>,
              %dst: tensor<16x16xf32, #wmma_v2>
  ) {
    // expected-error @+1 {{WMMA dot operand kWidth = 16 requires K >= 32, but K = 16}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<16x16xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_v2, kWidth = 16}>> * tensor<16x16xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_v2, kWidth = 16}>> -> tensor<16x16xf32, #wmma_v2>
    tt.return
  }
}

// -----

#wmma_acc = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[1, 0], [0, 1]], instrShape = [16, 16, 32]}>
#wmma_dim1 = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[1, 0], [0, 0]], instrShape = [16, 16, 32]}>
#wmma_dim2 = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[0, 0], [0, 1]], instrShape = [16, 16, 32]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @wmma_invalid_cga_split_operand_0(
              %arg0: tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_dim2, kWidth = 8}>>,
              %arg1: tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_dim2, kWidth = 8}>>,
              %dst: tensor<32x32xf32, #wmma_acc>
  ) {
    // expected-error @+1 {{Incompatible CGA layout for operand 0}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_dim2, kWidth = 8}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_dim2, kWidth = 8}>> -> tensor<32x32xf32, #wmma_acc>
    tt.return
  }

  tt.func @wmma_invalid_cga_split_operand_1(
              %arg0: tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_dim1, kWidth = 8}>>,
              %arg1: tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_dim1, kWidth = 8}>>,
              %dst: tensor<32x32xf32, #wmma_acc>
  ) {
    // expected-error @+1 {{Incompatible CGA layout for operand 1}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_dim1, kWidth = 8}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_dim1, kWidth = 8}>> -> tensor<32x32xf32, #wmma_acc>
    tt.return
  }

  tt.func @wmma_invalid_cga_split_accumulator(
              %arg0: tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_dim2, kWidth = 8}>>,
              %arg1: tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_dim2, kWidth = 8}>>,
              %dst: tensor<32x32xf32, #wmma_dim1>
  ) {
    // expected-error @+1 {{Accumulator CGA layout should not broadcast or have repeated rows}}
    %0 = tt.dot %arg0, %arg1, %dst : tensor<32x32xf16, #ttg.dot_op<{opIdx = 0, parent = #wmma_dim2, kWidth = 8}>> * tensor<32x32xf16, #ttg.dot_op<{opIdx = 1, parent = #wmma_dim2, kWidth = 8}>> -> tensor<32x32xf32, #wmma_dim1>
    tt.return
  }
}

// -----

#wmma_acc = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[1, 0], [0, 1]], instrShape = [16, 16, 32]}>
#wmma_a = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[1, 0], [0, 0]], instrShape = [16, 16, 32]}>
#wmma_b = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [1, 0]]}, CGALayout = [[0, 0], [0, 1]], instrShape = [16, 16, 32]}>
#a_scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[1, 0], [0, 0]]}>
#b_scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0], CGALayout = [[0, 0], [1, 0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func @wmma_invalid_cga_split_a_scale(
              %a: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>,
              %b: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_b, kWidth = 8}>>,
              %a_scale: tensor<32x1xi8, #b_scale>,
              %b_scale: tensor<32x1xi8, #b_scale>,
              %dst: tensor<32x32xf32, #wmma_acc>
  ) {
    // expected-error @+1 {{Incompatible CGA layout for the scale of operand 0}}
    %0 = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %dst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>, tensor<32x1xi8, #b_scale> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_b, kWidth = 8}>>, tensor<32x1xi8, #b_scale> -> tensor<32x32xf32, #wmma_acc>
    tt.return
  }

  tt.func @wmma_invalid_cga_split_b_scale(
              %a: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>,
              %b: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_b, kWidth = 8}>>,
              %a_scale: tensor<32x1xi8, #a_scale>,
              %b_scale: tensor<32x1xi8, #a_scale>,
              %dst: tensor<32x32xf32, #wmma_acc>
  ) {
    // expected-error @+1 {{Incompatible CGA layout for the scale of operand 1}}
    %0 = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %dst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>, tensor<32x1xi8, #a_scale> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_b, kWidth = 8}>>, tensor<32x1xi8, #a_scale> -> tensor<32x32xf32, #wmma_acc>
    tt.return
  }

  tt.func @wmma_invalid_cga_split_scaled_operand_1(
              %a: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>,
              %b: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_a, kWidth = 8}>>,
              %a_scale: tensor<32x1xi8, #a_scale>,
              %b_scale: tensor<32x1xi8, #b_scale>,
              %dst: tensor<32x32xf32, #wmma_acc>
  ) {
    // expected-error @+1 {{Incompatible CGA layout for operand 1}}
    %0 = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %dst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>, tensor<32x1xi8, #a_scale> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_a, kWidth = 8}>>, tensor<32x1xi8, #b_scale> -> tensor<32x32xf32, #wmma_acc>
    tt.return
  }

  tt.func @wmma_valid_cga_split_scaled(
              %a: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>,
              %b: tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_b, kWidth = 8}>>,
              %a_scale: tensor<32x1xi8, #a_scale>,
              %b_scale: tensor<32x1xi8, #b_scale>,
              %dst: tensor<32x32xf32, #wmma_acc>
  ) {
    %0 = tt.dot_scaled %a scale %a_scale, %b scale %b_scale, %dst lhs = e4m3 rhs = e4m3 {fastMath = false} : tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 0, parent = #wmma_a, kWidth = 8}>>, tensor<32x1xi8, #a_scale> * tensor<32x32xf8E4M3FN, #ttg.dot_op<{opIdx = 1, parent = #wmma_b, kWidth = 8}>>, tensor<32x1xi8, #b_scale> -> tensor<32x32xf32, #wmma_acc>
    tt.return
  }
}

// -----

#shared_32 = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [128, 64]}>
#shared_2_intervals = #ttg.padded_shared<[64:+4, 128:+4] {order = [1, 0], shape = [128, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @interval_not_matching_innermost_block_dimension(
    %tensorDesc: !tt.tensordesc<128x64xf16>,
    %memDesc: !ttg.memdesc<128x64xf16, #shared_32, #smem, mutable>
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM store padding is only supported when padding interval equals the innermost block dimension}}
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<128x64xf16, #shared_32, #smem, mutable> -> !tt.tensordesc<128x64xf16>
    tt.return
  }

  tt.func public @tdm_store_two_padding_intervals(
    %tensorDesc: !tt.tensordesc<128x64xf16>,
    %memDesc: !ttg.memdesc<128x64xf16, #shared_2_intervals, #smem, mutable>
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM store only supports single interval paddings}}
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<128x64xf16, #shared_2_intervals, #smem, mutable> -> !tt.tensordesc<128x64xf16>
    tt.return
  }

  tt.func public @tdm_load_two_padding_intervals(
    %tensorDesc: !tt.tensordesc<128x64xf16>,
    %memDesc: !ttg.memdesc<128x64xf16, #shared_2_intervals, #smem, mutable>
  ) {
    // expected-error @+1 {{TDM load only supports a single interval-padding pair}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared_2_intervals, #smem, mutable>
    tt.return
  }
}

// -----

// Fused TDM verifier coverage.
#fused = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @fused_tdm_overlapping_hints(
      %a: !tt.tensordesc<64x64xf16>, %b: !tt.tensordesc<64x64xf16>,
      %da: !ttg.memdesc<64x64xf16, #fused, #smem, mutable>,
      %db: !ttg.memdesc<64x64xf16, #fused, #smem, mutable>) {
    // expected-error @+1 {{requires pairwise-disjoint warp_used_hint values}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b into %da, %db {warp_used_hints = array<i32: 3, 3>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf16, #fused, #smem, mutable>, !ttg.memdesc<64x64xf16, #fused, #smem, mutable>
    tt.return
  }
}

// -----

#fused = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#fused3 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @fused_tdm_rank_mismatch(
      %a: !tt.tensordesc<64x64xf16>, %b: !tt.tensordesc<64x64x1xf16>,
      %da: !ttg.memdesc<64x64xf16, #fused, #smem, mutable>,
      %db: !ttg.memdesc<64x64x1xf16, #fused3, #smem, mutable>) {
    // expected-error @+1 {{requires all member descriptors to have the same rank}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b into %da, %db {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64x1xf16> -> !ttg.memdesc<64x64xf16, #fused, #smem, mutable>, !ttg.memdesc<64x64x1xf16, #fused3, #smem, mutable>
    tt.return
  }
}

// -----

#fused = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @fused_tdm_element_width_mismatch(
      %a: !tt.tensordesc<64x64xf16>, %b: !tt.tensordesc<64x64xf16>,
      %da: !ttg.memdesc<64x64xf32, #fused, #smem, mutable>,
      %db: !ttg.memdesc<64x64xf16, #fused, #smem, mutable>) {
    // expected-error @+1 {{TDM descriptor and buffer element types must match}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b into %da, %db {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf32, #fused, #smem, mutable>, !ttg.memdesc<64x64xf16, #fused, #smem, mutable>
    tt.return
  }
}

// -----

#fused = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @fused_tdm_one_member(
      %desc: !tt.tensordesc<64x64xf16>,
      %dst: !ttg.memdesc<64x64xf16, #fused, #smem, mutable>) {
    // expected-error @+1 {{requires 2 to 4 members}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %desc into %dst {warp_used_hints = array<i32: 15>} : !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf16, #fused, #smem, mutable>
    tt.return
  }
}

// -----

#multi_pad = #ttg.padded_shared<[32:+4, 64:+4] {order = [1, 0], shape = [64, 64]}>
#fused = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @fused_tdm_multi_padding_pairs(
      %a: !tt.tensordesc<64x64xf16>, %b: !tt.tensordesc<64x64xf16>,
      %da: !ttg.memdesc<64x64xf16, #multi_pad, #smem, mutable>,
      %db: !ttg.memdesc<64x64xf16, #fused, #smem, mutable>) {
    // expected-error @+1 {{TDM load only supports a single interval-padding pair}}
    %0 = amdg.async_tdm_fused_copy_global_to_local %a, %b into %da, %db {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16>, !tt.tensordesc<64x64xf16> -> !ttg.memdesc<64x64xf16, #multi_pad, #smem, mutable>, !ttg.memdesc<64x64xf16, #fused, #smem, mutable>
    tt.return
  }
}

// -----

#nondistributed = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @register_resident_requires_distributed_encoding(
      %arg0: tensor<16x16xbf16, #nondistributed>) {
    // expected-error @+1 {{requires a distributed tensor encoding}}
    %0 = amdg.register_resident %arg0 class "agpr" groups 1
        : tensor<16x16xbf16, #nondistributed>
    tt.return
  }
}

// -----

#distributed = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @register_resident_rejects_pointer_elements(
      %arg0: tensor<64x!tt.ptr<f32>, #distributed>) {
    // expected-error @+1 {{requires an integer or floating-point element type}}
    %0 = amdg.register_resident %arg0 class "agpr" groups 1
        : tensor<64x!tt.ptr<f32>, #distributed>
    tt.return
  }
}

// -----

#anchor_distributed = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @register_class_anchor_requires_complete_native_groups(
      %arg0: tensor<64xf16, #anchor_distributed>) {
    // expected-error @+1 {{requires 1 elements per thread to be divisible by the 2-element native tuple}}
    %0 = amdg.register_class_anchor %arg0 class "vgpr"
        : tensor<64xf16, #anchor_distributed>
    tt.return
  }
}

// -----

#distributed = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_rmw_rejects_i16(
      %ptr: !tt.ptr<i16>, %offsets: tensor<64xi32, #distributed>,
      %values: tensor<64xi16, #distributed>) {
    // expected-error @+1 {{supports only f16, bf16, f32, f64, i32, and i64 values}}
    %0 = amdg.buffer_atomic_rmw add, relaxed, gpu, %values, %ptr[%offsets]
        : !tt.ptr<i16> -> tensor<64xi16, #distributed>
    tt.return
  }
}

// -----

#nondistributed = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @extract_slice_requires_distributed_encoding(
      %arg0: tensor<16x16xbf16, #nondistributed>) {
    // expected-error @+1 {{requires a distributed source layout}}
    %0 = amdg.extract_slice %arg0 [0, 0]
        : tensor<16x16xbf16, #nondistributed>
          to tensor<16x8xbf16, #nondistributed>
    tt.return
  }
}

// -----

#distributed = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
#nondistributed = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @extract_slice_requires_distributed_result_encoding(
      %arg0: tensor<16x16xbf16, #distributed>) {
    // expected-error @+1 {{requires a distributed result layout}}
    %0 = amdg.extract_slice %arg0 [0, 0]
        : tensor<16x16xbf16, #distributed>
          to tensor<16x8xbf16, #nondistributed>
    tt.return
  }
}

// -----

#nondistributed = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_requires_distributed_encoding(
      %ptr: !tt.ptr<bf16>, %offsets: tensor<64xi32, #nondistributed>) {
    // expected-error @+1 {{requires a distributed tensor encoding}}
    %0 = amdg.buffer_load %ptr[%offsets]
        : !tt.ptr<bf16> -> tensor<64xbf16, #nondistributed>
    tt.return
  }
}

// -----

#scheduled_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_mma, kWidth = 8}>
#scheduled_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_mma, kWidth = 8}>
#half_register_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 4], isTransposed = true}>
#half_register_lhs = #ttg.dot_op<{opIdx = 0, parent = #half_register_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // The dependency's encoding is checked for a native instruction shape before
  // its per-lane fragment is sized. That ordering makes the "positive integral
  // number of 32-bit registers" diagnostic below unreachable for BF16/F16:
  // a native version-4 shape always yields 8 elements per lane (128 bits), and
  // the odd counts that would trip it need K in {4, 12, 20, ...}, which the
  // shape check rejects first. Pin the diagnostic that actually fires.
  tt.func @mfma_commit_rejects_non_native_dependency_shape(
      %a: tensor<16x32xbf16, #scheduled_lhs>,
      %b: tensor<32x16xbf16, #scheduled_rhs>,
      %dependency: tensor<16x4xbf16, #half_register_lhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #scheduled_mma>
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x32xbf16, #scheduled_lhs>,
          tensor<32x16xbf16, #scheduled_rhs>,
          tensor<16x16xf32, #scheduled_mma>
          -> tensor<16x16xf32, #scheduled_mma>
    // expected-error @+1 {{input 1 MFMA encoding version 4 supports only its native 32x32x16 and 16x16x32 shapes}}
    %committed, %preserved = amdg.mfma_commit %result, %dependency
        : tensor<16x16xf32, #scheduled_mma>,
          tensor<16x4xbf16, #half_register_lhs>
    tt.return
  }
}

// -----

#scheduled_mismatch_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_mismatch_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_mismatch_mma, kWidth = 4}>
#scheduled_mismatch_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_mismatch_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_mismatched_kwidth(
      %a: tensor<16x32xbf16, #scheduled_mismatch_lhs>,
      %b: tensor<32x16xbf16, #scheduled_mismatch_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #scheduled_mismatch_mma>
    // expected-error @+1 {{operand dot layouts must use the same kWidth}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x32xbf16, #scheduled_mismatch_lhs>,
          tensor<32x16xbf16, #scheduled_mismatch_rhs>,
          tensor<16x16xf32, #scheduled_mismatch_mma>
          -> tensor<16x16xf32, #scheduled_mismatch_mma>
    tt.return
  }
}

// -----

#scheduled_unsupported_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_unsupported_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_unsupported_mma, kWidth = 16}>
#scheduled_unsupported_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_unsupported_mma, kWidth = 16}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_unsupported_kwidth(
      %a: tensor<16x64xbf16, #scheduled_unsupported_lhs>,
      %b: tensor<64x16xbf16, #scheduled_unsupported_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #scheduled_unsupported_mma>
    // expected-error @+1 {{operand A must use the matching opIdx=0, kWidth=4/8 dot layout}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x64xbf16, #scheduled_unsupported_lhs>,
          tensor<64x16xbf16, #scheduled_unsupported_rhs>,
          tensor<16x16xf32, #scheduled_unsupported_mma>
          -> tensor<16x16xf32, #scheduled_unsupported_mma>
    tt.return
  }
}

// -----

#scheduled_partial_k_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_partial_k_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_partial_k_mma, kWidth = 4}>
#scheduled_partial_k_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_partial_k_mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_partial_native_k_fragment(
      %a: tensor<16x16xbf16, #scheduled_partial_k_lhs>,
      %b: tensor<16x16xbf16, #scheduled_partial_k_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #scheduled_partial_k_mma>
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x16xbf16, #scheduled_partial_k_lhs>,
          tensor<16x16xbf16, #scheduled_partial_k_rhs>,
          tensor<16x16xf32, #scheduled_partial_k_mma>
          -> tensor<16x16xf32, #scheduled_partial_k_mma>
    tt.return
  }
}

// -----

// A native kWidth must not hide an incomplete logical K dimension.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_rank3_transient_partial_native_k(
      %a: tensor<2x16x16xbf16, #lhs>,
      %b: tensor<2x16x16xbf16, #rhs>,
      %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<2x16x16xbf16, #lhs>, tensor<2x16x16xbf16, #rhs>,
          tensor<2x16x16xf32, #mma> -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_rank3_persistent_partial_native_k(
      %a: tensor<2x16x16xbf16, #lhs>,
      %b: tensor<2x16x16xbf16, #rhs>,
      %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent"
        register_class "agpr" initialize false
        : tensor<2x16x16xbf16, #lhs>, tensor<2x16x16xbf16, #rhs>,
          tensor<2x16x16xf32, #mma> -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [32, 32, 16], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_rank2_gfx950_32x32_partial_native_k(
      %a: tensor<32x8xbf16, #lhs>,
      %b: tensor<8x32xbf16, #rhs>,
      %acc: tensor<32x32xf32, #mma>) {
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent"
        register_class "agpr" initialize false
        : tensor<32x8xbf16, #lhs>, tensor<8x32xbf16, #rhs>,
          tensor<32x32xf32, #mma> -> tensor<32x32xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 8], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_rank2_gfx942_partial_native_k(
      %a: tensor<32x4xbf16, #lhs>,
      %b: tensor<4x32xbf16, #rhs>,
      %acc: tensor<32x32xf32, #mma>) {
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent"
        register_class "vgpr" initialize false
        : tensor<32x4xbf16, #lhs>, tensor<4x32xbf16, #rhs>,
          tensor<32x32xf32, #mma> -> tensor<32x32xf32, #mma>
    tt.return
  }
}

// -----

// On CDNA3, kWidth=8 spans two native instructions. Native K alone is too short.
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_gfx942_16x16_partial_kwidth8_tile(
      %a: tensor<16x16xbf16, #lhs>,
      %b: tensor<16x16xbf16, #rhs>,
      %acc: tensor<16x16xf32, #mma>) {
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x16xbf16, #lhs>, tensor<16x16xbf16, #rhs>,
          tensor<16x16xf32, #mma> -> tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 8], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_gfx942_32x32_partial_kwidth8_tile(
      %a: tensor<32x8xf16, #lhs>,
      %b: tensor<8x32xf16, #rhs>,
      %acc: tensor<32x32xf32, #mma>) {
    // expected-error @+1 {{operand K dimension must contain complete native MFMA fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent"
        register_class "vgpr" initialize false
        : tensor<32x8xf16, #lhs>, tensor<8x32xf16, #rhs>,
          tensor<32x32xf32, #mma> -> tensor<32x32xf32, #mma>
    tt.return
  }
}

// -----

#scheduled_predicate_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_predicate_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_predicate_mma, kWidth = 8}>
#scheduled_predicate_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_predicate_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_requires_wave_uniform_predicate(
      %predicate: i1,
      %a: tensor<16x32xbf16, #scheduled_predicate_lhs>,
      %b: tensor<32x16xbf16, #scheduled_predicate_rhs>,
      %acc: tensor<16x16xf32, #scheduled_predicate_mma>)
      -> tensor<16x16xf32, #scheduled_predicate_mma> {
    %result = ttg.warp_predicate %predicate (%acc) {
      // expected-error @+1 {{requires a wave-uniform enclosing ttg.warp_predicate}}
      %updated = amdg.scheduled_mfma %a, %b, %acc
          resident "none" accumulator "persistent"
          register_class "agpr" initialize true
          : tensor<16x32xbf16, #scheduled_predicate_lhs>,
            tensor<32x16xbf16, #scheduled_predicate_rhs>,
            tensor<16x16xf32, #scheduled_predicate_mma>
            -> tensor<16x16xf32, #scheduled_predicate_mma>
      ttg.predicate_yield %updated : tensor<16x16xf32, #scheduled_predicate_mma>
    } : (i1, tensor<16x16xf32, #scheduled_predicate_mma>)
        -> tensor<16x16xf32, #scheduled_predicate_mma>
    tt.return %result : tensor<16x16xf32, #scheduled_predicate_mma>
  }
}

// -----

#scheduled_nested_predicate_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_nested_predicate_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_nested_predicate_mma, kWidth = 8}>
#scheduled_nested_predicate_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_nested_predicate_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_requires_all_enclosing_predicates_wave_uniform(
      %outer_predicate: i1,
      %inner_predicate: i1,
      %a: tensor<16x32xbf16, #scheduled_nested_predicate_lhs>,
      %b: tensor<32x16xbf16, #scheduled_nested_predicate_rhs>,
      %acc: tensor<16x16xf32, #scheduled_nested_predicate_mma>)
      -> tensor<16x16xf32, #scheduled_nested_predicate_mma> {
    %outer = ttg.warp_predicate %outer_predicate (%acc) {
      %inner = ttg.warp_predicate %inner_predicate (%acc) {
        // expected-error @+1 {{requires a wave-uniform enclosing ttg.warp_predicate}}
        %updated = amdg.scheduled_mfma %a, %b, %acc
            resident "none" accumulator "persistent"
            register_class "agpr" initialize true
            : tensor<16x32xbf16, #scheduled_nested_predicate_lhs>,
              tensor<32x16xbf16, #scheduled_nested_predicate_rhs>,
              tensor<16x16xf32, #scheduled_nested_predicate_mma>
              -> tensor<16x16xf32, #scheduled_nested_predicate_mma>
        ttg.predicate_yield %updated : tensor<16x16xf32, #scheduled_nested_predicate_mma>
      } {wave_uniform} : (i1, tensor<16x16xf32, #scheduled_nested_predicate_mma>)
          -> tensor<16x16xf32, #scheduled_nested_predicate_mma>
      ttg.predicate_yield %inner : tensor<16x16xf32, #scheduled_nested_predicate_mma>
    } : (i1, tensor<16x16xf32, #scheduled_nested_predicate_mma>)
        -> tensor<16x16xf32, #scheduled_nested_predicate_mma>
    tt.return %outer : tensor<16x16xf32, #scheduled_nested_predicate_mma>
  }
}

// -----

#scheduled_fragment_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_fragment_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_fragment_mma, kWidth = 8}>
#scheduled_fragment_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_fragment_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_full_accumulator_for_column_subtile(
      %a: tensor<16x32xbf16, #scheduled_fragment_lhs>,
      %b: tensor<32x16xbf16, #scheduled_fragment_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x32xf32, #scheduled_fragment_mma>
    // expected-error @+1 {{operand and accumulator matrix shapes are inconsistent}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x32xbf16, #scheduled_fragment_lhs>,
          tensor<32x16xbf16, #scheduled_fragment_rhs>,
          tensor<16x32xf32, #scheduled_fragment_mma>
          -> tensor<16x32xf32, #scheduled_fragment_mma>
    tt.return
  }
}

// -----

#scheduled_fragment_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#scheduled_fragment_lhs = #ttg.dot_op<{opIdx = 0, parent = #scheduled_fragment_mma, kWidth = 8}>
#scheduled_fragment_rhs = #ttg.dot_op<{opIdx = 1, parent = #scheduled_fragment_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_full_accumulator_for_row_subtile(
      %a: tensor<16x32xbf16, #scheduled_fragment_lhs>,
      %b: tensor<32x32xbf16, #scheduled_fragment_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<32x32xf32, #scheduled_fragment_mma>
    // expected-error @+1 {{operand and accumulator matrix shapes are inconsistent}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x32xbf16, #scheduled_fragment_lhs>,
          tensor<32x32xbf16, #scheduled_fragment_rhs>,
          tensor<32x32xf32, #scheduled_fragment_mma>
          -> tensor<32x32xf32, #scheduled_fragment_mma>
    tt.return
  }
}

// -----

// Gather with an index layout that distributes values across lanes (invalid).
// parent blocked: threadsPerWarp = [32, 1] → lanes map to dim 0.
// slice dim 1 → 1D tensor where each lane holds a different value.
#blocked_lane_dist = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#slice_lane_dist = #ttg.slice<{dim = 1, parent = #blocked_lane_dist}>
#shared_gather = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_gather = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_invalid_lane_distribution(
    %memDesc: !ttg.memdesc<32x128xf16, #shared_gather, #smem_gather, mutable>,
    %tensorDesc: !tt.tensordesc<32x128xf16, #shared_gather>,
    %row_indices: tensor<32xi32, #slice_lane_dist>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{index layout distributes values across lanes}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<32xi32, #slice_lane_dist>, !ttg.memdesc<32x128xf16, #shared_gather, #smem_gather, mutable> -> !tt.tensordesc<32x128xf16, #shared_gather>
    tt.return
  }
}

// -----

#linear1 = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [8, 0]], lane = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], warp = [], block = [], order = [1, 0]}>
#slice1 = #ttg.slice<{dim = 1, parent = #linear1}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [2, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_invalid_missing_index_block_basis(
    %memDesc: !ttg.memdesc<16x64xf16, #shared1, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<16x64xf16>,
    %row_indices: tensor<16xi32, #slice1>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM gather index and destination layout must both have a block basis or neither have a block basis}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice1>, !ttg.memdesc<16x64xf16, #shared1, #smem, mutable> -> !tt.tensordesc<16x64xf16>
    tt.return
  }
}

// -----

#linear1 = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [8, 0]], lane = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], warp = [], block = [[16, 0]], order = [1, 0]}>
#slice1 = #ttg.slice<{dim = 1, parent = #linear1}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [2, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_invalid_block_basis_count(
    %memDesc: !ttg.memdesc<32x64xf16, #shared1, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<32x64xf16>,
    %row_indices: tensor<32xi32, #slice1>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM gather index and shared encoding must have the same block basis for the row dimension}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<32xi32, #slice1>, !ttg.memdesc<32x64xf16, #shared1, #smem, mutable> -> !tt.tensordesc<32x64xf16>
    tt.return
  }
}

// -----

// Gather padding interval (128) does not divide the innermost block dimension
// (64), so the chunk-relative lds_addr padding would not distribute.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#shared = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_invalid_padding_interval(
    %tensorDesc: !tt.tensordesc<16x64xf16, #shared>,
    %memDesc: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    // expected-error @+1 {{TDM gather padding interval must divide the innermost block dimension}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16, #shared>
    tt.return
  }
}

// -----

// TDM gather only supports partitioning along rows.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 1, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_partitioned_cols(
    %tensorDesc: !tt.tensordesc<16x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<16x64xf16, #partitioned, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    // expected-error @+1 {{NYI: TDM gather only supports partitioning along rows (partitionDim 0)}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<16x64xf16, #partitioned>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 2, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_partitioned_invalid_swizzle(
    %tensorDesc: !tt.tensordesc<16x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<16x64xf16, #partitioned, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    // expected-error @+1 {{TDM does not support swizzling in partitioned layout}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<16x64xf16, #partitioned>
    tt.return
  }
}

// -----

// A TDM store from a column-partitioned layout reads one 32-column piece per
// warp, so the padding interval must equal the piece width.
#inner = #ttg.padded_shared<[128:+16] {order = [1, 0], shape = [64, 32]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 1, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_partitioned_invalid_padding_interval(
    %tensorDesc: !tt.tensordesc<64x128xi8, #partitioned>,
    %memDesc: !ttg.memdesc<64x128xi8, #partitioned, #smem, mutable>
  ) {
    // expected-error @+1 {{TDM store padding is only supported when padding interval equals the innermost block dimension (got padInterval=128, innermost dimension=32)}}
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<64x128xi8, #partitioned, #smem, mutable> -> !tt.tensordesc<64x128xi8, #partitioned>
    tt.return
  }
}

// -----

// The inner padded layout of a partitioned TDM store source is checked like an
// unpartitioned one: 1 f16 of padding is not dword aligned.
#inner = #ttg.padded_shared<[64:+1] {order = [1, 0], shape = [32, 64]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_partitioned_invalid_inner_padding(
    %tensorDesc: !tt.tensordesc<64x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<64x64xf16, #partitioned, #smem, mutable>
  ) {
    // expected-error @+1 {{TDM padding must be aligned to dwords}}
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<64x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<64x64xf16, #partitioned>
    tt.return
  }
}

// -----

// TDM scatter only supports partitioning along rows.
#blocked = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 1, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_scatter_partitioned_cols(
    %tensorDesc: !tt.tensordesc<16x64xf16, #partitioned>,
    %memDesc: !ttg.memdesc<16x64xf16, #partitioned, #smem, mutable>,
    %row_indices: tensor<16xi32, #slice>
  ) {
    // expected-error @+1 {{NYI: TDM scatter only supports partitioning along rows (partitionDim 0)}}
    %token = amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<16xi32, #slice>, !ttg.memdesc<16x64xf16, #partitioned, #smem, mutable> -> !tt.tensordesc<16x64xf16, #partitioned>
    tt.return
  }
}

// -----

#blocked1 = #ttg.blocked<{sizePerThread = [16, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0], CGALayout = [[0, 0], [0, 0]]}>
#slice1 = #ttg.slice<{dim = 1, parent = #blocked1}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [2, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_invalid_row_block_basis(
    %memDesc: !ttg.memdesc<16x64xf16, #shared1, #smem, mutable>,
    %tensorDesc: !tt.tensordesc<16x64xf16>,
    %row_indices: tensor<16xi32, #slice1>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM gather index and shared encoding must have the same block basis for the row dimension}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32, #slice1>, !ttg.memdesc<16x64xf16, #shared1, #smem, mutable> -> !tt.tensordesc<16x64xf16>
    tt.return
  }
}

// -----

// Scatter with padded shared layout where padding interval != innermost block dimension.
#shared_scatter_32 = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [8, 64]}>
// Scatter with two padding intervals (only single interval is supported).
#shared_scatter_2_intervals = #ttg.padded_shared<[64:+4, 128:+4] {order = [1, 0], shape = [8, 64]}>
#smem_scatter = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_interval_not_matching_innermost_block_dimension(
    %tensorDesc: !tt.tensordesc<8x64xf16, #shared_scatter_32>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared_scatter_32, #smem_scatter, mutable>,
    %row_indices: tensor<8xi32>
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM scatter padding is only supported when padding interval equals the innermost block dimension}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32>, !ttg.memdesc<8x64xf16, #shared_scatter_32, #smem_scatter, mutable> -> !tt.tensordesc<8x64xf16, #shared_scatter_32>
    tt.return
  }

  tt.func public @scatter_two_padding_intervals(
    %tensorDesc: !tt.tensordesc<8x64xf16, #shared_scatter_32>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared_scatter_2_intervals, #smem_scatter, mutable>,
    %row_indices: tensor<8xi32>
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{TDM scatter only supports single interval paddings}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32>, !ttg.memdesc<8x64xf16, #shared_scatter_2_intervals, #smem_scatter, mutable> -> !tt.tensordesc<8x64xf16, #shared_scatter_32>
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#idx = #ttg.slice<{dim = 1, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_indices_distributed_across_lanes(
    %tensorDesc: !tt.tensordesc<32x128xf16>,
    %memDesc: !ttg.memdesc<32x128xf16, #shared, #smem, mutable>,
    %row_indices: tensor<32xi32, #idx>
  ) {
    // expected-error @+1 {{index layout distributes values across lanes}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<32xi32, #idx>, !ttg.memdesc<32x128xf16, #shared, #smem, mutable> -> !tt.tensordesc<32x128xf16>
    tt.return
  }
}

// -----

#idx_parent = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [8, 0]], lane = [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0]], warp = [], block = [], order = [1, 0]}>
#idx = #ttg.slice<{dim = 1, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [2, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_missing_index_block_basis(
    %tensorDesc: !tt.tensordesc<16x64xf16>,
    %memDesc: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<16xi32, #idx>
  ) {
    // expected-error @+1 {{TDM scatter index and source layout must both have a block basis or neither have a block basis}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<16xi32, #idx>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16>
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1], CGALayout = [[0, 0]]}>
#idx = #ttg.slice<{dim = 0, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_m_split_with_broadcast_indices(
    %tensorDesc: !tt.tensordesc<8x64xf16>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<8xi32, #idx>
  ) {
    // expected-error @+1 {{TDM scatter index and shared encoding must have the same block basis for the row dimension}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32, #idx>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16>
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1], CGALayout = [[0, 1]]}>
#idx = #ttg.slice<{dim = 0, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_n_split_with_partitioned_indices(
    %tensorDesc: !tt.tensordesc<8x64xf16>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<8xi32, #idx>
  ) {
    // expected-error @+1 {{TDM scatter index and shared encoding must have the same block basis for the row dimension}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32, #idx>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16>
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 1], order = [0, 1], CGALayout = [[0, 0], [0, 1]]}>
#idx = #ttg.slice<{dim = 0, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0], [0, 1]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_2d_split_with_mismatched_row_basis(
    %tensorDesc: !tt.tensordesc<8x64xf16>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<8xi32, #idx>
  ) {
    // expected-error @+1 {{TDM scatter index and shared encoding must have the same block basis for the row dimension}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32, #idx>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16>
    tt.return
  }
}

// -----

#idx_parent = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#idx = #ttg.slice<{dim = 1, parent = #idx_parent}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_column_major_shared_layout(
    %tensorDesc: !tt.tensordesc<8x64xf16>,
    %memDesc: !ttg.memdesc<8x64xf16, #shared, #smem, mutable>,
    %row_indices: tensor<8xi32, #idx>
  ) {
    // expected-error @+1 {{TDM scatter only supports row-major shared order}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32, #idx>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16>
    tt.return
  }
}

// -----

#shared_cga_inner = #ttg.padded_shared<[128:+4] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0]], block = [[0, 64]]}>
#smem_cga_inner = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_store_padding_interval_larger_than_shape_per_cta(
    %tensorDesc: !tt.tensordesc<16x128xf16>,
    %memDesc: !ttg.memdesc<16x128xf16, #shared_cga_inner, #smem_cga_inner, mutable>
  ) {
    // expected-error @+1 {{got padInterval=128, innermost dimension=64}}
    amdg.async_tdm_copy_local_to_global %tensorDesc from %memDesc: !ttg.memdesc<16x128xf16, #shared_cga_inner, #smem_cga_inner, mutable> -> !tt.tensordesc<16x128xf16>
    tt.return
  }

  tt.func public @tdm_scatter_padding_interval_larger_than_shape_per_cta(
    %tensorDesc: !tt.tensordesc<16x128xf16>,
    %memDesc: !ttg.memdesc<16x128xf16, #shared_cga_inner, #smem_cga_inner, mutable>,
    %row_indices: tensor<16xi32>
  ) {
    // expected-error @+1 {{got padInterval=128, innermost dimension=64}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<16xi32>, !ttg.memdesc<16x128xf16, #shared_cga_inner, #smem_cga_inner, mutable> -> !tt.tensordesc<16x128xf16>
    tt.return
  }

  tt.func public @tdm_gather_padding_interval_larger_than_shape_per_cta(
    %tensorDesc: !tt.tensordesc<16x128xf16, #shared_cga_inner>,
    %memDesc: !ttg.memdesc<16x128xf16, #shared_cga_inner, #smem_cga_inner, mutable>,
    %row_indices: tensor<16xi32>
  ) {
    // expected-error @+1 {{got padInterval=128, innermost dimension=64}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<16xi32>, !ttg.memdesc<16x128xf16, #shared_cga_inner, #smem_cga_inner, mutable> -> !tt.tensordesc<16x128xf16, #shared_cga_inner>
    tt.return
  }
}

// -----

// warp_used_hint validation tests
#shared_wb = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem_wb = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // hint == 0 has no active warps; rejected.
  tt.func @warp_used_hint_zero(
    %tensorDesc: !tt.tensordesc<256x64xf16>,
    %memDesc: !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>,
    %pred: i32
  ) {
    %c0 = arith.constant 0 : i32
    // expected-error @+1 {{warp_used_hint must have at least one bit set}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc {warp_used_hint = 0 : i32} : !tt.tensordesc<256x64xf16> -> !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>
    tt.return
  }

  // 0x69 (warps 0,3,5,6) is rejected: K=4 is a power of two but the
  // active set spans 3 warpId bit positions, not log2(K) = 2 -- a
  // non axis-aligned pattern is not supported.
  tt.func @warp_used_hint_non_axis_aligned(
    %tensorDesc: !tt.tensordesc<256x64xf16>,
    %memDesc: !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>,
    %pred: i32
  ) {
    %c0 = arith.constant 0 : i32
    // expected-error @+1 {{is not axis-aligned}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc {warp_used_hint = 105 : i32} : !tt.tensordesc<256x64xf16> -> !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>
    tt.return
  }

  // popcount must be a power of two.  0x07 has K=3 -- rejected even
  // though warps 0..2 are otherwise contiguous.
  tt.func @warp_used_hint_non_pow2_k(
    %tensorDesc: !tt.tensordesc<256x64xf16>,
    %memDesc: !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>,
    %pred: i32
  ) {
    %c0 = arith.constant 0 : i32
    // expected-error @+1 {{popcount(warp_used_hint) = 3 must be a power of two}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc {warp_used_hint = 7 : i32} : !tt.tensordesc<256x64xf16> -> !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>
    tt.return
  }

  // hint sets all 16 low bits but num_warps = 8 so bits 8..15 don't
  // correspond to any warp.  Reported by the bits-beyond check.
  tt.func @warp_used_hint_exceeds_num_warps(
    %tensorDesc: !tt.tensordesc<256x64xf16>,
    %memDesc: !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>,
    %pred: i32
  ) {
    %c0 = arith.constant 0 : i32
    // expected-error @+1 {{warp_used_hint = 0xffff sets bits beyond num_warps = 8}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc {warp_used_hint = 65535 : i32} : !tt.tensordesc<256x64xf16> -> !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>
    tt.return
  }

  // Bits outside [0, num_warps) must be zero.  K=2 is otherwise valid,
  // but warp index 9 is not in [0, 8).
  tt.func @warp_used_hint_bits_beyond_num_warps(
    %tensorDesc: !tt.tensordesc<256x64xf16>,
    %memDesc: !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>,
    %pred: i32
  ) {
    %c0 = arith.constant 0 : i32
    // expected-error @+1 {{sets bits beyond num_warps = 8}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc {warp_used_hint = 513 : i32} : !tt.tensordesc<256x64xf16> -> !ttg.memdesc<256x64xf16, #shared_wb, #smem_wb, mutable>
    tt.return
  }
}

// -----

#fp4_src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#fp4_dst = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#fp4_scale_bad = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 16], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_upcast_fp4_incompatible_scale_encoding(%src: tensor<16x32xi8, #fp4_src>, %scale: tensor<16x64xbf16, #fp4_scale_bad>) {
    // expected-error @+1 {{scale encoding is not compatible with the inferred scale layout}}
    %0 = amdg.scaled_upcast_fp4 %src scale %scale {axis = 1 : i32} : tensor<16x32xi8, #fp4_src>, tensor<16x64xbf16, #fp4_scale_bad> -> tensor<16x64xbf16, #fp4_dst>
    tt.return
  }
}

// -----

// Partitioned encoding requires K to be a multiple of numLogicalPieces
// (= numPartitions*numGroups = 4) so the hinted copy fits in a single
// TDM instruction.  Here K=2 < numLogicalPieces=4 is rejected.
#shared_inner_mi = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned_mi = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #shared_inner_mi}>
#smem_mi = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @warp_used_hint_partitioned_insufficient(
    %tensorDesc: !tt.tensordesc<128x16xf16>,
    %memDesc: !ttg.memdesc<128x16xf16, #partitioned_mi, #smem_mi, mutable>,
    %pred: i32
  ) {
    %c0 = arith.constant 0 : i32
    // expected-error @+1 {{warp_used_hint with a partitioned shared encoding must select K active warps}}
    %0 = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc {warp_used_hint = 3 : i32} : !tt.tensordesc<128x16xf16> -> !ttg.memdesc<128x16xf16, #partitioned_mi, #smem_mi, mutable>
    tt.return
  }
}

// -----

#shared_inner_dynamic = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned_dynamic = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #shared_inner_dynamic}>
#smem_dynamic = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @dynamic_subslice_partitioned(
    %src: !ttg.memdesc<8x16xf16, #partitioned_dynamic, #smem_dynamic, mutable>,
    %row: i32
  ) {
    %zero = arith.constant 0 : i32
    %view = ttg.memdesc_dynamic_subslice %src[%row, %zero] : !ttg.memdesc<8x16xf16, #partitioned_dynamic, #smem_dynamic, mutable> -> !ttg.memdesc<1x16xf16, #partitioned_dynamic, #smem_dynamic, mutable, 8x16>
    tt.return
  }
}

// -----

#fp4_src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#fp4_dst = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#fp4_dst_bad = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_upcast_fp4_incompatible_src_encoding(%src: tensor<16x32xi8, #fp4_src>, %scale: tensor<16x64xbf16, #fp4_dst_bad>) {
    // expected-error @+1 {{Src and Dst encodings are not compatible}}
    %0 = amdg.scaled_upcast_fp4 %src scale %scale {axis = 1 : i32} : tensor<16x32xi8, #fp4_src>, tensor<16x64xbf16, #fp4_dst_bad> -> tensor<16x64xbf16, #fp4_dst_bad>
    tt.return
  }
}

// -----

#fp4_src = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#fp4_dst = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_upcast_fp4_invalid_result_type(%src: tensor<16x32xi8, #fp4_src>, %scale: tensor<16x64xbf16, #fp4_dst>) {
    // expected-error @+1 {{must be ranked tensor of 16-bit float or bfloat16 type values}}
    %0 = amdg.scaled_upcast_fp4 %src scale %scale {axis = 1 : i32} : tensor<16x32xi8, #fp4_src>, tensor<16x64xbf16, #fp4_dst> -> tensor<16x64xf32, #fp4_dst>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_upcast_fp8_invalid_result_type(%src: tensor<16x64xf8E4M3FN, #blocked>, %scale: tensor<16x64xbf16, #blocked>) {
    // expected-error @+1 {{must be ranked tensor of 16-bit float or bfloat16 type values}}
    %0 = amdg.scaled_upcast_fp8 %src scale %scale : tensor<16x64xf8E4M3FN, #blocked>, tensor<16x64xbf16, #blocked> -> tensor<16x64xf32, #blocked>
    tt.return
  }
}

// -----

#unpacked_scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_upcast_fp8_requires_packed_registers(
      %input: tensor<64x16xf8E5M2, #unpacked_scale>,
      %scale: tensor<64x16xbf16, #unpacked_scale>) {
    // expected-error@+1 {{requires groups of 4 register-consecutive values along one tensor axis}}
    %0 = amdg.scaled_upcast_fp8 %input scale %scale : tensor<64x16xf8E5M2, #unpacked_scale>, tensor<64x16xbf16, #unpacked_scale> -> tensor<64x16xbf16, #unpacked_scale>
    tt.return
  }
}

// -----

#incomplete_scale_group = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [8, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_upcast_fp8_requires_complete_register_groups(
      %input: tensor<64x16xf8E5M2, #incomplete_scale_group>,
      %scale: tensor<64x16xbf16, #incomplete_scale_group>) {
    // expected-error@+1 {{requires a multiple of 4 unique values per thread}}
    %0 = amdg.scaled_upcast_fp8 %input scale %scale : tensor<64x16xf8E5M2, #incomplete_scale_group>, tensor<64x16xbf16, #incomplete_scale_group> -> tensor<64x16xbf16, #incomplete_scale_group>
    tt.return
  }
}

// -----

// Compact scale where the scale layout does not match the value layout, so one
// scale value spans multiple scale blocks.
#packed = #ttg.linear<{register = [[0, 16], [0, 1], [0, 2], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
#unpacked = #ttg.linear<{register = [[0, 1], [0, 32], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
#scale = #ttg.linear<{register = [[0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @scaled_upcast_fp4_pk8_group_straddles_scale_block(%x: tensor<32x32xi8, #packed>, %s: tensor<32x2xi8, #scale>) {
    // expected-error @+1 {{the 8 elements of a v_cvt_scale_pk8 group would not share a single scale}}
    %u = amdg.scaled_upcast_fp4 %x scale %s {axis = 1 : i32} : tensor<32x32xi8, #packed>, tensor<32x2xi8, #scale> -> tensor<32x64xbf16, #unpacked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @update_tensor_descriptor_wrong_offset_count(
    %desc: !tt.tensordesc<64x64xf16, #shared>, %dx: i32
  ) -> !tt.tensordesc<64x64xf16, #shared> {
    // expected-error @+1 {{expected 2 add_offsets to match descriptor rank, got 1}}
    %result = amdg.update_tensor_descriptor %desc add_offsets = [%dx] : !tt.tensordesc<64x64xf16, #shared>
    tt.return %result : !tt.tensordesc<64x64xf16, #shared>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @update_tensor_descriptor_wrong_bounds_count(
    %desc: !tt.tensordesc<64x64xf16, #shared>, %m: i32, %n: i32, %k: i32
  ) -> !tt.tensordesc<64x64xf16, #shared> {
    // expected-error @+1 {{expected 2 set_bounds to match descriptor rank, got 3}}
    %result = amdg.update_tensor_descriptor %desc set_bounds = [%m, %n, %k] : !tt.tensordesc<64x64xf16, #shared>
    tt.return %result : !tt.tensordesc<64x64xf16, #shared>
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @update_tensor_descriptor_no_kwargs(
    %desc: !tt.tensordesc<64x64xf16, #shared>
  ) -> !tt.tensordesc<64x64xf16, #shared> {
    // expected-error @+1 {{must provide at least one of add_offsets, set_bounds, or pred}}
    %result = amdg.update_tensor_descriptor %desc : !tt.tensordesc<64x64xf16, #shared>
    tt.return %result : !tt.tensordesc<64x64xf16, #shared>
  }
}

// -----

// clamp_bounds requires add_offsets (it derives bounds from the advance).
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clamp_bounds_requires_add_offsets(
    %desc: !tt.tensordesc<64x64xf16, #shared>, %p: i32
  ) -> !tt.tensordesc<64x64xf16, #shared> {
    // expected-error @+1 {{clamp_bounds requires add_offsets}}
    %result = amdg.update_tensor_descriptor %desc pred = %p {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
    tt.return %result : !tt.tensordesc<64x64xf16, #shared>
  }
}

// -----

// clamp_bounds and set_bounds are mutually exclusive (both write tensor_dim).
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clamp_bounds_excludes_set_bounds(
    %desc: !tt.tensordesc<64x64xf16, #shared>, %i: i32, %j: i32, %m: i32, %k: i32
  ) -> !tt.tensordesc<64x64xf16, #shared> {
    // expected-error @+1 {{clamp_bounds and set_bounds are mutually exclusive}}
    %result = amdg.update_tensor_descriptor %desc add_offsets = [%i, %j] set_bounds = [%m, %k] {clamp_bounds} : !tt.tensordesc<64x64xf16, #shared>
    tt.return %result : !tt.tensordesc<64x64xf16, #shared>
  }
}

// -----

// scatter: two padded layouts whose padding amount differs.
#scatter_desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [8, 64]}>
#scatter_alloc = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [8, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scatter_inconsistent_descriptor_layout(
    %tensorDesc: !tt.tensordesc<8x64xf16, #scatter_desc>,
    %memDesc: !ttg.memdesc<8x64xf16, #scatter_alloc, #smem, mutable>,
    %row_indices: tensor<8xi32>
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_scatter %tensorDesc[%row_indices] from %memDesc : tensor<8xi32>, !ttg.memdesc<8x64xf16, #scatter_alloc, #smem, mutable> -> !tt.tensordesc<8x64xf16, #scatter_desc>
    tt.return
  }
}

// -----

// gather: descriptor and allocation use different encoding kinds (padded vs
// swizzled).
#gather_desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [8, 64]}>
#gather_alloc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @gather_inconsistent_descriptor_layout(
    %tensorDesc: !tt.tensordesc<8x64xf16, #gather_desc>,
    %memDesc: !ttg.memdesc<8x64xf16, #gather_alloc, #smem, mutable>,
    %row_indices: tensor<8xi32>,
    %pred: i32
  ) {
    %c0_i32 = arith.constant 0 : i32
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_gather %tensorDesc[%row_indices] to %memDesc : tensor<8xi32>, !ttg.memdesc<8x64xf16, #gather_alloc, #smem, mutable> -> !tt.tensordesc<8x64xf16, #gather_desc>
    tt.return
  }
}

// -----

// load (global-to-local copy): two swizzled layouts whose order differs.
#load_desc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#load_alloc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_load_inconsistent_descriptor_layout(
    %tensorDesc: !tt.tensordesc<64x64xf16, #load_desc>,
    %memDesc: !ttg.memdesc<64x64xf16, #load_alloc, #smem, mutable>
  ) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x64xf16, #load_desc> -> !ttg.memdesc<64x64xf16, #load_alloc, #smem, mutable>
    tt.return
  }
}

// -----

#v4_on_gfx942_mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#v4_on_gfx942_lhs = #ttg.dot_op<{opIdx = 0, parent = #v4_on_gfx942_mma, kWidth = 8}>
#v4_on_gfx942_rhs = #ttg.dot_op<{opIdx = 1, parent = #v4_on_gfx942_mma, kWidth = 8}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_cdna4_encoding_on_cdna3_target(
      %result: tensor<16x16xf32, #v4_on_gfx942_mma>,
      %dependency: tensor<32x16xbf16, #v4_on_gfx942_rhs>) {
    // expected-error @+1 {{input 0 uses MFMA version 4, but the target requires version 3}}
    %committed, %preserved = amdg.mfma_commit %result, %dependency
        : tensor<16x16xf32, #v4_on_gfx942_mma>,
          tensor<32x16xbf16, #v4_on_gfx942_rhs>
    tt.return
  }
}

// -----

// No ttg.target: the encoding version alone must still gate the native shape.
#untargeted_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#untargeted_lhs = #ttg.dot_op<{opIdx = 0, parent = #untargeted_mma, kWidth = 4}>
#untargeted_rhs = #ttg.dot_op<{opIdx = 1, parent = #untargeted_mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_cdna4_shape_on_v3_encoding(
      %a: tensor<16x32xbf16, #untargeted_lhs>,
      %b: tensor<32x16xbf16, #untargeted_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #untargeted_mma>
    // expected-error @+1 {{MFMA encoding version 3 supports only its native 32x32x8 and 16x16x16 shapes}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x32xbf16, #untargeted_lhs>,
          tensor<32x16xbf16, #untargeted_rhs>,
          tensor<16x16xf32, #untargeted_mma>
          -> tensor<16x16xf32, #untargeted_mma>
    tt.return
  }
}

// -----

#v3_on_gfx950_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#v3_on_gfx950_lhs = #ttg.dot_op<{opIdx = 0, parent = #v3_on_gfx950_mma, kWidth = 4}>
#v3_on_gfx950_rhs = #ttg.dot_op<{opIdx = 1, parent = #v3_on_gfx950_mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_cdna3_encoding_on_cdna4_target(
      %a: tensor<16x16xbf16, #v3_on_gfx950_lhs>,
      %b: tensor<16x16xbf16, #v3_on_gfx950_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #v3_on_gfx950_mma>
    // expected-error @+1 {{uses MFMA version 3, but the target requires version 4}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient"
        register_class "auto" initialize true
        : tensor<16x16xbf16, #v3_on_gfx950_lhs>,
          tensor<16x16xbf16, #v3_on_gfx950_rhs>,
          tensor<16x16xf32, #v3_on_gfx950_mma>
          -> tensor<16x16xf32, #v3_on_gfx950_mma>
    tt.return
  }
}

// -----

// The commit boundary derives its hazard wait from the shape triple, so a
// shape the encoding version does not have must be rejected rather than
// silently treated as the version's other native shape.
#nonnative_result_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [32, 32, 16], isTransposed = true}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_cdna4_shape_on_v3_result(
      %result: tensor<32x32xf32, #nonnative_result_mma>) {
    // expected-error @+1 {{input 0 MFMA encoding version 3 supports only its native 32x32x8 and 16x16x16 shapes}}
    %committed = amdg.mfma_commit %result
        : tensor<32x32xf32, #nonnative_result_mma>
    tt.return
  }
}

// -----

#native_result_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#nonnative_dep_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#nonnative_dep_rhs = #ttg.dot_op<{opIdx = 1, parent = #nonnative_dep_mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_cdna4_shape_on_v3_dependency(
      %result: tensor<16x16xf32, #native_result_mma>,
      %dependency: tensor<32x16xbf16, #nonnative_dep_rhs>) {
    // expected-error @+1 {{input 1 MFMA encoding version 3 supports only its native 32x32x8 and 16x16x16 shapes}}
    %committed, %preserved = amdg.mfma_commit %result, %dependency
        : tensor<16x16xf32, #native_result_mma>,
          tensor<32x16xbf16, #nonnative_dep_rhs>
    tt.return
  }
}

// -----

// An AGPR-resident accumulator is read back with a compiler-generated
// v_accvgpr_read that CDNA3's inline-assembly hazard padding cannot order
// against the MFMA drain, so the explicit class is rejected on that target.
#agpr_cdna3_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#agpr_cdna3_lhs = #ttg.dot_op<{opIdx = 0, parent = #agpr_cdna3_mma, kWidth = 4}>
#agpr_cdna3_rhs = #ttg.dot_op<{opIdx = 1, parent = #agpr_cdna3_mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_explicit_agpr_on_cdna3(
      %a: tensor<16x16xbf16, #agpr_cdna3_lhs>,
      %b: tensor<16x16xbf16, #agpr_cdna3_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #agpr_cdna3_mma>
    // expected-error @+1 {{accumulator_register_class "agpr" is not yet supported on CDNA3}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent"
        register_class "agpr" initialize true
        : tensor<16x16xbf16, #agpr_cdna3_lhs>,
          tensor<16x16xbf16, #agpr_cdna3_rhs>,
          tensor<16x16xf32, #agpr_cdna3_mma>
          -> tensor<16x16xf32, #agpr_cdna3_mma>
    tt.return
  }
}

// -----

// "auto" names AGPRs for a persistent accumulator, so CDNA3 rejects it too.
// Such kernels must request "vgpr" instead of "auto" meaning a different class
// than it does on CDNA4.
#auto_cdna3_mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 16], isTransposed = true}>
#auto_cdna3_lhs = #ttg.dot_op<{opIdx = 0, parent = #auto_cdna3_mma, kWidth = 4}>
#auto_cdna3_rhs = #ttg.dot_op<{opIdx = 1, parent = #auto_cdna3_mma, kWidth = 4}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_rejects_persistent_auto_on_cdna3(
      %a: tensor<16x16xbf16, #auto_cdna3_lhs>,
      %b: tensor<16x16xbf16, #auto_cdna3_rhs>) {
    %acc = arith.constant dense<0.000000e+00> :
        tensor<16x16xf32, #auto_cdna3_mma>
    // expected-error @+1 {{accumulator_register_class "auto" is not yet supported on CDNA3 for a "persistent" accumulator}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "persistent"
        register_class "auto" initialize true
        : tensor<16x16xbf16, #auto_cdna3_lhs>,
          tensor<16x16xbf16, #auto_cdna3_rhs>,
          tensor<16x16xf32, #auto_cdna3_mma>
          -> tensor<16x16xf32, #auto_cdna3_mma>
    tt.return
  }
}

// -----

// Dropping a non-unit descriptor dimension is not rank reduction and must not
// make otherwise different swizzled layouts compatible.
#non_unit_desc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#non_unit_alloc = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_load_non_unit_dimension_is_not_rank_reduction(
    %tensorDesc: !tt.tensordesc<2x32xf16, #non_unit_desc>,
    %memDesc: !ttg.memdesc<64xf16, #non_unit_alloc, #smem, mutable>
  ) {
    // expected-error @+1 {{TDM buffer shape must match}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<2x32xf16, #non_unit_desc> -> !ttg.memdesc<64xf16, #non_unit_alloc, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // Slicing the innermost dimension leaves gaps between rows. TDM requires
  // the subview to be contiguous before layout padding.
  tt.func public @tdm_load_column_subview(
    %tensorDesc: !tt.tensordesc<64x32xbf16, #shared>,
    %memDesc: !ttg.memdesc<64x32xbf16, #shared, #smem, mutable, 64x64>
  ) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x32xbf16, #shared> -> !ttg.memdesc<64x32xbf16, #shared, #smem, mutable, 64x64>
    tt.return
  }

  // Every fused member must have a contiguous destination, even if the other
  // member accesses a whole allocation.
  tt.func public @tdm_fused_column_subview(
    %desc0: !tt.tensordesc<64x64xf16, #shared>,
    %desc1: !tt.tensordesc<64x32xf16, #shared>,
    %dst0: !ttg.memdesc<64x64xf16, #shared, #smem, mutable>,
    %dst1: !ttg.memdesc<64x32xf16, #shared, #smem, mutable, 64x64>
  ) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_fused_copy_global_to_local %desc0, %desc1 into %dst0, %dst1 {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<64x64xf16, #shared>, !tt.tensordesc<64x32xf16, #shared> -> !ttg.memdesc<64x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x32xf16, #shared, #smem, mutable, 64x64>
    tt.return
  }

  // The TDM block would overrun a smaller destination.
  tt.func public @tdm_load_block_larger_than_destination(
    %tensorDesc: !tt.tensordesc<128x64xbf16, #shared>,
    %memDesc: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
  ) {
    // expected-error @+1 {{TDM block shape (128, 64) exceeds the shared memory shape (64, 64)}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x64xbf16, #shared> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }

  // A partial block loaded into the start of the destination must still be
  // written as consecutive rows.
  tt.func public @tdm_load_partial_block_narrower_than_destination(
    %tensorDesc: !tt.tensordesc<64x32xbf16, #shared>,
    %memDesc: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
  ) {
    // expected-error @+1 {{TDM requires the partial block to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x32xbf16, #shared> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared_3d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0]}>
#shared_2d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#col_major = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // The subview matches the descriptor after dropping its leading unit
  // dimension, but store lowering does not yet support the rank difference.
  tt.func public @tdm_store_rank_reducing_subview(
    %tensorDesc: !tt.tensordesc<1x64x64xbf16, #shared_3d>
  ) {
    %alloc = ttg.local_alloc : () -> !ttg.memdesc<128x64xbf16, #shared_2d, #smem, mutable>
    %subview = ttg.memdesc_subslice %alloc[64, 0] : !ttg.memdesc<128x64xbf16, #shared_2d, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared_2d, #smem, mutable, 128x64>
    // expected-error @+1 {{TDM store requires the tensor descriptor and shared memory source to have the same rank; rank-reducing stores are not yet supported}}
    %token = amdg.async_tdm_copy_local_to_global %tensorDesc from %subview : !ttg.memdesc<64x64xbf16, #shared_2d, #smem, mutable, 128x64> -> !tt.tensordesc<1x64x64xbf16, #shared_3d>
    tt.return
  }

  // Slicing a middle dimension leaves gaps between groups of rows.
  tt.func public @tdm_load_middle_dim_subview(
    %tensorDesc: !tt.tensordesc<4x8x64xbf16, #shared_3d>,
    %memDesc: !ttg.memdesc<4x8x64xbf16, #shared_3d, #smem, mutable, 4x16x64>
  ) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<4x8x64xbf16, #shared_3d> -> !ttg.memdesc<4x8x64xbf16, #shared_3d, #smem, mutable, 4x16x64>
    tt.return
  }

  // TDM writes rows of the innermost dimension, so filling a column subview of
  // a column-major layout would transpose it, even though its columns are
  // contiguous in the allocation.
  tt.func public @tdm_load_column_major_column_subview(
    %tensorDesc: !tt.tensordesc<64x32xbf16, #col_major>,
    %memDesc: !ttg.memdesc<64x32xbf16, #col_major, #smem, mutable, 64x64>
  ) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x32xbf16, #col_major> -> !ttg.memdesc<64x32xbf16, #col_major, #smem, mutable, 64x64>
    tt.return
  }
}

// -----

// TDM addresses each CTA's part of the destination from that CTA's base, so
// neither a subview nor a partial block may be sliced across CTAs.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_load_subview_sliced_across_ctas(
    %tensorDesc: !tt.tensordesc<128x64xbf16, #shared>,
    %memDesc: !ttg.memdesc<128x64xbf16, #shared, #smem, mutable, 256x64>
  ) {
    // expected-error @+1 {{mutable, 256x64>': the subview is sliced across CTAs}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<128x64xbf16, #shared> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable, 256x64>
    tt.return
  }

  // Each CTA owns one allocation row. The one-row view broadcasts across CTAs,
  // so its block mapping collapses even though both cross terms are zero.
  tt.func public @tdm_load_subview_collapsed_cta_mapping(
    %tensorDesc: !tt.tensordesc<1x64xbf16, #shared>,
    %memDesc: !ttg.memdesc<1x64xbf16, #shared, #smem, mutable, 2x64>
  ) {
    // expected-error @+1 {{mutable, 2x64>': the subview is sliced across CTAs}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<1x64xbf16, #shared> -> !ttg.memdesc<1x64xbf16, #shared, #smem, mutable, 2x64>
    tt.return
  }

  // The rows stay on their CTAs, but each CTA's column slice has row gaps.
  tt.func public @tdm_load_column_subview_row_split_ctas(
    %tensorDesc: !tt.tensordesc<256x32xbf16, #shared>,
    %memDesc: !ttg.memdesc<256x32xbf16, #shared, #smem, mutable, 256x64>
  ) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<256x32xbf16, #shared> -> !ttg.memdesc<256x32xbf16, #shared, #smem, mutable, 256x64>
    tt.return
  }

  tt.func public @tdm_load_partial_block_across_ctas(
    %tensorDesc: !tt.tensordesc<64x64xbf16, #shared>,
    %memDesc: !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
  ) {
    // expected-error @+1 {{the partial block is sliced across CTAs}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x64xbf16, #shared> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#padded = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#padded_cols = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 32]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // A column subview of a padded layout is not contiguous in the allocation.
  tt.func public @tdm_load_padded_column_subview(
    %tensorDesc: !tt.tensordesc<64x32xf16, #padded_cols>,
    %memDesc: !ttg.memdesc<64x32xf16, #padded, #smem, mutable, 64x64>
  ) {
    // expected-error @+1 {{TDM requires the subview to be contiguous in the allocation}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<64x32xf16, #padded_cols> -> !ttg.memdesc<64x32xf16, #padded, #smem, mutable, 64x64>
    tt.return
  }
}

// -----

// A non-unit pipeline dimension on the operand is not a transfer dimension.
#desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [2, 64]}>
#padded = #ttg.padded_shared<[64:+8] {order = [0], shape = [64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_non_unit_pipeline(%desc: !tt.tensordesc<2x64xf16, #desc>) {
    %dst = ttg.local_alloc : () -> !ttg.memdesc<2x64xf16, #padded, #smem, mutable>
    // expected-error @+1 {{TDM buffer must not have an unsliced pipeline dimension; select an individual pipeline buffer before the transfer}}
    %token = amdg.async_tdm_copy_global_to_local %desc into %dst : !tt.tensordesc<2x64xf16, #desc> -> !ttg.memdesc<2x64xf16, #padded, #smem, mutable>
    tt.return
  }
}

// -----

// Without the dropped dimension, the descriptor's layout must match the
// allocation's.
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0], CGALayout = [[0, 1]]}>
#desc_col_major = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 2, 0], CGALayout = [[0, 0, 1]]}>
#desc_split_rows = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [2, 1, 0], CGALayout = [[0, 1, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tdm_load_rank_reducing_inconsistent_order(
    %tensorDesc: !tt.tensordesc<1x64x64xbf16, #desc_col_major>,
    %memDesc: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
  ) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<1x64x64xbf16, #desc_col_major> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }

  tt.func public @tdm_load_rank_reducing_inconsistent_cga_layout(
    %tensorDesc: !tt.tensordesc<1x64x64xbf16, #desc_split_rows>,
    %memDesc: !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
  ) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    %token = amdg.async_tdm_copy_global_to_local %tensorDesc into %memDesc : !tt.tensordesc<1x64x64xbf16, #desc_split_rows> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

// scaled_upcast_fp4: scale and output rank mismatch.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @scaled_upcast_fp4_rank_mismatch(%x: tensor<16x32xi8>, %s: tensor<64xi8>) {
    // expected-error @+1 {{scale and output must have the same rank}}
    %u = amdg.scaled_upcast_fp4 %x scale %s {axis = 1 : i32} : tensor<16x32xi8>, tensor<64xi8> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

// scaled_upcast_fp4: axis out of range for the tensor rank.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @scaled_upcast_fp4_axis_out_of_range(%x: tensor<16x32xi8>, %s: tensor<16x64xi8>) {
    // expected-error @+1 {{axis out of range: 2 for rank 2}}
    %u = amdg.scaled_upcast_fp4 %x scale %s {axis = 2 : i32} : tensor<16x32xi8>, tensor<16x64xi8> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

// scaled_upcast_fp4: scale and output differ on a non-scaled dimension.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @scaled_upcast_fp4_non_axis_mismatch(%x: tensor<16x32xi8>, %s: tensor<8x64xi8>) {
    // expected-error @+1 {{scale and output must match on non-axis dimensions}}
    %u = amdg.scaled_upcast_fp4 %x scale %s {axis = 1 : i32} : tensor<16x32xi8>, tensor<8x64xi8> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

// scaled_upcast_fp4: output axis extent not divisible by the scale axis extent.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @scaled_upcast_fp4_axis_not_divisible(%x: tensor<16x32xi8>, %s: tensor<16x48xi8>) {
    // expected-error @+1 {{expected output.shape[axis] to be divisible by scale.shape[axis]}}
    %u = amdg.scaled_upcast_fp4 %x scale %s {axis = 1 : i32} : tensor<16x32xi8>, tensor<16x48xi8> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

// scaled_upcast_fp4: scale carries an encoding but the output does not.
#enc = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @scaled_upcast_fp4_one_sided_encoding(%x: tensor<16x32xi8>, %s: tensor<16x64xi8, #enc>) {
    // expected-error @+1 {{scale and output must both have an encoding, or neither}}
    %u = amdg.scaled_upcast_fp4 %x scale %s {axis = 1 : i32} : tensor<16x32xi8>, tensor<16x64xi8, #enc> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

// A compiler-owned operand pin cannot hide an instruction behind its marker.
module {
  llvm.func @scheduled_operand_pin_nonempty_asm(%x: vector<4xi32>) -> vector<4xi32> {
    // expected-error @+1 {{expected a pure empty tied register-class pin marked with a unit attribute}}
    %pin = llvm.inline_asm {ttg.amdg.scheduled_mfma_operand_pin} "v_mov_b32 $0, $1", "=v,0" %x : (vector<4xi32>) -> vector<4xi32>
    llvm.return %pin : vector<4xi32>
  }
}

// -----

// Native operand pins represent complete packed register fragments.
module {
  llvm.func @scheduled_operand_pin_scalar_type(%x: i32) -> i32 {
    // expected-error @+1 {{expected matching fixed vector<i32> operand and result types for a scheduled MFMA operand pin}}
    %pin = llvm.inline_asm {ttg.amdg.scheduled_mfma_operand_pin} "", "=a,0" %x : (i32) -> i32
    llvm.return %pin : i32
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 4], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_wave_batch_mismatch(%a: tensor<2x16x32xbf16, #lhs>, %b: tensor<1x32x128xbf16, #rhs>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<2x16x128xf32, #mma>
    // expected-error @+1 {{operand and accumulator batch dimensions must match}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<1x32x128xbf16, #rhs>, tensor<2x16x128xf32, #mma>
          -> tensor<2x16x128xf32, #mma>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 4], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_wave_batch_register_repetition(%a: tensor<4x16x32xbf16, #lhs>, %b: tensor<4x32x128xbf16, #rhs>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<4x16x128xf32, #mma>
    // expected-error @+1 {{requires one batch per wave and matching nonempty K fragments}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<4x16x32xbf16, #lhs>, tensor<4x32x128xbf16, #rhs>, tensor<4x16x128xf32, #mma>
          -> tensor<4x16x128xf32, #mma>
    tt.return
  }
}

// -----

#mma2 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 4], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @wave_commit_acc_layout_rank_mismatch(%acc: tensor<2x16x128xf32, #mma2>) {
    // expected-error @+1 {{input 0 must use a unit-tile CDNA3/CDNA4 MFMA layout}}
    %result = amdg.mfma_commit %acc : tensor<2x16x128xf32, #mma2>
    tt.return
  }
}

// -----

#mma2 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 4], instrShape = [16, 16, 32], isTransposed = true}>
#rhs2 = #ttg.dot_op<{opIdx = 1, parent = #mma2, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @wave_commit_operand_layout_rank_mismatch(%acc: tensor<16x128xf32, #mma2>, %b: tensor<2x32x128xbf16, #rhs2>) {
    // expected-error @+1 {{input 1 must use a matching BF16, F16, or scaled i8 dot-operand layout with kWidth=4/8}}
    %result, %preserved = amdg.mfma_commit %acc, %b : tensor<16x128xf32, #mma2>, tensor<2x32x128xbf16, #rhs2>
    tt.return
  }
}

// -----

#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 4], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_wave_matrix_mismatch(%a: tensor<2x32x32xbf16, #lhs>, %b: tensor<2x32x128xbf16, #rhs>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<2x16x128xf32, #mma>
    // expected-error @+1 {{operand and accumulator matrix shapes are inconsistent}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<2x32x32xbf16, #lhs>, tensor<2x32x128xbf16, #rhs>, tensor<2x16x128xf32, #mma>
          -> tensor<2x16x128xf32, #mma>
    tt.return
  }
}

// -----

#mma2 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 4], instrShape = [16, 16, 32], isTransposed = true}>
#lhs2 = #ttg.dot_op<{opIdx = 0, parent = #mma2, kWidth = 8}>
#mma3 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 4], instrShape = [16, 16, 32], isTransposed = true}>
#rhs3 = #ttg.dot_op<{opIdx = 1, parent = #mma3, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_wave_rank_mismatch(%a: tensor<16x32xbf16, #lhs2>, %b: tensor<2x32x128xbf16, #rhs3>) {
    %acc = arith.constant dense<0.000000e+00> : tensor<2x16x128xf32, #mma3>
    // expected-error @+1 {{requires operands and accumulator of matching rank 2 or 3}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<16x32xbf16, #lhs2>, tensor<2x32x128xbf16, #rhs3>, tensor<2x16x128xf32, #mma3>
          -> tensor<2x16x128xf32, #mma3>
    tt.return
  }
}

// -----

// Two consumers in one successor execute together, not as alternative uses.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_two_users_in_one_block(
      %initial: tensor<16x16xf32, #mma>, %condition: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  ^exit:
    tt.return
  }
}

// -----

// The first arm flows into the other arm's consumer before another header
// visit, so one dynamic value can be consumed on both paths.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_reconverging_consumers(
      %initial: tensor<16x16xf32, #mma>, %condition: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^exit
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A consumer can run again without revisiting the header. Distinct consumer
// blocks alone do not establish one dynamic use of an accumulator value.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_consumer_self_cycle(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %again: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %updated = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.cond_br %again, ^body, ^header(%updated : tensor<16x16xf32, #mma>)
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A body prefix can replace the header value without consuming it. Merely
// finding one later consumer on some prefix path is insufficient.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_prefix_skipping_to_header(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %skip: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^prefix, ^exit
  ^prefix:
    cf.cond_br %skip, ^header(%initial : tensor<16x16xf32, #mma>), ^body
  ^body:
    %updated = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^header(%updated : tensor<16x16xf32, #mma>)
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// The body-entry arm can reach either consumer. It is not an unconditional
// prefix leading to the update separately from the header's exit arm.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_prefix_skipping_to_exit(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %skip: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^prefix, ^exit
  ^prefix:
    cf.cond_br %skip, ^exit, ^body
  ^body:
    %updated = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^header(%updated : tensor<16x16xf32, #mma>)
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A third SSA use is a fork even when the exit commit is reached through a
// different header successor from the two update-side consumers.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_three_use_fork(
      %initial: tensor<16x16xf32, #mma>, %condition: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %first = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^second_consumer
  ^second_consumer:
    %second = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^header(%second : tensor<16x16xf32, #mma>)
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// An unrelated loop in the prefix can avoid the consumer indefinitely. The
// accepted prefix must be acyclic, even though it does not itself use %acc.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_unrelated_prefix_cycle(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %spin: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^prefix, ^exit
  ^prefix:
    cf.cond_br %spin, ^prefix_cycle, ^body
  ^prefix_cycle:
    cf.cond_br %spin, ^prefix_cycle, ^body
  ^body:
    %updated = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^header(%updated : tensor<16x16xf32, #mma>)
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A captured use in a nested region is outside the function's CFG. Reject it
// without attempting cross-region block reachability or treating it as a
// direct use in the containing body block.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_nested_region_capture(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %owner: i1) {
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^header(%acc: tensor<16x16xf32, #mma>):
    cf.cond_br %condition, ^body, ^exit
  ^body:
    scf.if %owner {
      %other = arith.negf %acc : tensor<16x16xf32, #mma>
      scf.yield
    }
    cf.br ^header(%initial : tensor<16x16xf32, #mma>)
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// Missing encodings must produce a verifier diagnostic instead of a null-attribute cast.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_missing_acc_encoding_rank3(
      %a: tensor<2x16x32xbf16, #lhs>,
      %b: tensor<2x32x16xbf16, #rhs>,
      %acc: tensor<2x16x16xf32>) {
    // expected-error @+1 {{requires a CDNA3/CDNA4 F32 MFMA accumulator with unit tiles per wave}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<2x32x16xbf16, #rhs>, tensor<2x16x16xf32>
          -> tensor<2x16x16xf32>
    tt.return
  }
}

// -----

// Missing encodings must produce a verifier diagnostic instead of a null-attribute cast.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_missing_a_encoding_rank3(
      %a: tensor<2x16x32xbf16>,
      %b: tensor<2x32x16xbf16, #rhs>,
      %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{operand A must use the matching opIdx=0, kWidth=4/8 dot layout}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<2x16x32xbf16>, tensor<2x32x16xbf16, #rhs>, tensor<2x16x16xf32, #mma>
          -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

// Missing encodings must produce a verifier diagnostic instead of a null-attribute cast.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_missing_b_encoding_rank3(
      %a: tensor<2x16x32xbf16, #lhs>,
      %b: tensor<2x32x16xbf16>,
      %acc: tensor<2x16x16xf32, #mma>) {
    // expected-error @+1 {{operand B must use the matching opIdx=1, kWidth=4/8 dot layout}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<2x16x32xbf16, #lhs>, tensor<2x32x16xbf16>, tensor<2x16x16xf32, #mma>
          -> tensor<2x16x16xf32, #mma>
    tt.return
  }
}

// -----

// A live dot dependency also requires an encoding, for both supported input types.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_missing_bf16_dependency_encoding_rank3(
      %acc: tensor<2x16x16xf32, #mma>, %dependency: tensor<2x32x16xbf16>) {
    // expected-error @+1 {{input 1 must use a matching BF16, F16, or scaled i8 dot-operand layout with kWidth=4/8}}
    %result, %preserved = amdg.mfma_commit %acc, %dependency
        : tensor<2x16x16xf32, #mma>, tensor<2x32x16xbf16>
    tt.return
  }
}

// -----

// A live dot dependency also requires an encoding, for both supported input types.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_missing_f16_dependency_encoding_rank3(
      %acc: tensor<2x16x16xf32, #mma>, %dependency: tensor<2x32x16xf16>) {
    // expected-error @+1 {{input 1 must use a matching BF16, F16, or scaled i8 dot-operand layout with kWidth=4/8}}
    %result, %preserved = amdg.mfma_commit %acc, %dependency
        : tensor<2x16x16xf32, #mma>, tensor<2x32x16xf16>
    tt.return
  }
}

// -----

// Missing encodings must produce a verifier diagnostic instead of a null-attribute cast.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_missing_acc_encoding_rank2(
      %a: tensor<16x32xbf16, #lhs>,
      %b: tensor<32x16xbf16, #rhs>,
      %acc: tensor<16x16xf32>) {
    // expected-error @+1 {{requires a CDNA3/CDNA4 F32 MFMA accumulator with unit tiles per wave}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<16x32xbf16, #lhs>, tensor<32x16xbf16, #rhs>, tensor<16x16xf32>
          -> tensor<16x16xf32>
    tt.return
  }
}

// -----

// Missing encodings must produce a verifier diagnostic instead of a null-attribute cast.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_missing_a_encoding_rank2(
      %a: tensor<16x32xbf16>,
      %b: tensor<32x16xbf16, #rhs>,
      %acc: tensor<16x16xf32, #mma>) {
    // expected-error @+1 {{operand A must use the matching opIdx=0, kWidth=4/8 dot layout}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<16x32xbf16>, tensor<32x16xbf16, #rhs>, tensor<16x16xf32, #mma>
          -> tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// Missing encodings must produce a verifier diagnostic instead of a null-attribute cast.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
#lhs = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scheduled_mfma_missing_b_encoding_rank2(
      %a: tensor<16x32xbf16, #lhs>,
      %b: tensor<32x16xbf16>,
      %acc: tensor<16x16xf32, #mma>) {
    // expected-error @+1 {{operand B must use the matching opIdx=1, kWidth=4/8 dot layout}}
    %result = amdg.scheduled_mfma %a, %b, %acc
        resident "none" accumulator "transient" register_class "auto" initialize true
        : tensor<16x32xbf16, #lhs>, tensor<32x16xbf16>, tensor<16x16xf32, #mma>
          -> tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A live dot dependency also requires an encoding, for both supported input types.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_missing_bf16_dependency_encoding_rank2(
      %acc: tensor<16x16xf32, #mma>, %dependency: tensor<32x16xbf16>) {
    // expected-error @+1 {{input 1 must use a matching BF16, F16, or scaled i8 dot-operand layout with kWidth=4/8}}
    %result, %preserved = amdg.mfma_commit %acc, %dependency
        : tensor<16x16xf32, #mma>, tensor<32x16xbf16>
    tt.return
  }
}

// -----

// A live dot dependency also requires an encoding, for both supported input types.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_missing_f16_dependency_encoding_rank2(
      %acc: tensor<16x16xf32, #mma>, %dependency: tensor<32x16xf16>) {
    // expected-error @+1 {{input 1 must use a matching BF16, F16, or scaled i8 dot-operand layout with kWidth=4/8}}
    %result, %preserved = amdg.mfma_commit %acc, %dependency
        : tensor<16x16xf32, #mma>, tensor<32x16xf16>
    tt.return
  }
}

// -----

// A use in the defining block executes before either successor and therefore
// cannot be exclusive with a completion boundary on one successor.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_opresult_header_use(
      %initial: tensor<16x16xf32, #mma>, %condition: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^body, ^exit
  ^body:
    tt.return
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// OpResult consumers in the same arm still execute together.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_opresult_same_arm(
      %initial: tensor<16x16xf32, #mma>, %condition: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  ^exit:
    tt.return
  }
}

// -----

// Reaching the other consumer without rerunning the defining block consumes
// the same dynamic OpResult twice.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_opresult_reconverging_consumers(
      %initial: tensor<16x16xf32, #mma>, %condition: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^exit
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A result is refreshed only when its producer runs again. A cycle inside a
// consumer arm must not reuse the prior dynamic result.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_opresult_consumer_cycle(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %again: i1) {
    cf.br ^header
  ^header:
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^body, ^exit
  ^body:
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.cond_br %again, ^body, ^header
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// An OpResult captured in a nested region is not a consumer in the containing
// branch arm's CFG block.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_opresult_nested_region_capture(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %owner: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^body, ^exit
  ^body:
    scf.if %owner {
      %other = arith.negf %acc : tensor<16x16xf32, #mma>
      scf.yield
    }
    tt.return
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A branch prefix may revisit the producer before reaching its consumer. It
// does not guarantee one use of this dynamic result on the update arm.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_opresult_prefix_reentry(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %skip: i1) {
    cf.br ^header
  ^header:
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^prefix, ^exit
  ^prefix:
    cf.cond_br %skip, ^header, ^body
  ^body:
    %other = arith.negf %acc : tensor<16x16xf32, #mma>
    cf.br ^header
  ^exit:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %committed = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// The forwarded edge can subsequently reach the raw-value consumer, consuming the same dynamic value twice.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forwarded_arm_reaches_consumer(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^forwarded(%acc : tensor<16x16xf32, #mma>), ^consume
  ^forwarded(%copy: tensor<16x16xf32, #mma>):
    %first = amdg.mfma_commit %copy : tensor<16x16xf32, #mma>
    cf.br ^consume
  ^consume:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// The opposite arm can skip its raw-value consumer and must not be treated as a unique consuming path.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forward_opposite_arm_skips_consumer(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^prefix, ^forwarded(%acc : tensor<16x16xf32, #mma>)
  ^prefix:
    cf.cond_br %choice, ^forwarded(%initial : tensor<16x16xf32, #mma>), ^consume
  ^consume:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  ^forwarded(%copy: tensor<16x16xf32, #mma>):
    %first = amdg.mfma_commit %copy : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// Re-entry before the opposite-arm consumer invalidates the must-reach proof for the current dynamic result.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forward_opposite_arm_reentry(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    cf.br ^header
  ^header:
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^prefix, ^forwarded(%acc : tensor<16x16xf32, #mma>)
  ^prefix:
    cf.cond_br %choice, ^header, ^consume
  ^consume:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  ^forwarded(%copy: tensor<16x16xf32, #mma>):
    %first = amdg.mfma_commit %copy : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A raw-value consumer cycle can repeat without refreshing the defining header.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forward_consumer_cycle(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    cf.br ^header
  ^header:
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^consume, ^forwarded(%acc : tensor<16x16xf32, #mma>)
  ^consume:
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    cf.cond_br %choice, ^consume, ^header
  ^forwarded(%copy: tensor<16x16xf32, #mma>):
    %first = amdg.mfma_commit %copy : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// Forwarding on both successor edges plus a raw consumer is a three-use fork.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forward_extra_use(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^consume(%acc : tensor<16x16xf32, #mma>), ^forwarded(%acc : tensor<16x16xf32, #mma>)
  ^consume(%unused: tensor<16x16xf32, #mma>):
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  ^forwarded(%copy: tensor<16x16xf32, #mma>):
    %first = amdg.mfma_commit %copy : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// Forwarding and consuming the raw value on the same edge are not exclusive.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forward_same_arm_consumer(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^consume(%acc : tensor<16x16xf32, #mma>), ^exit
  ^consume(%unused: tensor<16x16xf32, #mma>):
    // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
    %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
    tt.return
  ^exit:
    tt.return
  }
}

// -----

// A nested-region capture is outside the branch CFG even when the other use is a header successor operand.
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.target" = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  tt.func @mfma_commit_rejects_forward_nested_consumer(
      %initial: tensor<16x16xf32, #mma>, %condition: i1, %choice: i1) {
    %acc = arith.negf %initial : tensor<16x16xf32, #mma>
    cf.cond_br %condition, ^body, ^forwarded(%acc : tensor<16x16xf32, #mma>)
  ^body:
    scf.if %choice {
      // expected-error @+1 {{input 0 must be consumed only by this completion boundary}}
      %second = amdg.mfma_commit %acc : tensor<16x16xf32, #mma>
      scf.yield
    }
    tt.return
  ^forwarded(%copy: tensor<16x16xf32, #mma>):
    %first = amdg.mfma_commit %copy : tensor<16x16xf32, #mma>
    tt.return
  }
}

// -----

// A buffer write's scalar base must be global memory; a non-global (generic,
// address space 0) base is rejected -- for stores, atomic RMWs, and atomic CAS.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_store_nonglobal_base(%arg0: !tt.ptr<f32, "descriptor">, %arg1: tensor<256xi32, #blocked>, %arg2: tensor<256xf32, #blocked>) {
    // expected-error @+1 {{buffer writes require a global address space base}}
    amdg.buffer_store %arg2, %arg0[%arg1] : !tt.ptr<f32, "descriptor"> -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_rmw_nonglobal_base(%arg0: !tt.ptr<f32, "descriptor">, %arg1: tensor<256xi32, #blocked>, %arg2: tensor<256xf32, #blocked>) {
    // expected-error @+1 {{buffer writes require a global address space base}}
    %0 = amdg.buffer_atomic_rmw fadd, acq_rel, gpu, %arg2, %arg0[%arg1] : !tt.ptr<f32, "descriptor"> -> tensor<256xf32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_cas_nonglobal_base(%arg0: !tt.ptr<i32, "descriptor">, %arg1: tensor<256xi32, #blocked>, %arg2: tensor<256xi32, #blocked>, %arg3: tensor<256xi32, #blocked>) {
    // expected-error @+1 {{buffer writes require a global address space base}}
    %0 = amdg.buffer_atomic_cas acq_rel, gpu, %arg2, %arg3, %arg0[%arg1] : !tt.ptr<i32, "descriptor"> -> tensor<256xi32, #blocked>
    tt.return
  }
}

// -----

// A constant scale needs no scale operand, and both tensor encodings can be
// absent before layout inference.
module {
  tt.func @scaled_downcast_const_unencoded(%x: tensor<64xf32>) {
    %result = amdg.scaled_downcast_fp8 %x {axis = 0 : i32, scale_const = 119 : i8} : tensor<64xf32> -> tensor<64xf8E4M3FN>
    tt.return
  }
}

// -----

module {
  tt.func @scaled_downcast_const_and_scale(%x: tensor<64xf32>, %s: tensor<2xi8>) {
    // expected-error @+1 {{requires exactly one of a scale operand or scale_const}}
    %result = amdg.scaled_downcast_fp8 %x scale %s {axis = 0 : i32, scale_const = 119 : i8} : tensor<64xf32>, tensor<2xi8> -> tensor<64xf8E4M3FN>
    tt.return
  }
}

// -----

module {
  tt.func @scaled_downcast_no_scale(%x: tensor<64xf32>) {
    // expected-error @+1 {{requires exactly one of a scale operand or scale_const}}
    %result = amdg.scaled_downcast_fp8 %x {axis = 0 : i32} : tensor<64xf32> -> tensor<64xf8E4M3FN>
    tt.return
  }
}

// -----

module {
  tt.func @scaled_downcast_const_nan(%x: tensor<64xf32>) {
    // expected-error @+1 {{scale_const must be a finite E8M0 scale}}
    %result = amdg.scaled_downcast_fp8 %x {axis = 0 : i32, scale_const = -1 : i8} : tensor<64xf32> -> tensor<64xf8E4M3FN>
    tt.return
  }
}

// -----

module {
  tt.func @scaled_downcast_const_shape_mismatch(%x: tensor<64xf32>) {
    // expected-error @+1 {{input and output must have the same shape}}
    %result = amdg.scaled_downcast_fp8 %x {axis = 0 : i32, scale_const = 119 : i8} : tensor<64xf32> -> tensor<128xf8E4M3FN>
    tt.return
  }
}

// -----

#enc0 = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#enc1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @scaled_downcast_const_unequal_encodings(%x: tensor<128xf32, #enc0>) {
    // expected-error @+1 {{input and output must have the same encoding}}
    %result = amdg.scaled_downcast_fp8 %x {axis = 0 : i32, scale_const = 119 : i8} : tensor<128xf32, #enc0> -> tensor<128xf8E4M3FN, #enc1>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#padded = #ttg.padded_shared<[1:+1] {order = [0], shape = [1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @tdm_copy_padded_barrier(%desc: !tt.tensordesc<16x64xf16, #shared>, %dst: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>, %barrier: !ttg.memdesc<1xi64, #padded, #smem>) {
    // expected-error @below {{barrier must have a contiguous shared-memory layout}}
    %0 = amdg.async_tdm_copy_global_to_local %desc into %dst, barrier = %barrier : !tt.tensordesc<16x64xf16, #shared>, !ttg.memdesc<1xi64, #padded, #smem> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

module {
  tt.func @concat_unencoded(%a: tensor<16x32xbf16>, %b: tensor<16x32xbf16>) {
    %result = amdg.concat %a, %b : tensor<16x32xbf16>, tensor<16x32xbf16> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @concat_unencoded_result(%a: tensor<16x32xbf16, #blocked>, %b: tensor<16x32xbf16, #blocked>) {
    // expected-error @+1 {{sources and result must both have an encoding, or neither}}
    %result = amdg.concat %a, %b : tensor<16x32xbf16, #blocked>, tensor<16x32xbf16, #blocked> -> tensor<16x64xbf16>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 4], order = [1, 0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @concat_unencoded_sources(%a: tensor<16x32xbf16>, %b: tensor<16x32xbf16>) {
    // expected-error @+1 {{sources and result must both have an encoding, or neither}}
    %result = amdg.concat %a, %b : tensor<16x32xbf16>, tensor<16x32xbf16> -> tensor<16x64xbf16, #blocked>
    tt.return
  }
}

// -----

module {
  tt.func @concat_unencoded_wrong_tile_count(%a: tensor<16x32xbf16>, %b: tensor<16x32xbf16>) {
    // expected-error @+1 {{Number of source tiles}}
    %result = amdg.concat %a, %b : tensor<16x32xbf16>, tensor<16x32xbf16> -> tensor<16x128xbf16>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_cache_modifier_and_scope(%arg0: !tt.ptr<f32>, %offsets: tensor<64xi32, #blocked>) {
    // expected-error @+1 {{a cache modifier can't be combined with scope}}
    %0 = amdg.buffer_load %arg0[%offsets] {cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal>, scope = 1 : i32} : !tt.ptr<f32> -> tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @make_buffer_desc_non_global_base(%arg0: !tt.ptr<f32, "descriptor">, %n: i32) {
    // expected-error @+1 {{requires a global address space base}}
    %0 = amdg.make_buffer_desc %arg0, %n : !tt.ptr<f32, "descriptor"> -> !amdg.buffer_desc<f32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_tensor_soffset_shape(%arg0: !tt.ptr<f32>, %offsets: tensor<64xi32, #blocked>, %s: tensor<32xi32, #blocked>, %n: i32) {
    %desc = amdg.make_buffer_desc %arg0, %n : !tt.ptr<f32> -> !amdg.buffer_desc<f32>
    // expected-error @+1 {{a tensor soffset must have the type of the offsets}}
    %0 = amdg.buffer_load %desc[%offsets] soffset = %s : tensor<32xi32, #blocked> : !amdg.buffer_desc<f32> -> tensor<64xf32, #blocked>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_index_count_less_than_buffer(%desc: !tt.tensordesc<16x64xf16>, %buf: !ttg.memdesc<16x64xf16, #shared, #smem, mutable>, %indices: tensor<8xi32>) {
    // expected-error @+1 {{TDM gather/scatter buffer shape must match}}
    amdg.async_tdm_gather %desc[%indices] to %buf : tensor<8xi32>, !ttg.memdesc<16x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<16x64xf16>
    tt.return
  }

  tt.func @tdm_fused_second_member_element_mismatch(%desc: !tt.tensordesc<32x64xf16>, %first: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>, %second: !ttg.memdesc<32x64xbf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM descriptor and buffer element types must match}}
    amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %first, %second {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<32x64xf16>, !tt.tensordesc<32x64xf16> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xbf16, #shared, #smem, mutable>
    tt.return
  }

  tt.func @tdm_fused_second_member_immutable(%desc: !tt.tensordesc<32x64xf16>, %first: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>, %immutable: !ttg.memdesc<32x64xf16, #shared, #smem>) {
    // expected-error @+1 {{Cannot store into immutable memory}}
    amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %first, %immutable {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<32x64xf16>, !tt.tensordesc<32x64xf16> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>, !ttg.memdesc<32x64xf16, #shared, #smem>
    tt.return
  }

  tt.func @tdm_store_subview_too_small(%desc: !tt.tensordesc<32x64xf16>, %allocation: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    %view = ttg.memdesc_subslice %allocation [0, 0] : !ttg.memdesc<32x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<16x64xf16, #shared, #smem, mutable, 32x64>
    // expected-error @+1 {{TDM buffer shape must match}}
    amdg.async_tdm_copy_local_to_global %desc from %view : !ttg.memdesc<16x64xf16, #shared, #smem, mutable, 32x64> -> !tt.tensordesc<32x64xf16>
    tt.return
  }

  tt.func @tdm_load_unsliced_pipeline_dimension(%desc: !tt.tensordesc<2x32x64xf16>, %buf: !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM buffer must not have an unsliced pipeline dimension; select an individual pipeline buffer before the transfer}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<2x32x64xf16> -> !ttg.memdesc<2x32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[64:+8, 256:+8] {order = [1, 0], shape = [32, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_multiple_padding_intervals(%desc: !tt.tensordesc<32x64xf16, #shared>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM load only supports a single interval-padding pair}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x64xf16, #shared> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[64:+512] {order = [1, 0], shape = [32, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_padding_amount_too_large(%desc: !tt.tensordesc<32x64xf16, #shared>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM padding amount must be at most 128 dwords}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x64xf16, #shared> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_prefetch_missing_index(%desc: !tt.tensordesc<32x64xf16>, %i: i32, %p: i1) {
    // expected-error @+1 {{requires one index per descriptor dimension}}
    amdg.tdm_prefetch %desc[%i], %p, speculative = false : !tt.tensordesc<32x64xf16>
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_wait_negative_count() {
    // expected-error @+1 {{'num' failed to satisfy constraint}}
    amdg.async_tdm_wait {num = -1 : i32}
    tt.return
  }
}

// -----

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_intrinsic_wait_negative_count() {
    // expected-error @+1 {{'count' failed to satisfy constraint}}
    amdg.async_tdm_intrinsic_wait {count = -1 : i32}
    tt.return
  }
}

// -----

#inner = #ttg.padded_shared<[1024:+8] {order = [1, 0], shape = [16, 64]}>
#shared = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_partitioned_padding_interval_too_large(%desc: !tt.tensordesc<32x64xf16>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM padding interval must be at most 256 dwords}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x64xf16> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.padded_shared<[64:+1] {order = [1, 0], shape = [32, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_padding_not_dword_aligned(%desc: !tt.tensordesc<32x64xf16, #shared>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM padding must be aligned to dwords}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x64xf16, #shared> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_rank_reduction(%desc: !tt.tensordesc<1x64xf16>, %buf: !ttg.memdesc<64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{TDM store requires the tensor descriptor and shared memory source to have the same rank; rank-reducing stores are not yet supported}}
    amdg.async_tdm_copy_local_to_global %desc from %buf : !ttg.memdesc<64xf16, #shared, #smem, mutable> -> !tt.tensordesc<1x64xf16>
    tt.return
  }
}

// -----

#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_indivisible_partition_shape(%desc: !tt.tensordesc<2x64xf16>, %buf: !ttg.memdesc<2x64xf16, #shared, #smem, mutable, 4x64>) {
    // expected-error @+1 {{partitioned TDM shape per CTA must be divisible}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<2x64xf16> -> !ttg.memdesc<2x64xf16, #shared, #smem, mutable, 4x64>
    tt.return
  }
}

// -----

#desc_layout = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [32, 64]}>
#alloc_layout = #ttg.padded_shared<[64:+8] {order = [0, 1], shape = [32, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_same_padding_different_order(%desc: !tt.tensordesc<32x64xf16, #desc_layout>, %buf: !ttg.memdesc<32x64xf16, #alloc_layout, #smem, mutable>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_copy_global_to_local %desc into %buf : !tt.tensordesc<32x64xf16, #desc_layout> -> !ttg.memdesc<32x64xf16, #alloc_layout, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_update_wrong_shared_layout_rank(%desc: !tt.tensordesc<32x64xf16, #shared>, %p: i32) {
    // expected-error @+1 {{TDM descriptor shared layout rank must match}}
    %updated = amdg.update_tensor_descriptor %desc pred = %p : !tt.tensordesc<32x64xf16, #shared>
    tt.return
  }
}

// -----

#desc_layout = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [32, 64]}>
#alloc_layout = #ttg.padded_shared<[64:+8] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [2, 0], [1, 0], [4, 0], [8, 0]], block = []}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_gather_different_rows_permuted_layout(%desc: !tt.tensordesc<32x64xf16, #desc_layout>, %buf: !ttg.memdesc<16x64xf16, #alloc_layout, #smem, mutable>, %indices: tensor<16xi32>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_gather %desc[%indices] to %buf : tensor<16xi32>, !ttg.memdesc<16x64xf16, #alloc_layout, #smem, mutable> -> !tt.tensordesc<32x64xf16, #desc_layout>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_load_release(%desc: !amdg.buffer_desc<i32>, %offsets: tensor<64xi32, #blocked>) {
    // expected-error @+1 {{only supports acquire and relaxed semantics}}
    %0 = amdg.buffer_atomic_load release, gpu, %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_store_acquire(%desc: !amdg.buffer_desc<i32>, %offsets: tensor<64xi32, #blocked>, %value: tensor<64xi32, #blocked>) {
    // expected-error @+1 {{only supports release and relaxed semantics}}
    amdg.buffer_atomic_store acquire, gpu, %value, %desc[%offsets] : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_load_i1(%desc: !amdg.buffer_desc<i1>, %offsets: tensor<64xi32, #blocked>) {
    // expected-error @+1 {{only supports elements of 8 to 64 bits}}
    %0 = amdg.buffer_atomic_load relaxed, gpu, %desc[%offsets] : !amdg.buffer_desc<i1> -> tensor<64xi1, #blocked>
    tt.return
  }
}

// -----

#packed_bad = #ttg.linear<{register = [[0, 2], [0, 1], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = [], inputRadices = {register = [2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 24]}>
#out = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @fp6_bad_byte_order(%xptr: !tt.ptr<i8>, %s: tensor<64x1xi8, #scale>) {
    %ptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x24x!tt.ptr<i8>, #packed_bad>
    %x = tt.load %ptrs : tensor<64x24x!tt.ptr<i8>, #packed_bad>
    // expected-error @+1 {{packed input layout is incompatible with register-consecutive FP6 output ownership}}
    %0 = amdg.scaled_upcast_fp6 %x scale %s {axis = 1 : i32, ebits = 2 : i32} : tensor<64x24xi8, #packed_bad>, tensor<64x1xi8, #scale> -> tensor<64x32xbf16, #out>
    tt.return
  }
}

// -----

#packed = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = [], inputRadices = {register = [2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 24]}>
#out_bad = #ttg.linear<{register = [[0, 2], [0, 1], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = []}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @fp6_bad_output_order(%xptr: !tt.ptr<i8>, %s: tensor<64x1xi8, #scale>) {
    %ptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x24x!tt.ptr<i8>, #packed>
    %x = tt.load %ptrs : tensor<64x24x!tt.ptr<i8>, #packed>
    // expected-error @+1 {{requires the full scaled axis to be register-consecutive within each thread}}
    %0 = amdg.scaled_upcast_fp6 %x scale %s {axis = 1 : i32, ebits = 3 : i32} : tensor<64x24xi8, #packed>, tensor<64x1xi8, #scale> -> tensor<64x32xf16, #out_bad>
    tt.return
  }
}

// -----

#packed = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = [], inputRadices = {register = [2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 24]}>
#out = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale_bad = #ttg.linear<{register = [], lane = [[2, 0], [1, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @fp6_bad_scale_lane(%xptr: !tt.ptr<i8>, %s: tensor<64x1xi8, #scale_bad>) {
    %ptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x24x!tt.ptr<i8>, #packed>
    %x = tt.load %ptrs : tensor<64x24x!tt.ptr<i8>, #packed>
    // expected-error @+1 {{scale encoding is not compatible with the inferred FP6 scale layout}}
    %0 = amdg.scaled_upcast_fp6 %x scale %s {axis = 1 : i32, ebits = 2 : i32} : tensor<64x24xi8, #packed>, tensor<64x1xi8, #scale_bad> -> tensor<64x32xbf16, #out>
    tt.return
  }
}

// -----

#packed = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [[64, 0]], block = [], inputRadices = {register = [2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2], block = []}, outDimSizes = [128, 24]}>
#out = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [64, 1], warpsPerCTA = [2, 1], order = [1, 0]}>
#scale_bad = #ttg.linear<{register = [], lane = [[64, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [[1, 0]], block = []}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @fp6_bad_scale_warp(%xptr: !tt.ptr<i8>, %s: tensor<128x1xi8, #scale_bad>) {
    %ptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<128x24x!tt.ptr<i8>, #packed>
    %x = tt.load %ptrs : tensor<128x24x!tt.ptr<i8>, #packed>
    // expected-error @+1 {{scale encoding is not compatible with the inferred FP6 scale layout}}
    %0 = amdg.scaled_upcast_fp6 %x scale %s {axis = 1 : i32, ebits = 2 : i32} : tensor<128x24xi8, #packed>, tensor<128x1xi8, #scale_bad> -> tensor<128x32xbf16, #out>
    tt.return
  }
}

// -----

#packed = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 96]}>
#out = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale_bad = #ttg.linear<{register = [[0, 2], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = []}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @fp6_bad_scale_register(%xptr: !tt.ptr<i8>, %s: tensor<64x4xi8, #scale_bad>) {
    %ptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x96x!tt.ptr<i8>, #packed>
    %x = tt.load %ptrs : tensor<64x96x!tt.ptr<i8>, #packed>
    // expected-error @+1 {{scale encoding is not compatible with the inferred FP6 scale layout}}
    %0 = amdg.scaled_upcast_fp6 %x scale %s {axis = 1 : i32, ebits = 2 : i32} : tensor<64x96xi8, #packed>, tensor<64x4xi8, #scale_bad> -> tensor<64x128xbf16, #out>
    tt.return
  }
}

// -----

#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_cache_modifier_and_scope(%desc: !tt.tensordesc<32x64xf16, #shared>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{a cache modifier can't be combined with a cache policy or scope}}
    %0 = amdg.async_tdm_copy_global_to_local %desc into %buf {cache = 2 : i32, scope = 1 : i32} : !tt.tensordesc<32x64xf16, #shared> -> !ttg.memdesc<32x64xf16, #shared, #smem, mutable>
    tt.return
  }

  tt.func @tdm_store_last_use(%desc: !tt.tensordesc<32x64xf16, #shared>, %buf: !ttg.memdesc<32x64xf16, #shared, #smem, mutable>) {
    // expected-error @+1 {{the last_use temporal hint is only valid for loads}}
    %0 = amdg.async_tdm_copy_local_to_global %desc from %buf {cachePolicy = #amdg.cache_policy_gfx12<temporal = last_use>} : !ttg.memdesc<32x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<32x64xf16, #shared>
    tt.return
  }

  tt.func @tdm_gather_last_use_sys_scope(%desc: !tt.tensordesc<8x64xf16, #shared>, %buf: !ttg.memdesc<8x64xf16, #shared, #smem, mutable>, %indices: tensor<8xi32>) {
    // expected-error @+1 {{the last_use temporal hint can't be combined with the sys scope}}
    %0 = amdg.async_tdm_gather %desc[%indices] to %buf {cachePolicy = #amdg.cache_policy_gfx12<temporal = last_use>, scope = 3 : i32} : tensor<8xi32>, !ttg.memdesc<8x64xf16, #shared, #smem, mutable> -> !tt.tensordesc<8x64xf16, #shared>
    tt.return
  }

  tt.func @async_copy_local_to_global_cache_modifier_and_scope(%buf: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, %ptrs: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    // expected-error @+1 {{a cache modifier can't be combined with scope}}
    %0 = amdg.async_copy_local_to_global %buf, %ptrs cachePolicy = #tt.cache_policy<cache_modifier = cg, eviction_policy = evict_normal> {scope = 1 : i32} : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [1, 64]}>
#alloc = #ttg.padded_shared<[64:+8] {order = [0], shape = [64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_load_unit_pipeline(%desc: !tt.tensordesc<1x64xf16, #desc>, %dst: !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>) {
    // expected-error @+1 {{TDM buffer must not have an unsliced pipeline dimension}}
    amdg.async_tdm_copy_global_to_local %desc into %dst : !tt.tensordesc<1x64xf16, #desc> -> !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>
    tt.return
  }
  tt.func @tdm_fused_load_unit_pipeline(%desc: !tt.tensordesc<1x64xf16, #desc>, %dst: !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>, %other: !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>) {
    // expected-error @+1 {{TDM buffer must not have an unsliced pipeline dimension}}
    amdg.async_tdm_fused_copy_global_to_local %desc, %desc into %dst, %other {warp_used_hints = array<i32: 3, 12>} : !tt.tensordesc<1x64xf16, #desc>, !tt.tensordesc<1x64xf16, #desc> -> !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>, !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>
    tt.return
  }
  tt.func @tdm_store_unit_pipeline(%desc: !tt.tensordesc<1x64xf16, #desc>, %src: !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>) {
    // expected-error @+1 {{TDM buffer must not have an unsliced pipeline dimension}}
    amdg.async_tdm_copy_local_to_global %desc from %src : !ttg.memdesc<1x64xf16, #alloc, #smem, mutable> -> !tt.tensordesc<1x64xf16, #desc>
    tt.return
  }
  tt.func @tdm_store_unit_pipeline_no_descriptor_layout(%desc: !tt.tensordesc<1x64xf16>, %src: !ttg.memdesc<1x64xf16, #alloc, #smem, mutable>) {
    // expected-error @+1 {{TDM buffer must not have an unsliced pipeline dimension}}
    amdg.async_tdm_copy_local_to_global %desc from %src : !ttg.memdesc<1x64xf16, #alloc, #smem, mutable> -> !tt.tensordesc<1x64xf16>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [128, 64]}>
#alloc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [256, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_padded_row_subview_inconsistent_padding(%desc: !tt.tensordesc<128x64xf16, #desc>, %src: !ttg.memdesc<128x64xf16, #alloc, #smem, mutable, 256x64>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_copy_local_to_global %desc from %src : !ttg.memdesc<128x64xf16, #alloc, #smem, mutable, 256x64> -> !tt.tensordesc<128x64xf16, #desc>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[64:+8] {order = [0, 1], shape = [128, 64]}>
#alloc = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [256, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_padded_row_subview_inconsistent_order(%desc: !tt.tensordesc<128x64xf16, #desc>, %src: !ttg.memdesc<128x64xf16, #alloc, #smem, mutable, 256x64>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_copy_local_to_global %desc from %src : !ttg.memdesc<128x64xf16, #alloc, #smem, mutable, 256x64> -> !tt.tensordesc<128x64xf16, #desc>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[64:+8] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]], block = [[0, 32]]}>
#alloc = #ttg.padded_shared<[64:+8] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0], [64, 0]], block = [[128, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_padded_row_subview_inconsistent_cga(%desc: !tt.tensordesc<128x64xf16, #desc>, %src: !ttg.memdesc<128x64xf16, #alloc, #smem, mutable, 256x64>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_copy_local_to_global %desc from %src : !ttg.memdesc<128x64xf16, #alloc, #smem, mutable, 256x64> -> !tt.tensordesc<128x64xf16, #desc>
    tt.return
  }
}

// -----

#desc = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 32]}>
#alloc = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @tdm_store_padded_column_subview(%desc: !tt.tensordesc<64x32xf16, #desc>, %src: !ttg.memdesc<64x32xf16, #alloc, #smem, mutable, 64x64>) {
    // expected-error @+1 {{is inconsistent with the shared memory allocation layout}}
    amdg.async_tdm_copy_local_to_global %desc from %src : !ttg.memdesc<64x32xf16, #alloc, #smem, mutable, 64x64> -> !tt.tensordesc<64x32xf16, #desc>
    tt.return
  }
}

// -----

module {
  tt.func @extract_fields_wrong_rank(%desc: !tt.tensordesc<8x32xf32>) {
    // expected-error @+1 {{expected base, rank bounds, rank strides, and predicate for rank 1-5}}
    %fields:4 = amdg.extract_tensor_descriptor_fields %desc : !tt.tensordesc<8x32xf32> -> (!tt.ptr<f32>, i32, i64, i32)
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_load_all_lanes_acquire(%desc: !amdg.buffer_desc<i32>, %offsets: tensor<64xi32, #blocked>) {
    // expected-error @+1 {{load_all_lanes requires relaxed semantics}}
    %0 = amdg.buffer_atomic_load acquire, gpu, %desc[%offsets] {load_all_lanes = true} : !amdg.buffer_desc<i32> -> tensor<64xi32, #blocked>
    tt.return
  }
}
