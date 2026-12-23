// RUN: triton-opt -split-input-file --tlx-rewrite-local-alias %s -verify-diagnostics | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 2], warpsPerCTA = [4, 1], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
#bar_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>
#tmem1 = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>

// CHECK-DAG: #[[$SHARED:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$SHARED1:.*]] = #ttg.nvmma_shared<{swizzlingByteWidth = 64, transposed = false, elementBitWidth = 16}>
// CHECK-DAG: #[[$TMEM:.*]] = #ttng.tensor_memory_encoding<blockM = 64, blockN = 32, colStride = 1>

module attributes {tlx.has_explicit_local_mem_access = true, tlx.has_tlx_ops = true, tlx.has_warp_spec_ops = true, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @tcgen5_fa_kernel
  tt.func public @tcgen5_fa_kernel(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg3: i32 {tt.divisibility = 16 : i32}, %arg4: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg7: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    // CHECK: %[[$LOCAL_ALLOC:.*]] = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #[[$SHARED]], #smem, mutable>
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<1x16x32xf16, #shared1, #smem, mutable>
    // Unrelated NPOT allocations, such as barrier arrays, must not be sized by
    // storage-alias lowering merely because another allocation has aliases.
    %barriers = ttg.local_alloc : () -> !ttg.memdesc<3xi64, #bar_shared, #smem, mutable>

    // CHECK-NOT: tlx.local_alias
    // CHECK: ttg.memdesc_reinterpret %[[$LOCAL_ALLOC]] : !ttg.memdesc<1x64x16xf16, #[[$SHARED]], #smem, mutable> -> !ttg.memdesc<1x32x32xf16, #[[$SHARED1]], #smem, mutable>
    %2 = tlx.local_alias %0 : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>

    // CHECK: %[[$TMEM_ALLOC:.*]] = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x32xf32, #[[$TMEM]], #ttng.tensor_memory, mutable>
    %result = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable>

    // CHECK-NOT: tlx.local_alias
    // CHECK: ttg.memdesc_reinterpret %[[$TMEM_ALLOC]] : !ttg.memdesc<1x64x32xf32, #[[$TMEM]], #ttng.tensor_memory, mutable> -> !ttg.memdesc<1x64x32xf16, #[[$TMEM]], #ttng.tensor_memory, mutable>
    %result_0 = tlx.local_alias %result : !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable> -> !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>
    %result_1 = ttng.tmem_alloc : () -> !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>
    ttg.warp_specialize(%0, %result_0, %1, %2, %result_1, %result)
    default {
      ttg.warp_yield
    }
    partition0(%arg8: !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>, %arg9: !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>, %arg10: !ttg.memdesc<1x16x32xf16, #shared1, #smem, mutable>, %arg11: !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>, %arg12: !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>, %arg13: !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable>) num_warps(1) {
      %true = arith.constant true
      %false = arith.constant false
      %c0_i32 = arith.constant 0 : i32
      %3 = ttg.memdesc_index %arg8[%c0_i32] : !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x16xf16, #shared, #smem, mutable>
      %4 = ttg.memdesc_index %arg10[%c0_i32] : !ttg.memdesc<1x16x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<16x32xf16, #shared1, #smem, mutable>
      %5 = ttg.memdesc_index %arg9[%c0_i32] : !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x32xf32, #tmem, #ttng.tensor_memory, mutable>
      %6 = ttng.tc_gen5_mma %3, %4, %5[], %false, %true : !ttg.memdesc<64x16xf16, #shared, #smem, mutable>, !ttg.memdesc<16x32xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x32xf32, #tmem, #ttng.tensor_memory, mutable>
      %7 = ttg.memdesc_index %arg13[%c0_i32] : !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x32xf16, #tmem1, #ttng.tensor_memory, mutable>
      %8 = ttg.memdesc_index %arg11[%c0_i32] : !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable> -> !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>
      %9 = ttg.memdesc_index %arg12[%c0_i32] : !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x32xf32, #tmem, #ttng.tensor_memory, mutable>
      %10 = ttng.tc_gen5_mma %7, %8, %9[], %false, %true : !ttg.memdesc<64x32xf16, #tmem1, #ttng.tensor_memory, mutable>, !ttg.memdesc<32x32xf16, #shared1, #smem, mutable>, !ttg.memdesc<64x32xf32, #tmem, #ttng.tensor_memory, mutable>
      ttg.warp_return
    }
    partition1(%arg8: !ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>, %arg9: !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>, %arg10: !ttg.memdesc<1x16x32xf16, #shared1, #smem, mutable>, %arg11: !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>, %arg12: !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>, %arg13: !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable>) num_warps(4) {
      %true = arith.constant true
      %c0_i32 = arith.constant 0 : i32
      %3 = ttg.memdesc_index %arg9[%c0_i32] : !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x32xf32, #tmem, #ttng.tensor_memory, mutable>
      %result_2 = ttng.tmem_load %3 : !ttg.memdesc<64x32xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x32xf32, #blocked>
      %4 = ttg.convert_layout %result_2 : tensor<64x32xf32, #blocked> -> tensor<64x32xf32, #blocked1>
      %5 = arith.truncf %4 : tensor<64x32xf32, #blocked1> to tensor<64x32xf16, #blocked1>
      %6 = ttg.memdesc_index %arg13[%c0_i32] : !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable> -> !ttg.memdesc<64x32xf16, #tmem1, #ttng.tensor_memory, mutable>
      %7 = ttg.convert_layout %5 : tensor<64x32xf16, #blocked1> -> tensor<64x32xf16, #blocked>
      ttng.tmem_store %7, %6, %true : tensor<64x32xf16, #blocked> -> !ttg.memdesc<64x32xf16, #tmem1, #ttng.tensor_memory, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<1x64x16xf16, #shared, #smem, mutable>, !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1x16x32xf16, #shared1, #smem, mutable>, !ttg.memdesc<1x32x32xf16, #shared1, #smem, mutable>, !ttg.memdesc<1x64x32xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1x64x32xf16, #tmem1, #ttng.tensor_memory, mutable>) -> ()
    tt.return
  }
}

// -----

#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 64, colStride = 1>
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:103", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @unused_unresolved_tmem_alias
  tt.func @unused_unresolved_tmem_alias() {
    // CHECK: ttng.tmem_alloc
    // CHECK-NOT: tlx.local_alias
    // CHECK-NOT: tlx.dummy_tmem_layout
    // CHECK: tt.return
    %alloc = ttng.tmem_alloc : () -> !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable>
    %pad = tlx.local_alias %alloc : !ttg.memdesc<128x64xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<6x128x32xi8, #tlx.dummy_tmem_layout, #ttng.tensor_memory, mutable>
    tt.return
  }
}

// -----

// Explicit storage aliases may map a larger padded allocation through a
// smaller, differently padded multi-stage view. This models the V -> dS
// lifetime overlay used by the gfx950 Flash Attention backward bridge.
#v_shared = #ttg.padded_shared<[1024:+32] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [16, 0], [32, 0], [64, 0], [128, 0], [1, 0], [2, 0], [4, 0], [8, 0]], block = []}>
#ds_shared = #ttg.padded_shared<[128:+16] {offset = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8], [16, 0], [32, 0], [64, 0], [128, 0]], block = []}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @padded_multi_stage_alias
  tt.func @padded_multi_stage_alias() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1x256x128xbf16, #v_shared, #smem, mutable>
    // CHECK-NOT: tlx.local_alias
    // CHECK: ttg.memdesc_reinterpret
    // CHECK-SAME: !ttg.memdesc<1x256x128xbf16
    // CHECK-SAME: -> !ttg.memdesc<2x256x16xbf16
    %1 = tlx.local_alias %0 : !ttg.memdesc<1x256x128xbf16, #v_shared, #smem, mutable> -> !ttg.memdesc<2x256x16xbf16, #ds_shared, #smem, mutable>
    tt.return
  }
}

// -----

// A padded view can require more physical storage than an unpadded allocation
// with the same logical element count. The padded type must become the backing
// allocation; selecting by logical elements makes the alias impossible.
#plain_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#padded_shared = #ttg.padded_shared<[128:+16] {offset = [[0, 1], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8], [16, 0], [32, 0], [64, 0], [128, 0]], block = []}>
#smem = #ttg.shared_memory

// CHECK: #[[$PADDED_SPAN:.+]] = #ttg.padded_shared<[128:+16]
module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @padded_alias_chosen_by_physical_span
  tt.func @padded_alias_chosen_by_physical_span() {
    // CHECK: %[[BACKING:.*]] = ttg.local_alloc
    // CHECK-SAME: !ttg.memdesc<1x256x16xbf16, #[[$PADDED_SPAN]],
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1x256x16xbf16, #plain_shared, #smem, mutable>
    // CHECK-NOT: tlx.local_alias
    // CHECK: ttg.memdesc_reinterpret %[[BACKING]]
    // CHECK-SAME: -> !ttg.memdesc<1x256x16xbf16
    %1 = tlx.local_alias %0 : !ttg.memdesc<1x256x16xbf16, #plain_shared, #smem, mutable> -> !ttg.memdesc<1x256x16xbf16, #padded_shared, #smem, mutable>
    tt.return
  }
}

// -----

#inner_padded = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [32, 16]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner_padded}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @partitioned_alias
  tt.func @partitioned_alias() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<2x128x16xf16, #partitioned, #smem, mutable>
    // CHECK-NOT: tlx.local_alias
    // CHECK: ttg.memdesc_reinterpret
    // CHECK-SAME: tlx.storage_alias_view
    // CHECK-SAME: !ttg.memdesc<2x128x16xf16, [[ENC:#[^,]+]],
    // CHECK-SAME: -> !ttg.memdesc<2x128x16xbf16, [[ENC]],
    %1 = tlx.local_alias %0 : !ttg.memdesc<2x128x16xf16, #partitioned, #smem, mutable> -> !ttg.memdesc<2x128x16xbf16, #partitioned, #smem, mutable>
    tt.return
  }
}

// -----

// An alias with a different partition layout and element width becomes a view
// of the original allocation.
#a_piece = #ttg.padded_shared<[256:+16] {order = [2, 1, 0], shape = [2, 64, 128]}>
#a_partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 1, partitionLayout = #a_piece}>
#c_piece = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [64, 128]}>
#c_partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #c_piece}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @partitioned_alias_different_layouts
  tt.func @partitioned_alias_different_layouts() {
    // CHECK: %[[BACKING:.*]] = ttg.local_alloc : () -> !ttg.memdesc<4x2x128x128xi8, [[A_ENC:#[^,]+]],
    // CHECK-NOT: ttg.local_alloc
    %0 = ttg.local_alloc : () -> !ttg.memdesc<4x2x128x128xi8, #a_partitioned, #smem, mutable>
    // CHECK-NOT: tlx.local_alias
    // CHECK: ttg.memdesc_reinterpret %[[BACKING]] {tlx.storage_alias_view}
    // CHECK-SAME: !ttg.memdesc<4x2x128x128xi8, [[A_ENC]],
    // CHECK-SAME: -> !ttg.memdesc<4x128x128xbf16,
    %1 = tlx.local_alias %0 : !ttg.memdesc<4x2x128x128xi8, #a_partitioned, #smem, mutable> -> !ttg.memdesc<4x128x128xbf16, #c_partitioned, #smem, mutable>
    tt.return
  }
}

// -----

#inner_padded = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [32, 16]}>
#padded = #ttg.padded_shared<[128:+4] {order = [1, 0], shape = [128, 16]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner_padded}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @partitioned_alias_count_mismatch() {
    // expected-error @+1 {{TLXRewriteLocalAlias cannot alias buffers with different partition counts (1 and 2)}}
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1x128x16xf16, #partitioned, #smem, mutable>
    %1 = tlx.local_alias %0 : !ttg.memdesc<1x128x16xf16, #partitioned, #smem, mutable> -> !ttg.memdesc<1x128x16xf16, #padded, #smem, mutable>
    tt.return
  }
}

// -----

#inner = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#partitioned = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 2, partitionDim = 0, partitionLayout = #inner}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @partitioned_alias_swizzled_pieces() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<1x128x16xf16, #partitioned, #smem, mutable>
    // expected-error @+1 {{TLXRewriteLocalAlias can only alias a partitioned layout whose pieces are padded}}
    %1 = tlx.local_alias %0 : !ttg.memdesc<1x128x16xf16, #partitioned, #smem, mutable> -> !ttg.memdesc<1x128x16xbf16, #partitioned, #smem, mutable>
    tt.return
  }
}
