// RUN: triton-opt %s -split-input-file --nvgpu-insert-2cta-sync | FileCheck %s

// 2-CTA MMAs outside warp specialization. Each CTA waits only for its own TMA
// loads, but the leader's MMA also reads the peer CTA's tiles.

// A persistent GEMM pipelined by the default (non-Meta-WS) software
// pipeliner: both the peeled first MMA and the K-loop MMA get the remote
// arrive on the leader's barrier and the leader-only wait.

// CHECK-LABEL: @non_ws_persistent_gemm
// Two MMAs with a two-deep operand ring: four barriers at kernel entry.
// CHECK-COUNT-4: ttng.init_barrier %{{.*}}, 2
// CHECK: scf.for
// Peeled first K step.
// CHECK: ttng.wait_barrier
// CHECK: %[[RANK:.*]] = nvg.cluster_id
// CHECK: %[[LEADER:.*]] = arith.andi %[[RANK]], %c-2_i32
// CHECK: %[[REMOTE:.*]] = ttng.map_to_remote_buffer %[[BAR:.*]], %[[LEADER]]
// CHECK-NEXT: ttng.arrive_barrier %[[REMOTE]], 1
// CHECK: %[[IS_LEADER:.*]] = arith.cmpi eq
// CHECK-NEXT: ttng.wait_barrier %[[BAR]], %{{.*}}, %[[IS_LEADER]]
// CHECK-NEXT: ttng.tc_gen5_mma {{.*}}two_ctas
// K loop.
// CHECK: scf.for
// CHECK: %[[RANK2:.*]] = nvg.cluster_id
// CHECK: %[[LEADER2:.*]] = arith.andi %[[RANK2]], %c-2_i32
// CHECK: %[[REMOTE2:.*]] = ttng.map_to_remote_buffer %[[BAR2:.*]], %[[LEADER2]]
// CHECK-NEXT: ttng.arrive_barrier %[[REMOTE2]], 1
// CHECK: %[[IS_LEADER2:.*]] = arith.cmpi eq
// CHECK-NEXT: ttng.wait_barrier %[[BAR2]], %{{.*}}, %[[IS_LEADER2]]
// CHECK-NEXT: ttng.tc_gen5_mma {{.*}}two_ctas

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0]], block = []}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#shared2 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1, twoCTAs = true>
module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = false, "ttng.two-ctas" = true} {
  tt.func public @non_ws_persistent_gemm(%A: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %B: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %C: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %0 = ub.poison : !ttg.async.token
    %c6_i32 = arith.constant 6 : i32
    %c7_i32 = arith.constant 7 : i32
    %1 = ub.poison : !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
    %2 = ub.poison : !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    %3 = ub.poison : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %4 = ub.poison : i32
    %false = arith.constant false
    %c2_i32 = arith.constant 2 : i32
    %true = arith.constant true
    %c1_i64 = arith.constant 1 : i64
    %a_desc = arith.constant 512 : i64
    %c512_i32 = arith.constant 512 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c2048_i64 = arith.constant 2048 : i64
    %c16_i32 = arith.constant 16 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64_i32 = arith.constant 64 : i32
    %c256_i32 = arith.constant 256 : i32
    %c148_i32 = arith.constant 148 : i32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #linear>
    %a_desc_0 = tt.make_tensor_descriptor %A, [%c2048_i32, %c512_i32], [%a_desc, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<128x64xbf16, #shared>
    %b_desc = tt.make_tensor_descriptor %B, [%c512_i32, %c2048_i32], [%c2048_i64, %c1_i64] : !tt.ptr<bf16>, !tt.tensordesc<64x64xbf16, #shared>
    %c_desc = tt.make_tensor_descriptor %C, [%c2048_i32, %c2048_i32], [%c2048_i64, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<128x128xf32, #shared2>
    %5 = tt.get_program_id x : i32
    %b = nvg.cluster_id
    %b_1 = arith.remsi %b, %c2_i32 : i32
    %b_2 = arith.muli %b_1, %c64_i32 : i32
    %6 = ttg.local_alloc : () -> !ttg.memdesc<128x128xf32, #shared2, #smem, mutable>
    scf.for %tile_id = %5 to %c256_i32 step %c148_i32  : i32 {
      %pid_m = arith.remsi %tile_id, %c16_i32 : i32
      %pid_n = arith.divsi %tile_id, %c16_i32 : i32
      %a = arith.muli %pid_m, %c128_i32 : i32
      %b_3 = arith.muli %pid_n, %c128_i32 : i32
      %b_4 = arith.addi %b_3, %b_2 : i32
      %acc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_5 = arith.constant true
      ttng.tmem_store %cst, %acc, %acc_5 : tensor<128x128xf32, #linear> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      %acc_6 = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared1, #smem, mutable>
      %acc_7 = ttg.memdesc_index %acc_6[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.init_barrier %acc_7, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %acc_8 = ttg.memdesc_index %acc_6[%c1_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.init_barrier %acc_8, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %a_9 = ttg.local_alloc : () -> !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable>
      %b_10 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable>
      %acc_11 = ttg.local_alloc : () -> !ttg.memdesc<2x1xi64, #shared1, #smem, mutable>
      %acc_12 = ttg.memdesc_index %acc_11[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.init_barrier %acc_12, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %acc_13 = ttg.memdesc_index %acc_11[%c1_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.init_barrier %acc_13, 1 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %acc_14 = ttg.memdesc_index %acc_11[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.barrier_expect %acc_14, 24576, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %a_15 = ttg.memdesc_index %a_9[%c0_i32] : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
      ttng.async_tma_copy_global_to_local %a_desc_0[%a, %c0_i32] %a_15, %acc_14, %true : !tt.tensordesc<128x64xbf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
      %b_16 = ttg.memdesc_index %b_10[%c0_i32] : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      ttng.async_tma_copy_global_to_local %b_desc[%c0_i32, %b_4] %b_16, %acc_14, %true : !tt.tensordesc<64x64xbf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      %acc_17 = ttg.memdesc_index %acc_11[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.wait_barrier %acc_17, %c0_i32, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %b_18 = ttg.memdesc_index %b_10[%c0_i32] : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      %a_19 = ttg.memdesc_index %a_9[%c0_i32] : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
      %acc_20 = ttg.memdesc_index %acc_6[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.tc_gen5_mma %a_19, %b_18, %acc, %false, %true, %acc_20[%true] {is_async, two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %acc_21 = ttg.memdesc_index %acc_11[%c1_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.barrier_expect %acc_21, 24576, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %a_22 = ttg.memdesc_index %a_9[%c1_i32] : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
      ttng.async_tma_copy_global_to_local %a_desc_0[%a, %c64_i32] %a_22, %acc_21, %true : !tt.tensordesc<128x64xbf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
      %b_23 = ttg.memdesc_index %b_10[%c1_i32] : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      ttng.async_tma_copy_global_to_local %b_desc[%c64_i32, %b_4] %b_23, %acc_21, %true : !tt.tensordesc<64x64xbf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      %acc_24:10 = scf.for %acc_31 = %c0_i32 to %c7_i32 step %c1_i32 iter_args(%acc_32 = %0, %acc_33 = %c0_i32, %acc_34 = %c1_i32, %acc_35 = %c1_i32, %acc_36 = %c0_i32, %acc_37 = %c0_i32, %acc_38 = %acc_20, %acc_39 = %c0_i32, %a_40 = %a_19, %b_41 = %b_18) -> (!ttg.async.token, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared1, #smem, mutable>, i32, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>)  : i32 {
        %acc_42 = arith.cmpi slt, %acc_31, %c6_i32 : i32
        %acc_43 = arith.addi %acc_36, %c1_i32 : i32
        %acc_44 = arith.cmpi sge, %acc_43, %c2_i32 : i32
        %acc_45 = arith.select %acc_44, %c0_i32, %acc_43 : i32
        %acc_46 = arith.xori %acc_37, %c1_i32 : i32
        %acc_47 = arith.select %acc_44, %acc_46, %acc_37 : i32
        %acc_48 = ttg.memdesc_index %acc_11[%acc_45] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
        ttng.wait_barrier %acc_48, %acc_47, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
        %b_49 = ttg.memdesc_index %b_10[%acc_45] : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
        %a_50 = ttg.memdesc_index %a_9[%acc_45] : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
        %acc_51 = ttg.memdesc_index %acc_6[%acc_34] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
        ttng.tc_gen5_mma %a_50, %b_49, %acc, %true, %true, %acc_51[%true] {is_async, two_ctas} : !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>, !ttg.memdesc<1xi64, #shared1, #smem, mutable>
        ttng.wait_barrier %acc_38, %acc_39 deps %a_40, %b_41 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
        %acc_52 = arith.xori %acc_33, %c1_i32 : i32
        %acc_53 = arith.addi %acc_34, %c1_i32 : i32
        %acc_54 = arith.cmpi sge, %acc_53, %c2_i32 : i32
        %acc_55 = arith.select %acc_54, %c0_i32, %acc_53 : i32
        %acc_56 = arith.select %acc_54, %acc_52, %acc_33 : i32
        %acc_57 = arith.addi %acc_35, %c1_i32 : i32
        %acc_58 = arith.cmpi sge, %acc_57, %c2_i32 : i32
        %acc_59 = arith.select %acc_58, %c0_i32, %acc_57 : i32
        %acc_60 = arith.addi %acc_31, %c2_i32 : i32
        %a_61 = arith.muli %acc_60, %c64_i32 : i32
        %acc_62 = ttg.memdesc_index %acc_11[%acc_59] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
        ttng.barrier_expect %acc_62, 24576, %acc_42 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
        %a_63 = ttg.memdesc_index %a_9[%acc_59] : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
        ttng.async_tma_copy_global_to_local %a_desc_0[%a, %a_61] %a_63, %acc_62, %acc_42 : !tt.tensordesc<128x64xbf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>
        %b_64 = ttg.memdesc_index %b_10[%acc_59] : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
        ttng.async_tma_copy_global_to_local %b_desc[%a_61, %b_4] %b_64, %acc_62, %acc_42 : !tt.tensordesc<64x64xbf16, #shared>, !ttg.memdesc<1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
        scf.yield %0, %acc_56, %acc_55, %acc_59, %acc_45, %acc_47, %acc_51, %acc_33, %a_50, %b_49 : !ttg.async.token, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared1, #smem, mutable>, i32, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      }
      %acc_25:12 = scf.if %true -> (i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared1, #smem, mutable>, i32, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>) {
        ttng.wait_barrier %acc_24#6, %acc_24#7 deps %acc_24#8, %acc_24#9 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
        scf.yield %true, %acc_24#0, %4, %4, %4, %4, %4, %4, %3, %acc_24#1, %1, %2 : i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared1, #smem, mutable>, i32, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      } else {
        scf.yield %true, %acc_24#0, %acc_24#1, %acc_24#2, %acc_24#3, %acc_24#4, %acc_24#5, %c2_i32, %acc_24#6, %acc_24#7, %acc_24#8, %acc_24#9 : i1, !ttg.async.token, i32, i32, i32, i32, i32, i32, !ttg.memdesc<1xi64, #shared1, #smem, mutable>, i32, !ttg.memdesc<128x64xbf16, #shared, #smem, mutable>, !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
      }
      %acc_26 = ttg.memdesc_index %acc_11[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.inval_barrier %acc_26 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %acc_27 = ttg.memdesc_index %acc_11[%c1_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.inval_barrier %acc_27 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttg.local_dealloc %acc_11 : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable>
      ttg.local_dealloc %b_10 : !ttg.memdesc<2x64x64xbf16, #shared, #smem, mutable>
      ttg.local_dealloc %a_9 : !ttg.memdesc<2x128x64xbf16, #shared, #smem, mutable>
      %acc_28 = ttg.memdesc_index %acc_6[%c0_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.inval_barrier %acc_28 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      %acc_29 = ttg.memdesc_index %acc_6[%c1_i32] : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable> -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttng.inval_barrier %acc_29 : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
      ttg.local_dealloc %acc_6 : !ttg.memdesc<2x1xi64, #shared1, #smem, mutable>
      %acc_30 = ttng.tmem_load %acc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
      %7 = ttg.convert_layout %acc_30 : tensor<128x128xf32, #linear> -> tensor<128x128xf32, #blocked>
      ttng.async_tma_store_wait {pendings = 0 : i32, read_only}
      ttg.local_store %7, %6 : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #shared2, #smem, mutable>
      ttng.fence_async_shared {bCluster = false}
      ttng.async_tma_copy_local_to_global %c_desc[%a, %b_3] %6 : !tt.tensordesc<128x128xf32, #shared2>, !ttg.memdesc<128x128xf32, #shared2, #smem, mutable>
    }
    ttng.async_tma_store_wait {pendings = 0 : i32}
    ttg.local_dealloc %6 : !ttg.memdesc<128x128xf32, #shared2, #smem, mutable>
    tt.return
  }
}

// -----

// Tiles that skip the scf.if skip rendezvous the loop index still counts, so
// the barrier phase cannot be derived: use a cluster barrier.

// CHECK-LABEL: @non_ws_mma_loop_under_if

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @non_ws_mma_loop_under_if(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %k_tiles: i32, %num_tiles: i32, %m: i32) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    scf.for %tile = %c0_i32 to %num_tiles step %c1_i32 : i32 {
      %valid = arith.cmpi slt, %tile, %m : i32
      scf.if %valid {
        scf.for %k = %c0_i32 to %k_tiles step %c1_i32 : i32 {
          // CHECK-NOT: ttng.map_to_remote_buffer
          // CHECK: ttng.cluster_arrive
          // CHECK-NEXT: ttng.cluster_wait
          // CHECK-NEXT: ttng.tc_gen5_mma
          %tok = ttng.tc_gen5_mma %a, %b, %acc[%acc_tok], %true, %true {two_ctas} :
            !ttg.memdesc<128x64xf16, #shared, #smem>,
            !ttg.memdesc<64x128xf16, #shared1, #smem>,
            !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        }
      }
    }
    tt.return
  }
}

// -----

// A while loop has no trip count to scale the enclosing loop by: use a cluster
// barrier.

// CHECK-LABEL: @non_ws_while_in_loop

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @non_ws_while_in_loop(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %n: i32) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c3_i32 = arith.constant 3 : i32
    scf.for %o = %c0_i32 to %c3_i32 step %c1_i32 : i32 {
      %r = scf.while (%i = %c0_i32) : (i32) -> i32 {
        %cond = arith.cmpi slt, %i, %n : i32
        scf.condition(%cond) %i : i32
      } do {
      ^bb0(%j: i32):
        // CHECK-NOT: ttng.map_to_remote_buffer
        // CHECK: ttng.cluster_arrive
        // CHECK-NEXT: ttng.cluster_wait
        // CHECK-NEXT: ttng.tc_gen5_mma
        %tok = ttng.tc_gen5_mma %a, %b, %acc[%acc_tok], %true, %true {two_ctas} :
          !ttg.memdesc<128x64xf16, #shared, #smem>,
          !ttg.memdesc<64x128xf16, #shared1, #smem>,
          !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        %nx = arith.addi %j, %c1_i32 : i32
        scf.yield %nx : i32
      }
    }
    tt.return
  }
}

// -----

// The inner K loop's bound comes from the tile loop, outside the constant middle
// loop, so the K trip count changes from tile to tile and the barrier phase
// cannot be derived. Use a cluster barrier instead of a wrong phase.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  // CHECK-LABEL: @non_ws_varying_trip_bound_in_outer_loop
  // CHECK-NOT: ttng.map_to_remote_buffer
  // CHECK: ttng.cluster_arrive
  // CHECK-NEXT: ttng.cluster_wait
  // CHECK-NEXT: ttng.tc_gen5_mma
  tt.func @non_ws_varying_trip_bound_in_outer_loop(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x128xf16, #shared1, #smem>,
      %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
      %acc_tok: !ttg.async.token, %k_tiles: i32, %num_tiles: i32) {
    %true = arith.constant true
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    scf.for %tile = %c0_i32 to %num_tiles step %c1_i32 : i32 {
      %k_lo = arith.remui %tile, %c2_i32 : i32
      scf.for %sub = %c0_i32 to %c2_i32 step %c1_i32 : i32 {
        scf.for %k = %k_lo to %k_tiles step %c1_i32 : i32 {
          %tok = ttng.tc_gen5_mma %a, %b, %acc[%acc_tok], %true, %true {two_ctas} :
            !ttg.memdesc<128x64xf16, #shared, #smem>,
            !ttg.memdesc<64x128xf16, #shared1, #smem>,
            !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        }
      }
    }
    tt.return
  }
}
