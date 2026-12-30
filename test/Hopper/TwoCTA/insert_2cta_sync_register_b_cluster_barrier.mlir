// RUN: triton-opt %s --nvgpu-insert-2cta-sync | FileCheck %s

// A two_cta_register_b MMA whose barrier phase cannot be derived gets a cluster
// barrier. Its fence comes first, so the peer's B writes are visible when the
// leader issues.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

// CHECK-LABEL: @test_2cta_sync_register_b_cluster_barrier
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32, "ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32} {
  tt.func @test_2cta_sync_register_b_cluster_barrier(
      %a: !ttg.memdesc<128x64xf16, #shared, #smem>,
      %b: !ttg.memdesc<64x64xf16, #shared, #smem>,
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
          // CHECK: ttng.fence_async_shared {bCluster = true}
          // CHECK-NEXT: ttng.cluster_arrive
          // CHECK-NEXT: ttng.cluster_wait
          // CHECK-NEXT: ttng.tc_gen5_mma
          %tok = ttng.tc_gen5_mma %a, %b, %acc[%acc_tok], %true, %true {two_cta_register_b, two_ctas} :
            !ttg.memdesc<128x64xf16, #shared, #smem>,
            !ttg.memdesc<64x64xf16, #shared, #smem>,
            !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
        }
      }
    }
    tt.return
  }
}
