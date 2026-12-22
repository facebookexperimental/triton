// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -tritongpu-optimize-partition-warps -tritongpu-allocate-warp-groups | FileCheck %s

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 32]], warp = [[16, 0], [32, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [64, 192]}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
!acc = !ttg.memdesc<64x192xf32, #tmem, #ttng.tensor_memory, mutable, 64x256>
!out = !ttg.memdesc<64x192xf32, #shared, #ttg.shared_memory, mutable, 64x256>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_npot
  // CHECK: ttg.warp_specialize{{.*}}actualRegisters = array<i32: 240, 240, 24, 24, 24>{{.*}}requestedRegisters = array<i32: -1, 24, 24, 24>
  // CHECK: partition0({{.*}}) num_warps(4)
  // CHECK: ttng.tmem_load {{.*}} -> tensor<64x192xf32,
  tt.func public @load_npot(%acc: !acc, %out: !out) {
    ttg.warp_specialize(%acc, %out)
    default {
      ttg.warp_yield
    }
    partition0(%a: !acc, %o: !out) num_warps(4) {
      %v = ttng.tmem_load %a : !acc -> tensor<64x192xf32, #linear>
      ttg.local_store %v, %o : tensor<64x192xf32, #linear> -> !out
      ttg.warp_return
    }
    partition1(%a: !acc, %o: !out) num_warps(1) {
      ttg.warp_return
    }
    partition2(%a: !acc, %o: !out) num_warps(1) {
      ttg.warp_return
    } : (!acc, !out) -> ()
    tt.return
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 128]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
!acc = !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable>
!out = !ttg.memdesc<64x256xf32, #shared, #ttg.shared_memory, mutable>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @load_pow2
  // CHECK: ttg.warp_specialize{{.*}}actualRegisters = array<i32: 240, 240, 24, 24, 24>{{.*}}requestedRegisters = array<i32: -1, 24, 24, 24>
  // CHECK: partition0({{.*}}) num_warps(4)
  // CHECK: ttng.tmem_load {{.*}} -> tensor<64x256xf32,
  tt.func public @load_pow2(%acc: !acc, %out: !out) {
    ttg.warp_specialize(%acc, %out)
    default {
      ttg.warp_yield
    }
    partition0(%a: !acc, %o: !out) num_warps(4) {
      %v = ttng.tmem_load %a : !acc -> tensor<64x256xf32, #linear>
      ttg.local_store %v, %o : tensor<64x256xf32, #linear> -> !out
      ttg.warp_return
    }
    partition1(%a: !acc, %o: !out) num_warps(1) {
      ttg.warp_return
    }
    partition2(%a: !acc, %o: !out) num_warps(1) {
      ttg.warp_return
    } : (!acc, !out) -> ()
    tt.return
  }
}
