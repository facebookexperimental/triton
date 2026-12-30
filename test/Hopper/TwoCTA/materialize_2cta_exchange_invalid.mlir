// RUN: triton-opt %s -split-input-file --nvgpu-materialize-2cta-exchange -verify-diagnostics

// The full barrier already expects two arrivals.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @barrier_already_expects_two() attributes {noinline = false} {
    %c0 = arith.constant 0 : i32
    %buffers = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %fulls = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %full = ttg.memdesc_index %fulls[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %full, 2 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %others = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %other = ttg.memdesc_index %others[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %other, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttg.warp_specialize(%buffers, %fulls, %others)
    default {
      ttg.warp_yield
    }
    partition0(%buffers0: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_0 = arith.constant 0 : i32
      %src = arith.constant dense<1.000000e+00> : tensor<128x64xf16, #blocked>
      // expected-error @+1 {{could not update the AutoWS full-barrier arrival count}}
      %gather = ttng.two_cta_peer_gather %src split_dim = 0 num_ctas = 2 : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #blocked>
      %buffer0 = ttg.memdesc_index %buffers0[%c0_0] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttg.local_store %gather, %buffer0 : tensor<128x64xf16, #blocked> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %other0 = ttg.memdesc_index %others0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %other0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %full0 = ttg.memdesc_index %fulls0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %full0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttg.warp_return
    }
    partition1(%buffers1: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_1 = arith.constant 0 : i32
      %buffer1 = ttg.memdesc_index %buffers1[%c0_1] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %full1 = ttg.memdesc_index %fulls1[%c0_1] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.wait_barrier %full1, %c0_1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %value = ttg.local_load %buffer1 : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
      ttg.warp_return
    } : (!ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

// The consumer reads the buffer without waiting, so no barrier can be matched.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.cluster-dim-x" = 2 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @consumer_does_not_wait() attributes {noinline = false} {
    %c0 = arith.constant 0 : i32
    %buffers = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %fulls = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %full = ttg.memdesc_index %fulls[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %others = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %other = ttg.memdesc_index %others[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %other, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttg.warp_specialize(%buffers, %fulls, %others)
    default {
      ttg.warp_yield
    }
    partition0(%buffers0: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_0 = arith.constant 0 : i32
      %src = arith.constant dense<1.000000e+00> : tensor<128x64xf16, #blocked>
      // expected-error @+1 {{expected exactly one single-count arrival on the full barrier the gather's consumers wait on}}
      %gather = ttng.two_cta_peer_gather %src split_dim = 0 num_ctas = 2 : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #blocked>
      %buffer0 = ttg.memdesc_index %buffers0[%c0_0] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttg.local_store %gather, %buffer0 : tensor<128x64xf16, #blocked> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %other0 = ttg.memdesc_index %others0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %other0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %full0 = ttg.memdesc_index %fulls0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %full0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttg.warp_return
    }
    partition1(%buffers1: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_1 = arith.constant 0 : i32
      %buffer1 = ttg.memdesc_index %buffers1[%c0_1] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %value = ttg.local_load %buffer1 : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
      ttg.warp_return
    } : (!ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) -> ()
    tt.return
  }
}

// -----

// The cluster holds two CTA pairs.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory

module attributes {"ttg.cluster-dim-x" = 4 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @two_pairs_in_cluster() attributes {noinline = false} {
    %c0 = arith.constant 0 : i32
    %buffers = ttg.local_alloc : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %fulls = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %full = ttg.memdesc_index %fulls[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %full, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %others = ttg.local_alloc : () -> !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>
    %other = ttg.memdesc_index %others[%c0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.init_barrier %other, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttg.warp_specialize(%buffers, %fulls, %others)
    default {
      ttg.warp_yield
    }
    partition0(%buffers0: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others0: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_0 = arith.constant 0 : i32
      %src = arith.constant dense<1.000000e+00> : tensor<128x64xf16, #blocked>
      // expected-error @+1 {{two-CTA peer exchange requires a cluster of exactly two CTAs, got 4}}
      %gather = ttng.two_cta_peer_gather %src split_dim = 0 num_ctas = 2 : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #blocked>
      %buffer0 = ttg.memdesc_index %buffers0[%c0_0] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttg.local_store %gather, %buffer0 : tensor<128x64xf16, #blocked> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %other0 = ttg.memdesc_index %others0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %other0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %full0 = ttg.memdesc_index %fulls0[%c0_0] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.arrive_barrier %full0, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttg.warp_return
    }
    partition1(%buffers1: !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, %fulls1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, %others1: !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) num_warps(4) {
      %c0_1 = arith.constant 0 : i32
      %buffer1 = ttg.memdesc_index %buffers1[%c0_1] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %full1 = ttg.memdesc_index %fulls1[%c0_1] : !ttg.memdesc<1x1xi64, #barrier, #smem, mutable> -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      ttng.wait_barrier %full1, %c0_1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      %value = ttg.local_load %buffer1 : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
      ttg.warp_return
    } : (!ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>, !ttg.memdesc<1x1xi64, #barrier, #smem, mutable>) -> ()
    tt.return
  }
}
