// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --allocate-shared-memory-nv -verify-diagnostics
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --allocate-shared-memory -verify-diagnostics

// Allocation rejects an NPOT shared memdesc smaller than its pow2 alloc shape.

#sw = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#rot = #ttg.amd_rotating_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#part = #ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #sw}>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @partitioned_96x64() {
    // expected-error @+1 {{NPOT shared memory descriptors are not yet supported}}
    %a = ttg.local_alloc : () -> !ttg.memdesc<96x64xf16, #part, #smem, mutable>
    tt.return
  }

  // The memdesc radix-2 check admits a pow2 view of it (a partitioned layout
  // has no dense NPOT form), so its view is rejected here too.
  tt.func public @partitioned_96x64_pow2_view(%v: !ttg.memdesc<32x64xf16, #part, #smem, mutable, 96x64>) {
    // expected-error @+1 {{NPOT shared memory descriptors are not yet supported}}
    %l = ttg.local_load %v : !ttg.memdesc<32x64xf16, #part, #smem, mutable, 96x64> -> tensor<32x64xf16, #blocked>
    tt.return
  }

  tt.func public @partitioned_128x64_pow2_view_control(%v: !ttg.memdesc<32x64xf16, #part, #smem, mutable, 128x64>) {
    %l = ttg.local_load %v : !ttg.memdesc<32x64xf16, #part, #smem, mutable, 128x64> -> tensor<32x64xf16, #blocked>
    tt.return
  }

  tt.func public @rotating_96x64_control() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<96x64xf16, #rot, #smem, mutable>
    tt.return
  }

  // The swizzled allocation holds the footprint of its layout.
  tt.func public @swizzled_96x64_control() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<96x64xf16, #sw, #smem, mutable>
    tt.return
  }
}
