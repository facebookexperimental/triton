// RUN: triton-opt %s -split-input-file --nvgpu-sink-broadcast | FileCheck %s

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 128]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: @sink_after_tmem_load
  tt.func @sink_after_tmem_load(%bias: tensor<1x256xf32, #linear>,
                                %acc: !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable>)
                                -> tensor<64x256xf32, #linear> {
    // CHECK: %[[LOAD:.*]] = ttng.tmem_load
    // CHECK-NEXT: %[[BCAST:.*]] = tt.broadcast %{{.*}} : tensor<1x256xf32, #linear> -> tensor<64x256xf32, #linear>
    // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[LOAD]], %[[BCAST]]
    %bcast = tt.broadcast %bias : tensor<1x256xf32, #linear> -> tensor<64x256xf32, #linear>
    %load = ttng.tmem_load %acc : !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x256xf32, #linear>
    %add = arith.addf %load, %bcast : tensor<64x256xf32, #linear>
    tt.return %add : tensor<64x256xf32, #linear>
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 128]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: @sink_broadcast_chain_through_descriptor_load
  tt.func @sink_broadcast_chain_through_descriptor_load(%bias_desc: !tt.tensordesc<1x256xf16>,
                                                        %acc: !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable>)
                                                        -> tensor<64x256xf32, #linear> {
    // CHECK: %[[TMEM:.*]] = ttng.tmem_load
    // CHECK-NEXT: %[[BIAS:.*]] = tt.descriptor_load
    // CHECK-NEXT: %[[EXT:.*]] = arith.extf %[[BIAS]]
    // CHECK-NEXT: %[[BCAST:.*]] = tt.broadcast %[[EXT]]
    // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[TMEM]], %[[BCAST]]
    %c0 = arith.constant 0 : i32
    %bias = tt.descriptor_load %bias_desc[%c0, %c0] : !tt.tensordesc<1x256xf16> -> tensor<1x256xf16>
    %bias_f32 = arith.extf %bias : tensor<1x256xf16> to tensor<1x256xf32>
    %bcast = tt.broadcast %bias_f32 : tensor<1x256xf32> -> tensor<64x256xf32, #linear>
    %load = ttng.tmem_load %acc : !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x256xf32, #linear>
    %add = arith.addf %load, %bcast : tensor<64x256xf32, #linear>
    tt.return %add : tensor<64x256xf32, #linear>
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 128]], warp = [[16, 0], [32, 0]], block = []}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: @sink_multiple_broadcast_operands
  tt.func @sink_multiple_broadcast_operands(%lhs: tensor<64x1xf32, #linear>,
                                            %rhs: tensor<1x256xf32, #linear>,
                                            %x: tensor<64x256xf32, #linear>)
                                            -> tensor<64x256xf32, #linear> {
    // CHECK: %[[PREP:.*]] = arith.mulf
    // CHECK-NEXT: %[[LHS:.*]] = tt.broadcast
    // CHECK-NEXT: %[[RHS:.*]] = tt.broadcast
    // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[LHS]], %[[RHS]]
    // CHECK-NEXT: %[[SUB:.*]] = arith.subf %[[ADD]], %[[PREP]]
    %lhs_bcast = tt.broadcast %lhs : tensor<64x1xf32, #linear> -> tensor<64x256xf32, #linear>
    %rhs_bcast = tt.broadcast %rhs : tensor<1x256xf32, #linear> -> tensor<64x256xf32, #linear>
    %prep = arith.mulf %x, %x : tensor<64x256xf32, #linear>
    %add = arith.addf %lhs_bcast, %rhs_bcast : tensor<64x256xf32, #linear>
    %sub = arith.subf %add, %prep : tensor<64x256xf32, #linear>
    tt.return %sub : tensor<64x256xf32, #linear>
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 128]], warp = [[16, 0], [32, 0]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 64, blockN = 256, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: @clone_for_shared_broadcast
  tt.func @clone_for_shared_broadcast(%bias: tensor<1x256xf32, #linear>,
                                      %x: tensor<64x256xf32, #linear>,
                                      %acc: !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable>)
                                      -> tensor<64x256xf32, #linear> {
    // CHECK: %[[CLONE:.*]] = tt.broadcast
    // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[CLONE]], %{{.*}}
    // CHECK: %[[LOAD:.*]] = ttng.tmem_load
    // CHECK-NEXT: %[[ORIG:.*]] = tt.broadcast
    // CHECK-NEXT: %[[MUL:.*]] = arith.mulf %[[LOAD]], %[[ORIG]]
    %bcast = tt.broadcast %bias : tensor<1x256xf32, #linear> -> tensor<64x256xf32, #linear>
    %add = arith.addf %bcast, %x : tensor<64x256xf32, #linear>
    %load = ttng.tmem_load %acc : !ttg.memdesc<64x256xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<64x256xf32, #linear>
    %mul = arith.mulf %load, %bcast : tensor<64x256xf32, #linear>
    %ret = arith.addf %add, %mul : tensor<64x256xf32, #linear>
    tt.return %ret : tensor<64x256xf32, #linear>
  }
}

// -----

#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 128]], warp = [[16, 0], [32, 0]], block = []}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: @do_not_sink_unary_op
  tt.func @do_not_sink_unary_op(%bias: tensor<1x256xf32, #linear>,
                                %x: tensor<64x256xf32, #linear>)
                                -> tensor<64x256xf32, #linear> {
    // CHECK: %[[BCAST:.*]] = tt.broadcast
    // CHECK-NEXT: %[[ABS:.*]] = math.absf %[[BCAST]]
    // CHECK-NEXT: %[[ADD:.*]] = arith.addf %[[ABS]], %{{.*}}
    %bcast = tt.broadcast %bias : tensor<1x256xf32, #linear> -> tensor<64x256xf32, #linear>
    %abs = math.absf %bcast : tensor<64x256xf32, #linear>
    %add = arith.addf %abs, %x : tensor<64x256xf32, #linear>
    tt.return %add : tensor<64x256xf32, #linear>
  }
}

// -----

// A per-row statistic load (one distinct value per thread; the register bases
// along the size-1 dimension only replicate it) stays above the accumulator
// read so it is issued early. Only its broadcast sinks to the user. A
// full-row load still sinks with its broadcast.
#linear = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]], warp = [[32, 0], [64, 0], [0, 64]], block = []}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:100"} {
  // CHECK-LABEL: @keep_small_load_early
  tt.func @keep_small_load_early(%row_ptrs: tensor<128x1x!tt.ptr<f32>, #linear>,
                                 %col_ptrs: tensor<1x128x!tt.ptr<f32>, #linear>,
                                 %acc: !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>)
                                 -> tensor<128x128xf32, #linear> {
    // CHECK: %[[ROW:.*]] = tt.load %{{.*}} : tensor<128x1x!tt.ptr<f32>, #linear>
    // CHECK-NEXT: %[[TMEM:.*]] = ttng.tmem_load
    // CHECK-NEXT: %[[RBCAST:.*]] = tt.broadcast %[[ROW]]
    // CHECK-NEXT: %[[MUL:.*]] = arith.mulf %[[TMEM]], %[[RBCAST]]
    // CHECK-NEXT: %[[COL:.*]] = tt.load %{{.*}} : tensor<1x128x!tt.ptr<f32>, #linear>
    // CHECK-NEXT: %[[CBCAST:.*]] = tt.broadcast %[[COL]]
    // CHECK-NEXT: arith.addf %[[MUL]], %[[CBCAST]]
    %row = tt.load %row_ptrs : tensor<128x1x!tt.ptr<f32>, #linear>
    %col = tt.load %col_ptrs : tensor<1x128x!tt.ptr<f32>, #linear>
    %row_bcast = tt.broadcast %row : tensor<128x1xf32, #linear> -> tensor<128x128xf32, #linear>
    %col_bcast = tt.broadcast %col : tensor<1x128xf32, #linear> -> tensor<128x128xf32, #linear>
    %load = ttng.tmem_load %acc : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #linear>
    %mul = arith.mulf %load, %row_bcast : tensor<128x128xf32, #linear>
    %add = arith.addf %mul, %col_bcast : tensor<128x128xf32, #linear>
    tt.return %add : tensor<128x128xf32, #linear>
  }
}

// -----

// The same rule on a Hopper wgmma accumulator layout, where a [128, 1] row
// statistic holds 4 distinct values per thread (replicated across the
// columns each thread owns).
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @keep_small_load_early_wgmma
  tt.func @keep_small_load_early_wgmma(%row_ptrs: tensor<128x1x!tt.ptr<f32>, #mma>,
                                       %x: tensor<128x128xf32, #mma>)
                                       -> tensor<128x128xf32, #mma> {
    // CHECK: %[[ROW:.*]] = tt.load %{{.*}} : tensor<128x1x!tt.ptr<f32>, #mma>
    // CHECK-NEXT: %[[SQ:.*]] = arith.mulf
    // CHECK-NEXT: %[[BCAST:.*]] = tt.broadcast %[[ROW]]
    // CHECK-NEXT: arith.mulf %[[SQ]], %[[BCAST]]
    %row = tt.load %row_ptrs : tensor<128x1x!tt.ptr<f32>, #mma>
    %bcast = tt.broadcast %row : tensor<128x1xf32, #mma> -> tensor<128x128xf32, #mma>
    %sq = arith.mulf %x, %x : tensor<128x128xf32, #mma>
    %r = arith.mulf %sq, %bcast : tensor<128x128xf32, #mma>
    tt.return %r : tensor<128x128xf32, #mma>
  }
}

// -----

// A [256, 1] row statistic on the same wgmma layout holds 8 distinct values
// per thread, more than the threshold, so the load still sinks with its
// broadcast.
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 128, 16]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90"} {
  // CHECK-LABEL: @sink_load_with_eight_values
  tt.func @sink_load_with_eight_values(%row_ptrs: tensor<256x1x!tt.ptr<f32>, #mma>,
                                       %x: tensor<256x128xf32, #mma>)
                                       -> tensor<256x128xf32, #mma> {
    // CHECK: %[[SQ:.*]] = arith.mulf
    // CHECK-NEXT: %[[ROW:.*]] = tt.load %{{.*}} : tensor<256x1x!tt.ptr<f32>, #mma>
    // CHECK-NEXT: %[[BCAST:.*]] = tt.broadcast %[[ROW]]
    // CHECK-NEXT: arith.mulf %[[SQ]], %[[BCAST]]
    %row = tt.load %row_ptrs : tensor<256x1x!tt.ptr<f32>, #mma>
    %bcast = tt.broadcast %row : tensor<256x1xf32, #mma> -> tensor<256x128xf32, #mma>
    %sq = arith.mulf %x, %x : tensor<256x128xf32, #mma>
    %r = arith.mulf %sq, %bcast : tensor<256x128xf32, #mma>
    tt.return %r : tensor<256x128xf32, #mma>
  }
}
