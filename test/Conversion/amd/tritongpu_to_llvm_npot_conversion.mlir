// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-amdgpu-shared-memory=arch=gfx950 --convert-triton-amdgpu-to-llvm="gfx-arch=gfx950" --convert-builtin-func-to-llvm | FileCheck %s

// Lane bits 0 and 1 swap within a wave64; the odd digit stays in registers,
// so each thread stores its three values.
#src = #ttg.linear<{register = [[64]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
#dst = #ttg.linear<{register = [[64]], lane = [[2], [1], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 0 : i32
  // CHECK-LABEL: llvm.func @wave_shuffle
  // CHECK-NOT: ptr<3>
  // CHECK-COUNT-3: rocdl.ds_bpermute
  // CHECK-NOT: {{ptr<3>|barrier}}
  // CHECK-COUNT-3: llvm.store {{.*}} : vector<1xi32>, !llvm.ptr<1>
  // CHECK-NEXT: llvm.return
  tt.func public @wave_shuffle(%p: !tt.ptr<i32>) {
    %r = tt.make_range {end = 192 : i32, start = 0 : i32} : tensor<192xi32, #src>
    %c = ttg.convert_layout %r : tensor<192xi32, #src> -> tensor<192xi32, #dst>
    %s = tt.splat %p : !tt.ptr<i32> -> tensor<192x!tt.ptr<i32>, #dst>
    tt.store %s, %c : tensor<192x!tt.ptr<i32>, #dst>
    tt.return
  }
}

// -----

// Destination register j holds source register 2j mod 11 (11 for j = 11).
#src = #ttg.linear<{register = [[1], [2], [256]], lane = [[4], [8], [16], [32], [64], [128]], warp = [], block = [], inputRadices = {register = [2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [768]}>
#dst = #ttg.linear<{register = [[2], [256], [1]], lane = [[4], [8], [16], [32], [64], [128]], warp = [], block = [], inputRadices = {register = [2, 3, 2], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [768]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 0 : i32
  // CHECK-LABEL: llvm.func @registers_i8
  // CHECK: %[[T0:.*]] = llvm.trunc %{{.*}} : i32 to i8
  // CHECK-NEXT: %[[T1:.*]] = llvm.trunc %{{.*}} : i32 to i8
  // CHECK-NEXT: %[[T2:.*]] = llvm.trunc %{{.*}} : i32 to i8
  // CHECK-NOT: {{ptr<3>|ds_bpermute|permlane}}
  // CHECK: llvm.insertelement %[[T0]]
  // CHECK-NEXT: llvm.store
  // CHECK-NEXT: llvm.insertelement %[[T2]]
  // CHECK-COUNT-4: llvm.insertelement
  // CHECK-NEXT: llvm.store
  // CHECK-NEXT: llvm.insertelement %[[T1]]
  tt.func public @registers_i8(%p: !tt.ptr<i8>) {
    %r = tt.make_range {end = 768 : i32, start = 0 : i32} : tensor<768xi32, #src>
    %t = arith.trunci %r : tensor<768xi32, #src> to tensor<768xi8, #src>
    %c = ttg.convert_layout %t : tensor<768xi8, #src> -> tensor<768xi8, #dst>
    %s = tt.splat %p : !tt.ptr<i8> -> tensor<768x!tt.ptr<i8>, #dst>
    tt.store %s, %c : tensor<768x!tt.ptr<i8>, #dst>
    tt.return
  }
}

// -----

// Register 1 moves to lane 32. Of each broadcast lane pair only lane bit 5 = 0
// stores, i1 takes a byte, and a wave barrier suffices. Swizzled odd tiles
// would take three LDS rounds to this one, so the scratch stays linear.
#src = #ttg.linear<{register = [[64], [32]], lane = [[1], [2], [4], [8], [16], [0]], warp = [], block = [], inputRadices = {register = [3, 2], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
#dst = #ttg.linear<{register = [[64]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 192 : i32
  // CHECK-LABEL: llvm.func @wave_shared_i1
  // CHECK: llvm.zext {{.*}} : i1 to i8
  // CHECK: %[[Q:.*]] = llvm.udiv %{{.*}}, %{{.*}} : i32
  // CHECK: %[[DIGIT:.*]] = llvm.urem %[[Q]], %{{.*}} : i32
  // CHECK: %[[OWNS:.*]] = llvm.icmp "eq" %[[DIGIT]], %{{.*}} : i32
  // CHECK: %[[PRED:.*]] = llvm.and %{{.*}}, %[[OWNS]] : i1
  // CHECK: llvm.cond_br %[[PRED]]
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT: llvm.store {{.*}} : i8, !llvm.ptr<3>
  // CHECK: rocdl.wave.barrier
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> i8
  // CHECK: llvm.trunc {{.*}} : i8 to i1
  tt.func public @wave_shared_i1(%p: !tt.ptr<i32>) {
    %r = tt.make_range {end = 192 : i32, start = 0 : i32} : tensor<192xi32, #src>
    %k = arith.constant 100 : i32
    %z = tt.splat %k : i32 -> tensor<192xi32, #src>
    %b = arith.cmpi slt, %r, %z : tensor<192xi32, #src>
    %c = ttg.convert_layout %b : tensor<192xi1, #src> -> tensor<192xi1, #dst>
    %e = arith.extui %c : tensor<192xi1, #dst> to tensor<192xi32, #dst>
    %s = tt.splat %p : !tt.ptr<i32> -> tensor<192x!tt.ptr<i32>, #dst>
    tt.store %s, %e : tensor<192x!tt.ptr<i32>, #dst>
    tt.return
  }
}

// -----

// The register run [1], [2] ends at the odd digit, so each thread moves its
// six 16-byte-aligned values as three two-element vectors.
#p = #ttg.linear<{register = [[1], [2]], lane = [[0], [0], [0], [0], [0], [0]], warp = [], block = [], inputRadices = {register = [2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [6]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @odd_digit_ends_vector
  // CHECK-COUNT-3: llvm.load {{.*}} -> vector<2xf32>
  // CHECK-COUNT-3: llvm.store {{.*}} : vector<2xf32>
  tt.func public @odd_digit_ends_vector(%p: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %q: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {end = 6 : i32, start = 0 : i32} : tensor<6xi32, #p>
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<6x!tt.ptr<f32>, #p>
    %a = tt.addptr %s, %r {tt.divisibility = dense<16> : tensor<1xi32>} : tensor<6x!tt.ptr<f32>, #p>, tensor<6xi32, #p>
    %v = tt.load %a : tensor<6x!tt.ptr<f32>, #p>
    %t = tt.splat %q : !tt.ptr<f32> -> tensor<6x!tt.ptr<f32>, #p>
    %b = tt.addptr %t, %r {tt.divisibility = dense<16> : tensor<1xi32>} : tensor<6x!tt.ptr<f32>, #p>, tensor<6xi32, #p>
    tt.store %b, %v : tensor<6x!tt.ptr<f32>, #p>
    tt.return
  }
}

// -----

// Register digit 1 broadcasts, so registers 3-5 repeat registers 0-2.
#p = #ttg.linear<{register = [[64], [0]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3, 2], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @broadcast_register_store
  // CHECK-COUNT-3: llvm.store {{.*}} : vector<1xi32>, !llvm.ptr<1>
  // CHECK-NOT: llvm.store
  // CHECK: llvm.return
  tt.func public @broadcast_register_store(%p: !tt.ptr<i32>) {
    %r = tt.make_range {end = 192 : i32, start = 0 : i32} : tensor<192xi32, #p>
    %s = tt.splat %p : !tt.ptr<i32> -> tensor<192x!tt.ptr<i32>, #p>
    %a = tt.addptr %s, %r : tensor<192x!tt.ptr<i32>, #p>, tensor<192xi32, #p>
    tt.store %a, %r : tensor<192x!tt.ptr<i32>, #p>
    tt.return
  }

  // CHECK-LABEL: llvm.func @broadcast_register_buffer_store
  // CHECK-COUNT-3: rocdl.raw.ptr.buffer.store
  // CHECK-NOT: rocdl.raw.ptr.buffer.store
  // CHECK: llvm.return
  tt.func public @broadcast_register_buffer_store(%p: !tt.ptr<i32>) {
    %r = tt.make_range {end = 192 : i32, start = 0 : i32} : tensor<192xi32, #p>
    amdg.buffer_store %r, %p[%r] : !tt.ptr<i32> -> tensor<192xi32, #p>
    tt.return
  }
}

// -----

// Warp bit 0 broadcasts, so a buffer store keeps one owner per element.
#p = #ttg.linear<{register = [[128]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[0], [64]], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [384]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @buffer_store_warp_broadcast
  // CHECK-DAG: %[[ONE:.*]] = llvm.mlir.constant(1 : i32)
  // CHECK-DAG: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
  // CHECK: %[[W:.*]] = rocdl.readfirstlane
  // CHECK: rocdl.make.buffer.rsrc
  // CHECK-NEXT: %[[BIT:.*]] = llvm.and %[[W]], %[[ONE]]
  // CHECK-NEXT: %[[OWN:.*]] = llvm.icmp "eq" %[[BIT]], %[[ZERO]]
  // CHECK-COUNT-3: llvm.select %[[OWN]]
  tt.func public @buffer_store_warp_broadcast(%p: !tt.ptr<i32>) {
    %v = tt.make_range {end = 384 : i32, start = 0 : i32} : tensor<384xi32, #p>
    amdg.buffer_store %v, %p[%v] : !tt.ptr<i32> -> tensor<384xi32, #p>
    tt.return
  }
}

// -----

// A stores 2 f32 per access (lane 0 steps by 2) and B loads 4 (odd register
// digit at 128); register counts differ, so no map. Linear scratch is
// conflict-free, so each round moves one odd value through it.
#src = #ttg.linear<{register = [[1], [128]], lane = [[2], [4], [8], [16], [32], [64]], warp = [], block = [], inputRadices = {register = [2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [384]}>
#dst = #ttg.linear<{register = [[1], [2], [128]], lane = [[4], [8], [16], [32], [64], [0]], warp = [], block = [], inputRadices = {register = [2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [384]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 512 : i32
  // CHECK-LABEL: llvm.func @wave_shared_vectorized
  // CHECK-NOT: !llvm.ptr<3>, i8
  // CHECK: llvm.store {{.*}} : vector<2xf32>, !llvm.ptr<3>
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: rocdl.wave.barrier
  // CHECK-NOT: llvm.store {{.*}} !llvm.ptr<3>
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xf32>
  // CHECK-NOT: !llvm.ptr<3> -> f32
  // CHECK: rocdl.wave.barrier
  // CHECK-COUNT-2: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xf32>
  // CHECK-NOT: !llvm.ptr<3> -> f32
  tt.func public @wave_shared_vectorized(%p: !tt.ptr<f32>) {
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<384x!tt.ptr<f32>, #src>
    %v = tt.load %s : tensor<384x!tt.ptr<f32>, #src>
    %c = ttg.convert_layout %v : tensor<384xf32, #src> -> tensor<384xf32, #dst>
    %d = tt.splat %p : !tt.ptr<f32> -> tensor<384x!tt.ptr<f32>, #dst>
    tt.store %d, %c : tensor<384x!tt.ptr<f32>, #dst>
    tt.return
  }
}

// -----

// The same move at 192: each odd tile fills one 64-bank row, so linear scratch
// is conflict-free and the 2-way gate keeps the tiles linear.
#src = #ttg.linear<{register = [[1], [64]], lane = [[2], [4], [8], [16], [32], [0]], warp = [], block = [], inputRadices = {register = [2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
#dst = #ttg.linear<{register = [[1], [2], [64]], lane = [[4], [8], [16], [32], [0], [0]], warp = [], block = [], inputRadices = {register = [2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @conflict_free_odd_tiles
  // CHECK-NOT: !llvm.ptr<3>, i8
  // CHECK: llvm.store {{.*}} : vector<2xf32>, !llvm.ptr<3>
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xf32>
  // CHECK-NOT: !llvm.ptr<3>, i8
  // CHECK: llvm.return
  tt.func public @conflict_free_odd_tiles(%p: !tt.ptr<f32>) {
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #src>
    %v = tt.load %s : tensor<192x!tt.ptr<f32>, #src>
    %c = ttg.convert_layout %v : tensor<192xf32, #src> -> tensor<192xf32, #dst>
    %d = tt.splat %p : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #dst>
    tt.store %d, %c : tensor<192x!tt.ptr<f32>, #dst>
    tt.return
  }
}

// -----

// No 192 layout keeps these registers. Of each broadcast lane pair only lane
// bit 5 = 0 stores, at row * 3 + column; every lane reloads after a barrier.
#b = #ttg.linear<{register = [[32, 0], [0, 1]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 0]], warp = [], block = [], inputRadices = {register = [2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 3]}>
#flat = #ttg.linear<{register = [[64]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [192]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 768 : i32
  // CHECK-LABEL: llvm.func @wave_moving_reshape
  // CHECK: %[[THREE:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK: %[[Q:.*]] = llvm.udiv %{{.*}}, %{{.*}} : i32
  // CHECK: %[[DIGIT:.*]] = llvm.urem %[[Q]], %{{.*}} : i32
  // CHECK: %[[OWNS:.*]] = llvm.icmp "eq" %[[DIGIT]], %{{.*}} : i32
  // CHECK: %[[PRED:.*]] = llvm.and %{{.*}}, %[[OWNS]] : i1
  // CHECK: llvm.mul %{{.*}}, %[[THREE]] : i32
  // CHECK: llvm.cond_br %[[PRED]]
  // CHECK-NEXT: ^bb1:
  // CHECK-NEXT: llvm.store {{.*}} : f32, !llvm.ptr<3>
  // CHECK: rocdl.s.barrier
  // CHECK-COUNT-3: llvm.load {{.*}} : !llvm.ptr<3> -> f32
  tt.func public @wave_moving_reshape(%p: !tt.ptr<f32>) {
    %s = tt.splat %p : !tt.ptr<f32> -> tensor<64x3x!tt.ptr<f32>, #b>
    %v = tt.load %s : tensor<64x3x!tt.ptr<f32>, #b>
    %r = tt.reshape %v : tensor<64x3xf32, #b> -> tensor<192xf32, #flat>
    %d = tt.splat %p : !tt.ptr<f32> -> tensor<192x!tt.ptr<f32>, #flat>
    tt.store %d, %r : tensor<192x!tt.ptr<f32>, #flat>
    tt.return
  }
}

// -----

// B arrives N-contiguous and #k, the 32x32x16 MFMA B operand at kWidth 8, is
// K-contiguous, so no dim keeps a vector on both sides. Each odd K tile moves
// like the pow2 convert below.
#b = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [64, 0]], lane = [[0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [192, 64]}>
#k = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [16, 0], [32, 0], [64, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [8, 0]], warp = [[0, 32], [0, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [192, 64]}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 8192 : i32
  // CHECK-LABEL: llvm.func @transpose_odd_tiles
  // CHECK-COUNT-8: llvm.store {{.*}} : vector<2xf16>, !llvm.ptr<3>
  // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK-COUNT-8: llvm.store {{.*}} : vector<2xf16>, !llvm.ptr<3>
  // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK-COUNT-8: llvm.store {{.*}} : vector<2xf16>, !llvm.ptr<3>
  // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK-NOT: !llvm.ptr<3>
  // CHECK: llvm.return
  tt.func public @transpose_odd_tiles(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<192x64x!tt.ptr<f16>, #b>
    %v = tt.load %s : tensor<192x64x!tt.ptr<f16>, #b>
    %c = ttg.convert_layout %v : tensor<192x64xf16, #b> -> tensor<192x64xf16, #k>
    %d = tt.splat %p : !tt.ptr<f16> -> tensor<192x64x!tt.ptr<f16>, #k>
    tt.store %d, %c : tensor<192x64x!tt.ptr<f16>, #k>
    tt.return
  }
}

// -----

#b = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 8192 : i32
  // CHECK-LABEL: llvm.func @transpose_pow2
  // CHECK-COUNT-8: llvm.store {{.*}} : vector<2xf16>, !llvm.ptr<3>
  // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK-NOT: !llvm.ptr<3>
  // CHECK: llvm.return
  tt.func public @transpose_pow2(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #b>
    %v = tt.load %s : tensor<64x64x!tt.ptr<f16>, #b>
    %c = ttg.convert_layout %v : tensor<64x64xf16, #b> -> tensor<64x64xf16, #dot>
    %d = tt.splat %p : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #dot>
    tt.store %d, %c : tensor<64x64x!tt.ptr<f16>, #dot>
    tt.return
  }
}

// -----

// The 16x16x32 MFMA A operand at kWidth 8 keeps A's K-contiguous vector. A
// linear scratch order puts 4 of a warp's 64-element rows in one 64-bank row
// for each b128 load, so its odd M tiles move swizzled.
#a = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [32, 0], [64, 0]], lane = [[0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [192, 64]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [16, 16, 32], isTransposed = true}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 4096 : i32
  // CHECK-LABEL: llvm.func @odd_tiles_same_order
  // CHECK-NOT: !llvm.ptr<3>, i8
  // CHECK: llvm.xor
  // CHECK: llvm.store {{.*}} : vector<8xf16>, !llvm.ptr<3>
  // CHECK-NOT: !llvm.ptr<3>, i8
  // CHECK: llvm.load {{.*}} : !llvm.ptr<3> -> vector<8xf16>
  // CHECK-NOT: !llvm.ptr<3>, i8
  // CHECK: llvm.return
  tt.func public @odd_tiles_same_order(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<192x64x!tt.ptr<f16>, #a>
    %v = tt.load %s : tensor<192x64x!tt.ptr<f16>, #a>
    %c = ttg.convert_layout %v : tensor<192x64xf16, #a> -> tensor<192x64xf16, #dot>
    %d = tt.splat %p : !tt.ptr<f16> -> tensor<192x64x!tt.ptr<f16>, #dot>
    tt.store %d, %c : tensor<192x64x!tt.ptr<f16>, #dot>
    tt.return
  }
}

// -----

// Both sides keep a K vector, so no transpose. A linear order would put 8 of
// a warp's rows in one LDS bank, so each odd K tile moves swizzled. A stores
// 4 f16; the dot loads all 8, since A's lane 0 is the dot's third K register.
#a = #ttg.linear<{register = [[0, 1], [0, 2], [0, 64]], lane = [[0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0]], warp = [[4, 0], [8, 0]], block = [], inputRadices = {register = [2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [16, 192]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [32, 32, 16], isTransposed = true}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK: module attributes {{.*}}ttg.shared = 2048 : i32
  // CHECK-LABEL: llvm.func @shared_odd_tiles
  // CHECK-NOT: !llvm.ptr<3>, f16
  // CHECK: llvm.store {{.*}} : vector<4xf16>, !llvm.ptr<3>
  // CHECK-COUNT-4: llvm.load {{.*}} : !llvm.ptr<3> -> vector<8xf16>
  // CHECK: llvm.store {{.*}} : vector<4xf16>, !llvm.ptr<3>
  // CHECK-COUNT-4: llvm.load {{.*}} : !llvm.ptr<3> -> vector<8xf16>
  // CHECK: llvm.store {{.*}} : vector<4xf16>, !llvm.ptr<3>
  // CHECK-COUNT-4: llvm.load {{.*}} : !llvm.ptr<3> -> vector<8xf16>
  // CHECK-NOT: !llvm.ptr<3>
  // CHECK: llvm.return
  tt.func public @shared_odd_tiles(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<16x192x!tt.ptr<f16>, #a>
    %v = tt.load %s : tensor<16x192x!tt.ptr<f16>, #a>
    %c = ttg.convert_layout %v : tensor<16x192xf16, #a> -> tensor<16x192xf16, #dot>
    %d = tt.splat %p : !tt.ptr<f16> -> tensor<16x192x!tt.ptr<f16>, #dot>
    tt.store %d, %c : tensor<16x192x!tt.ptr<f16>, #dot>
    tt.return
  }
}

// -----

// B arrives N-contiguous and #dot reads it K-contiguous: b128 loads of the
// widened odd K tiles conflict more than the unwidened swizzle, so the
// transpose keeps b64 stores and b64 loads.
#b = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [8, 0], [16, 0], [32, 0], [64, 0]], lane = [[0, 8], [0, 16], [0, 32], [0, 64], [0, 128], [1, 0]], warp = [[2, 0], [4, 0]], block = [], inputRadices = {register = [2, 2, 2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [192, 256]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 4], instrShape = [32, 32, 16], isTransposed = true}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @transpose_keeps_unwidened
  // CHECK-COUNT-16: llvm.store {{.*}} : vector<4xf16>, !llvm.ptr<3>
  // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<4xf16>
  // CHECK-NOT: !llvm.ptr<3> -> vector<8xf16>
  tt.func public @transpose_keeps_unwidened(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<192x256x!tt.ptr<f16>, #b>
    %v = tt.load %s : tensor<192x256x!tt.ptr<f16>, #b>
    %c = ttg.convert_layout %v : tensor<192x256xf16, #b> -> tensor<192x256xf16, #dot>
    %d = tt.splat %p : !tt.ptr<f16> -> tensor<192x256x!tt.ptr<f16>, #dot>
    tt.store %d, %c : tensor<192x256x!tt.ptr<f16>, #dot>
    tt.return
  }
}

// -----

// Control: a transpose whose unwidened plan (b16 stores, b32 loads) stays.
#b = #ttg.linear<{register = [[0, 1], [0, 2], [64, 0]], lane = [[0, 4], [0, 8], [0, 16], [1, 0], [2, 0], [4, 0]], warp = [[8, 0], [16, 0], [32, 0]], block = [], inputRadices = {register = [2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2, 2], block = []}, outDimSizes = [192, 32]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 2], instrShape = [32, 32, 16], isTransposed = true}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @transpose_plan_unchanged
  // CHECK-COUNT-4: llvm.store {{.*}} : vector<1xf16>, !llvm.ptr<3>
  // CHECK-COUNT-16: llvm.load {{.*}} : !llvm.ptr<3> -> vector<2xf16>
  // CHECK-NOT: !llvm.ptr<3> -> vector<{{[48]}}xf16>
  tt.func public @transpose_plan_unchanged(%p: !tt.ptr<f16>) {
    %s = tt.splat %p : !tt.ptr<f16> -> tensor<192x32x!tt.ptr<f16>, #b>
    %v = tt.load %s : tensor<192x32x!tt.ptr<f16>, #b>
    %c = ttg.convert_layout %v : tensor<192x32xf16, #b> -> tensor<192x32xf16, #dot>
    %d = tt.splat %p : !tt.ptr<f16> -> tensor<192x32x!tt.ptr<f16>, #dot>
    tt.store %d, %c : tensor<192x32x!tt.ptr<f16>, #dot>
    tt.return
  }
}

// -----

// The B operand of a 32x32x64 MFMA at K = 96, i8, kWidth 16: both sides keep a
// 16-byte K vector. Linear scratch is exactly 2-way on the b128 loads; the
// swizzle costs fewer LDS cycles, but a tile at most 2-way stays linear.
#b = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [8, 0], [32, 0]], lane = [[16, 0], [0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], warp = [[0, 32], [0, 64]], block = [], inputRadices = {register = [2, 2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [2, 2], block = []}, outDimSizes = [96, 128]}>
#mma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 64], isTransposed = true}>
#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 16}>
module attributes {"ttg.target" = "hip:gfx950", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @two_way_stays_linear
  // CHECK-NOT: llvm.getelementptr inbounds {{.*}} -> !llvm.ptr<3>, i8
  // CHECK: llvm.getelementptr %{{.*}} -> !llvm.ptr<3>, i8
  // CHECK-NEXT: llvm.store {{.*}} : vector<16xi8>, !llvm.ptr<3>
  // CHECK-NOT: llvm.getelementptr inbounds {{.*}} -> !llvm.ptr<3>, i8
  // CHECK: llvm.return
  tt.func public @two_way_stays_linear(%p: !tt.ptr<i8>) {
    %s = tt.splat %p : !tt.ptr<i8> -> tensor<96x128x!tt.ptr<i8>, #b>
    %v = tt.load %s : tensor<96x128x!tt.ptr<i8>, #b>
    %c = ttg.convert_layout %v : tensor<96x128xi8, #b> -> tensor<96x128xi8, #dot>
    %d = tt.splat %p : !tt.ptr<i8> -> tensor<96x128x!tt.ptr<i8>, #dot>
    tt.store %d, %c : tensor<96x128x!tt.ptr<i8>, #dot>
    tt.return
  }
}
