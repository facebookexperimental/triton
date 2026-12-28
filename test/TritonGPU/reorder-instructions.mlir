// RUN: triton-opt %s -split-input-file -tritongpu-reorder-instructions | FileCheck %s

// check that we don't hoist convert_layout above its operand definition.
// CHECK-LABEL: convert_cannot_hoist
//       CHECK:   %[[CVTS:.+]] = ttg.local_alloc
//       CHECK:   ttg.local_load %[[CVTS]]
//       CHECK:   tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @convert_cannot_hoist(%arg0: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %cst_0 = arith.constant dense<1.230000e+02> : tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %9 = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %10 = ttg.local_alloc %9 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %11 = ttg.local_load %10 : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %12 = tt.dot %11, %cst_0, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    %13 = ttg.convert_layout %12 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    tt.store %arg0, %13 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK-LABEL: no_move_alloc_for_scalar_src
//       CHECK: %{{.*}} = arith.constant 0.000000e+00 : f32
//       CHECK: %[[SPLAT:.*]] = tt.splat %{{.*}} : f32 -> tensor<32x32xf32, #blocked>
//       CHECK: ttg.async_wait {num = 0 : i32}
//       CHECK: ttg.local_alloc %[[SPLAT]] : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @no_move_alloc_for_scalar_src() {
    %cst = arith.constant 0.000000e+00 : f32
    %t = tt.splat %cst : f32 -> tensor<32x32xf32, #blocked>
    ttg.async_wait {num = 0 : i32}
    %alloc = ttg.local_alloc %t : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    tt.return
  }
}

// -----

// CHECK-LABEL: sink_convert_dealloc
//       CHECK: ttg.async_wait {num = 0 : i32}
//       CHECK: ttg.local_dealloc %0 : !ttg.memdesc<4x128x64xf16, #shared, #smem, mutable>
//       CHECK: ttg.local_dealloc %1 : !ttg.memdesc<4x128x64xf16, #shared, #smem, mutable>
//       CHECK: %3 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @sink_convert_dealloc(%arg0: tensor<32x32xf32, #blocked>) {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<4x128x64xf16, #shared, #smem, mutable>
    %1 = ttg.local_alloc : () -> !ttg.memdesc<4x128x64xf16, #shared, #smem, mutable>
    %2 = ttg.convert_layout %arg0 : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #blocked1>
    ttg.async_wait {num = 0 : i32}
    ttg.local_dealloc %0 : !ttg.memdesc<4x128x64xf16, #shared, #smem, mutable>
    ttg.local_dealloc %1 : !ttg.memdesc<4x128x64xf16, #shared, #smem, mutable>
    %3 = arith.addf %2, %2 : tensor<32x32xf32, #blocked1>
    tt.return
  }
}

// -----

// CHECK-LABEL: sink_convert_idx_1
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
//       CHECK: tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @sink_convert_idx_1(%arg0: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %B = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %BS = ttg.local_alloc %B : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %BD = ttg.local_load %BS : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %cst_0 = arith.constant dense<1.230000e+02> : tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %A = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %AS = ttg.local_alloc %A : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %AD = ttg.local_load %AS : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %12 = tt.dot %AD, %BD, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    %13 = ttg.convert_layout %12 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    tt.store %arg0, %13 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// CHECK-LABEL: sink_convert_idx_1_negative
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #{{.*}}, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
//       CHECK: ttng.arrive_barrier
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #{{.*}}, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
//       CHECK: tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#shared1 = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @sink_convert_idx_1_negative(%arg0: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %true = arith.constant true
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %B = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %BS = ttg.local_alloc %B : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %BD = ttg.local_load %BS : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %cst_0 = arith.constant dense<1.230000e+02> : tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %A = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %AS = ttg.local_alloc %A : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    ttng.arrive_barrier %bar, 2, %true : !ttg.memdesc<1xi64, #shared1, #smem, mutable>
    %AD = ttg.local_load %AS : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %12 = tt.dot %AD, %BD, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    %13 = ttg.convert_layout %12 : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #blocked>
    tt.store %arg0, %13 : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}

// -----

// check that we don't sink convert_layout if it has multi users
// CHECK-LABEL: convert_cannot_sink
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
//       CHECK: tt.dot
//       CHECK: ttg.local_load %{{.*}} : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
//       CHECK: tt.dot
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @convert_cannot_sink(%arg0: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %B = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %BS = ttg.local_alloc %B : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %BD = ttg.local_load %BS : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %A0 = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %AS0 = ttg.local_alloc %A0 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %AD0 = ttg.local_load %AS0 : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %12 = tt.dot %AD0, %BD, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    %A1 = tt.load %arg0 : tensor<32x32x!tt.ptr<f32>, #blocked>
    %AS1 = ttg.local_alloc %A1 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %AD1 = ttg.local_load %AS1 : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %13 = tt.dot %AD1, %BD, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#transposed = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#barrier = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @alloc_stays_after_completion_wait
  tt.func public @alloc_stays_after_completion_wait(%ptr: tensor<128x64x!tt.ptr<f16>, #blocked>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %true = arith.constant true
    %false = arith.constant false
    %bar = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    %acc = ttng.tmem_alloc : () -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    ttng.init_barrier %bar, 1 : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    // CHECK: %[[OUTER_VALUE:.*]] = tt.load
    %outer_value = tt.load %ptr : tensor<128x64x!tt.ptr<f16>, #blocked>
    // CHECK: scf.for
    scf.for %i = %c0 to %c2 step %c1 : i32 {
      // CHECK: %[[VALUE:.*]] = tt.load
      %value = tt.load %ptr : tensor<128x64x!tt.ptr<f16>, #blocked>
      %has_previous = arith.cmpi sgt, %i, %c0 : i32
      // CHECK: scf.if
      scf.if %has_previous {
        // CHECK: ttng.wait_barrier
        ttng.wait_barrier %bar, %c0, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
      }
      // Reuse this allocation only after the previous iteration's MMA finishes.
      // CHECK: %[[A:.*]] = ttg.local_alloc %[[VALUE]]
      %a = ttg.local_alloc %value : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      // Keep an allocation with a loop-invariant initializer inside the loop too.
      // CHECK: %[[B_STORAGE:.*]] = ttg.local_alloc %[[OUTER_VALUE]]
      %b_storage = ttg.local_alloc %outer_value : (tensor<128x64xf16, #blocked>) -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %b = ttg.memdesc_trans %b_storage {order = array<i32: 1, 0>} : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<64x128xf16, #transposed, #smem, mutable>
      // CHECK: ttng.tc_gen5_mma %[[A]],
      %mma = ttng.tc_gen5_mma %a, %b, %acc[], %false, %true : !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, !ttg.memdesc<64x128xf16, #transposed, #smem, mutable>, !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
      ttng.tc_gen5_commit %bar, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    }
    ttng.wait_barrier %bar, %c1, %true : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    ttng.inval_barrier %bar : !ttg.memdesc<1xi64, #barrier, #smem, mutable>
    tt.return
  }
}

// -----

// A load of a mutable buffer is not sunk into a loop past a write, a
// synchronization release, or a deallocation, wherever in the interval they
// sit. A load of an immutable buffer still sinks, and so does a mutable one
// whose loop only completes work its own region issued.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#mma = #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 8]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @no_sink_mutable_load_past_refill
  tt.func public @no_sink_mutable_load_past_refill(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>, %n: i32) -> tensor<32x32xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK-NEXT: ttg.async_copy_global_to_local
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: tt.dot %{{.*}}, %[[W]]
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<32x32x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #mma>) : i32 {
      %a = tt.load %ptr : tensor<32x32x!tt.ptr<f32>, #blocked>
      %ad = ttg.convert_layout %a : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %d = tt.dot %ad, %w, %acc, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
      scf.yield %d : tensor<32x32xf32, #mma>
    }
    tt.return %res : tensor<32x32xf32, #mma>
  }

  // CHECK-LABEL: @sink_immutable_load
  tt.func public @sink_immutable_load(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>, %n: i32) -> tensor<32x32xf32, #mma> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %b = tt.load %ptr : tensor<32x32x!tt.ptr<f32>, #blocked>
    %bs = ttg.local_alloc %b : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    // CHECK-NOT: ttg.local_load
    // CHECK: scf.for
    // CHECK: ttg.local_store
    // CHECK: tt.store
    // CHECK: ttg.local_load
    // CHECK: tt.dot
    %w = ttg.local_load %bs : !ttg.memdesc<32x32xf32, #shared, #smem> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #mma>) : i32 {
      %a = tt.load %ptr : tensor<32x32x!tt.ptr<f32>, #blocked>
      ttg.local_store %a, %buf : tensor<32x32xf32, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      tt.store %ptr, %a : tensor<32x32x!tt.ptr<f32>, #blocked>
      %ad = ttg.convert_layout %a : tensor<32x32xf32, #blocked> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
      %d = tt.dot %ad, %w, %acc, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
      scf.yield %d : tensor<32x32xf32, #mma>
    }
    tt.return %res : tensor<32x32xf32, #mma>
  }

  // CHECK-LABEL: @no_sink_mutable_load_in_loop_refill
  tt.func public @no_sink_mutable_load_in_loop_refill(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>, %n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: ttg.async_commit_group
    // CHECK: ttg.async_wait
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<32x32x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      %group = ttg.async_commit_group tokens %tok
      %wait = ttg.async_wait %group {num = 0 : i32}
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @no_sink_mutable_load_prior_loop_refill
  tt.func public @no_sink_mutable_load_prior_loop_refill(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>, %n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK: scf.for
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: ttg.async_wait
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<32x32x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      %group = ttg.async_commit_group tokens %tok
      %wait = ttg.async_wait %group {num = 0 : i32}
    }
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @no_sink_mutable_load_if_refill
  tt.func public @no_sink_mutable_load_if_refill(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>, %n: i32, %cond: i1) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK: scf.if
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: ttg.async_wait
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    scf.if %cond {
      %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<32x32x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      %group = ttg.async_commit_group tokens %tok
      %wait = ttg.async_wait %group {num = 0 : i32}
    }
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @no_sink_mutable_load_past_cta_barrier
  tt.func public @no_sink_mutable_load_past_cta_barrier(%n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK-NEXT: ttg.barrier local
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttg.barrier local
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @no_sink_mutable_load_past_dealloc
  tt.func public @no_sink_mutable_load_past_dealloc(%n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load %[[BUF:[^ ]*]]
    // CHECK-NEXT: ttg.local_dealloc %[[BUF]]
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttg.local_dealloc %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @sink_mutable_load_past_own_completions
  tt.func public @sink_mutable_load_past_own_completions(%n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK-NOT: ttg.local_load
    // CHECK: scf.for
    // CHECK: ttg.local_alloc
    // CHECK: ttg.local_load
    // CHECK: ttg.local_load
    // CHECK: arith.addf
    // CHECK: ttg.async_wait
    // CHECK: ttng.async_tma_store_wait
    // CHECK: ttng.warp_group_dot_wait
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %scratch = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      %s = ttg.local_load %scratch : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      %e = arith.addf %d, %s : tensor<32x32xf32, #blocked>
      %group = ttg.async_commit_group
      %wait = ttg.async_wait %group {num = 0 : i32}
      ttng.async_tma_store_wait {pendings = 0 : i32}
      %f = ttng.warp_group_dot_wait %e {pendings = 0 : i32} : tensor<32x32xf32, #blocked>
      scf.yield %f : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @no_move_dot_operand_past_refill_loop
  tt.func public @no_move_dot_operand_past_refill_loop(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>, %n: i32) -> tensor<32x32xf32, #mma> {
    // CHECK: %[[W:.*]] = ttg.local_load %{{.*}}{{.*}}opIdx = 1
    // CHECK: scf.for
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: ttg.async_wait
    // CHECK: ttg.local_load %{{.*}}{{.*}}opIdx = 0
    // CHECK-NOT: ttg.local_load
    // CHECK: tt.dot %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %abuf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    scf.for %i = %c0 to %n step %c1 : i32 {
      %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<32x32x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      %group = ttg.async_commit_group tokens %tok
      %wait = ttg.async_wait %group {num = 0 : i32}
    }
    %a = ttg.local_load %abuf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %d = tt.dot %a, %w, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    tt.return %d : tensor<32x32xf32, #mma>
  }

  // CHECK-LABEL: @no_move_dot_operand_past_dealloc
  tt.func public @no_move_dot_operand_past_dealloc() -> tensor<32x32xf32, #mma> {
    // CHECK: %[[W:.*]] = ttg.local_load %[[BUF:[^ ]*]]
    // CHECK-NEXT: ttg.local_dealloc %[[BUF]]
    // CHECK: ttg.local_load %{{.*}}{{.*}}opIdx = 0
    // CHECK-NOT: ttg.local_load
    // CHECK: tt.dot %{{.*}}, %[[W]]
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #mma>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %abuf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>>
    ttg.local_dealloc %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %a = ttg.local_load %abuf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>>
    %d = tt.dot %a, %w, %cst, inputPrecision = tf32 : tensor<32x32xf32, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>> * tensor<32x32xf32, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>> -> tensor<32x32xf32, #mma>
    tt.return %d : tensor<32x32xf32, #mma>
  }

  // CHECK-LABEL: @alloc_stays_after_async_waits
  tt.func public @alloc_stays_after_async_waits(%ptr: tensor<32x32x!tt.ptr<f32>, #blocked>) {
    // CHECK: ttg.async_copy_global_to_local
    // CHECK: %[[V:.*]] = tt.load
    // CHECK: ttg.async_wait
    // CHECK: ttg.local_alloc %[[V]]
    // CHECK: %[[V2:.*]] = tt.load
    // CHECK: ttng.async_tma_store_wait
    // CHECK: ttg.local_alloc %[[V2]]
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %tok = ttg.async_copy_global_to_local %ptr, %buf : tensor<32x32x!tt.ptr<f32>, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %group = ttg.async_commit_group tokens %tok
    %v = tt.load %ptr : tensor<32x32x!tt.ptr<f32>, #blocked>
    %wait = ttg.async_wait %group {num = 0 : i32}
    %a = ttg.local_alloc %v : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    %v2 = tt.load %ptr : tensor<32x32x!tt.ptr<f32>, #blocked>
    ttng.async_tma_store_wait {pendings = 0 : i32}
    %b = ttg.local_alloc %v2 : (tensor<32x32xf32, #blocked>) -> !ttg.memdesc<32x32xf32, #shared, #smem>
    tt.return
  }
}

// -----

// The consumer's own region doesn't contain the producer's write, so the
// named-barrier release has to block the sink on its own, exactly as an
// mbarrier arrive does. A cluster release is the same shape, with a peer CTA
// on the other side.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.total-num-warps" = 8 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @no_sink_mutable_load_past_named_barrier_handoff
  tt.func public @no_sink_mutable_load_past_named_barrier_handoff(%n: i32) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    ttg.warp_specialize(%buf, %n) attributes {warpGroupStartIds = array<i32: 4>}
    default {
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c256 = arith.constant 256 : i32
      %c6 = arith.constant 6 : i32
      %bar = ttng.user_named_barrier_id %c6 : i32
      %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
      // CHECK: default
      // CHECK: %[[W:.*]] = ttg.local_load
      // CHECK-NEXT: ttng.arrive_barrier_named
      // CHECK: scf.for
      // CHECK-NOT: ttg.local_load
      // CHECK: arith.addf %{{.*}}, %[[W]]
      // CHECK: partition0
      // CHECK: ttng.wait_barrier_named
      // CHECK: ttg.local_store
      %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
      ttng.arrive_barrier_named %bar, %c256 : !ttng.named_barrier_id, i32
      %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
        %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
        scf.yield %d : tensor<32x32xf32, #blocked>
      }
      ttg.warp_yield
    }
    partition0(%arg0: !ttg.memdesc<32x32xf32, #shared, #smem, mutable>, %end: i32) num_warps(4) {
      %c256 = arith.constant 256 : i32
      %c6 = arith.constant 6 : i32
      %bar = ttng.user_named_barrier_id %c6 : i32
      ttng.wait_barrier_named %bar, %c256 : !ttng.named_barrier_id, i32
      %cst = arith.constant dense<1.000000e+00> : tensor<32x32xf32, #blocked>
      ttg.local_store %cst, %arg0 : tensor<32x32xf32, #blocked> -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
      ttg.warp_return
    } : (!ttg.memdesc<32x32xf32, #shared, #smem, mutable>, i32) -> ()
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1], CGALayout = [[0, 0]]}>
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1], CGALayout = [[0, 0]]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 2 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @no_sink_mutable_load_past_cluster_release
  tt.func public @no_sink_mutable_load_past_cluster_release(%n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK-NEXT: ttng.cluster_arrive
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttng.cluster_arrive
    ttng.cluster_wait
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }

  // CHECK-LABEL: @no_sink_mutable_load_past_fence
  tt.func public @no_sink_mutable_load_past_fence(%n: i32) -> tensor<32x32xf32, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK-NEXT: ttng.fence_async_shared
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<32x32xf32, #shared, #smem, mutable>
    %w = ttg.local_load %buf : !ttg.memdesc<32x32xf32, #shared, #smem, mutable> -> tensor<32x32xf32, #blocked>
    ttng.fence_async_shared {bCluster = false}
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<32x32xf32, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<32x32xf32, #blocked>
      scf.yield %d : tensor<32x32xf32, #blocked>
    }
    tt.return %res : tensor<32x32xf32, #blocked>
  }
}

// -----

// A token wait that arrives on the empty barrier releases the producer, so
// it blocks where the same wait without a barrier doesn't.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @no_sink_mutable_load_past_token_release
  tt.func public @no_sink_mutable_load_past_token_release(%desc: !tt.tensordesc<128x64xf16, #shared>, %n: i32) -> tensor<128x64xf16, #blocked> {
    // CHECK: %[[W:.*]] = ttg.local_load
    // CHECK-NEXT: ttng.async_tma_store_token_wait
    // CHECK: scf.for
    // CHECK-NOT: ttg.local_load
    // CHECK: arith.addf %{{.*}}, %[[W]]
    %true = arith.constant true
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf16, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %staging = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %empty = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %staging : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    %w = ttg.local_load %buf : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
    ttng.async_tma_store_token_wait %tok, %empty[%true] : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<128x64xf16, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<128x64xf16, #blocked>
      scf.yield %d : tensor<128x64xf16, #blocked>
    }
    tt.return %res : tensor<128x64xf16, #blocked>
  }

  // CHECK-LABEL: @sink_mutable_load_past_plain_token_wait
  tt.func public @sink_mutable_load_past_plain_token_wait(%desc: !tt.tensordesc<128x64xf16, #shared>, %n: i32) -> tensor<128x64xf16, #blocked> {
    // CHECK: ttng.async_tma_store_token_wait
    // CHECK-NEXT: %{{.*}} = scf.for
    // CHECK: ttg.local_load
    // CHECK: arith.addf
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<128x64xf16, #blocked>
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %staging = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %staging : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    %w = ttg.local_load %buf : !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> tensor<128x64xf16, #blocked>
    ttng.async_tma_store_token_wait %tok : !ttg.async.token
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %cst) -> (tensor<128x64xf16, #blocked>) : i32 {
      %d = arith.addf %acc, %w : tensor<128x64xf16, #blocked>
      scf.yield %d : tensor<128x64xf16, #blocked>
    }
    tt.return %res : tensor<128x64xf16, #blocked>
  }
}
