// RUN: triton-opt %s -split-input-file --nvgpu-test-tma-store-token-wait-reorder | FileCheck %s

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Single-buffered (K=1). One TMA copy in the loop. Counting 1 copy forward
// wraps to the next iteration's copy, so the wait lands at stage 1.
// CHECK-LABEL: single_buffer_k1
// CHECK: scf.for
// CHECK: ttg.local_store {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 2 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 0 : i32, loop.stage = 1 : i32
  tt.func public @single_buffer_k1(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %lb: index, %ub: index, %step: index) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 1 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 2 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// CLC keeps planned waits in the while body and drains the issuing task after
// the persistent scheduler exits.
// CHECK-LABEL: clc_while_rotation_and_drain
// CHECK: scf.while
// CHECK: %[[TOK0:.*]] = ttng.async_tma_copy_local_to_global
// CHECK: ttng.async_tma_store_token_wait %[[TOK0]]
// CHECK-SAME: planned_pending_count = 1
// CHECK-NEXT: ttg.local_store
// CHECK: %[[TOK1:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK1]]
// CHECK-SAME: planned_pending_count = 1
// CHECK: scf.yield
// CHECK: ttng.async_tma_store_wait {async_task_id = array<i32: 3>, pendings = 0 : i32}
  tt.func public @clc_while_rotation_and_drain(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>,
      %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %i: i32) {
    %true = arith.constant true
    %false = arith.constant false
    scf.while (%valid = %true) : (i1) -> () {
      scf.condition(%valid)
    } do {
      ttg.local_store %src0, %buf0 : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok0 {async_task_id = array<i32: 3>, can_rotate_by_buffer_count = 2 : i32, planned_pending_count = 1 : i32} : !ttg.async.token
      ttg.local_store %src1, %buf1 : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok1 {async_task_id = array<i32: 3>, can_rotate_by_buffer_count = 2 : i32, planned_pending_count = 1 : i32} : !ttg.async.token
      scf.yield %false : i1
    } attributes {ttg.clc_persistent}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// CLC barrierful waits move to just before the wait_barrier guarding the store
// that reuses their slot; the last two move after the last store.
// CHECK-LABEL: clc_while_barrierful_rotation
// CHECK: scf.while
// CHECK: ttng.wait_barrier %[[F0:[a-z0-9_]+]], %
// CHECK-NEXT: %[[T0:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.wait_barrier %[[F1:[a-z0-9_]+]], %
// CHECK-NEXT: %[[T1:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[T0]] , %{{.*}}[%{{.*}}]
// CHECK-NEXT: ttng.wait_barrier %[[F0]], %
// CHECK-NEXT: ttng.wait_barrier %{{.*}}, %
// CHECK-NEXT: %[[T2:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[T1]] , %{{.*}}[%{{.*}}]
// CHECK-NEXT: ttng.wait_barrier %[[F1]], %
// CHECK-NEXT: %[[T3:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[T2]] , %{{.*}}[%{{.*}}]
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[T3]] , %{{.*}}[%{{.*}}]
// CHECK-NEXT: scf.yield
  tt.func public @clc_while_barrierful_rotation(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %bufs: !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable>,
      %fulls: !ttg.memdesc<2x1xi64, #bar, #smem, mutable>,
      %empties: !ttg.memdesc<2x1xi64, #bar, #smem, mutable>,
      %bcast: !ttg.memdesc<1xi64, #bar, #smem, mutable>, %i: i32, %ph: i32) {
    %true = arith.constant true
    %false = arith.constant false
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    scf.while (%valid = %true) : (i1) -> () {
      scf.condition(%valid)
    } do {
      %buf0 = ttg.memdesc_index %bufs[%c0] : !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %buf1 = ttg.memdesc_index %bufs[%c1] : !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %full0 = ttg.memdesc_index %fulls[%c0] : !ttg.memdesc<2x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %full1 = ttg.memdesc_index %fulls[%c1] : !ttg.memdesc<2x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %empty0 = ttg.memdesc_index %empties[%c0] : !ttg.memdesc<2x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %empty1 = ttg.memdesc_index %empties[%c1] : !ttg.memdesc<2x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.wait_barrier %full0, %ph : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %t0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %t0, %empty0[%true] {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 2 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.wait_barrier %full1, %ph : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %t1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %t1, %empty1[%true] {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 2 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.wait_barrier %full0, %ph : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      // Not the guard of the reused slot.
      ttng.wait_barrier %bcast, %ph : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %t2 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %t2, %empty0[%true] {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 2 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
      ttng.wait_barrier %full1, %ph : !ttg.memdesc<1xi64, #bar, #smem, mutable>
      %t3 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %t3, %empty1[%true] {async_task_id = array<i32: 2>, can_rotate_by_buffer_count = 2 : i32} : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
      scf.yield %false : i1
    } attributes {ttg.clc_persistent}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// Dynamic-persistent loops must not acquire a CLC queue drain even if stale
// rotation metadata reaches this pass.
// CHECK-LABEL: dynamic_while_does_not_drain
// CHECK: scf.while
// CHECK: ttng.async_tma_store_token_wait
// CHECK: scf.yield
// CHECK-NEXT: }
// CHECK-NEXT: tt.return
  tt.func public @dynamic_while_does_not_drain(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %i: i32) {
    %true = arith.constant true
    %false = arith.constant false
    scf.while (%valid = %true) : (i1) -> () {
      scf.condition(%valid)
    } do {
      ttg.local_store %src, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {async_task_id = array<i32: 3>, can_rotate_by_buffer_count = 2 : i32, planned_pending_count = 1 : i32} : !ttg.async.token
      scf.yield %false : i1
    }
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 32}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// Production persistent FA has the dQ reduction loop nested inside the loop
// carrying tt.merge_epilogue_to_computation. The inner loop must still
// materialize TLX's wait_group(1) rotation and a final wait_group(0) drain.
// CHECK-LABEL: nested_dq_loop_inherits_merged_epilogue
// CHECK: scf.for
// CHECK: scf.for
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 1 : i32
// CHECK-NEXT: ttg.local_store
// CHECK-NEXT: {{.*}} = ttng.async_tma_reduce{{.*}}
// CHECK-NEXT: }
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 0 : i32
  tt.func public @nested_dq_loop_inherits_merged_epilogue(
      %desc: !tt.tensordesc<64x32xf32, #shared>,
      %src: tensor<64x32xf32>,
      %lb: index, %ub: index, %step: index, %i: i32,
      %buf: !ttg.memdesc<64x32xf32, #shared, #smem, mutable>) {
    scf.for %outer = %lb to %ub step %step {
      scf.for %inner = %lb to %ub step %step {
        ttg.local_store %src, %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<64x32xf32> -> !ttg.memdesc<64x32xf32, #shared, #smem, mutable>
        %tok = ttng.async_tma_reduce add, %desc[%i, %i] %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<64x32xf32, #shared>, !ttg.memdesc<64x32xf32, #shared, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 2 : i32, "planned_pending_count" = 1 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      } {"tt.scheduled_max_stage" = 1 : i32}
    } {"tt.merge_epilogue_to_computation"}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// A dQ-style four-subtile loop rotates over two staging slots. The wait for
// store 0 must use store 2 as its reuse point, not store 0 merely because both
// write equivalent slot-0 memdescs. Same-iteration rotation is also reflected
// in block order for merged epilogue loops that are not later pipelined.
// CHECK-LABEL: k2_four_stores_use_nearest_future_writer
// CHECK: scf.for
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 1 : i32
// CHECK: %[[TOK0:.*]] = ttng.async_tma_copy_local_to_global
// CHECK: ttng.async_tma_store_wait {{.*}}pendings = 1 : i32
// CHECK: %[[TOK1:.*]] = ttng.async_tma_copy_local_to_global
// CHECK: arith.addf
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK0]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[BUF0:[^ ]+]]
// CHECK: %[[TOK2:.*]] = ttng.async_tma_copy_local_to_global {{.*}} %[[BUF0]]
// CHECK: arith.addf
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK1]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[BUF1:[^ ]+]]
// CHECK: %[[TOK3:.*]] = ttng.async_tma_copy_local_to_global {{.*}} %[[BUF1]]
// CHECK: ttng.async_tma_store_wait {{.*}}pendings = 0 : i32
  tt.func public @k2_four_stores_use_nearest_future_writer(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index, %i: i32, %x: f32) {
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      %x1 = arith.addf %x, %x {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : f32
      ttg.local_store %src, %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok1 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      %x2 = arith.addf %x1, %x {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : f32
      ttg.local_store %src, %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok2 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok2 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      %x3 = arith.addf %x2, %x {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : f32
      ttg.local_store %src, %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok3 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok3 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
    } {"tt.merge_epilogue_to_computation", "tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// TMA wait_group is queue-wide. The final wait for dV can move across
// independent dK preparation and stop at dK's staging-buffer write.
// CHECK-LABEL: straight_line_wait_before_next_staging_buffer
// CHECK: %[[DVTOK:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: arith.addf
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[DVTOK]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[DKBUF:[^ ]+]]
// CHECK: %[[DKTOK:.*]] = ttng.async_tma_copy_local_to_global {{.*}} %[[DKBUF]]
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[DKTOK]]
  tt.func public @straight_line_wait_before_next_staging_buffer(
      %dv_desc: !tt.tensordesc<128x64xf16, #shared>,
      %dk_desc: !tt.tensordesc<128x64xf16, #shared>,
      %dv_src: tensor<128x64xf16>, %dk_src: tensor<128x64xf16>,
      %dv_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %dk_buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %i: i32, %x: f32) {
    ttg.local_store %dv_src, %dv_buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %dv_tok = ttng.async_tma_copy_local_to_global %dv_desc[%i, %i] %dv_buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %dv_tok : !ttg.async.token
    %y = arith.addf %x, %x : f32
    ttg.local_store %dk_src, %dk_buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %dk_tok = ttng.async_tma_copy_local_to_global %dk_desc[%i, %i] %dk_buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %dk_tok : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// A straight-line epilogue can overlap independent work with the first TMA
// store.  Delay its wait until immediately before the staging view is reused,
// while preserving the wait after the final store as a drain.
// CHECK-LABEL: straight_line_wait_before_staging_reuse
// CHECK: %[[TOK0:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: arith.addf
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK0]]
// CHECK-NEXT: ttg.local_store
// CHECK: %[[TOK1:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK1]]
  tt.func public @straight_line_wait_before_staging_reuse(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>,
      %buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %i: i32, %x: f32) {
    ttg.local_store %src0, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0 : !ttg.async.token
    %y = arith.addf %x, %x : f32
    ttg.local_store %src1, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Do not extend a queue-wide wait across a later TMA launch while looking for
// the first store's staging-buffer reuse point.
// CHECK-LABEL: straight_line_wait_does_not_cross_next_tma_launch
// CHECK: %[[TOK0:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK0]]
// CHECK-NEXT: %[[TOK1:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttg.local_store
  tt.func public @straight_line_wait_does_not_cross_next_tma_launch(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>, %i: i32) {
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0 : !ttg.async.token
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttg.local_store %src, %buf0 : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Dynamic views of the same allocation may alias. Stop at the first such
// writer instead of relying on structural equality and moving past it.
// CHECK-LABEL: straight_line_dynamic_views_may_alias
// CHECK: %[[TOK:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[SLOT1:.*]]
  tt.func public @straight_line_dynamic_views_may_alias(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %multi: !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable>,
      %i: i32, %j: i32) {
    %slot0 = ttg.memdesc_index %multi[%i] : !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %slot1 = ttg.memdesc_index %multi[%j] : !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok = ttng.async_tma_copy_local_to_global %desc[%i, %i] %slot0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok : !ttg.async.token
    ttg.local_store %src, %slot1 : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    ttg.local_store %src, %slot0 : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Two distinct memdesc block arguments are not provably disjoint; both may be
// views of one allocation. Stop at the scratch write instead of treating the
// arguments as separate allocations and moving the wait past it. Unlike
// straight_line_dynamic_views_may_alias, the two buffers share no base value,
// so only the allocation-based disjointness rule can block the move.
// CHECK-LABEL: straight_line_distinct_memdesc_args_may_alias
// CHECK: %[[TOK:.*]] = ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[SCRATCH:.*]]
  tt.func public @straight_line_distinct_memdesc_args_may_alias(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %scratch: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %i: i32) {
    ttg.local_store %src, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok : !ttg.async.token
    ttg.local_store %src, %scratch : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    ttg.local_store %src, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Double-buffered (K=2). One TMA copy at stage 1. Counting 2 copies forward
// wraps twice to the copy at stage 1 + 2*numStages = stage 3 (with numStages=1
// per wrap). Wait lands at stage 3.
// CHECK-LABEL: double_buffer_k2
// CHECK: scf.for
// CHECK: ttg.local_store {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 2 : i32, loop.stage = 1 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 0 : i32, loop.stage = 3 : i32
  tt.func public @double_buffer_k2(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %lb: index, %ub: index, %step: index) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf {"loop.stage" = 1 : i32, "loop.cluster" = 1 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 1 : i32, "loop.cluster" = 2 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 2 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Without can_rotate_by_buffer_count attribute → schedule stays unchanged.
// CHECK-LABEL: no_attribute_no_change
// CHECK: scf.for
// CHECK: ttng.async_tma_store_token_wait {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
  tt.func public @no_attribute_no_change(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %lb: index, %ub: index, %step: index) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// No SWP schedule on the loop → pass creates a basic schedule and still
// reorders. With K=1 and one copy, the wait wraps to stage 1.
// CHECK-LABEL: no_schedule_creates_basic
// CHECK: scf.for
// CHECK: ttg.local_store {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 0 : i32, loop.stage = 1 : i32
  tt.func public @no_schedule_creates_basic(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %lb: index, %ub: index, %step: index) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %c0 = arith.constant 0 : i32
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 1 : i32} : !ttg.async.token
    }
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Cross-partition case: after code partitioning the local_store ops are in a
// different partition. The loop body only has memdesc_index + tma_copy + wait.
// With K=1 and one copy, the wait wraps to stage 1.
// CHECK-LABEL: cross_partition_memdesc_index
// CHECK: scf.for
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 2 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 3 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 1 : i32, loop.stage = 1 : i32
  tt.func public @cross_partition_memdesc_index(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %multibuf: !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable>,
      %barrier: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index) {
    %c0 = arith.constant 0 : i32
    scf.for %iv = %lb to %ub step %step {
      %slot = ttg.memdesc_index %multibuf[%c0] {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.memdesc<2x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttng.wait_barrier %barrier, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %slot {"loop.stage" = 0 : i32, "loop.cluster" = 2 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 1 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 3 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// If K covers every TMA store in the loop, the next producer is in the next
// iteration. A wait_barrier before the producer is part of that wraparound
// interval and must be considered as the insertion target.
// CHECK-LABEL: wraparound_considers_barrier_before_producer
// CHECK: scf.for
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 2 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 0 : i32, loop.stage = 1 : i32
  tt.func public @wraparound_considers_barrier_before_producer(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %barrier: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index) {
    %c0 = arith.constant 0 : i32
    scf.for %iv = %lb to %ub step %step {
      ttng.wait_barrier %barrier, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %src {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 1 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 2 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Triple-buffered store staging with two TMA stores in the loop. For the
// second store, counting K=3 stores forward wraps to the first store, so its
// wait must be scheduled before the first store's wait_barrier.
// CHECK-LABEL: k3_two_stores_wraparound_uses_first_wait
// CHECK: scf.for
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 0 : i32, loop.stage = 2 : i32
// CHECK: ttng.wait_barrier
// CHECK: ttng.async_tma_copy_local_to_global
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 1 : i32, loop.stage = 3 : i32
  tt.func public @k3_two_stores_wraparound_uses_first_wait(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %src1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %bar0: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index) {
    %c0 = arith.constant 0 : i32
    %c64 = arith.constant 64 : i32
    scf.for %iv = %lb to %ub step %step {
      ttng.wait_barrier %bar0, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok0 = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %src0 {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 3 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 2 : i32} : !ttg.async.token
      ttng.wait_barrier %bar1, %c0 {"loop.stage" = 1 : i32, "loop.cluster" = 3 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%c0, %c64] %src1 {"loop.stage" = 1 : i32, "loop.cluster" = 4 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok1 {"can_rotate_by_buffer_count" = 3 : i32, "loop.stage" = 1 : i32, "loop.cluster" = 5 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Four TMA stores with K=3. The last three waits all wrap to earlier stores in
// the next iteration. They must be scheduled before the wrapped store's
// wait_barrier, not merely before the wrapped store.
// CHECK-LABEL: k3_four_stores_all_waits_wraparound
// CHECK: scf.for
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 1 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 2 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 12 : i32, loop.stage = 0 : i32
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 5 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 6 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 0 : i32, loop.stage = 1 : i32
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 9 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 10 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 4 : i32, loop.stage = 1 : i32
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 13 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 14 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 8 : i32, loop.stage = 1 : i32
  tt.func public @k3_four_stores_all_waits_wraparound(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %src1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %src2: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %src3: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %bar0: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %bar1: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %bar2: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %bar3: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index) {
    %c0 = arith.constant 0 : i32
    %c32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : i32
    %c96 = arith.constant 96 : i32
    scf.for %iv = %lb to %ub step %step {
      ttng.wait_barrier %bar0, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok0 = ttng.async_tma_copy_local_to_global %desc[%c0, %c0] %src0 {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 3 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 2 : i32} : !ttg.async.token
      ttng.wait_barrier %bar1, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 3 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%c0, %c32] %src1 {"loop.stage" = 0 : i32, "loop.cluster" = 4 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok1 {"can_rotate_by_buffer_count" = 3 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 5 : i32} : !ttg.async.token
      ttng.wait_barrier %bar2, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 6 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok2 = ttng.async_tma_copy_local_to_global %desc[%c0, %c64] %src2 {"loop.stage" = 0 : i32, "loop.cluster" = 7 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok2 {"can_rotate_by_buffer_count" = 3 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 8 : i32} : !ttg.async.token
      ttng.wait_barrier %bar3, %c0 {"loop.stage" = 0 : i32, "loop.cluster" = 9 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok3 = ttng.async_tma_copy_local_to_global %desc[%c0, %c96] %src3 {"loop.stage" = 0 : i32, "loop.cluster" = 10 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok3 {"can_rotate_by_buffer_count" = 3 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 11 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#barrier_shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Loop-carried token after an unrelated loop-carried value. The token wait
// should still trace to the yielded TMA store token and get rescheduled.
// CHECK-LABEL: loop_carried_token_with_dead_iter_arg
// CHECK: scf.for
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NOT: can_rotate_by_buffer_count
// CHECK-SAME: loop.cluster = 1 : i32, loop.stage = 1 : i32
// CHECK: ttng.wait_barrier {{.*}} {loop.cluster = 2 : i32, loop.stage = 0 : i32}
// CHECK: ttng.async_tma_copy_local_to_global {{.*}} {loop.cluster = 3 : i32, loop.stage = 0 : i32}
  tt.func public @loop_carried_token_with_dead_iter_arg(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %barrier: !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index, %i: i32) {
    %init_tok = ttng.async_tma_copy_local_to_global %desc[%i, %i] %src : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    %result:2 = scf.for %iv = %lb to %ub step %step iter_args(%dead = %i, %carried = %init_tok) -> (i32, !ttg.async.token) {
      ttng.async_tma_store_token_wait %carried {"can_rotate_by_buffer_count" = 1 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      ttng.wait_barrier %barrier, %i {"loop.stage" = 0 : i32, "loop.cluster" = 1 : i32} : !ttg.memdesc<1xi64, #barrier_shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%i, %i] %src {"loop.stage" = 0 : i32, "loop.cluster" = 2 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      scf.yield %dead, %tok : i32, !ttg.async.token
    } {"tt.scheduled_max_stage" = 1 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
// Outside a loop → pass doesn't touch it, attribute preserved.
// CHECK-LABEL: outside_loop_no_op
// CHECK: can_rotate_by_buffer_count
  tt.func public @outside_loop_no_op(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %i: i32) {
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %src0 : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 1 : i32} : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// Persistent epilogue with a two-slot staging ring (K=2) and a single-stage
// schedule. Stores 0 and 1 are reused by stores 2 and 3 in the same iteration.
// Stores 2 and 3 are reused by the next iteration's stores 0 and 1: instead of
// promoting the loop to two stages, their waits become queue-wide
// wait_group(1) before those staging writes, after the independent work at the
// top of the body, and the queue drains once after the loop.
// CHECK-LABEL: unpipelined_persistent_epilogue_k2
// CHECK: scf.for
// CHECK-NEXT: arith.addf
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 1 : i32
// CHECK-NEXT: ttg.local_store {{.*}}, %[[BUF0:[^ ]+]]
// CHECK-NEXT: %[[TOK0:.*]] = ttng.async_tma_copy_local_to_global {{.*}} %[[BUF0]]
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 1 : i32
// CHECK-NEXT: ttg.local_store {{.*}}, %[[BUF1:[^ ]+]]
// CHECK-NEXT: %[[TOK1:.*]] = ttng.async_tma_copy_local_to_global {{.*}} %[[BUF1]]
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK0]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[BUF0]]
// CHECK-NEXT: ttng.async_tma_copy_local_to_global {{.*}} %[[BUF0]]
// CHECK-NEXT: ttng.async_tma_store_token_wait %[[TOK1]]
// CHECK-NEXT: ttg.local_store {{.*}}, %[[BUF1]]
// CHECK-NEXT: ttng.async_tma_copy_local_to_global {{.*}} %[[BUF1]]
// CHECK-NEXT: } {tt.scheduled_max_stage = 0 : i32}
// CHECK-NEXT: ttng.async_tma_store_wait {pendings = 0 : i32}
// A one-slot ring (K=1) in the same kind of loop is left to the schedule.
// CHECK-LABEL: unpipelined_persistent_epilogue_k1_schedule_only
// CHECK: scf.for
// CHECK-NOT: ttng.async_tma_store_wait
// CHECK: ttng.async_tma_copy_local_to_global
// CHECK-NEXT: ttng.async_tma_store_token_wait
// CHECK-NEXT: } {tt.scheduled_max_stage = 1 : i32}
// CHECK-NOT: ttng.async_tma_store_wait
// CHECK: tt.return
  tt.func public @unpipelined_persistent_epilogue_k2(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index, %i: i32, %x: f32) {
    scf.for %iv = %lb to %ub step %step {
      %x0 = arith.addf %x, %x {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : f32
      ttg.local_store %src, %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      ttg.local_store %src, %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok1 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      ttg.local_store %src, %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok2 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok2 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      ttg.local_store %src, %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok3 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok3 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 0 : i32}
    tt.return
  }
  tt.func public @unpipelined_persistent_epilogue_k1_schedule_only(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index, %i: i32) {
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok {"can_rotate_by_buffer_count" = 1 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 0 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// Both staging writes come before both stores. Only one store separates the
// first slot's store from its next write and none separates the second, so the
// materialized waits must be wait_group(1) and wait_group(0), not K-1 for both.
// CHECK-LABEL: unpipelined_epilogue_hoisted_writers
// CHECK: scf.for
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 1 : i32
// CHECK-NEXT: ttg.local_store {{.*}}, %[[A0:[^ ]+]]
// CHECK-NEXT: ttng.async_tma_store_wait {{.*}}pendings = 0 : i32
// CHECK-NEXT: ttg.local_store {{.*}}, %[[A1:[^ ]+]]
// CHECK-NEXT: ttng.async_tma_copy_local_to_global {{.*}} %[[A0]]
// CHECK-NEXT: ttng.async_tma_copy_local_to_global {{.*}} %[[A1]]
// CHECK-NEXT: } {tt.scheduled_max_stage = 0 : i32}
// CHECK-NEXT: ttng.async_tma_store_wait {pendings = 0 : i32}
  tt.func public @unpipelined_epilogue_hoisted_writers(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %lb: index, %ub: index, %step: index, %i: i32) {
    %a0 = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %a1 = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    scf.for %iv = %lb to %ub step %step {
      ttg.local_store %src, %a0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      ttg.local_store %src, %a1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
      %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %a0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %a1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
      ttng.async_tma_store_token_wait %tok1 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
    } {"tt.scheduled_max_stage" = 0 : i32}
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// A single-stage K=2 loop nested in another loop is not materialized: that
// would drain the queue after every run of the inner loop. It keeps the
// schedule-only rotation and the single drain after the outer loop.
// CHECK-LABEL: nested_single_stage_k2_schedule_only
// CHECK: scf.for
// CHECK: scf.for
// CHECK: ttng.async_tma_store_token_wait
// CHECK: } {tt.scheduled_max_stage = 1 : i32}
// CHECK-NOT: ttng.async_tma_store_wait {pendings = 0 : i32}
// CHECK: }
// CHECK-NEXT: ttng.async_tma_store_wait {pendings = 0 : i32}
  tt.func public @nested_single_stage_k2_schedule_only(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src: tensor<128x64xf16>,
      %buf0: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %buf1: !ttg.memdesc<128x64xf16, #shared, #smem, mutable>,
      %lb: index, %ub: index, %step: index, %i: i32) {
    scf.for %ov = %lb to %ub step %step {
      scf.for %iv = %lb to %ub step %step {
        ttg.local_store %src, %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
        %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf0 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %tok0 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
        ttg.local_store %src, %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
        %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf1 {"loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
        ttng.async_tma_store_token_wait %tok1 {"can_rotate_by_buffer_count" = 2 : i32, "loop.stage" = 0 : i32, "loop.cluster" = 0 : i32} : !ttg.async.token
      } {"tt.scheduled_max_stage" = 0 : i32}
    }
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// A wait that also arrives on a barrier keeps its place: delaying it to the
// next staging write would hold that release past the unrelated wait_barrier.
// CHECK-LABEL: straight_line_barrierful_wait_stays_before_wait_barrier
// CHECK: ttng.async_tma_store_token_wait %{{.*}}, %{{.*}}[%{{.*}}]
// CHECK-NEXT: ttng.wait_barrier
// CHECK-NEXT: ttg.local_store
  tt.func public @straight_line_barrierful_wait_stays_before_wait_barrier(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>,
      %i: i32, %phase: i32) {
    %true = arith.constant true
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %released = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %awaited = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src0, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0, %released[%true] : !ttg.async.token, !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.wait_barrier %awaited, %phase : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src1, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// A plain wait is not moved below a barrier release that may cover its buffer.
// CHECK-LABEL: straight_line_wait_stays_before_arrive_barrier
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NEXT: ttng.arrive_barrier
// CHECK-NEXT: ttg.local_store
  tt.func public @straight_line_wait_stays_before_arrive_barrier(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>, %i: i32) {
    %buf = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %released = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src0, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0 : !ttg.async.token
    ttng.arrive_barrier %released, 1 : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src1, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// A release guarding only another buffer does not stop the move.
// CHECK-LABEL: straight_line_wait_moves_past_disjoint_arrive_barrier
// CHECK: ttng.arrive_barrier
// CHECK-NEXT: ttng.async_tma_store_token_wait
// CHECK-NEXT: ttg.local_store
  tt.func public @straight_line_wait_moves_past_disjoint_arrive_barrier(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>, %i: i32) {
    %c0 = arith.constant 0 : i32
    %bufs = ttg.local_alloc {buffer.id = 1 : i32} : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %bufs[%c0] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %released = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src0, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0 : !ttg.async.token
    ttng.arrive_barrier %released, 1 {constraints = {WSBarrier = {guardedBufferIds = array<i32: 2>}}} : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src1, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}

// -----

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
// A release guarding the staging buffer keeps the wait above it.
// CHECK-LABEL: straight_line_wait_stays_before_guarding_arrive_barrier
// CHECK: ttng.async_tma_store_token_wait
// CHECK-NEXT: ttng.arrive_barrier
// CHECK-NEXT: ttg.local_store
  tt.func public @straight_line_wait_stays_before_guarding_arrive_barrier(
      %desc: !tt.tensordesc<128x64xf16, #shared>,
      %src0: tensor<128x64xf16>, %src1: tensor<128x64xf16>, %i: i32) {
    %c0 = arith.constant 0 : i32
    %bufs = ttg.local_alloc {buffer.id = 1 : i32} : () -> !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable>
    %buf = ttg.memdesc_index %bufs[%c0] : !ttg.memdesc<1x128x64xf16, #shared, #smem, mutable> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %released = ttg.local_alloc : () -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src0, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok0 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok0 : !ttg.async.token
    ttng.arrive_barrier %released, 1 {constraints = {WSBarrier = {guardedBufferIds = array<i32: 1>}}} : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttg.local_store %src1, %buf : tensor<128x64xf16> -> !ttg.memdesc<128x64xf16, #shared, #smem, mutable>
    %tok1 = ttng.async_tma_copy_local_to_global %desc[%i, %i] %buf : !tt.tensordesc<128x64xf16, #shared>, !ttg.memdesc<128x64xf16, #shared, #smem, mutable> -> !ttg.async.token
    ttng.async_tma_store_token_wait %tok1 : !ttg.async.token
    tt.return
  }
}
