// RUN: triton-opt %s "-tritongpu-schedule-loops=num-stages=4 use-meta-ws=true" -verify-diagnostics | FileCheck %s

// A buffer whose producer and consumer sit in the same partition loop is
// ordered only by program order: no barrier separates the read of iteration i
// from the write of iteration i + R that refills the slot (R is the reuse
// distance of its ring). Pipelining with a stage skew d = sR - sW puts the
// write of iteration i + d in the loop iteration that reads iteration i, so
// d > R (or d == R with the write first in the loop body) overwrites the data
// before it is read. Such a loop is not pipelined.

#blocked = #ttg.blocked<{sizePerThread = [1, 128], threadsPerWarp = [32, 1], warpsPerCTA = [4, 1], order = [0, 1]}>
#shared1d = #ttg.nvmma_shared<{swizzlingByteWidth = 0, transposed = false, elementBitWidth = 16, rank = 1}>
#bar = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 1>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {

// The computation partition of a persistent GEMM whose K loop folded away and
// whose accumulator fills tensor memory, so it has one copy: the next tile's
// accumulator init (tmem_store, stage 0) and this tile's read (tmem_load,
// stage 2). The loop is not pipelined; empty stages are not dropped.

// CHECK-LABEL: @tmem_single_copy_skew_empty_stage
// CHECK: scf.for
// CHECK-NOT: loop.stage = 1
// CHECK: tt.scheduled_max_stage = 0
tt.func public @tmem_single_copy_skew_empty_stage(
    %acc: !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %init: tensor<128x128xf32, #blocked>,
    %out: !tt.ptr<f32>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  // expected-remark @below {{not pipelining warp-specialized partition loop: stage skew 2 of ttng.tmem_store over ttng.tmem_load in this partition exceeds buffer reuse distance 1}}
  scf.for %i = %c0 to %n step %c1 : i32 {
    %w = ttg.memdesc_index %acc[%c0] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %tok = ttng.tmem_store %init, %w[], %true {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttg.memdesc_index %acc[%c0] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %v, %tok2 = ttng.tmem_load %r[] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
  } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize}
  tt.return
}

// The same buffer with another latency op at stage 1: there is no empty stage
// to drop, so the loop is not pipelined.

// CHECK-LABEL: @tmem_single_copy_skew_not_pipelined
// CHECK: scf.for
// CHECK-NOT: loop.stage = 1
// CHECK: tt.scheduled_max_stage = 0
tt.func public @tmem_single_copy_skew_not_pipelined(
    %acc: !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %init: tensor<128x128xf32, #blocked>,
    %bars: !ttg.memdesc<1x1xi64, #bar, #smem, mutable>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  // expected-remark @below {{not pipelining warp-specialized partition loop: stage skew 2 of ttng.tmem_store over ttng.tmem_load in this partition exceeds buffer reuse distance 1}}
  scf.for %i = %c0 to %n step %c1 : i32 {
    %phase = arith.andi %i, %c1 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
    %w = ttg.memdesc_index %acc[%c0] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %tok = ttng.tmem_store %init, %w[], %true {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %bar = ttg.memdesc_index %bars[%c0] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.wait_barrier %bar, %phase {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %r = ttg.memdesc_index %acc[%c0] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %v, %tok2 = ttng.tmem_load %r[] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
  } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize}
  tt.return
}

// A skew equal to the copies with the read first in the loop body (an earlier
// cluster) stays pipelined: the read of iteration i runs before the write of
// iteration i + 1 in the same loop iteration.

// CHECK-LABEL: @tmem_single_copy_skew_equal_read_first
// CHECK: scf.for
// CHECK: ttng.tmem_store {{.*}}loop.stage = 0
// CHECK: ttng.tmem_load {{.*}}loop.stage = 1
// CHECK: tt.scheduled_max_stage = 1
tt.func public @tmem_single_copy_skew_equal_read_first(
    %acc: !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %init: tensor<128x128xf32, #blocked>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  scf.for %i = %c0 to %n step %c1 : i32 {
    %w = ttg.memdesc_index %acc[%c0] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %tok = ttng.tmem_store %init, %w[], %true {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttg.memdesc_index %acc[%c0] {loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %v, %tok2 = ttng.tmem_load %r[] {loop.cluster = 0 : i32, loop.stage = 1 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
  } {tt.scheduled_max_stage = 1 : i32, tt.warp_specialize}
  tt.return
}

// The same skew with the write first in the loop body (an earlier cluster):
// the write of iteration i + 1 runs before the read of iteration i.

// CHECK-LABEL: @tmem_single_copy_skew_equal_write_first
// CHECK: scf.for
// CHECK-NOT: loop.stage = 1
// CHECK: tt.scheduled_max_stage = 0
tt.func public @tmem_single_copy_skew_equal_write_first(
    %acc: !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %init: tensor<128x128xf32, #blocked>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  // expected-remark @below {{not pipelining warp-specialized partition loop: stage skew 1 of ttng.tmem_store over ttng.tmem_load in this partition equals buffer reuse distance 1 and precedes the read}}
  scf.for %i = %c0 to %n step %c1 : i32 {
    %w = ttg.memdesc_index %acc[%c0] {loop.cluster = 0 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %tok = ttng.tmem_store %init, %w[], %true {loop.cluster = 0 : i32, loop.stage = 0 : i32} : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttg.memdesc_index %acc[%c0] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %v, %tok2 = ttng.tmem_load %r[] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
  } {tt.scheduled_max_stage = 1 : i32, tt.warp_specialize}
  tt.return
}

// Two copies allow a skew of 2 with the read first.

// CHECK-LABEL: @tmem_two_copies_skew_two
// CHECK: scf.for
// CHECK: ttng.tmem_load {{.*}}loop.stage = 2
// CHECK: tt.scheduled_max_stage = 2
tt.func public @tmem_two_copies_skew_two(
    %acc: !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %init: tensor<128x128xf32, #blocked>,
    %bars: !ttg.memdesc<1x1xi64, #bar, #smem, mutable>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %true = arith.constant true
  scf.for %i = %c0 to %n step %c1 : i32 {
    %slot = arith.remsi %i, %c2 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
    %phase = arith.andi %i, %c1 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
    %w = ttg.memdesc_index %acc[%slot] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %tok = ttng.tmem_store %init, %w[], %true {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %bar = ttg.memdesc_index %bars[%c0] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.wait_barrier %bar, %phase {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %slot2 = arith.remsi %i, %c2 {loop.cluster = 0 : i32, loop.stage = 2 : i32} : i32
    %r = ttg.memdesc_index %acc[%slot2] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<2x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %v, %tok2 = ttng.tmem_load %r[] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
  } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize}
  tt.return
}

// A constant index into a 4-copy allocation uses slot 0 every iteration: its
// reuse distance is 1, not 4.

// CHECK-LABEL: @tmem_constant_index_into_multi_copy
// CHECK: scf.for
// CHECK-NOT: loop.stage = 1
// CHECK: tt.scheduled_max_stage = 0
tt.func public @tmem_constant_index_into_multi_copy(
    %acc: !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable>,
    %init: tensor<128x128xf32, #blocked>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  // expected-remark @below {{not pipelining warp-specialized partition loop: stage skew 2 of ttng.tmem_store over ttng.tmem_load in this partition exceeds buffer reuse distance 1}}
  scf.for %i = %c0 to %n step %c1 : i32 {
    %w = ttg.memdesc_index %acc[%c0] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %tok = ttng.tmem_store %init, %w[], %true {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<128x128xf32, #blocked> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %r = ttg.memdesc_index %acc[%c0] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<4x128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable>
    %v, %tok2 = ttng.tmem_load %r[] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<128x128xf32, #tmem, #ttng.tensor_memory, mutable> -> tensor<128x128xf32, #blocked>
  } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize}
  tt.return
}

// The producer partition of a persistent GEMM whose K loop folded away loads a
// 32-element bias (64 bytes) into a one-copy landing buffer that the memory
// planner keeps at one copy, and reads it in the same partition two stages
// later to forward it. With a latency op at stage 1, the loop is not
// pipelined: two bias loads would be in flight on one slot and one barrier.

// CHECK-LABEL: @tma_landing_single_copy_skew
// CHECK: scf.for
// CHECK-NOT: loop.stage = 1
// CHECK: tt.scheduled_max_stage = 0
tt.func public @tma_landing_single_copy_skew(
    %bias_desc: !tt.tensordesc<32xbf16, #shared1d>,
    %bias_full: !ttg.memdesc<1x1xi64, #bar, #smem, mutable>,
    %bias_bufs: !ttg.memdesc<1x32xbf16, #shared1d, #smem, mutable>,
    %bars: !ttg.memdesc<1x1xi64, #bar, #smem, mutable>,
    %n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  // expected-remark @below {{not pipelining warp-specialized partition loop: stage skew 2 of ttng.async_tma_copy_global_to_local over ttg.local_load in this partition exceeds buffer reuse distance 1}}
  scf.for %i = %c0 to %n step %c1 : i32 {
    %phase = arith.andi %i, %c1 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : i32
    %bfull = ttg.memdesc_index %bias_full[%c0] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %bbuf = ttg.memdesc_index %bias_bufs[%c0] {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !ttg.memdesc<1x32xbf16, #shared1d, #smem, mutable> -> !ttg.memdesc<32xbf16, #shared1d, #smem, mutable>
    ttng.async_tma_copy_global_to_local %bias_desc[%i] %bbuf, %bfull, %true {loop.cluster = 1 : i32, loop.stage = 0 : i32} : !tt.tensordesc<32xbf16, #shared1d>, !ttg.memdesc<1xi64, #bar, #smem, mutable> -> !ttg.memdesc<32xbf16, #shared1d, #smem, mutable>
    %bar = ttg.memdesc_index %bars[%c0] {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.wait_barrier %bar, %phase {loop.cluster = 1 : i32, loop.stage = 1 : i32} : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %bfull2 = ttg.memdesc_index %bias_full[%c0] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x1xi64, #bar, #smem, mutable> -> !ttg.memdesc<1xi64, #bar, #smem, mutable>
    ttng.wait_barrier %bfull2, %phase {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1xi64, #bar, #smem, mutable>
    %rbuf = ttg.memdesc_index %bias_bufs[%c0] {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<1x32xbf16, #shared1d, #smem, mutable> -> !ttg.memdesc<32xbf16, #shared1d, #smem, mutable>
    %b = ttg.local_load %rbuf {loop.cluster = 0 : i32, loop.stage = 2 : i32} : !ttg.memdesc<32xbf16, #shared1d, #smem, mutable> -> tensor<32xbf16, #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>>
  } {tt.scheduled_max_stage = 2 : i32, tt.warp_specialize}
  tt.return
}

}
