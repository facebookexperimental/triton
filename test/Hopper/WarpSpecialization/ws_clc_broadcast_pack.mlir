// RUN: triton-opt %s -split-input-file --nvgpu-test-ws-atomic-broadcast | FileCheck %s
// RUN: triton-opt %s -split-input-file --nvgpu-test-ws-atomic-broadcast=tile-prefetch-depth=2 | FileCheck %s --check-prefix=DEPTH2

// A CLC fetch replicated across all partitions of a persistent while, with the
// valid flag and the x coordinate loop-carried: the owner packs both into ONE
// i64 broadcast slot (valid in bit 63, x masked to the low 31 bits) and every
// partition decodes them, instead of one SMEM handshake per value.
// CHECK-LABEL: @clc_pack_valid_and_x
// CHECK-NOT: !ttg.memdesc<1xi32
// CHECK: %[[SLOT:.*]] = ttg.local_alloc : () -> !ttg.memdesc<1xi64
// CHECK-NOT: ttg.local_alloc
// CHECK: %[[V:.*]], %[[X:.*]], %{{.*}}, %{{.*}} = ttng.clc_read {{.*}}{async_task_id = array<i32: 0>}
// CHECK: %[[VE:.*]] = arith.extui %[[V]] {async_task_id = array<i32: 0>} : i1 to i64
// CHECK: %[[C63:.*]] = arith.constant {async_task_id = array<i32: 0>} 63 : i64
// CHECK: %[[VS:.*]] = arith.shli %[[VE]], %[[C63]]
// CHECK: %[[XE:.*]] = arith.extui %[[X]] {async_task_id = array<i32: 0>} : i32 to i64
// CHECK: %[[XMASK:.*]] = arith.constant {async_task_id = array<i32: 0>} 2147483647 : i64
// CHECK: %[[XM:.*]] = arith.andi %[[XE]], %[[XMASK]] {async_task_id = array<i32: 0>}
// CHECK: %[[P:.*]] = arith.ori %[[VS]], %[[XM]] {async_task_id = array<i32: 0>}
// CHECK: %[[PS:.*]] = tt.splat %[[P]]
// CHECK: ttg.local_store %[[PS]], %[[SLOT]] {async_task_id = array<i32: 0>}
// CHECK: %[[L:.*]] = ttg.local_load %[[SLOT]] {async_task_id = array<i32: 0, 1, 2>}
// CHECK: %[[U:.*]] = tt.unsplat %[[L]]
// CHECK: %[[D63:.*]] = arith.constant {async_task_id = array<i32: 0, 1, 2>} 63 : i64
// CHECK: %[[VD:.*]] = arith.shrui %[[U]], %[[D63]]
// CHECK: %[[VT:.*]] = arith.trunci %[[VD]] {{.*}} : i64 to i1
// CHECK: %[[M:.*]] = arith.constant {async_task_id = array<i32: 0, 1, 2>} 2147483647 : i64
// CHECK: %[[XD:.*]] = arith.andi %[[U]], %[[M]]
// CHECK: %[[XT:.*]] = arith.trunci %[[XD]] {{.*}} : i64 to i32
// CHECK: scf.yield {{.*}} %[[VT]], %[[XT]] : i1, i32
// DEPTH2-LABEL: @clc_pack_valid_and_x
// DEPTH2: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 2 : i32{{.*}}!ttg.memdesc<1xi64
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_pack_valid_and_x() {
    %true = arith.constant true
    %pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2>} : i32
    %r:2 = scf.while (%v = %true, %t = %pid) : (i1, i32) -> (i1, i32) {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v, %t : i1, i32
    } do {
    ^bb0(%v: i1, %t: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid, %x : i1, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>}
    tt.return
  }
}

// -----

// valid, x and y carried: y goes to bits 31..61 and is decoded with a 31-bit
// shift.
// CHECK-LABEL: @clc_pack_valid_x_y
// CHECK-NOT: !ttg.memdesc<1xi32
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<1xi64
// CHECK-NOT: ttg.local_alloc
// CHECK: ttng.clc_read
// CHECK: %[[C31:.*]] = arith.constant {async_task_id = array<i32: 0>} 31 : i64
// CHECK: arith.shli %{{.*}}, %[[C31]]
// CHECK: ttg.local_store
// CHECK: ttg.local_load
// CHECK: %[[D31:.*]] = arith.constant {async_task_id = array<i32: 0, 1, 2>} 31 : i64
// CHECK: arith.shrui %{{.*}}, %[[D31]]
// CHECK: scf.yield
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_pack_valid_x_y() {
    %true = arith.constant true
    %pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2>} : i32
    %r:3 = scf.while (%v = %true, %t = %pid, %u = %pid) : (i1, i32, i32) -> (i1, i32, i32) {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v, %t, %u : i1, i32, i32
    } do {
    ^bb0(%v: i1, %t: i32, %u: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid, %x, %y : i1, i32, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>}
    tt.return
  }
}

// -----

// valid, x, y and z carried: three coordinates don't fit the packed slot, so
// each value keeps its own slot, and each slot gets the depth's copies.
// CHECK-LABEL: @clc_unpacked_valid_x_y_z
// CHECK-NOT: !ttg.memdesc<1xi64
// CHECK-COUNT-4: ttg.local_alloc : () -> !ttg.memdesc<1xi32
// CHECK-NOT: !ttg.memdesc<1xi64
// CHECK: ttng.clc_read
// DEPTH2-LABEL: @clc_unpacked_valid_x_y_z
// DEPTH2-COUNT-4: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 2 : i32{{.*}}!ttg.memdesc<1xi32
// DEPTH2-NOT: ttg.local_alloc
// DEPTH2: ttng.clc_read
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_unpacked_valid_x_y_z() {
    %true = arith.constant true
    %pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2>} : i32
    %r:4 = scf.while (%v = %true, %t = %pid, %u = %pid, %w = %pid) : (i1, i32, i32, i32) -> (i1, i32, i32, i32) {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v, %t, %u, %w : i1, i32, i32, i32
    } do {
    ^bb0(%v: i1, %t: i32, %u: i32, %w: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid, %x, %y, %z : i1, i32, i32, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>}
    tt.return
  }
}

// -----

// Only the valid flag carried: nothing to pack, it keeps its own (widened)
// slot; with depth 2 the slot still gets 2 copies.
// CHECK-LABEL: @clc_single_carried
// CHECK: ttg.local_alloc : () -> !ttg.memdesc<1xi32
// CHECK-NOT: !ttg.memdesc<1xi64
// DEPTH2-LABEL: @clc_single_carried
// DEPTH2: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 2 : i32{{.*}}!ttg.memdesc<1xi32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_single_carried() {
    %true = arith.constant true
    %r = scf.while (%v = %true) : (i1) -> i1 {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v : i1
    } do {
    ^bb0(%v: i1):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid : i1
    } attributes {async_task_id = array<i32: 0, 1, 2>}
    tt.return
  }
}

// -----

// The loop's own tt.tile_prefetch_depth overrides the global option.
// CHECK-LABEL: @clc_loop_depth_attr
// CHECK: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 4 : i32{{.*}}!ttg.memdesc<1xi64
// DEPTH2-LABEL: @clc_loop_depth_attr
// DEPTH2: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 4 : i32{{.*}}!ttg.memdesc<1xi64
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_loop_depth_attr() {
    %true = arith.constant true
    %pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2>} : i32
    %r:2 = scf.while (%v = %true, %t = %pid) : (i1, i32) -> (i1, i32) {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v, %t : i1, i32
    } do {
    ^bb0(%v: i1, %t: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid, %x : i1, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>, tt.tile_prefetch_depth = 4 : i32}
    tt.return
  }
}

// -----

// The loop's own tt.tile_prefetch_depth also sets a tile counter's depth.
// CHECK-LABEL: @atomic_loop_depth_attr
// CHECK: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 4 : i32
// DEPTH2-LABEL: @atomic_loop_depth_attr
// DEPTH2: ttg.local_alloc {{.*}}ttg.atomic_broadcast_copies = 4 : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @atomic_loop_depth_attr(%counter: !tt.ptr<i32>, %n: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    %r = scf.while (%arg0 = %c0_i32) : (i32) -> i32 {
      %cond = arith.cmpi slt, %arg0, %n {async_task_id = array<i32: 0, 1, 2>} : i32
      scf.condition(%cond) {async_task_id = array<i32: 0, 1, 2>} %arg0 : i32
    } do {
    ^bb0(%arg0: i32):
      %next = tt.atomic_rmw add, acq_rel, gpu, %counter, %c1_i32, %true {async_task_id = array<i32: 0, 1, 2>} : (!tt.ptr<i32>, i32, i1) -> i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %next : i32
    } attributes {async_task_id = array<i32: 0, 1, 2>, tt.tile_prefetch_depth = 4 : i32}
    tt.return
  }
}

// -----

// A loop depth of 1 wins over a larger global depth (1 is not "unset").
// CHECK-LABEL: @clc_loop_depth_one
// DEPTH2-LABEL: @clc_loop_depth_one
// DEPTH2-NOT: ttg.atomic_broadcast_copies
// DEPTH2: ttng.clc_read
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @clc_loop_depth_one() {
    %true = arith.constant true
    %pid = tt.get_program_id x {async_task_id = array<i32: 0, 1, 2>} : i32
    %r:2 = scf.while (%v = %true, %t = %pid) : (i1, i32) -> (i1, i32) {
      scf.condition(%v) {async_task_id = array<i32: 0, 1, 2>} %v, %t : i1, i32
    } do {
    ^bb0(%v: i1, %t: i32):
      %tok = ttng.clc_try_cancel_async {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token
      %valid, %x, %y, %z = ttng.clc_read %tok {async_task_id = array<i32: 0, 1, 2>} : !ttg.async.token -> i1, i32, i32, i32
      scf.yield {async_task_id = array<i32: 0, 1, 2>} %valid, %x : i1, i32
    } attributes {async_task_id = array<i32: 0, 1, 2>, tt.tile_prefetch_depth = 1 : i32}
    tt.return
  }
}
