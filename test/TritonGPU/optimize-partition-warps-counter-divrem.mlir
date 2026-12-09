// RUN: triton-opt %s -split-input-file --tritongpu-optimize-partition-warps | FileCheck %s

// A partition loop indexes a 3-deep buffer ring with a loop-carried counter:
// slot = cnt % 3 and phase = (cnt / 3) & 1. The division by 3 is replaced by a
// carried quotient and remainder, computed once before the loop.
// CHECK-LABEL: @counter_divrem
// CHECK: partition0
// CHECK-DAG: %[[Q0:.*]] = arith.divui %{{.*}}, %[[C3:c3_i64.*]] : i64
// CHECK-DAG: %[[R0:.*]] = arith.remui %{{.*}}, %[[C3]] : i64
// CHECK: scf.for {{.*}} iter_args(%[[CNT:.*]] = %{{.*}}, %[[Q:.*]] = %[[Q0]], %[[R:.*]] = %[[R0]]) -> (i64, i64, i64)
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: arith.andi %[[Q]],
// CHECK: arith.trunci %[[R]]
// CHECK: %[[NEXT:.*]] = arith.addi %[[R]], %{{.*}} : i64
// CHECK: %[[WRAP:.*]] = arith.cmpi uge, %[[NEXT]], %{{.*}} : i64
// CHECK: %[[SUB:.*]] = arith.subi %[[NEXT]], %{{.*}} : i64
// CHECK: %[[NR:.*]] = arith.select %[[WRAP]], %[[SUB]], %[[NEXT]] : i64
// CHECK: %[[INC:.*]] = arith.extui %[[WRAP]] : i1 to i64
// CHECK: %[[NQ:.*]] = arith.addi %[[Q]], %[[INC]] : i64
// CHECK: scf.yield %{{.*}}, %[[NQ]], %[[NR]] : i64, i64, i64
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @counter_divrem(%n: i32, %init: i64, %out: !tt.ptr<i32>) {
    ttg.warp_specialize(%n, %init, %out)
    default {
      ttg.warp_yield
    }
    partition0(%ub: i32, %c0: i64, %ptr: !tt.ptr<i32>) num_warps(1) {
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c1_i64 = arith.constant 1 : i64
      %c3_i64 = arith.constant 3 : i64
      %r = scf.for %i = %c0_i32 to %ub step %c1_i32 iter_args(%cnt = %c0) -> (i64) : i32 {
        %q = arith.divui %cnt, %c3_i64 : i64
        %m = arith.muli %q, %c3_i64 : i64
        %slot64 = arith.subi %cnt, %m : i64
        %phase64 = arith.andi %q, %c1_i64 : i64
        %slot = arith.trunci %slot64 : i64 to i32
        %phase = arith.trunci %phase64 : i64 to i32
        %v = arith.addi %slot, %phase : i32
        tt.store %ptr, %v : !tt.ptr<i32>
        %next = arith.addi %cnt, %c1_i64 : i64
        scf.yield %next : i64
      }
      ttg.warp_return
    } : (i32, i64, !tt.ptr<i32>) -> ()
    tt.return
  }
}

// -----

// A counter advanced by 4 per iteration with two divisors (5 and 3): each gets
// its own carried pair, the remainder steps by 4 % N and the quotient by
// 4 / N plus the wrap. remui is replaced like divui.
// CHECK-LABEL: @counter_step4_two_divisors
// CHECK: scf.for {{.*}} -> (i64, i64, i64, i64, i64)
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: scf.yield
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @counter_step4_two_divisors(%n: i32, %init: i64, %out: !tt.ptr<i64>) {
    ttg.warp_specialize(%n, %init, %out)
    default {
      ttg.warp_yield
    }
    partition0(%ub: i32, %c0: i64, %ptr: !tt.ptr<i64>) num_warps(1) {
      %c0_i32 = arith.constant 0 : i32
      %c1_i32 = arith.constant 1 : i32
      %c4_i64 = arith.constant 4 : i64
      %c3_i64 = arith.constant 3 : i64
      %c5_i64 = arith.constant 5 : i64
      %r = scf.for %i = %c0_i32 to %ub step %c1_i32 iter_args(%cnt = %c0) -> (i64) : i32 {
        %a = arith.divui %cnt, %c5_i64 : i64
        %b = arith.remui %cnt, %c5_i64 : i64
        %c = arith.divui %cnt, %c3_i64 : i64
        %s0 = arith.addi %a, %b : i64
        %s1 = arith.addi %s0, %c : i64
        tt.store %ptr, %s1 : !tt.ptr<i64>
        %next = arith.addi %cnt, %c4_i64 : i64
        scf.yield %next : i64
      }
      ttg.warp_return
    } : (i32, i64, !tt.ptr<i64>) -> ()
    tt.return
  }
}

// -----

// Left alone: a power-of-two divisor (a shift), an i32 counter (it could
// wrap), and the default region.
// CHECK-LABEL: @counter_not_reduced
// CHECK: default
// CHECK: scf.for {{.*}} -> (i64)
// CHECK: arith.divui %{{.*}}, %c3_i64
// CHECK: partition0
// CHECK: scf.for {{.*}} -> (i64)
// CHECK: arith.divui %{{.*}}, %c4_i64
// CHECK: scf.for {{.*}} -> (i32)
// CHECK: arith.divui %{{.*}}, %c3_i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @counter_not_reduced(%n: i32, %init: i64, %init32: i32, %out: !tt.ptr<i64>, %out32: !tt.ptr<i32>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c1_i64 = arith.constant 1 : i64
    %c3_i64 = arith.constant 3 : i64
    ttg.warp_specialize(%n, %init, %init32, %out, %out32)
    default {
      %d = scf.for %i = %c0_i32 to %n step %c1_i32 iter_args(%cnt = %init) -> (i64) : i32 {
        %q = arith.divui %cnt, %c3_i64 : i64
        tt.store %out, %q : !tt.ptr<i64>
        %next = arith.addi %cnt, %c1_i64 : i64
        scf.yield %next : i64
      }
      ttg.warp_yield
    }
    partition0(%ub: i32, %c0: i64, %c0_32: i32, %ptr: !tt.ptr<i64>, %ptr32: !tt.ptr<i32>) num_warps(1) {
      %z = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %one64 = arith.constant 1 : i64
      %c4_i64 = arith.constant 4 : i64
      %c3_i32 = arith.constant 3 : i32
      %r = scf.for %i = %z to %ub step %one iter_args(%cnt = %c0) -> (i64) : i32 {
        %q = arith.divui %cnt, %c4_i64 : i64
        tt.store %ptr, %q : !tt.ptr<i64>
        %next = arith.addi %cnt, %one64 : i64
        scf.yield %next : i64
      }
      %r32 = scf.for %i = %z to %ub step %one iter_args(%cnt = %c0_32) -> (i32) : i32 {
        %q = arith.divui %cnt, %c3_i32 : i32
        tt.store %ptr32, %q : !tt.ptr<i32>
        %next = arith.addi %cnt, %one : i32
        scf.yield %next : i32
      }
      ttg.warp_return
    } : (i32, i64, i32, !tt.ptr<i64>, !tt.ptr<i32>) -> ()
    tt.return
  }
}

// -----

// Nested loops: the inner loop's counter starts at the outer counter. The inner
// loop carries its own quotient and remainder; the outer loop, whose counter
// advances by the inner trip count, is left as is.
// CHECK-LABEL: @nested_counter
// CHECK: scf.for {{.*}} -> (i64)
// CHECK: arith.divui %{{.*}}, %c3_i64
// CHECK: arith.remui %{{.*}}, %c3_i64
// CHECK: scf.for {{.*}} -> (i64, i64, i64)
// CHECK-NOT: arith.divui
// CHECK: scf.yield
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @nested_counter(%n: i32, %init: i64, %out: !tt.ptr<i64>) {
    ttg.warp_specialize(%n, %init, %out)
    default {
      ttg.warp_yield
    }
    partition0(%ub: i32, %c0: i64, %ptr: !tt.ptr<i64>) num_warps(1) {
      %z = arith.constant 0 : i32
      %one = arith.constant 1 : i32
      %c4_i32 = arith.constant 4 : i32
      %one64 = arith.constant 1 : i64
      %c3_i64 = arith.constant 3 : i64
      %r = scf.for %i = %z to %ub step %one iter_args(%outer = %c0) -> (i64) : i32 {
        %inner = scf.for %k = %z to %c4_i32 step %one iter_args(%cnt = %outer) -> (i64) : i32 {
          %q = arith.divui %cnt, %c3_i64 : i64
          tt.store %ptr, %q : !tt.ptr<i64>
          %next = arith.addi %cnt, %one64 : i64
          scf.yield %next : i64
        }
        scf.yield %inner : i64
      }
      ttg.warp_return
    } : (i32, i64, !tt.ptr<i64>) -> ()
    tt.return
  }
}
