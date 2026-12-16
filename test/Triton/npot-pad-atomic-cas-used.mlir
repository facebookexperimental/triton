// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -triton-npot-pad="target=hip:gfx950 threads-per-warp=64 num-warps=1" -verify-diagnostics | FileCheck %s

// A used CAS result at 96 elements on one 64-lane warp has only lane
// duplicates (a free lane bit), which return by shuffle, so it stays exact.
// CHECK-LABEL: @cas_used
tt.func @cas_used(%ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
  // CHECK: tt.atomic_cas {{.*}} -> tensor<96xi32>
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %p = tt.splat %ptr : !tt.ptr<i32> -> tensor<96x!tt.ptr<i32>>
  %ptrs = tt.addptr %p, %r : tensor<96x!tt.ptr<i32>>, tensor<96xi32>
  %v = arith.constant dense<1> : tensor<96xi32>
  %old = tt.atomic_cas acq_rel, gpu, %ptrs, %v, %v : (tensor<96x!tt.ptr<i32>>, tensor<96xi32>, tensor<96xi32>) -> tensor<96xi32>
  tt.store %ptrs, %old : tensor<96x!tt.ptr<i32>>
  tt.return
}
