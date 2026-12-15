// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -triton-npot-pad="target=hip:gfx950 threads-per-warp=64 num-warps=2" -verify-diagnostics

// Control for npot-pad-atomic-cas-used: at 2 warps the layout also has a
// free warp bit, whose duplicates need the pow2-only shared-memory
// broadcast, so the used CAS still rejects.
tt.func @cas_used_2w(%ptr: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
  %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %p = tt.splat %ptr : !tt.ptr<i32> -> tensor<96x!tt.ptr<i32>>
  %ptrs = tt.addptr %p, %r : tensor<96x!tt.ptr<i32>>, tensor<96xi32>
  %v = arith.constant dense<1> : tensor<96xi32>
  // expected-remark @+2 {{NPOT mixed-radix layout with broadcast elements is not yet supported on an atomic whose result is used}}
  // expected-error @+1 {{'tt.atomic_cas' op on an NPOT tensor is unsupported}}
  %old = tt.atomic_cas acq_rel, gpu, %ptrs, %v, %v : (tensor<96x!tt.ptr<i32>>, tensor<96xi32>, tensor<96xi32>) -> tensor<96xi32>
  tt.store %ptrs, %old : tensor<96x!tt.ptr<i32>>
  tt.return
}
