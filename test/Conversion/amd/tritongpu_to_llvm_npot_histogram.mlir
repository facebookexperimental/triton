// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s

// A non-power-of-two bin count names bins by their index bits over
// the next power of two (96 bins take 128), so the warp ballot
// algorithm still applies and no bin folds onto another.
#hist96In = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64]}>
#hist96Out = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16], [0]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [96]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @histogram_96_bins
  // CHECK: [[C64:%.*]] = llvm.mlir.constant(64 : i32)
  // CHECK: llvm.and {{.*}}, [[C64]] : i32
  // CHECK: rocdl.ballot
  // CHECK: rocdl.s.barrier
  // CHECK: [[C96:%.*]] = llvm.mlir.constant(96 : i32)
  // CHECK: [[LIVE:%.*]] = llvm.icmp "ult" {{.*}}, [[C96]]
  // CHECK: llvm.select [[LIVE]]
  // CHECK-NOT: llvm.cond_br
  // CHECK-COUNT-2: llvm.atomicrmw add
  tt.func public @histogram_96_bins(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #hist96In>
    %x = tt.load %ps : tensor<64x!tt.ptr<i32>, #hist96In>
    %h = tt.histogram %x : tensor<64xi32, #hist96In> -> tensor<96xi32, #hist96Out>
    %qs = tt.splat %q : !tt.ptr<i32> -> tensor<96x!tt.ptr<i32>, #hist96Out>
    tt.store %qs, %h : tensor<96x!tt.ptr<i32>, #hist96Out>
    tt.return
  }
}

// -----

// Control: a power-of-two bin count keeps the same ballot algorithm.
#hist128In = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#hist128Out = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @histogram_128_bins
  // CHECK: rocdl.ballot
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: llvm.select
  // CHECK: llvm.atomicrmw add
  tt.func public @histogram_128_bins(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<1024x!tt.ptr<i32>, #hist128In>
    %x = tt.load %ps : tensor<1024x!tt.ptr<i32>, #hist128In>
    %h = tt.histogram %x : tensor<1024xi32, #hist128In> -> tensor<128xi32, #hist128Out>
    %qs = tt.splat %q : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #hist128Out>
    tt.store %qs, %h : tensor<128x!tt.ptr<i32>, #hist128Out>
    tt.return
  }
}
