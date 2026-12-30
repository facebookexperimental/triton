// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-shared-memory --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 | FileCheck %s

#hist96In = #ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = [], inputRadices = {register = [], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64]}>
#hist96Out = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16], [0]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [96]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @histogram_96_bins(
  // CHECK: rocdl.ballot
  // CHECK-NOT: rocdl.s.barrier
  // CHECK: [[C64:%[0-9]+]] = llvm.mlir.constant(64 : i32)
  // CHECK-NEXT: [[BIT6:%[0-9]+]] = llvm.and {{.*}}, [[C64]] : i32
  // CHECK-NEXT: [[SET:%[0-9]+]] = llvm.icmp "ne" [[BIT6]],
  // CHECK-NEXT: rocdl.ballot [[SET]] : i64
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: {{llvm.cond_br|llvm.atomicrmw add|rocdl.s.barrier}}
  // CHECK: [[C96:%[0-9]+]] = llvm.mlir.constant(96 : i32)
  // CHECK-NEXT: [[LIVE:%[0-9]+]] = llvm.icmp "ult" [[OFFSET:%[0-9]+]], [[C96]] : i32
  // CHECK-NEXT: [[LAST:%[0-9]+]] = llvm.mlir.constant(95 : i32)
  // CHECK-NEXT: [[CLAMPED:%[0-9]+]] = llvm.select [[LIVE]], [[OFFSET]], [[LAST]]
  // CHECK-NEXT: [[PTR:%[0-9]+]] = llvm.getelementptr {{.*}}[{{ *}}[[CLAMPED]]{{ *}}]
  // CHECK-NEXT: llvm.atomicrmw add [[PTR]],
  // CHECK-NOT: {{llvm.cond_br|rocdl.s.barrier}}
  // CHECK: llvm.atomicrmw add
  // CHECK-NOT: {{llvm.cond_br|llvm.atomicrmw add}}
  // CHECK: rocdl.s.barrier
  tt.func public @histogram_96_bins(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %in = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #hist96In>
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #hist96In>
    %pvec = tt.addptr %ps, %in : tensor<64x!tt.ptr<i32>, #hist96In>, tensor<64xi32, #hist96In>
    %src = tt.load %pvec : tensor<64x!tt.ptr<i32>, #hist96In>
    %hist = tt.histogram %src : tensor<64xi32, #hist96In> -> tensor<96xi32, #hist96Out>
    %out = tt.make_range {start = 0 : i32, end = 96 : i32} : tensor<96xi32, #hist96Out>
    %qs = tt.splat %q : !tt.ptr<i32> -> tensor<96x!tt.ptr<i32>, #hist96Out>
    %qvec = tt.addptr %qs, %out : tensor<96x!tt.ptr<i32>, #hist96Out>, tensor<96xi32, #hist96Out>
    tt.store %qvec, %hist : tensor<96x!tt.ptr<i32>, #hist96Out>
    tt.return
  }
}

// -----

#hist128In = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#hist128Out = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @histogram_128_bins(
  // CHECK: rocdl.ballot
  // CHECK: rocdl.s.barrier
  // CHECK-NOT: {{llvm.select|rocdl.s.barrier}}
  // CHECK: llvm.atomicrmw add
  // CHECK-NOT: {{llvm.select|rocdl.s.barrier}}
  // CHECK: llvm.atomicrmw add
  // CHECK-NOT: {{llvm.select|llvm.atomicrmw add}}
  // CHECK: rocdl.s.barrier
  tt.func public @histogram_128_bins(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %in = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #hist128In>
    %ps = tt.splat %p : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #hist128In>
    %pvec = tt.addptr %ps, %in : tensor<64x!tt.ptr<i32>, #hist128In>, tensor<64xi32, #hist128In>
    %src = tt.load %pvec : tensor<64x!tt.ptr<i32>, #hist128In>
    %hist = tt.histogram %src : tensor<64xi32, #hist128In> -> tensor<128xi32, #hist128Out>
    %out = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #hist128Out>
    %qs = tt.splat %q : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>, #hist128Out>
    %qvec = tt.addptr %qs, %out : tensor<128x!tt.ptr<i32>, #hist128Out>, tensor<128xi32, #hist128Out>
    tt.store %qvec, %hist : tensor<128x!tt.ptr<i32>, #hist128Out>
    tt.return
  }
}
