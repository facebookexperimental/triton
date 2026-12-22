// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s --split-input-file --triton-npot-pad=target=cuda:80 --convert-triton-to-tritongpu="target=cuda:80 num-warps=4" --tritongpu-accelerate-matmul --mlir-print-local-scope | FileCheck %s
// RUN: sed -n '/^tt.func @pow2_control/,/^}$/p' %s | env -u TRITON_ALLOW_NPOT triton-opt --convert-triton-to-tritongpu="target=cuda:80 num-warps=4" --tritongpu-accelerate-matmul --mlir-print-local-scope | FileCheck %s --check-prefix=OFF
// RUN: sed -n '/^tt.func @chain_128x160_w16(/,/^}$/p' %s | env TRITON_ALLOW_NPOT=1 triton-opt --triton-npot-pad="target=cuda:80 num-warps=16" --convert-triton-to-tritongpu="target=cuda:80 num-warps=16" --tritongpu-accelerate-matmul --mlir-print-local-scope | FileCheck %s --check-prefix=W16

// The shared program id links two stored dots. The later 64x80 dot converts
// first at 2x2. The 16x96 dot cannot reuse that split and picks 1x4.
// CHECK-LABEL: @nearest_64x80
// CHECK: tt.dot {{.*}} -> tensor<16x96xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4]
// CHECK: tt.dot {{.*}} -> tensor<64x80xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]
tt.func @nearest_64x80(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %pc: !tt.ptr<f16>, %pd: !tt.ptr<f16>, %po1: !tt.ptr<f32>, %po2: !tt.ptr<f32>) {
  %pid = tt.get_program_id x : i32
  %pa1 = tt.addptr %pa, %pid : !tt.ptr<f16>, i32
  %sa = tt.splat %pa1 : !tt.ptr<f16> -> tensor<16x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<16x64x!tt.ptr<f16>>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x96x!tt.ptr<f16>>
  %z1 = arith.constant dense<0.0> : tensor<16x96xf32>
  %d1 = tt.dot %a, %b, %z1 : tensor<16x64xf16> * tensor<64x96xf16> -> tensor<16x96xf32>
  %so1 = tt.splat %po1 : !tt.ptr<f32> -> tensor<16x96x!tt.ptr<f32>>
  tt.store %so1, %d1 : tensor<16x96x!tt.ptr<f32>>
  %pc1 = tt.addptr %pc, %pid : !tt.ptr<f16>, i32
  %sc = tt.splat %pc1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
  %c = tt.load %sc : tensor<64x64x!tt.ptr<f16>>
  %sd = tt.splat %pd : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %d = tt.load %sd : tensor<64x80x!tt.ptr<f16>>
  %z2 = arith.constant dense<0.0> : tensor<64x80xf32>
  %d2 = tt.dot %c, %d, %z2 : tensor<64x64xf16> * tensor<64x80xf16> -> tensor<64x80xf32>
  %so2 = tt.splat %po2 : !tt.ptr<f32> -> tensor<64x80x!tt.ptr<f32>>
  tt.store %so2, %d2 : tensor<64x80x!tt.ptr<f32>>
  tt.return
}

// Batched dots use their own M/N preference even when they share a program id.
// CHECK-LABEL: @batched_peers
// CHECK: tt.dot {{.*}} -> tensor<2x48x64xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 1, 2]
// CHECK: tt.dot {{.*}} -> tensor<2x128x48xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2, 1]
tt.func @batched_peers(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
  %id = tt.get_program_id x : i32
  %a = arith.constant dense<1.0> : tensor<2x48x64xf16>
  %b = arith.constant dense<1.0> : tensor<2x64x64xf16>
  %c = arith.constant dense<0.0> : tensor<2x48x64xf32>
  %d = tt.dot %a, %b, %c : tensor<2x48x64xf16> * tensor<2x64x64xf16> -> tensor<2x48x64xf32>
  %pp = tt.addptr %p, %id : !tt.ptr<f32>, i32
  %s = tt.splat %pp : !tt.ptr<f32> -> tensor<2x48x64x!tt.ptr<f32>>
  tt.store %s, %d : tensor<2x48x64x!tt.ptr<f32>>
  %e = arith.constant dense<1.0> : tensor<2x128x64xf16>
  %f = arith.constant dense<1.0> : tensor<2x64x48xf16>
  %g = arith.constant dense<0.0> : tensor<2x128x48xf32>
  %h = tt.dot %e, %f, %g : tensor<2x128x64xf16> * tensor<2x64x48xf16> -> tensor<2x128x48xf32>
  %qq = tt.addptr %q, %id : !tt.ptr<f32>, i32
  %u = tt.splat %qq : !tt.ptr<f32> -> tensor<2x128x48x!tt.ptr<f32>>
  tt.store %u, %h : tensor<2x128x48x!tt.ptr<f32>>
  tt.return
}

// OFF-LABEL: @pow2_control
// OFF-COUNT-2: tt.dot {{.*}} -> tensor<32x32xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1]
// CHECK-LABEL: @pow2_control
// CHECK-COUNT-2: tt.dot {{.*}} -> tensor<32x32xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1]
tt.func @pow2_control(%a: tensor<32x32xf16>, %b: tensor<32x32xf16>) -> tensor<32x32xf32> {
  %zero = arith.constant dense<0.0> : tensor<32x32xf32>
  %first = tt.dot %a, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
  %next = arith.truncf %first : tensor<32x32xf32> to tensor<32x32xf16>
  %second = tt.dot %next, %b, %zero : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
  tt.return %second : tensor<32x32xf32>
}

// -----

// The B-only dot's data and accumulator do not link it to %o.
// CHECK-LABEL: @scaled_b_peer_64x80
// CHECK: tt.dot {{.*}} -> tensor<64x128xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [1, 4]
tt.func @scaled_b_peer_64x80(%q: tensor<64x64xbf16>, %k: tensor<64x32xf8E4M3FN>, %scale: tensor<32x2xi8>, %pv: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
  %sv = tt.splat %pv : !tt.ptr<f16> -> tensor<32x80x!tt.ptr<f16>>
  %v = tt.load %sv : tensor<32x80x!tt.ptr<f16>>
  %z = arith.constant dense<0.0> : tensor<64x32xf32>
  %zo = arith.constant dense<0.0> : tensor<64x80xf32>
  %s = tt.dot_scaled %q, %k scale %scale, %z lhs = bf16 rhs = e4m3 {fastMath = false} : tensor<64x64xbf16> * tensor<64x32xf8E4M3FN>, tensor<32x2xi8> -> tensor<64x32xf32>
  %p = arith.truncf %s : tensor<64x32xf32> to tensor<64x32xf16>
  %o = tt.dot %p, %v, %zo : tensor<64x32xf16> * tensor<32x80xf16> -> tensor<64x80xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x80x!tt.ptr<f32>>
  tt.store %so, %o : tensor<64x80x!tt.ptr<f32>>
  tt.return
}

// -----

// The scale links the dots. The transposed 64x48 producer agrees with its
// padded preference, so the 64x80 dot can stay exact.
// CHECK-LABEL: @scale_linked_64x80
// CHECK: tt.dot {{.*}} -> tensor<64x80xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1]
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [4, 1]
tt.func @scale_linked_64x80(%px: !tt.ptr<f16>, %pw: !tt.ptr<f16>, %pa: !tt.ptr<bf16>, %pb: !tt.ptr<f8E4M3FN>, %ps: !tt.ptr<i8>, %pz: !tt.ptr<f32>) {
  %sw = tt.splat %pw : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %sa = tt.splat %pa : !tt.ptr<bf16> -> tensor<48x64x!tt.ptr<bf16>>
  %sb = tt.splat %pb : !tt.ptr<f8E4M3FN> -> tensor<64x64x!tt.ptr<f8E4M3FN>>
  %sz = tt.splat %pz : !tt.ptr<f32> -> tensor<48x64x!tt.ptr<f32>>
  %c = arith.constant dense<0.0> : tensor<64x80xf32>
  %zs = arith.constant dense<0.0> : tensor<48x64xf32>
  %lb = arith.constant 0 : i32
  %ub = arith.constant 4 : i32
  %st = arith.constant 1 : i32
  %r = scf.for %i = %lb to %ub step %st iter_args(%acc = %c) -> (tensor<64x80xf32>) : i32 {
    %off = arith.muli %i, %ub : i32
    %px1 = tt.addptr %px, %off : !tt.ptr<f16>, i32
    %sx = tt.splat %px1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
    %x = tt.load %sx : tensor<64x64x!tt.ptr<f16>>
    %w = tt.load %sw : tensor<64x80x!tt.ptr<f16>>
    %y = tt.dot %x, %w, %acc : tensor<64x64xf16> * tensor<64x80xf16> -> tensor<64x80xf32>
    %a = tt.load %sa : tensor<48x64x!tt.ptr<bf16>>
    %b = tt.load %sb : tensor<64x64x!tt.ptr<f8E4M3FN>>
    %ps1 = tt.addptr %ps, %off : !tt.ptr<i8>, i32
    %ss = tt.splat %ps1 : !tt.ptr<i8> -> tensor<64x2x!tt.ptr<i8>>
    %bs = tt.load %ss : tensor<64x2x!tt.ptr<i8>>
    %s = tt.dot_scaled %a, %b scale %bs, %zs lhs = bf16 rhs = e4m3 {fastMath = false} : tensor<48x64xbf16> * tensor<64x64xf8E4M3FN>, tensor<64x2xi8> -> tensor<48x64xf32>
    tt.store %sz, %s : tensor<48x64x!tt.ptr<f32>>
    scf.yield %y : tensor<64x80xf32>
  } {tt.num_stages = 3 : i32}
  %so = tt.splat %px : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %rh = arith.truncf %r : tensor<64x80xf32> to tensor<64x80xf16>
  tt.store %so, %rh : tensor<64x80x!tt.ptr<f16>>
  tt.return
}

// -----

// The second dot uses the first result as B. It needs 2x2, but
// the second dot can keep its legal 4x1 split.
// CHECK-LABEL: @chain_96x64_k128
// CHECK: tt.dot {{.*}} -> tensor<96x64xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]{{.*}}>
// CHECK: tt.dot {{.*}} -> tensor<128x64xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1]{{.*}}>
tt.func @chain_96x64_k128(%pq: !tt.ptr<f16>, %pk: !tt.ptr<f16>, %pv: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
  %sq = tt.splat %pq : !tt.ptr<f16> -> tensor<96x128x!tt.ptr<f16>>
  %q = tt.load %sq : tensor<96x128x!tt.ptr<f16>>
  %sk = tt.splat %pk : !tt.ptr<f16> -> tensor<128x64x!tt.ptr<f16>>
  %k = tt.load %sk : tensor<128x64x!tt.ptr<f16>>
  %sv = tt.splat %pv : !tt.ptr<f16> -> tensor<128x96x!tt.ptr<f16>>
  %v = tt.load %sv : tensor<128x96x!tt.ptr<f16>>
  %z = arith.constant dense<0.0> : tensor<96x64xf32>
  %s = tt.dot %q, %k, %z : tensor<96x128xf16> * tensor<128x64xf16> -> tensor<96x64xf32>
  %p = arith.truncf %s : tensor<96x64xf32> to tensor<96x64xf16>
  %zo = arith.constant dense<0.0> : tensor<128x64xf32>
  %o = tt.dot %v, %p, %zo : tensor<128x96xf16> * tensor<96x64xf16> -> tensor<128x64xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<128x64x!tt.ptr<f32>>
  tt.store %so, %o : tensor<128x64x!tt.ptr<f32>>
  tt.return
}

// -----

// The IEEE peer shares the program ID but cannot issue mma.sync. Counting
// its 8-column tile would exclude every legal split of the 96-row chain.
// CHECK-LABEL: @common_split_ignores_fma
// CHECK: tt.dot {{.*}} -> tensor<96x64xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2]
// CHECK: tt.dot {{.*}} -> tensor<96x128xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2]
tt.func @common_split_ignores_fma(%pq: !tt.ptr<f16>, %pi: !tt.ptr<f32>, %po: !tt.ptr<f16>, %pf: !tt.ptr<f32>) {
  %pid = tt.get_program_id x : i32
  %qbase = tt.addptr %pq, %pid : !tt.ptr<f16>, i32
  %qptr = tt.splat %qbase : !tt.ptr<f16> -> tensor<96x64x!tt.ptr<f16>>
  %q = tt.load %qptr : tensor<96x64x!tt.ptr<f16>>
  %k = arith.constant dense<1.0> : tensor<64x64xf16>
  %z = arith.constant dense<0.0> : tensor<96x64xf32>
  %s = tt.dot %q, %k, %z : tensor<96x64xf16> * tensor<64x64xf16> -> tensor<96x64xf32>
  %p = arith.truncf %s : tensor<96x64xf32> to tensor<96x64xf16>
  %ibase = tt.addptr %pi, %pid : !tt.ptr<f32>, i32
  %iptr = tt.splat %ibase : !tt.ptr<f32> -> tensor<64x64x!tt.ptr<f32>>
  %i = tt.load %iptr : tensor<64x64x!tt.ptr<f32>>
  %j = arith.constant dense<1.0> : tensor<64x24xf32>
  %zf = arith.constant dense<0.0> : tensor<64x24xf32>
  %f = tt.dot %i, %j, %zf, inputPrecision = ieee : tensor<64x64xf32> * tensor<64x24xf32> -> tensor<64x24xf32>
  %fptr = tt.splat %pf : !tt.ptr<f32> -> tensor<64x24x!tt.ptr<f32>>
  tt.store %fptr, %f : tensor<64x24x!tt.ptr<f32>>
  %v = arith.constant dense<1.0> : tensor<64x128xf16>
  %zo = arith.constant dense<0.0> : tensor<96x128xf32>
  %o = tt.dot %p, %v, %zo : tensor<96x64xf16> * tensor<64x128xf16> -> tensor<96x128xf32>
  %op = arith.truncf %o : tensor<96x128xf32> to tensor<96x128xf16>
  %optr = tt.splat %po : !tt.ptr<f16> -> tensor<96x128x!tt.ptr<f16>>
  tt.store %optr, %op : tensor<96x128x!tt.ptr<f16>>
  tt.return
}

// -----

// A shared input does not make an IEEE dot a peer for MMA register fit.
// CHECK-LABEL: @fma_peer_64x80
// CHECK: tt.dot {{.*}} -> tensor<64x80xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2]
// CHECK: tt.dot {{.*}} -> tensor<64x32xf32, #ttg.blocked
tt.func @fma_peer_64x80(%ptr: !tt.ptr<f16>, %out: !tt.ptr<f32>) -> tensor<64x32xf32> {
  %ap = tt.splat %ptr : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
  %a = tt.load %ap : tensor<64x64x!tt.ptr<f16>>
  %b = arith.constant dense<1.0> : tensor<64x80xf16>
  %z0 = arith.constant dense<0.0> : tensor<64x80xf32>
  %d0 = tt.dot %a, %b, %z0 : tensor<64x64xf16> * tensor<64x80xf16> -> tensor<64x80xf32>
  %c = arith.extf %a : tensor<64x64xf16> to tensor<64x64xf32>
  %d = arith.constant dense<1.0> : tensor<64x32xf32>
  %z1 = arith.constant dense<0.0> : tensor<64x32xf32>
  %d1 = tt.dot %c, %d, %z1, inputPrecision = ieee : tensor<64x64xf32> * tensor<64x32xf32> -> tensor<64x32xf32>
  %op = tt.splat %out : !tt.ptr<f32> -> tensor<64x80x!tt.ptr<f32>>
  tt.store %op, %d0 : tensor<64x80x!tt.ptr<f32>>
  tt.return %d1 : tensor<64x32xf32>
}

// -----

// CHECK-LABEL: @chain_64x160
// CHECK: tt.dot {{.*}} -> tensor<64x32xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1]{{.*}}>
// CHECK: tt.dot {{.*}} -> tensor<64x160xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 1]{{.*}}>
tt.func @chain_64x160(%pq: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
  %sq = tt.splat %pq : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>>
  %q = tt.load %sq : tensor<64x160x!tt.ptr<f16>>
  %k = arith.constant dense<1.0> : tensor<160x32xf16>
  %v = arith.constant dense<1.0> : tensor<32x160xf16>
  %z = arith.constant dense<0.0> : tensor<64x32xf32>
  %s = tt.dot %q, %k, %z : tensor<64x160xf16> * tensor<160x32xf16> -> tensor<64x32xf32>
  %p = arith.truncf %s : tensor<64x32xf32> to tensor<64x32xf16>
  %zo = arith.constant dense<0.0> : tensor<64x160xf32>
  %o = tt.dot %p, %v, %zo : tensor<64x32xf16> * tensor<32x160xf16> -> tensor<64x160xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x160x!tt.ptr<f32>>
  tt.store %so, %o : tensor<64x160x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @chain_64x160_k64
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]{{.*}}>
// CHECK: tt.dot {{.*}} -> tensor<64x160xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]{{.*}}>
tt.func @chain_64x160_k64(%pq: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
  %sq = tt.splat %pq : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>>
  %q = tt.load %sq : tensor<64x160x!tt.ptr<f16>>
  %k = arith.constant dense<1.0> : tensor<160x64xf16>
  %v = arith.constant dense<1.0> : tensor<64x160xf16>
  %z = arith.constant dense<0.0> : tensor<64x64xf32>
  %s = tt.dot %q, %k, %z : tensor<64x160xf16> * tensor<160x64xf16> -> tensor<64x64xf32>
  %p = arith.truncf %s : tensor<64x64xf32> to tensor<64x64xf16>
  %zo = arith.constant dense<0.0> : tensor<64x160xf32>
  %o = tt.dot %p, %v, %zo : tensor<64x64xf16> * tensor<64x160xf16> -> tensor<64x160xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x160x!tt.ptr<f32>>
  tt.store %so, %o : tensor<64x160x!tt.ptr<f32>>
  tt.return
}

// -----

// Keep the existing split for narrow loads without transposed ldmatrix.
// CHECK-LABEL: @chain_64x160_k64_fp8
// CHECK: tt.dot {{.*}} -> tensor<64x64xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4]{{.*}}>
// CHECK: tt.dot {{.*}} -> tensor<64x160xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4]{{.*}}>
tt.func @chain_64x160_k64_fp8(%pq: !tt.ptr<f8E4M3FN>, %po: !tt.ptr<f32>) {
  %sq = tt.splat %pq : !tt.ptr<f8E4M3FN> -> tensor<64x160x!tt.ptr<f8E4M3FN>>
  %q = tt.load %sq : tensor<64x160x!tt.ptr<f8E4M3FN>>
  %k = arith.constant dense<1.0> : tensor<160x64xf8E4M3FN>
  %v = arith.constant dense<1.0> : tensor<64x160xf8E4M3FN>
  %z = arith.constant dense<0.0> : tensor<64x64xf32>
  %s = tt.dot %q, %k, %z : tensor<64x160xf8E4M3FN> * tensor<160x64xf8E4M3FN> -> tensor<64x64xf32>
  %p = tt.fp_to_fp %s, rounding = rtne : tensor<64x64xf32> -> tensor<64x64xf8E4M3FN>
  %zo = arith.constant dense<0.0> : tensor<64x160xf32>
  %o = tt.dot %p, %v, %zo : tensor<64x64xf8E4M3FN> * tensor<64x160xf8E4M3FN> -> tensor<64x160xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x160x!tt.ptr<f32>>
  tt.store %so, %o : tensor<64x160x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @chain_64x96_maxnreg_64
// CHECK: tt.dot {{.*}} -> tensor<64x32xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4]{{.*}}>
// CHECK: tt.dot {{.*}} -> tensor<64x96xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [1, 4]{{.*}}>
module attributes {"ttg.maxnreg" = 64 : i32} {
  tt.func @chain_64x96_maxnreg_64(%pq: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
    %sq = tt.splat %pq : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
    %q = tt.load %sq : tensor<64x96x!tt.ptr<f16>>
    %k = arith.constant dense<1.0> : tensor<96x32xf16>
    %v = arith.constant dense<1.0> : tensor<32x96xf16>
    %z = arith.constant dense<0.0> : tensor<64x32xf32>
    %s = tt.dot %q, %k, %z : tensor<64x96xf16> * tensor<96x32xf16> -> tensor<64x32xf32>
    %p = arith.truncf %s : tensor<64x32xf32> to tensor<64x32xf16>
    %zo = arith.constant dense<0.0> : tensor<64x96xf32>
    %o = tt.dot %p, %v, %zo : tensor<64x32xf16> * tensor<32x96xf16> -> tensor<64x96xf32>
    %so = tt.splat %po : !tt.ptr<f32> -> tensor<64x96x!tt.ptr<f32>>
    tt.store %so, %o : tensor<64x96x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// W16-LABEL: @chain_128x160_w16
// W16: tt.dot {{.*}} -> tensor<128x64xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 4]
// W16: tt.dot {{.*}} -> tensor<128x160xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [4, 4]
tt.func @chain_128x160_w16(%pq: !tt.ptr<f16>, %pk: !tt.ptr<f16>, %pv: !tt.ptr<f16>, %po: !tt.ptr<f32>) {
  %sq = tt.splat %pq : !tt.ptr<f16> -> tensor<128x64x!tt.ptr<f16>>
  %q = tt.load %sq : tensor<128x64x!tt.ptr<f16>>
  %sk = tt.splat %pk : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
  %k = tt.load %sk : tensor<64x64x!tt.ptr<f16>>
  %sv = tt.splat %pv : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>>
  %v = tt.load %sv : tensor<64x160x!tt.ptr<f16>>
  %z = arith.constant dense<0.0> : tensor<128x64xf32>
  %s = tt.dot %q, %k, %z : tensor<128x64xf16> * tensor<64x64xf16> -> tensor<128x64xf32>
  %p = arith.truncf %s : tensor<128x64xf32> to tensor<128x64xf16>
  %zo = arith.constant dense<0.0> : tensor<128x160xf32>
  %o = tt.dot %p, %v, %zo : tensor<128x64xf16> * tensor<64x160xf16> -> tensor<128x160xf32>
  %so = tt.splat %po : !tt.ptr<f32> -> tensor<128x160x!tt.ptr<f32>>
  tt.store %so, %o : tensor<128x160x!tt.ptr<f32>>
  tt.return
}

// -----

// CHECK-LABEL: @siblings_big_first
// CHECK: tt.dot {{.*}} -> tensor<64x160xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]{{.*}}>
// CHECK: tt.dot {{.*}} -> tensor<64x96xf32, #ttg.nvidia_mma<{versionMajor = 2, versionMinor = 0, warpsPerCTA = [2, 2]{{.*}}>
tt.func @siblings_big_first(%pa: !tt.ptr<f16>, %pb1: !tt.ptr<f16>, %pb2: !tt.ptr<f16>, %po1: !tt.ptr<f32>, %po2: !tt.ptr<f32>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<64x64x!tt.ptr<f16>>
  %sb1 = tt.splat %pb1 : !tt.ptr<f16> -> tensor<64x160x!tt.ptr<f16>>
  %b1 = tt.load %sb1 : tensor<64x160x!tt.ptr<f16>>
  %sb2 = tt.splat %pb2 : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
  %b2 = tt.load %sb2 : tensor<64x96x!tt.ptr<f16>>
  %z1 = arith.constant dense<0.0> : tensor<64x160xf32>
  %z2 = arith.constant dense<0.0> : tensor<64x96xf32>
  %d1 = tt.dot %a, %b1, %z1 : tensor<64x64xf16> * tensor<64x160xf16> -> tensor<64x160xf32>
  %d2 = tt.dot %a, %b2, %z2 : tensor<64x64xf16> * tensor<64x96xf16> -> tensor<64x96xf32>
  %so1 = tt.splat %po1 : !tt.ptr<f32> -> tensor<64x160x!tt.ptr<f32>>
  tt.store %so1, %d1 : tensor<64x160x!tt.ptr<f32>>
  %so2 = tt.splat %po2 : !tt.ptr<f32> -> tensor<64x96x!tt.ptr<f32>>
  tt.store %so2, %d2 : tensor<64x96x!tt.ptr<f32>>
  tt.return
}

// -----

// The 16-row peer duplicates its m16 tile on M. Do not double that work
// by changing the inherited 2x2 split to 4x1 for this chain.
// CHECK-LABEL: @replicated_m_tile
// CHECK: tt.dot {{.*}} -> tensor<16x128xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2]
// CHECK: tt.dot {{.*}} -> tensor<64x80xf32, #ttg.nvidia_mma<{{.*}}warpsPerCTA = [2, 2]
tt.func @replicated_m_tile(%pa: !tt.ptr<f16>, %pb: !tt.ptr<f16>, %pc: !tt.ptr<f16>, %pd: !tt.ptr<f16>, %po1: !tt.ptr<f32>, %po2: !tt.ptr<f32>) {
  %pid = tt.get_program_id x : i32
  %pa1 = tt.addptr %pa, %pid : !tt.ptr<f16>, i32
  %sa = tt.splat %pa1 : !tt.ptr<f16> -> tensor<16x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<16x64x!tt.ptr<f16>>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x128x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x128x!tt.ptr<f16>>
  %z1 = arith.constant dense<0.0> : tensor<16x128xf32>
  %d1 = tt.dot %a, %b, %z1 : tensor<16x64xf16> * tensor<64x128xf16> -> tensor<16x128xf32>
  %so1 = tt.splat %po1 : !tt.ptr<f32> -> tensor<16x128x!tt.ptr<f32>>
  tt.store %so1, %d1 : tensor<16x128x!tt.ptr<f32>>
  %pc1 = tt.addptr %pc, %pid : !tt.ptr<f16>, i32
  %sc = tt.splat %pc1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>>
  %c = tt.load %sc : tensor<64x64x!tt.ptr<f16>>
  %sd = tt.splat %pd : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %d = tt.load %sd : tensor<64x80x!tt.ptr<f16>>
  %z2 = arith.constant dense<0.0> : tensor<64x80xf32>
  %d2 = tt.dot %c, %d, %z2 : tensor<64x64xf16> * tensor<64x80xf16> -> tensor<64x80xf32>
  %so2 = tt.splat %po2 : !tt.ptr<f32> -> tensor<64x80x!tt.ptr<f32>>
  tt.store %so2, %d2 : tensor<64x80x!tt.ptr<f32>>
  tt.return
}
