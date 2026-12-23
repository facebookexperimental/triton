// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -canonicalize \
// RUN:   -triton-npot-pad="target=hip:gfx950 num-warps=4 threads-per-warp=64 num-stages=2 use-async-copy=true" \
// RUN:   -convert-triton-to-tritongpu="target=hip:gfx950 num-warps=4 threads-per-warp=64" \
// RUN:   -tritongpu-coalesce -tritonamdgpu-coalesce-buffer-ops \
// RUN:   -tritongpu-remove-layout-conversions -tritongpu-F32DotTC \
// RUN:   -tritongpu-remove-layout-conversions -tritongpu-optimize-thread-locality \
// RUN:   -tritonamdgpu-lower-barrier-ops -tritonamdgpu-accelerate-matmul="gfx-arch=gfx950" \
// RUN:   -tlx-insert-require-layout -tlx-propagate-layout -tlx-storage-alias-lowering \
// RUN:   -tlx-resolve-placeholder-layouts -tlx-rewrite-local-alias \
// RUN:   -tritongpu-remove-layout-conversions -tritonamdgpu-optimize-epilogue \
// RUN:   -tritonamdgpu-optimize-dot-operands="gfx-arch=gfx950" \
// RUN:   -tritonamdgpu-hoist-layout-conversions -tritonamdgpu-sink-layout-conversions \
// RUN:   -tritongpu-fuse-nested-loops -canonicalize -triton-licm -canonicalize \
// RUN:   -tritonamdgpu-optimize-descriptor-encoding -tritonamdgpu-schedule-loops="num_stages=2" \
// RUN:   -tritonamdgpu-pipeline="use_async_copy=true use_pingpong=true" \
// RUN:   -tritonamdgpu-coalesce-async-copy="gfx-arch=gfx950 use_async_copy=true" \
// RUN:   -tritonamdgpu-convert-tensor-ops -canonicalize -tritongpu-remove-layout-conversions \
// RUN:   -tritongpu-reduce-data-duplication -tlx-finalize-user-layouts \
// RUN:   -tritonamdgpu-move-up-prologue-loads -tritonamdgpu-block-pingpong="num-stages=2" \
// RUN:   -tritonamdgpu-canonicalize-pointers -canonicalize \
// RUN:   -tritonamdgpu-convert-buffer-ops="gfx-arch=gfx950" -tritonamdgpu-optimize-buffer-op-ptr \
// RUN:   -tritonamdgpu-prepare-if-combining -canonicalize -tlx-propagate-layout -cse -symbol-dce \
// RUN:   -tritonamdgpu-normalize-warp-pipeline -tritonamdgpu-warp-pipeline -tlx-dump-layout \
// RUN:   -o %t
// RUN: FileCheck %s --check-prefix=TTGIR < %t
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %t --convert-scf-to-cf --allocate-amdgpu-shared-memory \
// RUN:   --triton-amdgpu-membar=gfx-arch=gfx950 --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 \
// RUN:   -canonicalize -cse | FileCheck %s --check-prefix=LLVM --implicit-check-not=llvm.cond_br

// The padded V load needs a zero fill so its masked lanes do not branch in
// the KV loop. The causal score predicate is independent of the head mask.
// TTGIR-LABEL: tt.func public @causal_attention
// TTGIR: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<64x256xbf16, #linear{{[0-9]*}}>
// TTGIR: scf.for
// TTGIR: %[[KEEP:.*]] = arith.cmpi sge, {{.*}} : tensor<64x64xi32, #[[QK:mma[0-9]*]]>
// TTGIR: arith.select %[[KEEP]], {{.*}} : tensor<64x64xi1, #[[QK]]>
// TTGIR: amdg.buffer_load_to_local %arg2[{{.*}}] mask = %{{[0-9]+}} other = %[[ZERO]] into
// TTGIR: tt.dot
// LLVM-LABEL: llvm.func @causal_attention
// LLVM: rocdl.raw.ptr.buffer.load.async.lds
// LLVM: llvm.cond_br
// LLVM: rocdl.mfma
// LLVM: llvm.return

tt.func public @causal_attention(
    %Q: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
    %K: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
    %V: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
    %O: !tt.ptr<bf16> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
  %c0 = arith.constant 0 : i32
  %c64 = arith.constant 64 : i32
  %n = arith.constant 4096 : i32
  %pid = tt.get_program_id x : i32
  %base = arith.muli %pid, %c64 : i32
  %basev = tt.splat %base : i32 -> tensor<64xi32>
  %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %range_d = tt.make_range {start = 0 : i32, end = 192 : i32} : tensor<192xi32>
  %ix = arith.addi %basev, %r : tensor<64xi32>
  %ixm = tt.expand_dims %ix {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %col = tt.expand_dims %range_d {axis = 0 : i32} : tensor<192xi32> -> tensor<1x192xi32>
  %cols = tt.broadcast %col : tensor<1x192xi32> -> tensor<64x192xi32>
  %stride = arith.constant dense<192> : tensor<64x1xi32>
  %seed = arith.constant dense<0.0> : tensor<64x192xf32>
  %rowsum = arith.constant dense<0.0> : tensor<64xf32>
  %rowmax = arith.constant dense<0xFF800000> : tensor<64xf32>
  %scorezero = arith.constant dense<0.0> : tensor<64x64xf32>
  %inf = arith.constant dense<0xFF800000> : tensor<64x64xf32>
  %scale = arith.constant dense<0.07216878> : tensor<64x64xf32>
  %q_rows = arith.muli %ixm, %stride : tensor<64x1xi32>
  %q_row_b = tt.broadcast %q_rows : tensor<64x1xi32> -> tensor<64x192xi32>
  %q_ind = arith.addi %q_row_b, %cols : tensor<64x192xi32>
  %q_p = tt.splat %Q : !tt.ptr<bf16> -> tensor<64x192x!tt.ptr<bf16>>
  %q_ptr = tt.addptr %q_p, %q_ind : tensor<64x192x!tt.ptr<bf16>>, tensor<64x192xi32>
  %q = tt.load %q_ptr : tensor<64x192x!tt.ptr<bf16>>
  %out:3 = scf.for %iv = %c0 to %n step %c64 iter_args(%m = %rowmax, %l = %rowsum, %acc = %seed) -> (tensor<64xf32>, tensor<64xf32>, tensor<64x192xf32>) : i32 {
    %ivs = tt.splat %iv : i32 -> tensor<64xi32>
    %keyix = arith.addi %ivs, %r : tensor<64xi32>
    %keyrow = tt.expand_dims %keyix {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
    %k_rows = arith.muli %keyrow, %stride : tensor<64x1xi32>
    %k_row_b = tt.broadcast %k_rows : tensor<64x1xi32> -> tensor<64x192xi32>
    %k_ind = arith.addi %k_row_b, %cols : tensor<64x192xi32>
    %k_p = tt.splat %K : !tt.ptr<bf16> -> tensor<64x192x!tt.ptr<bf16>>
    %k_ptr = tt.addptr %k_p, %k_ind : tensor<64x192x!tt.ptr<bf16>>, tensor<64x192xi32>
    %k = tt.load %k_ptr : tensor<64x192x!tt.ptr<bf16>>
    %kt = tt.trans %k {order = array<i32: 1, 0>} : tensor<64x192xbf16> -> tensor<192x64xbf16>
    %dots = tt.dot %q, %kt, %scorezero : tensor<64x192xbf16> * tensor<192x64xbf16> -> tensor<64x64xf32>
    %scaled = arith.mulf %dots, %scale : tensor<64x64xf32>
    %kay = tt.expand_dims %keyix {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %nx = tt.broadcast %kay : tensor<1x64xi32> -> tensor<64x64xi32>
    %mx = tt.broadcast %ixm : tensor<64x1xi32> -> tensor<64x64xi32>
    %keep = arith.cmpi sge, %mx, %nx : tensor<64x64xi32>
    %causal = arith.select %keep, %scaled, %inf : tensor<64x64xi1>, tensor<64x64xf32>
    %newmax = "tt.reduce"(%causal) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %max = arith.maximumf %a, %b : f32
        tt.reduce.return %max : f32
    }) : (tensor<64x64xf32>) -> tensor<64xf32>
    %max = arith.maximumf %newmax, %m : tensor<64xf32>
    %diff = arith.subf %m, %max : tensor<64xf32>
    %alpha = math.exp %diff : tensor<64xf32>
    %maxm = tt.expand_dims %max {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %maxb = tt.broadcast %maxm : tensor<64x1xf32> -> tensor<64x64xf32>
    %centered = arith.subf %causal, %maxb : tensor<64x64xf32>
    %p = math.exp %centered : tensor<64x64xf32>
    %pb = arith.truncf %p : tensor<64x64xf32> to tensor<64x64xbf16>
    %sum = "tt.reduce"(%p) <{axis = 1 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
    }) : (tensor<64x64xf32>) -> tensor<64xf32>
    %v_rows = arith.muli %keyrow, %stride : tensor<64x1xi32>
    %v_row_b = tt.broadcast %v_rows : tensor<64x1xi32> -> tensor<64x192xi32>
    %v_ind = arith.addi %v_row_b, %cols : tensor<64x192xi32>
    %v_p = tt.splat %V : !tt.ptr<bf16> -> tensor<64x192x!tt.ptr<bf16>>
    %v_ptr = tt.addptr %v_p, %v_ind : tensor<64x192x!tt.ptr<bf16>>, tensor<64x192xi32>
    %v = tt.load %v_ptr : tensor<64x192x!tt.ptr<bf16>>
    %pv = tt.dot %pb, %v, %seed : tensor<64x64xbf16> * tensor<64x192xbf16> -> tensor<64x192xf32>
    %alpham = tt.expand_dims %alpha {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
    %alphab = tt.broadcast %alpham : tensor<64x1xf32> -> tensor<64x192xf32>
    %oldacc = arith.mulf %acc, %alphab : tensor<64x192xf32>
    %accum = arith.addf %oldacc, %pv : tensor<64x192xf32>
    %oldl = arith.mulf %l, %alpha : tensor<64xf32>
    %accuml = arith.addf %oldl, %sum : tensor<64xf32>
    scf.yield %max, %accuml, %accum : tensor<64xf32>, tensor<64xf32>, tensor<64x192xf32>
  }
  %outsm = tt.expand_dims %out#1 {axis = 1 : i32} : tensor<64xf32> -> tensor<64x1xf32>
  %outsb = tt.broadcast %outsm : tensor<64x1xf32> -> tensor<64x192xf32>
  %float = arith.divf %out#2, %outsb : tensor<64x192xf32>
  %stored = arith.truncf %float : tensor<64x192xf32> to tensor<64x192xbf16>
  %o_rows = arith.muli %ixm, %stride : tensor<64x1xi32>
  %o_row_b = tt.broadcast %o_rows : tensor<64x1xi32> -> tensor<64x192xi32>
  %o_ind = arith.addi %o_row_b, %cols : tensor<64x192xi32>
  %o_p = tt.splat %O : !tt.ptr<bf16> -> tensor<64x192x!tt.ptr<bf16>>
  %o_ptr = tt.addptr %o_p, %o_ind : tensor<64x192x!tt.ptr<bf16>>, tensor<64x192xi32>
  tt.store %o_ptr, %stored : tensor<64x192x!tt.ptr<bf16>>
  tt.return
}
