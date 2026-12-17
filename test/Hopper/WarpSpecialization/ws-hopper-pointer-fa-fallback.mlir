// RUN: split-file %s %t
// RUN: sed -e 's/arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}/arg2: !tt.tensordesc<64x64xf16, #shared>/' -e '/^ *%45 = tt.splat/d' -e 's/^      %104 = tt.load .*/      %104 = tt.descriptor_load %arg2[%arg6, %c0_i32] {loop.cluster = 1 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<64x64xf16, #shared> -> tensor<64x64xf16, #blocked>/' -e 's/, ttg.partition.types = \["correction", "load", "computation"\]//' %t/base.mlir > %t.descriptor-v.mlir
// RUN: sed -e 's/arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}/arg1: !tt.tensordesc<64x64xf16, #shared>/' -e '/^ *%41 = tt.splat/d' -e '/^ *%k_stage = ttg.convert_layout/d' -e 's/^      %84 = tt.load .*/      %84 = tt.descriptor_load %arg1[%arg6, %c0_i32] {loop.cluster = 1 : i32, loop.stage = 0 : i32, ttg.partition = array<i32: 1>} : !tt.tensordesc<64x64xf16, #shared> -> tensor<64x64xf16, #staged>/' -e 's/local_alloc %k_stage {loop.cluster = 0 : i32, loop.stage = 1 : i32}/local_alloc %84 {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 1>}/' -e '/expected-warning/d' -e 's/@relu_pointer_kv_attention/@relu_descriptor_k_pointer_v_attention/' %t/base.mlir > %t.descriptor-k.mlir
// RUN: triton-opt %t.descriptor-k.mlir --nvgpu-warp-specialization="capability=90 num-stages=2 smem-budget=232448" 2>&1 | FileCheck %s --check-prefix=PV --implicit-check-not="Hopper AutoWS does not support pointer-loaded shared"
// RUN: sed -e 's/"tt.reduce"(%98)/"tt.reduce"(%old_score)/' -e 's/%arg4: i32 {tt.divisibility = 16 : i32})/%arg4: i32, %independent: tensor<64x64xf32, #mma>)/' -e 's/arith.truncf %98/arith.truncf %independent/' -e '/^  tt.func/s/-> (tensor<64x64xf32, #mma>,/-> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>,/' -e '/^    tt.return/s/%46#0, %46#2 : tensor<64x64xf32, #mma>,/%46#0, %46#1, %46#2 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>,/' -e 's/a pointer-staged dot feeds a WGMMA operand/a loop carry depends on a pointer-staged dot/' -e 's/warp_group_dot %39, %86, %cst_4/warp_group_dot %39, %86, %old_score/' %t.descriptor-v.mlir > %t.delayed.mlir
// RUN: sed -e '/^ *%114 = /,/^ *%115 = /d' -e 's/scf.yield %112, %87, %115/scf.yield %112, %87, %arg9/' -e 's/warp_group_dot %39, %86, %old_score/warp_group_dot %39, %86, %cst_4/' -e '/expected-warning/d' -e 's/@relu_pointer_kv_attention/@score_output/' %t.delayed.mlir > %t.score-output.mlir
// RUN: awk '/^    %cst_4 =/ {print; print "    %init_score = arith.constant dense<0.0> : tensor<64x64xf32, #blocked>"; next} /^      scf.yield/ {print "      %out_score = ttg.convert_layout %87 {ttg.partition = array<i32: 2>} : tensor<64x64xf32, #mma> -> tensor<64x64xf32, #blocked>"; sub(/%112, %87/, "%112, %out_score")} {sub(/%old_score = %cst_4/, "%old_score = %init_score"); sub(/#mma>, tensor<64x64xf32, #mma>, tensor<64xf32/, "#mma>, tensor<64x64xf32, #blocked>, tensor<64xf32"); print}' %t.score-output.mlir > %t.score-layout.mlir
// RUN: triton-opt %t.score-layout.mlir --nvgpu-warp-specialization="capability=90 num-stages=2 smem-budget=232448" 2>&1 | FileCheck %s --check-prefix=PV --implicit-check-not="Hopper AutoWS does not support pointer-loaded shared"
// RUN: sed -e '/^ *%114 = /,/^ *%115 = /d' -e 's/scf.yield %112, %87, %115/scf.yield %112, %old_score, %arg9/' -e 's/@relu_pointer_kv_attention/@pv_only/' %t.descriptor-v.mlir > %t.pv-only.mlir
// RUN: sed -e '/^ *%98 = /d' -e 's/arith.truncf %98/arith.truncf %87/' -e 's/@pv_only/@pointer_w1_descriptor_w2/' %t.pv-only.mlir > %t.back-to-back.mlir
// RUN: sed -e 's/scf.yield %112, %87, %115/scf.yield %112, %112, %115/' -e 's/arith.truncf %98/arith.truncf %old_score/' %t.descriptor-k.mlir | awk '/^    %46:3/ {print "    // expected-warning @+1 {{Hopper AutoWS does not support pointer-loaded shared WGMMA operands: a pointer-staged dot feeds a WGMMA operand}}"} {print}' > %t.non-acc-pv.mlir
// RUN: awk '/^      %k_stage =/ {print "      %kt = tt.trans %84 {order = array<i32: 1, 0>} : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>>"} {print}' %t.pv-only.mlir | sed -e '/^      %k_stage =/s/convert_layout %84/convert_layout %kt/; /^      %k_stage =/s/#blocked>/#ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>>/' > %t.transpose.mlir
// RUN: sed -e '/^ *%[48][14] =/s/64x64x!tt.ptr<f16>, #blocked/4096x!tt.ptr<f16>, #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>/' -e 's/convert_layout %84/convert_layout %rk/' %t.pv-only.mlir | awk '/^      %k_stage =/ {print "      %rk = tt.reshape %84 : tensor<4096xf16, #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>> -> tensor<64x64xf16, #blocked>"} {print}' > %t.reshape.mlir
// RUN: awk '/^      %85 =/ {print "      %relay = ttg.local_alloc %k_stage : (tensor<64x64xf16, #staged>) -> !ttg.memdesc<64x64xf16, #shared, #smem>"; print "      %again = ttg.local_load %relay : !ttg.memdesc<64x64xf16, #shared, #smem> -> tensor<64x64xf16, #staged>"; sub(/local_alloc %k_stage/, "local_alloc %again")} {print}' %t.pv-only.mlir > %t.reload.mlir
// RUN: awk '/^      %85 =/ {print "      %choose = arith.cmpi eq, %arg6, %c0_i32 : i32\n      %branch_k = scf.if %choose -> (tensor<64x64xf16, #staged>) {\n        scf.yield %k_stage : tensor<64x64xf16, #staged>\n      } else {\n        %empty_k = arith.constant dense<0.0> : tensor<64x64xf16, #staged>\n        scf.yield %empty_k : tensor<64x64xf16, #staged>\n      }"; sub(/local_alloc %k_stage/, "local_alloc %branch_k")} {print}' %t.pv-only.mlir > %t.conditional.mlir
// RUN: awk -v opening=%t/persistent-open -v closing=%t/persistent-close '/^      %87 =/ {while ((getline l < opening)>0) print l; sub(/%87 =/,"%inner_dot ="); sub(/%86, %cst_4/,"%86, %inner_acc"); print; while ((getline l < closing)>0) print l; next} {sub(/ttg.warp_specialize.tag = 0 : i32/, "tt.warp_specialize"); print}' %t.pv-only.mlir > %t.persistent.mlir
// RUN: sed -e '/^  tt.func/s/arg1: !tt.ptr<f16>/arg1: !tt.ptr<f8E4M3FN>/' -e '/^ *%[48][14] =/s/!tt.ptr<f16>/!tt.ptr<f8E4M3FN>/g' -e '/^      %k_stage =/s/ttg.convert_layout %84/ttg.convert_layout %wide/' %t.pv-only.mlir | awk '/^      %k_stage =/ {print "      %wide = tt.fp_to_fp %84 : tensor<64x64xf8E4M3FN, #blocked> -> tensor<64x64xf16, #blocked>"} {print}' > %t.elementwise.mlir
// RUN: awk 'FNR == 1 && NR != 1 {print "// -----"} !/^\/\/ RUN:/ {print}' %t/base.mlir %t.delayed.mlir %t.pv-only.mlir %t.back-to-back.mlir %t.non-acc-pv.mlir %t.transpose.mlir %t.reshape.mlir %t.reload.mlir %t.conditional.mlir %t.persistent.mlir %t.elementwise.mlir | triton-opt -split-input-file --nvgpu-warp-specialization="capability=90 num-stages=2 smem-budget=232448" --verify-diagnostics | FileCheck %s --implicit-check-not=ttg.warp_specialize --implicit-check-not=tt.warp_specialize --implicit-check-not=ttg.partition --implicit-check-not=async_task_id --implicit-check-not=ttg.ws_generated_barrier --implicit-check-not=ttng.warp_group_dot
// H100 measured both outputs correct with base WS when QK only feeds its own output slot.
// PV: ttg.warp_specialize(
// PV: partition0(
// PV: ttng.async_tma_copy_global_to_local
// CHECK-COUNT-22: ttng.warp_group_dot
//--- base.mlir
#blocked = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#staged = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.nvidia_mma<{versionMajor = 3, versionMinor = 0, warpsPerCTA = [4, 1], instrShape = [16, 64, 16]}>
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#shared1 = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = true, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.cluster-dim-x" = 1 : i32, "ttg.cluster-dim-y" = 1 : i32, "ttg.cluster-dim-z" = 1 : i32, ttg.early_tma_store_lowering = true, ttg.min_reg_auto_ws = 24 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32, ttg.use_meta_ws = true, "ttng.two-ctas" = false} {
  tt.func private @relu_pointer_kv_attention(%q: !tt.tensordesc<64x64xf16, #shared>, %arg1: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %arg4: i32 {tt.divisibility = 16 : i32}) -> (tensor<64x64xf32, #mma>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>) {
    %c64_i32 = arith.constant 64 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    %cst_4 = arith.constant dense<0.000000e+00> : tensor<64x64xf32, #mma>
    %half = arith.constant dense<0.5> : tensor<64x64xf32, #mma>
    %38 = tt.descriptor_load %q[%c0_i32, %c0_i32] : !tt.tensordesc<64x64xf16, #shared> -> tensor<64x64xf16, #blocked>
    %39 = ttg.local_alloc %38 : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem>
    %41 = tt.splat %arg1 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #blocked>
    %45 = tt.splat %arg2 : !tt.ptr<f16> -> tensor<64x64x!tt.ptr<f16>, #blocked>
    // expected-warning @+1 {{Hopper AutoWS does not support pointer-loaded shared WGMMA operands: a pointer-staged dot feeds a WGMMA operand}}
    %46:3 = scf.for %arg6 = %c0_i32 to %arg4 step %c64_i32 iter_args(%arg7 = %cst_4, %old_score = %cst_4, %arg9 = %cst_1) -> (tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>)  : i32 {
      %84 = tt.load %41 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<64x64x!tt.ptr<f16>, #blocked>
      %k_stage = ttg.convert_layout %84 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<64x64xf16, #blocked> -> tensor<64x64xf16, #staged>
      %85 = ttg.local_alloc %k_stage {loop.cluster = 0 : i32, loop.stage = 1 : i32} : (tensor<64x64xf16, #staged>) -> !ttg.memdesc<64x64xf16, #shared, #smem>
      %86 = ttg.memdesc_trans %85 {loop.cluster = 0 : i32, loop.stage = 1 : i32, order = array<i32: 1, 0>} : !ttg.memdesc<64x64xf16, #shared, #smem> -> !ttg.memdesc<64x64xf16, #shared1, #smem>
      %87 = ttng.warp_group_dot %39, %86, %cst_4 {inputPrecision = 0 : i32, loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 2>} : !ttg.memdesc<64x64xf16, #shared, #smem> * !ttg.memdesc<64x64xf16, #shared1, #smem> -> tensor<64x64xf32, #mma>
      %98 = arith.maxnumf %87, %cst_4 {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 2>} : tensor<64x64xf32, #mma>
      %104 = tt.load %45 {loop.cluster = 1 : i32, loop.stage = 0 : i32} : tensor<64x64x!tt.ptr<f16>, #blocked>
      %105 = ttg.local_alloc %104 {loop.cluster = 0 : i32, loop.stage = 1 : i32} : (tensor<64x64xf16, #blocked>) -> !ttg.memdesc<64x64xf16, #shared, #smem>
      %110 = arith.truncf %98 {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 2>} : tensor<64x64xf32, #mma> to tensor<64x64xf16, #mma>
      %111 = ttg.convert_layout %110 {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 0>} : tensor<64x64xf16, #mma> -> tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>>
      %carry_acc = arith.mulf %arg7, %half {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 0>} : tensor<64x64xf32, #mma>
      %112 = ttng.warp_group_dot %111, %105, %carry_acc {inputPrecision = 0 : i32, loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 0>} : tensor<64x64xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 2}>> * !ttg.memdesc<64x64xf16, #shared, #smem> -> tensor<64x64xf32, #mma>
      %114 = "tt.reduce"(%98) <{axis = 1 : i32, reduction_ordering = "unordered"}> ({
      ^bb0(%arg10: f32, %arg11: f32):
        %116 = arith.addf %arg10, %arg11 {ttg.partition = array<i32: 2>} : f32
        tt.reduce.return %116 {ttg.partition = array<i32: 2>} : f32
      }) {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 2>} : (tensor<64x64xf32, #mma>) -> tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      %115 = arith.addf %arg9, %114 {loop.cluster = 0 : i32, loop.stage = 1 : i32, ttg.partition = array<i32: 2>} : tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>
      scf.yield %112, %87, %115 : tensor<64x64xf32, #mma>, tensor<64x64xf32, #mma>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>
    } {tt.scheduled_max_stage = 1 : i32, ttg.partition.stages = [0 : i32, 0 : i32, 0 : i32], ttg.partition.types = ["correction", "load", "computation"], ttg.warp_specialize.tag = 0 : i32}
    tt.return %46#0, %46#2 : tensor<64x64xf32, #mma>, tensor<64xf32, #ttg.slice<{dim = 1, parent = #mma}>>
  }
}
//--- persistent-open
      %87 = scf.for %inner = %c0_i32 to %arg4 step %c64_i32 iter_args(%inner_acc = %cst_4) -> (tensor<64x64xf32, #mma>) : i32 {
//--- persistent-close
        scf.yield %inner_dot : tensor<64x64xf32, #mma>
      } {tt.scheduled_max_stage = 1 : i32, ttg.partition = array<i32: 2>}
