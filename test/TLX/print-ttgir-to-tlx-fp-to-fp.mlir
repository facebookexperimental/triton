// RUN: triton-opt --tlx-print-ttgir-to-tlx %s | FileCheck %s

// tt.fp_to_fp is spelled as `.to(dtype)`, keeping a non-default rounding mode,
// except where AMD dot legalization inserted it to promote a dot operand:
// recompiling the generated TLX re-inserts that one, and spelling it would hand
// tl.dot f32 operands instead.

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#dotA = #ttg.dot_op<{opIdx = 0, parent = #blocked}>
#dotB = #ttg.dot_op<{opIdx = 1, parent = #blocked}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx942", "ttg.threads-per-warp" = 64 : i32} {

  // CHECK-LABEL: def dot_operand_promotion_is_erased(
  // CHECK-NOT: fp_to_fp
  // CHECK-NOT: .to(
  // CHECK: tl.dot(arg0, arg1,
  tt.func public @dot_operand_promotion_is_erased(%a: tensor<32x32xbf16, #dotA>, %b: tensor<32x32xbf16, #dotB>, %out: tensor<32x32x!tt.ptr<f32>, #blocked>) attributes {noinline = false} {
    %zero = arith.constant dense<0.000000e+00> : tensor<32x32xf32, #blocked>
    %a32 = tt.fp_to_fp %a : tensor<32x32xbf16, #dotA> -> tensor<32x32xf32, #dotA>
    %b32 = tt.fp_to_fp %b : tensor<32x32xbf16, #dotB> -> tensor<32x32xf32, #dotB>
    %d = tt.dot %a32, %b32, %zero : tensor<32x32xf32, #dotA> * tensor<32x32xf32, #dotB> -> tensor<32x32xf32, #blocked>
    tt.store %out, %d : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // CHECK-LABEL: def standard_cast_outside_dot_is_spelled(
  // CHECK: arg0.to(tl.float32)
  tt.func public @standard_cast_outside_dot_is_spelled(%x: tensor<32x32xbf16, #blocked>, %out: tensor<32x32x!tt.ptr<f32>, #blocked>) attributes {noinline = false} {
    %x32 = tt.fp_to_fp %x : tensor<32x32xbf16, #blocked> -> tensor<32x32xf32, #blocked>
    %y = arith.addf %x32, %x32 : tensor<32x32xf32, #blocked>
    tt.store %out, %y : tensor<32x32x!tt.ptr<f32>, #blocked>
    tt.return
  }

  // CHECK-LABEL: def fp8_downcast_is_spelled(
  // CHECK-NOT: fp_downcast_rounding
  // CHECK: tl.store(arg1, arg0.to(tl.float8e4b8))
  tt.func public @fp8_downcast_is_spelled(%x: tensor<32x32xf32, #blocked>, %out: tensor<32x32x!tt.ptr<f8E4M3FNUZ>, #blocked>) attributes {noinline = false} {
    %y = tt.fp_to_fp %x, rounding = rtne : tensor<32x32xf32, #blocked> -> tensor<32x32xf8E4M3FNUZ, #blocked>
    tt.store %out, %y : tensor<32x32x!tt.ptr<f8E4M3FNUZ>, #blocked>
    tt.return
  }

  // CHECK-LABEL: def rtz_downcast_keeps_rounding(
  // CHECK: tl.store(arg1, arg0.to(tl.float16, fp_downcast_rounding="rtz"))
  tt.func public @rtz_downcast_keeps_rounding(%x: tensor<32x32xf32, #blocked>, %out: tensor<32x32x!tt.ptr<f16>, #blocked>) attributes {noinline = false} {
    %y = tt.fp_to_fp %x, rounding = rtz : tensor<32x32xf32, #blocked> -> tensor<32x32xf16, #blocked>
    tt.store %out, %y : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
