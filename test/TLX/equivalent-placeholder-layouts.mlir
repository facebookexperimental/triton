// RUN: triton-opt %s -pass-pipeline='builtin.module(triton-tlx-fixup{num-warps=4 target=hip:gfx950 num-ctas=1 threads-per-warp=64})' | FileCheck %s

// One register layout can reach an op under two placeholder spellings. A
// tt.dot result takes the type of its accumulator, which is pinned here to
// #tlx.user_layout<#mfma>. A view result takes the type that is inferred from
// its source. Here that type is the #ttg.linear form of #mfma. Retyping either
// value to the other spelling is undone by its producer on the next iteration,
// so the operand whose spelling differs from the one the op keeps is bridged
// at its use. The op keeps the first spelling that reconciliation finds.
//
// The inputs give each view result the pinned spelling so that the input IR
// verifies. The pass then infers the view result from its source.

// CHECK-DAG: #[[$MMA:.*]] = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], isTransposed = true}>
// CHECK-DAG: #[[$USER:.*]] = #tlx.user_layout<#[[$MMA]]>
// CHECK-DAG: #[[$LINEAR:.*]] = #ttg.linear<{register = {{\[\[0, 1\], \[0, 2\], \[0, 16\], \[0, 32\]\]}}, lane = {{\[\[1, 0\], \[2, 0\], \[4, 0\], \[8, 0\], \[0, 4\], \[0, 8\]\]}}, warp = {{\[\[16, 0\], \[32, 0\]\]}}, block = []}>

#mfma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], isTransposed = true}>
#mfma_pin = #tlx.no_verify_layout<#mfma>
#mfma_user_pin = #tlx.no_verify_layout<#tlx.user_layout<#mfma>>

module {
  // The addf keeps the view's spelling, which comes first, so the dot result
  // is bridged.
  // CHECK-LABEL: tt.func @addf_bridges_dot_result(
  // CHECK-NEXT: %[[ACC:.*]] = tlx.require_layout %{{.*}} : tensor<64x64xf32> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[ACC]] : {{.*}} -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[VIEW:.*]] = tt.reshape %{{.*}} : tensor<64x64xf32, #tlx.no_verify_layout<#[[$MMA]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: %[[BRIDGE:.*]] = tlx.require_layout %[[DOT]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: arith.addf %[[VIEW]], %[[BRIDGE]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: tt.return
  tt.func @addf_bridges_dot_result(
      %a: tensor<64x32xbf16>, %b: tensor<32x64xbf16>, %acc: tensor<64x64xf32>,
      %x: tensor<64x64xf32, #mfma_pin>) {
    %acc_pin = tlx.require_layout %acc
        : tensor<64x64xf32> -> tensor<64x64xf32, #mfma_user_pin>
    %dot = tt.dot %a, %b, %acc_pin
        : tensor<64x32xbf16> * tensor<32x64xbf16>
          -> tensor<64x64xf32, #mfma_user_pin>
    %view = tt.reshape %x
        : tensor<64x64xf32, #mfma_pin> -> tensor<64x64xf32, #mfma_user_pin>
    %sum = arith.addf %view, %dot : tensor<64x64xf32, #mfma_user_pin>
    tt.return
  }

  // The same values with the addf operands swapped: the addf keeps the dot's
  // spelling, so the view result is bridged.
  // CHECK-LABEL: tt.func @addf_bridges_view_result(
  // CHECK-NEXT: %[[ACC:.*]] = tlx.require_layout %{{.*}} : tensor<64x64xf32> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[ACC]] : {{.*}} -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[VIEW:.*]] = tt.reshape %{{.*}} : tensor<64x64xf32, #tlx.no_verify_layout<#[[$MMA]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: %[[BRIDGE:.*]] = tlx.require_layout %[[VIEW]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: arith.addf %[[DOT]], %[[BRIDGE]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: tt.return
  tt.func @addf_bridges_view_result(
      %a: tensor<64x32xbf16>, %b: tensor<32x64xbf16>, %acc: tensor<64x64xf32>,
      %x: tensor<64x64xf32, #mfma_pin>) {
    %acc_pin = tlx.require_layout %acc
        : tensor<64x64xf32> -> tensor<64x64xf32, #mfma_user_pin>
    %dot = tt.dot %a, %b, %acc_pin
        : tensor<64x32xbf16> * tensor<32x64xbf16>
          -> tensor<64x64xf32, #mfma_user_pin>
    %view = tt.reshape %x
        : tensor<64x64xf32, #mfma_pin> -> tensor<64x64xf32, #mfma_user_pin>
    %sum = arith.addf %dot, %view : tensor<64x64xf32, #mfma_user_pin>
    tt.return
  }

  // The scf.if result keeps the dot's spelling, so the view yield is bridged.
  // CHECK-LABEL: tt.func @if_bridges_view_yield(
  // CHECK-NEXT: %[[ACC:.*]] = tlx.require_layout %{{.*}} : tensor<64x64xf32> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[ACC]] : {{.*}} -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[VIEW:.*]] = tt.reshape %{{.*}} : tensor<64x64xf32, #tlx.no_verify_layout<#[[$MMA]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: scf.if %{{.*}} -> (tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>) {
  // CHECK-NEXT: %[[BRIDGE:.*]] = tlx.require_layout %[[VIEW]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: scf.yield %[[BRIDGE]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: } else {
  // CHECK-NEXT: scf.yield %[[DOT]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: }
  // CHECK-NEXT: tt.return
  tt.func @if_bridges_view_yield(
      %cond: i1, %a: tensor<64x32xbf16>, %b: tensor<32x64xbf16>,
      %acc: tensor<64x64xf32>, %x: tensor<64x64xf32, #mfma_pin>) {
    %acc_pin = tlx.require_layout %acc
        : tensor<64x64xf32> -> tensor<64x64xf32, #mfma_user_pin>
    %dot = tt.dot %a, %b, %acc_pin
        : tensor<64x32xbf16> * tensor<32x64xbf16>
          -> tensor<64x64xf32, #mfma_user_pin>
    %view = tt.reshape %x
        : tensor<64x64xf32, #mfma_pin> -> tensor<64x64xf32, #mfma_user_pin>
    %result = scf.if %cond -> (tensor<64x64xf32, #mfma_user_pin>) {
      scf.yield %view : tensor<64x64xf32, #mfma_user_pin>
    } else {
      scf.yield %dot : tensor<64x64xf32, #mfma_user_pin>
    }
    tt.return
  }

  // A loop-carried accumulator: the loop keeps the spelling of its init, so
  // the yielded view of the dot result is bridged.
  // CHECK-LABEL: tt.func @for_bridges_view_yield(
  // CHECK-NEXT: arith.constant 0 : i32
  // CHECK-NEXT: arith.constant 1 : i32
  // CHECK-NEXT: %[[ACC:.*]] = tlx.require_layout %{{.*}} : tensor<64x64xf32> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: scf.for {{.*}} iter_args(%[[CARRIED:[^ ]+]] = %[[ACC]]) -> (tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>)
  // CHECK-NEXT: %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[CARRIED]] : {{.*}} -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[VIEW:.*]] = tt.reshape %[[DOT]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: %[[BRIDGE:.*]] = tlx.require_layout %[[VIEW]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: scf.yield %[[BRIDGE]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: }
  // CHECK-NEXT: tt.return
  tt.func @for_bridges_view_yield(
      %n: i32, %a: tensor<64x32xbf16>, %b: tensor<32x64xbf16>,
      %acc: tensor<64x64xf32>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %acc_pin = tlx.require_layout %acc
        : tensor<64x64xf32> -> tensor<64x64xf32, #mfma_user_pin>
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%carried = %acc_pin)
        -> (tensor<64x64xf32, #mfma_user_pin>) : i32 {
      %dot = tt.dot %a, %b, %carried
          : tensor<64x32xbf16> * tensor<32x64xbf16>
            -> tensor<64x64xf32, #mfma_user_pin>
      %view = tt.reshape %dot
          : tensor<64x64xf32, #mfma_user_pin>
            -> tensor<64x64xf32, #mfma_user_pin>
      scf.yield %view : tensor<64x64xf32, #mfma_user_pin>
    }
    tt.return
  }

  // A pinned tlx.require_layout result keeps its #tlx.user_layout spelling.
  // It is bridged at the addf, not retyped to the view's spelling.
  // CHECK-LABEL: tt.func @addf_keeps_require_layout_pin(
  // CHECK-NEXT: %[[PIN:.*]] = tlx.require_layout %{{.*}} : tensor<64x64xf32> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>>
  // CHECK-NEXT: %[[VIEW:.*]] = tt.reshape %{{.*}} : tensor<64x64xf32, #tlx.no_verify_layout<#[[$MMA]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: %[[BRIDGE:.*]] = tlx.require_layout %[[PIN]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$USER]]>> -> tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: arith.addf %[[VIEW]], %[[BRIDGE]] : tensor<64x64xf32, #tlx.no_verify_layout<#[[$LINEAR]]>>
  // CHECK-NEXT: tt.return
  tt.func @addf_keeps_require_layout_pin(
      %acc: tensor<64x64xf32>, %x: tensor<64x64xf32, #mfma_pin>) {
    %acc_pin = tlx.require_layout %acc
        : tensor<64x64xf32> -> tensor<64x64xf32, #mfma_user_pin>
    %view = tt.reshape %x
        : tensor<64x64xf32, #mfma_pin> -> tensor<64x64xf32, #mfma_user_pin>
    %sum = arith.addf %view, %acc_pin : tensor<64x64xf32, #mfma_user_pin>
    tt.return
  }
}
