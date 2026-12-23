// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 --verify-diagnostics

#mma32 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
#padding = #ttg.padded_shared<[64:+1] {order = [0, 1], shape = [16, 64]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @ds_transpose_fp4_padding_unaligned(%arg0: !ttg.memdesc<16x64xi8, #padding, #smem, mutable>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    // expected-error @+2 {{padded shared layout can split or misalign a ds_read_tr chunk, and amdg.local_load_packed_transposed has no fallback lowering}}
    // expected-error @+1 {{failed to legalize operation 'amdg.local_load_packed_transposed'}}
    %0 = amdg.local_load_packed_transposed %arg0 : !ttg.memdesc<16x64xi8, #padding, #smem, mutable> -> tensor<32x32xi8, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    %ptr = tt.splat %arg1 : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    tt.store %ptr, %0 : tensor<32x32x!tt.ptr<i8>, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    tt.return
  }
}

// -----

#mma32 = #ttg.amd_mfma<{version = 4, warpsPerCTA = [2, 2], instrShape = [32, 32, 16], isTransposed = true}>
#padding_trailing = #ttg.padded_shared<[1024:+1] {order = [0, 1], shape = [16, 64]}>
#smem = #ttg.shared_memory

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  // The pad is past one buffer, but buffer 1 starts at byte 1025.
  tt.func @ds_transpose_fp4_indexed_trailing_padding(%arg0: !ttg.memdesc<2x16x64xi8, #padding_trailing, #smem, mutable>, %arg1: !tt.ptr<i8> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32}) {
    %c1 = arith.constant 1 : i32
    %buffer = ttg.memdesc_index %arg0[%c1] : !ttg.memdesc<2x16x64xi8, #padding_trailing, #smem, mutable> -> !ttg.memdesc<16x64xi8, #padding_trailing, #smem, mutable>
    // expected-error @+2 {{padded shared layout can split or misalign a ds_read_tr chunk, and amdg.local_load_packed_transposed has no fallback lowering}}
    // expected-error @+1 {{failed to legalize operation 'amdg.local_load_packed_transposed'}}
    %0 = amdg.local_load_packed_transposed %buffer : !ttg.memdesc<16x64xi8, #padding_trailing, #smem, mutable> -> tensor<32x32xi8, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    %ptr = tt.splat %arg1 : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    tt.store %ptr, %0 : tensor<32x32x!tt.ptr<i8>, #ttg.dot_op<{opIdx = 0, parent = #mma32, kWidth = 16}>>
    tt.return
  }
}
