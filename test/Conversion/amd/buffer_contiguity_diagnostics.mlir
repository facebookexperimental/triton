// RUN: triton-opt %s -split-input-file --convert-triton-amdgpu-to-llvm=gfx-arch=gfx950 --verify-diagnostics

// With sizePerThread = 1 each thread's two elements are 64 apart, so the
// explicit contiguity requirement cannot be established by this layout.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_contiguity_exceeds_layout(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %offset: tensor<128xi32, #blocked>) {
    // expected-error@+1 {{contiguity 2 exceeds the layout's contiguity 1 along its fastest dimension}}
    %ret = amdg.buffer_load %arg0[%offset] {contiguity = 2 : i32} : !tt.ptr<f16> -> tensor<128xf16, #blocked>
    tt.return
  }
}

// -----

// Narrowing contiguity 8 to this layout's four contiguous tensor elements is
// not a safe fallback: the requirement was for groups of eight consecutive
// registers, and this layout never established those groups.
#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_contiguity_is_not_narrowed(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %offset: tensor<512xi32, #blocked>) {
    // expected-error@+1 {{contiguity 8 exceeds the layout's contiguity 4 along its fastest dimension}}
    %ret = amdg.buffer_load %arg0[%offset] {contiguity = 8 : i32} : !tt.ptr<f16> -> tensor<512xf16, #blocked>
    tt.return
  }
}

// -----

// Packed f16 atomics have the same requirement: the two values in one atomic
// must be the adjacent pair promised by contiguity.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_atomic_contiguity_exceeds_layout(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %offset: tensor<128xi32, #blocked>, %values: tensor<128xf16, #blocked>) {
    // expected-error@+1 {{contiguity 2 exceeds the layout's contiguity 1 along its fastest dimension}}
    %ret = amdg.buffer_atomic_rmw fadd, relaxed, gpu, %values, %arg0[%offset] {contiguity = 2 : i32} : !tt.ptr<f16> -> tensor<128xf16, #blocked>
    tt.return
  }
}

// -----

// A compiler-chosen slice of a sizePerThread = 1 blocked parent is no safer
// than the parent: each thread's two elements are 64 apart.
#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 0, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_contiguity_exceeds_slice_layout(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %offset: tensor<128xi32, #slice>) {
    // expected-error@+1 {{contiguity 2 exceeds the layout's contiguity 1 along its fastest dimension}}
    %ret = amdg.buffer_load %arg0[%offset] {contiguity = 2 : i32} : !tt.ptr<f16> -> tensor<128xf16, #slice>
    tt.return
  }
}

// -----

// Nor is a compiler-chosen MFMA accumulator layout.
#mfma = #ttg.amd_mfma<{version = 4, warpsPerCTA = [1, 1], instrShape = [32, 32, 16], isTransposed = true}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_contiguity_exceeds_mfma_layout(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %offset: tensor<64x64xi32, #mfma>) {
    // expected-error@+1 {{contiguity 64 exceeds the layout's contiguity 4 along its fastest dimension}}
    %ret = amdg.buffer_load %arg0[%offset] {contiguity = 64 : i32} : !tt.ptr<f32> -> tensor<64x64xf32, #mfma>
    tt.return
  }
}

// -----

// Encoding alone is not provenance: the compiler also chooses linear layouts,
// so an unmarked one is checked too.
#linear = #ttg.linear<{register = [[64]], lane = [[1], [2], [4], [8], [16], [32]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32} {
  tt.func @buffer_load_contiguity_exceeds_linear_layout(%arg0: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %offset: tensor<128xi32, #linear>) {
    // expected-error@+1 {{contiguity 2 exceeds the layout's contiguity 1 along its fastest dimension}}
    %ret = amdg.buffer_load %arg0[%offset] {contiguity = 2 : i32} : !tt.ptr<f16> -> tensor<128xf16, #linear>
    tt.return
  }
}
