// RUN: triton-opt %s -pass-pipeline='builtin.module(triton-tlx-fixup{num-warps=4 target=hip:gfx950 num-ctas=1 threads-per-warp=64})' | FileCheck %s
//
// Only a user-selected TLX layout earns contiguity provenance. It carries the
// TLX-owned #tlx.no_verify_layout placeholder through TTIR; a concrete
// TritonGPU encoding selected elsewhere and an unencoded Triton tensor do
// not, even in a module that contains TLX operations.

#physical = #ttg.linear<{
  register = [[0, 1], [0, 2], [1, 0], [2, 0]],
  lane = [[0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [0, 128]],
  warp = [[0, 0], [0, 0]],
  block = []
}>
#pin = #tlx.no_verify_layout<#tlx.user_layout<#physical>>
#required = #tlx.no_verify_layout<#physical>

module {
  // CHECK-LABEL: tt.func public @required_layout
  // CHECK: amdg.buffer_load {{.*}}tlx.explicit_layout_contiguity
  tt.func public @required_layout(%base: !tt.ptr<f16>, %offsets: tensor<4x256xi32>) {
    %pinned = tlx.require_layout %offsets
        : tensor<4x256xi32> -> tensor<4x256xi32, #pin>
    %loaded = amdg.buffer_load %base[%pinned] {contiguity = 4 : i32}
        : !tt.ptr<f16> -> tensor<4x256xf16, #pin>
    tt.return
  }

  // pin=False is still a user-selected layout, without the hard user pin.
  // CHECK-LABEL: tt.func public @required_layout_unpinned
  // CHECK: amdg.buffer_load {{.*}}tlx.explicit_layout_contiguity
  tt.func public @required_layout_unpinned(%base: !tt.ptr<f16>, %offsets: tensor<4x256xi32>) {
    %required = tlx.require_layout %offsets
        : tensor<4x256xi32> -> tensor<4x256xi32, #required>
    %loaded = amdg.buffer_load %base[%required] {contiguity = 4 : i32}
        : !tt.ptr<f16> -> tensor<4x256xf16, #required>
    tt.return
  }

  // CHECK-LABEL: tt.func public @concrete_layout
  // CHECK: amdg.buffer_load
  // CHECK-NOT: tlx.explicit_layout_contiguity
  tt.func public @concrete_layout(%base: !tt.ptr<f16>, %offsets: tensor<4x256xi32, #physical>) {
    %loaded = amdg.buffer_load %base[%offsets] {contiguity = 4 : i32}
        : !tt.ptr<f16> -> tensor<4x256xf16, #physical>
    tt.return
  }

  // CHECK-LABEL: tt.func public @unencoded
  // CHECK: amdg.buffer_load
  // CHECK-NOT: tlx.explicit_layout_contiguity
  tt.func public @unencoded(%base: !tt.ptr<f16>, %offsets: tensor<4x256xi32>) {
    %loaded = amdg.buffer_load %base[%offsets] {contiguity = 4 : i32}
        : !tt.ptr<f16> -> tensor<4x256xf16>
    tt.return
  }
}
