// RUN: triton-opt %s -split-input-file --tritonamdgpu-convert-tensor-ops | FileCheck %s
// RUN: triton-opt %s -split-input-file --tritonamdgpu-convert-tensor-ops --canonicalize | FileCheck %s --check-prefix=CANON

// Gather i32: indices arrive with the NVIDIA-oriented slice encoding (#nv_slice)
// from the shared TritonToTritonGPU pass. The pass re-layouts them to AMD's TDM
// encoding and lowers to amdg.async_tdm_gather.

#nv_slice = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_res = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded_desc = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$AMD_IDX_I32:.*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
// CHECK-LABEL: @test_gather_i32
// CHECK: ttg.convert_layout %{{.*}} -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_I32]]}>>
// CHECK: ttg.local_alloc
// CHECK: amdg.update_tensor_descriptor %{{.*}} add_offsets = [%c0_i32, %{{.*}}] pred = %{{.*}} {clamp_bounds}
// CHECK: amdg.async_tdm_gather %{{.*}}[%{{.*}}] to %{{.*}} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_I32]]
// CHECK: amdg.async_tdm_wait {num = 0 : i32}
// CHECK: ttg.local_load
tt.func public @test_gather_i32(%desc: !tt.tensordesc<1x32xi8, #padded_desc>,
                                %indices: tensor<32xi32, #ttg.slice<{dim = 0, parent = #nv_slice}>>,
                                %y_off: i32) -> tensor<32x32xi8, #blocked_res> {
  %0 = tt.descriptor_gather %desc[%indices, %y_off] : (!tt.tensordesc<1x32xi8, #padded_desc>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #nv_slice}>>, i32) -> tensor<32x32xi8, #blocked_res>
  tt.return %0 : tensor<32x32xi8, #blocked_res>
}
}

// -----

// Gather i16: same NVIDIA-oriented slice encoding on the indices (the shared
// pass doesn't special-case index element type). i16 indices are AMD-only.

#nv_slice16 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_res16 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded_desc16 = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$AMD_IDX_I16:.*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
// CHECK-LABEL: @test_gather_i16
// CHECK: ttg.convert_layout %{{.*}} -> tensor<32xi16, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_I16]]}>>
// CHECK: ttg.local_alloc
// CHECK: amdg.update_tensor_descriptor %{{.*}} add_offsets = [%c0_i32, %{{.*}}] pred = %{{.*}} {clamp_bounds}
// CHECK: amdg.async_tdm_gather %{{.*}}[%{{.*}}] to %{{.*}} : tensor<32xi16, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_I16]]
// CHECK: amdg.async_tdm_wait {num = 0 : i32}
// CHECK: ttg.local_load
tt.func public @test_gather_i16(%desc: !tt.tensordesc<1x32xi8, #padded_desc16>,
                                %indices: tensor<32xi16, #ttg.slice<{dim = 0, parent = #nv_slice16}>>,
                                %y_off: i32) -> tensor<32x32xi8, #blocked_res16> {
  %0 = tt.descriptor_gather %desc[%indices, %y_off] : (!tt.tensordesc<1x32xi8, #padded_desc16>, tensor<32xi16, #ttg.slice<{dim = 0, parent = #nv_slice16}>>, i32) -> tensor<32x32xi8, #blocked_res16>
  tt.return %0 : tensor<32x32xi8, #blocked_res16>
}
}

// -----

// Scatter i32: indices arrive with the NVIDIA-oriented slice encoding (#nv_slice)
// from the shared TritonToTritonGPU pass. The pass re-layouts them to AMD's TDM
// encoding and lowers to amdg.async_tdm_scatter.

#nv_slice_s = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_src = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded_desc_s = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$AMD_IDX_S_I32:.*]] = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
// CHECK-LABEL: @test_scatter_i32
// CHECK: ttg.convert_layout %{{.*}} -> tensor<32xi32, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_S_I32]]}>>
// CHECK: ttg.local_alloc {{.*}} : (tensor<32x32xi8
// CHECK: amdg.update_tensor_descriptor %{{.*}} add_offsets = [%c0_i32, %{{.*}}] {clamp_bounds}
// CHECK: amdg.async_tdm_scatter %{{.*}}[%{{.*}}] from %{{.*}} : tensor<32xi32, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_S_I32]]
// CHECK: amdg.async_tdm_wait {num = 0 : i32}
// CHECK-NOT: ttg.local_load
tt.func public @test_scatter_i32(%desc: !tt.tensordesc<1x32xi8, #padded_desc_s>,
                                 %indices: tensor<32xi32, #ttg.slice<{dim = 0, parent = #nv_slice_s}>>,
                                 %y_off: i32,
                                 %src: tensor<32x32xi8, #blocked_src>) {
  tt.descriptor_scatter %desc[%indices, %y_off], %src : !tt.tensordesc<1x32xi8, #padded_desc_s>, tensor<32xi32, #ttg.slice<{dim = 0, parent = #nv_slice_s}>>, i32, tensor<32x32xi8, #blocked_src>
  tt.return
}
}

// -----

// Scatter i16: same NVIDIA-oriented slice encoding on the indices (the shared
// pass doesn't special-case index element type). i16 indices are AMD-only.

#nv_slice_s16 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#blocked_src16 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#padded_desc_s16 = #ttg.padded_shared<[32:+16] {order = [1, 0], shape = [1, 32]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-DAG: #[[$AMD_IDX_S_I16:.*]] = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 1], warpsPerCTA = [1, 4], order = [0, 1]}>
// CHECK-LABEL: @test_scatter_i16
// CHECK: ttg.convert_layout %{{.*}} -> tensor<32xi16, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_S_I16]]}>>
// CHECK: ttg.local_alloc {{.*}} : (tensor<32x32xi8
// CHECK: amdg.update_tensor_descriptor %{{.*}} add_offsets = [%c0_i32, %{{.*}}] {clamp_bounds}
// CHECK: amdg.async_tdm_scatter %{{.*}}[%{{.*}}] from %{{.*}} : tensor<32xi16, #ttg.slice<{dim = 0, parent = #[[$AMD_IDX_S_I16]]
// CHECK: amdg.async_tdm_wait {num = 0 : i32}
// CHECK-NOT: ttg.local_load
tt.func public @test_scatter_i16(%desc: !tt.tensordesc<1x32xi8, #padded_desc_s16>,
                                 %indices: tensor<32xi16, #ttg.slice<{dim = 0, parent = #nv_slice_s16}>>,
                                 %y_off: i32,
                                 %src: tensor<32x32xi8, #blocked_src16>) {
  tt.descriptor_scatter %desc[%indices, %y_off], %src : !tt.tensordesc<1x32xi8, #padded_desc_s16>, tensor<32xi16, #ttg.slice<{dim = 0, parent = #nv_slice_s16}>>, i32, tensor<32x32xi8, #blocked_src16>
  tt.return
}
}

// -----

// CHECK-LABEL: test_cvt1
// CHECK: amdg.async_tdm_copy_global_to_local {{.*}}: !tt.tensordesc<128x16xf16, #shared> -> !ttg.memdesc<128x16xf16, #shared{{[0-9]*}}, #smem, mutable>
// CHECK: amdg.async_tdm_wait  {num = 0 : i32}
// CHECK: amdg.async_tdm_copy_local_to_global {{.*}} : !ttg.memdesc<128x128xf16, #shared{{[0-9]*}}, #smem, mutable> -> !tt.tensordesc<128x128xf16, #shared2>
// CHECK: amdg.async_tdm_wait  {num = 0 : i32}

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [8, 1], order = [1, 0], CGALayout = [[0, 0], [1, 0]]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 2], order = [1, 0], CGALayout = [[0, 1], [0, 0]]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0], CGALayout = [[0, 1], [1, 0]]}>
#mma = #ttg.amd_wmma<{version = 3, isTranspose = true, ctaLayout = {warp = [[0, 1], [0, 2], [1, 0]]}, CGALayout = [[0, 1], [1, 0]], instrShape = [16, 16, 32]}>
#shared = #ttg.padded_shared<[128:+8] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], block = [[0, 0], [64, 0]]}>
#shared1 = #ttg.padded_shared<[128:+16] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0]], block = [[0, 64], [0, 0]]}>
#shared2 = #ttg.padded_shared<[64:+8] {offset = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], block = [[0, 64], [64, 0]]}>
module attributes {"ttg.num-ctas" = 4 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @test_cvt1(%a_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                            %b_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                            %c_ptr: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
    %cst = arith.constant dense<0.000000e+00> : tensor<128x128xf32, #mma>
    %c512_i64 = arith.constant 512 : i64
    %c512_i32 = arith.constant 512 : i32
    %c1_i64 = arith.constant 1 : i64
    %c256_i64 = arith.constant 256 : i64
    %c256_i32 = arith.constant 256 : i32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.get_program_id y : i32
    %2 = arith.muli %0, %c128_i32 : i32
    %3 = arith.muli %1, %c128_i32 : i32
    %4 = tt.make_tensor_descriptor %a_ptr, [%c1024_i32, %c256_i32], [%c256_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<128x16xf16, #shared>
    %5 = tt.make_tensor_descriptor %b_ptr, [%c256_i32, %c512_i32], [%c512_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<16x128xf16, #shared1>
    %6 = tt.make_tensor_descriptor %c_ptr, [%c1024_i32, %c512_i32], [%c512_i64, %c1_i64] : !tt.ptr<f16>, !tt.tensordesc<128x128xf16, #shared2>
    %7 = tt.descriptor_load %4[%2, %c0_i32] : !tt.tensordesc<128x16xf16, #shared> -> tensor<128x16xf16, #blocked>
    %8 = tt.descriptor_load %5[%c0_i32, %3] : !tt.tensordesc<16x128xf16, #shared1> -> tensor<16x128xf16, #blocked1>
    %9 = ttg.convert_layout %7 : tensor<128x16xf16, #blocked> -> tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>>
    %10 = ttg.convert_layout %8 : tensor<16x128xf16, #blocked1> -> tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>>
    %11 = tt.dot %9, %10, %cst : tensor<128x16xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>> * tensor<16x128xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>> -> tensor<128x128xf32, #mma>
    %12 = arith.truncf %11 : tensor<128x128xf32, #mma> to tensor<128x128xf16, #mma>
    %13 = ttg.convert_layout %12 : tensor<128x128xf16, #mma> -> tensor<128x128xf16, #blocked2>
    tt.descriptor_store %6[%2, %3], %13 : !tt.tensordesc<128x128xf16, #shared2>, tensor<128x128xf16, #blocked2>
    tt.return
  }
}

// -----

// Descriptor reduce on gfx1250: TDM has no atomic reduce mode, so
// ConvertToTensorOps lowers tt.descriptor_reduce to
// amdg.decode_tensor_descriptor + bounds-checked pointer math + tt.atomic_rmw.

#blocked_red = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_red = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: @test_descriptor_reduce_f32_add
// CHECK: amdg.decode_tensor_descriptor %{{.*}} : !tt.tensordesc<64x64xf32, #shared> -> !tt.ptr<f32>, (i32, i32), (i64, i64)
// CHECK: arith.extsi %{{.*}} : i32 to i64
// CHECK: arith.extui %{{.*}} : i32 to i64
// CHECK: arith.cmpi sge
// CHECK: arith.cmpi slt
// CHECK: tt.addptr
// CHECK: tt.atomic_rmw fadd, release, gpu, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<64x64x!tt.ptr<f32>, #blocked>, tensor<64x64xf32, #blocked>, tensor<64x64xi1, #blocked>) -> tensor<64x64xf32, #blocked>
// CHECK-NOT: tt.descriptor_reduce
tt.func public @test_descriptor_reduce_f32_add(%desc: !tt.tensordesc<64x64xf32, #shared_red>,
                                                %src: tensor<64x64xf32, #blocked_red>,
                                                %off0: i32, %off1: i32) {
  tt.descriptor_reduce add, %desc[%off0, %off1], %src : !tt.tensordesc<64x64xf32, #shared_red>, tensor<64x64xf32, #blocked_red>
  tt.return
}

// CHECK-LABEL: @test_descriptor_reduce_i32_signed_unsigned_bitwise
// CHECK: tt.atomic_rmw min, release, gpu
// CHECK: tt.atomic_rmw max, release, gpu
// CHECK: tt.atomic_rmw umin, release, gpu
// CHECK: tt.atomic_rmw umax, release, gpu
// CHECK: tt.atomic_rmw and, release, gpu
// CHECK: tt.atomic_rmw or, release, gpu
// CHECK: tt.atomic_rmw xor, release, gpu
// CHECK-NOT: tt.descriptor_reduce
tt.func public @test_descriptor_reduce_i32_signed_unsigned_bitwise(
    %sdesc: !tt.tensordesc<64x64xsi32, #shared_red>,
    %udesc: !tt.tensordesc<64x64xui32, #shared_red>,
    %src: tensor<64x64xi32, #blocked_red>,
    %off0: i32, %off1: i32) {
  tt.descriptor_reduce min, %sdesc[%off0, %off1], %src : !tt.tensordesc<64x64xsi32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.descriptor_reduce max, %sdesc[%off0, %off1], %src : !tt.tensordesc<64x64xsi32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.descriptor_reduce min, %udesc[%off0, %off1], %src : !tt.tensordesc<64x64xui32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.descriptor_reduce max, %udesc[%off0, %off1], %src : !tt.tensordesc<64x64xui32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.descriptor_reduce and, %sdesc[%off0, %off1], %src : !tt.tensordesc<64x64xsi32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.descriptor_reduce or, %sdesc[%off0, %off1], %src : !tt.tensordesc<64x64xsi32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.descriptor_reduce xor, %sdesc[%off0, %off1], %src : !tt.tensordesc<64x64xsi32, #shared_red>, tensor<64x64xi32, #blocked_red>
  tt.return
}
}

// -----

// 3D descriptor reduce with a unit outer dimension (1x64x32): verifies
// SliceEncodingAttr peeling/unpeeling and no-op broadcast avoidance.

#blocked_3d = #ttg.blocked<{sizePerThread = [1, 1, 4], threadsPerWarp = [1, 4, 8], warpsPerCTA = [1, 4, 1], order = [2, 1, 0]}>
#shared_3d = #ttg.padded_shared<[32:+4] {order = [2, 1, 0], shape = [1, 64, 32]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: @test_descriptor_reduce_3d_unit_dim
// CHECK: amdg.decode_tensor_descriptor %{{.*}} : !tt.tensordesc<1x64x32xbf16, #shared> -> !tt.ptr<bf16>, (i32, i32, i32), (i64, i64, i64)
// CHECK: tt.atomic_rmw fadd, release, gpu, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<1x64x32x!tt.ptr<bf16>, #blocked>, tensor<1x64x32xbf16, #blocked>, tensor<1x64x32xi1, #blocked>) -> tensor<1x64x32xbf16, #blocked>
// CHECK-NOT: tt.descriptor_reduce
tt.func public @test_descriptor_reduce_3d_unit_dim(%desc: !tt.tensordesc<1x64x32xbf16, #shared_3d>,
                                                   %src: tensor<1x64x32xbf16, #blocked_3d>,
                                                   %o0: i32, %o1: i32, %o2: i32) {
  tt.descriptor_reduce add, %desc[%o0, %o1, %o2], %src : !tt.tensordesc<1x64x32xbf16, #shared_3d>, tensor<1x64x32xbf16, #blocked_3d>
  tt.return
}
}

// -----

// Device-side make_tensor_descriptor + descriptor_reduce: canonicalization
// folds amdg.decode_tensor_descriptor(tt.make_tensor_descriptor) directly to
// the original base pointer, shape, and strides.

#blocked_dev = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
#shared_dev = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: @test_descriptor_reduce_device_folds
// CHECK: amdg.decode_tensor_descriptor
// CHECK: tt.atomic_rmw fadd, release, gpu
// CANON-LABEL: @test_descriptor_reduce_device_folds
// CANON-NOT: tt.make_tensor_descriptor
// CANON-NOT: amdg.decode_tensor_descriptor
// CANON: tt.splat %arg0 : !tt.ptr<f32>
// CANON: tt.atomic_rmw fadd, release, gpu
tt.func public @test_descriptor_reduce_device_folds(%ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32, tt.pointer_range = 32 : i32},
                                                    %M: i32, %N: i32,
                                                    %src: tensor<64x64xf32, #blocked_dev>) {
  %c0 = arith.constant 0 : i32
  %c1_i64 = arith.constant 1 : i64
  %stride = arith.extsi %N : i32 to i64
  %desc = tt.make_tensor_descriptor %ptr, [%M, %N], [%stride, %c1_i64] : !tt.ptr<f32>, !tt.tensordesc<64x64xf32, #shared_dev>
  tt.descriptor_reduce add, %desc[%c0, %c0], %src : !tt.tensordesc<64x64xf32, #shared_dev>, tensor<64x64xf32, #blocked_dev>
  tt.return
}
}

// -----

// 1D descriptor reduce: innermost stride == 1 elides MulIOp and no
// SliceEncodingAttr/ExpandDimsOp/BroadcastOp is emitted.

#blocked_1d = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared_1d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx1250", "ttg.threads-per-warp" = 32 : i32} {
// CHECK-LABEL: @test_descriptor_reduce_1d
// CHECK: amdg.decode_tensor_descriptor %{{.*}} : !tt.tensordesc<128xf32, #shared> -> !tt.ptr<f32>, (i32), (i64)
// CHECK-NOT: arith.muli
// CHECK-NOT: tt.expand_dims
// CHECK-NOT: tt.broadcast
// CHECK: tt.atomic_rmw fadd, release, gpu, %{{.*}}, %{{.*}}, %{{.*}} : (tensor<128x!tt.ptr<f32>, #blocked>, tensor<128xf32, #blocked>, tensor<128xi1, #blocked>) -> tensor<128xf32, #blocked>
tt.func public @test_descriptor_reduce_1d(%desc: !tt.tensordesc<128xf32, #shared_1d>,
                                          %src: tensor<128xf32, #blocked_1d>,
                                          %off0: i32) {
  tt.descriptor_reduce add, %desc[%off0], %src : !tt.tensordesc<128xf32, #shared_1d>, tensor<128xf32, #blocked_1d>
  tt.return
}
}
