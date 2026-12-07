// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm="gfx-arch=gfx950" --canonicalize --cse | FileCheck %s
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file --allocate-amdgpu-shared-memory --convert-triton-amdgpu-to-llvm="gfx-arch=gfx942" --canonicalize --cse | FileCheck %s --check-prefix=SW

#packed = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#unpacked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @cvt_scalef32_bf16_fp4_compact_e8m0
  // SW-LABEL: llvm.func @cvt_scalef32_bf16_fp4_compact_e8m0
  tt.func public @cvt_scalef32_bf16_fp4_compact_e8m0(%output: tensor<8x512x!tt.ptr<bf16>, #unpacked>, %x: tensor<8x256xi8, #packed>, %scale: tensor<8x16xi8, #scale>) {
    // Software multiplication needs numeric scales, including byte 0 and NaN.
    // SW-DAG: %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
    // SW-DAG: %[[MIN:.+]] = llvm.mlir.constant(4194304 : i32) : i32
    // SW: %[[BITS:.+]] = llvm.intr.umax(%{{.+}}, %[[MIN]]) : (i32, i32) -> i32
    // SW: %[[VALUE:.+]] = llvm.bitcast %[[BITS]] : i32 to f32
    // SW: %[[SCALE:.+]] = llvm.intr.fma(%[[VALUE]], %[[ZERO]], %[[VALUE]]) : (f32, f32, f32) -> f32
    // SW: llvm.fmul %{{.+}}, %[[SCALE]] : f32
    // A raw E8M0 payload is shifted into the f32 exponent by 23.
    // CHECK-DAG: %[[C23:.+]] = llvm.mlir.constant(23 : i32) : i32
    // The 8 pk groups a thread holds span 2 scale blocks: groups 0-3 (16
    // intrinsics) take scale register 0, groups 4-7 take scale register 1.
    // CHECK: %[[R0:.+]] = llvm.extractvalue %{{.+}}[0] : !llvm.struct<(i8, i8)>
    // CHECK: %[[R1:.+]] = llvm.extractvalue %{{.+}}[1] : !llvm.struct<(i8, i8)>
    // CHECK: %[[Z0:.+]] = llvm.zext %[[R0]] : i8 to i32
    // CHECK: %[[H0:.+]] = llvm.shl %[[Z0]], %[[C23]] : i32
    // CHECK: %[[S0:.+]] = llvm.bitcast %[[H0]] : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.bf16.fp4 %{{.+}}, %[[S0]] : vector<2xbf16>
    // CHECK: %[[Z1:.+]] = llvm.zext %[[R1]] : i8 to i32
    // CHECK: %[[H1:.+]] = llvm.shl %[[Z1]], %[[C23]] : i32
    // CHECK: %[[S1:.+]] = llvm.bitcast %[[H1]] : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.bf16.fp4 %{{.+}}, %[[S1]] : vector<2xbf16>
    // CHECK-NOT: rocdl.cvt.scalef32.pk.bf16.fp4
    %up = amdg.scaled_upcast_fp4 %x scale %scale {axis = 1 : i32} : tensor<8x256xi8, #packed>, tensor<8x16xi8, #scale> -> tensor<8x512xbf16, #unpacked>
    tt.store %output, %up : tensor<8x512x!tt.ptr<bf16>, #unpacked>
    tt.return
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#unpacked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @cvt_scalef32_bf16_fp4_compact_bf16
  // SW-LABEL: llvm.func @cvt_scalef32_bf16_fp4_compact_bf16
  tt.func public @cvt_scalef32_bf16_fp4_compact_bf16(%output: tensor<8x512x!tt.ptr<bf16>, #unpacked>, %x: tensor<8x256xi8, #packed>, %scale: tensor<8x16xbf16, #scale>) {
    // Pre-shifted scales still require NaN restoration for software arithmetic.
    // SW: %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
    // SW: %[[VALUE:.+]] = llvm.bitcast %{{.+}} : i32 to f32
    // SW: %[[SCALE:.+]] = llvm.intr.fma(%[[VALUE]], %[[ZERO]], %[[VALUE]]) : (f32, f32, f32) -> f32
    // SW: llvm.fmul %{{.+}}, %[[SCALE]] : f32
    // A bf16 scale is pre-shifted by 7, so it only needs 16 more bits.
    // CHECK-DAG: %[[C16:.+]] = llvm.mlir.constant(16 : i32) : i32
    // CHECK: %[[R0:.+]] = llvm.extractvalue %{{.+}}[0] : !llvm.struct<(bf16, bf16)>
    // CHECK: %[[R1:.+]] = llvm.extractvalue %{{.+}}[1] : !llvm.struct<(bf16, bf16)>
    // CHECK: %[[B0:.+]] = llvm.bitcast %[[R0]] : bf16 to i16
    // CHECK: %[[Z0:.+]] = llvm.zext %[[B0]] : i16 to i32
    // CHECK: %[[H0:.+]] = llvm.shl %[[Z0]], %[[C16]] : i32
    // CHECK: %[[S0:.+]] = llvm.bitcast %[[H0]] : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.bf16.fp4 %{{.+}}, %[[S0]] : vector<2xbf16>
    // CHECK: %[[B1:.+]] = llvm.bitcast %[[R1]] : bf16 to i16
    // CHECK: %[[Z1:.+]] = llvm.zext %[[B1]] : i16 to i32
    // CHECK: %[[H1:.+]] = llvm.shl %[[Z1]], %[[C16]] : i32
    // CHECK: %[[S1:.+]] = llvm.bitcast %[[H1]] : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.bf16.fp4 %{{.+}}, %[[S1]] : vector<2xbf16>
    // CHECK-NOT: rocdl.cvt.scalef32.pk.bf16.fp4
    %up = amdg.scaled_upcast_fp4 %x scale %scale {axis = 1 : i32} : tensor<8x256xi8, #packed>, tensor<8x16xbf16, #scale> -> tensor<8x512xbf16, #unpacked>
    tt.store %output, %up : tensor<8x512x!tt.ptr<bf16>, #unpacked>
    tt.return
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#unpacked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @cvt_scalef32_f16_fp4_compact
  tt.func public @cvt_scalef32_f16_fp4_compact(%output: tensor<8x512x!tt.ptr<f16>, #unpacked>, %x: tensor<8x256xi8, #packed>, %scale: tensor<8x16xi8, #scale>) {
    // CHECK: %[[S0:.+]] = llvm.bitcast %{{.+}} : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.f16.fp4 %{{.+}}, %[[S0]] : vector<2xf16>
    // CHECK: %[[S1:.+]] = llvm.bitcast %{{.+}} : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.f16.fp4 %{{.+}}, %[[S1]] : vector<2xf16>
    // CHECK-NOT: rocdl.cvt.scalef32.pk.f16.fp4
    %up = amdg.scaled_upcast_fp4 %x scale %scale {axis = 1 : i32} : tensor<8x256xi8, #packed>, tensor<8x16xi8, #scale> -> tensor<8x512xf16, #unpacked>
    tt.store %output, %up : tensor<8x512x!tt.ptr<f16>, #unpacked>
    tt.return
  }
}

// -----

#packed = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#unpacked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @cvt_scalef32_bf16_fp4_compact_single_reg
  tt.func public @cvt_scalef32_bf16_fp4_compact_single_reg(%output: tensor<8x256x!tt.ptr<bf16>, #unpacked>, %x: tensor<8x128xi8, #packed>, %scale: tensor<8x8xi8, #scale>) {
    // CHECK: %[[R0:.+]] = llvm.extractvalue %{{.+}}[0] : !llvm.struct<(i8)>
    // CHECK: %[[Z0:.+]] = llvm.zext %[[R0]] : i8 to i32
    // CHECK: %[[S0:.+]] = llvm.bitcast %{{.+}} : i32 to f32
    // CHECK-COUNT-16: rocdl.cvt.scalef32.pk.bf16.fp4 %{{.+}}, %[[S0]] : vector<2xbf16>
    // CHECK-NOT: rocdl.cvt.scalef32.pk.bf16.fp4
    %up = amdg.scaled_upcast_fp4 %x scale %scale {axis = 1 : i32} : tensor<8x128xi8, #packed>, tensor<8x8xi8, #scale> -> tensor<8x256xbf16, #unpacked>
    tt.store %output, %up : tensor<8x256x!tt.ptr<bf16>, #unpacked>
    tt.return
  }
}

// -----

// FP6 has no gfx950 conversion instruction, so it decodes in software. ebits
// selects the exponent bias: 127 - 1 for e2m3 and 127 - 3 for e3m2.
#packed = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = [], inputRadices = {register = [2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 24]}>
#unpacked = #ttg.blocked<{sizePerThread = [1, 32], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @scaled_upcast_fp6_e2m3_bf16
  // CHECK-NOT: rocdl.cvt.scale.pk16
  // CHECK: llvm.mlir.constant(126 : i32) : i32
  // CHECK-NOT: rocdl.cvt.scale.pk16
  // CHECK: llvm.return
  tt.func public @scaled_upcast_fp6_e2m3_bf16(%output: tensor<64x32x!tt.ptr<bf16>, #unpacked>, %xptr: !tt.ptr<i8>, %scale: tensor<64x1xi8, #scale>) {
    %xptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x24x!tt.ptr<i8>, #packed>
    %x = tt.load %xptrs : tensor<64x24x!tt.ptr<i8>, #packed>
    %up = amdg.scaled_upcast_fp6 %x scale %scale {axis = 1 : i32, ebits = 2 : i32} : tensor<64x24xi8, #packed>, tensor<64x1xi8, #scale> -> tensor<64x32xbf16, #unpacked>
    tt.store %output, %up : tensor<64x32x!tt.ptr<bf16>, #unpacked>
    tt.return
  }

  // CHECK-LABEL: llvm.func @scaled_upcast_fp6_e3m2_f16
  // CHECK-NOT: rocdl.cvt.scale.pk16
  // CHECK: llvm.mlir.constant(124 : i32) : i32
  // CHECK-NOT: rocdl.cvt.scale.pk16
  // CHECK: llvm.fptrunc %{{.+}} : f32 to f16
  tt.func public @scaled_upcast_fp6_e3m2_f16(%output: tensor<64x32x!tt.ptr<f16>, #unpacked>, %xptr: !tt.ptr<i8>, %scale: tensor<64x1xi8, #scale>) {
    %xptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x24x!tt.ptr<i8>, #packed>
    %x = tt.load %xptrs : tensor<64x24x!tt.ptr<i8>, #packed>
    %up = amdg.scaled_upcast_fp6 %x scale %scale {axis = 1 : i32, ebits = 3 : i32} : tensor<64x24xi8, #packed>, tensor<64x1xi8, #scale> -> tensor<64x32xf16, #unpacked>
    tt.store %output, %up : tensor<64x32x!tt.ptr<f16>, #unpacked>
    tt.return
  }
}

// -----

#packed = #ttg.linear<{register = [[0, 1], [0, 2], [0, 4], [0, 8]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = [], inputRadices = {register = [2, 2, 2, 3], lane = [2, 2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [64, 24]}>
#out = #ttg.linear<{register = [[0, 0], [0, 1], [0, 2], [0, 4], [0, 8], [0, 16]], lane = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [32, 0]], warp = [], block = []}>
#scale = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: llvm.func @scaled_upcast_fp6_redundant_registers
  // CHECK: llvm.mlir.constant(126 : i32) : i32
  // CHECK: llvm.return
  // SW-LABEL: llvm.func @scaled_upcast_fp6_redundant_registers
  // SW: llvm.mlir.constant(126 : i32) : i32
  // SW: llvm.return
  tt.func public @scaled_upcast_fp6_redundant_registers(%xptr: !tt.ptr<i8>, %s: tensor<64x1xi8, #scale>) -> tensor<64x32xbf16, #out> {
    %ptrs = tt.splat %xptr : !tt.ptr<i8> -> tensor<64x24x!tt.ptr<i8>, #packed>
    %x = tt.load %ptrs : tensor<64x24x!tt.ptr<i8>, #packed>
    %up = amdg.scaled_upcast_fp6 %x scale %s {axis = 1 : i32, ebits = 2 : i32} : tensor<64x24xi8, #packed>, tensor<64x1xi8, #scale> -> tensor<64x32xbf16, #out>
    tt.return %up : tensor<64x32xbf16, #out>
  }
}
