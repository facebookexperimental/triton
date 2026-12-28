// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad="target=cuda:90 num-stages=3 use-async-copy=true" 2>/dev/null | FileCheck %s
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad="target=cuda:90 num-warps=8 num-stages=3 use-async-copy=true" -verify-diagnostics | FileCheck %s --check-prefix=W8
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -split-input-file -triton-npot-pad="target=cuda:90 num-stages=3 use-async-copy=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=W4

// One warpgroup spans N, so wgmma's N may be NPOT.
// CHECK-LABEL: @dot_64x192
// CHECK: tt.dot {{.*}} -> tensor<64x192xf32>
// W8-LABEL: @dot_64x192
// W8: tt.dot {{.*}} -> tensor<64x256xf32>
tt.func @dot_64x192(%pb: !tt.ptr<f16>) {
  %a = arith.constant dense<1.0> : tensor<64x64xf16>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x192x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x192x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<64x192xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 64 on dim 1, whose power-of-two part is 64}}
  %d = tt.dot %a, %b, %c : tensor<64x64xf16> * tensor<64x192xf16> -> tensor<64x192xf32>
  tt.return
}

// -----

// A warpgroup's 96 rows aren't a multiple of m64, so the second goes on N.
// CHECK-LABEL: @dot_192x128
// CHECK: tt.dot {{.*}} -> tensor<192x128xf32>
// W8-LABEL: @dot_192x128
// W8: tt.dot {{.*}} -> tensor<192x128xf32>
tt.func @dot_192x128(%pa: !tt.ptr<f16>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<192x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<192x64x!tt.ptr<f16>>
  %b = arith.constant dense<1.0> : tensor<64x128xf16>
  %c = arith.constant dense<0.0> : tensor<192x128xf32>
  %d = tt.dot %a, %b, %c : tensor<192x64xf16> * tensor<64x128xf16> -> tensor<192x128xf32>
  tt.return
}

// -----

// The 4-warp padded twin exceeds the budget; the 8-warp twin fits.
// CHECK-LABEL: @dot_128x136_padded_registers_exceed_budget
// CHECK: tt.dot {{.*}} -> tensor<128x136xf32>
// W8-LABEL: @dot_128x136_padded_registers_exceed_budget
// W8: tt.dot {{.*}} -> tensor<128x256xf32>
tt.func @dot_128x136_padded_registers_exceed_budget(%pb: !tt.ptr<f16>) {
  %a = arith.constant dense<1.0> : tensor<128x16xf16>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<16x136x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<16x136x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x136xf32>
  // expected-remark @+1 {{NPOT WGMMA INTERLEAVE B pads because the padded tile fits the register budget}}
  %d = tt.dot %a, %b, %c : tensor<128x16xf16> * tensor<16x136xf16> -> tensor<128x136xf32>
  tt.return
}

// -----

// The K loop copies exact B asynchronously, but its addresses, one per
// access, still exceed the 4-warp budget, so the vector accesses pad.
// CHECK-LABEL: @dot_128x240_k16_exact_addresses_exceed_budget
// CHECK: tt.dot {{.*}} -> tensor<128x256xf32>
// W4: :[[@LINE+13]]:{{[0-9]+}}: remark: NPOT loads and stores pad: exact takes 1920 vector accesses, padded 512
tt.func @dot_128x240_k16_exact_addresses_exceed_budget(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %nk: i32) {
  %a = arith.constant dense<1.0> : tensor<128x16xf16>
  %n = tt.make_range {end = 240 : i32, start = 0 : i32} : tensor<240xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<240xi32> -> tensor<1x240xi32>
  %off = tt.broadcast %n1 : tensor<1x240xi32> -> tensor<16x240xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<16x240x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<16x240x!tt.ptr<f16>>, tensor<16x240xi32>
  %c = arith.constant dense<0.0> : tensor<128x240xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %r = scf.for %k = %c0 to %nk step %c1 iter_args(%acc = %c) -> (tensor<128x240xf32>) : i32 {
    // expected-remark @+1 {{NPOT loads and stores pad: exact takes 3840 vector accesses, padded 512}}
    %b = tt.load %ptr : tensor<16x240x!tt.ptr<f16>>
    %d = tt.dot %a, %b, %acc : tensor<128x16xf16> * tensor<16x240xf16> -> tensor<128x240xf32>
    scf.yield %d : tensor<128x240xf32>
  }
  tt.return
}

// -----

// The 8-wide-vector control: staged, padded B fits the budget.
// CHECK-LABEL: @dot_64x152_k32_padded_vector_fits
// CHECK: tt.dot {{.*}} -> tensor<64x256xf32>
// W4: :[[@LINE+11]]:8: remark: NPOT WGMMA INTERLEAVE B pads because the padded tile fits the register budget
tt.func @dot_64x152_k32_padded_vector_fits(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %a = arith.constant dense<1.0> : tensor<64x32xf16>
  %n = tt.make_range {end = 152 : i32, start = 0 : i32} : tensor<152xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<152xi32> -> tensor<1x152xi32>
  %off = tt.broadcast %n1 : tensor<1x152xi32> -> tensor<32x152xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<32x152x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<32x152x!tt.ptr<f16>>, tensor<32x152xi32>
  %b = tt.load %ptr : tensor<32x152x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<64x152xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 8 on dim 1, whose power-of-two part is 8}}
  %d = tt.dot %a, %b, %c : tensor<64x32xf16> * tensor<32x152xf16> -> tensor<64x152xf32>
  tt.return
}

// -----

// A mask of constancy 1 along N makes padded B's loads scalar, and their
// staging exceeds the budget.
// CHECK-LABEL: @dot_64x152_k32_padded_scalar_staging_exceeds_budget
// CHECK: tt.dot {{.*}} -> tensor<64x152xf32>
tt.func @dot_64x152_k32_padded_scalar_staging_exceeds_budget(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %bound: i32) {
  %a = arith.constant dense<1.0> : tensor<64x32xf16>
  %n = tt.make_range {end = 152 : i32, start = 0 : i32} : tensor<152xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<152xi32> -> tensor<1x152xi32>
  %off = tt.broadcast %n1 : tensor<1x152xi32> -> tensor<32x152xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<32x152x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<32x152x!tt.ptr<f16>>, tensor<32x152xi32>
  %bounds = tt.splat %bound : i32 -> tensor<32x152xi32>
  %mask = arith.cmpi slt, %off, %bounds : tensor<32x152xi32>
  %b = tt.load %ptr, %mask : tensor<32x152x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<64x152xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 8 on dim 1, whose power-of-two part is 8}}
  %d = tt.dot %a, %b, %c : tensor<64x32xf16> * tensor<32x152xf16> -> tensor<64x152xf32>
  tt.return
}

// -----

// The K loop copies padded B asynchronously, so it stages nothing and the
// padded tile fits.
// CHECK-LABEL: @dot_64x152_k128_padded_async_fits
// CHECK: tt.dot {{.*}} -> tensor<64x256xf32>
// W4: :[[@LINE+14]]:10: remark: NPOT WGMMA INTERLEAVE B pads because the padded tile fits the register budget
tt.func @dot_64x152_k128_padded_async_fits(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %nk: i32) {
  %a = arith.constant dense<1.0> : tensor<64x128xf16>
  %n = tt.make_range {end = 152 : i32, start = 0 : i32} : tensor<152xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<152xi32> -> tensor<1x152xi32>
  %off = tt.broadcast %n1 : tensor<1x152xi32> -> tensor<128x152xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<128x152x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<128x152x!tt.ptr<f16>>, tensor<128x152xi32>
  %c = arith.constant dense<0.0> : tensor<64x152xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %r = scf.for %k = %c0 to %nk step %c1 iter_args(%acc = %c) -> (tensor<64x152xf32>) : i32 {
    %b = tt.load %ptr : tensor<128x152x!tt.ptr<f16>>
    // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 8 on dim 1, whose power-of-two part is 8}}
    %d = tt.dot %a, %b, %acc : tensor<64x128xf16> * tensor<128x152xf16> -> tensor<64x152xf32>
    scf.yield %d : tensor<64x152xf32>
  }
  tt.return
}

// -----

// Outside a loop B is not copied asynchronously, so padded B stages its
// loads, which exceed the budget.
// CHECK-LABEL: @dot_64x152_k128_padded_staging_exceeds_budget
// CHECK: tt.dot {{.*}} -> tensor<64x152xf32>
tt.func @dot_64x152_k128_padded_staging_exceeds_budget(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %a = arith.constant dense<1.0> : tensor<64x128xf16>
  %n = tt.make_range {end = 152 : i32, start = 0 : i32} : tensor<152xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<152xi32> -> tensor<1x152xi32>
  %off = tt.broadcast %n1 : tensor<1x152xi32> -> tensor<128x152xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<128x152x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<128x152x!tt.ptr<f16>>, tensor<128x152xi32>
  %b = tt.load %ptr : tensor<128x152x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<64x152xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 8 on dim 1, whose power-of-two part is 8}}
  %d = tt.dot %a, %b, %c : tensor<64x128xf16> * tensor<128x152xf16> -> tensor<64x152xf32>
  tt.return
}

// -----

// Only padding the 128x152 dot exceeds the budget, but the 256x152 dot on
// the same B exceeds it exact too, so the vector accesses pad.
// CHECK-LABEL: @dot_128x152_with_256x152_exact_exceeds_budget
// CHECK-COUNT-2: tt.dot {{.*}}x256xf32>
// W4: remark: NPOT loads and stores pad: exact takes 2432 vector accesses, padded 512
tt.func @dot_128x152_with_256x152_exact_exceeds_budget(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %a = arith.constant dense<1.0> : tensor<128x16xf16>
  %a2 = arith.constant dense<1.0> : tensor<256x16xf16>
  %n = tt.make_range {end = 152 : i32, start = 0 : i32} : tensor<152xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<152xi32> -> tensor<1x152xi32>
  %off = tt.broadcast %n1 : tensor<1x152xi32> -> tensor<16x152xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<16x152x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<16x152x!tt.ptr<f16>>, tensor<16x152xi32>
  %b = tt.load %ptr : tensor<16x152x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x152xf32>
  %c2 = arith.constant dense<0.0> : tensor<256x152xf32>
  // expected-remark @+1 {{NPOT WGMMA INTERLEAVE B pads because the padded tile fits the register budget}}
  %d = tt.dot %a, %b, %c : tensor<128x16xf16> * tensor<16x152xf16> -> tensor<128x152xf32>
  %d2 = tt.dot %a2, %b, %c2 : tensor<256x16xf16> * tensor<16x152xf16> -> tensor<256x152xf32>
  tt.return
}

// -----

// A TMA box lands B's rows at a 48-byte pitch, not as 16-byte panels.
// CHECK-LABEL: @dot_128x24_desc
// CHECK: tt.dot {{.*}} -> tensor<128x32xf32>
tt.func @dot_128x24_desc(%pb: !tt.ptr<f16>, %n: i32, %k: i32, %s: i64) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i64
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %db = tt.make_tensor_descriptor %pb, [%k, %n], [%s, %c1] : !tt.ptr<f16>, !tt.tensordesc<64x24xf16>
  // expected-remark @+1 {{NPOT TMA box pitch differs from its shared layout}}
  %b = tt.descriptor_load %db[%c0, %c0] : !tt.tensordesc<64x24xf16> -> tensor<64x24xf16>
  %c = arith.constant dense<0.0> : tensor<128x24xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x24xf16> -> tensor<128x24xf32>
  tt.return
}

// -----

// Control: B's 192-byte rows take swizzle 64.
// CHECK-LABEL: @dot_128x96
// CHECK: tt.dot {{.*}} -> tensor<128x96xf32>
tt.func @dot_128x96(%pb: !tt.ptr<f16>) {
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x96x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x96xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x96xf16> -> tensor<128x96xf32>
  tt.return
}

// -----

// There N/2 = 12 leaves each warpgroup less than an n8 atom's power-of-two part.
// W8-LABEL: @dot_192x24
// W8: tt.dot {{.*}} -> tensor<256x32xf32>
tt.func @dot_192x24(%pa: !tt.ptr<f16>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<192x64x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<192x64x!tt.ptr<f16>>
  %b = arith.constant dense<1.0> : tensor<64x24xf16>
  %c = arith.constant dense<0.0> : tensor<192x24xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 8 on dim 1, whose power-of-two part is 8}}
  %d = tt.dot %a, %b, %c : tensor<192x64xf16> * tensor<64x24xf16> -> tensor<192x24xf32>
  tt.return
}

// -----

// K's power-of-two part, 32, holds whole k16 atoms.
// W8-LABEL: @dot_k96
// W8: tt.dot {{.*}} : tensor<128x96xf16> * tensor<96x128xf16>
tt.func @dot_k96(%pa: !tt.ptr<f16>) {
  %sa = tt.splat %pa : !tt.ptr<f16> -> tensor<128x96x!tt.ptr<f16>>
  %a = tt.load %sa : tensor<128x96x!tt.ptr<f16>>
  %b = arith.constant dense<1.0> : tensor<96x128xf16>
  %c = arith.constant dense<0.0> : tensor<128x128xf32>
  %d = tt.dot %a, %b, %c : tensor<128x96xf16> * tensor<96x128xf16> -> tensor<128x128xf32>
  tt.return
}

// -----

// B's 640-byte rows take swizzle 128, so wgmma tiles N with n64, not n160.
// CHECK-LABEL: @dot_128x320
// CHECK: tt.dot {{.*}} -> tensor<128x320xf32>
// W8-LABEL: @dot_128x320
// W8: tt.dot {{.*}} -> tensor<128x320xf32>
tt.func @dot_128x320(%pb: !tt.ptr<f16>) {
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x320x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x320x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x320xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x320xf16> -> tensor<128x320xf32>
  tt.return
}

// -----

// At 8 warps, exact B loads 4-element vectors where the pow2 tile loads 8, so
// exact takes more vector accesses than padded.
// CHECK-LABEL: @dot_128x80_load
// CHECK: tt.dot {{.*}} -> tensor<128x80xf32>
// W8-LABEL: @dot_128x80_load
// W8: tt.dot {{.*}} -> tensor<128x128xf32>
tt.func @dot_128x80_load(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %k = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %k1 = tt.expand_dims %k {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %stride = arith.constant dense<80> : tensor<64x1xi32>
  %row = arith.muli %k1, %stride : tensor<64x1xi32>
  %rowb = tt.broadcast %row : tensor<64x1xi32> -> tensor<64x80xi32>
  %n = tt.make_range {end = 80 : i32, start = 0 : i32} : tensor<80xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<80xi32> -> tensor<1x80xi32>
  %nb = tt.broadcast %n1 : tensor<1x80xi32> -> tensor<64x80xi32>
  %off = arith.addi %rowb, %nb : tensor<64x80xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x80x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<64x80x!tt.ptr<f16>>, tensor<64x80xi32>
  // expected-remark @+1 {{NPOT loads and stores pad: exact takes 1280 vector accesses, padded 1024}}
  %b = tt.load %ptr : tensor<64x80x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x80xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x80xf16> -> tensor<128x80xf32>
  tt.return
}

// -----

// At 8 warps exact B loads 4-element vectors, but the C store takes 144
// columns where the pow2 tile stores 256: fewer vector accesses in sum.
// W8-LABEL: @dot_128x144_store
// W8: tt.dot {{.*}} -> tensor<128x144xf32>
tt.func @dot_128x144_store(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %pc: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %k = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %k1 = tt.expand_dims %k {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %stride = arith.constant dense<144> : tensor<64x1xi32>
  %row = arith.muli %k1, %stride : tensor<64x1xi32>
  %rowb = tt.broadcast %row : tensor<64x1xi32> -> tensor<64x144xi32>
  %n = tt.make_range {end = 144 : i32, start = 0 : i32} : tensor<144xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<144xi32> -> tensor<1x144xi32>
  %nb = tt.broadcast %n1 : tensor<1x144xi32> -> tensor<64x144xi32>
  %off = arith.addi %rowb, %nb : tensor<64x144xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x144x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<64x144x!tt.ptr<f16>>, tensor<64x144xi32>
  %b = tt.load %ptr : tensor<64x144x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x144xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x144xf16> -> tensor<128x144xf32>
  %h = arith.truncf %d : tensor<128x144xf32> to tensor<128x144xf16>
  %m = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %m1 = tt.expand_dims %m {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
  %cstride = arith.constant dense<144> : tensor<128x1xi32>
  %crow = arith.muli %m1, %cstride : tensor<128x1xi32>
  %crowb = tt.broadcast %crow : tensor<128x1xi32> -> tensor<128x144xi32>
  %cn = tt.broadcast %n1 : tensor<1x144xi32> -> tensor<128x144xi32>
  %coff = arith.addi %crowb, %cn : tensor<128x144xi32>
  %sc = tt.splat %pc : !tt.ptr<f16> -> tensor<128x144x!tt.ptr<f16>>
  %cptr = tt.addptr %sc, %coff : tensor<128x144x!tt.ptr<f16>>, tensor<128x144xi32>
  tt.store %cptr, %h : tensor<128x144x!tt.ptr<f16>>
  tt.return
}

// -----

// Control: 96-wide rows keep 8-element vectors at 8 warps.
// CHECK-LABEL: @dot_128x96_load
// CHECK: tt.dot {{.*}} -> tensor<128x96xf32>
// W8-LABEL: @dot_128x96_load
// W8: tt.dot {{.*}} -> tensor<128x96xf32>
tt.func @dot_128x96_load(%pb: !tt.ptr<f16> {tt.divisibility = 16 : i32}) {
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %k = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32>
  %k1 = tt.expand_dims %k {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
  %stride = arith.constant dense<96> : tensor<64x1xi32>
  %row = arith.muli %k1, %stride : tensor<64x1xi32>
  %rowb = tt.broadcast %row : tensor<64x1xi32> -> tensor<64x96xi32>
  %n = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32>
  %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<96xi32> -> tensor<1x96xi32>
  %nb = tt.broadcast %n1 : tensor<1x96xi32> -> tensor<64x96xi32>
  %off = arith.addi %rowb, %nb : tensor<64x96xi32>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
  %ptr = tt.addptr %sb, %off : tensor<64x96x!tt.ptr<f16>>, tensor<64x96xi32>
  %b = tt.load %ptr : tensor<64x96x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<128x96xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x96xf16> -> tensor<128x96xf32>
  tt.return
}

// -----

// W8-LABEL: @dot_k48_i8
// W8: tt.dot {{.*}} : tensor<128x64xi8> * tensor<64x128xi8>
tt.func @dot_k48_i8(%pa: !tt.ptr<i8>) {
  %sa = tt.splat %pa : !tt.ptr<i8> -> tensor<128x48x!tt.ptr<i8>>
  %a = tt.load %sa : tensor<128x48x!tt.ptr<i8>>
  %b = arith.constant dense<1> : tensor<48x128xi8>
  %c = arith.constant dense<0> : tensor<128x128xi32>
  // expected-remark @+1 {{NPOT dot is not yet supported on wgmma with K 48, whose power-of-two part 16 is less than k32}}
  %d = tt.dot %a, %b, %c : tensor<128x48xi8> * tensor<48x128xi8> -> tensor<128x128xi32>
  tt.return
}

// -----

// B is a TMA-loaded tile, transposed: its 128-byte K-major rows take
// swizzle 128, so wgmma issues N 104 exactly.
// CHECK-LABEL: @dot_128x104_trans_b
// CHECK: tt.dot {{.*}} -> tensor<128x104xf32>
// W8-LABEL: @dot_128x104_trans_b
// W8: tt.dot {{.*}} -> tensor<128x104xf32>
tt.func @dot_128x104_trans_b(%pb: !tt.ptr<f16>, %n: i32, %k: i32, %s: i64) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i64
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %db = tt.make_tensor_descriptor %pb, [%n, %k], [%s, %c1] : !tt.ptr<f16>, !tt.tensordesc<104x64xf16>
  %bt = tt.descriptor_load %db[%c0, %c0] : !tt.tensordesc<104x64xf16> -> tensor<104x64xf16>
  %b = tt.trans %bt {order = array<i32: 1, 0>} : tensor<104x64xf16> -> tensor<64x104xf16>
  %c = arith.constant dense<0.0> : tensor<128x104xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x104xf16> -> tensor<128x104xf32>
  tt.return
}

// -----

// Pow2 control: the same transposed B at N 128 is untouched.
// CHECK-LABEL: @dot_128x128_trans_b
// CHECK: tt.dot {{.*}} -> tensor<128x128xf32>
tt.func @dot_128x128_trans_b(%pb: !tt.ptr<f16>, %n: i32, %k: i32, %s: i64) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i64
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %db = tt.make_tensor_descriptor %pb, [%n, %k], [%s, %c1] : !tt.ptr<f16>, !tt.tensordesc<128x64xf16>
  %bt = tt.descriptor_load %db[%c0, %c0] : !tt.tensordesc<128x64xf16> -> tensor<128x64xf16>
  %b = tt.trans %bt {order = array<i32: 1, 0>} : tensor<128x64xf16> -> tensor<64x128xf16>
  %c = arith.constant dense<0.0> : tensor<128x128xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x128xf16> -> tensor<128x128xf32>
  tt.return
}

// -----

// The dot's result isn't loaded, so its C^T store predicates off duplicate
// threads and keeps 8-element vectors: the dot stays exact.
// W8-LABEL: @dot_128x104_trans_b_store
// W8: tt.dot {{.*}} -> tensor<128x104xf32>
tt.func @dot_128x104_trans_b_store(%pb: !tt.ptr<f16>, %pc: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %n: i32, %k: i32, %s: i64) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i64
  %a = arith.constant dense<1.0> : tensor<128x64xf16>
  %db = tt.make_tensor_descriptor %pb, [%n, %k], [%s, %c1] : !tt.ptr<f16>, !tt.tensordesc<104x64xf16>
  %bt = tt.descriptor_load %db[%c0, %c0] : !tt.tensordesc<104x64xf16> -> tensor<104x64xf16>
  %b = tt.trans %bt {order = array<i32: 1, 0>} : tensor<104x64xf16> -> tensor<64x104xf16>
  %c = arith.constant dense<0.0> : tensor<128x104xf32>
  %d = tt.dot %a, %b, %c : tensor<128x64xf16> * tensor<64x104xf16> -> tensor<128x104xf32>
  %h = arith.truncf %d : tensor<128x104xf32> to tensor<128x104xf16>
  %r = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
  %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<128xi32> -> tensor<128x1xi32>
  %rb = tt.broadcast %r1 : tensor<128x1xi32> -> tensor<128x104xi32>
  %m = tt.make_range {end = 104 : i32, start = 0 : i32} : tensor<104xi32>
  %m1 = tt.expand_dims %m {axis = 0 : i32} : tensor<104xi32> -> tensor<1x104xi32>
  %stride = arith.constant dense<2560> : tensor<1x104xi32>
  %col = arith.muli %m1, %stride : tensor<1x104xi32>
  %cb = tt.broadcast %col : tensor<1x104xi32> -> tensor<128x104xi32>
  %off = arith.addi %rb, %cb : tensor<128x104xi32>
  %sc = tt.splat %pc : !tt.ptr<f16> -> tensor<128x104x!tt.ptr<f16>>
  %ptr = tt.addptr %sc, %off : tensor<128x104x!tt.ptr<f16>>, tensor<128x104xi32>
  tt.store %ptr, %h : tensor<128x104x!tt.ptr<f16>>
  tt.return
}

// -----

// M 96 is not a multiple of 64, so wgmma cannot take the dot.
// CHECK-LABEL: @dot_96x64
// CHECK: tt.dot {{.*}} -> tensor<128x64xf32>
// W8-LABEL: @dot_96x64
// W8: tt.dot {{.*}} -> tensor<128x64xf32>
// W4: remark: NPOT dot is not yet supported on cuda:90: wgmma needs M a multiple of 64 and a multiple of 4 warps, got M 96 with 4 warps; exact mma.sync is not admitted on sm90
tt.func @dot_96x64(%pa: !tt.ptr<bf16>) {
  %sa = tt.splat %pa : !tt.ptr<bf16> -> tensor<96x64x!tt.ptr<bf16>>
  %a = tt.load %sa : tensor<96x64x!tt.ptr<bf16>>
  %b = arith.constant dense<1.0> : tensor<64x64xbf16>
  %c = arith.constant dense<0.0> : tensor<96x64xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported on cuda:90: wgmma needs M a multiple of 64 and a multiple of 4 warps, got M 96 with 8 warps; exact mma.sync is not admitted on sm90}}
  %d = tt.dot %a, %b, %c : tensor<96x64xbf16> * tensor<64x64xbf16> -> tensor<96x64xf32>
  tt.return
}

// -----

// Control: M 64 takes wgmma exactly at 4 warps.
// CHECK-LABEL: @dot_64x96
// CHECK: tt.dot {{.*}} -> tensor<64x96xf32>
// W8-LABEL: @dot_64x96
// W8: tt.dot {{.*}} -> tensor<64x128xf32>
tt.func @dot_64x96(%pb: !tt.ptr<f16>) {
  %a = arith.constant dense<1.0> : tensor<64x64xf16>
  %sb = tt.splat %pb : !tt.ptr<f16> -> tensor<64x96x!tt.ptr<f16>>
  %b = tt.load %sb : tensor<64x96x!tt.ptr<f16>>
  %c = arith.constant dense<0.0> : tensor<64x96xf32>
  // expected-remark @+1 {{NPOT dot is not yet supported with 2 warps of 32 on dim 1, whose power-of-two part is 32}}
  %d = tt.dot %a, %b, %c : tensor<64x64xf16> * tensor<64x96xf16> -> tensor<64x96xf32>
  tt.return
}
