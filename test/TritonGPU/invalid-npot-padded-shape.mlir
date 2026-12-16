// A padded layout's order/shape form is an identity on power-of-two extents
// (an NPOT tile takes the encoding of its pow2 alloc shape), so with the flag
// on an NPOT shape is rejected at parse. Flag off keeps upstream's assert.
// RUN: env TRITON_ALLOW_NPOT=1 triton-opt --split-input-file %s --verify-diagnostics

// expected-error @+1 {{padded layout shape must be a power of two in every dimension; got [192, 256]}}
#pad = #ttg.padded_shared<[1024:+32] {order = [1, 0], shape = [192, 256]}>

// -----

#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @npot_padded_alloc() {
    // expected-error @+1 {{padded layout shape must be a power of two in every dimension; got [192, 256]}}
    %a = ttg.local_alloc : () -> !ttg.memdesc<192x256xf8E4M3FN, #ttg.padded_shared<[1024:+32] {order = [1, 0], shape = [192, 256]}>, #smem, mutable>
    tt.return
  }
}

// -----

#pad = #ttg.padded_shared<[1024:+32] {order = [1, 0], shape = [256, 256]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @pow2_padded_alloc() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<256x256xf8E4M3FN, #pad, #smem, mutable>
    tt.return
  }
}
