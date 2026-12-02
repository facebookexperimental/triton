// RUN: env TRITON_ALLOW_NPOT=1 triton-opt %s -verify-diagnostics=only-expected \
// RUN:   --verify-each=0 \
// RUN:   --mlir-very-unsafe-disable-verifier-on-parsing \
// RUN:   --allocate-shared-memory-nv=compute-capability=90 \
// RUN:   --convert-triton-gpu-to-llvm=compute-capability=90 -o /dev/null

// The lowering rejects an unsupported plan the verifier never saw.
#p96 = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16]], warp = [], block = [], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2], warp = [], block = []}, outDimSizes = [96]}>
#q96 = #ttg.linear<{register = [[32]], lane = [[1], [2], [4], [8], [16]], warp = [], block = [[0]], inputRadices = {register = [3], lane = [2, 2, 2, 2, 2], warp = [], block = [2]}, outDimSizes = [96]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @unsupported_plan_after_verification() {
    %r = tt.make_range {end = 96 : i32, start = 0 : i32} : tensor<96xi32, #p96>
    // expected-error @+1 {{NPOT mixed-radix conversion with a non-singleton block input in the destination layout is not yet supported}}
    %c = ttg.convert_layout %r : tensor<96xi32, #p96> -> tensor<96xi32, #q96>
    tt.return
  }
}
