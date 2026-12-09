// RUN: triton-opt --tlx-print-ttgir-to-tlx %s | FileCheck %s

// TMA lowering prefetches host-side descriptors at kernel entry. The prefetch
// prints as the TLX descriptor prefetch.

#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:100", "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: def prefetch_host_descriptor(
  // CHECK: tlx.prefetch(desc_a, tensormap=True)
  // CHECK-NOT: UNSUPPORTED
  tt.func public @prefetch_host_descriptor(%desc_a: !tt.tensordesc<128x64xbf16, #shared> loc("desc_a")) attributes {noinline = false} {
    ttng.prefetch_tensormap %desc_a : !tt.tensordesc<128x64xbf16, #shared>
    tt.return
  }
}
