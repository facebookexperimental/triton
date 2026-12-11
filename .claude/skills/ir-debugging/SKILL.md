---
name: ir-debugging
description: >
  Debug Triton compilation by dumping IR at each stage (TTIR, TTGIR, LLVM, PTX).
  Use when investigating compilation failures, kernel performance, register
  spills, or when user asks to inspect IR output. Covers TRITON_KERNEL_DUMP,
  MLIR_ENABLE_DUMP, LLVM_IR_ENABLE_DUMP, TRITON_DUMP_PTXAS_LOG, and related env vars.
---

# IR Debugging

## Environment variables

| Env var | What it does |
|---|---|
| `TRITON_KERNEL_DUMP=1` | Dump IR at every compilation stage to `~/.triton/dump/` |
| `TRITON_PRINT_AUTOTUNING=1` | Use human-readable per-config subdirectories instead of hashes (combine with KERNEL_DUMP) |
| `TRITON_KERNEL_DUMP_BEST_CONFIG=1` | Dump IR only for the winning autotuned config (re-compiles with dumping, avoids noise) |
| `MLIR_ENABLE_DUMP=1` | Dump MLIR IR during pass execution (filter by kernel: `MLIR_ENABLE_DUMP=_kernel`) |
| `LLVM_IR_ENABLE_DUMP=1` | Dump LLVM IR (print-after-all) |
| `NVPTX_ENABLE_DUMP=1` | Dump NVPTX backend IR |
| `TRITON_DUMP_PTXAS_LOG=1` | Dump ptxas assembler logs (register usage, spills) |
| `TRITON_INTERPRET=1` | Run kernels in interpreter mode (no GPU needed) |
| `TRITON_ALWAYS_COMPILE=1` | Bypass cache, force recompilation |
| `TRITON_DUMP_TTGIR_TO_TLX=1` | Dump TTGIR back to TLX Python (reverse-engineer IR) |
| `MLIR_ENABLE_DIAGNOSTICS=remarks` | Print compiler warnings and remarks to stderr (`=warnings` prints warnings only; the default is errors only). Remarks include the pipeliner's, e.g. `not pipelining warp-specialized partition loop: ...`. They print only on a real compile, not on a cache hit |
| `TRITON_LLVM_DEBUG_ONLY=<types>` | Enable `LLVM_DEBUG` output for comma-separated debug types, e.g. `triton-loop-pipeline` (loop scheduler) or `nvgpu-warp-specialization` (autoWS bailouts). Needs an assertions build |

## Decision tree: what are you debugging?

- **"Kernel produces wrong results"**
  → `TRITON_INTERPRET=1` to run on CPU, or `TRITON_KERNEL_DUMP=1` to inspect IR at each stage
- **"Kernel is slow / register spills"**
  → `TRITON_DUMP_PTXAS_LOG=1` to check register usage and spills
- **"Which autotuned config won and why?"**
  → `TRITON_KERNEL_DUMP_BEST_CONFIG=1 TRITON_PRINT_AUTOTUNING=1`
- **"Need to see MLIR passes"**
  → `MLIR_ENABLE_DUMP=1` (optionally filter: `MLIR_ENABLE_DUMP=_my_kernel`)
- **"Need to see final PTX/LLVM"**
  → `LLVM_IR_ENABLE_DUMP=1` and/or `NVPTX_ENABLE_DUMP=1`
- **"Cached result is stale"**
  → `TRITON_ALWAYS_COMPILE=1` to force recompilation
- **"Why wasn't this loop pipelined or warp-specialized?"**
  → `MLIR_ENABLE_DIAGNOSTICS=remarks TRITON_ALWAYS_COMPILE=1` (most autoWS bailouts log only via
  `TRITON_LLVM_DEBUG_ONLY`). Under Inductor, compile workers discard their stderr by default: add
  `TORCHINDUCTOR_COMPILE_THREADS=1`, or `TORCHINDUCTOR_WORKER_SUPPRESS_LOGGING=0` (optionally with
  `TORCHINDUCTOR_WORKER_LOGPATH=<file>`)

## Common combos

```bash
# Full dump of best config with readable directory names
TRITON_KERNEL_DUMP_BEST_CONFIG=1 TRITON_PRINT_AUTOTUNING=1 python my_kernel.py

# Debug register pressure
TRITON_DUMP_PTXAS_LOG=1 TRITON_ALWAYS_COMPILE=1 python my_kernel.py

# Inspect MLIR passes for a specific kernel
MLIR_ENABLE_DUMP=_my_kernel TRITON_ALWAYS_COMPILE=1 python my_kernel.py

# Full IR pipeline dump
TRITON_KERNEL_DUMP=1 TRITON_ALWAYS_COMPILE=1 python my_kernel.py
```

## Reference files

- Full Python knobs: `python/triton/knobs.py`
- C++ env vars: `include/triton/Tools/Sys/GetEnv.hpp`
