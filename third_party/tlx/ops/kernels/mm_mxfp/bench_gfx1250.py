"""Benchmark the persistent gfx1250 MXFP8 x MXFP8 and MXFP8 x MXFP4 GEMM.

Each case runs in a separate process through ``bench_gfx1250.py --single``,
which runs one shape with every ``mxgemm_tdm_pipelined`` option (``--single
--help``).
By default both variants run at 8192x8192x4096, 8192x8192x8192,
16384x16384x16384, and 32768x32768x32768, with FP32, FP16, and then BF16
output.

Both variants use 256x256 output tiles, four waves, partial TDM fusion, 256
persistent programs, group-M 8, 16-workgroup clusters in a 4x4 tile layout
with multicast inputs and a cluster barrier every eight K blocks, and chunked
XCD remapping of whole clusters (eight XCDs, chunk two).

- mx8xmx8 (FP8 E4M3 B) uses BK128 with cross-tile prefetch and stores A and
  B as row pairs (--a-row-pairs, --b-row-pairs) so each TDM piece moves 256
  bytes. With FP16 or BF16 output up to K=16384, and FP32 output from K=8192
  to K=16384, it uses four input stages, two C slots, the static unrolled
  loop, the overlapped first K step, one split workgroup barrier per K step
  (--merged-handoff-barrier), and tests the cluster rendezvous only in the
  unrolled steps that can reach it (--static-cluster-steps). With both
  operands row-paired, that loop in 4x4 clusters also uses a cluster barrier
  every 32 K blocks (16 below 64 K blocks), wave256 scales, and WMMA
  queuing; with FP16 or BF16 output these runs match the specialized A8W8
  kernel, which the launcher then selects. FP32 output at K=4096 uses three
  input stages and three dedicated C slots and overlaps each next tile's
  first K step with the C epilogue. At K=32768 it uses four stages and two C
  slots. --scale-layout wave256 packs its scales so each wave reads both
  128-row quadrants' scales with one LDS load. --no-a-row-pairs
  --no-b-row-pairs keep plain operands and the generic persistent kernel.
- mx8xmx4 (FP4 E2M1 B) uses BK256 with three input stages, stages C in
  retired A stages, and uses split cluster barriers, early C stores, and
  WMMA queuing (--enable-wmma-queuing, SCHED_MODE[2]): its WMMAs may then queue
  behind the split refill barrier's scalar and memory work.

Timing repeats eager batches of --benchmark-num-iters milliseconds: batches
run for --warmup-seconds, then the median batch over --duration-seconds is
reported, with the kernel that ran (a8w8_specialized, generic_persistent, or
generic_pipelined). Use --dry-run to print the commands.
"""

import argparse
import csv
import re
import shlex
import subprocess
import sys
from pathlib import Path

import torch
import triton
from triton.tlx.ops.kernels.mm_mxfp import gfx1250
from triton.tools.mxfp import MXScaleTensor

DEFAULT_CASES = ((8192, 8192, 4096), (8192, 8192, 8192), (16384, 16384, 16384), (32768, 32768, 32768))
VARIANT_DTYPES_B = {"mx8xmx8": "float8_e4m3", "mx8xmx4": "float4"}
OUT_DTYPES = ("fp32", "fp16", "bf16")
GRID_CLUSTER_LAYOUTS = {"2x2": (2, 2), "4x2": (4, 2), "2x4": (2, 4), "4x4": (4, 4), "8x2": (8, 2), "2x8": (2, 8)}
# MX8xMX8 defaults by K: static slot unroll from STATIC_SLOT_UNROLL_MIN_K,
# and a four-stage ring with two C slots from FOUR_BUFFER_MIN_K. Up to
# MERGED_MAX_K, 16-bit output (and FP32 output from STATIC_SLOT_UNROLL_MIN_K)
# uses the four-stage static loop with the merged handoff barrier instead.
# FP32 at K=4096 is faster on the three-stage ring.
STATIC_SLOT_UNROLL_MIN_K = 8192
FOUR_BUFFER_MIN_K = 16384
MERGED_MAX_K = 16384
DEFAULT_OUTPUT_C_SLOTS = {"fp32": 3, "fp16": 6, "bf16": 6}
DEFAULT_CLUSTER_BARRIER_INTERVAL = 8
# With A and B both row-paired, the 4x4 multicast requests of the merged
# four-stage loop stay aligned for longer, so it meets less often.
PAIRED_CLUSTER_BARRIER_INTERVAL = 32
PAIRED_SHORT_K_CLUSTER_BARRIER_INTERVAL = 16
RESULT_RE = re.compile(r"execution time:\s*([0-9.eE+-]+)\s*ms,\s*([0-9.eE+-]+)\s*TFLOPS")
KERNEL_RE = re.compile(r"^kernel:\s*(\w+)")


def _parse_case(value):
    try:
        dims = tuple(int(field) for field in re.split("[xX,]", value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("case must be M,N,K or MxNxK") from exc
    if len(dims) != 3 or min(dims) <= 0:
        raise argparse.ArgumentTypeError("case must contain three positive dimensions")
    return dims


def _variant_args(args, dtype_b, out_dtype):
    """Resolve per-variant defaults; per-case defaults are applied by _case_args."""
    resolved = argparse.Namespace(**vars(args))
    resolved.out_dtype = out_dtype
    fp4 = dtype_b == "float4"
    resolved.block_k = 256 if fp4 else 128
    # Unset options that _case_args may pick for the row-paired merged loop.
    resolved.paired_auto = {
        name
        for name in ("cluster_barrier_interval", "scale_layout", "enable_wmma_queuing")
        if getattr(args, name) is None
    }
    if resolved.cluster_barrier_interval is None:
        resolved.cluster_barrier_interval = DEFAULT_CLUSTER_BARRIER_INTERVAL
    if resolved.scale_layout is None:
        resolved.scale_layout = "block128"
    if resolved.a_row_pairs is None:
        resolved.a_row_pairs = not fp4
    if resolved.b_row_pairs is None:
        resolved.b_row_pairs = not fp4
    if fp4:
        # wave256 scales and row pairs are defined for the A8W8 BK128 tile only.
        resolved.scale_layout = "block128"
        resolved.a_row_pairs = resolved.b_row_pairs = False
    if resolved.cross_tile_prefetch is None:
        resolved.cross_tile_prefetch = not fp4
    cluster_barriers = resolved.cluster_size > 1 and resolved.cluster_barrier_interval > 0
    if resolved.split_cluster_barrier is None:
        resolved.split_cluster_barrier = fp4 and cluster_barriers
    if resolved.early_c_stores is None:
        resolved.early_c_stores = fp4
    # WMMA queuing speeds up the FP4 schedule and slows the FP8 one, which is
    # bound by synchronization and LDS latency. The row-paired merged FP8 loop
    # is faster with it; _case_args turns it on there.
    if resolved.enable_wmma_queuing is None:
        resolved.enable_wmma_queuing = fp4
    return resolved


def _case_args(args, case):
    """Resolve the input ring, C slots, static unroll, and overlap peel for one case."""
    resolved = argparse.Namespace(**vars(args))
    k = case[2]
    resolved.merged_handoff_barrier = bool(args.merged_handoff_barrier)
    resolved.static_cluster_steps = bool(args.static_cluster_steps)
    if args.block_k == 256:
        resolved.num_buffers = args.num_buffers or 3
        resolved.static_slot_unroll = bool(args.static_slot_unroll)
        resolved.overlap_peel = bool(args.overlap_peel)
        return resolved
    merged_min_k = args.block_k * 5 if args.out_dtype in ("fp16", "bf16") else STATIC_SLOT_UNROLL_MIN_K
    if (args.num_buffers is None and args.output_c_slots is None and args.static_slot_unroll is None
            and args.merged_handoff_barrier is not False and merged_min_k <= k <= MERGED_MAX_K):
        resolved.num_buffers = 4
        resolved.static_slot_unroll = True
        resolved.merged_handoff_barrier = True
        resolved.output_c_slots = 2
        resolved.overlap_peel = args.overlap_peel is not False and args.cross_tile_prefetch
        resolved.static_cluster_steps = args.static_cluster_steps is not False
        if args.a_row_pairs and args.b_row_pairs and args.cluster_layout == "4x4":
            if "cluster_barrier_interval" in args.paired_auto:
                resolved.cluster_barrier_interval = (PAIRED_CLUSTER_BARRIER_INTERVAL if k //
                                                     args.block_k >= 64 else PAIRED_SHORT_K_CLUSTER_BARRIER_INTERVAL)
            if "scale_layout" in args.paired_auto:
                resolved.scale_layout = "wave256"
            if "enable_wmma_queuing" in args.paired_auto:
                resolved.enable_wmma_queuing = True
        return resolved
    resolved.num_buffers = args.num_buffers or (4 if k >= FOUR_BUFFER_MIN_K else 3)
    three_stage = resolved.num_buffers == 3
    if args.output_c_slots is None and three_stage:
        resolved.output_c_slots = DEFAULT_OUTPUT_C_SLOTS[args.out_dtype]
    if args.static_slot_unroll is None:
        resolved.static_slot_unroll = three_stage and k >= STATIC_SLOT_UNROLL_MIN_K
    if args.overlap_peel is None:
        resolved.overlap_peel = (three_stage and args.cross_tile_prefetch and k // args.block_k > resolved.num_buffers
                                 and not (args.split_cluster_barrier or args.early_c_stores))
    return resolved


def _command(args, case, dtype_b):
    m, n, k = case
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single",
        "-M",
        str(m),
        "-N",
        str(n),
        "-K",
        str(k),
        "-BM",
        "256",
        "-BN",
        "256",
        "-BK",
        str(args.block_k),
        "--dtype_a",
        "float8_e4m3",
        "--dtype_b",
        dtype_b,
        "--num_buffers",
        str(args.num_buffers),
        "--group_size_m",
        str(args.group_m),
        "--schedule",
        "sliceMNK",
        "--tdm_fusion",
        "partial",
        "--transpose_b",
        "--scale_preshuffled",
        "--with_a_scale",
        "--persistent",
        "--benchmark_mode",
        args.benchmark_mode,
        "--benchmark_num_iters",
        str(args.benchmark_num_iters),
        "--benchmark_warmup_seconds",
        str(args.warmup_seconds),
        "--benchmark_duration_seconds",
        str(args.duration_seconds),
        "--seed",
        str(args.seed),
        "--xcd_remap",
        args.xcd_remap,
        "--num_xcds",
        str(args.num_xcds),
        "--xcd_chunk",
        str(args.xcd_chunk),
        "--cluster_size",
        str(args.cluster_size),
        "--cluster_layout",
        args.cluster_layout,
        "--cluster_barrier_interval",
        str(args.cluster_barrier_interval),
    ]
    if args.static_slot_unroll:
        command.append("--static_slot_unroll")
    if args.overlap_peel:
        command.append("--overlap_peel")
    if args.merged_handoff_barrier:
        command.append("--merged_handoff_barrier")
    if args.static_cluster_steps:
        command.append("--static_cluster_steps")
    if args.scale_layout != "block128":
        command.extend(["--scale_layout", args.scale_layout])
    if args.output_c_slots is not None:
        command.extend(["--output_c_slots", str(args.output_c_slots)])
    if args.out_dtype != "fp32":
        command.extend(["--out_dtype", args.out_dtype])
    if args.split_cluster_barrier:
        command.append("--split_cluster_barrier")
    if args.early_c_stores:
        command.append("--early_c_stores")
    if args.enable_wmma_queuing:
        command.append("--enable_wmma_queuing")
    if args.a_row_pairs:
        command.append("--a_row_pairs")
    if args.b_row_pairs:
        command.append("--b_row_pairs")
    if not args.cluster_multicast:
        command.append("--no-cluster_multicast")
    if not args.cross_tile_prefetch:
        command.append("--no-cross_tile_prefetch")
    if args.num_programs is not None:
        command.extend(["--num_programs", str(args.num_programs)])
    return command


def parse_benchmark_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", action="append", choices=tuple(VARIANT_DTYPES_B),
                        help="repeatable variant selection; default: both")
    parser.add_argument("--case", action="append", type=_parse_case, help="repeatable M,N,K or MxNxK override")
    parser.add_argument("-M", type=int)
    parser.add_argument("-N", type=int)
    parser.add_argument("-K", type=int)
    parser.add_argument("--out-dtype", choices=OUT_DTYPES, action="append",
                        help="repeatable C element type; default: fp32, fp16 and bf16")
    parser.add_argument("--num-buffers", type=int, choices=(2, 3, 4), default=None,
                        help="input ring depth (default: MX8xMX8 3, or 4 for K >= 16384; MX8xMX4 3)")
    parser.add_argument("--output-c-slots", type=int, default=None,
                        help="dedicated MX8xMX8 C slots (default: 3, 6 with FP16 or BF16, 2 with four stages)")
    parser.add_argument("--static-slot-unroll", action=argparse.BooleanOptionalAction, default=None,
                        help=f"unroll the three-stage MX8xMX8 steady loop (default: K >= {STATIC_SLOT_UNROLL_MIN_K})")
    parser.add_argument(
        "--overlap-peel", action=argparse.BooleanOptionalAction, default=None,
        help="overlap each next tile's first K step with the C epilogue (default: three-stage "
        "MX8xMX8)")
    parser.add_argument(
        "--merged-handoff-barrier", action=argparse.BooleanOptionalAction, default=None,
        help="four-stage static loop with one split workgroup barrier per K step (default: MX8xMX8 up to "
        f"K={MERGED_MAX_K}, FP32 output from K={STATIC_SLOT_UNROLL_MIN_K})")
    parser.add_argument(
        "--static-cluster-steps", action=argparse.BooleanOptionalAction, default=None,
        help="test the cluster rendezvous only in unrolled steps that can reach it (default: with the merged "
        "handoff barrier)")
    parser.add_argument(
        "--scale-layout", choices=("block128", "wave256"), default=None,
        help="MX8xMX8 preshuffled scale format: wave256 reads both 128-row quadrants' scales with one LDS load "
        "(default: block128; wave256 for the row-paired merged loop; MX8xMX4 keeps block128)")
    row_pairs_default = ("(default: MX8xMX8; with both, FP16 and BF16 output up to "
                         f"K={MERGED_MAX_K} runs the specialized A8W8 kernel)")
    parser.add_argument(
        "--a-row-pairs", action=argparse.BooleanOptionalAction, default=None,
        help=f"store A as row pairs (pack_row_pairs) so each TDM piece moves 256 bytes {row_pairs_default}")
    parser.add_argument(
        "--b-row-pairs", action=argparse.BooleanOptionalAction, default=None,
        help=f"store B as row pairs (pack_row_pairs) so each TDM piece moves 256 bytes {row_pairs_default}")
    parser.add_argument("--cross-tile-prefetch", action=argparse.BooleanOptionalAction, default=None,
                        help="prefetch next-tile inputs during the K tail (default: MX8xMX8)")
    parser.add_argument("--split-cluster-barrier", action=argparse.BooleanOptionalAction, default=None,
                        help="split the periodic cluster barrier (default: MX8xMX4)")
    parser.add_argument("--early-c-stores", action=argparse.BooleanOptionalAction, default=None,
                        help="interleave the final quadrant dots with C stores (default: MX8xMX4)")
    parser.add_argument(
        "--enable-wmma-queuing", action=argparse.BooleanOptionalAction, default=None,
        help="set SCHED_MODE[2] so WMMAs may queue behind scalar and memory work (default: MX8xMX4 "
        "and the row-paired merged MX8xMX8 loop)")
    parser.add_argument("--group-m", type=int, choices=(4, 8), default=8)
    parser.add_argument("--num-programs", type=int, default=256, help="persistent workgroups, capped by the tile count")
    parser.add_argument("--cluster-size", type=int, choices=(1, 2, 4, 8, 16), default=16)
    parser.add_argument("--cluster-layout", choices=("linear", ) + tuple(GRID_CLUSTER_LAYOUTS), default="4x4")
    parser.add_argument(
        "--cluster-barrier-interval", type=int, default=None,
        help="cluster barrier every N input K blocks; 0 disables cluster barriers (default: 8; 32, or "
        "16 below 64 K blocks, for the row-paired merged loop)")
    parser.add_argument("--cluster-multicast", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xcd-remap", choices=("none", "balanced", "chunked"), default="chunked")
    parser.add_argument("--num-xcds", type=int, default=8)
    parser.add_argument("--xcd-chunk", type=int, default=2)
    parser.add_argument("--benchmark-mode", choices=("eager", "graph", "none"), default="eager")
    parser.add_argument("--benchmark-num-iters", type=int, default=256,
                        help="timing batch length in milliseconds (not an iteration count)")
    parser.add_argument("--warmup-seconds", type=float, default=1.0)
    parser.add_argument("--duration-seconds", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--csv", type=Path, help="write results to this CSV file")
    parser.add_argument("--output-dir", type=Path, help="run each case in its own subdirectory")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = parser.parse_args(argv)

    dims = (args.M, args.N, args.K)
    if any(dim is not None for dim in dims):
        if args.case or any(dim is None for dim in dims):
            parser.error("provide all of -M/-N/-K together, or use --case")
        cases = [dims]
    else:
        cases = args.case or list(DEFAULT_CASES)
    if args.num_programs <= 0:
        parser.error("--num-programs must be positive")
    if args.warmup_seconds < 0 or args.duration_seconds < 0 or args.benchmark_num_iters <= 0:
        parser.error("timing durations must be nonnegative and --benchmark-num-iters positive")
    if args.cluster_barrier_interval is not None and args.cluster_barrier_interval < 0:
        parser.error("--cluster-barrier-interval must be nonnegative")
    if args.cluster_layout in GRID_CLUSTER_LAYOUTS:
        rows, cols = GRID_CLUSTER_LAYOUTS[args.cluster_layout]
        if args.cluster_size != rows * cols:
            parser.error(f"--cluster-layout {args.cluster_layout} requires --cluster-size {rows * cols}")
    if args.output_c_slots is not None and args.output_c_slots < 2:
        parser.error("--output-c-slots must be at least 2")
    out_dtypes = list(dict.fromkeys(args.out_dtype or OUT_DTYPES))
    variants = [(variant, VARIANT_DTYPES_B[variant], _variant_args(args, VARIANT_DTYPES_B[variant], out_dtype))
                for variant in dict.fromkeys(args.variant or VARIANT_DTYPES_B)
                for out_dtype in out_dtypes]
    return args, cases, variants


def _amd_codegen_revision():
    try:
        from triton.backends.amd.compiler import get_amd_codegen_revision
        return get_amd_codegen_revision()
    except Exception as error:  # Report rather than hide an unusable code generator.
        return f"unknown ({error})"


def main(argv=None):
    args, cases, variants = parse_benchmark_args(argv)
    codegen = None if args.dry_run else _amd_codegen_revision()
    if codegen is not None:
        print(f"AMD code generator: {codegen}", flush=True)
    results = []
    runs = [(case, variant, dtype_b, run_args) for case in cases for variant, dtype_b, run_args in variants]
    for index, (case, variant, dtype_b, run_args) in enumerate(runs, 1):
        run_args = _case_args(run_args, case)
        label = "x".join(map(str, case))
        command = _command(run_args, case, dtype_b)
        print(f"\n[{index}/{len(runs)}] {variant} {label} (float8_e4m3 x {dtype_b} -> {run_args.out_dtype})",
              flush=True)
        print(f"$ {shlex.join(command)}", flush=True)
        if args.dry_run:
            continue
        cwd = None
        if args.output_dir is not None:
            cwd = args.output_dir.resolve() / f"{index:02d}-{variant}-{run_args.out_dtype}-{label}"
            cwd.mkdir(parents=True, exist_ok=False)
        ms = tflops = None
        kernel = "unknown"
        with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                match = RESULT_RE.search(line)
                if match:
                    ms, tflops = map(float, match.groups())
                match = KERNEL_RE.match(line)
                if match:
                    kernel = match.group(1)
            returncode = process.wait()
        status = "ok" if returncode == 0 else f"exit {returncode}"
        if status == "ok" and args.benchmark_mode != "none" and ms is None:
            status = "missing timing"
        results.append(
            dict(variant=variant, dtype_a="float8_e4m3", dtype_b=dtype_b, out_dtype=run_args.out_dtype, M=case[0],
                 N=case[1], K=case[2], block_k=run_args.block_k, num_buffers=run_args.num_buffers,
                 output_c_slots=run_args.output_c_slots, static_slot_unroll=run_args.static_slot_unroll,
                 overlap_peel=run_args.overlap_peel, merged_handoff_barrier=run_args.merged_handoff_barrier,
                 static_cluster_steps=run_args.static_cluster_steps, scale_layout=run_args.scale_layout,
                 cross_tile_prefetch=run_args.cross_tile_prefetch, split_cluster_barrier=run_args.split_cluster_barrier,
                 early_c_stores=run_args.early_c_stores, enable_wmma_queuing=run_args.enable_wmma_queuing,
                 a_row_pairs=run_args.a_row_pairs, b_row_pairs=run_args.b_row_pairs, group_m=run_args.group_m,
                 cluster_size=run_args.cluster_size, cluster_layout=run_args.cluster_layout,
                 cluster_barrier_interval=run_args.cluster_barrier_interval,
                 cluster_multicast=run_args.cluster_multicast, xcd_remap=run_args.xcd_remap, num_xcds=run_args.num_xcds,
                 xcd_chunk=run_args.xcd_chunk, num_programs=run_args.num_programs,
                 benchmark_mode=run_args.benchmark_mode, benchmark_ms=run_args.benchmark_num_iters,
                 warmup_seconds=run_args.warmup_seconds, duration_seconds=run_args.duration_seconds, kernel=kernel,
                 ms=ms, tflops=tflops, status=status, amd_codegen=codegen, command=shlex.join(command)))

    if args.dry_run:
        return 0
    print(f"\n{'variant':>9} {'dtype B':>12} {'out':>5} {'M':>7} {'N':>7} {'K':>7} {'BK':>4} {'bufs':>4} "
          f"{'kernel':>18} {'ms':>12} {'TFLOPS':>12}  status")
    for row in results:
        ms = "-" if row["ms"] is None else f"{row['ms']:.4f}"
        tflops = "-" if row["tflops"] is None else f"{row['tflops']:.2f}"
        print(f"{row['variant']:>9} {row['dtype_b']:>12} {row['out_dtype']:>5} {row['M']:7d} {row['N']:7d} "
              f"{row['K']:7d} {row['block_k']:4d} {row['num_buffers']:4d} {row['kernel']:>18} {ms:>12} {tflops:>12}  "
              f"{row['status']}")
    if args.csv is not None and results:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=tuple(results[0]))
            writer.writeheader()
            writer.writerows(results)
    return int(any(row["status"] != "ok" for row in results))


def _single_parser():
    parser = argparse.ArgumentParser(description="Run one gfx1250 MXFP GEMM shape")
    parser.add_argument("-M", type=int, default=2048, help="problem M size")
    parser.add_argument("-N", type=int, default=1024, help="problem N size")
    parser.add_argument("-K", type=int, default=8192, help="problem K size")
    parser.add_argument("-BM", type=int, default=256, help="BLOCK_M")
    parser.add_argument("-BN", type=int, default=256, help="BLOCK_N")
    parser.add_argument("-BK", type=int, default=256, help="BLOCK_K")
    parser.add_argument("--num_buffers", type=int, default=3, choices=[2, 3, 4])
    parser.add_argument("--group_size_m", type=int, default=8, choices=[1, 2, 4, 8])
    parser.add_argument("--dtype_a", type=str, default="float8_e4m3", choices=tuple(gfx1250.DTYPE_TO_TRITON))
    parser.add_argument("--dtype_b", type=str, default="float4", choices=tuple(gfx1250.DTYPE_TO_TRITON))
    parser.add_argument("--scale_preshuffled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--with_a_scale", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--transpose_b", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--schedule", type=str, default="sliceMNK",
                        choices=["baseline", "sliceK", "sliceNK", "sliceMNK"])
    parser.add_argument("--tdm_fusion", type=str, default="partial", choices=["none", "2way", "4way", "partial"])
    parser.add_argument("--partial_tdm", action="store_true",
                        help="Alias for --tdm_fusion partial, matching the Gluon CLI spelling")
    parser.add_argument("--tdm_split", action="store_true")
    parser.add_argument("--persistent", action="store_true", help="use the persistent sliceMNK kernel")
    parser.add_argument("--output_c_slots", type=int, default=None,
                        help="dedicated BK128 output staging slots (default: 2)")
    parser.add_argument(
        "--static_slot_unroll", action="store_true",
        help="unroll the three- or four-buffer BK128 steady loop by its ring depth with "
        "loop-invariant slots")
    parser.add_argument("--merged_handoff_barrier", action="store_true",
                        help="four-buffer static loop: one workgroup barrier per K step, split around the C01 WMMAs")
    parser.add_argument("--static_cluster_steps", action="store_true",
                        help="static loop: test the cluster rendezvous only in unrolled steps that can hit it")
    parser.add_argument(
        "--scale_layout", choices=("block128", "wave256"), default="block128",
        help="preshuffled scale format; wave256 reads both quadrants' scales with one ds_load_b128 per wave "
        "(persistent A8W8 BK128)")
    parser.add_argument("--overlap_peel", action="store_true",
                        help="run each next tile's first K step inside the BK128 output epilogue")
    parser.add_argument("--out_dtype", choices=OUT_DTYPES, default="fp32",
                        help="C element type; FP16 converts the FP32 accumulators before storing")
    parser.add_argument("--num_programs", type=int, default=None, help="persistent workgroup count (default: CU count)")
    parser.add_argument("--xcd_remap", choices=tuple(gfx1250.XCD_REMAP_MODES), default="none")
    parser.add_argument("--num_xcds", type=int, default=8)
    parser.add_argument("--xcd_chunk", type=int, default=2)
    parser.add_argument("--cluster_size", type=int, choices=(1, 2, 4, 8, 16), default=1)
    parser.add_argument("--cluster_layout", choices=("linear", ) + tuple(GRID_CLUSTER_LAYOUTS), default="linear",
                        help="map clusters to R M tiles by C N tiles with RxC (2x2 for four CTAs)")
    parser.add_argument("--split_cluster_barrier", action="store_true",
                        help="overlap periodic cluster rendezvous with independent steady-loop matrix work")
    parser.add_argument("--early_c_stores", action="store_true",
                        help="interleave final quadrant dots and output stores")
    parser.add_argument("--enable_wmma_queuing", action="store_true",
                        help="set SCHED_MODE[2] so persistent-kernel WMMAs may queue behind scalar and memory work")
    parser.add_argument("--a_row_pairs", action="store_true",
                        help="store FP8 A as row pairs (pack_row_pairs) so each TDM piece moves 256 bytes")
    parser.add_argument("--b_row_pairs", action="store_true",
                        help="store transposed FP8 B as row pairs (pack_row_pairs) so each TDM piece moves 256 bytes")
    parser.add_argument("--cluster_barrier_interval", type=int, default=1,
                        help="align cluster requests every N input K blocks; 0 disables all cluster barriers")
    parser.add_argument("--cluster_multicast", action=argparse.BooleanOptionalAction, default=True,
                        help="share data and scales within a cluster; disable to keep only cluster synchronization")
    parser.add_argument(
        "--cross_tile_prefetch", action=argparse.BooleanOptionalAction, default=True,
        help="prefetch next-tile inputs during the K tail, or overlap C retirement with BK256 FP4 refills")
    parser.add_argument("--l2_prefetch_distance", type=int, default=-1,
                        help="Prefetch distance in K iterations; -1 disables L2 prefetch")
    parser.add_argument("--benchmark_mode", choices=["eager", "graph", "none"], default="eager")
    parser.add_argument("--benchmark_warmup_seconds", type=float, default=0.0,
                        help="repeat timing batches for this long before measuring")
    parser.add_argument("--benchmark_duration_seconds", type=float, default=0.0,
                        help="report the median timing batch over this period (0: one batch)")
    parser.add_argument("--benchmark_num_iters", type=int, default=32,
                        help="timing repetition budget in milliseconds (not an iteration count)")
    parser.add_argument("--tiles_per_warp", nargs=2, type=int, choices=(1, 2), default=(2, 2), metavar=("M", "N"),
                        help="WMMA tiles per warp in M and N (default: 2 2)")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def run_single(argv=None):
    """Run one shape through ``mxgemm_tdm_pipelined`` with every launcher option."""
    args = _single_parser().parse_args(argv)

    torch.manual_seed(args.seed)
    a = gfx1250._init_data(args.dtype_a, args.M, args.K)
    b = gfx1250._init_data(args.dtype_b, args.K, args.N)
    if args.with_a_scale:
        a_scale = MXScaleTensor(size=(args.M, triton.cdiv(args.K, 32))).random(high=32.0).data
    else:
        a_scale = None
    b_scale = MXScaleTensor(size=(args.N, triton.cdiv(args.K, 32))).random(high=32.0).data

    a_scale_input = (gfx1250.pack_scale(a_scale, layout=args.scale_layout)
                     if args.scale_preshuffled and a_scale is not None else a_scale)
    b_scale_input = gfx1250.pack_scale(b_scale, layout=args.scale_layout) if args.scale_preshuffled else b_scale
    if args.dtype_a == "float4":
        a = a.to_packed_tensor(dim=1)
    if args.dtype_b == "float4":
        b = b.to_packed_tensor(dim=0)

    a_d = a.data.contiguous().cuda() if args.dtype_a == "float4" else a.contiguous().cuda()
    if args.dtype_b == "float4":
        b_d = b.data.T.contiguous().cuda() if args.transpose_b else b.data.contiguous().cuda()
    else:
        b_d = b.T.contiguous().cuda() if args.transpose_b else b.contiguous().cuda()
    if args.a_row_pairs:
        a_d = gfx1250.pack_row_pairs(a_d, args.BK)
    if args.b_row_pairs:
        b_d = gfx1250.pack_row_pairs(b_d, args.BK)
    a_scale_d = a_scale_input.cuda() if a_scale_input is not None else None
    b_scale_d = b_scale_input.cuda()

    gfx1250.mxgemm_tdm_pipelined(
        a_d,
        b_d,
        a_scale_d,
        b_scale_d,
        args.BM,
        args.BN,
        args.BK,
        args.transpose_b,
        args.num_buffers,
        gfx1250.DTYPE_TO_TRITON[args.dtype_a],
        gfx1250.DTYPE_TO_TRITON[args.dtype_b],
        args.scale_preshuffled,
        args.with_a_scale,
        args.schedule,
        args.l2_prefetch_distance,
        args.M,
        args.N,
        args.K,
        "partial" if args.partial_tdm else args.tdm_fusion,
        args.tdm_split,
        args.group_size_m,
        None if args.benchmark_mode == "none" else args.benchmark_mode,
        args.benchmark_num_iters,
        BENCHMARK_WARMUP_SECONDS=args.benchmark_warmup_seconds,
        BENCHMARK_DURATION_SECONDS=args.benchmark_duration_seconds,
        PERSISTENT=args.persistent,
        NUM_PROGRAMS=args.num_programs,
        CROSS_TILE_PREFETCH=args.cross_tile_prefetch,
        XCD_REMAP=args.xcd_remap,
        NUM_XCDS=args.num_xcds,
        XCD_CHUNK=args.xcd_chunk,
        CLUSTER_SIZE=args.cluster_size,
        CLUSTER_MULTICAST=args.cluster_multicast,
        CLUSTER_BARRIER_INTERVAL=args.cluster_barrier_interval,
        CLUSTER_LAYOUT=args.cluster_layout,
        SPLIT_CLUSTER_BARRIER=args.split_cluster_barrier,
        EARLY_C_STORES=args.early_c_stores,
        ENABLE_WMMA_QUEUING=args.enable_wmma_queuing,
        A_ROW_PAIRS=args.a_row_pairs,
        B_ROW_PAIRS=args.b_row_pairs,
        STATIC_SLOT_UNROLL=args.static_slot_unroll,
        OUTPUT_C_SLOTS=args.output_c_slots,
        OVERLAP_PEEL=args.overlap_peel,
        MERGED_HANDOFF_BARRIER=args.merged_handoff_barrier,
        STATIC_CLUSTER_STEPS=args.static_cluster_steps,
        SCALE_LAYOUT=args.scale_layout,
        OUT_DTYPE=args.out_dtype,
        TILES_PER_WARP=tuple(args.tiles_per_warp),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--single"]:
        run_single(sys.argv[2:])
    else:
        raise SystemExit(main())
