# Supported-shape pairwise campaign

Completed successfully: all15 shapes,90 matched pairs and180 measurement
processes passed correctness and pre/posthealth. The service exited0 and the
last owned GPU check was idle with recovery−1/halt0. The
[completed report](analysis/pairwise-r1.md) contains results, ranges and plots.

The December4 UTC campaign compares grouped BF16 and AITER on all15 shapes
supported by the current grouped schedule. Ten are SGLang AITER-eligible DiT
shapes; five M1 conditioning cases are direct kernel diagnostics. The unsupported
K128 image embedding is excluded. No kernel optimization or configuration
search is introduced. The prior development screen passed all15 grouped
shapes and all16 direct AITER shapes, with clean posthealth.

See [pairwise results](pairwise-results.md). The generated report updates as
accepted pairs arrive and marks partial measurements provisional. A completed
shape has six pairs. Per-shape throughput plots are emitted only for completed
shapes under `plots/pairwise-r1/`, with the AITER baseline as a horizontal line.

## Conditions

Stable host: `heliosr-1b114-d04-1.mnb.dcgpu`, physical GPU0
`0001:01:00.0`, CUID `1ce5fd69-399d-8852-9a41-643eea52b281`,256 CUs.
Post-cycle boot: `9e9dedaa-4ee3-4684-ab88-48a9903c3e59`.

Queue: `sujasper-flux2-grouped-pairwise-r1.service`, shared
`/data/lock/amd-gpu.lock`, six-hour queue wait. Another user's GSAN process
held the lock when submitted. Resident processes prevent execution even at
zero utilization. No external process is stopped.

The driver initially inherited recovery0/halt1. Restore the previously
authorized, same-board non-forced reload with recovery−1/halt0 only after
acquiring the shared lock and checking idle hardware. The managed config's
discovery warning was already present during the prior verified restore:
the file modification date is September11, preceding the December2/3
successful recovery records. Preserve that warning and prior evidence;
do not force unload or alter managed persistent configuration. Any reload,
rediscovery or smoke failure stops the job. No power action is authorized by
this queue. Record actual driver-before/after settings and health.

Before comparisons, restart only the owned container, verify pinned compiler
and grouped source hashes, and run a bounded, previously validated grouped
BF16 smoke. Every comparison process repeats correctness and host pre/post
checks. CPU placement uses `numactl --membind=0`; visibility selects physical
GPU0 and is verified inside the workload.

## Pairing and acceptance

Each shape has six independent process pairs. Even passes run grouped then
AITER; odd passes reverse that order. Both use seed42, identical BF16 logical
inputs/weights, FP32 accumulation and native BF16 output. Outputs and grouped
pointer tables are prepared before timing and kept alive. There is no input
padding, repacking or separate output conversion.

Grouped keeps256×256×128, four waves2×2, depth2, within-group cross-tile
prefetch, dedicated small C staging, chunk2 XCD mapping, cluster1 and no
multicast. Programs are capped at min(256,output tile count). AITER uses the
SGLang tile-M heuristic,256 when the256-square tile grid fills the GPU's CU
count and128 otherwise, with N256,K128,depth2,eight waves2×4,interleave and
split-K1. Full configs are in each JSON record.

Each process runs three synchronized NaN-initialized eager dispatches against
a full GPU FP32 reference and independent CPU FP64 spots. A hot HIP graph
contains five calls. Twenty-one GPU-event rounds each perform an untimed
warm graph replay followed by a timed replay. Graph output is checked against
validated eager output before and after timing, with a final numerical check.
Any correctness or health failure stops the batch.

A pair is reported only when both provider records have matching shape,
datatype, pinned source/compiler, stable256-CU PCI identity and successful
idle checks before and after execution. Posthealth files are created only
after the GPU run wrapper passes its new-driver-error and process cleanup
checks. A record written before a failed postcheck is not an accepted timing.

Report median process latency and useful TFLOP/s for each provider. Paired
speedup is median(AITER_latency/grouped_latency) over matched passes, with raw
pair ratios and range retained in `pairwise-summary.json`. Above1 favors
grouped. A complete ten-shape production-eligible subset also yields a
call-count-weighted hot-kernel sum. That sum is not full-model latency or a
rotating-weight measurement. M1 results do not establish a benefit against
SGLang's fused fallback.

Useful/issued matrix work, minimum I/O and nominal panel payload are documented
in [full-shape coverage](all-shapes.md) and the copied `shapes.json`. Fixed
grouped geometry issues256 times useful matrix work at M1 and twice the N-axis
work for final projection N128. Actual cache/HBM/LDS traffic and current
independent ceilings remain separate evidence; useful throughput alone does
not classify a bottleneck.

## Reproduction and artifacts

Source: grouped2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00 plus private BF16
datatype specialization; compiler c3d9acacf154a962410450c95059053eba385a6c,
native4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d;
AITERda5345189b300210f24b5668e4abdbacf2009946. The fetched upstream reference
remains0e44fb48d67eef694da3b828f68cc7b4a6bcb8c7, preserving execution pins.

Immutable input/source copies, scripts and growing raw evidence:
`data/flux2-gfx1250/grouped-gemm/pairwise-r1/`. Remote execution copy:
`/home/sujasper/flux2-gemm-20261202/grouped-pairwise-r1/`. The local monitor
copies partial results and regenerates the report every30 seconds; it does
not launch GPU workloads. Reusable summarizer:
`worktrees/flux2-gfx1250-grouped-gemm-bench/tools/flux2/summarize_gemm_pairs.py`.

```sh
data/flux2-gfx1250/mm-ladder/plot-venv/bin/python \
  worktrees/flux2-gfx1250-grouped-gemm-bench/tools/flux2/summarize_gemm_pairs.py \
  data/flux2-gfx1250/grouped-gemm/pairwise-r1 \
  --markdown docs/kernels/gemm/gfx1250/grouped-reference/pairwise-results.md \
  --plots docs/kernels/gemm/gfx1250/grouped-reference/plots/pairwise-r1
```
