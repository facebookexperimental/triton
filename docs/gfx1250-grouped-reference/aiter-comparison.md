# AITER versus the BF16 grouped GEMM specialization

The grouped kernel reaches 2.422 / 2.381 useful PFLOP/s on the two FLUX.2
shapes, versus AITER's 2.348 / 2.299 in the completed reference screen. The
large improvement over accepted dense TLX is established by that screen;
the 3.1% / 3.4% latency advantage over AITER still needs order-balanced timing.

**Evidence status:** grouped source, compiled ISA and correctness-gated timing
are available. AITER's saved December 2 ATT is available and has been reanalyzed.
There is no completed grouped ATT yet. Fresh ATT for both providers and both
shapes, plus balanced timing, is queued on the stable host. On December 3 at
23:20–23:27 UTC it showed 100% activity without resident processes, following
page faults at 23:19. Our previous grouped batch completed healthy at 22:58.
Those later faults cannot be attributed to a kernel from these logs. The queue
requires a healthy idle GPU and does not attempt driver recovery or power actions.

## Performance and contract

| Shape, M×N×K | Grouped BF16 | AITER BF16 | Accepted dense TLX BF16 |
| --- | ---: | ---: | ---: |
| 4112×55296×6144 | 1153.65 µs; 2.422 PFLOP/s | 1190.03 µs; 2.348 PFLOP/s | 1780.37 µs; 1.569 PFLOP/s |
| 4112×6144×24576 | 521.58 µs; 2.381 PFLOP/s | 540.03 µs; 2.299 PFLOP/s | 770.73 µs; 1.611 PFLOP/s |

Both compared kernels consume BF16 A and physical weight[N,K], accumulate FP32
and store BF16 directly. There is no output conversion kernel, bias, weight
packing, split-K reduction or physical input padding. The grouped specialization
changes only the original list implementation's FP16 types and checks to BF16;
it does not establish public upstream BF16 support. All completed measurements
passed full FP32-reference and independent CPU FP64 spot checks, repeatability,
graph-output checks and host posthealth.

These are hot HIP graph medians of three independent processes, five calls per
graph and 21 event rounds. Original provider order was fixed. The queued run
uses six processes per provider/shape, alternates grouped→AITER and
AITER→grouped, and repeats all correctness checks. It remains a hot-cache
microbenchmark; rotating weights and end-to-end FLUX are separate measurements.

## Geometry and resource budget

| Quantity | Grouped BF16 | AITER |
| --- | ---: | ---: |
| Workgroup tile M×N×K | 256×256×128 | 256×256×128 |
| Waves; logical M×N wave grid | 4; 2×2 | 8; 2×4 |
| Output tile per wave | 128×128 | 128×64 |
| WMMA per wave / K128 panel | 256 | 128 |
| FP32 accumulator elements/lane | 512 | 256 |
| VGPR / SGPR allocation | 814 / 103, offline object | 444 / 73, saved reference object |
| Peak LDS allocation | 320448 B (312.94 KiB) | 278528 B (272 KiB) |
| Scratch / spills | Zero | Zero |
| Programs launched, input / output | 256 / 256, persistent | 3672 / 408, one tile per program |
| Internal matrix M extent | 4352 | 4352 |
| Input / output tile count | 3672 / 408 | 3672 / 408 |
| K128 panels, input / output | 48 / 192 | 48 / 192 |

Both issue the same padded matrix work: 5.84% above useful work, because only
16 rows of the last M256 tile are useful. Descriptor bounds prevent invalid
memory accesses, but do not remove that tile's issued WMMA work. Group count
one is distinct from cluster size one: neither selected kernel uses multicast.

Grouped's per-wave register count is higher, but its simple workgroup aggregate
is 4×814=3256 register slots per lane-equivalent, versus 8×444=3552 for AITER.
That arithmetic is a budget comparison, not proof of better occupancy: placement
and allocation granularity act per SIMD. Both LDS allocations exceed half the
documented 320 KiB WGP capacity, precluding two such workgroups sharing one
LDS allocation domain. Fresh ATT must confirm actual wave placement/residency.

The selected grouped path has **dedicated two-slot 32×256 C staging**, alongside
the A/B rings. Despite `C_STAGING_MODE=0`, the `HYBRID_TILE_PREFETCH` branch
does not alias C onto A. The emitted allocation is A139248+B147424+C33776 bytes,
plus alignment. AITER aliases its full C tile onto dead operand storage.

## Where grouped has better reuse and less posting work

A square 128×128 wave tile consumes fewer independently loaded operand
fragments than AITER's 128×64 wave tile for the same matrix work. Emitted
grouped code confirms 256 `ds_load_b128` for 512 WMMAs in its two-panel steady
loop. The saved AITER ATT has 96 loads per 128 WMMAs. Normalized to equal
issued work, grouped has 64 versus 96 LDS loads: **one-third fewer bytes**.

| Nominal payload, decimal GB | Input grouped / AITER | Output grouped / AITER |
| --- | ---: | ---: |
| Global A/B panel payload | 23.10 / 23.10 | 10.27 / 10.27 |
| LDS→register operand fragments | 46.20 / 69.31 | 20.54 / 30.80 |
| Algorithmic minimum tensor I/O | 1.185 / 1.185 | 0.555 / 0.555 |

The model counts each b128 instruction as 16 bytes×32 lanes. It excludes
epilogue/metadata traffic and describes payload, not physical transactions or
bank/partition conflicts. Bounds and cache service affect global traffic.

Grouped's fused posting assigns A to waves0/1 (hint3) and B to waves2/3
(hint12). A single instruction site selects each issuing wave's descriptor;
it does not combine A and B into one memory transaction. Its steady loop has
one TDM post per wave per K panel. AITER posts both A and B per wave. Combined
with grouped doing twice the work per wave, this is 0.5 versus 2 TDM posting
instructions per 128 WMMAs. Total nominal operand payload is unchanged.
These masks span the documented even/odd SIMD pairs; they should not be
described as A exclusively on one pair and B on the other.

Persistence lets grouped retain group metadata, descriptors and input buffers
across output tiles. It prefetches the next tile's first two K panels into
released input slots during the current tile's final panels. The dedicated C
slots preserve those prefetched operands while output stores drain. This
amortizes tile-entry setup and can hide the next tile's startup latency.

Persistence does not remove the finite-grid tail. Input programs handle 14 or
15 tiles (88 handle15); output programs handle one or two (152 handle2). Under
an illustrative 256-equal-worker model, average/max tile-count ratios are
95.6% and 79.7%. AITER's ordinary grid has the same basic round-count tail
under that model. Actual residency and costs must be measured before using
these ratios as utilization estimates.

## Where AITER has a better register budget and finer control

Grouped holds twice as many accumulators per lane and uses 814 VGPRs. Its
emitted steady loop consequently contains **178 `s_set_vgpr_msb` instructions
per 512 WMMAs**, plus 44 ALU dependency waits. AITER's saved interior ATT has
no executed register-MSB selection instructions. This is a concrete codegen
cost to investigate; without grouped ATT we cannot assign a time penalty.

Both consume K32 fragments and interleave future LDS reads with WMMA. Grouped
expresses one full-wave dot per K32 slice with lifetime fences; LLVM visibly
interleaves some reads with these dots. AITER explicitly divides its wave tile
into quadrants, schedules LDS loads among small WMMA groups, and uses opposite
wave-parity traversal orders. This offers finer placement and smaller live
operand bundles, supporting its lower per-wave register footprint. Its extra
waves may hide latency; they also require more LDS fragment delivery.

An emitted grouped K128 panel contains two barrier handoffs. Counting from
the start of its steady loop, the first release signal follows192 WMMAs,
its wait follows197, then refill/readiness signal follows197 and its wait
follows202. The remaining54 WMMAs execute after that second wait. The second
panel repeats these positions at448/453/458. Thus each signal/wait pair has
five WMMAs between it, and the old slot is refilled before the panel's final
register-only work finishes. This is already an overlapped pipeline.

AITER has one barrier handoff per K128 panel. At equal issued work, both have
one barrier wait per128 WMMAs; counting barriers per panel alone exaggerates
grouped's overhead because its wave panel contains twice as much work.
Their ordering, skew and exposed waiting costs still differ.

**Correction to the earlier AITER source-based description:** saved input and
output ATT show zero executed WMMAs between every matched barrier signal and
wait (1500 and776 pairs including prologue/epilogue). Interior refill occurs
after112 of128 WMMAs, leaving16 matrix instructions afterward. Source-level
split-barrier intent does not establish generated matrix overlap between
signal and wait. The previous report's claim of such executed overlap was
too strong. Refill-before-final-compute and finer LDS scheduling remain supported.

The saved AITER interior issue gaps are median8, P90 40/41 and P99 91/92
cycles for input/output. Tensor-readiness stall is0.18/0.38 cycles per issued
WMMA; LDS-wait stall is1.55/1.54 and barrier-wait stall1.69/1.62. These show
a well-overlapped historical AITER pipeline. They are not a fresh grouped
comparison or device-wide utilization percentages.

## Epilogue, layouts and locality

AITER stages one full converted C tile and issues its partitioned TDM store,
then drains before the workgroup exits. Grouped converts/stages eight32×256
chunks into two dedicated C slots, waits before reusing an older slot, and
allows the last stores to overlap the next persistent tile's entry. This
preserves input prefetch at the cost of more staging steps and peak LDS.
Neither epilogue can be called faster until grouped's store/drain trace is
available. The saved AITER input ATT has65161 summed final-store-wait stall
cycles over30 sampled waves; that sum is not kernel wall time.

Both enable the same prologue scheduler setup, including
`HW_REG_WAVE_SCHED_MODE[2]=1`. WMMA queuing is therefore **not an exclusive
grouped advantage**. Both use wide ordinary LDS loads and padded layouts;
no transpose-LDS opcode is required by these emitted paths. Grouped's A/B
row pitches are136/144 BF16 elements; AITER's are136/136. Padding differences
do not prove conflicts. Neither selected path has explicit partitioned LDS
placement or an L2-prefetch-distance hint.

Both use group-M4 tiling. AITER permutes all output workgroups with
`(pid%8)*(num_workgroups//8)+pid//8`. Grouped applies chunk2 XCD remapping
to256 persistent program IDs, then advances each by256 tiles. These produce
different tile streams and potentially different near/far L2 service. Equal
global payload is not equal locality, and an XCD/cache win needs counter or
controlled remapping evidence.

## Why the performance can be close despite different designs

The credible explanation is a tradeoff: grouped reduces LDS delivery and
TDM posting overhead and amortizes tile startup, while AITER uses a smaller
register footprint and more finely controlled compute/load scheduling.
Grouped's larger register addressing cost, two-stage handoffs and chunked
epilogue can consume some of its reuse advantage. The initial timing is
consistent with those mechanisms; it does not quantify their contributions.

Useful work is2.794T/1.242T FLOPs, issued matrix work2.957T/1.314T. The prior
stable dense BF16 calibration of4.111 PFLOP/s gives optimistic issued-work
floors719/320 µs, below grouped's1154/522 µs. Current clocks, scheduling
availability and memory traffic remain missing. The prior18.33 TB/s logical
copy rate and minimum I/O do not rule out a memory bottleneck. In particular,
global panel requests are about20 times minimum tensor I/O, with unknown
HBM/L2 service proportions. LDS traffic must be assessed against LDS capacity
and bandwidth rather than HBM bandwidth.

The largest improvement over our accepted dense128×128 kernel comes from
features already present here: larger workgroup reuse, square wave reuse,
K32 register pipeline, fused posting, persistence and cross-tile prefetch.
The grouped reference provides a concrete modular architecture to evaluate;
we need not treat AITER's eight-wave mapping as the only route forward.

## Follow-up evidence and reproduction

Queued unit: `sujasper-flux2-grouped-att-20261203-r1.service`, six-hour wait
limit, stable physical GPU0 `0001:01:00.0`, 256-CU SKU. The queue rechecks
resident processes, activity, recovery settings, physical mapping and new
driver errors around each workload. It profiles only already validated
grouped/AITER kernels. ATT uses SE0/CU0/SIMD0,256 MiB, matching dispatch7,
and the verified profiler SDK/decoder overlay. No custom-counter register
writes are included. Check completeness/overflow and sampled wave coverage
before accepting decoded comparisons.

First compare equal issued work: grouped256 WMMAs per K128 wave panel versus
AITER128. Exclude each persistent tile's first/last panel separately; a
single cut at the wave ends would incorrectly count intermediate tile
epilogues/startups as steady K-loop stalls. The new `compare_gemm_att.py`
checks complete tile counts and performs that normalization. It reproduces
the saved AITER gap statistics. Then separate interior K work, persistent
tile handoff and final output drain. Fresh timing and traces precede any
controlled ablation or performance claim.

Source: grouped upstream2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00 with private
BF16 dtype patch; compilerc3d9acacf154a962410450c95059053eba385a6c;
AITERda5345189b300210f24b5668e4abdbacf2009946; Torch2.12.0+rocm10.1.0;
HIP7.16.26385; FlyDSL0.5.3. Fetched upstream reference currently
0e44fb48d67eef694da3b828f68cc7b4a6bcb8c7; execution source/compiler remain
pinned to preserve comparisons.

Raw timing/source/ISA: `data/flux2-gfx1250/grouped-gemm/r0/`.
Static accounting, historical AITER normalization, prepared queue and future
fresh artifacts: `data/flux2-gfx1250/grouped-gemm/att-comparison-r1/`.
Saved AITER ATT: `data/flux2-gfx1250/mm-ladder/20261202-reference/`.
Benchmark/analyzer: `worktrees/flux2-gfx1250-grouped-gemm-bench/tools/flux2/`.
No optimization is promoted or pushed by this comparison.
