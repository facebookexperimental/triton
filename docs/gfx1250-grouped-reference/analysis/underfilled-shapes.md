# Why the smaller FLUX.2 shapes lag behind

The measured regressions are consistent with insufficient parallelism and
fixed per-tile work outweighing reuse. They do not establish a bank-conflict,
HBM-bandwidth or specific scheduling bottleneck. Fresh grouped ATT and
controlled variants are required to separate these mechanisms.

## The four production-eligible regressions

| Projection | M×N×K | Grouped tile / programs | AITER tile / workgroups | AITER/grouped time |
|---|---|---|---|---:|
| Text FF output | 512×6144×18432 | 256×256 / 48 | 128×256 / 96 | 0.830× |
| Text Q/K/V/O | 512×6144×6144 | 256×256 / 48 | 128×256 / 96 | 0.619× |
| Context embedding | 512×6144×15360 | 256×256 / 48 | 128×256 / 96 | 0.812× |
| Final projection | 3600×128×6144 | 256×256 / 15 | 128×256 / 29 | 0.622× |

These grouped grids have fewer output tiles than the 256-program cap. Every
persistent program computes exactly one output tile. Persistence therefore
provides no multi-tile setup amortization, and next-tile operand prefetch has
no useful successor. Source control flow still contains lookahead/descriptor
handling and output staging; dynamic shape tables prevent assuming all such
bookkeeping is compiled away.

AITER's 128-row tile roughly doubles the workgroup pool. More workgroups can
engage more GPU execution domains and spread the K loop across more concurrent
consumers. This is a launch-geometry fact, not a measured occupancy percentage.
The large LDS allocations limit residency: grouped reserves 320448 bytes;
AITER's 128×256 depth-2 NT source allocation is 208896 bytes (204 KiB), which
also exceeds half of the documented 320 KiB WGP LDS capacity. Confirm the
source model against the actual AITER code object and ATT placement.

The important wave comparison changes with AITER's smaller tile:

| Per-wave quantity | Grouped 256×256, four waves2×2 | AITER 128×256, eight waves2×4 |
|---|---:|---:|
| Output region | 128×128 | 64×64 |
| FP32 accumulator elements/lane | 512 | 128 |
| WMMA instructions per K128 panel | 256 | 64 |

Thus each grouped wave carries four times the accumulator and matrix work of
an AITER wave in these comparisons. The grouped offline objects allocate
822 VGPRs for the three small text/context cases and 814 for final projection,
with zero scratch spills. We have not measured the corresponding AITER128-row
VGPR count in this campaign. Lower allocated registers per wave would not by
itself prove better occupancy; placement and allocation granularity matter.

Grouped still has better nominal reuse here. For full text/context tiles,
halving AITER's M tile doubles its tile count while reducing each panel's
A+B payload from 128 KiB to 96 KiB: AITER has 1.5 times the nominal global
operand-panel payload. Its 64-square wave regions also require twice the
nominal LDS operand-fragment delivery per useful matrix FLOP of grouped's
128-square wave regions. Both issue the same matrix work for M512 and N6144,
which are fully covered by either tiling. Actual cache/HBM transactions can
differ from payload, and the epilogue is excluded from this model.

The faster AITER timings despite those larger request models make the tradeoff
clear: reuse can be less valuable than engaging more execution domains and
reducing per-wave work when the grid is small. It is not evidence that AITER
has less HBM traffic or that memory service is non-limiting.

The longer K cases lose less: grouped is about 1.21× slower on K18432 text
FF output and 1.23× slower on K15360 context, versus 1.62× on K6144 text
Q/K/V/O. This is consistent with setup/epilogue cost amortizing over longer
K, but K also changes cache working set and execution duration. Timing alone
cannot isolate fixed overhead from an interior-loop bottleneck.

## Final projection also wastes columns

N128 occupies only half of the selected N256 tile in both kernels. Grouped
issues matrix work for padded M3840×N256, versus AITER M3712×N256. Their
issued/useful matrix-work ratios are about 2.133 and 2.062, respectively.
The extra grouped padding alone is only a 3.45% issued-work difference;
it cannot explain the measured roughly 1.61× latency ratio on its own.

The 15-versus29 workgroup pool, per-wave accumulator size and tile-entry/store
costs are stronger candidates. A grouped N128 tile could eliminate redundant
column work and reduce output staging, but would retain only15 programs if
M256 stays fixed. An M128 tile would independently expand the grid. Those
are separate geometry experiments with explicit resource and schedule checks.

## M1 conditioning is a different problem

Grouped and AITER have the same N256 tile count on each M1 case: 24,48,72 or
144 programs/workgroups depending on N. AITER's advantage here therefore
cannot be attributed to doubling the workgroup count.

Grouped nevertheless computes a full M256 tile for one useful row; AITER uses
M128. That is 256× versus128× useful matrix work, four times the per-wave
accumulator/matrix work, and different wave/resource/scheduling budgets.
Grouped also retains the full input rings and dedicated C slots at M1;
only a tiny portion of the output is useful. Its eight32-row output chunks
and next-tile bookkeeping need trace inspection to quantify their exposed cost.
Zero descriptor bounds need not imply zero issuing/synchronization overhead.

All five conditioning diagnostics favor AITER, by about 1.15–1.67×. SGLang
keeps these operations on its existing fallback, where surrounding compiler
fusion may matter. These direct comparisons do not justify replacing that
fallback. A future M1 path would need a GEMV/small-M or fusion-oriented
evaluation, rather than treating it as another large dense GEMM.

## What to inspect and vary first

1. Capture grouped/AITER ATT for text Q/K/V/O and final projection, then
   partition each wave's time into entry, interior K work, and output drain.
   Normalize instruction/stall counts to issued matrix work and preserve
   tile boundaries. Inspect actual wave placement and active execution domains.
2. Test an existing grouped 128×256 schedule on the small text/context grids.
   The interface already admits `(128,256,depth2,C-staging1,cross-tile=True)`.
   This retains four waves while expanding the program pool. It also changes
   register ownership, C staging and the wrapper's automatic WMMA-queuing
   policy, so record those coupled changes and inspect the emitted ISA.
3. Independently evaluate an existing non-cross-tile schedule when every
   program handles one tile. Compare entry/lookahead and output-drain costs;
   disabling prefetch is not automatically beneficial if it changes C aliasing
   or fragment-lifetime scheduling.
4. For N128 final projection, evaluate width and height separately using
   supported schedules. A 256×128 dedicated-C variant targets column waste;
   a 128×128 non-cross-tile variant also expands the grid. Do not assign
   the combined gain to only one mechanism.

Every candidate must pass CPU compilation/resource checks, development-host
correctness including tails and short K, then stable-host matched timing,
graph correctness and ATT. Automatic policies are part of the experiment;
we should not repeat the earlier mistake of changing geometry while overlooking
a simultaneous scheduling-policy change. No candidate above has been accepted
or benchmarked by this discussion.

The current 256-square configuration remains the measured large-shape control.
This analysis supports a small set of shape-specific schedules within the
grouped GEMM architecture, rather than a universal switch to eight waves.
See the [completed report](pairwise-r1.md) and
[machine-readable evidence](../evidence/pairwise-r1/pairwise-summary.json).
