# Group-size-one gfx1250 grouped GEMM reference

## Active optimization direction

The user selected this grouped GEMM architecture as the development baseline
on December 3, 2026. Continue from its validated private BF16 specialization
for the two FLUX.2 shapes, initially retaining the four-wave2×2 layout.
The [original dense-MM ladder](https://github.com/suryajasper/fb-triton/blob/gfx1250-flux2-tlx-dense-matmul/docs/gfx1250-mm-ladder/README.md), its branches,
accepted stages, rejected experiments and raw evidence remain preserved as
historical controls. Further independent dense-MM implementation work is paused.

The grouped reference has passed correctness and benchmark screening, but
its fresh ATT remains a prerequisite for
a fully profiled optimization baseline. The initial small AITER timing margin
does not prove four waves optimal. Treat layout-coupled register/reuse/schedule
choices separately from persistence, TDM issuer distribution, tile prefetch,
output staging and locality choices. Evaluate one change at a time within the
four-wave architecture before considering another wave mapping. Preserve full
correctness, repeatable timing and trace justification requirements for every
accepted optimization. No new kernel change is accepted by this pivot alone.

## Reference configuration and evidence

The [supported-shape pairwise campaign](pairwise-campaign.md) queues six
AB/BA comparisons of grouped BF16 and AITER for each of15 supported shapes.
Its [results table](pairwise-results.md) accepts only stable-host records with
completed correctness and posthealth, and distinguishes M1 diagnostics.

The campaign completed successfully on December4 UTC: all90 pairs and180
benchmark processes passed correctness and GPU health. See the
[completed report](analysis/pairwise-r1.md) for per-shape timing/ranges,
call-weighted contributions, geometry limitations and plots. Grouped wins
six shapes; AITER wins the four smaller production-eligible grids and allfive
conditioning diagnostics. The ten-shape hot-kernel sum is97.27ms grouped versus
99.10ms AITER,1.85% lower; this is not end-to-end model latency.

The [full-shape campaign](all-shapes.md) extends evaluation to all16 DiT GEMM
shapes, preserving unsupported and fallback cases. Its generated
[measurement status](all-shapes-status.md) separates development correctness
from stable-host timing. The existing four-wave geometry remains fixed.

The completed benchmark uses exact shapes4112×55296×6144 and4112×6144×24576, G=1, physical weights[N,K], FP32 accumulation and native16-bit output. Source is the current grouped GEMM implementation at2b6413c49ccfea09fd87c0eec8636f0fd7eb9c00. Existing compiler is pinned c3d9acacf154a962410450c95059053eba385a6c, native SHA4f0ea0ae81ce4c583cfc567efab80021573db8f77788f056695a3f6d8958864d. Both FP16 reference and BF16 dtype specialization compile for both shapes without spills, within320KiB LDS budget. CPU evidence is not GPU correctness or performance proof.

Use the list/pointer-table path because M4112 is ragged for the256×256 tile. Group count1 and workgroup cluster size1 are distinct settings. Four-workgroup multicast requires aligned M1024 and cannot be used on this exact shape. No padding or matrix repacking is introduced.

Configuration:256×256×128,4 warps,2 TDM buffers, group-M4, within-group cross-tile prefetch, dedicated two-slot32×256 C staging, chunked XCD remapping with8 logical XCDs and chunk2, L2 prefetch0, cluster1, multicast off. Despite C_STAGING_MODE=0, the selected hybrid path uses dedicated C storage to preserve prefetched inputs. Persistent program count256 (smoke4). WMMA queuing follows the existing wrapper's enabled policy for this configuration.

The original pointer-table implementation and public validator assume FP16. Its unmodified source is preserved as gfx1250_fp16.py. A private BF16-only copy changes pointer types, descriptor/LDS/output element types and host dtype checks; the exact diff is bf16-dtype.patch. No scheduling or geometry is changed. This is a benchmark specialization, not a claim that the public upstream interface accepts BF16. Both types accumulate in FP32 and store directly to their native dtype, without a separate output conversion. The reported up-to3PFLOP/s claim is not assumed to apply to G1, ragged-M, cluster1 or BF16.

Queue: sujasper-flux2-grouped-20261203-r0.service on heliosr-1b114-d04-1.mnb.dcgpu. Shared lock /data/lock/amd-gpu.lock; six-hour wait limit. Refuse resident processes/nonidle GPU. After acquiring verified idle hardware, restore previously requested driver load settings recovery=-1/halt0 using only a nonforced unload/reload when necessary. No power action or forced reset is authorized by this queue.

Run order: FP16/BF16 smoke257×513×512, exact-shape correctness for each type, then three independent graph benchmark processes per shape/provider. BF16 AITER and accepted TLX controls run separately. Each launch synchronizes before full GPU FP32 and independent CPU FP64 checks; graph results are checked before/after timing. Tables/outputs are allocated before timing and kept alive. Per-process GPU utilization, process, physical identity and new-error checks are preserved. Any correctness, timing-process or posthealth failure stops the batch without automatic retry.

Useful work2.79401T /1.24178T FLOPs; minimum16-bit I/O1.18476GB /0.55463GB. M padding5.84% for256-row tiles; nominal panel requests23.10GB /10.27GB before cache/bounds effects. These are request models, not measured HBM traffic. Prior stable dense BF16 calibration4111.24TFLOP/s and logical-copy18.33TB/s are references; actual clocks, cache/HBM traffic and LDS bandwidth remain unmeasured. Different datatypes will be reported separately.

Local artifacts: data/flux2-gfx1250/grouped-gemm/r0. Remote execution copy: /home/sujasper/flux2-gemm-20261202/grouped-20261203-r0. Worktree: worktrees/flux2-gfx1250-grouped-gemm-bench, branch gfx1250-flux2-tlx-grouped-gemm. The queue completed successfully: six correctness runs and24 benchmark processes passed. See [results](results.md). The private BF16 specialization achieved about2.4PFLOP/s on both shapes. Timing/profiling promotion requirements remain separate from this reference screen.

See [AITER comparison](aiter-comparison.md) for geometry, emitted scheduling,
reuse and resource tradeoffs. Fresh grouped/AITER ATT and balanced timing are
queued behind the stable host health gate; the report distinguishes available
source/ISA and historical ATT evidence from pending captures.

## Branch contents and next investigation

Development branch: `gfx1250-flux2-tlx-grouped-gemm` on the user's fork.
The exact measured BF16 reference and reusable harness commands are in
[tools/flux2](../../tools/flux2/README.md). Raw per-process timing/correctness
records, pre/posthealth and paired summaries are in
[evidence/pairwise-r1](evidence/pairwise-r1/pairwise-summary.json).
The [underfilled-shape analysis](analysis/underfilled-shapes.md) separates
geometry facts, source-level mechanisms and unmeasured profiling hypotheses.
The complete workspace retains the original raw ATT and recovery logs; this
branch packages the benchmark evidence needed to reproduce the result table.
