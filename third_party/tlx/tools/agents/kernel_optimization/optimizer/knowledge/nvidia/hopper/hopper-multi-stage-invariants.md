# Hopper Multi-Stage Pipeline Invariants

Use this guidance only for NVIDIA Hopper (H100, sm_90) warp-spec kernels whose consumer loop already uses a chained `async_dot_wait(N>0, ...)` or deferred `barrier_arrive(empty_*[prior_buf])` pattern (see `hopper-warp-spec-pipeline-overlap.md`) AND is split into two or more inner-loop stages by an outer `tl.range(...)` boundary, where each stage differs only by a per-stage elementwise transform. Single-stage loops need only the underlying pipeline guidance.

## Recognize The Multi-Stage Shape

All must hold: the consumer loop carries a chained wait or deferred-arrive pipeline; an outer range boundary splits it into N stages over the same conceptual axis; each stage's only delta is a pure elementwise op (mask insertion, bias addition, scale change) applied to the post-`wait` tensor before the next consumer op. If the kernel has one inner-loop stage, stop — apply the base pipeline pattern directly.

## Replicate The Pipeline Per Stage Without Drains

Apply the chained-wait and deferred-arrive scaffolding identically in EVERY stage — the scaffolding is loop-invariant across stages; only the elementwise transform varies:

- Reuse the same SMEM ring buffer pool across all N stages, repeating the `barrier_arrive(empty_*[prior_buf])` deferral identically per stage.
- Carry the accumulator across stage boundaries WITHOUT reset; insert the per-stage mask/bias/scale between `async_dot_wait` and the next consumer op.
- Replicate asymmetric per-resource release timing per stage (e.g., A released at the first consumer retire, B held until a later retire) — never collapse any stage to a synchronous drain at a stage boundary.
- Peel ONE prologue before stage 1 and drain with ONE shared epilogue (`wait(0)`) after stage N; intermediate stage transitions carry no extra `wait(0)`.

When a per-stage elementwise op writes back to SMEM that a subsequent `async_dot` reads, insert a cross-proxy fence between the write and the read.

## Avoid The Multi-Stage Failure Modes

- Synchronous drain at a stage boundary: silently restores baseline timing in that stage — keep the chain continuous.
- Accumulator reset between stages: drops cross-stage accumulation — carry it through.
- Per-stage scaffolding drift (different deferral or release timing in one stage): phase divergence, hangs or stale results.
- Symmetric release in one stage of an asymmetric pipeline: exposes the held operand's load latency there.
- Missing cross-proxy fence on an SMEM write-back transform: the downstream dot reads stale SMEM.
- Collapsing the N-stage loop into N separately-pipelined loops: loses the shared prologue/epilogue amortization.

## Validate The Multi-Stage Pipeline

Verify correctness across stage counts, per-stage transform variants, boundary and single-iteration paths, and repeated launches. Confirm via warp-granularity attribution or NCU that in-flight MMA overlap spans stage boundaries with no per-stage drain bubble, and that barrier stall did not balloon. Promotion requires a stable end-to-end win.
