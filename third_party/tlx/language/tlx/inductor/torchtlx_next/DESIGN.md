# TorchTLX Next: design

TorchTLX Next is a prototype compiler layer from ATen to TLX. It decides how a multi-contraction ATen
computation is decomposed, which hardware components execute each part, how those components are joined on
chip, and where the kernel boundaries are; it then emits warp-specialized TLX kernels built from tlx.ops'
own roles where they fit. This document states what the code does and what was measured. Labels:
**verified** (tested or measured), **interpretation**, **hypothesis**.

Contents: 1 motivation; 2 architecture; 3 boundary with Inductor; 4 reuse matrix; 5 computation view; 6
HW-first decomposition, composition and mapping; 7 tlx.ops component contracts; 8 Core and Configs; 9
walkthroughs; 10 partitions; 11 Configs-only experiments; 12 evidence; 13 limitations; 14
sm_90; 15 gfx950 and collectives.

## 1. Motivation and the three pillars

A GEMM template with prologue and epilogue hooks can fuse elementwise work around one contraction. It cannot
choose to keep one contraction's whole output in shared memory as the next contraction's operand, to stream
it tile by tile into a second mainloop, to split a reduction across programs and combine it later, or to run
both contractions as CTA-pair MMAs that exchange the intermediate over DSMEM. Those are joint decisions over
decomposition, execution composition and physical mapping, and they change kernel boundaries and
intermediate buffers. The prototype tests whether a small compiler can make them from reusable mechanisms:

1. **Hardware capability reuse.** Where their contract fits, tlx.ops' per-tile producer and MMA roles run
   verbatim inside composed kernels, extended only through narrow operand-source contracts (`A_BUFFERS`,
   `N_PIECES`, `B_VIEW`) that leave standalone tlx.ops unchanged (identical PTX, section 7). Elsewhere the
   core owns one producer and one MMA implementation (`compose._producer_body`, `_own_mma`): the SLAB and
   pair-SLAB mainloops by default, the standalone `own` GEMM, CTA-pair composition and the B-only producer of
   a GEMM whose A is on chip. Section 7 lists which is which.
2. **HW-first execution expressiveness.** The same computation admits several physical realizations (a
   contraction chain materialized, streamed, or resident; a reduction completed in an epilogue, in a row
   kernel, or partitioned and combined), chosen per hardware budget and measured.
3. **Sustainable evolution.** A small core of mechanisms, legality checks and search, and declarative Configs
   that carry optimization knowledge (tile spaces, budgets, composition recipes, cost parameters). New
   knowledge, including what an agent learns from kernel libraries, enters as Configs data.

The prototype is not an attempt to be independent of Inductor (section 3).

## 2. Architecture

```
 ATen FX graph (post-grad or make_fx)
   |  semantic.from_graph  (+ Inductor's native_layer_norm decomposition)
   v
 Program: Contract / Map / Reduce over named axes, operand alignments, input views        [computation view]
   |  rewrite.canonicalize; strategy.variants (numerical class + Guarantee per rewrite)
   v
 chain edges + ChainMode per edge (MATERIALIZE / STREAM / SLAB);  Partition per unit       [decomposition]
   |  strategy.units / candidates / coordinate_search  (Configs: spaces, recipes, costs, budgets)
   v
 Strategy: per-contraction GemmConfig, per-edge mode + CompositionRecipe, RowConfig          [one candidate]
   |  lower: policies (stream_compose, slab_compose, pair_slab_compose, single_gemm, row_kernel)
   |         over mechanisms (compose: GEMM instances, operand sources, pieces, roles, channels)
   v
 KernelIR: buffers, channels (checked endpoints and domains), tasks; Launch + Partition      [physical structure]
   |  emit.render  (ExternalKernel launches realized by Inductor)
   v
 ExecutionPlan: TLX module + guarded launcher; describe(), dump(), stats                      [selected realization]
```

Modules: `semantic` (computation view), `rewrite`, `tiling` (axis roles, chain edges), `partition`,
`storage`, `schedule` (Channel, Task, KernelIR, ExternalKernel), `compose` (mechanisms), `lower` (policies,
legality, row kernels), `strategy` (candidate spaces, cost, search), `inductor` (row units realized by
Inductor), `emit`, `api`; `gfx950`, `gfx950_roles`, `row_block` and `comm` (section 15); `configs` (schemas), `default_configs` (built-in knowledge); `reference`
(hand-wired kernels kept only for A/A).

## 3. Ownership boundary with Inductor

- TorchTLX Next takes an ATen FX graph (`api.compile_graph(gm, example_inputs, configs=...)`) and returns an
  `ExecutionPlan`. In PT2 (`passes/next_regions.py`, sm_90, off by default) a post-grad pass matches known
  multi-contraction subgraphs and lowers each to one extern kernel that runs a plan with a pinned `Strategy`;
  nothing is searched at compile time. Dynamo, AOTAutograd, dynamic shapes, graph-level scheduling, output
  allocation (`Program.out_args`, `row_splits`) and the runtime stay in PT2.
- `passes/next_autofuse.py` (gfx950, off by default) needs no known subgraph: it cuts the post-grad graph into convex
  regions of modeled ops, searches a plan for each and races it, in turns, against Inductor's own code for the region.
  A winner becomes one call that carries the region's ATen source; a loser, or a region Next cannot run, stays in the
  graph as it was. Coverage grows with the front end, not with patterns (section 15.4).
- TorchTLX Next owns: the decomposition of a multi-contraction region (chain modes, partitions, where a
  reduction completes), the composition of warp-specialized kernels, their physical mapping (CTA pairs,
  storage spaces, ring depths), and the joint search over those choices.
- Inductor owns, when used: graph capture and decompositions, and the realization of row units (pointwise
  and reduction kernels that no composed kernel absorbs), under TorchTLX Next's boundary decisions.
- Why not one more Inductor template (**interpretation**): a template could compute a multi-contraction region;
  the question is not mathematical expressiveness. Inductor's template interface chooses among candidates per
  node (`select_algorithm`) and fuses epilogues into the chosen kernel, so each multi-contraction realization
  would be a separate hand-written template with its own autotuning space. What the prototype adds is a
  joint choice across nodes (chain modes, partitions, kernel boundaries, buffers) searched as one space, and
  execution structure (roles, channels, operand sources) reused across those realizations instead of being
  re-written per template. Doing that inside Inductor would need a scheduler-level hook for the joint choice.

## 4. Reuse / extend / own matrix

| Capability | Inductor has | Decision here | Status |
|---|---|---|---|
| Graph capture, ATen | `make_fx`, AOT graphs | reuse | **verified** (`semantic.trace`, `from_graph`) |
| Decompositions | `select_decomp_table` | reuse selectively: only `native_layer_norm` | **verified**: the full table turns `silu` into `neg/exp/add/div` and casts into `prims.convert_element_type`, which loses the tile-transform and rounding units |
| Semantic and dependency analysis | IR nodes with loop bodies and sympy indexing, scheduler dependencies | own a small view (section 5) | the composition needs contraction roles, cross-contraction axis binding and reduction placement relative to tiles, which Inductor's per-buffer loop bodies do not expose directly (**interpretation**) |
| Logical indexing, layouts | `FixedLayout`, strides, indexing | own: alignments, input views, physical axis order for TMA | **verified** |
| Pointwise and reduction fusion | scheduler fusion | own inside composed kernels (`TileContext`); reuse for row units (`RowConfig("inductor")`) | **verified** correct; performance in section 12 |
| Tile-coverage reduction epilogues | template epilogue fusion | own: the row epilogue sweeps TMEM slices inside a warp-specialized kernel | **verified** in code |
| Partial-result combination | split reductions | own the decision (`Partition`); realization generated or by Inductor | **verified** (split-K combine realized by Inductor, GPU test) |
| Kernel realization | Triton codegen | own for warp-specialized TLX; reuse Inductor for row units | **verified** |
| Autotuning, caching | per-node autotune, FX graph cache | own the joint search; reuse Triton's benchmarking; kernel sharing by source; no persistent plan cache | **verified** in code |

Removed in favor of Inductor: nothing yet. The generated row kernel stays the default because the measured
comparison does not favor Inductor everywhere (section 12) and the Inductor path adds compile time.

## 5. The minimum computation view

`semantic.Program` keeps three op kinds because they expose structure the hardware mapping uses: `Contract`
(maps to tensor-core MMAs), `Map` (an elementwise tile transform), `Reduce` (a reduction whose physical
realization is chosen later). Everything else is derived from ATen.

What the view records (**verified** in code):
- **Iteration domains.** Every op that combines operands gets its own domain axes: a `Map` of several
  tensors gets fresh output axes, a `Contract` fresh `m`, `n`, `k` (and batch) axes.
- **Operand indexing.** Each operand dimension is *aligned* with one domain axis (ATen broadcasting; the
  contraction's operand positions).
- **Axis identity.** Alignments unify a domain axis with the operand's axis (union-find), in program order,
  operands that depend on a contraction or reduction first, unless the unification would give one value the
  same axis twice. Then the operand is re-indexed instead: an input is read through a *view*
  (`Program.views`: a leaf value with its own axes over the same storage); a pointwise map of inputs is
  recomputed over views. Programs without such a conflict get exactly the axes the earlier eager
  unification gave (all A/A corpora identical).
- **What this is not.** It is a conflict-aware alignment representation: axis identity stays global, and
  operand indexing departs from it only where a conflict forces a view. It is not a set of independent
  per-operand access maps (as Inductor's indexing expressions are); ops still read each operand on the
  operand's own named axes.
- **Computed values under two identities** (a reduction or a contraction output read on two different axes)
  are rejected at trace time with `NotImplementedError` naming the value: an explicitly unsupported capability,
  not a silent-wrong-result risk (tests: `p * p.T` and a row mean broadcast along both axes). Supporting it
  would need per-operand access maps in the lowering (a tile reading a computed value through another axis).
- **Dependencies, partial results, numerics.** Producer and user relations; `Partition` records (section 10);
  casts are explicit `Map("cast")` rounding points that rewrites must preserve or report.
- **Logical and physical layouts.** Value axes are logical; `input_layouts` and `tensor_dims` record the
  physical order for TMA descriptors and pointer strides.

Regression tests (**verified**): `x[m, k] * sigmoid(x @ w)[m, n]` with `k == n` (previously rejected) now
traces with `x` read through a view on `[m, n]` and runs correctly on GPU; a vector broadcast once along `n`
and once along `m` gets two identities; `x @ x.T` reads its right operand through a view (GPU-correct);
`p * p.T` for a computed `p` is rejected by name.

What this view gives that Inductor's optimization interface does not conveniently give: contraction roles and
the binding of one contraction's output axis to another's reduction axis; where a reduction's input tiles
come from relative to a GEMM tile (which decides whether it completes in an epilogue); operand alignments
independent of buffer layouts. Everything else is ATen's.

## 6. HW-first decomposition, composition and physical mapping

The core keeps the semantic op and its physical realization apart; the realization is a candidate choice.

| Computation | Physical realizations in the prototype |
|---|---|
| Contract | tcgen05 MMA in a re-emitted role or in tlx.ops' role; single CTA or a CTA pair (cta_group::2); split over K (partitioned); block-scaled MXFP8 on tlx.ops' MXFP8 roles |
| Contract -> Contract | MATERIALIZE (HBM between two kernels); STREAM (hidden tile streamed or resident in SMEM, the consumer accumulates over it); SLAB (whole intermediate resident in SMEM as the consumer's B), on one CTA or a CTA pair |
| Map | registers of a tile transform role, an epilogue, or a row kernel |
| Reduce | in a GEMM epilogue when the tile covers the reduced axis (row epilogue, TMEM slice sweeps) or when a CTA cluster covers it (one DSMEM exchange of per-row partials per reduction level); across streamed tiles in a transform role; in a row kernel (resident or chunked); partitioned with a combine (H split) |

Relationships among the abstractions (compose.py, schedule.py):
- **Computation domains** become **sequence domains** (`Seq`, `Pieces`): the loops a role walks, with their
  linear slot index.
- **Execution components**: a `Gemm` instance (tile, operand sources, accumulator channel, outer items,
  tiles, reduction steps, pieces, CTA count) produces a producer role and an MMA role; the policy adds
  transform and epilogue roles from the Program's ops.
- **Operand sources**: TMA from HBM, or `OnChip` from another role's channel, streamed (one slot per
  reduction step) or resident (one slot per outer item, read through a per-step view).
- **Tile traversal**: outer items (persistent batch elements), output tiles, reduction steps, pieces.
- **Storage placement**: SMEM or TMEM buffers with depth; lifetime-disjoint aliases.
- **Execution roles and channels**: every channel gets its one writer and one reader from the roles'
  declared reads and writes; both must walk one domain (`derive_links`).
- **CTA and cluster mapping**: `Gemm.ctas` (leader-issued pair MMAs, loads completing on the leader's
  barrier, cluster-scope channels).

## 7. tlx.ops component contracts

The composed kernels call tlx.ops' `_process_tile_producer_inner` and `_process_tile_mma_inner` verbatim when
the contract fits; otherwise the composition layer's generic producer (`_producer_body`) and MMA
(`_own_mma`) roles, which exist once and serve every policy.

| Contract item | Producer role | MMA role (`_process_tile_mma_inner`) |
|---|---|---|
| Operand source | A and B from TMA into one ring slot | A from the ring or its own channel (`A_BUFFERS`); B from the ring or a resident view (`B_VIEW`) |
| Tile extent, layout | tile ids through `_compute_pid` | row-major or transposed views (`A_ROW_MAJOR`, `B_ROW_MAJOR`) |
| Iteration domain | k tiles of one output tile | k tiles of one output tile; the caller walks tiles and outer items |
| Accumulator | - | TMEM slot `cur`, `N_PIECES` equal pieces per slot, empty wait and `tcgen05_commit` |
| Buffer lifetime | ring slots released by the MMA | ring slot by the last piece's MMA; own-channel A by a commit; resident B held by the caller |
| Synchronization | expect-bytes on the full barrier | full/empty barriers per slot; tcgen05 completion order |
| CTA | single CTA or the collaborative pair | composition options are single-CTA |

`B_VIEW` (new): B is slot `B_VIEW_SLOT` of a resident `[K, B_VIEW_N]` buffer; k step `k` reads rows
`[k * B_VIEW, (k + 1) * B_VIEW)`; the ring holds A alone. It lets SLAB's GEMM2 run tlx.ops' MMA role on the
resident Z. The plain path now sits in the `else` of the constexpr `if COMPOSED:` (Triton compiled and
type-checked the code after a constexpr-if `return`, so a resident buffer met the ring indexing).
**Verified**: the code sections of the PTX of 21 kernels (tlx.ops mm in six configurations, addmm, mm_bias_grad,
and our tlx.ops-role kernels) are identical before and after; DWARF sections differ only by line numbers.

Block-scaled contractions (`_scaled_mm` with E4M3 operands and E8M0 scales, one per 32 values along K, in
cuBLAS's blocked layout) bind tlx.ops' MXFP8 roles (`mm_mxfp/sm100.py`) as they are. The frontend keeps
`_scaled_mm`'s contract: `Contract.scales` and `scale_format` name the scale inputs and their layout, the
accumulator is fp32 and every epilogue op follows it. Differences from the BF16 roles that the composition
speaks:
- one ring slot holds A, B and both 512-byte scale atoms (128 rows x 128 k values) on one transaction-counted
  barrier; the scale descriptors view the flat blocked scales as `(1, rows/128, K/128, 2, 256)`;
- the MMA role leaves the accumulator protocol to its caller: wait for the TMEM slot, issue, commit;
- the scaled MMA stages its scales in 64 TMEM columns beside the accumulators, which the TMEM budget counts;
- M may be ragged (TMA zero-fills and clips; the scales of a ragged operand are padded to whole atoms; tlx.ops
  pads natural-layout scales the same way); N is a multiple of `BLOCK_N`.
Eligibility (`lower._check_scaled`) names each missing capability. The interpreter decodes each 32-value block
before the matmul, so the oracle sees exactly the operands the MMA sees.

Which roles run where (**verified** in code):

| Kernel | Producer | MMA |
|---|---|---|
| standalone GEMM, `tlx_ops` / `tlx_ops_collab` | tlx.ops | tlx.ops |
| standalone MXFP8 GEMM (`tlx_ops_collab` only) | tlx.ops (MXFP8) | tlx.ops (MXFP8) |
| standalone GEMM, `own` | core (`_producer_body`) | core (`_own_mma`) |
| STREAM GEMM1 | tlx.ops (`tlx_ops_collab`) or core | tlx.ops or core |
| STREAM GEMM2 (on-chip A) | core (B only) | tlx.ops (`A_BUFFERS`, `N_PIECES`) or core |
| SLAB GEMM1 (row-group pieces) | core | core |
| SLAB GEMM2 (resident B) | core (A only) | core by default; tlx.ops (`B_VIEW`) as a Configs choice |
| pair SLAB (CTA pairs) | core | core (tlx.ops' composition options are single-CTA) |

The core's producer and MMA roles exist once and serve every policy; the hand-wired references
(`reference.py`) are the remaining duplication.

## 8. Core Compiler and Configs

The core owns mechanisms, legality, transformation algorithms, cost formulas and the search. Configs
(`configs.py` schemas, `default_configs.py` data) carry reusable optimization knowledge and permissible
choices; a `Strategy` is one concrete candidate; an `ExecutionPlan` is the selected, realized execution.
Public and private Configs use the same schemas and the same entry point; schemas are frozen dataclasses and
enums (no callbacks, expressions or source text).

- Schemas: `TilingPolicy`, `DecompositionPolicy`, `StoragePolicy`, `SchedulingPolicy` (now including
  `row_realizations`: generated and/or Inductor), `SearchPolicy`, `CostModel` (parameters only),
  `RewriteRule`, `CompositionRecipe`, `RowDefaults` (the row kernel's automatic choices: resident width
  cutoff, rows and warps per program, chunk widths; the H-split combine tile).
- Row realization: `row_realizations` governs every row unit. Joint autotuning covers the units the search
  enumerates (the rows after a contraction with one reduced axis), over every listed realization; every
  other row unit (input prologues, maps over several contractions) takes the first listed realization as a
  Configs-controlled default, not a tuned choice. No realization outside the list is used: an Inductor-only
  Configs never falls back to generated kernels, and an explicit `Strategy` naming an unlisted realization
  is rejected.
- Search: after the per-unit top options and the sweeps, `SearchPolicy.refine_per_unit` measures options one
  config axis away from the pick (ring stages aside) and moves to any faster one. The estimate does not rank
  the epilogue store, accumulator depth, swizzle group or epilogue warps, and the measured best often differs
  from the top-ranked option only in one of them.
- Row clusters: `DecompositionPolicy.row_cluster_max_ctas` offers row epilogues whose n tiles span a cluster
  (`GemmConfig.reduce_ctas`), appended after every other option so earlier options keep their positions.
- Validation in two levels: each record checks its value domains when built; `strategy.check_configs`
  checks what the core can interpret (implemented rewrites, recipe combinations with a mechanism).
- Device facts come from the device: `lower.num_sms()` and `lower.device_limits()` read the driver through
  `tlx.hw.target` (the B200 table without a visible GPU). On B200 they equal the earlier constants, so A/A
  holds.
- Knowledge moved into Configs this iteration: the SLAB and pair-SLAB recipes and their role resources
  (registers 40 and 48, transform warps), row realizations.
- **CompositionRecipe** now describes how capabilities participate, with fields that have alternatives:
  `mode` (STREAM or SLAB), `residency` (STREAMED or RESIDENT intermediate), `ctas` (1 or 2), the ordered
  mainloop pairs, and role resources. The binding and traversals follow from `mode` and the Program's axes
  and are derived by the core. Implemented combinations: STREAM + STREAMED (default), STREAM + RESIDENT,
  SLAB + RESIDENT on 1 or 2 CTAs. Rejected by name with the missing mechanism: SLAB + STREAMED (every
  consumer tile reads every Z step, so all consumer accumulators would have to be live in TMEM or Z
  recomputed per tile); STREAM on 2 CTAs (the hidden tile would be split across the pair's A halves every
  step). Removed fields: the single-valued traversal, binding, A-source, storage and piece-placement enums.
- Explicit strategies: a recipe names a STREAM or SLAB edge whose mode and CTA count it matches; the
  references take no recipe except the pair reference, which hand-wires the pair recipe's structure; a
  recipe's mainloop pairs bound explicit strategies too.

## 9. Walkthroughs

Two workloads, each built from an explicit Strategy and lowered on CPU against this revision. Excerpts are
labeled: **source** excerpts are abridged from the named function; **generated** excerpts are abridged from
`emit.render(plan.lowered)` for the plan shown (barrier and buffer setup elided). Reproduce either with:

```python
prog = rewrite.canonicalize(semantic.trace(fn, inputs))   # CPU tensors are enough
plan = api.build(prog, strategy)                           # the Strategy shown below
print(plan.describe()); print(emit.render(plan.lowered))
```

### GEMM + SiLU + GEMM: STREAM with an H split

`y = silu(x @ w1ᵀ) @ w2ᵀ` at 256x256 -> 512 -> 512. This is an **explicitly constructed candidate**, chosen to
show the mechanism: no benchmark workload selects a streamed plan (section 12).

Computation (generated, `api.program_text`): the hidden axis `a2` is GEMM1's n axis and GEMM2's reduction
axis, which is what makes `acc0 -> acc1` a chain edge.

```
acc0[a0, a2] float32 = Contract(out='acc0', lhs='x', rhs='w1', reduce_axes=('a1',))
v2[a0, a2] bfloat16 = Map(out='v2', fn='cast', args=('acc0',), dtype=torch.bfloat16)
v3[a0, a2] bfloat16 = Map(out='v3', fn='silu', args=('v2',), dtype=None)
acc1[a0, a3] float32 = Contract(out='acc1', lhs='v3', rhs='w2', reduce_axes=('a2',))
v5[a0, a3] bfloat16 = Map(out='v5', fn='cast', args=('acc1',), dtype=torch.bfloat16)
```

Strategy (the choices Strategy makes; everything else is derived by the core):

```python
Strategy({"acc0": GemmConfig(128, 128, 64, stages=2, mainloop="tlx_ops_collab"),
          "acc1": GemmConfig(128, 128, 0, stages=2, n_per_program=2, mainloop="tlx_ops_collab", h_splits=4)},
         modes={("acc0", "acc1"): ChainMode.STREAM},
         recipes={("acc0", "acc1"): "stream_contraction_chain"})
```

- **Strategy chooses**: STREAM for the edge, the recipe (streamed intermediate, 1 CTA, both mainloops on
  tlx.ops' roles), the tiles (BM = BH = BN = 128, BK = 64), ring depths, two N pieces per program
  (`NT = 2`), and `h_splits=4`: a `Partition` of `a2` into 4 parts, one per program
  (`H_LOCAL = 512 / 128 / 4 = 1`).
- **Kernel boundaries**: two launches. `torchtlx_next_k0` (grid 16 = 2 m tiles x 2 n groups x 4 H parts)
  runs GEMM1 -> SiLU -> GEMM2 on chip and writes an fp32 partial of `acc1` per H part;
  `torchtlx_next_k0_combine` (grid 4x4) sums them and casts. The intermediate `v3` never reaches HBM.
- **Reused**: tlx.ops' `_process_tile_producer_inner` (`load1`) and `_process_tile_mma_inner` (`mma1`, and
  `mma2` with `A_BUFFERS` / `N_PIECES`). **Core**: instances, binding, the A source replacement, the
  transform and epilogue roles, the derived links ([`compose`](compose.py)), and the `Partial` contract.

Producer MMA: tlx.ops' MMA role fills the TMEM accumulator for one hidden tile (generated, role `mma1`).

```python
cur, wph = _get_bufidx_phase(hl, 1)
smem_cnt = _process_tile_mma_inner(0, K_TILES, 2, 1, 1, buffers_A, buffers_B, tmem_buffers, A_smem_full,
    B_smem_full, A_smem_empty, tmem_full, cur, tmem_empty, wph, smem_cnt, 1, A_ROW_MAJOR=True, B_ROW_MAJOR=False)
```

Transform: TMEM -> cast -> SiLU -> the streamed A slot of GEMM2 (generated, role `xform`; source
`_transform_body` in [`lower.py`](lower.py)).

```python
tlx.barrier_wait(tmem_full[tmem_b], tmem_p)
acc = tlx.local_load(tmem_buffers[tmem_b])
tlx.barrier_arrive(tmem_empty[tmem_b], 1)
t_v2 = acc.to(tl.bfloat16)
t_v3 = ((((t_v2).to(tl.float32)) * tl.sigmoid((t_v2).to(tl.float32)))).to(tl.bfloat16)
tlx.barrier_wait(hid_empty[hid_b], hid_p ^ 1)
tlx.local_store(hid_smem[hid_b], t_v3)
tlx.fence_async_shared()
tlx.barrier_arrive(hid_full[hid_b], 1)
```

The streamed A channel: the consumer's A comes from that channel instead of TMA (source,
[`stream_compose`](lower.py); the contract is checked in [`replace_operand_source`](compose.py)).

```python
hid = Buffer("hid_smem", (cfg1.block_m, width if resident else cfg1.block_n), ..., Space.SMEM, s.hidden_depth)
hids = Channel("hid", (hid, ), "", "")
replace_operand_source(g2, "a", hids, resident_k=width if resident else None, view=view)
```

Consumer MMA: the same tlx.ops role, reading A from `hid_smem` and releasing it on `hid_empty` (generated,
role `mma2`; source [`_tlx_ops_mma`](compose.py) adds `A_BUFFERS`).

```python
_process_tile_mma_inner(0, H_LOCAL, 2, 1, 1, hid_smem, b2_smem, acc2_tmem, hid_full, ring2_full, ring2_empty,
    acc2_full, 0, acc2_empty, 0, 0, 1, A_ROW_MAJOR=True, B_ROW_MAJOR=False, A_BUFFERS=1,
    A_empty_bars=hid_empty, N_PIECES=NT)
```

Partials and their combine (generated; the store and the fixed-order sum come from `Partial.store` and
`Partial.combined` in [`partition.py`](partition.py), the combine kernel from `_split_combine` in
[`lower.py`](lower.py)).

```python
# torchtlx_next_k0, epilogue role: this program's H part of acc1
acc = tlx.local_load(acc2_tmem[j])
tl.store(acc_ws + (split * 256 + rows[:, None]) * 512 + cols[None, :], acc)
# torchtlx_next_k0_combine
for q in tl.static_range(4):
    acc += tl.load(acc_ws + (q * 256 + rows[:, None]) * 512 + cols[None, :])
t_v5 = acc.to(tl.bfloat16)
```

`describe()` reports the partition as `partition a2=512 into 4 parts ...; partials acc1 [4, 256, 512] fp32 sum;
combined in torchtlx_next_k0_combine (fixed order, accumulation_order), then cast`.

### Batched GEMM -> batched GEMM: pair-SLAB

`Z = Eᵀ @ G`, `Y = E @ Z` with `E` [512, 768, 256] and `G` [512, 768, 96] (the benchmark's
`transpose_bmm_bmm`): `Z` [512, 256, 96] is returned and is also the second BMM's B operand.

Computation (generated, `api.program_text`): `v2` is both a program output and `acc1`'s rhs; `acc0`'s m axis
`a3` is `acc1`'s reduction axis.

```
outputs: ['v2', 'v3']
acc0[a0, a3, a2] float32 = Contract(out='acc0', lhs='e', rhs='g', reduce_axes=('a1',))
v2[a0, a3, a2] bfloat16 = Map(out='v2', fn='cast', args=('acc0',), dtype=torch.bfloat16)
acc1[a0, a1, a2] float32 = Contract(out='acc1', lhs='e', rhs='v2', reduce_axes=('a3',))
v3[a0, a1, a2] bfloat16 = Map(out='v3', fn='cast', args=('acc1',), dtype=torch.bfloat16)
```

Strategy: the plan the search selected in the benchmark run of section 12 (that run predates the
consolidation pass; A/A showed identical rendered pair-SLAB kernels across it, and this revision's
`describe()` for the same strategy matches the run's `plan.txt` line for line):

```python
cfg = GemmConfig(128, 128, 64, stages=4, mainloop="own", num_ctas=2, group_m=0)
Strategy({"acc0": cfg, "acc1": cfg}, modes={("acc0", "acc1"): ChainMode.SLAB},
         recipes={("acc0", "acc1"): "slab_pair_resident_chain"})
```

- **Strategy chooses**: SLAB for the edge, the CTA-pair recipe (resident intermediate, `ctas=2`, the core's
  own mainloops), the k steps (`BZ = 64` for Z, `KCH = 64` for Y) and the ring depth 4. The tile shape
  follows from the shapes: m1 = 256 split over the pair (128 rows per CTA), n1 = 96 padded to 128.
- **Kernel boundaries**: one launch, grid 148 = 74 clusters of 2 CTAs, persistent over the 512 batch items.
  Z is written once, from SMEM; it is never re-read from HBM.
- **Reused**: the same composition mechanisms as single-CTA SLAB (`instantiate_gemm` with `ctas=2` and an
  outer item loop, `replace_operand_source` with a resident view, `compose`) and the core's single
  producer/MMA implementation; tlx.ops' MMA role composes single CTAs only, so it is not used here.
  **Pair-specific**: the DSMEM exchange ([`_pair_exchange`](lower.py)).

Z becomes the second GEMM's resident B: one cluster-scope slot published on the leader, read one k chunk at a
time (source, [`pair_slab_compose`](lower.py)).

```python
dzy = Buffer("dzy", (d, kh), _DT[zdt], Space.SMEM, 1)
dz = Channel("dz", (dzy, ), "", "", full_arrivals=2, scope="cluster", publish_to_leader=True)
replace_operand_source(g2, "b", dz, resident_k=d,
                       view=lambda slot, k: f"tlx.local_slice(dzy[{slot}], [{k} * {kch}, 0], [{kch}, {kh}])")
```

DSMEM exchange: GEMM1 leaves each CTA 128 rows x all 128 columns of Z; GEMM2 needs all 256 rows x its 64-column
half. Each CTA keeps one quarter, sends the other to its peer, publishes the slot, and stores both quarters of
Z as the returned output (generated, role `epilogue`).

```python
z_lo = tlx.local_load(tlx.local_slice(acc_z[accz_b], [0, 0], [128, 64]))
z_hi = tlx.local_load(tlx.local_slice(acc_z[accz_b], [0, 64], [128, 64]))
...                                                   # own / peer = z_lo / z_hi by rank
own_dst = tlx.local_slice(dzy[dz_b], [rank * 128, 0], [128, 64])
tlx.local_store(stage[0], peer.to(tl.bfloat16))
tlx.fence_async_shared()
tlx.barrier_expect_bytes(dz_peer[0], 16384)
tlx.async_remote_shmem_copy(dst=own_dst, src=stage[0], remote_cta_rank=1 - rank, barrier=dz_peer[0])
tlx.local_store(own_dst, own.to(tl.bfloat16))
tlx.fence_async_shared()
tlx.barrier_wait(dz_peer[0], it & 1)
tlx.fence_async_shared()
tlx.barrier_arrive(dz_full[dz_b], 1, remote_cta_rank=0)
tlx.async_descriptor_store(z_out_desc, own_dst, [s, rank * 128, rank * 64], eviction_policy="evict_first")
tlx.async_descriptor_store(z_out_desc, stage[0], [s, rank * 128, (1 - rank) * 64], eviction_policy="evict_first")
```

Resident-B access: the leader issues GEMM2 as cta_group::2 MMAs over the resident slot, then releases it after
the item's last tile (generated, role `mmay`).

```python
tlx.barrier_wait(dz_full[dz_b], dz_p)
for t in range(NYT):
    ...
    for j in tl.static_range(4):
        tlx.async_dot(ring_y[y_b], tlx.local_slice(dzy[dz_b], [j * 64, 0], [64, 64]), acc_y[accy_b],
                      use_acc=j > 0, mBarriers=[y_empty[y_b]], two_ctas=True, out_dtype=tl.float32)
    tlx.tcgen05_commit(accy_full[accy_b], two_ctas=True)
tlx.tcgen05_commit(dz_empty[dz_b], two_ctas=True)
```

The host wrapper returns both outputs (generated): `return (v2, v3, )`.

## 10. Partial-result realization

Split-K and the STREAM H split share one partial-result realization (`partition.py`, **verified** in code
and by test). This is shared realization infrastructure, not a general computation-decomposition framework:
the decisions stay family-specific (below).

- `Partial`: the value a combine reconstructs, its workspace, the part count, the block extents per part
  (`[m, n]` or `[m]`), the partial dtype and combine op (implemented: fp32, fixed-order sum; others are
  rejected, not assumed), a post-combine scale (a mean over the partitioned axis), and its numerics class.
  `store` writes a part's block, `combined` loads and combines every part's block; both families use them.
- `Partition`: the partitioned axis and extent, the parts, the partials, how parts map onto programs, the
  kernel that combines them and the ops it runs afterwards. It is recorded on the producing `Launch` and
  shown by `describe()`.
- Split-K: the contraction's k is partitioned (`_compute_k_tile_range`); the partial accumulator is combined
  by the row kernel that follows, before the whole epilogue (bias, the rounding point, LayerNorm). H split:
  the bound axis is partitioned (`pid % H_SPLITS`); GEMM2's accumulator and the row sums over the bound axis
  are partials; a combine kernel runs the row statistics and GEMM2's epilogue.
- Numerical obligation: the parts are sums over disjoint slices of the reduced axis; summing them in a fixed
  order changes only the fp32 accumulation order (`ACCUMULATION_ORDER`), and values round once after the
  combine. For the H split's row sums this treats a `Reduce`'s fp32 accumulation order as unspecified, like
  a contraction's (an assumption, stated here).
- One contract for every realization: `Partial.reference_combine` states it in torch (fp32 blocks, fixed sum,
  post-combine scale). The generated row kernel, the generated H-split combine kernel and the Inductor unit
  all realize it (the Inductor unit calls it; the generated kernels emit the same sum and scale, tested); a
  value whose dtype or extents differ from the partial's is rejected (`check_value`).
- Consistency (`Partition.check`, run for every partition a full plan lowers): the producer allocates each
  workspace with the partial's numel and dtype; the combine kernel receives exactly the producer's partials
  (same identity, layout, dtype, extents, combine and scale) and declares the traffic of each pass. Several
  passes are legitimate (a chunked multi-sweep row kernel reads them once per sweep that needs them; the
  record counts the actual passes; an Inductor unit records one pass, the least it can read).
- Combine realization: generated row kernel or combine kernel, or Inductor (`RowConfig("inductor")`), with
  TorchTLX Next keeping the partition decision. **Verified**: split-K + LayerNorm with the combine and
  LayerNorm realized by Inductor matches eager and the generated plan.
- Specific to each family (not generalized): where it is offered (split-K among standalone tlx.ops GEMM
  options while SMs would idle, per `DecompositionPolicy`; H split among STREAM options); how parts map onto
  programs (`_compute_k_tile_range` tile ids; `pid % H_SPLITS`); where the combine runs (split-K: in the row
  unit that realizes the partials, which runs the whole deferred epilogue; H split: a dedicated combine
  kernel that runs the row statistics and GEMM2's epilogue); which values are partials (one accumulator;
  GEMM2's accumulator plus the row sums over the bound axis).
- Fix found by the consistency check: in single-unit validation, a split-K partition whose downstream also
  depends on another (not lowered) unit was recorded with the GEMM itself as its combine kernel; a partition
  is now linked to the row kernel that actually realizes its partials, and a full plan without one is an
  error.
- Refactor evidence: lowering the split-K and H-split spaces through `Partial` renders byte-identically to the
  revision before; a separate cost fix makes the H-split combine declare its workspace reads, as split-K did
  (it re-ranks candidates in four of seven searched programs).

## 11. Configs-only experiments

No compiler change between the compared configurations; each is `dataclasses.replace(DEFAULT, ...)`.

- **Resident hidden** (`STREAM_RESIDENT_HIDDEN`): the same STREAM edge, but GEMM2's A is the program's whole
  hidden row block, written slice by slice and read through per-step views, instead of a ring of hidden
  tiles. The roles are the same; the hidden channel turns over once per program; its buffer is
  `[BM, H_LOCAL * BH]`. **Verified**: bitwise equal to the streamed plan on six options (same products, same
  order). Performance in section 12.
- **SLAB on tlx.ops' MMA** (`SLAB_RESIDENT_TLX_OPS`): GEMM2's MMA role becomes tlx.ops' with `B_VIEW`.
  **Verified** bitwise equal; 0.6-2.4% slower than the re-emitted MMA on the benchmark shape, so not default.
- **Inductor row units** (`row_realizations=("generated", "inductor")`): the search measures both
  realizations of every row unit.
- Earlier: tile and hidden-depth spaces, a recipe restricted to tlx.ops mainloops with other role resources.

## Numerics and validation

- Each rewrite declares a `Numerics` class (what it changes: `EXACT`, `ACCUMULATION_ORDER`,
  `FP32_REASSOCIATION`, `ROUNDING_POINT_MOVED`) and a `Guarantee` (how far its accuracy holds beyond the
  checked inputs: `CONTRACT`, `BOUNDED` by a distribution-independent bound, `SAMPLED`). `commute_row_scale`
  and `uncenter_second_moment` are `SAMPLED` and offered only with `allow_sampled_rewrites=True`; no rewrite is
  `BOUNDED`. Measured families for both (seeds, near-constant and zero-variance rows, scaled inputs, outliers)
  are in the tests; numerical stability (Welford) is not an input-independent bound.
- The oracle is the original ATen graph run eagerly; the Program interpreter must agree with it. Every
  candidate the search measures, and the plan it returns, is checked per output: structure (count, shapes,
  dtypes, non-finite placement), global and per-row error against the output's own tolerance. Plans built
  from an explicit strategy (`api.build`, or `compile_graph(..., strategy=...)` / `autotune=False`) are not
  validated at runtime, and `ExecutionPlan.oracle` says so. Passing on the example inputs is evidence, not
  proof.
- Partials (section 10) are `ACCUMULATION_ORDER`.
- External units (Inductor row realizations): the unit computes the Program's ops through `semantic.run_ops`
  and the partial contract through `Partial.reference_combine`; Inductor may reorder fp32 reductions
  (`ACCUMULATION_ORDER`-class differences), so a searched plan is checked like any other and an explicit one is
  not. Compiled units are cached in process by their complete semantic identity (`inductor.unit_key`: ops and
  operands, value axes, extents and dtypes, input views and their storage, leaf and output layouts, partial
  contracts without kernel-local names; the torch version and device capability as context); Inductor
  owns runtime guards and specialization. `api.dump` writes generated TLX to `kernels.py` and external units
  to `external_units.txt` (ops, leaves and layouts, partial contracts, outputs, the cache-key digest and the
  FX graph Inductor compiles); Inductor's own generated code is not dumped (`TORCH_LOGS=output_code` prints
  it).
- Launcher guards: sm_100, one device, the traced shapes and dtypes, TMA alignment. Workspaces are allocated
  per call on the caller's stream.
- Search: candidates ranked by a first-order cost model, then measured (CUDA graphs) by coordinate search; PDL
  is one plan-wide switch, timed both ways; kernels are shared across candidates by source. Compile time is
  recorded per phase (`ExecutionPlan.stats`).

## 12. Evidence

### A/A of behavior-preserving refactors (**verified**)

Corpora (CPU, lowering and rendering): 40478 STREAM and standalone `own` kernels over the strategy's own
spaces; 12681 unit records (every option of every SLAB, pair-SLAB, standalone, split-K and row unit of ten
programs, rendered with the other units at their first lowerable option); 82 search records (variants, unit
options, ordered candidates with estimates, legality text, best four plans).

| Step | STREAM corpus | units | search |
|---|---|---|---|
| computation view (alignments, views, decompositions) | identical | identical | identical |
| generalized pieces, outer domains, resident sources | identical | identical | identical |
| derived SLAB as default | identical | 378 SLAB records change (derived), all else identical | identical |
| recipes with residency and CTA count | identical | identical | identical |
| partition mechanism | identical | identical | identical |
| H-split combine read accounting (a cost fix) | identical | identical | 14 records differ (ranking) |
| device facts from the driver | identical | identical | identical |
| derived pair SLAB as default | identical | 66 pair records change (derived) | 3 plan renderings change |
| references moved to `reference.py` | identical (reference renders its 40478 too) | identical | identical |

MXFP8 contractions, row clusters and search refinement: 1171 BF16 unit renders (every option of four programs:
linear + bias, two linears + addcmul, linear + RMSNorm, bmm -> bmm) hash identically before and after with
`row_cluster_max_ctas=1`; the cluster options are new options, and refinement changes which option is
measured, not any render.
| consolidation: Partial contract, Configs-governed rows, `RowDefaults`, partition checks | identical | identical | identical |

Derived against hand-wired (**verified**):
- SLAB: 378 options with the same roles, channels, constexprs and legality; source differs in one barrier per
  row group that the reference allocates and never uses, one A buffer with a slot per row group instead of
  one buffer per group, a `static_range` over pieces with one commit, and slot variables. GPU outputs
  bitwise equal over sampled options of three shapes (1, 2 and 4 row groups). Paired timing at
  512x768x256x96, top four options: reference/derived 1.005, 0.985, 0.990, 1.004.
- Pair SLAB: 95 options with the same structure; source differs in descriptor names, channel order, slot
  indices computed from the item index instead of running counters, and the accumulator acquired before the
  k loop. GPU outputs bitwise equal on three shapes. Paired timing, top four options: 1.013, 1.042, 1.040,
  1.042 (derived faster; cause not isolated).
- The diff of the derived SLAB against the reference caught one bug before any GPU run (a missing transposed
  view of the pieced A).

Correctness fixes found on the way (**verified**): SLAB with m1 = 384 was legal but failed TLX compilation (the
resident Z buffer must have power-of-two extents), now rejected in both implementations; a resident view over
a single step must read the whole slot (a slice must narrow its buffer), which also affected the SLAB
reference when m1 equals the k chunk.

### Tests

`py_torchtlx_next_test` on B200: 114 pass, 0 fail. New this iteration:
axis identity and views (CPU and GPU), front-end decompositions (CPU and GPU), derived SLAB and pair SLAB
bitwise against the references, resident hidden bitwise against streamed, SLAB on tlx.ops' MMA bitwise
against the re-emitted MMA, the shared partition mechanism, Inductor row units (CPU and GPU), the
two-producer composition, negative tests for recipes (mode, CTA count, residency), SLAB outputs other than Z rejected,
pieced buffers, resident extents and partial combines; and from the consolidation pass: one partial contract
across the generated and Inductor realizations (scale, dtype, extents), producer/consumer agreement of
partitions (including multi-pass chunked rows), Configs-governed row realizations (no fallback outside the
Configs), Configs-held row defaults, a reduction under two axis identities rejected, and the external-unit dump
and cache identity; and from review: a public STREAM row reduction stored, TMA descriptors for outputs with
size-1 dims.

### Performance (B200, stock Inductor)

`python/test/torchtlx_benchmark/bench_torchtlx_next.py`: one ATen definition per workload through eager (the
oracle), Inductor (default, max-autotune, max-autotune with torchTLX `allow`) and TorchTLX Next; CUDA-graph
paired medians of 7 rounds; compile time separate; all arms pass `check_outputs` against eager. One B200,
default Configs, `SAMPLED` rewrites not allowed. The GPU was shared with another user's jobs during the run;
stock Inductor's time for the same workload varied by up to 11% between runs (0.1128 vs 0.1259 ms), so
differences below a few percent are not significant.

| Workload (shape) | Inductor | +max-autotune | +torchTLX | TorchTLX Next | vs Inductor | plan | Next compile s |
|---|---|---|---|---|---|---|---|
| transpose_bmm_bmm (512x768x256x96) | 0.1257 | 0.1251 | 0.1261 | 0.0968 | 1.30x | one derived pair-SLAB kernel | 38 |
| two_linear_addcmul (1024x8192x1024) | 0.0547 | 0.0547 | 0.0547 | 0.0463 | 1.18x | materialize | 113 |
| swiglu_down (8192x2048 -> 5632 -> 2048) | 0.6210 | 0.6209 | 0.6227 | 0.6180 | 1.00x | materialize | 161 |
| gemm_silu_gemm (8192x1024 -> 4096 -> 256) | 0.1128 | 0.1157 | 0.1152 | 0.1161 | 0.97x | materialize | 140 |
| linear_layernorm_linear_layernorm (2048x8192 -> 1024 -> 8192) | 0.0944 | 0.0948 | 0.0954 | 0.1004 | 0.94x | materialize + row kernels | 137 |
| linear_linear (2048x8192 -> 1024 -> 8192) | 0.0746 | 0.0744 | 0.0749 | 0.0790 | 0.94x | materialize | 108 |
| linear_rmsnorm_linear (8192x1024 -> 2048 -> 256) | 0.0545 | 0.0546 | 0.0544 | 0.0600 | 0.91x | materialize + row kernel | 89 |
| linear_layernorm (32768x1024 -> 256) | 0.0243 | 0.0242 | 0.0245 | 0.0316 | 0.77x | one kernel, LayerNorm in the epilogue | 86 |

Attribution (**verified** unless marked):
- Architecture refactoring: SLAB moved onto the shared mechanisms at parity (single CTA) and +1-4% (pair,
  paired A/B against the reference); transpose_bmm_bmm went from 0.0991 to 0.0968 ms against the previous
  revision's run (cross-run, within noise of the other workloads).
- Search decisions: the H-split cost fix changes candidate ranking; no benchmark workload chose a streamed plan
  before or after it.
- Numerical policy: linear_layernorm keeps the as-traced two-sweep variance (the one-sweep variant is
  `SAMPLED`); the opt-in run of the previous revision chose it at 0.0443 vs 0.0561 ms on the A/B inputs.
- GEMM kernels: in linear_linear and the norm chains, TorchTLX Next's GEMMs ran slower than Inductor's cuBLAS
  GEMMs in a profile (32.7 and 29.7 us against 30.0 and 25.5 us; per-kernel durations, **interpretation**).
  This is not attributed to the tlx.ops components: in a preliminary paired measurement, standalone tlx.ops
  autotuned over its full space was within 3% of cuBLAS, or faster, on the linear_linear and linear_layernorm
  GEMMs.

Results are mixed. Attribution to component quality, realization, search and execution expressiveness is a
separate follow-up. Search defaults, tlx.ops routing and execution mechanisms stay unchanged until that review.

Inductor realizing the row units (same plan, every row unit `RowConfig("inductor")`, paired in the same run):

| Workload | generated rows | Inductor rows | first-call compile of the Inductor units |
|---|---|---|---|
| linear_layernorm_linear_layernorm | 0.1004 | 0.0974 (+3.1%) | 6.5 s |
| linear_rmsnorm_linear | 0.0600 | 0.0605 (-0.8%) | 4.8 s |
| swiglu_down | 0.6180 | 0.6161 (+0.3%) | 5.4 s |

Interpretation: Inductor's fused row kernels match or beat the generated ones where rows are wide (8192) and
add seconds of compile time per unit; the generated kernels stay the default, and the joint search can take
either (`--configs rows-inductor`: LayerNorm chain 0.0987, RMSNorm chain 0.0606 ms).

Where does STREAM win (best measured of the six top-ranked candidates per mode, both
STREAM recipes, GEMM+SiLU+GEMM)? Nowhere among the shapes tried: materialize/stream = 0.857
(8192x1024 -> 4096 -> 256), 0.972 (16384x512 -> 4096 -> 128), 0.890 (8192x256 -> 8192 -> 256), 0.578
(32768x512 -> 1024 -> 128), 0.399 (4096x2048 -> 2048 -> 512), 0.668 (2048x4096 -> 1024 -> 128). Removing the
intermediate's HBM round trip does not pay for the single-CTA GEMM1, the per-n-group recompute and the
coupled mainloops at these shapes (**interpretation**). The resident hidden recipe is slower still
(best of 25 measured: 0.1996 ms against 0.1359 ms streamed and 0.1098 ms materialized at
8192x1024 -> 4096 -> 256): GEMM2 waits for the whole hidden block instead of overlapping with GEMM1 tile by
tile. SLAB on tlx.ops' MMA (`--configs slab-tlx-ops`): 0.0957 ms, the same as the default plan.

### Code size

Code lines (no blanks or comments), against the revision before this iteration:

| Category | Before | After | Change |
|---|---|---|---|
| Core compiler (`semantic`, `rewrite`, `tiling`, `partition`, `storage`, `schedule`, `compose`, `lower`, `strategy`, `inductor`, `emit`, `api`) | 3632 | 4584 | +952 |
| Reference implementations (`reference.py`; before: inside `lower.py`) | 509 | 524 | +15 (the m1 fix) |
| Configs schemas (`configs.py`) | 237 | 248 | +11 |
| Default knowledge (`default_configs.py`) | 99 | 126 | +27 |
| tlx.ops component (`_sm100_core.py`, `B_VIEW`) | - | - | +89/-70 lines (mostly the plain path re-indented under `else`) |
| Tests (`test_torchtlx_next.py`) | 1151 | 1563 | +412 |
| Benchmark (`bench_torchtlx_next.py`) | 288 | 341 | +53 |

Significant core additions and what they replace:
- `semantic`: alignments and re-indexing (`_unify`, `_reindex`, 74 lines), the op runner shared by the
  interpreter and the Inductor realization (`run_ops`, 31), `var_mean` and the decomposition table (15).
- `compose`: resident sources, pieces along m, outer domains and CTA pairs in `replace_operand_source`,
  `_own_mma`, `_tlx_ops_mma`, `_producer_body` (191 lines together, up from 117).
- `lower`: `slab_compose` (98) and `pair_slab_compose` + `_pair_exchange` (136) replace the hand-wired
  `slab_chain` and `pair_slab_chain` (158 and 245 lines, now in `reference.py`); `_inductor_rows` (19).
- `partition` (106): the shared partial-result contract (store, combine, reference combine, value and
  producer/consumer checks); it replaced inline workspace code in split-K and the H-split combine.
- `inductor` (91): the external row realization, its semantic cache identity and its reproducible dump.
Temporary duplication: `reference.py` (524 lines) exists only for A/A; the intended final architecture is the
core without it (4584 lines against 4141 for the previous core plus its hand-wired kernels).

## 13. Limitations

Verified:
- **SwiGLU** (multi-producer STREAM): the role topology is demonstrated; the fused compiler realization is not
  implemented. The topology composes: a test builds gate and up as two GEMM
  instances with their own x rings, a transform role reading both accumulators per hidden tile, and the down
  projection reading the hidden channel, and `compose` derives and checks all eight links. What is missing is
  policy and search: a stream partition over a producer set (`stream_partition` takes one producer), a
  three-contraction unit in `lower` and `units`, and two producers per consumer in `mode_assignments`. One
  shared x ring for both producers is not representable: a channel has exactly one reader; it would need
  pieces whose B tiles come from different tensors (one MMA role issuing both GEMMs per A slot). SwiGLU runs
  through MATERIALIZE with a row kernel.
- **Structural validation** checks channel endpoints, domains, depths, pieced buffers, operand-source
  contracts, recipe consistency and budgets. It does not establish deadlock freedom, arrival counts of
  imported tlx.ops roles or async completion order; the GPU tests are evidence, not proof.
- **Storage accounting** misses about 5 KB of compiler scratch for one STREAM configuration; the search drops
  it as a failed candidate.
- **Remainder tiles** are unsupported in most modes; general views and slices are rejected.
- **Row epilogues** run on one CTA or, on tlx.ops' collaborative roles, on a cluster of up to 8 single-CTA
  MMAs along n (tiles walked n-inner, rank 0 stores row vectors); not on CTA pairs.
- **MXFP8**: one recipe (E4M3, E8M0 per 32, blocked); no ragged N; no quantized outputs (a quantize epilogue
  needs a frontend op and scale stores); tlx.ops' resident-B and fused-N-tile MXFP8 configurations are not
  bound. On the shapes studied (B200), Next's candidate selection accounted for most of the tall, narrow gap
  to `mm_mxfp`'s autotuned kernel (about 5% on 294912x384x512): on tlx.ops' winning mainloop config, Next is
  within 1% of `mm_mxfp`, and the resident-B and fused-N-tile schedules recovered at most 1-2%.
- **Scope**: TorchTLX Next takes ATen graphs directly (`api.compile_graph`). Full PT2 integration (section 3)
  and fused SwiGLU generation are follow-ups.
- `SAMPLED` rewrites stay opt-in; a one-pass variance that is not `SAMPLED` is not implemented, and Welford's
  stability would not by itself make it `BOUNDED`.

Hypotheses:
- A CTA-pair STREAM, needed to match 2-CTA cuBLAS GEMM1 in the RMSNorm chain, needs the hidden tile split
  across the pair's A halves every step, plus a pair transform role.
- Removing the references after one review cycle would leave the core at its current size and remove
  `reference.py` (section 12, code size).

## 14. Hopper (sm_90): register accumulators

`wgmma` accumulates in the warps' registers, so no other role can read the accumulator. The MMA role and its
epilogue are one task. The accumulator is `Space.REG`: it is a buffer of the plan, not a channel. The semantic
program, rewrites, regions, partitions, rings, the tile emitter and the search are the ones sm_100 uses;
`registers.py` lowers them.

| Mechanism | How | Effect |
| --- | --- | --- |
| 64-row wgmma roles | m pieces that share one ring slot (`Channel.pieces`) | one B tile per 128 rows |
| Several stored outputs | the epilogue stores every sink, by TMA ring or by pointer | no re-read of the product |
| Prefetched inputs | a TMA role streams the epilogue's [m, n] inputs | residuals and saved activations |
| `map_a` | the MMA role maps one or two HBM values to A's tile in SMEM before the wgmma | no kernel, write or re-read for a derived operand |
| `operand_sum` | a split-K role sums the A tile it multiplies | weight and bias gradients from one read |
| Contraction groups | tiles of siblings interleave | the shared operand comes from HBM once |
| `Contract.terms` | several products add into one accumulator | sums of gradients without an [m, n] round trip |
| Row epilogue + column sums | row reductions in the tile, column sums per program, one combine | normalization in one pass |
| `programs_per_sm` | small tiles, several CTAs per SM | more epilogue warps for costly maps |
| Mainloops | tlx.ops' `_run_producer`/`_consume_tile` for one plain product, else the composed loop | equal times |

Two rewrites serve it. `sum_contractions` merges the products of a sum; it moves a rounding point, so it is
`BOUNDED`. `rematerialize` recomputes an [m, n] value from HBM inputs and row vectors; it is exact.

Register budget: `ptxas` checks a wgmma against the launch's average register count, not the task's own
(error C7602). `role_regs` applies that rule, so 256 columns on two wgmma roles leave no room for a prefetch
role, and two programs per SM cannot use 256 columns.

Rejected by name: STREAM and SLAB (they compose TMEM accumulators), CTA pairs, more than one producer, batched
and scaled contractions, tiles other than 64 or 128 rows, n that is not a multiple of BLOCK_N, operand sums
without split K, column sums of a group or of a tile narrower than the row, a sum of products that is split,
grouped or mapped, and a tile over its register share. Ragged m and k are supported.

Not implemented: programs that keep a whole weight in SMEM. A kernel that fuses several projections needs all
of their weights resident; two 256x256 or one 256x512 bf16 weight already exceed 227 KB.

Measured on one H100 against stock Inductor (**verified**; paired medians, eager oracle, bf16, about 2e5 rows,
D = 256): two-layer GELU MLP with residual 1.52-1.53x, its backward 1.40x, three input gradients plus
LayerNorm backward plus three weight gradients 1.77-1.82x, one weight and bias gradient 1.56-1.87x, LayerNorm
plus three projections 1.24-1.28x, SwiGLU MLP 1.40x. The kernels are bound by HBM, so the gain is the number of
[m, n] passes a plan removes; costly maps (erf, exp) bind next, on the 4 or 8 warps that also issue the MMAs.

## 15. gfx950: roles are programs, exchanges are ops

The same Program and search on AMD CDNA4 (MI350X), plus one new op kind: a collective. The numbers are from
one node of eight GPUs; the timer is described at the end of the section.

### 15.1 What carries over and what does not

| sm_100 mechanism | gfx950 |
|---|---|
| Warp-specialized roles, channels in SMEM | None: a workgroup runs one instruction stream. Concurrency inside a tile is asynchronous direct-to-LDS loads (tlx.ops' `matmul_tile`); concurrency between tasks is *programs* of one launch |
| STREAM / SLAB chains, CTA pairs, PDL | Absent. Every value between two contractions goes through HBM |
| Tile epilogue, row epilogue, split-K `Partial`, row and column kernels | Same mechanisms, on register accumulators |
| Contraction realizations | `gfx950_lds` (256 x 256 LDS tile), `gfx950_reg` (register tile), `extern_tlx`, `extern_aten` (hipBLASLt): whole-kernel GEMMs are ordinary candidates, and win where nothing fuses |

Because most boundaries are in HBM, a Program is cut into **islands** of at most one contraction (`comm.islands`). Each is
an ordinary Program: it gets its own rewrite and strategy, and equal islands (after renaming by position) are tuned
once. Search time follows the number of *distinct* islands, not the depth of the model.

The exception is a **row block** (`row_block.py`), the target's own way to keep an intermediate on chip. When rows are
short and right operands are small, the row axis cuts the whole Program: one program loads a block of rows, normalizes,
projects, activates, projects back and stores. A left tile stays in LDS, once for every contraction that reads it (Q, K
and V share one); right operands stream from L2. Nothing between the operations touches HBM. On 1.15M rows of 256
columns (**verified**, Inductor -> row block): up projection + GELU + down projection + residual 2.8 -> 2.1 ms;
LayerNorm + three projections 1.51 -> 1.39 ms. Outputs are stored as soon as they exist: held to the end they spilled
registers (5.0 ms).

Three more choices the target added to the search (**verified**):
- **Operand packing** (`gfx950.lds_packed`): direct-to-LDS loads need contiguous K. A small operand with the wrong
  layout gets a K-contiguous copy before the launch. On a LayerNorm-backward region this admits the LDS tile, which
  then also completes the row sums: 830 -> 605 us.
- **Whole-row register tiles**: 8 waves hold an 8192-column row; norm -> residual -> norm reads HBM once, not three
  times (15 -> 7 us at 32 rows).
- **Proved unary forms** (`rewrite.verified_unary`): a chain of maps of one bf16 value has only 65536 inputs. Its table
  is compared with the target's cheap forms (GELU, GELU', SiLU, sigmoid) on *every* input, against an error limit
  derived from the chain itself (one unit in the last place of input or output, or the fp32 rounding noise of the chain
  as written). The chain is recognized by its values, not by its spelling. `Guarantee.EXHAUSTIVE`.

Fusion benchmark cases (`python/test/torchtlx_benchmark/gfx950_*`), one GPU, wall time in us (**verified**):

| Case | Shape | Inductor | with TLX templates | Next | vs Inductor |
|---|---|---|---|---|---|
| addmm + GELU | 1319440 x 256 x 512 | 1518 | 1300 | 931 | 1.63x |
| addmm + GELU | 4202342 x 256 x 512 | 6303 | 7186 | 3661 | 1.72x |
| addmm + residual | 1319440 x 512 x 256 | 817 | 660 | 654 | 1.25x |
| LayerNorm backward | 1319440 x 256 x 256 | 843 | 842 | 605 | 1.39x |
| GELU backward | 1319440 x 256 x 512 | 1583 | 1542 | 972 | 1.63x |
| GELU + weight gradient | 256 x 1319440 x 512 | 1287 | 1285 | 1048 | 1.23x |
| GEMM + LayerNorm | 2032 x 2560 x 2560 | 51.0 | 51.1 | 42.1 | 1.21x |
| GEMM + RMSNorm | 677 x 8192 x 4096 | 72.2 | 72.2 | 72.4 | 1.00x |
| weight + bias gradient | 256 x 1319440 x 256 | 424 | 437 | 429 | 0.99x |

A production forward region (LayerNorm, three projections, attention, residual, GELU MLP; 1.15M rows, symbolic) goes from
8.59 to 7.54 ms of device time (1.14x; wall 8.62 -> 7.79 ms) without a pattern for it; attention, 3.5 ms, is outside. In
its backward no region won, and the graph is left as it was.

### 15.2 A collective is a reduction or an operand

`Exchange` is the fourth op kind. It needs no new idea in the lowering, because each half of it is something the
compiler already has:
- **reduce-scatter** is a contraction's output summed over parts that other ranks wrote: a `Partial` whose workspace is
  the peers' memory (`RemotePartial`). The combine step can therefore run inside the row kernel that consumes it.
- **all-gather** is a contraction's A operand of which most rows arrive while the kernel runs.
- **all-reduce** is one after the other, so which form to use is a rewrite, not a kernel.

Each exchange picks a realization (`EdgeConfig`), measured on the whole plan:

| Mode | Realization | Wins at |
|---|---|---|
| `separate` | the tlx.ops collective between two kernels | few rows; all-reduce |
| `epilogue` | the next row kernel sums the peers' parts itself | no measured case (see 15.5) |
| `pipelined` | one launch: the lowest program ids move data, the others compute tiles; flags in uncached memory say which tiles are ready | sharded streams from about 2048 rows |

A pipelined exchange has two more choices. `group_m` is how many row tiles share a "data is here" flag: with one, a
GEMM tile starts early and then waits for its last rows. `by_tile` sends a reduce-scatter tile when the GEMM finishes
it, in place of waiting for whole rows of tiles. One pipelined all-gather can feed several GEMMs (separate Q, K, V, gate
and up projections), all in one launch; when the epilogue of one reads another's output (`silu(gate) * up`), it waits for
that tile's own flag.

**Forward progress needs enough compute units**: a role waits only for programs that were dispatched before it, or that
never wait, but each rank also waits for its peers, and a waiting program keeps its compute unit. With 32 programs that
move data a pipelined reduce-scatter hangs on 40 compute units and runs on 64 (**verified**; an MI350X has 256), so
`comm._check_edge` offers it from 64 units and two per such program. A mask that hides units from a process is not seen.

**Counters may wrap**: flags and epochs are int32 and only grow, so waits compare differences. One plan runs on one stream
at a time; `CommRuntime.claim` waits for all work when the stream or the plan changes.

### 15.3 Tensor parallel to sequence parallel, automatically

Tensor-parallel layers end each sublayer with an all-reduce, after which every rank runs the same norm and residual on
the same rows. `owner_computes` (inside a Program) and `next_autofuse.shard_rows` (on a whole post-grad graph) give each
row one owner: reduce-scatter, row ops on `1 / ranks` of the rows, all-gather only of what a contraction reads. The
bytes moved are the same; what is gained is that both halves can now overlap a GEMM. The rewrite is exact only if all
ranks hold the same stream and the same row-op operands, in every call. `next_autofuse._unproven` proves what it can: the
result of an all-reduce or all-gather is equal everywhere, and so is what equal values give without random numbers. The
graph inputs that remain (token ids, norm weights) are compared in full at the first call, which raises if they differ.
**Later calls are not compared**: ranks that drift apart get a wrong result without an error, unless
`TORCHINDUCTOR_TLX_NEXT_CHECK_RANKS=1` compares every call. `shard_rows` is therefore a separate flag, off by default.

Eight layers of a tensor-parallel decoder on eight GPUs (hidden 8192, 64 query and 8 key/value heads, gated attention,
SwiGLU, synthetic weights, a layer written for this test), us per layer (**verified**; medians of four rounds, which
agree within about 2% from 1024 tokens up):

| Tokens | Inductor + RCCL | hand-written tlx.ops | Next, regions only | Next, rows sharded | sharded vs Inductor |
|---|---|---|---|---|---|
| 512 | 401.5 | 643.6 | 397.9 | (gate) 398.0 | 1.01x |
| 1024 | 598.3 | 666.2 | 512.2 | (gate) 512.1 | 1.17x |
| 2048 | 984.4 | 868.1 | 889.0 | 816.6 | 1.21x |
| 4096 | 1719.7 | 1647.5 | 1621.2 | 1468.5 | 1.17x |
| 8192 | 3326.6 | 3163.5 | 3229.7 | 2627.7 | 1.27x |

The rewrite was off below 256 rows per rank for this table, because at 128 rows it lost 20%. With fewer programs in the
collectives and cheaper launches that is gone: 64 rows tie and 128 win 13%, so the limit is now 64. Up to 512 tokens the
host limits every arm. "Regions only" moves by 2 to 4% between runs, because the search picks among near-ties; it does
not reliably beat hand-written ops at 2048 and 8192 tokens. At 256 tokens the timings are too noisy to compare.

**A whole model.** Prefill of a dense 52-layer decoder on eight GPUs, real weights, ordinary PyTorch code (separate
projections, `scaled_dot_product_attention`, sliding-window and global layers), ms (**verified**; medians of three
processes, five at 2048 tokens, each with a search from zero; processes that another GPU client stalled were replaced).
Stock is the faster of the tensor-parallel and sequence-parallel form with Inductor and RCCL. The
hand-written version is sequence parallel with hand-fused GEMM + exchange kernels, and uses the same
`flash_attn_window` and collectives as Next.

| Tokens | Best stock | Hand-written | Next | vs stock | vs hand-written |
|---|---|---|---|---|---|
| 512 | 27.1 | 26.6 | 24.0 | 1.12-1.15x | 1.09-1.21x |
| 1024 | 32.8 | 33.9 | 27.2 | 1.14-1.22x | 1.17-1.27x |
| 2048 | 48.7 | 34.2 | 34.0 | 1.38-1.44x | 0.97-1.01x |
| 4096 | 84.0 | 54.5 | 52.0 | 1.56-1.62x | 1.01-1.05x |
| 8192 | 151.5 | 92.4 | 87.7 | 1.72-1.73x | 1.05-1.06x |
| 16384 | 321.9 | 168.2 | 166.2 | 1.93-1.95x | 1.01-1.02x |

At 8192 tokens the attention kernel saves 18 ms, generated kernels without overlap 14 ms, and overlap 32 ms. On two
texts of 32.7k tokens at 2048 to 16384 tokens, perplexity is at most 0.041% above the hand-written version and 0.067%
above stock. The first compile at one token count takes 3 to 11 minutes.

At 2048 tokens Next ties with the hand-written version. Each call of a compiled module first checks Dynamo's guards, 1.4
to 1.9 ms here for Next, and much the same for stock; the hand-written version compiles small functions: under 0.1 ms. With
`torch.compiler.set_stance(skip_guard_eval_unsafe=True)` for every arm, Next is 2 to 6% faster than it. Runs that replay
the picks of one search agree within 1%; new searches spread by up to 5%, and the cause of the rest is not known.

### 15.4 Regions in Inductor

`next_autofuse` needs no pattern. Four rules came out of regions that won their race and lost in the model:
- **Same opponent.** Inductor's code for the region is compiled under the caller's `tlx_mode`, with only the caller's
  symbolic sizes symbolic. With every size symbolic it picked a reduction kernel 2.5x slower than in the model, and the
  race showed gains that did not exist.
- **Host time counts.** A race compares the sum of device time and enqueue time: which of them limits a call depends on
  the graph around it. With the larger of the two, a decoder at 512 tokens won every race and lost 8% as a whole.
  Triton's fast launch path is lost by a kernel that reads a module global and by an argument that is a Tensor subclass
  (`nn.Parameter`), 10 to 20 us per launch each; generated launchers avoid both.
- **A cut has a price.** A region is raced while the graph compiles, and a loser stays in the graph uncut. Regions with
  collectives need all ranks in the race and are raced at their first call.
- **Symbolic rows.** The strategy is searched once. For a new row count the Program is resized and lowered again (about
  3 ms); row counts are kernel arguments, so after a few variants no kernel is compiled.

- **A gather's readers stay together.** A product of a gather's rows and a weight joins the gather's region even if its
  result is used much later, as an attention gate is. Otherwise the gathered rows leave the region, and an overlapped
  gather, whose buffer peers read and the next call reuses, is refused.
- **Column ranges are read in place.** A slice of a packed projection is a strided operand, not a copy.

Attention is not generated. `passes/next_attention.py` gives `scaled_dot_product_attention` to
`tlx.ops.flash_attn_window` when that is faster. It undoes the K/V expansion of grouped heads, recognizes a sliding
window by *evaluating* a mask that depends on no input, and has the kernel write rows first, so nothing is copied before
the output projection.

### 15.5 What did not win

- **Row kernels that read the peers' parts** (`epilogue`) lost to a separate collective in every measured case at 8192
  columns: a row's program sits on one compute unit and cannot pull eight peers' rows as fast as one-wave programs
  spread over all of them. (tlx.ops' hand-fused kernel has the same finding.) The mode stays, as the second half of
  `pipelined`.
- **One launch for the whole boundary** (GEMM, reduce-scatter, row ops, all-gather, GEMM) was correct but slower than
  two (1039 vs 919 us at 8192 rows): the second GEMM's tiles wait in dispatch order behind row programs.
- **Pipelining at few rows**: at 2048 rows the reduce-scatter stays separate, at 32 rows both do.
- **Sharding a single block** that must return the full stream wins 3% only; the gain comes from a stream that stays
  sharded through many layers.
- **One-row batches** are not modeled: the front end drops size-1 axes, and an exchange needs its row axis.

### 15.6 Checking and timing

- A failure costs a candidate, on every rank (`comm.together`): a rank that raised alone would leave the others in the next
  collective. All kernels of a plan are compiled, and its operands checked, before the first launch. Not covered: a rank
  that dies while a peer's GPU already waits for it.
- Outputs start as NaN. Without that, a kernel that computed half of the rows passed, because `torch.empty` returned the
  memory that had held the reference.
- Tolerances follow the data. Sums that cancel amplify BF16 rounding, so on real weights a correct plan can be further
  off than a fixed 2%. The reference is rerun eight times with every BF16 value moved by one rounding, and what that
  moves widens the limit per row, to at most four times the base (`api.measured_tolerances`). With one run, the check
  rejected correct plans now and then, and a region then silently kept stock code.
- A plan with exchanges is called back to back on different inputs, since its buffers and flags are reused: a read that
  is not ordered after its write returns the previous call's data.
- Past 2**31 elements an operand needs 64-bit offsets; a GELU output of 4.2M x 512 overflowed. The reference check
  rejected every such candidate. A resized plan has no reference, so the width follows from the sizes at lowering.
- Every exchange has its own epoch counter. Two launches that shared one hung.
- Collectives on a shared host can stall for tens of seconds, in slices of about 0.8 ms per call, tlx.ops' own
  included. Such numbers can look steady. `comm.bench_ms` accepts a round only between two runs of a small collective
  at full speed. If no round of a race counts, the region stays with Inductor.
