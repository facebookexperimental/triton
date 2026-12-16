# TLX tutorials

This directory is a curated set of TLX tutorial kernels. Most production
kernels also ship in `tlx.ops` (`../ops/`); the tutorials kept here are
either simple representatives -- one FlashAttention and one GEMM per
architecture, each showing that hardware's main TLX feature -- or
standalone copies kept for teaching. Tests for the kept tutorials live
in `testing/`; authoritative tests for kernels promoted to `tlx.ops`
live in `python/test/unit/tlx_ops/`.

## Index

| Architecture | FlashAttention | GEMM / other |
|---|---|---|
| Hopper (sm90) | [`hopper_fa_ws_pipelined_pingpong.py`](hopper_fa_ws_pipelined_pingpong.py) -- warp-spec ping-pong, WGMMA/TMA | [`hopper_gemm_pipelined.py`](hopper_gemm_pipelined.py) -- pipelined GEMM |
| Blackwell (sm100) | [`blackwell_fa_ws_pipelined_persistent.py`](blackwell_fa_ws_pipelined_persistent.py) -- most complete FA: persistent warp-specialized forward+backward, TMA/TMEM, FAST_FIXED (fixed-gauge) softmax | [`blackwell_gemm_ws.py`](blackwell_gemm_ws.py) -- warp-specialized GEMM; [`blackwell_scaled_mm_ws.py`](blackwell_scaled_mm_ws.py) -- FP8 scaled_mm; [`blackwell_multi_cta_layernorm_ws_test.py`](blackwell_multi_cta_layernorm_ws_test.py) -- multi-CTA LayerNorm |
| AMD gfx942 (CDNA3) | -- | [`amd_bmm_gfx942.py`](amd_bmm_gfx942.py) -- batched GEMM, register-staged MFMA |
| AMD gfx950 (CDNA4) | [`amd_fa_gfx950_persistent.py`](amd_fa_gfx950_persistent.py) -- standalone FA: async_simple, async_prefetch, persistent | [`amd_gemm_warp_pipeline_gfx950.py`](amd_gemm_warp_pipeline_gfx950.py) -- warp-pipelined GEMM, XCD remap |
| AMD gfx1250 (CDNA5) | [`amd_fa_gfx1250_tdm_pipelined.py`](amd_fa_gfx1250_tdm_pipelined.py) -- TDM-pipelined FA entry | [`amd_grouped_gemm_gfx1250.py`](amd_grouped_gemm_gfx1250.py) -- ragged grouped GEMM (TDM) |
| Rubin (VR200) | -- | [`rubin_grouped_gemm_die_split.py`](rubin_grouped_gemm_die_split.py) and [`rubin_grouped_gemm_locality.py`](rubin_grouped_gemm_locality.py) -- die-local grouped GEMM over the `tlx.ops` sm107 kernel |

## Other tutorials

- [`distributed/`](distributed/) -- symmetric-memory all-gather on Blackwell
  and MI350; see the note below.
- [`gfx9_gemm/`](gfx9_gemm/) -- stepwise GEMM tutorial series for gfx9
  (v0 naive through v9), plus inter-wave, intra-wave, and skinny variants.
- [`testing/`](testing/) -- tests and perf harnesses for the kept
  tutorials, plus the Buck-wired TTGIR-to-TLX tools
  (`compare_tlx_roundtrip.py`, `run_tlx_standalone.py`).
- GDPA forward: [`gfx950_gdpa.py`](gfx950_gdpa.py) and
  [`blackwell-gdpa.py`](blackwell-gdpa.py); perf harness
  `testing/test_gfx950_gdpa_perf.py`, correctness in
  `python/test/unit/tlx_ops/test_gdpa_*.py`.
- gfx950 fused addmm + GLU lives in `../ops/kernels/fused/addmm_glu/`
  (tested by `python/test/unit/tlx_ops/test_addmm_glu_gfx950.py`; perf harness
  `testing/test_amd_addmm_glu_perf.py`).

## Notes

### PyTorch FlashAttention backward (gfx950, in `tlx.ops`)

The packaged dense gfx950 BF16 backward kernels live in
[`../ops/kernels/flash_attn/gfx950_bwd.py`](../ops/kernels/flash_attn/gfx950_bwd.py).
Current PyTorch releases can opt into them through the FlashAttention provider
registry:

```python
import triton.tlx.pytorch
from torch.nn.attention import activate_flash_attention_impl

activate_flash_attention_impl("TLX_GFX950_BWD")
```

Activation is process-global and replaces
`aten::_scaled_dot_product_flash_attention_backward` and packed
`aten::_flash_attention_backward`; PyTorch continues to run the forward kernel.
The provider selects TLX only for correctness- and performance-validated BF16
gfx950 routes. Dropout, deterministic mode, unsupported layouts/shapes, and
routes without a measured advantage call the
CUDA kernel captured at activation. Use
`torch.nn.attention.restore_flash_attention_impl()` to remove the override.
The dense automatic set is an exact allow-list of D64, D128, and D256
signatures that won through the activated provider on MI350X; unmeasured shapes and known
losing members of the same kernel families fall back. For short D128
`(16, 27, 200, 128)`, the default split route improves forward plus backward by
1.15x non-causal and 1.35x causal. The exact-D128 opt-in improves it by 1.34x
and 1.39x, respectively. Both measured routes are eligible; unmeasured
persistent experiments and register-allocation overrides fall back.
The measured expansion also enables 13 dense D64 signatures from the long
MHA/GQA and rectangular-GQA kernels, with forward-plus-backward speedups of
1.10x--1.59x over PyTorch's CK/AITER path, plus three interleaved D128
signatures: non-causal MHA at N=1024/2048 (1.12x/1.07x) and causal GQA8 at
N=1024 (1.05x). Neighboring D128 shapes that did not clear the performance
gate remain on the native provider. For causal rectangular attention, use
PyTorch's `causal_lower_right(SQ, SKV)` bias; plain `is_causal=True` rejects
unequal sequence lengths before reaching FlashAttention.

Seven additional B16 D128 signatures have measured eager backward gains:
MHA H16 at N=4096 non-causal and N=4096/8192/16384 causal, plus GQA H64/8
at N=8192 non-causal and N=2048/4096 causal. The provider selects a phase
scheduling hint for non-causal MHA, the same hint with causal-diagonal peeling
for causal MHA, a BM32 tile for long non-causal GQA, and four query-head owners
per KV head for the two causal GQA cases. Neighboring shapes retain their
existing dispatches.

On MI350X these routes improve backward by 1.09x--1.22x over native PyTorch
with CK selected as the preferred FlashAttention library, including all
preprocessing, allocation, conversion, and reduction work. Against the previous
TLX kernels on the same compiler, causal MHA improves by about 1.03x, long
non-causal GQA by 1.12x, and causal GQA by 1.20x--1.30x. Non-causal MHA has
essentially unchanged latency. These backward-only measurements use main
`ed7752a24` with LLVM `ce352942`; the updated compiler already removes the
previous non-causal MHA spills. The BM32 kernel now has 17 spills and regresses
against the earlier LLVM `b010a18d` build, despite retaining an advantage over
the native provider. Using the old shared helpers reproduces those spills.
Head splitting reads the original K/V tensors and reduces FP32 dK/dV partials
once before the final BF16 stores; its additional scratch is 1 GiB at N=2048
and 2 GiB at N=4096. It increases the number of workgroups without increasing
per-CU residency. Existing BF16 dQ atomic accumulation is unchanged, and the
provider still falls back in deterministic mode.

The packed D128 adapter enables measured non-causal MHA/GQA cases from
[#3775](https://github.com/facebookexperimental/triton/pull/3775), including
the Hq/Hkv=12/4 and 64/8 prefix cases. It checks tensor shapes, 16-byte base
alignment, and the exact Q/KV prefix sums against the allow-list; matching
totals and maximum lengths alone is insufficient. Eligible calls validate
offsets, prepare a fresh plan, normalize O/dO to contiguous storage, and use
FP32 dQ accumulation. These costs are included in provider measurements.
CUDA graph capture, empty sequences, local windows, and other unsupported or
unmeasured cases use the captured native kernel. Preparation and backward
kernel errors propagate. Use the explicit prepared-plan API
(`prepare_flash_attn_varlen_backward` in `triton.tlx.ops`) to reuse metadata
and execute backward inside graph capture.

### Symmetric-memory all-gather (Blackwell + MI350)

[`blackwell_dist_all_gather.py`](distributed/blackwell_dist_all_gather.py) and
[`amd_dist_all_gather.py`](distributed/amd_dist_all_gather.py) implement the same
forward-only, single-node all-gather on top of
`torch.distributed._symmetric_memory`. The pattern, identical on both
architectures:

1. Each rank allocates its shard with `symm_mem.empty()` and exchanges
   handles with `symm_mem.rendezvous()`, which publishes every rank's base
   pointer as an int64 `buffer_ptrs` table.
2. Triton kernels read peer shards with plain `tl.load` on the published
   pointers and `tl.store` into the local output slice; no collective
   library sits in the data path.
3. Phase boundaries are `handle.barrier(channel=...)` calls, alternating two
   channels so consecutive phases never share one.

The public entry point (`symm_mem_all_gather_into_tensor`) picks one of three
strategies from the per-rank payload: small payloads use concurrent fanout
peer reads, large even-length payloads use ring-ordered phased int32 reads
(two BF16 elements per 4-byte transaction), and odd BF16 lengths fall back to
phased BF16 reads to preserve slice alignment. Correctness is checked
bit-for-bit against the vendor collective plus determinism iterations.

Architecture deltas, all host-side (the three kernels are arch-agnostic):

| | Blackwell (NVLink) | MI350 (xGMI) |
| --- | --- | --- |
| Collective backend | NCCL (`backend="nccl"`) | RCCL (same string on ROCm builds) |
| Multicast | Disabled via `TORCH_SYMM_MEM_DISABLE_MULTICAST=1` | Not set |
| Arch gate | `get_device_capability()[0] >= 10` | `gcnArchName` prefix `gfx950` |
| Correctness baseline | `_c10d_functional.all_gather_into_tensor` | Same where available, else `dist.all_gather_into_tensor` |
| Tuning | 64 MiB crossover, `num_warps=8`, `BLOCK_SIZE=4096`, with measured B200 table in the docstring | Same defaults carried over; xGMI retuning is future work |

Multi-node is out of scope: the pattern assumes intranode peer visibility,
same as the Blackwell original. The
[`test_dist_all_gather`](testing/test_dist_all_gather.py) unit test
covers both tutorials: it `mp.spawn`s two ranks, runs the 1 MiB / 64 MiB /
64 MiB+1-element correctness cases through rendezvous, barriers, and the
kernels, and skips unless 2+ Blackwell or gfx950 GPUs are visible. Run it
with `pytest -k test_dist_all_gather` from
`third_party/tlx/tutorials/testing`, or run either tutorial directly:

```bash
torchrun --standalone --nproc_per_node=2 \
  third_party/tlx/tutorials/distributed/blackwell_dist_all_gather.py --mode correctness

HIP_VISIBLE_DEVICES=6,7 torchrun --standalone --nproc_per_node=2 \
  third_party/tlx/tutorials/distributed/amd_dist_all_gather.py --mode correctness
```
