---
globs:
  - "python/triton/knobs.py"
  - "python/test/unit/test_knobs.py"
  - "python/test/unit/language/test_core.py"
  - "third_party/nvidia/backend/compiler.py"
  - "third_party/amd/backend/compiler.py"
  - "python/triton_kernels/triton_kernels/matmul.py"
  - "python/test/unit/language/test_tlx_amd_fa_bwd_gfx950.py"
---

# FP fusion: fork rule that upstream picks must keep

Upstream #12479 made implicit FMA fusion opt-in: `enable_fp_fusion` is ignored
unless `TRITON_ALLOW_FP_FUSION` is set. FBTriton turns the opt-in on by default,
because Inductor requests `enable_fp_fusion=True` by default and nothing in
fbcode sets `TRITON_ALLOW_FP_FUSION`. Without the opt-in, H100 TLX attention
(flash_attn, flash_attn_varlen) is about 10% slower.

`TRITON_ALLOW_FP_FUSION=0` gives upstream's behavior. `enable_fp_fusion=False`
and `TRITON_DEFAULT_FP_FUSION=0` still disable fusion.

Upstream dropped explicit fusion settings that the new default made redundant;
with fusion on by default the fork keeps them:
- `triton_kernels/matmul.py` launches persistent kernels with
  `enable_fp_fusion=not opt_flags.is_persistent` (removed by #12456), so
  persistent matmul keeps its explicit contractions and the rounding that
  `test_persistent_matmul_scale_bias_rounding` checks.
- `test_tlx_amd_fa_bwd_gfx950.py` expects 49 spills for `mha-8k`, the count
  with fusion (53 without it).

## Resolving a conflict
- Keep the `True` default of `allow_fp_fusion` in `language_knobs` and keep
  `test_fp_fusion_allowed_by_default` in `test_core.py`.
- If that test fails after a pick, restore the default. Never change the test.
- If upstream renames the knob, port the default to the new name and keep the
  test's intent: a plain `a * b + c` kernel launched with
  `enable_fp_fusion=True` and no knob changes is fused.
