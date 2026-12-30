# Vendored AMD AITER subset (FlyDSL A8W4 grouped GEMM)

The FlyDSL baseline kernels as serving runs them, so this repro needs no AITER checkout. MIT license, Copyright
Advanced Micro Devices, Inc. (`LICENSE`, copied from AITER).

Source: AMD AITER 0.1.27.dev12+g395babca1, a build with local changes dated 2026-11-23 (the version string's `.d`
suffix). It is the AITER that serving's A8W4 MoE ran in our FlyDSL measurements. Needs `flydsl` 0.5.0
(Apache-2.0, https://github.com/ROCm/FlyDSL) and torch.

Unmodified copies of AITER files, at their AITER paths:

- `aiter/ops/__init__.py`
- `aiter/ops/flydsl/grouped_gemm_mxfp4.py`: `flydsl_grouped_gemm_a8w4_masked`, the launcher the benches call.
- `aiter/ops/flydsl/kernels/__init__.py`
- `aiter/ops/flydsl/kernels/mxfp4_preshuffle_gfx1250_tdm.py`: the `a8w4_tdm_*` kernel (`launch_gemm_a8w4_tdm`).
- `aiter/ops/flydsl/kernels/act.py`, `buffer_ops.py`, `gemm_common_gfx1250.py`, `kernels_common.py`,
  `quant_utils.py`, `tensor_shim.py`
- `aiter/ops/flydsl/kernels/mega_moe_gfx1250/__init__.py`, `tdm_gather_shim.py`, `types.py`

Replaced or trimmed, so that importing them loads nothing else of AITER:

- `aiter/__init__.py`, `aiter/ops/flydsl/__init__.py`: empty. The originals import all of AITER and every FlyDSL op.
- `aiter/utility/__init__.py`: empty (no original).
- `aiter/utility/mx_types.py`: only the JIT-free int enums (`MxScaleRoundModeInt`, `MxDtypeInt`,
  `MX_DEFAULT_ROUND_MODE`), verbatim. The original also defines lazily loaded pybind11 enums that need AITER's
  compiled `module_aiter_core`.

`bench_fly.py` also re-implements two small pieces of AITER's `aiter/ops/flydsl/grouped_moe_gfx1250.py` in torch:
the A-scale preshuffle (`_grouped_a8w4_preshuffle_e8m0_scale`, same logic) and the per-expert row offsets
(`contiguous_psum`: tile-aligned exclusive prefix sum `starts`, `psum = starts + counts`).
