# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Vendored subset (see ../../VENDORED.md): only the JIT-free int mirrors below are kept; the lazily loaded
# pybind11 enums, which need AITER's compiled module_aiter_core, are dropped.

"""Single source of truth for MX-format scale rounding mode and dtype enums.

Two parallel views of the same C++ enums (``csrc/include/mx_quant_utils.h``)
are exported:

* :class:`MxScaleRoundModeInt` / :class:`MxDtypeInt` -- plain Python
  classes whose attributes are bare ``int`` constants. Importing them is
  free (no JIT, no extra deps), so they are safe to use from build-time
  code paths such as FlyDSL AOT during wheel ``PREBUILD_KERNELS`` --
  ``module_aiter_core`` has not been built yet at that point.
* :class:`MxScaleRoundMode` / :class:`MxDtype` -- the pybind11 enum
  classes exported from ``csrc/include/rocm_ops.hpp::AITER_CORE_PYBIND``.
  These are loaded **lazily** on first attribute access (``__getattr__``);
  that access triggers ``module_aiter_core`` JIT build/import, so they
  are **not** safe to access during the wheel pre-build flow.

Both views are guaranteed to share the same int values: the lazy loader
asserts ``int(MxScaleRoundMode.RoundUp) == MxScaleRoundModeInt.RoundUp``
etc. on first access. To add or change a mode/dtype, edit
``mx_quant_utils.h`` and the int mirror class below in lockstep.

Cross-stack naming aligns with PyTorch torchao ``ScaleCalculationMode``,
NV Triton, DSv4, FlashInfer, and AMD Quark ``RoundMode``.
"""



# --------------------------------------------------------------------------
# Plain-int mirror classes (JIT-free; safe at PREBUILD_KERNELS / AOT time).
# --------------------------------------------------------------------------
class MxScaleRoundModeInt:
    """Bare-int mirror of C++ ``MxScaleRoundMode`` (mx_quant_utils.h).

    Values must stay 1:1 with the C++ enum and the pybind ``MxScaleRoundMode``
    class; the lazy loader below verifies this on first import of the
    pybind enum and raises :class:`AssertionError` on drift.
    """

    RoundDown = 0
    RoundUp = 1
    Even = 2
    Ceil = 3


class MxDtypeInt:
    """Bare-int mirror of C++ ``MxDtype`` (mx_quant_utils.h)."""

    FP4_E2M1 = 0
    FP8_E4M3 = 1
    FP8_E4M3_FNUZ = 2


# --------------------------------------------------------------------------
# Project-wide default round mode (Python single source of truth).
# Must match ``kDefaultMxScaleRoundMode`` in ``mx_quant_utils.h``; the
# drift check in ``__getattr__`` below and in ``test_quant_mxfp4.py``
# verifies this at runtime.
# --------------------------------------------------------------------------
MX_DEFAULT_ROUND_MODE = MxScaleRoundModeInt.RoundUp
