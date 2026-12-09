# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Helpers shared by the gfx950 HSTU forward (``gfx950.py``) and backward (``gfx950_bwd.py``)."""

import torch

import triton

import triton.language as tl

try:
    from triton.language.extra.libdevice import fast_dividef, fast_expf
except ImportError:
    try:
        from triton.language.extra.hip.libdevice import fast_dividef, fast_expf
    except ImportError:
        from triton.language.math import fast_dividef, fast_expf

# kpack is deprecated on gfx950; only gfx942 benefited from kpack=2.
KPACK: int = 1

HAS_FAST_TANH_INSTRUCTION = (
    torch.version.cuda is not None and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 9  # >= H100
)

if HAS_FAST_TANH_INSTRUCTION:

    @triton.jit
    def tanh_approx_fp32(x):
        output = tl.inline_asm_elementwise(
            asm="""
            tanh.approx.f32 $0, $1;
            """,
            constraints="=r,r",
            args=[x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        return output

    @triton.jit
    def fast_silu(x, MULT_BY_X: tl.constexpr):
        # Replace divf(1, 1 + expf(-x)) with (1 + tanhf(x/2)) / 2
        # If an approximate instruction exists.
        x = x * 0.5
        if MULT_BY_X:
            return x * (tanh_approx_fp32(x) + 1)
        else:
            return (1 + tanh_approx_fp32(x)) * 0.5

else:
    # CDNA does not have the fast tanh instruction used above. Keep the
    # standard exp-based sigmoid here: the former degree-nine polynomial was
    # not a valid tanh approximation over its advertised interval and
    # introduced O(1e-1) forward and backward relative error for ordinary HSTU
    # score ranges.
    @triton.jit
    def fast_silu(x, MULT_BY_X: tl.constexpr):
        if MULT_BY_X:
            # pyre-fixme[16]: Module `math` has no attribute `fast_dividef`.
            return fast_dividef(x, 1.0 + fast_expf(-x))
        else:
            # pyre-fixme[16]: Module `math` has no attribute `fast_dividef`.
            return fast_dividef(1.0, 1.0 + fast_expf(-x))
