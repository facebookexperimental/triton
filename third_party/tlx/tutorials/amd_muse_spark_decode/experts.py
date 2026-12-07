# SPDX-License-Identifier: Apache-2.0
#
# The MXFP4 expert layout code in this file (interleave_gate_up, shuffle_gdot,
# swizzle_scales, prepare) is adapted from tokenspeed-kernel-amd
# (weight_preprocess.py, scale_layout.py) and carries its notice:
#
# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Packing of rank-local MXFP4 expert shards for CDNA4.

Each rank has 512 of the 4096 intermediate values from every expert. Its gate
and up projections are sharded along the output dimension and its down
projection along the input dimension.
"""

from __future__ import annotations

import torch

EXPERTS = 256
INTER = 4096  # an expert's intermediate width
MOE_HIDDEN = 4096  # the experts' input (pooled) width
MXFP4_GROUP = 32  # values an E8M0 scale covers

# the gdot128 tile: 128 x 128 (K_pk x N) CTA tiles of 16 N lanes x 4 K quads of 16 bytes
_K_WIDTH = 16
_N_LANE = 16
_K_QUAD = 4
_SUB_TILE_K = _K_QUAD * _K_WIDTH  # 64
_BLOCK_K_PK = 128
_BLOCK_N = 128
# the CDNA4 scale swizzle's blocks
_SCALE_N_BLOCK = 32
_SCALE_K_BLOCK = 8
# experts a chunk of the shuffle (bounds its index_select / scatter temporaries)
_CHUNK = 32


def slice_shapes(npes: int) -> dict:
    """The rank-local slices' shapes, ``[EXPERTS, ...]`` uint8, by name."""
    i = INTER // npes
    return {
        "w13": (EXPERTS, 2 * i, MOE_HIDDEN // 2),
        "s13": (EXPERTS, 2 * i, MOE_HIDDEN // MXFP4_GROUP),
        "w2": (EXPERTS, MOE_HIDDEN, i // 2),
        "s2": (EXPERTS, MOE_HIDDEN, i // MXFP4_GROUP),
    }


def _pad(n: int, block: int) -> int:
    return -(-n // block) * block


def prepared_layout(npes: int) -> dict:
    """``prepare``'s outputs, (shape, strides) by name: the launch's operands (its
    compile depends on the strides, so the build compiles before the slices exist)."""
    s = slice_shapes(npes)
    out = {}
    for w, sc in (("w13", "s13"), ("w2", "s2")):
        e, n, kp = s[w]
        # the shuffled weight: [E, K_pk, N], contiguous
        out[w] = ((e, kp, n), (kp * n, n, 1))
        # the swizzled scales: [E, K_SCALE_pad * 32, N_pad / 32], stride(-2) == 1
        ks = _pad(s[sc][2], _SCALE_K_BLOCK) * _SCALE_N_BLOCK
        ns = _pad(n, _SCALE_N_BLOCK) // _SCALE_N_BLOCK
        out[sc] = ((e, ks, ns), (ks * ns, 1, ks))
    return out


def interleave_gate_up(t: torch.Tensor) -> torch.Tensor:
    """``[E, 2 R, *]`` gate rows then up rows -> rows gate 0, up 0, gate 1, up 1, ..."""
    gate, up = t.split(t.shape[1] // 2, dim=1)
    return torch.stack((gate, up), dim=2).reshape(t.shape).contiguous()


def shuffle_gdot(w_nk: torch.Tensor) -> torch.Tensor:
    """The gdot128 shuffle (block_k_pk 128, block_n 128) of the K-packed weight ``W[e, k, n] = w_nk[e, n, k]``: ``[E, K_pk, N]`` contiguous,
    each 128 x 128 CTA tile's bytes in the MFMA operand order. ``w_nk`` is the loader's
    ``[E, N, K_pk]`` (K_pk a multiple of 128, N of 128, as for every Muse slice)."""
    e, n, kp = w_nk.shape
    if kp % _BLOCK_K_PK or n % _BLOCK_N:
        raise ValueError(
            f"gdot128 shuffle: [*, {n}, {kp}] is not in whole 128 x 128 tiles"
        )
    dev = w_nk.device
    k = torch.arange(_BLOCK_K_PK, dtype=torch.int64).view(-1, 1)
    nn = torch.arange(_BLOCK_N, dtype=torch.int64).view(1, -1)
    stride_n_in_sub = _K_WIDTH
    stride_k_quad = _N_LANE * _K_WIDTH
    stride_k_block = _K_QUAD * stride_k_quad
    stride_n_block = (_BLOCK_K_PK // _SUB_TILE_K) * stride_k_block
    in_tile = (
        (nn // _N_LANE) * stride_n_block
        + (k // _SUB_TILE_K) * stride_k_block
        + ((k // _K_WIDTH) % _K_QUAD) * stride_k_quad
        + (nn % _N_LANE) * stride_n_in_sub
        + k % _K_WIDTH
    )
    kg = torch.arange(kp, dtype=torch.int64).view(-1, 1)
    ng = torch.arange(n, dtype=torch.int64).view(1, -1)
    tiles_n = n // _BLOCK_N
    dest = ((kg // _BLOCK_K_PK) * tiles_n + ng // _BLOCK_N) * (_BLOCK_K_PK * _BLOCK_N)
    dest = (dest + in_tile[kg % _BLOCK_K_PK, ng % _BLOCK_N]).flatten().to(dev)
    # the source in (k, n) order: src_flat[e, n * K_pk + k] = W[e, k, n]
    src = (ng * kp + kg).expand(kp, n).flatten().to(dev)
    out = torch.empty(e, kp * n, dtype=w_nk.dtype, device=dev)
    flat = w_nk.reshape(e, n * kp)
    for e0 in range(0, e, _CHUNK):
        part = flat[e0 : e0 + _CHUNK].index_select(-1, src)
        out[e0 : e0 + _CHUNK].scatter_(-1, dest.unsqueeze(0).expand_as(part), part)
    return out.view(e, kp, n)


def swizzle_scales(scale: torch.Tensor) -> torch.Tensor:
    """``[E, N, K / 32]`` E8M0 scales in the
    CDNA4 16x16x128 MFMA scale order, ``[E, K_SCALE_pad * 32, N_pad / 32]``,
    ``stride(-2) == 1``."""
    scale = scale.transpose(-2, -1).contiguous()
    *lead, k_scale, n = scale.shape
    leading = 1
    for d in lead:
        leading *= d
    k_pad, n_pad = _pad(k_scale, _SCALE_K_BLOCK), _pad(n, _SCALE_N_BLOCK)
    scale = scale.mT.contiguous().mT
    scale = torch.nn.functional.pad(scale, (0, n_pad - n, 0, k_pad - k_scale))
    scale = scale.transpose(-1, -2).reshape(leading, n_pad, k_pad)
    scale = scale.view(leading, n_pad // 32, 2, 16, k_pad // 8, 2, 4, 1)
    scale = scale.permute(0, 1, 4, 6, 3, 5, 2, 7).contiguous()
    scale = scale.reshape(leading, n_pad // 32, k_pad * 32).transpose(-1, -2)
    assert scale.stride(-2) == 1
    return scale


def prepare(w13, s13, w2, s2) -> tuple:
    """The rank-local slices (``slice_shapes``, w13 / s13 concatenated gate | up) in the
    kernels' EP1 layout: (w13, w13 scales, w2, w2 scales), ``prepared_layout``."""
    w13 = interleave_gate_up(w13)
    s13 = interleave_gate_up(s13)
    return (
        shuffle_gdot(w13),
        swizzle_scales(s13),
        shuffle_gdot(w2),
        swizzle_scales(s2),
    )
