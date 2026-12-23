# SPDX-License-Identifier: Apache-2.0
"""Pack one rank's logical weights for the Muse Spark Open layer launch."""

from __future__ import annotations

import dataclasses

import torch

from .experts import prepare as prepare_experts
from .kernels.weights import bf16_tiles

WORLD = 8
HIDDEN = 8192
OWNED = HIDDEN // WORLD
POOLED = 4096
POOL_OWNED = POOLED // WORLD


@dataclasses.dataclass(frozen=True)
class LayerWeights:
    """One layer launch's packed operands on one rank."""

    qkvg: torch.Tensor
    o: torch.Tensor
    alpha1: torch.Tensor
    beta1: torch.Tensor
    pre_gain: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pool: torch.Tensor
    pre_exp_gain: torch.Tensor
    pen_gain: torch.Tensor
    post: torch.Tensor
    post_gain: torch.Tensor
    alpha2: torch.Tensor
    beta2: torch.Tensor
    in_gain: torch.Tensor
    cos_sin: torch.Tensor
    experts: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    @classmethod
    def prepare(
        cls,
        *,
        qkvg,
        o,
        alpha1,
        beta1,
        pre_gain,
        router,
        router_bias,
        pool,
        pre_exp_gain,
        pen_gain,
        post,
        post_gain,
        alpha2,
        beta2,
        in_gain,
        cos_sin,
        w13,
        s13,
        w2,
        s2,
        experts=None,
    ):
        """Pack logical BF16 matrices and rank-local E2M1 weights and E8M0 scales.

        Matrices use logical [output, input] order. The router is FP32
        [experts, owned_hidden]. Distributed slices and effective normalization
        gains are supplied by the caller; ``pen_gain`` holds all pooled columns and
        ``alpha1``, ``beta1`` and ``pre_gain`` all hidden columns.
        """
        return cls(
            qkvg=bf16_tiles(qkvg),
            o=bf16_tiles(o),
            alpha1=alpha1,
            beta1=beta1,
            pre_gain=pre_gain,
            router=router.contiguous(),
            router_bias=router_bias,
            pool=bf16_tiles(pool),
            pre_exp_gain=pre_exp_gain,
            pen_gain=pen_gain,
            post=bf16_tiles(post),
            post_gain=post_gain,
            alpha2=alpha2,
            beta2=beta2,
            in_gain=in_gain,
            cos_sin=cos_sin,
            experts=prepare_experts(w13, s13, w2, s2) if experts is None else experts,
        )

    def kernel_args(self, *, h, a, seq_len, slot, page_table, table_stride, k_cache, v_cache, h_out, a_out,
                    cols=None):  # fmt: skip
        """The launch's attention and MoE operand tuples. ``cols``: the rank's columns of ``alpha1``, ``beta1``
        and ``pre_gain`` for a launch on the rank's residual columns, or None for all of them (whole rows)."""
        w13, w13s, w2, w2s = self.experts
        gates = (self.alpha1, self.beta1, self.pre_gain)
        if cols is not None:
            gates = tuple(t[cols] for t in gates)
        attn_ops = (
            self.qkvg,
            a,
            seq_len,
            slot,
            page_table,
            table_stride,
            k_cache,
            v_cache,
            self.cos_sin,
            self.o,
            h,
            *gates,
        )  # fmt: skip
        moe_ops = (
            self.router,
            self.router_bias,
            self.pool,
            w13,
            w13s,
            w13.stride(0),
            *w13s.stride(),
            w2,
            w2s,
            w2.stride(0),
            *w2s.stride(),
            self.pre_exp_gain,
            self.pen_gain,
            self.post,
            self.post_gain,
            self.alpha2,
            self.beta2,
            self.in_gain,
            h_out,
            a_out,
        )  # fmt: skip
        return attn_ops, moe_ops
