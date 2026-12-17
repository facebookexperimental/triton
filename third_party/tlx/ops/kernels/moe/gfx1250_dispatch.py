"""Select the gfx1250 MoE precision after public input validation."""


def moe(x, topk_weights, topk_ids, w13, w2, expert_start=0, post_norm_weight=None, post_norm_eps=1e-6,
        post_norm_gain=0.0, out=None, *, fp8_scales=None):
    if fp8_scales is not None:
        if post_norm_weight is not None:
            raise ValueError("moe: FP8 does not support post-normalization")
        from .gfx1250_fp8 import moe as fp8_moe

        return fp8_moe(x, topk_weights, topk_ids, w13, w2, expert_start=expert_start, out=out, fp8_scales=fp8_scales)

    from .gfx1250 import moe as bf16_moe

    return bf16_moe(x, topk_weights, topk_ids, w13, w2, expert_start, post_norm_weight, post_norm_eps, post_norm_gain,
                    out)
