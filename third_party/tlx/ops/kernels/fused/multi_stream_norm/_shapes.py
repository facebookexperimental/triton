from __future__ import annotations

from typing import NamedTuple

from ..._shape_suites import FocusRegistry, FocusSuite


class MultiStreamNormShape(NamedTuple):
    """``tokens`` rows of ``streams`` residual streams of width ``hidden``."""
    tokens: int
    streams: int
    hidden: int


SYNTHETIC: tuple[MultiStreamNormShape, ...] = (
    MultiStreamNormShape(1, 4, 4096),
    MultiStreamNormShape(33, 2, 7168),
    MultiStreamNormShape(300, 4, 2048),
)

# Four streams of 8192: decode batches and prefill chunks.
SM107_1 = FocusSuite(name="sm107_1", op="multi_stream_boundary_norm",
                     shapes=tuple(MultiStreamNormShape(t, 4, 8192) for t in (1, 8, 32, 64, 128, 256, 512)))
SM107_2 = FocusSuite(name="sm107_2", op="multi_stream_boundary_norm",
                     shapes=tuple(MultiStreamNormShape(t, 4, 8192) for t in (1024, 2048)))
SM107_ALL = FocusSuite(name="sm107_all", op="multi_stream_boundary_norm", includes=("sm107_1", "sm107_2"))

FOCUS_SUITES = (SM107_1, SM107_2, SM107_ALL)
DEFAULT_SUITES = {"sm107": ("sm107_all", )}
FOCUS = FocusRegistry("multi_stream_boundary_norm", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(shape: MultiStreamNormShape) -> str:
    return f"(({shape.tokens}, {shape.hidden}), {{'streams': '{shape.streams}'}})"


def inputs(shape: MultiStreamNormShape, seed: int = 0, device="cuda"):
    """Keyword arguments of the op: FP32 streams, a BF16 branch, gains near one and pool weights near 1 / streams."""
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    T, S, D = shape.tokens, shape.streams, shape.hidden
    rand = lambda *size: torch.randn(*size, device=device, generator=gen)  # noqa: E731
    return dict(streams=rand(T, S * D), branch=(rand(T, D) * 3).to(torch.bfloat16), write_gain=1 + 0.1 * rand(S, D),
                pool_weight=(1 + 0.1 * rand(D, S)) / S, gain_a=1 + 0.1 * rand(D), gain_b=1 + 0.1 * rand(D),
                pool_scale=2.0, write_eps=1e-8, eps=1e-5)


def reference(streams, branch, write_gain, pool_weight, gain_a, gain_b, pool_scale=1.0, write_eps=1e-6, eps=1e-6):
    """Eager torch version of the op in FP64 (the sums exact up to FP64), rounded to the outputs' dtypes; returns
    ``(new_streams, out_a, out_b)``."""
    import torch

    T, D = branch.shape
    S = write_gain.shape[0]
    a = branch.double()
    y = a * torch.rsqrt((a * a).sum(1, keepdim=True) / D + write_eps)
    new = y[:, None, :] * write_gain.double()[None] + streams.double().view(T, S, D)
    p = (new * (pool_weight.double().t()[None] * pool_scale)).sum(1)
    sqrt_eps = eps**0.5
    scale = p.abs().amax(1, keepdim=True).clamp_min(sqrt_eps)
    x = p / scale
    rstd = torch.rsqrt((x * x).sum(1, keepdim=True) / D + (sqrt_eps / scale)**2)
    xn = x * rstd
    return (new.view(T, S * D).float(), (xn * gain_a.double()).float(), (xn * gain_b.double()).to(torch.bfloat16))
