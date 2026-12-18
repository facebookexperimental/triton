from __future__ import annotations

from typing import NamedTuple

from ..._shape_suites import FocusRegistry, FocusSuite

EPS = 1e-5
Q_SCALE = 5.4730064863875
ROPE_BASE = 500000.0


class QKNormRopeShape(NamedTuple):
    """``tokens`` rows of a fused projection with ``q_heads`` query, ``kv_heads`` key and value heads of ``head_dim``
    (plus ``q_heads`` gate heads with ``gate``). ``rope``: RoPE on (else none); ``seq_len``: tokens per sequence,
    with ``split`` the query is returned as the two halves of every sequence."""
    tokens: int
    seq_len: int
    q_heads: int
    kv_heads: int
    head_dim: int
    rope: bool
    gate: bool
    split: bool


SYNTHETIC: tuple[QKNormRopeShape, ...] = (
    QKNormRopeShape(1, 1, 8, 1, 64, True, False, False),
    QKNormRopeShape(33, 33, 8, 2, 64, True, True, False),
    QKNormRopeShape(256, 128, 16, 2, 64, True, True, True),
    QKNormRopeShape(300, 300, 12, 4, 64, False, True, False),
    QKNormRopeShape(192, 64, 4, 4, 128, True, False, True),
    QKNormRopeShape(100, 100, 2, 1, 16, False, False, False),
    QKNormRopeShape(64, 64, 3, 1, 32, True, False, False),
)

# One context-parallel rank (2 ranks) of a 32K-token training sequence: 16384 local tokens whose query goes to
# attention as two 8192-token halves. Layers with RoPE and the RoPE-free global layers, with the attention output gate.
_LAYERS = ((48, 6), (64, 8))
SM100_1 = FocusSuite(
    name="sm100_1", op="qk_norm_rope", shapes=tuple(
        QKNormRopeShape(16384, 16384, hq, hk, 64, rope, True, True) for hq, hk in _LAYERS for rope in (True, False)))
SM100_ALL = FocusSuite(name="sm100_all", op="qk_norm_rope", includes=("sm100_1", ))

FOCUS_SUITES = (SM100_1, SM100_ALL)
DEFAULT_SUITES = {"sm100": ("sm100_all", )}
FOCUS = FocusRegistry("qk_norm_rope", FOCUS_SUITES, DEFAULT_SUITES)
CORRECTNESS_SHAPES = tuple(dict.fromkeys((*SYNTHETIC, *FOCUS.all_shapes())))


def label(shape: QKNormRopeShape) -> str:
    flags = ",".join(name for name, on in (("rope", shape.rope), ("gate", shape.gate), ("split", shape.split)) if on)
    return (f"(({shape.tokens}, {shape.seq_len}, {shape.q_heads}, {shape.kv_heads}, {shape.head_dim}), "
            f"{{'flags': '{flags or 'none'}'}})")


def cos_sin_table(head_dim: int, max_position: int, base: float = ROPE_BASE, device="cuda"):
    """FP32 ``(max_position, head_dim)`` table, ``cos`` in the first half of a row and ``sin`` in the second."""
    import torch

    inv_freq = 1.0 / (base**(torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    freqs = torch.outer(torch.arange(max_position, dtype=torch.float32, device=device), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def inputs(shape: QKNormRopeShape, seed: int = 0, device="cuda", requires_grad=False):
    """Keyword arguments of the op. Positions restart in every sequence; a few rows are scaled far from 1."""
    import torch

    gen = torch.Generator(device=device).manual_seed(seed)
    T, S, HQ, HK, D = shape.tokens, shape.seq_len, shape.q_heads, shape.kv_heads, shape.head_dim
    width = (HQ + 2 * HK + (HQ if shape.gate else 0)) * D
    qkv = torch.randn(T, width, device=device, generator=gen)
    qkv[::7] *= 1e-3
    qkv[::5] *= 30.0
    qkv = qkv.to(torch.bfloat16).requires_grad_(requires_grad)
    positions = torch.arange(T, device=device) % S
    return dict(qkv=qkv, num_q_heads=HQ, num_kv_heads=HK, head_dim=D, gate=shape.gate, eps=EPS, q_scale=Q_SCALE,
                positions=positions if shape.rope else None,
                cos_sin_cache=cos_sin_table(D, S, device=device) if shape.rope else None,
                split_seq_len=S if shape.split else None)


def output_grads(outputs, seed: int = 1):
    """One BF16 gradient per tensor output of the op (the query halves count as two)."""
    import torch

    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(t.shape, device=t.device, generator=gen).to(t.dtype) for t in flatten(outputs)]


def flatten(outputs):
    q, k, v, g = outputs
    return [*(q if isinstance(q, tuple) else (q, )), k, v, *(() if g is None else (g, ))]


def _cos_sin(positions, cos_sin_cache, D):
    rows = cos_sin_cache[positions.long()][:, None, :]
    return rows[..., :D // 2], rows[..., D // 2:]


def _stack_last(a, b):
    import torch

    return torch.stack((a, b), dim=-1).flatten(-2)


def reference(qkv, num_q_heads, num_kv_heads, head_dim, gate, eps, q_scale, positions, cos_sin_cache, split_seq_len):
    """Eager torch of the same computation, differentiable; what a model gets without a fused kernel."""
    import torch

    T, HQ, HK, D = qkv.shape[0], num_q_heads, num_kv_heads, head_dim
    out = []
    for col, heads, is_q in ((0, HQ, True), (HQ * D, HK, False)):
        xs = qkv[:, col:col + heads * D].view(T, heads, D).float()
        y = (xs * torch.rsqrt(xs.square().mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
        if is_q:
            y = (y.float() * q_scale).to(torch.bfloat16)
        if cos_sin_cache is not None:
            cos, sin = _cos_sin(positions, cos_sin_cache, D)
            yr, yi = y.float()[..., 0::2], y.float()[..., 1::2]
            y = _stack_last(yr * cos - yi * sin, yr * sin + yi * cos).to(torch.bfloat16)
        out.append(y.reshape(T, -1))
    q, k = out
    if split_seq_len is not None:
        S = split_seq_len
        halves = q.view(T // S, 2, S // 2, -1)
        q = (halves[:, 0].reshape(T // 2, -1), halves[:, 1].reshape(T // 2, -1))
    v = qkv[:, (HQ + HK) * D:(HQ + 2 * HK) * D].contiguous()
    g = qkv[:, (HQ + 2 * HK) * D:] if gate else None
    return q, k, v, g


def traffic_bytes(shape: QKNormRopeShape, backward: bool) -> int:
    """Compulsory HBM bytes: the q, k, v slices read and q, k, v written; the backward reads their gradients, q and k
    again and the gate gradient, and writes the projection gradient."""
    T, HQ, HK, D = shape.tokens, shape.q_heads, shape.kv_heads, shape.head_dim
    qkv = T * (HQ + 2 * HK) * D * 2
    table = T * (8 + D * 4) if shape.rope else 0
    if not backward:
        return 2 * qkv + table + T * (HQ + HK) * 4
    gate = T * HQ * D * 2 if shape.gate else 0
    return qkv + T * (HQ + HK) * D * 2 + 2 * gate + qkv + table + T * (HQ + HK) * 4
