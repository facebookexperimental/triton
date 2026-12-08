"""Staged PyTorch equations for one Muse Spark Open layer on TP8."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from triton.tlx.ops.kernels.megakernel.muse_decode_layer._gfx950.kernels.weights import dequantize_mxfp4

from .runtime import PAGE_SIZE, WINDOW

TOP_K = 8
Q_GAIN = 5.473006248474121
ROUTER_SCALE = 0.17677669529663687
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def rms(x, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def rotary(x, cos_sin, *, stock_rounding):
    if stock_rounding:
        cos_sin = cos_sin.bfloat16().float()
        x = x.bfloat16().float()
    c, s = cos_sin.chunk(2, dim=-1)
    even, odd = x[..., ::2], x[..., 1::2]
    ec, os = even * c, odd * s
    oc, es = odd * c, even * s
    if stock_rounding:
        ec, os, oc, es = (p.bfloat16().float() for p in (ec, os, oc, es))
    return torch.stack((ec - os, oc + es), dim=-1).flatten(-2)


def cache_reference(weights, a, positions, *, full, dtype, trace=None):
    """Compute the cache writes with the kernel's one BF16 rounding after K norm and RoPE."""
    kv = (a.double() @ weights["qkvg"][1024:1280].double().T).bfloat16().double()
    k, v = (x.reshape(-1, 2, 64) for x in kv.split(128, dim=-1))
    k = rms(k, 1e-5)
    if not full:
        k = rotary(k, weights["cos_sin"][positions].double().unsqueeze(1), stock_rounding=False)
    if trace is not None:
        trace.update(k_before_rounding=k, v_before_rounding=v)
    return tuple(x.bfloat16().float().clamp(-448, 448).to(dtype).view(torch.uint8) for x in (k, v))


def rank_gather(x):
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, x.contiguous())
    return parts


def rank_sum(x):
    parts = rank_gather(x)
    total = torch.zeros_like(x, dtype=torch.float32)
    for part in parts:
        total.add_(part)
    return total


def rms_gate(path, residual, alpha, beta):
    return torch.addcmul(alpha * residual, rms(path, 1e-8).bfloat16().float(), beta)


def mxfp4_roundtrip(x):
    """Emulate the source's per-32 scaling and E2M1 round-to-nearest-even."""
    groups = x.bfloat16().float().reshape(-1, 32)
    peak = groups.abs().amax(dim=1)
    exponent = ((peak.view(torch.int32) + 0x200000) & 0x7F800000) >> 23
    scale = torch.exp2((exponent - 2).clamp(0, 254).float() - 127)
    scale = torch.where(peak == 0, 1.0, scale)[:, None]
    magnitudes = groups.abs() / scale
    levels = groups.new_tensor(FP4_VALUES)
    midpoints = (levels[1:] + levels[:-1]) * 0.5
    bucket = torch.bucketize(magnitudes, midpoints)
    # A midpoint belongs to the even code. bucketize returns its lower code.
    upper = bucket.clamp(max=len(FP4_VALUES) - 2)
    tie_up = (bucket % 2 == 1) & (magnitudes == midpoints[upper])
    rounded = levels[bucket + tie_up.to(bucket.dtype)].copysign(groups)
    return (rounded * scale).reshape(x.shape)


def attention(weights, a, lengths, slots, page_table, k_cache, v_cache, *, full, window, trace=None,
              stock_rounding=True):
    # The independent check uses the same projection precision as cache_reference.
    # FP32 accumulation can move the BF16 projection across an FP8 cache rounding boundary.
    projection_dtype = torch.float32 if stock_rounding else torch.float64
    projection = (a.to(projection_dtype) @ weights["qkvg"].to(projection_dtype).T).bfloat16().float()
    q, k, v, gate = projection.split((1024, 128, 128, 1024), dim=-1)
    queries = []
    keys = []
    values = []
    for row, length in enumerate(lengths):
        position = length - 1
        q_heads = rms(q[row].reshape(16, 64), 1e-5)
        k_heads = rms(k[row].reshape(2, 64), 1e-5)
        if stock_rounding:
            q_heads, k_heads = q_heads.bfloat16().float(), k_heads.bfloat16().float()
        q_heads = q_heads * Q_GAIN
        if not full:
            cos_sin = weights["cos_sin"][position]
            q_heads = rotary(q_heads, cos_sin, stock_rounding=stock_rounding)
            k_heads = rotary(k_heads, cos_sin, stock_rounding=stock_rounding)
        queries.append(q_heads.bfloat16().float().reshape(2, 8, 64))
        keys.append(k_heads.bfloat16().float().clamp(-448, 448).to(k_cache.dtype).view(torch.uint8))
        values.append(v[row].reshape(2, 64).clamp(-448, 448).to(v_cache.dtype).view(torch.uint8))
    # Write the step's keys first: a verify row also attends to the earlier rows of its request.
    slots = slots.long()
    k_cache.view(torch.uint8)[slots] = torch.stack(keys)
    v_cache.view(torch.uint8)[slots] = torch.stack(values)
    rows = []
    raw = []
    for row, length in enumerate(lengths):
        first = 0 if full else max(0, length - window)
        index = torch.arange(first, length, device=a.device)
        cached_slots = page_table[row, index // PAGE_SIZE].long() * PAGE_SIZE + index % PAGE_SIZE
        # Index through bytes because GPU advanced indexing support for FP8 varies by PyTorch build.
        all_k = k_cache.view(torch.uint8)[cached_slots].view(k_cache.dtype).float().transpose(0, 1)
        all_v = v_cache.view(torch.uint8)[cached_slots].view(v_cache.dtype).float().transpose(0, 1)
        probabilities = (queries[row] @ all_k.transpose(1, 2) * 0.125).softmax(dim=-1).bfloat16().float()
        out = (probabilities @ all_v).reshape(16, 64).bfloat16().float()
        raw.append(out.bfloat16())
        gate_heads = gate[row].reshape(16, 64).sigmoid()
        rows.append((rms(out, 1e-5) * gate_heads).flatten().bfloat16())
    if trace is not None:
        trace["attention"] = torch.stack(raw)
    return torch.stack(rows)


def expert_paths(weights, x, ids):
    """Compute this rank's down-projection partials for the selected expert paths."""
    partial = torch.empty((*ids.shape, x.shape[-1]), dtype=torch.bfloat16, device=x.device)
    positions = {}
    for row, picks in enumerate(ids.tolist()):
        for route, expert in enumerate(picks):
            positions.setdefault(expert, []).append((row, route))
    for expert, picks in positions.items():
        rows, routes = zip(*picks)
        up_weight = dequantize_mxfp4(weights["w13"][expert], weights["s13"][expert])
        down_weight = dequantize_mxfp4(weights["w2"][expert], weights["s2"][expert])
        gate, up = (x[list(rows)] @ up_weight.T).chunk(2, dim=-1)
        intermediate = mxfp4_roundtrip(F.silu(gate) * up)
        partial[list(rows), list(routes)] = (intermediate @ down_weight.T).bfloat16()
    return partial


def moe_input_reference(weights, h1, *, rank):
    width = h1.shape[-1] // dist.get_world_size()
    owned = slice(rank * width, (rank + 1) * width)
    local = (rms(h1, 1e-5)[:, owned] * weights["pre_gain"]).bfloat16()
    return torch.cat(rank_gather(local), dim=-1)


def pool_reference(weights, pre_moe):
    pool_local = (pre_moe.float() @ weights["pool"].float().T).bfloat16()
    return torch.cat(rank_gather(pool_local), dim=-1)


def pool_accumulation_reference(pre_moe, weight, observed):
    """Return the FP64 pool result and a per-element rounding allowance."""
    a, b = pre_moe.double(), weight.double()
    exact = a @ b.T
    # FP32 dot error is gamma_K * sum_i |a_i * b_i|, where
    # gamma_K = K*u/(1-K*u) and u = 2^-24. Add half of one BF16
    # spacing at the stored output to allow its final round-to-nearest.
    ku = a.shape[-1] * 2.0**-24
    accumulation = (ku / (1 - ku)) * (a.abs() @ b.abs().T)
    magnitude = observed.double().abs().clamp_min(torch.finfo(torch.bfloat16).tiny)
    bf16_half_step = torch.exp2(magnitude.log2().floor() - 8)
    return exact, accumulation + bf16_half_step


def expert_reference(weights, pooled, ids):
    x = mxfp4_roundtrip(rms(pooled.float(), 1e-5) * weights["pre_exp_gain"])
    return rank_sum(expert_paths(weights, x, ids)).bfloat16().float()


def ffn_half(weights, h1, ids, route_weights, *, rank, trace=None):
    """Run the FFN from an independently supplied post-attention residual."""
    pooled = pool_reference(weights, moe_input_reference(weights, h1, rank=rank))
    experts = expert_reference(weights, pooled, ids)
    if trace is not None:
        trace.update(pooled=pooled, experts=experts)
    return ffn_tail(weights, h1, experts, route_weights)


def ffn_tail(weights, h1, experts, route_weights):
    """Run the expert combine and boundary from supplied expert outputs."""
    gains = torch.cat(rank_gather(weights["pen_gain"]))
    scaled = (experts * gains).bfloat16().float()
    combined = (rms(scaled, 1e-8) * route_weights[..., None]).sum(dim=1).bfloat16()

    p_local = (combined.float() @ weights["post"].float().T).bfloat16()
    p = torch.cat(rank_gather(p_local), dim=-1).float()
    y = (p * weights["post_gain"]).bfloat16().float()
    alpha = torch.cat(rank_gather(weights["alpha2"]))
    h_out = rms_gate(y, h1, alpha, weights["beta2"])
    a_out = (rms(h_out, 1e-5) * weights["in_gain"]).bfloat16()
    return h_out, a_out


def attention_residual(weights, z, h, *, rank):
    """Apply output projection and the residual gate to supplied gated heads."""
    width = h.shape[-1] // dist.get_world_size()
    owned = slice(rank * width, (rank + 1) * width)
    partial = (z.float() @ weights["o"].float().T).bfloat16()
    projected = rank_sum(partial).bfloat16().float()
    normed = rms(projected, 1e-8).bfloat16().float()
    return torch.addcmul(weights["alpha1"] * h[:, owned], weights["beta1"], normed[:, owned])


def route_reference(weights, h1, *, rank, round_input):
    width = h1.shape[-1] // dist.get_world_size()
    owned = slice(rank * width, (rank + 1) * width)
    weighted = rms(h1, 1e-5)[:, owned] * weights["pre_gain"]
    if round_input:
        weighted = weighted.bfloat16().float()
    logits = rank_sum(weighted @ weights["router"].T)
    scores = torch.sigmoid(logits * ROUTER_SCALE)
    # Stable descending order implements the kernel's lowest-ID tie break.
    ids = torch.argsort(scores + weights["router_bias"], dim=-1, descending=True, stable=True)[:, :TOP_K]
    selected = scores.gather(1, ids)
    return ids, selected / (selected.sum(dim=-1, keepdim=True) + 1e-15)


@torch.no_grad()
def layer_reference(weights, h, a, lengths, slots, page_table, k_cache, v_cache, *, rank, full, trace=None,
                    window=WINDOW):
    """Return output rows and routing IDs, writing the expected FP8 cache rows."""
    z = attention(weights, a, lengths, slots, page_table, k_cache, v_cache, full=full, window=window, trace=trace)
    h1_local = attention_residual(weights, z, h, rank=rank)
    h1 = torch.cat(rank_gather(h1_local), dim=-1)
    ids, route_weights = route_reference(weights, h1, rank=rank, round_input=True)
    if trace is not None:
        trace.update(z=z, hp=h1_local, route_weights=route_weights)
    h_out, a_out = ffn_half(weights, h1, ids, route_weights, rank=rank)
    return h_out, a_out, ids
