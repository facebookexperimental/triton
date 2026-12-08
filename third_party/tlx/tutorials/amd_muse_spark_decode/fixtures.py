"""Seeded logical weight shards and paged one-token batches."""

import math
from dataclasses import dataclass, replace

import torch

from .experts import slice_shapes
from .packing import LayerWeights
from .runtime import PAGE_SIZE, WINDOW

WORLD = 8
HIDDEN = 8192
POOLED = 4096
OWNED = HIDDEN // WORLD


@dataclass
class Batch:
    h: torch.Tensor
    h_owned: torch.Tensor
    a: torch.Tensor
    seq_len: torch.Tensor
    lengths: tuple[int, ...]
    slots: torch.Tensor
    page_table: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor


def rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def logical_weights(device, rank, seed, max_context):
    shard = rng(device, seed + rank + 1)
    shared = rng(device, seed)

    def normal(shape, scale, *, dtype=torch.float32, generator=shard):
        x = torch.randn(shape, generator=generator, device=device)
        return (x * scale).to(dtype)

    def matrix(n, k):
        return normal((n, k), 1 / math.sqrt(k), dtype=torch.bfloat16)

    def gain(size, base=1.0, generator=shard):
        return base + normal((size, ), 0.04, generator=generator)

    position = torch.arange(max_context, device=device, dtype=torch.float32)
    inverse_frequency = 10000.0**(-torch.arange(32, device=device, dtype=torch.float32) / 32)
    angle = position[:, None] * inverse_frequency
    weights = dict(
        qkvg=matrix(2304, HIDDEN),
        o=matrix(HIDDEN, 1024),
        alpha1=gain(OWNED, 0.7),
        beta1=gain(OWNED, 0.5),
        pre_gain=gain(OWNED),
        router=normal((256, OWNED), 1 / math.sqrt(HIDDEN)),
        router_bias=normal((256, ), 0.045, generator=shared),
        pool=matrix(POOLED // WORLD, HIDDEN),
        pre_exp_gain=gain(POOLED, generator=shared),
        pen_gain=gain(POOLED // WORLD),
        post=matrix(OWNED, POOLED),
        post_gain=gain(HIDDEN, generator=shared),
        alpha2=gain(OWNED, 0.7),
        beta2=gain(HIDDEN, 0.5, generator=shared),
        in_gain=gain(HIDDEN, generator=shared),
        cos_sin=torch.cat((angle.cos(), angle.sin()), dim=-1),
    )
    for name, shape in slice_shapes(WORLD).items():
        if name.startswith("w"):
            low, high = 0, 256
        else:
            # Uniform E2M1 codes with E8M0 exponents -9, -8 and -7 have
            # RMS 0.0151, close to 1 / sqrt(4096) for both expert projections.
            low, high = 118, 121
        weights[name] = torch.randint(low, high, shape, dtype=torch.uint8, device=device, generator=shard)
    return weights


def make_batch(device, rank, lengths, seed):
    rows = len(lengths)
    shared, shard = rng(device, seed), rng(device, seed + rank + 1)
    h = torch.randn((rows, HIDDEN), device=device, generator=shared)
    h_owned = h[:, rank * OWNED:(rank + 1) * OWNED].contiguous()
    a = (h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-5)).bfloat16()
    max_pages = (max(lengths) + PAGE_SIZE - 1) // PAGE_SIZE
    table_stride = ((max_pages + 15) // 16) * 16
    ids = torch.arange(rows * max_pages, device=device, dtype=torch.int32)
    pages = ids.flip(0).reshape(rows, max_pages)
    table = torch.empty((rows, table_stride), device=device, dtype=torch.int32)
    table[:, :max_pages] = pages
    table[:, max_pages:] = pages[:, -1:]
    seq_len = torch.tensor(lengths, dtype=torch.int32, device=device)
    pos = seq_len - 1
    slots = table[torch.arange(rows, device=device), pos.long() // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
    shape = (rows * max_pages * PAGE_SIZE, 2, 64)
    k, v = (torch.randn(shape, device=device, generator=shard).to(torch.float8_e4m3fn) for _ in range(2))
    return Batch(h, h_owned, a, seq_len, lengths, slots, table, k, v)


def make_verify_batch(device, rank, request_lengths, q_len, seed):
    """Rows of DFlash2 verify requests: each request's ``q_len`` rows end at its length and share its pages."""
    lengths = tuple(n - q_len + 1 + j for n in request_lengths for j in range(q_len))
    batch = make_batch(device, rank, lengths, seed)
    table = batch.page_table[::q_len].repeat_interleave(q_len, dim=0)
    pos = batch.seq_len - 1
    slots = table[torch.arange(len(lengths), device=device), pos.long() // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
    return replace(batch, page_table=table, slots=slots)


def mark_sliding_window_edges(batch):
    """Make adding or dropping the first key visible in the attention output."""
    device = batch.k_cache.device
    expired = torch.tensor(448.0, device=device).to(batch.k_cache.dtype).view(torch.uint8)
    signs = torch.arange(64, device=device).remainder(2) * 2 - 1
    edge = (32.0 * signs).to(batch.v_cache.dtype).view(torch.uint8)
    k = batch.k_cache.view(torch.uint8)
    v = batch.v_cache.view(torch.uint8)
    for row, length in enumerate(batch.lengths):
        first = length - WINDOW
        if first <= 0:
            continue
        positions = torch.tensor((first - 1, first), device=device)
        stale_slot, first_slot = batch.page_table[row, positions // PAGE_SIZE] * PAGE_SIZE + positions % PAGE_SIZE
        k[stale_slot] = expired
        v[stale_slot] = expired
        v[first_slot] = edge


def pack(weights):
    return LayerWeights.prepare(**weights)
