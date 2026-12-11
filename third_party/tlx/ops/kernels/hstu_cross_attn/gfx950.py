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
"""gfx950 HSTU cross attention -- the ``tlx.ops.hstu_cross_attn`` backend.

Promoted from ``tutorials/hstu_cross_attn`` together with the optimizations
made to the kernel after that snapshot:

  - longest-KV-first launch order and the XCD regroup gate;
  - KV address arithmetic hoisted out of the KV loop;
  - 16-byte direct-to-LDS K/V loads for the shared-KV HEAD_DIM=128 path.

The softmax rescales lazily (`_forward_softmax_lazy`) only for BF16 outside
causal attention, on the double-buffered paths. On gfx950
a packed-FP32 subtract can read a wrong operand while another wave on the same
SIMD runs ``v_mfma_f32_16x16x32_f16``, producing NaN/Inf rows at two waves per
SIMD; the lazy BF16 kernels issue neither, folding the subtract into a packed
FMA.

The custom ops live in the ``tlx`` namespace, the environment knobs are
prefixed ``TLX_HSTU_CROSS_ATTN_``. ``space="curated"`` (the default) autotunes
the forward over a short config list for head dims that have one
(``_FWD_CURATED_BY_HEAD_DIM``) and over the whole 144-config grid otherwise;
``space="full"`` always tunes the grid, and ``space="smoke"`` runs one config
per kernel for correctness tests.

Design notes on the forward follow.

The kernel derives from the Triton HSTU cross attention
(``tutorials/hstu_cross_attn/triton_bw_cross_attention.py``) as a forward-only,
TMA-free copy, with the KV load path staged through LDS as in the TLX HSTU
self attention:

  - **K and V are staged through LDS.** `lds_k` / `lds_v` are
    `tlx.local_alloc`'d once outside the KV loop; each block runs
    `tlx.async_load` -> `async_load_commit_group` -> `async_load_wait_group(0)`
    -> `tlx.local_load`. Both copies go into one async group, so their global
    latencies overlap instead of being paid back to back.
  - **K is transposed in LDS.** It is fetched row-major `(BLOCK_N, HEAD_DIM)`
    and transposed with `tlx.local_trans`, a metadata-only view, replacing the
    register-level `tl.trans(k)`. The source already read K contiguously, so
    what LDS buys here is the register round trip, not the access pattern.
  - **XCD remapping.** The grid becomes 1-D
    (`cdiv(max_q_len, BLOCK_M) * Z * H`) and, when there are at least 8
    (sequence, head) pairs per XCD, `remap_xcd` regroups tiles so they
    are contiguous within each of the 8 XCDs instead of round-robin across
    them. With fewer pairs the round-robin order is kept, since grouping
    whole sequences per XCD then leaves XCDs idle. Adds a `MAX_Q_LEN`
    runtime arg for the in-kernel tile count, and
    moves the program-id decode out of `_compute_offsets`, which now takes
    `off_z` / `off_h` as arguments.
  - **Empty tiles skipped** (`SKIP_EMPTY_TILES`). Without it, every sequence
    gets as many q tiles as the longest one, so shorter sequences launch
    workgroups with no q rows, and these empty workgroups leave some CUs
    short of work. With it, workgroups are assigned only to tiles that hold
    q rows: each workgroup reads `seq_offsets_q`, computes the number of
    tiles of every sequence and their prefix sum, and from that finds its
    sequence and tile. The grid is sized from host sizes and can be larger
    than the number of nonempty tiles; the extra workgroups exit. Up to 17%
    faster on the training shapes (Z=1024, q lengths 2..2 x targets).

The main-loop and last-block bodies, which the source repeated inline, are
merged into one `_tlx_gfx950_cross_attn_fwd_one_block` taking a `MASKED`
constexpr. They differed only in the bounds mask, and the staging sequence
would otherwise have been written twice. The masked and unmasked forms are
numerically identical to the source's two bodies: for softmax the source set
invalid entries to `-inf` before scaling by `alpha` where
`forward_softmax_activation_scaled_alpha` scales first and masks second, and
for silu it zeroed `qk` before scaling where the helper zeroes `alpha` -- both
land on the same value.

`TRANS` is dropped, along with `forward_valid_mask_trans`,
`forward_epilogue_trans` and `forward_softmax_activation_trans_scaled_alpha`.
All 144 configs in the AMD list set it False, so `TRANS=True` was unreachable
on gfx950, and staging it would have meant a second copy of the load sequence
for a path nothing selects. `SHARED_KV` and `IS_DYNAMIC` are kept.

Under `SHARED_KV` the tile is staged once and read back through both
orientations, so the KV loop issues one `async_load` per block instead of two.
Layout inference cannot give a single `local_alloc` both a `tlx.local_trans`'d
and an untransposed consumer -- it widens the two to `UNKNOWN` and
`TlxPropagateLayout` then fails the module -- so the layout is pinned
explicitly, which skips inference. A padded layout at `(128, 16)` is what makes
the pair cheap; the choice is not smooth, and `(128, 4)` is 100% slower while
intervals below 128 fail to lower at all.

Halving the fetches is not where most of the win is. What the single fetch buys
is the room to double-buffer: the KV loop keeps two staged tiles and issues the
fetch for block i+1 before block i's dots, so the global latency overlaps the
MFMA chain instead of serialising behind it. Single-buffering cannot do that
here, because under `SHARED_KV` the PV dot reads the same buffer as the QK dot,
so the tile stays live to the end of the block and `async_load_wait_group(0)`
has to drain before the next fetch can start. The two buffers put LDS back to
what the distinct-K/V path already used, so this is not a new occupancy cost.

Double-buffering needs a workgroup barrier per iteration, and it is
load-bearing rather than defensive: iteration i+1 fetches into the buffer
iteration i has just finished reading, and waves within the workgroup are free
to skew, so without the rendezvous a fast wave can overwrite a tile a slow wave
is still consuming. The tail is drained with an explicit
`async_load_wait_group(0)` before buffer 0 is reused for the masked last block,
so the unconsumed prefetch cannot land on top of it.

The pin is gated on `SHARED_KV` because it is a cost on its own: forcing it
with distinct K and V, where each buffer would otherwise get its own inferred
layout, measures ~3% slower. Reusing the tile is worth more than that, so the
two together are a net win -- see the test plan.

Output is no longer bit-identical to the upstream kernel, and cannot be:
`local_trans` changes the MFMA operand layout, which changes the accumulation
order.
"""

import functools
import os
from typing import List, Optional, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl

# @manual=//triton:triton
import triton.language.extra.tlx as tlx
from triton.language.extra.libdevice import fast_dividef
from . import _util
from ._forward_shared_kv import BLOCK_M as SHARED_KV_BLOCK_M, shared_kv_fwd, shared_kv_supported
from ._forward_stream_k import stream_k_fwd, stream_k_supported
from ..flash_attn.gfx950 import LAZY_RESCALE_THRESHOLD
from ..hstu_attn._util import fast_silu, forward_softmax_activation_scaled_alpha
from ._util import (
    _space_autotune,
    autotune_max_seq_len,
    forward_custom_vars,
    forward_epilogue,
    forward_softmax_common_preprocess,
    forward_valid_mask,
    maybe_register_custom_op,
    next_power_of_2,
    switch_to_contiguous_if_needed,
    target_common_preprocess,
    uih_common_preprocess,
)
from .gfx950_bwd import _tlx_gfx950_cross_attn_bwd_impl, _validate_backward_variant

# MI300X/MI350X expose 8 XCDs; round-robin pid assignment across them hurts L2
# reuse, so tiles are re-grouped to be contiguous within an XCD.
NUM_XCDS: tl.constexpr = tl.constexpr(8)
# Grouping hands each XCD whole (sequence, head) pairs, so with few pairs one
# long sequence sets the time for its XCD while the others idle. Measured on
# MI350X: at Z*H <= 32 the regrouped grid is up to 2.3x slower than the
# round-robin one, at Z*H >= 64 it is up to 1.45x faster.
MIN_PAIRS_PER_XCD_FOR_REMAP: tl.constexpr = tl.constexpr(8)

# `autotune_max_seq_len` is the wrong quantizer for the q-length autotune key:
# its runtime path is `prev_power_of_2`, which rounds *down* and so merges
# max_q_len=160 into the same entry as 128 -- the config tuned for 128 then
# tiles 160 badly. Its static path rounds up, but into KV-sized buckets
# (1024+), which collapses every target count into one entry.
#
# 32 is the smallest BLOCK_M in `get_fwd_triton_spec_configs`, and rounding up
# to a multiple of it leaves `cdiv(max_q_len, BLOCK_M)` unchanged for every
# BLOCK_M in the sweep -- so the bucket never merges two lengths that tile
# differently.
AUTOTUNE_Q_LEN_GRANULARITY: int = 32

# Forwards that `stream_k_supported` accepts (non-causal, untruncated, head dim 128, at most 64
# sequences, all or no softmax heads) take the persistent stream-K kernel in `_forward_stream_k`; "0" keeps them
# on the tiled kernel. For benchmarking and A/B tests.
STREAM_K_ENV: str = "TLX_HSTU_CROSS_ATTN_STREAM_K"
# Shared-K/V route: "1" (default) picks by `_shared_kv_route`, "0" forces the 4-wave kernel, "force" the 8-wave one.
SHARED_KV_8W_ENV: str = "TLX_HSTU_CROSS_ATTN_SHARED_KV_8W"
# 4-wave below `MIN_MEAN_Q_ROWS`, 8-wave from `MIN_TILE_FILL`, otherwise time both and keep the faster.
ROUTE_4W, ROUTE_8W, ROUTE_TIMED = "4w", "8w", "timed"
# Mean q rows per sequence.
MIN_MEAN_Q_ROWS = 176
# Fill of the 256-row tiles: total_q / (Z * max_q_len rounded up to 256).
MIN_TILE_FILL = 0.95


class _TimedRoutes:
    """`ROUTE_4W` or `ROUTE_8W` per key of a timed shared-K/V forward. `cache` is cleared like an autotuner's."""

    def __init__(self):
        self.cache = {}


_SHARED_KV_ROUTES = _TimedRoutes()


def _shared_kv_route(total_q: int, Z: int, max_q_len: int) -> str:
    """Determine which kernel runs a shared-K/V forward, from host sizes only (no copy of the offsets).

    - Checks whether the mean q rows per sequence (total_q / Z) is below `MIN_MEAN_Q_ROWS`: then `ROUTE_4W`.
    - Checks whether the 256-row tiles are at least `MIN_TILE_FILL` full, with every sequence counted at max_q_len
      tiles (total_q / (Z * tiles of max_q_len * 256)): then `ROUTE_8W`.
    - Otherwise `ROUTE_TIMED`: the caller times both kernels."""
    if total_q < MIN_MEAN_Q_ROWS * Z:
        return ROUTE_4W
    if total_q >= MIN_TILE_FILL * Z * triton.cdiv(max_q_len, SHARED_KV_BLOCK_M) * SHARED_KV_BLOCK_M:
        return ROUTE_8W
    return ROUTE_TIMED


def _timed_shared_kv_route(key, four_wave, eight_wave) -> str:
    """The faster of the launches `four_wave` and `eight_wave`, timed once per `key` with the 4-wave kernel's
    autotune benchmarker and after its own tuning, so the 8-wave kernel meets the 4-wave kernel's best config. The
    smoke space times nothing and stays on the 4-wave kernel."""
    route = _SHARED_KV_ROUTES.cache.get(key)
    if route is None:
        if _util._SPACE == "smoke":
            return ROUTE_4W
        four_wave()
        eight_wave()
        bench = _tlx_gfx950_cross_attn_fwd.select().do_bench
        four_wave_ms = bench(four_wave, quantiles=(0.5, 0.2, 0.8))[0]
        eight_wave_ms = bench(eight_wave, quantiles=(0.5, 0.2, 0.8))[0]
        route = _SHARED_KV_ROUTES.cache[key] = ROUTE_8W if eight_wave_ms < four_wave_ms else ROUTE_4W
    return route


# Below the XCD regroup threshold, launch the tiles of the longest-KV
# sequences first (longest-processing-time order): with ~3 waves of tiles of
# uneven length, launching in sequence order leaves CUs idle behind the long
# sequences at the end. Each program ranks the Z KV lengths itself, so the
# kernel signature is unchanged; needs Z <= SEQ_SORT_MAX_Z. Read once at import.
SEQ_SORT_MAX_Z: tl.constexpr = tl.constexpr(64)
# Only with ~2+ waves of programs, where the end-of-launch tail matters; on
# small launches the ranking is pure overhead (~2% on the production shape).
SEQ_SORT_MIN_PROGRAMS: tl.constexpr = tl.constexpr(512)
FWD_SORT_BY_KV: tl.constexpr = tl.constexpr(os.environ.get("TLX_HSTU_CROSS_ATTN_SORT_BY_KV", "1") == "1")

# With the XCD regroup on, number only the tiles that hold q rows (module docstring); "0" launches every sequence
# padded to max_q_len. Each workgroup reads all Z q offsets, so only up to SKIP_EMPTY_MAX_Z sequences.
SKIP_EMPTY_ENV: str = "TLX_HSTU_CROSS_ATTN_SKIP_EMPTY_TILES"
SKIP_EMPTY_MAX_Z: int = 2048


def _skips_empty_tiles(args) -> bool:
    """Whether this launch (config included) maps workgroups to nonempty q tiles only (`_q_tile_counts`).

    The host sets MAY_SKIP_EMPTY_TILES when some sequence is shorter than max_q_len. With this config's BLOCK_M,
    a sequence must also span more than one tile for a tile to be empty; with one tile per sequence, the mapping's
    prologue costs up to 6% for nothing."""
    return bool(args["MAY_SKIP_EMPTY_TILES"]) and triton.cdiv(args["MAX_Q_LEN"], args["BLOCK_M"]) > 1


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def remap_xcd(pid, GRID_MN, NUM_XCDS: tl.constexpr):
    pids_per_xcd = (GRID_MN + NUM_XCDS - 1) // NUM_XCDS
    # When GRID_MN is not divisible by NUM_XCDS, the first `tall_xcds` XCDs get
    # pids_per_xcd tiles and the rest get one fewer.
    tall_xcds = GRID_MN % NUM_XCDS
    tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
    xcd = pid % NUM_XCDS
    local_pid = pid // NUM_XCDS
    if xcd < tall_xcds:
        pid = xcd * pids_per_xcd + local_pid
    else:
        pid = (tall_xcds * pids_per_xcd + (xcd - tall_xcds) * (pids_per_xcd - 1) + local_pid)
    return pid


@triton.jit
def _seq_by_kv_rank(rank, Z, seq_offsets):
    """Index of the sequence with the `rank`-th longest KV (ties by index).

    One scalar pass over the Z lengths with a SEQ_SORT_MAX_Z-wide vector of
    ranks; a Z x Z comparison tile costs enough registers to slow the main
    loop of the register-tight configs.
    """
    idx = tl.arange(0, SEQ_SORT_MAX_Z)
    valid = idx < Z
    length = tl.load(seq_offsets + idx + 1, mask=valid, other=0) - tl.load(seq_offsets + idx, mask=valid, other=0)
    ranks = tl.zeros([SEQ_SORT_MAX_Z], dtype=tl.int32)
    for j in range(Z):
        length_j = tl.load(seq_offsets + j + 1) - tl.load(seq_offsets + j)
        ahead = (length_j > length) | ((length_j == length) & (j < idx))
        ranks += ahead.to(tl.int32)
    return tl.sum(tl.where(valid & (ranks == rank), idx, 0), axis=0)


@triton.jit
def _q_tile_counts(seq_offsets_q, Z, BLOCK_M: tl.constexpr, Z_PAD: tl.constexpr):
    """Compute, for each sequence, its number of q tiles (`tiles`) and the total q tiles of all sequences before it
    (`before`, a prefix sum). Sequence z owns the nonempty tiles before[z] to before[z] + tiles[z] - 1."""
    idx = tl.arange(0, Z_PAD)
    valid = idx < Z
    start = tl.load(seq_offsets_q + idx, mask=valid, other=0)
    end = tl.load(seq_offsets_q + idx + 1, mask=valid, other=0)
    tiles = tl.cdiv(end - start, BLOCK_M).to(tl.int32)
    return tiles, tl.cumsum(tiles, axis=0) - tiles


@triton.jit
def _locate_q_tile(tile, tiles, before, Z_PAD: tl.constexpr):
    """Find the sequence that owns nonempty tile `tile`, and the tile's index within that sequence.

    The sequence index is the number of sequences whose tiles all come before `tile`."""
    off_z = tl.sum((before + tiles <= tile).to(tl.int32), axis=0)
    first = tl.sum(tl.where(tl.arange(0, Z_PAD) == off_z, before, 0), axis=0)
    return off_z, tile - first


@triton.jit
def _compute_offsets(
    off_z,
    off_h,
    G,
    seq_offsets_q,
    seq_offsets,
    max_seq_len,
    TRUNCATE_METHOD: tl.constexpr,
):
    off_h_kv = off_h // G
    seq_start_kv = tl.load(seq_offsets + off_z)
    seq_end_kv = tl.load(seq_offsets + off_z + 1)
    seq_len_kv = (seq_end_kv - seq_start_kv).to(tl.int32)
    if TRUNCATE_METHOD != "none":
        truncated_len = tl.minimum(seq_len_kv, max_seq_len.to(tl.int32))
        # KEEP_LAST: skip early tokens; KEEP_FIRST: keep start unchanged
        if TRUNCATE_METHOD == "keep_last":
            seq_start_kv = seq_start_kv + (seq_len_kv - truncated_len)
        seq_len_kv = truncated_len
    seq_start_q = tl.load(seq_offsets_q + off_z).to(tl.int64)
    seq_end_q = tl.load(seq_offsets_q + off_z + 1)
    seq_len_q = (seq_end_q - seq_start_q).to(tl.int32)

    return (
        off_h_kv,
        seq_start_kv,
        seq_len_kv,
        seq_start_q,
        seq_len_q,
    )


@triton.jit
def _tlx_gfx950_cross_attn_fwd_issue_kv(
    start_n,
    seq_len_kv,
    offs_n_0,
    K_base,
    k_offs,
    stride_kn,
    buf,
    MASKED: tl.constexpr,
):
    """Issue the async fetch of one KV tile into `buf` and commit it as a group.

    `k_offs` is the tile-relative element offset, built once by the caller, so
    per tile only the scalar base advances instead of every lane recomputing
    its address.
    """
    k_ptrs = K_base + tl.cast(start_n, tl.int64) * stride_kn + k_offs
    if MASKED:
        tok = tlx.async_load(k_ptrs, buf, mask=(offs_n_0 < seq_len_kv - start_n)[:, None])
    else:
        tok = tlx.async_load(k_ptrs, buf)
    tlx.async_load_commit_group([tok])


@triton.jit
def _rescale_acc(acc, corr_2d):
    return acc * corr_2d


@triton.jit
def _forward_softmax_lazy(qk, scaled_alpha, valid_mask, m_i, acc, l_i, RESCALE_THRESHOLD: tl.constexpr):
    """Online softmax whose frame `m_i` only advances when the row max grows by more than `RESCALE_THRESHOLD`.

    Probabilities stay below 2**RESCALE_THRESHOLD, and a wave skips the acc rescale when none of its rows advance.
    `scaled_alpha` must be non-negative: the row max is taken before scaling.
    """
    m_ij = tl.max(tl.where(valid_mask, qk, -float("inf")), 1) * scaled_alpha
    advance = m_ij - m_i > RESCALE_THRESHOLD
    m_new = tl.where(advance, m_ij, m_i)
    act_qk = tl.math.exp2(tl.where(valid_mask, qk * scaled_alpha - m_new[:, None], -float("inf")))
    # One for rows that keep their frame, so a wave running the rescale for some of its rows leaves the rest exact.
    corr = tl.math.exp2(m_i - m_new)
    # The predicate is broadcast to the accumulator's shape: a row predicate does not get the accumulator's lane
    # ownership from layout propagation.
    acc = tlx.warp_predicate(tl.broadcast_to(advance[:, None], acc.shape), acc, _rescale_acc,
                             args=(tl.broadcast_to(corr[:, None], acc.shape), ))
    l_i = l_i * corr + tl.sum(act_qk, 1)
    return act_qk, acc, l_i, m_new


@triton.jit
def _tlx_gfx950_cross_attn_fwd_consume_kv(
    wait_tok,
    k_buf,
    v_buf,
    start_n,
    seq_len_q,
    seq_len_kv,
    offs_m,
    offs_n_0,
    q,
    acc,
    m_i,
    l_i,
    alpha,
    uih_len_q,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    LAZY_RESCALE: tl.constexpr = False,
    RESCALE_THRESHOLD: tl.constexpr = 0.0,
    SILU_EXPONENT: tl.constexpr = False,
):
    """Both dots for one KV tile.

    Under `SHARED_KV` the caller passes the same buffer as `k_buf` and `v_buf`,
    so the tile is read back through both orientations; on the distinct path
    they are the two separate staging buffers.
    """
    offs_n = offs_n_0 + start_n
    kt_local = tlx.local_trans(k_buf)
    k_dot_op = tlx.local_load(kt_local, token=wait_tok)

    qk = tl.dot(q, k_dot_op)

    if MASKED:
        valid_mask = forward_valid_mask(offs_m, offs_n, uih_len_q, seq_len_q, seq_len_kv, HAS_CAUSAL)
    elif HAS_CAUSAL:
        shifted_offs_m = offs_m + seq_len_kv - uih_len_q
        valid_mask = shifted_offs_m[:, None] >= offs_n[None, :]
    else:
        valid_mask = tl.full([BLOCK_M, BLOCK_N], 1, tl.int1)

    if IS_SOFTMAX:
        if LAZY_RESCALE:
            act_qk, acc, l_i, m_i = _forward_softmax_lazy(qk, alpha, valid_mask, m_i, acc, l_i, RESCALE_THRESHOLD)
        else:
            act_qk, acc, l_i, m_i = forward_softmax_activation_scaled_alpha(qk, alpha, valid_mask, m_i, acc, l_i)
    elif SILU_EXPONENT:
        # `alpha` is -log2(e) times the caller's, so s is the sigmoid's base-2 exponent and
        # silu = s * rcp(fma(exp2(s), -log2(e), -log2(e))): three VALU ops per score around the exp and the
        # reciprocal, where scaling, negating for the exp, adding 1 and multiplying back take four.
        s = qk * alpha
        act_qk = s * fast_dividef(1.0, tl.fma(tl.math.exp2(s), -1.4426950408889634, -1.4426950408889634))
        if MASKED or HAS_CAUSAL:
            act_qk = tl.where(valid_mask, act_qk, 0.0)
    else:
        masked_alpha = tl.where(valid_mask, alpha, 0.0)
        qk = qk * masked_alpha
        # pyrefly: ignore [bad-argument-type]
        act_qk = fast_silu(qk, MULT_BY_X=True)

    v = tlx.local_load(v_buf, token=wait_tok)
    act_qk = act_qk.to(v.dtype)
    acc = tl.dot(act_qk, v, acc)
    return acc, l_i, m_i


@triton.jit
def _tlx_gfx950_cross_attn_fwd_one_block(
    start_n,
    seq_len_q,
    seq_len_kv,
    offs_m,
    offs_n_0,
    q,
    K_base,
    V_base,
    k_offs,
    v_offs,
    stride_kn,
    stride_vn,
    lds_k,
    lds_v,
    acc,
    m_i,
    l_i,
    alpha,
    uih_len_q,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SHARED_KV: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    SILU_EXPONENT: tl.constexpr = False,
):
    start_n = tl.multiple_of(start_n, BLOCK_N)
    mask_n = offs_n_0 < seq_len_kv - start_n

    # K and V are copied straight into LDS instead of being read into registers
    # and handed to the MFMA from there. Unlike the self-attention kernel, the
    # global read this replaces was already contiguous -- the source fetches K row-major
    # and transposes in registers -- so what LDS buys here is the register-file
    # round trip and the `tl.trans`, not a strided access.
    #
    # Both copies go into one async group. V's address does not depend on the
    # QK dot, so issuing it here costs the block one global latency rather than
    # two. Only the LDS->register read of V is deferred to its use, to keep the
    # tile out of registers across the activation.
    k_ptrs = K_base + tl.cast(start_n, tl.int64) * stride_kn + k_offs
    k_local = tlx.local_view(lds_k, 0)
    v_local = tlx.local_view(lds_v, 0)
    if SHARED_KV:
        # V aliases K: fetch the tile once and read it back through two layouts.
        if MASKED:
            tok_k = tlx.async_load(k_ptrs, k_local, mask=mask_n[:, None])
        else:
            tok_k = tlx.async_load(k_ptrs, k_local)
        tlx.async_load_commit_group([tok_k])
    else:
        v_ptrs = V_base + tl.cast(start_n, tl.int64) * stride_vn + v_offs
        if MASKED:
            tok_k = tlx.async_load(k_ptrs, k_local, mask=mask_n[:, None])
            tok_v = tlx.async_load(v_ptrs, v_local, mask=mask_n[:, None])
        else:
            tok_k = tlx.async_load(k_ptrs, k_local)
            tok_v = tlx.async_load(v_ptrs, v_local)
        tlx.async_load_commit_group([tok_k, tok_v])
    # The wait token is threaded into both `local_load`s in the consumer below.
    # Without it AMD lowering keeps its own conservative producer-to-consumer
    # wait-count tracking on top of this explicit wait.
    # pyrefly: ignore [bad-argument-type]
    wait_tok = tlx.async_load_wait_group(0)
    if SHARED_KV:
        v_buf = k_local
    else:
        v_buf = v_local
    return _tlx_gfx950_cross_attn_fwd_consume_kv(
        wait_tok,
        k_local,
        v_buf,
        start_n,
        seq_len_q,
        seq_len_kv,
        offs_m,
        offs_n_0,
        q,
        acc,
        m_i,
        l_i,
        alpha,
        uih_len_q,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_SOFTMAX=IS_SOFTMAX,
        MASKED=MASKED,
        HAS_CAUSAL=HAS_CAUSAL,
        SILU_EXPONENT=SILU_EXPONENT,
    )


@triton.jit
def _tlx_gfx950_cross_attn_fwd_issue_distinct_kv(
    start_n,
    seq_len_kv,
    offs_n_0,
    K_base,
    V_base,
    k_offs,
    v_offs,
    stride_kn,
    stride_vn,
    k_buf,
    v_buf,
):
    # See _issue_kv: the tile-relative offsets are loop invariant.
    k_ptrs = K_base + tl.cast(start_n, tl.int64) * stride_kn + k_offs
    v_ptrs = V_base + tl.cast(start_n, tl.int64) * stride_vn + v_offs
    mask_n = (offs_n_0 < seq_len_kv - start_n)[:, None]
    tok_k = tlx.async_load(k_ptrs, k_buf, mask=mask_n)
    tok_v = tlx.async_load(v_ptrs, v_buf, mask=mask_n)
    tlx.async_load_commit_group([tok_k, tok_v])


@triton.jit
def _tlx_gfx950_cross_attn_fwd_distinct_step(
    start_n,
    seq_len_q,
    seq_len_kv,
    offs_m,
    offs_n_0,
    q,
    K_base,
    V_base,
    k_offs,
    v_offs,
    stride_kn,
    stride_vn,
    lds_k,
    lds_v,
    acc,
    m_i,
    l_i,
    alpha,
    uih_len_q,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    LAZY_RESCALE: tl.constexpr,
    RESCALE_THRESHOLD: tl.constexpr,
):
    """One unmasked block of the distinct-KV pipeline: prefetch block i+1 into the other slot, consume block i."""
    slot = (start_n // BLOCK_N) % 2
    _tlx_gfx950_cross_attn_fwd_issue_distinct_kv(
        start_n + BLOCK_N,
        seq_len_kv,
        offs_n_0,
        K_base,
        V_base,
        k_offs,
        v_offs,
        stride_kn,
        stride_vn,
        tlx.local_view(lds_k, 1 - slot),
        tlx.local_view(lds_v, 1 - slot),
    )
    wait_tok = tlx.async_load_wait_group(1)
    acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_consume_kv(
        wait_tok,
        tlx.local_view(lds_k, slot),
        tlx.local_view(lds_v, slot),
        start_n,
        seq_len_q,
        seq_len_kv,
        offs_m,
        offs_n_0,
        q,
        acc,
        m_i,
        l_i,
        alpha,
        uih_len_q,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_SOFTMAX=IS_SOFTMAX,
        MASKED=False,
        HAS_CAUSAL=HAS_CAUSAL,
        LAZY_RESCALE=LAZY_RESCALE,
        RESCALE_THRESHOLD=RESCALE_THRESHOLD,
        SILU_EXPONENT=not IS_SOFTMAX,
    )
    # Readers in every wave must finish before the next slot reuse.
    tl.debug_barrier()
    return acc, l_i, m_i


@triton.jit
def _tlx_gfx950_cross_attn_fwd_compute_distinct_pipeline(
    acc,
    alpha,
    q,
    K,
    V,
    offs_m,
    offs_n_0,
    off_h,
    off_h_kv,
    seq_start_kv,
    seq_len_kv,
    seq_start_q,
    seq_len_q,
    attn_scale,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_mm,
    m_i,
    l_i,
    M,
    start_m,
    uih_len_q,
    num_softmax_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SHARED_KV: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    LAZY_RESCALE: tl.constexpr,
    RESCALE_THRESHOLD: tl.constexpr,
):
    # Distinct-KV double-buffered pipeline covering both softmax and silu.
    # Called only when not SHARED_KV and NUM_STAGES >= 2 (see dispatcher).
    tl.static_assert(not SHARED_KV)
    if HAS_CAUSAL:
        high = start_m + BLOCK_M + seq_len_kv - uih_len_q
        high = tl.cdiv(min(high, seq_len_kv), BLOCK_N) * BLOCK_N
        last_block_start_n = tl.maximum(0, (tl.cdiv(high, BLOCK_N) - 1) * BLOCK_N)
    else:
        last_block_start_n = tl.maximum(0, (tl.cdiv(seq_len_kv, BLOCK_N) - 1) * BLOCK_N)
    if IS_SOFTMAX:
        alpha = alpha * 1.44269504
        if LAZY_RESCALE:
            # The lazy softmax takes the row max before scaling, so it needs a non-negative scale. Negating q
            # negates every score exactly.
            if alpha < 0:
                q = -q
                alpha = -alpha
    else:
        # The SiLU's base-2 exponent scale (`SILU_EXPONENT` in `_tlx_gfx950_cross_attn_fwd_consume_kv`).
        alpha = alpha * -1.4426950408889634
    if HAS_CAUSAL:
        # KV blocks wholly at or below every row's diagonal need no causal mask.
        unmasked_end = tl.minimum(
            tl.maximum(start_m + seq_len_kv - uih_len_q + 1, 0) // BLOCK_N * BLOCK_N, last_block_start_n)
    else:
        unmasked_end = last_block_start_n
    K_base = K + seq_start_kv.to(tl.int64) * stride_kn + off_h_kv * stride_kh
    V_base = V + seq_start_kv.to(tl.int64) * stride_vn + off_h_kv * stride_vh
    # Two physical slots, separately inferred per tensor. Selected by
    # NUM_STAGES >= 2 in the dispatcher; NUM_STAGES == 1 falls through to the
    # single-buffered _one_block path so stages=1/2 are not duplicates.
    lds_k = tlx.local_alloc((BLOCK_N, HEAD_DIM), tlx.dtype_of(K), 2)
    lds_v = tlx.local_alloc((BLOCK_N, BLOCK_D_V), tlx.dtype_of(V), 2)
    k_offs = offs_n_0[:, None] * stride_kn + tl.arange(0, HEAD_DIM)[None, :]
    v_offs = offs_n_0[:, None] * stride_vn + tl.arange(0, BLOCK_D_V)[None, :]
    _tlx_gfx950_cross_attn_fwd_issue_distinct_kv(
        0,
        seq_len_kv,
        offs_n_0,
        K_base,
        V_base,
        k_offs,
        v_offs,
        stride_kn,
        stride_vn,
        tlx.local_view(lds_k, 0),
        tlx.local_view(lds_v, 0),
    )
    for start_n in tl.range(0, unmasked_end, BLOCK_N):
        acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_distinct_step(
            start_n, seq_len_q, seq_len_kv, offs_m, offs_n_0, q, K_base, V_base, k_offs, v_offs, stride_kn, stride_vn,
            lds_k, lds_v, acc, m_i, l_i, alpha, uih_len_q, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, IS_SOFTMAX=IS_SOFTMAX,
            HAS_CAUSAL=False, LAZY_RESCALE=LAZY_RESCALE, RESCALE_THRESHOLD=RESCALE_THRESHOLD)
    if HAS_CAUSAL:
        for start_n in tl.range(unmasked_end, last_block_start_n, BLOCK_N):
            acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_distinct_step(
                start_n, seq_len_q, seq_len_kv, offs_m, offs_n_0, q, K_base, V_base, k_offs, v_offs, stride_kn,
                stride_vn, lds_k, lds_v, acc, m_i, l_i, alpha, uih_len_q, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                IS_SOFTMAX=IS_SOFTMAX, HAS_CAUSAL=True, LAZY_RESCALE=LAZY_RESCALE, RESCALE_THRESHOLD=RESCALE_THRESHOLD)
    last_slot = (last_block_start_n // BLOCK_N) % 2
    wait_tok = tlx.async_load_wait_group(0)
    acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_consume_kv(
        wait_tok,
        tlx.local_view(lds_k, last_slot),
        tlx.local_view(lds_v, last_slot),
        last_block_start_n,
        seq_len_q,
        seq_len_kv,
        offs_m,
        offs_n_0,
        q,
        acc,
        m_i,
        l_i,
        alpha,
        uih_len_q,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IS_SOFTMAX=IS_SOFTMAX,
        MASKED=True,
        HAS_CAUSAL=HAS_CAUSAL,
        LAZY_RESCALE=LAZY_RESCALE,
        RESCALE_THRESHOLD=RESCALE_THRESHOLD,
        SILU_EXPONENT=not IS_SOFTMAX,
    )
    if IS_SOFTMAX:
        # Same epilogue as _tlx_gfx950_cross_attn_fwd_compute: normalize by l_i
        # and publish M. m_i/l_i were threaded through _consume_kv above.
        acc = forward_epilogue(
            acc,
            l_i,
            m_i,
            offs_m,
            seq_start_q,
            stride_mm,
            seq_len_q,
            M,
            off_h,
            num_softmax_heads,
        )
        return acc
    # Preserve scalar attn_scale after fp32 PV reduction and before output cast.
    scale = tl.load(attn_scale).to(tl.float32)
    return acc * scale


@triton.jit
def _tlx_gfx950_cross_attn_fwd_compute(
    acc,
    alpha,
    q,
    K,
    V,
    offs_m,
    offs_n_0,
    off_h,
    off_h_kv,
    seq_start_kv,
    seq_len_kv,
    seq_start_q,
    seq_len_q,
    attn_scale,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_mm,
    m_i,
    l_i,
    M,
    start_m,
    uih_len_q,
    num_softmax_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SHARED_KV: tl.constexpr,
    IS_SOFTMAX: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    LAZY_RESCALE: tl.constexpr,
    RESCALE_THRESHOLD: tl.constexpr,
):
    # The runtime head branch compiles both specializations, even for zero heads.
    # Distinct-KV double buffering is selected by NUM_STAGES >= 2 so the
    # stages=1/2 autotune axis is not a duplicate; single-buffering keeps the
    # NUM_STAGES == 1 behavior for low-LDS configs.
    if not SHARED_KV:
        if NUM_STAGES >= 2:
            return _tlx_gfx950_cross_attn_fwd_compute_distinct_pipeline(
                acc,
                alpha,
                q,
                K,
                V,
                offs_m,
                offs_n_0,
                off_h,
                off_h_kv,
                seq_start_kv,
                seq_len_kv,
                seq_start_q,
                seq_len_q,
                attn_scale,
                stride_kn,
                stride_kh,
                stride_vn,
                stride_vh,
                stride_mm,
                m_i,
                l_i,
                M,
                start_m,
                uih_len_q,
                num_softmax_heads,
                HEAD_DIM,
                BLOCK_D_V,
                BLOCK_M,
                BLOCK_N,
                NUM_STAGES,
                SHARED_KV,
                IS_SOFTMAX,
                HAS_CAUSAL,
                LAZY_RESCALE,
                RESCALE_THRESHOLD,
            )
    if HAS_CAUSAL:
        high = start_m + BLOCK_M + seq_len_kv - uih_len_q
        high = tl.cdiv(min(high, seq_len_kv), BLOCK_N) * BLOCK_N
        last_block_start_n = tl.maximum(0, (tl.cdiv(high, BLOCK_N) - 1) * BLOCK_N)
    else:
        last_block_start_n = tl.maximum(0, (tl.cdiv(seq_len_kv, BLOCK_N) - 1) * BLOCK_N)
    if IS_SOFTMAX:
        alpha = alpha * 1.44269504
        if SHARED_KV:
            if LAZY_RESCALE:
                # The lazy softmax takes the row max before scaling, so it needs a non-negative scale. Negating q
                # negates every score exactly.
                if alpha < 0:
                    q = -q
                    alpha = -alpha
    else:
        # The SiLU's base-2 exponent scale (`SILU_EXPONENT` in `_tlx_gfx950_cross_attn_fwd_consume_kv`).
        alpha = alpha * -1.4426950408889634

    # Head- and sequence-offset the bases once; the per-block pointers below are
    # then a BLOCK_N stride off these. `tlx.async_load` takes a pointer tensor,
    # so the source's inline `(seq_start_kv + offs_n)` arithmetic is hoisted
    # rather than repeated per block.
    K_base = K + seq_start_kv.to(tl.int64) * stride_kn + off_h_kv * stride_kh
    V_base = V + seq_start_kv.to(tl.int64) * stride_vn + off_h_kv * stride_vh
    # Tile-relative element offsets, loop invariant: per KV tile only the
    # scalar base advances.
    k_offs = offs_n_0[:, None] * stride_kn + tl.arange(0, HEAD_DIM)[None, :]
    v_offs = offs_n_0[:, None] * stride_vn + tl.arange(0, BLOCK_D_V)[None, :]

    # LDS staging, reserved once outside the KV loop. Double-buffered under
    # SHARED_KV so the next tile's fetch can overlap the current tile's dots;
    # on the distinct path NUM_STAGES >= 2 takes the double-buffered pipeline
    # above, while NUM_STAGES == 1 stays single-buffered here.
    if SHARED_KV:
        # `lds_v` aliases `lds_k`, which is HEAD_DIM wide, so a narrower
        # BLOCK_D_V would hand the PV dot a wrong-width operand and corrupt
        # `acc` silently. The two cannot diverge today -- the wrapper
        # substitutes `v = k` before the launch, so DimV is DimQ -- but
        # nothing downstream enforces that, so fail at compile time if it
        # ever stops being true.
        tl.static_assert(BLOCK_D_V == HEAD_DIM)
        # V aliases K, so one buffer serves both dots. That means one
        # allocation read through two orientations, which layout inference
        # cannot reconcile, so the layout is pinned explicitly. The pin is
        # gated on SHARED_KV: with distinct K and V each buffer keeps its own
        # inferred layout, which is better for them.
        # The padding interval sets the width of the global->LDS copy: without
        # direct-to-LDS scatter, padding may only fall between whole wave
        # writes, so the copy is at most interval / 64 elements per lane.
        # Padding every 128 elements caps it at 4 bytes; every 512 allows
        # 16-byte copies (4x fewer loads and address ops per tile). The rows
        # are permuted (0, 16, 32, 48, 1, ...) as in tlx's gfx950 flash
        # attention: with identity rows the same 512-element padding measured
        # 10-25% slower, while this order matches the old layout's LDS bank
        # conflict counts for both the K^T and the V read of the buffer.
        if HEAD_DIM == 128:
            if BLOCK_N == 64:
                # pyrefly: ignore [missing-attribute]
                kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
                    [(512, 16)],
                    [
                        [0, 1],
                        [0, 2],
                        [0, 4],
                        [0, 8],
                        [0, 16],
                        [0, 32],
                        [0, 64],
                        [16, 0],
                        [32, 0],
                        [1, 0],
                        [2, 0],
                        [4, 0],
                        [8, 0],
                    ],
                    [BLOCK_N, HEAD_DIM],
                )
            else:
                tl.static_assert(BLOCK_N == 32)
                # pyrefly: ignore [missing-attribute]
                kv_layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(
                    [(512, 16)],
                    [
                        [0, 1],
                        [0, 2],
                        [0, 4],
                        [0, 8],
                        [0, 16],
                        [0, 32],
                        [0, 64],
                        [16, 0],
                        [8, 0],
                        [1, 0],
                        [2, 0],
                        [4, 0],
                    ],
                    [BLOCK_N, HEAD_DIM],
                )
        else:
            kv_layout: tl.constexpr = (
                # pyrefly: ignore [missing-attribute]
                tlx.padded_shared_layout_encoding.with_identity_for([(128, 16)], [BLOCK_N, HEAD_DIM], [1, 0]))
        lds_k = tlx.local_alloc(
            (BLOCK_N, HEAD_DIM),
            tlx.dtype_of(K),
            # pyrefly: ignore [bad-argument-type]
            2,
            # pyrefly: ignore [bad-argument-type]
            layout=kv_layout,
        )
        lds_v = lds_k
    else:
        # pyrefly: ignore [bad-argument-type]
        lds_k = tlx.local_alloc((BLOCK_N, HEAD_DIM), tlx.dtype_of(K), 1)
        # pyrefly: ignore [bad-argument-type]
        lds_v = tlx.local_alloc((BLOCK_N, BLOCK_D_V), tlx.dtype_of(V), 1)

    if SHARED_KV:
        # Double-buffered: the fetch for tile i+1 is issued before tile i's
        # dots, so the global latency overlaps the MFMAs instead of serialising
        # behind them. Single-buffering cannot do this -- under SHARED_KV the
        # PV dot reads the same buffer as the QK dot, so the tile is live until
        # late in the block.
        #
        # The barrier is load-bearing, not decorative. Iteration i+1
        # issues into the buffer iteration i just finished reading, and waves
        # in the workgroup are free to skew, so without the rendezvous a fast
        # wave can overwrite a tile a slow wave is still consuming.
        if last_block_start_n > 0:
            _tlx_gfx950_cross_attn_fwd_issue_kv(
                0,
                seq_len_kv,
                offs_n_0,
                K_base,
                k_offs,
                stride_kn,
                tlx.local_view(lds_k, 0),
                # pyrefly: ignore [bad-argument-type]
                MASKED=False,
            )
        for start_n in tl.range(0, last_block_start_n, BLOCK_N):
            tl.debug_barrier()
            slot = (start_n // BLOCK_N) % 2
            # The prefetch is unmasked, so it must never name the last block:
            # that tile can extend past `seq_len_kv` and the fetch would read
            # out of bounds. On the tail iteration re-fetch the current block
            # instead -- interior block starts are wholly inside `seq_len_kv`,
            # and the copy is discarded either way.
            nxt_is_interior = start_n + BLOCK_N < last_block_start_n
            nxt_start = tl.where(nxt_is_interior, start_n + BLOCK_N, start_n)
            _tlx_gfx950_cross_attn_fwd_issue_kv(
                nxt_start,
                seq_len_kv,
                offs_n_0,
                K_base,
                k_offs,
                stride_kn,
                tlx.local_view(lds_k, 1 - slot),
                # pyrefly: ignore [bad-argument-type]
                MASKED=False,
            )
            # One group (the prefetch just issued) may stay outstanding.
            # pyrefly: ignore [bad-argument-type]
            wait_tok = tlx.async_load_wait_group(1)
            acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_consume_kv(
                wait_tok,
                tlx.local_view(lds_k, slot),
                tlx.local_view(lds_k, slot),
                start_n,
                seq_len_q,
                seq_len_kv,
                offs_m,
                offs_n_0,
                q,
                acc,
                m_i,
                l_i,
                alpha,
                uih_len_q,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                IS_SOFTMAX=IS_SOFTMAX,
                # pyrefly: ignore [bad-argument-type]
                MASKED=False,
                HAS_CAUSAL=HAS_CAUSAL,
                LAZY_RESCALE=LAZY_RESCALE,
                RESCALE_THRESHOLD=RESCALE_THRESHOLD,
                SILU_EXPONENT=not IS_SOFTMAX,
            )

        # Drain the unconsumed tail prefetch before reusing buffer 0, so that
        # stale copy cannot land on top of the masked tile fetched below.
        # pyrefly: ignore [bad-argument-type]
        _ = tlx.async_load_wait_group(0)
        tl.debug_barrier()
        _tlx_gfx950_cross_attn_fwd_issue_kv(
            last_block_start_n,
            seq_len_kv,
            offs_n_0,
            K_base,
            k_offs,
            stride_kn,
            tlx.local_view(lds_k, 0),
            # pyrefly: ignore [bad-argument-type]
            MASKED=True,
        )
        # pyrefly: ignore [bad-argument-type]
        wait_tok = tlx.async_load_wait_group(0)
        acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_consume_kv(
            wait_tok,
            tlx.local_view(lds_k, 0),
            tlx.local_view(lds_k, 0),
            last_block_start_n,
            seq_len_q,
            seq_len_kv,
            offs_m,
            offs_n_0,
            q,
            acc,
            m_i,
            l_i,
            alpha,
            uih_len_q,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            IS_SOFTMAX=IS_SOFTMAX,
            # pyrefly: ignore [bad-argument-type]
            MASKED=True,
            HAS_CAUSAL=HAS_CAUSAL,
            LAZY_RESCALE=LAZY_RESCALE,
            RESCALE_THRESHOLD=RESCALE_THRESHOLD,
            SILU_EXPONENT=not IS_SOFTMAX,
        )
    else:
        # Main loop - no masking needed for non-last kv blocks
        for start_n in tl.range(0, last_block_start_n, BLOCK_N):
            acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_one_block(
                start_n=start_n,
                seq_len_q=seq_len_q,
                seq_len_kv=seq_len_kv,
                offs_m=offs_m,
                offs_n_0=offs_n_0,
                q=q,
                K_base=K_base,
                V_base=V_base,
                k_offs=k_offs,
                v_offs=v_offs,
                stride_kn=stride_kn,
                stride_vn=stride_vn,
                lds_k=lds_k,
                lds_v=lds_v,
                acc=acc,
                m_i=m_i,
                l_i=l_i,
                alpha=alpha,
                uih_len_q=uih_len_q,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                SHARED_KV=SHARED_KV,
                IS_SOFTMAX=IS_SOFTMAX,
                # pyrefly: ignore [bad-argument-type]
                MASKED=False,
                HAS_CAUSAL=HAS_CAUSAL,
                SILU_EXPONENT=not IS_SOFTMAX,
            )

        # Last kv block - needs masking for out-of-bounds elements;
        # q masking is not needed here because we mask when storing results.
        acc, l_i, m_i = _tlx_gfx950_cross_attn_fwd_one_block(
            start_n=last_block_start_n,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            offs_m=offs_m,
            offs_n_0=offs_n_0,
            q=q,
            K_base=K_base,
            V_base=V_base,
            k_offs=k_offs,
            v_offs=v_offs,
            stride_kn=stride_kn,
            stride_vn=stride_vn,
            lds_k=lds_k,
            lds_v=lds_v,
            acc=acc,
            m_i=m_i,
            l_i=l_i,
            alpha=alpha,
            uih_len_q=uih_len_q,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            SHARED_KV=SHARED_KV,
            IS_SOFTMAX=IS_SOFTMAX,
            # pyrefly: ignore [bad-argument-type]
            MASKED=True,
            HAS_CAUSAL=HAS_CAUSAL,
            SILU_EXPONENT=not IS_SOFTMAX,
        )

    # epilogue
    if IS_SOFTMAX:
        acc = forward_epilogue(
            acc,
            l_i,
            m_i,
            offs_m,
            seq_start_q,
            stride_mm,
            seq_len_q,
            M,
            off_h,
            num_softmax_heads,
        )
    else:
        scale = tl.load(attn_scale).to(tl.float32)
        acc = acc * scale
    return acc


@triton.jit
def _tlx_gfx950_cross_attn_fwd_inner(
    alpha,
    Z,
    Q,
    K,
    V,
    Out,
    seq_offsets_q,
    seq_offsets,
    max_seq_len,
    attn_scale,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_om,
    stride_oh,
    start_m,
    off_h,
    off_h_kv,
    seq_start_kv,
    seq_len_kv,
    seq_start_q,
    seq_len_q,
    M,
    stride_mm,
    uih_len_q,
    num_softmax_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,  #
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,  #
    BLOCK_N: tl.constexpr,  #
    NUM_STAGES: tl.constexpr,
    SHARED_KV: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    LAZY_RESCALE: tl.constexpr,
    RESCALE_THRESHOLD: tl.constexpr,
):
    # initialize offsets
    if start_m < seq_len_q:
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_n_0 = tl.arange(0, BLOCK_N)
        qo_offset_y_split = seq_start_q + start_m
        offs_qk_d = tl.arange(0, HEAD_DIM)
        q_ptrs = (Q + (qo_offset_y_split + tl.arange(0, BLOCK_M)).to(tl.int64)[:, None] * stride_qm +
                  (off_h * stride_qh + offs_qk_d)[None, :])
        lds_q = tlx.local_alloc((BLOCK_M, HEAD_DIM), tlx.dtype_of(Q), 1)
        tok_q = tlx.async_load(q_ptrs, tlx.local_view(lds_q, 0), mask=(offs_m < seq_len_q)[:, None], other=0.0)
        tlx.async_load_commit_group([tok_q])
        q = tlx.local_load(tlx.local_view(lds_q, 0), token=tlx.async_load_wait_group(0))
        m_i, l_i = forward_softmax_common_preprocess(off_h, num_softmax_heads, BLOCK_M)
        acc = tl.zeros([BLOCK_M, BLOCK_D_V], dtype=tl.float32)
        # when seq_len_kv is 0, we can skip computation but still needs to write acc to out
        # to avoid NaN.
        if seq_len_kv > 0:
            if off_h < num_softmax_heads:
                acc = _tlx_gfx950_cross_attn_fwd_compute(
                    acc,
                    alpha,
                    q,
                    K,
                    V,
                    offs_m,
                    offs_n_0,
                    off_h,
                    off_h_kv,
                    seq_start_kv,
                    seq_len_kv,
                    seq_start_q,
                    seq_len_q,
                    attn_scale,
                    stride_kn,
                    stride_kh,
                    stride_vn,
                    stride_vh,
                    stride_mm,
                    m_i,
                    l_i,
                    M,
                    start_m,
                    uih_len_q,
                    num_softmax_heads,
                    HEAD_DIM,
                    BLOCK_D_V,
                    BLOCK_M,
                    BLOCK_N,
                    NUM_STAGES,
                    SHARED_KV,
                    # pyrefly: ignore [bad-argument-type]
                    IS_SOFTMAX=True,
                    HAS_CAUSAL=HAS_CAUSAL,
                    LAZY_RESCALE=LAZY_RESCALE,
                    RESCALE_THRESHOLD=RESCALE_THRESHOLD,
                )
            else:
                acc = _tlx_gfx950_cross_attn_fwd_compute(
                    acc,
                    alpha,
                    q,
                    K,
                    V,
                    offs_m,
                    offs_n_0,
                    off_h,
                    off_h_kv,
                    seq_start_kv,
                    seq_len_kv,
                    seq_start_q,
                    seq_len_q,
                    attn_scale,
                    stride_kn,
                    stride_kh,
                    stride_vn,
                    stride_vh,
                    stride_mm,
                    m_i,
                    l_i,
                    M,
                    start_m,
                    uih_len_q,
                    num_softmax_heads,
                    HEAD_DIM,
                    BLOCK_D_V,
                    BLOCK_M,
                    BLOCK_N,
                    NUM_STAGES,
                    SHARED_KV,
                    # pyrefly: ignore [bad-argument-type]
                    IS_SOFTMAX=False,
                    HAS_CAUSAL=HAS_CAUSAL,
                    LAZY_RESCALE=False,
                    RESCALE_THRESHOLD=RESCALE_THRESHOLD,
                )
        off_o = Out + seq_start_q * stride_om + off_h * stride_oh
        offs_m = start_m + tl.arange(0, BLOCK_M)
        offs_v_d = tl.arange(0, BLOCK_D_V)
        out_ptrs = off_o + offs_m[:, None] * stride_om + offs_v_d[None, :]
        acc = acc.to(Out.dtype.element_ty)
        tl.store(out_ptrs, acc, mask=(offs_m < seq_len_q)[:, None])


def get_fwd_triton_spec_configs() -> List[triton.Config]:
    configs = []
    for BLOCK_M in [32, 64, 128]:
        for BLOCK_N in [32, 64]:
            for num_stages in [1, 2]:
                for num_warps in [4, 8]:
                    for matrix_instr_nonkdim in [16, 32]:
                        for waves_per_eu in [1, 2, 3]:
                            configs.append(
                                triton.Config(
                                    {
                                        "BLOCK_M": BLOCK_M,
                                        "BLOCK_N": BLOCK_N,
                                        "BLOCK_M1": BLOCK_M,
                                        "BLOCK_N1": BLOCK_N,
                                        "NUM_STAGES": num_stages,
                                        "NUM_STAGES1": num_stages,
                                        "matrix_instr_nonkdim": matrix_instr_nonkdim,
                                        "waves_per_eu": waves_per_eu,
                                        "IS_DYNAMIC": False,
                                    },
                                    num_stages=num_stages,
                                    num_warps=num_warps,
                                ))
    return configs


# Curated forward configs for head dims 64 and 128, picked from the 144-config
# grid below. On a MI350X run not used to pick them, the best of these eight was
# within 3.6% of the grid's best on every gfx950 focus shape (_shapes.py, all
# head dim 64 or 128), and within 2.7% on shapes outside that list (GQA, short
# q, other batches). At head dims 16, 32 and 256 they were up to 18% behind and
# each new shape wanted different configs, so those head dims tune the whole
# grid until they have shapes of their own to pick a list from. Fields: BLOCK_M, BLOCK_N, NUM_STAGES, matrix_instr_nonkdim,
# waves_per_eu, num_warps. test_autotune_drift.py re-checks them.
_FWD_CURATED = frozenset({
    (64, 64, 1, 16, 3, 4),
    (64, 64, 2, 16, 1, 4),
    (64, 64, 2, 16, 2, 4),
    (64, 64, 2, 16, 3, 4),
    (128, 32, 1, 16, 3, 4),
    (128, 64, 2, 16, 2, 4),
    (128, 64, 2, 32, 1, 4),
    (128, 64, 2, 32, 2, 4),
})
_FWD_CURATED_BY_HEAD_DIM = {64: _FWD_CURATED, 128: _FWD_CURATED}


def _fwd_config_key(c: triton.Config) -> tuple:
    return (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.num_stages, c.kwargs["matrix_instr_nonkdim"],
            c.kwargs["waves_per_eu"], c.num_warps)


def _fwd_curated_configs() -> List[triton.Config]:
    return [c for c in get_fwd_triton_spec_configs() if _fwd_config_key(c) in _FWD_CURATED]


def _prune_fwd_to_curated(configs, named_args, **kwargs):
    curated = _FWD_CURATED_BY_HEAD_DIM.get(kwargs["HEAD_DIM"])
    if curated is None:  # no curated list for this head dim: tune the whole grid
        return configs
    return [c for c in configs if _fwd_config_key(c) in curated]


def _fwd_smoke_configs() -> List[triton.Config]:
    return [
        c for c in get_fwd_triton_spec_configs()
        if c.kwargs["BLOCK_M"] == 64 and c.kwargs["BLOCK_N"] == 64 and c.num_stages == 1 and c.num_warps == 4
        and c.kwargs["matrix_instr_nonkdim"] == 16 and c.kwargs["waves_per_eu"] == 2
    ]


@_space_autotune(
    configs=get_fwd_triton_spec_configs(),
    smoke_configs=_fwd_smoke_configs(),
    curated_prune=_prune_fwd_to_curated,
    key=[
        "AUTOTUNE_Z",
        "HEAD_DIM",
        # max_q_len sets BLOCK_M's tiling and the grid, so a config tuned at one
        # target count is not transferable to another. Bucketed by
        # AUTOTUNE_Q_LEN_GRANULARITY, not autotune_max_seq_len -- see the note
        # on that constant.
        "AUTOTUNE_MAX_Q_LEN",
        "AUTOTUNE_MAX_SEQ_LEN",
        "num_softmax_heads",
        "MAY_SKIP_EMPTY_TILES",
    ],
)
@triton.heuristics({
    "SKIP_EMPTY_TILES": _skips_empty_tiles,
    "Z_PAD": lambda args: next_power_of_2(args["Z"]) if _skips_empty_tiles(args) else 1,
})
@triton.jit
def _tlx_gfx950_cross_attn_fwd(
    alpha,
    Z,
    H,
    G,
    Q,
    K,
    V,
    Out,
    seq_offsets_q,
    seq_offsets,
    max_seq_len,
    attn_scale,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_kh,
    stride_vn,
    stride_vh,
    stride_om,
    stride_oh,
    M,
    stride_mm,
    num_targets,
    MAX_Q_LEN,
    AUTOTUNE_Z,
    AUTOTUNE_MAX_Q_LEN,
    AUTOTUNE_MAX_SEQ_LEN,
    num_softmax_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,  #
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,  #
    BLOCK_N: tl.constexpr,  #
    BLOCK_M1: tl.constexpr,  #
    BLOCK_N1: tl.constexpr,  #
    NUM_STAGES: tl.constexpr,
    NUM_STAGES1: tl.constexpr,
    SHARED_KV: tl.constexpr,
    IS_DYNAMIC: tl.constexpr,
    TRUNCATE_METHOD: tl.constexpr,
    HAS_CAUSAL: tl.constexpr,
    HAS_NUM_TARGETS: tl.constexpr,
    # Lazily rescaled softmax on the distinct-KV double-buffered path; see `_forward_softmax_lazy`.
    LAZY_RESCALE: tl.constexpr,
    RESCALE_THRESHOLD: tl.constexpr,
    # Whether some tile can be empty, and the regroup is on; then `_skips_empty_tiles` sets the other two: number
    # only the nonempty tiles, the Z sequences' q offsets read as one Z_PAD-wide vector.
    MAY_SKIP_EMPTY_TILES: tl.constexpr,
    SKIP_EMPTY_TILES: tl.constexpr,
    Z_PAD: tl.constexpr,
):
    # 1-D grid so tiles can be regrouped per XCD. The 2-D (m_tile, Z*H) launch
    # this replaces hands consecutive tiles to different XCDs, which scatters
    # workgroups that share K/V across all 8 L2s.
    tpid = tl.program_id(0)
    if SKIP_EMPTY_TILES:
        tiles, before = _q_tile_counts(seq_offsets_q, Z, BLOCK_M, Z_PAD)
        num_programs = tl.sum(tiles, axis=0) * H
        if tpid >= num_programs:
            return
        tpid = remap_xcd(tpid, num_programs, NUM_XCDS)
        off_h = tpid % H
        off_z, tile = _locate_q_tile(tpid // H, tiles, before, Z_PAD)
        if HAS_CAUSAL:
            # Causal tiles grow with their q offset: launch each sequence's longest tiles first.
            tile = tl.sum(tl.where(tl.arange(0, Z_PAD) == off_z, tiles, 0), axis=0) - 1 - tile
        start_m = tile * BLOCK_M
    else:
        num_tiles = tl.cdiv(MAX_Q_LEN, BLOCK_M)
        if Z * H >= MIN_PAIRS_PER_XCD_FOR_REMAP * NUM_XCDS:
            tpid = remap_xcd(tpid, num_tiles * Z * H, NUM_XCDS)
        off_h = tpid % H
        off_nz = tpid // H
        tile = off_nz % num_tiles
        if HAS_CAUSAL:
            tile = num_tiles - 1 - tile
        start_m = tile * BLOCK_M
        off_z = off_nz // num_tiles
    if FWD_SORT_BY_KV:
        if Z * H < MIN_PAIRS_PER_XCD_FOR_REMAP * NUM_XCDS:
            if Z <= SEQ_SORT_MAX_Z:
                if tl.cdiv(MAX_Q_LEN, BLOCK_M) * Z * H >= SEQ_SORT_MIN_PROGRAMS:
                    off_z = _seq_by_kv_rank(off_z, Z, seq_offsets)
    (
        off_h_kv,
        seq_start_kv,
        seq_len_kv,
        seq_start_q,
        seq_len_q,
    ) = _compute_offsets(off_z, off_h, G, seq_offsets_q, seq_offsets, max_seq_len, TRUNCATE_METHOD)
    if HAS_CAUSAL:
        n_targets = target_common_preprocess(off_z, num_targets, HAS_NUM_TARGETS)
        uih_len_q = uih_common_preprocess(n_targets, seq_len_q, HAS_NUM_TARGETS)
    else:
        uih_len_q = seq_len_q
    # DO NOT merge IS_DYNAMIC into a compound boolean expression
    # (e.g. "if IS_DYNAMIC and condition:"). The Triton CC compiler
    # passes constexprs as i32 and cannot bitcast i32 to i1 for the
    # AND operator. Keeping IS_DYNAMIC as a standalone constexpr
    # branch allows dead-code elimination without the bitcast.
    if IS_DYNAMIC:
        if start_m + BLOCK_M1 >= seq_len_q:
            # Use the smaller (BLOCK_M1, BLOCK_N1) tiling for tail handling
            _tlx_gfx950_cross_attn_fwd_inner(
                alpha,
                Z,
                Q,
                K,
                V,
                Out,
                seq_offsets_q,
                seq_offsets,
                max_seq_len,
                attn_scale,
                stride_qm,
                stride_qh,
                stride_kn,
                stride_kh,
                stride_vn,
                stride_vh,
                stride_om,
                stride_oh,
                start_m,
                off_h,
                off_h_kv,
                seq_start_kv,
                seq_len_kv,
                seq_start_q,
                seq_len_q,
                M,
                stride_mm,
                uih_len_q,
                num_softmax_heads,
                HEAD_DIM,
                BLOCK_D_V,
                BLOCK_M1,
                BLOCK_N1,
                NUM_STAGES1,
                SHARED_KV=SHARED_KV,
                HAS_CAUSAL=HAS_CAUSAL,
                LAZY_RESCALE=LAZY_RESCALE,
                RESCALE_THRESHOLD=RESCALE_THRESHOLD,
            )
            return
    _tlx_gfx950_cross_attn_fwd_inner(
        alpha,
        Z,
        Q,
        K,
        V,
        Out,
        seq_offsets_q,
        seq_offsets,
        max_seq_len,
        attn_scale,
        stride_qm,
        stride_qh,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_om,
        stride_oh,
        start_m,
        off_h,
        off_h_kv,
        seq_start_kv,
        seq_len_kv,
        seq_start_q,
        seq_len_q,
        M,
        stride_mm,
        uih_len_q,
        num_softmax_heads,
        HEAD_DIM,
        BLOCK_D_V,
        BLOCK_M,
        BLOCK_N,
        NUM_STAGES,
        SHARED_KV=SHARED_KV,
        HAS_CAUSAL=HAS_CAUSAL,
        LAZY_RESCALE=LAZY_RESCALE,
        RESCALE_THRESHOLD=RESCALE_THRESHOLD,
    )


def _tlx_gfx950_cross_attn_fwd_impl(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    seq_offsets_q: torch.Tensor,
    max_q_len: int,
    attn_scale: torch.Tensor,
    G: int,
    shared_kv: bool = False,
    num_softmax_heads: int = 0,
    enable_tma: bool = False,
    truncate_method: str = "none",
    num_targets: Optional[torch.Tensor] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert not enable_tma, "TMA is CUDA-only and not supported on gfx950"
    # Under `shared_kv` the kernel takes the PV operand from K's staged tile
    # and never reads `V`, so a `v` that is not `k` would be ignored rather
    # than rejected -- wrong output, no error. `AttentionFunction.forward`
    # substitutes `v = k`, but this op is registered and can be called
    # directly. Checked before the conversions below: they would turn a single
    # non-contiguous tensor passed as both into two separate copies, which
    # still computes the right answer but no longer compares equal here.
    assert not shared_kv or (v.data_ptr() == k.data_ptr() and v.shape == k.shape and v.stride()
                             == k.stride()), "shared_kv=True requires v to alias k; a distinct v would be ignored"
    q = switch_to_contiguous_if_needed(q)
    k = switch_to_contiguous_if_needed(k)
    v = switch_to_contiguous_if_needed(v)

    # Validate dtype consistency: q, k, v must have matching dtypes for
    # correct type casting in kernels (e.g., dv.to(q.dtype))
    assert q.dtype == k.dtype, f"q.dtype ({q.dtype}) != k.dtype ({k.dtype})"
    assert q.dtype == v.dtype, f"q.dtype ({q.dtype}) != v.dtype ({v.dtype})"
    # The silu epilogue reads the scale with a scalar `tl.load(attn_scale)`, so
    # a per-row tensor would silently apply element 0 to every row.
    assert attn_scale.ndim == 0, ("per-row attn_scale is not supported; pass a 0-dim tensor")

    Z = seq_offsets.numel() - 1
    total_seq_len_q, H, DimQ = q.shape
    _, _, DimV = v.shape
    out = torch.empty(total_seq_len_q, H, DimV, device=q.device, dtype=q.dtype)
    if total_seq_len_q == 0:
        M = torch.empty(0, device=q.device, dtype=torch.float32)
        return out, M

    may_skip_empty = (os.environ.get(SKIP_EMPTY_ENV, "1") == "1" and Z * H >= MIN_PAIRS_PER_XCD_FOR_REMAP * NUM_XCDS
                      and Z <= SKIP_EMPTY_MAX_Z and total_seq_len_q < Z * max_q_len)

    def grid(meta):
        tiles = triton.cdiv(max_q_len, meta["BLOCK_M"]) * Z
        if _skips_empty_tiles(meta):
            # A sequence of n q rows has at most n // BLOCK_M + 1 nonempty tiles.
            tiles = min(tiles, total_seq_len_q // meta["BLOCK_M"] + Z)
        return (tiles * H, )

    # Create M tensor for softmax heads if needed
    if num_softmax_heads > 0:
        M, stride_mm = forward_custom_vars(q, num_softmax_heads, [])
    else:
        M = torch.empty(0, device=q.device, dtype=torch.float32)
        stride_mm = 0

    num_cus = _num_cus(q.device.index if q.device.index is not None else 0)
    if os.environ.get(STREAM_K_ENV, "1") == "1" and stream_k_supported(q, k, v, Z, num_softmax_heads, shared_kv, causal,
                                                                       truncate_method, num_cus):
        stream_k_fwd(q, k, v, seq_offsets, seq_offsets_q, alpha, attn_scale, G, out,
                     M if num_softmax_heads > 0 else None, num_cus)
        return out, M
    autotune_z = next_power_of_2(Z)
    autotune_max_q_len = triton.cdiv(max_q_len, AUTOTUNE_Q_LEN_GRANULARITY) * AUTOTUNE_Q_LEN_GRANULARITY
    autotune_max_kv_len = autotune_max_seq_len(max_seq_len)

    def eight_wave():
        shared_kv_fwd(q, k, seq_offsets, seq_offsets_q, alpha, attn_scale, G, out, M if num_softmax_heads > 0 else None,
                      max_q_len)

    def four_wave():
        _tlx_gfx950_cross_attn_fwd[grid](
            alpha=alpha,
            Z=Z,
            H=H,
            G=G,
            Q=q,
            K=k,
            V=v,
            Out=out,
            stride_qm=q.stride(0),
            stride_qh=q.stride(1),
            stride_kn=k.stride(0),
            stride_kh=k.stride(1),
            stride_vn=v.stride(0),
            stride_vh=v.stride(1),
            stride_om=out.stride(0),
            stride_oh=out.stride(1),
            seq_offsets_q=seq_offsets_q,
            seq_offsets=seq_offsets,
            max_seq_len=max_seq_len,
            attn_scale=attn_scale,
            M=M,
            stride_mm=stride_mm,
            num_targets=num_targets,
            MAX_Q_LEN=max_q_len,
            AUTOTUNE_Z=autotune_z,
            AUTOTUNE_MAX_Q_LEN=autotune_max_q_len,
            AUTOTUNE_MAX_SEQ_LEN=autotune_max_kv_len,
            num_softmax_heads=num_softmax_heads,
            HEAD_DIM=DimQ,
            BLOCK_D_V=DimV,
            SHARED_KV=shared_kv,
            TRUNCATE_METHOD=truncate_method,
            HAS_CAUSAL=causal,
            HAS_NUM_TARGETS=num_targets is not None,
            # BF16 only: the packed-FP32 subtract hazard (module docstring) involves the FP16 MFMA.
            LAZY_RESCALE=q.dtype == torch.bfloat16 and not causal,
            RESCALE_THRESHOLD=LAZY_RESCALE_THRESHOLD.value,
            MAY_SKIP_EMPTY_TILES=may_skip_empty,
            # Shared K/V runs three workgroups per CU, where packed fp32 ops stall behind the other waves' MFMAs: the
            # unpacked forms are twice the instructions and still 1-3% faster on the training shapes.
            disable_packed_fp32_ops=shared_kv,
        )

    route = ROUTE_4W
    shared_kv_8w = os.environ.get(SHARED_KV_8W_ENV, "1")
    if shared_kv_8w != "0" and shared_kv_supported(q, k, Z, num_softmax_heads, shared_kv, causal, truncate_method):
        route = ROUTE_8W if shared_kv_8w == "force" else _shared_kv_route(total_seq_len_q, Z, max_q_len)
        if route == ROUTE_TIMED:
            # The 4-wave kernel's autotune key, so the route is timed where that kernel is tuned.
            key = (_util._SPACE, autotune_z, H, autotune_max_q_len, autotune_max_kv_len, num_softmax_heads,
                   str(q.dtype), may_skip_empty)
            route = _timed_shared_kv_route(key, four_wave, eight_wave)
    if route == ROUTE_8W:
        eight_wave()
    else:
        four_wave()
    return out, M


@maybe_register_custom_op("tlx::hstu_cross_attn_gfx950_fwd", mutates_args=())
def tlx_gfx950_cross_attn_fwd(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    seq_offsets_q: torch.Tensor,
    max_q_len: int,
    attn_scale: torch.Tensor,
    G: int,
    shared_kv: bool = False,
    num_softmax_heads: int = 0,
    enable_tma: bool = False,
    truncate_method: str = "none",
    num_targets: Optional[torch.Tensor] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _tlx_gfx950_cross_attn_fwd_impl(max_seq_len=max_seq_len, alpha=alpha, q=q, k=k, v=v, seq_offsets=seq_offsets,
                                           seq_offsets_q=seq_offsets_q, max_q_len=max_q_len, attn_scale=attn_scale, G=G,
                                           shared_kv=shared_kv, num_softmax_heads=num_softmax_heads,
                                           enable_tma=enable_tma, truncate_method=truncate_method,
                                           num_targets=num_targets, causal=causal)


def _tlx_gfx950_cross_attn_double_backward(ctx, *grads):
    raise RuntimeError("Trying to backward through tlx.hstu_cross_attn_gfx950_bwd.default but no autograd "
                       "formula was registered. Please use register_autograd to add one.")


# Extra dispatch keys require the standard backend dispatch path.
_HSTU_BWD_EAGER_KEYSETS = tuple(
    (torch._C.DispatchKeySet(backend) | torch._C.DispatchKeySet(autograd)).raw_repr()
    for backend, autograd in ((torch._C.DispatchKey.CPU, torch._C.DispatchKey.AutogradCPU),
                              (torch._C.DispatchKey.CUDA, torch._C.DispatchKey.AutogradCUDA)))


def _tlx_gfx950_cross_attn_bwd_dispatch(keyset, *args):
    unsafe = keyset.raw_repr() not in _HSTU_BWD_EAGER_KEYSETS
    # Forward AD dual tensors can have ordinary dispatch keys.
    unsafe = unsafe or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
    unsafe = unsafe or any(isinstance(arg, torch.Tensor) and type(arg) is not torch.Tensor for arg in args)
    if unsafe:
        with torch._C._AutoDispatchBelowAutograd():
            return tlx_gfx950_cross_attn_bwd.redispatch(keyset & torch._C._after_autograd_keyset, *args)
    return _tlx_gfx950_cross_attn_bwd_impl(*args)


class _TlxGfx950CrossAttentionBackwardAutogradFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, keyset, *args):
        return _tlx_gfx950_cross_attn_bwd_dispatch(keyset, *args)

    @staticmethod
    def backward(ctx, *grads):
        return _tlx_gfx950_cross_attn_double_backward(ctx, *grads)


def _tlx_gfx950_cross_attn_bwd_autograd(keyset, *args):
    if torch.is_grad_enabled() and torch._C._any_requires_grad(*args):
        return _TlxGfx950CrossAttentionBackwardAutogradFunction.apply(keyset, *args)
    return _tlx_gfx950_cross_attn_bwd_dispatch(keyset, *args)


# Keep the library alive for the lifetime of its dispatcher registrations.
_hstu_cross_attn_bwd_library = torch.library.Library("tlx", "FRAGMENT")
_hstu_cross_attn_bwd_library.define(
    "hstu_cross_attn_gfx950_bwd" + torch.library.infer_schema(_tlx_gfx950_cross_attn_bwd_impl, mutates_args=()),
    tags=(torch.Tag.pt2_compliant_tag, ),
)
# The implementation allocates distinct outputs and does not mutate inputs.
# Direct registration avoids custom_op's runtime alias-check wrapper.
_hstu_cross_attn_bwd_library.impl("hstu_cross_attn_gfx950_bwd", _tlx_gfx950_cross_attn_bwd_impl,
                                  "CompositeExplicitAutograd")
_hstu_cross_attn_bwd_library.impl("hstu_cross_attn_gfx950_bwd", _tlx_gfx950_cross_attn_bwd_autograd, "Autograd",
                                  with_keyset=True)
tlx_gfx950_cross_attn_bwd = torch.ops.tlx.hstu_cross_attn_gfx950_bwd.default


@torch.library.register_fake("tlx::hstu_cross_attn_gfx950_bwd", lib=_hstu_cross_attn_bwd_library)
def _tlx_gfx950_cross_attn_bwd_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    attn_scale: torch.Tensor,
    max_seq_len: int,
    alpha: float,
    max_q_len: Optional[int],
    seq_offsets_q: Optional[torch.Tensor],
    num_targets: Optional[torch.Tensor],
    causal: bool,
    shared_kv: bool,
    G: int,
    num_softmax_heads: int = 0,
    M: Optional[torch.Tensor] = None,
    Delta: Optional[torch.Tensor] = None,
    stride_mm: int = 0,
    truncate_method: str = "none",
    enable_tma: bool = False,
    bwd_variant: Optional[str] = None,
    OUT: Optional[torch.Tensor] = None,
    backward_route: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v) if not shared_kv else torch.empty(0, dtype=v.dtype, device=v.device),
    )


class _TlxGfx950CrossAttentionFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        max_seq_len: int,
        alpha: float,
        q: torch.Tensor,
        k: torch.Tensor,
        v: Optional[torch.Tensor],
        seq_offsets: torch.Tensor,
        attn_scale: torch.Tensor,
        seq_offsets_q: torch.Tensor,
        max_q_len: int,
        shared_kv: bool,
        num_softmax_heads: int,
        enable_tma: bool,
        truncate_method: str,
        num_targets: Optional[torch.Tensor] = None,
        causal: bool = False,
        bwd_variant: Optional[str] = None,
    ):
        _validate_backward_variant(bwd_variant, truncate_method)
        q = switch_to_contiguous_if_needed(q)
        k = switch_to_contiguous_if_needed(k)
        if not shared_kv:
            assert v is not None, "v is required when shared_kv is False"
            v = switch_to_contiguous_if_needed(v)
        else:
            v = k
        total_seq_len_q, H, DimQ = q.shape
        _, H_kv, DimV = v.shape
        assert H % H_kv == 0, f"H ({H}) must be divisible by H_kv ({H_kv})"
        G = H // H_kv  # GQA group size (number of Q heads per KV head)
        if total_seq_len_q == 0:
            out = torch.zeros(total_seq_len_q, H, DimV, device=q.device, dtype=q.dtype)
            return out

        if (G > 1 and H_kv == 1 and (num_softmax_heads == 0 or num_softmax_heads == H) and not causal):
            # GQA can not enabled with causal masking
            seq_offsets_q = seq_offsets_q * G
            max_q_len = max_q_len * G
            num_softmax_heads = num_softmax_heads // G
            q = q.view(total_seq_len_q * G, H_kv, DimQ)
            G = 1

        # shape constraints
        HEAD_DIM_Q, HEAD_DIM_K = q.shape[-1], k.shape[-1]
        HEAD_DIM_V = v.shape[-1]
        assert HEAD_DIM_Q == HEAD_DIM_K
        assert HEAD_DIM_K in {16, 32, 64, 128, 256}
        assert HEAD_DIM_V in {16, 32, 64, 128, 256}

        if bwd_variant == "split_softmax":
            torch._assert(
                truncate_method == "none",
                "Split-softmax does not support truncation",
            )
            torch._assert_async(
                torch.all(seq_offsets[1:] - seq_offsets[:-1] <= max_seq_len),
                "Split-softmax KV lengths must fit max_seq_len",
            )
            torch._assert_async(
                torch.all(seq_offsets_q[1:] - seq_offsets_q[:-1] <= max_q_len),
                "Split-softmax query lengths must fit max_q_len",
            )

        ctx.bwd_variant = bwd_variant
        out, M = tlx_gfx950_cross_attn_fwd(
            max_seq_len=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            seq_offsets_q=seq_offsets_q,
            max_q_len=max_q_len,
            attn_scale=attn_scale,
            shared_kv=shared_kv,
            num_softmax_heads=num_softmax_heads,
            G=G,
            enable_tma=enable_tma,
            truncate_method=truncate_method,
            num_targets=num_targets,
            causal=causal,
        )

        saved_tensors = [q, k, v, seq_offsets, attn_scale, seq_offsets_q]
        if num_softmax_heads > 0:
            saved_tensors.extend([M, out])
        if num_targets is not None:
            saved_tensors.append(num_targets)
        ctx.has_num_targets = num_targets is not None
        ctx.causal = causal
        ctx.save_for_backward(*saved_tensors)
        ctx.alpha = alpha
        ctx.HEAD_DIM = HEAD_DIM_K
        ctx.max_seq_len = max_seq_len
        ctx.max_q_len = max_q_len
        ctx.truncate_method = truncate_method
        ctx.shared_kv = shared_kv
        ctx.enable_tma = enable_tma
        ctx.num_softmax_heads = num_softmax_heads
        ctx.total_seq_len_q = total_seq_len_q
        ctx.G = G
        ctx.H = H
        ctx.H_kv = H_kv
        batch = seq_offsets.numel() - 1
        ctx.use_small_backward = (bwd_variant in (None, "fp32_pipeline_qdo", "v3_ttgir_fp32_pipeline_qdo")
                                  and 0 < batch <= 64 and 0 < max_seq_len <= 2048 and max_q_len == 256 and H > 0
                                  and H == H_kv and k.shape[1] == H and num_softmax_heads == H and DimQ == 128
                                  and DimV == 128 and not causal and not enable_tma and truncate_method == "none"
                                  and q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.is_contiguous()
                                  and k.is_contiguous() and v.is_contiguous() and attn_scale.ndim == 0)
        ctx.use_retained_backward = (
            bwd_variant in (None, "fp32_pipeline_qdo", "v3_ttgir_fp32_pipeline_qdo") and batch >= 256
            and max_seq_len in (256, 512, 1024, 2048) and max_q_len == 256 and shared_kv
            and H == H_kv == num_softmax_heads == 1 and DimQ == DimV == 128 and not causal and not enable_tma
            and truncate_method == "none" and q.dtype == k.dtype == torch.bfloat16 and q.is_contiguous()
            and k.is_contiguous() and q.device.type == "cuda" and q.device == k.device
            and seq_offsets.ndim == seq_offsets_q.ndim == 1 and seq_offsets.numel() == seq_offsets_q.numel()
            and seq_offsets.dtype == seq_offsets_q.dtype == torch.int64
            and seq_offsets.device == seq_offsets_q.device == q.device and seq_offsets.is_contiguous()
            and seq_offsets_q.is_contiguous() and attn_scale.ndim == 0 and torch.version.hip is not None
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx950")
        # Limit default pipeline dispatch to the validated B2048 KV128/KV384 workloads.
        ctx.use_pipeline_backward = (
            bwd_variant is None and batch == 2048 and max_seq_len in (128, 384) and max_q_len == 256 and shared_kv
            and H == H_kv == num_softmax_heads == 1 and DimQ == DimV == 128 and not causal and not enable_tma
            and truncate_method == "none" and q.dtype == k.dtype == torch.bfloat16 and q.is_contiguous()
            and k.is_contiguous() and q.device.type == "cuda" and q.device == k.device
            and seq_offsets.ndim == seq_offsets_q.ndim == 1 and seq_offsets.numel() == seq_offsets_q.numel()
            and seq_offsets.dtype == seq_offsets_q.dtype == torch.int64
            and seq_offsets.device == seq_offsets_q.device == q.device and seq_offsets.is_contiguous()
            and seq_offsets_q.is_contiguous() and num_targets is not None and attn_scale.ndim == 0
            and torch.version.hip is not None
            and torch.cuda.get_device_properties(q.device).gcnArchName.split(":")[0] == "gfx950")
        if ctx.use_pipeline_backward:
            ctx.bwd_variant = "fp32_pipeline_qdo"
        ctx.use_coarse_backward = ctx.use_small_backward and batch > 4 and max_seq_len >= 384 and H == 1 and shared_kv
        ctx.cache_coarse_delta = ctx.use_coarse_backward and max_seq_len >= 1024
        ctx.use_compact_backward = (ctx.use_small_backward and batch <= 4 and (max_seq_len <= 1024 or shared_kv))
        return out.view(total_seq_len_q, H, DimV)

    @staticmethod
    # pyre-ignore[14]
    def backward(  # noqa C901
        ctx, dout: torch.Tensor) -> Tuple[
            None,
            None,
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ]:
        saved_tensors = ctx.saved_tensors
        q, k, v, seq_offsets, attn_scale, seq_offsets_q = saved_tensors[:6]
        # Keep JIT launchers inside the custom backward op.
        if ctx.use_retained_backward:
            backward_route = "retained"
        elif ctx.use_coarse_backward:
            backward_route = "coarse_cached" if ctx.cache_coarse_delta else "coarse"
        elif ctx.use_compact_backward:
            backward_route = "compact"
        elif ctx.use_small_backward:
            backward_route = "small"
        else:
            backward_route = None
        dout = dout.contiguous()
        idx = 6
        num_softmax_heads = ctx.num_softmax_heads
        # Reshape dout from [T, H, DimV] to folded [T*G, H_kv, DimV].
        #
        # This check is inherited from the source and does not fire for the
        # all-softmax fold: forward stores the post-fold `num_softmax_heads`
        # (H // G, so 1) while `ctx.H` is the pre-fold count, so the
        # `num_softmax_heads == ctx.H` arm is never true there. It is inert
        # either way. `dout` is contiguous, so viewing [T, H, DimV] as
        # [T*G, H_kv, DimV] moves no data, and the op below reshapes to
        # exactly that using the saved folded q's shape whether or not this
        # branch ran. Verified on H=4, H_kv=1, non-causal with
        # num_softmax_heads in {0, 4}: gradients match the reference either
        # way.
        if (ctx.H > 1 and ctx.H_kv == 1 and (num_softmax_heads == 0 or num_softmax_heads == ctx.H) and not ctx.causal):
            dout = dout.view(ctx.total_seq_len_q * ctx.H, -1, dout.shape[-1])
        if num_softmax_heads > 0:
            M = saved_tensors[idx].contiguous()
            idx += 1
            out = saved_tensors[idx].contiguous()
            idx += 1
            Delta = None
        else:
            M = torch.empty(0, device=q.device, dtype=torch.float32)
            Delta = None
            out = None
        if ctx.has_num_targets:
            num_targets = saved_tensors[idx].contiguous()
            idx += 1
        else:
            num_targets = None
        dq, dk, dv = torch.ops.tlx.hstu_cross_attn_gfx950_bwd.default(
            dout,
            q,
            k,
            v,
            seq_offsets,
            attn_scale,
            ctx.max_seq_len,
            ctx.alpha,
            ctx.max_q_len,
            seq_offsets_q,
            num_targets,
            ctx.causal,
            ctx.shared_kv,
            ctx.G,
            num_softmax_heads,
            M,
            Delta,
            0,  # stride_mm
            ctx.truncate_method,
            ctx.enable_tma,
            ctx.bwd_variant,
            out,
            backward_route,
        )
        dq = dq.view(ctx.total_seq_len_q, ctx.H, -1)
        return (
            None,
            None,
            dq,
            dk,
            dv if not ctx.shared_kv else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@torch.jit.unused
@torch.fx.wrap
def tlx_gfx950_cross_attn_mha(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    attn_scale: torch.Tensor,
    max_q_len: Optional[int] = None,
    seq_offsets_q: Optional[torch.Tensor] = None,
    sort_by_length: bool = False,
    num_softmax_heads: int = 0,
    num_targets: Optional[torch.Tensor] = None,
    causal: bool = False,
    shared_kv: bool = False,
    enable_tma: bool = False,
    actual_max_seq_len: int = 0,
    truncate_method: str = "none",
    bwd_variant: Optional[str] = None,
) -> torch.Tensor:
    # Self-attention-style usage: q and kv are the same sequence. The Triton source
    # resolves this in its backward op, so it has to be resolved here instead.
    if max_q_len is None:
        max_q_len = max_seq_len
        assert seq_offsets_q is None
        seq_offsets_q = seq_offsets

    # Dynamo cannot trace autograd.Function.apply when the same tensor object
    # is passed to multiple forward inputs. Preserve aliasing with a zero-copy
    # view while giving k and v distinct Python objects.
    if v is k:
        v = v.view(v.shape)
    return _TlxGfx950CrossAttentionFunction.apply(
        max_seq_len,
        alpha,
        q,
        k,
        v if not shared_kv else None,
        seq_offsets,
        attn_scale,
        seq_offsets_q,
        max_q_len,
        shared_kv,
        num_softmax_heads,
        enable_tma,
        truncate_method,
        num_targets,
        causal,
        bwd_variant,
    )


def tlx_gfx950_cross_attn_mha_wrapper(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    attn_scale: torch.Tensor,
    max_q_len: Optional[int] = None,
    seq_offsets_q: Optional[torch.Tensor] = None,
    sort_by_length: bool = False,
    num_softmax_heads: int = 0,
    num_targets: Optional[torch.Tensor] = None,
    causal: bool = False,
    shared_kv: bool = False,
    enable_tma: bool = False,
    actual_max_seq_len: int = 0,
    truncate_method: str = "none",
    bwd_variant: Optional[str] = None,
) -> torch.Tensor:
    assert not sort_by_length, ("sort_by_length not supported by the cross attention kernel")
    return tlx_gfx950_cross_attn_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        attn_scale=attn_scale,
        max_q_len=max_q_len,
        seq_offsets_q=seq_offsets_q,
        sort_by_length=sort_by_length,
        num_softmax_heads=num_softmax_heads,
        num_targets=num_targets,
        causal=causal,
        shared_kv=shared_kv,
        enable_tma=enable_tma,
        actual_max_seq_len=actual_max_seq_len,
        truncate_method=truncate_method,
        bwd_variant=bwd_variant,
    )


@tlx_gfx950_cross_attn_fwd.register_fake
@tlx_gfx950_cross_attn_fwd.register_kernel("cpu")
def _tlx_gfx950_cross_attn_fwd_fake(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    seq_offsets_q: torch.Tensor,
    max_q_len: int,
    attn_scale: torch.Tensor,
    G: int,
    shared_kv: bool = False,
    num_softmax_heads: int = 0,
    enable_tma: bool = False,
    truncate_method: str = "none",
    num_targets: Optional[torch.Tensor] = None,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    L, H, _ = q.shape
    if num_softmax_heads > 0:
        M = torch.empty((L, num_softmax_heads), dtype=torch.float32, device=v.device)
    else:
        # The real op returns a 0-element M here. The Triton source's fake returns
        # `torch.empty(1)`, which reports the wrong size to `torch.compile` /
        # `torch.export` and fails `torch.library.opcheck`.
        M = torch.empty(0, dtype=torch.float32, device=v.device)
    return (
        torch.empty(q.shape[0], q.shape[1], v.shape[2], device=q.device, dtype=q.dtype),
        M,
    )


def hstu_cross_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    seq_offsets_q: torch.Tensor,
    max_seq_len: int,
    max_q_len: int,
    attn_scale: torch.Tensor,
    alpha: float,
    num_softmax_heads: int = 0,
    num_targets: Optional[torch.Tensor] = None,
    causal: bool = False,
    shared_kv: bool = False,
    *,
    space: str = "curated",
) -> torch.Tensor:
    if space not in ("curated", "full", "smoke"):
        raise ValueError(f"hstu_cross_attn does not provide space={space!r}")
    _util._SPACE = space
    return tlx_gfx950_cross_attn_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        attn_scale=attn_scale,
        max_q_len=max_q_len,
        seq_offsets_q=seq_offsets_q,
        num_softmax_heads=num_softmax_heads,
        num_targets=num_targets,
        causal=causal,
        shared_kv=shared_kv,
    )
