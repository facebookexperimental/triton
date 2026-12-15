"""Persistent large-tile MXFP6 GEMM for gfx950 (CDNA4): ``a @ b.T`` as BF16.

256x256 output tiles over eight waves in two ping-pong wave groups, with LDS
double-buffered per K tile in the ``fp6_packed`` format of the interwave kernel.
With FP6 operands one 128x128x128 quadrant product is only 8 MFMAs (128 cycles)
per wave, too short to cover a group's LDS reads, barrier and scale reads, so
each MFMA stage runs two quadrant products (16 MFMAs) per K tile:

    stage 1: tl, tr | stage 2: read A-bottom | stage 3: bl, br | stage 4: read the
    next K tile's A-top, B-left and B-right

and a K tile takes four pipeline stages instead of eight. The program is
persistent: the copy stream runs ahead across tile boundaries, so a tile's first
K tiles load under the previous tile's last ones and its epilogue stores.

The program loops over work items, each a 256x256 tile and a range of K tiles,
given by the COUNT and ITEM hooks, and hands each item's accumulators to the
EPILOGUE hook. The defaults run whole tiles with a BF16 store; split-K, Stream-K
or other schedules plug in their own hooks.

Hook contract
-------------

M and N must be whole 256x256 tiles and K a multiple of 128, whatever schedule
runs; ``launch`` checks that much. Beyond it the kernel trusts the hooks, since
it can't check a schedule it only evaluates on device:

- ``COUNT`` and ``ITEM`` must be pure arithmetic. The kernel calls ``ITEM`` for
  the current item and the next one on every iteration, and once in the
  prologue, so a hook that read memory or depended on when it ran could hand
  back two different answers for the same item.
- Every item ``n < COUNT(cta)`` must satisfy ``0 <= pm < M // 256``,
  ``0 <= pn < N // 256``, ``nk >= 1`` and ``0 <= k0`` with
  ``k0 + nk <= K // 128``. Padding to whole groups of four happens inside the
  kernel, so an item must not ask for K tiles past the end of K itself.
- ``ITEM(cta, 0)`` runs even for a program with no items, because the prologue
  copies need a tile to point at. Its arithmetic must therefore be safe for an
  idle ``cta`` -- no division by a count that can be zero -- but its result
  doesn't matter: the kernel zeroes ``pm``, ``pn``, ``k0`` and ``nk`` when the
  program is idle, so a garbage ``nk`` can't unmask scale reads past a short K.

The kernel barriers before calling ``EPILOGUE``, so ``buf0`` and ``buf1`` are
free when the hook starts and it doesn't need a barrier of its own first. Two
DMA groups for the next item are still in flight at that point -- its A-bottom
K tile and its A-top/B-left/B-right for the tile after -- aimed at slots other
than the two the hook holds. A hook must leave that stream alone: no async
loads of its own, no committing or waiting groups, and no LDS beyond ``buf0``
and ``buf1``. Barriers inside the hook are fine and are how it orders its own
writes to those buffers against its reads, as long as every wave reaches them;
the kernel barriers again when the hook returns.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx

from . import gfx950 as _g

_SCALE_A = _g._SCALE_A
_SCALE_B = _g._SCALE_B
_COPY_SCALE_BLK = _g._COPY_SCALE_BLK
_SCALE_BLK_LDS = _g._SCALE_BLK_LDS

# Natural scales are copied four K tiles at a time, 16 bytes of each row into a (256, 16) buffer.
_COPY_SCALE4 = tlx.layout(shape=((2, ) * 9, (4, 2)), stride=((4, 8, 16, 32, 64, 128, 256, 512, 1024), (1, 2048)))

# mfma_preshuffled scales are copied in K-tile pairs too. A 64-row band of K tile t is one 256-byte block, byte
# (r, g) at (g % 2) * 128 + (r % 32) * 4 + (g // 2) * 2 + r // 32, the blocks of a band consecutive along K. With
# 128-row chunks (always A) a pair of 256 rows is four contiguous 512-byte runs whose LDS image is linear in
# (row, group); each lane copies one 4-byte word: rows r, r + 32 of a band for groups g, g + 2.
_PRESH_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[32, 0], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 4], [64, 0], [128, 0]],
    block_bases=[],
    alignment=16,
)
_COPY_PRESH = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2)),
    stride=((8, 16, 32, 64, 128, 1, 4, 512, 1024), (256, 2)),
)
# B chunks of 96 logical rows start a new 128-row run, so a tile's 256 rows are no linear image of the global
# bytes. A row sits at byte 0 of its 4-byte words in the lower half of its band and at byte 1 in the upper
# half; copying upper-half words from one byte further (LDS-DMA takes unaligned sources) puts every row's groups
# g and g + 2 at bytes 0 and 2. The image is then linear in (row, group): rows 0-255 of a (512, 8) buffer, rows
# 256-511 taking bytes 1 and 3, never read.
_PRESH_SHIFT_LDS = tlx.shared_linear_layout_encoding(
    offset_bases=[[256, 0], [0, 2], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 1], [0, 4], [32, 0], [64, 0], [128,
                                                                                                                0]],
    block_bases=[],
    alignment=16,
)
_COPY_PRESH_SHIFT = tlx.layout(
    shape=((2, 2, 2, 2, 2, 2, 2, 2, 2), (2, 2, 2)),
    stride=((8, 16, 32, 64, 128, 1, 4, 256, 512), (2048, 2, 1024)),
)


@triton.jit
def _presh_phys(rows, L: tl.constexpr, P: tl.constexpr):
    """Physical preshuffled row of logical rows in chunks of ``L`` logical rows per ``P`` physical ones."""
    return rows // L * P + rows % L


@triton.jit
def _presh_b_off(pn, nvalid, K: tl.constexpr, B_L: tl.constexpr, B_P: tl.constexpr):
    """First band of B tile ``pn``, the copy offsets of its preshuffled scales from it (96-row chunks), and the
    mask of K tiles below ``nvalid``."""
    b0 = _presh_phys(pn * 256, B_L, B_P) // 64
    r = tl.arange(0, 512)[:, None]
    c = tl.arange(0, 8)[None, :]
    p = _presh_phys(pn * 256 + r % 256, B_L, B_P)
    off = ((p // 64 - b0) * (K // 128 * 256) + (c // 4) * 256 + (c % 2) * 128 + (p % 32) * 4 + (c // 2 % 2) * 2 +
           p // 32 % 2 + r // 256)
    mask = tlx.require_layout(c // 4 + 0 * r < nvalid, _COPY_PRESH_SHIFT)
    zeros = tlx.require_layout((c + r) * 0, _COPY_PRESH_SHIFT).to(tl.uint8)
    return b0, tlx.require_layout(off, _COPY_PRESH_SHIFT), mask, zeros


@triton.jit
def _scale_off(K: tl.constexpr, BLOCKED: tl.constexpr, PRESH: tl.constexpr):
    """Copy offsets of one scale group, and the group's K tile of each element."""
    rows = tl.arange(0, 256)[:, None]
    if PRESH:
        c = tl.arange(0, 8)[None, :]
        off = ((rows // 64) * (K // 128 * 256) + (c // 4) * 256 + (c % 2) * 128 + (rows % 32) * 4 + (c // 2 % 2) * 2 +
               rows // 32 % 2)
        off = tlx.require_layout(off, _COPY_PRESH)
        tile = tlx.require_layout(c // 4 + 0 * rows, _COPY_PRESH)
    elif BLOCKED:
        off, _ = _g._scale_off_blk(256, _COPY_SCALE_BLK, K)
        tile = tlx.require_layout(tl.arange(0, 8)[None, :] // 4 + 0 * rows, _COPY_SCALE_BLK)
    else:
        cols = tl.arange(0, 16)[None, :]
        off = tlx.require_layout(rows * (K // 32) + cols, _COPY_SCALE4)
        tile = tlx.require_layout(cols // 4 + 0 * rows, _COPY_SCALE4)
    return off, tile


@triton.jit
def _scale_src(S, p, tile, K: tl.constexpr, BLOCKED: tl.constexpr):
    """Scales of the K-tile group (pair for blocked, quad for natural) starting at ``tile`` for 256-row block ``p``."""
    if BLOCKED:
        return S + (p.to(tl.int64) * 2 * (K // 128) + tile) * 512
    else:
        return S + p.to(tl.int64) * 256 * (K // 32) + 4 * tile


@triton.jit
def _sc(buf, half: tl.constexpr, tile: tl.constexpr, layout: tl.constexpr):
    return tlx.local_load(tlx.local_slice(buf, [128 * half, 4 * tile], [128, 4]), layout=layout, relaxed=True)


@triton.jit
def _tile_pm_pn(v, M: tl.constexpr, N: tl.constexpr, GROUP_M: tl.constexpr):
    grid_mn: tl.constexpr = M // 256 * (N // 256)
    pid = (v % 8) * (grid_mn // 8) + v // 8
    first_m = pid // (GROUP_M * (N // 256)) * GROUP_M
    group_m = tl.minimum(M // 256 - first_m, GROUP_M)
    pm = first_m + pid % (GROUP_M * (N // 256)) % group_m
    pn = pid % (GROUP_M * (N // 256)) // group_m
    return pm, pn


# One quarter K tile (128 rows x 128 fp6_packed bytes) in LDS. Of the 16 rows an MFMA reads per K chunk, rows
# 0-7 and 8-15 fill the two 128-byte halves of the LDS banks, with granule g of row r at slot g ^ (r & 7).
# The same rows spread over both halves at distinct slots, and the interwave kernel's padded layout, are equally
# conflict-free on paper; this layout measured faster in the kernel, though there is no isolated operand-read
# measurement to put a factor on that. No padding, so the LDS-DMA copies stay one contiguous 1 KiB per wave
# instruction.
_TILE_LDS = tlx.padded_shared_layout_encoding.with_bases(
    [[1 << 20, 16]],
    [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [8, 0], [1, 16], [2, 32], [4, 64], [16, 0], [32, 0],
     [64, 0]],
    [128, 128],
)
# The same buffer as (128 rows, 16) 8-byte words.
_TILE64 = tlx.padded_shared_layout_encoding.with_bases(
    [[1 << 17, 2]], [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [1, 2], [2, 4], [4, 8], [16, 0], [32, 0], [64, 0]],
    [128, 16])
# Word-space (row, 16 words) images of the A and B dot-operand layouts, and the same tiles as bytes.
_IDX_A = tlx.layout(shape=((2, ) * 9, (2, 2, 2, 2)), stride=((16, 32, 64, 128, 4, 8, 0, 0, 256), (1, 2, 512, 1024)))
_IDX_B = tlx.layout(shape=((2, ) * 9, (2, 2, 2)), stride=((16, 32, 64, 128, 4, 8, 256, 512, 0), (1, 2, 1024)))
_DOT_A = tlx.layout(shape=((2, ) * 9, (2, ) * 7),
                    stride=((128, 256, 512, 1024, 32, 64, 0, 0, 2048), (1, 2, 4, 8, 16, 4096, 8192)))
_DOT_B = tlx.layout(shape=((2, ) * 9, (2, ) * 6),
                    stride=((128, 256, 512, 1024, 32, 64, 2048, 4096, 0), (1, 2, 4, 8, 16, 8192)))


@triton.jit
def _bytes_of(w):
    b0 = (w & 0xFF).to(tl.uint8)
    b1 = ((w >> 8) & 0xFF).to(tl.uint8)
    b2 = ((w >> 16) & 0xFF).to(tl.uint8)
    b3 = ((w >> 24) & 0xFF).to(tl.uint8)
    b4 = ((w >> 32) & 0xFF).to(tl.uint8)
    b5 = ((w >> 40) & 0xFF).to(tl.uint8)
    b6 = ((w >> 48) & 0xFF).to(tl.uint8)
    b7 = ((w >> 56) & 0xFF).to(tl.uint8)
    even = tl.join(tl.join(b0, b4), tl.join(b2, b6))
    odd = tl.join(tl.join(b1, b5), tl.join(b3, b7))
    return tl.join(even, odd)


@triton.jit
def _unit(buf, LAY: tl.constexpr, DOT: tl.constexpr, Y: tl.constexpr = False):
    """A (128, 128) fp6_packed quarter tile as a dot operand, read as two 16-byte words per chunk.

    Each chunk's padding word is replaced by the word before it, so the operand takes 6 registers per
    chunk while the reads stay full-width. Returns the operand and the padding words (for ``_keep``).
    """
    w = tlx.local_load(tlx.local_reinterpret(buf, tl.uint64, [128, 16], layout=_TILE64), layout=LAY, relaxed=True)
    lo, hi = tl.split(tl.reshape(w, (128, 4, 2, 2)))
    w0, w2 = tl.split(lo)
    w1, w3 = tl.split(hi)
    if Y:
        # Pad-first slots (see _pad_first): the chunk is words 1..3.
        fixed = tl.permute(tl.join(tl.join(w1, w2), tl.join(w3, w3)), (0, 1, 3, 2))
        pad = w0
    else:
        fixed = tl.permute(tl.join(tl.join(w0, w1), tl.join(w2, w2)), (0, 1, 3, 2))
        pad = w3
    return tlx.require_layout(tl.reshape(_bytes_of(tl.reshape(fixed, (128, 16))), (128, 128)), DOT), pad


@triton.jit
def _keep(w3):
    """Use a unit's padding words, so each chunk stays two 16-byte reads (a narrowed 8-byte read of the third word
    pairs into ds_read2_b64, which costs four times a ds_read_b128). Called after all reads of a stage, so it
    adds no wait between them.

    The LLVM option ``amdgpu-combine-ds-read-b64=false`` doesn't replace it. With ``_keep`` the AMDGCN is the same
    either way. Without it, the default build pairs the narrowed reads into ds_read2st64_b64 and spills, and with
    the option they become ds_read_b64 at 254 VGPRs, about 11% slower at 264192x1024x512 with natural scales."""
    tl.inline_asm_elementwise("; keep $1", "=v,v", [w3], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _ua(buf, Y: tl.constexpr = False):
    return _unit(buf, _IDX_A, _DOT_A, Y)


@triton.jit
def _ub(buf, Y: tl.constexpr = False):
    op, pad = _unit(buf, _IDX_B, _DOT_B, Y)
    return tl.trans(op), pad


# Epilogue: each quadrant goes out as two (64, 128) BF16 halves (rows 64 w + 32 h + r for h = 0, 1, a register bit
# of the accumulator layout), staged through data slots that are free between tiles instead of a separate 16 KiB
# conversion buffer. The store layout writes whole 256-byte rows; the staging layout XORs each row's 16-byte
# granules by its row bits so the accumulator-layout writes do not conflict.
_STORE_HF = tlx.layout(shape=((2, ) * 9, (2, ) * 4),
                       stride=((8, 16, 32, 64, 128, 256, 512, 1024, 2048), (1, 2, 4, 4096)))
_HALF_LDS = tlx.padded_shared_layout_encoding.with_bases(
    [[1 << 19, 8]],
    [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32], [0, 64], [1, 8], [2, 16], [4, 32], [8, 64], [16, 0], [32, 0]],
    [64, 128])


@triton.jit
def _halves(acc):
    """BF16 halves of a (128, 128) quadrant: rows 64 w + r and 64 w + 32 + r (w, r < 2, 32)."""
    acc = tlx.require_layout(acc, _g._MMA_LAYOUT).to(tl.bfloat16)
    x4 = tl.permute(tl.reshape(acc, (2, 2, 32, 128)), (0, 2, 3, 1))
    return tl.split(tl.reshape(x4, (64, 128, 2)))


@triton.jit
def _store_pair(acc, buf0, buf1, C, row0: tl.constexpr, col0: tl.constexpr, N: tl.constexpr,
                first: tl.constexpr = False):
    """Store a quadrant's two halves through ``buf0`` and ``buf1`` as full 256-byte rows.

    The kernel already barriered before the epilogue, so the first pair doesn't
    need one; later pairs do, to order the previous pair's reads of the buffers
    against these writes.
    """
    h0, h1 = _halves(acc)
    if not first:
        tl.debug_barrier()
    tlx.local_store(buf0, h0)
    tlx.local_store(buf1, h1)
    tl.debug_barrier()
    y0 = tlx.local_load(buf0, layout=_STORE_HF, relaxed=True)
    y1 = tlx.local_load(buf1, layout=_STORE_HF, relaxed=True)
    r64 = tl.arange(0, 64)
    rows = row0 + (r64 // 32) * 64 + r64 % 32
    cols = col0 + tl.arange(0, 128)
    tlx.buffer_store(y0, C, rows[:, None] * N + cols[None, :], cache=".cs")
    tlx.buffer_store(y1, C, (rows + 32)[:, None] * N + cols[None, :], cache=".cs")


@triton.jit
def _dot(a, sa, A_FORMAT: tl.constexpr, b, sb, B_FORMAT: tl.constexpr, acc):
    return tlx.dot_scaled(a, sa, A_FORMAT, b, sb, B_FORMAT, acc, fp6_packed=True)


@triton.jit
def _pad_first(tau_mod4: tl.constexpr):
    """K tiles 4j + 3 are stored pad-first: each 32-byte slot holds the 8 bytes before its chunk, then the chunk.

    Copied that way the tile's window [96t - 8, 96t + 96) ends on a 128-byte line, so a row's four K tiles touch
    6 lines instead of 7 (the pad-last window [96t, 96t + 104) of tile 4j + 3 spills into the next line).
    """
    return tau_mod4 == 3


@triton.jit
def _src(base, cur, nxt, k0, k0n, tau, nkp, last, KT: tl.constexpr, tau_mod4: tl.constexpr):
    """Byte address of item K tile ``tau`` (``cur`` row base, first K tile ``k0``), or of the next item's K tile
    ``tau - nkp`` when it runs past this item's ``nkp`` tiles. Tiles past the end of K read the last K tile: they
    pad an item to whole groups of four and get zero scales (see ``_scale_copy``), so which bytes they read
    doesn't matter, only that the address stays inside the operand.

    The pad-first shift therefore belongs to the tile that was asked for, not to
    the one the clamp lands on. At K=128 the fourth padding tile clamps to tile
    0, and keeping its ``-8`` would copy row 0 of block 0 from before the
    tensor; the same applies to any clamped tile, so a clamped copy simply
    drops the shift. An unclamped pad-first tile is at least tile 3 of its
    item, which puts its window well inside its row.
    """
    is_next = last & (tau >= nkp)
    requested = tl.where(is_next, k0n + tau - nkp, k0 + tau)
    tile = tl.minimum(requested, KT - 1)
    shift = tl.where(tile == requested, -8, 0) if tau_mod4 == 3 else 0
    return tl.where(is_next, base + nxt + tile * 96, base + cur + tile * 96) + shift


@triton.jit
def _scale_copy(sa_buf, sb_buf, SA, SB, pm, pn, start, nvalid, K: tl.constexpr, BLOCKED: tl.constexpr,
                PRESH: tl.constexpr, B_L: tl.constexpr, B_P: tl.constexpr, s_off, s_tile):
    """Copy the scale group of K tiles ``start, start + 1, ...``; tiles at or past ``nvalid`` get zero scales,
    so the K tiles that pad an item to whole groups add nothing (2^-127 * 2^-127 scaled products underflow to 0)."""
    mask = s_tile < nvalid
    zeros = (s_tile * 0).to(tl.uint8)
    if PRESH:
        KT: tl.constexpr = K // 128
        tlx.buffer_load_to_local(sa_buf, SA + pm.to(tl.int64) * KT * 1024 + start * 256, s_off, mask=mask, other=zeros,
                                 contiguity=4)
        if B_L == B_P:
            tlx.buffer_load_to_local(sb_buf, SB + pn.to(tl.int64) * KT * 1024 + start * 256, s_off, mask=mask,
                                     other=zeros, contiguity=4)
        else:
            b0, b_off, b_mask, b_zeros = _presh_b_off(pn, nvalid, K, B_L, B_P)
            tlx.buffer_load_to_local(sb_buf, SB + b0.to(tl.int64) * KT * 256 + start * 256, b_off, mask=b_mask,
                                     other=b_zeros, contiguity=4)
    else:
        tlx.buffer_load_to_local(sa_buf, _scale_src(SA, pm, start, K, BLOCKED), s_off, mask=mask, other=zeros)
        tlx.buffer_load_to_local(sb_buf, _scale_src(SB, pn, start, K, BLOCKED), s_off, mask=mask, other=zeros)


@triton.jit
def tile_count(cta, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, P0: tl.constexpr,
               P1: tl.constexpr, P2: tl.constexpr):
    """Default COUNT: whole 256x256 tiles over all of K, tiles cta, cta + GRID, ... (P0 = GROUP_M)."""
    return (M // 256 * (N // 256) - cta + GRID - 1) // GRID


@triton.jit
def tile_item(cta, n, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr, P0: tl.constexpr,
              P1: tl.constexpr, P2: tl.constexpr):
    """Default ITEM: tile (pm, pn) of work item ``n`` with its K-tile range [k0, k0 + nk)."""
    tl.static_assert(M // 256 * (N // 256) % 8 == 0)
    pm, pn = _tile_pm_pn(cta + n * GRID, M, N, P0)
    return pm, pn, 0, K // 128


@triton.jit
def store_tile(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, k0, nk, cta, n, M: tl.constexpr, N: tl.constexpr,
               K: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr, buf0, buf1):
    """Default EPILOGUE: BF16 tile store. ``buf0`` and ``buf1`` are two free (64, 128) BF16 LDS views."""
    Ct = C + pm.to(tl.int64) * 256 * N + pn * 256
    _store_pair(acc_tl, buf0, buf1, Ct, 0, 0, N, first=True)
    _store_pair(acc_bl, buf0, buf1, Ct, 128, 0, N)
    _store_pair(acc_tr, buf0, buf1, Ct, 0, 128, N)
    _store_pair(acc_br, buf0, buf1, Ct, 128, 128, N)


@triton.jit
def _gemm_mxfp6_core(A, B, C, WS, LOCKS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, GRID: tl.constexpr,
                     A_FORMAT: tl.constexpr, B_FORMAT: tl.constexpr, BLOCKED: tl.constexpr, COUNT: tl.constexpr,
                     ITEM: tl.constexpr, EPILOGUE: tl.constexpr, P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr,
                     PRESH: tl.constexpr = False, B_L: tl.constexpr = 128, B_P: tl.constexpr = 128):
    """Program ``cta`` runs work items 0 .. COUNT(cta, ...) - 1; ITEM(cta, n, ...) gives item ``n``'s tile and
    K-tile range (pm, pn, k0, nk), any nk >= 1, and EPILOGUE(...) consumes its four accumulators (see
    ``tile_count``, ``tile_item`` and ``store_tile``). WS and LOCKS are passed through to the hooks. Scales are
    natural, cuBLAS-blocked (BLOCKED) or mfma_preshuffled (PRESH, B in chunks of B_L logical rows per B_P)."""
    KT: tl.constexpr = K // 128
    at_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=_TILE_LDS)
    ab_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=_TILE_LDS)
    bl_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=_TILE_LDS)
    br_s = tlx.local_alloc((128, 128), tl.uint8, 2, layout=_TILE_LDS)
    # Scale groups: K-tile pairs for cuBLAS-blocked and mfma_preshuffled scales (contiguous runs), quads for
    # natural scales (a natural row's scales for one K tile are 4 bytes, so a pair copy requests a full line per 8
    # bytes).
    SQ: tl.constexpr = 2 if (BLOCKED or PRESH) else 4
    if PRESH:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_PRESH_LDS)
        if B_L == B_P:
            sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_PRESH_LDS)
        else:
            sb_s = tlx.local_alloc((512, 8), tl.uint8, 2, layout=_PRESH_SHIFT_LDS)
    elif BLOCKED:
        sa_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
        sb_s = tlx.local_alloc((256, 8), tl.uint8, 2, layout=_SCALE_BLK_LDS)
    else:
        sa_s = tlx.local_alloc((256, 16), tl.uint8, 2)
        sb_s = tlx.local_alloc((256, 16), tl.uint8, 2)
    s_off, s_tile = _scale_off(K, BLOCKED, PRESH)
    rows = tl.arange(0, 128)
    slots = tl.arange(0, 128)
    data_off = rows[:, None] * K + ((slots // 32) * 24 + slots % 32)[None, :]

    cta = tl.program_id(0)
    # A runtime zero: views at runtime buffer indices address their reads from one register plus immediates.
    zero = (cta >= GRID).to(tl.int32)
    n_mine = COUNT(cta, M, N, K, GRID, P0, P1, P2)
    pm, pn, k0, nk = ITEM(cta, 0, M, N, K, GRID, P0, P1, P2)
    # A program without items still runs the prologue copies: point them at the first
    # tile, with nk zeroed too, since nk is the scale copy's mask and a garbage value
    # from a meaningless item would unmask scale reads past a short K.
    idle = n_mine <= 0
    pm = tl.where(idle, 0, pm)
    pn = tl.where(idle, 0, pn)
    k0 = tl.where(idle, 0, k0)
    nk = tl.where(idle, 0, nk)
    a_cur = pm.to(tl.int64) * 256 * K + k0 * 96
    b_cur = pn.to(tl.int64) * 256 * K + k0 * 96
    t1 = tl.minimum(k0 + 1, KT - 1) - k0

    # Prologue: K tile 0's A-top/B-left/B-right (+ its scale group), A-bottom 0, then K tile 1's
    # A-top/B-left/B-right, in steady-state group order.
    tlx.buffer_load_to_local(at_s[0], A + a_cur, data_off, contiguity=16)
    tlx.buffer_load_to_local(bl_s[0], B + b_cur, data_off, contiguity=16)
    tlx.buffer_load_to_local(br_s[0], B + b_cur + 128 * K, data_off, contiguity=16)
    _scale_copy(sa_s[0], sb_s[0], SA, SB, pm, pn, k0, nk, K, BLOCKED, PRESH, B_L, B_P, s_off, s_tile)
    tlx.async_load_commit_group()
    tlx.buffer_load_to_local(ab_s[0], A + a_cur + 128 * K, data_off, contiguity=16)
    tlx.async_load_commit_group()
    tlx.buffer_load_to_local(at_s[1], A + a_cur + t1 * 96, data_off, contiguity=16)
    tlx.buffer_load_to_local(bl_s[1], B + b_cur + t1 * 96, data_off, contiguity=16)
    tlx.buffer_load_to_local(br_s[1], B + b_cur + 128 * K + t1 * 96, data_off, contiguity=16)
    tlx.async_load_commit_group()
    tlx.async_load_wait_group(2)
    tl.debug_barrier()
    a_top, w0 = _ua(tlx.local_view(at_s, zero))
    b_left, w1 = _ub(tlx.local_view(bl_s, zero))
    b_right, w2 = _ub(tlx.local_view(br_s, zero))
    _keep(w0)
    _keep(w1)
    _keep(w2)
    sa_t = _sc(tlx.local_view(sa_s, zero), 0, 0, _SCALE_A)
    sb_l = _sc(tlx.local_view(sb_s, zero), 0, 0, _SCALE_B)
    sb_r = _sc(tlx.local_view(sb_s, zero), 1, 0, _SCALE_B)

    # Parity of the current natural scale group; groups count on across items.
    qbase = zero
    for n in range(0, n_mine):
        pm, pn, k0, nk = ITEM(cta, n, M, N, K, GRID, P0, P1, P2)
        pm_n, pn_n, k0n, nkn = ITEM(cta, tl.minimum(n + 1, n_mine - 1), M, N, K, GRID, P0, P1, P2)
        # K tiles run in groups of four; the ones past nk are padding with zero scales.
        nkp = (nk + 3) // 4 * 4
        a_cur = pm.to(tl.int64) * 256 * K
        b_cur = pn.to(tl.int64) * 256 * K
        a_nxt = pm_n.to(tl.int64) * 256 * K
        b_nxt = pn_n.to(tl.int64) * 256 * K
        acc_tl = tl.zeros((128, 128), tl.float32)
        acc_bl = tl.zeros((128, 128), tl.float32)
        acc_tr = tl.zeros((128, 128), tl.float32)
        acc_br = tl.zeros((128, 128), tl.float32)
        for it in tl.range(0, nkp // 4, num_stages=1):
            last = it == nkp // 4 - 1
            qpar = (qbase + it) % 2
            for u in tl.static_range(4):
                t = 4 * it + u
                s = zero + u % 2
                if SQ == 2:
                    sc_cur = zero + u // 2
                else:
                    sc_cur = zero + qpar
                tlx.async_load_wait_group(1)
                # Stage 1: tl, tr | refill A-bottom with K tile t + 1 (next tile's tile 0 past the end).
                with tlx.warp_pipeline_stage("mfma", priority=0):
                    acc_tl = _dot(a_top, sa_t, A_FORMAT, b_left, sb_l, B_FORMAT, acc_tl)
                    acc_tr = _dot(a_top, sa_t, A_FORMAT, b_right, sb_r, B_FORMAT, acc_tr)
                    tlx.amd_sched_barrier(0)
                    tlx.buffer_load_to_local(
                        tlx.local_view(ab_s, 1 - u % 2),
                        _src(A + 128 * K, a_cur, a_nxt, k0, k0n, t + 1, nkp, last, KT, (u + 1) % 4), data_off,
                        contiguity=16)
                    tlx.async_load_commit_group()
                with tlx.warp_pipeline_stage("mem", priority=1):
                    sa_b = _sc(tlx.local_view(sa_s, sc_cur), 1, u % SQ, _SCALE_A)
                    a_bot, wb = _ua(tlx.local_view(ab_s, s), _pad_first(u))
                    _keep(wb)
                tlx.async_load_wait_group(1)
                # Stage 3: bl, br | refill A-top/B-left/B-right with K tile t + 2 (+ the scale group it starts).
                with tlx.warp_pipeline_stage("mfma", priority=0):
                    acc_bl = _dot(a_bot, sa_b, A_FORMAT, b_left, sb_l, B_FORMAT, acc_bl)
                    acc_br = _dot(a_bot, sa_b, A_FORMAT, b_right, sb_r, B_FORMAT, acc_br)
                    tlx.amd_sched_barrier(0)
                    tlx.buffer_load_to_local(tlx.local_view(at_s, u % 2),
                                             _src(A, a_cur, a_nxt, k0, k0n, t + 2, nkp, last, KT, (u + 2) % 4),
                                             data_off, contiguity=16)
                    tlx.buffer_load_to_local(tlx.local_view(bl_s, u % 2),
                                             _src(B, b_cur, b_nxt, k0, k0n, t + 2, nkp, last, KT, (u + 2) % 4),
                                             data_off, contiguity=16)
                    tlx.buffer_load_to_local(
                        tlx.local_view(br_s, u % 2),
                        _src(B + 128 * K, b_cur, b_nxt, k0, k0n, t + 2, nkp, last, KT, (u + 2) % 4), data_off,
                        contiguity=16)
                    if (u + 2) % SQ == 0:
                        if SQ == 2:
                            sdst = zero + 1 - u // 2
                        else:
                            sdst = zero + 1 - qpar
                        if u == 2:
                            # The group after this body: the next item's first one past the last body.
                            g_m = tl.where(last, pm_n, pm)
                            g_n = tl.where(last, pn_n, pn)
                            g_start = tl.where(last, k0n, k0 + t + 2)
                            g_valid = tl.where(last, nkn, nk - t - 2)
                        else:
                            g_m = pm
                            g_n = pn
                            g_start = k0 + t + 2
                            g_valid = nk - t - 2
                        _scale_copy(tlx.local_view(sa_s, sdst), tlx.local_view(sb_s, sdst), SA, SB, g_m, g_n, g_start,
                                    g_valid, K, BLOCKED, PRESH, B_L, B_P, s_off, s_tile)
                    tlx.async_load_commit_group()
                with tlx.warp_pipeline_stage("mem", priority=1):
                    s_n = zero + (u + 1) % 2
                    if SQ == 2:
                        sc_n = zero + ((u + 1) // 2) % 2
                    elif u == 3:
                        sc_n = zero + 1 - qpar
                    else:
                        sc_n = zero + qpar
                    sa_t = _sc(tlx.local_view(sa_s, sc_n), 0, (u + 1) % SQ, _SCALE_A)
                    sb_l = _sc(tlx.local_view(sb_s, sc_n), 0, (u + 1) % SQ, _SCALE_B)
                    sb_r = _sc(tlx.local_view(sb_s, sc_n), 1, (u + 1) % SQ, _SCALE_B)
                    a_top, w0 = _ua(tlx.local_view(at_s, s_n), _pad_first((u + 1) % 4))
                    b_left, w1 = _ub(tlx.local_view(bl_s, s_n), _pad_first((u + 1) % 4))
                    b_right, w2 = _ub(tlx.local_view(br_s, s_n), _pad_first((u + 1) % 4))
                    _keep(w0)
                    _keep(w1)
                    _keep(w2)

        # Slot 0 of A-top and B-left hold the next item's K tile 0, already in registers (refilled in its stage 3).
        buf0 = tlx.local_reinterpret(tlx.local_view(at_s, zero), tl.bfloat16, [64, 128], layout=_HALF_LDS)
        buf1 = tlx.local_reinterpret(tlx.local_view(bl_s, zero), tl.bfloat16, [64, 128], layout=_HALF_LDS)
        # The hook's buffers are free on entry: every wave has finished reading those
        # slots into registers. Two DMA groups for the next item stay in flight, aimed
        # at other slots, and the hook must not touch the async stream.
        tl.debug_barrier()
        EPILOGUE(acc_tl, acc_bl, acc_tr, acc_br, C, WS, LOCKS, pm, pn, k0, nk, cta, n, M, N, K, P0, P1, P2, buf0, buf1)
        tl.debug_barrier()
        qbase = (qbase + nkp // 4) % 2
    tlx.async_load_wait_group(0)


def supports(M, N, K, sf_layout, split_k=1):
    """Shapes the default route takes: whole 256x256 tiles, a multiple of 8 of them, and K in whole groups of
    four 128-deep tiles, natural, cuBLAS-blocked or mfma_preshuffled (128- or 96-row B chunks) scales, without
    split-K. ``launch`` itself accepts any whole-tile shape with K a multiple of 128, since a custom schedule
    supplies its own items."""
    if sf_layout == "mfma_preshuffled":
        if _g._mfma_preshuffled_b_chunk(M, N, K) not in ((128, 128), (96, 128)):
            return False
    elif sf_layout not in ("natural", "cublas_blocked"):
        return False
    return split_k == 1 and M % 256 == 0 and N % 256 == 0 and K % 512 == 0 and (M // 256) * (N // 256) % 8 == 0


def launch(a, a_scale, b, b_scale, out, a_format, b_format, blocked, group_m=4, *, preshuffled=False, grid=None,
           count=tile_count, item=tile_item, epilogue=store_tile, params=None, ws=None, locks=None):
    """Run ``a @ b.T`` into ``out``. Scales are natural, cuBLAS-blocked (``blocked``) or mfma_preshuffled
    (``preshuffled``, 128-row A chunks and the B chunks ``_mfma_preshuffled_b_chunk`` picks). The defaults run
    whole tiles over all of K with a BF16 store; ``count``, ``item``, ``epilogue``, ``params`` (P0, P1, P2),
    ``ws`` and ``locks`` plug in other work schedules, under
    the hook contract at the top of this module.

    A non-default epilogue must pass ``ws``, and one that uses ``LOCKS`` must pass
    ``locks`` too; a hook that never touches its workspace can pass a one-element
    fp32 tensor. Triton needs a real pointer for either argument, and defaulting
    them to the BF16 output would let a hook that forgot its workspace compile
    against ``out`` instead of failing here.
    """
    if blocked and preshuffled:
        raise ValueError("gfx950_core: scales are natural, cuBLAS-blocked or mfma_preshuffled, not two at once")
    M, K = a.shape
    N = b.shape[0]
    # The kernel derives tile counts by floor division and the hooks are only
    # evaluated on device, so reject here what can be checked cheaply on the host.
    if b.shape[1] != K or tuple(out.shape) != (M, N):
        raise ValueError(f"gfx950_core: a {(M, K)}, b {tuple(b.shape)} and out {tuple(out.shape)} do not agree")
    if M % 256 or N % 256 or K % 128 or K < 128:
        raise ValueError(f"gfx950_core does not support M={M}, N={N}, K={K}: M and N must be whole 256x256 "
                         "tiles and K a positive multiple of 128")
    if item is tile_item and (M // 256) * (N // 256) % 8:
        raise ValueError(f"gfx950_core's default schedule needs a multiple of 8 tiles, got {M // 256}x{N // 256}")
    if epilogue is not store_tile and ws is None:
        raise ValueError("gfx950_core: a non-default epilogue must pass ws (and locks, if it uses them)")
    if group_m < 1:
        raise ValueError(f"gfx950_core: group_m must be positive, got {group_m}")
    if params is not None and len(params) != 3:
        raise ValueError(f"gfx950_core: params must be (P0, P1, P2), got {params}")

    b_l, b_p = _g._mfma_preshuffled_b_chunk(M, N, K) if preshuffled else (128, 128)
    if grid is None:
        cu_count = torch.cuda.get_device_properties(a.device).multi_processor_count
        grid = min(M // 256 * (N // 256), cu_count)
    if grid < 1:
        raise ValueError(f"gfx950_core: grid must be positive, got {grid}")
    p0, p1, p2 = params if params is not None else (group_m, 0, 0)
    ws = out if ws is None else ws
    locks = ws if locks is None else locks
    return _gemm_mxfp6_core[(grid, )](a, b, out, ws, locks, a_scale.view(torch.uint8), b_scale.view(torch.uint8), M, N,
                                      K, grid, a_format, b_format, blocked, count, item, epilogue, p0, p1, p2,
                                      preshuffled, b_l, b_p, num_warps=8, num_stages=1, matrix_instr_nonkdim=16,
                                      disable_unclustered_high_rp_reschedule=True, reverse_local_assignment=True,
                                      llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"), ))
