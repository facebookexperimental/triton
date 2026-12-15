"""Short-M MXFP6 GEMM for gfx950 (CDNA4): ``a @ b.T`` as BF16 for M <= 128.

At M <= 128 the GEMM streams B (N x K FP6 plus scales) once while every
program needs all of A, so the kernel is bound by per-CU operand ingest and
fixed costs rather than MFMA throughput. One program owns ``BN`` output
columns (and optionally one of ``SPLIT`` K ranges) for all ``M`` rows:

* A and B K tiles move through an LDS ring with direct-to-LDS copies,
  ``TILES`` K tiles per stage, in the ``fp6_packed`` per-segment form (24 data
  bytes + 8 ignored bytes per 32 codes). The stage layout pads each 1 KiB
  chunk so MFMA operand reads are free of bank conflicts. With fewer than 128
  columns the next K tile's operands are read from LDS while the current
  tile's MFMAs run; at 128 columns that costs too many registers.
* Four waves split M ([4, 1] MFMA warps, one wave per 32 rows); the N tile is
  computed as ``BN // 32`` dots of 32 columns, which keeps the compiler's
  warp grid at [4, 1] so A operands are read from LDS once per wave.
* All of a program's scales are copied once into an LDS image and loaded into
  registers in chunks of 8 K tiles, each chunk two tiles before its first use
  (all at once when the images share a ring slot); each K tile's MFMA scales
  are register slices of a chunk. Natural images are row-major; cuBLAS-
  blocked images use the atom's own byte order (whole 128-row atoms where
  the image has 128 rows), so the copies stop walking K tiles. When separate
  images do not fit next to the ring, they share its last slot, which is only
  filled once they are in registers.

* The epilogue stores 16 bytes per lane. ``SPLIT > 1`` writes FP32 partials
  that ``_reduce_partials`` sums in split order, so results do not depend on
  scheduling.

The copies cost per 16-byte lane, and the ``fp6_packed`` stage form spends a
third more lanes than the data needs (8 ignored bytes per 24). For the shapes
in ``_DENSE_CONFIGS``, ``_gemm_mxfp6_short_m_dense`` instead moves K tiles in
pairs as dense 192-byte rows (twelve full lanes, no A rows past M) and reads
operands with uint64 gathers whose result is pinned to the MFMA operand
layout (this needs the ``local_gather`` result-layout fix in the compiler).
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.constexpr_function
def _chunked_bases(rows, width):
    """Bases of a padded (rows, width) LDS layout with 16 B of pad per 1 KiB chunk.

    The rows sharing a chunk are spaced by the highest row bits, so 16 consecutive rows (an MFMA operand
    or scale read) sit in different chunks, which the pad puts in distinct bank slots.
    """
    nin = (1024 // width).bit_length() - 1
    rb = rows.bit_length() - 1
    inner = [1 << b for b in range(rb - nin, rb)]
    chunk = [1 << b for b in range(rb) if (1 << b) not in inner]
    return [[0, 1 << i] for i in range(width.bit_length() - 1)] + [[r, 0] for r in inner] + [[r, 0] for r in chunk]


@triton.constexpr_function
def _rowmajor_bases(rows, width):
    return [[0, 1 << i] for i in range(width.bit_length() - 1)] + [[1 << j, 0] for j in range(rows.bit_length() - 1)]


@triton.constexpr_function
def _chunked_copy_layout(rows, width, threads, vec):
    """Direct-to-LDS layout for ``_chunked_bases``: ``vec`` bytes per lane, lanes in physical order."""
    nin = (1024 // width).bit_length() - 1
    rb = rows.bit_length() - 1
    inner = [1 << b for b in range(rb - nin, rb)]
    chunk = [width * (1 << b) for b in range(rb) if (1 << b) not in inner]
    flat = [vec << i for i in range((width // vec).bit_length() - 1)] + [width * r for r in inner] + chunk
    tbits = threads.bit_length() - 1
    thread = flat[:tbits] + [0] * max(0, tbits - len(flat))
    vals = [1 << i for i in range(vec.bit_length() - 1)] + flat[tbits:]
    return tlx.layout(shape=(tuple([2] * len(thread)), tuple([2] * len(vals))), stride=(tuple(thread), tuple(vals)))


@triton.constexpr_function
def _rowmajor_scale_copy_layout(rows, sc, threads):
    """Direct-to-LDS layout of a row-major (rows, sc) scale image: one dword per lane, lanes in row-major order."""
    flat = [4 << i for i in range((sc // 4).bit_length() - 1)] + [sc << j for j in range(rows.bit_length() - 1)]
    tbits = threads.bit_length() - 1
    thread = flat[:tbits] + [0] * max(0, tbits - len(flat))
    vals = [1, 2] + flat[tbits:]
    return tlx.layout(shape=(tuple([2] * len(thread)), tuple([2] * len(vals))), stride=(tuple(thread), tuple(vals)))


@triton.constexpr_function
def _blocked_scale_rows(rows):
    """Row bits of a cuBLAS-blocked scale image in physical dword order: the atom's row // 32 bits first."""
    return [r for r in (32, 64) if r < rows] + [r for r in (1, 2, 4, 8, 16) if r < rows]


@triton.constexpr_function
def _blocked_scale_bases(rows, sc):
    """Bases of a (rows, sc) scale image in the blocked atom's own byte order, K tiles above it.

    With 128 rows a K tile is a whole atom: byte (r, 4 t + g) sits at (r % 32) * 16 + (r // 32) * 4 + g,
    a copy instruction reads 256 contiguous bytes of one atom, and 16 consecutive rows are 16 bytes
    apart. A 64-row image omits the row-64 basis, so it holds one half of an atom with holes where the
    other half belongs in global memory and consecutive rows sit eight bytes apart in LDS. Either way
    the lanes of a copy stay inside one atom instead of walking K tiles, and the 16 rows of an MFMA
    scale read land in distinct banks.
    """
    rows_ = _blocked_scale_rows(rows)
    return [[0, 1], [0, 2]] + [[r, 0] for r in rows_] + [[0, 4 << i] for i in range((sc // 4).bit_length() - 1)]


@triton.constexpr_function
def _blocked_scale_copy_layout(rows, sc, threads):
    """Direct-to-LDS layout for ``_blocked_scale_bases``: one dword per lane, lanes in physical order."""
    flat = [sc * r for r in _blocked_scale_rows(rows)] + [4 << i for i in range((sc // 4).bit_length() - 1)]
    tbits = threads.bit_length() - 1
    thread = flat[:tbits] + [0] * max(0, tbits - len(flat))
    vals = [1, 2] + flat[tbits:]
    return tlx.layout(shape=(tuple([2] * len(thread)), tuple([2] * len(vals))), stride=(tuple(thread), tuple(vals)))


@triton.constexpr_function
def _scale_regs_layout(rows, sc, is_a, wm=4):
    """Every K tile's scales of a (rows, sc) image in registers, for [4, 1] MFMA warps and 32-column dots.

    Lanes hold (row % 16, K group); the registers hold the K tiles, then the
    remaining row bits. Dropping the K-tile registers leaves the per-dot MFMA
    scale layout: A rows split over the waves (16-row tiles round-robin), B
    rows (output columns) broadcast to all waves.
    """
    lane = [sc, 2 * sc, 4 * sc, 8 * sc, 1, 2]
    tiles = [4 << i for i in range((sc // 4).bit_length() - 1)]
    wb = wm.bit_length() - 1
    if is_a:
        warp = [16 * sc * (1 << i) for i in range(wb)]
        regs = tiles + [sc * 16 * (1 << i) for i in range(wb, 3) if 16 * (1 << i) < rows]
    else:
        warp = [0] * wb
        regs = tiles + [sc * r for r in (16, 32, 64) if r < rows]
    thread = lane + warp
    return tlx.layout(shape=(tuple([2] * len(thread)), tuple([2] * len(regs))), stride=(tuple(thread), tuple(regs)))


@triton.constexpr_function
def _store_layout(rows, wm, vec=8):
    """Store layout of a (rows, 32) tile: ``vec`` consecutive columns (16 bytes) per lane, rows across lanes."""
    lane = [vec << i for i in range((32 // vec).bit_length() - 1)]
    r = 1
    while len(lane) < 6:
        lane.append(32 * r)
        r *= 2
    nw = wm.bit_length() - 1
    warp = [32 * (r << i) for i in range(nw)]
    r <<= nw
    regs = [1 << i for i in range(vec.bit_length() - 1)]
    while r < rows:
        regs.append(32 * r)
        r *= 2
    return tlx.layout(shape=(tuple([2] * len(lane + warp)), tuple([2] * len(regs))),
                      stride=(tuple(lane + warp), tuple(regs)))


@triton.jit
def _stage_offsets(ROWS: tl.constexpr, TILES: tl.constexpr, K: tl.constexpr, THREADS: tl.constexpr, row_limit):
    """Global byte offsets (and row mask) of one stage: row r, slot j -> K tile j // 128, packed segment byte."""
    lay: tl.constexpr = _chunked_copy_layout(ROWS, 128 * TILES, THREADS, 16)
    r = tl.arange(0, ROWS)[:, None]
    j = tl.arange(0, 128 * TILES)[None, :]
    off = r * K + (j // 128) * 96 + ((j % 128) // 32) * 24 + j % 32
    zero = tlx.require_layout(tl.zeros([ROWS, 128 * TILES], tl.uint8), lay)
    return (tlx.require_layout(off, lay), tlx.require_layout((r < row_limit) & (j >= 0),
                                                             lay), zero, tlx.require_layout((j // 128) + r * 0, lay))


@triton.jit
def _stage_mask(mask, k_tile, s: tl.constexpr, TILES: tl.constexpr, n_tiles):
    """Row mask narrowed to the K tiles of stage ``s`` that exist in this split.

    A stage can straddle the end of K when ``TILES > 1``; the operand rows'
    padding past K is unpublished, so those tiles must take ``other=zero``
    rather than copy padding bytes under their neutral scales.
    """
    if TILES == 1:
        return mask & (s < n_tiles)
    return mask & (s * TILES + k_tile < n_tiles)


@triton.jit
def _copy_scales(dst, S, row0, rows_valid, kt0, ROWS: tl.constexpr, SC: tl.constexpr, K: tl.constexpr,
                 THREADS: tl.constexpr, BLOCKED: tl.constexpr, ALIAS: tl.constexpr, PADDED: tl.constexpr = True):
    """Copy K tiles ``kt0 ..`` of the scales of rows ``row0 ..`` into the (ROWS, SC) LDS image ``dst``.

    ``PADDED`` is false for an unpadded (linear) image, which can't take the contiguity hint either.
    """
    if BLOCKED:
        lay: tl.constexpr = _blocked_scale_copy_layout(ROWS, SC, THREADS)
    elif ALIAS:
        lay: tl.constexpr = _chunked_copy_layout(ROWS, SC, THREADS, 4)
    else:
        lay: tl.constexpr = _rowmajor_scale_copy_layout(ROWS, SC, THREADS)
    r = tl.arange(0, ROWS)[:, None]
    c = tl.arange(0, SC)[None, :]
    tile = kt0 + c // 4
    if BLOCKED:
        # cuBLAS-blocked: one 512-byte atom per 128 rows and K tile, byte (r, g) at (r % 32) * 16 + (r // 32) * 4 + g.
        row = row0 + r
        off = ((row // 128) * (K // 128) + tile) * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + c % 4
        base = S
    else:
        off = r * (K // 32) + tile * 4 + c % 4
        base = S + row0 * (K // 32)
    mask = (r < rows_valid) & (tile < K // 128)
    if ALIAS or not PADDED:
        # The contiguity hint needs a direct view of a padded allocation; a shared image is a reinterpreted
        # ring slot (InsertRequireLayout rejects the hint there).
        tlx.buffer_load_to_local(dst, base, tlx.require_layout(off, lay), mask=tlx.require_layout(mask, lay))
    else:
        tlx.buffer_load_to_local(dst, base, tlx.require_layout(off, lay), mask=tlx.require_layout(mask, lay),
                                 contiguity=4)


@triton.jit
def _read_operands(a_s, b_s, t: tl.constexpr, BM: tl.constexpr, NSUB: tl.constexpr, TILES: tl.constexpr,
                   NBUF: tl.constexpr):
    """K tile ``t``'s A operand and its ``NSUB`` 32-column B operands, from the stage ring."""
    abuf = tlx.local_view(a_s, (t // TILES) % NBUF)
    bbuf = tlx.local_view(b_s, (t // TILES) % NBUF)
    a = tlx.local_load(tlx.local_slice(abuf, [0, 128 * (t % TILES)], [BM, 128]), relaxed=True)
    bs = tl.tuple([])
    for j in tl.static_range(NSUB):
        bs += tl.tuple([
            tlx.local_load(tlx.local_trans(tlx.local_slice(bbuf, [32 * j, 128 * (t % TILES)], [32, 128])), relaxed=True)
        ])
    return a, bs


@triton.jit
def _store_tile(accs, C, WS, pn, split, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, NSUB: tl.constexpr,
                SPLIT: tl.constexpr, WM: tl.constexpr, mma: tl.constexpr):
    """Store the ``NSUB`` (BM, 32) accumulators of column block ``pn``: BF16 output, or split ``split``'s FP32
    partial."""
    st_lay: tl.constexpr = _store_layout(BM, WM)
    st32: tl.constexpr = _store_layout(BM, WM, 4)
    cm = tl.arange(0, BM)[:, None]
    for j in tl.static_range(NSUB):
        acc = tlx.require_layout(accs[j], mma)
        cn = pn * BN + 32 * j + tl.arange(0, 32)[None, :]
        mask = (cm < M) & (cn < N)
        if SPLIT > 1:
            tlx.buffer_store(tlx.require_layout(acc, st32), WS + split.to(tl.int64) * M * N,
                             tlx.require_layout(cm * N + cn, st32), mask=tlx.require_layout(mask, st32))
        else:
            # 16-byte stores: each lane writes 8 consecutive columns of one row.
            val = tlx.require_layout(acc.to(tl.bfloat16), st_lay)
            offs = tlx.require_layout(cm * N + cn, st_lay)
            tlx.buffer_store(val, C, offs, mask=tlx.require_layout(mask, st_lay))


@triton.jit
def _gemm_mxfp6_short_m(A, B, C, WS, SA, SB, M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                        BNB: tl.constexpr, TILES: tl.constexpr, NBUF: tl.constexpr, SPLIT: tl.constexpr,
                        KTS: tl.constexpr, SC: tl.constexpr, BLOCKED: tl.constexpr, A_FORMAT: tl.constexpr,
                        B_FORMAT: tl.constexpr, ALIAS: tl.constexpr, READ_AHEAD: tl.constexpr, WM: tl.constexpr = 4,
                        CHUNK: tl.constexpr = 0):
    THREADS: tl.constexpr = 64 * WM
    NSUB: tl.constexpr = BN // 32
    KT: tl.constexpr = K // 128
    NS: tl.constexpr = KTS // TILES
    STEP: tl.constexpr = 96 * TILES
    GN: tl.constexpr = triton.cdiv(N, BN)
    tl.static_assert(KTS % TILES == 0 and BN % 32 == 0 and BN <= BNB and NBUF >= 3)
    pid = tl.program_id(0)
    pn = pid % GN
    split = pid // GN
    kt0 = split * KTS
    n_tiles = tl.minimum(KT - kt0, KTS)
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [WM, 1])
    a_lay: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases([[1024, 16]], _chunked_bases(BM, 128 * TILES),
                                                                       [BM, 128 * TILES])
    b_lay: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases([[1024, 16]], _chunked_bases(BNB, 128 * TILES),
                                                                       [BNB, 128 * TILES])
    # Scale images: cuBLAS-blocked ones keep each K tile's atom contiguous; natural ones are row-major with
    # 4 bytes of pad per 256 bytes, or, when they share the ring's last slot (ALIAS), use the stage padding.
    if BLOCKED:
        sa_bases: tl.constexpr = _blocked_scale_bases(BM, SC)
        sb_bases: tl.constexpr = _blocked_scale_bases(BNB, SC)
        s_pad: tl.constexpr = [[1024, 16]]
    elif ALIAS:
        sa_bases: tl.constexpr = _chunked_bases(BM, SC)
        sb_bases: tl.constexpr = _chunked_bases(BNB, SC)
        s_pad: tl.constexpr = [[1024, 16]]
    else:
        sa_bases: tl.constexpr = _rowmajor_bases(BM, SC)
        sb_bases: tl.constexpr = _rowmajor_bases(BNB, SC)
        s_pad: tl.constexpr = [[256, 4]]
    sa_lds: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(s_pad, sa_bases, [BM, SC])
    sb_lds: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(s_pad, sb_bases, [BNB, SC])
    a_s = tlx.local_alloc((BM, 128 * TILES), tl.uint8, NBUF, layout=a_lay)
    b_s = tlx.local_alloc((BNB, 128 * TILES), tl.uint8, NBUF, layout=b_lay)
    if ALIAS:
        # The scale images are dead once loaded into registers, before the first copy into the ring's
        # last slot, so they can live in that slot (same rows, no wider, same padding).
        tl.static_assert(SC <= 128 * TILES)
        sa_s = tlx.local_reinterpret(tlx.local_view(a_s, NBUF - 1), tl.uint8, [BM, SC], layout=sa_lds)
        sb_s = tlx.local_reinterpret(tlx.local_view(b_s, NBUF - 1), tl.uint8, [BNB, SC], layout=sb_lds)
    else:
        sa_s = tlx.local_view(tlx.local_alloc((BM, SC), tl.uint8, 1, layout=sa_lds), 0)
        sb_s = tlx.local_view(tlx.local_alloc((BNB, SC), tl.uint8, 1, layout=sb_lds), 0)

    if KT % KTS != 0:
        # The last split's K tiles past the end of K read the scale image unwritten: fill it with the
        # neutral E8M0 scale first so that their zero-filled operands contribute nothing.
        tlx.local_store(sa_s, tl.full((BM, SC), 127, tl.uint8))
        tlx.local_store(sb_s, tl.full((BNB, SC), 127, tl.uint8))
    _copy_scales(sa_s, SA, 0, M, kt0, BM, SC, K, THREADS, BLOCKED, ALIAS)
    _copy_scales(sb_s, SB, pn * BN, tl.minimum(N - pn * BN, BN), kt0, BNB, SC, K, THREADS, BLOCKED, ALIAS)
    tlx.async_load_commit_group()

    a_off, a_mask, zero_a, a_k = _stage_offsets(BM, TILES, K, THREADS, M)
    b_off, b_mask, zero_b, b_k = _stage_offsets(BNB, TILES, K, THREADS, tl.minimum(N - pn * BN, BN))
    a_base = A + kt0 * 96
    b_base = B + pn.to(tl.int64) * BN * K + kt0 * 96
    for s in tl.static_range(NBUF - 1):
        if s < NS:
            tlx.buffer_load_to_local(tlx.local_view(b_s, s), b_base + s * STEP, b_off,
                                     mask=_stage_mask(b_mask, b_k, s, TILES, n_tiles), other=zero_b, contiguity=16)
            tlx.buffer_load_to_local(tlx.local_view(a_s, s), a_base + s * STEP, a_off,
                                     mask=_stage_mask(a_mask, a_k, s, TILES, n_tiles), other=zero_a, contiguity=16)
        tlx.async_load_commit_group()
    tlx.async_load_wait_group(NBUF - 2)
    # Scales go to registers in chunks of CHUNK K tiles (all at once when CHUNK == 0, e.g. when the images
    # share a ring slot): chunk c is read from LDS AHEAD tiles before its first use, behind the MFMAs.
    CT: tl.constexpr = SC // 4 if CHUNK == 0 else CHUNK
    AHEAD: tl.constexpr = 2
    sa_lay: tl.constexpr = _scale_regs_layout(BM, 4 * CT, True, WM)
    sb_lay: tl.constexpr = _scale_regs_layout(BNB, 4 * CT, False, WM)
    sa_ch = tl.tuple([tlx.local_load(tlx.local_slice(sa_s, [0, 0], [BM, 4 * CT]), layout=sa_lay, relaxed=True)])
    sb_ch = tl.tuple([tlx.local_load(tlx.local_slice(sb_s, [0, 0], [BNB, 4 * CT]), layout=sb_lay, relaxed=True)])

    # Operands of K tile t + 1 are read from LDS while tile t's MFMAs run, so a stage must be resident one
    # tile before its first use: wait for it, then refill the slot of the stage before the current one.
    if not READ_AHEAD:
        # The last slot (which may hold the scale images until they are in registers) is filled now.
        if NBUF - 1 < NS:
            tlx.buffer_load_to_local(tlx.local_view(b_s, NBUF - 1), b_base + (NBUF - 1) * STEP, b_off,
                                     mask=_stage_mask(b_mask, b_k, NBUF - 1, TILES,
                                                      n_tiles), other=zero_b, contiguity=16)
            tlx.buffer_load_to_local(tlx.local_view(a_s, NBUF - 1), a_base + (NBUF - 1) * STEP, a_off,
                                     mask=_stage_mask(a_mask, a_k, NBUF - 1, TILES,
                                                      n_tiles), other=zero_a, contiguity=16)
        tlx.async_load_commit_group()
    a, bs = _read_operands(a_s, b_s, 0, BM, NSUB, TILES, NBUF)
    accs = tl.tuple([tl.zeros((BM, 32), tl.float32) for _ in range(NSUB)])
    for t in tl.static_range(KTS):
        s = t // TILES
        if not READ_AHEAD and t % TILES == 0 and t > 0:
            # Without read-ahead a stage must be resident when its first tile is read; the slot of the
            # previous stage is then free for the stage NBUF - 1 ahead.
            tlx.async_load_wait_group(NBUF - 2)
            if s + NBUF - 1 < NS:
                tlx.buffer_load_to_local(tlx.local_view(b_s, (s + NBUF - 1) % NBUF), b_base + (s + NBUF - 1) * STEP,
                                         b_off, mask=_stage_mask(b_mask, b_k, s + NBUF - 1, TILES,
                                                                 n_tiles), other=zero_b, contiguity=16)
                tlx.buffer_load_to_local(tlx.local_view(a_s, (s + NBUF - 1) % NBUF), a_base + (s + NBUF - 1) * STEP,
                                         a_off, mask=_stage_mask(a_mask, a_k, s + NBUF - 1, TILES,
                                                                 n_tiles), other=zero_a, contiguity=16)
            tlx.async_load_commit_group()
            a, bs = _read_operands(a_s, b_s, t, BM, NSUB, TILES, NBUF)
        elif not READ_AHEAD and t > 0:
            a, bs = _read_operands(a_s, b_s, t, BM, NSUB, TILES, NBUF)
        if READ_AHEAD and t % TILES == TILES - 1 and t + 1 < KTS:
            tlx.async_load_wait_group(NBUF - 3)
            if s + NBUF - 1 < NS:
                tlx.buffer_load_to_local(tlx.local_view(b_s, (s + NBUF - 1) % NBUF), b_base + (s + NBUF - 1) * STEP,
                                         b_off, mask=_stage_mask(b_mask, b_k, s + NBUF - 1, TILES,
                                                                 n_tiles), other=zero_b, contiguity=16)
                tlx.buffer_load_to_local(tlx.local_view(a_s, (s + NBUF - 1) % NBUF), a_base + (s + NBUF - 1) * STEP,
                                         a_off, mask=_stage_mask(a_mask, a_k, s + NBUF - 1, TILES,
                                                                 n_tiles), other=zero_a, contiguity=16)
            tlx.async_load_commit_group()
        if READ_AHEAD and t + 1 < KTS:
            a_next, bs_next = _read_operands(a_s, b_s, t + 1, BM, NSUB, TILES, NBUF)
        if CHUNK > 0 and t % CT == CT - AHEAD and t + AHEAD < KTS:
            sa_ch += tl.tuple([
                tlx.local_load(tlx.local_slice(sa_s, [0, 4 * (t + AHEAD)], [BM, 4 * CT]), layout=sa_lay, relaxed=True)
            ])
            sb_ch += tl.tuple([
                tlx.local_load(tlx.local_slice(sb_s, [0, 4 * (t + AHEAD)], [BNB, 4 * CT]), layout=sb_lay, relaxed=True)
            ])
        sa = tlx.extract_slice(sa_ch[t // CT], [BM, 4], [0, 4 * (t % CT)])
        new = tl.tuple([])
        for j in tl.static_range(NSUB):
            sb = tlx.extract_slice(sb_ch[t // CT], [32, 4], [32 * j, 4 * (t % CT)])
            new += tl.tuple([tlx.dot_scaled(a, sa, A_FORMAT, bs[j], sb, B_FORMAT, accs[j], fp6_packed=True)])
        accs = new
        if READ_AHEAD and t + 1 < KTS:
            a = a_next
            bs = bs_next

    _store_tile(accs, C, WS, pn, split, M, N, BM, BN, NSUB, SPLIT, WM, mma)


@triton.constexpr_function
def _dense_idx_layout(rows, wm, is_a):
    """Word image (1, rows * 16) of a dot operand: element e = 16 * row + 4 * chunk + i.

    Lanes hold rows 0..15 and the four 32-value chunks of a K tile; registers hold a chunk's words (word 3
    repeats word 2: the operand's 8 ignored bytes) and the remaining row bits. A rows are split over the
    waves, B rows (output columns) are broadcast to them.
    """
    rb = rows.bit_length() - 1
    nw = wm.bit_length() - 1
    lane = [16, 32, 64, 128, 4, 8]
    if is_a:
        warp = [16 << (4 + i) for i in range(nw)]
        regs = [1, 2] + [16 << b for b in range(4 + nw, rb)]
    else:
        warp = [0] * nw
        regs = [1, 2] + [16 << b for b in range(4, rb)]
    thread = lane + warp
    return tlx.layout(shape=(tuple([2] * len(thread)), tuple([2] * len(regs))), stride=(tuple(thread), tuple(regs)))


@triton.jit
def _bytes_of(w):
    """(..., 8) bytes of uint64 words, [..., a, b, c] = byte 4a + 2b + c."""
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
def _dense_copy_stage(D, dst_w: tl.constexpr, ROWS: tl.constexpr, src, KW: tl.constexpr, row_limit, k_lim,
                      CW: tl.constexpr):
    """Copy a pair stage (K tiles 2s, 2s + 1) of ``ROWS`` rows into words ``dst_w ..`` of ``D``.

    A row is 24 words (192 B, twelve 16-B lanes) in four 48-B blocks rotated by ``(row % 16) // 4``, so the
    K chunk read by 16 consecutive rows spreads over the LDS banks. Copies run in CW-word slices (one lane
    per thread), which must start at a multiple of their size. Masked lanes (rows past ``row_limit``, K
    tiles past ``k_lim``) read out of bounds and land as zeros.
    """
    W: tl.constexpr = -(-(ROWS * 24) // CW) * CW
    for i in tl.static_range(W // CW):
        e = tl.arange(0, CW)[None, :]
        q = (CW * i) // 2 + e // 2
        r = q // 12
        sl = q % 12
        b = (sl // 3 + 4 - (r % 16) // 4) % 4
        off = r * KW + (3 * b + sl % 3) * 2 + e % 2
        mask = (r < row_limit) & (b // 2 < k_lim)
        tlx.buffer_load_to_local(tlx.local_slice(D, [0, dst_w + CW * i], [1, CW]), src, off, mask=mask,
                                 other=tl.zeros_like(off).to(tl.uint64))


@triton.jit
def _dense_operand(D, base: tl.constexpr, t: tl.constexpr, ROWS: tl.constexpr, LAY: tl.constexpr):
    """K tile ``t`` (0 or 1) of the pair stage at word ``base`` as (ROWS, 128) fp6_packed bytes."""
    e = tlx.require_layout(tl.arange(0, ROWS * 16)[None, :], LAY)
    r = e // 16
    j = e % 16
    c = j // 4
    idx = base + 24 * r + 6 * ((2 * t + c // 2 + (r % 16) // 4) % 4) + 3 * (c % 2) + tl.minimum(j % 4, 2)
    words = tl.reshape(tlx.local_gather(D, tlx.require_layout(idx, LAY), 1), (ROWS, 16))
    return tl.reshape(_bytes_of(words), (ROWS, 128))


@triton.jit
def _dense_operands(D, abase: tl.constexpr, bbase: tl.constexpr, t: tl.constexpr, BM: tl.constexpr, NSUB: tl.constexpr,
                    lay_a: tl.constexpr, lay_b: tl.constexpr, dot_a: tl.constexpr, dot_b: tl.constexpr):
    a = tlx.require_layout(_dense_operand(D, abase, t, BM, lay_a), dot_a)
    bs = tl.tuple([])
    for j in tl.static_range(NSUB):
        bs += tl.tuple([tlx.require_layout(tl.trans(_dense_operand(D, bbase + 768 * j, t, 32, lay_b)), dot_b)])
    return a, bs


@triton.jit
def _gemm_mxfp6_short_m_dense(A, B, C, WS, SA, SB, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
                              BN: tl.constexpr, BNB: tl.constexpr, NBUF: tl.constexpr, SPLIT: tl.constexpr,
                              KTS: tl.constexpr, SC: tl.constexpr, BLOCKED: tl.constexpr, A_FORMAT: tl.constexpr,
                              B_FORMAT: tl.constexpr, DW: tl.constexpr, SAW: tl.constexpr, SBW: tl.constexpr,
                              CHUNK: tl.constexpr, PAD_SCALES: tl.constexpr, WM: tl.constexpr = 4):
    """``_gemm_mxfp6_short_m`` with dense operand stages: K tiles move in pairs, 96 B per row and K tile.

    ``A`` and ``B`` are uint64 views. Each pair stage is copied with full 16-B lanes (A rows past M are not
    copied at all) into one (1, DW) uint64 buffer, A stages first, and operands are read with uint64
    gathers. The next K tile's operands are read while the current tile's MFMAs run; a stage's slot is
    refilled as soon as its last tile's operands are in registers.
    """
    THREADS: tl.constexpr = 64 * WM
    NSUB: tl.constexpr = BN // 32
    KT: tl.constexpr = K // 128
    NS: tl.constexpr = KTS // 2
    KW: tl.constexpr = K // 8
    GN: tl.constexpr = triton.cdiv(N, BN)
    A_ROWS: tl.constexpr = M if M < BM else BM
    BBASE: tl.constexpr = NBUF * SAW
    tl.static_assert(KTS % 2 == 0 and BN % 32 == 0 and BN <= BNB and NBUF >= 2)
    pid = tl.program_id(0)
    pn = pid % GN
    split = pid // GN
    kt0 = split * KTS
    n_tiles = tl.minimum(KT - kt0, KTS)
    mma: tl.constexpr = tlx.amd_mfma_layout(4, [16, 16, 128], True, [WM, 1])
    dot_a: tl.constexpr = tlx.dot_operand_layout(0, mma, k_width=32)
    dot_b: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=32)
    lay_a: tl.constexpr = _dense_idx_layout(BM, WM, True)
    lay_b: tl.constexpr = _dense_idx_layout(32, WM, False)
    D = tlx.local_alloc((1, DW), tl.uint64, 1)[0]

    if BLOCKED:
        sa_bases: tl.constexpr = _blocked_scale_bases(BM, SC)
        sb_bases: tl.constexpr = _blocked_scale_bases(BNB, SC)
        s_pad: tl.constexpr = [[1024, 16]]
    else:
        sa_bases: tl.constexpr = _rowmajor_bases(BM, SC)
        sb_bases: tl.constexpr = _rowmajor_bases(BNB, SC)
        s_pad: tl.constexpr = [[256, 4]]
    if PAD_SCALES:
        sa_lds: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(s_pad, sa_bases, [BM, SC])
        sb_lds: tl.constexpr = tlx.padded_shared_layout_encoding.with_bases(s_pad, sb_bases, [BNB, SC])
    else:
        sa_lds: tl.constexpr = tlx.shared_linear_layout_encoding(sa_bases, [], alignment=16)
        sb_lds: tl.constexpr = tlx.shared_linear_layout_encoding(sb_bases, [], alignment=16)
    sa_s = tlx.local_view(tlx.local_alloc((BM, SC), tl.uint8, 1, layout=sa_lds), 0)
    sb_s = tlx.local_view(tlx.local_alloc((BNB, SC), tl.uint8, 1, layout=sb_lds), 0)
    if KT % KTS != 0:
        tlx.local_store(sa_s, tl.full((BM, SC), 127, tl.uint8))
        tlx.local_store(sb_s, tl.full((BNB, SC), 127, tl.uint8))
    _copy_scales(sa_s, SA, 0, M, kt0, BM, SC, K, THREADS, BLOCKED, False, PAD_SCALES)
    _copy_scales(sb_s, SB, pn * BN, tl.minimum(N - pn * BN, BN), kt0, BNB, SC, K, THREADS, BLOCKED, False, PAD_SCALES)
    tlx.async_load_commit_group()

    b_rows = tl.minimum(N - pn * BN, BN)
    a_src = A + kt0 * 12
    b_src = B + pn.to(tl.int64) * BN * KW + kt0 * 12
    for s in tl.static_range(NBUF):
        if s < NS:
            _dense_copy_stage(D, BBASE + s * SBW, BN, b_src + s * 24, KW, b_rows, n_tiles - 2 * s, 2 * THREADS)
            _dense_copy_stage(D, s * SAW, A_ROWS, a_src + s * 24, KW, M, n_tiles - 2 * s, 2 * THREADS)
        tlx.async_load_commit_group()
    tlx.async_load_wait_group(NBUF - 1)
    CT: tl.constexpr = SC // 4 if CHUNK == 0 else CHUNK
    AHEAD: tl.constexpr = 2
    sa_lay: tl.constexpr = _scale_regs_layout(BM, 4 * CT, True, WM)
    sb_lay: tl.constexpr = _scale_regs_layout(BNB, 4 * CT, False, WM)
    sa_ch = tl.tuple([tlx.local_load(tlx.local_slice(sa_s, [0, 0], [BM, 4 * CT]), layout=sa_lay, relaxed=True)])
    sb_ch = tl.tuple([tlx.local_load(tlx.local_slice(sb_s, [0, 0], [BNB, 4 * CT]), layout=sb_lay, relaxed=True)])

    a, bs = _dense_operands(D, 0, BBASE, 0, BM, NSUB, lay_a, lay_b, dot_a, dot_b)
    accs = tl.tuple([tl.zeros((BM, 32), tl.float32) for _ in range(NSUB)])
    for t in tl.static_range(KTS):
        s = t // 2
        if CHUNK > 0 and t % CT == CT - AHEAD and t + AHEAD < KTS:
            sa_ch += tl.tuple([
                tlx.local_load(tlx.local_slice(sa_s, [0, 4 * (t + AHEAD)], [BM, 4 * CT]), layout=sa_lay, relaxed=True)
            ])
            sb_ch += tl.tuple([
                tlx.local_load(tlx.local_slice(sb_s, [0, 4 * (t + AHEAD)], [BNB, 4 * CT]), layout=sb_lay, relaxed=True)
            ])
        if t % 2 == 1 and t + 1 < KTS:
            # Tile t's operands are in registers: refill its stage's slot.
            if s + NBUF < NS:
                _dense_copy_stage(D, BBASE + (s % NBUF) * SBW, BN, b_src + (s + NBUF) * 24, KW, b_rows,
                                  n_tiles - 2 * (s + NBUF), 2 * THREADS)
                _dense_copy_stage(D, (s % NBUF) * SAW, A_ROWS, a_src + (s + NBUF) * 24, KW, M, n_tiles - 2 * (s + NBUF),
                                  2 * THREADS)
            tlx.async_load_commit_group()
        if t % 2 == 0 and t + 1 < KTS:
            a_n, bs_n = _dense_operands(D, (s % NBUF) * SAW, BBASE + (s % NBUF) * SBW, 1, BM, NSUB, lay_a, lay_b, dot_a,
                                        dot_b)
        sa = tlx.extract_slice(sa_ch[t // CT], [BM, 4], [0, 4 * (t % CT)])
        new = tl.tuple([])
        for j in tl.static_range(NSUB):
            sb = tlx.extract_slice(sb_ch[t // CT], [32, 4], [32 * j, 4 * (t % CT)])
            new += tl.tuple([tlx.dot_scaled(a, sa, A_FORMAT, bs[j], sb, B_FORMAT, accs[j], fp6_packed=True)])
        accs = new
        if t % 2 == 1 and t + 1 < KTS:
            # Wait for stage s + 1 (Membar publishes every wave's copies after the wait), read its first tile.
            tlx.async_load_wait_group(NBUF - 1)
            a_n, bs_n = _dense_operands(D, ((s + 1) % NBUF) * SAW, BBASE + ((s + 1) % NBUF) * SBW, 0, BM, NSUB, lay_a,
                                        lay_b, dot_a, dot_b)
        if t + 1 < KTS:
            a = a_n
            bs = bs_n

    _store_tile(accs, C, WS, pn, split, M, N, BM, BN, NSUB, SPLIT, WM, mma)


@triton.jit
def _reduce_partials(WS, C, MN, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    """``C = sum(WS[s] for s in 0 .. SPLIT - 1)`` in split order, as BF16."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    total = tl.load(WS + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT):
        total += tl.load(WS + s * MN + offs, mask=mask, other=0.0)
    tl.store(C + offs, total.to(tl.bfloat16), mask=mask)


# Per-shape configs: (N, K) -> (BN, TILES, NBUF, SPLIT).
# K tiles per program at most: the scale image (rows x 4 * K tiles bytes) and the unrolled K loop grow with it.
# 28 is what the tests cover (the tuned 15360x3584 program and a default-shaped 28-tile case); a larger
# cap would route untested register pressure, since this version loads every scale into registers up front.
_MAX_KTS = 28
_LDS_BYTES = 160 * 1024

_CONFIGS = {
    (23040, 1792): (96, 1, 4, 1),
    (22464, 1024): (96, 1, 4, 1),
    (15360, 3584): (64, 1, 4, 1),
    (14976, 1024): (64, 1, 4, 1),
    (3584, 25600): (128, 1, 3, 9),
    (3072, 18048): (96, 1, 4, 8),
}

# Shapes routed to the dense-stage kernel: (N, K) -> {M: (BN, NBUF, SPLIT)}, for the measured M values
# only (both scale layouts): the dense kernel sizes its A stages from M, so routing every M would also
# compile a fresh unrolled kernel for each batch size.
_DENSE_CONFIGS = {
    (15360, 3584): {85: (64, 3, 1), 128: (64, 2, 1)},
}

# The gathers' 64-bit LDS reads stay ds_read_b64 instead of being paired into ds_read2_b64 /
# ds_read2st64_b64, which read the rotated dense rows at about half the rate.
_DENSE_LLVM_CL_OPTS = "amdgpu-combine-ds-read-b64=false"


def _dense_config(M, N, K):
    return _DENSE_CONFIGS.get((N, K), {}).get(M)


def _launch_dense(a, a_scale, b, b_scale, out, a_format, b_format, blocked, config, scale_chunk):
    M, K = a.shape
    N = b.shape[0]
    if len(config) != 3:
        raise ValueError(f"a dense config is (BN, NBUF, SPLIT), got {config!r}; the packed kernel's "
                         "(BN, TILES, NBUF, SPLIT) doesn't translate")
    bn, nbuf, split = config
    wm = 4
    kt = K // 128
    kts = triton.cdiv(triton.cdiv(kt, split), 2) * 2
    split = triton.cdiv(kt, kts)
    bm = 64 if M <= 64 else 128
    bnb = triton.next_power_of_2(max(bn, 64))
    sc = triton.next_power_of_2(4 * kts)
    cw = 128 * wm
    saw = triton.cdiv(min(M, bm) * 24, cw) * cw
    sbw = triton.cdiv(bn * 24, cw) * cw
    # A rows past M read beyond their stage (into the B stages), not beyond the buffer.
    dw = triton.next_power_of_2(nbuf * (saw + sbw) + max(0, (bm - min(M, bm)) * 24 - nbuf * sbw))

    # Exact scale-image sizes, as PaddedSharedEncodingAttr::getPaddedSize computes them (16 bytes of
    # pad per 1 KiB blocked, 4 per 256 natural, none after the last element). Pad when that fits with
    # 1 KiB to spare; a config whose unpadded images don't fit either is an error here, not a compile
    # failure later.
    def _padded(nbytes):
        interval, pad = (1024, 16) if blocked else (256, 4)
        return nbytes + nbytes // interval * pad - (pad if nbytes % interval == 0 else 0)

    if dw * 8 + (bm + bnb) * sc > _LDS_BYTES:
        raise ValueError(f"dense config {config!r} needs {dw * 8 + (bm + bnb) * sc} bytes of LDS for "
                         f"M={M}, K={K}, over the {_LDS_BYTES} available")
    pad = dw * 8 + _padded(bm * sc) + _padded(bnb * sc) <= _LDS_BYTES - 1024
    chunk = 0 if scale_chunk == 0 else min(scale_chunk, sc // 4)
    grid = (triton.cdiv(N, bn) * split, )
    ws = torch.empty((split, M, N), device=a.device, dtype=torch.float32) if split > 1 else out
    _gemm_mxfp6_short_m_dense[grid](a.view(torch.uint64), b.view(torch.uint64), out, ws, a_scale.view(torch.uint8),
                                    b_scale.view(torch.uint8), M, N, K, bm, bn, bnb, nbuf, split, kts, sc, blocked,
                                    a_format, b_format, dw, saw, sbw, chunk, pad, wm, num_warps=wm, num_stages=1,
                                    matrix_instr_nonkdim=16, llvm_cl_opts=_DENSE_LLVM_CL_OPTS)
    if split > 1:
        _reduce_partials[(triton.cdiv(M * N, 2048), )](ws, out, M * N, split, 2048, num_warps=4)
    return out


def _default_config(M, N, K, cu_count):
    """A config for shapes outside the tuned table: 64 columns per program, K split to fill the CUs."""
    kt = K // 128
    split = max(1, min(16, cu_count // triton.cdiv(N, 64), kt // 8))
    return 64, 1, 4, max(split, triton.cdiv(kt, _MAX_KTS))


def _cu_count(a):
    return torch.cuda.get_device_properties(a.device).multi_processor_count


def _plan(M, N, K, config=None, cu_count=None):
    cfg = config or _CONFIGS.get((N, K))
    if cfg is None:
        if cu_count is None:
            raise ValueError("planning an untuned short-M shape needs the operand device's CU count")
        cfg = _default_config(M, N, K, cu_count)
    bn, tiles, nbuf, split = cfg[:4]
    wm = cfg[4] if len(cfg) > 4 else 4
    kt = K // 128
    kts = triton.cdiv(triton.cdiv(kt, split), tiles) * tiles
    split = triton.cdiv(kt, kts)
    return bn, tiles, nbuf, split, wm, kts


def supports(a, a_scale, b, b_scale, out, cu_count=None):
    """Whether ``mm_mxfp6_short_m`` handles this problem.

    M <= 128, whole 128-value K tiles, contiguous operands, scales and output (natural or cuBLAS-blocked
    scales), and at most ``_MAX_KTS`` K tiles per program. ``cu_count``
    defaults to the operand device's; pass it explicitly to plan CPU tensors.
    """
    M, K = a.shape
    N = b.shape[0]
    if not (1 <= M <= 128 and N >= 1 and K % 128 == 0):
        return False
    if not all(t.is_contiguous() for t in (a, a_scale, b, b_scale, out)):
        return False
    return _plan(M, N, K, cu_count=_cu_count(a) if cu_count is None and a.is_cuda else cu_count)[5] <= _MAX_KTS


def mm_mxfp6_short_m(a, a_scale, b, b_scale, out, a_format="e2m3", b_format="e3m2", blocked=False, config=None,
                     scale_chunk=8, dense=None):
    """``out = a @ b.T`` for M <= 128 (see the module docstring).

    ``a`` [M, K] and ``b`` [N, K] are dense-packed FP6 (K padded to the
    unpacked width), ``a_scale``/``b_scale`` natural [rows, K // 32] or, with
    ``blocked``, cuBLAS-blocked E8M0 scales. ``config`` overrides the tuned
    ``(BN, TILES, NBUF, SPLIT[, num_warps])``, or with ``dense`` the dense
    kernel's ``(BN, NBUF, SPLIT)``. ``dense`` (default: the shapes in
    ``_DENSE_CONFIGS``) selects the dense-stage kernel. ``scale_chunk`` is the
    number of K tiles of scales loaded into registers at a time: 0 for all at
    once, or a power of two of at least 2.
    """
    if not isinstance(scale_chunk, int) or isinstance(scale_chunk, bool) or not (scale_chunk == 0 or
                                                                                 (scale_chunk >= 2 and scale_chunk &
                                                                                  (scale_chunk - 1) == 0)):
        # The prefetch trigger never fires below 2, and a chunk that doesn't divide the power-of-two
        # scale image slices past its end.
        raise ValueError(f"scale_chunk must be 0 or a power of two of at least 2, got {scale_chunk!r}")
    M, K = a.shape
    N = b.shape[0]
    if dense:
        dense_cfg = config if config is not None else _dense_config(M, N, K)
        if dense_cfg is None:
            raise ValueError(f"dense=True needs a config, or a routed shape; M={M}, N={N}, K={K} isn't routed")
    else:
        dense_cfg = _dense_config(M, N, K) if dense is None and config is None else None
    if dense_cfg is not None:
        return _launch_dense(a, a_scale, b, b_scale, out, a_format, b_format, blocked, dense_cfg, scale_chunk)
    bn, tiles, nbuf, split, wm, kts = _plan(M, N, K, config, cu_count=_cu_count(a) if a.is_cuda else None)
    bm = 64 if M <= 64 else 128
    bnb = triton.next_power_of_2(max(bn, 64))
    sc = triton.next_power_of_2(4 * kts)

    # Share the ring's last slot with the scale images only when separate images would not fit in LDS.
    # Sizes are exact: each allocation pads by 16 bytes per 1 KiB (4 per 256 for a row-major natural
    # image), with no pad after the last element, matching PaddedSharedEncodingAttr::getPaddedSize.
    # The 4 KiB margin is then only slack for alignment and anything else the compiler allocates.
    def _padded(nbytes, interval=1024, pad=16):
        return nbytes + nbytes // interval * pad - (pad if nbytes % interval == 0 else 0)

    scale_pad = (1024, 16) if blocked else (256, 4)
    lds = (_padded(bm * 128 * tiles * nbuf) + _padded(bnb * 128 * tiles * nbuf) + _padded(bm * sc, *scale_pad) +
           _padded(bnb * sc, *scale_pad))
    alias = lds > _LDS_BYTES - 4096 and sc <= 128 * tiles
    chunk = 0 if alias or scale_chunk == 0 else min(scale_chunk, sc // 4)
    grid = (triton.cdiv(N, bn) * split, )
    ws = torch.empty((split, M, N), device=a.device, dtype=torch.float32) if split > 1 else out
    _gemm_mxfp6_short_m[grid](a, b, out, ws, a_scale.view(torch.uint8), b_scale.view(torch.uint8), M, N, K, bm, bn, bnb,
                              tiles, nbuf, split, kts, sc, blocked, a_format, b_format, alias, bn < 128, wm, chunk,
                              num_warps=wm, num_stages=1, matrix_instr_nonkdim=16)
    if split > 1:
        _reduce_partials[(triton.cdiv(M * N, 2048), )](ws, out, M * N, split, 2048, num_warps=4)
    return out
