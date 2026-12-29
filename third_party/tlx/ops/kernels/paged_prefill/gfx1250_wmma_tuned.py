"""Shared BF16 paged prefill pipeline for gfx1250 TLX, tuned variant.

Kept beside `gfx1250_wmma` (facebookexperimental/triton#5674) until the two are unified; the packed entry in
`gfx1250.py` picks one per shape (`_use_tuned`).

EXPLICIT selects descriptor Q loads, query-first CTA mapping and explicit
WMMA layouts. The direct-Q specialization uses inferred layouts. Both share
KV staging, visibility masks, softmax and recovery.

The explicit path normalizes the same BF16 probabilities used by PV; both
sums accumulate in FP32. Abnormal ranges replay stable online softmax in
smaller query chunks.
The interior omits masking when causal and window validity follow from its
bounds, peeling both possible left-edge window pages. Physical K/V pages are
complete; Q descriptor bounds cover ragged tails.

Q is contiguous [B,S,8*KVH,64]; K/V are [physical_pages,64,KVH,64]. The
int32 page table is [B,logical_pages] and must contain valid physical IDs.
The packed entry reads per-sequence lengths at runtime and supports AITER's
shuffled 5-D cache directly. Window 2048 includes self; window 0 means global.
Cached prefixes use bottom-right causal alignment.
"""

import torch
import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


# Built through `tlx` attributes inside constexpr functions so the kernels reference no module globals, which
# would keep Triton off its C launch path.
@triton.constexpr_function
def _wmma(warps):
    if warps == 2:
        return tlx.amd_wmma_layout([[1, 0]], [], instr_shape=(16, 16, 32))
    warp_bases = {1: [], 4: [[2, 0], [4, 0]]}.get(warps, [[2, 0], [4, 0], [8, 0]])
    return tlx.amd_wmma_layout(warp_bases, [[0, 1], [1, 0]], instr_shape=(16, 16, 32))


@triton.constexpr_function
def _qk_scale():
    # Softmax scale in log2 units. Scores stay raw QK dot products; the scale meets the subtraction of the center in
    # one FMA, and a maximum of raw scores times the scale equals the maximum of the rounded scaled scores.
    return 0.125 * 1.4426950408889634


@triton.constexpr_function
def _lin_kv():
    return tlx.swizzled_shared_layout_encoding(vectorSize=1, perPhase=1, maxPhase=1, order=[1, 0], numCTAs=[1, 1],
                                               numCTAsPerCGA=[1, 1], numCTASplit=[1, 1], numCTAOrder=[1, 0])


@triton.constexpr_function
def _padded_kv(pad):
    # Same layout as `with_identity_for([(64, pad)], [64, 64], [1, 0])`, whose body names a module global.
    return tlx.padded_shared_layout_encoding([64], [pad], order=[1, 0], shape=[64, 64], numCTAsPerCGA=[1, 1],
                                             numCTASplit=[1, 1], numCTAOrder=[0, 1])


@triton.jit
def _dot(a, b, c, *, EXPLICIT: tl.constexpr = True):
    if EXPLICIT:
        layout: tl.constexpr = _wmma(tlx.num_warps())
        aa = tlx.require_layout(a, tlx.dot_operand_layout(0, layout, k_width=8))
        bb = tlx.require_layout(b, tlx.dot_operand_layout(1, layout, k_width=8))
        cc = tlx.require_layout(c, layout)
        return tl.dot(aa, bb, cc)
    else:
        return tl.dot(a, b, c)


@triton.jit
def _scale_online(scores):
    # The max and exponent must use the same rounded FP32 scores. Prevent
    # fusion into score*scale-center after the maximum has been rounded.
    return tl.inline_asm_elementwise("v_mul_f32 $0, 0x3e38aa3b, $1;", constraints="=v,v", args=[scores],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _absolute_rows(rows, SQ, SK):
    # Padding is never stored. Clamp only those rows before adding a prefix
    # near INT32_MAX, keeping the causal/window masks in 32-bit registers.
    return tl.minimum(rows, SQ - 1) + (SK - SQ)


@triton.jit
def _mask_v(v, key_start, SK, *, EXPLICIT: tl.constexpr = True):
    # An inferred tail-mask layout can propagate back to V loads and add
    # LDS conversions. Keep four-wave masking in the dot-operand layout.
    if EXPLICIT and tlx.num_warps() >= 4:
        layout: tl.constexpr = tlx.dot_operand_layout(1, _wmma(4 if tlx.num_warps() == 4 else 8), k_width=8)
        idx = tlx.require_layout(tl.arange(0, v.shape[0]), tlx.slice_layout(layout, 1))
        v = tlx.require_layout(v, layout)
    else:
        idx = tl.arange(0, v.shape[0])
    return tl.where((key_start + idx)[:, None] < SK, v, 0.0)


@triton.jit
def _reference_center(maximum, BM: tl.constexpr):
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    # A center above the sampled maximum can erase individual BF16 weights
    # without making the denominator abnormal. Do not add exponent headroom.
    # Bounding finite centers also prevents FMA rounding differences between
    # the sampled and interior pages for extreme equal logits.
    if BM >= 512:
        # Keeping this tile finite preserves its faster register allocation;
        # its epilogue explicitly requests replay at the lower clamp.
        return tl.minimum(tl.maximum(maximum, -64.0), 64.0)
    else:
        # +inf makes every finite score's weight zero, requesting replay via
        # the existing denominator guard without an extra epilogue predicate.
        return tl.where(maximum < -64.0, float("inf"), tl.minimum(maximum, 64.0))


@triton.jit
def _consume(
    q,
    k,
    v,
    acc,
    maximum,
    denom,
    rows,
    key_start,
    SQ,
    SK,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    FIXED: tl.constexpr,
    MASK: tl.constexpr = True,
    VROW: tl.constexpr = 0,
    TAIL: tl.constexpr = True,
    *,
    EXPLICIT: tl.constexpr = True,
):
    scores = _dot(q, k, tl.zeros((q.shape[0], k.shape[1]), tl.float32), EXPLICIT=EXPLICIT)
    if not FIXED:
        scores = _scale_online(scores)
    if MASK:
        keys = key_start + tl.arange(0, 64)
        valid = keys[None, :] <= _absolute_rows(rows, SQ, SK)[:, None]
        if TAIL:
            valid &= keys[None, :] < SK
        if WINDOW:
            valid &= keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW
        scores = tl.where(valid, scores, -float("inf"))
    if TAIL:
        if SK % 64:
            # Zero masked values too: an unwritten final-page slot may hold NaN,
            # and zero probability alone does not prevent 0 * NaN in PV.
            v = _mask_v(v, key_start, SK, EXPLICIT=EXPLICIT)
    if FIXED:
        p, denom = _finish(scores, denom, maximum, BM, q.dtype, VROW, EXPLICIT=EXPLICIT)
        if EXPLICIT:
            denom = _den(p, denom, VROW)
        acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
        return acc, maximum, denom
    else:
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        # Only an all-masked row needs a finite center. Clamping finite
        # negative maxima would underflow every probability during recovery.
        center = tl.where(new_max == -float("inf"), 0.0, new_max)
        p = tl.exp2(scores - center[:, None])
        alpha = tl.exp2(maximum - center)
        denom = tl.fma(denom, alpha, tl.sum(p, 1))
        acc *= alpha[:, None]
        acc = _dot(p.to(q.dtype), v, acc, EXPLICIT=EXPLICIT)
        return acc, new_max, denom


@triton.jit
def _kgt(page, lo):
    """[rows, 64] mask of keys page * 64 + j > lo[row]. A WMMA lane holds 8-key runs whose offsets differ across
    lanes only in bit 3, so (j & 55) is a per-register constant and lo - page * 64 - (j & 8) a per-lane value:
    one compare per element and no per-element key registers (j = (j & 55) + (j & 8))."""
    j = tl.arange(0, 64)
    return (j & 55)[None, :] > (lo - page * 64)[:, None] - (j & 8)[None, :]


@triton.jit
def _kle(page, hi):
    """[rows, 64] mask of keys page * 64 + j <= hi[row] (see _kgt)."""
    j = tl.arange(0, 64)
    return (j & 55)[None, :] <= (hi - page * 64)[:, None] - (j & 8)[None, :]


@triton.jit
def _scores(
    q,
    k,
    rows,
    page,
    first_q,
    last_q,
    SQ,
    SK,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    SPLIT: tl.constexpr,
    SKM: tl.constexpr = True,
    KM: tl.constexpr = False,
    *,
    EXPLICIT: tl.constexpr = True,
):
    scores = _dot(q, k, tl.zeros((q.shape[0], k.shape[1]), tl.float32), EXPLICIT=EXPLICIT)
    partial = True
    if SPLIT:
        full = page * 64 + 63 <= first_q
        if WINDOW:
            full &= page * 64 > last_q - 1 - WINDOW
        partial = not full
    if partial:
        if KM:
            hi = _absolute_rows(rows, SQ, SK)
            if SKM:
                hi = tl.minimum(hi, SK - 1)
            valid = _kle(page, hi)
            if WINDOW:
                valid &= _kgt(page, _absolute_rows(rows, SQ, SK) - WINDOW)
        else:
            keys = page * 64 + tl.arange(0, 64)
            valid = keys[None, :] <= _absolute_rows(rows, SQ, SK)[:, None]
            if SKM:
                # Rows < SQ already exclude keys >= SK; this bound only matters for padding rows.
                valid &= keys[None, :] < SK
            if WINDOW:
                valid &= keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW
        scores = tl.where(valid, scores, -float("inf"))
    return scores


@triton.jit
def _exp2_poly(x, DEG4: tl.constexpr):
    # exp2 on the VALU (relieves the transcendental unit): round-to-nearest split
    # x = j + f with f in [-0.5, 0.5], minimax 2^f, then add j to the exponent.
    # Relative error 7.5e-5 (degree 3) / 2.7e-6 (degree 4), far below the BF16
    # rounding of p. Clamping at -127 keeps the exponent add in range (2^-127 ~ 0).
    x = tl.maximum(x, -127.0)
    t = x + 12582912.0
    f = x - (t - 12582912.0)
    if DEG4:
        p = tl.fma(
            tl.fma(tl.fma(tl.fma(0.009570085443556309, f, 0.05591784790158272), f, 0.240247443318367), f,
                   0.6931217908859253), f, 0.9999992847442627)
    else:
        p = tl.fma(tl.fma(tl.fma(0.05517148599028587, f, 0.24261091649532318), f, 0.6932609677314758), f,
                   0.9999280571937561)
    bits = p.to(tl.int32, bitcast=True) + (t.to(tl.int32, bitcast=True) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _cols(x, start: tl.constexpr, width: tl.constexpr):
    mma: tl.constexpr = _wmma(tlx.num_warps())
    x = tlx.require_layout(x, mma, pin=False)
    return tlx.extract_slice(x, [x.shape[0], width], [0, start])


@triton.jit
def _exp2_mix(x, POLY: tl.constexpr, DEG4: tl.constexpr):
    # POLY of the four 16-column subtiles use the VALU polynomial, the rest v_exp_f32.
    if POLY == 0:
        return tl.exp2(x)
    elif POLY == 4:
        return _exp2_poly(x, DEG4)
    elif POLY == 2:
        return tlx.release_layout(_cat(_exp2_poly(_cols(x, 0, 32), DEG4), tl.exp2(_cols(x, 32, 32))))
    elif POLY == 1:
        a = _cat(_exp2_poly(_cols(x, 0, 16), DEG4), tl.exp2(_cols(x, 16, 16)))
        return tlx.release_layout(_cat(a, tl.exp2(_cols(x, 32, 32))))
    else:
        a = _cat(_exp2_poly(_cols(x, 0, 16), DEG4), tl.exp2(_cols(x, 16, 16)))
        return tlx.release_layout(_cat(a, _exp2_poly(_cols(x, 32, 32), DEG4)))


@triton.jit
def _finish(scores, denom, maximum, BM: tl.constexpr, DTYPE: tl.constexpr, VROW: tl.constexpr = False,
            CAST: tl.constexpr = True, POLY: tl.constexpr = 0, DEG4: tl.constexpr = False, *,
            EXPLICIT: tl.constexpr = True):
    p = _exp2_mix(tl.fma(scores, _qk_scale(), -maximum[:, None]), POLY, DEG4)
    if not EXPLICIT:
        parts = tl.reshape(p, [BM, 2, 4, 8])
        denom += tl.sum(tl.sum(parts, 3), 1)
    elif VROW == 1:
        # Row sums from the FP32 probabilities: fold the four 16-column
        # subtiles each lane holds; the 16 partial columns reduce once at the end.
        denom += tl.sum(tl.reshape(p, [p.shape[0], 4, 16]), 1)
    elif VROW == 2:
        # Elementwise FP32 accumulation; one row reduction at the end.
        denom += p
    if CAST:
        p = p.to(DTYPE)
    return p, denom


@triton.jit
def _den(p, denom, VROW: tl.constexpr, ONES: tl.constexpr = False, ones=0):
    if not VROW:
        if ONES:
            denom = _dot(p, ones, denom)
        else:
            denom = _dot(p, tl.full((p.shape[1], 16), 1.0, p.dtype), denom)
    return denom


@triton.jit
def _resident_ones(NPAGES):
    # The row-sum WMMA operand built from lane-varying runtime values, so LLVM keeps it in VGPRs
    # instead of copying it from SGPRs with four 2-cycle v_mov_b64 per loop step (VALU slots inside
    # WMMA windows are scarce). All 1.0: the physical page count is far below INT32_MAX - 1024, while
    # LLVM cannot bound it. A KV length can approach INT32_MAX and, once checked, is bounded.
    idx = tl.arange(0, 64)[:, None] * 16 + tl.arange(0, 16)[None, :]
    return tl.where(idx + NPAGES >= 0, 1.0, 0.0).to(tl.bfloat16)


@triton.jit
def _half_exp(scores, denom, maximum, VROW: tl.constexpr):
    e = tl.exp2(tl.fma(scores, _qk_scale(), -maximum[:, None]))
    if VROW:
        denom += tlx.release_layout(tl.sum(tl.reshape(e, [e.shape[0], 2, 16]), 1), relaxed=True)
    return e, denom


@triton.jit
def _half_exp_raw(raw, denom, maximum, VROW: tl.constexpr):
    e = tl.exp2(tl.fma(raw, _qk_scale(), -maximum[:, None]))
    if VROW:
        denom += tlx.release_layout(tl.sum(tl.reshape(e, [e.shape[0], 2, 16]), 1), relaxed=True)
    return e, denom


@triton.jit
def _halves(x, rows: tl.constexpr):
    mma: tl.constexpr = _wmma(tlx.num_warps())
    x = tlx.require_layout(x, mma, pin=False)
    return tlx.extract_slice(x, [rows, 32], [0, 0]), tlx.extract_slice(x, [rows, 32], [0, 32])


@triton.jit
def _cat(a, b):
    x = tl.permute(tl.join(a, b), (0, 2, 1))
    return tl.reshape(x, [a.shape[0], 2 * a.shape[1]])


@triton.jit
def _prob(
    q,
    k,
    denom,
    maximum,
    rows,
    page,
    first_q,
    last_q,
    SQ,
    SK,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    SPLIT: tl.constexpr,
    VROW: tl.constexpr = False,
    SKM: tl.constexpr = True,
    KM: tl.constexpr = False,
    *,
    EXPLICIT: tl.constexpr = True,
):
    # This helper consumes only the final two pages. They are entirely
    # above a 2048-token window's lower edge; only causality can mask them.
    scores = _scores(q, k, rows, page, first_q, last_q, SQ, SK, 0 if EXPLICIT else WINDOW, BM, SPLIT, SKM, KM,
                     EXPLICIT=EXPLICIT)
    return _finish(scores, denom, maximum, BM, q.dtype, VROW, EXPLICIT=EXPLICIT)


@triton.jit
def _view_k(kb, slot, SHUFFLED: tl.constexpr):
    if SHUFFLED:
        view = tlx.local_reshape(tlx.local_view(kb, slot), [8, 64, 8])
        view = tlx.local_trans(view, [1, 0, 2])
        view = tlx.local_reshape(view, [64, 64])
        return tlx.local_load(tlx.local_trans(view))
    else:
        return tlx.local_load(tlx.local_trans(tlx.local_view(kb, slot)))


@triton.jit
def _view_v(vb, slot, SHUFFLED: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    if SHUFFLED:
        view = tlx.local_reshape(tlx.local_view(vb, slot), [8, 64, 8])
        view = tlx.local_trans(view, [0, 2, 1])
        v = tlx.local_load(tlx.local_reshape(view, [64, 64]))
    else:
        v = tlx.local_load(tlx.local_view(vb, slot))
    if EXPLICIT and tlx.num_warps() >= 4:
        v = tlx.require_layout(v, tlx.dot_operand_layout(1, _wmma(4 if tlx.num_warps() == 4 else 8), k_width=8))
    return v


@triton.jit
def _view_k_lo(kb, slot):
    # Keys 0..31 of a shuffled K page (rows 0..31 of the [64 keys, 64] view).
    view = tlx.local_reshape(tlx.local_view(kb, slot), [8, 64, 8])
    view = tlx.local_reshape(tlx.local_trans(view, [1, 0, 2]), [64, 64])
    return tlx.local_load(tlx.local_trans(tlx.local_slice(view, [0, 0], [32, 64])))


@triton.jit
def _view_v_lo(vb, slot):
    # Keys 0..31 of a shuffled V page (rows 0..31 of the [64 keys, D] view).
    view = tlx.local_reshape(tlx.local_view(vb, slot), [8, 64, 8])
    view = tlx.local_reshape(tlx.local_trans(view, [0, 2, 1]), [64, 64])
    v = tlx.local_load(tlx.local_slice(view, [0, 0], [32, 64]))
    return tlx.require_layout(v, tlx.dot_operand_layout(1, _wmma(4), k_width=8))


@triton.jit
def _get_k(kb, slot, wait: tl.constexpr, SHUFFLED: tl.constexpr):
    tlx.async_amd_descriptor_wait(wait)
    return _view_k(kb, slot, SHUFFLED)


@triton.jit
def _get_v(vb, slot, wait: tl.constexpr, SHUFFLED: tl.constexpr, NOB: tl.constexpr = False, *,
           EXPLICIT: tl.constexpr = True):
    tlx.async_amd_descriptor_wait(wait)
    v = _view_v(vb, slot, SHUFFLED, EXPLICIT=EXPLICIT)
    if not NOB:
        # Finish every wave's LDS reads before reusing a stage.
        tlx.workgroup_barrier()
    return v


@triton.jit
def _get_v3(vb, slot, wait: tl.constexpr, SHUFFLED: tl.constexpr):
    # Three V slots: the slot refilled this step was read last step, so one barrier
    # ahead of this step's reads (LDS queue already drained) covers every reuse.
    tlx.async_amd_descriptor_wait(wait)
    tlx.workgroup_barrier()
    return _view_v(vb, slot, SHUFFLED)


@triton.jit
def _put_k_id(desc, buf, slot, phys, PAGE_ROWS: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    tlx.async_amd_descriptor_load(desc, tlx.local_view(buf, slot), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)


@triton.jit
def _put_v_id(desc, buf, slot, phys, PAGE_ROWS: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    tlx.async_amd_descriptor_load(desc, tlx.local_view(buf, slot), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)


@triton.jit
def _readlane(vec, lane):
    # vec holds one page-table entry per lane; lane is wave-uniform.
    return tl.inline_asm_elementwise("s_nop 4\n\tv_readlane_b32 $0, $1, $2\n\ts_wait_alu depctr_va_sdst(0)", "=s,v,s",
                                     [vec, lane], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _step(q, k, p, denom, acc, maximum, kb, vb, kd, vd, slot, page, phys2, next_phys, rows, first_q, last_q, SQ, SK,
          WINDOW: tl.constexpr, BM: tl.constexpr, GROUP: tl.constexpr, SPLIT_MASK: tl.constexpr, SHUFFLED: tl.constexpr,
          PAGE_ROWS: tl.constexpr, VROW: tl.constexpr = False, V3: tl.constexpr = False, vs=0,
          PROBE: tl.constexpr = False, s_carry=None, NOB: tl.constexpr = False, ones=0, SKM: tl.constexpr = True):
    # With <=64 distinct query positions, every key in this
    # prologue-excluded iteration is strictly before the earliest query.
    # At most two pages intersect the left window boundary, even
    # when a runtime prefix places the query tile across a page.
    # The prologue and peeled step covered both lower-edge pages.
    ROT: tl.constexpr = (NOB & 8) != 0 and (NOB & 2048) == 0
    ROT2: tl.constexpr = (NOB & 2048) != 0
    if ROT:
        # p arrives as FP32; convert beside this step's QK WMMAs instead of at the end of the previous step.
        if VROW == 3:
            denom += tl.sum(tl.reshape(p, [p.shape[0], 4, 16]), 1)
        p = p.to(q.dtype)
    if ROT2:
        # p arrives as [exp2(A half) | pre-exp B half]; finish B's exponentials beside this step's QK WMMAs.
        pa, pb = _halves(p, BM)
        p = _cat(pa, tl.exp2(pb)).to(q.dtype)
    if BM // GROUP <= 64:
        next_scores = _dot(q, k, tl.zeros((q.shape[0], k.shape[1]), tl.float32))
    else:
        next_scores = _scores(q, k, rows, page + 1, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK, SKM)
    if (NOB & 8192) != 0:
        # Keep the V reads below every QK WMMA (VALU/SALU/TRANS may cross): the V
        # refill's va_vdst(0) then also covers the QK reads of the K registers.
        tlx.amd_sched_barrier(0x406)
    if V3:
        v = _get_v3(vb, vs, 2, SHUFFLED)
    else:
        # NOB: the barriers before this step's V reads and the next K reads already
        # order every wave's earlier reads of the slots refilled below.
        v = _get_v(vb, slot, 2, SHUFFLED, NOB)
    if NOB != 2:
        _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    denom = _den(p, denom, VROW, (NOB & 1048576) != 0, ones)
    acc = _dot(p, v, acc)
    if NOB == 2:
        # Late barrier: every wave's V reads have fed its PV WMMAs, so the
        # release wait is free; it still orders the K and V slot reuse below.
        tlx.workgroup_barrier()
        _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    if PROBE:
        # TIMING PROBE ONLY (wrong results): softmax of the scores carried from the previous step.
        p, denom = _finish(s_carry, denom, maximum, BM, q.dtype, VROW)
        s_carry = next_scores
    elif ROT2:
        sa, sb = _halves(tl.fma(next_scores, _qk_scale(), -maximum[:, None]), BM)
        p = _cat(tl.exp2(sa), sb)
    else:
        p, denom = _finish(next_scores, denom, maximum, BM, q.dtype, VROW, not ROT, (NOB >> 16) & 7, (NOB & 524288)
                           != 0)
    k = _get_k(kb, slot, 2, SHUFFLED)
    _put_v_id(vd, vb, (vs + 2) % 3 if V3 else slot, phys2, PAGE_ROWS)
    if not PROBE:
        s_carry = next_scores
    return p, denom, acc, k, s_carry


@triton.jit
def _step_rv(q, k, v, p, denom, acc, maximum, kb, vb, kd, vd, slot, page, phys2, next_phys, rows, first_q, last_q, SQ,
             SK, WINDOW: tl.constexpr, BM: tl.constexpr, GROUP: tl.constexpr, SPLIT_MASK: tl.constexpr,
             SHUFFLED: tl.constexpr, PAGE_ROWS: tl.constexpr, VROW: tl.constexpr = False, SKM: tl.constexpr = True):
    # K and V of this page arrive in registers from the previous step, so QK
    # and PV issue without LDS waits; one barrier then releases both slots.
    if BM // GROUP <= 64:
        next_scores = _dot(q, k, tl.zeros((q.shape[0], k.shape[1]), tl.float32))
    else:
        next_scores = _scores(q, k, rows, page + 1, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK, SKM)
    denom = _den(p, denom, VROW)
    acc = _dot(p, v, acc)
    tlx.workgroup_barrier()
    _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    _put_v_id(vd, vb, slot, phys2, PAGE_ROWS)
    p, denom = _finish(next_scores, denom, maximum, BM, q.dtype, VROW)
    # One wait and one RAW barrier cover both reads.
    tlx.async_amd_descriptor_wait(2)
    k = _view_k(kb, slot, SHUFFLED)
    v = _view_v(vb, 1 - slot, SHUFFLED)
    return p, denom, acc, k, v


@triton.jit
def _step_ilv(q, k, eA, eB, denom, acc, maximum, kb, vb, kd, vd, slot, phys2, next_phys, SHUFFLED: tl.constexpr,
              PAGE_ROWS: tl.constexpr, VROW: tl.constexpr, SGB: tl.constexpr = 0, NOB: tl.constexpr = 0):
    # Half-page stages, one WMMA group beside one softmax slice each: QK of the
    # next page's key halves beside the BF16 conversion of this page's halves,
    # then PV of this page's halves beside the exponentials of the new scores.
    BM: tl.constexpr = q.shape[0]
    mma: tl.constexpr = _wmma(tlx.num_warps())
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    k = tlx.require_layout(k, rhs, pin=False)
    kA = tlx.extract_slice(k, [64, 32], [0, 0])
    kB = tlx.extract_slice(k, [64, 32], [0, 32])
    sA = _dot(q, kA, tl.zeros((BM, 32), tl.float32))
    pA = eA.to(q.dtype)
    sB = _dot(q, kB, tl.zeros((BM, 32), tl.float32))
    pB = eB.to(q.dtype)
    if SGB:
        # The fork's scheduler issues the QK WMMAs back to back; space them
        # with the conversions instead.
        for _ in tl.static_range(16):
            tlx.amd_sched_group_barrier(0x8, 1, 0)
            tlx.amd_sched_group_barrier(0x2, 2, 0)
    v = _get_v(vb, slot, 2, SHUFFLED, NOB)
    _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    denom = _den(pA, denom, VROW)
    denom = _den(pB, denom, VROW)
    v = tlx.require_layout(v, rhs, pin=False)
    vA = tlx.extract_slice(v, [32, 64], [0, 0])
    vB = tlx.extract_slice(v, [32, 64], [32, 0])
    acc = _dot(pA, vA, acc)
    eA, denom = _half_exp(sA, denom, maximum, VROW)
    acc = _dot(pB, vB, acc)
    eB, denom = _half_exp(sB, denom, maximum, VROW)
    if SGB:
        # One PV WMMA, then four exponentials and their VALU work, so each
        # wave keeps the matrix pipe and the transcendental unit busy together.
        for _ in tl.static_range(16):
            tlx.amd_sched_group_barrier(0x8, 1, 1)
            tlx.amd_sched_group_barrier(0x400, 4, 1)
            tlx.amd_sched_group_barrier(0x2, SGB, 1)
    k = _get_k(kb, slot, 2, SHUFFLED)
    _put_v_id(vd, vb, slot, phys2, PAGE_ROWS)
    return eA, eB, denom, acc, k


@triton.jit
def _step_ilv6(q, k, eA, sB, denom, acc, maximum, kb, vb, kd, vd, slot, phys2, next_phys, SHUFFLED: tl.constexpr,
               PAGE_ROWS: tl.constexpr, NOB: tl.constexpr = 0):
    # As _step_ilv, but the B half arrives before its exponentials (Gluon's
    # split softmax): exp2(B) runs beside this step's QK WMMAs.
    BM: tl.constexpr = q.shape[0]
    mma: tl.constexpr = _wmma(tlx.num_warps())
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    k = tlx.require_layout(k, rhs, pin=False)
    kA = tlx.extract_slice(k, [64, 32], [0, 0])
    kB = tlx.extract_slice(k, [64, 32], [0, 32])
    nA = _dot(q, kA, tl.zeros((BM, 32), tl.float32))
    pA = eA.to(q.dtype)
    nB = _dot(q, kB, tl.zeros((BM, 32), tl.float32))
    pB = tl.exp2(sB).to(q.dtype)
    v = _get_v(vb, slot, 2, SHUFFLED, NOB)
    _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    denom = _den(pA, denom, 0)
    denom = _den(pB, denom, 0)
    v = tlx.require_layout(v, rhs, pin=False)
    vA = tlx.extract_slice(v, [32, 64], [0, 0])
    vB = tlx.extract_slice(v, [32, 64], [32, 0])
    acc = _dot(pA, vA, acc)
    eA = tl.exp2(tl.fma(nA, _qk_scale(), -maximum[:, None]))
    acc = _dot(pB, vB, acc)
    sB = tl.fma(nB, _qk_scale(), -maximum[:, None])
    k = _get_k(kb, slot, 2, SHUFFLED)
    _put_v_id(vd, vb, slot, phys2, PAGE_ROWS)
    return eA, sB, denom, acc, k


@triton.jit
def _step_ilv2(q, k, eA, rB, denom, acc, maximum, kb, vb, kd, vd, slot, phys2, next_phys, SHUFFLED: tl.constexpr,
               PAGE_ROWS: tl.constexpr, VROW: tl.constexpr, LATE_B: tl.constexpr = False, V3: tl.constexpr = False,
               vs=0, NOB: tl.constexpr = False):
    # AITER-style split pipeline: the exponentials of this page's second key half
    # run beside the next page's QK WMMAs; the next page's first half beside PV.
    BM: tl.constexpr = q.shape[0]
    mma: tl.constexpr = _wmma(tlx.num_warps())
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    if V3:
        # Three V slots: read V first (barrier ahead of the reads, nothing to drain) so the
        # QK WMMAs and exponentials below hide its LDS latency.
        v = _get_v3(vb, vs, 2, SHUFFLED)
        _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    k = tlx.require_layout(k, rhs, pin=False)
    kA = tlx.extract_slice(k, [64, 32], [0, 0])
    kB = tlx.extract_slice(k, [64, 32], [0, 32])
    nA = _dot(q, kA, tl.zeros((BM, 32), tl.float32))
    eB, denom = _half_exp(rB, denom, maximum, VROW)
    nB = _dot(q, kB, tl.zeros((BM, 32), tl.float32))
    pA = eA.to(q.dtype)
    if not LATE_B:
        pB = eB.to(q.dtype)
    if not V3:
        v = _get_v(vb, slot, 2, SHUFFLED, NOB)
        _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    if LATE_B:
        pB = eB.to(q.dtype)
    denom = _den(pA, denom, VROW)
    denom = _den(pB, denom, VROW)
    v = tlx.require_layout(v, rhs, pin=False)
    vA = tlx.extract_slice(v, [32, 64], [0, 0])
    vB = tlx.extract_slice(v, [32, 64], [32, 0])
    acc = _dot(pA, vA, acc)
    eA, denom = _half_exp_raw(nA, denom, maximum, VROW)
    acc = _dot(pB, vB, acc)
    k = _get_k(kb, slot, 2, SHUFFLED)
    _put_v_id(vd, vb, (vs + 2) % 3 if V3 else slot, phys2, PAGE_ROWS)
    return eA, nB, denom, acc, k


@triton.jit
def _step_ilv5(q, k, eA, rB, denom, acc0, acc1, maximum, kb, vb, kd, vd, slot, phys2, next_phys, SHUFFLED: tl.constexpr,
               PAGE_ROWS: tl.constexpr, VROW: tl.constexpr):
    # AITER's subtile-split order: QK of the next page's key halves beside the
    # exponentials of this page's second half; PV split by head-dim halves into
    # two accumulators, then the exponentials of the next page's first half.
    BM: tl.constexpr = q.shape[0]
    mma: tl.constexpr = _wmma(tlx.num_warps())
    rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
    k = tlx.require_layout(k, rhs, pin=False)
    kA = tlx.extract_slice(k, [64, 32], [0, 0])
    kB = tlx.extract_slice(k, [64, 32], [0, 32])
    nA = _dot(q, kA, tl.zeros((BM, 32), tl.float32))
    eB, denom = _half_exp(rB, denom, maximum, VROW)
    v = _get_v(vb, slot, 2, SHUFFLED, True)
    _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS)
    nB = _dot(q, kB, tl.zeros((BM, 32), tl.float32))
    p = _cat(eA.to(q.dtype), eB.to(q.dtype))
    denom = _den(p, denom, VROW)
    k = _get_k(kb, slot, 2, SHUFFLED)
    v = tlx.require_layout(v, rhs, pin=False)
    vL = tlx.extract_slice(v, [64, 32], [0, 0])
    vR = tlx.extract_slice(v, [64, 32], [0, 32])
    acc0 = _dot(p, vL, acc0)
    _put_v_id(vd, vb, slot, phys2, PAGE_ROWS)
    acc1 = _dot(p, vR, acc1)
    eA, denom = _half_exp_raw(nA, denom, maximum, VROW)
    return eA, nB, denom, acc0, acc1, k


@triton.jit
def _cta_ids(KH: tl.constexpr, LPT: tl.constexpr):
    """(batch, linear, query blocks) of this CTA. LPT grids are (KH, batch, blocks), so dispatch
    walks query blocks heavy-first across every batch and head."""
    if LPT:
        return tl.program_id(1), tl.program_id(2) * KH + tl.program_id(0), tl.num_programs(2)
    else:
        return tl.program_id(2), tl.program_id(0) + tl.num_programs(0) * tl.program_id(1), tl.num_programs(0)


@triton.jit
def _pass(
    Q,
    K,
    V,
    Tables,
    Out,
    SQ,
    SK,
    NPAGES,
    KH: tl.constexpr,
    TABLE_STRIDE,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    GROUP: tl.constexpr,
    PIPE: tl.constexpr,
    PAD: tl.constexpr,
    SPLIT_MASK: tl.constexpr,
    REVERSE: tl.constexpr,
    FIXED: tl.constexpr,
    DEEP: tl.constexpr,
    FACTOR: tl.constexpr = 1,
    CHUNK=0,
    Q_START=0,
    PACKED: tl.constexpr = False,
    SHUFFLED: tl.constexpr = False,
    SAMPLED: tl.constexpr = True,
    HEAD_MAJOR: tl.constexpr = False,
    TDM_EPILOGUE: tl.constexpr = False,
    REF3: tl.constexpr = False,
    TABLE_READLANE: tl.constexpr = False,
    VROWSUM: tl.constexpr = 0,
    ILV: tl.constexpr = False,
    SGB: tl.constexpr = 0,
    V3RING: tl.constexpr = False,
    PROBE: tl.constexpr = False,
    NOB: tl.constexpr = False,
    LPT: tl.constexpr = False,
    PRE: tl.constexpr = False,
    SPLITS: tl.constexpr = False,
    OVR: tl.constexpr = False,
    ovr_batch=0,
    ovr_linear=0,
    ovr_blocks=0,
    NSPLIT=1,
    SPLIT_WHOLE: tl.constexpr = False,
    Ws=0,
    Wd=0,
    Flags=0,
    WS_ROWS=0,
    pre0=0,
    pre1=0,
    pre2=0,
    TAIL: tl.constexpr = True,
    *,
    EXPLICIT: tl.constexpr = True,
):
    # The direct-Q specialization serves the uniform-length kernels (pipelined, online or fixed, unsampled).
    # Its fixed-center configurations use the pipelined loop, not the deep path.
    tl.static_assert(
        EXPLICIT or not (SAMPLED or PACKED or HEAD_MAJOR or TDM_EPILOGUE or LPT or SPLITS or OVR or PRE or NOB or V3RING
                         or ILV or VROWSUM), "EXPLICIT=False supports only the uniform-length prefill configurations")
    VROW0: tl.constexpr = VROWSUM if FIXED and DEEP else 0
    ILV5: tl.constexpr = ILV == 5 and FIXED and DEEP and PIPE and not V3RING
    ILV2: tl.constexpr = (ILV == 2 or ILV == 3 or ILV == 4 or ILV == 5) and FIXED and DEEP
    V3: tl.constexpr = (V3RING or ILV == 4) and FIXED and DEEP and PIPE and (not ILV or ILV2)
    ILV1: tl.constexpr = ILV == 1
    ILV6: tl.constexpr = ILV == 6 and FIXED and DEEP and PIPE and not V3RING and not VROWSUM
    RV: tl.constexpr = NOB == 3 and not V3 and not ILV1 and not ILV2 and not PROBE
    TPF: tl.constexpr = (NOB & 4) != 0
    # CWM: mask a peeled lower-edge window page only if the last query's window edge reaches it (both QKs first).
    CWM: tl.constexpr = (NOB & 8388608) != 0 and WINDOW and SAMPLED and BM // GROUP <= 64
    # KM: key masks as one compare of a per-register constant against a per-lane bound (_kgt/_kle).
    KM: tl.constexpr = (NOB & 134217728) != 0
    # HALF: the last page's QK/PV over its lower 32 keys when the upper 32 are past every row's diagonal.
    HALF: tl.constexpr = (
        NOB & 268435456) != 0 and BM // GROUP <= 32 and tlx.num_warps() == 4 and not VROW0 and SHUFFLED and not V3
    ROT2: tl.constexpr = (
        NOB & 2048) != 0 and not RV and not V3 and not ILV1 and not ILV6 and not ILV2 and not PROBE and not VROW0
    ROT: tl.constexpr = (
        NOB & 8) != 0 and not ROT2 and not RV and not V3 and not ILV1 and not ILV6 and not ILV2 and not PROBE
    # VROW 3: VALU row sums of the rotated FP32 p at the next step's top (needs ROT; else VROW 1).
    VROW: tl.constexpr = 1 if VROW0 == 3 and not ROT else VROW0
    tl.static_assert(not ILV or VROW != 2)
    blocks = tl.num_programs(0) if PACKED else tl.cdiv(SQ * GROUP, BM * FACTOR)
    if not EXPLICIT:
        batch = tl.program_id(2)
        block = tl.program_id(0)
        if REVERSE:
            block = tl.cdiv(SQ * GROUP, BM) - 1 - block
        head = tl.program_id(1) * GROUP
    elif LPT:
        batch, linear, blocks = _cta_ids(KH, True)
    else:
        batch = tl.program_id(2)
        linear = tl.program_id(0) + blocks * tl.program_id(1)
    if OVR:
        batch = ovr_batch
        linear = ovr_linear
        blocks = ovr_blocks
    split = 0
    if SPLITS:
        # Grid z = batch * NSPLIT + KV split.
        split = batch % NSPLIT
        batch = batch // NSPLIT
    if not EXPLICIT:
        pass
    elif HEAD_MAJOR:
        # Dispatch every query block of one head group before the next, so
        # concurrently resident CTAs share fewer K/V heads in each XCD's L2.
        block = linear % blocks
        head = (linear // blocks) * GROUP
    else:
        block = linear // (KH * 8 // GROUP)
        head = (linear % (KH * 8 // GROUP)) * GROUP
    if EXPLICIT:
        if REVERSE:
            block = blocks - 1 - block
        block = block * FACTOR + CHUNK
    kv_head = head // 8
    row_ids = block * BM + tl.arange(0, BM)
    rows = row_ids // GROUP
    heads = head + row_ids % GROUP
    dims = tl.arange(0, 64)
    q_start = Q_START.to(tl.int64) if PACKED else batch.to(tl.int64) * SQ
    offsets = ((q_start + rows[:, None]) * (KH * 8) + heads[:, None]) * 64 + dims[None, :]
    if EXPLICIT:
        qd = tl.make_tensor_descriptor(
            Q + q_start * KH * 8 * 64 + head * 64,
            [SQ, GROUP * 64],
            [KH * 8 * 64, 1],
            [BM // GROUP, GROUP * 64],
        )
        qb = tlx.local_alloc((BM // GROUP, GROUP * 64), tl.bfloat16, 1)
        tlx.async_amd_descriptor_load(qd, tlx.local_view(qb, 0), [block * (BM // GROUP), 0], clamp_bounds=True)
    else:
        q = tl.load(Q + offsets, rows[:, None] < SQ, 0)
    # A third K slot lets the global sampled reference page load with the first pages.
    KSLOTS: tl.constexpr = 3 if (REF3 and FIXED and DEEP and SAMPLED and not WINDOW) else (2 if PIPE or FIXED else 1)
    if SHUFFLED:
        # K [P,H,D/8,64,8], V [P,H,64/8,D,8]: each physical
        # head occupies 4096 contiguous BF16 elements, read without a gather.
        kd = tl.make_tensor_descriptor(K + kv_head * 4096, [NPAGES * KH * 8, 512], [512, 1], [8, 512])
        vd = tl.make_tensor_descriptor(V + kv_head * 4096, [NPAGES * KH * 8, 512], [512, 1], [8, 512])
        if (NOB & 16) != 0:
            # Unpadded linear K/V pages, as the Gluon kernel's 1x4096 TDM tiles.
            kb = tlx.local_alloc((8, 512), tl.bfloat16, KSLOTS, layout=_lin_kv())
            vb = tlx.local_alloc((8, 512), tl.bfloat16, 3 if V3 else (2 if PIPE else 1), layout=_lin_kv())
        else:
            kb = tlx.local_alloc((8, 512), tl.bfloat16, KSLOTS)
            vb = tlx.local_alloc((8, 512), tl.bfloat16, 3 if V3 else (2 if PIPE else 1))
        PAGE_ROWS: tl.constexpr = KH * 8
    else:
        kd = tl.make_tensor_descriptor(K + kv_head * 64, [NPAGES * 64, 64], [KH * 64, 1], [64, 64])
        vd = tl.make_tensor_descriptor(V + kv_head * 64, [NPAGES * 64, 64], [KH * 64, 1], [64, 64])
        if PAD:
            layout: tl.constexpr = _padded_kv(PAD)
            kb = tlx.local_alloc((64, 64), tl.bfloat16, KSLOTS, layout=layout)
        else:
            kb = tlx.local_alloc((64, 64), tl.bfloat16, KSLOTS)
        vb = tlx.local_alloc((64, 64), tl.bfloat16, 3 if V3 else (2 if PIPE else 1))
        PAGE_ROWS: tl.constexpr = 64
    first_q = block * (BM // GROUP) + (SK - SQ)
    # Ordered so that no intermediate passes SK, which can be INT32_MAX.
    last_q = tl.minimum(first_q, SK - BM // GROUP) + BM // GROUP
    first_page = 0
    if WINDOW:
        first_page = tl.maximum(0, (first_q - WINDOW + 1) // 64)
    end_page = tl.cdiv(last_q.to(tl.int64), 64).to(tl.int32)
    if SPLITS and not SPLIT_WHOLE:
        # KV split: near-equal page chunks; the last one holds the causal diagonal.
        chunk = tl.cdiv(end_page - first_page, NSPLIT)
        first_page = first_page + split * chunk
        end_page = tl.minimum(first_page + chunk, end_page)
    maximum = tl.full([BM], 0.0 if FIXED else -float("inf"), tl.float32)
    if FIXED and DEEP and EXPLICIT:
        use_deep = end_page - first_page >= (4 if WINDOW else 3)
    else:
        use_deep: tl.constexpr = False
    if FIXED and SAMPLED and not use_deep:
        # Sample both ends of the visible range. A fixed center avoids online
        # rescaling in the main loop while keeping ordinary large logits away
        # from the replay threshold. Unseen extremes still use stable replay.
        reference_page = tl.maximum(first_page, (first_q + 1) // 64 - 1).to(tl.int32)
        reference_first = first_page
        if WINDOW:
            reference_first = tl.minimum(reference_page, tl.cdiv(tl.maximum(0, last_q - WINDOW), 64)).to(tl.int32)
        _put_k_id(kd, kb, 0, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_first), PAGE_ROWS)
        _put_k_id(kd, kb, 1, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_page), PAGE_ROWS)
        tlx.async_amd_descriptor_wait(2)
        q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
        k_first = _get_k(kb, 0, 1, SHUFFLED)
        first_scores = _scores(q, k_first, rows, reference_first, first_q, last_q, SQ, SK, WINDOW, BM, True, TAIL, KM)
        first_max = tl.max(first_scores, 1) * _qk_scale()
        k_last = _get_k(kb, 1, 0, SHUFFLED)
        last_scores = _scores(q, k_last, rows, reference_page, first_q, last_q, SQ, SK, WINDOW, BM, True, TAIL, KM)
        maximum = tl.maximum(first_max, tl.max(last_scores, 1) * _qk_scale())
        maximum = _reference_center(maximum, BM)
        tlx.workgroup_barrier()
    if FIXED:
        denom = tl.zeros([BM, (64 if VROW == 2 else 16) if EXPLICIT else 4], tl.float32)
    else:
        denom = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, 64], tl.float32)
    if use_deep:
        if PRE and not WINDOW:
            phys0 = pre0
            phys1 = pre1
            phys2 = pre2
        else:
            phys0 = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page)
            phys1 = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page + 1)
            phys2 = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page + 2)
        if KSLOTS == 3:
            reference_page = tl.maximum(first_page, (first_q + 1) // 64 - 1).to(tl.int32)
            _put_k_id(kd, kb, 0, phys0, PAGE_ROWS)
            _put_k_id(kd, kb, 2, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_page), PAGE_ROWS)
            _put_k_id(kd, kb, 1, phys1, PAGE_ROWS)
            _put_v_id(vd, vb, 0, phys0, PAGE_ROWS)
            tlx.async_amd_descriptor_wait(4)
            q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
            tlx.workgroup_barrier()
            k = _get_k(kb, 0, 3, SHUFFLED)
        else:
            _put_k_id(kd, kb, 0, phys0, PAGE_ROWS)
            _put_k_id(kd, kb, 1, phys1, PAGE_ROWS)
            _put_v_id(vd, vb, 0, phys0, PAGE_ROWS)
            tlx.async_amd_descriptor_wait(3)
            q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
            tlx.workgroup_barrier()
            k = _get_k(kb, 0, 2, SHUFFLED)
        tlx.workgroup_barrier()
        if BM // GROUP <= 64:
            first_scores = _dot(q, k, tl.zeros((BM, 64), tl.float32))
            if WINDOW and not CWM:
                if KM:
                    first_scores = tl.where(_kgt(first_page,
                                                 _absolute_rows(rows, SQ, SK) - WINDOW), first_scores, -float("inf"))
                else:
                    keys = first_page * 64 + tl.arange(0, 64)
                    first_scores = tl.where(keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW,
                                            first_scores, -float("inf"))
        else:
            first_scores = _scores(q, k, rows, first_page, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK, TAIL)
        if SAMPLED:
            if not CWM:
                first_max = tl.max(first_scores, 1) * _qk_scale()
            if WINDOW:
                # Both left-edge pages are already queued. Reuse their QK
                # scores for the reference and the two peeled iterations.
                reference_page = first_page + 1
                reference_k = _get_k(kb, 1, 1, SHUFFLED)
            elif KSLOTS == 3:
                reference_k = _get_k(kb, 2, 2, SHUFFLED)
            else:
                reference_page = tl.maximum(first_page, (first_q + 1) // 64 - 1).to(tl.int32)
                _put_k_id(kd, kb, 0, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_page), PAGE_ROWS,
                          EXPLICIT=EXPLICIT)
                reference_k = _get_k(kb, 0, 0, SHUFFLED)
            if BM // GROUP <= 64:
                reference_scores = _dot(q, reference_k, tl.zeros((BM, 64), tl.float32), EXPLICIT=EXPLICIT)
            else:
                reference_scores = _scores(q, reference_k, rows, reference_page, first_q, last_q, SQ, SK, WINDOW, BM,
                                           True, TAIL)
            if CWM:
                lo = _absolute_rows(rows, SQ, SK) - WINDOW
                if first_page * 64 <= last_q - 1 - WINDOW:
                    keys = first_page * 64 + tl.arange(0, 64)
                    first_scores = tl.where(keys[None, :] > lo[:, None], first_scores, -float("inf"))
                    if reference_page * 64 <= last_q - 1 - WINDOW:
                        reference_scores = tl.where(keys[None, :] + 64 > lo[:, None], reference_scores, -float("inf"))
                first_max = tl.max(first_scores, 1) * _qk_scale()
                next_scores = reference_scores
            elif WINDOW:
                if KM:
                    reference_scores = tl.where(_kgt(reference_page,
                                                     _absolute_rows(rows, SQ, SK) - WINDOW), reference_scores,
                                                -float("inf"))
                else:
                    keys = reference_page * 64 + tl.arange(0, 64)
                    reference_scores = tl.where(keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW,
                                                reference_scores, -float("inf"))
                next_scores = reference_scores
            maximum = tl.maximum(first_max, tl.max(reference_scores, 1) * _qk_scale())
            maximum = _reference_center(maximum, BM)
            tlx.workgroup_barrier()
        if ILV2 and not WINDOW:
            fA, fB = _halves(first_scores, BM)
            eA, denom = _half_exp(fA, denom, maximum, VROW)
            rB = fB
        else:
            p, denom = _finish(first_scores, denom, maximum, BM, q.dtype, VROW)
            s_first = first_scores
        _put_k_id(kd, kb, 0, phys2, PAGE_ROWS)
        _put_v_id(vd, vb, 1, phys1, PAGE_ROWS)
        if not (WINDOW and SAMPLED):
            k = _get_k(kb, 1, 3, SHUFFLED)
        slot = 0
        vs = 0
        s_carry = first_scores
        body_begin = first_page
        # The deep loops score pages before end_page - 2, which never hold keys at or past SK. The packed kernel
        # keeps the redundant mask so its measured code is unchanged.
        LOOP_SKM: tl.constexpr = PACKED
        if WINDOW:
            # Peel the second possible lower-edge page. The steady loop
            # then has no masks or per-iteration visibility branches, even
            # when runtime lengths place a query tile across a page boundary.
            next_phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page + 3)
            if not SAMPLED:
                if BM // GROUP <= 64:
                    next_scores = _dot(q, k, tl.zeros((BM, 64), tl.float32), EXPLICIT=EXPLICIT)
                    keys = (first_page + 1) * 64 + tl.arange(0, 64)
                    next_scores = tl.where(keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW, next_scores,
                                           -float("inf"))
                else:
                    next_scores = _scores(q, k, rows, first_page + 1, first_q, last_q, SQ, SK, WINDOW, BM, True, TAIL)
            v = _get_v(vb, 0, 2, SHUFFLED)
            _put_k_id(kd, kb, 1, next_phys, PAGE_ROWS)
            if VROW == 3:
                denom += tl.sum(tl.reshape(p.to(tl.float32), [BM, 4, 16]), 1)
            denom = _den(p, denom, VROW)
            acc = _dot(p, v, acc)
            if ILV2:
                fA, fB = _halves(next_scores, BM)
                eA, denom = _half_exp(fA, denom, maximum, VROW)
                rB = fB
            else:
                p, denom = _finish(next_scores, denom, maximum, BM, q.dtype, VROW)
                s_first = next_scores
            k = _get_k(kb, 0, 2, SHUFFLED)
            _put_v_id(vd, vb, 2 if V3 else 0, phys2, PAGE_ROWS)
            phys2 = next_phys
            slot = 1
            vs = 1
            body_begin += 1
        if ILV1:
            # Exact: BF16 -> FP32 -> BF16 round-trips; the halves were already summed.
            p = tlx.require_layout(p, _wmma(tlx.num_warps()), pin=False)
            eA = tlx.extract_slice(p, [BM, 32], [0, 0]).to(tl.float32)
            eB = tlx.extract_slice(p, [BM, 32], [0, 32]).to(tl.float32)
        if ILV6:
            fA, fB = _halves(tl.fma(s_first, _qk_scale(), -maximum[:, None]), BM)
            eA = tl.exp2(fA)
            sB = fB
        if ILV5:
            acc0, acc1 = _halves(acc, BM)
        if RV:
            v = _get_v(vb, slot, 2, SHUFFLED, True)
        if ROT:
            p = p.to(tl.float32)
        if ROT2:
            sa, sb = _halves(tl.fma(s_first, _qk_scale(), -maximum[:, None]), BM)
            p = _cat(tl.exp2(sa), sb)
        ones = 0
        if (NOB & 1048576) != 0:
            ones = _resident_ones(NPAGES)
        if TABLE_READLANE:
            # Page-table entries for the steady loop, 32 per vector load issued
            # one chunk ahead; each iteration selects its entry with v_readlane.
            lane = tlx.thread_id(0) % 32
            table_row = Tables + batch.to(tl.int64) * TABLE_STRIDE
            last_entry = end_page - 1
            tab_nxt = tl.load(table_row + tl.minimum(body_begin + 3 + lane, last_entry))
            for chunk in range(body_begin, end_page - 3, 32):
                tab = tab_nxt
                tab_nxt = tl.load(table_row + tl.minimum(chunk + 35 + lane, last_entry))
                for page in range(chunk, tl.minimum(chunk + 32, end_page - 3)):
                    next_phys = _readlane(tab, page - chunk)
                    if ILV5:
                        eA, rB, denom, acc0, acc1, k = _step_ilv5(q, k, eA, rB, denom, acc0, acc1, maximum, kb, vb, kd,
                                                                  vd, slot, phys2, next_phys, SHUFFLED, PAGE_ROWS, VROW)
                    elif ILV2:
                        eA, rB, denom, acc, k = _step_ilv2(q, k, eA, rB, denom, acc, maximum, kb, vb, kd, vd, slot,
                                                           phys2, next_phys, SHUFFLED, PAGE_ROWS, VROW, ILV == 3, V3,
                                                           vs, NOB=NOB)
                    elif ILV6:
                        eA, sB, denom, acc, k = _step_ilv6(q, k, eA, sB, denom, acc, maximum, kb, vb, kd, vd, slot,
                                                           phys2, next_phys, SHUFFLED, PAGE_ROWS, NOB)
                    elif ILV1:
                        eA, eB, denom, acc, k = _step_ilv(q, k, eA, eB, denom, acc, maximum, kb, vb, kd, vd, slot,
                                                          phys2, next_phys, SHUFFLED, PAGE_ROWS, VROW, SGB, NOB)
                    else:
                        if PROBE:
                            p, denom, acc, k, s_carry = _step(q, k, p, denom, acc, maximum, kb, vb, kd, vd, slot, page,
                                                              phys2, next_phys, rows, first_q, last_q, SQ, SK, WINDOW,
                                                              BM, GROUP, SPLIT_MASK, SHUFFLED, PAGE_ROWS, VROW, V3, vs,
                                                              True, s_carry, SKM=LOOP_SKM)
                        elif RV:
                            p, denom, acc, k, v = _step_rv(q, k, v, p, denom, acc, maximum, kb, vb, kd, vd, slot, page,
                                                           phys2, next_phys, rows, first_q, last_q, SQ, SK, WINDOW, BM,
                                                           GROUP, SPLIT_MASK, SHUFFLED, PAGE_ROWS, VROW, SKM=LOOP_SKM)
                        else:
                            p, denom, acc, k, _ = _step(q, k, p, denom, acc, maximum, kb, vb, kd, vd, slot, page, phys2,
                                                        next_phys, rows, first_q, last_q, SQ, SK, WINDOW, BM, GROUP,
                                                        SPLIT_MASK, SHUFFLED, PAGE_ROWS, VROW, V3, vs, NOB=NOB,
                                                        ones=ones, SKM=LOOP_SKM)
                    phys2 = next_phys
                    slot = 1 - slot
                    vs = (vs + 1) % 3
        else:
            if TPF:
                # Page-table entry one iteration ahead, so its scalar load is not waited in the same step.
                table_row = Tables + batch.to(tl.int64) * TABLE_STRIDE
                tab_nxt = tl.load(table_row + tl.minimum(body_begin + 3, end_page - 1))
            for page in range(body_begin, end_page - 3):
                if TPF:
                    next_phys = tab_nxt
                    tab_nxt = tl.load(table_row + tl.minimum(page + 4, end_page - 1))
                else:
                    next_phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + page + 3)
                if ILV5:
                    eA, rB, denom, acc0, acc1, k = _step_ilv5(q, k, eA, rB, denom, acc0, acc1, maximum, kb, vb, kd, vd,
                                                              slot, phys2, next_phys, SHUFFLED, PAGE_ROWS, VROW)
                elif ILV2:
                    eA, rB, denom, acc, k = _step_ilv2(q, k, eA, rB, denom, acc, maximum, kb, vb, kd, vd, slot, phys2,
                                                       next_phys, SHUFFLED, PAGE_ROWS, VROW, ILV == 3, V3, vs, NOB=NOB)
                elif ILV6:
                    eA, sB, denom, acc, k = _step_ilv6(q, k, eA, sB, denom, acc, maximum, kb, vb, kd, vd, slot, phys2,
                                                       next_phys, SHUFFLED, PAGE_ROWS, NOB)
                elif ILV1:
                    eA, eB, denom, acc, k = _step_ilv(q, k, eA, eB, denom, acc, maximum, kb, vb, kd, vd, slot, phys2,
                                                      next_phys, SHUFFLED, PAGE_ROWS, VROW, SGB, NOB)
                else:
                    if PROBE:
                        p, denom, acc, k, s_carry = _step(q, k, p, denom, acc, maximum, kb, vb, kd, vd, slot, page,
                                                          phys2, next_phys, rows, first_q, last_q, SQ, SK, WINDOW, BM,
                                                          GROUP, SPLIT_MASK, SHUFFLED, PAGE_ROWS, VROW, V3, vs, True,
                                                          s_carry, SKM=LOOP_SKM)
                    elif RV:
                        p, denom, acc, k, v = _step_rv(q, k, v, p, denom, acc, maximum, kb, vb, kd, vd, slot, page,
                                                       phys2, next_phys, rows, first_q, last_q, SQ, SK, WINDOW, BM,
                                                       GROUP, SPLIT_MASK, SHUFFLED, PAGE_ROWS, VROW, SKM=LOOP_SKM)
                    else:
                        p, denom, acc, k, _ = _step(q, k, p, denom, acc, maximum, kb, vb, kd, vd, slot, page, phys2,
                                                    next_phys, rows, first_q, last_q, SQ, SK, WINDOW, BM, GROUP,
                                                    SPLIT_MASK, SHUFFLED, PAGE_ROWS, VROW, V3, vs, NOB=NOB, ones=ones,
                                                    SKM=LOOP_SKM)
                phys2 = next_phys
                slot = 1 - slot
                vs = (vs + 1) % 3
        if ILV5:
            acc = tlx.release_layout(_cat(acc0, acc1))
        if ILV2:
            eB, denom = _half_exp(rB, denom, maximum, VROW)
            p = _cat(eA.to(q.dtype), eB.to(q.dtype))
        elif ILV1:
            p = _cat(eA.to(q.dtype), eB.to(q.dtype))
        elif ILV6:
            p = _cat(eA.to(q.dtype), tl.exp2(sB).to(q.dtype))
        if ROT:
            if VROW == 3:
                denom += tl.sum(tl.reshape(p, [BM, 4, 16]), 1)
            p = p.to(q.dtype)
        if ROT2:
            pa, pb = _halves(p, BM)
            p = _cat(pa, tl.exp2(pb)).to(q.dtype)
        if V3:
            v = _get_v3(vb, vs, 2, SHUFFLED)
        elif RV:
            tlx.workgroup_barrier()
        else:
            v = _get_v(vb, slot, 2, SHUFFLED, (NOB & 64) != 0)
        denom = _den(p, denom, VROW)
        acc = _dot(p, v, acc)
        p, denom = _prob(
            q,
            k,
            denom,
            maximum,
            rows,
            end_page - 2,
            first_q,
            last_q,
            SQ,
            SK,
            WINDOW,
            BM,
            SPLIT_MASK and (NOB & 16777216) == 0,
            1 if VROW == 3 else VROW,
            TAIL and (NOB & 1024) == 0,
            KM,
        )
        k = _get_k(kb, slot, 1, SHUFFLED)
        _put_v_id(vd, vb, (vs + 2) % 3 if V3 else slot, phys2, PAGE_ROWS)
        if V3:
            v = _get_v3(vb, (vs + 1) % 3, 1, SHUFFLED)
        else:
            v = _get_v(vb, 1 - slot, 1, SHUFFLED, (NOB & 64) != 0)
        denom = _den(p, denom, VROW)
        acc = _dot(p, v, acc)
        if HALF and last_q - 1 - (end_page - 1) * 64 < 32:
            # Keys 32..63 of the last page are past every row's diagonal: QK, softmax, row sum and PV of
            # the lower 32 keys only. Bit-identical: the skipped keys have p == 0, and the full PV adds
            # their (zero) K chunk after this one.
            k_lo = _view_k_lo(kb, slot)
            s_lo = _dot(q, k_lo, tl.zeros((BM, 32), tl.float32))
            hi = rows + SK - SQ
            if (NOB & 1024) == 0:
                hi = tl.minimum(hi, SK - 1)
            j = tl.arange(0, 32)
            s_lo = tl.where((j & 23)[None, :] <= (hi - (end_page - 1) * 64)[:, None] - (j & 8)[None, :], s_lo,
                            -float("inf"))
            p_lo, denom = _finish(s_lo, denom, maximum, BM, q.dtype, 1 if VROW == 3 else VROW)
            tlx.async_amd_descriptor_wait(0)
            v_lo = _view_v_lo(vb, slot)
            if (NOB & 64) == 0:
                tlx.workgroup_barrier()
            if TAIL:
                if SK % 64:
                    v_lo = _mask_v(v_lo, (end_page - 1) * 64, SK)
            denom = _den(p_lo, denom, VROW)
            acc = _dot(p_lo, v_lo, acc)
        else:
            p, denom = _prob(
                q,
                k,
                denom,
                maximum,
                rows,
                end_page - 1,
                first_q,
                last_q,
                SQ,
                SK,
                WINDOW,
                BM,
                SPLIT_MASK and (NOB & 16777216) == 0,
                1 if VROW == 3 else VROW,
                TAIL and (NOB & 1024) == 0,
                KM,
            )
            if V3:
                v = _get_v3(vb, (vs + 2) % 3, 0, SHUFFLED)
            else:
                v = _get_v(vb, slot, 0, SHUFFLED, (NOB & 64) != 0)
            if TAIL:
                if SK % 64:
                    v = _mask_v(v, (end_page - 1) * 64, SK)
            denom = _den(p, denom, VROW)
            acc = _dot(p, v, acc)
    elif PIPE:
        phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page)
        tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 0), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)
        tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 0), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)
        if EXPLICIT:
            tlx.async_amd_descriptor_wait(2)
            q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
            tlx.workgroup_barrier()
        for page in range(first_page, end_page):
            slot = (page - first_page) % 2
            next_phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + page + 1, page + 1 < end_page, 0)
            tlx.async_amd_descriptor_load(
                kd,
                tlx.local_view(kb, 1 - slot),
                [next_phys * PAGE_ROWS, 0],
                clamp_bounds=not EXPLICIT,
            )
            tlx.async_amd_descriptor_load(
                vd,
                tlx.local_view(vb, 1 - slot),
                [next_phys * PAGE_ROWS, 0],
                clamp_bounds=not EXPLICIT,
            )
            tlx.async_amd_descriptor_wait(2)
            k = _view_k(kb, slot, SHUFFLED)
            v = _view_v(vb, slot, SHUFFLED, EXPLICIT=EXPLICIT)
            tlx.workgroup_barrier()
            if SPLIT_MASK:
                full = page * 64 + 63 <= first_q
                if WINDOW:
                    full &= page * 64 > last_q - 1 - WINDOW
                if full:
                    acc, maximum, denom = _consume(
                        q,
                        k,
                        v,
                        acc,
                        maximum,
                        denom,
                        rows,
                        page * 64,
                        SQ,
                        SK,
                        WINDOW,
                        BM,
                        FIXED,
                        False,
                        VROW,
                        TAIL,
                        EXPLICIT=EXPLICIT,
                    )
                else:
                    acc, maximum, denom = _consume(
                        q,
                        k,
                        v,
                        acc,
                        maximum,
                        denom,
                        rows,
                        page * 64,
                        SQ,
                        SK,
                        WINDOW,
                        BM,
                        FIXED,
                        VROW=VROW,
                        TAIL=TAIL,
                        EXPLICIT=EXPLICIT,
                    )
            else:
                acc, maximum, denom = _consume(
                    q,
                    k,
                    v,
                    acc,
                    maximum,
                    denom,
                    rows,
                    page * 64,
                    SQ,
                    SK,
                    WINDOW,
                    BM,
                    FIXED,
                    VROW=VROW,
                    TAIL=TAIL,
                    EXPLICIT=EXPLICIT,
                )
        tlx.async_amd_descriptor_wait(0)
    else:
        if EXPLICIT:
            tlx.async_amd_descriptor_wait(0)
            q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
            tlx.workgroup_barrier()
        for page in range(first_page, end_page):
            phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + page)
            tlx.async_amd_descriptor_load(kd, tlx.local_view(kb, 0), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)
            tlx.async_amd_descriptor_load(vd, tlx.local_view(vb, 0), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)
            tlx.async_amd_descriptor_wait(0)
            k = _view_k(kb, 0, SHUFFLED)
            v = _view_v(vb, 0, SHUFFLED, EXPLICIT=EXPLICIT)
            tlx.workgroup_barrier()
            acc, maximum, denom = _consume(q, k, v, acc, maximum, denom, rows, page * 64, SQ, SK, WINDOW, BM, FIXED,
                                           VROW=VROW, TAIL=TAIL, EXPLICIT=EXPLICIT)
    if FIXED:
        if ILV == 2 or ILV == 3 or ILV == 4 or ILV == 5:
            denom = tlx.release_layout(denom)
        denom = tl.sum(denom, 1) * (1.0 if VROW or not EXPLICIT else 0.0625)
    if FIXED and TDM_EPILOGUE:
        # Decide replay before storing, so no wait on the stores precedes the
        # cross-wave reduction.
        bad = (denom < 1.0e-20) | ~(denom < 1.0e20)
        if SAMPLED and BM >= 512:
            # A lower-clamped center can erase small probabilities without
            # making the denominator abnormal. Recover those rows.
            bad |= maximum <= -64.0
        if (NOB & 512) == 0:
            bad |= tl.sum((~(tl.abs(acc) < 3.402823466e38)).to(tl.int32), 1) > 0
        retry = tl.sum(((rows < SQ) & bad).to(tl.int32), 0) > 0
        if SPLITS and not SPLIT_WHOLE:
            # Publish the unnormalized FP32 partial (two 16 KB halves through the dead Q tile)
            # plus row sums and centers; a combine kernel merges the splits. A split that needs
            # the stable replay flags its block, and the caller replays the whole block.
            unit = (batch * KH + head // 8) * blocks + block
            slot_id = unit * NSPLIT + split
            if retry:
                tl.store(Flags + unit, 1)
            else:
                rid = tl.arange(0, BM)
                offs = (slot_id * (2 * BM) + rid)[:, None].to(tl.int64) * 64 + tl.arange(0, 64)[None, :]
                tl.store(Ws + offs, tlx.release_layout(acc))
                tl.store(Wd + slot_id * (2 * BM) + rid, denom)
                tl.store(Wd + slot_id * (2 * BM) + BM + rid, maximum)
            return retry
        if (NOB & 512) != 0:
            # One reciprocal per row, as the Gluon kernel's l_recip.
            result = acc * (1.0 / tl.maximum(denom, 1.0e-30))[:, None]
        else:
            result = acc / tl.maximum(denom[:, None], 1.0e-30)
        # Q is in registers; its LDS tile has the output tile's shape and strides.
        od = tl.make_tensor_descriptor(
            Out + q_start * KH * 8 * 64 + head * 64,
            [SQ, GROUP * 64],
            [KH * 8 * 64, 1],
            [BM // GROUP, GROUP * 64],
        )
        tlx.local_store(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]), result.to(Out.dtype.element_ty))
        tlx.async_amd_descriptor_store(od, tlx.local_view(qb, 0), [block * (BM // GROUP), 0], clamp_bounds=True)
        if (NOB & 32) == 0:
            tlx.async_amd_descriptor_wait(0)
        return retry
    result = acc / tl.maximum(denom[:, None], 1.0e-30)
    tl.store(Out + offsets, result.to(Out.dtype.element_ty), rows[:, None] < SQ)
    if FIXED:
        bad = (denom < 1.0e-20) | ~(denom < 1.0e20)
        if SAMPLED and BM >= 512:
            # A lower-clamped center can likewise erase small probabilities
            # without making the denominator abnormal. Recover those rows.
            bad |= maximum <= -64.0
        bad |= tl.sum((~(tl.abs(acc) < 3.402823466e38)).to(tl.int32), 1) > 0
        return tl.sum(((rows < SQ) & bad).to(tl.int32), 0) > 0
    return False


@triton.jit
def _replay(
    Q,
    K,
    V,
    Tables,
    Out,
    SQ,
    SK,
    NPAGES,
    KH: tl.constexpr,
    TABLE_STRIDE,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    GROUP: tl.constexpr,
    PIPE: tl.constexpr,
    PAD: tl.constexpr,
    SPLIT_MASK: tl.constexpr,
    REVERSE: tl.constexpr,
    TAIL: tl.constexpr,
):
    # Cap replay at 128 rows to avoid spills in the largest specialization.
    FACTOR: tl.constexpr = 4 if BM >= 512 else 2 if BM >= 64 else 1
    for chunk in tl.range(FACTOR, loop_unroll_factor=1):
        _pass(
            Q,
            K,
            V,
            Tables,
            Out,
            SQ,
            SK,
            NPAGES,
            KH,
            TABLE_STRIDE,
            WINDOW,
            BM // FACTOR,
            GROUP,
            PIPE,
            PAD,
            SPLIT_MASK,
            REVERSE,
            False,
            False,
            FACTOR,
            chunk,
            TAIL=TAIL,
        )


@triton.jit(do_not_specialize=["SQ", "SK", "NPAGES", "TABLE_STRIDE"])
def paged_prefill_kernel(
    Q,
    K,
    V,
    Tables,
    Out,
    SQ,
    SK,
    NPAGES,
    KH: tl.constexpr,
    TABLE_STRIDE,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    GROUP: tl.constexpr,
    PIPE: tl.constexpr,
    PAD: tl.constexpr,
    SPLIT_MASK: tl.constexpr,
    REVERSE: tl.constexpr,
    FIXED: tl.constexpr,
    DEEP: tl.constexpr,
    SAMPLED: tl.constexpr,
    TAIL: tl.constexpr,
):
    retry = _pass(
        Q,
        K,
        V,
        Tables,
        Out,
        SQ,
        SK,
        NPAGES,
        KH,
        TABLE_STRIDE,
        WINDOW,
        BM,
        GROUP,
        PIPE,
        PAD,
        SPLIT_MASK,
        REVERSE,
        FIXED,
        DEEP,
        # Preserve the established full-prefill fast path. Serving calls and
        # cached-prefix calls use the sampled reference.
        SAMPLED=SAMPLED,
        TAIL=TAIL,
    )
    if FIXED:
        if retry:
            _replay(
                Q,
                K,
                V,
                Tables,
                Out,
                SQ,
                SK,
                NPAGES,
                KH,
                TABLE_STRIDE,
                WINDOW,
                BM,
                GROUP,
                PIPE,
                PAD,
                SPLIT_MASK,
                REVERSE,
                TAIL,
            )


@triton.jit
def _tile(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, Ws, Wd, Flags, WS_ROWS, NSPLIT, KH: tl.constexpr,
          WINDOW: tl.constexpr, BM: tl.constexpr, SHUFFLED: tl.constexpr, HEAD_MAJOR: tl.constexpr,
          TABLE_READLANE: tl.constexpr, VROWSUM: tl.constexpr, ILV: tl.constexpr, SGB: tl.constexpr,
          V3RING: tl.constexpr, PROBE: tl.constexpr, NOB: tl.constexpr, SINGLE: tl.constexpr, OVR: tl.constexpr = False,
          px=0, py=0, pz=0, nx=0, ny=0):
    LPT: tl.constexpr = (NOB & 4096) != 0 and not HEAD_MAJOR
    SPLITS: tl.constexpr = (NOB & 2097152) != 0 and not LPT and not HEAD_MAJOR and not TABLE_READLANE
    if OVR:
        # Persistent tile (px, py, pz) of a (nx, ny, nz) grid; LPT/HEAD_MAJOR orders are not supported here.
        batch = pz
        linear = px + nx * py
        nblocks = nx
    else:
        batch, linear, nblocks = _cta_ids(KH, LPT)
    if SPLITS:
        batch = batch // NSPLIT
    PRE: tl.constexpr = (NOB & 16384) != 0 and not WINDOW
    pre0 = 0
    pre1 = 0
    pre2 = 0
    if PRE:
        # Issue the length and first page-table loads together instead of as a dependent chain.
        row = Tables + batch.to(tl.int64) * TABLE_STRIDE
        pre0 = tl.load(row)
        pre1 = tl.load(row + tl.minimum(1, TABLE_STRIDE - 1))
        pre2 = tl.load(row + tl.minimum(2, TABLE_STRIDE - 1))
        sk_pre = tl.load(UsedK + batch)
    q_start = tl.load(CuQ + batch)
    sq = tl.load(CuQ + batch + 1) - q_start
    if HEAD_MAJOR:
        block = nblocks - 1 - linear % nblocks
    else:
        block = nblocks - 1 - linear // KH
    active = block * (BM // 8) < sq
    if SINGLE and not PRE:
        # One sequence: load its KV length beside the query bounds instead of behind the early-exit test
        # (testing it keeps the load ahead of the branch).
        sk_pre = tl.load(UsedK + batch)
        active = active & (sk_pre >= 0)
    if active:
        if PRE or SINGLE:
            sk = sk_pre.to(tl.int32)
        else:
            sk = tl.load(UsedK + batch).to(tl.int32)
        retry = _pass(Q, K, V, Tables, Out, sq, sk, NPAGES, KH, TABLE_STRIDE, WINDOW, BM, 8, True, 8, True, True,
                      (NOB & 256) == 0, (NOB & 128) == 0 and (NOB & 256) == 0, Q_START=q_start, PACKED=True,
                      SHUFFLED=SHUFFLED, HEAD_MAJOR=HEAD_MAJOR, TDM_EPILOGUE=True, REF3=True,
                      TABLE_READLANE=TABLE_READLANE, VROWSUM=VROWSUM, ILV=ILV, SGB=SGB, V3RING=V3RING, PROBE=PROBE,
                      NOB=NOB, LPT=LPT, PRE=PRE, pre0=pre0, pre1=pre1, pre2=pre2, OVR=OVR, ovr_batch=batch,
                      ovr_linear=linear, ovr_blocks=nblocks, SPLITS=SPLITS, NSPLIT=NSPLIT, Ws=Ws, Wd=Wd, Flags=Flags,
                      WS_ROWS=WS_ROWS)
        if retry:
            if (NOB & 32) != 0:
                # The output store still reads the Q tile's LDS; drain it before the replay reuses LDS.
                tlx.async_amd_descriptor_wait(0)
            FACTOR: tl.constexpr = 4 if BM >= 512 else 2
            for chunk in tl.range(FACTOR, loop_unroll_factor=1):
                if block * (BM // 8) + chunk * (BM // (8 * FACTOR)) < sq:
                    _pass(Q, K, V, Tables, Out, sq, sk, NPAGES, KH, TABLE_STRIDE, WINDOW, BM // FACTOR, 8, True, 8,
                          True, True, False, False, FACTOR, chunk, q_start, True, SHUFFLED, HEAD_MAJOR=HEAD_MAJOR,
                          LPT=LPT, SPLITS=SPLITS, NSPLIT=NSPLIT, SPLIT_WHOLE=True, OVR=OVR, ovr_batch=batch,
                          ovr_linear=linear, ovr_blocks=nblocks)


@triton.jit(do_not_specialize=["NPAGES", "TABLE_STRIDE"])
def packed_prefill_kernel(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, Ws, Wd, Flags, WS_ROWS, NSPLIT,
                          NTILE_X, NTILE_Y, NTILE_Z, KH: tl.constexpr, WINDOW: tl.constexpr, BM: tl.constexpr,
                          SHUFFLED: tl.constexpr, HEAD_MAJOR: tl.constexpr = False,
                          TABLE_READLANE: tl.constexpr = False, VROWSUM: tl.constexpr = 0, ILV: tl.constexpr = False,
                          SGB: tl.constexpr = 0, V3RING: tl.constexpr = False, PROBE: tl.constexpr = False,
                          NOB: tl.constexpr = 0, SINGLE: tl.constexpr = False):
    PERSIST: tl.constexpr = (NOB & 4194304) != 0
    if PERSIST:
        # Persistent CTAs walk the tiles in the grid's dispatch order (x fastest), striding by the CTA count.
        nb = NTILE_X
        ntiles = nb * NTILE_Y * NTILE_Z
        for t in range(tl.program_id(0), ntiles, tl.num_programs(0)):
            _tile(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, Ws, Wd, Flags, WS_ROWS, NSPLIT, KH, WINDOW,
                  BM, SHUFFLED, HEAD_MAJOR, TABLE_READLANE, VROWSUM, ILV, SGB, V3RING, PROBE, NOB, SINGLE, True, t % nb,
                  (t // nb) % NTILE_Y, t // (nb * NTILE_Y), nb, NTILE_Y)
    else:
        _tile(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, Ws, Wd, Flags, WS_ROWS, NSPLIT, KH, WINDOW, BM,
              SHUFFLED, HEAD_MAJOR, TABLE_READLANE, VROWSUM, ILV, SGB, V3RING, PROBE, NOB, SINGLE)


@triton.jit
def _split_combine_kernel(Out, Ws, Wd, Flags, CuQ, KH: tl.constexpr, BM: tl.constexpr, NSPLIT: tl.constexpr):
    # Merge the FP32 KV-split partials of one query block: rescale to the largest center,
    # then normalize with one reciprocal per row (as the unsplit epilogue).
    block = tl.program_id(0)
    kvh = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(CuQ + batch)
    sq = tl.load(CuQ + batch + 1) - q_start
    if block * (BM // 8) < sq:
        unit = (batch * KH + kvh) * tl.num_programs(0) + block
        if tl.load(Flags + unit) == 0:
            rows = tl.arange(0, BM)
            cols = tl.arange(0, 32)
            center = tl.full([BM], -float("inf"), tl.float32)
            for s in tl.static_range(NSPLIT):
                center = tl.maximum(center, tl.load(Wd + (unit * NSPLIT + s) * (2 * BM) + BM + rows))
            acc_a = tl.zeros([BM, 32], tl.float32)
            acc_b = tl.zeros([BM, 32], tl.float32)
            denom = tl.zeros([BM], tl.float32)
            for s in tl.static_range(NSPLIT):
                base = (unit * NSPLIT + s) * (2 * BM)
                f = tl.exp2(tl.load(Wd + base + BM + rows) - center)
                denom += tl.load(Wd + base + rows) * f
                acc_a += tl.load(Ws + (base + rows)[:, None].to(tl.int64) * 64 + cols[None, :]) * f[:, None]
                acc_b += tl.load(Ws + (base + rows)[:, None].to(tl.int64) * 64 + 32 + cols[None, :]) * f[:, None]
            r = 1.0 / tl.maximum(denom, 1.0e-30)
            token = block * (BM // 8) + rows // 8
            offs = ((q_start + token).to(tl.int64) * (KH * 8) + kvh * 8 + rows % 8) * 64
            ok = (token < sq)[:, None]
            tl.store(Out + offs[:, None] + cols[None, :], (acc_a * r[:, None]).to(Out.dtype.element_ty), ok)
            tl.store(Out + offs[:, None] + 32 + cols[None, :], (acc_b * r[:, None]).to(Out.dtype.element_ty), ok)
        else:
            tl.store(Flags + unit, 0)


_SPLIT_WS = {}


def _split_workspace(device, rows, units):
    # Flags start at zero and the combine kernel clears every flag it reads. Never freed (graphs keep pointers).
    key = (str(device), rows, units)
    if key not in _SPLIT_WS:
        _SPLIT_WS[key] = (torch.empty((max(rows, 1), 64), dtype=torch.float32,
                                      device=device), torch.empty(max(rows, 1), dtype=torch.float32, device=device),
                          torch.zeros(max(units, 1), dtype=torch.int32, device=device))
    return _SPLIT_WS[key]


def _pick_splits(waves, slots, pages):
    # Smallest split count whose last round is nearly full, if the unsplit grid wastes >10% of a round.
    eff = lambda r: r / -(-r // 1)
    r = waves / slots
    if eff(r) >= 0.9:
        return 1
    for s in (2, 3, 4):
        if pages / s >= 24 and eff(r * s) >= 0.95:
            return s
    return 1


def _cl_opts(win, sym):
    opts = ((("amdgpu-va-vdst-lookback-window", str(win)), ) if win else
            ()) + ((("amdgpu-anti-hints-coexec-symmetric", "1"), ) if sym else ())
    return {"llvm_cl_opts": opts} if opts else {}


def launch_packed(q, k, v, tables, out, cu_q, used_k, max_q, *, window=0, max_context_len=0, shuffled=False, bm=0,
                  warps=4, vrowsum=0, ilv=0, sgb=0, tree=1, v3=0, probe=0, nob=617, rla=1, wpe=0, win=0, trl=-1, hm=-1,
                  lpt=-1, single=-1, ones=-1, splitkv=0, persist=0, sym=-1, km=-1, half=-1):
    kh = q.shape[1] // 8
    # A window covering every sequence's KV length is exactly global causal attention.
    window = 0 if window and max_context_len <= window else window
    if not bm:
        # Long global prompts: wider tiles at one wave per SIMD amortize each K/V page over more rows
        # (facebookexperimental/triton#5674). 512 rows fit without the deferred FP32 P cast; long chunked
        # prefixes gain from 256 rows only.
        bm = 128
        if not window and max_q >= 16384:
            bm = 512 if max_context_len == max_q else 256
            wpe = wpe or 1
            if bm == 512:
                nob &= ~8
    # Long cached prefixes over many KV heads: keep one head group's query
    # blocks together for L2 reuse and fetch page-table entries in chunks.
    long_prefix = not window and kh >= 16 and max_context_len - max_q >= 16384
    if long_prefix and ilv >= 2:
        ilv = 0
    grid = (triton.cdiv(max_q * 8, bm), kh, used_k.numel())
    # Short KV over several sequences: order query blocks heavy-first across sequences for tail balance.
    # Long KV keeps per-sequence order (L2 locality).
    if lpt < 0:
        lpt = used_k.numel() > 1 and max_context_len <= 2048 and not persist
    nob = nob | 4096 if lpt else nob & ~4096
    if nob & 4096 and not (long_prefix if hm < 0 else hm):
        grid = (kh, used_k.numel(), grid[0])
    # Short global attention over a grid of more than 1.5 rounds at two waves per SIMD: a third
    # resident CTA per SIMD beats the slightly worse 336-VGPR schedule. Prefix grids and causal KV >= 8192
    # lose 1-3% with it.
    if wpe < 0:
        wpe = 2 if window or long_prefix else -wpe
    if not wpe:
        cus = torch.cuda.get_device_properties(q.device).multi_processor_count
        wpe = 3 if not window and max_context_len <= 2048 and grid[0] * grid[1] * grid[2] * warps > 12 * cus else 2
    # One sequence: drop the early-exit test so the length loads issue together (spills at three waves).
    single = used_k.numel() == 1 and (wpe == 2 if single < 0 else bool(single))
    # Symmetric WMMA/TRANS WAR anti-hints (codegen cg_occ5+): fewer hazard v_nops in the steady loop; short KV loses.
    if sym < 0:
        sym = max_context_len > 2048
    # Row-sum ones tile resident in VGPRs (spills at three waves).
    if ones < 0:
        ones = wpe == 2
    nob = nob | 1048576 if ones else nob & ~1048576
    # Threshold key masks (one compare per element) and the half last page: bit-identical, fewer epilogue VALU/WMMA.
    nob = nob | 134217728 if km != 0 else nob & ~134217728
    nob = nob | 268435456 if half != 0 else nob & ~268435456
    # Long KV over a grid that leaves its last round mostly empty: split every block's KV range.
    nsplit = 1
    if splitkv and not window and not long_prefix and not nob & 4096 and wpe == 2 and max_context_len >= 4096:
        cus = torch.cuda.get_device_properties(q.device).multi_processor_count
        nsplit = _pick_splits(grid[0] * grid[1] * grid[2] * warps, 8 * cus, max_context_len //
                              64) if splitkv < 0 else max(1, splitkv)
    ws, wd, flags, ws_rows = out, out, cu_q, 0
    if nsplit > 1:
        units = grid[0] * grid[1] * grid[2]
        ws_rows = units * nsplit * 2 * bm
        ws, wd, flags = _split_workspace(q.device, ws_rows, units)
        nob |= 2097152
        grid = (grid[0], grid[1], grid[2] * nsplit)
    tiles = grid
    if persist and not (long_prefix if hm < 0 else hm) and not nob & 4096 and nsplit == 1:
        # persist x one CTA per resident slot (waves_per_eu CTAs per CU), each looping over tiles.
        cus = torch.cuda.get_device_properties(q.device).multi_processor_count
        nob |= 4194304
        grid = (min(grid[0] * grid[1] * grid[2], wpe * cus * persist), 1, 1)
    res = packed_prefill_kernel[grid](q, k, v, tables, out, cu_q, used_k, k.shape[0], tables.stride(0), ws, wd, flags,
                                      ws_rows, nsplit, tiles[0], tiles[1], tiles[2], kh, window, bm, shuffled,
                                      HEAD_MAJOR=long_prefix if hm < 0 else bool(hm),
                                      TABLE_READLANE=long_prefix if trl < 0 else bool(trl), VROWSUM=vrowsum,
                                      ILV=int(ilv), SGB=sgb, V3RING=bool(v3), PROBE=bool(probe), NOB=int(nob),
                                      SINGLE=single, num_warps=warps, waves_per_eu=wpe,
                                      enable_tree_reduction=bool(tree), reverse_local_assignment=bool(rla),
                                      llvm_fn_attrs="amdgpu-sched-strategy=coexec", **_cl_opts(win, sym))
    if nsplit > 1:
        _split_combine_kernel[(grid[0], grid[1], grid[2] // nsplit)](out, ws, wd, flags, cu_q, kh, bm, nsplit,
                                                                     num_warps=4)
    return res


def launch(
    q,
    k,
    v,
    tables,
    out,
    *,
    sk=None,
    window=0,
    bm=64,
    group=1,
    pipe=False,
    pad=0,
    split_mask=False,
    reverse=False,
    warps=4,
    waves=1,
    fixed=False,
    deep=False,
    reverse_local_assignment=False,
    enable_wmma_queuing=False,
    llvm_fn_attrs="",
):
    if warps not in (2, 4):
        raise ValueError("The explicit WMMA pipeline supports two or four waves")
    b, sq, q_heads, _ = q.shape
    sk = sq if sk is None else sk
    # A window covering the full KV length is exactly global causal attention.
    window = 0 if window and sk <= window else window
    return paged_prefill_kernel[(triton.cdiv(sq * group, bm), q_heads // group, b)](
        q,
        k,
        v,
        tables,
        out,
        sq,
        sk,
        k.shape[0],
        k.shape[2],
        tables.stride(0),
        window,
        bm,
        group,
        pipe,
        pad,
        split_mask,
        reverse,
        fixed,
        deep,
        sk != sq,
        sk % 64 != 0,
        num_warps=warps,
        waves_per_eu=waves,
        reverse_local_assignment=reverse_local_assignment,
        enable_wmma_queuing=enable_wmma_queuing,
        llvm_fn_attrs=llvm_fn_attrs,
    )
