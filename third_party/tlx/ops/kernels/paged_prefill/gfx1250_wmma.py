"""Shared BF16/FP8 KV paged prefill pipeline for gfx1250 TLX.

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

import triton
import triton.language as tl
import triton.language.extra.tlx as tlx


@triton.constexpr_function
def _wmma_layout(warps):
    # Construct the layout at compile time. A global layout can memoize a
    # process-specific hash that changes the JIT cache key across workers.
    if warps == 4:
        return tlx.amd_wmma_layout([[2, 0], [4, 0]], [[0, 1], [1, 0]], instr_shape=(16, 16, 32))
    return tlx.amd_wmma_layout([[1, 0]] if warps == 2 else [], instr_shape=(16, 16, 32))


@triton.jit
def _dot(a, b, c, *, EXPLICIT: tl.constexpr = True):
    if EXPLICIT:
        layout: tl.constexpr = _wmma_layout(tlx.num_warps())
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
def _qk(q, k, k_scale=None, *, EXPLICIT: tl.constexpr = True, ONLINE: tl.constexpr = False):
    # E4M3 values convert exactly to BF16. Apply the head's descale after
    # the FP32 dot, without rounding scaled K or Q back to BF16.
    scores = _dot(q, k, tl.zeros((q.shape[0], k.shape[1]), tl.float32), EXPLICIT=EXPLICIT)
    if k_scale is None:
        if ONLINE:
            return _scale_online(scores)
        else:
            return scores * (0.125 * 1.4426950408889634)
    else:
        scale = k_scale * (0.125 * 1.4426950408889634)
        if ONLINE:
            # As in _scale_online, max and exponent must see identical rounding.
            return tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2;", constraints="=v,v,v", args=[scores, scale],
                                             dtype=tl.float32, is_pure=True, pack=1)
        else:
            return scores * scale


@triton.jit
def _absolute_rows(rows, SQ, SK):
    # Padding is never stored. Clamp only those rows before adding a prefix
    # near INT32_MAX, keeping the causal/window masks in 32-bit registers.
    return tl.minimum(rows, SQ - 1) + (SK - SQ)


@triton.jit
def _mask_v(v, key_start, SK, *, EXPLICIT: tl.constexpr = True):
    # An inferred tail-mask layout can propagate back to V loads and add
    # LDS conversions. Keep four-wave masking in the dot-operand layout.
    if EXPLICIT and tlx.num_warps() == 4:
        layout: tl.constexpr = tlx.dot_operand_layout(1, _wmma_layout(4), k_width=8)
        idx = tlx.require_layout(tl.arange(0, 64), tlx.slice_layout(layout, 1))
        v = tlx.require_layout(v, layout)
    else:
        idx = tl.arange(0, 64)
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
    *,
    EXPLICIT: tl.constexpr = True,
    k_scale=None,
):
    scores = _qk(q, k, k_scale, EXPLICIT=EXPLICIT, ONLINE=not FIXED)
    if MASK:
        keys = key_start + tl.arange(0, 64)
        valid = (keys[None, :] <= _absolute_rows(rows, SQ, SK)[:, None]) & (keys[None, :] < SK)
        if WINDOW:
            valid &= keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW
        scores = tl.where(valid, scores, -float("inf"))
    if SK % 64:
        # Zero masked values too: an unwritten final-page slot may hold NaN,
        # and zero probability alone does not prevent 0 * NaN in PV.
        v = _mask_v(v, key_start, SK, EXPLICIT=EXPLICIT)
    if FIXED:
        p, denom = _finish(scores, denom, maximum, BM, q.dtype, EXPLICIT=EXPLICIT)
        if EXPLICIT:
            denom = _dot(p, tl.full((64, 16), 1.0, q.dtype), denom)
        acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
        return acc, maximum, denom
    else:
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        # Only an all-masked row needs a finite center. Clamping finite
        # negative maxima would underflow every probability during recovery.
        center = tl.where(new_max == -float("inf"), 0.0, new_max)
        p = tl.exp2(scores - center[:, None])
        alpha = tl.exp2(maximum - center)
        denom = denom * alpha + tl.sum(p, 1)
        acc *= alpha[:, None]
        acc = _dot(p.to(q.dtype), v, acc, EXPLICIT=EXPLICIT)
        return acc, new_max, denom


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
    *,
    EXPLICIT: tl.constexpr = True,
    k_scale=None,
):
    scores = _qk(q, k, k_scale, EXPLICIT=EXPLICIT)
    partial = True
    if SPLIT:
        full = page * 64 + 63 <= first_q
        if WINDOW:
            full &= page * 64 > last_q - 1 - WINDOW
        partial = not full
    if partial:
        keys = page * 64 + tl.arange(0, 64)
        valid = (keys[None, :] <= _absolute_rows(rows, SQ, SK)[:, None]) & (keys[None, :] < SK)
        if WINDOW:
            valid &= keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW
        scores = tl.where(valid, scores, -float("inf"))
    return scores


@triton.jit
def _finish(scores, denom, maximum, BM: tl.constexpr, DTYPE: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    p = tl.exp2(scores - maximum[:, None])
    if not EXPLICIT:
        parts = tl.reshape(p, [BM, 2, 4, 8])
        denom += tl.sum(tl.sum(parts, 3), 1)
    return p.to(DTYPE), denom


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
    *,
    EXPLICIT: tl.constexpr = True,
    k_scale=None,
):
    # This helper consumes only the final two pages. They are entirely
    # above a 2048-token window's lower edge; only causality can mask them.
    scores = _scores(q, k, rows, page, first_q, last_q, SQ, SK, 0 if EXPLICIT else WINDOW, BM, SPLIT, EXPLICIT=EXPLICIT,
                     k_scale=k_scale)
    return _finish(scores, denom, maximum, BM, q.dtype, EXPLICIT=EXPLICIT)


@triton.jit
def _view_k(kb, slot, SHUFFLED: tl.constexpr):
    if SHUFFLED and kb.type.element_ty == tl.float8e4nv:
        # Read contiguous FP8 packs before changing logical axes. Letting a
        # BF16 dot layout propagate through the packed LDS views scalarizes
        # these reads to bytes. Extra waves replicate the same KV operand.
        layout: tl.constexpr = tlx.layout(shape=((16, 2, tlx.num_warps()), (8, 4, 4)),
                                          stride=((16, 8, 0), (1, 1024, 256)))
        raw = tlx.local_load(tlx.local_view(kb, slot), layout=layout)
        return raw.reshape((4, 64, 16)).trans(1, 0, 2).reshape((64, 64)).trans().to(tl.bfloat16)
    elif SHUFFLED:
        X: tl.constexpr = 128 // kb.type.element_ty.primitive_bitwidth
        view = tlx.local_reshape(tlx.local_view(kb, slot), [64 // X, 64, X])
        view = tlx.local_trans(view, [1, 0, 2])
        view = tlx.local_reshape(view, [64, 64])
        return tlx.local_load(tlx.local_trans(view)).to(tl.bfloat16)
    elif kb.type.element_ty == tl.float8e4nv:
        # In linear K each lane reads eight adjacent head elements. Transpose
        # in registers so the LDS load stays vectorized through conversion.
        layout: tl.constexpr = tlx.layout(shape=((16, 2, tlx.num_warps()), (8, 4, 4)),
                                          stride=((64, 8, 0), (1, 16, 1024)))
        return tlx.local_load(tlx.local_view(kb, slot), layout=layout).trans().to(tl.bfloat16)
    else:
        return tlx.local_load(tlx.local_trans(tlx.local_view(kb, slot))).to(tl.bfloat16)


@triton.jit
def _view_v(vb, slot, SHUFFLED: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    if SHUFFLED and vb.type.element_ty == tl.float8e4nv:
        layout: tl.constexpr = tlx.layout(shape=((16, 2, tlx.num_warps()), (8, 4, 4)),
                                          stride=((16, 8, 0), (1, 1024, 256)))
        raw = tlx.local_load(tlx.local_view(vb, slot), layout=layout)
        v = raw.reshape((4, 64, 16)).trans(0, 2, 1).reshape((64, 64))
    elif SHUFFLED:
        X: tl.constexpr = 128 // vb.type.element_ty.primitive_bitwidth
        view = tlx.local_reshape(tlx.local_view(vb, slot), [64 // X, 64, X])
        view = tlx.local_trans(view, [0, 2, 1])
        v = tlx.local_load(tlx.local_reshape(view, [64, 64]))
    elif vb.type.element_ty == tl.float8e4nv:
        # V needs eight successive keys per lane. The transposed LDS load
        # (ds_load_tr8_b64) gathers them directly into the WMMA operand.
        layout: tl.constexpr = tlx.layout(shape=((16, 2, tlx.num_warps()), (8, 4, 4)),
                                          stride=((1, 512, 0), (64, 1024, 16)))
        v = tlx.local_load(tlx.local_view(vb, slot), layout=layout)
    else:
        v = tlx.local_load(tlx.local_view(vb, slot))
    v = v.to(tl.bfloat16)
    if EXPLICIT and tlx.num_warps() == 4:
        v = tlx.require_layout(v, tlx.dot_operand_layout(1, _wmma_layout(4), k_width=8))
    return v


@triton.jit
def _get_k(kb, slot, wait: tl.constexpr, SHUFFLED: tl.constexpr):
    tlx.async_amd_descriptor_wait(wait)
    return _view_k(kb, slot, SHUFFLED)


@triton.jit
def _get_v(vb, slot, wait: tl.constexpr, SHUFFLED: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    tlx.async_amd_descriptor_wait(wait)
    v = _view_v(vb, slot, SHUFFLED, EXPLICIT=EXPLICIT)
    # Finish every wave's LDS reads before reusing a stage.
    tlx.workgroup_barrier()
    return v


@triton.jit
def _put_k_id(desc, buf, slot, phys, PAGE_ROWS: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    tlx.async_amd_descriptor_load(desc, tlx.local_view(buf, slot), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)


@triton.jit
def _put_v_id(desc, buf, slot, phys, PAGE_ROWS: tl.constexpr, *, EXPLICIT: tl.constexpr = True):
    tlx.async_amd_descriptor_load(desc, tlx.local_view(buf, slot), [phys * PAGE_ROWS, 0], clamp_bounds=not EXPLICIT)


@triton.jit
def _put_out(Out, result, offsets, rows, row_start, q_start, head, SQ, KH: tl.constexpr, BM: tl.constexpr,
             GROUP: tl.constexpr, STAGED: tl.constexpr):
    if STAGED:
        # Register stores to query rows on many pages hold the wave, and stall
        # LDS for the tile sharing its compute unit, until every address has
        # translated. Stage the tile and let the data mover write it.
        od = tl.make_tensor_descriptor(
            Out + q_start * KH * 8 * 64 + head * 64,
            [SQ, GROUP * 64],
            [KH * 8 * 64, 1],
            [BM // GROUP, GROUP * 64],
        )
        ob = tlx.local_alloc((BM // GROUP, GROUP * 64), Out.dtype.element_ty, 1)
        tlx.local_store(tlx.local_reshape(tlx.local_view(ob, 0), [BM, 64]), result.to(Out.dtype.element_ty))
        # A replay chunk entirely past the last row has nothing to store.
        if row_start < SQ:
            tlx.async_amd_descriptor_store(od, tlx.local_view(ob, 0), [row_start.to(tl.int32), 0], clamp_bounds=True)
            tlx.async_amd_descriptor_wait(0)
    else:
        tl.store(Out + offsets, result.to(Out.dtype.element_ty), rows[:, None] < SQ)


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
    STAGED: tl.constexpr = False,
    *,
    EXPLICIT: tl.constexpr = True,
    k_scale=None,
    v_scale=None,
):
    batch = tl.program_id(2)
    if EXPLICIT:
        blocks = tl.num_programs(0) if PACKED else tl.cdiv(SQ * GROUP, BM * FACTOR)
        linear = tl.program_id(0).to(tl.int64) + tl.program_id(1).to(tl.int64) * blocks
        block = (linear // (KH * 8 // GROUP)).to(tl.int32)
        if REVERSE:
            block = blocks - 1 - block
        block = block * FACTOR + CHUNK
        head = ((linear % (KH * 8 // GROUP)) * GROUP).to(tl.int32)
    else:
        block = tl.program_id(0)
        if REVERSE:
            block = tl.cdiv(SQ * GROUP, BM) - 1 - block
        head = tl.program_id(1) * GROUP
    kv_head = head // 8
    # Scalar bounds need headroom for the cached prefix and ceil division.
    # Power-of-two query tiles keep even their padded rows within int32.
    row_start = block.to(tl.int64) * (BM // GROUP)
    row_ids = tl.arange(0, BM)
    rows = (row_start + row_ids // GROUP).to(tl.int32)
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
        q_row = tl.minimum(row_start, SQ).to(tl.int32)
        tlx.async_amd_descriptor_load(qd, tlx.local_view(qb, 0), [q_row, 0], clamp_bounds=True)
    else:
        q = tl.load(Q + offsets, rows[:, None] < SQ, 0)
    if SHUFFLED:
        # Each physical head occupies 4096 contiguous elements. The LDS
        # views decode BF16 inner8 or FP8 inner16 packing without a gather.
        kd = tl.make_tensor_descriptor(K + kv_head * 4096, [NPAGES * KH * 8, 512], [512, 1], [8, 512])
        vd = tl.make_tensor_descriptor(V + kv_head * 4096, [NPAGES * KH * 8, 512], [512, 1], [8, 512])
        kb = tlx.local_alloc((8, 512), K.dtype.element_ty, 2 if PIPE or FIXED else 1)
        vb = tlx.local_alloc((8, 512), V.dtype.element_ty, 2 if PIPE else 1)
        PAGE_ROWS: tl.constexpr = KH * 8
    else:
        kd = tl.make_tensor_descriptor(K + kv_head * 64, [NPAGES * 64, 64], [KH * 64, 1], [64, 64])
        vd = tl.make_tensor_descriptor(V + kv_head * 64, [NPAGES * 64, 64], [KH * 64, 1], [64, 64])
        if PAD:
            layout: tl.constexpr = tlx.padded_shared_layout_encoding.with_identity_for([(64, PAD)], [64, 64], [1, 0])
            kb = tlx.local_alloc((64, 64), K.dtype.element_ty, 2 if PIPE or FIXED else 1, layout=layout)
        else:
            kb = tlx.local_alloc((64, 64), K.dtype.element_ty, 2 if PIPE or FIXED else 1)
        vb = tlx.local_alloc((64, 64), V.dtype.element_ty, 2 if PIPE else 1)
        PAGE_ROWS: tl.constexpr = 64
    first_q = row_start + (SK - SQ)
    last_q = tl.minimum(first_q + BM // GROUP, SK)
    first_page = 0
    if WINDOW:
        first_page = tl.maximum(0, (first_q - WINDOW + 1) // 64).to(tl.int32)
    end_page = tl.cdiv(last_q, 64).to(tl.int32)
    maximum = tl.full([BM], 0.0 if FIXED else -float("inf"), tl.float32)
    if FIXED and DEEP:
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
        _put_k_id(kd, kb, 0, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_first), PAGE_ROWS,
                  EXPLICIT=EXPLICIT)
        _put_k_id(kd, kb, 1, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_page), PAGE_ROWS,
                  EXPLICIT=EXPLICIT)
        if EXPLICIT:
            tlx.async_amd_descriptor_wait(2)
            q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
        k_first = _get_k(kb, 0, 1, SHUFFLED)
        first_scores = _scores(q, k_first, rows, reference_first, first_q, last_q, SQ, SK, WINDOW, BM, True,
                               EXPLICIT=EXPLICIT, k_scale=k_scale)
        first_max = tl.max(first_scores, 1)
        k_last = _get_k(kb, 1, 0, SHUFFLED)
        last_scores = _scores(q, k_last, rows, reference_page, first_q, last_q, SQ, SK, WINDOW, BM, True,
                              EXPLICIT=EXPLICIT, k_scale=k_scale)
        maximum = tl.maximum(first_max, tl.max(last_scores, 1))
        maximum = _reference_center(maximum, BM)
        tlx.workgroup_barrier()
    if FIXED:
        denom = tl.zeros([BM, 16 if EXPLICIT else 4], tl.float32)
    else:
        denom = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, 64], tl.float32)
    if use_deep:
        phys0 = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page)
        phys1 = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page + 1)
        phys2 = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page + 2)
        _put_k_id(kd, kb, 0, phys0, PAGE_ROWS, EXPLICIT=EXPLICIT)
        _put_k_id(kd, kb, 1, phys1, PAGE_ROWS, EXPLICIT=EXPLICIT)
        _put_v_id(vd, vb, 0, phys0, PAGE_ROWS, EXPLICIT=EXPLICIT)
        if EXPLICIT:
            tlx.async_amd_descriptor_wait(3)
            q = tlx.local_load(tlx.local_reshape(tlx.local_view(qb, 0), [BM, 64]))
            tlx.workgroup_barrier()
        k = _get_k(kb, 0, 2, SHUFFLED)
        tlx.workgroup_barrier()
        if BM // GROUP <= 64:
            first_scores = _qk(q, k, k_scale, EXPLICIT=EXPLICIT)
            if WINDOW:
                keys = first_page * 64 + tl.arange(0, 64)
                first_scores = tl.where(keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW, first_scores,
                                        -float("inf"))
        else:
            first_scores = _scores(q, k, rows, first_page, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK,
                                   EXPLICIT=EXPLICIT, k_scale=k_scale)
        if SAMPLED:
            first_max = tl.max(first_scores, 1)
            if WINDOW:
                # Both left-edge pages are already queued. Reuse their QK
                # scores for the reference and the two peeled iterations.
                reference_page = first_page + 1
                reference_k = _get_k(kb, 1, 1, SHUFFLED)
            else:
                reference_page = tl.maximum(first_page, (first_q + 1) // 64 - 1).to(tl.int32)
                _put_k_id(kd, kb, 0, tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + reference_page), PAGE_ROWS,
                          EXPLICIT=EXPLICIT)
                reference_k = _get_k(kb, 0, 0, SHUFFLED)
            if BM // GROUP <= 64:
                reference_scores = _qk(q, reference_k, k_scale, EXPLICIT=EXPLICIT)
            else:
                reference_scores = _scores(q, reference_k, rows, reference_page, first_q, last_q, SQ, SK, WINDOW, BM,
                                           True, EXPLICIT=EXPLICIT, k_scale=k_scale)
            if WINDOW:
                keys = reference_page * 64 + tl.arange(0, 64)
                reference_scores = tl.where(keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW,
                                            reference_scores, -float("inf"))
                next_scores = reference_scores
            maximum = tl.maximum(first_max, tl.max(reference_scores, 1))
            maximum = _reference_center(maximum, BM)
            tlx.workgroup_barrier()
        p, denom = _finish(first_scores, denom, maximum, BM, q.dtype, EXPLICIT=EXPLICIT)
        _put_k_id(kd, kb, 0, phys2, PAGE_ROWS, EXPLICIT=EXPLICIT)
        _put_v_id(vd, vb, 1, phys1, PAGE_ROWS, EXPLICIT=EXPLICIT)
        if not (WINDOW and SAMPLED):
            k = _get_k(kb, 1, 3, SHUFFLED)
        slot = 0
        body_begin = first_page
        if WINDOW:
            # Peel the second possible lower-edge page. The steady loop
            # then has no masks or per-iteration visibility branches, even
            # when runtime lengths place a query tile across a page boundary.
            next_phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + first_page + 3)
            if not SAMPLED:
                if BM // GROUP <= 64:
                    next_scores = _qk(q, k, k_scale, EXPLICIT=EXPLICIT)
                    keys = (first_page + 1) * 64 + tl.arange(0, 64)
                    next_scores = tl.where(keys[None, :] > _absolute_rows(rows, SQ, SK)[:, None] - WINDOW, next_scores,
                                           -float("inf"))
                else:
                    next_scores = _scores(q, k, rows, first_page + 1, first_q, last_q, SQ, SK, WINDOW, BM, True,
                                          EXPLICIT=EXPLICIT, k_scale=k_scale)
            v = _get_v(vb, 0, 2, SHUFFLED, EXPLICIT=EXPLICIT)
            _put_k_id(kd, kb, 1, next_phys, PAGE_ROWS, EXPLICIT=EXPLICIT)
            if EXPLICIT:
                denom = _dot(p, tl.full((64, 16), 1.0, q.dtype), denom, EXPLICIT=EXPLICIT)
            acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
            p, denom = _finish(next_scores, denom, maximum, BM, q.dtype, EXPLICIT=EXPLICIT)
            k = _get_k(kb, 0, 2, SHUFFLED)
            _put_v_id(vd, vb, 0, phys2, PAGE_ROWS, EXPLICIT=EXPLICIT)
            phys2 = next_phys
            slot = 1
            body_begin += 1
        for page in range(body_begin, end_page - 3):
            next_phys = tl.load(Tables + batch.to(tl.int64) * TABLE_STRIDE + page + 3)
            # With <=64 distinct query positions, every key in this
            # prologue-excluded iteration is strictly before the earliest query.
            # At most two pages intersect the left window boundary, even
            # when a runtime prefix places the query tile across a page.
            # The prologue and peeled step covered both lower-edge pages.
            if BM // GROUP <= 64 and k_scale is not None:
                # Fuse the FP8 descale and fixed-reference subtraction in the
                # fully visible interior. Online replay keeps rounded scores.
                raw_scores = _dot(q, k, tl.zeros((BM, 64), tl.float32), EXPLICIT=EXPLICIT)
                next_scores = tl.fma(raw_scores, k_scale * (0.125 * 1.4426950408889634), -maximum[:, None])
            elif BM // GROUP <= 64:
                next_scores = _qk(q, k, k_scale, EXPLICIT=EXPLICIT)
            else:
                next_scores = _scores(q, k, rows, page + 1, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK,
                                      EXPLICIT=EXPLICIT, k_scale=k_scale)
            v = _get_v(vb, slot, 2, SHUFFLED, EXPLICIT=EXPLICIT)
            _put_k_id(kd, kb, 1 - slot, next_phys, PAGE_ROWS, EXPLICIT=EXPLICIT)
            if EXPLICIT:
                denom = _dot(p, tl.full((64, 16), 1.0, q.dtype), denom, EXPLICIT=EXPLICIT)
            acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
            center = tl.full([BM], 0.0, tl.float32) if BM // GROUP <= 64 and k_scale is not None else maximum
            p, denom = _finish(next_scores, denom, center, BM, q.dtype, EXPLICIT=EXPLICIT)
            k = _get_k(kb, slot, 2, SHUFFLED)
            _put_v_id(vd, vb, slot, phys2, PAGE_ROWS, EXPLICIT=EXPLICIT)
            phys2 = next_phys
            slot = 1 - slot
        v = _get_v(vb, slot, 2, SHUFFLED, EXPLICIT=EXPLICIT)
        if EXPLICIT:
            denom = _dot(p, tl.full((64, 16), 1.0, q.dtype), denom, EXPLICIT=EXPLICIT)
        acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
        p, denom = _prob(q, k, denom, maximum, rows, end_page - 2, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK,
                         EXPLICIT=EXPLICIT, k_scale=k_scale)
        k = _get_k(kb, slot, 1, SHUFFLED)
        _put_v_id(vd, vb, slot, phys2, PAGE_ROWS, EXPLICIT=EXPLICIT)
        v = _get_v(vb, 1 - slot, 1, SHUFFLED, EXPLICIT=EXPLICIT)
        if EXPLICIT:
            denom = _dot(p, tl.full((64, 16), 1.0, q.dtype), denom, EXPLICIT=EXPLICIT)
        acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
        p, denom = _prob(q, k, denom, maximum, rows, end_page - 1, first_q, last_q, SQ, SK, WINDOW, BM, SPLIT_MASK,
                         EXPLICIT=EXPLICIT, k_scale=k_scale)
        v = _get_v(vb, slot, 0, SHUFFLED, EXPLICIT=EXPLICIT)
        if SK % 64:
            v = _mask_v(v, (end_page - 1) * 64, SK, EXPLICIT=EXPLICIT)
        if EXPLICIT:
            denom = _dot(p, tl.full((64, 16), 1.0, q.dtype), denom, EXPLICIT=EXPLICIT)
        acc = _dot(p, v, acc, EXPLICIT=EXPLICIT)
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
                    acc, maximum, denom = _consume(q, k, v, acc, maximum, denom, rows, page * 64, SQ, SK, WINDOW, BM,
                                                   FIXED, False, EXPLICIT=EXPLICIT, k_scale=k_scale)
                else:
                    acc, maximum, denom = _consume(q, k, v, acc, maximum, denom, rows, page * 64, SQ, SK, WINDOW, BM,
                                                   FIXED, EXPLICIT=EXPLICIT, k_scale=k_scale)
            else:
                acc, maximum, denom = _consume(q, k, v, acc, maximum, denom, rows, page * 64, SQ, SK, WINDOW, BM, FIXED,
                                               EXPLICIT=EXPLICIT, k_scale=k_scale)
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
                                           EXPLICIT=EXPLICIT, k_scale=k_scale)
    if FIXED:
        denom = tl.sum(denom, 1) * (0.0625 if EXPLICIT else 1.0)
        # One reciprocal per row: dividing every output element costs more than
        # several attention pages in the windowed epilogue.
        inverse = 1.0 / tl.maximum(denom, 1.0e-30)
        result = acc * inverse[:, None]
        bad = (denom < 1.0e-20) | ~(denom < 1.0e20)
        if SAMPLED and BM >= 512:
            # A lower-clamped center can likewise erase small probabilities
            # without making the denominator abnormal. Recover those rows.
            bad |= maximum <= -64.0
        # A row sum of magnitudes is non-finite when any element is; an
        # overflowing sum of finite values only requests a harmless replay.
        bad |= ~(tl.sum(tl.abs(acc), 1) < 3.402823466e38)
        retry = tl.sum(((rows < SQ) & bad).to(tl.int32), 0) > 0
        # A tile that will be replayed is not stored: the replay chunks assign
        # its rows to other waves, and stores from different waves to the same
        # addresses are not ordered, so provisional rows could land last.
        if not retry:
            if v_scale is not None:
                result *= v_scale
            _put_out(Out, result, offsets, rows, row_start, q_start, head, SQ, KH, BM, GROUP, EXPLICIT and STAGED)
        return retry
    # The online replay keeps the elementwise division.
    result = acc / tl.maximum(denom[:, None], 1.0e-30)
    if v_scale is not None:
        result *= v_scale
    _put_out(Out, result, offsets, rows, row_start, q_start, head, SQ, KH, BM, GROUP, EXPLICIT and STAGED)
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
    PAD: tl.constexpr,
    SPLIT_MASK: tl.constexpr,
    REVERSE: tl.constexpr,
    STAGED: tl.constexpr,
):
    # Cap replay at 128 rows to avoid spills in the largest specialization. A
    # four-wave chunk needs 128 rows: fewer do not span the explicit layout.
    FACTOR: tl.constexpr = max(1, BM // 128) if tlx.num_warps() == 4 else (2 if BM >= 64 else 1)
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
            # Replay is rare: every page waits for its own copies.
            False,
            PAD,
            SPLIT_MASK,
            REVERSE,
            False,
            False,
            FACTOR,
            chunk,
            STAGED=STAGED,
        )


@triton.jit
def paged_prefill_kernel(
    Q,
    K,
    V,
    Tables,
    Out,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    NPAGES: tl.constexpr,
    KH: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    GROUP: tl.constexpr,
    PIPE: tl.constexpr,
    PAD: tl.constexpr,
    SPLIT_MASK: tl.constexpr,
    REVERSE: tl.constexpr,
    FIXED: tl.constexpr,
    DEEP: tl.constexpr,
    STAGED: tl.constexpr,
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
        # cached-prefix specializations use the sampled reference.
        SAMPLED=SK != SQ,
        STAGED=STAGED,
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
                PAD,
                SPLIT_MASK,
                REVERSE,
                STAGED,
            )


@triton.jit(do_not_specialize=["NPAGES", "TABLE_STRIDE"])
def packed_prefill_kernel(Q, K, V, Tables, Out, CuQ, UsedK, NPAGES, TABLE_STRIDE, KH: tl.constexpr,
                          WINDOW: tl.constexpr, BM: tl.constexpr, SHUFFLED: tl.constexpr, STAGED: tl.constexpr,
                          KScale=None, VScale=None, K_PER_HEAD: tl.constexpr = False, V_PER_HEAD: tl.constexpr = False):
    batch = tl.program_id(2)
    q_start = tl.load(CuQ + batch)
    sq = tl.load(CuQ + batch + 1) - q_start
    linear = tl.program_id(0).to(tl.int64) + tl.num_programs(0).to(tl.int64) * tl.program_id(1)
    block = (tl.num_programs(0) - 1 - linear // KH).to(tl.int32)
    # Issue the KV length read beside the query offsets, not behind them.
    sk = tl.load(UsedK + batch).to(tl.int32)
    if block * (BM // 8) < sq:
        k_scale, v_scale = None, None
        if KScale is not None:
            kv_head = (linear % KH).to(tl.int32)
            k_scale = tl.load(KScale + (kv_head if K_PER_HEAD else 0))
            v_scale = tl.load(VScale + (kv_head if V_PER_HEAD else 0))
        retry = _pass(Q, K, V, Tables, Out, sq, sk, NPAGES, KH, TABLE_STRIDE, WINDOW, BM, 8, True, 8, True, True, True,
                      True, Q_START=q_start, PACKED=True, SHUFFLED=SHUFFLED, STAGED=STAGED, k_scale=k_scale,
                      v_scale=v_scale)
        if retry:
            # A four-wave chunk needs 128 rows to span the explicit layout.
            # Replay is rare: every page waits for its own copies.
            FACTOR: tl.constexpr = max(1, BM // 128) if tlx.num_warps() == 4 else 2
            for chunk in tl.range(FACTOR, loop_unroll_factor=1):
                if block * (BM // 8) + chunk * (BM // (8 * FACTOR)) < sq:
                    _pass(Q, K, V, Tables, Out, sq, sk, NPAGES, KH, TABLE_STRIDE, WINDOW, BM // FACTOR, 8, False, 8,
                          True, True, False, False, FACTOR, chunk, q_start, True, SHUFFLED, STAGED=STAGED,
                          k_scale=k_scale, v_scale=v_scale)


def launch_packed(q, k, v, tables, out, cu_q, used_k, max_q, *, window=0, bm=128, shuffled=False, warps=None, waves=1,
                  staged=False, k_descale=None, v_descale=None):
    kh = q.shape[1] // 8
    warps = (4 if bm >= 256 else 2) if warps is None else warps
    if warps not in (1, 2, 4) or bm < (128 if warps == 4 else 32):
        raise ValueError("Packed WMMA needs at least 32 rows for one or two waves, or 128 rows for four waves")
    return packed_prefill_kernel[(triton.cdiv(max_q * 8, bm), kh,
                                  used_k.numel())](q, k, v, tables, out, cu_q, used_k, k.shape[0], tables.stride(0), kh,
                                                   window, bm, shuffled, staged, k_descale, v_descale,
                                                   k_descale is not None and k_descale.numel() > 1,
                                                   v_descale is not None and v_descale.numel() > 1, num_warps=warps,
                                                   waves_per_eu=waves, reverse_local_assignment=True,
                                                   llvm_fn_attrs="amdgpu-sched-strategy=coexec")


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
    staged=False,
):
    if warps not in (2, 4) or bm < 32 * (warps // 2)**2:
        raise ValueError("The explicit WMMA layouts need 32 rows per two waves or 128 rows per four waves")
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
        staged,
        num_warps=warps,
        waves_per_eu=waves,
        reverse_local_assignment=reverse_local_assignment,
        enable_wmma_queuing=enable_wmma_queuing,
        llvm_fn_attrs=llvm_fn_attrs,
    )
