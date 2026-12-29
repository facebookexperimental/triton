"""BF16 paged causal GQA8 D64 prefill for gfx1250 TLX (head 128: ``gfx1250_d128``).

Q is contiguous [B,S,8*KVH,64]; K/V are [physical_pages,64,KVH,64]. The
int32 page table is [B,logical_pages] and must contain valid physical IDs.
All sequences in a batch share Q/KV lengths. Window 2048 includes self;
window 0 means global. Cached prefixes use bottom-right causal alignment.
"""

import torch
import triton
import triton.language as tl

from ..._catalog import InvalidInput
from .gfx1250_wmma import _pass


@triton.jit(noinline=True)
def _replay(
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
):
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
        BM,
        GROUP,
        PIPE,
        PAD,
        SPLIT_MASK,
        REVERSE,
        False,
        False,
        SAMPLED=False,
        EXPLICIT=False,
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
        SAMPLED=False,
        EXPLICIT=False,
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
            )


def _launch(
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
    fast=False,
    staged=False,
):
    # TDM requires aligned Q; unaligned contiguous views retain the general path.
    if fast and q.data_ptr() % 16 == 0:
        from .gfx1250_wmma import launch as fast_launch

        return fast_launch(
            q,
            k,
            v,
            tables,
            out,
            sk=sk,
            window=window,
            bm=bm,
            group=group,
            pipe=pipe,
            pad=pad,
            split_mask=split_mask,
            reverse=reverse,
            warps=warps,
            waves=waves,
            fixed=fixed,
            deep=deep,
            reverse_local_assignment=reverse_local_assignment,
            enable_wmma_queuing=enable_wmma_queuing,
            llvm_fn_attrs=llvm_fn_attrs,
            staged=staged,
        )
    if fast:
        # The inferred-layout fallback keeps its original wave shape.
        warps, waves = (4 if bm >= 256 else 2), 1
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
        num_warps=warps,
        waves_per_eu=waves,
        reverse_local_assignment=reverse_local_assignment,
        enable_wmma_queuing=enable_wmma_queuing,
        llvm_fn_attrs=llvm_fn_attrs,
    )


def paged_prefill(q, k, v, tables, *, kv_length=None, window=0):
    """Return BF16 causal attention; default configurations do not autotune.

    This is a uniform-length prefill API. It does not append to the KV cache.
    Callers provide valid page IDs and cache contents, including current tokens.
    """
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v, tables)):
        raise InvalidInput("Expected tensor inputs")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise InvalidInput("Q/K/V must be BF16")
    if (q.ndim != 4 or k.ndim != 4 or q.shape[3] != 64 or k.shape[1] != 64 or k.shape[3] != 64 or k.shape[2] < 1
            or q.shape[2] != 8 * k.shape[2] or v.shape != k.shape):
        raise InvalidInput("Expected Q [B,S,8*KVH,64] and K/V [pages,64,KVH,64] (GQA8)")
    if not all(t.is_contiguous() for t in (q, k, v, tables)):
        raise InvalidInput("Expected contiguous tensors")
    if any(t.device != q.device for t in (k, v, tables)) or not q.is_cuda:
        raise InvalidInput("Inputs must share one GPU")
    if min(q.shape) <= 0 or k.shape[0] <= 0 or tables.ndim != 2:
        raise InvalidInput("Expected nonempty tensors and a rank-2 page table")
    if k.data_ptr() % 16 or v.data_ptr() % 16:
        raise InvalidInput("K/V bases must be 16-byte aligned for TDM")
    sk = q.shape[1] if kv_length is None else kv_length
    if (type(sk) is not int or not q.shape[1] <= sk < 2**31 or type(window) is not int or window not in (0, 2048)
            or tables.shape[0] != q.shape[0] or tables.shape[1] < triton.cdiv(sk, 64)):
        raise InvalidInput("Invalid KV length, window or page table shape")
    if tables.dtype != torch.int32:
        raise InvalidInput("Page table must be int32")
    config = _select_config(q.shape[1], sk, window, batch=q.shape[0], kv_heads=k.shape[2])
    out = torch.empty_like(q)
    _launch(q, k, v, tables, out, sk=sk, window=window, **config)
    return out


def paged_attention_prefill(q, k, v, cu_q, used_k, tables, max_q, *, sm_scale=0.125, sliding_window=0, out,
                            max_context_len, shuffled_kv_cache=False, q_prescaled=False, kv_qparams=False):
    """Packed runtime-length entry for AITER-compatible serving calls."""
    from .gfx1250_wmma import launch_packed

    if q.shape[2] == 128:
        return _paged_attention_prefill_d128(q, k, v, cu_q, used_k, tables, max_q, sm_scale=sm_scale,
                                             sliding_window=sliding_window, out=out, max_context_len=max_context_len,
                                             shuffled_kv_cache=shuffled_kv_cache, q_prescaled=q_prescaled,
                                             kv_qparams=kv_qparams)
    if kv_qparams:
        raise InvalidInput("gfx1250 prefill takes FP8 qparam pages only with head dimension 128")
    if q_prescaled:
        raise InvalidInput("gfx1250 head-64 prefill does not take a prescaled Q")
    if sm_scale != 0.125 or sliding_window not in (0, 2048):
        raise InvalidInput("gfx1250 prefill supports scale 1/sqrt(64) and window 0 or 2048")
    if max_q >= 2**31 or max_context_len >= 2**31:
        raise InvalidInput("gfx1250 prefill lengths must fit int32")
    if not all(t.is_contiguous() for t in (q, k, v, out, cu_q, used_k, tables)):
        raise InvalidInput("gfx1250 prefill expects contiguous tensors")
    if any(t.data_ptr() % 16 for t in (q, k, v, out)):
        raise InvalidInput("gfx1250 prefill expects 16-byte-aligned Q/K/V/output bases")
    if any(torch._C._overlaps(out, t) for t in (q, k, v, cu_q, used_k, tables)):
        raise InvalidInput("gfx1250 prefill output must not overlap any input")
    kh = q.shape[1] // 8
    expected = (k.shape[0], kh, 8, 64, 8) if shuffled_kv_cache else (k.shape[0], 64, kh, 64)
    if k.shape != expected or v.shape != expected or tables.shape[1] < triton.cdiv(max_context_len, 64):
        raise InvalidInput("gfx1250 prefill expects page64 caches and a page table covering max_seqlen_k")
    if max_q == 0 or used_k.numel() == 0:
        return out
    if _use_tuned(max_q, max_context_len, sliding_window):
        from .gfx1250_wmma_tuned import launch_packed as launch_tuned

        launch_tuned(q, k, v, tables, out, cu_q, used_k, max_q, window=sliding_window, max_context_len=max_context_len,
                     shuffled=shuffled_kv_cache)
        return out
    bm, warps, waves, staged = _select_packed(max_q, max_context_len, sliding_window, batch=used_k.numel(), kv_heads=kh)
    launch_packed(q, k, v, tables, out, cu_q, used_k, max_q, window=sliding_window, bm=bm, shuffled=shuffled_kv_cache,
                  warps=warps, waves=waves, staged=staged)
    return out


def _use_tuned(max_q, max_context_len, window):
    """Two packed kernels until they are unified: `gfx1250_wmma_tuned` measured faster on windows and on prompts under
    16K rows, `gfx1250_wmma` (facebookexperimental/triton#5674) by about 2% on longer global prompts."""
    windowed = bool(window) and max_context_len > window
    return windowed or max_q < 16384


def _select_packed(query_length, kv_length, window, *, batch=1, kv_heads=2, uniform=False):
    """Frozen (query rows x heads per CTA, waves, waves per SIMD, staged output) for the packed entry.

    Every wave reads complete K/V pages, so more rows per wave amortize that
    traffic over more work, while fewer rows per wave leave room for a second
    resident wave. Long contexts favor the former; windows and short contexts
    the latter. A tile never exceeds the longest sequence's rows, and no choice
    may leave the device short of CTAs. Staging the output for the data mover
    pays wherever tiles are wide or heads are many. `uniform` batches have
    equal lengths; otherwise query_length is the longest sequence.
    """
    rows = query_length * 8 * batch * kv_heads
    groups = batch * kv_heads
    windowed = bool(window) and kv_length > window
    if rows <= 32768:
        bm = 64
    elif windowed or kv_length < 8192:
        bm = 128
    elif kv_length >= 32768 or (kv_length >= 16384 and groups >= 16):
        bm = 512
    elif kv_length > query_length or kv_length >= 16384:
        # A cached prefix or a long prompt: 64 rows per wave unless the device is oversubscribed.
        bm = 256 if groups < 32 else 512
    else:
        bm = 128
    bm = min(bm, max(64, triton.next_power_of_2(query_length * 8)))
    # 512-row tiles also need the longest sequence alone to fill the device:
    # in a ragged batch with one long and many short sequences, the batch
    # total overstates the parallelism of the tiles that set the run time.
    if bm == 512 and not uniform and query_length * 8 * kv_heads < 256 * 512:
        bm = 256
    # Keep at least one CTA per compute unit.
    while bm > 128 and rows < 256 * bm:
        bm //= 2
    if bm > 128:
        return bm, 4, 1, True
    if bm == 128:
        return 128, 4, 2, windowed or (kv_heads >= 16 and kv_length <= 2048)
    return 64, 2, 2, False


def _check_qparam_pages(q, k, v, tables):
    # FP8 e4m3 views of qparam-tailed rows: K [pages, KH, 8, 64, 16] and V [pages, KH, 4, 128, 16] with the codes
    # contiguous in each (page, KV head) row and 64 int32 qparams right after them.
    kh = q.shape[1] // 8
    fp8 = torch.float8_e4m3fn
    if (k.dtype != fp8 or v.dtype != fp8 or k.shape != (k.shape[0], kh, 8, 64, 16)
            or v.shape != (k.shape[0], kh, 4, 128, 16)):
        raise InvalidInput("gfx1250 FP8 qparam pages expect float8_e4m3fn K [pages, KH, 8, 64, 16] and "
                           "V [pages, KH, 4, 128, 16]")
    for t in (k, v):
        page_s, head_s = t.stride(0), t.stride(1)
        if t.stride()[2:] != ((1024, 16, 1) if t is k else (2048, 16, 1)):
            raise InvalidInput("gfx1250 FP8 qparam pages expect contiguous codes in each (page, KV head) row")
        if t.data_ptr() % 16 or page_s % 16 or head_s % 16 or head_s < 64 * 128 + 256 or page_s < kh * head_s:
            raise InvalidInput("gfx1250 FP8 qparam pages expect 16-byte aligned rows of codes and qparams")
        end = t.storage_offset() + (t.shape[0] - 1) * page_s + (kh - 1) * head_s + 64 * 128 + 256
        if end > t.untyped_storage().nbytes() or end >= 2**63:
            raise InvalidInput("gfx1250 FP8 qparam pages: rows with their qparams exceed the K/V storage")
    if tables.dtype != torch.int32 or tables.ndim != 2:
        raise InvalidInput("gfx1250 prefill expects a 2-D int32 page table")


def _paged_attention_prefill_d128(q, k, v, cu_q, used_k, tables, max_q, *, sm_scale, sliding_window, out,
                                  max_context_len, shuffled_kv_cache, q_prescaled, kv_qparams=False):
    from .gfx1250_d128 import dequant_pages, launch

    if not shuffled_kv_cache:
        raise InvalidInput("gfx1250 head-128 prefill expects AITER's shuffled 5-D cache")
    if max_q >= 2**31 or max_context_len >= 2**31:
        raise InvalidInput("gfx1250 prefill lengths must fit int32")
    if kv_qparams:
        _check_qparam_pages(q, k, v, tables)
        if any(torch._C._overlaps(out, t) for t in (k, v)):
            raise InvalidInput("gfx1250 prefill output must not overlap any input")
        if max_q == 0 or used_k.numel() == 0:
            return out
        if not all(t.is_contiguous() for t in (cu_q, used_k, tables)):
            raise InvalidInput("gfx1250 prefill expects contiguous metadata")
        if tables.shape[1] < triton.cdiv(max_context_len, 64):
            raise InvalidInput("gfx1250 head-128 prefill expects a page table covering max_seqlen_k")
        k, v, tables = dequant_pages(k, v, tables, used_k, cu_q, max_context_len, sliding_window)
        max_context_len = tables.shape[1] * 64
    if not all(t.is_contiguous() for t in (q, k, v, out, cu_q, used_k, tables)):
        raise InvalidInput("gfx1250 prefill expects contiguous tensors")
    if any(t.data_ptr() % 16 for t in (q, k, v, out)):
        raise InvalidInput("gfx1250 prefill expects 16-byte-aligned Q/K/V/output bases")
    if any(torch._C._overlaps(out, t) for t in (q, k, v, cu_q, used_k, tables)):
        raise InvalidInput("gfx1250 prefill output must not overlap any input")
    kh = q.shape[1] // 8
    if (k.shape != (k.shape[0], kh, 16, 64, 8) or v.shape != (k.shape[0], kh, 8, 128, 8)
            or tables.shape[1] < triton.cdiv(max_context_len, 64)):
        raise InvalidInput("gfx1250 head-128 prefill expects page64 caches and a page table covering max_seqlen_k")
    if max_q == 0 or used_k.numel() == 0:
        return out
    if not q_prescaled:
        q = (q.float() * (sm_scale * 1.4426950408889634)).to(torch.bfloat16)
    launch(q, k, v, tables, out, cu_q, used_k, max_q, window=sliding_window, max_context_len=max_context_len)
    return out


def _select_config(query_length, kv_length, window, *, batch=1, kv_heads=2):
    """Frozen choices from the BF16 prefill sweep; q_len=8 is not tuned."""
    effective_window = 0 if window and kv_length <= window else window
    if query_length > 768 or (query_length >= 512 and kv_length == query_length):
        groups = batch * kv_heads
        full = kv_length == query_length
        if (effective_window or query_length >= 16384
                or (full and (kv_heads >= 16 or (query_length <= 2048 and groups >= 8)))):
            # Windows, long prompts and wide short prompts share the packed
            # entry's wave shapes. Elsewhere they lose on unshuffled caches.
            bm, warps, waves, staged = _select_packed(query_length, kv_length, window, batch=batch, kv_heads=kv_heads,
                                                      uniform=True)
        else:
            if query_length <= 4096:
                # Keep enough CTAs for small grids; wider tiles reuse K/V when
                # heads, batches or a cached prefix provide sufficient work.
                bm = 128 if groups >= 16 or (kv_length > query_length and groups >= 4) else 64
                if groups >= 32 and query_length > 768:
                    bm = 256
            else:
                bm = 128 if query_length <= 8192 else 256
            warps, waves, staged = 4 if bm >= 256 else 2, 1, False
        return dict(
            pipe=True,
            pad=8,
            reverse=True,
            fixed=True,
            split_mask=True,
            group=8,
            deep=True,
            fast=True,
            enable_wmma_queuing=False,
            bm=bm,
            warps=warps,
            waves=waves,
            staged=staged,
            reverse_local_assignment=True,
            llvm_fn_attrs="amdgpu-sched-strategy=coexec",
        )
    base = dict(pipe=True, pad=8, reverse=True, fixed=True, split_mask=True, warps=4)
    if query_length < 256:
        return dict(base, bm=32, group=1, warps=2, fixed=False, split_mask=False)
    return dict(base, bm=64, group=1, deep=False)
