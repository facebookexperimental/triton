"""BF16 paged causal GQA8 D64 prefill for gfx1250 TLX.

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
        )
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
                            max_context_len, shuffled_kv_cache=False):
    """Packed runtime-length entry for AITER-compatible serving calls."""
    from .gfx1250_wmma import launch_packed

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
    config = _select_config(max_q, max_context_len, sliding_window, batch=used_k.numel(), kv_heads=kh)
    bm = config["bm"] if config.get("fast") else 64
    launch_packed(q, k, v, tables, out, cu_q, used_k, max_q, window=sliding_window, bm=bm, shuffled=shuffled_kv_cache)
    return out


def _select_config(query_length, kv_length, window, *, batch=1, kv_heads=2):
    """Frozen choices from the BF16 prefill sweep; q_len=8 is not tuned."""
    effective_window = 0 if window and kv_length <= window else window
    if query_length > 768 or (query_length >= 512 and kv_length == query_length):
        if query_length <= 4096:
            # Keep enough CTAs for small grids; wider tiles reuse K/V when
            # heads, batches or a cached prefix provide sufficient work.
            groups = batch * kv_heads
            bm = 128 if groups >= 16 or (kv_length > query_length and groups >= 4) else 64
            if groups >= 32 and query_length > 768 and not effective_window:
                bm = 256
        else:
            bm = 128 if effective_window or query_length <= 8192 else 256
        if (batch == 1 and kv_heads == 2 and not effective_window and query_length >= 16384
                and kv_length - query_length >= 32768):
            bm = 512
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
            warps=4 if bm >= 256 else 2,
            reverse_local_assignment=True,
            llvm_fn_attrs="amdgpu-sched-strategy=coexec",
        )
    base = dict(pipe=True, pad=8, reverse=True, fixed=True, split_mask=True, warps=4)
    if query_length < 256:
        return dict(base, bm=32, group=1, warps=2, fixed=False, split_mask=False)
    return dict(base, bm=64, group=1, deep=False)
