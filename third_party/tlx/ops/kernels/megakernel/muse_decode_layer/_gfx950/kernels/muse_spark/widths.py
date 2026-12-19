"""The widths a launch takes, and which form each stage takes at each width.

A launch serves ``rows`` one-token requests, ``rows`` one of ``WIDTHS``: a served step pads to one of them. A verify
step (speculative decoding) serves 1 or 2 requests of ``VERIFY_Q`` consecutive tokens, ``rows`` one of
``VERIFY_WIDTHS``; every form below depends on the rows only. The fixed row regions hold ``MAX_ROWS`` rows, whatever
the launch's width. A mode that depends only on the width and that more than one module must agree on (host and
kernel code, or two stages) is one predicate here, and every user calls it (a ``constexpr_function`` called from host
code returns the plain value). Forms that only one module uses (for example ``moe_tail._early_terms``,
``moe_tail.unpool_halves`` and the placement tables in ``layer._bases``) stay in that module, and so do modes that
depend on more than the width (for example ``layer.served_multi_req``, which also depends on the layer kind).

===============================  =  =  =  =  ==
form                             1  2  4  8  16
===============================  =  =  =  =  ==
:func:`ksplit`                   x  x
:func:`slots_by_readiness`             x  x
:func:`wide`                                 x
:func:`partials_in_rz`              x  x  x  x
:func:`comb_in_cz`                  x  x  x  x
:func:`row_owner_combine`                 x  x
:func:`mirrors_residual`         x  x  x  x
===============================  =  =  =  =  ==
"""

import triton

WIDTHS = (1, 2, 4, 8, 16)
MAX_ROWS = 16
VERIFY_Q = 8
VERIFY_WIDTHS = (8, 16)


@triton.constexpr_function
def ksplit(rows):
    """Whether ex1 splits K, and exr sums the parts, at ``rows`` rows: up to 2 rows (``moe_experts``)."""
    return int(rows) <= 2


@triton.constexpr_function
def slots_by_readiness(rows):
    """Whether ex2's lanes take their slots by readiness at ``rows`` rows: at 4 and 8 rows, where ex1 runs whole-K
    items and the slot table is a ballot (``moe_experts``)."""
    return 2 < int(rows) <= 8


@triton.constexpr_function
def wide(rows):
    """Whether a launch of ``rows`` rows takes the wide forms: past 8 rows (more than 64 picks). The slot table of 128
    picks is built by compares and ex2 gathers a lane's slots in two batches (``moe_experts``), merge runs as two
    stages, and the attention tail, the router, topk, the pool, xq and comb take the ``WIDE`` placement (``layer``)."""
    return int(rows) > 8


@triton.constexpr_function
def partials_in_rz(rows):
    """Whether ex2 hands its route partials to comb as 4-byte zero-sentinel words (``rz``) instead of 8-byte tagged
    pairs (``rr``): past one row."""
    return int(rows) > 1


@triton.constexpr_function
def comb_in_cz(rows):
    """Whether comb2 hands the combined rows to unpool as 4-byte zero-sentinel words (``cz``) instead of 8-byte tagged
    pairs (``cmb``): past one row. The rank that owns a cz copy re-arms it itself in the launch that writes it, before
    any peer can: its xq tasks store the zeros before they raise xqf (every ex1 task polls every xqf flag, ex2 needs
    ex1's h1, and a comb task puts cz only after it polled its rows' rz from every rank's ex2)."""
    return int(rows) > 1


@triton.constexpr_function
def row_owner_combine(rows):
    """Whether each row is combined on its owner rank at ``rows`` rows: at 8 and 16 rows rank ``row // (rows / 8)``
    (the row's owner) combines all 4096 pooled columns of its rows (ex2 puts a row's partials to its owner; comb's
    sums-of-squares exchange is local), instead of each rank combining its owned columns of every row."""
    return int(rows) in (8, 16)


@triton.constexpr_function
def mirrors_residual(rows):
    """Whether a launch of ``rows`` rows mirrors the residual on every rank: up to 8 rows (``attn_tail``). Past 8 rows
    the mirror's formation costs more than the round it saves."""
    return int(rows) <= 8
