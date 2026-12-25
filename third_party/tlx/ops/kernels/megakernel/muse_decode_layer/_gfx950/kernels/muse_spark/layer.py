"""One Muse Spark decode layer of one TP8 rank as one persistent launch.

The kernel runs the stages in plan order (``layer_plan``: the task split and placement), with the ``layer & 1``
peer-region parity, one region layout for sliding and full layers, and the code warm stage first. The launcher
compiles first (``warmup``) and passes the compiled binary's code range to the code warm stage.

A launch serves decode steps (one token a request) or verify steps (``chain`` 8: 1 or 2 requests of 8 tokens). A
verify step's plan (``layer_plan``) differs in its attention stages, in a full layer's gate (one 128-task stage from
qkvg's base, not ``GATE_BASE_FULL``) and, on a sliding layer of 8 rows, in the code warm (56 tasks from CTA 200); the
other stages are those of the same rows.

Layers 1 .. 60 run their MXFP4 experts (``moe_experts``), layers 0 and 61 their BF16 experts (``moe_bf16``); the stages
before and after the experts are shared, with BF16 branches in topk, comb and unpool (no row-owner combine, partials in
``rr``, the rows in ``cmb``). In the model's last layer, the whole-rows launch can also compute the model's final norm
of the BF16-rounded residual (``whole_rows=2``, ``moe_tail.out_stage``).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from .. import code_warm, mailbox, schedule
from .._scheduling import sched_compile_options
from ..plan import Plan, Stage
from . import attention, attn_tail, moe_bf16, moe_experts, moe_pool, moe_route, moe_tail, qkvg, widths
from .dims import HIDDEN, WORLD

SLIDING_SPLITS = 16
FULL_SPLITS = 128
# A full layer's splits a request in a verify launch of two requests (16 rows): its attention tasks fit one round.
FULL_SPLITS_2REQ = 64
WINDOW = attention.WINDOW
GRID = 256

# Each stage's first CTA: BASES for one row, CHAINED_BASES for more.
BASES = {
    "qkvg": 0,
    "gate": 0,
    "head": 158,
    "attn": 162,
    "merge": 240,
    "oproj": 0,
    "tail": 128,
    "router": 136,
    "topk": 152,
    "pool": 192,
    "slt": 152,
    "rearm": 16,
    "xq": 240,
    "ex1": 0,
    "exr": 192,
    "ex2": 0,
    "comb": 64,
    "unpool": 128,
    # one row: out's 16 tasks on comb's CTAs (64 ..), which are idle from comb2 on, not on unpool's (128 ..)
    "out": 64,
    # The BF16 experts (moe_bf16): xb from CTA 240 (160 past 8 rows; also 240 at 8 rows, where xq alone moves to 192),
    # ug and dn over the whole grid.
    "xb": 240,
    "ug": 0,
    "dn": 0,
}
# Past one row the head tasks (the launch's k and v to the KV cache) take the gate CTAs 0 ..: there they run after the
# gate and before oproj, off the attention CTAs, whose merge task would otherwise wait behind them.
# Past one row the comb tasks never take an unpool CTA (CTAs 0 .. 15 at 2 rows, 192 .. at 4 and 8 rows; see _bases), so
# the unpool tasks on CTAs 64 .. (to 191 at 8 rows) follow expert tasks only (ex2's, or ug's and dn's on the BF16
# experts; behind a comb task, an unpool poll would also wait for comb's puts of the combined rows). Up to 8 rows out's
# tasks (128 at 8 rows) take CTAs 192 .. 255, then CTAs 0 .., never an unpool CTA: there an out task would first wait
# (vmcnt) for the unpool task's 8 system-scope puts. At 16 rows its 256 tasks take every CTA.
# At 8 rows xq's 32 tasks take CTAs 192 .. 223 (XQ_BASE_8_ROWS), not 240 .. 15. From 240 they would wrap onto CTAs
# 0 .. 15, which also run the lone ex1 tile and ex2 lanes 0-1, so their late ex2 end would delay comb's rz poll.
# CTAs 192 .. 223 run few ex1 tiles below 46 distinct experts at 8 rows, and their router task (160 ..) ends before
# the pool, which xq waits on. At 2 and 4 rows (16 tasks, no wrap) xq keeps 240.
CHAINED_BASES = {
    **BASES, "head": 0, "tail": 64, "router": 160, "pool": 224, "merge": 128, "exr": 0, "comb": 0, "unpool": 64,
    "rearm": 128, "out": 192
}
XQ_BASE_8_ROWS = 192
# WIDE: past 8 rows the attention tail takes CTAs 64 .. 191 (8 tasks a row),
# so the router and topk move to CTAs 192 .., the pool's two row groups to 208 .., xq (xb) to 160 .. and comb to 192 ...
WIDE = {"router": 192, "topk": 192, "pool": 208, "xq": 160, "xb": 160, "comb": 192}


def _bases(rows: int, *names: str) -> dict[str, int]:
    table = BASES if rows == 1 else CHAINED_BASES
    if rows == 8:
        table = {**table, "xq": XQ_BASE_8_ROWS}
    if widths.slots_by_readiness(rows):
        # Where ex2's lanes take their slots by readiness (4 and 8 rows), comb1 / comb2 take CTAs 192 .. (ex2 lanes
        # 6 .. 7), not 0 .. 63: CTAs 0 .. 63 are the lone ex2 lanes, the last to end ex2, and comb's first vector wait
        # (its gain load) would first drain those CTAs' own rz peer puts (vmcnt counts stores) before its rz poll.
        # The same tasks on other CTAs: exact.
        table = {**table, "comb": 192}
    if widths.wide(rows):
        table = {**table, **WIDE}
    return {name: table[name] for name in names}


# red's re-arm (moe_route.rearm_stage) runs on CTAs that are idle from merge (or oproj) to the experts, up to 8 rows:
# on topk's CTAs it would delay the slot table, which shares topk's first CTA and waits for the re-arm's stores.
# Past 8 rows the WIDE topk leaves the slot table's CTA, and topk re-arms (no idle CTAs).
def _route_bases(rows: int) -> dict[str, int]:
    return _bases(rows, "router", "topk", *(() if widths.wide(rows) else ("rearm", )))


assert int(attention.PART_SPLITS) >= FULL_SPLITS, "attention's part holds every split of a full layer"


def served_multi_req(full: bool, rows: int, chain: int = 1) -> bool:
    """The per-kind mode of a launch of one-token requests (``chain`` 1, ``rows`` > 1): a full
    layer shares its attn tasks out over the rows by their keys (``multi_req``: 128 tasks a KV head in all, where
    the request loop runs 128 a request, 8 rounds at 8 rows); a sliding layer keeps the request loop (16 tasks a
    request fit the grid: attention, K / V and expert ids bit-exact per request with the single-request launch; route
    weights within 3 FP32 ULP, the router reducing 1 row and more rows in different orders)."""
    return full and chain == 1 and rows > 1


def attn_splits(full: bool, rows: int, multi_req: bool, chain: int = 1) -> int:
    """The kernel's ``SPLITS``: attn tasks a KV head and request, or with ``multi_req`` a KV head in all
    (``attention.multi_splits``: 128 on a full layer, ``16 rows`` up to 128 on a sliding one). A full layer's verify
    launch of two requests takes ``FULL_SPLITS_2REQ``."""
    if multi_req:
        return attention.multi_splits(rows, 0 if full else WINDOW)
    if full and chain > 1 and rows // chain == 2:
        return FULL_SPLITS_2REQ
    return FULL_SPLITS if full else SLIDING_SPLITS


KV_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
CODE_TASKS = 64
# The code warm stage runs on CTAs 192 .. 255, which at that time only wait for qkvg's rows (sliding: merge and two
# attn tasks; full: attn), so it does not delay qkvg and the gate on CTAs 0 .. 63.
CODE_BASE = 192
# The full layer's gate runs on CTAs 160 .. 31 (wrapping), off most of the CTAs that run qkvg: an attention task
# waits for its CTA's earlier qkvg and gate tasks.
GATE_BASE_FULL = 160
# A sliding verify launch of one request runs the code warm as 56 tasks on CTAs 200 .. 255 (7 an XCD), off the
# attention CTAs 192 .. 193 (CTA 193 holds KV head 1's last split).
VERIFY_CODE_TASKS = 56
VERIFY_CODE_BASE = 200
# A sliding verify launch takes the step's own tokens as a separate part (attention.own8_stage), 2 tasks a request: at
# 8 rows on CTAs 160 .. 161, idle at entry; at 16 rows on CTAs 226 .. 229, past attn's 64 tasks on CTAs 162 .. 225,
# after their code-warm task (an own8 task waits for qkvg's rows anyway). merge (and merge2) then weigh SPLITS + 1
# parts in OWN8_SLOTS_K slots, so a request's sliding attention is the same alone (8 rows) and with another request
# (16 rows).
OWN8_BASE = {8: 160, 16: 226}
OWN8_SLOTS_K = tl.constexpr(32)
# Past 8 rows, merge's tasks of each half of the rows (8 rows x MERGE_TASKS) on CTAs 128 .. 255.
MERGE_HALF = 128


def aog(full: bool, chain: int, kv_page: int) -> int:
    """Splits an attn task (``attention.AOG_SPLITS``) of a full layer's verify launch on SGLang's FP8 serving cache
    (``kv_page`` 16; a BF16 cache's ring slots are twice the bytes, past the LDS), else 1."""
    if full and chain == 8 and kv_page == 16:
        return int(attention.AOG_SPLITS)
    return 1


def _expert_stages(rows: int) -> tuple[str, ...]:
    """The expert stages: exr between ex1 and ex2 where ex1 splits K (``widths.ksplit``)."""
    return ("slt", "xq", "ex1", "exr", "ex2") if widths.ksplit(rows) else ("slt", "xq", "ex1", "ex2")


def _exr_parts(rows: int) -> int:
    """The exr tasks' parts, where ex1 splits K (``widths.ksplit``): one at one row, else ``EXR_PARTS``."""
    if rows == 1:
        return 1
    return int(moe_experts.EXR_PARTS)


def layer_plan(full: bool, rows: int, bf16_experts: bool, multi_req: bool = False, _tail: bool = True, chain: int = 1,
               kv_page: int = 16) -> Plan:
    """The plan of one layer's launch: ``rows`` rows of requests of ``chain`` tokens (1: a decode step,
    ``widths.VERIFY_Q``: a verify step). ``bf16_experts``: a layer with BF16 experts (``moe_bf16``). ``multi_req``: the
    rows are one-token requests whose attn tasks are shared out over the rows by their keys
    (``attention.stages(..., multi_req=True)``, :func:`attn_splits`). ``kv_page``: a verify launch's cache pages (16:
    SGLang's FP8 serving cache)."""
    if chain == 1 and rows not in widths.WIDTHS:
        raise ValueError(f"{rows} rows: a launch takes one of {widths.WIDTHS} one-token requests")
    if chain != 1 and (chain != widths.VERIFY_Q or rows not in widths.VERIFY_WIDTHS):
        raise ValueError(f"{rows} rows of {chain}-token requests: a verify launch takes {widths.VERIFY_WIDTHS} rows of "
                         f"{widths.VERIFY_Q}-token requests")
    if chain != 1 and (multi_req or kv_page != 16):
        raise ValueError("a verify launch takes whole requests on SGLang's FP8 cache in 16-token pages")
    splits = attn_splits(full, rows, multi_req, chain)
    # One region layout for both kinds of layer: attention's regions sized for the full layer's splits.
    regions = (qkvg.REGIONS + attention.regions(FULL_SPLITS) + attn_tail.regions(rows) + moe_route.regions() +
               moe_pool.regions() + (moe_bf16.regions(rows) if bf16_experts else moe_experts.regions(rows)) +
               moe_tail.regions() + (moe_tail.FINAL_NORM_REGIONS if bf16_experts else ()))
    qg = _bases(rows, "qkvg", "gate")
    if full:
        qg["gate"] = GATE_BASE_FULL
    front = qkvg.stages(qg)
    abases = _bases(rows, "head", "attn", "merge")
    ag = aog(full, chain, kv_page)
    if ag > 1:
        # The attention takes the last CTAs, 128 at both verify widths (2 KV heads x 128 splits a request / 2, or 2
        # requests x 2 x 64 / 2). The gate then runs as one stage on CTAs 0 .. 127, from qkvg's base, off them.
        attn_ctas = rows // chain * int(attention.KV_HEADS) * splits // ag
        abases["attn"] = GRID - attn_ctas
        gate = front[-1]
        assert gate.name == "gate" and attn_ctas == 128 and gate.tasks == 128, (attn_ctas, gate)
        front = front[:-1] + (Stage("gate", gate.tasks, qg["qkvg"], reads=gate.reads, writes=gate.writes), )
    attn = attention.stages(abases, splits, rows, multi_req, chain, ag)
    if widths.wide(rows):
        # At 16 rows merge's 256 tasks would wrap onto CTAs 0 .. 127, so every CTA would hold a merge task and oproj
        # (CTAs 0 .. 127) could only start its 128 KB w_o stream after that CTA's merge. Instead merge runs as two
        # stages of 128 on CTAs 128 .. 255 (rows 0-7, then rows 8-15), and CTAs 0 .. 127 reach oproj from their
        # gate / head tasks: w_o streams while they wait for z, as at 8 rows.
        m = attn[-1]
        assert m.name == "merge" and m.base == MERGE_HALF and m.tasks == 2 * MERGE_HALF, m
        attn = attn[:-1] + (Stage("merge", MERGE_HALF, m.base, reads=m.reads,
                                  writes=m.writes), Stage("merge2", MERGE_HALF, m.base, reads=m.reads, writes=m.writes))
    if not full and chain == 8:
        # The step's own tokens as a separate part, right after attn (before merge, or merge and merge2 at 16 rows).
        ai = [x.name for x in attn].index("attn") + 1
        a_reads = attn[ai - 1].reads
        attn = attn[:ai] + (Stage("own8", rows // chain * int(attention.KV_HEADS), OWN8_BASE[rows], reads=a_reads,
                                  writes=("part", "lse")), ) + attn[ai:]
    verify_1x8 = not full and chain == 8 and rows == 8
    code = Stage("code", VERIFY_CODE_TASKS, VERIFY_CODE_BASE) if verify_1x8 else Stage("code", CODE_TASKS, CODE_BASE)
    stages = ((code, ) + front + attn + moe_route.pre_stages(rows) +
              attn_tail.stages(_bases(rows, "oproj", "tail"), rows) + moe_route.stages(_route_bases(rows), rows) +
              moe_pool.stages(_bases(rows, "pool"), rows) + moe_pool.warm_stages(_bases(rows, "pool"), rows) +
              (moe_bf16.stages(_bases(rows, "slt", "xb", "ug", "dn"), rows) if bf16_experts else moe_experts.stages(
                  _bases(rows, *_expert_stages(rows)), rows, _exr_parts(rows))) +
              moe_tail.stages(_bases(rows, "comb", "unpool", "out"), rows, bf16_experts))
    peers = (attention.PEERS + attn_tail.peers(rows) + moe_route.PEERS + moe_pool.PEERS + moe_experts.PEERS +
             moe_tail.PEERS + (moe_bf16.PEERS if bf16_experts else ()))
    # CTA stages poll mailboxes owned by other CTAs. The 256-CTA grid assumes co-residency on
    # MI350X with one CTA per compute unit. Concurrent kernels can prevent progress by occupying CUs.
    tail = moe_tail.TAIL + (moe_tail.FINAL_NORM_TAIL if bf16_experts else ())
    return Plan(grid=GRID, stages=stages, regions=regions, rows=rows, world=int(WORLD), peers=peers,
                fixed=attention.FIXED + attn_tail.FIXED + moe_experts.FIXED + moe_tail.FIXED +
                (() if _tail else tail),  # _tail_at's plans: the tail regions as fixed ones
                tail=tail if _tail else (), tail_at=_tail_at() if tail and _tail else 0, chain=chain)


@triton.constexpr_function
def _attn_group(plan, splits, multi):
    """Splits an attn task (:func:`aog`), from the plan: its requests' splits over its attn tasks."""
    if multi:
        return 1
    p = plan.plan
    return p.rows // p.chain * int(attention.KV_HEADS) * int(splits) // p.stage("attn").tasks


# The tail regions start at a multiple of TAIL_ALIGN pairs (32 KiB). Any multiple of plan.REGION_ALIGN_PAIRS would
# do; the coarse step keeps the offset, a constant in every kernel, unchanged when another region grows a little.
TAIL_ALIGN = 4096


@functools.cache
def _tail_at() -> int:
    """Pair offset of the tail regions (``Plan.tail``): past the end of every plan :func:`layer_plan` builds
    without them (the regions depend on the rows, the layer kind and the experts only, not on the chain), aligned to
    ``TAIL_ALIGN``."""
    end = 0
    for rows in widths.WIDTHS:
        for bf16_experts in (False, True):
            for full in (False, True):
                p = layer_plan(full, rows, bf16_experts, served_multi_req(full, rows), _tail=False)
                end = max(end, p.fixed_pairs + p.rows * p.row_pairs)
    return -(-end // TAIL_ALIGN) * TAIL_ALIGN


@triton.jit(do_not_specialize=["layer", "code_offset", "code_quads"])
def tlx_muse_spark_layer_gfx950(scratch, step, layer, bases, attn_ops, moe_ops, tap, tap_col, tap_row, code_offset,
                                code_quads, PLAN: tl.constexpr, RANK: tl.constexpr, SPLITS: tl.constexpr,
                                WIN: tl.constexpr, ROPE: tl.constexpr, TAP: tl.constexpr, WHOLE_ROWS: tl.constexpr,
                                BF16_EXPERTS: tl.constexpr, KV_PAGE: tl.constexpr = attention.PAGE,
                                MULTI: tl.constexpr = False):
    """One decode step of one layer on rank ``RANK``: every stage of ``PLAN`` in plan order."""
    (w_qkvg, a_in, seq_len, slot, page_table, table_stride, k_cache, v_cache, cos_sin, w_o, h_in, alpha1, beta1,
     pre_gain) = attn_ops
    if widths.mirrors_residual(schedule.rows(PLAN)):
        # A mirrored residual (up to 8 rows): the residual rows are whole, and alpha1, beta1 and pre_gain hold all 8192
        # columns (packing.py). The readers of the rank's columns (router, tail1) take views at those columns, tail2's
        # formation the whole ones.
        h_w = h_in
        alpha1_w = alpha1
        beta1_w = beta1
        gain_w = pre_gain
        h_in = h_in + RANK * attn_tail.OWNED
        alpha1 = alpha1 + RANK * attn_tail.OWNED
        beta1 = beta1 + RANK * attn_tail.OWNED
        pre_gain = pre_gain + RANK * attn_tail.OWNED
    # A CTA's first qkvg task loads the peers' bases itself, behind its first weight loads (qkvg_stage_entry). Where
    # the gate stage starts on the same CTAs (the same task index and K half: sliding layers, and full layers of verify
    # steps), the gate task follows at once and reuses the qkvg task's x rows in LDS (qkvg_stage_entry's GATE): the
    # same values, weights and GEMV.
    GATE_AFTER_QKV: tl.constexpr = schedule.has_stage(PLAN, "gate") and (schedule.stage_base(PLAN, "gate")
                                                                         == schedule.stage_base(PLAN, "qkvg"))
    if GATE_AFTER_QKV:
        # False, as a tensor: the qkvg branch below sets a tensor (a CTA past the qkvg tasks runs its gate task later).
        gate_done = tl.program_id(0) < 0
    # A full layer's verify attention runs on CTAs 128 .. 255, AG splits a task (attention.aog_stage); CTAs 128 .. 159
    # also hold a qkvg task. A task's first KV copies go out before the q poll and, up to 8 rows, before that qkvg
    # task: there the ring fits beside the qkvg and gate stages' LDS (their x rows: 64 KiB at 8 rows, 128 KiB at 16).
    AG: tl.constexpr = _attn_group(PLAN, SPLITS, MULTI)
    AOG_EARLY: tl.constexpr = AG > 1 and schedule.rows(PLAN) <= 8
    OWN8: tl.constexpr = schedule.has_stage(PLAN, "own8")
    task, active = schedule.stage_task(PLAN, "qkvg")
    if AOG_EARLY:
        # A qkvg CTA that also holds an early attention task (CTAs 128 .. 159) issues that task's KV copies first,
        # then its qkvg task (below).
        a_task, a_active = schedule.stage_task(PLAN, "attn")
        we = active and not a_active
    else:
        we = active
    if we:
        if GATE_AFTER_QKV:
            _, gate_active = schedule.stage_task(PLAN, "gate")  # the CTA's gate task is task: the same base
            deltas, tag = qkvg.qkvg_stage_entry(scratch, step, layer, bases, w_qkvg, a_in, HIDDEN, PLAN, RANK, WORLD,
                                                task, GATE=True, gate_active=gate_active)
            gate_done = gate_active
        else:
            deltas, tag = qkvg.qkvg_stage_entry(scratch, step, layer, bases, w_qkvg, a_in, HIDDEN, PLAN, RANK, WORLD,
                                                task)
    else:
        deltas = mailbox.load_peers(bases, RANK, layer & 1, WORLD).deltas
        tag = mailbox.launch_tag(step, layer)
    peers = mailbox.Peers(deltas, RANK, layer & 1)
    mb = mailbox.Mailbox(scratch, tag, PLAN, peers)
    task, active = schedule.stage_task(PLAN, "code")
    if active:
        code_warm.code_warm_stage(task, schedule.stage_tasks(PLAN, "code"), scratch, code_offset, code_quads)
    (router_w, router_bias, w_pool, w13, w13s, s13_we, s13_se, s13_lin, s13_nb, w2, w2s, s2_we, s2_se, s2_lin, s2_nb,
     pre_exp_gain, pen_gain, w_post, post_gain, alpha2, beta2, in_gain, h_next, a_out) = moe_ops
    if AOG_EARLY:
        k_ring, v_ring = attention.aog_ring(k_cache)
        task, active = schedule.stage_task(PLAN, "attn")
        if active:
            attention.aog_prologue(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring, v_ring,
                                   SPLITS, KV_PAGE)
        q_task, q_active = schedule.stage_task(PLAN, "qkvg")
        if q_active and active:
            qkvg.qkvg_stage(mb, q_task, w_qkvg, a_in, HIDDEN)
    if GATE_AFTER_QKV:
        task, active = schedule.stage_task(PLAN, "gate")
        if active & (gate_done == 0):
            qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN)
    else:
        task, active = schedule.stage_task(PLAN, "gate")
        if active:
            qkvg.gate_stage(mb, task, w_qkvg, a_in, HIDDEN)
    G: tl.constexpr = schedule.grid(PLAN)
    if AG > 1:
        tl.static_assert(WIN == 0, "aog_stage serves full layers only")
        if not AOG_EARLY:
            k_ring, v_ring = attention.aog_ring(k_cache)
            task, active = schedule.stage_task(PLAN, "attn")
            if active:
                attention.aog_prologue(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring, v_ring,
                                       SPLITS, KV_PAGE)
        task, active = schedule.stage_task(PLAN, "attn")
        if active:
            attention.aog_stage(mb, task, seq_len, page_table, table_stride, k_cache, v_cache, k_ring, v_ring, SPLITS,
                                KV_PAGE)
    else:
        attn_task, attn_rounds = schedule.stage_rounds(PLAN, "attn")
        for i in range(attn_rounds):
            attention.attn_stage(mb, attn_task + i * G, seq_len, page_table, table_stride, k_cache, v_cache, cos_sin,
                                 ROPE, SPLITS, WIN, KV_PAGE, MULTI, OWN8)
    if OWN8:
        task, active = schedule.stage_task(PLAN, "own8")
        if active:
            attention.own8_stage(mb, task, seq_len, cos_sin, k_cache, ROPE, KV_PAGE, SPLITS)
    # The head tasks (the launch's k and v to the KV cache) run after the CTA's attention tasks: nothing in the launch
    # reads them (attention takes cached keys before the launch's first position, and the launch's own k and v from
    # the projection), and on a CTA that also holds an attention task a head task would hold it back until qkvg ends.
    task, active = schedule.stage_task(PLAN, "head")
    if active:
        attention.head_stage(mb, task, seq_len, slot, k_cache, v_cache, cos_sin, ROPE, KV_PAGE)
    task, active = schedule.stage_task(PLAN, "merge")
    if active:
        if OWN8:
            attention.merge_stage(mb, task, OWN8_SLOTS_K, seq_len, WIN, MULTI, SPLITS + 1)
        else:
            attention.merge_stage(mb, task, SPLITS, seq_len, WIN, MULTI)
    if schedule.has_stage(PLAN, "merge2"):
        task, active = schedule.stage_task(PLAN, "merge2")
        if active:
            merged = schedule.stage_tasks(PLAN, "merge")  # merge2's tasks follow merge's
            if OWN8:
                attention.merge_stage(mb, merged + task, OWN8_SLOTS_K, seq_len, WIN, MULTI, SPLITS + 1)
            else:
                attention.merge_stage(mb, merged + task, SPLITS, seq_len, WIN, MULTI)
    if schedule.has_stage(PLAN, "routerpre"):
        # The wrapped router tasks' weights and lg2 term, while these CTAs wait for z (oproj's input).
        task, active = schedule.stage_task(PLAN, "routerpre")
        if active:
            moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK, moe_route.ROUTER_PRE)
    task, active = schedule.stage_task(PLAN, "oproj")
    if active:
        attn_tail.oproj_stage(mb, task, w_o, RANK)
    task, active = schedule.stage_task(PLAN, "tail1")
    if active:
        if widths.mirrors_residual(schedule.rows(PLAN)):
            ah_lo, ah_hi = attn_tail.tail_stages(mb, task, h_in, alpha1, beta1, pre_gain, alpha2, RANK, h_w, alpha1_w,
                                                 beta1_w, gain_w)
        else:
            ah_lo, ah_hi = attn_tail.tail_stages(mb, task, h_in, alpha1, beta1, pre_gain, alpha2, RANK)
        # Out's alpha2 h' words go into every rank's ffz now, with no wait (the CTA's next wait is ex1's slot table),
        # not in unpool's boundary put.
        moe_tail.ah_put(mb, task, ah_lo, ah_hi, RANK)
    if schedule.has_stage(PLAN, "pw"):
        # Past 8 rows: the pool's weight blocks into the MALL / L2 from CTAs idle from here to ex1.
        task, active = schedule.stage_task(PLAN, "pw")
        if active:
            # never = layer < 0: false, but not known at compile time, so the loads stay (warm_stage).
            moe_pool.warm_stage(task, w_pool, scratch, layer < 0)
    task, active = schedule.stage_task(PLAN, "router")
    if active:
        moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK)
    if schedule.has_stage(PLAN, "routerpost"):
        task, active = schedule.stage_task(PLAN, "routerpost")
        if active:
            moe_route.router_stage(mb, task, router_w, pre_gain, h_in, alpha1, beta1, RANK, moe_route.ROUTER_POST)
    task, active = schedule.stage_task(PLAN, "topk")
    if active:
        moe_route.topk_stage(mb, task, router_bias, BF16_EXPERTS)
    task, active = schedule.stage_task(PLAN, "pool")
    if active:
        moe_pool.pool_stage(mb, task, w_pool, RANK)
    if schedule.has_stage(PLAN, "slt"):
        task, active = schedule.stage_task(PLAN, "slt")
        if active:
            moe_experts.slot_table_stage(mb)
    if BF16_EXPERTS:
        task, active = schedule.stage_task(PLAN, "xb")
        if active:
            moe_bf16.xb_stage(mb, task, pre_exp_gain)
    else:
        task, active = schedule.stage_task(PLAN, "xq")
        if active:
            moe_experts.xq_stage(mb, task, pre_exp_gain)
    # red's re-arm, on CTAs that run none of the stages since topk.
    if schedule.has_stage(PLAN, "rearm"):
        task, active = schedule.stage_task(PLAN, "rearm")
        if active:
            moe_route.rearm_stage(mb, task)
    if BF16_EXPERTS:
        # w13 and w2 are this rank's column slices of every BF16 expert (moe_bf16); no scales.
        task, active = schedule.stage_task(PLAN, "ug")
        if active:
            moe_bf16.ug_stage(mb, task, w13, RANK)
        task, active = schedule.stage_task(PLAN, "dn")
        if active:
            moe_bf16.dn_stage(mb, task, w2, RANK)
    else:
        task1, active1 = schedule.stage_task(PLAN, "ex1")
        task2, active2 = schedule.stage_task(PLAN, "ex2")
        task2 = tl.where(active2, task2, 0)
        if widths.ksplit(schedule.rows(PLAN)):
            # Where ex1 splits K (up to 2 rows) a CTA's ex1 and ex2 tasks run in parts: ex1's routes and weights (the
            # first slots' experts come from route alone, so their weights go out before the slot-table wait), the A
            # operand, ex1's K-quarter products, the K sums (exr), then ex2's weights ahead of ex2's gather.
            task1 = tl.where(active1, task1, 0)
            e1, e2 = moe_experts.ex1k_first_experts(mb, task1, task2)
            loads1 = moe_experts.ex1k_issue(task1, active1, e1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
            union = moe_experts.union_of(moe_experts.ex1_poll_slt(mb))
            a1 = moe_experts.ex1k_xq(mb, task1)
            if active1:
                moe_experts.ex1k_finish(mb, task1, a1, loads1, e1, union, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
            task, active = schedule.stage_task(PLAN, "exr")
            if active:
                moe_experts.exr_stage(mb, task, union, False, "exr")
        else:
            # A CTA's ex1 and ex2 tasks run in parts: the slot table, the A operand, ex1's items (products over the
            # whole K, SiLU and the quant into h1), then ex2's weights ahead of ex2's gather. The ex2 lane's first
            # expert comes from route alone, so its weights go out before the gather.
            if widths.slots_by_readiness(schedule.rows(PLAN)):
                # The lane's first slot is by readiness: its expert from the union (built here, before ex1).
                union = moe_experts.ex1_union(mb)
                e2 = moe_experts.ex2_first_ready_expert(union, task2)
                lone_prep = moe_experts.ex2_lone_prep(mb, union, task2)  # the lone lanes' picks and h1 offsets
            else:
                e2 = moe_experts.ex2_first_expert(mb, task2)
                union = moe_experts.ex1_union(mb)
            first1 = moe_experts.ex1_first(task1, union, w13, w13s, s13_we, s13_se, s13_lin, s13_nb,
                                           widths.wide(schedule.rows(PLAN)))
            if widths.wide(schedule.rows(PLAN)):
                union = moe_experts.ex1_pack_union(union)  # the packed slot table, once, to LDS (ex1's and ex2's picks)
            a1 = moe_experts.ex1_xq(mb)
            if active1:
                moe_experts.ex1_stage(mb, task1, a1, union, first1, w13, w13s, s13_we, s13_se, s13_lin, s13_nb)
            if widths.wide(schedule.rows(PLAN)):
                union = moe_experts.ex2_packed_union(union)  # ex2's register copy of the table, then a barrier
        loads2 = moe_experts.ex2_issue(mb, task2, active2, e2, w2, w2s, s2_we, s2_se, s2_lin, s2_nb)
        if active2:
            if widths.slots_by_readiness(schedule.rows(PLAN)):
                moe_experts.ex2_finish(mb, task2, loads2, e2, union, w2, w2s, s2_we, s2_se, s2_lin, s2_nb, RANK,
                                       lone_prep)
            else:
                moe_experts.ex2_finish(mb, task2, loads2, e2, union, w2, w2s, s2_we, s2_se, s2_lin, s2_nb, RANK)
    task, active = schedule.stage_task(PLAN, "comb1")
    if active:
        moe_tail.comb_stages(mb, task, pen_gain, RANK, BF16_EXPERTS)
    task, active = schedule.stage_task(PLAN, "unpool")
    if active:
        moe_tail.unpool_stages(mb, task, w_post, post_gain, alpha2, beta2, RANK, BF16_EXPERTS)
    task, active = schedule.stage_task(PLAN, "out")
    if active:
        moe_tail.out_stage(mb, task, post_gain, beta2, in_gain, a_out, h_next, tap, tap_col, tap_row, RANK, TAP,
                           WHOLE_ROWS)


def launch_layer(scratch, step, layer, bases, attn_ops, moe_ops, tap, tap_slot, rank: int, full: bool, rows: int,
                 whole_rows: int, bf16_experts: bool, compile_only: bool, multi_req: bool | None = None,
                 kv_page: int = 64, window: int = WINDOW, chain: int = 1):
    """Compile layer ``layer``'s launch (``warmup``), then, unless ``compile_only``, launch it with the binary's code
    range.

    ``whole_rows``: 0: the residual's owned columns out; 1: whole rows; 2: whole rows, and the next attention input is
    the model's final norm of the BF16-rounded residual (the last layer, with BF16 experts: ``moe_tail.out_stage``).
    ``multi_req``: ``rows`` one-token requests (see :func:`layer_plan`; ``None``: the per-kind mode,
    :func:`served_multi_req`). ``kv_page``: tokens a KV page, 64 (BF16 cache) or 16 (SGLang's FP8 e4m3 serving
    cache). ``window``: a sliding layer's attended keys, its own included (SGLang's ``sliding_window - 1``, 2047).
    ``chain``: tokens a request (1: decode, 8: verify, see :func:`layer_plan`)."""
    if multi_req is None:
        multi_req = served_multi_req(full, rows, chain)
    if int(whole_rows) not in (0, 1, 2) or (int(whole_rows) == 2 and not bf16_experts):
        raise ValueError(f"whole_rows {whole_rows}: 0, 1, or 2 (the final norm) on a layer with BF16 experts")
    # A mirrored residual (widths.mirrors_residual): every launch writes whole residual rows, and the next launch's
    # tail2 forms u from them.
    whole_rows = int(whole_rows) or int(widths.mirrors_residual(rows))
    if kv_page not in (64, 16) or (kv_page == 16 and attn_ops[6].dtype != torch.float8_e4m3fn):
        raise ValueError("kv_page: 64, or 16 with an FP8 e4m3 cache")
    plan = layer_plan(full, rows, bf16_experts, multi_req, chain=chain, kv_page=kv_page)
    if tap is None:
        tap_args = (attn_ops[0], 0, 0)
    else:
        tap_args = (tap, tap_slot * tap.shape[2], tap.stride(0))

    def kernel_args(code):
        return (scratch, step, layer, bases, attn_ops, moe_ops, *tap_args, *code, plan.key, rank,
                attn_splits(full, rows, multi_req, chain), 0 if full else window, not full, tap
                is not None, whole_rows, bf16_experts, kv_page, multi_req)

    kernel = tlx_muse_spark_layer_gfx950.warmup(*kernel_args((0, 0)), num_warps=8, grid=(plan.grid, ),
                                                **sched_compile_options())
    if compile_only:
        return kernel
    tlx_muse_spark_layer_gfx950[(plan.grid, )](*kernel_args(code_warm.text_range(kernel)), num_warps=8,
                                               **sched_compile_options())
    return kernel
