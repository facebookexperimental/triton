"""Lowering for targets whose MMA accumulates in registers (sm_90: wgmma, no TMEM).

The accumulator's space is the one difference from the TMEM lowering that changes a kernel's structure. A TMEM
accumulator is a channel between an MMA role and an epilogue role; a register accumulator (``Space.REG``) has
no other reader, so the epilogue is inlined in the MMA role. One wgmma covers 64 rows, so a tile's m axis is
``block_m / 64`` pieces that share the B tile, each run by a replica of that role. Rings, regions, partials
and the tile emitter are the ones the TMEM lowering uses.

A kernel covers a *group*: one contraction, or several that share an operand. Members are interleaved in the
tile order, so neighboring programs read the shared operand's tile from HBM once and from L2 after that.
"""

from __future__ import annotations

import contextlib
import dataclasses

import torch

from ...hw.resources import DeviceLimits
from .compose import _DT, Operand, Role, derive_links
from .lower import (_TL, GemmConfig, Launch, TileContext, _check_row_epilogue, _finish, _map_closure, _ptr_params,
                    _reduction_levels, nearest_contracts, num_sms, region, region_sinks)
from .partition import Partial, Partition
from .schedule import Channel, PlainKernel, Task, Writer
from .semantic import Contract, Map, Program, Reduce
from .storage import Buffer, Space
from .tiling import AxisRoles, axis_roles

# Rows of one wgmma warp group.
GROUP_ROWS = 64
# Values one operand map combines: each leaf takes its own tile in every ring slot.
MAX_LEAVES = 2
# 32-bit registers of one SM, the least a TMA role gets, and the most the MMA + epilogue role takes.
SM_REGS, MIN_TMA_REGS, MAX_MMA_REGS = 65536, 40, 232


def role_regs(groups: int, programs_per_sm: int, prefetch: bool, block_n: int) -> tuple[int, int] | None:
    """Register caps of (MMA + epilogue role, TMA roles), or None where the accumulator does not fit.

    The register file is shared by whole warp groups, and ptxas rejects a wgmma whose operands exceed the launch's
    average cap (the roles trade registers around it), so the average must hold the accumulator tile too."""
    tma = 1 + prefetch
    average = min(256, SM_REGS // programs_per_sm // ((groups + tma) * 128) // 8 * 8)
    if average < GROUP_ROWS * block_n // 128 + 26:
        return None
    total = average * (groups + tma)
    mma = min(MAX_MMA_REGS, (total - tma * MIN_TMA_REGS) // groups // 8 * 8)
    return mma, min(256, (total - groups * mma) // tma // 8 * 8)


def on_registers(limits: DeviceLimits) -> bool:
    """Whether MMAs accumulate in registers: the target has no tensor memory."""
    return limits.tmem_columns is None


@dataclasses.dataclass(frozen=True)
class OperandSum:
    """``op`` = a sum a GEMM kernel adds up beside its product: over the reduction axis of the A operand (a bias
    gradient ``sum(dY, 0)`` beside the weight gradient ``dY^T @ X``: the MMA role has the tile in SMEM), or over m
    of an epilogue value (``column_sums``)."""

    op: Reduce
    # Maps of the sum alone (its rounding to bf16, ...), run on the combined value.
    post: tuple[Map, ...]
    # Maps that only the sum needs, on the way from the epilogue's values to its argument.
    pre: tuple[Map, ...] = ()

    @property
    def outs(self) -> set[str]:
        return {self.op.out} | {p.out for p in self.post}

    @property
    def covered(self) -> set[str]:
        return self.outs | {p.out for p in self.pre}


def operand_sum(prog: Program, c: Contract) -> OperandSum | None:
    """The sum of ``c``'s A operand that its kernel can take over."""
    for op in prog.ops:
        if not isinstance(op, Reduce) or op.fn != "sum" or op.axes != c.reduce_axes:
            continue
        up = prog.producer(op.x)
        src = up.args[0] if isinstance(up, Map) and up.fn == "cast" and up.dtype == torch.float32 else op.x
        if src != c.lhs or prog.values[op.out].dtype != torch.float32:
            continue
        pre = (up, ) if src != op.x and prog.users(op.x) == [op] and op.x not in prog.outputs else ()
        return OperandSum(op, tuple(_after(prog, op.out)), pre)
    return None


@dataclasses.dataclass(frozen=True)
class OperandMap:
    """The A operand as maps of [m, k] values in HBM (its upcast source, GELU of a saved hidden, the gated product of
    two, ...): the MMA role applies them to the SMEM tiles before its wgmma, so the operand itself is never written
    to HBM. The result overwrites the first leaf's tile if the sizes match."""

    leaves: tuple[str, ...]
    ops: tuple[Map, ...]


def operand_map(prog: Program, c: Contract) -> OperandMap | None:
    """Maps from the nearest values that are in HBM anyway (inputs and public outputs) to ``c``'s A operand."""
    if prog.producer(c.lhs) is None:
        return None
    need, leaves = {c.lhs}, set()
    ops: list[Map] = []
    for op in reversed(prog.ops):
        if op.out not in need:
            continue
        if op.out != c.lhs and op.out in prog.outputs:
            leaves.add(op.out)
            continue
        if not isinstance(op, Map):
            return None
        ops.append(op)
        need.update(op.inputs)
    leaves |= {v for v in need if prog.producer(v) is None}
    lhs = prog.values[c.lhs]
    vals = [prog.values[v] for v in leaves]
    if not 1 <= len(leaves) <= MAX_LEAVES or len(lhs.axes) != 2 or any(
            v.axes != vals[0].axes or set(v.axes) != set(lhs.axes) or v.dtype.itemsize not in (2, 4) for v in vals):
        return None
    order = sorted(leaves, key=lambda v: (prog.values[v].dtype.itemsize != lhs.dtype.itemsize, v))
    return OperandMap(tuple(order), tuple(reversed(ops)))


def column_sums(prog: Program, c: Contract) -> list[OperandSum]:
    """Sums over m of values ``c``'s row epilogue computes (``dgamma = sum(g * xhat, 0)``)."""
    m, near = axis_roles(prog, c).m, nearest_contracts(prog)
    tile = {op.out for op in region(prog, c.out, True, riders=True)} | {c.out}
    out = []
    for op in prog.ops:
        if isinstance(op, Reduce) and op.fn == "sum" and op.axes == (m, ) and near[op.out] == {c.out} and \
                prog.values[op.out].dtype == torch.float32 and _computable(prog, op.x, tile):
            need = {op.x} - tile
            for q in reversed(prog.ops):
                if q.out in need:
                    need.update(i for i in q.inputs if i not in tile and isinstance(prog.producer(i), Map))
            pre = tuple(q for q in prog.ops if q.out in need and q.out not in prog.remat)
            out.append(OperandSum(op, tuple(_after(prog, op.out)), pre))
    return out


def _after(prog: Program, v: str) -> list[Map]:
    """The maps of ``v`` alone."""
    have, post = {v}, []
    for q in prog.ops:
        if isinstance(q, Map) and q.inputs and set(q.inputs) <= have:
            post.append(q)
            have.add(q.out)
    return post


def _computable(prog: Program, v: str, tile: set[str]) -> bool:
    """Whether a tile that holds ``tile`` can compute ``v``: maps of it, of HBM values and of recomputed maps."""
    op = prog.producer(v)
    return v in tile or op is None or v in prog.remat or isinstance(op, Map) and all(
        _computable(prog, i, tile) for i in op.inputs)


def oriented(c: Contract, swap: bool) -> Contract:
    """``A @ B`` or, swapped, ``B^T @ A^T``: the same sum with m and n exchanged."""
    if not swap:
        return c
    return dataclasses.replace(c, lhs=c.rhs, rhs=c.lhs, terms=tuple((b, a, k) for a, b, k in c.terms))


@dataclasses.dataclass(frozen=True)
class Member:
    contract: Contract
    roles: AxisRoles
    a: Operand
    b: Operand
    # How the A operand follows from the value ``a`` loads; None: it is that value.
    map: OperandMap | None = None
    # The further products of the accumulator: (A, B, k extent) each, on the same tile geometry.
    terms: tuple[tuple[Operand, Operand, int], ...] = ()
    # The operand map's leaves after the first.
    leaves: tuple[Operand, ...] = ()


def members(prog: Program, group: list[Contract], cfg: GemmConfig) -> list[Member]:
    """The group's contractions on one tile geometry: equal extents, tile layouts and dtypes, a shared operand."""
    out: list[Member] = []
    descs: dict[tuple[str, str], str] = {}
    for c in (oriented(c, cfg.swap) for c in group):
        r = axis_roles(prog, c)
        if r.batch or c.scales:
            raise NotImplementedError("register accumulators: batched and scaled contractions are not supported")
        block = {r.m: GROUP_ROWS, r.n: cfg.block_n, r.k: cfg.block_k}
        ops = []
        amap = operand_map(prog, c) if cfg.map_a else None
        if cfg.map_a and amap is None:
            raise NotImplementedError(f"operand {c.lhs} is not a map of [m, k] values in HBM")
        for x, v, rows, cols in (("a", amap.leaves[0] if amap else c.lhs, r.m, r.k), ("b", c.rhs, r.k, r.n)):
            desc = descs.setdefault((x, v), f"{x}{sum(k[0] == x for k in descs)}_desc")
            ops.append(Operand.make(prog, v, rows, cols, block, desc, f"{x}_smem"))
        if ops[1].dtype not in ("bf16", "fp16") or not amap and ops[0].dtype != ops[1].dtype:
            raise NotImplementedError("wgmma operands are 16-bit")
        leaves = tuple(
            Operand.make(prog, v, r.m, r.k, block, descs.setdefault((
                "a", v), f"a{sum(k[0] == 'a' for k in descs)}_desc"), f"a_smem{i}")
            for i, v in enumerate(amap.leaves[1:] if amap else (), 1))
        if any((x.blocks, x.trans) != (ops[0].blocks, ops[0].trans) for x in leaves):
            raise NotImplementedError("the leaves of an operand map need one layout")
        terms = []
        for i, (lhs, rhs, kk) in enumerate(c.terms):
            pair = [
                Operand.make(prog, v, rows, cols, {**block, kk: cfg.block_k}, f"{x}_t{i}_desc", f"{x}_smem")
                for x, v, rows, cols in (("a", lhs, r.m, kk), ("b", rhs, kk, r.n))
            ]
            if any((x.blocks, x.trans, x.dtype) != (y.blocks, y.trans, y.dtype) for x, y in zip(pair, ops)):
                raise NotImplementedError("the products of one accumulator need one operand layout")
            terms.append((*pair, prog.axes[kk]))
        if terms and (amap or len(group) > 1 or cfg.split_k > 1):
            raise NotImplementedError("a sum of products runs alone, unsplit, on operands in HBM")
        out.append(Member(c, r, *ops, amap, tuple(terms), leaves))
    first = out[0]
    for m in out[1:]:
        same = [prog.axes[x] == prog.axes[y] for x, y in zip(_mnk(m.roles), _mnk(first.roles))]
        if not all(same) or any(
            (x.blocks, x.trans, x.dtype) != (y.blocks, y.trans, y.dtype) for x, y in ((m.a, first.a), (m.b, first.b))):
            raise NotImplementedError("contractions of one kernel need one shape and one operand layout")
    if len(out) > 1 and len({(m.a.value, m.contract.lhs) for m in out}) > 1 and len({m.b.value for m in out}) > 1:
        raise NotImplementedError("contractions of one kernel share an operand")
    return out


def plain_product(mbs: list[Member], cfg: GemmConfig) -> bool:
    """One product of two HBM operands, whole along k: what tlx.ops' producer and MMA roles compute."""
    return len(mbs) == 1 and not mbs[0].terms and mbs[0].map is None and cfg.split_k == 1


def _mnk(r: AxisRoles) -> tuple[str, str, str]:
    return r.m, r.n, r.k


def _tile_value(prog: Program, v: str, r: AxisRoles) -> bool:
    """A full [m, n] value in row-major order: a TMA box can load or store its tiles."""
    val = prog.values[v]
    dims = prog.tensor_dims.get(v, tuple(range(len(val.axes))))
    return val.axes == (r.m, r.n) and dims == (0, 1) and val.dtype.itemsize in (2, 4)


def _per_member(w: Writer, count: int):
    """``if sib == i:`` around member ``i``'s code when the kernel has several."""
    return (lambda i: w.block(f"if sib == {i}:")) if count > 1 else (lambda i: contextlib.nullcontext())


@dataclasses.dataclass
class _Epilogue:
    """What the group's epilogues add to the kernel."""

    smem: list[Buffer]
    descs: dict[str, tuple[str, list[int]]]
    hbm: set[str]
    # Values stored through pointers.
    ptr_stored: list[str]


def _emit_epilogue(w: Writer, prog: Program, mb: Member, cfg: GemmConfig, stored: list[str], ep: _Epilogue,
                   prefetch: Channel | None, fetched: list[str], ragged: bool, col_sums: list[OperandSum] = ()) -> None:
    """Register accumulator -> column slices -> the Program's region -> stores.

    Tile outputs go out through two alternating SMEM slots per output and consumer (``epilogue_store="ring"``)
    or through pointers. With ``row_epilogue`` the tile covers the n axis: each reduction level sweeps the
    slices once, and the last sweep computes and stores. The sweeps start from the last fp32 value every use of the
    accumulator goes through (``g = residual + acc``): it replaces the accumulator, so what it adds is read once.
    ``col_sums``: sums over m, added up slice by slice across the program's tiles.
    """
    c, r, groups = mb.contract.out, mb.roles, cfg.block_m // GROUP_ROWS
    slices, sw = cfg.epi_slices, cfg.block_n // cfg.epi_slices
    ops = region(prog, c, cfg.row_epilogue, riders=True)
    sinks = [v for v in region_sinks(prog, c, ops) if v in stored]
    reduces = [op for op in ops if isinstance(op, Reduce)]
    col_ops = [x.op for x in col_sums]
    if col_ops:
        # What only the column sums use lies past the region's cut.
        have = {op.out for op in ops} | {p.out for x in col_sums for p in x.pre}
        for op in reversed(prog.ops):
            if op.out in have:
                have.update(i for i in op.inputs if i in prog.remat)
        ops = [op for op in prog.ops if op.out in have]
    row_sinks = [v for v in sinks if r.n not in prog.values[v].axes]
    sinks = [v for v in sinks if v not in row_sinks]
    tma = [v for v in sinks if cfg.epilogue_store == "ring" and _tile_value(prog, v, r)]
    ep.ptr_stored += [v for v in stored if v in sinks + row_sinks and v not in tma]
    slot_of = {}
    for v in tma:
        dt = _DT[prog.values[v].dtype]
        # Members use the staging slots in turn: the i-th output of a dtype takes the same buffer.
        slot_of[v] = f"stage_{dt}_{sum(_DT[prog.values[x].dtype] == dt for x in slot_of)}"
        buf = Buffer(slot_of[v], (GROUP_ROWS, sw), dt, Space.SMEM, 2 * groups)
        if buf not in ep.smem:
            ep.smem.append(buf)
        ep.descs[f"{v}_desc"] = (v, [GROUP_ROWS, sw])
    if reduces and prefetch is not None:
        raise NotImplementedError("a reducing epilogue sweeps its slices more than once; prefetched inputs are not")

    def ctx_with(env: dict[str, str]) -> TileContext:
        t = TileContext(prog, r, w, env, ep.hbm)
        t.row_mask = "rmask" if ragged else None
        return t

    split = {1: "(acc, )", 2: f"_split_acc2(acc, {GROUP_ROWS}, BN)", 4: f"_split_acc(acc, {GROUP_ROWS}, BN)"}
    w(f"acc_slices = {split[slices]}")
    rows_env: dict[str, str] = {}
    level, after = _reduction_levels(ops)

    base = c

    def sweep():
        return w.block(f"for s in tl.static_range({slices}):")

    def slice_env() -> dict[str, str]:
        w("acc_s = acc_slices[s]")
        w(f"cols = col0 + s * {sw} + tl.arange(0, {sw})")
        return {base: "acc_s", **rows_env}

    if reduces:
        base = _funnel(prog, r, c, ops, {op.x for op in [*reduces, *col_ops]} | set(sinks))
    if base != c:
        for s in range(slices):
            w(f"acc_s = acc_slices[{s}]")
            w(f"cols = col0 + {s * sw} + tl.arange(0, {sw})")
            ctx = ctx_with({c: "acc_s"})
            ctx.emit(_map_closure(ops, [base], set()))
            w(f"base_{s} = {ctx.env[base]}")
        w(f"acc_slices = ({', '.join(f'base_{s}' for s in range(slices))}, )")
        ops = [op for op in ops if op.out != base]
    for lv in range(max(level.values(), default=-1) + 1):
        now = [op for op in reduces if level[op.out] == lv]
        for op in now:
            w(f"red_{op.out} = tl.zeros([{GROUP_ROWS}, 1], tl.float32)")
        with sweep():
            ctx = ctx_with(slice_env())
            ctx.emit(_map_closure(ops, [op.x for op in now], {*rows_env, base}))
            for op in now:
                w(f"red_{op.out} += tl.sum(({ctx.ref(op.x)}).to(tl.float32), axis=1)[:, None]")
        # Keeps the next sweep's loads from being merged with this one's and held in registers in between.
        w('tlx.fence("async_shared")')
        for op in now:
            mean = f" / {prog.axes[r.n]}.0" if op.fn == "mean" else ""
            w(f"t_{op.out} = (red_{op.out}{mean}).to({_TL[prog.values[op.out].dtype]})")
            rows_env[op.out] = f"t_{op.out}"
        ctx_with(rows_env).emit([
            op for op in ops if isinstance(op, Map) and op.out not in rows_env and r.n not in prog.values[op.out].axes
            and after[op.out] <= lv + 1
        ])
    for v in row_sinks:
        ctx_with(rows_env).store(v)

    def last(s: str) -> None:
        w(f"acc_s = acc_slices[{s}]")
        w(f"cols = col0 + {s} * {sw} + tl.arange(0, {sw})")
        ctx = ctx_with({base: "acc_s", **rows_env})
        if prefetch is not None:
            slot = prefetch.wait(w, f"it * {slices} + {s}")
            for v in fetched:
                w(f"in_{v} = tlx.local_load({v}_es[{slot} * {groups} + cid])")
                ctx.env[v] = f"in_{v}"
        ctx.emit(_map_closure(ops, sinks + [op.x for op in col_ops], {*rows_env, base}))
        for op in col_ops:
            x = f"({ctx.ref(op.x)}).to(tl.float32)"
            w(f"col_{op.out}_{s} += tl.sum({f'tl.where(rmask[:, None], {x}, 0.0)' if ragged else x}, axis=0)")
        if prefetch is not None:
            prefetch.release(w, slot)
        for i, v in enumerate(tma):
            if i == 0:
                w(f"cs = cid * 2 + (it * {slices} + {s}) % 2")
            # Each slot is rewritten every second slice: with T outputs, 2 * T stores later.
            w(f"tlx.async_descriptor_store_wait({2 * len(tma) - 1})")
            w(f"tlx.local_store({slot_of[v]}[cs], {ctx.env[v]})")
            w('tlx.fence("async_shared")')
            w(f"tlx.async_descriptor_store({v}_desc, {slot_of[v]}[cs], [row0 + cid * {GROUP_ROWS}, col0 + {s} * {sw}])")
        for v in sinks:
            if v not in tma:
                ctx.store(v)

    if col_ops:
        for s in range(slices):
            last(str(s))
    else:
        with sweep():
            last("s")


def _funnel(prog: Program, r: AxisRoles, c: str, ops: list, targets: set[str]) -> str:
    """The last fp32 [m, n] value that every path from the accumulator to ``targets`` goes through."""
    best = c
    for op in ops:
        v = op.out
        if not isinstance(op, Map) or prog.values[v].axes != (r.m, r.n) or prog.values[v].dtype != torch.float32:
            continue
        # Without ``v``, does the accumulator still reach a target? (A value read outside must stay reachable.)
        live = {c}
        for q in ops:
            if q.out != v and any(i in live for i in q.inputs):
                live.add(q.out)
        fed = {c}
        for q in ops:
            if any(i in fed for i in q.inputs):
                fed.add(q.out)
        if v in fed and not live & targets:
            best = v
    return best


def _tile_inputs(prog: Program, mb: Member, cfg: GemmConfig) -> list[str]:
    """[m, n] inputs of the member's epilogue that a TMA role can load slice by slice."""
    if not cfg.prefetch_epilogue or cfg.row_epilogue or cfg.split_k > 1:
        return []
    used = {a for op in region(prog, mb.contract.out, riders=True) for a in op.inputs}
    return [v for v in prog.input_layouts if v in used and _tile_value(prog, v, mb.roles)]


def reg_gemm(prog: Program, group: list[Contract], cfg: GemmConfig, stored: list[str], name: str,
             sums: dict[str, OperandSum], cols_out: list[OperandSum] = ()) -> Launch:
    """A group of contractions as one persistent kernel: a TMA producer role and 64-row wgmma roles that also run
    the epilogue. ``sums``: operand sums by contraction, taken from the A tiles (split-K only)."""
    mbs = members(prog, group, cfg)
    n_mb, r0 = len(mbs), mbs[0].roles
    fetched = [_tile_inputs(prog, mb, cfg) for mb in mbs]
    regs = role_regs(cfg.block_m // GROUP_ROWS, cfg.programs_per_sm, any(fetched), cfg.block_n)
    if regs is None:
        raise NotImplementedError("the accumulator tile exceeds a program's share of the registers")
    m, n, k = (prog.axes[a] for a in _mnk(r0))
    bm, bn, bk, stages, splits = cfg.block_m, cfg.block_n, cfg.block_k, cfg.stages, cfg.split_k
    groups, pps = bm // GROUP_ROWS, cfg.programs_per_sm
    if bm not in (64, 128) or bn not in (32, 64, 128, 256) or cfg.epi_slices not in (1, 2, 4):
        raise NotImplementedError(f"register accumulators: tile {bm}x{bn} in {cfg.epi_slices} slices")
    if n % bn:
        raise NotImplementedError("register accumulators: n must be a multiple of BLOCK_N")
    if len({mb.contract.lhs for mb in mbs}) > 1 and mbs[0].map:
        raise NotImplementedError("contractions with their own operand maps in one kernel")
    if cfg.mainloop not in ("own", "tlx_ops") or cfg.num_ctas != 1 or cfg.producers != 1:
        raise NotImplementedError("register accumulators run on single CTAs with one producer")
    reuse = cfg.mainloop == "tlx_ops"
    if reuse and not plain_product(mbs, cfg):
        raise NotImplementedError("tlx.ops' mainloop takes one product, without split K or operand maps")
    if sums and splits == 1:
        raise NotImplementedError("operand sums ride on a split reduction axis")
    for mb in mbs:
        _check_row_epilogue(prog, mb.roles, cfg)
    num_pid_m, cols = -(-m // bm), n // bn
    # TMA zero-fills what lies past the extents, so the last K part is as long as the others.
    steps = -(-(-(-k // bk)) // splits)
    # The products of one accumulator follow each other along the k steps: (first step, A, B).
    segments = [(0, mbs[0].a, mbs[0].b)]
    for a, b, kk in mbs[0].terms:
        segments.append((steps, a, b))
        steps += -(-kk // bk)
    mn_tiles = num_pid_m * cols * n_mb
    ragged = num_pid_m * bm != m

    tiles_a = (mbs[0].a, *mbs[0].leaves)
    ring = Channel("ring", (*(x.buffer(stages * groups) for x in tiles_a), mbs[0].b.buffer(stages)), "", "",
                   empty_arrivals=groups, pieces=groups, pieced=tuple(x.smem for x in tiles_a))
    tile_loop = ["it = 0", "for tile in range(pid, NUM_TILES, NUM_SMS):"]
    if reuse:
        # _run_producer's order: it numbers a group's tiles from 0, _compute_pid does not.
        coords = [
            "group0 = tile // NUM_PID_IN_GROUP * GROUP_M", "group = min(NUM_PID_M - group0, GROUP_M)",
            "pid_m = group0 + (tile % NUM_PID_IN_GROUP) % group", "pid_c = (tile % NUM_PID_IN_GROUP) // group"
        ]
    else:
        coords = [
            f"pid_m, pid_c = _compute_pid(tile{' % MN_TILES' if splits > 1 else ''}, NUM_PID_IN_GROUP, NUM_PID_M, "
            "GROUP_M)"
        ]
    coords += ["row0 = pid_m * BM", f"col0 = {'(pid_c % COLS)' if n_mb > 1 else 'pid_c'} * BN"]
    if n_mb > 1:
        coords.append("sib = pid_c // COLS")
    if splits > 1:
        coords += ["split = tile // MN_TILES", "k0 = split * (STEPS * BK)"]
    k_at = "k0 + kt * BK" if splits > 1 else "kt * BK"

    @contextlib.contextmanager
    def tiles(w: Writer):
        w(tile_loop[0])
        with w.block(tile_loop[1]):
            for line in coords:
                w(line)
            yield
            w("it += 1")

    # tlx.ops guards each operand by itself: the ring's barriers are B's.
    bars = f"bars_empty_a, bars_full_a, {ring.empty}, {ring.full}"
    majors = f"A_ROW_MAJOR={not mbs[0].a.trans}, B_ROW_MAJOR={not mbs[0].b.trans}"

    def load_body(w: Writer) -> None:
        if reuse:
            w(f"_run_producer({m}, {n}, {k}, {mbs[0].a.desc}, {mbs[0].b.desc}, a_smem, b_smem, {bars}, NUM_SMS, BM, "
              f"BN, BK, GROUP_M, {stages}, {groups}, {majors}, A_EVICTION={'evict_last' if cols > 1 else ''!r})")
            return
        when = _per_member(w, n_mb)
        with tiles(w):
            for i, (lo, a, b) in enumerate(segments if len(segments) > 1 else ()):
                hi = segments[i + 1][0] if i + 1 < len(segments) else steps
                with w.block(f"for kt in range({lo}, {hi}):"):
                    slot = ring.acquire(w, "it * STEPS + kt")
                    w(f"tlx.barrier_expect_bytes({ring.full}[{slot}], {ring.slot_bytes})")
                    for g in range(groups):
                        at = {x: f"row0 + {g * GROUP_ROWS}" if x == r0.m else f"(kt - {lo}) * BK" for x in a.layout}
                        w(a.load(f"{slot} * {groups} + {g}", at, f"{ring.full}[{slot}]"))
                    at = {x: "col0" if x == r0.n else f"(kt - {lo}) * BK" for x in b.layout}
                    w(b.load(slot, at, f"{ring.full}[{slot}]"))
            if len(segments) == 1:
                with w.block("for kt in range(STEPS):"):
                    load_step(w, when)

    def load_step(w: Writer, when) -> None:
        slot = ring.acquire(w, "it * STEPS + kt")
        w(f"tlx.barrier_expect_bytes({ring.full}[{slot}], {ring.slot_bytes})")

        def loads(i: int) -> list[str]:
            mb, out = mbs[i], []
            rr = mb.roles
            for g in range(groups):
                at = {rr.m: f"row0 + {g * GROUP_ROWS}", rr.k: k_at}
                out += [x.load(f"{slot} * {groups} + {g}", at, f"{ring.full}[{slot}]") for x in (mb.a, *mb.leaves)]
            out.append(mb.b.load(slot, {rr.k: k_at, rr.n: "col0"}, f"{ring.full}[{slot}]"))
            return out

        common = [x for x in loads(0) if all(x in loads(i) for i in range(n_mb))]
        for line in common:
            w(line)
        for i in range(n_mb):
            own = [x for x in loads(i) if x not in common]
            if own:
                with when(i):
                    for line in own:
                        w(line)

    ep = _Epilogue([], {}, set(), [])
    prefetch, load_epi = _epilogue_inputs(prog, mbs, cfg, fetched, ep, tiles, regs[1])
    acc = Buffer("acc", (GROUP_ROWS, bn), "fp32", Space.REG)
    amap, lhs = mbs[0].map, mbs[0].contract.lhs
    # A map that keeps the element size rewrites its ring slot; a narrowing one needs its own (two, since one wgmma
    # is still in flight).
    in_place = amap is None or prog.values[lhs].dtype.itemsize == prog.values[amap.leaves[0]].dtype.itemsize
    if not in_place:
        ep.smem.append(Buffer("a_mapped", mbs[0].a.blocks, _DT[prog.values[lhs].dtype], Space.SMEM, 2 * groups))
    parts = {
        mb.contract.out: Partial(mb.contract.out, f"{name}_{mb.contract.out}_partials", splits, (m, n))
        for mb in mbs
    } if splits > 1 else {}
    sum_parts = {c: Partial(s.op.out, f"{name}_{s.op.out}_partials", splits, (m, )) for c, s in sums.items()}

    if cols_out and (cols != 1 or n_mb > 1):
        raise NotImplementedError("column sums need tiles that cover the row")
    num_programs = min(mn_tiles * splits, num_sms() * pps)
    col_parts = [Partial(s.op.out, f"{name}_{s.op.out}_partials", num_programs * groups, (n, )) for s in cols_out]

    def accumulate(w: Writer) -> None:
        a, b = mbs[0].a, mbs[0].b
        w(f"acc = tl.zeros([{GROUP_ROWS}, BN], tl.float32)")
        if sums:
            w(f"a_sum = tl.zeros({list(a.blocks)}, tl.float32)")
        with w.block("for kt in range(STEPS):"):
            slot = ring.wait(w, "it * STEPS + kt")
            src = f"a_smem[{slot} * {groups} + cid]"
            tile = f"tlx.local_load({src})"
            if amap:
                for i, x in enumerate(tiles_a):
                    w(f"a_raw{i} = tlx.local_load({x.smem}[{slot} * {groups} + cid])")
                env = {v: f"a_raw{i}" for i, v in enumerate(amap.leaves)}
                ctx = TileContext(prog, mbs[0].roles, w, env, set())
                ctx.emit(list(amap.ops))
                tile = ctx.env[lhs]
                if steps * splits * bk > k:
                    # A map can turn TMA's zero padding into NaN or infinity, even before the dot.
                    at = f"({k_at} + tl.arange(0, BK) < {k})" + ("[:, None]" if a.trans else "[None, :]")
                    w(f"a_valid = tl.where({at}, {tile}, tl.full((), 0, {tile}.dtype))")
                    tile = "a_valid"
                src = src if in_place else f"a_mapped[(kt % 2) * {groups} + cid]"
                w(f"tlx.local_store({src}, {tile})")
                w('tlx.fence("async_shared")')
            w(f"acc = tlx.async_dot({f'tlx.local_trans({src})' if a.trans else src}, {b.mma(slot)}, acc)")
            if sums:
                w(f"a_sum += {tile}.to(tl.float32)")
            w("acc = tlx.async_dot_wait(1, acc)")
            with w.block("if kt > 0:"):
                ring.release(w, f"(it * STEPS + kt - 1) % {stages}")
        w("acc = tlx.async_dot_wait(0, acc)")
        ring.release(w, f"(it * STEPS + STEPS - 1) % {stages}")

    def mma_body(w: Writer) -> None:
        when = _per_member(w, n_mb)
        if reuse:
            w("buf = 0")
            w("phase = 0")
        w("cid: tl.constexpr = tlx.async_task_replica_id()")
        for s in cols_out:
            for i in range(cfg.epi_slices):
                w(f"col_{s.op.out}_{i} = tl.zeros([{bn // cfg.epi_slices}], tl.float32)")
        with tiles(w):
            if reuse:
                w(f"acc, buf, phase = _consume_tile({k}, a_smem, b_smem, {bars}, buf, phase, cid, BK, {stages}, "
                  f"{majors})")
            else:
                accumulate(w)
            w(f"rows = row0 + cid * {GROUP_ROWS} + tl.arange(0, {GROUP_ROWS})")
            if ragged:
                w(f"rmask = rows < {m}")
            for i, mb in enumerate(mbs):
                with when(i):
                    if splits > 1:
                        _store_partials(w, cfg, parts[mb.contract.out], sum_parts.get(mb.contract.out), i,
                                        1 if mbs[0].a.trans else 0, ragged, cols > 1)
                    else:
                        _emit_epilogue(w, prog, mb, cfg, stored, ep, prefetch, fetched[i], ragged, cols_out)
        for j, s in enumerate(cols_out):
            sw = bn // cfg.epi_slices
            for i in range(cfg.epi_slices):
                w(f"tl.store(col{j}_ptr + (pid * {groups} + cid) * {n} + {i * sw} + tl.arange(0, {sw}), "
                  f"col_{s.op.out}_{i})")
        if ep.descs:
            w("tlx.async_descriptor_store_wait(0)")

    dom, steps_dom = ("it", ), ("it", "kt")
    mma = Role(Task("mma", 4, regs[0], replicate=groups), [],
               [(ring, steps_dom)] + ([(prefetch, dom)] if prefetch else []), mma_body)
    # The default task needs whole warp groups; one thread issues its TMA copies.
    load = Role(Task("load", 4, regs[1], default=True), [(ring, steps_dom)], [], load_body)
    roles = [load, mma] + ([load_epi] if load_epi else [])
    channels = [ring] + ([prefetch] if prefetch else [])
    links = _links(roles, channels)
    for role in roles:
        role.body(role.task.body)

    prologue = Writer()
    prologue("pid = tl.program_id(0)")
    num_tiles = mn_tiles * splits
    group_m = min(cfg.group_m or 1, num_pid_m)
    consts = {
        "BM": bm, "BN": bn, "BK": bk, "STEPS": steps, "NUM_TILES": num_tiles, "NUM_PID_M": num_pid_m,
        "NUM_PID_IN_GROUP": group_m * cols * n_mb, "GROUP_M": group_m, "NUM_SMS": num_sms() * pps, "K_TILES":
        steps * splits
    }
    if n_mb > 1:
        consts["COLS"] = cols
    if splits > 1:
        consts.update(MN_TILES=mn_tiles, SPLIT_K=splits)
    ops = [op for mb in mbs for op in region(prog, mb.contract.out, cfg.row_epilogue, riders=True)]
    ops += [op for op in prog.ops if any(op.out in s.outs for s in cols_out)]
    launch = _finish(prog, name, [], ep.hbm, ep.ptr_stored, ops,
                     [b for c in channels for b in c.buffers] + ep.smem + [acc], channels,
                     [role.task for role in roles], prologue, consts, (min(num_tiles,
                                                                           num_sms() * pps), ))
    operands = {x.desc: (x.value, list(x.blocks)) for mb in mbs for x in (mb.a, *mb.leaves, mb.b)}
    operands.update({x.desc: (x.value, list(x.blocks)) for _, *ab in segments[1:] for x in ab})
    for d, spec in {**operands, **ep.descs}.items():
        launch.kernel.params.insert(len(launch.descriptors), d)
        launch.args.insert(len(launch.descriptors), d)
        launch.descriptors[d] = spec
    launch.kernel.num_warps = 4
    launch.kernel.links = links
    if reuse:
        for bar in ("bars_empty_a", "bars_full_a"):
            launch.kernel.barrier_setup(f"{bar} = tlx.alloc_barriers(num_barriers={stages * groups}, arrive_count=1)")
        launch.kernel.extra_barriers = 2 * stages * groups
    for j, p in enumerate(col_parts):
        launch.kernel.params.append(f"col{j}_ptr")
        launch.args.append(p.workspace)
        launch.workspaces[p.workspace] = p.spec()
    if col_parts:
        launch.partition = Partition(r0.m, m, num_programs * groups, tuple(col_parts),
                                     "the rows one wgmma role covers over its program's tiles", "", ())
    if splits > 1:
        for i, mb in enumerate(mbs):
            for p, ptr in ((parts[mb.contract.out], f"part{i}_ptr"), (sum_parts.get(mb.contract.out), f"sum{i}_ptr")):
                if p is not None:
                    launch.kernel.params.append(ptr)
                    launch.args.append(p.workspace)
                    launch.workspaces[p.workspace] = p.spec()
        launch.partition = Partition(r0.k, k, splits, (*parts.values(), *sum_parts.values()),
                                     f"split = tile // {mn_tiles}: {steps * bk} contiguous steps of {r0.k} per part",
                                     "", ())
    return launch


def _links(roles: list[Role], channels: list[Channel]) -> list[str]:
    """Endpoints and domains of the channels; a register accumulator is not one."""

    class _Seq:

        def __init__(self, index: str) -> None:
            self.index, self.extent = index, {"it": "tiles", "kt": "STEPS"}[index]

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _Seq) and self.index == other.index

    named = [
        dataclasses.replace(r, writes=[(c, tuple(map(_Seq, d)))
                                       for c, d in r.writes], reads=[(c, tuple(map(_Seq, d)))
                                                                     for c, d in r.reads])
        for r in roles
    ]
    return [link.text() for link in derive_links(named, channels)]


def _epilogue_inputs(prog: Program, mbs: list[Member], cfg: GemmConfig, fetched: list[list[str]], ep: _Epilogue, tiles,
                     regs: int) -> tuple[Channel | None, Role | None]:
    """A TMA role that streams the epilogues' [m, n] inputs, one column slice of the whole tile per slot."""
    if not any(fetched):
        return None, None
    if len(mbs) > 1:
        raise NotImplementedError("prefetched epilogue inputs of a contraction group")
    groups, slices, sw = cfg.block_m // GROUP_ROWS, cfg.epi_slices, cfg.block_n // cfg.epi_slices
    values = fetched[0]
    bufs = tuple(Buffer(f"{v}_es", (GROUP_ROWS, sw), _DT[prog.values[v].dtype], Space.SMEM, 2 * groups) for v in values)
    ep.smem.extend(b for b in bufs if b not in ep.smem)
    ch = Channel("epi_in", bufs, "", "", empty_arrivals=groups, pieces=groups)
    for v in values:
        ep.descs[f"{v}_in_desc"] = (v, [GROUP_ROWS, sw])

    def body(w: Writer) -> None:
        with tiles(w), w.block(f"for s in tl.static_range({slices}):"):
            slot = ch.acquire(w, f"it * {slices} + s")
            w(f"tlx.barrier_expect_bytes({ch.full}[{slot}], {ch.slot_bytes})")
            for v in values:
                for g in range(groups):
                    w(f"tlx.async_descriptor_load({v}_in_desc, {v}_es[{slot} * {groups} + {g}], "
                      f"[row0 + {g * GROUP_ROWS}, col0 + s * {sw}], {ch.full}[{slot}])")

    # The buffers belong to the channel; the kernel lists them once.
    ep.smem = [b for b in ep.smem if b not in bufs]
    return ch, Role(Task("load_epi", 1, regs), [(ch, ("it", ))], [], body)


def _store_partials(w: Writer, cfg: GemmConfig, part: Partial, sum_part: Partial | None, i: int, m_dim: int,
                    ragged: bool, many_cols: bool) -> None:
    """This K part's fp32 tile, slice by slice, and its operand sum (from the tiles of the first n column)."""
    slices, sw = cfg.epi_slices, cfg.block_n // cfg.epi_slices
    m, n = part.extents
    split = {1: "(acc, )", 2: f"_split_acc2(acc, {GROUP_ROWS}, BN)", 4: f"_split_acc(acc, {GROUP_ROWS}, BN)"}[slices]
    w(f"acc_slices = {split}")
    mask = ", mask=rmask[:, None]" if ragged else ""
    with w.block(f"for s in tl.static_range({slices}):"):
        w(f"cols = col0 + s * {sw} + tl.arange(0, {sw})")
        w(f"tl.store(part{i}_ptr + (split * {m} + rows[:, None]) * {n} + cols[None, :], acc_slices[s]{mask})")
    if sum_part is not None:
        with w.block("if col0 == 0:") if many_cols else contextlib.nullcontext():
            mask = ", mask=rmask" if ragged else ""
            w(f"tl.store(sum{i}_ptr + split * {m} + rows, tl.sum(a_sum, axis={1 - m_dim}){mask})")


def split_combine(prog: Program, group: list[Contract], cfg: GemmConfig, producer: Launch, sums: dict[str, OperandSum],
                  stored: list[str], name: str, block_n: int = 64) -> Launch:
    """Add up the K parts, then run each member's epilogue region and each operand sum's maps once.

    One program holds one output row block: its parts are a [parts, BN] tile summed over the parts, so every
    part is loaded at once rather than one after another.
    """
    mbs = members(prog, group, cfg)
    m, n = (prog.axes[a] for a in (mbs[0].roles.m, mbs[0].roles.n))
    bn = min(block_n, n)
    parts = {p.value: p for p in producer.partition.partials}
    p_tile = max(2, 1 << (cfg.split_k - 1).bit_length())
    w = Writer()
    when = _per_member(w, len(mbs))
    w("rows = tl.program_id(0) + tl.arange(0, 1)")
    w("cols = tl.program_id(1) * BN + tl.arange(0, BN)")
    w(f"q = tl.arange(0, {p_tile})")
    if len(mbs) > 1:
        w("sib = tl.program_id(2)")
    mask = f", mask=q[:, None] < {cfg.split_k}, other=0.0" if p_tile != cfg.split_k else ""
    hbm: set[str] = set()
    ran: list = []
    ptrs: list[str] = []
    outs: list[str] = []
    for i, mb in enumerate(mbs):
        c = mb.contract.out
        ops = region(prog, c, riders=False)
        ran += ops
        with when(i):
            ptrs.append(f"part{i}_ptr")
            w(f"acc = tl.sum(tl.load(part{i}_ptr + (q[:, None] * {m} + rows[None, :]) * {n} + cols[None, :]{mask}), "
              "axis=0)[None, :]")
            ctx = TileContext(prog, mb.roles, w, {c: "acc"}, hbm)
            ctx.emit(ops)
            for v in [v for v in region_sinks(prog, c, ops) if v in stored]:
                ctx.store(v)
                outs.append(v)
            if c in sums:
                s = sums[c]
                ran += s.post
                ptrs.append(f"sum{i}_ptr")
                with w.block("if tl.program_id(1) == 0:"):
                    w(f"asum = tl.sum(tl.load(sum{i}_ptr + q[:, None] * {m} + rows[None, :]{mask}), axis=0)[:, None]")
                    vctx = TileContext(prog, mb.roles, w, {s.op.out: "asum"}, hbm)
                    vctx.emit(list(s.post))
                    for v in stored:
                        if v in s.outs:
                            vctx.store(v)
                            outs.append(v)
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, outs, "_out")
    args = [a for a in producer.args if a in producer.workspaces]
    launch = Launch(PlainKernel(name, ptrs + in_params + out_params, {"BN": bn, "COMBINE": 1}, w, num_warps=4),
                    args + in_args + out_args, (m, n // bn) + ((len(mbs), ) if len(mbs) > 1 else ()), {})
    launch.combines = tuple(parts.values())
    launch.workspace_reads = {p.workspace: (1, p.bytes()) for p in parts.values()}
    producer.partition = dataclasses.replace(producer.partition, combine_kernel=name,
                                             downstream=tuple(op.fn for op in ran))
    producer.partition.check(producer, launch)
    return launch


def column_combine(prog: Program, producer: Launch, sums: list[OperandSum], stored: list[str], name: str,
                   block_n: int = 8) -> Launch:
    """Add up the programs' column sums and run each sum's maps."""
    parts = producer.partition.partials
    (n, ), count = parts[0].extents, parts[0].parts
    # A column vector is a [BN, 1] tile here, so the emitter's row axis is the program's n axis.
    r = AxisRoles((), prog.values[sums[0].op.out].axes[0], "", "")
    p_tile = 1 << (count - 1).bit_length()
    w, hbm, outs = Writer(), set(), []
    w("rows = tl.program_id(0) * BN + tl.arange(0, BN)")
    w(f"q = tl.arange(0, {p_tile})")
    mask = f", mask=q[:, None] < {count}, other=0.0" if p_tile != count else ""
    for j, s in enumerate(sums):
        w(f"csum = tl.sum(tl.load(col{j}_ptr + q[:, None] * {n} + rows[None, :]{mask}), axis=0)[:, None]")
        ctx = TileContext(prog, r, w, {s.op.out: "csum"}, hbm)
        ctx.emit(list(s.post))
        for v in stored:
            if v in s.outs:
                ctx.store(v)
                outs.append(v)
    out_params, out_args = _ptr_params(prog, outs, "_out")
    launch = Launch(
        PlainKernel(name, [f"col{j}_ptr" for j in range(len(sums))] + out_params, {"BN": block_n, "COMBINE": 1}, w,
                    num_warps=4), [p.workspace for p in parts] + out_args, (n // block_n, ), {})
    launch.combines = tuple(parts)
    launch.workspace_reads = {p.workspace: (1, p.bytes()) for p in parts}
    producer.partition = dataclasses.replace(producer.partition, combine_kernel=name,
                                             downstream=tuple(op.fn for s in sums for op in s.post))
    producer.partition.check(producer, launch)
    return launch
