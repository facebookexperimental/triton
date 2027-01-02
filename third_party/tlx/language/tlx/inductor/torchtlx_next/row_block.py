"""Row blocks: one gfx950 program carries a block of rows through several contractions, on chip.

CDNA has no roles that stream an intermediate into another mainloop, but it has large registers and LDS, and a
workgroup owns both. When every value of a Program is ``[m, c]`` with short rows, and every right operand is a small
weight, the row axis cuts the whole Program: a program loads its rows once, normalizes, projects, activates, projects
back and stores, and nothing between the operations goes through HBM. A contraction's left tile is kept in LDS, once for
all contractions that read it; its right operand streams from L2, where all programs find it.

What this trades: every program reads all weights, so the weights must fit in L2, and a tile's registers bound the row
length. Long rows or large weights are the tile GEMMs' domain (``gfx950``); the search measures both.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from .schedule import PlainKernel, Writer
from .semantic import Contract, Map, Program, Reduce
from .tiling import AxisRoles, axis_roles

if TYPE_CHECKING:
    from .lower import Launch

# Bytes of right operands that every XCD's L2 holds next to the rows in flight.
_MAX_WEIGHTS = 3 << 20
_MAX_COLS = 1024
# Registers: elements of one value's tile, and LDS bytes of the left tiles (the rest converts the right tiles' layout).
_MAX_TILE, _MAX_LDS = 1 << 15, 96 << 10


@dataclasses.dataclass(frozen=True)
class BlockConfig:
    block_m: int = 64
    block_k: int = 64
    warps: int = 8
    nonk: int = 32


SEARCH = {"block_m": (64, 32, 128), "warps": (8, 4), "block_k": (64, 128), "nonk": (32, 16)}


def _pad(n: int) -> int:
    return 1 << (n - 1).bit_length()


def rows_axis(prog: Program) -> str:
    """The axis a row block cuts; raises where the Program does not fit one."""
    found = {axis_roles(prog, c).m for c in prog.contracts()}
    if len(found) != 1 or prog.exchanges() or prog.row_splits or prog.row_ranges:
        raise NotImplementedError("a row block needs contractions over one row axis")
    m = found.pop()
    weights = {}
    for c in prog.contracts():
        r = axis_roles(prog, c)
        if r.batch or c.scales or c.terms or c.rhs not in prog.inputs or prog.values[c.lhs].axes != (m, r.k):
            raise NotImplementedError(f"{c.out}: not rows times an input weight")
        if any(prog.values[v].dtype != torch.bfloat16 for v in (c.lhs, c.rhs)):
            raise NotImplementedError(f"{c.out}: operands are not bf16")
        weights[c.rhs] = prog.axes[r.k] * prog.axes[r.n] * prog.values[c.rhs].dtype.itemsize
    if sum(weights.values()) > _MAX_WEIGHTS:
        raise NotImplementedError("the weights do not fit in L2")
    for name, v in prog.values.items():
        if name in weights:
            continue
        if len(v.axes) > 2 or (len(v.axes) == 2 and v.axes[0] != m):
            raise NotImplementedError(f"{name}: not laid out in rows")
        if any(prog.axes[a] > _MAX_COLS for a in v.axes if a != m):
            raise NotImplementedError(f"{name}: rows are too long")
    for op in prog.ops:
        if isinstance(op, Reduce) and (m in op.axes or len(op.axes) != 1 or prog.values[op.x].axes[:1] != (m, )):
            raise NotImplementedError(f"{op.out}: reduces across rows")
    return m


def legal(prog: Program) -> bool:
    try:
        rows_axis(prog)
    except NotImplementedError:
        return False
    return True


def tune(prog: Program, measure: Callable[[BlockConfig], float]) -> None:
    """One parameter at a time, from the default; ``measure`` keeps the plans."""
    best, seen = BlockConfig(), {}
    for field, values in SEARCH.items():
        for x in values:
            cfg = dataclasses.replace(best, **{field: x})
            if cfg not in seen and fits(prog, cfg):
                seen[cfg] = measure(cfg)
        best = min(seen, key=seen.get, default=best)


def fits(prog: Program, cfg: BlockConfig) -> bool:
    m = rows_axis(prog)
    widest = max(_pad(prog.axes[a]) for v in prog.values.values() for a in v.axes[-1:] if a != m)
    lds = sum(cfg.block_m * _pad(prog.axes[prog.values[v].axes[1]]) * 2 for v in {c.lhs for c in prog.contracts()})
    return cfg.block_m * widest <= _MAX_TILE and lds <= _MAX_LDS


def row_block(prog: Program, name: str, cfg: BlockConfig) -> Launch:
    from .lower import _TL, Launch, TileContext, _ptr_params

    m = rows_axis(prog)
    if not fits(prog, cfg):
        raise NotImplementedError("the tiles of a row block exceed the registers or the LDS")
    m_ext = prog.axes[m]
    w = Writer()
    w("rows = tl.program_id(0) * BM + tl.arange(0, BM)")
    ragged = m_ext % cfg.block_m != 0
    if ragged:
        w("rmask = rows < M")
    env: dict[str, str] = {}
    hbm: set[str] = set()
    tiles: dict[str, TileContext] = {}

    def tile(axis: str) -> TileContext:
        """The code generator for values with columns ``axis``; all of them share the values computed so far."""
        if axis not in tiles:
            ctx = TileContext(prog, AxisRoles((), m, axis, ""), w, env, hbm)
            ctx.row_mask = "rmask" if ragged else None
            if axis and _pad(prog.axes[axis]) != prog.axes[axis]:
                w(f"cmask_{axis} = tl.arange(0, {_pad(prog.axes[axis])}) < {prog.axes[axis]}")
                ctx.col_mask = f"cmask_{axis}"
            tiles[axis] = ctx
        ctx = tiles[axis]
        # ``TileContext`` indexes columns by the name ``cols``.
        if axis:
            w(f"cols = tl.arange(0, {_pad(prog.axes[axis])})")
        return ctx

    def columns(op: Map | Reduce | Contract) -> str:
        return next((a for v in (op.out, *op.inputs) for a in prog.values[v].axes if a != m), "")

    held: set[str] = set()
    weights: dict[str, None] = {}
    for op in prog.ops:
        if isinstance(op, Map):
            tile(columns(op)).emit([op])
        elif isinstance(op, Reduce):
            ctx = tile(op.axes[0])
            x = f"({ctx.ref(op.x)}).to(tl.float32)"
            x = f"tl.where({ctx.col_mask}[None, :], {x}, 0.0)" if ctx.col_mask else x
            mean = f" / {prog.axes[op.axes[0]]}.0" if op.fn == "mean" else ""
            w(f"t_{op.out} = (tl.sum({x}, axis=1)[:, None]{mean}).to({_TL[prog.values[op.out].dtype]})")
            env[op.out] = f"t_{op.out}"
        else:
            r = axis_roles(prog, op)
            k, n = prog.axes[r.k], prog.axes[r.n]
            if op.lhs not in held:
                lhs = tile(r.k).ref(op.lhs)
                w(f"{op.lhs}_lds = tlx.local_alloc((BM, {_pad(k)}), {_TL[prog.values[op.lhs].dtype]}, 1)")
                w(f"tlx.local_store(tlx.local_view({op.lhs}_lds, 0), {lhs})")
                w("tl.debug_barrier()")
                held.add(op.lhs)
            weights[op.rhs] = None
            sn, sk = (0, 1) if prog.values[op.rhs].axes == (r.n, r.k) else (1, 0)
            w(f"acc_{op.out} = tl.zeros([BM, {_pad(n)}], tl.float32)")
            bk = min(cfg.block_k, _pad(k))
            steps = -(-k // bk)
            with w.block(f"for step in tl.static_range({steps}):"):
                w(f"ks = step * {bk} + tl.arange(0, {bk})")
                w(f"ns = tl.arange(0, {_pad(n)})")
                view = f"tlx.local_view({op.lhs}_lds, 0)"
                w("lhs = tlx.local_load(" +
                  (f"tlx.local_slice({view}, [0, step * {bk}], [BM, {bk}])" if steps > 1 else view) + ")")
                masks = [f"ks[:, None] < {k}"] if k % bk else []
                masks += [f"ns[None, :] < {n}"] if _pad(n) != n else []
                mask = f", mask={' & '.join(f'({x})' for x in masks)}, other=0.0" if masks else ""
                w(f"rhs = tl.load({op.rhs}_w + ks[:, None] * {op.rhs}_w{sk} + ns[None, :] * {op.rhs}_w{sn}{mask})")
                w(f"acc_{op.out} = tl.dot(lhs, rhs, acc_{op.out})")
            env[op.out] = f"acc_{op.out}"
        if op.out in prog.outputs:
            # At once: a tile that waits for the end of the kernel holds registers through every later contraction.
            tile(columns(op) if len(prog.values[op.out].axes) == 2 else "").store(op.out)
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, list(prog.outputs), "_out")
    rhs_params, rhs_args = [], []
    for v in weights:
        dims = prog.tensor_dims[v]
        rhs_params += [f"{v}_w", f"{v}_w0", f"{v}_w1"]
        rhs_args += [v, f"{v}.stride({dims[0]})", f"{v}.stride({dims[1]})"]
    kernel = PlainKernel(name, in_params + rhs_params + out_params + ["M"], {"BM": cfg.block_m}, w, num_warps=cfg.warps,
                         options={"num_stages": 1, "matrix_instr_nonkdim": cfg.nonk})
    return Launch(kernel, in_args + rhs_args + out_args + [str(m_ext)], (-(-m_ext // cfg.block_m), ), {})
