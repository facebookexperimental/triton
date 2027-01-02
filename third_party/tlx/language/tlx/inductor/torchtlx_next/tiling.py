"""Tile/layout view: per-contraction axis roles, chain edges, and chain modes.

A chain edge joins a producer contraction to a consumer contraction whose
reduction axis is one of the producer's output axes. The edge's mode decides
where the intermediate lives and what is recomputed:

* ``MATERIALIZE``: the producer writes the intermediate to HBM; two kernels.
* ``STREAM``: the producer emits one tile of the bound axis at a time into an
  on-chip channel; the consumer accumulates over those tiles. The producer
  recomputes once per consumer output-tile group.
* ``SLAB``: the producer tile covers the whole bound axis; ``STREAM`` with one
  tile, which is what a row reduction over the bound axis needs.
"""

from __future__ import annotations

import dataclasses
import enum
import math

import torch

from .semantic import Contract, Map, Program, Reduce


@dataclasses.dataclass(frozen=True)
class AxisRoles:
    """GEMM roles of a contraction's axes: ``out[b, m, n] = sum_k lhs[b, m, k] rhs[b, k, n]``."""

    batch: tuple[str, ...]
    m: str
    n: str
    k: str


def axis_roles(prog: Program, c: Contract) -> AxisRoles:
    if len(c.reduce_axes) != 1:
        raise NotImplementedError("one reduction axis per contraction")
    k = c.reduce_axes[0]
    lhs, rhs, out = (prog.values[n].axes for n in (c.lhs, c.rhs, c.out))
    m = [a for a in lhs if a != k and a not in rhs]
    n = [a for a in rhs if a != k and a not in lhs]
    if len(m) != 1 or len(n) != 1:
        raise NotImplementedError(f"contraction {c.out}: need exactly one m and one n axis")
    batch = tuple(a for a in out if a not in (m[0], n[0]))
    return AxisRoles(batch, m[0], n[0], k)


def operand_k_major(prog: Program, name: str, k: str) -> bool:
    """Whether a value's innermost HBM axis is ``k``. Only inputs have a layout."""
    layout = prog.input_layouts.get(name)
    if layout is None:
        return True
    return layout[-1] == k


class ChainMode(enum.Enum):
    MATERIALIZE = "materialize"
    STREAM = "stream"
    SLAB = "slab"


@dataclasses.dataclass(frozen=True)
class ChainEdge:
    producer: str
    consumer: str
    # Producer output axis == consumer reduction axis.
    bound: str
    # Ops strictly between the producer contraction and the consumer's lhs.
    between: tuple[str, ...]
    # Row reductions over the bound axis among ``between``: they force SLAB.
    reductions: tuple[str, ...]


def _upstream(prog: Program, name: str, stop: set[str]) -> list[str]:
    """Ops on the paths from any op in ``stop`` to ``name``, topological order."""
    seen: dict[str, bool] = {}

    def reaches(v: str) -> bool:
        if v in seen:
            return seen[v]
        op = prog.producer(v)
        seen[v] = v in stop or (op is not None and any([reaches(i) for i in op.inputs]))
        return seen[v]

    reaches(name)
    return [op.out for op in prog.ops if seen.get(op.out) and op.out not in stop]


def chain_edges(prog: Program) -> list[ChainEdge]:
    edges = []
    contracts = {c.out: c for c in prog.contracts()}
    for c in contracts.values():
        roles = axis_roles(prog, c)
        for operand in (c.lhs, c.rhs):
            ops = _upstream(prog, operand, set(contracts))
            sources = {i for o in ops for i in prog.producer(o).inputs if i in contracts}
            if operand in contracts:
                sources.add(operand)
            for p in sorted(sources):  # a set: its order changes from process to process
                if roles.k not in prog.values[p].axes:
                    continue
                between = tuple(o for o in ops if o != p)
                reductions = tuple(o for o in between
                                   if isinstance(prog.producer(o), Reduce) and roles.k in prog.producer(o).axes)
                edges.append(ChainEdge(p, c.out, roles.k, between, reductions))
    return edges


def legal_modes(edge: ChainEdge, prog: Program, block: dict[str, int]) -> list[ChainMode]:
    modes = [ChainMode.MATERIALIZE]
    full = block.get(edge.bound, 0) >= prog.axes[edge.bound]
    if not edge.reductions:
        modes.append(ChainMode.STREAM)
    if full:
        modes.append(ChainMode.SLAB)
    return modes


@dataclasses.dataclass(frozen=True)
class ChainCost:
    """First-order cost of an edge mode: FLOPs and HBM bytes it adds."""

    recompute_flops: float
    hbm_bytes: float


def chain_cost(prog: Program, edge: ChainEdge, mode: ChainMode, block: dict[str, int],
               n_tiles_per_program: int = 1) -> ChainCost:
    p = next(c for c in prog.contracts() if c.out == edge.producer)
    c = next(c for c in prog.contracts() if c.out == edge.consumer)
    pr, cr = axis_roles(prog, p), axis_roles(prog, c)
    size = prog.axes
    batch = math.prod(size[a] for a in pr.batch)
    producer_flops = 2.0 * batch * size[pr.m] * size[pr.n] * size[pr.k]
    if mode is ChainMode.MATERIALIZE:
        elem = torch.empty((), dtype=prog.values[edge.between[-1] if edge.between else p.out].dtype).element_size()
        return ChainCost(0.0, 2.0 * batch * size[pr.m] * size[pr.n] * elem)
    # Each program owns n_tiles_per_program consumer n-tiles and recomputes
    # the producer tile column it needs.
    groups = math.ceil(size[cr.n] / (block[cr.n] * n_tiles_per_program))
    return ChainCost(producer_flops * (groups - 1), 0.0)


def is_pointwise_chain(prog: Program, ops: tuple[str, ...]) -> bool:
    return all(isinstance(prog.producer(o), Map) for o in ops)
