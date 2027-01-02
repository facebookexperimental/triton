"""Programs of several islands: one plan for the kernels of a rank and the traffic between ranks (gfx950).

A Program is cut at its contractions and at its ``Exchange`` ops into *islands*, ordinary Programs of at most one
contraction that the rest of the compiler lowers. On this target every value between two contractions goes through HBM,
so islands are tuned one by one, each with the rewrite it likes best, and an island that repeats is tuned once.

What is new is the boundary between ranks. A sum over ranks is a reduction whose parts were written by other GPUs, so a
reduce-scatter is a ``Partial`` like split-K's, with peer pointers instead of a workspace; an all-gather is an operand
that arrives while the kernel that reads it runs. Each exchange picks one realization (``EdgeConfig``):

* ``separate``: the ``tlx.ops`` collective, a kernel of its own between the two islands;
* ``epilogue`` (reduce-scatter; an all-reduce of few rows): the row kernel after it reads the peers' parts itself, so
  the sum reaches the row ops (norm, residual, ...) in registers;
* ``pipelined``: the collective overlaps the GEMM next to it in one launch. AMD has no warp specialization, so the
  roles are *programs*: the lowest program ids move data, the others compute tiles, and flags in uncached memory say
  which tiles are ready. A role may wait only for programs that are dispatched before it or that never wait. Ranks
  also wait for each other, so a launch needs enough compute units to finish (DESIGN.md section 15.2).

All ranks build the same plan: they enumerate the same candidates in the same order and use the slowest rank's time.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.fx

from triton.tlx.ops.kernels.collectives.all_reduce.gfx950 import Workspace, _device_bytes

from . import gfx950, row_block
from .configs import Configs
from .default_configs import default_configs
from .emit import fresh
from .lower import GemmConfig, Launch, Lowered, RowConfig, Strategy, device_limits, lower, nearest_contracts, num_sms
from .partition import Partial
from .rewrite import Numerics, owner_computes
from .schedule import ExternalKernel, PlainKernel, Writer
from .semantic import (Contract, Exchange, Map, Program, Reduce, Value, canonical_names, evaluate, from_axes,
                       leaf_values, rename, run_ops)

logger: logging.Logger = logging.getLogger(__name__)

SEPARATE, EPILOGUE, PIPELINED = "separate", "epilogue", "pipelined"
_ROLES = "_amd"
_TILE = 256
# Above this, every rank summing all rows itself (one shot) moves too much between ranks: an all-reduce that shares the
# work costs 2 / parts of it.
_ONE_SHOT_ROWS = 256
# Fewest compute units on which a launch that waits for its peers' tiles was seen to finish.
_MIN_UNITS = 64
# ``CommRuntime.probe`` takes 0.01 ms, or whole scheduler slices of about 0.8 ms.
_PROBE_MS = 0.1
# Kernel parameters of the two cross-rank barriers around a role that reads peers' memory.
_BARRIER_PARAMS = [("rank", "_rt.rank"), ("sig_ptrs", "_rt.sig_ptrs"), ("counts", "_rt.flags")]


@dataclasses.dataclass(frozen=True)
class EdgeConfig:
    mode: str = SEPARATE
    # Programs that move data, and their waves.
    programs: int = 128
    warps: int = 1
    # Row tiles per group. Pipelined reduce-scatter: of the GEMM's tile order (1: a rank's rows complete in order).
    # Pipelined all-gather: that arrive side by side.
    group_m: int = 1
    # Pipelined all-gather: K64 steps per segment a GEMM tile waits for.
    ready_steps: int = 16
    # Pipelined reduce-scatter: store the sum tile by tile, instead of adding up whole rows in the kernel that reads them.
    by_tile: bool = False


@dataclasses.dataclass(frozen=True)
class Island:
    """An island as it runs: the Program after the rewrite its search picked."""

    program: Program
    strategy: Strategy
    variant: str = "as-traced"
    numerics: Numerics = Numerics.EXACT


@dataclasses.dataclass(frozen=True)
class CommStrategy:
    islands: tuple[Island, ...]
    # By exchange (its ``out``); absent: separate.
    edges: dict[str, EdgeConfig] = dataclasses.field(default_factory=dict)
    pdl: bool = False

    @property
    def configs(self) -> dict[str, GemmConfig]:
        return {c: cfg for i in self.islands for c, cfg in i.strategy.configs.items()}

    def describe(self) -> list[str]:
        lines = [f"island {n}: {i.variant}, {i.strategy.configs or 'no GEMM'}" for n, i in enumerate(self.islands)]
        return lines + [f"exchange {out}: {edge}" for out, edge in self.edges.items()]


_SPARE: dict[object, list[CommRuntime]] = {}


class CommRuntime(Workspace):
    """What the kernels of one process group share: the symmetric buffer the exchanged values live in, and flags that
    peers set, in uncached memory. Building one is collective."""

    FLAGS = 1 << 20

    def __init__(self, numel: int, group: object = None, scratch: bool = True) -> None:
        super().__init__(max(numel, 16 * 4096), group, scratch=scratch)
        ptr = handle = error = None
        try:
            ptr = self._uncached_alloc(self.FLAGS * 4)
            handle = self._ipc_handle(ptr)
        except Exception as e:  # noqa: BLE001  raised on every rank by ``_agree``
            error = e
        self.flag_ptrs = self._open_peers(ptr, self._agree(handle, error))
        self._flag_words = _device_bytes(ptr, self.FLAGS * 4, self.device).view(torch.int32)
        self._epochs: dict[int, torch.Tensor] = {}
        self._owner: object = None
        self._probe_out: torch.Tensor | None = None

    @classmethod
    def acquire(cls, numel: int, group: object, scratch: bool = True) -> CommRuntime:
        """The smallest released runtime of ``group`` that is large enough, or a new one. Collective."""
        spare = _SPARE.setdefault(group, [])
        fits = [r for r in spare if r.max_numel >= numel and r.scratch >= scratch]
        fit = min(fits, key=lambda r: r.max_numel, default=None)
        if fit is None:
            return cls(numel, group, scratch)
        spare.remove(fit)
        return fit

    def release(self) -> None:
        """For the next plan of this group: ROCm never frees symmetric memory that ranks have mapped, so a closed runtime
        would keep it for nobody. Every rank must release the same ones in the same order."""
        self._owner = None
        _SPARE.setdefault(self.group, []).append(self)

    def region(self, offset: int, shape: tuple[int, ...]) -> torch.Tensor:
        return fresh(self._input[offset:offset + math.prod(shape)].view(shape))

    def epochs(self, exchange: int, programs: int) -> torch.Tensor:
        """Calls each program of an exchange's launch has made. Two launches must not share one: a wait for a count that
        nobody reaches never ends."""
        if exchange not in self._epochs:
            self._epochs[exchange] = torch.zeros(programs, dtype=torch.int32, device=self.device)
        if self._epochs[exchange].numel() != programs:
            raise AssertionError(f"exchange {exchange} has launches of different sizes")
        return self._epochs[exchange]

    def probe(self) -> None:
        """A collective of known cost (about 10 us)."""
        from triton.tlx import ops

        if self._probe_out is None:
            self._probe_out = torch.empty(8, 4096, dtype=torch.bfloat16, device=self.device)
        ops.all_reduce(self.region(0, (8, 4096)), self, out=self._probe_out)

    def claim(self, plan: object) -> None:
        """Flags and epochs belong to the plan that ran last, on the stream it ran on: two calls in flight would mix
        them. Another plan or stream waits for all work and starts from zero. Collective."""
        owner = (plan, torch.cuda.current_stream(self.device).cuda_stream)
        if self._owner == owner:
            return
        import torch.distributed as dist

        # Quiet every rank, clear, and let no rank go on (and set a peer flag) before every rank has cleared.
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._flag_words.zero_()
        self._epochs = {}
        torch.cuda.synchronize(self.device)
        dist.barrier(self.group)
        self._owner = owner


@dataclasses.dataclass(frozen=True)
class RemotePartial(Partial):
    """Parts that live on the ranks: rank ``q``'s [rows, n] block in its symmetric buffer. ``combined`` runs in a role
    that defines ``peers`` (the ranks' buffers) and ``base`` (the block's first element)."""

    def combined(self, w: Writer, ptr: str, var: str, mask: str = "") -> str:
        w(f"{var} = {_ROLES}.remote_sum(peers, base + rows.to(tl.int64) * {self.extents[1]} + cols, {self.parts}, BN, "
          "NW)[None, :]")
        return var


@dataclasses.dataclass
class RoleKernel(PlainKernel):
    """One launch whose programs take different roles: ``(name, first program, parameters, constexprs, body)``, by
    ascending program id. A role is a function of its own, so the roles share no variable. ``per_row`` holds the tiles in
    one row tile of each role after the first: these roles then take turns row tile by row tile, not one after another."""

    roles: list = dataclasses.field(default_factory=list)
    per_row: list = dataclasses.field(default_factory=list)

    def render(self) -> str:
        w = Writer()
        for name, _, params, consts, body in self.roles:
            w("@triton.jit")
            w(f"def {self.name}_{name}({', '.join(['pid', 'g', 'epoch', *params])}):")
            w.level += 1
            for k, v in consts.items():
                w(f"{k}: tl.constexpr = {v}")
            w.extend(body)
            w.level -= 1
            w("")
        w("@triton.jit")
        w(f"def {self.name}({', '.join(['epochs'] + self.params)}):")
        w.level += 1
        w("pid = tl.program_id(0)")
        w("epoch = tl.load(epochs + pid) + 1")
        if self.per_row:
            w(f"row = (pid - {self.roles[1][1]}) // {sum(self.per_row)}")
            w(f"tile = (pid - {self.roles[1][1]}) % {sum(self.per_row)}")
        for i, (name, first, params, _, _) in reversed(list(enumerate(self.roles))):
            g = f"pid - {first}"
            if self.per_row and i:
                begin, n = sum(self.per_row[:i - 1]), self.per_row[i - 1]
                g = f"row * {n} + tile - {begin}"
            call = f"{self.name}_{name}({', '.join(['pid', g, 'epoch', *(f'{name}_{p}' for p in params)])})"
            last = i == len(self.roles) - 1
            if len(self.roles) == 1:
                w(call)
            elif self.per_row and i:
                with w.block(f"if pid >= {self.roles[1][1]} and tile >= {begin} and tile < {begin + n}:"):
                    w(call)
            elif last:
                with w.block(f"if pid >= {first}:"):
                    w(call)
            else:
                with w.block(f"if pid < {self.roles[i + 1][1]}:" if i ==
                             0 else f"if pid >= {first} and pid < {self.roles[i + 1][1]}:"):
                    w(call)
        w("tl.store(epochs + pid, epoch)")
        return w.text()


# ---------------------------------------------------------------------------
# Islands.


def _levels(prog: Program) -> dict[str, tuple[int, int]]:
    """Per value, its island: (exchanges upstream, last contraction upstream; -1: none since the last exchange). A map
    that costs more to store than to redo moves to the first island that uses it: one of inputs alone, or an upcast."""
    exchanges = {e.out for e in prog.exchanges()}
    order = {c.out: i for i, c in enumerate(prog.contracts())}
    level = dict.fromkeys(prog.inputs, (0, -1))
    free: set[str] = set(prog.inputs)
    for op in prog.ops:
        level[op.out] = max((level[i] for i in op.inputs), default=(0, -1))
        if op.out in exchanges:
            level[op.out] = (level[op.out][0] + 1, -1)
        elif op.out in order:
            level[op.out] = (level[op.out][0], order[op.out])
        elif isinstance(op, Map) and all(i in free for i in op.inputs):
            free.add(op.out)
    for op in reversed(prog.ops):
        users = prog.users(op.out)
        upcast = isinstance(op, Map) and op.fn == "cast" and prog.values[op.out].dtype == torch.float32
        if (op.out in free or upcast) and op.out not in prog.outputs and users and not any(u.out in exchanges
                                                                                           for u in users):
            level[op.out] = min(level[u.out] for u in users)
    return level


def islands(prog: Program) -> list[Program]:
    """The Program without its exchanges, cut into Programs of at most one contraction, in execution order."""
    level = _levels(prog)
    exchanges = {e.out for e in prog.exchanges()}
    out = []
    for i in sorted({level[op.out] for op in prog.ops if op.out not in exchanges}):
        ops = [op for op in prog.ops if level[op.out] == i and op.out not in exchanges]
        made = {op.out for op in ops}
        # In order of first use, so that equal islands get equal signatures.
        read = [v for op in ops for v in op.inputs if v not in made]
        names = list(dict.fromkeys(x for v in read for x in ((prog.views[v], v) if v in prog.views else (v, ))))
        elsewhere = {v for op in prog.ops if op.out not in made for v in op.inputs}
        outs = [op.out for op in ops if op.out in prog.outputs or op.out in elsewhere]
        values = {v: prog.values[v] for v in [*names, *made]}
        axes = {a: prog.axes[a] for v in values.values() for a in v.axes}

        def shape(v: str) -> tuple[int, ...]:
            return tuple(prog.axes[a] for a in prog.values[v].axes)

        def dims(v: str) -> tuple[int, ...]:
            return tuple(range(len(prog.values[v].axes)))

        out.append(
            Program(axes=axes, values=values, inputs=names, outputs=outs, ops=ops,
                    input_layouts={v: prog.values[v].axes
                                   for v in names
                                   }, tensor_dims={v: prog.tensor_dims.get(v, dims(v))
                                                   for v in names + outs},
                    output_shapes={v: prog.output_shapes.get(v, shape(v))
                                   for v in outs},
                    input_shapes={v: prog.input_shapes.get(v, prog.output_shapes.get(v, shape(v)))
                                  for v in names}, views={v: s
                                                          for v, s in prog.views.items()
                                                          if v in names},
                    row_ranges={v: x
                                for v, x in prog.row_ranges.items()
                                if v in names}))
    return out


def _rows_cols(prog: Program, e: Exchange) -> tuple[int, int, int]:
    """(global rows, rows of one rank's shard, columns) of an exchange. An all-reduce has no shards: all rows are every
    rank's."""
    a, b = (prog.axes[prog.values[v].axes[0]] for v in (e.x, e.out))
    rows = max(a, b)
    return rows, rows if e.kind == "all_reduce" else rows // e.parts, prog.axes[prog.values[e.x].axes[1]]


def _source(prog: Program, e: Exchange) -> str:
    """The contraction whose tiles hold the value ``e`` sends."""
    near = nearest_contracts(prog)[e.x]
    if len(near) != 1:
        raise NotImplementedError(f"{e.x} is not the output of one contraction")
    return next(iter(near))


def _sink(prog: Program, e: Exchange) -> str:
    """The only reader of what ``e`` gathers: a contraction that takes it as its row-major A operand."""
    users = prog.users(e.out)
    if e.out in prog.outputs or len(users) != 1 or not isinstance(users[0], Contract) or users[0].lhs != e.out:
        raise NotImplementedError(f"{e.out} is not only the A operand of one contraction")
    return users[0].out


def _offsets(prog: Program) -> tuple[dict[str, int], int]:
    """Where each exchange's values start in the symmetric buffer, and the buffer's size. ``tlx.ops.all_reduce`` reads
    from the start of the buffer and leaves only when every rank has read, so all-reduces share that range
    (``_check_shared_range``)."""
    sizes = {e.out: _round(math.prod(_rows_cols(prog, e)[::2])) for e in prog.exchanges()}
    at = max((sizes[e.out] for e in prog.exchanges() if e.kind == "all_reduce"), default=0)
    out = {}
    for e in prog.exchanges():
        out[e.out] = 0 if e.kind == "all_reduce" else at
        at += 0 if e.kind == "all_reduce" else sizes[e.out]
    return out, at


def _round(n: int) -> int:
    return -(-n // 4096) * 4096


# ---------------------------------------------------------------------------
# Lowering.


def lower_comm(prog: Program, s: CommStrategy, runtime: CommRuntime | None, configs: Configs) -> Lowered:
    """One launch sequence for the whole Program. ``runtime`` may be None to look at the kernels only."""
    exchanges = prog.exchanges()
    edges = {e.out: s.edges.get(e.out, EdgeConfig()) for e in exchanges}
    offsets, _ = _offsets(prog)
    placed: dict[str, str] = {}
    for e in exchanges:
        rows, mine, cols = _rows_cols(prog, e)
        _check_edge(e, edges[e.out], mine * cols)
        if prog.values[e.x].dtype != torch.bfloat16:
            raise NotImplementedError(f"{e.kind} of a {prog.values[e.x].dtype} value")
        if e.x in prog.outputs or e.x in prog.inputs or e.x in placed:
            raise NotImplementedError(f"{e.x} is exchanged and also an input, an output or exchanged twice")
        if e.kind == "all_gather" and edges[e.out].mode == PIPELINED:
            if e.out in prog.outputs:
                raise NotImplementedError(f"{e.out} is an output, and its buffer is reused by the next call")
            # Peers' rows land around this rank's own: nothing is copied locally.
            placed[e.out] = f"_rt.region({offsets[e.out]}, ({rows}, {cols}))"
            placed[e.x] = f"{e.out}[_rt.rank * {mine}:(_rt.rank + 1) * {mine}]"
        else:
            placed[e.x] = f"_rt.region({offsets[e.out]}, ({rows if e.kind != 'all_gather' else mine}, {cols}))"
    launches: list[Launch] = []
    scratch: list[str] = []
    values = dict(prog.values)
    # By exchange: its GEMMs, a contraction until it is lowered and then its launch.
    roles: dict[str, list] = {}
    links = _links(prog, s.islands, edges)
    pulls: dict[str, tuple[Launch, Exchange]] = {}
    sums: dict[str, tuple[Exchange, Launch]] = {}
    order = list(exchanges)
    done: set[str] = set(prog.inputs)

    def exchange_ready() -> None:
        for e in [e for e in order if e.x in done]:
            order.remove(e)
            if edges[e.out].mode == SEPARATE:
                launches.append(_separate(e, runtime, f"torchtlx_next_x{len(launches)}"))
                if e.kind == "all_reduce":
                    sums[e.out] = e, launches[-1]
            done.add(e.out)

    for i, island in enumerate(s.islands):
        exchange_ready()
        part, strategy = copy.deepcopy(island.program), island.strategy
        placements, partials, pulled = {}, {}, []
        configs_of, rows_of = dict(strategy.configs), dict(strategy.rows)
        for e in exchanges:
            edge = edges[e.out]
            _, mine, cols = _rows_cols(prog, e)
            made = {op.out for op in part.ops}
            if e.kind != "all_gather" and edge.mode != SEPARATE and not edge.by_tile and e.out in part.inputs:
                rows_of[""] = _row_walk(cols, edge.warps)
                partials.update(_pull(part, e, mine, cols, keep=rows_of[""].mode == "resident"))
                pulled.append(e)
            if edge.mode != PIPELINED:
                continue
            if e.kind == "reduce_scatter" and e.x in made:
                c = _source(part, e)
                placements[c] = gfx950.Placement(e.parts, mine, published=e.x)
                configs_of[c] = GemmConfig(_TILE, _TILE, 64, mainloop=gfx950.LDS, group_m=edge.group_m, epi_warps=8)
                roles[e.out] = [c]
            if e.kind == "all_gather" and e.out in part.inputs:
                c = _sink(part, e)
                read = [v for v in links if v in part.inputs]
                if any(part.values[v].axes != part.values[c].axes for v in read):
                    raise NotImplementedError(f"{c}'s tiles do not match those of {read}")
                placements[c] = gfx950.Placement(e.parts, mine, ready_steps=edge.ready_steps, announce=next(
                    (links[v] for v in part.outputs if v in links), ""),
                                                 awaits=tuple(dict.fromkeys(links[v] for v in read)))
                narrow = prog.axes[part.values[c].axes[1]] <= _TILE // 2
                configs_of[c] = GemmConfig(_TILE, _TILE // 2 if narrow else _TILE, 64, mainloop=gfx950.LDS, group_m=1,
                                           epi_warps=8)
                roles.setdefault(e.out, []).append(c)
        if len(pulled) > 1:
            raise NotImplementedError("one island reads several sums over ranks")
        low = lower(part, dataclasses.replace(strategy, configs=configs_of, rows=rows_of), device_limits(),
                    configs=configs, prefix=f"torchtlx_next_i{i}_k", partials=partials, placements=placements)
        values.update(low.program.values)
        for e in pulled:
            readers = [x for x in low.launches if any(isinstance(p, RemotePartial) for p in x.combines)]
            if len(readers) != 1 or isinstance(readers[0].kernel, ExternalKernel):
                raise NotImplementedError(f"{e.out} is not read by exactly one generated row kernel")
            if e.out in pulls:
                raise NotImplementedError(f"two islands read {e.out}")
            pulls[e.out] = (readers[0], e)
        for gemms in roles.values():
            if isinstance(c := gemms[-1], str) and c in placements:
                gemms[-1] = next(x for x in low.launches
                                 if any(p == "flag_ptrs" for p in x.kernel.params) and _computes(x, part, c))
        launches += low.launches
        scratch += [v for v in [*part.outputs, *low.scratch] if v not in prog.outputs and v not in scratch]
        done |= {op.out for op in part.ops}
    exchange_ready()
    flag0 = 0
    for index, e in enumerate(exchanges):
        edge = edges[e.out]
        if edge.mode == SEPARATE:
            continue
        made = _merge(prog, e, edge, roles.get(e.out, []), pulls.get(e.out), offsets[e.out], index, flag0)
        launch, replaced, flags = made
        if e.kind == "all_reduce":
            sums[e.out] = e, launch
        flag0 += flags
        if edge.by_tile and e.out not in prog.outputs:
            scratch.append(e.out)
        at = min(next(i for i, x in enumerate(launches) if x is r) for r in replaced)
        late = {v for x in launches[at + 1:] for v in _written(x) if not any(x is r for r in replaced)}
        early = {a for r in replaced for a in r.args} & late
        if early:
            raise NotImplementedError(f"the merged kernel needs {sorted(early)} before they are written")
        launches = [
            launch if i == at else x for i, x in enumerate(launches) if i == at or not any(x is r for r in replaced)
        ]
    _check_shared_range(launches, sums)
    if flag0 > CommRuntime.FLAGS:
        raise NotImplementedError(f"{flag0} readiness flags")
    full = dataclasses.replace(prog, values=values)
    return Lowered(full, launches, [v for v in scratch if v not in prog.outputs], "gfx950", placed, runtime)


def _check_edge(e: Exchange, edge: EdgeConfig, shard: int) -> None:
    if edge.mode == SEPARATE and e.kind != "all_reduce" and shard % 8:
        raise NotImplementedError(f"tlx.ops.{e.kind} moves whole 16-byte slices, not {shard} elements per rank")
    # Every program holds a compute unit until it ends, also one that waits for a peer's tiles. If the programs that move
    # data can fill the GPU, no GEMM tile runs and every rank waits: seen with 32 of them on 40 units, not on 64.
    units = num_sms()
    if edge.mode == PIPELINED and e.kind == "reduce_scatter" and units < max(_MIN_UNITS, 2 * edge.programs):
        raise NotImplementedError(f"{edge.programs} programs that wait for peers need more than {units} compute units")


def _computes(launch: Launch, part: Program, c: str) -> bool:
    op = part.producer(c)
    return [a.removesuffix("_packed") for a in launch.args[:2]] == [op.lhs, op.rhs]


def _written(launch: Launch) -> set[str]:
    if isinstance(launch.kernel, ExternalKernel):
        return set(launch.kernel.outputs)
    params = launch.kernel.params
    # A merged launch passes its epochs before the named parameters.
    args = launch.args[len(launch.args) - len(params):]
    return {a for p, a in zip(params, args) if p.endswith("_out_ptr")}


def _check_shared_range(launches: list[Launch], sums: dict[str, tuple[Exchange, Launch]]) -> None:
    """All-reduces send from one range of the buffer (``_offsets``), so a launch may fill it only after the launch that
    reads the previous contents. ``sums``: each all-reduce and the launch that adds it up."""
    if len(sums) < 2:
        return
    inputs = {e.x for e, _ in sums.values()}
    filled = {v: i for i, x in enumerate(launches) for v in inputs & _written(x)}
    if filled.keys() != inputs:
        raise NotImplementedError("cannot determine when all-reduce inputs are written")
    for e, reader in sums.values():
        last = next(i for i, x in enumerate(launches) if x is reader)
        # A later kernel can still read the original input after the collective returns.
        last = max(last, max((i for i, x in enumerate(launches) if e.x in x.args), default=last))
        clash = [v for v, i in filled.items() if v != e.x and filled[e.x] <= i <= last]
        if clash:
            raise NotImplementedError(f"{clash} would overwrite {e.x} before its all-reduce has read it")


def _chunk(cols: int, warps: int) -> int:
    for vec in (8, 4, 2, 1):
        if cols % (64 * warps * vec) == 0:
            return 64 * warps * vec
    raise NotImplementedError(f"rows of {cols} columns do not split over {warps} waves")


def _row_walk(cols: int, warps: int) -> RowConfig:
    """How a kernel that pulls rows from the peers walks them: 8 waves hold a whole row in registers."""
    if warps == 8 and 1024 <= cols <= 8192 and cols & (cols - 1) == 0:
        return RowConfig("resident", 1, cols, 8)
    return RowConfig("chunked", 1, _chunk(cols, warps), warps, 1)


def _pull(part: Program, e: Exchange, rows: int, cols: int, keep: bool) -> dict[str, Partial]:
    """Rewrite an island that reads a sum over ranks into one that adds up the ranks' parts. The rounded sum stays in
    registers (``keep``) or is one pinned cast that later sweeps read from HBM instead of from the peers."""
    total = f"{e.out}_sum"
    v = part.values[e.out]
    part.values[total] = Value(total, v.axes, torch.float32)
    part.inputs[part.inputs.index(e.out)] = total
    for d in (part.input_layouts, part.tensor_dims, part.input_shapes):
        d[total] = d.pop(e.out)
    part.ops.insert(0, Map(e.out, "cast", (total, ), v.dtype))
    if not keep:
        part.pinned = {e.out}
        part.outputs.append(e.out)
        part.tensor_dims[e.out] = part.tensor_dims[total]
        part.output_shapes[e.out] = part.input_shapes[total]
    return {total: RemotePartial(total, "_rt.buf_ptrs", e.parts, (rows, cols))}


def _separate(e: Exchange, rt: CommRuntime | None, name: str) -> Launch:

    def build() -> object:
        from triton.tlx import ops
        from triton.tlx.ops._catalog import impl_for

        checked = {"reduce_scatter": ops.reduce_scatter, "all_gather": ops.all_gather, "all_reduce": ops.all_reduce}
        direct = None

        def fn(x: torch.Tensor, out_buf: torch.Tensor | None = None) -> tuple[torch.Tensor]:
            nonlocal direct
            if direct is not None:
                return (direct(x, rt, out_buf), )
            # The public op validates its operands; they are the same buffers in every later call.
            y = checked[e.kind](x, rt, out=out_buf)
            direct = impl_for(e.kind, device=x.device)[0]
            return (y, )

        return fn

    kernel = ExternalKernel(name, [e.out], build, realizer=f"tlx.ops.{e.kind}",
                            describe=lambda: f"{name}: tlx.ops.{e.kind}({e.x})", takes_out=True)
    return Launch(kernel, [e.x], (1, ), {})


def _links(prog: Program, parts: Sequence[Island], edges: dict[str, EdgeConfig]) -> dict[str, str]:
    """Values that one GEMM of a pipelined all-gather computes and another one's epilogue reads, as a gated activation
    does. They run in one launch, so tile waits for tile: value -> the name of the producer's flags. No deadlock: within
    a row tile the producer's programs come first."""
    out: dict[str, str] = {}
    for e in prog.exchanges():
        if e.kind == "all_gather" and edges[e.out].mode == PIPELINED:
            sinks = [p.program for p in parts if e.out in p.program.inputs]
            for i, p in enumerate(sinks):
                out.update({v: f"tiles{i}" for v in p.outputs if any(v in q.inputs for q in sinks[i + 1:])})
    return out


def _merge(prog: Program, e: Exchange, edge: EdgeConfig, gemms: list[Launch], pull: tuple | None, offset: int,
           index: int, flag0: int) -> tuple[Launch, list[Launch], int]:
    """The launch that realizes ``e`` together with its neighbors, the launches it replaces, and the flags it uses."""
    rows, mine, cols = _rows_cols(prog, e)
    w = Writer()
    consts: dict[str, int] = {"COMM": edge.programs, "NW": edge.warps}
    replaced = gemms + ([pull[0]] if pull is not None else [])
    gemm = gemms[0] if gemms else None
    params = list(_BARRIER_PARAMS)
    flags = 0
    w(f"count = {_ROLES}.enter(sig_ptrs, counts, rank, {e.parts})")
    if edge.by_tile:
        if gemm is None or cols % _TILE:
            raise NotImplementedError(f"{e.x} is not made of whole tiles of one pipelined GEMM")
        tiles_m, tiles_n = -(-mine // _TILE), cols // _TILE
        flags = tiles_m * tiles_n * e.parts
        params += [("buf_ptrs", "_rt.buf_ptrs"), ("base", f"{offset} + _rt.rank * {mine * cols}"),
                   ("flag_ptrs", "_rt.flag_ptrs"), (f"{e.out}_out_ptr", e.out)]
        w(f"peers = {_ROLES}._peer_bases(buf_ptrs, {e.parts}) + base")
        w(f"flags = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + {flag0}")
        w(f"{_ROLES}.sum_tiles({e.out}_out_ptr, peers, flags, epoch, {mine}, {tiles_m}, {tiles_n}, {e.parts}, COMM, {_TILE}, "
          f"{edge.group_m}, NW)")
    elif e.kind != "all_gather":
        if pull is None:
            raise NotImplementedError(f"no row kernel reads {e.out}")
        launch = pull[0]
        own = launch.kernel
        consts.update(own.constexprs)
        w(f"peers = {_ROLES}._peer_bases(buf_ptrs, {e.parts})")
        params += [("buf_ptrs", "_rt.buf_ptrs"),
                   ("base", f"{offset} + _rt.rank * {mine * cols}" if e.kind == "reduce_scatter" else str(offset))]
        params += [(p, a) for p, a in zip(own.params, launch.args) if a != "_rt.buf_ptrs"]
        if gemm is not None:
            per_row = -(-cols // _TILE) * e.parts
            flags = -(-mine // _TILE) * per_row
            pad = 1 << (per_row - 1).bit_length()
            params += [("flag_ptrs", "_rt.flag_ptrs")]
            w(f"flags = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + {flag0}")
            w("ready = -1")
        with w.block(f"for it in range(pid, {mine}, COMM):"):
            if gemm is not None:
                with w.block(f"if it // {_TILE} != ready:"):
                    w(f"ready = it // {_TILE}")
                    w(f"{_ROLES}.wait_published(flags + ready * {per_row}, epoch, {per_row}, {pad})")
            body = Writer()
            body.lines = ["rows = it + tl.arange(0, BM)", *own.body.lines[1:]]
            if own.body.lines[0] != "rows = tl.program_id(0) * BM + tl.arange(0, BM)":
                raise AssertionError(f"unexpected row kernel: {own.body.lines[0]}")
            w.extend(body)
    else:
        if gemm is None:
            raise NotImplementedError("an all-gather is separate or pipelined with the GEMM that reads it")
        seg = edge.ready_steps * 64
        if cols % seg or _TILE // edge.programs * seg % (512 * edge.warps):
            raise NotImplementedError(f"{edge.programs} programs cannot share pieces of {_TILE} x {seg}")
        flags = -(-mine // _TILE) * (cols // seg)
        params += [("buf_ptrs", "_rt.buf_ptrs"), ("flag_ptrs", "_rt.flag_ptrs"), ("X", e.out)]
        w(f"ready = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + {flag0}")
        w(f"{_ROLES}.pull_shards(X, buf_ptrs, {offset}, ready, rank, {mine}, {cols}, {e.parts}, COMM, {_TILE}, {seg}, NW, {edge.group_m})"
          )
    w(f"{_ROLES}.leave(sig_ptrs, counts, rank, count, {e.parts})")
    name = f"torchtlx_next_{e.kind}{index}"
    roles = [("comm", 0, [p for p, _ in params], consts, w)]
    args = [a for _, a in params]
    names = [f"comm_{p}" for p, _ in params]
    grid, options, checks = edge.programs, {}, []
    if e.kind != "all_gather" and gemm is None:
        grid = min(edge.programs, mine)
    firsts = {}
    for i, gemm in enumerate(gemms):
        k, role = gemm.kernel, f"gemm{i or ''}"
        firsts[f"tiles{i}"] = flag0 + flags
        flags += gemm.grid[0] if len(gemms) > 1 else 0
        roles.append((role, grid, k.params, {**k.constexprs, "COMM": edge.programs, "flag0": flag0, **firsts}, k.body))
        args += gemm.args
        names += [f"{role}_{p}" for p in k.params]
        grid += gemm.grid[0]
        options = k.options
        checks += [c for c in gemm.checks if c not in checks]
        if edge.warps != 8:
            raise NotImplementedError("the roles of one launch have the same number of waves")
    # This rank's rows are here at once: they keep the tiles of all GEMMs busy while the first remote rows arrive.
    tiles_m = -(-mine // _TILE) * e.parts
    per_row = [gemm.grid[0] // tiles_m for gemm in gemms] if len(gemms) > 1 else []
    kernel = RoleKernel(name, names, {}, Writer(), num_warps=edge.warps, options=options, roles=roles, per_row=per_row)
    launch = Launch(kernel, [f"_rt.epochs({index}, {grid})"] + args, (grid, ), {}, checks=checks)
    return launch, replaced, flags


# ---------------------------------------------------------------------------
# Search.


def edge_options(prog: Program, e: Exchange) -> list[EdgeConfig]:
    """What the search measures: the realizations that won somewhere. A plan may name any other ``EdgeConfig``."""
    out = [EdgeConfig()]
    rows, _, cols = _rows_cols(prog, e)
    if e.kind == "all_reduce" and rows <= _ONE_SHOT_ROWS:
        out += [EdgeConfig(EPILOGUE, 256, w) for w in (1, 2, 4, 8) if cols % (64 * w) == 0]
    elif e.kind == "reduce_scatter":
        out += [EdgeConfig(PIPELINED, p, 8, group_m=g, by_tile=True) for p, g in ((32, 4), (16, 4), (32, 1))]
        out += [EdgeConfig(PIPELINED, 32, 8, group_m=4)]
    elif e.kind == "all_gather":
        groups = (1, 4) if rows // e.parts > _TILE else (1, )
        out += [EdgeConfig(PIPELINED, p, 8, group_m=g, ready_steps=8) for g in groups for p in (16, 32)]
        out += [EdgeConfig(PIPELINED, 32, 8, group_m=groups[-1], ready_steps=16)]
    return out


def _agree(x: float, group: object) -> float:
    """The largest ``x`` of any rank; ``x`` without a process group."""
    if group is None:
        return x
    import torch.distributed as dist

    t = torch.tensor(x, dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return t.item()


def together(group: object, make: Callable[[], Any]) -> Any:
    """``make()``, or ``NotImplementedError`` on every rank if it fails on any: a rank that raised alone would leave the
    others in the next collective. A failure while a peer's GPU already waits for this rank is not covered."""
    value = error = None
    try:
        value = make()
    except Exception as e:  # noqa: BLE001  whatever fails, the caller has another way to run the graph
        error = e
    if _agree(float(error is not None), group):
        why = f"{type(error).__name__}: {(str(error).splitlines() or [''])[0][:200]}" if error else "failed on another rank"
        raise NotImplementedError(why) from error
    return value


def bench_ms(fn: Callable[[], object], group: object, runtime: CommRuntime | None = None, calls: int = 12,
             rounds: int = 2, tries: int = 240, strict: bool = False) -> float:
    """``gfx950.bench_ms`` for a call that every rank makes: the slowest rank's median.

    Another client of one GPU (a monitoring daemon) can make its scheduler time-slice, and every rank then waits for
    whole slices of a peer that is not running: stock collectives stall too, for up to 25 s at a time. A round counts
    only if no call of it stalled and, with ``runtime``, if a small collective ran at full speed before and after it: a
    long call hides the slices in its average. Other rounds are measured again after a pause; if none counts, the
    fastest call stands in, or with ``strict`` the time is inf: unknown."""
    import torch.distributed as dist

    block = together(group, lambda: torch.empty(1 << 28, dtype=torch.float32, device="cuda"))

    def device_ms(f: Callable[[], object], n: int) -> list[float]:
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
        for _ in range(16):
            block.fill_(0.0)
        marks[0].record()
        for mark in marks[1:]:
            f()
            mark.record()
        torch.cuda.synchronize()
        return sorted(a.elapsed_time(b) for a, b in zip(marks[1:], marks[2:]))

    def stalled() -> bool:
        return runtime is not None and _agree(statistics.median(device_ms(runtime.probe, 9)), group) > _PROBE_MS

    fn()
    clean: list[float] = []
    dirty: list[float] = []
    for _ in range(tries):
        torch.cuda.synchronize()
        dist.barrier(group)
        burst = stalled()
        times = device_ms(fn, calls)
        burst = burst or stalled() or _agree(times[-2] / times[0], group) > 2.0
        (dirty if burst else clean).append(_agree(times[0] if burst else statistics.median(times), group))
        if len(clean) == rounds:
            break
        if burst:
            time.sleep(0.5)
    return math.inf if strict and not clean else min(clean or dirty)


def build(prog: Program, s: CommStrategy, runtime: CommRuntime, configs: Configs, variant: str = "as-traced",
          inputs: Sequence[torch.Tensor] | None = None) -> Any:
    """The plan of ``s``. With ``inputs`` its kernels are compiled for them now, so that a kernel that cannot be built
    raises here and not between two launches."""
    from .api import ExecutionPlan
    from .emit import compile_kernels, load_plan, render

    lowered = lower_comm(prog, s, runtime, configs)
    order = list(Numerics)
    numerics = max((i.numerics for i in s.islands), key=order.index, default=Numerics.EXACT)
    source = render(lowered)
    module_run = load_plan(lowered, source)
    if inputs is not None:
        compile_kernels(lowered, module_run, inputs)
    token = object()

    def run(*args: torch.Tensor) -> Any:
        if runtime is not None:
            runtime.claim(token)
        return module_run(*args)

    return ExecutionPlan(lowered.program, s, lowered, source, run, numerics, variant, configs=configs)


def _one_owner_is_enough(prog: Program, sharded: Program) -> bool:
    """Whether every op that ``owner_computes`` put on one rank's rows gives those rows on every rank. Inputs may differ
    between ranks, in a later call too, so only what follows from sums and gathers alone counts as equal."""
    # Values that are equal on all ranks, or this rank's rows of one.
    equal: set[str] = set()
    for op in sharded.ops:
        moved = op.out not in prog.values
        if isinstance(op, Exchange):
            if moved or op.kind != "reduce_scatter":
                equal.add(op.out)
        elif all(v in equal for v in op.inputs):
            equal.add(op.out)
        elif moved:
            return False
    return True


def variants(prog: Program) -> list[tuple[str, Program]]:
    """The Program as traced and its all-reduces on their owners' rows, where that needs no promise from the caller."""
    from torch.distributed.distributed_c10d import _resolve_process_group

    found = owner_computes(prog, lambda group: _resolve_process_group(group).rank())
    return [("as-traced", prog)] + [(rw.note, rw.program) for rw in found if _one_owner_is_enough(prog, rw.program)]


def _tune(part: Program, name: str, args: list[torch.Tensor], want: list[torch.Tensor], configs: Configs, stats: Any,
          timings: list, rejections: list, per_unit: int | None, group: object, memo: dict[str, Island]) -> Island:
    """``part`` with the rewrite and strategy its search picks; ``memo`` holds the picks by what an island computes."""
    from .api import measured_tolerances, search
    from .strategy import prepare
    from .strategy import variants as rewrites

    if not part.contracts() and not any(isinstance(op, Reduce) for op in part.ops):
        return Island(part, Strategy({}, {}))
    names, axes = canonical_names(part)
    canonical = rename(part, names, axes)
    key = canonical.pretty() + str((canonical.input_layouts, canonical.tensor_dims, canonical.output_shapes))
    if key not in memo:

        def local() -> tuple[list, list]:
            found = [(label, prepare(p, device_limits()), n) for label, p, n in rewrites(canonical, False, configs)]
            return found, measured_tolerances(canonical, lambda *xs: evaluate(canonical, xs), args, want)

        # An island has no exchanges: no peer waits for this rank inside ``local``.
        options, tols = together(group, local)
        found, why = [], []
        best = search(options, args, want, tols, configs, stats, found, why, per_unit, lambda x: _agree(x, group))
        timings += [(f"{name} {label}", ms) for label, ms in found]
        rejections += [(f"{name} {label}", reason) for label, reason in why]
        if best is None:
            raise NotImplementedError(f"{name}: no candidate compiled, ran and matched the reference")
        memo[key] = Island(best[1].program, best[1].strategy, best[1].variant, best[1].numerics)
    pick = memo[key]
    # Back to this island's names; values a rewrite or the lowering added get names no other island has.
    back = {b: a for a, b in names.items()}
    back.update({n: f"{name}_{n}" for n in pick.program.values if n not in back})
    s = pick.strategy
    if s.modes or s.groups or s.recipes:
        raise AssertionError("an island has one contraction")
    return dataclasses.replace(
        pick, program=rename(pick.program, back, {b: a
                                                  for a, b in axes.items()}),
        strategy=dataclasses.replace(s, configs={back[c]: cfg
                                                 for c, cfg in s.configs.items()},
                                     rows={back.get(c, c): cfg
                                           for c, cfg in s.rows.items()}))


def process_group(prog: Program) -> object:
    from torch.distributed.distributed_c10d import _resolve_process_group

    groups = {e.group for e in prog.exchanges()}
    if len(groups) > 1:
        raise NotImplementedError(f"exchanges over {len(groups)} process groups")
    return _resolve_process_group(groups.pop()) if groups else None


def compile_program(prog: Program, reference: Callable[..., Any], refs: Sequence[torch.Tensor], tols: Sequence[Any],
                    example_inputs: Sequence[torch.Tensor], configs: Configs | None = None,
                    runtime: CommRuntime | None = None, stats: Any = None, per_unit: int | None = None) -> Any:
    """Tune the islands one by one on this rank's own values, then the exchanges on the whole plan, for each of the
    Program's ``variants``. Collective if the Program has exchanges.

    A whole plan is checked on two inputs whose calls are queued back to back: its buffers and flags are reused by every
    call, so a read that is not ordered after the write of the same call returns the previous call's data, which only
    different inputs expose."""
    from .api import CompileStats, _flat, check_outputs, measured_tolerances, run_poisoned

    configs, stats = configs or default_configs(), stats or CompileStats()
    group, programs, owned = process_group(prog), [("as-traced", prog)], None
    if group is not None:
        if any(e.parts not in (2, 4, 8) for e in prog.exchanges()):
            raise NotImplementedError("2, 4 or 8 ranks on one node")
        programs = variants(prog)
        if runtime is None:
            # Only the two-shot all-reduce needs the scratch buffer.
            scratch = any(e.kind == "all_reduce" for _, p in programs for e in p.exchanges())
            runtime = owned = CommRuntime.acquire(max(_offsets(p)[1] for _, p in programs), group, scratch)
    timings: list[tuple[str, float]] = []
    rejections: list[tuple[str, str]] = []
    rolled = [x.roll(1, 0) if x.dim() == 2 else x for x in example_inputs]
    again = _flat(reference(*rolled))
    calls = [(example_inputs, refs, tols), (rolled, again, measured_tolerances(prog, reference, rolled, again))]
    memo: dict[str, Island] = {}

    def attempt(label: str, make: Callable[[], Any]) -> tuple[float, Any]:
        """(time, plan) of one whole plan; every rank takes the same branch, whatever fails on one of them."""

        def check(plan: Any) -> tuple[float, str]:
            worst = check_outputs(run_poisoned(plan, calls[0][0]), *calls[0][1:])
            queue = [calls[1], calls[0], calls[1]]
            for out, (_, want, tols) in zip([plan.run(*args) for args, _, _ in queue], queue):
                worst = max(worst, check_outputs(out, want, tols))
            return worst

        try:
            plan = together(group, make)
            ratio, why = together(group, lambda: check(plan))
            if _agree(ratio, group) > 1:
                raise NotImplementedError(why)
            ms = _bench(plan, example_inputs, group)
        except NotImplementedError as error:
            rejections.append((label, str(error)))
            return math.inf, None
        timings.append((label, ms))
        logger.debug("measured %s: %.4f ms", label, ms)
        return ms, plan

    finalists: list[tuple[str, Any]] = []
    if group is None and row_block.legal(prog):
        from .strategy import prepare
        from .strategy import variants as rewrites

        found: list[tuple[float, str, Any]] = []
        for label, q, numerics in rewrites(prog, False, configs):
            q = prepare(q, device_limits())
            if not row_block.legal(q):
                continue

            def measure(cfg: row_block.BlockConfig, q: Program = q, label: str = label,
                        n: Numerics = numerics) -> float:
                strategy = CommStrategy((Island(q, Strategy({}, block=cfg), label, n), ))
                name = f"[{label}] {cfg}"
                ms, plan = attempt(name, lambda: build(q, strategy, None, configs, label, example_inputs))
                found.append((ms, name, plan))
                return ms

            row_block.tune(q, measure)
        ms, name, plan = min(found, key=lambda x: x[0], default=(math.inf, "", None))
        if plan is not None:
            finalists.append((f"final {name}", plan))
    for label, p in programs:
        given, env = dict(zip(p.signature, example_inputs)), leaf_values(p, example_inputs)
        run_ops(p, p.ops, env)
        picks = []
        try:
            for i, part in enumerate(islands(p)):
                args = [
                    given[v] if v in given else (from_axes(p, v, env[v]) if v in p.outputs else env[v]).contiguous()
                    for v in part.signature
                ]
                want = [from_axes(part, v, env[v]) for v in part.outputs]
                picks.append(
                    _tune(part, f"island{i}", args, want, configs, stats, timings, rejections, per_unit, group, memo))
        except NotImplementedError as error:
            rejections.append((label, str(error)))
            continue
        del env, args, want

        def trial(edges: dict[str, EdgeConfig], p: Program = p, picks: tuple = tuple(picks),
                  label: str = label) -> tuple[float, Any]:
            return attempt(f"[{label}] edges {edges}",
                           lambda: build(p, CommStrategy(picks, dict(edges)), runtime, configs, label, example_inputs))

        edges = {e.out: EdgeConfig() for e in p.exchanges()}
        cur = trial(edges)
        ranked: dict[str, list[EdgeConfig]] = {}
        for sweep in range(2 if len(edges) > 1 else 1):
            # The second sweep retries the best few of each exchange against the others' final picks.
            for e in p.exchanges():
                times = []
                for option in ranked.get(e.out, edge_options(p, e))[:None if sweep == 0 else 3]:
                    if option == edges[e.out]:
                        times.append((cur[0], option))
                        continue
                    found = trial({**edges, e.out: option})
                    times.append((found[0], option))
                    if found[0] < cur[0]:
                        cur, edges = found, {**edges, e.out: option}
                ranked[e.out] = [option for t, option in sorted(times, key=lambda x: x[0]) if t < math.inf]
        if cur[1] is not None:
            finalists.append((f"final [{label}] edges {edges}", cur[1]))
    if not finalists:
        if owned is not None:
            owned.release()
        raise NotImplementedError(f"no plan for the whole Program: {rejections[-1:]}")
    # The variants were timed minutes apart: compare their best plans side by side.
    if len(finalists) > 1:
        rounds = [[_bench(f, example_inputs, group) for _, f in finalists] for _ in range(3)]
        final = [statistics.median(r) for r in zip(*rounds)]
        timings += [(name, ms) for (name, _), ms in zip(finalists, final)]
        plan = finalists[final.index(min(final))][1]
    else:
        plan = finalists[0][1]
    plan.timings, plan.rejections, plan.stats = sorted(timings, key=lambda t: t[1]), rejections, stats
    return plan


def _bench(plan: Any, inputs: Sequence[torch.Tensor], group: object) -> float:
    if group is None:
        return gfx950.bench_ms(lambda: plan.run(*inputs))
    return bench_ms(lambda: plan.run(*inputs), group, plan.lowered.runtime)
