"""Lower a Program plus a strategy to kernels built from reusable fragments.

Fragments are the structural-reuse units lifted from the tlx.ops Blackwell GEMM
(``tlx.ops/kernels/mm/_sm100_core.py``): a TMA producer role, an MMA issuer
role, and an accumulator consumer role. A chain kernel is not a GEMM with
hooks: it instantiates two mainloops and joins them with a transform role that
turns GEMM1's TMEM accumulator into GEMM2's SMEM operand. Roles, channels and
loop nests are composed, not attached.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math

import torch

from ...hw.resources import BLACKWELL_LIMITS, DeviceLimits
from ...hw.target import current_target
from .configs import CompositionRecipe, Configs, Mainloop, Residency, RowDefaults
from .default_configs import DEFAULT, SLAB_RESIDENT_CHAIN, STREAM_CONTRACTION_CHAIN
from .compose import (_DT, OnChip, Operand, Pieces, Role, Seq, bind, compose, instantiate_gemm, linear,
                      replace_operand_source, walk)
from . import gfx950, inductor
from .row_block import BlockConfig, row_block
from .schedule import Channel, ExternalKernel, KernelIR, PlainKernel, Task, Writer
from .partition import Partial, Partition
from .semantic import MX_E4M3_E8M0_32_BLOCKED, Contract, Map, Program, Reduce
from .storage import Buffer, Space
from .tiling import AxisRoles, ChainMode, axis_roles


def num_sms() -> int:
    """The target's SM count as the driver reports it (``tlx.hw.target``; B200's on a host without a GPU)."""
    return current_target().num_sms


def device_limits() -> DeviceLimits:
    """The target's on-chip budgets as the driver reports them; the Blackwell table without a visible GPU. Hopper's
    have no TMEM columns, which selects the register-accumulator lowering (``registers``)."""
    t = current_target()
    if t.is_hopper:
        return DeviceLimits(t.smem_bytes, None)
    return DeviceLimits(t.smem_bytes, t.tmem_columns) if t.has_device and t.tmem_columns else BLACKWELL_LIMITS


_TL = {torch.bfloat16: "tl.bfloat16", torch.float16: "tl.float16", torch.float32: "tl.float32"}


@dataclasses.dataclass(frozen=True)
class GemmConfig:
    block_m: int = 128
    block_n: int = 128
    block_k: int = 64
    stages: int = 3
    # STREAM consumers: output n-tiles one program owns; their accumulators share TMEM.
    n_per_program: int = 1
    # Persistent single GEMMs: TMEM accumulator ring depth and epilogue column slices.
    acc_buffers: int = 2
    epi_slices: int = 1
    # Load [m, n] epilogue inputs through a TMA producer role instead of pointer loads.
    prefetch_epilogue: bool = True
    # "own": fragments emitted here; "tlx_ops": tlx.ops' static producer and MMA roles, called verbatim.
    mainloop: str = "own"
    # CTA pair (tlx_ops mainloop only): one cta_group::2 MMA over 2 * block_m rows.
    num_ctas: int = 1
    # Tile swizzle group along m (0: min(8, m tiles)); larger groups keep each B tile hot in L2 across more m tiles.
    group_m: int = 0
    # TMA producer replicas ("own" mainloop): replica r fills the ring slots with sequence index % producers == r.
    producers: int = 1
    # Launch register cap per thread (0: compiler default).
    maxnreg: int = 0
    # TMA output stores: "ring" stages through two SMEM buffers; "desc" stores registers via the descriptor.
    epilogue_store: str = "ring"
    # Warps of the epilogue (the default task, so the launch's): more warps hide the latency of long pointwise
    # chains (erf, exp) on the accumulator.
    epi_warps: int = 4
    # STREAM: split the bound axis H across this many programs per row block; fp32 partials of GEMM2's
    # accumulator and of the row reductions are combined by a second kernel that runs the deferred epilogue.
    h_splits: int = 1
    # The tile covers the whole n axis, so full-row reductions over it complete in this epilogue (one sweep
    # of the TMEM accumulator per reduction level) instead of in a row kernel. Needs a single n tile.
    row_epilogue: bool = False
    # Partition K across this many programs per output tile (tlx.ops' SPLIT_K roles). Each writes its fp32
    # partial accumulator to a workspace; the row kernel that follows sums them in a fixed order before
    # running the whole epilogue (bias once, the rounding point, any reduction).
    split_k: int = 1
    # Row epilogue over a cluster of this many CTAs along n (CTA rank = n tile): each reduction level
    # exchanges per-row partials over DSMEM. tlx.ops roles, single-CTA MMA only.
    reduce_ctas: int = 1
    # Register accumulators only: compute the transpose B^T @ A^T (n takes the 64-row pieces), and add up the A
    # operand's sum over a split K from the tiles the MMA reads (``registers.OperandSum``).
    swap: bool = False
    operand_sum: bool = False
    # ... apply the maps that produce the A operand to its SMEM tiles (``registers.OperandMap``) instead of reading
    # it from HBM, and run this many programs per SM (each with its share of the registers and of SMEM).
    map_a: bool = False
    programs_per_sm: int = 1


@dataclasses.dataclass(frozen=True)
class Strategy:
    configs: dict[str, GemmConfig]
    modes: dict[tuple[str, str], ChainMode] = dataclasses.field(default_factory=dict)
    # STREAM only: ring depths of GEMM1's accumulator and of the hidden tile.
    acc1_depth: int = 1
    hidden_depth: int = 1
    # Programmatic dependent launch between consecutive kernels.
    pdl: bool = True
    # Row kernels, keyed by the contraction they follow.
    rows: dict[str, "RowConfig"] = dataclasses.field(default_factory=dict)
    note: str = ""
    # STREAM kernels: "derived" composes the roles from GEMM instances (``stream_compose``); "reference" wires
    # them by hand (``stream_chain``), kept for regression tests and comparison.
    stream_impl: str = "derived"
    # Single-CTA SLAB kernels: "derived" (``slab_compose``) or the hand-wired "reference" (``slab_chain``).
    slab_impl: str = "derived"
    # CTA-pair SLAB kernels: "derived" (``pair_slab_compose``) or the hand-wired "reference" (``pair_slab_chain``).
    pair_slab_impl: str = "derived"
    # The composition recipe per streamed edge (``configs.CompositionRecipe.id``); absent: the first STREAM
    # recipe of the Configs used to lower.
    recipes: dict[tuple[str, str], str] = dataclasses.field(default_factory=dict)
    # Register accumulators only: contractions that share an operand and run in one kernel, under one config.
    groups: tuple[tuple[str, ...], ...] = ()
    # gfx950: the whole Program as one kernel over blocks of rows (``row_block``); nothing else here applies then.
    block: BlockConfig | None = None


@dataclasses.dataclass
class Launch:
    kernel: KernelIR
    # Host expression per kernel param, in ``kernel.params`` order.
    args: list[str]
    grid: tuple[int, ...]
    # Descriptor param -> (tensor value, block shape in tensor dim order).
    descriptors: dict[str, tuple[str, list[int]]]
    # The partitioned domain whose partials this launch writes (split-K, H split); None if it writes whole values.
    partition: Partition | None = None
    # The partials this launch combines (it is a partition's combine kernel).
    combines: tuple[Partial, ...] = ()
    # Device scratch the launch needs, allocated per call on the caller's stream: name -> (numel, dtype, zeroed).
    # Per-call allocation gives each invocation its own copy, so concurrent calls on different streams never share.
    workspaces: dict[str, tuple[int, str, bool]] = dataclasses.field(default_factory=dict)
    # Workspaces another launch wrote that this one reads: name -> (full passes over it, bytes per pass).
    workspace_reads: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    # Descriptor param -> host expression of the tensor it describes, when that is a view of the value (the
    # 5-D atom view of blocked scales); absent: the value itself.
    desc_views: dict[str, str] = dataclasses.field(default_factory=dict)
    # Bytes per MMA operand element (1 for FP8 data), for the cost model.
    operand_bytes: int = 2
    # Host statements run before the launch (operand checks beyond the traced shapes and dtypes).
    checks: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Lowered:
    program: Program
    launches: list[Launch]
    # Internal values written to HBM between kernels, allocated in value-axis order.
    scratch: list[str]
    # The arch the kernels are specialized to ("sm100", "sm90" or "gfx950"): it selects the emitted roles and the guard.
    arch: str = "sm100"
    # Values that live in a buffer the plan's runtime owns: value -> host expression.
    placed: dict[str, str] = dataclasses.field(default_factory=dict)
    # ``_rt`` in the launcher (``comm.CommRuntime``).
    runtime: object = None


# ---------------------------------------------------------------------------
# Regions: the pointwise ops a contraction's accumulator flows through.


def nearest_contracts(prog: Program) -> dict[str, frozenset[str]]:
    near: dict[str, frozenset[str]] = {n: frozenset() for n in prog.inputs}
    for op in prog.ops:
        if isinstance(op, Contract):
            near[op.out] = frozenset({op.out})
        else:
            near[op.out] = frozenset().union(*(near[i] for i in op.inputs))
    return near


def reduced(prog: Program) -> set[str]:
    """Values that depend on a reduction: no tile can recompute them, so they come from HBM."""
    out: set[str] = set()
    for op in prog.ops:
        if isinstance(op, Reduce) or op.out in prog.pinned or any(i in out for i in op.inputs):
            out.add(op.out)
    return out


def _tile_local(prog: Program, c: str, op: Reduce) -> bool:
    """A reduction over ``c``'s n axis of an [m, n] value: complete in one tile when the tile covers n."""
    contract = next((k for k in prog.contracts() if k.out == c), None)
    if contract is None:
        return False
    try:
        r = axis_roles(prog, contract)
    except NotImplementedError:
        return False
    return not r.batch and op.axes == (r.n, ) and set(prog.values[op.x].axes) <= {r.m, r.n}


def deferred(prog: Program, c: str, full_row: bool = False, split: bool = False) -> set[str]:
    """Ops fed by ``c`` that a tile epilogue cannot run: a reduction the tile does not complete, and
    everything after it. With ``full_row`` (one tile covers the n axis) a reduction over n completes in the
    tile, so where a reduction becomes an execution boundary depends on the tile, not only on the Program.

    Maps that only feed deferred ops move with them, so the epilogue stores the values just before
    the cut (often a public output) instead of an upcast copy. With ``split`` (K partitioned) the tile holds
    only a partial sum, so every op fed by ``c`` defers.
    """
    near = nearest_contracts(prog)
    if split:
        return {op.out for op in prog.ops if not isinstance(op, Contract) and c in near[op.out]}
    out: set[str] = set()
    for op in prog.ops:
        if isinstance(op, Contract) or c not in near[op.out]:
            continue
        cut = isinstance(op, Reduce) and not (full_row and near[op.out] == {c} and _tile_local(prog, c, op))
        if cut or any(i in out for i in op.inputs):
            out.add(op.out)
    for op in reversed(prog.ops):
        users = prog.users(op.out)
        # A narrowing cast stays: cutting after it stores fewer bytes.
        narrowing = isinstance(op, Map) and op.fn == "cast" and \
            op.dtype.itemsize < prog.values[op.args[0]].dtype.itemsize
        # Maps that combine ``c`` with other contractions run in a row kernel; the maps feeding only them move too.
        if (isinstance(op, Map) and near[op.out] == {c} and op.out not in out and op.out not in prog.outputs
                and not narrowing and users
                and all(u.out in out or (not isinstance(u, Contract) and near[u.out] > near[op.out]) for u in users)):
            out.add(op.out)
    return out


def region(prog: Program, c: str, full_row: bool = False, split: bool = False,
           riders: bool = False) -> list[Map | Reduce]:
    """Ops fed by ``c`` and no other contraction, plus the input-only maps they use; deferred ops excluded.
    Reductions appear only with ``full_row`` (see ``deferred``). With ``riders`` (a single-GEMM epilogue), also
    the operands that ride it (``epilogue_riders``)."""
    near = nearest_contracts(prog)
    late = deferred(prog, c, full_row, split)
    fixed = reduced(prog)
    need = {op.out for op in prog.ops if isinstance(op, (Map, Reduce)) and near[op.out] == {c} and op.out not in late}
    if riders and not (full_row or split):
        need.update(epilogue_riders(prog, c))
    for op in reversed(prog.ops):
        if op.out in need:
            need.update(i for i in op.inputs
                        if isinstance(prog.producer(i), Map) and not near[i] and (i not in fixed or i in prog.remat))
    return [op for op in prog.ops if op.out in need]


def _riders(prog: Program) -> dict[str, str]:
    """Input-only contraction operands over a contraction ``c``'s output axes that reuse maps of ``c``'s epilogue
    and are read only by later contractions: rider -> ``c``, the first such contraction. E.g. GELU(h), the dW
    operand, beside the GELU'(h) epilogue of the dgelu GEMM."""
    # Memoized per op list (``region`` asks on every call); the memo keeps the ops alive, so ids stay unique.
    memo = prog.__dict__.get("_riders_memo")
    if memo is not None and len(memo[0]) == len(prog.ops) and all(a is b for a, b in zip(memo[0], prog.ops)):
        return memo[1]
    near, fixed = nearest_contracts(prog), reduced(prog)
    order = [k.out for k in prog.contracts()]
    out: dict[str, str] = {}
    for i, c in enumerate(order):
        free = {op.out for op in region(prog, c) if not near[op.out]}
        for op in prog.ops:
            v = op.out
            if (not isinstance(op, Map) or v in out or v in free or near[v] or v in fixed or v in prog.outputs
                    or set(prog.values[v].axes) != set(prog.values[c].axes)):
                continue
            users = prog.users(v)
            if users and all(isinstance(u, Contract) and order.index(u.out) > i for u in users) and \
                    {o.out for o in _with_free_maps(prog, [op], near)} & free:
                out[v] = c
    prog.__dict__["_riders_memo"] = (list(prog.ops), out)
    return out


def epilogue_riders(prog: Program, c: str) -> list[str]:
    return [v for v, k in _riders(prog).items() if k == c]


def region_sinks(prog: Program, c: str, ops: list[Map]) -> list[str]:
    """Values that leave the region: outputs, and operands of ops outside it."""
    inside = [c] + [op.out for op in ops]
    return [v for v in inside if v in prog.outputs or any(u.out not in inside for u in prog.users(v))]


@dataclasses.dataclass(frozen=True)
class StreamPartition:
    """Ops of a streamed GEMM pair, by the role and phase that runs them."""

    tile: list[Map]  # per streamed bound-axis tile, in the transform role
    reduces: list[Reduce]  # accumulated across tiles over the bound axis
    post: list[Map]  # after the last tile, on row vectors
    epilogue: list[Map]  # on GEMM2's output tiles
    rows: list[str]  # row vectors the transform hands to the epilogue

    @property
    def ops(self) -> list:
        return self.tile + self.reduces + self.post + self.epilogue


def _with_free_maps(prog: Program, ops: list, near: dict[str, frozenset[str]]) -> list:
    """``ops`` plus the input-only maps they use; values that follow a reduction are not free."""
    need = {op.out for op in ops}
    fixed = reduced(prog)
    for op in reversed(prog.ops):
        if op.out in need:
            need.update(i for i in op.inputs
                        if isinstance(prog.producer(i), Map) and not near[i] and (i not in fixed or i in prog.remat))
    return [op for op in prog.ops if op.out in need]


def _axis_groups(prog: Program, ops: list) -> list[list]:
    """``ops`` split into independent dataflow components, merged when they walk the same axes: one row kernel
    each (e.g. a prologue norm and an unrelated weight cast cannot share one [m, n] walk)."""
    parent = {op.out: op.out for op in ops}

    def find(v: str) -> str:
        while parent[v] != v:
            v = parent[v]
        return v

    for op in ops:
        for i in op.inputs:
            if i in parent:
                parent[find(i)] = find(op.out)
    axes: dict[str, set[str]] = {}
    for op in ops:
        axes.setdefault(find(op.out), set()).update(a for v in (op.out, *op.inputs) for a in prog.values[v].axes)
    key = {root: frozenset(a) for root, a in axes.items()}
    groups: dict[frozenset[str], list] = {}
    for op in ops:
        groups.setdefault(key[find(op.out)], []).append(op)
    return [part for g in groups.values() for part in _split_reduced_axes(g)]


def _split_reduced_axes(ops: list) -> list[list]:
    """A row kernel reduces one axis: reductions over another axis, and what follows them, run in a later row
    kernel that reads the earlier one's stored values."""
    axes = [op.axes for op in ops if isinstance(op, Reduce)]
    if len(set(axes)) <= 1:
        return [ops]
    later: set[str] = set()
    for op in ops:
        if (isinstance(op, Reduce) and op.axes != axes[0]) or any(i in later for i in op.inputs):
            later.add(op.out)
    first = [op for op in ops if op.out not in later]
    return [first, *_split_reduced_axes([op for op in ops if op.out in later])]


def stream_partition(prog: Program, c1: Contract, c2: Contract) -> StreamPartition:
    near = nearest_contracts(prog)
    r1 = axis_roles(prog, c1)
    group = {c1.out, c2.out}
    xops = [op for op in prog.ops if not isinstance(op, Contract) and near[op.out] == {c1.out}]
    eops = [op for op in prog.ops if not isinstance(op, Contract) and c2.out in near[op.out] and near[op.out] <= group]
    reduces = [op for op in xops if isinstance(op, Reduce)]
    for r in reduces:
        if r.axes != (r1.n, ) or r.fn not in ("sum", "mean") or prog.values[r.x].axes != (r1.m, r1.n):
            raise NotImplementedError(f"STREAM reduces {r.fn} over the bound axis of [m, bound] tiles only")
    post: set[str] = {r.out for r in reduces}
    for op in xops:
        if any(i in post for i in op.inputs):
            post.add(op.out)
    tile = _with_free_maps(prog, [op for op in xops if op.out not in post], near)
    late = [op for op in xops if op.out in post and isinstance(op, Map)]
    late = [op for op in _with_free_maps(prog, late, near) if op not in tile]
    for op in late:
        if not set(prog.values[op.out].axes) <= {r1.m}:
            raise NotImplementedError("a value needing a full-row statistic feeds a tile: needs SLAB")
    if c2.lhs in post or c2.lhs not in {op.out for op in tile}:
        raise NotImplementedError("GEMM2's lhs must be a per-tile value of GEMM1's epilogue")
    epilogue = [op for op in _with_free_maps(prog, eops, near) if op not in tile and op not in late]
    rows = [v for v in post if any(v in op.inputs for op in epilogue)]
    return StreamPartition([op for op in tile if isinstance(op, Map)], reduces, late, epilogue,
                           sorted(rows, key=[o.out for o in prog.ops].index))


_BINARY = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_UNARY = {
    "rsqrt": "tl.rsqrt({})",
    "sqrt": "tl.sqrt({})",
    "sigmoid": "tl.sigmoid({})",
    "relu": "tl.maximum({}, 0.0)",
    "neg": "-({})",
    "exp": "tl.exp({})",
    "erf": "tl.math.erf({})",
    "silu": "(({0}) * tl.sigmoid({0}))",
    "sigmoid_approx": "_sigmoid_approx({})",
    "gelu_fast": "_amd.gelu(({}).to(tl.float32))",
    "gelu_grad_fast": "_amd.gelu_grad(({}).to(tl.float32))",
    "silu_fast": "_amd.silu(({}).to(tl.float32))",
    "sigmoid_fast": "_amd.sigmoid(({}).to(tl.float32))",
    "silu_approx": "(({0}) * _sigmoid_approx({0}))",
}


class TileContext:
    """Code for values on one output tile; ``rows``/``cols`` index its m and n axes."""

    def __init__(self, prog: Program, roles: AxisRoles, w: Writer, env: dict[str, str], hbm: set[str]):
        self.prog, self.roles, self.w, self.env, self.hbm = prog, roles, w, env, hbm
        # Pointer loads/stores indexed by rows: unsafe on padded (2-CTA) row tiles.
        self.row_pointer_io = False
        # [BN] predicate for tiles padded past the n extent (row kernels).
        self.col_mask: str | None = None
        # [BM] predicate for tiles past the m extent (ragged MXFP8 rows).
        self.row_mask: str | None = None
        # Register layout of full [m, n] loads and stores (None: the compiler's choice).
        self.layout: str | None = None
        # Cache modifier of a value's stores (AMD: ".wt" before a flag tells a peer that the tile is in memory).
        self.cache: dict[str, str] = {}
        # Values read as the combine of their partials: value -> (kernel pointer, partial).
        self.partials: dict[str, tuple[str, Partial]] = {}
        # Partials this context loaded; one load is one pass over every split's workspace slice it covers.
        self.partial_loads: list[str] = []

    def _mask(self, axes: tuple[str, ...], tile: bool = False) -> str:
        """``tile``: the access is on the 2-D tile even for a 1-D value (a row or column vector store)."""
        masks = ((self.row_mask, self.roles.m, "[:, None]"), (self.col_mask, self.roles.n, "[None, :]"))
        terms = [p + (x if tile or len(axes) == 2 else "") for p, a, x in masks if p is not None and a in axes]
        return f", mask={' & '.join(terms)}" if terms else ""

    def _index(self, axes: tuple[str, ...], stride: str) -> str:
        self.row_pointer_io |= self.roles.m in axes
        if not set(axes) <= {self.roles.m, self.roles.n}:
            raise NotImplementedError(f"tile operand with axes {axes} beyond the tile")
        if len(axes) == 1:
            return f"{'rows' if axes[0] == self.roles.m else 'cols'} * {stride}0"
        # Past 2**31 elements an offset, and either of its terms, can overflow 32 bits.
        wide = ".to(tl.int64)" if math.prod(self.prog.axes[a] for a in axes) >= 2**31 else ""
        return " + ".join(f"{'rows[:, None]' if a == self.roles.m else 'cols[None, :]'}{wide} * {stride}{i}"
                          for i, a in enumerate(axes))

    def load(self, name: str) -> str:
        axes = self.prog.values[name].axes
        if name in self.partials:
            ptr, partial = self.partials[name]
            self.env[name] = partial.combined(self.w, ptr, f"in_{name}", self._mask(axes))
            self.partial_loads.append(name)
            return self.env[name]
        self.hbm.add(name)
        mask = self._mask(axes)
        expr = f"tl.load({name}_ptr + {self._index(axes, f'{name}_s') if axes else '0'}{mask}{', other=0.0' if mask else ''})"
        if len(axes) == 1:
            expr += "[:, None]" if axes[0] == self.roles.m else "[None, :]"
        elif len(axes) == 2 and self.layout and self.prog.values[name].dtype.itemsize == 2:
            expr = f"tlx.require_layout({expr}, {self.layout})"
        self.w(f"in_{name} = {expr}")
        self.env[name] = f"in_{name}"
        return self.env[name]

    def ref(self, a: str | int | float | bool) -> str:
        if not isinstance(a, str):
            return repr(a)
        if a in self.env:
            return self.env[a]
        if a in self.prog.input_layouts or a in self.partials:
            return self.load(a)
        raise NotImplementedError(f"value {a} is not available on this tile")

    def emit(self, ops: list[Map]) -> None:
        for op in ops:
            args = [self.ref(a) for a in op.args]
            out_dtype = self.prog.values[op.out].dtype
            # ATen's elementwise contract on 16-bit values: compute in fp32, round the result once.
            narrow = op.fn != "cast" and out_dtype in (torch.bfloat16, torch.float16)
            if narrow:
                args = [f"({a}).to(tl.float32)" if isinstance(x, str) else a for a, x in zip(args, op.args)]
            if op.fn == "cast":
                expr = f"{args[0]}.to({_TL[op.dtype]})"
            elif op.fn in _BINARY:
                expr = f"({args[0]}) {_BINARY[op.fn]} ({args[1]})"
            elif op.fn == "max":
                expr = f"tl.maximum({args[0]}, {args[1]})"
            elif op.fn in _UNARY:
                expr = _UNARY[op.fn].format(args[0])
            else:
                raise NotImplementedError(f"pointwise fn {op.fn}")
            if narrow:
                expr = f"({expr}).to({_TL[out_dtype]})"
            self.w(f"t_{op.out} = {expr}")
            self.env[op.out] = f"t_{op.out}"

    def store(self, name: str) -> None:
        axes = self.prog.values[name].axes
        ptr = f"{name}_out_ptr + {self._index(axes, f'{name}_out_s')}"
        if name in self.prog.row_splits:
            ptr += f" + (rows // {self.prog.row_splits[name]}).to(tl.int64)[:, None] * {name}_out_gap"
        if len(axes) == 1:
            # Tile values are 2-D: a row vector is [BM, 1], a column vector [1, BN].
            ptr = f"({ptr})" + ("[:, None]" if axes[0] == self.roles.m else "[None, :]")
        value = self.env[name]
        if len(axes) == 2 and self.layout and self.prog.values[name].dtype.itemsize == 2:
            value = f"tlx.require_layout({value}, {self.layout})"
        cache = f", cache_modifier={self.cache[name]!r}" if name in self.cache else ""
        self.w(f"tl.store({ptr}, {value}{self._mask(axes, tile=True)}{cache})")


def _ptr_params(prog: Program, names: list[str], suffix: str = "") -> tuple[list[str], list[str]]:
    params, args = [], []
    for n in names:
        params.append(f"{n}{suffix}_ptr")
        args.append(n)
        dims = prog.tensor_dims.get(n, tuple(range(len(prog.values[n].axes))))
        for i, d in enumerate(dims):
            params.append(f"{n}{suffix}_s{i}")
            args.append(f"{n}.stride({d})")
        if suffix and n in prog.row_splits:
            params.append(f"{n}{suffix}_gap")
            args.append(f"{n}_gap")
    return params, args


def _check_divisible(prog: Program, roles: AxisRoles, block: dict[str, int], extra: dict[str, int]) -> None:
    for a, b in block.items():
        if prog.axes[a] % (b * extra.get(a, 1)):
            raise NotImplementedError(f"axis {a}={prog.axes[a]} is not a multiple of {b * extra.get(a, 1)}")


# ---------------------------------------------------------------------------
# Kernels.


def _tma_storable(prog: Program, v: str, roles: AxisRoles) -> bool:
    axes = prog.values[v].axes
    dims = prog.tensor_dims.get(v, tuple(range(len(axes))))
    return (axes == roles.batch + (roles.m, roles.n) and dims == tuple(range(len(axes)))
            and prog.values[v].dtype.itemsize == 2)


def _prefetchable(prog: Program, ops: list[Map], roles: AxisRoles) -> list[str]:
    """Region inputs that are full [m, n] tiles and TMA-loadable."""
    used = {a for op in ops for a in op.inputs}
    return [v for v in prog.inputs if v in used and _tma_storable(prog, v, roles)]


def _reduction_levels(ops: list) -> tuple[dict[str, int], dict[str, int]]:
    """(level of each reduction, number of reduction levels each value waits for). A level-L reduction's
    input depends on L earlier levels: LayerNorm's mean is level 0, its variance level 1."""
    level: dict[str, int] = {}
    after: dict[str, int] = {}
    for op in ops:
        dep = max((after.get(i, 0) for i in op.inputs), default=0)
        if isinstance(op, Reduce):
            level[op.out] = dep
            after[op.out] = dep + 1
        else:
            after[op.out] = dep
    return level, after


def _map_closure(ops: list, targets: list[str], have: set[str]) -> list[Map]:
    """The maps of ``ops`` that compute ``targets`` from values in ``have`` or loaded ones, in order."""
    need = set(targets)
    for op in reversed(ops):
        if op.out in need and op.out not in have and isinstance(op, Map):
            need.update(op.inputs)
    return [op for op in ops if isinstance(op, Map) and op.out in need and op.out not in have]


def _sliced_epilogue(task: Task, prog: Program, roles: AxisRoles, c: str, stored: list[str], hbm: set[str],
                     acc_view: str, row0: str, col0: str, bm: int, sw: int, slices: int, seq: str, smem: list[Buffer],
                     descs: dict[str, tuple[str, list[int]]], prefetch: Channel | None = None,
                     acc: tuple[Channel, str] | None = None, batch: tuple[str, ...] = (),
                     stage_alias: Buffer | None = None, desc_store: bool = False, full_row: bool = False,
                     cluster: int = 1, row_mask: bool = False, riders: bool = False) -> TileContext:
    """TMEM accumulator -> ``slices`` column slices -> pointwise region -> stores.

    Outputs laid out [m, n] go out through two alternating SMEM buffers and TMA
    stores (tlx.ops ``_store_acc_slices``); others use pointer stores. Tile
    inputs in ``prefetch`` arrive in SMEM from a producer role.

    With ``full_row`` the tile covers the n axis, and the region may hold reductions over it: each
    reduction level first sweeps the accumulator's slices (TMEM is read again, nothing is released), then
    the last sweep computes, stores and releases as above. Row vectors are stored once per tile.

    With ``cluster`` > 1 the row spans that many CTAs (rank ``reduce_rank`` holds n tile ``reduce_rank``): after
    each level's sweep every CTA sends its per-row partials to every peer over DSMEM and sums all of them in rank
    order, so the cluster agrees bitwise. Exchange ``xc`` uses bank and barrier ``xc % 2``: a peer can refill a
    bank only after this CTA's next exchange, which it issues after reading the bank. Rank 0 stores row vectors.
    ``row_mask`` predicates row-indexed pointer accesses on ``rows < M`` (ragged tiles).
    """
    w = task.body
    ops = region(prog, c, full_row, riders=riders)
    sinks = [v for v in region_sinks(prog, c, ops) if v in stored]
    rows_env: dict[str, str] = {}
    reduces = [op for op in ops if isinstance(op, Reduce)]
    if reduces and prefetch is not None:
        raise NotImplementedError("a reducing epilogue sweeps its slices more than once; prefetched inputs are not")
    row_sinks = [v for v in sinks if roles.n not in prog.values[v].axes] if reduces else []
    sinks = [v for v in sinks if v not in row_sinks]
    tma = [v for v in sinks if _tma_storable(prog, v, roles)]
    for v in tma:
        dt = _DT[prog.values[v].dtype]
        descs[f"{v}_desc"] = (v, [1] * len(batch) + [bm, sw])
        if desc_store:
            continue
        alias = None
        if stage_alias is not None and len(tma) == 1 and stage_alias.shape == (bm, sw) and stage_alias.dtype == dt:
            alias = stage_alias.name
        buf = Buffer(f"{v}_cs", (bm, sw), dt, Space.SMEM, stage_alias.depth if alias else 2, alias=alias)
        if buf not in smem:
            smem.append(buf)
    lead = "".join(f"{b}, " for b in batch)

    def tile_ctx(env: dict[str, str]) -> TileContext:
        t = TileContext(prog, roles, w, env, hbm)
        t.row_mask = "rmask" if row_mask else None
        return t

    w(f"rows = {row0} + tl.arange(0, {bm})")
    if row_mask:
        w(f"rmask = rows < {prog.axes[roles.m]}")
    level, after = _reduction_levels(ops)
    for lv in range(max(level.values(), default=-1) + 1):
        now = [op for op in reduces if level[op.out] == lv]
        for op in now:
            w(f"red_{op.out} = tl.zeros([{bm}, 1], tl.float32)")
        with w.block(f"for s in tl.static_range({slices}):"):
            w(f"acc = tlx.local_load(tlx.local_slice({acc_view}, [0, s * {sw}], [{bm}, {sw}]))")
            w(f"cols = {col0} + s * {sw} + tl.arange(0, {sw})")
            ctx = tile_ctx({c: "acc", **rows_env})
            ctx.emit(_map_closure(ops, [op.x for op in now], set(rows_env)))
            for op in now:
                w(f"red_{op.out} += tl.sum(({ctx.ref(op.x)}).to(tl.float32), axis=1)[:, None]")
        if cluster > 1:
            _exchange_partials(w, [f"red_{op.out}" for op in now], [reduces.index(op) for op in now], len(reduces),
                               cluster, bm)
        for op in now:
            mean = f" / {prog.axes[roles.n]}.0" if op.fn == "mean" else ""
            w(f"t_{op.out} = (red_{op.out}{mean}).to({_TL[prog.values[op.out].dtype]})")
            rows_env[op.out] = f"t_{op.out}"
        rctx = tile_ctx(rows_env)
        rctx.emit([
            op for op in ops if isinstance(op, Map) and op.out not in rows_env
            and roles.n not in prog.values[op.out].axes and after[op.out] <= lv + 1
        ])
    with w.block("if reduce_rank == 0:") if cluster > 1 and row_sinks else contextlib.nullcontext():
        for v in row_sinks:
            tile_ctx(rows_env).store(v)
    tile_ops = _map_closure(ops, sinks + [c], set(rows_env)) if reduces else ops
    with w.block(f"for s in tl.static_range({slices}):"):
        w(f"acc = tlx.local_load(tlx.local_slice({acc_view}, [0, s * {sw}], [{bm}, {sw}]))")
        if acc is not None:
            acc[0].release(w, acc[1])
        w(f"cols = {col0} + s * {sw} + tl.arange(0, {sw})")
        ctx = tile_ctx({c: "acc", **rows_env})
        if prefetch is not None:
            eb = prefetch.wait(w, f"{seq} * {slices} + s")
            for buf in prefetch.buffers:
                v = buf.name[:-len("_es")]
                w(f"in_{v} = tlx.local_load({buf.name}[{eb}])")
                ctx.env[v] = f"in_{v}"
            prefetch.release(w, eb)
        ctx.emit(tile_ops)
        for v in sinks:
            if v in tma and desc_store:
                # Store from registers through the descriptor; the compiler stages and orders the TMA store.
                w(f"{v}_desc.store([{lead}{row0}, {col0} + s * {sw}], {ctx.env[v]})")
            elif v in tma:
                w(f"cs = ({seq} * {slices} + s) % 2")
                w("tlx.async_descriptor_store_wait(1)")
                w(f"tlx.local_store({v}_cs[cs], {ctx.env[v]})")
                # Lifetime-driven L2 policy: a value a later kernel re-reads stays; a final output streams out.
                ev = "evict_first" if v in prog.outputs else "evict_last"
                w(f"tlx.async_descriptor_store({v}_desc, {v}_cs[cs], [{lead}{row0}, {col0} + s * {sw}], "
                  f'eviction_policy="{ev}")')
            else:
                ctx.store(v)
    return ctx


def _region_reduces(prog: Program, c: str) -> list[Reduce]:
    return [op for op in region(prog, c, True) if isinstance(op, Reduce)]


def _exchange_partials(w: Writer, parts: list[str], slots: list[int], num_slots: int, cluster: int, bm: int) -> None:
    """All-to-all of per-row fp32 partials ([BM, 1] each) across the reduction cluster; see ``_sliced_epilogue``.
    ``red_buf[(bank * num_slots + slot) * cluster + rank]`` holds rank's partial of one reduction."""
    w("xb = xc % 2")
    w(f"tlx.barrier_expect_bytes(red_bars[xb], {len(parts) * (cluster - 1) * bm * 4})")
    dst = [f"red_buf[(xb * {num_slots} + {j}) * {cluster} + reduce_rank]" for j in slots]
    for d, p in zip(dst, parts):
        w(f"tlx.local_store({d}, {p})")
    with w.block(f"for i in tl.static_range({cluster}):"):
        with w.block("if i != reduce_rank:"):
            for d, p in zip(dst, parts):
                w(f"tlx.async_remote_shmem_store({d}, {p}, i, red_bars[xb])")
    w("tlx.barrier_wait(red_bars[xb], (xc // 2) & 1)")
    w("xc += 1")
    for j, p in zip(slots, parts):
        base = f"(xb * {num_slots} + {j}) * {cluster}"
        w(f"{p} = " + " + ".join(f"tlx.local_load(red_buf[{base} + {i}])" for i in range(cluster)))


def _partial_epilogue(w: Writer, prog: Program, r: AxisRoles, tmem: Channel, slot: str, cfg: GemmConfig, sw: int,
                      partial: Partial) -> TileContext:
    """Split-K: the tile's fp32 partial accumulator goes to ``part_ptr[split]`` ([splits, m, n]), slice by slice."""
    w("rows = row0 + tl.arange(0, BM)")
    with w.block(f"for s in tl.static_range({cfg.epi_slices}):"):
        w(f"acc = tlx.local_load(tlx.local_slice(tmem_buffers[{slot}], [0, s * {sw}], [BM, {sw}]))")
        tmem.release(w, slot)
        w(f"cols = col0 + s * {sw} + tl.arange(0, {sw})")
        partial.store(w, "part_ptr", "split", "acc", ("M", "N"))
    return TileContext(prog, r, w, {}, set())


def _check_row_epilogue(prog: Program, r: AxisRoles, cfg: GemmConfig) -> None:
    if not cfg.row_epilogue:
        if cfg.reduce_ctas != 1:
            raise NotImplementedError("a reduction cluster serves a row epilogue only")
        return
    if cfg.block_n * cfg.reduce_ctas != prog.axes[r.n] or r.batch:
        raise NotImplementedError(f"a row epilogue needs its n tiles ({cfg.reduce_ctas} x {cfg.block_n}) to cover "
                                  f"n={prog.axes[r.n]}")
    if cfg.num_ctas != 1:
        raise NotImplementedError("a row epilogue stores row vectors through pointers, which pair tiles cannot")
    if cfg.reduce_ctas > 1 and (cfg.mainloop != "tlx_ops_collab" or cfg.reduce_ctas > MAX_REDUCE_CTAS):
        raise NotImplementedError(f"a reduction cluster needs tlx.ops' collaborative roles and at most "
                                  f"{MAX_REDUCE_CTAS} CTAs")


def single_gemm(prog: Program, c: Contract, cfg: GemmConfig, stored: list[str], name: str) -> Launch:
    """One contraction as a persistent kernel: load -> mma -> epilogue roles.

    Tiles are walked with a static stride of NUM_SMS and mapped by tlx.ops'
    ``_compute_pid`` (grouped-M swizzle). ``acc_buffers`` TMEM accumulators let
    the epilogue of one tile overlap the mainloop of the next. The producer and
    MMA roles come from the same GEMM instance builder as STREAM's (``compose``).
    """
    r = axis_roles(prog, c)
    if r.batch:
        raise NotImplementedError("batched contractions land in M2")
    if c.scales:
        raise NotImplementedError("MXFP8 runs on tlx.ops' per-tile roles (mainloop tlx_ops_collab) only")
    block = {r.m: cfg.block_m, r.n: cfg.block_n, r.k: cfg.block_k}
    _check_divisible(prog, r, block, {})
    _check_row_epilogue(prog, r, cfg)
    if cfg.split_k > 1:
        raise NotImplementedError("split-K runs on tlx.ops' collaborative roles")
    tile_loop = "for tile in range(pid, NUM_TILES, NUM_SMS):"
    tile_map = [
        "pid_m, pid_n = _compute_pid(tile, NUM_PID_IN_GROUP, NUM_PID_M, GROUP_M)", "row0 = pid_m * BM",
        "col0 = pid_n * BN"
    ]
    tiles = Seq("it", "NUM_TILES", None, tuple(tile_map), tile_loop, ("it = 0", ), ("it += 1", ))
    g = instantiate_gemm(prog, c, r, "", block, {r.m: "BM", r.n: "BN", r.k: "BK"}, "own", cfg.stages, tiles,
                         Seq("kt", "K_TILES", r.k), {r.m: "row0", r.k: "kt * BK", r.n: "col0"},
                         acc_depth=cfg.acc_buffers, acc_empty_arrivals=cfg.epi_slices, producers=cfg.producers)

    sw = cfg.block_n // cfg.epi_slices
    smem: list[Buffer] = []
    descs: dict[str, tuple[str, list[int]]] = {}
    prefetch, load_epi = _prefetch_role(prog, c, r, cfg, sw, ["it = 0", tile_loop], tile_map, ["it += 1"], smem, descs)
    # The prefetch role is written by hand; it walks one slot per epilogue slice of every tile.
    pre_dom = (tiles, Pieces("s", str(cfg.epi_slices), cfg.epi_slices, False))
    hbm: set[str] = set()

    def epilogue(w: Writer) -> None:
        with walk(w, tiles, coords=True):
            slot = g.acc_ch.wait(w, "it")
            _sliced_epilogue(epi.task, prog, r, c.out, stored, hbm, f"acc_tmem[{slot}]", "row0", "col0", cfg.block_m,
                             sw, cfg.epi_slices, "it", smem, descs, prefetch, (g.acc_ch, slot),
                             desc_store=cfg.epilogue_store == "desc", full_row=cfg.row_epilogue, riders=True)
        w("tlx.async_descriptor_store_wait(0)")

    epi = Role(Task("epilogue", cfg.epi_warps, default=True), [],
               [(g.acc_ch, (tiles, ))] + ([(prefetch, pre_dom)] if prefetch else []), epilogue)
    after = [Role(load_epi, [(prefetch, pre_dom)], [], lambda w: None)] if load_epi else []
    comp = compose([g], [epi], [prefetch] if prefetch else [], after)

    pid_m, pid_n = prog.axes[r.m] // cfg.block_m, prog.axes[r.n] // cfg.block_n
    num_tiles = pid_m * pid_n
    group_m = min(cfg.group_m or 8, pid_m)
    prologue = Writer()
    prologue("pid = tl.program_id(0)")
    launch = _finish(
        prog, name, g.tma, hbm, [v for v in stored if f"{v}_desc" not in descs],
        region(prog, c.out, cfg.row_epilogue, riders=True), comp.buffers + [b for b in smem if b not in comp.buffers],
        comp.channels, comp.tasks, prologue, {
            "BM": cfg.block_m, "BN": cfg.block_n, "BK": cfg.block_k, "K_TILES": prog.axes[r.k] // cfg.block_k,
            "NUM_TILES": num_tiles, "NUM_PID_M": pid_m, "NUM_PID_IN_GROUP": group_m * pid_n, "GROUP_M": group_m,
            "NUM_SMS": num_sms()
        }, (min(num_tiles, num_sms()), ))
    for d, spec in descs.items():
        launch.kernel.params.insert(len(launch.descriptors), d)
        launch.args.insert(len(launch.descriptors), d)
        launch.descriptors[d] = spec
    launch.kernel.maxnreg = cfg.maxnreg
    launch.kernel.num_warps = cfg.epi_warps
    launch.kernel.links = [link.text() for link in comp.links]
    return launch


def _prefetch_role(prog: Program, c: Contract, r: AxisRoles, cfg: GemmConfig, sw: int, tile_loop: list[str],
                   tile_map: list[str], tile_end: list[str], smem: list[Buffer],
                   descs: dict[str, tuple[str, list[int]]]) -> tuple[Channel | None, Task | None]:
    """Producer role that TMA-loads the epilogue's [m, n] tile inputs, one slice per slot."""
    pre = (_prefetchable(prog, region(prog, c.out, riders=True), r)
           if cfg.prefetch_epilogue and not cfg.row_epilogue and cfg.split_k == 1 else [])
    if not pre:
        return None, None
    ebufs = tuple(Buffer(f"{v}_es", (cfg.block_m, sw), _DT[prog.values[v].dtype], Space.SMEM, 2) for v in pre)
    smem.extend(ebufs)
    chan = Channel("epi_in", ebufs, "load_epi", "epilogue")
    task = Task("load_epi", 1, 40)
    w = task.body
    for line in tile_loop[:-1]:
        w(line)
    with w.block(tile_loop[-1]):
        for line in tile_map:
            w(line)
        with w.block(f"for s in tl.static_range({cfg.epi_slices}):"):
            eb = chan.acquire(w, f"it * {cfg.epi_slices} + s")
            w(f"tlx.barrier_expect_bytes({chan.full}[{eb}], {chan.slot_bytes})")
            for v in pre:
                descs[f"{v}_in_desc"] = (v, [cfg.block_m, sw])
                # Epilogue tile inputs are read once.
                w(f"tlx.async_descriptor_load({v}_in_desc, {v}_es[{eb}], [row0, col0 + s * {sw}], {chan.full}[{eb}], "
                  'eviction_policy="evict_first")')
        for line in tile_end:
            w(line)
    return chan, task


def _split_k_partial(prog: Program, c: Contract, cfg: GemmConfig, name: str) -> Partial:
    r = axis_roles(prog, c)
    return Partial(c.out, f"{name}_partials", cfg.split_k, (prog.axes[r.m], prog.axes[r.n]))


# TMEM the compiler allocates for a scaled MMA's A and B scales (one 32-column granule each).
SCALE_TMEM_COLUMNS = 64
# Portable Blackwell cluster size.
MAX_REDUCE_CTAS = 8


def _check_scaled(c: Contract, cfg: GemmConfig, n: int, k: int) -> None:
    """What tlx.ops' MXFP8 roles (``mm_mxfp/sm100.py``) accept; each rejection names the missing capability.
    M may be ragged: TMA zero-fills the rows past M and clips their stores, and the blocked scales of a ragged
    operand are padded to whole 128-row atoms."""
    if c.scale_format != MX_E4M3_E8M0_32_BLOCKED:
        raise NotImplementedError(f"scaled contraction format {c.scale_format!r}: tlx.ops' roles take "
                                  f"{MX_E4M3_E8M0_32_BLOCKED!r} only")
    if cfg.mainloop != "tlx_ops_collab":
        raise NotImplementedError("MXFP8 runs on tlx.ops' per-tile roles (mainloop tlx_ops_collab) only")
    if cfg.block_m != 128:
        raise NotImplementedError("the scaled MMA issues 128-row tiles: BLOCK_M must be 128")
    if cfg.block_n % 128 or cfg.block_n // cfg.num_ctas > 256:
        raise NotImplementedError("scaled tiles cover whole 128-row scale atoms of B and at most 256 B rows per CTA")
    if cfg.block_k % 128 or k % cfg.block_k:
        raise NotImplementedError("BLOCK_K must cover whole 128-value scale atoms and divide k")
    if n % cfg.block_n:
        raise NotImplementedError("MXFP8: n must be a multiple of BLOCK_N (ragged n is not supported)")
    if cfg.acc_buffers * cfg.block_n + SCALE_TMEM_COLUMNS > BLACKWELL_LIMITS.tmem_columns:
        raise NotImplementedError(f"the scaled MMA stages its scales in {SCALE_TMEM_COLUMNS} TMEM columns beside "
                                  f"{cfg.acc_buffers} x {cfg.block_n} accumulator columns")


def _scaled_roles(mma: Writer, load: Writer, tmem: Channel, stages: int, tmem_depth: int, nc: int, splits: int) -> None:
    """tlx.ops' MXFP8 per-tile producer and MMA roles under the static persistent loop.

    The producer fills one ring slot per k step with A, B and both scale tiles on one transaction-counted
    barrier (``smem_full``); the MMA role releases it through the last MMA's barrier. Unlike the BF16 role, the
    MXFP8 MMA role leaves the accumulator protocol to its caller: wait for the TMEM slot, issue, commit."""
    pair = nc == 2
    grid_info = ("_, num_pid_m, _, num_pid_in_group, num_mn_tiles, num_tiles, k_tiles = "
                 f"_compute_grid_info(M, N, K, BM, BN, BK, GROUP_M, {splits}, {nc}, CAST_TO_INT32=True)")
    k_range = f"ks, ke = _compute_k_tile_range(tile, num_mn_tiles, k_tiles, {splits})"
    w = mma
    w(grid_info)
    w("tmem_cnt = 0")
    w("smem_cnt = 0")
    w("tile = tl.program_id(0)")
    with w.block("while tile < num_tiles:"):
        w(k_range)
        with w.block("if cluster_cta_rank == 0:") if pair else contextlib.nullcontext():
            w(f"cur, wph = _get_bufidx_phase(tmem_cnt, {tmem_depth})")
            tmem.acquire_at(w, "cur", "wph")
            w(f"smem_cnt = _mx_process_tile_mma_inner(ks, ke, {stages}, smem_cnt, cur, buffers_A, buffers_B, "
              f"scales_A, scales_B, tmem_buffers, smem_full, smem_empty, smem_full, {nc}, cluster_cta_rank, True, "
              f"COLLAB_2CTA={pair})")
            tmem.commit(w, "cur", two_ctas=pair)
        if pair:
            with w.block("else:"):
                w("smem_cnt += ke - ks")
        w("tmem_cnt += 1")
        w("tile += NUM_SMS")
    w = load
    w(grid_info)
    w("smem_cnt = 0")
    w("tile = tl.program_id(0)")
    with w.block("while tile < num_tiles:"):
        w(k_range)
        w("smem_cnt = _mx_process_tile_producer_inner(tile, num_pid_in_group, num_pid_m, num_mn_tiles, GROUP_M, BM, "
          f"BN, BK, ks, ke, {stages}, a_desc, a_scale_desc, b_desc, b_scale_desc, buffers_A, buffers_B, scales_A, "
          f"scales_B, smem_full, smem_empty, smem_cnt, {splits}, {nc}, cluster_cta_rank, COLLAB_2CTA={pair})")
        w("tile += NUM_SMS")


def single_gemm_tlx_ops(prog: Program, c: Contract, cfg: GemmConfig, stored: list[str], name: str) -> Launch:
    """One contraction whose mainloop is tlx.ops' static producer and MMA roles, called verbatim.

    Structural reuse at role granularity: the roles keep their barrier protocol
    (A/B full, A empty, TMEM full/empty, CTA-pair barriers), and the epilogue
    and prefetch roles composed here speak it. ``num_ctas=2`` gives the
    cta_group::2 pair MMA: each CTA loads its own A rows and half of B.
    """
    r = axis_roles(prog, c)
    if r.batch:
        raise NotImplementedError("batched contractions land in M2")
    nc = cfg.num_ctas
    if nc == 2 and cfg.block_m == 64 and cfg.epi_slices != 1:
        # The cta_group::2 M=64 accumulator layout cannot be read in column slices.
        raise NotImplementedError("64-row pair MMA needs an unsliced epilogue")
    m, n, k = (prog.axes[a] for a in (r.m, r.n, r.k))
    scaled = c.scales is not None
    if scaled:
        _check_scaled(c, cfg, n, k)
    elif m % cfg.block_m or n % cfg.block_n or k % cfg.block_k or cfg.block_n % (8 * nc):
        raise NotImplementedError("remainder tiles are not supported yet")
    _check_row_epilogue(prog, r, cfg)
    a_layout = prog.input_layouts.get(c.lhs, prog.values[c.lhs].axes)
    b_layout = prog.input_layouts.get(c.rhs, prog.values[c.rhs].axes)
    if set(a_layout) != {r.m, r.k} or set(b_layout) != {r.k, r.n}:
        raise NotImplementedError("operands must be rank-2 [m, k] / [k, n] in some order")
    a_row, b_row = a_layout == (r.m, r.k), b_layout == (r.k, r.n)
    if scaled and (not a_row or b_row):
        raise NotImplementedError("MXFP8 operands are K-major: A laid out [m, k], B laid out [n, k]")
    dt = _DT[prog.values[c.lhs].dtype]
    s, tb = cfg.stages, cfg.acc_buffers
    buf_a = Buffer("buffers_A", (cfg.block_m, cfg.block_k) if a_row else (cfg.block_k, cfg.block_m), dt, Space.SMEM, s)
    bn_cta = cfg.block_n // nc
    buf_b = Buffer("buffers_B", (cfg.block_k, bn_cta) if b_row else (bn_cta, cfg.block_k), dt, Space.SMEM, s)
    acc = Buffer("tmem_buffers", (cfg.block_m, cfg.block_n), "fp32", Space.TMEM, tb)
    if scaled:
        # One 512-byte atom per 128 rows and 128 k values; B's scales are the pair's whole logical tile.
        rk = cfg.block_k // 128
        scale_bufs = (Buffer("scales_A", (1, cfg.block_m // 128, rk, 2, 256), "u8", Space.SMEM,
                             s), Buffer("scales_B", (1, cfg.block_n // 128, rk, 2, 256), "u8", Space.SMEM, s))
        ring = Channel("smem", (buf_a, buf_b) + scale_bufs, "load", "mma")
    else:
        ring = Channel("A_smem", (buf_a, buf_b), "load", "mma")
    collab = cfg.mainloop == "tlx_ops_collab"
    splits = cfg.split_k
    if splits > 1 and (not collab or nc != 1 or cfg.row_epilogue or (k // cfg.block_k) % splits):
        raise NotImplementedError("split-K: collaborative single-CTA mainloop, K tiles divisible by the split")
    # Collaborative pair: both CTAs' epilogues release the leader's TMEM-empty barrier.
    tmem = Channel("tmem", (acc, ), "mma", "epilogue", empty_arrivals=cfg.epi_slices * (nc if collab else 1),
                   release_to_leader=collab and nc == 2)
    setup = Writer()
    if scaled:
        if nc == 2:
            setup("tlx.fence_mbarrier_init_cluster()")
    elif collab:
        # A and B land on one transaction-counted barrier; cta_group::2 TMA routes completion to the leader.
        setup("B_smem_full = A_smem_full")
    else:
        setup(f"B_smem_full = tlx.alloc_barriers(num_barriers={s}, arrive_count=1)")
        setup(f"cta_bars = tlx.alloc_barriers(num_barriers={s}, arrive_count=2)" if nc == 2 else "cta_bars = None")
    prologue = Writer()
    if nc == 2:
        prologue("cluster_cta_rank = tlx.cluster_cta_rank()")
        prologue("pred_cta0 = cluster_cta_rank == 0")
    else:
        prologue("cluster_cta_rank = 0")
        prologue("pred_cta0 = False")
    rc = cfg.reduce_ctas
    if rc > 1:
        # The compiler publishes cluster-scope barrier initialization before any peer's remote store.
        setup("red_bars = tlx.alloc_barriers(num_barriers=2, arrive_count=1, scope=\"cluster\")")
        prologue("reduce_rank = tlx.cluster_cta_rank()")
    common = ("M=M, N=N, K=K, BLOCK_SIZE_M=BM, BLOCK_SIZE_N=BN, BLOCK_SIZE_K=BK, GROUP_SIZE_M=GROUP_M, SPLIT_K=1, "
              f"NUM_CTAS={nc}, NUM_SMS=NUM_SMS, NUM_SMEM_BUFFERS={s}, NUM_MMA_GROUPS=1")
    bars = "A_smem_full_bars=A_smem_full, B_smem_full_bars=B_smem_full, A_smem_empty_bars=A_smem_empty"
    majors = f"A_ROW_MAJOR={a_row}, B_ROW_MAJOR={b_row}"
    mma = Task("mma", 1, 24)
    load = Task("load", 1, 24)
    if scaled:
        _scaled_roles(mma.body, load.body, tmem, s, tb, nc, splits)
    elif collab:
        # tlx.ops' per-tile roles under our static persistent loop (the CLC kernel's protocol).
        grid_info = ("_, num_pid_m, _, num_pid_in_group, num_mn_tiles, num_tiles, k_tiles = "
                     f"_compute_grid_info(M, N, K, BM, BN, BK, GROUP_M, {splits}, {nc}, CAST_TO_INT32=True)")
        # tlx.ops' split-K: tile ids beyond the output tiles walk the later K partitions.
        k_range = f"ks, ke = _compute_k_tile_range(tile, num_mn_tiles, k_tiles, {splits})"
        w = mma.body
        w(grid_info)
        w("tmem_cnt = 0")
        w("smem_cnt = 0")
        w("tile = tl.program_id(0)")
        with w.block("while tile < num_tiles:"):
            leader = w.block("if cluster_cta_rank == 0:") if nc == 2 else contextlib.nullcontext()
            with leader:
                w(f"cur, wph = _get_bufidx_phase(tmem_cnt, {tb})")
                w(k_range)
                w(f"smem_cnt = _process_tile_mma_inner(ks, ke, {s}, 1, {tb}, buffers_A, buffers_B, tmem_buffers, "
                  "A_smem_full, B_smem_full, A_smem_empty, tmem_full, cur, tmem_empty, wph, smem_cnt, "
                  f"{nc}, A_ROW_MAJOR={a_row}, B_ROW_MAJOR={b_row})")
            if nc == 2:
                with w.block("else:"):
                    w("smem_cnt += k_tiles")
            w("tmem_cnt += 1")
            w("tile += NUM_SMS")
        w = load.body
        w(grid_info)
        w("smem_cnt = 0")
        w("tile = tl.program_id(0)")
        with w.block("while tile < num_tiles:"):
            w(k_range)
            w(f"smem_cnt = _process_tile_producer_inner(tile, num_pid_in_group, num_pid_m, num_mn_tiles, GROUP_M, BM, "
              f"BN, BK, 1, ks, ke, {s}, a_desc, b_desc, buffers_A, buffers_B, A_smem_full, B_smem_full, "
              f"A_smem_empty, smem_cnt, {nc}, cluster_cta_rank, {splits}, A_ROW_MAJOR={a_row}, B_ROW_MAJOR={b_row})")
            w("tile += NUM_SMS")
    else:
        mma.body(f"_run_static_mma_task({common}, NUM_TMEM_BUFFERS={tb}, buffers_A=buffers_A, buffers_B=buffers_B, "
                 f"tmem_buffers=tmem_buffers, {bars}, tmem_full_bars=tmem_full, tmem_empty_bars=tmem_empty, "
                 f"cta_bars=cta_bars, pred_cta0=pred_cta0, {majors})")
        load.body(f"_run_static_producer_task({common}, a_desc=a_desc, b_desc=b_desc, buffers_A=buffers_A, "
                  f"buffers_B=buffers_B, {bars}, cluster_cta_rank=cluster_cta_rank, {majors})")

    tile_loop = [
        "_, num_pid_m, _, num_pid_in_group, num_mn_tiles, num_tiles, _ = "
        f"_compute_grid_info(M, N, K, BM, BN, BK, GROUP_M, {splits}, {nc}, CAST_TO_INT32=True)",
        "it = 0",
        "tile = tl.program_id(0)",
        "while tile < num_tiles:",
    ]
    tile_map = [
        "pid_m, pid_n = _compute_pid(tile % num_mn_tiles, num_pid_in_group, num_pid_m, GROUP_M)", "row0 = pid_m * BM",
        "col0 = pid_n * BN", "split = tile // num_mn_tiles"
    ]
    tile_end = ["it += 1", "tile += NUM_SMS"]
    sw = cfg.block_n // cfg.epi_slices
    smem: list[Buffer] = []
    descs: dict[str, tuple[str, list[int]]] = {}
    prefetch, load_epi = _prefetch_role(prog, c, r, cfg, sw, tile_loop, tile_map, tile_end, smem, descs)
    # One tile per CTA: the A ring is dead once the epilogue runs, so its storage stages the output.
    pid_m_padded = -(-(-(-m // cfg.block_m)) // nc) * nc if scaled else -(-m // cfg.block_m // nc) * nc
    single_wave = pid_m_padded * (n // cfg.block_n) <= num_sms()

    epi = Task("epilogue", cfg.epi_warps, default=True)
    hbm: set[str] = set()
    w = epi.body
    if rc > 1:
        w("xc = 0")
    for line in tile_loop[:-1]:
        w(line)
    with w.block(tile_loop[-1]):
        for line in tile_map:
            w(line)
        slot = tmem.wait(w, "it")
        alias = buf_a if single_wave and a_row and prefetch is None else None
        if splits > 1:
            ctx = _partial_epilogue(w, prog, r, tmem, slot, cfg, sw, _split_k_partial(prog, c, cfg, name))
        else:
            ctx = _sliced_epilogue(epi, prog, r, c.out, stored, hbm, f"tmem_buffers[{slot}]", "row0", "col0",
                                   cfg.block_m, sw, cfg.epi_slices, "it", smem, descs, prefetch, (tmem, slot),
                                   stage_alias=alias, desc_store=cfg.epilogue_store == "desc",
                                   full_row=cfg.row_epilogue, cluster=rc, row_mask=scaled
                                   and pid_m_padded * cfg.block_m != m, riders=True)
        for line in tile_end:
            w(line)
    w("tlx.async_descriptor_store_wait(0)")
    num_pid_m = pid_m_padded
    if ctx.row_pointer_io and ctx.row_mask is None and num_pid_m * cfg.block_m != m:
        raise NotImplementedError("padded pair tiles need TMA for every row-indexed epilogue access")
    if nc == 2 and any(v in stored and f"{v}_desc" not in descs
                       for v in region_sinks(prog, c.out, region(prog, c.out, cfg.row_epilogue, splits > 1, True))):
        raise NotImplementedError("pair MMA epilogues store through TMA only")
    channels = [ring, tmem] + ([prefetch] if prefetch else [])
    tasks = [epi, mma, load] + ([load_epi] if load_epi else [])
    group_m = max(nc, min(cfg.group_m or 8, num_pid_m) // nc * nc)
    num_tiles = num_pid_m * (n // cfg.block_n) * splits
    grid = min(num_sms(), -(-num_tiles // nc) * nc)
    stride = num_sms()
    if rc > 1:
        # N-inner tile order and a cluster-multiple stride keep CTA rank == n tile on every iteration.
        group_m, stride = 1, num_sms() // rc * rc
        grid = min(stride, num_tiles)
        smem.append(Buffer("red_buf", (cfg.block_m, 1), "fp32", Space.SMEM, 2 * rc * len(_region_reduces(prog, c.out))))
    launch = _finish(
        prog, name, [], hbm, [v for v in stored if f"{v}_desc" not in descs],
        region(prog, c.out, cfg.row_epilogue, splits > 1, True), [buf_a, buf_b, *ring.buffers[2:], acc] + smem,
        channels, tasks, prologue, {
            "BM": cfg.block_m, "BN": cfg.block_n, "BK": cfg.block_k, "GROUP_M": group_m, "NUM_SMS": stride, "K_TILES":
            k // cfg.block_k, "NUM_TILES": num_tiles, "NUM_CTAS": nc
        }, (grid, ))
    launch.kernel.barrier_setup = setup
    launch.kernel.extra_barriers = (0 if collab else s * (1 + (nc == 2))) + (2 if rc > 1 else 0)
    launch.kernel.num_ctas = nc * rc
    launch.kernel.num_warps = cfg.epi_warps
    a_block = [cfg.block_m, cfg.block_k] if a_row else [cfg.block_k, cfg.block_m]
    b_block = [cfg.block_k, bn_cta] if b_row else [bn_cta, cfg.block_k]
    operands = {"a_desc": (c.lhs, a_block), "b_desc": (c.rhs, b_block)}
    if scaled:
        sa, sb = c.scales
        rk, atoms_k = cfg.block_k // 128, k // 128
        operands = {
            "a_desc": (c.lhs, a_block), "a_scale_desc": (sa, [1, cfg.block_m // 128, rk, 2, 256]), "b_desc":
            (c.rhs, b_block), "b_scale_desc": (sb, [1, cfg.block_n // 128, rk, 2, 256])
        }
        for d, (v, rows) in (("a_scale_desc", (sa, m)), ("b_scale_desc", (sb, n))):
            launch.desc_views[d] = f"{v}.view(torch.uint8).reshape(1, {-(-rows // 128)}, {atoms_k}, 2, 256)"
        launch.operand_bytes = 1
    for d, spec in {**operands, **descs}.items():
        launch.kernel.params.insert(len(launch.descriptors), d)
        launch.args.insert(len(launch.descriptors), d)
        launch.descriptors[d] = spec
    for i, dim in enumerate(("M", "N", "K")):
        launch.kernel.params.append(dim)
        launch.args.append(str((m, n, k)[i]))
    launch.kernel.maxnreg = cfg.maxnreg
    launch.kernel.num_warps = cfg.epi_warps
    if splits > 1:
        partial = _split_k_partial(prog, c, cfg, name)
        launch.kernel.params.append("part_ptr")
        launch.args.append(partial.workspace)
        # Every slot is written (K tiles divide evenly), so no zeroing.
        launch.workspaces[partial.workspace] = partial.spec()
        launch.kernel.constexprs["SPLIT_K"] = splits
        launch.partition = Partition(
            r.k, k, splits, (partial, ), "tlx.ops _compute_k_tile_range: tile ids past the "
            "output tiles walk the later K ranges", "", ())
    return launch


def _slab_shape(prog: Program, c1: Contract, c2: Contract, cfg2: GemmConfig) -> tuple[AxisRoles, AxisRoles, int, int]:
    """Legality of keeping GEMM1's whole output on chip as GEMM2's B: (roles, roles, m1 extent, padded n1)."""
    r1, r2 = axis_roles(prog, c1), axis_roles(prog, c2)
    if r1.batch != r2.batch or len(r1.batch) > 1:
        raise NotImplementedError("SLAB needs one shared batch axis")
    if c2.rhs not in region_sinks(prog, c1.out, region(prog, c1.out)) or r2.k != r1.m or r2.n != r1.n:
        raise NotImplementedError("SLAB covers Z = GEMM1 epilogue used as GEMM2's B[k2 = m1, n2 = n1]")
    d = prog.axes[r1.m]
    # n1 is padded to a power of two: TMA zero-fills the extra B1 columns and clips the stores.
    kp = 1 << (prog.axes[r1.n] - 1).bit_length()
    if d % 128 or kp > 256 or d % cfg2.block_k:
        raise NotImplementedError("SLAB needs m1 % 128 == 0, n1 % 16 == 0 and n1 <= 256")
    if d & (d - 1):
        raise NotImplementedError(f"SLAB's resident Z is one [{d}, {kp}] SMEM buffer: m1 must be a power of two")
    if any(o.fn != "cast" for o in region(prog, c1.out)):
        raise NotImplementedError("SLAB's Z epilogue supports casts only so far")
    return r1, r2, d, kp


def check_slab_outputs(prog: Program, c1: Contract, c2: Contract, stored: list[str]) -> None:
    """SLAB stores only Z (GEMM2's B) from GEMM1's epilogue region; any other stored value there would be lost."""
    lost = [v for v in [c1.out] + [op.out for op in region(prog, c1.out)] if v in stored and v != c2.rhs]
    if lost:
        raise NotImplementedError(f"SLAB stores only {c2.rhs} from {c1.out}'s epilogue; {lost} would not be written")


def slab_compose(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig, stored: list[str],
                 name: str, recipe: CompositionRecipe = SLAB_RESIDENT_CHAIN) -> Launch:
    """SLAB from GEMM instances (``Strategy.slab_impl="derived"``): GEMM1's whole output stays in SMEM as
    GEMM2's resident B; one persistent program per batch element.

    The mechanisms: GEMM1 is one output tile of ``m1 / 128`` M pieces that share each B1 tile; its
    accumulator feeds a transform role that runs the Program's Z epilogue into a resident channel; GEMM2
    walks its own m tiles and reads that channel through a per-step view (``replace_operand_source(...,
    resident_k=m1)``). Both GEMMs and every role walk the batch elements (``Gemm.outer``); ``compose``
    derives every channel's endpoints and checks their domains. ``slab_chain`` is the hand-wired reference.
    """
    _check_recipe(recipe)
    if recipe.mode is not ChainMode.SLAB:
        raise ValueError(f"recipe {recipe.id} realizes {recipe.mode.value}, not SLAB")
    _check_mainloops(recipe, cfg1, cfg2)
    check_slab_outputs(prog, c1, c2, stored)
    r1, r2, d, kp = _slab_shape(prog, c1, c2, cfg2)
    batch = r1.batch
    groups = d // 128
    bz, bm2, bk2 = cfg1.block_k, cfg2.block_m, cfg2.block_k
    nb = prog.axes[batch[0]] if batch else 1
    items = Seq("it", "ITEMS", batch[0] if batch else None, loop=f"for b in range(pid, {nb}, NUM_SMS):",
                pre=("it = 0", ), post=("it += 1", ))
    at_b = {batch[0]: "b"} if batch else {}
    g1 = instantiate_gemm(prog, c1, r1, "1", {r1.m: 128, r1.n: kp, r1.k: bz},
                          {r1.m: "128", r1.n: "KP", r1.k: "BZ"}, cfg1.mainloop, cfg1.stages, None,
                          Seq("kt", "K1_TILES", r1.k), {r1.k: "kt * BZ", r1.n: "0", r1.m: "g * 128", **at_b},
                          pieces=Pieces("g", "GROUPS", groups, True, "m"), outer=items,
                          names={"a": "a1_smem", "b": "b1_smem", "ring": "ring1", "acc": "accz_tmem", "acc_ch": "accz"})
    if g1.b.trans:
        raise NotImplementedError("SLAB expects B1 laid out [k1, n1]")
    g2 = instantiate_gemm(prog, c2, r2, "2", {r2.m: bm2, r2.n: kp, r2.k: bk2}, {r2.m: "BM2", r2.n: "KP", r2.k: "BK2"},
                          cfg2.mainloop, cfg2.stages, Seq("t", "M2_TILES",
                                                          r2.m), Seq("j", "K2_TILES",
                                                                     r2.k), {r2.m: "t * BM2", r2.k: "j * BK2", **at_b},
                          acc_depth=cfg2.acc_buffers, acc_empty_arrivals=cfg2.epi_slices, outer=items,
                          names={"a": "a2_smem", "b": "b2_smem", "ring": "ring2", "acc": "accy_tmem", "acc_ch": "accy"})
    g1.regs = g2.regs = recipe.gemm_role_regs
    zbuf = Buffer("z_smem", (d, kp), _DT[prog.values[c2.rhs].dtype], Space.SMEM, 1)
    slab = Channel("slab", (zbuf, ), "", "")
    replace_operand_source(g2, "b", slab, resident_k=d,
                           view=lambda slot, k: f"tlx.local_slice(z_smem[{slot}], [{k} * BK2, 0], [BK2, {kp}])")
    hbm: set[str] = set()
    zdesc: dict[str, tuple[str, list[int]]] = {}

    def zform_body(w: Writer) -> None:
        acc = g1.acc_ch
        with walk(w, items, coords=False):
            aslot = acc.wait(w, items.index)
            zslot = slab.acquire(w, items.index)
            w("tlx.async_descriptor_store_wait(0)")
            for p in range(groups):
                w(f"acc = tlx.local_load(accz_tmem[{aslot} * {groups} + {p}])")
                if p == groups - 1:
                    acc.release(w, aslot)
                ctx = TileContext(prog, r1, w, {c1.out: "acc"}, hbm)
                ctx.emit(region(prog, c1.out))
                view = f"tlx.local_slice(z_smem[{zslot}], [{p * 128}, 0], [128, {kp}])"
                w(f"tlx.local_store({view}, {ctx.env[c2.rhs]})")
                w("tlx.fence_async_shared()")
                if c2.rhs in stored:
                    zdesc[f"{c2.rhs}_desc"] = (c2.rhs, [1] * len(batch) + [128, kp])
                    w(f"tlx.async_descriptor_store({c2.rhs}_desc, {view}, [{'b, ' if batch else ''}{p * 128}, 0])")
            slab.publish(w, zslot)
        w("tlx.async_descriptor_store_wait(0)")

    smem: list[Buffer] = []
    descs: dict[str, tuple[str, list[int]]] = {}
    sw = kp // cfg2.epi_slices
    if sw & (sw - 1):
        raise NotImplementedError("epilogue slice width must be a power of two")
    epi_task = Task("epilogue", 4, default=True)

    def epilogue_body(w: Writer) -> None:
        with walk(w, items, coords=False), walk(w, g2.tiles, coords=False):
            ys = g2.acc_ch.wait(w, linear(g2.acc_domain()))
            _sliced_epilogue(epi_task, prog, r2, c2.out, stored, hbm, f"accy_tmem[{ys}]", "t * BM2", "0", bm2, sw,
                             cfg2.epi_slices, f"({linear(g2.acc_domain())})", smem, descs, None, (g2.acc_ch, ys),
                             ("b", ) if batch else ())
        w("tlx.async_descriptor_store_wait(0)")

    tr = recipe.transform_role
    zform = Role(Task("zform", tr.num_warps, tr.num_regs), [(slab, g2.source_domain(g2.b))],
                 [(g1.acc_ch, g1.acc_domain())], zform_body)
    epi = Role(epi_task, [], [(g2.acc_ch, g2.acc_domain())], epilogue_body)
    comp = compose([g1, g2], [epi, zform], [])
    if hbm:
        raise NotImplementedError("SLAB epilogues with pointer operands are not supported yet")
    prologue = Writer()
    prologue("pid = tl.program_id(0)")
    launch = _finish(
        prog, name, [], hbm, [], [], comp.buffers + smem, comp.channels, comp.tasks, prologue, {
            "BZ": bz, "BM2": bm2, "BK2": bk2, "K1_TILES": -(-prog.axes[r1.k] // bz), "M2_TILES":
            -(-prog.axes[r2.m] // bm2), "K2_TILES": d // bk2, "NUM_SMS": num_sms(), "NUM_TILES": nb, "GROUPS": groups,
            "KP": kp
        }, (min(nb, num_sms()), ))
    launch.kernel.barrier_setup = comp.barrier_setup
    launch.kernel.links = [link.text() for link in comp.links]
    all_descs = {**{op.desc: (op.value, list(op.blocks)) for op in g1.tma + g2.tma}, **zdesc, **descs}
    for dname, spec in all_descs.items():
        launch.kernel.params.insert(len(launch.descriptors), dname)
        launch.args.insert(len(launch.descriptors), dname)
        launch.descriptors[dname] = spec
    return launch


def pair_slab_compose(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig, stored: list[str],
                      name: str, recipe: CompositionRecipe) -> Launch:
    """SLAB on a CTA pair from GEMM instances (``Strategy.pair_slab_impl="derived"``).

    The same mechanisms as ``slab_compose`` with ``ctas=2`` GEMM instances: the leader issues both GEMMs as
    cta_group::2 MMAs; both CTAs load their halves into cluster-scope rings that complete on the leader's
    barriers. GEMM1 holds Z by rows (each CTA m1 / 2 rows, all n1 columns), GEMM2 reads Z as its resident B by
    columns (each CTA all m1 rows of its n1 half), so the epilogue role redistributes Z: each CTA keeps one
    quarter and sends the other to its peer over DSMEM, then both publish the resident slot on the leader.
    That exchange is the one pair-specific step. ``pair_slab_chain`` is the reference.
    """
    _check_recipe(recipe)
    if recipe.mode is not ChainMode.SLAB or recipe.ctas != 2:
        raise ValueError(f"recipe {recipe.id} is not a CTA-pair SLAB recipe")
    _check_mainloops(recipe, cfg1, cfg2)
    check_slab_outputs(prog, c1, c2, stored)
    r1, r2 = axis_roles(prog, c1), axis_roles(prog, c2)
    if r1.batch != r2.batch or len(r1.batch) != 1:
        raise NotImplementedError("pair SLAB needs one shared batch axis")
    if c2.rhs not in region_sinks(prog, c1.out, region(prog, c1.out)) or r2.k != r1.m or r2.n != r1.n:
        raise NotImplementedError("pair SLAB covers Z = GEMM1 epilogue used as GEMM2's B[k2 = m1, n2 = n1]")
    if any(o.fn != "cast" for o in region(prog, c1.out) + region(prog, c2.out)):
        raise NotImplementedError("pair SLAB epilogues support casts only so far")
    (bax, ) = r1.batch
    nb, d, kreal = prog.axes[bax], prog.axes[r1.m], prog.axes[r1.n]
    kp = 1 << (kreal - 1).bit_length()
    half, kh = d // 2, kp // 2
    if d != 256 or kp > 256:
        raise NotImplementedError("pair SLAB: m1 == 256 (128 rows per CTA) and n1 <= 256")
    for v, lay in ((c1.lhs, (bax, r1.k, r1.m)), (c1.rhs, (bax, r1.k, r1.n)), (c2.lhs, (bax, r2.m, r2.k))):
        if prog.input_layouts.get(v) != lay:
            raise NotImplementedError(f"pair SLAB expects {v} laid out {lay}")
    bz, kch = cfg1.block_k, cfg2.block_k
    if d % kch:
        raise NotImplementedError("GEMM2's k chunk must divide m1")
    yt, nz, kc = 2 * half, -(-prog.axes[r1.k] // bz), d // kch
    nyt, ych = -(-prog.axes[r2.m] // yt), -(-kreal // 32)
    clusters = min(nb, num_sms() // 2)
    zdt, y_val = prog.values[c2.rhs].dtype, region(prog, c2.out)[-1].out
    items = Seq("it", "NITEMS", bax, ("s = i", ), "for i in range(cluster, NITEMS, NUM_CLUSTERS):", ("it = 0", ),
                ("it += 1", ))
    g1 = instantiate_gemm(prog, c1, r1, "z", {r1.m: half, r1.n: kp, r1.k: bz}, {}, "own", cfg1.stages, None,
                          Seq("blk", "NZ",
                              r1.k), {bax: "s", r1.k: f"blk * {bz}", r1.m: f"rank * {half}", r1.n: f"rank * {kh}"},
                          acc_empty_arrivals=2, outer=items, ctas=2,
                          names={"a": "ring_ze", "b": "ring_zd", "ring": "z", "acc": "acc_z", "acc_ch": "accz"})
    g2 = instantiate_gemm(prog, c2, r2, "y", {r2.m: half, r2.n: kp, r2.k: kch}, {}, "own", cfg2.stages,
                          Seq("t", "NYT", r2.m), Seq("j", "KC", r2.k, loop=f"for j in tl.static_range({kc}):"),
                          {bax: "s", r2.m: f"t * {yt} + rank * {half}", r2.k: f"j * {kch}"}, acc_depth=2,
                          acc_empty_arrivals=2, outer=items, ctas=2,
                          names={"a": "ring_y", "b": "ring_yb", "ring": "y", "acc": "acc_y", "acc_ch": "accy"})
    g1.regs = g2.regs = recipe.gemm_role_regs
    # L2: a tensor both GEMMs read stays resident for the second; the rest is streamed once.
    reread = {g1.a.value, g1.b.value} & {g2.a.value}
    g1.a, g1.b, g2.a = (dataclasses.replace(
        op, eviction="evict_last" if op.value in reread and op is not g2.a else "evict_first")
                        for op in (g1.a, g1.b, g2.a))
    dzy = Buffer("dzy", (d, kh), _DT[zdt], Space.SMEM, 1)
    dz = Channel("dz", (dzy, ), "", "", full_arrivals=2, scope="cluster", publish_to_leader=True)
    replace_operand_source(g2, "b", dz, resident_k=d,
                           view=lambda slot, k: f"tlx.local_slice(dzy[{slot}], [{k} * {kch}, 0], [{kch}, {kh}])")
    stage = Buffer("stage", (half, kh), _DT[zdt], Space.SMEM, 1)
    stage_y = Buffer("stage_y", (half, 32), _DT[prog.values[y_val].dtype], Space.SMEM, 2)
    accz, accy = g1.acc_ch, g2.acc_ch

    def epilogue_body(w: Writer) -> None:
        with walk(w, items, coords=True):
            aslot = accz.wait(w, items.index)
            w(f"z_lo = tlx.local_load(tlx.local_slice(acc_z[{aslot}], [0, 0], [{half}, {kh}]))")
            w(f"z_hi = tlx.local_load(tlx.local_slice(acc_z[{aslot}], [0, {kh}], [{half}, {kh}]))")
            accz.release(w, aslot)
            _pair_exchange(w, prog, c2, dz, half, kh, stored)
            with walk(w, g2.tiles, coords=False):
                yb = accy.wait(w, linear(g2.acc_domain()))
                with w.block(f"for c in tl.static_range({ych}):"):
                    w(f"yv = tlx.local_load(tlx.local_slice(acc_y[{yb}], [0, c * 32], [{half}, 32]))")
                    with w.block(f"if c == {ych - 1}:"):
                        accy.release(w, yb)
                    with w.block("if t == 0 and c == 0:"):
                        w("tlx.async_descriptor_store_wait(0, read_only=True)")
                    with w.block("else:"):
                        w("tlx.async_descriptor_store_wait(1, read_only=True)")
                    w(f"qb = (t * {ych} + c) % 2")
                    w(f"tlx.local_store(stage_y[qb], yv.to({_TL[prog.values[y_val].dtype]}))")
                    w("tlx.fence_async_shared()")
                    w(f'tlx.async_descriptor_store(y_out_desc, stage_y[qb], [s, t * {yt} + rank * {half}, c * 32], '
                      'eviction_policy="evict_first")')
        w("tlx.async_descriptor_store_wait(0)")

    epi = Role(Task("epilogue", recipe.transform_role.num_warps, default=True), [(dz, g2.source_domain(g2.b))],
               [(accz, g1.acc_domain()), (accy, g2.acc_domain())], epilogue_body)
    comp = compose([g1, g2], [epi], [])
    setup = Writer()
    setup('dz_peer = tlx.alloc_barriers(num_barriers=1, arrive_count=1, scope="cluster")')
    setup.extend(comp.barrier_setup)
    prologue = Writer()
    prologue("rank = tlx.cluster_cta_rank()")
    prologue("is_leader = rank == 0")
    prologue("cluster = tl.program_id(0) // 2")
    kernel = KernelIR(name, [], {"NUM_CLUSTERS": clusters}, comp.buffers + [stage, stage_y], comp.channels, prologue,
                      comp.tasks, barrier_setup=setup, extra_barriers=1, num_ctas=2)
    kernel.links = [link.text() for link in comp.links]
    descs = {op.desc: (op.value, list(op.blocks)) for op in g1.tma + g2.tma}
    descs["y_out_desc"] = (y_val, [1, half, 32])
    if c2.rhs in stored:
        descs["z_out_desc"] = (c2.rhs, [1, half, kh])
    kernel.params = list(descs)
    kernel.constexprs.update({
        "NUM_TILES": nb, "PAIR_SLAB": 1, "NITEMS": nb, "REG": nb, "TAIL_PARTS": 1, "NZ": nz, "NYT": nyt, "KC": kc, "BZ":
        bz, "KCH": kch, "KP": kp
    })
    return Launch(kernel, list(descs), (2 * clusters, ), descs)


def _pair_exchange(w: Writer, prog: Program, c2: Contract, dz: Channel, half: int, kh: int, stored: list[str]) -> None:
    """CTA-pair redistribution of Z: each CTA keeps the quarter its GEMM2 half reads and sends the other quarter
    to its peer's resident slot over DSMEM, then publishes that slot on the leader (both CTAs arrive)."""
    zt = _TL[prog.values[c2.rhs].dtype]
    with w.block("if rank == 0:"):
        w("own = z_lo")
        w("peer = z_hi")
    with w.block("else:"):
        w("own = z_hi")
        w("peer = z_lo")
    # The resident slot and the stage still feed the previous item's GEMM2 MMAs and Z stores.
    dslot = dz.acquire(w, "it")
    w("tlx.async_descriptor_store_wait(0, read_only=True)")
    w(f"own_dst = tlx.local_slice(dzy[{dslot}], [rank * {half}, 0], [{half}, {kh}])")
    w(f"tlx.local_store(stage[0], peer.to({zt}))")
    w("tlx.fence_async_shared()")
    w(f"tlx.barrier_expect_bytes(dz_peer[0], {half * kh * 2})")
    # Same view in the peer: its rows for this CTA's m1 half, this CTA's columns of the peer's n1 half.
    w("tlx.async_remote_shmem_copy(dst=own_dst, src=stage[0], remote_cta_rank=1 - rank, barrier=dz_peer[0])")
    w(f"tlx.local_store(own_dst, own.to({zt}))")
    w("tlx.fence_async_shared()")
    w("tlx.barrier_wait(dz_peer[0], it & 1)")
    w("tlx.fence_async_shared()")
    dz.publish(w, dslot)
    if c2.rhs in stored:
        w(f'tlx.async_descriptor_store(z_out_desc, own_dst, [s, rank * {half}, rank * {kh}], '
          'eviction_policy="evict_first")')
        w(f'tlx.async_descriptor_store(z_out_desc, stage[0], [s, rank * {half}, (1 - rank) * {kh}], '
          'eviction_policy="evict_first")')


@dataclasses.dataclass(frozen=True)
class _StreamShape:
    r1: AxisRoles
    r2: AxisRoles
    part: StreamPartition
    block1: dict[str, int]
    block2: dict[str, int]
    h_tiles: int


def _stream_shape(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig) -> _StreamShape:
    """Legality of streaming ``c1`` into ``c2`` and the tile extents both kernels share."""
    r1, r2 = axis_roles(prog, c1), axis_roles(prog, c2)
    if r1.batch or r2.batch:
        raise NotImplementedError("batched chains land in M2")
    if r2.k != r1.n or r2.m != r1.m:
        raise NotImplementedError("STREAM needs GEMM2.k == GEMM1.n and a shared m axis")
    part = stream_partition(prog, c1, c2)
    if prog.values[c2.lhs].axes != (r1.m, r1.n):
        raise NotImplementedError("GEMM2's lhs must be laid out [m, bound]")
    bh = cfg1.block_n
    block1 = {r1.m: cfg1.block_m, r1.n: bh, r1.k: cfg1.block_k}
    block2 = {r2.m: cfg1.block_m, r2.n: cfg2.block_n, r2.k: bh}
    _check_divisible(prog, r1, block1, {})
    _check_divisible(prog, r2, block2, {r2.n: cfg2.n_per_program})
    h_tiles = prog.axes[r1.n] // bh
    if h_tiles % cfg2.h_splits:
        raise NotImplementedError(f"{h_tiles} bound-axis tiles do not split {cfg2.h_splits} ways")
    if cfg1.mainloop == "tlx_ops_collab" and cfg1.num_ctas != 1:
        raise NotImplementedError("STREAM reuses the tlx.ops per-tile roles on single CTAs only")
    return _StreamShape(r1, r2, part, block1, block2, h_tiles)


def _h_partials(prog: Program, part: StreamPartition, r1: AxisRoles, r2: AxisRoles, c2: Contract, splits: int,
                name: str = "") -> tuple[Partial, list[Partial]]:
    """H split: GEMM2's accumulator and the row sums over the bound axis, one block per split."""
    m_ext = prog.axes[r2.m]
    acc = Partial(c2.out, f"{name}_acc_ws", splits, (m_ext, prog.axes[r2.n]))
    reds = [
        Partial(r.out, f"{name}_red_{r.out}_ws", splits, (m_ext, ), scale=prog.axes[r1.n] if r.fn == "mean" else None)
        for r in part.reduces
    ]
    return acc, reds


# The streamed bound-axis tiles of one program: GEMM1's output tiles and GEMM2's reduction steps.
_HIDDEN_SEQ = Seq("hl", "H_LOCAL", None, ("ht = h0 + hl", ))


def _transform_body(w: Writer, prog: Program, part: StreamPartition, r1: AxisRoles, c1: Contract, c2: Contract,
                    stored: list[str], acc: Channel, out: Channel, rows_ch: Channel | None, seq: Seq, cols: str,
                    splits: int, hbm: set[str], src: OnChip | None = None) -> None:
    """TMEM accumulator -> the Program's per-tile ops -> GEMM2's SMEM operand, once per step of ``seq``;
    reductions over the streamed axis accumulate across steps and complete after the last one. A resident
    ``src`` is one slot, acquired before the first step, written through its per-step view and published
    after the last."""
    view = None if src is None or not src.resident else src.operand
    w("rows = row0 + tl.arange(0, BM)")
    for r in part.reduces:
        w(f"red_{r.out} = tl.zeros([BM, 1], tl.float32)")
    tile_outs = [v for v in stored if v in {op.out for op in part.tile}]
    if view is not None:
        hslot = out.acquire(w, "0")
    with walk(w, seq, coords=True):
        slot = acc.wait(w, seq.index)
        w(f"acc = tlx.local_load({acc.buffers[0].name}[{slot}])")
        acc.release(w, slot)
        w(f"cols = {cols}")
        ctx = TileContext(prog, r1, w, {c1.out: "acc"}, hbm)
        ctx.emit(part.tile)
        for r in part.reduces:
            w(f"red_{r.out} += tl.sum({ctx.ref(r.x)}, axis=1)[:, None]")
        if tile_outs:
            # Every n-group recomputes the same hidden tile; only the first group publishes it.
            with w.block("if col_tile0 == 0:"):
                for v in tile_outs:
                    ctx.store(v)
        if view is None:
            hslot = out.acquire(w, seq.index)
        dst = f"{out.buffers[0].name}[{hslot}]" if view is None else view(hslot, seq.index)
        w(f"tlx.local_store({dst}, {ctx.env[c2.lhs]})")
        w("tlx.fence_async_shared()")
        if view is None:
            out.publish(w, hslot)
    if view is not None:
        out.publish(w, hslot)
    reduce_outs = [r.out for r in part.reduces if r.out in stored]
    if splits > 1:
        if reduce_outs or any(v in stored for v in [op.out for op in part.post]):
            raise NotImplementedError("H-split cannot publish row statistics yet")
    if splits > 1 and part.reduces:
        # Every n-group computes the same partial; n-group 0 owns its workspace slot.
        with w.block("if col_tile0 == 0:"):
            for r, p in zip(part.reduces, _h_partials(prog, part, r1, axis_roles(prog, c2), c2, splits)[1]):
                p.store(w, f"red_{r.out}_ws", "split", f"red_{r.out}")
    row_env = {}
    for r in part.reduces:
        scale = f" / {prog.axes[r1.n]}.0" if r.fn == "mean" else ""
        row_env[r.out] = f"(red_{r.out}{scale})"
    rctx = TileContext(prog, r1, w, row_env, hbm)
    if splits == 1:
        rctx.emit(part.post)
    post_outs = [v for v in stored if v in {op.out for op in part.post}]
    if post_outs or reduce_outs:
        with w.block("if col_tile0 == 0:"):
            for v in post_outs:
                rctx.store(v)
            # A public reduction is stored after its scale, in its own dtype.
            sctx = TileContext(prog, r1, w, {v: f"{row_env[v]}.to({_TL[prog.values[v].dtype]})"
                                             for v in reduce_outs}, hbm)
            for v in reduce_outs:
                sctx.store(v)
    if rows_ch is not None:
        rows_ch.acquire_at(w, "0", "0")
        for v in part.rows:
            w(f"tlx.local_store({v}_rv[0], {rctx.ref(v)})")
        rows_ch.publish(w, "0")


def _stream_epilogue_body(w: Writer, prog: Program, part: StreamPartition, r2: AxisRoles, c2: Contract,
                          stored: list[str], acc: Channel, in_slot: bool, rows_ch: Channel | None, splits: int,
                          hbm: set[str]) -> None:
    """GEMM2's NT output pieces of one tile: the Program's epilogue ops, or fp32 partials under an H split.
    ``in_slot``: one TMEM slot holds every piece (one wait), else one slot per piece."""
    w("rows = row0 + tl.arange(0, BM)")
    row_vars = {}
    if rows_ch is not None:
        rows_ch.wait_at(w, "0", "0")
        for v in part.rows:
            w(f"rv_{v} = tlx.local_load({v}_rv[0])")
            row_vars[v] = f"rv_{v}"
    if in_slot:
        acc.wait_at(w, "0", "0")
    with w.block("for j in tl.static_range(NT):"):
        w("cols = (col_tile0 + j) * BN + tl.arange(0, BN)")
        if not in_slot:
            acc.wait_at(w, "j", "0")
        w(f"acc = tlx.local_load({acc.buffers[0].name}[j])")
        if splits > 1:
            Partial(c2.out, "", splits, (prog.axes[r2.m], prog.axes[r2.n])).store(w, "acc_ws", "split", "acc")
        else:
            ectx = TileContext(prog, r2, w, {c2.out: "acc", **row_vars}, hbm)
            ectx.emit(part.epilogue)
            for v in stored:
                if v in {op.out for op in part.epilogue} or v == c2.out:
                    ectx.store(v)


def _row_vectors(part: StreamPartition, cfg1: GemmConfig, splits: int) -> Channel | None:
    """[BM, 1] statistics from the transform role to the epilogue (none under an H split: the combine has them)."""
    if not part.rows or splits > 1:
        return None
    bufs = tuple(Buffer(f"{v}_rv", (cfg1.block_m, 1), "fp32", Space.SMEM, 1) for v in part.rows)
    return Channel("rowvec", bufs, "xform", "epilogue")


def _stream_finish(prog: Program, name: str, sh: _StreamShape, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig,
                   stored: list[str], hbm: set[str], operands: list[Operand], bufs: list[Buffer],
                   channels: list[Channel], tasks: list[Task], setup: Writer,
                   defaults: RowDefaults = DEFAULT.row_defaults) -> list[Launch]:
    """The STREAM program mapping (row block, n-group, H split), its launch, and the H-split combine."""
    r1, r2, part, splits = sh.r1, sh.r2, sh.part, cfg2.h_splits
    n_groups = prog.axes[r2.n] // (cfg2.block_n * cfg2.n_per_program)
    prologue = Writer()
    prologue("pid = tl.program_id(0)")
    prologue("split = pid % H_SPLITS")
    prologue("rest = pid // H_SPLITS")
    prologue("row0 = (rest // N_GROUPS) * BM")
    prologue("col_tile0 = (rest % N_GROUPS) * NT")
    prologue("h0 = split * H_LOCAL")
    launch = _finish(
        prog, name, operands, hbm, stored, part.ops, bufs, channels, tasks, prologue, {
            "BM": cfg1.block_m, "BN": cfg2.block_n, "BH": cfg1.block_n, "BK": cfg1.block_k, "NT": cfg2.n_per_program,
            "K_TILES": prog.axes[r1.k] // cfg1.block_k, "H_TILES": sh.h_tiles, "N_GROUPS": n_groups, "H_SPLITS": splits,
            "H_LOCAL": sh.h_tiles // splits
        }, (prog.axes[r1.m] // cfg1.block_m * n_groups * splits, ))
    launch.kernel.barrier_setup = setup
    if splits == 1:
        return [launch]
    acc, reds = _h_partials(prog, part, r1, r2, c2, splits, name)
    # Every slot is written before the combine reads it: no zeroing.
    ws = {p.workspace: p.spec() for p in (acc, *reds)}
    launch.kernel.params += ["acc_ws"] + [f"red_{r.out}_ws" for r in part.reduces]
    launch.args += list(ws)
    launch.workspaces = ws
    combine = _split_combine(prog, part, r1, r2, c2, stored, splits, f"{name}_combine", acc, reds, defaults)
    launch.partition = Partition(r1.n, prog.axes[r1.n], splits, (acc, *reds), "split = pid % H_SPLITS: H_LOCAL "
                                 "bound-axis tiles per program", combine.kernel.name,
                                 tuple(op.fn for op in part.post + part.epilogue))
    launch.partition.check(launch, combine)
    return [launch, combine]


def _check_recipe(recipe: CompositionRecipe) -> None:
    """Reject recipe combinations with no mechanism behind them, naming what is missing."""
    if recipe.mode not in (ChainMode.STREAM, ChainMode.SLAB):
        raise ValueError(f"recipe {recipe.id}: mode {recipe.mode.value} has no recipe realization")
    if recipe.mode is ChainMode.STREAM and recipe.ctas != 1:
        raise NotImplementedError(f"recipe {recipe.id}: no mechanism for a CTA-pair STREAM: a streamed hidden tile "
                                  "would have to be split across the pair's GEMM2 A halves every step")
    if recipe.mode is ChainMode.SLAB and recipe.residency is Residency.STREAMED:
        raise NotImplementedError(
            f"recipe {recipe.id}: no mechanism for a streamed SLAB intermediate: every consumer m tile reads every "
            "step of Z, so streaming Z needs all consumer accumulators live in TMEM at once or Z recomputed per tile")


def _check_mainloops(recipe: CompositionRecipe, cfg1: GemmConfig, cfg2: GemmConfig) -> None:
    pair = (Mainloop(cfg1.mainloop), Mainloop(cfg2.mainloop))
    if pair not in recipe.mainloops:
        # A recipe's mainloop pairs bound explicit strategies too, not only the search.
        raise ValueError(f"recipe {recipe.id} does not compose mainloops {pair[0].value}/{pair[1].value}")


def stream_compose(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig, s: Strategy,
                   stored: list[str], name: str, recipe: CompositionRecipe = STREAM_CONTRACTION_CHAIN,
                   defaults: RowDefaults = DEFAULT.row_defaults) -> list[Launch]:
    """A contraction chain built as ``recipe`` describes it (``Strategy.stream_impl="derived"``).

    The recipe chooses the producer's traversal (its output tiles along the bound axis), the consumer's (one
    output tile of NT pieces), the binding (producer n = consumer k), the consumer's A source (the transform
    role's on-chip output), where the intermediate and the row statistics live, and the roles' resources.
    This function realizes those choices with ``instantiate_gemm``, ``bind``, ``replace_operand_source``,
    the transform and epilogue roles and ``compose``; coordinates, the program mapping and barriers stay here.
    """
    _check_recipe(recipe)
    if recipe.mode is not ChainMode.STREAM:
        raise ValueError(f"recipe {recipe.id} realizes {recipe.mode.value}, not STREAM")
    _check_mainloops(recipe, cfg1, cfg2)
    sh = _stream_shape(prog, c1, c2, cfg1, cfg2)
    r1, r2, part = sh.r1, sh.r2, sh.part
    splits = cfg2.h_splits
    # Producer traversal: this program's bound-axis tiles.
    hseq = dataclasses.replace(_HIDDEN_SEQ, axis=r1.n)
    num_m = prog.axes[r1.m] // cfg1.block_m
    # tlx.ops' per-tile roles name their buffers and barriers; keep those names when GEMM1 runs them.
    names = {
        "a": "buffers_A", "b": "buffers_B", "ring": "A_smem", "acc": "tmem_buffers", "acc_ch": "tmem", "b_full":
        "B_smem_full"
    } if cfg1.mainloop == "tlx_ops_collab" else None
    g1 = instantiate_gemm(prog, c1, r1, "1", sh.block1,
                          {r1.m: "BM", r1.n: "BH", r1.k: "BK"}, cfg1.mainloop, cfg1.stages, hseq,
                          Seq("kt", "K_TILES",
                              r1.k), {r1.m: "row0", r1.k: "kt * BK", r1.n: "ht * BH"}, acc_depth=s.acc1_depth,
                          names=names, tile_id=("(row0 // BM)", "H_TILES", "h0 + hl", num_m, num_m * sh.h_tiles))
    # Consumer traversal: one output tile of NT pieces; their slots follow the consumer's MMA form.
    g2 = instantiate_gemm(prog, c2, r2, "2", sh.block2,
                          {r2.m: "BM", r2.n: "BN", r2.k: "BH"}, cfg2.mainloop, cfg2.stages, None,
                          Seq("kt", "H_TILES", r2.k), {r2.m: "row0", r2.n: "(col_tile0 + j) * BN", r2.k: "ht * BH"},
                          pieces=Pieces("j", "NT", cfg2.n_per_program, cfg2.mainloop == "tlx_ops_collab"))
    g1.regs = g2.regs = recipe.gemm_role_regs
    bind(g1, g2)
    # The intermediate is GEMM2's A: one hidden tile per slot (streamed), or the program's whole bound-axis
    # share in one slot that GEMM2 reads through per-step views (resident).
    resident = recipe.residency is Residency.RESIDENT
    width = sh.h_tiles // splits * cfg1.block_n
    if resident and (s.hidden_depth != 1 or width & (width - 1)):
        raise NotImplementedError("a resident hidden block is one slot of a power-of-two width")
    hid = Buffer("hid_smem", (cfg1.block_m, width if resident else cfg1.block_n), _DT[prog.values[c2.lhs].dtype],
                 Space.SMEM, s.hidden_depth)
    hids = Channel("hid", (hid, ), "", "")
    view = (lambda slot, k: f"tlx.local_slice(hid_smem[{slot}], [0, {k} * BH], [BM, BH])") if resident else None
    replace_operand_source(g2, "a", hids, resident_k=width if resident else None, view=view)
    rows_ch = _row_vectors(part, cfg1, splits)
    rows = [(rows_ch, ())] if rows_ch else []
    hbm: set[str] = set()
    cols = f"{g1.starts[r1.n]} + tl.arange(0, {g1.consts[r1.n]})"
    tr = recipe.transform_role
    xform = Role(
        Task("xform", tr.num_warps, tr.num_regs),
        [(hids, g2.source_domain(g2.a))] + rows, [(g1.acc_ch, (hseq, ))], lambda w: _transform_body(
            w, prog, part, r1, c1, c2, stored, g1.acc_ch, hids, rows_ch, hseq, cols, splits, hbm, g2.a))
    in_slot = g2.pieces.in_slot
    # The epilogue is the default task: its warps are the launch's (``KernelIR.num_warps``).
    epi = Role(Task("epilogue", 4, default=True), [], [(g2.acc_ch, () if in_slot else (g2.pieces, ))] + rows,
               lambda w: _stream_epilogue_body(w, prog, part, r2, c2, stored, g2.acc_ch, in_slot, rows_ch, splits, hbm))
    comp = compose([g1, g2], [epi, xform], [rows_ch] if rows_ch else [])
    launches = _stream_finish(prog, name, sh, c2, cfg1, cfg2, stored, hbm, g1.tma + g2.tma, comp.buffers, comp.channels,
                              comp.tasks, comp.barrier_setup, defaults)
    launches[0].kernel.links = [link.text() for link in comp.links]
    return launches


def _split_combine(prog: Program, part: StreamPartition, r1: AxisRoles, r2: AxisRoles, c2: Contract, stored: list[str],
                   splits: int, name: str, acc_p: Partial, red_ps: list[Partial],
                   defaults: RowDefaults = DEFAULT.row_defaults) -> Launch:
    """Sum the H-split partials in a fixed order, then run the deferred row-statistic and epilogue ops."""
    m_ext, n_ext = prog.axes[r2.m], prog.axes[r2.n]
    bm, bn = defaults.combine_block_m, min(defaults.combine_block_n, n_ext)
    for v, p in ((c2.out, acc_p), *((r.out, q) for r, q in zip(part.reduces, red_ps))):
        p.check_value(prog.values[v].dtype, tuple(prog.axes[a] for a in prog.values[v].axes))
    if m_ext % bm or n_ext % bn:
        raise NotImplementedError("combine tiles must divide the output")
    w = Writer()
    w("rows = tl.program_id(0) * BM + tl.arange(0, BM)")
    w("cols = tl.program_id(1) * BN + tl.arange(0, BN)")
    env = {c2.out: acc_p.combined(w, "acc_ws", "acc")}
    for r, p in zip(part.reduces, red_ps):
        env[r.out] = p.combined(w, f"red_{r.out}_ws", f"red_{r.out}")
    hbm: set[str] = set()
    ctx = TileContext(prog, r2, w, env, hbm)
    ctx.emit(part.post)
    ctx.emit(part.epilogue)
    outs = [v for v in stored if v in {op.out for op in part.epilogue} or v == c2.out]
    for v in outs:
        ctx.store(v)
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, outs, "_out")
    ws_params = ["acc_ws"] + [f"red_{r.out}_ws" for r in part.reduces]
    kernel = PlainKernel(name, ws_params + in_params + out_params, {"BM": bm, "BN": bn, "COMBINE": 1}, w)
    launch = Launch(kernel, [p.workspace for p in (acc_p, *red_ps)] + in_args + out_args, (m_ext // bm, n_ext // bn),
                    {})
    # One pass over every split's block (the cost model charges the traffic, as it does for split-K).
    launch.workspace_reads = {p.workspace: (1, p.bytes()) for p in (acc_p, *red_ps)}
    launch.combines = (acc_p, *red_ps)
    return launch


def _row_roles(prog: Program, ops: list) -> AxisRoles:
    """The [m, n] pair a row kernel walks: n is the reduced axis (or the innermost one), m the other."""
    axes = {a for op in ops for v in (op.out, *op.inputs) for a in prog.values[v].axes}
    reduced = {r.axes for r in ops if isinstance(r, Reduce)}
    if len(reduced) > 1 or any(len(a) != 1 for a in reduced):
        raise NotImplementedError("a row kernel reduces one axis")
    if reduced:
        n = next(iter(reduced))[0]
    else:
        n = max((prog.values[op.out].axes for op in ops), key=len)[-1]
    rest = axes - {n}
    if len(rest) != 1:
        raise NotImplementedError(f"a row kernel covers [m, n] values, not axes {sorted(axes)}")
    return AxisRoles((), rest.pop(), n, "")


@dataclasses.dataclass(frozen=True)
class RowConfig:
    """How a row kernel walks its rows; zeros pick a default from the extents."""

    # "resident": the padded row is one register tile; "chunked": BN-column chunks per sweep; "auto": by width;
    # "inductor": Inductor generates the kernel (``inductor.py``).
    mode: str = "auto"
    block_m: int = 0
    block_n: int = 0
    warps: int = 0
    # Software-pipelined chunk loop (chunked).
    stages: int = 1


def row_kernel(prog: Program, ops: list, stored: list[str], name: str, cfg: RowConfig = RowConfig(),
               partials: dict[str, Partial] | None = None, defaults: RowDefaults = DEFAULT.row_defaults) -> Launch:
    """Pointwise ops and full-row reductions over HBM values, as a plain row-blocked kernel.

    Each program owns ``BM`` rows. Reductions come in levels (LayerNorm's variance needs its mean);
    sweep ``L`` accumulates the level-``L`` reductions, and also computes and stores every per-element
    sink whose reductions are complete by then, so a sink is written in the earliest sweep that can
    compute it. A last sweep handles the remaining sinks.

    * resident: the whole row (padded to a power of two, predicated) is one register tile, so every
      input is loaded once and every value is computed once;
    * chunked: each sweep walks ``BN``-column chunks and recomputes its pointwise chain from loaded
      values; a sink stored by an earlier sweep is read back rather than recomputed.

    Reductions accumulate in fp32 in a fixed order. A split-K accumulator among the inputs (``partials``) is
    read as the sum of its partial workspaces, in split order, before any op uses it.
    """
    partials = {v: p for v, p in (partials or {}).items() if any(v in op.inputs for op in ops)}
    for v, p in partials.items():
        p.check_value(prog.values[v].dtype, tuple(prog.axes[a] for a in prog.values[v].axes))
    if cfg.mode == "inductor":
        return _inductor_rows(prog, ops, stored, name, partials)
    if cfg.mode not in ("auto", "resident", "chunked"):
        raise ValueError(f"unknown row kernel mode {cfg.mode!r}")
    r = _row_roles(prog, ops)
    m_ext, n_ext = prog.axes[r.m], prog.axes[r.n]
    padded = 1 << (n_ext - 1).bit_length()
    d = defaults
    mode = cfg.mode if cfg.mode != "auto" else "resident" if padded <= d.resident_max_cols else "chunked"
    resident = mode == "resident"
    if resident:
        bn = padded
        rows = [b for b in d.resident_block_m if m_ext % b == 0 and b * bn <= max(d.resident_tile_elems, bn)] or [1]
        bm = cfg.block_m or next((b for b in rows if m_ext // b >= d.programs_per_sm * num_sms()), rows[-1])
        warps = cfg.warps or min(d.max_warps, max(d.min_warps, bm * bn // d.elems_per_warp))
    else:
        bn = cfg.block_n or next((b for b in d.chunk_widths if n_ext % b == 0), 1)
        bm = cfg.block_m or 1
        warps = cfg.warps or 1
    if m_ext % bm or not resident and n_ext % bn:
        raise NotImplementedError("row kernel blocks must divide the rows and the row")
    produced = {op.out for op in ops}
    for v in {i for op in ops for i in op.inputs} - produced - set(partials):
        prog.input_layouts.setdefault(v, prog.values[v].axes)
    reduces = [op for op in ops if isinstance(op, Reduce)]
    level, after = _reduction_levels(ops)

    def on_row(v: str) -> bool:
        return r.n not in prog.values[v].axes

    def closure(targets: list[str], have: set[str]) -> list[Map]:
        return _map_closure(ops, targets, have)

    w = Writer()
    w("rows = tl.program_id(0) * BM + tl.arange(0, BM)")
    hbm: set[str] = set()
    env: dict[str, str] = {}
    have: set[str] = set()  # values every later sweep can use without recomputing them
    part_shapes = {}
    for v in partials:
        if prog.values[v].axes != (r.m, r.n) or partials[v].extents != (m_ext, n_ext):
            raise NotImplementedError(f"split-K partials of {v} must be laid out [m, n]")
        part_shapes[v] = (f"{v}_part", partials[v])
    sinks = [v for v in stored if v in produced and not on_row(v)]
    done: set[str] = set()
    shared = None
    sweeps: list[TileContext] = []
    if resident:
        w("cols = tl.arange(0, BN)")
        shared = TileContext(prog, r, w, env, hbm)
        shared.partials = part_shapes
        sweeps.append(shared)
        if bn != n_ext:
            w(f"cmask = cols < {n_ext}")
            shared.col_mask = "cmask"
    nlevels = max(level.values(), default=-1) + 1
    for lv in range(nlevels + 1):
        now = [op for op in reduces if level[op.out] == lv]
        ready = [v for v in sinks if v not in done and after[v] <= lv]
        if not now and not ready:
            continue
        with contextlib.ExitStack() as sweep:
            if resident:
                ctx = shared
            else:
                for op in now:
                    w(f"red_{op.out} = tl.zeros([BM, 1], tl.float32)")
                if done:
                    # Sinks an earlier sweep stored are read back; order those writes before the reads.
                    w("tl.debug_barrier()")
                chunks = n_ext // bn
                loop = f"tl.range({chunks}, num_stages={cfg.stages})" if cfg.stages > 1 else f"range({chunks})"
                sweep.enter_context(w.block(f"for ci in {loop}:"))
                w("cols = ci * BN + tl.arange(0, BN)")
                ctx = TileContext(prog, r, w, dict(env), hbm)
                ctx.partials = part_shapes
                sweeps.append(ctx)
            maps = closure([op.x for op in now] + ready, have)
            ctx.emit(maps)
            for v in ready:
                ctx.store(v)
            for op in now:
                x = f"({ctx.ref(op.x)}).to(tl.float32)"
                if ctx.col_mask:
                    x = f"tl.where({ctx.col_mask}[None, :], {x}, 0.0)"
                part = f"tl.sum({x}, axis=1)[:, None]"
                w(f"red_{op.out} = {part}" if resident else f"red_{op.out} += {part}")
        if resident:
            have.update(op.out for op in maps)
        else:
            for v in ready:
                prog.input_layouts[v] = prog.values[v].axes
                have.add(v)
        done.update(ready)
        for op in now:
            expr = f"red_{op.out}" + (f" / {n_ext}.0" if op.fn == "mean" else "")
            w(f"t_{op.out} = ({expr}).to({_TL[prog.values[op.out].dtype]})")
            env[op.out] = f"t_{op.out}"
            have.add(op.out)
        # Row vectors that are now computable (rstd from the variance, ...).
        rowops = [
            op for op in ops
            if isinstance(op, Map) and on_row(op.out) and op.out not in have and after[op.out] <= lv + 1
        ]
        TileContext(prog, r, w, env, hbm).emit(rowops)
        have.update(op.out for op in rowops)
    for v in stored:
        if v in produced and on_row(v):
            if v not in have:
                raise NotImplementedError(f"row vector {v} does not follow a reduction")
            TileContext(prog, r, w, env, hbm).store(v)
    outs = [v for v in stored if v in produced]
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, outs, "_out")
    part_params = [part_shapes[v][0] for v in partials]
    kernel = PlainKernel(name, part_params + in_params + out_params, {"BM": bm, "BN": bn, "ROWS": 1}, w,
                         num_warps=warps)
    launch = Launch(kernel, [partials[v].workspace for v in partials] + in_args + out_args, (m_ext // bm, ), {})
    launch.combines = tuple(partials.values())
    for v in partials:
        passes = sum(ctx.partial_loads.count(v) for ctx in sweeps)
        launch.workspace_reads[partials[v].workspace] = (passes, partials[v].bytes())
    return launch


def _column_roles(prog: Program, ops: list, partials: dict[str, Partial] | None) -> AxisRoles | None:
    """Roles of a unit whose reductions run over the leading axis of ``[a, c]`` values (column sums): rows walk
    ``a``, cols walk ``c``. None when the unit is not one (it then lowers as a row kernel)."""
    reduces = [op for op in ops if isinstance(op, Reduce)]
    if not reduces or len({r.axes for r in reduces}) != 1 or len(reduces[0].axes) != 1:
        return None
    a = reduces[0].axes[0]
    if any(r.fn not in ("sum", "mean") or len(prog.values[r.x].axes) != 2 or prog.values[r.x].axes[0] != a
           for r in reduces):
        return None
    c = prog.values[reduces[0].x].axes[1]
    axes = {x for op in ops for v in (op.out, *op.inputs) for x in prog.values[v].axes}
    if axes != {a, c} or any(i in (partials or {}) for op in ops for i in op.inputs):
        return None
    level, _ = _reduction_levels(ops)
    if any(level[r.out] for r in reduces):
        return None
    return AxisRoles((), a, c, "")


def column_kernels(prog: Program, ops: list, stored: list[str], names: tuple[str, str],
                   defaults: RowDefaults = DEFAULT.row_defaults, ragged: bool = False) -> list[Launch] | None:
    """Reductions over the leading axis ``a`` of ``[a, c]`` values, as an ``a``-partitioned kernel and a combine.

    Part ``p`` of the first kernel walks a contiguous range of ``a`` in ``[BM, BN]`` tiles (coalesced along
    ``c``), stores the per-element sinks, and writes an fp32 partial sum per column. The combine sums the parts
    in fixed order (the split-K contract), then runs the ops that follow the reductions. None when the extents
    allow no such partition; ``ragged`` also partitions an ``a`` that is no multiple of the tile, masking its end.
    """
    r = _column_roles(prog, ops, None)
    if r is None:
        return None
    m_ext, n_ext = prog.axes[r.m], prog.axes[r.n]
    bn = next((b for b in (128, 64, 32, 16) if n_ext % b == 0), 0)
    # Each thread keeps BM * BN / (32 * 8) fp32 running sums; the rows are reduced once, after the walk.
    bm, col_warps = 64, 8
    any_m = gfx950.is_target()
    pad = -(-m_ext // bm) * bm if ragged else m_ext
    if not bn or pad % (2 * bm) and not ragged:
        return None
    col_blocks = n_ext // bn
    # Two waves of ``programs_per_sm``: enough programs to hide load latency, few enough to keep the combine short.
    target, parts = 2 * defaults.programs_per_sm * num_sms(), 1
    while 2 * parts * col_blocks <= target and (pad % (2 * parts * bm) == 0 or ragged and pad > 2 * parts * bm):
        parts *= 2
    if parts < 2:
        return None
    rows_per_part = -(-pad // (parts * bm)) * bm
    ragged = rows_per_part * parts != m_ext
    reduces = [op for op in ops if isinstance(op, Reduce)]
    produced = {op.out for op in ops}
    for v in {i for op in ops for i in op.inputs} - produced:
        prog.input_layouts.setdefault(v, prog.values[v].axes)
    tile_sinks = [v for v in stored if v in produced and r.m in prog.values[v].axes]
    col_sinks = [v for v in stored if v in produced and r.m not in prog.values[v].axes]
    part_of = {
        op.out: Partial(op.out, f"{names[0]}_{op.out}_partials", parts, (n_ext, ),
                        scale=m_ext if op.fn == "mean" else None)
        for op in reduces
    }

    w = Writer()
    w("part = tl.program_id(0)")
    w("cols = tl.program_id(1) * BN + tl.arange(0, BN)")
    for op in reduces:
        w(f"acc_{op.out} = tl.zeros([BM, BN], tl.float32)")
    hbm: set[str] = set()
    # gfx950: row counts are arguments, so one compiled kernel serves every number of rows.
    sizes = {"STEPS": rows_per_part // bm, "M": m_ext} if any_m else {}
    steps, end = ("STEPS", "M") if any_m else (rows_per_part // bm, m_ext)
    with w.block(f"for it in range({steps}):"):
        w(f"rows = {'(part * STEPS + it) * BM' if any_m else f'part * {rows_per_part} + it * BM'} + tl.arange(0, BM)")
        ctx = TileContext(prog, r, w, {}, hbm)
        if ragged:
            w(f"rmask = rows < {end}")
            ctx.row_mask = "rmask"
        ctx.emit(_map_closure(ops, [op.x for op in reduces] + tile_sinks, set()))
        for v in tile_sinks:
            ctx.store(v)
        for op in reduces:
            x = f"({ctx.ref(op.x)}).to(tl.float32)"
            w(f"acc_{op.out} += " + (f"tl.where(rmask[:, None], {x}, 0.0)" if ragged else x))
    for op in reduces:
        w(f"tl.store({op.out}_ws + part * {n_ext} + cols[None, :], tl.sum(acc_{op.out}, axis=0)[None, :])")
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, tile_sinks, "_out")
    ws = {p.workspace: p.spec() for p in part_of.values()}
    producer = Launch(
        PlainKernel(names[0], [f"{v}_ws" for v in part_of] + in_params + out_params + list(sizes),
                    {"BM": bm, "BN": bn, "ROWS": 1}, w, num_warps=col_warps),
        list(ws) + in_args + out_args + list(map(str, sizes.values())), (parts, col_blocks), {})
    producer.workspaces = ws

    # The combine walks columns as its rows: a column vector is a [BM, 1] tile, as a partial's block is.
    rc = AxisRoles((), r.n, r.m, "")
    w = Writer()
    w("rows = tl.program_id(0) * BM + tl.arange(0, BM)")
    env = {}
    for op in reduces:
        expr = part_of[op.out].combined(w, f"{op.out}_ws", f"red_{op.out}")
        w(f"t_{op.out} = ({expr}).to({_TL[prog.values[op.out].dtype]})")
        env[op.out] = f"t_{op.out}"
    hbm = set()
    ctx = TileContext(prog, rc, w, env, hbm)
    post = _map_closure(ops, col_sinks, set(env))
    ctx.emit(post)
    for v in col_sinks:
        ctx.store(v)
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, col_sinks, "_out")
    combine = Launch(
        PlainKernel(names[1], [f"{v}_ws" for v in part_of] + in_params + out_params, {"BM": bn, "COMBINE": 1}, w,
                    num_warps=4),
        list(ws) + in_args + out_args, (col_blocks, ), {})
    combine.combines = tuple(part_of.values())
    combine.workspace_reads = {p.workspace: (1, p.bytes()) for p in part_of.values()}
    producer.partition = Partition(r.m, m_ext, parts, tuple(part_of.values()),
                                   f"part = program_id(0): {rows_per_part} contiguous rows of {r.m} per part", names[1],
                                   tuple(op.fn for op in post))
    producer.partition.check(producer, combine)
    return [producer, combine]


def _inductor_rows(prog: Program, ops: list, stored: list[str], name: str, partials: dict[str, Partial]) -> Launch:
    """The row unit as an Inductor-generated kernel: same inputs, partials and stored values as ``row_kernel``."""
    produced = {op.out for op in ops}
    leaves = sorted({i for op in ops for i in op.inputs} - produced - set(partials))
    for v in leaves:
        prog.input_layouts.setdefault(v, prog.values[v].axes)
    outs = [v for v in stored if v in produced]
    snapshot = copy.deepcopy(prog)
    key = inductor.unit_key(snapshot, ops, outs, leaves, partials)
    kernel = ExternalKernel(
        name, outs,
        lambda: inductor.compiled(key, lambda: inductor.row_function(snapshot, ops, outs, leaves, partials)),
        describe=lambda: inductor.unit_text(name, snapshot, ops, outs, leaves, partials, key))
    launch = Launch(kernel, [p.workspace for p in partials.values()] + leaves, (1, ), {})
    launch.combines = tuple(partials.values())
    # One pass is the least Inductor can read; its kernel split decides the actual count.
    launch.workspace_reads = {p.workspace: (1, p.bytes()) for p in partials.values()}
    return launch


def _finish(prog: Program, name: str, operands: list[Operand], hbm: set[str], stored: list[str], ops: list[Map],
            bufs: list[Buffer], channels: list[Channel], tasks: list[Task], prologue: Writer,
            constexprs: dict[str, int], grid: tuple[int, ...]) -> Launch:
    inside = {o.out for o in ops} | {o.out for o in prog.contracts()}
    outs = [v for v in stored if v in inside]
    in_params, in_args = _ptr_params(prog, sorted(hbm))
    out_params, out_args = _ptr_params(prog, outs, "_out")
    kernel = KernelIR(name, [o.desc for o in operands] + in_params + out_params, constexprs, bufs, channels, prologue,
                      tasks)
    descs = {o.desc: (o.value, list(o.blocks)) for o in operands}
    return Launch(kernel, [o.desc for o in operands] + in_args + out_args, grid, descs)


# ---------------------------------------------------------------------------
# Program -> launches.


def lower(prog: Program, strategy: Strategy, limits: DeviceLimits = BLACKWELL_LIMITS, only: set[str] | None = None,
          configs: Configs = DEFAULT, prefix: str = "torchtlx_next_k", partials: dict[str, Partial] | None = None,
          placements: dict[str, gfx950.Placement] | None = None) -> Lowered:
    """``only``: lower just the kernels covering these contractions (to validate one unit). ``partials``: inputs that
    are read as the combine of parts written elsewhere (``comm``: by other ranks); ``placements``: contractions that
    are lowered as a role."""
    # The hand-wired references import this module; they are loaded only when a strategy asks for one.
    from . import reference, registers

    prog = copy.deepcopy(prog)
    if strategy.block is not None:
        return Lowered(prog, [row_block(prog, f"{prefix}0", strategy.block)], [], "gfx950")
    contracts = prog.contracts()
    streamed = {k for k, v in strategy.modes.items() if v in (ChainMode.STREAM, ChainMode.SLAB)}
    order = [o.out for o in prog.ops]
    launches, scratch = [], []
    done: set[str] = set()
    covered: set[str] = set()
    near = nearest_contracts(prog)
    recipe_edges = {e for e, m in strategy.modes.items() if m in (ChainMode.STREAM, ChainMode.SLAB)}
    if set(strategy.recipes) - recipe_edges:
        raise ValueError(f"recipes named for edges that do not stream: {sorted(set(strategy.recipes) - recipe_edges)}")
    for e in strategy.recipes:
        mode = strategy.modes[e]
        pair = mode is ChainMode.SLAB and strategy.configs[e[0]].num_ctas == 2
        # The pair reference hand-wires exactly the CTA-pair recipe's structure, so it is checked against it.
        if not pair and (strategy.stream_impl if mode is ChainMode.STREAM else strategy.slab_impl) == "reference":
            raise ValueError(f"the reference {mode.value.upper()} implementation takes no recipe")

    def recipe_for(edge: tuple[str, str], mode: ChainMode) -> CompositionRecipe:
        ctas = strategy.configs[edge[0]].num_ctas if mode is ChainMode.SLAB else 1
        if edge in strategy.recipes:
            r = configs.recipe(strategy.recipes[edge])
            if r.mode is not mode:
                raise ValueError(f"recipe {r.id} realizes {r.mode.value}, the edge {edge} is {mode.value}")
            if r.ctas != ctas:
                raise ValueError(f"recipe {r.id} runs on {r.ctas} CTAs, the strategy on {ctas}")
            return r
        r = next((x for x in configs.recipes_for(mode) if x.ctas == ctas), None)
        if r is None:
            raise NotImplementedError(f"configs {configs.name!r} have no {mode.value.upper()} recipe on {ctas} CTAs")
        return r

    # Row units the search does not tune take the Configs' first row realization; no realization outside the
    # Configs is used, explicitly or by default (an Inductor-only Configs never falls back to generated kernels).
    realizations = configs.scheduling.row_realizations
    default_rows = RowConfig("inductor") if realizations[0] == "inductor" else RowConfig()
    for key, rc in strategy.rows.items():
        if ("inductor" if rc.mode == "inductor" else "generated") not in realizations:
            raise ValueError(f"configs {configs.name!r} do not offer the {rc.mode!r} row realization (rows after "
                             f"{key or 'inputs'}); they offer {list(realizations)}")
    fixed = reduced(prog)
    # Split-K accumulators: value -> its partials; a later row kernel combines them.
    partials = dict(partials or {})
    # Ops each row kernel runs, by kernel name (a split-K partition's downstream).
    row_ops: dict[str, tuple[str, ...]] = {}
    # Values a contraction reads through TMA must exist in HBM, even when computed from inputs alone.
    operands = {v for c in contracts for v in c.inputs if prog.producer(v) is not None} | set(prog.outputs)
    # Operands a single-GEMM epilogue stores (``epilogue_riders``); under any other realization a row kernel does.
    chained = {k for e in streamed for k in e}
    ridden = {
        v
        for v, k in _riders(prog).items()
        if k in strategy.configs and k not in chained and (only is None or k in only) and strategy.configs[k].split_k ==
        1 and not strategy.configs[k].row_epilogue and strategy.configs[k].mainloop not in gfx950.EXTERN
    }

    reg = registers.on_registers(limits)
    group_of = {c: g for g in strategy.groups for c in g}
    if not reg and (group_of or any(c.swap or c.operand_sum or c.map_a or c.programs_per_sm > 1
                                    for c in strategy.configs.values())):
        raise NotImplementedError("contraction groups, swapped or mapped operands, operand sums and several programs "
                                  "per SM need register accumulators")
    # Operand sums a split-K kernel takes over, by contraction; no row kernel computes them.
    sums: dict[str, registers.OperandSum] = {}
    for c in contracts if reg else []:
        cfg = strategy.configs.get(c.out)
        if cfg is not None and cfg.operand_sum and (only is None or c.out in only):
            s = registers.operand_sum(prog, registers.oriented(c, cfg.swap))
            if s is not None and not any(s.op.out == x.op.out for x in sums.values()):
                sums[c.out] = s
    held = {v for s in sums.values() for v in s.covered}
    # Column sums over a tile's rows that a row epilogue accumulates across its program's tiles, by contraction.
    col_sums = {
        c.out: registers.column_sums(prog, c)
        for c in contracts
        if reg and c.out in strategy.configs and strategy.configs[c.out].row_epilogue and (
            only is None or c.out in only)
    }
    held |= {v for s in col_sums.values() for x in s for v in x.covered}
    # Operands that only contractions which map them on chip read: nobody writes them to HBM.
    maps_a = {
        c.out: registers.oriented(c, strategy.configs[c.out].swap).lhs
        for c in contracts
        if reg and c.out in strategy.configs and strategy.configs[c.out].map_a
    }
    on_chip = {
        v
        for v in maps_a.values()
        if v not in prog.outputs and all(isinstance(u, Contract) and maps_a.get(u.out) == v for u in prog.users(v))
    }
    # And the maps that lead only to them: the operand maps recompute those from the leaves.
    for op in reversed(prog.ops):
        users = prog.users(op.out)
        if on_chip and isinstance(op, Map) and op.out not in prog.outputs and users and all(u.out in on_chip
                                                                                            for u in users):
            on_chip.add(op.out)
    operands -= on_chip

    def rows_after(key: str) -> list:
        """A row kernel for the ops no kernel absorbed whose contractions are all done: deferred epilogues,
        multi-contraction maps, and reductions over inputs alone (prologue norms). Input-only maps that need no
        reduction are left to the tiles that use them, which recompute them."""
        rest = [
            op for op in prog.ops if not isinstance(op, Contract) and op.out not in covered | held | prog.remat
            | on_chip and op.out not in ridden and near[op.out] <= done and (
                near[op.out] or op.out in fixed or op.out in operands)
        ]
        # A map waits for the row kernel of its users that combine more contractions, not yet done.
        ready, wait = {op.out for op in rest}, set()
        for op in reversed(rest):
            users = prog.users(op.out)
            if isinstance(op, Map) and near[op.out] and op.out not in operands and users and all(
                    u.out in wait or (not isinstance(u, Contract) and u.out not in ready and near[u.out] > near[op.out])
                    for u in users):
                wait.add(op.out)
        rest = [op for op in rest if op.out not in wait]
        if not rest:
            return []
        rest = _with_free_maps(prog, rest, near)
        # Not stored, so every kernel that reads one computes it.
        free = {
            op.out
            for op in rest
            if isinstance(op, Map) and not near[op.out] and op.out not in fixed and op.out not in operands
        }
        for group in _axis_groups(prog, rest):
            mine = {op.out for op in group}
            for op in reversed(rest):
                if op.out in mine:
                    mine.update(i for i in op.inputs if i in free)
            group = [op for op in rest if op.out in mine]
            row_stored = []
            for v in sorted(mine, key=order.index):
                if not near[v] and v not in fixed and v not in operands:
                    continue
                if v in prog.outputs:
                    row_stored.append(v)
                elif any(u.out not in mine for u in prog.users(v)):
                    row_stored.append(v)
                    scratch.append(v)
                    prog.input_layouts[v] = prog.values[v].axes
            cfg = strategy.rows.get(key, default_rows)
            names = (f"{prefix}{len(launches)}", f"{prefix}{len(launches)}_combine")
            # Column sums take the partitioned realization; the row options tune the [m, n] walk only.
            cols = None if cfg.mode == "inductor" or _column_roles(prog, group, partials) is None else \
                column_kernels(prog, group, row_stored, names, configs.row_defaults,
                               ragged=reg or gfx950.is_target())
            if cols:
                launches.extend(cols)
            else:
                launches.append(row_kernel(prog, group, row_stored, names[0], cfg, partials, configs.row_defaults))
            row_ops[launches[-1].kernel.name] = tuple(op.fn for op in group)
            covered.update(mine)
        return rest

    pdl = strategy.pdl and not gfx950.is_target()  # programmatic dependent launch is NVIDIA-only
    rows_after("")
    for launch in launches:
        launch.kernel.pdl = pdl
    for c in contracts:
        if c.out in done:
            continue
        nxt = next((d for d in contracts if (c.out, d.out) in streamed), None)
        if reg:
            if nxt is not None:
                raise NotImplementedError("register accumulators: STREAM and SLAB compose TMEM accumulators")
            names = group_of.get(c.out, (c.out, ))
            if only is not None and not set(names) & only:
                continue
            members, cfg = [x for x in contracts if x.out in names], strategy.configs[c.out]
            if any(strategy.configs[x.out] != cfg for x in members) or \
                    only is None and any(near[i] - done for x in members for i in x.inputs):
                raise NotImplementedError("contractions of one kernel share a config and start from ready operands")
            mine = {x.out: sums[x.out] for x in members if x.out in sums}
            inside = {x.out for x in members}
            for x in members:
                inside |= {o.out for o in region(prog, x.out, cfg.row_epilogue, riders=cfg.split_k == 1)}
                inside |= mine[x.out].covered if x.out in mine else set()
                inside |= {v for s in col_sums.get(x.out, ()) for v in s.covered}
            stored = []
            for v in sorted(inside, key=order.index):
                if v in prog.outputs:
                    stored.append(v)
                elif v in on_chip or not near[v] and v not in fixed and v not in operands:
                    continue
                elif any(u.out not in inside for u in prog.users(v)):
                    stored.append(v)
                    scratch.append(v)
                    prog.input_layouts[v] = prog.values[v].axes
            first, name = len(launches), f"{prefix}{len(launches)}"
            cols = col_sums.get(c.out, [])
            if any(p.out in stored for s in cols for p in s.pre):
                raise NotImplementedError("a value only a column sum computes is read elsewhere")
            if cols and len(members) > 1:
                raise NotImplementedError("column sums of a contraction group")
            launches.append(registers.reg_gemm(prog, members, cfg, stored, name, mine, cols))
            if cols:
                launches.append(registers.column_combine(prog, launches[-1], cols, stored, f"{name}_combine"))
            if cfg.split_k > 1:
                launches.append(
                    registers.split_combine(prog, members, cfg, launches[-1], mine, stored, f"{name}_combine"))
            done.update(x.out for x in members)
            covered.update(inside)
            rows_after(c.out)
            for launch in launches[first:]:
                launch.kernel.pdl = strategy.pdl
                usage = launch.kernel.usage()
                share = dataclasses.replace(limits, on_chip_bytes=limits.on_chip_bytes // cfg.programs_per_sm)
                if not usage.fits(share):
                    raise NotImplementedError(f"{launch.kernel.name} needs {usage}, over the on-chip budget")
            continue
        if nxt is not None and (c.scales or nxt.scales):
            raise NotImplementedError("scaled contractions run as standalone GEMMs; STREAM and SLAB take 16-bit "
                                      "operands only")
        group = [c] + ([nxt] if nxt is not None else [])
        if only is not None and not {g.out for g in group} & only:
            continue
        if nxt is not None and strategy.modes.get((c.out, nxt.out)) is ChainMode.STREAM:
            group_ops = stream_partition(prog, c, nxt).ops
        elif nxt is None:
            single = strategy.configs[c.out]
            if single.mainloop in gfx950.EXTERN:
                group_ops = gfx950.extern_region(prog, c)
            else:
                group_ops = region(prog, c.out, single.row_epilogue, single.split_k > 1, riders=True)
        else:
            group_ops = [o for g in group for o in region(prog, g.out)]
        inside = {o.out for o in group_ops} | {g.out for g in group}
        name = f"{prefix}{len(launches)}"
        split = nxt is None and strategy.configs[c.out].split_k > 1
        if split and c.out in prog.outputs:
            raise NotImplementedError("split-K: the raw accumulator cannot be a public output")
        stored = []
        for v in sorted(inside, key=order.index):
            if split and v == c.out:
                # Only partial sums exist; the next row kernel combines them.
                partials[v] = _split_k_partial(prog, c, strategy.configs[c.out], name)
            elif v in prog.outputs:
                stored.append(v)
            elif not near[v] and v not in fixed and v not in operands:
                continue  # an input-only map: every unit that uses it recomputes it (``region``, ``_with_free_maps``)
            elif any(u.out not in inside for u in prog.users(v)):
                stored.append(v)
                scratch.append(v)
                prog.input_layouts[v] = prog.values[v].axes
        first = len(launches)
        if nxt is not None and strategy.modes.get((c.out, nxt.out)) is ChainMode.SLAB and \
                strategy.configs[c.out].num_ctas == 2:
            args = (prog, c, nxt, strategy.configs[c.out], strategy.configs[nxt.out], stored, name)
            recipe = recipe_for((c.out, nxt.out), ChainMode.SLAB)
            if strategy.pair_slab_impl == "reference":
                launches.append(reference.pair_slab_chain(*args))
            elif strategy.pair_slab_impl == "derived":
                launches.append(pair_slab_compose(*args, recipe))
            else:
                raise ValueError(f"unknown pair_slab_impl {strategy.pair_slab_impl!r}")
        elif nxt is not None and strategy.modes.get((c.out, nxt.out)) is ChainMode.SLAB:
            args = (prog, c, nxt, strategy.configs[c.out], strategy.configs[nxt.out], stored, name)
            if strategy.slab_impl == "reference":
                launches.append(reference.slab_chain(*args))
            elif strategy.slab_impl == "derived":
                launches.append(slab_compose(*args, recipe_for((c.out, nxt.out), ChainMode.SLAB)))
            else:
                raise ValueError(f"unknown slab_impl {strategy.slab_impl!r}")
        elif nxt is None:
            cfg = strategy.configs[c.out]
            gen = gfx950.single_gemm if gfx950.is_mainloop(cfg.mainloop) else \
                single_gemm_tlx_ops if cfg.mainloop.startswith("tlx_ops") else single_gemm
            place = {"place": placements[c.out]} if c.out in (placements or {}) else {}
            launches.append(gen(prog, c, cfg, stored, name, **place))
        else:
            cfg1, cfg2 = strategy.configs[c.out], strategy.configs[nxt.out]
            if strategy.stream_impl == "reference":
                launches.extend(reference.stream_chain(prog, c, nxt, cfg1, cfg2, strategy, stored, name))
            elif strategy.stream_impl == "derived":
                recipe = recipe_for((c.out, nxt.out), ChainMode.STREAM)
                launches.extend(
                    stream_compose(prog, c, nxt, cfg1, cfg2, strategy, stored, name, recipe, configs.row_defaults))
            else:
                raise ValueError(f"unknown stream_impl {strategy.stream_impl!r}")
        done.update(g.out for g in group)
        covered.update(inside)
        rows_after(c.out)
        for launch in launches[first:]:
            launch.kernel.pdl = pdl
            usage = launch.kernel.usage()
            if not usage.fits(limits):
                raise NotImplementedError(f"{launch.kernel.name} needs {usage}, over the on-chip budget")
    for launch in launches:
        p = launch.partition
        if p is None or p.combine_kernel:
            continue
        # A split-K partition is combined by the row kernel that realizes its partials, before the ops it runs.
        consumer = next((x for x in launches if set(x.combines) & set(p.partials)), None)
        if consumer is None:
            if only is None:
                raise NotImplementedError(f"{launch.kernel.name}: no row unit combines its split-K partials")
            continue  # unit validation: the combine belongs to the full plan
        launch.partition = dataclasses.replace(p, combine_kernel=consumer.kernel.name,
                                               downstream=row_ops.get(consumer.kernel.name, ()))
        launch.partition.check(launch, consumer)
    arch = "gfx950" if gfx950.is_target() else "sm90" if reg else "sm100"
    return Lowered(prog, launches, scratch, arch)
