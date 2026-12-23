"""Composition mechanisms: GEMM instances, operand sources, sequence domains, and a derived topology.

A GEMM instance is a contraction with a tile config, a source per operand (TMA from HBM, or a channel
another role writes), the output tiles a program walks, and the reduction steps of each tile. A policy
instantiates GEMMs, binds one GEMM's output tiles to another's reduction steps (``bind``), and replaces
operand sources and accumulator consumers with other roles. ``compose`` then builds every GEMM's producer
and MMA roles, gives each channel the one role that writes it and the one that reads it, and checks that
both walk the same sequence (``Link``).

The producer loads exactly the TMA-sourced operands, so a GEMM whose A comes from another role gets a
B-only producer without a special case. tlx.ops' per-tile producer loads A and B together; it is used only
when both come from TMA.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterator

import torch

from .schedule import Channel, Task, Writer
from .semantic import Contract, Program
from .storage import Buffer, Space
from .tiling import AxisRoles

_DT = {
    torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32", torch.float8_e4m3fn: "fp8e4nv",
    torch.float8_e8m0fnu: "u8", torch.uint8: "u8"
}


@dataclasses.dataclass(frozen=True)
class Operand:
    """An MMA operand read from HBM by TMA into an SMEM ring."""

    value: str
    desc: str
    smem: str
    # Physical (HBM) axis order and the tile extent along each.
    layout: tuple[str, ...]
    blocks: tuple[int, ...]
    dtype: str
    # MMA wants (rows, cols); a physical order of (cols, rows) is read as a transposed view.
    trans: bool
    # L2 policy of its TMA loads ("evict_last" keeps a tensor a later GEMM rereads); "" leaves the default.
    eviction: str = ""
    # Loads complete on the leader CTA's barrier (CTA pair).
    two_ctas: bool = False

    def load(self, slot: str, starts: dict[str, str], bar: str) -> str:
        hints = (f', eviction_policy="{self.eviction}"' if self.eviction else "") + \
            (", two_ctas=True" if self.two_ctas else "")
        return f"tlx.async_descriptor_load({self.desc}, {self.smem}[{slot}], {self.coords(starts)}, {bar}{hints})"

    @staticmethod
    def make(prog: Program, value: str, rows: str, cols: str, block: dict[str, int], desc: str, smem: str) -> Operand:
        """Batch axes must be outermost; each loads one batch element (block 1) per TMA copy."""
        layout = prog.input_layouts.get(value, prog.values[value].axes)
        if set(layout[-2:]) != {rows, cols} or len(layout) > 2 and any(a in (rows, cols) for a in layout[:-2]):
            raise NotImplementedError(f"operand {value}: layout {layout} needs its tile axes innermost")
        blocks = tuple(block.get(a, 1) if a in (rows, cols) else 1 for a in layout)
        return Operand(value, desc, smem, layout, blocks, _DT[prog.values[value].dtype], layout[-2] != rows)

    def buffer(self, depth: int) -> Buffer:
        return Buffer(self.smem, self.blocks[-2:], self.dtype, Space.SMEM, depth)

    def coords(self, starts: dict[str, str]) -> str:
        return "[" + ", ".join(starts[a] for a in self.layout) + "]"

    def mma(self, slot: str) -> str:
        v = f"{self.smem}[{slot}]"
        return f"tlx.local_trans({v})" if self.trans else v


def _load_step(w: Writer, ring: Channel, seq: str, loads: list[tuple[Operand, dict[str, str]]], ctas: int = 1) -> None:
    """One ring slot of TMA loads. A CTA pair's loads complete on the leader's barrier, which expects both halves."""
    slot = ring.acquire(w, seq)
    if ctas == 2:
        w(f"tlx.barrier_expect_bytes({ring.full}[{slot}], {2 * ring.slot_bytes}, pred=is_leader)")
    else:
        w(f"tlx.barrier_expect_bytes({ring.full}[{slot}], {ring.slot_bytes})")
    for op, starts in loads:
        w(op.load(slot, starts, f"{ring.full}[{slot}]"))


def _mma_step(w: Writer, ring: Channel, seq: str, a: Operand | str, b: Operand | str, acc: str, use_acc: str,
              ctas: int = 1) -> None:
    slot = ring.wait(w, seq)
    a_ref = a.mma(slot) if isinstance(a, Operand) else a
    b_ref = b.mma(slot) if isinstance(b, Operand) else b
    pair = "two_ctas=True, " if ctas == 2 else ""
    w(f"tlx.async_dot({a_ref}, {b_ref}, {acc}, use_acc={use_acc}, mBarriers=[{ring.empty}[{slot}]], {pair}"
      "out_dtype=tl.float32)")


# ---------------------------------------------------------------------------
# Sequence domains.


@dataclasses.dataclass(frozen=True)
class Seq:
    """A sequence a role walks: its index, extent and the Program axis whose tiles it enumerates.

    Both sides of a channel derive slot and phase from the same sequence index, so a channel is consistent
    only if its writer and its reader walk the same ``Seq``.
    """

    index: str
    extent: str
    axis: str | None = None
    # Tile coordinates derived from the index, for roles that address memory.
    setup: tuple[str, ...] = ()
    # Loop header (default ``for index in range(extent):``); a persistent loop counts ``index`` in pre/post.
    loop: str = ""
    pre: tuple[str, ...] = ()
    post: tuple[str, ...] = ()

    @property
    def header(self) -> str:
        return self.loop or f"for {self.index} in range({self.extent}):"


@dataclasses.dataclass(frozen=True)
class Pieces:
    """``count`` equal output pieces of one tile, indexed ``index`` over ``extent``, that share one operand tile.

    ``along="n"``: the pieces split the output's n axis and share the A tile (tlx.ops' ``N_PIECES``; STREAM's
    NT consumer pieces). ``along="m"``: they split m and share the B tile (SLAB's row groups). The pieced
    operand is loaded once per piece, the shared one once per slot.
    """

    index: str
    extent: str
    count: int
    # One ring slot and one TMEM slot hold every piece, or one slot per piece.
    in_slot: bool
    along: str = "n"

    @property
    def header(self) -> str:
        return f"for {self.index} in tl.static_range({self.extent}):"


Domain = tuple  # of Seq / Pieces, outermost first; () is one step


def linear(domain: Domain) -> str:
    """The row-major linear index of a domain: ``hl * K_TILES + kt``, ``(i * J + j) * K + k``."""
    out = ""
    for d in domain:
        if not out:
            out = d.index
        else:
            outer = f"({out})" if "+" in out else out
            out = f"{outer} * {d.extent} + {d.index}"
    return out or "0"


@contextlib.contextmanager
def walk(w: Writer, seq: Seq | None, coords: bool) -> Iterator[None]:
    """Open ``seq``'s loop (nothing for one step); ``coords`` emits its tile coordinates."""
    if seq is None:
        yield
        return
    for line in seq.pre:
        w(line)
    with w.block(seq.header):
        if coords:
            for line in seq.setup:
                w(line)
        yield
        for line in seq.post:
            w(line)


# ---------------------------------------------------------------------------
# GEMM instances and their sources.


@dataclasses.dataclass
class OnChip:
    """An operand another role writes into an SMEM channel.

    Two acquisition granularities over one channel protocol (writer publishes a full slot; the reading MMA
    role releases it by a ``tcgen05_commit`` once every MMA that reads it is issued):

    * streamed (``resident=False``): one slot per reduction step; the step's MMAs read the whole slot and
      release it (STREAM's hidden tile);
    * resident: one slot per item of the reader's outer domain, holding the operand's whole reduction
      extent; each step reads ``view(slot, k)``, a slice; the slot is released after the last tile of the
      item (SLAB's Z).
    """

    channel: Channel
    resident: bool = False
    # Resident only: the sub-tile a reduction step reads, from (slot expression, step index).
    view: Callable[[str, str], str] | None = None

    @property
    def buffer(self) -> Buffer:
        return self.channel.buffers[0]

    def operand(self, slot: str, k: str) -> str:
        """What step ``k`` reads: the whole slot, or (resident over several steps) its view."""
        return self.view(slot, k) if self.view is not None else f"{self.buffer.name}[{slot}]"


@dataclasses.dataclass
class Gemm:
    """One contraction's mainloop: operand sources, accumulator channel and the domains it walks."""

    tag: str
    contract: Contract
    roles: AxisRoles
    block: dict[str, int]
    # Constexpr names of the tile extents, per axis.
    consts: dict[str, str]
    mainloop: str
    stages: int
    a: Operand | OnChip
    b: Operand | OnChip
    acc: Buffer
    acc_ch: Channel
    # Output tiles one program walks (None: one tile, static TMEM slots), and each tile's reduction steps.
    tiles: Seq | None
    k: Seq
    # Tile coordinate per axis, for TMA loads.
    starts: dict[str, str]
    pieces: Pieces | None = None
    ring_name: str = ""
    # tlx.ops' producer tile id: (m tile, n tiles, n tile, m tiles, m x n tiles) with GROUP_SIZE_M=1.
    tile_id: tuple[str, str, str, int, int] | None = None
    b_full: str = ""
    producers: int = 1
    regs: int = 40
    # Items a persistent program walks around its tiles (SLAB's batch elements); None: one item.
    outer: Seq | None = None
    # 2: a CTA pair runs one cta_group::2 MMA per step, issued by the leader; each CTA holds its half of A's
    # rows, of B's columns and of the accumulator's rows (``block`` gives one CTA's rows and the pair's columns).
    ctas: int = 1

    @property
    def tma(self) -> list[Operand]:
        return [op for op in (self.a, self.b) if isinstance(op, Operand)]

    @property
    def onchip(self) -> list[tuple[str, OnChip]]:
        return [(w, op) for w, op in (("a", self.a), ("b", self.b)) if isinstance(op, OnChip)]

    @property
    def per_slot(self) -> int:
        return self.pieces.count if self.pieces and self.pieces.in_slot else 1

    def pieced(self, op: Operand) -> bool:
        """Whether ``op`` holds one entry per piece (the operand the pieces do not share)."""
        if not self.pieces:
            return False
        return op is (self.b if self.pieces.along == "n" else self.a)

    def _prefix(self, *ds: Seq | None) -> Domain:
        return tuple(d for d in (self.outer, *ds) if d is not None)

    def ring_domain(self) -> Domain:
        """Ring slots: one per k step of every tile, and per piece unless the slot holds all pieces."""
        tail = (self.pieces, ) if self.pieces and not self.pieces.in_slot else ()
        return self._prefix(self.tiles, self.k) + tail

    def acc_domain(self) -> Domain:
        """TMEM slots: one per tile, and per piece unless the slot holds all pieces."""
        tail = (self.pieces, ) if self.pieces and not self.pieces.in_slot else ()
        return self._prefix(self.tiles) + tail

    def source_domain(self, src: OnChip) -> Domain:
        """The steps at which an on-chip source's slots turn over: per reduction step, or per outer item."""
        return self._prefix() if src.resident else (self.k, )


def instantiate_gemm(prog: Program, c: Contract, roles: AxisRoles, tag: str, block: dict[str, int], consts: dict[str,
                                                                                                                 str],
                     mainloop: str, stages: int, tiles: Seq | None, k: Seq, starts: dict[str, str], *,
                     acc_depth: int = 1, pieces: Pieces | None = None, names: dict[str, str] | None = None,
                     acc_empty_arrivals: int = 1, tile_id: tuple[str, str, str, int, int] | None = None,
                     producers: int = 1, outer: Seq | None = None, ctas: int = 1) -> Gemm:
    """A GEMM whose operands both come from HBM through TMA."""
    nm = {
        "a": f"a{tag}_smem", "b": f"b{tag}_smem", "ring": f"ring{tag}", "acc": f"acc{tag}_tmem", "acc_ch": f"acc{tag}",
        "b_full": f"ring{tag}_b_full", **(names or {})
    }
    pair = ctas == 2
    a = dataclasses.replace(Operand.make(prog, c.lhs, roles.m, roles.k, block, f"a{tag}_desc", nm["a"]), two_ctas=pair)
    b_block = {**block, roles.n: block[roles.n] // 2} if pair else block
    b = dataclasses.replace(Operand.make(prog, c.rhs, roles.k, roles.n, b_block, f"b{tag}_desc", nm["b"]),
                            two_ctas=pair)
    n = pieces.count if pieces else 1
    acc = Buffer(nm["acc"], (block[roles.m], block[roles.n]), "fp32", Space.TMEM, acc_depth * n)
    acc_ch = Channel(nm["acc_ch"], (acc, ), f"mma{tag}", "", empty_arrivals=acc_empty_arrivals,
                     pieces=n if pieces and pieces.in_slot else 1, release_to_leader=pair,
                     scope="cluster" if pair else "cta")
    return Gemm(tag, c, roles, block, consts, mainloop, stages, a, b, acc, acc_ch, tiles, k, starts, pieces, nm["ring"],
                tile_id, nm["b_full"], producers, outer=outer, ctas=ctas)


def bind(p: Gemm, q: Gemm) -> None:
    """``p``'s output tiles along its n axis become ``q``'s reduction steps (GEMM1.block_n = GEMM2.block_k)."""
    n, k = p.roles.n, q.roles.k
    if n != k:
        raise NotImplementedError(f"{p.contract.out}'s n axis {n} is not {q.contract.out}'s reduction axis {k}")
    if p.tiles is None or p.tiles.axis != n:
        raise NotImplementedError("the producer GEMM must walk its output tiles along the bound axis")
    if p.block[n] != q.block[k] or p.starts[n] != q.starts[k]:
        raise ValueError("bound tiles must have one extent and one start coordinate")
    q.k = p.tiles


def replace_operand_source(g: Gemm, which: str, channel: Channel, axes: tuple[str, str] | None = None, *,
                           resident_k: int | None = None, view: Callable[[str, str], str] | None = None) -> None:
    """Operand ``which`` comes from another role's channel instead of TMA.

    The contract the MMA roles read: one SMEM buffer the channel owns (not an alias), one tile per slot, CTA
    scope, the other operand's dtype, and tiles laid out row-major: ``axes == (m, k)`` for A, ``(k, n)`` for
    B, with the GEMM's tile extents. A resident source (``resident_k``: the reduction extent one slot holds)
    is read one step at a time through ``view``.
    """
    if which not in ("a", "b"):
        raise ValueError(f"no operand {which!r}")
    r = g.roles
    rows, cols = (r.m, r.k) if which == "a" else (r.k, r.n)
    name = which.upper()
    if len(channel.buffers) != 1:
        raise NotImplementedError(f"{channel.name}: an on-chip operand channel guards one buffer")
    buf = channel.buffers[0]
    if buf.space is not Space.SMEM or buf.alias is not None:
        raise NotImplementedError(f"{channel.name}: an MMA reads its {name} from an SMEM buffer it owns")
    pair = g.ctas == 2
    if channel.pieces != 1 or channel.release_to_leader or (channel.scope != "cta") != pair:
        raise NotImplementedError(f"{channel.name}: one tile per slot on a single-CTA channel (a cluster channel "
                                  "exactly when a CTA pair reads it)")
    if (axes or (rows, cols)) != (rows, cols):
        raise NotImplementedError(f"{channel.name}: only a row-major [{rows}, {cols}] {name} tile, got axes {axes}")
    if (resident_k is None) != (view is None):
        raise ValueError(f"{channel.name}: a resident source needs both its reduction extent and a step view")
    extent = dict(g.block)
    if pair:
        # Each CTA of the pair holds half of B's columns.
        extent[r.n] //= 2
    if resident_k is not None:
        if resident_k % g.block[r.k]:
            raise ValueError(f"{channel.name}: {resident_k} rows of {r.k} do not split into {g.block[r.k]}-steps")
        extent[r.k] = resident_k
        if resident_k == g.block[r.k]:
            # One step: the step reads the whole slot (a slice must narrow its buffer).
            view = None
    want = (extent[rows], extent[cols])
    if buf.shape != want:
        raise ValueError(f"{channel.name} holds {buf.shape} tiles, {g.contract.out} reads {want}")
    other = g.b if which == "a" else g.a
    dtype = other.dtype if isinstance(other, Operand) else other.buffer.dtype
    if buf.dtype != dtype:
        raise ValueError(f"{channel.name} holds {buf.dtype}, {g.contract.out}'s operands are {dtype}")
    src = OnChip(channel, resident_k is not None, view)
    if which == "a":
        g.a = src
    else:
        g.b = src


# ---------------------------------------------------------------------------
# Roles and the derived topology.


@dataclasses.dataclass
class Role:
    """A task plus the channels it writes and reads, each on the domain it walks them."""

    task: Task
    writes: list[tuple[Channel, Domain]]
    reads: list[tuple[Channel, Domain]]
    body: Callable[[Writer], None]


@dataclasses.dataclass(frozen=True)
class Link:
    """A channel with its one writer and one reader, which walk ``domain`` (checked)."""

    channel: str
    producer: str
    consumer: str
    domain: str
    depth: int
    pieces: int
    # Open obligation: what signals and what releases a slot (not verified here).
    protocol: str = ""

    def text(self) -> str:
        return (f"link {self.channel}: {self.producer} -> {self.consumer} over [{self.domain}], depth {self.depth}" +
                (f", {self.pieces} pieces" if self.pieces > 1 else "") +
                (f"; {self.protocol}" if self.protocol else ""))


def _ring(g: Gemm) -> Channel | None:
    if not g.tma:
        return None
    pieced = [op for op in g.tma if g.pieced(op)] if g.per_slot > 1 else []
    bufs = tuple(op.buffer(g.stages * (g.per_slot if op in pieced else 1)) for op in g.tma)
    return Channel(g.ring_name, bufs, "", "", pieces=g.per_slot, pieced=tuple(op.smem for op in pieced),
                   scope="cluster" if g.ctas == 2 else "cta")


def _majors(g: Gemm) -> str:
    a_row = True if isinstance(g.a, OnChip) else not g.a.trans
    b_row = True if isinstance(g.b, OnChip) else not g.b.trans
    return f"A_ROW_MAJOR={a_row}, B_ROW_MAJOR={b_row}"


def _tlx_ops_producer(g: Gemm, ring: Channel, w: Writer) -> None:
    """tlx.ops' per-tile producer role, once per output tile; it loads A and B into one ring slot."""
    if g.tiles is None or g.tile_id is None or g.pieces is not None:
        raise NotImplementedError("tlx.ops' per-tile producer walks output tiles with one N piece")
    m_tile, n_tiles, n_tile, num_m, num_mn = g.tile_id
    r, c = g.roles, g.consts
    w("smem_cnt = 0")
    with walk(w, g.tiles, coords=False):
        # GROUP_SIZE_M=1 makes _compute_pid map this tile id to (row block, n tile).
        w(f"tile = {m_tile} * {n_tiles} + {n_tile}")
        w(f"smem_cnt = _process_tile_producer_inner(tile, {n_tiles}, {num_m}, {num_mn}, 1, {c[r.m]}, {c[r.n]}, "
          f"{c[r.k]}, 1, 0, {g.k.extent}, {ring.depth}, {g.a.desc}, {g.b.desc}, {g.a.smem}, {g.b.smem}, {ring.full}, "
          f"{g.b_full}, {ring.empty}, smem_cnt, 1, 0, 1, {_majors(g)})")


def _producer_body(g: Gemm, ring: Channel, w: Writer) -> None:
    """Load the TMA-sourced operands, one ring slot per step of ``ring_domain``; with pieces in one slot, the
    pieced operand once per piece and the shared one once."""
    if g.mainloop == "tlx_ops_collab" and len(g.tma) == 2 and g.pieces is None and g.outer is None:
        _tlx_ops_producer(g, ring, w)
        return
    p = g.pieces
    seq = linear(g.ring_domain())
    loads = [(op, g.starts) for op in g.tma]
    if g.producers > 1:
        w("role = tlx.async_task_replica_id()")

    def step() -> None:
        if g.producers > 1:
            with w.block(f"if ({seq}) % {g.producers} == role:"):
                _load_step(w, ring, seq, loads)
        else:
            _load_step(w, ring, seq, loads, g.ctas)

    with walk(w, g.outer, coords=True), walk(w, g.tiles, coords=True), walk(w, g.k, coords=True):
        if p is not None and p.in_slot:
            slot = ring.acquire(w, seq)
            w(f"tlx.barrier_expect_bytes({ring.full}[{slot}], {ring.slot_bytes})")
            pieced = [op for op in g.tma if not ring.pieced or op.smem in ring.pieced]
            with w.block(p.header):
                for op in pieced:
                    w(f"tlx.async_descriptor_load({op.desc}, {op.smem}[{slot} * {p.extent} + {p.index}], "
                      f"{op.coords(g.starts)}, {ring.full}[{slot}])")
            for op in g.tma:
                if op not in pieced:
                    w(f"tlx.async_descriptor_load({op.desc}, {op.smem}[{slot}], {op.coords(g.starts)}, "
                      f"{ring.full}[{slot}])")
        elif p is not None:
            with w.block(p.header):
                step()
        else:
            step()


def _tlx_ops_mma(g: Gemm, ring: Channel, w: Writer) -> None:
    """tlx.ops' per-tile MMA role. An on-chip A is its own channel (``A_BUFFERS``); its slot is the k-step
    count, which starts at 0 only for one tile per program. A resident B (``B_VIEW``) is held around the
    tiles of an outer item and read one step at a time; the ring then carries A alone."""
    onchip = isinstance(g.a, OnChip)
    resident_b = isinstance(g.b, OnChip) and g.b.resident
    if (isinstance(g.b, OnChip) and not resident_b) or (onchip and g.a.resident) or (g.pieces
                                                                                     and g.pieces.along != "n"):
        raise NotImplementedError("tlx.ops' MMA role: an on-chip A is streamed, an on-chip B resident, no M pieces")
    if g.ctas != 1:
        raise NotImplementedError("tlx.ops' MMA role composes single CTAs")
    if onchip and g.tiles is not None:
        raise NotImplementedError("an on-chip A on tlx.ops' MMA role needs one tile per program")
    p = g.pieces
    if p is not None and not p.in_slot:
        raise NotImplementedError("tlx.ops' MMA role holds every N piece in one slot")
    if resident_b and (p is not None or onchip):
        raise NotImplementedError("tlx.ops' MMA role reads a resident B with a TMA A and one piece")
    a_buf = g.a.buffer.name if onchip else g.a.smem
    a_full, b_full = (g.a.channel.full, ring.full) if onchip else (ring.full, g.b_full)
    opts = _majors(g)
    if onchip:
        opts += f", A_BUFFERS={g.a.channel.depth}, A_empty_bars={g.a.channel.empty}"
    if p is not None:
        opts += f", N_PIECES={p.extent}"
    acc = g.acc_ch
    held = {}

    def call(cur: str, wph: str, cnt: str) -> str:
        b_buf = g.b.buffer.name if resident_b else g.b.smem
        extra = (f", B_VIEW={g.block[g.roles.k]}, B_VIEW_N={g.block[g.roles.n]}, B_VIEW_SLOT={held['b']}"
                 if resident_b else "")
        return (f"_process_tile_mma_inner(0, {g.k.extent}, {ring.depth}, 1, {acc.depth}, {a_buf}, {b_buf}, "
                f"{g.acc.name}, {a_full}, {b_full}, {ring.empty}, {acc.full}, {cur}, {acc.empty}, {wph}, {cnt}, 1, "
                f"{opts}{extra})")

    if g.tiles is None and g.outer is None:
        w(call("0", "0", "0"))
        return
    w("smem_cnt = 0")
    with walk(w, g.outer, coords=False):
        if resident_b:
            held["b"] = g.b.channel.wait(w, linear(g.source_domain(g.b)))
        with walk(w, g.tiles, coords=False):
            w(f"cur, wph = _get_bufidx_phase({linear(g.acc_domain())}, {acc.depth})")
            w("smem_cnt = " + call("cur", "wph", "smem_cnt"))
        if resident_b:
            g.b.channel.commit(w, held["b"], empty=True)


def _own_mma(g: Gemm, ring: Channel, w: Writer) -> None:
    """The re-emitted MMA loop: one async_dot per piece per k step.

    A streamed on-chip slot is released by a commit after the step's last MMA; a resident one is acquired per
    outer item and released by a commit after the item's last tile; each TMEM slot is published by a commit
    after the tile's last k step. M pieces (one slot) issue every piece's MMA, then one commit frees the ring
    slot."""
    p, acc = g.pieces, g.acc_ch
    along_n = p is not None and p.along == "n"
    if along_n and (p.in_slot or g.tiles is not None):
        raise NotImplementedError("re-emitted MMA: N pieces take one TMEM slot each, one tile per program")
    if p is not None and p.along == "m" and not p.in_slot:
        raise NotImplementedError("re-emitted MMA: M pieces share one ring slot and one TMEM slot")
    streamed = [(x, src) for x, src in g.onchip if not src.resident]
    resident = [(x, src) for x, src in g.onchip if src.resident]
    if streamed and g.tiles is not None:
        # The slot is read at the k index alone, which restarts per tile; the writer's sequence would advance.
        raise NotImplementedError("an on-chip A on the re-emitted MMA role needs one tile per program")
    if g.ctas == 2 and (p is not None or streamed):
        raise NotImplementedError("a CTA pair's re-emitted MMA takes no pieces and no streamed on-chip operand")
    seq = linear(g.ring_domain())
    pair = g.ctas == 2
    # A CTA pair's MMAs and commits are issued by the leader alone; both CTAs' barriers see the commits.
    leader = w.block("if is_leader:") if pair else contextlib.nullcontext()
    with leader, walk(w, g.outer, coords=False):
        held = {x: src.channel.wait(w, linear(g.source_domain(src))) for x, src in resident}
        with walk(w, g.tiles, coords=False):
            if g.tiles is not None or g.outer is not None:
                slot = acc.acquire(w, linear(g.acc_domain()))
            elif along_n:
                with w.block(p.header):
                    acc.acquire_at(w, p.index, "0")
            else:
                slot = "0"
                acc.acquire_at(w, slot, "0")
            with walk(w, g.k, coords=False):
                refs: dict[str, Operand | str] = {"a": g.a, "b": g.b}
                for x, src in streamed:
                    held[x] = src.channel.wait(w, g.k.index)
                for x, src in g.onchip:
                    refs[x] = src.operand(held[x], g.k.index)
                use = f"{g.k.index} > 0"
                if along_n:
                    with w.block(p.header):
                        _mma_step(w, ring, seq, refs["a"], refs["b"], f"{g.acc.name}[{p.index}]", use)
                elif p is not None:
                    rslot = ring.wait(w, seq)
                    with w.block(p.header):
                        a_ref = refs["a"]
                        if isinstance(a_ref, Operand):
                            a_ref = a_ref.mma(f"{rslot} * {p.extent} + {p.index}")
                        b_ref = refs["b"].mma(rslot) if isinstance(refs["b"], Operand) else refs["b"]
                        w(f"tlx.async_dot({a_ref}, {b_ref}, {g.acc.name}[{slot} * {p.extent} + {p.index}], "
                          f"use_acc={use}, out_dtype=tl.float32)")
                    ring.commit(w, rslot, empty=True)
                else:
                    _mma_step(w, ring, seq, refs["a"], refs["b"], f"{g.acc.name}[{slot}]", use, g.ctas)
                for x, src in streamed:
                    src.channel.commit(w, held[x], empty=True)
            if along_n:
                with w.block(p.header):
                    acc.commit(w, p.index)
            else:
                acc.commit(w, slot, two_ctas=pair)
        for x, src in resident:
            src.channel.commit(w, held[x], empty=True, two_ctas=pair)


def gemm_roles(g: Gemm) -> tuple[list[Role], list[Role], list[Channel]]:
    """(producer roles, MMA roles, channels in dataflow order: on-chip sources, ring, accumulator)."""
    ring = _ring(g)
    if ring is None:
        raise NotImplementedError("a GEMM with no TMA operand has no ring")
    mma_reads = [(ring, g.ring_domain())]
    for _, src in g.onchip:
        mma_reads.append((src.channel, g.source_domain(src)))
    mma_fn = _tlx_ops_mma if g.mainloop == "tlx_ops_collab" else _own_mma
    mma = Role(Task(f"mma{g.tag}", 1, g.regs), [(g.acc_ch, g.acc_domain())], mma_reads, lambda w: mma_fn(g, ring, w))
    load = Role(Task(f"load{g.tag}", 1, g.regs, replicate=g.producers), [(ring, g.ring_domain())], [],
                lambda w: _producer_body(g, ring, w))
    channels = [src.channel for _, src in g.onchip] + [ring, g.acc_ch]
    return [load], [mma], channels


def _domain_text(d: Domain) -> str:
    return ", ".join(f"{x.index}<{x.extent}" for x in d) or "one step"


_PROTOCOL = {
    "ring":
    "full: TMA transaction bytes; empty: completion of the slot's last MMA (mBarriers)",
    "acc":
    "full: tcgen05_commit after the tile's last MMA; empty: reader arrives after its TMEM load",
    "onchip":
    "full: writer arrives after local_store and fence_async_shared; empty: tcgen05_commit after "
    "every MMA of the k step (all N pieces)",
    "resident":
    "full: writer arrives after storing every slice and fence_async_shared; empty: tcgen05_commit after "
    "the last MMA of the outer item's last tile",
}


def derive_links(roles: list[Role], channels: list[Channel], protocols: dict[str, str] | None = None) -> list[Link]:
    """Give every channel its writer and reader from the roles' declarations, and check both walk one domain."""
    links = []
    for ch in channels:
        writers = [(r, d) for r in roles for c, d in r.writes if c is ch]
        readers = [(r, d) for r in roles for c, d in r.reads if c is ch]
        if len(writers) != 1 or len(readers) != 1:
            raise ValueError(f"channel {ch.name}: {len(writers)} writers and {len(readers)} readers, need one each")
        (w_role, w_dom), (r_role, r_dom) = writers[0], readers[0]
        if w_dom != r_dom:
            raise ValueError(f"channel {ch.name}: {w_role.task.name} writes over [{_domain_text(w_dom)}], "
                             f"{r_role.task.name} reads over [{_domain_text(r_dom)}]")
        ch.producer, ch.consumer = w_role.task.name, r_role.task.name
        links.append(
            Link(ch.name, ch.producer, ch.consumer, _domain_text(w_dom), ch.depth, ch.pieces, (protocols
                                                                                               or {}).get(ch.name, "")))
    return links


@dataclasses.dataclass
class Composition:
    """The pieces of one warp-specialized kernel: buffers, channels, tasks, extra barriers and checked links."""

    buffers: list[Buffer]
    channels: list[Channel]
    tasks: list[Task]
    barrier_setup: Writer
    links: list[Link]


def compose(gemms: list[Gemm], roles: list[Role], extra_channels: list[Channel],
            after: list[Role] | None = None) -> Composition:
    """Build each GEMM's producer and MMA roles, derive every channel's endpoints, then emit every body.

    Task order: ``roles`` (default first), MMA roles, producers, ``after``. Channels and buffers follow
    dataflow: per GEMM its on-chip sources, ring and accumulator, then ``extra_channels``.
    """
    loads, mmas, channels = [], [], []
    protocols: dict[str, str] = {}
    setup = Writer()
    for g in gemms:
        lo, mm, ch = gemm_roles(g)
        protocols[ch[-2].name], protocols[ch[-1].name] = _PROTOCOL["ring"], _PROTOCOL["acc"]
        for _, src in g.onchip:
            protocols[src.channel.name] = _PROTOCOL["resident" if src.resident else "onchip"]
        loads += lo
        mmas += mm
        channels += [c for c in ch if c not in channels]
        if g.mainloop == "tlx_ops_collab" and not isinstance(g.a, OnChip):
            # A and B land on one transaction-counted barrier; tlx.ops' roles take it under both names.
            setup(f"{g.b_full} = {ch[-2].full}")
    channels += [c for c in extra_channels if c not in channels]
    every = roles + mmas + loads + (after or [])
    links = derive_links(every, channels, protocols)
    for r in every:
        r.body(r.task.body)
    return Composition([b for c in channels for b in c.buffers], channels, [r.task for r in every], setup, links)
