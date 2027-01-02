"""Execution/schedule view: roles, channels, and the kernel they form.

A ``Channel`` is a ring of buffer slots between one producer role and one
consumer role, with a full and an empty mbarrier per slot. Both sides walk the
ring in the same sequence, so each derives slot and phase from a shared
sequence index; that index is the only coupling between two roles. Every
barrier wait and arrive in a generated kernel comes from a channel method.

A ``Task`` is one ``tlx.async_task`` role; a ``KernelIR`` is a set of buffers,
channels and tasks plus the program-id prologue.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterator

from .storage import Buffer, Space, Usage, usage


class Writer:

    def __init__(self, indent: int = 0) -> None:
        self.lines: list[str] = []
        self.level = indent

    def __call__(self, line: str = "") -> None:
        self.lines.append("    " * self.level + line if line else "")

    @contextlib.contextmanager
    def block(self, header: str) -> Iterator[None]:
        self(header)
        self.level += 1
        try:
            yield
        finally:
            self.level -= 1

    def extend(self, other: Writer) -> None:
        for line in other.lines:
            self.lines.append("    " * self.level + line if line else "")

    def text(self) -> str:
        return "\n".join(self.lines)


@dataclasses.dataclass
class Channel:
    name: str
    # Buffers whose slots this channel guards; all share ``depth``.
    buffers: tuple[Buffer, ...]
    producer: str
    consumer: str
    # Arrivals that complete one slot transition on each side.
    full_arrivals: int = 1
    empty_arrivals: int = 1
    # CTA pair whose consumer releases slots on the leader CTA's barrier (collaborative 2-CTA MMA).
    release_to_leader: bool = False
    # CTA pair whose writer publishes on the leader CTA's barrier (both CTAs fill a slot the leader's MMA reads).
    publish_to_leader: bool = False
    # "cluster" when peers in a CTA pair arrive on these barriers.
    scope: str = "cta"
    # Buffer entries per slot: slot ``s`` holds entries ``s * pieces .. s * pieces + pieces - 1`` (output pieces
    # that share one operand tile: tlx.ops' ``N_PIECES``, or SLAB's row groups sharing one B tile).
    pieces: int = 1
    # The buffers that hold ``pieces`` entries per slot (the pieced operand); empty: every buffer.
    pieced: tuple[str, ...] = ()

    def entries(self, b: Buffer) -> int:
        """Entries of ``b`` per slot."""
        return self.pieces if not self.pieced or b.name in self.pieced else 1

    @property
    def depth(self) -> int:
        b = self.buffers[0]
        return b.depth // self.entries(b)

    def check(self) -> None:
        """Structural legality only. Sequence compatibility of the two sides, arrival counts of imported
        roles, async MMA completion and deadlock freedom are not established here."""
        if not self.buffers:
            raise ValueError(f"channel {self.name} guards no buffer")
        if self.pieces < 1 or self.full_arrivals < 1 or self.empty_arrivals < 1:
            raise ValueError(f"channel {self.name}: pieces and arrival counts must be positive")
        if any(b.depth % self.entries(b) for b in self.buffers):
            raise ValueError(f"channel {self.name}: a pieced buffer's depth is not a multiple of {self.pieces} pieces")
        depths = {b.depth // self.entries(b) for b in self.buffers}
        if len(depths) != 1:
            raise ValueError(f"channel {self.name}: buffers disagree on depth {sorted(depths)}")
        unknown = set(self.pieced) - {b.name for b in self.buffers}
        if unknown:
            raise ValueError(f"channel {self.name}: pieced buffers {sorted(unknown)} are not guarded")
        if self.pieces > 1 and (self.release_to_leader or self.scope != "cta"):
            raise NotImplementedError(f"channel {self.name}: N pieces per slot are single-CTA only")

    @property
    def slot_bytes(self) -> int:
        return sum(b.slot_bytes * self.entries(b) for b in self.buffers)

    @property
    def full(self) -> str:
        return f"{self.name}_full"

    @property
    def empty(self) -> str:
        return f"{self.name}_empty"

    def slot(self, w: Writer, seq: str) -> tuple[str, str]:
        b, p = f"{self.name}_b", f"{self.name}_p"
        if self.depth == 1:
            w(f"{b} = 0")
            w(f"{p} = ({seq}) & 1")
        else:
            w(f"{b} = ({seq}) % {self.depth}")
            w(f"{p} = (({seq}) // {self.depth}) & 1")
        return b, p

    def acquire_at(self, w: Writer, slot: str, phase: str) -> None:
        w(f"tlx.barrier_wait({self.empty}[{slot}], ({phase}) ^ 1)")

    def wait_at(self, w: Writer, slot: str, phase: str) -> None:
        w(f"tlx.barrier_wait({self.full}[{slot}], {phase})")

    def commit(self, w: Writer, slot: str, *, empty: bool = False, two_ctas: bool = False) -> None:
        """Arrive once every MMA issued so far has completed (on both CTAs of a pair with ``two_ctas``)."""
        pair = ", two_ctas=True" if two_ctas else ""
        w(f"tlx.tcgen05_commit({self.empty if empty else self.full}[{slot}]{pair})")

    def acquire(self, w: Writer, seq: str) -> str:
        """Producer side: wait until the slot for ``seq`` is free."""
        b, p = self.slot(w, seq)
        w(f"tlx.barrier_wait({self.empty}[{b}], {p} ^ 1)")
        return b

    def wait(self, w: Writer, seq: str) -> str:
        """Consumer side: wait until the slot for ``seq`` is filled."""
        b, p = self.slot(w, seq)
        w(f"tlx.barrier_wait({self.full}[{b}], {p})")
        return b

    def publish(self, w: Writer, slot: str) -> None:
        remote = ", remote_cta_rank=0" if self.publish_to_leader else ""
        w(f"tlx.barrier_arrive({self.full}[{slot}], 1{remote})")

    def release(self, w: Writer, slot: str) -> None:
        remote = ", remote_cta_rank=0" if self.release_to_leader else ""
        w(f"tlx.barrier_arrive({self.empty}[{slot}], 1{remote})")

    def alloc(self, w: Writer) -> None:
        scope = ', scope="cluster"' if self.scope == "cluster" else ""
        w(f"{self.full} = tlx.alloc_barriers(num_barriers={self.depth}, arrive_count={self.full_arrivals}{scope})")
        w(f"{self.empty} = tlx.alloc_barriers(num_barriers={self.depth}, arrive_count={self.empty_arrivals}{scope})")


@dataclasses.dataclass
class Task:
    name: str
    num_warps: int
    num_regs: int | None = None
    default: bool = False
    body: Writer = dataclasses.field(default_factory=Writer)
    # Copies of this role; each reads its index from ``tlx.async_task_replica_id()``.
    replicate: int = 1

    def header(self) -> str:
        if self.default:
            regs = f", num_regs={self.num_regs}" if self.num_regs else ""
            return f'with tlx.async_task("default"{regs}):'
        regs = f", num_regs={self.num_regs}" if self.num_regs else ""
        rep = f", replicate={self.replicate}" if self.replicate > 1 else ""
        return f"with tlx.async_task(num_warps={self.num_warps}{rep}{regs}):"


@dataclasses.dataclass
class KernelIR:
    name: str
    params: list[str]
    constexprs: dict[str, int]
    buffers: list[Buffer]
    channels: list[Channel]
    prologue: Writer
    tasks: list[Task]
    num_warps: int = 4
    # Barriers outside any channel (e.g. tlx.ops' B-full and CTA-pair barriers), emitted with the channels'.
    barrier_setup: Writer = dataclasses.field(default_factory=Writer)
    extra_barriers: int = 0
    # Cluster size; 2 launches CTA pairs (``ctas_per_cga=(2, 1, 1)``).
    num_ctas: int = 1
    # Launch register cap per thread; 0 leaves the compiler default.
    maxnreg: int = 0
    # Programmatic dependent launch: this kernel's setup overlaps the previous kernel's tail.
    pdl: bool = False
    # Channel endpoints and domains derived and checked by ``compose`` (empty for hand-wired kernels).
    links: list[str] = dataclasses.field(default_factory=list)

    def usage(self) -> Usage:
        return usage(self.buffers, 2 * sum(c.depth for c in self.channels) + self.extra_barriers)

    def validate(self) -> None:
        roles = {t.name for t in self.tasks}
        names = [b.name for b in self.buffers]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.name}: duplicate buffer names")
        for c in self.channels:
            if c.producer not in roles or c.consumer not in roles:
                raise ValueError(f"{self.name}: channel {c.name} names an unknown role")
            if c.producer == c.consumer:
                raise ValueError(f"{self.name}: channel {c.name} loops back to {c.producer}")
            if any(b.name not in names for b in c.buffers):
                raise ValueError(f"{self.name}: channel {c.name} guards unknown buffers")
            c.check()
        if sum(t.default for t in self.tasks) != 1:
            raise ValueError(f"{self.name}: need exactly one default task")

    def render(self) -> str:
        self.validate()
        w = Writer()
        w("@triton.jit")
        w(f"def {self.name}(")
        for p in self.params:
            w(f"    {p},")
        for k in self.constexprs:
            w(f"    {k}: tl.constexpr,")
        w("):")
        w.level += 1
        # Barriers precede TMEM allocation so a CTA-pair cluster sync fits between them.
        for c in self.channels:
            c.alloc(w)
        w.extend(self.barrier_setup)
        for b in sorted(self.buffers, key=lambda b: (b.space is Space.TMEM, b.alias is not None)):
            if b.alias is not None:
                w(f"{b.name} = {b.alias}")
                continue
            if b.space is Space.REG:
                continue
            storage = ", tlx.storage_kind.tmem" if b.space is Space.TMEM else ""
            w(f"{b.name} = tlx.local_alloc({b.shape}, {b.tl_dtype}, {b.depth}{storage})")
        w.extend(self.prologue)
        if self.pdl:
            # Setup above overlaps the previous kernel; inputs are read only past this wait.
            w("tl.extra.cuda.gdc_wait()")
            w("tl.extra.cuda.gdc_launch_dependents()")
        with w.block("with tlx.async_tasks():"):
            for t in sorted(self.tasks, key=lambda t: not t.default):
                with w.block(t.header()):
                    w.extend(t.body)
        return w.text()


@dataclasses.dataclass
class PlainKernel:
    """A non-warp-specialized Triton kernel (e.g. a split-reduction combine); no roles, channels or buffers."""

    name: str
    params: list[str]
    constexprs: dict[str, int]
    body: Writer
    num_warps: int = 4
    num_ctas: int = 1
    maxnreg: int = 0
    pdl: bool = False
    tasks: list = dataclasses.field(default_factory=list)
    channels: list = dataclasses.field(default_factory=list)
    buffers: list = dataclasses.field(default_factory=list)
    # Extra Triton launch options (keyword -> value), e.g. an AMD kernel's MFMA shape.
    options: dict[str, object] = dataclasses.field(default_factory=dict)

    def usage(self) -> Usage:
        return Usage(0, 0)

    def render(self) -> str:
        w = Writer()
        w("@triton.jit")
        w(f"def {self.name}(")
        for p in self.params:
            w(f"    {p},")
        for k in self.constexprs:
            w(f"    {k}: tl.constexpr,")
        w("):")
        w.level += 1
        if self.pdl:
            w("tl.extra.cuda.gdc_wait()")
            w("tl.extra.cuda.gdc_launch_dependents()")
        w.extend(self.body)
        return w.text()


@dataclasses.dataclass
class ExternalKernel:
    """A kernel another compiler realizes (Inductor): the plan calls ``fn(*args)`` and binds ``outputs``.

    ``build`` returns the callable; it is invoked once per process and unit (compilation happens on first call).
    """

    name: str
    outputs: list[str]
    build: object
    # What a dump records about the unit (``inductor.unit_text``).
    describe: object = None
    realizer: str = "inductor"
    # ``fn`` takes ``out_buf``: a buffer for its one output.
    takes_out: bool = False
    constexprs: dict = dataclasses.field(default_factory=lambda: {"ROWS": 1, "EXTERNAL": 1})
    params: list = dataclasses.field(default_factory=list)
    num_warps: int = 0
    num_ctas: int = 1
    maxnreg: int = 0
    pdl: bool = False
    tasks: list = dataclasses.field(default_factory=list)
    channels: list = dataclasses.field(default_factory=list)
    buffers: list = dataclasses.field(default_factory=list)

    def usage(self) -> Usage:
        return Usage(0, 0)

    def render(self) -> str:
        return f"# {self.name}: realized by {self.realizer} at first call; returns {', '.join(self.outputs)}"
