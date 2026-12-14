"""Hand-wired reference kernels, kept only for A/A comparison with the composed realizations.

``stream_chain`` (STREAM), ``slab_chain`` (SLAB) and ``pair_slab_chain`` (CTA-pair SLAB) wire every role and
channel by hand. ``lower.stream_compose``, ``lower.slab_compose`` and ``lower.pair_slab_compose`` derive the
same topologies from GEMM instances and are the defaults; a ``Strategy`` selects these with ``stream_impl``,
``slab_impl`` or ``pair_slab_impl`` = "reference". This module is temporary duplication, not architecture.
"""

from __future__ import annotations

from .compose import Operand, _load_step, _mma_step
from .lower import (_DT, _TL, Buffer, Channel, Contract, GemmConfig, KernelIR, Launch, Program, Space, Strategy, Task,
                    TileContext, Writer, _HIDDEN_SEQ, _finish, _row_vectors, _sliced_epilogue, _stream_epilogue_body,
                    _stream_finish, _stream_shape, _transform_body, axis_roles, check_slab_outputs, num_sms, region,
                    region_sinks)


def slab_chain(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig, stored: list[str],
               name: str) -> Launch:
    """GEMM1's whole output stays in SMEM as GEMM2's B operand; one persistent program per batch element.

    ``Z[b, m1, n1] = sum_k1 A1 B1`` binds Z's m1 axis to GEMM2's reduction axis
    and Z's n1 axis to GEMM2's n axis, so Z is used as ``B2[k2, n2]`` without a
    transpose. GEMM2 sweeps its own m tiles against the resident slab, so
    nothing is recomputed. GEMM1 runs as ``m1 / 128`` row groups that share
    each B1 tile.
    """
    check_slab_outputs(prog, c1, c2, stored)
    r1, r2 = axis_roles(prog, c1), axis_roles(prog, c2)
    if r1.batch != r2.batch or len(r1.batch) > 1:
        raise NotImplementedError("SLAB needs one shared batch axis")
    if c2.rhs not in region_sinks(prog, c1.out, region(prog, c1.out)) or r2.k != r1.m or r2.n != r1.n:
        raise NotImplementedError("SLAB covers Z = GEMM1 epilogue used as GEMM2's B[k2 = m1, n2 = n1]")
    batch = r1.batch
    bvar = ["b"] if batch else []
    g_rows = 128
    d = prog.axes[r1.m]
    # n1 is padded to a power of two: TMA zero-fills the extra B1 columns and clips the stores.
    kp = 1 << (prog.axes[r1.n] - 1).bit_length()
    groups = d // g_rows
    if d % g_rows or kp > 256 or d % cfg2.block_k:
        raise NotImplementedError("SLAB needs m1 % 128 == 0, n1 % 16 == 0 and n1 <= 256")
    if d & (d - 1):
        raise NotImplementedError(f"SLAB's resident Z is one [{d}, {kp}] SMEM buffer: m1 must be a power of two")
    bz, bm2, bk2 = cfg1.block_k, cfg2.block_m, cfg2.block_k
    blk1 = {r1.m: g_rows, r1.n: kp, r1.k: bz}
    a1s = [Operand.make(prog, c1.lhs, r1.m, r1.k, blk1, "a1_desc", f"a1_smem{g}") for g in range(groups)]
    b1 = Operand.make(prog, c1.rhs, r1.k, r1.n, blk1, "b1_desc", "b1_smem")
    a2 = Operand.make(prog, c2.lhs, r2.m, r2.k, {r2.m: bm2, r2.k: bk2}, "a2_desc", "a2_smem")
    if b1.trans:
        raise NotImplementedError("SLAB expects B1 laid out [k1, n1]")
    ring1_bufs = tuple(a.buffer(cfg1.stages) for a in a1s) + (b1.buffer(cfg1.stages), )
    ring2_bufs = (a2.buffer(cfg2.stages), )
    z_dt = _DT[prog.values[c2.rhs].dtype]
    zbuf = Buffer("z_smem", (d, kp), z_dt, Space.SMEM, 1)
    accz = Buffer("accz_tmem", (g_rows, kp), "fp32", Space.TMEM, groups)
    accy = Buffer("accy_tmem", (bm2, kp), "fp32", Space.TMEM, cfg2.acc_buffers)
    ring1 = Channel("ring1", ring1_bufs, "load1", "mma1", empty_arrivals=1)
    acc1 = Channel("accz", (accz, ), "mma1", "zform", empty_arrivals=1)
    slab = Channel("slab", (zbuf, ), "zform", "mma2")
    ring2 = Channel("ring2", ring2_bufs, "load2", "mma2")
    acc2 = Channel("accy", (accy, ), "mma2", "epilogue", empty_arrivals=cfg2.epi_slices)
    nb = prog.axes[batch[0]] if batch else 1
    k1_tiles = -(-prog.axes[r1.k] // bz)
    m2_tiles = -(-prog.axes[r2.m] // bm2)
    k2_tiles = d // bk2
    loop = f"for b in range(pid, {nb}, NUM_SMS):" if batch else "for b in range(pid, 1, NUM_SMS):"
    st1 = {r1.k: "kt * BZ", r1.n: "0", **({batch[0]: "b"} if batch else {})}

    load1 = Task("load1", 1, 40)
    w = load1.body
    w("it = 0")
    with w.block(loop):
        with w.block("for kt in range(K1_TILES):"):
            slot = ring1.acquire(w, "it * K1_TILES + kt")
            w(f"tlx.barrier_expect_bytes({ring1.full}[{slot}], {ring1.slot_bytes})")
            for g, a in enumerate(a1s):
                w(f"tlx.async_descriptor_load(a1_desc, {a.smem}[{slot}], {a.coords({**st1, r1.m: str(g * g_rows)})}, "
                  f"{ring1.full}[{slot}])")
            w(f"tlx.async_descriptor_load(b1_desc, b1_smem[{slot}], {b1.coords(st1)}, {ring1.full}[{slot}])")
        w("it += 1")

    mma1 = Task("mma1", 1, 40)
    w = mma1.body
    w("it = 0")
    with w.block(loop):
        acc1.acquire_at(w, "0", "it & 1")
        with w.block("for kt in range(K1_TILES):"):
            slot = ring1.wait(w, "it * K1_TILES + kt")
            for g, a in enumerate(a1s):
                bars = f"mBarriers=[{ring1.empty}[{slot}]], " if g == groups - 1 else ""
                w(f"tlx.async_dot({a.mma(slot)}, b1_smem[{slot}], accz_tmem[{g}], use_acc=kt > 0, {bars}"
                  "out_dtype=tl.float32)")
        acc1.commit(w, "0")
        w("it += 1")

    zform = Task("zform", 4, 152)
    hbm: set[str] = set()
    w = zform.body
    w("it = 0")
    zdesc = {}
    with w.block(loop):
        acc1.wait_at(w, "0", "it & 1")
        slab.acquire_at(w, "0", "it & 1")
        w("tlx.async_descriptor_store_wait(0)")
        for g in range(groups):
            w(f"acc = tlx.local_load(accz_tmem[{g}])")
            if g == groups - 1:
                acc1.release(w, "0")
            ctx = TileContext(prog, r1, w, {c1.out: "acc"}, hbm)
            ctx.emit(region(prog, c1.out))
            view = f"tlx.local_slice(z_smem[0], [{g * g_rows}, 0], [{g_rows}, {kp}])"
            w(f"tlx.local_store({view}, {ctx.env[c2.rhs]})")
            w("tlx.fence_async_shared()")
            if c2.rhs in stored:
                zdesc[f"{c2.rhs}_desc"] = (c2.rhs, [1] * len(batch) + [g_rows, kp])
                lead = "b, " if batch else ""
                w(f"tlx.async_descriptor_store({c2.rhs}_desc, {view}, [{lead}{g * g_rows}, 0])")
        slab.publish(w, "0")
        w("it += 1")
    w("tlx.async_descriptor_store_wait(0)")
    if len(region(prog, c1.out)) != len([o for o in region(prog, c1.out) if o.fn == "cast"]):
        raise NotImplementedError("SLAB's Z epilogue supports casts only so far")

    load2 = Task("load2", 1, 40)
    w = load2.body
    w("it = 0")
    st2 = {r2.m: "t * BM2", r2.k: "j * BK2", **({batch[0]: "b"} if batch else {})}
    with w.block(loop):
        with w.block("for t in range(M2_TILES):"), w.block("for j in range(K2_TILES):"):
            slot = ring2.acquire(w, "(it * M2_TILES + t) * K2_TILES + j")
            w(f"tlx.barrier_expect_bytes({ring2.full}[{slot}], {ring2.slot_bytes})")
            w(f"tlx.async_descriptor_load(a2_desc, a2_smem[{slot}], {a2.coords(st2)}, {ring2.full}[{slot}])")
        w("it += 1")

    mma2 = Task("mma2", 1, 40)
    w = mma2.body
    w("it = 0")
    with w.block(loop):
        slab.wait_at(w, "0", "it & 1")
        with w.block("for t in range(M2_TILES):"):
            ys = acc2.acquire(w, "it * M2_TILES + t")
            with w.block("for j in range(K2_TILES):"):
                slot = ring2.wait(w, "(it * M2_TILES + t) * K2_TILES + j")
                w(f"tlx.async_dot({a2.mma(slot)}, tlx.local_slice(z_smem[0], [j * BK2, 0], [BK2, {kp}]), "
                  f"accy_tmem[{ys}], use_acc=j > 0, mBarriers=[{ring2.empty}[{slot}]], out_dtype=tl.float32)")
            acc2.commit(w, ys)
        slab.commit(w, "0", empty=True)
        w("it += 1")

    epi = Task("epilogue", 4, default=True)
    smem: list[Buffer] = []
    descs: dict[str, tuple[str, list[int]]] = {}
    w = epi.body
    w("it = 0")
    sw = kp // cfg2.epi_slices
    if sw & (sw - 1):
        raise NotImplementedError("epilogue slice width must be a power of two")
    with w.block(loop):
        with w.block("for t in range(M2_TILES):"):
            ys = acc2.wait(w, "it * M2_TILES + t")
            _sliced_epilogue(epi, prog, r2, c2.out, stored, hbm, f"accy_tmem[{ys}]", "t * BM2", "0", bm2, sw,
                             cfg2.epi_slices, "(it * M2_TILES + t)", smem, descs, None, (acc2, ys), tuple(bvar))
        w("it += 1")
    w("tlx.async_descriptor_store_wait(0)")
    if hbm:
        raise NotImplementedError("SLAB epilogues with pointer operands are not supported yet")

    prologue = Writer()
    prologue("pid = tl.program_id(0)")
    launch = _finish(
        prog, name, [], hbm, [], [],
        list(ring1_bufs) + [zbuf] + list(ring2_bufs) + [accz, accy] + smem, [ring1, acc1, slab, ring2, acc2],
        [epi, zform, mma1, mma2, load1, load2], prologue, {
            "BZ": bz, "BM2": bm2, "BK2": bk2, "K1_TILES": k1_tiles, "M2_TILES": m2_tiles, "K2_TILES": k2_tiles,
            "NUM_SMS": num_sms(), "NUM_TILES": nb, "GROUPS": groups, "KP": kp
        }, (min(nb, num_sms()), ))
    a1_block = list(a1s[0].blocks)
    all_descs = {
        "a1_desc": (c1.lhs, a1_block), "b1_desc": (c1.rhs, list(b1.blocks)), "a2_desc": (c2.lhs, list(a2.blocks)),
        **zdesc, **descs
    }
    for dname, spec in all_descs.items():
        launch.kernel.params.insert(len(launch.descriptors), dname)
        launch.args.insert(len(launch.descriptors), dname)
        launch.descriptors[dname] = spec
    return launch


def pair_slab_chain(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig, stored: list[str],
                    name: str) -> Launch:
    """SLAB on a CTA pair: both GEMMs are cta_group::2 MMAs issued by the leader.

    GEMM1 partitions Z by rows across the pair (each CTA holds m1 / 2 rows,
    all n1 columns); GEMM2 consumes Z as its B operand partitioned by columns
    (each CTA needs all m1 rows of its n1 half). The pair redistributes Z
    through DSMEM: each CTA keeps its own quarter and sends the other quarter
    to the peer. Producers in both CTAs load with ``two_ctas`` so completion
    lands on the leader, and consumers release slots on the leader's barriers.
    """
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
    bz, nzs, kch, nys = cfg1.block_k, cfg1.stages, cfg2.block_k, cfg2.stages
    if d % kch:
        raise NotImplementedError("GEMM2's k chunk must divide m1")
    yt = 2 * half
    nz = -(-prog.axes[r1.k] // bz)
    nyt = -(-prog.axes[r2.m] // yt)
    kc = d // kch
    ych = -(-kreal // 32)
    clusters = min(nb, num_sms() // 2)
    decode = ["s = i", "z0 = 0", f"z1 = {nz}", "t0 = 0", f"t1 = {nyt}"]
    for v, lay in ((c1.lhs, (bax, r1.k, r1.m)), (c1.rhs, (bax, r1.k, r1.n)), (c2.lhs, (bax, r2.m, r2.k))):
        if prog.input_layouts.get(v) != lay:
            raise NotImplementedError(f"pair SLAB expects {v} laid out {lay}")
    dt = _DT[prog.values[c1.lhs].dtype]
    zdt = _DT[prog.values[c2.rhs].dtype]
    y_val = region(prog, c2.out)[-1].out
    ydt = _DT[prog.values[y_val].dtype]
    bufs = [
        Buffer("ring_ze", (bz, half), dt, Space.SMEM, nzs),
        Buffer("ring_zd", (bz, kh), dt, Space.SMEM, nzs),
        Buffer("ring_y", (half, kch), dt, Space.SMEM, nys),
        Buffer("dzy", (d, kh), zdt, Space.SMEM, 1),
        Buffer("stage", (half, kh), zdt, Space.SMEM, 1),
        Buffer("stage_y", (half, 32), ydt, Space.SMEM, 2),
        Buffer("acc_z", (half, kp), "fp32", Space.TMEM, 1),
        Buffer("acc_y", (half, kp), "fp32", Space.TMEM, 2),
    ]
    by = {b.name: b for b in bufs}

    def ch(nm: str, b: list[str], prod: str, cons: str, full: int = 1, empty: int = 1) -> Channel:
        return Channel(nm, tuple(by[x] for x in b), prod, cons, full, empty, scope="cluster")

    z = ch("z", ["ring_ze", "ring_zd"], "loadz", "mmaz")
    y = ch("y", ["ring_y"], "loady", "mmay")
    accz = ch("accz", ["acc_z"], "mmaz", "epilogue", empty=2)
    dz = ch("dz", ["dzy"], "epilogue", "mmay", full=2)
    accy = ch("accy", ["acc_y"], "mmay", "epilogue", empty=2)
    setup = Writer()
    setup('dz_peer = tlx.alloc_barriers(num_barriers=1, arrive_count=1, scope="cluster")')
    loop = "for i in range(cluster, NITEMS, NUM_CLUSTERS):"
    ev_z = 'eviction_policy="evict_last"'

    epi = Task("epilogue", 4, default=True)
    w = epi.body
    w("it = 0")
    w("ycnt = 0")
    with w.block(loop):
        for line in decode:
            w(line)
        accz.wait_at(w, "0", "it & 1")
        w(f"z_lo = tlx.local_load(tlx.local_slice(acc_z[0], [0, 0], [{half}, {kh}]))")
        w(f"z_hi = tlx.local_load(tlx.local_slice(acc_z[0], [0, {kh}], [{half}, {kh}]))")
        w("tlx.barrier_arrive(accz_empty[0], 1, remote_cta_rank=0)")
        with w.block("if rank == 0:"):
            w("own = z_lo")
            w("peer = z_hi")
        with w.block("else:"):
            w("own = z_hi")
            w("peer = z_lo")
        # dzy and stage still feed the previous sample's GEMM2 MMAs and d_z stores.
        dz.acquire_at(w, "0", "it & 1")
        w("tlx.async_descriptor_store_wait(0, read_only=True)")
        w(f"own_dst = tlx.local_slice(dzy[0], [rank * {half}, 0], [{half}, {kh}])")
        w(f"tlx.local_store(stage[0], peer.to({_TL[prog.values[c2.rhs].dtype]}))")
        w("tlx.fence_async_shared()")
        w(f"tlx.barrier_expect_bytes(dz_peer[0], {half * kh * 2})")
        # Same view in the peer: its dzy rows for this CTA's m1 half, this CTA's columns of the peer's n1 half.
        w("tlx.async_remote_shmem_copy(dst=own_dst, src=stage[0], remote_cta_rank=1 - rank, barrier=dz_peer[0])")
        w(f"tlx.local_store(own_dst, own.to({_TL[prog.values[c2.rhs].dtype]}))")
        w("tlx.fence_async_shared()")
        w("tlx.barrier_wait(dz_peer[0], it & 1)")
        w("tlx.fence_async_shared()")
        w("tlx.barrier_arrive(dz_full[0], 1, remote_cta_rank=0)")
        if c2.rhs in stored:
            w(f'tlx.async_descriptor_store(z_out_desc, own_dst, [s, rank * {half}, rank * {kh}], '
              'eviction_policy="evict_first")')
            w(f'tlx.async_descriptor_store(z_out_desc, stage[0], [s, rank * {half}, (1 - rank) * {kh}], '
              'eviction_policy="evict_first")')
        with w.block("for t in range(t0, t1):"):
            yb = accy.wait(w, "ycnt")
            with w.block(f"for c in tl.static_range({ych}):"):
                w(f"yv = tlx.local_load(tlx.local_slice(acc_y[{yb}], [0, c * 32], [{half}, 32]))")
                with w.block(f"if c == {ych - 1}:"):
                    w(f"tlx.barrier_arrive(accy_empty[{yb}], 1, remote_cta_rank=0)")
                with w.block("if t == t0 and c == 0:"):
                    w("tlx.async_descriptor_store_wait(0, read_only=True)")
                with w.block("else:"):
                    w("tlx.async_descriptor_store_wait(1, read_only=True)")
                w(f"qb = (t * {ych} + c) % 2")
                w(f"tlx.local_store(stage_y[qb], yv.to({_TL[prog.values[y_val].dtype]}))")
                w("tlx.fence_async_shared()")
                w(f'tlx.async_descriptor_store(y_out_desc, stage_y[qb], [s, t * {yt} + rank * {half}, c * 32], '
                  'eviction_policy="evict_first")')
            w("ycnt += 1")
        w("it += 1")
    w("tlx.async_descriptor_store_wait(0)")

    mmaz = Task("mmaz", 1, 48)
    w = mmaz.body
    with w.block("if is_leader:"):
        w("zc = 0")
        w("it = 0")
        with w.block(loop):
            for line in decode:
                w(line)
            with w.block("for blk in range(z0, z1):"):
                zb = z.wait(w, "zc")
                w("zc += 1")
                with w.block("if blk == z0:"):
                    accz.acquire_at(w, "0", "it & 1")
                w(f"tlx.async_dot(tlx.local_trans(ring_ze[{zb}]), ring_zd[{zb}], acc_z[0], use_acc=blk > z0, "
                  f"mBarriers=[z_empty[{zb}]], two_ctas=True, out_dtype=tl.float32)")
            w("tlx.tcgen05_commit(accz_full[0], two_ctas=True)")
            w("it += 1")

    mmay = Task("mmay", 1, 48)
    w = mmay.body
    with w.block("if is_leader:"):
        w("yc = 0")
        w("ycnt = 0")
        w("it = 0")
        with w.block(loop):
            for line in decode:
                w(line)
            dz.wait_at(w, "0", "it & 1")
            with w.block("for t in range(t0, t1):"):
                yb = accy.acquire(w, "ycnt")
                with w.block(f"for j in tl.static_range({kc}):"):
                    ys = y.wait(w, "yc")
                    w("yc += 1")
                    w(f"tlx.async_dot(ring_y[{ys}], tlx.local_slice(dzy[0], [j * {kch}, 0], [{kch}, {kh}]), "
                      f"acc_y[{yb}], use_acc=j > 0, mBarriers=[y_empty[{ys}]], two_ctas=True, out_dtype=tl.float32)")
                w(f"tlx.tcgen05_commit(accy_full[{yb}], two_ctas=True)")
                w("ycnt += 1")
            w("tlx.tcgen05_commit(dz_empty[0], two_ctas=True)")
            w("it += 1")

    loadz = Task("loadz", 1, 48)
    w = loadz.body
    w("zc = 0")
    with w.block(loop):
        for line in decode:
            w(line)
        with w.block("for blk in range(z0, z1):"):
            zb = z.acquire(w, "zc")
            w("zc += 1")
            w(f"tlx.barrier_expect_bytes(z_full[{zb}], {2 * bz * (half + kh) * 2}, pred=is_leader)")
            w(f"tlx.async_descriptor_load(e_z_desc, ring_ze[{zb}], [s, blk * {bz}, rank * {half}], z_full[{zb}], "
              f"{ev_z}, two_ctas=True)")
            w(f"tlx.async_descriptor_load(g_desc, ring_zd[{zb}], [s, blk * {bz}, rank * {kh}], z_full[{zb}], "
              'eviction_policy="evict_first", two_ctas=True)')

    loady = Task("loady", 1, 48)
    w = loady.body
    w("yc = 0")
    with w.block(loop):
        for line in decode:
            w(line)
        with w.block(f"for t in range({nyt}):"), w.block(f"for j in tl.static_range({kc}):"):
            ys = y.acquire(w, "yc")
            w("yc += 1")
            w(f"tlx.barrier_expect_bytes(y_full[{ys}], {2 * half * kch * 2}, pred=is_leader)")
            w(f"tlx.async_descriptor_load(e_y_desc, ring_y[{ys}], [s, t * {yt} + rank * {half}, j * {kch}], "
              f'y_full[{ys}], eviction_policy="evict_first", two_ctas=True)')

    prologue = Writer()
    prologue("rank = tlx.cluster_cta_rank()")
    prologue("is_leader = rank == 0")
    prologue("cluster = tl.program_id(0) // 2")
    kernel = KernelIR(name, [], {"NUM_CLUSTERS": clusters}, bufs, [z, y, accz, dz, accy], prologue,
                      [epi, mmaz, mmay, loadz, loady], barrier_setup=setup, extra_barriers=1, num_ctas=2)
    descs = {
        "e_z_desc": (c1.lhs, [1, bz, half]),
        "g_desc": (c1.rhs, [1, bz, kh]),
        "e_y_desc": (c2.lhs, [1, half, kch]),
        "y_out_desc": (y_val, [1, half, 32]),
    }
    if c2.rhs in stored:
        descs["z_out_desc"] = (c2.rhs, [1, half, kh])
    kernel.params = list(descs)
    kernel.constexprs.update({
        "NUM_TILES": nb, "PAIR_SLAB": 1, "NITEMS": nb, "REG": nb, "TAIL_PARTS": 1, "NZ": nz, "NYT": nyt, "KC": kc, "BZ":
        bz, "KCH": kch, "KP": kp
    })
    launch = Launch(kernel, list(descs), (2 * clusters, ), descs)
    return launch


def stream_chain(prog: Program, c1: Contract, c2: Contract, cfg1: GemmConfig, cfg2: GemmConfig, s: Strategy,
                 stored: list[str], name: str) -> list[Launch]:
    """GEMM1 -> pointwise -> GEMM2, streaming GEMM1's output one bound-axis tile at a time.

    The hidden tile goes TMEM -> registers (pointwise) -> SMEM and is GEMM2's
    lhs operand; it never reaches HBM unless it is also a program output.

    Reference implementation (``Strategy.stream_impl="reference"``): all six roles and channels are wired by
    hand here. ``stream_compose`` derives the same topology from GEMM instances.
    """
    sh = _stream_shape(prog, c1, c2, cfg1, cfg2)
    r1, r2, part, block1, block2 = sh.r1, sh.r2, sh.part, sh.block1, sh.block2
    bh, splits, h_tiles = cfg1.block_n, cfg2.h_splits, sh.h_tiles

    # GEMM1 is an ordinary HBM-fed GEMM: with ``mainloop="tlx_ops_collab"`` its producer and MMA roles are
    # tlx.ops' per-tile roles, run once per streamed hidden tile; the transform role consumes their TMEM protocol.
    reuse = cfg1.mainloop == "tlx_ops_collab"
    pre = ("A", "buffers_A", "buffers_B") if reuse else ("a1", "a1_smem", "b1_smem")
    a1 = Operand.make(prog, c1.lhs, r1.m, r1.k, block1, "a1_desc", pre[1])
    b1 = Operand.make(prog, c1.rhs, r1.k, r1.n, block1, "b1_desc", pre[2])
    b2 = Operand.make(prog, c2.rhs, r2.k, r2.n, block2, "b2_desc", "b2_smem")
    ring1_bufs = (a1.buffer(cfg1.stages), b1.buffer(cfg1.stages))
    # GEMM2 on tlx.ops' MMA role: A is the hidden-tile channel, and each B ring slot and the TMEM slot hold
    # the NT output pieces that one A feeds (``A_BUFFERS``, ``N_PIECES``).
    reuse2 = cfg2.mainloop == "tlx_ops_collab"
    nt = cfg2.n_per_program
    pieces = nt if reuse2 else 1
    ring2_bufs = (b2.buffer(cfg2.stages * pieces), )
    acc1 = Buffer("tmem_buffers" if reuse else "acc1_tmem", (cfg1.block_m, bh), "fp32", Space.TMEM, s.acc1_depth)
    hid = Buffer("hid_smem", (cfg1.block_m, bh), _DT[prog.values[c2.lhs].dtype], Space.SMEM, s.hidden_depth)
    acc2 = Buffer("acc2_tmem", (cfg1.block_m, cfg2.block_n), "fp32", Space.TMEM, nt)
    ring1 = Channel("A_smem" if reuse else "ring1", ring1_bufs, "load1", "mma1")
    accs1 = Channel("tmem" if reuse else "acc1", (acc1, ), "mma1", "xform")
    hids = Channel("hid", (hid, ), "xform", "mma2")
    ring2 = Channel("ring2", ring2_bufs, "load2", "mma2", pieces=pieces)
    accs2 = Channel("acc2", (acc2, ), "mma2", "epilogue", pieces=pieces)
    rows_ch = _row_vectors(part, cfg1, splits)
    row_bufs = rows_ch.buffers if rows_ch else ()

    load1 = Task("load1", 1, 40)
    mma1 = Task("mma1", 1, 40)
    setup = Writer()
    if reuse:
        a_row, b_row = not a1.trans, not b1.trans
        majors = f"A_ROW_MAJOR={a_row}, B_ROW_MAJOR={b_row}"
        setup("B_smem_full = A_smem_full")
        w = load1.body
        w("smem_cnt = 0")
        with w.block("for hl in range(H_LOCAL):"):
            # GROUP_SIZE_M=1 makes _compute_pid map this tile id to (row block, hidden tile).
            w("tile = (row0 // BM) * H_TILES + h0 + hl")
            w(f"smem_cnt = _process_tile_producer_inner(tile, H_TILES, {prog.axes[r1.m] // cfg1.block_m}, "
              f"{prog.axes[r1.m] // cfg1.block_m * h_tiles}, 1, BM, BH, BK, 1, 0, K_TILES, {cfg1.stages}, a1_desc, "
              f"b1_desc, buffers_A, buffers_B, A_smem_full, B_smem_full, A_smem_empty, smem_cnt, 1, 0, 1, {majors})")
        w = mma1.body
        w("smem_cnt = 0")
        with w.block("for hl in range(H_LOCAL):"):
            w(f"cur, wph = _get_bufidx_phase(hl, {s.acc1_depth})")
            w(f"smem_cnt = _process_tile_mma_inner(0, K_TILES, {cfg1.stages}, 1, {s.acc1_depth}, buffers_A, "
              "buffers_B, tmem_buffers, A_smem_full, B_smem_full, A_smem_empty, tmem_full, cur, tmem_empty, wph, "
              f"smem_cnt, 1, {majors})")
    else:
        w = load1.body
        st1 = {r1.m: "row0", r1.k: "kt * BK", r1.n: "ht * BH"}
        with w.block("for hl in range(H_LOCAL):"):
            w("ht = h0 + hl")
            with w.block("for kt in range(K_TILES):"):
                _load_step(w, ring1, "hl * K_TILES + kt", [(a1, st1), (b1, st1)])
        w = mma1.body
        with w.block("for hl in range(H_LOCAL):"):
            slot = accs1.acquire(w, "hl")
            with w.block("for kt in range(K_TILES):"):
                _mma_step(w, ring1, "hl * K_TILES + kt", a1, b1, f"acc1_tmem[{slot}]", "kt > 0")
            accs1.commit(w, slot)

    xform = Task("xform", 4, 128)
    hbm: set[str] = set()
    _transform_body(xform.body, prog, part, r1, c1, c2, stored, accs1, hids, rows_ch, _HIDDEN_SEQ,
                    "ht * BH + tl.arange(0, BH)", splits, hbm)

    load2 = Task("load2", 1, 40)
    w = load2.body
    st2 = {r2.n: "(col_tile0 + j) * BN", r2.k: "ht * BH"}
    mma2 = Task("mma2", 1, 40)
    if reuse2:
        with w.block("for hl in range(H_LOCAL):"):
            w("ht = h0 + hl")
            slot = ring2.acquire(w, "hl")
            w(f"tlx.barrier_expect_bytes({ring2.full}[{slot}], {ring2.slot_bytes})")
            with w.block("for j in tl.static_range(NT):"):
                w(f"tlx.async_descriptor_load(b2_desc, b2_smem[{slot} * NT + j], {b2.coords(st2)}, "
                  f"{ring2.full}[{slot}])")
        mma2.body(f"_process_tile_mma_inner(0, H_LOCAL, {cfg2.stages}, 1, 1, hid_smem, b2_smem, acc2_tmem, "
                  f"{hids.full}, {ring2.full}, {ring2.empty}, {accs2.full}, 0, {accs2.empty}, 0, 0, 1, "
                  f"A_ROW_MAJOR=True, B_ROW_MAJOR={not b2.trans}, A_BUFFERS={s.hidden_depth}, "
                  f"A_empty_bars={hids.empty}, N_PIECES=NT)")
    else:
        with w.block("for hl in range(H_LOCAL):"):
            w("ht = h0 + hl")
            with w.block("for j in tl.static_range(NT):"):
                _load_step(w, ring2, "hl * NT + j", [(b2, st2)])
        w = mma2.body
        with w.block("for j in tl.static_range(NT):"):
            accs2.acquire_at(w, "j", "0")
        with w.block("for hl in range(H_LOCAL):"):
            hslot = hids.wait(w, "hl")
            with w.block("for j in tl.static_range(NT):"):
                _mma_step(w, ring2, "hl * NT + j", f"hid_smem[{hslot}]", b2, "acc2_tmem[j]", "hl > 0")
            hids.commit(w, hslot, empty=True)
        with w.block("for j in tl.static_range(NT):"):
            accs2.commit(w, "j")

    epi = Task("epilogue", 4, default=True)
    _stream_epilogue_body(epi.body, prog, part, r2, c2, stored, accs2, reuse2, rows_ch, splits, hbm)
    bufs = list(ring1_bufs) + [acc1, hid] + list(ring2_bufs) + [acc2] + list(row_bufs)
    return _stream_finish(prog, name, sh, c2, cfg1, cfg2, stored, hbm, [a1, b1, b2], bufs,
                          [ring1, accs1, hids, ring2, accs2] + ([rows_ch] if rows_ch else []),
                          [epi, xform, mma1, mma2, load1, load2], setup)
