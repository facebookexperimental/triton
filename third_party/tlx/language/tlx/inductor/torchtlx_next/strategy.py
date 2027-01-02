"""Strategy space: chain modes x tile configs, pruned by the storage budget and
ranked by a wave-quantized roofline estimate."""

from __future__ import annotations

import dataclasses
import itertools
import math

from ...hw.resources import BLACKWELL_LIMITS, DeviceLimits
from .lower import (SCALE_TMEM_COLUMNS, GemmConfig, num_sms, _check_recipe, Launch, Lowered, RowConfig, Strategy,
                    _prefetchable, _tma_storable, deferred, epilogue_riders, lower, nearest_contracts, region,
                    region_sinks)
from . import gfx950
from .configs import Configs, CostModel, Mainloop, Residency
from .default_configs import DEFAULT
from .registers import GROUP_ROWS, _tile_inputs, _tile_value, members, on_registers, operand_map, operand_sum, oriented, plain_product, role_regs
from .rewrite import (Guarantee, Numerics, approx_transcendentals, commute_row_scale, rematerialize, sum_contractions,
                      uncenter_second_moment, verified_unary)
from .semantic import Contract, Map, Program, Reduce
from .tiling import ChainMode, axis_roles, chain_edges

# The machine model's parameters are a Config (``configs.CostModel``); this name keeps older callers working.
Machine = CostModel


def kstep_clk(machine: CostModel, bm: int, bn: int, bk: int, num_ctas: int = 1, elem_bytes: int = 2) -> float:
    """Clocks of one ``BM x BN x BK`` k-step: bound by the tensor core, by SMEM operand reads, or by L2 -> SMEM
    fills, whichever is slowest. M=64 MMAs run at half rate; a CTA pair splits B; 1-byte (FP8) operands run
    the tensor core at twice the 16-bit rate."""
    mma = 2.0 * bm * bn * bk / machine.mma_flops_per_clk * (2.0 if bm < 128 else 1.0) * elem_bytes / 2
    operand_bytes = (bm + bn // num_ctas) * bk * elem_bytes
    return max(mma, operand_bytes / machine.smem_bytes_per_clk, operand_bytes / machine.l2_bytes_per_clk)


B200 = DEFAULT.cost


def launch_flops(launch: Launch) -> float:
    k = launch.kernel.constexprs
    tiles = math.prod(launch.grid)
    if "COMBINE" in k or "ROWS" in k:
        return 0.0
    if "PAIR_SLAB" in k:
        # Per batch element: Z = 2 * m1 * n1 * k1, Y = 2 * m2 * k2 * n1 (padded tiles).
        return k["NUM_TILES"] * 2.0 * k["KP"] * (256 * k["NZ"] * k["BZ"] + k["NYT"] * 256 * k["KC"] * k["KCH"])
    if "M2_TILES" in k:
        per = 2.0 * 128 * k["KP"] * (k["GROUPS"] * k["BZ"] * k["K1_TILES"] +
                                     k["BM2"] * k["K2_TILES"] * k["M2_TILES"] / 128)
        return k["NUM_TILES"] * per
    if "H_TILES" in k:
        per = 2.0 * k["BM"] * k.get("H_LOCAL",
                                    k["H_TILES"]) * (k["BH"] * k["BK"] * k["K_TILES"] + k["BN"] * k["BH"] * k["NT"])
        return tiles * per
    # Split-K: NUM_TILES counts every (tile, K partition) work item; each runs K_TILES / SPLIT_K steps.
    return k.get("NUM_TILES", tiles) * 2.0 * k["BM"] * k["BN"] * k["BK"] * k["K_TILES"] / k.get("SPLIT_K", 1)


def program_clk(launch: Launch, machine: Machine = B200) -> float:
    k = launch.kernel.constexprs
    if "COMBINE" in k or "ROWS" in k:
        return 0.0
    if "PAIR_SLAB" in k:
        # One work item per CTA pair round; each CTA issues its half of both pair MMAs.
        z = k["NZ"] * kstep_clk(machine, 128, k["KP"], k["BZ"], 2)
        y = k["NYT"] * k["KC"] * kstep_clk(machine, 128, k["KP"], k["KCH"], 2)
        return z + y
    if "M2_TILES" in k:
        z = k["K1_TILES"] * k["GROUPS"] * kstep_clk(machine, 128, k["KP"], k["BZ"])
        return z + k["M2_TILES"] * k["K2_TILES"] * kstep_clk(machine, k["BM2"], k["KP"], k["BK2"])
    if "H_TILES" in k:
        gemm1 = k["K_TILES"] * kstep_clk(machine, k["BM"], k["BH"], k["BK"])
        gemm2 = k["NT"] * kstep_clk(machine, k["BM"], k["BN"], k["BH"])
        return k.get("H_LOCAL", k["H_TILES"]) * (gemm1 + gemm2)
    steps = k["K_TILES"] // k.get("SPLIT_K", 1)
    return k.get("NT", 1) * steps * kstep_clk(machine, k["BM"], k["BN"], k["BK"], k.get("NUM_CTAS", 1),
                                              launch.operand_bytes)


def _unique_bytes(lowered: Lowered, launch: Launch) -> float:
    """HBM bytes touched once: operands, tile inputs, outputs (L2 absorbs re-reads)."""
    prog = lowered.program
    names = {v for v, _ in launch.descriptors.values()}
    names.update(a for a in launch.args if a in prog.values)
    return sum(math.prod(prog.axes[a] for a in prog.values[n].axes) * prog.values[n].dtype.itemsize for n in names)


def workspace_bytes(launch: Launch) -> float:
    """Explicit partial-workspace traffic: each workspace a launch declares is written once (every slot);
    a launch that reads workspaces reads each one once per sweep that loads it (``workspace_reads``)."""
    elem = {"torch.float32": 4, "torch.bfloat16": 2, "torch.float16": 2}
    written = sum(numel * elem[dt] for numel, dt, _ in launch.workspaces.values())
    return written + sum(passes * nbytes for passes, nbytes in launch.workspace_reads.values())


def estimate_s(lowered: Lowered, machine: Machine = B200) -> float:
    total = 0.0
    for launch in lowered.launches:
        k = launch.kernel.constexprs
        tiles = k.get("NUM_TILES", math.prod(launch.grid))
        tiles = -(-tiles // k.get("NUM_CTAS", 1)) * k.get("NUM_CTAS", 1)
        if "PAIR_SLAB" in k:
            # Items are spread over CTA pairs; a round is one item per pair.
            tiles = math.ceil(k["NITEMS"] / k["NUM_CLUSTERS"]) * num_sms()
        compute = math.ceil(tiles / num_sms()) * program_clk(launch, machine) / machine.clock_hz
        memory = (_unique_bytes(lowered, launch) + workspace_bytes(launch)) / machine.hbm_bytes_per_s
        total += max(compute, memory) + machine.launch_s
    return total


def _divides(prog: Program, c, bm: int, bn: int, bk: int, nt: int, ragged_m: bool = False) -> bool:
    r = axis_roles(prog, c)
    return (ragged_m or prog.axes[r.m] % bm == 0) and prog.axes[r.n] % (bn * nt) == 0 and \
        (bk == 0 or prog.axes[r.k] % bk == 0)


def _scale_slot_bytes(bm: int, bn: int, bk: int) -> int:
    """Blocked-scale bytes of one MXFP8 ring slot: one 512-byte atom per 128 rows and 128 k values, A and B."""
    return (bm // 128 + bn // 128) * (bk // 128) * 512


def _single_configs(prog: Program, c, limits: DeviceLimits, configs: Configs = DEFAULT) -> list[GemmConfig]:
    out = []
    tp, st, sp, dp = configs.tiling, configs.storage, configs.scheduling, configs.decomposition
    tmem = limits.tmem_columns or 0
    r = axis_roles(prog, c)
    # Double-buffered [BM, SW] SMEM tiles: one per TMA-stored output (riders included), one per prefetched input.
    try:
        pre = len(_prefetchable(prog, region(prog, c.out, riders=True), r))
    except NotImplementedError:
        return []
    rides = len(epilogue_riders(prog, c.out))
    m, n = prog.axes[r.m], prog.axes[r.n]
    # Block-scaled contractions run on tlx.ops' MXFP8 roles only: 128-row tiles, 1-byte data plus scale atoms,
    # and M may be ragged.
    scaled = c.scales is not None
    eb = 1 if scaled else 2
    blocks = ((128, ), tp.scaled_block_n, tp.scaled_block_k) if scaled else (tp.block_m, tp.block_n, tp.block_k)
    choices = [ch for ch in sp.mainloops if not scaled or ch.mainloop is Mainloop.TLX_OPS_COLLAB]

    def fit(fixed: int, slot: int) -> int:
        """Ring stages that fit beside ``fixed`` bytes, capped; below the minimum, none."""
        stages = min(st.max_stages, (limits.on_chip_bytes - fixed - st.smem_headroom) // slot)
        return stages if stages >= st.min_stages else 0

    for bm, bn, bk in itertools.product(*blocks):
        if not _divides(prog, c, bm, bn, bk, 1, ragged_m=scaled) or bn > tmem:
            continue
        acc_buffers = next((a for a in st.acc_buffers if a * bn + (SCALE_TMEM_COLUMNS if scaled else 0) <= tmem), 0)
        if not acc_buffers:
            continue
        for slices in sorted({max(1, bn // w) for w in tp.epilogue_slice_widths} | {1}):
            for choice in choices:
                mainloop, nc, prods = choice.mainloop.value, choice.num_ctas, choice.producers
                if nc == 2 and (bm == 64 and slices != 1):
                    continue
                if scaled and bn // nc > 256:
                    continue
                single_wave = -(-(-(-m // bm)) // nc) * nc * (n // bn) <= num_sms()
                # One tile per CTA lets the output staging alias the dead A ring (tlx_ops only; 16-bit A only).
                aliased = mainloop.startswith("tlx_ops") and single_wave and pre == rides == 0 and bk == bn // slices and \
                    not scaled
                epi = 0 if aliased else (1 + rides + pre) * 2 * bm * (bn // slices) * 2
                slot = (bm * bk + bk * bn // nc) * eb + (_scale_slot_bytes(bm, bn, bk) if scaled else 0)
                stages = fit(epi, slot)
                if not stages:
                    continue
                for group_m, maxnreg, store, warps in itertools.product(
                        sp.group_m, sp.maxnreg, sp.epilogue_store,
                        sp.scaled_epilogue_warps if scaled else sp.epilogue_warps):
                    stg = stages
                    if store == "desc" and not aliased:
                        # No staging ring, but the compiler stages each descriptor store through one [BM, SW] tile.
                        stg = fit((pre * 2 + 1 + rides) * bm * (bn // slices) * 2, slot)
                        if not stg:
                            continue
                    out.append(
                        GemmConfig(bm, bn, bk, stg, 1, acc_buffers, slices, mainloop=mainloop, num_ctas=nc,
                                   group_m=group_m, producers=prods, maxnreg=maxnreg, epilogue_store=store,
                                   epi_warps=warps))
    # Where the tile covers the row, a full-row reduction can complete in the epilogue instead of a row kernel.
    # Its epilogue stores more [m, n] sinks (each double-buffered) and prefetches nothing.
    row = dp.row_epilogue and deferred(prog, c.out, full_row=True) != deferred(prog, c.out)

    def row_configs(rc: int) -> list[GemmConfig]:
        """Row epilogues whose n tiles span ``rc`` CTAs (1: one tile covers n)."""
        ops = region(prog, c.out, full_row=True)
        outs = max(1, sum(_tma_storable(prog, v, r) for v in region_sinks(prog, c.out, ops)))
        # Two banks of one [BM, 1] fp32 partial per reduction and rank.
        exchange = 2 * rc * sum(isinstance(op, Reduce) for op in ops) * 128 * 4 if rc > 1 else 0
        res = []
        for cfg in [cfg for cfg in out if cfg.block_n * rc == n and cfg.num_ctas == 1 and cfg.split_k == 1]:
            # The cluster walks tiles n-inner (group 1): one group_m variant suffices.
            if rc > 1 and (cfg.mainloop != Mainloop.TLX_OPS_COLLAB.value or cfg.group_m != sp.group_m[0]):
                continue
            sw = cfg.block_n // cfg.epi_slices
            slot = (cfg.block_m * cfg.block_k + cfg.block_k * cfg.block_n) * eb + \
                (_scale_slot_bytes(cfg.block_m, cfg.block_n, cfg.block_k) if scaled else 0)
            per_out = cfg.block_m * sw * 2 * (1 if cfg.epilogue_store == "desc" else 2)
            stages = fit(outs * per_out + exchange, slot)
            if stages:
                res.append(
                    dataclasses.replace(cfg, stages=stages, row_epilogue=True, prefetch_epilogue=False, reduce_ctas=rc,
                                        group_m=1 if rc > 1 else cfg.group_m))
        return res

    if row:
        out += row_configs(1)
    # Too few output tiles for the SMs: partition K too (tlx.ops' SPLIT_K roles); the next row kernel combines.
    k_ext = prog.axes[r.k]
    base_ml, base_store, base_nreg, base_group = sp.split_k_base
    # A split-K epilogue only stores partials: the fewest epilogue warps.
    base = [
        cfg for cfg in out if cfg.mainloop == base_ml.value and cfg.num_ctas == 1 and not cfg.row_epilogue
        and cfg.epilogue_store == base_store and cfg.maxnreg == base_nreg and cfg.group_m == base_group
        and cfg.epi_warps == min(sp.epilogue_warps)
    ]
    for cfg in base:
        tiles = -(-m // cfg.block_m) * (n // cfg.block_n)
        # The partial epilogue aliases nothing: its fp32 slice stores take compiler scratch beside the ring.
        slot = (cfg.block_m * cfg.block_k + cfg.block_k * cfg.block_n) * 2
        stages = min(cfg.stages, fit(cfg.block_m * (cfg.block_n // cfg.epi_slices) * 4, slot))
        if not stages:
            continue
        for splits in dp.split_k:
            if tiles < num_sms() and (k_ext // cfg.block_k) % splits == 0 and \
                    tiles * splits <= dp.split_k_max_items_per_sm * num_sms():
                out.append(dataclasses.replace(cfg, split_k=splits, prefetch_epilogue=False, stages=stages))
    # Appended last so the earlier options keep their positions.
    if row:
        for rc in range(2, dp.row_cluster_max_ctas + 1):
            out += row_configs(rc)
    return out


def _reg_configs(prog: Program, group: list[Contract], limits: DeviceLimits,
                 configs: Configs = DEFAULT) -> list[GemmConfig]:
    """Options of one kernel over ``group`` on register accumulators: tiles, column slices, ring depth, stores,
    and split K (straight or swapped, with the operand sum that orientation exposes)."""
    out = []
    tp, st, sp, dp = configs.tiling, configs.storage, configs.scheduling, configs.decomposition
    for swap, map_a, pps, bm, bn, bk, sw in itertools.product(
        (False, True), (True, False), sp.programs_per_sm, tp.block_m, tp.block_n, tp.block_k, tp.epilogue_slice_widths):
        if bn // sw not in (1, 2, 4) or bn % sw or \
                map_a and any(operand_map(prog, oriented(c, swap)) is None for c in group):
            continue
        if role_regs(bm // GROUP_ROWS, pps, False, bn) is None:
            continue
        base = GemmConfig(bm, bn, bk, 2, 1, 1, bn // sw, swap=swap, epi_warps=4, map_a=map_a, programs_per_sm=pps)
        try:
            mbs = members(prog, group, base)
        except NotImplementedError:
            continue
        m, n, k = (prog.axes[a] for a in (mbs[0].roles.m, mbs[0].roles.n, mbs[0].roles.k))
        if n % bn:
            continue
        sums = [operand_sum(prog, mb.contract) is not None for mb in mbs]
        tiles, k_tiles = -(-m // bm) * (n // bn) * len(group), -(-k // bk)
        leaf = prog.values[mbs[0].a.value].dtype.itemsize
        slot = (bm * (leaf + sum(prog.values[x.value].dtype.itemsize for x in mbs[0].leaves)) + bn * 2) * bk
        mapped = bm * bk * 2 * 2 if leaf != 2 else 0
        groups = bm // GROUP_ROWS

        def fit(fixed: int) -> int:
            stages = min(st.max_stages, (limits.on_chip_bytes // pps - fixed - mapped - st.smem_headroom) // slot)
            return stages if stages >= st.min_stages else 0

        fill = num_sms() // tiles
        splits = {s for s in (fill, *dp.split_k) if s > 1 and tiles * s <= dp.split_k_max_items_per_sm * num_sms()}
        for s in sorted(splits):
            # The partial stores convert their layout through SMEM.
            stages = fit(groups * GROUP_ROWS * sw * 4) if k_tiles >= 2 * s and not mbs[0].terms else 0
            if stages:
                out += [
                    dataclasses.replace(base, stages=stages, split_k=s, prefetch_epilogue=False, operand_sum=x)
                    for x in ((True, False) if any(sums) else (False, ))
                ]
        if swap:
            continue
        # Split K completes no epilogue in the tile, and only an [m, n] tile can take its inputs and stores by TMA.
        full_row = [False] + ([True] if dp.row_epilogue and bn == n and any(
            deferred(prog, c.out, full_row=True) != deferred(prog, c.out) for c in group) else [])
        for row, store, pre, group_m in itertools.product(full_row, sp.epilogue_store, (True, False), sp.group_m):
            cfg = dataclasses.replace(base, row_epilogue=row, epilogue_store=store, prefetch_epilogue=pre,
                                      group_m=group_m)
            fetched = [_tile_inputs(prog, mb, cfg) for mb in mbs]
            if pre and (not any(fetched) or len(group) > 1 or role_regs(groups, pps, True, bn) is None):
                continue
            tile = GROUP_ROWS * sw * 2 * groups
            held = tile * sum(prog.values[v].dtype.itemsize for v in fetched[0])
            sinks = [[
                v
                for v in region_sinks(prog, mb.contract.out, region(prog, mb.contract.out, row, riders=True))
                if store == "ring" and _tile_value(prog, v, mb.roles)
            ]
                     for mb in mbs]
            held += max(tile * sum(prog.values[v].dtype.itemsize for v in vs) for vs in sinks)
            # The compiler converts register layouts of pointer-accessed tiles through SMEM scratch.
            wide = max(prog.values[v].dtype.itemsize for v in prog.outputs)
            stages = fit(held + (0 if store == "ring" and pre else GROUP_ROWS * sw * groups * wide))
            if stages:
                # The mainloops time alike, so the policy's first one that applies stands for all.
                loops = [ml.mainloop for ml in sp.mainloops if ml.mainloop is Mainloop.OWN or plain_product(mbs, cfg)]
                out.append(dataclasses.replace(cfg, stages=stages, mainloop=loops[0].value))
    return out


# Instructions per element of the pointwise functions that are not one.
_FN_COST = {"erf": 25, "exp": 10, "tanh": 15, "sigmoid": 18, "silu": 20, "div": 8, "rsqrt": 4, "sqrt": 4, "cast": 1}


def _arith_clk(ops: list, elems: float, warps: int, machine: Machine) -> float:
    """Clocks of one SM's share of a pointwise chain: a dependent chain issues every few clocks per warp, so few
    warps leave the SM's four issue slots idle."""
    per = sum(_FN_COST.get(op.fn, 1) for op in ops if isinstance(op, Map)) + 4
    return per * elems / num_sms() / (32 * min(4.0, warps * machine.warp_ipc))


def _strata(opts: list[GemmConfig]) -> list[GemmConfig]:
    """The best-ranked option of each structure first (what the kernel absorbs and its tile width), then the rest:
    the estimate orders configs of one structure better than structures."""
    first: dict[tuple, GemmConfig] = {}
    for o in opts:
        first.setdefault((o.map_a, o.row_epilogue, o.operand_sum, o.split_k > 1, o.block_n), o)
    heads = list(first.values())
    return heads + [o for o in opts if not any(o is h for h in heads)]


def _reg_estimate(prog: Program, group: list[Contract], cfg: GemmConfig, machine: Machine) -> tuple[float, int]:
    """Clocks of a register-accumulator kernel: the busier of the SMs' k-steps and HBM, plus split-K's partials."""
    r = axis_roles(prog, oriented(group[0], cfg.swap))
    m, n, k = prog.axes[r.m], prog.axes[r.n], prog.axes[r.k] + sum(prog.axes[t[2]] for t in group[0].terms)
    bm, bn, bk = cfg.block_m, cfg.block_n, cfg.block_k
    tiles = -(-m // bm) * (n // bn) * len(group) * cfg.split_k
    steps = -(-(-(-k // bk)) // cfg.split_k)
    # Every 64-row piece reads the B tile from SMEM.
    smem = (bm + bn * (bm // GROUP_ROWS)) * bk * 2 / machine.smem_bytes_per_clk
    kstep = max(2.0 * bm * bn * bk / machine.mma_flops_per_clk * (2.0 if bm < 128 else 1.0), smem,
                (bm + bn) * bk * 2 / machine.l2_bytes_per_clk)
    clk = math.ceil(tiles / num_sms()) * steps * kstep
    # The roles that wait for the wgmmas also run the operand map (once per n tile) and the epilogue.
    warps = bm // GROUP_ROWS * 4 * cfg.programs_per_sm
    if cfg.map_a:
        clk += sum(
            _arith_clk(operand_map(prog, oriented(c, cfg.swap)).ops, m * k * (n // bn), warps, machine) for c in group)
    if cfg.split_k == 1:
        clk += sum(_arith_clk(region(prog, c.out, cfg.row_epilogue, riders=True), m * n, warps, machine) for c in group)
    to_clk = machine.clock_hz / machine.hbm_bytes_per_s
    values = {v for c in group for v in c.inputs}
    if cfg.map_a:
        for c in (oriented(c, cfg.swap) for c in group):
            values = values - {c.lhs} | set(operand_map(prog, c).leaves)
    if cfg.split_k > 1:
        parts = cfg.split_k * m * n * 4 * 2 * len(group)
    else:
        parts = 0
        for c in group:
            ops = region(prog, c.out, cfg.row_epilogue, riders=True)
            values |= set(region_sinks(prog, c.out,
                                       ops)) | {i
                                                for o in ops
                                                for i in o.inputs
                                                if i in prog.input_layouts}
    hbm = sum(math.prod(prog.axes[a] for a in prog.values[v].axes) * prog.values[v].dtype.itemsize for v in values)
    late = 0.0 if cfg.row_epilogue or cfg.split_k > 1 else sum(_deferred_clk(prog, c, machine) for c in group)
    # A sum left to its own kernel reads the operand again.
    own_sums = 0 if cfg.operand_sum else sum(
        math.prod(prog.axes[a]
                  for a in prog.values[c.lhs].axes) * 2
        for c in (oriented(c, cfg.swap) for c in group)
        if operand_sum(prog, c) is not None)
    return max(clk, hbm * to_clk) + (parts + own_sums) * to_clk + late, -cfg.stages


def _stream_configs(prog: Program, p, q, limits: DeviceLimits,
                    configs: Configs = DEFAULT) -> list[tuple[GemmConfig, GemmConfig, int, int, str]]:
    """(GEMM1 config, GEMM2 config, accumulator depth, hidden depth, recipe id) per STREAM option, recipe by
    recipe in declared order."""
    out = []
    tp, st, dp = configs.tiling, configs.storage, configs.decomposition
    tmem = limits.tmem_columns or 0
    for recipe in configs.recipes_for(ChainMode.STREAM):
        for bm, bh, bk, bn, nt, d_acc, d_hid in itertools.product(tp.stream_block_m, tp.stream_block_h,
                                                                  tp.stream_block_k, tp.stream_block_n,
                                                                  tp.stream_n_pieces, st.stream_acc1_depth,
                                                                  st.stream_hidden_depth):
            if bh * d_acc + bn * nt > tmem:
                continue
            if not (_divides(prog, p, bm, bh, bk, 1) and _divides(prog, q, bm, bn, 0, nt)):
                continue
            resident = recipe.residency is Residency.RESIDENT
            if resident and d_hid != 1:
                continue
            slot1 = (bm * bk + bh * bk) * 2
            h_tiles = prog.axes[axis_roles(prog, p).n] // bh
            for s1, s2, hs in itertools.product(st.stream_stages1, st.stream_stages2, dp.h_splits):
                if h_tiles % hs:
                    continue
                # A resident hidden block holds the program's whole bound-axis share.
                width = h_tiles // hs * bh if resident else bh
                if resident and width & (width - 1):
                    continue
                fixed = bm * width * 2 * d_hid + st.stream_smem_headroom
                # GEMM2 on tlx.ops' role keeps all NT B pieces of one k step in one ring slot, so one slot already
                # double-buffers when NT > 1; the per-piece ring needs two.
                for ml1, ml2 in recipe.mainloops:
                    pieces = nt if ml2 is Mainloop.TLX_OPS_COLLAB else 1
                    if s2 * pieces < st.stream_min_b_slots:
                        continue
                    slot2 = bn * bh * 2 * pieces
                    if fixed + s1 * slot1 + s2 * slot2 <= limits.on_chip_bytes:
                        out.append((GemmConfig(bm, bh, bk, s1, mainloop=ml1.value),
                                    GemmConfig(bm, bn, 0, s2, nt, h_splits=hs,
                                               mainloop=ml2.value), d_acc, d_hid, recipe.id))
    return out


def _single_estimate(prog: Program, c, cfg: GemmConfig, machine: Machine = B200) -> tuple[float, int]:
    r = axis_roles(prog, c)
    tiles = -(-prog.axes[r.m] // cfg.block_m) * (prog.axes[r.n] // cfg.block_n) * cfg.split_k
    steps = prog.axes[r.k] // cfg.block_k // cfg.split_k
    tiles = -(-tiles // cfg.num_ctas) * cfg.num_ctas
    kstep = kstep_clk(machine, cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_ctas, 1 if c.scales else 2)
    return math.ceil(tiles / num_sms()) * steps * kstep, -cfg.stages


def _deferred_clk(prog: Program, c, machine: Machine = B200) -> float:
    """First-order cost of the row kernel a deferred epilogue needs: one launch, plus reading the cut [m, n]
    values back and writing the row's per-element results (memory-bound), in clocks."""
    late = deferred(prog, c.out)
    if not late:
        return 0.0
    r = axis_roles(prog, c)
    elems = prog.axes[r.m] * prog.axes[r.n]
    bytes_ = 2 * elems * prog.values[c.out].dtype.itemsize
    return (bytes_ / machine.hbm_bytes_per_s + machine.launch_s) * machine.clock_hz


def _with_rows(estimate: tuple[float, int], cfg: GemmConfig, rows_clk: float, partial_clk: float,
               machine: Machine = B200) -> tuple[float, int]:
    """A row epilogue completes the deferred work in the tile; every other config pays the row kernel. Split-K
    always needs one, and writes and reads one fp32 [m, n] partial per split."""
    if cfg.row_epilogue:
        return estimate
    rows = (rows_clk or machine.launch_s * machine.clock_hz) if cfg.split_k > 1 else rows_clk
    return (estimate[0] + rows + (cfg.split_k * partial_clk if cfg.split_k > 1 else 0.0), estimate[1])


def _slab_configs(prog: Program, p, q, limits: DeviceLimits,
                  configs: Configs = DEFAULT) -> list[tuple[GemmConfig, GemmConfig, str]]:
    """(GEMM1 config, GEMM2 config, recipe id) per SLAB option: single-CTA options per SLAB recipe and mainloop
    pair, then the CTA-pair options (hand-wired, no recipe)."""
    tp, st = configs.tiling, configs.storage
    r1 = axis_roles(prog, p)
    d = prog.axes[r1.m]
    kp = 1 << (prog.axes[r1.n] - 1).bit_length()
    groups = d // 128
    out = []
    for bz, s1, bk2, s2, acc, sw in itertools.product(tp.slab_block_z, st.slab_stages1, tp.slab_block_k2,
                                                      st.slab_stages2, st.slab_acc_buffers, tp.slab_slice_widths):
        if sw > kp or d % bk2 or (groups + acc) * kp > (limits.tmem_columns or 0):
            continue
        smem = s1 * (d * bz + bz * kp) * 2 + d * kp * 2 + s2 * 128 * bk2 * 2 + 2 * 128 * sw * 2 + \
            st.slab_smem_headroom
        if smem <= limits.on_chip_bytes:
            for recipe in configs.recipes_for(ChainMode.SLAB):
                if recipe.ctas != 1:
                    continue
                for ml1, ml2 in recipe.mainloops:
                    out.append((GemmConfig(128, kp, bz, s1, mainloop=ml1.value),
                                GemmConfig(128, kp, bk2, s2, 1, acc, kp // sw, mainloop=ml2.value), recipe.id))
    if d == 256:
        # CTA-pair SLAB: 128 rows of m1 per CTA, half of n1 per CTA's B operand, Z redistributed over DSMEM.
        half, kh = d // 2, kp // 2
        for bz, nzs, kch, nys in itertools.product(tp.pair_slab_block_z, st.pair_slab_stages1, tp.pair_slab_chunk,
                                                   st.pair_slab_stages2):
            smem = (nzs * (bz * half + bz * kh) + nys * half * kch + d * kh + half * kh + 2 * half * 32) * 2 + \
                st.pair_slab_smem_headroom
            if smem <= limits.on_chip_bytes and d % kch == 0:
                for recipe in configs.recipes_for(ChainMode.SLAB):
                    if recipe.ctas == 2:
                        out.append((GemmConfig(128, kp, bz, nzs, num_ctas=2), GemmConfig(128, kp, kch, nys,
                                                                                         num_ctas=2), recipe.id))
    return out


def _slab_estimate(prog: Program, p, q, opt: tuple, machine: Machine = B200) -> tuple:
    c1, c2 = opt[:2]
    r1, r2 = axis_roles(prog, p), axis_roles(prog, q)
    nb = math.prod(prog.axes[a] for a in r1.batch)
    if c1.num_ctas == 2:
        z = -(-prog.axes[r1.k] // c1.block_k) * kstep_clk(machine, 128, c1.block_n, c1.block_k, 2)
        y = -(-prog.axes[r2.m] // 256) * (prog.axes[r1.m] // c2.block_k) * kstep_clk(
            machine, 128, c2.block_n, c2.block_k, 2)
        return math.ceil(nb / (num_sms() // 2)) * (z + y), -(c1.stages + c2.stages), 0
    groups = prog.axes[r1.m] // 128
    z = -(-prog.axes[r1.k] // c1.block_k) * groups * kstep_clk(machine, 128, c1.block_n, c1.block_k)
    y = -(-prog.axes[r2.m] // 128) * (prog.axes[r1.m] // c2.block_k) * kstep_clk(machine, 128, c2.block_n, c2.block_k)
    return math.ceil(nb / num_sms()) * (z + y), -(c1.stages + c2.stages), -c2.acc_buffers


def _stream_estimate(prog: Program, p, q, opt: tuple[GemmConfig, GemmConfig, int, int, str],
                     machine: Machine = B200) -> tuple[float, int]:
    c1, c2 = opt[:2]
    r1, r2 = axis_roles(prog, p), axis_roles(prog, q)
    tiles = prog.axes[r1.m] // c1.block_m * (prog.axes[r2.n] // (c2.block_n * c2.n_per_program)) * c2.h_splits
    h_tiles, k_tiles = prog.axes[r1.n] // c1.block_n // c2.h_splits, prog.axes[r1.k] // c1.block_k
    per = h_tiles * (k_tiles * kstep_clk(machine, c1.block_m, c1.block_n, c1.block_k) +
                     c2.n_per_program * kstep_clk(machine, c1.block_m, c2.block_n, c1.block_n))
    return math.ceil(tiles / num_sms()) * per, -(c1.stages + c2.stages)


@dataclasses.dataclass(frozen=True)
class Option:
    """One configuration of a unit: a single GEMM or a streamed GEMM pair."""

    configs: dict[str, GemmConfig]
    acc1_depth: int = 1
    hidden_depth: int = 1
    # Row kernel options, keyed by the contraction the row kernel follows.
    rows: dict[str, RowConfig] = dataclasses.field(default_factory=dict)
    # The composition recipe that realizes a streamed pair (``configs.CompositionRecipe.id``).
    recipe: str = ""


@dataclasses.dataclass(frozen=True)
class Unit:
    """Contractions that one kernel covers; options best estimate first."""

    names: tuple[str, ...]
    options: list[Option]


def mode_assignments(prog: Program) -> list[dict[tuple[str, str], ChainMode]]:
    """Every legal mode per chain edge; a contraction streams into at most one consumer."""
    edges = [e for e in chain_edges(prog) if not e.reductions]
    if gfx950.is_target():
        return [{(e.producer, e.consumer): ChainMode.MATERIALIZE for e in edges}]
    out = []
    for modes in itertools.product([ChainMode.MATERIALIZE, ChainMode.STREAM, ChainMode.SLAB], repeat=len(edges)):
        mode_map = {(e.producer, e.consumer): m for e, m in zip(edges, modes)}
        streamed = [k for k, m in mode_map.items() if m is not ChainMode.MATERIALIZE]
        producers, consumers = {p for p, _ in streamed}, {q for _, q in streamed}
        if len(producers) == len(streamed) and len(consumers) == len(streamed) and not producers & consumers:
            out.append(mode_map)
    return out


def groupings(prog: Program, limits: DeviceLimits, configs: Configs = DEFAULT) -> list[tuple[tuple[str, ...], ...]]:
    """Which contractions share a kernel: none, or every run of contractions that read one operand, have one
    shape and are ready together (register accumulators only)."""
    size = configs.decomposition.max_group
    if not on_registers(limits) or size < 2:
        return [()]
    near = nearest_contracts(prog)
    contracts, groups, taken = prog.contracts(), [], set()
    probe = GemmConfig(64, 64, 64, 2)
    for i, c in enumerate(contracts):
        if c.out in taken:
            continue
        for side in ("lhs", "rhs"):
            run = [c]
            for d in contracts[i + 1:]:
                if len(run) == size or d.out in taken or getattr(d, side) != getattr(c, side):
                    continue
                # Ready together: no member needs a contraction from the group's position on.
                if any(near[x] - {e.out for e in contracts[:i]} for e in (c, d) for x in e.inputs):
                    continue
                try:
                    members(prog, [*run, d], probe)
                except NotImplementedError:
                    continue
                run.append(d)
            if len(run) > 1:
                groups.append(tuple(x.out for x in run))
                taken.update(groups[-1])
                break
    return [(), tuple(groups)] if groups else [()]


def prepare(prog: Program, limits: DeviceLimits) -> Program:
    """The Program as the target's lowering wants it (exact): register accumulators recompute tiles from vectors."""
    return rematerialize(prog) if on_registers(limits) else prog


def shapes(prog: Program, limits: DeviceLimits, configs: Configs = DEFAULT) -> list[tuple[dict, tuple]]:
    """Every (chain modes, contraction groups) pair the search tunes; STREAM and SLAB need TMEM accumulators."""
    modes = mode_assignments(prog)
    if on_registers(limits):
        modes = [m for m in modes if all(x is ChainMode.MATERIALIZE for x in m.values())]
    return [(m, g) for m in modes for g in groupings(prog, limits, configs)]


def units(prog: Program, mode_map: dict[tuple[str, str], ChainMode], limits: DeviceLimits = BLACKWELL_LIMITS,
          configs: Configs = DEFAULT, groups: tuple[tuple[str, ...], ...] = ()) -> list[Unit]:
    contracts = {c.out: c for c in prog.contracts()}
    streamed = [k for k, m in mode_map.items() if m is not ChainMode.MATERIALIZE]
    cm = configs.cost
    out = []
    for p, q in streamed:
        if mode_map[(p, q)] is ChainMode.SLAB:
            slab = sorted(_slab_configs(prog, contracts[p], contracts[q], limits, configs),
                          key=lambda o: _slab_estimate(prog, contracts[p], contracts[q], o, cm))
            out.append(Unit((p, q), [Option({p: c1, q: c2}, recipe=rid) for c1, c2, rid in slab]))
            continue
        opts = sorted(_stream_configs(prog, contracts[p], contracts[q], limits, configs),
                      key=lambda o: _stream_estimate(prog, contracts[p], contracts[q], o, cm))
        out.append(
            Unit((p, q), [Option({p: c1, q: c2}, d_acc, d_hid, recipe=rid) for c1, c2, d_acc, d_hid, rid in opts]))
    if on_registers(limits):
        grouped = {n for g in groups for n in g}
        for names in (*groups, *((n, ) for n in contracts if n not in grouped)):
            cs = [contracts[n] for n in names]
            opts = sorted(_reg_configs(prog, cs, limits, configs), key=lambda cfg: _reg_estimate(prog, cs, cfg, cm))
            opts = _strata(opts)
            out.append(Unit(names, [Option(dict.fromkeys(names, cfg)) for cfg in opts]))
    for n in contracts if not on_registers(limits) else ():
        if not any(n in pq for pq in streamed):
            rows = _deferred_clk(prog, contracts[n], cm)
            rn = axis_roles(prog, contracts[n])
            partial = 2 * prog.axes[rn.m] * prog.axes[rn.n] * 4 / cm.hbm_bytes_per_s * cm.clock_hz
            if gfx950.is_target():
                out.append(Unit((n, ), [Option({n: cfg}) for cfg in gfx950.ranked_configs(prog, contracts[n])]))
                continue
            opts = sorted(
                _single_configs(prog, contracts[n], limits, configs),
                key=lambda cfg: _with_rows(_single_estimate(prog, contracts[n], cfg, cm), cfg, rows, partial, cm))
            out.append(Unit((n, ), [Option({n: cfg}) for cfg in opts]))
    for n in ["", *contracts] if gfx950.is_target() else contracts:
        rows = [] if any(n in pq for pq in streamed) else _row_configs(prog, n, configs)
        if rows:
            out.append(Unit((f"rows after {n or 'inputs'}", ), [Option({}, rows={n: cfg}) for cfg in rows]))
    return out


def _row_configs(prog: Program, c: str, configs: Configs = DEFAULT) -> list[RowConfig]:
    """Row kernel options for the ops deferred after ``c`` (``""``: those of inputs alone), the default first; empty when
    there are none."""
    tp, st, sp = configs.tiling, configs.storage, configs.scheduling
    if c:
        late = deferred(prog, c)
    else:
        near = nearest_contracts(prog)
        late = {op.out for op in prog.ops if not isinstance(op, Contract) and not near[op.out]}
    axes = {r.axes for r in prog.ops if isinstance(r, Reduce) and r.out in late}
    if len(axes) != 1 or len(next(iter(axes))) != 1:
        return []
    n = prog.axes[next(iter(axes))[0]]
    padded = 1 << (n - 1).bit_length()
    out = []
    if "generated" in sp.row_realizations:
        out.append(RowConfig())
        if padded <= st.row_resident_max_cols:
            # A warp spans 32 columns at least.
            out += [RowConfig("resident", warps=wp) for wp in sp.row_warps_resident if wp * 32 <= padded]
        for bn, bm, wp, stg in itertools.product(tp.row_chunk_widths, tp.row_block_m, sp.row_warps_chunked,
                                                 st.row_stages):
            if n % bn == 0 and bm * bn <= st.row_elems_per_warp * wp:
                out.append(RowConfig("chunked", bm, bn, wp, stg))
    if "inductor" in sp.row_realizations:
        out.append(RowConfig("inductor"))
    return out


def assemble(mode_map: dict[tuple[str, str], ChainMode], picks: list[Option], configs: Configs = DEFAULT,
             groups: tuple[tuple[str, ...], ...] = ()) -> Strategy:
    gemms: dict[str, GemmConfig] = {}
    acc1, hid = 1, 1
    rows: dict[str, RowConfig] = {}
    recipes: dict[tuple[str, str], str] = {}
    for o in picks:
        gemms.update(o.configs)
        rows.update(o.rows)
        if len(o.configs) == 2 and tuple(o.configs) not in groups:
            acc1, hid = o.acc1_depth, o.hidden_depth
            if o.recipe:
                recipes[tuple(o.configs)] = o.recipe
    note = ", ".join(f"{p}->{q}:{m.value}" for (p, q), m in mode_map.items())
    return Strategy(gemms, mode_map, acc1_depth=acc1, hidden_depth=hid, pdl=configs.scheduling.pdl, note=note,
                    rows=rows, recipes=recipes, groups=tuple(g for g in groups if set(g) <= set(gemms)))


@dataclasses.dataclass(frozen=True)
class Candidate:
    strategy: Strategy
    lowered: Lowered
    estimate_s: float


def _lower_ok(prog: Program, s: Strategy, limits: DeviceLimits, configs: Configs = DEFAULT) -> Lowered | None:
    try:
        return lower(prog, s, limits, configs=configs)
    except NotImplementedError:
        return None


def candidates(prog: Program, limits: DeviceLimits = BLACKWELL_LIMITS, per_unit: int | None = None,
               configs: Configs = DEFAULT) -> list[Candidate]:
    """Lowerable strategies from each unit's ``per_unit`` best options, best estimate first."""
    per_unit = configs.search.candidates_per_unit if per_unit is None else per_unit
    out = []
    for mode_map, groups in shapes(prog, limits, configs):
        unit_list = units(prog, mode_map, limits, configs, groups)
        # Row kernels keep their default here; coordinate search tunes them.
        for picks in itertools.product(*(u.options[:per_unit if u.options and u.options[0].configs else 1]
                                         for u in unit_list)):
            s = assemble(mode_map, list(picks), configs, groups)
            lowered = _lower_ok(prog, s, limits, configs)
            if lowered is not None:
                out.append(Candidate(s, lowered, estimate_s(lowered, configs.cost)))
    out.sort(key=lambda c: c.estimate_s)
    return out


def _unit_ok(prog: Program, mode_map: dict[tuple[str, str], ChainMode], o: Option, limits: DeviceLimits,
             configs: Configs = DEFAULT, groups: tuple = ()) -> bool:
    if not o.configs:
        # A row kernel option: it lowers with its contraction's kernel, so measurement decides.
        return True
    try:
        lower(prog, assemble(mode_map, [o], configs, groups), limits, only=set(o.configs), configs=configs)
        return True
    except NotImplementedError:
        return False


def _twins(prog: Program, unit_list: list[Unit], limits: DeviceLimits) -> list[int]:
    """Per unit, the first unit that computes the same thing on other tensors (itself if none): it takes that
    unit's pick instead of a search of its own. Register accumulators only."""
    contracts = {c.out: c for c in prog.contracts()}
    first: dict[tuple, int] = {}
    out = []
    for i, u in enumerate(unit_list):
        key: tuple = (i, )
        if on_registers(limits) and all(n in contracts for n in u.names):
            key = tuple((*(prog.axes[a]
                           for r in [axis_roles(prog, contracts[n])]
                           for a in (r.m, r.n, r.k)),
                         *((prog.input_layouts.get(v) or prog.values[v].axes) == prog.values[v].axes
                           for v in contracts[n].inputs), len(contracts[n].terms),
                         tuple(op.fn
                               for op in region(prog, n, riders=True)), tuple(op.fn
                                                                              for op in prog.ops
                                                                              if n in op.inputs))
                        for n in u.names)
            key += tuple(next(iter(o.configs.values())) for o in u.options)
        out.append(first.setdefault(key, i))
    return out


def _one_axis_apart(a: Option, b: Option) -> bool:
    """Same unit shape, and exactly one config field (or the row realization) differs; ring stages follow the
    other fields, so they do not count."""
    if a.configs.keys() != b.configs.keys() or (a.recipe, a.acc1_depth, a.hidden_depth) != (b.recipe, b.acc1_depth,
                                                                                            b.hidden_depth):
        return False
    fields = [f.name for f in dataclasses.fields(GemmConfig) if f.name != "stages"]
    diffs = sum(getattr(a.configs[k], f) != getattr(b.configs[k], f) for k in a.configs for f in fields)
    return diffs + (a.rows != b.rows) == 1


def _refine(i: int, space: list[Option], picks: list[Option], cur: float, mode_map, measure, configs: Configs, log,
            groups: tuple = (), follow=lambda picks: picks) -> tuple[float, list[Option]]:
    """Local search on unit ``i``: measure the pick's untried one-axis neighbors (best estimate first) within the
    budget, move to the fastest if it beats the pick, and repeat from there."""
    budget, tried = configs.search.refine_per_unit, {id(picks[i])}
    while budget > 0:
        near = [o for o in space if id(o) not in tried and _one_axis_apart(o, picks[i])][:budget]
        if not near:
            break
        best = cur
        for o in near:
            tried.add(id(o))
            budget -= 1
            trial = follow(picks[:i] + [o] + picks[i + 1:])
            s = assemble(mode_map, trial, configs, groups)
            t = measure(s)
            if log is not None:
                log(s, t)
            if t < best:
                best, new = t, trial
        if best >= cur:
            break
        cur, picks = best, new
    return cur, picks


def coordinate_search(prog: Program, measure, per_unit: int | None = None, limits: DeviceLimits = BLACKWELL_LIMITS,
                      log=None, sweeps: int | None = None, configs: Configs = DEFAULT) -> tuple[Strategy, float]:
    """Tune one unit at a time with the others fixed; ``measure(strategy) -> ms`` (inf on failure).

    A heuristic, not a joint optimum: it assumes a unit's cost does not depend on the other units' picks,
    which PDL overlap, L2 residency between kernels and the per-unit budget all violate. Every pick is
    measured as a whole plan, so the result is the best plan it measured, nothing more.
    """
    per_unit = configs.search.measured_per_unit if per_unit is None else per_unit
    sweeps = configs.search.sweeps if sweeps is None else sweeps
    best: tuple[Strategy, float] | None = None
    starts = (False, True) if on_registers(limits) else (False, )
    for (mode_map, groups), maps_first in itertools.product(shapes(prog, limits, configs), starts):
        unit_list = units(prog, mode_map, limits, configs, groups)
        spaces = [[o for o in u.options if _unit_ok(prog, mode_map, o, limits, configs, groups)] for u in unit_list]
        if not all(spaces):
            continue
        twin = _twins(prog, unit_list, limits)
        if on_registers(limits) and maps_first:
            mapped = [[o for o in s if any(c.map_a for c in o.configs.values())] for s in spaces]
            if not any(mapped):
                continue
            # An operand several units read stays out of HBM only if all of them map it: no single unit gains by it.
            spaces = [m + [o for o in s if not any(o is x for x in m)] for m, s in zip(mapped, spaces)]

        def follow(chosen: list[Option]) -> list[Option]:
            """The picks with every twin on its original's config."""
            return [
                p if twin[i] == i else dataclasses.replace(
                    p, configs=dict.fromkeys(p.configs, next(iter(chosen[twin[i]].configs.values()))))
                for i, p in enumerate(chosen)
            ]

        # Start each unit from its best-ranked option that actually compiles and runs.
        picks, cur = follow([space[0] for space in spaces]), float("inf")
        for i, space in enumerate(spaces):
            for o in space[:per_unit] if twin[i] == i else ():
                trial = follow(picks[:i] + [o] + picks[i + 1:])
                t = measure(assemble(mode_map, trial, configs, groups))
                if t < float("inf"):
                    picks, cur = trial, t
                    break
        if cur == float("inf"):
            continue
        for sweep in range(sweeps if len(spaces) > 1 else 1):
            # Later sweeps re-tune each unit against the others' final picks. Only options that compile and run
            # count against the per-unit budget, so infeasible configs cannot crowd out feasible ones.
            for i, space in enumerate(spaces):
                tried = 0
                for o in space if twin[i] == i else ():
                    if tried >= per_unit:
                        break
                    if o is picks[i]:
                        continue
                    trial = follow(picks[:i] + [o] + picks[i + 1:])
                    s = assemble(mode_map, trial, configs, groups)
                    t = measure(s)
                    if log is not None:
                        log(s, t)
                    tried += t < float("inf")
                    if t < cur:
                        cur, picks = t, trial
        for i, space in enumerate(spaces):
            if twin[i] == i:
                cur, picks = _refine(i, space, picks, cur, mode_map, measure, configs, log, groups, follow)
        s = assemble(mode_map, picks, configs, groups)
        if best is None or cur < best[1]:
            best = (s, cur)
    if best is None:
        raise NotImplementedError("no legal strategy for this program")
    return best


def check_configs(configs: Configs) -> None:
    """What the core can interpret: every rewrite id is implemented and every recipe has a realization.
    (Value domains are checked by the schemas when the records are built.)"""
    unknown = [r.id for r in configs.rewrites if r.id not in _REWRITES]
    if unknown:
        raise ValueError(f"configs {configs.name!r}: no rewrite implements {unknown}")
    for recipe in configs.recipes:
        _check_recipe(recipe)


# The rewrites the core implements, by ``configs.RewriteRule.id``.
_REWRITES = {
    "sum_contractions": sum_contractions, "commute_row_scale": commute_row_scale, "uncenter_second_moment":
    uncenter_second_moment, "approx_transcendentals": approx_transcendentals
}


def variants(prog: Program, allow_sampled: bool = False,
             configs: Configs = DEFAULT) -> list[tuple[str, Program, Numerics]]:
    """The program as traced plus each semantic rewrite: (label, program, what the rewrite preserves).

    A ``SAMPLED`` rewrite is accurate only on the inputs it was checked on, so a reusable plan must not use it
    unless the caller opts in (``allow_sampled``). This is numerical legality only; whether a variant can be
    executed (STREAM, SLAB, ...) is decided separately by the strategy space.
    """
    out = [("as-traced", prog, Numerics.EXACT)]
    unknown = [r.id for r in configs.rewrites if r.id not in _REWRITES]
    if unknown:
        raise ValueError(f"configs {configs.name!r}: no rewrite implements {unknown}")
    found = [rw for r in configs.rewrites if r.enabled for rw in _REWRITES[r.id](prog)]
    found += verified_unary(prog, gfx950.unary_tables)
    for rw in found:
        if rw.guarantee is Guarantee.SAMPLED and not allow_sampled:
            continue
        out.append((f"{rw.rule} [{rw.guarantee.value}]: {rw.note}", rw.program, rw.numerics))
    return out
