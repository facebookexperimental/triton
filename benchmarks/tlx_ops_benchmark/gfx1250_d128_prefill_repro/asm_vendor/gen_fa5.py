#!/usr/bin/env python3
"""gen_fa3.py: generate fa3.s, the hand-scheduled gfx1250 assembly version of the head-128 full-attention prefill kernel.

Same math / bit pattern as fa2.hip (8 waves, 2 per SIMD, 32 rows per wave, two stock BLOCK_M 128 programs per
workgroup). The generator tracks the VGPR MSB mode (s_set_vgpr_msb) and the gfx1250 hazards:
  * WMMA (bf16 16x16x32, category 0) D read by a later VALU, or any WMMA operand written by a later VALU: 4 VALU wait
    states (only non-WMMA VALU and v_nop are counted here: conservative);
  * TRANS result read (or TRANS source written) by the next non-TRANS VALU: at least one VALU in between;
  * TDM issue after TDM issue: s_wait_tensorcnt <= 10 in between;
  * memory address registers are not modified while the access is in flight (s_wait_xcnt / data waits).
Usage: gen_fa3.py out.s [NAME=VALUE ...]
"""
import sys
import math

OPT = dict(NSLOT=8, WG4=0, DBG=0, PRB=0, PROF=0, SKEW=0, SHIFT=0, SCHED=0, EXPERT=0, SPREAD=0, DSE=2, BAT=0, BAL=0, SCHK=0, EVEN=0, BANKS=0, S2=0, BUD=6.0, CEXP=2.6, MIXR=0, RST=0, SPLITRS=0, SALUI=0, DSP=0, DS0=8, MAXOPS=3, DSFIRST=0, DSE2=1, PRO2=0, MASKS=0, TAIL2=0, FTDM=0, PROGW=0, S3=0, S3E=2, S3R=3, RRING=0, IPREF=0, PRO3=0, RPIPE=0, RPSER=0, RPCAP=0, RPSAFE=0, RPNB=0, ASC=0, TPF=0, TPFS=2048, TPF2=0, MSG=0, TDM1=0, DEFER=0, LOOP2=0, HYB=0, L8END=0, EARLYX=0, RSKIP=0, EARLY0=0, EXCHEAP=0, E0LIM=0, PKSUB=0, PSTAMP=0, PEEKB=0, QZS=0, SPLIT=0, PERS=0, UNR4=0, PTW=0, QLATE=0, S3MAX=4, S3MA=0, S3MB=0, S3EA=0, S3EB=0, S3BUD=0, S3CW=10, S3PW=10, S3KW=10, S3DB1=0, S3DB2=0, S3RB2=0, S3AA=0, S3AB=0, S3NXP=0, S3P1=0, FASTX=0, FAST2=0, TW=8, EARLY=0, PRIO=0, PRIO0=0, LV=5, LT=9, LP=9, MAXPER=4, TSTORE=0)
for a in sys.argv[2:]:
    k, v = a.split("=")
    OPT[k] = int(v)
WG4 = OPT["WG4"]
if WG4 and OPT["NSLOT"] == 8:
    OPT["NSLOT"] = 5
NSLOT = OPT["NSLOT"]
assert NSLOT == 8 or (WG4 and NSLOT == 5)
UNR = 8 if NSLOT == 8 else 10
# X_t must certify tiles <= t+3 landed; tile t+NSLOT-1 was just issued -> at most NSLOT-4 tiles in flight      # loop unroll: multiple of NSLOT and of 2 (P parity)
NW = 2 if WG4 else 4                # waves per workgroup (WG4=1: 2 waves = one 16-token stock program)
QOFFS = [0, 8192] if WG4 else [0]   # TDM quarters per wave: wq (and wq + 2 for 2-wave workgroups)
OPT_T = 2 * len(QOFFS)              # TDM ops per tile per wave
OPT["TW"] = min(OPT["TW"], OPT_T * (NSLOT - 4))
KREG = 0                    # LDS: K slot s at s*16384
VREG = NSLOT * 16384        # V slot s at VREG + s*16384
if WG4:
    # 4-wave workgroup = one stock program (16 tokens); two workgroups per CU (LDS 160 KB each): the peek tile uses
    # K slot NSLOT-1 during the prologue (the ring fills slots 0..NSLOT-2 then), the overflow flags K slot 0 after
    # the loop (zeroed behind a barrier once all TDM writes landed)
    PEEK = (NSLOT - 1) * 16384
    OVF = 0
    LDS_SIZE = 2 * NSLOT * 16384
else:
    PEEK = 2 * NSLOT * 16384    # peek tile h at PEEK + h*16384
    OVF = PEEK + 2 * 16384      # 2 dwords
    LDS_SIZE = OVF + 8
    if OPT.get("PERS"):
        LDS_SIZE = OVF + 16          # + next-block index slot (OVF + 8)

# ---------------- VGPR map ----------------
# 64 rows per wave (4 row blocks), one wave per SIMD, 1024 VGPRs (4 banks of 256)
NRB = 4
S0 = 0          # S[rb][cb] = S0 + rb*32 + cb*8      (bank 0: 0-127)
SEED = 128      # seed[rb] = SEED + rb*8              (128-159)
T0 = 160        # 16 temps                            (160-175)
LR = 176        # L[rb] = LR + rb                     (176-179)
MR = 180        # M[rb] (rerun)                       (180-183)
LKA, LKB, LVA, LVB = 184, 185, 186, 187
VLANE, VHI, VR16, VLP = 188, 189, 190, 191
MPK = 192       # peek row max per rb                 (192-195)
VT = 196        # misc temps                          (196-223)
KB = 256        # K tile: K[cb][ks] = KB + (cb*4 + ks)*8   (bank 1: 256-383)
VB = 384        # V tile: V[db][ks] = VB + (db*2 + ks)*8   (bank 1: 384-511)
BA, BB = KB, KB + 64
ACC = 512       # acc[rb][db] = ACC + rb*64 + db*8   (bank 2)
Q = 768         # q[rb][ks] = Q + rb*32 + ks*8       (bank 3: 768-895)
P = [896, 960]  # P[b][rb][ks] = P[b] + rb*16 + ks*8 (bank 3)


SR_OVR = [None]
FALLBACK = [None]
DYNSI = [False]


def SR(rb):
    """S row block base. BANKS=1: even row blocks in bank 0 (0-63), odd in bank 3 (896-959), so the softmax of row
    block r+1 never touches the bank the QK WMMAs of row block r write."""
    if SR_OVR[0] is not None:
        return SR_OVR[0][rb]
    if OPT["BANKS"]:
        return (0 if rb % 2 == 0 else 896) + (rb // 2) * 32
    return S0 + rb * 32


def PR(pb, rb):
    """P[pb][rb] base (16 regs). BANKS=1: same bank as S[rb] (even: 64-127, odd: 960-1023)."""
    if OPT["BANKS"]:
        return (64 if rb % 2 == 0 else 960) + pb * 32 + (rb // 2) * 16
    return P[pb] + rb * 16

# ---------------- SGPR map ----------------
SA = dict(qp=4, kc=6, vc=8, outp=10, cu=12, seql=14, bt=16, bt_stride=18, nseq=19, nprog=20, qoff=21, seq64=22,
          pid=23, kvh=24, qbg=25, seq=26, cs=27, qlen=28, qb=29, seqlen=30, ctx=31, w=32, half=33, ntl0=34, ntl1=35,
          safe0=36, safe1=37, nt=38, safe_me=39, tdmw=40, qtok0=41, btrow=42, bthi=44, wq=45, kcb=46, vcb=48,
          g0=52, g1=56, qbytes=50, btbytes=51, npm1=69, t=64, jm2=65, jm1=66, page=67, ttile=68, tmp=70, ov0=80, ov1=81, mine=82, tt=83, cnt=84)
# s70..s79 temps; s[86:87] temp pair; s88.. misc


def vr(base, n=1):
    return (base, n)


class Gen:
    def __init__(self):
        self.out = []
        self.msb = 0          # current mode byte: src0 | src1<<2 | src2<<4 | dst<<6
        self.hist = []        # recent VALU-class instrs: dict(kind, reads, writes)
        self.lbl = 0
        self.tdm_since_wait = False
        self.vhist = []       # expert mode: last 15 VALU-class instrs (reads, writes)
        self.mhist = []       # expert mode: source VGPR sets of the last 7 DS / VMEM instrs
        self.in_helper = False

    # ---- low level ----
    def raw(self, s):
        if OPT["EXPERT"] and not self.in_helper and s.startswith(("ds_", "buffer_", "global_", "flat_", "scratch_")):
            # untracked memory op (cold code): drain VALU first, wait for its source reads after
            self.out.append("\ts_wait_alu depctr_va_vdst(0)")
            self.out.append("\t" + s)
            self.out.append("\ts_wait_alu depctr_vm_vsrc(0)")
            self.vhist = []
            self.mhist = []
            return
        self.out.append("\t" + s)

    def xwait_all(self):
        if OPT["EXPERT"]:
            self.out.append("\ts_wait_alu depctr_va_vdst(0)")
            self.out.append("\ts_wait_alu depctr_vm_vsrc(0)")
            self.vhist = []
            self.mhist = []

    def xvalu(self, reads, writes):
        """expert mode bookkeeping for a VALU-class instr about to issue: WAR vs pending DS / VMEM source reads."""
        if not OPT["EXPERT"]:
            return
        if self.mhist and any(writes & m for m in self.mhist):
            self.out.append("\ts_wait_alu depctr_vm_vsrc(0)")
            self.mhist = []
        self.vhist.append((set(reads), set(writes)))
        if len(self.vhist) > 15:
            self.vhist.pop(0)

    def label(self, name):
        # control-flow merge: the MSB mode must be the same on every incoming edge (callers force mode 0 before
        # every branch and label). The hazard history is kept (the skipped code holds no VALU, or the code after the
        # merge does not depend on WMMAs issued before it); cold merges use place(flush=True).
        self.out.append(name + ":")

    def newlabel(self, stem="L"):
        self.lbl += 1
        return f".L{stem}{self.lbl}"

    def set_msb(self, mode):
        if mode != self.msb:
            self.raw(f"s_set_vgpr_msb 0x{(self.msb << 8) | mode:x}")
            self.msb = mode

    def msb0(self):
        self.set_msb(0)

    def need(self, fields):
        """fields: dict field->bank; returns new mode keeping unspecified fields."""
        pos = dict(src0=0, src1=2, src2=4, dst=6)
        mode = self.msb
        for f, b in fields.items():
            mode = (mode & ~(3 << pos[f])) | (b << pos[f])
        return mode

    @staticmethod
    def rn(r):
        base, n = r
        lo = base & 255
        assert (base >> 8) == ((base + n - 1) >> 8), f"range crosses bank {r}"
        return f"v{lo}" if n == 1 else f"v[{lo}:{lo + n - 1}]"

    @staticmethod
    def regs(r):
        return set(range(r[0], r[0] + r[1]))

    def flush_hazards(self):
        """before a label / branch target: assume worst case for following code (emit nops to clear windows)."""
        k = self.wmma_window_need(set(), set(), force=True)
        for _ in range(k):
            self._nop()
        self.hist = []

    # ---- hazard tracking ----
    def wmma_window_need(self, reads, writes, force=False):
        """number of extra VALU wait states needed before a VALU that reads `reads` / writes `writes`."""
        need = 0
        cnt = 0   # non-WMMA VALU since
        for h in reversed(self.hist):
            if h["kind"] == "wmma":
                if force or (h["writes"] & reads) or ((h["writes"] | h["reads"]) & writes):
                    need = max(need, 4 - cnt)
                continue
            cnt += 1
            if cnt >= 4:
                break
        return max(need, 0)

    def trans_need(self, reads, writes):
        if not self.hist:
            return 0
        h = self.hist[-1]
        if h["kind"] == "trans" and ((h["writes"] & reads) or (h["reads"] & writes)):
            return 1
        return 0

    def _nop(self):
        self.raw("v_nop")
        self.hist.append(dict(kind="valu", reads=set(), writes=set()))
        self.hist = self.hist[-40:]

    # ---- instruction emitters ----
    def valu(self, text_fn, fields, reads, writes, kind="valu"):
        """text_fn: callable producing the text after msb is set; fields: msb fields needed;
        reads / writes: sets of full VGPR numbers."""
        if getattr(self, "rec", None) is not None:
            self.rec.append(dict(text_fn=text_fn, fields=fields, reads=set(reads), writes=set(writes), kind=kind))
            return
        n = self.wmma_window_need(reads, writes)
        if kind != "trans":
            n = max(n, self.trans_need(reads, writes))
        for _ in range(n):
            self._nop()
        self.set_msb(self.need(fields))
        self.xvalu(reads, writes)
        self.raw(text_fn())
        self.hist.append(dict(kind=kind, reads=reads, writes=writes))
        self.hist = self.hist[-40:]

    def wmma(self, D, A, B, C):
        """C: register base or None (inline 0). A/B: (base, 8)."""
        f = dict(dst=D >> 8, src0=A >> 8, src1=B >> 8)
        if C is not None:
            f["src2"] = C >> 8
        # WMMA D -> WMMA A/B overlap rule (5 states) never occurs here; VALU write -> WMMA read is interlocked.
        self.set_msb(self.need(f))
        rd0 = self.regs((A, 8)) | self.regs((B, 8)) | (self.regs((C, 8)) if C is not None else set())
        self.xvalu(rd0, self.regs((D, 8)))
        cs = "0" if C is None else self.rn((C, 8))
        self.raw(f"v_wmma_f32_16x16x32_bf16 {self.rn((D, 8))}, {self.rn((A, 8))}, {self.rn((B, 8))}, {cs}")
        rd = self.regs((A, 8)) | self.regs((B, 8)) | (self.regs((C, 8)) if C is not None else set())
        self.hist.append(dict(kind="wmma", reads=rd, writes=self.regs((D, 8))))
        self.hist = self.hist[-40:]

    def ds_load(self, dst, addr, off):
        self.set_msb(self.need(dict(dst=dst >> 8, src0=addr >> 8)))
        o = f" offset:{off}" if off else ""
        assert 0 <= off < 65536
        if OPT["EXPERT"]:
            d4 = set(range(dst, dst + 4))
            if any((w & (d4 | {addr})) or (r & d4) for (r, w) in self.vhist):
                self.out.append("\ts_wait_alu depctr_va_vdst(0)")
                self.vhist = []
            self.mhist.append({addr})
            if len(self.mhist) > 7:
                self.mhist.pop(0)
        self.in_helper = True
        self.raw(f"ds_load_b128 {self.rn((dst, 4))}, {self.rn((addr, 1))}{o}")
        self.in_helper = False

    # common VALU forms
    def v2(self, op, d, a, b, kind="valu", dn=1, an=1, bn=1):
        """op d, a, b where a/b are VGPR ints or strings (sgpr/const)."""
        fields = {}
        reads, writes = set(), set(range(d, d + dn))
        fields["dst"] = d >> 8
        sa = sb = None
        if isinstance(a, int):
            fields["src0"] = a >> 8
            reads |= set(range(a, a + an))
            sa = lambda: self.rn((a, an))
        else:
            sa = lambda: a
        if isinstance(b, int):
            fields["src1"] = b >> 8
            reads |= set(range(b, b + bn))
            sb = lambda: self.rn((b, bn))
        else:
            sb = lambda: b
        self.valu(lambda: f"{op} {self.rn((d, dn))}, {sa()}, {sb()}", fields, reads, writes, kind)

    def v1(self, op, d, a, kind="valu"):
        fields = {"dst": d >> 8}
        reads = set()
        if isinstance(a, int):
            fields["src0"] = a >> 8
            reads = {a}
            sa = lambda: self.rn((a, 1))
        else:
            sa = lambda: a
        self.valu(lambda: f"{op} {self.rn((d, 1))}, {sa()}", fields, reads, {d}, kind)

    def exp(self, d, a):
        self.v1("v_exp_f32", d, a, kind="trans")

    def mov(self, d, a):
        self.v1("v_mov_b32", d, a)

    def pk_add(self, d, a, b):
        self.v2("v_pk_add_f32", d, a, b, dn=2, an=2, bn=2)

    def add(self, d, a, b):
        self.v2("v_add_f32", d, a, b)

    def sub(self, d, a, b):
        self.v2("v_sub_f32", d, a, b)

    def cvt(self, d, lo, hi):
        self.v2("v_cvt_pk_bf16_f32", d, lo, hi)

    def max3(self, d, a, b, c):
        fields = {"dst": d >> 8, "src0": a >> 8, "src1": b >> 8, "src2": c >> 8}
        self.valu(lambda: f"v_maximum3_f32 {self.rn((d, 1))}, {self.rn((a, 1))}, {self.rn((b, 1))}, {self.rn((c, 1))}",
                  fields, {a, b, c}, {d})

    def vmax(self, d, a, b):
        self.v2("v_maximum_f32", d, a, b)

    def permx16(self, d, a, ssel):
        fields = {"dst": d >> 8, "src0": a >> 8}
        self.valu(lambda: f"v_permlanex16_b32 {self.rn((d, 1))}, {self.rn((a, 1))}, {ssel}, 0xfedcba98 op_sel:[1,0]",
                  fields, {a}, {d})

    def salu(self, s):
        self.raw(s)

    def tdm(self, g0, g1):
        if self.tdm_since_wait:
            self.raw("s_wait_tensorcnt 0xa")
        self.raw(f"tensor_load_to_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")
        self.tdm_since_wait = True

    def wait_tensor(self, n):
        self.raw(f"s_wait_tensorcnt 0x{n:x}")
        if n <= 10:
            self.tdm_since_wait = False

    def branch(self, op, target, flush=False):
        self.msb0()
        if flush:
            self.flush_hazards()
        self.raw(f"{op} {target}")

    def place(self, name, flush=False):
        self.msb0()
        if flush:
            self.flush_hazards()
        self.label(name)


g = Gen()
s = SA
PROF = OPT["PROF"]


def pstart():
    if PROF == 1:
        g.raw("s_get_shader_cycles_u64 s[100:101]")


def pend(k):
    """accumulate cycles since pstart() into s(93+k) (PROF=1 only: the counters would bias the PROF=3 stamps)."""
    if PROF == 1:
        g.raw("s_get_shader_cycles_u64 s[102:103]")
        g.raw("s_sub_co_u32 s102, s102, s100")
        g.raw(f"s_add_co_u32 s{93 + k}, s{93 + k}, s102")


TT0 = 64


NSTAMP = [0]


def stamp(idx=None):
    """PROF=3: record the cycle counter into lane NSTAMP (or idx) of v252 (prologue / epilogue phases)."""
    if PROF != 3:
        return
    g.msb0()
    g.raw("s_get_shader_cycles_u64 s[102:103]")
    if idx is None:
        idx = NSTAMP[0]
        NSTAMP[0] += 1
    g.raw(f"v_writelane_b32 v252, s102, {idx}")


def tev(k):
    """PROF=2: record the cycle counter of event k (0..5) of tiles TT0..TT0+7 into lanes of v252 / v253."""
    if PROF != 2:
        return
    R = g.raw
    g.msb0()
    sk = g.newlabel("tev")
    R(f"s_sub_co_i32 s102, {sp('t')}, {TT0}")
    R("s_cmp_gt_u32 s102, 7")
    R(f"s_cbranch_scc1 {sk}")
    R("s_mul_i32 s102, s102, 6")
    R(f"s_add_co_i32 s102, s102, {k}")
    R("s_get_shader_cycles_u64 s[100:101]")
    R("s_cmp_lt_u32 s102, 32")
    sk2 = g.newlabel("tev2")
    g.msb0()
    R(f"s_cbranch_scc0 {sk2}")
    R("v_writelane_b32 v252, s100, s102")
    R(f"s_branch {sk}")
    g.label(sk2)
    R("s_sub_co_i32 s102, s102, 32")
    R("v_writelane_b32 v253, s100, s102")
    g.label(sk)


def pwait(text, k):
    pstart()
    g.raw(text)
    pend(k)


def sp(name, k=0):
    return f"s{s[name] + k}"


def spair(name):
    return f"s[{s[name]}:{s[name] + 1}]"


# ============================ prologue ============================
def mkdesc(q, lo, hi, nbytes):
    """raw buffer resource (gfx1250 layout: base [56:0], num_records [101:57]) in s[q:q+3]; lo / hi / nbytes: SGPR
    names. Accesses at offsets >= nbytes return 0 / are dropped."""
    R = g.raw
    R(f"s_mov_b32 s{q}, {lo}")
    R(f"s_lshl_b32 s{q + 1}, {nbytes}, 25")
    R(f"s_and_b32 s{q + 2}, {hi}, 0x1ffffff")
    R(f"s_or_b32 s{q + 1}, s{q + 1}, s{q + 2}")
    R(f"s_lshr_b32 s{q + 2}, {nbytes}, 7")
    R(f"s_mov_b32 s{q + 3}, 0")


def split_ranges():
    """NUM_SPLITS = 3 tail launch (AttentionProgram.initialize): active = program tile end (ntl1), S_eff =
    max(min(active // 3, 3), 1), split s owns [s*active // S_eff, (s+1)*active // S_eff), empty for s >= S_eff (exit).
    Per group: safe = (ctx + q0 + 1) // 64 clamped to [lo, hi - 1]; peek / masks / 3-tile floor relative to lo.
    Implemented by re-basing everything on lo: bt row + lo, ctx - 64 lo, ntl* = hi - lo, safe* - lo."""
    R = g.raw
    R(f"s_mul_hi_u32 s70, {sp('ntl1')}, 0xaaaaaaab")
    R("s_lshr_b32 s70, s70, 1")                           # active // 3
    R("s_min_u32 s70, s70, 3")
    R("s_max_u32 s102, s70, 1")                           # S_eff
    R("s_cmp_ge_u32 s101, s102")
    R("s_cbranch_scc1 .Lend")                             # empty split
    for k, dst in ((0, "s72"), (1, "s73")):               # lo = s*active // S_eff, hi = (s+1)*active // S_eff
        R(f"s_add_co_i32 s70, s101, {k}")
        R(f"s_mul_i32 s70, s70, {sp('ntl1')}")
        R("s_mul_hi_u32 s71, s70, 0xaaaaaaab")
        R("s_lshr_b32 s71, s71, 1")                       # x // 3
        R("s_lshr_b32 s74, s70, 1")                       # x // 2
        R("s_cmp_eq_u32 s102, 2")
        R("s_cselect_b32 s71, s74, s71")
        R("s_cmp_eq_u32 s102, 1")
        R(f"s_cselect_b32 {dst}, s70, s71")
    # safe per group: (ctx + qb*32 + 16h + 1) >> 6, clamped to [lo, hi - 1], then relative to lo
    R("s_add_co_i32 s75, s73, -1")
    for h in range(2):
        sf = sp(f"safe{h}")
        R(f"s_lshl_b32 s70, {sp('qb')}, 5")
        R(f"s_add_co_i32 s70, s70, {16 * h + 1}")
        R(f"s_add_co_i32 s70, s70, {sp('ctx')}")
        R("s_ashr_i32 s70, s70, 6")
        R("s_min_i32 s70, s70, s75")
        R("s_max_i32 s70, s70, s72")
        R(f"s_sub_co_i32 {sf}, s70, s72")
    R("s_sub_co_i32 s70, s73, s72")
    R(f"s_mov_b32 {sp('ntl0')}, s70")
    R(f"s_mov_b32 {sp('ntl1')}, s70")
    R("s_lshl_b32 s70, s72, 6")
    R(f"s_sub_co_i32 {sp('ctx')}, {sp('ctx')}, s70")      # masks: key positions relative to lo
    # bt row re-based on lo; pages of tiles lo .. lo + 6 reloaded
    R("s_lshl_b32 s70, s72, 2")
    R("s_mov_b32 s71, 0")
    R(f"s_add_nc_u64 {spair('btrow')}, {spair('btrow')}, s[70:71]")
    R(f"s_sub_co_i32 {sp('bthi')}, {sp('bthi')}, s72")
    R("s_sub_co_i32 s103, s103, s70")
    R("s_max_i32 s103, s103, 0")
    mkdesc(16, f"s{s['btrow']}", f"s{s['btrow'] + 1}", "s103")
    for t in range(NSLOT - 1):
        R(f"s_min_i32 s70, {sp('bthi')}, {t}")
        R("s_max_i32 s70, s70, 0")
        R("s_lshl_b32 s70, s70, 2")
        R(f"s_buffer_load_b32 s{80 + t}, s[16:19], s70")
    R("s_wait_kmcnt 0x0")
    R("s_wait_xcnt 0x0")


def ptw_whole(base_pair, page_sgpr, lds_off):
    """one whole 16 KB tile (one page, this KV head) global -> LDS lds_off with a single TDM op of this wave."""
    R = g.raw
    g0, g1 = s["g0"], s["g1"]
    R(f"s_lshr_b32 s77, {page_sgpr}, 17")
    R(f"s_lshl_b32 s76, {page_sgpr}, 15")
    R(f"s_add_nc_u64 s[76:77], {base_pair}, s[76:77]")
    R(f"s_lshl_b32 s72, {sp('wq')}, 12")               # the bases carry + wq*4096 (quarter scheme): remove it
    R("s_sub_co_u32 s76, s76, s72")
    R("s_sub_co_ci_u32 s77, s77, 0")
    R(f"s_mov_b32 s{g0 + 1}, {lds_off}")
    R(f"s_mov_b32 s{g0 + 2}, s76")
    R("s_and_b32 s77, s77, 0x1ffffff")
    R(f"s_or_b32 s{g0 + 3}, s77, 0x80000000")
    g.tdm(g0, g1)


def ptw_prologue():
    """PTW: the prologue's peeks and tiles 0-2 as whole-tile TDM ops spread over the 4 waves (2 per wave, no
    tensorcnt <= 10 stall): w0 peek0 + K0, w1 peek1 + V0, w2 K1 + V1, w3 K2 + V2. Tiles 3-6 follow by quarters
    after the tile-0 compute (DEFER)."""
    R = g.raw
    g1 = s["g1"]
    R(f"s_mov_b32 s{g1 + 2}, 0x800000")               # tensor_dim1 = 128 rows (whole tile)
    R(f"s_mov_b32 s{g1 + 4}, 128")                    # tile_dim1 = 128
    done = g.newlabel("ptwd")
    labs = [g.newlabel(f"ptw{w}") for w in range(4)]
    for w in range(3):
        R(f"s_cmp_eq_u32 {sp('w')}, {w}")
        g.branch("s_cbranch_scc1", labs[w])
    g.branch("s_branch", labs[3])
    for w in range(4):
        g.label(labs[w])
        if w < 2:
            npk = g.newlabel("ptwn")
            R(f"s_cmp_eq_u32 {sp(f'safe{w}')}, 0")
            R(f"s_cbranch_scc1 {npk}")
            R(f"s_add_co_i32 s70, {sp(f'safe{w}')}, -1")
            R(f"s_min_i32 s70, s70, {sp('bthi')}")
            R("s_lshl_b32 s70, s70, 2")
            R("s_buffer_load_b32 s75, s[16:19], s70")
            R("s_wait_kmcnt 0x0")
            R(f"s_min_u32 s75, s75, {sp('npm1')}")
            ptw_whole(spair('kcb'), "s75", PEEK + w * 16384)
            g.label(npk)
            R(f"s_min_u32 s75, s80, {sp('npm1')}")
            ptw_whole(spair('kcb') if w == 0 else spair('vcb'), "s75", (KREG if w == 0 else VREG))
        else:
            R(f"s_min_u32 s75, s{80 + w - 1}, {sp('npm1')}")
            ptw_whole(spair('kcb'), "s75", KREG + (w - 1) * 16384)
            ptw_whole(spair('vcb'), "s75", VREG + (w - 1) * 16384)
        g.branch("s_branch", done)
    g.label(done)
    R(f"s_mov_b32 s{g1 + 2}, 0x200000")               # back to the quarter descriptor
    R(f"s_mov_b32 s{g1 + 4}, 32")
    g.tdm_since_wait = True


def lane_ids():
    R = g.raw
    R(f"v_and_b32 v{VLANE}, 31, v0")
    R(f"v_lshrrev_b32 v{VHI}, 4, v{VLANE}")
    R(f"v_and_b32 v{VR16}, 15, v0")
    R(f"v_readfirstlane_b32 {sp('tmp')}, v0")
    R(f"s_lshr_b32 {sp('w')}, {sp('tmp')}, 5")


def prologue():
    R = g.raw
    R("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1")
    R("s_mov_b64 s[64:65], 0")
    R("v_nop")
    g.in_helper = True
    R("global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE")
    g.in_helper = False
    if OPT["EXPERT"]:
        R("s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, 0, 2), 2")
    if PROF:
        R("s_get_shader_cycles_u64 s[102:103]")
        R("s_mov_b32 s94, s102")
    stamp()
    # workgroup id (same sequence as the compiler)
    R("s_bfe_u32 s2, ttmp6, 0x4000c")
    R("s_and_b32 s3, ttmp6, 15")
    R("s_add_co_i32 s2, s2, 1")
    R("s_getreg_b32 s70, hwreg(HW_REG_IB_STS2, 6, 4)")
    R("s_mul_i32 s2, ttmp9, s2")
    R("s_add_co_i32 s3, s3, s2")
    R("s_cmp_eq_u32 s70, 0")
    R(f"s_cselect_b32 {sp('pid')}, ttmp9, s3")
    if OPT["SPLIT"]:
        # split-KV tail launch: workgroup = (q block, kv head) pair x split; s101 = split index
        R(f"s_mul_hi_u32 s70, {sp('pid')}, 0xaaaaaaab")
        R("s_lshr_b32 s70, s70, 1")                       # pid / 3
        R("s_mul_i32 s71, s70, 3")
        R(f"s_sub_co_i32 s101, {sp('pid')}, s71")
        R(f"s_mov_b32 {sp('pid')}, s70")
    if OPT["PERS"]:
        # persistent workgroups: block index = pid, pid + G, ... (G = min(2 nprog, NCU)); kernel args reloaded per block;
        # lane ids from v0 (the work-item id, overwritten later) once, before the block loop
        assert not OPT["SPLIT"] and not PROF
        lane_ids()
        g.place(".Lblk", flush=True)
        g.xwait_all()
    R("s_load_b512 s[4:19], s[0:1], 0x0")
    R("s_load_b96 s[20:22], s[0:1], 0x40")
    R(f"s_load_b32 {sp('qbytes')}, s[0:1], 0x4c")
    R(f"s_load_b32 {sp('btbytes')}, s[0:1], 0x50")
    R(f"s_load_b32 {sp('npm1')}, s[0:1], 0x54")
    R("s_wait_kmcnt 0x0")
    if OPT.get("PSTAMP"): pass
    R("s_wait_xcnt 0x0")
    # bounds: program id < (2 or 4) * nprog1, else exit
    R(f"s_lshl_b32 s70, {sp('nprog')}, {2 if WG4 else 1}")
    R(f"s_cmp_ge_u32 {sp('pid')}, s70")
    R("s_cbranch_scc1 .Lend")
    # lane ids
    if not OPT["PERS"]:
        lane_ids()
    R(f"s_and_b32 {sp('kvh')}, {sp('pid')}, 1")
    if WG4:
        # w = half*2 + local wave (same row mapping as the 4-wave workgroup)
        R(f"s_bfe_u32 s70, {sp('pid')}, 0x10001")        # half = (pid >> 1) & 1
        R("s_lshl_b32 s70, s70, 1")
        R(f"s_add_co_i32 {sp('w')}, {sp('w')}, s70")
        R(f"s_lshr_b32 s70, {sp('pid')}, 2")
    else:
        R(f"s_lshr_b32 s70, {sp('pid')}, 1")
    R(f"s_add_co_i32 s71, {sp('qoff')}, {sp('nprog')}")
    R("s_add_co_i32 s71, s71, -1")
    if OPT["ASC"]:
        R(f"s_add_co_i32 {sp('qbg')}, {sp('qoff')}, s70")     # ascending block order (debug / small batches)
    else:
        R(f"s_sub_co_i32 {sp('qbg')}, s71, s70")
    # seq = #{s in 1..num_seqs-1 : (cu[s] >> 5) + s <= qbg}, 32 lanes per round (cu is monotone)
    R(f"s_add_co_i32 {sp('npm1')}, {sp('npm1')}, -1")
    R(f"s_add_co_i32 s70, {sp('nseq')}, 1")
    R("s_lshl_b32 s70, s70, 2")
    mkdesc(76, f"s{s['cu']}", f"s{s['cu'] + 1}", "s70")
    R(f"s_mov_b32 {sp('seq')}, 0")
    R("s_mov_b32 s72, 1")                      # first s of this round
    lp, done = g.newlabel("seq"), g.newlabel("seqd")
    g.label(lp)
    R(f"s_cmp_ge_u32 s72, {sp('nseq')}")
    R(f"s_cbranch_scc1 {done}")
    R("s_cmp_gt_u32 s72, 0x100000")            # guard
    R("s_cbranch_scc1 .Lend")
    R(f"v_add_nc_u32 v{VT}, s72, v{VLANE}")             # s
    R(f"v_cmp_gt_u32 vcc_lo, {sp('nseq')}, v{VT}")      # s < num_seqs
    R("s_and_saveexec_b32 s73, vcc_lo")
    R(f"v_lshlrev_b32 v{VT + 1}, 2, v{VT}")
    R(f"buffer_load_b32 v{VT + 2}, v{VT + 1}, s[76:79], null offen")
    R("s_wait_loadcnt 0x0")
    if OPT.get("PSTAMP"): pass
    R(f"v_ashrrev_i32 v{VT + 2}, 5, v{VT + 2}")
    R(f"v_add_nc_u32 v{VT + 2}, v{VT + 2}, v{VT}")
    R(f"v_cmp_ge_i32 vcc_lo, {sp('qbg')}, v{VT + 2}")
    R("s_and_b32 s74, vcc_lo, exec_lo")
    R("s_mov_b32 exec_lo, s73")
    R("s_bcnt1_i32_b32 s74, s74")
    R(f"s_add_co_i32 {sp('seq')}, {sp('seq')}, s74")
    R("s_add_co_i32 s72, s72, 32")
    R(f"s_branch {lp}")
    g.label(done)
    if OPT["PRO2"]:
        # bt row descriptor + page loads of tiles 0 .. NSLOT-2 (s80 ..), seqlen (desc s[96:99]) and cs / next cs,
        # all in one batch with a single wait
        R(f"s_lshl_b32 s70, {sp('seq')}, 2")
        R(f"s_lshl_b32 s71, {sp('seq')}, 3")
        R(f"s_cmp_eq_u32 {sp('seq64')}, 0")
        R("s_cselect_b32 s87, s70, s71")
        R(f"s_lshl_b32 s71, {sp('nseq')}, 2")
        R(f"s_lshl_b32 s70, {sp('nseq')}, 3")
        R(f"s_cmp_eq_u32 {sp('seq64')}, 0")
        R("s_cselect_b32 s70, s71, s70")
        mkdesc(96, f"s{s['seql']}", f"s{s['seql'] + 1}", "s70")
        R(f"s_buffer_load_b32 {sp('seqlen')}, s[96:99], s87")
        # (bt / bt_stride / nseq args live in s16-s19: the bt descriptor overwrites them, so it comes last)
        R(f"s_mul_i32 s70, {sp('seq')}, {sp('bt_stride')}")
        R("s_lshl_b32 s70, s70, 2")
        R("s_mov_b32 s71, 0")
        R(f"s_add_nc_u64 {spair('btrow')}, {spair('bt')}, s[70:71]")
        R(f"s_add_co_i32 {sp('bthi')}, {sp('bt_stride')}, -1")
        R(f"s_sub_co_i32 s70, {sp('btbytes')}, s70")
        R("s_max_i32 s70, s70, 0")
        if OPT["SPLIT"]:
            R("s_mov_b32 s103, s70")                      # bt row bytes (the split re-bases the row)
        mkdesc(16, f"s{s['btrow']}", f"s{s['btrow'] + 1}", "s70")
        for t in range(NSLOT - 1):
            R(f"s_min_i32 s70, {sp('bthi')}, {t}")
            R("s_lshl_b32 s70, s70, 2")
            R(f"s_buffer_load_b32 s{80 + t}, s[16:19], s70")
    R(f"s_lshl_b32 s70, {sp('seq')}, 2")
    R("s_buffer_load_b32 s72, s[76:79], s70")
    R("s_add_co_i32 s70, s70, 4")
    R("s_buffer_load_b32 s73, s[76:79], s70")
    R("s_wait_kmcnt 0x0")
    if OPT.get("PSTAMP"): stamp(14)
    R("s_wait_xcnt 0x0")
    R(f"s_mov_b32 {sp('cs')}, s72")
    R(f"s_mov_b32 {sp('qlen')}, s73")
    R(f"s_sub_co_i32 {sp('qlen')}, {sp('qlen')}, {sp('cs')}")
    R(f"s_ashr_i32 s70, {sp('cs')}, 5")
    R(f"s_add_co_i32 s70, s70, {sp('seq')}")
    R(f"s_sub_co_i32 {sp('qb')}, {sp('qbg')}, s70")
    R(f"s_lshl_b32 s70, {sp('qb')}, 5")
    R(f"s_cmp_ge_i32 s70, {sp('qlen')}")
    R("s_cbranch_scc1 .Lnext" if OPT["PERS"] else "s_cbranch_scc1 .Lend")
    # seqlen
    if not OPT["PRO2"]:
        R(f"s_lshl_b32 s70, {sp('seq')}, 2")
        R(f"s_lshl_b32 s71, {sp('seq')}, 3")
        R(f"s_cmp_eq_u32 {sp('seq64')}, 0")
        R("s_cselect_b32 s86, s70, s71")
        R(f"s_lshl_b32 s71, {sp('nseq')}, 2")
        R(f"s_lshl_b32 s70, {sp('nseq')}, 3")
        R(f"s_cmp_eq_u32 {sp('seq64')}, 0")
        R("s_cselect_b32 s70, s71, s70")
    if not OPT["PRO2"]:
        mkdesc(76, f"s{s['seql']}", f"s{s['seql'] + 1}", "s70")
        R(f"s_buffer_load_b32 {sp('seqlen')}, s[76:79], s86")
        R("s_wait_kmcnt 0x0")
        R("s_wait_xcnt 0x0")
    R(f"s_sub_co_i32 {sp('ctx')}, {sp('seqlen')}, {sp('qlen')}")
    # tile ranges of the two stock programs
    for h in range(2):
        nt_, sf = sp(f"ntl{h}"), sp(f"safe{h}")
        R(f"s_lshl_b32 s70, {sp('qb')}, 5")
        R(f"s_add_co_i32 s70, s70, {16 * h}")            # q0
        R(f"s_add_co_i32 s71, {sp('ctx')}, s70")          # ctx + q0
        R("s_add_co_i32 s72, s71, 16")
        R(f"s_min_i32 s72, s72, {sp('seqlen')}")
        R("s_max_i32 s72, s72, 1")
        R("s_add_co_i32 s72, s72, 63")
        R(f"s_ashr_i32 {nt_}, s72, 6")
        R("s_add_co_i32 s73, s71, 1")
        R("s_ashr_i32 s73, s73, 6")
        R(f"s_add_co_i32 s74, {nt_}, -1")
        R("s_min_i32 s73, s73, s74")
        R(f"s_max_i32 {sf}, s73, 0")
    if OPT["SPLIT"]:
        split_ranges()
    R(f"s_lshr_b32 {sp('half')}, {sp('w')}, 1")
    R(f"s_cmp_eq_u32 {sp('half')}, 0")
    R(f"s_cselect_b32 {sp('safe_me')}, {sp('safe0')}, {sp('safe1')}")
    R(f"s_max_i32 {sp('nt')}, {sp('ntl0')}, {sp('ntl1')}")
    R(f"s_max_i32 {sp('nt')}, {sp('nt')}, 3")
    R(f"s_cmp_gt_u32 {sp('nt')}, 16384")       # guard
    R("s_cbranch_scc1 .Lend")
    R(f"s_add_co_i32 {sp('jm1')}, {sp('nt')}, -1")
    R(f"s_add_co_i32 {sp('jm2')}, {sp('nt')}, -2")
    R(f"s_cmp_ge_i32 {sp('jm2')}, {sp('safe0')}")
    R(f"s_cselect_b32 {sp('jm2')}, {sp('jm2')}, -1")
    R(f"s_mov_b32 {sp('tdmw')}, 1")
    if OPT["TDM1"]:
        R(f"s_mov_b32 {sp('wq')}, 0")             # TDM1: wave 0 moves whole 16 KB tiles, waves 1-3 issue disabled ops
    else:
        R(f"s_and_b32 {sp('wq')}, {sp('w')}, {1 if WG4 else 3}")
    # pointers: bt row, kc / vc + kvh*16384 + wq*4096
    if not OPT["PRO2"]:
        R(f"s_mul_i32 s70, {sp('seq')}, {sp('bt_stride')}")
        R("s_lshl_b32 s70, s70, 2")
        R("s_mov_b32 s71, 0")
        R(f"s_add_nc_u64 {spair('btrow')}, {spair('bt')}, s[70:71]")
        R(f"s_add_co_i32 {sp('bthi')}, {sp('bt_stride')}, -1")
        R(f"s_sub_co_i32 s70, {sp('btbytes')}, s70")
        R("s_max_i32 s70, s70, 0")
        mkdesc(16, f"s{s['btrow']}", f"s{s['btrow'] + 1}", "s70")
    R("s_mov_b32 s71, 0")
    R(f"s_lshl_b32 s70, {sp('kvh')}, 14")
    R(f"s_lshl_b32 s72, {sp('wq')}, 12")
    R("s_add_co_i32 s70, s70, s72")
    R(f"s_add_nc_u64 {spair('kcb')}, {spair('kc')}, s[70:71]")
    R(f"s_add_nc_u64 {spair('vcb')}, {spair('vc')}, s[70:71]")
    if OPT["FTDM"]:
        # TDM group-0 words 2/3 = address | valid flag (bit 63): keep the flag in the base so one 64-bit add per issue
        R(f"s_bitset1_b32 s{s['kcb'] + 1}, 31")
        R(f"s_bitset1_b32 s{s['vcb'] + 1}, 31")
        R(f"s_lshl_b32 s68, {sp('wq')}, 12")           # ttile slot (unused in fa5) -> per-wave LDS quarter offset
    # TDM group 1 (constant)
    g1 = s["g1"]
    G1 = [0x20000, 0x200000, 0x800000, 0x200000, 128, 32, 0, 0] if OPT["TDM1"] else [0x20000, 0x200000, 0x200000, 0x200000, 32, 32, 0, 0]
    for i, val in enumerate(G1):
        R(f"s_mov_b32 s{g1 + i}, 0x{val:x}")
    if OPT["TDM1"]:
        R(f"s_cmp_eq_u32 {sp('w')}, 0")
        R(f"s_cselect_b32 s{s['g0']}, 1, 0")
    else:
        R(f"s_mov_b32 s{s['g0']}, 1")
    # ovf flags = 0 (wave 0 lanes 0, 1)
    sk = g.newlabel("ovz")
    if WG4:
        R(f"s_branch {sk}")
    R(f"s_cmp_lg_u32 {sp('w')}, 0")
    R(f"s_cbranch_scc1 {sk}")
    R(f"v_cmp_gt_u32 vcc_lo, 2, v{VLANE}")
    R("s_and_saveexec_b32 s73, vcc_lo")
    R(f"v_lshl_add_u32 v{VT}, v{VLANE}, 2, {OVF}")
    R(f"v_mov_b32 v{VT + 1}, 0")
    R(f"ds_store_b32 v{VT}, v{VT + 1}")
    R("s_mov_b32 exec_lo, s73")
    g.label(sk)
    # LDS lane addresses
    R(f"v_lshl_add_u32 v{VT}, v{VHI}, 6, v{VR16}")         # hi*64 + r16
    if OPT.get("PSTAMP"): stamp(12)
    R(f"v_lshlrev_b32 v{LKA}, 4, v{VT}")
    R(f"v_add_nc_u32 v{LKB}, 0x10000, v{LKA}")
    R(f"v_lshl_add_u32 v{VT}, v{VHI}, 7, v{VR16}")         # hi*128 + r16
    R(f"v_lshlrev_b32 v{VT}, 4, v{VT}")
    R(f"v_add_nc_u32 v{LVA}, {VREG}, v{VT}")
    R(f"v_add_nc_u32 v{LVB}, {VREG + 0x10000}, v{VT}")
    if WG4:
        R(f"s_mov_b32 s70, {PEEK}")
    else:
        R(f"s_lshl_b32 s70, {sp('half')}, 14")
        R(f"s_add_co_i32 s70, s70, {PEEK}")
    R(f"v_add_nc_u32 v{VLP}, s70, v{LKA}")
    if OPT["PRO2"]:
        if not OPT["QLATE"]:
            q_loads()
        if OPT.get("PSTAMP"): stamp(13)
    # ---- TDM prologue (waves 0-3): peeks, tiles 0 .. NSLOT-2 (clamped to nt-1) ----
    sk = g.newlabel("notdm")
    R(f"s_cmp_eq_u32 {sp('tdmw')}, 0")
    R(f"s_cbranch_scc1 {sk}")
    if WG4:
        sk2 = g.newlabel("nopk")
        R(f"s_cmp_eq_u32 {sp('safe_me')}, 0")
        R(f"s_cbranch_scc1 {sk2}")
        R(f"s_add_co_i32 s70, {sp('safe_me')}, -1")
        issue_k_only("s70", PEEK)
        g.label(sk2)
    elif OPT["PTW"]:
        assert OPT["PRO2"] and OPT["DEFER"] and not WG4 and not OPT["TDM1"]
        ptw_prologue()
    elif OPT["PEEKB"] and OPT["PRO2"]:
        # tile 0 first, then both peek pages in one scalar round trip, then the peeks, then tiles 1 ..
        R(f"s_min_u32 {sp('page')}, s80, {sp('npm1')}")
        issue_tile(None, 0, page_ready=True)
        for h in range(2):
            R(f"s_add_co_i32 s70, {sp(f'safe{h}')}, -1")
            R("s_max_i32 s70, s70, 0")
            R(f"s_min_i32 s70, s70, {sp('bthi')}")
            R("s_lshl_b32 s70, s70, 2")
            R(f"s_buffer_load_b32 s{91 + h}, s[16:19], s70")
        R("s_wait_kmcnt 0x0")
        for h in range(2):
            sk2 = g.newlabel("nopk")
            R(f"s_cmp_eq_u32 {sp(f'safe{h}')}, 0")
            R(f"s_cbranch_scc1 {sk2}")
            R(f"s_min_u32 {sp('page')}, s{91 + h}, {sp('npm1')}")
            R(f"s_lshr_b32 s77, {sp('page')}, 17")
            R(f"s_lshl_b32 s76, {sp('page')}, 15")
            R(f"s_add_nc_u64 s[76:77], {spair('kcb')}, s[76:77]")
            g0 = s["g0"]
            R(f"s_lshl_b32 s{g0 + 1}, {sp('wq')}, 12")
            R(f"s_add_co_i32 s{g0 + 1}, s{g0 + 1}, {PEEK + h * 16384}")
            R(f"s_mov_b32 s{g0 + 2}, s76")
            R("s_and_b32 s77, s77, 0x1ffffff")
            R(f"s_or_b32 s{g0 + 3}, s77, 0x80000000")
            g.tdm(g0, s["g1"])
            g.label(sk2)
    else:
        for h in range(2):
            sk2 = g.newlabel("nopk")
            R(f"s_cmp_eq_u32 {sp(f'safe{h}')}, 0")
            R(f"s_cbranch_scc1 {sk2}")
            R(f"s_add_co_i32 s70, {sp(f'safe{h}')}, -1")
            issue_k_only("s70", PEEK + h * 16384)
            g.label(sk2)
    if OPT["PRO2"] and not OPT["PTW"]:
        # pages of tiles 0 .. NSLOT-2 were loaded with the first batch (tiles past nt-1 are never read)
        for t in range(1 if OPT["PEEKB"] else 0, 3 if OPT["DEFER"] else NSLOT - 1):
            R(f"s_min_u32 {sp('page')}, s{80 + t}, {sp('npm1')}")
            issue_tile(None, t, page_ready=True)
    else:
        for t in range(NSLOT - 1):
            R(f"s_add_co_i32 s70, {sp('jm1')}, 0")
            R(f"s_min_i32 s70, s70, {t}")
            issue_tile("s70", t)
    g.label(sk)
    stamp()
    if OPT["PRO2"] and OPT["QLATE"]:
        q_loads()                                 # QLATE: Q loads behind the TDM prologue (TDM latency is longer)
    if not OPT["PRO2"]:
        q_loads()
        R("s_wait_loadcnt 0x0")


def q_loads():
    R = g.raw
    R(f"s_lshl_b32 s70, {sp('qb')}, 5")
    R(f"s_lshl_b32 s71, {sp('w')}, 3")
    R(f"s_add_co_i32 {sp('qtok0')}, s70, s71")
    # base = q + (cs*16 + kvh*8)*256
    R(f"s_lshl_b32 s70, {sp('cs')}, 4")
    R(f"s_lshl_b32 s71, {sp('kvh')}, 3")
    R("s_add_co_i32 s70, s70, s71")
    QO = "s87" if OPT["PRO2"] else "s86"
    R(f"s_lshl_b32 {QO}, s70, 8")                     # byte offset of (token cs, head kvh*8)
    mkdesc(76, f"s{s['qp']}", f"s{s['qp'] + 1}", sp('qbytes'))
    for i in range(64):
        R(f"v_mov_b32 v{Q + i - 256}, 0") if False else None
    if OPT["QZS"]:
        # rows past qlen keep Q = 0 (their lanes do not load): zero only when the block is partial
        qz = g.newlabel("qzs")
        R(f"s_add_co_i32 s70, {sp('qtok0')}, 32")
        R(f"s_sub_co_i32 s70, s70, {sp('w')}")          # conservative: qtok0 - 8w + 32 covers the 32-token block
        R(f"s_lshl_b32 s71, {sp('qb')}, 5")
        R("s_add_co_i32 s71, s71, 32")
        R(f"s_cmp_le_i32 s71, {sp('qlen')}")
        g.branch("s_cbranch_scc1", qz)
    g.set_msb(g.need(dict(dst=Q >> 8)))
    for i in range(0, 32 * NRB):
        g.raw(f"v_mov_b32 v{(Q + i) & 255}, 0")
    g.msb0()
    if OPT["QZS"]:
        g.place(qz, flush=True)
    for rb in range(NRB):
        # tl = 2rb + (r16 >> 3); tok = qtok0 + tl
        R(f"v_lshrrev_b32 v{VT}, 3, v{VR16}")
        R(f"v_add_nc_u32 v{VT}, {2 * rb}, v{VT}")
        R(f"v_add_nc_u32 v{VT}, {sp('qtok0')}, v{VT}")             # tok
        R(f"v_cmp_gt_i32 vcc_lo, {sp('qlen')}, v{VT}")
        R(f"v_and_b32 v{VT + 1}, 7, v{VR16}")
        R(f"v_lshl_add_u32 v{VT + 1}, v{VT}, 4, v{VT + 1}")        # tok*16 + (r16&7)
        R(f"v_lshlrev_b32 v{VT + 1}, 8, v{VT + 1}")
        R(f"v_lshl_add_u32 v{VT + 1}, v{VHI}, 4, v{VT + 1}")       # + 16*hi bytes
        AQ = VT + 22 + rb if OPT["PRO2"] else VT + 1
        R(f"v_add_nc_u32 v{AQ}, {QO}, v{VT + 1}")
        R("s_and_saveexec_b32 s73, vcc_lo")
        if OPT["PRO2"] and OPT["EXPERT"]:
            R("s_wait_alu depctr_va_vdst(0)")
            g.in_helper = True
        g.set_msb(g.need(dict(dst=Q >> 8, src0=0)))
        for ks in range(4):
            q0 = (Q + rb * 32 + ks * 8) & 255
            R(f"buffer_load_b128 v[{q0}:{q0 + 3}], v{AQ}, s[76:79], null offen offset:{64 * ks}")
            R(f"buffer_load_b128 v[{q0 + 4}:{q0 + 7}], v{AQ}, s[76:79], null offen offset:{64 * ks + 32}")
        g.in_helper = False
        g.msb0()
        R("s_wait_xcnt 0x0")
        R("s_mov_b32 exec_lo, s73")
    if OPT["PRO2"] and OPT["EXPERT"]:
        R("s_wait_alu depctr_vm_vsrc(0)")


def issue_k_only(tile_sgpr, lds_off):
    """waves 0-3: K tile `tile` (index in sgpr) -> LDS lds_off + wq*4096."""
    R = g.raw
    R(f"s_min_i32 s71, {tile_sgpr}, {sp('bthi')}")
    R("s_lshl_b32 s74, s71, 2")
    R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s74")
    R("s_wait_kmcnt 0x0")
    R(f"s_min_u32 {sp('page')}, {sp('page')}, {sp('npm1')}")
    R(f"s_mov_b32 s77, 0")
    R(f"s_lshl_b64 s[76:77], s[{s['page']}:{s['page'] + 1}], 15") if False else None
    R(f"s_lshr_b32 s77, {sp('page')}, 17")
    R(f"s_lshl_b32 s76, {sp('page')}, 15")
    R(f"s_add_nc_u64 s[76:77], {spair('kcb')}, s[76:77]")
    g0 = s["g0"]
    for qo in QOFFS:
        R(f"s_lshl_b32 s{g0 + 1}, {sp('wq')}, 12")
        R(f"s_add_co_i32 s{g0 + 1}, s{g0 + 1}, {lds_off + qo}")
        R(f"s_add_nc_u64 s[78:79], s[76:77], {qo}") if qo else R("s_mov_b64 s[78:79], s[76:77]")
        R(f"s_mov_b32 s{g0 + 2}, s78")
        R("s_and_b32 s79, s79, 0x1ffffff")
        R(f"s_or_b32 s{g0 + 3}, s79, 0x80000000")
        g.tdm(g0, s["g1"])


def issue_tile(tile_sgpr, slot, page_ready=False):
    """waves 0-3: tile (sgpr) K -> K slot `slot`, V -> V slot `slot` (slot: python int)."""
    R = g.raw
    if not page_ready:
        R(f"s_min_i32 s71, {tile_sgpr}, {sp('bthi')}")
        R("s_lshl_b32 s74, s71, 2")
        R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s74")
        R("s_wait_kmcnt 0x0")
        R(f"s_min_u32 {sp('page')}, {sp('page')}, {sp('npm1')}")
    R(f"s_lshr_b32 s77, {sp('page')}, 17")
    R(f"s_lshl_b32 s76, {sp('page')}, 15")
    g0 = s["g0"]
    if OPT["FTDM"]:
        for base, lb in ((spair('kcb'), KREG + slot * 16384), (spair('vcb'), VREG + slot * 16384)):
            for qo in QOFFS:
                R(f"s_add_nc_u64 s[{g0 + 2}:{g0 + 3}], {base}, s[76:77]")
                if qo:
                    R(f"s_add_nc_u64 s[{g0 + 2}:{g0 + 3}], s[{g0 + 2}:{g0 + 3}], {qo}")
                R(f"s_add_co_i32 s{g0 + 1}, s68, {lb + qo}")
                g.tdm(g0, s["g1"])
        return
    for base, lb in ((spair('kcb'), KREG + slot * 16384), (spair('vcb'), VREG + slot * 16384)):
        for qo in QOFFS:
            R(f"s_add_nc_u64 s[78:79], {base}, s[76:77]")
            if qo:
                R(f"s_add_nc_u64 s[78:79], s[78:79], {qo}")
            R(f"s_lshl_b32 s{g0 + 1}, {sp('wq')}, 12")
            R(f"s_add_co_i32 s{g0 + 1}, s{g0 + 1}, {lb + qo}")
            R(f"s_mov_b32 s{g0 + 2}, s78")
            R("s_and_b32 s79, s79, 0x1ffffff")
            R(f"s_or_b32 s{g0 + 3}, s79, 0x80000000")
            g.tdm(g0, s["g1"])


# ---------------- data-path helpers ----------------
def kaddr(slot):
    """(base vgpr, imm base) for K slot."""
    return (LKA, slot * 16384) if slot < 4 else (LKB, (slot - 4) * 16384)


def vaddr(slot):
    return (LVA, slot * 16384) if slot < 4 else (LVB, (slot - 4) * 16384)


PRB_DS = [False]


def ld_khalf(buf, base, imm, h):
    if PRB_DS[0]:
        return
    for cbl in range(2):
        for ks in range(4):
            off = imm + (ks * 4 * 64 + (2 * h + cbl) * 16) * 16
            r = buf + (cbl * 4 + ks) * 8
            g.ds_load(r, base, off)
            g.ds_load(r + 4, base, off + 2 * 64 * 16)


def ld_vhalf(buf, base, imm, h):
    if PRB_DS[0]:
        return
    for dbl in range(4):
        for ks in range(2):
            off = imm + (ks * 4 * 128 + (4 * h + dbl) * 16) * 16
            r = buf + (dbl * 2 + ks) * 8
            g.ds_load(r, base, off)
            g.ds_load(r + 4, base, off + 2 * 128 * 16)


def ds_k_list(base, imm):
    L = []
    for h in range(2):
        buf = KB + 64 * h
        for cbl in range(2):
            for ks in range(4):
                off = imm + (ks * 4 * 64 + (2 * h + cbl) * 16) * 16
                r = buf + (cbl * 4 + ks) * 8
                L.append(lambda r=r, off=off: g.ds_load(r, base, off))
                L.append(lambda r=r, off=off: g.ds_load(r + 4, base, off + 2 * 64 * 16))
    return L


def ds_v_list(base, imm):
    L = []
    for h in range(2):
        buf = VB + 64 * h
        for dbl in range(4):
            for ks in range(2):
                off = imm + (ks * 4 * 128 + (4 * h + dbl) * 16) * 16
                r = buf + (dbl * 2 + ks) * 8
                L.append(lambda r=r, off=off: g.ds_load(r, base, off))
                L.append(lambda r=r, off=off: g.ds_load(r + 4, base, off + 2 * 128 * 16))
    return L


def qk_list(buf, h, seeded):
    """WMMA list for QK of col blocks 2h, 2h+1 (both rb), chains over ks from seed (or 0)."""
    L = []
    for cbl in range(2):
        for rb in range(NRB):
            Sd = SR(rb) + (2 * h + cbl) * 8
            for ks in range(4):
                C = (SEED + rb * 8 if seeded else None) if ks == 0 else Sd
                L.append((Sd, buf + (cbl * 4 + ks) * 8, Q + rb * 32 + ks * 8, C))
    return L


def pv_list(buf, h, pb):
    L = []
    for dbl in range(4):
        for rb in range(NRB):
            Ad = ACC + rb * 64 + (4 * h + dbl) * 8
            for ks in range(2):
                L.append((Ad, buf + (dbl * 2 + ks) * 8, PR(pb, rb) + ks * 8, Ad))
    return L


def emit_wmmas_with(wl, vq, per=None):
    """issue WMMAs in order, interleaving VALU closures from queue vq (list of callables), `per` per WMMA."""
    n = len(wl)
    vq = list(vq)
    if per is None:
        per = (len(vq) + n - 1) // n if n else len(vq)
    for i, w in enumerate(wl):
        g.wmma(*w)
        for _ in range(per):
            if vq:
                vq.pop(0)()
    while vq:
        vq.pop(0)()


def exp_ops(rb, cbs):
    ops = []
    for cb in cbs:
        for v in range(8):
            r = SR(rb) + cb * 8 + v
            ops.append(lambda r=r: g.exp(r, r))
    return ops


def rowsum_ops(rb, Lreg, Lmode):
    """tree over x[k] = S0 + rb*32 + k (k < 32) into T0..; then L update.
    Lmode: 'add' (L = L + s), 'init' (L = 0 + s), 'fma' (L = fma(L, alpha(VT+?), s)) handled by caller."""
    x = SR(rb)
    T = T0
    ops = []
    for i in range(8):
        ops.append(lambda i=i: g.pk_add(T + 2 * i, x + 4 * i, x + 4 * i + 2))
    for i in range(4):
        ops.append(lambda i=i: g.pk_add(T + 2 * i, T + 4 * i, T + 4 * i + 2))
    ops.append(lambda: g.pk_add(T + 0, T + 0, T + 2))
    ops.append(lambda: g.pk_add(T + 2, T + 4, T + 6))
    ops.append(lambda: g.pk_add(T + 0, T + 0, T + 2))
    ops.append(lambda: g.add(T + 0, T + 0, T + 1))
    ops.append(lambda: g.permx16(T + 1, T + 0, "s88"))
    ops.append(lambda: g.add(T + 0, T + 0, T + 1))
    if Lmode == "add":
        ops.append(lambda: g.add(Lreg, Lreg, T + 0))
    elif Lmode == "init":
        ops.append(lambda: g.add(Lreg, 0, T + 0) if False else g.v2("v_add_f32", Lreg, "0", T + 0))
    return ops


def cvt_ops(rb, pb):
    ops = []
    x = SR(rb)
    for ks in range(2):
        pr = PR(pb, rb) + ks * 8
        for i in range(4):
            ops.append(lambda pr=pr, i=i, ks=ks: g.cvt(pr + i, x + (2 * ks) * 8 + 2 * i, x + (2 * ks) * 8 + 2 * i + 1))
        for i in range(4):
            ops.append(lambda pr=pr, i=i, ks=ks: g.cvt(pr + 4 + i, x + (2 * ks + 1) * 8 + 2 * i, x + (2 * ks + 1) * 8 + 2 * i + 1))
    return ops


VCCR = 4000      # pseudo register id for vcc (dependency tracking of recorded mask ops)


def mask_lims(masked):
    """MASKS=1: lim[rb] (VT+2+rb) for tile j = t+1: lim = qabs0 + 2rb - 8hi - 64j; 'cond' with jm2 < 0 -> no mask
    (lim huge). Emitted directly (SALU + 4-6 VALU)."""
    R = g.raw
    R(f"s_add_co_i32 s89, {sp('t')}, 1")
    R("s_lshl_b32 s70, s89, 6")
    R(f"s_add_co_i32 s71, {sp('ctx')}, {sp('qtok0')}")
    R("s_sub_co_i32 s71, s71, s70")
    if masked == "cond":
        R(f"s_cmp_lt_i32 {sp('jm2')}, 0")
        R("s_cselect_b32 s71, 0x3fffffff, s71")
    g.msb0()
    R(f"v_lshrrev_b32 v{VT + 6}, 3, v{VR16}")
    R(f"v_add_nc_u32 v{VT + 6}, s71, v{VT + 6}")
    R(f"v_lshl_add_u32 v{VT + 7}, v{VHI}, 3, 0")
    R(f"v_sub_nc_u32 v{VT + 6}, v{VT + 6}, v{VT + 7}")
    for rb in range(NRB):
        R(f"v_add_nc_u32 v{VT + 2 + rb}, {2 * rb}, v{VT + 6}")
    g.hist.append(dict(kind="valu", reads=set(), writes=set(range(VT + 2, VT + 8))))
    if OPT["EXPERT"]:
        g.vhist.append((set(), set(range(VT + 2, VT + 8))))


def mask_ops_rec(rb):
    """recordable mask ops of row block rb: S = (col <= lim) ? S : -inf (v_cmp + v_cndmask per element)."""
    ops = []
    lim = VT + 2 + rb
    if OPT["MSG"]:
        # compare results in a rotation of MSG SGPRs (s93..): the cndmask reads a mask written several ops earlier,
        # instead of a vcc written by the op right before it (that round trip stalls ~20 clk per element)
        for cb in range(4):
            for v in range(8):
                r = SR(rb) + cb * 8 + v
                c = cb * 16 + v
                k = (rb * 32 + cb * 8 + v) % OPT["MSG"]
                sg = 93 + k
                ops.append(lambda c=c, sg=sg: g.valu(lambda c=c, sg=sg: f"v_cmp_ge_i32_e64 s{sg}, v{lim}, {c}", dict(src0=lim >> 8),
                                                     {lim}, {4100 + sg}))
                ops.append(lambda r=r, sg=sg: g.valu(lambda r=r, sg=sg: f"v_cndmask_b32_e64 v{r & 255}, 0xff800000, v{r & 255}, s{sg}",
                                                     dict(dst=r >> 8, src1=r >> 8), {r, 4100 + sg}, {r}))
        return ops
    for cb in range(4):
        for v in range(8):
            r = SR(rb) + cb * 8 + v
            c = cb * 16 + v
            ops.append(lambda c=c: g.valu(lambda c=c: f"v_cmp_ge_i32 vcc_lo, v{lim}, {c}", dict(src0=lim >> 8), {lim}, {VCCR}))
            ops.append(lambda r=r: g.valu(lambda r=r: f"v_cndmask_b32 v{r & 255}, 0xff800000, v{r & 255}, vcc_lo",
                                          dict(dst=r >> 8, src1=r >> 8), {r, VCCR}, {r}))
    return ops


def mask_ops(rb, j_sgpr, cbs):
    """S[rb][cb][v] = (cb*16 + v <= lim) ? S : -inf,  lim = qabs0 + 2rb - 8hi - 64j (VT+2+rb)."""
    ops = []
    lim = VT + 2 + rb

    def mk_lim():
        # qabs0 = ctx + qtok0 + (r16 >> 3); lim = qabs0 + 2rb - 8*hi - 64*j
        g.raw(f"s_lshl_b32 s70, {j_sgpr}, 6")
        g.raw(f"s_add_co_i32 s71, {sp('ctx')}, {sp('qtok0')}")
        g.raw(f"s_sub_co_i32 s71, s71, s70")
        g.raw(f"s_add_co_i32 s71, s71, {2 * rb}")
        g.msb0()
        g.raw(f"v_lshrrev_b32 v{lim}, 3, v{VR16}")
        g.raw(f"v_add_nc_u32 v{lim}, s71, v{lim}")
        g.raw(f"v_lshl_add_u32 v{VT + 6}, v{VHI}, 3, 0")
        g.raw(f"v_sub_nc_u32 v{lim}, v{lim}, v{VT + 6}")
        g.hist.append(dict(kind="valu", reads=set(), writes={lim, VT + 6}))
    ops.append(mk_lim)
    for cb in cbs:
        for v in range(8):
            r = SR(rb) + cb * 8 + v

            def one(r=r, c=cb * 16 + v):
                g.msb0()
                g.raw(f"v_cmp_ge_i32 vcc_lo, v{lim}, {c}")
                g.hist.append(dict(kind="valu", reads={lim}, writes=set()))
                g.valu(lambda: f"v_cndmask_b32 v{r & 255}, 0xff800000, v{r & 255}, vcc_lo", dict(dst=r >> 8, src0=r >> 8),
                       {r}, {r})
            ops.append(one)
    return ops


def rowmax_into(dst, rb):
    x = SR(rb)
    g.max3(dst, x + 0, x + 1, x + 2)
    k = 3
    while k < 32:
        if k + 1 < 32:
            g.max3(dst, dst, x + k, x + k + 1)
            k += 2
        else:
            g.vmax(dst, dst, x + k)
            k += 1
    g.permx16(VT + 8, dst, "s88")
    g.vmax(dst, dst, VT + 8)


def bcast_seed(rb, src):
    for v in range(8):
        g.mov(SEED + rb * 8 + v, src)


# ============================ main ============================
def rowsum_ip_ops(rb, Lreg):
    """in-place tree over x[k] = S0 + rb*32 + k (destroys S[rb]; P must be packed first); L = L + s."""
    x = SR(rb)
    ops = []
    for i in range(8):
        ops.append(lambda i=i: g.pk_add(x + 4 * i, x + 4 * i, x + 4 * i + 2))
    for i in range(4):
        ops.append(lambda i=i: g.pk_add(x + 8 * i, x + 8 * i, x + 8 * i + 4))
    ops.append(lambda: g.pk_add(x + 0, x + 0, x + 8))
    ops.append(lambda: g.pk_add(x + 16, x + 16, x + 24))
    ops.append(lambda: g.pk_add(x + 0, x + 0, x + 16))
    ops.append(lambda: g.add(T0, x + 0, x + 1))
    ops.append(lambda: g.permx16(T0 + 1, T0, "s88"))
    ops.append(lambda: g.add(T0, T0, T0 + 1))
    ops.append(lambda: g.add(Lreg, Lreg, T0))
    return ops


RT0 = 224     # split row sum: level-2 partials of tile t rows 1-3, 8 regs each (224-247)


def rs_part1(r):
    """row sum of row block r, levels 1-2 (reads S[r]; level 1 into T0..T0+15, level 2 into RT0 + 8(r-1))."""
    x = SR(r)
    T = T0
    RT = RT0 + 8 * (r - 1)
    ops = []
    for i in range(8):
        ops.append(lambda i=i: g.pk_add(T + 2 * i, x + 4 * i, x + 4 * i + 2))
    for i in range(4):
        ops.append(lambda i=i: g.pk_add(RT + 2 * i, T + 4 * i, T + 4 * i + 2))
    return ops


def rs_part2(r, Lreg):
    """rest of the tree on RT (y0+y1, y2+y3, sum, x+y, + permlanex16 partner), then L = L + s."""
    RT = RT0 + 8 * (r - 1)
    return [lambda: g.pk_add(RT + 0, RT + 0, RT + 2),
            lambda: g.pk_add(RT + 2, RT + 4, RT + 6),
            lambda: g.pk_add(RT + 0, RT + 0, RT + 2),
            lambda: g.add(RT + 4, RT + 0, RT + 1),
            lambda: g.permx16(RT + 5, RT + 4, "s88"),
            lambda: g.add(RT + 4, RT + 4, RT + 5),
            lambda: g.add(Lreg, Lreg, RT + 4)]


def qk_list_rbfirst(buf, h, seeded):
    """QK of col blocks 2h, 2h+1: chains ordered (cbl0, rb0), (cbl1, rb0), (cbl0, rb1), (cbl1, rb1)."""
    L = []
    for rb in range(NRB):
        for cbl in range(2):
            Sd = SR(rb) + (2 * h + cbl) * 8
            for ks in range(4):
                C = (SEED + rb * 8 if seeded else None) if ks == 0 else Sd
                L.append((Sd, buf + (cbl * 4 + ks) * 8, Q + rb * 32 + ks * 8, C))
    return L


LAT = dict(valu=OPT.get("LV", 5), trans=OPT.get("LT", 9), perm=OPT.get("LP", 9))
SLOTS = (2, 3, 6, 7)


def record(closures):
    """turn emitter closures into Op records (closures that emit raw text, e.g. mask helpers, are not allowed)."""
    g.rec = []
    for c in closures:
        c()
    ops, g.rec = g.rec, None
    for o in ops:
        if o["kind"] == "valu" and "permlane" in o["text_fn"]():
            o["kind2"] = "perm"
    return ops


def capture(fn):
    """run fn with g.out redirected; return the emitted lines (SALU only expected)."""
    saved = g.out
    g.out = []
    fn()
    lines, g.out = g.out, saved
    return lines


def emit_sched(wl, closures, deadline=None, hook=None, max_per=4, ds=None, ds_every=2, ds_burst_at=None, salu=None, salu_per=2,
               ds_start=None, pre_w=None):
    """latency-aware list scheduling of VALU ops into the WMMA windows (model: one WMMA per 8 cycles, VALU slots
    at +2, +3, +6, +7; no TRANS right after TRANS; RAW latency LAT[kind]); program order is kept for any pair of ops
    with a register dependency (RAW / WAR / WAW)."""
    ops = record(closures)
    n = len(ops)
    deadline = len(wl) if deadline is None else deadline
    preds = [[] for _ in range(n)]
    for j in range(n):
        for i in range(j):
            a, b = ops[i], ops[j]
            if (a["writes"] & (b["reads"] | b["writes"])) or (a["reads"] & b["writes"]):
                preds[j].append(i)
    done_t = [None] * n       # issue time
    sched = [[] for _ in range(len(wl) + 1)]
    pre = [[] for _ in range(len(wl) + 1)]
    remaining = list(range(n))
    last_trans = -10
    mode = None
    POS = dict(src0=0, src1=2, src2=4, dst=6)

    def mode_after(cur, fields):
        m = cur
        for f_, b_ in fields.items():
            m = (m & ~(3 << POS[f_])) | (b_ << POS[f_])
        return m

    def wmode(w):
        D, A, B, C = w
        f = dict(dst=D >> 8, src0=A >> 8, src1=B >> 8)
        if C is not None:
            f["src2"] = C >> 8
        return f
    cur = 0
    last_type = [None]
    for k in range(len(wl)):
        cur = mode_after(cur, wmode(wl[k]))
        if k == deadline and remaining:
            pre[k].extend(remaining)     # flush before WMMA k (program order)
            for idx in remaining:
                done_t[idx] = 8 * k
            remaining = []
        base = 8 * k
        cnt = 0
        mpk = max_per
        if ds_start is not None and ds:
            j = k - ds_start
            if j >= 0 and j % ds_every == 0 and j // ds_every < len(ds):
                mpk = min(mpk, OPT["MAXOPS"] - 1)
            else:
                mpk = min(mpk, OPT["MAXOPS"])
        if OPT["EVEN"]:
            left_w = len(wl) - k
            mpk = min(max_per, max(1, -(-len(remaining) // max(left_w, 1))))
        for sl in SLOTS:
            t = base + sl
            if cnt >= mpk:
                break
            pick = None
            alt = None
            cands = []
            for idx in remaining[:16]:
                o = ops[idx]
                ok = True
                rdy = 0
                for pidx in preds[idx]:
                    if done_t[pidx] is None:
                        ok = False
                        break
                    po = ops[pidx]
                    if po["writes"] & o["reads"]:
                        lat = LAT[po.get("kind2", po["kind"])]
                        rdy = max(rdy, done_t[pidx] + lat)
                if not ok or rdy > t:
                    continue
                if o["kind"] == "trans" and t - last_trans <= 1:
                    continue
                if OPT["MIXR"] == 2:
                    ne = sum(1 for j in sched[k] if ops[j]["kind"] == "trans")
                    no = len(sched[k]) - ne
                    if o["kind"] == "trans":
                        if not ((ne < 2 and no == 0) or (ne == 0 and no <= 1)):
                            continue
                    elif not ((ne == 0 and no < 4) or (ne == 1 and no == 0)):
                        continue
                cands.append(idx)
            sk = OPT["SCHK"]
            if cands:
                def score(idx):
                    o = ops[idx]
                    ty = o["text_fn"]().split()[0]
                    same_mode = mode_after(cur, o["fields"]) == cur
                    diff_type = ty != last_type[0]
                    if sk == 0:
                        return (0 if same_mode else 1, cands.index(idx))
                    if sk == 1:
                        return (0 if diff_type else 1, 0 if same_mode else 1, cands.index(idx))
                    if sk == 2:
                        return (0 if diff_type else 1, cands.index(idx))
                    return (cands.index(idx),)
                pick = min(cands, key=score)
            if pick is None:
                continue
            o = ops[pick]
            last_type[0] = o["text_fn"]().split()[0]
            cur = mode_after(cur, o["fields"])
            done_t[pick] = t
            if o["kind"] == "trans":
                last_trans = t
            remaining.remove(pick)
            sched[k].append(pick)
            cnt += 1
    sched[len(wl)].extend(remaining)
    # emit
    for k, w in enumerate(wl):
        if hook is not None and hook[0] == k:
            hook[1]()
        for idx in pre[k]:
            o = ops[idx]
            g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
        if pre_w and k in pre_w:
            for ln in pre_w[k]:
                g.raw(ln)
        g.wmma(*w)
        if OPT["DSFIRST"] and ds and ds_start is not None:
            j = k - ds_start
            if j >= 0 and j % ds_every == 0 and ds:
                ds.pop(0)()
        for idx in sched[k]:
            o = ops[idx]
            g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
        if salu:
            for _ in range(salu_per):
                if salu:
                    g.out.append(salu.pop(0))
        if OPT["DSFIRST"] and ds_start is not None:
            pass
        elif ds and ds_start is not None:
            j = k - ds_start
            if j >= 0 and j % ds_every == 0 and ds:
                ds.pop(0)()
        elif ds and ds_burst_at is not None:
            if k == ds_burst_at - 1:
                while ds:
                    ds.pop(0)()
        elif ds and k % ds_every == ds_every - 1:
            ds.pop(0)()
    for idx in sched[len(wl)]:
        o = ops[idx]
        g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
    while ds:
        ds.pop(0)()
    while salu:
        g.out.append(salu.pop(0))


def op_cost(o):
    ty = o["text_fn"]().split()[0]
    if ty.startswith("v_exp"):
        return OPT["CEXP"]
    if ty.startswith("v_permlane"):
        return 2.0
    if ty.startswith("v_pk_add"):
        return 1.2
    return 1.0


def emit_sched2(wl, groups, ds=None, ds_burst_at=None):
    """resource-aware list scheduling. groups: list of (closures, release_w, deadline_w); an op may issue in the
    window after WMMA k when release_w <= k < deadline_w (deadline None = end; ops not placed by then are emitted
    after the last WMMA). Per window: VALU cost budget BUD (exp CEXP, perm 2, pk_add 1.2, other 1), RAW latency,
    no back-to-back TRANS, program order kept for dependent ops. Ops past their deadline are forced in."""
    ops, rel, dl = [], [], []
    for cl, r, d in groups:
        rec = record(cl)
        ops += rec
        rel += [r] * len(rec)
        dl += [(len(wl) if d is None else d)] * len(rec)
    n = len(ops)
    preds = [[] for _ in range(n)]
    for j in range(n):
        for i in range(j):
            a, b = ops[i], ops[j]
            if (a["writes"] & (b["reads"] | b["writes"])) or (a["reads"] & b["writes"]):
                preds[j].append(i)
    done_t = [None] * n
    sched = [[] for _ in range(len(wl) + 1)]
    remaining = list(range(n))
    last_trans = -10
    B = OPT["BUD"]
    for k in range(len(wl)):
        base = 8 * k
        spent = 0.0
        t = base + 2
        while True:
            # forced: ops whose deadline is k+1 (must issue in this window, before WMMA k+1)
            cands = []
            for idx in remaining:
                if rel[idx] > k:
                    continue
                o = ops[idx]
                ok = True
                rdy = 0
                for pidx in preds[idx]:
                    if done_t[pidx] is None:
                        ok = False
                        break
                    po = ops[pidx]
                    if po["writes"] & o["reads"]:
                        rdy = max(rdy, done_t[pidx] + LAT[po.get("kind2", po["kind"])])
                if not ok:
                    continue
                forced = dl[idx] <= k + 1
                if not forced and rdy > base + 7:
                    continue
                cands.append((0 if forced else 1, dl[idx], idx))
            if not cands:
                break
            cands.sort()
            pick = None
            for f, d_, idx in cands:
                c = op_cost(ops[idx])
                if OPT["MIXR"] and f != 0:
                    isx = ops[idx]["kind"] == "trans"
                    ne = sum(1 for j in sched[k] if ops[j]["kind"] == "trans")
                    nt = len(sched[k])
                    if isx and not (nt == 0 or (ne == 1 and nt == 1) or (ne == 0 and nt == 1)):
                        continue
                    if not isx and not ((ne == 0 and nt < 4) or (ne == 1 and nt == 1)):
                        continue
                    pick = idx
                    break
                if f == 0 or spent + c <= B:
                    pick = idx
                    break
            if pick is None:
                break
            spent += op_cost(ops[pick])
            done_t[pick] = base + 2 + int(spent)
            remaining.remove(pick)
            sched[k].append(pick)
    sched[len(wl)].extend(remaining)
    for k, w in enumerate(wl):
        g.wmma(*w)
        for idx in sched[k]:
            o = ops[idx]
            g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
        if ds and ds_burst_at is not None and k == ds_burst_at - 1:
            while ds:
                ds.pop(0)()
    for idx in sched[len(wl)]:
        o = ops[idx]
        g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
    while ds:
        ds.pop(0)()


def emit_sched3(wl, groups, ds=None, ds_start=0, ds_every=1, salu=None, salu_per=1, maxo=None, maxe=None, adapt=False,
                adapt_slack=2):
    """window-typed list scheduling. groups: (closures, release_w, deadline_w or None). A window after WMMA k holds
    either up to 4 non-exp VALU ops, or up to S3E exps (TRANS), or 1 exp + 1 other (measured free patterns); a DS load
    (if planned) is emitted first. Deadline ops are kept on time (the window turns to 'others' when the remaining
    deadline work needs every window left); otherwise exps are preferred when available."""
    ops, rel, dl = [], [], []
    for cl, r, d in groups:
        rec = record(cl)
        ops += rec
        rel += [r] * len(rec)
        dl += [(len(wl) if d is None else d)] * len(rec)
    MAXO = maxo or OPT["S3MAX"]
    BUDG = OPT["S3BUD"] / 10.0 if OPT["S3BUD"] else 99.0
    MAXE = maxe or OPT["S3E"]
    n = len(ops)
    preds = [[] for _ in range(n)]
    for j in range(n):
        for i in range(j):
            a, b = ops[i], ops[j]
            if (a["writes"] & (b["reads"] | b["writes"])) or (a["reads"] & b["writes"]):
                preds[j].append(i)
    isx = [o["kind"] == "trans" for o in ops]

    def _w(o):
        try:
            t = o["text_fn"]()
        except Exception:
            return 1.0
        if t.startswith("v_cvt"):
            return OPT["S3CW"] / 10.0
        if t.startswith("v_pk_"):
            return OPT["S3KW"] / 10.0
        if t.startswith("v_permlane"):
            return OPT["S3PW"] / 10.0
        return 1.0
    opw = [_w(o) for o in ops]
    done_t = [None] * n
    sched = [[] for _ in range(len(wl) + 1)]
    remaining = list(range(n))
    for k in range(len(wl)):
        base = 8 * k

        def ready(idx, t):
            if rel[idx] > k:
                return False
            for pidx in preds[idx]:
                if done_t[pidx] is None:
                    return False
                po = ops[pidx]
                if (po["writes"] & ops[idx]["reads"]) and done_t[pidx] + LAT[po.get("kind2", po["kind"])] > t:
                    return False
            return True
        # deadline pressure: non-exp ops with deadlines vs windows left
        press = False
        for d in sorted(set(dl[i] for i in remaining if not isx[i] and dl[i] < len(wl))):
            need = sum(opw[i] for i in remaining if not isx[i] and dl[i] <= d)
            cap = min(MAXO, BUDG)
            if need > 0 and math.ceil(need / cap - 1e-9) >= d - k:
                press = True
                break
        forced = [i for i in remaining if dl[i] <= k + 1]
        placed = []
        t = base + 2
        if forced:
            placed = forced
        else:
            exps = [i for i in remaining if isx[i] and ready(i, t)]
            if not press and exps:
                me = MAXE
                if adapt:
                    # exps per window: just enough to finish them by the last WMMA (the rest of the window: 1 other)
                    rem_x = sum(1 for i in remaining if isx[i])
                    me = max(1, min(MAXE, math.ceil(rem_x / max(1, len(wl) - k - adapt_slack))))
                placed = exps[:me]
                if len(placed) == 1:
                    oth = [i for i in remaining if not isx[i] and ready(i, t + 3)
                           and not (OPT["S3NXP"] and ops[i].get("kind2") == "perm")]
                    placed += oth[:1]
            else:
                cand = sorted([i for i in remaining if not isx[i]], key=lambda i: (dl[i], i))
                used = 0.0
                for i in cand:
                    if len(placed) >= MAXO:
                        break
                    wgt = opw[i]
                    if used + wgt > BUDG + 1e-9:
                        continue
                    if OPT["S3P1"] and placed and (ops[i].get("kind2") == "perm" or any(ops[x].get("kind2") == "perm" for x in placed)):
                        continue
                    used += wgt
                    # readiness including ops placed earlier in this window
                    tt = t + len(placed)
                    for x in placed:
                        done_t[x] = done_t[x] if done_t[x] is not None else t
                    if ready(i, tt):
                        placed.append(i)
                        done_t[i] = tt
        for j, i in enumerate(placed):
            if done_t[i] is None:
                done_t[i] = t + j
            remaining.remove(i)
        sched[k] = placed
    sched[len(wl)] = list(remaining)
    for k, w in enumerate(wl):
        g.wmma(*w)
        if ds:
            j = k - ds_start
            if j >= 0 and j % ds_every == 0:
                ds.pop(0)()
        for idx in sched[k]:
            o = ops[idx]
            g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
        if salu:
            for _ in range(salu_per):
                if salu:
                    g.out.append(salu.pop(0))
    for idx in sched[len(wl)]:
        o = ops[idx]
        g.valu(o["text_fn"], o["fields"], o["reads"], o["writes"], o["kind"])
    while ds:
        ds.pop(0)()
    while salu:
        g.out.append(salu.pop(0))


def emit_chunked(wl, vq, nw_span=None, every=2, hook=None):
    """issue WMMAs; after every `every` WMMAs emit an equal share of the VALU queue, all of it within the first
    nw_span WMMAs (default all). hook = (k, fn): call fn() before WMMA k."""
    vq = list(vq)
    n = len(wl) if nw_span is None else nw_span
    groups = max(1, n // every)
    per = (len(vq) + groups - 1) // groups if vq else 0
    for i, w in enumerate(wl):
        if hook is not None and hook[0] == i:
            hook[1]()
        g.wmma(*w)
        if (i + 1) % every == 0 and i < n:
            for _ in range(per):
                if vq:
                    vq.pop(0)()
    while vq:
        vq.pop(0)()


def ld_k(base, imm):
    ld_khalf(KB, base, imm, 0)
    ld_khalf(KB + 64, base, imm, 1)


def ld_v(base, imm):
    ld_vhalf(VB, base, imm, 0)
    ld_vhalf(VB + 64, base, imm, 1)


def qk_rb(rb, seeded):
    L = []
    for cb in range(4):
        Sd = SR(rb) + cb * 8
        for ks in range(4):
            C = (SEED + rb * 8 if seeded else None) if ks == 0 else Sd
            L.append((Sd, KB + (cb * 4 + ks) * 8, Q + rb * 32 + ks * 8, C))
    return L


def pv_rb(rb, pb):
    L = []
    for db in range(8):
        Ad = ACC + rb * 64 + db * 8
        for ks in range(2):
            L.append((Ad, VB + (db * 2 + ks) * 8, PR(pb, rb) + ks * 8, Ad))
    return L


def qk_all(seeded):
    return sum([qk_rb(rb, seeded) for rb in range(NRB)], [])


def pv_all(pb):
    return sum([pv_rb(rb, pb) for rb in range(NRB)], [])


def rowmax_ops_rec(dst, X, tmp):
    """recordable row max over 32 regs at X (row block layout) into dst (max3 chain + permlanex16 partner)."""
    ops = [lambda: g.max3(dst, X + 0, X + 1, X + 2)]
    k = 3
    while k < 32:
        if k + 1 < 32:
            ops.append(lambda k=k: g.max3(dst, dst, X + k, X + k + 1))
            k += 2
        else:
            ops.append(lambda k=k: g.vmax(dst, dst, X + k))
            k += 1
    ops.append(lambda: g.permx16(tmp, dst, "s88"))
    ops.append(lambda: g.vmax(dst, dst, tmp))
    return ops


IN_RP = [False]


def interleave(lists):
    if OPT.get("RPSAFE") and IN_RP[0]:
        res = []
        for op in interleave_raw(lists):
            res.append(op)
            res.append(lambda: (g.raw("s_wait_alu depctr_va_vdst(0)"), g.raw("s_nop 3")))
        return res
    return interleave_raw(lists)


def interleave_raw(lists):
    out = []
    lists = [list(l) for l in lists]
    while any(lists):
        for l in lists:
            if l:
                out.append(l.pop(0))
    return out


def qk_rb_to(rb, Kb, Db):
    """QK of row block rb from 0 with K tile at Kb, outputs at Db (+cb*8)."""
    L = []
    for cb in range(4):
        Sd = Db + cb * 8
        for ks in range(4):
            L.append((Sd, Kb + (cb * 4 + ks) * 8, Q + rb * 32 + ks * 8, None if ks == 0 else Sd))
    return L


def kernel():
    prologue()
    R = g.raw
    stamp()
    R("s_mov_b32 s88, 0x76543210")
    NT_ = NSLOT - 1
    if OPT["PRO2"]:
        g.wait_tensor(0 if OPT["PTW"] else (3 if OPT["DEFER"] else NT_) * OPT_T)   # peeks landed (all tile ops issued after them)
        R("s_wait_loadcnt 0x0")                      # Q
    else:
        sk = g.newlabel("pw")
        R(f"s_cmp_eq_u32 {sp('tdmw')}, 0")
        R(f"s_cbranch_scc1 {sk}")
        g.wait_tensor(OPT_T * (NSLOT - 4) if WG4 else 6)
        g.label(sk)
    if OPT["PRO3"] and OPT["PRO2"]:
        g.wait_tensor((2 if OPT["DEFER"] else NT_ - 1) * OPT_T)   # peek + tile 0 landed
    R("s_wait_dscnt 0x0")
    R("s_barrier_signal -1")
    R("s_barrier_wait -1")
    stamp()
    if OPT["PRO3"] and OPT["PRO2"]:
        kernel_pro3()
        return
    # peek
    g.msb0()
    for rb in range(NRB):
        R(f"v_mov_b32 v{MPK + rb}, 0xff800000")
    sk = g.newlabel("nopeek")
    R(f"s_cmp_eq_u32 {sp('safe_me')}, 0")
    g.branch("s_cbranch_scc1", sk)
    ld_k(VLP, 0)
    g.raw("s_wait_dscnt 0x0")
    emit_wmmas_with(qk_all(False), [])
    for rb in range(NRB):
        rowmax_into(MPK + rb, rb)
    g.place(sk, flush=True)
    stamp()
    # tile 0
    if OPT["PRO2"]:
        g.wait_tensor((2 if OPT["DEFER"] else NT_ - 1) * OPT_T)
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
    stamp()
    ld_k(LKA, 0)
    g.raw("s_wait_dscnt 0x0")
    emit_wmmas_with(qk_all(False), [])
    sk = g.newlabel("nom0")
    R(f"s_cmp_lg_u32 {sp('safe0')}, 0")
    g.branch("s_cbranch_scc1", sk)
    R("s_mov_b32 s89, 0")
    for rb in range(NRB):
        for op in mask_ops(rb, "s89", range(4)):
            op()
    g.place(sk, flush=True)
    g.msb0()
    for rb in range(NRB):
        g.raw(f"v_mov_b32 v{LR + rb}, 0")
    for rb in range(NRB):
        m = VT + 10 + rb
        rowmax_into(m, rb)
        g.vmax(m, m, MPK + rb)
        g.v2("v_sub_f32", VT + 16, "0", m)
        bcast_seed(rb, VT + 16)
        for cb in range(4):
            for v in range(8):
                r = SR(rb) + cb * 8 + v
                g.sub(r, r, m)
        for op in exp_ops(rb, range(4)):
            op()
    kernel_rest()


def kernel_pro3():
    """peek QK into the (still unused) accumulators, tile-0 QK from the V buffer with the peek row max scheduled into
    its WMMAs, branch-free peek select, tile-0 softmax with the four row blocks interleaved."""
    R = g.raw
    stamp()
    ld_khalf(KB, VLP, 0, 0)
    ld_khalf(KB + 64, VLP, 0, 1)
    ld_khalf(VB, LKA, 0, 0)
    ld_khalf(VB + 64, LKA, 0, 1)
    R("s_wait_dscnt 0x20")
    emit_wmmas_with(sum([qk_rb_to(rb, KB, ACC + rb * 64) for rb in range(NRB)], []), [])
    R("s_wait_dscnt 0x0")
    pm = interleave([rowmax_ops_rec(MPK + rb, ACC + rb * 64, T0 + rb) for rb in range(NRB)])
    emit_sched(sum([qk_rb_to(rb, VB, SR(rb)) for rb in range(NRB)], []), pm, max_per=OPT["MAXPER"])
    # no peek tile (safe_me == 0): m_peek = -inf
    R(f"s_cmp_eq_u32 {sp('safe_me')}, 0")
    R("s_cselect_b32 vcc_lo, -1, 0")
    g.msb0()
    for rb in range(NRB):
        R(f"v_cndmask_b32 v{MPK + rb}, v{MPK + rb}, 0xff800000, vcc_lo")
    g.hist.append(dict(kind="valu", reads=set(), writes=set(range(MPK, MPK + NRB))))
    if OPT["EXPERT"]:
        g.vhist.append((set(), set(range(MPK, MPK + NRB))))
    stamp()
    sk = g.newlabel("nom0")
    R(f"s_cmp_lg_u32 {sp('safe0')}, 0")
    g.branch("s_cbranch_scc1", sk)
    R("s_mov_b32 s89, 0")
    for rb in range(NRB):
        for op in mask_ops(rb, "s89", range(4)):
            op()
    g.place(sk, flush=True)
    g.msb0()
    for rb in range(NRB):
        g.raw(f"v_mov_b32 v{LR + rb}, 0")
    per = []
    for rb in range(NRB):
        m = VT + 10 + rb
        L = rowmax_ops_rec(m, SR(rb), T0 + 4 + rb)
        L.append(lambda m=m, rb=rb: g.vmax(m, m, MPK + rb))
        if OPT["SPLIT"]:
            L.append(lambda m=m, rb=rb: g.mov(MR + rb, m))      # raw reference max: the split's partial M
        L.append(lambda m=m, rb=rb: g.v2("v_sub_f32", VT + 16 + rb, "0", m))
        for v in range(8):
            L.append(lambda v=v, rb=rb: g.mov(SEED + rb * 8 + v, VT + 16 + rb))
        for cb in range(4):
            for v in range(8):
                r = SR(rb) + cb * 8 + v
                L.append(lambda r=r, m=m: g.sub(r, r, m))
        L += exp_ops(rb, range(4))
        per.append(L)
    for op in interleave(per):
        op()
    kernel_rest()


def unswap():
    """UNR4: an odd number of completed 4-tile passes leaves the LDS bases swapped: swap back ((t >> 2) & 1).
    Only the short-range (4-way) loop swaps; the 8-way loop starts and stays unswapped (t >> 2 is odd there too, so the
    8-way path must not run this: it is selected by nt, recomputed here)."""
    R = g.raw
    if not (OPT["HYB"] and OPT["UNR4"]):
        return
    nsw = g.newlabel("nsw")
    R(f"s_cmp_ge_i32 {sp('nt')}, {OPT['HYB']}")
    R(f"s_cbranch_scc1 {nsw}")
    R(f"s_bitcmp1_b32 {sp('t')}, 2")
    R(f"s_cbranch_scc0 {nsw}")
    g.xwait_all()
    g.msb0()
    R(f"v_swap_b32 v{LKA}, v{LKB}")
    R(f"v_swap_b32 v{LVA}, v{LVB}")
    R("s_wait_alu depctr_va_vdst(0)")
    g.label(nsw)
    g.xwait_all()


def kernel_rest():
    R = g.raw
    NT_ = NSLOT - 1
    # tile 0 rb0: pack P[0], row sum; rb1-3 are packed / summed in iteration 0 phase A
    for op in cvt_ops(0, 0) + rowsum_ip_ops(0, LR):
        op()
    g.set_msb(g.need(dict(dst=ACC >> 8)))
    for i in range(64 * NRB):
        g.raw(f"v_mov_b32 v{(ACC + i) & 255}, 0")
    g.hist.append(dict(kind="valu", reads=set(), writes=set(range(ACC, ACC + 64 * NRB))))
    g.msb0()
    stamp()
    if OPT["DEFER"] and OPT["PRO2"]:
        # deferred ring fill: tiles 3 .. NSLOT-2 (pages still in s83..)
        for t in range(3, NSLOT - 1):
            R(f"s_min_u32 {sp('page')}, s{80 + t}, {sp('npm1')}")
            issue_tile(None, t, page_ready=True)
    ka = kaddr(1)
    if OPT["PRO2"]:
        g.wait_tensor((NT_ - 2) * OPT_T)
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
    ld_k(ka[0], ka[1])             # K(1) for QK(1) in iteration 0
    if OPT["PRO2"]:
        g.wait_tensor(max(0, NT_ - 3) * OPT_T)      # X_{-1}: tiles <= 2 landed
    R("s_barrier_signal -1")    # X_{-1}
    R(f"s_mov_b32 {sp('t')}, 0")
    R(f"s_min_i32 s91, {sp('jm1')}, {sp('bthi')}")         # lim
    R(f"s_add_co_i32 s90, {sp('nt')}, -3")              # F: fast iterations t < F
    if PROF:
        for k in (0, 3, 4, 5, 6):
            R(f"s_mov_b32 s{93 + k}, 0")
        R("s_get_shader_cycles_u64 s[104:105]")
        R("s_sub_co_u32 s94, s104, s94")           # prologue cycles
    R(f"s_min_i32 s71, s91, {NSLOT - 1}")
    R("s_lshl_b32 s74, s71, 2")
    R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s74")
    tail = g.newlabel("tail")
    top = g.newlabel("top")
    if OPT["TPF"]:
        # instruction prefetch of the (cold) tail code: TPF chunks of 2 KB from the tail label
        here = g.newlabel("pfh")
        g.raw("s_getpc_b64 s[86:87]")
        g.place(here)
        g.raw(f"s_add_co_u32 s86, s86, {tail}-{here}")
        g.raw("s_add_co_ci_u32 s87, s87, 0")
        for k in range(OPT["TPF"]):
            g.raw(f"s_prefetch_inst s[86:87], {OPT['TPFS'] * k}, null, 31")
    stamp()
    if OPT["EARLYX"] and OPT["EXCHEAP"]:
        g.msb0()
        R(f"v_mov_b32 v{VT + 24}, {OVF}")
        R(f"s_lshl_b32 s71, {sp('half')}, 2")
        R(f"s_add_co_i32 s71, s71, {OVF}")
        R(f"v_mov_b32 v{VT + 25}, s71")
        R(f"v_mov_b32 v{VT + 26}, 1")
    g.xwait_all()
    g.place(top)
    R("s_mov_b32 s85, 0")                       # loop guard
    todd_lbl, teven_lbl = g.newlabel("todd"), g.newlabel("teven")

    def early_check():
        """every EARLYX tiles: at t = 0 mod EARLYX each wave flags its half if a row has !(L <= 2^100) (L only grows,
        so the final overflow test is already decided); at t = 2 mod EARLYX (after barrier X_t, which every wave
        signals after its flag store) all waves read both flags; both set -> consume the pending X barrier and leave
        the main loop for the epilogue (overflow rerun of both halves). The check code is out of line (behind the end
        of the kernel); the hot path pays one not-taken branch."""
        ret = g.newlabel("ckret")
        blk = g.newlabel("ckblk")
        KK = OPT["EARLY0"] or OPT["EARLYX"]
        R(f"s_and_b32 s70, {sp('t')}, {KK - 1}")
        R("s_cmp_lt_u32 s70, 3")
        g.branch("s_cbranch_scc1", blk)
        g.label(ret)
        import copy as _cp
        snap = (_cp.deepcopy(g.hist), _cp.deepcopy(g.vhist), _cp.deepcopy(g.mhist))
        n0 = len(g.out)
        g.label(blk)
        rd = g.newlabel("ckr")
        if OPT["EARLY0"]:
            # checks every EARLY0 tiles up to 4*EARLYX, every EARLYX tiles after; none in the first EARLY0 tiles
            R(f"s_cmp_lt_u32 {sp('t')}, {OPT['EARLY0']}")
            g.branch("s_cbranch_scc1", ret)
            R(f"s_cmp_lt_u32 {sp('t')}, {OPT['E0LIM'] or 4 * OPT['EARLYX']}")
            okl = g.newlabel("ckok")
            g.branch("s_cbranch_scc1", okl)
            R(f"s_and_b32 s70, {sp('t')}, {OPT['EARLYX'] - 1}")
            R("s_cmp_lt_u32 s70, 3")
            g.branch("s_cbranch_scc0", ret)
            g.label(okl)
        else:
            R(f"s_cmp_lt_u32 {sp('t')}, {OPT['EARLYX']}")   # no check in the first EARLYX tiles (short workgroups)
            g.branch("s_cbranch_scc1", ret)
        R("s_cmp_eq_u32 s70, 2")
        g.branch("s_cbranch_scc1", rd)
        R("s_cmp_lg_u32 s70, 0")
        g.branch("s_cbranch_scc1", ret)
        # store part
        if OPT["EXCHEAP"]:
            # constant VGPRs set before the loop: VT+24 = OVF, VT+25 = OVF + 4*half, VT+26 = 1 -> no drains
            g.msb0()
            R(f"v_cmp_nge_f32 vcc_lo, 0x71800000, v{LR}")   # !(2^100 >= L) == !(L <= 2^100)
            R("s_mov_b32 s70, vcc_lo")
            for rb in range(1, NRB):
                R(f"v_cmp_nge_f32 vcc_lo, 0x71800000, v{LR + rb}")
                R("s_or_b32 s70, s70, vcc_lo")
            sk = g.newlabel("cks")
            R("s_cmp_eq_u32 s70, 0")
            g.branch("s_cbranch_scc1", sk)
            R("s_mov_b32 s72, exec_lo")
            R("s_mov_b32 exec_lo, 1")
            R(f"ds_store_b32 v{VT + 25}, v{VT + 26}")
            R("s_mov_b32 exec_lo, s72")
            R("s_wait_dscnt 0x0")
            g.label(sk)
            g.branch("s_branch", ret)
            g.label(rd)
            g.msb0()
            R(f"ds_load_b32 v{VT + 27}, v{VT + 24}")
            R("s_wait_dscnt 0x0")
            R(f"v_readfirstlane_b32 s70, v{VT + 27}")
            R(f"ds_load_b32 v{VT + 27}, v{VT + 24} offset:4")
            R("s_wait_dscnt 0x0")
            R(f"v_readfirstlane_b32 s71, v{VT + 27}")
            R("s_and_b32 s70, s70, s71")
        else:
            g.xwait_all()
            g.msb0()
            R(f"v_mov_b32 v{VT + 24}, 0x71800000")
            R(f"v_cmp_nle_f32 vcc_lo, v{LR}, v{VT + 24}")
            R("s_mov_b32 s70, vcc_lo")
            for rb in range(1, NRB):
                R(f"v_cmp_nle_f32 vcc_lo, v{LR + rb}, v{VT + 24}")
                R("s_or_b32 s70, s70, vcc_lo")
            sk = g.newlabel("cks")
            R("s_cmp_eq_u32 s70, 0")
            g.branch("s_cbranch_scc1", sk)
            R(f"s_lshl_b32 s71, {sp('half')}, 2")
            R(f"s_add_co_i32 s71, s71, {OVF}")
            R(f"v_mov_b32 v{VT + 25}, s71")
            R(f"v_mov_b32 v{VT + 26}, 1")
            R("s_mov_b32 s72, exec_lo")
            R("s_mov_b32 exec_lo, 1")
            R("s_wait_alu depctr_va_vdst(0)")
            R(f"ds_store_b32 v{VT + 25}, v{VT + 26}")
            R("s_mov_b32 exec_lo, s72")
            R("s_wait_dscnt 0x0")
            g.label(sk)
            g.xwait_all()
            g.branch("s_branch", ret)
            # read part
            g.label(rd)
            g.xwait_all()
            g.msb0()
            R(f"v_mov_b32 v{VT + 25}, {OVF}")
            R("s_wait_alu depctr_va_vdst(0)")
            R(f"ds_load_b64 v[{VT + 26}:{VT + 27}], v{VT + 25}")
            R("s_wait_dscnt 0x0")
            R(f"v_readfirstlane_b32 s70, v{VT + 26}")
            R(f"v_readfirstlane_b32 s71, v{VT + 27}")
            R("s_and_b32 s70, s70, s71")
        R("s_cmp_eq_u32 s70, 0")
        g.branch("s_cbranch_scc1", ret)
        g.wait_tensor(0)
        R("s_barrier_wait -1")                    # X_{t-1} was signaled: consume it before the epilogue's barriers
        unswap()
        g.branch("s_branch", ".Ltaildone")
        STASH.extend(g.out[n0:])
        del g.out[n0:]
        g.hist, g.vhist, g.mhist = snap

    def emit_loop(two, top_lbl):
        four = two == 4
        if four:
            two = False
            DYNSI[0] = True
        fastx = OPT["FASTX"] and not two and not four and FALLBACK[0] is not None
        for u in range(4 if four else (2 if two else UNR)):
            if fastx:
                if u == 0:
                    # full 8-tile pass only if t + 8 <= lim; otherwise the rest runs in the 2-way loop (per-tile exit
                    # tests); entered at t % 8 == 0: slot / parity invariants of the dynamic-slot loop hold
                    stub = g.newlabel("fx")
                    R(f"s_add_co_i32 s70, {sp('t')}, {UNR}")
                    R("s_cmp_gt_i32 s70, s90")
                    g.branch("s_cbranch_scc1", stub)
                    import copy as _cp
                    snap = (_cp.deepcopy(g.hist), _cp.deepcopy(g.vhist), _cp.deepcopy(g.mhist))
                    n0 = len(g.out)
                    g.label(stub)
                    g.xwait_all()
                    g.branch("s_branch", FALLBACK[0])
                    STASH.extend(g.out[n0:])
                    del g.out[n0:]
                    g.hist, g.vhist, g.mhist = snap
            else:
                R(f"s_cmp_ge_i32 {sp('t')}, s90")
                g.branch("s_cbranch_scc1", tail)
            if OPT["EARLYX"] and u in (0, 2):
                early_check()
            if OPT["TPF2"]:
                # last fast iteration: prefetch the tail copy this exit will take (parity of t+1) and the epilogue
                npf = g.newlabel("npf")
                R(f"s_add_co_i32 s70, {sp('t')}, 1")
                R("s_cmp_lt_i32 s70, s90")
                g.branch("s_cbranch_scc1", npf)
                dst = teven_lbl if (u + 1) % 2 == 0 else todd_lbl
                here = g.newlabel("pfh")
                R("s_getpc_b64 s[86:87]")
                g.place(here)
                R(f"s_add_co_u32 s86, s86, {dst}-{here}")
                R("s_add_co_ci_u32 s87, s87, 0")
                for k in range(OPT["TPF2"]):
                    R(f"s_prefetch_inst s[86:87], {OPT['TPFS'] * k}, null, 31")
                g.place(npf)
            fast2 = OPT["FAST2"] and two
            if (not fastx and not fast2) or u == 0:
                R(f"s_add_co_i32 s85, s85, {UNR if fastx else (2 if fast2 else 1)}")
                R("s_cmp_gt_u32 s85, 16384")              # guard: never more than 16384 tiles (1M tokens)
                R("s_cbranch_scc1 .Lend")
            if two:
                # 2-way unrolled loop (S / P parity) with dynamic ring slots: V(t) and K(t+2) LDS bases in VGPR pairs that
                # alternate by parity (computed here; their first use is ~24 WMMAs later, so no expert-mode wait)
                AVp, AKp = (VT + 20, VT + 21) if u == 0 else (VT + 22, VT + 23)
                R(f"s_and_b32 s70, {sp('t')}, 7")
                R("s_lshl_b32 s70, s70, 14")
                R(f"s_add_co_i32 s71, {sp('t')}, 2")
                R("s_and_b32 s71, s71, 7")
                R("s_lshl_b32 s71, s71, 14")
                g.valu(lambda AVp=AVp: f"v_add_nc_u32 v{AVp}, s70, v{LVA}", dict(dst=0, src1=0), {LVA}, {AVp})
                g.valu(lambda AKp=AKp: f"v_add_nc_u32 v{AKp}, s71, v{LKA}", dict(dst=0, src1=0), {LKA}, {AKp})
                iter5(None, None, True, par=u, addrs=(AVp, AKp))
            else:
                iter5(u, None, True)
            R(f"s_add_co_i32 {sp('t')}, {sp('t')}, 1")
        if four:
            # slots u (u+4) of the next pass: swap the 0-3 / 4-7 LDS bases (K and V)
            for a_, b_ in ((LKA, LKB), (LVA, LVB)):
                g.valu(lambda a_=a_, b_=b_: f"v_swap_b32 v{a_}, v{b_}", dict(dst=0, src0=0), {a_, b_}, {a_, b_})
            DYNSI[0] = False
        g.branch("s_branch", top_lbl)

    if OPT["HYB"]:
        top8 = g.newlabel("top8")
        # short key ranges (nt < HYB tiles): the 2-way loop (11 KB of code, placed first: cheap to fetch cold);
        # long ranges: the 8-way loop (static ring slots)
        R(f"s_cmp_ge_i32 {sp('nt')}, {OPT['HYB']}")
        g.branch("s_cbranch_scc1", top8)
        top2b = g.newlabel("top2b")
        g.place(top2b)
        emit_loop(4 if OPT["UNR4"] else True, top2b)
        FALLBACK[0] = None if OPT["UNR4"] else top2b
        n0 = len(g.out)
        g.place(top8, flush=True)
        g.xwait_all()
        R("s_mov_b32 s85, 0")
        top8b = g.newlabel("top8b")
        g.place(top8b)
        emit_loop(False, top8b)
        if OPT["L8END"]:
            # move the 44 KB 8-way loop behind the end of the kernel: the 2-way loop, the tail and the epilogue stay
            # contiguous (sequential instruction prefetch runs into the tail while the 2-way loop spins)
            STASH.extend(g.out[n0:])
            del g.out[n0:]
    else:
        emit_loop(bool(OPT["LOOP2"]), top)
    g.place(tail, flush=True)
    stamp()
    R("s_wait_dscnt 0x0")
    g.xwait_all()
    unswap()
    if PROF:
        R("s_get_shader_cycles_u64 s[102:103]")
        R("s_sub_co_u32 s99, s102, s104")
        R("s_mov_b32 s95, s102")                   # tail start
    odd = todd_lbl
    R(f"s_bitcmp1_b32 {sp('t')}, 0")
    g.branch("s_cbranch_scc1", odd)
    g.place(teven_lbl)
    tail5(0)
    g.branch("s_branch", ".Ltaildone")
    g.place(odd, flush=True)
    tail5(1)
    g.place(".Ltaildone", flush=True)
    stamp(11)
    if PROF:
        prof_store()
    epilogue()


def iter5(u, masked, load_k2, par=None, addrs=None, st=None):
    """one iteration t: phase A = V(t) burst, QK(t+1) (rb order) with pack / row sum of tile t rb1-3;
    phase B = ring sync + TDM, K(t+2) burst, PV(t) with tile t+1: exps / pack / row sum rb0, exps rb1-3.
    u: unrolled index (static slots, t % NSLOT == u % NSLOT) or None (dynamic slots, parity `par`).
    masked: None (no mask), 'cond' (mask tile t+1 iff jm2 >= 0), 'always'."""
    R = g.raw
    mp = OPT["MAXPER"]
    if u is not None:
        pc, pn = u % 2, 1 - u % 2
        s0, s2, si = u % NSLOT, (u + 2) % NSLOT, (u + NSLOT - 1) % NSLOT
        va, ka = vaddr(s0), kaddr(s2)
        if DYNSI[0]:
            si = None              # UNR4: LDS bases swap every pass, the TDM slot comes from t
    elif addrs is not None:
        pc, pn = par, 1 - par
        va, ka, si = (addrs[0], 0), (addrs[1], 0), None
    else:
        pc, pn = par, 1 - par
        AV, AK2 = VT + 20, VT + 21
        dyn_addr(AV, LVA, 0)
        dyn_addr(AK2, LKA, 2)
        if not OPT["EXPERT"]:
            R("s_nop 7")
            R("s_nop 7")
        va, ka, si = (AV, 0), (AK2, 0), None
    tev(0)
    # phase A
    SP = OPT["SPREAD"]
    BAT = OPT["BAT"]
    if SP or BAT or OPT["DSP"]:
        if not OPT["PROGW"]:
            pwait("s_wait_dscnt 0x0", 0)        # K(t+1) landed
        dsv = [] if OPT['PRB'] & 4096 else ds_v_list(va[0], va[1])
    else:
        ld_v(va[0], va[1])
        pwait("s_wait_dscnt 0x20", 0)           # K(t+1) landed (V(t) may still be in flight)
    s2 = OPT["S2"] and masked is None
    if s2:
        # phase A: whole QK(t+1) list; pack / sum of tile t rows 1-3 with deadlines; exps of tile t+1 rows 0-2 as
        # soon as their QK chains are done (row r done after WMMA 16r+15)
        grp = []
        for r in range(1, NRB):
            grp.append((cvt_ops(r, pc) + rowsum_ip_ops(r, LR + r), 0, 16 * r))
        for r in range(0, OPT["S2"]):
            grp.append((exp_ops(r, range(4)), 16 * r + 16, None))
        wlA = sum([qk_rb(r, True) for r in range(NRB)], [])
        emit_sched2(wlA, grp, ds=dsv, ds_burst_at=BAT)
    RS = (lambda r, Lr: rowsum_ops(r, Lr, "add")) if OPT["RST"] else rowsum_ip_ops
    MK = OPT["MASKS"] and masked is not None
    if MK:
        mask_lims(masked)
    s3 = OPT["S3"] and OPT["SPLITRS"] and OPT["DSP"] and (masked is None or MK)
    if s3:
        grp = []
        for r in range(1, NRB):
            grp.append((cvt_ops(r, pc) + rs_part1(r), 0, 16 * r))
        if MK:
            for r in range(NRB - 1):
                grp.append((mask_ops_rec(r), 16 * r + 16, None))
        else:
            for r in range(OPT["S3R"]):
                grp.append((exp_ops(r, range(4)), 16 * r + 16, None))
        wlA = sum([qk_rb(r, True) for r in range(NRB)], [])
        if OPT["PRB"] & 8192:
            grp = []                                   # probe: no softmax VALU in phase A
        emit_sched3(wlA, grp, ds=dsv, ds_start=OPT["DS0"], ds_every=OPT["DSE2"], maxo=OPT["S3MA"] or None,
                    maxe=OPT["S3EA"] or None, adapt=bool(OPT["S3AA"]), adapt_slack=OPT["S3AA"])
    for rb in range(NRB if not (s2 or s3) else 0):
        if OPT["SPLITRS"]:
            vq = (cvt_ops(rb + 1, pc) + rs_part1(rb + 1)) if rb + 1 < NRB else []
        else:
            vq = ((cvt_ops(rb + 1, pc) if not OPT["PRB"] & 256 else []) + (RS(rb + 1, LR + rb + 1) if not OPT["PRB"] & 512 else [])) if rb + 1 < NRB else []
        if OPT["BAL"] and rb == 1 and masked is None and not OPT["PRB"] & 1024:
            vq = vq + exp_ops(0, range(4))          # tile t+1 rb0 exps (S[rb0] done after QK rb0)
        if OPT["BAL"] >= 2 and rb == 3 and masked is None:
            vq = vq + exp_ops(1, range(4) if OPT["BAL"] == 2 else range(2))   # tile t+1 rb1 exps
        if MK and rb >= 1:
            vq = vq + mask_ops_rec(rb - 1)
        if OPT["PRB"] & (2 | 64):
            vq = []
        if OPT["DSP"]:
            # 32 V loads, one per WMMA from WMMA DS0 of phase A on (spanning sub-phases)
            de = OPT["DSE2"]
            lo = max(0, OPT["DS0"] - 16 * rb)
            if de > 1:
                lo = (OPT["DS0"] - 16 * rb) % de if OPT["DS0"] <= 16 * rb else lo
            nld = max(0, min(len(range(lo, 16, de)), len(dsv)))
            pw = None
            if OPT["PROGW"] and rb == 0:
                pw = {}
                for i in range(16):
                    cb, ks = i // 4, i % 4
                    need = (cb // 2) * 16 + (cb % 2) * 8 + ks * 2 + 2
                    pw[i] = [f"s_wait_dscnt 0x{32 - need:x}"]
            emit_sched(qk_rb(rb, True), vq, max_per=mp, ds=[dsv.pop(0) for _ in range(nld)], ds_every=de, ds_start=lo, pre_w=pw)
        elif BAT:
            emit_sched(qk_rb(rb, True), vq, max_per=mp, ds=(dsv if rb == 0 else None), ds_burst_at=BAT)
        else:
            emit_sched(qk_rb(rb, True), vq, max_per=mp, ds=(dsv[8 * rb:8 * rb + 8] if SP else None), ds_every=OPT["DSE"])
    if masked is not None and not MK:
        R(f"s_add_co_i32 s89, {sp('t')}, 1")
        skm = g.newlabel("tnm")
        if masked == "cond":
            R(f"s_cmp_lt_i32 {sp('jm2')}, 0")
            g.branch("s_cbranch_scc1", skm)
        for rb in range(NRB):
            for op in mask_ops(rb, "s89", range(4)):
                op()
        g.place(skm, flush=True)
    tev(1)
    if st is not None:
        stamp(st)
    # phase B
    PG = OPT["PROGW"] and OPT["DSP"] and OPT["SALUI"] and (u is not None or addrs is not None)
    if not PG:
        pwait("s_wait_dscnt 0x0", 3)
    pwait("s_barrier_wait -1", 4)
    if st is not None:
        stamp(st + 1)
    sal = None
    if OPT["SALUI"] and (u is not None or addrs is not None) and (BAT or OPT["DSP"]):
        sal = capture(lambda: tdm_step(si)) + (["\ts_wait_dscnt 0x0"] if PG else []) + ["\ts_barrier_signal -1"]
    else:
        tdm_step(si)
    dsk = None
    if load_k2:
        if SP or BAT or OPT["DSP"]:
            dsk = [] if OPT['PRB'] & 4096 else ds_k_list(ka[0], ka[1])
        else:
            ld_k(ka[0], ka[1])
    if sal is None:
        R("s_barrier_signal -1")
    bal = OPT["BAL"] if masked is None else 0
    e1 = [] if bal == 2 else (exp_ops(1, range(2, 4)) if bal == 3 else exp_ops(1, range(4)))
    rsB = sum([rs_part2(r, LR + r) for r in range(1, NRB)], []) if OPT["SPLITRS"] else []
    if MK:
        rsB = mask_ops_rec(NRB - 1) + rsB
    vq = rsB + ([] if bal else exp_ops(0, range(4))) + cvt_ops(0, pn) + rowsum_ip_ops(0, LR) + e1 + sum([exp_ops(rb, range(4)) for rb in range(2, NRB)], [])
    if OPT["PRB"] & (2 | 128):
        vq = []
    if s3:
        # phase B: masks / exps not done in phase A, row-sum tails, pack / sum row 0 (needs exps row 0 first)
        grpB = [(rsB, 0, OPT["S3DB1"] or None)]
        if MK:
            grpB += [(exp_ops(r, range(4)), 0, None) for r in range(NRB)]
        else:
            grpB += [(exp_ops(r, range(4)), 0, None) for r in range(OPT["S3R"], NRB)]
        grpB += [(cvt_ops(0, pn) + rowsum_ip_ops(0, LR), OPT["S3RB2"], OPT["S3DB2"] or None)]
        if OPT["PRB"] & 8192:
            grpB = []                                  # probe: no softmax VALU in phase B
        emit_sched3(pv_all(pc), grpB, ds=dsk, ds_start=OPT["DS0"], ds_every=OPT["DSE2"], salu=sal, salu_per=OPT["SALUI"],
                    maxo=OPT["S3MB"] or None, maxe=OPT["S3EB"] or None, adapt=bool(OPT["S3AB"]), adapt_slack=OPT["S3AB"])
    elif s2:
        ne = OPT["S2"]
        grpB = [(cvt_ops(0, pn) + rowsum_ip_ops(0, LR), 0, None)] + [(exp_ops(r, range(4)), 0, None) for r in range(ne, NRB)]
        emit_sched2(pv_all(pc), grpB, ds=dsk, ds_burst_at=BAT)
    elif OPT["DSP"]:
        pw = None
        if PG:
            pw = {}
            for i in range(16):                      # PV rb0: W i = (db, ks) = (i // 2, i % 2)
                db, ks = i // 2, i % 2
                need = (db // 4) * 16 + (db % 4) * 4 + ks * 2 + 2
                pw[i] = [f"s_wait_dscnt 0x{32 - need:x}"]
        emit_sched(pv_all(pc), vq, max_per=mp, ds=dsk, ds_every=OPT["DSE2"], ds_start=OPT["DS0"], salu=sal, salu_per=OPT["SALUI"], pre_w=pw)
    elif BAT:
        emit_sched(pv_all(pc), vq, max_per=mp, ds=dsk, ds_burst_at=BAT, salu=sal, salu_per=OPT["SALUI"])
    else:
        emit_sched(pv_all(pc), vq, max_per=mp, ds=dsk, ds_every=OPT["DSE"])
    tev(2)


def tail5(par):
    """t = nt-3 (parity par): QK(nt-2) masked iff jm2 >= 0, K(nt-1) load; t = nt-2: QK(nt-1) masked;
    t = nt-1: pack / sum rb1-3, PV."""
    R = g.raw
    if OPT["TAIL2"]:
        # all tail LDS addresses at once (one wait): V(t0), K(t0+2), V(t0+1), V(t0+2)
        A0, A1, A2, A3 = VT + 20, VT + 21, VT + 22, VT + 23
        if OPT["EXPERT"]:
            R("s_wait_alu depctr_vm_vsrc(0)")
        for dst, base, off in ((A0, LVA, 0), (A1, LKA, 2), (A2, LVA, 1), (A3, LVA, 2)):
            smod("s70", off)
            R("s_lshl_b32 s70, s70, 14")
            g.msb0()
            R(f"v_add_nc_u32 v{dst}, s70, v{base}")
        g.hist.append(dict(kind="valu", reads=set(), writes={A0, A1, A2, A3}))
        if OPT["EXPERT"]:
            R("s_wait_alu depctr_va_vdst(0)")
            g.vhist = []
            g.mhist = []
        else:
            R("s_nop 7")
            R("s_nop 7")
        stamp(12)
        iter5(None, None if OPT["PRB"] & 2048 else "cond", True, par, addrs=(A0, A1), st=13)
        stamp(9)
        R(f"s_add_co_i32 {sp('t')}, {sp('t')}, 1")
        iter5(None, None if OPT["PRB"] & 2048 else "always", False, 1 - par, addrs=(A2, A1))
        stamp(10)
        R(f"s_add_co_i32 {sp('t')}, {sp('t')}, 1")
        pc = par
        AV = A3
    else:
        if not OPT["PSTAMP"]:
            stamp(12)
        iter5(None, None if OPT["PRB"] & 2048 else "cond", True, par, st=None if OPT["PSTAMP"] else 13)
        stamp(9)
        R(f"s_add_co_i32 {sp('t')}, {sp('t')}, 1")
        iter5(None, None if OPT["PRB"] & 2048 else "always", False, 1 - par)
        stamp(10)
        R(f"s_add_co_i32 {sp('t')}, {sp('t')}, 1")
        pc = par
        AV = VT + 20
        dyn_addr(AV, LVA, 0)
        R("s_nop 7")
        R("s_nop 7")
    ld_v(AV, 0)
    for rb in range(1, NRB):
        for op in cvt_ops(rb, pc) + rowsum_ip_ops(rb, LR + rb):
            op()
    R("s_wait_dscnt 0x0")
    R("s_barrier_wait -1")      # closes the last signal
    emit_wmmas_with(pv_all(pc), [])


def prof_store():
    R = g.raw
    R("s_get_shader_cycles_u64 s[102:103]")
    R("s_sub_co_u32 s95, s102, s95")
    R("s_load_b64 s[102:103], s[0:1], 0x58")
    R("s_load_b32 s101, s[0:1], 0x60")
    R("s_wait_kmcnt 0x0")
    mkdesc(76, "s102", "s103", "s101")
    if PROF == 3:
        R(f"s_lshl_b32 s70, {sp('pid')}, 3")
        R(f"s_add_co_i32 s70, s70, {sp('w')}")
        R("s_lshl_b32 s70, s70, 6")
        R("s_sub_co_i32 s71, s101, 64")
        R("s_min_u32 s70, s70, s71")
        g.msb0()
        R(f"v_lshlrev_b32 v240, 2, v{VLANE}")
        R("v_add_nc_u32 v240, s70, v240")
        R(f"v_mov_b32 v241, {sp('nt')}")
        R("v_writelane_b32 v252, s69, 15") if False else None
        R(f"v_writelane_b32 v252, {sp('nt')}, 15")
        R("s_mov_b32 s72, exec_lo")
        R("s_mov_b32 exec_lo, 0xffff")
        R("buffer_store_b32 v252, v240, s[76:79], null offen")
        R("s_mov_b32 exec_lo, s72")
        R("s_wait_storecnt 0x0")
        g.hist = []
        return
    if PROF == 2:
        R(f"s_lshl_b32 s70, {sp('pid')}, 3")
        R(f"s_add_co_i32 s70, s70, {sp('w')}")
        R("s_mul_i32 s70, s70, 320")
        g.msb0()
        R(f"v_lshlrev_b32 v240, 2, v{VLANE}")
        R("v_add_nc_u32 v240, s70, v240")
        R("buffer_store_b32 v252, v240, s[76:79], null offen")
        R("buffer_store_b32 v253, v240, s[76:79], null offen offset:128")
        R("s_getreg_b32 s70, hwreg(HW_REG_WAVE_HW_ID1)")
        R(f"v_mov_b32 v241, s70")
        R(f"v_mov_b32 v242, {sp('nt')}")
        R("s_mov_b32 s72, exec_lo")
        R("s_mov_b32 exec_lo, 1")
        R("buffer_store_b32 v241, v240, s[76:79], null offen offset:256")
        R("buffer_store_b32 v242, v240, s[76:79], null offen offset:260")
        R("s_mov_b32 exec_lo, s72")
        R("s_wait_storecnt 0x0")
        g.hist = []
        return
    R(f"s_lshl_b32 s70, {sp('pid')}, 3")
    R(f"s_add_co_i32 s70, s70, {sp('w')}")
    R("s_lshl_b32 s70, s70, 5")
    R("s_sub_co_i32 s71, s101, 32")
    R("s_min_u32 s70, s70, s71")                # software clamp into the profile buffer
    g.msb0()
    R("v_mov_b32 v240, s70")
    for k in range(6):
        R(f"v_mov_b32 v{244 + k}, s{93 + k}")
    R(f"v_mov_b32 v250, {sp('nt')}")
    R("v_mov_b32 v251, s99")
    R("s_mov_b32 s72, exec_lo")
    R("s_mov_b32 exec_lo, 1")                     # one lane writes the 32 bytes
    R("buffer_store_b128 v[244:247], v240, s[76:79], null offen")
    R("buffer_store_b128 v[248:251], v240, s[76:79], null offen offset:16")
    R("s_wait_storecnt 0x0")
    R("s_mov_b32 exec_lo, s72")
    g.hist = []


def tdm_step(si_const=None, wait=True):
    """ph4 ring step for waves 0-3: issue tile min(t+7, lim) into slot (t+7)%8, prefetch the next page, wait for
    tiles <= t+3. si_const: python slot (fast path) or None (dynamic slot from t)."""
    R = g.raw
    if OPT["PRB"] & 8 and si_const is not None:
        return
    sk = None                 # every wave of the 4-wave workgroup issues its quarter (tdmw == 1 always)
    R("s_wait_kmcnt 0x0")
    R("s_wait_xcnt 0x0")
    R(f"s_min_u32 {sp('page')}, {sp('page')}, {sp('npm1')}")
    if si_const is None:
        smod("s70", NSLOT - 1)
        issue_tile_dyn("s70")
    else:
        issue_tile(None, si_const, page_ready=True)
    # prefetch the page for the next iteration (tile t+8, clamped)
    R(f"s_add_co_i32 s71, {sp('t')}, {NSLOT}")
    R("s_min_i32 s71, s71, s91")
    R("s_lshl_b32 s74, s71, 2")
    R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s74")
    if wait:
        pstart()
        g.wait_tensor(OPT["TW"])
        pend(5)
    if sk:
        g.label(sk)


def issue_tile_dyn(slot_sgpr):
    """issue tile (page ready in sgpr page) into slot `slot_sgpr` (dynamic)."""
    R = g.raw
    R(f"s_lshr_b32 s77, {sp('page')}, 17")
    R(f"s_lshl_b32 s76, {sp('page')}, 15")
    g0 = s["g0"]
    R(f"s_lshl_b32 s73, {slot_sgpr}, 14")
    R(f"s_lshl_b32 s72, {sp('wq')}, 12")
    R("s_add_co_i32 s73, s73, s72")                   # slot*16384 + wq*4096
    if OPT["FTDM"]:
        for base, lb in ((spair('kcb'), KREG), (spair('vcb'), VREG)):
            for qo in QOFFS:
                R(f"s_add_nc_u64 s[{g0 + 2}:{g0 + 3}], {base}, s[76:77]")
                if qo:
                    R(f"s_add_nc_u64 s[{g0 + 2}:{g0 + 3}], s[{g0 + 2}:{g0 + 3}], {qo}")
                R(f"s_add_co_i32 s{g0 + 1}, s73, {lb + qo}")
                g.tdm(g0, s["g1"])
        return
    for base, lb in ((spair('kcb'), KREG), (spair('vcb'), VREG)):
        for qo in QOFFS:
            R(f"s_add_nc_u64 s[78:79], {base}, s[76:77]")
            if qo:
                R(f"s_add_nc_u64 s[78:79], s[78:79], {qo}")
            R(f"s_add_co_i32 s{g0 + 1}, s73, {lb + qo}")
            R(f"s_mov_b32 s{g0 + 2}, s78")
            R("s_and_b32 s79, s79, 0x1ffffff")
            R(f"s_or_b32 s{g0 + 3}, s79, 0x80000000")
            g.tdm(g0, s["g1"])


def body_fast(u, shift=False, early=None):
    """iteration t (t%8 == u, t < nt-3): QK(t+1) unmasked, PV(t), softmax rb1(t) + rb0/rb1 parts of t+1.
    shift: DS bursts in the middle of each phase (after 8 WMMAs) instead of at its start (for the second wave of a
    SIMD, so the two waves' bursts do not coincide)."""
    R = g.raw
    pc, pn = u % 2, 1 - u % 2
    s1, s0, s2, si = (u + 1) % NSLOT, u % NSLOT, (u + 2) % NSLOT, (u + NSLOT - 1) % NSLOT
    PRB_DS[0] = bool(OPT["PRB"] & 1)
    nov = bool(OPT["PRB"] & 2)
    kb, va, ka = kaddr(s1), vaddr(s0), kaddr(s2)
    L_K1 = lambda: ld_khalf(BB, kb[0], kb[1], 1)
    L_V0 = lambda: ld_vhalf(BA, va[0], va[1], 0)
    L_V1 = lambda: ld_vhalf(BB, va[0], va[1], 1)
    L_K0 = lambda: ld_khalf(BA, ka[0], ka[1], 0)
    P_ = OPT["PRB"]
    E_ = (lambda rb, c: []) if P_ & 16 else exp_ops
    C_ = (lambda rb, b: []) if P_ & 32 else cvt_ops
    S_ = (lambda rb, l: []) if P_ & 64 else rowsum_ip_ops
    v1 = [] if nov else C_(1, pc) + S_(1, LR + 1)
    v2 = [] if nov else E_(0, [0, 1]) + E_(1, [0, 1])
    v3 = [] if nov else E_(0, [2, 3]) + C_(0, pn)
    v4 = [] if nov else S_(0, LR + 0) + E_(1, [2, 3])
    if OPT["SCHED"]:
        mp = OPT["MAXPER"]
        E1 = lambda wl, v, dl=None: emit_sched(wl, v, deadline=dl, max_per=mp)
    else:
        E1 = lambda wl, v, dl=None: emit_chunked(wl, v, nw_span=dl, every=2)
    if not shift:
        # ph1: K(t+1) keys 32-63 -> BB | QK(t+1) keys 0-31 (rb0 chains first)
        tev(0)
        L_K1()
        pwait("s_wait_dscnt 0x10", 0)
        E1(qk_list_rbfirst(BA, 0, True), v1, 8)
        # ph2: V(t) d 0-63 -> BA | QK(t+1) keys 32-63
        tev(1)
        if early:
            # TDM waves: ring sync + issue here (half a tile before the other waves' sync point)
            pwait("s_barrier_wait -1", 4)
            tdm_step(si, wait=False)
        L_V0()
        pwait("s_wait_dscnt 0x10", 1)
        E1(qk_list_rbfirst(BB, 1, True), v2)
        # ph3: V(t) d 64-127 -> BB | PV(t) d 0-63
        tev(2)
        L_V1()
        pwait("s_wait_dscnt 0x10", 2)
        E1(pv_list(BA, 0, pc), v3)
        # ph4: ring + K(t+2) keys 0-31 -> BA | PV(t) d 64-127
        tev(3)
        pwait("s_wait_dscnt 0x0", 3)
        if early:
            g.wait_tensor(OPT["TW"])
        elif not (OPT["PRB"] & 4):
            pwait("s_barrier_wait -1", 4)
        tev(4)
        if early is None:
            tdm_step(si)
        L_K0()
        if not (OPT["PRB"] & 4):
            R("s_barrier_signal -1")
        E1(pv_list(BB, 1, pc), v4)
        tev(5)
    else:
        # entering: BA = K(t+1) keys 0-31 (complete or in flight), BB = V(t-1) d 64-127 (being read by nothing)
        # ph1: QK h0 from BA; mid: K1 -> BB
        R("s_wait_dscnt 0x0")
        emit_chunked(qk_list_rbfirst(BA, 0, True), v1, nw_span=8, every=2, hook=(8, L_K1))
        # ph2: QK h1 from BB (wait for K1); mid: V0 -> BA
        R("s_wait_dscnt 0x0")
        emit_chunked(qk_list_rbfirst(BB, 1, True), v2, every=2, hook=(8, L_V0))
        # ph3: PV h0 from BA (wait V0); mid: V1 -> BB
        R("s_wait_dscnt 0x0")
        emit_chunked(pv_list(BA, 0, pc), v3, every=2, hook=(8, L_V1))
        # ph4: PV h1 from BB (wait V1, slot t read) ; ring sync ; mid: K0(t+2) -> BA
        R("s_wait_dscnt 0x0")
        if not (OPT["PRB"] & 4):
            R("s_barrier_wait -1")
        tdm_step(si)

        def k0_and_signal():
            L_K0()
            if not (OPT["PRB"] & 4):
                R("s_barrier_signal -1")
        emit_chunked(pv_list(BB, 1, pc), v4, every=2, hook=(8, k0_and_signal))
    PRB_DS[0] = False


def smod(dst, t_off):
    """dst = (t + t_off) % NSLOT (SALU; uses s71-s73)."""
    R = g.raw
    R(f"s_add_co_i32 {dst}, {sp('t')}, {t_off}")
    if NSLOT == 8:
        R(f"s_and_b32 {dst}, {dst}, 7")
    else:
        assert NSLOT == 5
        R(f"s_mul_hi_u32 s73, {dst}, 0xcccccccd")
        R("s_lshr_b32 s73, s73, 2")
        R("s_mul_i32 s73, s73, 5")
        R(f"s_sub_co_i32 {dst}, {dst}, s73")


def dyn_addr(dst, base, t_off):
    """dst VGPR = base VGPR + ((t + t_off) % NSLOT) * 16384."""
    R = g.raw
    smod("s70", t_off)
    R("s_lshl_b32 s70, s70, 14")
    g.msb0()
    if OPT["EXPERT"]:
        R("s_wait_alu depctr_vm_vsrc(0)")
    R(f"v_add_nc_u32 v{dst}, s70, v{base}")
    g.hist.append(dict(kind="valu", reads={base}, writes={dst}))
    if OPT["EXPERT"]:
        R("s_wait_alu depctr_va_vdst(0)")
        g.vhist = []
        g.mhist = []


def tail_seq(par):
    """t = nt-3 (parity par), nt-2, nt-1 (dynamic slots)."""
    R = g.raw
    AK1, AV, AK2 = VT + 20, VT + 21, T0 + 6
    for it in range(2):
        pc, pn = (par + it) % 2, (par + it + 1) % 2
        dyn_addr(AK1, LKA, 1)
        dyn_addr(AV, LVA, 0)
        dyn_addr(AK2, LKA, 2)
        R("s_nop 7")      # VALU -> DS address latency
        R("s_nop 7")
        # ph1
        ld_khalf(BB, AK1, 0, 1)
        R("s_wait_dscnt 0x10")
        emit_chunked(qk_list_rbfirst(BA, 0, True), cvt_ops(1, pc) + rowsum_ip_ops(1, LR + 1), nw_span=8, every=2)
        # ph2
        ld_vhalf(BA, AV, 0, 0)
        R("s_wait_dscnt 0x10")
        emit_chunked(qk_list_rbfirst(BB, 1, True), [], every=2)
        # mask tile j = t+1: it 0 -> iff jm2 >= 0 (j == jm2), it 1 -> always (j == jm1)
        R(f"s_add_co_i32 s89, {sp('t')}, 1")
        skm = g.newlabel("tnm")
        if it == 0:
            R(f"s_cmp_lt_i32 {sp('jm2')}, 0")
            g.branch("s_cbranch_scc1", skm)
        for rb in range(NRB):
            for op in mask_ops(rb, "s89", range(4)):
                op()
        g.place(skm, flush=True)
        # ph3
        ld_vhalf(BB, AV, 0, 1)
        R("s_wait_dscnt 0x10")
        emit_chunked(pv_list(BA, 0, pc), exp_ops(0, range(4)) + cvt_ops(0, pn), every=2)
        # ph4
        R("s_wait_dscnt 0x0")
        R("s_barrier_wait -1")
        tdm_step(None)
        if it == 0:
            ld_khalf(BA, AK2, 0, 0)
        R("s_barrier_signal -1")
        emit_chunked(pv_list(BB, 1, pc), rowsum_ip_ops(0, LR + 0) + exp_ops(1, range(4)), every=2)
        R(f"s_add_co_i32 {sp('t')}, {sp('t')}, 1")
    # t = nt-1: pack P rb1, row sum rb1, V(t) -> BA / BB, PV with P[par]
    pc = par
    dyn_addr(AV, LVA, 0)
    R("s_nop 7")
    R("s_nop 7")
    ld_vhalf(BA, AV, 0, 0)
    ld_vhalf(BB, AV, 0, 1)
    for op in cvt_ops(1, pc) + rowsum_ip_ops(1, LR + 1):
        op()
    R("s_wait_dscnt 0x0")
    R("s_barrier_wait -1")      # closes the last signal
    emit_wmmas_with(pv_list(BA, 0, pc) + pv_list(BB, 1, pc), [])


def epilogue():
    R = g.raw
    g.xwait_all()
    # TDM drain (waves 0-3), overflow flags per half
    sk = g.newlabel("ed")
    R(f"s_cmp_eq_u32 {sp('tdmw')}, 0")
    R(f"s_cbranch_scc1 {sk}")
    g.wait_tensor(0)
    g.label(sk)
    if WG4:
        # all TDM writes landed and all ring reads done -> zero the flags in K slot 0
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        sk = g.newlabel("ovz2")
        R(f"s_and_b32 s70, {sp('w')}, 1")
        R("s_cmp_lg_u32 s70, 0")
        R(f"s_cbranch_scc1 {sk}")
        g.msb0()
        R(f"v_cmp_gt_u32 vcc_lo, 2, v{VLANE}")
        R("s_and_saveexec_b32 s73, vcc_lo")
        R(f"v_lshl_add_u32 v{VT}, v{VLANE}, 2, {OVF}")
        R(f"v_mov_b32 v{VT + 1}, 0")
        R(f"ds_store_b32 v{VT}, v{VT + 1}")
        R("s_mov_b32 exec_lo, s73")
        g.label(sk)
        R("s_wait_dscnt 0x0")
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        g.hist = []
    # bad = !(L0 <= LMAX) | !(L1 <= LMAX)
    LMAX = "0x71800000"   # 2^100
    g.msb0()
    R(f"v_mov_b32 v{VT}, {LMAX}")
    R(f"v_cmp_nle_f32 vcc_lo, v{LR}, v{VT}")
    R("s_mov_b32 s70, vcc_lo")
    for rb in range(1, NRB):
        R(f"v_cmp_nle_f32 vcc_lo, v{LR + rb}, v{VT}")
        R("s_or_b32 s70, s70, vcc_lo")
    if OPT["DBG"] & 1:
        R("s_mov_b32 s70, 1")
    sk = g.newlabel("nob")
    R("s_cmp_eq_u32 s70, 0")
    R(f"s_cbranch_scc1 {sk}")
    R(f"s_lshl_b32 s71, {sp('half')}, 2")
    R(f"s_add_co_i32 s71, s71, {OVF}")
    R(f"v_mov_b32 v{VT + 1}, s71")
    R(f"v_mov_b32 v{VT + 2}, 1")
    R("s_mov_b32 s72, exec_lo")
    R("s_mov_b32 exec_lo, 1")
    R(f"ds_store_b32 v{VT + 1}, v{VT + 2}")
    R("s_mov_b32 exec_lo, s72")
    g.label(sk)
    R("s_wait_dscnt 0x0")
    R("s_barrier_signal -1")
    R("s_barrier_wait -1")
    R(f"v_mov_b32 v{VT}, {OVF}")
    R(f"ds_load_b64 v[{VT + 2}:{VT + 3}], v{VT}")
    R("s_wait_dscnt 0x0")
    R(f"v_readfirstlane_b32 {sp('ov0')}, v{VT + 2}")
    R(f"v_readfirstlane_b32 {sp('ov1')}, v{VT + 3}")
    R(f"s_or_b32 s70, {sp('ov0')}, {sp('ov1')}")
    if OPT["DBG"] & 2:
        R("s_mov_b32 s70, 0")
    R("s_cmp_eq_u32 s70, 0")
    g.branch("s_cbranch_scc1", ".Lstore")
    rerun()
    g.place(".Lstore", flush=True)
    if OPT["SPLIT"]:
        store_split()
    elif OPT["TSTORE"]:
        store_tdm_full(0)
    else:
        store()
    if OPT["PERS"]:
        g.place(".Lnext", flush=True)
        R("s_wait_loadcnt 0x0")
        R("s_wait_kmcnt 0x0")
        R("s_wait_dscnt 0x0")
        R("s_wait_storecnt 0x0")
        R("s_wait_xcnt 0x0")
        g.wait_tensor(0)
        g.xwait_all()
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        # next block: G + atomic ticket (wave 0, lane 0) through LDS -> dynamic, heavy-first like hardware dispatch
        nw = g.newlabel("nw0")
        R(f"s_cmp_lg_u32 {sp('w')}, 0")
        R(f"s_cbranch_scc1 {nw}")
        R("s_load_b64 s[86:87], s[0:1], 0x58")
        R("s_wait_kmcnt 0x0")
        R("s_mov_b32 s70, 4")
        mkdesc(76, "s86", "s87", "s70")
        g.msb0()
        R("s_mov_b32 s72, exec_lo")
        R("s_mov_b32 exec_lo, 1")
        R(f"v_mov_b32 v{VT}, 1")
        R("s_wait_alu depctr_va_vdst(0)")
        R(f"buffer_atomic_add_u32 v{VT}, off, s[76:79], null th:TH_ATOMIC_RETURN scope:SCOPE_DEV")
        R("s_wait_loadcnt 0x0")
        R(f"v_mov_b32 v{VT + 1}, {OVF + 8}")
        R("s_wait_alu depctr_va_vdst(0)")
        R(f"ds_store_b32 v{VT + 1}, v{VT}")
        R("s_wait_dscnt 0x0")
        R("s_mov_b32 exec_lo, s72")
        g.label(nw)
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        g.msb0()
        R(f"v_mov_b32 v{VT + 1}, {OVF + 8}")
        R("s_wait_alu depctr_va_vdst(0)")
        R(f"ds_load_b32 v{VT}, v{VT + 1}")
        R("s_wait_dscnt 0x0")
        R(f"v_readfirstlane_b32 s70, v{VT}")
        R(f"s_lshl_b32 s71, {sp('nprog')}, 1")
        R(f"s_min_u32 s71, s71, {OPT['PERS']}")
        R(f"s_add_co_i32 {sp('pid')}, s70, s71")
        # all waves read the slot before wave 0 can overwrite it at the next block end
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        R("s_branch .Lblk")
    g.raw("s_branch .Lend") if False else None


def rerun():
    R = g.raw
    # mine = this wave's half overflowed (DBG&4: both)
    R(f"s_cmp_eq_u32 {sp('half')}, 0")
    R(f"s_cselect_b32 {sp('mine')}, {sp('ov0')}, {sp('ov1')}")
    if OPT["DBG"] & 4:
        R(f"s_mov_b32 {sp('mine')}, 1")
    sk = g.newlabel("rr0")
    R(f"s_cmp_eq_u32 {sp('mine')}, 0")
    g.branch("s_cbranch_scc1", sk)
    g.msb0()
    for rb in range(NRB):
        g.raw(f"v_mov_b32 v{MR + rb}, 0xff800000")
        g.raw(f"v_mov_b32 v{LR + rb}, 1.0")
    g.set_msb(g.need(dict(dst=ACC >> 8)))
    for i in range(64 * NRB):
        g.raw(f"v_mov_b32 v{(ACC + i) & 255}, 0")
    g.hist.append(dict(kind="valu", reads=set(), writes=set(range(ACC, ACC + 64 * NRB))))
    g.place(sk)
    RR = OPT["RRING"] and NSLOT == 8
    if RR:
        # ring prologue: tiles 0..6 -> slots 0..6 (all waves issue their quarter); page of tile 7 prefetched
        g.xwait_all()
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        R(f"s_min_i32 s90, {sp('jm1')}, {sp('bthi')}")       # lim (s91 / s92 are mask temps below)
        for t0 in range(NSLOT - 1):              # s93..s99: free after the loop (PROF counters are stored before)
            R(f"s_min_i32 s70, s90, {t0}")
            R("s_lshl_b32 s70, s70, 2")
            R(f"s_buffer_load_b32 s{93 + t0}, s[16:19], s70")
        R("s_wait_kmcnt 0x0")
        for t0 in range(NSLOT - 1):
            R(f"s_min_u32 {sp('page')}, s{93 + t0}, {sp('npm1')}")
            issue_tile(None, t0, page_ready=True)
        R(f"s_min_i32 s70, s90, {NSLOT - 1}")
        R("s_lshl_b32 s70, s70, 2")
        R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s70")
    R(f"s_mov_b32 {sp('tt')}, 0")
    RP = OPT["RPIPE"] and RR and not OPT["BANKS"]
    if RP:
        R("s_mov_b32 s87, 1")                    # first serial segment: tile 0 only
        R("s_mov_b32 s84, 0")
    else:
        R(f"s_mov_b32 s87, {sp('nt')}")
    top = g.newlabel("rrt")
    end = g.newlabel("rre")
    g.place(top, flush=True)
    R(f"s_cmp_ge_i32 {sp('tt')}, s87")
    g.branch("s_cbranch_scc1", end)
    R(f"s_cmp_gt_u32 {sp('tt')}, 16384")       # guard
    R("s_cbranch_scc1 .Lend")
    R("s_barrier_signal -1")
    R("s_barrier_wait -1")
    if RR:
        # slot (tt+7)&7 held tile tt-1 (all waves are past it): issue tile min(tt+7, lim) there, prefetch the next page
        R("s_wait_kmcnt 0x0")
        R("s_wait_xcnt 0x0")
        R(f"s_min_u32 {sp('page')}, {sp('page')}, {sp('npm1')}")
        R(f"s_add_co_i32 s70, {sp('tt')}, 7")
        R("s_and_b32 s70, s70, 7")
        issue_tile_dyn("s70")
        R(f"s_add_co_i32 s71, {sp('tt')}, 8")
        R("s_min_i32 s71, s71, s90")
        R("s_lshl_b32 s74, s71, 2")
        R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s74")
        g.wait_tensor(2 * (NSLOT - 2))         # tile tt landed (tiles tt+1 .. tt+7 may be in flight)
    else:
        sk = g.newlabel("rnt")
        R(f"s_cmp_eq_u32 {sp('tdmw')}, 0")
        R(f"s_cbranch_scc1 {sk}")
        # issue tile tt into slot 0 (no ring here)
        R(f"s_mov_b32 s70, {sp('tt')}")
        issue_tile("s70", 0)
        g.wait_tensor(0)
        g.label(sk)
    R("s_barrier_signal -1")
    R("s_barrier_wait -1")
    skc = g.newlabel("rnc")
    R(f"s_cmp_eq_u32 {sp('mine')}, 0")
    g.branch("s_cbranch_scc1", skc)
    if RR:
        RK, RV = VT + 20, VT + 21
        R(f"s_and_b32 s70, {sp('tt')}, 7")
        R("s_lshl_b32 s70, s70, 14")
        g.msb0()
        if OPT["EXPERT"]:
            R("s_wait_alu depctr_vm_vsrc(0)")
        R(f"v_add_nc_u32 v{RK}, s70, v{LKA}")
        R(f"v_add_nc_u32 v{RV}, s70, v{LVA}")
        g.hist.append(dict(kind="valu", reads=set(), writes={RK, RV}))
        if OPT["EXPERT"]:
            R("s_wait_alu depctr_va_vdst(0)")
            g.vhist = []
            g.mhist = []
        else:
            R("s_nop 7")
        ld_khalf(BA, RK, 0, 0)
        ld_khalf(BB, RK, 0, 1)
    else:
        ld_khalf(BA, LKA, 0, 0)
        ld_khalf(BB, LKA, 0, 1)
    R("s_wait_dscnt 0x0")
    emit_wmmas_with(qk_list(BA, 0, False) + qk_list(BB, 1, False), [])
    # mask: (tt >= nt-2 && (tt == nt-1 || tt >= safe0)) || (tt == 0 && safe0 == 0)
    skm = g.newlabel("rnm")
    R(f"s_cmp_eq_i32 {sp('tt')}, {sp('jm1')}")
    R("s_cselect_b32 s91, 1, 0")
    R(f"s_cmp_eq_i32 {sp('tt')}, {sp('jm2')}")
    R("s_cselect_b32 s92, 1, 0")
    R("s_or_b32 s91, s91, s92")
    R(f"s_or_b32 s92, {sp('tt')}, {sp('safe0')}")
    R("s_cmp_eq_u32 s92, 0")
    R("s_cselect_b32 s92, 1, 0")
    R("s_or_b32 s91, s91, s92")
    R("s_cmp_eq_u32 s91, 0")
    g.branch("s_cbranch_scc1", skm)
    for rb in range(NRB):
        for op in mask_ops(rb, sp("tt"), range(4)):
            op()
    g.place(skm)
    for rb in range(NRB):
        m = VT + 10
        rowmax_into(m, rb)
        g.vmax(m, m, MR + rb) if False else g.v2("v_maximum_f32", m, MR + rb, m)   # mij = maximum(M, m)
        g.sub(VT + 11, MR + rb, m)                    # M - mij
        g.exp(VT + 12, VT + 11)                       # alpha
        g.mov(MR + rb, m)
        for cb in range(4):
            for v in range(8):
                r = SR(rb) + cb * 8 + v
                g.sub(r, r, m)
        for op in exp_ops(rb, range(4)):
            op()
        for op in rowsum_ops(rb, None, "none"):
            op()
        # L = fma(L, alpha, l)
        Lr = LR + rb
        g.valu(lambda Lr=Lr: f"v_fma_f32 v{Lr}, v{Lr}, v{VT + 12}, v{T0}", dict(dst=0, src0=0, src1=0, src2=0),
               {Lr, VT + 12, T0}, {Lr})
        for op in cvt_ops(rb, 0):
            op()
        # acc[rb] *= alpha (v_pk_mul with alpha broadcast)
        for db in range(8):
            for i in range(0, 8, 2):
                a = ACC + rb * 64 + db * 8 + i
                g.valu(lambda a=a: f"v_pk_mul_f32 v[{a & 255}:{(a & 255) + 1}], v[{VT + 12}:{VT + 13}], v[{a & 255}:{(a & 255) + 1}] op_sel_hi:[0,1]",
                       dict(dst=a >> 8, src0=0, src1=a >> 8), {a, a + 1, VT + 12, VT + 13}, {a, a + 1})
    RVb = (VT + 21) if (OPT["RRING"] and NSLOT == 8) else LVA
    ld_vhalf(BA, RVb, 0, 0)
    ld_vhalf(BB, RVb, 0, 1)
    R("s_wait_dscnt 0x0")
    emit_wmmas_with(pv_list(BA, 0, 0) + pv_list(BB, 1, 0), [])
    g.place(skc, flush=True)
    R(f"s_add_co_i32 {sp('tt')}, {sp('tt')}, 1")
    g.branch("s_branch", top, flush=True)
    g.place(end, flush=True)
    if RP:
        fin = g.newlabel("rrf")
        R("s_cmp_eq_u32 s84, 0")
        g.branch("s_cbranch_scc0", fin)
        R("s_mov_b32 s84, 1")
        rerun_pipe()
        R(f"s_mov_b32 s87, {sp('nt')}")
        g.branch("s_branch", top, flush=True)
        g.place(fin, flush=True)
    if OPT["RRING"] and NSLOT == 8:
        g.wait_tensor(0)


# ---- pipelined rerun (RPIPE): tiles 1 .. U-1 (U = first masked tile >= 1) ----
RSB = None


def rr_regs():
    SB = [[SR(rb) for rb in range(NRB)], [128, 960, 992, 224]]
    AL = [VT + 14, VT + 16, VT + 18, VT + 22]
    if OPT["PKSUB"]:
        MT = [MPK, MPK + 2, VT, VT + 2]            # even: the running max is the broadcast half of a 64-bit pair
        DT = [MPK + 1, MPK + 3, VT + 1, VT + 3]
    else:
        MT = [MPK + rb for rb in range(NRB)]
        DT = [VT + rb for rb in range(NRB)]
    PT = [VT + 4 + rb for rb in range(NRB)]
    return SB, AL, MT, DT, PT


def rr_soft(par):
    """per-row op lists: running max, alpha, S - m, exp (same op order as the serial rerun)."""
    SB, AL, MT, DT, PT = rr_regs()
    per = []
    for rb in range(NRB):
        X, m = SB[par][rb], MT[rb]
        L = rowmax_ops_rec(m, X, PT[rb])
        L.append(lambda m=m, rb=rb: g.v2("v_maximum_f32", m, MR + rb, m))
        L.append(lambda m=m, rb=rb: g.sub(DT[rb], MR + rb, m))
        L.append(lambda rb=rb: g.exp(AL[rb], DT[rb]))
        L.append(lambda m=m, rb=rb: g.mov(MR + rb, m))
        if OPT["PKSUB"]:
            # S - m two elements per op: a + (-b) == a - b exactly
            for k in range(0, 32, 2):
                r = X + k
                L.append(lambda r=r, m=m: g.valu(
                    lambda: f"v_pk_add_f32 v[{r & 255}:{(r & 255) + 1}], v[{r & 255}:{(r & 255) + 1}], v[{m & 255}:{(m & 255) + 1}] op_sel_hi:[1,0] neg_lo:[0,1] neg_hi:[0,1]",
                    dict(dst=r >> 8, src0=r >> 8, src1=m >> 8), {r, r + 1, m}, {r, r + 1}))
        else:
            for k in range(32):
                L.append(lambda r=X + k, m=m: g.sub(r, r, m))
        for k in range(32):
            L.append(lambda r=X + k: g.exp(r, r))
        per.append(L)
    return per


def rr_finish(par, scale=True):
    """per-row op lists: row sum, L = fma(L, alpha, l), pack P[0], acc *= alpha (scale=False: alpha == 1 for every
    row, acc * 1.0 == acc exactly with denormals kept, so the multiply is skipped)."""
    SB, AL, MT, DT, PT = rr_regs()
    per = []
    SR_OVR[0] = SB[par]
    for rb in range(NRB):
        al = AL[rb]
        L = list(rowsum_ops(rb, None, "none"))
        Lr = LR + rb
        L.append(lambda Lr=Lr, al=al: g.valu(lambda: f"v_fma_f32 v{Lr}, v{Lr}, v{al}, v{T0}", dict(dst=0, src0=0, src1=0, src2=0),
                                               {Lr, al, T0}, {Lr}))
        L += cvt_ops(rb, 0)
        for db in (range(8) if scale else []):
            for i in range(0, 8, 2):
                a = ACC + rb * 64 + db * 8 + i
                L.append(lambda a=a, al=al: g.valu(lambda: f"v_pk_mul_f32 v[{a & 255}:{(a & 255) + 1}], v[{al}:{al + 1}], v[{a & 255}:{(a & 255) + 1}] op_sel_hi:[0,1]",
                                                     dict(dst=a >> 8, src0=0, src1=a >> 8), {a, a + 1, al, al + 1}, {a, a + 1}))
        per.append(L)
    SR_OVR[0] = None
    return per


def rr_addr(dst, base, add):
    """dst = base + ((tt + add) & 7) * 16384 (slot address), with the expert-mode waits."""
    R = g.raw
    R(f"s_add_co_i32 s70, {sp('tt')}, {add}")
    R("s_and_b32 s70, s70, 7")
    R("s_lshl_b32 s70, s70, 14")
    g.msb0()
    if OPT["EXPERT"]:
        R("s_wait_alu depctr_vm_vsrc(0)")
    R(f"v_add_nc_u32 v{dst}, s70, v{base}")
    g.hist.append(dict(kind="valu", reads=set(), writes={dst}))
    if OPT["EXPERT"]:
        R("s_wait_alu depctr_va_vdst(0)")
        g.vhist = []
        g.mhist = []
    else:
        R("s_nop 7")


def rr_ring_step(wait=True):
    """all waves: barrier, issue tile min(tt+7, lim) into slot (tt+7)&7, prefetch the next page, wait for tile tt+2."""
    R = g.raw
    R("s_barrier_signal -1")
    R("s_barrier_wait -1")
    R("s_wait_kmcnt 0x0")
    R("s_wait_xcnt 0x0")
    R(f"s_min_u32 {sp('page')}, {sp('page')}, {sp('npm1')}")
    R(f"s_add_co_i32 s70, {sp('tt')}, 7")
    R("s_and_b32 s70, s70, 7")
    issue_tile_dyn("s70")
    R(f"s_add_co_i32 s71, {sp('tt')}, 8")
    R("s_min_i32 s71, s71, s90")
    R("s_lshl_b32 s74, s71, 2")
    R(f"s_buffer_load_b32 {sp('page')}, s[16:19], s74")
    if wait:
        g.wait_tensor(2 * (NSLOT - 3))          # tiles <= tt+2 landed


def rerun_pipe():
    IN_RP[0] = True
    rerun_pipe_body()
    IN_RP[0] = False


def rerun_pipe_body():
    R = g.raw
    SB, AL, MT, DT, PT = rr_regs()
    AV, AK = VT + 20, VT + 21
    skip = g.newlabel("rps")
    R(f"s_cmp_ge_i32 {sp('jm2')}, 1")
    R(f"s_cselect_b32 s89, {sp('jm2')}, {sp('jm1')}")    # U: first masked tile >= 1
    if OPT["RPCAP"]:
        R(f"s_min_i32 s89, s89, {OPT['RPCAP']}")
    R("s_cmp_lt_i32 s89, 3")
    g.branch("s_cbranch_scc1", skip)
    # pre-stage (tt == 1): tiles <= 2 landed (tile 7 was the last issue), QK(1) -> SB[1], softmax(1), K(2) loads
    g.wait_tensor(2 * (NSLOT - 3))
    R("s_barrier_signal -1")
    R("s_barrier_wait -1")
    nm = g.newlabel("rpn")
    R(f"s_cmp_eq_u32 {sp('mine')}, 0")
    g.branch("s_cbranch_scc1", nm)
    rr_addr(AK, LKA, 0)
    for op in ds_k_list(AK, 0):
        op()
    R("s_wait_dscnt 0x0")
    emit_wmmas_with(sum([qk_rb_to(rb, KB, SB[1][rb]) for rb in range(NRB)], []), [])
    for op in interleave(rr_soft(1)):
        op()
    rr_addr(AK, LKA, 1)
    for op in ds_k_list(AK, 0):
        op()
    g.place(nm, flush=True)
    loop = g.newlabel("rpl")
    drains = [g.newlabel("rpd0"), g.newlabel("rpd1")]
    if OPT["RPNB"]:
        g.branch("s_branch", drains[1], flush=True)   # debug: no body iterations
    g.place(loop, flush=True)
    for p in (1, 0):
        R(f"s_cmp_gt_u32 {sp('tt')}, 16384")
        R("s_cbranch_scc1 .Lend")
        rr_ring_step()
        nmA = g.newlabel("rpa")
        R(f"s_cmp_eq_u32 {sp('mine')}, 0")
        g.branch("s_cbranch_scc1", nmA)
        rr_addr(AV, LVA, 0)
        R("s_wait_dscnt 0x0")                    # K(tt+1)
        grp = [(L, 0, None) for L in rr_finish(p)]
        if OPT["RSKIP"]:
            # alpha == 1 in every row of every row block -> phase A without the 128 acc multiplies
            g.msb0()
            R(f"v_cmp_eq_f32 vcc_lo, 1.0, v{AL[0]}")
            R("s_mov_b32 s70, vcc_lo")
            for rb in range(1, NRB):
                R(f"v_cmp_eq_f32 vcc_lo, 1.0, v{AL[rb]}")
                R("s_and_b32 s70, s70, vcc_lo")
            R("s_cmp_eq_u32 s70, exec_lo")
            nos = g.newlabel("rns")
            join = g.newlabel("rnj")
            g.branch("s_cbranch_scc1", nos)
            import copy as _cp
            snap = (_cp.deepcopy(g.hist), _cp.deepcopy(g.vhist), _cp.deepcopy(g.mhist))
            emit_sched3(sum([qk_rb_to(rb, KB, SB[1 - p][rb]) for rb in range(NRB)], []), grp,
                        ds=ds_v_list(AV, 0), ds_start=OPT["DS0"], ds_every=OPT["DSE2"])
            g.xwait_all()
            g.branch("s_branch", join)
            g.label(nos)
            g.hist, g.vhist, g.mhist = snap
            grp0 = [(L, 0, None) for L in rr_finish(p, scale=False)]
            emit_sched3(sum([qk_rb_to(rb, KB, SB[1 - p][rb]) for rb in range(NRB)], []), grp0,
                        ds=ds_v_list(AV, 0), ds_start=OPT["DS0"], ds_every=OPT["DSE2"])
            g.xwait_all()
            g.label(join)
        elif OPT["RPSER"]:
            for op in sum(rr_finish(p), []):      # rows share the row-sum temps: no interleave
                op()
            for op in ds_v_list(AV, 0):
                op()
            emit_wmmas_with(sum([qk_rb_to(rb, KB, SB[1 - p][rb]) for rb in range(NRB)], []), [])
        else:
            emit_sched3(sum([qk_rb_to(rb, KB, SB[1 - p][rb]) for rb in range(NRB)], []), grp,
                        ds=ds_v_list(AV, 0), ds_start=OPT["DS0"], ds_every=OPT["DSE2"])
        g.place(nmA, flush=True)
        R("s_wait_dscnt 0x0")
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        nmB = g.newlabel("rpb")
        R(f"s_cmp_eq_u32 {sp('mine')}, 0")
        g.branch("s_cbranch_scc1", nmB)
        rr_addr(AK, LKA, 2)
        grpB = [(L, 0, None) for L in rr_soft(1 - p)]
        if OPT["RPSER"]:
            emit_wmmas_with(pv_all(0), [])
            for op in interleave(rr_soft(1 - p)):
                op()
            for op in ds_k_list(AK, 0):
                op()
        else:
            emit_sched3(pv_all(0), grpB, ds=ds_k_list(AK, 0), ds_start=OPT["DS0"], ds_every=OPT["DSE2"])
        g.place(nmB, flush=True)
        R(f"s_add_co_i32 {sp('tt')}, {sp('tt')}, 1")
        R(f"s_add_co_i32 s70, {sp('tt')}, 1")
        R("s_cmp_ge_i32 s70, s89")                 # next QK would be tile U (masked): drain
        g.branch("s_cbranch_scc1", drains[1 - p])
    g.branch("s_branch", loop, flush=True)
    done = g.newlabel("rpx")
    for q in (0, 1):
        # drain tile tt = U-1 (S in SB[q], exps done): finish, V(tt), PV(tt)
        g.place(drains[q], flush=True)
        rr_ring_step()
        nmD = g.newlabel("rpe")
        R(f"s_cmp_eq_u32 {sp('mine')}, 0")
        g.branch("s_cbranch_scc1", nmD)
        rr_addr(AV, LVA, 0)
        for op in sum(rr_finish(q), []):      # rows share the row-sum temps: no interleave
            op()
        for op in ds_v_list(AV, 0):
            op()
        R("s_wait_dscnt 0x0")
        emit_wmmas_with(pv_all(0), [])
        g.place(nmD, flush=True)
        R("s_wait_dscnt 0x0")
        R("s_barrier_signal -1")
        R("s_barrier_wait -1")
        R(f"s_add_co_i32 {sp('tt')}, {sp('tt')}, 1")
        g.branch("s_branch", done, flush=True)
    g.place(done, flush=True)
    g.place(skip, flush=True)


def store():
    R = g.raw
    # out base = out + (cs*16 + kvh*8)*256
    R(f"s_lshl_b32 s70, {sp('cs')}, 4")
    R(f"s_lshl_b32 s71, {sp('kvh')}, 3")
    R("s_add_co_i32 s70, s70, s71")
    R("s_lshl_b32 s86, s70, 8")
    mkdesc(76, f"s{s['outp']}", f"s{s['outp'] + 1}", sp('qbytes'))
    for rb in range(NRB):
        Lr = LR + rb
        rc = VT + 4
        # rcp = 1.0 / L  (IEEE division sequence, as the compiler emits for 1.0f / x)
        g.msb0()
        R(f"v_div_scale_f32 v{VT + 5}, null, v{Lr}, v{Lr}, 1.0")
        R(f"v_rcp_f32 v{VT + 6}, v{VT + 5}")
        R("v_nop")
        R(f"v_div_scale_f32 v{VT + 7}, vcc_lo, 1.0, v{Lr}, 1.0")
        R(f"v_fma_f32 v{VT + 8}, -v{VT + 5}, v{VT + 6}, 1.0")
        R(f"v_fmac_f32 v{VT + 6}, v{VT + 8}, v{VT + 6}")
        R(f"v_mul_f32 v{VT + 8}, v{VT + 7}, v{VT + 6}")
        R(f"v_fma_f32 v{VT + 9}, -v{VT + 5}, v{VT + 8}, v{VT + 7}")
        R(f"v_fmac_f32 v{VT + 8}, v{VT + 9}, v{VT + 6}")
        R(f"v_fma_f32 v{VT + 5}, -v{VT + 5}, v{VT + 8}, v{VT + 7}")
        R(f"v_div_fmas_f32 v{VT + 5}, v{VT + 5}, v{VT + 6}, v{VT + 8}")
        R(f"v_div_fixup_f32 v{rc}, v{VT + 5}, v{Lr}, 1.0")
        g.hist = []
        R(f"v_mov_b32 v{rc + 1}, v{rc}")
        # row: tok = qtok0 + 2rb + (r16>>3)
        R(f"v_lshrrev_b32 v{VT}, 3, v{VR16}")
        R(f"v_add_nc_u32 v{VT}, {2 * rb}, v{VT}")
        R(f"v_add_nc_u32 v{VT}, {sp('qtok0')}, v{VT}")
        R(f"v_cmp_gt_i32 vcc_lo, {sp('qlen')}, v{VT}")
        R(f"v_and_b32 v{VT + 1}, 7, v{VR16}")
        R(f"v_lshl_add_u32 v{VT + 1}, v{VT}, 4, v{VT + 1}")
        R(f"v_lshlrev_b32 v{VT + 1}, 8, v{VT + 1}")
        R(f"v_lshl_add_u32 v{VT + 1}, v{VHI}, 4, v{VT + 1}")
        R(f"v_add_nc_u32 v{VT + 1}, s86, v{VT + 1}")
        # software clamp: a lane's 8 stores cover [off, off + 240) (off includes the +16 of lanes 16-31); never past the
        # tensor even if a lane slips through
        R(f"s_sub_co_i32 s71, {sp('qbytes')}, 240")
        R(f"v_min_u32 v{VT + 1}, s71, v{VT + 1}")
        # out[db] = bf16(acc * rcp): 8 regs -> 4 packed
        for db in range(8):
            a = ACC + rb * 64 + db * 8
            for i in range(0, 8, 2):
                g.valu(lambda a=a, i=i: f"v_pk_mul_f32 v[{T0 + i}:{T0 + i + 1}], v[{rc}:{rc + 1}], v[{(a + i) & 255}:{((a + i) & 255) + 1}] op_sel_hi:[0,1]",
                       dict(dst=0, src0=0, src1=ACC >> 8), {a + i, a + i + 1, rc, rc + 1}, {T0 + i, T0 + i + 1})
            g.msb0()
            for i in range(4):
                g.cvt(T0 + 8 + i, T0 + 2 * i, T0 + 2 * i + 1)
            R("s_and_saveexec_b32 s73, vcc_lo") if db == 0 else None
            g.msb0()
            R(f"buffer_store_b128 v[{T0 + 8}:{T0 + 11}], v{VT + 1}, s[76:79], null offen offset:{32 * db}")
            g.hist = []
        R("s_wait_xcnt 0x0")
        R("s_mov_b32 exec_lo, s73")


def store_tdm_full(lds_base=0):
    """output through LDS + TDM store (one op per wave: 8 token rows x 2 KB, rows past qlen clipped): same values as
    store() (IEEE 1/L, acc * rcp, bf16 RNE)."""
    R = g.raw
    g.msb0()
    g.xwait_all()
    g.wait_tensor(0)
    tb = 128
    RC = [tb + 2 * rb for rb in range(NRB)]
    D0 = tb + 12
    AL0 = tb + 18
    for rb in range(NRB):
        Lr, rc = LR + rb, RC[rb]
        R(f"v_div_scale_f32 v{D0}, null, v{Lr}, v{Lr}, 1.0")
        R(f"v_rcp_f32 v{D0 + 1}, v{D0}")
        R("v_nop")
        R(f"v_div_scale_f32 v{D0 + 2}, vcc_lo, 1.0, v{Lr}, 1.0")
        R(f"v_fma_f32 v{D0 + 3}, -v{D0}, v{D0 + 1}, 1.0")
        R(f"v_fmac_f32 v{D0 + 1}, v{D0 + 3}, v{D0 + 1}")
        R(f"v_mul_f32 v{D0 + 3}, v{D0 + 2}, v{D0 + 1}")
        R(f"v_fma_f32 v{D0 + 4}, -v{D0}, v{D0 + 3}, v{D0 + 2}")
        R(f"v_fmac_f32 v{D0 + 3}, v{D0 + 4}, v{D0 + 1}")
        R(f"v_fma_f32 v{D0}, -v{D0}, v{D0 + 3}, v{D0 + 2}")
        R(f"v_div_fmas_f32 v{D0}, v{D0}, v{D0 + 1}, v{D0 + 3}")
        R(f"v_div_fixup_f32 v{rc}, v{D0}, v{Lr}, 1.0")
        R(f"v_mov_b32 v{rc + 1}, v{rc}")
    R(f"v_lshrrev_b32 v{AL0}, 3, v{VR16}")
    R(f"v_lshlrev_b32 v{AL0}, 11, v{AL0}")
    R(f"v_and_b32 v{AL0 + 1}, 7, v{VR16}")
    R(f"v_lshl_add_u32 v{AL0}, v{AL0 + 1}, 8, v{AL0}")
    R(f"v_lshl_add_u32 v{AL0}, v{VHI}, 4, v{AL0}")
    R(f"s_lshl_b32 s70, {sp('w')}, 14")
    R(f"s_add_co_i32 s70, s70, {lds_base}")
    R(f"v_add_nc_u32 v{AL0}, s70, v{AL0}")
    g.hist = []
    g.xwait_all()
    ops, cv = [], []
    for rb in range(NRB):
        rc = RC[rb]
        for db in range(8):
            a = ACC + rb * 64 + db * 8
            for i in range(0, 8, 2):
                ops.append(lambda a=a, i=i, rc=rc: g.valu(
                    lambda: f"v_pk_mul_f32 v[{(a + i) & 255}:{((a + i) & 255) + 1}], v[{rc}:{rc + 1}], v[{(a + i) & 255}:{((a + i) & 255) + 1}] op_sel_hi:[0,1]",
                    dict(dst=a >> 8, src0=0, src1=a >> 8), {a + i, a + i + 1, rc, rc + 1}, {a + i, a + i + 1}))
            for j in range(4):
                o = rb * 32 + db * 4 + j
                cv.append(lambda a=a, j=j, o=o: g.valu(
                    lambda: f"v_cvt_pk_bf16_f32 v{o & 255}, v{(a + 2 * j) & 255}, v{(a + 2 * j + 1) & 255}",
                    dict(dst=o >> 8, src0=a >> 8, src1=a >> 8), {a + 2 * j, a + 2 * j + 1}, {o}))
    for k in range(len(ops) // 4 + 2):
        for op in ops[4 * k:4 * k + 4]:
            op()
        kk = k - 2
        if kk >= 0:
            for op in cv[4 * kk:4 * kk + 4]:
                op()
    g.msb0()
    R("s_wait_alu depctr_va_vdst(0)")
    # bank-conflict-free LDS stores: lane with h = lane & 7 stores at instruction k its column chunk k ^ h
    for bit, mask in ((1, 0xAAAAAAAA), (2, 0xCCCCCCCC), (4, 0xF0F0F0F0)):
        R(f"s_mov_b32 exec_lo, 0x{mask:x}")
        for rb in range(NRB):
            for db in range(8):
                if db & bit:
                    continue
                for j in range(4):
                    a = rb * 32 + db * 4 + j
                    b = rb * 32 + (db ^ bit) * 4 + j
                    R(f"v_swap_b32 v{a}, v{b}")
    R("s_mov_b32 exec_lo, -1")
    R(f"v_and_b32 v{AL0 + 1}, 7, v{VLANE}")
    R(f"v_lshl_or_b32 v{AL0 + 9}, v{AL0 + 1}, 5, v{AL0}")
    for k in range(8):
        R(f"v_xor_b32 v{AL0 + 1 + k}, 0x{k << 5:x}, v{AL0 + 9}")
    R("s_wait_alu depctr_va_vdst(0)")
    R("v_nop")
    g.in_helper = True
    for rb in range(NRB):
        for k in range(8):
            o = rb * 32 + k * 4
            R(f"ds_store_b128 v{AL0 + 1 + k}, v[{o}:{o + 3}] offset:{rb * 4096}")
    g.in_helper = False
    R("s_wait_dscnt 0x0")
    R("s_wait_alu depctr_vm_vsrc(0)")
    g.vhist = []
    g.mhist = []
    R(f"s_sub_co_i32 s72, {sp('qlen')}, {sp('qtok0')}")
    R("s_max_i32 s72, s72, 0")
    R("s_min_i32 s72, s72, 8")
    R(f"s_add_co_i32 s70, {sp('cs')}, {sp('qtok0')}")
    R("s_lshl_b32 s70, s70, 4")
    R(f"s_lshl_b32 s71, {sp('kvh')}, 3")
    R("s_add_co_i32 s70, s70, s71")
    R("s_lshl_b32 s70, s70, 8")
    R("s_mov_b32 s71, 0")
    R(f"s_add_nc_u64 s[70:71], {spair('outp')}, s[70:71]")
    g0, g1 = s["g0"], s["g1"]
    R("s_cmp_lg_u32 s72, 0")
    R(f"s_cselect_b32 s{g0}, 1, 0")
    R(f"s_lshl_b32 s73, {sp('w')}, 14")
    R(f"s_add_co_i32 s{g0 + 1}, s73, {lds_base}")
    R(f"s_mov_b32 s{g0 + 2}, s70")
    R("s_and_b32 s71, s71, 0x1ffffff")
    R(f"s_or_b32 s{g0 + 3}, s71, 0x80000000")
    R(f"s_mov_b32 s{g1}, 0x20000")
    R(f"s_mov_b32 s{g1 + 1}, {512 << 16}")
    R("s_lshl_b32 s72, s72, 16")
    R(f"s_mov_b32 s{g1 + 2}, s72")
    R(f"s_mov_b32 s{g1 + 3}, {512 << 16}")
    R(f"s_mov_b32 s{g1 + 4}, 8")
    R(f"s_mov_b32 s{g1 + 5}, 1024")
    R(f"s_mov_b32 s{g1 + 6}, 0")
    R(f"s_mov_b32 s{g1 + 7}, 0")
    R(f"tensor_store_from_lds s[{g0}:{g0 + 3}], s[{g1}:{g1 + 7}]")


def store_split():
    """split partials (store_partial): M (raw: fixed reference or running max after a rerun), L, and acc * (1 / l)
    with l = L > 0 ? L : 1 in fp32, at [token, head, split] of pm / pl / pacc; split 0 also writes M = -inf, L = 0 into
    the slots of the empty splits s >= S_eff."""
    R = g.raw
    g.xwait_all()
    R("s_load_b64 s[86:87], s[0:1], 0x58")               # pm
    R("s_load_b64 s[90:91], s[0:1], 0x60")               # pl
    R("s_load_b64 s[92:93], s[0:1], 0x68")               # pacc
    R("s_load_b32 s100, s[0:1], 0x70")                   # pm / pl bytes
    R("s_load_b32 s104, s[0:1], 0x74")                   # pacc bytes
    R("s_wait_kmcnt 0x0")
    mkdesc(96, "s86", "s87", "s100")
    mkdesc(16, "s90", "s91", "s100")
    mkdesc(76, "s92", "s93", "s104")
    R("s_add_co_i32 s104, s104, -512")
    R("s_add_co_i32 s100, s100, -12")
    for rb in range(NRB):
        Lr = LR + rb
        ls = VT + 10
        rc = VT + 4
        g.msb0()
        R(f"v_cmp_lt_f32 vcc_lo, 0, v{Lr}")
        R(f"v_cndmask_b32 v{ls}, 1.0, v{Lr}, vcc_lo")
        R(f"v_div_scale_f32 v{VT + 5}, null, v{ls}, v{ls}, 1.0")
        R(f"v_rcp_f32 v{VT + 6}, v{VT + 5}")
        R("v_nop")
        R(f"v_div_scale_f32 v{VT + 7}, vcc_lo, 1.0, v{ls}, 1.0")
        R(f"v_fma_f32 v{VT + 8}, -v{VT + 5}, v{VT + 6}, 1.0")
        R(f"v_fmac_f32 v{VT + 6}, v{VT + 8}, v{VT + 6}")
        R(f"v_mul_f32 v{VT + 8}, v{VT + 7}, v{VT + 6}")
        R(f"v_fma_f32 v{VT + 9}, -v{VT + 5}, v{VT + 8}, v{VT + 7}")
        R(f"v_fmac_f32 v{VT + 8}, v{VT + 9}, v{VT + 6}")
        R(f"v_fma_f32 v{VT + 5}, -v{VT + 5}, v{VT + 8}, v{VT + 7}")
        R(f"v_div_fmas_f32 v{VT + 5}, v{VT + 5}, v{VT + 6}, v{VT + 8}")
        R(f"v_div_fixup_f32 v{rc}, v{VT + 5}, v{ls}, 1.0")
        g.hist = []
        R(f"v_mov_b32 v{rc + 1}, v{rc}")
        R(f"v_lshrrev_b32 v{VT}, 3, v{VR16}")
        R(f"v_add_nc_u32 v{VT}, {2 * rb}, v{VT}")
        R(f"v_add_nc_u32 v{VT}, {sp('qtok0')}, v{VT}")
        R(f"v_cmp_gt_i32 vcc_lo, {sp('qlen')}, v{VT}")
        R("s_mov_b32 s89, vcc_lo")
        R(f"v_add_nc_u32 v{VT + 1}, {sp('cs')}, v{VT}")
        R(f"v_and_b32 v{VT + 2}, 7, v{VR16}")
        R(f"v_lshl_add_u32 v{VT + 1}, v{VT + 1}, 4, v{VT + 2}")
        R(f"s_lshl_b32 s70, {sp('kvh')}, 3")
        R(f"v_add_nc_u32 v{VT + 1}, s70, v{VT + 1}")
        R(f"v_mul_u32_u24 v{VT + 1}, 3, v{VT + 1}")
        R(f"v_add_nc_u32 v{VT + 1}, s101, v{VT + 1}")
        R(f"v_lshlrev_b32 v{VT + 3}, 2, v{VT + 1}")
        R(f"v_min_u32 v{VT + 3}, s100, v{VT + 3}")
        R(f"v_lshlrev_b32 v{VT + 2}, 9, v{VT + 1}")
        R(f"v_lshl_add_u32 v{VT + 2}, v{VHI}, 5, v{VT + 2}")
        R(f"v_min_u32 v{VT + 2}, s104, v{VT + 2}")
        R("s_and_saveexec_b32 s73, s89")
        for db in range(8):
            a = ACC + rb * 64 + db * 8
            for i in range(0, 8, 2):
                g.valu(lambda a=a, i=i: f"v_pk_mul_f32 v[{T0 + i}:{T0 + i + 1}], v[{rc}:{rc + 1}], v[{(a + i) & 255}:{((a + i) & 255) + 1}] op_sel_hi:[0,1]",
                       dict(dst=0, src0=0, src1=ACC >> 8), {a + i, a + i + 1, rc, rc + 1}, {T0 + i, T0 + i + 1})
            g.msb0()
            R("s_wait_alu depctr_va_vdst(0)")
            R(f"buffer_store_b128 v[{T0}:{T0 + 3}], v{VT + 2}, s[76:79], null offen offset:{64 * db}")
            R(f"buffer_store_b128 v[{T0 + 4}:{T0 + 7}], v{VT + 2}, s[76:79], null offen offset:{64 * db + 16}")
            R("s_wait_alu depctr_vm_vsrc(0)")
            g.hist = []
        R(f"v_cmp_eq_u32 vcc_lo, 0, v{VHI}")
        R("s_and_b32 exec_lo, exec_lo, vcc_lo")
        R("s_wait_alu depctr_va_vdst(0)")
        R(f"buffer_store_b32 v{MR + rb}, v{VT + 3}, s[96:99], null offen")
        R(f"buffer_store_b32 v{Lr}, v{VT + 3}, s[16:19], null offen")
        nn = g.newlabel("nn")
        R("s_cmp_lg_u32 s101, 0")
        R(f"s_cbranch_scc1 {nn}")
        R(f"v_mov_b32 v{VT + 5}, 0xff800000")
        R(f"v_mov_b32 v{VT + 6}, 0")
        for spx in (1, 2):
            nk = g.newlabel("nk")
            R(f"s_cmp_gt_u32 s102, {spx}")
            R(f"s_cbranch_scc1 {nk}")
            R("s_wait_alu depctr_va_vdst(0)")
            R(f"buffer_store_b32 v{VT + 5}, v{VT + 3}, s[96:99], null offen offset:{4 * spx}")
            R(f"buffer_store_b32 v{VT + 6}, v{VT + 3}, s[16:19], null offen offset:{4 * spx}")
            g.label(nk)
        g.label(nn)
        R("s_wait_xcnt 0x0")
        R("s_wait_alu depctr_vm_vsrc(0)")
        R("s_mov_b32 exec_lo, s73")
        g.hist = []


STASH = []


def finish(path):
    kernel()
    # exits of the unrolled loop: all go to the last-iteration code (mode 0, clean)
    body_txt = "\n".join(g.out)
    # resolve the per-u exit labels: each jumps to the common exit
    extra = []
    body_txt = body_txt.replace(".Lmexit", ".Lmexit")
    KN = "fa_fwd_prof" if PROF else "fa_fwd"
    IPREF_LINE = f"\n\t\t.amdhsa_inst_pref_size {OPT['IPREF']}" if OPT["IPREF"] else ""
    PROFARG = ("\n      - { .offset: 76, .size: 4, .value_kind: by_value }"
               "\n      - { .offset: 80, .size: 4, .value_kind: by_value }"
               "\n      - { .offset: 84, .size: 4, .value_kind: by_value }")
    if OPT["PERS"]:
        PROFARG += "\n      - { .address_space: global, .offset: 88, .size: 8, .value_kind: global_buffer }"
    if OPT["SPLIT"]:
        assert not PROF
        PROFARG += ("\n      - { .address_space: global, .offset: 88, .size: 8, .value_kind: global_buffer }"
                    "\n      - { .address_space: global, .offset: 96, .size: 8, .value_kind: global_buffer }"
                    "\n      - { .address_space: global, .offset: 104, .size: 8, .value_kind: global_buffer }"
                    "\n      - { .offset: 112, .size: 4, .value_kind: by_value }"
                    "\n      - { .offset: 116, .size: 4, .value_kind: by_value }")
    if PROF:
        PROFARG += ("\n      - { .address_space: global, .offset: 88, .size: 8, .value_kind: global_buffer }"
                    "\n      - { .offset: 96, .size: 4, .value_kind: by_value }")
    head = f"""\t.amdgcn_target "amdgpu12.50-amd-amdhsa-unknown-gfx1250"
\t.amdhsa_code_object_version 6
\t.text
\t.protected\t{KN}
\t.globl\t{KN}
\t.p2align\t8
\t.type\t{KN},@function
{KN}:
"""
    tail = f"""
.Lend:
\ts_sendmsg sendmsg(MSG_DEALLOC_VGPRS)
\ts_endpgm
{chr(10).join(STASH)}
.Lfunc_end0:
\t.size\t{KN}, .Lfunc_end0-{KN}
\t.section\t.rodata,"a",@progbits
\t.p2align\t6, 0x0
\t.amdhsa_kernel {KN}
\t\t.amdhsa_group_segment_fixed_size {LDS_SIZE}
\t\t.amdhsa_private_segment_fixed_size 0
\t\t.amdhsa_kernarg_size {100 if PROF else (120 if OPT["SPLIT"] else (96 if OPT["PERS"] else 88))}
\t\t.amdhsa_user_sgpr_count 2
\t\t.amdhsa_user_sgpr_dispatch_ptr 0
\t\t.amdhsa_user_sgpr_queue_ptr 0
\t\t.amdhsa_user_sgpr_kernarg_segment_ptr 1
\t\t.amdhsa_user_sgpr_dispatch_id 0
\t\t.amdhsa_user_sgpr_kernarg_preload_length 0
\t\t.amdhsa_user_sgpr_kernarg_preload_offset 0
\t\t.amdhsa_user_sgpr_private_segment_size 0
\t\t.amdhsa_wavefront_size32 1
\t\t.amdhsa_uses_dynamic_stack 0
\t\t.amdhsa_enable_private_segment 0
\t\t.amdhsa_system_sgpr_workgroup_id_x 1
\t\t.amdhsa_system_sgpr_workgroup_id_y 0
\t\t.amdhsa_system_sgpr_workgroup_id_z 0
\t\t.amdhsa_system_sgpr_workgroup_info 0
\t\t.amdhsa_system_vgpr_workitem_id 0
\t\t.amdhsa_next_free_vgpr 1024
\t\t.amdhsa_next_free_sgpr 106
\t\t.amdhsa_named_barrier_count 0
\t\t.amdhsa_reserve_vcc 1
\t\t.amdhsa_float_round_mode_32 0
\t\t.amdhsa_float_round_mode_16_64 0
\t\t.amdhsa_float_denorm_mode_32 3
\t\t.amdhsa_float_denorm_mode_16_64 3
\t\t.amdhsa_fp16_overflow 0
\t\t.amdhsa_memory_ordered 1
\t\t.amdhsa_forward_progress 1
\t\t.amdhsa_inst_pref_size {OPT['IPREF']}
\t\t.amdhsa_round_robin_scheduling 0
\t\t.amdhsa_exception_fp_ieee_invalid_op 0
\t\t.amdhsa_exception_fp_denorm_src 0
\t\t.amdhsa_exception_fp_ieee_div_zero 0
\t\t.amdhsa_exception_fp_ieee_overflow 0
\t\t.amdhsa_exception_fp_ieee_underflow 0
\t\t.amdhsa_exception_fp_ieee_inexact 0
\t\t.amdhsa_exception_int_div_zero 0
\t.end_amdhsa_kernel
\t.text
\t.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - {{ .address_space: global, .offset: 0, .size: 8, .value_kind: global_buffer }}
      - {{ .address_space: global, .offset: 8, .size: 8, .value_kind: global_buffer }}
      - {{ .address_space: global, .offset: 16, .size: 8, .value_kind: global_buffer }}
      - {{ .address_space: global, .offset: 24, .size: 8, .value_kind: global_buffer }}
      - {{ .address_space: global, .offset: 32, .size: 8, .value_kind: global_buffer }}
      - {{ .address_space: global, .offset: 40, .size: 8, .value_kind: global_buffer }}
      - {{ .address_space: global, .offset: 48, .size: 8, .value_kind: global_buffer }}
      - {{ .offset: 56, .size: 4, .value_kind: by_value }}
      - {{ .offset: 60, .size: 4, .value_kind: by_value }}
      - {{ .offset: 64, .size: 4, .value_kind: by_value }}
      - {{ .offset: 68, .size: 4, .value_kind: by_value }}
      - {{ .offset: 72, .size: 4, .value_kind: by_value }}{PROFARG}
    .group_segment_fixed_size: {LDS_SIZE}
    .kernarg_segment_align: 8
    .kernarg_segment_size: {100 if PROF else (120 if OPT["SPLIT"] else (96 if OPT["PERS"] else 88))}
    .max_flat_workgroup_size: {NW * 32}
    .name:           {KN}
    .private_segment_fixed_size: 0
    .sgpr_count:     108
    .sgpr_spill_count: 0
    .symbol:         {KN}.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     1024
    .vgpr_spill_count: 0
    .wavefront_size: 32
amdhsa.target:   amdgpu12.50-amd-amdhsa-unknown-gfx1250
amdhsa.version:
  - 1
  - 2
...
\t.end_amdgpu_metadata
"""
    exit_block = "\n".join(extra)
    open(path, "w").write(head + body_txt + "\n" + exit_block + "\n" + tail)


if __name__ == "__main__":
    finish(sys.argv[1])
