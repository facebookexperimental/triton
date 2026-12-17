"""One side of the repro: TLX's full_kernel or the hand-scheduled asm kernel, same launch, same inputs.
Usage: bench.py tlx|asm REPS [SHAPE ...]   (no shape: all of common.SHAPES)
Environment: REPRO_GUARD=N (guard bands), REPRO_FLUSH_MB=N (L2 flush before each replay), REPRO_SAVE=dir (save the
eager output for parity_check.py), REPRO_SMOKE=1 (eager call and checks only, no timing).
Prints one '[tlx] {json}' / '[asm] {json}' line per shape."""
import ctypes
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ASM_CO = os.path.join(HERE, "asm_vendor", "fa5_full.co")
ASM_SHA = "6c4b8d30f12f6bf89c5f21f88ccb0bfa8d5c91f20fb4aa43c30660e3f9392129"
Q_BLOCK = 32  # tokens per query block: 256 rows = 32 tokens x 8 query heads of one KV head


class Tlx:
    kernel_name = "full_kernel"

    def __init__(self):
        import triton
        from triton.tlx.ops.kernels.paged_prefill import gfx1250_d128 as m
        self.m = m
        self.info = {"triton": triton.__version__, "module": m.__file__}

    def launch(self, pb):
        # full_kernel over every query block (no split-KV tail launch), as gfx1250_d128.launch() runs it
        m = self.m
        kh = pb["q"].shape[1] // m.GROUP
        nblk = (pb["max_q"] + Q_BLOCK - 1) // Q_BLOCK
        items = pb["sl"].numel() * nblk
        q, kc, vc, bt, out, cu, sl = (pb[k] for k in ("q", "kc", "vc", "bt", "out", "cu", "sl"))

        def run():
            m.full_kernel[(kh, items)](q, kc, vc, bt, out, cu, sl, kc.shape[0], bt.stride(0), nblk, KH=kh, QOFF=0,
                                       waves_per_eu=1, **m._COMPILE)

        return run


def _hip():
    """The HIP runtime torch already loaded (a second copy in the process would not see torch's streams)."""
    torch.cuda.init()
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    raise RuntimeError("libamdhip64 is not loaded")


class Asm:
    kernel_name = "fa_fwd"

    def __init__(self):
        with open(ASM_CO, "rb") as f:
            got = hashlib.sha256(f.read()).hexdigest()
        assert got == ASM_SHA, f"{ASM_CO}: sha256 {got}; run asm_vendor/build_asm.sh"
        self.hip = _hip()
        self.mod, self.fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert self.hip.hipModuleLoad(ctypes.byref(self.mod), ASM_CO.encode()) == 0
        assert self.hip.hipModuleGetFunction(ctypes.byref(self.fn), self.mod, b"fa_fwd") == 0
        self.info = {"code_object_sha256": got}

    def launch(self, pb):
        q, kc, vc, bt, out, cu, sl = (pb[k] for k in ("q", "kc", "vc", "bt", "out", "cu", "sl"))
        assert q.is_contiguous() and kc.is_contiguous() and vc.is_contiguous() and out.is_contiguous()
        assert bt.stride(1) == 1 and kc.shape[1:] == (2, 16, 64, 8) and vc.shape[1:] == (2, 8, 128, 8)
        ns = sl.numel()
        nprog = pb["T"] // Q_BLOCK + ns  # upper bound on query blocks; workgroups past the last block exit
        args = [ctypes.c_void_p(t.data_ptr()) for t in (q, kc, vc, out, cu, sl, bt)]
        args += [ctypes.c_int(v) for v in (bt.stride(0), ns, nprog, 0, 0, q.numel() * 2, bt.numel() * 4, kc.shape[0])]
        params = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        keep = (args, params)

        def run():
            st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            r = self.hip.hipModuleLaunchKernel(self.fn, 2 * nprog, 1, 1, 128, 1, 1, 0, st, params, None)
            assert r == 0 and keep, f"hipModuleLaunchKernel {r}"

        return run


def main():
    side, reps, names = sys.argv[1], int(sys.argv[2]), common.parse_shapes(sys.argv[3:])
    flush_mb = int(os.environ.get("REPRO_FLUSH_MB", "0"))
    save, smoke = os.environ.get("REPRO_SAVE", ""), os.environ.get("REPRO_SMOKE", "0") == "1"
    impl = {"tlx": Tlx, "asm": Asm}[side]()
    for name in names:
        guard = common.Guard()
        pb = common.problem(name, guard)
        common.check_extents(pb)
        fn = impl.launch(pb)
        fn()
        torch.cuda.synchronize()
        out = pb["out"]
        rows, ref = common.ref_rows(pb)
        got = torch.stack([out[t, h].float() for t, h in rows])
        err = round(float((got - ref).abs().max()), 5)
        sha = hashlib.sha256(out.view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]
        rec = dict(side=side, shape=name, T=pb["T"], flush_mb=flush_mb, finite=bool(torch.isfinite(out).all()),
                   guard_bad=guard.check(), ref_max_abs_err=err, out_sha=sha)
        if save:
            os.makedirs(save, exist_ok=True)
            torch.save(out.cpu(), os.path.join(save, f"{name}__{side}.pt"))
        if not smoke:
            keep, us, n = common.time_graph(fn, reps, flush_mb, impl.kernel_name)
            rec.update(kernel_us=us, launches=n, reps=reps)
            del keep
        print(f"[{side}] {json.dumps(rec)}", flush=True)
        assert rec["finite"] and not rec["guard_bad"], rec
        del pb, fn, out
    print(f"[{side}-info] {json.dumps(impl.info)}", flush=True)


if __name__ == "__main__":
    main()
