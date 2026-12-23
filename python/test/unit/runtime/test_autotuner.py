import torch

import triton
import triton.language as tl
import pytest

import pathlib
from triton._internal_testing import is_cuda, is_hip_cdna2, is_rubin
from triton.backends.amd.compiler import HIPBackend
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.runtime import autotuner as _autotuner


def do_bench(kernel_call, quantiles, use_cuda_graph=False):
    if use_cuda_graph:
        return triton.testing.do_bench_cudagraph(kernel_call, quantiles=quantiles)
    return triton.testing.do_bench(kernel_call, quantiles=quantiles, warmup=1, rep=1)


@pytest.mark.parametrize(
    "probe_ms, expected",
    [(0.001, 10000), (0.1, 2500), (1.0, 250), (24.0, 10), (100.0, 2)],
)
def test_entropy_warmup_sample_budget(probe_ms, expected):
    assert _autotuner._entropy_warmup_sample_limit(probe_ms, 250) == expected


@pytest.mark.parametrize(
    "rep_ms, sampling_wall_s, n_sampling_launches, kernel_avg_ms, expected",
    [
        # Wall-clock denominator: 0.06s over 550 sampling launches ~= 0.109ms/iter.
        # The kernel average (0.027ms) must NOT be used here: the old formula
        # sized 100/0.027 = 3703 repeats, overshooting the rep budget ~4x.
        (100, 0.06, 550, 0.027, 916),
        # No sampling launches: fall back to the kernel average.
        (100, 0.0, 0, 0.027, 3703),
        # Non-positive denominator: fixed fallback count.
        (100, 0.0, 10, 0.0, 100),
        # Floor of 10 repeats for slow kernels.
        (100, 2.0, 10, 50.0, 10),
        # Ceiling of 10000 repeats for tiny per-iteration costs (bounds the
        # 2*n_repeat event pre-allocation in _timed_measurement).
        (100, 0.001, 1000, 0.027, 10000),
    ],
)
def test_entropy_repeat_uses_wall_clock_denominator(rep_ms, sampling_wall_s, n_sampling_launches, kernel_avg_ms,
                                                    expected):
    assert (_autotuner._entropy_repeat_count(rep_ms, sampling_wall_s, n_sampling_launches, kernel_avg_ms) == expected)


def test_entropy_sampling_syncs_tail_on_early_convergence(monkeypatch):
    # Fast convergence stops consuming partway through a 50-launch batch, but
    # all 50 launches were issued and count toward the repeat denominator, so
    # the final event must be synchronized before returning: otherwise the
    # caller's wall-clock span excludes the tail's GPU time while the
    # denominator includes it, underestimating per-iteration cost.
    created = []
    synced = []

    class FakeEvent:

        def __init__(self, enable_timing=True):
            created.append(self)

        def record(self):
            pass

        def synchronize(self):
            synced.append(self)

        def elapsed_time(self, other):
            return 0.027

    class FakeCuda:
        Event = FakeEvent

    class FakeTorch:
        cuda = FakeCuda

    monkeypatch.setattr(_autotuner._EntropyCriterion, "is_finished", lambda self: self.total_samples >= 20)

    counter, avg_ms, launched = _autotuner._entropy_sampling(lambda: None, lambda: None, FakeTorch)

    assert counter == 20
    assert launched == 50
    assert avg_ms == pytest.approx(0.027)
    # 20 in-loop syncs plus the final tail event; the skipped middle events
    # need no sync since the last event orders the whole batch on the stream.
    assert len(synced) == 21
    assert synced[-1] is created[-1]


def test_cpu_backend_skips_cuda_entropy_benchmark(monkeypatch, fresh_knobs):
    expected = [1.0, 0.5, 1.5]
    calls = []

    def fixed_benchmarker(kernel_call, **kwargs):
        calls.append(kwargs)
        return expected

    class FakeCPUDriver:
        is_cpu_backend = True

        def get_benchmarker(self):
            return fixed_benchmarker

        def get_empty_cache_for_benchmark(self):
            raise AssertionError("CPU autotuning must not use the CUDA entropy benchmarker")

    monkeypatch.setattr(_autotuner.driver, "_active", FakeCPUDriver())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fresh_knobs.autotuning.use_entropy = True

    autotuner = object.__new__(_autotuner.Autotuner)
    autotuner._do_bench = None
    result = autotuner.do_bench(lambda: None, quantiles=(0.5, 0.2, 0.8))

    assert result == expected
    assert len(calls) == 1


def test_config_backend_options():
    default_config = triton.Config(kwargs={})
    tree_config = triton.Config(kwargs={}, enable_tree_reduction=True)
    linear_config = triton.Config(kwargs={}, enable_tree_reduction=False)
    dependent_two_cta_config = triton.Config(kwargs={}, allowDependentTwoCTA=True)
    packed_i32_config = triton.Config(kwargs={}, enable_nvptx_v2i32=True)
    split_ds_config = triton.Config(kwargs={}, combine_ds_read_b64=False)
    combined_ds_config = triton.Config(kwargs={}, combine_ds_read_b64=True)

    assert "enable_tree_reduction" not in default_config.all_kwargs()
    assert "enable_nvptx_v2i32" not in default_config.all_kwargs()
    assert tree_config.all_kwargs()["enable_tree_reduction"] is True
    assert linear_config.all_kwargs()["enable_tree_reduction"] is False
    assert "allowDependentTwoCTA" not in default_config.all_kwargs()
    assert dependent_two_cta_config.all_kwargs()["allowDependentTwoCTA"] is True
    assert packed_i32_config.all_kwargs()["enable_nvptx_v2i32"] is True
    assert "combine_ds_read_b64" not in default_config.all_kwargs()
    assert split_ds_config.all_kwargs()["combine_ds_read_b64"] is False
    assert combined_ds_config.all_kwargs()["combine_ds_read_b64"] is True
    # Configs that differ only in this option must not collapse in the autotuner.
    assert len({default_config, split_ds_config, combined_ds_config}) == 3

    amd_backend = HIPBackend(GPUTarget("hip", "gfx942", 64))
    assert amd_backend.parse_options(default_config.all_kwargs()).enable_tree_reduction is False
    assert amd_backend.parse_options(packed_i32_config.all_kwargs()).enable_nvptx_v2i32 is True
    assert amd_backend.parse_options(tree_config.all_kwargs()).enable_tree_reduction is True
    assert amd_backend.parse_options(linear_config.all_kwargs()).enable_tree_reduction is False
    assert amd_backend.parse_options(default_config.all_kwargs()).combine_ds_read_b64 is None
    assert amd_backend.parse_options(split_ds_config.all_kwargs()).combine_ds_read_b64 is False
    assert amd_backend.parse_options(combined_ds_config.all_kwargs()).combine_ds_read_b64 is True

    h100_backend = CUDABackend(GPUTarget("cuda", 90, 32))
    blackwell_backend = CUDABackend(GPUTarget("cuda", 100, 32))
    assert h100_backend.parse_options(default_config.all_kwargs()).enable_tree_reduction is True
    assert blackwell_backend.parse_options(default_config.all_kwargs()).enable_tree_reduction is False
    assert h100_backend.parse_options(linear_config.all_kwargs()).enable_tree_reduction is False
    assert blackwell_backend.parse_options(tree_config.all_kwargs()).enable_tree_reduction is True
    assert blackwell_backend.parse_options(dependent_two_cta_config.all_kwargs()).allowDependentTwoCTA is True
    assert blackwell_backend.parse_options(default_config.all_kwargs()).enable_nvptx_v2i32 is False
    assert blackwell_backend.parse_options(packed_i32_config.all_kwargs()).enable_nvptx_v2i32 is True
    assert blackwell_backend.parse_options(split_ds_config.all_kwargs()).combine_ds_read_b64 is False


def test_c_cache_fallback_forwards_autotune_config_options():

    class Param:
        is_constexpr = False

    class FakeJITFunction:
        c_cache = True
        arg_names = ["x"]
        params = [Param()]

        def __init__(self):
            self.run_kwargs = None

        def _get_jit_cache_proxy(self, grid):
            return None

        def run(self, *args, **kwargs):
            self.run_kwargs = kwargs
            return "fallback"

    fn = FakeJITFunction()
    autotuner = object.__new__(_autotuner.Autotuner)
    autotuner.fn = fn
    autotuner.keys = []
    autotuner._fc_seeded = {None}
    autotuner._last_key = None
    config = triton.Config({}, num_warps=4, num_stages=2)

    result = autotuner._try_fast_path((object(), ), {"grid": (1, )}, config)

    assert result == "fallback"
    assert fn.run_kwargs["num_warps"] == 4
    assert fn.run_kwargs["num_stages"] == 2


@pytest.mark.parametrize('use_cuda_graph', [False, True])
def test_kwargs(use_cuda_graph: bool, device: str):
    if use_cuda_graph and not torch.cuda.is_available():
        pytest.xfail("CUDA is not available")

    M, N = 1024, 16
    src = torch.randn(M * N, device=device)
    dst = torch.empty(M * N, device=device)

    configs = [triton.Config(kwargs={'BLOCK_SIZE_M': 32}), triton.Config(kwargs={'BLOCK_SIZE_M': 128})]

    @triton.autotune(configs=configs, key=["M"],
                     do_bench=lambda kernel, quantiles: do_bench(kernel, quantiles, use_cuda_graph))
    @triton.jit
    def _kernel(dst, src, stride_m: tl.constexpr, M, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_M: tl.constexpr):
        offsets_m = tl.program_id(0) * stride_m + tl.arange(0, BLOCK_SIZE_M)
        offsets_n = tl.arange(0, BLOCK_SIZE_N)
        x = tl.load(src + offsets_m[:, None] * BLOCK_SIZE_N + offsets_n[None, :])
        tl.store(dst + offsets_m[:, None] * BLOCK_SIZE_N + offsets_n[None, :], x)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE_M']), )
    _kernel[grid](dst, src, N, M, N)
    # the key word args could be in arbitrary order.
    _kernel[grid](dst=dst, src=src, M=M // 2, stride_m=N, BLOCK_SIZE_N=N)
    assert len(_kernel.cache) == 2


def test_no_do_bench(device: str):
    M, N = 1024, 16
    src = torch.randn(M * N, device=device)
    dst = torch.empty(M * N, device=device)

    configs = [triton.Config(kwargs={'BLOCK_SIZE_M': 32}), triton.Config(kwargs={'BLOCK_SIZE_M': 128})]

    @triton.autotune(configs=configs, key=["M"])
    @triton.jit
    def _kernel(dst, src, stride_m: tl.constexpr, M, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_M: tl.constexpr):
        offsets_m = tl.program_id(0) * stride_m + tl.arange(0, BLOCK_SIZE_M)
        offsets_n = tl.arange(0, BLOCK_SIZE_N)
        x = tl.load(src + offsets_m[:, None] * BLOCK_SIZE_N + offsets_n[None, :])
        tl.store(dst + offsets_m[:, None] * BLOCK_SIZE_N + offsets_n[None, :], x)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE_M']), )
    _kernel[grid](dst, src, N, M, N)
    assert len(_kernel.cache) == 1


def test_select_config_override_is_launched_on_every_call(device: str):
    # The override picks the config with VALUE == 2 whatever the timings say;
    # the C dispatch proxy must keep launching it after the tuning call.

    class _PickValueTwo(_autotuner.Autotuner):

        def select_config(self, timings, args, kwargs):
            return next(c for c in timings if c.kwargs["VALUE"] == 2)

    @triton.jit
    def _kernel(dst, N, VALUE: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        tl.store(dst + offsets, tl.full([BLOCK], VALUE, tl.int32), mask=offsets < N)

    configs = [triton.Config(kwargs={"VALUE": v}) for v in (1, 2, 3)]
    kernel = _PickValueTwo(_kernel, _kernel.arg_names, configs, ["N"], None, None,
                           do_bench=lambda kernel_call, quantiles: do_bench(kernel_call, quantiles))
    N = 64
    for _ in range(3):
        dst = torch.zeros(N, dtype=torch.int32, device=device)
        kernel[(1, )](dst, N, BLOCK=N)
        assert torch.all(dst == 2)


def test_select_config_override_survives_disk_cache(device: str, monkeypatch, tmp_path: pathlib.Path):
    # The first-pass timings make VALUE == 1 the fastest; the override picks VALUE == 2. A later
    # autotuner that hits the disk cache, without the override and without benchmarking, must
    # launch the override's pick.
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))

    class _PickValueTwo(_autotuner.Autotuner):

        def select_config(self, timings, args, kwargs):
            return next(c for c in timings if c.kwargs["VALUE"] == 2)

    @triton.jit
    def _kernel(dst, N, VALUE: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        tl.store(dst + offsets, tl.full([BLOCK], VALUE, tl.int32), mask=offsets < N)

    configs = [triton.Config(kwargs={"VALUE": v}) for v in (1, 2, 3)]
    fake_ms = iter([1.0, 2.0, 3.0])

    def first_pass_bench(kernel_call, quantiles):
        kernel_call()
        ms = next(fake_ms)
        return [ms, ms, ms]

    def no_bench(kernel_call, quantiles):
        raise AssertionError("a disk-cache hit must not benchmark")

    N = 64
    for tuner_cls, bench in ((_PickValueTwo, first_pass_bench), (_autotuner.Autotuner, no_bench)):
        kernel = tuner_cls(_kernel, _kernel.arg_names, configs, ["N"], None, None, do_bench=bench, cache_results=True)
        dst = torch.zeros(N, dtype=torch.int32, device=device)
        kernel[(1, )](dst, N, BLOCK=N)
        assert torch.all(dst == 2)


@pytest.mark.parametrize('pass_kwargs_to_kernel', [False, True])
def test_restore(pass_kwargs_to_kernel, device):
    N = 1024
    src = torch.zeros(N, device=device)

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]

    @triton.autotune(configs=configs, key=['N'], restore_value=['src'], do_bench=do_bench)
    @triton.jit
    def _kernel(src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N) + 1
        tl.store(src + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    if pass_kwargs_to_kernel:
        _kernel[grid](src=src, N=N)
    else:
        _kernel[grid](src, N)
    triton.testing.assert_close(src, torch.ones_like(src))


@pytest.mark.parametrize('src_is_none', [False, True])
@pytest.mark.parametrize('pass_kwargs_to_kernel', [False, True])
def test_reset_to_zero(pass_kwargs_to_kernel, src_is_none, device):
    # Kernels often take optional tensor args (e.g. an extra buffer used only
    # when a constexpr flag is set), and idiomatically pass None when the arg
    # is unused. Such an arg may still be listed for reset_to_zero because some
    # call sites do mutate it. The autotuner's default pre-hook must skip None.
    N = 1024
    dst = torch.full((N, ), 2.0, device=device)
    src = None if src_is_none else dst

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]

    @triton.autotune(configs=configs, key=['N'], reset_to_zero=['src'], do_bench=do_bench)
    @triton.jit
    def _kernel(src, dst, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        if src is not None:
            tl.store(src + offsets, tl.full([BLOCK_SIZE], 1, dtype=src.dtype.element_ty), mask=mask)
        else:
            tl.store(dst + offsets, tl.full([BLOCK_SIZE], 1, dtype=dst.dtype.element_ty), mask=mask)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    if pass_kwargs_to_kernel:
        _kernel[grid](src=src, dst=dst, N=N)
    else:
        _kernel[grid](src, dst, N)
    triton.testing.assert_close(dst, torch.ones_like(dst))


@pytest.mark.parametrize('pass_kwargs_to_kernel', [False, True])
def test_restore_with_none(pass_kwargs_to_kernel, device):
    # Kernels often take optional tensor args (e.g. an extra buffer used only
    # when a constexpr flag is set), and idiomatically pass None when the arg
    # is unused. Such an arg may still be listed in restore_value because some
    # call sites do mutate it. The autotuner's default pre/post hooks must
    # skip None entries instead of crashing with
    # "AttributeError: 'NoneType' object has no attribute 'clone'".
    N = 1024
    src = None
    dst = torch.full((N, ), 2.0, device=device)

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]

    @triton.autotune(configs=configs, key=['N'], restore_value=['src'], do_bench=do_bench)
    @triton.jit
    def _kernel(src, dst, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        if src is not None:
            tl.store(src + offsets, tl.full([BLOCK_SIZE], 1, dtype=src.dtype.element_ty), mask=mask)
        else:
            tl.store(dst + offsets, tl.full([BLOCK_SIZE], 1, dtype=dst.dtype.element_ty), mask=mask)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    if pass_kwargs_to_kernel:
        _kernel[grid](src=src, dst=dst, N=N)
    else:
        _kernel[grid](src, dst, N)
    triton.testing.assert_close(dst, torch.ones_like(dst))


@pytest.mark.skipif(is_hip_cdna2(), reason="Hit LLVM assertion in splitLiveThroughBlock")
def test_hooks(device):
    # Autotuner's pre- and post- hooks should be called the same number of times
    N = 4096
    src = torch.zeros(N, device=device)

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 4096}), triton.Config(kwargs={'BLOCK_SIZE': 32})]

    values = {"counter": 0, "has_exception": False}

    def _pre_hook(*args, **kwargs):
        values["counter"] += 1

    def _post_hook(*args, exception):
        values["counter"] -= 1
        if exception is not None:
            values["has_exception"] = True
        assert values["counter"] == 0

    @triton.autotune(configs=configs, key=['N'], do_bench=do_bench, pre_hook=_pre_hook, post_hook=_post_hook)
    @triton.heuristics({"N_STAGES": lambda nargs: 64 if nargs['N'] == 4096 else 4})
    @triton.jit
    def _kernel(src, N, N_STAGES: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        offsets = tl.arange(0, BLOCK_SIZE)
        max_iters = tl.cdiv(N, BLOCK_SIZE)
        for _ in tl.range(max_iters, num_stages=N_STAGES):
            x = tl.load(src + offsets, mask=offsets < N)
            tl.store(src + offsets, x, mask=offsets < N)
            offsets += BLOCK_SIZE

    _kernel[(1, )](src, N)

    # On NVIDIA GPUs:
    # This will cause out of resources when N_STAGES = 64
    # shared memory bytes = N_STAGES * BLOCK_SIZE * sizeof(float)
    # On AMD GPUs:
    # `num_stages` is a fixed value of 2, so it won't cause out of resources
    if triton.runtime.driver.active.get_current_target().is_cuda_backend():
        assert values["has_exception"] is True
    else:
        assert values["has_exception"] is False


@pytest.mark.parametrize('with_perf_model', [False, True])
def test_prune_configs(with_perf_model: bool, device: str):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)
    records = {}

    def early_config_prune(configs, named_args, **kwargs):
        records['run_early_config_prune'] = True
        if "N" in kwargs and kwargs["N"] == 1024:
            records['capture_kwargs'] = True
        if "dst" in named_args and "src" in named_args and len(named_args) == 2:
            records['capture_named_args'] = True
        return [configs[0]]

    def perf_model(*args, **kwargs):
        records['run_perf_model'] = True
        return kwargs['BLOCK_SIZE']

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]

    if with_perf_model:
        prune_configs_by = {'perf_model': perf_model, 'top_k': 1}
    else:
        prune_configs_by = {'early_config_prune': early_config_prune}

    @triton.autotune(configs=configs, key=['N'], prune_configs_by=prune_configs_by, do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)
    torch.testing.assert_close(src, dst)
    if with_perf_model:
        assert len(records) == 1
        assert records['run_perf_model']
    else:
        assert len(records) == 3
        assert records['run_early_config_prune']
        assert records['capture_kwargs']
        assert records['capture_named_args']


def test_prune_configs_fractional_top_k_keeps_one(device: str):
    # A fractional top_k that rounds down to zero for a small config set must
    # still keep one config instead of pruning them all and crashing the later
    # min() on an empty set: here int(2 * 0.3) == 0.
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    def perf_model(*args, **kwargs):
        return kwargs['BLOCK_SIZE']

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]
    prune_configs_by = {'perf_model': perf_model, 'top_k': 0.3}

    @triton.autotune(configs=configs, key=['N'], prune_configs_by=prune_configs_by, do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)
    torch.testing.assert_close(src, dst)


def test_prune_configs_fractional_top_k_after_early_prune():
    configs = [triton.Config(kwargs={'BLOCK_SIZE': block_size}) for block_size in range(1, 11)]
    estimated = []
    launched = []
    benchmarked = []

    class Kernel:

        def __init__(self):
            self.fn = lambda: None

        def run(self, **kwargs):
            launched.append(kwargs['BLOCK_SIZE'])

    def do_bench(kernel_call, quantiles):
        kernel_call()
        benchmarked.append(launched[-1])
        return [launched[-1]] * 3

    def early_config_prune(configs, named_args, **kwargs):
        return configs[:6]

    def perf_model(*args, **kwargs):
        estimated.append(kwargs['BLOCK_SIZE'])
        return kwargs['BLOCK_SIZE']

    tuner = triton.runtime.Autotuner(
        Kernel(),
        arg_names=[],
        configs=configs,
        key=[],
        reset_to_zero=None,
        restore_value=None,
        do_bench=do_bench,
        prune_configs_by={
            'early_config_prune': early_config_prune,
            'perf_model': perf_model,
            'top_k': 0.5,
        },
    )

    tuner.run()

    assert estimated == list(range(1, 7))
    assert benchmarked == [1, 2, 3]


def test_unknown_key_name_is_rejected():
    # `key` is documented as a list of argument names. An unknown name used to be
    # dropped from the tuning key by run(), so the kernel tuned once and then reused
    # that config no matter how the real argument changed.
    class Kernel:

        def __init__(self):
            self.fn = lambda: None

        def run(self, **kwargs):
            pass

    for param in ("key", "reset_to_zero", "restore_value"):
        with pytest.raises(ValueError, match="not kernel arguments"):
            triton.runtime.Autotuner(
                Kernel(),
                arg_names=["n"],
                configs=[triton.Config(kwargs={"BLOCK_SIZE": 32})],
                key=["N"] if param == "key" else [],
                reset_to_zero=["N"] if param == "reset_to_zero" else None,
                restore_value=["N"] if param == "restore_value" else None,
            )


def test_restore_value_with_user_pre_hook():
    # A user-supplied pre_hook replaces the default one that populates restore_copies,
    # but the default post_hook that reads it stays installed, so running the autotuner
    # used to raise AttributeError instead of benchmarking.
    launched = []

    class Kernel:

        def __init__(self):
            self.fn = lambda: None

        def run(self, **kwargs):
            launched.append(kwargs["BLOCK_SIZE"])

    def do_bench(kernel_call, quantiles):
        kernel_call()
        return [1.0, 1.0, 1.0]

    tuner = triton.runtime.Autotuner(
        Kernel(),
        arg_names=["x"],
        configs=[triton.Config(kwargs={"BLOCK_SIZE": 32}),
                 triton.Config(kwargs={"BLOCK_SIZE": 64})],
        key=[],
        reset_to_zero=None,
        restore_value=["x"],
        pre_hook=lambda kwargs, reset_only=False: None,
        do_bench=do_bench,
    )

    tuner.run(x=None)

    # Both configs get benchmarked, then the winner is launched for real.
    assert launched[:2] == [32, 64]


def test_config_ir_override_changes_disk_cache_key():
    # Autotuner derives persisted result-cache keys from Config.__str__().
    first = triton.Config(kwargs={"BLOCK_SIZE": 32}, ir_override="first.ttir")
    second = triton.Config(kwargs={"BLOCK_SIZE": 32}, ir_override="second.ttir")

    assert str(first) != str(second)


@pytest.mark.parametrize("prune_kind", ["early_config_prune", "perf_model"])
def test_pruned_single_config_skips_benchmark(prune_kind: str, device: str, fresh_knobs):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)
    records = {}
    captured = []
    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]
    fresh_knobs.autotuning.print = True
    fresh_knobs.autotuning.listener = lambda **kwargs: captured.append(kwargs)

    def do_not_bench(kernel_call, quantiles):
        records['run_do_bench'] = True
        raise AssertionError("autotune benchmark should be skipped for a single pruned config")

    if prune_kind == "early_config_prune":

        def early_config_prune(configs, named_args, **kwargs):
            records['run_early_config_prune'] = True
            return [configs[1]]

        prune_configs_by = {'early_config_prune': early_config_prune}
    else:

        def perf_model(*args, **kwargs):
            records['run_perf_model'] = True
            return 0 if kwargs['BLOCK_SIZE'] == 128 else 1

        prune_configs_by = {'perf_model': perf_model, 'top_k': 1}

    @triton.autotune(configs=configs, key=['N'], prune_configs_by=prune_configs_by, do_bench=do_not_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)
    torch.testing.assert_close(src, dst)
    assert _kernel.best_config == configs[1]
    assert 'run_do_bench' not in records
    assert captured == []


def test_pruned_single_config_preserves_ir_pruning(device: str):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)
    records = {}
    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]

    def early_config_prune(configs, named_args, **kwargs):
        return [configs[1]]

    def ir_config_prune(config, asm, metadata):
        records['run_ir_config_prune'] = True
        return True

    def record_bench(kernel_call, quantiles):
        records['run_do_bench'] = True
        return do_bench(kernel_call, quantiles)

    prune_configs_by = {
        'early_config_prune': early_config_prune,
        'ir_config_prune': ir_config_prune,
    }

    @triton.autotune(configs=configs, key=['N'], prune_configs_by=prune_configs_by, do_bench=record_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)
    torch.testing.assert_close(src, dst)
    assert _kernel.best_config == configs[1]
    assert records == {'run_do_bench': True, 'run_ir_config_prune': True}


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] < 9,
                    reason="Requires compute capability >= 9 for NV")
def test_override_ttir(device, tmp_path: pathlib.Path):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    ir_src = r"""
module {
  tt.func public @_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+01> : tensor<32xf32>
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %3 = tt.splat %1 : i32 -> tensor<32xi32>
    %4 = arith.addi %3, %2 : tensor<32xi32>
    %5 = tt.splat %arg2 : i32 -> tensor<32xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<32xi32>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    %9 = tt.load %8, %6 : tensor<32x!tt.ptr<f32>>
    %10 = arith.mulf %9, %cst : tensor<32xf32>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %12 = tt.addptr %11, %4 : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    tt.store %12, %10, %6 : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}
    """
    temp_file = tmp_path / "test_override.ttir"
    temp_file.write_text(ir_src)

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32, 'ir_override': str(temp_file)})]

    @triton.autotune(configs=configs, key=['N'], do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)

    # Change the behavior of kernel by overriding PTX
    torch.testing.assert_close(src * 10, dst)


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] < 9,
                    reason="Requires compute capability >= 9 for NV")
def test_override_ttgir(device, tmp_path: pathlib.Path):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    ir_src = r"""
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:90", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @_kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i32 {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<1.000000e+01> : tensor<32xf32, #blocked>
    %c32_i32 = arith.constant 32 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c32_i32 : i32
    %2 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<32xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<32xi32, #blocked>
    %5 = tt.splat %arg2 : i32 -> tensor<32xi32, #blocked>
    %6 = arith.cmpi slt, %4, %5 : tensor<32xi32, #blocked>
    %7 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %7, %4 : tensor<32x!tt.ptr<f32>, #blocked>, tensor<32xi32, #blocked>
    %9 = tt.load %8, %6 : tensor<32x!tt.ptr<f32>, #blocked>
    %10 = arith.mulf %9, %cst : tensor<32xf32, #blocked>
    %11 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>, #blocked>
    %12 = tt.addptr %11, %4 : tensor<32x!tt.ptr<f32>, #blocked>, tensor<32xi32, #blocked>
    tt.store %12, %10, %6 : tensor<32x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
    """
    temp_file = tmp_path / "test_override.ttgir"
    temp_file.write_text(ir_src)

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32, 'ir_override': str(temp_file)})]

    @triton.autotune(configs=configs, key=['N'], do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)

    # Change the behavior of kernel by overriding PTX
    torch.testing.assert_close(src * 10, dst)


@pytest.mark.skipif(not is_cuda() or torch.cuda.get_device_capability()[0] != 9,
                    reason="PTX file in this unit test is only for SM90")
def test_override_ptx(device, tmp_path: pathlib.Path):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    ir_src = r"""
//
// Generated by LLVM NVPTX Back-End
//

.version 8.7
.target sm_90a
.address_size 64

	// .globl	_kernel                 // -- Begin function _kernel
                                        // @_kernel
.visible .entry _kernel(
	.param .u64 .ptr .global .align 1 _kernel_param_0,
	.param .u64 .ptr .global .align 1 _kernel_param_1,
	.param .u32 _kernel_param_2,
	.param .u64 .ptr .global .align 1 _kernel_param_3
)
.reqntid 128
{
	.reg .pred 	%p<4>;
	.reg .b32 	%r<10>;
	.reg .b32 	%f<3>;
	.reg .b64 	%rd<6>;
	.loc	1 180 0
$L__func_begin0:
	.loc	1 180 0

// %bb.0:
	ld.param.u64 	%rd3, [_kernel_param_0];
	ld.param.u64 	%rd4, [_kernel_param_1];
$L__tmp0:
	.loc	1 181 28
	mov.u32 	%r3, %ctaid.x;
	.loc	1 181 33
	shl.b32 	%r4, %r3, 5;
	ld.param.u32 	%r5, [_kernel_param_2];
	.loc	1 181 59
	mov.u32 	%r6, %tid.x;
	and.b32  	%r7, %r6, 31;
	.loc	1 181 46
	or.b32  	%r8, %r4, %r7;
	.loc	1 182 46
	setp.lt.s32 	%p1, %r8, %r5;
	.loc	1 182 22
	mul.wide.s32 	%rd5, %r8, 4;
	add.s64 	%rd1, %rd4, %rd5;
	.loc	1 182 16
	// begin inline asm
	mov.u32 %r1, 0x0;
	@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];
	// end inline asm
	mov.b32 	%f1, %r1;
	.loc	1 183 12
	mul.f32 	%f2, %f1, 0f41200000;
	.loc	1 184 19
	add.s64 	%rd2, %rd3, %rd5;
	.loc	1 184 28
	and.b32  	%r9, %r6, 96;
	setp.eq.s32 	%p3, %r9, 0;
	mov.b32 	%r2, %f2;
	and.pred  	%p2, %p3, %p1;
	// begin inline asm
	@%p2 st.global.b32 [ %rd2 + 0 ], { %r2 };
	// end inline asm
	.loc	1 184 4
	ret;
$L__tmp1:
$L__func_end0:
                                        // -- End function
}
    """
    temp_file = tmp_path / "test_override.ptx"
    temp_file.write_text(ir_src)

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32, 'ir_override': str(temp_file)})]

    @triton.autotune(configs=configs, key=['N'], do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        x = x * 10
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)

    # Change the behavior of kernel by overriding PTX
    torch.testing.assert_close(src * 10, dst)


def test_exceed_tmem(device):
    if not torch.cuda.is_available() or not torch.cuda.get_device_capability()[0] == 10:
        pytest.skip("Test requires tensor memory.")
    N = 512
    dst = torch.empty((N, ), device=device, dtype=torch.float32)
    configs = [triton.Config(kwargs={'BLOCK_SIZE': 128}), triton.Config(kwargs={'BLOCK_SIZE': 32})]
    exception_out_of_resource = None

    def _post_hook(*args, exception):
        nonlocal exception_out_of_resource
        if exception is not None:
            exception_out_of_resource = exception

    @triton.autotune(configs=configs, key=[], do_bench=do_bench, pre_hook=None, post_hook=_post_hook)
    @triton.jit
    def dot_kernel(dst, BLOCK_SIZE: tl.constexpr):
        a = tl.full((BLOCK_SIZE, BLOCK_SIZE), 0.0, tl.float16)
        b = tl.full((BLOCK_SIZE, BLOCK_SIZE), 0.0, tl.float16)
        c0 = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
        c1 = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
        c2 = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
        c3 = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
        c4 = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
        for i in range(0, 100):
            c0 = tl.dot(a, b, c0)
            c1 = tl.dot(a, b, c1)
            c2 = tl.dot(a, b, c2)
            c3 = tl.dot(a, b, c3)
            c4 = tl.dot(a, b, c4)
        c = c4 + c3 + c2 + c1 + c0
        c = c.reshape([BLOCK_SIZE * BLOCK_SIZE])
        tl.store(dst + tl.arange(0, BLOCK_SIZE * BLOCK_SIZE), c)

    dot_kernel[(1, )](dst)
    tmem_size = 576 if is_rubin() else 512
    assert exception_out_of_resource is not None and str(
        exception_out_of_resource
    ) == f"out of resource: tensor memory, Required: 640, Hardware limit: {tmem_size}. Reducing block sizes or `num_stages` may help."


def test_exceed_threads(device):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    x = torch.empty(1024, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    output = torch.empty_like(x)

    configs = [
        triton.Config({}, num_warps=128),
        triton.Config({}, num_warps=4),
    ]

    exception_out_of_resource = None

    def _post_hook(*args, exception):
        nonlocal exception_out_of_resource
        if exception is not None:
            exception_out_of_resource = exception

    @triton.autotune(configs=configs, key=['BLOCK_SIZE'], do_bench=do_bench, post_hook=_post_hook)
    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)

    def grid(meta):
        return (triton.cdiv(x.numel(), meta['BLOCK_SIZE']), )

    add_kernel[grid](x, y, output, x.numel(), BLOCK_SIZE=128)

    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    assert exception_out_of_resource is not None and f"out of resource: threads, Required: {128 * warp_size}" in str(
        exception_out_of_resource)


def test_prune_all_configs(device):
    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    def early_config_prune(configs, named_args, **kwargs):
        return []

    configs = [triton.Config(kwargs={'BLOCK_SIZE': 32}), triton.Config(kwargs={'BLOCK_SIZE': 128})]

    prune_configs_by = {'early_config_prune': early_config_prune}

    @triton.autotune(configs=configs, key=['N'], prune_configs_by=prune_configs_by)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    try:
        _kernel[grid](dst, src, N=N)
        pytest.fail("Expected exception was not thrown.")
    except triton.TritonError as e:
        assert (
            e is not None and str(e) ==
            "Autotuner error: No valid autotuner configs after pruning. `early_config_prune` should return at least one config."
        )


def test_autotune_dump_dir_structure(device, monkeypatch, tmp_path):
    """Test that IR dumps during autotuning use a common base directory with readable config subdirs."""

    # Set up environment for IR dumping during autotuning
    dump_dir = tmp_path / "triton_dump"
    dump_dir.mkdir()
    monkeypatch.setenv("TRITON_KERNEL_DUMP", "1")
    monkeypatch.setenv("TRITON_PRINT_AUTOTUNING", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton_cache"))
    monkeypatch.setenv("TRITON_DUMP_DIR", str(dump_dir))

    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    configs = [
        triton.Config(kwargs={'BLOCK_SIZE': 32}, num_warps=4, num_stages=2),
        triton.Config(kwargs={'BLOCK_SIZE': 64}, num_warps=4, num_stages=2),
    ]

    @triton.autotune(configs=configs, key=['N'], do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
    _kernel[grid](dst, src, N=N)

    # Verify dump directory structure
    # Should have exactly one base hash directory for this kernel. Other kernels compiled
    # in the same process (e.g. the internal _read_flush_kernel used by do_bench) dump
    # their own base directories, so select the one holding this kernel's configs.
    base_dirs = [d for d in dump_dir.iterdir() if any("BLOCK_SIZE_" in sub.name for sub in d.iterdir())]
    assert len(base_dirs) == 1, f"Expected 1 base directory, got {len(base_dirs)}: {base_dirs}"

    # Should have subdirectories for each config with readable names
    config_dirs = list(base_dirs[0].iterdir())
    assert len(config_dirs) == 2, f"Expected 2 config subdirectories, got {len(config_dirs)}: {config_dirs}"

    # Config subdirectory names should contain block size info
    config_names = [d.name for d in config_dirs]
    assert any("B_32" in name or "BLOCK_SIZE_32" in name for name in config_names), \
        f"Expected config with BLOCK_SIZE=32, got {config_names}"
    assert any("B_64" in name or "BLOCK_SIZE_64" in name for name in config_names), \
        f"Expected config with BLOCK_SIZE=64, got {config_names}"

    # All config subdirs should contain warps/stages/ctas info
    for name in config_names:
        assert "warps4" in name, f"Expected warps info in {name}"
        assert "stages2" in name, f"Expected stages info in {name}"
        assert "ctas1" in name, f"Expected ctas info in {name}"


def test_dump_best_config_ir(device, tmp_path):
    """Test TRITON_KERNEL_DUMP_BEST_CONFIG only dumps IR for best autotuned config."""
    import os
    from triton import knobs

    N = 1024
    src = torch.randn(N, device=device)
    dst = torch.empty(N, device=device)

    configs = [
        triton.Config(kwargs={'BLOCK_SIZE': 32}, num_warps=4, num_stages=2),
        triton.Config(kwargs={'BLOCK_SIZE': 64}, num_warps=4, num_stages=2),
    ]

    @triton.autotune(configs=configs, key=['N'], do_bench=do_bench)
    @triton.jit
    def _kernel(dst, src, N, BLOCK_SIZE: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(src + offsets, mask=offsets < N)
        tl.store(dst + offsets, x, mask=offsets < N)

    dump_dir = str(tmp_path / "dump")
    os.makedirs(dump_dir, exist_ok=True)

    # Save original knob values
    original_dump_best = knobs.autotuning.dump_best_config_ir
    original_dump_ir = knobs.compilation.dump_ir
    original_dump_dir = knobs.cache.dump_dir

    try:
        # Enable dumping for best config only
        knobs.autotuning.dump_best_config_ir = True
        knobs.compilation.dump_ir = False  # Should be off initially
        knobs.cache.dump_dir = dump_dir

        grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), )
        _kernel[grid](dst, src, N=N)

        # Verify that IR was dumped (dump_dir should contain files)
        ttir_files = list(tmp_path.glob("dump/**/*.ttir"))
        ttgir_files = list(tmp_path.glob("dump/**/*.ttgir"))
        assert len(ttir_files) > 0 or len(ttgir_files) > 0, (
            f"Expected IR files to be dumped in {dump_dir}, but found none")

        # Verify that only ONE config's IR was dumped (not all configs)
        # Each config would have its own hash directory, so we check
        # that there's only one hash directory with IR files
        hash_dirs = [d for d in (tmp_path / "dump").iterdir() if d.is_dir()]
        assert len(hash_dirs) == 1, f"Expected IR for only 1 config (best), but found {len(hash_dirs)} config(s)"

        # Verify correctness
        triton.testing.assert_close(dst, src)

    finally:
        # Restore original knob values
        knobs.autotuning.dump_best_config_ir = original_dump_best
        knobs.compilation.dump_ir = original_dump_ir
        knobs.cache.dump_dir = original_dump_dir


# --- NPOT autotuner: wave-quant candidate generation + bench-path prune gating ---


def test_wave_efficiency_and_pre_check():
    # Full waves -> 1.0; just over a boundary -> a near-empty trailing wave.
    assert _autotuner._wave_efficiency(64, 64) == 1.0
    assert _autotuner._wave_efficiency(65, 64) < 0.55
    # A cleanly-tiling pow2 shape yields no NPOT candidates (no autotune tax on POT shapes).
    assert _autotuner._wave_quant_npot_candidates(128, 128, 1024, 1024, 64) == []
    # A single-wave shape cannot be improved by re-tiling -> none, even when it underfills the wave.
    assert _autotuner._wave_quant_npot_candidates(128, 128, 100, 100, 64) == []


def test_wave_quant_candidates_target_bad_tail():
    # 9x8 = 72 tiles over 64 units -> 2 waves, ~0.56 efficiency: a real wave-quant tail.
    M, N, U = 1152, 1024, 64
    cands = _autotuner._wave_quant_npot_candidates(128, 128, M, N, U)
    assert cands, "expected NPOT candidates for a bad wave tail"
    pow2_tiles = _autotuner._cdiv(M, 128) * _autotuner._cdiv(N, 128)
    pow2_waves = _autotuner._cdiv(pow2_tiles, U)
    pow2_eff = _autotuner._wave_efficiency(pow2_tiles, U)
    for bm, bn in cands:
        assert bm % 16 == 0 and bn % 16 == 0  # legal-snapped
        tiles = _autotuner._cdiv(M, bm) * _autotuner._cdiv(N, bn)
        waves = _autotuner._cdiv(tiles, U)
        eff = _autotuner._wave_efficiency(tiles, U)
        # every candidate strictly improves on (fewer waves, then higher efficiency)
        assert waves < pow2_waves or (waves == pow2_waves and eff > pow2_eff)


def test_generate_wave_quant_candidates_appends_npot_and_noop():
    base = triton.Config(kwargs={'BLOCK_M': 128, 'BLOCK_N': 128})
    prev = triton.knobs.language.allow_npot
    try:
        triton.knobs.language.allow_npot = True
        # Clean shape -> unchanged (no tax). Unknown shape / no SMs -> no-op.
        assert _autotuner._generate_wave_quant_candidates([base], {'M': 1024, 'N': 1024}, 64) == [base]
        assert _autotuner._generate_wave_quant_candidates([base], {}, 64) == [base]
        assert _autotuner._generate_wave_quant_candidates([base], {'M': 1152, 'N': 1024}, 0) == [base]
        # Bad tail -> NPOT candidates appended; original preserved (and stays pow2).
        out = _autotuner._generate_wave_quant_candidates([base], {'M': 1152, 'N': 1024}, 64)
    finally:
        triton.knobs.language.allow_npot = prev
    assert base in out
    assert not _autotuner._config_has_npot_block(base)
    npot = [c for c in out if c is not base and _autotuner._config_has_npot_block(c)]
    assert npot, "expected wave-quant NPOT candidates for a bad tail"


def _autotune_with_failing_block(fail_block):
    # A real compile failure: the reshape needs BLOCK to be a multiple of 64, which only 128 is.
    @triton.autotune(configs=[triton.Config({'BLOCK': fail_block}),
                              triton.Config({'BLOCK': 128})], key=['n'], do_bench=do_bench)
    @triton.jit
    def _kernel(x_ptr, n, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        x = tl.reshape(tl.load(x_ptr + offs, mask=offs < n), (BLOCK // 64, 64))
        tl.store(x_ptr + offs, tl.reshape(x, (BLOCK, )), mask=offs < n)

    return _kernel


def test_autotune_skips_npot_config_that_fails_to_compile(fresh_knobs, device):
    fresh_knobs.language.allow_npot = True
    kernel = _autotune_with_failing_block(96)
    kernel[(1, )](torch.randn(128, device=device), 128)
    assert kernel.best_config.kwargs['BLOCK'] == 128


def test_autotune_raises_when_pow2_config_fails_to_compile(fresh_knobs, device):
    fresh_knobs.language.allow_npot = True
    with pytest.raises(triton.CompilationError):
        _autotune_with_failing_block(32)[(1, )](torch.randn(128, device=device), 128)
