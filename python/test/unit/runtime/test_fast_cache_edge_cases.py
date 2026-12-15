# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

# pyre-ignore-all-errors

import os
import unittest
from unittest import TestCase
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.runtime.jit import _hash_fc_opts


def is_cuda():
    return torch.cuda.is_available() and triton.runtime.driver.active.get_current_target().backend == "cuda"


def is_hopper_or_newer():
    return is_cuda() and triton.runtime.driver.active.get_current_target().arch >= 90


def _get_device():
    return triton.runtime.driver.active.get_active_torch_device()


_CLUSTER_SCALE = tl.constexpr(1.0)


class TestCtasPerCgaAutotunerSteadyState(TestCase):
    """Autotuner steady-state path must preserve ctas_per_cga.

    For single-config autotune, _last_key is never set (only the multi-config
    branch sets it), so _seed_key is always None. After the first call seeds
    the C cache (adding None to _fc_seeded), every subsequent call goes through
    the steady-state path: self.fn[evaluated_grid](*full_args), which does NOT
    pass the config's compilation options.

    When __getitem__ returns the lambda fallback (e.g. because used_global_vals
    is non-empty), run() is called without ctas_per_cga. Without the
    _fc_meta_kwargs fallback in JITFunction.run(), recompilation drops the
    cluster config and cuLaunchKernelEx fails with error 912.
    """

    @unittest.skipUnless(is_hopper_or_newer(), "ctas_per_cga is NVIDIA-only and requires Hopper (sm90) or newer")
    def test_second_call_preserves_cluster_config(self):

        @triton.autotune(
            configs=[
                triton.Config(
                    {"BLOCK_SIZE": 128},
                    num_warps=4,
                    num_stages=1,
                    ctas_per_cga=(2, 1, 1),
                ),
            ],
            key=["n_elements"],
        )
        @triton.jit
        def add_kernel_2cta(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            scale = _CLUSTER_SCALE  # noqa: F841  — forces used_global_vals
            pid = tl.program_id(0)
            offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask)
            y = tl.load(y_ptr + offs, mask=mask)
            tl.store(out_ptr + offs, (x + y).to(tl.float32), mask=mask)

        device = _get_device()
        n = 1024

        def grid(meta):
            return (triton.cdiv(n, meta["BLOCK_SIZE"]), )

        # Call 1: seeds the C cache (_seed_key=None not in _fc_seeded).
        x1 = torch.randn(n, device=device, dtype=torch.float32)
        y1 = torch.randn(n, device=device, dtype=torch.float32)
        o1 = torch.empty(n, device=device, dtype=torch.float32)
        add_kernel_2cta[grid](x1, y1, o1, n)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(o1, x1 + y1))

        # Call 2: steady-state path (_seed_key=None already in _fc_seeded).
        # Without the _fc_meta_kwargs fix this recompiles without
        # ctas_per_cga and fails with CUDA error 912.
        x2 = torch.randn(n, device=device, dtype=torch.float32)
        y2 = torch.randn(n, device=device, dtype=torch.float32)
        o2 = torch.empty(n, device=device, dtype=torch.float32)
        add_kernel_2cta[grid](x2, y2, o2, n)
        torch.cuda.synchronize()
        self.assertTrue(torch.allclose(o2, x2 + y2))


class TestUnhashableKwargs(TestCase):
    """Verify unhashable kwargs (e.g. extern_libs=dict) don't crash the fast path.

    Reproduces https://fb.workplace.com/...: beta Triton crashes with
    ``TypeError: unhashable type: 'dict'`` when a @triton.jit kernel is
    passed ``extern_libs=<dict>`` because the C fast path hashes
    ``_fc_opts`` items raw.
    """

    def setUp(self):
        patcher = patch.dict(os.environ, {"TRITON_USE_C_DISPATCHER": "1"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_extern_libs_dict_no_crash(self):
        """extern_libs={dict} must not raise TypeError on hash."""

        @triton.jit(c_cache=True)
        def nop_kernel(out_ptr, N: tl.constexpr):
            offs = tl.arange(0, N)
            tl.store(out_ptr + offs, tl.zeros([N], dtype=tl.float32))

        device = _get_device()
        out = torch.zeros(32, device=device)

        # Normal call — warmup (populates cache with options_hash=0).
        nop_kernel[(1, )](out, 32)

        # Call with extern_libs dict — the fast path must hash this without
        # raising ``TypeError: unhashable type: 'dict'``.
        nop_kernel[(1, )](out, 32, extern_libs={"libdevice": "/dev/null"})

    def test_extern_libs_empty_dict_no_crash(self):
        """extern_libs={} (empty dict) must not crash the fast path hash."""

        @triton.jit(c_cache=True)
        def nop_kernel2(out_ptr, N: tl.constexpr):
            offs = tl.arange(0, N)
            tl.store(out_ptr + offs, tl.zeros([N], dtype=tl.float32))

        device = _get_device()
        out = torch.zeros(32, device=device)

        nop_kernel2[(1, )](out, 32)
        # Empty dict is still a dict — must not crash.
        nop_kernel2[(1, )](out, 32, extern_libs={})

    def test_multi_entry_extern_libs_no_crash(self):
        """Multi-entry extern_libs dict must not crash the fast path hash."""

        @triton.jit(c_cache=True)
        def nop_kernel3(out_ptr, N: tl.constexpr):
            offs = tl.arange(0, N)
            tl.store(out_ptr + offs, tl.zeros([N], dtype=tl.float32))

        device = _get_device()
        out = torch.zeros(32, device=device)

        nop_kernel3[(1, )](out, 32)
        # Multi-entry extern_libs dict — must not crash the hash.
        nop_kernel3[(1, )](out, 32, extern_libs={"libA": "/dev/null", "libB": "/dev/null"})

    def test_make_hashable_produces_different_hashes(self):
        """_make_hashable must produce different hashes for different dicts."""
        h1 = _hash_fc_opts({"extern_libs": {"libA": "/path/a"}})
        h2 = _hash_fc_opts({"extern_libs": {"libB": "/path/b"}})
        h3 = _hash_fc_opts({"extern_libs": {"libA": "/path/a"}})

        self.assertNotEqual(h1, h2, "Different dict values must produce different hashes")
        self.assertEqual(h1, h3, "Same dict values must produce the same hash")
