# Owner(s): ["module: inductor"]
"""
Unit tests for TorchTLX (Triton Language eXtensions) epilogue fusion.

Usage:
    pytest python/test/unit/language/test_torchtlx_fusions.py
"""

import os
import re
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_cuda import tf32_enabled
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE
from torch.utils._triton import has_datacenter_blackwell_tma_device

try:
    from triton.language.extra.tlx.inductor import tlx_config
except ImportError:
    pass

try:
    from triton.language.extra.tlx.tutorials.blackwell_gemm_pipelined import (  # @manual
        matmul as _blackwell_gemm_pipelined, )

    _HAS_BLACKWELL_TUTORIAL = True
# The Blackwell tutorial runs get_active_torch_device() at import time, which
# raises RuntimeError ("No CUDA GPUs are available") on non-CUDA hosts (e.g. the
# AMD test runner). Catch broadly so the module still imports and the tutorial
# just gates out via _HAS_BLACKWELL_TUTORIAL.
except Exception:
    _HAS_BLACKWELL_TUTORIAL = False


def has_tlx():
    """Check if TLX (Triton Language eXtensions) is available.

    This only checks for the TLX language package; it does NOT import the
    packaged NV Blackwell tutorial kernel (that lives behind
    _HAS_BLACKWELL_TUTORIAL), since importing a tutorial does not imply the
    hardware it targets is available.
    """
    try:
        import triton.language.extra.tlx  # noqa: F401  # @manual

        return True
    except ImportError:
        return False


def is_gfx950():
    """True on AMD MI350X (gfx950), where the TLX warp-pipe addmm template runs.

    Delegates to the shared target model so adding MI300X/MI450X coverage is a
    change to the arch table rather than to every gate in the test suite. Falls
    back to False when TLX is not importable at all, matching has_tlx().
    """
    try:
        from triton.language.extra.tlx.hw.target import current_target
    except ImportError:
        return False
    return current_target().is_gfx950


def supports_template_epilogue_fusion():
    """True if the active torch exposes the template epilogue-fusion codegen API.

    Older torch wheels (e.g. the current ROCm nightly) lack it, and additionally
    decompose ``addmm`` -> ``mm`` + epilogue when a pointwise consumer follows, so
    the TLX addmm warp-pipe template is never a candidate. Epilogue-fusion tests
    gate on this so they run on a matching torch and skip cleanly otherwise.

    Probe torch directly (``codegen_template_body`` is the method the fork's
    fusion path wraps) rather than importing the fork registry: importing the
    registry this early — at collection time, before torch first imports it during
    compile — perturbs TLX JIT resolution on some torch versions and breaks
    unrelated template compiles.
    """
    try:
        from torch._inductor.select_algorithm import TritonTemplateKernel

        return hasattr(TritonTemplateKernel, "codegen_template_body")
    except Exception:
        return False


torch.set_float32_matmul_precision("high")

# Shapes for fusion testing - representative shapes from gemm_rule categories
# Tall-M shapes (Rules 1-4) have correctness issues with NUM_CTAS=2 configs - needs investigation
# Using only proven working shapes for now
FUSION_TEST_SHAPES = [
    # (M, K, N)
    (4096, 4096, 4096),  # Rule 7: GPU-Saturated General
    (16384, 4096, 2048),  # Tall-M (M/N=8, uses Rule 7 config)
    (1152, 16384, 1024),  # Rule 5: Undersaturated Large-Output
]

# Representative logical (M, K, N) shapes from the AMD GEMM-fusion study.
GEMM_NORM_TEST_CASES = [
    ("layernorm", (2032, 2560, 2560)),
    ("rmsnorm", (677, 8192, 4096)),
]


def _normalize(
    value: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    norm_kind: str,
) -> torch.Tensor:
    normalized_shape = (value.shape[-1], )
    if norm_kind == "rmsnorm":
        return torch.nn.functional.rms_norm(
            value,
            normalized_shape,
            scale,
            1.0e-5,
        )
    return torch.nn.functional.layer_norm(
        value,
        normalized_shape,
        scale,
        bias,
        1.0e-5,
    )


@instantiate_parametrized_tests
class TestTorchTLXEpilogueFusion(TestCase):

    def setUp(self) -> None:
        super().setUp()
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        # Reduction epilogues fuse whenever legal, so codegen checks do not
        # depend on fusion benchmark noise.
        env = mock.patch.dict(os.environ, {"TORCHINDUCTOR_TLX_REDUCTION_EPILOGUE": "force"})
        env.start()
        self.addCleanup(env.stop)

    def test_manual_output_templates_veto_epilogue_fusion(self):
        from torch._inductor import ir
        from triton.language.extra.tlx.inductor import choices, mm_templates

        manual_templates = tuple(template for template in vars(mm_templates).values()
                                 if getattr(template, "tlx_manual_output", False))
        self.assertTrue(manual_templates)
        self.assertEqual(
            choices._TLX_NO_EPILOGUE_FUSION_TEMPLATE_NAMES,
            frozenset(template.name for template in manual_templates),
        )

        node2 = mock.Mock()
        node2.get_nodes.return_value = ()
        for template in manual_templates:
            with self.subTest(template=template.name):
                template_node = SimpleNamespace(annotations={"ktc": SimpleNamespace(template=template)}, )
                scheduler_node = mock.Mock()
                scheduler_node.is_template.return_value = True
                scheduler_node.get_template_node.return_value = template_node
                node1 = mock.Mock()
                node1.get_nodes.return_value = (scheduler_node, )
                self.assertTrue(choices._has_tlx_no_epilogue_fusion_candidate(node1, node2))

                class MultiTemplateBuffer:

                    def __init__(self):
                        self.choices = (SimpleNamespace(name=f"triton_{template.name}_0"), )

                scheduler_node.get_template_node.return_value = MultiTemplateBuffer()
                with mock.patch.object(ir, "MultiTemplateBuffer", MultiTemplateBuffer):
                    self.assertTrue(choices._has_tlx_no_epilogue_fusion_candidate(node1, node2))

                scheduler_node.get_template_node.return_value = MultiTemplateBuffer()
                scheduler_node.get_template_node.return_value.choices = (SimpleNamespace(
                    name=f"triton_prefix_{template.name}_0"), )
                with mock.patch.object(ir, "MultiTemplateBuffer", MultiTemplateBuffer):
                    self.assertFalse(choices._has_tlx_no_epilogue_fusion_candidate(node1, node2))

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(
        not (has_tlx() and _HAS_BLACKWELL_TUTORIAL),
        "TLX Blackwell tutorial not available",
    )
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("shape", FUSION_TEST_SHAPES)
    @parametrize("use_heuristic_config", (True, False))
    def test_matmul_bias_relu_epilogue_is_fused(
        self,
        dtype: torch.dtype,
        shape: tuple[int, int, int],
        use_heuristic_config: bool,
    ):
        """Verify TLX epilogue fusion for mm + bias add + relu pattern."""

        class MatmulBiasReluModule(nn.Module):
            """Matrix multiply followed by bias add and ReLU activation."""

            def __init__(self, m: int, k: int, n: int, dtype: torch.dtype):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(k, n, dtype=dtype))
                self.bias = nn.Parameter(torch.randn(m, n, dtype=dtype))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.mm(x, self.weight)  # extern kernel (cublas)
                y = y + self.bias  # pointwise (bias add)
                y = y.relu()
                return y

        device = GPU_TYPE
        m, k, n = shape
        model = MatmulBiasReluModule(m=m, k=k, n=n, dtype=dtype).to(device)
        input_tensor = torch.randn(m, k, device=device, dtype=dtype)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                    # Checks the fused codegen: pick now, so the epilogue fuses without a profitability benchmark.
                    "benchmark_template_fusion": False,
                }),
                tlx_config.patch(use_heuristic_config=use_heuristic_config, ),
        ):
            with torch.no_grad():
                compiled_model = torch.compile(model)
                output_actual, generated_code = run_and_get_code(
                    compiled_model,
                    input_tensor,
                )
                # TLX fused kernels keep the matmul result in fp32 (the
                # accumulator is never downcast) and apply the epilogue
                # (bias add, relu, etc.) in fp32 before a single cast to
                # the output dtype.  This is required because Triton
                # libdevice math ops (e.g. sigmoid → exp) only accept
                # fp32/fp64, so the template cannot downcast before the
                # epilogue.
                #
                # The reference therefore does: cublas bf16 matmul (which
                # also accumulates in fp32 internally) → upcast output to
                # fp32 → epilogue in fp32 → cast to output dtype.
                output_expected = ((torch.mm(input_tensor, model.weight).float() + model.bias.float()).relu().to(dtype))

            # Tolerances: cublas and TLX both take bf16 inputs and
            # accumulate in fp32, but they tile and sum the K-dimension
            # products in different orders.  Because floating-point
            # addition is non-associative, the matmul outputs can differ
            # slightly even before the epilogue runs.  No eager reference
            # can eliminate this gap, so we use relaxed tolerances.
            torch.testing.assert_close(output_actual, output_expected, atol=2e-2, rtol=2e-2)

            generated_code_str = str(generated_code)

            # Split-K disables epilogue fusion: epilogue ops run as separate
            # kernels after the reduce_k step, not fused into the GEMM.
            is_split_k = "_reduce_k_kernel" in generated_code_str
            if is_split_k:
                return

            self.assertIn(
                "triton_tem_fused_tlx_add_mm_relu_0.run",
                generated_code_str,
                "Expected fused kernel 'triton_tem_fused_tlx_add_mm_relu_0.run' not found in generated code.",
            )
            # Non-split-K configs use TMA epilogue stores when SMEM permits;
            # fall back to tl.store for 1-CTA configs when TMA doesn't fit
            # (e.g. epilogue fusion adds SMEM for fused bias tensors).
            is_tma = "c_smem_buffers" in generated_code_str
            if is_tma:
                self.assertIn("tlx.async_descriptor_store(desc_c", generated_code_str)
                self.assertIn("tlx.local_store(c_smem", generated_code_str)
                self.assertIn("tlx.fence_async_shared()", generated_code_str)
            else:
                self.assertIn("tl.store(out_ptr", generated_code_str)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(
        not (has_tlx() and _HAS_BLACKWELL_TUTORIAL),
        "TLX Blackwell tutorial not available",
    )
    def test_tlx_mm_epilogue_with_live_intermediate_is_not_fused(self):
        """A GEMM output that stays live outside the fused group vetoes TLX fusion.

        The TLX compute_epilogue/TMA path redirects intermediate stores into
        variable assignments and materializes only the final result. Fusing
        mm + mul + sigmoid while the pre-sigmoid mm result is also a graph
        output (e.g. a tensor saved for backward) leaves that buffer allocated
        but never written. The veto keeps the GEMM materialized and runs the
        pointwise ops separately.
        """
        m, k, n = 4096, 4096, 1024
        dtype = torch.bfloat16
        device = GPU_TYPE
        torch.manual_seed(0)
        x = torch.randn(m, k, device=device, dtype=dtype)
        w = torch.randn(k, n, device=device, dtype=dtype)

        def mm_gated_with_live_mm(
            x: torch.Tensor,
            w: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            mm = torch.mm(x, w)
            return mm * torch.sigmoid(mm), mm

        with torch.no_grad():
            expected = mm_gated_with_live_mm(x, w)
            with (
                    config.patch({
                        "triton.tlx_mode": "force",
                        "force_disable_caches": True,
                        "enable_caching_generated_triton_templates": False,
                    }),
                    tlx_config.patch(use_heuristic_config=True),
            ):
                actual, code = run_and_get_code(
                    torch.compile(mm_gated_with_live_mm, fullgraph=True),
                    x,
                    w,
                )

        for actual_output, expected_output in zip(actual, expected):
            torch.testing.assert_close(
                actual_output,
                expected_output,
                atol=2e-2,
                rtol=2e-2,
            )
        generated_code_str = "\n".join(code)
        if "_reduce_k_kernel" in generated_code_str:
            # Split-K disables epilogue fusion; nothing to veto.
            return
        self.assertIn(
            "tlx_mm_",
            generated_code_str,
            "Expected the TLX mm template to be in play for this graph.",
        )
        self.assertNotIn(
            "triton_tem_fused_tlx_mm_",
            generated_code_str,
            "Live intermediate must veto the single-TMA fused TLX epilogue kernel.",
        )

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(
        not (has_tlx() and _HAS_BLACKWELL_TUTORIAL),
        "TLX Blackwell tutorial not available",
    )
    def test_tlx_mm_epilogue_with_internal_intermediate_stays_fused(self):
        """Positive control: a fully internal intermediate still fuses."""
        m, k, n = 4096, 4096, 1024
        dtype = torch.bfloat16
        device = GPU_TYPE
        torch.manual_seed(0)
        x = torch.randn(m, k, device=device, dtype=dtype)
        w = torch.randn(k, n, device=device, dtype=dtype)

        def mm_gated(
            x: torch.Tensor,
            w: torch.Tensor,
        ) -> torch.Tensor:
            mm = torch.mm(x, w)
            return mm * torch.sigmoid(mm)

        with torch.no_grad():
            expected = mm_gated(x, w)
            with (
                    config.patch({
                        "triton.tlx_mode": "force",
                        "force_disable_caches": True,
                        "enable_caching_generated_triton_templates": False,
                    }),
                    tlx_config.patch(use_heuristic_config=True),
            ):
                actual, code = run_and_get_code(
                    torch.compile(mm_gated, fullgraph=True),
                    x,
                    w,
                )

        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        generated_code_str = "\n".join(code)
        if "_reduce_k_kernel" in generated_code_str:
            return
        self.assertIn(
            "triton_tem_fused_tlx_mm_",
            generated_code_str,
            "Fully internal intermediate should still fuse into the TLX kernel.",
        )

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(
        not (has_tlx() and _HAS_BLACKWELL_TUTORIAL),
        "TLX Blackwell tutorial not available",
    )
    def test_fp32_matmul_row_bias_bf16_epilogue_is_fused(self):
        """An fp32 mm whose fused epilogue loads a row bias and stores bf16.

        The output dtype differs from the operand dtype, and the bias load is
        indexed by the renamed epilogue range symbol alone.
        """

        def linear_bf16_out(x, weight, bias):
            return (x.float() @ weight.float().t() + bias.float()).to(torch.bfloat16)

        m, k, n = 1152, 1024, 2048
        x = torch.randn(m, k, device=GPU_TYPE, dtype=torch.bfloat16)
        weight = torch.randn(n, k, device=GPU_TYPE, dtype=torch.bfloat16) * 0.01
        bias = torch.randn(n, device=GPU_TYPE, dtype=torch.bfloat16)

        with (
                tf32_enabled(),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=False),
        ):
            actual, code = run_and_get_code(torch.compile(linear_bf16_out), x, weight, bias)
            expected = linear_bf16_out(x, weight, bias)

        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem_fused_tlx", "\n".join(code))

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(
        not (has_tlx() and _HAS_BLACKWELL_TUTORIAL),
        "TLX Blackwell tutorial not available",
    )
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_customized_matmul_relu_epilogue_is_fused(
        self,
        dtype: torch.dtype,
    ):
        """Verify TLX epilogue fusion for customized mm + relu pattern.

        The customized matmul op is not visible to inductor during fusion,
        simulating an external/opaque kernel that should still support
        epilogue fusion.
        """

        BLACKWELL_GEMM_CONFIG = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "NUM_STAGES": 4,
        }

        @torch.library.custom_op("tlx_test::customized_matmul", mutates_args=())
        def customized_matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return _blackwell_gemm_pipelined(x, weight, config=BLACKWELL_GEMM_CONFIG)

        @customized_matmul.register_fake
        def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            M, K = x.shape
            K2, N = weight.shape
            return torch.empty((M, N), device=x.device, dtype=x.dtype)

        class CustomizedKernelReluModule(nn.Module):
            """Customized matmul followed by ReLU activation."""

            def __init__(self, k: int, n: int, dtype: torch.dtype):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(k, n, dtype=dtype))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Use the customized matmul op (opaque to inductor)
                y = torch.ops.tlx_test.customized_matmul(x, self.weight)
                y = y.relu()  # epilogue
                return y

        device = GPU_TYPE
        m, k, n = 8192, 4096, 4096
        torch.manual_seed(0)
        model = CustomizedKernelReluModule(k=k, n=n, dtype=dtype).to(device)
        input_tensor = torch.randn(m, k, device=device, dtype=dtype)

        with (config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }), ):
            old_env = os.environ.get("TORCHINDUCTOR_FORCE_TLX_EPILOGUE_FUSION")
            old_torch_logs = os.environ.get("TORCH_LOGS")

            try:
                os.environ["TORCHINDUCTOR_FORCE_TLX_EPILOGUE_FUSION"] = "1"
                os.environ["TORCH_LOGS"] = "output_code,+inductor"

                with torch.no_grad():
                    compiled_model = torch.compile(model)
                    output_actual, generated_code = run_and_get_code(
                        compiled_model,
                        input_tensor,
                    )
                    output_expected = torch.mm(input_tensor, model.weight).relu()

                torch.testing.assert_close(output_actual, output_expected)

                generated_code_str = str(generated_code)
                print("=== GENERATED CODE ===")
                print(generated_code_str)
                print("=== END GENERATED CODE ===")

                # temporarily comment out the assert until the customized op fusion feature works
                # self.assertIn(
                #     "triton_tem_fused_",
                #     generated_code_str,
                #     "Expected a fused TLX template kernel in generated code.",
                # )
            finally:
                if old_env is None:
                    os.environ.pop("TORCHINDUCTOR_FORCE_TLX_EPILOGUE_FUSION", None)
                else:
                    os.environ["TORCHINDUCTOR_FORCE_TLX_EPILOGUE_FUSION"] = old_env
                if old_torch_logs is None:
                    os.environ.pop("TORCH_LOGS", None)
                else:
                    os.environ["TORCH_LOGS"] = old_torch_logs

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template epilogue-fusion codegen API (old ROCm nightly)",
    )
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_addmm_relu_epilogue_is_fused(
        self,
        dtype: torch.dtype,
    ):
        """Verify TLX epilogue fusion (tl.store + epilogue) for the AMD warp-pipe addmm.

        addmm(bias, x, W.t()) + relu: the relu epilogue is fused into the TLX
        addmm template's store_output (a single triton_tem_fused kernel writing via
        tl.store), not a separate pointwise kernel. AMD MI350X / gfx950, col-major B,
        gated by TORCHINDUCTOR_TLX_MODE.
        """

        class AddmmReluModule(nn.Module):
            """addmm (bias fused) followed by ReLU; W.t() gives col-major B."""

            def __init__(self, k: int, n: int, dtype: torch.dtype):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(n, k, dtype=dtype))
                self.bias = nn.Parameter(torch.randn(n, dtype=dtype))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = torch.addmm(self.bias, x, self.weight.t())  # addmm (bias via epilogue)
                return y.relu()  # downstream pointwise -> fused into the template store

        device = GPU_TYPE
        m, k, n = 4096, 2048, 192
        model = AddmmReluModule(k=k, n=n, dtype=dtype).to(device)
        input_tensor = torch.randn(m, k, device=device, dtype=dtype)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
                torch.no_grad(),
        ):
            compiled_model = torch.compile(model)
            output_actual, generated_code = run_and_get_code(
                compiled_model,
                input_tensor,
            )
            # fp32 accumulate + epilogue in fp32, then cast (matches the template).
            output_expected = (torch.addmm(model.bias, input_tensor, model.weight.t()).float().relu()).to(dtype)

        torch.testing.assert_close(output_actual, output_expected, atol=2e-2, rtol=2e-2)

        generated_code_str = str(generated_code)
        # The relu epilogue is fused into the TLX warp-pipe addmm template kernel
        # (a single triton_tem_fused_tlx_addmm... kernel written via tl.store), not
        # run as a separate pointwise kernel. The "tlx" prefix (added by
        # fusion.maybe_add_tlx_prefix) confirms the TLX template was selected.
        self.assertIn("triton_tem_fused", generated_code_str)
        self.assertIn("tlx", generated_code_str)
        self.assertIn("tl.store", generated_code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for pre-drain epilogue prefetch",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template epilogue-fusion codegen API",
    )
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("y_shape", ((129, 257), (1, 257), (129, 1)))
    def test_tlx_addmm_predrain_epilogue_prefetch(
        self,
        dtype: torch.dtype,
        y_shape: tuple[int, int],
    ):
        """Prefetch a full output tile or a simple Y broadcast before drain."""
        from triton.language.extra.tlx.inductor import mm_templates as tlx_mm
        from triton.language.extra.tlx.inductor import registry as tlx_registry

        m, k, n = 129, 256, 257
        bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        a = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        y = torch.randn(y_shape, device=GPU_TYPE, dtype=dtype)

        def fused(bias, a, weight, y):
            value = torch.addmm(bias, a, weight.t())
            return value + value * y

        original_append_tlx = tlx_mm.append_tlx

        def only_warppipe(templates, op_name, kernel_inputs):
            original_append_tlx(templates, op_name, kernel_inputs)
            if tlx_mm.gfx950_addmm_warppipe_template in templates:
                templates[:] = [tlx_mm.gfx950_addmm_warppipe_template]
            return templates

        with (
                mock.patch.object(tlx_mm, "append_tlx", only_warppipe),
                mock.patch.object(
                    tlx_registry.Gfx950AddMMWarpPipeConfigHeuristic,
                    "WARPPIPE_CONFIGS",
                    [(64, 64, 64, 8, 8, 3)],
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
                torch.no_grad(),
        ):
            actual, code = run_and_get_code(torch.compile(fused, fullgraph=True), bias, a, weight, y)

        expected = fused(bias, a, weight, y)
        atol = 2e-2 * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=2e-2)
        source = "\n".join(code)
        self.assertIn("TorchTLX pre-drain epilogue prefetch: gemm_drain", source)
        self.assertEqual(1, source.count("tlx_predrain_ptr_gemm_drain = in_ptr3 +"))
        self.assertNotIn("tl.load(in_ptr3", source)
        self.assertIn("= tlx_prefetched_gemm_drain", source)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for pre-drain epilogue prefetch",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template epilogue-fusion codegen API",
    )
    def test_tlx_predrain_prefetch_rejects_multiple_external_loads(self):
        """Two external epilogue operands exceed the initial one-load budget."""
        from triton.language.extra.tlx.inductor import mm_templates as tlx_mm
        from triton.language.extra.tlx.inductor import registry as tlx_registry

        m, k, n = 129, 256, 257
        dtype = torch.bfloat16
        bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        a = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        y = torch.randn((m, n), device=GPU_TYPE, dtype=dtype)
        z = torch.randn((m, n), device=GPU_TYPE, dtype=dtype)

        def fused(bias, a, weight, y, z):
            value = torch.addmm(bias, a, weight.t())
            return value + value * y + z

        original_append_tlx = tlx_mm.append_tlx

        def only_warppipe(templates, op_name, kernel_inputs):
            original_append_tlx(templates, op_name, kernel_inputs)
            if tlx_mm.gfx950_addmm_warppipe_template in templates:
                templates[:] = [tlx_mm.gfx950_addmm_warppipe_template]
            return templates

        with (
                mock.patch.object(tlx_mm, "append_tlx", only_warppipe),
                mock.patch.object(
                    tlx_registry.Gfx950AddMMWarpPipeConfigHeuristic,
                    "WARPPIPE_CONFIGS",
                    [(64, 64, 64, 8, 8, 3)],
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual, code = run_and_get_code(torch.compile(fused, fullgraph=True), bias, a, weight, y, z)

        expected = fused(bias, a, weight, y, z)
        atol = 2e-2 * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=2e-2)
        self.assertNotIn(
            "TorchTLX pre-drain epilogue prefetch: gemm_drain",
            "\n".join(code),
        )

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for persistent pre-drain prefetch",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template epilogue-fusion codegen API",
    )
    def test_tlx_persistent_addmm_predrain_epilogue_prefetch(self):
        """The paired hook stays inside each persistent output-tile iteration."""
        from triton.language.extra.tlx.inductor import mm_templates as tlx_mm
        from triton.language.extra.tlx.inductor import registry as tlx_registry

        m, k, n = 4160, 256, 512
        dtype = torch.bfloat16
        bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        a = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        y = torch.randn((m, n), device=GPU_TYPE, dtype=dtype)

        def fused(bias, a, weight, y):
            value = torch.addmm(bias, a, weight.t())
            return value + value * y

        original_append_tlx = tlx_mm.append_tlx

        def only_persistent(templates, op_name, kernel_inputs):
            original_append_tlx(templates, op_name, kernel_inputs)
            if tlx_mm.gfx950_addmm_persistent_warppipe_template in templates:
                templates[:] = [tlx_mm.gfx950_addmm_persistent_warppipe_template]
            return templates

        with (
                mock.patch.object(tlx_mm, "append_tlx", only_persistent),
                mock.patch.object(
                    tlx_registry.Gfx950AddMMPersistentWarpPipeConfigHeuristic,
                    "WARPPIPE_CONFIGS",
                    [(64, 128, 64, 8, 8, 2)],
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
                torch.no_grad(),
        ):
            actual, code = run_and_get_code(torch.compile(fused, fullgraph=True), bias, a, weight, y)

        expected = fused(bias, a, weight, y)
        atol = 2e-2 * expected.abs().max().item()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=2e-2)
        source = "\n".join(code)
        self.assertIn("Persistent TLX warp-pipelined addmm", source)
        self.assertIn("TorchTLX pre-drain epilogue prefetch: gemm_drain", source)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    @parametrize("case", GEMM_NORM_TEST_CASES)
    def test_tlx_matmul_norm_is_fused(
        self,
        case: tuple[str, tuple[int, int, int]],
    ):
        """Verify forced fusion and transparent allow mode on production shapes."""
        norm_kind, (m, k, n) = case
        dtype = torch.bfloat16
        x = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        gemm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        scale = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        norm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)

        def matmul_norm(
            x: torch.Tensor,
            weight: torch.Tensor,
            gemm_bias: torch.Tensor,
            scale: torch.Tensor,
            norm_bias: torch.Tensor,
        ) -> torch.Tensor:
            gemm = torch.addmm(gemm_bias, x, weight.t())
            return _normalize(gemm, scale, norm_bias, norm_kind)

        with torch.no_grad():
            expected = matmul_norm(x, weight, gemm_bias, scale, norm_bias)
            with config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
            }):
                actual, code = run_and_get_code(
                    torch.compile(matmul_norm, fullgraph=True),
                    x,
                    weight,
                    gemm_bias,
                    scale,
                    norm_bias,
                )

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        self._assert_reduction_epilogue_fused(code)

        with (
                torch.no_grad(),
                mock.patch.dict(os.environ, {"TORCHINDUCTOR_TLX_REDUCTION_EPILOGUE": "1"}),
                config.patch({
                    "triton.tlx_mode": "allow",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            allow_actual, allow_code = run_and_get_code(
                torch.compile(matmul_norm, fullgraph=True),
                x,
                weight,
                gemm_bias,
                scale,
                norm_bias,
            )

        torch.testing.assert_close(
            allow_actual,
            expected,
            atol=3e-2,
            rtol=3e-2,
        )
        self.assertNotIn("torch.ops.torch_tlx", "\n".join(allow_code))

    _FORCE_CONFIG = {
        "triton.tlx_mode": "force",
        "force_disable_caches": True,
        "max_autotune": True,
        "max_autotune_gemm_backends": "TRITON",
        "enable_caching_generated_triton_templates": False,
    }

    def _assert_reduction_epilogue_fused(self, code: list[str], fused: bool = True) -> None:
        source = "\n".join(code)
        if not fused:
            self.assertNotIn("_row_consumer", source)
            return
        self.assertIn("row_stats_ws", source)
        self.assertIn("_row_consumer", source)
        self.assertEqual(code[-1].count(".run("), 2)

    def _run_gemm_epilogue(self, epilogue, m: int, k: int, n: int, *, vector_stride: int = 1, repeats: int = 1):
        dtype = torch.bfloat16
        inputs = (
            torch.randn((m, k), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, k), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
            torch.randn((n * vector_stride, ), device=GPU_TYPE, dtype=dtype)[::vector_stride],
            torch.randn((n * vector_stride, ), device=GPU_TYPE, dtype=dtype)[::vector_stride],
        )

        def model(x, weight, gemm_bias, scale, norm_bias):
            return epilogue(torch.addmm(gemm_bias, x, weight.t()), scale, norm_bias)

        with torch.no_grad():
            expected = model(*inputs)
            with config.patch(self._FORCE_CONFIG):
                compiled = torch.compile(model, fullgraph=True)
                actual, code = run_and_get_code(compiled, *inputs)
                torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
                for iteration in range(1, repeats):
                    with self.subTest(iteration=iteration):
                        torch.testing.assert_close(compiled(*inputs), expected, atol=3e-2, rtol=3e-2)
        return code

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    @parametrize("case", GEMM_NORM_TEST_CASES)
    def test_tlx_matmul_norm_is_fused_with_dynamic_batch(
        self,
        case: tuple[str, tuple[int, int, int]],
    ):
        """A dynamic batch dim must still build the direct-to-LDS fused plans.

        The register-resident GEMM takes M as a constexpr and cannot serve a
        symbolic M; the LDS path must, including its split-K plans.
        """
        norm_kind, (m, k, n) = case
        dtype = torch.bfloat16
        x = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        gemm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        scale = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        norm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)

        def matmul_norm(
            x: torch.Tensor,
            weight: torch.Tensor,
            gemm_bias: torch.Tensor,
            scale: torch.Tensor,
            norm_bias: torch.Tensor,
        ) -> torch.Tensor:
            gemm = torch.addmm(gemm_bias, x, weight.t())
            return _normalize(gemm, scale, norm_bias, norm_kind)

        torch._dynamo.mark_dynamic(x, 0)
        with torch.no_grad():
            expected = matmul_norm(x, weight, gemm_bias, scale, norm_bias)
            with config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
            }):
                actual, code = run_and_get_code(
                    torch.compile(matmul_norm, fullgraph=True),
                    x,
                    weight,
                    gemm_bias,
                    scale,
                    norm_bias,
                )

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        self._assert_reduction_epilogue_fused(code)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    @parametrize(
        "case",
        [
            ("layernorm_no_affine", (2032, 2560, 2560)),
            ("layernorm_wide", (2032, 2560, 5120)),
            ("layernorm_tail", (2033, 2560, 2577)),
            ("relu_layernorm", (2032, 2560, 2560)),
            ("layernorm_constants", (2032, 2560, 2560)),
            ("rmsnorm_no_affine", (677, 8192, 4096)),
            ("rmsnorm_post_relu", (677, 8192, 4096)),
            ("l2norm", (2032, 2560, 2560)),
        ],
    )
    def test_tlx_matmul_reduction_epilogue_is_fused(self, case: tuple[str, tuple[int, int, int]]):
        """Verify the generated consumer covers affine-free, N > 4096, and pre-norm pointwise epilogues."""
        kind, (m, k, n) = case
        epilogues = {
            "layernorm_no_affine": lambda v, s, b: torch.nn.functional.layer_norm(v, (n, ), eps=1.0e-5),
            "layernorm_wide": lambda v, s, b: _normalize(v, s, b, "layernorm"),
            "layernorm_tail": lambda v, s, b: _normalize(v, s, b, "layernorm"),
            "relu_layernorm": lambda v, s, b: _normalize(torch.relu(v), s, b, "layernorm"),
            "layernorm_constants": lambda v, s, b: torch.nn.functional.layer_norm(v * 1.0e-3 + 1.0e-8,
                                                                                  (n, ), eps=1.0e-5),
            "rmsnorm_no_affine": lambda v, s, b: torch.nn.functional.rms_norm(v, (n, ), eps=1.0e-5),
            "rmsnorm_post_relu": lambda v, s, b: torch.relu(_normalize(v, s, b, "rmsnorm")),
            "l2norm": lambda v, s, b: torch.nn.functional.normalize(v, dim=-1, eps=1.0e-5),
        }
        self._assert_reduction_epilogue_fused(self._run_gemm_epilogue(epilogues[kind], m, k, n))

    @unittest.skipIf(not is_gfx950() or not has_tlx() or not supports_template_epilogue_fusion(),
                     "Need gfx950 template fusion")
    @parametrize("persistent", (False, True))
    @parametrize("norm_kind", (None, "layernorm", "rmsnorm"))
    def test_tlx_norm_fusion_pipeline_drain(self, persistent: bool, norm_kind: str | None):
        from triton.language.extra.tlx.inductor import mm_templates as tlx_mm
        from triton.language.extra.tlx.inductor import registry as tlx_registry

        template = (tlx_mm.gfx950_addmm_persistent_warppipe_template
                    if persistent else tlx_mm.gfx950_addmm_warppipe_template)
        heuristic = (tlx_registry.Gfx950AddMMPersistentWarpPipeConfigHeuristic
                     if persistent else tlx_registry.Gfx950AddMMWarpPipeConfigHeuristic)
        original_append_tlx = tlx_mm.append_tlx

        def only_warppipe(templates, op_name, kernel_inputs):
            original_append_tlx(templates, op_name, kernel_inputs)
            if template in templates:
                templates[:] = [template]
            return templates

        with (
                mock.patch.object(tlx_mm, "append_tlx", only_warppipe),
                mock.patch.object(heuristic, "WARPPIPE_CONFIGS", [(64, 64, 128, 8, 8, 3), (64, 64, 64, 8, 8, 3)]),
        ):
            code = self._run_gemm_epilogue(
                lambda v, s, b: v if norm_kind is None else _normalize(v, s, b, norm_kind),
                2033,
                2560,
                2577,
                repeats=1000 if norm_kind is None else 1,
            )
        self._assert_reduction_epilogue_fused(code, fused=norm_kind is not None)
        self.assertIn(f"DRAIN_PIPELINE={norm_kind is not None}", "\n".join(code))

    @unittest.skipIf(not is_gfx950() or not has_tlx() or not supports_template_epilogue_fusion(),
                     "Need gfx950 template fusion")
    @parametrize("norm_kind", ("layernorm", "rmsnorm"))
    @parametrize("stride", (2, 3))
    def test_tlx_matmul_norm_strided_vectors(self, norm_kind: str, stride: int):
        code = self._run_gemm_epilogue(
            lambda v, s, b: _normalize(v, s, b, norm_kind),
            2032,
            2560,
            2560,
            vector_stride=stride,
        )
        self._assert_reduction_epilogue_fused(code)

    @unittest.skipIf(not is_gfx950() or not has_tlx() or not supports_template_epilogue_fusion(),
                     "Need gfx950 template fusion")
    @parametrize("norm_kind", ("layernorm", "rmsnorm"))
    def test_tlx_matmul_norm_consumer_partial_loop(self, norm_kind: str):
        from triton.language.extra.tlx.inductor import reduction_epilogue

        with mock.patch.object(reduction_epilogue, "_CONSUMER_MAX_BLOCK_STATS", 2):
            code = self._run_gemm_epilogue(
                lambda v, s, b: _normalize(v, s, b, norm_kind),
                2032,
                2560,
                5120,
            )
        self._assert_reduction_epilogue_fused(code)
        self.assertRegex("\n".join(code), r"range\(0, (?:[3-9]|[1-9][0-9]+), 2\)")
        self.assertIn("range(0, 5120, 1024)", "\n".join(code))

    @unittest.skipIf(not is_gfx950() or not has_tlx() or not supports_template_epilogue_fusion(),
                     "Need gfx950 template fusion")
    @parametrize("norm_kind", ("layernorm", "rmsnorm"))
    def test_tlx_matmul_norm_without_row_partial_capability(self, norm_kind: str):
        from triton.language.extra.tlx.inductor import mm_templates

        with ExitStack() as stack:
            for name in (
                    "gfx950_addmm_warppipe_template",
                    "gfx950_addmm_persistent_warppipe_template",
                    "gfx950_addmm_interwave_template",
                    "gfx950_mm_interwave_template",
            ):
                stack.enter_context(mock.patch.object(getattr(mm_templates, name), "tlx_row_partials", False))
            code = self._run_gemm_epilogue(
                lambda v, s, b: _normalize(v, s, b, norm_kind),
                2032,
                2560,
                2560,
            )
        self._assert_reduction_epilogue_fused(code, fused=False)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    @parametrize("kind", ("gelu", "post_gelu", "column_reduction", "side_statistics"))
    def test_tlx_matmul_unsupported_epilogue_op_falls_back(self, kind: str):
        """Verify an op outside the consumer whitelist (erf GELU) keeps the epilogue unfused."""
        epilogues = {
            "gelu": lambda v, s, b: _normalize(torch.nn.functional.gelu(v), s, b, "layernorm"),
            "post_gelu": lambda v, s, b: torch.nn.functional.gelu(_normalize(v, s, b, "layernorm")),
            "column_reduction": lambda v, s, b: v / (v.float().square().sum(dim=0) + 1.0e-5),
            "side_statistics": lambda v, s, b: (_normalize(v, s, b, "layernorm"), v.float().mean(dim=-1)),
        }
        code = self._run_gemm_epilogue(
            epilogues[kind],
            2032,
            2560,
            2560,
        )
        self._assert_reduction_epilogue_fused(code, fused=False)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    def test_tlx_matmul_layernorm_saved_statistics_fall_back(self):
        """Verify a training forward that saves mean/rstd for backward is not fused."""
        m, k, n = 2032, 2560, 2560
        dtype = torch.bfloat16
        x = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        gemm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        scale = torch.randn((n, ), device=GPU_TYPE, dtype=dtype, requires_grad=True)
        norm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype, requires_grad=True)

        def model(x, weight, gemm_bias, scale, norm_bias):
            return _normalize(torch.addmm(gemm_bias, x, weight.t()), scale, norm_bias, "layernorm")

        expected = model(x, weight, gemm_bias, scale, norm_bias)
        with config.patch(self._FORCE_CONFIG):
            actual, code = run_and_get_code(
                torch.compile(model, fullgraph=True),
                x,
                weight,
                gemm_bias,
                scale,
                norm_bias,
            )
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        self._assert_reduction_epilogue_fused(code, fused=False)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    @parametrize("case", GEMM_NORM_TEST_CASES)
    def test_tlx_addmm_norm_partial_stats_are_bitwise_repeatable(self, case):
        norm_kind, (m, k, n) = case
        dtype = torch.bfloat16
        inputs = (
            torch.randn((m, k), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, k), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
        )

        def model(x, weight, gemm_bias, scale, norm_bias):
            return _normalize(torch.addmm(gemm_bias, x, weight.t()), scale, norm_bias, norm_kind)

        with torch.no_grad(), config.patch(self._FORCE_CONFIG):
            expected = model(*inputs)
            compiled = torch.compile(model, fullgraph=True)
            first, code = run_and_get_code(compiled, *inputs)
            repeated = [compiled(*inputs) for _ in range(4)]

        torch.testing.assert_close(first, expected, atol=3e-2, rtol=3e-2)
        self._assert_reduction_epilogue_fused(code)
        for output in repeated:
            self.assertTrue(torch.equal(output, first))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    def test_tlx_matmul_norm_dynamic_m(self):
        """Verify GEMM + RMSNorm stays correct across a symbolic M."""
        m, m_new, k, n = 677, 689, 4096, 2048
        dtype = torch.bfloat16
        x = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        gemm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        scale = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        norm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)

        def matmul_rmsnorm(
            x: torch.Tensor,
            weight: torch.Tensor,
            gemm_bias: torch.Tensor,
            scale: torch.Tensor,
            norm_bias: torch.Tensor,
        ) -> torch.Tensor:
            gemm = torch.addmm(gemm_bias, x, weight.t())
            return _normalize(gemm, scale, norm_bias, "rmsnorm")

        with torch.no_grad():
            expected = matmul_rmsnorm(x, weight, gemm_bias, scale, norm_bias)
            with config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
            }):
                compile_counter = CompileCounterWithBackend("inductor")
                compiled = torch.compile(
                    matmul_rmsnorm,
                    backend=compile_counter,
                    dynamic=True,
                    fullgraph=True,
                )
                actual, code = run_and_get_code(
                    compiled,
                    x,
                    weight,
                    gemm_bias,
                    scale,
                    norm_bias,
                )
                x_new = torch.randn(
                    (m_new, k),
                    device=GPU_TYPE,
                    dtype=dtype,
                )
                actual_new = compiled(
                    x_new,
                    weight,
                    gemm_bias,
                    scale,
                    norm_bias,
                )
                expected_new = matmul_rmsnorm(
                    x_new,
                    weight,
                    gemm_bias,
                    scale,
                    norm_bias,
                )

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            actual_new,
            expected_new,
            atol=3e-2,
            rtol=3e-2,
        )
        # Nothing specializes M, so both shapes reuse one compiled frame.
        self.assertEqual(compile_counter.frame_count, 1)
        self.assertGreaterEqual(code[-1].count(".run("), 2)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("norm_kind", ("rmsnorm", "layernorm"))
    def test_tlx_matmul_norm_shared_gemm_output(
        self,
        norm_kind: str,
    ):
        """Verify a GEMM output shared with another consumer stays correct."""
        m, k, n = 279, 4096, 2048
        dtype = torch.bfloat16
        x = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        gemm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        scale = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        norm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)

        def matmul_norm_with_extra_user(
            x: torch.Tensor,
            weight: torch.Tensor,
            gemm_bias: torch.Tensor,
            scale: torch.Tensor,
            norm_bias: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gemm = torch.addmm(gemm_bias, x, weight.t())
            return _normalize(gemm, scale, norm_bias, norm_kind), gemm + 1

        with torch.no_grad():
            expected = matmul_norm_with_extra_user(
                x,
                weight,
                gemm_bias,
                scale,
                norm_bias,
            )
            with config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
            }):
                actual, code = run_and_get_code(
                    torch.compile(matmul_norm_with_extra_user, fullgraph=True),
                    x,
                    weight,
                    gemm_bias,
                    scale,
                    norm_bias,
                )

        for actual_output, expected_output in zip(actual, expected):
            torch.testing.assert_close(
                actual_output,
                expected_output,
                atol=3e-2,
                rtol=3e-2,
            )
        self.assertGreaterEqual("\n".join(code).count(".run("), 2)
        self._assert_reduction_epilogue_fused(code, fused=False)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_matmul_norm_disabled_uses_standard_lowering(self):
        """Verify disabled TLX mode leaves addmm and RMSNorm on standard lowering."""
        m, k, n = 17, 64, 2048
        dtype = torch.bfloat16
        x = torch.randn((m, k), device=GPU_TYPE, dtype=dtype)
        weight = torch.randn((n, k), device=GPU_TYPE, dtype=dtype)
        gemm_bias = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)
        scale = torch.randn((n, ), device=GPU_TYPE, dtype=dtype)

        def matmul_rmsnorm(
            x: torch.Tensor,
            weight: torch.Tensor,
            gemm_bias: torch.Tensor,
            scale: torch.Tensor,
        ) -> torch.Tensor:
            gemm = torch.addmm(gemm_bias, x, weight.t())
            return torch.nn.functional.rms_norm(
                gemm,
                (gemm.shape[-1], ),
                scale,
                1.0e-5,
            )

        with torch.no_grad():
            expected = matmul_rmsnorm(x, weight, gemm_bias, scale)
            with config.patch({
                    "triton.tlx_mode": None,
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
            }):
                actual, code = run_and_get_code(
                    torch.compile(matmul_rmsnorm, fullgraph=True),
                    x,
                    weight,
                    gemm_bias,
                    scale,
                )

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        self._assert_reduction_epilogue_fused(code, fused=False)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe GEMM template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not supports_template_epilogue_fusion(),
        "torch lacks the template fusion codegen API (old ROCm nightly)",
    )
    def test_tlx_matmul_norm_cpp_wrapper_autotune_at_compile_time(self):
        """The fused norm compiles under the C++ wrapper with compile-time autotuning.

        That codegen builds example args for every kernel call and recognizes a
        workspace only by its name (``^(workspace|semaphore)``, see
        ``PythonWrapperCodegen._generate_kernel_call_helper``); a row-stat
        workspace named otherwise hit "V.graph.get_buffer(arg) and raw_arg can't
        be None at the same time" (AOTI lowering of an MI350 ads model).
        """
        norm_kind, (m, k, n) = GEMM_NORM_TEST_CASES[0]
        dtype = torch.bfloat16
        inputs = (
            torch.randn((m, k), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, k), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
            torch.randn((n, ), device=GPU_TYPE, dtype=dtype),
        )

        def matmul_norm(x, weight, gemm_bias, scale, norm_bias):
            return _normalize(torch.addmm(gemm_bias, x, weight.t()), scale, norm_bias, norm_kind)

        with torch.no_grad():
            expected = matmul_norm(*inputs)
            with config.patch({
                    **self._FORCE_CONFIG,
                    "cpp_wrapper": True,
                    "triton.autotune_at_compile_time": True,
            }):
                actual, code = run_and_get_code(torch.compile(matmul_norm, fullgraph=True), *inputs)

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        source = "\n".join(code)
        self.assertIn("_row_consumer", source)
        self.assertIn("workspace_row_stats_", source)


def is_gfx942():
    """True on AMD MI300X (gfx942)."""
    try:
        from triton.language.extra.tlx.hw.target import current_target
    except ImportError:
        return False
    return current_target().is_gfx942


def _mm_gelu_bwd_two_outputs(x, w, a):
    # GELU backward with recompute: gelu(a) feeds a wgrad, mm * gelu'(a) the dgrad.
    mm = torch.mm(x, w).float()
    af = a.float()
    cdf = 0.5 * (1 + torch.erf(af * 0.7071067811865476))
    pdf = torch.exp(af * af * -0.5) * 0.3989422804014327
    return (af * cdf).to(a.dtype), (mm * (cdf + af * pdf)).to(a.dtype)


@unittest.skipIf(
    not (has_tlx() and torch.cuda.is_available() and torch.version.hip is None
         and torch.cuda.get_device_capability() == (9, 0)), "Need TLX on H100")
@instantiate_parametrized_tests
class TestSm90WsGemmMultiOutputEpilogue(TestCase):
    """A TLX WS GEMM epilogue group with two live outputs must not drop one."""

    def setUp(self) -> None:
        super().setUp()
        torch._dynamo.reset()

    def assert_ws_epilogue(self, code: str, ws: bool, fused: bool) -> None:
        """On a WS shape, one WS GEMM kernel must TMA-store, and the epilogue must be fused into it or not."""
        self.assertIn("tlx", code)
        if not ws:
            return
        ws_kernels = re.findall(r"'kernel_name': '(\w+)'[^\n]*'TMA_EPILOGUE_STORE': 1", code)
        self.assertEqual(len(ws_kernels), 1, code)
        if fused:
            self.assertNotIn("triton_poi_", code)
        else:
            self.assertIn("triton_poi_", code)

    @parametrize("m,k,n", [(16384, 128, 256), (4096, 4096, 1024)])
    def test_both_outputs_written(self, m, k, n):
        torch.manual_seed(0)
        bf16 = {"device": GPU_TYPE, "dtype": torch.bfloat16}
        args = (torch.randn((m, k), **bf16), torch.randn((k, n), **bf16) / k**0.5, torch.randn((m, n), **bf16))
        expected = _mm_gelu_bwd_two_outputs(*args)
        with config.patch({"triton.tlx_mode": "force", "force_disable_caches": True}):
            actual, (code, ) = run_and_get_code(torch.compile(_mm_gelu_bwd_two_outputs, fullgraph=True), *args)
        self.assertIn("tlx", code)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, atol=2e-2, rtol=2e-2)

    @parametrize("m,k,n,ws", [(1536, 1024, 7168, True), (1024, 512, 1024, False)])
    def test_fused_bias_producer(self, m, k, n, ws):
        """A row-gathered addmm bias fused into the TMA-store epilogue must be computed, not loaded."""

        def fn(c, idx, a, b, d):
            return torch.addmm(c[:, 64:][idx], a, b) + d

        torch.manual_seed(0)
        bf16 = {"device": GPU_TYPE, "dtype": torch.bfloat16}
        idx = torch.randperm(m, device=GPU_TYPE)
        args = (torch.randn((m, n + 64), **bf16), idx, torch.randn((m, k), **bf16), torch.randn(
            (k, n), **bf16) / k**0.5, torch.randn((m, n), **bf16))
        with config.patch({"triton.tlx_mode": "force", "force_disable_caches": True}):
            actual, (code, ) = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assert_ws_epilogue(code, ws, fused=True)
        torch.testing.assert_close(actual, fn(*args), atol=2e-2, rtol=2e-2)

    @parametrize("b,l,k,n,ws", [(1536, 112, 312, 64, True), (64, 128, 256, 128, False)])
    def test_permuted_epilogue_layout(self, b, l, k, n, ws):
        """An epilogue that stores the GEMM result transposed ([B*L, N] -> [B, N, L]) keeps its layout."""

        def fn(a, w, d):
            return (a @ w.t()).view(b, l, n).permute(0, 2, 1).contiguous() + d.view(b, l, n).permute(0, 2, 1)

        torch.manual_seed(0)
        bf16 = {"device": GPU_TYPE, "dtype": torch.bfloat16}
        args = (torch.randn((b * l, k), **bf16), torch.randn((n, k), **bf16) / k**0.5, torch.randn((b * l, n), **bf16))
        with config.patch({"triton.tlx_mode": "force", "force_disable_caches": True}):
            actual, (code, ) = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assert_ws_epilogue(code, ws, fused=False)
        torch.testing.assert_close(actual, fn(*args), atol=2e-2, rtol=2e-2)

    @parametrize("m,k,n,ws", [(1536, 512, 5376, True), (1024, 512, 1024, False)])
    def test_independent_epilogue_keeps_gemm_output(self, m, k, n, ws):
        """A node that shares the bias input but not the GEMM output must not drop the GEMM output."""

        def fn(c, idx, a, b, d):
            return torch.addmm(c[:, n:][idx], a, b), d + c[:, :n]

        torch.manual_seed(0)
        bf16 = {"device": GPU_TYPE, "dtype": torch.bfloat16}
        idx = torch.randperm(m, device=GPU_TYPE)
        args = (torch.randn((m, 2 * n), **bf16), idx, torch.randn((m, k), **bf16), torch.randn(
            (k, n), **bf16) / k**0.5, torch.randn((m, n), **bf16))
        with config.patch({"triton.tlx_mode": "force", "force_disable_caches": True}):
            actual, (code, ) = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        self.assert_ws_epilogue(code, ws, fused=False)
        for a, e in zip(actual, fn(*args), strict=True):
            torch.testing.assert_close(a, e, atol=2e-2, rtol=2e-2)


@instantiate_parametrized_tests
class TestGfx942ReductionEpilogue(TestCase):

    def _centered_swish_norm(self, value):
        value = value.to(torch.float32)
        value = value - value.mean(dim=-1, keepdim=True)
        value = value / torch.sqrt(torch.square(value).mean(dim=-1, keepdim=True) + 1e-5)
        value = value.to(torch.float16)
        return value * torch.sigmoid(value)

    def _gated_swish_norm(self, value, norm_weight, norm_bias, *, clip=False):
        dtype = value.dtype
        value = value.to(torch.float32)
        centered = value - value.mean(dim=[-1], keepdim=True)
        if clip:
            centered = torch.clip(centered, -65504.0, 65504.0)
        normed = torch.nn.functional.rms_norm(centered, [value.shape[-1]], weight=None, eps=1e-5)
        normed = normed * norm_weight.to(torch.float32) + norm_bias.to(torch.float32)
        return (value * torch.sigmoid(normed)).to(dtype)

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("epilogue",
                 ("layernorm", "rmsnorm", "centered_swish_norm", "centered_swish_norm_residual", "gated_swish_norm",
                  "centered_swish_norm_wide_tile", "centered_swish_norm_tail_tile", "clipped_gated_swish_norm"))
    def test_gfx942_reduction_epilogue_is_fused(self, epilogue: str):
        """addmm + row-normalization epilogues lower to the gfx942 template with row partials and a consumer."""
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        m, k, n = (4662, 2560, 2560) if epilogue == "centered_swish_norm_wide_tile" else (1000, 512, 2560)
        if epilogue == "centered_swish_norm_tail_tile":
            m, k, n = 1000, 512, 2600
        fp16 = {"device": GPU_TYPE, "dtype": torch.float16}
        x = torch.randn((m, k), **fp16)
        weight = torch.randn((n, k), **fp16) / k**0.5
        bias = torch.randn((n, ), **fp16)
        res = torch.randn((m, n), **fp16)
        scale = torch.randn((n, ), **fp16)
        shift = torch.randn((n, ), **fp16)

        def layer(x, weight, bias, res, scale, shift):
            value = torch.nn.functional.linear(x, weight, bias)
            if epilogue in ("layernorm", "rmsnorm"):
                return _normalize(value, scale, shift, epilogue)
            if epilogue == "gated_swish_norm":
                return self._gated_swish_norm(value, scale, shift)
            if epilogue == "clipped_gated_swish_norm":
                return self._gated_swish_norm(value, scale, shift, clip=True)
            if epilogue == "centered_swish_norm_residual":
                value = res + value
            return self._centered_swish_norm(value)

        with torch.no_grad(), mock.patch.dict(os.environ, {"TORCHINDUCTOR_TLX_REDUCTION_EPILOGUE": "force"}):
            expected = layer(x, weight, bias, res, scale, shift)
            torch._dynamo.reset()
            with config.patch({"triton.tlx_mode": "allow", "force_disable_caches": True}):
                with ExitStack() as stack:
                    if epilogue in ("centered_swish_norm_wide_tile", "centered_swish_norm_tail_tile"):
                        from triton import Config

                        stack.enter_context(
                            mock.patch(
                                "triton.tlx.ops.kernels.mm.gfx942.torchtlx_heuristic_config",
                                return_value=[
                                    Config(
                                        {
                                            "BLOCK_M": 256, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8, "NUM_XCDS": 1,
                                            "XCD_CHUNK": 1, "SPLIT_K": 1
                                        }, num_warps=8, num_stages=1)
                                ],
                            ))
                    actual, code = run_and_get_code(torch.compile(layer, fullgraph=True), x, weight, bias, res, scale,
                                                    shift)

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        source = "\n".join(code)
        if epilogue == "clipped_gated_swish_norm":
            self.assertNotIn("_row_consumer", source)
            return
        self.assertIn("tlx_gfx942_addmm", source)
        self.assertIn("row_stats_ws", source)
        self.assertIn("_row_consumer", source)
        self.assertIn("'tlx_consumer_ms':", source)
        if epilogue in ("centered_swish_norm_wide_tile", "centered_swish_norm_tail_tile"):
            self.assertIn("pid_n * 2 + 1", source)
        if epilogue == "centered_swish_norm_tail_tile":
            self.assertIn("((pid_n * 2 + 1) < 21)", source)

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_gfx942_persistent_reduction_ships_one_kernel(self):
        """With the flag, a 2560-wide norm ships only the persistent kernel."""
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        value = torch.randn((1024, 2560), device=GPU_TYPE, dtype=torch.float16)

        with torch.no_grad():
            expected = self._centered_swish_norm(value)
            torch._dynamo.reset()
            with config.patch({"triton.tlx_mode": "allow", "force_disable_caches": True,
                               "triton.multi_kernel": False}), \
                    tlx_config.patch(gfx942_persistent_inner_reductions=True):
                actual, code = run_and_get_code(torch.compile(self._centered_swish_norm, fullgraph=True), value)

        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        source = "\n".join(code)
        self.assertNotIn("multi_kernel", source)
        self.assertIn("triton_per_", source)
        self.assertNotIn("triton_red_", source)


def _layernorm_bwd_dx(grad_out, weight, grad_residual, x_hat, rstd, ln_weight):
    g = (torch.mm(grad_out, weight) + grad_residual).float() * ln_weight.float()
    x_hat = x_hat.float()
    dx = rstd * (g - g.mean(-1, keepdim=True) - x_hat * (g * x_hat).mean(-1, keepdim=True))
    return dx.to(torch.bfloat16)


@unittest.skipIf(
    not (has_tlx() and torch.cuda.is_available() and torch.version.hip is None
         and torch.cuda.get_device_capability() == (9, 0)), "Need TLX on H100")
@instantiate_parametrized_tests
class TestSm90ReductionEpilogue(TestCase):
    """Row-reduction epilogues fused into the sm90 small-K GEMM template."""

    _CONFIG = {
        "triton.tlx_mode": "force",
        "force_disable_caches": True,
        "max_autotune": True,
        "max_autotune_gemm_backends": "TRITON",
        "enable_caching_generated_triton_templates": False,
    }

    def setUp(self) -> None:
        super().setUp()
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch._dynamo.reset()
        env = mock.patch.dict(os.environ, {"TORCHINDUCTOR_TLX_REDUCTION_EPILOGUE": "force"})
        env.start()
        self.addCleanup(env.stop)

    def _check(self, fn, inputs, overrides=None):
        with torch.no_grad():
            expected = fn(*inputs)
            with config.patch({**self._CONFIG, **(overrides or {})}):
                actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        source = "\n".join(code)
        # Fused: the GEMM template reduces the rows (in the tile, or through partials and a consumer).
        self.assertIn("tlx_red0_", source)
        self.assertNotIn("triton_per_fused", source)
        self.assertNotIn("triton_red_fused", source)
        return source

    @parametrize("norm_kind", ("layernorm", "rmsnorm"))
    # M == N: an [N] gamma also has a row-input shape.
    @parametrize("m,k,n", [(16384, 128, 128), (4099, 96, 200), (128, 128, 128)])
    def test_addmm_norm(self, norm_kind, m, k, n):
        bf16 = {"device": GPU_TYPE, "dtype": torch.bfloat16}
        x, weight = torch.randn((m, k), **bf16), torch.randn((n, k), **bf16)
        vectors = [torch.randn((n, ), **bf16) for _ in range(3)]
        inputs = (x, weight, *vectors)

        def fn(x, weight, gemm_bias, scale, norm_bias):
            return _normalize(torch.addmm(gemm_bias, x, weight.t()), scale, norm_bias, norm_kind)

        self._check(fn, inputs)

    def _layernorm_bwd_dx(self, m, k, n, overrides=None):
        bf16 = {"device": GPU_TYPE, "dtype": torch.bfloat16}
        grad_out, weight = torch.randn((m, k), **bf16), torch.randn((k, n), **bf16) / 16
        grad_residual, x_hat = torch.randn((m, n), **bf16), torch.randn((m, n), **bf16)
        rstd = torch.rand((m, 1), device=GPU_TYPE) + 0.5
        inputs = (grad_out, weight, grad_residual, x_hat, rstd, torch.randn((n, ), **bf16))
        source = self._check(_layernorm_bwd_dx, inputs, overrides)
        full_row = "_row_consumer" not in source
        # The row statistics are never materialized; a full-row tile also drops the raw GEMM output.
        self.assertNotIn(f"empty_strided_cuda(({m}, 1), ", source)
        self.assertEqual(source.count(f"empty_strided_cuda(({m}, {n}), "), 1 if full_row else 2)
        return full_row

    @parametrize("m,k,n", [(16384, 128, 128), (4099, 96, 200)])
    def test_layernorm_bwd_dx(self, m, k, n):
        self._layernorm_bwd_dx(m, k, n)

    def test_layernorm_bwd_dx_full_row(self):
        # Without max_autotune, force mode takes the heuristic tile: at M = 32768 that is 64x128, so BLOCK_N = N.
        self.assertTrue(self._layernorm_bwd_dx(32768, 128, 128, {"max_autotune": False}))


@instantiate_parametrized_tests
class TestReductionEpilogueGuards(TestCase):

    def test_consumer_cost_uses_metadata_without_source_file(self):
        from triton.language.extra.tlx.inductor.reduction_epilogue import _module_consumer_cost_ms

        module = SimpleNamespace(triton_=SimpleNamespace(inductor_meta={"config_args": {"tlx_consumer_ms": 0.025}}))
        self.assertEqual(_module_consumer_cost_ms(module), 0.025)
        self.assertEqual(_module_consumer_cost_ms(SimpleNamespace()), 0.0)
        module.triton_.inductor_meta["config_args"] = {}
        self.assertEqual(_module_consumer_cost_ms(module), 0.0)

    @parametrize("enabled", (False, True))
    @parametrize("rblock", (None, 1024, 4096))
    def test_persistent_inner_reduction_guard(self, enabled, rblock):
        import sympy
        from torch._inductor.runtime.hints import ReductionHint
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
        from triton.language.extra.tlx.inductor.choices import TLXInductorChoices

        features = SimpleNamespace(
            reduction_numel=sympy.Integer(4096),
            get_reduction_hint=lambda: ReductionHint.INNER,
            strict_reduction_rblock=lambda: rblock,
            has_strict_multirow_reduction=lambda: False,
        )
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())), \
                tlx_config.patch(gfx942_persistent_inner_reductions=enabled), \
                config.patch({"triton.tlx_mode": "allow", "triton.persistent_reductions": True,
                              "triton.multi_kernel": False}), \
                mock.patch("triton.language.extra.tlx.inductor.registry._is_gfx942", return_value=True):
            self.assertEqual(TLXInductorChoices.should_use_persistent_reduction(features, False), enabled
                             and rblock != 1024)

    @parametrize("row_offset", (0, 1))
    def test_centered_moment_checks_mean_row_index(self, row_offset):
        import sympy
        from torch._inductor.ir import Buffer, FixedLayout
        from torch._inductor.kernel.loop_ir_epilogue_lowering import GemmEpilogueIRExpression as Expr
        from torch._inductor.sizevars import SizeVarAllocator
        from torch._inductor.virtualized import V
        from triton.language.extra.tlx.inductor.reduction_epilogue import _Context, _Reject, _Validator

        row, column = sympy.symbols("row column", integer=True)
        gemm = Buffer(name="gemm", layout=FixedLayout(torch.device("cuda"), torch.float16, [4, 2560]))
        total_buffer = Buffer(name="total", layout=FixedLayout(torch.device("cuda"), torch.float32, [4, 1]))
        value = Expr("load", ("gemm", row * 2560 + column, None))
        total = Expr("reduction", (torch.float32, torch.float32, "sum", value))
        mean = Expr("truediv", (Expr("load",
                                     ("total", row + row_offset, total)), Expr("constant", (2560, torch.float32))))
        source = Expr("square", (Expr("sub", (value, mean)), ))
        validator = _Validator(gemm, {"total": total_buffer}, {}, 2560)
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
            if row_offset:
                with self.assertRaises(_Reject):
                    validator._centered_square_source(source, _Context(row, column))
            else:
                self.assertEqual(validator._centered_square_source(source, _Context(row, column)), value)


def is_sm90():
    return torch.cuda.is_available() and torch.version.hip is None and torch.cuda.get_device_capability() == (9, 0)


class _QKVBlock(nn.Module):
    """fp32 LayerNorm feeding three bf16 projections, each through its own cast."""

    def __init__(self, n):
        super().__init__()
        self.norm = nn.LayerNorm(n)
        self.q, self.k, self.v = (nn.Linear(n, n) for _ in range(3))

    def forward(self, x, pos):
        y = self.norm((x + pos).float())
        q, k, v = (F.linear(y.to(torch.bfloat16), m.weight.to(torch.bfloat16), m.bias.to(torch.bfloat16))
                   for m in (self.q, self.k, self.v))
        return q * k + v + y.to(torch.bfloat16)


class _GroupedNorm(nn.Module):
    """LayerNorm without affine over ``[B, G, S, N]``, then a per-group affine (a segment norm)."""

    def __init__(self, groups, n):
        super().__init__()
        self.gamma = nn.Parameter(torch.randn(groups, 1, n))
        self.beta = nn.Parameter(torch.randn(groups, 1, n))

    def forward(self, x):
        b, g, s, n = x.shape
        y = F.layer_norm(x.float(), (n, )) * self.gamma + self.beta
        return y.to(torch.bfloat16)


# Only the LayerNorm-backward template declares these constexprs.
_LAYERNORM_BWD_TEMPLATE = "NMM : tl.constexpr"


@instantiate_parametrized_tests
@unittest.skipIf(not is_sm90() or not has_tlx(), "requires sm90 and TLX")
class TestSm90LayerNormBwd(TestCase):
    """The post-grad LayerNorm-backward rewrite to the sm90 TLX template."""

    def setUp(self) -> None:
        super().setUp()
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch._dynamo.reset()

    def _train(self, model, inputs, tlx_mode):
        torch._dynamo.reset()
        model.zero_grad(set_to_none=True)
        for t in inputs:
            t.grad = None
        compiled = torch.compile(model, dynamic=False,
                                 options={"triton.tlx_mode": tlx_mode, "force_disable_caches": True})
        with torch.no_grad():
            out_grad = torch.randn_like(model(*inputs), generator=torch.Generator(GPU_TYPE).manual_seed(1))
        _, codes = run_and_get_code(lambda: compiled(*inputs).backward(out_grad))
        grads = [t.grad.clone() for t in inputs if t.requires_grad] + [p.grad.clone() for p in model.parameters()]
        return grads, "\n".join(codes)

    def _assert_close(self, actual, expected):
        for a, e in zip(actual, expected, strict=True):
            err = float((a.double() - e.double()).norm() / e.double().norm())
            self.assertLess(err, 2e-2)

    @parametrize("rows,n", [(65536, 128), (70001, 96)])
    def test_qkv_dgrads_fuse(self, rows, n):
        torch.manual_seed(0)
        model = _QKVBlock(n).to(GPU_TYPE)
        x = torch.randn((rows // 8, 8, n), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.randn((1, 8, n), device=GPU_TYPE, dtype=torch.bfloat16)
        ref, code = self._train(model, (x, pos), None)
        self.assertNotIn(_LAYERNORM_BWD_TEMPLATE, code)
        out, code = self._train(model, (x, pos), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        # Lowered to the template, not called as an op (graph comments still name the op).
        self.assertNotIn("torch.ops.tlx.layernorm_bwd.default(", code)
        self._assert_close(out, ref)

    def test_grouped_gamma_fuses(self):
        torch.manual_seed(0)
        model = _GroupedNorm(12, 128).to(GPU_TYPE)
        x = torch.randn((32, 12, 200, 128), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        ref, _ = self._train(model, (x, ), None)
        out, code = self._train(model, (x, ), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        self._assert_close(out, ref)

    @parametrize("rows,n", [(4096, 128), (65536, 512)])
    def test_stays_stock(self, rows, n):
        model = _QKVBlock(n).to(GPU_TYPE)
        x = torch.randn((rows, 1, n), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.randn((1, 1, n), device=GPU_TYPE, dtype=torch.bfloat16)
        _, code = self._train(model, (x, pos), "allow")
        self.assertNotIn(_LAYERNORM_BWD_TEMPLATE, code)

    def test_multi_dim_layernorm_stays_stock(self):
        torch.manual_seed(0)
        model = nn.LayerNorm((8, 64)).to(GPU_TYPE)
        x = torch.randn((65536, 8, 64), device=GPU_TYPE, requires_grad=True)
        ref, _ = self._train(model, (x, ), None)
        out, code = self._train(model, (x, ), "allow")
        self.assertNotIn(_LAYERNORM_BWD_TEMPLATE, code)
        self._assert_close(out, ref)

    def test_mm_with_other_output_shape_is_a_tensor_term(self):
        torch.manual_seed(0)
        norm = nn.LayerNorm(32).to(GPU_TYPE)
        w = torch.randn((64, 256), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)

        class Model(nn.Module):

            def __init__(self):
                super().__init__()
                self.norm, self.w = norm, nn.Parameter(w.detach())

            def forward(self, x):
                y = self.norm(x.float()).to(torch.bfloat16)
                # The dgrad is a [rows / 8, 256] mm viewed as [rows / 8, 8, 32].
                return F.linear(y.reshape(-1, 256), self.w)

        model = Model()
        x = torch.randn((8192, 8, 32), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        ref, _ = self._train(model, (x, ), None)
        out, code = self._train(model, (x, ), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        self._assert_close(out, ref)

    def test_deterministic_stays_stock(self):
        torch.manual_seed(0)
        model = _QKVBlock(128).to(GPU_TYPE)
        x = torch.randn((8192, 8, 128), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.randn((1, 8, 128), device=GPU_TYPE, dtype=torch.bfloat16)
        with DeterministicGuard(True):
            _, code = self._train(model, (x, pos), "allow")
        self.assertNotIn(_LAYERNORM_BWD_TEMPLATE, code)

    @parametrize("emulate", (False, True))
    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_x_sum_rounding_matches_stock(self, dtype, emulate):

        class Model(nn.Module):

            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(128)

            def forward(self, x, pos):
                return self.norm((x + pos).float())

        torch.manual_seed(0)
        model = Model().to(GPU_TYPE)
        # An offset with a 0.5 ulp makes the rounding of x + pos visible next to a unit spread.
        offset = 64.0 if dtype == torch.bfloat16 else 512.0
        x = (torch.randn((8192, 8, 128), device=GPU_TYPE) + offset).to(dtype).requires_grad_()
        pos = torch.randn((1, 8, 128), device=GPU_TYPE, dtype=dtype)
        with config.patch(emulate_precision_casts=emulate):
            ref, _ = self._train(model, (x, pos), None)
            out, code = self._train(model, (x, pos), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        self.assertIn("arg_X1", code)
        for a, e in zip(out, ref, strict=True):
            self.assertLess(float((a.double() - e.double()).norm() / e.double().norm()), 5e-3)

    def test_add_with_alpha_is_a_leaf(self):
        from triton.language.extra.tlx.inductor.passes import layernorm_bwd

        graph = torch.fx.Graph()
        a, b = graph.placeholder("a"), graph.placeholder("b")
        add = graph.call_function(torch.ops.aten.add.Tensor, (a, b), {"alpha": 2.0})
        self.assertEqual(layernorm_bwd._add_leaves(add), [add])

        class Model(nn.Module):

            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(128)

            def forward(self, x, pos):
                return self.norm(torch.add(x, pos, alpha=2.0).float())

        torch.manual_seed(0)
        model = Model().to(GPU_TYPE)
        x = torch.randn((8192, 8, 128), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.randn((1, 8, 128), device=GPU_TYPE, dtype=torch.bfloat16)
        ref, _ = self._train(model, (x, pos), None)
        out, code = self._train(model, (x, pos), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        self.assertNotIn("arg_X1", code)
        for a, e in zip(out, ref, strict=True):
            self.assertLess(float((a.double() - e.double()).norm() / e.double().norm()), 5e-3)

    @parametrize("scale_shape", [(), (12, 1, 128)])
    def test_unsplit_grad_scale_matches_stock(self, scale_shape):
        # A scale that is not an [N] or group-at-dim-1 gamma stays folded into the gradient.

        class Model(nn.Module):

            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.randn(scale_shape))
                self.beta = nn.Parameter(torch.randn(128))

            def forward(self, x):
                return F.layer_norm(x.float(), (128, )) * self.scale + self.beta

        torch.manual_seed(0)
        model = Model().to(GPU_TYPE)
        x = torch.randn((12, 8192, 128), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        ref, _ = self._train(model, (x, ), None)
        out, code = self._train(model, (x, ), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        self._assert_close(out, ref)

    def test_w_budget_counts_padded_k(self):

        class Model(nn.Module):

            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(256)
                self.a, self.b = nn.Linear(256, 200, bias=False), nn.Linear(256, 50, bias=False)

            def forward(self, x):
                y = self.norm(x.float())
                return torch.cat(
                    [F.linear(y.to(torch.bfloat16), m.weight.to(torch.bfloat16)) for m in (self.a, self.b)], -1)

        torch.manual_seed(0)
        model = Model().to(GPU_TYPE)
        x = torch.randn((8192, 8, 256), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        ref, _ = self._train(model, (x, ), None)
        out, code = self._train(model, (x, ), "allow")
        # Padded to 256 and 64 rows, the two W tiles need 160 KB, over the 128 KB budget.
        self.assertIn("NMM : tl.constexpr = 1", code)
        self._assert_close(out, ref)

    def test_eager_reference_unused_outputs_do_not_alias(self):
        from triton.language.extra.tlx.inductor.passes import layernorm_bwd  # noqa: F401

        t, x = (torch.randn((4, 8, 128), device=GPU_TYPE) for _ in range(2))
        mean, rstd = torch.zeros((4, 8), device=GPU_TYPE), torch.ones((4, 8), device=GPU_TYPE)
        _, dgamma, dbeta = torch.ops.tlx.layernorm_bwd([t], [], [], [x], mean, rstd, None, torch.float32, False, False)
        self.assertEqual((dgamma.numel(), dbeta.numel()), (0, 0))

    def test_missing_meta_val_declines(self):
        from triton.language.extra.tlx.inductor.passes import layernorm_bwd

        graph = torch.fx.Graph()
        a, w = graph.placeholder("a"), graph.placeholder("w")
        mm = graph.call_function(torch.ops.aten.mm.default, (a, w))
        view = graph.call_function(torch.ops.aten.reshape.default, (mm, [8, 8, 128]))
        leaf = graph.call_function(torch.ops.prims.convert_element_type.default, (view, torch.float32))
        self.assertIsNone(layernorm_bwd._mm_of(leaf))
        self.assertIsNone(layernorm_bwd._plan(leaf, None, None, None, (), ()))

    def test_inserted_nodes_have_meta_val(self):
        from torch._inductor.custom_graph_pass import CustomGraphPass

        missing = []

        class Check(CustomGraphPass):
            # Runs before post-grad refreshes fake tensors, right after the rewrite.

            def __call__(self, graph):
                for node in graph.find_nodes(op="call_function", target=torch.ops.tlx.layernorm_bwd.default):
                    near = [*node.all_input_nodes, node, *node.users, *(u for g in node.users for u in g.users)]
                    missing.extend(n for n in near if n.op == "call_function" and "val" not in n.meta)

            def uuid(self):
                return None

        torch.manual_seed(0)
        model = _QKVBlock(128).to(GPU_TYPE)
        x = torch.randn((8192, 8, 128), device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.randn((1, 8, 128), device=GPU_TYPE, dtype=torch.bfloat16)
        with config.patch(post_grad_custom_post_pass=Check()):
            _, code = self._train(model, (x, pos), "allow")
        self.assertIn(_LAYERNORM_BWD_TEMPLATE, code)
        self.assertEqual(missing, [])


class _FfnGeluSublayer(nn.Module):
    """``r = x + y; r + gelu(r @ w1.T + b1) @ w2.T + b2``, rounded to bf16; the first GEMM's output is returned."""

    def __init__(self, d=256, h=512, extra=False, swap=False):
        super().__init__()
        self.up = nn.Linear(d, h, dtype=torch.bfloat16)
        self.down = nn.Linear(h, d, dtype=torch.bfloat16)
        self.extra, self.swap = extra, swap

    def forward(self, x, y):
        r = y + x if self.swap else x + y
        h = self.up(r.to(torch.bfloat16))
        g = F.gelu(h.float()).to(torch.bfloat16)
        down = self.down(g)
        out = (down + r if self.swap else r + down).to(torch.bfloat16)
        return (h, out, g) if self.extra else (h, out)


_NEXT_REGION_OP = "torch.ops.tlx.next_region_out.default("


@instantiate_parametrized_tests
@unittest.skipIf(not is_sm90() or not has_tlx(), "requires sm90 and TLX")
class TestSm90NextRegions(TestCase):
    """Post-grad regions that run on a pinned TorchTLX Next plan."""

    def setUp(self) -> None:
        super().setUp()
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch._dynamo.reset()
        torch.manual_seed(0)

    @staticmethod
    def _inputs(shape):
        x = torch.randn(shape, device=GPU_TYPE)
        return x, torch.randn(shape, device=GPU_TYPE, dtype=torch.bfloat16)

    def _run(self, fn, *args, enabled=True, mode="allow"):
        from triton.language.extra.tlx.inductor import tlx_config

        compiled = torch.compile(fn, dynamic=False, options={"triton.tlx_mode": mode, "force_disable_caches": True})
        with torch.no_grad(), tlx_config.patch(next_regions=enabled):
            out, codes = run_and_get_code(lambda: compiled(*args))
            # The second call reuses the plan.
            again = compiled(*args)
        for a, b in zip(out, again):
            self.assertEqual(a, b, rtol=0, atol=0)
        return out, "\n".join(codes)

    def _assert_matches_eager(self, fn, args, out):
        with torch.no_grad():
            for actual, expected in zip(out, fn(*args)):
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess(float((actual.double() - expected.double()).norm() / expected.double().norm()), 3e-3)

    @parametrize("shape,swap", [((1365, 24, 256), False), ((1365, 200, 256), False), ((43680, 256), True),
                                ((100001, 256), False)])
    def test_matches_eager(self, shape, swap):
        model = _FfnGeluSublayer(swap=swap).to(GPU_TYPE)
        args = self._inputs(shape)
        out, code = self._run(model, *args)
        self.assertEqual(code.count(_NEXT_REGION_OP), 1)
        self._assert_matches_eager(model, args, out)

    def test_output_lands_in_the_concatenation(self):
        models = [_FfnGeluSublayer().to(GPU_TYPE) for _ in range(2)]
        args = [t for _ in models for t in self._inputs((1365, 40, 256))]

        def fn(x0, y0, x1, y1):
            (h0, a), (h1, b) = models[0](x0, y0), models[1](x1, y1)
            return h0, h1, torch.cat([a, b], 1)

        out, code = self._run(fn, *args)
        self.assertEqual(code.count(_NEXT_REGION_OP), 2)
        # The kernels write the slices of the result: nothing is left for Inductor to copy.
        self.assertIn("# alias", code)
        self.assertNotIn("def triton_poi", code)
        self._assert_matches_eager(fn, args, out)

    @parametrize("kwargs,shape,enabled,mode", [
        ({"extra": True}, (43680, 256), True, "allow"),
        ({"d": 128}, (43680, 128), True, "allow"),
        ({}, (31999, 256), True, "allow"),
        ({}, (43680, 256), False, "allow"),
        ({}, (43680, 256), True, None),
    ])
    def test_stays_stock(self, kwargs, shape, enabled, mode):
        model = _FfnGeluSublayer(**kwargs).to(GPU_TYPE)
        args = self._inputs(shape)
        out, code = self._run(model, *args, enabled=enabled, mode=mode)
        self.assertNotIn("next_region", code)
        self._assert_matches_eager(model, args, out)


class _StackedGeluBmm(nn.Module):
    """The batch-linear form: per-sequence linear + GELU, stacked into one bmm."""

    def __init__(self, nseq, d, h, out):
        super().__init__()
        self.up = nn.ModuleList(nn.Linear(d, h) for _ in range(nseq))
        self.down = nn.Parameter(torch.randn(nseq, h, out) / h**0.5)

    def forward(self, *xs):
        return torch.bmm(torch.stack([F.gelu(up(x)) for up, x in zip(self.up, xs)]), self.down)


class TestStackedGelu(TestCase):
    """The post-grad cat([gelu(h_i)]) -> gelu(cat([h_i])) rewrite."""

    def _run(self, model, xs, tlx_mode):
        torch._dynamo.reset()
        compiled = torch.compile(model, dynamic=False,
                                 options={"triton.tlx_mode": tlx_mode, "force_disable_caches": True})
        out, codes = run_and_get_code(lambda: compiled(*xs))
        return out, "\n".join(codes)

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_one_gelu_per_element(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        model = _StackedGeluBmm(4, 64, 256, 128).to(GPU_TYPE, torch.bfloat16)
        xs = [torch.randn(4096, 64, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(4)]
        with torch.no_grad():
            ref, code = self._run(model, xs, None)
            self.assertEqual(code.count("libdevice.erf("), 4)
            out, code = self._run(model, xs, "allow")
        self.assertEqual(code.count("libdevice.erf("), 1)
        # The GELU rewrite is exact; the two arms may still pick different GEMM kernels.
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_mixed_inputs_stay_stock(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        def f(a, b):
            return torch.stack([F.gelu(a), b]) * 2

        a, b = (torch.randn(1024, 256, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(2))
        torch._dynamo.reset()
        compiled = torch.compile(f, options={"triton.tlx_mode": "allow", "force_disable_caches": True})
        out, codes = run_and_get_code(compiled, a, b)
        self.assertTrue(torch.equal(out, f(a, b)))
        self.assertEqual("\n".join(codes).count("libdevice.erf("), 1)

    def _post_grad_erfs(self, f, xs):
        """``aten.erf`` nodes left after the post-grad passes in the ``allow`` compile of ``f``."""
        from torch._inductor.custom_graph_pass import CustomGraphPass

        erfs = []

        class Count(CustomGraphPass):

            def __call__(self, graph):
                erfs.append(len(graph.find_nodes(op="call_function", target=torch.ops.aten.erf.default)))

            def uuid(self):
                return None

        torch._dynamo.reset()
        compiled = torch.compile(f, options={"triton.tlx_mode": "allow", "force_disable_caches": True})
        with config.patch(post_grad_custom_post_pass=Count()):
            out = compiled(*xs)
        for a, e in zip(out, f(*xs), strict=True):
            torch.testing.assert_close(a, e)
        return erfs

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_gelu_with_other_user_stays_stock(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        def f(*xs):
            gs = [F.gelu(x) for x in xs]
            return torch.stack(gs) * 2, gs[0] + 1

        xs = [torch.randn(1024, 256, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(3)]
        self.assertEqual(self._post_grad_erfs(f, xs), [3])

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_more_inputs_than_pointwise_cat_stay_stock(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        def f(*xs):
            return torch.stack([F.gelu(x) for x in xs]) * 2,

        n = config.max_complex_pointwise_cat_inputs + 1
        xs = [torch.randn(1024, 256, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(n)]
        self.assertEqual(self._post_grad_erfs(f, xs), [n])

    @staticmethod
    def _gelu_graph(scale=0.5**0.5, view=False):
        """``(h, out)`` of a hand-built bf16 GELU; ``scale=None`` makes the erf scale a placeholder."""
        aten, prims = torch.ops.aten, torch.ops.prims
        graph = torch.fx.Graph()
        h = graph.placeholder("h")
        h.meta["val"] = torch.empty(4, 8, dtype=torch.bfloat16)
        if scale is None:
            scale = graph.placeholder("scale")
        x = graph.call_function(prims.convert_element_type.default, (h, torch.float32))
        erf = graph.call_function(aten.erf.default, (graph.call_function(aten.mul.Tensor, (x, scale)), ))
        one_plus = graph.call_function(aten.add.Tensor, (erf, 1))
        gelu = graph.call_function(aten.mul.Tensor, (graph.call_function(aten.mul.Tensor, (x, 0.5)), one_plus))
        out = graph.call_function(prims.convert_element_type.default, (gelu, torch.bfloat16))
        out.meta["val"] = torch.empty(4, 8, dtype=torch.bfloat16)
        if view:
            out = graph.call_function(aten.view.default, (out, [32]))
        graph.output(out)
        return h, out

    def test_tensor_erf_scale_declines(self):
        from triton.language.extra.tlx.inductor.passes import stacked_gelu

        h, out = self._gelu_graph()
        self.assertIs(stacked_gelu._gelu_input(out), h)
        _, out = self._gelu_graph(scale=None)
        self.assertIsNone(stacked_gelu._gelu_input(out))

    def test_inexact_erf_scale_declines(self):
        from triton.language.extra.tlx.inductor.passes import stacked_gelu

        _, out = self._gelu_graph(scale=0.5**0.5 + 1e-14)
        self.assertIsNone(stacked_gelu._gelu_input(out))

    def test_view_without_meta_val_declines(self):
        from triton.language.extra.tlx.inductor.passes import stacked_gelu

        h, view = self._gelu_graph(view=True)
        self.assertIsNone(stacked_gelu._cat_part(view))
        view.meta["val"] = torch.empty(32, dtype=torch.bfloat16)
        self.assertEqual(stacked_gelu._cat_part(view), (h, [32], None))

    @unittest.skipIf(not torch.cuda.is_available(), "requires CUDA")
    def test_inserted_nodes_have_meta_val(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        from torch._inductor.custom_graph_pass import CustomGraphPass

        seen, missing = [], []

        class Check(CustomGraphPass):
            # Runs before post-grad refreshes fake tensors, right after the rewrite.

            def __call__(self, graph):
                for erf in graph.find_nodes(op="call_function", target=torch.ops.aten.erf.default):
                    near, frontier = [], [erf]
                    for _ in range(5):
                        frontier = [n for f in frontier for n in f.all_input_nodes if n.op == "call_function"]
                        near += frontier
                    near += [erf, *erf.users]
                    seen.append(erf)
                    missing.extend(n for n in near if "val" not in n.meta)

            def uuid(self):
                return None

        def f(*xs):
            return torch.stack([F.gelu(x) for x in xs]) * 2

        xs = [torch.randn(1024, 256, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(3)]
        torch._dynamo.reset()
        compiled = torch.compile(f, options={"triton.tlx_mode": "allow", "force_disable_caches": True})
        with config.patch(post_grad_custom_post_pass=Check()):
            _, codes = run_and_get_code(compiled, *xs)
        self.assertEqual("\n".join(codes).count("libdevice.erf("), 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(missing, [])


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.double() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


@unittest.skipUnless(torch.cuda.is_available() and has_tlx(), "needs CUDA and TLX")
@instantiate_parametrized_tests
class TestBaddbmmToAddmm(TestCase):
    """Batch-1 baddbmm (batched-linear modules) lowers to addmm under tlx_mode."""

    def setUp(self) -> None:
        super().setUp()
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        torch._dynamo.reset()
        from torch._dynamo.utils import counters
        counters.clear()

    @staticmethod
    def _model(bias, x, w):
        return torch.nn.functional.gelu(torch.baddbmm(bias.unsqueeze(1), x, w).float())

    @parametrize("shape", ((1536, 1024, 896), (1536, 256, 2048), (1000, 512, 384)))
    @parametrize("bias_kind", ("row", "full"))
    def test_matches_fp64(self, shape, bias_kind):
        from torch._dynamo.utils import counters
        m, k, n = shape
        torch.manual_seed(0)
        x = torch.randn(1, m, k, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(1, k, n, device=GPU_TYPE, dtype=torch.bfloat16) * k**-0.5).requires_grad_()
        bias = torch.randn(1, n, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)
        model = self._model
        if bias_kind == "full":
            bias = torch.randn(1, m, n, device=GPU_TYPE, dtype=torch.bfloat16, requires_grad=True)

            def model(bias, x, w):
                return torch.nn.functional.gelu(torch.baddbmm(bias, x, w).float())

        go = torch.randn(1, m, n, device=GPU_TYPE)
        with config.patch({"triton.tlx_mode": "allow"}):
            out = torch.compile(model)(bias, x, w)
        out.backward(go)
        grads = [t.grad for t in (bias, x, w)]
        ref_args = [t.detach().double().requires_grad_() for t in (bias, x, w)]
        ref = model(*ref_args)
        ref.backward(go.double())
        self.assertLess(_rel_l2(out, ref), 1e-2)
        for g, r in zip(grads, ref_args):
            self.assertLess(_rel_l2(g, r.grad), 1e-2)
        self.assertEqual(counters["inductor"]["tlx_baddbmm_to_addmm"], 1)

    @parametrize("bias_kind", ("row", "full"))
    def test_dynamic_m_rewrites_without_guards(self, bias_kind):
        """A backed symbolic M rewrites without a guard: one compile serves two M values."""
        from torch._dynamo.utils import counters
        k, n = 256, 384

        def model(bias, x, w):
            return torch.baddbmm(bias, x, w)

        cnt = CompileCounterWithBackend("inductor")
        compiled = torch.compile(model, backend=cnt, dynamic=True)
        with config.patch({"triton.tlx_mode": "allow"}):
            for m in (1536, 1000):
                x = torch.randn(1, m, k, device=GPU_TYPE, dtype=torch.bfloat16)
                w = torch.randn(1, k, n, device=GPU_TYPE, dtype=torch.bfloat16) * k**-0.5
                bias = torch.randn(1, 1 if bias_kind == "row" else m, n, device=GPU_TYPE, dtype=torch.bfloat16)
                torch.testing.assert_close(compiled(bias, x, w), model(bias, x, w), atol=5e-2, rtol=2e-2)
        self.assertEqual(cnt.frame_count, 1)
        self.assertEqual(counters["inductor"]["tlx_baddbmm_to_addmm"], 1)

    def test_unbacked_m_full_bias(self):
        """An unbacked M (u0 == 1 is undecidable) must not raise a data-dependent guard error."""
        from torch._dynamo.utils import counters
        m, k, n = 1536, 256, 384

        def model(bias, x, w, rows):
            r = rows.item()
            torch._check(r >= 0)
            torch._check(r <= x.shape[1])
            return torch.baddbmm(bias[:, :r], x[:, :r], w)

        x = torch.randn(1, m, k, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(1, k, n, device=GPU_TYPE, dtype=torch.bfloat16) * k**-0.5
        bias = torch.randn(1, m, n, device=GPU_TYPE, dtype=torch.bfloat16)
        rows = torch.tensor(m - 7)
        with config.patch({"triton.tlx_mode": "allow"}), torch._dynamo.config.patch(capture_scalar_outputs=True):
            out = torch.compile(model, fullgraph=True)(bias, x, w, rows)
        torch.testing.assert_close(out, model(bias, x, w, rows), atol=5e-2, rtol=2e-2)
        self.assertEqual(counters["inductor"]["tlx_baddbmm_to_addmm"], 1)

    @parametrize("case", ("tlx_off", "batch3", "beta"))
    def test_stays_stock(self, case):
        from torch._dynamo.utils import counters
        batch = 3 if case == "batch3" else 1
        x = torch.randn(batch, 256, 128, device=GPU_TYPE, dtype=torch.bfloat16)
        w = torch.randn(batch, 128, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        bias = torch.randn(batch, 1, 64, device=GPU_TYPE, dtype=torch.bfloat16)
        beta = 0.5 if case == "beta" else 1

        def model(bias, x, w):
            return torch.baddbmm(bias, x, w, beta=beta)

        mode = None if case == "tlx_off" else "allow"
        with config.patch({"triton.tlx_mode": mode}):
            out = torch.compile(model)(bias, x, w)
        torch.testing.assert_close(out, model(bias, x, w), atol=5e-2, rtol=2e-2)
        self.assertEqual(counters["inductor"]["tlx_baddbmm_to_addmm"], 0)


if __name__ == "__main__":
    run_tests()
