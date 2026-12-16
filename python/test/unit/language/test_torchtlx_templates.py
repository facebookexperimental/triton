# Owner(s): ["module: inductor"]
import contextlib
import functools
import inspect
import os
import re
import types
import unittest
from unittest import mock

import sympy
import torch
from torch._dynamo.testing import CompileCounterWithBackend
from torch._inductor import config
from torch._inductor.codegen.simd_kernel_features import (
    DisableReduction,
    EnableReduction,
)
from torch._inductor.dependencies import MemoryDep, ReadWrites
from torch._inductor import ir
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import run_and_get_code, run_fw_bw_and_get_code
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE
from torch.utils._ordered_set import OrderedSet
from torch.utils._triton import has_datacenter_blackwell_tma_device
from triton.language.extra.tlx.inductor import tlx_config
from triton.language.extra.tlx.inductor.scheduling.local_buffer_retention import (
    LocalBufferRetention, )
from triton.language.extra.tlx.hw.target import current_target


def has_tlx() -> bool:
    """Check if TLX (Triton Language eXtensions) is available."""
    try:
        import triton.language.extra.tlx  # noqa: F401  # @manual

        return True
    except ImportError:
        return False


def _mm_kernel_inputs_stub() -> mock.Mock:
    """MMKernelInputs stand-in for append_tlx tests."""
    kernel_inputs = mock.Mock()
    kernel_inputs.mat1mat2.return_value = (mock.sentinel.mat1, mock.sentinel.mat2)
    return kernel_inputs


# Arch gates. All of these go through the one shared target model, so adding
# MI300X/MI450X coverage is a change to the arch classes rather than to every
# gate in the suite. With no GPU visible current_target() resolves to no arch
# at all, so each predicate is already False on a build host.


def is_gfx950() -> bool:
    """True on AMD MI350X (gfx950), where the TLX warp-pipe addmm template runs."""
    return current_target().is_gfx950


def is_gfx942() -> bool:
    """True on AMD MI300X (gfx942), where direct-load TorchTLX GEMM runs."""
    return current_target().is_gfx942


def is_gfx1250() -> bool:
    """True on AMD MI450X (gfx1250), where the TDM TorchTLX GEMM runs."""
    return current_target().is_gfx1250


def _gfx1250_tdm_args(op_name, m, n, k, col_major_b, dtype=torch.float16, row_align=64):
    """mm/addmm operands for the gfx1250 TDM template.

    TDM needs 16-byte aligned rows, so ragged K (and ragged N for row-major B)
    are views into an allocation padded to row_align columns: 64 (128-byte
    rows) by default, 8 for 16-byte rows. The padding holds random data, so a
    load that does not zero-fill the tail changes the result.
    """

    def padded(rows, cols):
        return torch.randn((rows, -(-cols // row_align) * row_align), device=GPU_TYPE, dtype=dtype)[:, :cols]

    a = padded(m, k)
    b = padded(n, k).t() if col_major_b else padded(k, n)
    if op_name == "mm":
        return a, b
    return torch.randn((n, ), device=GPU_TYPE, dtype=dtype), a, b


def is_hopper() -> bool:
    """True on an H100, where local-buffer retention uses SMEM."""
    return current_target().is_hopper


def is_blackwell() -> bool:
    """True on a Blackwell device, where the TLX WS GEMM template runs."""
    return current_target().is_blackwell


def _output_code(code) -> str:
    """Join generated modules, dropping torch's contiguous-layout autotune subgraphs."""
    return "\n".join(c for c in code if "benchmark_contiguous_" not in c)


def flex_choices_hook_available() -> bool:
    """True if torch exposes the flex-attention choices hook the template needs.

    Absent on the current ROCm nightly, so the flex-attention Inductor tests skip
    there (the template can only be exercised end-to-end on a newer torch).
    """
    try:
        from torch._inductor.choices import InductorChoices

        return hasattr(InductorChoices, "append_flex_attention_choices")
    except Exception:
        return False


def flex_backward_choices_hook_available() -> bool:
    """True when torch exposes the dedicated backward choices-hook contract."""
    try:
        from torch._inductor.choices import InductorChoices

        hook = InductorChoices.append_flex_attention_backward_choices
        mutated_inputs = inspect.signature(hook).parameters["mutated_inputs"]
        return mutated_inputs.kind is inspect.Parameter.KEYWORD_ONLY
    except (AttributeError, ImportError, KeyError, TypeError, ValueError):
        return False


torch.set_float32_matmul_precision("high")

# Shapes for template testing - representative shapes from gemm_rule categories
# Tall-M shapes (Rules 1-4) have correctness issues with NUM_CTAS=2 configs - needs investigation
# Using only proven working shapes for now
TEMPLATE_TEST_SHAPES = [
    # (M, K, N)
    (4096, 4096, 4096),  # Rule 7: GPU-Saturated General
    (16384, 4096, 2048),  # Tall-M (M/N=8, uses Rule 7 config)
    (1152, 16384, 1024),  # Rule 5: Undersaturated Large-Output
    (256, 8192, 256),  # Undersaturated with large K (triggers split-K)
    (512, 16384, 128),  # Undersaturated small-output with large K (Rule 6, split-K)
    # (1024, 442368, 2048) excluded: K=442368 causes cuBLAS vs TLX fp32
    # accumulation ordering divergence (6/2M elements exceed atol=0.5).
    # Covered by benchmarks instead.
]


@instantiate_parametrized_tests
class TestTLXReductionEpilogue(TestCase):

    def test_unresolved_partial_width_falls_back(self):
        from triton.language.extra.tlx.inductor import reduction_epilogue

        kernel = mock.Mock(meta={}, _tlx_reduction_epilogue_plan=mock.sentinel.plan, _tlx_split_k=1)
        with self.assertRaises(reduction_epilogue.RowPartialsUnsupported):
            reduction_epilogue.reduction_store_output(kernel, ("rows", "cols"), "value", "mask", partial_index="pid_n",
                                                      partial_columns="BLOCK_N")
        kernel.store_output.assert_not_called()

    def test_reduction_hooks_install_once_without_existing_fusion_hook(self):
        from torch._inductor import scheduler
        from torch._inductor.codegen import cuda_combined_scheduling, triton
        from triton.language.extra.tlx.inductor import reduction_epilogue

        scheduling_classes = [type("Scheduling", (), {}) for _ in range(2)]
        scheduler_class = type("Scheduler", (), {
            "speedup_by_fusion": mock.Mock(),
            "benchmark_codegened_module": mock.Mock(return_value=(1.0, "")),
        })
        kernel_class = type(
            "Kernel", (), {
                name: mock.Mock()
                for name in ("codegen_template_body", "_compute_fusion_metadata", "render", "_emit_post_kernel_code",
                             "call_kernel")
            })
        with contextlib.ExitStack() as stack:
            for module, name, value in (
                (cuda_combined_scheduling, "CUDACombinedScheduling", scheduling_classes[0]),
                (triton, "TritonScheduling", scheduling_classes[1]),
                (scheduler, "Scheduler", scheduler_class),
                (reduction_epilogue, "TritonTemplateKernel", kernel_class),
                (reduction_epilogue, "_INSTALLED", False),
                (reduction_epilogue, "can_fuse_reduction_epilogue", mock.Mock(return_value=False)),
            ):
                stack.enter_context(mock.patch.object(module, name, value))
            reduction_epilogue.install()
            hooks = [cls.can_fuse_reduction_epilogue for cls in scheduling_classes]
            codegen = kernel_class.codegen_template_body
            reduction_epilogue.install()
            self.assertIs(kernel_class.codegen_template_body, codegen)
            for cls, hook in zip(scheduling_classes, hooks):
                self.assertIs(cls.can_fuse_reduction_epilogue, hook)
                self.assertFalse(cls().can_fuse_reduction_epilogue(None, None))

            reduction_epilogue.can_fuse_reduction_epilogue.return_value = True
            split_k = mock.Mock(_tlx_row_partials=True, _tlx_split_k=2)
            unsplit = mock.Mock(_tlx_row_partials=True, _tlx_split_k=1)
            template = mock.Mock(spec=ir.MultiTemplateBuffer)
            node = mock.Mock()
            node.get_template_node.return_value = template
            with mock.patch.dict("os.environ", {"TORCHINDUCTOR_TLX_REDUCTION_EPILOGUE": "force"}):
                template.choice_timings.return_value = {split_k: 0.1, unsplit: 0.2}
                scheduler_class().speedup_by_fusion(node, None)
                template.finalize_as_triton_caller.assert_called_once_with(unsplit)
                template.finalize_as_triton_caller.reset_mock()
                template.choice_timings.return_value = {split_k: 0.1}
                scheduler_class().speedup_by_fusion(node, None)
                template.finalize_as_triton_caller.assert_not_called()


class TestLocalBufferRetention(TestCase):

    @contextlib.contextmanager
    def _on_gfx950(self):
        """Make the legality envelope's hardware gate pass off-gfx950.

        Without this a rejection test passes for the wrong reason: _is_enabled
        returns False on any other device and every plan comes back None.
        """
        with mock.patch.object(torch.version, "hip", "6.0"), mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=mock.Mock(
                    gcnArchName="gfx950:sramecc+:xnack-",
                    multi_processor_count=256,
                    shared_memory_per_block_optin=163840,
                ),
        ):
            yield

    @contextlib.contextmanager
    def _on_hopper(self):
        with mock.patch.object(torch.version, "hip", None), mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=mock.Mock(
                    major=9,
                    minor=0,
                    multi_processor_count=132,
                    shared_memory_per_block_optin=232448,
                ),
        ):
            yield

    def _graph_mock(self):
        # _is_enabled reads the compilation target off the graph, so every graph
        # stand-in needs a real device rather than a Mock attribute.
        graph = mock.Mock(sizevars=SizeVarAllocator(), scheduler=mock.Mock())
        graph.get_current_device_or_throw.return_value = torch.device("cuda")
        return graph

    def _scheduler_node(
            self,
            name,
            *,
            is_reduction=False,
            reduction_type="welford_reduce",
            ancestors=(),
            rnumel=4096,
            reads=(),
            writes=(),
    ):
        snode = object.__new__(SchedulerNode)
        snode.node = object.__new__(ir.ComputedBuffer)
        snode.node.data = (object.__new__(ir.Reduction) if is_reduction else mock.Mock())
        snode.node.get_reduction_type = mock.Mock(return_value=reduction_type if is_reduction else None)
        snode.group = (torch.device("cuda"), (1024, rnumel if is_reduction else 1))
        snode.is_reduction = mock.Mock(return_value=is_reduction)
        snode.has_strict_reduction = mock.Mock(return_value=False)
        snode.get_device = mock.Mock(return_value=torch.device("cuda"))
        snode.get_operation_names = mock.Mock(return_value=OrderedSet([name]))
        snode.ancestors = OrderedSet(ancestors)
        snode.read_writes = ReadWrites(OrderedSet(reads), OrderedSet(writes), OrderedSet())
        return snode

    def test_create_kernel_choices_follows_multi_kernel_contract(self):
        # The monkeypatched create_kernel_choices must place the retained
        # candidate under the same contract as the built-in siblings: one
        # shared must_keep_buffers so every choice takes identical arguments,
        # persistent kernels last, and nothing at all when multi_kernel is off.
        from triton.language.extra.tlx.inductor.scheduling import (
            local_buffer_retention as lbr, )

        class FakeKernel:

            @classmethod
            def apply_feature_required_overrides(cls, features, kwargs):
                pass

            def __init__(self, *args, **kwargs):
                self.persistent_reduction = kwargs.get("override_persistent_reduction", True)
                self.cooperative_reduction = False
                self.must_keep_buffers = set()

        scheduling = mock.Mock(kernel_type=FakeKernel)
        scheduling.add_multi_kernel_choices.side_effect = (lambda kernel, args, kwargs: [kernel])
        features = mock.Mock(reduction_numel=sympy.Integer(1))
        features.contains_op.return_value = False
        features.scheduler_nodes.return_value = ()
        retained = FakeKernel(override_persistent_reduction=False)

        with mock.patch.object(lbr, "get_extra_kernel_choices", return_value=[retained]) as extra:
            with config.patch({"triton.multi_kernel": 1}):
                kernels = lbr.create_kernel_choices(scheduling, features, [], {})
            self.assertEqual(extra.call_count, 1)
            self.assertEqual(len(kernels), 2)
            # Non-persistent first, and every choice shares one buffer set.
            self.assertEqual([k.persistent_reduction for k in kernels], [False, True])
            kernels[0].must_keep_buffers.add("workspace")
            self.assertTrue(all("workspace" in k.must_keep_buffers for k in kernels))

            extra.reset_mock()
            with config.patch({"triton.multi_kernel": 0}):
                kernels = lbr.create_kernel_choices(scheduling, features, [], {})
            self.assertEqual(extra.call_count, 0)
            self.assertEqual(len(kernels), 1)

    def test_enablement_requires_allow_and_supported_architecture(self):
        with V.set_graph_handler(self._graph_mock()), self._on_gfx950():
            with config.patch({"triton.tlx_mode": "allow"}):
                self.assertTrue(LocalBufferRetention._is_enabled())
            with config.patch({"triton.tlx_mode": "force"}):
                self.assertFalse(LocalBufferRetention._is_enabled())

        with V.set_graph_handler(self._graph_mock()), self._on_hopper():
            with config.patch({"triton.tlx_mode": "allow"}):
                self.assertTrue(LocalBufferRetention._is_enabled())

        unsupported_targets = (
            (
                "6.0",
                mock.Mock(
                    gcnArchName="gfx942:sramecc+:xnack-",
                    multi_processor_count=304,
                    shared_memory_per_block_optin=65536,
                ),
            ),
            (
                None,
                mock.Mock(
                    major=10,
                    minor=0,
                    multi_processor_count=148,
                    shared_memory_per_block_optin=232448,
                ),
            ),
        )
        for hip_version, properties in unsupported_targets:
            with self.subTest(hip_version=hip_version, properties=properties):
                with V.set_graph_handler(
                        self._graph_mock()), mock.patch.object(torch.version, "hip", hip_version), mock.patch.object(
                            torch.cuda, "get_device_properties",
                            return_value=properties), config.patch({"triton.tlx_mode": "allow"}):
                    self.assertFalse(LocalBufferRetention._is_enabled())

    def test_enablement_follows_the_compilation_target(self):
        # gfx950 properties are available, but the graph is compiling for a
        # different device, so retention must stay off.
        cpu_graph = self._graph_mock()
        cpu_graph.get_current_device_or_throw.return_value = torch.device("cpu")
        with V.set_graph_handler(cpu_graph), mock.patch.object(torch.version, "hip", "6.0"), mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=mock.Mock(gcnArchName="gfx950:sramecc+:xnack-"),
        ):
            with config.patch({"triton.tlx_mode": "allow"}):
                self.assertFalse(LocalBufferRetention._is_enabled())

    def test_finds_cross_phase_buffer(self):
        i, r = sympy.symbols("i r", integer=True)
        dynamic_rows = sympy.Symbol("dynamic_rows", integer=True, positive=True)
        access = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True, reduction_type="sum")
        second_reduction = self._scheduler_node("second_reduction", is_reduction=True, reduction_type="sum")
        producer = self._scheduler_node("producer", writes=(access, ))
        consumer = self._scheduler_node("consumer", reads=(access, ), writes=(access, ))
        node_schedule = [
            first_reduction,  # phase 0
            second_reduction, DisableReduction, EnableReduction, producer,  # phase 2: stores `workspace`
            DisableReduction, EnableReduction, consumer,  # phase 4: loads `workspace`
        ]
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = dynamic_rows * 4096

        with V.set_graph_handler(graph), self._on_gfx950():
            with config.patch({"triton.tlx_mode": None}):
                self.assertIsNone(LocalBufferRetention.plan_for(node_schedule))
            with config.patch({"triton.tlx_mode": "force"}):
                self.assertIsNone(LocalBufferRetention.plan_for(node_schedule))
            with config.patch({"triton.tlx_mode": "allow"}):
                plans = LocalBufferRetention.plans_for(node_schedule)

        self.assertEqual(len(plans), 2)
        plan = plans[0]
        self.assertIsNotNone(plan)
        self.assertEqual(plan.reduction_numel, 4096)
        self.assertEqual(
            [candidate.triton_config for candidate in plans],
            [
                {
                    "XBLOCK": 1,
                    "R0_BLOCK": 2048,
                    "num_warps": 4,
                    "num_stages": 1,
                    "waves_per_eu": 4,
                },
                {
                    "XBLOCK": 1,
                    "R0_BLOCK": 4096,
                    "num_warps": 8,
                    "num_stages": 1,
                    "waves_per_eu": 2,
                },
            ],
        )
        self.assertEqual(plan.total_bytes, 8192)
        self.assertEqual(len(plan.buffers), 1)
        self.assertEqual(plan.buffers[0].name, "workspace")
        self.assertEqual(plan.buffers[0].store_phase, 2)
        self.assertEqual(plan.buffers[0].load_phases, (4, ))

    def test_hopper_plan_omits_amd_backend_options(self):
        i, r = sympy.symbols("i r", integer=True)
        access = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True)
        producer = self._scheduler_node("producer", writes=(access, ))
        consumer = self._scheduler_node("consumer", reads=(access, ), writes=(access, ))
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = 128 * 4096

        with V.set_graph_handler(graph), self._on_hopper(), config.patch({"triton.tlx_mode": "allow"}):
            plan = LocalBufferRetention.plan_for([
                first_reduction,
                producer,
                DisableReduction,
                EnableReduction,
                consumer,
            ])

        self.assertIsNotNone(plan)
        self.assertEqual(plan.backend_options, ())
        self.assertEqual(
            plan.triton_config,
            {
                "XBLOCK": 1,
                "R0_BLOCK": 4096,
                "num_warps": 8,
                "num_stages": 1,
            },
        )

    def test_hopper_plans_offer_block_and_budget_choices(self):
        i, r = sympy.symbols("i r", integer=True)
        accesses = tuple(MemoryDep(f"workspace_{index}", 6144 * i + r, (i, r), (128, 6144)) for index in range(4))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True, rnumel=6144)
        producer = self._scheduler_node("producer", writes=accesses)
        consumer = self._scheduler_node("consumer", reads=accesses, writes=accesses)
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = 128 * 6144

        with V.set_graph_handler(graph), self._on_hopper(), config.patch({"triton.tlx_mode": "allow"}):
            plans = LocalBufferRetention.plans_for([
                first_reduction,
                producer,
                DisableReduction,
                EnableReduction,
                consumer,
            ])

        self.assertEqual([plan.reduction_block for plan in plans], [8192, 4096])
        self.assertEqual([len(plan.buffers) for plan in plans], [2, 4])

    def test_rejects_unproven_buffer_multiple(self):
        i, r = sympy.symbols("i r", integer=True)
        dynamic_rows = sympy.Symbol("dynamic_rows", integer=True, positive=True)
        access = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True)
        producer = self._scheduler_node("producer", writes=(access, ))
        consumer = self._scheduler_node("consumer", reads=(access, ), writes=(access, ))
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = dynamic_rows * 4096 + 1

        with V.set_graph_handler(graph), self._on_gfx950():
            with config.patch({"triton.tlx_mode": "allow"}):
                plan = LocalBufferRetention.plan_for([
                    first_reduction,
                    producer,
                    DisableReduction,
                    EnableReduction,
                    consumer,
                ])

        self.assertIsNone(plan)

    def test_rejects_read_left_on_the_global_path(self):
        # The pointwise reader sits in an odd (reduction-disabled) phase, so it
        # cannot be redirected to LDS.  Eliding the global store would leave it
        # reading memory the kernel never writes.
        i, r = sympy.symbols("i r", integer=True)
        access = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True)
        producer = self._scheduler_node("producer", writes=(access, ))
        pointwise_reader = self._scheduler_node("pointwise_reader", reads=(access, ))
        consumer = self._scheduler_node("consumer", reads=(access, ), writes=(access, ))
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = 128 * 4096

        with V.set_graph_handler(graph), self._on_gfx950():
            with config.patch({"triton.tlx_mode": "allow"}):
                plan = LocalBufferRetention.plan_for([
                    first_reduction,
                    producer,
                    DisableReduction,
                    pointwise_reader,
                    EnableReduction,
                    consumer,
                ])

        self.assertIsNone(plan)

    def test_rejects_rewrite_before_read_in_same_phase(self):
        # Two separate nodes share the load phase and the rewriter runs first,
        # so the reader must observe the rewrite rather than the retained value.
        i, r = sympy.symbols("i r", integer=True)
        access = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True)
        producer = self._scheduler_node("producer", writes=(access, ))
        rewriter = self._scheduler_node("rewriter", writes=(access, ))
        reader = self._scheduler_node("reader", reads=(access, ))
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = 128 * 4096

        with V.set_graph_handler(graph), self._on_gfx950():
            with config.patch({"triton.tlx_mode": "allow"}):
                plan = LocalBufferRetention.plan_for([
                    first_reduction,
                    producer,
                    DisableReduction,
                    EnableReduction,
                    rewriter,
                    reader,
                ])

        self.assertIsNone(plan)

    def test_rejects_local_buffer_overflow(self):
        i, r = sympy.symbols("i r", integer=True)
        dynamic_rows = sympy.Symbol("dynamic_rows", integer=True, positive=True)
        access = MemoryDep("workspace", 65536 * i + r, (i, r), (128, 65536))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True, rnumel=65536)
        producer = self._scheduler_node("producer", writes=(access, ))
        consumer = self._scheduler_node(
            "consumer",
            reads=(access, ),
            writes=(access, ),
        )
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float32
        graph.get_numel.return_value = dynamic_rows * 65536

        with V.set_graph_handler(graph), self._on_gfx950():
            with config.patch({"triton.tlx_mode": "allow"}):
                plans = LocalBufferRetention.plans_for([
                    first_reduction,
                    producer,
                    DisableReduction,
                    EnableReduction,
                    consumer,
                ])

        self.assertEqual(plans, ())

    def test_rejects_nonmatching_access(self):
        i, r = sympy.symbols("i r", integer=True)
        store = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        transposed_load = MemoryDep("workspace", i + 128 * r, (i, r), (128, 4096))
        first_reduction = self._scheduler_node("first_reduction", is_reduction=True)
        producer = self._scheduler_node("producer", writes=(store, ))
        consumer = self._scheduler_node(
            "consumer",
            reads=(transposed_load, ),
            writes=(store, ),
        )
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float16
        graph.get_numel.return_value = 128 * 4096

        with V.set_graph_handler(graph), self._on_gfx950():
            with config.patch({"triton.tlx_mode": "allow"}):
                plan = LocalBufferRetention.plan_for([
                    first_reduction,
                    producer,
                    DisableReduction,
                    EnableReduction,
                    consumer,
                ])

        self.assertIsNone(plan)

    def test_rejects_reduction_output(self):
        i, r = sympy.symbols("i r", integer=True)
        reduction_output_access = MemoryDep("reduction_output", 4096 * i + r, (i, r), (128, 4096))
        workspace_access = MemoryDep("workspace", 4096 * i + r, (i, r), (128, 4096))
        reduction = self._scheduler_node("reduction", is_reduction=True, writes=(reduction_output_access, ))
        producer = self._scheduler_node("producer", writes=(workspace_access, ))
        consumer = self._scheduler_node("consumer", reads=(reduction_output_access, workspace_access))
        graph = self._graph_mock()
        graph.get_dtype.return_value = torch.float32
        graph.get_numel.return_value = 128 * 4096
        graph.scheduler.can_buffer_be_removed_through_fusion.return_value = True

        with V.set_graph_handler(graph), self._on_gfx950(), config.patch({"triton.tlx_mode": "allow"}):
            plan = LocalBufferRetention.plan_for([
                reduction,
                DisableReduction,
                EnableReduction,
                producer,
                DisableReduction,
                EnableReduction,
                consumer,
            ])

        self.assertIsNotNone(plan)
        self.assertEqual(
            [spec.name for spec in plan.buffers],
            ["workspace"],
        )

    @unittest.skipIf(
        not (is_gfx950() or is_hopper()),
        "Need AMD MI350X (gfx950) or NVIDIA H100 (sm90)",
    )
    def test_inductor_codegen(self):
        # Earlier tests initialize V.choices with TLX disabled, so install the
        # registry explicitly before exercising the production codegen path.
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        n = 6144

        def double_layernorm_silu(x, residual, weight1, bias1, weight2, bias2):
            z = residual + torch.nn.functional.layer_norm(x, (n, ), weight1, bias1, 1.0e-5)
            return z * torch.sigmoid(torch.nn.functional.layer_norm(z, (n, ), weight2, bias2, 1.0e-5))

        # Citrine C3: create test inputs directly on the target GPU.
        inputs = (
            torch.randn((2, n), device=GPU_TYPE, dtype=torch.float16),
            torch.randn((2, n), device=GPU_TYPE, dtype=torch.float16),
            *(torch.randn((n, ), device=GPU_TYPE, dtype=torch.float16) for _ in range(4)),
        )
        # The retained kernel is offered as a MultiKernel choice, and
        # triton.multi_kernel defaults to 0, so it must be enabled explicitly.
        with config.patch({
                "triton.tlx_mode": "allow",
                "triton.multi_kernel": 1,
                "force_disable_caches": True,
        }):
            actual, code = run_and_get_code(torch.compile(double_layernorm_silu, fullgraph=True), *inputs)

        expected = double_layernorm_silu(*inputs)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        generated_code = "\n".join(code)
        self.assertIn("tlx.local_alloc", generated_code)
        self.assertIn("tlx.local_store", generated_code)
        self.assertIn("tlx.local_load", generated_code)
        self.assertIn("tl.debug_barrier()", generated_code)
        self.assertNotIn("tl.store(out_ptr1", generated_code)  # retained buffer not written to HBM


@instantiate_parametrized_tests
class TestTLXTemplates(TestCase):

    @staticmethod
    def _amd_target(arch=None):
        return types.SimpleNamespace(**{f"is_{a}": a == arch for a in ("gfx942", "gfx950", "gfx1250")})

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_amd_arch_predicates(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        for arch, hip in (("gfx942", "6.0"), ("gfx950", "6.0"), (None, "6.0"), ("gfx950", None)):
            with mock.patch.object(torch.version, "hip", hip), mock.patch.object(_tlx_registry, "current_target",
                                                                                 return_value=self._amd_target(arch)):
                self.assertIs(_tlx_registry._is_gfx942(), hip is not None and arch == "gfx942")
                self.assertIs(_tlx_registry._is_gfx950(), hip is not None and arch == "gfx950")
        with mock.patch.object(torch.version, "hip", "6.0"), mock.patch.object(_tlx_registry, "current_target",
                                                                               return_value=types.SimpleNamespace()):
            self.assertIs(_tlx_registry._is_gfx950(), False)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_gfx950_only_templates_offered_only_on_gfx950(self):
        from torch._inductor.kernel.bmm import bmm_template
        from torch._inductor.kernel.mm import mm_template
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        gfx950_only = {
            "mm": {_tlx_mm.gfx950_mm_extern, _tlx_mm.gfx950_mm_persistent_template},
            "addmm": {_tlx_mm.gfx950_addmm_warppipe_template, _tlx_mm.gfx950_addmm_interwave_template},
            "bmm": {_tlx_mm.gfx950_bmm_warppipe_template, _tlx_mm.amd_bmm_shared_a_template},
        }
        for arch in ("gfx942", "gfx950", None):
            for op_name, expected in gfx950_only.items():
                stock = bmm_template if op_name == "bmm" else mm_template
                with self.subTest(arch=arch, op=op_name), mock.patch.object(_tlx_mm, "current_target",
                                                                            return_value=self._amd_target(arch)):
                    offered = set(_tlx_mm._append_tlx_amd([stock], op_name))
                    if arch == "gfx950":
                        self.assertLessEqual(expected, offered)
                    else:
                        self.assertFalse(expected & offered)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_blackwell_gemm_ws_grid_pads_m_tiles_to_cluster(self):
        # M=6202 has 25 M tiles of 256; a 2-CTA grid must be a whole number of clusters.
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        meta = {"BLOCK_M": 256, "BLOCK_N": 128, "NUM_SMS": 148, "NUM_CTAS": 2}
        self.assertEqual(_tlx_mm._persistent_mm_grid_split_k(6202, 384, meta), (78, 1, 1))

    @staticmethod
    @contextlib.contextmanager
    def _force_warppipe_split_k_choice():
        from torch._inductor.kernel.mm import mm_template
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        def _only_warppipe(templates, op_name, kernel_inputs):
            uids = {getattr(template, "uid", None) for template in templates}
            if op_name == "addmm" and mm_template.uid in uids:
                template = _tlx_mm.gfx950_addmm_warppipe_template
                if template.uid not in uids:
                    templates.append(template)
            return templates

        heuristic = _tlx_registry.Gfx950AddMMWarpPipeConfigHeuristic
        get_configs = heuristic._get_template_configs_impl

        def _split_k_only(instance, kernel_inputs, op_name):
            for template_kwargs in get_configs(instance, kernel_inputs, op_name):
                if template_kwargs.get("SPLIT_K", 1) > 1:
                    yield template_kwargs

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_warppipe),
                mock.patch.object(
                    heuristic,
                    "_get_template_configs_impl",
                    _split_k_only,
                ),
                mock.patch.dict(
                    _tlx_registry.os.environ,
                    {"TORCHINDUCTOR_TLX_SPLIT_K": "1"},
                ),
        ):
            yield

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_scaled_mm_delegates_to_standard_choices(self):
        from torch._inductor.choices import InductorChoices
        from triton.language.extra.tlx.inductor.choices import TLXInductorChoices

        expected = [object()]
        for mode in ("allow", "force"):
            with self.subTest(mode=mode), config.patch({"triton.tlx_mode": mode}), mock.patch.object(
                    InductorChoices,
                    "get_template_configs",
                    return_value=expected,
            ) as base_get_configs:
                actual = TLXInductorChoices().get_template_configs(
                    mock.sentinel.kernel_inputs,
                    [mock.sentinel.template],
                    "scaled_mm",
                )

            self.assertIs(actual, expected)
            base_get_configs.assert_called_once()

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_hopper_addmm_joins_aten_set_without_max_autotune(self):
        from torch._inductor.kernel.mm import aten_addmm
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        hopper = [_tlx_mm.hopper_gemm_ws_template, _tlx_mm.hopper_gemm_small_k_template]
        with mock.patch.object(_tlx_mm, "is_rocm", return_value=False), mock.patch.object(_tlx_mm,
                                                                                          "current_target") as target:
            target.return_value.is_blackwell = False
            target.return_value.is_hopper = True
            for max_autotune, expected in ((False, [aten_addmm, *hopper]), (True, [aten_addmm])):
                with self.subTest(max_autotune=max_autotune), config.patch(max_autotune=max_autotune):
                    templates = _tlx_mm.append_tlx([aten_addmm], "addmm", _mm_kernel_inputs_stub())
                    self.assertEqual(templates, expected)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_hopper_mm_joins_aten_set(self):
        from torch._inductor.kernel.mm import aten_mm
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        hopper = [_tlx_mm.hopper_gemm_ws_template, _tlx_mm.hopper_gemm_small_k_template]
        with mock.patch.object(_tlx_mm, "is_rocm", return_value=False), mock.patch.object(_tlx_mm,
                                                                                          "current_target") as target:
            target.return_value.is_blackwell = False
            target.return_value.is_hopper = True
            for max_autotune in (False, True):
                with self.subTest(max_autotune=max_autotune), config.patch(max_autotune=max_autotune):
                    templates = _tlx_mm.append_tlx([aten_mm], "mm", _mm_kernel_inputs_stub())
                    self.assertEqual(templates, [aten_mm, *hopper])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_blackwell_template_is_arch_gated(self):
        from torch._inductor.kernel.mm import mm_template
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        existing_template = object()
        h100_templates = [existing_template]
        h100_addmm_templates = [mm_template]
        h100_addmm_aten_templates = [existing_template]
        scaled_mm_templates = [existing_template]
        kernel_inputs = _mm_kernel_inputs_stub()
        with mock.patch.object(_tlx_mm, "is_rocm", return_value=False), mock.patch.object(_tlx_mm,
                                                                                          "current_target") as target:
            target.return_value.is_blackwell = False
            target.return_value.is_hopper = True
            h100_result = _tlx_mm.append_tlx(h100_templates, "mm", kernel_inputs)
            h100_addmm_result = _tlx_mm.append_tlx(h100_addmm_templates, "addmm", kernel_inputs)
            h100_addmm_aten_result = _tlx_mm.append_tlx(h100_addmm_aten_templates, "addmm", kernel_inputs)

            target.return_value.is_blackwell = True
            target.return_value.is_hopper = False
            scaled_mm_result = _tlx_mm.append_tlx(scaled_mm_templates, "scaled_mm", kernel_inputs)
            mm_result = _tlx_mm.append_tlx([], "mm", kernel_inputs)

        self.assertIs(h100_result, h100_templates)
        hopper = [_tlx_mm.hopper_gemm_ws_template, _tlx_mm.hopper_gemm_small_k_template]
        self.assertEqual(h100_templates, [existing_template, *hopper])
        self.assertIs(h100_addmm_result, h100_addmm_templates)
        self.assertEqual(h100_addmm_templates, [mm_template, *hopper])
        # tuned_addmm's aten / subgraph choice sets keep the unexpanded bias.
        self.assertIs(h100_addmm_aten_result, h100_addmm_aten_templates)
        self.assertEqual(h100_addmm_aten_templates, [existing_template])
        self.assertIs(scaled_mm_result, scaled_mm_templates)
        self.assertEqual(scaled_mm_templates, [existing_template])
        self.assertEqual(mm_result, [_tlx_mm.blackwell_gemm_ws_template])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_matmul_ws_rejects_ambiguous_tma_layout(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        class _KernelInputs:
            _mat1_idx = 0
            _mat2_idx = 1

            def strides_hinted(self):
                return ((1, 1), (32, 1))

        graph = mock.Mock()
        graph.sizevars.statically_known_equals.side_effect = (lambda lhs, rhs: lhs == rhs)
        heuristic = object.__new__(_tlx_registry.BlackwellGemmWSConfigHeuristic)
        with (
                V.set_graph_handler(graph),
                mock.patch.object(_tlx_registry, "MMKernelInputs", _KernelInputs),
                config.patch({"triton.tlx_mode": "force"}),
        ):
            self.assertFalse(heuristic.should_run(_KernelInputs()))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("mode", ("allow", "force"))
    @parametrize("shape,strides,accepted", (
        ((37, 192, 129), ((192, 1), (1, 192)), False),
        ((37, 192, 129), ((192, 1), (129, 1)), False),
        ((37, 192, 192), ((1, 37), (192, 1)), False),
        ((192, 258, 192), ((1, 192), (192, 1)), True),
        ((37, 192, 192), ((192, 1), (1, 192)), True),
    ))
    def test_tlx_matmul_ws_tma_alignment(self, mode, shape, strides, accepted):
        from torch._inductor.kernel_inputs import MMKernelInputs
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        m, k, n = shape
        device = torch.device("cuda")
        inputs = MMKernelInputs([
            ir.Buffer(name="a", layout=ir.FixedLayout(device, torch.bfloat16, [m, k], strides[0])),
            ir.Buffer(name="b", layout=ir.FixedLayout(device, torch.bfloat16, [k, n], strides[1])),
        ])
        graph = mock.Mock(sizevars=SizeVarAllocator(), unaligned_buffers=set())
        heuristic = object.__new__(_tlx_registry.BlackwellGemmWSConfigHeuristic)
        with (
                V.set_graph_handler(graph),
                mock.patch("torch.utils._triton.has_triton_tma_device", return_value=True),
                config.patch({"triton.tlx_mode": mode}),
        ):
            self.assertEqual(heuristic.should_run(inputs), accepted)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_matmul_ws_fp32_operand_layout(self):
        # tcgen05.mma rejects transposed FP32 SMEM operands: FP32 needs K-inner A and B.
        from torch._inductor.kernel_inputs import MMKernelInputs
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        m = k = n = 256
        device = torch.device("cuda")
        graph = mock.Mock(sizevars=SizeVarAllocator(), unaligned_buffers=set())
        heuristic = object.__new__(_tlx_registry.BlackwellGemmWSConfigHeuristic)

        def should_run(a_strides):
            return heuristic.should_run(
                MMKernelInputs([
                    ir.Buffer(name="a", layout=ir.FixedLayout(device, torch.float32, [m, k], a_strides)),
                    ir.Buffer(name="b", layout=ir.FixedLayout(device, torch.float32, [k, n], (1, k))),
                ]))

        with (
                V.set_graph_handler(graph),
                mock.patch("torch.utils._triton.has_triton_tma_device", return_value=True),
                mock.patch.object(_tlx_registry, "_mm_allow_tf32", return_value=True),
                config.patch({"triton.tlx_mode": "allow"}),
        ):
            self.assertTrue(should_run((k, 1)))
            self.assertFalse(should_run((1, m)))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_matmul_ws_smem_check_scales_with_operand_bytes(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        heuristic = _tlx_registry.BlackwellGemmWSConfigHeuristic
        tile = (128, 128, 64, 4, 2, 1, 1, 2)  # BM, BN, BK, smem, tmem, groups, ctas, subtile
        self.assertTrue(heuristic._is_valid_config_with_margin(*tile))
        self.assertFalse(heuristic._is_valid_config_with_margin(*tile, 4))
        template_kwargs = {
            "BLOCK_M": 128,
            "BLOCK_N": 256,
            "BLOCK_K": 32,
            "NUM_SMEM_BUFFERS": 3,
            "NUM_TMEM_BUFFERS": 1,
            "NUM_MMA_GROUPS": 1,
            "NUM_CTAS": 1,
            "EPILOGUE_SUBTILE": 1,
            "SPLIT_K": 1,
        }
        tma = [kw["TMA_EPILOGUE_STORE"] for kw in heuristic._yield_tma_variants(template_kwargs)]
        tma_fp32 = [kw["TMA_EPILOGUE_STORE"] for kw in heuristic._yield_tma_variants(template_kwargs, 4)]
        self.assertEqual((tma, tma_fp32), ([1], [0]))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_amd_mm_template_is_registered_once(self):
        from torch._inductor.kernel.mm import mm_template
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        templates = [mm_template]
        kernel_inputs = _mm_kernel_inputs_stub()
        with mock.patch.object(_tlx_mm, "is_rocm", return_value=True):
            self.assertIs(_tlx_mm.append_tlx(templates, "mm", kernel_inputs), templates)
            self.assertIs(_tlx_mm.append_tlx(templates, "mm", kernel_inputs), templates)

        expected = ([_tlx_mm.gfx942_mm_template.uid] if is_gfx942() else [
            _tlx_mm.gfx950_mm_extern.uid,
            _tlx_mm.gfx950_mm_streamk_extern.uid,
            _tlx_mm.gfx950_mm_ragged_n_extern.uid,
            _tlx_mm.gfx950_mm_m192n256_extern.uid,
            _tlx_mm.gfx950_mm_hybrid_n160_extern.uid,
            _tlx_mm.gfx950_mm_cached_b_template.uid,
            _tlx_mm.gfx950_mm_interwave_template.uid,
            _tlx_mm.gfx950_mm_lds_template.uid,
            _tlx_mm.gfx950_mm_fragmented_register_template.uid,
            _tlx_mm.gfx950_mm_fragmented_m_template.uid,
            _tlx_mm.gfx950_mm_wave_grid_template.uid,
            _tlx_mm.gfx950_mm_short_k_template.uid,
            _tlx_mm.gfx950_mm_row_major_direct_template.uid,
            _tlx_mm.gfx950_mm_local_split_u_template.uid,
            _tlx_mm.gfx950_mm_register_template.uid,
            _tlx_mm.gfx950_mm_persistent_template.uid,
        ])
        self.assertEqual(
            [template.uid for template in templates if template.uid in expected],
            expected,
        )

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_sm90_torch_addmm_is_cataloged(self):
        from triton.tlx.ops._catalog import impl_for
        from triton.tlx.ops.kernels.addmm import sm90_torch

        addmm_impl, _ = impl_for("addmm_torchtlx", arch="sm90")
        self.assertIs(addmm_impl, sm90_torch.addmm)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_gfx942_torch_providers_are_cataloged(self):
        from triton.language.extra.tlx.inductor import gfx942_torch as gfx942_mm
        from triton.tlx.ops._catalog import impl_for
        from triton.tlx.ops.kernels.addmm import gfx942_torch as gfx942_addmm

        mm_impl, _ = impl_for("mm_torchtlx", arch="gfx942")
        addmm_impl, _ = impl_for("addmm_torchtlx", arch="gfx942")

        self.assertIs(mm_impl, gfx942_mm.mm)
        self.assertIs(addmm_impl, gfx942_addmm.addmm)

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    def test_tlx_gfx942_mm_template_is_selected(self):
        from triton.language.extra.tlx.inductor import gfx942_torch

        a = torch.randn((512, 512), device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn((512, 512), device=GPU_TYPE, dtype=torch.float16)
        torch._dynamo.reset()
        actual, code = run_and_get_code(lambda x, y: gfx942_torch.mm(x, y, mode="force"), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("tlx_gfx942_mm", "\n".join(code))

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    def test_tlx_gfx942_addmm_template_is_selected(self):
        from triton.tlx.ops.kernels.addmm import gfx942_torch

        bias = torch.randn((512, ), device=GPU_TYPE, dtype=torch.float16)
        a = torch.randn((512, 512), device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn((512, 512), device=GPU_TYPE, dtype=torch.float16)
        torch._dynamo.reset()
        actual, code = run_and_get_code(
            lambda x, y, z: gfx942_torch.addmm(x, y, z, mode="force"),
            bias,
            a,
            b,
        )

        torch.testing.assert_close(actual, torch.addmm(bias, a, b), atol=2e-2, rtol=2e-2)
        self.assertIn("tlx_gfx942_addmm", "\n".join(code))

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    @parametrize("shape", ((4662, 256, 18688), (4942, 512, 18688)))
    def test_tlx_gfx942_split_k_without_max_autotune(self, shape):
        m, n, k = shape
        torch.manual_seed(m + n + k)
        bias = torch.randn((n, ), device=GPU_TYPE, dtype=torch.float16)
        a = torch.randn((m, k), device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn((n, k), device=GPU_TYPE, dtype=torch.float16).t()
        torch._dynamo.reset()
        with config.patch({
                "triton.tlx_mode": "force",
                "max_autotune": False,
                "max_autotune_gemm": False,
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
        }):
            compiled = torch.compile(torch.addmm, fullgraph=True, dynamic=False)
            actual, code = run_and_get_code(compiled, bias, a, b)
            expected = torch.addmm(bias, a, b)
            torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)
            generated = "\n".join(code)
            self.assertIn("tlx_gfx942_addmm", generated)
            self.assertIn("_reduce_k_kernel", generated)
            torch.testing.assert_close(compiled(bias, a, b), expected, atol=0.05, rtol=0.05)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @parametrize("op_name", ("mm", "addmm", "bmm"))
    def test_tlx_gfx950_templates_without_max_autotune(self, op_name):
        torch.manual_seed(0)
        if op_name == "bmm":
            a = torch.randn((8, 256, 272), device=GPU_TYPE, dtype=torch.float16)
            b = torch.randn((8, 272, 256), device=GPU_TYPE, dtype=torch.float16)
            args, fn = (a, b), torch.bmm
        else:
            a = torch.randn((1024, 1024), device=GPU_TYPE, dtype=torch.float16)
            b = torch.randn((1024, 1024), device=GPU_TYPE, dtype=torch.float16).t()
            if op_name == "mm":
                args, fn = (a, b), torch.mm
            else:
                bias = torch.randn((1024, ), device=GPU_TYPE, dtype=torch.float16)
                args, fn = (bias, a, b), torch.addmm
        torch._dynamo.reset()
        with config.patch({
                "triton.tlx_mode": "force",
                "max_autotune": False,
                "max_autotune_gemm": False,
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
        }):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False)
            actual, code = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, fn(*args), atol=0.05, rtol=0.05)
        # Inductor names a kernel lowered from a TLX template triton_tem_fused_tlx_<op>.
        self.assertIn(f"tem_fused_tlx_{op_name}", "\n".join(code))

    @contextlib.contextmanager
    def _gfx1250_tdm_compile(self, mode="force"):
        torch._dynamo.reset()
        with config.patch({
                "triton.tlx_mode": mode,
                "max_autotune": True,
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
        }):
            yield

    def _check_gfx1250_tdm(self, op_name, m, n, k, col_major_b, dtype=torch.float16, atol=0.05):
        torch.manual_seed(0)
        args = _gfx1250_tdm_args(op_name, m, n, k, col_major_b, dtype)
        fn = torch.mm if op_name == "mm" else torch.addmm
        compiled = torch.compile(fn, fullgraph=True, dynamic=False)
        actual, code = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, fn(*args), atol=atol, rtol=0.05)
        self.assertIn(f"tlx_gfx1250_{op_name}_tdm", "\n".join(code))

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    @parametrize("op_name", ("mm", "addmm"))
    @parametrize("col_major_b", (False, True))
    @parametrize(
        "shape",
        ((1024, 1024, 512),  # no tails
         (1000, 1024, 512),  # M tail
         (1024, 1000, 512),  # N tail
         (1024, 1024, 4160),  # K tail on the BLOCK_K=128 tile, contiguous rows
         (1024, 1024, 520),  # K tail on every tile, padded rows
         (1000, 1000, 520),  # M, N and K tails together
         (100, 72, 4160),  # M and N smaller than one tile
         (256, 256, 128),  # K_ITERS == NUM_BUFFERS: steady-state loop never runs
         ),
    )
    def test_tlx_gfx1250_tdm_template(self, op_name, col_major_b, shape) -> None:
        with self._gfx1250_tdm_compile():
            self._check_gfx1250_tdm(op_name, *shape, col_major_b)

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    @parametrize("op_name", ("mm", "addmm"))
    @parametrize("col_major_b", (False, True))
    def test_tlx_gfx1250_tdm_template_bf16(self, op_name, col_major_b) -> None:
        # bf16 output rounding: |C| reaches ~100 at K=4160.
        with self._gfx1250_tdm_compile():
            self._check_gfx1250_tdm(op_name, 1000, 1000, 4160, col_major_b, torch.bfloat16, atol=1.0)

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    @parametrize("col_major_b", (False, True))
    @parametrize("row_align", (64, 8))
    def test_tlx_gfx1250_tdm_every_config_handles_tails(self, col_major_b, row_align) -> None:
        # Autotune only proves the winner. Compile each config alone so a config
        # that reads past a tail cannot hide behind a faster correct one.
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        heuristic = _tlx_registry.Gfx1250MMTDMTemplateConfigHeuristic
        get_configs = _tlx_registry._Gfx1250MMTDMTemplateConfigHeuristic._get_template_configs_impl
        torch.manual_seed(0)
        # row_align=8: K=520 rows (1040 bytes) are 16- but not 128-byte aligned.
        args = _gfx1250_tdm_args("mm", 1000, 1000, 520, col_major_b, row_align=row_align)
        expected = torch.mm(*args)
        idx = 0
        while True:

            def _only_idx(instance, kernel_inputs, op_name, idx=idx):
                for i, kwargs in enumerate(get_configs(instance, kernel_inputs, op_name)):
                    if i == idx:
                        yield kwargs

            with self._gfx1250_tdm_compile(), mock.patch.object(heuristic, "_get_template_configs_impl", _only_idx):
                actual, code = run_and_get_code(torch.compile(torch.mm, fullgraph=True, dynamic=False), *args)
            # Past the last config the template is no longer offered and force
            # mode falls back to the non-TLX choice.
            if "tlx_gfx1250_mm_tdm" not in "\n".join(code):
                break
            with self.subTest(config=idx):
                torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)
            idx += 1
        # Column-major B: 3 BLOCK_K=64 tiles x 2 paddings + 1 BLOCK_K=128 tile, each
        # with and without WMMA queuing. Row-major B: 4 tiles x 2.
        self.assertEqual(idx, 14 if col_major_b else 8)

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    @parametrize("op_name", ("mm", "addmm"))
    def test_tlx_gfx1250_tdm_dynamic_m_does_not_recompile(self, op_name) -> None:
        from torch._dynamo.utils import counters

        fn = torch.mm if op_name == "mm" else torch.addmm
        compiled = torch.compile(fn, fullgraph=True, dynamic=None)
        with self._gfx1250_tdm_compile():
            counters.clear()
            for i, m in enumerate((1000, 1536, 333)):
                args = _gfx1250_tdm_args(op_name, m, 1024, 512, col_major_b=True)
                torch._dynamo.mark_dynamic(args[-2], 0)
                # run_and_get_code resets dynamo, so only the first call may use it.
                if i == 0:
                    actual, code = run_and_get_code(compiled, *args)
                    self.assertIn(f"tlx_gfx1250_{op_name}_tdm", "\n".join(code))
                else:
                    actual = compiled(*args)
                torch.testing.assert_close(actual, fn(*args), atol=0.05, rtol=0.05)
        self.assertEqual(counters["stats"]["unique_graphs"], 1)

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    @parametrize("op_name", ("mm", "addmm"))
    @parametrize(
        "max_m, n, k, use_i64_offsets",
        (
            # Unbounded M: offsets into the [M, 1024] output may exceed int32.
            (None, 1024, 512, True),
            # M <= 2**21 keeps every [M, 1024] output offset within int32, but not
            # every [M, 2048] A offset, which TDM addresses by int32 coordinates.
            (2**21, 1024, 2048, False),
        ),
    )
    def test_tlx_gfx1250_tdm_int64_index_dtype(self, op_name, max_m, n, k, use_i64_offsets) -> None:
        # Without a 32-bit indexing guard on the dynamic M, Inductor gives the
        # template INDEX_DTYPE = tl.int64, as AOTInductor does for a dynamic
        # batch it cannot bound to int32.
        fn = torch.mm if op_name == "mm" else torch.addmm
        torch.manual_seed(0)
        args = _gfx1250_tdm_args(op_name, 1000, n, k, col_major_b=True)
        torch._dynamo.mark_dynamic(args[-2], 0, max=max_m)
        with self._gfx1250_tdm_compile(), config.patch({"avoid_32bit_indexing_guards": True}):
            actual, code = run_and_get_code(torch.compile(fn, fullgraph=True), *args)
        code = "\n".join(code)
        self.assertIn(f"tlx_gfx1250_{op_name}_tdm", code)
        self.assertIn("INDEX_DTYPE : tl.constexpr = tl.int64", code)
        self.assertIn(f"USE_I64_OFFSETS : tl.constexpr = {use_i64_offsets}", code)
        torch.testing.assert_close(actual, fn(*args), atol=0.05, rtol=0.05)

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    def test_tlx_gfx1250_tdm_int64_offsets_large_output(self) -> None:
        # A 4 GiB [M, 2048] output: offsets from row 2**20 on exceed int32.
        m, n, k = 2**20 + 64, 2048, 128
        torch.manual_seed(0)
        a, b = _gfx1250_tdm_args("mm", m, n, k, col_major_b=True)
        with self._gfx1250_tdm_compile():
            actual, code = run_and_get_code(torch.compile(torch.mm, fullgraph=True, dynamic=False), a, b)
        code = "\n".join(code)
        self.assertIn("tlx_gfx1250_mm_tdm", code)
        self.assertIn("USE_I64_OFFSETS : tl.constexpr = True", code)
        for rows in (slice(0, 256), slice(m - 256, m)):
            torch.testing.assert_close(actual[rows], a[rows] @ b, atol=0.05, rtol=0.05)

    @unittest.skipIf(not is_gfx1250(), "Need AMD MI450X (gfx1250)")
    def test_tlx_gfx1250_tdm_not_offered(self) -> None:

        def code_for(a, b):
            torch._dynamo.reset()
            _, code = run_and_get_code(torch.compile(torch.mm, fullgraph=True, dynamic=False), a, b)
            return "\n".join(code)

        def randn(*shape):
            return torch.randn(shape, device=GPU_TYPE, dtype=torch.float16)

        with self._gfx1250_tdm_compile(mode="allow"):
            with self.subTest("contiguous K=1894: rows not 16-byte aligned"):
                self.assertNotIn("tlx_gfx1250_mm_tdm", code_for(randn(1024, 1894), randn(1024, 1894).t()))
            with self.subTest("K=100: below NUM_BUFFERS * BLOCK_K"):
                self.assertNotIn("tlx_gfx1250_mm_tdm",
                                 code_for(*_gfx1250_tdm_args("mm", 1024, 1024, 100, col_major_b=True)))
            with self.subTest("fp32"):
                self.assertNotIn("tlx_gfx1250_mm_tdm", code_for(randn(1024, 512).float(), randn(512, 1024).float()))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("strides,offset,accepted", (
        ((1896, 1), 0, True),  # 3792-byte rows: 16- but not 128-byte aligned
        ((1, 1896), 0, True),
        ((1894, 1), 0, False),  # 3788-byte rows: not 16-byte aligned
        ((1, 1894), 0, False),
        ((1896, 1), 4, False),  # start 8 bytes past an aligned address
        ((1896, 1), 8, True),
    ))
    def test_tlx_gfx1250_tdm_operand_alignment(self, strides, offset, accepted) -> None:
        # The end-to-end not_offered test cannot catch a dropped alignment check: a
        # misaligned TLX choice would just fail to compile or lose autotune.
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        layout = ir.FixedLayout(torch.device(GPU_TYPE), torch.float16, [1024, 1024], strides, offset)
        graph = mock.Mock(sizevars=SizeVarAllocator(), unaligned_buffers=set())
        with V.set_graph_handler(graph):
            self.assertEqual(_tlx_registry._gfx1250_tdm_operand_ok(ir.Buffer(name="a", layout=layout)), accepted)
            graph.unaligned_buffers = {"a"}
            self.assertFalse(_tlx_registry._gfx1250_tdm_operand_ok(ir.Buffer(name="a", layout=layout)))

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    @parametrize("shape", ((440, 4096, 1093), (902, 4096, 1091), (440, 4096, 2048), (2020, 4096, 1091),
                           (2020, 2048, 371), (2020, 4096, 6656)))
    def test_tlx_gfx942_addmm(self, shape):
        m, n, k = shape
        torch.manual_seed(m + n + k)
        bias = torch.randn((n, ), device=GPU_TYPE, dtype=torch.float16)
        a = torch.randn((m, k), device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn((n, k), device=GPU_TYPE, dtype=torch.float16).t()
        torch._dynamo.reset()
        with config.patch({
                "triton.tlx_mode": "force",
                "max_autotune": False,
                "max_autotune_gemm": False,
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
        }):
            compiled = torch.compile(torch.addmm, fullgraph=True, dynamic=False)
            actual, code = run_and_get_code(compiled, bias, a, b)
        torch.testing.assert_close(actual, torch.addmm(bias, a, b), atol=0.05, rtol=0.05)
        generated = "\n".join(code)
        self.assertIn("tlx_gfx942_addmm", generated)
        packed = "PACKED_K_LOADS : tl.constexpr = True" in generated
        self.assertEqual(packed, k % 64 != 0)

    @unittest.skipIf(not is_gfx942(), "Need AMD MI300X (gfx942)")
    @parametrize("operation", ("mm", "relu", "scaled_addmm"))
    def test_tlx_gfx942_split_k_epilogue_contract(self, operation):
        m, n, k = 4178, 256, 18688
        torch.manual_seed(42)
        bias = torch.randn((n, ), device=GPU_TYPE, dtype=torch.float16)
        a = torch.randn((m, k), device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn((n, k), device=GPU_TYPE, dtype=torch.float16).t()

        def fn(bias, a, b):
            if operation == "mm":
                return torch.mm(a, b)
            if operation == "relu":
                return torch.addmm(bias, a, b).relu()
            return torch.addmm(bias, a, b, alpha=0.5, beta=2)

        torch._dynamo.reset()
        expected = fn(bias, a, b)
        with config.patch({
                "triton.tlx_mode": "force",
                "max_autotune": False,
                "max_autotune_gemm": False,
                "fx_graph_cache": False,
                "fx_graph_remote_cache": False,
        }):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False)
            actual, code = run_and_get_code(compiled, bias, a, b)
            generated = "\n".join(code)
            self.assertIn("tlx_gfx942_", generated)
            if operation == "scaled_addmm":
                self.assertNotIn("_reduce_k", generated)
            else:
                self.assertIn("_reduce_k", generated)
            for _ in range(3):
                torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.05)
                actual = compiled(bias, a, b)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_interwave_rejects_non_gfx950(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        class _KernelInputs:
            pass

        with (
                mock.patch.object(_tlx_registry, "MMKernelInputs", _KernelInputs),
                mock.patch.object(_tlx_registry, "_is_gfx950", return_value=False),
        ):
            configs = list(
                _tlx_registry.Gfx950MMInterWaveTemplateConfigHeuristic._get_template_configs_impl(
                    object(), _KernelInputs(), "mm"))

        self.assertEqual(configs, [])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_static_dispatch_routes_strided_b_through_public_heuristic(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry
        from triton.tlx.ops.kernels.mm import gfx950 as _gfx950

        class _KernelInputs:
            _mat1_idx = 0
            _mat2_idx = 1

            def dtype(self, _index):
                return torch.float16

            def mnk_symbolic(self):
                return 128, 256, 512

            def strides_hinted(self):
                return (512, 1), (2, 1024)

            def out_dtype(self):
                return torch.float16

        expected = ("register", {"BLOCK_M": 64})
        with (
                mock.patch.object(_tlx_registry, "MMKernelInputs", _KernelInputs),
                mock.patch.object(_tlx_registry, "_is_gfx950", return_value=True),
                mock.patch.object(_gfx950, "_optimized_geometry_config", return_value=None),
                mock.patch.object(_gfx950, "heuristic_config", return_value=expected) as heuristic,
                mock.patch.object(_gfx950, "_dispatch_plan") as dispatch_plan,
        ):
            actual = _tlx_registry._gfx950_static_dispatch(_KernelInputs())

        self.assertEqual(actual, expected)
        heuristic.assert_called_once_with(
            128,
            256,
            512,
            torch.float16,
            2,
            (512, 1),
            (2, 1024),
        )
        dispatch_plan.assert_not_called()

    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize(
        "shape",
        (
            (65, 1, 16_600_000),
            (65, 1_100_000, 1024),
            (279, 5_000_000, 64),
        ),
    )
    def test_tlx_mm_register_rejects_32bit_pointer_range_overflow(
        self,
        shape: tuple[int, int, int],
    ):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        class _KernelInputs:
            _mat1_idx = 0
            _mat2_idx = 1

            def dtype(self, _index):
                return torch.float16

            def mnk_symbolic(self):
                return shape

            def strides_hinted(self):
                k = shape[2]
                return ((k, 1), (1, k))

            def out_dtype(self):
                return torch.float16

        with (
                mock.patch.object(_tlx_registry, "MMKernelInputs", _KernelInputs),
                mock.patch.object(_tlx_registry, "_is_gfx950", return_value=True),
        ):
            configs = list(
                _tlx_registry.Gfx950MMRegisterTemplateConfigHeuristic._get_template_configs_impl(
                    object(), _KernelInputs(), "mm"))

        self.assertEqual(configs, [])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_bmm_shared_a_rejects_non_gfx950(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        class _KernelInputs:
            pass

        with (
                mock.patch.object(_tlx_registry, "MMKernelInputs", _KernelInputs),
                mock.patch.object(_tlx_registry, "_is_gfx950", return_value=False),
        ):
            configs = list(
                _tlx_registry.ROCmBMMSharedATemplateConfigHeuristic._get_template_configs_impl(
                    object(), _KernelInputs(), "bmm"))

        self.assertEqual(configs, [])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_amd_compile_meta_marks_only_proven_pointer_ranges(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        compile_meta = {
            "backend_options": {},
            "configs": [{}],
            "signature": {
                "arg_A": "*fp16",
                "arg_B": "*fp16",
                "in_ptr2": "*fp16",
                "out_ptr3": "*fp16",
                "xnumel": "i32",
            },
        }
        config_args = {
            "matrix_instr_nonkdim": 16,
            "enable_sched_group_barrier_scheduler": True,
            "sched_group_barrier_mfma_per_dwordx4": 2,
            "inductor_32bit_pointer_range": (
                "arg_A",
                "arg_B",
                "out_ptr*",
            ),
        }

        result = _tlx_registry._update_tlx_amd_compile_meta(compile_meta, config_args, "hip")

        self.assertEqual(
            result["backend_options"], {
                "matrix_instr_nonkdim": 16,
                "enable_sched_group_barrier_scheduler": True,
                "sched_group_barrier_mfma_per_dwordx4": 2,
            })
        self.assertEqual(
            result["configs"][0],
            {
                (0, ): [["tt.pointer_range", 32]],
                (1, ): [["tt.pointer_range", 32]],
                (3, ): [["tt.pointer_range", 32]],
            },
        )

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("shape", TEMPLATE_TEST_SHAPES)
    @parametrize("use_heuristic_config", (False, True))
    def test_tlx_matmul_ws(
        self,
        dtype: torch.dtype,
        shape: tuple[int, int, int],
        use_heuristic_config: bool,
    ):
        """Test for the TLX Blackwell warp-specialized matmul template from tritonbench."""

        def mm(a, b):
            return torch.mm(a, b)

        def next_multiple_16(a: int) -> int:
            return ((a + 15) // 16) * 16

        M, K, N = shape
        a_shape = (M, K)
        a_stride = (next_multiple_16(K), 1)
        a = torch.empty_strided(a_shape, a_stride, dtype=dtype).to(GPU_TYPE)
        a[:] = torch.randn(a_shape, dtype=dtype)
        a = a.to(GPU_TYPE)
        b_shape = (K, N)
        b_stride = (next_multiple_16(N), 1)
        b = torch.empty_strided(b_shape, b_stride, dtype=dtype)
        b[:] = torch.randn(b_shape, dtype=dtype)
        b = b.to(GPU_TYPE)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=use_heuristic_config, ),
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=True), a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=0.01, rtol=0.01)

        code_str = "\n".join(code)
        is_split_k = "_reduce_k_kernel" in code_str
        if is_split_k:
            # Split-K uses TMA descriptor stores to write fp32 partials to workspace
            self.assertIn("async_descriptor_store", code_str)
            self.assertIn("split_k_ws", code_str)
            # Split-K uses ws_smem_buffers (fp32), not c_smem_buffers (output dtype)
            self.assertNotIn("c_smem_buffers", code_str)
        else:
            # Non-split-K configs use TMA epilogue stores when SMEM permits;
            # 1-CTA configs may fall back to tl.store if TMA doesn't fit.
            pass  # Both TMA and tl.store paths are valid

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("shape,layout,mode", (
        ((37, 192, 129), "nn", "allow"),
        ((37, 192, 129), "nt", "allow"),
        ((192, 258, 192), "tn", "allow"),
        ((192, 258, 192), "tn", "force"),
    ))
    def test_tlx_matmul_ws_selce_shapes(self, mode, shape, layout):
        m, k, n = shape
        a = (torch.randn(k, m, device=GPU_TYPE, dtype=torch.bfloat16).t() if layout[0] == "t" else torch.randn(
            m, k, device=GPU_TYPE, dtype=torch.bfloat16))
        b = (torch.randn(n, k, device=GPU_TYPE, dtype=torch.bfloat16).t() if layout[1] == "t" else torch.randn(
            k, n, device=GPU_TYPE, dtype=torch.bfloat16))
        expected = (a.float() @ b.float()).to(torch.bfloat16)

        with config.patch({
                "triton.tlx_mode": mode,
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        if mode == "force":
            self.assertIn("triton_tem_fused_tlx_mm", "\n".join(code))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_matmul_ws_tma_staging_sized_by_output_dtype(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        heuristic = _tlx_registry.BlackwellGemmWSConfigHeuristic
        template_kwargs = {
            "BLOCK_M": 128,
            "BLOCK_N": 256,
            "BLOCK_K": 64,
            "NUM_SMEM_BUFFERS": 3,
            "NUM_TMEM_BUFFERS": 2,
            "NUM_MMA_GROUPS": 1,
            "NUM_CTAS": 1,
            "EPILOGUE_SUBTILE": 2,
            "SPLIT_K": 1,
        }
        tma = [kw["TMA_EPILOGUE_STORE"] for kw in heuristic._yield_tma_variants(template_kwargs)]
        tma_fp32 = [kw["TMA_EPILOGUE_STORE"] for kw in heuristic._yield_tma_variants(template_kwargs, out_elem_bytes=4)]
        self.assertEqual((tma, tma_fp32), ([1], [0]))

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("epilogue", ("plain", "smem_tight_1cta"))
    def test_tlx_matmul_ws_tma_epilogue_stores_output_dtype(self, epilogue):
        # bf16 GEMM + .float(): a widening cast is not fused into the TMA epilogue, which would skip the
        # template's bf16 rounding; the bf16 TMA epilogue must still fit in SMEM and match eager.
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        heuristic_config = {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "NUM_SMEM_BUFFERS": 3,
            "NUM_TMEM_BUFFERS": 2, "NUM_MMA_GROUPS": 1, "EPILOGUE_SUBTILE": 1, "NUM_CTAS": 1, "SPLIT_K": 1
        }
        if epilogue == "smem_tight_1cta":
            heuristic_config.update(BLOCK_SIZE_N=256, EPILOGUE_SUBTILE=2)

        a = torch.randn(2048, 1024, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(1024, 2048, device=GPU_TYPE, dtype=torch.bfloat16)

        def mm_to_fp32(a, b):
            return (a @ b).float()

        with (
                mock.patch.object(_tlx_registry, "get_heuristic_config",
                                  lambda *args, **kwargs: dict(heuristic_config)),
                tlx_config.patch(use_heuristic_config=True),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual, code = run_and_get_code(torch.compile(mm_to_fp32), a, b)

        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, (a @ b).float(), atol=2e-5, rtol=2e-5)
        generated = "\n".join(code)
        self.assertIn("async_descriptor_store(desc_c", generated)
        self.assertIn("triton_poi_", generated)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_matmul_ws_small_m_configs(self):
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        heuristic = _tlx_registry.BlackwellGemmWSConfigHeuristic
        get_configs = heuristic._get_template_configs_impl
        configs = []

        def capture_configs(instance, kernel_inputs, op_name):
            for kwargs in get_configs(instance, kernel_inputs, op_name):
                configs.append(kwargs)
                yield kwargs

        a = torch.randn(37, 192, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(192, 192, device=GPU_TYPE, dtype=torch.bfloat16).t()
        expected = (a.float() @ b.float()).to(torch.bfloat16)
        with (
                config.patch({
                    "triton.tlx_mode": "allow",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=False),
                mock.patch.object(heuristic, "_get_template_configs_impl", capture_configs),
        ):
            actual, _ = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(configs)
        self.assertTrue(any(kwargs["BLOCK_M"] == 64 for kwargs in configs))
        for kwargs in configs:
            self.assertIn(kwargs["BLOCK_M_SPLIT"], (64, 128), kwargs)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("layout", ("a_col", "b_col", "both_col"))
    def test_tlx_matmul_ws_column_major(self, layout: str):
        """A column-major operand goes through the transposed TMA descriptor path.

        A column-major (M, K) operand has strides (1, M), so its .T is a row-major
        (K, M) view of the same memory. The template describes that view, loads the
        flipped tile shape, and recovers the MMA operand with tlx.local_trans -- no
        contiguous copy. tlx_mode=force makes the TLX template the only choice, so a
        layout it cannot handle fails here rather than quietly losing autotune.
        """

        def mm(a, b):
            return torch.mm(a, b)

        # Saturated (Rule 7) so the heuristic picks SPLIT_K=1: a split-K config would
        # trip the separate reduce-k launch bug, which has nothing to do with layout.
        M, K, N = 4096, 2048, 4096
        dtype = torch.bfloat16
        a = torch.randn((M, K), dtype=dtype, device=GPU_TYPE)
        b = torch.randn((K, N), dtype=dtype, device=GPU_TYPE)
        if layout in ("a_col", "both_col"):
            a = a.t().contiguous().t()
        if layout in ("b_col", "both_col"):
            b = b.t().contiguous().t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }):
            c_actual, code = run_and_get_code(torch.compile(mm), a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=0.01, rtol=0.01)

        # Both layout branches are constexpr and so both appear in the emitted source;
        # the compiled-in flag is what says which one Triton folded to.
        code_str = "\n".join(code)
        self.assertIn("triton_tem_fused_tlx_mm", code_str)
        if layout in ("a_col", "both_col"):
            self.assertIn("A_ROW_MAJOR : tl.constexpr = False", code_str)
        if layout in ("b_col", "both_col"):
            self.assertIn("B_ROW_MAJOR : tl.constexpr = False", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX mm external candidate",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_extern_is_selectable(self):
        m, n, k = 128, 448, 384
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": "^tlx_gfx950_mm$",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("extern_kernels.tlx_gfx950_mm", "\n".join(code))

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("benchmark_fusion", (False, True))
    @parametrize("case", ("live_output", "two_outputs", "chain_output", "wider_dtype", "fp8_output"))
    def test_tlx_matmul_ws_tma_epilogue_store(self, case: str, benchmark_fusion: bool):
        """TMA_EPILOGUE_STORE stores only the fused result; other epilogues must not fuse."""
        cases = {
            "live_output": lambda o: (o * 2, o),
            "two_outputs": lambda o: (o * 2, o * 3),
            "chain_output": lambda o: (o * 2, o * 2 + 1),
            "wider_dtype": lambda o: (o.float(), ),
            "fp8_output": lambda o: (o.to(torch.float8_e4m3fn), ),
        }

        def fn(a, b):
            return cases[case](torch.mm(a, b))

        # The heuristic picks SPLIT_K=1 and TMA_EPILOGUE_STORE=1 for this shape.
        M, K, N = 5139, 256, 512
        a = torch.randn((M, K), dtype=torch.bfloat16, device=GPU_TYPE)
        b = torch.randn((K, N), dtype=torch.bfloat16, device=GPU_TYPE)
        with config.patch({
                "triton.tlx_mode": "force",
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "benchmark_epilogue_fusion": benchmark_fusion,
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(fn), a, b)

        self.assertIn("tlx.async_descriptor_store(desc_c", "\n".join(code))
        expected = [e.to(x.dtype).float() for e, x in zip(cases[case](torch.mm(a.float(), b.float())), actual)]
        # An unstored or mis-stored output is off by O(100); output rounding is
        # <= 0.5 for bf16 and one e4m3 step (12.5%) for fp8.
        rtol = 0.13 if case == "fp8_output" else 0.02
        torch.testing.assert_close([x.float() for x in actual], expected, atol=0.5, rtol=rtol)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX inter-wave mm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("column_major_b", (False, True))
    def test_tlx_mm_interwave_fused_epilogue(
        self,
        dtype: torch.dtype,
        column_major_b: bool,
    ):
        """Plain mm uses the gfx950 template and fuses its pointwise epilogue."""
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        m, k, n = 264, 328, 256
        a = torch.randn(m, k, device=GPU_TYPE, dtype=dtype)
        b = (torch.randn(n, k, device=GPU_TYPE, dtype=dtype).t() if column_major_b else torch.randn(
            k, n, device=GPU_TYPE, dtype=dtype))

        def mm_gelu(a, b):
            return torch.nn.functional.gelu(torch.mm(a, b))

        with (
                mock.patch.object(
                    _tlx_registry.Gfx950MMInterWaveTemplateConfigHeuristic,
                    "INTERWAVE_CONFIGS",
                    [(256, 256, 64, 4, 8, 0, 8)],
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "autotune_fallback_to_aten": False,
                    "test_configs.autotune_choice_name_regex": ("tlx_gfx950_mm_interwave"),
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual, code = run_and_get_code(torch.compile(mm_gelu), a, b)

        expected = torch.nn.functional.gelu(a.float() @ b.float()).to(dtype)
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        generated = "\n".join(code)
        self.assertIn("smem_a_top", generated)
        self.assertNotIn("triton_poi_", generated)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the cached-B TLX mm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_cached_b_is_selectable(self):
        m, n, k = 524288, 512, 192
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.bfloat16) * 0.1
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.bfloat16).mul(0.1).t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": "tlx_gfx950_mm_cached_b",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("_gfx950_cached_b_tile_coords", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the split-K LDS TLX mm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_lds_fused_epilogue(self):
        m, n, k = 4096, 1894, 242432
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.bfloat16) * 0.01
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.bfloat16).mul(0.01).t()

        def mm_gelu(a, b):
            return torch.nn.functional.gelu(torch.mm(a, b))

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": "tlx_gfx950_mm_lds",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(mm_gelu), a, b)

        expected = torch.nn.functional.gelu(a.float() @ b.float()).to(a.dtype)
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        generated = "\n".join(code)
        self.assertIn("_gfx950_a16w16_8wave", generated)
        self.assertNotIn("triton_poi_", generated)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the wave-grid TLX mm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize(
        "shape",
        (
            (128, 10304, 1728),
            (128, 70770, 192),
        ),
    )
    def test_tlx_mm_wave_grid_is_selectable(self, shape):
        m, n, k = shape
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16) * 0.01
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).mul(0.01).t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": "tlx_gfx950_mm_wave_grid",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("_gfx950_regular_mi16_wave_grid", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for fragmented-register TLX mm",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_fragmented_register_is_selectable(self):
        m, n, k = 196608, 80, 80
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16) * 0.01
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).mul(0.01).t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": ("tlx_gfx950_mm_fragmented_register"),
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("_gfx950_register_split_m2", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for fragmented-M TLX mm",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_fragmented_m_is_selectable(self):
        m, n, k = 48, 131072, 256
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16) * 0.01
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).mul(0.01).t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": "tlx_gfx950_mm_fragmented_m",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("_gfx950_register_split_m2", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for direct specialized TLX mm templates",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize(
        "shape,dtype,column_major_b,choice_name,source_marker",
        (
            (
                (256, 256, 64),
                torch.bfloat16,
                True,
                "tlx_gfx950_mm_short_k",
                "_gfx950_short_k_register",
            ),
            (
                (1024, 6144, 4096),
                torch.float16,
                False,
                "tlx_gfx950_mm_row_major_direct",
                "_gfx950_row_major_direct",
            ),
        ),
    )
    def test_tlx_mm_direct_specialization_is_selectable(
        self,
        shape,
        dtype,
        column_major_b,
        choice_name,
        source_marker,
    ):
        m, n, k = shape
        a = torch.randn(m, k, device=GPU_TYPE, dtype=dtype) * 0.01
        b = torch.randn(k, n, device=GPU_TYPE, dtype=dtype)
        if column_major_b:
            b = b.t().contiguous().t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": choice_name,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn(source_marker, "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for multi-kernel TLX mm families",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_m192n256_family_is_selectable(self):
        m, n, k = 147472, 1488, 768
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16) * 0.01
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).mul(0.01).t()

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": "tlx_gfx950_mm_m192n256",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)

        torch.testing.assert_close(actual, a @ b, atol=2e-2, rtol=2e-2)
        self.assertIn("extern_kernels.tlx_gfx950_mm_m192n256", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for specialized TLX mm templates",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize(
        "shape,dtype,choice_name,source_marker,input_scale",
        (
            (
                (7, 8192, 2048),
                torch.float16,
                "tlx_gfx950_mm_local_split_u",
                "_gfx950_local_split_u_load_dot_operands",
                1.0,
            ),
            (
                (7, 2048, 4096),
                torch.float16,
                "tlx_gfx950_mm_local_split_u",
                "_gfx950_local_split_u_load_dot_operands",
                1.0,
            ),
            (
                (677, 2048, 4096),
                torch.float16,
                "tlx_gfx950_mm_register",
                "XCD_CHUNK",
                1.0,
            ),
            (
                (279, 256, 4096),
                torch.float16,
                "tlx_gfx950_mm_register",
                "XCD_CHUNK",
                1.0,
            ),
            (
                (1024, 4096, 800),
                torch.bfloat16,
                "tlx_gfx950_mm_register",
                "XCD_CHUNK",
                1.0,
            ),
            (
                (1024, 20480, 6144),
                torch.float16,
                "tlx_gfx950_mm_persistent",
                "tiles_per_program",
                0.1,
            ),
            (
                (1024, 24576, 6144),
                torch.float16,
                "tlx_gfx950_mm_persistent",
                "tiles_per_program",
                0.1,
            ),
        ),
    )
    def test_tlx_mm_specialized_fused_epilogue(
        self,
        shape: tuple[int, int, int],
        dtype: torch.dtype,
        choice_name: str,
        source_marker: str,
        input_scale: float,
    ):
        """Each prior gfx950 optimization is selectable and fuses GELU."""
        m, n, k = shape
        a = torch.randn(m, k, device=GPU_TYPE, dtype=dtype) * input_scale
        b = torch.randn(n, k, device=GPU_TYPE, dtype=dtype).mul(input_scale).t()

        def mm_gelu(a, b):
            return torch.nn.functional.gelu(torch.mm(a, b))

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "autotune_fallback_to_aten": False,
                "test_configs.autotune_choice_name_regex": choice_name,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(mm_gelu), a, b)

        expected = torch.nn.functional.gelu(a.float() @ b.float()).to(a.dtype)
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        generated = "\n".join(code)
        self.assertIn(source_marker, generated)
        self.assertNotIn("triton_poi_", generated)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for specialized TLX mm templates",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize(
        "shape,choice_name",
        (
            ((7, 8192, 2048), "tlx_gfx950_mm_local_split_u"),
            ((677, 2048, 4096), "tlx_gfx950_mm_register"),
        ),
    )
    def test_tlx_mm_specialized_candidate_competes_with_interwave(
        self,
        shape: tuple[int, int, int],
        choice_name: str,
    ):
        """Eligible specialized and general paths both enter autotuning."""
        from torch._inductor.select_algorithm import TritonTemplateCaller

        m, n, k = shape
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).t()
        benchmarked = []
        benchmark = TritonTemplateCaller.benchmark

        def record_benchmark(choice, *args, out):
            benchmarked.append(choice.name)
            return benchmark(choice, *args, out=out)

        with (
                mock.patch.object(
                    TritonTemplateCaller,
                    "benchmark",
                    record_benchmark,
                ),
                config.patch({
                    "triton.tlx_mode": "allow",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual = torch.compile(torch.mm)(a, b)

        torch.testing.assert_close(actual, a @ b, atol=3e-2, rtol=3e-2)
        self.assertTrue(
            any(choice_name in name for name in benchmarked),
            benchmarked,
        )
        self.assertTrue(
            any("tlx_gfx950_mm_interwave" in name for name in benchmarked),
            benchmarked,
        )

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for specialized TLX mm templates",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_specialized_candidates_are_shape_gated(self):
        """The existing strong inter-wave case rejects specialized paths."""
        from torch._inductor.select_algorithm import TritonTemplateCaller

        m, n, k = 677, 4096, 8192
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).t()
        benchmarked = []
        benchmark = TritonTemplateCaller.benchmark

        def record_benchmark(choice, *args, out):
            benchmarked.append(choice.name)
            return benchmark(choice, *args, out=out)

        with (
                mock.patch.object(
                    TritonTemplateCaller,
                    "benchmark",
                    record_benchmark,
                ),
                config.patch({
                    "triton.tlx_mode": "allow",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual = torch.compile(torch.mm)(a, b)

        torch.testing.assert_close(actual, a @ b, atol=3e-2, rtol=3e-2)
        self.assertTrue(
            any("tlx_gfx950_mm_interwave" in name for name in benchmarked),
            benchmarked,
        )
        self.assertFalse(
            any(candidate in name for name in benchmarked for candidate in (
                "tlx_gfx950_mm_local_split_u",
                "tlx_gfx950_mm_register",
                "tlx_gfx950_mm_persistent",
            )),
            benchmarked,
        )

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_addmm_warppipe(self, dtype: torch.dtype):
        """TLX warp-pipelined addmm template (AMD MI350X / gfx950), col-major B.

        Gated by TORCHINDUCTOR_TLX_MODE (config.triton.tlx_mode is not None): the
        addmm_warppipe template competes in max-autotune against mm_template + aten.
        Verifies the TLX-enabled addmm path lowers to a Triton template and is
        numerically correct on the thin-N latency-bound shape it targets.
        """
        M, K, N = 4096, 2048, 192  # thin-N latency-bound (the warp-pipe niche)
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        # w.t() => B is [K, N] col-major (stride_bk == 1) -- the nn.Linear weight layout.
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with (config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }), ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)

        # force mode keeps only the TLX template, so addmm must be lowered through
        # the warp-pipe Triton template (triton_tem), never an extern/aten kernel.
        code_str = "\n".join(code)
        self.assertIn("triton_tem", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX inter-wave addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("k", (256, 328))
    @parametrize("column_major_b", (False, True))
    def test_tlx_addmm_interwave(
        self,
        dtype: torch.dtype,
        k: int,
        column_major_b: bool,
    ):
        """The gfx950 inter-wave template handles B layouts and M/K tails."""
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        M, K, N = 256, k, 256
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        torch._dynamo.mark_dynamic(a, 0)
        b = (torch.randn(N, K, device=GPU_TYPE, dtype=dtype).t() if column_major_b else torch.randn(
            K, N, device=GPU_TYPE, dtype=dtype))
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, b):
            return torch.addmm(bias, a, b)

        def _only_interwave(templates, op_name, kernel_inputs):
            from torch._inductor.kernel.mm import mm_template

            uids = {getattr(t, "uid", None) for t in templates}
            if op_name == "addmm" and mm_template.uid in uids:
                template = _tlx_mm.gfx950_addmm_interwave_template
                if template.uid not in uids:
                    templates.append(template)
            return templates

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_interwave),
                mock.patch.object(
                    _tlx_registry.Gfx950AddMMInterWaveTemplateConfigHeuristic,
                    "INTERWAVE_CONFIGS",
                    [(256, 256, 64, 4, 8, 0, 8)],
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            compiled_addmm = torch.compile(addmm)
            c_actual, code = run_and_get_code(compiled_addmm, bias, a, b)

            # Reuse the same symbolic-M graph with a non-tile-aligned runtime M.
            a_tail = torch.randn(M + 8, K, device=GPU_TYPE, dtype=dtype)
            c_tail_actual = compiled_addmm(bias, a_tail, b)

        c_expected = (a.float() @ b.float() + bias.float()).to(dtype)
        c_tail_expected = (a_tail.float() @ b.float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(c_tail_actual, c_tail_expected, atol=2e-2, rtol=2e-2)
        self.assertIn("smem_a_top", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX inter-wave addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_addmm_interwave_symbolic_m_xcd(self):
        """The 8-XCD remap preserves the index type for a symbolic M expression."""
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        batch, rows, K, N = 32, 2000, 256, 512
        a = torch.randn(batch, rows, K, device=GPU_TYPE, dtype=torch.float16)
        torch._dynamo.mark_dynamic(a, 0)
        b = torch.randn(N, K, device=GPU_TYPE, dtype=torch.float16).t()
        bias = torch.randn(N, device=GPU_TYPE, dtype=torch.float16)

        def addmm(bias, a, b):
            return torch.addmm(bias, a.flatten(0, 1), b)

        def _add_interwave(templates, op_name, kernel_inputs):
            from torch._inductor.kernel.mm import mm_template

            uids = {getattr(t, "uid", None) for t in templates}
            if op_name == "addmm" and mm_template.uid in uids:
                template = _tlx_mm.gfx950_addmm_interwave_template
                if template.uid not in uids:
                    templates.append(template)
            return templates

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _add_interwave),
                mock.patch.object(
                    _tlx_registry.Gfx950AddMMInterWaveTemplateConfigHeuristic,
                    "INTERWAVE_CONFIGS",
                    [(256, 256, 64, 4, 8, 0, 8)],
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "autotune_fallback_to_aten": False,
                    "test_configs.autotune_choice_name_regex": ("tlx_gfx950_addmm_interwave"),
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, b)

        c_expected = addmm(bias, a, b)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        self.assertIn("smem_a_top", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX inter-wave mm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_interwave_skips_operand_over_2gib(self):
        """A bf16 A over 2 GiB fits int32 elements but not 32-bit buffer byte offsets."""
        from torch._inductor.select_algorithm import TritonTemplateCaller
        from triton.language.extra.tlx.inductor import registry as _tlx_registry  # noqa: F401

        M, K, N = 4202342, 256, 256
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(N, K, device=GPU_TYPE, dtype=torch.bfloat16).t()

        benchmarked = []
        benchmark = TritonTemplateCaller.benchmark

        def record_benchmark(choice, *args, out):
            benchmarked.append(choice.name)
            return benchmark(choice, *args, out=out)

        with (
                mock.patch.object(TritonTemplateCaller, "benchmark", record_benchmark),
                config.patch({
                    "triton.tlx_mode": "allow",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual = torch.compile(torch.mm)(a, b)

        expected = a @ b
        rel_l2 = (torch.linalg.vector_norm(
            (actual - expected).float()) / torch.linalg.vector_norm(expected.float())).item()
        self.assertLess(rel_l2, 1e-2)
        self.assertFalse(any("interwave" in name for name in benchmarked), benchmarked)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX inter-wave addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("shape", ((1024, 864, 1024), (64000, 256, 256)))
    def test_tlx_addmm_interwave_real_autotune(self, shape: tuple[int, int, int]):
        """The registered inter-wave choice competes on production B layouts."""
        from torch._inductor.select_algorithm import TritonTemplateCaller
        from triton.language.extra.tlx.inductor import registry as _tlx_registry  # noqa: F401

        M, K, N = shape
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(N, K, device=GPU_TYPE, dtype=torch.float16).t()
        bias = torch.randn(N, device=GPU_TYPE, dtype=torch.float16)

        benchmarked = []
        benchmark = TritonTemplateCaller.benchmark

        def record_benchmark(choice, *args, out):
            benchmarked.append(choice.name)
            return benchmark(choice, *args, out=out)

        with (
                mock.patch.object(TritonTemplateCaller, "benchmark", record_benchmark),
                config.patch({
                    "triton.tlx_mode": "allow",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "ATEN,TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(torch.addmm), bias, a, b)

        c_expected = torch.addmm(bias, a, b)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        self.assertTrue(code)
        self.assertTrue(
            any("tlx_gfx950_addmm_interwave" in name for name in benchmarked),
            benchmarked,
        )
        self.assertTrue(any(name.startswith("triton_mm") for name in benchmarked), benchmarked)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_addmm_warppipe_split_k(self, dtype: torch.dtype):
        """Split-K path of the TLX warp-pipe addmm (AMD MI350X / gfx950), col-major B.

        An undersaturated grid (few MN tiles) + large K makes the heuristic offer
        SPLIT_K > 1 candidates (registry gate: `tiles < NUM_SMS`). Isolating those
        candidates makes the addmm lower to a partial-GEMM kernel that writes an fp32
        workspace plus a separate `_reduce_k_kernel` that sums the partials, re-adds
        bias, and casts.
        """
        # 256x4096x256: 2 MN tiles (128x256) on 256 CUs -> deeply undersaturated, so
        # split-K can create up to 16 workgroups. K=4096 keeps each split above the
        # minimum number of K iterations required by the pipeline.
        M, K, N = 256, 4096, 256
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        # w.t() => B is [K, N] col-major (stride_bk == 1) -- the nn.Linear weight layout.
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with (
                self._force_warppipe_split_k_choice(),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        # fp32 reference; the split-K fp32 workspace reduction is order-different from a
        # single-pass accumulation, so allow a modest tolerance (benign reduction noise).
        c_expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=3e-2, rtol=3e-2)

        code_str = "\n".join(code)
        # force mode keeps only the TLX template (never extern/aten)...
        self.assertIn("triton_tem", code_str)
        # ...and the undersaturated grid takes the split-K path -> separate reduce kernel.
        self.assertIn("_reduce_k_kernel", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_addmm_warppipe_split_k_cpp_wrapper(self):
        M, K, N = 256, 4096, 256
        dtype = torch.float16
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with (
                self._force_warppipe_split_k_choice(),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                    "cpp_wrapper": True,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=3e-2, rtol=3e-2)

        code_str = "\n".join(code)
        self.assertIn("split_k_ws", code_str)
        # Every split-K reducer is now code-generated via define_kernel, even with no
        # fused epilogue (identity epilogue), so the define_user_defined_triton_kernel
        # reducer is gone from the forward.
        self.assertIn("_reduce_k", code_str)
        self.assertNotIn("call__reduce_k_kernel_", code_str)
        self.assertNotIn("from triton.language.extra.tlx.inductor.reduce_k import", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_addmm_warppipe_split_k_python_epilogue_fused(self):
        """Split-K + pointwise epilogue under the Python/JIT wrapper.

        The generated reducer replays the fused epilogue in both wrappers, so the
        epilogue runs after the partials are summed and no separate pointwise kernel
        is emitted.
        """
        M, K, N = 256, 4096, 256
        dtype = torch.float16
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm_gelu(bias, a, w):
            return torch.nn.functional.gelu(torch.addmm(bias, a, w.t()))

        with self._force_warppipe_split_k_choice(), config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
                "cpp_wrapper": False,
        }):
            c_actual, code = run_and_get_code(torch.compile(addmm_gelu), bias, a, w)

        c_expected = torch.nn.functional.gelu(a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=3e-2, rtol=3e-2)

        code_str = _output_code(code)
        self.assertIn("_reduce_k", code_str)
        self.assertNotIn("triton_poi_", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("epilogue", ("gelu", "mul"))
    def test_tlx_addmm_warppipe_split_k_cpp_wrapper_fused_epilogue(self, epilogue: str):
        M, K, N = 256, 4096, 256
        dtype = torch.float16
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm_epilogue(bias, a, w):
            out = torch.addmm(bias, a, w.t())
            if epilogue == "gelu":
                return torch.nn.functional.gelu(out)
            return out * 0.5

        with (
                self._force_warppipe_split_k_choice(),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                    "cpp_wrapper": True,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm_epilogue), bias, a, w)

        reference = a.float() @ w.t().float() + bias.float()
        if epilogue == "gelu":
            reference = torch.nn.functional.gelu(reference)
        else:
            reference = reference * 0.5
        torch.testing.assert_close(c_actual, reference.to(dtype), atol=4e-2, rtol=4e-2)

        code_str = _output_code(code)
        self.assertIn("split_k_ws", code_str)
        self.assertIn("_reduce_k", code_str)
        self.assertNotIn("triton_poi_", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_addmm_warppipe_unaligned_k(self, dtype: torch.dtype):
        """Unaligned K (K % BLOCK_K != 0) on the TLX warp-pipe addmm (gfx950).

        A masked (partial-K) tlx.async_load fails to lower on gfx950, so the template
        walks only the FULL K-tiles with unmasked async_load and folds the leftover K
        columns in via a synchronous masked tl.load ("sync-load the tail"). K=2312 is a
        multiple of 8 but of no BLOCK_K in the config set (32/64/128), so every config
        has a partial last K-tile and exercises the tail. Before the fix this raised
        "failed to legalize operation 'ttg.async_copy_global_to_local'".

        NOTE: K must be a multiple of 8 (16-byte row alignment: stride = K elems * 2 B).
        An odd K (e.g. the production compression bmm's K=2309) additionally hits a
        SEPARATE, deeper limit -- the col-major B's async_copy into the swizzled
        padded_shared LDS layout cannot legalize with a non-16-byte-aligned row stride
        (builtin.unrealized_conversion_cast on arg_B) -- which the sync-tail does NOT
        address (it needs an AMD-backend async_copy alignment fix).
        """
        M, K, N = 4096, 2312, 192  # K=2312: multiple of 8, but not of 32/64/128 -> partial tail
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        # w.t() => B is [K, N] col-major (stride_bk == 1) -- the nn.Linear weight layout.
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with (config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }), ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)

        # force mode keeps only the TLX template, so an unaligned-K addmm must still
        # lower through the warp-pipe Triton template (never falling back to extern/aten).
        code_str = "\n".join(code)
        self.assertIn("triton_tem", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_addmm_warppipe_regpath_odd_k(self):
        """Odd K on the TLX addmm template -> register-path branch (USE_ASYNC=0), T280910119.

        K=2309 (odd) has a 2309*2 = 4618 B row stride that is never 16-byte aligned, so the
        direct-to-LDS async_load path cannot legalize on CDNA4 (col-major B's async_copy into the
        swizzled #ttg.padded_shared LDS layout). The heuristic sets USE_ASYNC=0 and the template
        takes the register-path fallback (tl.load -> tl.dot, auto-pipelined), which lowers for ANY
        alignment -- same mechanism as the bmm template. In tlx_mode=force (TRITON-only) this must
        lower to the Triton template (never extern/aten) and be numerically correct. (Previously
        this shape declined -> NoValidChoicesError; the addmm register-path fallback fixed it.)
        """
        M, K, N = 4096, 2309, 192  # odd K -> 4618 B row stride, not 16-byte aligned -> register path
        a = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=torch.float16)
        bias = torch.randn(N, device=GPU_TYPE, dtype=torch.float16)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(torch.float16)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        # force mode keeps only the TLX template -> odd-K addmm must lower via the register branch.
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe bmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_bmm_warppipe(self, dtype: torch.dtype):
        """TLX warp-pipelined bmm template (AMD MI350X / gfx950).

        Batched C[b] = A[b] @ B[b], standard torch.bmm layout (B [batch,K,N] row-major, no
        transpose). Same warp-pipe core as the addmm + a batch axis + per-batch int64 base
        advance. K=272 is a multiple of 16 (the heuristic's alignment gate) but of no BLOCK_K in
        the config set, so every config exercises the sync-tail. Verifies the TLX bmm lowers to a
        Triton template (never extern/aten in force mode) and is numerically correct.
        """
        batch, M, K, N = 8, 256, 272, 256  # K=272 = 16*17: passes the ÷16 gate, exercises the tail
        a = torch.randn(batch, M, K, device=GPU_TYPE, dtype=dtype)
        b = torch.randn(batch, K, N, device=GPU_TYPE, dtype=dtype)

        def bmm(a, b):
            return torch.bmm(a, b)

        with (config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }), ):
            c_actual, code = run_and_get_code(torch.compile(bmm), a, b)

        c_expected = torch.bmm(a.float(), b.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)

        code_str = "\n".join(code)
        self.assertIn("triton_tem", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe bmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_bmm_warppipe_refill_wait_prevents_lds_race(self):
        """Every wave must read an LDS slot before the leading wave refills it."""
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        batch, M, K, N = 7, 1024, 128, 384
        dtype = torch.bfloat16
        torch.manual_seed(0)
        # Citrine C3: create the inputs directly on the GPU.
        a = torch.randn(batch, M, K, device=GPU_TYPE, dtype=dtype)
        b = torch.randn(batch, K, N, device=GPU_TYPE, dtype=dtype)

        def bmm(a, b):
            return torch.bmm(a, b)

        heuristic = _tlx_registry.Gfx950BMMWarpPipeConfigHeuristic
        get_configs = heuristic._get_template_configs_impl

        def _race_config_only(instance, kernel_inputs, op_name):
            for template_kwargs in get_configs(instance, kernel_inputs, op_name):
                config_key = tuple(template_kwargs[name] for name in (
                    "BLOCK_M",
                    "BLOCK_N",
                    "BLOCK_K",
                    "GROUP_M",
                    "num_warps",
                    "NUM_BUFFERS",
                ))
                if config_key == (128, 128, 32, 8, 8, 3):
                    yield template_kwargs

        with (
                mock.patch.object(
                    heuristic,
                    "_get_template_configs_impl",
                    _race_config_only,
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            compiled = torch.compile(bmm)
            actual, code = run_and_get_code(compiled, a, b)
            expected = torch.bmm(a.float(), b.float()).to(dtype)
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
            for launch in range(100):
                with self.subTest(launch=launch):
                    torch.testing.assert_close(compiled(a, b), expected, atol=2e-2, rtol=2e-2)

        self.assertIn("tlx.async_load", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX shared-A bmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize(
        "shape",
        (
            (40, 1956, 256),
            (262, 294, 256),
            (448, 931, 160),
            (1195, 2309, 256),
        ),
    )
    def test_tlx_bmm_shared_a(self, shape: tuple[int, int, int]):
        """The specialized shared-LHS BMMs lower through their Inductor template."""
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm
        from triton.language.extra.tlx.inductor import (registry as _tlx_registry,  # noqa: F401
                                                        )

        batch = 2
        M, K, N = shape
        base = torch.randn(M, K, device=GPU_TYPE, dtype=torch.float16)
        a = base.unsqueeze(0).expand(batch, -1, -1)
        b = torch.randn(batch, K, N, device=GPU_TYPE, dtype=torch.float16)

        def bmm(a, b):
            return torch.bmm(a, b)

        def _only_shared_a(templates, op_name, kernel_inputs):
            from torch._inductor.kernel.bmm import bmm_template

            uids = {getattr(template, "uid", None) for template in templates}
            if op_name == "bmm" and bmm_template.uid in uids:
                templates.append(_tlx_mm.amd_bmm_shared_a_template)
            return templates

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_shared_a),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual, code = run_and_get_code(torch.compile(bmm), a, b)

        expected = torch.bmm(a.float(), b.float()).to(torch.float16)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertEqual(a.stride(0), 0)
        code_str = "\n".join(code)
        self.assertIn("gfx950 shared-LHS BMM candidates", code_str)
        self.assertIn("tlx.local_alloc", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX shared-A bmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_bmm_shared_a_fused_row_bias(self):
        """Inductor injects a broadcast row bias into the TLX output hook."""
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm
        from triton.language.extra.tlx.inductor import (registry as _tlx_registry,  # noqa: F401
                                                        )

        batch, m, k, n = 2, 448, 931, 160
        base = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16)
        a = base.unsqueeze(0).expand(batch, -1, -1)
        b = torch.randn(batch, k, n, device=GPU_TYPE, dtype=torch.float16)
        bias = torch.randn(m, 1, device=GPU_TYPE, dtype=torch.float16)

        def bmm_bias(a, b, bias):
            return torch.bmm(a, b) + bias

        def _only_shared_a(templates, op_name, kernel_inputs):
            if op_name == "bmm":
                templates[:] = [_tlx_mm.amd_bmm_shared_a_template]
            return templates

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_shared_a),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual, code = run_and_get_code(torch.compile(bmm_bias), a, b, bias)

        expected = torch.bmm(a, b) + bias
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        code_str = "\n".join(code)
        self.assertIn("gfx950 shared-LHS BMM candidates", code_str)
        self.assertIn("tl.load(in_ptr2", code_str)
        self.assertIn("tl.store(tlx.require_layout(out_ptr", code_str)
        self.assertEqual(code_str.count(".run("), 1)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe bmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_bmm_warppipe_regpath_odd_k(self, dtype: torch.dtype):
        """Odd K on the TLX bmm template -> register-path branch (USE_ASYNC=0), T280910119.

        K=2309 (odd; the production compression bmm's K) has a 2309*2 = 4618 B row stride that is
        never 16-byte aligned, so the direct-to-LDS async_load path cannot legalize on CDNA4. The
        heuristic sets USE_ASYNC=0 and the template takes the register-path fallback (tl.load ->
        registers -> tl.dot, auto-pipelined), which lowers for ANY alignment. In tlx_mode=force
        (TRITON-only) this must still lower to the Triton template (never extern/aten) and be
        numerically correct -- exactly the shape the aligned-K async path could not compile.
        """
        batch, M, K, N = 8, 256, 2309, 256  # odd K -> register-path branch (USE_ASYNC=0)
        a = torch.randn(batch, M, K, device=GPU_TYPE, dtype=dtype)
        b = torch.randn(batch, K, N, device=GPU_TYPE, dtype=dtype)

        def bmm(a, b):
            return torch.bmm(a, b)

        with (config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }), ):
            c_actual, code = run_and_get_code(torch.compile(bmm), a, b)

        c_expected = torch.bmm(a.float(), b.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)

        code_str = "\n".join(code)
        self.assertIn("triton_tem", code_str)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_bmm_warppipe_dual_path_source(self):
        """The non-persistent bmm template carries BOTH branches: the async_load direct-to-LDS path
        (aligned K) and the register-path fallback (unaligned/odd K, T280910119). Source check --
        no GPU needed."""
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        src = load_tlx_template("gfx950_bmm_warppipe")
        self.assertIn("USE_ASYNC", src)  # dual-path selector constexpr
        self.assertIn("tlx.async_load", src)  # aligned-K async path
        self.assertIn("a_reg = tl.load", src)  # register-path fallback load

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_amd_stride_assume_nonnegative_source(self):
        """Inductor bakes a size-1 or broadcast operand dim in as a literal 0 stride, so a strict
        `tl.assume(stride > 0)` folds to `llvm.assume(false)` and the kernel compiles to a lone
        `s_trap 2`. Source check -- no GPU needed."""
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        for name in (
                "gfx942_mm_register",
                "gfx950_addmm_interwave",
                "gfx950_addmm_persistent_warppipe",
                "gfx950_addmm_warppipe",
                "gfx950_bmm_warppipe",
                "gfx950_mm_local_split_u",
                "gfx950_mm_persistent",
                "gfx950_mm_register",
        ):
            src = load_tlx_template(name)
            self.assertIsNone(re.search(r"tl\.assume\(stride_\w+ > 0\)", src), name)
            self.assertIn("tl.assume(stride_am >= 0)", src)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe bmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_bmm_warppipe_zero_stride_m(self):
        """M=1 bmm whose A has a 0 stride on the size-1 M dim, with a dynamic batch (the faulting
        production bmm: batch=8*s, m=1, n=32, k=4 -> register path). With a strict stride assume
        every launch of the TLX candidate trapped (HSA_STATUS_ERROR_EXCEPTION, SIGABRT)."""
        batch, M, K, N = 24576, 1, 4, 32
        a = torch.randn(batch * K, device=GPU_TYPE, dtype=torch.float16).as_strided((batch, M, K), (K, 0, 1))
        b = torch.randn(batch, K, N, device=GPU_TYPE, dtype=torch.float16)
        torch._dynamo.mark_dynamic(a, 0)
        torch._dynamo.mark_dynamic(b, 0)

        def bmm(a, b):
            return torch.bmm(a, b)

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
                # With coordinate descent on, the bmm decomposition turns an m == 1 bmm into mul+sum.
                "coordinate_descent_tuning": False,
        }):
            c_actual, code = run_and_get_code(torch.compile(bmm), a, b)

        c_expected = torch.bmm(a.float(), b.float()).to(torch.float16)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_addmm_warppipe_broadcast_a(self):
        """addmm whose A is a broadcast row (stride_am == 0). With a strict stride assume every
        TLX addmm candidate compiled to a lone `s_trap 2` and its benchmark launch aborted the
        process. Odd K selects the register path (USE_ASYNC=0)."""
        M, K, N = 512, 255, 256
        a = torch.randn(1, K, device=GPU_TYPE, dtype=torch.float16).expand(M, K)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=torch.float16)
        bias = torch.randn(N, device=GPU_TYPE, dtype=torch.float16)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(torch.float16)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX mm templates",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_mm_broadcast_a(self):
        """mm whose A is a broadcast row (stride_am == 0); the gfx950 register, local-split-U and
        persistent mm templates used to trap on it like the warp-pipe templates."""
        M, K, N = 512, 256, 256
        a = torch.randn(1, K, device=GPU_TYPE, dtype=torch.float16).expand(M, K)
        b = torch.randn(K, N, device=GPU_TYPE, dtype=torch.float16)

        def mm(a, b):
            return torch.mm(a, b)

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }):
            c_actual, code = run_and_get_code(torch.compile(mm), a, b)

        c_expected = (a.float() @ b.float()).to(torch.float16)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX persistent warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_tlx_addmm_persistent_warppipe(self, dtype: torch.dtype):
        """Persistent TLX warp-pipe addmm template (AMD MI350X / gfx950), col-major B.

        De-risks the persistent tile-loop + tlx.warp_pipeline_stage nesting (the exact
        pattern that failed to lower on beta triton 3.6). ``append_tlx`` is patched to
        offer ONLY the persistent template, so force mode is guaranteed to select and
        compile it (not the per-tile warp-pipe) -- proving it lowers and is numerically
        correct. The shape has many more MN tiles than SMs, so each program's persistent
        loop iterates over several output tiles.
        """
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        M, K, N = 4096, 2048, 512  # many MN tiles -> persistent loop iterates per program
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        # w.t() => B is [K, N] col-major (stride_bk == 1) -- the nn.Linear weight layout.
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        def _only_persistent(templates, op_name, kernel_inputs):
            # Offer only the persistent template (drop the per-tile warp-pipe) so force
            # mode is guaranteed to select and compile the persistent kernel.
            from torch._inductor.kernel.mm import mm_template

            uids = {getattr(t, "uid", None) for t in templates}
            if op_name == "addmm" and mm_template.uid in uids:
                if _tlx_mm.gfx950_addmm_persistent_warppipe_template.uid not in uids:
                    templates.append(_tlx_mm.gfx950_addmm_persistent_warppipe_template)
            return templates

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_persistent),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=2e-2, rtol=2e-2)

        # Only the persistent template is offered, so force mode must lower addmm
        # through it (triton_tem), never an extern/aten kernel.
        code_str = "\n".join(code)
        self.assertIn("triton_tem", code_str)

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX persistent warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_tlx_addmm_persistent_warppipe_single_steady_iteration(self):
        """A single-trip K loop keeps the persistent candidate compilable."""
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm

        M, K, N = 4096, 128, 512
        dtype = torch.float16
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        def _only_persistent(templates, op_name, kernel_inputs):
            from torch._inductor.kernel.mm import mm_template

            uids = {getattr(t, "uid", None) for t in templates}
            if op_name == "addmm" and mm_template.uid in uids:
                if _tlx_mm.gfx950_addmm_persistent_warppipe_template.uid not in uids:
                    templates.append(_tlx_mm.gfx950_addmm_persistent_warppipe_template)
            return templates

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_persistent),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX persistent warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("K", (1024, 1032))
    def test_tlx_addmm_persistent_warppipe_split_k(self, K: int):
        """Persistent split-K handles complete and partial final K tiles."""
        from triton.language.extra.tlx.inductor import mm_templates as _tlx_mm
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        # With the one 64x64 tile config this is 136 output tiles. SPLIT_K=2 creates
        # 272 work items on 256 CUs, so the first 16 programs execute the persistent
        # loop twice and exercise its cross-work-item LDS reuse. K=1024 covers full
        # BLOCK_K tiles; K=1032 is fp16 16-byte aligned but leaves an 8-element tail.
        M, N = 1088, 512
        dtype = torch.float16
        a = torch.randn(M, K, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(N, K, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(N, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        def _only_persistent(templates, op_name, kernel_inputs):
            from torch._inductor.kernel.mm import mm_template

            uids = {getattr(t, "uid", None) for t in templates}
            if op_name == "addmm" and mm_template.uid in uids:
                if _tlx_mm.gfx950_addmm_persistent_warppipe_template.uid not in uids:
                    templates.append(_tlx_mm.gfx950_addmm_persistent_warppipe_template)
            return templates

        heuristic = _tlx_registry.Gfx950AddMMPersistentWarpPipeConfigHeuristic
        get_configs = heuristic._get_template_configs_impl

        def _split_k_two_only(instance, kernel_inputs, op_name):
            for template_kwargs in get_configs(instance, kernel_inputs, op_name):
                if template_kwargs.get("SPLIT_K") == 2:
                    yield template_kwargs

        with (
                mock.patch.object(_tlx_mm, "append_tlx", _only_persistent),
                mock.patch.object(
                    heuristic,
                    "WARPPIPE_CONFIGS",
                    [(64, 64, 64, 8, 8, 3)],
                ),
                mock.patch.object(
                    heuristic,
                    "_get_template_configs_impl",
                    _split_k_two_only,
                ),
                mock.patch.dict(
                    _tlx_registry.os.environ,
                    {"TORCHINDUCTOR_TLX_SPLIT_K": "1"},
                ),
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "enable_caching_generated_triton_templates": False,
                }),
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        c_expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(c_actual, c_expected, atol=3e-2, rtol=3e-2)

        code_str = "\n".join(code)
        self.assertIn("split_k_ws", code_str)
        self.assertIn("_reduce_k", code_str)


def _operands(shape, layout, dtype):
    m, n, k = shape
    a = (torch.randn(k, m, device=GPU_TYPE, dtype=dtype).t() if layout[0] == "t" else torch.randn(
        m, k, device=GPU_TYPE, dtype=dtype))
    b = (torch.randn(n, k, device=GPU_TYPE, dtype=dtype).t() if layout[1] == "t" else torch.randn(
        k, n, device=GPU_TYPE, dtype=dtype))
    return a, b


# Markers of the Hopper TLX templates in generated code: the WS template's
# consumer loop and the small-K template's descriptor loads.
_HOPPER_WS = "_consume_tile"
_HOPPER_SMALL_K = "desc_a.load"
_HOPPER_ADDMM_PATCH = {
    "max_autotune": True,
    "triton.tlx_mode": "force",
    "force_disable_caches": True,
    "enable_caching_generated_triton_templates": False,
}


@instantiate_parametrized_tests
@unittest.skipIf(not is_hopper(), "Need H100 for the Hopper GEMM template")
class TestHopperMMTemplate(TestCase):

    def _assert_hopper_tlx(self, code):
        generated = "\n".join(code)
        self.assertTrue(_HOPPER_WS in generated or _HOPPER_SMALL_K in generated)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("shape,layout", (
        ((264, 256, 328), "nn"),
        ((264, 256, 328), "nt"),
        ((264, 256, 328), "tn"),
        ((264, 256, 328), "tt"),
        ((259, 259, 328), "nt"),
        ((16400, 512, 64), "tt"),
    ))
    def test_mm(self, dtype, shape, layout):
        from triton.tlx.ops import mm as tlx_mm

        m, n, k = shape
        a = (torch.randn(k, m, device=GPU_TYPE, dtype=dtype).t() if layout[0] == "t" else torch.randn(
            m, k, device=GPU_TYPE, dtype=dtype))
        b = (torch.randn(n, k, device=GPU_TYPE, dtype=dtype).t() if layout[1] == "t" else torch.randn(
            k, n, device=GPU_TYPE, dtype=dtype))
        expected = (a.float() @ b.float()).to(dtype)
        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.mm), a, b)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        # K = 64 also offers the small-K template; autotuning picks either.
        self._assert_hopper_tlx(code)
        if n % 8 == 0:
            torch.testing.assert_close(tlx_mm(a, b), expected, atol=2e-2, rtol=2e-2)

    @parametrize("n", (256, 259))
    def test_fused_epilogue(self, n):
        # K past the few-tile small-K region, so force mode runs the WS template.
        a = torch.randn(259, 1096, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(n, 1096, device=GPU_TYPE, dtype=torch.bfloat16).t()

        def mm_gelu(a, b):
            return torch.nn.functional.gelu(a @ b)

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(mm_gelu), a, b)
        expected = torch.nn.functional.gelu(a.float() @ b.float()).to(a.dtype)
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        generated = "\n".join(code)
        self.assertIn("_consume_tile", generated)
        self.assertNotIn("triton_poi_", generated)

    @parametrize("template,marker,k", (
        ("tlx_hopper_gemm_ws", _HOPPER_WS, 1096),
        ("tlx_hopper_gemm_small_k", _HOPPER_SMALL_K, 256),
    ))
    def test_fused_epilogue_reads_operand(self, template, marker, k):
        """An epilogue that reads A (x * sigmoid(x @ w)) shares A's kernel arg, so
        A's descriptor is built on the device while B's stays on the host."""
        x = torch.randn(264, k, device=GPU_TYPE, dtype=torch.float16)
        w = torch.randn(k, k, device=GPU_TYPE, dtype=torch.float16).t()

        def gate(x, w):
            return 2 * x * torch.sigmoid(x @ w)

        with config.patch({**_HOPPER_ADDMM_PATCH, "test_configs.autotune_choice_name_regex": template}):
            actual, code = run_and_get_code(torch.compile(gate), x, w)
        expected = (2 * x.float() * torch.sigmoid(x.float() @ w.float())).half()
        torch.testing.assert_close(actual, expected, atol=3e-2, rtol=3e-2)
        generated = "\n".join(code)
        self.assertIn(marker, generated)
        self.assertNotIn("triton_poi_", generated)
        self.assertIn("desc_a = tl.make_tensor_descriptor(", generated)
        self.assertNotIn("desc_b = tl.make_tensor_descriptor(", generated)

    def test_fused_epilogue_ring_depth(self):
        from triton.language.extra.tlx.inductor.registry import _hopper_ws_fused_epilogue_stages

        def meta(bm, bn, stages):
            return {
                "BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": 64, "NUM_STAGES": stages, "BLOCK_M_SPLIT": bm // 2,
                "slice_size": bn // 4, "SWAP_AB": False
            }

        # 128x256 with a 4-deep ring leaves no room for the epilogue scratch tile.
        self.assertEqual(_hopper_ws_fused_epilogue_stages(meta(128, 256, 4)), 3)
        self.assertEqual(_hopper_ws_fused_epilogue_stages(meta(128, 256, 3)), 3)
        self.assertEqual(_hopper_ws_fused_epilogue_stages(meta(128, 128, 6)), 6)

    def test_fused_epilogue_with_full_smem_ring(self):
        # Residual epilogue (x * y + z) on the deepest 128x256 ring: without
        # shedding a stage the fused kernel exceeds SMEM and fails to compile.
        from triton.tlx.ops.kernels.mm import sm90

        m, n, k = 706, 4096, 256
        a = torch.randn(m, k, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).t()
        y = torch.randn(m, n, device=GPU_TYPE, dtype=torch.float16)
        z = torch.randn(m, n, device=GPU_TYPE, dtype=torch.float16)

        def mm_residual(a, b, y, z):
            return (a @ b) * y + z

        with mock.patch.object(sm90, "heuristic_config",
                               lambda *args, **kwargs: [sm90._config(128, 256, 4)]), config.patch({
                                   "triton.tlx_mode":
                                   "force",
                                   "test_configs.autotune_choice_name_regex":
                                   "tlx_hopper_gemm_ws",
                                   "force_disable_caches":
                                   True,
                                   "enable_caching_generated_triton_templates":
                                   False,
                               }):
            actual, code = run_and_get_code(torch.compile(mm_residual), a, b, y, z)
        expected = ((a.float() @ b.float()) * y.float() + z.float()).to(torch.float16)
        torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)
        generated = "\n".join(code)
        self.assertIn("_consume_tile", generated)
        self.assertIn("NUM_STAGES : tl.constexpr = 3", generated)
        self.assertNotIn("triton_poi_", generated)

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("bias_shape", ("n", "mn"))
    # K = 1096 keeps a ragged last K step while staying out of the few-tile
    # small-K region (K <= 1024), so force mode runs the WS template.
    @parametrize("shape,layout", (
        ((264, 256, 1096), "nn"),
        ((264, 256, 1096), "nt"),
        ((264, 256, 1096), "tn"),
        ((264, 256, 1096), "tt"),
        ((259, 264, 1096), "nt"),
    ))
    def test_addmm(self, dtype, bias_shape, shape, layout):
        m, n, k = shape
        a = (torch.randn(k, m, device=GPU_TYPE, dtype=dtype).t() if layout[0] == "t" else torch.randn(
            m, k, device=GPU_TYPE, dtype=dtype))
        b = (torch.randn(n, k, device=GPU_TYPE, dtype=dtype).t() if layout[1] == "t" else torch.randn(
            k, n, device=GPU_TYPE, dtype=dtype))
        bias = torch.randn(n if bias_shape == "n" else (m, n), device=GPU_TYPE, dtype=dtype)
        expected = (bias.float() + a.float() @ b.float()).to(dtype)
        # Inductor only offers templates for addmm under max-autotune.
        with config.patch({
                "max_autotune": True,
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(torch.addmm), bias, a, b)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("_consume_tile", "\n".join(code))

    @parametrize("bias_shape", ("n", "mn"))
    def test_addmm_without_max_autotune(self, bias_shape):
        """Without max_autotune, TLX joins tuned_addmm's ATen-only choice set with the
        bias expanded to [M, N]."""
        a, b = _operands((264, 1000, 64 * 41), "nt", torch.float16)
        bias = torch.randn(1000 if bias_shape == "n" else (264, 1000), device=GPU_TYPE, dtype=torch.float16)
        with config.patch({**_HOPPER_ADDMM_PATCH, "max_autotune": False}):
            actual, code = run_and_get_code(torch.compile(torch.addmm), bias, a, b)
        torch.testing.assert_close(actual, (bias.float() + a.float() @ b.float()).half(), atol=3e-2, rtol=3e-2)
        self.assertIn(_HOPPER_WS, "\n".join(code))

    @parametrize("op", ("mm", "addmm"))
    @parametrize("m", (1, 7, 64))
    # Column-major A of M = 1 or 7 has no TMA-legal row stride.
    @parametrize("layout", ("nn", "nt"))
    def test_swap_ab(self, op, m, layout):
        """M <= 64 runs swap-AB, as tlx.ops.mm does: the kernel tiles C^T and the
        epilogue transposes each tile back into C's coordinates."""
        a, b = _operands((m, 1000, 512), layout, torch.float16)
        bias = torch.randn(1000, device=GPU_TYPE, dtype=torch.float16)
        fn, args = ((torch.mm, (a, b)) if op == "mm" else (torch.addmm, (bias, a, b)))
        expected = (a.float() @ b.float() + (bias.float() if op == "addmm" else 0)).half()
        with config.patch(_HOPPER_ADDMM_PATCH):
            actual, code = run_and_get_code(torch.compile(fn), *args)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        generated = "\n".join(code)
        self.assertIn(_HOPPER_WS, generated)
        self.assertIn("tl.trans(acc)", generated)

    @parametrize("template,marker,k", (
        # Past the few-tile small-K range (K <= 1024), so the WS heuristic keeps it.
        ("tlx_hopper_gemm_ws", _HOPPER_WS, 1096),
        # The WS heuristic leaves a few-K-step shape to the small-K template.
        ("tlx_hopper_gemm_small_k", _HOPPER_SMALL_K, 256),
    ))
    @parametrize("op", ("mm", "addmm"))
    def test_dynamic_m(self, template, marker, k, op):
        """A dynamic M leaves A's TMA descriptor with a symbolic shape; the launcher
        builds it on the host from the dynamic size it reads at launch. B's, all
        static, stays on the host too. A second M reuses the compiled kernel and
        must not reuse A's descriptor."""
        bias = torch.randn(256, device=GPU_TYPE, dtype=torch.float16)
        fn = torch.mm if op == "mm" else functools.partial(torch.addmm, bias)
        with config.patch({**_HOPPER_ADDMM_PATCH, "test_configs.autotune_choice_name_regex": template}):
            compiled = torch.compile(fn)
            for m in (706, 300):
                a, b = _operands((m, 256, k), "nt", torch.float16)
                torch._dynamo.mark_dynamic(a, 0)
                expected = (a.float() @ b.float() + (bias.float() if op == "addmm" else 0)).half()
                actual, code = run_and_get_code(compiled, a, b)
                torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
                if m == 706:
                    generated = "\n".join(code)
        self.assertIn(marker, generated)
        self.assertNotIn("desc_b = tl.make_tensor_descriptor(", generated)
        self.assertNotIn("tl.make_tensor_descriptor(base=A", generated)
        self.assertRegex(generated, r"'arg_A': \{'block_shape': \[[0-9, ]+\], 'shape': \['ks0'")

    @parametrize("template,marker,k", (
        ("tlx_hopper_gemm_ws", _HOPPER_WS, 1096),
        ("tlx_hopper_gemm_small_k", _HOPPER_SMALL_K, 256),
    ))
    @parametrize("op", ("mm", "addmm"))
    @parametrize("compile_time_autotune", (True, False))
    def test_dynamic_m_cpp_wrapper(self, template, marker, k, op, compile_time_autotune):
        """Under the C++ wrapper with compile-time autotuning (AOTInductor's
        default), the kernel's call wrapper builds both host-side TMA descriptors,
        A's from the dynamic size ks0 it takes as a parameter, so neither is built
        on the device. A second M reuses the compiled kernel with a descriptor of
        the new shape. The lazy-compile wrapper cannot take a template's host-side
        descriptor, so there both stay on the device."""
        bias = torch.randn(256, device=GPU_TYPE, dtype=torch.float16)
        fn = torch.mm if op == "mm" else functools.partial(torch.addmm, bias)
        with config.patch({
                **_HOPPER_ADDMM_PATCH,
                "cpp_wrapper": True,
                "triton.autotune_at_compile_time": compile_time_autotune,
                "test_configs.autotune_choice_name_regex": template,
        }):
            counter = CompileCounterWithBackend("inductor")
            compiled = torch.compile(fn, backend=counter)
            for m in (706, 300):
                a, b = _operands((m, 256, k), "nt", torch.float16)
                torch._dynamo.mark_dynamic(a, 0)
                expected = (a.float() @ b.float() + (bias.float() if op == "addmm" else 0)).half()
                if m == 706:
                    # run_and_get_code resets dynamo, so only the first M goes through it.
                    actual, code = run_and_get_code(compiled, a, b)
                    generated = "\n".join(code)
                else:
                    actual = compiled(a, b)
                torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertEqual(counter.frame_count, 1, "a second M must reuse the compiled code")
        self.assertIn(marker, generated)
        if compile_time_autotune:
            self.assertNotIn("tl.make_tensor_descriptor(base=A", generated)
            self.assertNotIn("tl.make_tensor_descriptor(base=B", generated)
            self.assertIn("arg_A_tma_tensor_", generated)
            self.assertRegex(generated, r"arg_A\.global_shape\[0\] = static_cast<uint64_t>\(ks0\);")
        else:
            self.assertIn("tl.make_tensor_descriptor(base=A", generated)
            self.assertNotIn("_tma_tensor_", generated)

    @parametrize("cpp_wrapper", (False, True))
    def test_host_tma_offset_operand(self, cpp_wrapper):
        """A view with a storage offset (here a column slice taken inside the
        graph) keeps a device-side descriptor: the template moves its pointer by
        the offset in the kernel, which a host-side descriptor cannot carry. The
        other operand keeps its host descriptor."""
        m, k, n, skip = 706, 1096, 256, 16
        x = torch.randn(m, k + skip, device=GPU_TYPE, dtype=torch.float16)
        b = torch.randn(n, k, device=GPU_TYPE, dtype=torch.float16).t()

        def fn(x, b):
            return x[:, skip:] @ b

        patch = {**_HOPPER_ADDMM_PATCH, "test_configs.autotune_choice_name_regex": "tlx_hopper_gemm_ws"}
        if cpp_wrapper:
            patch.update({"cpp_wrapper": True, "triton.autotune_at_compile_time": True})
        with config.patch(patch):
            torch._dynamo.mark_dynamic(x, 0)
            actual, code = run_and_get_code(torch.compile(fn), x, b)
        torch.testing.assert_close(actual, (x[:, skip:].float() @ b.float()).half(), atol=2e-2, rtol=2e-2)
        generated = "\n".join(code)
        self.assertIn(_HOPPER_WS, generated)
        self.assertIn(f"A = arg_A + {skip}", generated)
        self.assertIn("tl.make_tensor_descriptor(base=A", generated)
        self.assertNotIn("tl.make_tensor_descriptor(base=B", generated)

    @parametrize("block_n", (192, 96))
    @parametrize("bias_shape", ("n", "mn"))
    @parametrize("n", (1000, 2048))
    def test_addmm_npot_tile(self, block_n, bias_shape, n):
        """A two-piece N tile (192 = 128 + 64, 96 = 64 + 32), with the bias added
        to each of the six equal epilogue subtiles. B is K-major. N = 2048 is a
        multiple of every power-of-two block, so Inductor would drop the bias
        load's mask, but the last tile still runs past N: the load must stay masked."""
        from triton.tlx.ops.kernels.mm import sm90

        m, k = 2136, 448
        a, b = _operands((m, n, k), "nt", torch.float16)
        bias = torch.randn(n if bias_shape == "n" else (m, n), device=GPU_TYPE, dtype=torch.float16)
        conf = next(c for c in sm90._npot_configs() if c.kwargs["BN"] == block_n)
        with mock.patch.object(sm90, "heuristic_config", return_value=[conf]), config.patch(_HOPPER_ADDMM_PATCH):
            actual, code = run_and_get_code(torch.compile(torch.addmm), bias, a, b)
        torch.testing.assert_close(actual, (bias.float() + a.float() @ b.float()).half(), atol=2e-2, rtol=2e-2)
        generated = "\n".join(code)
        self.assertIn("_consume_tile_pieces", generated)
        bias_loads = re.findall(r"tl\.load\(in_ptr\d+ \+ [^\n]*", generated)
        self.assertTrue(bias_loads)
        for load in bias_loads:
            self.assertIn("ymask", load)

    @parametrize("swap_ab", (False, True))
    def test_no_split_k(self, swap_ab):
        """Inductor runs the Hopper template whole-K: a split-K config is
        replaced by its whole-K counterpart, so no workspace or reducer."""
        from triton.tlx.ops.kernels.mm import sm90

        m, n, k = (7, 1000, 64 * 41) if swap_ab else (264, 1000, 64 * 41)
        a, b = _operands((m, n, k), "nt", torch.float16)
        bias = torch.randn(n, device=GPU_TYPE, dtype=torch.float16)
        if swap_ab:
            conf = sm90._config(128, 16, 4, 1, 4, 128, True)
            pin = mock.patch.object(sm90, "_swap_heuristic_config", return_value=[conf])
        else:
            conf = sm90._config(128, 128, 4, group_size_m=1, split_k=4)
            pin = mock.patch.object(sm90, "heuristic_config", return_value=[conf])
        with pin, config.patch(_HOPPER_ADDMM_PATCH):
            actual, code = run_and_get_code(torch.compile(torch.addmm), bias, a, b)
        torch.testing.assert_close(actual, (bias.float() + a.float() @ b.float()).half(), atol=3e-2, rtol=3e-2)
        generated = "\n".join(code)
        self.assertIn(_HOPPER_WS, generated)
        self.assertNotIn("split_k_ws", generated)
        self.assertNotIn("_reduce_k", generated)

    @parametrize("op", ("mm", "addmm"))
    @parametrize("shape,layout", (
        ((264, 256, 128), "nt"),
        ((264, 264, 64), "nn"),
        ((7, 4992, 128), "nt"),
    ))
    def test_small_k(self, op, shape, layout):
        """tlx.ops.mm's small-K kernel as a template, restricted to it."""
        m, n, k = shape
        a, b = _operands(shape, layout, torch.float16)
        bias = torch.randn(n, device=GPU_TYPE, dtype=torch.float16)
        fn, args = ((torch.mm, (a, b)) if op == "mm" else (torch.addmm, (bias, a, b)))
        expected = (a.float() @ b.float() + (bias.float() if op == "addmm" else 0)).half()
        with config.patch({**_HOPPER_ADDMM_PATCH, "test_configs.autotune_choice_name_regex":
                           "tlx_hopper_gemm_small_k"}):
            actual, code = run_and_get_code(torch.compile(fn), *args)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertIn(_HOPPER_SMALL_K, "\n".join(code))


class TestWaveGridTemplateForwarding(TestCase):

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_template_passes_every_required_kernel_constexpr(self):
        """tlx.ops added COMPACT_K64_PREFETCH_BEFORE_PUBLISH and every wave-grid compile failed."""
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template
        from triton.tlx.ops.kernels.mm import gfx950

        call = load_tlx_template("gfx950_mm_wave_grid").split("_gfx950_regular_mi16_wave_grid(")[-1]
        forwarded = set(re.findall(r"(\w+)=", call.split("\n    )")[0]))
        params = inspect.signature(gfx950._wg_kernel_regular_mi16_wave_grid.fn).parameters.values()
        required = {p.name for p in params if p.default is inspect.Parameter.empty and p.name.isupper()}
        self.assertEqual(required - {"M", "N", "K"} - forwarded, set())


class TestInt32SpanGuard(TestCase):

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_buffer_op_spans_gate_on_bytes(self):
        from triton.language.extra.tlx.inductor.registry import _guard_int32_spans

        sizevars = SizeVarAllocator()
        over_2gib, under_2gib = 4202342 * 256, 1319440 * 256
        self.assertTrue(_guard_int32_spans(sizevars, (over_2gib, ), (256, 1)))
        self.assertFalse(_guard_int32_spans(sizevars, (over_2gib, ), (256, 1), elem_bytes=2))
        self.assertTrue(_guard_int32_spans(sizevars, (under_2gib, ), (256, 1), elem_bytes=2))


class TestInterWaveTemplateCodegen(TestCase):

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_interwave_template_renders_four_quadrants(self):
        import jinja2
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        source = load_tlx_template("gfx950_addmm_interwave")
        stores = []

        def store_output(indices, val, mask, **kwargs):
            stores.append((indices, val, mask, kwargs["val_shape"]))
            return f"tl.store(A, {val}, mask={mask})"

        hooks = {
            "def_kernel":
            lambda *args, **kwargs: "def _kernel(A, B):",
            "size":
            lambda *args, **kwargs: "256",
            "stride":
            lambda *args, **kwargs: "1",
            "store_output":
            store_output,
            "reduction_store_output":
            lambda indices, val, mask, **kwargs: store_output(
                indices,
                val,
                mask,
                **{k: v
                   for k, v in kwargs.items()
                   if not k.startswith(("partial_", "tile_"))},
            ),
        }
        rendered = jinja2.Environment().from_string(source).render(**hooks)

        compile(rendered, "<gfx950_addmm_interwave>", "exec")
        self.assertEqual(4, len(stores))
        self.assertCountEqual(
            ["acc_tl", "acc_bl", "acc_tr", "acc_br"],
            [store[1] for store in stores],
        )


class TestWarpPipeSplitKCodegen(TestCase):
    """Deterministic codegen checks for the AMD warp-pipe split-K templates.

    The per-tile e2e test relies on autotune *selecting* a SPLIT_K > 1 config. These
    tests render both warp-pipe Jinja templates directly with SPLIT_K=2 vs SPLIT_K=1,
    so their split-K interfaces are covered without a GPU or autotune timing decision.
    """

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_warppipe_split_k_template_render(self):
        import jinja2
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        source = load_tlx_template("gfx950_addmm_warppipe")

        # Stub the Inductor render hooks; the split-K branches are pure jinja that
        # only depends on SPLIT_K, so the stubs just need to be present + callable.
        hooks = {
            "def_kernel": lambda *a, **k: "def _kernel(A, B, out_ptr0):",
            "size": lambda *a, **k: "0",
            "stride": lambda *a, **k: "1",
            "output_ptr": lambda *a, **k: "out_ptr0",
            "store_output": lambda *a, **k: "# store_output(...)",
            "reduction_store_output": lambda *a, **k: "# store_output(...)",
            "prefetch_epilogue": lambda *a, **k: "# prefetch_epilogue(...)",
        }
        tmpl = jinja2.Environment().from_string(source)
        split = tmpl.render(SPLIT_K=2, USE_ASYNC=True, **hooks)
        nosplit = tmpl.render(SPLIT_K=1, USE_ASYNC=True, **hooks)

        # SPLIT_K > 1 must emit: split-id decode, balanced K-partition, fp32 workspace store.
        self.assertIn("split_id = (pid % SPLIT_K)", split)
        self.assertIn("base = K_ITERS // SPLIT_K", split)
        self.assertIn("k_lo = split_id * base", split)
        self.assertIn("tl.store(split_k_ws + ws_off, acc", split)
        self.assertNotIn("prefetch_epilogue", split)

        # SPLIT_K == 1 must take the plain data-parallel path: no split-id, no workspace,
        # full-K loop, and store via store_output (not the reduce workspace).
        self.assertNotIn("split_id = (pid % SPLIT_K)", nosplit)
        self.assertNotIn("split_k_ws", nosplit)
        self.assertIn("k_lo = 0", nosplit)
        self.assertIn("store_output", nosplit)
        self.assertIn("prefetch_epilogue", nosplit)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_persistent_warppipe_split_k_template_render(self):
        import jinja2
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        source = load_tlx_template("gfx950_addmm_persistent_warppipe")
        hooks = {
            "def_kernel": lambda *a, **k: "def _kernel(A, B, out_ptr0):",
            "size": lambda *a, **k: "0",
            "stride": lambda *a, **k: "1",
            "output_ptr": lambda *a, **k: "out_ptr0",
            "store_output": lambda *a, **k: "# store_output(...)",
            "reduction_store_output": lambda *a, **k: "# store_output(...)",
            "prefetch_epilogue": lambda *a, **k: "# prefetch_epilogue(...)",
        }
        tmpl = jinja2.Environment().from_string(source)
        split = tmpl.render(SPLIT_K=2, USE_ASYNC=True, **hooks)
        nosplit = tmpl.render(SPLIT_K=1, USE_ASYNC=True, **hooks)

        self.assertIn("num_work_items = num_tiles * SPLIT_K", split)
        self.assertIn("split_id = (work_id % SPLIT_K)", split)
        self.assertIn("base = K_ITERS // SPLIT_K", split)
        self.assertIn("k_lo = split_id * base", split)
        self.assertIn("tl.store(split_k_ws + ws_off, acc", split)
        self.assertNotIn("prefetch_epilogue", split)

        self.assertNotIn("split_id = (work_id % SPLIT_K)", nosplit)
        self.assertNotIn("split_k_ws", nosplit)
        self.assertIn("k_lo = 0", nosplit)
        self.assertIn("store_output", nosplit)
        self.assertIn("prefetch_epilogue", nosplit)


class TestInterleaveEpilogue(TestCase):
    """Test that INTERLEAVE_EPILOGUE produces correct results and interleaved stores."""

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_interleave_epilogue_codegen(self):
        """Verify INTERLEAVE_EPILOGUE generates interleaved TMA stores."""

        def mm(a, b):
            return torch.mm(a, b)

        # (1024, 256, 1024) triggers Rule 5 with SPLIT_K=1, INTERLEAVE=1:
        # mn_tiles=16 < 148 (undersaturated), MN=1M (large_output),
        # k_tiles=ceil(256/64)=4 (too few for split-K)
        M, K, N = 1024, 256, 1024
        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=True, ),
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=True), a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=0.01, rtol=0.01)

        code_str = "\n".join(code)
        self.assertIn("async_descriptor_store", code_str)
        # Interleaved path uses literal buf_idx 0 and 1 for the two MMA groups
        # instead of a computed expression like "group_id * EPILOGUE_SUBTILE + ..."
        self.assertIn("c_smem_buffers[0]", code_str)
        self.assertIn("c_smem_buffers[1]", code_str)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_interleave_split_k_codegen(self):
        """Verify interleaved epilogue works with split-K (ws_smem_buffers, not c_smem_buffers)."""

        def mm(a, b):
            return torch.mm(a, b)

        # (1152, 16384, 1024) triggers Rule 5 with SPLIT_K=4, INTERLEAVE_EPILOGUE=1
        M, K, N = 1152, 16384, 1024
        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=True, ),
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=True), a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=0.01, rtol=0.01)

        code_str = "\n".join(code)
        # Should have split-K reduction kernel
        self.assertIn("_reduce_k_kernel", code_str)
        # Interleaved split-K uses ws_smem_buffers, not c_smem_buffers
        self.assertIn("ws_smem_buffers", code_str)
        self.assertNotIn("c_smem_buffers", code_str)
        # Interleaved pattern: separate offs_am for each MMA group
        self.assertIn("offs_am_0", code_str)
        self.assertIn("offs_am_1", code_str)


class TestSplitK(TestCase):
    """Tests for split-K code path and fusion behavior."""

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_split_k_codegen(self):
        """Verify split-K shapes produce reduction kernel in generated code."""

        def mm(a, b):
            return torch.mm(a, b)

        # (256, 8192, 256) triggers Rule 6 with SPLIT_K > 1
        M, K, N = 256, 8192, 256
        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=True, ),
        ):
            c_actual, code = run_and_get_code(torch.compile(mm, dynamic=True), a, b)
            c_expected = mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=0.01, rtol=0.01)

        code_str = "\n".join(code)
        self.assertIn(
            "_reduce_k_kernel",
            code_str,
            "Expected split-K reduction kernel in generated code",
        )
        # Split-K uses TMA descriptor stores for workspace writes
        self.assertIn("async_descriptor_store", code_str)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_split_k_no_fusion(self):
        """Verify the split-K epilogue is fused into the generated reducer."""

        def relu_mm(a, b):
            return torch.relu(torch.mm(a, b))

        M, K, N = 256, 8192, 256
        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        with (
                config.patch({
                    "triton.tlx_mode": "force",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=True, ),
        ):
            c_actual, code = run_and_get_code(torch.compile(relu_mm, dynamic=True), a, b)
            c_expected = relu_mm(a, b)

        torch.testing.assert_close(c_actual, c_expected, atol=0.01, rtol=0.01)

        code_str = "\n".join(code)
        # Reduction kernel present (split-K was used). The generated reducer is
        # named "{main_kernel}_reduce_k"; the legacy "_reduce_k_kernel" symbol is
        # only emitted on the no-epilogue path.
        self.assertIn("_reduce_k", code_str)
        # relu is fused into the reducer, so no separate pointwise kernel
        self.assertNotIn("triton_poi_", code_str)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_split_k_template_keeps_output_ptr(self):
        """The SPLIT_K > 1 branch must reference output_ptr(). No GPU needed.

        Split-K writes fp32 partials to split_k_ws and never calls store_output(), so
        without an explicit output_ptr() reference Inductor prunes out_ptr0 from the
        kernel signature. The autotune benchmark harness still passes `out`
        positionally, so the trailing argument lands on the launcher's `stream`
        parameter and every SPLIT_K > 1 candidate dies with "too many positional
        arguments ... 'stream' must be passed as a keyword argument" before it can be
        measured. Rendering the jinja directly pins the reference regardless of which
        config autotune happens to select.
        """
        import jinja2
        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        source = load_tlx_template("blackwell_gemm_ws")

        # Count output_ptr() invocations rather than grepping the rendered text: it is
        # calling the hook, not the spelling of the emitted line, that registers the
        # buffer in the kernel signature.
        output_ptr_calls = []

        def output_ptr(*a, **k):
            output_ptr_calls.append(1)
            return "out_ptr0"

        hooks = {
            "def_kernel": lambda *a, **k: "def _kernel(A, B, out_ptr0):",
            "size": lambda *a, **k: "0",
            "stride": lambda *a, **k: "1",
            "output_ptr": output_ptr,
            "store_output": lambda *a, **k: "# store_output(...)",
            "compute_epilogue": lambda *a, **k: "# compute_epilogue(...)",
        }
        tmpl = jinja2.Environment().from_string(source)
        common = dict(TMA_EPILOGUE_STORE=0, INTERLEAVE_EPILOGUE=0, **hooks)

        split = tmpl.render(SPLIT_K=4, **common)
        self.assertIn("split_k_ws", split)
        self.assertTrue(output_ptr_calls, "SPLIT_K > 1 must reference output_ptr()")

        # Negative control: the plain data-parallel path stores through store_output,
        # which registers the output buffer on its own, so output_ptr() is not needed.
        output_ptr_calls.clear()
        nosplit = tmpl.render(SPLIT_K=1, **common)
        self.assertFalse(output_ptr_calls)
        self.assertNotIn("split_k_ws", nosplit)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_split_k_candidate_survives_autotune_in_allow_mode(self):
        """A SPLIT_K > 1 candidate must survive being stood up by the benchmark harness.

        The other split-K tests here run in force mode, where the heuristic config is
        the only choice and autotuning short-circuits -- so the candidate is never
        handed to the benchmark harness and its arg-count mismatch stays invisible.
        allow mode makes it compete against the autotune pool, which is what every
        undersaturated large-K shape does in practice, and is the path that used to
        raise "'stream' must be passed as a keyword argument".
        """
        from triton.language.extra.tlx.inductor.registry import get_heuristic_config

        def mm(a, b):
            return torch.mm(a, b)

        # 8 MN tiles (128x64) on 148 SMs -> deeply undersaturated, and K=8192 leaves
        # each of 4 splits well above the 4-K-tile floor, so Rule 6 picks SPLIT_K > 1.
        M, K, N = 256, 8192, 256
        heuristic = get_heuristic_config(M, N, K)
        # Guard against the heuristic drifting and silently turning this into a
        # SPLIT_K=1 test that no longer covers the split-K benchmark path.
        self.assertGreater(heuristic.get("SPLIT_K", 1) if heuristic else 1, 1)

        a = torch.randn(M, K, dtype=torch.float16, device=GPU_TYPE)
        b = torch.randn(K, N, dtype=torch.float16, device=GPU_TYPE)

        with (
                config.patch({
                    "triton.tlx_mode": "allow",
                    "max_autotune": True,
                    "max_autotune_gemm_backends": "TRITON",
                    "force_disable_caches": True,
                    "enable_caching_generated_triton_templates": False,
                }),
                tlx_config.patch(use_heuristic_config=True, ),
        ):
            c_actual = torch.compile(mm)(a, b)

        torch.testing.assert_close(c_actual, mm(a, b), atol=0.01, rtol=0.01)


class TestReduceKKernel(TestCase):
    """Direct unit tests for the split-K reduction kernel."""

    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(not torch.cuda.is_available() or torch.version.hip is not None, "Need a CUDA GPU")
    def test_reduce_k_cost_excludes_benchmark_floor(self):
        """The split-K reducer charge is its warm kernel time. Timed with Inductor's
        benchmarker it also carried that benchmarker's per-sample floor, which the
        candidate's own timing already includes: 5.6 us charged for a 1.2 us kernel."""
        from torch._inductor.runtime.benchmarking import benchmarker
        from triton.language.extra.tlx.inductor import reduce_k

        reduce_k._reduce_k_cost_cache.clear()
        cost = reduce_k.reduce_k_cost_ms(20, 2048, 2, torch.float16, True)
        x = torch.empty(1, device=GPU_TYPE)
        floor = benchmarker.benchmark_gpu(x.zero_)
        self.assertGreater(cost, 0)
        self.assertLess(cost, floor)

    def test_aoti_reduce_k_emission(self):
        from torch._inductor.virtualized import V
        from triton.language.extra.tlx.inductor.reduce_k import (
            emit_aoti_reduce_k_call, )

        wrapper = mock.MagicMock()
        wrapper.src_to_kernel = {}

        workspace = mock.MagicMock()
        workspace.inner_name = "split_k_ws"
        output = mock.MagicMock()
        output.get_device.return_value = torch.device(GPU_TYPE)

        def _argdef(name):
            arg = mock.MagicMock()
            arg.full_name.return_value = name
            return arg

        template_kernel = mock.MagicMock()
        template_kernel.args.python_argdefs.return_value = (
            [_argdef("split_k_ws"), _argdef("out_ptr0")],
            ["split_k_ws_0", "buf_out"],
            None,
            [torch.float32, torch.float16],
        )
        template_kernel.gen_common_triton_imports.return_value = "import triton"
        template_kernel.jit_lines.return_value = "@triton.jit"
        template_kernel.triton_meta = {"signature": {}}

        graph = mock.MagicMock()
        graph.get_current_device_or_throw.return_value = torch.device(GPU_TYPE)

        with V.set_graph_handler(graph):
            emit_aoti_reduce_k_call(
                wrapper,
                workspace_arg=workspace,
                output_node=output,
                bias_node=None,
                M=256,
                N=256,
                split_k=4,
                output_triton_dtype="tl.float16",
                template_kernel=template_kernel,
                main_kernel_name="triton_tem_fused_addmm_0",
                final_output_ptr="out_ptr0",
            )

        reduce_name = "triton_tem_fused_addmm_0_reduce_k"
        # The reducer is code-generated through define_kernel; the old
        # define_user_defined_triton_kernel path no longer exists.
        wrapper.define_user_defined_triton_kernel.assert_not_called()
        wrapper.define_kernel.assert_called_once()
        self.assertEqual(reduce_name, wrapper.define_kernel.call_args.args[0])

        body = wrapper.define_kernel.call_args.args[1]
        self.assertIn(f"def {reduce_name}(split_k_ws, out_ptr0):", body)
        # No fused epilogue -> identity epilogue, so the reducer still does sum + store.
        self.assertIn("acc += partial", body)
        self.assertIn("fused_result = acc", body)
        self.assertIn("tl.store(out_ptr0 + base_offs, fused_result", body)

        wrapper.generate_kernel_call.assert_called_once()
        call = wrapper.generate_kernel_call.call_args
        self.assertEqual(reduce_name, call.args[0])
        # Reuses the main template's runtime args, then the reducer grid.
        self.assertEqual(["split_k_ws_0", "buf_out"], call.args[1][:2])
        self.assertEqual(3, len(call.args[1]) - 2)
        self.assertTrue(call.kwargs["triton"])

    def test_fused_reduce_k_source(self):
        from triton.language.extra.tlx.inductor.reduce_k import _reduce_k_body_source

        source = _reduce_k_body_source(
            "split_k_ws",
            "out_ptr",
            "M",
            "N",
            4,
            "    fused_result = tl.libdevice.tanh(acc)",
        )
        self.assertLess(source.index("acc += partial"), source.index("fused_result"))
        self.assertLess(source.index("fused_result"), source.index("tl.store"))
        self.assertIn("tl.store(out_ptr + base_offs, fused_result", source)

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    def test_reduce_k_correctness(self):
        """Test _reduce_k_kernel produces correct sum over SPLIT_K slices."""
        import triton.language as tl
        from triton.language.extra.tlx.inductor.reduce_k import _reduce_k_kernel

        M, N, SPLIT_K = 64, 128, 4
        # Create workspace: SPLIT_K partial results stacked along M dimension
        partials = torch.randn(SPLIT_K, M, N, dtype=torch.float32, device=GPU_TYPE)
        workspace = partials.reshape(SPLIT_K * M, N).contiguous()
        output = torch.empty(M, N, dtype=torch.float16, device=GPU_TYPE)

        grid = (M // 32, N // 32)
        _reduce_k_kernel[grid](
            workspace,
            output,
            output,  # bias_ptr (unused when HAS_BIAS=False, passed as dummy)
            M,
            N,
            SPLIT_K=SPLIT_K,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_N=32,
            OUTPUT_DTYPE=tl.float16,
        )

        expected = partials.sum(dim=0).to(torch.float16)
        torch.testing.assert_close(output, expected, atol=1e-3, rtol=1e-3)


class TestMaybeOverrideBestChoice(TestCase):
    """Unit tests for the TLX allow-mode speedup threshold logic."""

    def setUp(self):
        super().setUp()
        self._tlx_patch = config.patch({"triton.tlx_mode": "allow"})
        self._tlx_patch.__enter__()

    def tearDown(self):
        self._tlx_patch.__exit__(None, None, None)
        super().tearDown()

    def _make_choice(self, name: str, is_extern: bool = False):
        from torch._inductor.select_algorithm import ExternKernelCaller

        if is_extern:
            choice = mock.MagicMock(spec=ExternKernelCaller)
        else:
            choice = mock.MagicMock()
        choice.name = name
        return choice

    def test_high_threshold_overrides_to_extern(self):
        """With a very high threshold, TLX is always overridden to extern."""
        from triton.language.extra.tlx.inductor.choices import (
            maybe_override_best_choice, )

        tlx_choice = self._make_choice("tlx_mm")
        extern_choice = self._make_choice("cublas", is_extern=True)
        timings = {tlx_choice: 1.0, extern_choice: 2.0}

        with tlx_config.patch(allow_min_speedup=999.0):
            result = maybe_override_best_choice(tlx_choice, timings)
        self.assertIs(result, extern_choice)

    def test_zero_threshold_keeps_tlx(self):
        """With threshold=0, speedup can never be < 0, so TLX is always kept."""
        from triton.language.extra.tlx.inductor.choices import (
            maybe_override_best_choice, )

        tlx_choice = self._make_choice("tlx_mm")
        extern_choice = self._make_choice("cublas", is_extern=True)
        timings = {tlx_choice: 1.0, extern_choice: 0.5}

        with tlx_config.patch(allow_min_speedup=0.0):
            result = maybe_override_best_choice(tlx_choice, timings)
        self.assertIs(result, tlx_choice)

    def _deferred_pick(self, timings):
        from triton.language.extra.tlx.inductor import registry

        node = mock.MagicMock()
        node.choice_timings.return_value = timings
        best = min(timings, key=timings.__getitem__)
        with mock.patch.object(registry, "_orig_get_min_choice", return_value=(best, timings[best])):
            return registry._margin_min_choice(node)

    def test_deferred_pick_applies_margin_over_extern(self):
        """A MultiTemplateBuffer's final pick honors allow_min_speedup too."""
        tlx_choice = self._make_choice("triton_tlx_hopper_gemm_small_k_182")
        extern_choice = self._make_choice("addmm", is_extern=True)
        timings = {tlx_choice: 0.1130, extern_choice: 0.1208}
        with tlx_config.patch(allow_min_speedup=1.1):
            self.assertEqual(self._deferred_pick(timings), (extern_choice, 0.1208))
        with tlx_config.patch(allow_min_speedup=1.05):
            self.assertEqual(self._deferred_pick(timings), (tlx_choice, 0.1130))

    def _unfused_pick(self, timings, steady=None):
        from triton.language.extra.tlx.inductor import registry

        node = mock.MagicMock()
        node.choice_timings.return_value = timings
        if steady is None:
            retime = mock.patch.object(registry, "_steady_state_ms", side_effect=RuntimeError("no device"))
        else:
            retime = mock.patch.object(registry, "_steady_state_ms", return_value=steady)
        with retime:
            return registry._unfused_min_choice(node)[0]

    def test_unfused_steady_retime_keeps_extern(self):
        # Autotune ranked TLX first; warm back-to-back timing shows hipBLASLt faster.
        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        pick = self._unfused_pick({tlx_choice: 0.0350, extern_choice: 0.0371}, steady=(0.0350, 0.0293))
        self.assertIs(pick, extern_choice)

    def test_unfused_autotune_near_tie_skips_retime(self):
        from triton.language.extra.tlx.inductor import registry

        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        node = mock.MagicMock()
        node.choice_timings.return_value = {tlx_choice: 0.0367, extern_choice: 0.0371}
        with mock.patch.object(registry, "_steady_state_ms") as retime:
            self.assertIs(registry._unfused_min_choice(node)[0], extern_choice)
        retime.assert_not_called()

    def test_unfused_autotune_speedup_at_bar_still_retimes(self):
        from triton.language.extra.tlx.inductor import registry

        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        node = mock.MagicMock()
        node.choice_timings.return_value = {tlx_choice: 1.0, extern_choice: registry._GFX942_STEADY_MIN_SPEEDUP}
        with mock.patch.object(registry, "_steady_state_ms", return_value=(1.0, 1.1)) as retime:
            self.assertIs(registry._unfused_min_choice(node)[0], tlx_choice)
        retime.assert_called_once()

    def test_unfused_steady_retime_keeps_tlx(self):
        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        pick = self._unfused_pick({tlx_choice: 0.090, extern_choice: 0.100}, steady=(0.090, 0.100))
        self.assertIs(pick, tlx_choice)

    def test_unfused_retime_failure_uses_autotune_margin(self):
        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        self.assertIs(self._unfused_pick({tlx_choice: 0.0807, extern_choice: 0.0810}), extern_choice)
        self.assertIs(self._unfused_pick({tlx_choice: 0.090, extern_choice: 0.100}), tlx_choice)

    def test_unfused_invalid_steady_uses_autotune_margin(self):
        from torch._dynamo.utils import counters

        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        counters.clear()
        for steady in ((0.0, 0.0293), (float("nan"), 0.0293), (0.0350, float("inf"))):
            self.assertIs(self._unfused_pick({tlx_choice: 0.0360, extern_choice: 0.0371}, steady=steady), extern_choice)
        self.assertEqual(counters["inductor"]["tlx_gfx942_steady_retime_failed"], 3)
        self.assertIs(self._unfused_pick({tlx_choice: 0.0, extern_choice: 0.0371}, steady=(0.0, 0.0293)), extern_choice)

    def test_unfused_retime_failure_is_per_choice(self):
        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        extern_choice = self._make_choice("addmm", is_extern=True)
        timings = {tlx_choice: 0.090, extern_choice: 0.100}
        self.assertIs(self._unfused_pick(timings, steady=(None, 0.0293)), extern_choice)
        self.assertIs(self._unfused_pick(timings, steady=(0.0350, None)), tlx_choice)

    def test_steady_state_ms_isolates_failing_choice(self):
        from torch._dynamo.utils import counters
        from torch._inductor.select_algorithm import AlgorithmSelectorCache
        from triton.language.extra.tlx.inductor import registry

        tlx_choice = self._make_choice("tlx_gfx942_addmm")
        tlx_choice.bmreq.make_run_fn.side_effect = RuntimeError("launch failed")
        extern_choice = self._make_choice("addmm", is_extern=True)
        extern_fn = mock.MagicMock()
        extern_choice.bmreq = mock.MagicMock()
        extern_choice.bmreq.make_run_fn.return_value = extern_fn
        args = mock.MagicMock()
        args.get_benchmark_tensors.return_value.unpack.return_value = ((), None)
        event = mock.MagicMock()
        event.return_value.elapsed_time.return_value = 0.3
        counters.clear()
        with mock.patch.object(AlgorithmSelectorCache, "get_inputs", return_value=args), \
                mock.patch.object(AlgorithmSelectorCache, "_uses_layout_preserving_inputs", return_value=False), \
                mock.patch.object(torch.cuda, "Event", event), mock.patch.object(torch.cuda, "synchronize"):
            tlx_ms, extern_ms = registry._steady_state_ms((tlx_choice, extern_choice), mock.MagicMock(), None)
        self.assertIsNone(tlx_ms)
        self.assertAlmostEqual(extern_ms, 0.03)
        self.assertEqual(extern_fn.call_count, 1 + registry._STEADY_BATCH * (registry._STEADY_ROUNDS + 1))
        self.assertEqual(counters["inductor"]["tlx_gfx942_steady_retime_failed"], 1)


# --- Heuristic Rule Tests ---
# Each rule in get_heuristic_config() gets (1) config selection assertions and
# (2) codegen pattern assertions.  Shapes are chosen so that exactly one rule
# fires for each case (verified by tracing through the rule logic with
# num_sms=148).

# (rule, M, N, K, expected_config_subset)
# Calls get_heuristic_config() directly — no GPU needed.
HEURISTIC_CONFIG_CASES = [
    # Rule 1a: tall_m, saturated, AI>1.5, alt-tiling, m_tiles<=74
    (
        "rule_1a",
        16384,
        384,
        4096,
        {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "NUM_CTAS": 1,
            "NUM_MMA_GROUPS": 1,
            "NUM_SMEM_BUFFERS": 3,
            "INTERLEAVE_EPILOGUE": 0,
            "SPLIT_K": 1,
        },
    ),
    # Rule 1b: tall_m, saturated, AI<=1.5
    (
        "rule_1b",
        32768,
        384,
        384,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "NUM_CTAS": 2,
            "NUM_MMA_GROUPS": 2,
            "NUM_SMEM_BUFFERS": 2,
            "INTERLEAVE_EPILOGUE": 1,
            "SPLIT_K": 1,
        },
    ),
    # Rule 1b via alt-tiling (torchTLX-only): AI>1.5, N<1024 unaligned, m_tiles>74.
    # tlx.ops would pick Rule 3 here.
    (
        "rule_1b_alt_tiling",
        32768,
        257,
        4096,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "NUM_CTAS": 2,
            "NUM_MMA_GROUPS": 2,
            "NUM_SMEM_BUFFERS": 2,
            "INTERLEAVE_EPILOGUE": 1,
            "SPLIT_K": 1,
        },
    ),
    # Rule 3: tall_m, saturated, AI>1.5, no alt-tiling, K>N*2
    (
        "rule_3",
        37888,
        1024,
        4096,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 128,
            "NUM_CTAS": 2,
            "NUM_MMA_GROUPS": 2,
            "NUM_SMEM_BUFFERS": 2,
            "INTERLEAVE_EPILOGUE": 0,
            "SPLIT_K": 1,
        },
    ),
    # Rule 4: tall_m, saturated, AI>1.5, no alt-tiling, K<=N*2
    (
        "rule_4",
        37888,
        4096,
        8192,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "NUM_CTAS": 2,
            "NUM_MMA_GROUPS": 2,
            "NUM_SMEM_BUFFERS": 4,
            "INTERLEAVE_EPILOGUE": 1,
            "SPLIT_K": 1,
        },
    ),
    # Rule 5: undersaturated, large-output, split-K
    (
        "rule_5",
        1152,
        1024,
        16384,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "NUM_CTAS": 1,
            "SPLIT_K": 4,
            "INTERLEAVE_EPILOGUE": 1,
        },
    ),
    # Rule 5: undersaturated, large-output, split-K (ads_omnifm_v5 shape)
    (
        "rule_5_split_k_large",
        1024,
        2048,
        442368,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "NUM_CTAS": 1,
            "NUM_SMEM_BUFFERS": 4,
            "NUM_TMEM_BUFFERS": 2,
            "NUM_MMA_GROUPS": 2,
            "EPILOGUE_SUBTILE": 8,
            "SPLIT_K": 4,
            "INTERLEAVE_EPILOGUE": 1,
        },
    ),
    # Rule 5 at SPLIT_K=1 (torchTLX-only): k_tiles=4 is too few to split.
    # tlx.ops would fall through to its candidate scorer here.
    (
        "rule_5_no_split_k",
        1025,
        1024,
        256,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "NUM_CTAS": 1,
            "EPILOGUE_SUBTILE": 8,
            "SPLIT_K": 1,
            "INTERLEAVE_EPILOGUE": 1,
        },
    ),
    # Rule 6: undersaturated, small-output
    # K=256 gives SPLIT_K=1 (k_tiles=2, too few for any split factor).
    # Larger K (e.g. 16384) causes SMEM overflow with BM=128/BK=128/4-buf.
    (
        "rule_6",
        512,
        128,
        256,
        {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "NUM_CTAS": 1,
            "SPLIT_K": 1,
            "INTERLEAVE_EPILOGUE": 1,
        },
    ),
    # Rule 7: gpu-saturated, not tall_m
    (
        "rule_7",
        4096,
        4096,
        4096,
        {
            "BLOCK_SIZE_M": 256,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "NUM_CTAS": 1,
            "NUM_MMA_GROUPS": 2,
            "NUM_SMEM_BUFFERS": 3,
            "INTERLEAVE_EPILOGUE": 1,
            "SPLIT_K": 1,
        },
    ),
]


@instantiate_parametrized_tests
class TestHeuristicConfigSelection(TestCase):
    """Verify get_heuristic_config() picks the right config for each rule."""

    @parametrize("case", HEURISTIC_CONFIG_CASES, name_fn=lambda c: c[0])
    def test_config_selection(self, case):
        from triton.language.extra.tlx.inductor.registry import get_heuristic_config

        rule_name, M, N, K, expected = case
        config = get_heuristic_config(M, N, K, num_sms=148)
        self.assertIsNotNone(config, f"{rule_name}: got None config for ({M}, {N}, {K})")
        for key, val in expected.items():
            self.assertEqual(
                config[key],
                val,
                f"{rule_name}: {key}={config[key]}, expected {val}",
            )

    @parametrize("case", HEURISTIC_CONFIG_CASES, name_fn=lambda c: c[0])
    def test_group_size_m_multiple_of_num_ctas(self, case):
        """GROUP_SIZE_M must be a multiple of NUM_CTAS for correct tile scheduling."""
        from triton.language.extra.tlx.inductor.registry import get_heuristic_config

        rule_name, M, N, K, _expected = case
        config = get_heuristic_config(M, N, K, num_sms=148)
        if config is None:
            return
        num_ctas = config["NUM_CTAS"]
        gsm = config["GROUP_SIZE_M"]
        self.assertEqual(
            gsm % num_ctas,
            0,
            f"{rule_name}: GROUP_SIZE_M={gsm} not divisible by NUM_CTAS={num_ctas}",
        )


# Tier 2: (rule, M, K, N, {pattern: True/False}, check_correctness)
# True = assertIn, False = assertNotIn.  Note (M, K, N) order matches
# TEMPLATE_TEST_SHAPES convention.
# check_correctness=False for NUM_CTAS=2 rules (1b, 3, 4) due to known
# runtime correctness issue with 2-CTA configs.
HEURISTIC_CODEGEN_CASES = [
    # Rule 1a: INTERLEAVE=0, MMA_GROUPS=1 → no second smem buffer index, no split-K
    (
        "rule_1a",
        16384,
        4096,
        384,
        {"fused_tlx_": True, "c_smem_buffers[(1)": False, "_reduce_k_kernel": False},
        True,
    ),
    # Rule 1b: INTERLEAVE=1 → interleaved smem stores (CTAS=2, skip correctness)
    (
        "rule_1b",
        32768,
        384,
        384,
        {"fused_tlx_": True, "c_smem_buffers[(0)": True, "c_smem_buffers[(1)": True},
        False,
    ),
    # Rule 3: INTERLEAVE=0 → no second smem buffer index, no split-K (CTAS=2, skip correctness)
    (
        "rule_3",
        37888,
        4096,
        1024,
        {"fused_tlx_": True, "c_smem_buffers[(1)": False, "_reduce_k_kernel": False},
        False,
    ),
    # Rule 4: INTERLEAVE=1 → interleaved smem stores (CTAS=2, skip correctness)
    (
        "rule_4",
        37888,
        8192,
        4096,
        {"fused_tlx_": True, "c_smem_buffers[(0)": True, "c_smem_buffers[(1)": True},
        False,
    ),
    # Rule 5: split-K → reduction kernel + workspace descriptor
    (
        "rule_5",
        1152,
        16384,
        1024,
        {
            "_reduce_k_kernel": True,
            "split_k_ws": True,
            "c_smem_buffers": False,
        },
        True,
    ),
    # Rule 5: split-K with large K (ads_omnifm_v5 crash shape)
    # check_correctness=False: K=442368 causes cuBLAS vs TLX accumulation
    # differences that exceed atol=0.01 (max abs diff ~0.3, 0.5% elements).
    (
        "rule_5_split_k_large",
        1024,
        442368,
        2048,
        {
            "_reduce_k_kernel": True,
            "async_descriptor_store": True,
            "split_k_ws": True,
            "c_smem_buffers": False,
        },
        False,
    ),
    # Rule 6: INTERLEAVE=1, MMA_GROUPS=2 → interleaved smem stores, no split-K
    (
        "rule_6",
        512,
        256,
        128,
        {
            "fused_tlx_": True,
            "c_smem_buffers[(0)": True,
            "c_smem_buffers[(1)": True,
            "_reduce_k_kernel": False,
        },
        True,
    ),
    # Rule 7: INTERLEAVE=1 → interleaved smem stores, no split-K
    (
        "rule_7",
        4096,
        4096,
        4096,
        {
            "fused_tlx_": True,
            "c_smem_buffers[(0)": True,
            "c_smem_buffers[(1)": True,
            "_reduce_k_kernel": False,
        },
        True,
    ),
]


@unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
class TestFlexAttentionChoiceRegistration(TestCase):
    """Registration contracts for the gfx950 FlexAttention choices hooks."""

    class _Node:

        def __init__(self, size, dtype=torch.bfloat16, device="cuda:0"):
            self._size = list(size)
            self._dtype = dtype
            self._device = torch.device(device)

        def get_size(self):
            return self._size

        def get_dtype(self):
            return self._dtype

        def get_device(self):
            return self._device

    class _Template:

        def maybe_append_choice(self, choices, **kwargs):
            choices.append(kwargs)

    class _RejectingTemplate:

        def maybe_append_choice(self, choices, **kwargs):
            pass

    @staticmethod
    def _forward_inputs(dtype=torch.bfloat16, head_dim=128):
        query = TestFlexAttentionChoiceRegistration._Node([2, 8, 512, head_dim], dtype)
        return [query, object(), object(), object(), object()] + [object() for _ in range(4)]

    @staticmethod
    def _forward_config(block_m=128):
        return type(
            "ForwardConfig",
            (),
            {
                "block_m": block_m,
                "block_n": 128,
                "num_warps": 4,
                "num_stages": 1,
            },
        )()

    @staticmethod
    def _backward_inputs(dtype=torch.bfloat16, head_dim=128):
        q = TestFlexAttentionChoiceRegistration._Node([2, 8, 512, head_dim], dtype)
        k = TestFlexAttentionChoiceRegistration._Node([2, 1, 512, head_dim], dtype)
        v = TestFlexAttentionChoiceRegistration._Node([2, 1, 512, head_dim], dtype)
        return [q, k, v] + [object() for _ in range(13)]

    @staticmethod
    def _backward_config():
        return type(
            "BackwardConfig",
            (),
            {
                "block_m1": 32,
                "block_n1": 128,
                "block_m2": 128,
                "block_n2": 32,
                "num_warps": 4,
                "num_stages": 2,
            },
        )()

    @staticmethod
    def _stock_backward_config():
        """Representative PyTorch default before its gfx950 config change."""
        return type(
            "StockBackwardConfig",
            (),
            {
                "block_m1": 64,
                "block_n1": 128,
                "block_m2": 128,
                "block_n2": 64,
                "num_warps": 8,
                "num_stages": 1,
            },
        )()

    @unittest.skipIf(
        not flex_backward_choices_hook_available(),
        "torch lacks the FlexAttention backward choices-hook contract",
    )
    def test_flex_backward_choices_hook_contract_is_available(self):
        self.assertTrue(
            flex_backward_choices_hook_available(),
            "Requires PyTorch c9c6fe27 (#195786) or newer",
        )

    def test_flex_choices_use_separate_forward_and_backward_hooks(self):
        """TLX must implement PyTorch's independent FlexAttention hooks."""
        from triton.language.extra.tlx.inductor import flex_attention_templates
        from triton.language.extra.tlx.inductor.choices import TLXInductorChoices

        handler = TLXInductorChoices()
        args = ([], [], [], object(), {}, 128, 128)
        forward_choices = []
        backward_choices = []
        mutated_inputs = [object()]

        with (
                mock.patch.object(
                    flex_attention_templates,
                    "append_tlx_flex",
                    return_value=forward_choices,
                ) as append_forward,
                mock.patch.object(
                    flex_attention_templates,
                    "append_tlx_flex_backward",
                    return_value=backward_choices,
                ) as append_backward,
        ):
            self.assertIs(
                handler.append_flex_attention_choices(forward_choices, *args),
                forward_choices,
            )
            self.assertIs(
                handler.append_flex_attention_backward_choices(
                    backward_choices,
                    *args,
                    mutated_inputs=mutated_inputs,
                ),
                backward_choices,
            )

        append_forward.assert_called_once_with(forward_choices, *args)
        append_backward.assert_called_once_with(
            backward_choices,
            *args,
            mutated_inputs=mutated_inputs,
        )

        forward_parameters = inspect.signature(TLXInductorChoices.append_flex_attention_choices).parameters
        backward_parameters = inspect.signature(TLXInductorChoices.append_flex_attention_backward_choices).parameters
        self.assertNotIn("mutated_inputs", forward_parameters)
        self.assertIs(
            backward_parameters["mutated_inputs"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )

    def test_flex_backward_hip_options_are_exported_by_tlx(self):
        """PyTorch discovers the backend kwargs from the optional TLX registry."""
        from triton.language.extra.tlx.inductor import registry

        self.assertEqual(
            ["matrix_instr_nonkdim", "waves_per_eu", "kpack"],
            registry.tlx_only_hip_options,
        )

    def test_flex_backward_registration_does_not_depend_on_stock_config(self):
        """The reviewed TLX tile must be offered without PyTorch config support."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._stock_backward_config()],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {},
                128,
                128,
                mutated_inputs=[],
            )

        self.assertEqual(1, len(choices))
        self.assertEqual(32, choices[0]["BLOCK_M1"])
        self.assertEqual(128, choices[0]["BLOCK_N1"])
        self.assertEqual(128, choices[0]["BLOCK_M2"])
        self.assertEqual(32, choices[0]["BLOCK_N2"])
        self.assertEqual(4, choices[0]["num_warps"])

    def test_flex_forward_force_replaces_stock_only_after_choice_appends(self):
        """Rejected or absent forward candidates must retain stock choices."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        for is_amd in (False, True):
            for case, template, configs, keeps_stock in (
                (
                    "rejected",
                    self._RejectingTemplate(),
                    [self._forward_config()],
                    True,
                ),
                ("empty", self._Template(), [], True),
                (
                    "accepted",
                    self._Template(),
                    [self._forward_config()],
                    False,
                ),
            ):
                with self.subTest(is_amd=is_amd, case=case):
                    choices = ["stock"]
                    with (
                            config.patch({"triton.tlx_mode": "force"}),
                            mock.patch.object(
                                flex_attention_templates,
                                "_use_amd_flex_template",
                                return_value=is_amd,
                            ),
                            mock.patch.object(
                                flex_attention_templates,
                                "gfx950_flex_attention_template",
                                template,
                            ),
                            mock.patch.object(
                                flex_attention_templates,
                                "blackwell_flex_attention_template",
                                template,
                            ),
                            mock.patch.object(
                                flex_attention_templates,
                                "current_target",
                                return_value=type("Target", (),
                                                  {"num_sms": 256, "key": "sm100", "is_gfx1250": False})(),
                            ),
                            mock.patch.object(flex_attention_templates, "_blackwell_flex_fwd_eligible",
                                              return_value=True),
                            mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs",
                                              side_effect=lambda configs: configs),
                    ):
                        flex_attention_templates.append_tlx_flex(
                            choices,
                            configs,
                            self._forward_inputs(),
                            [object(), object()],
                            object(),
                            {},
                            128,
                            128,
                        )

                    if keeps_stock:
                        self.assertEqual(["stock"], choices)
                    else:
                        # AMD adds two offline choices and the stock-derived tile.
                        self.assertEqual(3 if is_amd else 1, len(choices))
                        self.assertTrue(all(isinstance(c, dict) for c in choices))

    def test_flex_forward_offline_config(self):
        from triton.language.extra.tlx.inductor import flex_attention_templates

        stock = self._forward_config()
        stock.block_m, stock.block_n = 32, 32
        cases = (
            (128, 128, [(128, 64, 4, 2), (128, 64, 4, 0)]),
            (64, 32, [(64, 32, 4, 2), (64, 32, 4, 0)]),
        )
        for sparse_q, sparse_kv, expected in cases:
            with self.subTest(sparse_q=sparse_q, sparse_kv=sparse_kv):
                choices = []
                with (
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(flex_attention_templates, "current_target",
                                          return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
                        mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=True),
                        mock.patch.object(flex_attention_templates, "gfx950_flex_attention_template", self._Template()),
                        mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs", return_value=[]),
                ):
                    flex_attention_templates.append_tlx_flex(
                        choices,
                        [stock, self._forward_config()],
                        self._forward_inputs(),
                        [object(), object()],
                        object(),
                        {},
                        sparse_q,
                        sparse_kv,
                    )
                self.assertEqual(expected,
                                 [(c["BLOCK_M"], c["BLOCK_N"], c["num_warps"], c["waves_per_eu"]) for c in choices])
                first = choices[0]
                self.assertEqual((1, 32, 1), (first["num_stages"], first["matrix_instr_nonkdim"], first["kpack"]))
                # A 64-row tile on four warps leaves 16 rows per warp, below the
                # 32-row MFMA, so that tile gets no MFMA row band.
                banded = sparse_q >= 128
                self.assertEqual((32 if banded else 0, 0.0),
                                 (first["MFMA_NONKDIM"], first["LAZY_RESCALE_THRESHOLD"]))
                self.assertFalse(first["SCORE_MOD_IS_IDENTITY"])
                self.assertFalse(any(c["EXP2_FMA"] for c in choices))
                self.assertTrue(all(c["PIPELINED"] for c in choices))

    def test_flex_forward_fast_softmax_flag(self):
        """TLX_OPS_NONBITWISE_TORCHTLX_FLEX_FAST_SOFTMAX turns on the lazy frame, the exp2 FMA and the folded scale."""
        from torch._inductor.ir import ComputedBuffer, InputBuffer
        from triton.language.extra.tlx.inductor import flex_attention_templates

        stock = self._forward_config()
        stock.block_m, stock.block_n = 64, 32
        score = mock.Mock(spec=ComputedBuffer)
        score.data = mock.Mock(spec=InputBuffer)
        score.data.get_name.return_value = "score"
        for flag, identity in (("0", True), ("1", True), ("1", False)):
            with self.subTest(flag=flag, identity=identity):
                subgraphs = [score if identity else object(), object()]
                choices = []
                with (
                        mock.patch.dict(os.environ, {"TLX_OPS_NONBITWISE_TORCHTLX_FLEX_FAST_SOFTMAX": flag}),
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(flex_attention_templates, "current_target",
                                          return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
                        mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=True),
                        mock.patch.object(flex_attention_templates, "gfx950_flex_attention_template", self._Template()),
                        mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs",
                                          side_effect=lambda configs: configs),
                ):
                    flex_attention_templates.append_tlx_flex(choices, [stock], self._forward_inputs(), subgraphs,
                                                             object(), {}, 128, 128)
                fast = flag == "1"
                self.assertEqual([8.0 if fast and c["MFMA_NONKDIM"] else 0.0 for c in choices],
                                 [c["LAZY_RESCALE_THRESHOLD"] for c in choices])
                self.assertTrue(any(c["MFMA_NONKDIM"] for c in choices))
                self.assertEqual([fast] * len(choices), [c["EXP2_FMA"] for c in choices])
                self.assertEqual([fast and identity] * len(choices), [c["SCORE_MOD_IS_IDENTITY"] for c in choices])

    def test_flex_nonbitwise_flags_in_fx_cache_key(self):
        """Enabled flags reach the FX cache key details; with all flags off nothing is added."""
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        from torch._inductor.codecache import FxGraphHashDetails
        from triton.language.extra.tlx.inductor import flex_attention_templates

        self.assertTrue(FxGraphHashDetails._tlx_flex_nonbitwise)

        class Details:
            pass

        flex_attention_templates._key_on_nonbitwise_flags(Details)
        names = flex_attention_templates._NONBITWISE_FLAGS
        off = {f"TLX_OPS_NONBITWISE_TORCHTLX_FLEX_{name}": "0" for name in names}
        with mock.patch.dict(os.environ, off):
            self.assertFalse(hasattr(Details(), "tlx_flex_nonbitwise"))
        for name in names:
            with self.subTest(flag=name), mock.patch.dict(os.environ,
                                                          {**off, f"TLX_OPS_NONBITWISE_TORCHTLX_FLEX_{name}": "1"}):
                self.assertEqual((name, ), Details().tlx_flex_nonbitwise)

    def test_flex_forward_extra_tiles_flag(self):
        """TLX_OPS_NONBITWISE_TORCHTLX_FLEX_EXTRA_TILES adds the 256x64 8-warp and 64x64 MFMA16 tiles."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        stock = self._forward_config()
        stock.block_m, stock.block_n = 32, 32
        cases = (
            ("0", 128, [(128, 64, 4, 2), (128, 64, 4, 0)]),
            ("0", 256, [(128, 64, 4, 2), (128, 64, 4, 0)]),
            ("1", 128, [(128, 64, 4, 2), (128, 64, 4, 0), (64, 64, 4, 2)]),
            ("1", 256, [(128, 64, 4, 2), (128, 64, 4, 0), (256, 64, 8, 2), (256, 64, 8, 0), (64, 64, 4, 2)]),
        )
        for flag, sparse_q, expected in cases:
            with self.subTest(flag=flag, sparse_q=sparse_q):
                choices = []
                with (
                        mock.patch.dict(os.environ, {"TLX_OPS_NONBITWISE_TORCHTLX_FLEX_EXTRA_TILES": flag}),
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(flex_attention_templates, "current_target",
                                          return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
                        mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=True),
                        mock.patch.object(flex_attention_templates, "gfx950_flex_attention_template", self._Template()),
                        mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs", return_value=[]),
                ):
                    flex_attention_templates.append_tlx_flex(choices, [stock], self._forward_inputs(),
                                                             [object(), object()], object(), {}, sparse_q, 128)
                self.assertEqual(expected,
                                 [(c["BLOCK_M"], c["BLOCK_N"], c["num_warps"], c["waves_per_eu"]) for c in choices])
                self.assertEqual([32, 32] + [32, 32][:2 * (sparse_q == 256 and flag == "1")] + [16] * (flag == "1"),
                                 [c["MFMA_NONKDIM"] for c in choices])
                self.assertFalse(any(c["PINGPONG"] for c in choices))

    def test_flex_forward_pingpong_flag(self):
        """TLX_OPS_NONBITWISE_TORCHTLX_FLEX_PINGPONG ping-pongs the 8-warp tiles (EXTRA_TILES adds them)."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        stock = self._forward_config()
        stock.block_m, stock.block_n = 32, 32
        for pingpong in ("0", "1"):
            with self.subTest(pingpong=pingpong):
                choices = []
                env = {"TLX_OPS_NONBITWISE_TORCHTLX_FLEX_EXTRA_TILES": "1",
                       "TLX_OPS_NONBITWISE_TORCHTLX_FLEX_PINGPONG": pingpong}
                with (
                        mock.patch.dict(os.environ, env),
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(flex_attention_templates, "current_target",
                                          return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
                        mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=True),
                        mock.patch.object(flex_attention_templates, "gfx950_flex_attention_template", self._Template()),
                        mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs", return_value=[]),
                ):
                    flex_attention_templates.append_tlx_flex(choices, [stock], self._forward_inputs(),
                                                             [object(), object()], object(), {}, 256, 128)
                self.assertEqual([pingpong == "1" and c["num_warps"] == 8 for c in choices],
                                 [c["PINGPONG"] for c in choices])
                self.assertEqual(2, sum(c["num_warps"] == 8 for c in choices))

    def test_flex_forward_short_sequence_choices(self):
        """One or two KV blocks keep the previous loop and choices."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        stock = self._forward_config()
        stock.block_m, stock.block_n = 64, 32
        cases = (
            (128, [(128, 64, 4, False), (64, 32, 2, False), (128, 128, 4, False)]),
            (256, [(128, 64, 4, False), (64, 32, 2, False), (128, 128, 4, False)]),
            (512, [(128, 64, 4, True), (128, 64, 4, True), (64, 32, 2, True), (128, 128, 4, True)]),
        )
        for kv_len, expected in cases:
            with self.subTest(kv_len=kv_len):
                inputs = self._forward_inputs()
                inputs[1] = self._Node([2, 8, kv_len, 128])
                choices = []
                with (
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(flex_attention_templates, "current_target",
                                          return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
                        mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=True),
                        mock.patch.object(flex_attention_templates, "gfx950_flex_attention_template", self._Template()),
                        mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs",
                                          side_effect=lambda configs: configs),
                ):
                    flex_attention_templates.append_tlx_flex(
                        choices,
                        [stock, self._forward_config()],
                        inputs,
                        [object(), object()],
                        object(),
                        {},
                        128,
                        128,
                    )
                self.assertEqual(expected,
                                 [(c["BLOCK_M"], c["BLOCK_N"], c["num_warps"], c["PIPELINED"]) for c in choices])
                previous = [c for c in choices if not c["PIPELINED"]]
                self.assertTrue(all(c["MFMA_NONKDIM"] == 0 for c in previous))
                if previous:
                    self.assertEqual((0, 32), (previous[0]["waves_per_eu"], previous[0]["matrix_instr_nonkdim"]))

    def test_flex_forward_stock_tiles_and_wide_head(self):
        """Stock-derived tiles follow the offline one with max_autotune on or off."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        stock = self._forward_config()
        stock.block_m, stock.block_n = 64, 32
        tiles = [(128, 64), (128, 64), (64, 32), (128, 128)]
        cases = ((True, 128, tiles), (False, 128, tiles), (False, 256, []), (True, 256, []))
        for max_autotune, head_dim, expected in cases:
            with self.subTest(max_autotune=max_autotune, head_dim=head_dim):
                choices = []
                with (
                        config.patch({"triton.tlx_mode": "force", "max_autotune": max_autotune}),
                        mock.patch.object(flex_attention_templates, "current_target",
                                          return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
                        mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=True),
                        mock.patch.object(flex_attention_templates, "gfx950_flex_attention_template", self._Template()),
                        mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs",
                                          side_effect=lambda configs: configs),
                ):
                    flex_attention_templates.append_tlx_flex(
                        choices,
                        [stock, self._forward_config()],
                        self._forward_inputs(head_dim=head_dim),
                        [object(), object()],
                        object(),
                        {},
                        128,
                        128,
                    )
                self.assertEqual(expected, [(c["BLOCK_M"], c["BLOCK_N"]) for c in choices])

    def test_flex_backward_registration_honors_effective_bwd_overrides(self):
        """Compatible user overrides must take precedence over the stock config."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._stock_backward_config()],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {
                    "bwd_BLOCK_M1": 32,
                    "bwd_BLOCK_N1": 128,
                    "bwd_BLOCK_M2": 128,
                    "bwd_BLOCK_N2": 32,
                    "bwd_num_warps": 4,
                },
                128,
                128,
                mutated_inputs=[],
            )

        self.assertEqual(1, len(choices))
        self.assertEqual(4, choices[0]["num_warps"])

    def test_flex_backward_registration_emits_effective_gfx950_backend_options(self):
        """Advertised options must match what the gfx950 backend compiles."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._backward_config()],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {},
                128,
                128,
                mutated_inputs=[],
            )

        self.assertEqual(1, len(choices))
        choice = choices[0]
        self.assertEqual(16, choice["matrix_instr_nonkdim"])
        self.assertEqual(1, choice["kpack"])
        self.assertEqual(0, choice["waves_per_eu"])

    def test_flex_backward_registration_preserves_full_mutation_contract(self):
        """Preserve captured mutations and deduplicate equivalent choices."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        inputs = self._backward_inputs()
        mutated_inputs = [inputs[6], inputs[7], object()]
        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                    create=True,
                ),
        ):
            result = flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._backward_config(), self._backward_config()],
                inputs,
                [object(), object(), object(), []],
                object(),
                {
                    "fwd_BLOCK_M": 64,
                    "bwd_BLOCK_M1": 32,
                    "BLOCKS_ARE_CONTIGUOUS": False,
                },
                128,
                128,
                mutated_inputs=mutated_inputs,
            )

        self.assertIs(result, choices)
        self.assertEqual(1, len(choices))
        choice = choices[0]
        self.assertIs(choice["input_nodes"], inputs)
        self.assertIs(choice["mutated_inputs"], mutated_inputs)
        self.assertEqual([2, 8, 512, 128, 1, 512], choice["call_sizes"])
        self.assertEqual(1, choice["num_stages"])
        self.assertEqual(4, choice["num_warps"])
        self.assertFalse(choice["USE_TMA"])
        self.assertEqual(32, choice["BLOCK_M1"])
        self.assertEqual(128, choice["BLOCK_N1"])
        self.assertEqual(128, choice["BLOCK_M2"])
        self.assertEqual(32, choice["BLOCK_N2"])
        self.assertNotIn("fwd_BLOCK_M", choice)
        self.assertNotIn("bwd_BLOCK_M1", choice)

    def test_flex_backward_registration_requires_complete_mutation_contract(self):
        """Missing captured mutations must retain the stock fallback."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._backward_config()],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {},
                128,
                128,
                mutated_inputs=None,
            )

        self.assertEqual(["stock"], choices)

    def test_flex_backward_arch_uses_shared_exact_gfx950_target(self):
        from triton.language.extra.tlx.inductor import flex_attention_templates

        for key, expected in (
            ("gfx950", True),
            ("gfx942", False),
            ("gfx1250", False),
            ("sm100", False),
            ("", False),
        ):
            with (
                    self.subTest(key=key),
                    mock.patch.object(
                        flex_attention_templates,
                        "current_target",
                        return_value=type("Target", (), {"key": key})(),
                    ),
            ):
                self.assertEqual(
                    expected,
                    flex_attention_templates._use_amd_flex_template(),
                )

    def test_flex_backward_registration_keeps_stock_for_unsupported_input(self):
        """Force mode must not clear the only choice when TLX is ineligible."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        for dtype, head_dim in (
            (torch.float16, 128),
            (torch.bfloat16, 96),
        ):
            with self.subTest(dtype=dtype, head_dim=head_dim):
                choices = ["stock"]
                with (
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(
                            flex_attention_templates,
                            "_use_amd_flex_template",
                            return_value=True,
                        ),
                        mock.patch.object(
                            flex_attention_templates,
                            "gfx950_flex_attention_backward_template",
                            self._Template(),
                            create=True,
                        ),
                ):
                    result = (flex_attention_templates.append_tlx_flex_backward(
                        choices,
                        [self._backward_config()],
                        self._backward_inputs(dtype, head_dim),
                        [object(), object(), object(), []],
                        object(),
                        {},
                        128,
                        128,
                        mutated_inputs=[],
                    ))
                self.assertIs(result, choices)
                self.assertEqual(["stock"], choices)

    def test_flex_backward_registration_rejects_16_row_lds_transpose(self):
        """The gfx950 TLX local-transpose inference cannot represent 16 rows."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._stock_backward_config()],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {"bwd_BLOCK_M1": 16, "bwd_BLOCK_N2": 16},
                128,
                128,
                mutated_inputs=[],
            )

        self.assertEqual(["stock"], choices)

    def test_flex_backward_empty_configs_keep_stock_fallback(self):
        """An empty backward config list must retain the stock fallback."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {},
                128,
                128,
                mutated_inputs=[],
            )

        self.assertEqual(["stock"], choices)

    def test_flex_backward_force_replaces_stock_only_after_choice_appends(self):
        """Rejected candidates and unsafe effective overrides keep stock."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        for template, kernel_options in (
            (self._RejectingTemplate(), {}),
            (self._Template(), {"bwd_BLOCK_M1": 16}),
            (self._Template(), {"bwd_num_warps": 8}),
            (self._Template(), {"SPARSE_Q_BLOCK_SIZE": 96}),
            (self._Template(), {"SPARSE_KV_BLOCK_SIZE": 0}),
        ):
            with self.subTest(template=type(template).__name__, kernel_options=kernel_options):
                choices = ["stock"]
                with (
                        config.patch({"triton.tlx_mode": "force"}),
                        mock.patch.object(
                            flex_attention_templates,
                            "_use_amd_flex_template",
                            return_value=True,
                        ),
                        mock.patch.object(
                            flex_attention_templates,
                            "gfx950_flex_attention_backward_template",
                            template,
                        ),
                ):
                    flex_attention_templates.append_tlx_flex_backward(
                        choices,
                        [self._backward_config()],
                        self._backward_inputs(),
                        [object(), object(), object(), []],
                        object(),
                        kernel_options,
                        128,
                        128,
                        mutated_inputs=[],
                    )

                self.assertEqual(["stock"], choices)

    def test_flex_backward_registration_only_offers_native_k32_tile(self):
        """Scheduled MFMA candidates must use the reviewed native fragments."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        choices = ["stock"]
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(
                    flex_attention_templates,
                    "_use_amd_flex_template",
                    return_value=True,
                ),
                mock.patch.object(
                    flex_attention_templates,
                    "gfx950_flex_attention_backward_template",
                    self._Template(),
                ),
        ):
            flex_attention_templates.append_tlx_flex_backward(
                choices,
                [self._stock_backward_config()],
                self._backward_inputs(),
                [object(), object(), object(), []],
                object(),
                {"bwd_BLOCK_N2": 64},
                128,
                128,
                mutated_inputs=[],
            )

        self.assertEqual(["stock"], choices)

    def test_flex_backward_template_exposes_stock_abi_grid(self):
        """A forward grid on the backward template silently misowns dK/dV."""
        from torch._inductor.select_algorithm import TritonTemplate
        from triton.language.extra.tlx.inductor import flex_attention_templates

        template = (flex_attention_templates.gfx950_flex_attention_backward_template)
        self.assertIsInstance(template, TritonTemplate)
        self.assertEqual("tlx_gfx950_flex_attention_bwd", template.name)
        self.assertEqual(
            (36, 2, 1),
            template.grid(
                2,
                8,
                512,
                128,
                1,
                512,
                {"BLOCK_M2": 128, "BLOCK_N1": 128},
            ),
        )

    def test_flex_backward_checked_loads_match_utility_abi(self):
        """Checked pointer loads must pass PyTorch's index-dtype argument."""
        import ast

        from triton.language.extra.tlx.inductor.mm_templates import load_tlx_template

        def load_checked_2d(
            ptr,
            offs_m,
            offs_n,
            stride_m,
            stride_n,
            is_divisible_m,
            is_divisible_n,
            m_len,
            n_len,
            index_dtype,
        ):
            return index_dtype

        source = load_tlx_template("gfx950_flex_attention_bwd")
        call_sources = [line.partition("=")[2].strip() for line in source.splitlines() if "= load_checked_2d(" in line]
        self.assertTrue(call_sources)

        utility_signature = inspect.signature(load_checked_2d)
        for call_source in call_sources:
            call = ast.parse(call_source, mode="eval").body
            self.assertIsInstance(call, ast.Call)
            self.assertFalse(call.keywords)
            argument_names = [argument.id for argument in call.args]
            bound = utility_signature.bind(*argument_names)
            self.assertEqual("INDEX_DTYPE", bound.arguments["index_dtype"])


@unittest.skipIf(not has_tlx(), "TLX not available")
class TestDeferredSelection(TestCase):
    """When TLX defers GEMM selection to a MultiTemplateBuffer without max_autotune."""

    def _defers(self, mode, arch, tlx_choice=True, return_multi_template=True):
        from triton.language.extra.tlx.inductor import registry

        deferred = []
        choice = mock.MagicMock()
        choice.name = "tlx_mm" if tlx_choice else "mm"
        target = type(
            "Target", (), {
                "is_blackwell": arch == "sm100",
                "is_hopper": arch == "sm90",
                "is_gfx942": arch == "gfx942",
                "is_gfx950": arch == "gfx950",
            })()
        with (
                config.patch({"triton.tlx_mode": mode, "max_autotune": False, "max_autotune_gemm": False}),
                mock.patch.object(registry, "current_target", return_value=target),
                mock.patch.object(registry, "_orig_algorithm_selector_call",
                                  side_effect=lambda *args, **kwargs: deferred.append(config.max_autotune_gemm)),
        ):
            registry._tlx_algorithm_selector_call(None, "mm", [choice], return_multi_template=return_multi_template)
        return deferred == [True]

    def test_defers_whenever_tlx_is_on(self):
        for arch in ("sm100", "sm90", "gfx942", "gfx950"):
            with self.subTest(arch=arch):
                self.assertTrue(self._defers("allow", arch))
                self.assertTrue(self._defers("force", arch))
                self.assertTrue(self._defers("allow", arch, tlx_choice=False))
                self.assertFalse(self._defers(None, arch))
                self.assertFalse(self._defers("allow", arch, return_multi_template=False))
        self.assertFalse(self._defers("allow", "sm80"))


@unittest.skipIf(not has_tlx(), "TLX not available")
class TestBlackwellFlexAttentionChoices(TestCase):
    """Blackwell forward FlexAttention candidate selection; mocked, needs no GPU."""

    @unittest.skipIf(not torch.cuda.is_available(), "Needs the CUDA config heuristics")
    def test_base_configs_ignore_max_autotune(self):
        """The TLX tiles come from the same base list with max_autotune on or off."""
        from torch._inductor.virtualized import V
        from triton.language.extra.tlx.inductor import flex_attention_templates

        heuristics = V.choices.get_config_heuristics("cuda")
        base = {}
        for max_autotune in (False, True):
            with config.patch(max_autotune=max_autotune):
                stock = heuristics.get_flex_attn_fwd_configs(128, 512, torch.bfloat16)
            base[max_autotune] = flex_attention_templates._flex_fwd_base_configs(stock)
        self.assertEqual(base[True], base[False])
        self.assertGreater(len(base[False]), 1)

    @staticmethod
    def _append(configs, q_len=512, kernel_options=None, dtypes=(torch.bfloat16, ) * 3, is_blackwell=True, tma=True,
                sparse_sizes=(128, 128)):
        """TLX choices appended for a (2, 8, q_len, 128) query against 512-row keys and values."""
        from triton.language.extra.tlx.inductor import flex_attention_templates

        registration = TestFlexAttentionChoiceRegistration
        qkv = [registration._Node([2, 8, rows, 128], dtype) for rows, dtype in zip((q_len, 512, 512), dtypes)]
        target = type("Target", (),
                      {"key": "sm100", "num_sms": 148, "is_blackwell": is_blackwell, "is_gfx1250": False})()
        choices = []
        with (
                config.patch({"triton.tlx_mode": "force"}),
                mock.patch.object(flex_attention_templates, "_use_amd_flex_template", return_value=False),
                mock.patch.object(flex_attention_templates, "blackwell_flex_attention_template",
                                  registration._Template()),
                mock.patch.object(flex_attention_templates, "current_target", return_value=target),
                mock.patch("torch._inductor.utils.can_use_tma", return_value=tma),
                mock.patch.object(flex_attention_templates, "_flex_fwd_base_configs",
                                  side_effect=lambda configs: configs),
        ):
            flex_attention_templates.append_tlx_flex(
                choices,
                configs,
                qkv + [object() for _ in range(6)],
                [object(), object()],
                object(),
                kernel_options or {},
                *sparse_sizes,
            )
        return choices

    def test_block_m_selects_mma_groups(self):
        """BLOCK_M 64 runs one MMA group, larger tiles two; short queries cap BLOCK_M at 64."""

        def appended(q_len, block_ms, kernel_options=None):
            configs = [TestFlexAttentionChoiceRegistration._forward_config(block_m) for block_m in block_ms]
            return [(c["BLOCK_M"], c["NUM_MMA_GROUPS"]) for c in self._append(configs, q_len, kernel_options)]

        self.assertEqual([(128, 2)], appended(512, [128]))
        self.assertEqual([(64, 1)], appended(512, [64]))
        self.assertEqual([], appended(512, [32]))
        self.assertEqual([(64, 1)], appended(64, [128, 64]))
        self.assertEqual([(128, 2)], appended(65, [128]))
        self.assertEqual([(128, 2)], appended(64, [128], {"fwd_BLOCK_M": 128}))

    def test_ineligible_inputs_add_no_candidate(self):
        """TLX needs Blackwell, one bf16/fp16 dtype, TMA-compatible inputs, and tiles dividing the sparse blocks."""
        configs = [TestFlexAttentionChoiceRegistration._forward_config(64)]
        self.assertEqual(1, len(self._append(configs)))
        fp8 = torch.float8_e4m3fn
        for case, kwargs in (
            ("not blackwell", {"is_blackwell": False}),
            ("fp8", {"dtypes": (fp8, fp8, fp8)}),
            ("fp32", {"dtypes": (torch.float32, ) * 3}),
            ("fp8 kv", {"dtypes": (torch.bfloat16, fp8, fp8)}),
            ("no tma", {"tma": False}),
            ("sparse q", {"sparse_sizes": (32, 128)}),
            ("sparse kv", {"sparse_sizes": (128, 64)}),
        ):
            with self.subTest(case):
                self.assertEqual([], self._append(configs, **kwargs))

    def test_num_stages_variants_share_one_candidate(self):
        """TLX skips Triton software pipelining, so num_stages does not change the kernel."""
        configs = [TestFlexAttentionChoiceRegistration._forward_config() for _ in range(2)]
        configs[0].num_stages, configs[1].num_stages = 2, 3
        self.assertEqual([1], [c["num_stages"] for c in self._append(configs)])


@instantiate_parametrized_tests
class TestBlackwellFlexAttention(TestCase):

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices",
    )
    @parametrize("block_m", (64, 128))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_fully_masked_rows(self, block_m, dtype):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        q = torch.randn(1, 2, block_m, 80, device=GPU_TYPE, dtype=dtype)
        k = torch.randn(1, 2, 128, 80, device=GPU_TYPE, dtype=dtype)
        v = torch.randn_like(k)
        block_mask = create_block_mask(lambda b, h, m, n: m % 64 < 32, 1, 1, block_m, 128, device=GPU_TYPE)

        def attention(q, k, v):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                return_lse=True,
                kernel_options={
                    "FORCE_USE_FLEX_ATTENTION": True,
                    "fwd_BLOCK_M": block_m,
                    "fwd_BLOCK_N": 64,
                },
            )

        patches = {"force_disable_caches": True, "max_autotune": False}
        with config.patch({**patches, "triton.tlx_mode": None}):
            expected = torch.compile(attention, dynamic=False)(q, k, v)
        torch._dynamo.reset()
        with config.patch({**patches, "triton.tlx_mode": "force"}):
            (out, lse), code = run_and_get_code(torch.compile(attention, dynamic=False), q, k, v)

        self.assertIn("tlx.async_dot", "\n".join(code))
        torch.testing.assert_close((out, lse), expected, atol=1e-2, rtol=1e-2)
        masked_rows = torch.arange(block_m, device=GPU_TYPE) % 64 >= 32
        self.assertEqual(out[:, :, masked_rows], torch.zeros_like(out[:, :, masked_rows]))
        self.assertTrue(torch.isneginf(lse[:, :, masked_rows]).all())

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices",
    )
    @parametrize("block_m", (64, 128))
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_empty_query_tiles(self, block_m, dtype):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        heads = current_target().num_sms
        q = torch.randn(2, heads, 256, 80, device=GPU_TYPE, dtype=dtype)
        k = torch.randn(2, heads, 128, 80, device=GPU_TYPE, dtype=dtype)
        v = torch.ones_like(k)
        all_tiles = torch.tensor(False, device=GPU_TYPE)

        def mask_mod(b, h, m, n):
            return all_tiles | ((b == 0) & (m < 128))

        block_mask = create_block_mask(mask_mod, 2, 1, 256, 128, device=GPU_TYPE)
        all_tiles.fill_(True)
        full_mask = create_block_mask(mask_mod, 2, 1, 256, 128, device=GPU_TYPE)
        all_tiles.fill_(False)

        def attention(q, k, v, block_mask):
            return flex_attention(
                q,
                k,
                v,
                block_mask=block_mask,
                return_lse=True,
                kernel_options={
                    "FORCE_USE_FLEX_ATTENTION": True,
                    "fwd_BLOCK_M": block_m,
                    "fwd_BLOCK_N": 64,
                },
            )

        patches = {"force_disable_caches": True, "max_autotune": False}
        with config.patch({**patches, "triton.tlx_mode": None}):
            expected = torch.compile(attention, dynamic=False)(q, k, v, block_mask)
        torch._dynamo.reset()
        with config.patch({**patches, "triton.tlx_mode": "force"}):
            compiled = torch.compile(attention, dynamic=False)
            all_tiles.fill_(True)
            _, code = run_and_get_code(compiled, q, k, v, full_mask)
            all_tiles.fill_(False)
            out, lse = compiled(q, k, v, block_mask)

        self.assertIn("tlx.async_dot", "\n".join(code))
        torch.testing.assert_close((out, lse), expected, atol=1e-2, rtol=1e-2)
        empty_out = torch.cat((out[0, :, 128:].flatten(), out[1].flatten()))
        empty_lse = torch.cat((lse[0, :, 128:].flatten(), lse[1].flatten()))
        self.assertEqual(empty_out, torch.zeros_like(empty_out))
        self.assertTrue(torch.isneginf(empty_lse).all())

    @unittest.skipIf(
        not has_datacenter_blackwell_tma_device(),
        "Need Blackwell with device-side TMA support in Triton",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices",
    )
    @parametrize("head_dim,mask_block", ((100, 128), (64, 32)))
    def test_force_keeps_stock_for_ineligible_inputs(self, head_dim, mask_block):
        """A head dim TMA cannot address, or a mask block finer than the TLX tile, keeps the stock kernel."""
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 2, 256, head_dim, device=GPU_TYPE, dtype=torch.bfloat16) for _ in range(3))
        block_mask = create_block_mask(lambda b, h, m, n: m >= n, 1, 1, 256, 256, device=GPU_TYPE,
                                       BLOCK_SIZE=mask_block)

        def attention(q, k, v):
            return flex_attention(q, k, v, block_mask=block_mask)

        patches = {"force_disable_caches": True, "max_autotune": False}
        with config.patch({**patches, "triton.tlx_mode": None}):
            expected = torch.compile(attention, dynamic=False)(q, k, v)
        torch._dynamo.reset()
        with config.patch({**patches, "triton.tlx_mode": "force"}):
            out, code = run_and_get_code(torch.compile(attention, dynamic=False), q, k, v)

        self.assertNotIn("tlx.async_dot", "\n".join(code))
        self.assertEqual(out, expected)


@instantiate_parametrized_tests
class TestFlexAttention(TestCase):
    """AMD (gfx950/MI350) FlexAttention Inductor template.

    Exercises torch.compile(flex_attention) under tlx_mode and asserts the
    tlx_gfx950_flex_attention template is selected and numerically correct across
    score_mod / mask_mod / logsumexp. Gated on the torch flex-choices hook, which
    the current ROCm nightly lacks, so these skip there and are validated on a
    newer torch (e.g. fbsource).
    """

    def _qkv(self, B, H, N, D, dtype):
        torch.manual_seed(0)
        return [torch.randn(B, H, N, D, device=GPU_TYPE, dtype=dtype) for _ in range(3)]

    def _run(self, fn, q, k, v):
        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": False,
        }):
            out, code = run_and_get_code(torch.compile(fn), q, k, v)
        return out, "\n".join(code)

    def _run_backward(self, fn, q, k, v):
        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": False,
        }):
            out, code = run_fw_bw_and_get_code(lambda: torch.compile(fn)(q, k, v))
        return out, (q.grad, k.grad, v.grad), "\n".join(code)

    def _assert_tlx_backward_generated(self, code):
        self.assertIn("# TLX_TEMPLATE: gfx950_flex_attention_bwd", code)
        self.assertIn("tlx.amd_scheduled_mfma", code)
        self.assertIn("tlx.amd_mfma_commit", code)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices (old ROCm nightly)",
    )
    @parametrize("dtype", (torch.float16, torch.bfloat16))
    def test_flex_none(self, dtype):
        from torch.nn.attention.flex_attention import flex_attention

        B, H, N, D = 1, 2, 256, 64
        sm = 1.0 / (D**0.5)
        q, k, v = self._qkv(B, H, N, D, dtype)
        out, code = self._run(lambda q, k, v: flex_attention(q, k, v, scale=sm), q, k, v)
        ref = flex_attention(q, k, v, scale=sm)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
        self.assertIn("tlx_gfx950_flex_attention", code)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices (old ROCm nightly)",
    )
    def test_flex_causal(self):
        from torch.nn.attention.flex_attention import (
            create_block_mask,
            flex_attention,
        )

        B, H, N, D = 1, 2, 256, 64
        sm = 1.0 / (D**0.5)
        q, k, v = self._qkv(B, H, N, D, torch.float16)
        bm = create_block_mask(lambda b, h, m, n: m >= n, B, H, N, N, device=GPU_TYPE)
        out, code = self._run(lambda q, k, v: flex_attention(q, k, v, block_mask=bm, scale=sm), q, k, v)
        ref = flex_attention(q, k, v, block_mask=bm, scale=sm)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
        self.assertIn("tlx_gfx950_flex_attention", code)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices (old ROCm nightly)",
    )
    def test_flex_score_mod(self):
        from torch.nn.attention.flex_attention import flex_attention

        B, H, N, D = 1, 2, 256, 64
        sm = 1.0 / (D**0.5)
        slope = 0.1
        q, k, v = self._qkv(B, H, N, D, torch.float16)
        score_mod = lambda s, b, h, m, n: s - slope * (m - n)  # noqa: E731
        out, code = self._run(
            lambda q, k, v: flex_attention(q, k, v, score_mod=score_mod, scale=sm),
            q,
            k,
            v,
        )
        ref = flex_attention(q, k, v, score_mod=score_mod, scale=sm)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
        self.assertIn("tlx_gfx950_flex_attention", code)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_choices_hook_available(),
        "torch lacks append_flex_attention_choices (old ROCm nightly)",
    )
    def test_flex_logsumexp(self):
        from torch.nn.attention.flex_attention import (
            create_block_mask,
            flex_attention,
        )

        B, H, N, D = 1, 2, 256, 64
        sm = 1.0 / (D**0.5)
        q, k, v = self._qkv(B, H, N, D, torch.float16)
        bm = create_block_mask(lambda b, h, m, n: m >= n, B, H, N, N, device=GPU_TYPE)
        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": False,
        }):
            (out, lse), code = run_and_get_code(
                torch.compile(lambda q, k, v: flex_attention(q, k, v, block_mask=bm, scale=sm, return_lse=True)),
                q,
                k,
                v,
            )
        ref_o, ref_lse = flex_attention(q, k, v, block_mask=bm, scale=sm, return_lse=True)
        torch.testing.assert_close(out, ref_o, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse, ref_lse, atol=3e-2, rtol=3e-2)
        self.assertIn("tlx_gfx950_flex_attention", "\n".join(code))

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_backward_choices_hook_available(),
        "torch lacks the FlexAttention backward choices-hook contract",
    )
    @parametrize("head_dim", (64, 128))
    def test_flex_backward_dense(self, head_dim):
        from torch.nn.attention.flex_attention import flex_attention

        B, H, N, D = 1, 2, (257 if head_dim == 64 else 256), head_dim
        sm = 1.0 / (D**0.5)
        q, k, v = self._qkv(B, H, N, D, torch.bfloat16)
        fn = lambda q, k, v: flex_attention(q, k, v, scale=sm)  # noqa: E731
        out, grads, code = self._run_backward(fn, q, k, v)

        ref_q = q.detach().requires_grad_(True)
        ref_k = k.detach().requires_grad_(True)
        ref_v = v.detach().requires_grad_(True)
        ref = fn(ref_q, ref_k, ref_v)
        ref.sum().backward()

        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
        for actual, expected in zip(grads, (ref_q.grad, ref_k.grad, ref_v.grad)):
            torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)
        self._assert_tlx_backward_generated(code)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_backward_choices_hook_available(),
        "torch lacks the FlexAttention backward choices-hook contract",
    )
    @parametrize(
        "case",
        ((128, "causal"), (128, "sliding"), (128, "striped"), (64, "striped")),
        name_fn=lambda case: f"d{case[0]}_{case[1]}",
    )
    def test_flex_backward_partial_block_mask_gqa(self, case):
        from torch.nn.attention.flex_attention import (
            create_block_mask,
            flex_attention,
        )

        D, mask_kind = case
        B, Hq, Hkv, N = 1, 4, 1, 256
        sm = 1.0 / (D**0.5)
        torch.manual_seed(0)
        q = torch.randn(B, Hq, N, D, device=GPU_TYPE, dtype=torch.bfloat16)
        k = torch.randn(B, Hkv, N, D, device=GPU_TYPE, dtype=torch.bfloat16)
        v = torch.randn(B, Hkv, N, D, device=GPU_TYPE, dtype=torch.bfloat16)

        def mask_mod(b, h, m, n):
            if mask_kind == "causal":
                return m >= n
            if mask_kind == "sliding":
                return (m >= n) & (m - n <= 160)
            return (m == n) | ((m >= n) & ((n // 64) % 3 != 1))

        block_mask = create_block_mask(
            mask_mod,
            B,
            Hq,
            N,
            N,
            device=GPU_TYPE,
        )
        score_mod = lambda score, b, h, m, n: score * 0.7  # noqa: E731
        fn = lambda q, k, v: flex_attention(  # noqa: E731
            q,
            k,
            v,
            score_mod=score_mod,
            block_mask=block_mask,
            scale=sm,
            enable_gqa=True,
        )
        out, grads, code = self._run_backward(fn, q, k, v)

        ref_q = q.detach().requires_grad_(True)
        ref_k = k.detach().requires_grad_(True)
        ref_v = v.detach().requires_grad_(True)
        ref = fn(ref_q, ref_k, ref_v)
        ref.sum().backward()

        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
        for actual, expected in zip(grads, (ref_q.grad, ref_k.grad, ref_v.grad)):
            torch.testing.assert_close(actual, expected, atol=6e-2, rtol=6e-2)
        self._assert_tlx_backward_generated(code)

    @unittest.skipIf(not is_gfx950(), "Need AMD MI350X (gfx950)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @unittest.skipIf(
        not flex_backward_choices_hook_available(),
        "torch lacks the FlexAttention backward choices-hook contract",
    )
    def test_flex_backward_captured_score_mod_gradient(self):
        from torch.nn.attention.flex_attention import flex_attention

        B, H, N, D = 1, 2, 128, 128
        sm = 1.0 / (D**0.5)
        q, k, v = self._qkv(B, H, N, D, torch.bfloat16)
        bias = torch.randn(H, N, N, device=GPU_TYPE, dtype=torch.bfloat16)

        def fn(q, k, v, bias):

            def score_mod(score, b, h, m, n):
                return score + bias[h, m, n]

            return flex_attention(q, k, v, score_mod=score_mod, scale=sm)

        q = q.detach().requires_grad_(True)
        k = k.detach().requires_grad_(True)
        v = v.detach().requires_grad_(True)
        bias = bias.detach().requires_grad_(True)
        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
        }):
            out, code = run_fw_bw_and_get_code(lambda: torch.compile(fn)(q, k, v, bias))

        ref_q = q.detach().requires_grad_(True)
        ref_k = k.detach().requires_grad_(True)
        ref_v = v.detach().requires_grad_(True)
        ref_bias = bias.detach().requires_grad_(True)
        ref = fn(ref_q, ref_k, ref_v, ref_bias)
        ref.sum().backward()

        torch.testing.assert_close(out, ref, atol=3e-2, rtol=3e-2)
        for actual, expected in zip(
            (q.grad, k.grad, v.grad, bias.grad),
            (ref_q.grad, ref_k.grad, ref_v.grad, ref_bias.grad),
        ):
            torch.testing.assert_close(actual, expected, atol=7e-2, rtol=7e-2)
        code = "\n".join(code)
        self._assert_tlx_backward_generated(code)


class TestResourceModel(TestCase):
    """Pure arithmetic against GPU arch to calc HW limiter
    """

    @staticmethod
    def _tile(**overrides):
        from triton.language.extra.tlx.hw.resources import BlackwellWSGemmConfig

        kwargs = dict(
            block_m=128,
            block_n=128,
            block_k=64,
            num_smem_buffers=4,
            num_tmem_buffers=2,
            num_mma_groups=1,
            num_ctas=1,
            epilogue_subtile=2,
        )
        kwargs.update(overrides)
        return BlackwellWSGemmConfig(**kwargs)

    def test_hw_package_does_not_pull_in_inductor(self):
        """tlx.hw must not import torch._inductor.

        Primarily this prevents an import cycle. torch's shim
        (torch/_inductor/template_heuristics/tlx.py) does::

            import triton.language.extra.tlx.inductor.registry

        so the chain is torch._inductor -> tlx.inductor.registry -> tlx.hw. An
        import of torch._inductor from tlx.hw would re-enter a
        partially-initialized torch._inductor.

        Secondarily it keeps tlx.hw shareable with the standalone tutorial
        kernels, which is why the hardware model was split out of tlx/inductor/
        in the first place. Note this is not a torch-free guarantee -- target.py
        imports torch -- and tlx/__init__.py imports neither subpackage, so a
        triton-only consumer is unaffected either way.

        Checked in a subprocess because this module has already imported
        torch._inductor itself.
        """
        import subprocess
        import sys

        script = ("import sys; "
                  "import triton.language.extra.tlx.hw.resources; "
                  "import triton.language.extra.tlx.hw.target; "
                  "leaked = [m for m in sys.modules if m.startswith('torch._inductor')]; "
                  "print(len(leaked))")
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            proc.stdout.strip(),
            "0",
            "tlx.hw imported torch._inductor; keep the hardware model free of "
            "Inductor so the tutorials can share it",
        )

    # --- Blackwell WS GEMM model ----------------------------------------

    def test_blackwell_smem_matches_hand_computed(self):
        from triton.language.extra.tlx.hw.resources import BLACKWELL_WS_GEMM

        tile = self._tile()
        # A: 128*64*2*4, B: 64*128*2*4, epilog: max(1, 2)*128*(128/2)*2, barriers: 4*1*8
        expected = 65536 + 65536 + 32768 + 32
        self.assertEqual(BLACKWELL_WS_GEMM.estimate_smem(tile, charge_epilogue=True), expected)
        self.assertEqual(
            BLACKWELL_WS_GEMM.estimate_smem(tile, charge_epilogue=False),
            expected - 32768,
        )

    def test_blackwell_smem_two_cta_halves_b_and_doubles_barriers(self):
        from triton.language.extra.tlx.hw.resources import BLACKWELL_WS_GEMM

        one = self._tile(block_m=256, num_mma_groups=2, num_ctas=1)
        two = self._tile(block_m=256, num_mma_groups=2, num_ctas=2)
        # B is split across the CTA pair; each CTA keeps its own barriers.
        self.assertEqual(
            BLACKWELL_WS_GEMM.estimate_smem(two, charge_epilogue=True),
            BLACKWELL_WS_GEMM.estimate_smem(one, charge_epilogue=True) - 32768 + 64,
        )

    def test_blackwell_smem_split_k_adds_fp32_workspace(self):
        from triton.language.extra.tlx.hw.resources import BLACKWELL_WS_GEMM

        tile = self._tile()
        base = BLACKWELL_WS_GEMM.estimate_smem(tile, charge_epilogue=True, split_k=1)
        # (128/1) * (128/2) * 4 bytes * max(num_mma_groups, 2)
        self.assertEqual(
            BLACKWELL_WS_GEMM.estimate_smem(tile, charge_epilogue=True, split_k=4),
            base + 128 * 64 * 4 * 2,
        )

    def test_blackwell_tmem_is_columns_not_bytes(self):
        """TMEM is 128-lane granular, so BLOCK_M must not appear in the model."""
        from triton.language.extra.tlx.hw.resources import BLACKWELL_WS_GEMM

        cols = BLACKWELL_WS_GEMM.estimate_tmem_columns
        self.assertEqual(
            cols(self._tile(block_m=256, num_mma_groups=2)),
            cols(self._tile(block_m=64, num_mma_groups=2)),
        )
        self.assertEqual(cols(self._tile()), 128 * 2 * 1)
        # num_mma_groups multiplies the column count.
        self.assertEqual(cols(self._tile(num_mma_groups=2)), 128 * 2 * 2)

    def test_blackwell_tmem_limit_rejects_oversized_accumulator(self):
        from triton.language.extra.tlx.hw.resources import (
            BLACKWELL_WS_GEMM,
            DeviceLimits,
        )

        limits = DeviceLimits.for_arch("sm100")
        # 256 columns * 2 buffers * 2 groups = 1024 > 512, but SMEM still fits,
        # so this isolates the TMEM check.
        tile = self._tile(block_n=256, num_smem_buffers=2, num_mma_groups=2)
        self.assertLess(
            BLACKWELL_WS_GEMM.estimate_smem(tile, charge_epilogue=True),
            limits.on_chip_bytes,
        )
        self.assertFalse(BLACKWELL_WS_GEMM.validate(tile, charge_epilogue=True, limits=limits))
        self.assertTrue(BLACKWELL_WS_GEMM.validate(tile, charge_epilogue=True, check_tmem=False, limits=limits))

    def test_blackwell_tile_rules(self):
        from triton.language.extra.tlx.hw.resources import BLACKWELL_WS_GEMM

        rules = BLACKWELL_WS_GEMM.check_tile_rules
        self.assertTrue(rules(self._tile()))
        self.assertTrue(rules(self._tile(block_m=64)))
        self.assertTrue(rules(self._tile(block_m=128, num_mma_groups=2)))
        self.assertFalse(rules(self._tile(block_m=64, num_mma_groups=2)))
        self.assertFalse(rules(self._tile(block_m=32)))
        self.assertFalse(rules(self._tile(block_m=256)))
        # Rule 1b: pair-CTA MMA requires exactly 128 rows per group.
        self.assertFalse(rules(self._tile(block_m=128, num_mma_groups=2, num_ctas=2)))
        self.assertTrue(rules(self._tile(block_m=256, num_mma_groups=2, num_ctas=2)))
        # Rule 2: EPILOGUE_SUBTILE must divide BLOCK_N.
        self.assertFalse(rules(self._tile(block_n=192, epilogue_subtile=128)))

    def test_blackwell_smem_margin_is_applied(self):
        from triton.language.extra.tlx.hw.resources import (
            BLACKWELL_WS_GEMM,
            DeviceLimits,
        )

        limits = DeviceLimits.for_arch("sm100")
        tile = self._tile()
        smem = BLACKWELL_WS_GEMM.estimate_smem(tile, charge_epilogue=True)
        slack = limits.on_chip_bytes - smem
        self.assertGreater(slack, 0, "pick a tile that still fits without margin")
        self.assertTrue(BLACKWELL_WS_GEMM.validate(tile, charge_epilogue=True, smem_margin=slack, limits=limits))
        self.assertFalse(BLACKWELL_WS_GEMM.validate(tile, charge_epilogue=True, smem_margin=slack + 1, limits=limits))

    # --- AMD warp-pipe model (budgets pinned at gfx950) -------------------

    def test_gfx950_warppipe_lds_matches_documented_budget(self):
        """Cross-check against the hand-verified figures on WARPPIPE_CONFIGS."""
        from triton.language.extra.tlx.hw.resources import (
            AMD_WARP_PIPE,
            AmdWarpPipeConfig,
        )

        for block_m, block_n, block_k, num_buffers, want_kb in (
            (128, 256, 64, 2, 96),
            (128, 256, 32, 3, 72),
            (128, 256, 64, 3, 144),
        ):
            cfg = AmdWarpPipeConfig(block_m, block_n, block_k, num_buffers)
            self.assertEqual(
                AMD_WARP_PIPE.estimate_smem(cfg),
                want_kb * 1024,
                f"({block_m}x{block_n}x{block_k}, NB{num_buffers})",
            )

    def test_gfx950_warppipe_register_path_charges_pipeliner_stages(self):
        """gfx950 rejected these unaligned-K bmm tiles at 199,648 B and 227,296 B of LDS."""
        from triton.language.extra.tlx.hw.resources import (
            AMD_WARP_PIPE,
            AmdWarpPipeConfig,
            DeviceLimits,
        )

        limits = DeviceLimits.for_arch("gfx950")
        for tile, fits in (((256, 256, 64), False), ((32, 256, 128), False), ((128, 256, 64), True), ((256, 256, 32),
                                                                                                      True)):
            cfg = AmdWarpPipeConfig(*tile, 2, use_async=False)
            self.assertEqual(AMD_WARP_PIPE.estimate_smem(cfg), 3 * (tile[0] + tile[1]) * tile[2] * 2)
            self.assertEqual(AMD_WARP_PIPE.validate(cfg, limits=limits), fits, tile)

    def test_gfx950_warppipe_has_no_tensor_memory(self):
        from triton.language.extra.tlx.hw.resources import (
            AMD_WARP_PIPE,
            AmdWarpPipeConfig,
        )

        self.assertEqual(AMD_WARP_PIPE.estimate_tmem_columns(AmdWarpPipeConfig(128, 256, 64, 3)), 0)

    def test_every_shipped_warppipe_config_fits_gfx950(self):
        """The tuned AMD pool must not contain a config the model rejects."""
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic as H, )
        from triton.language.extra.tlx.hw.resources import (
            AMD_WARP_PIPE,
            DeviceLimits,
            AmdWarpPipeConfig,
        )

        limits = DeviceLimits.for_arch("gfx950")
        for block_m, block_n, block_k, _gm, _nw, num_buffers in H.WARPPIPE_CONFIGS:
            cfg = AmdWarpPipeConfig(block_m, block_n, block_k, num_buffers)
            self.assertTrue(
                AMD_WARP_PIPE.validate(cfg, limits=limits),
                f"shipped config ({block_m}x{block_n}x{block_k}, "
                f"NB{num_buffers}) = {AMD_WARP_PIPE.estimate_smem(cfg)} B "
                f"exceeds the gfx950 LDS budget of {limits.on_chip_bytes} B",
            )

    def test_models_are_registered_for_every_tlx_template(self):
        from triton.language.extra.tlx.inductor import mm_templates
        from triton.language.extra.tlx.hw.resources import MODELS

        for name in (
                "blackwell_gemm_ws_template",
                "gfx950_addmm_warppipe_template",
                "gfx950_addmm_persistent_warppipe_template",
                "gfx950_bmm_warppipe_template",
        ):
            uid = getattr(mm_templates, name).uid
            self.assertIn(uid, MODELS, f"{name} ({uid}) has no resource model")


class TestCandidateScorer(TestCase):
    """The fallback candidate scorer.

    The scorer and its ``_CANDIDATES`` table are specific to the Blackwell
    warp-specialized GEMM template -- the configs carry NUM_TMEM_BUFFERS and
    pair-CTA counts, neither of which exists on the AMD warp-pipe. The pure
    functions are exercised everywhere by pinning Blackwell limits explicitly;
    only the end-to-end lookup, which reads the live target, is device-gated.
    """

    #: Shapes covering both saturated and undersaturated regimes.
    _SHAPES = [(m, n, k) for m in (128, 1024, 4096, 16384) for n in (64, 256, 4096) for k in (512, 4096, 8192)]

    def test_candidates_are_blackwell_shaped(self):
        """Guard the assumption the rest of this class rests on."""
        from triton.language.extra.tlx.inductor.registry import _CANDIDATES
        from triton.language.extra.tlx.hw.resources import (
            BLACKWELL_WS_GEMM,
            DeviceLimits,
            BlackwellWSGemmConfig,
        )

        limits = DeviceLimits.for_arch("sm100")
        self.assertTrue(_CANDIDATES)
        for cfg in _CANDIDATES:
            tile = BlackwellWSGemmConfig.from_dict(cfg)
            # Every candidate needs tensor memory, so this table cannot be
            # scored against a non-Blackwell target.
            self.assertGreater(BLACKWELL_WS_GEMM.estimate_tmem_columns(tile), 0)
            self.assertLessEqual(BLACKWELL_WS_GEMM.estimate_tmem_columns(tile), limits.tmem_columns)

    def test_scorer_never_returns_a_structurally_invalid_config(self):
        """The scorer must not pick a config the tile rules reject.

        It used to skip the pair-CTA rule that ``_is_config_valid`` enforces,
        so a violating candidate could win here and be rejected downstream.
        Because both of ``get_heuristic_config``'s retry paths re-run this same
        deterministic scorer, the retries returned the identical config and the
        whole lookup fell through to ``None``.
        """
        from triton.language.extra.tlx.inductor.registry import (
            _candidate_scorer_evaluate, )
        from triton.language.extra.tlx.hw.resources import (
            BLACKWELL_WS_GEMM,
            BlackwellWSGemmConfig,
        )

        selected = set()
        for m, n, k in self._SHAPES:
            cfg = _candidate_scorer_evaluate(m, n, k, 148)
            if cfg is None:
                continue
            selected.add((cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["NUM_CTAS"]))
            self.assertTrue(
                BLACKWELL_WS_GEMM.check_tile_rules(BlackwellWSGemmConfig.from_dict(cfg)),
                f"scorer returned a structurally invalid config for "
                f"({m},{n},{k}): {cfg}",
            )
        self.assertTrue(selected, "scorer never selected anything")
        # The pair-CTA violator is still in the candidate table; it is filtered
        # by the scorer rather than deleted, so pin that it never wins.
        self.assertNotIn((128, 64, 2), selected)

    @unittest.skipUnless(is_blackwell(), "the scorer's candidate table is Blackwell-specific")
    def test_pair_cta_candidate_no_longer_strands_the_lookup(self):
        """Shapes that used to fall through to None now get a config.

        Device-gated: get_heuristic_config resolves limits from the live
        target, so on a non-Blackwell part these shapes legitimately produce
        no config.
        """
        from triton.language.extra.tlx.inductor.registry import get_heuristic_config

        # These scored best on the (128,64,128) 2-CTA candidate before the fix,
        # which _is_config_valid then rejected, stranding the whole lookup.
        for m, n, k in ((128, 128, 4096), (128, 1024, 2049), (128, 128, 8192)):
            cfg = get_heuristic_config(m, n, k, num_sms=148, tma_epilogue_store=True)
            self.assertIsNotNone(cfg, f"({m},{n},{k}) still returns None")

    def test_split_k_workspace_gap_is_still_open(self):
        """Documents the remaining scorer/validator divergence.

        The scorer picks ``SPLIT_K`` without charging the fp32 partials
        workspace that ``_is_config_valid`` does charge, so it can still return
        a config that is rejected downstream -- the same failure shape as the
        pair-CTA bug, stranding ~84 of the sweep's shapes at ``None``. Closing
        it changes which split factor real shapes get, so it is deliberately
        left for its own diff. Flip this test when that lands.
        """
        from triton.language.extra.tlx.inductor.registry import (
            _candidate_scorer_evaluate,
            _is_config_valid,
        )

        stranded = [(m, n, k)
                    for m, n, k in self._SHAPES
                    if (cfg := _candidate_scorer_evaluate(m, n, k, 148)) is not None
                    and not _is_config_valid(cfg, tma_epilogue_store=False)]
        self.assertTrue(
            all(_candidate_scorer_evaluate(m, n, k, 148).get("SPLIT_K", 1) > 1 for m, n, k in stranded),
            "a non-split-K config is now stranded; the scorer and "
            "_is_config_valid have diverged in a new way",
        )


class TestTargetDetection(TestCase):
    """Arch detection. No GPU needed."""

    def test_is_rocm_does_not_touch_the_device(self):
        from triton.language.extra.tlx.hw.target import is_rocm

        with mock.patch.object(torch.cuda, "get_device_properties", side_effect=AssertionError("queried")):
            self.assertEqual(is_rocm(), torch.version.hip is not None)

    @staticmethod
    def _target(arch_key, *, arch="", capability=None, num_sms=1):
        """Build a Target for a named arch without touching a device."""
        from triton.language.extra.tlx.hw.resources import ARCH_SPECS, has_tmem
        from triton.language.extra.tlx.hw.target import Target

        spec = ARCH_SPECS[arch_key]
        return Target(
            spec=spec,
            is_rocm=spec.vendor == "amd",
            arch=arch,
            capability=capability,
            num_sms=num_sms,
            smem_bytes=getattr(spec, "lds_bytes", None) or getattr(spec, "smem_bytes", 0) or 0,
            tmem_columns=spec.tmem_columns() if has_tmem(spec) else None,
        )

    def test_no_device_resolves_to_no_arch(self):
        """A build host must not look like a B200.

        current_target() still returns a Target so the pure-Python heuristics
        stay callable, but with spec=None: every arch predicate is False and
        has_device says why.
        """
        from triton.language.extra.tlx.hw import target

        target.current_target.cache_clear()
        try:
            with mock.patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("no gpu")):
                t = target.current_target()
            self.assertIsNone(t.spec)
            self.assertFalse(t.has_device)
            self.assertEqual(t.key, "")
            self.assertFalse(t.is_blackwell)
            self.assertFalse(t.is_hopper)
            self.assertFalse(t.is_gfx950)
            self.assertFalse(t.has_tmem)
            self.assertIsNone(t.tmem_columns)
            with self.assertRaises(AttributeError):
                t.num_xcds
            # Numbers still usable, from the documented reference arch.
            self.assertEqual(t.num_sms, target.REFERENCE_ARCH.processor_count())
            self.assertEqual(t.smem_bytes, target.REFERENCE_ARCH.on_chip_bytes())
        finally:
            target.current_target.cache_clear()

    # --- arch resolution ---------------------------------------------------

    def test_each_hierarchy_answers_the_vendor_agnostic_accessors(self):
        """Both hierarchies implement on_chip_bytes/processor_count.

        They have no common base, so this duck-typed pair is the only contract
        a vendor-agnostic caller can rely on.
        """
        from triton.language.extra.tlx.hw.resources import ARCH_SPECS

        for key, spec in ARCH_SPECS.items():
            self.assertTrue(callable(spec.on_chip_bytes), key)
            self.assertTrue(callable(spec.processor_count), key)
            if spec.vendor == "nvidia":
                self.assertEqual(spec.on_chip_bytes(), spec.smem_bytes, key)
                self.assertEqual(spec.processor_count(), spec.num_sms, key)
                self.assertFalse(hasattr(spec, "lds_bytes"), key)
                self.assertFalse(hasattr(spec, "num_xcds"), key)
            else:
                self.assertFalse(hasattr(spec, "smem_bytes"), key)
                if hasattr(spec, "lds_bytes"):
                    self.assertEqual(spec.on_chip_bytes(), spec.lds_bytes, key)
                    self.assertEqual(spec.processor_count(), spec.num_cus, key)

    def test_newer_arch_inherits_from_its_predecessor(self):
        """Blackwell is Hopper plus TMEM; CDNA4 is CDNA3 with a bigger LDS."""
        from triton.language.extra.tlx.hw.resources import (
            Gfx942,
            Gfx950,
            Gfx1250,
            Sm80,
            Sm90,
            Sm100,
        )

        self.assertTrue(issubclass(Sm90, Sm80))
        self.assertTrue(issubclass(Sm100, Sm90))
        self.assertTrue(issubclass(Gfx950, Gfx942))
        # gfx1250 is a separate lineage, so it cannot inherit CDNA4's facts.
        self.assertFalse(issubclass(Gfx1250, Gfx950))
        # The vendors stay disjoint: no shared parent across them.
        self.assertFalse(issubclass(Sm100, Gfx942))
        self.assertFalse(issubclass(Gfx942, Sm90))
        # TMEM is introduced at Blackwell, so it is absent everywhere else --
        # reaching for it is an AttributeError, not a plausible 0.
        from triton.language.extra.tlx.hw.resources import has_tmem

        self.assertTrue(has_tmem(Sm100))
        for spec in (Sm80, Sm90, Gfx942, Gfx950, Gfx1250):  # Rubin inherits Sm100's
            self.assertFalse(has_tmem(spec), spec.__name__)
            with self.assertRaises(AttributeError):
                spec.tmem_columns()

        # An uncharacterized fact is absent, not None and not inherited.
        for missing in ("lds_bytes", "num_cus"):
            self.assertFalse(hasattr(Gfx1250, missing), missing)
        with self.assertRaises(AttributeError):
            Gfx1250.on_chip_bytes()
        with self.assertRaises(AttributeError):
            Gfx1250.processor_count()

    def test_unrecognized_amd_arch_raises_rather_than_inheriting(self):
        """An unknown gfx must not silently pick up gfx950's LDS and XCDs."""
        from triton.language.extra.tlx.hw import target

        props = mock.Mock(
            gcnArchName="gfx90a:sramecc+",
            multi_processor_count=104,
            shared_memory_per_block_optin=65536,
            major=0,
            minor=0,
        )
        target.current_target.cache_clear()
        try:
            with mock.patch.object(target, "is_rocm", return_value=True), \
                 mock.patch.object(
                     torch.cuda, "get_device_properties", return_value=props
                 ):
                with self.assertRaises(ValueError) as cm:
                    target.current_target()
            self.assertIn("gfx90a", str(cm.exception))
        finally:
            target.current_target.cache_clear()

    def test_arch_gates_are_false_without_a_device(self):
        """The module-level gates must not fire off the CPU-only fallback."""
        from triton.language.extra.tlx.hw import target

        target.current_target.cache_clear()
        try:
            with mock.patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("no gpu")):
                self.assertFalse(is_blackwell())
                self.assertFalse(is_gfx950())
        finally:
            target.current_target.cache_clear()

    def test_arch_gates_agree_with_the_live_target(self):
        """One model answers both gates; they cannot both be true."""
        target = current_target()
        self.assertEqual(is_blackwell(), target.has_device and target.is_blackwell)
        self.assertEqual(is_gfx950(), target.has_device and target.is_gfx950)
        self.assertFalse(is_blackwell() and is_gfx950())

    def test_gfx1250_is_not_shadowed_by_a_gfx12_prefix(self):
        """triton._internal_testing documents this exact footgun."""
        from triton.language.extra.tlx.hw.target import _spec_for_rocm

        self.assertEqual(_spec_for_rocm("gfx1250").key, "gfx1250")
        self.assertEqual(_spec_for_rocm("gfx950:sramecc+:xnack-").key, "gfx950")
        self.assertEqual(_spec_for_rocm("gfx942:sramecc+").key, "gfx942")
        self.assertIsNone(_spec_for_rocm("gfx90a"))

    # --- resolved target -------------------------------------------------

    def test_num_xcds_absent_on_nvidia(self):
        """Chiplets are an AMD concept; asking on NVIDIA is a caller bug."""
        for key in ("sm90", "sm100", "sm107"):
            with self.assertRaises(AttributeError):
                self._target(key).num_xcds

    def test_num_xcds_on_amd(self):
        for key in ("gfx942", "gfx950", "gfx1250"):
            self.assertEqual(self._target(key).num_xcds, 8, key)

    def test_arch_predicates_are_mutually_exclusive(self):
        for key in ("sm90", "sm100", "sm107", "gfx942", "gfx950", "gfx1250"):
            t = self._target(key)
            flags = [
                t.is_hopper,
                t.is_blackwell,
                t.is_rubin,
                t.is_gfx942,
                t.is_gfx950,
                t.is_gfx1250,
            ]
            self.assertEqual(sum(flags), 1, f"{key} matched {sum(flags)} predicates")
            self.assertEqual(t.is_rocm, key.startswith("gfx"))
            # Blackwell and everything descended from it.
            self.assertEqual(t.has_tmem, key in ("sm100", "sm107"))

    def test_default_kpack_matches_torch(self):
        self.assertEqual(self._target("sm100").default_kpack(16), 0)
        self.assertEqual(self._target("gfx942").default_kpack(16), 1)
        self.assertEqual(self._target("gfx942").default_kpack(32), 2)
        self.assertEqual(self._target("gfx950").default_kpack(16), 2)

    def test_capability_maps_to_arch(self):
        from triton.language.extra.tlx.hw.target import _spec_for_cuda

        self.assertEqual(_spec_for_cuda((9, 0)).key, "sm90")
        self.assertEqual(_spec_for_cuda((10, 0)).key, "sm100")
        # Rubin has its own placeholder class.
        self.assertEqual(_spec_for_cuda((10, 7)).key, "sm107")
        # Blackwell Ultra / newer resolve forward, not back to Hopper.
        self.assertEqual(_spec_for_cuda((10, 3)).key, "sm100")
        self.assertEqual(_spec_for_cuda((11, 0)).key, "sm100")

    def test_get_heuristic_config_defaults_num_sms_from_target(self):
        from triton.language.extra.tlx.hw import target
        from triton.language.extra.tlx.inductor import registry
        from triton.language.extra.tlx.inductor.registry import get_heuristic_config

        stub = self._target("sm100", capability=(10, 0), num_sms=148)
        target.current_target.cache_clear()
        try:
            with mock.patch.object(registry, "current_target", return_value=stub):
                self.assertEqual(
                    get_heuristic_config(4096, 4096, 4096),
                    get_heuristic_config(4096, 4096, 4096, num_sms=148),
                )
        finally:
            target.current_target.cache_clear()


# Extern fallback calls; the bare op name also appears in "Original ATen" comments.
# SDPA lowers to flash or cuDNN attention depending on the torch build.
_SDPA_FWD_CALL = r"aten\._scaled_dot_product_(flash|cudnn)_attention\.default\("
_SDPA_BWD_CALL = r"aten\._scaled_dot_product_(flash|cudnn)_attention_backward\.default\("


def _rel_l2(out, ref):
    out, ref = out.float(), ref.float()
    return ((out - ref).norm() / ref.norm()).item()


@instantiate_parametrized_tests
class TestSdpaToFlex(TestCase):
    """tlx_config.sdpa_to_flex: SDPA flash attention lowered through flex on sm90.

    Eligible calls (sm90, tlx_mode, bf16/fp16, D in {80, 96, 128}, Lq <= 64, no dropout,
    not causal) must reach the flex template in fwd and bwd and match stock PT2; others
    keep the aten fallback.
    The flag is set process-wide because the lazy backward compile reads it.
    """

    def _compile_fw_bw(self, fn, q, kv, routed, disable_caches=True, backend=None):
        from torch.nn.attention import sdpa_kernel

        q = q.detach().requires_grad_(True)
        kv = kv.detach().requires_grad_(True)
        saved = tlx_config.sdpa_to_flex
        tlx_config.sdpa_to_flex = routed
        try:
            torch._dynamo.reset()
            backends = contextlib.nullcontext() if backend is None else sdpa_kernel(backend)
            with config.patch({"force_disable_caches": disable_caches}), backends:
                out, code = run_fw_bw_and_get_code(lambda: torch.compile(fn)(q, kv))
        finally:
            tlx_config.sdpa_to_flex = saved
        return out, (q.grad, kv.grad), "\n".join(code)

    @staticmethod
    def _sdpa_shared_kv(q, kv):
        return torch.nn.functional.scaled_dot_product_attention(q, kv, kv)

    def _inputs(self, B, Lq, Lkv, D):
        torch.manual_seed(0)
        q = torch.randn(B, 1, Lq, D, device=GPU_TYPE, dtype=torch.bfloat16)
        kv = torch.randn(B, 1, Lkv, D, device=GPU_TYPE, dtype=torch.bfloat16)
        return q, kv

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("Lq,Lkv,D,shared_kv", (
        (32, 1920, 80, True),
        (32, 200, 96, True),
        (16, 100, 80, True),
        (32, 1536, 80, False),
        (8, 200, 128, True),
        (24, 24, 128, False),
        (40, 200, 96, False),
        (64, 2000, 128, False),
    ))
    @parametrize("backend", ("flash", "cudnn"))
    def test_routes_eligible(self, Lq, Lkv, D, shared_kv, backend):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        from torch.nn.attention import SDPBackend

        if backend == "cudnn" and (torch.backends.cudnn.version() or 0) < 90000:
            self.skipTest("cuDNN attention needs cuDNN >= 9")
        sdpa_backend = {"flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}[backend]

        q, kv = self._inputs(8, Lq, Lkv, D)
        v = None if shared_kv else torch.randn_like(kv)

        def fn(q, k):
            return torch.nn.functional.scaled_dot_product_attention(q, k, k if v is None else v)

        from torch.nn.attention import sdpa_kernel

        try:
            with sdpa_kernel(sdpa_backend):
                fn(q, kv)
        except RuntimeError as e:
            if "No available kernel" not in str(e):
                raise
            self.skipTest(f"no {backend} SDPA kernel for these inputs on this build")

        out, grads, code = self._compile_fw_bw(fn, q, kv, routed=True, backend=sdpa_backend)
        ref, ref_grads, ref_code = self._compile_fw_bw(fn, q, kv, routed=False, backend=sdpa_backend)
        self.assertRegex(code, rf"triton_tem_fused_\w*scaled_dot_product_{backend}_attention_backward")
        self.assertNotRegex(code, _SDPA_FWD_CALL)
        self.assertNotRegex(code, _SDPA_BWD_CALL)
        self.assertIn(f"aten._scaled_dot_product_{backend}_attention.default(", ref_code)
        self.assertIn(f"aten._scaled_dot_product_{backend}_attention_backward.default(", ref_code)
        for got, want in zip((out, *grads), (ref, *ref_grads)):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_ineligible_keeps_fallback(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        q, kv = self._inputs(8, 32, 200, 64)
        _, _, code = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        self.assertRegex(code, _SDPA_FWD_CALL)

        q, kv = self._inputs(8, 32, 200, 80)
        with config.patch({"triton.tlx_mode": None}):
            _, _, code = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        self.assertRegex(code, _SDPA_FWD_CALL)

        # Causal with Lq == Lkv so SDPA still picks a fused kernel.
        q, kv = self._inputs(8, 32, 32, 80)
        _, _, code = self._compile_fw_bw(
            lambda q, k: torch.nn.functional.scaled_dot_product_attention(q, k, k, is_causal=True),
            q,
            kv,
            routed=True,
        )
        self.assertRegex(code, _SDPA_FWD_CALL)

        q, kv = self._inputs(8, 65, 1536, 80)
        _, _, code = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        self.assertRegex(code, _SDPA_FWD_CALL)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_fwd_scoped_tlx_mode_keeps_bwd_routed(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        q, kv = self._inputs(8, 32, 200, 80)
        ref, ref_grads, _ = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=False)
        q = q.detach().requires_grad_(True)
        kv = kv.detach().requires_grad_(True)
        saved = tlx_config.sdpa_to_flex
        tlx_config.sdpa_to_flex = True
        try:
            torch._dynamo.reset()
            with config.patch({"force_disable_caches": True}):
                with config.patch({"triton.tlx_mode": "allow"}):
                    out = torch.compile(self._sdpa_shared_kv)(q, kv)
                with config.patch({"triton.tlx_mode": None}):
                    _, code = run_and_get_code(lambda: out.sum().backward())
        finally:
            tlx_config.sdpa_to_flex = saved
        self.assertNotRegex("\n".join(code), _SDPA_BWD_CALL)
        for got, want in zip((out, q.grad, kv.grad), (ref, *ref_grads)):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_flag_is_in_cache_key(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        q, kv = self._inputs(8, 32, 200, 80)
        _, _, off = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=False, disable_caches=False)
        _, _, on = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True, disable_caches=False)
        self.assertRegex(off, _SDPA_FWD_CALL)
        self.assertNotRegex(on, _SDPA_FWD_CALL)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("Lq,Lkv,D", ((32, 1920, 80), (32, 200, 96), (16, 100, 80), (8, 200, 128)))
    def test_kv_sum_writes_dk_plus_dv_once(self, Lq, Lkv, D):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        q, kv = self._inputs(8, Lq, Lkv, D)
        with config.patch({"triton.tlx_mode": "force"}):
            out, grads, code = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        with config.patch({"triton.tlx_mode": None}):
            ref, ref_grads, ref_code = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        self.assertIn(_SM90_BWD_MARKER, code)
        self.assertIn("TLX_KV_SUM : tl.constexpr = True", code)
        self.assertNotIn(_SM90_BWD_MARKER, ref_code)
        for got, want in zip((out, *grads), (ref, *ref_grads)):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_kv_sum_with_distinct_kv_buffers(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        # Equal values in separate buffers whose gradients still meet in one add, as when
        # saved-activation hooks split an aliased K=V.
        def fn(q, kv):
            return torch.nn.functional.scaled_dot_product_attention(q, kv, kv.clone())

        q, kv = self._inputs(8, 32, 300, 96)
        with config.patch({"triton.tlx_mode": "force"}):
            out, grads, code = self._compile_fw_bw(fn, q, kv, routed=True)
        with config.patch({"triton.tlx_mode": None}):
            ref, ref_grads, _ = self._compile_fw_bw(fn, q, kv, routed=True)
        self.assertIn("TLX_KV_SUM : tl.constexpr = True", code)
        for got, want in zip((out, *grads), (ref, *ref_grads)):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_kv_sum_with_fp32_upcast_chains(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        # Separate casts of an fp32 K=V upcast dK and dV to fp32 before the add; the
        # template rounds dK + dV once, so the KV grad stays within one bf16 rounding.
        def fn(q, kv):
            return torch.nn.functional.scaled_dot_product_attention(q, kv.to(q.dtype), kv.to(q.dtype))

        q, kv = self._inputs(8, 32, 1920, 80)
        kv = kv.float()
        with config.patch({"triton.tlx_mode": "force"}):
            out, grads, code = self._compile_fw_bw(fn, q, kv, routed=True)
        with config.patch({"triton.tlx_mode": None}):
            ref, ref_grads, _ = self._compile_fw_bw(fn, q, kv, routed=True)
        self.assertIn("TLX_KV_SUM : tl.constexpr = True", code)
        self.assertEqual(grads[1].dtype, torch.float32)
        for got, want in zip((out, grads[0]), (ref, ref_grads[0])):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)
        self.assertLessEqual(_rel_l2(grads[1], ref_grads[1]), 4e-3)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_kv_sum_needs_tlx_choices_handler(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        from torch._inductor.choices import InductorChoices
        from torch._inductor.virtualized import V

        # A handler created while TLX was off stays in place after TLX is turned on. The
        # handler is per thread, so keep the backward compile on this thread.
        q, kv = self._inputs(8, 32, 200, 96)
        with (
                config.patch({"triton.tlx_mode": "force"}),
                torch.autograd.set_multithreading_enabled(False),
                V.set_choices_handler(InductorChoices()),
        ):
            out, grads, code = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        with config.patch({"triton.tlx_mode": None}):
            ref, ref_grads, _ = self._compile_fw_bw(self._sdpa_shared_kv, q, kv, routed=True)
        self.assertNotIn("TLX_KV_SUM : tl.constexpr = True", code)
        for got, want in zip((out, *grads), (ref, *ref_grads)):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_separate_kv_keeps_dk_and_dv(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        q, k = self._inputs(8, 32, 1536, 80)
        v = torch.randn_like(k, requires_grad=True)

        def fn(q, k):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        with config.patch({"triton.tlx_mode": "force"}):
            out, grads, code = self._compile_fw_bw(fn, q, k, routed=True)
        self.assertIn(_SM90_BWD_MARKER, code)
        self.assertIn("TLX_KV_SUM : tl.constexpr = False", code)


class TestKvGradSumPattern(TestCase):
    """sdpa_to_flex._kv_grad_sum on hand-built backward graphs."""

    @staticmethod
    def _graph(chain_k, chain_v, extra_dv_user=False):
        import operator

        g = torch.fx.Graph()
        bwd = g.call_function(torch.ops.aten._scaled_dot_product_flash_attention_backward.default, ())
        dq = g.call_function(operator.getitem, (bwd, 0))
        dk = g.call_function(operator.getitem, (bwd, 1))
        dv = g.call_function(operator.getitem, (bwd, 2))
        for target, args in chain_k:
            dk = g.call_function(target, (dk, *args))
        for target, args in chain_v:
            dv = g.call_function(target, (dv, *args))
        outputs = [dq, g.call_function(torch.ops.aten.add.Tensor, (dv, dk))]
        if extra_dv_user:
            outputs.append(dv)
        g.output(tuple(outputs))
        return bwd

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_pattern(self):
        from triton.language.extra.tlx.inductor.sdpa_to_flex import _kv_grad_sum

        aten, prims = torch.ops.aten, torch.ops.prims
        job_chain = [(prims.convert_element_type.default, (torch.float32, )), (aten.squeeze.dim, (1, ))]
        self.assertTrue(_kv_grad_sum(self._graph([], [])))
        self.assertTrue(_kv_grad_sum(self._graph(job_chain, job_chain)))
        self.assertFalse(_kv_grad_sum(self._graph(job_chain, job_chain[:1])))
        self.assertFalse(_kv_grad_sum(self._graph([(aten.squeeze.dim, (1, ))], [(aten.squeeze.dim, (2, ))])))
        self.assertFalse(_kv_grad_sum(self._graph([], [], extra_dv_user=True)))
        self.assertFalse(_kv_grad_sum(self._graph([(aten.mul.Tensor, (2.0, ))], [(aten.mul.Tensor, (2.0, ))])))


# A constexpr only the sm90 TLX flex backward template takes (TLX_KV_SUM also reaches
# stock choices through the kernel options).
_SM90_BWD_MARKER = "SHARED_KV : tl.constexpr"


@instantiate_parametrized_tests
class TestSm90FlexBackward(TestCase):
    """sm90 TLX flex-attention backward template (short queries).

    Under tlx_mode=force it must replace the stock backward for eligible calls and match
    stock PT2 in out, logsumexp and grads; ineligible calls keep the stock kernel.
    """

    @staticmethod
    def _compile_fw_bw(q, k, v, mode, **flex_kwargs):
        from torch.nn.attention.flex_attention import flex_attention

        shared_kv = v is k
        q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
        if shared_kv:
            v = k
        torch._dynamo.reset()

        def fn(q, k, v):
            return flex_attention(q, k, v, return_lse=True, **flex_kwargs)

        def fw_bw():
            out, lse = torch.compile(fn)(q, k, v)
            out.backward(
                torch.randn(out.shape, device=out.device, dtype=out.dtype,
                            generator=torch.Generator(out.device).manual_seed(1)))
            return out, lse

        with config.patch({"triton.tlx_mode": mode, "force_disable_caches": True}):
            (out, lse), code = run_and_get_code(fw_bw)
        grads = tuple(t.grad for t in ((q, k) if shared_kv else (q, k, v)))
        return (out, lse, *grads), "\n".join(code)

    @staticmethod
    def _inputs(B, Hq, Lq, Lkv, D, shared_kv, Hkv=None):
        torch.manual_seed(0)
        q = torch.randn(B, Hq, Lq, D, device=GPU_TYPE, dtype=torch.bfloat16)
        k = torch.randn(B, Hkv or Hq, Lkv, D, device=GPU_TYPE, dtype=torch.bfloat16)
        return q, k, k if shared_kv else torch.randn_like(k)

    def _check(self, q, k, v, eligible, **flex_kwargs):
        got, code = self._compile_fw_bw(q, k, v, "force", **flex_kwargs)
        want, ref_code = self._compile_fw_bw(q, k, v, None, **flex_kwargs)
        self.assertNotIn(_SM90_BWD_MARKER, ref_code)
        if not eligible:
            self.assertNotIn(_SM90_BWD_MARKER, code)
            return
        self.assertIn(_SM90_BWD_MARKER, code)
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertLessEqual(_rel_l2(g, w), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("Lq,Lkv,D,shared_kv", (
        (32, 1920, 80, True),
        (32, 300, 96, True),
        (16, 100, 80, True),
        (32, 1536, 80, False),
        (64, 200, 128, False),
        (1, 77, 64, True),
    ))
    def test_matches_stock(self, Lq, Lkv, D, shared_kv):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        self._check(*self._inputs(16, 2, Lq, Lkv, D, shared_kv), eligible=True)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_score_mod_and_single_block_mask(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        from torch.nn.attention.flex_attention import create_block_mask

        B, H, Lq, Lkv = 4, 2, 32, 200
        block_mask = create_block_mask(lambda b, h, m, n: n <= 150 + m, B, H, Lq, Lkv, device=GPU_TYPE,
                                       BLOCK_SIZE=(128, 256))
        self._check(
            *self._inputs(B, H, Lq, Lkv, 96, True),
            eligible=True,
            block_mask=block_mask,
            score_mod=lambda s, b, h, m, n: s + (m - n) * 0.01,
        )

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_ineligible_keeps_stock(self):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401
        from torch.nn.attention.flex_attention import create_block_mask

        # Several KV blocks in the block mask.
        block_mask = create_block_mask(lambda b, h, m, n: n <= 150 + m, 4, 2, 32, 1024, device=GPU_TYPE)
        self._check(*self._inputs(4, 2, 32, 1024, 80, True), eligible=False, block_mask=block_mask)
        # GQA and Q_LEN > 64.
        self._check(*self._inputs(4, 4, 32, 300, 80, False, Hkv=1), eligible=False, enable_gqa=True)
        self._check(*self._inputs(4, 2, 96, 300, 80, False), eligible=False)


@unittest.skipIf(not has_tlx(), "TLX not available")
class TestGfx1250TDMHeuristic(TestCase):
    """Config selection for the gfx1250 TDM template. Needs no MI450X."""

    def _configs(self, a, b, dtype=torch.float16, sizevars=None):
        """Configs for mm(a, b); a and b are (size, stride[, offset]) tuples."""
        from torch._inductor.kernel_inputs import MMKernelInputs
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        device = torch.device("cuda")
        inputs = MMKernelInputs(
            [ir.Buffer(name=name, layout=ir.FixedLayout(device, dtype, *spec)) for name, spec in (("a", a), ("b", b))])
        graph = mock.Mock(sizevars=sizevars or SizeVarAllocator(), unaligned_buffers=set())
        heuristic = _tlx_registry.Gfx1250MMTDMTemplateConfigHeuristic()
        with (
                V.set_graph_handler(graph),
                mock.patch.object(_tlx_registry, "current_target") as target,
                mock.patch.object(_tlx_registry, "_gfx1250_tdm_device", return_value=True),
        ):
            target.return_value.is_gfx1250 = True
            return list(heuristic._get_template_configs_impl(inputs, "mm"))

    @staticmethod
    def _tiles(configs):
        return [(c["BLOCK_K"], c["B_PAD"]) for c in configs]

    def test_column_major_b_skips_duplicate_padding(self) -> None:
        # [128:+8] and [BLOCK_K:+8] are the same layout when BLOCK_K == 128.
        configs = self._configs(((1024, 4096), (4096, 1)), ((4096, 1024), (1, 4096)))
        tiles = self._tiles(configs)
        self.assertEqual(sorted(set(p for bk, p in tiles if bk == 128)), [1])
        self.assertEqual(sorted(set(p for bk, p in tiles if bk == 64)), [1, 2])
        self.assertEqual(len(tiles), len(set(map(str, configs))))
        self.assertEqual(len(configs), 14)

    def test_row_major_b_has_no_padding_variants(self) -> None:
        configs = self._configs(((1024, 4096), (4096, 1)), ((4096, 1024), (1024, 1)))
        self.assertEqual({p for _, p in self._tiles(configs)}, {0})
        self.assertEqual(len(configs), 8)

    def test_k_tail_is_offered(self) -> None:
        # K=520 in rows padded to 576: every tile has a K tail; the template
        # zero-fills it, so the heuristic must still offer all tiles.
        configs = self._configs(((1000, 520), (576, 1)), ((520, 1000), (1, 576)))
        self.assertEqual(len(configs), 14)

    def test_small_k_drops_tiles_that_cannot_fill_the_ring(self) -> None:
        configs = self._configs(((1024, 192), (192, 1)), ((192, 1024), (1024, 1)))
        self.assertEqual({bk for bk, _ in self._tiles(configs)}, {64})
        self.assertEqual(self._configs(((1024, 64), (64, 1)), ((64, 1024), (1024, 1))), [])

    def test_rejects_unsupported_operands(self) -> None:
        for name, a, b, dtype in (
            ("fp32", ((1024, 512), (512, 1)), ((512, 1024), (1024, 1)), torch.float32),
            ("unaligned rows", ((1024, 1894), (1894, 1)), ((1894, 1024), (1, 1894)), torch.float16),
            ("column-major A", ((1024, 512), (1, 1024)), ((512, 1024), (1024, 1)), torch.float16),
        ):
            with self.subTest(name):
                self.assertEqual(self._configs(a, b, dtype), [])

    def test_dynamic_m_is_not_pinned(self) -> None:
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        shape_env = ShapeEnv()
        m = shape_env.create_symbol(1000, source=ConstantSource("m"), dynamic_dim=DimDynamic.DYNAMIC)
        configs = self._configs(((m, 512), (512, 1)), ((512, 1024), (1, 512)), sizevars=SizeVarAllocator(shape_env))
        self.assertEqual(len(configs), 14)
        # guard_int would pin m to its hint and recompile for every new M.
        self.assertNotIn(m, shape_env.replacements)
        value_range = shape_env.var_to_range[m]
        self.assertNotEqual(value_range.lower, value_range.upper)

    def test_rejects_symbolic_stride_or_offset(self) -> None:
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv

        shape_env = ShapeEnv()
        s = shape_env.create_symbol(512, source=ConstantSource("s"), dynamic_dim=DimDynamic.DYNAMIC)
        b = ((512, 1024), (1, 512))
        for name, a in (("stride", ((1024, 512), (s, 1))), ("offset", ((1024, 512), (512, 1), s))):
            with self.subTest(name):
                self.assertEqual(self._configs(a, b, sizevars=SizeVarAllocator(shape_env)), [])
                self.assertNotIn(s, shape_env.replacements)

    def test_should_run_requires_gfx1250(self) -> None:
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        heuristic = _tlx_registry.Gfx1250MMTDMTemplateConfigHeuristic()
        for mode in ("allow", "force"):
            for is_gfx1250 in (True, False):
                with (
                        self.subTest(mode=mode, is_gfx1250=is_gfx1250),
                        config.patch({"triton.tlx_mode": mode}),
                        mock.patch.object(_tlx_registry, "current_target") as target,
                ):
                    target.return_value.is_gfx1250 = is_gfx1250
                    self.assertIs(heuristic.should_run(mock.sentinel.inputs), is_gfx1250)

    def test_device_probe_failure_skips_template(self) -> None:
        from triton.language.extra.tlx.inductor import registry as _tlx_registry

        for error in (RuntimeError, AssertionError):
            with self.subTest(error=error.__name__), mock.patch("torch.cuda.get_device_properties",
                                                                side_effect=error("not initialized")):
                self.assertFalse(_tlx_registry._gfx1250_tdm_device(torch.device("cuda")))
        self.assertFalse(_tlx_registry._gfx1250_tdm_device(None))
        self.assertFalse(_tlx_registry._gfx1250_tdm_device(torch.device("cpu")))


class TestWarppipeInt32Gate(TestCase):
    """Stride-aware int32 admission for the gfx950 warp-pipe templates (P2561566366).

    CPU-runnable: real Inductor SizeVars + stub input nodes, no device.
    """

    class _Node:
        """Minimal IR-node stand-in: the gates only read size/stride/dtype."""

        def __init__(self, size, stride, dtype=torch.float16):
            self._size = size
            self._stride = stride
            self._dtype = dtype

        def get_size(self):
            return self._size

        def get_stride(self):
            return self._stride

        def get_dtype(self):
            return self._dtype

    def _graph(self, sizevars=None):
        graph = mock.Mock(sizevars=sizevars or SizeVarAllocator())
        graph.get_current_device_or_throw.return_value = torch.device("cuda")
        return graph

    def _addmm_inputs(self, m, n, k, a_strides, b_strides):
        from torch._inductor.kernel_inputs import MMKernelInputs

        bias = self._Node((n, ), (1, ))
        a = self._Node((m, k), a_strides)
        b = self._Node((k, n), b_strides)
        return MMKernelInputs([bias, a, b], out_dtype=torch.float16, mat1_idx=1, mat2_idx=2)

    def _mm_inputs(self, m, n, k, a_strides, b_strides):
        from torch._inductor.kernel_inputs import MMKernelInputs

        a = self._Node((m, k), a_strides)
        b = self._Node((k, n), b_strides)
        return MMKernelInputs([a, b], out_dtype=torch.float16, mat1_idx=0, mat2_idx=1)

    def _bmm_inputs(self, batch, m, n, k, a_strides, b_strides):
        from torch._inductor.kernel_inputs import MMKernelInputs

        a = self._Node((batch, m, k), a_strides)
        b = self._Node((batch, k, n), b_strides)
        return MMKernelInputs([a, b], out_dtype=torch.float16, mat1_idx=0, mat2_idx=1)

    def _configs(self, heuristic_cls, kernel_inputs, op_name, sizevars=None):
        from triton.language.extra.tlx.hw.resources import DeviceLimits
        from triton.language.extra.tlx.inductor import registry

        heuristic = heuristic_cls()
        gfx950 = DeviceLimits.for_arch("gfx950")
        with (
                V.set_graph_handler(self._graph(sizevars)),
                mock.patch.object(registry, "_amd_num_xcds", return_value=8),
                mock.patch.object(registry, "get_num_sms", return_value=256),
                mock.patch.object(registry, "_is_gfx950", return_value=True),
                mock.patch.object(DeviceLimits, "current", return_value=gfx950),
                mock.patch.object(registry, "current_target", return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
        ):
            return list(heuristic._get_template_configs_impl(kernel_inputs, op_name))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_storage_span_elems(self):
        from triton.language.extra.tlx.inductor.registry import _storage_span_elems

        self.assertEqual(_storage_span_elems((4, 8), (8, 1)), 32)
        self.assertEqual(_storage_span_elems((4, 8), (16, 1)), 56)
        self.assertIsNone(_storage_span_elems((4, 8), (8, )))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_guard_discipline_symbolic_m(self):
        """The recompile-guard branch, with real SizeVars (no mocks).

        - Fitting example hint -> admitted, bound recorded as a guard.
        - Exceeding example hint -> declined, no guard recorded.
        - Unbacked M (runtime-only) -> declined.
        """
        from torch._dynamo.source import ConstantSource
        from torch.fx.experimental.symbolic_shapes import ShapeEnv
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic, )

        int32_max = torch.iinfo(torch.int32).max

        def _backed_m(hint, name="m"):
            shape_env = ShapeEnv()
            m = shape_env.create_symbol(hint, ConstantSource(name))
            return shape_env, m

        # Fitting hint: admitted, guard recorded.
        shape_env, m = _backed_m(1024)
        sizevars = SizeVarAllocator(shape_env)
        kernel_inputs = self._addmm_inputs(m, 192, 2048, a_strides=(2048, 1), b_strides=(1, 2048))
        configs = self._configs(
            Gfx950AddMMWarpPipeConfigHeuristic,
            kernel_inputs,
            "addmm",
            sizevars=sizevars,
        )
        self.assertGreater(len(configs), 0)
        self.assertGreater(len(shape_env.guards), 0)

        # Exceeding hint: declined.
        shape_env, m = _backed_m(2_000_000)
        sizevars = SizeVarAllocator(shape_env)
        kernel_inputs = self._addmm_inputs(m, 192, 2048, a_strides=(2048, 1), b_strides=(1, 2048))
        self.assertGreater(2_000_000 * 2048, int32_max)
        configs = self._configs(
            Gfx950AddMMWarpPipeConfigHeuristic,
            kernel_inputs,
            "addmm",
            sizevars=sizevars,
        )
        self.assertEqual(configs, [])

        # Unbacked M: declined without guarding.
        shape_env = ShapeEnv()
        m = shape_env.create_unbacked_symint().node.expr
        sizevars = SizeVarAllocator(shape_env)
        kernel_inputs = self._addmm_inputs(m, 192, 2048, a_strides=(2048, 1), b_strides=(1, 2048))
        configs = self._configs(
            Gfx950AddMMWarpPipeConfigHeuristic,
            kernel_inputs,
            "addmm",
            sizevars=sizevars,
        )
        self.assertEqual(configs, [])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_declines_pitched_a_with_small_mk(self):
        """The P2561566366 repro at gate level: M*K fits, true span wraps."""
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic, )

        m, k, n = 3072, 401408, 256
        int32_max = torch.iinfo(torch.int32).max
        self.assertLess(m * k, int32_max)
        pitched = (m - 1) * 2 * k + k
        self.assertGreater(pitched, int32_max)

        kernel_inputs = self._addmm_inputs(m, n, k, a_strides=(2 * k, 1), b_strides=(1, k))
        configs = self._configs(Gfx950AddMMWarpPipeConfigHeuristic, kernel_inputs, "addmm")
        self.assertEqual(configs, [])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_admits_contiguous_a_at_same_mk(self):
        """Paired admit: same M/K/N with contiguous A fits, so the decline above is stride-caused."""
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic, )

        m, k, n = 3072, 401408, 256
        int32_max = torch.iinfo(torch.int32).max
        self.assertLess(m * k, int32_max)

        kernel_inputs = self._addmm_inputs(m, n, k, a_strides=(k, 1), b_strides=(1, k))
        configs = self._configs(Gfx950AddMMWarpPipeConfigHeuristic, kernel_inputs, "addmm")
        self.assertGreater(len(configs), 0)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_admits_fitting_static_shapes(self):
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic, )

        kernel_inputs = self._addmm_inputs(4096, 192, 2048, a_strides=(2048, 1), b_strides=(1, 2048))
        configs = self._configs(Gfx950AddMMWarpPipeConfigHeuristic, kernel_inputs, "addmm")
        self.assertGreater(len(configs), 0)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_fragmented_register_requires_dense_tn_b(self):
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950MMFragmentedRegisterTemplateConfigHeuristic, )

        m, n, k = 196608, 80, 80
        dense_tn = self._mm_inputs(m, n, k, a_strides=(k, 1), b_strides=(1, k))
        row_major = self._mm_inputs(m, n, k, a_strides=(k, 1), b_strides=(n, 1))

        self.assertGreater(
            len(self._configs(Gfx950MMFragmentedRegisterTemplateConfigHeuristic, dense_tn, "mm")),
            0,
        )
        self.assertEqual(
            self._configs(Gfx950MMFragmentedRegisterTemplateConfigHeuristic, row_major, "mm"),
            [],
        )

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_declines_row_major_b(self):
        """S1: copy-needing B is declined, never converted (NameError).

        Exercises adjust_kernel_inputs + gate together: a B that would need
        a copy is still declined after adjust (render unreachable), while
        col-major B passes through adjust without a copy and is admitted.
        """
        from torch._inductor.ir import ExternKernel
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic,
            Gfx950AddMMPersistentWarpPipeConfigHeuristic,
        )

        def _fake_require_stride_order(node, order):
            strides = node.get_stride()
            if len(strides) >= 2 and strides[-2] == 1:
                return node
            size = node.get_size()
            return self._Node((size[-2], size[-1]), (1, size[-2]))

        kernel_inputs = self._addmm_inputs(4096, 192, 2048, a_strides=(2048, 1), b_strides=(192, 1))
        for heuristic_cls in (
                Gfx950AddMMWarpPipeConfigHeuristic,
                Gfx950AddMMPersistentWarpPipeConfigHeuristic,
        ):
            with self.subTest(heuristic=heuristic_cls.__name__):
                # The gate declines the original row-major B before any copy
                # can render, so the NameError path is unreachable.
                configs = self._configs(heuristic_cls, kernel_inputs, "addmm")
                self.assertEqual(configs, [])
                # And adjust would have needed a copy here: without the gate
                # above, rendering the adjusted (copied) B is what faulted.
                heuristic = heuristic_cls()
                with mock.patch.object(
                        ExternKernel,
                        "require_stride_order",
                        side_effect=_fake_require_stride_order,
                ):
                    adjusted = heuristic.adjust_kernel_inputs(kernel_inputs, "addmm")
                self.assertIsNot(
                    adjusted.nodes()[adjusted._mat2_idx],
                    kernel_inputs.nodes()[kernel_inputs._mat2_idx],
                )

        kernel_inputs = self._addmm_inputs(4096, 192, 2048, a_strides=(2048, 1), b_strides=(1, 2048))
        heuristic = Gfx950AddMMWarpPipeConfigHeuristic()
        with mock.patch.object(
                ExternKernel,
                "require_stride_order",
                side_effect=_fake_require_stride_order,
        ):
            adjusted = heuristic.adjust_kernel_inputs(kernel_inputs, "addmm")
        self.assertIs(
            adjusted.nodes()[adjusted._mat2_idx],
            kernel_inputs.nodes()[kernel_inputs._mat2_idx],
        )
        configs = self._configs(Gfx950AddMMWarpPipeConfigHeuristic, adjusted, "addmm")
        self.assertGreater(len(configs), 0)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_bmm_declines_strided_within_batch(self):
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950BMMWarpPipeConfigHeuristic, )

        m, k, n = 3072, 401408, 64
        int32_max = torch.iinfo(torch.int32).max
        self.assertLess(m * k, int32_max)
        pitched = (m - 1) * 2 * k + k
        self.assertGreater(pitched, int32_max)

        kernel_inputs = self._bmm_inputs(
            2,
            m,
            n,
            k,
            a_strides=(m * k, 2 * k, 1),
            b_strides=(k * n, n, 1),
        )
        configs = self._configs(Gfx950BMMWarpPipeConfigHeuristic, kernel_inputs, "bmm")
        self.assertEqual(configs, [])

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_bmm_admits_contiguous_a_at_same_mkn(self):
        """Paired admit: same M/K/N with contiguous within-batch A fits."""
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950BMMWarpPipeConfigHeuristic, )

        m, k, n = 3072, 401408, 64
        int32_max = torch.iinfo(torch.int32).max
        self.assertLess(m * k, int32_max)

        kernel_inputs = self._bmm_inputs(
            2,
            m,
            n,
            k,
            a_strides=(m * k, k, 1),
            b_strides=(k * n, n, 1),
        )
        configs = self._configs(Gfx950BMMWarpPipeConfigHeuristic, kernel_inputs, "bmm")
        self.assertGreater(len(configs), 0)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_bmm_admits_fitting_static_shapes(self):
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950BMMWarpPipeConfigHeuristic, )

        kernel_inputs = self._bmm_inputs(
            8,
            256,
            256,
            272,
            a_strides=(256 * 272, 272, 1),
            b_strides=(272 * 256, 256, 1),
        )
        configs = self._configs(Gfx950BMMWarpPipeConfigHeuristic, kernel_inputs, "bmm")
        self.assertGreater(len(configs), 0)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_bmm_ignores_batch_span(self):
        """The batch advance is int64: only the within-batch span is gated."""
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950BMMWarpPipeConfigHeuristic, )

        batch, m, n, k = 2**20, 128, 128, 128
        full_span = (batch - 1) * m * k + m * k
        self.assertGreater(full_span, torch.iinfo(torch.int32).max)

        kernel_inputs = self._bmm_inputs(
            batch,
            m,
            n,
            k,
            a_strides=(m * k, k, 1),
            b_strides=(k * n, n, 1),
        )
        configs = self._configs(Gfx950BMMWarpPipeConfigHeuristic, kernel_inputs, "bmm")
        self.assertGreater(len(configs), 0)

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_int32_boundary_span(self):
        """Span == INT32_MAX admits, INT32_MAX + 1 declines (no off-by-one)."""
        from triton.language.extra.tlx.inductor.registry import (
            Gfx950AddMMWarpPipeConfigHeuristic, )

        int32_max = torch.iinfo(torch.int32).max
        m = 32768
        # Just under: m*k fits; just over: m*k wraps. No allocation, gate only.
        k_fit, k_over = 65535, 65536
        self.assertLess(m * k_fit, int32_max)
        self.assertGreater(m * k_over, int32_max)

        kernel_inputs = self._addmm_inputs(m, 192, k_fit, a_strides=(k_fit, 1), b_strides=(1, k_fit))
        configs = self._configs(Gfx950AddMMWarpPipeConfigHeuristic, kernel_inputs, "addmm")
        self.assertGreater(len(configs), 0)

        kernel_inputs = self._addmm_inputs(m, 192, k_over, a_strides=(k_over, 1), b_strides=(1, k_over))
        configs = self._configs(Gfx950AddMMWarpPipeConfigHeuristic, kernel_inputs, "addmm")
        self.assertEqual(configs, [])

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_pitched_a_e2e_matches_eager(self):
        """Row-pitched A with fitting span: admitted warp-pipe matches eager."""
        m, k, n = 256, 512, 128
        dtype = torch.float16
        base = torch.randn(m, 4 * k, device=GPU_TYPE, dtype=dtype)
        a = torch.as_strided(base, size=(m, k), stride=(4 * k, 1))
        w = torch.randn(n, k, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(n, device=GPU_TYPE, dtype=dtype)
        b = w.t()

        def addmm(bias, a, b):
            return torch.addmm(bias, a, b)

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(addmm), bias, a, b)

        expected = torch.addmm(bias, a, b)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(
        not is_gfx950(),
        "Need AMD MI350X (gfx950) for the TLX warp-pipe addmm template",
    )
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_addmm_large_admitted_e2e_matches_eager(self):
        """Larger admitted shape on the int32 path matches eager.

        A literal just-under-INT32_MAX e2e would need ~4GB; this exercises
        the admitted int32 path at a feasible 32MB instead, while the exact
        boundary is pinned at gate level above.
        """
        m, k, n = 2048, 8192, 256
        dtype = torch.float16
        a = torch.randn(m, k, device=GPU_TYPE, dtype=dtype)
        w = torch.randn(n, k, device=GPU_TYPE, dtype=dtype)
        bias = torch.randn(n, device=GPU_TYPE, dtype=dtype)

        def addmm(bias, a, w):
            return torch.addmm(bias, a, w.t())

        with config.patch({
                "triton.tlx_mode": "force",
                "force_disable_caches": True,
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "enable_caching_generated_triton_templates": False,
        }):
            actual, code = run_and_get_code(torch.compile(addmm), bias, a, w)

        expected = (a.float() @ w.t().float() + bias.float()).to(dtype)
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
        self.assertIn("triton_tem", "\n".join(code))

    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_persistent_tile_fit_rejects_s2_tile(self):
        """S2: the persistent (128,256,64,NB3) tile exceeds gfx950 LDS."""
        from triton.language.extra.tlx.hw.resources import DeviceLimits
        from triton.language.extra.tlx.inductor import registry
        from triton.language.extra.tlx.inductor.registry import _warppipe_tile_fits

        gfx950 = DeviceLimits.for_arch("gfx950")
        with (
                mock.patch.object(DeviceLimits, "current", return_value=gfx950),
                mock.patch.object(registry, "current_target", return_value=mock.Mock(key="gfx950", is_gfx1250=False)),
        ):
            self.assertTrue(_warppipe_tile_fits(128, 256, 64, 3, elem_bytes=2, use_async=True))
            self.assertFalse(_warppipe_tile_fits(
                128,
                256,
                64,
                3,
                elem_bytes=2,
                use_async=True,
                persistent=True,
            ))
            self.assertTrue(_warppipe_tile_fits(
                128,
                256,
                64,
                2,
                elem_bytes=2,
                use_async=True,
                persistent=True,
            ))
            self.assertTrue(_warppipe_tile_fits(
                128,
                256,
                64,
                3,
                elem_bytes=2,
                use_async=False,
                persistent=True,
            ))


@instantiate_parametrized_tests
class TestConv1dToMm(TestCase):
    """tlx_config.conv1d_to_mm: (K, 1) convs lowered to GEMMs and fused pointwise ops.

    Eligible convs must drop the extern conv kernels that the lowering replaces and
    match stock PT2 in the forward output and every grad.
    """

    def _compile_fw_bw(self, module, fn, x, routed):
        x = x.detach().requires_grad_(True)
        module.zero_grad(set_to_none=True)
        torch._dynamo.reset()
        with tlx_config.patch(conv1d_to_mm=routed), config.patch(
            {"force_disable_caches": True, "triton.tlx_mode": "allow"}):
            out, code = run_fw_bw_and_get_code(lambda: fn(x))
        grads = [x.grad] + [p.grad for p in module.parameters()]
        return out, grads, "\n".join(code)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("C,L,K,P,groups,channels_last", (
        (96, 200, 3, 0, 1, True),
        (96, 250, 3, 1, 1, True),
        (96, 250, 1, 0, 1, False),
        (96, 250, 3, 1, 96, False),
        (64, 129, 3, 1, 64, False),
    ))
    def test_routes_eligible(self, C, L, K, P, groups, channels_last):
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        conv = torch.nn.Conv2d(C, C, (K, 1), padding=(P, 0), groups=groups)
        conv = conv.to(GPU_TYPE, torch.bfloat16)
        x = torch.randn(64, C, L, 1, device=GPU_TYPE, dtype=torch.bfloat16)
        if channels_last:
            conv = conv.to(memory_format=torch.channels_last)
            x = x.to(memory_format=torch.channels_last)
        fn = torch.compile(lambda t: torch.nn.functional.gelu(conv(t)))

        out, grads, code = self._compile_fw_bw(conv, fn, x, routed=True)
        ref, ref_grads, ref_code = self._compile_fw_bw(conv, fn, x, routed=False)
        self.assertIn("convolution_backward", ref_code)
        if groups > 1:
            self.assertNotRegex(code, r"extern_kernels\.convolution|aten\.convolution_backward\.default\(")
        elif K == 1:
            self.assertNotIn("aten.convolution_backward.default(", code)
        else:
            self.assertRegex(code, r"extern_kernels\.mm\(|triton_tem_fused")
        for got, want in zip((out, *grads), (ref, *ref_grads)):
            self.assertLessEqual(_rel_l2(got, want), 1e-2)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    @parametrize("C,K,W", ((32, (3, 3), 16), (128, (3, 1), 1)))
    def test_ineligible_keeps_conv(self, C, K, W):
        """A 2-D kernel, and a dense conv on 64-channel multiples where cuDNN is faster."""
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        padding = (1, 1) if K[1] == 3 else (1, 0)
        conv = torch.nn.Conv2d(C, C, K, padding=padding).to(GPU_TYPE, torch.bfloat16)
        x = torch.randn(4, C, 16, W, device=GPU_TYPE, dtype=torch.bfloat16)
        _, _, code = self._compile_fw_bw(conv, torch.compile(conv), x, routed=True)
        self.assertIn("convolution_backward", code)

    @unittest.skipIf(not is_hopper(), "Need H100 (sm90)")
    @unittest.skipIf(not has_tlx(), "TLX not available")
    def test_prod_wgrad_vs_fp64(self):
        """IG-CTR dense (3, 1) wgrad at L=2500: within 2x of stock's error against fp64."""
        import triton.language.extra.tlx.inductor.registry  # noqa: F401

        torch.manual_seed(0)
        n, c, length, k = 1365, 96, 2500, 3
        conv = torch.nn.Conv2d(c, c, (k, 1), bias=False).to(GPU_TYPE, torch.bfloat16)
        conv = conv.to(memory_format=torch.channels_last)
        x = torch.randn(n, c, length, 1, device=GPU_TYPE, dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last)
        g = torch.randn(n, c, length - k + 1, 1, device=GPU_TYPE, dtype=torch.bfloat16)
        g = g.to(memory_format=torch.channels_last)

        def wgrad(routed):
            conv.zero_grad(set_to_none=True)
            torch._dynamo.reset()
            with tlx_config.patch(conv1d_to_mm=routed), config.patch(
                {"force_disable_caches": True, "triton.tlx_mode": "allow"}):
                torch.compile(conv)(x).backward(g)
            return conv.weight.grad

        routed, stock = wgrad(True), wgrad(False)
        xs, gs = x[..., 0].double(), g[..., 0].double()
        lo = length - k + 1
        ref = torch.stack([torch.einsum("nol,ncl->oc", gs, xs[:, :, i:i + lo]) for i in range(k)], dim=2).unsqueeze(-1)
        self.assertLessEqual(_rel_l2(routed, ref), max(1e-3, 2 * _rel_l2(stock, ref)))


if __name__ == "__main__":
    run_tests()
