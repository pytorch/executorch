# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import types
import unittest
from typing import Callable, Dict, List, Optional, Tuple

import executorch.backends.vulkan.utils as vk_utils

import torch
from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
    VulkanPartitioner,
    VulkanSupportedOperators,
)
from executorch.backends.vulkan.serialization.vulkan_graph_serialize import (
    extract_vk_flatbuffer,
    flatbuffer_to_vk_graph,
)
from executorch.backends.webgpu.partitioner import WebGPUPartitioner
from executorch.backends.webgpu.partitioner.partitioner import (
    _KEPT_EDGE_OPS,
    _WEBGPU_OP_FEATURES,
    _WEBGPU_SKIP_FUSION_PATTERNS,
)
from executorch.backends.webgpu.test.ops.test_bool_reduce import (
    AnyDimModule,
    bool_pattern,
    BoolSumModule,
)
from executorch.backends.webgpu.test.ops.test_conv_transpose1d import (
    CLAMP_CONFIGS as CONV_TRANSPOSE1D_CLAMP_CONFIGS,
    CONFIGS as CONV_TRANSPOSE1D_CONFIGS,
    ConvTranspose1dModule,
)
from executorch.backends.webgpu.test.ops.test_elu_silu import (
    EluModule,
    SiluCondModule,
    SiluModule,
    SiluMulModule,
)
from executorch.backends.webgpu.test.ops.test_erf import ErfGeluModule, ErfModule
from executorch.backends.webgpu.test.ops.test_mul import MulScalarModule
from executorch.backends.webgpu.test.tester import Partition, ToEdgeTransformAndLower
from executorch.exir import (
    EdgeCompileConfig,
    ExecutorchProgramManager,
    to_edge,
    to_edge_transform_and_lower,
)
from executorch.exir.backend.partitioner import Partitioner, PartitionResult
from executorch.exir.backend.utils import get_non_lowered_nodes
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.lowered_backend_module import get_lowered_submodules
from torch.export import ExportedProgram


class AddModule(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


class HardsigmoidModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.hardsigmoid(x)


class CondModule(torch.nn.Module):
    """Runs `op` in one branch of a torch.cond."""

    def __init__(self, op: Callable[[torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self.op = op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cond(
            x.sum() > 0, lambda x: self.op(x), lambda x: self.op(x + 1.0), (x,)
        )


class ConvReluModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(4, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


class ArangeModule(torch.nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.arange(0, 8, 1, dtype=self.dtype).to(x.dtype)


class DynamicArangeModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.arange(0, x.shape[0], 1, dtype=torch.float32)


class DynamicStartArangeModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.arange(64 - x.shape[0], 64, 1, dtype=torch.float32)


class LeakyReluModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.leaky_relu(x, 0.1) + x


class SplitModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = torch.split(x, [3, 5], dim=-1)
        return a.sum(-1, keepdim=True) + b


class DivBySizeModule(torch.nn.Module):
    """x / x.shape[-1]: the SymInt divisor becomes scalar_tensor(sym_size)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / x.shape[-1]


class ElementwiseModule(torch.nn.Module):
    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


# Modules that WebGPU delegates in fp32 and the Vulkan registry also advertises
# in fp16: the function, an input shape, and the op WebGPU takes for an fp32
# input. hardsigmoid, hardswish, upsample_nearest2d and pixel_shuffle are also
# kept whole by the Vulkan partitioner.
_FP16_MODULES: Dict[
    str, Tuple[Callable[[torch.Tensor], torch.Tensor], Tuple[int, ...], object]
] = {
    "abs": (torch.abs, (4, 8), exir_ops.edge.aten.abs.default),
    "clamp": (
        lambda x: torch.clamp(x, -1.0, 1.0),
        (4, 8),
        exir_ops.edge.aten.clamp.default,
    ),
    "cos": (torch.cos, (4, 8), exir_ops.edge.aten.cos.default),
    "exp": (torch.exp, (4, 8), exir_ops.edge.aten.exp.default),
    "gelu": (torch.nn.functional.gelu, (4, 8), exir_ops.edge.aten.gelu.default),
    "hardsigmoid": (
        torch.nn.functional.hardsigmoid,
        (4, 8),
        exir_ops.edge.aten.hardsigmoid.default,
    ),
    "hardswish": (
        torch.nn.functional.hardswish,
        (4, 8),
        exir_ops.edge.aten.hardswish.default,
    ),
    "hardtanh": (
        torch.nn.functional.hardtanh,
        (4, 8),
        exir_ops.edge.aten.hardtanh.default,
    ),
    "leaky_relu": (
        torch.nn.functional.leaky_relu,
        (4, 8),
        exir_ops.edge.aten.leaky_relu.default,
    ),
    "neg": (torch.neg, (4, 8), exir_ops.edge.aten.neg.default),
    "pow": (lambda x: torch.pow(x, 2.0), (4, 8), exir_ops.edge.aten.pow.Tensor_Scalar),
    "relu": (torch.relu, (4, 8), exir_ops.edge.aten.relu.default),
    "round": (torch.round, (4, 8), exir_ops.edge.aten.round.default),
    "rsqrt": (torch.rsqrt, (4, 8), exir_ops.edge.aten.rsqrt.default),
    "sigmoid": (torch.sigmoid, (4, 8), exir_ops.edge.aten.sigmoid.default),
    "sin": (torch.sin, (4, 8), exir_ops.edge.aten.sin.default),
    "sqrt": (torch.sqrt, (4, 8), exir_ops.edge.aten.sqrt.default),
    "tanh": (torch.tanh, (4, 8), exir_ops.edge.aten.tanh.default),
    "upsample_nearest2d": (
        lambda x: torch.nn.functional.interpolate(x, scale_factor=2.0, mode="nearest"),
        (1, 4, 4, 4),
        exir_ops.edge.aten.upsample_nearest2d.vec,
    ),
    "upsample_bilinear2d": (
        lambda x: torch.nn.functional.interpolate(x, scale_factor=2.0, mode="bilinear"),
        (1, 4, 4, 4),
        exir_ops.edge.aten.upsample_bilinear2d.vec,
    ),
    "pixel_shuffle": (
        lambda x: torch.nn.functional.pixel_shuffle(x, 2),
        (1, 4, 4, 4),
        exir_ops.edge.aten.pixel_shuffle.default,
    ),
    "add": (lambda x: x + x, (4, 8), exir_ops.edge.aten.add.Tensor),
    "mm": (lambda x: x @ x.t(), (4, 8), exir_ops.edge.aten.mm.default),
    "layer_norm": (
        lambda x: torch.nn.functional.layer_norm(x, (8,)),
        (4, 8),
        exir_ops.edge.aten.native_layer_norm.default,
    ),
}


class TestWebGPUPartitioner(unittest.TestCase):
    def _export_add(self) -> ExportedProgram:
        return torch.export.export(
            AddModule(),
            (torch.ones(2, 3), torch.full((2, 3), 2.0)),
        )

    def _partition(self, partitioner: Partitioner) -> PartitionResult:
        return partitioner.partition(to_edge(self._export_add()).exported_program())

    def _lower(self, partitioner: Partitioner) -> ExecutorchProgramManager:
        return to_edge_transform_and_lower(
            self._export_add(), partitioner=[partitioner]
        ).to_executorch()

    def _delegate_ids(self, program: ExecutorchProgramManager) -> List[str]:
        return [
            delegate.id
            for plan in program.executorch_program.execution_plan
            for delegate in plan.delegates
        ]

    def _assert_same_partitioning(
        self,
        webgpu_partitioner: WebGPUPartitioner,
        vulkan_partitioner: VulkanPartitioner,
    ) -> PartitionResult:
        webgpu_result = self._partition(webgpu_partitioner)
        vulkan_result = self._partition(vulkan_partitioner)
        self.assertEqual(webgpu_result.partition_tags, vulkan_result.partition_tags)
        return webgpu_result

    def test_lowers_identically_with_vulkan_backend_id(self) -> None:
        webgpu_program = self._lower(WebGPUPartitioner())
        vulkan_program = self._lower(
            VulkanPartitioner(
                compile_options={"skip_fusion_patterns": _WEBGPU_SKIP_FUSION_PATTERNS}
            )
        )

        self.assertEqual(webgpu_program.buffer, vulkan_program.buffer)
        self.assertEqual(self._delegate_ids(webgpu_program), ["VulkanBackend"])

    def test_fuses_conv_activation_into_conv_with_clamp(self) -> None:
        # The WebGPU runtime implements conv_with_clamp, not conv2d.with_epilogue.
        edge = to_edge_transform_and_lower(
            torch.export.export(ConvReluModule(), (torch.randn(1, 4, 8, 8),)),
            partitioner=[WebGPUPartitioner()],
        )
        ops = [
            op.name
            for _, module in edge.exported_program().graph_module.named_children()
            for op in flatbuffer_to_vk_graph(
                extract_vk_flatbuffer(module.processed_bytes)
            ).chain
        ]
        self.assertIn("et_vk.conv_with_clamp.default", ops)
        self.assertNotIn("et_vk.conv2d.with_epilogue", ops)

    def test_forwards_compile_options(self) -> None:
        compile_options = {"skip_bool_tensors": True}
        expected_options = compile_options.copy()

        result = self._assert_same_partitioning(
            WebGPUPartitioner(compile_options=compile_options),
            VulkanPartitioner(
                compile_options={
                    **compile_options,
                    "skip_fusion_patterns": _WEBGPU_SKIP_FUSION_PATTERNS,
                }
            ),
        )

        self.assertGreater(len(result.partition_tags), 0)
        self.assertEqual(compile_options, expected_options)
        for spec in result.partition_tags.values():
            self.assertEqual(spec.backend_id, "VulkanBackend")
            self.assertIn(
                "skip_bool_tensors", [item.key for item in spec.compile_specs]
            )

    def test_forwards_operator_blocklist(self) -> None:
        operator_blocklist = [exir_ops.edge.aten.add.Tensor]
        expected_blocklist = operator_blocklist.copy()
        self.assertGreater(len(self._partition(WebGPUPartitioner()).partition_tags), 0)

        result = self._assert_same_partitioning(
            WebGPUPartitioner(operator_blocklist=operator_blocklist),
            VulkanPartitioner(operator_blocklist=operator_blocklist),
        )

        self.assertEqual(result.partition_tags, {})
        self.assertEqual(operator_blocklist, expected_blocklist)

    def test_forwards_operator_allowlist(self) -> None:
        operator_allowlist = [exir_ops.edge.aten.mul.Tensor]
        expected_allowlist = operator_allowlist.copy()
        self.assertGreater(len(self._partition(WebGPUPartitioner()).partition_tags), 0)

        result = self._assert_same_partitioning(
            WebGPUPartitioner(operator_allowlist=operator_allowlist),
            VulkanPartitioner(operator_allowlist=operator_allowlist),
        )

        self.assertEqual(result.partition_tags, {})
        self.assertEqual(operator_allowlist, expected_allowlist)

    def test_forwards_nn_module_blocklist(self) -> None:
        nn_module_blocklist = ["AddModule"]
        expected_blocklist = nn_module_blocklist.copy()
        self.assertGreater(len(self._partition(WebGPUPartitioner()).partition_tags), 0)

        result = self._assert_same_partitioning(
            WebGPUPartitioner(nn_module_blocklist=nn_module_blocklist),
            VulkanPartitioner(nn_module_blocklist=nn_module_blocklist),
        )

        self.assertEqual(result.partition_tags, {})
        self.assertEqual(nn_module_blocklist, expected_blocklist)

    def test_forwards_nn_module_allowlist(self) -> None:
        nn_module_allowlist = ["DoesNotMatch"]
        expected_allowlist = nn_module_allowlist.copy()
        self.assertGreater(len(self._partition(WebGPUPartitioner()).partition_tags), 0)

        result = self._assert_same_partitioning(
            WebGPUPartitioner(nn_module_allowlist=nn_module_allowlist),
            VulkanPartitioner(nn_module_allowlist=nn_module_allowlist),
        )

        self.assertEqual(result.partition_tags, {})
        self.assertEqual(nn_module_allowlist, expected_allowlist)

    def test_forwards_ops_to_not_decompose(self) -> None:
        exported_program = self._export_add()
        webgpu_ops, webgpu_filter = WebGPUPartitioner().ops_to_not_decompose(
            exported_program
        )
        vulkan_ops, vulkan_filter = VulkanPartitioner().ops_to_not_decompose(
            exported_program
        )

        self.assertEqual(webgpu_ops, vulkan_ops + [torch.ops.aten.silu.default])
        self.assertIsNotNone(webgpu_filter)
        self.assertIsNotNone(vulkan_filter)
        assert webgpu_filter is not None
        assert vulkan_filter is not None
        node = next(
            node
            for node in exported_program.graph_module.graph.nodes
            if node.op == "call_function"
        )
        self.assertEqual(webgpu_filter(node), vulkan_filter(node))

    def test_hardsigmoid_stays_one_op_through_lowering(self) -> None:
        # ops_to_not_decompose keeps hardsigmoid whole; decomposed, it becomes
        # add/clamp/div and the backend's own kernel is never used.
        exported_program = torch.export.export(
            HardsigmoidModule(), (torch.linspace(-6.0, 6.0, 32).reshape(4, 8),)
        )
        partitioners: List[Partitioner] = [VulkanPartitioner(), WebGPUPartitioner()]
        for partitioner in partitioners:
            with self.subTest(partitioner=type(partitioner).__name__):
                graph_module = (
                    to_edge_transform_and_lower(
                        exported_program, partitioner=[partitioner]
                    )
                    .exported_program()
                    .graph_module
                )
                lowered = [
                    module
                    for _, module in graph_module.named_children()
                    if hasattr(module, "original_module")
                ]
                self.assertEqual(len(lowered), 1)
                delegated_ops = [
                    node.target.__name__
                    for node in lowered[0].original_module.graph.nodes
                    if node.op == "call_function"
                ]
                self.assertEqual(delegated_ops, ["aten.hardsigmoid.default"])

    def test_declined_preserved_op_is_decomposed(self) -> None:
        # A preserved op the partitioner then declines is decomposed instead of
        # kept whole, so the export does not fail on a node no backend takes.
        exported_program = torch.export.export(
            HardsigmoidModule(), (torch.linspace(-6.0, 6.0, 32).reshape(4, 8),)
        )
        hardsigmoid = exir_ops.edge.aten.hardsigmoid.default
        partitioners: List[Partitioner] = [
            VulkanPartitioner(operator_blocklist={hardsigmoid}),
            WebGPUPartitioner(operator_allowlist=[exir_ops.edge.aten.add.Tensor]),
        ]
        for partitioner in partitioners:
            with self.subTest(partitioner=type(partitioner).__name__):
                graph_module = (
                    to_edge_transform_and_lower(
                        exported_program, partitioner=[partitioner]
                    )
                    .exported_program()
                    .graph_module
                )
                graphs = [graph_module.graph] + [
                    module.original_module.graph
                    for _, module in graph_module.named_children()
                    if hasattr(module, "original_module")
                ]
                ops = [
                    getattr(node.target, "__name__", str(node.target))
                    for graph in graphs
                    for node in graph.nodes
                    if node.op == "call_function"
                ]
                self.assertNotIn("aten.hardsigmoid.default", ops)

    def test_preserved_op_on_constant_data_is_decomposed(self) -> None:
        # partition() drops a partition that reads only scalar constants, so a
        # preserved op whose input is computed from them must decompose, or the
        # export fails on it. fmod runs on the CPU, so nothing else gives the
        # partition an input. upsample_nearest2d has no decomposition: it stays,
        # undelegated.
        ops = {
            "hardsigmoid": torch.nn.functional.hardsigmoid,
            "hardswish": torch.nn.functional.hardswish,
            "silu": torch.nn.functional.silu,
            "pixel_shuffle": lambda x: torch.nn.functional.pixel_shuffle(x, 2),
            "upsample_nearest2d": lambda x: torch.nn.functional.interpolate(
                x, scale_factor=2.0, mode="nearest"
            ),
        }
        for name, op in ops.items():
            exported_program = torch.export.export(
                ElementwiseModule(
                    lambda x, op=op: (op(torch.full((1, 4, 2, 2), 0.5) / 3), x.fmod(x))
                ),
                (torch.randn(4),),
            )
            partitioners: List[Partitioner] = [VulkanPartitioner(), WebGPUPartitioner()]
            for partitioner in partitioners:
                with self.subTest(op=name, partitioner=type(partitioner).__name__):
                    edge = to_edge_transform_and_lower(
                        exported_program, partitioner=[partitioner]
                    )
                    targets = [
                        getattr(node.target, "__name__", str(node.target))
                        for module in edge.exported_program().graph_module.modules()
                        if isinstance(module, torch.fx.GraphModule)
                        for node in module.graph.nodes
                    ]
                    self.assertEqual(
                        any(name in target for target in targets),
                        name == "upsample_nearest2d",
                    )

    def test_preserved_op_on_a_dynamic_size_is_decomposed(self) -> None:
        # Here the input's size reaches the op but its data does not. The CPU
        # also needs the size (for randn), so the partition reads a symbolic int
        # and scalar constants, and is dropped like one that reads only those.
        exported_program = torch.export.export(
            ElementwiseModule(
                lambda x: (
                    torch.nn.functional.hardsigmoid(
                        torch.full((x.shape[0], 4), 0.5) / 3
                    ),
                    torch.randn((x.shape[0], 4)),
                )
            ),
            (torch.randn(3, 4),),
            dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=8)},),
        )
        partitioners: List[Partitioner] = [VulkanPartitioner(), WebGPUPartitioner()]
        for partitioner in partitioners:
            with self.subTest(partitioner=type(partitioner).__name__):
                edge = to_edge_transform_and_lower(
                    exported_program, partitioner=[partitioner]
                )
                targets = [node.target for node in edge.exported_program().graph.nodes]
                self.assertNotIn(exir_ops.edge.aten.hardsigmoid.default, targets)

    def test_preserved_op_on_tensor_data_stays_whole(self) -> None:
        # The other direction of the tests above: a buffer, or an input that
        # arrives through an op with several outputs, is not a scalar constant.
        # The torch.cond returns an int next to its tensor.
        class BufferModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("table", torch.randn(4))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.fmod(x, torch.nn.functional.hardsigmoid(self.table / 3))

        modules = {
            "buffer": BufferModule(),
            "split": ElementwiseModule(
                lambda x: torch.nn.functional.hardsigmoid(x.split(2, 1)[0])
            ),
            "cond": ElementwiseModule(
                lambda x: torch.nn.functional.hardsigmoid(
                    torch.cond(
                        x.sum() > 0, lambda x: (x + 1, 3), lambda x: (x - 1, 4), (x,)
                    )[0]
                )
            ),
        }
        for name, module in modules.items():
            exported_program = torch.export.export(module, (torch.randn(3, 4),))
            partitioners: List[Partitioner] = [VulkanPartitioner(), WebGPUPartitioner()]
            for partitioner in partitioners:
                with self.subTest(input=name, partitioner=type(partitioner).__name__):
                    edge = to_edge_transform_and_lower(
                        exported_program, partitioner=[partitioner]
                    )
                    delegated_ops = [
                        getattr(node.target, "__name__", str(node.target))
                        for _, lowered in (
                            edge.exported_program().graph_module.named_children()
                        )
                        if hasattr(lowered, "original_module")
                        for node in lowered.original_module.graph.nodes
                    ]
                    self.assertIn("aten.hardsigmoid.default", delegated_ops)

    def test_declined_op_without_decomposition_stays_on_cpu(self) -> None:
        # upsample_nearest2d stays whole whatever the partitioner answers, so a
        # declined one must not fail the check for leftover preserved ops.
        upsample = exir_ops.edge.aten.upsample_nearest2d.vec
        exported_program = torch.export.export(
            ElementwiseModule(
                lambda x: torch.nn.functional.interpolate(
                    x, scale_factor=2.0, mode="nearest"
                )
            ),
            (torch.randn(1, 4, 4, 4),),
        )
        partitioners: List[Partitioner] = [
            VulkanPartitioner(operator_blocklist={upsample}),
            WebGPUPartitioner(operator_blocklist=[upsample]),
        ]
        for partitioner in partitioners:
            with self.subTest(partitioner=type(partitioner).__name__):
                edge = to_edge_transform_and_lower(
                    exported_program, partitioner=[partitioner]
                )
                targets = [node.target for node in edge.exported_program().graph.nodes]
                self.assertIn(upsample, targets)

    def test_preserved_op_in_cond_branch_is_decomposed(self) -> None:
        # Only the top-level graph is partitioned, so a preserved op in a
        # torch.cond branch must decompose, or the export fails on it.
        # upsample_nearest2d has no decomposition: it stays, undelegated.
        ops = {
            "hardsigmoid": torch.nn.functional.hardsigmoid,
            "hardswish": torch.nn.functional.hardswish,
            "pixel_shuffle": lambda x: torch.nn.functional.pixel_shuffle(x, 2),
            "upsample_nearest2d": lambda x: torch.nn.functional.interpolate(
                x, scale_factor=2.0, mode="nearest"
            ),
        }
        for name, op in ops.items():
            exported_program = torch.export.export(
                CondModule(op), (torch.randn(1, 4, 4, 4),)
            )
            partitioners: List[Partitioner] = [VulkanPartitioner(), WebGPUPartitioner()]
            for partitioner in partitioners:
                with self.subTest(op=name, partitioner=type(partitioner).__name__):
                    edge = to_edge_transform_and_lower(
                        exported_program, partitioner=[partitioner]
                    )
                    targets = [
                        getattr(node.target, "__name__", str(node.target))
                        for module in edge.exported_program().graph_module.modules()
                        if isinstance(module, torch.fx.GraphModule)
                        for node in module.graph.nodes
                    ]
                    self.assertEqual(
                        any(name in target for target in targets),
                        name == "upsample_nearest2d",
                    )

    def test_webgpu_tester_defaults_to_webgpu_partitioner(self) -> None:
        self.assertIsInstance(Partition().partitioner, WebGPUPartitioner)
        self.assertTrue(
            all(
                isinstance(partitioner, WebGPUPartitioner)
                for partitioner in ToEdgeTransformAndLower().partitioners
            )
        )

    def _arange_is_delegated(
        self,
        partitioner: Partitioner,
        module: torch.nn.Module,
        example_input: torch.Tensor,
        dynamic_shapes: object = None,
    ) -> bool:
        exported_program = torch.export.export(
            module, (example_input,), dynamic_shapes=dynamic_shapes
        )
        result = partitioner.partition(to_edge(exported_program).exported_program())
        (node,) = [
            node
            for node in result.tagged_exported_program.graph.nodes
            if node.target == exir_ops.edge.aten.arange.start_step
        ]
        return "delegation_tag" in node.meta

    def test_arange_supported_forms_are_delegated(self) -> None:
        for dtype in (torch.float32, torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                self.assertTrue(
                    self._arange_is_delegated(
                        WebGPUPartitioner(), ArangeModule(dtype), torch.zeros(8)
                    )
                )
        with self.subTest(case="dynamic_end"):
            self.assertTrue(
                self._arange_is_delegated(
                    WebGPUPartitioner({"require_dynamic_shapes": True}),
                    DynamicArangeModule(),
                    torch.zeros(8),
                    {"x": {0: torch.export.Dim("n", min=2, max=64)}},
                )
            )

    def test_fp16_nodes_stay_on_cpu(self) -> None:
        # The WebGPU runtime takes no fp16 host tensor and no WebGPU kernel
        # converts fp16, so WebGPU takes no node with an fp16 tensor, while
        # Vulkan does. Ops the Vulkan partitioner keeps whole decompose instead.
        for name, (fn, shape, target) in _FP16_MODULES.items():
            with self.subTest(op=name):
                module = ElementwiseModule(fn)
                fp32 = torch.linspace(0.5, 4.0, torch.Size(shape).numel()).reshape(
                    shape
                )
                fp16 = fp32.to(torch.float16)
                self.assertIn(
                    target,
                    self._targets(
                        self._delegated_nodes(WebGPUPartitioner(), module, fp32)
                    ),
                )
                self.assertEqual(
                    self._fp16_nodes(
                        self._delegated_nodes(WebGPUPartitioner(), module, fp16)
                    ),
                    [],
                )
                self.assertNotEqual(
                    self._fp16_nodes(
                        self._delegated_nodes(VulkanPartitioner(), module, fp16)
                    ),
                    [],
                )

    def test_int32_clamp_stays_on_cpu(self) -> None:
        # The WebGPU clamp kernel is fp32-only; Vulkan also clamps int32.
        module = ElementwiseModule(lambda x: torch.clamp(x, -3, 3))
        x = torch.arange(-16, 16, dtype=torch.int32).reshape(4, 8)
        clamp = exir_ops.edge.aten.clamp.default
        self.assertNotIn(
            clamp, self._targets(self._delegated_nodes(WebGPUPartitioner(), module, x))
        )
        self.assertIn(
            clamp, self._targets(self._delegated_nodes(VulkanPartitioner(), module, x))
        )

    def test_copies_and_permutes_follow_the_webgpu_kernels(self) -> None:
        # The WebGPU copy kernels copy within one dtype and convert int32 or
        # bool to fp32 and fp32 to int32 (int64 runs as int32); Vulkan also
        # converts fp16 <-> fp32. The WebGPU permute moves 4-byte elements
        # only; Vulkan permutes any dtype. No fp16 node is delegated at all.
        copy = exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        permute = exir_ops.edge.aten.permute_copy.default
        to_fp32 = lambda x: x.to(torch.float32)  # noqa: E731
        transpose = lambda x: x.permute(1, 0)  # noqa: E731
        channels_last = lambda x: x.to(memory_format=torch.channels_last)  # noqa: E731
        cases = {
            "fp16_to_fp32": (to_fp32, torch.float16, (4, 8), copy, False),
            "fp32_to_fp16": (
                lambda x: x.to(torch.float16),
                torch.float32,
                (4, 8),
                copy,
                False,
            ),
            "int32_to_fp32": (to_fp32, torch.int32, (4, 8), copy, True),
            "int64_to_fp32": (to_fp32, torch.int64, (4, 8), copy, True),
            "bool_to_fp32": (to_fp32, torch.bool, (4, 8), copy, True),
            "fp32_to_int32": (
                lambda x: x.to(torch.int32),
                torch.float32,
                (4, 8),
                copy,
                True,
            ),
            "fp32_dim_order": (channels_last, torch.float32, (1, 4, 2, 3), copy, True),
            "fp16_dim_order": (channels_last, torch.float16, (1, 4, 2, 3), copy, False),
            "bool_dim_order": (channels_last, torch.bool, (1, 4, 2, 3), copy, True),
            "permute_fp32": (transpose, torch.float32, (4, 8), permute, True),
            "permute_int64": (transpose, torch.int64, (4, 8), permute, True),
            "permute_fp16": (transpose, torch.float16, (4, 8), permute, False),
            "permute_bool": (transpose, torch.bool, (4, 8), permute, False),
        }
        for name, (fn, dtype, shape, target, webgpu_takes_it) in cases.items():
            with self.subTest(case=name):
                module = ElementwiseModule(fn)
                x = (torch.arange(torch.Size(shape).numel()) % 3).reshape(shape)
                x = x.to(dtype)
                self.assertEqual(
                    target
                    in self._targets(
                        self._delegated_nodes(WebGPUPartitioner(), module, x)
                    ),
                    webgpu_takes_it,
                )
                self.assertIn(
                    target,
                    self._targets(
                        self._delegated_nodes(VulkanPartitioner(), module, x)
                    ),
                )

    def test_to_copy_follows_the_webgpu_kernels(self) -> None:
        # Without dim order ops, a conversion is an aten._to_copy.
        config = EdgeCompileConfig(_skip_dim_order=True)
        copy = exir_ops.edge.aten._to_copy.default
        for dtype, webgpu_takes_it in (
            (torch.int32, True),
            (torch.float16, False),
        ):
            with self.subTest(dtype=dtype):
                module = ElementwiseModule(lambda x: x.to(torch.float32))
                x = torch.arange(32).reshape(4, 8).to(dtype)
                self.assertEqual(
                    copy
                    in self._targets(
                        self._delegated_nodes(WebGPUPartitioner(), module, x, config)
                    ),
                    webgpu_takes_it,
                )

    def test_permute_check_takes_4_byte_elements_only(self) -> None:
        # aten.permute shares the permute_copy check; edge lowering produces
        # permute_copy, so check it on such a node.
        check = _WEBGPU_OP_FEATURES[
            exir_ops.edge.aten.permute.default
        ].are_node_inputs_supported_fn
        for dtype, supported in (
            (torch.float32, True),
            (torch.int32, True),
            (torch.float16, False),
            (torch.bool, False),
        ):
            with self.subTest(dtype=dtype):
                ep = to_edge(
                    torch.export.export(
                        ElementwiseModule(lambda x: x.permute(1, 0)),
                        (torch.zeros(4, 8, dtype=dtype),),
                    )
                ).exported_program()
                (node,) = [
                    n
                    for n in ep.graph.nodes
                    if n.target == exir_ops.edge.aten.permute_copy.default
                ]
                self.assertEqual(check(node), supported)

    def test_fusion_pattern_with_an_unsupported_dtype_stays_whole_on_cpu(
        self,
    ) -> None:
        # A fused pattern is not split: if any of its tensors has an
        # unsupported dtype, even its nodes without one stay on CPU.
        module = ElementwiseModule(lambda x: ((x * 2.0).half() + 1.0))
        ep = to_edge(
            torch.export.export(module, (torch.ones(4, 8),))
        ).exported_program()
        nodes = [n for n in ep.graph.nodes if n.op == "call_function"]
        (mul,) = [n for n in nodes if n.target == exir_ops.edge.aten.mul.Tensor]
        match = types.SimpleNamespace(all_nodes=nodes)
        for unsupported_dtypes, supported in ((None, True), ({torch.float16}, False)):
            with self.subTest(unsupported_dtypes=unsupported_dtypes):
                support = VulkanSupportedOperators(
                    vk_utils.DEFAULT_TEXTURE_LIMITS,
                    vk_utils.DEFAULT_BUFFER_LIMIT,
                    fusable_subgraphs=[match],
                    unsupported_dtypes=unsupported_dtypes,
                )
                self.assertEqual(support.is_node_supported({}, mul), supported)

    def test_every_kept_op_has_an_edge_form(self) -> None:
        # ops_to_not_decompose looks up the WebGPU support of the ops it keeps
        # by their edge form, so each kept op needs one.
        ops, _ = WebGPUPartitioner().ops_to_not_decompose(self._export_add())
        self.assertLessEqual(set(ops), set(_KEPT_EDGE_OPS))

    def _delegated_nodes(
        self,
        partitioner: Partitioner,
        module: torch.nn.Module,
        x: torch.Tensor,
        compile_config: Optional[EdgeCompileConfig] = None,
    ) -> List[torch.fx.Node]:
        exported_program = torch.export.export(module, (x,))
        edge = to_edge_transform_and_lower(
            exported_program,
            partitioner=[partitioner],
            compile_config=compile_config,
        )
        return [
            node
            for _, lowered, _ in get_lowered_submodules(
                edge.exported_program().graph_module
            )
            for node in lowered.original_module.graph.nodes
            if node.op == "call_function"
        ]

    def _fp16_nodes(self, nodes: List[torch.fx.Node]) -> List[str]:
        """The nodes that read or write an fp16 tensor."""
        return [
            str(node.target)
            for node in nodes
            if any(
                isinstance(arg.meta.get("val"), torch.Tensor)
                and arg.meta["val"].dtype == torch.float16
                for arg in [node, *node.all_input_nodes]
            )
        ]

    def test_arange_unsupported_forms_stay_on_cpu(self) -> None:
        # Vulkan implements fp16 and SymInt-started arange; the WebGPU kernel does
        # not, so WebGPU must leave them on CPU rather than fail at delegate init.
        cases = {
            "fp16": (
                ArangeModule(torch.float16),
                torch.zeros(8, dtype=torch.float16),
                None,
            ),
            "dynamic_start": (
                DynamicStartArangeModule(),
                torch.zeros(8),
                {"x": {0: torch.export.Dim("n", min=2, max=64)}},
            ),
        }
        for name, (module, example_input, dynamic_shapes) in cases.items():
            with self.subTest(case=name):
                self.assertFalse(
                    self._arange_is_delegated(
                        WebGPUPartitioner(), module, example_input, dynamic_shapes
                    )
                )
                self.assertTrue(
                    self._arange_is_delegated(
                        VulkanPartitioner(), module, example_input, dynamic_shapes
                    )
                )

    def test_ops_without_a_webgpu_resize_hook_stay_static(self) -> None:
        # The Vulkan registry marks these resizable; their WebGPU kernels are
        # not, so only static-shaped nodes are delegated, and none with
        # require_dynamic_shapes.
        cases = {
            "leaky_relu": (LeakyReluModule(), exir_ops.edge.aten.leaky_relu.default),
        }
        dynamic = {"x": {0: torch.export.Dim("n", min=2, max=16)}}
        x = torch.randn(4, 8)
        for name, (module, target) in cases.items():
            for label, options, dynamic_shapes, delegated in (
                ("static", None, None, True),
                ("dynamic", None, dynamic, False),
                (
                    "require_dynamic_shapes",
                    {"require_dynamic_shapes": True},
                    None,
                    False,
                ),
            ):
                with self.subTest(case=name, mode=label):
                    non_lowered, in_delegate = self._lower_split(
                        WebGPUPartitioner(options), module, (x,), dynamic_shapes
                    )
                    self.assertEqual(target in in_delegate, delegated)
                    self.assertEqual(
                        target in self._targets(non_lowered), not delegated
                    )

    def test_split_with_sizes_is_delegated_with_dynamic_shapes(self) -> None:
        # The kernel resizes every output from the live input; only the split
        # dim itself must stay static.
        target = exir_ops.edge.aten.split_with_sizes_copy.default
        dynamic = {"x": {0: torch.export.Dim("n", min=2, max=16)}}
        for label, options, dynamic_shapes in (
            ("static", None, None),
            ("dynamic", None, dynamic),
            ("require_dynamic_shapes", {"require_dynamic_shapes": True}, None),
        ):
            with self.subTest(mode=label):
                non_lowered, in_delegate = self._lower_split(
                    WebGPUPartitioner(options),
                    SplitModule(),
                    (torch.randn(4, 8),),
                    dynamic_shapes,
                )
                self.assertIn(target, in_delegate)
                self.assertNotIn(target, self._targets(non_lowered))

    def test_scalar_tensor_of_a_symint_is_delegated(self) -> None:
        non_lowered, delegated = self._lower_split(
            WebGPUPartitioner(),
            DivBySizeModule(),
            (torch.randn(2, 8),),
            {"x": {1: torch.export.Dim("n", min=2, max=64)}},
        )
        self.assertEqual(non_lowered, [])
        self.assertIn(torch.ops.aten.scalar_tensor.default, delegated)

    def _lower_split(
        self,
        partitioner: Partitioner,
        module: torch.nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        dynamic_shapes: object = None,
    ) -> Tuple[List[torch.fx.Node], List[object]]:
        """Returns the non-lowered nodes and the targets inside the delegates."""
        exported_program = torch.export.export(
            module, inputs, dynamic_shapes=dynamic_shapes
        )
        edge = to_edge_transform_and_lower(exported_program, partitioner=[partitioner])
        graph_module = edge.exported_program().graph_module
        delegated_targets = [
            node.target
            for _, lowered, _ in get_lowered_submodules(graph_module)
            for node in lowered.original_module.graph.nodes
            if node.op == "call_function"
        ]
        return get_non_lowered_nodes(graph_module.graph), delegated_targets

    def _targets(self, nodes: List[torch.fx.Node]) -> List[object]:
        return [node.target for node in nodes]

    def test_layer_norm_over_last_dim_only(self) -> None:
        layer_norm = exir_ops.edge.aten.native_layer_norm.default
        cases = {
            "last_dim": ([16], (2, 8, 16), True),
            "unit_leading_dim": ([1, 16], (2, 1, 16), True),
            "multi_dim": ([4, 3, 8], (1, 4, 3, 8), False),
        }
        for name, (normalized_shape, shape, delegated) in cases.items():
            with self.subTest(case=name):
                non_lowered, in_delegate = self._lower_split(
                    WebGPUPartitioner(),
                    torch.nn.LayerNorm(normalized_shape),
                    (torch.randn(*shape),),
                )
                self.assertEqual(layer_norm in in_delegate, delegated)
                self.assertEqual(
                    layer_norm in self._targets(non_lowered), not delegated
                )

    def test_elu_and_silu_are_delegated(self) -> None:
        cases = {
            "elu_alpha": (EluModule(alpha=0.5), exir_ops.edge.aten.elu.default),
            "elu_scaled": (
                EluModule(alpha=1.5, scale=2.0, input_scale=0.5),
                exir_ops.edge.aten.elu.default,
            ),
            "elu_param_input": (
                EluModule(param_shape=(4, 16)),
                exir_ops.edge.aten.elu.default,
            ),
            "silu": (SiluModule(), exir_ops.edge.aten.silu.default),
            "silu_param_input": (
                SiluModule(param_shape=(4, 16)),
                exir_ops.edge.aten.silu.default,
            ),
        }
        x = torch.linspace(-4.0, 4.0, 64).reshape(4, 16)
        for name, (module, target) in cases.items():
            with self.subTest(case=name):
                non_lowered, delegated = self._lower_split(
                    WebGPUPartitioner(), module, (x,)
                )
                self.assertEqual(non_lowered, [])
                self.assertIn(target, delegated)

    def test_erf_is_delegated(self) -> None:
        cases = {
            "erf": ErfModule(),
            "erf_param_input": ErfModule(param_shape=(4, 16)),
            "hand_written_gelu": ErfGeluModule(),
        }
        x = torch.linspace(-4.0, 4.0, 64).reshape(4, 16)
        for name, module in cases.items():
            with self.subTest(case=name):
                non_lowered, delegated = self._lower_split(
                    WebGPUPartitioner(), module, (x,)
                )
                self.assertEqual(non_lowered, [])
                self.assertIn(exir_ops.edge.aten.erf.default, delegated)

    def test_mul_scalar_is_delegated_in_fp32_only(self) -> None:
        mul_scalar = exir_ops.edge.aten.mul.Scalar
        x = torch.linspace(-4.0, 4.0, 64).reshape(4, 16)
        for name, (inputs, delegated) in {
            "fp32": ((x,), True),
            "fp16": ((x.half(),), False),
        }.items():
            with self.subTest(case=name):
                non_lowered, in_delegate = self._lower_split(
                    WebGPUPartitioner(), MulScalarModule(0.5), inputs
                )
                self.assertEqual(mul_scalar in in_delegate, delegated)
                self.assertEqual(
                    mul_scalar in self._targets(non_lowered), not delegated
                )

    def test_bool_reductions_are_delegated(self) -> None:
        cases = {
            "any_dim": (AnyDimModule(-1, True), exir_ops.edge.aten.any.dim),
            "sum_bool_int64": (
                BoolSumModule([-1], False),
                exir_ops.edge.aten.sum.dim_IntList,
            ),
            "sum_bool_float": (
                BoolSumModule([-1], True, torch.float32),
                exir_ops.edge.aten.sum.dim_IntList,
            ),
        }
        x = bool_pattern((4, 16))
        for name, (module, target) in cases.items():
            with self.subTest(case=name):
                non_lowered, delegated = self._lower_split(
                    WebGPUPartitioner(), module, (x,)
                )
                self.assertEqual(non_lowered, [])
                self.assertIn(target, delegated)

    def test_dynamic_erf_is_delegated(self) -> None:
        non_lowered, delegated = self._lower_split(
            WebGPUPartitioner({"require_dynamic_shapes": True}),
            ErfGeluModule(),
            (torch.randn(1, 8, 16),),
            {"x": {1: torch.export.Dim("s", min=1, max=8)}},
        )
        self.assertEqual(non_lowered, [])
        self.assertIn(exir_ops.edge.aten.erf.default, delegated)

    def test_dynamic_silu_is_delegated(self) -> None:
        non_lowered, delegated = self._lower_split(
            WebGPUPartitioner({"require_dynamic_shapes": True}),
            SiluModule(),
            (torch.randn(1, 8, 16),),
            {"x": {1: torch.export.Dim("s", min=1, max=8)}},
        )
        self.assertEqual(non_lowered, [])
        self.assertIn(exir_ops.edge.aten.silu.default, delegated)

    def test_silu_decomposes_where_it_would_not_be_delegated(self) -> None:
        # Kept silu that stays on CPU fails lowering, so each of these must
        # decompose to x * sigmoid(x) instead.
        x = torch.randn(4, 16)
        allowlist_without_silu = WebGPUPartitioner(
            operator_allowlist=[
                exir_ops.edge.aten.sigmoid.default,
                exir_ops.edge.aten.mul.Tensor,
            ]
        )
        cases = {
            # The SwiGLU fusion matches x * sigmoid(x) * up.
            "feeds_mul": (WebGPUPartitioner(), SiluMulModule(), (x, x)),
            "not_allowlisted": (allowlist_without_silu, SiluModule(), (x,)),
            "rank5": (WebGPUPartitioner(), SiluModule(), (torch.randn(1, 2, 3, 4, 5),)),
        }
        for name, (partitioner, module, inputs) in cases.items():
            with self.subTest(case=name):
                non_lowered, delegated = self._lower_split(partitioner, module, inputs)
                self.assertNotIn(exir_ops.edge.aten.silu.default, delegated)
                self.assertNotIn(
                    exir_ops.edge.aten.silu.default, self._targets(non_lowered)
                )

    def test_silu_in_cond_branch_stays_decomposed(self) -> None:
        # Control-flow submodules are not partitioned, so a silu in a torch.cond
        # branch must decompose (a kept one would make lowering raise).
        exported_program = torch.export.export(SiluCondModule(), (torch.randn(4, 16),))
        edge = to_edge_transform_and_lower(
            exported_program, partitioner=[WebGPUPartitioner()]
        )
        targets = [
            node.target
            for module in edge.exported_program().graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for node in module.graph.nodes
        ]
        self.assertNotIn(exir_ops.edge.aten.silu.default, targets)
        self.assertIn(exir_ops.edge.aten.sigmoid.default, targets)

    def test_conv_transpose1d_is_delegated(self) -> None:
        convolution = exir_ops.edge.aten.convolution.default
        for name in (
            "stride2_padding",
            "output_padding",
            "output_padding_dilation",
            "groups_no_bias",
            "dilation",
            "batch2_gather",
        ):
            kwargs, shape = CONV_TRANSPOSE1D_CONFIGS[name]
            with self.subTest(config=name):
                module = ConvTranspose1dModule(**kwargs)
                x = torch.randn(*shape)
                non_lowered, delegated = self._lower_split(
                    WebGPUPartitioner(), module, (x,)
                )
                self.assertEqual(non_lowered, [])
                self.assertIn(convolution, delegated)

    def test_transposed_conv_stays_on_cpu(self) -> None:
        # Dynamic inputs (the transposed kernels have no resize hook) and a
        # following relu/hardtanh (conv_with_clamp has no transposed path).
        conv2d = torch.nn.ConvTranspose2d(4, 6, kernel_size=2, stride=2)
        cases = {
            "relu_2d": (
                torch.nn.Sequential(
                    torch.nn.ConvTranspose2d(4, 6, kernel_size=2, stride=2),
                    torch.nn.ReLU(),
                ),
                torch.randn(1, 4, 6, 6),
                None,
            ),
            "dynamic_1d": (
                ConvTranspose1dModule(4, 6, 3, stride=2),
                torch.randn(1, 4, 9),
                {"x": {2: torch.export.Dim("length", min=2, max=9)}},
            ),
            "dynamic_2d": (
                conv2d,
                torch.randn(1, 4, 6, 6),
                {"input": {2: torch.export.Dim("height", min=2, max=6)}},
            ),
        }
        for name, (kwargs, shape) in CONV_TRANSPOSE1D_CLAMP_CONFIGS.items():
            cases[name] = (ConvTranspose1dModule(**kwargs), torch.randn(*shape), None)
        for name, (module, x, dynamic_shapes) in cases.items():
            with self.subTest(case=name):
                non_lowered, _ = self._lower_split(
                    WebGPUPartitioner(), module, (x,), dynamic_shapes
                )
                self.assertIn(
                    exir_ops.edge.aten.convolution.default,
                    self._targets(non_lowered),
                )


if __name__ == "__main__":
    unittest.main()
