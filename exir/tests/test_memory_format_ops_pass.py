# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest

from typing import Union
from unittest.mock import patch

import torch

import torchvision
from executorch.exir import (
    EdgeCompileConfig,
    ExirExportedProgram,
    to_edge,
    to_edge_transform_and_lower,
)
from executorch.exir.backend.partitioner import (
    DelegationSpec,
    Partitioner,
    PartitionResult,
)
from executorch.exir.backend.test.demo_backend import DemoBackend
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload

from executorch.exir.dim_order_utils import (
    get_dim_order,
    is_channel_last_dim_order,
    is_contiguous_dim_order,
)
from executorch.exir.pass_base import ExportPass, ProxyValue
from executorch.exir.passes import NonzeroDimOrderPass

from executorch.exir.tests.test_memory_format_ops_pass_utils import (
    AmbiguousDimOrderError,
    MemoryFormatOpsPassTestUtils,
    MemoryFormatTestSet,
    PropagateToCloneChannelsLastModule,
    PropagateToCopyChannalsLastModule,
    SimpleCloneChannelsLastModule,
    SimpleCloneContiguousModule,
    SimpleEmptyChannelLastModule,
    SimpleEmptyContiguoustModule,
    SimpleToCopyChannelsLastModule,
    SimpleToCopyContiguousModule,
)

from executorch.extension.pybindings.portable_lib import (  # @manual
    _load_for_executorch_from_buffer,
)

from torch._export.verifier import SpecViolationError
from torch._higher_order_ops.scan import scan
from torch.export import Dim, export, ExportedProgram
from torch.fx.passes.infra.partitioner import CapabilityBasedPartitioner
from torch.fx.passes.operator_support import create_op_support
from torch.testing import FileCheck


class NoOpPartitioner(Partitioner):
    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        return PartitionResult(exported_program, {})


class NonzeroCopyPartitioner(Partitioner):
    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        for node in exported_program.graph.nodes:
            if node.target == exir_ops.edge.dim_order_ops._clone_dim_order.default:
                node.meta["delegation_tag"] = "copy"
        return PartitionResult(
            exported_program, {"copy": DelegationSpec(DemoBackend.__name__, [])}
        )


class TestMemoryFormatOpsPass(unittest.TestCase):
    def test_op_to_copy_replacement_2d(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=SimpleToCopyContiguousModule().eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(torch.randn([3, 4, 5], dtype=torch.float32),),
                target_memory_format=torch.contiguous_format,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_to_copy_replacement_4d(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=SimpleToCopyContiguousModule().eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(torch.randn([3, 4, 5, 6], dtype=torch.float32),),
                target_memory_format=torch.contiguous_format,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_empty_replacement_channels_last(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=SimpleEmptyChannelLastModule().eval(),
                op=torch.ops.aten.empty.memory_format,
                sample_input=(torch.randn((1, 10, 24, 24), dtype=torch.float32),),
                target_memory_format=torch.channels_last,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_empty_replacement_contiguous(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=SimpleEmptyContiguoustModule().eval(),
                op=torch.ops.aten.empty.memory_format,
                sample_input=(torch.randn((1, 10, 24, 24), dtype=torch.float32),),
                target_memory_format=torch.contiguous_format,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_empty_dynamic_size(self) -> None:
        class EmptyCopy(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = torch.empty(x.shape[0], 3)
                out.copy_(x)
                return out

        ep = export(
            EmptyCopy(),
            (torch.randn(2, 3),),
            dynamic_shapes=({0: Dim("batch", max=8)},),
        )
        program = to_edge(ep).to_executorch()
        module = _load_for_executorch_from_buffer(program.buffer)
        for batch in (2, 5):
            x = torch.randn(batch, 3)
            self.assertTrue(torch.equal(module.run_method("forward", (x,))[0], x))

    def test_op_empty_data_dependent_size(self) -> None:
        class EmptyCopy(torch.nn.Module):
            def forward(self, n: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                size = n.item()
                torch._check(size >= 2)
                torch._check(size <= 8)
                return torch.empty(size, 3).copy_(y)

        y = torch.randn(1, 3)
        program = to_edge(export(EmptyCopy(), (torch.tensor(5), y))).to_executorch()
        module = _load_for_executorch_from_buffer(program.buffer)
        for size in (2, 5):
            output = module.run_method("forward", (torch.tensor(size), y))[0]
            self.assertTrue(torch.equal(output, y.expand(size, 3)))

    def test_masked_transpose_data_dependent_size(self) -> None:
        # Mask leaves unknown row count u; the transpose has strides (Max(1, u), 1).
        class MaskTranspose(torch.nn.Module):
            def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
                return x[keep].transpose(0, 1).contiguous() * 2

        model = MaskTranspose()
        x = torch.randn(4, 3)
        keep = torch.tensor([True, False, True, False])
        ep = export(model, (x, keep))
        program = to_edge_transform_and_lower(ep).to_executorch()
        module = _load_for_executorch_from_buffer(program.buffer)

        for rows in (0, 1, 2):
            keep = torch.arange(4) < rows
            output = module.run_method("forward", (x, keep))[0]
            self.assertTrue(torch.equal(output, model(x, keep)))

    def test_op_empty_like_preserves_dynamic_width_range(self) -> None:
        from torch.fx.experimental.symbolic_shapes import statically_known_true

        class EmptyLikeCopy(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x).copy_(x)

        # The singleton dimension can have stride 2 at either width.
        inputs = [
            torch.randn(3, width).as_strided((3, 1, width), (width, 2, 1))
            for width in (8, 9)
        ]
        ep = export(
            EmptyLikeCopy(),
            (inputs[0],),
            dynamic_shapes=({2: Dim("width", min=7, max=20)},),
        )
        edge = to_edge_transform_and_lower(ep).exported_program()
        (input_node,) = edge.graph.find_nodes(op="placeholder")
        width = input_node.meta["val"].shape[2]
        # PyTorch can skip runtime guard checks when called from ExecuTorch.
        self.assertFalse(statically_known_true(width % 2 == 0))

        module = edge.module()
        for x in inputs:
            torch.testing.assert_close(module(x), x)

    def test_op_empty_like_follows_layout_of_input(self) -> None:
        class EmptyLikeCopy(torch.nn.Module):
            def __init__(self, transform=lambda x: x, **kwargs):
                super().__init__()
                self.transform = transform
                self.kwargs = kwargs

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = self.transform(x)
                out = torch.empty_like(y, **self.kwargs)
                out.copy_(y)
                return out

        channels_last = torch.arange(144, dtype=torch.float32).reshape(2, 3, 4, 6)
        channels_last = channels_last.contiguous(memory_format=torch.channels_last)
        permuted = torch.arange(144, dtype=torch.float32).reshape(2, 4, 6, 3)
        cases = {
            "channels_last_input": (EmptyLikeCopy(), [channels_last], None),
            # With one channel the strides alone do not say channels last.
            "single_channel": (
                EmptyLikeCopy(),
                [torch.randn(2, 1, 4, 6).to(memory_format=torch.channels_last)],
                None,
            ),
            # A no-op slice is removed, so the buffer follows the input.
            "noop_slice": (EmptyLikeCopy(lambda x: x[:]), [channels_last], None),
            # Channels last strides in eager, a contiguous copy in Edge.
            "permuted_view": (
                EmptyLikeCopy(lambda x: x.permute(0, 3, 1, 2)),
                [permuted],
                None,
            ),
            "explicit_preserve_format": (
                EmptyLikeCopy(
                    lambda x: x.permute(0, 3, 1, 2), memory_format=torch.preserve_format
                ),
                [permuted],
                None,
            ),
            # Channels last in Edge, made contiguous later by to_executorch.
            "avg_pool2d": (
                EmptyLikeCopy(lambda x: torch.nn.functional.avg_pool2d(x, 2)),
                [channels_last],
                None,
            ),
            "dynamic_batch": (
                EmptyLikeCopy(),
                [torch.randn(2, 3), torch.randn(5, 3)],
                ({0: Dim("batch", max=8)},),
            ),
            "integer_input": (EmptyLikeCopy(), [torch.arange(6).reshape(2, 3)], None),
            "dtype_argument": (
                EmptyLikeCopy(dtype=torch.int32),
                [torch.arange(6.0).reshape(2, 3)],
                None,
            ),
        }
        for name, (model, inputs, dynamic_shapes) in cases.items():
            with self.subTest(name):
                ep = export(model, (inputs[0],), dynamic_shapes=dynamic_shapes)
                edge = to_edge(ep)
                (copy_node,) = [
                    node
                    for node in edge.exported_program().graph_module.graph.nodes
                    if node.target == exir_ops.edge.aten.copy.default
                ]
                buffer, source = copy_node.args[:2]
                self.assertEqual(
                    buffer.meta["val"].stride(), source.meta["val"].stride()
                )
                program = edge.to_executorch()
                module = _load_for_executorch_from_buffer(program.buffer)
                for x in inputs:
                    output = module.run_method("forward", (x,))[0]
                    torch.testing.assert_close(output, model(x), rtol=0, atol=0)

    def test_op_empty_like_does_not_depend_on_input(self) -> None:
        class EmptyLikeCopy(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                y = x + x
                out = torch.empty_like(y)
                out.copy_(y)
                return out * y

        edge = to_edge(export(EmptyLikeCopy(), (torch.randn(2, 3),)))
        graph_module = edge.exported_program().graph_module
        empty = exir_ops.edge.dim_order_ops._empty_dim_order.default
        support = create_op_support(
            lambda _, node: node.op == "call_function" and node.target != empty
        )
        partitions = CapabilityBasedPartitioner(
            graph_module, support
        ).propose_partitions()
        # One partition holds the add, the copy and the mul around it.
        self.assertEqual([len(p.nodes) for p in partitions], [3])

    def test_op_empty_like_with_explicit_memory_format(self) -> None:
        class EmptyLike(torch.nn.Module):
            def __init__(self, memory_format):
                super().__init__()
                self.memory_format = memory_format

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x, memory_format=self.memory_format)

        lowerings = {
            "to_edge": to_edge,
            # Keeps empty_like until ReplaceEmptyLikePass.
            "to_edge_transform_and_lower": lambda ep: to_edge_transform_and_lower(
                ep, partitioner=[NoOpPartitioner()]
            ),
            # With partitioners the config's preserve_ops is not applied, as on main.
            "config_preserve_ops": lambda ep: to_edge_transform_and_lower(
                ep,
                partitioner=[NoOpPartitioner()],
                compile_config=EdgeCompileConfig(
                    preserve_ops=[torch.ops.aten.empty_like.default]
                ),
            ),
        }
        x = torch.randn(2, 3, 4, 5)
        for memory_format in (torch.contiguous_format, torch.channels_last):
            for source in (x, x.to(memory_format=torch.channels_last)):
                for name, lower in lowerings.items():
                    with self.subTest(
                        name, format=memory_format, source=source.stride()
                    ):
                        edge = lower(export(EmptyLike(memory_format), (source,)))
                        (node,) = [
                            n
                            for n in edge.exported_program().graph.nodes
                            if n.target
                            == exir_ops.edge.dim_order_ops._empty_dim_order.default
                        ]
                        self.assertEqual(
                            node.kwargs["dim_order"], get_dim_order(memory_format, 4)
                        )

    def test_op_empty_like_does_not_force_decomposition(self) -> None:
        class EmptyLike(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x)

        ep = export(EmptyLike(), (torch.randn(2, 3),))
        with patch.object(
            ExportedProgram,
            "run_decompositions",
            autospec=True,
            side_effect=ExportedProgram.run_decompositions,
        ) as run_decompositions:
            to_edge_transform_and_lower(
                ep, partitioner=[NoOpPartitioner(), NoOpPartitioner()]
            )
        # Only the first call, which functionalizes the graph.
        self.assertEqual(run_decompositions.call_count, 1)

    def test_op_empty_like_layout_without_memory_format(self) -> None:
        class EmptyLike(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.kwargs = kwargs

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x, **self.kwargs)

        cases = {
            "transposed": (torch.randn(4, 3).t(), [1, 0]),
            "channels_last_3d": (
                torch.randn(1, 2, 3, 4, 5).to(memory_format=torch.channels_last_3d),
                [0, 2, 3, 4, 1],
            ),
        }
        config = EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True)
        for name, (x, layout) in cases.items():
            for kwargs in ({}, {"memory_format": torch.preserve_format}):
                with self.subTest(name, **kwargs):
                    model = EmptyLike(**kwargs)
                    edge = to_edge(export(model, (x,)), compile_config=config)
                    (node,) = [
                        n
                        for n in edge.exported_program().graph.nodes
                        if n.target == exir_ops.edge.aten.empty_permuted.default
                    ]
                    self.assertEqual(node.args[1], layout)

                    with self.assertRaises(SpecViolationError):
                        to_edge(export(model, (x,)))

    def test_op_empty_like_kept_when_preserved(self) -> None:
        class EmptyLike(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.empty_like(x)

        config = EdgeCompileConfig(preserve_ops=[torch.ops.aten.empty_like.default])
        lowerings = {
            "to_edge": to_edge,
            "to_edge_transform_and_lower": to_edge_transform_and_lower,
        }
        for name, lower in lowerings.items():
            with self.subTest(name):
                edge = lower(
                    export(EmptyLike(), (torch.randn(2, 3),)), compile_config=config
                )
                targets = [n.target for n in edge.exported_program().graph.nodes]
                self.assertIn(exir_ops.edge.aten.empty_like.default, targets)

    def test_op_empty_permuted_after_pytorch_decompositions(self) -> None:
        class EmptyLikeCopy(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                out.copy_(x)
                return out

        model = EmptyLikeCopy()
        x = torch.randn(2, 3)
        program = to_edge(export(model, (x,)).run_decompositions()).to_executorch()
        output = _load_for_executorch_from_buffer(program.buffer).run_method(
            "forward", (x,)
        )[0]
        self.assertTrue(torch.equal(output, model(x)))

        # Its eager channels last layout may not match the layout in Edge.
        x = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
        with self.assertRaises(SpecViolationError):
            to_edge(export(model, (x,)).run_decompositions())

    def test_op_clone_replacement_contiguous(self) -> None:
        model = SimpleCloneContiguousModule()
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=model.eval(),
                op=torch.ops.aten.clone.default,
                sample_input=(
                    torch.randn((3, 4, 5, 6)).to(memory_format=torch.channels_last),
                ),
                target_memory_format=torch.contiguous_format,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_clone_replacement_channels_last(self) -> None:
        model = SimpleCloneChannelsLastModule()
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=model.eval(),
                op=torch.ops.aten.clone.default,
                sample_input=(
                    torch.randn((3, 4, 5, 6)).to(memory_format=torch.contiguous_format),
                ),
                target_memory_format=torch.channels_last,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_dim_order_update(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=SimpleToCopyChannelsLastModule().eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(
                    torch.rand_like(
                        torch.zeros([2, 2, 2, 2]),
                        dtype=torch.float32,
                        memory_format=torch.contiguous_format,
                    ),
                ),
                target_memory_format=torch.channels_last,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
        )

    def test_op_dim_order_propagation(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=PropagateToCopyChannalsLastModule().eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(
                    torch.rand_like(
                        torch.zeros([2, 2, 2, 2]),
                        dtype=torch.float32,
                        memory_format=torch.contiguous_format,
                    ),
                ),
                target_memory_format=torch.channels_last,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
            check_unambiguous_dim_order=True,
        )

    def test_op_clone_dim_order_propagation(self) -> None:
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=PropagateToCloneChannelsLastModule().eval(),
                op=torch.ops.aten.clone.default,
                sample_input=(
                    torch.rand_like(
                        torch.zeros([2, 2, 2, 2]),
                        dtype=torch.float32,
                        memory_format=torch.contiguous_format,
                    ),
                ),
                target_memory_format=torch.channels_last,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
            ),
            check_unambiguous_dim_order=True,
        )

    def test_op_dim_order_propagation_ambiguous(self) -> None:
        try:
            MemoryFormatOpsPassTestUtils.memory_format_test_runner(
                self,
                MemoryFormatTestSet(
                    module=PropagateToCopyChannalsLastModule().eval(),
                    op=torch.ops.aten._to_copy.default,
                    sample_input=(
                        torch.rand_like(
                            torch.zeros(
                                [2, 1, 2, 2]
                            ),  # Ambiguous shape should trigger AmbiguousDimOrderError!
                            dtype=torch.float32,
                            memory_format=torch.contiguous_format,
                        ),
                    ),
                    target_memory_format=torch.channels_last,
                    _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
                ),
                check_unambiguous_dim_order=True,
            )
            AssertionError("Should have raised AmbiguousDimOrderError")
        except AmbiguousDimOrderError:
            pass  # Expected error

    def test_nonzero_result_matches_eager(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, x):
                return self.fn(x)

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        # The slice checks that a kernel reading the result agrees with nonzero
        # on its layout.
        for name, fn in (
            ("nonzero", torch.nonzero),
            ("column", lambda t: torch.nonzero(t)[:, 1:]),
        ):
            with self.subTest(name):
                program = to_edge(export(Model(fn), (x,), strict=True)).to_executorch()
                module = _load_for_executorch_from_buffer(program.buffer)
                (output,) = module.run_method("forward", (x,))
                torch.testing.assert_close(output, fn(x))

    def test_nonzero_result_copied_into_default_dim_order(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                return x[indices[:, 0], indices[:, 1]], indices.float() / 2

        model = Model()
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        edge = to_edge(export(model, (x,), strict=True))
        (copy,) = [
            node
            for node in edge.exported_program().graph.nodes
            if node.target == exir_ops.edge.dim_order_ops._clone_dim_order.default
        ]
        self.assertEqual(copy.args[0].target, exir_ops.edge.aten.nonzero.default)
        # Only nonzero binds the size that depends on the data. A delegate that
        # takes the copy without nonzero fails to lower otherwise.
        self.assertNotIn("unbacked_bindings", copy.meta)
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        for sample in (x, torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])):
            outputs = module.run_method("forward", (sample,))
            for output, expected in zip(outputs, model(sample), strict=True):
                torch.testing.assert_close(output, expected)

    def test_legacy_to_edge_copies_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nonzero(x)

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        edge = ExirExportedProgram(export(Model(), (x,), strict=True), False).to_edge()
        (copy,) = [
            node
            for node in edge.exported_program.graph.nodes
            if node.target == exir_ops.edge.dim_order_ops._clone_dim_order.default
        ]
        self.assertEqual(copy.args[0].target, exir_ops.edge.aten.nonzero.default)
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x,))
        # A caller that reads the data row by row gets the right indices.
        self.assertTrue(output.is_contiguous())
        torch.testing.assert_close(output, torch.nonzero(x))

    def test_nonzero_result_copied_without_dim_order_ops(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                return indices, x[indices[:, 0], indices[:, 1]]

        model = Model()
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        edge = to_edge(
            export(model, (x,), strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=True),
        )
        program = edge.to_executorch()
        targets = [str(node.target) for node in program.exported_program().graph.nodes]
        self.assertFalse([target for target in targets if "clone" in target])
        module = _load_for_executorch_from_buffer(program.buffer)
        outputs = module.run_method("forward", (x,))
        # A caller that reads the data row by row gets the right indices.
        self.assertTrue(outputs[0].is_contiguous())
        for output, expected in zip(outputs, model(x), strict=True):
            torch.testing.assert_close(output, expected)

    def test_nonzero_writes_default_dim_order_without_copy(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                return indices, indices + 1

        model = Model()
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        program = to_edge(export(model, (x,), strict=True)).to_executorch()
        exported_program = program.exported_program()
        nonzero, add = [
            node
            for node in exported_program.graph.nodes
            if isinstance(node.target, torch._ops.OpOverload)
        ]
        self.assertEqual(nonzero.target, torch.ops.aten.nonzero.out)
        self.assertEqual(add.target, torch.ops.aten.add.out)
        self.assertEqual(list(nonzero.meta["spec"].dim_order), [0, 1])
        names = {node.name for node in exported_program.graph.nodes}
        for spec in exported_program.graph_signature.output_specs:
            self.assertIn(spec.arg.name, names)
        module = _load_for_executorch_from_buffer(program.buffer)
        outputs = module.run_method("forward", (x,))
        for output, expected in zip(outputs, model(x), strict=True):
            torch.testing.assert_close(output, expected)

    def test_delegated_copy_of_nonzero_result_kept(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.nonzero(x) + 1

        # The delegate reads the result of nonzero in the layout of ATen.
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        edge = to_edge(export(Model(), (x,), strict=True))
        program = edge.to_backend(NonzeroCopyPartitioner()).to_executorch()
        (nonzero,) = [
            node
            for node in program.exported_program().graph.nodes
            if node.target == torch.ops.aten.nonzero.out
        ]
        (delegate,) = nonzero.users
        self.assertEqual(
            delegate.target, torch.ops.higher_order.executorch_call_delegate
        )
        self.assertEqual(list(nonzero.meta["spec"].dim_order), [1, 0])

    def test_nonzero_in_cond_body_writes_default_dim_order_without_copy(
        self,
    ) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                def body(x):
                    return torch.nonzero(x).sum(dim=0)

                return torch.cond(x.sum() > 0, body, body, (x,))

        model = Model()
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        program = to_edge(export(model, (x,), strict=True)).to_executorch()
        nonzeros = [
            node
            for module in program.exported_program().graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for node in module.graph.nodes
            if node.target == torch.ops.aten.nonzero.out
        ]
        self.assertTrue(nonzeros)
        for nonzero in nonzeros:
            self.assertEqual(list(nonzero.meta["spec"].dim_order), [0, 1])
        module = _load_for_executorch_from_buffer(program.buffer)
        (output,) = module.run_method("forward", (x,))
        torch.testing.assert_close(output, model(x))

    def test_nonzero_dim_order_pass_skips_graph_without_nonzero(self) -> None:
        graph_module = (
            to_edge(export(torch.nn.ReLU(), (torch.randn(2, 3),), strict=True))
            .exported_program()
            .graph_module
        )
        result = NonzeroDimOrderPass()(graph_module)
        self.assertFalse(result.modified)
        self.assertIs(result.graph_module, graph_module)

    def test_nonzero_result_copied_in_while_loop_body(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                def cond_fn(i, total):
                    return i < 2

                def body_fn(i, total):
                    indices = torch.nonzero(x + i)
                    return i + 1, total + (indices + 1).sum()

                return torch._higher_order_ops.while_loop(
                    cond_fn, body_fn, (torch.tensor(0), torch.tensor(0))
                )

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        graph_module = (
            to_edge(export(Model(), (x,), strict=True)).exported_program().graph_module
        )
        copies = [
            node
            for module in graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for node in module.graph.nodes
            if node.target == exir_ops.edge.dim_order_ops._clone_dim_order.default
            and node.args[0].target == exir_ops.edge.aten.nonzero.default
        ]
        self.assertEqual(len(copies), 1)

    def test_as_strided_reads_nonzero_result_itself(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] == 3)
                return torch.as_strided(indices, (2, 2), (1, 3)), indices + 1

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        edge = to_edge(export(Model(), (x,), strict=True))
        (as_strided,) = [
            node
            for node in edge.exported_program().graph.nodes
            if node.target == exir_ops.edge.aten.as_strided_copy.default
        ]
        self.assertEqual(as_strided.args[0].target, exir_ops.edge.aten.nonzero.default)
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        outputs = module.run_method("forward", (x,))
        for output, expected in zip(outputs, Model()(x), strict=True):
            torch.testing.assert_close(output, expected)
        # Without dim order ops the copy is a clone, and as_strided still reads
        # the result itself.
        edge = to_edge(
            export(Model(), (x,), strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=True),
        )
        (as_strided,) = [
            node
            for node in edge.exported_program().graph.nodes
            if node.target == exir_ops.edge.aten.as_strided_copy.default
        ]
        self.assertEqual(as_strided.args[0].target, exir_ops.edge.aten.nonzero.default)
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        outputs = module.run_method("forward", (x,))
        for output, expected in zip(outputs, Model()(x), strict=True):
            torch.testing.assert_close(output, expected)

    def test_as_strided_of_value_computed_from_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self, compute) -> None:
                super().__init__()
                self.compute = compute

            def forward(self, x):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] == 3)
                return torch.as_strided(self.compute(indices), (2, 2), (1, 3))

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        # Eager reads these values column by column, the program would not.
        for name, compute in (
            ("float", lambda i: i.float()),
            ("chained", lambda i: i.float() * 2),
            ("multi_output", lambda i: torch.sort(i.float(), dim=0).values),
        ):
            with self.subTest(name), self.assertRaisesRegex(
                RuntimeError, "as_strided reads a value"
            ):
                to_edge(export(Model(compute), (x,), strict=True))
        model = Model(lambda i: i.float().contiguous())
        edge = to_edge(export(model, (x,), strict=True))
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x,))
        torch.testing.assert_close(output, model(x))

    def test_as_strided_of_view_of_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self, compute) -> None:
                super().__init__()
                self.compute = compute

            def forward(self, x):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] == 3)
                return torch.as_strided(self.compute(indices), (2,), (1,))

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        # Eager reads a view through the storage of the result, column by
        # column, the program would read a new contiguous tensor.
        for name, compute in (
            ("rows", lambda i: i[1:]),
            ("row", lambda i: i[0]),
            ("computed_from_view", lambda i: i[1:] + 0),
            ("split_piece", lambda i: i.split(1)[0]),
        ):
            with self.subTest(name), self.assertRaisesRegex(
                RuntimeError, "as_strided reads a value"
            ):
                to_edge(export(Model(compute), (x,), strict=True))
        # A value with one dim of more than one element has one layout, and a
        # contiguous copy has the same layout in eager and in the program.
        for name, compute in (
            ("sum", lambda i: i[1:].sum(dim=1)),
            ("contiguous", lambda i: i[1:].contiguous()),
            (
                "column_clone",
                lambda i: i[:, 0].clone(memory_format=torch.contiguous_format),
            ),
        ):
            with self.subTest(name):
                model = Model(compute)
                edge = to_edge(export(model, (x,), strict=True))
                module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                (output,) = module.run_method("forward", (x,))
                torch.testing.assert_close(output, model(x))

    def test_as_strided_in_control_flow_of_nonzero_result(self) -> None:
        def cond(compute):
            return lambda i: torch.cond(i.sum() > 0, compute, compute, (i,))

        def map_rows(compute):
            return lambda i: torch._higher_order_ops.map(
                lambda row, i: row + compute(i).sum(), torch.ones(2, 3), i
            )

        class Model(torch.nn.Module):
            def __init__(self, compute) -> None:
                super().__init__()
                self.compute = compute

            def forward(self, x):
                return self.compute(torch.nonzero(x))

        def as_strided(i):
            return torch.as_strided(i.float(), (2, 2), (1, 3)).clone()

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        # The pass cannot redirect as_strided in a body, which reads the copy,
        # while eager reads the result column by column. The layout of what a
        # body returns is unknown too.
        for name, compute in (
            ("cond_of_result", cond(as_strided)),
            ("cond_of_computed_value", lambda i: cond(as_strided)(i * 2)),
            ("map", map_rows(as_strided)),
            ("map_in_cond", cond(map_rows(as_strided))),
            ("cond_result", lambda i: as_strided(cond(lambda i: i * 2)(i))),
        ):
            with self.subTest(name), self.assertRaisesRegex(
                RuntimeError, "as_strided reads a value"
            ):
                to_edge(export(Model(compute), (x,), strict=True))
        model = Model(cond(lambda i: i.float() * 2))
        edge = to_edge(export(model, (x,), strict=True))
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x,))
        torch.testing.assert_close(output, model(x))

        def nonzero_branch(x):
            indices = torch.nonzero(x)
            torch._check(indices.shape[0] == 3)
            # cond needs a result size that is known at export.
            return indices.float() + torch.zeros(3, 2)

        class NonzeroInBody(torch.nn.Module):
            def forward(self, x):
                result = torch.cond(x.sum() > 0, nonzero_branch, nonzero_branch, (x,))
                return torch.as_strided(result, (2, 2), (1, 3))

        # A body that calls nonzero returns a value computed from its copy.
        with self.assertRaisesRegex(RuntimeError, "as_strided reads a value"):
            to_edge(export(NonzeroInBody(), (x,), strict=True))

        class CondWithInput(torch.nn.Module):
            def __init__(self, body) -> None:
                super().__init__()
                self.body = body

            def forward(self, x, y):
                operands = (torch.nonzero(x), y)
                return torch.cond(y.sum() > 0, self.body, self.body, operands)

        # as_strided of another input reads nothing computed from the copy.
        # The (N, 1) result of a 1-D input has the same bytes in both layouts,
        # and a contiguous clone has the same layout in eager and here.
        x_1d = torch.tensor([0.0, 1.0, 2.0, 0.0])
        y = torch.tensor([10.0, 20.0, 30.0])
        for name, body, sample in (
            ("other_input", lambda i, y: torch.as_strided(y, (2,), (1,)) + i.sum(), x),
            (
                "other_input_1d",
                lambda i, y: torch.as_strided(y, (2,), (1,)) + i.sum(),
                x_1d,
            ),
            (
                "result_1d",
                lambda i, y: torch.as_strided(i.float(), (2,), (1,)) + y[:2],
                x_1d,
            ),
            (
                "contiguous_clone",
                lambda i, y: torch.as_strided(
                    i.float().clone(memory_format=torch.contiguous_format),
                    (2,),
                    (1,),
                )
                + y[:2],
                x,
            ),
        ):
            with self.subTest(name):
                model = CondWithInput(body)
                edge = to_edge(export(model, (sample, y), strict=True))
                module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                (output,) = module.run_method("forward", (sample, y))
                torch.testing.assert_close(output, model(sample, y))

    def test_as_strided_in_loop_body_of_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self, compute) -> None:
                super().__init__()
                self.compute = compute

            def forward(self, x):
                indices = torch.nonzero(x).float()
                torch._check(indices.shape[0] == 3)
                return self.compute(indices)

        def scan_rows(indices):
            return scan(
                lambda total, row: (
                    total + torch.as_strided(row, (2,), (1,)),
                    total.clone(),
                ),
                torch.zeros(2),
                indices,
            )

        def while_loop(indices):
            return torch._higher_order_ops.while_loop(
                lambda step, value: step < 2,
                lambda step, value: (
                    step + 1,
                    value + torch.as_strided(value, (3, 2), (2, 1)).clone(),
                ),
                (torch.zeros((), dtype=torch.int64), indices),
            )

        def in_cond(compute):
            return lambda i: torch.cond(i.sum() > 0, compute, compute, (i,))

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        for name, compute in (
            ("scan", scan_rows),
            ("while_loop", while_loop),
            ("while_loop_in_nested_cond", in_cond(in_cond(while_loop))),
        ):
            with self.subTest(name), self.assertRaisesRegex(
                RuntimeError, "as_strided reads a value"
            ):
                to_edge(export(Model(compute), (x,), strict=True))

    def test_as_strided_of_cond_reading_size_of_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x, y):
                n = torch.nonzero(x).shape[0]
                torch._check(n > 0)
                out = torch.cond(
                    y.sum() > 0, lambda y: y / n, lambda y: y.clone(), (y,)
                )
                return torch.as_strided(out, (2, 2), (1, 3))

        # A size has no layout, so a cond that reads one returns nothing laid
        # out differently than in eager.
        model = Model()
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        y = torch.arange(6.0).reshape(2, 3)
        edge = to_edge(export(model, (x, y), strict=True))
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x, y))
        torch.testing.assert_close(output, model(x, y))

    def test_as_strided_of_as_strided_of_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] == 3)
                first = torch.as_strided(indices, (2, 2), (1, 3))
                return torch.as_strided(first, (2, 2), (1, 2))

        # Eager reads the second as_strided from the storage of the result too,
        # while the program reads the first one, a new tensor.
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        with self.assertRaisesRegex(RuntimeError, "as_strided reads a value"):
            to_edge(export(Model(), (x,), strict=True))

    def _export_and_compare(self, model, inputs, emit=True) -> None:
        edge = to_edge(export(model, inputs, strict=True))
        if not emit:
            # The emitter does not take while_loop yet, so check the edge
            # program.
            output = edge.exported_program().module()(*inputs)
            torch.testing.assert_close(output, model(*inputs))
            return
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", inputs)
        torch.testing.assert_close(output, model(*inputs))

    def test_as_strided_of_control_flow_that_keeps_the_layout(self) -> None:
        class Cond(torch.nn.Module):
            def __init__(self, branch) -> None:
                super().__init__()
                self.branch = branch

            def forward(self, x, y):
                out = torch.cond(y.sum() > 0, self.branch, self.branch, (x, y))
                return torch.as_strided(out, (2, 2), (1, 3))

        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        y = torch.arange(6.0).reshape(3, 2)
        # A size of the result has no layout, and a reduction of it has one
        # dim that moves elements.
        for name, branch in (
            ("size", lambda x, y: y * (torch.nonzero(x).shape[0] + 1)),
            (
                "reduction",
                lambda x, y: torch.nonzero(x).sum(dim=0).repeat(3, 1).float() + y,
            ),
        ):
            with self.subTest(name):
                self._export_and_compare(Cond(branch), (x, y))

        class NestedOutput(torch.nn.Module):
            def forward(self, x, y):
                def inner(a, b):
                    return b * 2, b + torch.nonzero(a).float().sum()

                def outer(a, b):
                    return torch.cond(b.sum() > 0, inner, inner, (a, b))

                out = torch.cond(y.sum() > 0, outer, outer, (x, y))
                return torch.as_strided(out[0], (2, 2), (1, 3))

        # The first output of the nested cond is not computed from nonzero.
        with self.subTest("output_of_nested_cond"):
            self._export_and_compare(NestedOutput(), (x, y))

    def test_as_strided_in_control_flow_body_that_keeps_the_layout(self) -> None:
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])

        class CondWithInput(torch.nn.Module):
            def __init__(self, body) -> None:
                super().__init__()
                self.body = body

            def forward(self, x, y):
                operands = (torch.nonzero(x), y)
                return torch.cond(y.sum() > 0, self.body, self.body, operands)

        def nested_cond(body):
            return lambda i, y: torch.cond(y.sum() > 0, body, body, (i, y))

        # A copy made with .to() into the contiguous format has the same layout
        # in eager and here, and an input of a nested cond is checked on its own.
        for name, body in (
            (
                "to_contiguous",
                lambda i, y: torch.as_strided(
                    i.to(torch.float32, memory_format=torch.contiguous_format),
                    (2,),
                    (1,),
                )
                + y[:2],
            ),
            (
                "other_input_of_nested_cond",
                nested_cond(lambda i, y: torch.as_strided(y, (2,), (1,)) + i.sum()),
            ),
        ):
            with self.subTest(name):
                self._export_and_compare(
                    CondWithInput(body), (x, torch.tensor([10.0, 20.0, 30.0]))
                )

    def test_as_strided_of_loop_input_that_is_not_carried(self) -> None:
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        y = torch.arange(6.0).reshape(3, 2)

        class LoopInput(torch.nn.Module):
            def __init__(self, loop) -> None:
                super().__init__()
                self.loop = loop

            def forward(self, x, y):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] == 3)
                return self.loop(indices.narrow(0, 0, 2).float() * 1, y)

        def while_loop(value, y):
            return torch._higher_order_ops.while_loop(
                lambda step, value: step < 2,
                lambda step, value: (
                    step + 1,
                    value + torch.as_strided(y, (2, 2), (2, 1)),
                ),
                (torch.zeros((), dtype=torch.int64), value),
            )[1]

        def scan_rows(value, y):
            return scan(
                lambda total, row: (
                    total + torch.as_strided(row, (2,), (1,)),
                    total.clone(),
                ),
                value,
                y,
            )[1]

        # A loop passes what a step returns only to its carried inputs, so
        # as_strided of another input reads nothing computed from the copy.
        for name, loop in (("while_loop", while_loop), ("scan", scan_rows)):
            with self.subTest(name):
                self._export_and_compare(
                    LoopInput(loop), (x, y), emit=loop is scan_rows
                )

    def test_as_strided_of_cond_result_from_contiguous_copy(self) -> None:
        def branch(x):
            indices = torch.nonzero(x).contiguous()
            torch._check(indices.shape[0] == 3)
            return indices.float() + torch.zeros(3, 2)

        class Model(torch.nn.Module):
            def forward(self, x):
                result = torch.cond(x.sum() > 0, branch, branch, (x,))
                return torch.as_strided(result, (2, 2), (1, 3))

        # A contiguous copy in the body has the same layout as in eager.
        model = Model()
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        edge = to_edge(export(model, (x,), strict=True))
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x,))
        torch.testing.assert_close(output, model(x))

    def test_as_strided_of_control_flow_output_not_from_nonzero(self) -> None:
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])

        class OtherOutput(torch.nn.Module):
            def __init__(self, compute) -> None:
                super().__init__()
                self.compute = compute

            def forward(self, x):
                output, _ = self.compute(x)
                return torch.as_strided(output, (2, 2), (1, 3))

        def other_output_branch(x):
            return x * 2, torch.nonzero(x).sum(dim=0)

        # An output that a body does not compute from nonzero keeps the layout
        # of eager, and as_strided of it exports, as on main.
        for name, compute in (
            (
                "nonzero_in_body",
                lambda x: torch.cond(
                    x.sum() > 0, other_output_branch, other_output_branch, (x,)
                ),
            ),
            (
                "result_as_operand",
                lambda x: torch.cond(
                    x.sum() > 0,
                    lambda i, x: (x * 2, i.sum(dim=0)),
                    lambda i, x: (x * 2, i.sum(dim=0)),
                    (torch.nonzero(x), x),
                ),
            ),
        ):
            with self.subTest(name):
                model = OtherOutput(compute)
                edge = to_edge(export(model, (x,), strict=True))
                module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                (output,) = module.run_method("forward", (x,))
                torch.testing.assert_close(output, model(x))

    def test_as_strided_of_value_computed_from_nonzero_result_of_1d_input(
        self,
    ) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] == 2)
                return torch.as_strided(indices.float(), (2,), (1,))

        # The result has shape (N, 1), so both layouts store the same bytes.
        x = torch.tensor([0.0, 1.0, 2.0, 0.0])
        model = Model()
        edge = to_edge(export(model, (x,), strict=True))
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x,))
        torch.testing.assert_close(output, model(x))

    def test_as_strided_of_reduction_of_nonzero_result(self) -> None:
        class Model(torch.nn.Module):
            def forward(self, x):
                indices = torch.nonzero(x)
                torch._check(indices.shape[0] >= 2)
                values = torch.max(indices.float(), dim=1).values
                return torch.as_strided(values, (2,), (1,))

        # max returns a tuple, and its 1-D values have the same layout as in
        # eager, so as_strided of them exports. The size of the result is not
        # known at export.
        x = torch.tensor([[0.0, 1.0, 2.0], [3.0, 0.0, 0.0]])
        model = Model()
        edge = to_edge(export(model, (x,), strict=True))
        module = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
        (output,) = module.run_method("forward", (x,))
        torch.testing.assert_close(output, model(x))

    # Only test dim order replacement result in lean mode test.
    # This test is irrelevant with operator mode.
    def test_dim_order_replacement(self) -> None:
        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                t1 = x + y
                t2 = t1 * x
                t3 = t2 + y
                return t3

        def grab_tensor(arg: Union[ProxyValue, torch.Tensor]):
            t = (
                arg.to_tensor()
                if isinstance(arg, ProxyValue) and arg.is_tensor()
                else arg
            )
            assert isinstance(
                t, torch.Tensor
            ), f"Expecting a Tensor or a ProxyValue but got {type(t)}"
            return t

        class MulIOToChannelsLastPass(ExportPass):
            """
            This pass updates the dim order of the input tensors of mul op from contiguous to channels_last, and change the output dim order back to contiguous.
            """

            def call_operator(self, op, args, kwargs, meta):
                if not (
                    isinstance(op, EdgeOpOverload) and op.__name__ == "aten.mul.Tensor"
                ):
                    return super().call_operator(
                        op,
                        args,
                        kwargs,
                        meta,
                    )

                # new kwargs with dim_order, and no memory_format for the new op
                nkwargs = dict(copy.deepcopy(kwargs))  # orig kwargs are immutable

                _to_dim_order_copy_op = (
                    exir_ops.edge.dim_order_ops._to_dim_order_copy.default
                )

                # update the dim order of the input tensors of mul op from contiguous to channels_last
                new_args = []
                for arg in args:
                    # can always get the shape, assuming rank is specialized
                    tensor_input = grab_tensor(arg)
                    ndim = tensor_input.dim()
                    dtype = tensor_input.dtype

                    assert tensor_input.is_contiguous(
                        memory_format=torch.contiguous_format
                    ), "mul input should be in contiguous memory format"

                    channels_last_dim_order = get_dim_order(torch.channels_last, ndim)
                    contiguous_dim_order = get_dim_order(torch.contiguous_format, ndim)

                    # convert the input tensors to channels_last
                    arg_channels_last = super().call_operator(
                        _to_dim_order_copy_op,
                        (arg,),
                        {"dtype": dtype, "dim_order": channels_last_dim_order},
                        meta,
                    )

                    new_args.append(arg_channels_last)

                new_args = tuple(new_args)

                # call the mul op with the self tensor in channels_last
                # mul op is using the same kernel to handle contiguous and channels_last inputs.
                mul_out = super().call_operator(
                    op,
                    new_args,
                    nkwargs,
                    meta,
                )

                # convert the mul op output to contiguous
                mul_out_contiguous = super().call_operator(
                    _to_dim_order_copy_op,
                    (mul_out,),
                    {"dtype": dtype, "dim_order": contiguous_dim_order},
                    meta,
                )

                return mul_out_contiguous

        class MulIOCheckChannelsLastPass(ExportPass):
            """
            This pass updates the dim order of the input tensors of mul op from contiguous to channels_last, and change the output dim order back to contiguous.
            """

            def call_operator(self, op, args, kwargs, meta):
                if not (
                    isinstance(op, EdgeOpOverload) and op.__name__ == "aten.mul.Tensor"
                ):
                    return super().call_operator(
                        op,
                        args,
                        kwargs,
                        meta,
                    )

                # new kwargs with dim_order, and no memory_format for the new op
                nkwargs = dict(copy.deepcopy(kwargs))  # orig kwargs are immutable

                # check if the dim order of the input tensors of mul op is channels_last
                for arg in args:
                    # can always get the shape, assuming rank is specialized
                    tensor_input = grab_tensor(arg)

                    assert is_channel_last_dim_order(tensor_input)

                # call the mul op with the self tensor in channels_last
                # mul op is using the same kernel to handle contiguous and channels_last inputs.
                mul_out = super().call_operator(
                    op,
                    args,
                    nkwargs,
                    meta,
                )

                # check if the dim order of the mul op output is channels_last
                output_tensor = grab_tensor(mul_out)
                assert is_channel_last_dim_order(output_tensor)

                return mul_out

        toy_model = ToyModel()
        sample_input = (
            torch.randn([2, 2, 2, 2], dtype=torch.float32),
            torch.randn([2, 2, 2, 2], dtype=torch.float32),
        )

        _to_dim_order_op_str = "executorch_exir_dialects_edge__ops_dim_order_ops__to_dim_order_copy_default"

        before_epm = to_edge(
            export(toy_model, sample_input, strict=True),
            compile_config=EdgeCompileConfig(_skip_dim_order=False),
        )

        # should not contain _to_dim_order_copy op
        FileCheck().check_not(_to_dim_order_op_str).run(
            before_epm.exported_program().graph_module.code
        )

        # add the pass to update the input and output of mul op from contiguous to channels_last
        updated_epm = before_epm.transform([MulIOToChannelsLastPass()])

        # should contain exactly three _to_dim_order_copy op to update the dim order of both inputs and output of mul op
        FileCheck().check_count(_to_dim_order_op_str, 3, exactly=True).run(
            updated_epm.exported_program().graph_module.code
        )

        # add the pass to check the dim order of the input and output of mul op are channels_last
        updated_epm = updated_epm.transform([MulIOCheckChannelsLastPass()])

        # check original graph and update graph should have same result
        expected = before_epm.exported_program().module()(*sample_input)
        actual = updated_epm.exported_program().module()(*sample_input)
        self.assertTrue(torch.allclose(actual, expected))

        self.assertTrue(is_contiguous_dim_order(actual))
        self.assertTrue(is_contiguous_dim_order(expected))

    def test_resnet18(self) -> None:
        model = torchvision.models.resnet18()
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=model.eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(torch.randn(1, 3, 224, 224),),
                target_memory_format=torch.contiguous_format,
                op_level_check=False,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
                atol=1e-3,
                rtol=1e-3,
            ),
        )

    def test_resnet18_xnnpack(self) -> None:
        model = torchvision.models.resnet18()
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=model.eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(torch.randn(1, 3, 224, 224),),
                target_memory_format=torch.contiguous_format,
                op_level_check=False,
                use_xnnpack=True,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
                atol=1e-3,
                rtol=1e-3,
            ),
        )

    def test_mobilenet_v3(self) -> None:
        model = torchvision.models.mobilenetv3.mobilenet_v3_small(pretrained=True)
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=model.eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(torch.randn(1, 3, 224, 224),),
                target_memory_format=torch.contiguous_format,
                op_level_check=False,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
                atol=1e-3,
                rtol=1e-3,
            ),
        )

    def test_mobilenet_v3_xnnpack(self) -> None:
        model = torchvision.models.mobilenetv3.mobilenet_v3_small(pretrained=True)
        MemoryFormatOpsPassTestUtils.memory_format_test_runner(
            self,
            MemoryFormatTestSet(
                module=model.eval(),
                op=torch.ops.aten._to_copy.default,
                sample_input=(torch.randn(1, 3, 224, 224),),
                target_memory_format=torch.contiguous_format,
                op_level_check=False,
                use_xnnpack=True,
                _load_for_executorch_from_buffer=_load_for_executorch_from_buffer,
                atol=1e-3,
                rtol=1e-3,
            ),
        )
