# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.utils.configs import (
    get_transform_passes,
    get_xnnpack_edge_compile_config,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from executorch.extension.pybindings.portable_lib import (
    _load_for_executorch_from_buffer,
)


class TestConstantPropagation(unittest.TestCase):
    def test_clone_folded_output_in_edge_dialect(self):
        class ConstantOutput(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("values", torch.arange(4, dtype=torch.float32))

            def forward(self):
                return self.values + 1

        model = ConstantOutput()
        for skip_dim_order, expected_clone in (
            (False, exir_ops.edge.dim_order_ops._clone_dim_order.default),
            (True, exir_ops.edge.aten.clone.default),
        ):
            with self.subTest(skip_dim_order=skip_dim_order):
                edge = to_edge_transform_and_lower(
                    torch.export.export(model, ()),
                    transform_passes=get_transform_passes(),
                    compile_config=EdgeCompileConfig(_skip_dim_order=skip_dim_order),
                )
                (output,) = edge.exported_program().graph.output_node().args[0]
                self.assertEqual(output.target, expected_clone)
                runtime = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                torch.testing.assert_close(runtime.forward(())[0], model())

    def test_fold_only_constants_within_size_limit(self):
        class Broadcast(torch.nn.Module):
            def __init__(self, size):
                super().__init__()
                self.register_buffer("offset", torch.tensor([2.0]))
                self.size = size

            def forward(self, values):
                return values + self.offset.expand(self.size)

        elements_at_limit = 1024 * 1024 // 4  # One MiB of FP32.
        for size, expected_expands in (
            (elements_at_limit, 0),
            (elements_at_limit + 1, 1),
        ):
            with self.subTest(size=size):
                model = Broadcast(size).eval()
                inputs = (torch.zeros(size),)
                edge = to_edge_transform_and_lower(
                    torch.export.export(model, inputs),
                    transform_passes=get_transform_passes(),
                    compile_config=get_xnnpack_edge_compile_config(),
                )
                expands = sum(
                    node.target == exir_ops.edge.aten.expand_copy.default
                    for node in edge.exported_program().graph.nodes
                )
                self.assertEqual(expands, expected_expands)
                runtime = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
                torch.testing.assert_close(runtime.forward(inputs)[0], model(*inputs))

    def test_fold_constant_casts_before_partitioning(self):
        for dtype in (torch.int64, torch.bool):
            for skip_dim_order in (False, True):
                with self.subTest(dtype=dtype, skip_dim_order=skip_dim_order):
                    self._check_casts(dtype, skip_dim_order)

    def _check_casts(self, dtype, skip_dim_order):
        class Casts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("offset", torch.tensor([1], dtype=dtype))

            def forward(self, values, dynamic):
                return values + self.offset.float() + dynamic.float()

        def copies(program):
            return [
                node
                for node in program.graph.nodes
                if "_to_copy" in str(node.target)
                or "_to_dim_order_copy" in str(node.target)
            ]

        observed = []
        test = self

        class ObserveBeforeFolding(ExportedProgramPassBase):
            def call(self, program):
                observed.append("custom_transform")
                test.assertEqual(len(copies(program)), 2)
                return ExportedProgramPassResult(program, False)

        class AuditPartitioner(XnnpackPartitioner):
            def partition(self, program):
                observed.append("partition")
                remaining = copies(program)
                test.assertEqual(len(remaining), 1)
                test.assertEqual(remaining[0].args[0].name, "dynamic")
                test.assertEqual(remaining[0].args[0].meta["val"].dtype, torch.int64)
                result = super().partition(program)
                test.assertNotIn("delegation_tag", remaining[0].meta)
                return result

        model = Casts().eval()
        inputs = (
            torch.arange(4, dtype=torch.float32),
            torch.tensor([0, 1, 1, 0], dtype=torch.int64),
        )
        with torch.no_grad():
            edge = to_edge_transform_and_lower(
                torch.export.export(model, inputs),
                transform_passes=get_transform_passes([ObserveBeforeFolding()]),
                partitioner=[AuditPartitioner()],
                compile_config=get_xnnpack_edge_compile_config(
                    skip_dim_order=skip_dim_order
                ),
            )
            self.assertEqual(observed, ["custom_transform", "partition"])
            runtime = _load_for_executorch_from_buffer(edge.to_executorch().buffer)
            for dynamic in (inputs[1], torch.ones_like(inputs[1])):
                actual = runtime.forward((inputs[0], dynamic))[0]
                torch.testing.assert_close(actual, model(inputs[0], dynamic))
