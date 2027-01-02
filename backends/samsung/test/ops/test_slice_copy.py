# Copyright (c) Samsung Electronics Co. LTD
# All rights reserved
#
# Licensed under the BSD License (the "License"); you may not use this file
# except in compliance with the License. See the license file in the root
# directory of this source tree for more details.


import unittest

import torch
from executorch.backends.samsung.builders.node_visitor import get_node_visitors

from executorch.backends.samsung.serialization.compile_options import (
    gen_samsung_backend_compile_spec,
)
from executorch.backends.samsung.serialization.enn_graph_schema import EnnGraph
from executorch.backends.samsung.test.tester import SamsungTester
from executorch.backends.samsung.test.utils.utils import TestConfig
from executorch.exir import to_edge
from executorch.exir.dialects._ops import ops as exir_ops
from torch.export import Dim


class SliceCopy(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :8, :, :8]


class SliceToOtherSize(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x[:, : y.size(1)]


class SliceToOwnSizeMinusOne(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, : x.size(1) - 1]


class TestSliceCopy(unittest.TestCase):
    def _test(self, module: torch.nn.Module, inputs):
        tester = SamsungTester(
            module,
            inputs,
            [gen_samsung_backend_compile_spec(TestConfig.chipset)],
        )
        (
            tester.export()
            .check_count({"torch.ops.aten.slice.Tensor": 2})
            .to_edge_transform_and_lower()
            .check_not(["executorch_exir_dialects_edge__ops_aten_slice_copy_Tensor"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .run_method_and_compare_outputs(inputs=inputs)
        )

    def test_fp32_slice_copy(self):
        inputs = (torch.randn(1, 16, 16, 16),)
        self._test(SliceCopy(), inputs)

    def test_dynamic_slice_end_is_rejected(self):
        # The end is another tensor's size or a computed size, so the visitor
        # cannot know it is this dimension's full length.
        cases = [
            (
                SliceToOtherSize(),
                (torch.randn(2, 8), torch.randn(2, 4)),
                ({1: Dim("a", min=2)}, {1: Dim("b", min=2)}),
            ),
            (
                SliceToOwnSizeMinusOne(),
                (torch.randn(2, 8),),
                ({1: Dim("a", min=3)},),
            ),
        ]
        for module, inputs, dynamic_shapes in cases:
            with self.subTest(module=type(module).__name__):
                edge_program = to_edge(
                    torch.export.export(module, inputs, dynamic_shapes=dynamic_shapes)
                ).exported_program()
                visitor = get_node_visitors(edge_program)["aten.slice_copy.Tensor"]
                for node in edge_program.graph.nodes:
                    if node.target == exir_ops.edge.aten.slice_copy.Tensor:
                        self.assertFalse(visitor.define_node(node, EnnGraph(), {}))
