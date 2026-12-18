#!/usr/bin/env fbpython
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.exir import EdgeCompileConfig, to_edge
from executorch.exir.dialects._ops import ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.verification.arg_validator import EdgeOpArgValidator
from torch.export import export


class TestArgValidator(unittest.TestCase):
    """Test for EdgeOpArgValidator"""

    def setUp(self) -> None:
        super().setUp()

    def test_edge_dialect_passes(self) -> None:
        class TestModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + x

        m = TestModel()
        inputs = (torch.randn(1, 3, 100, 100).to(dtype=torch.int),)
        egm = to_edge(export(m, inputs, strict=True)).exported_program().graph_module
        validator = EdgeOpArgValidator(egm)
        validator.run(*inputs)
        self.assertEqual(len(validator.violating_ops), 0)

    def test_edge_dialect_fails(self) -> None:
        # torch.complex64 is not supported by edge::aten::add
        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x):
                return x + x

        inputs = (torch.randn(1, 3, 100, 100).to(dtype=torch.complex64),)
        egm = (
            to_edge(
                export(M(), inputs, strict=True),
                compile_config=EdgeCompileConfig(_check_ir_validity=False),
            )
            .exported_program()
            .graph_module
        )
        validator = EdgeOpArgValidator(egm)
        validator.run(*inputs)
        self.assertEqual(len(validator.violating_ops), 1)
        key: EdgeOpOverload = next(iter(validator.violating_ops))
        self.assertEqual(
            key.name(),
            ops.edge.aten.add.Tensor.name(),
        )
        self.assertDictEqual(
            validator.violating_ops[key][0],
            {
                "self": torch.complex64,
                "other": torch.complex64,
                "__ret_0": torch.complex64,
            },
        )

    def test_edge_dialect_fails_on_later_tensor_list_dtype(self) -> None:
        # Only the second tensor has another dtype, so checking the first misses it.
        x = torch.randn(2, 3)
        y = torch.randn(2, 3, dtype=torch.bfloat16)
        graph = torch.fx.Graph()
        tensors = [graph.placeholder("x"), graph.placeholder("y")]
        cat = graph.call_function(ops.edge.aten.cat.default, (tensors,))
        cat.meta["val"] = torch.cat([x, y])
        graph.output(cat)

        validator = EdgeOpArgValidator(torch.fx.GraphModule(torch.nn.Module(), graph))
        validator.run(x, y)
        self.assertEqual(len(validator.violating_ops), 1)
        self.assertDictEqual(
            validator.violating_ops[ops.edge.aten.cat.default][0],
            {"tensors": torch.bfloat16, "__ret_0": torch.float32},
        )

    def test_tensor_list_return_with_data_dependent_sizes(self) -> None:
        # meta["val"] for a sole Tensor[] return is one list, not one entry per tensor.
        class M(torch.nn.Module):
            def forward(self, x, sizes):
                return x.split(sizes.tolist())

        inputs = (torch.randn(10, 4), torch.tensor([3, 7]))
        ep = export(M(), inputs, strict=False)
        egm = to_edge(ep).exported_program().graph_module
        validator = EdgeOpArgValidator(egm)
        validator.run(*inputs)
        self.assertEqual(len(validator.violating_ops), 0)
