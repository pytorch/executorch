# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest
from typing import Optional

import torch
from executorch.backends.xnnpack._passes.convert_to_linear import ConvertToLinearPass
from executorch.backends.xnnpack.test.tester import RunPasses, Tester
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.utils.source_matcher_utils import get_source_partitions


class TestConvertToLinear(unittest.TestCase):
    PassStage = RunPasses([ConvertToLinearPass])

    def setUp(self):
        torch._dynamo.reset()

    def test_fp32_convert_to_linear(self):
        in_sizes = [1, 4, 4]
        input_sizes = [4, 37, 17]
        output_sizes = [4, 17, 37]
        bias_vals = [True, True, False]

        for i, _ in enumerate(in_sizes):
            torch._dynamo.reset()
            in_size = int(in_sizes[i])
            input_size = int(input_sizes[i])
            output_size = int(output_sizes[i])
            linear = torch.nn.Linear(input_size, output_size, bias=bias_vals[i])
            inputs = (torch.randn(in_size, input_size),)

            (
                Tester(linear, inputs)
                .export()
                .to_edge()
                .run_passes(self.PassStage)
                .check_count(
                    {"executorch_exir_dialects_edge__ops_aten_linear_default": 1}
                )
                .run_method_and_compare_outputs()
            )

    def test_fp32_view_after_two_linears_with_dynamic_shapes(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(16, 16)
                self.fc2 = torch.nn.Linear(16, 8)

            def forward(self, x):
                return self.fc2(self.fc1(x)).view(-1, 8)

        dynamic_shapes = ({0: torch.export.Dim("batch", min=1, max=32)},)
        (
            Tester(Model(), (torch.randn(4, 16),), dynamic_shapes=dynamic_shapes)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_count({"executorch_exir_dialects_edge__ops_aten_linear_default": 2})
            # The view does not change the shape, so it goes.
            .check_not(["executorch_exir_dialects_edge__ops_aten_view_copy_default"])
            .run_method_and_compare_outputs()
        )

    def test_fp32_view_to_another_shape_with_equal_bounds_is_kept(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(16, 8)

            def forward(self, x):
                return self.linear(x).view(x.shape[1], x.shape[0], 8)

        x = torch.randn(2, 5, 16)
        dynamic_shapes = (
            {
                0: torch.export.Dim("a", min=2, max=8),
                1: torch.export.Dim("b", min=2, max=8),
            },
        )
        (
            Tester(Model(), (x,), dynamic_shapes=dynamic_shapes)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_count(
                {
                    "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
                    # [b, a, 8] has the bounds of the linear output [a, b, 8], but
                    # not its shape, so the view stays.
                    "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
                }
            )
            .run_method_and_compare_outputs(inputs=(x,))
        )

    def _build_mm_add_graph_module(
        self,
        weight_tensor: torch.Tensor,
        bias_tensor: Optional[torch.Tensor],
        x_sample: torch.Tensor,
        *,
        bias_as_param: bool,
        bias_first: bool = False,
        add_in_partition: bool = True,
    ):
        root = torch.nn.Module()
        root.register_parameter("weight", torch.nn.Parameter(weight_tensor.clone()))

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        weight = graph.get_attr("weight")
        if bias_tensor is None:
            add_operand = weight
            add_operand_tensor = weight_tensor
        elif bias_as_param:
            root.register_parameter("bias", torch.nn.Parameter(bias_tensor.clone()))
            add_operand = graph.get_attr("bias")
            add_operand_tensor = bias_tensor
        else:
            add_operand = graph.placeholder("bias")
            add_operand_tensor = bias_tensor
        permute = graph.call_function(
            exir_ops.edge.aten.permute_copy.default, (weight, [1, 0])
        )
        mm = graph.call_function(exir_ops.edge.aten.mm.default, (x, permute))
        add_args = (add_operand, mm) if bias_first else (mm, add_operand)
        add = graph.call_function(exir_ops.edge.aten.add.Tensor, add_args)
        graph.output((add,))

        src_stack = [("linear", torch.nn.Linear)]
        partition_nodes = [weight, permute, mm]
        if bias_tensor is not None and bias_as_param:
            partition_nodes.append(add_operand)
        if add_in_partition:
            partition_nodes.append(add)
        for node in partition_nodes:
            node.meta["source_fn_stack"] = src_stack

        with FakeTensorMode() as mode:
            x.meta["val"] = mode.from_tensor(x_sample)
            weight.meta["val"] = mode.from_tensor(weight_tensor)
            if add_operand is not weight:
                add_operand.meta["val"] = mode.from_tensor(add_operand_tensor)
            permute.meta["val"] = exir_ops.edge.aten.permute_copy.default(
                weight.meta["val"], [1, 0]
            )
            mm.meta["val"] = exir_ops.edge.aten.mm.default(
                x.meta["val"], permute.meta["val"]
            )
            add.meta["val"] = exir_ops.edge.aten.add.Tensor(
                add_args[0].meta["val"], add_args[1].meta["val"]
            )

        return torch.fx.GraphModule(root, graph), add_operand

    def test_fp32_mm_add_retains_bias_from_params_and_inputs(self):
        torch.manual_seed(0)
        x = torch.randn(4, 8)
        weight = torch.randn(6, 8)
        bias = torch.arange(1.0, 7.0)
        expected = torch.nn.functional.linear(x, weight, bias)

        cases = [
            (True, False),
            (True, True),
            (False, False),
        ]
        for bias_as_param, bias_first in cases:
            with self.subTest(bias_as_param=bias_as_param, bias_first=bias_first):
                gm, bias_node = self._build_mm_add_graph_module(
                    weight,
                    bias,
                    x,
                    bias_as_param=bias_as_param,
                    bias_first=bias_first,
                )
                partitions = get_source_partitions(
                    gm.graph, ConvertToLinearPass.linear_modules
                )[torch.nn.Linear]
                self.assertEqual(len(partitions), 1)
                if bias_as_param:
                    self.assertIn(bias_node, partitions[0].params)
                    self.assertNotIn(bias_node, partitions[0].input_nodes)
                else:
                    self.assertIn(bias_node, partitions[0].input_nodes)
                    self.assertNotIn(bias_node, partitions[0].params)

                transformed = ConvertToLinearPass()(gm).graph_module
                linear_nodes = [
                    n
                    for n in transformed.graph.nodes
                    if n.target == exir_ops.edge.aten.linear.default
                ]
                self.assertEqual(len(linear_nodes), 1)
                self.assertEqual(len(linear_nodes[0].args), 3)
                self.assertFalse(
                    any(
                        n.target
                        in (
                            exir_ops.edge.aten.mm.default,
                            exir_ops.edge.aten.add.Tensor,
                        )
                        for n in transformed.graph.nodes
                    )
                )

                out = transformed(x)[0] if bias_as_param else transformed(x, bias)[0]
                torch.testing.assert_close(out, expected)

    def test_fp32_mm_external_add_is_not_absorbed_as_bias(self):
        torch.manual_seed(0)

        class ResidualNoBias(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=False)

            def forward(self, x):
                return self.linear(x) + x

        x = torch.randn(4, 4)
        tester = (
            Tester(ResidualNoBias(), (x,))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_count(
                {
                    "executorch_exir_dialects_edge__ops_aten_linear_default": 1,
                    "executorch_exir_dialects_edge__ops_aten_add_Tensor": 1,
                }
            )
        )
        linear_nodes = [
            n
            for n in tester.get_artifact().exported_program().graph.nodes
            if n.target == exir_ops.edge.aten.linear.default
        ]
        self.assertEqual(len(linear_nodes), 1)
        self.assertEqual(len(linear_nodes[0].args), 2)
        tester.run_method_and_compare_outputs(inputs=(x,))

        # An external add referencing a parameter of the linear partition must
        # also stay separate instead of being absorbed as bias.
        weight = torch.randn(4, 4)
        gm, weight_node = self._build_mm_add_graph_module(
            weight,
            None,
            x,
            bias_as_param=True,
            add_in_partition=False,
        )
        partitions = get_source_partitions(
            gm.graph, ConvertToLinearPass.linear_modules
        )[torch.nn.Linear]
        self.assertEqual(len(partitions), 1)
        self.assertIn(weight_node, partitions[0].params)
        transformed = ConvertToLinearPass()(gm).graph_module
        linear_nodes = [
            n
            for n in transformed.graph.nodes
            if n.target == exir_ops.edge.aten.linear.default
        ]
        add_nodes = [
            n
            for n in transformed.graph.nodes
            if n.target == exir_ops.edge.aten.add.Tensor
        ]
        self.assertEqual(len(linear_nodes), 1)
        self.assertEqual(len(linear_nodes[0].args), 2)
        self.assertEqual(len(add_nodes), 1)
        torch.testing.assert_close(
            transformed(x)[0], torch.nn.functional.linear(x, weight) + weight
        )
