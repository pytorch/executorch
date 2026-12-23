# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.test.tester import Tester, ToEdgeTransformAndLower
from executorch.export.utils import is_fbcode


class SumDim(torch.nn.Module):
    def __init__(self, dims, keepdim=False, dtype=None):
        super().__init__()
        self.dims = dims
        self.keepdim = keepdim
        self.dtype = dtype

    def forward(self, x):
        return torch.ops.aten.sum.dim_IntList(
            x, self.dims, self.keepdim, dtype=self.dtype
        )


class TestSumDim(unittest.TestCase):
    def test_weighted_sum(self):
        class WeightedSum(torch.nn.Module):
            def forward(self, a, b, c, d, weights):
                return (torch.cat((a, b, c, d), dim=-1) * weights).sum(dim=-1)

        inputs = tuple(torch.randn(2, 3, 7, 4) for _ in range(4)) + (
            torch.randn(2, 1, 7, 16),
        )
        queries = torch.export.Dim("queries", min=2, max=12)
        for dynamic_shapes in (None, ({2: queries},) * 5):
            with self.subTest(dynamic_shapes=dynamic_shapes):
                (
                    Tester(WeightedSum(), inputs, dynamic_shapes=dynamic_shapes)
                    .export()
                    .to_edge_transform_and_lower()
                    .check_xnnpack_node_count(
                        {"XNNConcatenate4": 1, "XNNMultiply": 1, "XNNStaticSum": 1}
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(num_runs=3)
                )

    def test_axes(self):
        for dims, keepdim, dtype in (
            ((-1, 0), False, torch.float32),
            ((), False, torch.float32),
            (None, True, torch.float32),
            ((1,), True, torch.float16),
        ):
            with self.subTest(dims=dims, keepdim=keepdim, dtype=dtype):
                inputs = (torch.randn(2, 3, 5, dtype=dtype),)
                (
                    Tester(SumDim(dims, keepdim), inputs)
                    .export()
                    .to_edge_transform_and_lower()
                    .check_xnnpack_node_count({"XNNStaticSum": 1})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=inputs)
                )

    def test_fp16_sum_rounds_before_scaling(self):
        """Check overflow and tie-to-even rounding with a shared FP16 scale."""

        class ScaledSum(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16)
                torch.nn.init.constant_(self.linear.weight, 0.75)

            def forward(self, x, y):
                return x.sum(dim=1, keepdim=True) * self.linear.weight, self.linear(y)

        inputs = (
            torch.tensor([[40000, 40000], [2048, 1]], dtype=torch.float16),
            torch.ones(1, 1, dtype=torch.float16),
        )
        (
            Tester(ScaledSum().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_xnnpack_node_count(
                {"XNNStaticSum": 1, "XNNMultiply": 1, "XNNFullyConnected": 1}
            )
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
        )

    def test_sum_after_convolution(self):
        module = torch.nn.Sequential(torch.nn.Conv2d(3, 5, 1), SumDim((2, 3), True))
        (
            Tester(module.eval(), (torch.randn(2, 3, 4, 7),))
            .export()
            .to_edge_transform_and_lower()
            .check_xnnpack_node_count({"XNNStaticSum": 1, "XNNGlobalAvgPooling2d": 0})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    @unittest.skipIf(is_fbcode(), "skipping for fbcode")
    def test_bf16(self):
        inputs = (torch.randn(2, 3, 5, dtype=torch.bfloat16),)
        (
            Tester(SumDim((1,)), inputs)
            .export()
            .to_edge_transform_and_lower(
                ToEdgeTransformAndLower(
                    partitioners=[XnnpackPartitioner(enable_bf16=True)]
                )
            )
            .check_xnnpack_node_count({"XNNStaticSum": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(inputs=inputs)
        )

    def test_fallback(self):
        for x, dtype in (
            (torch.ones(2, 4, dtype=torch.int32), None),
            (torch.ones(2, 4, dtype=torch.float16), torch.float32),
        ):
            with self.subTest(input_dtype=x.dtype, dtype=dtype):
                (
                    Tester(SumDim((1,), dtype=dtype), (x,))
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count(
                        {"executorch_exir_dialects_edge__ops_aten_sum_dim_IntList": 1}
                    )
                )
