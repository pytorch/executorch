# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import unittest

import torch
from executorch.backends.xnnpack.test.tester import Tester


class TestMaxDim(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    class Max(torch.nn.Module):
        def forward(self, x):
            max_values_1, max_indices_1 = torch.max(x, dim=2, keepdim=True)
            max_values_2, max_indices_2 = torch.max(x, dim=3, keepdim=True)
            return (max_values_1, max_indices_1, max_values_2, max_indices_2)

    class MaxNoIndices(torch.nn.Module):
        def forward(self, x):
            max_values_1, _ = torch.max(x, dim=2, keepdim=True)
            max_values_2, _ = torch.max(x, dim=3, keepdim=True)
            return (max_values_1, max_values_2)

    def _test_max_dim(self, inputs):
        (
            Tester(self.Max(), inputs)
            .export()
            .check_count({"torch.ops.aten.max.dim": 2})
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
            .check_count({"executorch_exir_dialects_edge__ops_aten_max_dim": 2})
        )

    def _test_max_dim_no_indicies(self, inputs):
        (
            Tester(self.MaxNoIndices(), inputs)
            .export()
            .check_count({"torch.ops.aten.max.dim": 2})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_aten_max_dim"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    class MaxValues(torch.nn.Module):
        def __init__(self, dim, keepdim):
            super().__init__()
            self.dim = dim
            self.keepdim = keepdim

        def forward(self, x):
            return torch.max(x, dim=self.dim, keepdim=self.keepdim)[0]

    class ConvMaxConv(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim
            self.conv1 = torch.nn.Conv2d(3, 8, 3)
            self.conv2 = torch.nn.Conv2d(1 if dim == 1 else 8, 4, 1)

        def forward(self, x):
            return self.conv2(torch.max(self.conv1(x), dim=self.dim, keepdim=True)[0])

    class ConvMax(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim
            self.conv = torch.nn.Conv2d(3, 8, 3)

        def forward(self, x):
            return torch.max(self.conv(x), dim=self.dim, keepdim=False)[0]

    def _test_max_values(
        self, module, inputs, xnnpack_nodes, dynamic_shapes=None, num_runs=1
    ):
        (
            Tester(module, inputs, dynamic_shapes=dynamic_shapes)
            .export()
            .check_count({"torch.ops.aten.max.dim": 1})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_aten_max_dim"])
            .check_xnnpack_node_count(xnnpack_nodes)
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(num_runs=num_runs)
        )

    def test_max_dim_no_indices_every_dim(self):
        for dtype, rank in itertools.product(
            (torch.float32, torch.float16), range(1, 7)
        ):
            inputs = (torch.randn((2, 3, 4, 5, 6, 7)[:rank]).to(dtype),)
            for dim, keepdim in itertools.product(range(-rank, rank), (True, False)):
                with self.subTest(dtype=dtype, rank=rank, dim=dim, keepdim=keepdim):
                    self._test_max_values(
                        self.MaxValues(dim, keepdim),
                        inputs,
                        {"XNNStaticMax": 1, "XNNStaticTranspose": 0},
                    )

    def test_fp32_max_dim_no_indices_dynamic(self):
        inputs = (torch.randn(2, 7, 16),)
        dynamic_shapes = ({1: torch.export.Dim("seq", min=1, max=32)},)
        for dim, keepdim in itertools.product((1, 2), (True, False)):
            with self.subTest(dim=dim, keepdim=keepdim):
                self._test_max_values(
                    self.MaxValues(dim, keepdim),
                    inputs,
                    {"XNNStaticMax": 1},
                    dynamic_shapes=dynamic_shapes,
                    num_runs=5,
                )

    def test_fp32_max_dim_no_indices_channels_last(self):
        """
        Between two convolutions the max stays in NHWC, so the only transposes
        are those of the graph input and output.
        """
        inputs = (torch.randn(2, 3, 10, 12),)
        for dim in range(4):
            with self.subTest(dim=dim):
                self._test_max_values(
                    self.ConvMaxConv(dim),
                    inputs,
                    {"XNNStaticMax": 1, "XNNStaticTranspose": 2},
                )

    def test_fp32_max_dim_no_indices_after_conv_no_keepdim(self):
        """
        Without keepdim the max goes back to NCHW, so the conv output is
        transposed before it.
        """
        inputs = (torch.randn(2, 3, 10, 12),)
        for dim in range(4):
            with self.subTest(dim=dim):
                self._test_max_values(
                    self.ConvMax(dim),
                    inputs,
                    {"XNNStaticMax": 1, "XNNStaticTranspose": 2},
                )

    def test_fp16_max_dim_with_indicies(self):
        inputs = (torch.randn(16, 3, 12, 12).to(torch.float16),)
        self._test_max_dim(inputs)

    def test_fp32_max_dim_with_indices(self):
        inputs = (torch.randn(16, 3, 12, 12),)
        self._test_max_dim(inputs)

    def test_fp32_max_dim_no_indices(self):
        inputs = (torch.randn(16, 3, 12, 12),)
        self._test_max_dim_no_indicies(inputs)

    def test_fp16_max_dim_no_indices(self):
        inputs = (torch.randn(16, 3, 12, 12).to(torch.float16),)
        self._test_max_dim_no_indicies(inputs)

    def test_int8_max_dim_not_partitioned(self):
        inputs = (torch.arange(-96, 96, dtype=torch.int8).reshape(1, 3, 8, 8),)
        (
            Tester(self.MaxNoIndices(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
            .check_count({"executorch_exir_dialects_edge__ops_aten_max_dim": 2})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )
