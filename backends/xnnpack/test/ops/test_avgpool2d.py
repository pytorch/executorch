# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.test.tester import Tester


class TestAvgPool2d(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    class AvgPool2d(torch.nn.Module):
        def __init__(
            self, count_include_pad=False, ceil_mode=False, divisor_override=None
        ):
            super().__init__()
            self.avgPool = torch.nn.AvgPool2d(
                kernel_size=(2, 2),
                padding=(1, 1),
                stride=(2, 2),
                count_include_pad=count_include_pad,
                ceil_mode=ceil_mode,
                divisor_override=divisor_override,
            )

        def forward(self, x):
            return self.avgPool(x)

    def _test_argpool2d(self, inputs):
        (
            Tester(self.AvgPool2d(), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_aten_avg_pool2d_default"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp16_avgpool2d(self):
        inputs = (torch.randn(1, 1, 10, 10).to(torch.float16),)
        self._test_argpool2d(inputs)

    def test_fp32_avgpool2d(self):
        inputs = (torch.randn(1, 1, 10, 10),)
        self._test_argpool2d(inputs)

    def test_fp32_avgpool2d_ceil_mode_unsupported(self):
        """
        The XNNPACK backend does not support ceil mode.
        """
        inputs = (torch.randn(1, 1, 10, 10),)
        (
            Tester(self.AvgPool2d(ceil_mode=True), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
        )

    def test_fp32_avgpool2d_unbatched(self):
        inputs = (torch.randn(3, 10, 10),)
        (
            Tester(self.AvgPool2d(), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_xnnpack_node_count({"XNNAvgPooling2d": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_avgpool2d_unbatched_chain(self):
        """
        A 3D pool2d can follow another one, or a conv1d.
        """
        inputs = (torch.randn(3, 12, 12),)
        for first, xnnpack_node in (
            (torch.nn.MaxPool2d(2), "XNNMaxPooling2d"),
            (torch.nn.Conv1d(12, 8, 3), "XNNConv2d"),
        ):
            with self.subTest(first=first):
                (
                    Tester(torch.nn.Sequential(first, torch.nn.AvgPool2d(2)), inputs)
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .check_xnnpack_node_count({xnnpack_node: 1, "XNNAvgPooling2d": 1})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs()
                )

    def test_fp32_avgpool2d_count_include_pad_unsupported(self):
        """
        The XNNPACK backend does not support count_include_pad=True with
        non-zero padding.
        """
        inputs = (torch.randn(1, 1, 10, 10),)
        (
            Tester(self.AvgPool2d(count_include_pad=True), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
        )

    class AvgPool2dAllDefaults(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.avgPool = torch.nn.AvgPool2d(2)

        def forward(self, x):
            return self.avgPool(x)

    def test_fp32_avgpool2d_default_args(self):
        """
        count_include_pad defaults to True, but with the default zero padding
        there are no padded elements to count, so the node must still delegate.
        """
        inputs = (torch.randn(1, 1, 10, 10),)
        (
            Tester(self.AvgPool2dAllDefaults(), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_aten_avg_pool2d_default"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    class AvgPool2dSingleElementKernel(torch.nn.Module):
        def __init__(self, divisor_override=None):
            super().__init__()
            self.avgPool = torch.nn.AvgPool2d(
                kernel_size=[3],
                count_include_pad=False,
                divisor_override=divisor_override,
            )

        def forward(self, x):
            return self.avgPool(x)

    def test_fp32_avgpool2d_single_element_kernel_size(self):
        """
        int[2] arguments accept a 1-element list, which broadcasts to both dims.
        """
        inputs = (torch.randn(1, 1, 10, 10),)
        (
            Tester(self.AvgPool2dSingleElementKernel(), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_avgpool2d_single_element_kernel_size_divisor_override(self):
        """
        A broadcast kernel_size must still produce a real pooling region to compare
        against divisor_override. Here the region is 3 * 3, so 5 is unsupported.
        """
        inputs = (torch.randn(1, 1, 10, 10),)
        (
            Tester(self.AvgPool2dSingleElementKernel(divisor_override=5), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
        )

    def test_fp32_avgpool2d_divisor_override(self):
        """
        The XNNPACK backend does not support divisor overrides not equal to the pooling region.
        """
        inputs = (torch.randn(1, 1, 10, 10),)
        (
            Tester(self.AvgPool2d(divisor_override=5), inputs)
            .export()
            .check_count({"torch.ops.aten.avg_pool2d.default": 1})
            .to_edge_transform_and_lower()
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
        )
