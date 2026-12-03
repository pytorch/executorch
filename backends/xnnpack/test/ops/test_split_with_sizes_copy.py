# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.test.tester import Tester

SPLIT = "executorch_exir_dialects_edge__ops_aten_split_with_sizes_copy_default"
DELEGATE = "torch.ops.higher_order.executorch_call_delegate"


class TestSplitWithSizesCopy(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    class Split(torch.nn.Module):
        def __init__(self, sizes, dim):
            super().__init__()
            self.sizes = sizes
            self.dim = dim

        def forward(self, x):
            return [part * 2 for part in torch.split(x, self.sizes, self.dim)]

    def _test_split(self, module, inputs):
        (
            Tester(module, inputs)
            .export()
            .to_edge()
            .check_count({SPLIT: 1})
            .partition()
            .check_count({DELEGATE: 1})
            .check_not([SPLIT])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_split_last_dim(self):
        self._test_split(self.Split([2, 5, 1], -1), (torch.randn(3, 4, 8),))

    def test_fp32_split_first_dim(self):
        self._test_split(self.Split([1, 2], 0), (torch.randn(3, 4, 8),))

    def test_fp32_split_middle_dim(self):
        self._test_split(self.Split([3, 1], 1), (torch.randn(2, 4, 5),))

    def test_fp32_split_4d(self):
        self._test_split(self.Split([1, 3, 2], 2), (torch.randn(2, 3, 6, 4),))

    def test_fp16_split(self):
        self._test_split(
            self.Split([4, 4], 1), (torch.randn(2, 8, 3).to(torch.float16),)
        )

    def test_fp32_split_some_outputs_used(self):
        class SplitMiddle(torch.nn.Module):
            def forward(self, x):
                return torch.split(x, [2, 3, 3], 1)[1] + 1

        self._test_split(SplitMiddle(), (torch.randn(2, 8, 3),))

    def test_fp32_split_after_conv(self):
        class ConvSplit(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(2, 6, 3, padding=1)

            def forward(self, x):
                a, b = torch.split(self.conv(x), [4, 2], 1)
                return a.sum(dim=1, keepdim=True) + b.mean(dim=1, keepdim=True)

        (
            Tester(ConvSplit(), (torch.randn(1, 2, 5, 5),))
            .export()
            .to_edge_transform_and_lower()
            .check_not([SPLIT])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_split_zero_size_not_partitioned(self):
        class SplitEmpty(torch.nn.Module):
            def forward(self, x):
                a, b, c = torch.split(x, [3, 0, 2], 1)
                return a + 1, c + 1

        (
            Tester(SplitEmpty(), (torch.randn(2, 5),))
            .export()
            .to_edge_transform_and_lower()
            .check_count({SPLIT: 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_fp32_lstm_gates_in_one_partition_per_step(self):
        class LSTM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = torch.nn.LSTM(8, 16, 2, batch_first=True)

            def forward(self, x, h0, c0):
                y, (h1, c1) = self.lstm(x, (h0, c0))
                return y, h1, c1

        state = torch.randn(2, 1, 16)
        (
            Tester(LSTM().eval(), (torch.randn(1, 4, 8), state, state.clone()))
            .export()
            .to_edge_transform_and_lower()
            .check_not([SPLIT])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )
