# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import executorch.kernels.quantized  # noqa: F401
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.test.tester import Tester
from executorch.backends.xnnpack.test.tester.tester import ToEdgeTransformAndLower

SPLIT = "executorch_exir_dialects_edge__ops_aten_split_with_sizes_copy_default"
DELEGATE = "torch.ops.higher_order.executorch_call_delegate"
QUANT = "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default"
DEQUANT = "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default"
DEQUANT_PER_CHANNEL = (
    "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_channel"
)
DTYPES = (torch.float32, torch.float16, torch.bfloat16)


class Split(torch.nn.Module):
    def __init__(self, sizes, dim):
        super().__init__()
        self.sizes = sizes
        self.dim = dim

    def forward(self, x):
        return torch.split(x, self.sizes, self.dim)


class SplitMul(Split):
    def forward(self, x):
        return [part * 2 for part in super().forward(x)]


class ConvSplit(torch.nn.Module):
    def __init__(self, sizes, dim):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 6, 3, padding=1)
        self.split = Split(sizes, dim)

    def forward(self, x):
        return self.split(self.conv(x))


class QuantizedSplit(torch.nn.Module):
    def __init__(self, output_scale, output_zero_point):
        super().__init__()
        self.output_scale = output_scale
        self.output_zero_point = output_zero_point

    def forward(self, x):
        ops = torch.ops.quantized_decomposed
        x = ops.dequantize_per_tensor.default(x, 0.25, 0, -128, 127, torch.int8)
        return tuple(
            ops.quantize_per_tensor.default(
                part, self.output_scale, self.output_zero_point, -128, 127, torch.int8
            )
            for part in torch.split(x, [3, 5], 2)
        )


class PartiallyQuantizedSplit(torch.nn.Module):
    def forward(self, x):
        ops = torch.ops.quantized_decomposed
        x = ops.dequantize_per_tensor.default(x, 0.25, 0, -128, 127, torch.int8)
        a, b = torch.split(x, [3, 5], 2)
        return ops.quantize_per_tensor.default(a, 0.25, 0, -128, 127, torch.int8), b


class ConvSplitConv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(2, 6, 3, padding=1)
        self.conv_a = torch.nn.Conv2d(4, 3, 1)
        self.conv_b = torch.nn.Conv2d(2, 3, 1)

    def forward(self, x):
        a, b = torch.split(self.conv(x), [4, 2], 1)
        return self.conv_a(a) + self.conv_b(b)


class PerChannelQuantizedSplit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "scales", torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
        )
        self.register_buffer("zero_points", torch.zeros(4, dtype=torch.int64))

    def forward(self, x):
        ops = torch.ops.quantized_decomposed
        x = ops.dequantize_per_channel.default(
            x, self.scales, self.zero_points, 1, -128, 127, torch.int8
        )
        return tuple(
            ops.quantize_per_channel.default(
                part, self.scales, self.zero_points, 1, -128, 127, torch.int8
            )
            for part in torch.split(x, [3, 5], 2)
        )


def lower(module, inputs, **kwargs):
    return (
        Tester(module, inputs, **kwargs)
        .export()
        .to_edge_transform_and_lower(
            ToEdgeTransformAndLower(partitioners=[XnnpackPartitioner(enable_bf16=True)])
        )
    )


class TestSplitWithSizesCopy(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    def _test_split(self, module, shape):
        for dtype in DTYPES:
            with self.subTest(dtype=dtype):
                inputs = (torch.randn(shape).to(dtype),)
                (
                    lower(module, inputs)
                    .check_count({DELEGATE: 1})
                    .check_not([SPLIT])
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
                )

    def test_split_first_dim(self):
        self._test_split(Split([1, 2], 0), (3, 4, 8))

    def test_split_middle_dim(self):
        self._test_split(Split([3, 1], 1), (2, 4, 5))

    def test_split_last_dim(self):
        self._test_split(Split([2, 5, 1], -1), (3, 4, 8))

    def test_split_4d(self):
        self._test_split(Split([1, 3, 2], 2), (2, 3, 6, 4))

    def test_split_outputs_used_by_ops(self):
        self._test_split(SplitMul([4, 4], 1), (2, 8, 3))

    def test_split_some_outputs_used(self):
        class SplitMiddle(torch.nn.Module):
            def forward(self, x):
                return torch.split(x, [2, 3, 3], 1)[1]

        self._test_split(SplitMiddle(), (2, 8, 3))

    def test_bf16_split_not_partitioned_without_enable_bf16(self):
        (
            Tester(Split([2, 2], 1), (torch.randn(2, 4, 3).to(torch.bfloat16),))
            .export()
            .to_edge_transform_and_lower()
            .check_count({SPLIT: 1})
        )

    def _test_conv_split(self, module, xnnpack_node_count=None):
        for dtype in (torch.float32, torch.float16):
            with self.subTest(dtype=dtype):
                inputs = (torch.randn(1, 2, 5, 5).to(dtype),)
                tolerance = 1e-3 if dtype == torch.float32 else 5e-2
                tester = (
                    lower(module.to(dtype).eval(), inputs)
                    .check_count({DELEGATE: 1})
                    .check_not([SPLIT])
                )
                if xnnpack_node_count is not None:
                    tester.check_xnnpack_node_count(xnnpack_node_count)
                tester.to_executorch().serialize().run_method_and_compare_outputs(
                    inputs=inputs, atol=tolerance, rtol=tolerance
                )

    def test_split_after_conv(self):
        for sizes, dim in (([4, 2], 1), ([2, 3], 2), ([1, 1, 3], 3), ([3, 2], -1)):
            with self.subTest(dim=dim):
                self._test_conv_split(
                    ConvSplit(sizes, dim),
                    {
                        "XNNStaticSlice": len(sizes),
                        "XNNStaticTranspose": len(sizes) + 1,
                    },
                )

    def test_conv_split_conv(self):
        self._test_conv_split(
            ConvSplitConv(), {"XNNStaticSlice": 2, "XNNStaticTranspose": 2}
        )

    def test_quantized_split(self):
        inputs = (torch.arange(-32, 32, dtype=torch.int8).reshape(2, 4, 8),)
        (
            Tester(QuantizedSplit(0.25, 0), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({DELEGATE: 1})
            .check_not([SPLIT, QUANT, DEQUANT])
            .check_xnnpack_node_count({"XNNStaticSlice": 2, "XNNConvert": 0})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
        )

    def test_mismatched_quantized_split_runs_in_fp32(self):
        inputs = (torch.arange(-32, 32, dtype=torch.int8).reshape(2, 4, 8),)
        for scale, zero_point in ((0.5, 0), (0.25, 1)):
            with self.subTest(scale=scale, zero_point=zero_point):
                (
                    Tester(QuantizedSplit(scale, zero_point), inputs)
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({DELEGATE: 1})
                    .check_not([SPLIT, QUANT, DEQUANT])
                    .check_xnnpack_node_count({"XNNStaticSlice": 2, "XNNConvert": 3})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
                )

    def test_partially_quantized_split_runs_in_fp32(self):
        inputs = (torch.arange(-32, 32, dtype=torch.int8).reshape(2, 4, 8),)
        (
            Tester(PartiallyQuantizedSplit(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({DELEGATE: 1})
            .check_not([SPLIT, QUANT, DEQUANT])
            .check_xnnpack_node_count({"XNNStaticSlice": 2, "XNNConvert": 2})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
        )

    def test_qs8_split(self):
        class AddSplit(torch.nn.Module):
            def forward(self, x):
                return torch.split(x + x, [2, 3, 3], 1)

        (
            Tester(AddSplit(), (torch.randn(2, 8, 4),))
            .quantize()
            .export()
            .to_edge_transform_and_lower()
            .check_count({DELEGATE: 1})
            .check_not([SPLIT])
            .check_xnnpack_node_count({"XNNStaticSlice": 3, "XNNConvert": 4})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=1)
        )

    def test_qs8_conv_split_conv(self):
        (
            Tester(ConvSplitConv().eval(), (torch.randn(1, 2, 5, 5),))
            .quantize()
            .export()
            .to_edge_transform_and_lower()
            .check_count({DELEGATE: 1})
            .check_not([SPLIT])
            .check_xnnpack_node_count(
                {"XNNStaticSlice": 2, "XNNStaticTranspose": 2, "XNNConvert": 2}
            )
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=1)
        )

    def test_per_channel_quantized_split_is_not_folded(self):
        inputs = (torch.arange(-32, 32, dtype=torch.int8).reshape(2, 4, 8),)
        (
            Tester(PerChannelQuantizedSplit(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({SPLIT: 0, DEQUANT_PER_CHANNEL: 1, DELEGATE: 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
        )

    def test_dynamic_shape_stays_portable(self):
        batch = torch.export.Dim("batch", min=2, max=5)
        tester = (
            Tester(Split([2, 2], 1), (torch.randn(3, 4),), dynamic_shapes=({0: batch},))
            .export()
            .to_edge_transform_and_lower()
            .check_count({SPLIT: 1, DELEGATE: 0})
            .to_executorch()
            .serialize()
        )
        for size in (2, 5):
            tester.run_method_and_compare_outputs(inputs=(torch.randn(size, 4),))

    def test_zero_size_piece_stays_portable(self):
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

    def test_fp32_lstm_has_no_portable_split(self):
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
            .check_count({DELEGATE: 2})
            .check_not([SPLIT])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )
