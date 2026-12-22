# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.test.tester import Tester
from executorch.backends.xnnpack.test.tester.tester import ToEdgeTransformAndLower


class Squeeze(torch.nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.squeeze() if self.dims is None else x.squeeze(self.dims)


class TestSqueezeDims(unittest.TestCase):
    def test_static_squeeze_dims(self):
        for shape, dims in (
            ((1, 3, 1), None),
            ((2, 1, 3), 1),
            ((1, 1, 3, 7, 4), (0,)),
            ((1, 3, 1, 5), (0, -2, 1)),
            ((1, 1), (0, 1)),
            ((2, 3), (1,)),
            ((1, 2, 1), ()),
            ((), (0,)),
        ):
            with self.subTest(shape=shape, dims=dims):
                (
                    Tester(Squeeze(dims), (torch.randn(shape),))
                    .export()
                    .to_edge_transform_and_lower()
                    .check_not(
                        ["executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims"]
                    )
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs()
                )

    def test_reduced_precision(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                inputs = (torch.randn(1, 3, 1, 5, dtype=dtype),)
                (
                    Tester(Squeeze((0, 2)), inputs)
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower(
                            partitioners=[XnnpackPartitioner(enable_bf16=True)]
                        )
                    )
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .check_not(
                        ["executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims"]
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
                )

    def test_squeeze_after_conv(self):
        class ConvSqueeze(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(2, 3, 1)

            def forward(self, x):
                return self.conv(x).squeeze((0, 2))

        (
            Tester(ConvSqueeze().eval(), (torch.randn(1, 2, 1, 7),))
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_not(["executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims"])
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_quantized_cat_after_conv_squeeze(self):
        class ConvSqueezeCat(torch.nn.Module):
            def __init__(self, dims):
                super().__init__()
                self.conv = torch.nn.Conv2d(2, 3, 1, bias=False)
                self.squeeze = Squeeze(dims)
                with torch.no_grad():
                    self.conv.weight.copy_(
                        torch.tensor([[1, 0], [0, 1], [-1, 1]]).view(3, 2, 1, 1)
                    )

            def forward(self, x, other):
                return torch.cat((other, self.squeeze(self.conv(x))), dim=0)

        inputs = (
            torch.linspace(-1, 1, 14).reshape(1, 2, 1, 7),
            torch.full((1, 7), 4.0),
        )
        for dims in (None, (0, 2)):
            with self.subTest(dims=dims):
                (
                    Tester(ConvSqueezeCat(dims).eval(), inputs)
                    .quantize()
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .check_not(
                        [
                            "executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims",
                            "executorch_exir_dialects_edge__ops_aten_cat",
                            "executorch_exir_dialects_edge__ops_quantized_decomposed_",
                        ]
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=inputs)
                )

    def test_dynamic_squeeze_dims_falls_back(self):
        dim = torch.export.Dim("batch", min=2, max=5)
        tester = (
            Tester(Squeeze((1,)), (torch.randn(3, 1, 4),), dynamic_shapes=({0: dim},))
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 0})
            .to_executorch()
            .serialize()
        )
        for batch in (2, 5):
            tester.run_method_and_compare_outputs(inputs=(torch.randn(batch, 1, 4),))

    def test_empty_input_stays_portable(self):
        (
            Tester(Squeeze((0, 2)), (torch.empty(1, 0, 1),))
            .export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 0})
        )

    def test_quantized_squeeze_dims(self):
        class QuantizedSqueeze(torch.nn.Module):
            def __init__(self, output_scale, output_zero_point):
                super().__init__()
                self.output_scale = output_scale
                self.output_zero_point = output_zero_point

            def forward(self, x):
                ops = torch.ops.quantized_decomposed
                x = ops.dequantize_per_tensor.default(x, 0.25, 0, -128, 127, torch.int8)
                return ops.quantize_per_tensor.default(
                    x.squeeze((0, 2)),
                    self.output_scale,
                    self.output_zero_point,
                    -128,
                    127,
                    torch.int8,
                )

        inputs = (torch.arange(-16, 16, dtype=torch.int8).reshape(1, 4, 1, 8),)
        squeeze = "executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims"
        for scale, zero_point, portable_squeezes in (
            (0.25, 0, 0),
            (0.5, 0, 1),
            (0.25, 1, 1),
        ):
            with self.subTest(scale=scale, zero_point=zero_point):
                tester = (
                    Tester(QuantizedSqueeze(scale, zero_point), inputs)
                    .export()
                    .to_edge_transform_and_lower()
                )
                tester.check_count({squeeze: portable_squeezes})
                if portable_squeezes == 0:
                    tester.check_xnnpack_node_count(
                        {"XNNStaticReshape": 1, "XNNConvert": 0}
                    )
                tester.to_executorch().serialize().run_method_and_compare_outputs(
                    inputs=inputs, atol=0, rtol=0
                )

    def test_per_channel_quantization_stays_portable(self):
        class PerChannelSqueeze(torch.nn.Module):
            def __init__(self, output_axis):
                super().__init__()
                self.output_axis = output_axis
                self.register_buffer("scales", torch.tensor([0.25, 0.5, 1.0]))
                self.register_buffer("zero_points", torch.zeros(3, dtype=torch.int64))

            def forward(self, x):
                ops = torch.ops.quantized_decomposed
                x = ops.dequantize_per_channel.default(
                    x, self.scales, self.zero_points, 1, -128, 127, torch.int8
                )
                return ops.quantize_per_channel.default(
                    x.squeeze((0,)),
                    self.scales,
                    self.zero_points,
                    self.output_axis,
                    -128,
                    127,
                    torch.int8,
                )

        # Both axes have three channels after the squeeze. Axis 1 has the same
        # numerical index before and after, but now refers to a different dimension.
        inputs = (torch.arange(9, dtype=torch.int8).reshape(1, 3, 3),)
        for output_axis in (0, 1):
            with self.subTest(output_axis=output_axis):
                (
                    Tester(PerChannelSqueeze(output_axis), inputs)
                    .export()
                    .to_edge_transform_and_lower()
                    .check(
                        ["executorch_exir_dialects_edge__ops_aten_squeeze_copy_dims"]
                    )
                    .run_method_and_compare_outputs(inputs=inputs, atol=0, rtol=0)
                )
