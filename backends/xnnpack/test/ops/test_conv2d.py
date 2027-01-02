# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import unittest
from dataclasses import replace
from typing import Optional

import torch

try:
    import executorch.extension.pybindings.portable_lib  # noqa[F401]
    import executorch.kernels.quantized  # noqa[F401]

    has_quantized_ops = True
except:
    has_quantized_ops = False

from executorch.backends.xnnpack.partition.config.xnnpack_config import (
    ConfigPrecisionType,
)
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
    XNNPACKQuantizer,
)
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer_utils import (
    QuantizationConfig,
)
from executorch.backends.xnnpack.test.test_xnnpack_utils import randomize_bn
from executorch.backends.xnnpack.test.tester import Quantize, Tester
from executorch.backends.xnnpack.test.tester.tester import (
    ToEdgeTransformAndLower,
    xnnpack_graphs,
    xnnpack_node_types,
)
from executorch.exir import to_edge_transform_and_lower
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.export.utils import is_fbcode
from executorch.runtime import Runtime
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e


class Conv2d(torch.nn.Module):
    def __init__(
        self,
        in_channels=2,
        out_channels=1,
        kernel_size=(3, 3),
        stride=(2, 2),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        bias=True,
        padding_mode="zeros",
        batches=1,
        width=8,
        height=8,
        dtype=torch.float,
        transpose=False,
    ):
        super().__init__()
        self.batches = batches
        self.width = width
        self.height = height
        self.in_channels = in_channels
        self.dtype = dtype

        op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
        self.transpose = transpose
        self.conv = op(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        ).to(dtype)

    def forward(self, x):
        return self.conv(x)

    def get_inputs(self):
        return (
            torch.randn(self.batches, self.in_channels, self.height, self.width).to(
                self.dtype
            ),
        )


class Conv2dSeq(torch.nn.Module):
    def __init__(self, transpose=False):
        super().__init__()
        op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
        self.transpose = transpose
        self.first = op(
            in_channels=1,
            out_channels=3,
            kernel_size=(3, 3),
            padding=1,
            bias=False,
        )
        self.second = op(
            in_channels=3,
            out_channels=2,
            kernel_size=(3, 3),
            padding=1,
            bias=False,
        )

    def forward(self, x):
        y = self.first(x)
        return self.second(y)

    def get_inputs(self):
        return (torch.randn(1, 1, 3, 3),)


class Conv2dBatchNorm(torch.nn.Module):
    def __init__(self, transpose=False):
        super().__init__()
        op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
        self.transpose = transpose
        self.conv1 = op(
            2,
            2,
            (2, 2),
            bias=False,
            padding=[1, 1],
            stride=[4, 4],
        )
        self.bn = randomize_bn(2)
        self.hardtanh = torch.nn.Hardtanh()
        self.conv2 = op(
            2,
            2,
            (2, 2),
            bias=False,
            padding=[1, 1],
            stride=[4, 4],
        )

    def forward(self, x):
        y = self.conv1(x)
        y = self.bn(y)
        y = self.hardtanh(y)
        y = self.conv2(y)
        y = self.bn(y)
        y = self.hardtanh(y)
        return y

    def get_inputs(self):
        return (torch.randn(2, 2, 4, 4),)


class Conv2dPermute(torch.nn.Module):
    def __init__(self, permute_order, transpose=False):
        super().__init__()
        op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
        self.transpose = transpose
        self.conv = op(
            2,
            2,
            (2, 2),
            bias=False,
            padding=[2, 2],
            stride=[2, 2],
        )
        self.permute_order = permute_order

    def forward(self, x):
        result = self.conv(x)
        channels_last = torch.permute(result, self.permute_order)
        return channels_last

    def get_inputs(self):
        return (torch.randn(2, 2, 4, 4),)


class Conv3d(torch.nn.Module):
    def __init__(self, stride):
        super().__init__()
        self.conv = torch.nn.Conv3d(2, 2, (2, 2, 2), stride=stride)

    def forward(self, x):
        return self.conv(x)

    def get_inputs(self):
        return (torch.randn(1, 2, 4, 4, 4),)


class Conv2dDQSeq(torch.nn.Module):
    def __init__(self, transpose=False):
        super().__init__()
        op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
        self.first = op(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.second = op(in_channels=8, out_channels=10, kernel_size=3, padding=1)

    def forward(self, x):
        y = self.first(x)
        return self.second(y)

    def get_inputs(self):
        return (torch.randn(1, 3, 8, 8),)


class Conv2dDQParallel(torch.nn.Module):
    def __init__(self, transpose=False):
        super().__init__()
        op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
        self.first = op(in_channels=3, out_channels=8, kernel_size=3, padding=1)
        self.second = op(in_channels=3, out_channels=10, kernel_size=3, padding=1)

    def forward(self, x):
        first = self.first(x)
        second = self.second(x)
        return first, second

    def get_inputs(self):
        return (torch.randn(1, 3, 8, 8),)


class TestConv2d(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    @unittest.skipIf(is_fbcode(), "requires the XNNPACK BF16 convolution kernels")
    def test_bf16_conv2d(self):
        for groups, out_channels, bias in (
            (1, 4, True),
            (2, 4, False),
            (4, 4, True),
            (4, 8, False),
        ):
            with self.subTest(groups=groups, out_channels=out_channels, bias=bias):
                model = Conv2d(
                    in_channels=4,
                    out_channels=out_channels,
                    groups=groups,
                    bias=bias,
                    dtype=torch.bfloat16,
                )
                tester = (
                    Tester(
                        model.eval(),
                        model.get_inputs(),
                        dynamic_shapes=(
                            {2: torch.export.Dim("height", min=5, max=12)},
                        ),
                    )
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower([XnnpackPartitioner(enable_bf16=True)])
                    )
                    .check_xnnpack_node_count(
                        {"XNNDepthwiseConv2d" if groups == 4 else "XNNConv2d": 1}
                    )
                    .to_executorch()
                    .serialize()
                )
                program = Runtime.get().load_program(tester.get_artifact())
                method = program.load_method("forward")
                for height in (5, 12, 8):
                    x = torch.randn(1, 4, height, 8, dtype=torch.bfloat16)
                    (result,) = method.execute((x,))
                    torch.testing.assert_close(result, model(x), atol=0.01, rtol=0.01)

    @unittest.skipIf(is_fbcode(), "requires the XNNPACK BF16 convolution kernels")
    def test_bf16_conv2d_fused_relu_then_fp32(self):
        class ConvReluFloat(torch.nn.Conv2d):
            def forward(self, x):
                return super().forward(x).relu().float()

        for groups in (1, 2):
            with self.subTest(groups=groups):
                model = ConvReluFloat(
                    2, 2, (1, 2), groups=groups, bias=False
                ).bfloat16()
                with torch.no_grad():
                    model.weight.zero_()
                    model.weight[:, 0, 0, :] = torch.tensor([1.0, 2.0**-9])
                # Both positive windows round to 1. The middle window, 1 - 2^-9,
                # is a tie that distinguishes nearest-even from truncation.
                # The negative window must be clamped to zero.
                x = torch.tensor([1, 1, -1, -1], dtype=torch.bfloat16).repeat(
                    1, 2, 2, 1
                )
                (
                    Tester(model.eval(), (x,))
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower([XnnpackPartitioner(enable_bf16=True)])
                    )
                    .check_node_count({exir_ops.edge.aten.relu.default: 0})
                    .check_xnnpack_node_count(
                        {
                            "XNNDepthwiseConv2d" if groups == 2 else "XNNConv2d": 1,
                            "XNNClamp": 0,
                            "XNNConvert": 1,
                        }
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=(x,), atol=0, rtol=0)
                )

    def test_conv2d_static_bias_with_non_static_linear_weights(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                if dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("requires the XNNPACK BF16 convolution kernels")
                model = torch.nn.Conv2d(3, 4, 3).eval().to(dtype)
                tester = (
                    Tester(model, (torch.randn(2, 3, 5, 7, dtype=dtype),))
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower(
                            [
                                XnnpackPartitioner(
                                    enable_bf16=True,
                                    force_non_static_weights_for_f32_linear=True,
                                )
                            ]
                        )
                    )
                    .check_xnnpack_node_count({"XNNConv2d": 1})
                )
                self.assertFalse(
                    tester.get_artifact().exported_program().graph_signature.parameters
                )
                (
                    tester.to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(atol=0.01, rtol=0.01)
                )

    def test_conv2d_shared_bias(self):
        class ConvSharedBias(torch.nn.Conv2d):
            def __init__(self):
                super().__init__(4, 4, 3)
                self.proj = torch.nn.Linear(5, 4, bias=False)

            def forward(self, x):
                y = super().forward(x) + self.bias.view(1, -1, 1, 1)
                return torch.nn.functional.linear(
                    super().forward(y), self.proj.weight, self.bias
                )

        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                if dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("requires the XNNPACK BF16 convolution kernels")
                model = ConvSharedBias().eval().to(dtype)
                inputs = (torch.randn(2, 4, 7, 9, dtype=dtype),)
                tester = (
                    Tester(model, inputs)
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower([XnnpackPartitioner(enable_bf16=True)])
                    )
                    .check_xnnpack_node_count(
                        {"XNNConv2d": 2, "XNNAdd": 1, "XNNFullyConnected": 1}
                    )
                )
                (graph,) = xnnpack_graphs(
                    tester.get_artifact().exported_program().graph_module
                )
                left, right = [
                    n["xnode_union"]["bias_id"]
                    for n in graph["xnodes"]
                    if n["xnode_union_type"] == "XNNConv2d"
                ]
                self.assertEqual(left, right)
                (view,) = [
                    n["xnode_union"]
                    for n in graph["xnodes"]
                    if n["xnode_union_type"] == "XNNStaticReshape"
                ]
                self.assertNotEqual(left, view["input_id"])
                (fc_bias,) = [
                    n["xnode_union"]["bias_id"]
                    for n in graph["xnodes"]
                    if n["xnode_union_type"] == "XNNFullyConnected"
                ]
                self.assertEqual(
                    fc_bias, left if dtype == torch.bfloat16 else view["input_id"]
                )
                tester.to_executorch().serialize().run_method_and_compare_outputs(
                    inputs=inputs, atol=0.015, rtol=0.01
                )

    def test_shared_conv2d_filter_layout(self):
        class SharedFilter(torch.nn.Conv2d):
            def forward(self, x):
                return super().forward(x) + self.weight.view(1, 4, 3, 9)

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                if dtype == torch.bfloat16 and is_fbcode():
                    self.skipTest("requires the XNNPACK BF16 convolution kernels")
                # OIHW and OHWI have identical dimensions here but different bytes.
                model = SharedFilter(3, 4, 3).eval().to(dtype)
                inputs = (torch.randn(1, 3, 5, 11, dtype=dtype),)
                (
                    Tester(model, inputs)
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower([XnnpackPartitioner(enable_bf16=True)])
                    )
                    .check_xnnpack_node_count(
                        {"XNNConv2d": 1, "XNNAdd": 1, "XNNStaticReshape": 1}
                    )
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(inputs=inputs, atol=0.01, rtol=0.01)
                )

    def test_bf16_conv2d_fallback(self):
        for transpose, enable_bf16 in ((False, False), (True, True)):
            with self.subTest(transpose=transpose, enable_bf16=enable_bf16):
                model = Conv2d(transpose=transpose, dtype=torch.bfloat16)
                (
                    Tester(model.eval(), model.get_inputs())
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower(
                            [XnnpackPartitioner(enable_bf16=enable_bf16)]
                        )
                    )
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 0})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(atol=0.01, rtol=0.01)
                )

    def _test(
        self,
        m: torch.nn.Module,
        quant_config: Optional[QuantizationConfig] = None,
        conv_count=1,
        dtype: torch.dtype = torch.float,
        check_quantized=True,
    ):
        # pyre-fixme[29]: `Union[torch._tensor.Tensor,
        #  torch.nn.modules.module.Module]` is not a function.
        tester = Tester(m.eval(), m.get_inputs())

        if quant_config is not None:
            tester = tester.quantize(Quantize(quantization_config=quant_config))
            if check_quantized:
                tester.check(["torch.ops.quantized_decomposed"])

        op = (
            "torch.ops.aten.conv2d"
            if not m.transpose
            else "torch.ops.aten.conv_transpose2d"
        )

        (tester.export().check_count({op: conv_count}).to_edge_transform_and_lower())

        (
            tester.check_not(
                ["executorch_exir_dialects_edge__ops_aten_convolution_default"]
            )
            .check_not(
                [
                    "executorch_exir_dialects_edge__ops__native_batch_norm_legit_no_training_default"
                ]
            )
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=2)
        )

    def _test_dq(
        self,
        m: torch.nn.Module,
        conv_count=1,
        dynamic_shapes=None,
    ):
        quant_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=True,
        )

        DynamicallyQuantizedPartitioner = XnnpackPartitioner(
            config_precisions=ConfigPrecisionType.DYNAMIC_QUANT, per_op_mode=True
        )

        tester = Tester(m, m.get_inputs(), dynamic_shapes=dynamic_shapes)
        tester.quantize(Quantize(quantization_config=quant_config))
        tester.export()
        tester.check(["torch.ops.quantized_decomposed.choose_qparams"])
        tester.to_edge_transform_and_lower(
            ToEdgeTransformAndLower([DynamicallyQuantizedPartitioner])
        )
        tester.check_count(
            {"torch.ops.higher_order.executorch_call_delegate": conv_count}
        )
        tester.check_not(["executorch_exir_dialects_edge__ops_aten_conv2d_default"])
        tester.to_executorch()
        tester.serialize()
        tester.run_method_and_compare_outputs(qtol=2)

    def test_quantized_conv2d_dequantized_dtype(self):
        class QuantizedConv(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.dtype = dtype
                self.register_buffer(
                    "weight",
                    (torch.arange(72) % 7 - 3).reshape(4, 2, 3, 3).to(torch.int8),
                )

            def forward(self, x):
                ops = torch.ops.quantized_decomposed
                x = ops.dequantize_per_tensor.default(
                    x, 0.25, 0, -128, 127, torch.int8, out_dtype=self.dtype
                )
                weight = ops.dequantize_per_tensor.default(
                    self.weight, 0.125, 0, -128, 127, torch.int8, out_dtype=self.dtype
                )
                return ops.quantize_per_tensor.default(
                    torch.nn.functional.conv2d(x, weight),
                    0.03125,
                    0,
                    -128,
                    127,
                    torch.int8,
                )

        inputs = ((torch.arange(50) % 11 - 5).reshape(1, 2, 5, 5).to(torch.int8),)
        for dtype, portable_convs in ((torch.float32, 0), (torch.bfloat16, 1)):
            with self.subTest(dtype=dtype):
                tester = (
                    Tester(QuantizedConv(dtype), inputs)
                    .export()
                    .to_edge_transform_and_lower(
                        ToEdgeTransformAndLower([XnnpackPartitioner(enable_bf16=True)])
                    )
                    .check_node_count(
                        {exir_ops.edge.aten.convolution.default: portable_convs}
                    )
                )
                counts = xnnpack_node_types(
                    tester.get_artifact().exported_program().graph_module
                )
                self.assertEqual(counts["XNNConv2d"], 1 - portable_convs)
                if portable_convs:
                    self.assertEqual(counts["XNNConvert"], 3)
                tester.to_executorch().serialize().run_method_and_compare_outputs(
                    inputs=inputs, atol=0, rtol=0
                )

    def test_fp16_conv2d(self) -> None:
        for transpose in (True, False):
            for has_bias in (True, False):
                self._test(
                    Conv2d(bias=has_bias, dtype=torch.float16, transpose=transpose)
                )

    def test_fp32_conv2d(self) -> None:
        for transpose in (True, False):
            for has_bias in (True, False):
                self._test(Conv2d(bias=has_bias, transpose=transpose))

    def test_fp32_conv2d_single_element_spatial_params(self) -> None:
        # ATen broadcasts a single stride/padding/dilation value over every
        # spatial dim, so a 2d conv can carry length-1 spatial params.
        for transpose in (True, False):
            self._test(
                Conv2d(
                    kernel_size=(3, 3),
                    stride=(2,),
                    padding=(1,),
                    transpose=transpose,
                )
            )

    def test_fp32_conv2d_single_element_dilation(self) -> None:
        self._test(
            Conv2d(
                kernel_size=(3, 3),
                stride=(1,),
                padding=(1,),
                dilation=(2,),
            )
        )

    def test_fp32_conv3d_single_element_stride_doesnt_partition(self) -> None:
        # XNNPACK has no conv3d support, and a length-1 stride must not make a 3d
        # conv look 1d or 2d to the partitioner.
        m = Conv3d(stride=(2,))
        (
            Tester(m, m.get_inputs())
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 0})
            .run_method_and_compare_outputs()
        )

    def test_qs8_quantizer_skips_conv3d(self) -> None:
        # XNNPACK has no conv3d support, so its quantizer leaves 3d convs in float,
        # with or without a fused relu. The same model in 2d gets its activations
        # and weights quantized. The weights are quantized ahead of time, so only
        # their dequantize nodes remain.
        quant_config = get_symmetric_quantization_config(is_per_channel=True)
        ops = "torch.ops.quantized_decomposed"
        for dims, conv, conv_transpose, quantized_activations, quantized_weights in (
            (2, torch.nn.Conv2d, torch.nn.ConvTranspose2d, 4, 3),
            (3, torch.nn.Conv3d, torch.nn.ConvTranspose3d, 0, 0),
        ):
            m = torch.nn.Sequential(
                conv(2, 2, 2), torch.nn.ReLU(), conv(2, 2, 2), conv_transpose(2, 2, 2)
            )
            (
                Tester(m.eval(), (torch.randn([1, 2] + [4] * dims),))
                .quantize(Quantize(quantization_config=quant_config))
                .export()
                .check_count(
                    {
                        f"{ops}.quantize_per_tensor.default": quantized_activations,
                        f"{ops}.dequantize_per_tensor.default": quantized_activations,
                        f"{ops}.quantize_per_channel.default": 0,
                        f"{ops}.dequantize_per_channel.default": quantized_weights,
                    }
                )
            )

    def test_fp32_conv2d_permute(self) -> None:
        for transpose in (True, False):
            for perm_order in list(itertools.permutations([0, 1, 2, 3])):
                self._test(Conv2dPermute(perm_order, transpose=transpose))

    def test_qs8_conv2d_test(self) -> None:
        for transpose in (True, False):
            for has_bias in (True, False):
                self._test(
                    Conv2d(bias=has_bias, transpose=transpose),
                    quant_config=get_symmetric_quantization_config(),
                )

    def test_qs8_conv2d_per_channel(self) -> None:
        for transpose in (True, False):
            self._test(
                Conv2d(transpose=transpose),
                quant_config=get_symmetric_quantization_config(is_per_channel=True),
            )

    def test_qs8_conv2d_float_output(self) -> None:
        # XNNPACK leaves out a quantized conv whose output is not quantized. The
        # quantize and dequantize of its input then run in a delegate of their own.
        quant_config = replace(
            get_symmetric_quantization_config(is_per_channel=True),
            output_activation=None,
        )
        m = Conv2d()
        (
            Tester(m.eval(), m.get_inputs())
            .quantize(Quantize(quantization_config=quant_config))
            .export()
            .to_edge_transform_and_lower()
            .check(["executorch_exir_dialects_edge__ops_aten_convolution_default"])
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_qs8_conv2d_even_kernel_same_padding(self) -> None:
        # An even-kernel 'same'-padding conv decomposes into
        # dequant -> constant_pad_nd -> convolution. The pad and conv are pulled
        # into one partition and both delegate (the pad as a quantized
        # XNNStaticConstantPad), so neither survives in the top-level graph.
        for has_bias in (True, False):
            m = Conv2d(
                in_channels=2,
                out_channels=4,
                kernel_size=(4, 4),
                stride=(1, 1),
                padding="same",
                bias=has_bias,
            )
            tester = Tester(m.eval(), m.get_inputs())
            tester.quantize(
                Quantize(quantization_config=get_symmetric_quantization_config())
            )
            (
                tester.export()
                .check_count({"torch.ops.aten.conv2d": 1})
                .to_edge_transform_and_lower()
                .check_not(
                    [
                        "executorch_exir_dialects_edge__ops_aten_convolution_default",
                        "executorch_exir_dialects_edge__ops_aten_constant_pad_nd_default",
                    ]
                )
                .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                .to_executorch()
                .serialize()
                .run_method_and_compare_outputs(qtol=2)
            )

    def test_qs8_conv2d_depthwise_even_kernel_same_padding(self) -> None:
        # Depthwise is a standard (non-transposed) 2D conv, so its even-'same' pad
        # is delegated alongside the conv too. Assert it still fully delegates and is
        # numerically correct.
        m = Conv2d(
            in_channels=4,
            out_channels=4,
            groups=4,
            kernel_size=(4, 4),
            stride=(1, 1),
            padding="same",
        )
        tester = Tester(m.eval(), m.get_inputs())
        tester.quantize(
            Quantize(quantization_config=get_symmetric_quantization_config())
        )
        (
            tester.export()
            .check_count({"torch.ops.aten.conv2d": 1})
            .to_edge_transform_and_lower()
            .check_not(
                [
                    "executorch_exir_dialects_edge__ops_aten_convolution_default",
                    "executorch_exir_dialects_edge__ops_aten_constant_pad_nd_default",
                ]
            )
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=2)
        )

    class EvenSamePadFlatten(torch.nn.Module):
        # Reproduces the failure where an even-kernel 'same' conv is followed by a
        # shape-dependent op. The flatten bakes a fixed view over the conv's padded
        # output extent; if the pad's spatial contribution is dropped from the graph
        # the conv output shrinks and the view becomes invalid.
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 16, (2, 1), padding="same")

        def forward(self, x):
            out = torch.reshape(x, (1, 1, 256, 1))
            out = self.conv(out)
            return torch.flatten(out, 1)

        def get_inputs(self):
            return (torch.randn(1, 1, 256, 1),)

    def test_fp32_even_kernel_same_padding_flatten(self) -> None:
        m = self.EvenSamePadFlatten().eval()
        (
            Tester(m, m.get_inputs())
            .export()
            .to_edge_transform_and_lower()
            .check_not(
                [
                    "executorch_exir_dialects_edge__ops_aten_convolution_default",
                    "executorch_exir_dialects_edge__ops_aten_constant_pad_nd_default",
                ]
            )
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_qs8_even_kernel_same_padding_flatten(self) -> None:
        m = self.EvenSamePadFlatten().eval()
        (
            Tester(m, m.get_inputs())
            .quantize(Quantize(quantization_config=get_symmetric_quantization_config()))
            .export()
            .to_edge_transform_and_lower()
            .check_not(
                [
                    "executorch_exir_dialects_edge__ops_aten_convolution_default",
                    "executorch_exir_dialects_edge__ops_aten_constant_pad_nd_default",
                ]
            )
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=2)
        )

    def test_fp32_conv2d_seq(self) -> None:
        for transpose in (True, False):
            self._test(Conv2dSeq(transpose=transpose), conv_count=2)

    def test_qs8_conv2d_seq(self) -> None:
        for transpose in (True, False):
            self._test(
                Conv2dSeq(transpose=transpose),
                conv_count=2,
                quant_config=get_symmetric_quantization_config(),
            )

    def test_fp32_conv2d_single_int_params(self):
        self._test(
            Conv2d(
                kernel_size=3,
                stride=2,
                padding="valid",
                dilation=1,
            )
        )

    def test_fp32_conv2d_depthwise(self):
        # Depthwise Convolution Requirements:
        # - Groups must equal In Channels
        # - Out Channels must be a positive multiple of In Channels
        for transpose in (True, False):
            self._test(
                Conv2d(groups=2, in_channels=2, out_channels=6, transpose=transpose)
            )

    def test_qs8_conv2d_depthwise(self):
        self._test(
            Conv2d(groups=2, in_channels=2, out_channels=6),
            quant_config=get_symmetric_quantization_config(),
        )

    def test_fp32_conv2d_bn(self):
        class Conv2dBatchNorm(torch.nn.Module):
            def __init__(
                self, in_features: int, out_features: int, kernel_size, transpose=False
            ):
                super().__init__()
                op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
                self.transpose = transpose
                self.conv2d = op(in_features, out_features, kernel_size)
                self.bn = randomize_bn(out_features)
                self.in_features = in_features
                self.kernel_size = kernel_size

            def forward(self, x):
                y = self.conv2d(x)
                y = self.bn(y)
                return y

            def get_inputs(self):
                return (
                    torch.randn(
                        2,
                        self.in_features,
                        self.kernel_size[0] * 2,
                        self.kernel_size[1] * 2,
                    ),
                )

        for transpose in (True, False):
            self._test(
                Conv2dBatchNorm(
                    in_features=2,
                    out_features=2,
                    kernel_size=(2, 2),
                    transpose=transpose,
                )
            )

    def test_fp32_conv2d_bn_hardtanh_mean_sequence(self):
        """
        This test makes sure that we can fuse batchnorm and hardtanh
        even with inserting copy nodes at some spots in the graph to change
        memory format
        """

        class Conv2dBatchNormHardTanh(torch.nn.Module):
            def __init__(
                self, in_channels: int, out_channels: int, kernel_size, transpose=False
            ):
                super().__init__()
                op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
                self.transpose = transpose
                self.conv = op(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=[1, 1],
                    stride=[2, 2],
                )
                self.in_channels = in_channels
                self.native_batchnorm = torch.nn.BatchNorm2d(out_channels)
                self.hardtanh = torch.nn.Hardtanh(min_val=0, max_val=6)

            def forward(self, x):
                x = self.conv(x)
                x = self.native_batchnorm(x)
                x = self.hardtanh(x)
                x = torch.mean(x, (-1, -2), keepdim=True)
                return x

            def get_inputs(self):
                return (torch.randn(2, self.in_channels, 8, 8),)

        for transpose in (True, False):
            self._test(
                Conv2dBatchNormHardTanh(
                    in_channels=2,
                    out_channels=1,
                    kernel_size=(2, 2),
                    transpose=transpose,
                )
            )

    def test_qs8_conv2d_bn(self):
        for transpose in (True, False):
            self._test(
                Conv2dBatchNorm(transpose=transpose),
                quant_config=get_symmetric_quantization_config(),
                conv_count=2,
            )

    def test_qs8_conv2d_relu(self):
        class ConvReLU(torch.nn.Module):
            def __init__(self, transpose=False):
                super().__init__()
                op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
                self.transpose = transpose
                self.conv1 = op(
                    2,
                    2,
                    (2, 2),
                    bias=False,
                    padding=[1, 1],
                    stride=[4, 4],
                )
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                y = self.conv1(x)
                y = self.relu(y)
                return y

            def get_inputs(self):
                return (torch.randn(2, 2, 4, 4),)

        for transpose in (True, False):
            self._test(
                ConvReLU(transpose=transpose),
                quant_config=get_symmetric_quantization_config(is_per_channel=True),
            )

    def test_qs8_conv2d_dw_relu(self):
        # Depthwise Convolution Requirements:
        # - Groups must equal In Channels
        # - Out Channels must be a positive multiple of In Channels
        groups = 2
        stride = [2, 2]
        padding = [1, 1]
        dilation = [1, 1]
        in_channels = groups
        out_channels = 3 * in_channels
        width = 8
        height = 8
        batches = 1

        class ModelConvReLU(torch.nn.Module):
            def __init__(self, transpose=False):
                super().__init__()
                op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
                self.transpose = transpose
                self.conv1 = op(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=(3, 3),
                    stride=stride,
                    padding=padding,
                    groups=groups,
                    dilation=dilation,
                    bias=True,
                )
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                y = self.conv1(x)
                y = self.relu(y)
                return y

            def get_inputs(self):
                return (torch.randn(batches, in_channels, height, width) * 11,)

        for per_channel_quant in (False, True):
            model = ModelConvReLU()
            self._test(
                model,
                quant_config=get_symmetric_quantization_config(
                    is_per_channel=per_channel_quant
                ),
            )

    def test_qs8_conv2d_relu_seq(self):
        class ConvReLUSeq(torch.nn.Module):
            def __init__(self, transpose=False):
                super().__init__()
                op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
                self.transpose = transpose
                self.model = torch.nn.Sequential(
                    op(1, 1, 1),
                    torch.nn.ReLU(),
                    op(1, 64, 1),
                    torch.nn.ReLU(),
                )

            def forward(self, x):
                return self.model(x)

            def get_inputs(self):
                return (torch.randn(1, 1, 1, 1),)

        for transpose in (True, False):
            self._test(
                ConvReLUSeq(transpose=transpose),
                quant_config=get_symmetric_quantization_config(),
                conv_count=2,
            )

    def test_qs8_conv2d_relu_multi_users(self):
        class Conv2dReluMultiUsers(torch.nn.Module):
            def __init__(self, transpose=False):
                super().__init__()
                op = torch.nn.ConvTranspose2d if transpose else torch.nn.Conv2d
                self.transpose = transpose
                self.conv1 = op(1, 1, 1)
                self.conv2 = op(1, 64, 1)
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                conv_default = self.conv1(x)
                y = self.relu(conv_default)
                conv_default_2 = self.conv2(y)
                return conv_default + conv_default_2

            def get_inputs(self):
                return (torch.randn(1, 1, 1, 1),)

        for transpose in (True, False):
            self._test(
                Conv2dReluMultiUsers(transpose=transpose),
                quant_config=get_symmetric_quantization_config(),
                conv_count=2,
            )

    def test_qs8_conv_transpose_2d_quantize_per_channel_multi_axis(self):
        class PerChannelConvTranspose2d(torch.nn.Module):
            def __init__(self, input_channels, output_channels, groups, axis):
                super().__init__()
                self.input_channels = input_channels
                self.output_channels = output_channels
                self.axis = axis
                self.groups = groups
                self.transpose = True
                self.weights = torch.nn.Parameter(
                    torch.randint(
                        low=-127,
                        high=127,
                        size=(input_channels, output_channels // groups, 4, 4),
                    ).type(dtype=torch.int8),
                    requires_grad=False,
                )

                axis_size = self.weights.shape[axis]
                self.scale = torch.nn.Parameter(torch.ones(axis_size) * 0.12345)
                self.zero_point = torch.nn.Parameter(
                    torch.zeros((axis_size,), dtype=torch.int64), requires_grad=False
                )

            def forward(self, x):
                dequantize_weights = (
                    exir_ops.edge.quantized_decomposed.dequantize_per_channel.default(
                        self.weights,
                        self.scale,
                        self.zero_point,
                        self.axis,
                        -127,
                        127,
                        torch.int8,
                    )
                )
                dequantize_input = (
                    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default(
                        x, 0.12345, 0, -127, 127, torch.int8
                    )
                )
                x = torch.nn.functional.conv_transpose2d(
                    dequantize_input, dequantize_weights, groups=self.groups
                )

                return exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default(
                    exir_ops.edge.quantized_decomposed.quantize_per_tensor.default(
                        x,
                        0.12345,
                        0,
                        -127,
                        127,
                        torch.int8,
                    ),
                    0.12345,
                    0,
                    -127,
                    127,
                    torch.int8,
                )

            def get_inputs(self):
                return (
                    torch.randint(
                        low=-127, high=127, size=(3, self.input_channels, 4, 4)
                    ).type(dtype=torch.int8),
                )

        for groups in (1, 2):
            for ch_axis in (1, 2):
                if ch_axis == 1 and groups == 1:
                    self._test(
                        PerChannelConvTranspose2d(
                            3 * groups, 5 * groups, groups, ch_axis
                        ),  # ch_axis=0
                        quant_config=None,
                        conv_count=1,
                    )
                else:
                    # XNNPACK leaves this conv out, and the quantize and dequantize
                    # nodes around it then run in delegates of their own.
                    m = PerChannelConvTranspose2d(
                        3 * groups, 5 * groups, groups, ch_axis
                    )
                    (
                        Tester(m.eval(), m.get_inputs())
                        .export()
                        .to_edge_transform_and_lower()
                        .check(
                            [
                                "executorch_exir_dialects_edge__ops_aten_convolution_default"
                            ]
                        )
                        .check_count(
                            {"torch.ops.higher_order.executorch_call_delegate": 2}
                        )
                        .to_executorch()
                        .serialize()
                        .run_method_and_compare_outputs(qtol=1)
                    )

    def test_fp32_tconv_output_padding(self):
        """Test transposed convolution with non-zero output padding."""

        class TConv2dOutputPadding(torch.nn.Module):
            def __init__(self, output_padding):
                super().__init__()
                self.transpose = True
                self.conv = torch.nn.ConvTranspose2d(
                    in_channels=2,
                    out_channels=1,
                    kernel_size=(3, 3),
                    stride=(2, 2),
                    padding=(1, 1),
                    output_padding=output_padding,
                    dilation=(1, 1),
                    groups=1,
                    bias=True,
                ).to(torch.float)

            def forward(self, x):
                return self.conv(x)

            def get_inputs(self):
                return (torch.randn(1, 2, 8, 8),)

        # Test asymmetric output padding (0, 1)
        self._test(TConv2dOutputPadding(output_padding=(0, 1)))

        # Test symmetric output padding (1, 1)
        self._test(TConv2dOutputPadding(output_padding=(1, 1)))

    def test_qs8_tconv_output_padding(self):
        """Test quantized transposed convolution with non-zero output padding."""

        class TConv2dOutputPadding(torch.nn.Module):
            def __init__(self, output_padding):
                super().__init__()
                self.transpose = True
                self.conv = torch.nn.ConvTranspose2d(
                    in_channels=2,
                    out_channels=1,
                    kernel_size=(3, 3),
                    stride=(2, 2),
                    padding=(1, 1),
                    output_padding=output_padding,
                    dilation=(1, 1),
                    groups=1,
                    bias=True,
                ).to(torch.float)

            def forward(self, x):
                return self.conv(x)

            def get_inputs(self):
                return (torch.randn(1, 2, 8, 8),)

        # Test asymmetric output padding (0, 1) with quantization
        self._test(
            TConv2dOutputPadding(output_padding=(0, 1)),
            quant_config=get_symmetric_quantization_config(),
        )

        # Test symmetric output padding (1, 1) with quantization
        self._test(
            TConv2dOutputPadding(output_padding=(1, 1)),
            quant_config=get_symmetric_quantization_config(),
        )

    def test_fp32_tconv_output_padding_large_stride(self):
        """Test transposed convolution with larger output padding and stride values."""

        class TConv2dLargeOutputPadding(torch.nn.Module):
            def __init__(self, stride, output_padding):
                super().__init__()
                self.transpose = True
                self.conv = torch.nn.ConvTranspose2d(
                    in_channels=8,
                    out_channels=16,
                    kernel_size=(5, 5),
                    stride=stride,
                    padding=(2, 2),
                    output_padding=output_padding,
                    dilation=(1, 1),
                    groups=1,
                    bias=True,
                ).to(torch.float)

            def forward(self, x):
                return self.conv(x)

            def get_inputs(self):
                return (torch.randn(2, 8, 16, 16),)

        # Test with stride=4 and output_padding=(3, 3) - maximum valid for stride 4
        self._test(TConv2dLargeOutputPadding(stride=(4, 4), output_padding=(3, 3)))

        # Test with stride=3 and asymmetric output_padding=(2, 1)
        self._test(TConv2dLargeOutputPadding(stride=(3, 3), output_padding=(2, 1)))

        # Test with asymmetric stride and output_padding
        self._test(TConv2dLargeOutputPadding(stride=(4, 3), output_padding=(3, 2)))

    def test_fp32_tconv_output_padding_various_shapes(self):
        """Test transposed convolution with output padding on various input shapes."""

        class TConv2dVariousShapes(torch.nn.Module):
            def __init__(
                self,
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                output_padding,
                height,
                width,
            ):
                super().__init__()
                self.transpose = True
                self.height = height
                self.width = width
                self.in_channels = in_channels
                self.conv = torch.nn.ConvTranspose2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    output_padding=output_padding,
                    dilation=(1, 1),
                    groups=1,
                    bias=True,
                ).to(torch.float)

            def forward(self, x):
                return self.conv(x)

            def get_inputs(self):
                return (torch.randn(1, self.in_channels, self.height, self.width),)

        # Test with larger kernel (7x7), stride=2, output_padding=1
        self._test(
            TConv2dVariousShapes(
                in_channels=3,
                out_channels=32,
                kernel_size=(7, 7),
                stride=(2, 2),
                padding=(3, 3),
                output_padding=(1, 1),
                height=32,
                width=32,
            )
        )

        # Test with rectangular kernel and asymmetric output padding
        self._test(
            TConv2dVariousShapes(
                in_channels=16,
                out_channels=8,
                kernel_size=(3, 5),
                stride=(2, 3),
                padding=(1, 2),
                output_padding=(1, 2),
                height=24,
                width=32,
            )
        )

        # Test with small spatial dimensions but larger output padding
        self._test(
            TConv2dVariousShapes(
                in_channels=4,
                out_channels=4,
                kernel_size=(4, 4),
                stride=(4, 4),
                padding=(0, 0),
                output_padding=(3, 3),
                height=4,
                width=4,
            )
        )

        # Test with batch size > 1 and asymmetric everything
        model = TConv2dVariousShapes(
            in_channels=6,
            out_channels=12,
            kernel_size=(5, 3),
            stride=(3, 2),
            padding=(2, 1),
            output_padding=(2, 1),
            height=20,
            width=15,
        )
        # Override get_inputs to use larger batch
        model.get_inputs = lambda: (torch.randn(4, 6, 20, 15),)
        self._test(model)

    def test_dq_conv2d(self) -> None:
        model = Conv2d(
            in_channels=3,
            out_channels=10,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(0, 0),
            batches=1,
            width=8,
            height=8,
        )
        self._test_dq(model)

    def test_dq_conv2d_relu(self) -> None:
        class Conv2dRelu(Conv2d):
            def forward(self, x):
                return super().forward(x).relu()

        for transpose, with_relu in itertools.product((False, True), repeat=2):
            with self.subTest(transpose=transpose, with_relu=with_relu):
                conv = Conv2dRelu if with_relu else Conv2d
                model = conv(
                    in_channels=3,
                    out_channels=8,
                    stride=(1, 1),
                    transpose=transpose,
                ).eval()
                self._test_dq(model)

    def test_dq_conv2d_2bit_weights_not_delegated(self) -> None:
        model = Conv2d(
            in_channels=3,
            out_channels=10,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(0, 0),
            batches=1,
            width=8,
            height=8,
        )
        quant_config = get_symmetric_quantization_config(
            is_per_channel=True,
            is_dynamic=True,
            weight_qmin=-2,
            weight_qmax=1,
        )
        partitioner = XnnpackPartitioner(
            config_precisions=ConfigPrecisionType.DYNAMIC_QUANT, per_op_mode=True
        )
        (
            Tester(model, model.get_inputs())
            .quantize(Quantize(quantization_config=quant_config))
            .export()
            .to_edge_transform_and_lower(ToEdgeTransformAndLower([partitioner]))
            .check_not(["torch.ops.higher_order.executorch_call_delegate"])
            .check(["executorch_exir_dialects_edge__ops_aten_convolution_default"])
        )

    def test_dq_conv2d_seq(self) -> None:
        model = Conv2dDQSeq()
        conv_count = sum(1 for m in model.modules() if type(m) is torch.nn.Conv2d)
        self._test_dq(model, conv_count)

    def test_dq_conv2d_parallel(self) -> None:
        model = Conv2dDQParallel()
        conv_count = sum(1 for m in model.modules() if type(m) is torch.nn.Conv2d)
        self._test_dq(model, conv_count)

    def test_dq_conv2d_shared_input(self) -> None:
        class SharedInput(torch.nn.Module):
            def __init__(self, spatial, stride, pointwise_first):
                super().__init__()
                layers = [
                    spatial(8, 8, 3),
                    torch.nn.Conv2d(8, 8, 1, stride=stride),
                    torch.nn.Conv2d(8, 8, 1, stride=stride, dilation=2),
                ]
                self.layers = torch.nn.ModuleList(
                    layers[::-1] if pointwise_first else layers
                )

            def forward(self, x):
                return tuple(layer(x) for layer in self.layers)

        config = get_symmetric_quantization_config(is_per_channel=True, is_dynamic=True)
        # These pixel values are representable at both image and pixel granularity.
        inputs = (
            torch.arange(256, dtype=torch.float32).repeat(8, 1).reshape(1, 8, 16, 16),
        )
        for spatial, stride, pointwise_first in itertools.product(
            (torch.nn.Conv2d, torch.nn.ConvTranspose2d), (1, 2), (False, True)
        ):
            with self.subTest(
                spatial=spatial.__name__, stride=stride, pointwise_first=pointwise_first
            ):
                model = SharedInput(spatial, stride, pointwise_first).eval()
                # Tester's Quantize runs DuplicateDynamicQuantChainPass, which
                # would give each convolution its own input and mask the bug.
                prepared = prepare_pt2e(
                    torch.export.export(model, inputs).module(),
                    XNNPACKQuantizer().set_global(config),
                )
                prepared(*inputs)
                quantized = convert_pt2e(prepared)
                program = to_edge_transform_and_lower(
                    torch.export.export(quantized, inputs),
                    partitioner=[XnnpackPartitioner()],
                )
                # All three convolutions must share one delegate.
                (graph,) = xnnpack_graphs(program.exported_program().graph_module)
                method = (
                    Runtime.get()
                    .load_program(program.to_executorch().buffer)
                    .load_method("forward")
                )
                actual = method.execute(inputs)
                expected = quantized(*inputs)
                torch.testing.assert_close(
                    tuple(actual), expected, atol=1e-3, rtol=1e-3
                )
                converts = [
                    n["xnode_union"]
                    for n in graph["xnodes"]
                    if n["xnode_union_type"] == "XNNConvert"
                ]
                self.assertEqual(len(converts), 2 if stride == 1 else 1)
                self.assertEqual(len({n["input_id"] for n in converts}), 1)
                self.assertEqual(len(graph["input_ids"]), 1)
                for convert in converts:
                    value = graph["xvalues"][convert["output_id"]]["xvalue_union"]
                    self.assertEqual(value["quant_params"]["num_nonbatch_dims"], 3)

                convs = [
                    n["xnode_union"]
                    for n in graph["xnodes"]
                    if n["xnode_union_type"] in ("XNNConv2d", "XNNConvTranspose2d")
                ]
                self.assertEqual(len(convs), 3)
                self.assertEqual(
                    {c["input1_id"] for c in convs}, {n["output_id"] for n in converts}
                )
                first, second = [
                    c["input1_id"] for c in convs if c["kernel_height"] == 1
                ]
                self.assertEqual(first, second)

    def test_dq_conv2d_transpose(self) -> None:
        model = Conv2d(
            in_channels=3,
            out_channels=10,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(0, 0),
            batches=1,
            width=8,
            height=8,
            transpose=True,
        )
        self._test_dq(model)

    def test_dq_conv2d_transpose_seq(self) -> None:
        model = Conv2dDQSeq(transpose=True)
        conv_count = sum(
            1 for m in model.modules() if type(m) is torch.nn.ConvTranspose2d
        )
        self._test_dq(model, conv_count)

    def test_dq_conv2d_transpose_parallel(self) -> None:
        model = Conv2dDQParallel(transpose=True)
        conv_count = sum(
            1 for m in model.modules() if type(m) is torch.nn.ConvTranspose2d
        )
        self._test_dq(model, conv_count)
