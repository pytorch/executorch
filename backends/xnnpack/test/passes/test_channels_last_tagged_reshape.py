# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-unsafe

import unittest

import torch
from executorch.backends.test.harness.stages.stage import StageType
from executorch.backends.xnnpack._passes.channels_last_tagged_reshape_pass import (
    ChannelsLastTaggedReshapePass,
)
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (
    get_symmetric_quantization_config,
)
from executorch.backends.xnnpack.test.test_xnnpack_utils_classes import (
    OpSequencesAddConv2d,
)
from executorch.backends.xnnpack.test.tester import Quantize, RunPasses, Tester
from executorch.backends.xnnpack.utils.quant_utils import (
    is_dequant,
    is_dynamic_qdq,
    is_quant,
    is_tagged_as_implicit_q_dq,
)
from executorch.backends.xnnpack.utils.utils import is_param_node
from executorch.exir.dialects._ops import ops as exir_ops


class TestChannelsLastTaggedReshapePass(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()

    PassStage = RunPasses([ChannelsLastTaggedReshapePass])
    # Dictionary mapping modules to expected number of reshapes
    modules = {
        OpSequencesAddConv2d(0, 0).eval(): 0,
        OpSequencesAddConv2d(1, 1).eval(): 2,
        OpSequencesAddConv2d(2, 2).eval(): 2,
        OpSequencesAddConv2d(0, 0, True).eval(): 0,
        OpSequencesAddConv2d(1, 1, True).eval(): 2,
        OpSequencesAddConv2d(2, 2, True).eval(): 2,
    }
    to_copy_name = "executorch_exir_dialects_edge__ops_aten__to_copy_default"
    quant_name = "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_default"
    dequant_name = "executorch_exir_dialects_edge__ops_quantized_decomposed_dequantize_per_tensor_default"
    conv_name = "executorch_exir_dialects_edge__ops_aten_convolution_default"
    relu_name = "executorch_exir_dialects_edge__ops_aten_relu_default"
    choose_qparams_name = (
        "executorch_exir_dialects_edge__ops_quantized_decomposed_choose_qparams_tensor"
    )
    dynamic_quant_name = "executorch_exir_dialects_edge__ops_quantized_decomposed_quantize_per_tensor_tensor"

    def run_tester(self, module, inputs):
        tester = Tester(
            module.eval(),
            inputs,
        )
        tester.export().to_edge_transform_and_lower().check_not(
            ["executorch_exir_dialects_edge__ops_aten__to_copy_default"]
        ).to_executorch().serialize().run_method_and_compare_outputs()

    class LinearConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 3, 3)
            self.linear1 = torch.nn.Linear(4, 3)

        def forward(self, x):
            y = self.linear1(x)
            return self.conv1(y)

    LinearConvModule = LinearConv()

    class ConvLinearConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 3, 3)
            self.linear1 = torch.nn.Linear(4, 4)

        def forward(self, x):
            y = self.conv1(x)
            return self.linear1(y)

    ConvLinearConvModule = ConvLinearConv()

    class Bilinear(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            return torch.nn.functional.interpolate(
                x, scale_factor=2, mode="bilinear", align_corners=True
            )

    BilinearModule = Bilinear()

    class TwoConvAdd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 16, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(5, 16, 3, padding=1)

        def forward(self, x1, x2):
            y1 = self.conv1(x1)
            y2 = self.conv2(x2)
            return torch.add(y1, y2)

    TwoConvAddModule = TwoConvAdd()

    def test_two_conv_add(self):
        x1 = torch.randn(1, 3, 8, 8)
        x2 = torch.randn(1, 5, 8, 8)

        # Test with regular format inputs
        self.run_tester(self.TwoConvAddModule, (x1, x2))

        # Test with channels_last format inputs
        x1_cl = x1.to(memory_format=torch.channels_last)
        x2_cl = x2.to(memory_format=torch.channels_last)
        self.run_tester(self.TwoConvAddModule, (x1_cl, x2_cl))

        # Test with mixed format inputs
        self.run_tester(self.TwoConvAddModule, (x1_cl, x2))
        self.run_tester(self.TwoConvAddModule, (x1, x2_cl))

        # Verify the pass adds the expected number of to_copy operations
        (
            Tester(self.TwoConvAddModule, (x1, x2))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_count(
                {
                    self.to_copy_name: 3,  # 2 for inputs to conv, 1 for outputs from add
                }
            )
            .run_method_and_compare_outputs()
        )

    def test_conv_linear_dim_order_swaps(self):
        self.run_tester(self.LinearConvModule, (torch.randn(1, 3, 6, 4),))
        self.run_tester(
            self.LinearConvModule,
            (torch.randn(1, 3, 6, 4).to(memory_format=torch.channels_last),),
        )

    def test_linear_conv_dim_order_swaps(self):
        self.run_tester(self.ConvLinearConvModule, (torch.randn(1, 3, 6, 6),))
        self.run_tester(
            self.ConvLinearConvModule,
            (torch.randn(1, 3, 6, 6).to(memory_format=torch.channels_last),),
        )

    def test_nhwc_nchw_input_on_nhwc_op(self):
        self.run_tester(
            self.BilinearModule,
            (
                torch.arange(8)
                .reshape(1, 2, 2, 2)
                .to(torch.float32)
                .to(memory_format=torch.channels_last),
            ),
        )

        self.run_tester(
            self.BilinearModule,
            (torch.arange(8).reshape(1, 2, 2, 2).to(torch.float32),),
        )

    def test_fp32_channels_last_tagged_reshape_pass(self):
        for module, num_reshape in self.modules.items():
            (
                Tester(module, (torch.randn(1, 1, 6, 6),))
                .export()
                .to_edge()
                .run_passes(self.PassStage)
                .check_count(
                    {
                        self.to_copy_name: num_reshape,
                    }
                )
                .run_method_and_compare_outputs()
            )

    class LinearConvDimSwap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 3, 3)
            self.linear1 = torch.nn.Linear(4, 3)

        def forward(self, x):
            y = self.linear1(x)
            y = y.to(memory_format=torch.channels_last)
            y = y.to(memory_format=torch.contiguous_format)
            return self.conv1(y)

    LinearConvDimSwapModule = LinearConvDimSwap()

    def test_conv_linear_dim_order_swap_partitioner(self):
        self.run_tester(self.LinearConvDimSwapModule, (torch.randn(1, 3, 6, 4),))

    def test_qs8_channels_last_tagged_reshape_pass(self):
        for module, num_reshape in self.modules.items():
            (
                Tester(module, (torch.randn(1, 1, 6, 6),))
                .quantize()
                .export()
                .to_edge()
                .run_passes(self.PassStage)
                .check(
                    [
                        self.quant_name,
                        self.dequant_name,
                        self.to_copy_name,
                        self.quant_name,
                        self.dequant_name,
                    ]
                    * num_reshape
                )
                .run_method_and_compare_outputs()
            )

    class ConvRelu(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, 1)
            self.relu = torch.nn.ReLU()

        def forward(self, x):
            return self.relu(self.conv(x))

    def test_fp32_channels_last_tagged_reshape_pass_conv_relu(self):
        (
            Tester(self.ConvRelu().eval(), (torch.randn(1, 1, 6, 6),))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check(
                [self.to_copy_name, self.conv_name, self.relu_name, self.to_copy_name]
            )
            .run_method_and_compare_outputs()
        )

    def test_qs8_channels_last_tagged_reshape_pass_conv_relu(self):
        (
            Tester(self.ConvRelu().eval(), (torch.randn(1, 1, 6, 6),))
            .quantize()
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check(
                [
                    self.to_copy_name,
                    self.quant_name,
                    self.dequant_name,
                    self.conv_name,
                    self.relu_name,
                    self.quant_name,
                    self.dequant_name,
                    self.to_copy_name,
                ]
            )
            .run_method_and_compare_outputs()
        )

    class AddConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(5, 8, 3)

        def forward(self, x):
            return self.conv(x + x)

    def test_qs8_channels_last_input_add_conv(self):
        """
        A quantized channels_last input is already NHWC, so the add and the
        convolution read it without a transpose.
        """
        x = torch.randn(1, 5, 8, 8).to(memory_format=torch.channels_last)
        (
            Tester(self.AddConv().eval(), (x,))
            .quantize()
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .check_xnnpack_node_count({"XNNConv2d": 1, "XNNStaticTranspose": 0})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(qtol=1)
        )

    class Conv2dBnHardtanhMeanSequenceModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(
                in_channels=1,
                out_channels=1,
                kernel_size=(3, 3),
                stride=[2, 2],
                padding=[1, 1],
                groups=1,
                dilation=[1, 1],
                bias=True,
            )
            self.native_batchnorm = torch.nn.BatchNorm2d(1)
            self.hardtanh = torch.nn.Hardtanh(min_val=0, max_val=6)
            self.eval()

        def forward(self, x):
            x = self.conv(x)
            x = self.native_batchnorm(x)
            x = self.hardtanh(x)
            x = torch.mean(x, (-1, -2), keepdim=True)
            return x

    class ConvScalarMulConv(torch.nn.Module):
        """conv -> x * scalar -> clamp -> conv: the scalar must not pull the
        activation back to NCHW between the two convolutions."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)

        def forward(self, x):
            x = self.conv1(x)
            x = torch.clamp(x * 1.4142, -256.0, 256.0)
            return self.conv2(x)

    def test_fp32_channels_last_tagged_reshape_pass_scalar_operand_stays_nhwc(self):
        (
            Tester(self.ConvScalarMulConv().eval(), (torch.randn(1, 3, 8, 8),))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC and output -> NCHW only
            .check_count({self.to_copy_name: 2})
            .run_method_and_compare_outputs()
        )

    class ConvBinaryOpConv(torch.nn.Module):
        """conv -> op(x, operand) -> conv for any of the broadcasting binary
        ops the pass handles."""

        def __init__(self, op, operand):
            super().__init__()
            self.op = op
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("operand", operand)

        def forward(self, x):
            x = self.conv1(x)
            x = self.op(x, self.operand)
            return self.conv2(x)

    broadcast_binary_ops = (
        torch.add,
        torch.mul,
        torch.sub,
        torch.div,
        torch.maximum,
        torch.minimum,
    )

    def test_fp32_channels_last_tagged_reshape_pass_scalar_operand_all_binary_ops(
        self,
    ):
        inputs = (torch.randn(1, 3, 8, 8),)
        for op in self.broadcast_binary_ops:
            with self.subTest(op=op.__name__):
                module = self.ConvBinaryOpConv(op, torch.tensor(1.4142)).eval()
                (
                    Tester(module, inputs)
                    .export()
                    .to_edge()
                    .run_passes(self.PassStage)
                    # input -> NHWC and output -> NCHW only
                    .check_count({self.to_copy_name: 2})
                    .run_method_and_compare_outputs()
                )
                tester = (
                    Tester(module, inputs)
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                )
                self._assert_only_io_transposes(tester)
                tester.to_executorch().serialize().run_method_and_compare_outputs()

    def test_fp32_channels_last_tagged_reshape_pass_lower_rank_operand_all_binary_ops(
        self,
    ):
        for op in self.broadcast_binary_ops:
            with self.subTest(op=op.__name__):
                self._test_constant_lower_rank_operand_folded_to_nhwc(
                    self.ConvBinaryOpConv(op, torch.rand(5, 7) + 0.5)
                )

    class ConvMul5dScalar(torch.nn.Module):
        """conv -> x * buf[1, 1, 1, 1, 1]: the single-element operand has
        rank 5, so the mul output is 5D and cannot be NHWC. The operand takes
        part in the layout decision and the mul takes the NCHW path."""

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.register_buffer("buf", torch.full((1, 1, 1, 1, 1), 1.5))

        def forward(self, x):
            return self.conv(x) * self.buf

    def test_fp32_channels_last_tagged_reshape_pass_5d_single_element_operand(self):
        inputs = (torch.randn(1, 3, 8, 8),)
        (
            Tester(self.ConvMul5dScalar().eval(), inputs)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC and conv output -> NCHW; the 5D mul output stays NCHW
            .check_count({self.to_copy_name: 2})
            .run_method_and_compare_outputs()
        )
        (
            Tester(self.ConvMul5dScalar().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    class ConvNoiseAddConv(torch.nn.Module):
        """conv -> x + noise[H, W] -> conv: the constant operand is reshaped to
        [1, 1, H, W] and laid out as NHWC ahead of time, instead of converting
        the activation. `kind` picks how the constant is held by the module,
        which decides where the exported program stores it."""

        def __init__(self, kind="buffer"):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            noise = torch.randn(5, 7)
            if kind == "buffer":
                self.register_buffer("noise", noise)
            elif kind == "non_persistent_buffer":
                self.register_buffer("noise", noise, persistent=False)
            elif kind == "parameter":
                self.noise = torch.nn.Parameter(noise, requires_grad=False)
            elif kind == "tensor_constant":
                self.noise = noise
            else:
                raise ValueError(kind)

        def forward(self, x):
            x = self.conv1(x)
            x = x + self.noise
            return self.conv2(x)

    class ConvChannelScaleConv(torch.nn.Module):
        """conv -> x * scale[C, 1, 1] -> conv: a per-channel constant is
        reshaped to [1, C, 1, 1] ahead of time."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("scale", torch.randn(8, 1, 1))

        def forward(self, x):
            x = self.conv1(x)
            x = x * self.scale
            return self.conv2(x)

    class ConvNoiseSubConv(torch.nn.Module):
        """conv -> noise[H, W] - x -> conv: the lower-rank operand is the
        left argument."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("noise", torch.randn(5, 7))

        def forward(self, x):
            x = self.conv1(x)
            x = self.noise - x
            return self.conv2(x)

    class ConvChwBiasAddConv(torch.nn.Module):
        """conv -> x + bias[C, H, W] -> conv: a constant whose NHWC data
        layout differs from NCHW, so the ahead-of-time transpose is
        observable in the output."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("bias", torch.randn(8, 5, 7))

        def forward(self, x):
            x = self.conv1(x)
            x = x + self.bias
            return self.conv2(x)

    def _delegate_input_buffers(self, tester) -> set:
        """Names of the buffers the single delegate takes as inputs."""
        exported_program = tester.get_artifact(
            StageType.TO_EDGE_TRANSFORM_AND_LOWER
        ).exported_program()
        (delegate,) = [
            node
            for node in exported_program.graph_module.graph.nodes
            if node.target == torch.ops.higher_order.executorch_call_delegate
        ]
        inputs_to_buffers = exported_program.graph_signature.inputs_to_buffers
        return {
            inputs_to_buffers[arg.name]
            for arg in delegate.args[1:]
            if arg.name in inputs_to_buffers
        }

    def _assert_only_io_transposes(self, tester):
        """The delegate transposes the input to NHWC and the output back, and
        nothing else: no reshape or transpose for the operand."""
        node_types = tester.xnnpack_node_types()
        self.assertEqual(node_types["XNNStaticTranspose"], 2, node_types)
        self.assertEqual(node_types["XNNStaticReshape"], 0, node_types)

    def _test_constant_lower_rank_operand_folded_to_nhwc(self, module):
        inputs = (torch.randn(1, 3, 5, 7),)
        (
            Tester(module.eval(), inputs)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC and output -> NCHW only: the constant is reshaped
            # and transposed ahead of time, not in the graph
            .check_count({self.to_copy_name: 2})
            .check_not(["executorch_exir_dialects_edge__ops_aten_view_copy_default"])
            .run_method_and_compare_outputs()
        )
        tester = (
            Tester(module.eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
        )
        self._assert_only_io_transposes(tester)
        tester.to_executorch().serialize().run_method_and_compare_outputs()

    def test_fp32_channels_last_tagged_reshape_pass_lower_rank_operand_stays_nhwc(self):
        # Every kind of constant: state dict buffer and parameter, and the
        # non-persistent buffer and lifted tensor held among the constants.
        for kind in ("buffer", "non_persistent_buffer", "parameter", "tensor_constant"):
            with self.subTest(kind=kind):
                self._test_constant_lower_rank_operand_folded_to_nhwc(
                    self.ConvNoiseAddConv(kind)
                )

    def test_fp32_channels_last_tagged_reshape_pass_per_channel_operand_stays_nhwc(
        self,
    ):
        self._test_constant_lower_rank_operand_folded_to_nhwc(
            self.ConvChannelScaleConv()
        )

    def test_fp32_channels_last_tagged_reshape_pass_lower_rank_left_operand_stays_nhwc(
        self,
    ):
        self._test_constant_lower_rank_operand_folded_to_nhwc(self.ConvNoiseSubConv())

    def test_fp32_channels_last_tagged_reshape_pass_chw_operand_stays_nhwc(self):
        self._test_constant_lower_rank_operand_folded_to_nhwc(self.ConvChwBiasAddConv())

    class ConvSharedNoiseAddConv(torch.nn.Module):
        """conv -> x + noise[H, W] -> conv -> x + noise: the constant has two
        users, so it keeps its rank and each use is reshaped in the graph."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("noise", torch.randn(5, 7))

        def forward(self, x):
            x = self.conv1(x) + self.noise
            return self.conv2(x) + self.noise

    def test_fp32_channels_last_tagged_reshape_pass_shared_lower_rank_operand(self):
        inputs = (torch.randn(1, 3, 5, 7),)
        (
            Tester(self.ConvSharedNoiseAddConv().eval(), inputs)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC, each 4D view of the operand -> NHWC, output -> NCHW
            .check_count(
                {
                    self.to_copy_name: 4,
                    "executorch_exir_dialects_edge__ops_aten_view_copy_default": 2,
                }
            )
            .run_method_and_compare_outputs()
        )
        (
            Tester(self.ConvSharedNoiseAddConv().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    class ConvMutatedStateMulConv(torch.nn.Module):
        """conv -> x * state[H, W] -> conv, with the state updated after each
        inference: a mutated buffer is not constant, so it is neither folded
        nor delegated as constant data."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("state", torch.randn(5, 7))

        def forward(self, x):
            x = self.conv1(x)
            x = x * self.state
            self.state.add_(1.0)
            return self.conv2(x)

    def test_fp32_channels_last_tagged_reshape_pass_mutated_buffer_operand(self):
        inputs = (torch.randn(1, 3, 5, 7),)
        tester = (
            Tester(self.ConvMutatedStateMulConv().eval(), inputs)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC, the 4D view of the state -> NHWC, output -> NCHW
            .check_count(
                {
                    self.to_copy_name: 3,
                    "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
                }
            )
        )
        state = tester.get_artifact(StageType.RUN_PASSES).exported_program()
        self.assertEqual(tuple(state.state_dict["state"].shape), (5, 7))
        tester = (
            Tester(self.ConvMutatedStateMulConv().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
        )
        # Read at every inference, so it stays a delegate input.
        self.assertIn("state", self._delegate_input_buffers(tester))

    class ConvScale4dMulConv(torch.nn.Module):
        """conv -> x * scale[1, C, 1, 1] -> conv: a 4D constant is already
        broadcast-aligned, so it stays a delegate input and is converted to
        NHWC in the graph, as before."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("scale", torch.randn(1, 8, 1, 1))

        def forward(self, x):
            x = self.conv1(x)
            x = x * self.scale
            return self.conv2(x)

    def test_fp32_channels_last_tagged_reshape_pass_4d_constant_operand(self):
        inputs = (torch.randn(1, 3, 5, 7),)
        (
            Tester(self.ConvScale4dMulConv().eval(), inputs)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # On the whole program the constant is tagged NCHW, so the op
            # takes the NCHW path: input -> NHWC, conv1 output -> NCHW,
            # op output -> NHWC, output -> NCHW
            .check_count({self.to_copy_name: 4})
            .check_not(["executorch_exir_dialects_edge__ops_aten_view_copy_default"])
            .run_method_and_compare_outputs()
        )
        # In the delegate the constant is an input: input -> NHWC,
        # scale -> NHWC, output -> NCHW
        tester = (
            Tester(self.ConvScale4dMulConv().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
        )
        self.assertIn("scale", self._delegate_input_buffers(tester))
        node_types = tester.xnnpack_node_types()
        self.assertEqual(node_types["XNNStaticTranspose"], 3, node_types)
        self.assertEqual(node_types["XNNStaticReshape"], 0, node_types)
        tester.to_executorch().serialize().run_method_and_compare_outputs()

    class ConvNoiseAddConvCumsum(torch.nn.Module):
        """conv -> x + noise[H, W] -> conv, and cumsum(noise) outside the
        delegate: the delegate gets its own folded copy of the constant and
        the non-delegated consumer keeps the original."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)
            self.register_buffer("noise", torch.randn(5, 7))

        def forward(self, x):
            x = self.conv1(x)
            x = x + self.noise
            return self.conv2(x), torch.cumsum(self.noise, 0)

    def test_fp32_channels_last_tagged_reshape_pass_lower_rank_operand_shared_with_non_delegated_op(
        self,
    ):
        inputs = (torch.randn(1, 3, 5, 7),)
        tester = (
            Tester(self.ConvNoiseAddConvCumsum().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count(
                {
                    "torch.ops.higher_order.executorch_call_delegate": 1,
                    "executorch_exir_dialects_edge__ops_aten_cumsum_default": 1,
                }
            )
        )
        self.assertEqual(self._delegate_input_buffers(tester), set())
        self._assert_only_io_transposes(tester)
        tester.to_executorch().serialize().run_method_and_compare_outputs()

    def test_fp32_channels_last_tagged_reshape_pass_input_lower_rank_operand(self):
        # A non-constant [H, W] operand is reshaped and converted in the graph.
        inputs = (torch.randn(1, 3, 5, 7), torch.randn(5, 7))
        (
            Tester(self.ConvDynamicNoiseAddConv().eval(), inputs)
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC, the 4D view of the operand -> NHWC, output -> NCHW
            .check_count(
                {
                    self.to_copy_name: 3,
                    "executorch_exir_dialects_edge__ops_aten_view_copy_default": 1,
                }
            )
            .run_method_and_compare_outputs()
        )
        (
            Tester(self.ConvDynamicNoiseAddConv().eval(), inputs)
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def test_qs8_channels_last_tagged_reshape_pass_lower_rank_operand(self):
        # The dequantized operand is left at its own rank: a view between
        # dequantize and the op would carry no quant params and fail at load.
        # The op takes the NCHW path instead.
        inputs = (torch.randn(1, 3, 5, 7),)
        for module, op in (
            (self.ConvNoiseAddConv(), exir_ops.edge.aten.add.Tensor),
            (self.ConvChannelScaleConv(), exir_ops.edge.aten.mul.Tensor),
        ):
            with self.subTest(module=type(module).__name__):
                tester = (
                    Tester(module.eval(), inputs)
                    .quantize()
                    .export()
                    .to_edge()
                    .run_passes(self.PassStage)
                    # input -> NHWC, conv1 output -> NCHW, op output -> NHWC,
                    # output -> NCHW
                    .check_count({self.to_copy_name: 4})
                    .check_not(
                        ["executorch_exir_dialects_edge__ops_aten_view_copy_default"]
                    )
                    .run_method_and_compare_outputs()
                )
                graph_module = (
                    tester.get_artifact(StageType.RUN_PASSES)
                    .exported_program()
                    .graph_module
                )
                (binary_op,) = [
                    node for node in graph_module.graph.nodes if node.target == op
                ]
                self.assertFalse(ChannelsLastTaggedReshapePass.is_nhwc_node(binary_op))

                tester = (
                    Tester(module.eval(), inputs)
                    .quantize()
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                )
                node_types = tester.xnnpack_node_types()
                self.assertEqual(node_types["XNNStaticTranspose"], 4, node_types)
                self.assertEqual(node_types["XNNStaticReshape"], 0, node_types)
                tester.to_executorch().serialize().run_method_and_compare_outputs(
                    qtol=1
                )

    class ConvDynamicNoiseAddConv(torch.nn.Module):
        """conv -> x + noise[H, W] -> conv with noise as a graph input. With
        dynamic H and W the operand cannot be reshaped by XNNStaticReshape, so
        the add takes the NCHW path."""

        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(8, 4, 3, padding=1)

        def forward(self, x, noise):
            x = self.conv1(x)
            x = x + noise
            return self.conv2(x)

    def test_fp32_channels_last_tagged_reshape_pass_dynamic_lower_rank_operand(self):
        height = torch.export.Dim("height", min=4, max=32)
        width = torch.export.Dim("width", min=4, max=32)
        dynamic_shapes = ({2: height, 3: width}, {0: height, 1: width})
        inputs = (torch.randn(1, 3, 5, 7), torch.randn(5, 7))
        (
            Tester(
                self.ConvDynamicNoiseAddConv().eval(),
                inputs,
                dynamic_shapes=dynamic_shapes,
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            # input -> NHWC, conv1 output -> NCHW, add output -> NHWC,
            # output -> NCHW
            .check_count({self.to_copy_name: 4})
            .check_not(["executorch_exir_dialects_edge__ops_aten_view_copy_default"])
            .run_method_and_compare_outputs()
        )
        (
            Tester(
                self.ConvDynamicNoiseAddConv().eval(),
                inputs,
                dynamic_shapes=dynamic_shapes,
            )
            .export()
            .to_edge_transform_and_lower()
            .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs(
                inputs=(torch.randn(1, 3, 12, 6), torch.randn(12, 6))
            )
        )

    def test_fp32_channels_last_tagged_reshape_pass_conv_bn_hardtanh_mean_seq(self):
        # Copy #1 is for input to conv, nchw -> nhwc
        # Copy #2 is for conv to _native_batch_norm_legit_no_training, nhwc -> nchw
        # Copy #3 is for input to mean, nchw -> nhwc
        # Copy #4 is for output, nhwc -> nchw

        # The graph looks like:
        # graph():
        #     %arg0_1 : [#users=1] = placeholder[target=arg0_1]
        #     %aten__to_copy_default : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten._to_copy.default](args = (%arg0_1,), kwargs = {memory_format: torch.channels_last})
        #     %_param_constant0 : [#users=1] = get_attr[target=_param_constant0]
        #     %_param_constant1 : [#users=1] = get_attr[target=_param_constant1]
        #     %aten_convolution_default : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.convolution.default](args = (%aten__to_copy_default, %_param_constant0, %_param_constant1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
        #     %aten__to_copy_default_1 : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten._to_copy.default](args = (%aten_convolution_default,), kwargs = {memory_format: torch.contiguous_format})
        #     %_param_constant2 : [#users=1] = get_attr[target=_param_constant2]
        #     %_param_constant3 : [#users=1] = get_attr[target=_param_constant3]
        #     %_tensor_constant0 : [#users=1] = get_attr[target=_tensor_constant0]
        #     %_tensor_constant1 : [#users=1] = get_attr[target=_tensor_constant1]
        #     %aten__native_batch_norm_legit_no_training_default : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten._native_batch_norm_legit_no_training.default](args = (%aten__to_copy_default_1, %_param_constant2, %_param_constant3, %_tensor_constant0, %_tensor_constant1, 0.1, 1e-05), kwargs = {})
        #     %getitem : [#users=1] = call_function[target=operator.getitem](args = (%aten__native_batch_norm_legit_no_training_default, 0), kwargs = {})
        #     %aten_hardtanh_default : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.hardtanh.default](args = (%getitem, 0, 6), kwargs = {})
        #     %aten__to_copy_default_2 : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten._to_copy.default](args = (%aten_hardtanh_default,), kwargs = {memory_format: torch.channels_last})
        #     %aten_mean_dim : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten.mean.dim](args = (%aten__to_copy_default_2, [-1, -2], True), kwargs = {})
        #     %aten__to_copy_default_3 : [#users=1] = call_function[target=executorch.exir.dialects.edge._ops.aten._to_copy.default](args = (%aten_mean_dim,), kwargs = {memory_format: torch.contiguous_format})
        #     return [aten__to_copy_default_3]
        (
            Tester(
                self.Conv2dBnHardtanhMeanSequenceModule().eval(),
                (torch.randn(1, 1, 6, 6),),
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_count(
                {
                    self.to_copy_name: 4,
                }
            )
            .run_method_and_compare_outputs()
        )

    class ConvMeanChannels(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3)

        def forward(self, x):
            return torch.mean(self.conv(x), 1, keepdim=True)

    def test_fp32_channels_last_tagged_reshape_pass_conv_mean_channels(self):
        # Copy #1 is for input to conv, nchw -> nhwc
        # Copy #2 is for conv to mean, nhwc -> nchw
        tester = (
            Tester(self.ConvMeanChannels().eval(), (torch.randn(1, 3, 8, 8),))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_count({self.to_copy_name: 2})
        )
        graph = (
            tester.get_artifact(StageType.RUN_PASSES)
            .exported_program()
            .graph_module.graph
        )
        (mean,) = [n for n in graph.nodes if n.target == exir_ops.edge.aten.mean.dim]
        copy = mean.args[0]
        self.assertEqual(copy.target, exir_ops.edge.aten._to_copy.default)
        self.assertEqual(copy.kwargs["memory_format"], torch.contiguous_format)
        tester.run_method_and_compare_outputs()

    class MeanLastDim(torch.nn.Module):
        def forward(self, x):
            return torch.mean(x, -1, keepdim=True)

    def test_fp32_channels_last_tagged_reshape_pass_mean_3d(self):
        (
            Tester(self.MeanLastDim().eval(), (torch.randn(2, 7, 16),))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_not([self.to_copy_name])
            .run_method_and_compare_outputs()
        )

    class Conv2dDynamicQuant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 10, 3)

        def forward(self, x):
            return self.conv(x)

    def test_dq_conv2d_channels_last_tagged_reshape_pass(self) -> None:
        (
            Tester(self.Conv2dDynamicQuant().eval(), (torch.randn(1, 3, 8, 8),))
            .quantize(
                Quantize(
                    quantization_config=get_symmetric_quantization_config(
                        is_dynamic=True
                    )
                )
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check(
                [
                    self.to_copy_name,
                    self.choose_qparams_name,
                    self.dynamic_quant_name,
                    self.dequant_name,
                    self.conv_name,
                    self.to_copy_name,
                ]
            )
            .run_method_and_compare_outputs()
        )

    class EltwiseConv2dDynamicQuant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 10, 3)

        def forward(self, x):
            return self.conv(torch.sigmoid(x))

    def test_dq_conv2d_eltwise_source_channels_last_tagged_reshape_pass(self) -> None:
        # The conv's input is sigmoid -> q -> dq. Stepping past the q/dq pair leaves
        # the sigmoid reading NHWC while its own output stays NCHW, which XNNPACK
        # only rejects at runtime.
        tester = (
            Tester(self.EltwiseConv2dDynamicQuant().eval(), (torch.randn(1, 3, 8, 8),))
            .quantize(
                Quantize(
                    quantization_config=get_symmetric_quantization_config(
                        is_dynamic=True
                    )
                )
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
        )

        artifact = tester.get_artifact(StageType.RUN_PASSES)
        graph_module = artifact.exported_program().graph_module
        sigmoid_nodes = [
            node
            for node in graph_module.graph.nodes
            if node.target == exir_ops.edge.aten.sigmoid.default
        ]
        self.assertEqual(len(sigmoid_nodes), 1)
        sigmoid = sigmoid_nodes[0]

        # The sigmoid keeps its NCHW input and the copy sits on its output instead.
        self.assertEqual(sigmoid.args[0].op, "placeholder")
        copies = [
            user
            for user in sigmoid.users
            if user.target == exir_ops.edge.aten._to_copy.default
            and user.kwargs.get("memory_format") == torch.channels_last
        ]
        self.assertEqual(len(copies), 1)

        tester.run_method_and_compare_outputs()

    class SiLUStemSharedConv2dDynamicQuant(torch.nn.Module):
        """A SiLU stem ahead of the first convolution, as detection backbones have.

        Two producers here have more than one consumer: the input activation feeds
        both the sigmoid and the mul, and the SiLU output feeds both the quantized
        convolution and the graph output. Both are reachable by the blanket
        ``replace_all_uses_with`` in the dynamic-quant branch of ``input_to_nhwc``.
        """

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

        def forward(self, x):
            act = x * torch.sigmoid(x)
            return self.conv(act), act

    def test_dq_conv2d_silu_stem_shared_channels_last_tagged_reshape_pass(self) -> None:
        tester = (
            Tester(
                self.SiLUStemSharedConv2dDynamicQuant().eval(),
                (torch.randn(1, 3, 16, 16),),
            )
            .quantize(
                Quantize(
                    quantization_config=get_symmetric_quantization_config(
                        is_dynamic=True
                    )
                )
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
        )

        graph_module = (
            tester.get_artifact(StageType.RUN_PASSES).exported_program().graph_module
        )
        muls = [
            node
            for node in graph_module.graph.nodes
            if node.target == exir_ops.edge.aten.mul.Tensor
        ]
        self.assertEqual(len(muls), 1)
        silu = muls[0]

        # The walk must stop at the SiLU output rather than run on to the input
        # activation, which would leave the mul and the sigmoid reading NHWC while
        # their own outputs stay NCHW.
        for arg in silu.all_input_nodes:
            self.assertNotEqual(arg.target, exir_ops.edge.aten._to_copy.default)

        # The SiLU output is converted once, for the convolution only. The graph
        # output keeps the unconverted node.
        copies = [
            user
            for user in silu.users
            if user.target == exir_ops.edge.aten._to_copy.default
            and user.kwargs.get("memory_format") == torch.channels_last
        ]
        self.assertEqual(len(copies), 1)
        output_node = next(
            node for node in graph_module.graph.nodes if node.op == "output"
        )
        self.assertIn(silu, output_node.args[0])

        tester.run_method_and_compare_outputs()

    class SiblingBranchConv2dDynamicQuant(torch.nn.Module):
        """A producer feeding both a quantized conv and an ordinary op."""

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

        def forward(self, x):
            act = torch.sigmoid(x)
            return self.conv(act), torch.tanh(act)

    def test_dq_conv2d_sibling_branch_channels_last_tagged_reshape_pass(self) -> None:
        tester = (
            Tester(
                self.SiblingBranchConv2dDynamicQuant().eval(),
                (torch.randn(1, 3, 16, 16),),
            )
            .quantize(
                Quantize(
                    quantization_config=get_symmetric_quantization_config(
                        is_dynamic=True
                    )
                )
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
        )

        graph_module = (
            tester.get_artifact(StageType.RUN_PASSES).exported_program().graph_module
        )
        tanhs = [
            node
            for node in graph_module.graph.nodes
            if node.target == exir_ops.edge.aten.tanh.default
        ]
        self.assertEqual(len(tanhs), 1)

        # Only the quantize wrapper moved to the NHWC copy.
        self.assertEqual(tanhs[0].args[0].target, exir_ops.edge.aten.sigmoid.default)

        tester.run_method_and_compare_outputs()

    class SharedLinearConvDynamicQuant(torch.nn.Module):
        """Two dynamically quantized siblings sharing one source; only the conv
        wants NHWC.
        """

        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(8, 8)
            self.conv = torch.nn.Conv2d(3, 4, 1)

        def forward(self, x):
            act = torch.sigmoid(x)
            # Keep linear before conv so it is processed first.
            return self.linear(act), self.conv(act)

    def test_dq_shared_linear_conv_channels_last_tagged_reshape_pass(self) -> None:
        tester = (
            Tester(
                self.SharedLinearConvDynamicQuant().eval(),
                (torch.randn(1, 3, 8, 8),),
            )
            .quantize(
                Quantize(
                    quantization_config=get_symmetric_quantization_config(
                        is_dynamic=True
                    )
                )
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
        )

        graph_module = (
            tester.get_artifact(StageType.RUN_PASSES).exported_program().graph_module
        )
        quantizes = [
            node
            for node in graph_module.graph.nodes
            if is_dynamic_qdq(node) and is_quant(node)
        ]
        self.assertEqual(len(quantizes), 2)
        for quantize in quantizes:
            consumer = next(iter(next(iter(quantize.users)).users))
            source = quantize.args[0].target
            qparam_source = quantize.args[1].args[0].args[0].target
            self.assertEqual(source, qparam_source)
            if consumer.target == exir_ops.edge.aten.convolution.default:
                # The conv's chain reads the NHWC copy.
                self.assertEqual(source, exir_ops.edge.aten._to_copy.default)
            else:
                # The linear's chain keeps the source.
                self.assertEqual(source, exir_ops.edge.aten.sigmoid.default)

        tester.run_method_and_compare_outputs()

    class ConvAddConvOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 16, 3)
            self.conv2 = torch.nn.Conv2d(16, 16, 3)

        def forward(self, x):
            y = self.conv1(x)
            z = torch.add(y, 1.0)
            out1 = self.conv2(z)
            out2 = z
            return out1, out2

    ConvAddConvOutputModule = ConvAddConvOutput()

    def test_conv_add_conv_output(self):
        x = torch.randn(1, 3, 8, 8)

        self.run_tester(self.ConvAddConvOutput().eval(), (x,))

        x_cl = x.to(memory_format=torch.channels_last)
        self.run_tester(self.ConvAddConvOutput().eval(), (x_cl,))

    class ThreeOutputsModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 3, 3)
            self.conv2 = torch.nn.Conv2d(3, 3, 3)
            self.linear = torch.nn.Linear(6, 6)

        def forward(self, x):
            conv1_out = self.conv1(x)
            conv2_out = self.conv2(x)
            linear_out = self.linear(x)

            return linear_out, conv1_out, conv2_out

    ThreeOutputsModelModule = ThreeOutputsModel()

    def test_three_outputs_model(self):
        x = torch.randn(1, 3, 6, 6)

        self.run_tester(self.ThreeOutputsModelModule.eval(), (x,))

        x_cl = x.to(memory_format=torch.channels_last)
        self.run_tester(self.ThreeOutputsModelModule.eval(), (x_cl,))

    class ConvQDQModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)

        def forward(self, x):
            return self.conv(x)

    def _check_implicit_q_dq_tagging(
        self, graph_module: torch.fx.GraphModule, expected_tagging: list[bool]
    ):
        q_dq_nodes = []
        for node in graph_module.graph.nodes:
            if is_quant(node) or is_dequant(node):
                q_dq_nodes.append(node)

        # Check that we have the expected number of nodes
        self.assertEqual(
            len(q_dq_nodes),
            len(expected_tagging),
            f"Expected {len(expected_tagging)} q/dq nodes but found {len(q_dq_nodes)}",
        )

        actual_tagging = []
        for node in q_dq_nodes:
            is_tagged = is_tagged_as_implicit_q_dq(node)
            actual_tagging.append(is_tagged)

        self.assertEqual(
            actual_tagging,
            expected_tagging,
            f"Q/DQ node tagging mismatch. Expected: {expected_tagging}, Actual: {actual_tagging}",
        )

    def test_q_dq_nodes_around_copy_are_tagged(self):
        # Create a model with conv operation
        model = self.ConvQDQModule().eval()
        input_tensor = torch.randn(1, 3, 8, 8)

        tester = (
            Tester(model, (input_tensor,))
            .quantize()
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check(
                [
                    self.dequant_name,
                    self.quant_name,
                    self.dequant_name,
                    self.to_copy_name,
                    self.quant_name,
                    self.dequant_name,
                    self.conv_name,
                    self.quant_name,
                    self.dequant_name,
                    self.to_copy_name,
                    self.quant_name,
                    self.dequant_name,
                ]
            )
        )

        artifact = tester.get_artifact(StageType.RUN_PASSES)
        graph_module = artifact.exported_program().graph_module

        # Check implicit q/dq tagging
        expected_tagging = [False, False, True, True, False, False, True, True, False]
        self._check_implicit_q_dq_tagging(graph_module, expected_tagging)

        # Compare outputs
        tester.run_method_and_compare_outputs()

    def test_fp32_channels_last_tagged_reshape_pass_nhwc_view(self):
        # Views are always run in NCHW for now.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3)
                self.conv2 = torch.nn.Conv2d(3, 3, 3)

            def forward(self, x):
                y = self.conv1(x)
                y = y.view((1, 3, 3, -1))
                return self.conv2(y)

        inputs = (torch.randn(1, 3, 8, 8),)
        (
            Tester(Model(), inputs)
            .export()
            .to_edge()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 2,
                    exir_ops.edge.aten.view_copy.default: 1,
                }
            )
            .run_passes(self.PassStage)
            .run_method_and_compare_outputs()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 2,
                    exir_ops.edge.aten.view_copy.default: 1,
                    # 4 dim order conversions - a pair at the start and end and a pair
                    # around the view.
                    exir_ops.edge.aten._to_copy.default: 4,
                }
            )
        )

    def test_fp32_channels_last_tagged_reshape_pass_nchw_view_channel_modified(self):
        # View cannot run in NHWC because channel and/or batch are modified.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3)
                self.conv2 = torch.nn.Conv2d(6, 3, 3)

            def forward(self, x):
                y = self.conv1(x)
                y = y.view((1, 6, 6, -1))
                return self.conv2(y)

        inputs = (torch.randn(1, 3, 8, 8),)
        (
            Tester(Model(), inputs)
            .export()
            .to_edge()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 2,
                    exir_ops.edge.aten.view_copy.default: 1,
                }
            )
            .run_passes(self.PassStage)
            .run_method_and_compare_outputs()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 2,
                    exir_ops.edge.aten.view_copy.default: 1,
                    exir_ops.edge.aten._to_copy.default: 4,
                }
            )
        )

    def test_fp32_channels_last_tagged_reshape_pass_nchw_view_batch_modified(self):
        # View cannot run in NHWC because channel and/or batch are modified.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3)
                self.conv2 = torch.nn.Conv2d(3, 3, 3)

            def forward(self, x):
                y = self.conv1(x)
                y = y.view((2, 3, 6, -1))
                return self.conv2(y)

        inputs = (torch.randn(1, 3, 8, 8),)
        (
            Tester(Model(), inputs)
            .export()
            .to_edge()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 2,
                    exir_ops.edge.aten.view_copy.default: 1,
                }
            )
            .run_passes(self.PassStage)
            .run_method_and_compare_outputs()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 2,
                    exir_ops.edge.aten.view_copy.default: 1,
                    exir_ops.edge.aten._to_copy.default: 4,
                }
            )
        )

    def test_fp32_channels_last_tagged_reshape_pass_flatten_view(self):
        # View cannot run in NHWC because tensor rank changes.
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(3, 3, 3)
                self.linear1 = torch.nn.Linear(36 * 3, 1)

            def forward(self, x):
                y = self.conv1(x)
                y = y.view((x.shape[0], -1))
                return self.linear1(y)

        inputs = (torch.randn(1, 3, 8, 8),)
        tester = (
            Tester(Model(), inputs)
            .export()
            .to_edge()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 1,
                    exir_ops.edge.aten.view_copy.default: 1,
                }
            )
            .run_passes(self.PassStage)
            .run_method_and_compare_outputs()
            .check_node_count(
                {
                    exir_ops.edge.aten.convolution.default: 1,
                    exir_ops.edge.aten.view_copy.default: 1,
                    exir_ops.edge.aten._to_copy.default: 2,
                }
            )
        )

        # Verify view is not tagged.
        graph = tester.get_artifact().exported_program().module().graph
        view_nodes = [
            n for n in graph.nodes if n.target == exir_ops.edge.aten.view_copy.default
        ]
        self.assertEqual(1, len(view_nodes))
        self.assertTrue(ChannelsLastTaggedReshapePass(None).is_nchw_node(view_nodes[0]))

    class ConvCat(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 16, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(3, 16, 3, padding=1)

        def forward(self, x):
            return torch.cat([self.conv1(x), self.conv2(x)], dim=1)

    def test_fp32_conv_cat_immutable_list(self):
        model = self.ConvCat().eval()
        x = torch.randn(1, 3, 8, 8)
        self.run_tester(model, (x,))

    def test_dq_conv_cat_immutable_list(self):
        model = self.ConvCat().eval()
        x = torch.randn(1, 3, 8, 8)
        (
            Tester(model, (x,))
            .quantize(
                Quantize(
                    quantization_config=get_symmetric_quantization_config(
                        is_dynamic=True
                    )
                )
            )
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .run_method_and_compare_outputs()
        )

    class DynamicQuantPerChannelBinaryChain(torch.nn.Module):
        """A per-channel broadcasting binary op that is the first consumer of an
        input activation, followed by a dynamically-quantized convolution.

        This reproduces the graph shape that the dynamic-quant path of
        ``input_to_nhwc`` mishandles. The input activation feeds a per-channel
        ``mul``/``add`` (an NCHW ``[1, C, 1, 1]`` constant operand), and the
        convolution chain runs *through* that binary op. When the convolution
        requests NHWC, ``input_to_nhwc`` traces back through the binary op to the
        input activation and calls ``replace_all_uses_with``, switching the binary
        op's activation operand to NHWC while its constant operand stays NCHW. At
        runtime XNNPACK then fails in ``xnn_reshape_binary_elementwise_nd`` with
        ``xnn_status_invalid_parameter`` because ``[1, H, W, C]`` and
        ``[1, C, 1, 1]`` are not broadcast-compatible -- unless the pass
        re-converges the binary op's operands.

        The quantize/dequantize ops are emitted directly (rather than via the
        quantizer) so the graph reliably reproduces the shared back-traced source;
        the whole graph delegates to XNNPACK.
        """

        def __init__(self):
            super().__init__()
            out_channels, in_channels, kernel = 8, 8, 3
            self.register_buffer(
                "weight",
                torch.randint(
                    -127,
                    127,
                    (out_channels, in_channels, kernel, kernel),
                    dtype=torch.int8,
                ),
            )
            self.register_buffer(
                "weight_scale", torch.rand(out_channels) * 0.02 + 0.001
            )
            self.register_buffer(
                "weight_zero_point", torch.zeros(out_channels, dtype=torch.int64)
            )
            self.register_buffer("scale", torch.rand(1, out_channels, 1, 1) + 0.5)
            self.register_buffer("bias", torch.rand(1, out_channels, 1, 1))

        def forward(self, activation):
            qd = torch.ops.quantized_decomposed
            # Per-channel binary op as the first consumer of the input activation.
            scaled = activation * self.scale + self.bias
            relued = torch.relu(scaled)
            # Dynamic (runtime-chosen) quantization feeding the convolution.
            q_scale, q_zero_point = qd.choose_qparams.tensor(
                relued, -128, 127, 1e-5, torch.int8
            )
            dequantized = qd.dequantize_per_tensor.tensor(
                qd.quantize_per_tensor.tensor(
                    relued, q_scale, q_zero_point, -128, 127, torch.int8
                ),
                q_scale,
                q_zero_point,
                -128,
                127,
                torch.int8,
            )
            weight = qd.dequantize_per_channel(
                self.weight,
                self.weight_scale,
                self.weight_zero_point,
                0,
                -127,
                127,
                torch.int8,
            )
            return torch.nn.functional.conv2d(dequantized, weight, padding=1)

    def test_dynamic_quant_per_channel_binary_chain_lowers_and_runs(self):
        # Regression test: the full XNNPACK lowering of this graph must run
        # without an xnn_status_invalid_parameter from a binary op whose operands
        # ended up in mismatched (NHWC vs NCHW) memory formats.
        model = self.DynamicQuantPerChannelBinaryChain().eval()
        activation = torch.randn(1, 8, 16, 16)
        (
            Tester(model, (activation,))
            .export()
            .to_edge_transform_and_lower()
            .to_executorch()
            .serialize()
            .run_method_and_compare_outputs()
        )

    def _assert_4d_params_tagged_nchw(self, exported_program):
        param_nodes = [
            node
            for node in exported_program.graph_module.graph.nodes
            if is_param_node(exported_program, node)
            and isinstance(node.meta.get("val"), torch.Tensor)
            and node.meta["val"].ndim == 4
        ]
        self.assertTrue(param_nodes)
        for node in param_nodes:
            self.assertIn(ChannelsLastTaggedReshapePass.XNN_NHWC_NODE, node.meta)
            self.assertFalse(ChannelsLastTaggedReshapePass.is_nhwc_node(node))

    def test_channels_last_param_input_to_nchw_no_extra_copy(self):
        class ChannelsLastBufferSqueeze(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "buf",
                    torch.randn(1, 4, 2, 2).to(memory_format=torch.channels_last),
                )

            def forward(self, x):
                return x + self.buf.squeeze(0)

        tester = (
            Tester(ChannelsLastBufferSqueeze().eval(), (torch.randn(4, 2, 2),))
            .export()
            .to_edge()
            .run_passes(self.PassStage)
            .check_not([self.to_copy_name])
            .run_method_and_compare_outputs()
        )
        self._assert_4d_params_tagged_nchw(
            tester.get_artifact(StageType.RUN_PASSES).exported_program()
        )

    def test_channels_last_conv_filter(self):
        x_contig = torch.randn(2, 16, 8, 8)
        x_cl = x_contig.to(memory_format=torch.channels_last)
        for mod, inp in (
            (
                torch.nn.Conv2d(16, 32, 3).to(memory_format=torch.channels_last),
                x_contig,
            ),
            (
                torch.nn.Conv2d(16, 32, 3).to(memory_format=torch.channels_last),
                x_cl,
            ),
            (
                torch.nn.ConvTranspose2d(16, 32, 3).to(
                    memory_format=torch.channels_last
                ),
                x_contig,
            ),
        ):
            with self.subTest(mod=type(mod).__name__, cl_in=inp is x_cl):
                tester = (
                    Tester(mod.eval(), (inp,))
                    .export()
                    .to_edge()
                    .run_passes(self.PassStage)
                )
                if inp is x_cl:
                    tester.check_not([self.to_copy_name])
                else:
                    tester.check_count({self.to_copy_name: 1})
                tester.run_method_and_compare_outputs()
                self._assert_4d_params_tagged_nchw(
                    tester.get_artifact(StageType.RUN_PASSES).exported_program()
                )
                (
                    Tester(mod.eval(), (inp,))
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs()
                )

    def test_quantized_channels_last_conv_filter(self):
        x = torch.randn(2, 16, 8, 8)
        for is_dynamic in (False, True):
            with self.subTest(is_dynamic=is_dynamic):
                mod = (
                    torch.nn.Conv2d(16, 32, 3)
                    .to(memory_format=torch.channels_last)
                    .eval()
                )
                qconfig = get_symmetric_quantization_config(
                    is_per_channel=True,
                    is_dynamic=is_dynamic,
                )
                tester = (
                    Tester(mod, (x,))
                    .quantize(Quantize(quantization_config=qconfig))
                    .export()
                    .to_edge()
                    .run_passes(self.PassStage)
                    .run_method_and_compare_outputs()
                )
                self._assert_4d_params_tagged_nchw(
                    tester.get_artifact(StageType.RUN_PASSES).exported_program()
                )
                # Dynamic quant leaves activations float so qtol is bypassed, matching test_conv3d.
                lowered_tol = {"atol": 5e-2} if is_dynamic else {"qtol": 1}
                (
                    Tester(mod, (x,))
                    .quantize(Quantize(quantization_config=qconfig))
                    .export()
                    .to_edge_transform_and_lower()
                    .check_count({"torch.ops.higher_order.executorch_call_delegate": 1})
                    .to_executorch()
                    .serialize()
                    .run_method_and_compare_outputs(**lowered_tol)
                )
