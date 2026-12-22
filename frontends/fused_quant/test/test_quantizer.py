# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import unittest
from collections.abc import Callable

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.test.program_builder import IrMode, ProgramBuilder
from executorch.backends.transforms.fused_quant.graph_utils import (
    is_dequantize_node,
    is_per_channel_quant_node,
    is_per_tensor_quant_node,
    is_quantize_node,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.frontends.fused_quant.quantizer.quantizer import (
    _duplicate_shared_dequantize,
    FusedQuantQuantizer,
    get_core_aten_quantizers,
    GroupedTransposedConvolutionQuantizer,
    keep_in_float,
    module_fqn_filter,
    NoopQuantizer,
    OpQuantizer,
    QUANTIZED_KEY,
    with_node_filter,
)
from parameterized import parameterized
from torch import fx, nn
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torchao.quantization.pt2e import MinMaxObserver, PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationConfig, QuantizationSpec


def _qconfig(weight_per_channel: bool) -> QuantizationConfig:
    activation = QuantizationSpec(
        dtype=torch.int8,
        quant_min=-128,
        quant_max=127,
        qscheme=torch.per_tensor_affine,
        observer_or_fake_quant_ctr=MinMaxObserver,
    )
    weight = QuantizationSpec(
        dtype=torch.int8,
        quant_min=-127,
        quant_max=127,
        qscheme=(
            torch.per_channel_symmetric
            if weight_per_channel
            else torch.per_tensor_symmetric
        ),
        ch_axis=0 if weight_per_channel else None,
        observer_or_fake_quant_ctr=(
            PerChannelMinMaxObserver if weight_per_channel else MinMaxObserver
        ),
    )
    return QuantizationConfig(activation, activation, weight, None)


def _core_quantizer() -> FusedQuantQuantizer:
    return FusedQuantQuantizer(
        get_core_aten_quantizers(
            _qconfig(weight_per_channel=False), _qconfig(weight_per_channel=True)
        )
    )


def _quantize(
    model: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    quantizer: FusedQuantQuantizer,
) -> fx.GraphModule:
    """Export to core ATen, then annotate, calibrate and convert, ready to fuse."""
    exported = torch.export.export(model.eval(), inputs).run_decompositions()
    prepared = prepare_pt2e(exported.module(), quantizer)
    prepared(*inputs)
    return convert_pt2e(prepared)


class _Unary(nn.Module):
    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)


class _Binary(nn.Module):
    def __init__(
        self, fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.fn(x, y)


class GetCoreAtenQuantizersTest(unittest.TestCase):
    def test_every_op_fuses(self) -> None:
        """Each op reaches its quantizer through export's decompositions and fuses.

        A Python scalar operand keeps ``aten.add.Tensor`` (and mul, sub), so the
        scalar cases check that those fuse into the ``.Scalar`` overload.
        """
        torch.manual_seed(0)
        aten, fused_quant = torch.ops.aten, torch.ops.fused_quant
        vector, image = (2, 8), (1, 3, 6, 6)
        cases = [
            (
                "add",
                _Binary(torch.add),
                [vector, vector],
                aten.add.Tensor,
                fused_quant.add.default,
            ),
            (
                "add_scalar",
                _Unary(lambda x: x + 1.0),
                [vector],
                aten.add.Scalar,
                fused_quant.add.Scalar,
            ),
            (
                "mul",
                _Binary(torch.mul),
                [vector, vector],
                aten.mul.Tensor,
                fused_quant.mul.default,
            ),
            (
                "mul_scalar",
                _Unary(lambda x: x * 2.0),
                [vector],
                aten.mul.Scalar,
                fused_quant.mul.Scalar,
            ),
            (
                "sub",
                _Binary(torch.sub),
                [vector, vector],
                aten.sub.Tensor,
                fused_quant.sub.default,
            ),
            (
                "sub_scalar",
                _Unary(lambda x: x - 1.0),
                [vector],
                aten.sub.Scalar,
                fused_quant.sub.Scalar,
            ),
            (
                "div",
                _Binary(torch.div),
                [vector, vector],
                aten.div.Tensor,
                fused_quant.div.default,
            ),
            (
                "div_scalar",
                _Unary(lambda x: x / 4.0),
                [vector],
                aten.div.Scalar,
                fused_quant.div.Scalar,
            ),
            (
                "minimum",
                _Binary(torch.minimum),
                [vector, vector],
                aten.minimum.default,
                fused_quant.minimum.default,
            ),
            (
                "maximum",
                _Binary(torch.maximum),
                [vector, vector],
                aten.maximum.default,
                fused_quant.maximum.default,
            ),
            (
                "bmm",
                _Binary(torch.bmm),
                [(2, 3, 4), (2, 4, 5)],
                aten.bmm.default,
                fused_quant.bmm.default,
            ),
            ("relu", nn.ReLU(), [vector], aten.relu.default, fused_quant.relu.default),
            (
                "max_pool2d",
                nn.MaxPool2d(2),
                [image],
                aten.max_pool2d_with_indices.default,
                fused_quant.max_pool2d_with_indices.default,
            ),
            (
                "avg_pool2d",
                nn.AvgPool2d(2),
                [image],
                aten.avg_pool2d.default,
                fused_quant.avg_pool2d.default,
            ),
            (
                "convolution",
                nn.Conv2d(3, 4, 3),
                [image],
                aten.convolution.default,
                fused_quant.convolution.default,
            ),
            (
                "sigmoid",
                nn.Sigmoid(),
                [vector],
                aten.sigmoid.default,
                fused_quant.sigmoid.default,
            ),
            ("tanh", nn.Tanh(), [vector], aten.tanh.default, fused_quant.tanh.default),
            (
                "hardtanh",
                nn.Hardtanh(),
                [vector],
                aten.hardtanh.default,
                fused_quant.hard_tanh.default,
            ),
            ("gelu", nn.GELU(), [vector], aten.gelu.default, fused_quant.gelu.default),
            (
                "leaky_relu",
                nn.LeakyReLU(0.1),
                [vector],
                aten.leaky_relu.default,
                fused_quant.leaky_relu.default,
            ),
            (
                "rsqrt",
                _Unary(lambda x: torch.rsqrt(x.abs() + 1.0)),
                [vector],
                aten.rsqrt.default,
                fused_quant.rsqrt.default,
            ),
            (
                "sqrt",
                _Unary(lambda x: torch.sqrt(x.abs())),
                [vector],
                aten.sqrt.default,
                fused_quant.sqrt.default,
            ),
            (
                "pow",
                _Unary(lambda x: x.pow(2)),
                [vector],
                aten.pow.Tensor_Scalar,
                fused_quant.pow.Tensor_Scalar,
            ),
            (
                "clamp",
                _Unary(lambda x: torch.clamp(x, min=-0.5, max=0.5)),
                [vector],
                aten.clamp.default,
                fused_quant.clamp.default,
            ),
            (
                "mean",
                _Unary(lambda x: x.mean(dim=-1, keepdim=True)),
                [vector],
                aten.mean.dim,
                fused_quant.mean.dim,
            ),
            (
                "sum",
                _Unary(lambda x: x.sum(dim=-1, keepdim=True)),
                [vector],
                aten.sum.dim_IntList,
                fused_quant.sum.dim_IntList,
            ),
            (
                "amax",
                _Unary(lambda x: x.amax(dim=-1, keepdim=True)),
                [vector],
                aten.amax.default,
                fused_quant.amax.default,
            ),
            (
                "softmax",
                nn.Softmax(dim=-1),
                [vector],
                aten._softmax.default,
                fused_quant._softmax.default,
            ),
            (
                "log_softmax",
                nn.LogSoftmax(dim=-1),
                [vector],
                aten._log_softmax.default,
                fused_quant._log_softmax.default,
            ),
            (
                "layer_norm",
                nn.LayerNorm(8),
                [vector],
                aten.native_layer_norm.default,
                fused_quant.native_layer_norm.default,
            ),
        ]
        for name, model, shapes, aten_op, fused_op in cases:
            with self.subTest(name):
                inputs = tuple(torch.randn(shape) for shape in shapes)
                quantizer = _core_quantizer()
                program = torch.export.export(
                    _quantize(model, inputs, quantizer), inputs
                )

                quantizer.fuse(program)

                targets = {node.target for node in program.graph.nodes}
                self.assertIn(fused_op, targets)
                self.assertNotIn(aten_op, targets)


class ConvolutionQuantizerTest(unittest.TestCase):
    @parameterized.expand(
        [
            # The weight is (C_out, C_in, kH, kW): output channels on axis 0.
            ("convolution", nn.Conv2d, 1, 0),
            # Transposed, it is (C_in, C_out, kH, kW): output channels on axis 1.
            ("transposed", nn.ConvTranspose2d, 1, 1),
            # Grouped, axis 1 holds only C_out // groups channels: per tensor.
            ("grouped_transposed", nn.ConvTranspose2d, 2, None),
        ]
    )
    def test_weight_axis(
        self,
        _name: str,
        conv_type: Callable[..., nn.Module],
        groups: int,
        axis: int | None,
    ) -> None:
        torch.manual_seed(0)
        inputs = (torch.randn(1, 4, 6, 6),)
        graph_module = _quantize(
            conv_type(4, 8, 3, groups=groups), inputs, _core_quantizer()
        )

        (conv,) = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        )
        weight = get_arg(conv, "weight", fx.Node)
        if axis is None:
            self.assertTrue(is_per_tensor_quant_node(weight), str(weight.target))
        else:
            self.assertTrue(is_per_channel_quant_node(weight), str(weight.target))
            self.assertEqual(axis, get_arg(weight, "axis", int))

    def test_one_config_gives_grouped_transposed_per_tensor_weights(self) -> None:
        """Without weighted_config, a grouped transposed convolution gets the
        weights per tensor, including from a weight spec with default bounds."""
        torch.manual_seed(0)
        per_channel = _qconfig(weight_per_channel=True)
        assert per_channel.weight is not None
        config = dataclasses.replace(
            per_channel,
            weight=dataclasses.replace(
                per_channel.weight, quant_min=None, quant_max=None
            ),
        )

        graph_module = _quantize(
            nn.ConvTranspose2d(4, 8, 3, groups=2),
            (torch.randn(1, 4, 6, 6),),
            FusedQuantQuantizer(get_core_aten_quantizers(config)),
        )

        (conv,) = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        )
        self.assertTrue(is_per_tensor_quant_node(get_arg(conv, "weight", fx.Node)))

    def test_grouped_transposed_config_needs_per_tensor_weights(self) -> None:
        per_tensor = _qconfig(weight_per_channel=False)
        per_channel = _qconfig(weight_per_channel=True)
        for name, weight in (
            ("unquantized", None),
            ("per_channel", per_channel.weight),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "per tensor"):
                GroupedTransposedConvolutionQuantizer.from_configs(
                    dataclasses.replace(per_tensor, weight=weight),
                    per_channel,
                )

    def test_grouped_transposed_uses_weighted_config_when_per_tensor(self) -> None:
        per_tensor = _qconfig(weight_per_channel=False)
        activation_only = dataclasses.replace(per_tensor, weight=None)

        quantizer = GroupedTransposedConvolutionQuantizer.from_configs(
            activation_only, per_tensor
        )

        self.assertIs(quantizer.config, per_tensor)


def _fuse_claimed(program: ExportedProgram, quantizer: OpQuantizer) -> ExportedProgram:
    for node in program.graph.find_nodes(op="call_function", target=quantizer.op):
        node.meta.setdefault("custom", {})[QUANTIZED_KEY] = True
    FusedQuantQuantizer([quantizer]).fuse(program)
    return program


def _affine_dq_relu(
    scale_shape: tuple[int, ...], bounds: bool, zero_point: bool
) -> ExportedProgram:
    """int8 constant -> dequantize_affine (block_size [1, 4]) -> relu."""
    builder = ProgramBuilder(mode=IrMode.ATEN)
    x = builder.placeholder(
        "x",
        torch.randint(-128, 128, (2, 4), dtype=torch.int8),
        input_kind=InputKind.CONSTANT_TENSOR,
    )
    scale = builder.placeholder(
        "scale", torch.full(scale_shape, 0.05), input_kind=InputKind.CONSTANT_TENSOR
    )
    zp = (
        builder.placeholder(
            "zero_point",
            torch.zeros(scale_shape, dtype=torch.int32),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        if zero_point
        else None
    )
    qparams = ([1, 4], scale, zp, torch.int8, *((-128, 127) if bounds else ()))
    dq = builder.call_operator(
        torch.ops.torchao.dequantize_affine.default, (x, *qparams)
    )
    relu = builder.call_operator(torch.ops.aten.relu.default, (dq,))
    builder.output([relu])
    return builder.get_program()


class AffineQDQFusionTest(unittest.TestCase):
    def test_canonical_affine_dq_fuses(self) -> None:
        program = _affine_dq_relu((2, 1), bounds=True, zero_point=True)

        _fuse_claimed(
            program,
            OpQuantizer(
                torch.ops.aten.relu.default,
                torch.ops.fused_quant.relu.default,
                _qconfig(False),
            ),
        )

        (fused,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.fused_quant.relu.default
        )
        self.assertEqual(fused.args[0].meta["val"].dtype, torch.int8)

    @parameterized.expand(
        [
            ("omitted_bounds", (2, 1), False, True),
            ("flat_qparams", (2,), True, True),
            ("absent_zero_point", (2, 1), True, False),
        ]
    )
    def test_non_canonical_affine_dq_rejected(
        self,
        _name: str,
        scale_shape: tuple[int, ...],
        bounds: bool,
        zero_point: bool,
    ) -> None:
        program = _affine_dq_relu(scale_shape, bounds, zero_point)

        with self.assertRaisesRegex(ValueError, "canonical"):
            _fuse_claimed(
                program,
                OpQuantizer(
                    torch.ops.aten.relu.default,
                    torch.ops.fused_quant.relu.default,
                    _qconfig(False),
                ),
            )

    def test_non_canonical_qdq_rejected_before_anything_fuses(self) -> None:
        builder = ProgramBuilder(mode=IrMode.ATEN)
        x = builder.placeholder("x", torch.randn(2, 4))
        q = builder.call_operator(
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
            (x, 0.05, 0, -128, 127, torch.int8),
        )
        dq = builder.call_operator(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            (q, 0.05, 0, -128, 127, torch.int8),
        )
        relu = builder.call_operator(torch.ops.aten.relu.default, (dq,))
        scale = builder.placeholder(
            "scale", torch.full((2,), 0.05), input_kind=InputKind.CONSTANT_TENSOR
        )
        zp = builder.placeholder(
            "zero_point",
            torch.zeros(2, dtype=torch.int32),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        w = builder.placeholder(
            "w",
            torch.randint(-128, 128, (2, 4), dtype=torch.int8),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        dq_w = builder.call_operator(
            torch.ops.torchao.dequantize_affine.default,
            (w, [1, 4], scale, zp, torch.int8, -128, 127),
        )
        sigmoid = builder.call_operator(torch.ops.aten.sigmoid.default, (dq_w,))
        builder.output([relu, sigmoid])
        program = builder.get_program()
        quantizers = [
            OpQuantizer(op, fused_op, _qconfig(False))
            for op, fused_op in (
                (torch.ops.aten.relu.default, torch.ops.fused_quant.relu.default),
                (
                    torch.ops.aten.sigmoid.default,
                    torch.ops.fused_quant.sigmoid.default,
                ),
            )
        ]
        for quantizer in quantizers:
            for node in program.graph.find_nodes(
                op="call_function", target=quantizer.op
            ):
                node.meta.setdefault("custom", {})[QUANTIZED_KEY] = True

        with self.assertRaisesRegex(ValueError, "canonical"):
            FusedQuantQuantizer(quantizers).fuse(program)

        self.assertEqual(
            program.graph.find_nodes(
                op="call_function", target=torch.ops.fused_quant.relu.default
            ),
            [],
        )

    def test_per_channel_activation_dequantize_fuses(self) -> None:
        inp = torch.randn(1, 3, 2, 2)
        builder = ProgramBuilder(mode=IrMode.ATEN)
        x = builder.placeholder("x", inp)
        scales = builder.placeholder(
            "scales",
            torch.tensor([0.05, 0.1, 0.2]),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        zero_points = builder.placeholder(
            "zero_points",
            torch.zeros(3, dtype=torch.int64),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        qparams = (scales, zero_points, 1, -128, 127, torch.int8)
        q = builder.call_operator(
            torch.ops.quantized_decomposed.quantize_per_channel.default, (x, *qparams)
        )
        dq = builder.call_operator(
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            (q, *qparams),
        )
        builder.output([builder.call_operator(torch.ops.aten.relu.default, (dq,))])
        program = builder.get_program()
        expected = program.module()(inp)

        _fuse_claimed(
            program,
            OpQuantizer(
                torch.ops.aten.relu.default,
                torch.ops.fused_quant.relu.default,
                _qconfig(False),
            ),
        )

        (fused,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.fused_quant.relu.default
        )
        self.assertEqual(fused.args[0].meta["val"].dtype, torch.int8)
        torch.testing.assert_close(program.module()(inp), expected)


class ConfigForTest(unittest.TestCase):
    def test_config_for_varies_annotation_per_node(self) -> None:
        class _TwoConvs(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.small = nn.Conv2d(4, 4, 1)
                self.large = nn.Conv2d(4, 8, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.large(self.small(x))

        class _ChannelDependentConvQuantizer(OpQuantizer):
            def __init__(
                self,
                small_config: QuantizationConfig,
                large_config: QuantizationConfig,
            ) -> None:
                super().__init__(
                    torch.ops.aten.convolution.default,
                    torch.ops.fused_quant.convolution.default,
                    small_config,
                    activation_names=("input",),
                    weight_names=("weight",),
                    other_names=("bias",),
                )
                self.large_config = large_config

            def config_for(self, node: fx.Node) -> QuantizationConfig:
                if node.meta["val"].shape[1] > 4:
                    return self.large_config
                return self.config

        torch.manual_seed(0)
        inputs = (torch.randn(1, 4, 4, 4),)
        quantizer = FusedQuantQuantizer(
            [
                _ChannelDependentConvQuantizer(
                    _qconfig(weight_per_channel=False),
                    _qconfig(weight_per_channel=True),
                )
            ]
        )
        graph_module = _quantize(_TwoConvs(), inputs, quantizer)

        small, large = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        )
        self.assertTrue(is_per_tensor_quant_node(get_arg(small, "weight", fx.Node)))
        self.assertTrue(is_per_channel_quant_node(get_arg(large, "weight", fx.Node)))


class UnobservedClaimTest(unittest.TestCase):
    def test_node_reading_dequantize_is_claimed_and_fused(self) -> None:
        program = _affine_dq_relu((2, 1), bounds=True, zero_point=True)
        quantizer = OpQuantizer(
            torch.ops.aten.relu.default,
            torch.ops.fused_quant.relu.default,
            QuantizationConfig(None, None, None, None),
            activation_names=(),
            other_names=("input",),
        )
        (relu,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.relu.default
        )

        quantizer.annotate(program.graph_module)
        FusedQuantQuantizer([quantizer]).fuse(program)

        self.assertTrue(relu.meta["custom"][QUANTIZED_KEY])
        (fused,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.fused_quant.relu.default
        )
        self.assertEqual(fused.args[0].meta["val"].dtype, torch.int8)

    def test_float_node_is_claimed_and_fused_without_qparams(self) -> None:
        builder = ProgramBuilder(mode=IrMode.ATEN)
        x = builder.placeholder("x", torch.randn(2, 4))
        builder.output([builder.call_operator(torch.ops.aten.relu.default, (x,))])
        program = builder.get_program()
        quantizer = OpQuantizer(
            torch.ops.aten.relu.default,
            torch.ops.fused_quant.relu.default,
            QuantizationConfig(None, None, None, None),
            activation_names=(),
            other_names=("input",),
        )

        quantizer.annotate(program.graph_module)

        (relu,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.relu.default
        )
        self.assertTrue(relu.meta["custom"][QUANTIZED_KEY])
        self.assertTrue(FusedQuantQuantizer([quantizer]).fuse(program))
        (fused,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.fused_quant.relu.default
        )
        self.assertEqual(fused.args[0].meta["val"].dtype, torch.float32)
        self.assertEqual(fused.meta["val"].dtype, torch.float32)


def _shared_dq_program(affine: bool) -> ExportedProgram:
    """x -> q -> dq -> {relu, sigmoid} -> add, with one dq shared by two users."""
    builder = ProgramBuilder(mode=IrMode.ATEN)
    x = builder.placeholder("x", torch.randn(2, 4))
    if affine:
        scale = builder.placeholder(
            "scale", torch.full((1, 1), 0.05), input_kind=InputKind.CONSTANT_TENSOR
        )
        zp = builder.placeholder(
            "zero_point",
            torch.zeros((1, 1), dtype=torch.int32),
            input_kind=InputKind.CONSTANT_TENSOR,
        )
        qparams = ([2, 4], scale, zp, torch.int8, -128, 127)
        q = builder.call_operator(
            torch.ops.torchao.quantize_affine.default, (x, *qparams)
        )
        dq = builder.call_operator(
            torch.ops.torchao.dequantize_affine.default, (q, *qparams, torch.float32)
        )
    else:
        qparams = (0.05, 0, -128, 127, torch.int8)
        q = builder.call_operator(
            torch.ops.quantized_decomposed.quantize_per_tensor.default, (x, *qparams)
        )
        dq = builder.call_operator(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default, (q, *qparams)
        )
    relu = builder.call_operator(torch.ops.aten.relu.default, (dq,))
    sigmoid = builder.call_operator(torch.ops.aten.sigmoid.default, (dq,))
    builder.output([builder.call_operator(torch.ops.aten.add.Tensor, (relu, sigmoid))])
    return builder.get_program()


class DuplicateSharedDequantizeTest(unittest.TestCase):
    @parameterized.expand([("decomposed", False), ("affine", True)])
    def test_splits_shared_dq_for_claimed_users(self, _name: str, affine: bool) -> None:
        program = _shared_dq_program(affine)
        (relu,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.relu.default
        )
        (sigmoid,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.sigmoid.default
        )
        relu.meta.setdefault("custom", {})[QUANTIZED_KEY] = True
        sigmoid.meta.setdefault("custom", {})[QUANTIZED_KEY] = True

        self.assertTrue(_duplicate_shared_dequantize(program.graph))
        self.assertIsNot(relu.args[0], sigmoid.args[0])
        for user in (relu, sigmoid):
            dq = user.args[0]
            self.assertIsInstance(dq, fx.Node)
            self.assertTrue(is_dequantize_node(dq))
            self.assertEqual(len(dq.users), 1)
        # Already private: second call is a no-op.
        self.assertFalse(_duplicate_shared_dequantize(program.graph))

    def test_leaves_unclaimed_users_alone(self) -> None:
        program = _shared_dq_program(affine=False)
        (relu,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.relu.default
        )
        (sigmoid,) = program.graph.find_nodes(
            op="call_function", target=torch.ops.aten.sigmoid.default
        )

        self.assertFalse(_duplicate_shared_dequantize(program.graph))
        self.assertIs(relu.args[0], sigmoid.args[0])

        original_dq = relu.args[0]
        relu.meta.setdefault("custom", {})[QUANTIZED_KEY] = True
        self.assertTrue(_duplicate_shared_dequantize(program.graph))
        self.assertIsNot(relu.args[0], original_dq)
        self.assertIs(sigmoid.args[0], original_dq)


def _two_convs() -> nn.Sequential:
    model = nn.Sequential()
    model.add_module("first", nn.Conv2d(3, 4, 3))
    model.add_module("second", nn.Conv2d(4, 4, 3))
    return model


class WithNodeFilterTest(unittest.TestCase):
    def test_copies_own_only_the_nodes_both_filters_accept(self) -> None:
        relu, sigmoid = torch.ops.aten.relu.default, torch.ops.aten.sigmoid.default
        unfiltered = OpQuantizer(
            relu, torch.ops.fused_quant.relu.default, _qconfig(False)
        )
        filtered = NoopQuantizer(sigmoid, node_filter=lambda node: node.name != "b")
        graph = fx.Graph()
        x = graph.placeholder("x")
        nodes = {
            name: graph.call_function(target, (x,), name=name)
            for name, target in (("a", relu), ("b", sigmoid), ("c", sigmoid))
        }
        for node in graph.nodes:
            node.meta["val"] = torch.randn(2)

        scoped_relu, scoped_sigmoid = with_node_filter(
            [unfiltered, filtered], lambda node: node.name != "c"
        )

        self.assertIsInstance(scoped_sigmoid, NoopQuantizer)
        self.assertTrue(scoped_relu.matches(nodes["a"]))
        self.assertFalse(scoped_sigmoid.matches(nodes["b"]))
        self.assertFalse(scoped_sigmoid.matches(nodes["c"]))
        self.assertIsNone(unfiltered.node_filter)
        self.assertTrue(filtered.matches(nodes["c"]))

    def test_rejects_a_quantizer_that_is_not_per_op(self) -> None:
        with self.assertRaisesRegex(TypeError, "FusedQuantQuantizer"):
            with_node_filter([_core_quantizer()], lambda node: True)

    def test_scoped_quantizers_override_the_defaults(self) -> None:
        torch.manual_seed(0)
        per_tensor = _qconfig(weight_per_channel=False)
        overrides = with_node_filter(
            get_core_aten_quantizers(per_tensor, per_tensor),
            module_fqn_filter("^second$"),
        )
        quantizer = FusedQuantQuantizer(
            [
                *overrides,
                *get_core_aten_quantizers(
                    per_tensor, _qconfig(weight_per_channel=True)
                ),
            ]
        )

        graph_module = _quantize(_two_convs(), (torch.randn(1, 3, 8, 8),), quantizer)

        first, second = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        )
        self.assertTrue(is_per_channel_quant_node(get_arg(first, "weight", fx.Node)))
        self.assertTrue(is_per_tensor_quant_node(get_arg(second, "weight", fx.Node)))


class KeepInFloatTest(unittest.TestCase):
    def test_one_noop_per_distinct_op(self) -> None:
        quantizers = get_core_aten_quantizers(_qconfig(False), _qconfig(True))
        node_filter = module_fqn_filter("^second$")

        noops = keep_in_float([*quantizers, *quantizers], node_filter)

        self.assertEqual(
            [q.op for q in noops], list(dict.fromkeys(q.op for q in quantizers))
        )
        self.assertTrue(all(q.node_filter is node_filter for q in noops))

    def test_rejects_a_quantizer_that_is_not_per_op(self) -> None:
        with self.assertRaisesRegex(TypeError, "FusedQuantQuantizer"):
            keep_in_float([_core_quantizer()], lambda node: True)

    def test_scope_stays_in_float(self) -> None:
        torch.manual_seed(0)
        defaults = get_core_aten_quantizers(_qconfig(False), _qconfig(True))
        quantizer = FusedQuantQuantizer(
            [*keep_in_float(defaults, module_fqn_filter("^second$")), *defaults]
        )

        graph_module = _quantize(_two_convs(), (torch.randn(1, 3, 8, 8),), quantizer)

        first, second = graph_module.graph.find_nodes(
            op="call_function", target=torch.ops.aten.convolution.default
        )
        self.assertTrue(is_dequantize_node(get_arg(first, "weight", fx.Node)))
        self.assertFalse(is_dequantize_node(get_arg(second, "weight", fx.Node)))
        self.assertFalse(any(is_quantize_node(user) for user in second.users))
