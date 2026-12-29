# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
import torch
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.frontends.fused_quant.quantizer import presets
from executorch.frontends.fused_quant.quantizer.quantizer import (
    get_core_aten_quantizers,
    NoopQuantizer,
    OpQuantizer,
    QuantizerBase,
)
from executorch.frontends.fused_quant.quantizer.scheme import (
    build_fused_quant_quantizer,
    QuantizationScheme,
)
from torch import fx, nn
from torch.export import ExportedProgram
from torchao.quantization.pt2e import HistogramObserver, PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
from torchao.quantization.pt2e.quantizer import QuantizationConfig, QuantizationSpec

_FUSED_OPS = (
    torch.ops.fused_quant.convolution.default,
    torch.ops.fused_quant.relu.default,
)
_FLOAT_OPS = (torch.ops.aten.convolution.default, torch.ops.aten.relu.default)


def _model() -> nn.Sequential:
    model = nn.Sequential()
    model.add_module("first", nn.Conv2d(3, 4, 3))
    model.add_module("act", nn.ReLU())
    model.add_module("second", nn.Conv2d(4, 4, 3))
    return model


class _Rewrites(QuantizerBase):
    """A quantizer that is not per op."""

    def annotate(self, model: fx.GraphModule) -> fx.GraphModule:
        return model

    def fuse(self, exported_program: ExportedProgram) -> bool:
        return False

    def preserved_ops(self) -> list[torch._ops.OpOverload]:
        return []


def _quantize(scheme: QuantizationScheme) -> dict[str, fx.Node]:
    """Quantize and fuse _model() with the core quantizers resolved from scheme;
    return its op nodes by module name."""
    torch.manual_seed(0)
    inputs = (torch.randn(1, 3, 8, 8),)
    quantizer = build_fused_quant_quantizer(scheme, get_core_aten_quantizers)
    exported = torch.export.export(_model().eval(), inputs).run_decompositions()
    prepared = prepare_pt2e(exported.module(), quantizer)
    prepared(*inputs)
    program = torch.export.export(convert_pt2e(prepared), inputs)
    quantizer.fuse(program)
    first, act, second = (
        node
        for node in program.graph.nodes
        if node.target in (*_FUSED_OPS, *_FLOAT_OPS)
    )
    return {"first": first, "act": act, "second": second}


def _out_dtype(node: fx.Node) -> torch.dtype | None:
    """The dtype node's output is quantized to, or None if node stayed float."""
    return get_arg(node, "out_dtype") if node.target in _FUSED_OPS else None


def _weight_is_quantized(conv: fx.Node) -> bool:
    return conv.target in _FUSED_OPS and get_arg(conv, "weight_scale") is not None


class QuantizationSchemeTest(unittest.TestCase):
    def test_default_applies_everywhere_without_rules(self) -> None:
        nodes = _quantize(QuantizationScheme(presets.A8W8))

        self.assertEqual(
            [_out_dtype(node) for node in nodes.values()], [torch.int8] * 3
        )
        self.assertTrue(_weight_is_quantized(nodes["second"]))

    def test_module_name_rule(self) -> None:
        nodes = _quantize(
            QuantizationScheme(presets.A8W8).set_module_name("^second$", presets.A16W8)
        )

        self.assertEqual(_out_dtype(nodes["act"]), torch.int8)
        self.assertEqual(_out_dtype(nodes["second"]), torch.int16)

    def test_later_rule_takes_precedence(self) -> None:
        nodes = _quantize(
            QuantizationScheme(presets.A8W8)
            .set_module_name("^second$", presets.FP)
            .set_module_name("^second$", presets.A16W8)
        )

        self.assertEqual(_out_dtype(nodes["second"]), torch.int16)

    def test_float_scope_over_an_earlier_rule(self) -> None:
        nodes = _quantize(
            QuantizationScheme(presets.A8W8)
            .set_module_name("^second$", presets.A16W8)
            .set_module_name("^second$", presets.FP)
        )

        self.assertIsNone(_out_dtype(nodes["second"]))
        self.assertTrue(_weight_is_quantized(nodes["first"]))

    def test_module_type_rule(self) -> None:
        nodes = _quantize(
            QuantizationScheme(presets.A8W8).set_module_type(nn.ReLU, presets.FP)
        )

        self.assertIsNone(_out_dtype(nodes["act"]))
        self.assertTrue(_weight_is_quantized(nodes["first"]))
        self.assertTrue(_weight_is_quantized(nodes["second"]))

    def test_node_target_rule(self) -> None:
        nodes = _quantize(
            QuantizationScheme(presets.A8W8).set_node_target(
                torch.ops.aten.convolution.default, presets.FP
            )
        )

        self.assertIsNone(_out_dtype(nodes["first"]))
        self.assertIsNone(_out_dtype(nodes["second"]))
        self.assertEqual(_out_dtype(nodes["act"]), torch.int8)

    def test_node_filter_rule(self) -> None:
        def is_relu(node: fx.Node) -> bool:
            return node.target == torch.ops.aten.relu.default

        scheme = QuantizationScheme(presets.A8W8).set_node_filter(
            is_relu, presets.A16W8
        )

        nodes = _quantize(scheme)

        self.assertEqual(_out_dtype(nodes["act"]), torch.int16)
        self.assertEqual(_out_dtype(nodes["first"]), torch.int8)
        self.assertEqual(scheme.rules[0].description, "node filter is_relu")

    def test_default_none_leaves_the_rest_in_float(self) -> None:
        nodes = _quantize(
            QuantizationScheme(None).set_module_name("^second$", presets.A8W8)
        )

        self.assertIsNone(_out_dtype(nodes["first"]))
        self.assertIsNone(_out_dtype(nodes["act"]))
        self.assertEqual(_out_dtype(nodes["second"]), torch.int8)
        self.assertTrue(_weight_is_quantized(nodes["second"]))

    def test_rules_are_ordered_and_described(self) -> None:
        scheme = (
            QuantizationScheme(presets.A8W8)
            .set_module_name("attention", presets.A16W8)
            .set_module_type(nn.LayerNorm, presets.FP)
            .set_node_target(torch.ops.aten.add.Tensor, presets.FP)
            .set_node_filter(lambda node: True, presets.FP, description="everything")
        )

        self.assertEqual(
            [(rule.description, rule.config) for rule in scheme.rules],
            [
                ("module name 'attention'", presets.A16W8),
                ("module type LayerNorm", None),
                ("node target aten.add.Tensor", None),
                ("everything", None),
            ],
        )
        self.assertIsInstance(scheme.rules, tuple)


class BuildFusedQuantQuantizerTest(unittest.TestCase):
    def test_resolves_rules_latest_first_then_the_default(self) -> None:
        configs: list[QuantizationConfig] = []

        def op_quantizers_for(config: QuantizationConfig) -> list[QuantizerBase]:
            configs.append(config)
            return get_core_aten_quantizers(config)

        prefix, suffix = _Rewrites(), _Rewrites()
        scheme = (
            QuantizationScheme(presets.A8W8)
            .set_module_name("a", presets.FP)
            .set_module_name("b", presets.A16W8)
        )

        quantizer = build_fused_quant_quantizer(
            scheme, op_quantizers_for, prefix=[prefix], suffix=[suffix]
        )

        self.assertEqual(configs, [presets.A8W8, presets.A16W8])
        children = quantizer.child_quantizers
        core = len(get_core_aten_quantizers(presets.A8W8))
        scoped, float_scope, default = (
            children[1 : 1 + core],
            children[1 + core : -1 - core],
            children[-1 - core : -1],
        )
        self.assertEqual((children[0], children[-1]), (prefix, suffix))
        self.assertTrue(float_scope)
        self.assertTrue(all(isinstance(q, NoopQuantizer) for q in float_scope))
        observer_free = QuantizationConfig(None, None, None, None)
        for quantizers, config in ((scoped, presets.A16W8), (default, presets.A8W8)):
            for q in quantizers:
                assert isinstance(q, OpQuantizer)
                if q.op == torch.ops.aten.upsample_nearest2d.vec:
                    self.assertEqual(q.config, observer_free, str(q.op))
                else:
                    self.assertEqual(
                        q.config.input_activation, config.input_activation, str(q.op)
                    )

    def test_rejects_a_default_quantizer_that_is_not_per_op(self) -> None:
        with self.assertRaisesRegex(TypeError, "_Rewrites"):
            build_fused_quant_quantizer(
                QuantizationScheme(presets.A8W8), lambda config: [_Rewrites()]
            )


class PresetsTest(unittest.TestCase):
    def _assert_qspec(
        self,
        qspec: QuantizationSpec | None,
        dtype: torch.dtype,
        quant_range: tuple[int, int],
        qscheme: torch.qscheme,
        observer: type,
    ) -> None:
        assert qspec is not None
        self.assertEqual(qspec.dtype, dtype)
        self.assertEqual((qspec.quant_min, qspec.quant_max), quant_range)
        self.assertEqual(qspec.qscheme, qscheme)
        self.assertIsInstance(qspec.observer_or_fake_quant_ctr(), observer)

    def test_a8w8(self) -> None:
        config = presets.A8W8
        for activation in (config.input_activation, config.output_activation):
            self._assert_qspec(
                activation,
                torch.int8,
                (-128, 127),
                torch.per_tensor_affine,
                HistogramObserver,
            )
        self._assert_qspec(
            config.weight,
            torch.int8,
            (-127, 127),
            torch.per_channel_symmetric,
            PerChannelMinMaxObserver,
        )
        assert config.weight is not None
        self.assertEqual(config.weight.ch_axis, 0)
        self.assertIsNone(config.bias)

    def test_a16w8(self) -> None:
        config = presets.A16W8
        for activation in (config.input_activation, config.output_activation):
            self._assert_qspec(
                activation,
                torch.int16,
                (-32767, 32767),
                torch.per_tensor_symmetric,
                HistogramObserver,
            )
        self.assertEqual(config.weight, presets.A8W8.weight)
        self.assertIsNone(config.bias)

    def test_fp_is_no_quantization(self) -> None:
        self.assertIsNone(presets.FP)
