# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch
from executorch.backends.transforms.fused_quant.passes import get_fused_quant_passes
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_manager import PassType
from executorch.export import export, ExportRecipe, LoweringRecipe, StageType
from executorch.frontends.fused_quant.io_layout import (
    channels_last_perm,
    inverse_perm,
    permute_io,
    to_channels_last_inputs,
    to_channels_last_io,
)
from executorch.frontends.fused_quant.quantizer import presets
from executorch.frontends.fused_quant.quantizer.quantizer import (
    get_core_aten_quantizers,
)
from executorch.frontends.fused_quant.quantizer.scheme import (
    build_fused_quant_quantizer,
    QuantizationScheme,
)
from executorch.frontends.fused_quant.recipe import (
    get_fused_quant_aten_transform_passes,
    get_fused_quant_edge_compile_config,
    get_fused_quant_portable_recipe,
    get_fused_quant_quantization_recipe,
)
from torch import nn

_aten = exir_ops.edge.aten
_fused_quant = exir_ops.edge.fused_quant


class _Conv2dResidual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(4, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv2(torch.relu(self.conv1(x))) + x)


class _Conv1dBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, 6, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


class _Conv3dBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(2, 4, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


class _ConvClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.conv(x)).mean(dim=(2, 3)))


class _MultiIOModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)

    def forward(
        self, x: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.conv(x) * scale.view(1, 4, 1, 1)
        return y, y.mean(dim=(2, 3))


def _channels_last_edge_program(
    model: nn.Module,
    inputs: list[tuple[torch.Tensor, ...]],
    scheme: QuantizationScheme | None = None,
) -> ExportedProgram:
    quantizer = build_fused_quant_quantizer(
        scheme or QuantizationScheme(presets.A8W8),
        get_core_aten_quantizers,
    )

    def edge_passes(method_name: str, program: ExportedProgram) -> list[PassType]:
        return get_fused_quant_passes(channels_last=True)

    recipe = ExportRecipe(
        name="fused_quant_channels_last_test",
        strict=False,
        quantization_recipe=get_fused_quant_quantization_recipe(quantizer),
        aten_transform_passes=get_fused_quant_aten_transform_passes(quantizer),
        lowering_recipe=LoweringRecipe(
            edge_transform_passes=[edge_passes],
            edge_compile_config=get_fused_quant_edge_compile_config(()),
        ),
        pipeline_stages=[
            StageType.SOURCE_TRANSFORM,
            StageType.QUANTIZE,
            StageType.TORCH_EXPORT,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
        ],
    )
    session = export(model=model, example_inputs=inputs, export_recipe=recipe)
    return session.get_edge_program_manager().exported_program()


class IOLayoutHelperTest(unittest.TestCase):
    def test_perm_helpers(self) -> None:
        self.assertEqual(channels_last_perm(3), (0, 2, 1))
        self.assertEqual(channels_last_perm(4), (0, 2, 3, 1))
        self.assertEqual(channels_last_perm(5), (0, 2, 3, 4, 1))
        self.assertEqual(inverse_perm((0, 2, 3, 1)), (0, 3, 1, 2))
        self.assertEqual(inverse_perm((0, 2, 1)), (0, 2, 1))
        with self.assertRaises(ValueError):
            channels_last_perm(2)
        with self.assertRaises(ValueError):
            inverse_perm((0, 2, 2))

    def test_conv2d_residual_cancels_input_and_output_permutes(self) -> None:
        torch.manual_seed(0)
        model = _Conv2dResidual().eval()
        raw_inputs = [(torch.randn(1, 4, 8, 8),) for _ in range(4)]

        nhwc_model, nhwc_inputs = to_channels_last_io(model, raw_inputs)

        # Returned tensors are contiguous NHWC with no dim_order.
        (x_nhwc,) = nhwc_inputs[0]
        self.assertEqual(tuple(x_nhwc.shape), (1, 8, 8, 4))
        self.assertTrue(x_nhwc.is_contiguous())
        self.assertEqual(x_nhwc.dim_order(), (0, 1, 2, 3))

        # Eager numerics match the original NCHW model.
        with torch.no_grad():
            expected = model(*raw_inputs[0]).permute(0, 2, 3, 1)
            actual = nhwc_model(*nhwc_inputs[0])
        torch.testing.assert_close(actual, expected)

        # Original model is untouched.
        with torch.no_grad():
            self.assertEqual(tuple(model(*raw_inputs[0]).shape), (1, 4, 8, 8))

        # Fused graph in channels_last has zero boundary permute_copy ops.
        program = _channels_last_edge_program(nhwc_model, nhwc_inputs)
        targets = [
            node.target for node in program.graph.nodes if node.op == "call_function"
        ]
        self.assertIn(_fused_quant.convolution_channels_last.default, targets)
        self.assertNotIn(_aten.permute_copy.default, targets)
        (out_node,) = program.graph.output_node().args[0]
        self.assertEqual(tuple(out_node.meta["val"].shape), (1, 8, 8, 4))

    def test_conv1d_3d_cancels_input_and_output_permutes(self) -> None:
        torch.manual_seed(0)
        model = _Conv1dBlock().eval()
        raw_inputs = [(torch.randn(1, 4, 16),) for _ in range(4)]

        nlc_model, nlc_inputs = to_channels_last_io(model, raw_inputs)

        (x_nlc,) = nlc_inputs[0]
        self.assertEqual(tuple(x_nlc.shape), (1, 16, 4))
        self.assertTrue(x_nlc.is_contiguous())

        program = _channels_last_edge_program(nlc_model, nlc_inputs)
        targets = [
            node.target for node in program.graph.nodes if node.op == "call_function"
        ]
        self.assertIn(_fused_quant.convolution_channels_last.default, targets)
        self.assertNotIn(_aten.permute_copy.default, targets)
        (out_node,) = program.graph.output_node().args[0]
        self.assertEqual(tuple(out_node.meta["val"].shape), (1, 16, 6))

    def test_conv3d_5d_cancels_input_and_output_permutes(self) -> None:
        torch.manual_seed(0)
        model = _Conv3dBlock().eval()
        raw_inputs = [(torch.randn(1, 2, 4, 4, 4),) for _ in range(4)]

        ndhwc_model, ndhwc_inputs = to_channels_last_io(model, raw_inputs)

        (x_ndhwc,) = ndhwc_inputs[0]
        self.assertEqual(tuple(x_ndhwc.shape), (1, 4, 4, 4, 2))
        self.assertTrue(x_ndhwc.is_contiguous())

        program = _channels_last_edge_program(ndhwc_model, ndhwc_inputs)
        targets = [
            node.target for node in program.graph.nodes if node.op == "call_function"
        ]
        self.assertIn(_fused_quant.convolution_channels_last.default, targets)
        self.assertNotIn(_aten.permute_copy.default, targets)
        (out_node,) = program.graph.output_node().args[0]
        self.assertEqual(tuple(out_node.meta["val"].shape), (1, 4, 4, 4, 4))

    def test_2d_output_left_untouched_and_anchored_fqn_preserved(self) -> None:
        torch.manual_seed(0)
        model = _ConvClassifier().eval()
        raw_inputs = [(torch.randn(1, 3, 8, 8),) for _ in range(4)]

        nhwc_model, nhwc_inputs = to_channels_last_io(model, raw_inputs)
        self.assertEqual(
            list(nhwc_model.state_dict().keys()), list(model.state_dict().keys())
        )

        # Anchored regex ^head$ must still match without any wrapper FQN prefix.
        scheme = QuantizationScheme(presets.A8W8).set_module_name("^head$", presets.FP)
        program = _channels_last_edge_program(nhwc_model, nhwc_inputs, scheme)
        targets = {
            node.target for node in program.graph.nodes if node.op == "call_function"
        }
        self.assertIn(_fused_quant.convolution_channels_last.default, targets)
        self.assertNotIn(_fused_quant.linear.default, targets)
        self.assertIn(_aten.addmm.default, targets)
        (out_node,) = program.graph.output_node().args[0]
        self.assertEqual(tuple(out_node.meta["val"].shape), (1, 4))

    def test_multi_io_and_outputs_false(self) -> None:
        torch.manual_seed(0)
        model = _MultiIOModel().eval()
        sample = (torch.randn(1, 3, 6, 6), torch.randn(4))

        nhwc_model, nhwc_sample = to_channels_last_io(model, sample)
        self.assertEqual(tuple(nhwc_sample[0].shape), (1, 6, 6, 3))
        self.assertEqual(tuple(nhwc_sample[1].shape), (4,))
        with torch.no_grad():
            y_nhwc, pooled = nhwc_model(*nhwc_sample)
            y_nchw, expected_pooled = model(*sample)
        self.assertEqual(tuple(y_nhwc.shape), (1, 6, 6, 4))
        self.assertEqual(tuple(pooled.shape), (1, 4))
        torch.testing.assert_close(y_nhwc, y_nchw.permute(0, 2, 3, 1))
        torch.testing.assert_close(pooled, expected_pooled)

        in_only_model, _ = to_channels_last_io(model, sample, outputs=False)
        with torch.no_grad():
            y_out, _ = in_only_model(*nhwc_sample)
        self.assertEqual(tuple(y_out.shape), (1, 4, 6, 6))

    def test_permute_io_and_runtime_pte(self) -> None:
        torch.manual_seed(0)
        model = _Conv2dResidual().eval()
        raw_inputs = [(torch.randn(1, 4, 8, 8),) for _ in range(4)]

        nhwc_model, nhwc_inputs = permute_io(
            model,
            raw_inputs,
            input_perms={0: (0, 2, 3, 1)},
            output_perms={0: (0, 2, 3, 1)},
        )
        session = export(
            model=nhwc_model,
            example_inputs=nhwc_inputs,
            export_recipe=get_fused_quant_portable_recipe(
                QuantizationScheme(presets.A8W8)
            ),
        )
        test_raw = (torch.randn(1, 4, 8, 8),)
        test_nhwc = to_channels_last_inputs(test_raw)
        (actual,) = session.run_method("forward", test_nhwc)
        with torch.no_grad():
            expected = nhwc_model(*test_nhwc)
        self.assertEqual(tuple(actual.shape), (1, 8, 8, 4))
        torch.testing.assert_close(actual, expected, atol=0.1, rtol=0.1)

    def test_validation_errors(self) -> None:
        model = _ConvClassifier().eval()
        sample = (torch.randn(1, 3, 8, 8),)
        with self.assertRaises(IndexError):
            to_channels_last_io(model, sample, inputs=(1,))
        bad_out_model, bad_out_sample = to_channels_last_io(model, sample, outputs=(0,))
        with self.assertRaises(ValueError):
            bad_out_model(*bad_out_sample)
