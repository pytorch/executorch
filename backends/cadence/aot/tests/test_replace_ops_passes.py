# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import copy
import operator
import unittest
from typing import cast, List, Optional, Sequence, Tuple, Union

import executorch.backends.cadence.aot.ref_implementations  # noqa

import torch
from executorch.backends.cadence.aot.pass_utils import count_node, op_counts_match

from executorch.backends.cadence.aot.quantizer.utils import quantize_tensor_multiplier
from executorch.backends.cadence.aot.replace_ops import (
    MakeSliceAndCatDimOutermostPass,
    ReplaceAdaptiveAvgPoolWithAtenAvgPoolPass,
    ReplaceAddMMWithLinearPass,
    ReplaceAtenAvgPoolWithCadenceAvgPoolPass,
    ReplaceAtenConvolutionWithCadenceConvolutionPass,
    ReplaceAtenLinalgSvdWithCadenceLinalgSvdPass,
    ReplaceConstantPadNdWithSlicePass,
    ReplaceConvolutionOptionalArgsWithConcreteArgsPass,
    ReplaceConvWithChannelLastConvPass,
    ReplaceConvWithIm2RowAndLinear,
    ReplaceEmptyTensorsWithFullPass,
    ReplaceFullLikeWithFullPass,
    ReplaceFunctionallyEquivalentOpTargets,
    ReplaceIm2RowWithViewPass,
    ReplaceLinearWithFullyConnectedOpPass,
    ReplaceLogicalNotBooleanWhereWithWherePass,
    ReplaceMatmulWithTransposedMatmulPass,
    ReplaceMaxPool2dWithChannelLastMaxPool2dPass,
    ReplaceMMWithAddMMPass,
    ReplaceMulTensorWithMulAndFullOpsPass,
    ReplaceNopTransposeOrPermuteWithViewPass,
    ReplacePadWithCatPass,
    ReplacePermuteWithTransposePass,
    ReplacePowWithMulPass,
    ReplaceRepeatWithCatPass,
    ReplaceScalarTensorWithFullPass,
    ReplaceScalarWithTensorArgPass,
    ReplaceSelectWithViewOpPass,
    ReplaceSplitWithSlicePass,
    ReplaceSqueezeAndUnsqueezeWithViewPass,
    ReplaceTorchQuantizedEmbeddingWithCadenceQuantizedEmbedding,
    ReplaceTransposedConvWithLinearPass,
    ReplaceTrivialConvWithLinear,
    ReplaceWhereWithFullArgsWithWhereScalar,
)
from executorch.backends.cadence.aot.typing_stubs import expand
from executorch.backends.test.graph_builder import GraphBuilder, single_op_builder
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, ProxyValue
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.passes.infra.pass_base import PassResult
from torch.utils import _pytree as pytree


def validate(
    original: torch.fx.GraphModule,
    modified: torch.fx.GraphModule,
    inputs: tuple[torch.Tensor, ...] | list[torch.Tensor],
    pass_name: str,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """Validate that two graph modules produce numerically equivalent outputs.

    Args:
        original: The original graph module before the pass
        modified: The modified graph module after the pass
        inputs: Input tensors to run through both graphs
        pass_name: Name of the pass being validated (for error messages)
        rtol: Relative tolerance for allclose comparison
        atol: Absolute tolerance for allclose comparison
    """
    original.eval()
    modified.eval()
    with torch.no_grad():
        orig_out = original(*inputs)
        mod_out = modified(*inputs)

    flat_orig_out, _ = pytree.tree_flatten(orig_out)
    flat_mod_out, _ = pytree.tree_flatten(mod_out)

    # Check that outputs match within tolerance
    for i, (orig_tensor, mod_tensor) in enumerate(zip(flat_orig_out, flat_mod_out)):
        if not torch.allclose(orig_tensor, mod_tensor, rtol=rtol, atol=atol):
            max_diff = torch.max(torch.abs(orig_tensor - mod_tensor)).item()
            raise AssertionError(
                f"Pass validation failed for pass {pass_name}. "
                f"Output tensor {i} differs by max {max_diff:.6e}. "
                f"Expected rtol={rtol}, atol={atol}. "
                f"Original output: {orig_tensor}, Modified output: {mod_tensor}"
            )


class TestReplaceOpsPasses(unittest.TestCase):
    def assertTargetCountEqual(
        self,
        graph_module: torch.fx.GraphModule,
        target: torch.fx.node.Target,
        expected_count: int,
    ) -> None:
        """Helper function to check the number of nodes with a given target."""
        actual_count = count_node(graph_module, target)
        self.assertEqual(
            actual_count,
            expected_count,
            f"{target} count mismatch for graph {graph_module}",
        )

    def assertTargetCountsEqual(
        self,
        graph_module: torch.fx.GraphModule,
        targets_and_counts: List[Tuple[torch.fx.node.Target, int]],
    ) -> None:
        """Helper function to check the number of nodes of all types for a given target."""
        for target, expected_count in targets_and_counts:
            self.assertTargetCountEqual(graph_module, target, expected_count)

    @torch.no_grad()
    def test_replace_full_like_preserves_output_dtype(self) -> None:
        builder = GraphBuilder()
        x_tensor = torch.randn(2, 3, dtype=torch.float32)
        x = builder.placeholder("x", x_tensor)
        full_like = builder.call_operator(
            op=exir_ops.edge.aten.full_like.default,
            args=(x, 0),
        )
        builder.output([full_like])
        original_gm = builder.get_graph_module()

        gm_before = copy.deepcopy(original_gm)
        result = cast(PassResult, ReplaceFullLikeWithFullPass()(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertTargetCountsEqual(
            graph_after_passes,
            [
                (exir_ops.edge.aten.full_like.default, 0),
                (exir_ops.edge.aten.full.default, 1),
            ],
        )
        full_node = next(
            node
            for node in graph_after_passes.graph.nodes
            if node.target == exir_ops.edge.aten.full.default
        )
        self.assertEqual(full_node.kwargs["dtype"], torch.float32)
        validate(
            gm_before,
            graph_after_passes,
            (x_tensor,),
            "ReplaceFullLikeWithFullPass",
        )

    @expand(
        [
            (
                "regular",
                (64, 33),  # x_shape
                (33, 128),  # y_shape
            ),
            (
                "batched",
                (2, 48, 48),  # x_shape
                (2, 48, 48),  # y_shape
            ),
        ],
    )
    @torch.no_grad()
    def test_replace_matmul_with_transposed_matmul(
        self,
        _: str,
        x_shape: Tuple[int],
        y_shape: Tuple[int],
    ) -> None:
        builder = GraphBuilder()
        x_ = torch.randint(0, 100, x_shape, dtype=torch.int8)
        x = builder.placeholder("x", x_)
        y_ = torch.randint(0, 100, y_shape, dtype=torch.int8)
        y = builder.placeholder("y", y_)
        matmul = builder.call_operator(
            op=exir_ops.edge.cadence.quantized_matmul.default,
            args=(
                x,
                0,  # X_zero_point
                y,
                0,  # Y_zero_point,
                None,  # bias
                1,  # out_multiplier
                0,  # out_shift
                0,  # out_zero_point
                False,  # transposed=False
            ),
        )
        builder.output([matmul])
        original_gm = builder.get_graph_module()

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceMatmulWithTransposedMatmulPass()
        result = p.call(original_gm)
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.transpose_copy.int),
            1,
        )
        self.assertEqual(
            count_node(
                graph_after_passes, exir_ops.edge.cadence.quantized_matmul.default
            ),
            1,
        )
        validate(
            gm_before,
            graph_after_passes,
            (x_, y_),
            "ReplaceMatmulWithTransposedMatmulPass",
        )

    @expand(
        [
            ("2d", (3, 5), [0, 0]),  # shape  # padding
            ("3d", (20, 1, 80), [0, 0, 0]),  # shape  # padding
        ],
    )
    @torch.no_grad()
    def test_replace_constant_pad_nd_with_slice(
        self, _, shape: Tuple[int], padding: Tuple[int]
    ) -> None:
        builder = GraphBuilder()
        x_input = torch.randn(*shape, dtype=torch.float32)
        x = builder.placeholder("x", x_input)
        matmul = builder.call_operator(
            op=exir_ops.edge.aten.constant_pad_nd.default,
            args=(x, [0, 0, 0, 0]),
        )
        builder.output([matmul])
        original_gm = builder.get_graph_module()

        # Deepcopy before the pass
        gm_before = copy.deepcopy(original_gm)
        p = ReplaceConstantPadNdWithSlicePass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x_input]
        validate(
            gm_before, graph_after_passes, inputs, "ReplaceConstantPadNdWithSlicePass"
        )

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.slice.Tensor),
            1,
        )

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.constant_pad_nd.default),
            0,
        )

    @expand(
        [
            ["3d", (7, 5, 6), 1.23],
            ["2d", (7, 5), 2],
            ["1d", (10,), 42949],
        ]
    )
    @torch.no_grad()
    def test_add_replace_scalar_with_tensor_arg(
        self, _, shape: Tuple[int], other: float
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.add.Scalar,
            args=(x, other),
        )
        p = ReplaceScalarWithTensorArgPass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.add.Tensor),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.add.Scalar),
            0,
        )

    @expand(
        [
            ["3d", (7, 5, 6), 1.23],
            ["2d", (7, 5), 2],
            ["1d", (10,), 42949],
        ]
    )
    @torch.no_grad()
    def test_sub_replace_scalar_with_tensor_arg(
        self, _, shape: Tuple[int], other: float
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.sub.Scalar,
            args=(x, other),
        )
        p = ReplaceScalarWithTensorArgPass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.sub.Tensor),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.sub.Scalar),
            0,
        )

    @expand(
        [
            ["add", exir_ops.edge.aten.add.Scalar, exir_ops.edge.aten.add.Tensor],
            ["sub", exir_ops.edge.aten.sub.Scalar, exir_ops.edge.aten.sub.Tensor],
        ]
    )
    @torch.no_grad()
    def test_replace_scalar_with_tensor_arg_positional_alpha(
        self,
        _,
        scalar_op: torch._ops.OpOverload,
        tensor_op: torch._ops.OpOverload,
    ) -> None:
        x = torch.randn(7, 5)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=scalar_op,
            args=(x, 1.5, 2),
        )
        gm_before = copy.deepcopy(original_gm)
        p = ReplaceScalarWithTensorArgPass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module

        validate(gm_before, graph_after_passes, [x], "ReplaceScalarWithTensorArgPass")
        self.assertEqual(count_node(graph_after_passes, tensor_op), 1)
        self.assertEqual(count_node(graph_after_passes, scalar_op), 0)

    @expand(
        [
            ["3d", (7, 5, 6), 1.23],
            ["2d", (7, 5), 2],
            ["1d", (10,), 42949],
        ]
    )
    @torch.no_grad()
    def test_mul_replace_scalar_with_tensor_arg(
        self, _, shape: Tuple[int], other: float
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.mul.Scalar,
            args=(x, other),
        )
        p = ReplaceScalarWithTensorArgPass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.mul.Tensor),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.mul.Scalar),
            0,
        )

    @expand(
        [
            ["3d", (7, 5, 6), 1.23],
            ["2d", (7, 5), 2],
            ["1d", (10,), 42949],
        ]
    )
    @torch.no_grad()
    def test_div_replace_scalar_with_tensor_arg(
        self,
        _,
        shape: Tuple[int],
        other: float,
    ) -> None:
        x = torch.randn(*shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.div.Scalar,
            args=(x, other),
        )
        p = ReplaceScalarWithTensorArgPass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.div.Tensor),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.div.Scalar),
            0,
        )

    @expand(
        [
            ["4d", (2, 3, 5, 6)],
            ["3d", (7, 6, 5)],
            ["2d", (4, 4)],
            ["1d", (316)],
        ]
    )
    @torch.no_grad()
    def test_replace_functionally_equivalent_op_targets_relu(
        self, _, shape: Tuple[int]
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.relu_.default,
            args=(x,),
        )
        p = ReplaceFunctionallyEquivalentOpTargets()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.relu.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.relu_.default),
            0,
        )

    @expand(
        [
            ("split_linear_tensor_split_size_2", (50,), 2, 0),
            ("split_linear_tensor_split_size_5", (50,), 5, 0),
            ("split_linear_tensor_split_size_7", (50,), 7, 0),
            ("split_leading_dim_split_size_2", (10, 2, 3), 2, 0),
            ("split_leading_dim_split_size_5", (10, 2, 3), 5, 0),
            ("split_leading_dim_split_size_7", (10, 2, 3), 7, 0),
            ("split_trailing_dim_split_size_2", (3, 3, 6), 2, 2),
            ("split_trailing_dim_split_size_4", (3, 3, 6), 4, 2),
            ("split_trailing_dim_split_size_6", (3, 3, 6), 6, 2),
            ("split_middle_dim_split_size_2", (3, 5, 14, 2, 3), 2, 2),
            ("split_middle_dim_split_size_5", (3, 5, 14, 2, 3), 5, 2),
            ("split_middle_dim_split_size_7", (3, 5, 14, 2, 3), 7, 2),
        ]
    )
    @torch.no_grad()
    def test_replace_functionally_equivalent_op_targets_unsafe_split(
        self, _, shape: Tuple[int], split_size: int, dim: int
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.unsafe_split.Tensor,
            args=(x, split_size, dim),
        )
        p = ReplaceFunctionallyEquivalentOpTargets()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.split_copy.Tensor),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.unsafe_split.Tensor), 0, x
        )

    def assertTensorMetadataIsSame(
        self, a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]
    ) -> None:
        for i, (_a, _b) in enumerate(zip(a, b)):
            # TODO: actually compare the tensors.
            self.assertTrue(
                _a.shape == _b.shape, f"Tensor {i}: {_a.shape} != {_b.shape}"
            )
            self.assertTrue(
                _a.dtype == _b.dtype, f"Tensor {i}: {_a.dtype} != {_b.dtype}"
            )

    @expand(
        [
            [(1, 8, 18), 8, 16, 3],
            [(1, 8, 18), 8, 16, 5, 2],
            # depthwise + bias
            [(1, 8, 18), 8, 16, 5, 2, 0, 1, True],
            # no bias
            [(1, 8, 18), 8, 16, 3, 2, 4, 3, False, False],
            # bias + transposed
            [(1, 8, 18), 8, 16, 5, 2, 0, 1, False, True],
            # Stride of 2 needed.
            [(1, 8, 3), 8, 8, 48, 2, 23],
        ]
    )
    @torch.no_grad()
    def test_replace_aten_conv_with_cadence_conv(
        self,
        shape: Tuple[int, ...],
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        depthwise: bool = False,
        bias_enabled: bool = True,
        output_padding: Optional[int] = None,
    ) -> None:
        groups = in_channels if depthwise else 1
        builder = GraphBuilder()
        x_tensor = torch.randn(*shape, dtype=torch.float32)
        x = builder.placeholder("x", x_tensor)
        # For regular conv: weight shape is [out_channels, in_channels // groups, kernel]
        weights_shape = [out_channels, in_channels // groups, kernel]
        weights_tensor = torch.randn(weights_shape, dtype=torch.float32)
        weights = builder.placeholder("weights", weights_tensor)
        bias: Optional[ProxyValue] = None
        bias_tensor: Optional[torch.Tensor] = None
        if bias_enabled:
            bias_tensor = torch.randn([out_channels], dtype=torch.float32)
            bias = builder.placeholder("bias", bias_tensor)
        convolution = builder.call_operator(
            op=exir_ops.edge.aten.convolution.default,
            args=(
                x,
                weights,
                bias,
                [stride],
                [padding],
                [dilation],
                False,
                [output_padding] if output_padding else [0],
                groups,
            ),
        )
        if not bias_enabled:
            convolution.node.meta["debug_handle"] = 1234
        builder.output([convolution])
        original_gm = builder.get_graph_module()

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceAtenConvolutionWithCadenceConvolutionPass()
        replacement_pass_result = cast(PassResult, p(original_gm))
        self.assertIsNotNone(replacement_pass_result)
        self.assertTrue(replacement_pass_result.modified)
        graph_after_passes = replacement_pass_result.graph_module

        # Validate numerical accuracy
        inputs = (x_tensor, weights_tensor)
        if bias is not None:
            inputs += (cast(torch.Tensor, bias_tensor),)
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceAtenConvolutionWithCadenceConvolutionPass",
        )

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.convolution.default),
            0,
        )
        # This is a 1D convolution (using [stride], [padding], [dilation])
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.conv1d.default),
            1,
        )
        for node in graph_after_passes.graph.nodes:
            if node.target == exir_ops.edge.cadence.conv1d.default:
                self.assertIsNotNone(node.args[2])
                if not bias_enabled:
                    bias_node = node.args[2]
                    self.assertIsInstance(bias_node, torch.fx.Node)
                    self.assertEqual(
                        exir_ops.edge.aten.full.default,
                        cast(torch.fx.Node, bias_node).target,
                    )
                    self.assertEqual(
                        1234, cast(torch.fx.Node, bias_node).meta["debug_handle"]
                    )
                    self.assertEqual(
                        (out_channels,),
                        tuple(cast(torch.fx.Node, bias_node).meta["val"].shape),
                    )
        self.assertEqual(
            count_node(
                graph_after_passes, exir_ops.edge.cadence.transposed_convolution.default
            ),
            0,
        )

    @expand([[2], [3]])
    @torch.no_grad()
    def test_replace_aten_multidimensional_conv_materializes_zero_bias(
        self,
        spatial_dims: int,
    ) -> None:
        in_channels = 4
        out_channels = 6
        builder = GraphBuilder()
        x_tensor = torch.randn(
            1,
            in_channels,
            *([8] * spatial_dims),
            dtype=torch.float32,
        )
        weights_tensor = torch.randn(
            out_channels,
            in_channels,
            *([3] * spatial_dims),
            dtype=torch.float32,
        )
        x = builder.placeholder("x", x_tensor)
        weights = builder.placeholder("weights", weights_tensor)
        convolution = builder.call_operator(
            op=exir_ops.edge.aten.convolution.default,
            args=(
                x,
                weights,
                None,
                [1] * spatial_dims,
                [0] * spatial_dims,
                [1] * spatial_dims,
                False,
                [0] * spatial_dims,
                1,
            ),
        )
        convolution.node.meta["debug_handle"] = 1234
        convolution.node.meta["stack_trace"] = "convolution-only provenance"
        builder.output([convolution])
        original_gm = builder.get_graph_module()
        gm_before = copy.deepcopy(original_gm)

        result = cast(
            PassResult,
            ReplaceAtenConvolutionWithCadenceConvolutionPass()(original_gm),
        )
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module
        validate(
            gm_before,
            graph_after_passes,
            (x_tensor, weights_tensor),
            "ReplaceAtenConvolutionWithCadenceConvolutionPass",
        )

        target = (
            exir_ops.edge.cadence.conv2d.default
            if spatial_dims == 2
            else exir_ops.edge.cadence.conv3d.default
        )
        replacement = next(
            node for node in graph_after_passes.graph.nodes if node.target == target
        )
        bias_node = replacement.args[2]
        self.assertIsInstance(bias_node, torch.fx.Node)
        assert isinstance(bias_node, torch.fx.Node)
        self.assertEqual(exir_ops.edge.aten.full.default, bias_node.target)
        self.assertEqual((out_channels,), tuple(bias_node.meta["val"].shape))
        self.assertEqual(1234, bias_node.meta["debug_handle"])
        self.assertNotIn("stack_trace", bias_node.meta)

    @torch.no_grad()
    def test_materialized_zero_bias_metadata_matches_runtime_value(self) -> None:
        for weight_dtype, bias_dtype in (
            (torch.float32, torch.float32),
            (torch.float64, torch.float64),
        ):
            with self.subTest(weight_dtype=weight_dtype):
                graph = torch.fx.Graph()
                input_node = graph.placeholder("x")
                weight = graph.placeholder("weight")
                weight.meta["val"] = torch.ones(6, 2, 3, dtype=weight_dtype)
                source = graph.call_function(
                    exir_ops.edge.aten.relu.default,
                    args=(input_node,),
                )
                source.meta["val"] = torch.ones(2, 6, 4, dtype=torch.float32)
                source.meta["debug_handle"] = 1234

                zero_bias = ReplaceAtenConvolutionWithCadenceConvolutionPass().materialize_zero_bias(
                    source,
                    weight,
                )

                self.assertEqual(exir_ops.edge.aten.full.default, zero_bias.target)
                self.assertEqual(([6], 0.0), zero_bias.args)
                self.assertEqual({"dtype": bias_dtype}, zero_bias.kwargs)
                torch.testing.assert_close(
                    zero_bias.meta["val"],
                    weight.meta["val"].new_zeros(6, dtype=bias_dtype),
                )
                self.assertEqual(bias_dtype, zero_bias.meta["val"].dtype)
                self.assertEqual(
                    weight.meta["val"].device,
                    zero_bias.meta["val"].device,
                )
                self.assertEqual(1234, zero_bias.meta["debug_handle"])
                self.assertLess(
                    list(graph.nodes).index(zero_bias),
                    list(graph.nodes).index(source),
                )

    @torch.no_grad()
    def test_rejected_convolution_does_not_materialize_zero_bias(self) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 4, 8))
        weights = builder.placeholder("weights", torch.randn(6, 4, 3))
        convolution = builder.call_operator(
            op=exir_ops.edge.aten.convolution.default,
            args=(x, weights, None, [1], [0], [1], False, [1], 1),
        )
        builder.output([convolution])

        result = cast(
            PassResult,
            ReplaceAtenConvolutionWithCadenceConvolutionPass()(
                builder.get_graph_module()
            ),
        )

        self.assertFalse(result.modified)
        self.assertEqual(
            1,
            count_node(result.graph_module, exir_ops.edge.aten.convolution.default),
        )
        self.assertEqual(
            0,
            count_node(result.graph_module, exir_ops.edge.aten.full.default),
        )

    @expand(
        [
            [(1, 8, 16), 8, 16, 3],
            [(1, 8, 16), 8, 16, 5, 2],
            # depthwise + bias
            [(1, 8, 16), 8, 16, 5, 2, 0, 1, True, True],
            # no bias
            [(1, 8, 16), 8, 16, 3, 2, 4, 3, False, False],
            # depthwise + no bias
            [(1, 8, 16), 8, 16, 3, 1, 0, 1, True, False],
            # bias
            [(1, 8, 16), 8, 16, 5, 2, 0, 1, False, True],
        ]
    )
    @torch.no_grad()
    def test_replace_aten_transposed_conv_with_cadence_transposed_conv(
        self,
        shape: Tuple[int, ...],
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        depthwise: bool = False,
        bias_enabled: bool = True,
        output_padding: Optional[int] = None,
    ) -> None:
        groups = in_channels if depthwise else 1
        builder = GraphBuilder()
        x_tensor = torch.randn(*shape, dtype=torch.float32)
        x = builder.placeholder("x", x_tensor)
        # For transposed conv: weight shape is [in_channels, out_channels // groups, kernel]
        weights_shape = [in_channels, out_channels // groups, kernel]
        weights_tensor = torch.randn(weights_shape, dtype=torch.float32)
        weights = builder.placeholder(
            "weights",
            weights_tensor,
        )
        bias_tensor = (
            torch.randn([out_channels], dtype=torch.float32) if bias_enabled else None
        )
        bias = (
            builder.placeholder("bias", cast(torch.Tensor, bias_tensor))
            if bias_enabled
            else None
        )
        convolution = builder.call_operator(
            op=exir_ops.edge.aten.convolution.default,
            args=(
                x,
                weights,
                bias,
                [stride],
                [padding],
                [dilation],
                True,
                [output_padding] if output_padding else [0],
                groups,
            ),
        )
        builder.output([convolution])
        original_gm = builder.get_graph_module()
        gm_before = copy.deepcopy(original_gm)

        p = ReplaceAtenConvolutionWithCadenceConvolutionPass()
        replacement_pass_result = cast(PassResult, p(original_gm))
        self.assertIsNotNone(replacement_pass_result)
        self.assertTrue(replacement_pass_result.modified)
        graph_after_passes = replacement_pass_result.graph_module

        inputs = (x_tensor, weights_tensor)
        if bias_tensor is not None:
            inputs += (bias_tensor,)

        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceAtenConvolutionWithCadenceConvolutionPass",
        )

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.convolution.default),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes, exir_ops.edge.cadence.transposed_convolution.default
            ),
            1,
        )
        for node in graph_after_passes.graph.nodes:
            if node.target == exir_ops.edge.cadence.transposed_convolution.default:
                self.assertIsNotNone(node.args[2])
                if not bias_enabled:
                    bias_node = node.args[2]
                    self.assertIsInstance(bias_node, torch.fx.Node)
                    self.assertEqual(
                        exir_ops.edge.aten.full.default,
                        cast(torch.fx.Node, bias_node).target,
                    )

    @expand(
        [
            [(1, 8, 33), 8, 16, 3],
            [(1, 8, 33), 8, 16, 5, 2],
            [(1, 8, 33), 8, 16, 3, 2, 4, 3, False, False, False],
            # # channel last
            [(1, 33, 8), 8, 16, 3, 1, 0, 1, False, False, True],
            [(1, 33, 8), 8, 16, 5, 2, 0, 1, False, True, True],
        ]
    )
    @torch.no_grad()
    def test_replace_transposed_conv_with_linear(
        self,
        shape: Tuple[int, ...],
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        depthwise: bool = False,
        bias_enabled: bool = True,
        channel_last: bool = False,
    ) -> None:
        output_padding = [0]
        groups = in_channels if depthwise else 1
        builder = GraphBuilder()
        x_tensor = torch.randn(*shape, dtype=torch.float32)
        x = builder.placeholder("x", x_tensor)
        # For transposed conv: weight shape is [in_channels, out_channels // groups, kernel]
        weights_tensor = torch.randn(
            [in_channels, out_channels // groups, kernel], dtype=torch.float32
        )
        weights = builder.placeholder("weights", weights_tensor)

        transposed_weights = builder.call_operator(
            op=exir_ops.edge.aten.transpose_copy.int, args=(weights, 0, 1)
        )
        flipped_weights = builder.call_operator(
            exir_ops.edge.aten.flip.default,
            args=(transposed_weights, [-1]),
        )
        bias_tensor = (
            torch.randn([out_channels], dtype=torch.float32) if bias_enabled else None
        )
        bias = (
            builder.placeholder("bias", cast(torch.Tensor, bias_tensor))
            if bias_enabled
            else None
        )
        if channel_last:
            x = builder.call_operator(
                op=exir_ops.edge.aten.permute_copy.default,
                args=(x, [0, 2, 1]),
            )
        convolution = builder.call_operator(
            op=exir_ops.edge.cadence.transposed_convolution.default,
            args=(
                x,
                flipped_weights,
                bias,
                [stride],
                [padding],
                [dilation],
                output_padding,
                groups,
                False,
            ),
        )
        if channel_last:
            convolution = builder.call_operator(
                op=exir_ops.edge.aten.permute_copy.default,
                args=(convolution, [0, 2, 1]),
            )
        builder.output([convolution])
        original_gm = builder.get_graph_module()

        gm_before = copy.deepcopy(original_gm)

        # Run ReplaceTransposedConvWithLinearPass
        result = ReplaceTransposedConvWithLinearPass().call(original_gm)
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = (x_tensor, weights_tensor)
        if bias_tensor is not None:
            inputs += (bias_tensor,)
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceTransposedConvWithLinearPass",
        )

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.linear.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.convolution.default),
            0,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.conv1d.default)
            + count_node(graph_after_passes, exir_ops.edge.cadence.conv2d.default),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes, exir_ops.edge.cadence.transposed_convolution.default
            ),
            0,
        )

    @expand(
        [
            [(1, 8, 33), 8, 16, 3, 2, 4, 3, False, False],
            # # depthwise
            [(1, 8, 33), 8, 16, 3, 1, 0, 1, True, False],
            [(1, 8, 33), 8, 16, 3, 2, 4, 3, True, False],
        ]
    )
    @torch.no_grad()
    def test_replace_convolution_optional_args_with_concrete_args(
        self,
        shape: Tuple[int],
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        depthwise: bool = False,
        bias_enabled: bool = True,
    ) -> None:
        groups = in_channels if depthwise else 1
        builder = GraphBuilder()
        x_input = torch.randn(*shape, dtype=torch.float32)
        weights_input = torch.randn(
            [out_channels, in_channels // groups, kernel], dtype=torch.float32
        )
        x = builder.placeholder("x", x_input)
        weights = builder.placeholder("weights", weights_input)
        bias_input = None
        if bias_enabled:
            bias_input = torch.randn([out_channels], dtype=torch.float32)
            bias = builder.placeholder("bias", bias_input)
        else:
            bias = None

        convolution = builder.call_operator(
            op=exir_ops.edge.cadence.conv1d.default,
            args=(
                x,
                weights,
                bias,
                [stride],
                [padding],
                [dilation],
                groups,
            ),
        )
        builder.output([convolution])
        original_gm = builder.get_graph_module()

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceConvolutionOptionalArgsWithConcreteArgsPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        inputs = [x_input, weights_input] + (
            [bias_input] if bias_input is not None else []
        )
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceConvolutionOptionalArgsWithConcreteArgsPass",
        )

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.full.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.conv1d.default),
            1,
        )

    @expand(
        [
            [(1, 2, 3), [1, 1]],
            [
                (20, 1, 80),
                [1, 4],
            ],
        ]
    )
    @torch.no_grad()
    def test_replace_pad_with_cat(self, shape: Tuple[int], padding: Tuple[int]) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.constant_pad_nd.default,
            args=(x, padding),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplacePadWithCatPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x]
        validate(gm_before, graph_after_passes, inputs, "ReplacePadWithCatPass")

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.cat.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.constant_pad_nd.default),
            0,
        )

    @torch.no_grad()
    def test_replace_pad_with_cat_preserves_dtype(self) -> None:
        # The padding constant tensors must match the input dtype, otherwise the
        # resulting cat mixes dtypes and fails edge dialect dtype verification
        # (e.g. for quantized int8 graphs).
        x = torch.randint(-128, 127, (1, 2, 3), dtype=torch.int8)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.constant_pad_nd.default,
            args=(x, [1, 1]),
        )

        p = ReplacePadWithCatPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        full_nodes = graph_after_passes.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.full.default
        )
        self.assertEqual(len(full_nodes), 2)
        for full_node in full_nodes:
            self.assertEqual(full_node.kwargs["dtype"], torch.int8)

    @torch.no_grad()
    def test_replace_repeat_with_cat(self) -> None:
        x = torch.randn([3, 5])
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.repeat.default,
            args=(x, [1, 2]),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceRepeatWithCatPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        inputs = [x]
        validate(gm_before, graph_after_passes, inputs, "ReplaceRepeatWithCatPass")

        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.cat.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.repeat.default),
            0,
        )

    @expand(
        [
            # x, mask
            [(1,)],
            [(3, 4)],
            [(7, 8, 3)],
            [(3, 3, 2, 4)],
            [(36, 1, 2, 80), (1,)],
            # tests where mask will be broadcasted
            [(36, 1, 2, 80), (1, 1, 2, 1)],
            [(36, 2, 8, 4), (36, 1, 1, 4)],
            [(36, 2, 8, 4), (2, 1, 4)],
        ]
    )
    @torch.no_grad()
    def test_replace_masked_scalar_tensor_with_full(
        self,
        shape: Tuple[int],
        mask_shape: Optional[Tuple[int, ...]] = None,
    ) -> None:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(*shape, dtype=torch.float32))
        mask = builder.placeholder(
            "mask",
            torch.randint(0, 2, mask_shape if mask_shape else shape, dtype=torch.bool),
        )
        scalar_tensor = builder.call_operator(
            op=exir_ops.edge.aten.scalar_tensor.default,
            args=(0.123,),
            kwargs={
                "dtype": torch.float32,
                "layout": torch.strided,
                "device": torch.device("cpu"),
            },
        )
        aten_where_self = builder.call_operator(
            op=exir_ops.edge.aten.where.self,
            args=(mask, scalar_tensor, x),
        )
        builder.output([aten_where_self])
        original_gm = builder.get_graph_module()
        p = ReplaceScalarTensorWithFullPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.full.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.where.self),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.scalar_tensor.default),
            0,
        )

    @torch.no_grad()
    def test_replace_scalar_tensor_with_full(
        self,
    ) -> None:
        original_gm = single_op_builder(
            placeholders=(),
            op=exir_ops.edge.aten.scalar_tensor.default,
            args=(0.123,),
        )
        p = ReplaceScalarTensorWithFullPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.full.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.scalar_tensor.default),
            0,
        )

    def test_linear_on_a_1d_input_becomes_fully_connected(self) -> None:
        """A 1-D input is one row, so the pass replaces it and the meta accepts it."""
        out_features, in_features = 4, 6
        src = torch.randint(-8, 8, (in_features,), dtype=torch.int8)
        weight = torch.randint(-8, 8, (out_features, in_features), dtype=torch.int8)
        bias = torch.randint(-16, 16, (out_features,), dtype=torch.int32)
        gm = single_op_builder(
            placeholders=(src, weight, bias),
            op=exir_ops.edge.cadence.quantized_linear.per_tensor,
            args=(src, weight, bias, 0, 0, 1 << 30, 0, 0, None),
        )

        gm_after = cast(
            PassResult, ReplaceLinearWithFullyConnectedOpPass()(gm)
        ).graph_module

        fc = exir_ops.edge.cadence.quantized_fully_connected.per_tensor
        self.assertEqual(count_node(gm_after, fc), 1)
        node = gm_after.graph.find_nodes(op="call_function", target=fc)[0]
        self.assertEqual(tuple(node.meta["val"].shape), (out_features,))

    @expand(
        [
            ("float", "fully_connected"),
            ("quantized", "quantized_fully_connected"),
            ("per_tensor", "quantized_fully_connected.per_tensor"),
            ("packed", "quantized_fully_connected_packed"),
            ("asym8s", "quantized_fully_connected_asym8sxasym8s_asym8s.per_tensor"),
            ("asym8u", "quantized_fully_connected_asym8uxasym8u_asym8u.per_tensor"),
        ]
    )
    def test_fully_connected_meta_accepts_exactly_one_row(
        self, _: str, op: str
    ) -> None:
        """Every fully_connected meta takes one row: a 1-D input, but not [2, in]."""
        name, _, overload = op.partition(".")
        target = getattr(getattr(torch.ops.cadence, name), overload or "default")
        if name == "fully_connected":
            dtype = torch.float32
        else:
            dtype = torch.uint8 if "asym8u" in name else torch.int8
        out_features, in_features = 4, 6
        w = torch.zeros(out_features, in_features, dtype=dtype)
        b = torch.zeros(out_features, dtype=torch.int32)
        qparams = torch.zeros(1, dtype=torch.int32)

        def args(src: torch.Tensor) -> tuple[object, ...]:
            if name == "fully_connected":
                return (src, w, None)
            if op == "quantized_fully_connected":
                return (src, w, b, 0, None, qparams, qparams, 0, None)
            if name == "quantized_fully_connected_packed":
                packed = torch.zeros(out_features, in_features // 2, dtype=torch.int8)
                return (
                    src,
                    packed,
                    b,
                    in_features,
                    4,
                    0,
                    None,
                    qparams,
                    qparams,
                    0,
                    None,
                )
            return (src, w, b, 0, 0, 1 << 30, 0, 0, None)

        with FakeTensorMode(allow_non_fake_inputs=True):
            out = target(*args(torch.zeros(in_features, dtype=dtype)))
            self.assertEqual(tuple(out.shape), (out_features,))
            for shape in ((2, in_features), (1, 2, in_features)):
                with self.subTest(shape=shape):
                    with self.assertRaisesRegex(
                        RuntimeError, "expected batch size of 1"
                    ):
                        target(*args(torch.zeros(shape, dtype=dtype)))

    @torch.no_grad()
    def test_replace_linear_with_fully_connected(self) -> None:
        shape, in_channels, out_channels = (1, 14), 14, 128
        builder = GraphBuilder()
        x_input = torch.randn(*shape, dtype=torch.float32)
        weights_input = torch.randn([out_channels, in_channels], dtype=torch.float32)
        x = builder.placeholder("x", x_input)
        weights = builder.placeholder("weights", weights_input)
        permute_copy = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(weights, [1, 0]),
        )
        mm = builder.call_operator(
            op=exir_ops.edge.aten.mm.default,
            args=(x, permute_copy),
        )
        builder.output([mm])
        original_gm = builder.get_graph_module()

        gm = cast(
            PassResult, ReplacePermuteWithTransposePass()(original_gm)
        ).graph_module
        gm = cast(PassResult, ReplaceMMWithAddMMPass()(gm)).graph_module

        gm_before_linear = copy.deepcopy(gm)
        pass_result = cast(PassResult, ReplaceAddMMWithLinearPass()(gm))
        self.assertTrue(pass_result.modified)
        gm = pass_result.graph_module

        inputs = [x_input, weights_input]
        validate(gm_before_linear, gm, inputs, "ReplaceAddMMWithLinearPass")
        gm_before_fc = copy.deepcopy(gm)
        graph_after_passes = cast(
            PassResult, ReplaceLinearWithFullyConnectedOpPass()(gm)
        ).graph_module

        validate(
            gm_before_fc,
            graph_after_passes,
            inputs,
            "ReplaceLinearWithFullyConnectedOpPass",
        )

        self.assertIsNotNone(graph_after_passes)
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.full.default),
            1,
        )
        self.assertEqual(
            count_node(
                graph_after_passes, exir_ops.edge.cadence.fully_connected.default
            ),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.linear),
            0,
        )

    @torch.no_grad()
    def test_replace_addmm_with_linear(self) -> None:
        alpha = 1.0
        beta = 1.0
        M, K, N = 14, 12, 10
        builder = GraphBuilder()
        x_input = torch.randn(N, dtype=torch.float32)
        y_input = torch.randn([M, K], dtype=torch.float32)
        z_input = torch.randn([N, K], dtype=torch.float32)
        x = builder.placeholder("x", x_input)
        y = builder.placeholder("y", y_input)
        z = builder.placeholder("z", z_input)
        permute_copy = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(z, [1, 0]),
        )
        addmm = builder.call_operator(
            op=exir_ops.edge.aten.addmm.default,
            args=(x, y, permute_copy),
            kwargs={"beta": beta, "alpha": alpha},
        )
        builder.output([addmm])
        original_gm = builder.get_graph_module()

        gm = cast(
            PassResult, ReplacePermuteWithTransposePass()(original_gm)
        ).graph_module

        gm_before_linear = copy.deepcopy(gm)
        pass_result = cast(PassResult, ReplaceAddMMWithLinearPass()(gm))
        self.assertTrue(pass_result.modified)
        graph_after_passes = pass_result.graph_module

        inputs = [x_input, y_input, z_input]
        validate(
            gm_before_linear, graph_after_passes, inputs, "ReplaceAddMMWithLinearPass"
        )

        self.assertIsNotNone(graph_after_passes)
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.linear.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.addmm.default),
            0,
        )

    @torch.no_grad()
    def test_no_replace_addmm_with_linear(self) -> None:
        alpha = 2.0
        beta = 3.0
        M, K, N = 14, 12, 10
        builder = GraphBuilder()
        x_input = torch.randn(N, dtype=torch.float32)
        y_input = torch.randn([M, K], dtype=torch.float32)
        z_input = torch.randn([N, K], dtype=torch.float32)
        x = builder.placeholder("x", x_input)
        y = builder.placeholder("y", y_input)
        z = builder.placeholder("z", z_input)
        permute_copy = builder.call_operator(
            op=exir_ops.edge.aten.permute_copy.default,
            args=(z, [1, 0]),
        )
        addmm = builder.call_operator(
            op=exir_ops.edge.aten.addmm.default,
            args=(x, y, permute_copy),
            kwargs={"beta": beta, "alpha": alpha},
        )
        builder.output([addmm])
        original_gm = builder.get_graph_module()

        gm = cast(
            PassResult, ReplacePermuteWithTransposePass()(original_gm)
        ).graph_module

        pass_result = cast(PassResult, ReplaceAddMMWithLinearPass()(gm))
        self.assertFalse(pass_result.modified)

    @torch.no_grad()
    def test_replace_mm_with_addmm(self) -> None:
        M, K, N = 14, 48, 24
        x = torch.randn([M, K])
        y = torch.randn([K, N])
        original_gm = single_op_builder(
            placeholders=(x, y),
            op=exir_ops.edge.aten.mm.default,
            args=(x, y),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceMMWithAddMMPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x, y]
        validate(gm_before, graph_after_passes, inputs, "ReplaceMMWithAddMMPass")

        self.assertIsNotNone(graph_after_passes)
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.addmm.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.mm.default),
            0,
        )

    @expand(
        [
            # shape
            [(5, 1, 6, 7)],
            [1],
            [(4, 3, 2)],
            # shape, dim to squeeze
            [(2, 1), 0],
            [(2, 7, 1, 3), 1],
            [(2, 1, 3), 2],
        ]
    )
    @torch.no_grad()
    def test_replace_squeeze_with_view(
        self, shape: Tuple[int], dim: Optional[int] = None
    ) -> None:
        x = torch.randn(shape)
        if dim:
            original_gm = single_op_builder(
                placeholders=(x,),
                op=exir_ops.edge.aten.squeeze_copy.dim,
                args=(x, dim),
            )
        else:
            original_gm = single_op_builder(
                placeholders=(x,),
                op=exir_ops.edge.aten.squeeze_copy.default,
                args=(x,),
            )
        p = ReplaceSqueezeAndUnsqueezeWithViewPass()
        result = cast(PassResult, p(original_gm))

        # Assert: Verify the pass modified the graph
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertIsNotNone(graph_after_passes)
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.view_copy.default),
            1,
        )
        if dim:
            self.assertEqual(
                count_node(graph_after_passes, exir_ops.edge.aten.squeeze_copy.dim),
                0,
            )
        else:
            self.assertEqual(
                count_node(graph_after_passes, exir_ops.edge.aten.squeeze_copy.default),
                0,
            )

    @expand(
        [
            # shape, dim to unsqueeze
            [(5, 6, 7), 0],
            [(5, 6, 7), -1],
            [(5, 6, 7), 3],
            [(5, 6, 7), 2],
        ]
    )
    @torch.no_grad()
    def test_replace_unsqueeze_with_view(self, shape: Tuple[int], dim: int) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.unsqueeze_copy.default,
            args=(x, dim),
        )
        p = ReplaceSqueezeAndUnsqueezeWithViewPass()
        result = cast(PassResult, p(original_gm))

        # Assert: Verify the pass modified the graph
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertIsNotNone(graph_after_passes)
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.view_copy.default),
            1,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.unsqueeze_copy.default),
            0,
        )

    @torch.no_grad()
    def test_replace_squeeze_and_unsqueeze_with_view_no_modification(self) -> None:
        """Negative test: pass doesn't modify graphs without squeeze/unsqueeze ops."""
        x = torch.randn(2, 3, 4)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.view_copy.default,
            args=(x, [2, 12]),
        )
        p = ReplaceSqueezeAndUnsqueezeWithViewPass()
        result = cast(PassResult, p(original_gm))

        # Assert: Verify the pass did NOT modify the graph
        self.assertFalse(result.modified)
        graph_after_passes = result.graph_module

        # Verify the original view_copy operation is still there
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.view_copy.default),
            1,
        )

    @torch.no_grad()
    def test_replace_conv1d_with_linear(self) -> None:
        x = torch.randn(1, 96, 7)
        weights = torch.randn(192, 96, 7)
        bias = torch.randn(192)
        original_gm = single_op_builder(
            placeholders=(x, weights, bias),
            op=exir_ops.edge.cadence.conv1d.default,
            args=(x, weights, bias, [1], [0], [1], 1),
        )

        gm_before = copy.deepcopy(original_gm)
        p2 = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p2(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Conv and linear compute the same dot product but accumulate fp32
        # terms in different order, so non-associativity of floating-point
        # addition produces diffs up to ~1.2e-05. Use rtol=2e-05.
        inputs = [x, weights, bias]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceTrivialConvWithLinear",
            rtol=2e-5,
            atol=5e-6,
        )

        # Assert that conv1d is trivially converted to linear
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.conv1d.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.im2row.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.linear.default)
            + count_node(
                graph_after_passes, exir_ops.edge.cadence.fully_connected.default
            ),
            1,
        )

    @torch.no_grad()
    def test_replace_conv2d_with_linear(self) -> None:
        x = torch.randn(1, 6, 7, 7)
        weights = torch.randn(12, 6, 7, 7)
        bias = torch.randn(12)
        original_gm = single_op_builder(
            placeholders=(x, weights, bias),
            op=exir_ops.edge.cadence.conv2d.default,
            args=(x, weights, bias, [1, 1], [0, 0], [1, 1], 1),
        )

        gm_before = copy.deepcopy(original_gm)
        p2 = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p2(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Conv and linear compute the same dot product but accumulate fp32
        # terms in different order, so non-associativity of floating-point
        # addition produces diffs up to ~1.2e-05. Use rtol=2e-05.
        inputs = [x, weights, bias]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceTrivialConvWithLinear",
            rtol=2e-5,
            atol=5e-6,
        )

        # Assert that conv2d is trivially converted to linear
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.conv2d.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.im2row.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.linear.default)
            + count_node(
                graph_after_passes, exir_ops.edge.cadence.fully_connected.default
            ),
            1,
        )

    @torch.no_grad()
    def test_replace_quantized_conv1d_ncl_with_linear(self) -> None:
        """Test that a trivial quantized conv1d NCL (in_length == kernel_length) is
        replaced with quantized_linear via view_copy."""
        in_channels = 3
        out_channels = 4
        kernel_size = 2
        x = torch.randint(-10, 10, (1, in_channels, kernel_size), dtype=torch.int8)
        w = torch.randint(
            -5, 5, (out_channels, in_channels, kernel_size), dtype=torch.int8
        )
        b = torch.zeros(out_channels, dtype=torch.int32)
        placeholders = (x, w, b)
        args = (
            x,
            w,
            b,
            [1],
            [0],
            [1],
            1,
            0,
            0,
            0.001,
            1.0,
            0,
            1,
            0,
        )
        original_gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor,
            args=args,
        )

        self.assertEqual(
            count_node(
                original_gm, exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor
            ),
            1,
        )

        p = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor,
            ),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_linear.per_tensor,
            ),
            1,
        )
        # 3 view_copy ops: weight reshape, input reshape, output reshape
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.view_copy.default,
            ),
            3,
        )

    @torch.no_grad()
    def test_replace_per_channel_quantized_conv1d_ncl_with_linear(self) -> None:
        """A trivial per-channel quantized conv1d collapses to quantized_linear.

        The per-channel op carries its qparams as tensors, so the pass cannot
        recompute out_multiplier/out_shift from bias_scale / out_scale the way it
        does for scalars. It has to forward the conv's existing qparam nodes, and
        those have to stay per-output-channel vectors.
        """
        in_channels = 3
        out_channels = 4
        kernel_size = 2
        x = torch.randint(-10, 10, (1, in_channels, kernel_size), dtype=torch.int8)
        w = torch.randint(
            -5, 5, (out_channels, in_channels, kernel_size), dtype=torch.int8
        )
        b = torch.zeros(out_channels, dtype=torch.int32)
        weight_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        bias_scale = torch.full((out_channels,), 0.001, dtype=torch.float32)
        # Deliberately distinct per channel so a collapse to a scalar is visible.
        out_multiplier = torch.tensor(
            [1073741824, 1181116006, 1288490188, 1395864371], dtype=torch.int32
        )
        out_shift = torch.tensor([0, -1, -2, -3], dtype=torch.int32)
        placeholders = (
            x,
            w,
            b,
            weight_zero_point,
            bias_scale,
            out_multiplier,
            out_shift,
        )
        args = (
            x,
            w,
            b,
            [1],
            [0],
            [1],
            1,
            0,
            weight_zero_point,
            bias_scale,
            1.0,
            0,
            out_multiplier,
            out_shift,
        )
        original_gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv1d_ncl.default,
            args=args,
        )

        conv_nodes = original_gm.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_conv1d_ncl.default,
        )
        self.assertEqual(len(conv_nodes), 1)
        # Record which graph inputs carried the qparams so we can check the
        # linear ends up reading the very same ones.
        conv_args = conv_nodes[0].args
        wzp_name = cast(torch.fx.Node, conv_args[8]).name
        multiplier_name = cast(torch.fx.Node, conv_args[12]).name
        shift_name = cast(torch.fx.Node, conv_args[13]).name

        p = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_conv1d_ncl.default,
            ),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_linear.default,
            ),
            1,
        )
        # 3 view_copy ops: weight reshape, input reshape, output reshape
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.view_copy.default,
            ),
            3,
        )

        linear_nodes = graph_after_passes.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_linear.default,
        )
        self.assertEqual(len(linear_nodes), 1)
        linear_args = linear_nodes[0].args
        # quantized_linear(src, weight, bias, src_zero_point, weight_zero_point,
        #                  out_multiplier, out_shift, out_zero_point, offset)
        for idx, expected_name in (
            (4, wzp_name),
            (5, multiplier_name),
            (6, shift_name),
        ):
            arg = linear_args[idx]
            self.assertIsInstance(
                arg,
                torch.fx.Node,
                f"per-channel qparam at arg {idx} was flattened to a scalar",
            )
            self.assertEqual(cast(torch.fx.Node, arg).name, expected_name)
            self.assertEqual(
                cast(torch.fx.Node, arg).meta["val"].shape,
                torch.Size([out_channels]),
            )

    @torch.no_grad()
    def test_replace_quantized_conv1d_nlc_with_linear(self) -> None:
        """Test that a trivial quantized conv1d NLC (in_length == kernel_length) is
        replaced with quantized_linear via view_copy."""
        in_channels = 3
        out_channels = 4
        kernel_size = 2
        x = torch.randint(-10, 10, (1, kernel_size, in_channels), dtype=torch.int8)
        w = torch.randint(
            -5, 5, (out_channels, kernel_size, in_channels), dtype=torch.int8
        )
        b = torch.zeros(out_channels, dtype=torch.int32)
        placeholders = (x, w, b)
        args = (
            x,
            w,
            b,
            [1],
            [0],
            [1],
            1,
            0,
            0,
            0.001,
            1.0,
            0,
            1,
            0,
        )
        original_gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor,
            args=args,
        )

        self.assertEqual(
            count_node(
                original_gm, exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor
            ),
            1,
        )

        p = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor,
            ),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_linear.per_tensor,
            ),
            1,
        )
        # 3 view_copy ops: weight reshape, input reshape, output reshape
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.view_copy.default,
            ),
            3,
        )

    @torch.no_grad()
    def test_replace_quantized_conv1d_ncl_with_stride_with_linear(self) -> None:
        """Test that a trivial quantized conv1d NCL with stride > 1 is still replaced.

        When in_length == kernel_length, stride is irrelevant because
        out_length = floor((L - K) / stride) + 1 = 1 for any stride.
        """
        in_channels = 3
        out_channels = 4
        kernel_size = 2
        x = torch.randint(-10, 10, (1, in_channels, kernel_size), dtype=torch.int8)
        w = torch.randint(
            -5, 5, (out_channels, in_channels, kernel_size), dtype=torch.int8
        )
        b = torch.zeros(out_channels, dtype=torch.int32)
        placeholders = (x, w, b)
        args = (
            x,
            w,
            b,
            [2],
            [0],
            [1],
            1,
            0,
            0,
            0.001,
            1.0,
            0,
            1,
            0,
        )
        original_gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor,
            args=args,
        )

        p = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor,
            ),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_linear.per_tensor,
            ),
            1,
        )

    @torch.no_grad()
    def test_no_replace_nontrivial_quantized_conv1d_ncl(self) -> None:
        """Test that a non-trivial quantized conv1d NCL (in_length != kernel_length)
        is NOT replaced with linear."""
        in_channels = 3
        out_channels = 16
        kernel_size = 4
        in_length = 224
        x = torch.randint(0, 100, (1, in_channels, in_length), dtype=torch.int8)
        w = torch.randint(
            -128, 127, (out_channels, in_channels, kernel_size), dtype=torch.int8
        )
        b = torch.randint(-1000, 1000, (out_channels,), dtype=torch.int32)
        placeholders = (x, w, b)
        args = (
            x,
            w,
            b,
            [1],
            [0],
            [1],
            1,
            0,
            0,
            0.01,
            0.02,
            0,
            1,
            0,
        )
        original_gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor,
            args=args,
        )

        p = ReplaceTrivialConvWithLinear()
        result = cast(PassResult, p(original_gm))
        self.assertFalse(result.modified)

        self.assertEqual(
            count_node(
                original_gm,
                exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor,
            ),
            1,
        )

    @torch.no_grad()
    def test_replace_conv2d_with_im2row_and_linear(self) -> None:
        x = torch.randn(1, 2, 5, 5)
        weights = torch.randn(3, 2, 4, 4)
        bias = torch.randn(3)
        original_gm = single_op_builder(
            placeholders=(x, weights, bias),
            op=exir_ops.edge.cadence.conv2d.default,
            args=(x, weights, bias, [1, 1], [0, 0], [1, 1], 1),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceConvWithIm2RowAndLinear()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x, weights, bias]
        validate(
            gm_before, graph_after_passes, inputs, "ReplaceConvWithIm2RowAndLinear"
        )

        # Assert that the convolution is converted to im2row + linear
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.conv2d.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.im2row.per_tensor), 1
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.linear.default), 1
        )

    @expand(
        [
            [(3, 1, 5), 1, 0],
            [(3, 4, 1), 2, -1],
        ]
    )
    @torch.no_grad()
    def test_replace_select_with_view(
        self, shape: Tuple[int], dim: int, index: int
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.select_copy.int,
            args=(x, dim, index),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceSelectWithViewOpPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x]
        validate(gm_before, graph_after_passes, inputs, "ReplaceSelectWithViewOpPass")

        # Assert that select op was replaced with view op
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.select_copy.int), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.view_copy.default), 1
        )

    @expand(
        [
            [(2, 1, 3, 1), 1, 3, torch.float32],
            [(2, 1, 5), 1, 0, torch.int64],
            [(3, 1, 5), 0, 1, torch.int64],
        ]
    )
    @torch.no_grad()
    def test_replace_nop_transpose_with_view(
        self,
        shape: Tuple[int],
        dim0: int,
        dim1: int,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if dtype == torch.float32:
            x = torch.randn(shape)
        else:
            x = torch.randint(low=0, high=100, size=shape, dtype=torch.int64)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.transpose_copy.int,
            args=(x, dim0, dim1),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceNopTransposeOrPermuteWithViewPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceNopTransposeOrPermuteWithViewPass",
        )

        # Assert that transpose op was removed, and a view op was placed instead
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.transpose_copy.int), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.view_copy.default), 1
        )

    @expand(
        [
            # permutations that can be replaced by view
            [(3, 1, 3, 1, 4), (0, 2, 4, 1, 3)],
            [(1, 3, 4), (1, 2, 0)],
        ]
    )
    @torch.no_grad()
    def test_replace_nop_permute_with_view(
        self, shape: Tuple[int], dims: Tuple[int]
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, dims),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceNopTransposeOrPermuteWithViewPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceNopTransposeOrPermuteWithViewPass",
        )

        # Assert that permute op was removed, and a view op was placed instead
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.view_copy.default), 1
        )

    @expand(
        [
            # permutations replaced by transpose
            [(3, 4), (1, 0)],
            [(3, 4, 6), (0, 2, 1)],
        ]
    )
    @torch.no_grad()
    def test_replace_permute_with_transpose(
        self, shape: Tuple[int], dims: Tuple[int]
    ) -> None:
        x = torch.randn(shape)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, dims),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplacePermuteWithTransposePass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module
        inputs = [x]
        validate(
            gm_before, graph_after_passes, inputs, "ReplacePermuteWithTransposePass"
        )

        # Assert that permute op was replaced by a transpose op
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.transpose_copy.int), 1
        )

    @torch.no_grad()
    def test_replace_permute_with_transpose_nop(
        self,
    ) -> None:
        x = torch.randn(3, 4)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.permute_copy.default,
            args=(x, [0, 1]),
        )
        p = ReplacePermuteWithTransposePass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module

        # Assert that permute op was replaced by a transpose op
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.permute_copy.default), 0
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.transpose_copy.int), 0
        )


class TestReplaceWhereWithFullArgsWithWhereScalar(unittest.TestCase):
    def test_replace_aten_where_with_cadence(self) -> None:
        builder = GraphBuilder()
        cond_input = torch.randn(4, 8)
        cond = builder.placeholder("cond", cond_input)
        aten_gt_scalar = builder.call_operator(
            op=exir_ops.edge.aten.gt.Scalar,
            args=(cond, 0),
        )
        aten_full_default = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([4, 8], 0.0),
        )
        aten_full_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=([4, 8], 1.0),
        )
        aten_where_self = builder.call_operator(
            op=exir_ops.edge.aten.where.self,
            args=(aten_gt_scalar, aten_full_default, aten_full_default_1),
        )
        builder.output([aten_where_self])
        original_gm = builder.get_graph_module()

        # Deepcopy before the pass
        gm_before = copy.deepcopy(original_gm)

        p = ReplaceWhereWithFullArgsWithWhereScalar()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [cond_input]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceWhereWithFullArgsWithWhereScalar",
        )

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.where.self,
            ),
            0,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.where_Scalar.default),
            1,
        )

    @expand(
        [
            [(4, 8), (4, 8), (4, 8), 0.0, 1.0],
            [(8,), (4, 8), (8,), 0.0, 1.0],
            [(4, 8), (8,), (8,), 0.0, 1.0],
        ]
    )
    def test_replace_aten_where_with_cadence_broadcast(
        self,
        cond_shape: Tuple[int],
        a_shape: Tuple[int],
        b_shape: Tuple[int],
        val1: float,
        val2: float,
    ) -> None:
        builder = GraphBuilder()
        cond_input = torch.randn(cond_shape)
        cond = builder.placeholder("cond", cond_input)
        aten_gt_scalar = builder.call_operator(
            op=exir_ops.edge.aten.gt.Scalar,
            args=(cond, 0),
        )
        aten_full_default = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=(a_shape, val1),
        )
        aten_full_default_1 = builder.call_operator(
            op=exir_ops.edge.aten.full.default,
            args=(b_shape, val2),
        )
        aten_where_self = builder.call_operator(
            op=exir_ops.edge.aten.where.self,
            args=(aten_gt_scalar, aten_full_default, aten_full_default_1),
        )
        builder.output([aten_where_self])
        original_gm = builder.get_graph_module()

        # Deepcopy before the pass
        gm_before = copy.deepcopy(original_gm)

        p = ReplaceWhereWithFullArgsWithWhereScalar()
        result = cast(PassResult, p(original_gm))
        # Broadcast case should not be replaced
        self.assertFalse(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy (should be same since not modified)
        inputs = [cond_input]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceWhereWithFullArgsWithWhereScalar",
        )

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.where.self,
            ),
            1,
        )

    def test_replace_split_with_sizes_with_slice(self) -> None:
        builder = GraphBuilder()
        x_input = torch.randn(1, 16, 8, 4)
        x = builder.placeholder("x", x_input)
        split = builder.call_operator(
            exir_ops.edge.aten.split_with_sizes_copy.default, (x, [8, 8], 1)
        )
        # We need the outputs to be gathered by getitem ops
        out0 = builder.call_operator(operator.getitem, (split, 0))
        out1 = builder.call_operator(operator.getitem, (split, 1))
        builder.output([out0, out1])
        graph_module = builder.get_graph_module()

        gm_before = copy.deepcopy(graph_module)
        p = ReplaceSplitWithSlicePass()
        result = cast(PassResult, p(graph_module))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        validate(
            gm_before,
            graph_after_passes,
            [x_input],
            "ReplaceSplitWithSlicePass",
        )

        self.assertEqual(
            count_node(
                graph_after_passes, exir_ops.edge.aten.split_with_sizes_copy.default
            ),
            0,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.slice_copy.Tensor),
            2,
        )

    @expand([[2], [3], [4], [2.0], [3.0], [4.0]])
    def test_replace_pow_with_mul(self, exponent: int | float) -> None:
        x_input = torch.randn(2, 1, 64)
        x = x_input
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.pow.Tensor_Scalar,
            args=(x, exponent),
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplacePowWithMulPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        validate(gm_before, graph_after_passes, [x_input], "ReplacePowWithMulPass")

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.pow.Tensor_Scalar,
            ),
            0,
        )
        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.mul.Tensor,
            ),
            int(exponent) - 1,
        )

    @expand(
        [
            [1],
            [1.5],
            [5.0],
            [0.5],
        ]
    )
    def test_replace_pow_with_mul_not_applied(self, exponent: float) -> None:
        x = torch.randn(2, 1, 64)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.pow.Tensor_Scalar,
            args=(x, exponent),
        )
        p = ReplacePowWithMulPass()
        graph_after_passes = cast(PassResult, p(original_gm)).graph_module

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.pow.Tensor_Scalar,
            ),
            1,
        )

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.aten.mul.Tensor,
            ),
            0,
        )

    @expand([[2.0], [3.0]])
    def test_replace_pow_with_mul_not_applied_on_type_promotion(
        self, exponent: float
    ) -> None:
        # int32 ** float promotes to float32, but int32 * int32 stays int32.
        x = torch.randint(0, 8, (2, 1, 64), dtype=torch.int32)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.pow.Tensor_Scalar,
            args=(x, exponent),
        )
        p = ReplacePowWithMulPass()
        result = cast(PassResult, p(original_gm))

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.pow.Tensor_Scalar),
            1,
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.mul.Tensor), 0
        )

    @expand([[2], [3]])
    def test_replace_pow_with_mul_int_input_int_exponent(self, exponent: int) -> None:
        # int32 ** int stays int32, so the dtype guard still allows the rewrite.
        x = torch.randint(0, 8, (2, 1, 64), dtype=torch.int32)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.pow.Tensor_Scalar,
            args=(x, exponent),
        )
        gm_before = copy.deepcopy(original_gm)
        p = ReplacePowWithMulPass()
        result = cast(PassResult, p(original_gm))

        self.assertTrue(result.modified)
        validate(gm_before, result.graph_module, [x], "ReplacePowWithMulPass")
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.pow.Tensor_Scalar),
            0,
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.mul.Tensor),
            exponent - 1,
        )


class TestReplaceIm2rowWithViewPass(unittest.TestCase):
    def test_no_replacement_for_conv(self) -> None:
        # Create a graph with a single im2row node.
        x = torch.randn(1, 3, 224, 224)
        pad_value = torch.tensor(0, dtype=torch.int32)
        channels_last = False
        gm = single_op_builder(
            placeholders=(x, pad_value),
            op=exir_ops.edge.cadence.im2row.default,
            args=(x, (2, 2), (1, 1), (0, 0), (1, 1), pad_value, channels_last),
        )
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.cadence.im2row.default), 1)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 0)

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        # Apply replacement pass.
        p = ReplaceIm2RowWithViewPass()
        result = p.call(gm)
        self.assertFalse(result.modified)
        gm_after_replacement = result.graph_module

        # Validate numerical accuracy
        inputs = [x, pad_value]
        validate(gm_before, gm_after_replacement, inputs, "ReplaceIm2RowWithViewPass")

        # Check that no replacement was made.
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.cadence.im2row.default), 1
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.view_copy.default), 0
        )

    def test_no_replace_for_dilation(self) -> None:
        # Create a graph with a single im2row node.
        x = torch.randn(1, 3, 5, 7)
        pad_value = torch.tensor(0, dtype=torch.int32)
        channels_last = False
        gm = single_op_builder(
            placeholders=(x, pad_value),
            op=exir_ops.edge.cadence.im2row.default,
            args=(x, (3, 4), (2, 2), (0, 0), (1, 1), pad_value, channels_last),
        )
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.cadence.im2row.default), 1)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 0)

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        # Apply replacement pass.
        p = ReplaceIm2RowWithViewPass()
        result = p.call(gm)
        self.assertFalse(result.modified)
        gm_after_replacement = result.graph_module

        # Validate numerical accuracy
        inputs = [x, pad_value]
        validate(gm_before, gm_after_replacement, inputs, "ReplaceIm2RowWithViewPass")

        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.cadence.im2row.default), 1
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.view_copy.default), 0
        )

    def test_replace_linear_like_conv(self) -> None:
        # Create a graph with a single im2row node.
        in_h, in_w = 13, 15
        x = torch.randn(1, 3, in_h, in_w)
        pad_value = torch.tensor(0, dtype=torch.int32)
        channels_last = False
        gm = single_op_builder(
            placeholders=(x, pad_value),
            op=exir_ops.edge.cadence.im2row.default,
            args=(x, (in_h, in_w), (1, 1), (0, 0), (1, 1), pad_value, channels_last),
        )
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.cadence.im2row.default), 1)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 0)

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        # Apply replacement pass.
        p = ReplaceIm2RowWithViewPass()
        result = p.call(gm)
        self.assertTrue(result.modified)
        gm_after_replacement = result.graph_module

        # Validate numerical accuracy
        inputs = [x, pad_value]
        validate(gm_before, gm_after_replacement, inputs, "ReplaceIm2RowWithViewPass")

        # In this test, the kernel width/height is the same as the input width/height.
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.cadence.im2row.default), 0
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.view_copy.default), 1
        )

    def test_no_replace_for_channel_last(self) -> None:
        # NHWC im2row rearranges data from kp-major (NHWC natural order) to
        # channel-major output layout — it is not a no-op view. The pass must
        # not elide it to view_copy even when shape conditions would otherwise
        # allow replacement (kernel == input spatial dims).
        in_h, in_w = 13, 15
        x = torch.randn(1, in_h, in_w, 3)  # NHWC
        pad_value = torch.tensor(0, dtype=torch.int32)
        channels_last = True
        gm = single_op_builder(
            placeholders=(x, pad_value),
            op=exir_ops.edge.cadence.im2row.default,
            args=(x, (in_h, in_w), (1, 1), (0, 0), (1, 1), pad_value, channels_last),
        )
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.cadence.im2row.default), 1)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.view_copy.default), 0)

        gm_before = copy.deepcopy(gm)

        p = ReplaceIm2RowWithViewPass()
        result = p.call(gm)
        self.assertFalse(result.modified)
        gm_after_replacement = result.graph_module

        inputs = [x, pad_value]
        validate(gm_before, gm_after_replacement, inputs, "ReplaceIm2RowWithViewPass")

        # No replacement: im2row remains, no new view_copy.
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.cadence.im2row.default), 1
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.view_copy.default), 0
        )


class TestReplaceConvWithChannelLastConvPass(unittest.TestCase):
    def create_conv1d_graphmodule(
        self, channels_last: Optional[bool] = None
    ) -> torch.fx.GraphModule:
        """Helper to create a convolution node.

        convolution(
            Tensor input, Tensor weight, Tensor bias, int[] stride, SymInt[] padding,"
            int[] dilation, int groups, bool channel_last=False) -> (Tensor Y)"
        """
        if channels_last:
            x = torch.randn(1, 224, 3)
            w = torch.randn(16, 16, 3)
        else:
            x = torch.randn(1, 3, 224)
            w = torch.randn(16, 3, 16)
        b = torch.randn(16)
        args = (x, w, b, (2, 2), (1, 1), (0, 0), 1)
        if channels_last is not None:
            args = args + (channels_last,)
        return single_op_builder(
            placeholders=(x, w, b),
            op=exir_ops.edge.cadence.conv1d.default,
            args=args,
        )

    def create_convolution_graph_module(self) -> torch.fx.GraphModule:
        """Helper to create an FP32 NCHW convolution node."""
        x = torch.randn(1, 3, 224, 224)
        w = torch.randn(16, 3, 16, 16)
        b = torch.randn(16)
        args = (x, w, b, (2, 2), (1, 1), (0, 0), 1)
        return single_op_builder(
            placeholders=(x, w, b),
            op=exir_ops.edge.cadence.conv2d.default,
            args=args,
        )

    def test_fp32_convolution_is_not_replaced(self) -> None:
        gm = self.create_convolution_graph_module()

        result = ReplaceConvWithChannelLastConvPass().call(gm)

        self.assertFalse(result.modified)
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.cadence.conv2d.default), 1
        )
        self.assertEqual(
            count_node(result.graph_module, exir_ops.edge.aten.permute_copy.default),
            0,
        )

    def create_quantized_convolution_graph_module(
        self, channels_last: Optional[bool] = None
    ) -> tuple[tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        """Helper to create a quantized conv node.

        quantized_conv_per_tensor(
            Tensor input, Tensor weight, Tensor bias, int[] stride, SymInt[] padding,
            int[] dilation, int groups, int input_zero_point, int weight_zero_point,
            Tensor bias_scale, float out_scale, int out_zero_point, int out_multiplier,
            int out_shift, bool channel_last=False) -> (Tensor Z)"
        """
        if channels_last:
            x = torch.randint(0, 100, (1, 224, 56, 3), dtype=torch.int32)
            w = torch.randint(0, 100, (16, 16, 16, 3), dtype=torch.int32)
        else:
            x = torch.randint(0, 100, (1, 3, 224, 56), dtype=torch.int32)
            w = torch.randint(0, 100, (16, 3, 16, 16), dtype=torch.int32)
        b = torch.randint(-1000, 1000, (16,), dtype=torch.int32)
        stride = (2, 2)
        padding = (0, 0)
        dilation = (1, 1)
        groups = 1
        input_zero_point = 0
        w_zero_point = 100
        b_scale = 10
        out_scale = 1
        out_zero_point = 0
        out_multiplier = 5
        out_shift = 5
        args = (
            x,
            w,
            b,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            w_zero_point,
            b_scale,
            out_scale,
            out_zero_point,
            out_multiplier,
            out_shift,
        )
        if channels_last is not None:
            op = exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor
        else:
            op = exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor

        placeholders = (x, w, b)

        return placeholders, single_op_builder(
            placeholders=placeholders,
            op=op,
            args=args,
        )

    def create_quantized_conv1d_graph_module(
        self, channels_last: Optional[bool] = None
    ) -> tuple[tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        """Helper to create a quantized conv1d node.

        quantized_conv1d_ncl/nlc.per_tensor(
            Tensor input, Tensor weight, Tensor bias, int[] stride, SymInt[] padding,
            int[] dilation, int groups, int input_zero_point, int weight_zero_point,
            Tensor bias_scale, float out_scale, int out_zero_point, int out_multiplier,
            int out_shift) -> (Tensor Z)
        """
        # NCL: (N, C, L) format
        # NLC: (N, L, C) format
        in_channels = 3
        out_channels = 16
        kernel_size = 4
        if channels_last:
            x = torch.randint(0, 100, (1, 224, in_channels), dtype=torch.int8)  # NLC
            w = torch.randint(
                -128, 127, (out_channels, kernel_size, in_channels), dtype=torch.int8
            )
        else:
            x = torch.randint(0, 100, (1, in_channels, 224), dtype=torch.int8)  # NCL
            w = torch.randint(
                -128, 127, (out_channels, in_channels, kernel_size), dtype=torch.int8
            )
        b = torch.randint(-1000, 1000, (out_channels,), dtype=torch.int32)
        stride = [2]
        padding = [0]
        dilation = [1]
        groups = 1
        input_zero_point = 0
        w_zero_point = 0
        b_scale = 0.01
        out_scale = 0.02
        out_zero_point = 0
        out_multiplier = 1
        out_shift = 0
        args = (
            x,
            w,
            b,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            w_zero_point,
            b_scale,
            out_scale,
            out_zero_point,
            out_multiplier,
            out_shift,
        )
        if channels_last:
            op = exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor
        else:
            op = exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor

        placeholders = (x, w, b)

        return placeholders, single_op_builder(
            placeholders=placeholders,
            op=op,
            args=args,
        )

    def test_quantized_convolution_default_channel_last(self) -> None:
        # Create a graph with a single convolution node.
        placeholders, gm = self.create_quantized_convolution_graph_module()
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor), 1
        )
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)

        # Apply replacement pass.
        p = ReplaceConvWithChannelLastConvPass()
        original = copy.deepcopy(gm)
        result = p.call(gm)
        self.assertTrue(result.modified)
        gm_after_replacement = result.graph_module

        # Check that replacement was made.
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor,
            ),
            1,
        )
        # Three permutes are added, two for the input/weights and one for the output.
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default),
            3,
        )

        # Validate numerical accuracy
        validate(
            original,
            gm_after_replacement,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def test_convert_quantized_conv1d_ncl_to_nlc(self) -> None:
        # Create a graph with a quantized_conv1d_ncl node
        placeholders, gm = self.create_quantized_conv1d_graph_module(
            channels_last=False
        )
        original = copy.deepcopy(gm)
        # Check that we start with quantized_conv1d_ncl
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv1d_ncl.per_tensor), 1
        )
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)

        # Apply replacement pass
        p = ReplaceConvWithChannelLastConvPass()
        gm_after_replacement = p.call(gm).graph_module

        # Verify the quantized_conv1d_nlc node exists
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor,
            ),
            1,
        )
        # For 1D conv, the pass uses permute_copy (swap dims 1 and -1)
        # for input, weight, and output: 3 permute_copy ops total
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default),
            3,
        )

        # Validate numerical accuracy
        validate(
            original,
            gm_after_replacement,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def test_no_transpose_if_already_quantized_conv1d_channel_last(self) -> None:
        # Create a graph with a quantized_conv1d_nlc node (already channel-last)
        placeholders, gm = self.create_quantized_conv1d_graph_module(channels_last=True)
        original = copy.deepcopy(gm)
        # Check if graph module has quantized_conv1d_nlc
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor), 1
        )

        # Apply replacement pass
        p = ReplaceConvWithChannelLastConvPass()
        gm_after_replacement = p.call(gm).graph_module

        # Check that no replacement was made - nlc is not a target of this pass
        # The pass doesn't target nlc, so it should remain unchanged
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor,
            ),
            1,
        )
        # No permutes should be added
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default), 0
        )
        validate(
            gm_after_replacement,
            original,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def test_no_transpose_if_already_quantized_conv_channel_last(self) -> None:
        # Create a graph with a single im2row node.
        placeholders, gm = self.create_quantized_convolution_graph_module(
            channels_last=True
        )
        # Check if graph module is valid by running exportpass on it.
        original = copy.deepcopy(gm)
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor), 1
        )

        # Apply replacement pass.
        p = ReplaceConvWithChannelLastConvPass()
        gm_after_replacement = p.call(gm).graph_module
        # Check that no replacement was made.
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor,
            ),
            1,
        )
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)
        validate(
            gm_after_replacement,
            original,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def create_depthwise_convolution_graph_module(
        self,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        """Helper to create a depthwise convolution node.

        For depthwise convolution, groups == input_channels.
        Input shape: [N, C, H, W] = [1, 8, 224, 56] (NCHW)
        Weight shape: [OC, 1, KH, KW] = [16, 1, 3, 3] where OC = C * channel_multiplier
        """
        in_channels = 8
        out_channels = 16
        x = torch.randint(0, 100, (1, in_channels, 224, 56), dtype=torch.int32)
        # Depthwise: weight shape is [out_channels, 1, kernel_h, kernel_w]
        w = torch.randint(0, 100, (out_channels, 1, 3, 3), dtype=torch.int32)
        b = torch.randint(-1000, 1000, (out_channels,), dtype=torch.int32)
        stride = (1, 1)
        padding = (1, 1)
        dilation = (1, 1)
        groups = in_channels  # Depthwise: groups == input_channels
        input_zero_point = 0
        w_zero_point = 0
        b_scale = 10
        out_scale = 1
        out_zero_point = 0
        out_multiplier = 5
        out_shift = 5
        args = (
            x,
            w,
            b,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            w_zero_point,
            b_scale,
            out_scale,
            out_zero_point,
            out_multiplier,
            out_shift,
        )
        placeholders = (x, w, b)
        gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor,
            args=args,
        )
        return placeholders, gm

    def test_depthwise_convolution_weight_shape(self) -> None:
        """Test that depthwise conv weight is transformed to [KH, KW, OC] format.

        For depthwise convolution with NHWC layout, NNLib expects weights in
        [KH, KW, OC] format (3D), not [OC, KH, KW, 1] (4D standard NCHW->NHWC).

        The pass should:
        1. Detect depthwise convolution (groups == input_channels)
        2. Transform weight from [OC, 1, KH, KW] to [KH, KW, OC] (3D)
        3. Use permute_copy + squeeze_copy operations
        """
        placeholders, gm = self.create_depthwise_convolution_graph_module()
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor), 1
        )
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)
        self.assertEqual(count_node(gm, exir_ops.edge.aten.squeeze_copy.dim), 0)

        # Apply replacement pass.
        p = ReplaceConvWithChannelLastConvPass()
        gm_after_replacement = p.call(gm).graph_module

        # Verify the quantized_conv2d_nhwc node exists
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor,
            ),
            1,
        )

        # For depthwise conv:
        # - Input: 1 permute (NCHW -> NHWC)
        # - Weight: 1 permute ([OC, 1, KH, KW] -> [KH, KW, OC, 1])
        # - Output: 1 permute (NHWC -> NCHW)
        # Total: 3 permutes
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default),
            3,
        )

        # For depthwise conv, weight should also have squeeze_copy to go from
        # [KH, KW, OC, 1] to [KH, KW, OC] (3D)
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.squeeze_copy.dim),
            1,
        )

        # Find the weight node being passed to the quantized_conv2d_nhwc
        for node in gm_after_replacement.graph.nodes:
            if node.target != exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor:
                continue

            # The weight argument (index 1) should come from squeeze_copy for depthwise
            weight_node = node.args[1]
            self.assertEqual(
                weight_node.target,
                exir_ops.edge.aten.squeeze_copy.dim,
                "Depthwise conv weight should be processed by squeeze_copy",
            )

            # The squeeze_copy input should come from permute_copy
            permute_node = weight_node.args[0]
            self.assertEqual(
                permute_node.target,
                exir_ops.edge.aten.permute_copy.default,
                "squeeze_copy input should come from permute_copy",
            )

            # Verify the weight shape after transformation is 3D [KH, KW, OC]
            weight_shape = weight_node.meta["val"].shape
            self.assertEqual(
                len(weight_shape),
                3,
                f"Depthwise weight should be 3D [KH, KW, OC], got {len(weight_shape)}D",
            )
            # Original weight: [16, 1, 3, 3] (OC=16, 1, KH=3, KW=3)
            # Expected after transform: [3, 3, 16] (KH, KW, OC)
            self.assertEqual(weight_shape[0], 3)  # KH
            self.assertEqual(weight_shape[1], 3)  # KW
            self.assertEqual(weight_shape[2], 16)  # OC

        # Validate numerical accuracy
        validate(
            gm,
            gm_after_replacement,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def create_1d_conv_with_single_input_channel_graph_module(
        self,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        """Helper to create a regular 1D quantized conv with in_channels=1, groups=1.

        This configuration (groups == in_channels == 1) must NOT be classified as
        depthwise. It is a regular convolution that happens to have a single input
        channel, e.g. Silero VAD's learned STFT conv.

        Input shape: [N, C, L] = [1, 1, 576] (NCHW)
        Weight shape: [OC, IC, K] = [258, 1, 256]
        """
        in_channels = 1
        out_channels = 258
        kernel_size = 256
        x = torch.randint(0, 100, (1, in_channels, 576), dtype=torch.int32)
        w = torch.randint(
            0, 100, (out_channels, in_channels, kernel_size), dtype=torch.int32
        )
        b = torch.randint(-1000, 1000, (out_channels,), dtype=torch.int32)
        stride = (1, 1)
        padding = (0, 0)
        dilation = (1, 1)
        groups = 1
        input_zero_point = 0
        w_zero_point = 0
        b_scale = 10
        out_scale = 1
        out_zero_point = 0
        out_multiplier = 5
        out_shift = 5
        args = (
            x,
            w,
            b,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            w_zero_point,
            b_scale,
            out_scale,
            out_zero_point,
            out_multiplier,
            out_shift,
        )
        placeholders = (x, w, b)
        gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor,
            args=args,
        )
        return placeholders, gm

    def test_1d_conv_single_input_channel_not_depthwise(self) -> None:
        """Test that a regular 1D conv with in_channels=1 is NOT treated as depthwise.

        Regression test: when groups == in_channels == 1, the conv is regular (not
        depthwise). The weight should be converted via the regular NLC path
        [OC, IC, K] -> [OC, K, IC], NOT the depthwise path [OC, 1, K] -> [K, OC].
        """
        placeholders, gm = self.create_1d_conv_with_single_input_channel_graph_module()
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor), 1
        )

        p = ReplaceConvWithChannelLastConvPass()
        gm_after_replacement = p.call(gm).graph_module

        # 1D convolutions (3D tensors) are now converted to quantized_conv1d_nlc
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor,
            ),
            1,
        )

        # For 1D conv, the pass uses permute_copy
        # for input, weight, and output: 3 permute_copy ops total. NO squeeze_copy.
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default),
            3,
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.squeeze_copy.dim),
            0,
            "Regular conv with in_channels=1 must NOT have squeeze_copy (not depthwise)",
        )

        # Verify weight shape is 3D [OC, K, IC] (regular NLC), not 2D [K, OC] (depthwise)
        for node in gm_after_replacement.graph.nodes:
            if node.target != exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor:
                continue
            weight_node = node.args[1]
            weight_shape = weight_node.meta["val"].shape
            self.assertEqual(
                len(weight_shape),
                3,
                f"Regular 1D conv weight should be 3D [OC, K, IC], got {len(weight_shape)}D",
            )
            # Original weight: [258, 1, 256] (OC, IC, K)
            # Expected after regular NLC transform: [258, 256, 1] (OC, K, IC)
            self.assertEqual(weight_shape[0], 258)  # OC
            self.assertEqual(weight_shape[1], 256)  # K
            self.assertEqual(weight_shape[2], 1)  # IC

        validate(
            gm,
            gm_after_replacement,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def create_1d_depthwise_convolution_graph_module(
        self,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        """Helper to create a 1D depthwise convolution node.

        For depthwise convolution, groups == input_channels > 1.
        Input shape: [N, C, L] = [1, 8, 64] (NCHW)
        Weight shape: [OC, 1, K] = [8, 1, 3]
        """
        in_channels = 8
        out_channels = 8
        kernel_size = 3
        x = torch.randint(0, 100, (1, in_channels, 64), dtype=torch.int32)
        w = torch.randint(0, 100, (out_channels, 1, kernel_size), dtype=torch.int32)
        b = torch.randint(-1000, 1000, (out_channels,), dtype=torch.int32)
        stride = (1, 1)
        padding = (1, 1)
        dilation = (1, 1)
        groups = in_channels
        input_zero_point = 0
        w_zero_point = 0
        b_scale = 10
        out_scale = 1
        out_zero_point = 0
        out_multiplier = 5
        out_shift = 5
        args = (
            x,
            w,
            b,
            stride,
            padding,
            dilation,
            groups,
            input_zero_point,
            w_zero_point,
            b_scale,
            out_scale,
            out_zero_point,
            out_multiplier,
            out_shift,
        )
        placeholders = (x, w, b)
        gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor,
            args=args,
        )
        return placeholders, gm

    def test_1d_depthwise_convolution_weight_shape(self) -> None:
        """Test that 1D depthwise conv weight is transformed to [OC, K, 1] format.

        For 1D depthwise conv with groups == in_channels > 1, the weight should be
        transformed from [OC, 1, K] to [OC, K, 1] (3D) via transpose_copy.int,
        matching the standard NLC weight format expected by C++ kernels.
        """
        placeholders, gm = self.create_1d_depthwise_convolution_graph_module()
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_conv2d_nchw.per_tensor), 1
        )

        p = ReplaceConvWithChannelLastConvPass()
        gm_after_replacement = p.call(gm).graph_module

        # 1D convolutions (3D tensors) are now converted to quantized_conv1d_nlc
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor,
            ),
            1,
        )

        # For 1D depthwise:
        # - Input/output use permute_copy (2 ops)
        # - Weight uses transpose_copy.int (1 op) via _transpose_dims
        # - No squeeze_copy needed
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default),
            2,
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.transpose_copy.int),
            1,
        )
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.squeeze_copy.dim),
            0,
        )

        for node in gm_after_replacement.graph.nodes:
            if node.target != exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor:
                continue
            weight_node = node.args[1]
            weight_shape = weight_node.meta["val"].shape
            self.assertEqual(
                len(weight_shape),
                3,
                f"1D depthwise weight should be 3D [OC, K, 1], got {len(weight_shape)}D",
            )
            # Original weight: [8, 1, 3] (OC, 1, K)
            # Expected after standard NLC transform: [8, 3, 1] (OC, K, IC/groups)
            self.assertEqual(weight_shape[0], 8)  # OC
            self.assertEqual(weight_shape[1], 3)  # K
            self.assertEqual(weight_shape[2], 1)  # IC/groups

        validate(
            gm,
            gm_after_replacement,
            placeholders,
            "ReplaceConvWithChannelLastConvPass",
        )

    def create_slice_graph(
        self,
        input_shape: Sequence[int],
        slice_dim: int,
        slice_begin: Optional[int] = None,
        slice_end: Optional[int] = None,
    ) -> torch.fx.GraphModule:
        x = torch.randn(*input_shape)
        return single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten.slice_copy.Tensor,
            args=(x, slice_dim, slice_begin, slice_end),
        )

    def test_slice_no_transpose_if_already_outermost(self) -> None:
        # Create a graph with a single slice node.
        x = torch.randn(3, 224, 224)
        gm = self.create_slice_graph((3, 224, 224), 0, 1, 2)
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.slice_copy.Tensor), 1)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = MakeSliceAndCatDimOutermostPass()
        result = cast(PassResult, p(gm))
        self.assertFalse(result.modified)
        gm_after_pass = result.graph_module

        # Validate numerical accuracy
        validate(original, gm_after_pass, [x], "MakeSliceAndCatDimOutermostPass")

        # Assert that no transpose ops were added.
        self.assertEqual(
            count_node(gm_after_pass, exir_ops.edge.aten.transpose_copy.int),
            0,
        )

    def test_slice_no_transpose_if_outermost_dimensions_are_one(self) -> None:
        # Create a graph with a single slice node on second outermost dimension.
        x = torch.randn(1, 3, 4, 6)
        gm = self.create_slice_graph((1, 3, 4, 6), 1, 1, 2)
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.slice_copy.Tensor), 1)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = MakeSliceAndCatDimOutermostPass()
        result = cast(PassResult, p(gm))
        self.assertFalse(result.modified)
        gm_after_pass = result.graph_module

        # Validate numerical accuracy
        validate(original, gm_after_pass, [x], "MakeSliceAndCatDimOutermostPass")

        # Assert that no transpose ops were added. The slice is on the second
        # outermost dimension, but the outermost dimension is already 1.
        self.assertEqual(
            count_node(gm_after_pass, exir_ops.edge.aten.transpose_copy.int),
            0,
        )

    def test_slice_insert_transpose(self) -> None:
        # Create a graph with a single slice node.
        x = torch.randn(1, 3, 4, 6)
        gm = self.create_slice_graph((1, 3, 4, 6), 2, 1, 2)
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.slice_copy.Tensor), 1)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = MakeSliceAndCatDimOutermostPass()
        result = cast(PassResult, p(gm))
        self.assertTrue(result.modified)
        gm_after_pass = result.graph_module

        # Validate numerical accuracy
        validate(original, gm_after_pass, [x], "MakeSliceAndCatDimOutermostPass")

        # Assert that there are two transpose ops added.
        self.assertEqual(
            count_node(gm_after_pass, exir_ops.edge.aten.transpose_copy.int),
            2,
        )

    def create_cat_graph(
        self,
        input_shapes: Sequence[Sequence[int]],
        cat_dim: int = 0,
    ) -> torch.fx.GraphModule:
        input_tensors = tuple(torch.randn(s) for s in input_shapes)
        return single_op_builder(
            placeholders=input_tensors,
            op=exir_ops.edge.aten.cat.default,
            args=(input_tensors, cat_dim),
        )

    def test_cat_no_transpose_if_already_outermost(self) -> None:
        # Create a graph with a single slice node on second outermost dimension.
        input1 = torch.randn(1, 3, 5)
        input2 = torch.randn(2, 3, 5)
        gm = self.create_cat_graph(input_shapes=((1, 3, 5), (2, 3, 5)), cat_dim=0)
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.cat.default), 1)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = MakeSliceAndCatDimOutermostPass()
        result = cast(PassResult, p(gm))
        self.assertFalse(result.modified)
        gm_after_pass = result.graph_module

        # Validate numerical accuracy
        validate(
            original, gm_after_pass, [input1, input2], "MakeSliceAndCatDimOutermostPass"
        )

        # Assert that no transpose ops were added. The slice is on the second
        # outermost dimension, but the outermost dimension is already 1.
        self.assertEqual(
            count_node(gm_after_pass, exir_ops.edge.aten.transpose_copy.int),
            0,
        )

    def test_cat_no_transpose_if_outermost_dimensions_are_one(self) -> None:
        # Create a graph with a single slice node on second outermost dimension.
        input1 = torch.randn(1, 1, 3, 5)
        input2 = torch.randn(1, 2, 3, 5)
        gm = self.create_cat_graph(input_shapes=((1, 1, 3, 5), (1, 2, 3, 5)), cat_dim=1)
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.cat.default), 1)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = MakeSliceAndCatDimOutermostPass()
        result = cast(PassResult, p(gm))
        self.assertFalse(result.modified)
        gm_after_pass = result.graph_module

        # Validate numerical accuracy
        validate(
            original, gm_after_pass, [input1, input2], "MakeSliceAndCatDimOutermostPass"
        )

        # Assert that no transpose ops were added. The slice is on the second
        # outermost dimension, but the outermost dimension is already 1.
        self.assertEqual(
            count_node(gm_after_pass, exir_ops.edge.aten.transpose_copy.int),
            0,
        )

    def test_cat_insert_transpose(self) -> None:
        # Create a graph with a single slice node on second outermost dimension.
        input1 = torch.randn(1, 1, 3, 5)
        input2 = torch.randn(1, 1, 3, 3)
        gm = self.create_cat_graph(
            input_shapes=((1, 1, 3, 5), (1, 1, 3, 3)), cat_dim=-1
        )
        # Check if graph module is valid by running exportpass on it.
        gm = ExportPass().call(gm).graph_module
        self.assertEqual(count_node(gm, exir_ops.edge.aten.cat.default), 1)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = MakeSliceAndCatDimOutermostPass()
        result = cast(PassResult, p(gm))
        self.assertTrue(result.modified)
        gm_after_pass = result.graph_module

        # Validate numerical accuracy
        validate(
            original, gm_after_pass, [input1, input2], "MakeSliceAndCatDimOutermostPass"
        )

        # Assert that transpose ops were added to make cat on outermost dimension.
        self.assertEqual(
            count_node(gm_after_pass, exir_ops.edge.aten.transpose_copy.int),
            3,
        )


class TestPerChannelConvLowering(unittest.TestCase):
    """Per-channel convs must survive the conv lowering exits.

    Per-channel qparams ride on the tensor-qparam (`.default`) overload. Passes
    that enumerate only `.per_tensor` silently skip these nodes, so a per-channel
    model quietly loses the channel-last layout or the im2row path.
    """

    def _per_channel_conv2d(
        self, kernel: int = 3, out_channels: int = 4
    ) -> tuple[tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        in_channels = 3
        x = torch.randint(-8, 8, (1, in_channels, 8, 8), dtype=torch.int8)
        w = torch.randint(
            -8, 8, (out_channels, in_channels, kernel, kernel), dtype=torch.int8
        )
        b = torch.randint(-16, 16, (out_channels,), dtype=torch.int32)
        w_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        b_scale = torch.full((out_channels,), 0.01)
        out_scale = 0.1
        # The conv reference uses bias_scale/out_scale directly while linear uses
        # the Q31 multiplier, so they have to encode the same ratio for the
        # im2row rewrite to be numerically neutral.
        multiplier, shift = quantize_tensor_multiplier(b_scale / out_scale)
        out_multiplier = multiplier.to(torch.int32)
        out_shift = shift.to(torch.int32)
        placeholders = (x, w, b, w_zero_point, b_scale, out_multiplier, out_shift)
        args = (
            x,
            w,
            b,
            (1, 1),
            (0, 0),
            (1, 1),
            1,  # groups
            0,  # input_zero_point
            w_zero_point,
            b_scale,
            out_scale,
            0,  # out_zero_point
            out_multiplier,
            out_shift,
        )
        return placeholders, single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv2d_nchw.default,
            args=args,
        )

    def test_channel_last_preserves_per_channel_overload(self) -> None:
        placeholders, gm = self._per_channel_conv2d()
        original = copy.deepcopy(gm)

        result = ReplaceConvWithChannelLastConvPass().call(gm)
        self.assertTrue(result.modified)
        gm_after = result.graph_module

        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv2d_nchw.default),
            0,
        )
        # The rewrite must land on the tensor-qparam overload, not collapse to
        # the scalar one.
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv2d_nhwc.default),
            1,
        )
        self.assertEqual(
            count_node(
                gm_after, exir_ops.edge.cadence.quantized_conv2d_nhwc.per_tensor
            ),
            0,
        )
        validate(
            original,
            gm_after,
            list(placeholders),
            "ReplaceConvWithChannelLastConvPass (per-channel)",
        )

    def test_channel_last_keeps_qparams_as_vectors(self) -> None:
        """The qparam args must stay per-channel nodes across the rewrite."""
        _, gm = self._per_channel_conv2d(out_channels=4)

        gm_after = ReplaceConvWithChannelLastConvPass().call(gm).graph_module

        conv = gm_after.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_conv2d_nhwc.default,
        )[0]
        for idx, name in ((8, "weight_zero_point"), (12, "out_multiplier")):
            arg = conv.args[idx]
            self.assertIsInstance(arg, torch.fx.Node, f"{name} should stay a node")
            self.assertEqual(
                tuple(cast(torch.fx.Node, arg).meta["val"].shape),
                (4,),
                f"{name} should stay a per-channel vector",
            )

    def test_im2row_lowers_per_channel_conv_to_per_channel_linear(self) -> None:
        placeholders, gm = self._per_channel_conv2d()
        original = copy.deepcopy(gm)
        result = cast(PassResult, ReplaceConvWithIm2RowAndLinear()(gm))
        self.assertTrue(
            result.modified, "per-channel conv2d should take the im2row exit"
        )
        gm_after = result.graph_module

        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv2d_nchw.default),
            0,
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.im2row.per_tensor), 1
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_linear.default), 1
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_linear.per_tensor), 0
        )
        # The conv reference scales by bias_scale/out_scale in float, the linear
        # by its Q31 approximation, so a value can round one step apart.
        validate(
            original,
            gm_after,
            list(placeholders),
            "ReplaceConvWithIm2RowAndLinear (per-channel)",
            atol=1,
        )

    def test_im2row_reuses_the_per_channel_multiplier(self) -> None:
        """The linear must inherit the conv's per-channel multiplier and shift.

        The per-tensor path recomputes these from a scalar bias_scale; doing that
        for per-channel would flatten the vector to channel 0's value.
        """
        _, gm = self._per_channel_conv2d(out_channels=4)
        conv = gm.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_conv2d_nchw.default,
        )[0]
        conv_multiplier, conv_shift = conv.args[12], conv.args[13]

        gm_after = cast(PassResult, ReplaceConvWithIm2RowAndLinear()(gm)).graph_module

        linear = gm_after.graph.find_nodes(
            op="call_function", target=exir_ops.edge.cadence.quantized_linear.default
        )[0]
        # quantized_linear(src, weight, bias, in_zp, w_zp, multiplier, shift, ...)
        self.assertEqual(
            cast(torch.fx.Node, linear.args[5]).name,
            cast(torch.fx.Node, conv_multiplier).name,
        )
        self.assertEqual(
            cast(torch.fx.Node, linear.args[6]).name,
            cast(torch.fx.Node, conv_shift).name,
        )

    def test_linear_to_fully_connected_preserves_per_channel(self) -> None:
        """The final conv exit is linear -> fully_connected, on a batch of 1."""
        out_features, in_features = 4, 6
        src = torch.randint(-8, 8, (1, in_features), dtype=torch.int8)
        weight = torch.randint(-8, 8, (out_features, in_features), dtype=torch.int8)
        bias = torch.randint(-16, 16, (out_features,), dtype=torch.int32)
        w_zero_point = torch.zeros(out_features, dtype=torch.int32)
        out_multiplier = torch.full((out_features,), 1 << 30, dtype=torch.int32)
        out_shift = torch.zeros(out_features, dtype=torch.int32)
        placeholders = (src, weight, bias, w_zero_point, out_multiplier, out_shift)
        gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_linear.default,
            args=(
                src,
                weight,
                bias,
                0,
                w_zero_point,
                out_multiplier,
                out_shift,
                0,
                None,
            ),
        )

        gm_after = cast(
            PassResult, ReplaceLinearWithFullyConnectedOpPass()(gm)
        ).graph_module

        self.assertEqual(
            count_node(
                gm_after, exir_ops.edge.cadence.quantized_fully_connected.default
            ),
            1,
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_linear.default), 0
        )

    def _per_channel_conv1d_ncl(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        in_channels, out_channels, kernel = 3, 4, 3
        x = torch.randint(-8, 8, (1, in_channels, 6), dtype=torch.int8)
        w = torch.randint(-8, 8, (out_channels, in_channels, kernel), dtype=torch.int8)
        b = torch.randint(-16, 16, (out_channels,), dtype=torch.int32)
        w_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        # Deliberately distinct per output channel.
        b_scale = torch.tensor([0.01, 0.03, 0.005, 0.07])
        out_scale = 0.1
        multiplier, shift = quantize_tensor_multiplier(b_scale / out_scale)
        placeholders = (x, w, b, w_zero_point, b_scale, multiplier, shift)
        args = (
            x,
            w,
            b,
            (1,),
            (0,),
            (1,),
            1,
            0,
            w_zero_point,
            b_scale,
            out_scale,
            0,
            multiplier,
            shift,
        )
        return placeholders, single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv1d_ncl.default,
            args=args,
        )

    def _per_channel_depthwise_conv1d_ncl(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], torch.fx.GraphModule]:
        channels, kernel = 3, 3
        x = torch.randint(-8, 8, (1, channels, 6), dtype=torch.int8)
        w = torch.randint(-8, 8, (channels, 1, kernel), dtype=torch.int8)
        b = torch.zeros(channels, dtype=torch.int32)
        w_zero_point = torch.zeros(channels, dtype=torch.int32)
        b_scale = torch.tensor([0.01, 0.05, 0.005])
        out_scale = 0.1
        multiplier, shift = quantize_tensor_multiplier(b_scale / out_scale)
        placeholders = (x, w, b, w_zero_point, b_scale, multiplier, shift)
        args = (
            x,
            w,
            b,
            (1,),
            (0,),
            (1,),
            channels,  # depthwise
            0,
            w_zero_point,
            b_scale,
            out_scale,
            0,
            multiplier,
            shift,
        )
        return placeholders, single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_depthwise_conv1d_ncl.default,
            args=args,
        )

    def test_channel_last_preserves_per_channel_overload_conv1d(self) -> None:
        """The per-channel 1d conv has to stay on ``.default`` after NCL→NLC."""
        _, gm = self._per_channel_conv1d_ncl()
        gm_after = ReplaceConvWithChannelLastConvPass().call(gm).graph_module

        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv1d_ncl.default),
            0,
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv1d_nlc.default),
            1,
        )
        # And the scalar overload must NOT appear -- that would silently lose
        # the tensor qparams.
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv1d_nlc.per_tensor),
            0,
        )

    def test_channel_last_routes_per_channel_depthwise_to_depthwise_nlc(
        self,
    ) -> None:
        """Depthwise routing must survive alongside the per-channel overload swap.

        If the pass only looked at ``.per_tensor`` targets, a per-channel
        depthwise conv would either miss the depthwise op entirely or fall
        back to the dense NLC form.
        """
        _, gm = self._per_channel_depthwise_conv1d_ncl()
        gm_after = ReplaceConvWithChannelLastConvPass().call(gm).graph_module

        self.assertEqual(
            count_node(
                gm_after,
                exir_ops.edge.cadence.quantized_depthwise_conv1d_ncl.default,
            ),
            0,
        )
        self.assertEqual(
            count_node(
                gm_after,
                exir_ops.edge.cadence.quantized_depthwise_conv1d_nlc.default,
            ),
            1,
        )
        # The dense NLC op must not appear either.
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv1d_nlc.default),
            0,
        )
        self.assertEqual(
            count_node(
                gm_after,
                exir_ops.edge.cadence.quantized_depthwise_conv1d_nlc.per_tensor,
            ),
            0,
        )

    def test_replace_per_channel_conv2d_nchw_with_linear(self) -> None:
        """A trivial per-channel quantized conv2d collapses to quantized_linear.

        The map at replace_ops.py ~line 856 has four per-channel entries; this
        walks the 2d side of it. If the pass rebuilt multiplier/shift from a
        scalar bias_scale, the per-channel vectors would collapse.
        """
        in_channels, out_channels = 3, 4
        kh, kw = 2, 2
        x = torch.randint(-10, 10, (1, in_channels, kh, kw), dtype=torch.int8)
        w = torch.randint(-5, 5, (out_channels, in_channels, kh, kw), dtype=torch.int8)
        b = torch.zeros(out_channels, dtype=torch.int32)
        weight_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        bias_scale = torch.tensor([0.001, 0.002, 0.005, 0.01])
        out_multiplier = torch.tensor(
            [1073741824, 1181116006, 1288490188, 1395864371], dtype=torch.int32
        )
        out_shift = torch.tensor([0, -1, -2, -3], dtype=torch.int32)
        placeholders = (
            x,
            w,
            b,
            weight_zero_point,
            bias_scale,
            out_multiplier,
            out_shift,
        )
        args = (
            x,
            w,
            b,
            (1, 1),
            (0, 0),
            (1, 1),
            1,
            0,
            weight_zero_point,
            bias_scale,
            1.0,
            0,
            out_multiplier,
            out_shift,
        )
        gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv2d_nchw.default,
            args=args,
        )
        conv_nodes = gm.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_conv2d_nchw.default,
        )
        self.assertEqual(len(conv_nodes), 1)
        conv_args = conv_nodes[0].args
        wzp_name = cast(torch.fx.Node, conv_args[8]).name
        multiplier_name = cast(torch.fx.Node, conv_args[12]).name
        shift_name = cast(torch.fx.Node, conv_args[13]).name

        result = cast(PassResult, ReplaceTrivialConvWithLinear()(gm))
        self.assertTrue(result.modified)
        gm_after = result.graph_module

        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv2d_nchw.default),
            0,
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_linear.default),
            1,
        )
        linear = gm_after.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_linear.default,
        )[0]
        # Same nodes forwarded, not rebuilt from scalars.
        self.assertEqual(cast(torch.fx.Node, linear.args[4]).name, wzp_name)
        self.assertEqual(cast(torch.fx.Node, linear.args[5]).name, multiplier_name)
        self.assertEqual(cast(torch.fx.Node, linear.args[6]).name, shift_name)
        self.assertEqual(
            cast(torch.fx.Node, linear.args[5]).meta["val"].shape,
            torch.Size([out_channels]),
        )

    def test_im2row_lowers_per_channel_conv2d_nhwc_to_linear(self) -> None:
        """The im2row + linear rewrite covers the NHWC per-channel entry too.

        The map at replace_ops.py ~line 1351 includes both nchw.default and
        nhwc.default; the nhwc side would silently regress if only nchw were
        tested.
        """
        in_channels, out_channels = 3, 4
        # channel-last: [N, H, W, C]; im2row picks the same conv on nhwc.
        x = torch.randint(-8, 8, (1, 4, 4, in_channels), dtype=torch.int8)
        w = torch.randint(-8, 8, (out_channels, 3, 3, in_channels), dtype=torch.int8)
        b = torch.randint(-16, 16, (out_channels,), dtype=torch.int32)
        w_zero_point = torch.zeros(out_channels, dtype=torch.int32)
        b_scale = torch.tensor([0.01, 0.03, 0.005, 0.07])
        out_scale = 0.1
        multiplier, shift = quantize_tensor_multiplier(b_scale / out_scale)
        placeholders = (x, w, b, w_zero_point, b_scale, multiplier, shift)
        args = (
            x,
            w,
            b,
            (1, 1),
            (0, 0),
            (1, 1),
            1,
            0,
            w_zero_point,
            b_scale,
            out_scale,
            0,
            multiplier,
            shift,
        )
        gm = single_op_builder(
            placeholders=placeholders,
            op=exir_ops.edge.cadence.quantized_conv2d_nhwc.default,
            args=args,
        )
        conv_multiplier = gm.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_conv2d_nhwc.default,
        )[0].args[12]
        conv_shift = gm.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_conv2d_nhwc.default,
        )[0].args[13]

        result = cast(PassResult, ReplaceConvWithIm2RowAndLinear()(gm))
        self.assertTrue(result.modified)
        gm_after = result.graph_module

        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_conv2d_nhwc.default),
            0,
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.im2row.per_tensor), 1
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_linear.default), 1
        )
        self.assertEqual(
            count_node(gm_after, exir_ops.edge.cadence.quantized_linear.per_tensor),
            0,
        )
        linear = gm_after.graph.find_nodes(
            op="call_function",
            target=exir_ops.edge.cadence.quantized_linear.default,
        )[0]
        # The linear must reuse the conv's own multiplier/shift constants
        # rather than rebuilding scalars.
        self.assertEqual(
            cast(torch.fx.Node, linear.args[5]).name,
            cast(torch.fx.Node, conv_multiplier).name,
        )
        self.assertEqual(
            cast(torch.fx.Node, linear.args[6]).name,
            cast(torch.fx.Node, conv_shift).name,
        )


class TestReplaceMaxPool2dWithChannelLastMaxPool2dPass(unittest.TestCase):
    def test_replace_max_pool2d_nchw_with_nhwc(self) -> None:
        # Create a graph with a single quantized_max_pool2d_nchw node.
        x = torch.randint(0, 100, (1, 3, 8, 8), dtype=torch.int8)
        gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.cadence.quantized_max_pool2d_nchw.default,
            args=(x, [2, 2], [2, 2], [0, 0], [1, 1], False),
        )
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.quantized_max_pool2d_nchw.default), 1
        )
        self.assertEqual(count_node(gm, exir_ops.edge.aten.permute_copy.default), 0)

        # Deepcopy before the pass
        original = copy.deepcopy(gm)

        # Apply replacement pass.
        p = ReplaceMaxPool2dWithChannelLastMaxPool2dPass()
        result = p.call(gm)
        self.assertTrue(result.modified)
        gm_after_replacement = result.graph_module

        # Check that replacement was made.
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_max_pool2d_nhwc.default,
            ),
            1,
        )
        self.assertEqual(
            count_node(
                gm_after_replacement,
                exir_ops.edge.cadence.quantized_max_pool2d_nchw.default,
            ),
            0,
        )
        # Two permutes: one for input NCHW->NHWC, one for output NHWC->NCHW
        self.assertEqual(
            count_node(gm_after_replacement, exir_ops.edge.aten.permute_copy.default),
            2,
        )

        # Validate numerical accuracy
        validate(
            original,
            gm_after_replacement,
            (x,),
            "ReplaceMaxPool2dWithChannelLastMaxPool2dPass",
        )


class TestReplaceEmptyTensorsWithFullPass(unittest.TestCase):
    def _get_slice_empty_gm(self) -> tuple[torch.fx.GraphModule, torch.Tensor]:
        builder = GraphBuilder()
        x_input = torch.randn(4)
        x = builder.placeholder("x", x_input)
        # This is empty (numel == 0).
        slice0 = builder.call_operator(
            exir_ops.edge.aten.slice_copy.Tensor, (x, 0, 0, 0)
        )
        # Copy of x.
        slice1 = builder.call_operator(exir_ops.edge.aten.slice_copy.Tensor, (x,))
        cat = builder.call_operator(
            exir_ops.edge.aten.cat.default,
            ((slice0, slice1),),
        )
        builder.output([cat])
        return builder.get_graph_module(), x_input

    def test_empty_slice(self) -> None:
        gm, x_input = self._get_slice_empty_gm()
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
                )
            ),
            2,
        )
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.full.default
                )
            ),
            0,
        )

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)
        original_graph_module = gm
        original_nodes = list(gm.graph.nodes)
        empty_slice = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )[0]
        empty_slice.meta["replace_empty_test"] = "preserved"
        empty_slice_meta = empty_slice.meta
        unchanged_slice = gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
        )[1]
        unchanged_slice_meta = unchanged_slice.meta

        result = ReplaceEmptyTensorsWithFullPass().call(gm)
        self.assertTrue(result.modified)
        updated_gm = result.graph_module
        self.assertIs(updated_gm, original_graph_module)
        self.assertIs(unchanged_slice.meta, unchanged_slice_meta)
        self.assertIn(unchanged_slice, updated_gm.graph.nodes)
        self.assertNotIn(empty_slice, updated_gm.graph.nodes)
        full = updated_gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.full.default
        )[0]
        self.assertIsNot(full.meta, empty_slice_meta)
        self.assertEqual(full.meta, empty_slice_meta)
        self.assertEqual(full.meta["replace_empty_test"], "preserved")
        self.assertEqual(len(list(updated_gm.graph.nodes)), len(original_nodes))

        # Validate numerical accuracy
        inputs = [x_input]
        validate(gm_before, updated_gm, inputs, "ReplaceEmptyTensorsWithFullPass")

        self.assertEqual(
            len(
                updated_gm.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.slice_copy.Tensor
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                updated_gm.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.full.default
                )
            ),
            1,
        )

    @expand(
        [
            ("int", int(123)),
            ("float", float(456.0)),
        ],
    )
    @torch.no_grad()
    def test_extract_mul_argument_to_full(
        self, _: str, value: Union[int, float]
    ) -> None:
        if isinstance(value, int):
            x_input = torch.randint(0, 100, (1,), dtype=torch.int32)
        else:
            x_input = torch.randn((1,), dtype=torch.float32)

        gm = single_op_builder(
            placeholders=(x_input,),
            op=torch.ops.aten.mul.Tensor,
            args=(x_input, value),
            kwargs={},
        )

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        p = ReplaceMulTensorWithMulAndFullOpsPass()
        result = p.call(gm)
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [x_input]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceMulTensorWithMulAndFullOpsPass",
        )

        self.assertTrue(
            op_counts_match(
                graph_after_passes,
                expected_op_counts={
                    torch.ops.aten.mul.Tensor: 1,
                    torch.ops.aten.full.default: 1,
                },
            )
        )


class TestReplaceAdaptiveAvgPoolWithAtenAvgPoolPass(unittest.TestCase):
    def _get_adaptive_avg_pool_gm(
        self, input_shape: Tuple[int, int, int, int], output_shape: Tuple[int, int]
    ) -> tuple[torch.Tensor, torch.fx.GraphModule]:
        builder = GraphBuilder()
        x_input = torch.randn(*input_shape)
        x = builder.placeholder("x", x_input)
        adaptive_avg_pool2d = builder.call_operator(
            exir_ops.edge.aten._adaptive_avg_pool2d.default, (x, output_shape)
        )
        builder.output([adaptive_avg_pool2d])
        return x_input, builder.get_graph_module()

    def test_replace_adaptive_avg_pool_with_aten_avg_pool(self) -> None:
        x_input, gm = self._get_adaptive_avg_pool_gm((1, 64, 128, 128), (8, 8))
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten._adaptive_avg_pool2d.default,
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten.avg_pool2d.default,
                )
            ),
            0,
        )

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        p = ReplaceAdaptiveAvgPoolWithAtenAvgPoolPass()
        result = p.call(gm)
        self.assertTrue(result.modified)
        updated_gm = result.graph_module

        # Validate numerical accuracy
        inputs = [x_input]
        validate(
            gm_before,
            updated_gm,
            inputs,
            "ReplaceAdaptiveAvgPoolWithAtenAvgPoolPass",
        )

        self.assertEqual(
            len(
                updated_gm.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten._adaptive_avg_pool2d.default,
                )
            ),
            0,
        )
        avg_pool2d_nodes = updated_gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.avg_pool2d.default
        )
        self.assertEqual(
            len(avg_pool2d_nodes),
            1,
        )
        avg_pool2d_node = avg_pool2d_nodes[0]

        self.assertEqual(avg_pool2d_node.args[1], [16, 16])  # kernel_size is 16x16
        self.assertEqual(avg_pool2d_node.args[2], [16, 16])  # stride is 16, 16
        self.assertEqual(avg_pool2d_node.args[3], [0, 0])  # padding is 0, 0
        self.assertEqual(avg_pool2d_node.args[4], False)  # ceil_mode is False
        self.assertEqual(avg_pool2d_node.args[5], True)  # count_include_pad is True
        self.assertEqual(avg_pool2d_node.args[6], None)  # divisor_override is None

    def test_replace_adaptive_avg_pool_with_aten_avg_pool_irregular(self) -> None:
        x_input, gm = self._get_adaptive_avg_pool_gm((1, 64, 128, 128), (9, 9))
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten._adaptive_avg_pool2d.default,
                )
            ),
            1,
        )
        self.assertEqual(
            len(
                gm.graph.find_nodes(
                    op="call_function", target=exir_ops.edge.aten.avg_pool2d.default
                )
            ),
            0,
        )

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        # Shapes are not multiples of each other, so pass will not trigger
        p = ReplaceAdaptiveAvgPoolWithAtenAvgPoolPass()
        result = p.call(gm)
        self.assertFalse(result.modified)
        updated_gm = result.graph_module

        # Validate numerical accuracy (should be same since not modified)
        inputs = [x_input]
        validate(
            gm_before,
            updated_gm,
            inputs,
            "ReplaceAdaptiveAvgPoolWithAtenAvgPoolPass",
        )

        self.assertEqual(
            len(
                updated_gm.graph.find_nodes(
                    op="call_function",
                    target=exir_ops.edge.aten._adaptive_avg_pool2d.default,
                )
            ),
            1,
        )
        avg_pool2d_nodes = updated_gm.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.avg_pool2d.default
        )
        self.assertEqual(
            len(avg_pool2d_nodes),
            0,
        )


class TestReplaceAtenAvgPoolWithCadenceAvgPoolPass(unittest.TestCase):
    def _get_aten_avg_pool1d_gm(
        self, input_shape: Tuple[int, int, int], kernel_size: int
    ) -> tuple[torch.Tensor, torch.fx.GraphModule]:
        builder = GraphBuilder()
        x_input = torch.randn(*input_shape)
        x = builder.placeholder("x", x_input)
        avg_pool1d = builder.call_operator(
            exir_ops.edge.aten.avg_pool1d.default, (x, [kernel_size])
        )
        builder.output([avg_pool1d])
        return x_input, builder.get_graph_module()

    def _get_aten_avg_pool2d_gm(
        self, input_shape: Tuple[int, int, int, int], kernel_size: Tuple[int, int]
    ) -> tuple[torch.Tensor, torch.fx.GraphModule]:
        builder = GraphBuilder()
        x_input = torch.randn(*input_shape)
        x = builder.placeholder("x", x_input)
        avg_pool2d = builder.call_operator(
            exir_ops.edge.aten.avg_pool2d.default, (x, list(kernel_size))
        )
        builder.output([avg_pool2d])
        return x_input, builder.get_graph_module()

    def test_replace_aten_avg_pool1d_with_cadence(self) -> None:
        x_input, gm = self._get_aten_avg_pool1d_gm((1, 32, 64), 3)
        self.assertEqual(
            count_node(gm, exir_ops.edge.aten.avg_pool1d.default),
            1,
        )
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.avg_pool2d.default),
            0,
        )

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        p = ReplaceAtenAvgPoolWithCadenceAvgPoolPass()
        result = p.call(gm)
        self.assertTrue(result.modified)
        updated_gm = result.graph_module

        # Validate numerical accuracy
        inputs = [x_input]
        validate(
            gm_before,
            updated_gm,
            inputs,
            "ReplaceAtenAvgPoolWithCadenceAvgPoolPass",
        )

        # avg_pool1d should be replaced with view operations and avg_pool2d
        self.assertEqual(
            count_node(updated_gm, exir_ops.edge.aten.avg_pool1d.default),
            0,
        )
        self.assertEqual(
            count_node(updated_gm, exir_ops.edge.cadence.avg_pool2d.default),
            1,
        )
        # Should have view operations for reshaping
        self.assertGreater(
            count_node(updated_gm, exir_ops.edge.aten.view_copy.default),
            0,
        )

    def test_replace_aten_avg_pool2d_with_cadence(self) -> None:
        x_input, gm = self._get_aten_avg_pool2d_gm((1, 32, 64, 64), (3, 3))
        self.assertEqual(
            count_node(gm, exir_ops.edge.aten.avg_pool2d.default),
            1,
        )
        self.assertEqual(
            count_node(gm, exir_ops.edge.cadence.avg_pool2d.default),
            0,
        )

        # Deepcopy before the pass
        gm_before = copy.deepcopy(gm)

        p = ReplaceAtenAvgPoolWithCadenceAvgPoolPass()
        result = p.call(gm)
        self.assertTrue(result.modified)
        updated_gm = result.graph_module

        # Validate numerical accuracy
        inputs = [x_input]
        validate(
            gm_before,
            updated_gm,
            inputs,
            "ReplaceAtenAvgPoolWithCadenceAvgPoolPass",
        )

        # avg_pool2d should be replaced with cadence avg_pool2d
        self.assertEqual(
            count_node(updated_gm, exir_ops.edge.aten.avg_pool2d.default),
            0,
        )
        self.assertEqual(
            count_node(updated_gm, exir_ops.edge.cadence.avg_pool2d.default),
            1,
        )


class TestReplaceLinalgSvdPass(unittest.TestCase):
    @expand(
        [
            ("2x2", (2, 2)),
            ("3x3", (3, 3)),
            ("4x5", (4, 5)),
            ("10x10", (10, 10)),
        ]
    )
    @torch.no_grad()
    def test_replace_aten_linalg_svd_with_cadence_linalg_svd(
        self, _: str, shape: Tuple[int, int]
    ) -> None:
        x = torch.randn(shape, dtype=torch.float32)
        original_gm = single_op_builder(
            placeholders=(x,),
            op=exir_ops.edge.aten._linalg_svd.default,
            args=(x, False, True),
            kwargs={"driver": None},
        )

        p = ReplaceAtenLinalgSvdWithCadenceLinalgSvdPass()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Assert that the aten linalg_svd op was replaced with cadence linalg_svd op
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten._linalg_svd.default),
            0,
        )
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.cadence.linalg_svd.default),
            1,
        )

    @expand([("dtype",), ("default",)])
    @torch.no_grad()
    def test_replace_quantized_embedding(
        self,
        name: str,
    ) -> None:
        embedding = torch.ones(5, 6, dtype=torch.int8)
        indices = torch.tensor([0, 2], dtype=torch.int32)
        scales = torch.ones(5, 2, dtype=torch.float32)
        zero_points = None

        original_gm = single_op_builder(
            placeholders=(embedding, scales, indices),
            op=(
                exir_ops.edge.quantized_decomposed.embedding_byte.dtype
                if name == "dtype"
                else exir_ops.edge.quantized_decomposed.embedding_byte.default
            ),
            args=(embedding, scales, zero_points, -128, 127, indices),
            kwargs={"dtype": torch.float32} if name == "dtype" else {},
        )

        gm_before = copy.deepcopy(original_gm)
        p = ReplaceTorchQuantizedEmbeddingWithCadenceQuantizedEmbedding()
        result = cast(PassResult, p(original_gm))
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Validate numerical accuracy
        inputs = [embedding, scales, indices]
        validate(
            gm_before,
            graph_after_passes,
            inputs,
            "ReplaceTorchQuantizedEmbeddingWithCadenceQuantizedEmbedding",
        )

        self.assertEqual(
            count_node(
                graph_after_passes,
                (
                    exir_ops.edge.quantized_decomposed.embedding_byte.dtype
                    if name == "dtype"
                    else exir_ops.edge.quantized_decomposed.embedding_byte.default
                ),
            ),
            0,
        )

        self.assertEqual(
            count_node(
                graph_after_passes,
                exir_ops.edge.cadence.quantized_embedding_byte.default,
            ),
            1,
        )


class TestReplaceLogicalNotBooleanWhereWithWherePass(unittest.TestCase):
    """Tests for the ReplaceLogicalNotBooleanWhereWithWherePass."""

    def test_replace_where_with_logical_not_boolean(self) -> None:
        """Test that where(logical_not(bool_cond), x, y) is replaced with where(bool_cond, y, x)."""
        # Setup: Create a graph with where(logical_not(bool_cond), x, y)
        builder = GraphBuilder()
        bool_cond_ = torch.randn(4, 8) > 0
        x_ = torch.randn(4, 8)
        y_ = torch.randn(4, 8)

        bool_cond = builder.placeholder("bool_cond", bool_cond_)
        x = builder.placeholder("x", x_)
        y = builder.placeholder("y", y_)

        # Create logical_not node
        logical_not = builder.call_operator(
            op=exir_ops.edge.aten.logical_not.default,
            args=(bool_cond,),
        )

        # Create where node using logical_not
        where_node = builder.call_operator(
            op=exir_ops.edge.aten.where.self,
            args=(logical_not, x, y),
        )
        builder.output([where_node])
        original_gm = builder.get_graph_module()

        # Make a copy of the original graph before applying the pass
        original_gm_copy = copy.deepcopy(original_gm)

        # Execute: Apply the replacement pass
        p = ReplaceLogicalNotBooleanWhereWithWherePass()
        result = cast(PassResult, p(original_gm))

        # Assert: Verify the pass modified the graph
        self.assertTrue(result.modified)
        graph_after_passes = result.graph_module

        # Assert: Verify logical_not is removed (dead code elimination)
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.logical_not.default),
            0,
        )

        # Assert: Verify where node still exists
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.where.self),
            1,
        )

        # Assert: Verify the arguments are flipped (condition uses original bool_cond, x and y are swapped)
        where_nodes = list(
            graph_after_passes.graph.find_nodes(
                op="call_function", target=exir_ops.edge.aten.where.self
            )
        )
        for node in where_nodes:
            # First arg should be the original bool_cond (not the logical_not)
            self.assertEqual(node.args[0].name, "bool_cond")
            # Second and third args should be swapped (y, x instead of x, y)
            self.assertEqual(node.args[1].name, "y")
            self.assertEqual(node.args[2].name, "x")

        # Assert: Verify outputs match exactly by running both graphs
        validate(
            original_gm_copy,
            graph_after_passes,
            (bool_cond_, x_, y_),
            "ReplaceLogicalNotBooleanWhereWithWherePass",
        )

    def test_no_replacement_without_logical_not(self) -> None:
        """Test that the pass does NOT apply when there's no logical_not."""
        # Setup: Create a graph with where(bool_cond, x, y) without logical_not
        builder = GraphBuilder()
        bool_cond = builder.placeholder("bool_cond", torch.randn(4, 8) > 0)
        x = builder.placeholder("x", torch.randn(4, 8))
        y = builder.placeholder("y", torch.randn(4, 8))

        # Create where node directly without logical_not
        where_node = builder.call_operator(
            op=exir_ops.edge.aten.where.self,
            args=(bool_cond, x, y),
        )
        builder.output([where_node])
        original_gm = builder.get_graph_module()

        # Execute: Apply the replacement pass
        p = ReplaceLogicalNotBooleanWhereWithWherePass()
        result = cast(PassResult, p(original_gm))

        # Assert: Verify the pass did NOT modify the graph
        self.assertFalse(result.modified)
        graph_after_passes = result.graph_module

        # Assert: Verify where node still exists unchanged
        self.assertEqual(
            count_node(graph_after_passes, exir_ops.edge.aten.where.self),
            1,
        )

        for node in graph_after_passes.graph.find_nodes(
            op="call_function", target=exir_ops.edge.aten.where.self
        ):
            self.assertEqual(node.args[0].name, "bool_cond")
            self.assertEqual(node.args[1].name, "x")
            self.assertEqual(node.args[2].name, "y")
