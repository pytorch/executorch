# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import inspect
import operator
import unittest
from typing import Callable

import executorch.backends.cadence.aot.ops_registrations  # noqa: F401
import torch
from executorch.backends.cadence.aot.quantizer import quantizer as quantizer_module
from executorch.backends.cadence.aot.quantizer.patterns import (
    AddmmPattern,
    Conv1dBNReluPattern0,
    Conv1dPattern,
    Conv1dReluPattern0,
    Conv2dBNReluPattern0,
    Conv2dPattern,
    Conv2dReluPattern0,
    LinearPattern,
    MixedW8A32Conv2dPattern,
    MixedW8A32LayerNormPattern,
    MixedW8A32TransposeConv2dPattern,
    QuantizationPattern,
)
from executorch.backends.cadence.aot.quantizer.quantizer import (
    CadenceAtenQuantizer,
    CadenceDefaultQuantizer,
    CadenceFusedConvReluQuantizer,
    CadenceNopQuantizer,
    CadenceQuantizer,
    CadenceRmsNormNopQuantizer,
    CadenceW8A32MixedQuantizer,
    CadenceWakeWordQuantizer,
    CadenceWith16BitConvActivationsQuantizer,
    CadenceWith16BitLinearActivationsQuantizer,
    CadenceWith16BitMatmulActivationsQuantizer,
    CadenceWithLayerNormQuantizer,
    CadenceWithSoftmaxQuantizer,
    qconfig_A16,
    qconfig_A32W8sym_127,
    qconfig_A8W8,
    qconfig_A8W8sym,
)
from executorch.backends.test.graph_builder import GraphBuilder, single_op_builder
from executorch.exir.pass_base import NodeMetadata
from parameterized import parameterized
from torch._ops import OpOverload
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torchao.quantization.pt2e import PerChannelMinMaxObserver
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    QuantizationConfig,
)
from torchao.quantization.pt2e.quantizer.quantizer import (
    Q_ANNOTATION_KEY,
    QuantizationAnnotation,
    QuantizationSpec,
    SharedQuantizationSpec,
)

# Type alias for graph builder functions.
# These functions take a test instance and return a graph module and the target op node.
# For fused patterns (e.g., conv+relu), an optional third element specifies the node
# whose args contain the quantized inputs (e.g., conv node for conv+relu fusion).
GraphBuilderFn = Callable[
    ["QuantizerAnnotationTest"],
    tuple[torch.fx.GraphModule, torch.fx.Node]
    | tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node],
]


# Quantizers intentionally excluded from annotation testing.
# These should be explicitly justified when added.
EXCLUDED_FROM_ANNOTATION_TESTING: set[type[CadenceQuantizer]] = {
    CadenceNopQuantizer,  # No-op quantizer, doesn't annotate anything
    CadenceRmsNormNopQuantizer,  # No-op quantizer, doesn't annotate anything, preserves rms_norm from decomposition
}


# Test case definitions for quantizer annotation tests.
# Format: (name, graph_builder_fn, quantizer_instance, target_op, expected_output_qspec, expected_input_qspecs)
# Adding a new quantizer test only requires adding a tuple to this list.
# Note: Use None in expected_input_qspecs to skip comparison for that input (e.g., for DerivedQuantizationSpec).
QUANTIZER_ANNOTATION_TEST_CASES: list[
    tuple[
        str,
        GraphBuilderFn,
        CadenceQuantizer,
        OpOverload,
        QuantizationSpec,
        list[QuantizationSpec | None],
    ]
] = [
    (
        "matmul_A16",
        lambda self: self._build_matmul_graph(),
        CadenceWith16BitMatmulActivationsQuantizer(),
        torch.ops.aten.matmul.default,
        qconfig_A16.output_activation,
        # For matmul, both inputs are activations
        [qconfig_A16.input_activation, qconfig_A16.input_activation],
    ),
    (
        "linear_A16",
        lambda self: self._build_linear_graph(),
        CadenceWith16BitLinearActivationsQuantizer(),
        torch.ops.aten.linear.default,
        qconfig_A16.output_activation,
        # For linear: [input_activation, weight]
        [qconfig_A16.input_activation, qconfig_A16.weight],
    ),
    (
        "conv1d_A16",
        lambda self: self._build_conv1d_graph(),
        CadenceWith16BitConvActivationsQuantizer(),
        torch.ops.aten.conv1d.default,
        qconfig_A16.output_activation,
        # For conv1d: [input_activation, weight]
        [qconfig_A16.input_activation, qconfig_A16.weight],
    ),
    (
        "conv2d_A16",
        lambda self: self._build_conv2d_graph(),
        CadenceWith16BitConvActivationsQuantizer(),
        torch.ops.aten.conv2d.default,
        qconfig_A16.output_activation,
        # For conv2d: [input_activation, weight]
        [qconfig_A16.input_activation, qconfig_A16.weight],
    ),
    (
        "softmax_A16",
        lambda self: self._build_softmax_graph(),
        CadenceWithSoftmaxQuantizer(),
        torch.ops.aten._softmax.default,
        qconfig_A16.output_activation,
        # For softmax: only input_activation
        [qconfig_A16.input_activation],
    ),
    (
        "layer_norm_A8W8",
        lambda self: self._build_layer_norm_graph(),
        CadenceWithLayerNormQuantizer(),
        torch.ops.aten.layer_norm.default,
        qconfig_A8W8.output_activation,
        # For layer_norm: only input_activation (weights/bias are passed as others)
        [qconfig_A8W8.input_activation],
    ),
    (
        "add_A8W8",
        lambda self: self._build_add_graph(),
        CadenceWakeWordQuantizer(),
        torch.ops.aten.add.Tensor,
        qconfig_A8W8.output_activation,
        # For add: both inputs are activations
        [qconfig_A8W8.input_activation, qconfig_A8W8.input_activation],
    ),
    # CadenceDefaultQuantizer test cases
    (
        "default_matmul_A8W8",
        lambda self: self._build_matmul_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.matmul.default,
        qconfig_A8W8.output_activation,
        # For matmul: both inputs are activations
        [qconfig_A8W8.input_activation, qconfig_A8W8.input_activation],
    ),
    (
        "default_linear_A8W8",
        lambda self: self._build_linear_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.linear.default,
        qconfig_A8W8.output_activation,
        # For linear: [input_activation, weight]
        [qconfig_A8W8.input_activation, qconfig_A8W8.weight],
    ),
    (
        "default_conv1d_A8W8sym",
        lambda self: self._build_conv1d_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.conv1d.default,
        qconfig_A8W8sym.output_activation,
        # For conv1d: [input_activation, weight] with symmetric weights
        [qconfig_A8W8sym.input_activation, qconfig_A8W8sym.weight],
    ),
    (
        "default_conv2d_A8W8sym",
        lambda self: self._build_conv2d_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.conv2d.default,
        qconfig_A8W8sym.output_activation,
        # For conv2d: [input_activation, weight] with symmetric weights
        [qconfig_A8W8sym.input_activation, qconfig_A8W8sym.weight],
    ),
    (
        "default_bmm_A8W8",
        lambda self: self._build_bmm_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.bmm.default,
        qconfig_A8W8.output_activation,
        # For bmm: both inputs are activations
        [qconfig_A8W8.input_activation, qconfig_A8W8.input_activation],
    ),
    (
        "default_relu_A8W8",
        lambda self: self._build_relu_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.relu.default,
        qconfig_A8W8.output_activation,
        # For relu: only input_activation
        [qconfig_A8W8.input_activation],
    ),
    (
        "default_addmm_A8W8",
        lambda self: self._build_addmm_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.addmm.default,
        qconfig_A8W8.output_activation,
        # For addmm: [bias (DerivedQuantizationSpec), mat1, mat2]
        # Use None to skip comparison for bias since it's a DerivedQuantizationSpec
        [None, qconfig_A8W8.input_activation, qconfig_A8W8.weight],
    ),
    (
        "default_max_pool2d_A8W8",
        lambda self: self._build_max_pool2d_graph(),
        CadenceDefaultQuantizer(),
        torch.ops.aten.max_pool2d_with_indices.default,
        # Output uses SharedQuantizationSpec (shares qparams with input)
        SharedQuantizationSpec,
        # For max_pool2d: only input_activation (no weights, order-preserving op)
        [qconfig_A8W8.input_activation],
    ),
    # CadenceFusedConvReluQuantizer test cases
    (
        "fused_add_relu_A8W8",
        lambda self: self._build_add_relu_graph(),
        CadenceFusedConvReluQuantizer(),
        torch.ops.aten.relu.default,
        qconfig_A8W8.output_activation,
        # For fused add+relu: both inputs are activations from add node
        [qconfig_A8W8.input_activation, qconfig_A8W8.input_activation],
    ),
    (
        "fused_conv1d_relu_A8W8sym",
        lambda self: self._build_conv1d_relu_graph(),
        CadenceFusedConvReluQuantizer(),
        torch.ops.aten.relu.default,
        qconfig_A8W8sym.output_activation,
        # For fused conv1d+relu: [input_activation, weight] from conv1d node
        [qconfig_A8W8sym.input_activation, qconfig_A8W8sym.weight],
    ),
    (
        "fused_conv2d_relu_A8W8sym",
        lambda self: self._build_conv2d_relu_graph(),
        CadenceFusedConvReluQuantizer(),
        torch.ops.aten.relu.default,
        qconfig_A8W8sym.output_activation,
        # For fused conv2d+relu: [input_activation, weight] from conv2d node
        [qconfig_A8W8sym.input_activation, qconfig_A8W8sym.weight],
    ),
    (
        "fused_conv1d_bn_relu_A8W8sym",
        lambda self: self._build_conv1d_bn_relu_graph(),
        CadenceFusedConvReluQuantizer(),
        torch.ops.aten.relu.default,
        qconfig_A8W8sym.output_activation,
        # For fused conv1d+bn+relu: [input_activation, weight] from conv1d node
        [qconfig_A8W8sym.input_activation, qconfig_A8W8sym.weight],
    ),
]

# W8A32 test cases, checked by test_w8a32_annotation: inputs whose expected qspec
# is None must stay unannotated (fp32), unlike in QUANTIZER_ANNOTATION_TEST_CASES.
# expected_input_qspecs follows the node's all_input_nodes order.
# Format: (name, graph_builder_fn, quantizer_instance, expected_input_qspecs)
W8A32_ANNOTATION_TEST_CASES: list[
    tuple[
        str,
        GraphBuilderFn,
        CadenceQuantizer,
        list[QuantizationSpec | type[SharedQuantizationSpec] | None],
    ]
] = [
    (
        "w8a32_linear",
        lambda self: self._build_w8a32_linear_graph(),
        CadenceW8A32MixedQuantizer(),
        [None, qconfig_A32W8sym_127.weight, qconfig_A32W8sym_127.bias],
    ),
    (
        "w8a32_conv1d",
        lambda self: self._build_w8a32_conv1d_graph(),
        CadenceW8A32MixedQuantizer(),
        [None, qconfig_A32W8sym_127.weight, qconfig_A32W8sym_127.bias],
    ),
    (
        "w8a32_gru",
        lambda self: self._build_w8a32_gru_graph(),
        CadenceW8A32MixedQuantizer(),
        # [input, hx, w_ih, w_hh, b_ih, b_hh]; b_hh shares b_ih's observer
        [
            None,
            None,
            qconfig_A32W8sym_127.weight,
            qconfig_A32W8sym_127.weight,
            qconfig_A32W8sym_127.bias,
            SharedQuantizationSpec,
        ],
    ),
    (
        "w8a32_transpose_conv2d",
        lambda self: self._build_w8a32_transpose_conv2d_graph(),
        CadenceW8A32MixedQuantizer(),
        [None, qconfig_A32W8sym_127.weight, qconfig_A32W8sym_127.bias],
    ),
    (
        "w8a32_conv2d",
        lambda self: self._build_w8a32_conv2d_graph(),
        CadenceW8A32MixedQuantizer(),
        [None, qconfig_A32W8sym_127.weight, qconfig_A32W8sym_127.bias],
    ),
    (
        "w8a32_layer_norm",
        lambda self: self._build_w8a32_layer_norm_graph(),
        CadenceW8A32MixedQuantizer(),
        [None, qconfig_A32W8sym_127.weight, qconfig_A32W8sym_127.bias],
    ),
    (
        "w8a32_split_gru",
        lambda self: self._build_w8a32_split_gru_graph(),
        CadenceW8A32MixedQuantizer(),
        # [inputs, hidden] + [w_i, w_h, b_i, b_h] for each of the two splits
        [None, None]
        + [
            qconfig_A32W8sym_127.weight,
            qconfig_A32W8sym_127.weight,
            qconfig_A32W8sym_127.bias,
            qconfig_A32W8sym_127.bias,
        ]
        * 2,
    ),
]

# Derive the set of tested quantizer classes from the test cases.
# This ensures TESTED_QUANTIZER_CLASSES stays in sync with actual tests.
TESTED_QUANTIZER_CLASSES: set[type[CadenceQuantizer]] = {
    type(case[2])
    for case in [*QUANTIZER_ANNOTATION_TEST_CASES, *W8A32_ANNOTATION_TEST_CASES]
}


class QuantizerAnnotationTest(unittest.TestCase):
    """Unit tests for verifying quantizer annotations are correctly applied."""

    def _build_matmul_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a matmul operation."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(4, 8))
        y = builder.placeholder("y", torch.randn(8, 4))
        matmul = builder.call_operator(
            op=torch.ops.aten.matmul.default,
            args=(x, y),
            meta=NodeMetadata(
                {"source_fn_stack": [("matmul", torch.ops.aten.matmul.default)]}
            ),
        )
        builder.output([matmul])
        gm = builder.get_graph_module()

        matmul_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.matmul.default,
        )
        self.assertEqual(len(matmul_nodes), 1, "Should find exactly one matmul node")
        return gm, matmul_nodes[0]

    def _build_linear_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a linear operation (no bias)."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 10))
        weight = builder.placeholder("weight", torch.randn(5, 10))
        linear = builder.call_operator(
            op=torch.ops.aten.linear.default,
            args=(x, weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("linear", torch.ops.aten.linear.default)]}
            ),
        )
        builder.output([linear])
        gm = builder.get_graph_module()

        linear_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.linear.default,
        )
        self.assertEqual(len(linear_nodes), 1, "Should find exactly one linear node")
        return gm, linear_nodes[0]

    def _build_conv1d_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a conv1d operation (no bias)."""
        builder = GraphBuilder()
        # Input shape: (batch, in_channels, length)
        x = builder.placeholder("x", torch.randn(1, 3, 10))
        # Weight shape: (out_channels, in_channels, kernel_size)
        weight = builder.placeholder("weight", torch.randn(6, 3, 3))
        conv1d = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        builder.output([conv1d])
        gm = builder.get_graph_module()

        conv1d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv1d.default,
        )
        self.assertEqual(len(conv1d_nodes), 1, "Should find exactly one conv1d node")
        return gm, conv1d_nodes[0]

    def _build_conv2d_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a conv2d operation (no bias)."""
        builder = GraphBuilder()
        # Input shape: (batch, in_channels, height, width)
        x = builder.placeholder("x", torch.randn(1, 3, 8, 8))
        # Weight shape: (out_channels, in_channels, kernel_h, kernel_w)
        weight = builder.placeholder("weight", torch.randn(6, 3, 3, 3))
        conv2d = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(x, weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        builder.output([conv2d])
        gm = builder.get_graph_module()

        conv2d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv2d.default,
        )
        self.assertEqual(len(conv2d_nodes), 1, "Should find exactly one conv2d node")
        return gm, conv2d_nodes[0]

    def _build_softmax_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a softmax operation."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 10))
        softmax = builder.call_operator(
            op=torch.ops.aten._softmax.default,
            args=(x, -1, False),  # dim=-1, half_to_float=False
            meta=NodeMetadata(
                {"source_fn_stack": [("softmax", torch.ops.aten._softmax.default)]}
            ),
        )
        builder.output([softmax])
        gm = builder.get_graph_module()

        softmax_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten._softmax.default,
        )
        self.assertEqual(len(softmax_nodes), 1, "Should find exactly one softmax node")
        return gm, softmax_nodes[0]

    def _build_layer_norm_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a layer_norm operation."""
        # Input shape: (batch, features)
        x = torch.randn(1, 10)
        # normalized_shape must match the last dimension(s) of input
        normalized_shape = [10]
        gm = single_op_builder(
            placeholders=(x,),
            op=torch.ops.aten.layer_norm.default,
            args=(x, normalized_shape),
        )

        layer_norm_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.layer_norm.default,
        )
        self.assertEqual(
            len(layer_norm_nodes), 1, "Should find exactly one layer_norm node"
        )
        # Add source_fn_stack metadata required by quantizer pattern matching
        layer_norm_nodes[0].meta["source_fn_stack"] = [
            ("layer_norm", torch.ops.aten.layer_norm.default)
        ]
        return gm, layer_norm_nodes[0]

    def _build_add_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with an add operation."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 10))
        y = builder.placeholder("y", torch.randn(1, 10))
        add = builder.call_operator(
            op=torch.ops.aten.add.Tensor,
            args=(x, y),
            meta=NodeMetadata(
                {"source_fn_stack": [("add", torch.ops.aten.add.Tensor)]}
            ),
        )
        builder.output([add])
        gm = builder.get_graph_module()

        add_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.add.Tensor,
        )
        self.assertEqual(len(add_nodes), 1, "Should find exactly one add node")
        return gm, add_nodes[0]

    def _build_bmm_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a bmm (batch matrix multiply) operation."""
        builder = GraphBuilder()
        # BMM requires 3D tensors: (batch, n, m) @ (batch, m, p) -> (batch, n, p)
        x = builder.placeholder("x", torch.randn(2, 4, 8))
        y = builder.placeholder("y", torch.randn(2, 8, 4))
        bmm = builder.call_operator(
            op=torch.ops.aten.bmm.default,
            args=(x, y),
            meta=NodeMetadata(
                {"source_fn_stack": [("bmm", torch.ops.aten.bmm.default)]}
            ),
        )
        builder.output([bmm])
        gm = builder.get_graph_module()

        bmm_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.bmm.default,
        )
        self.assertEqual(len(bmm_nodes), 1, "Should find exactly one bmm node")
        return gm, bmm_nodes[0]

    def _build_relu_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with a relu operation."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 10))
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(x,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()

        relu_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.relu.default,
        )
        self.assertEqual(len(relu_nodes), 1, "Should find exactly one relu node")
        return gm, relu_nodes[0]

    def _build_addmm_graph(self) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a simple graph with an addmm operation."""
        builder = GraphBuilder()
        # addmm: bias + (mat1 @ mat2)
        # args: (bias, mat1, mat2)
        bias = builder.placeholder("bias", torch.randn(5))
        mat1 = builder.placeholder("mat1", torch.randn(1, 10))
        mat2 = builder.placeholder("mat2", torch.randn(10, 5))
        addmm = builder.call_operator(
            op=torch.ops.aten.addmm.default,
            args=(bias, mat1, mat2),
            meta=NodeMetadata(
                {"source_fn_stack": [("addmm", torch.ops.aten.addmm.default)]}
            ),
        )
        builder.output([addmm])
        gm = builder.get_graph_module()

        addmm_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.addmm.default,
        )
        self.assertEqual(len(addmm_nodes), 1, "Should find exactly one addmm node")
        return gm, addmm_nodes[0]

    def _build_max_pool2d_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node]:
        """Build a graph with max_pool2d_with_indices followed by getitem[0].

        Returns:
            A tuple of (graph_module, getitem_node, max_pool_node).
            The getitem_node is where the output annotation is placed.
            The max_pool_node is where the input annotation is placed.
        """
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 8, 8))
        max_pool = builder.call_operator(
            op=torch.ops.aten.max_pool2d_with_indices.default,
            args=(x, [2, 2], [2, 2], [0, 0], [1, 1], False),
            meta=NodeMetadata(
                {
                    "source_fn_stack": [
                        (
                            "max_pool2d_with_indices",
                            torch.ops.aten.max_pool2d_with_indices.default,
                        )
                    ]
                }
            ),
        )
        getitem = builder.call_operator(
            op=operator.getitem,
            args=(max_pool, 0),
        )
        builder.output([getitem])
        gm = builder.get_graph_module()

        max_pool_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.max_pool2d_with_indices.default,
        )
        self.assertEqual(len(max_pool_nodes), 1)
        getitem_nodes = gm.graph.find_nodes(
            op="call_function",
            target=operator.getitem,
        )
        self.assertEqual(len(getitem_nodes), 1)
        return gm, getitem_nodes[0], max_pool_nodes[0]

    def _build_add_relu_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node]:
        """Build a graph with an add followed by relu (fused pattern).

        Returns:
            A tuple of (graph_module, relu_node, add_node).
            The relu_node is the target node where the annotation is placed.
            The add_node is the input source node whose args contain the quantized inputs.
        """
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 10))
        y = builder.placeholder("y", torch.randn(1, 10))
        add = builder.call_operator(
            op=torch.ops.aten.add.Tensor,
            args=(x, y),
            meta=NodeMetadata(
                {"source_fn_stack": [("add", torch.ops.aten.add.Tensor)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(add,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()

        relu_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.relu.default,
        )
        self.assertEqual(len(relu_nodes), 1, "Should find exactly one relu node")

        add_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.add.Tensor,
        )
        self.assertEqual(len(add_nodes), 1, "Should find exactly one add node")

        return gm, relu_nodes[0], add_nodes[0]

    def _build_conv2d_relu_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node]:
        """Build a graph with a conv2d followed by relu (fused pattern).

        Returns:
            A tuple of (graph_module, relu_node, conv_node).
            The relu_node is the target node where the annotation is placed.
            The conv_node is the input source node whose args contain the quantized inputs.
        """
        builder = GraphBuilder()
        # Input shape: (batch, in_channels, height, width)
        x = builder.placeholder("x", torch.randn(1, 3, 8, 8))
        # Weight shape: (out_channels, in_channels, kernel_h, kernel_w)
        weight = builder.placeholder("weight", torch.randn(6, 3, 3, 3))
        conv2d = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(x, weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(conv2d,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()

        relu_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.relu.default,
        )
        self.assertEqual(len(relu_nodes), 1, "Should find exactly one relu node")

        conv2d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv2d.default,
        )
        self.assertEqual(len(conv2d_nodes), 1, "Should find exactly one conv2d node")

        return gm, relu_nodes[0], conv2d_nodes[0]

    def _build_w8a32_conv1d_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with conv1d(input, weight, bias) for the W8A32 pattern.

        The MixedW8A32ConvPattern requires exactly 3 args (input, weight, bias),
        no kwargs, weight shape with channels multiple of 4 and kernel_size==3,
        and input length equal to the kernel size (3).
        """
        builder = GraphBuilder()
        # Input shape: (batch, in_channels, length) = (1, 4, 3) — channels and length match constraints.
        x = builder.placeholder("x", torch.randn(1, 4, 3))
        # Weight shape: (out_channels, in_channels, kernel_size) = (8, 4, 3).
        weight = builder.placeholder("weight", torch.randn(8, 4, 3))
        bias = builder.placeholder("bias", torch.randn(8))
        conv1d = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        builder.output([conv1d])
        gm = builder.get_graph_module()

        conv1d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv1d.default,
        )
        self.assertEqual(len(conv1d_nodes), 1, "Should find exactly one conv1d node")
        return gm, conv1d_nodes[0]

    def _build_w8a32_linear_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with linear(input, weight, bias) for the W8A32 pattern."""
        builder = GraphBuilder()
        # MixedW8A32LinearPattern needs a single-row input with features % 4 == 0.
        x = builder.placeholder("x", torch.randn(1, 8))
        weight = builder.placeholder("weight", torch.randn(4, 8))
        bias = builder.placeholder("bias", torch.randn(4))
        linear = builder.call_operator(
            op=torch.ops.aten.linear.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("linear", torch.ops.aten.linear.default)]}
            ),
        )
        builder.output([linear])
        gm = builder.get_graph_module()

        linear_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.linear.default,
        )
        self.assertEqual(len(linear_nodes), 1, "Should find exactly one linear node")
        return gm, linear_nodes[0]

    def _build_w8a32_gru_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with a single-layer, batch-first gru for the W8A32 pattern."""
        builder = GraphBuilder()
        # MixedW8A32GruPattern needs input and hidden sizes % 4 == 0.
        input_size, hidden_size = 8, 4
        x = builder.placeholder("x", torch.randn(1, 1, input_size))
        hx = builder.placeholder("hx", torch.randn(1, 1, hidden_size))
        params = [
            builder.placeholder("w_ih", torch.randn(3 * hidden_size, input_size)),
            builder.placeholder("w_hh", torch.randn(3 * hidden_size, hidden_size)),
            builder.placeholder("b_ih", torch.randn(3 * hidden_size)),
            builder.placeholder("b_hh", torch.randn(3 * hidden_size)),
        ]
        gru = builder.call_operator(
            op=torch.ops.aten.gru.input,
            # (input, hx, params, has_biases, num_layers, dropout, train,
            #  bidirectional, batch_first)
            args=(x, hx, params, True, 1, 0.0, False, False, True),
            meta=NodeMetadata({"source_fn_stack": [("gru", torch.ops.aten.gru.input)]}),
        )
        output = builder.call_operator(op=operator.getitem, args=(gru, 0))
        builder.output([output])
        gm = builder.get_graph_module()

        gru_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.gru.input,
        )
        self.assertEqual(len(gru_nodes), 1, "Should find exactly one gru node")
        return gm, gru_nodes[0]

    def _build_w8a32_transpose_conv2d_graph(
        self,
        x_shape: tuple[int, ...] = (1, 4, 1, 8),
        weight_shape: tuple[int, ...] = (4, 8, 1, 3),
        with_bias: bool = True,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with conv_transpose2d(input, weight, bias, stride)."""
        builder = GraphBuilder()
        # MixedW8A32TransposeConv2dPattern needs a [1, C, 1, W] input,
        # channels % 4 == 0, kH == 1 and H stride 1.
        x = builder.placeholder("x", torch.randn(x_shape))
        # Weight shape: (in_channels, out_channels, kH, kW)
        weight = builder.placeholder("weight", torch.randn(weight_shape))
        bias = (
            builder.placeholder("bias", torch.randn(weight_shape[1]))
            if with_bias
            else None
        )
        transpose_conv2d = builder.call_operator(
            op=torch.ops.aten.conv_transpose2d.input,
            args=(x, weight, bias, [1, 2]),
            meta=NodeMetadata(
                {
                    "source_fn_stack": [
                        ("conv_transpose2d", torch.ops.aten.conv_transpose2d.input)
                    ]
                }
            ),
        )
        builder.output([transpose_conv2d])
        gm = builder.get_graph_module()

        transpose_conv2d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv_transpose2d.input,
        )
        self.assertEqual(
            len(transpose_conv2d_nodes),
            1,
            "Should find exactly one conv_transpose2d node",
        )
        return gm, transpose_conv2d_nodes[0]

    def _assert_w8a32_leaves_fp32(
        self, gm: torch.fx.GraphModule, node: torch.fx.Node
    ) -> None:
        for n in gm.graph.nodes:
            if isinstance(n.meta.get("val"), torch.Tensor):
                n.meta["tensor_meta"] = _extract_tensor_metadata(n.meta["val"])
        CadenceW8A32MixedQuantizer().annotate(gm)
        self.assertNotIn(Q_ANNOTATION_KEY, node.meta)

    @parameterized.expand(
        [
            ("ic_not_aligned", (1, 6, 1, 8), (6, 8, 1, 3)),
            ("batch_2", (2, 4, 1, 8), (4, 8, 1, 3)),
            ("height_2", (1, 4, 2, 8), (4, 8, 1, 3)),
        ]
    )
    def test_w8a32_transpose_conv2d_unsupported_shape_stays_fp32(
        self, name: str, x_shape: tuple[int, ...], weight_shape: tuple[int, ...]
    ) -> None:
        self._assert_w8a32_leaves_fp32(
            *self._build_w8a32_transpose_conv2d_graph(x_shape, weight_shape)
        )

    def test_w8a32_transpose_conv2d_without_bias_stays_fp32(self) -> None:
        self._assert_w8a32_leaves_fp32(
            *self._build_w8a32_transpose_conv2d_graph(with_bias=False)
        )

    def test_w8a32_transpose_conv2d_without_tensor_meta_stays_fp32(self) -> None:
        gm, node = self._build_w8a32_transpose_conv2d_graph()
        CadenceW8A32MixedQuantizer().annotate(gm)
        self.assertNotIn(Q_ANNOTATION_KEY, node.meta)

    def _build_w8a32_conv2d_graph(
        self,
        x_shape: tuple[int, ...] = (1, 4, 1, 8),
        weight_shape: tuple[int, ...] = (8, 4, 1, 3),
        with_bias: bool = True,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with conv2d(input, weight, bias, stride)."""
        builder = GraphBuilder()
        # MixedW8A32Conv2dPattern needs a [1, C, 1, W] input, channels % 4 == 0,
        # kH == 1 and H stride 1.
        x = builder.placeholder("x", torch.randn(x_shape))
        # Weight shape: (out_channels, in_channels, kH, kW)
        weight = builder.placeholder("weight", torch.randn(weight_shape))
        bias = (
            builder.placeholder("bias", torch.randn(weight_shape[0]))
            if with_bias
            else None
        )
        conv2d = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(x, weight, bias, [1, 2]),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        builder.output([conv2d])
        gm = builder.get_graph_module()

        conv2d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv2d.default,
        )
        self.assertEqual(len(conv2d_nodes), 1, "Should find exactly one conv2d node")
        return gm, conv2d_nodes[0]

    @parameterized.expand(
        [
            ("ic_not_aligned", (1, 6, 1, 8), (8, 6, 1, 3)),
            ("oc_not_aligned", (1, 4, 1, 8), (6, 4, 1, 3)),
            ("batch_2", (2, 4, 1, 8), (8, 4, 1, 3)),
            ("height_2", (1, 4, 2, 8), (8, 4, 1, 3)),
        ]
    )
    def test_w8a32_conv2d_unsupported_shape_stays_fp32(
        self, name: str, x_shape: tuple[int, ...], weight_shape: tuple[int, ...]
    ) -> None:
        self._assert_w8a32_leaves_fp32(
            *self._build_w8a32_conv2d_graph(x_shape, weight_shape)
        )

    def test_w8a32_conv2d_without_bias_stays_fp32(self) -> None:
        self._assert_w8a32_leaves_fp32(*self._build_w8a32_conv2d_graph(with_bias=False))

    def test_w8a32_conv2d_without_tensor_meta_stays_fp32(self) -> None:
        gm, node = self._build_w8a32_conv2d_graph()
        CadenceW8A32MixedQuantizer().annotate(gm)
        self.assertNotIn(Q_ANNOTATION_KEY, node.meta)

    def _build_w8a32_layer_norm_graph(
        self, features: int = 8, kwargs: dict[str, float] | None = None
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with layer_norm(input, [features], weight, bias)."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, features))
        weight = builder.placeholder("weight", torch.randn(features))
        bias = builder.placeholder("bias", torch.randn(features))
        layer_norm = builder.call_operator(
            op=torch.ops.aten.layer_norm.default,
            args=(x, [features], weight, bias),
            kwargs=kwargs,
            meta=NodeMetadata(
                {"source_fn_stack": [("layer_norm", torch.ops.aten.layer_norm.default)]}
            ),
        )
        builder.output([layer_norm])
        gm = builder.get_graph_module()

        layer_norm_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.layer_norm.default,
        )
        self.assertEqual(
            len(layer_norm_nodes), 1, "Should find exactly one layer_norm node"
        )
        return gm, layer_norm_nodes[0]

    def test_w8a32_layer_norm_unaligned_features_stays_fp32(self) -> None:
        self._assert_w8a32_leaves_fp32(*self._build_w8a32_layer_norm_graph(6))

    def test_w8a32_layer_norm_eps_kwarg_stays_fp32(self) -> None:
        self._assert_w8a32_leaves_fp32(
            *self._build_w8a32_layer_norm_graph(kwargs={"eps": 1e-3})
        )

    def _build_w8a32_split_gru_graph(
        self,
        x_shape: tuple[int, ...] = (1, 1, 8),
        hidden_size: int = 8,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        """Build a graph with a two-split cadence::split_gru."""
        builder = GraphBuilder()
        # By default each split is a gru with 4 input features and 4 hidden
        # units.
        x = builder.placeholder("x", torch.randn(x_shape))
        hidden = builder.placeholder("hidden", torch.randn(1, 1, hidden_size))
        split_in, split_hidden = x_shape[-1] // 2, hidden_size // 2
        params = [
            builder.placeholder(f"{name}_{split}", torch.randn(shape))
            for split in range(2)
            for name, shape in (
                ("w_i", (3 * split_hidden, split_in)),
                ("w_h", (3 * split_hidden, split_hidden)),
                ("b_i", (3 * split_hidden,)),
                ("b_h", (3 * split_hidden,)),
            )
        ]
        split_gru = builder.call_operator(
            op=torch.ops.cadence.split_gru.default,
            args=(x, hidden, *params),
            meta=NodeMetadata(
                {
                    "source_fn_stack": [
                        ("split_gru", torch.ops.cadence.split_gru.default)
                    ]
                }
            ),
        )
        builder.output([split_gru])
        gm = builder.get_graph_module()

        split_gru_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.cadence.split_gru.default,
        )
        self.assertEqual(
            len(split_gru_nodes), 1, "Should find exactly one split_gru node"
        )
        return gm, split_gru_nodes[0]

    @parameterized.expand(
        [
            ("seq_2", (1, 2, 8), 8),
            ("split_input_not_aligned", (1, 1, 12), 8),
            ("split_hidden_not_aligned", (1, 1, 8), 12),
        ]
    )
    def test_w8a32_split_gru_unsupported_shape_stays_fp32(
        self, name: str, x_shape: tuple[int, ...], hidden_size: int
    ) -> None:
        self._assert_w8a32_leaves_fp32(
            *self._build_w8a32_split_gru_graph(x_shape, hidden_size)
        )

    def _build_conv1d_relu_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node]:
        """Build a graph with a conv1d followed by relu (fused pattern).

        Returns:
            A tuple of (graph_module, relu_node, conv_node).
            The relu_node is the target node where the annotation is placed.
            The conv_node is the input source node whose args contain the quantized inputs.
        """
        builder = GraphBuilder()
        # Input shape: (batch, in_channels, length)
        x = builder.placeholder("x", torch.randn(1, 3, 10))
        # Weight shape: (out_channels, in_channels, kernel_size)
        weight = builder.placeholder("weight", torch.randn(6, 3, 3))
        conv1d = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(conv1d,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()

        relu_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.relu.default,
        )
        self.assertEqual(len(relu_nodes), 1, "Should find exactly one relu node")

        conv1d_nodes = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.aten.conv1d.default,
        )
        self.assertEqual(len(conv1d_nodes), 1, "Should find exactly one conv1d node")

        return gm, relu_nodes[0], conv1d_nodes[0]

    def _build_conv1d_bn_relu_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, torch.fx.Node]:
        """Build a graph with conv1d + batch_norm + relu (3-op fused pattern)."""
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 10))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3))
        bn_weight = builder.placeholder("bn_weight", torch.randn(6))
        bn_bias = builder.placeholder("bn_bias", torch.randn(6))
        bn_running_mean = builder.placeholder("bn_running_mean", torch.randn(6))
        bn_running_var = builder.placeholder(
            "bn_running_var", torch.abs(torch.randn(6))
        )
        conv1d = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        batch_norm = builder.call_operator(
            op=torch.ops.aten.batch_norm.default,
            args=(
                conv1d,
                bn_weight,
                bn_bias,
                bn_running_mean,
                bn_running_var,
                False,
                0.1,
                1e-5,
                False,
            ),
            meta=NodeMetadata(
                {"source_fn_stack": [("batch_norm", torch.ops.aten.batch_norm.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(batch_norm,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()

        relu_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.relu.default
        )
        self.assertEqual(len(relu_nodes), 1)
        conv1d_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv1d.default
        )
        self.assertEqual(len(conv1d_nodes), 1)

        return gm, relu_nodes[0], conv1d_nodes[0]

    @parameterized.expand(QUANTIZER_ANNOTATION_TEST_CASES)
    def test_quantizer_annotation(
        self,
        name: str,
        graph_builder_fn: GraphBuilderFn,
        quantizer: CadenceQuantizer,
        target: OpOverload,
        expected_output_qspec: QuantizationSpec,
        expected_input_qspecs: list[QuantizationSpec | None],
    ) -> None:
        """Parameterized test for quantizer annotations."""
        result = graph_builder_fn(self)
        # Handle both 2-element and 3-element returns from graph builders.
        # For fused patterns, the 3rd element specifies the node whose args
        # contain the quantized inputs (e.g., conv node for conv+relu fusion).
        if len(result) == 3:
            gm = result[0]
            output_node = result[1]
            input_source_node = result[2]
        else:
            gm = result[0]
            output_node = result[1]
            input_source_node = output_node

        quantizer.annotate(gm)

        # Verify output annotation (always on the output node)
        output_annotation: QuantizationAnnotation = output_node.meta[Q_ANNOTATION_KEY]
        self.assertTrue(output_annotation._annotated)
        if isinstance(expected_output_qspec, type) and issubclass(
            expected_output_qspec, SharedQuantizationSpec
        ):
            # For order-preserving ops like max_pool2d, verify output uses SharedQuantizationSpec
            self.assertIsInstance(output_annotation.output_qspec, expected_output_qspec)
        else:
            self.assertEqual(output_annotation.output_qspec, expected_output_qspec)

        # Verify input annotations (on the input source node, which may differ for fused patterns)
        input_annotation: QuantizationAnnotation = input_source_node.meta[
            Q_ANNOTATION_KEY
        ]
        self.assertEqual(
            len(input_annotation.input_qspec_map), len(expected_input_qspecs)
        )
        for input_node, input_qspec in input_annotation.input_qspec_map.items():
            # Find the index of this input node in the input source node's args
            arg_index = None
            args = input_source_node.args
            assert isinstance(args, tuple)
            for i, arg in enumerate(args):
                if arg is input_node:
                    arg_index = i
                    break
            self.assertIsNotNone(
                arg_index,
                f"Input node {input_node} not found in input_source_node.args",
            )
            # Skip comparison if expected qspec is None (e.g., for DerivedQuantizationSpec)
            if expected_input_qspecs[arg_index] is not None:
                self.assertEqual(
                    input_qspec,
                    expected_input_qspecs[arg_index],
                    f"Input qspec mismatch at arg index {arg_index}",
                )

    def test_all_quantizers_have_annotation_tests(self) -> None:
        """Ensure every CadenceQuantizer subclass is either tested or explicitly excluded."""
        # Get all CadenceQuantizer subclasses defined in the quantizer module
        all_quantizers: set[type[CadenceQuantizer]] = set()
        for _, obj in inspect.getmembers(quantizer_module, inspect.isclass):
            if (
                issubclass(obj, CadenceQuantizer)
                and obj is not CadenceQuantizer
                and obj.__module__ == quantizer_module.__name__
            ):
                all_quantizers.add(obj)

        # Check for missing tests
        untested = (
            all_quantizers - TESTED_QUANTIZER_CLASSES - EXCLUDED_FROM_ANNOTATION_TESTING
        )
        if untested:
            untested_names = sorted(cls.__name__ for cls in untested)
            self.fail(
                f"The following CadenceQuantizer subclasses are not tested in "
                f"test_quantizer_annotation and not in EXCLUDED_FROM_ANNOTATION_TESTING: "
                f"{untested_names}. Please add test cases or explicitly exclude them."
            )

    @parameterized.expand(W8A32_ANNOTATION_TEST_CASES)
    def test_w8a32_annotation(
        self,
        name: str,
        graph_builder_fn: GraphBuilderFn,
        quantizer: CadenceQuantizer,
        expected_input_qspecs: list[
            QuantizationSpec | type[SharedQuantizationSpec] | None
        ],
    ) -> None:
        """W8A32 annotates only weights and biases; activations stay fp32."""
        gm, node = graph_builder_fn(self)[:2]
        # The W8A32 patterns check shapes in tensor_meta, which GraphBuilder
        # does not set.
        for n in gm.graph.nodes:
            if isinstance(n.meta.get("val"), torch.Tensor):
                n.meta["tensor_meta"] = _extract_tensor_metadata(n.meta["val"])
        quantizer.annotate(gm)

        annotation: QuantizationAnnotation = node.meta[Q_ANNOTATION_KEY]
        self.assertIsNone(annotation.output_qspec)
        expected = {
            arg: qspec
            for arg, qspec in zip(node.all_input_nodes, expected_input_qspecs)
            if qspec is not None
        }
        self.assertEqual(annotation.input_qspec_map.keys(), expected.keys())
        for arg, qspec in expected.items():
            if isinstance(qspec, type):
                self.assertIsInstance(annotation.input_qspec_map[arg], qspec)
            else:
                self.assertEqual(annotation.input_qspec_map[arg], qspec)

    def test_w8a32_weight_range_is_symmetric(self) -> None:
        qspec = qconfig_A32W8sym_127.weight
        assert qspec is not None
        observer = qspec.observer_or_fake_quant_ctr(
            dtype=qspec.dtype,
            qscheme=qspec.qscheme,
            quant_min=qspec.quant_min,
            quant_max=qspec.quant_max,
        )
        weight = torch.tensor([-1.0, 1.0])
        observer(weight)
        scale, zero_point = observer.calculate_qparams()
        # The [-127, 127] scale, max / 127, represents both extremes exactly.
        torch.testing.assert_close(
            torch.fake_quantize_per_tensor_affine(
                weight,
                scale.item(),
                int(zero_point.item()),
                qspec.quant_min,
                qspec.quant_max,
            ),
            weight,
        )


class QuantizerOpsPreserveTest(unittest.TestCase):
    def test_mixed_w8a32_ops_to_preserve(self) -> None:
        q = CadenceW8A32MixedQuantizer()
        actual = q.get_ops_to_preserve_from_decomposition()
        expected = [
            torch.ops.aten.linear.default,
            torch.ops.aten.conv1d.default,
            torch.ops.aten.gru.input,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.conv2d.default,
            torch.ops.aten.layer_norm.default,
            torch.ops.cadence.split_gru.default,
        ]
        self.assertCountEqual(actual, expected)

    def test_default_quantizer_ops_to_preserve(self) -> None:
        q = CadenceDefaultQuantizer()
        actual = q.get_ops_to_preserve_from_decomposition()
        expected = [
            torch.ops.aten.addmm.default,
            torch.ops.aten.bmm.default,
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv2d.default,
            torch.ops.aten.linear.default,
            torch.ops.aten.matmul.default,
            torch.ops.aten.max_pool2d_with_indices.default,
            torch.ops.aten.max_pool2d.default,
            torch.ops.aten.relu.default,
            torch.ops.aten.relu_.default,
        ]
        self.assertCountEqual(actual, expected)

    def test_nested_quantizer_ops_to_preserve(self) -> None:
        # Setup: Create a nested CadenceQuantizer-like structure by composing
        # - CadenceW8A32MixedQuantizer (which preserves linear, conv1d, gru.input)
        # - A CadenceAtenQuantizer with AddmmPattern (which preserves addmm)
        nested = CadenceDefaultQuantizer(
            quantizers=[
                CadenceW8A32MixedQuantizer(),
                CadenceAtenQuantizer(AddmmPattern(), qconfig_A8W8),
            ]
        )

        # Execute
        actual = nested.get_ops_to_preserve_from_decomposition()

        # Assert: union of both sets without duplicates
        expected = [
            torch.ops.aten.linear.default,
            torch.ops.aten.conv1d.default,
            torch.ops.aten.gru.input,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.conv2d.default,
            torch.ops.aten.layer_norm.default,
            torch.ops.cadence.split_gru.default,
            torch.ops.aten.addmm.default,
        ]
        self.assertCountEqual(actual, expected)

    def test_rms_norm_nop_quantizer_ops_to_preserve(self) -> None:
        q = CadenceRmsNormNopQuantizer()
        actual = q.get_ops_to_preserve_from_decomposition()
        expected = [
            torch.ops.aten.rms_norm.default,
        ]
        self.assertCountEqual(actual, expected)


class ConvBNReluFusionTest(unittest.TestCase):
    """Tests for ConvBNReluBasePattern.fuse() correctness.

    A BatchNorm sitting between conv and relu must be folded by an upstream
    float-level pass (torchao prepare_pt2e for PTQ, FuseQATConvBN for QAT)
    before quantizer fusion runs. If a real batch_norm survives to fuse(),
    folding it into the already-quantized conv is not supported here, so fuse()
    must decline rather than silently drop the BatchNorm affine (which would
    corrupt numerics).
    """

    def _build_dq_conv_bn_relu_q_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        builder = GraphBuilder()
        x_q = builder.placeholder(
            "x_q", torch.randint(-128, 127, (1, 3, 8, 8), dtype=torch.int8)
        )
        w_q = builder.placeholder(
            "w_q", torch.randint(-127, 127, (6, 3, 3, 3), dtype=torch.int8)
        )
        bn_weight = builder.placeholder("bn_weight", torch.randn(6))
        bn_bias = builder.placeholder("bn_bias", torch.randn(6))
        bn_mean = builder.placeholder("bn_mean", torch.randn(6))
        bn_var = builder.placeholder("bn_var", torch.rand(6) + 1.0)

        dq_input = builder.call_operator(
            op=torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            args=(x_q, 0.1, 0, -128, 127, torch.int8),
        )
        dq_weight = builder.call_operator(
            op=torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            args=(w_q, 0.05, 0, -127, 127, torch.int8),
        )
        conv = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(dq_input, dq_weight),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        bn = builder.call_operator(
            op=torch.ops.aten.batch_norm.default,
            args=(conv, bn_weight, bn_bias, bn_mean, bn_var, False, 0.1, 1e-5, True),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(bn,),
        )
        # out_zero_point == -128 keeps check_out_zero_point_is_min_range happy so
        # fuse() would proceed to fuse_conv if it did not bail on the BatchNorm.
        q = builder.call_operator(
            op=torch.ops.quantized_decomposed.quantize_per_tensor.default,
            args=(relu, 0.2, -128, -128, 127, torch.int8),
        )
        builder.output([q])
        gm = builder.get_graph_module()

        conv_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv2d.default
        )
        self.assertEqual(len(conv_nodes), 1, "Should find exactly one conv2d node")
        return gm, conv_nodes[0]

    def test_fuse_declines_when_batchnorm_present(self) -> None:
        gm, conv_node = self._build_dq_conv_bn_relu_q_graph()

        result = Conv2dBNReluPattern0().fuse(gm, conv_node)

        # A real BatchNorm survived to fusion time: fuse() must decline rather
        # than fold it away into a quantized conv.
        self.assertIsNone(result)
        bn_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.batch_norm.default
        )
        self.assertEqual(len(bn_nodes), 1, "BatchNorm must not be dropped")
        fused_nodes = [
            n
            for n in gm.graph.nodes
            if n.op == "call_function" and "quantized_conv" in str(n.target)
        ]
        self.assertEqual(
            len(fused_nodes), 0, "conv must not be fused while BatchNorm is present"
        )


class MixedW8A32FuseTest(unittest.TestCase):
    """QuantFusionPass calls fuse() for every anchor op, so fuse() rechecks support."""

    def _build(
        self,
        op: OpOverload,
        x_shape: tuple[int, ...],
        w_shape: tuple[int, ...],
        b_shape: tuple[int, ...],
        make_args: Callable[..., tuple[object, ...]],
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        dequantize = torch.ops.quantized_decomposed.dequantize_per_tensor.default
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(x_shape))
        w_q = builder.placeholder(
            "w_q", torch.randint(-127, 127, w_shape, dtype=torch.int8)
        )
        b_q = builder.placeholder(
            "b_q", torch.randint(-127, 127, b_shape, dtype=torch.int8)
        )
        dq_weight = builder.call_operator(
            op=dequantize, args=(w_q, 0.05, 0, -127, 127, torch.int8)
        )
        dq_bias = builder.call_operator(
            op=dequantize, args=(b_q, 0.1, 0, -127, 127, torch.int8)
        )
        builder.output(
            [builder.call_operator(op=op, args=make_args(x, dq_weight, dq_bias))]
        )
        gm = builder.get_graph_module()
        for n in gm.graph.nodes:
            if isinstance(n.meta.get("val"), torch.Tensor):
                n.meta["tensor_meta"] = _extract_tensor_metadata(n.meta["val"])
        (node,) = gm.graph.find_nodes(op="call_function", target=op)
        return gm, node

    @parameterized.expand([("default", (), 1), ("explicit", ([1, 2],), 2)])
    def test_transpose_conv2d_fuse_reads_width_stride(
        self, name: str, stride_args: tuple[list[int], ...], expected_stride_w: int
    ) -> None:
        gm, node = self._build(
            torch.ops.aten.conv_transpose2d.input,
            (1, 4, 1, 8),
            (4, 8, 1, 3),
            (8,),
            lambda x, w, b: (x, w, b, *stride_args),
        )

        MixedW8A32TransposeConv2dPattern().fuse(gm, node)

        (fused,) = gm.graph.find_nodes(
            op="call_function",
            target=torch.ops.cadence.quantized_w8a32_transpose_conv2d.default,
        )
        self.assertEqual(fused.args[-1], expected_stride_w)

    @parameterized.expand(
        [
            (
                "transpose_conv2d",
                MixedW8A32TransposeConv2dPattern(),
                torch.ops.aten.conv_transpose2d.input,
                (1, 4, 1, 8),
                (4, 8, 1, 3),
                (8,),
                lambda x, w, b: (x, w, b, [1, 2]),
                True,
            ),
            (
                "transpose_conv2d_output_padding",
                MixedW8A32TransposeConv2dPattern(),
                torch.ops.aten.conv_transpose2d.input,
                (1, 4, 1, 8),
                (4, 8, 1, 3),
                (8,),
                lambda x, w, b: (x, w, b, [1, 2], [0, 0], [0, 1]),
                False,
            ),
            (
                "conv2d",
                MixedW8A32Conv2dPattern(),
                torch.ops.aten.conv2d.default,
                (1, 4, 1, 8),
                (8, 4, 1, 3),
                (8,),
                lambda x, w, b: (x, w, b, [1, 2]),
                True,
            ),
            (
                "conv2d_padding",
                MixedW8A32Conv2dPattern(),
                torch.ops.aten.conv2d.default,
                (1, 4, 1, 8),
                (8, 4, 1, 3),
                (8,),
                lambda x, w, b: (x, w, b, [1, 2], [0, 1]),
                False,
            ),
            (
                "layer_norm",
                MixedW8A32LayerNormPattern(),
                torch.ops.aten.layer_norm.default,
                (1, 4, 8),
                (8,),
                (8,),
                lambda x, w, b: (x, [8], w, b, 1e-5),
                True,
            ),
            (
                "layer_norm_eps",
                MixedW8A32LayerNormPattern(),
                torch.ops.aten.layer_norm.default,
                (1, 4, 8),
                (8,),
                (8,),
                lambda x, w, b: (x, [8], w, b, 1e-3),
                False,
            ),
        ]
    )
    def test_fuse_rechecks_support(
        self,
        name: str,
        pattern: QuantizationPattern,
        op: OpOverload,
        x_shape: tuple[int, ...],
        w_shape: tuple[int, ...],
        b_shape: tuple[int, ...],
        make_args: Callable[..., tuple[object, ...]],
        expected_fused: bool,
    ) -> None:
        gm, node = self._build(op, x_shape, w_shape, b_shape, make_args)

        fused = pattern.fuse(gm, node)

        self.assertEqual(fused is not None, expected_fused)


PER_CHANNEL_WEIGHT_QSPEC: QuantizationSpec = QuantizationSpec(
    dtype=torch.int8,
    quant_min=-128,
    quant_max=127,
    qscheme=torch.per_channel_symmetric,
    ch_axis=0,
    is_dynamic=False,
    observer_or_fake_quant_ctr=PerChannelMinMaxObserver,
)


class DerivedBiasSpecGranularityTest(unittest.TestCase):
    """The derived bias spec has to follow the weight spec's granularity.

    Patterns hardcode the bias ``DerivedQuantizationSpec`` as per-tensor because
    they cannot see the quantization config. With a per-channel weight the derived
    bias scale is a vector, and convert_pt2e's per-tensor branch calls float() on
    it. The quantizer holds both specs, so it is what reconciles them.
    """

    def _build_conv1d_with_bias_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 10))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3))
        bias = builder.placeholder("bias", torch.randn(6))
        conv1d = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        builder.output([conv1d])
        gm = builder.get_graph_module()
        conv_nodes = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv1d.default
        )
        self.assertEqual(len(conv_nodes), 1)
        return gm, conv_nodes[0]

    def _annotate_and_get_bias_spec(
        self, weight_qspec: QuantizationSpec
    ) -> DerivedQuantizationSpec:
        gm, conv_node = self._build_conv1d_with_bias_graph()
        config = QuantizationConfig(
            qconfig_A8W8sym.input_activation,
            qconfig_A8W8sym.output_activation,
            weight_qspec,
            None,
        )
        CadenceAtenQuantizer(Conv1dPattern(), config).annotate(gm)

        annotation = conv_node.meta[Q_ANNOTATION_KEY]
        bias_spec = annotation.input_qspec_map[conv_node.args[2]]
        self.assertIsInstance(bias_spec, DerivedQuantizationSpec)
        return bias_spec

    def test_per_channel_weight_makes_bias_spec_per_channel(self) -> None:
        bias_spec = self._annotate_and_get_bias_spec(PER_CHANNEL_WEIGHT_QSPEC)

        self.assertEqual(bias_spec.qscheme, torch.per_channel_symmetric)
        self.assertEqual(bias_spec.ch_axis, 0)
        # The rest of the derived spec must survive the rewrite untouched.
        self.assertEqual(bias_spec.dtype, torch.int32)
        self.assertEqual(bias_spec.quant_min, -(2**31))
        self.assertEqual(bias_spec.quant_max, 2**31 - 1)

    def test_per_tensor_weight_leaves_bias_spec_per_tensor(self) -> None:
        bias_spec = self._annotate_and_get_bias_spec(qconfig_A8W8sym.weight)

        self.assertEqual(bias_spec.qscheme, torch.per_tensor_affine)

    def test_weight_annotation_is_unchanged(self) -> None:
        """Only the bias spec is rewritten; the weight keeps the configured spec."""
        gm, conv_node = self._build_conv1d_with_bias_graph()
        config = QuantizationConfig(
            qconfig_A8W8sym.input_activation,
            qconfig_A8W8sym.output_activation,
            PER_CHANNEL_WEIGHT_QSPEC,
            None,
        )
        CadenceAtenQuantizer(Conv1dPattern(), config).annotate(gm)

        annotation = conv_node.meta[Q_ANNOTATION_KEY]
        self.assertEqual(
            annotation.input_qspec_map[conv_node.args[1]], PER_CHANNEL_WEIGHT_QSPEC
        )


class _BiasSpecGranularityGraphs(unittest.TestCase):
    """Graph builders used by DerivedBiasSpecGranularityAcrossPatternsTest.

    Each helper returns a graph module together with the fx node whose
    ``Q_ANNOTATION_KEY`` will carry the derived bias spec after annotation.
    """

    def _linear_with_bias(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(2, 4))
        weight = builder.placeholder("weight", torch.randn(5, 4))
        bias = builder.placeholder("bias", torch.randn(5))
        linear = builder.call_operator(
            op=torch.ops.aten.linear.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("linear", torch.ops.aten.linear.default)]}
            ),
        )
        builder.output([linear])
        gm = builder.get_graph_module()
        node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.linear.default
        )[0]
        # linear(input, weight, bias) -> bias is arg index 2
        return gm, node, 2

    def _addmm(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        bias = builder.placeholder("bias", torch.randn(5))
        mat1 = builder.placeholder("mat1", torch.randn(2, 4))
        mat2 = builder.placeholder("mat2", torch.randn(4, 5))
        addmm = builder.call_operator(
            op=torch.ops.aten.addmm.default,
            args=(bias, mat1, mat2),
            meta=NodeMetadata(
                {"source_fn_stack": [("addmm", torch.ops.aten.addmm.default)]}
            ),
        )
        builder.output([addmm])
        gm = builder.get_graph_module()
        node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.addmm.default
        )[0]
        # addmm(bias, mat1, mat2) -> bias is arg index 0
        return gm, node, 0

    def _conv2d_with_bias(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 8, 8))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3, 3))
        bias = builder.placeholder("bias", torch.randn(6))
        conv2d = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        builder.output([conv2d])
        gm = builder.get_graph_module()
        node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv2d.default
        )[0]
        return gm, node, 2

    def _conv1d_relu_with_bias(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 10))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3))
        bias = builder.placeholder("bias", torch.randn(6))
        conv = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(conv,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()
        conv_node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv1d.default
        )[0]
        return gm, conv_node, 2

    def _conv1d_bn_relu_with_bias(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 10))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3))
        bias = builder.placeholder("bias", torch.randn(6))
        bn_weight = builder.placeholder("bn_weight", torch.randn(6))
        bn_bias = builder.placeholder("bn_bias", torch.randn(6))
        bn_mean = builder.placeholder("bn_mean", torch.randn(6))
        bn_var = builder.placeholder("bn_var", torch.abs(torch.randn(6)))
        conv = builder.call_operator(
            op=torch.ops.aten.conv1d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv1d", torch.ops.aten.conv1d.default)]}
            ),
        )
        bn = builder.call_operator(
            op=torch.ops.aten.batch_norm.default,
            args=(conv, bn_weight, bn_bias, bn_mean, bn_var, False, 0.1, 1e-5, False),
            meta=NodeMetadata(
                {"source_fn_stack": [("batch_norm", torch.ops.aten.batch_norm.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(bn,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()
        conv_node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv1d.default
        )[0]
        return gm, conv_node, 2


class DerivedBiasSpecGranularityAcrossPatternsTest(_BiasSpecGranularityGraphs):
    """Every pattern with a derived bias spec must follow the weight granularity.

    quantizer.py aligns the bias spec once in ``CadenceAtenQuantizer.annotate``,
    not in each pattern, so a regression here would silently apply per-tensor
    bias to only some patterns. Six pattern families declare a derived bias spec
    (Addmm, Linear, Conv1d, Conv2d, ConvRelu*, ConvBNRelu*); each is checked.
    """

    def _annotate_and_get_bias_spec(
        self,
        pattern: QuantizationPattern,
        weight_qspec: QuantizationSpec,
        graph_builder: Callable[[], tuple[torch.fx.GraphModule, torch.fx.Node, int]],
    ) -> DerivedQuantizationSpec:
        gm, anchor_node, bias_idx = graph_builder()
        config = QuantizationConfig(
            qconfig_A8W8sym.input_activation,
            qconfig_A8W8sym.output_activation,
            weight_qspec,
            None,
        )
        CadenceAtenQuantizer(pattern, config).annotate(gm)

        annotation = anchor_node.meta[Q_ANNOTATION_KEY]
        bias_spec = annotation.input_qspec_map[anchor_node.args[bias_idx]]
        self.assertIsInstance(
            bias_spec,
            DerivedQuantizationSpec,
            f"{type(pattern).__name__}: expected a derived bias spec",
        )
        return bias_spec

    def _cases(
        self,
    ) -> list[
        tuple[
            str,
            QuantizationPattern,
            Callable[[], tuple[torch.fx.GraphModule, torch.fx.Node, int]],
        ]
    ]:
        return [
            ("linear", LinearPattern(), self._linear_with_bias),
            ("addmm", AddmmPattern(), self._addmm),
            ("conv2d", Conv2dPattern(), self._conv2d_with_bias),
            ("conv1d_relu", Conv1dReluPattern0(), self._conv1d_relu_with_bias),
            ("conv2d_relu", Conv2dReluPattern0(), self._conv2d_relu_with_bias_graph),
            ("conv1d_bn_relu", Conv1dBNReluPattern0(), self._conv1d_bn_relu_with_bias),
            (
                "conv2d_bn_relu",
                Conv2dBNReluPattern0(),
                self._conv2d_bn_relu_with_bias_graph,
            ),
        ]

    def _conv2d_relu_with_bias_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 8, 8))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3, 3))
        bias = builder.placeholder("bias", torch.randn(6))
        conv = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(conv,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()
        conv_node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv2d.default
        )[0]
        return gm, conv_node, 2

    def _conv2d_bn_relu_with_bias_graph(
        self,
    ) -> tuple[torch.fx.GraphModule, torch.fx.Node, int]:
        builder = GraphBuilder()
        x = builder.placeholder("x", torch.randn(1, 3, 8, 8))
        weight = builder.placeholder("weight", torch.randn(6, 3, 3, 3))
        bias = builder.placeholder("bias", torch.randn(6))
        bn_weight = builder.placeholder("bn_weight", torch.randn(6))
        bn_bias = builder.placeholder("bn_bias", torch.randn(6))
        bn_mean = builder.placeholder("bn_mean", torch.randn(6))
        bn_var = builder.placeholder("bn_var", torch.abs(torch.randn(6)))
        conv = builder.call_operator(
            op=torch.ops.aten.conv2d.default,
            args=(x, weight, bias),
            meta=NodeMetadata(
                {"source_fn_stack": [("conv2d", torch.ops.aten.conv2d.default)]}
            ),
        )
        bn = builder.call_operator(
            op=torch.ops.aten.batch_norm.default,
            args=(conv, bn_weight, bn_bias, bn_mean, bn_var, False, 0.1, 1e-5, False),
            meta=NodeMetadata(
                {"source_fn_stack": [("batch_norm", torch.ops.aten.batch_norm.default)]}
            ),
        )
        relu = builder.call_operator(
            op=torch.ops.aten.relu.default,
            args=(bn,),
            meta=NodeMetadata(
                {"source_fn_stack": [("relu", torch.ops.aten.relu.default)]}
            ),
        )
        builder.output([relu])
        gm = builder.get_graph_module()
        conv_node = gm.graph.find_nodes(
            op="call_function", target=torch.ops.aten.conv2d.default
        )[0]
        return gm, conv_node, 2

    def test_per_channel_weight_makes_bias_spec_per_channel(self) -> None:
        for name, pattern, builder_fn in self._cases():
            with self.subTest(pattern=name):
                bias_spec = self._annotate_and_get_bias_spec(
                    pattern, PER_CHANNEL_WEIGHT_QSPEC, builder_fn
                )
                self.assertEqual(
                    bias_spec.qscheme,
                    torch.per_channel_symmetric,
                    f"{name}: bias qscheme was not aligned to weight granularity",
                )
                self.assertEqual(bias_spec.ch_axis, 0)
                # The rest of the derived spec must survive untouched.
                self.assertEqual(bias_spec.dtype, torch.int32)
                self.assertEqual(bias_spec.quant_min, -(2**31))
                self.assertEqual(bias_spec.quant_max, 2**31 - 1)

    def test_per_tensor_weight_leaves_bias_spec_per_tensor(self) -> None:
        for name, pattern, builder_fn in self._cases():
            with self.subTest(pattern=name):
                bias_spec = self._annotate_and_get_bias_spec(
                    pattern, qconfig_A8W8sym.weight, builder_fn
                )
                self.assertEqual(
                    bias_spec.qscheme,
                    torch.per_tensor_affine,
                    f"{name}: per-tensor weight was rewritten as per-channel",
                )


if __name__ == "__main__":
    unittest.main()
