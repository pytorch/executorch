# Copyright 2024-2026 Arm Limited and/or its affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Provide a visitor for lowering batched matmul (BMM) to TOSA."""

import tosa_serializer as ts
from executorch.backends.arm.operators.node_visitor import (
    NodeVisitor,
    register_node_visitor,
)
from executorch.backends.arm.operators.operator_validation_utils import (
    validate_num_inputs,
    validate_valid_dtype,
)
from executorch.backends.arm.operators.ops_quant_utils import add_input_weight_zp_consts
from executorch.backends.arm.tosa.mapping import MX_DTYPES


@register_node_visitor
class MatmulVisitor(NodeVisitor):
    target = "tosa.MATMUL.default"

    def define_node(self, node, tosa_graph, inputs, output):
        zero_points = [
            tosa_graph.addConst([1], tensor.dtype, [value]).name
            for tensor, value in zip(inputs[:2], node.args[-2:], strict=True)
        ]
        attributes = ts.TosaSerializerAttribute()
        attributes.MatMulAttribute()
        self._serialize_operator(
            node,
            tosa_graph,
            ts.Op.MATMUL,
            [inputs[0].name, inputs[1].name, *zero_points],
            [output.name],
            attributes,
        )


@register_node_visitor
class MatmulTVisitor(NodeVisitor):
    """Serialize the initially supported composite MATMUL_T operands."""

    target = "tosa.MATMUL_T.default"

    def define_node(self, node, tosa_graph, inputs, output) -> None:
        validate_num_inputs(self.target, inputs, 2)
        validate_valid_dtype(self.target, inputs, list(MX_DTYPES.values()))
        validate_valid_dtype(self.target, [output], [ts.DType.FP32])
        if not self.tosa_spec.support_extension("matmul_t"):
            raise ValueError("MATMUL_T requires the +matmul_t extension")
        a_zp, b_zp = add_input_weight_zp_consts(tosa_graph, node, inputs, output.name)
        attr = ts.TosaSerializerAttribute()
        attr.MatMulTAttribute()
        self._serialize_operator(
            node,
            tosa_graph,
            ts.Op.MATMUL_T,
            [inputs[0].name, inputs[1].name, a_zp, b_zp],
            [output.name],
            attr,
        )
