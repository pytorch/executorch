# Copyright 2023-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Provide a visitor for lowering 2D convolution to TOSA (INT/FP)."""

import tosa_serializer as ts
from executorch.backends.arm.operators.node_visitor import (
    NodeVisitor,
    register_node_visitor,
)

from executorch.backends.arm.operators.operator_validation_utils import (
    validate_valid_dtype,
)
from executorch.backends.arm.tosa.mapping import MX_DTYPES


@register_node_visitor
class Conv2dVisitor(NodeVisitor):
    target = "tosa.CONV2D.default"
    mx_dtypes = tuple(MX_DTYPES.values())

    def _get_tosa_op(self):
        return ts.Op.CONV2D

    def define_node(self, node, tosa_graph, inputs, output):
        if isinstance(inputs[0].dtype, ts.ScaledDType):
            validate_valid_dtype(self.target, inputs[:2], list(self.mx_dtypes))
        attributes = ts.TosaSerializerAttribute()
        attributes.setAttribute(
            self._get_tosa_op(),
            *[
                *node.args[3:6],
                node.kwargs["local_bound"],
                ts.DType.__members__[node.kwargs["acc_type"]],
            ],
        )
        zero_points = [
            tosa_graph.addConst(
                [1],
                (
                    ts.DType.FP32
                    if isinstance(tensor.dtype, ts.ScaledDType)
                    else tensor.dtype
                ),
                [value],
            ).name
            for tensor, value in zip(inputs[:2], node.args[-2:], strict=True)
        ]
        operands = [argument.name for argument in inputs[:3]] + zero_points
        self._serialize_operator(
            node, tosa_graph, self._get_tosa_op(), operands, [output.name], attributes
        )
