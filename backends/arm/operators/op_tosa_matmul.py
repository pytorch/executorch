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
