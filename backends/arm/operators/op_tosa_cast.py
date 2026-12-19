# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, List

import torch

import tosa_serializer as ts

from executorch.backends.arm.operators.node_visitor import (
    NodeVisitor,
    register_node_visitor,
)
from executorch.backends.arm.operators.operator_validation_utils import (
    validate_num_inputs,
)
from executorch.backends.arm.tosa.mapping import TosaArg


@register_node_visitor
class CastVisitor(NodeVisitor):
    target = "tosa.CAST.default"

    def define_node(
        self,
        node: torch.fx.Node,
        tosa_graph: Any,
        inputs: List[TosaArg],
        output: TosaArg,
    ) -> None:
        if isinstance(output.dtype, ts.ScaledDType):
            # Composite casts may explicitly pass the default dtype=None.
            num_inputs = 2 if node.args[1:] == (None,) else 1
        else:
            num_inputs = 1 if "dtype" in node.kwargs else 2
        validate_num_inputs(self.target, inputs, num_inputs)
        attr = ts.TosaSerializerAttribute()
        attr.CastAttribute()
        self._serialize_operator(
            node,
            tosa_graph,
            ts.Op.CAST,
            [inputs[0].name],
            [output.name],
            attr,
        )
