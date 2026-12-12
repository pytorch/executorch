# Copyright (c) 2026 Samsung Electronics Co. LTD
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict

import torch
from executorch.backends.samsung.builders.node_visitor import (
    NodeVisitor,
    register_node_visitor,
)
from executorch.backends.samsung.builders.utils import get_map_dtype, get_tensor
from executorch.backends.samsung.serialization.enn_graph_schema import EnnGraph


@register_node_visitor
class EqVisitor(NodeVisitor):
    target = ["aten.eq.Tensor", "aten.eq.Scalar"]

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def define_node(
        self,
        node: torch.fx.Node,
        enn_graph: EnnGraph,
        vals_to_ids: Dict[torch.Tensor, int],
    ) -> bool:
        """
        eq(input, other) -> Tensor

        Maps aten.eq.Tensor and aten.eq.Scalar to Samsung Enn's EQUAL op,
        whose two inputs must have the same dtype. A Scalar other becomes a
        constant of the input's dtype when that dtype holds it exactly.
        """
        input1, input2 = node.args[0], node.args[1]
        dtype = get_tensor(self.exported_program, input1).dtype
        # Integer codes of quantized operands are not comparable as values.
        if any(
            isinstance(arg, torch.fx.Node) and arg.meta.get("quantize_attrs")
            for arg in (input1, input2)
        ):
            return False

        if isinstance(input2, torch.fx.Node):
            if get_tensor(self.exported_program, input2).dtype != dtype:
                return False
            input_id_2 = self.define_tensor(input2, enn_graph, vals_to_ids)
        else:
            other = torch.tensor(input2, dtype=dtype)
            if other.item() != input2:
                return False
            input_id_2 = enn_graph.define_tensor(
                f"{node.name}_other",
                [1],
                get_map_dtype(dtype),
                "CONSTANT",
                data=other.reshape(1),
            )
        input_id_1 = self.define_tensor(input1, enn_graph, vals_to_ids)

        output_id = self.define_tensor(node, enn_graph, vals_to_ids)

        enn_graph.define_op(node.name, "Equal", [input_id_1, input_id_2], [output_id])

        return True
