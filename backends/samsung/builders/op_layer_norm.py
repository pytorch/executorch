# Copyright (c) 2025 Samsung Electronics Co. LTD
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
from executorch.backends.transforms import get_shape


@register_node_visitor
class LayerNormVisitor(NodeVisitor):
    target = ["aten.layer_norm.default"]

    def define_node(
        self,
        node: torch.fx.Node,
        enn_graph: EnnGraph,
        vals_to_ids: Dict[torch.Tensor, int],
    ) -> bool:
        all_input_tensors = []
        input_node = node.args[0]
        input_id = self.define_tensor(input_node, enn_graph, vals_to_ids)
        all_input_tensors.append(input_id)

        normalized_shape = list(node.args[1])
        assert (
            len(normalized_shape) == 1
            and normalized_shape[0] == get_shape(input_node)[-1]
        ), "Enn Backend only support norm at last axis."

        weight_node = node.args[2] if len(node.args) > 2 else None
        bias_node = node.args[3] if len(node.args) > 3 else None
        # A missing weight or bias is an identity scale or a zero shift. Give it
        # the float dtype a real one would have; like a real bias it is left
        # unquantized.
        dtype = get_tensor(
            self.exported_program,
            weight_node if weight_node is not None else input_node,
        ).dtype
        if not dtype.is_floating_point:
            dtype = torch.float32
        for name, param_node, fill in (
            ("weight", weight_node, 1.0),
            ("bias", bias_node, 0.0),
        ):
            if param_node is not None:
                param_id = self.define_tensor(param_node, enn_graph, vals_to_ids)
            else:
                param_id = enn_graph.define_tensor(
                    f"{node.name}_{name}",
                    normalized_shape,
                    get_map_dtype(dtype),
                    "CONSTANT",
                    data=torch.full(normalized_shape, fill, dtype=dtype),
                )
            all_input_tensors.append(param_id)

        epsilon = node.args[4] if len(node.args) > 4 else 1e-5
        params = {"epsilon": epsilon}
        self._update_params_qdtype(node, params)
        output_id = self.define_tensor(node, enn_graph, vals_to_ids)
        enn_graph.define_op(
            node.name, "LAYERNORM", all_input_tensors, [output_id], params
        )

        return True
