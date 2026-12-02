# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.transforms.utils import create_constant_placeholder
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult
from torch.export.graph_signature import InputKind


class DecomposeMishPass(XNNPACKPass):
    """Lower float32 Mish to pointwise operations supported by XNNPACK."""

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        aten = exir_ops.edge.aten
        graph = graph_module.graph
        nodes = graph.find_nodes(op="call_function", target=aten.mish.default)
        if not nodes:
            return PassResult(graph_module, False)

        ep = self.exported_program
        taken = (
            {node.name for node in graph.nodes}
            | ep.constants.keys()
            | ep.state_dict.keys()
        )
        name = "mish_two"
        while name in taken:
            name += "_"
        with graph.inserting_before(next(iter(graph.nodes))):
            two = create_constant_placeholder(
                exp_program=ep,
                graph=graph,
                name=name,
                kind=InputKind.CONSTANT_TENSOR,
                data=torch.tensor(2.0, dtype=nodes[0].meta["val"].dtype),
            )
        for node in nodes:
            (x,) = node.args
            with graph.inserting_before(node):
                # With s = sigmoid(x), tanh(softplus(x)) = n / (2 - n),
                # where n = s * (2 - s). All intermediates stay bounded.
                s = graph.call_function(aten.sigmoid.default, (x,))
                complement = graph.call_function(aten.sub.Tensor, (two, s))
                numerator = graph.call_function(aten.mul.Tensor, (s, complement))
                denominator = graph.call_function(aten.sub.Tensor, (two, numerator))
                gate = graph.call_function(aten.div.Tensor, (numerator, denominator))
                result = graph.call_function(aten.mul.Tensor, (x, gate))
            node.replace_all_uses_with(result)
            graph.erase_node(node)

        graph_module.recompile()
        return super().call(graph_module)
