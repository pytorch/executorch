# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional

import torch
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.backends.xnnpack.utils.quant_utils import (
    is_dequant,
    is_quant,
    tag_as_implicit_q_dq,
)
from executorch.exir.dialects._ops import ops as exir_ops
from torch._ops import OpOverload


class UnsqueezePass(XNNPACKPass):
    """
    Base class of the passes that run a 3d op as a 4d one, between an unsqueeze
    and a squeeze.
    """

    def create_node(
        self,
        graph: torch.fx.Graph,
        op_target: OpOverload,
        args: tuple = (),
        kwargs: Optional[dict] = None,
    ):
        return graph.create_node(
            "call_function",
            op_target,
            args=args,
            kwargs=kwargs or {},
        )

    def insert_q_dq_pair(
        self,
        graph: torch.fx.Graph,
        anchor: torch.fx.Node,
        q_params: tuple,
    ):
        with graph.inserting_after(anchor):
            q = self.create_node(
                graph=graph,
                op_target=exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
                args=(),  # We add the argument last
            )
            q.meta = anchor.meta.copy()

            # Tag q as implicit
            tag_as_implicit_q_dq(q)

        with graph.inserting_after(q):
            dq = self.create_node(
                graph=graph,
                op_target=exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
                args=(q,) + q_params,
            )
            dq.meta = q.meta.copy()

            # Tag dq as implicit
            tag_as_implicit_q_dq(dq)

        anchor.replace_all_uses_with(dq)
        # We add this last so the replace all uses above does not replace the quqntized
        # node's first use
        q.args = (anchor,) + q_params

    def unsqueeze_input_and_squeeze_output(
        self, graph: torch.fx.Graph, node: torch.fx.Node, dim: int
    ):
        """
        Rewrite node (3d -> 3d) as unsqueeze -> node (4d -> 4d) -> squeeze, where
        dim is the added dimension.
        """
        with graph.inserting_before(node):
            input_node = node.args[0]
            unsqueeze_before = self.create_node(
                graph, exir_ops.edge.aten.unsqueeze_copy.default
            )
            unsqueeze_before.args = (input_node, dim)
            node.replace_input_with(input_node, unsqueeze_before)

        # If Quantized we must insert unsqueeze --> q --> dq --> node
        if is_dequant(input_node):
            q_params = input_node.args[1:]
            self.insert_q_dq_pair(graph, unsqueeze_before, q_params)

        with graph.inserting_after(node):
            squeeze_after = self.create_node(
                graph,
                exir_ops.edge.aten.squeeze_copy.dim,
            )
            squeeze_after.args = (node, dim)
            original_users = [user for user in node.users if user != squeeze_after]
            for user in original_users:
                user.replace_input_with(node, squeeze_after)

        # If quantized, insert q --> dq --> squeeze
        if all(is_quant(original_user) for original_user in original_users):
            q_params = original_users[0].args[1:]
            self.insert_q_dq_pair(graph, node, q_params)
