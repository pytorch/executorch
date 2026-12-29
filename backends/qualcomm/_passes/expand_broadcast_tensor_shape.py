# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.qualcomm.builders.node_visitor import dq_ops
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes import dead_code_elimination_pass


class ExpandBroadcastTensorShape(ExportPass):
    """
    Make tensors have same rank for layout-transform to work properly.
    """

    def __init__(self):
        super(ExpandBroadcastTensorShape, self).__init__()
        self.broadcast_op_targets = [
            exir_ops.edge.aten.add.Tensor,
            exir_ops.edge.aten.sub.Tensor,
            exir_ops.edge.aten.mul.Tensor,
            exir_ops.edge.aten.div.Tensor,
            # Support if the rank of input tensor: {input_dims} is less than the rank of output tensor: {output_dims}.
            exir_ops.edge.aten.expand_copy.default,
        ]

    def _promote_rank(
        self, graph_module: torch.fx.GraphModule, arg: torch.fx.Node, rank: int
    ) -> torch.fx.Node:
        """Prepends dims of size 1 to `arg` until it has `rank` dims."""
        shape = arg.meta["val"].shape
        num_new_dims = rank - len(shape)
        if any(isinstance(dim, torch.SymInt) for dim in shape):
            # view_copy cannot take a dynamic size as a constant argument, while
            # unsqueeze_copy needs no sizes.
            target = exir_ops.edge.aten.unsqueeze_copy.default
            op_args = [0] * num_new_dims
        else:
            target = exir_ops.edge.aten.view_copy.default
            op_args = [(1,) * num_new_dims + tuple(shape)]

        # try skip dq_ops to get correct param node if applicable
        meta = arg.args[0].meta if arg.target in dq_ops else arg.meta
        node = arg
        for op_arg in op_args:
            with graph_module.graph.inserting_after(node):
                node = graph_module.graph.create_node(
                    "call_function", target, (node, op_arg)
                )
            # meta needs to be copied elementwisely for fake-tensor
            # to be updated correctly and not affect meta of arg
            for k, v in meta.items():
                node.meta[k] = v
            val = meta["val"]
            node.meta["val"] = (
                val.reshape(op_arg) if isinstance(op_arg, tuple) else val.unsqueeze(0)
            )
            meta = node.meta
        return node

    def traverse_broadcast_node(
        self, graph_module: torch.fx.GraphModule, reshape_cache
    ):
        for node in graph_module.graph.nodes:
            if node.target in self.broadcast_op_targets:
                for arg in node.args:
                    if not isinstance(arg, torch.fx.Node):
                        continue
                    input_rank = len(arg.meta["val"].shape)
                    output_rank = len(node.meta["val"].shape)
                    if input_rank != output_rank:
                        # Redirect ONLY the current broadcast node's input to the reshaped
                        # view, not every user of `arg`. Rewriting all users leaks the rank
                        # promotion into unrelated consumers (e.g. an in-place mutation of a
                        # rank-0 user input), producing a rank-mismatched USER_INPUT_MUTATION
                        # write-back that fails in to_executorch().
                        # Dedupe reshapes by (arg, output_rank) so that multiple broadcast ops
                        # sharing the same operand and target rank reuse a single view_copy
                        # instead of each creating their own.
                        cache_key = (arg, output_rank)
                        reshape_node = reshape_cache.get(cache_key)
                        if reshape_node is None:
                            reshape_node = self._promote_rank(
                                graph_module, arg, output_rank
                            )
                            reshape_cache[cache_key] = reshape_node
                        node.replace_input_with(arg, reshape_node)

    def call(self, graph_module: torch.fx.GraphModule):
        self.traverse_broadcast_node(graph_module, {})
        dead_code_elimination_pass(graph_module)
        return PassResult(graph_module, True)
