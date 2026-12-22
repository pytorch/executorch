# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import operator

import torch
from executorch.backends.qualcomm.builders.utils import is_parameter
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes import dead_code_elimination_pass


class RemoveRedundancy(ExportPass):
    """
    Trim certain operators to reduce unnecessary overhead.
    """

    def __init__(self, quantization_capture=False, edge_program=None):
        super(RemoveRedundancy, self).__init__()
        self.edge_program = edge_program
        self.redundant_ops_general = {
            torch.clone: self._default_condition,
            torch.ops.aten.clone.default: self._default_condition,
            exir_ops.edge.dim_order_ops._clone_dim_order.default: self._default_condition,
            torch.ops.aten.alias.default: self._default_condition,
            exir_ops.edge.aten.alias.default: self._default_condition,
            exir_ops.edge.aten.alias_copy.default: self._default_condition,
            exir_ops.edge.aten.expand_copy.default: self._same_shape_condition,
            exir_ops.edge.aten.lift_fresh_copy.default: self._default_condition,
            exir_ops.edge.aten.repeat.default: self._same_shape_condition,
            exir_ops.edge.aten.view_copy.default: self._rms_norm_weight_view_condition,
            # remove this target if '_skip_dim_order' is set to False
            exir_ops.edge.dim_order_ops._to_dim_order_copy.default: self._dim_order_op_condition,
            # remove channel_last / contiguous _to_copy if '_skip_dim_order' is set to True
            exir_ops.edge.aten._to_copy.default: self._to_copy_op_condition,
            torch.ops.aten._assert_tensor_metadata.default: self._default_condition,
            torch.ops.aten._assert_scalar.default: self._default_condition,
            # QNN's Split rejects a single output, and a one-chunk split is its input
            exir_ops.edge.aten.split_with_sizes.default: self._single_chunk_split_condition,
            exir_ops.edge.aten.split_with_sizes_copy.default: self._single_chunk_split_condition,
        }
        self.redundant_ops_annotation = {
            torch.ops.aten._assert_tensor_metadata.default: self._default_condition,
            torch.ops.aten.split_with_sizes.default: self._single_chunk_split_condition,
        }
        self.redundant_ops = (
            self.redundant_ops_annotation
            if quantization_capture
            else self.redundant_ops_general
        )

    def _dim_order_op_condition(self, node):
        return node.meta["val"].dtype == node.args[0].meta["val"].dtype

    def _same_shape_condition(self, node):
        return node.args[0].meta["val"].shape == node.meta["val"].shape

    def _rms_norm_weight_view_condition(self, node):
        source = node.args[0]
        is_static = source.op == "get_attr" or (
            self.edge_program is not None and is_parameter(source, self.edge_program)
        )
        if not is_static or not self._same_shape_condition(node):
            return False
        return all(
            user.target == exir_ops.edge.aten.rms_norm.default
            and (
                (len(user.args) > 2 and user.args[2] is node)
                or user.kwargs.get("weight") is node
            )
            for user in node.users
        )

    def _to_copy_op_condition(self, node):
        return "memory_format" in node.kwargs and self._dim_order_op_condition(node)

    def _default_condition(self, ndoe):
        return True

    def _single_chunk_split_condition(self, node):
        return len(node.args[1]) == 1

    def _remove(self, graph_module: torch.fx.GraphModule) -> torch.fx.GraphModule:
        for n in graph_module.graph.nodes:
            if n.target in self.redundant_ops and self.redundant_ops[n.target](n):
                to_be_remove = n
                # assert_tensor_metadata op has no user
                if len(n.users.keys()) == 0:
                    n.args = ()
                # normal case
                for user_n in list(n.users.keys()):
                    # multi-output op: bypass getitem and forward the input directly
                    if user_n.target == operator.getitem:
                        user_n.replace_all_uses_with(n.args[0])
                        graph_module.graph.erase_node(user_n)
                    else:
                        user_n.replace_input_with(n, n.args[0])
                graph_module.graph.erase_node(to_be_remove)

    def call(self, graph_module: torch.fx.GraphModule):
        self._remove(graph_module)
        dead_code_elimination_pass(graph_module)
        return PassResult(graph_module, True)
