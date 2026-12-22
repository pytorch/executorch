# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional

import torch
from executorch.backends.qualcomm.utils.constants import QCOM_QUANT_ATTRS
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult

from .utils import copy_meta, create_const_node


class DecomposeCastToBool(ExportPass):
    """
    HTP casts a float to bool through uint8, so 0.5 and -0.5 give False.
    Compare a non-quantized float32 with zero instead, as PyTorch does.
    A cast the partitioner skips stays on CPU, so it is kept.
    """

    casts = {
        exir_ops.edge.aten._to_copy.default,
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
    }

    def __init__(
        self,
        skip_node_id_set: Optional[set] = None,
        skip_node_op_set: Optional[set] = None,
    ):
        super().__init__()
        self.skip_node_id_set = skip_node_id_set or set()
        self.skip_node_op_set = skip_node_op_set or set()

    def _has_lossy_cast_or_quantized_ancestor(self, node):
        # HTP folds x.int().float() into x, and FuseConsecutiveCast folds
        # x.int().float() and x.bool().float() into x, so a float computed after a
        # cast from float to int or bool, or from a quantized tensor, can still hold
        # a value that was not truncated. So its cast to bool stays a Cast, and 0.5
        # and every negative value give False. The walk is conservative: an
        # ancestor that only feeds an index counts too, and so does a quantized weight.
        todo, seen = [node], set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            if n.meta.get(QCOM_QUANT_ATTRS) or (
                n.target in self.casts
                and n.args[0].meta["val"].dtype.is_floating_point
                and not n.meta["val"].dtype.is_floating_point
            ):
                return True
            todo.extend(n.all_input_nodes)
        return False

    def _feeds_float_cast(self, node):
        # FuseConsecutiveCast folds x.bool().float() into x, which is exact for a
        # 0/1 mask, while HTP casts bool to float as 1 + 2**-23.
        return any(
            user.target in self.casts
            and (
                user.meta["val"].dtype.is_floating_point or self._feeds_float_cast(user)
            )
            for user in node.users
        )

    def call(self, graph_module: torch.fx.GraphModule):
        graph = graph_module.graph
        zero = None
        for node in list(graph.nodes):
            if (
                node.target not in self.casts
                or node.name in self.skip_node_id_set
                or node.target.__name__ in self.skip_node_op_set
                or node.meta["val"].dtype != torch.bool
                or node.args[0].meta["val"].dtype != torch.float32
                or node.meta["val"].dim_order() != node.args[0].meta["val"].dim_order()
                or self._has_lossy_cast_or_quantized_ancestor(node.args[0])
                or self._feeds_float_cast(node)
            ):
                continue
            if zero is None:
                zero = create_const_node(
                    graph, graph_module, "_cast_to_bool_zero", 0.0, node.args[0]
                )
            with graph.inserting_before(node):
                ne = graph.create_node(
                    "call_function",
                    exir_ops.edge.aten.ne.Tensor,
                    (node.args[0], zero),
                )
            ne.meta = copy_meta(node.meta)
            node.replace_all_uses_with(ne)
            graph.erase_node(node)
        graph_module.recompile()
        return PassResult(graph_module, zero is not None)
