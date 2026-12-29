# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import logging

from typing import cast, Set, Type

import torch
from executorch.backends.arm._passes.arm_pass import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import create_node
from executorch.backends.arm._passes.decompose_embedding_pass import (
    DecomposeEmbeddingPass,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import EdgeOpOverload, ExportPass, PassResult
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.passes.shape_prop import _extract_tensor_metadata


logger = logging.getLogger(__name__)


class InsertInt32CastsAfterInt64PlaceholdersPass(ArmPass):
    """Insert an int64->int32 cast after each int64 placeholder.

    Note: Overflow checks are not applied in this pass. It is the user's responsibility to ensure that values fit within
    the int32 range.

    """

    _passes_required_after: Set[Type[ExportPass]] = {DecomposeEmbeddingPass}

    # Ops that require i64 inputs → positions of args to upcast.
    # Key: op overload; Value: zero-based indices of positional args that must be i64.
    I64_INPUT_ARG_POSITIONS = {
        torch.ops.aten.one_hot.default: (0,),
    }

    def _create_cast(
        self,
        graph: torch.fx.Graph,
        operand: torch.fx.Node,
        dtype: torch.dtype,
        *,
        origin: torch.fx.Node,
    ) -> torch.fx.Node:
        op = self._get_decomposition(graph)
        node = create_node(graph, op, (operand,), {"dtype": dtype}, from_node=origin)
        # The origin supplies provenance. Tensor metadata describes the cast result.
        node.meta.pop("spec", None)
        value = operand.meta.get("val")
        if isinstance(value, torch.Tensor):
            result = op(value, dtype=dtype)
            node.meta["val"] = result
            node.meta["tensor_meta"] = _extract_tensor_metadata(result)
        else:
            node.meta.pop("val", None)
            node.meta.pop("tensor_meta", None)
        return node

    def _insert_callsite_i32_to_i64_casts(self, graph_module: torch.fx.GraphModule):
        """If an operator requires int64 inputs but dtype propagation (via
        call_operator) produced int32, insert a local int32→int64 cast at the
        call site to satisfy PyTorch's operator input validation.
        """
        modified = False
        graph = graph_module.graph
        for node in graph.nodes:
            if node.op != "call_function":
                continue
            if node.target not in self.I64_INPUT_ARG_POSITIONS:
                continue

            with graph.inserting_before(node):
                arg_positions = self.I64_INPUT_ARG_POSITIONS.get(node.target)
                args_list = list(node.args)
                for pos in arg_positions:  # type: ignore[union-attr]
                    input_arg = cast(torch.fx.Node, args_list[pos])
                    args_list[pos] = self._create_cast(
                        graph, input_arg, torch.int64, origin=node
                    )
                node.args = tuple(args_list)
                modified = True
        return modified

    def _graph_uses_edge_ops(self, graph: torch.fx.Graph) -> bool:
        for n in graph.nodes:
            if n.op == "call_function":
                if isinstance(n.target, EdgeOpOverload):
                    return True
        return False

    def _get_decomposition(self, graph: torch.fx.Graph):
        if self._graph_uses_edge_ops(graph):
            return exir_ops.edge.dim_order_ops._to_dim_order_copy.default
        else:
            return torch.ops.dim_order_ops._to_dim_order_copy.default

    def _is_tensor_of_dtype(self, node_val, dtype: torch.dtype) -> bool:
        return isinstance(node_val, FakeTensor) and node_val.dtype == dtype

    def _insert_placeholder_i64_to_i32_casts(self, graph_module: torch.fx.GraphModule):
        modified = False
        graph = graph_module.graph
        for node in graph.nodes:
            if node.op not in ("placeholder", "get_attr"):
                continue
            if "val" not in node.meta:
                continue  # Ignore submodule get_attrs
            node_val = node.meta["val"]
            if not self._is_tensor_of_dtype(node_val, torch.int64):
                continue

            with graph.inserting_after(node):
                cast_after = self._create_cast(graph, node, torch.int32, origin=node)
                users = [user for user in node.users if user != cast_after]
                for user in users:
                    user.replace_input_with(node, cast_after)
                self._placeholder_casts_inserted += 1
                modified = True
        return modified

    def call(self, graph_module: torch.fx.GraphModule):
        self._placeholder_casts_inserted = 0
        modified = False
        modified |= self._insert_placeholder_i64_to_i32_casts(graph_module)
        modified |= self._insert_callsite_i32_to_i64_casts(graph_module)

        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module
        if self._placeholder_casts_inserted:
            logger.warning(
                "InsertInt32CastsAfterInt64PlaceholdersPass: inserted %d "
                "int64-to-int32 placeholder cast(s).",
                self._placeholder_casts_inserted,
            )
        return PassResult(graph_module, modified)
