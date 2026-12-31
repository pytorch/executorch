# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import torch
from executorch.backends.qualcomm.builders.node_visitor import dq_ops, q_ops
from executorch.backends.qualcomm.builders.utils import is_parameter
from executorch.backends.qualcomm.utils.constants import (
    QCOM_BYPASS_NODE,
    QCOM_DEQUANTIZE_BEFORE_CAST,
)
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from executorch.exir.passes import dead_code_elimination_pass


class FoldQDQ(ExportedProgramPassBase):
    """
    Erase QDQ pattern.
    """

    _CAST_OPS = {
        exir_ops.edge.aten._to_copy.default,
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
    }

    def __init__(self, force_fold=False):
        super().__init__()
        self.force_fold = force_fold

    def _annotate_bypass(self, node):
        node.meta[QCOM_BYPASS_NODE] = True
        for arg in node.args:
            if isinstance(arg, torch.fx.Node) and arg.op == "call_function":
                self._annotate_bypass(arg)

    def _fold_dq(self, exported_program: torch.export.ExportedProgram) -> None:
        graph_module = exported_program.graph_module
        # remove dq
        for n in graph_module.graph.nodes:
            user_list = list(n.users.keys())
            if n.target not in dq_ops:
                continue

            # skip parameters & buffers & get_attr
            if not self.force_fold and (
                is_parameter(n.args[0], exported_program) or n.args[0].op == "get_attr"
            ):
                self._annotate_bypass(n)
            else:
                for user_n in user_list:
                    # Record this on the cast, since the same Q can feed
                    # both a cast of the codes and a cast of the values.
                    if (
                        user_n.target in self._CAST_OPS
                        and user_n.meta["val"].dtype == torch.int32
                        and n.args[0].target in q_ops
                        and n.args[0].meta["val"].dtype in (torch.uint8, torch.int8)
                    ):
                        user_n.meta[QCOM_DEQUANTIZE_BEFORE_CAST] = True
                    user_n.replace_input_with(n, n.args[0])
                graph_module.graph.erase_node(n)

    def _fold_q(self, graph_module: torch.fx.GraphModule) -> None:
        # remove q
        for n in graph_module.graph.nodes:
            if n.target not in q_ops:
                continue

            to_be_removed = [n]
            source_n = n.args[0]

            # TODO: remove this hack as source_fn_stack is internal implementation detail of torch.export.
            # To make constant value/tensor be tagged as delegatable during partition
            if source_n.op == "get_attr":
                source_n.meta["source_fn_stack"] = list(n.users.keys())[0].meta.get(
                    "source_fn_stack"
                )

            # collecting quant nodes to be removed
            for i in range(1, len(n.args)):
                if isinstance(n.args[i], torch.fx.node.Node):
                    to_be_removed.append(n.args[i])
                    # could be a commonly shared attribute between q & dq
                    if n.args[i].target == exir_ops.edge.aten._to_copy.default:
                        to_be_removed.append(n.args[i].args[0])
            # connect source node to quant users and remove quant node
            for user_n in list(n.users.keys()):
                user_n.replace_input_with(n, n.args[0])
            for n in to_be_removed:
                graph_module.graph.erase_node(n)

    def call(
        self, exported_program: torch.export.ExportedProgram
    ) -> ExportedProgramPassResult:
        self._fold_dq(exported_program)
        self._fold_q(exported_program.graph_module)
        dead_code_elimination_pass(exported_program.graph_module)
        return ExportedProgramPassResult(exported_program, True)
