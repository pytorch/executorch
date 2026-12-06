# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import copy
from typing import Set, Type

import torch
from executorch.backends.arm._passes import ArmPass
from executorch.backends.arm._passes.arm_pass_utils import (
    get_first_fake_tensor,
    insert_q_dq_pair,
)
from executorch.backends.arm._passes.convert_to_clamp_pass import ConvertToClampPass
from executorch.backends.arm._passes.fold_qdq_with_annotated_qparams_pass import (
    FoldAndAnnotateQParamsPass,
)
from executorch.backends.arm._passes.quant_args import QuantArgs
from executorch.backends.arm.constants import DQ_OPS, QUANT_PER_TENSOR_OP
from executorch.backends.transforms.remove_getitem_op import RemoveGetItemPass
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from torch.fx import Node


class FuseQuantizedActivationPass(ArmPass):
    _passes_required_after: Set[Type[ExportPass]] = {
        ConvertToClampPass,
        FoldAndAnnotateQParamsPass,
        RemoveGetItemPass,
    }

    @staticmethod
    def _is_quantized_activation(node: Node) -> bool:
        """Check for a 0-min activation with scalar per-tensor qparams."""
        is_zero_min_activation = node.target == exir_ops.edge.aten.relu.default or (
            node.target == exir_ops.edge.aten.hardtanh.default and node.args[1] == 0
        )
        if not is_zero_min_activation or len(node.users) != 1:
            return False

        return next(iter(node.users)).target == QUANT_PER_TENSOR_OP

    @staticmethod
    def _is_fuseable_quantized_activation(node: Node):
        """Fuse activations that have a 0 lower bound and are quantized with a
        qmin zero point, so that the producer's output RESCALE, which saturates
        at qmin, applies them.
        """
        if not FuseQuantizedActivationPass._is_quantized_activation(node):
            return False

        quant_node = next(iter(node.users))
        quant_args = QuantArgs.from_operator(quant_node.target, quant_node.args)
        if quant_args.zp != quant_args.qmin:
            return False
        if node.target == exir_ops.edge.aten.hardtanh.default:
            max_val = node.args[2]
            return quant_args.quantize_value(max_val).item() == quant_args.qmax
        return True

    @staticmethod
    def _is_fuseable_input(node: Node):
        return (
            node.target
            in (
                exir_ops.edge.aten.convolution.default,
                exir_ops.edge.aten.linear.default,
            )
            and len(node.users) == 1
        )

    @staticmethod
    def _has_quantized_producer(node: Node) -> bool:
        if FoldAndAnnotateQParamsPass.is_foldable(node):
            return True
        if not node.all_input_nodes:
            return False
        return all(
            (inp.target in DQ_OPS)
            or (
                not get_first_fake_tensor(inp).dtype.is_floating_point
                and not get_first_fake_tensor(inp).dtype.is_complex
            )
            for inp in node.all_input_nodes
        )

    def call(self, graph_module: torch.fx.GraphModule):
        modified = False
        for node in list(graph_module.graph.nodes):
            if node.op != "call_function":
                continue

            if not FuseQuantizedActivationPass._is_quantized_activation(node):
                continue

            input_node = node.args[0]
            if not isinstance(
                input_node, Node
            ) or not FuseQuantizedActivationPass._is_fuseable_input(input_node):
                continue

            if FuseQuantizedActivationPass._is_fuseable_quantized_activation(node):
                node.replace_all_uses_with(input_node)
                graph_module.graph.erase_node(node)
                modified = True
            elif FuseQuantizedActivationPass._has_quantized_producer(input_node):
                quant_node = next(iter(node.users))
                dq = insert_q_dq_pair(
                    graph_module.graph,
                    input_node,
                    quant_node.args[1:],
                    from_node=input_node,
                )
                q = dq.args[0]
                if isinstance(q, Node):
                    q.meta = copy.copy(input_node.meta)
                dq.meta = copy.copy(input_node.meta)
                modified = True

        if modified:
            graph_module.recompile()
            graph_module = super().call(graph_module).graph_module

        return PassResult(graph_module, modified)
