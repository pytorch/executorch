# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm.quantizer.arm_quantizer_utils import PatternQuantizer
from executorch.exir.pass_base import ExportPass
from torch.fx import GraphModule, Node
from torch.fx.passes.infra.pass_manager import PassResult


class StripCloneOfParameterOperandsPass(ExportPass):
    """Strip identity clones used only as weight or bias operands.

    The quantizer only recognizes direct ``get_attr`` parameters as weights
    and bias. Remove identity ``aten.clone`` wrappers before annotation so
    parameter operands inherit the correct qspec, while leaving activation and
    layout-affecting clones untouched.
    """

    _PARAMETER_INDICES = (1, 2)

    @staticmethod
    def _is_identity_clone(node: Node) -> bool:
        if node.target != torch.ops.aten.clone.default:
            return False
        return node.kwargs.get("memory_format") in (None, torch.preserve_format)

    @classmethod
    def _is_parameter_operand_clone(cls, node: Node) -> bool:
        if not cls._is_identity_clone(node) or not node.users:
            return False

        source = node.args[0] if node.args else None
        if not isinstance(source, Node) or source.op != "get_attr":
            return False

        for user in node.users:
            if user.target not in PatternQuantizer.PARAMETER_TARGETS:
                return False
            args = list(user.args)
            if not any(
                index < len(args) and args[index] is node
                for index in cls._PARAMETER_INDICES
            ):
                return False

        return True

    def call(self, graph_module: GraphModule) -> PassResult:
        modified = False

        for node in list(graph_module.graph.nodes):
            if node.op != "call_function" or not self._is_parameter_operand_clone(node):
                continue

            source = node.args[0]
            assert isinstance(source, Node)
            node.replace_all_uses_with(source)
            modified = True

        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()

        return PassResult(graph_module, modified)
