# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.fx import GraphModule
from torch.fx.passes.infra.pass_base import PassBase, PassResult


class InlineCondScalarConstantsPass(PassBase):
    """
    Builds the scalar constants of ``torch.cond`` branches inside the branches.

    Edge turns a scalar argument, such as the 2 in ``x * 2``, into a 0-dim tensor
    constant. In the outer graph Edge lifts that constant to an input, but in a
    ``torch.cond`` branch it stays a ``get_attr`` of the branch module, and
    AOTInductor then fails to functionalize the branch ("Attempting to use
    FunctionalTensor on its own"). This pass replaces each such ``get_attr`` with
    an ``aten.scalar_tensor`` call that makes the same value.
    """

    def call(self, graph_module: GraphModule) -> PassResult:
        modified = False
        for module in graph_module.modules():
            if not isinstance(module, GraphModule) or module is graph_module:
                continue
            inlined = set()
            for node in list(module.graph.nodes):
                value = (
                    getattr(module, node.target, None)
                    if node.op == "get_attr"
                    else None
                )
                if not isinstance(value, torch.Tensor) or value.dim() != 0:
                    continue
                with module.graph.inserting_before(node):
                    scalar = module.graph.call_function(
                        torch.ops.aten.scalar_tensor.default,
                        (value.item(),),
                        {"dtype": value.dtype, "device": value.device},
                    )
                scalar.meta = dict(node.meta)
                node.replace_all_uses_with(scalar)
                module.graph.erase_node(node)
                inlined.add(node.target)
            for target in inlined:
                delattr(module, target)
            if inlined:
                module.recompile()
                modified = True
        return PassResult(graph_module, modified)
