# Copyright 2026 NXP
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.fx import GraphModule, Node
from torch.fx.passes.infra.pass_base import PassBase, PassResult


class DecomposeHardsigmoid(PassBase):
    """
    Replace `aten.hardsigmoid` (and its inplace variant) with operators which can be delegated to Neutron:

        hardsigmoid(x) = hardtanh(x + 3, min_val=0, max_val=6) * 1/6

    The scalars `3` and `1/6` are converted to constant tensors by the later `ConvertScalarToAttrPass`.

                    x                                                x
                    │                                                │
                    │                                ┌───────────────▼───────────────┐
                    │                                │     aten.add.Tensor(x, 3)     │
                    │                                └───────────────┬───────────────┘
                    │                                                │
    ┌───────────────▼───────────────┐  replace with  ┌───────────────▼───────────────┐
    │        aten.hardsigmoid       │ ──────────────►│    aten.hardtanh(0.0, 6.0)    │
    └───────────────┬───────────────┘                └───────────────┬───────────────┘
                    │                                                │
                    ▼                                ┌───────────────▼───────────────┐
                   out                               │   aten.mul.Tensor(x, 1 / 6)   │
                                                     └───────────────┬───────────────┘
                                                                     │
                                                                     ▼
                                                                    out
    """

    _hardsigmoid_targets = (
        torch.ops.aten.hardsigmoid.default,
        torch.ops.aten.hardsigmoid_.default,
    )

    graph_module: GraphModule

    def _is_hardsigmoid(self, node: Node) -> bool:
        return node.op == "call_function" and node.target in self._hardsigmoid_targets

    def _create_node(self, target, input_node: Node, *args) -> Node:
        new_node = self.graph_module.graph.call_function(target, (input_node, *args))
        new_node.meta["source_fn_stack"] = [(new_node.name, target)]

        # All the new operators preserve the shape and data type of the input.
        new_node.meta["val"] = input_node.meta["val"]

        return new_node

    def call(self, graph_module: GraphModule) -> PassResult:
        self.graph_module = graph_module
        made_changes = False

        for node in list(graph_module.graph.nodes):
            if not self._is_hardsigmoid(node):
                continue

            hardsigmoid_node = node
            input_node = hardsigmoid_node.args[0]

            with graph_module.graph.inserting_after(hardsigmoid_node):
                add_node = self._create_node(torch.ops.aten.add.Tensor, input_node, 3.0)

            with graph_module.graph.inserting_after(add_node):
                hardtanh_node = self._create_node(
                    torch.ops.aten.hardtanh.default, add_node, 0.0, 6.0
                )

            with graph_module.graph.inserting_after(hardtanh_node):
                mul_node = self._create_node(
                    torch.ops.aten.mul.Tensor, hardtanh_node, 1.0 / 6.0
                )

            hardsigmoid_node.replace_all_uses_with(mul_node)
            graph_module.graph.erase_node(hardsigmoid_node)

            made_changes = True

        graph_module.graph.eliminate_dead_code()
        graph_module.recompile()

        return PassResult(graph_module, made_changes)
