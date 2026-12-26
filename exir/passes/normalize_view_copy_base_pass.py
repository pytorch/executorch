# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import logging
from typing import Dict

import torch

from executorch.exir.dialects._ops import ops
from executorch.exir.passes.replace_view_copy_with_view_pass import _mutated_inputs
from torch.fx.passes.infra.pass_base import PassBase, PassResult


def _is_view_copy(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and node.target in (
        torch.ops.aten.view_copy.default,
        ops.edge.aten.view_copy.default,
    )


class NormalizeViewCopyBasePass(PassBase):
    """
    Point each view_copy to the first upstream non-view. If something wrote into that
    tensor after an earlier view_copy of it, but not into the earlier view_copy, stop
    at the earlier view_copy.

    When combined with dead-code elimination, this pass removes redundant
    view_copy nodes.
    """

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        n_updated = 0
        for module in graph_module.modules():
            if not isinstance(module, torch.fx.GraphModule):
                continue
            last_write: Dict[torch.fx.Node, torch.fx.Node] = {}
            for node in module.graph.nodes:
                if _is_view_copy(node):
                    # ReplaceViewCopyWithViewPass decides if it shares the memory of base.
                    node.meta.pop("_share_alloc_with_arg_idx", None)
                    node.meta.pop("_shared_alloc_offset", None)
                    base, size = node.args
                    if _is_view_copy(base):
                        # Base already has its final base because we iterate
                        # through the graph in topological order, replacing as we go.
                        source = base.args[0]
                        # If reinplace_pass wrote into base, this view read a copy of base
                        # that a pass removed. source can still have that value.
                        if base in last_write or last_write.get(source, base) <= base:
                            node.args = (source, size)
                            n_updated += 1
                for written in _mutated_inputs(node):
                    last_write[written] = node

            module.recompile()

        logging.debug(f"Updated the base on {n_updated} view_copy nodes.")
        return PassResult(graph_module, n_updated > 0)
