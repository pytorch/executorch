# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.transforms import get_shape
from executorch.backends.xnnpack._passes.unsqueeze_pass import UnsqueezePass
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult


class Pool2dUnsqueezePass(UnsqueezePass):
    """
    Adds a batch dim to an unbatched pool2d, since XNNPACK pooling needs a 4d
    input. Must run before ChannelsLastTaggedReshapePass.
    """

    pool2d_ops = {
        exir_ops.edge.aten.avg_pool2d.default,
        exir_ops.edge.aten.max_pool2d.default,
    }

    def call(self, graph_module: torch.fx.GraphModule):
        graph = graph_module.graph
        for node in list(graph.nodes):
            # Check the rank of the output: the input may be a squeeze that this
            # loop added, which has no shape until the graph is retraced.
            if node.target in self.pool2d_ops and len(get_shape(node)) == 3:
                self.unsqueeze_input_and_squeeze_output(graph, node, 0)

        graph_module.recompile()
        # Since we are overriding "call", we need to call the parent's "call"
        # to retrace the graph and regenerate metadata
        graph_module = super().call(graph_module).graph_module

        return PassResult(graph_module, True)
