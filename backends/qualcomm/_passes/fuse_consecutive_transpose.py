# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch
from executorch.backends.qualcomm.utils.constants import QCOM_INSERTED_PERMUTE

from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.exir.passes import dead_code_elimination_pass


class FuseConsecutiveTranspose(ExportPass):
    """
    This pass fuses consecutive transpose / permute into one to reduce runtime
    overhead.
    When only permutes read a permute, each of them is rewritten in place to read the
    input of that permute, which is then removed. No node moves, since QNN returns the
    outputs of a graph in the order of the ops that write them.
    Example:
    Before:
    relu -> permute1 ─> permute2
               |──────> permute3

    After:
    relu ─> permute2
      |───> permute3
    """

    def __init__(self):
        super().__init__()
        self.permute = exir_ops.edge.aten.permute_copy.default

    def _fuse(self, graph_module: torch.fx.GraphModule):
        for node in graph_module.graph.nodes:
            if node.target != self.permute or node.args[0].target != self.permute:
                continue
            source = node.args[0]
            # Another reader keeps the source alive, so fusing would remove no permute.
            if any(user.target != self.permute for user in source.users):
                continue
            # An identity permute stays too: the next node takes its input shape from it.
            axis_order = [source.args[1][i] for i in node.args[1]]
            node.args = (source.args[0], axis_order)
            # Without "qnn_permute", we might obtain wrong input shape
            if QCOM_INSERTED_PERMUTE in source.meta:
                node.meta[QCOM_INSERTED_PERMUTE] = True

    def call(self, graph_module: torch.fx.GraphModule):
        self._fuse(graph_module)
        dead_code_elimination_pass(graph_module)
        return PassResult(graph_module, True)
