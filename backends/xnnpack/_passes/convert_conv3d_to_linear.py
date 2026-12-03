# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.backends.xnnpack.utils.utils import is_full_volume_conv3d
from executorch.exir.dialects._ops import ops
from executorch.exir.pass_base import PassResult
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq


class ConvertConv3dToLinearPass(XNNPACKPass):
    """Lower the full-volume Conv3d projections accepted by ConvolutionConfig."""

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        graph = graph_module.graph
        view = ops.edge.aten.view_copy.default
        flat_weights = {}
        for conv in graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        ):
            x, weight, bias = conv.args[:3]
            shape = weight.meta["val"].shape
            if len(shape) != 5:
                continue
            if not is_full_volume_conv3d(conv, self.exported_program):
                raise ValueError(
                    "XNNPACK only supports full-volume Conv3d projections with static weights and bias"
                )
            channels, features = shape[0], math.prod(shape[1:])
            with graph.inserting_before(conv):
                if weight not in flat_weights:
                    flat_weights[weight] = graph.call_function(
                        view, (weight, [channels, features])
                    )
                # The patch may already come from a matrix of flattened patches.
                if x.target == view and statically_known_true(
                    sym_eq(list(x.args[0].meta["val"].shape[1:]), [features])
                ):
                    flat = x.args[0]
                else:
                    flat = graph.call_function(view, (x, [-1, features]))
                args = (flat, flat_weights[weight])
                if bias is not None:
                    args += (bias,)
                linear = graph.call_function(ops.edge.aten.linear.default, args)
                linear.meta = conv.meta.copy()

                # Keep the Conv3d result's rank for every consumer that needs it.
                for user in list(conv.users):
                    if user.target == view and statically_known_true(
                        sym_eq(list(user.meta["val"].shape[1:]), [channels])
                    ):
                        user.replace_all_uses_with(linear)
                        graph.erase_node(user)
                if conv.users:
                    result = graph.call_function(
                        view, (linear, [-1, channels, 1, 1, 1])
                    )
                    conv.replace_all_uses_with(result)
            graph.erase_node(conv)

        if not flat_weights:
            return PassResult(graph_module, False)
        graph.eliminate_dead_code()
        graph_module.recompile()
        return super().call(graph_module)
