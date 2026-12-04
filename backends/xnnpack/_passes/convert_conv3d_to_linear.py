# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.transforms.utils import (
    create_constant_placeholder,
    delete_constant_placeholder,
)
from executorch.backends.xnnpack._passes.fuse_activation_pass import FuseActivationPass
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.backends.xnnpack.utils.utils import (
    conv3d_to_linear_rejection_reason,
    get_param_tensor,
    is_param_node,
)
from executorch.exir.dialects._ops import ops
from executorch.exir.pass_base import PassResult
from torch.export.graph_signature import InputKind
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq


class ConvertConv3dToLinearPass(XNNPACKPass):
    """Lower the full-volume Conv3d projections accepted by ConvolutionConfig."""

    def _flat_weight(self, weight: torch.fx.Node) -> torch.fx.Node:
        # O,C,D,H,W are in FC row order. A contiguous filter shares its storage
        # with this delegate-private constant.
        data = get_param_tensor(self.exported_program, weight)
        assert data is not None
        name = f"{weight.name}_flat"
        while (
            name in self.exported_program.constants
            or name in self.exported_program.state_dict
        ):
            name += "_"
        with weight.graph.inserting_before(weight):
            flat = create_constant_placeholder(
                self.exported_program,
                weight.graph,
                name,
                InputKind.CONSTANT_TENSOR,
                data.detach().flatten(1),
            )
        if "custom" in weight.meta:
            flat.meta["custom"] = weight.meta["custom"].copy()
        return flat

    def _replace_conv(self, conv: torch.fx.Node, flat_weight: torch.fx.Node) -> None:
        graph = conv.graph
        view = ops.edge.aten.view_copy.default
        channels, features = flat_weight.meta["val"].shape
        x, _, bias = conv.args[:3]
        with graph.inserting_before(conv):
            # Bypass reshapes of an existing matrix, including a previous
            # projection whose other consumers still need the full rank.
            while x.target == view:
                x = x.args[0]
            if not statically_known_true(
                sym_eq(list(x.meta["val"].shape[1:]), [features])
            ):
                flat = graph.call_function(view, (x, [-1, features]))
                flat.meta = {**x.meta, "val": x.meta["val"].reshape(-1, features)}
                x = flat
            args = (x, flat_weight)
            if bias is not None:
                args += (bias,)
            matrix = graph.call_function(ops.edge.aten.linear.default, args)
            matrix.meta = {**conv.meta, "val": conv.meta["val"].flatten(1)}

            # Move single-use pointwise clamps before restoring the rank,
            # so FuseActivationPass can fold them into the FC.
            tail = conv
            while len(tail.users) == 1:
                (user,) = tail.users
                if user.target not in FuseActivationPass.FUSEABLE_ACTIVATIONS:
                    break
                matrix = graph.call_function(
                    user.target, (matrix, *user.args[1:]), user.kwargs
                )
                matrix.meta = {**user.meta, "val": user.meta["val"].flatten(1)}
                tail = user
            output = graph.output_node()
            for user in list(tail.users):
                if user.target == view and statically_known_true(
                    sym_eq(list(user.meta["val"].shape[1:]), [channels])
                ):
                    # Each delegate output needs a distinct XNNPACK value ID.
                    if output in user.users and output in matrix.users:
                        user.replace_input_with(tail, matrix)
                    else:
                        user.replace_all_uses_with(matrix)
                        graph.erase_node(user)
            if tail.users:
                result = graph.call_function(view, (matrix, [-1, channels, 1, 1, 1]))
                result.meta = tail.meta.copy()
                tail.replace_all_uses_with(result)

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        graph = graph_module.graph
        flat_weights = {}
        for conv in graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        ):
            weight, bias = conv.args[1:3]
            if weight.meta["val"].dim() != 5:
                continue
            reason = conv3d_to_linear_rejection_reason(conv, self.exported_program)
            if reason is None and not all(
                is_param_node(self.exported_program, p)
                for p in (weight, bias)
                if p is not None
            ):
                reason = (
                    "filter and optional bias must be static after constant folding"
                )
            if reason is not None:
                raise ValueError(
                    f"Partitioned Conv3d {conv.name} cannot lower to linear: {reason}"
                )

            if weight not in flat_weights:
                flat_weights[weight] = self._flat_weight(weight)
            self._replace_conv(conv, flat_weights[weight])

        if not flat_weights:
            return PassResult(graph_module, False)
        graph.eliminate_dead_code()
        for weight in flat_weights:
            if not weight.users:
                delete_constant_placeholder(self.exported_program, weight)
        graph_module.recompile()
        return super().call(graph_module)
