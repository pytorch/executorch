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
    """Lower the Conv3d accepted by ConvolutionConfig to a Conv2d or a linear.

    The kernel covers the whole input depth, so the single output frame is a
    Conv2d over the merged channels and frames. When the kernel also covers the
    height and width with one group, it is a linear projection of each volume.
    """

    def _flat_weight(self, weight: torch.fx.Node, end: int) -> torch.fx.Node:
        # O,C,D,H,W are in FC row order, and C,D merge into the Conv2d input
        # channels. A contiguous filter shares its storage with this
        # delegate-private constant.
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
                data.detach().flatten(1, end),
            )
        if "custom" in weight.meta:
            flat.meta["custom"] = weight.meta["custom"].copy()
        return flat

    def _replace_conv(
        self, conv: torch.fx.Node, flat_weight: torch.fx.Node, end: int
    ) -> None:
        graph = conv.graph
        view = ops.edge.aten.view_copy.default
        x, _, bias, stride, padding, dilation, _, _, groups = conv.args
        features = list(x.meta["val"].flatten(1, end).shape[1:])
        with graph.inserting_before(conv):
            # Bypass reshapes of an existing input, including a previous
            # projection whose other consumers still need the full rank.
            while x.target == view:
                x = x.args[0]
            if not statically_known_true(
                sym_eq(list(x.meta["val"].shape[1:]), features)
            ):
                flat = graph.call_function(view, (x, [-1, *features]))
                flat.meta = {**x.meta, "val": x.meta["val"].reshape(-1, *features)}
                x = flat
            if end == -1:
                args = (x, flat_weight)
                if bias is not None:
                    args += (bias,)
                lowered = graph.call_function(ops.edge.aten.linear.default, args)
            else:
                # Channel c, frame d becomes channel c*D+d, so groups stay
                # contiguous. Each of these may be one value for all dims.
                stride, padding, dilation = (
                    list(a[-2:]) if len(a) > 1 else list(a) * 2
                    for a in (stride, padding, dilation)
                )
                lowered = graph.call_function(
                    conv.target,
                    (x, flat_weight, bias, stride, padding, dilation)
                    + (False, [0, 0], groups),
                )
            lowered.meta = {**conv.meta, "val": conv.meta["val"].flatten(1, end)}

            # Move single-use pointwise clamps before restoring the rank,
            # so FuseActivationPass can fold them into the FC or Conv2d.
            tail = conv
            while len(tail.users) == 1:
                (user,) = tail.users
                if user.target not in FuseActivationPass.FUSEABLE_ACTIVATIONS:
                    break
                lowered = graph.call_function(
                    user.target, (lowered, *user.args[1:]), user.kwargs
                )
                lowered.meta = {**user.meta, "val": user.meta["val"].flatten(1, end)}
                tail = user
            output = graph.output_node()
            shape = list(lowered.meta["val"].shape[1:])
            for user in list(tail.users):
                if user.target == view and statically_known_true(
                    sym_eq(list(user.meta["val"].shape[1:]), shape)
                ):
                    # Each delegate output needs a distinct XNNPACK value ID.
                    if output in user.users and output in lowered.users:
                        user.replace_input_with(tail, lowered)
                    else:
                        user.replace_all_uses_with(lowered)
                        graph.erase_node(user)
            if tail.users:
                result = graph.call_function(
                    view, (lowered, [-1, *tail.meta["val"].shape[1:]])
                )
                result.meta = tail.meta.copy()
                tail.replace_all_uses_with(result)

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        graph = graph_module.graph
        flat_weights = {}
        for conv in graph.find_nodes(
            op="call_function", target=ops.edge.aten.convolution.default
        ):
            x, weight, bias, _, padding, _, _, _, groups = conv.args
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
                    f"Partitioned Conv3d {conv.name} cannot lower to Conv2d or linear: {reason}"
                )

            # A linear flattens C,D,H,W and a Conv2d only C,D.
            full_volume = (
                groups == 1
                and not any(padding)
                and weight.meta["val"].shape[3:] == x.meta["val"].shape[3:]
            )
            end = -1 if full_volume else 2
            if (weight, end) not in flat_weights:
                flat_weights[weight, end] = self._flat_weight(weight, end)
            self._replace_conv(conv, flat_weights[weight, end], end)

        if not flat_weights:
            return PassResult(graph_module, False)
        graph.eliminate_dead_code()
        for weight in {w for w, _ in flat_weights}:
            if not weight.users:
                delete_constant_placeholder(self.exported_program, weight)
        graph_module.recompile()
        return super().call(graph_module)
