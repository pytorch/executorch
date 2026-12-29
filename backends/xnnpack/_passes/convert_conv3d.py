# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import torch
from executorch.backends.transforms.utils import (
    compute_meta_val,
    create_constant_placeholder,
    delete_constant_placeholder,
)
from executorch.backends.xnnpack._passes.fuse_activation_pass import FuseActivationPass
from executorch.backends.xnnpack._passes.xnnpack_pass import XNNPACKPass
from executorch.backends.xnnpack.utils.utils import (
    conv3d_rejection_reason,
    get_param_tensor,
    is_full_volume_conv3d,
    is_param_node,
)
from executorch.exir.dialects._ops import ops
from executorch.exir.pass_base import PassResult
from torch.export.graph_signature import InputKind
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq


class ConvertConv3dPass(XNNPACKPass):
    """Lower the Conv3d accepted by ConvolutionConfig to a Conv2d or a linear.

    A kernel that covers the whole input depth gives a single output frame, a
    Conv2d over the merged channels and frames. A full-volume Conv3d is a linear
    projection of each volume. For a kernel that slides over the depth, the windows
    of the input that it covers become the batch of one or more Conv2d.
    """

    def _flat_weight(self, weight: torch.fx.Node, full_volume: bool) -> torch.fx.Node:
        # O,C,D,H,W are in FC row order. A contiguous filter shares its storage
        # with this delegate-private constant.
        data = get_param_tensor(self.exported_program, weight)
        assert data is not None
        data = data.detach().flatten(1, -1 if full_volume else 2)
        # If a node or a constant has this name, another constant can be overwritten.
        name = f"{weight.name}_flat{data.dim()}d"
        taken = {n.name for n in weight.graph.nodes}
        taken.update(self.exported_program.constants, self.exported_program.state_dict)
        while name in taken:
            name += "_"
        with weight.graph.inserting_before(weight):
            flat = create_constant_placeholder(
                self.exported_program,
                weight.graph,
                name,
                InputKind.CONSTANT_TENSOR,
                data,
            )
        if "custom" in weight.meta:
            flat.meta["custom"] = weight.meta["custom"].copy()
        return flat

    def _split_depth(self, conv: torch.fx.Node) -> list[torch.fx.Node]:
        graph = conv.graph
        x, weight, _, stride = conv.args[:4]
        depth = weight.meta["val"].shape[2]
        if x.meta["val"].shape[2] == depth:
            return [conv]
        batch, channels, frames, height, width = conv.meta["val"].shape
        # Without the weights cache every Conv2d packs its own filter, while more
        # windows in one need more scratch memory. The sum is smallest near this
        # square root. At least 5, as many as one XNNPACK concatenate takes.
        filter_size = weight.meta["val"].numel()
        window_size = x.meta["val"][:, :, :depth].numel()
        windows_per_op = max(5, math.sqrt(frames * filter_size / window_size))

        def insert(op, *args):
            node = graph.call_function(op, args)
            node.meta = {**conv.meta, "val": compute_meta_val(node)}
            return node

        def cat(nodes, dim):
            if len(nodes) == 1:
                return nodes[0]
            return insert(ops.edge.aten.cat.default, nodes, dim)

        convs, outputs = [], []
        with graph.inserting_before(conv):
            starts = torch.arange(0, frames * stride[0], stride[0], device="cpu")
            for chunk in starts.tensor_split(math.ceil(frames / windows_per_op)):
                windows = [
                    insert(ops.edge.aten.slice_copy.Tensor, x, 2, i, i + depth)
                    for i in chunk.tolist()
                ]
                convs.append(insert(conv.target, cat(windows, 0), *conv.args[1:]))
                # One view and permute for the whole output can take more memory.
                shape = [len(chunk), batch, channels, height, width]
                output = insert(ops.edge.aten.view_copy.default, convs[-1], shape)
                dims = [1, 2, 0, 3, 4]
                outputs.append(insert(ops.edge.aten.permute_copy.default, output, dims))
            conv.replace_all_uses_with(cat(outputs, 2))
        return convs

    def _to_conv2d(self, conv: torch.fx.Node, flat_weight: torch.fx.Node) -> None:
        graph = conv.graph
        view = ops.edge.aten.view_copy.default
        x, _, bias, stride, padding, dilation, _, _, groups = conv.args
        val = x.meta["val"].flatten(1, 2)
        with graph.inserting_before(conv):
            merged = graph.call_function(view, (x, [-1, *val.shape[1:]]))
            merged.meta = {**x.meta, "val": val}
        # Channel c, frame d becomes channel c*D+d, so groups stay contiguous.
        spatial = [a[-2:] for a in (stride, padding, dilation)]
        conv.args = (merged, flat_weight, bias, *spatial, False, [0, 0], groups)
        conv.meta["val"] = conv.meta["val"].squeeze(2)

        # Restore the rank after single-use clamps, so FuseActivationPass can fold
        # them into the Conv2d. Views next to these reshapes stay. Without them the
        # readers get the channels-last result of the Conv2d, and lowering fails for
        # a dynamically quantized linear.
        tail = conv
        while len(tail.users) == 1:
            (user,) = tail.users
            if user.target not in FuseActivationPass.FUSEABLE_ACTIVATIONS:
                break
            user.meta["val"] = user.meta["val"].squeeze(2)
            tail = user
        val = tail.meta["val"].unsqueeze(2)
        with graph.inserting_after(tail):
            result = graph.call_function(view, (tail, [-1, *val.shape[1:]]))
            result.meta = {**tail.meta, "val": val}
        tail.replace_all_uses_with(result, lambda user: user is not result)

    def _to_linear(self, conv: torch.fx.Node, flat_weight: torch.fx.Node) -> None:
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
            reason = conv3d_rejection_reason(conv, self.exported_program)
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

            full = is_full_volume_conv3d(conv)
            if (weight, full) not in flat_weights:
                flat_weights[weight, full] = self._flat_weight(weight, full)
            replace = self._to_linear if full else self._to_conv2d
            for part in self._split_depth(conv):
                replace(part, flat_weights[weight, full])

        if not flat_weights:
            return PassResult(graph_module, False)
        graph.eliminate_dead_code()
        for weight in {w for w, _ in flat_weights}:
            if not weight.users:
                delete_constant_placeholder(self.exported_program, weight)
        graph_module.recompile()
        return super().call(graph_module)
