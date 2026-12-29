# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm._passes.arm_pass import ArmOpTargetedPass
from executorch.backends.arm._passes.arm_pass_utils import create_shape_node
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import PassResult
from torch.fx import GraphModule, Node

tosa = exir_ops.backend.tosa


class FuseConvPaddingPass(ArmOpTargetedPass):
    """Fold real-zero spatial padding into TOSA convolutions.

    The following patterns use CONV for CONV2D or DEPTHWISE_CONV2D.

    - PAD → CONV
        Add the spatial padding directly to the convolution.
    - PAD → TRANSPOSE → CONV
        Retain the transpose and remap the padding dimensions.
    - PAD → RESHAPE → CONV
        Retain the reshape and update its output shape for the
        unpadded input. Only allow reshapes that move singleton
        dimensions while preserving the sizes and order of all
        non-singleton dimensions.

    Require static, nonnegative spatial padding and a fill value equal to
    the convolution's input zero point (zero for floating point). Preserve
    existing convolution padding and other consumers of the original nodes.
    Convolutions sharing a layout transform reuse its unpadded copy.

    """

    _passes_required_after = set()
    target_ops = (tosa.CONV2D.default, tosa.DEPTHWISE_CONV2D.default)

    def should_run_pass(self, graph_module: GraphModule) -> bool:
        """Require both an explicit PAD and a supported convolution."""
        pads = graph_module.graph.find_nodes(
            op="call_function", target=tosa.PAD.default, sort=False
        )
        return bool(pads) and super().should_run_pass(graph_module)

    def call(self, graph_module: GraphModule) -> PassResult:
        """Fuse eligible convolutions and remove newly unused nodes."""
        graph = graph_module.graph
        replacements: dict[Node, Node] = {}
        modified = False
        # Insert each shared transform before its earliest eligible consumer.
        convolutions = sorted(
            node
            for target in self.target_ops
            for node in graph.find_nodes(op="call_function", target=target, sort=False)
        )
        for node in convolutions:
            modified |= self._fuse(node, replacements)
        if modified:
            graph.eliminate_dead_code()
            graph.lint()
            graph_module.recompile()
        return PassResult(graph_module, modified)

    @staticmethod
    def _constant_shape(value: object, length: int) -> list[int] | None:
        if isinstance(value, Node):
            if value.target != tosa.CONST_SHAPE.default:
                return None
            value = value.args[0]
        if not isinstance(value, (list, tuple)) or len(value) != length:
            return None
        if any(type(dim) is not int for dim in value):
            return None
        return list(value)

    @staticmethod
    def _static_shape(node: object) -> list[int] | None:
        if not isinstance(node, Node):
            return None
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.ndim != 4:
            return None
        if any(type(dim) is not int or dim <= 0 for dim in value.shape):
            return None
        return list(value.shape)

    def _spatial_padding(self, pad: Node, conv_input: Node) -> list[int] | None:
        """Map PAD pairs to NHWC and reject padding on batch or channels.

        A padded axis cannot be a singleton, so matching non-singleton
        dimensions in order accounts for every padded axis in a reshape.

        """
        source_shape = self._static_shape(pad.args[0])
        padded_shape = self._static_shape(pad)
        input_shape = self._static_shape(conv_input)
        padding = self._constant_shape(pad.args[1], 8)
        if source_shape is None or padded_shape is None or input_shape is None:
            return None
        if padding is None or min(padding) < 0:
            return None
        pairs = [padding[i : i + 2] for i in range(0, 8, 2)]
        if padded_shape != [s + sum(p) for s, p in zip(source_shape, pairs)]:
            return None

        if conv_input.target == tosa.TRANSPOSE.default:
            perms = (
                conv_input.args[1]
                if len(conv_input.args) > 1
                else conv_input.kwargs.get("perms")
            )
            axes = self._constant_shape(perms, 4)
            if axes is None or sorted(axes) != [0, 1, 2, 3]:
                return None
            pairs = [pairs[i] for i in axes]
        elif conv_input.target == tosa.RESHAPE.default:
            if self._constant_shape(conv_input.args[1], 4) != input_shape:
                return None
            sizes = [size for size in padded_shape if size != 1]
            if sizes != [size for size in input_shape if size != 1]:
                return None
            non_singleton_pairs = (
                pair for size, pair in zip(padded_shape, pairs) if size != 1
            )
            pairs = [
                [0, 0] if size == 1 else next(non_singleton_pairs)
                for size in input_shape
            ]

        batch, height, width, channels = pairs
        if any(batch + channels):
            return None
        return height + width

    def _fused_padding(self, conv: Node, extra: list[int]) -> list[int] | None:
        """Combine padding only if each side is smaller than the dilated kernel.

        Larger padding can produce output windows containing only padding.

        """
        weight = self._static_shape(conv.args[1])
        existing = self._constant_shape(conv.args[3], 4)
        dilation = self._constant_shape(conv.args[5], 2)
        if weight is None or existing is None or dilation is None or min(existing) < 0:
            return None
        kernel = weight[1:3] if conv.target == tosa.CONV2D.default else weight[:2]
        height, width = [(k - 1) * d + 1 for k, d in zip(kernel, dilation)]
        fused = [a + b for a, b in zip(existing, extra)]
        if max(fused[:2]) >= height or max(fused[2:]) >= width:
            return None
        return fused

    @staticmethod
    def _copy_transform(conv: Node, source: Node, extra: list[int]) -> Node:
        """Copy the layout transform for the unpadded input."""
        transform = conv.all_input_nodes[0]
        shape = list(transform.meta["val"].shape)
        shape[1] -= sum(extra[:2])
        shape[2] -= sum(extra[2:])
        graph = conv.graph
        with graph.inserting_before(conv):
            replacement = graph.node_copy(transform)
        replacement.update_arg(0, source)
        if transform.target == tosa.RESHAPE.default:
            with graph.inserting_before(replacement):
                shape_node = create_shape_node(
                    graph, tosa.CONST_SHAPE.default, args=(shape,)
                )
            shape_node.meta["val"] = shape
            replacement.update_arg(1, shape_node)
        replacement.meta["val"] = transform.meta["val"].new_empty(shape)
        return replacement

    def _fuse(self, conv: Node, replacements: dict[Node, Node]) -> bool:
        """Check the full pattern before changing the convolution's inputs."""
        conv_input = conv.args[0]
        if not isinstance(conv_input, Node):
            return False
        has_transform = conv_input.target in (
            tosa.TRANSPOSE.default,
            tosa.RESHAPE.default,
        )
        pad = conv_input.args[0] if has_transform else conv_input
        if not isinstance(pad, Node) or pad.target != tosa.PAD.default:
            return False

        source, _, fill = pad.args
        if not isinstance(source, Node) or not isinstance(fill, Node):
            return False
        if fill.target != tosa.CONST.default:
            return False
        values = fill.args[0]
        input_zp = conv.args[6]
        if not isinstance(values, (list, tuple)) or tuple(values) != (input_zp,):
            return False
        extra = self._spatial_padding(pad, conv_input)
        if extra is None:
            return False
        fused = self._fused_padding(conv, extra)
        if fused is None:
            return False

        if has_transform:
            if conv_input not in replacements:
                replacements[conv_input] = self._copy_transform(conv, source, extra)
            source = replacements[conv_input]
        conv.update_arg(0, source)
        conv.update_arg(3, fused)
        return True
