# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections import Counter
from typing import List, Optional, Set, Tuple

import torch

from executorch.exir.pass_base import ExportPass, PassResult


class FoldZeroPadIntoLinear(ExportPass):
    """
    Fold a zero constant pad of the last dim into the linears that read it:
    linear(pad(x, (left, right)), W, b) becomes linear(x, W[:, left:left + n], b),
    n being x's last dim.

    QNN HTP computes a zero Pad feeding a FullyConnected wrongly when the padded
    tensor has a nonzero zero point: it pads with -zero_point * scale. A Pad
    alone or followed by another op is right.

    Not handled, so the pad stays in the following cases:
    - A pad with a non-linear user.
    - A pad that reaches the linear through another op.
    - A weight that is not a parameter.
    - A weight that is read elsewhere, e.g. a tied weight:

          linear_b.weight = linear_a.weight  # W: (64, 32)
          linear_a(pad(x, (0, 24))), linear_b(y)

      Folding linear_a needs its own copy W[:, 0:8], while linear_b still
      needs the full W. The model would then store the weight twice, and
      under QAT the copy and W would get separate gradients and drift apart,
      silently untying them.
    - Per-block linears, since slicing may break their block size.
    """

    _PAD_TARGETS = {
        torch.ops.aten.pad.default,
        torch.ops.aten.constant_pad_nd.default,
    }

    def __init__(self, per_block_linear_names: Optional[Set[str]] = None) -> None:
        super().__init__()
        self.per_block_linear_names = per_block_linear_names or set()

    def _last_dim_zero_pad(
        self,
        node: torch.fx.Node,
    ) -> Optional[Tuple[int, int]]:
        """
        Return (left, right) if node adds left zeros before and right zeros
        after the last dimension, and pads no other dimension.
        """

        def is_pad(node: torch.fx.Node) -> bool:
            return node.op == "call_function" and node.target in self._PAD_TARGETS

        def is_zero_constant_pad(node: torch.fx.Node) -> bool:
            if node.target == torch.ops.aten.pad.default:
                mode = (
                    node.args[2]
                    if len(node.args) > 2
                    else node.kwargs.get("mode", "constant")
                )
                value = node.args[3] if len(node.args) > 3 else node.kwargs.get("value")
                return mode == "constant" and value in (None, 0)

            value = node.args[2] if len(node.args) > 2 else node.kwargs.get("value", 0)
            return value == 0

        def pads_only_last_dim(padding: List[int]) -> bool:
            """Whether only the last dimension is padded.

            For an aten.pad argument like

                (left, right, top, bottom)

            padding[0:2] applies to the last dimension and padding[2:] applies to
            earlier dimensions.
            """
            return all(pad_value == 0 for pad_value in padding[2:])

        if not is_pad(node) or not is_zero_constant_pad(node):
            return None

        padding = list(node.args[1])
        # Symbolic padding comes from a dynamic shape.
        if not all(isinstance(pad_value, int) for pad_value in padding):
            return None
        left, right = padding[0], padding[1]

        # Weight slicing can only eliminate padding on the input dimension of a
        # linear, which corresponds to the last tensor dimension.
        if not pads_only_last_dim(padding):
            return None

        if (
            # Negative padding crops the input dimension, which cannot be folded
            # by slicing the linear weight.
            left < 0
            or right < 0
            # Ignore a no-op pad.
            or (left == 0 and right == 0)
        ):
            return None

        return left, right

    def _can_fold_pad_into_linear(
        self,
        linear: torch.fx.Node,
        padded_last_dim_size: int,
        parameters: Set[str],
        weight_reads: Counter,
    ) -> bool:
        if (
            linear.target != torch.ops.aten.linear.default
            or linear.name in self.per_block_linear_names
        ):
            return False

        weight = linear.args[1]
        return (
            isinstance(weight, torch.fx.Node)
            and weight.op == "get_attr"
            and weight.target in parameters
            and weight.meta["val"].dim() == 2
            and weight.meta["val"].shape[1] == padded_last_dim_size
            and weight_reads[weight.target] == 1
        )

    def _replace_weight(
        self,
        graph_module: torch.fx.GraphModule,
        weight: torch.fx.Node,
        start: int,
        size: int,
    ) -> None:
        owner_path, _, attr = weight.target.rpartition(".")
        original = graph_module.get_parameter(weight.target)
        # Keep a parameter trainable so QAT still updates the folded weight.
        graph_module.get_submodule(owner_path).register_parameter(
            attr,
            torch.nn.Parameter(
                original.detach()[:, start : start + size].clone(),
                requires_grad=original.requires_grad,
            ),
        )
        weight.meta["val"] = weight.meta["val"][:, start : start + size].clone()

    def call(self, graph_module: torch.fx.GraphModule):
        graph = graph_module.graph
        modified = False
        parameters = {name for name, _ in graph_module.named_parameters()}
        weight_reads = Counter(
            n.target for n in graph.nodes if n.op == "get_attr" for _ in n.users
        )

        for node in list(graph.nodes):
            if (last_dim_padding := self._last_dim_zero_pad(node)) is None:
                continue

            left, right = last_dim_padding

            input_node = node.args[0]
            pad_input_last_dim_size = input_node.meta["val"].shape[-1]
            if (
                not isinstance(pad_input_last_dim_size, int)
                or not node.users
                or not all(
                    self._can_fold_pad_into_linear(
                        user,
                        left + pad_input_last_dim_size + right,
                        parameters,
                        weight_reads,
                    )
                    for user in node.users
                )
            ):
                continue

            for linear in list(node.users):
                linear.replace_input_with(node, input_node)
                self._replace_weight(
                    graph_module, linear.args[1], left, pad_input_last_dim_size
                )

            graph.erase_node(node)
            modified = True

        if modified:
            graph_module.recompile()

        return PassResult(graph_module, modified)
