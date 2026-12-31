# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from typing import Callable, cast, List, Optional, Tuple

import torch
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import statically_known_true

_DEQUANT_OPS: Tuple[torch._ops.OpOverload] = (
    torch.ops.quantized_decomposed.dequantize_per_tensor.default,
    torch.ops.quantized_decomposed.dequantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
)
_QUANT_OPS: Tuple[torch._ops.OpOverload] = (
    torch.ops.quantized_decomposed.quantize_per_tensor.default,
    torch.ops.quantized_decomposed.quantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
)


def eliminate_dq_q(
    graph_module: GraphModule,
    dequant_nodes: List[torch.fx.Node],
    *,
    skip_replacement: Optional[Callable[[torch.fx.Node, torch.fx.Node], bool]] = None,
) -> None:
    for node in dequant_nodes:
        assert node.target in _DEQUANT_OPS
        for user in list(node.users):
            if user.target in _QUANT_OPS:
                # Drop the input arg and check that the qparams are the same.
                qparams_dq = list(node.args)[1:]
                qparams_q = list(user.args)[1:]
                if qparams_dq != qparams_q:
                    continue
                replacement = cast(torch.fx.Node, node.args[0])
                if skip_replacement is not None and skip_replacement(user, replacement):
                    continue
                user.replace_all_uses_with(replacement)


def _is_returned_copy_of_input(node: torch.fx.Node) -> bool:
    """
    The input can be a buffer or a user input that is mutated later. Its copy
    then holds the old value, so the two cannot share one graph output.
    """
    return node.args[0].op == "placeholder" and any(
        user.op == "output" for user in node.users
    )


class RemoveNoopPass(ExportPass):
    """
    Removes noops that pass through arguments.
    """

    def call(self, graph_module: GraphModule) -> PassResult:

        # In this list we'll collect all the dequant nodes that are inputs to ops that
        # are removed in this pass and later check for redundant dq->q patterns and
        # remove them.
        dequant_nodes = []

        for node in graph_module.graph.nodes:
            if node.op != "call_function":
                continue

            if node.target == torch.ops.aten.copy.default and len(node.args) == 2:
                # Each run_decompositions in to_edge_transform_and_lower unlifts
                # the program, which writes every mutated user input back with
                # copy_(input, new_value); refunctionalized, that is
                # copy(input, new_value). Upstream drops it for buffers but not
                # for user inputs, so it keeps an index update of an input from
                # being reinplaced. index_put keeps its self's representation,
                # quantization included, so copying its result back into that
                # same tensor is a no-op. Other copies are kept: their metadata
                # alone cannot show that two tensors share quantization
                # parameters.
                dst, src = node.args
                if (
                    src.target == torch.ops.aten.index_put.default
                    and src.args[0] is dst
                    and all(
                        statically_known_true(dst_stride == src_stride)
                        for dst_stride, src_stride in zip(
                            dst.meta["val"].stride(), src.meta["val"].stride()
                        )
                    )
                ):
                    node.replace_all_uses_with(src)
                continue

            if node.target not in (
                torch.ops.aten.to.dtype,
                torch.ops.aten.slice_copy.Tensor,
            ):
                continue

            orig_tensor = node.args[0].meta["val"]

            if orig_tensor is node.meta["val"]:
                # If the graph is quantized, we must remove the entire pattern consisting of dq->op->q.
                # Otherwise, removing only the op will suffice.
                if node.args[0].target in _DEQUANT_OPS:
                    dequant_nodes += [node.args[0]]
                node.replace_all_uses_with(node.args[0])
                continue

            if (
                node.target == torch.ops.aten.slice_copy.Tensor
                and not _is_returned_copy_of_input(node)
            ):
                output_tensor = node.meta["val"]
                # Only do this check if all dims are static on both sides.
                # The output may contain unbacked SymInts (e.g. from
                # data-dependent slicing with .item()), so we must check
                # both tensors before comparing shapes.
                if all(isinstance(dim, int) for dim in orig_tensor.size()) and all(
                    isinstance(dim, int) for dim in output_tensor.size()
                ):
                    if orig_tensor.shape == output_tensor.shape:
                        # If the graph is quantized, we must remove the entire pattern consisting of dq->op->q.
                        # Otherwise, removing only the op will suffice.
                        if node.args[0].target in _DEQUANT_OPS:
                            dequant_nodes += [node.args[0]]
                        node.replace_all_uses_with(node.args[0])

        graph_module.graph.eliminate_dead_code()
        eliminate_dq_q(graph_module, dequant_nodes)
        graph_module.graph.lint()
        graph_module.graph.eliminate_dead_code()

        return PassResult(graph_module, True)


class RemoveToCopyPass(ExportPass):
    """
    Removes _to_copy that pass through arguments.
    """

    def call(self, graph_module: GraphModule) -> PassResult:
        for node in graph_module.graph.nodes:
            if node.op != "call_function":
                continue

            if node.target not in (torch.ops.aten._to_copy.default,):
                continue

            orig_tensor = node.args[0].meta["val"]

            if (
                orig_tensor.dtype == node.meta["val"].dtype
                and orig_tensor.device == node.meta["val"].device
                and orig_tensor.shape == node.meta["val"].shape
                and orig_tensor.stride() == node.meta["val"].stride()
                and not _is_returned_copy_of_input(node)
            ):
                node.replace_all_uses_with(node.args[0])

        graph_module.graph.eliminate_dead_code()
        graph_module.graph.lint()

        return PassResult(graph_module, True)
