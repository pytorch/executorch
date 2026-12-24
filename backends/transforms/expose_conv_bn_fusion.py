# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch.fx import GraphModule, Node


def _single_user_input(node: Node) -> Node | None:
    if node.args and not node.kwargs:
        source = node.args[0]
        if (
            isinstance(source, Node)
            and source.op == "call_function"
            and len(source.users) == 1
        ):
            return source
    return None


def _permutation(node: Node, rank: int) -> list[int] | None:
    if len(node.args) != 2:
        return None
    dims = node.args[1]
    if not isinstance(dims, (list, tuple)) or len(dims) != rank:
        return None
    normalized = []
    for dim in dims:
        if type(dim) is not int or not -rank <= dim < rank:
            return None
        normalized.append(dim % rank)
    return normalized if len(set(normalized)) == rank else None


def expose_conv_bn_fusion(module: GraphModule) -> GraphModule:
    """Remove inverse ATen permute views between batched Conv1d and BatchNorm.

    Run before PT2E prepare so its existing Conv-BatchNorm fold sees adjacent
    operators. Copy variants and chains with additional uses are left alone.
    """
    graph = module.graph
    aten = torch.ops.aten
    changed = False
    for bn in list(graph.nodes):
        if bn.op != "call_function" or bn.target not in (
            aten.batch_norm.default,
            aten._native_batch_norm_legit_no_training.default,
        ):
            continue
        second = _single_user_input(bn)
        if second is None or second.target != aten.permute.default:
            continue
        first = _single_user_input(second)
        if first is None or first.target != aten.permute.default:
            continue
        conv = _single_user_input(first)
        if conv is None or conv.target != aten.conv1d.default:
            continue
        val = conv.meta.get("val")
        if (
            not isinstance(val, torch.Tensor)
            or val.ndim != 3
            or val.layout != torch.strided
        ):
            continue
        dims1, dims2 = _permutation(first, val.ndim), _permutation(second, val.ndim)
        if (
            dims1 is None
            or dims2 is None
            or [dims1[d] for d in dims2] != list(range(val.ndim))
        ):
            continue
        bn.replace_input_with(second, conv)
        graph.erase_node(second)
        graph.erase_node(first)
        changed = True
    if changed:
        graph.lint()
        module.recompile()
    return module
