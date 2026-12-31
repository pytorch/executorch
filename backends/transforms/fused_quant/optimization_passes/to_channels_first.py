# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import operator
from typing import cast

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
from executorch.backends.transforms.fused_quant.graph_utils import (
    get_qparams_flat,
    get_qparams_from_node,
    insert_op_with_source_meta,
    insert_permute_copy,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.frontends.fused_quant.colorer import is_colored
from torch import fx
from torch.fx.passes.infra.pass_base import PassBase, PassResult


def _permute_qparams(
    node: fx.Node,
    prefix: str,
    dims: list[int],
) -> list[fx.node.Argument]:
    qparams = get_qparams_from_node(node, prefix)
    if qparams is None or qparams.is_per_tensor():
        return get_qparams_flat(node, prefix)

    scale = insert_permute_copy(node, qparams.scale, dims)
    zero_point = insert_permute_copy(node, qparams.zero_point, dims)
    return [
        scale,
        zero_point,
        qparams.dtype,
        qparams.quant_min,
        qparams.quant_max,
    ]


def _convert_convolution_to_channels_first(node: fx.Node) -> None:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    weight = get_arg(node, "weight", fx.Node)
    bias = get_arg(node, "bias", fx.Node | None)
    ndim = inp.meta["val"].ndim
    to_channels_first = [0, ndim - 1, *range(1, ndim - 1)]
    to_channels_last = [0, *range(2, ndim), 1]

    with graph.inserting_before(node):
        inp_channels_first = insert_permute_copy(node, inp, to_channels_first)
        weight_channels_first = insert_permute_copy(node, weight, to_channels_first)
        args: tuple[fx.node.Argument, ...] = (
            inp_channels_first,
            weight_channels_first,
            bias,
            *_permute_qparams(node, "inp", to_channels_first),
            *_permute_qparams(node, "weight", to_channels_first),
            *get_qparams_flat(node, "bias"),
            *_permute_qparams(node, "out", to_channels_first),
            get_arg(node, "stride"),
            get_arg(node, "padding"),
            get_arg(node, "dilation"),
            get_arg(node, "transposed"),
            get_arg(node, "output_padding"),
            get_arg(node, "groups"),
        )
        convolution = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.convolution.default,
            args,
            inherit_source_identity=True,
        )
        output = insert_permute_copy(node, convolution, to_channels_last)

    node.replace_all_uses_with(output)
    graph.erase_node(node)


def _convert_avg_pool2d_to_channels_first(node: fx.Node) -> None:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    to_channels_first = [0, 3, 1, 2]
    to_channels_last = [0, 2, 3, 1]

    with graph.inserting_before(node):
        inp_channels_first = insert_permute_copy(node, inp, to_channels_first)
        args: tuple[fx.node.Argument, ...] = (
            inp_channels_first,
            *_permute_qparams(node, "inp", to_channels_first),
            *_permute_qparams(node, "out", to_channels_first),
            get_arg(node, "kernel_size"),
            get_arg(node, "stride"),
            get_arg(node, "padding"),
            get_arg(node, "ceil_mode"),
            get_arg(node, "count_include_pad"),
            get_arg(node, "divisor_override"),
        )
        pool = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.avg_pool2d.default,
            args,
            inherit_source_identity=True,
        )
        output = insert_permute_copy(node, pool, to_channels_last)

    node.replace_all_uses_with(output)
    graph.erase_node(node)


def _convert_max_pool2d_with_indices_to_channels_first(node: fx.Node) -> None:
    users = list(node.users)
    if any(
        user.target is not operator.getitem or user.args[1] not in (0, 1)
        for user in users
    ):
        raise ValueError(
            "fused_quant.max_pool2d_with_indices_channels_last must be consumed "
            "through getitem(0) or getitem(1)"
        )

    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    to_channels_first = [0, 3, 1, 2]
    to_channels_last = [0, 2, 3, 1]
    with graph.inserting_before(node):
        inp_channels_first = insert_permute_copy(node, inp, to_channels_first)
        args: tuple[fx.node.Argument, ...] = (
            inp_channels_first,
            *_permute_qparams(node, "inp", to_channels_first),
            *_permute_qparams(node, "out", to_channels_first),
            get_arg(node, "kernel_size"),
            get_arg(node, "stride"),
            get_arg(node, "padding"),
            get_arg(node, "dilation"),
            get_arg(node, "ceil_mode"),
        )
        pool = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.max_pool2d_with_indices.default,
            args,
            inherit_source_identity=True,
        )

        for user in users:
            output_index = cast(int, user.args[1])
            output_channels_first = insert_op_with_source_meta(
                user,
                operator.getitem,
                (pool, output_index),
                inherit_source_identity=True,
            )
            output = insert_permute_copy(node, output_channels_first, to_channels_last)
            user.replace_all_uses_with(output)
            graph.erase_node(user)

    graph.erase_node(node)


def _convert_upsample_nearest2d_to_channels_first(node: fx.Node) -> None:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    to_channels_first = [0, 3, 1, 2]
    to_channels_last = [0, 2, 3, 1]

    with graph.inserting_before(node):
        inp_channels_first = insert_permute_copy(node, inp, to_channels_first)
        args: tuple[fx.node.Argument, ...] = (
            inp_channels_first,
            *_permute_qparams(node, "inp", to_channels_first),
            *_permute_qparams(node, "out", to_channels_first),
            get_arg(node, "output_size"),
            get_arg(node, "scale_factors"),
        )
        upsample = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.upsample_nearest2d.default,
            args,
            inherit_source_identity=True,
        )
        output = insert_permute_copy(node, upsample, to_channels_last)

    node.replace_all_uses_with(output)
    graph.erase_node(node)


def _convert_prelu_to_channels_first(node: fx.Node) -> None:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    weight = get_arg(node, "weight", fx.Node)
    ndim = inp.meta["val"].ndim
    slope_shape = weight.meta["val"].shape
    if (
        len(slope_shape) > ndim
        or any(size != 1 for size in slope_shape[:-1])
        # aten.prelu treats an input of rank 0 or 1 as a single channel.
        or (ndim < 2 and slope_shape.numel() != 1)
    ):
        raise ValueError(
            f"Cannot convert {node.name} to channels-first: aten.prelu takes a scalar "
            f"or one slope per channel, got slopes of shape {tuple(slope_shape)} for a "
            f"rank {ndim} input"
        )
    to_channels_first = list(range(ndim))
    if ndim > 2:
        to_channels_first.insert(1, to_channels_first.pop())
    to_channels_last = [0, *range(2, ndim), 1]

    with graph.inserting_before(node):
        if len(slope_shape) > 1:
            weight = insert_op_with_source_meta(
                node,
                exir_ops.edge.aten.view_copy.default,
                (weight, [slope_shape[-1]]),
                inherit_source_identity=False,
            )
        # Up to rank 2, the channels are in the same dim either way.
        output = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.prelu.default,
            (
                insert_permute_copy(node, inp, to_channels_first) if ndim > 2 else inp,
                *_permute_qparams(node, "inp", to_channels_first),
                *_permute_qparams(node, "out", to_channels_first),
                weight,
            ),
            inherit_source_identity=True,
        )
        if ndim > 2:
            output = insert_permute_copy(node, output, to_channels_last)

    node.replace_all_uses_with(output)
    graph.erase_node(node)


class ToChannelsFirst(PassBase):
    """Canonicalize channels-last fused ops to channels-first fused ops."""

    def call(self, graph_module: fx.GraphModule) -> PassResult:
        graph = graph_module.graph
        conversions = (
            (
                exir_ops.edge.fused_quant.convolution_channels_last.default,
                _convert_convolution_to_channels_first,
            ),
            (
                exir_ops.edge.fused_quant.max_pool2d_with_indices_channels_last.default,
                _convert_max_pool2d_with_indices_to_channels_first,
            ),
            (
                exir_ops.edge.fused_quant.avg_pool2d_channels_last.default,
                _convert_avg_pool2d_to_channels_first,
            ),
            (
                exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
                _convert_upsample_nearest2d_to_channels_first,
            ),
            (
                exir_ops.edge.fused_quant.prelu_channels_last.default,
                _convert_prelu_to_channels_first,
            ),
        )

        modified = False
        for target, convert in conversions:
            for node in list(graph.find_nodes(op="call_function", target=target)):
                if is_colored(node):
                    continue
                convert(node)
                modified = True

        if modified:
            graph.eliminate_dead_code()
            graph.lint()
            graph_module.recompile()
        return PassResult(graph_module, modified)
