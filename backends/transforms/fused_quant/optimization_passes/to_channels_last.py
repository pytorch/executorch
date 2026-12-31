# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import operator
from typing import cast, Optional

import executorch.exir.dialects.fused_quant.ops  # noqa
from executorch.backends.transforms.fused_quant.graph_utils import (
    get_qparams_flat,
    get_qparams_from_node,
    insert_op_with_source_meta,
    insert_permute_copy,
)
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from executorch.frontends.fused_quant.colorer import is_colored
from torch import fx


def _view(source_op: fx.Node, tensor: fx.Node, shape: list[int]) -> fx.Node:
    return insert_op_with_source_meta(
        source_op,
        exir_ops.edge.aten.view_copy.default,
        (tensor, shape),
        inherit_source_identity=False,
    )


def _add_batch_dim(source_op: fx.Node, tensor: fx.Node) -> fx.Node:
    return _view(source_op, tensor, [1, *tensor.meta["val"].shape])


def _remove_batch_dim(source_op: fx.Node, tensor: fx.Node) -> fx.Node:
    return _view(source_op, tensor, list(tensor.meta["val"].shape[1:]))


def _permute_qparams(
    node: fx.Node,
    prefix: str,
    dims: list[int],
    add_batch_dim: bool = False,
) -> list[fx.node.Argument]:
    qparams = get_qparams_from_node(node, prefix)
    if qparams is None or qparams.is_per_tensor():
        return get_qparams_flat(node, prefix)

    scale, zero_point = qparams.scale, qparams.zero_point
    if add_batch_dim:
        scale = _add_batch_dim(node, scale)
        zero_point = _add_batch_dim(node, zero_point)
    return [
        insert_permute_copy(node, scale, dims),
        insert_permute_copy(node, zero_point, dims),
        qparams.dtype,
        qparams.quant_min,
        qparams.quant_max,
    ]


def _convert_convolution_to_channels_last(node: fx.Node) -> bool:
    """Convert a fused_quant.convolution node to fused_quant.convolution_channels_last.

    This function:
    1. Inserts permute nodes to convert inputs from NCHW -> NHWC
    2. Inserts permute nodes to convert weights from OIHW -> OHWI
    3. Replaces the convolution with convolution_channels_last
    4. Inserts permute node to convert output from NHWC -> NCHW
    """
    graph = node.graph

    inp = get_arg(node, "inp", fx.Node)
    weight = get_arg(node, "weight", fx.Node)

    inp_shape = inp.meta["val"].shape
    num_spatial_dims = len(inp_shape) - 2  # Subtract batch and channel dims

    # NCHW -> NHWC: (0, 2, 3, ..., n+1, 1)
    nchw_to_nhwc = [0] + list(range(2, num_spatial_dims + 2)) + [1]
    # NHWC -> NCHW: (0, n+1, 1, 2, ..., n)
    nhwc_to_nchw = [0, num_spatial_dims + 1] + list(range(1, num_spatial_dims + 1))
    # OIHW -> OHWI: (0, 2, 3, ..., n+1, 1)
    oihw_to_ohwi = [0] + list(range(2, num_spatial_dims + 2)) + [1]

    with graph.inserting_before(node):
        inp_nhwc = insert_permute_copy(node, inp, nchw_to_nhwc)
        weight_ohwi = insert_permute_copy(node, weight, oihw_to_ohwi)

        bias = get_arg(node, "bias", Optional[fx.Node])
        stride = get_arg(node, "stride", list[int])
        padding = get_arg(node, "padding", list[int])
        dilation = get_arg(node, "dilation", list[int])
        transposed = get_arg(node, "transposed", bool)
        output_padding = get_arg(node, "output_padding", list[int])
        groups = get_arg(node, "groups", int)

        new_args: tuple[fx.node.Argument, ...] = (
            inp_nhwc,
            weight_ohwi,
            bias,
            *_permute_qparams(node, "inp", nchw_to_nhwc),
            *_permute_qparams(node, "weight", oihw_to_ohwi),
            *get_qparams_flat(node, "bias"),
            *_permute_qparams(node, "out", nchw_to_nhwc),
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
        )
        conv_channels_last = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.convolution_channels_last.default,
            new_args,
            inherit_source_identity=True,
        )

        out_nchw = insert_permute_copy(node, conv_channels_last, nhwc_to_nchw)

    node.replace_all_uses_with(out_nchw)
    graph.erase_node(node)
    return True


def _convert_max_pool2d_with_indices_to_channels_last(node: fx.Node) -> bool:
    """Convert both max_pool2d_with_indices tuple outputs to channels-last."""
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    nchw_to_nhwc = [0, 2, 3, 1]
    nhwc_to_nchw = [0, 3, 1, 2]
    unbatched = inp.meta["val"].dim() == 3
    users = list(node.users)
    if any(
        user.target != operator.getitem or user.args[1] not in (0, 1) for user in users
    ):
        raise ValueError(
            "fused_quant.max_pool2d_with_indices must be consumed through "
            "getitem(0) or getitem(1)"
        )

    with graph.inserting_before(node):
        if unbatched:
            inp = _add_batch_dim(node, inp)
        inp_nhwc = insert_permute_copy(node, inp, nchw_to_nhwc)

        new_args: tuple[fx.node.Argument, ...] = (
            inp_nhwc,
            *_permute_qparams(node, "inp", nchw_to_nhwc, unbatched),
            *_permute_qparams(node, "out", nchw_to_nhwc, unbatched),
            get_arg(node, "kernel_size", list[int]),
            get_arg(node, "stride", list[int]),
            get_arg(node, "padding", list[int]),
            get_arg(node, "dilation", list[int]),
            get_arg(node, "ceil_mode", bool),
        )
        pool_channels_last = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.max_pool2d_with_indices_channels_last.default,
            new_args,
            inherit_source_identity=True,
        )

        for user in users:
            output_index = cast(int, user.args[1])
            output_nhwc = insert_op_with_source_meta(
                user,
                operator.getitem,
                (pool_channels_last, output_index),
                inherit_source_identity=True,
            )

            output_nchw = insert_permute_copy(node, output_nhwc, nhwc_to_nchw)
            if unbatched:
                output_nchw = _remove_batch_dim(node, output_nchw)
            user.replace_all_uses_with(output_nchw)
            graph.erase_node(user)

    graph.erase_node(node)
    return True


def _convert_avg_pool2d_to_channels_last(node: fx.Node) -> bool:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    nchw_to_nhwc = [0, 2, 3, 1]
    nhwc_to_nchw = [0, 3, 1, 2]
    unbatched = inp.meta["val"].dim() == 3

    with graph.inserting_before(node):
        if unbatched:
            inp = _add_batch_dim(node, inp)
        inp_nhwc = insert_permute_copy(node, inp, nchw_to_nhwc)

        new_args: tuple[fx.node.Argument, ...] = (
            inp_nhwc,
            *_permute_qparams(node, "inp", nchw_to_nhwc, unbatched),
            *_permute_qparams(node, "out", nchw_to_nhwc, unbatched),
            get_arg(node, "kernel_size", list[int]),
            get_arg(node, "stride", list[int]),
            get_arg(node, "padding", list[int]),
            get_arg(node, "ceil_mode", bool),
            get_arg(node, "count_include_pad", bool),
            get_arg(node, "divisor_override", Optional[int]),
        )
        pool_channels_last = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.avg_pool2d_channels_last.default,
            new_args,
            inherit_source_identity=True,
        )
        output_nchw = insert_permute_copy(node, pool_channels_last, nhwc_to_nchw)
        if unbatched:
            output_nchw = _remove_batch_dim(node, output_nchw)

    node.replace_all_uses_with(output_nchw)
    graph.erase_node(node)
    return True


def _convert_upsample_nearest2d_to_channels_last(node: fx.Node) -> bool:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    nchw_to_nhwc = [0, 2, 3, 1]
    nhwc_to_nchw = [0, 3, 1, 2]

    with graph.inserting_before(node):
        inp_nhwc = insert_permute_copy(node, inp, nchw_to_nhwc)
        new_args: tuple[fx.node.Argument, ...] = (
            inp_nhwc,
            *_permute_qparams(node, "inp", nchw_to_nhwc),
            *_permute_qparams(node, "out", nchw_to_nhwc),
            get_arg(node, "output_size", Optional[list[int]]),
            get_arg(node, "scale_factors", Optional[list[float]]),
        )
        upsample_channels_last = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
            new_args,
            inherit_source_identity=True,
        )
        output_nchw = insert_permute_copy(node, upsample_channels_last, nhwc_to_nchw)

    node.replace_all_uses_with(output_nchw)
    graph.erase_node(node)
    return True


def _convert_prelu_to_channels_last(node: fx.Node) -> bool:
    graph = node.graph
    inp = get_arg(node, "inp", fx.Node)
    ndim = inp.meta["val"].dim()
    if ndim < 2:
        # There is no channel dim.
        return False
    nchw_to_nhwc = [0, *range(2, ndim), 1]
    nhwc_to_nchw = [0, ndim - 1, *range(1, ndim - 1)]

    with graph.inserting_before(node):
        # The channels of a rank 2 input are already last.
        output = insert_op_with_source_meta(
            node,
            exir_ops.edge.fused_quant.prelu_channels_last.default,
            (
                insert_permute_copy(node, inp, nchw_to_nhwc) if ndim > 2 else inp,
                *_permute_qparams(node, "inp", nchw_to_nhwc),
                *_permute_qparams(node, "out", nchw_to_nhwc),
                get_arg(node, "weight", fx.Node),
            ),
            inherit_source_identity=True,
        )
        if ndim > 2:
            output = insert_permute_copy(node, output, nhwc_to_nchw)

    node.replace_all_uses_with(output)
    graph.erase_node(node)
    return True


class ToChannelsLast(ExportPass):
    """
    Convert fused quant convolution, pool and prelu ops to channels-last layout.

    This pass identifies:
        fused_quant.convolution (NCHW layout)
        fused_quant.max_pool2d_with_indices (NCHW layout)
        fused_quant.avg_pool2d (NCHW layout)
        fused_quant.upsample_nearest2d (NCHW layout)
        fused_quant.prelu (NCHW layout)

    and replaces it with:
        permute (NCHW->NHWC) -> fused_quant.convolution_channels_last -> permute (NHWC->NCHW)
        permute (NCHW->NHWC) -> fused_quant.max_pool2d_with_indices_channels_last
            -> getitem per live output -> permute (NHWC->NCHW)
        permute (NCHW->NHWC) -> fused_quant.avg_pool2d_channels_last
            -> permute (NHWC->NCHW)
        permute (NCHW->NHWC) -> fused_quant.upsample_nearest2d_channels_last
            -> permute (NHWC->NCHW)
        permute (NCHW->NHWC) -> fused_quant.prelu_channels_last
            -> permute (NHWC->NCHW)

    A prelu of a rank 0 or 1 input has no channel dim, so it is left as is.

    Unbatched pool inputs are viewed as a batch of 1 so the channels-last ops
    always see a leading batch dimension.

    For most backends, NHWC layout is more efficient than NCHW layout, so this optimization
    is applied in the fused_quant IR.
    """

    def call(self, graph_module: fx.GraphModule) -> PassResult:
        """
        Execute the channels-last optimization pass on the graph module.

        Args:
            graph_module: The graph module to transform.

        Returns:
            PassResult with the transformed graph module and modification status.
        """
        graph = graph_module.graph
        conversions = (
            (
                exir_ops.edge.fused_quant.convolution.default,
                _convert_convolution_to_channels_last,
            ),
            (
                exir_ops.edge.fused_quant.max_pool2d_with_indices.default,
                _convert_max_pool2d_with_indices_to_channels_last,
            ),
            (
                exir_ops.edge.fused_quant.avg_pool2d.default,
                _convert_avg_pool2d_to_channels_last,
            ),
            (
                exir_ops.edge.fused_quant.upsample_nearest2d.default,
                _convert_upsample_nearest2d_to_channels_last,
            ),
            (exir_ops.edge.fused_quant.prelu.default, _convert_prelu_to_channels_last),
        )

        modified = False
        # Each conversion returns whether it converted the node.
        for target, convert in conversions:
            for node in graph.find_nodes(op="call_function", target=target):
                if is_colored(node):
                    continue
                if convert(node):
                    modified = True

        if modified:
            graph_module.recompile()

        return PassResult(graph_module, modified)
