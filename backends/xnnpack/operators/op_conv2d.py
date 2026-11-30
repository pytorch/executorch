# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import replace
from typing import cast, Dict, List

import torch
from executorch.backends.transforms import get_shape
from executorch.backends.xnnpack._passes.fuse_activation_pass import FuseActivationPass
from executorch.backends.xnnpack._passes.fuse_pad_into_conv_pass import (
    FusePadIntoConvPass,
)
from executorch.backends.xnnpack.operators.node_visitor import (
    get_tensor_value,
    NodeVisitor,
    register_node_visitor,
)
from executorch.backends.xnnpack.operators.quant_params import QuantParams
from executorch.backends.xnnpack.serialization.xnnpack_graph_schema import (
    XNNConv2d,
    XNNConvert,
    XNNConvTranspose2d,
    XNNDatatype,
    XNNDepthwiseConv2d,
    XNNGraph,
    XNNNodeConv,
    XNode,
    XValue,
)
from executorch.backends.xnnpack.utils.utils import check_or_raise, get_input_node

from executorch.backends.xnnpack.utils.xnnpack_constants import XNN_INVALID_VALUE_ID


@register_node_visitor
class Conv2d(NodeVisitor):
    target = "aten.convolution.default"

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def define_node(
        self,
        node: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        debug_handle: int,
    ) -> None:
        kwargs = {}
        # input
        input_node = get_input_node(node, 0)
        input_quant_params = QuantParams.from_inputs(input_node, self._exported_program)
        self.define_tensor(
            input_node,
            xnn_graph,
            vals_to_ids,
            convert_to_nhwc=True,
            quant_params=input_quant_params,
        )  # NHWC input
        kwargs["input1_id"] = vals_to_ids[get_input_node(node, 0)]

        # filter shape for pytorch convolution is (oc, inc/groups, height, width),
        # filter shape for pytorch transpose convolution is (inc, oc/groups, height, width),
        # shape for xnnpack convolution is (oc, height, width, inc/groups),
        # shape for xnnpack transpose convolution is (oc, height, width, inc/groups),
        # to convert to the proper shape, this is essentially a NCHW to NHWC conversion
        kernel_node = get_input_node(node, 1)
        kernel_shape = get_shape(kernel_node)
        groups = cast(int, node.args[8])
        is_transpose = node.args[6]

        if is_transpose:
            group_input_channels = int(kernel_shape[0] / groups)
            group_output_channels = kernel_shape[1]
        else:
            group_input_channels = kernel_shape[1]
            group_output_channels = int(kernel_shape[0] / groups)

        # XNNPACK expects the kernel's N and C dimensions to be swapped for
        # Depthwise Convolution, which occurs under the following conditions:
        # 1) groups = input_channels (i.e. group_input_channels = 1)
        # 2) output_channels is a positive integer multiple of input channels
        is_depthwise_conv = (
            (group_input_channels == 1)
            and (group_output_channels % group_input_channels == 0)
            and not is_transpose
        )
        weight_quant_params = QuantParams.from_weights(
            kernel_node, self._exported_program
        )

        if weight_quant_params is not None and weight_quant_params.per_channel:
            if is_transpose:
                check_or_raise(
                    weight_quant_params.axis == 1 and groups == 1,
                    "XNNPACK currently only supports per output channel quantization with groups == 1 for transpose convolutions",
                )
            elif is_depthwise_conv:
                check_or_raise(
                    weight_quant_params.axis == 0,
                    "XNNPACK currently only supports per input channel quantization for depthwise convolutions",
                )
        self.define_tensor(
            kernel_node,
            xnn_graph,
            vals_to_ids,
            convert_to_nhwc=True,
            swap_in_out_for_weights=is_depthwise_conv or is_transpose,
            quant_params=weight_quant_params,
            groups=groups if is_transpose else 1,
            force_fp32=kernel_node.meta["val"].dtype != torch.bfloat16,
        )
        kwargs["filter_id"] = vals_to_ids[get_input_node(node, 1)]

        # output
        output_min_max = FuseActivationPass.get_fused_activation(node)
        output_quant_params = QuantParams.from_outputs(node)
        self.define_tensor(
            node,
            xnn_graph,
            vals_to_ids,
            convert_to_nhwc=True,
            quant_params=output_quant_params,
        )  # NHWC output
        kwargs["output_id"] = vals_to_ids[node]

        # bias
        kwargs["bias_id"] = XNN_INVALID_VALUE_ID
        if node.args[2] is not None:
            # If there is a bias
            bias_node = get_input_node(node, 2)
            bias_quant_params = QuantParams.from_bias(
                bias_node, weight_quant_params, input_quant_params
            )

            shared_bf16_bias = (
                bias_node.meta["val"].dtype == torch.bfloat16
                and len(bias_node.users) > 1
            )
            # Keep the fp32 copy private so other consumers still get bf16.
            bias_ids = {} if shared_bf16_bias else vals_to_ids
            self.define_tensor(
                bias_node,
                xnn_graph,
                bias_ids,
                convert_to_nhwc=False,
                quant_params=bias_quant_params,
                force_fp32=True,
            )
            kwargs["bias_id"] = bias_ids[bias_node]

        stride = cast(List[int], node.args[3])
        padding = cast(List[int], node.args[4])
        dilation = cast(List[int], node.args[5])
        output_padding = cast(List[int], node.args[7])
        # ATen broadcasts a single spatial value over every spatial dim, so any of
        # these may arrive with length 1 for a 2d convolution.
        if len(stride) == 1:
            stride = stride + stride
        if len(padding) == 1:
            padding = padding + padding
        if len(dilation) == 1:
            dilation = dilation + dilation
        if len(output_padding) == 1:
            output_padding = output_padding + output_padding

        check_or_raise(
            len(stride) == 2, "XNNPACK currently only supports 2D convolution"
        )
        (
            kwargs["padding_top"],
            kwargs["padding_right"],
            kwargs["padding_bottom"],
            kwargs["padding_left"],
        ) = FusePadIntoConvPass.get_fused_padding(node) or (
            padding[0],
            padding[1],
            padding[0],
            padding[1],
        )
        kwargs["kernel_height"] = kernel_shape[2]
        kwargs["kernel_width"] = kernel_shape[3]
        kwargs["subsampling_height"] = stride[0]
        kwargs["subsampling_width"] = stride[1]
        kwargs["dilation_height"] = dilation[0]
        kwargs["dilation_width"] = dilation[1]
        kwargs["group_input_channels"] = group_input_channels
        kwargs["group_output_channels"] = group_output_channels
        kwargs["groups"] = groups
        kwargs["adjustment_height"] = output_padding[0]
        kwargs["adjustment_width"] = output_padding[1]
        kwargs["flags"] = 0

        if is_depthwise_conv:
            conv_node_type = XNNDepthwiseConv2d
        elif is_transpose:
            conv_node_type = XNNConvTranspose2d
        else:
            conv_node_type = XNNConv2d

        conv = conv_node_type(**kwargs)
        xnn_graph.xnodes.append(
            XNode(
                xnode_union=conv,
                debug_handle=debug_handle,
                output_min_max=output_min_max,
            )
        )
        self._round_bf16_output(xnn_graph, conv, debug_handle)

    @staticmethod
    def _round_bf16_output(
        xnn_graph: XNNGraph, conv: XNNNodeConv, debug_handle: int
    ) -> None:
        output = get_tensor_value(xnn_graph.xvalues[conv.output_id])
        weight = get_tensor_value(xnn_graph.xvalues[conv.filter_id])
        if (
            output.datatype != XNNDatatype.xnn_datatype_bf16
            or weight.datatype != XNNDatatype.xnn_datatype_bf16
        ):
            return

        # Preserve the bf16 rounding before an fp32 consumer such as BatchNorm.
        conv.output_id = len(xnn_graph.xvalues)
        accumulator = replace(
            output,
            datatype=XNNDatatype.xnn_datatype_fp32,
            id_out=conv.output_id,
            external_id=XNN_INVALID_VALUE_ID,
            flags=0,
        )
        xnn_graph.xvalues.append(XValue(accumulator))
        xnn_graph.xnodes.append(
            XNode(
                xnode_union=XNNConvert(
                    input_id=conv.output_id, output_id=output.id_out, flags=0
                ),
                debug_handle=debug_handle,
            )
        )
