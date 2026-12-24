# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict

import torch

from executorch.backends.xnnpack._passes.channels_last_tagged_reshape_pass import (
    ChannelsLastTaggedReshapePass,
)
from executorch.backends.xnnpack.operators.node_visitor import (
    get_tensor_value,
    NodeVisitor,
    register_node_visitor,
)
from executorch.backends.xnnpack.serialization.xnnpack_graph_schema import (
    XNNGraph,
    XNNPReLU,
    XNNStaticReshape,
    XNNTensorValue,
    XNode,
    XValue,
)

from executorch.backends.xnnpack.utils.utils import get_input_node
from executorch.backends.xnnpack.utils.xnnpack_constants import XNN_INVALID_VALUE_ID


@register_node_visitor
class PReLUVisitor(NodeVisitor):
    target = "aten.prelu.default"

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def define_node(
        self,
        node: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        debug_handle: int,
    ) -> None:
        self.define_nodes_tensor_inputs_outputs(node, xnn_graph, vals_to_ids)

        # input
        input_id = vals_to_ids[get_input_node(node, 0)]
        weight_id = vals_to_ids[get_input_node(node, 1)]

        # XNNPACK broadcasts the weight from the last dim, while PReLU has one
        # value per channel, which is dim 1 in NCHW.
        num_trailing_dims = node.meta["val"].dim() - 2
        is_nhwc = node.meta.get(ChannelsLastTaggedReshapePass.XNN_NHWC_NODE, False)
        weight = get_tensor_value(xnn_graph.xvalues[weight_id])
        if not is_nhwc and num_trailing_dims > 0 and weight.dims != [1]:
            new_shape = weight.dims + [1] * num_trailing_dims
            reshaped_id = len(xnn_graph.xvalues)
            xnn_graph.xvalues.append(
                XValue(
                    xvalue_union=XNNTensorValue(
                        datatype=weight.datatype,
                        num_dims=len(new_shape),
                        dims=new_shape,
                        external_id=XNN_INVALID_VALUE_ID,
                        constant_buffer_idx=0,
                        flags=0,
                        id_out=reshaped_id,
                    )
                )
            )
            xnn_graph.xnodes.append(
                XNode(
                    xnode_union=XNNStaticReshape(
                        num_dims=len(new_shape),
                        new_shape=new_shape,
                        input_id=weight_id,
                        output_id=reshaped_id,
                        flags=0,
                    ),
                    debug_handle=debug_handle,
                )
            )
            weight_id = reshaped_id

        # output
        output_id = vals_to_ids[node]

        ser_node = XNode(
            xnode_union=XNNPReLU(
                input1_id=input_id,
                input2_id=weight_id,
                output_id=output_id,
                flags=0,
            ),
            debug_handle=debug_handle,
        )
        xnn_graph.xnodes.append(ser_node)
