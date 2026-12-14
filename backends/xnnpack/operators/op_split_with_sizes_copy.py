# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from itertools import accumulate
from typing import cast, Dict, List

import torch
from executorch.backends.transforms import get_shape
from executorch.backends.xnnpack._passes.channels_last_tagged_reshape_pass import (
    ChannelsLastTaggedReshapePass,
)
from executorch.backends.xnnpack.operators.node_visitor import (
    NodeVisitor,
    register_node_visitor,
)
from executorch.backends.xnnpack.operators.quant_params import QuantParams
from executorch.backends.xnnpack.serialization.xnnpack_graph_schema import (
    XNNGraph,
    XNNStaticSlice,
    XNode,
)
from executorch.backends.xnnpack.utils.utils import (
    check_or_raise,
    get_input_node,
    PERM_NCHW_TO_NHWC,
)


@register_node_visitor
class SplitWithSizesCopyVisitor(NodeVisitor):
    target = "aten.split_with_sizes_copy.default"

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def define_node(
        self,
        node: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        debug_handle: int,
    ) -> None:
        input_node = get_input_node(node, 0)
        self.define_tensor(
            input_node,
            xnn_graph,
            vals_to_ids,
            quant_params=QuantParams.from_inputs(input_node, self._exported_program),
        )
        input_id = vals_to_ids[input_node]

        check_or_raise(
            "val" in input_node.meta,
            "Missing val in tensor metadata for input when serializing split_with_sizes_copy",
        )
        input_shape = get_shape(input_node)
        num_dims = len(input_shape)

        split_sizes = cast(List[int], node.args[1])
        dim = cast(int, node.args[2]) if len(node.args) > 2 else 0
        if dim < 0:
            dim += num_dims
        starts = [0] + list(accumulate(split_sizes))[:-1]
        is_nhwc = node.meta.get(ChannelsLastTaggedReshapePass.XNN_NHWC_NODE, False)

        for user in node.users:
            index = cast(int, user.args[1])
            self.define_tensor(
                user,
                xnn_graph,
                vals_to_ids,
                quant_params=QuantParams.from_outputs(user),
            )

            offsets = [0] * num_dims
            offsets[dim] = starts[index]
            sizes = list(input_shape)
            sizes[dim] = split_sizes[index]
            if is_nhwc:
                offsets = [offsets[i] for i in PERM_NCHW_TO_NHWC]
                sizes = [sizes[i] for i in PERM_NCHW_TO_NHWC]

            xnn_graph.xnodes.append(
                XNode(
                    xnode_union=XNNStaticSlice(
                        num_dims=num_dims,
                        offsets=offsets,
                        sizes=sizes,
                        input_id=input_id,
                        output_id=vals_to_ids[user],
                        flags=0,
                    ),
                    debug_handle=debug_handle,
                )
            )
