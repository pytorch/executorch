# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import warnings
from typing import Dict

import executorch.backends.qualcomm.python.PyQnnManagerAdaptor as PyQnnManager

import torch
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import QCOM_DATA

from .node_visitor import NodeVisitor
from .node_visitor_manager import register_node_visitor
from .qnn_constants import OpResizeNearestNeighbor, QNN_OP_PACKAGE_NAME_QTI_AISW


@register_node_visitor
class ResizeBilinear(NodeVisitor):
    target = ["aten.upsample_nearest2d.default", "aten.upsample_nearest2d.vec"]

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def define_node(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[torch.fx.Node, PyQnnManager.TensorWrapper],
    ) -> PyQnnManager.PyQnnOpWrapper:
        input_node = self.get_node(node.args[0])
        # The output size comes from a dynamic shape, it is not known here.
        if len(node.all_input_nodes) > 1:
            return

        # PyTorch rounds in float32, or steps by 1 / scale_factor. The index is the
        # one of HTP, which is exact. LPAI also rounds, but in another way.
        _, (h, w) = self.get_dynamic_dimension(input_node.meta["val"].shape[2:])
        pixels = torch.arange(float(h * w)).view(1, 1, h, w)
        resized = node.target(pixels, *node.args[1:])
        index = [torch.arange(o) * i // o for i, o in zip((h, w), resized.shape[2:])]
        if not resized.equal(pixels[:, :, index[0]][..., index[1]]):
            warnings.warn(
                "[QNN Delegate Op Builder]: QNN would read other pixels than PyTorch, fall back op",
                stacklevel=1,
            )
            return

        input_tensor = self.get_tensor(input_node, node)
        input_tensor_wrapper = self.define_tensor(
            input_node,
            node,
            input_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        output_tensor = self.get_tensor(node, node)
        output_tensor_wrapper = self.define_tensor(
            node,
            node,
            output_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        resize_nearest_op = PyQnnManager.PyQnnOpWrapper(
            node.name,
            QNN_OP_PACKAGE_NAME_QTI_AISW,
            OpResizeNearestNeighbor.op_name,
        )
        resize_nearest_op.AddInputTensors([input_tensor_wrapper])
        resize_nearest_op.AddOutputTensors([output_tensor_wrapper])
        # align_corners is guaranteed to be false
        resize_nearest_op.AddScalarParam(
            OpResizeNearestNeighbor.param_align_corners,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_BOOL_8,
            {QCOM_DATA: False},
        )
        resize_nearest_op.AddScalarParam(
            OpResizeNearestNeighbor.param_half_pixel_centers,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_BOOL_8,
            # A whole factor keeps True: the pixels are the same, and False breaks 144 to
            # 432 on SM8350 in fp16. LPAI rounds the position, GPU and DSP were not tested:
            # they keep True (https://github.com/pytorch/executorch/issues/27224).
            {
                QCOM_DATA: self.backend_type != QnnExecuTorchBackendType.kHtpBackend
                or all(o % i == 0 for i, o in zip((h, w), resized.shape[2:]))
            },
        )

        return resize_nearest_op
