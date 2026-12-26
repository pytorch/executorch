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
from .qnn_constants import (
    OpConvert,
    OpResizeNearestNeighbor,
    QNN_OP_PACKAGE_NAME_QTI_AISW,
)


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

        # PyTorch rounds in float32, or steps by 1 / scale_factor. HTP mostly steps
        # exactly, but can read earlier pixels in a shrink by 24.x, 32.x, 40.x and so on.
        # The formula only finds these sizes. LPAI rounds in another way.
        _, (h, w) = self.get_dynamic_dimension(input_node.meta["val"].shape[2:])
        pixels = torch.arange(h * w, dtype=torch.float32).view(1, 1, h, w)
        resized = node.target(pixels, *node.args[1:], **node.kwargs)
        sizes = list(zip((h, w), resized.shape[2:]))
        index = [
            torch.arange(o) * (i if i < 24 * o or i // o % 8 else i - i % o) // o
            for i, o in sizes
        ]
        if not resized.equal(pixels[:, :, index[0]][..., index[1]]):
            warnings.warn(
                f"[QNN Delegate Op Builder]: QNN can read other pixels than PyTorch for {node}, fall back op",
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

        is_htp = self.backend_type == QnnExecuTorchBackendType.kHtpBackend
        op_wrapper_list = []
        _, in_configs = self.get_quant_encoding_conf(input_node, node)
        quant_encoding, quant_configs = self.get_quant_encoding_conf(node, node)
        if is_htp and in_configs and quant_configs and in_configs != quant_configs:
            # HTP can lose a change of the range in the resize, so a convert does it first.
            convert_tensor_wrapper = self.define_custom_tensor_wrapper(
                node_name=node.name + "_convert",
                tensor_type=PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                dtype=self.get_data_type(input_tensor, quant_configs),
                quant_encoding=quant_encoding,
                quant_configs=quant_configs,
                dims=input_tensor.size(),
                tensor=input_tensor,
                is_fake_tensor=True,
                nodes_to_wrappers=nodes_to_wrappers,
            )
            convert_op = PyQnnManager.PyQnnOpWrapper(
                node.name + "_convert",
                QNN_OP_PACKAGE_NAME_QTI_AISW,
                OpConvert.op_name,
            )
            convert_op.AddInputTensors([input_tensor_wrapper])
            convert_op.AddOutputTensors([convert_tensor_wrapper])
            op_wrapper_list.append(convert_op)
            input_tensor_wrapper = convert_tensor_wrapper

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
            # True adds half a pixel, PyTorch does not. A whole factor keeps True: its pixels
            # are the same, and False breaks 144 to 432 on SM8350 in fp16. LPAI, GPU and DSP
            # keep it too (https://github.com/pytorch/executorch/issues/27224).
            {QCOM_DATA: not is_htp or all(o % i == 0 for i, o in sizes)},
        )

        op_wrapper_list.append(resize_nearest_op)
        return op_wrapper_list
