# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict, List

import executorch.backends.qualcomm.python.PyQnnManagerAdaptor as PyQnnManager

import numpy as np
import torch
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import QCOM_DATA, QCOM_QUANT_ATTRS

from .node_visitor import NodeVisitor
from .node_visitor_manager import register_node_visitor
from .qnn_constants import OpGroupNorm, OpReshape, QNN_OP_PACKAGE_NAME_QTI_AISW
from .utils import get_parameter


@register_node_visitor
class GroupNormVisitor(NodeVisitor):
    target = ["aten.native_group_norm.default"]

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def _define_reshape(self, source_node, node, tensor, wrapper, nodes_to_wrappers):
        is_input = source_node is not node
        name = f"{node.name}_{'input' if is_input else 'output'}_4d"
        # The tensor is channel last. The width stays, because HTP gives wrong values
        # for some 5-dim inputs that become one long row.
        batch, *spatial, channels = tensor.shape
        width = spatial[-1] if spatial else 1
        tensor = tensor.reshape(batch, -1, width, channels)
        quant_encoding, quant_configs = self.get_quant_encoding_conf(source_node, node)
        wrapper_4d = self.define_custom_tensor_wrapper(
            node_name=name,
            tensor_type=PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            dtype=self.get_data_type(tensor, quant_configs),
            quant_encoding=quant_encoding,
            quant_configs=quant_configs,
            dims=tensor.size(),
            tensor=tensor,
            is_fake_tensor=True,
            nodes_to_wrappers=nodes_to_wrappers,
        )
        reshape_op = PyQnnManager.PyQnnOpWrapper(
            name, QNN_OP_PACKAGE_NAME_QTI_AISW, OpReshape.op_name
        )
        reshape_op.AddInputTensors([wrapper if is_input else wrapper_4d])
        reshape_op.AddOutputTensors([wrapper_4d if is_input else wrapper])
        return reshape_op, wrapper_4d

    def define_node(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[torch.fx.Node, PyQnnManager.TensorWrapper],
    ) -> List[PyQnnManager.PyQnnOpWrapper]:
        input_node = self.get_node(node.args[0])
        input_tensor = self.get_tensor(input_node, node)
        input_tensor_wrapper = self.define_tensor(
            input_node,
            node,
            input_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )
        input_tensors = [input_tensor_wrapper]

        if weight_node := self.get_node(node.args[1]):
            weight_tensor = get_parameter(weight_node, self.edge_program)
            weight_tensor_wrapper = self.define_tensor(
                weight_node,
                node,
                weight_tensor,
                PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                nodes_to_wrappers,
            )
            input_tensors.append(weight_tensor_wrapper)

        if bias_node := self.get_node(node.args[2]):
            bias_tensor = get_parameter(bias_node, self.edge_program)
            bias_tensor_wrapper = self.define_tensor(
                bias_node,
                node,
                bias_tensor,
                PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                nodes_to_wrappers,
            )
            input_tensors.append(bias_tensor_wrapper)

        group = node.args[6]
        epsilon = node.args[7]

        output_tensor = self.get_tensor(node, node, 0)
        output_tensor_wrapper = self.define_tensor(
            node,
            node,
            output_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        group_norm_op = PyQnnManager.PyQnnOpWrapper(
            node.name,
            QNN_OP_PACKAGE_NAME_QTI_AISW,
            OpGroupNorm.op_name,
        )
        op_wrapper_list = [group_norm_op]
        # As of QNN 2.51, HTP normalizes a batch as one sample when the input has
        # fewer than 4 dims. With 5, quantized values are wrong or the export fails.
        # In fp16, HTP refuses 5 dims, so the op runs on the CPU. That stays, because
        # some large inputs, such as (1, 3, 32, 512, 512), fail to export as 4 dims.
        if self.backend_type == QnnExecuTorchBackendType.kHtpBackend and (
            (input_tensor.dim() < 4 and input_tensor.shape[0] > 1)
            or (input_tensor.dim() > 4 and input_node.meta.get(QCOM_QUANT_ATTRS))
        ):
            input_reshape_op, input_tensors[0] = self._define_reshape(
                input_node, node, input_tensor, input_tensor_wrapper, nodes_to_wrappers
            )
            output_reshape_op, output_tensor_wrapper = self._define_reshape(
                node, node, output_tensor, output_tensor_wrapper, nodes_to_wrappers
            )
            op_wrapper_list = [input_reshape_op, group_norm_op, output_reshape_op]
        group_norm_op.AddInputTensors(input_tensors)
        group_norm_op.AddOutputTensors([output_tensor_wrapper])
        group_norm_op.AddScalarParam(
            OpGroupNorm.param_epsilon,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_FLOAT_32,
            {QCOM_DATA: np.float32(epsilon)},
        )
        group_norm_op.AddScalarParam(
            OpGroupNorm.param_group,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
            {QCOM_DATA: np.uint32(group)},
        )

        return op_wrapper_list
