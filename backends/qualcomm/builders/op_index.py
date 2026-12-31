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
from executorch.backends.qualcomm.utils.constants import QCOM_DATA

from .node_visitor import NodeVisitor
from .node_visitor_manager import register_node_visitor
from .qnn_constants import OpCast, OpGather, QNN_OP_PACKAGE_NAME_QTI_AISW
from .utils import is_parameter


@register_node_visitor
class Index(NodeVisitor):
    # schema = aten::index.Tensor(Tensor self, Tensor?[] indices) -> Tensor
    # schema = aten::index_select(Tensor self, int dim, Tensor index) -> Tensor
    target = ["aten.index.Tensor", "aten.index_select.default"]

    def __init__(self, *args) -> None:
        super().__init__(*args)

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

        if isinstance(node.args[1], int):
            axis, indices_node = node.args[1] % input_tensor.dim(), node.args[2]
        else:
            # e.g. x[:, index]:
            # > node.args[1] = [None, indices]
            # > axis = 1
            axis = len(node.args[1]) - 1
            indices_node = node.args[1][axis]
        indices_tensor = torch.atleast_1d(self.get_tensor(indices_node, node))
        assert indices_tensor.size(0) != 0, "Not support empty indices list"

        is_lpai = self.backend_type == QnnExecuTorchBackendType.kLpaiBackend
        signature = self.edge_program.graph_signature
        fqns = {**signature.inputs_to_buffers, **signature.inputs_to_parameters}
        wrapper_idx = 0
        # The op check has FakeTensors for these, so QNN takes a -1 and misreads it.
        if fqns.get(indices_node.name) in self.edge_program.state_dict and not is_lpai:
            indices_tensor, wrapper_idx = self.make_index_positive(
                indices_node, indices_tensor, input_tensor.size(axis)
            )
        # An int64 index needs a Cast. LPAI has none for it, but reads 1 element right.
        needs_cast = (
            indices_tensor.dtype == torch.int64
            and not is_parameter(indices_node, self.edge_program)
            and not (is_lpai and indices_tensor.numel() == 1)
        )
        indices_tensor_wrapper = self.define_tensor(
            indices_node,
            node,
            indices_tensor if needs_cast else indices_tensor.to(torch.int32),
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
            wrapper_idx=wrapper_idx,
        )
        op_wrapper_list = []
        if needs_cast:
            cast_op = PyQnnManager.PyQnnOpWrapper(
                f"{node.name}_cast", QNN_OP_PACKAGE_NAME_QTI_AISW, OpCast.op_name
            )
            cast_op.AddInputTensors([indices_tensor_wrapper])
            indices_tensor_wrapper = self.define_custom_tensor_wrapper(
                node_name=f"{node.name}_cast",
                tensor_type=PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                dtype=PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_INT_32,
                quant_encoding=PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED,
                quant_configs={},
                dims=indices_tensor.size(),
                tensor=indices_tensor,
                is_fake_tensor=True,
                nodes_to_wrappers=nodes_to_wrappers,
            )
            cast_op.AddOutputTensors([indices_tensor_wrapper])
            op_wrapper_list.append(cast_op)

        gather_input_tensors = [input_tensor_wrapper, indices_tensor_wrapper]

        output_tensor = self.get_tensor(node, node)
        output_tensor_wrapper = self.define_tensor(
            node,
            node,
            output_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )
        gather_output_tensors = [output_tensor_wrapper]

        gather_op = PyQnnManager.PyQnnOpWrapper(
            node.name,
            QNN_OP_PACKAGE_NAME_QTI_AISW,
            OpGather.op_name,
        )
        gather_op.AddInputTensors(gather_input_tensors)
        gather_op.AddOutputTensors(gather_output_tensors)

        # If support tuple of tensor, need to refine it based on len
        gather_op.AddScalarParam(
            OpGather.param_axis,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_INT_32,
            {QCOM_DATA: np.int32(axis)},
        )

        return [*op_wrapper_list, gather_op]
