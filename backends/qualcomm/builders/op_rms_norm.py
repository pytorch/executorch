# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import warnings
from typing import Dict, List

import executorch.backends.qualcomm.python.PyQnnManagerAdaptor as PyQnnManager
import numpy as np

import torch
from executorch.backends.qualcomm.builders.utils import deduce_dtype, get_parameter
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_DATA,
    QCOM_QUANT_ATTRS,
    QCOM_ZERO_POINT,
)
from executorch.exir.dialects._ops import ops as exir_ops

from .node_visitor import NodeVisitor, q_ops
from .node_visitor_manager import register_node_visitor
from .qnn_constants import OpReshape, OpRmsNorm, QNN_OP_PACKAGE_NAME_QTI_AISW


@register_node_visitor
class RmsNormVisitor(NodeVisitor):
    target = ["aten.rms_norm.default"]

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def _define_reshape(self, source_node, node, tensor, wrapper, nodes_to_wrappers):
        is_input = source_node is not node
        name = f"{node.name}_{'input' if is_input else 'output'}_2d"
        tensor = tensor.flatten(0, -2)
        quant_encoding, quant_configs = self.get_quant_encoding_conf(source_node, node)
        wrapper_2d = self.define_custom_tensor_wrapper(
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
        reshape_op.AddInputTensors([wrapper if is_input else wrapper_2d])
        reshape_op.AddOutputTensors([wrapper_2d if is_input else wrapper])
        return reshape_op, wrapper_2d

    def define_node(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[torch.fx.Node, PyQnnManager.TensorWrapper],
    ) -> List[PyQnnManager.PyQnnOpWrapper]:
        # args of node : ['input', 'normalized_shape', 'weight', 'eps']
        input_node = self.get_node(node.args[0])
        input_tensor = self.get_tensor(input_node, node)
        input_tensor_wrapper = self.define_tensor(
            input_node,
            node,
            input_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        # should be a immutable list
        normalized_shapes = node.args[1]
        if (
            len(normalized_shapes) != 1
            or normalized_shapes[0] != input_tensor.shape[-1]
        ):
            warnings.warn(
                "[QNN Delegate Op Builder]: Only supports normalization with last input dimension.",
                stacklevel=1,
            )
            return
        axes = [node.args[0].meta["val"].dim() - 1]
        axes_shape = [len(axes)]

        weight = node.args[2] if len(node.args) > 2 else node.kwargs.get("weight")
        has_weight = weight is not None
        if has_weight:
            weight_node = self.get_node(weight)
            weight_tensor = get_parameter(weight_node, self.edge_program)
        else:
            # elementwise_affine=False: use all-ones weight as identity
            weight_tensor = torch.ones(normalized_shapes, dtype=torch.float32)
            weight_node = torch.fx.Node(
                node.graph,
                node.name + "_runtime_weight",
                "call_function",
                exir_ops.edge.aten.tensor.default,
                (),
                {},
            )
            if quant_attrs := node.meta.get(QCOM_QUANT_ATTRS):
                quant_attrs = quant_attrs.copy()
                quant_attrs[QCOM_ZERO_POINT] = 0
                weight_node.meta[QCOM_QUANT_ATTRS] = quant_attrs
        weight_tensor_wrapper = self.define_tensor(
            weight_node,
            node,
            weight_tensor.flatten(),
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC,
            nodes_to_wrappers,
            # Another op can read a weight (1, ..., 1, N) in that shape.
            wrapper_idx=weight_tensor.dim() - 1,
        )

        # Fake node, nn module seems to be inconsistent with document
        bias_tensor = torch.zeros(normalized_shapes, dtype=weight_tensor.dtype)
        bias_node = torch.fx.Node(
            node.graph,
            node.name + "_runtime_bias",
            "call_function",
            exir_ops.edge.aten.tensor.default,
            (),  # args
            {},  # kwargs
        )
        if quant_attrs := node.meta.get(QCOM_QUANT_ATTRS):
            quant_attrs = quant_attrs.copy()
            quant_attrs[QCOM_ZERO_POINT] = 0
            bias_node.meta[QCOM_QUANT_ATTRS] = quant_attrs
        bias_tensor_wrapper = self.define_tensor(
            bias_node,
            node,
            bias_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC,
            nodes_to_wrappers,
        )

        eps = node.args[3] if len(node.args) > 3 else node.kwargs.get("eps")
        if eps is not None:
            epsilon = eps
        else:
            logical_input = node.args[0]
            input_dtype = logical_input.meta["val"].dtype
            if logical_input.target in q_ops:
                input_dtype = logical_input.args[0].meta["val"].dtype
            if not input_dtype.is_floating_point:
                input_dtype = node.meta["val"].dtype
            epsilon = torch.finfo(input_dtype).eps
        output_tensor = self.get_tensor(node, node)
        output_tensor_wrapper = self.define_tensor(
            node,
            node,
            output_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )

        rms_nrom_op = PyQnnManager.PyQnnOpWrapper(
            node.name,
            QNN_OP_PACKAGE_NAME_QTI_AISW,
            OpRmsNorm.op_name,
        )
        op_wrapper_list = [rms_nrom_op]
        if (
            self.backend_type == QnnExecuTorchBackendType.kHtpBackend
            and math.prod(input_tensor.shape[:-2]) != 1
            and deduce_dtype(output_tensor, quant_attrs) != torch.uint16
        ):
            # TODO: remove this once HTP is right for a batch, as it is in uint16. See
            # https://github.com/pytorch/executorch/issues/27305 (QNN SDK 2.51).
            axes = [1]
            input_reshape_op, input_tensor_wrapper = self._define_reshape(
                input_node, node, input_tensor, input_tensor_wrapper, nodes_to_wrappers
            )
            output_reshape_op, output_tensor_wrapper = self._define_reshape(
                node, node, output_tensor, output_tensor_wrapper, nodes_to_wrappers
            )
            op_wrapper_list = [input_reshape_op, rms_nrom_op, output_reshape_op]

        rms_nrom_op.AddInputTensors(
            [input_tensor_wrapper, weight_tensor_wrapper, bias_tensor_wrapper]
        )
        rms_nrom_op.AddOutputTensors([output_tensor_wrapper])
        rms_nrom_op.AddScalarParam(
            OpRmsNorm.param_epsilon,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_FLOAT_32,
            {QCOM_DATA: np.float32(epsilon)},
        )
        rms_nrom_op.AddTensorParam(
            OpRmsNorm.param_axes,
            PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
            len(axes_shape),
            axes_shape,
            np.array(axes, dtype=np.uint32),
            True,
        )

        return op_wrapper_list
