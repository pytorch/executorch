# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import logging
from typing import Dict, Tuple

import executorch.backends.qualcomm.python.PyQnnManagerAdaptor as PyQnnManager

import torch
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import (
    INT32_BIAS_MAX,
    QCOM_AXIS_ORDER,
    QCOM_DTYPE,
    QCOM_QUANT_ATTRS,
    QCOM_QUANT_MAX,
    QCOM_QUANT_MIN,
    QCOM_SCALE,
    QCOM_ZERO_POINT,
)
from executorch.exir.dialects._ops import ops as exir_ops

from .node_visitor import NodeVisitor
from .node_visitor_manager import register_node_visitor
from .qnn_constants import OpBatchnorm, QNN_OP_PACKAGE_NAME_QTI_AISW
from .utils import get_parameter

logger = logging.getLogger(__name__)


@register_node_visitor
class BatchNorm(NodeVisitor):
    target = [
        "aten._native_batch_norm_legit_no_training.default",
        "aten._native_batch_norm_legit.no_stats",
        "aten._native_batch_norm_legit_functional.default",
    ]

    def __init__(self, *args) -> None:
        super().__init__(*args)

    def make_constant_node(
        self, node: torch.fx.Node, name: str, tensor: torch.Tensor, quant_attrs
    ) -> Tuple[torch.fx.Node, torch.Tensor]:
        """
        Returns a node for a weight or bias that the builder computes, and the values
        that QNN uses after rounding. The node has its own name and encoding, because
        another op can read the original one.
        """
        new_node = torch.fx.Node(
            node.graph,
            f"{node.name}_{name}",
            "call_function",
            exir_ops.edge.aten.scalar_tensor.default,
            (),  # args
            {},  # kwargs
        )
        if quant_attrs:
            low, high = 0, 1
            # In op validation the values can be fake.
            if not isinstance(tensor, torch._subclasses.FakeTensor):
                low, high = min(tensor.min().item(), 0), max(tensor.max().item(), 0)
            quant_min = quant_attrs[QCOM_QUANT_MIN]
            quant_max = quant_attrs[QCOM_QUANT_MAX]
            # scale value equals to zero will cause failure in HTP
            min_scale_eps = 1e-9
            if quant_attrs[QCOM_DTYPE] == torch.uint8:
                scale = (high - low + min_scale_eps) / (quant_max - quant_min)
                zero_point = quant_min + round(-low / scale)
            else:
                # Other types need the zero point in the middle.
                zero_point = (quant_min + quant_max + 1) // 2
                steps = quant_max - zero_point
                if steps == 0x7FFF:
                    # HTP reads a 16-bit weight as 2 signed bytes.
                    steps = 0x7F7F
                scale = (max(high, -low) + min_scale_eps) / steps
            new_node.meta[QCOM_QUANT_ATTRS] = {
                **quant_attrs,
                QCOM_SCALE: scale,
                QCOM_ZERO_POINT: zero_point,
            }
            tensor = torch.fake_quantize_per_tensor_affine(
                tensor, scale, zero_point, quant_min, quant_max
            )
        return new_node, tensor

    @staticmethod
    def get_bn_eps(node: torch.fx.Node) -> float:
        """The op's own eps; channels with near-zero variance depend on it."""
        # Look eps up by name: it is required in every target schema, but a
        # node may pass it positionally or as a keyword.
        names = [arg.name for arg in node.target._schema.arguments]
        if "eps" not in names:
            raise RuntimeError(f"{node.target} has no eps argument")
        index = names.index("eps")
        if index < len(node.args):
            return node.args[index]
        if "eps" in node.kwargs:
            return node.kwargs["eps"]
        raise RuntimeError(f"{node.target} node {node.name} does not set eps")

    def try_dequantize(self, node: torch.fx.Node, tensor: torch.Tensor):
        if tensor.dtype == torch.float:
            return tensor

        scale = node.meta[QCOM_QUANT_ATTRS][QCOM_SCALE]
        offset = node.meta[QCOM_QUANT_ATTRS][QCOM_ZERO_POINT]
        return tensor.to(torch.float32).sub(offset).mul(scale).contiguous()

    def define_node(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[torch.fx.Node, PyQnnManager.TensorWrapper],
    ) -> PyQnnManager.PyQnnOpWrapper:
        if "no_stats" in str(node.target):
            # Batch statistics are not computed on the device yet.
            logger.warning(
                f"[QNN Delegate Op Builder]: {node.target} needs batch statistics, "
                "which are not supported. Falling back to CPU."
            )
            return None

        bias_node = self.get_node(node.args[2])
        is_lpai = self.backend_type == QnnExecuTorchBackendType.kLpaiBackend
        if is_lpai and bias_node is None:
            # With an added bias, LPAI can be wrong in 16 bits or with a large mean.
            logger.warning(
                f"[QNN Delegate Op Builder]: {node.target} without a bias is not "
                "supported on LPAI."
            )
            return None

        input_node = self.get_node(node.args[0])
        input_tensor = self.get_tensor(input_node, node)

        bn_eps = self.get_bn_eps(node)
        mean_tensor = get_parameter(node.args[3], self.edge_program)
        var_tensor = get_parameter(node.args[4], self.edge_program)

        input_tensor_wrapper = self.define_tensor(
            input_node,
            node,
            input_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )
        batch_norm_input_tensors = [input_tensor_wrapper]

        output_tensor = self.get_tensor(node, node, 0)
        output_tensor_wrapper = self.define_tensor(
            node,
            node,
            output_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )
        batch_norm_output_tensors = [output_tensor_wrapper]

        n_feature = output_tensor.shape[-1 if QCOM_AXIS_ORDER in node.meta else 1]
        filter_node = self.get_node(node.args[1])
        if filter_node is not None:
            # dequantize here for post-process
            filter_tensor = self.try_dequantize(
                filter_node, get_parameter(filter_node, self.edge_program)
            )
            quant_attrs = filter_node.meta.get(QCOM_QUANT_ATTRS)
        else:
            filter_tensor = torch.ones(n_feature)
            quant_attrs = node.meta.get(QCOM_QUANT_ATTRS)

        filter_tensor = filter_tensor / torch.sqrt(var_tensor + bn_eps)
        filter_node, filter_tensor = self.make_constant_node(
            node, "filter", filter_tensor, quant_attrs
        )
        filter_tensor_wrapper = self.define_tensor(
            filter_node,
            node,
            filter_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC,
            nodes_to_wrappers,
        )
        batch_norm_input_tensors.append(filter_tensor_wrapper)

        if bias_node is not None:
            # dequantize here for post-process
            bias_tensor = self.try_dequantize(
                bias_node, get_parameter(bias_node, self.edge_program)
            )
            quant_attrs = bias_node.meta.get(QCOM_QUANT_ATTRS)
        else:
            # QNN has no input for the mean, so it needs a bias.
            bias_tensor = torch.zeros(n_feature)
            if quant_attrs:
                quant_attrs = {
                    **quant_attrs,
                    QCOM_DTYPE: torch.int32,
                    QCOM_QUANT_MIN: -INT32_BIAS_MAX,
                    QCOM_QUANT_MAX: INT32_BIAS_MAX,
                }

        # QNN multiplies by the rounded weight, so this must use it too.
        bias_tensor = bias_tensor - filter_tensor * mean_tensor
        bias_node, bias_tensor = self.make_constant_node(
            node, "bias", bias_tensor, quant_attrs
        )
        bias_tensor_wrapper = self.define_tensor(
            bias_node,
            node,
            bias_tensor,
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC,
            nodes_to_wrappers,
        )
        batch_norm_input_tensors.append(bias_tensor_wrapper)

        batch_norm_op = PyQnnManager.PyQnnOpWrapper(
            node.name,
            QNN_OP_PACKAGE_NAME_QTI_AISW,
            OpBatchnorm.op_name,
        )
        batch_norm_op.AddInputTensors(batch_norm_input_tensors)
        batch_norm_op.AddOutputTensors(batch_norm_output_tensors)

        return batch_norm_op
