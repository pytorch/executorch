# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, List, Optional, Tuple

import executorch.backends.qualcomm.python.PyQnnManagerAdaptor as PyQnnManager
import numpy as np
import torch
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchBackendType,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_AXIS,
    QCOM_AXIS_ORDER,
    QCOM_BITWIDTH,
    QCOM_BLOCK_SCALE_BITWIDTH,
    QCOM_BLOCK_SCALE_OFFSET,
    QCOM_BLOCK_SCALES,
    QCOM_BLOCK_STORAGE_TYPE,
    QCOM_DTYPE,
    QCOM_ENCODING,
    QCOM_NUM_BLOCKS_PER_AXIS,
    QCOM_OFFSET,
    QCOM_QUANT_ATTRS,
    QCOM_QUANT_MAX,
    QCOM_QUANT_MIN,
    QCOM_REQUANTIZE,
    QCOM_SCALE,
    QCOM_SCALE_OFFSET,
    QCOM_SCALES,
    QCOM_TENSOR_NAME,
    QCOM_ZERO_POINT,
    QCOM_ZERO_POINTS,
)
from executorch.exir.dialects._ops import ops as exir_ops

from .qnn_constants import OpReshape, QNN_OP_PACKAGE_NAME_QTI_AISW
from .utils import (
    deduce_dtype,
    get_parameter,
    is_graph_input,
    is_graph_output,
    is_mutable_buffer_input,
    is_mutable_buffer_output,
    is_parameter,
)

QNN_QUANT_TYPE_MAP = {
    torch.int8: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_8,
    torch.int16: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_16,
    torch.int32: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_SFIXED_POINT_32,
    # Note that there is no int64 tensor data type in Qnn.
    torch.int64: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UNDEFINED,
    torch.uint8: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_8,
    torch.uint16: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UFIXED_POINT_16,
}
QNN_TENSOR_TYPE_MAP = {
    torch.bool: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_BOOL_8,
    torch.float16: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_FLOAT_16,
    torch.float32: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_FLOAT_32,
    torch.int8: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_INT_8,
    torch.int16: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_INT_16,
    torch.int32: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_INT_32,
    torch.int64: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_INT_64,
    torch.uint8: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_8,
    torch.uint16: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_16,
    torch.uint32: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
    bool: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
    float: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_FLOAT_32,
    int: PyQnnManager.Qnn_DataType_t.QNN_DATATYPE_UINT_32,
}

PER_CHANNEL_ENCODING = {
    exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
}

PER_TENSOR_ENCODING = {
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor,
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.tensor,
}

# Group-wise (a.k.a. per-channel-group / blockwise) weight quantization, as used
# by int4 LLM weights. QNN represents it with a per-block encoding.
PER_CHANNEL_GROUP_ENCODING = {
    exir_ops.edge.quantized_decomposed.quantize_per_channel_group.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel_group.default,
}

q_ops = {
    exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.quantize_per_channel_group.default,
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor,
    exir_ops.edge.torchao.quantize_affine.default,
}

dq_ops = {
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.tensor,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel_group.default,
    exir_ops.edge.torchao.dequantize_affine.default,
}

q_dq_map = {
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.default: exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor: exir_ops.edge.quantized_decomposed.dequantize_per_tensor.tensor,
    exir_ops.edge.quantized_decomposed.quantize_per_channel.default: exir_ops.edge.quantized_decomposed.dequantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.quantize_per_channel_group.default: exir_ops.edge.quantized_decomposed.dequantize_per_channel_group.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.default: exir_ops.edge.quantized_decomposed.quantize_per_tensor.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_tensor.tensor: exir_ops.edge.quantized_decomposed.quantize_per_tensor.tensor,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel.default: exir_ops.edge.quantized_decomposed.quantize_per_channel.default,
    exir_ops.edge.quantized_decomposed.dequantize_per_channel_group.default: exir_ops.edge.quantized_decomposed.quantize_per_channel_group.default,
}


def to_q_op(target):
    return target if target in q_ops else q_dq_map[target]


def to_dq_op(target):
    return target if target in dq_ops else q_dq_map[target]


class NodeVisitor:
    """
    Node visitor pattern for visiting nodes in an edge IR graph
    """

    def __init__(
        self,
        external_ids,
        edge_program: torch.export.ExportedProgram,
        enable_tensor_dump,
        is_qnn_partitioner=True,
        backend_type=None,
    ) -> None:
        # is_qnn_partitioner: True for the real qnn_partitioner / qnn_preprocess
        # flows, where external_ids is built from the program being processed so
        # graph-input ids resolve correctly.
        # Set False for lpai_partition_fallback_support pass, where constructor
        # takes an older exported_program whose node objects differ from the
        # live graph; the input_{id} naming would mismatch there, so we skip
        # it during op validation.
        self.external_ids = external_ids or {}
        self.edge_program = edge_program
        self.enable_tensor_dump = enable_tensor_dump
        self.is_qnn_partitioner = is_qnn_partitioner
        self.backend_type = backend_type

    def get_node(self, node):
        """
        Utility to skip dequantize node for frozen param
        """
        return node.args[0] if node is not None and node.target in dq_ops else node

    def get_first_user(self, node):
        """
        Utility to skip dequantize user for frozen param
        """
        user_0 = list(node.users)[0]
        return user_0 if user_0.target not in dq_ops else self.get_first_user(user_0)

    def get_tensor(self, input_node, op_node, idx=None):
        """
        Get tensor value/shape with axis_order
        """

        def _get_tensor(node, index):
            if index is not None:
                assert isinstance(index, int)
                if is_parameter(node, self.edge_program):
                    return get_parameter(node, self.edge_program)[index]
                return node.meta["val"][index]

            if is_parameter(node, self.edge_program):
                return get_parameter(node, self.edge_program)
            return node.meta["val"]

        tensor = _get_tensor(input_node, idx)
        if len(tensor.shape) > 1 and QCOM_AXIS_ORDER in op_node.meta:
            tensor = tensor.permute(dims=op_node.meta[QCOM_AXIS_ORDER]).contiguous()
        return tensor

    def make_qnn_per_block_config(self, node: torch.fx.Node, quant_attrs: Dict):
        import math

        # blockwise expansion hardcodes a per-channel offset of 0, so an
        # asymmetric weight would silently lower to a symmetric encoding
        if quant_attrs[QCOM_ENCODING] in PER_CHANNEL_GROUP_ENCODING:
            zero_points = quant_attrs.get(QCOM_ZERO_POINTS)
            if zero_points is None:
                zero_points = quant_attrs.get(QCOM_ZERO_POINT)
            if zero_points is not None and torch.any(torch.as_tensor(zero_points) != 0):
                raise ValueError(
                    "per-channel-group quantization with non-zero zero_points is "
                    "not supported; QNN blockwise expansion requires symmetric "
                    "quantization"
                )

        quant_config = {
            QCOM_DTYPE: quant_attrs[QCOM_DTYPE],
            QCOM_QUANT_MIN: quant_attrs[QCOM_QUANT_MIN],
            QCOM_QUANT_MAX: quant_attrs[QCOM_QUANT_MAX],
        }
        scales = quant_attrs[QCOM_SCALE]
        # channel in observers defaults to zero
        num_channels = node.meta["val"].shape[0]
        user_0 = self.get_first_user(node)

        ch_axis = 0
        # args[6] to check if it is transpose conv
        if user_0.target == exir_ops.edge.aten.convolution.default and user_0.args[6]:
            num_channels = node.meta["val"].shape[1]
            ch_axis = 1
        # TODO: expand this when QNN starts to support more configurations
        bitwidth_of_scale = 4
        quant_scales_dtype = torch.uint8
        num_steps = 2**bitwidth_of_scale
        scale_storage_type = (
            PyQnnManager.Qnn_BlockwiseExpansionBlockScaleStorageType_t.QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8
        )

        scale_offset_arr = np.empty(
            num_channels, dtype=[("scale", np.float32), ("offset", np.int32)]
        )
        # move channel axis to dim 0 for transpose_conv case
        candidates = scales if ch_axis == 0 else scales.transpose(0, 1)
        candidates = candidates.reshape(num_channels, -1)
        # find max scale per channel
        max_scales = candidates.amax(dim=-1) / num_steps
        # quantize scales per channel
        q_scales = torch.clamp(
            input=torch.round(input=candidates / max_scales.unsqueeze(-1)),
            min=1,
            max=2**bitwidth_of_scale,
        ).to(quant_scales_dtype)
        # symmetric quantization is required
        for ch in range(num_channels):
            scale_offset_arr[ch] = (float(max_scales[ch]), 0)

        # skip dequantize op, e.g. frozen_param -> dq -> conv2d
        user_0 = self.get_first_user(node)
        if user_0.target == exir_ops.edge.aten.convolution.default:
            # OIHW (pytorch) -> HWIO (QNN)
            quant_config[QCOM_AXIS] = node.meta["val"].dim() - 1
            quant_config[QCOM_AXIS_ORDER] = (2, 3, 1, 0)
        elif user_0.target == exir_ops.edge.aten.linear.default:
            # OI (pytorch) -> OI (QNN)
            quant_config[QCOM_AXIS] = 0
            quant_config[QCOM_AXIS_ORDER] = (0, 1)
        else:
            raise AttributeError("undetermined axis for block quantization")

        quant_config[QCOM_NUM_BLOCKS_PER_AXIS] = q_scales.shape[1]
        quant_config[QCOM_BLOCK_SCALE_OFFSET] = scale_offset_arr
        quant_config[QCOM_BLOCK_SCALES] = q_scales.flatten().detach().numpy()
        # e.g. if use 16 bit for quantized scales, we need to expand 16 - 4 = 12 bits
        quant_config[QCOM_BLOCK_SCALE_BITWIDTH] = (
            int(math.log2(torch.iinfo(quant_scales_dtype).max + 1)) - bitwidth_of_scale
        )
        quant_config[QCOM_BLOCK_STORAGE_TYPE] = scale_storage_type
        return (
            PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION,
            quant_config,
        )

    def make_qnn_per_channel_config(self, node: torch.fx.Node, quant_attrs: Dict):
        quant_config = {
            QCOM_DTYPE: quant_attrs[QCOM_DTYPE],
            QCOM_QUANT_MAX: quant_attrs[QCOM_QUANT_MAX],
            QCOM_QUANT_MIN: quant_attrs[QCOM_QUANT_MIN],
        }

        scales = quant_attrs[QCOM_SCALES]
        zero_points = quant_attrs[QCOM_ZERO_POINTS]
        assert len(scales) == len(
            zero_points
        ), f"Per channel encoding of node {node}, has different size for scales {len(scales)} and zero_points {len(zero_points)}"

        scale_offset_arr = np.empty(
            len(scales), dtype=[("scale", np.float32), ("offset", np.int32)]
        )
        for i in range(len(scales)):
            scale_offset_arr[i] = (float(scales[i]), int(-zero_points[i]))

        # skip dequantize op, e.g. frozen_param -> dq -> conv2d
        user_0 = self.get_first_user(node)
        # Memory layout of QNN conv weight always ends in Output. Like conv2d is HWIO
        if user_0.target in {
            exir_ops.edge.aten.convolution.default,
        }:
            quant_config[QCOM_AXIS] = node.meta["val"].dim() - 1
        else:
            quant_config[QCOM_AXIS] = quant_attrs[QCOM_AXIS]

        quant_config[QCOM_SCALE_OFFSET] = scale_offset_arr
        if quant_config[QCOM_DTYPE] == torch.int8:
            if quant_config[QCOM_QUANT_MAX] - quant_config[QCOM_QUANT_MIN] <= 3:
                quant_config[QCOM_BITWIDTH] = 2
                return (
                    PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET,
                    quant_config,
                )
            elif quant_config[QCOM_QUANT_MAX] - quant_config[QCOM_QUANT_MIN] <= 15:
                quant_config[QCOM_BITWIDTH] = 4
                return (
                    PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET,
                    quant_config,
                )
        return (
            PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET,
            quant_config,
        )

    def make_qnn_per_tensor_config(self, quant_attrs: Dict):
        quant_config = {
            QCOM_DTYPE: quant_attrs[QCOM_DTYPE],
            QCOM_SCALE: quant_attrs[QCOM_SCALE],
            QCOM_QUANT_MAX: quant_attrs[QCOM_QUANT_MAX],
            QCOM_QUANT_MIN: quant_attrs[QCOM_QUANT_MIN],
        }
        # check Qnn_ScaleOffset_t in QNN/include/QnnTypes.h
        quant_config[QCOM_OFFSET] = -quant_attrs[QCOM_ZERO_POINT]
        # special case for 4-bit / 2-bit integer weights.
        quant_range = quant_config[QCOM_QUANT_MAX] - quant_config[QCOM_QUANT_MIN]
        if quant_config[QCOM_DTYPE] == torch.int8 and quant_range <= 15:
            if quant_range <= 3:
                raise ValueError(
                    f"2-bit quantization (range={quant_range}) "
                    "does not support per-tensor encoding. Use per-channel quantization instead."
                )
            # special case for 4 bits
            quant_config[QCOM_BITWIDTH] = 4
            return (
                PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET,
                quant_config,
            )
        return (
            PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
            quant_config,
        )

    def get_quant_encoding_conf(
        self, node: torch.fx.Node, target_node: torch.fx.Node
    ) -> Tuple[Any, Dict]:
        if not node.meta.get(QCOM_QUANT_ATTRS, None):
            return (
                PyQnnManager.Qnn_QuantizationEncoding_t.QNN_QUANTIZATION_ENCODING_UNDEFINED,
                {},
            )
        is_input_tensor = node != target_node
        quant_attrs = (
            node.meta[QCOM_REQUANTIZE][target_node.name]
            if QCOM_REQUANTIZE in node.meta
            and is_input_tensor
            and target_node.name in node.meta[QCOM_REQUANTIZE]
            else node.meta[QCOM_QUANT_ATTRS]
        )
        # TODO: refactor this when target could be correctly detected
        per_block_encoding = {
            exir_ops.edge.torchao.quantize_affine.default,
            exir_ops.edge.torchao.dequantize_affine.default,
            *PER_CHANNEL_GROUP_ENCODING,
        }
        if quant_attrs[QCOM_ENCODING] in per_block_encoding:
            return self.make_qnn_per_block_config(node, quant_attrs)

        if quant_attrs[QCOM_ENCODING] in PER_CHANNEL_ENCODING:
            return self.make_qnn_per_channel_config(node, quant_attrs)

        return self.make_qnn_per_tensor_config(quant_attrs)

    def get_quant_tensor_value(
        self, tensor: torch.Tensor, quant_attrs: Dict, quant_configs: Dict
    ) -> torch.Tensor:
        # params should have been quantized by framework
        # here we're handling constant operators like arange, full, etc.
        if tensor.dtype == torch.float32:
            assert quant_attrs[QCOM_ENCODING] in PER_TENSOR_ENCODING, (
                f"unrecongnized quantization attribute detected {quant_attrs[QCOM_ENCODING]}",
            )
            scale = quant_attrs[QCOM_SCALE]
            zero_point = quant_attrs[QCOM_ZERO_POINT]
            tensor = (
                tensor.div(scale)
                .add(zero_point)
                .round()
                .clamp(quant_attrs[QCOM_QUANT_MIN], quant_attrs[QCOM_QUANT_MAX])
                .to(quant_configs[QCOM_DTYPE])
            )
        # Since we're using torch.int32 to store 16bit data
        # need to make it compact here for QNN to correctly retrieve data
        if quant_configs.get(QCOM_DTYPE) == torch.uint16:
            tensor = tensor.to(torch.uint16)
        # Make the backends access data correctly
        if quant_configs.get(QCOM_BITWIDTH) == 4:
            mask = torch.full(tensor.size(), 0x0F, dtype=torch.int8)
            tensor = torch.bitwise_and(mask, tensor)
        elif quant_configs.get(QCOM_BITWIDTH) == 2:
            mask = torch.full(tensor.size(), 0x03, dtype=torch.int8)
            tensor = torch.bitwise_and(mask, tensor)
        return tensor

    def get_tensor_type(
        self,
        node: torch.fx.Node,
        tensor_type: PyQnnManager.Qnn_TensorType_t,
        wrapper_idx: Optional[int] = None,
    ) -> PyQnnManager.Qnn_TensorType_t:
        is_input = is_graph_input(node, self.edge_program) or is_mutable_buffer_input(
            node, self.edge_program
        )
        is_output = is_graph_output(node, wrapper_idx)
        # handle logic for input/output tensors
        if is_input or is_output:
            # For more info about existence of self.is_qnn_partitioner, check constructor for explanation.
            assert not self.is_qnn_partitioner or node in self.external_ids, (
                f"Node {node}, is_input: {is_input}, is_output: {is_output}, "
                f"ext_ids: {self.external_ids.keys()}"
            )
            if is_input:
                return PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_WRITE
            if is_output:
                return PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_READ

        if is_parameter(node, self.edge_program):
            return PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC
        # dump all tensor, set to app read, and we only dump native tensors
        if (
            self.enable_tensor_dump
            and tensor_type == PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE
        ):
            return PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_APP_READ
        return tensor_type

    def get_data_type(
        self,
        tensor: torch.Tensor,
        quant_config: Dict,
    ) -> PyQnnManager.Qnn_TensorType_t:
        if quant_config:
            quant_config[QCOM_DTYPE] = deduce_dtype(tensor, quant_config)
            return QNN_QUANT_TYPE_MAP[quant_config[QCOM_DTYPE]]

        return QNN_TENSOR_TYPE_MAP[tensor.dtype]

    def get_dynamic_dimension(self, dims):
        dynamic_dims, nominal_dims = [], []
        for dim in dims:
            if isinstance(dim, torch.SymInt):
                nominal_dims.append(dim.node.hint)
                dynamic_dims.append(1)
            else:
                nominal_dims.append(dim)
                dynamic_dims.append(0)

        return dynamic_dims if any(dynamic_dims) else [], nominal_dims

    def get_tensor_name(
        self,
        node: torch.fx.Node,
        wrapper_idx: int = 0,
    ):
        tensor_name = f"{node.name}@{wrapper_idx}"
        # The `input_{id}` is utilized for sorting at runtime. Due to multiple passes in qnn_preprocess,
        # the input order between QNN and the original graph’s forward function may differ.
        # The `mutbuf_{id}` is utilized for mapping I/O of mutable buffer at runtime.
        # The `output_` is identified as the graph’s output at runtime to prevent confusion with per_tensor_dump.

        # For more info about self.is_qnn_partitioner, check constructor for explanation.
        if self.is_qnn_partitioner:
            if is_mutable_buffer_input(node, self.edge_program):
                fqn = self.edge_program.graph_signature.inputs_to_buffers[node.target]
                position_index = list(
                    self.edge_program.graph_signature.buffers_to_mutate.values()
                ).index(fqn)
                tensor_name = f"input_{str(self.external_ids[node])}_mutbuf_{str(position_index)}_{tensor_name}"
            elif is_graph_input(node, self.edge_program):
                tensor_name = f"input_{str(self.external_ids[node])}_{tensor_name}"
            elif is_mutable_buffer_output(node, self.edge_program):
                position_index = list(
                    self.edge_program.graph_signature.buffers_to_mutate.keys()
                ).index(node.name)
                tensor_name = f"output_mutbuf_{position_index}_{tensor_name}"
            elif is_graph_output(node, wrapper_idx):
                tensor_name = f"output_{tensor_name}"

        # Only add qcom_tensor_name when enable tensor dump.
        # Only runs in qnn_preprocess (not op validation) since that's when
        # tensor names are finalized and enable_tensor_dump is True.
        if self.enable_tensor_dump:
            node.meta.setdefault(QCOM_TENSOR_NAME, {})[wrapper_idx] = tensor_name

        return tensor_name

    def define_custom_tensor_wrapper(
        self,
        node_name: str,
        tensor_type: PyQnnManager.Qnn_TensorType_t,
        dtype: PyQnnManager.Qnn_DataType_t,
        quant_encoding: PyQnnManager.Qnn_QuantizationEncoding_t,
        quant_configs: dict,
        dims: torch.Size,
        tensor: torch.Tensor,
        is_fake_tensor: bool,
        nodes_to_wrappers: Dict[str, Dict[int, PyQnnManager.TensorWrapper]],
        wrapper_idx: int = 0,
    ) -> PyQnnManager.TensorWrapper:
        if cached := nodes_to_wrappers[node_name].get(wrapper_idx, None):
            return cached
        if is_fake_tensor:
            dynamic_dims, nominal_dims = self.get_dynamic_dimension(dims)
            tensor_wrapper = PyQnnManager.TensorWrapper(
                node_name,
                tensor_type,
                dtype,
                quant_encoding,
                quant_configs,
                len(nominal_dims),
                nominal_dims,
                dynamic_dims,
                np.array([]),
                False,
            )
        else:
            tensor_wrapper = PyQnnManager.TensorWrapper(
                node_name,
                tensor_type,
                dtype,
                quant_encoding,
                quant_configs,
                len(dims),
                dims,
                [],
                tensor.detach().numpy(),
                True,
            )
        nodes_to_wrappers[node_name][wrapper_idx] = tensor_wrapper
        return tensor_wrapper

    def define_tensor(
        self,
        tensor_source_node: torch.fx.Node,
        target_build_node: torch.fx.Node,
        tensor: torch.Tensor,
        tensor_type: PyQnnManager.Qnn_TensorType_t,
        nodes_to_wrappers: Dict[str, Dict[int, PyQnnManager.TensorWrapper]],
        node_name: str = None,
        wrapper_idx: int = 0,
    ) -> PyQnnManager.TensorWrapper:
        """
        Covert torch.Tensor to TensorWrapper

        Args:
            tensor_source_node: EdgeIR Node
            target_build_node: Current node to build
            tensor: EdgeIR Tensor
            tensor_type: QNN tensor type
            nodes_to_wrappers: Set contains edge_graph values(node targets)
        """
        if node_name is None:
            node_name = tensor_source_node.name

        # A constant that ops in both layouts read needs one tensor for each layout.
        if (
            QCOM_AXIS_ORDER in target_build_node.meta
            and is_parameter(tensor_source_node, self.edge_program)
            and not is_mutable_buffer_input(tensor_source_node, self.edge_program)
            and any(QCOM_AXIS_ORDER not in u.meta for u in tensor_source_node.users)
        ):
            wrapper_idx = -1 - wrapper_idx

        if cached := nodes_to_wrappers[node_name].get(wrapper_idx, None):
            return cached

        tensor_name = self.get_tensor_name(tensor_source_node, wrapper_idx)
        dims = torch.Size([1]) if len(tensor.size()) == 0 else tensor.size()
        dynamic_dims, nominal_dims = self.get_dynamic_dimension(dims)
        # wrapper_idx indexes a node's own outputs only when the tensor being
        # defined belongs to that node. Builders also use it to key scratch
        # tensors built from some other node (op_scatter_elements), where it
        # carries no output meaning.
        output_index = wrapper_idx if tensor_source_node is target_build_node else None
        tensor_type = self.get_tensor_type(
            tensor_source_node, tensor_type, output_index
        )
        quant_encoding, quant_configs = self.get_quant_encoding_conf(
            tensor_source_node, target_build_node
        )
        dtype = self.get_data_type(tensor, quant_configs)
        if isinstance(tensor, torch._subclasses.fake_tensor.FakeTensor):
            tensor_wrapper = PyQnnManager.TensorWrapper(
                tensor_name,
                tensor_type,
                dtype,
                quant_encoding,
                quant_configs,
                len(nominal_dims),
                nominal_dims,
                dynamic_dims,
                np.array([]),
                False,
            )
        else:
            if quant_configs:
                tensor = self.get_quant_tensor_value(
                    tensor,
                    tensor_source_node.meta[QCOM_QUANT_ATTRS],
                    quant_configs,
                )
            tensor_wrapper = PyQnnManager.TensorWrapper(
                tensor_name,
                tensor_type,
                dtype,
                quant_encoding,
                quant_configs,
                len(nominal_dims),
                nominal_dims,
                dynamic_dims,
                tensor.detach().numpy(),
                True,
            )
        nodes_to_wrappers[node_name][wrapper_idx] = tensor_wrapper
        return tensor_wrapper

    def define_add_or_mul_inputs(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[str, Dict[int, PyQnnManager.TensorWrapper]],
    ) -> List[PyQnnManager.TensorWrapper]:
        """
        When x has 5 dims and the constant c has 1 value everywhere, HTP in fp16 can
        get x + c wrong, crashes in x * 0, and cannot lower the scale of an attention.
        Up to 1024 rows, it gets these right when c goes first, and x + c also when c
        has 1 element (https://github.com/pytorch/executorch/issues/27231).
        """
        x_node, c_node = map(self.get_node, node.args[:2])
        c = self.get_tensor(c_node, node)
        inputs = [(x_node, self.get_tensor(x_node, node), 0), (c_node, c, 0)]
        if (
            self.backend_type == QnnExecuTorchBackendType.kHtpBackend
            and c.dim() > 4
            and c.is_floating_point()
            and QCOM_QUANT_ATTRS not in c_node.meta
            and not is_mutable_buffer_input(c_node, self.edge_program)
            # A computed input has no values.
            and not isinstance(c, torch._subclasses.fake_tensor.FakeTensor)
            and c.unique().numel() == 1
        ):
            is_add = node.target == exir_ops.edge.aten.add.Tensor
            if is_add and x_node.meta["val"].shape == node.meta["val"].shape:
                # Another op can read the whole constant, which has index 0.
                inputs[1] = (c_node, c.flatten()[:1].view([1] * c.dim()), 1)
            # With more than 1024 rows, c * x can be wrong where x * c is right.
            elif is_add or self.get_tensor(node, node).shape[2] <= 1024:
                inputs.reverse()
        return [
            self.define_tensor(
                source,
                node,
                tensor,
                PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
                nodes_to_wrappers,
                wrapper_idx=index,
            )
            for source, tensor, index in inputs
        ]

    def define_constant(
        self,
        node: torch.fx.Node,
        tensor: torch.Tensor,
        nodes_to_wrappers: Dict[str, Dict[int, PyQnnManager.TensorWrapper]],
    ) -> Optional[PyQnnManager.PyQnnOpWrapper]:
        """
        Define the value of an op known ahead of time, such as full or arange,
        as a static tensor its consumers read directly. QNN only publishes a
        graph output that an op writes, so when the value is a graph output a
        Reshape copies the static tensor into it.
        """
        static_type = PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_STATIC
        if not is_graph_output(node):
            self.define_tensor(node, node, tensor, static_type, nodes_to_wrappers)
            return None

        quant_encoding, quant_configs = self.get_quant_encoding_conf(node, node)
        dtype = self.get_data_type(tensor, quant_configs)
        if quant_configs:
            tensor = self.get_quant_tensor_value(
                tensor, node.meta[QCOM_QUANT_ATTRS], quant_configs
            )
        static_wrapper = self.define_custom_tensor_wrapper(
            node_name=f"{node.name}_static",
            tensor_type=static_type,
            dtype=dtype,
            quant_encoding=quant_encoding,
            quant_configs=quant_configs,
            dims=[1] if tensor.dim() == 0 else list(tensor.shape),
            tensor=tensor,
            is_fake_tensor=False,
            nodes_to_wrappers=nodes_to_wrappers,
        )
        output_wrapper = self.define_tensor(
            node,
            node,
            self.get_tensor(node, node),
            PyQnnManager.Qnn_TensorType_t.QNN_TENSOR_TYPE_NATIVE,
            nodes_to_wrappers,
        )
        reshape_op = PyQnnManager.PyQnnOpWrapper(
            node.name, QNN_OP_PACKAGE_NAME_QTI_AISW, OpReshape.op_name
        )
        reshape_op.AddInputTensors([static_wrapper])
        reshape_op.AddOutputTensors([output_wrapper])
        return reshape_op

    def define_node(
        self,
        node: torch.fx.Node,
        nodes_to_wrappers: Dict[str, Dict[int, PyQnnManager.TensorWrapper]],
    ) -> PyQnnManager.PyQnnOpWrapper:
        """Convert torch.fx.Node to OpWrapper"""
        raise NotImplementedError("NodeVisitor must be extended!")
