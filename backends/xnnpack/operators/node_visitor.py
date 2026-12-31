# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ctypes
import hashlib
import logging

from typing import cast, Dict, List, Optional, Tuple

import torch
from executorch.backends.transforms import get_shape

from executorch.backends.xnnpack._passes.channels_last_tagged_reshape_pass import (
    ChannelsLastTaggedReshapePass,
)

from executorch.backends.xnnpack.operators.quant_params import QuantParams

from executorch.backends.xnnpack.serialization.xnnpack_graph_schema import (
    ConstantDataOffset,
    PerChannelGroupQuant,
    PerChannelQuant,
    PerTensorQuant,
    PerTokenDynamicQuant,
    XNNDatatype,
    XNNGraph,
    XNNQuantizedTensorValue,
    XNNQuantParams,
    XNNTensorValue,
    XValue,
)
from executorch.backends.xnnpack.utils.utils import (
    check_or_raise,
    get_input_node,
    get_param_tensor,
    is_param_node,
    PERM_NCHW_TO_NHWC,
)

from executorch.backends.xnnpack.utils.xnnpack_constants import (
    UINT64_MAX,
    XNN_INVALID_VALUE_ID,
)
from executorch.exir._serialize._named_data_store import NamedDataStore
from torch.export import ExportedProgram

XNN_TYPE_MAP = {
    torch.float32: XNNDatatype.xnn_datatype_fp32,
}

from executorch.backends.xnnpack.serialization.xnnpack_graph_serialize import (
    CONSTANT_TENSOR_ALIGNMENT,
)


class InputTypeToIndex:
    """
    Mapping from input type to the arg index of a node
    """

    node_input: int
    node_weight: int

    def __init__(self, node_input: int, node_weight: int, node_bias=None):
        self.node_input = node_input
        self.node_weight = node_weight
        self.node_bias = node_bias


def get_tensor_value(xvalue: XValue) -> XNNTensorValue:
    val_union = xvalue.xvalue_union
    if isinstance(val_union, XNNTensorValue):
        return val_union
    else:
        # it is XNNQuantizedTensorValue
        q_tensor = val_union
        return q_tensor.tensor_value


ConstantIds = Dict[
    Tuple[
        torch.fx.Node,
        XNNDatatype,
        bool,
        bool,
        int,
        Optional[Tuple[object, object, int, int]],
    ],
    int,
]


def _to_hashable(val):
    if torch.is_tensor(val):
        return (
            val.shape,
            val.dtype,
            val.detach()
            .cpu()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes(),
        )
    else:
        return val


class NodeVisitor:
    """
    Node visitor pattern for visiting nodes in an edge IR graph and
    serializing them using the xnnpack serialization schema defined
    """

    def __init__(
        self,
        exported_program: ExportedProgram,
        external_ids: Dict,
        named_data_store: NamedDataStore,
        constant_ids: ConstantIds,
    ) -> None:
        self._external_ids = external_ids or {}
        self._exported_program = exported_program or None
        self._named_data_store = named_data_store
        self._constant_ids = constant_ids

    @property
    def external_ids(self) -> Dict:
        return self._external_ids

    @property
    def exported_program(self) -> ExportedProgram:
        return self._exported_program

    def is_graph_input(self, tensor: torch.fx.Node) -> bool:
        """
        Checks if the given tensor is a graph input

        Args:
            tensor: EdgeIR Tensor that is being checked for graph input
        """
        return tensor.op == "placeholder" and not is_param_node(
            self.exported_program, tensor
        )

    def is_graph_output(self, tensor: torch.fx.Node) -> bool:
        """
        Checks if the given tensor is used as a graph output

        Args:
            tensor: EdgeIR Tensor that is being checked for graph input
        """

        for user in tensor.users.keys():
            if user.op == "output":
                return True
        return False

    def gen_ids_and_flags(
        self,
        tensor: torch.fx.Node,
        xnn_graph: XNNGraph,
        quant_params: Optional[QuantParams],
    ) -> Tuple[int, int, int]:
        """
        Generate new id, external id, and flag values for tensor info

        Args:
           tensor: EdgeIR Tensor that is being defined into xnn_graph
           xnn_graph: XNNGraph object for serializing into flatbuffer
           quant_params: QuantParams object representing the q params of this tensor
                    is none if not quantized

        Returns:
            tuple of external_id, id_out and external input/output flags
        """
        id_out = len(xnn_graph.xvalues)
        ext_id = XNN_INVALID_VALUE_ID
        flag = 0

        # Dynamic quant isn't really a quant
        if quant_params is not None and quant_params.is_dynamic:
            tensor = quant_params.q_input

        # TODO tensor here for [placeholder -> q -> dq -> op] must be the placeholder node
        # This will break if we change the way q/dq are partitioned

        # Tensor can still be input if its quantizing node is an input
        is_input = self.is_graph_input(tensor) or (
            quant_params.is_input
            and not is_param_node(self.exported_program, quant_params.q_input)
            if quant_params
            else False
        )

        # Tensor can still be output if its quantizing node is an output
        is_output = self.is_graph_output(tensor) or (
            quant_params.is_output if quant_params else False
        )

        if is_input:
            tensor_input = tensor
            if (
                quant_params
                and quant_params.is_input
                and not is_param_node(self.exported_program, quant_params.q_input)
                and not self.is_graph_input(tensor)
            ):
                tensor_input = quant_params.q_input

            assert (
                tensor_input in self.external_ids.keys()
            ), f"Tensor {tensor_input}, is_input. ext_ids: {self.external_ids.keys()}"

            ext_id = self.external_ids[tensor_input].external_id
            xnn_graph.input_ids.append(id_out)
            flag = self.external_ids[tensor_input].io_type

        elif is_output:
            tensor_output = tensor
            if (
                quant_params
                and quant_params.is_output
                and not self.is_graph_output(tensor)
            ):
                tensor_output = list(tensor.users)[0]

            assert (
                tensor_output in self.external_ids.keys()
            ), f"Tensor {tensor_output} is_output. ext_ids: {self.external_ids.keys()}"

            ext_id = self.external_ids[tensor_output].external_id
            xnn_graph.output_ids.append(id_out)
            flag = self.external_ids[tensor_output].io_type

        return ext_id, id_out, flag

    def get_serialized_dtype(
        self,
        quant_params: Optional[QuantParams],
        node: torch.fx.Node,
        force_fp32: bool = False,
    ) -> XNNDatatype:
        # Default initialization
        dtype = XNNDatatype.xnn_datatype_fp32

        def get_node_dtype(node: torch.fx.Node) -> Optional[torch.dtype]:
            """
            Extract the tensor.dtype from the node meta data if possible
            """
            node_val = node.meta.get("val", None)
            if node_val is not None and isinstance(node_val, torch.Tensor):
                return node_val.dtype

        # only for static quant
        def get_per_channel_dtype(
            quant_params: QuantParams,
        ) -> XNNDatatype:
            if quant_params.dtype == torch.int32:
                return XNNDatatype.xnn_datatype_qcint32
            elif quant_params.dtype == torch.int8:
                if quant_params.per_channel_group:
                    # 4-bit per channel group quantized weights
                    # No 8-bit support yet
                    assert (
                        quant_params.is_qc4w is True
                    ), "Only 4-bit per channel group quantization is supported"
                    return XNNDatatype.xnn_datatype_qbint4
                elif quant_params.is_qc2w:
                    return XNNDatatype.xnn_datatype_qcint2
                else:
                    # 4/8-bit per channel quantized weights
                    return (
                        XNNDatatype.xnn_datatype_qcint4
                        if quant_params.is_qc4w
                        else XNNDatatype.xnn_datatype_qcint8
                    )
            else:
                raise RuntimeError(
                    f"Unable to resolve static quantized tensor dtype using quant params dtype: {quant_params.dtype}, [qmin, qmax]: {quant_params.qmin}, {quant_params.qmax} for per channel quantization"
                )

        if quant_params is not None:
            if quant_params.is_dynamic:
                dtype = XNNDatatype.xnn_datatype_qdint8
            else:
                if quant_params.per_channel:
                    dtype = get_per_channel_dtype(quant_params)
                else:
                    dtype = (
                        XNNDatatype.xnn_datatype_qint32
                        if quant_params.dtype == torch.int32
                        else XNNDatatype.xnn_datatype_qint8
                    )
        else:
            node_dtype = get_node_dtype(node)
            # fp16/bf16 tensors keep their datatype unless we've been asked to
            # force fp32 (e.g. biases for dynamic-quant or bf16 fully-connected),
            # in which case they fall back to the default fp32.
            float_dtype_map = {
                torch.float16: XNNDatatype.xnn_datatype_fp16,
                torch.bfloat16: XNNDatatype.xnn_datatype_bf16,
            }
            if not force_fp32:
                dtype = float_dtype_map.get(node_dtype, dtype)

        return dtype

    def get_quant_params(
        self, quant_params: QuantParams, xnn_graph: XNNGraph, external_tag: str = None
    ) -> XNNQuantParams:
        if quant_params.per_channel:
            scale = cast(torch.Tensor, quant_params.scale)
            buffer_idx = len(xnn_graph.constant_data)
            num_scales = scale.numel()

            if quant_params.per_channel_group:
                scale = scale.to(torch.bfloat16)

            # The bytes are read from the start of the storage in memory order.
            # Scales are small, so always copy them into storage of their own.
            scale = scale.clone(memory_format=torch.contiguous_format)

            num_bytes = scale.untyped_storage().nbytes()
            scale_array = ctypes.cast(
                scale.untyped_storage().data_ptr(),
                ctypes.POINTER(ctypes.c_char * num_bytes),
            ).contents
            scale_name = hashlib.sha256(bytes(scale_array)).hexdigest()
            scale_name = "scale_" + scale_name
            xnn_graph.constant_data.append(
                ConstantDataOffset(
                    offset=UINT64_MAX, size=num_bytes, named_key=scale_name
                )
            )
            if external_tag is not None:
                logging.info(
                    f"Adding constant data with name, key {scale_name} and external_tag {external_tag} to named_data_store"
                )
            self._named_data_store.add_named_data(
                scale_name, bytes(scale_array), CONSTANT_TENSOR_ALIGNMENT, external_tag
            )

            if quant_params.per_channel_group:
                return PerChannelGroupQuant(
                    scale=[],
                    channel_dim=quant_params.axis,
                    group_size=quant_params.group_size,
                    scale_buffer_idx=buffer_idx,
                    num_scales=num_scales,
                )
            else:
                return PerChannelQuant(
                    scale=[],
                    channel_dim=quant_params.axis,
                    scale_buffer_idx=buffer_idx,
                    num_scales=num_scales,
                )
        elif quant_params.is_dynamic:
            # NB:
            # We use per_token quantization for per_tensor quantization
            # Beacuase that's the only option in XNNPACK in absance of per_tensor dynamic quantization
            # TODO: Upstream support for per_tensor dynamic quantization or broadcasting same scale value internally
            return PerTokenDynamicQuant(
                num_nonbatch_dims=quant_params.num_nonbatch_dims,
            )

        return PerTensorQuant(
            scale=cast(float, quant_params.scale),
            zero_point=cast(int, quant_params.zp),
        )

    @staticmethod
    def _check_per_channel_group_params(
        quant_params: QuantParams, dims: List[int]
    ) -> None:
        # Make sure things are lining up for per_channel_group quantization case
        # Has to be done this late because we don't have clean access to the actual tensor
        assert quant_params.per_channel_group, "Not per_channel_group quantization"
        # linear weights will be in [oc, ic]. And per_channel quantization must be on axis 0
        num_groups = cast(torch.Tensor, quant_params.scale).shape[1]
        assert (
            quant_params.axis == 0
        ), f"For per_channel_group quant, axis must be 0, but got {quant_params.axis}"
        assert (
            len(dims) == 2
        ), f"For per_channel_group quant, expecting linear weights to be 2d, but got {len(dims)}"
        assert (
            num_groups > 0 and quant_params.group_size > 0
        ), f"For per_channel_group quant, num_groups and group_size must be > 0, but got num_groups: {num_groups}, group_size: {quant_params.group_size}"
        output_channels = dims[quant_params.axis]
        input_channels = dims[quant_params.axis ^ 1]
        assert (
            quant_params.group_size % 32 == 0
        ), f"Delegation to XNNPACK requires group_size to be a multiple of 32, but got {quant_params.group_size}"
        assert (
            output_channels == cast(torch.Tensor, quant_params.scale).shape[0]
        ), f"For per_channel_group quant, expecting output channels to match scale.shape[0], gut got: {output_channels}, scale.shape[0]: {quant_params.scale.shape[0]}"
        assert (
            input_channels % num_groups == 0
        ), f"For per_channel_group quant, expecting input channels to be divisible by num_groups, but got ic: {input_channels}, num_groups: {num_groups}"
        assert (
            input_channels % quant_params.group_size == 0
        ), f"For per_channel_group quant, expecting input channels to be divisible by group_size, but got ic: {input_channels}, group_size: {quant_params.group_size}"
        assert (
            input_channels / quant_params.group_size == num_groups
        ), f"For per_channel_group quant, expecting input channels // group_size == num_groups, but got ic: {input_channels}, group_size: {quant_params.group_size}, num_groups: {num_groups}"

        # For now group quantization is only supported for 4b weights
        assert quant_params.is_qc4w, "Only 4b group quantization is supported"

    def define_tensor(  # noqa: C901
        self,
        tensor: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        convert_to_nhwc: bool = False,
        swap_in_out_for_weights: bool = False,
        quant_params: Optional[QuantParams] = None,
        force_fp32: bool = False,
        groups: int = 1,
    ) -> None:
        """
        Defines an tensor value into the XNNGraph

        Args:
            tensor: EdgeIR Tensor that is being defined into xnn_graph
            xnn_graph: XNNGraph object for serializing into flatbuffer
            vals_to_ids: dictionary mapping edge_graph values(node targets) to
                        their corresponding ids in XNNGraph
            convert_to_nhwc: bool to indicate whether tensor shape should be permuted to
                        reflect the nhwc memory format.
            swap_in_out_for_weights: bool to indicate whether tensor shape should be
                        permuted and reshape from (inc, oc/groups, height, width) to (oc, inc/groups, height, width)
                        , which should be used for depthwise/transpose convolution
                        weights. This is only valid for tensors which hold
                        constant data. If used along with convert_to_nhwc, this
                        swap will happen before converting to nhwc.
            quant_params: Quantization meta data for this tensor, None if it is not quantized
            force_fp32: serialize floating constants such as convolution filters or GEMM biases in fp32
            groups: number of groups for swap_in_out_for_weights
        """

        assert (
            swap_in_out_for_weights or groups == 1
        ), "groups is option for swap_in_out_for_weights"

        # Tag added by ChannelsLastTaggedReshapePass.
        convert_to_nhwc |= tensor.meta.get(
            ChannelsLastTaggedReshapePass.XNN_NHWC_NODE, False
        )
        # A regular constant can have several physical encodings in the same
        # subgraph, such as an OHWI filter and an NCHW operand. Reuse the ID
        # for the requested encoding before reading or serializing its data.
        dtype = None
        constant_key = None
        const_node = tensor if quant_params is None else quant_params.q_input
        if (
            (quant_params is None or quant_params.dtype != torch.int32)
            and const_node.op in ("placeholder", "get_attr")
            and is_param_node(self.exported_program, const_node)
        ):
            dtype = self.get_serialized_dtype(quant_params, tensor, force_fp32)
            quant_key = (
                None
                if quant_params is None
                else (
                    _to_hashable(quant_params.scale),
                    _to_hashable(quant_params.zp),
                    quant_params.axis,
                    quant_params.group_size,
                )
            )
            constant_key = (
                const_node,
                dtype,
                convert_to_nhwc,
                swap_in_out_for_weights,
                groups,
                quant_key,
            )
            if constant_key in self._constant_ids:
                vals_to_ids[tensor] = self._constant_ids[constant_key]
                return
        # A statically quantized bias is scaled by its consumer's input and
        # weight scales, so even a shared bias needs a value per use.
        elif quant_params is None or quant_params.dtype != torch.int32:
            if tensor in vals_to_ids:
                return
            if quant_params is not None and quant_params.q_input in vals_to_ids:
                vals_to_ids[tensor] = vals_to_ids[quant_params.q_input]
                return

        # Get new xnn id for tensor value
        ext_id, id_out, flag = self.gen_ids_and_flags(tensor, xnn_graph, quant_params)
        dims = get_shape(tensor)
        dims = [1] if len(dims) == 0 else dims

        # check for per_channel_group quantization
        if quant_params and quant_params.per_channel_group:
            self._check_per_channel_group_params(quant_params, dims)

        # constant values serialize data
        buffer_idx = self.get_serialized_buffer_index(
            tensor,
            xnn_graph,
            vals_to_ids,
            convert_to_nhwc,
            swap_in_out_for_weights,
            quant_params,
            force_fp32,
            groups,
        )

        # convert tensor shape must reflect memory format, default is contiguous, so
        # only permute shape if we are converting the tensor to nhwc format
        if swap_in_out_for_weights:
            dims = [dims[1] * groups, dims[0] // groups] + dims[2:]
        if convert_to_nhwc:
            check_or_raise(len(dims) == 4, "Converting to nhwc requires 4d tensor")
            dims = [dims[i] for i in PERM_NCHW_TO_NHWC]

        if dtype is None:
            dtype = self.get_serialized_dtype(quant_params, tensor, force_fp32)
        tvalue = XNNTensorValue(
            datatype=dtype,
            num_dims=len(dims),
            dims=dims,
            external_id=ext_id,
            constant_buffer_idx=buffer_idx,
            flags=flag,
            id_out=id_out,
        )

        # Override the quant params axis since we have
        # updated the weights for depthwise/ transposed_conv2d, with that the out_channels dim
        # will be dims[3] instead of dims[0]. Let's update the per_channel
        # quant axis to match the new weight tensor before serializing
        if swap_in_out_for_weights and (quant_params and quant_params.per_channel):
            if quant_params.axis == 0:
                quant_params.axis = len(dims) - 1
            elif quant_params.axis == 1:
                quant_params.axis = 0
            else:
                check_or_raise(
                    False,
                    f"Unsupported weight per channel quantization axis for depthwise conv2d / conv_transpose2d : {quant_params.axis}, expecting 0 / 1.",
                )

        # Serialize tensor value
        custom_meta = tensor.meta.get("custom", None)
        external_tag = (
            custom_meta.get("delegate_constant_tag", None) if custom_meta else None
        )
        ser_val = (
            XValue(xvalue_union=tvalue)
            if quant_params is None
            else XValue(
                xvalue_union=XNNQuantizedTensorValue(
                    tensor_value=tvalue,
                    quant_params=self.get_quant_params(
                        quant_params, xnn_graph, external_tag
                    ),
                )
            )
        )

        xnn_graph.xvalues.append(ser_val)
        vals_to_ids[tensor] = id_out
        if constant_key is not None:
            self._constant_ids[constant_key] = id_out
        elif quant_params is not None:
            vals_to_ids[quant_params.q_input] = id_out

    @staticmethod
    def convert_to_qc4w(inp: torch.Tensor) -> torch.Tensor:
        """
        Convert a tensor to a quantized channelwise tensor 4bit tensor
        """

        import torch.nn.functional as F

        # Assert we got a properly quantized tensor.
        min, max = inp.min().item(), inp.max().item()
        assert (
            max <= 7 and min >= -8
        ), f"convert_to_qc4w: [min,max] out of [-8, 7] range, got [{min}, {max}]"

        # Assuming we have a 2d tensor
        if inp.ndim != 2:
            inp = inp.squeeze()
        assert (
            inp.ndim == 2
        ), f"convert_to_qc4w: expecting input tensor to be 2d, got {inp.ndim}"

        # pad ic
        if inp.shape[-1] % 2 != 0:
            inp = F.pad(input=inp, pad=(0, 1, 0, 0), mode="constant", value=0)

        # Shape after padding
        oc, ic = inp.shape
        assert ic % 2 == 0, "convert_to_qc4w: expecting ic to be even"

        # Adjust inp tensor for zp
        inp = inp.to(dtype=torch.uint8) + 8

        # Prepare the Result tensor
        inp = inp.contiguous().view(-1)
        return (inp[1::2] << 4 | inp[::2]).view(oc, int(ic / 2))

    @staticmethod
    def convert_to_qc2w(inp: torch.Tensor) -> torch.Tensor:
        """
        Pack a [-2, 1] tensor as XNNPACK qcint2: two's complement crumbs, four
        per byte from the low bits up, contiguous across rows (rows are not
        padded to a byte boundary).
        """
        import torch.nn.functional as F

        min, max = inp.min().item(), inp.max().item()
        assert (
            max <= 1 and min >= -2
        ), f"convert_to_qc2w: [min,max] out of [-2, 1] range, got [{min}, {max}]"

        crumbs = (inp.contiguous().view(-1).to(torch.int16) & 0x3).to(torch.uint8)
        crumbs = F.pad(crumbs, (0, -crumbs.numel() % 4)).view(-1, 4)
        return crumbs[:, 0] | crumbs[:, 1] << 2 | crumbs[:, 2] << 4 | crumbs[:, 3] << 6

    def get_serialized_buffer_index(
        self,
        tensor: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        convert_to_nhwc: bool,
        swap_in_out_for_weights: bool,
        quant_params: Optional[QuantParams],
        force_fp32: bool = False,
        groups: int = 1,
    ) -> int:
        """
        If tensor holds some constant data, serialize it and return the
        index of its placement in the constant buffer

        Args:
            tensor: EdgeIR Tensor that is being defined into xnn_graph
            xnn_graph: XNNGraph object for serializing into flatbuffer
            vals_to_ids: dictionary apping edge_graph values(node targets) to
                        their corresponding ids in XNNGraph
            convert_to_nhwc: bool to indicate whether tensor shape should be permuted to
                        reflect the nhwc memory format.
            swap_in_out_for_weights: bool to indicate whether tensor shape should be
                        permuted and reshape from (inc, oc/groups, height, width) to (oc, inc/groups, height, width)
                        , which should be used for depthwise/transpose convolution
                        weights. This is only valid for tensors which hold
                        constant data. If used along with convert_to_nhwc, this
                        swap will happen before converting to nhwc.
            quant_params: Quantization meta data for this tensor, None if it is not quantize
            force_fp32: serialize the floating constant in fp32
            groups: groups for swap_in_out_for_weights

        Returns:
            buffer_idx: idx of the serialized data. 0 If not associated constant
                        data
        """

        assert (
            swap_in_out_for_weights or groups == 1
        ), "groups is option for swap_in_out_for_weights"

        # The get_attr node is the input to quant_params.
        get_attr_node = tensor if quant_params is None else quant_params.q_input
        if not is_param_node(self.exported_program, get_attr_node):
            check_or_raise(
                not swap_in_out_for_weights,
                "Swapping N and C dimensions is only valid for constant data tensors",
            )
            return 0

        buffer_idx = len(xnn_graph.constant_data)
        const_val = get_param_tensor(self.exported_program, get_attr_node)
        assert const_val is not None and isinstance(const_val, torch.Tensor)
        const_val = const_val.contiguous()

        # Quantize buffer if static data is indeed quantized
        if quant_params is not None and not quant_params.is_dynamic:
            const_val = quant_params.quantize_tensor(const_val).contiguous()
        elif const_val.dtype not in (torch.float16, torch.bfloat16) or force_fp32:
            # ensure that the const is fp32
            const_val = const_val.to(dtype=torch.float32).contiguous()

        if swap_in_out_for_weights:
            # Permute and reshape the tensor from (inc, oc/groups, height, width) to (oc, inc/groups, height, width)
            # which should be used for depthwise/transpose convolution weights for XNNPACK
            shape = const_val.shape
            const_val = const_val.reshape(
                (groups, const_val.shape[0] // groups) + tuple(const_val.shape[1:])
            )
            const_val = const_val.permute((0, 2, 1) + tuple(range(3, const_val.dim())))
            const_val = const_val.reshape(
                (shape[1] * groups, shape[0] // groups) + tuple(shape[2:])
            ).contiguous()

        if convert_to_nhwc:
            const_val = const_val.to(memory_format=torch.channels_last)

        if quant_params is not None and quant_params.is_qc4w:
            const_val = self.convert_to_qc4w(const_val)
        elif quant_params is not None and quant_params.is_qc2w:
            const_val = self.convert_to_qc2w(const_val)

        # The bytes are read from the start of the storage, so a view of a
        # larger tensor needs its own copy.
        if const_val.nbytes != const_val.untyped_storage().nbytes():
            const_val = const_val.clone()

        size = const_val.untyped_storage().nbytes()
        array_type = ctypes.c_char * size
        array = ctypes.cast(
            const_val.untyped_storage().data_ptr(),
            ctypes.POINTER(array_type),
        ).contents

        check_or_raise(
            size > 0,
            f"Serializing constant data node {tensor} but tensor value has no bytes",
        )
        sha256_hash = hashlib.sha256(bytes(array))
        named_key = sha256_hash.hexdigest()

        size = const_val.untyped_storage().nbytes()
        xnn_graph.constant_data.append(
            ConstantDataOffset(offset=UINT64_MAX, size=size, named_key=named_key)
        )

        custom_meta = tensor.meta.get("custom", None)
        external_tag = (
            custom_meta.get("delegate_constant_tag", None) if custom_meta else None
        )
        if external_tag is not None:
            logging.info(
                f"Adding constant data with name {tensor.name}, key {named_key} and external_tag {external_tag} to named_data_store"
            )
        self._named_data_store.add_named_data(
            named_key,
            bytes(array),
            alignment=CONSTANT_TENSOR_ALIGNMENT,
            external_tag=external_tag,
        )

        return buffer_idx

    def define_nodes_tensor_inputs_outputs(
        self,
        node: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        convert_to_nhwc: bool = False,
        input_type_map: Optional[InputTypeToIndex] = None,
    ) -> None:
        # serialize node outputs if not already defined
        self.define_tensor(
            node,
            xnn_graph,
            vals_to_ids,
            quant_params=QuantParams.from_outputs(node),
            convert_to_nhwc=convert_to_nhwc,
        )

        if input_type_map is None:
            # serialize node inputs if not already defined
            for inp in node.all_input_nodes:
                self.define_tensor(
                    inp,
                    xnn_graph,
                    vals_to_ids,
                    quant_params=QuantParams.from_inputs(inp, self._exported_program),
                    convert_to_nhwc=convert_to_nhwc,
                )
        else:
            num_inputs = 3 if input_type_map.node_bias is not None else 2
            check_or_raise(
                num_inputs == len(node.all_input_nodes),
                f"Invalid input type map given, {input_type_map}, {num_inputs}, {node.all_input_nodes}",
            )
            # Define Input Node
            input_node = get_input_node(node, input_type_map.node_input)
            input_quant_params = QuantParams.from_inputs(
                input_node, self._exported_program
            )
            self.define_tensor(
                input_node,
                xnn_graph,
                vals_to_ids,
                quant_params=input_quant_params,
                convert_to_nhwc=convert_to_nhwc,
            )
            # Define Weight Node
            weight_node = get_input_node(node, input_type_map.node_weight)
            weight_quant_params = QuantParams.from_weights(
                weight_node, self._exported_program
            )
            self.define_tensor(
                weight_node,
                xnn_graph,
                vals_to_ids,
                quant_params=weight_quant_params,
                convert_to_nhwc=convert_to_nhwc,
            )
            # Define Bias Node
            if input_type_map.node_bias is not None:
                bias_node = get_input_node(node, input_type_map.node_bias)
                bias_quant_params = QuantParams.from_bias(
                    bias_node, weight_quant_params, input_quant_params
                )
                # XNNPACK's bf16 fully-connected (bf16_bf16_f32) takes a bf16
                # activation/weight but an fp32 bias, so force the bias to fp32.
                weight_val = weight_node.meta.get("val", None)
                bias_force_fp32 = (
                    weight_val is not None and weight_val.dtype == torch.bfloat16
                )
                self.define_tensor(
                    bias_node,
                    xnn_graph,
                    vals_to_ids,
                    quant_params=bias_quant_params,
                    convert_to_nhwc=False,  # Bias is generally 1d and can not be in NHWC
                    force_fp32=bias_force_fp32,
                )

    def define_node(
        self,
        node: torch.fx.Node,
        xnn_graph: XNNGraph,
        vals_to_ids: Dict[torch.fx.Node, int],
        debug_handle: int,
    ) -> None:
        raise NotImplementedError("NodeVisitor must be extended!")


# This will hold mapping of all node names to the visitor class that will define
# the torch.fx.Node object into the XNNGraph. Don't use it directly!
_node_visitor_dict = {}


def register_node_visitor(visitor):
    assert (
        isinstance(visitor, type)
        and issubclass(visitor, NodeVisitor)
        and hasattr(visitor, "target")
    ), f"Illformed NodeVisitor subclass, can't register!, got: {visitor}"
    _node_visitor_dict[visitor.target] = visitor


# @lru_cache - TODO enable caching - ATM dict being non hashable is causing issues with LRU cache
def get_node_visitors(
    exported_program: ExportedProgram,
    external_ids: Dict,
    named_data_store: NamedDataStore,
    *,
    constant_ids: ConstantIds,
) -> Dict[str, NodeVisitor]:
    """Create the visitors for one graph, sharing its cache of constant encodings."""
    node_visitors = {}
    for target, visitor in _node_visitor_dict.items():
        assert callable(
            visitor
        ), f"Expecting a callable class, but got {visitor} of type {type(visitor)}"
        node_visitors[target] = visitor(
            exported_program, external_ids, named_data_store, constant_ids
        )
    return node_visitors
