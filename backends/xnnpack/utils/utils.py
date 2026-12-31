# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, cast, List, Optional, Sequence, Tuple

import torch
from executorch.backends.transforms.remove_clone_ops import RemoveCloneOpsTransform

from executorch.backends.xnnpack.utils.quant_utils import is_dequant
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops

from torch._export.utils import (
    get_buffer,
    get_lifted_tensor_constant,
    get_param,
    is_buffer,
    is_lifted_tensor_constant,
    is_param,
)
from torch.fx.experimental.symbolic_shapes import has_free_symbols
from torchao.quantization.pt2e.utils import _is_conv_node, _is_conv_transpose_node


### XNNPACK Utils ###
PERM_NCHW_TO_NHWC = [0, 2, 3, 1]
PERM_NHWC_TO_NCHW = [0, 3, 1, 2]

# Names of the GEMMs whose weight or bias a node computes from params. The GEMM
# configs set it while checking a GEMM, which may still be rejected, and
# FoldComputedParamsPass reads it in the delegate, where node names are kept.
COMPUTED_PARAM_TAG = "xnn_computed_param"


def check_or_raise(condition: bool, err: str) -> None:
    """
    Raises runtime error if condition is false, with the given error message

    Args:
        condition: boolean condition to check
        err: error message to raise if condition is not true
    """
    if not condition:
        raise RuntimeError(err)


def is_node(node: Any) -> bool:
    """
    returns true if node is a torch.fx.Node, otherwise false
    """
    return isinstance(node, torch.fx.Node)


def is_getitem(node: torch.fx.Node) -> bool:
    if node.op != "call_function":
        return False

    return node.target.__name__ == "getitem"  # pyre-ignore


def get_input_node(node: torch.fx.Node, input_index: int) -> torch.fx.Node:
    return cast(torch.fx.Node, node.args[input_index])


def is_dtype_cast(node: torch.fx.Node) -> bool:
    """A _to_copy that changes dtype keeps the layout of its input and is
    serialized as a convert node, not a transpose."""
    src = node.args[0]
    return (
        isinstance(src, torch.fx.Node)
        and "val" in src.meta
        and "val" in node.meta
        and node.meta["val"].dtype != src.meta["val"].dtype
    )


def is_identity_to_copy(node: torch.fx.Node) -> bool:
    return (
        node.target == exir_ops.edge.aten._to_copy.default
        and not is_dtype_cast(node)
        and get_input_node(node, 0).meta["val"].dim_order()
        == node.meta["val"].dim_order()
    )


def normalize_mean_dims(mean_dims: Sequence[int] | int | None, rank: int) -> List[int]:
    """Return mean dims as non-negative indices for the given rank."""
    if rank <= 0:
        raise ValueError(f"Expected rank > 0, got {rank}")
    if isinstance(mean_dims, int):
        mean_dims = [mean_dims]
    # None and an empty list both average over every dim.
    if not mean_dims:
        return list(range(rank))
    normalized_dims = []
    for dim in mean_dims:
        if dim < -rank or dim >= rank:
            raise ValueError(f"Dimension out of range: {dim} for rank {rank}")
        normalized_dims.append(dim % rank)
    return normalized_dims


def is_global_avg_pool_mean(node: torch.fx.Node) -> bool:
    """
    Whether a mean.dim node averages a 4D tensor across dims [2, 3] with
    keepdim=True, which lowers to Global Average Pooling on an NHWC input.
    XNNPACK has no bf16 Global Average Pooling, so this is False for bf16.
    """
    if not (len(node.args) >= 3 and bool(node.args[2])):
        return False
    if node.meta["val"].dtype == torch.bfloat16:
        return False
    # With keepdim the output has the input's rank. Reading it from the mean
    # itself keeps this valid inside ChannelsLastTaggedReshapePass, which can
    # replace the mean's input with a node that has no "val" yet.
    rank = node.meta["val"].dim()
    return rank == 4 and sorted(normalize_mean_dims(node.args[1], rank)) == [2, 3]


def normalize_pool2d_args(
    node: torch.fx.Node, has_dilation: bool
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Return (kernel, stride, padding, dilation) for a pool2d node as 2-element lists.

    Applies the aten schema defaults: an int or 1-element list broadcasts to both
    dimensions, an omitted or empty stride means kernel_size, padding defaults to
    0 and dilation to 1.
    """
    args = node.args

    def pair(index: int, default: Optional[List[int]] = None) -> List[int]:
        value = args[index] if len(args) > index else None
        if isinstance(value, int):
            return [value, value]
        values = list(value) if value is not None else []
        if not values:
            return cast(List[int], default)
        return [values[0], values[0]] if len(values) == 1 else [values[0], values[1]]

    kernel = pair(1)
    stride = pair(2, kernel)
    padding = pair(3, [0, 0])
    dilation = pair(4, [1, 1]) if has_dilation else [1, 1]
    return kernel, stride, padding, dilation


def why_not_x2_nearest_upsample(node: torch.fx.Node) -> Optional[str]:
    """
    XNNPACK lowers upsample_nearest2d as concatenate4 + depth_to_space_2d,
    which only expresses exact x2 scaling of a static 4D tensor. Returns the
    reason a node cannot take that path, or None if it can. Shared by the
    partitioner and the quantizer so they agree on which nodes are lowered.
    """
    in_shape = get_input_node(node, 0).meta["val"].shape
    out_shape = node.meta["val"].shape
    if has_free_symbols(in_shape) or has_free_symbols(out_shape):
        return "dynamic output sizes are not supported"
    if len(in_shape) != 4:
        return "only 4D inputs are supported"
    if out_shape[-2] != 2 * in_shape[-2] or out_shape[-1] != 2 * in_shape[-1]:
        return "only x2 nearest upsampling is supported"
    # PyTorch indexes with an explicit scale as given, so e.g. 2.004 doubles
    # the size but picks different source pixels than x2.
    scale_factors = (
        node.args[2] if len(node.args) > 2 else node.kwargs.get("scale_factors")
    )
    if scale_factors is not None and any(s != 2.0 for s in scale_factors):
        return "only an exact x2 scale factor is supported"
    return None


def get_relu_fused_node(node: torch.fx.Node) -> Optional[torch.fx.Node]:
    """
    Checks if the current node is only consumed by a relu node and can be fused,
    if so, we return the relu node that can be fused, otherwise return None
    """
    if (
        len(node.users) == 1
        and list(node.users.keys())[0].target == exir_ops.edge.aten.relu.default
    ):
        relu_node = list(node.users.keys())[0]
        return relu_node

    return None


def is_get_attr_node(node: torch.fx.Node) -> bool:
    """
    Returns true if the given node is a get attr node for a tensor of the model
    """
    return isinstance(node, torch.fx.Node) and node.op == "get_attr"


def is_param_node(exp_prog: ExportedProgram, node: torch.fx.Node) -> bool:
    return (
        is_get_attr_node(node)
        or is_param(exp_prog, node)
        or is_buffer(exp_prog, node)
        or is_lifted_tensor_constant(exp_prog, node)
    )


def is_foldable_broadcast_operand(
    exp_prog: ExportedProgram, node: torch.fx.Node
) -> bool:
    """
    A rank < 4 constant operand of a broadcasting op that ChannelsLastTaggedReshapePass
    can reshape to 4D and lay out as NHWC ahead of time. A mutated buffer is
    not constant, and a symbolic shape cannot be expressed in XNNStaticReshape.
    """
    if node.op != "placeholder" or not is_param_node(exp_prog, node):
        return False
    signature = exp_prog.graph_signature
    buffer = signature.inputs_to_buffers.get(node.name)
    if buffer in signature.buffers_to_mutate.values():
        return False
    val = node.meta.get("val", None)
    return (
        isinstance(val, torch.Tensor)
        and not has_free_symbols(val.shape)
        and 0 < val.dim() < 4
        and val.numel() > 1
    )


def get_param_tensor(
    exp_prog: ExportedProgram, node: torch.fx.Node
) -> Optional[torch.Tensor]:
    if node is None:
        return None
    elif is_param(exp_prog, node):
        return get_param(exp_prog, node)
    elif is_buffer(exp_prog, node):
        return get_buffer(exp_prog, node)
    elif is_lifted_tensor_constant(exp_prog, node):
        return get_lifted_tensor_constant(exp_prog, node)
    elif is_get_attr_node(node):
        # This is a hack to support both lifted and unlifted graph
        try:
            return getattr(node.graph.owning_module, node.target)
        except AttributeError:
            return getattr(exp_prog.graph_module, node.target)
    raise RuntimeError(f"unsupported param type, {node.op}.")


def get_tensor_name(exp_prog: ExportedProgram, node: torch.fx.Node) -> str:
    if node is None:
        return ""
    if is_param(exp_prog, node):
        return exp_prog.graph_signature.inputs_to_parameters[node.name]
    elif is_buffer(exp_prog, node):
        return exp_prog.graph_signature.inputs_to_buffers[node.name]
    elif is_lifted_tensor_constant(exp_prog, node):
        return exp_prog.graph_signature.inputs_to_lifted_tensor_constants[node.name]
    else:
        assert isinstance(node.target, str)
        return node.target

    return ""


def get_source_fn(node: torch.fx.Node) -> Optional[torch.fx.Node]:
    """
    Returns the source fn of the given node, return None if something goes wrong
    """
    if (
        node.op != "call_function"
        or (source_fn_st := node.meta.get("source_fn_stack", None)) is None
    ):
        return None
    source_fn = source_fn_st[-1]
    return source_fn[1]


def get_groups_from_conv(conv_node: torch.fx.Node) -> int:
    if _is_conv_node(conv_node):
        in_node = cast(torch.fx.Node, conv_node.args[0])
        weight_node = cast(torch.fx.Node, conv_node.args[1])
        # groups isn't given to us in the training graph so we deduce it from the weight shape
        # and the input shape

        # input shape is (N, C_in, H_in, W_in)
        in_channels = in_node.meta["val"].shape[1]

        # weight shape is (C_out, C_in/groups, kernel_size[0], kernel_size[1])
        in_groups = weight_node.meta["val"].shape[1]

        return in_channels // in_groups
    elif _is_conv_transpose_node(conv_node):
        weight_node = cast(torch.fx.Node, conv_node.args[1])
        # groups isn't given to us in the training graph so we deduce it from the weight shape
        # and the output shape

        # weight shape is (C_in, C_out/groups, kernel_size[0], kernel_size[1])
        out_groups = weight_node.meta["val"].shape[1]

        # output shape is (N, C_out, H_out, W_out)
        out_channels = conv_node.meta["val"].shape[1]

        return out_channels // out_groups

    raise RuntimeError(f"expected {conv_node} to be a conv or conv_transpose node")


def is_full_volume_conv3d(node: torch.fx.Node) -> bool:
    """Check if an accepted Conv3d is one linear projection of each input volume."""
    x, weight, _, _, padding, dilation, _, _, _ = node.args
    return (
        x.meta["val"].shape[1:] == weight.meta["val"].shape[1:]
        and not any(padding)
        and all(d == 1 for d in dilation)
    )


def conv3d_rejection_reason(node: torch.fx.Node, ep: ExportedProgram) -> Optional[str]:
    """Check the unquantized geometry, dtypes and buffer immutability.

    The partitioner additionally resolves static weight and bias dependencies and
    checks the batch and the memory formats.
    A kernel covering the whole unpadded input depth gives one output frame for
    any depth stride, so the Conv3d is a Conv2d over the merged channels and
    frames.
    """
    x, weight, bias, _, padding, _, transposed, out_padding, _ = node.args
    features = x.meta["val"].shape[1:]
    kernel = weight.meta["val"].shape
    if transposed:
        return "Transposed Conv3d cannot be lowered to a Conv2d"
    if padding[0] or any(out_padding):
        return f"Conv3d requires zero depth padding (got {padding}, output padding {out_padding})"
    if (
        len(kernel) != 5
        or not all(isinstance(d, int) for d in (*features, *kernel))
        or features[1] != kernel[2]
    ):
        return "Conv3d requires a kernel covering the full depth of a static input"

    dtype = x.meta["val"].dtype
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return "Conv3d requires an unquantized floating-point input"
    signature = ep.graph_signature
    params = (weight,) if bias is None else (weight, bias)
    for param in params:
        if param.meta["val"].dtype != dtype:
            return f"Conv3d parameter {param} must have the input dtype {dtype}"
        if (
            signature.inputs_to_buffers.get(param.name)
            in signature.buffers_to_mutate.values()
        ):
            return f"Conv3d parameter {param} is a mutated buffer"

    # Clone removal runs before this pass in the delegate. Account for copies
    # at partition time as well, since they preserve the dequantized values.
    while (
        x.target == exir_ops.edge.aten.view_copy.default
        or x.target in RemoveCloneOpsTransform.clone_ops
        or (
            x.target
            in (
                exir_ops.edge.aten._to_copy.default,
                exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
            )
            and not is_dtype_cast(x)
        )
    ):
        x = x.args[0]
    if is_dequant(x):
        return "Conv3d does not support a dequantized activation"
    return None


def is_depthwise_conv(
    kernel_shape: Tuple[int, ...], groups: int = 1, is_transpose: bool = False
) -> bool:
    """
    A convolution is depthwise if:
        1) groups = input_channels (i.e. group_input_channels = 1)
        2) output_channels is a positive integer multiple of input channels

    For standard convolutions:
        weight shape = (out_channels, in_channels_per_group, height, width)
    For transposed convolutions:
        weight shape = (in_channels, out_channels_per_group, height, width)

    Returns True if the convolution is depthwise
    """
    if len(kernel_shape) < 2 or groups < 1:
        return False

    if is_transpose:
        group_input_channels = int(kernel_shape[0] / groups)
        group_output_channels = kernel_shape[1]
    else:
        group_input_channels = kernel_shape[1]
        group_output_channels = int(kernel_shape[0] / groups)

    return (
        group_input_channels == 1 and group_output_channels % group_input_channels == 0
    )
