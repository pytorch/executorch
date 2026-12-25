# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import Any, Dict, Optional

import torch
from executorch.backends.qualcomm.utils.constants import (
    QCOM_DTYPE,
    QCOM_QUANT_MAX,
    QCOM_QUANT_MIN,
)
from torch._export.utils import (
    get_buffer,
    get_lifted_tensor_constant,
    get_param,
    is_buffer,
    is_lifted_tensor_constant,
    is_param,
)
from torch._subclasses.fake_tensor import maybe_get_fake_constant


def get_attr_from_target(graph_module: torch.fx.GraphModule, target: str) -> Any:
    """Resolve a possibly dotted get_attr target (e.g. ``linear.weight``)."""
    attr: Any = graph_module
    for target_atom in target.split("."):
        attr = getattr(attr, target_atom)
    return attr


def set_attr_from_target(
    graph_module: torch.fx.GraphModule, target: str, replacement: Any
) -> None:
    """Assign to a possibly dotted get_attr target (e.g. ``linear.weight``)."""
    attr: Any = graph_module
    target_list = target.split(".")
    for target_atom in target_list[:-1]:
        attr = getattr(attr, target_atom)
    setattr(attr, target_list[-1], replacement)


def is_parameter(
    node: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> bool:
    return (
        node.op == "get_attr"
        or is_param(edge_program, node)
        or is_buffer(edge_program, node)
        or is_lifted_tensor_constant(edge_program, node)
    )


def get_parameter(
    node: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> torch.Tensor:
    param = None
    if is_param(edge_program, node):
        param = get_param(edge_program, node)
    if is_buffer(edge_program, node):
        param = get_buffer(edge_program, node)
    if is_lifted_tensor_constant(edge_program, node):
        param = get_lifted_tensor_constant(edge_program, node)
    if node.op == "get_attr":
        assert isinstance(node.target, str)
        try:
            param = getattr(node.graph.owning_module, node.target)
        except AttributeError:
            param = getattr(edge_program.graph_module, node.target)
    assert (
        param is not None
    ), f"Expect {node.name} to be parameter, buffer, get_attr, or lifted tensor constant"
    # update node.meta["val"] to qualified QNN datatype (e.g. i64 to i32)
    assert isinstance(param, torch.Tensor), "Expect parameter to be tensor"
    param = param.type(node.meta["val"].dtype)
    return param


def set_parameter(
    param: torch.Tensor, node: torch.fx.Node, edge_program: torch.export.ExportedProgram
):
    status = False
    if is_param(edge_program, node):
        edge_program.state_dict[
            edge_program.graph_signature.inputs_to_parameters[node.name]
        ] = param
        status = True
    if is_buffer(edge_program, node):
        buffer_name = edge_program.graph_signature.inputs_to_buffers[node.name]
        if buffer_name in edge_program.graph_signature.non_persistent_buffers:
            edge_program.constants[buffer_name] = param
        else:
            edge_program.state_dict[buffer_name] = param
        status = True
    assert status, "Failed to set parameter"


def is_graph_input(
    tensor: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> bool:
    """
    Check if the given tensor is a graph input

    Args:
        tensor: EdgeIR Tensor that is being checked for graph input
    """
    return tensor.op == "placeholder" and not is_parameter(tensor, edge_program)


def is_mutable_buffer_input(
    node: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> bool:
    """
    Check if the given tensor is a mutable buffer input
    Args:
        node: EdgeIR node that is being checked for mutable buffer input
    """
    if node.op == "placeholder" and is_buffer(edge_program, node):
        fqn = edge_program.graph_signature.inputs_to_buffers[node.target]
        # if the buffer is mutated then record that
        return fqn in edge_program.graph_signature.buffers_to_mutate.values()


def is_static_parameter(
    node: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> bool:
    """
    Check if the given tensor is a parameter, buffer or constant that the model never
    writes
    """
    return is_parameter(node, edge_program) and not is_mutable_buffer_input(
        node, edge_program
    )


def is_graph_output(node: torch.fx.Node, output_index: Optional[int] = None) -> bool:
    """
    Check if the given tensor is used as a graph output

    Args:
        node: EdgeIR Tensor that is being checked for graph output
        output_index: for a multi-output node, restrict the check to this
            output. Without it a single escaping output would mark every
            output of the node as a graph output, publishing values that
            nothing consumes.
    """
    for user in node.users.keys():
        if user.op == "output":
            return True
        # getitem node is skipped, check the op_skip_ops.py
        # call_module targets are plain strings and have no __name__
        if getattr(user.target, "__name__", "") == "getitem":
            if output_index is not None and user.args[1] != output_index:
                continue
            if is_graph_output(user):
                return True
    return False


def is_mutable_buffer_output(
    tensor: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> bool:
    """
    Check if the given tensor is a mutable buffer output
    Args:
        tensor: EdgeIR Tensor that is being checked for mutable buffer output
    """
    return (
        any(
            user.op == "output"
            or getattr(user.target, "__name__", "") == "getitem"
            and is_graph_output(user)
            for user in tensor.users.keys()
        )
        and tensor.name in edge_program.graph_signature.buffers_to_mutate.keys()
    )


def is_constant(
    tensor: torch.fx.Node, edge_program: torch.export.ExportedProgram
) -> bool:
    """
    Check if the given tensor is a constant

    Args:
        tensor: EdgeIR Tensor that is being checked for graph input
    """
    # constants should not be treated as input placeholder
    # pay attention to the pytorch design, change this if
    # breakage happened:
    # pytorch/torch/_export/passes/lift_constant_tensor_pass.py
    if is_parameter(tensor, edge_program):
        return maybe_get_fake_constant(tensor.meta["val"]) is not None

    return False


def deduce_dtype(
    tensor: Optional[torch.Tensor], quant_infos: Optional[Dict] = None
) -> torch.dtype:
    if quant_infos:
        quant_min = quant_infos[QCOM_QUANT_MIN]
        quant_max = quant_infos[QCOM_QUANT_MAX]
        quant_range = quant_max - quant_min
        unsigned = quant_min >= 0
        if quant_range <= torch.iinfo(torch.int8).max - torch.iinfo(torch.int8).min:
            return torch.uint8 if unsigned else torch.int8

        elif quant_range <= torch.iinfo(torch.int16).max - torch.iinfo(torch.int16).min:
            return torch.uint16 if unsigned else torch.int16

        if quant_infos.get(QCOM_DTYPE) is None:
            raise ValueError(
                f"quant_infos spans a range wider than int16 but has no '{QCOM_DTYPE}' "
                "key to fall back on"
            )
        return quant_infos[QCOM_DTYPE]

    if tensor is None:
        raise ValueError("deduce_dtype requires either quant_infos or tensor")
    return tensor.dtype
