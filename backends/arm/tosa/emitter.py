# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Emit native TOSA dialect operations without an intermediate schema.

The native schema orders operands and attributes. dtype, output_dtype,
payload_dtype and mx_format describe inferred result/storage types, present in
value metadata; unlike acc_type they are not operation attributes. Constant
operand roles are declared with the dialect operations and materialized only
here.

"""

import operator
from typing import cast

import torch
from executorch.backends.arm.tosa.dtypes import TOSA_CONTROL_FLOW_REGION_NAME_META

from executorch.backends.arm.tosa.op_metadata import (
    ConstantDtype,
    get_constant_operands,
    validate_tosa_node_types,
    validate_tosa_registration,
)
from executorch.backends.arm.tosa.specification import TosaSpecification
from executorch.backends.arm.tosa.writer import (
    output_infos,
    tensor_info,
    TensorInfo,
    TosaWriter,
)
from torch._ops import OpOverload


def bind_arguments(node: torch.fx.Node) -> dict[str, object]:
    schema = cast(OpOverload, node.target)._schema
    values: dict[str, object] = {}
    for position, argument in enumerate(schema.arguments):
        if position < len(node.args):
            if argument.kwarg_only or argument.name in node.kwargs:
                raise ValueError(f"Invalid arguments to {node.name}: {argument.name}")
            value = node.args[position]
        elif argument.name in node.kwargs:
            value = node.kwargs[argument.name]
        elif argument.has_default_value():
            value = argument.default_value
        else:
            raise ValueError(f"Missing {argument.name} in {node.name}")
        values[argument.name] = value
    if len(node.args) > len(schema.arguments) or set(node.kwargs) - values.keys():
        raise ValueError(f"Unexpected arguments in {node.name}")
    return values


def operand_names(value: object) -> list[str]:
    if isinstance(value, torch.fx.Node):
        if isinstance(value.meta.get("val"), tuple):
            return [info.name for info in output_infos(value)]
        return [tensor_info(value).name]
    if isinstance(value, (list, tuple)):
        return [name for item in value for name in operand_names(item)]
    raise ValueError(f"Expected an explicit dialect operand, got {value!r}")


def _emit_constant_operand(
    node: torch.fx.Node,
    name: str,
    value: object,
    role: ConstantDtype,
    values: dict[str, object],
    writer: TosaWriter,
) -> str:
    if isinstance(role, str):
        source = values[role]
        if isinstance(source, torch.fx.Node):
            dtype = tensor_info(source).scalar_dtype
        elif isinstance(source, torch.dtype):
            dtype = source
        else:
            raise ValueError(f"Missing dtype for constant operand {name}")
    else:
        dtype = role(values) if callable(role) else role
    data = list(value) if isinstance(value, (tuple, list)) else [value]
    info = TensorInfo(f"{tensor_info(node).name}_{name}", (len(data),), dtype)
    return writer.constant(info, data)


def _emit_dialect_node(
    node: torch.fx.Node, writer: TosaWriter, spec: TosaSpecification
) -> None:
    validate_tosa_registration(node, spec)
    values = bind_arguments(node)
    opcode = cast(OpOverload, node.target)._schema.name.split("::")[-1]
    if opcode in ("CONST", "CONST_SHAPE"):
        writer.tensor(
            tensor_info(node), values["values" if opcode == "CONST" else "shape"]
        )
        return
    inputs = []
    attributes = {}
    constants = get_constant_operands(cast(OpOverload, node.target))
    for name, value in values.items():
        if name in ("dtype", "output_dtype", "payload_dtype", "mx_format"):
            continue
        if name in constants:
            inputs.append(
                _emit_constant_operand(
                    node, name, value, constants[name], values, writer
                )
            )
        elif isinstance(value, torch.fx.Node) or (
            isinstance(value, (list, tuple))
            and value
            and isinstance(value[0], torch.fx.Node)
        ):
            inputs.extend(operand_names(value))
        else:
            attributes[name] = value
    outputs = output_infos(node)
    for info in outputs:
        writer.tensor(info)
    writer.operation(
        opcode, inputs, [info.name for info in outputs], attributes, node=node
    )


def emit_node(node: torch.fx.Node, writer: TosaWriter, spec: TosaSpecification) -> None:
    """Emit a node from a graph already validated under the same TOSA spec."""
    if node.target == operator.getitem:
        tensor_info(node)
        return
    attributes: dict[str, object]
    if node.target == torch.ops.higher_order.cond:
        predicate, then_branch, else_branch, operands = node.args
        if not isinstance(then_branch, torch.fx.Node) or not isinstance(
            else_branch, torch.fx.Node
        ):
            raise ValueError("COND_IF requires explicit region references")
        opcode = "COND_IF"
        inputs = operand_names(predicate) + operand_names(operands)
        attributes = {
            "then_branch": then_branch.meta[TOSA_CONTROL_FLOW_REGION_NAME_META],
            "else_branch": else_branch.meta[TOSA_CONTROL_FLOW_REGION_NAME_META],
        }
    elif node.target == torch.ops.higher_order.while_loop:
        condition, body, operands, additional = node.args
        if not isinstance(condition, torch.fx.Node) or not isinstance(
            body, torch.fx.Node
        ):
            raise ValueError("WHILE_LOOP requires explicit region references")
        if additional:
            raise ValueError(
                "WHILE_LOOP additional_inputs must be legalized before emission"
            )
        opcode = "WHILE_LOOP"
        inputs = operand_names(operands)
        attributes = {
            "cond_branch": condition.meta[TOSA_CONTROL_FLOW_REGION_NAME_META],
            "body_branch": body.meta[TOSA_CONTROL_FLOW_REGION_NAME_META],
        }
    else:
        _emit_dialect_node(node, writer, spec)
        return
    if not spec.support_extension("cf"):
        raise ValueError(f"{opcode} requires the TOSA cf extension")
    validate_tosa_node_types(node, spec)
    outputs = output_infos(node)
    for info in outputs:
        writer.tensor(info)
    writer.operation(
        opcode, inputs, [info.name for info in outputs], attributes, node=node
    )
