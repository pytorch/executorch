# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from functools import cache

import torch
from executorch.backends.arm._passes.arm_pass_utils import get_constant_tensor
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.export import ExportedProgram
from torch.fx import Node


def _constant_int32_bounds(
    node: Node, exported_program: ExportedProgram | None
) -> tuple[int, int] | None:
    if node.target == exir_ops.edge.aten.full.default:
        fill: object = get_arg(node, "fill_value")
        limits = torch.iinfo(torch.int32)
        if isinstance(fill, (int, float)) and limits.min <= fill <= limits.max:
            integer = int(fill)
            if fill == integer:
                return integer, integer
        return None

    if node.op != "placeholder":
        return None
    with unset_fake_temporarily():
        value = get_constant_tensor(node, exported_program)
        if value is None or value.dtype != torch.int32:
            return None
        lower, upper = torch.aminmax(value)
        return int(lower.item()), int(upper.item())


def _int32_binary_bounds(
    node: Node, lhs: tuple[int, int], rhs: tuple[int, int]
) -> tuple[int, int]:
    aten = exir_ops.edge.aten
    limits = torch.iinfo(torch.int32)
    if node.target == aten.maximum.default:
        return max(lhs[0], rhs[0]), max(lhs[1], rhs[1])
    if node.target == aten.minimum.default:
        return min(lhs[0], rhs[0]), min(lhs[1], rhs[1])
    if node.target == aten.add.Tensor and node.kwargs.get("alpha", 1) == 1:
        lower, upper = lhs[0] + rhs[0], lhs[1] + rhs[1]
        if limits.min <= lower and upper <= limits.max:
            return lower, upper
    return limits.min, limits.max


def get_int32_bounds(
    node: Node | int, exported_program: ExportedProgram | None = None
) -> tuple[int, int]:
    """Infer INT32 bounds and use the full range on possible overflow."""
    limits = torch.iinfo(torch.int32)
    unknown = (limits.min, limits.max)
    aten = exir_ops.edge.aten

    def bounds(arg: object) -> tuple[int, int]:
        # FX arguments can be unhashable, and @cache hashes them before the call.
        return bounds_for_node(arg) if isinstance(arg, Node) else unknown

    @cache
    def bounds_for_node(node: Node) -> tuple[int, int]:
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.dtype != torch.int32:
            return unknown
        constant = _constant_int32_bounds(node, exported_program)
        if constant is not None:
            return constant

        match node.target:
            case (
                exir_ops.edge.dim_order_ops._to_dim_order_copy.default
                | aten.view_copy.default
                | aten.amax.default
                | aten.amin.default
            ):
                return bounds(node.args[0])
            case aten.abs.default:
                lower, upper = bounds(node.args[0])
                # abs(INT32_MIN) can overflow and preserve a negative sign.
                if lower > limits.min:
                    return max(0, lower, -upper), max(abs(lower), abs(upper))
            case aten.maximum.default | aten.minimum.default | aten.add.Tensor:
                lhs = bounds(node.args[0])
                rhs = bounds(node.args[1])
                return _int32_binary_bounds(node, lhs, rhs)
        return unknown

    if isinstance(node, int) and limits.min <= node <= limits.max:
        return node, node
    try:
        return bounds(node)
    except RecursionError:
        # Long producer chains can exceed Python's recursion limit.
        return unknown
