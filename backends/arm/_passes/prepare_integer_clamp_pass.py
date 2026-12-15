# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch

from executorch.backends.arm._passes.arm_pass_utils import (
    get_first_fake_tensor,
    get_param_tensor,
    is_mutable_buffer,
    is_param_node,
)
from executorch.exir import ExportedProgram
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.pass_base import ExportPass, PassResult
from torch._subclasses.fake_tensor import FakeTensor

CLAMP_OPS = {
    torch.ops.aten.clamp.default,
    torch.ops.aten.clamp.Tensor,
    exir_ops.edge.aten.clamp.default,
    exir_ops.edge.aten.clamp.Tensor,
}


def _constant_tensor(exported_program, node):
    copies = {
        torch.ops.aten.to.dtype,
        torch.ops.aten._to_copy.default,
        exir_ops.edge.aten._to_copy.default,
        torch.ops.dim_order_ops._to_dim_order_copy.default,
        exir_ops.edge.dim_order_ops._to_dim_order_copy.default,
    }
    if node.target in copies:
        value = _constant_tensor(exported_program, node.args[0])
        if value is None:
            return None
        # Evaluate the actual cast: INT64 bounds may wrap when narrowed.
        dtype = (
            node.args[1]
            if node.target == torch.ops.aten.to.dtype
            else node.kwargs.get("dtype", value.dtype)
        )
        return value.to(dtype=dtype)
    if exported_program is not None and is_param_node(exported_program, node):
        if is_mutable_buffer(exported_program, node):
            return None
        value = get_param_tensor(exported_program, node)
        if isinstance(value, torch.Tensor) and not isinstance(value, FakeTensor):
            return value
    return None


def integer_clamp_bounds(
    exported_program: ExportedProgram | None, node: torch.fx.Node
) -> tuple[int | torch.Tensor | None, int | torch.Tensor | None] | None:
    """Resolve actual constant integer bounds, including their dtype casts.

    Dynamic bounds and fake tensor observations cannot prove a range for all
    inputs, so they return None instead of using calibration values.

    """
    if node.target not in CLAMP_OPS:
        return None
    dtype = get_first_fake_tensor(node).dtype
    if dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return None
    limits = torch.iinfo(dtype)
    bounds = []
    for index, name in ((1, "min"), (2, "max")):
        value = node.args[index] if len(node.args) > index else node.kwargs.get(name)
        if isinstance(value, torch.fx.Node):
            value = _constant_tensor(exported_program, value)
            if value is None:
                return None
        if value is not None and not isinstance(value, (int, torch.Tensor)):
            return None
        if isinstance(value, torch.Tensor) and (
            isinstance(value, FakeTensor)
            or value.is_floating_point()
            or value.is_complex()
            or value.numel() == 0
        ):
            return None
        if isinstance(value, torch.Tensor):
            # ATen converts zero-dimensional bounds to the output dtype first.
            value = value.to(dtype).to(torch.int64)
        elif isinstance(value, int) and not limits.min <= value <= limits.max:
            return None
        bounds.append(value)
    return bounds[0], bounds[1]


class PrepareIntegerClampPass(ExportPass):
    """Prove narrow constant bounds and remove full-range integer clamps."""

    def __init__(self, exported_program: ExportedProgram):
        super().__init__()
        self.exported_program = exported_program

    def call(self, graph_module: torch.fx.GraphModule) -> PassResult:
        # Before functionalization, removing an allocation can change mutation
        # aliases, and buffer mutations are not yet recorded in the signature.
        if any(
            isinstance(node.target, (torch._ops.OpOverload, EdgeOpOverload))
            and node.target._schema.is_mutable
            for module in graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for node in module.graph.nodes
        ):
            return PassResult(graph_module, False)
        modified = False
        for node in list(graph_module.graph.nodes):
            bounds = integer_clamp_bounds(self.exported_program, node)
            if bounds is None:
                continue
            source = node.args[0]
            value = get_first_fake_tensor(source)
            if value.dtype != get_first_fake_tensor(node).dtype or tuple(
                value.shape
            ) != tuple(get_first_fake_tensor(node).shape):
                continue
            minimum, maximum = bounds
            if value.dtype == torch.int32 and all(
                v is not None
                and bool(
                    torch.all(
                        (torch.as_tensor(v) >= -32768) & (torch.as_tensor(v) <= 32767)
                    )
                )
                for v in bounds
            ):
                # Capability checks later replace parameter data with fake tensors.
                # Preserve this proof for those checks; backend lowering still
                # rechecks the real bounds before emitting narrow operations.
                node.meta.setdefault("custom", {})["arm_int16_clamp_bounds"] = True
            # Later views can depend on both strides and storage offsets.
            output = get_first_fake_tensor(node)
            if (
                value.stride() != output.stride()
                or value.storage_offset() != output.storage_offset()
            ):
                continue
            limits = torch.iinfo(value.dtype)
            # This must hold for every input code, not just calibration samples.
            if (
                minimum is None
                or bool(torch.all(torch.as_tensor(minimum) <= limits.min))
            ) and (
                maximum is None
                or bool(torch.all(torch.as_tensor(maximum) >= limits.max))
            ):
                if any(
                    not isinstance(user.target, (torch._ops.OpOverload, EdgeOpOverload))
                    or any(result.alias_info for result in user.target._schema.returns)
                    for user in node.users
                ):
                    # Keep the allocation for returned values and possible views.
                    node.target = (
                        exir_ops.edge.aten.clone.default
                        if isinstance(node.target, EdgeOpOverload)
                        else torch.ops.aten.clone.default
                    )
                    node.args = (source,)
                    node.kwargs = {}
                else:
                    node.replace_all_uses_with(source)
                    graph_module.graph.erase_node(node)
                modified = True
        if modified:
            graph_module.graph.eliminate_dead_code()
            graph_module.recompile()
        return PassResult(graph_module, modified)
