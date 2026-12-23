# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.backends.arm._passes.arm_pass import ArmOpTargetedPass
from executorch.backends.arm._passes.tosa_lowering_utils import rescale_parameters
from executorch.backends.arm.tosa.specification import get_context_spec
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass, PassResult
from torch.fx import GraphModule, Node


class FuseConsecutiveRescalesPass(ArmOpTargetedPass):
    """Remove lossless INT32 -> INT8/INT16 -> INT32 round trips.

    Even unit scales can saturate an arbitrary INT32 accumulator. MINIMUM and
    MAXIMUM select one of their inputs, so narrowing is exact if both inputs
    were widened from the same dtype and zero point at unit scale.

    """

    _passes_required_after: set[type[ExportPass]] = set()
    target_ops = (
        exir_ops.edge.aten.minimum.default,
        exir_ops.edge.aten.maximum.default,
    )

    def call(self, graph_module: GraphModule) -> PassResult:
        # NarrowIntegerElementwisePass needs the output RESCALE on U55.
        if get_context_spec().is_U55_subset:
            return PassResult(graph_module, False)

        graph = graph_module.graph
        modified = False
        # Visit consumers first so a chain retains its input RESCALEs during matching.
        for node in reversed(graph.nodes):
            if node.target not in self.target_ops or len(node.args) != 2:
                continue
            for narrow in list(node.users):
                params = _unit_rescale_params(narrow)
                if params is None:
                    continue
                input_zp, zp, dtype = params
                if dtype not in (torch.int8, torch.int16) or input_zp != 0:
                    continue
                if not all(
                    isinstance(arg, Node) and _widens_from(arg, dtype, zp)
                    for arg in node.args
                ):
                    continue
                for user in narrow.users:
                    if _widens_from(user, dtype, zp):
                        user.replace_all_uses_with(node)
                        modified = True

        if modified:
            graph.eliminate_dead_code()
            graph.lint()
            graph_module.recompile()
        return PassResult(graph_module, modified)


def _unit_rescale_params(node: Node) -> tuple[int, int, torch.dtype] | None:
    if (
        node.target != exir_ops.backend.tosa.RESCALE.default
        or node.kwargs.get("input_unsigned", False)
        or node.kwargs.get("output_unsigned", False)
        or node.kwargs.get("per_channel", False)
        or node.kwargs.get("rounding_mode", "SINGLE_ROUND") != "SINGLE_ROUND"
    ):
        return None
    scales, input_zp, output_zp, dtype = rescale_parameters(node)
    if scales != [1.0]:
        return None
    return input_zp, output_zp, dtype


def _widens_from(node: Node, dtype: torch.dtype, zp: int) -> bool:
    if _unit_rescale_params(node) != (zp, 0, torch.int32):
        return False
    source = node.args[0]
    return (
        isinstance(source, Node)
        and "val" in source.meta
        and source.meta["val"].dtype == dtype
    )
