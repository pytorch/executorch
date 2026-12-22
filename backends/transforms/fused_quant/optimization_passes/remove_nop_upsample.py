# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import cast, Optional

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
from executorch.backends.transforms.fused_quant.decompose_fused_quant import (
    _dequantize,
    _quantize,
)
from executorch.backends.transforms.fused_quant.graph_utils import get_qparams_from_node
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from torch import fx
from torch.export import ExportedProgram

_FUSED_QUANT_UPSAMPLE_TARGETS: set[EdgeOpOverload] = {
    exir_ops.edge.fused_quant.upsample_nearest2d.default,
    exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
}

_UPSAMPLE_TARGETS: tuple[EdgeOpOverload, ...] = (
    exir_ops.edge.aten.upsample_nearest2d.vec,
    exir_ops.edge.aten.upsample_nearest2d.default,
    exir_ops.edge.aten.upsample_bilinear2d.vec,
    exir_ops.edge.aten.upsample_bilinear2d.default,
    exir_ops.edge.fused_quant.upsample_nearest2d.default,
    exir_ops.edge.fused_quant.upsample_nearest2d_channels_last.default,
)


def _has_unit_or_no_scales(node: fx.Node) -> bool:
    """True unless explicit non-unit scales were supplied (which can shift source
    indices even when the rounded output shape equals the input shape)."""
    arg_names = {
        arg.name for arg in cast(EdgeOpOverload, node.target)._schema.arguments
    }
    if "scale_factors" in arg_names:
        scale_factors = get_arg(node, "scale_factors", Optional[list[float]])
        if scale_factors is not None and any(float(s) != 1.0 for s in scale_factors):
            return False
    for name in ("scales_h", "scales_w"):
        if name in arg_names:
            scale = get_arg(node, name, Optional[float])
            if scale is not None and float(scale) != 1.0:
                return False
    return True


class RemoveNopUpsampleOpPass(ExportedProgramPassBase):
    """Remove 1x1 no-op ATen and ``fused_quant`` upsample ops whose output shape
    matches their input shape (with no non-unit explicit scale factors).

    For ``fused_quant.upsample_nearest2d[_channels_last]``, any present input
    dequantize and/or output quantize is pulled out around the removed upsample
    so later passes can cancel or absorb them.
    """

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        graph = exported_program.graph
        modified = False

        for target in _UPSAMPLE_TARGETS:
            for node in graph.find_nodes(op="call_function", target=target):
                inp = node.args[0]
                if (
                    not isinstance(inp, fx.Node)
                    or inp.meta["val"].shape != node.meta["val"].shape
                    or not _has_unit_or_no_scales(node)
                ):
                    continue
                if target in _FUSED_QUANT_UPSAMPLE_TARGETS:
                    inp_qp = get_qparams_from_node(node, "inp")
                    out_qp = get_qparams_from_node(node, "out")
                    replacement = inp
                    with graph.inserting_before(node):
                        if inp_qp is not None:
                            replacement = _dequantize(
                                exported_program, graph, replacement, inp_qp
                            )
                            assert replacement is not None
                        if out_qp is not None:
                            replacement = _quantize(
                                exported_program, graph, replacement, out_qp, node
                            )
                else:
                    replacement = inp
                node.replace_all_uses_with(replacement)
                graph.erase_node(node)
                modified = True

        if modified:
            graph.eliminate_dead_code()
            graph.lint()
            exported_program.graph_module.recompile()
        return ExportedProgramPassResult(exported_program, modified)
