# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import executorch.exir.dialects.fused_quant.ops  # noqa: F401
from executorch.backends.transforms.fused_quant.graph_utils import get_qparams_flat
from executorch.backends.transforms.permute_pass_utils import get_arg
from executorch.backends.transforms.utils import get_constant
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from executorch.exir.passes.constant_prop_pass import constant_prop_pass
from torch import fx
from torch.export import ExportedProgram


class ReplaceSharedSlopePreluWithLeakyRelu(ExportedProgramPassBase):
    """Rewrite ``fused_quant.prelu`` as ``fused_quant.leaky_relu`` if its channels
    share one constant slope.

    A leaky_relu has no channel dim, so it fits any layout, and more backends have a
    kernel for it.
    """

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        graph = exported_program.graph
        modified = False
        for prelu in graph.find_nodes(
            op="call_function", target=exir_ops.edge.fused_quant.prelu.default
        ):
            slope = get_constant(exported_program, get_arg(prelu, "weight", fx.Node))
            if slope is None or slope.numel() != 1:
                continue
            with graph.inserting_before(prelu):
                leaky_relu = graph.call_function(
                    exir_ops.edge.fused_quant.leaky_relu.default,
                    args=(
                        get_arg(prelu, "inp", fx.Node),
                        *get_qparams_flat(prelu, "inp"),
                        *get_qparams_flat(prelu, "out"),
                        slope.item(),
                    ),
                )
            leaky_relu.meta = prelu.meta.copy()
            prelu.replace_all_uses_with(leaky_relu)
            graph.erase_node(prelu)
            modified = True

        if modified:
            exported_program = constant_prop_pass(exported_program)
        return ExportedProgramPassResult(exported_program, modified)
