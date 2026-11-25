# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from executorch.exir.passes.constant_prop_pass import constant_prop_pass
from torch.export import ExportedProgram


class ConstantPropagationPass(ExportedProgramPassBase):
    """Fold constants before XNNPACK partitioning with a per-node size limit."""

    def __init__(self, max_folded_bytes: int) -> None:
        super().__init__()
        self.max_folded_bytes = max_folded_bytes

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        graph_before = str(exported_program.graph)
        skip_dim_order = (
            exported_program.dialect != "EDGE"
            or not exported_program.verifier().use_dim_order
        )
        exported_program = constant_prop_pass(
            exported_program,
            _skip_dim_order=skip_dim_order,
            max_folded_bytes=self.max_folded_bytes,
        )
        return ExportedProgramPassResult(
            exported_program, graph_before != str(exported_program.graph)
        )
