# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from executorch.exir import ExportedProgram
from executorch.exir.pass_base import ExportedProgramPassBase, ExportedProgramPassResult
from executorch.exir.program._program import lift_constant_tensor_pass


class LiftConstantTensors(ExportedProgramPassBase):
    """Lift get_attr tensor constants so the program passes verification."""

    def call(self, exported_program: ExportedProgram) -> ExportedProgramPassResult:
        return ExportedProgramPassResult(
            lift_constant_tensor_pass(exported_program), True
        )
