# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import tempfile
from typing import Optional

import executorch.backends.test.harness.stages as BaseStages

import torch.fx

from executorch.backends.arm.common.arm_compile_spec import ArmCompileSpec

from executorch.backends.arm.test.runner_utils import (
    get_elf_path,
    get_target_board,
    run_target,
)

from executorch.backends.test import zephyr_bundleio
from executorch.exir import ExecutorchProgramManager
from torch.utils._pytree import tree_flatten


logger = logging.getLogger(__name__)


def _check_cpu_operators(program):
    """Preserve the minimal Ethos-U runner's restriction on CPU fallback."""
    allowed = {
        ("quantized_decomposed::quantize_per_tensor", "out"),
        ("quantized_decomposed::dequantize_per_tensor", "out"),
        ("aten::sym_size", "int"),
        ("aten::_local_scalar_dense", ""),
        ("aten::sym_numel", ""),
    }
    cpu_ops = [
        f"{op.name}.{op.overload}".rstrip(".")
        for plan in program.executorch_program.execution_plan
        for op in plan.operators
        if not op.name.startswith("executorch_prim::")
        and (op.name, op.overload) not in allowed
    ]
    if cpu_ops:
        raise ValueError(f"use_portable_ops=False rejects CPU operators: {cpu_ops}")


class Serialize(BaseStages.Serialize):
    def __init__(
        self,
        compile_spec: ArmCompileSpec,
        module: Optional[torch.nn.Module],
        use_portable_ops: bool = False,
        timeout: int = 120,
        build_dir_suffix: str = "",
        *,
        zephyr_target: str | None = None,
    ):
        """
        Args:
            compile_spec: CompileSpecs to be used for serialization.
            module: Original Module to be used for serialization. Optional - can be used for reference output generation.
            portable_ops: If True tests with compiled in portable ops, default is to test without this to get error if not fully delegated
            timeout: Timeout for fvp. Default is 120 seconds.
            build_dir_suffix: Suffix appended to the executor-runner build dir
                name when resolving the ELF, letting callers select a runner
                built for a specific target (e.g. a Cortex-M variant).
            zephyr_target: BundleIO sample target for this test.
        """
        super().__init__()
        self.module = module
        self.timeout = timeout
        self.executorch_program_manager: ExecutorchProgramManager | None
        self.compile_spec = compile_spec
        self.use_portable_ops = use_portable_ops
        self.build_dir_suffix = build_dir_suffix
        self.zephyr_target = zephyr_target

    def run(self, artifact: ExecutorchProgramManager, inputs=None) -> None:
        super().run(artifact, inputs)
        # Keep the entire ExecutorchProgramManager for execution.
        self.executorch_program_manager = artifact

    def run_artifact(self, inputs):
        if self.executorch_program_manager is None:
            raise RuntimeError(
                "Tried running artifact from Serialize stage without running the stage."
            )
        inputs_flattened, _ = tree_flatten(inputs)
        # Backend integrations supply the target when opting in to BundleIO.
        if zephyr_bundleio.runner is not None and self.zephyr_target is not None:
            if self.zephyr_target.startswith("ethos-u") and not self.use_portable_ops:
                _check_cpu_operators(self.executorch_program_manager)
            return zephyr_bundleio.runner.run(
                self.executorch_program_manager,
                inputs_flattened,
                self.zephyr_target,
                self.timeout,
            )
        intermediate_path = self.compile_spec._get_intermediate_path()
        target_board = get_target_board(self.compile_spec)
        elf_path = get_elf_path(
            target_board, self.use_portable_ops, build_dir_suffix=self.build_dir_suffix
        )

        if not os.path.exists(elf_path):
            raise FileNotFoundError(
                f"Did not find build arm_executor_runner in path {elf_path}, run setup_testing.sh?"
            )

        tempdir_context = None
        if intermediate_path is None:
            tempdir_context = tempfile.TemporaryDirectory()
            intermediate_path = tempdir_context.name

        result = run_target(
            self.executorch_program_manager,
            inputs_flattened,
            intermediate_path,
            target_board,
            elf_path,
            self.timeout,
        )

        if tempdir_context:
            tempdir_context.cleanup()

        return result
