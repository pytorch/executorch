# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
import torch
from executorch.backends.espressif.lowering import get_esp_fused_quant_recipe
from executorch.backends.espressif.passes import EspPassManager
from executorch.backends.espressif.target import EspKernelMode, EspTarget
from executorch.backends.test.harness import Tester
from executorch.backends.test.harness.stages import (
    Export,
    RunPasses,
    StageType,
    ToEdge,
    ToEdgeTransformAndLower,
    ToExecutorch,
)
from executorch.backends.transforms.fused_quant.graph_utils import (
    get_qparams_from_node,
    get_scale,
)
from executorch.devtools.bundled_program.config import MethodTestCase, MethodTestSuite
from executorch.devtools.bundled_program.core import BundledProgram
from executorch.devtools.bundled_program.serialize import (
    serialize_from_bundled_program_to_flatbuffer,
)
from executorch.exir import (
    EdgeCompileConfig,
    EdgeProgramManager,
    ExecutorchBackendConfig,
    to_edge_transform_and_lower,
)
from executorch.exir.dialects.edge._ops import EdgeOpOverload
from executorch.export import export, StageType as ExportStageType
from torch.utils._pytree import tree_flatten


class EspRunPasses(RunPasses):
    def __init__(
        self,
        *,
        target: EspTarget = EspTarget.ESP32S3,
        kernel_mode: EspKernelMode = EspKernelMode.OPTIMIZED,
    ):
        super().__init__(EspPassManager)
        self.pass_manager = EspPassManager(target=target, kernel_mode=kernel_mode)

    def run(self, artifact: EdgeProgramManager, inputs=None) -> None:
        self.edge_or_aten_program = artifact.transform(self.pass_manager)


class EspToEdgeTransformAndLower(ToEdgeTransformAndLower):
    def __init__(
        self,
        *,
        edge_compile_config: EdgeCompileConfig | None = None,
        target: EspTarget = EspTarget.ESP32S3,
        kernel_mode: EspKernelMode = EspKernelMode.OPTIMIZED,
    ):
        super().__init__(edge_compile_config=edge_compile_config or EdgeCompileConfig())
        self.pass_manager = EspPassManager(target=target, kernel_mode=kernel_mode)

    def run(self, artifact, inputs=None, generate_etrecord: bool = False) -> None:
        self.edge_dialect_program = to_edge_transform_and_lower(
            artifact,
            compile_config=self.edge_compile_conf,
            transform_passes=self.pass_manager,
            generate_etrecord=generate_etrecord,
        )


class EspExportFusedQuant(Export):
    def __init__(self, quantizer, calibration_samples):
        super().__init__()
        self.quantizer = quantizer
        self.calibration_samples = calibration_samples
        self.edge_compile_config = None

    def run(self, artifact, inputs=None):
        recipe = get_esp_fused_quant_recipe(
            calibration_inputs_fn=lambda: self.calibration_samples or [inputs],
            quantizer=self.quantizer,
        )
        self.edge_compile_config = recipe.lowering_recipe.edge_compile_config
        recipe.pipeline_stages = [
            ExportStageType.QUANTIZE,
            ExportStageType.TORCH_EXPORT,
        ]
        session = export(artifact, example_inputs=[inputs], export_recipe=recipe)
        self.exported_program = session.get_exported_program()


class EspTester(Tester):
    def __init__(
        self,
        module,
        example_inputs,
        calibration_samples=None,
        *,
        target: EspTarget | None = None,
        kernel_mode: EspKernelMode = EspKernelMode.OPTIMIZED,
        executorch_backend_config: ExecutorchBackendConfig | None = None,
    ):
        target = EspTarget(
            target
            if target is not None
            else os.environ.get("ESPRESSIF_TARGET", "esp32s3")
        )
        stages = self.default_stage_classes()
        stages[StageType.RUN_PASSES] = partial(
            EspRunPasses, target=target, kernel_mode=kernel_mode
        )
        stages[StageType.TO_EDGE_TRANSFORM_AND_LOWER] = partial(
            EspToEdgeTransformAndLower, target=target, kernel_mode=kernel_mode
        )
        if executorch_backend_config is not None:
            stages[StageType.TO_EXECUTORCH] = partial(
                ToExecutorch, config=executorch_backend_config
            )
        super().__init__(module, example_inputs, stages)
        self.calibration_samples = calibration_samples
        self.target = target
        self.kernel_mode = EspKernelMode(kernel_mode)

    def export_fused_quant(self, quantizer=None):
        stage = EspExportFusedQuant(quantizer, self.calibration_samples)
        self._run_stage(stage, self.example_inputs)
        self.stage_classes[StageType.TO_EDGE] = partial(
            ToEdge, edge_compile_config=stage.edge_compile_config
        )
        self.stage_classes[StageType.TO_EDGE_TRANSFORM_AND_LOWER] = partial(
            EspToEdgeTransformAndLower,
            edge_compile_config=stage.edge_compile_config,
            target=self.target,
            kernel_mode=self.kernel_mode,
        )
        return self

    def test_dialect(
        self,
        ops_before_transforms,
        ops_after_transforms,
        *,
        qtol=0,
        atol=1e-3,
        rtol=1e-3,
        inputs: Sequence[tuple] | None = None,
    ):
        self.export_fused_quant().to_edge().check_node_count(ops_before_transforms)
        reference = copy.deepcopy(self.get_artifact().exported_program())
        if qtol:
            scales = [
                get_scale(reference, params)
                for node in reference.graph.nodes
                if isinstance(node.target, EdgeOpOverload)
                and node.target.namespace == "fused_quant"
                if (params := get_qparams_from_node(node, "out")) is not None
            ]
            atol += qtol * max(scales, default=0)
        self.run_passes().check_node_count(ops_after_transforms)
        reference_module = reference.module()
        lowered_module = copy.deepcopy(self.get_artifact().exported_program()).module()
        inputs = [self.example_inputs] if inputs is None else inputs
        assert inputs, "At least one inference input is required"
        for sample in inputs:
            expected = reference_module(*sample)
            actual = lowered_module(*sample)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        return self

    def test_implementation(
        self,
        repo: Path,
        *,
        atol=0,
        rtol=0,
        num_inferences: int | None = None,
        select_ops=True,
        partition_table: str | None = None,
        inputs: Sequence[tuple] | None = None,
    ):
        """Run ordered inputs, or repeat the example inputs num_inferences times."""
        if inputs is not None and num_inferences is not None:
            raise ValueError("Specify either inputs or num_inferences, not both")
        build_path = os.environ.get("ESPRESSIF_BUILD_DIR")
        if not build_path:
            pytest.skip("Set ESPRESSIF_BUILD_DIR to the ESP32 build directory")

        build_dir = Path(build_path).resolve()
        worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
        partition_config = f"-{Path(partition_table).stem}" if partition_table else ""
        firmware_dir = (
            build_dir
            / f"operator-library-{worker}{partition_config}-{self.target.value}-{self.kernel_mode.value}"
        )

        if self.cur is None:
            self.export_fused_quant().to_edge().run_passes()
        assert self.cur == StageType.RUN_PASSES
        reference = copy.deepcopy(self.get_artifact().exported_program()).module()
        sequence = inputs is not None
        inputs = [self.example_inputs] if inputs is None else inputs
        assert inputs, "At least one inference input is required"
        if sequence:
            num_inferences = len(inputs)
        elif num_inferences is None:
            num_inferences = 1
        cases = []
        for sample in inputs:
            expected, _ = tree_flatten(reference(*sample))
            cases.append(
                MethodTestCase(sample, [output.detach().clone() for output in expected])
            )
        self.to_executorch().serialize()
        bundle = BundledProgram(
            self.get_artifact(StageType.TO_EXECUTORCH),
            [MethodTestSuite("forward", cases)],
        )

        run_bundled_program_on_emulator(
            bundle,
            repo=repo,
            build_dir=build_dir,
            firmware_dir=firmware_dir,
            target=self.target,
            kernel_mode=self.kernel_mode,
            atol=atol,
            rtol=rtol,
            num_inferences=num_inferences,
            sequence=sequence,
            select_ops=select_ops,
            partition_table=partition_table,
        )
        return self


def run_bundled_program_on_emulator(
    bundle: BundledProgram,
    *,
    repo: Path,
    build_dir: Path,
    firmware_dir: Path,
    target: EspTarget,
    kernel_mode: EspKernelMode,
    atol=0,
    rtol=0,
    num_inferences=1,
    sequence=False,
    select_ops=True,
    partition_table: str | None = None,
    emulator_timeout=60,
    extra_defaults="",
    extra_cmake_args=(),
) -> str:
    """Build and run the bundled forward cases against build_dir/runtime."""
    firmware_dir.mkdir(parents=True, exist_ok=True)
    (firmware_dir / "emulator.log").unlink(missing_ok=True)
    defaults = firmware_dir / "kernel.defaults"
    config = (
        f"CONFIG_NN_OPTIMIZED={'y' if kernel_mode == EspKernelMode.OPTIMIZED else 'n'}\n"
        f"CONFIG_NN_ANSI_C={'y' if kernel_mode == EspKernelMode.ANSI else 'n'}\n"
    )
    if partition_table is not None:
        config += f'CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="{partition_table}"\n'
    defaults.write_text(config + extra_defaults)
    model_path = firmware_dir / "test.bpte"
    model_path.write_bytes(serialize_from_bundled_program_to_flatbuffer(bundle))
    program_path = firmware_dir / "test.pte"
    program_path.write_bytes(bundle.serialize_to_schema().program)
    commands = [
        (
            "build.log",
            600,
            [
                "idf.py",
                f"--project-dir={repo / 'examples/espressif/project'}",
                f"--build-dir={firmware_dir}",
                f"-DIDF_TARGET={target.value}",
                f"-DSDKCONFIG={firmware_dir / 'sdkconfig'}",
                f"-DSDKCONFIG_DEFAULTS=sdkconfig.defaults;{defaults}",
                "-DET_ESPRESSIF_OPS=ON",
                "-DET_ESPNN_BACKEND=OFF",
                f"-DET_BUILD_DIR_PATH={build_dir / 'runtime'}",
                f"-DEXECUTORCH_SELECT_OPS_MODEL={program_path if select_ops else ''}",
                f"-DET_PTE_FILE_PATH={model_path}",
                "-DET_BUNDLE_IO=ON",
                f"-DET_BUNDLE_SEQUENCE={'ON' if sequence else 'OFF'}",
                f"-DET_NUM_INFERENCES={num_inferences}",
                f"-DET_ATOL={atol}",
                f"-DET_RTOL={rtol}",
                *extra_cmake_args,
                "build",
                "merge-bin",
            ],
        ),
        (
            "emulator.log",
            emulator_timeout + 30,
            [
                "esp-emu",
                f"--chip={target.value}",
                f"--firmware={firmware_dir / 'merged-binary.bin'}",
                f"--elf={firmware_dir / 'executorch_esp_runner.elf'}",
                "--net=user",
                "--psram-size=8M",
                f"--timeout={emulator_timeout}s",
                "--exit-on=Program complete.",
            ],
        ),
        (
            "check.log",
            60,
            [
                sys.executable,
                str(repo / "examples/espressif/test_emulator.py"),
                str(firmware_dir / "emulator.log"),
                f"--num-test-cases={len(bundle.method_test_suites[0].test_cases)}",
            ],
        ),
    ]
    for log_name, timeout, command in commands:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        (firmware_dir / log_name).write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    return (firmware_dir / "emulator.log").read_text(errors="replace")


@dataclass
class EspTestCase:
    model: torch.nn.Module
    example_inputs: tuple[torch.Tensor, ...]
    calibration_samples: list[tuple[torch.Tensor, ...]] | None = None


def ramp_tensor(start: float, end: float, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.linspace(start, end, math.prod(shape)).reshape(shape)
