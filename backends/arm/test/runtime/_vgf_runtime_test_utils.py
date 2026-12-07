# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess  # nosec B404 - required to invoke trusted local VGF dump tool
import sys
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from backends.arm.test._custom_vgf_test_utils import (
    EncodeSamplerGridSampleToTosaCustomPass,
    EncodeTestAddToTosaCustomPass,
    EncodeThreesToTosaCustomPass,
    register_test_shader_library_ops,
    register_test_shader_partition_ops,
    register_test_threes_library_ops,
    register_test_threes_partition_ops,
    rewrite_aten_add_to_test_shader,
    rewrite_aten_grid_sample_to_test_shader,
)
from executorch.backends.arm._passes import RewriteMatmulPass
from executorch.backends.arm._passes.arm_pass_manager import (
    clear_registered_pass_insertions,
    register_pass_insertions_after,
)
from executorch.backends.arm.test.runner_utils import (
    arm_executor_runner_exists,
    get_elf_path,
    run_target,
    vkml_emulation_layer_installed,
)
from executorch.backends.arm.vgf import VgfCompileSpec, VgfPartitioner
from executorch.backends.arm.vgf.model_converter import (
    get_model_converter_minimum_version_failure_reason,
    get_model_converter_version_text,
    MIN_MODEL_CONVERTER_VERSION_FOR_VGF_TESTS,
    model_converter_env,
    parse_model_converter_version,
    require_model_converter_executable,
)
from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
from executorch.exir.pass_base import ExportPass
from executorch.exir.program._program import _update_exported_program_graph_module
from torch.export import export


def runtime_available() -> bool:
    return vkml_emulation_layer_installed() and arm_executor_runner_exists(
        "vkml_emulation_layer"
    )


def ensure_vgf_runtime() -> None:
    if not runtime_available():
        pytest.xfail("VGF runtime is not available on this system")


def ensure_glslc() -> None:
    if shutil.which("glslc") is None:
        pytest.skip("glslc not found")


@functools.lru_cache(maxsize=1)
def _model_converter_supports_vgf_tests() -> tuple[bool, str]:
    version_text = get_model_converter_version_text()
    if version_text is None:
        warnings.warn(
            "Could not find model-converter while evaluating the VGF runtime "
            "minimum-version xfail gate; assuming a newer/custom build.",
            stacklevel=2,
        )
        return True, ""

    reason = get_model_converter_minimum_version_failure_reason(
        version_text,
        MIN_MODEL_CONVERTER_VERSION_FOR_VGF_TESTS,
        requirement_name="these VGF runtime tests",
    )
    if reason is not None:
        return False, reason

    if parse_model_converter_version(version_text) is None:
        warnings.warn(
            "Could not map model-converter version output to a comparable "
            f"release while evaluating the VGF runtime minimum-version xfail "
            f"gate; detected {version_text!r}. Assuming a newer/custom build.",
            stacklevel=2,
        )
    return True, ""


def xfail_if_model_converter_below_minimum_version() -> pytest.MarkDecorator:
    supports_vgf_tests, reason = _model_converter_supports_vgf_tests()
    return pytest.mark.xfail(not supports_vgf_tests, reason=reason, strict=False)


def find_single_vgf_json(output_dir: Path) -> Path:
    matches = sorted(output_dir.glob("*.vgf.json"))
    if not matches:
        raise FileNotFoundError(f"No .vgf.json file found in {output_dir}")
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one .vgf.json file in {output_dir}, found {len(matches)}"
        )
    return matches[0]


def find_single_vgf_file(output_dir: Path) -> Path:
    matches = sorted(output_dir.glob("*.vgf"))
    if not matches:
        raise FileNotFoundError(f"No .vgf file found in {output_dir}")
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one .vgf file in {output_dir}, found {len(matches)}"
        )
    return matches[0]


def _require_vgf_dump_executable() -> Path:
    """Return vgf_dump from the resolved model-converter installation.

    vgf_dump must not be selected independently through PATH. It is part of the
    Model Converter/VGF tool installation, so derive its location from the
    already-resolved model-converter executable.

    """
    model_converter = require_model_converter_executable().resolve()

    vgf_dump = model_converter.with_name("vgf_dump")

    try:
        is_executable = vgf_dump.is_file() and os.access(vgf_dump, os.X_OK)
    except OSError:
        is_executable = False

    if not is_executable:
        raise RuntimeError(
            "Unable to locate an executable `vgf_dump` alongside the "
            f"resolved model-converter executable {model_converter}. "
            f"Expected {vgf_dump}. Install matching Model Converter/VGF "
            "tools from the same ML SDK."
        )

    return vgf_dump.resolve()


def load_vgf_json(output_dir: Path) -> dict:
    try:
        vgf_json_path = find_single_vgf_json(output_dir)
    except FileNotFoundError:
        vgf_path = find_single_vgf_file(output_dir)

        vgf_dump = _require_vgf_dump_executable()

        vgf_json_path = vgf_path.with_suffix(vgf_path.suffix + ".json")
        subprocess.run(  # nosec B603 - trusted local tool with fixed arguments
            [
                str(vgf_dump),
                "-i",
                str(vgf_path),
                "-o",
                str(vgf_json_path),
            ],
            check=True,
            env=model_converter_env(),
        )

    return json.loads(vgf_json_path.read_text())


def make_identity_grid(height: int, width: int) -> torch.Tensor:
    x_coords = (2.0 * (torch.arange(width, dtype=torch.float32) + 0.5) / width) - 1.0
    y_coords = (2.0 * (torch.arange(height, dtype=torch.float32) + 0.5) / height) - 1.0
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)


def make_input_tensor(height: int, width: int) -> torch.Tensor:
    xx = torch.arange(width, dtype=torch.float32).view(1, width).repeat(height, 1)
    yy = torch.arange(height, dtype=torch.float32).view(height, 1).repeat(1, width)
    c0 = xx + 10.0 * yy + 1.0
    c1 = 100.0 + xx
    c2 = 200.0 + yy
    c3 = torch.ones_like(xx)
    return torch.stack((c0, c1, c2, c3), dim=0).unsqueeze(0)


def make_sampler_probe_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    xx = torch.arange(8, dtype=torch.float32).view(1, 8).repeat(8, 1)
    yy = torch.arange(8, dtype=torch.float32).view(8, 1).repeat(1, 8)
    ramp = xx + 10.0 * yy + 1.0
    zeros = torch.zeros_like(ramp)
    ones = torch.ones_like(ramp)
    x = torch.stack((ramp, zeros, zeros, ones), dim=0).unsqueeze(0)
    x = x.contiguous(memory_format=torch.channels_last)

    coarse_x_pix = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=torch.float32
    )
    fine_x_pix = torch.linspace(0.26, 0.28, steps=9, dtype=torch.float32)
    y_pix = torch.tensor([3.0, 0.5, 0.0, 0.0], dtype=torch.float32)

    grid = torch.empty((1, y_pix.numel(), coarse_x_pix.numel(), 2), dtype=torch.float32)
    for row_idx, y_val in enumerate(y_pix.tolist()):
        x_positions = fine_x_pix if row_idx == 2 else coarse_x_pix
        grid[0, row_idx, :, 0] = (2.0 * x_positions + 1.0) / x.shape[-1] - 1.0
        grid[0, row_idx, :, 1] = (2.0 * y_val + 1.0) / x.shape[-2] - 1.0
    return x, grid


def execute_edge_manager(
    edge_mgr, example_inputs: tuple, output_dir: Path
) -> torch.Tensor:
    ensure_vgf_runtime()
    exec_prog = edge_mgr.to_executorch()
    outputs = run_target(
        exec_prog,
        example_inputs,
        output_dir,
        "vkml_emulation_layer",
        get_elf_path("vkml_emulation_layer"),
    )
    return outputs[0]


def lower_in_tree_vgf(module: torch.nn.Module, example_inputs: tuple, output_dir: Path):
    ensure_vgf_runtime()
    exported = export(module, example_inputs)
    expected = module(*example_inputs)
    vgf_spec = VgfCompileSpec()
    vgf_spec.dump_intermediate_artifacts_to(str(output_dir))
    partitioner = VgfPartitioner(vgf_spec)
    edge_mgr = to_edge_transform_and_lower(
        exported,
        partitioner=[partitioner],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
    )
    actual = execute_edge_manager(edge_mgr, example_inputs, output_dir)
    return expected, actual, load_vgf_json(output_dir)


def _lower_custom_vgf(
    module: torch.nn.Module,
    example_inputs: tuple,
    output_dir: Path,
    *,
    use_add: bool = False,
    use_sampler: bool = False,
    use_threes: bool = False,
):
    ensure_vgf_runtime()
    ensure_glslc()
    if use_add or use_sampler:
        register_test_shader_library_ops()
    if use_threes:
        register_test_threes_library_ops()
    exported = export(module, example_inputs)
    if use_add:
        rewrite_aten_add_to_test_shader(exported.graph_module)
    if use_sampler:
        rewrite_aten_grid_sample_to_test_shader(exported.graph_module)
    if use_add or use_sampler:
        exported = _update_exported_program_graph_module(
            exported, exported.graph_module
        )
    expected = module(*example_inputs)
    vgf_spec = VgfCompileSpec()
    vgf_spec.dump_intermediate_artifacts_to(str(output_dir))
    partitioner = VgfPartitioner(vgf_spec)
    if use_add or use_sampler:
        register_test_shader_partition_ops(partitioner)
    if use_threes:
        register_test_threes_partition_ops(partitioner)
    clear_registered_pass_insertions()
    passes: list[ExportPass] = []
    if use_add:
        passes.append(EncodeTestAddToTosaCustomPass())
    if use_sampler:
        passes.append(EncodeSamplerGridSampleToTosaCustomPass())
    if use_threes:
        passes.append(EncodeThreesToTosaCustomPass())
    register_pass_insertions_after(RewriteMatmulPass, passes)
    try:
        edge_mgr = to_edge_transform_and_lower(
            exported,
            partitioner=[partitioner],
            compile_config=EdgeCompileConfig(_check_ir_validity=False),
        )
    finally:
        clear_registered_pass_insertions()
    actual = execute_edge_manager(edge_mgr, example_inputs, output_dir)
    return expected, actual, load_vgf_json(output_dir)


def lower_add_vgf(module: torch.nn.Module, example_inputs: tuple, output_dir: Path):
    return _lower_custom_vgf(
        module,
        example_inputs,
        output_dir,
        use_add=True,
    )


def lower_sampler_vgf(module: torch.nn.Module, example_inputs: tuple, output_dir: Path):
    return _lower_custom_vgf(
        module,
        example_inputs,
        output_dir,
        use_sampler=True,
    )


def lower_add_and_sampler_vgf(
    module: torch.nn.Module, example_inputs: tuple, output_dir: Path
):
    return _lower_custom_vgf(
        module,
        example_inputs,
        output_dir,
        use_add=True,
        use_sampler=True,
    )


def lower_sampler_and_threes_vgf(
    module: torch.nn.Module, example_inputs: tuple, output_dir: Path
):
    return _lower_custom_vgf(
        module,
        example_inputs,
        output_dir,
        use_sampler=True,
        use_threes=True,
    )


def lower_threes_vgf(module: torch.nn.Module, example_inputs: tuple, output_dir: Path):
    return _lower_custom_vgf(
        module,
        example_inputs,
        output_dir,
        use_threes=True,
    )


def alias_groups(vgf_json: dict) -> dict[int, list[dict]]:
    groups: dict[int, list[dict]] = {}
    for resource in vgf_json.get("resources", []):
        alias_group_id = resource.get("alias_group_id")
        if alias_group_id is None:
            continue
        groups.setdefault(int(alias_group_id), []).append(resource)
    return groups


def segment_types(vgf_json: dict) -> list[str]:
    return [segment["type"] for segment in vgf_json["model_sequence"]["segments"]]
