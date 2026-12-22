# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from executorch.backends.arm.test import runner_utils


class _FakeExecutorchProgramManager:
    def __init__(self, buffer: bytes) -> None:
        self.buffer = buffer

    def exported_program(self):
        return object()


@pytest.mark.parametrize("layout", ["deploy", "binaries"])
def test_vkml_emulation_layer_installed(
    monkeypatch, tmp_path: Path, layout: str
) -> None:
    """Require an existing library directory for either wheel layout."""
    lib = tmp_path / "emulation_layer" / layout / "lib"
    monkeypatch.setenv("LD_LIBRARY_PATH", str(lib))
    monkeypatch.delenv("DYLD_LIBRARY_PATH", raising=False)
    monkeypatch.setenv(
        "VK_INSTANCE_LAYERS", "VK_LAYER_ML_Graph_Emulation:VK_LAYER_ML_Tensor_Emulation"
    )
    assert not runner_utils.vkml_emulation_layer_installed()
    lib.mkdir(parents=True)
    assert runner_utils.vkml_emulation_layer_installed()


@pytest.mark.parametrize("layout", ["deploy", "binaries"])
def test_setup_path_emulation_layer(tmp_path: Path, layout: str) -> None:
    """Prefer binaries when both wheel layouts exist."""
    package = tmp_path / "emulation_layer"
    (package / "deploy").mkdir(parents=True)
    (package / "__init__.py").touch()
    root = package / layout
    (root / "lib").mkdir(parents=True)
    manifests = root / "share/vulkan/explicit_layer.d"
    manifests.mkdir(parents=True)
    script = Path(__file__).parents[2] / "scripts/mlsdk_utils.sh"
    runner_utils._run_cmd(
        [
            "/bin/bash",
            "-c",
            'source "$1"; setup_path_script="$2"; setup_path_emulation_layer',
            "bash",
            str(script),
            str(tmp_path / "setup_path"),
        ],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    for suffix in ("sh", "fish"):
        setup = (tmp_path / f"setup_path.{suffix}").read_text()
        assert str(root / "lib") in setup
        assert str(manifests) in setup


def test_find_infer_shapes_binary_uses_path(monkeypatch) -> None:
    monkeypatch.setattr(
        runner_utils.shutil, "which", lambda name, path=None: "/tools/infer_shapes"
    )

    assert runner_utils._find_infer_shapes_binary() == "/tools/infer_shapes"


@pytest.mark.parametrize("relative_bin", ["bin", "tosa_tools/bin"])
def test_find_infer_shapes_binary_uses_site_packages(
    monkeypatch, tmp_path: Path, relative_bin: str
) -> None:
    binary = tmp_path / relative_bin / "infer_shapes"
    binary.parent.mkdir(parents=True)
    binary.write_text("")
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(runner_utils.sysconfig, "get_path", lambda name: str(tmp_path))

    assert runner_utils._find_infer_shapes_binary() == str(binary)


@pytest.mark.parametrize("relative_bin", ["bin", "tosa_tools/bin"])
def test_find_infer_shapes_binary_uses_windows_executable(
    monkeypatch, tmp_path: Path, relative_bin: str
) -> None:
    binary = tmp_path / relative_bin / "infer_shapes.exe"
    binary.parent.mkdir(parents=True)
    binary.write_text("")
    monkeypatch.setattr(
        runner_utils.shutil,
        "which",
        lambda name, path=None: str(binary) if path == str(binary.parent) else None,
    )
    monkeypatch.setattr(runner_utils.sysconfig, "get_path", lambda name: str(tmp_path))

    assert runner_utils._find_infer_shapes_binary() == str(binary)


def test_find_infer_shapes_binary_reports_missing_tool(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(runner_utils.shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(runner_utils.sysconfig, "get_path", lambda name: str(tmp_path))

    with pytest.raises(FileNotFoundError, match="Install tosa-tools"):
        runner_utils._find_infer_shapes_binary()


def test_run_corstone_uses_short_input_aliases_in_semihosting_cmd(
    monkeypatch, tmp_path: Path
) -> None:
    long_input_paths = [
        str(tmp_path / ("very_long_input_name_" * 6 + "0.bin")),
        str(tmp_path / ("very_long_input_name_" * 6 + "1.bin")),
    ]

    monkeypatch.setattr(
        runner_utils,
        "save_inputs_to_file",
        lambda exported_program, inputs, intermediate_path: long_input_paths,
    )

    copied_files: list[tuple[str, str]] = []

    def _fake_copyfile(src: str, dst: str) -> None:
        copied_files.append((src, dst))

    monkeypatch.setattr(runner_utils.shutil, "copyfile", _fake_copyfile)

    captured: dict[str, list[str]] = {}

    def _fake_run_cmd(cmd, check=True):
        captured["cmd"] = cmd
        return runner_utils.subprocess.CompletedProcess(
            cmd, 0, stdout=b"OK", stderr=b""
        )

    monkeypatch.setattr(runner_utils, "_run_cmd", _fake_run_cmd)
    monkeypatch.setattr(
        runner_utils,
        "get_output_from_file",
        lambda exported_program, intermediate_path, output_base_name: ("sentinel",),
    )

    elf_path = tmp_path / "arm_executor_runner"
    elf_path.write_bytes(b"")

    output = runner_utils.run_corstone(
        executorch_program_manager=cast(
            Any, _FakeExecutorchProgramManager(buffer=b"pte")
        ),
        inputs=cast(Any, ()),
        intermediate_path=tmp_path,
        target_board="corstone-320",
        elf_path=elf_path,
        timeout=1,
    )

    assert output == ("sentinel",)
    assert [Path(dst).name for _, dst in copied_files] == ["i0.bin", "i1.bin"]

    semihosting_cmd_arg = next(
        arg for arg in captured["cmd"] if "semihosting-cmd_line" in arg
    )
    assert "-i i0.bin" in semihosting_cmd_arg
    assert "-i i1.bin" in semihosting_cmd_arg
    assert long_input_paths[0] not in semihosting_cmd_arg
    assert long_input_paths[1] not in semihosting_cmd_arg


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize(
    "message, fails",
    [
        (
            "[critical][u_dut.u_npu][1282336 ns] "
            "Op=9: Invalid data type, ifm=5 ofm=5",
            True,
        ),
        (
            "[critical][u_dut.u_npu.u_npu_cc.u_npu_cc_tsu.proc][100 ns] "
            "If LUT is not used, activation and OFM type must match",
            True,
        ),
        ("E: ethosu_driver.c: unsupported operation", True),
        ("F [executorch:runner] execution failed", True),
        ("Hard fault detected", True),
        ("Assertion failed", True),
        ("[warning ][main@0] Simulation stopped by user", False),
        ("I [executorch:runner] Program complete, exiting.", False),
    ],
)
def test_run_corstone_checks_diagnostics(monkeypatch, tmp_path, stream, message, fails):
    monkeypatch.setattr(runner_utils, "save_inputs_to_file", lambda *args: [])
    monkeypatch.setattr(
        runner_utils,
        "_run_cmd",
        lambda cmd: runner_utils.subprocess.CompletedProcess(
            cmd,
            0,
            stdout=message.encode() if stream == "stdout" else b"",
            stderr=message.encode() if stream == "stderr" else b"",
        ),
    )
    output_reads = []

    def read_output(*args):
        output_reads.append(True)
        return ["output"]

    monkeypatch.setattr(runner_utils, "get_output_from_file", read_output)
    elf_path = tmp_path / "runner"
    elf_path.touch()
    manager = cast(Any, _FakeExecutorchProgramManager(b"pte"))
    if fails:
        with pytest.raises(RuntimeError, match="Corstone simulation failed") as error:
            runner_utils.run_corstone(manager, (), tmp_path, "corstone-300", elf_path)
        assert message in str(error.value)
        assert not output_reads
    else:
        assert runner_utils.run_corstone(
            manager, (), tmp_path, "corstone-300", elf_path
        ) == ["output"]
        assert output_reads == [True]


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("npu", ["u_npu", "u_npu_simple"])
@pytest.mark.parametrize(
    "target_board", ["corstone-300", "corstone-300-u65", "corstone-320"]
)
@pytest.mark.parametrize("extra_error", [False, True])
@pytest.mark.parametrize("ifm, ofm", [(5, 1), (3, 3), (5, 3)])
def test_run_corstone_known_u55_diagnostic(
    monkeypatch, tmp_path, stream, npu, target_board, extra_error, ifm, ofm
):
    message = (
        f"[critical][u_dut.{npu}.u_npu_cc.u_npu_cc_tsu.proc][10730081 ns] "
        f"Op=4: Invalid data type, ifm={ifm} ofm={ofm}"
    )
    if ofm == 3:
        message += (
            f"\n[critical][u_dut.{npu}.u_npu_cc.u_npu_cc_tsu.proc][10730082 ns] "
            "If LUT is not used, activation and OFM type must match"
            f"\n[critical][u_dut.{npu}.u_npu_cc.u_npu_cc_tsu.proc][10730083 ns] "
            f"Op=4: Invalid data type, ifm={ifm} ofm={ofm}"
        )
    if extra_error:
        message += (
            f"\n[critical][u_dut.{npu}.u_npu_cc.u_npu_cc_tsu.proc][10730084 ns] "
            "Op=9: Invalid data type, ifm=5 ofm=5"
        )
    monkeypatch.setattr(runner_utils, "save_inputs_to_file", lambda *args: [])
    monkeypatch.setattr(
        runner_utils,
        "_run_cmd",
        lambda cmd: runner_utils.subprocess.CompletedProcess(
            cmd,
            0,
            stdout=message.encode() if stream == "stdout" else b"",
            stderr=message.encode() if stream == "stderr" else b"",
        ),
    )
    monkeypatch.setattr(runner_utils, "get_output_from_file", lambda *args: ["output"])
    elf_path = tmp_path / "runner"
    elf_path.touch()
    manager = cast(Any, _FakeExecutorchProgramManager(b"pte"))
    if target_board == "corstone-300" and not extra_error:
        assert runner_utils.run_corstone(
            manager, (), tmp_path, target_board, elf_path
        ) == ["output"]
    else:
        with pytest.raises(RuntimeError, match="Corstone simulation failed") as error:
            runner_utils.run_corstone(manager, (), tmp_path, target_board, elf_path)
        if extra_error:
            assert "Op=9: Invalid data type, ifm=5 ofm=5" in str(error.value)


def test_get_elf_path_uses_repo_root_candidates(monkeypatch, tmp_path: Path) -> None:
    elf_path = (
        tmp_path
        / "arm_test"
        / "arm_semihosting_executor_runner_corstone-300"
        / "arm_executor_runner"
    )
    elf_path.parent.mkdir(parents=True)
    elf_path.write_bytes(b"")

    monkeypatch.setattr(runner_utils, "_elf_search_roots", lambda: [tmp_path])
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    assert runner_utils.get_elf_path("corstone-300") == str(elf_path)


def test_get_elf_path_accepts_nested_runner_output(monkeypatch, tmp_path: Path) -> None:
    elf_path = (
        tmp_path
        / "arm_test"
        / "arm_semihosting_executor_runner_corstone-300"
        / "examples"
        / "arm"
        / "executor_runner"
        / "arm_executor_runner"
    )
    elf_path.parent.mkdir(parents=True)
    elf_path.write_bytes(b"")

    monkeypatch.setattr(runner_utils, "_elf_search_roots", lambda: [tmp_path])

    assert runner_utils.get_elf_path("corstone-300") == str(elf_path)


def test_qdq_memory_format_op_recognizes_out_overloads() -> None:
    class _QdqOutOverload:
        def __str__(self) -> str:
            return "quantized_decomposed.quantize_per_tensor.out"

    assert runner_utils._is_qdq_memory_format_op(_QdqOutOverload())


def test_shape_inference_json_uses_tosa_input_layout(tmp_path: Path) -> None:
    test_case_path = tmp_path / "test_case.json"
    artifact_path = tmp_path / "model.tosa"
    input_tensor = torch.randn(1, 3, 4, 5).to(memory_format=torch.channels_last)

    runner_utils.TosaReferenceModelDispatch()._generate_shape_inference_json(
        b"",
        artifact_path,
        test_case_path,
        ["input"],
        (input_tensor,),
    )

    test_case = json.loads(test_case_path.read_text(encoding="utf-8"))

    assert test_case == {
        "tosa_file": str(artifact_path),
        "shapes": {"input": [1, 4, 5, 3]},
    }


def test_numpy_to_torch_tensor_converts_dynamic_nhwc_output(monkeypatch) -> None:
    symbolic_dim = object()
    output_tensor = SimpleNamespace(
        shape=(1, 3, symbolic_dim, 5),
        dtype=torch.float32,
        dim_order=lambda: runner_utils.NHWC_ORDER,
    )
    monkeypatch.setattr(
        runner_utils, "get_first_fake_tensor", lambda output_node: output_tensor
    )
    array = np.arange(60, dtype=np.float32).reshape(1, 4, 5, 3)

    result = runner_utils.numpy_to_torch_tensor(array, cast(Any, object()))

    assert result.shape == (1, 3, 4, 5)
    assert result.is_contiguous()
    torch.testing.assert_close(result, torch.from_numpy(array).permute(0, 3, 1, 2))


def test_numpy_to_torch_tensor_converts_concrete_nhwc_output_to_contiguous(
    monkeypatch,
) -> None:
    output_tensor = SimpleNamespace(
        shape=(1, 3, 4, 5),
        dtype=torch.int8,
        dim_order=lambda: runner_utils.NHWC_ORDER,
    )
    monkeypatch.setattr(
        runner_utils, "get_first_fake_tensor", lambda output_node: output_tensor
    )
    array = np.arange(60, dtype=np.int8).reshape(1, 4, 5, 3)

    result = runner_utils.numpy_to_torch_tensor(array, cast(Any, object()))
    expected = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous()

    assert result.is_contiguous()
    torch.testing.assert_close(result, expected)


def test_numpy_to_torch_tensor_converts_dynamic_nnhwc_output(monkeypatch) -> None:
    symbolic_dim = object()
    output_tensor = SimpleNamespace(
        shape=(1, 2, 3, symbolic_dim, 5),
        dtype=torch.float32,
        dim_order=lambda: runner_utils.NNHWC_ORDER,
    )
    monkeypatch.setattr(
        runner_utils, "get_first_fake_tensor", lambda output_node: output_tensor
    )
    array = np.arange(120, dtype=np.float32).reshape(1, 2, 4, 5, 3)

    result = runner_utils.numpy_to_torch_tensor(array, cast(Any, object()))

    assert result.shape == (1, 2, 3, 4, 5)
    assert result.is_contiguous()
    torch.testing.assert_close(result, torch.from_numpy(array).permute(0, 1, 4, 2, 3))


def _program_with_user_input(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        graph_signature=SimpleNamespace(user_inputs=[name]),
        graph=SimpleNamespace(nodes=[SimpleNamespace(op="placeholder", name=name)]),
    )


def test_user_inputs_need_shape_inference_rejects_static_input(monkeypatch) -> None:
    monkeypatch.setattr(
        runner_utils,
        "get_first_fake_tensor",
        lambda node: SimpleNamespace(shape=(1, 2)),
    )

    assert not runner_utils.user_inputs_need_shape_inference(
        cast(Any, _program_with_user_input("input"))
    )


def test_user_inputs_need_shape_inference_accepts_symbolic_input(monkeypatch) -> None:
    symbolic_dim = object()
    monkeypatch.setattr(
        runner_utils,
        "get_first_fake_tensor",
        lambda node: SimpleNamespace(shape=(1, symbolic_dim)),
    )

    assert runner_utils.user_inputs_need_shape_inference(
        cast(Any, _program_with_user_input("input"))
    )


def test_user_inputs_need_shape_inference_ignores_non_user_inputs(monkeypatch) -> None:
    program = SimpleNamespace(
        graph_signature=SimpleNamespace(user_inputs=["input"]),
        graph=SimpleNamespace(
            nodes=[
                SimpleNamespace(op="placeholder", name="input"),
                SimpleNamespace(op="placeholder", name="param"),
            ]
        ),
    )

    def fake_tensor(node):
        if node.name == "input":
            return SimpleNamespace(shape=(1, 2))
        return SimpleNamespace(shape=(1, object()))

    monkeypatch.setattr(runner_utils, "get_first_fake_tensor", fake_tensor)

    assert not runner_utils.user_inputs_need_shape_inference(cast(Any, program))


def test_enable_vulkan_validation_puts_validation_first_and_deduplicates(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(runner_utils.VULKAN_VALIDATION_ENV, "1")

    vulkan_sdk = tmp_path / "vulkan-sdk"
    validation_layer_dir = vulkan_sdk / "share/vulkan/explicit_layer.d"
    validation_layer_dir.mkdir(parents=True)
    (validation_layer_dir / "VkLayer_khronos_validation.json").write_text(
        "{}", encoding="utf-8"
    )

    emulation_layer_dir = tmp_path / "emulation-layers"
    emulation_layer_dir.mkdir()
    emulation_layers = ["VK_LAYER_ARM_tensor", "VK_LAYER_ARM_graph"]
    env = {
        # Include a trailing path separator to cover setup_path.sh's CI form.
        "VULKAN_SDK": f"{vulkan_sdk}{os.path.pathsep}",
        "VK_LAYER_PATH": str(emulation_layer_dir),
        "VK_ADD_LAYER_PATH": str(emulation_layer_dir),
        "VK_INSTANCE_LAYERS": os.path.pathsep.join(
            [
                emulation_layers[0],
                runner_utils.VULKAN_VALIDATION_LAYER,
                emulation_layers[1],
                runner_utils.VULKAN_VALIDATION_LAYER,
            ]
        ),
    }

    result = runner_utils._enable_vulkan_validation(env)
    layers = result["VK_INSTANCE_LAYERS"].split(os.path.pathsep)

    assert layers == [
        runner_utils.VULKAN_VALIDATION_LAYER,
        *emulation_layers,
    ]
    assert result["VK_LAYER_PATH"].split(os.path.pathsep) == [
        str(validation_layer_dir),
        str(emulation_layer_dir),
    ]
    assert result["VK_ADD_LAYER_PATH"].split(os.path.pathsep) == [
        str(validation_layer_dir),
        str(emulation_layer_dir),
    ]
    assert result["VK_KHRONOS_VALIDATION_REPORT_FLAGS"] == "error"


def test_add_known_vkml_validation_filters_uses_platform_separator() -> None:
    custom_vuid = "VUID-Test-existing-filter-00001"
    first_known_vuid = runner_utils.KNOWN_VKML_VALIDATION_VUIDS[0]
    env = {
        runner_utils.VULKAN_VALIDATION_MESSAGE_FILTER_ENV: os.path.pathsep.join(
            [custom_vuid, first_known_vuid]
        )
    }

    runner_utils._add_known_vkml_validation_filters(env)

    filters = env[runner_utils.VULKAN_VALIDATION_MESSAGE_FILTER_ENV].split(
        os.path.pathsep
    )

    assert filters == [
        custom_vuid,
        *runner_utils.KNOWN_VKML_VALIDATION_VUIDS,
    ]
    assert filters.count(first_known_vuid) == 1


@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16]
)
@pytest.mark.parametrize(
    "shape, order",
    [
        ((3, 4), (0, 1)),
        ((1, 3, 4, 5), runner_utils.NHWC_ORDER),
        ((1, 2, 3, 4, 5), runner_utils.NNHWC_ORDER),
    ],
)
@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("opaque", [False, True])
def test_raw_output_preserves_dtype_bytes_and_shape(
    monkeypatch, dtype, shape, order, symbolic, opaque
):
    storage_dtype = np.uint16 if dtype == torch.bfloat16 else np.uint8
    array = np.arange(np.prod(shape), dtype=storage_dtype).reshape(
        tuple(shape[index] for index in order)
    )
    inverse_order = tuple(order.index(index) for index in range(len(shape)))
    expected = torch.from_numpy(array).view(dtype).permute(inverse_order).contiguous()
    metadata_shape = (object(), *shape[1:]) if symbolic else shape
    output_tensor = SimpleNamespace(
        shape=metadata_shape, dtype=dtype, dim_order=lambda: order
    )
    monkeypatch.setattr(
        runner_utils, "get_first_fake_tensor", lambda node: output_tensor
    )
    if opaque:
        array = array.view(np.dtype(f"V{array.itemsize}"))

    result = runner_utils.numpy_to_torch_tensor(array, None)

    assert result.dtype == dtype
    assert tuple(result.shape) == shape
    assert result.is_contiguous()
    torch.testing.assert_close(result.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32]
)
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("subprocess", [False, True])
def test_tosa_reference_outputs(monkeypatch, dtype, channels_last, subprocess):
    if subprocess:
        monkeypatch.setenv("EXECUTORCH_TOSA_REF_MODEL_SUBPROCESS", "1")
    elif os.environ.get("EXECUTORCH_TOSA_REF_MODEL_SUBPROCESS") == "1":
        pytest.skip("Reference-model subprocess isolation was explicitly requested")

    from executorch.backends.arm.tosa.backend import TOSABackend
    from executorch.backends.arm.tosa.compile_spec import TosaCompileSpec
    from executorch.exir import to_edge

    class Model(torch.nn.Module):
        def forward(self, x):
            return x + x, x - x, x > 0

    value = torch.arange(24).reshape(1, 3, 2, 4).to(dtype)
    if channels_last:
        value = value.contiguous(memory_format=torch.channels_last)
    program = to_edge(torch.export.export(Model(), (value,))).exported_program()
    output_node = copy.deepcopy(program.graph).output_node()
    spec = TosaCompileSpec("TOSA-1.0+FP+INT+bf16")
    result = TOSABackend.preprocess(program, spec._to_list())
    outputs = runner_utils.run_tosa_graph(
        result.processed_bytes, spec.tosa_spec, [value], output_node
    )
    for actual, expected in zip(outputs, Model()(value), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("subprocess", [False, True])
def test_tosa_reference_embedded_variable_initialization(monkeypatch, subprocess):
    if subprocess:
        monkeypatch.setenv("EXECUTORCH_TOSA_REF_MODEL_SUBPROCESS", "1")
    elif os.environ.get("EXECUTORCH_TOSA_REF_MODEL_SUBPROCESS") == "1":
        pytest.skip("Reference-model subprocess isolation was explicitly requested")

    from executorch.backends.arm.tosa.specification import TosaSpecification
    from tosa_tools import tosa_serializer as ts

    initial = torch.tensor([1.0, -2.0, 3.5, -4.5])
    graph = ts.TosaSerializer(
        "", targetMajor=1, targetMinor=0, targetPatch=0, targetDraft=False
    )
    block = graph.currRegion.currBasicBlock
    block.addTensor(
        "state",
        [4],
        ts.DType.FP32,
        data=initial.numpy(),
        variable=True,
        variable_name="state",
    )
    block.addTensor("output", [4], ts.DType.FP32)
    block.addOutput("output")
    attribute = ts.TosaSerializerAttribute()
    attribute.setAttribute(ts.Op.IDENTITY)
    graph.addOperator(ts.Op.IDENTITY, ["state"], ["output"], attribute)
    output_node = torch.export.export(
        torch.nn.Identity(), (initial,)
    ).graph.output_node()
    outputs = runner_utils.run_tosa_graph(
        bytes(graph.serialize()),
        TosaSpecification.create_from_string("TOSA-1.0+FP+var"),
        [],
        output_node,
    )
    torch.testing.assert_close(outputs[0], initial, rtol=0, atol=0)
