# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import operator
import os
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import executorch.backends.arm.tosa.dialect  # noqa: F401
import pytest
import torch
import tosa_serializer as ts

from executorch.backends.arm._passes import EnsureUniqueOutputNodesPass, RewriteConvPass
from executorch.backends.arm._passes.arm_pass_manager import (
    _registered_pass_insertions,
    clear_registered_pass_insertions,
    PassInsertions,
)

from executorch.backends.arm.operator_support.tosa_supported_operators import (
    CheckResolvedTensorShapes,
)
from executorch.backends.arm.test.tester.test_pipeline import DType, VgfPipeline
from executorch.backends.arm.vgf import backend, backend as vgf_backend, VgfCompileSpec
from executorch.backends.arm.vgf._passes import GroupIndependentCustomShadersPass
from executorch.backends.arm.vgf.backend import (
    _copy_failure_artifacts,
    _format_repro_command,
    _replace_converter_input_path,
    _safe_output_path,
    _validate_tag_name,
    vgf_compile,
)
from executorch.exir.backend.backend_details import PreprocessResult
from executorch.exir.backend.utils import WhyNoPartitionReporter
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.export.exported_program import ExportedProgram
from torch.fx import Graph, GraphModule
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.passes.infra.pass_base import PassResult


class DummyPass(ExportPass):
    def call(self, graph_module: GraphModule) -> PassResult:
        return PassResult(graph_module, False)


def _registry_state() -> dict[type, tuple[list[type], list[type]]]:
    return {
        pass_type: (
            [type(pass_) for pass_ in insertions.before_passes],
            [type(pass_) for pass_ in insertions.after_passes],
        )
        for pass_type, insertions in _registered_pass_insertions.items()
    }


def _set_up_fake_vgf_preprocess(monkeypatch) -> None:
    monkeypatch.setattr(
        vgf_backend.TOSABackend,
        "filter_tosa_compile_specs",
        lambda compile_spec: [],
    )
    monkeypatch.setattr(
        vgf_backend,
        "arm_get_first_delegation_tag",
        lambda graph_module: "",
    )
    monkeypatch.setattr(
        vgf_backend.VgfBackend,
        "_compile_tosa_flatbuffer",
        staticmethod(lambda tosa_flatbuffer, compile_spec, tag_name="": b"vgf"),
    )


def _fake_exported_program() -> ExportedProgram:
    return cast(ExportedProgram, SimpleNamespace(graph_module=None))


def _fake_exported_program_with_tosa_custom(domain_name: str) -> ExportedProgram:
    graph = Graph()
    x = graph.placeholder("x")
    custom = graph.call_function(
        exir_ops.backend.tosa.CUSTOM.default,
        args=([x],),
        kwargs={
            "operator_name": "llama.custom_sdpa",
            "domain_name": domain_name,
            "implementation_attrs": [],
        },
    )
    output = graph.call_function(operator.getitem, args=(custom, 0))
    graph.output(output)
    graph_module = GraphModule(torch.nn.Module(), graph)
    return cast(ExportedProgram, SimpleNamespace(graph_module=graph_module))


def _fake_exported_program_with_nested_tosa_custom(
    domain_name: str,
) -> ExportedProgram:
    root_graph = Graph()
    x = root_graph.placeholder("x")
    root_graph.output(x)
    graph_module = GraphModule(torch.nn.Module(), root_graph)

    nested_graph = Graph()
    nested_x = nested_graph.placeholder("x")
    custom = nested_graph.call_function(
        exir_ops.backend.tosa.CUSTOM.default,
        args=([nested_x],),
        kwargs={
            "operator_name": "llama.custom_sdpa",
            "domain_name": domain_name,
            "implementation_attrs": [],
        },
    )
    output = nested_graph.call_function(operator.getitem, args=(custom, 0))
    nested_graph.output(output)
    graph_module.add_submodule(
        "cond_true_graph", GraphModule(torch.nn.Module(), nested_graph)
    )

    return cast(ExportedProgram, SimpleNamespace(graph_module=graph_module))


def _tosa_flatbuffer_with_tensor(dtype: int, name: str) -> bytes:
    tosa_graph = ts.TosaSerializer(
        "", targetMajor=1, targetMinor=0, targetPatch=0, targetDraft=False
    )
    tosa_graph.addInputTensor(ts.TosaSerializerTensor(name, [1], dtype, data=None))
    return tosa_graph.serialize()


@pytest.mark.parametrize("dtype", [DType.FP32, DType.FP16, DType.BF16, DType.INT32])
def test_vgf_pipeline_rejects_forbidden_tosa_dtype(dtype):
    pipeline = VgfPipeline(
        torch.nn.Identity(),
        (torch.rand(1),),
        aten_op=[],
        run_on_vulkan_runtime=False,
        forbidden_tosa_dtypes=[dtype],
    )
    assert pipeline._tosa_dtype_artifact_path is not None
    tosa_path = pipeline._tosa_dtype_artifact_path / "output_tag0.tosa"
    tosa_path.write_bytes(_tosa_flatbuffer_with_tensor(dtype, "forbidden_tensor"))

    with pytest.raises(AssertionError) as exc_info:
        pipeline._assert_no_forbidden_tosa_dtypes()

    assert f"output_tag0.tosa: forbidden_tensor ({ts.DTypeNames[dtype]})" in str(
        exc_info.value
    )


def test_vgf_pipeline_checks_all_tosa_artifacts(tmp_path):
    pipeline = VgfPipeline(
        torch.nn.Identity(),
        (torch.rand(1),),
        aten_op=[],
        run_on_vulkan_runtime=False,
        custom_path=str(tmp_path),
        forbidden_tosa_dtypes=[DType.FP32, DType.FP16],
    )
    assert pipeline._tosa_dtype_artifact_path is not None
    for tag, dtype in enumerate([DType.INT8, DType.FP32, DType.FP16]):
        tosa_path = pipeline._tosa_dtype_artifact_path / f"output_tag{tag}.tosa"
        tosa_path.write_bytes(_tosa_flatbuffer_with_tensor(dtype, f"tensor{tag}"))

    with pytest.raises(AssertionError) as exc_info:
        pipeline._assert_no_forbidden_tosa_dtypes()

    assert "output_tag1.tosa: tensor1 (FP32)" in str(exc_info.value)
    assert "output_tag2.tosa: tensor2 (FP16)" in str(exc_info.value)
    assert "tensor0" not in str(exc_info.value)


def test_vgf_pipeline_tosa_dtype_check_disabled_by_default(tmp_path):
    pipeline = VgfPipeline(
        torch.nn.Identity(),
        (torch.rand(1),),
        aten_op=[],
        run_on_vulkan_runtime=False,
        custom_path=str(tmp_path),
    )

    assert not pipeline.has_stage("_assert_no_forbidden_tosa_dtypes")
    assert pipeline._tosa_dtype_artifact_path is None
    assert pipeline.tester.compile_spec._get_intermediate_path() == str(tmp_path)


@pytest.mark.parametrize("dtype", [-1, len(ts.DTypeNames), "FP32"])
def test_vgf_pipeline_rejects_invalid_tosa_dtype(dtype):
    with pytest.raises(ValueError, match="Expected a TOSA DType value"):
        VgfPipeline(
            torch.nn.Identity(),
            (torch.rand(1),),
            aten_op=[],
            run_on_vulkan_runtime=False,
            forbidden_tosa_dtypes=[dtype],
        )


@pytest.mark.parametrize("use_to_edge_transform_and_lower", [False, True])
@pytest.mark.parametrize("dtype", [DType.FP32, DType.INT8])
def test_vgf_pipeline_checks_lowered_tosa_dtype(
    monkeypatch, use_to_edge_transform_and_lower, dtype
):
    monkeypatch.setattr(vgf_backend, "vgf_compile", lambda *args: b"vgf")
    pipeline = VgfPipeline(
        torch.nn.ReLU(),
        (torch.randn(2, 3),),
        aten_op="torch.ops.aten.relu.default",
        exir_op="executorch_exir_dialects_edge__ops_aten_relu_default",
        run_on_vulkan_runtime=False,
        quantize=False,
        use_to_edge_transform_and_lower=use_to_edge_transform_and_lower,
        forbidden_tosa_dtypes=[dtype],
    )
    pipeline.pop_stage("to_executorch")

    if dtype == DType.FP32:
        with pytest.raises(AssertionError, match="forbidden tensor datatypes"):
            pipeline.run()
    else:
        pipeline.run()


def test_vgf_preprocess_restores_pass_registry(monkeypatch) -> None:
    clear_registered_pass_insertions()
    try:
        _registered_pass_insertions[RewriteConvPass] = PassInsertions(
            before_passes=[DummyPass()],
        )
        original_registry = _registry_state()
        _set_up_fake_vgf_preprocess(monkeypatch)

        def fake_preprocess(edge_program, compile_specs):
            assert (
                GroupIndependentCustomShadersPass
                in _registry_state()[EnsureUniqueOutputNodesPass][0]
            )
            return PreprocessResult(processed_bytes=b"")

        monkeypatch.setattr(
            vgf_backend.TOSABackend,
            "_preprocess",
            fake_preprocess,
        )

        result = vgf_backend.VgfBackend.preprocess(
            _fake_exported_program(), VgfCompileSpec()._to_list()
        )

        assert result.processed_bytes == b"vgf"
        assert _registry_state() == original_registry
    finally:
        clear_registered_pass_insertions()


def test_vgf_preprocess_restores_pass_registry_on_failure(monkeypatch) -> None:
    clear_registered_pass_insertions()
    try:
        _registered_pass_insertions[RewriteConvPass] = PassInsertions(
            before_passes=[DummyPass()],
        )
        original_registry = _registry_state()
        _set_up_fake_vgf_preprocess(monkeypatch)

        def _raise(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(vgf_backend.TOSABackend, "_preprocess", _raise)

        with pytest.raises(RuntimeError, match="boom"):
            vgf_backend.VgfBackend.preprocess(
                _fake_exported_program(), VgfCompileSpec()._to_list()
            )

        assert _registry_state() == original_registry
    finally:
        clear_registered_pass_insertions()


def test_vgf_preprocess_rejects_unsupported_tosa_custom_domain(monkeypatch) -> None:
    _set_up_fake_vgf_preprocess(monkeypatch)
    tosa_preprocess = mock.Mock(
        return_value=PreprocessResult(processed_bytes=b"should not run")
    )
    monkeypatch.setattr(vgf_backend.TOSABackend, "_preprocess", tosa_preprocess)

    with pytest.raises(
        RuntimeError,
        match="VGF only supports tosa.CUSTOM with domain_name",
    ):
        vgf_backend.VgfBackend.preprocess(
            _fake_exported_program_with_tosa_custom("com.arm.VulkanCustomOp"),
            VgfCompileSpec()._to_list(),
        )

    tosa_preprocess.assert_called_once()


def test_vgf_preprocess_allows_vulkan_custom_shader_domain(monkeypatch) -> None:
    _set_up_fake_vgf_preprocess(monkeypatch)
    tosa_preprocess = mock.Mock(return_value=PreprocessResult(processed_bytes=b"tosa"))
    monkeypatch.setattr(vgf_backend.TOSABackend, "_preprocess", tosa_preprocess)

    result = vgf_backend.VgfBackend.preprocess(
        _fake_exported_program_with_tosa_custom("com.arm.VulkanCustomShader"),
        VgfCompileSpec()._to_list(),
    )

    assert result.processed_bytes == b"vgf"
    tosa_preprocess.assert_called_once()


def test_vgf_preprocess_rejects_unsupported_tosa_custom_domain_in_subgraph(
    monkeypatch,
) -> None:
    _set_up_fake_vgf_preprocess(monkeypatch)
    tosa_preprocess = mock.Mock(
        return_value=PreprocessResult(processed_bytes=b"should not run")
    )
    monkeypatch.setattr(vgf_backend.TOSABackend, "_preprocess", tosa_preprocess)

    with pytest.raises(
        RuntimeError,
        match="cond_true_graph",
    ):
        vgf_backend.VgfBackend.preprocess(
            _fake_exported_program_with_nested_tosa_custom("com.arm.VulkanCustomOp"),
            VgfCompileSpec()._to_list(),
        )

    tosa_preprocess.assert_called_once()


@pytest.mark.parametrize("use_flag", [False, True])
@pytest.mark.parametrize(
    "error",
    [
        ImportError("missing vgfpy"),
        ValueError("bad record"),
        RuntimeError("decoder"),
        None,
    ],
)
def test_provenance_failure_keeps_compiled_binary(monkeypatch, caplog, use_flag, error):
    _set_up_fake_vgf_preprocess(monkeypatch)
    program = _fake_exported_program_with_tosa_custom("com.arm.VulkanCustomShader")
    for node in program.graph_module.graph.nodes:
        if node.op == "call_function":
            node.meta["debug_handle"] = 1
    spec = VgfCompileSpec(
        emit_debug_info=not use_flag,
        compiler_flags=["--emit-debug-info"] if use_flag else [],
    )
    monkeypatch.setattr(
        vgf_backend.TOSABackend,
        "_preprocess",
        mock.Mock(return_value=PreprocessResult(processed_bytes=b"tosa")),
    )
    reader = mock.Mock(side_effect=error, return_value={})
    monkeypatch.setattr(vgf_backend, "read_vgf_debug_handle_map", reader)
    result = vgf_backend.VgfBackend.preprocess(program, spec._to_list())
    reader.assert_called_once_with(b"vgf")
    assert result.processed_bytes == b"vgf"
    assert result.debug_handle_map is None
    if error is None:
        assert "No VGF provenance for" in caplog.text
        assert "Could not read VGF provenance" not in caplog.text
    else:
        assert "Could not read VGF provenance" in caplog.text
        assert str(error) in caplog.text
        assert "No VGF provenance for" not in caplog.text


def test_compile_tosa_flatbuffer_does_not_emit_debug_info_by_default(
    monkeypatch,
) -> None:
    captured_flags = None

    def fake_vgf_compile(tosa_flatbuffer, compile_flags, artifact_path, tag_name):
        nonlocal captured_flags
        captured_flags = list(compile_flags)
        return b"vgf"

    monkeypatch.setattr(vgf_backend, "vgf_compile", fake_vgf_compile)

    result = vgf_backend.VgfBackend._compile_tosa_flatbuffer(
        b"tosa", VgfCompileSpec(compiler_flags=["--existing-flag"])
    )

    assert result == b"vgf"
    assert captured_flags == ["--existing-flag"]


def test_compile_tosa_flatbuffer_emits_debug_info_when_enabled(monkeypatch) -> None:
    captured_flags = None

    def fake_vgf_compile(tosa_flatbuffer, compile_flags, artifact_path, tag_name):
        nonlocal captured_flags
        captured_flags = list(compile_flags)
        return b"vgf"

    monkeypatch.setattr(vgf_backend, "vgf_compile", fake_vgf_compile)

    result = vgf_backend.VgfBackend._compile_tosa_flatbuffer(
        b"tosa",
        VgfCompileSpec(compiler_flags=["--existing-flag"], emit_debug_info=True),
    )

    assert result == b"vgf"
    assert captured_flags == ["--existing-flag", "--emit-debug-info"]


def test_compile_tosa_flatbuffer_does_not_duplicate_emit_debug_info(
    monkeypatch,
) -> None:
    captured_flags = None

    def fake_vgf_compile(tosa_flatbuffer, compile_flags, artifact_path, tag_name):
        nonlocal captured_flags
        captured_flags = list(compile_flags)
        return b"vgf"

    monkeypatch.setattr(vgf_backend, "vgf_compile", fake_vgf_compile)

    result = vgf_backend.VgfBackend._compile_tosa_flatbuffer(
        b"tosa",
        VgfCompileSpec(compiler_flags=["--emit-debug-info"], emit_debug_info=True),
    )

    assert result == b"vgf"
    assert captured_flags == ["--emit-debug-info"]


@pytest.mark.parametrize(
    "tag_name",
    [
        "",
        "delegate_0",
        "delegate-1",
        "delegate.2",
        "Partition_A-1.2",
    ],
)
def test_validate_tag_name_accepts_safe_values(tag_name):
    assert _validate_tag_name(tag_name) == tag_name


@pytest.mark.parametrize(
    "tag_name",
    [
        "..",
        "../escape",
        "../../escape",
        "delegate/../../../escape",
        "/absolute/escape",
        r"..\escape",
        r"delegate\..\..\escape",
        r"C:\temp\escape",
        "delegate name",
        "delegate:name",
        "delegate$evil",
    ],
)
def test_validate_tag_name_rejects_unsafe_path_values(tag_name):
    with pytest.raises(ValueError, match="Invalid VGF delegation tag"):
        _validate_tag_name(tag_name)


def test_safe_output_path_accepts_child_path(tmp_path):
    output_path = _safe_output_path(str(tmp_path), "output.tosa")

    assert output_path == os.path.realpath(tmp_path / "output.tosa")


def test_safe_output_path_rejects_parent_traversal(tmp_path):
    with pytest.raises(
        ValueError,
        match="escapes the intended directory",
    ):
        _safe_output_path(str(tmp_path), "../outside.tosa")


def test_copy_failure_artifacts_rejects_unsafe_tag_name(tmp_path):
    tosa_path = tmp_path / "input.tosa"
    artifact_path = tmp_path / "artifacts"
    tosa_path.write_bytes(b"tosa bytes")

    with pytest.raises(ValueError, match="Invalid VGF delegation tag"):
        _copy_failure_artifacts(
            str(tosa_path),
            str(artifact_path),
            tag_name="../../outside",
        )

    assert not list(tmp_path.glob("outside*"))


@mock.patch("executorch.backends.arm.vgf.backend.subprocess.run")
def test_vgf_compile_rejects_unsafe_tag_before_converter_is_invoked(mock_run):
    with pytest.raises(ValueError, match="Invalid VGF delegation tag"):
        vgf_compile(
            b"serialized tosa",
            [],
            artifact_path=None,
            tag_name="../../outside",
        )

    mock_run.assert_not_called()


def test_format_repro_command_quotes_shell_metacharacters():
    command = [
        "model-converter",
        "--flag=value with spaces",
        "-i",
        "input file.tosa",
        "-o",
        "output file.vgf",
    ]

    formatted = _format_repro_command(command)

    assert formatted == (
        "model-converter "
        "'--flag=value with spaces' "
        "-i "
        "'input file.tosa' "
        "-o "
        "'output file.vgf'"
    )


def test_replace_converter_input_path_replaces_input_after_i():
    command = [
        "model-converter",
        "--some-flag",
        "-i",
        "original.tosa",
        "-o",
        "output.vgf",
    ]

    replaced = _replace_converter_input_path(command, "preserved.tosa")

    assert replaced == [
        "model-converter",
        "--some-flag",
        "-i",
        "preserved.tosa",
        "-o",
        "output.vgf",
    ]
    assert command[3] == "original.tosa"


def test_copy_failure_artifacts_returns_none_without_artifact_path(tmp_path):
    tosa_path = tmp_path / "input.tosa"
    tosa_path.write_bytes(b"tosa bytes")

    copied_path = _copy_failure_artifacts(
        str(tosa_path),
        artifact_path=None,
        tag_name="delegate_0",
    )

    assert copied_path is None


def test_copy_failure_artifacts_copies_tosa_with_tag_name(tmp_path):
    tosa_path = tmp_path / "input.tosa"
    artifact_path = tmp_path / "artifacts"
    tosa_path.write_bytes(b"tosa bytes")

    copied_path = _copy_failure_artifacts(
        str(tosa_path),
        str(artifact_path),
        tag_name="delegate_0",
    )

    assert copied_path == os.path.join(
        str(artifact_path),
        "failed_model_converter_input_delegate_0.tosa",
    )
    assert os.path.exists(copied_path)
    assert open(copied_path, "rb").read() == b"tosa bytes"


def test_copy_failure_artifacts_copies_tosa_without_tag_name(tmp_path):
    tosa_path = tmp_path / "input.tosa"
    artifact_path = tmp_path / "artifacts"
    tosa_path.write_bytes(b"tosa bytes")

    copied_path = _copy_failure_artifacts(
        str(tosa_path),
        str(artifact_path),
        tag_name="",
    )

    assert copied_path == os.path.join(
        str(artifact_path),
        "failed_model_converter_input.tosa",
    )
    assert os.path.exists(copied_path)
    assert open(copied_path, "rb").read() == b"tosa bytes"


@mock.patch("executorch.backends.arm.vgf.backend.model_converter_env")
@mock.patch("executorch.backends.arm.vgf.backend.require_model_converter_executable")
@mock.patch("executorch.backends.arm.vgf.backend.subprocess.run")
def test_vgf_compile_failure_includes_repro_command_and_copies_tosa(
    mock_run,
    mock_require_model_converter_executable,
    mock_model_converter_env,
    tmp_path,
):
    artifact_path = tmp_path / "artifacts"

    mock_require_model_converter_executable.return_value = "model-converter"
    mock_model_converter_env.return_value = {"PATH": "/test/bin"}
    mock_run.side_effect = backend.subprocess.CalledProcessError(
        returncode=1,
        cmd=["model-converter"],
        output=b"converter stdout",
        stderr=b"converter stderr",
    )

    with pytest.raises(RuntimeError) as exc_info:
        vgf_compile(
            b"serialized tosa",
            ["--flag=value with spaces"],
            artifact_path=str(artifact_path),
            tag_name="delegate_0",
        )

    copied_tosa_path = os.path.join(
        str(artifact_path),
        "failed_model_converter_input_delegate_0.tosa",
    )

    assert os.path.exists(copied_tosa_path)
    assert open(copied_tosa_path, "rb").read() == b"serialized tosa"

    error = str(exc_info.value)
    assert "Vgf compiler failed." in error
    assert "Repro command:" in error
    assert "model-converter '--flag=value with spaces' -i" in error
    assert copied_tosa_path in error
    assert " -o " in error
    assert "Stderr:\nconverter stderr" in error
    assert "Stdout:\nconverter stdout" in error


@mock.patch("executorch.backends.arm.vgf.backend.model_converter_env")
@mock.patch("executorch.backends.arm.vgf.backend.require_model_converter_executable")
@mock.patch("executorch.backends.arm.vgf.backend.subprocess.run")
def test_vgf_compile_failure_includes_temp_repro_command_without_artifact_path(
    mock_run,
    mock_require_model_converter_executable,
    mock_model_converter_env,
):
    mock_require_model_converter_executable.return_value = "model-converter"
    mock_model_converter_env.return_value = {"PATH": "/test/bin"}
    mock_run.side_effect = backend.subprocess.CalledProcessError(
        returncode=1,
        cmd=["model-converter"],
        output=b"converter stdout",
        stderr=b"converter stderr",
    )

    with pytest.raises(RuntimeError) as exc_info:
        vgf_compile(
            b"serialized tosa",
            ["--some-flag"],
            artifact_path=None,
            tag_name="delegate_0",
        )

    error = str(exc_info.value)
    assert "Vgf compiler failed." in error
    assert "Repro command:" in error
    assert "model-converter --some-flag -i" in error
    assert "output.tosa.vgf" in error
    assert "output_delegate_0.tosa" not in error
    assert "failed_model_converter_input_delegate_0.tosa" not in error
    assert "Stderr:\nconverter stderr" in error
    assert "Stdout:\nconverter stdout" in error


@mock.patch("executorch.backends.arm.vgf.backend._copy_failure_artifacts")
@mock.patch("executorch.backends.arm.vgf.backend.model_converter_env")
@mock.patch("executorch.backends.arm.vgf.backend.require_model_converter_executable")
@mock.patch("executorch.backends.arm.vgf.backend.subprocess.run")
def test_vgf_compile_failure_preserves_converter_error_when_artifact_copy_fails(
    mock_run,
    mock_require_model_converter_executable,
    mock_model_converter_env,
    mock_copy_failure_artifacts,
    tmp_path,
):
    mock_require_model_converter_executable.return_value = "model-converter"
    mock_model_converter_env.return_value = {"PATH": "/test/bin"}
    mock_copy_failure_artifacts.side_effect = PermissionError("cannot copy artifact")
    mock_run.side_effect = backend.subprocess.CalledProcessError(
        returncode=1,
        cmd=["model-converter"],
        output=b"converter stdout",
        stderr=b"converter stderr",
    )

    with pytest.raises(RuntimeError) as exc_info:
        vgf_compile(
            b"serialized tosa",
            ["--some-flag"],
            artifact_path=str(tmp_path / "artifacts"),
            tag_name="delegate_0",
        )

    error = str(exc_info.value)
    assert "Vgf compiler failed." in error
    assert "Repro command:" in error
    assert "Failure artifact copy failed:" in error
    assert "cannot copy artifact" in error
    assert "Stderr:\nconverter stderr" in error
    assert "Stdout:\nconverter stdout" in error


@mock.patch("executorch.backends.arm.vgf.backend.model_converter_env")
@mock.patch("executorch.backends.arm.vgf.backend.require_model_converter_executable")
@mock.patch("executorch.backends.arm.vgf.backend.subprocess.run")
def test_vgf_compile_success_artifacts_are_distinct_per_tag(
    mock_run,
    mock_require_model_converter_executable,
    mock_model_converter_env,
    tmp_path,
):
    artifact_path = tmp_path / "artifacts"

    mock_require_model_converter_executable.return_value = "model-converter"
    mock_model_converter_env.return_value = {"PATH": "/test/bin"}

    def fake_converter_run(command, **kwargs):
        input_path = command[command.index("-i") + 1]
        output_path = command[command.index("-o") + 1]

        # Make the generated VGF content depend on the TOSA input so the test
        # verifies both compilation results independently.
        input_bytes = Path(input_path).read_bytes()
        Path(output_path).write_bytes(b"vgf:" + input_bytes)

        return backend.subprocess.CompletedProcess(
            command,
            0,
            stdout=b"",
            stderr=b"",
        )

    mock_run.side_effect = fake_converter_run

    tag0_result = vgf_compile(
        b"partition zero",
        [],
        artifact_path=str(artifact_path),
        tag_name="tag0",
    )
    tag1_result = vgf_compile(
        b"partition one",
        [],
        artifact_path=str(artifact_path),
        tag_name="tag1",
    )

    tag0_artifact = artifact_path / "output_tag0.tosa.vgf"
    tag1_artifact = artifact_path / "output_tag1.tosa.vgf"

    assert tag0_result == b"vgf:partition zero"
    assert tag1_result == b"vgf:partition one"

    assert tag0_artifact.read_bytes() == b"vgf:partition zero"
    assert tag1_artifact.read_bytes() == b"vgf:partition one"

    # Regression check: successful compilations must not collapse back onto
    # the basename of the fixed temporary converter output.
    assert not (artifact_path / "output.tosa.vgf").exists()

    assert mock_run.call_count == 2


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "target,args",
    [
        (exir_ops.edge.aten.view_copy.default, ([-1],)),
        (exir_ops.edge.aten.permute_copy.default, ([1, 0],)),
        (torch.ops.aten.sym_size.int, (0,)),
        (exir_ops.edge.aten.relu.default, ()),
    ],
)
def test_vgf_dynamic_shape_support(target, args, dynamic) -> None:
    shape_env = ShapeEnv()
    inputs = torch.empty((2, 3))
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    with FakeTensorMode(shape_env=shape_env) as mode:
        x.meta["val"] = mode.from_tensor(inputs, static_shapes=not dynamic)
        node = graph.call_function(target, (x, *args))
        node.meta["val"] = target(x.meta["val"], *args)

    checker = CheckResolvedTensorShapes(
        WhyNoPartitionReporter(),
        targets=(
            exir_ops.edge.aten.view_copy.default,
            exir_ops.edge.aten.permute_copy.default,
        ),
        reject_symbolic_scalars=True,
    )
    expected_support = not dynamic or target == exir_ops.edge.aten.relu.default
    assert checker.is_node_supported({}, node) is expected_support

    default_checker = CheckResolvedTensorShapes(WhyNoPartitionReporter())
    assert default_checker.is_node_supported({}, node) is (not dynamic)


@pytest.mark.parametrize(
    "enabled, has_handle", [(False, True), (True, False), (True, True)]
)
def test_provenance_reader_gating(monkeypatch, caplog, enabled, has_handle):
    _set_up_fake_vgf_preprocess(monkeypatch)
    program = _fake_exported_program_with_tosa_custom("com.arm.VulkanCustomShader")
    if has_handle:
        for node in program.graph_module.graph.nodes:
            if node.op == "call_function":
                node.meta["debug_handle"] = 11
    monkeypatch.setattr(
        vgf_backend.TOSABackend,
        "_preprocess",
        mock.Mock(return_value=PreprocessResult(processed_bytes=b"tosa")),
    )
    mapping = {"vgf/segment/0/spirv/7": (11,)}
    reader = mock.Mock(return_value=mapping)
    monkeypatch.setattr(vgf_backend, "read_vgf_debug_handle_map", reader)
    result = vgf_backend.VgfBackend.preprocess(
        program, VgfCompileSpec(emit_debug_info=enabled)._to_list()
    )
    assert result.processed_bytes == b"vgf"
    assert "VGF provenance" not in caplog.text
    if enabled and has_handle:
        reader.assert_called_once_with(b"vgf")
        assert result.debug_handle_map == mapping
    else:
        reader.assert_not_called()
        assert result.debug_handle_map is None
