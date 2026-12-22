# Copyright 2024-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shutil
import tempfile

from pathlib import Path
from typing import Tuple

import pytest

import torch
import tosa_serializer as ts
from executorch.backends.arm.arm_vela import VelaCompileResult
from executorch.backends.arm.common.arm_compile_spec import ArmCompileSpec
from executorch.backends.arm.ethosu.backend import EthosUBackend
from executorch.backends.arm.ethosu.compile_spec import EthosUCompileSpec
from executorch.backends.arm.test import common
from executorch.backends.arm.test.runner_utils import dbg_tosa_fb_to_json
from executorch.backends.arm.test.tester.arm_tester import ArmTester
from executorch.backends.arm.test.tester.test_pipeline import (
    EthosU55PipelineINT,
    TosaPipelineFP,
    TosaPipelineINT,
    VgfPipeline,
)
from executorch.backends.arm.tosa.backend import TOSABackend
from executorch.backends.arm.tosa.partitioner import TOSAPartitioner
from executorch.backends.arm.vgf.backend import VgfBackend
from executorch.backends.arm.vgf.compile_spec import VgfCompileSpec
from executorch.backends.test.harness.stages import StageType
from executorch.exir import to_edge, to_edge_transform_and_lower
from executorch.exir.backend.backend_api import to_backend
from executorch.exir.backend.operator_support import DontPartition
from executorch.exir.dialects._ops import ops as exir_ops

input_t1 = Tuple[torch.Tensor]  # Input x
input_t2 = Tuple[torch.Tensor, torch.Tensor]


class AddModel(torch.nn.Module):
    def forward(self, x, y):
        return x + y


class Linear(torch.nn.Module):
    inputs = {
        "randn": (torch.randn(5, 10, 25, 3),),
    }

    def __init__(
        self,
    ):
        super().__init__()
        self.fc = torch.nn.Linear(
            in_features=3,
            out_features=5,
            bias=True,
        )

    def forward(self, x):
        return self.fc(x)


"""Tests dumping the partition artifact in ArmTester. Both to file and to stdout."""


def _tosa_FP_pipeline(module: torch.nn.Module, test_data: input_t1, dump_file=None):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineFP[input_t1](module, test_data, aten_ops, exir_ops)
    pipeline.dump_artifact("to_edge_transform_and_lower")
    pipeline.dump_artifact("to_edge_transform_and_lower", suffix=dump_file)
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.run()


def _tosa_INT_pipeline(module: torch.nn.Module, test_data: input_t1, dump_file=None):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineINT[input_t1](module, test_data, aten_ops, exir_ops)
    pipeline.dump_artifact("to_edge_transform_and_lower")
    pipeline.dump_artifact("to_edge_transform_and_lower", suffix=dump_file)
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.run()


def _is_tosa_marker_in_file(tmp_file):
    for line in open(tmp_file).readlines():
        if "'name': 'main'" in line:
            return True
    return False


@common.parametrize("test_data", Linear.inputs)
def test_compare_initial_to_quantized_tosa_INT(test_data: input_t1):
    pipeline = TosaPipelineINT[input_t1](Linear(), test_data, [], [])
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.pop_stage("run_method_and_compare_outputs.original_model")

    pipeline.run_and_compare_to_initial_model(
        frobenius_threshold=0.05, cosine_threshold=0.95
    )

    stage_ids = [stage.id for stage in pipeline._stages]
    assert "run_method_and_compare_outputs.original_model" in stage_ids

    export_index = pipeline.find_pos("export")
    compare_index = pipeline.find_pos("run_method_and_compare_outputs.original_model")
    assert compare_index == export_index + 1

    compare_stage = pipeline._stages[compare_index]
    assert compare_stage.kwargs["reference_stage_type"] == StageType.INITIAL_MODEL
    assert compare_stage.kwargs["run_eager_mode"] is True
    pipeline.run()


@common.parametrize("test_data", Linear.inputs)
def test_tosa_FP_can_skip_ref_model_output_comparison(test_data: input_t1):
    default_pipeline = TosaPipelineFP[input_t1](Linear(), test_data, [], [])
    default_compare_stage = default_pipeline._stages[
        default_pipeline.find_pos("run_method_and_compare_outputs")
    ]
    assert default_compare_stage.kwargs["compare_outputs"] is True

    validation_pipeline = TosaPipelineFP[input_t1](
        Linear(),
        test_data,
        [],
        [],
        compare_tosa_ref_model_outputs=False,
    )
    validation_compare_stage = validation_pipeline._stages[
        validation_pipeline.find_pos("run_method_and_compare_outputs")
    ]
    assert validation_compare_stage.kwargs["compare_outputs"] is False
    assert validation_compare_stage.kwargs["inputs"] == test_data


@common.parametrize(
    "dtype_extension",
    {
        "e4m3": (torch.float8_e4m3fn, torch.float8_e4m3fn, "fp8e4m3"),
        "e5m2": (torch.float8_e5m2, torch.float8_e5m2, "fp8e5m2"),
        "e4m3_fp32": (torch.float8_e4m3fn, torch.float32, "fp8e4m3"),
        "fp32_e4m3": (torch.float32, torch.float8_e4m3fn, "fp8e4m3"),
        "e5m2_fp32": (torch.float8_e5m2, torch.float32, "fp8e5m2"),
        "fp32_e5m2": (torch.float32, torch.float8_e5m2, "fp8e5m2"),
    },
)
def test_fp8_mismatch_reports_and_saves_diagnostics(dtype_extension, tmp_path, caplog):
    reference_dtype, result_dtype, extension = dtype_extension
    reference = (
        torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 2, 1, 2).to(reference_dtype)
    )
    result = torch.tensor([1.0, 2.0, 4.0, 5.0]).reshape(1, 2, 1, 2).to(result_dtype)
    tester = ArmTester(
        torch.nn.Identity(),
        (reference,),
        common.get_vgf_compile_spec(
            f"TOSA-1.0+FP+{extension}", custom_path=str(tmp_path)
        ),
    )

    # The base comparator only widens inputs when the result is FP8.
    def compare_in_fp32(reference, result, _):
        ArmTester._assert_outputs_equal(
            [result.float()], [reference.float()], atol=0, rtol=0
        )

    with pytest.raises(
        AssertionError, match="Output 0 does not match reference output"
    ):
        tester._compare_outputs(
            reference,
            result,
            atol=0,
            rtol=0,
            compare_callback=compare_in_fp32 if result_dtype == torch.float32 else None,
        )

    assert "ERROR DIFFERENCE" in caplog.text
    assert "MEAN      MEDIAN    MAX       MIN" in caplog.text
    for filename, expected in (
        ("torch_tosa_output.pt", result),
        ("torch_ref_output.pt", reference),
    ):
        saved = torch.load(tmp_path / filename, weights_only=True)
        assert saved.dtype == expected.dtype
        torch.testing.assert_close(saved.float(), expected.float(), atol=0, rtol=0)


@common.parametrize("test_data", Linear.inputs)
def test_artifact_tosa_FP(test_data: input_t1):
    model = Linear()
    tmp_file = common.get_time_formatted_path(
        tempfile.mkdtemp(), test_artifact_tosa_FP.__name__
    )
    _tosa_FP_pipeline(model, test_data, dump_file=tmp_file)
    assert os.path.exists(tmp_file), f"File {tmp_file} was not created"
    if _is_tosa_marker_in_file(tmp_file):
        return  # Implicit pass test
    pytest.fail("File does not contain TOSA dump!")


@common.parametrize("test_data", Linear.inputs)
def test_artifact_tosa_INT(test_data: input_t1):
    model = Linear()
    tmp_file = common.get_time_formatted_path(
        tempfile.mkdtemp(), test_artifact_tosa_INT.__name__
    )
    _tosa_INT_pipeline(model, test_data, dump_file=tmp_file)
    assert os.path.exists(tmp_file), f"File {tmp_file} was not created"
    if _is_tosa_marker_in_file(tmp_file):
        return  # Implicit pass test
    pytest.fail("File does not contain TOSA dump!")


"""Tests trigging the exception printout from the ArmTester's run and compare function."""


@common.parametrize("test_data", Linear.inputs)
def test_numerical_diff_print_tosa_INT(test_data: input_t1):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineINT[input_t1](
        Linear(),
        test_data,
        aten_ops,
        exir_ops,
        custom_path="diff_print_test",
    )
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.run()
    tester = pipeline.tester
    # We expect an assertion error here. Any other issues will cause the
    # test to fail. Likewise the test will fail if the assertion error is
    # not present.
    try:
        # Tolerate 0 difference => we want to trigger a numerical diff
        tester.run_method_and_compare_outputs(
            stage=StageType.INITIAL_MODEL, atol=0, rtol=0, qtol=0
        )
    except AssertionError:
        pass  # Implicit pass test
    else:
        pytest.fail()


@common.parametrize("test_data", Linear.inputs)
def test_dump_ops_and_dtypes_tosa_INT(test_data: input_t1):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineINT[input_t1](Linear(), test_data, aten_ops, exir_ops)
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.add_stage_after("quantize", pipeline.tester.dump_dtype_distribution)
    pipeline.add_stage_after("quantize", pipeline.tester.dump_operator_distribution)
    pipeline.add_stage_after("export", pipeline.tester.dump_dtype_distribution)
    pipeline.add_stage_after("export", pipeline.tester.dump_operator_distribution)
    pipeline.add_stage_after(
        "to_edge_transform_and_lower", pipeline.tester.dump_dtype_distribution
    )
    pipeline.add_stage_after(
        "to_edge_transform_and_lower", pipeline.tester.dump_operator_distribution
    )
    pipeline.run()
    # Just test that there are no execptions.


@common.parametrize("test_data", Linear.inputs)
def test_dump_ops_and_dtypes_parseable_tosa_INT(test_data: input_t1):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineINT[input_t1](Linear(), test_data, aten_ops, exir_ops)
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.add_stage_after("quantize", pipeline.tester.dump_dtype_distribution, False)
    pipeline.add_stage_after(
        "quantize", pipeline.tester.dump_operator_distribution, False
    )
    pipeline.add_stage_after("export", pipeline.tester.dump_dtype_distribution, False)
    pipeline.add_stage_after(
        "export", pipeline.tester.dump_operator_distribution, False
    )
    pipeline.add_stage_after(
        "to_edge_transform_and_lower", pipeline.tester.dump_dtype_distribution, False
    )
    pipeline.add_stage_after(
        "to_edge_transform_and_lower", pipeline.tester.dump_operator_distribution, False
    )
    pipeline.run()
    # Just test that there are no execptions.


"""Tests the collation of TOSA tests through setting the environment variable TOSA_TESTCASE_BASE_PATH."""


@common.parametrize("test_data", Linear.inputs)
def test_collate_tests_tosa_INT(test_data: input_t1):
    # Set the environment variable to trigger the collation of TOSA tests
    os.environ["TOSA_TESTCASES_BASE_PATH"] = "test_collate_tosa_tests"
    # Clear out the directory
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineINT[input_t1](Linear(), test_data, aten_ops, exir_ops)
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.run()

    test_collate_dir = (
        "test_collate_tosa_tests/tosa-int/test_collate_tests_tosa_INT[randn]"
    )
    # test that the output directory is created and contains the expected files
    assert os.path.exists(test_collate_dir)
    found_file = False
    for file in os.listdir(test_collate_dir):
        file_name_prefix = "TOSA-1.0+INT"
        found_file |= file.endswith(
            (f"{file_name_prefix}.json", f"{file_name_prefix}.tosa")
        )
    assert found_file

    os.environ.pop("TOSA_TESTCASES_BASE_PATH")
    shutil.rmtree("test_collate_tosa_tests", ignore_errors=True)


def _tosa_json_compile_spec(tmp_path: Path):
    spec = common.get_tosa_compile_spec("TOSA-1.0+FP", str(tmp_path))
    return spec.dump_debug_info(ArmCompileSpec.DebugMode.JSON)


@pytest.mark.parametrize(
    "legacy_api", [False, True], ids=["edge-manager", "to-backend"]
)
def test_tosa_debug_json_per_partition(tmp_path, legacy_api):
    class SplitModel(torch.nn.Module):
        def forward(self, x):
            return x.sin().sigmoid().exp()

    spec = _tosa_json_compile_spec(tmp_path)
    host_op = exir_ops.edge.aten.sigmoid.default
    partitioner = TOSAPartitioner(spec, additional_checks=[DontPartition(host_op)])
    # Reusing a previous single-partition dump must clear its legacy alias.
    (tmp_path / "debug.json").write_text("[]")
    program = torch.export.export(SplitModel(), (torch.ones(4),))
    if legacy_api:
        lowered = to_backend(to_edge(program).exported_program(), partitioner)
    else:
        lowered = to_edge_transform_and_lower(
            program, partitioner=[partitioner]
        ).exported_program()
    assert any(n.target == host_op for n in lowered.graph.nodes)

    binaries = list(tmp_path.glob("*.tosa"))
    assert len(binaries) == 2
    seen = []
    for binary in binaries:
        sidecar = binary.with_suffix(".debug.json")
        events = json.loads(sidecar.read_text())
        (event,) = events
        ops = dbg_tosa_fb_to_json(binary.read_bytes())["regions"][0]["blocks"][0][
            "operators"
        ]
        (op,) = ops
        opcode = op["op"]
        assert event["aten_info"]["operator_name"] == f"tosa.{opcode}.default"
        assert event["tosa_info"]["operator_id"] == int(getattr(ts.Op, opcode))
        seen.append(opcode)
    assert sorted(seen) == ["EXP", "SIN"]
    assert not (tmp_path / "debug.json").exists()


@pytest.mark.parametrize(
    "legacy_api", [False, True], ids=["edge-manager", "to-backend"]
)
@pytest.mark.parametrize("delegate_cond", [False, True], ids=["host-cond", "tosa-cond"])
def test_tosa_debug_json_control_flow(tmp_path, legacy_api, delegate_cond):
    """Only a conditional left on the host produces separate branch
    delegates.
    """

    class Conditional(torch.nn.Module):
        def forward(self, x):
            return torch.cond(x.sum() > 0, lambda t: t.sin(), lambda t: t.cos(), [x])

    profile = "TOSA-1.0+FP+cf" if delegate_cond else "TOSA-1.0+FP"
    spec = common.get_tosa_compile_spec(profile, str(tmp_path))
    partitioner = TOSAPartitioner(spec.dump_debug_info(ArmCompileSpec.DebugMode.JSON))
    program = torch.export.export(Conditional(), (torch.ones(4),))
    if legacy_api:
        to_backend(to_edge(program).exported_program(), partitioner)
    else:
        to_edge_transform_and_lower(program, partitioner=[partitioner])

    binaries = list(tmp_path.glob("*.tosa"))
    assert len(binaries) == (1 if delegate_cond else 3)
    for binary in binaries:
        assert json.loads(binary.with_suffix(".debug.json").read_text())
    alias = tmp_path / "debug.json"
    if delegate_cond:
        assert alias.read_bytes() == binaries[0].with_suffix(".debug.json").read_bytes()
    else:
        assert not alias.exists()


def test_tosa_debug_json_per_method(tmp_path):
    spec = _tosa_json_compile_spec(tmp_path)
    inputs = (torch.ones(4),)
    programs = {
        "encode": torch.export.export(torch.nn.ReLU(), inputs),
        "decode": torch.export.export(torch.nn.Sigmoid(), inputs),
    }
    to_edge_transform_and_lower(programs, partitioner=[TOSAPartitioner(spec)])

    assert not (tmp_path / "debug.json").exists()
    for method, opcode in (("encode", "CLAMP"), ("decode", "SIGMOID")):
        (binary,) = tmp_path.glob(f"output.{method}.tag0_*.tosa")
        events = json.loads(binary.with_suffix(".debug.json").read_text())
        assert [e["aten_info"]["operator_name"] for e in events] == [
            f"tosa.{opcode}.default"
        ]


@pytest.mark.parametrize("backend", [VgfBackend, EthosUBackend])
def test_tosa_debug_json_composed_backend(tmp_path, monkeypatch, backend):
    """Check method names through both hardware backends without a hardware
    compiler.
    """
    spec: ArmCompileSpec
    compiled: bytes | VelaCompileResult
    if backend is VgfBackend:
        spec = VgfCompileSpec()
        compiled = b"vgf"
    else:
        spec = EthosUCompileSpec("ethos-u85-256")
        compiled = VelaCompileResult(processed_bytes=b"ethosu", scratch_size=0)
    monkeypatch.setattr(backend, "_compile_tosa_flatbuffer", lambda *args: compiled)

    class Abs(torch.nn.Module):
        def forward(self, x):
            return x.abs()

    spec.dump_intermediate_artifacts_to(str(tmp_path))
    spec.dump_debug_info(ArmCompileSpec.DebugMode.JSON)
    programs = {}
    for method in ("encode", "decode"):
        exported = torch.export.export(Abs(), (torch.ones(4, dtype=torch.int32),))
        program = to_edge(exported).exported_program()
        for node in program.graph.nodes:
            if node.op == "call_function":
                node.meta["delegation_tag"] = "tag0"
        programs[method] = [program]
    backend.preprocess_multimethod(
        programs, {method: [spec._to_list()] for method in programs}
    )
    for method in programs:
        (binary,) = tmp_path.glob(f"output.{method}.tag0_*.tosa")
        (event,) = json.loads(binary.with_suffix(".debug.json").read_text())
        assert event["aten_info"]["operator_name"] == "tosa.ABS.default"
    assert not (tmp_path / "debug.json").exists()


def test_tosa_debug_json_untagged_partitions(tmp_path):
    class Unary(torch.nn.Module):
        def __init__(self, op):
            super().__init__()
            self.op = op

        def forward(self, x):
            return self.op(x)

    specs = _tosa_json_compile_spec(tmp_path)._to_list()
    programs = [
        to_edge(torch.export.export(Unary(op), (torch.ones(4),))).exported_program()
        for op in (torch.sin, torch.exp)
    ]
    TOSABackend.preprocess_multimethod(
        {"forward": programs}, {"forward": [specs, specs]}
    )
    for index, opcode in enumerate(("SIN", "EXP")):
        (binary,) = tmp_path.glob(f"output_partition.{index}_*.tosa")
        (event,) = json.loads(binary.with_suffix(".debug.json").read_text())
        assert event["aten_info"]["operator_name"] == f"tosa.{opcode}.default"


@pytest.mark.parametrize(
    "mode_names",
    [(), ("PASS_HTML",), ("PASS_TEXT",), ("PASS_HTML", "PASS_TEXT")],
    ids=["disabled", "html", "text", "html_and_text"],
)
def test_pass_debug_artifacts_tosa_FP(tmp_path, mode_names):
    pipeline = TosaPipelineFP[input_t2](
        AddModel(),
        (torch.randn(2, 3), torch.randn(2, 3)),
        aten_op="torch.ops.aten.add.Tensor",
        run_on_tosa_ref_model=False,
        custom_path=str(tmp_path),
    )
    modes = [ArmCompileSpec.DebugMode[name] for name in mode_names]
    pipeline.tester.compile_spec.dump_debug_info(modes)
    pipeline.run()

    debug_root = tmp_path / "pass_debug"
    if not mode_names:
        assert not debug_root.exists()
        return

    output_dirs = list(debug_root.iterdir())
    assert output_dirs
    for output_dir in output_dirs:
        html_files = list(output_dir.glob("*.html"))
        text_files = list(output_dir.glob("[0-9]*_*.txt"))
        assert bool(html_files) == ("PASS_HTML" in mode_names)
        assert bool(text_files) == ("PASS_TEXT" in mode_names)
        assert (output_dir / "initial_graph.txt").is_file() == (
            "PASS_TEXT" in mode_names
        )
        assert all(path.stat().st_size > 0 for path in html_files + text_files)


@common.parametrize("test_data", Linear.inputs)
@pytest.mark.parametrize(
    "debug_mode",
    [ArmCompileSpec.DebugMode.JSON, [ArmCompileSpec.DebugMode.JSON]],
    ids=["single", "list"],
)
def test_dump_tosa_debug_json_tosa_INT(test_data: input_t1, debug_mode):
    with tempfile.TemporaryDirectory() as tmpdir:
        aten_ops: list[str] = []
        exir_ops: list[str] = []
        pipeline = TosaPipelineINT[input_t1](
            module=Linear(),
            test_data=test_data,
            aten_op=aten_ops,
            exir_op=exir_ops,
            custom_path=tmpdir,
        ).dump_debug_info(debug_mode)

        pipeline.pop_stage("run_method_and_compare_outputs")
        pipeline.run()

        json_output_path = Path(tmpdir) / "debug.json"

        # The file should exist
        assert json_output_path.exists()

        # Check the file is valid JSON and can be loaded
        with json_output_path.open("r") as file:
            try:
                data = json.load(file)

                # Check it's not empty
                assert data
                (binary,) = Path(tmpdir).glob("*.tosa")
                assert json.loads(binary.with_suffix(".debug.json").read_text()) == data
            except json.JSONDecodeError:
                pytest.fail("Failed to load debug JSON file")


@common.parametrize("test_data", Linear.inputs)
@pytest.mark.parametrize(
    "debug_mode",
    [ArmCompileSpec.DebugMode.TOSA, [ArmCompileSpec.DebugMode.TOSA]],
    ids=["single", "list"],
)
def test_dump_tosa_debug_tosa_FP(test_data: input_t1, debug_mode):
    output_dir = "test_dump_tosa_debug"

    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineFP[input_t1](
        module=Linear(),
        test_data=test_data,
        use_to_edge_transform_and_lower=True,
        aten_op=aten_ops,
        exir_op=exir_ops,
        custom_path=output_dir,
    ).dump_debug_info(debug_mode)

    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.run()

    output_path = Path(output_dir)
    json_output_path = output_path / "debug.json"

    # A JSON file should not be created when TOSA mode used
    assert not json_output_path.exists()
    assert not list(output_path.glob("*.debug.json"))

    # At least one TOSA file should exist
    tosa_files = list(output_path.glob("*.tosa"))
    assert len(tosa_files) > 0

    tosa_file = tosa_files[0]
    with tosa_file.open("rb") as f:
        tosa_json = dbg_tosa_fb_to_json(f.read())

    # Check all non-empty JSON strings are valid
    ops = tosa_json["regions"][0]["blocks"][0]["operators"]
    for op in ops:
        if op["location"]["text"]:
            try:
                json.loads(op["location"]["text"])
            except json.JSONDecodeError:
                pytest.fail("Failed to load debug JSON string")

    shutil.rmtree(output_dir, ignore_errors=True)


@common.parametrize("test_data", Linear.inputs)
def test_dump_tosa_ops_tosa_INT(capsys, test_data: input_t1):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = TosaPipelineINT[input_t1](Linear(), test_data, aten_ops, exir_ops)
    pipeline.pop_stage("run_method_and_compare_outputs")
    pipeline.dump_operator_distribution("to_edge_transform_and_lower")
    pipeline.run()
    assert "TOSA operators:" in capsys.readouterr().out


class Add(torch.nn.Module):
    inputs = {
        "ones": (torch.ones(5),),
    }

    def forward(self, x):
        return x + x


@common.parametrize("test_data", Add.inputs)
@common.XfailIfNoCorstone300
def test_fail_dump_ops_u55_INT(capsys, test_data: input_t1):
    aten_ops: list[str] = []
    exir_ops: list[str] = []
    pipeline = EthosU55PipelineINT[input_t1](
        Add(), test_data, aten_ops, exir_ops, use_to_edge_transform_and_lower=True
    )
    pipeline.dump_operator_distribution("to_edge_transform_and_lower")
    error_msg = "Can not get operator distribution for Vela command stream."
    with pytest.raises(NotImplementedError, match=error_msg):
        pipeline.run()


def _is_rescale_op(op: dict) -> bool:
    return op.get("op") == "RESCALE" or op.get("opcode") == "RESCALE"


@common.SkipIfNoModelConverter
def test_vgf_rescale_tosa_debug_location_is_not_empty():
    # Repro test for a bug with debug loc for RESCALE
    with tempfile.TemporaryDirectory() as tmpdir:
        pipeline = VgfPipeline[input_t2](
            module=AddModel(),
            test_data=(torch.ones(5), 2 * torch.ones(5)),
            aten_op="torch.ops.aten.add.Tensor",
            exir_op="executorch_exir_dialects_edge__ops_aten_add_Tensor",
            run_on_vulkan_runtime=False,
            vgf_compiler_flags="--emit-debug-info",
            symmetric_io_quantization=True,
            custom_path=tmpdir,
            tosa_spec="TOSA-1.0+INT",
        ).dump_debug_info([ArmCompileSpec.DebugMode.TOSA])

        pipeline.run()

        tosa_files = list(Path(tmpdir).glob("*.tosa"))
        assert tosa_files, "Expected VGF lowering to dump a TOSA artifact"

        rescale_ops = []
        for tosa_file in tosa_files:
            with tosa_file.open("rb") as f:
                tosa_json = dbg_tosa_fb_to_json(f.read())

            ops = tosa_json["regions"][0]["blocks"][0]["operators"]
            rescale_ops.extend([op for op in ops if _is_rescale_op(op)])

        assert (
            rescale_ops
        ), "Expected the quantized AddModel repro to emit TOSA RESCALE ops"

        for op in rescale_ops:
            location_text = op["location"]["text"]
            assert location_text, f"RESCALE op has empty debug location: {op}"
            json.loads(location_text)
