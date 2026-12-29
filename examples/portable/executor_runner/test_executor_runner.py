# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import struct
import subprocess  # nosec B404
from pathlib import Path

import pytest
import torch
from executorch.devtools.etdump.serialize import deserialize_from_etdump_flatcc
from executorch.exir import ExecutorchBackendConfig, to_edge
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass


@pytest.mark.parametrize("server_mode", [False, True])
def test_etdump_records_all_executions(tmp_path, server_mode):
    runner = os.environ.get("EXECUTORCH_TEST_EXECUTOR_RUNNER")
    if not runner:
        pytest.skip("Set EXECUTORCH_TEST_EXECUTOR_RUNNER to a tracing-enabled runner")

    class Model(torch.nn.Module):
        def forward(self, value):
            return value + 1

    program = to_edge(torch.export.export(Model(), (torch.ones(1),))).to_executorch()
    model_path = tmp_path / "model.pte"
    model_path.write_bytes(program.buffer)
    trace_path = tmp_path / "model.etdump"
    command = [
        runner,
        f"--model_path={model_path}",
        f"--output_file={tmp_path / 'output'}",
        f"--etdump_path={trace_path}",
    ]
    if server_mode:
        command.append("--server_mode")
    result = subprocess.run(  # nosec B603
        command,
        input="\n\n" if server_mode else "",
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    trace = deserialize_from_etdump_flatcc(trace_path.read_bytes())
    executions = [
        event.profile_event
        for block in trace.run_data
        for event in block.events or []
        if event.profile_event and event.profile_event.name == "Method::execute"
    ]
    assert len(executions) == (2 if server_mode else 1)
    assert all(event.end_time >= event.start_time for event in executions)


@pytest.fixture(scope="module")
def runner():
    executable = os.environ.get("EXECUTORCH_EXECUTOR_RUNNER")
    if not executable:
        pytest.skip("Set EXECUTORCH_EXECUTOR_RUNNER to a matching runner build")
    path = Path(executable).resolve()
    assert path.is_file(), f"executor_runner does not exist: {path}"
    return path


@pytest.fixture(scope="module")
def model_path(tmp_path_factory, runner):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("cache", torch.zeros(1))

        def forward(self, tokens):
            self.cache.add_(tokens.sum())
            return self.cache.clone()

    model = Model().eval()
    programs = {
        "prefill": torch.export.export(model, (torch.ones(1, 4),)),
        "forward": torch.export.export(model, (torch.ones(1, 1),)),
    }
    edge = to_edge(programs)
    edge.transform([InitializedMutableBufferPass(["cache"])])
    program = edge.to_executorch(
        ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(share_mutable_buffers=True)
        )
    )
    path = tmp_path_factory.mktemp("executor_runner") / "shared_state.pte"
    path.write_bytes(program.buffer)
    return path


@pytest.mark.parametrize("method,expected", [("forward", 1.0), ("prefill", 4.0)])
def test_single_execution_selects_method(
    runner, model_path, tmp_path, method, expected
):
    output = tmp_path / "output"
    result = subprocess.run(
        [
            str(runner),
            f"--model_path={model_path}",
            f"--method_name={method}",
            f"--output_file={output}",
        ],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert struct.unpack("f", output.with_name("output-0.bin").read_bytes()) == (
        expected,
    )


@pytest.mark.parametrize(
    "commands,methods,input_shapes,expected",
    [
        ("prefill\nforward\nforward\n", "prefill,forward", None, 6.0),
        ("forward\n", "prefill,forward", None, 1.0),
        ("prefill\nprefill\nforward\n", "prefill,forward", None, 9.0),
        ("prefill\nforward\n", "forward,prefill", None, 5.0),
        ("\n", None, None, 1.0),
        ("legacy trigger\n\n", None, None, 2.0),
        ("prefill\n", "prefill,forward", "1x4", 4.0),
    ],
)
def test_server_methods_share_state(
    runner, model_path, tmp_path, commands, methods, input_shapes, expected
):
    output = tmp_path / "output"
    args = [
        str(runner),
        f"--model_path={model_path}",
        "--server_mode",
        f"--output_file={output}",
    ]
    if methods:
        args.append(f"--server_methods={methods}")
    else:
        args.append("--method_name=forward")
    if input_shapes:
        args.append(f"--input_shapes={input_shapes}")
    result = subprocess.run(
        args, input=commands, text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (result.stdout + result.stderr).count("SERVER MODE DONE") == commands.count(
        "\n"
    )
    assert struct.unpack("f", output.with_name("output-0.bin").read_bytes()) == (
        expected,
    )


@pytest.mark.parametrize("command", ["missing", "", "go", "go prefill"])
def test_server_rejects_unknown_method(runner, model_path, tmp_path, command):
    result = subprocess.run(
        [
            str(runner),
            f"--model_path={model_path}",
            "--server_mode",
            "--server_methods=prefill,forward",
            f"--output_file={tmp_path / 'output'}",
        ],
        input=command + "\n",
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert f"Server method '{command}' was not loaded" in result.stdout + result.stderr


@pytest.mark.parametrize(
    "flags,error",
    [
        (
            ["--server_methods=prefill,forward"],
            "--server_methods requires --server_mode",
        ),
        (
            [
                "--server_mode",
                "--server_methods=prefill,forward",
                "--method_name=forward",
            ],
            "--server_methods cannot be combined with --method_name",
        ),
        (
            ["--server_mode", "--server_methods=forward"],
            "--server_methods requires at least two distinct methods",
        ),
        (
            ["--server_mode", "--server_methods=prefill,prefill"],
            "--server_methods contains duplicate method 'prefill'",
        ),
        (
            ["--server_mode", "--server_methods=prefill,,forward"],
            "--server_methods contains an empty name",
        ),
        (
            ["--server_mode", "--server_methods=prefill,forward,"],
            "--server_methods contains an empty name",
        ),
    ],
)
def test_server_rejects_invalid_method_flags(
    runner, model_path, tmp_path, flags, error
):
    result = subprocess.run(
        [
            str(runner),
            f"--model_path={model_path}",
            f"--output_file={tmp_path / 'output'}",
            *flags,
        ],
        input="",
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert error in result.stdout + result.stderr
