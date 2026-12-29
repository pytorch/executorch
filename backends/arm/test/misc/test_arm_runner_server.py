# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import select
import shutil
import struct
import subprocess  # nosec B404 - fixed shader compiler invocation
import sys
import time
from pathlib import Path

import pytest
import torch
from executorch.backends.arm.test.runner_utils import get_elf_path
from executorch.exir import to_edge


class _Add(torch.nn.Module):
    def forward(self, x, y):
        return x + y


def _read_until(proc: subprocess.Popen[bytes], marker: bytes, timeout: int) -> bytes:
    assert proc.stdout is not None
    output = bytearray()
    deadline = time.monotonic() + timeout
    while marker not in output and time.monotonic() < deadline:
        readable, _, _ = select.select([proc.stdout], [], [], 1)
        if readable:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            output.extend(chunk)
        elif proc.poll() is not None:
            break
    assert marker in output, output.decode(errors="replace")
    return bytes(output)


@pytest.mark.parametrize(
    "model_first", [True, False], ids=["model-first", "inputs-first"]
)
@pytest.mark.parametrize("bad_size", [3, 2048], ids=["short-read", "trailing-data"])
def test_server_reload_preserves_model_and_rejects_resized_input(
    tmp_path: Path, model_first: bool, bad_size: int
) -> None:
    """Keep the external model intact and fail before using resized inputs."""
    # The macOS FVP Docker wrapper does not forward stdin to the server.
    if sys.platform == "darwin":
        pytest.skip("Native interactive FVP required; macOS wrapper closes stdin")
    fvp = shutil.which("FVP_Corstone_SSE-300_Ethos-U55")
    if fvp is None:
        pytest.skip("Corstone-300 FVP is unavailable")
    try:
        runner = get_elf_path("corstone-300", use_portable_ops=True)
    except FileNotFoundError:
        pytest.skip("Portable-ops Corstone-300 runner is unavailable")

    example = (torch.zeros(1), torch.zeros(1))
    program = to_edge(torch.export.export(_Add().eval(), example)).to_executorch()
    (tmp_path / "program.pte").write_bytes(program.buffer)
    inputs = [tmp_path / "i0.bin", tmp_path / "i1.bin"]
    for index, path in enumerate(inputs):
        path.write_bytes(struct.pack("<f", float(index + 1)))

    model_args = ["-m", "program.pte"]
    input_args = ["-i", "i0.bin", "-i", "i1.bin"]
    runner_args = (
        model_args + input_args if model_first else input_args + model_args
    ) + ["-o", "out", "--server_mode", "true"]
    cmd_line = "executor_runner " + " ".join(runner_args)
    command = [
        fvp,
        "-C",
        "ethosu.num_macs=128",
        "-C",
        "mps3_board.visualisation.disable-visualisation=1",
        "-C",
        "mps3_board.telnetterminal0.start_telnet=0",
        "-C",
        "mps3_board.uart0.out_file='-'",
        "-C",
        "cpu0.semihosting-enable=1",
        "-C",
        "cpu0.semihosting-stack_base=0",
        "-C",
        "cpu0.semihosting-heap_limit=0",
        "-C",
        f"cpu0.semihosting-cwd={tmp_path}",
        "-C",
        "ethosu.extra_args='--fast'",
        "-C",
        f"cpu0.semihosting-cmd_line='{cmd_line}'",
        "-a",
        runner,
        "--timelimit",
        "90",
    ]
    proc = subprocess.Popen(  # nosec B603
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        assert proc.stdin is not None
        for count, expected in enumerate((3.0, 7.0)):
            if count:
                for index, path in enumerate(inputs):
                    path.write_bytes(struct.pack("<f", float(index + 3)))
            proc.stdin.write(b"go\n")
            proc.stdin.flush()
            _read_until(proc, f"SERVER_INFERENCE_DONE {count}".encode(), 45)
            actual = struct.unpack("<f", (tmp_path / "out-0.bin").read_bytes())[0]
            assert actual == expected

        bad_input = inputs[0] if model_first else inputs[1]
        bad_input.write_bytes(bytes(bad_size))
        remaining, _ = proc.communicate(input=b"go\n", timeout=45)
        output = remaining.decode(errors="replace")
        assert f"Input file {bad_input.name} changed size" in output, output
        assert "Hard fault" not in output, output
        assert "SERVER_INFERENCE_DONE 2" not in output, output
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
