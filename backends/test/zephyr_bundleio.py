# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Opt-in execution through the standalone Zephyr BundleIO sample."""

import os
import runpy
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest


def read_outputs(descriptors, capture):
    """Restore captured tensors to their logical dimension order."""
    import torch
    from executorch.exir.tensor import get_scalar_type

    outputs = []
    for index, descriptor in enumerate(descriptors):
        dtype = get_scalar_type(descriptor["scalar_type"])
        shape, order = descriptor["shape"], descriptor["dim_order"]
        data = (capture / f"output-{index}.bin").read_bytes()
        if len(data) != descriptor["nbytes"]:
            raise ValueError("Truncated captured output")
        tensor = (
            torch.frombuffer(bytearray(data), dtype=dtype)
            if data
            else torch.empty(0, dtype=dtype)
        ).reshape([shape[dim] for dim in order])
        outputs.append(
            tensor.permute([order.index(dim) for dim in range(len(shape))]).contiguous()
        )
    return outputs


@dataclass
class Runner:
    """Adapt test programs to the sample without owning board-specific setup."""

    session: object
    output_dir: Path
    timer: tuple | None = None

    @contextmanager
    def setup_time(self):
        """Exclude firmware preparation from the current test's timeout."""
        timer = self.timer
        if timer is not None:
            item, settings, deadline = timer
            remaining = max(0.001, deadline - time.monotonic())
            item.config.hook.pytest_timeout_cancel_timer(item=item)
        try:
            yield
        finally:
            if timer is not None:
                item.config.hook.pytest_timeout_set_timer(
                    item=item, settings=settings._replace(timeout=remaining)
                )

    def run(self, program, inputs, target, timeout):
        """Bundle test inputs and return tensors for the existing comparisons.

        The target must be the exact firmware target used to compile the program.
        """
        with self.setup_time():
            self.session.prepare(target)

        from executorch.devtools.bundled_program.config import (
            MethodTestCase,
            MethodTestSuite,
        )
        from executorch.devtools.bundled_program.core import BundledProgram
        from executorch.devtools.bundled_program.serialize import (
            serialize_from_bundled_program_to_flatbuffer,
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=self.output_dir))
        (run_dir / "test.txt").write_text(
            os.environ.get("PYTEST_CURRENT_TEST", "") + "\n"
        )
        bundle = BundledProgram(
            program, [MethodTestSuite("forward", [MethodTestCase(inputs)])]
        )
        bundle_path = run_dir / "program.bpte"
        bundle_path.write_bytes(serialize_from_bundled_program_to_flatbuffer(bundle))
        capture = run_dir / "capture"
        try:
            result = self.session.run(
                bundle_path, target, capture, timeout=timeout, verify=False
            )
            if not result["success"]:
                raise RuntimeError(f"Firmware error 0x{result['error']:x}")
            outputs = read_outputs(result["outputs"], capture)
            expected = len(program.executorch_program.execution_plan[0].outputs)
            if len(outputs) != expected:
                raise ValueError(
                    f"Expected {expected} outputs, received {len(outputs)}"
                )
            return outputs
        except Exception as error:
            raise RuntimeError(
                f"BundleIO execution failed; captures: {run_dir}"
            ) from error


runner: Runner | None = None


def supports_target(target: str) -> bool:
    return runner is not None and target in runner.session.profile["targets"]


def runner_for(target: str | None) -> Runner | None:
    """Skip unsupported board runs without affecting host-only tests."""
    if runner is None or target is None:
        return None
    if not supports_target(target):
        pytest.skip(f"Board {runner.session.board} does not support {target}")
    return runner


def pytest_addoption(parser):
    group = parser.getgroup("Zephyr BundleIO sample")
    group.addoption(
        "--zephyr-bundleio",
        metavar="BOARD",
        help="Execute using zephyr/samples/bundleio and a Zephyr board target or unambiguous short name",
    )
    group.addoption(
        "--zephyr-build-root", type=Path, help="Persistent sample firmware cache"
    )
    group.addoption(
        "--zephyr-output",
        type=Path,
        help="Capture directory (default: a new temporary directory)",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    global runner
    runner = None
    board = config.getoption("zephyr_bundleio", None)
    build_root = config.getoption("zephyr_build_root", None)
    output = config.getoption("zephyr_output", None)
    if board is None:
        if build_root or output:
            raise pytest.UsageError(
                "--zephyr-build-root/--zephyr-output require --zephyr-bundleio"
            )
        return
    if config.getoption("numprocesses", 0):
        raise pytest.UsageError("BundleIO shares one target: use -n 0")
    sample_path = Path(__file__).resolve().parents[2] / "zephyr/samples/bundleio/run.py"
    if not sample_path.is_file():
        raise pytest.UsageError(
            "--zephyr-bundleio requires a source checkout with "
            "zephyr/samples/bundleio/run.py"
        )
    sample = runpy.run_path(str(sample_path))
    try:
        session = sample["Session"](board, build_root)
    except ValueError as error:
        raise pytest.UsageError(str(error)) from error
    output_dir = output or tempfile.mkdtemp(prefix="executorch-bundleio-")
    runner = Runner(session, Path(output_dir).resolve())


def pytest_report_header(config):
    if runner is not None:
        return f"Zephyr BundleIO: {runner.session.board}; builds: {runner.session.build_root}; captures: {runner.output_dir}"


@pytest.hookimpl(hookwrapper=True, optionalhook=True)
def pytest_timeout_set_timer(item, settings):
    if runner is not None:
        runner.timer = (item, settings, time.monotonic() + settings.timeout)
    yield


@pytest.hookimpl(hookwrapper=True, optionalhook=True)
def pytest_timeout_cancel_timer(item):
    if runner is not None:
        runner.timer = None
    yield


def pytest_unconfigure(config):
    global runner
    runner = None
