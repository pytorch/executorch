# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import collections
import itertools
import json
import logging
import os
import random
import re
import select
import socket
import subprocess
import tempfile
import time
import traceback
import xml.etree.ElementTree as et
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest
import torch

from executorch import exir
from executorch.backends.qualcomm.export_utils import (
    convert_pt2e,
    Device,
    generate_inputs,
    get_qnn_context_binary_alignment,
    prepare_pt2e,
    QnnConfig,
    QnnExecuTorchBackendType,
    QnnQuantizer,
    setup_common_args_and_variables,
    to_edge_transform_and_lower_to_qnn,
)
from executorch.backends.qualcomm.serialization.qc_schema import (
    _soc_info_table,
    HtpArch,
    LpaiHardwareVersion,
    QcomChipset,
)
from executorch.examples.qualcomm.utils import make_output_dir
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.exir.program import ExecutorchProgramManager
from torchao.quantization.utils import compute_error


# test framework definitions
EXPECT_NOT_ANNOTATED = "expect to be annotated"
EXPECT_NOT_FULLY_DELEGATED = "expect to be fully delegated"
EXPECT_OUTPUT_CLOSE = "expect outputs to be closed\n"
EXPECT_OUTPUT_MATCH = "expect number of outputs to be matched"
TOTAL_TEST_COUNT = "total_test_count"
TARGET_SOC_MODEL = "target_soc_model"
TARGET_BACKEND = "target_backend"

# et framework messages
EXCEPTION_EXIR_PROGRAM = "exir/program"
EXCEPTION_FROM_PASSES = "backends/qualcomm/_passes"
EXCEPTION_FROM_PREPROCESS = "backends/qualcomm/qnn_preprocess"


def check_exception(msg):
    def _check(msg, _: Exception):
        return msg in traceback.format_exc()

    return partial(_check, msg)


# extend this to tests that are agnostic across SoCs.
@dataclass
class Property:
    soc_model: str = "SM8850"


def default_property():
    return Property()


class Metrics(ABC):
    @abstractmethod
    def __init__(self):
        pass

    def __enter__(self):
        torch.set_printoptions(threshold=20)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        torch.set_printoptions(threshold=1000)
        return exc_type is None

    def _check_bool(
        self,
        device_output: torch.Tensor,
        ref_output: torch.Tensor,
    ):
        device = device_output.to(torch.bool)
        ref = ref_output.to(torch.bool)
        device, ref = torch.broadcast_tensors(device, ref)
        assert torch.equal(device, ref), (
            f"{EXPECT_OUTPUT_CLOSE}"
            f"\toutput tensor shape: {device_output.shape}, dtype: {device_output.dtype}\n"
            f"\treference tensor shape: {ref_output.shape}, dtype: {ref_output.dtype}\n"
            f"\tmismatch count: {torch.count_nonzero(device ^ ref).item()} / {device.numel()}\n",
        )

    @abstractmethod
    def assert_close(
        self,
        device_output: Tuple[torch.Tensor],
        ref_output: Tuple[torch.Tensor],
    ):
        pass


class Tolerance(Metrics):
    def __init__(self, rtol=1, atol=1e-1):
        self.rtol = rtol
        self.atol = atol

    def assert_close(
        self,
        device_output: Tuple[torch.Tensor],
        ref_output: Tuple[torch.Tensor],
    ):
        assert len(ref_output) == len(device_output), EXPECT_OUTPUT_MATCH
        for i in range(len(ref_output)):
            if (
                device_output[i].dtype == torch.bool
                or ref_output[i].dtype == torch.bool
            ):
                self._check_bool(device_output[i], ref_output[i])
            else:
                isclose = torch.isclose(
                    device_output[i],
                    ref_output[i],
                    atol=self.atol,
                    rtol=self.rtol,
                )
                if not isclose.all():
                    mismatch = ~isclose
                    idx = mismatch.nonzero(as_tuple=False)
                    ref_vals = ref_output[i][mismatch]
                    dev_vals = device_output[i][mismatch]
                    total = int(mismatch.sum())
                    limit = 20
                    lines = [
                        f"  index={tuple(idx[k].tolist())}  ref={ref_vals[k].item()}  device={dev_vals[k].item()}"
                        for k in range(min(total, limit))
                    ]
                    if total > limit:
                        lines.append(f"  ... ({total - limit} more)")
                    raise AssertionError(
                        f"{EXPECT_OUTPUT_CLOSE}"
                        f"mismatch count: {total} / {mismatch.numel()}\n"
                        + "\n".join(lines)
                    )


class Sqnr(Metrics):
    def __init__(self, threshold):
        self.threshold = threshold

    def assert_close(
        self,
        device_output: Tuple[torch.Tensor],
        ref_output: Tuple[torch.Tensor],
    ):
        assert len(ref_output) == len(device_output), EXPECT_OUTPUT_MATCH
        for i in range(len(ref_output)):
            if (
                device_output[i].dtype == torch.bool
                or ref_output[i].dtype == torch.bool
            ):
                self._check_bool(device_output[i], ref_output[i])
            else:
                assert (
                    compute_error(ref_output[i], device_output[i]) >= self.threshold
                ), (
                    f"{EXPECT_OUTPUT_CLOSE}"
                    f"ref_output:\n{ref_output[i]}\n\ndevice_output:\n{device_output[i]}"
                )


class CosineSimilarity(Metrics):
    def __init__(self, threshold):
        self.threshold = threshold

    def assert_close(
        self,
        device_output: Tuple[torch.Tensor],
        ref_output: Tuple[torch.Tensor],
    ):
        assert len(ref_output) == len(device_output), EXPECT_OUTPUT_MATCH
        for i in range(len(ref_output)):
            if (
                device_output[i].dtype == torch.bool
                or ref_output[i].dtype == torch.bool
            ):
                self._check_bool(device_output[i], ref_output[i])
            else:
                assert (
                    torch.nn.functional.cosine_similarity(
                        ref_output[i].flatten(), device_output[i].flatten(), dim=0
                    )
                    >= self.threshold
                ), (
                    f"{EXPECT_OUTPUT_CLOSE}"
                    f"ref_output:\n{ref_output[i]}\n\ndevice_output:\n{device_output[i]}"
                )


class SkipOutputCheck(Metrics):
    def __init__(self):
        pass

    def assert_close(self, device_output, ref_output):
        pass


@pytest.fixture(autouse=True, scope="session")
def global_setup(request):
    # make sure things are reproducible
    seed = 1126
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # suppress stream
    stream_fd = [1, 2]
    std_stream = [os.dup(fd) for fd in stream_fd]

    with open(os.devnull, "w") as devnull:
        if not any(
            request.config.getoption(option) for option in ["--verbose", "--pdb"]
        ):
            for fd in stream_fd:
                os.dup2(devnull.fileno(), fd)
        yield

    # restore stream
    for i, fd in enumerate(stream_fd):
        os.dup2(std_stream[i], fd)
        os.close(std_stream[i])


@contextmanager
def temp_attribute(obj, attr, new_value):
    current_attr = getattr(obj, attr, None)
    try:
        setattr(obj, attr, new_value)
        yield
    finally:
        (
            setattr(obj, attr, current_attr)
            if current_attr is not None
            else delattr(obj, attr)
        )


# No direct dependency between qnn_config and global_setup.
# Keep following dependency for better practice so global_setup is done first.
@pytest.fixture(autouse=True, scope="session")
def qnn_config(global_setup, request):
    # generate QnnConfig for on-device test
    config = None
    try:
        config = QnnConfig.load_config(
            request.config.option.config_file or request.config.option
        )
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.warning(
            f'invalid configuration detected, fall back to emulator workload:\n"{e}"'
        )
        config = QnnConfig(
            soc_model="unknown", build_folder="build-x86", enable_x86_64=True
        )

    return config


def _get_expected_output(
    module: torch.nn.Module,
    inputs: Tuple[torch.Tensor],
) -> None:
    with torch.no_grad():
        ref_outputs, outputs = [], module(*inputs)
        if isinstance(outputs, collections.OrderedDict):
            ref_outputs.append(outputs["out"].detach())
        elif isinstance(outputs, (list, tuple)):
            for output in outputs:
                ref_outputs.append(output.detach())
        else:
            ref_outputs.append(outputs.detach())

        return ref_outputs


class calibrate(object):
    def __init__(
        self,
        module: torch.nn.Module,
        inputs: List[Tuple[torch.Tensor]],
        quantizer: QnnQuantizer,
        dynamic_shapes=None,
    ):
        self.module = module
        self.inputs = inputs
        self.quantizer = quantizer
        self.dynamic_shapes = dynamic_shapes

    def __enter__(self):
        if self.quantizer is None:
            return self.module
        else:
            module = torch.export.export(
                self.module,
                self.inputs[0],
                dynamic_shapes=self.dynamic_shapes,
                strict=True,
            ).module()
            module = prepare_pt2e(model=module, quantizer=self.quantizer)
            for input in self.inputs:
                module(*input)
            return convert_pt2e(model=module)

    def __exit__(self, *_):
        pass


def read_raw_outputs(folder, ref_outputs):
    # Runner outputs are named output_<input>_<output>.raw; sort by the numbers
    # so output_0_10 comes after output_0_2.
    names = sorted(
        (f for f in os.listdir(folder) if f.endswith(".raw")),
        key=lambda f: [int(n) for n in re.findall(r"\d+", f)],
    )
    return [
        torch.from_numpy(
            np.fromfile(os.path.join(folder, name), dtype=ref.numpy().dtype)
        ).reshape(ref.shape)
        for name, ref in zip(names, ref_outputs)
    ]


def init_remote_env(func):
    initialized = False

    def wrapper(**kwargs):
        nonlocal initialized
        if not initialized:
            qnn_sdk = os.environ.get("QNN_SDK_ROOT", None)
            assert qnn_sdk, "QNN_SDK_ROOT was not found in environment variable"
            qnn_config = kwargs["qnn_config"]
            device_workspace = (
                f"{getattr(qnn_config, 'device_workspace', '')}_{qnn_config.backend}"
            )
            Device(
                qnn_config=qnn_config,
                pte_path=[],
                workspace=f"/data/local/tmp/{device_workspace}",
            ).push(
                init_env=True,
            )
            initialized = True
        return func(**kwargs)

    return wrapper


@init_remote_env
def invoke_remote(
    qnn_config: QnnConfig,
    executorch_prog: ExecutorchProgramManager,
    callback: callable,
    inputs: Tuple[torch.Tensor] = None,
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        pte_fname = f"{tmp_dir}/qnn_executorch_test.pte"
        device_workspace = (
            f"{getattr(qnn_config, 'device_workspace', '')}_{qnn_config.backend}"
        )
        with open(pte_fname, "wb") as file:
            executorch_prog.write_to_file(file)

        device = Device(
            qnn_config=qnn_config,
            pte_path=[pte_fname],
            workspace=f"/data/local/tmp/{device_workspace}",
        )
        device.push(inputs=[inputs] if inputs is not None else None)
        callback(device)


@init_remote_env
def verify_output_remote(
    module: torch.nn.Module,
    inputs: Tuple[torch.Tensor],
    executorch_prog: ExecutorchProgramManager,
    metrics: Metrics,
    qnn_config: QnnConfig,
    output_callback=None,
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        ref_outputs = _get_expected_output(module=module, inputs=inputs)
        output_dir = f"{tmp_dir}/outputs"
        device_outputs = []
        pte_fname = f"{tmp_dir}/qnn_executorch_test.pte"
        device_workspace = (
            f"{getattr(qnn_config, 'device_workspace', '')}_{qnn_config.backend}"
        )

        generate_inputs(tmp_dir, "input_list.txt", [inputs])
        make_output_dir(output_dir)
        with open(pte_fname, "wb") as file:
            executorch_prog.write_to_file(file)

        def post_process():
            device_outputs.extend(read_raw_outputs(output_dir, ref_outputs))

        device = Device(
            qnn_config=qnn_config,
            pte_path=[pte_fname],
            workspace=f"/data/local/tmp/{device_workspace}",
        )
        device.push(inputs=[inputs], init_env=False)
        device.bridge.rmdir(device.output_folder)
        device.execute(
            method_index=getattr(qnn_config, "method_index", 0),
            output_callback=output_callback,
        )
        device.pull(host_output_path=tmp_dir, callback=post_process)
        metrics.assert_close(device_output=device_outputs, ref_output=ref_outputs)


def verify_output_emulator(
    module: torch.nn.Module,
    inputs: Tuple[torch.Tensor],
    executorch_prog: ExecutorchProgramManager,
    metrics: Metrics,
    output_callback=None,
    **_: Any,
):
    with tempfile.TemporaryDirectory() as tmp_dir:
        ref_outputs = _get_expected_output(module=module, inputs=inputs)
        output_dir = f"{tmp_dir}/outputs"
        pte_fname = f"{tmp_dir}/qnn_executorch_test.pte"
        target = "x86_64-linux-clang"
        qnn_sdk = os.environ.get("QNN_SDK_ROOT", None)
        assert qnn_sdk, "QNN_SDK_ROOT was not found in environment variable"
        build_folder = os.path.join(os.getcwd(), "build-x86")

        generate_inputs(tmp_dir, "input_list.txt", [inputs])
        make_output_dir(output_dir)
        with open(pte_fname, "wb") as file:
            executorch_prog.write_to_file(file)

        cmd = [
            f"{build_folder}/examples/qualcomm/executor_runner/qnn_executor_runner",
            "--model_path",
            pte_fname,
            "--input_list_path",
            f"{tmp_dir}/input_list.txt",
            "--output_folder_path",
            output_dir,
        ]
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = f"{qnn_sdk}/lib/{target}/:{build_folder}/lib"
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=tmp_dir,
        )
        if output_callback:
            output_callback(proc)
        assert (
            proc.returncode == 0
        ), f"qnn_executorch_runner return {proc.returncode}, STDOUT=\n {proc.stdout}"

        device_outputs = read_raw_outputs(output_dir, ref_outputs)
        metrics.assert_close(device_output=device_outputs, ref_output=ref_outputs)


def export_and_verify(
    module: torch.nn.Module,
    inputs: Tuple[torch.Tensor],
    qnn_config: QnnConfig,
    quantizer: QnnQuantizer,
    compile_specs: List[Any],
    metrics: Metrics,
    output_callback=None,
):
    with calibrate(module, [inputs], quantizer) as exported_module:
        fake_tensors = (
            [
                node.meta["val"]
                for node in exported_module.graph.nodes
                if node.op == "call_function" and "val" in node.meta
            ]
            if quantizer
            else []
        )
        dtypes = set()
        for tensor in fake_tensors:
            if isinstance(tensor, (tuple, list)):
                dtypes.update([n.dtype for n in tensor])
            else:
                dtypes.add(tensor.dtype)

        if quantizer and {torch.float, torch.float32} & dtypes:
            nodes = {node.target for node in exported_module.graph.nodes}
            q_and_dq = {
                torch.ops.quantized_decomposed.quantize_per_tensor.default,
                torch.ops.quantized_decomposed.dequantize_per_tensor.default,
                torch.ops.quantized_decomposed.quantize_per_channel.default,
                torch.ops.quantized_decomposed.dequantize_per_channel.default,
                torch.ops.torchao.quantize_affine.default,
                torch.ops.torchao.dequantize_affine.default,
            }
            assert nodes.intersection(q_and_dq), EXPECT_NOT_ANNOTATED

    delegated_prog = to_edge_transform_and_lower_to_qnn(
        module=exported_module,
        inputs=inputs,
        compiler_specs=compile_specs,
    )
    executorch_prog = delegated_prog.to_executorch(
        exir.ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=not qnn_config.shared_buffer,
                alloc_graph_output=not qnn_config.shared_buffer,
            ),
            segment_alignment=get_qnn_context_binary_alignment(),
        )
    )
    execution_plan = executorch_prog.executorch_program.execution_plan[0]

    def validate():
        match qnn_config.backend:
            case QnnExecuTorchBackendType.kHtpBackend:
                return len(execution_plan.operators) == 0
            case QnnExecuTorchBackendType.kGpuBackend:
                return len(execution_plan.operators) == 0
            case QnnExecuTorchBackendType.kLpaiBackend:
                aten_op_names = {
                    op.name
                    for op in execution_plan.operators
                    if "quantize" not in op.name
                }
                return len(aten_op_names) == 0
            case _:
                return True

    assert all(
        [
            (
                len(execution_plan.delegates) == 1
                and execution_plan.delegates[0].id == "QnnBackend"
            ),
            validate(),
        ]
    ), EXPECT_NOT_FULLY_DELEGATED

    mode = "emulator" if qnn_config.enable_x86_64 else "remote"
    globals()[f"verify_output_{mode}"](
        module=module,
        inputs=inputs,
        executorch_prog=executorch_prog,
        metrics=metrics,
        qnn_config=qnn_config,
        output_callback=output_callback,
    )


def _get_htp_arch_from_path(path: Path) -> HtpArch | None:
    try:
        rework_index = path.parts.index("rework")
    except ValueError:
        return None

    if path.parts[rework_index + 1 : rework_index + 3] not in (
        ("htp", "e2e"),
        ("htp", "feature"),
        ("htp", "op"),
    ):
        return None

    for part in path.parts[rework_index + 3 :]:
        match = re.fullmatch(r"v(\d+)", part)
        if match is None:
            continue
        try:
            return HtpArch(int(match.group(1)))
        except ValueError as error:
            raise pytest.UsageError(
                f"Unknown HTP architecture directory {part} in {path}."
            ) from error
    return None


def _get_lpai_hardware_version_from_path(
    path: Path,
) -> LpaiHardwareVersion | None:
    try:
        rework_index = path.parts.index("rework")
    except ValueError:
        return None

    if path.parts[rework_index + 1 : rework_index + 3] not in (
        ("lpai", "e2e"),
        ("lpai", "feature"),
        ("lpai", "op"),
    ):
        return None

    for part in path.parts[rework_index + 3 :]:
        match = re.fullmatch(r"v(\d+)", part)
        if match is None:
            continue
        try:
            hardware_version = LpaiHardwareVersion(int(match.group(1)))
        except ValueError as error:
            raise pytest.UsageError(
                f"Unknown LPAI hardware version directory {part} in {path}."
            ) from error
        if hardware_version == LpaiHardwareVersion.NONE:
            raise pytest.UsageError(
                f"Unknown LPAI hardware version directory {part} in {path}."
            )
        return hardware_version
    return None


def _validate_htp_test_path(path: Path, soc_model: str | None) -> None:
    expected_arch = _get_htp_arch_from_path(path)
    if expected_arch is None or soc_model is None:
        return

    try:
        soc_info = _soc_info_table[QcomChipset[soc_model]]
    except KeyError as error:
        raise pytest.UsageError(f"Unknown --soc_model {soc_model}.") from error

    actual_arch = soc_info.htp_info.htp_arch
    if actual_arch == HtpArch.NONE:
        raise pytest.UsageError(f"--soc_model {soc_model} does not support HTP.")
    if actual_arch != expected_arch:
        raise pytest.UsageError(
            f"--soc_model {soc_model} resolves to HTP v{actual_arch.value}, but "
            f"{path} targets HTP v{expected_arch.value}. Select the v{actual_arch.value} "
            f"test path or use an HTP v{expected_arch.value} SoC. Run one "
            f"<backend>/<suite>/vNN directory per session."
        )


def _validate_lpai_test_path(path: Path, soc_model: str | None) -> None:
    expected_version = _get_lpai_hardware_version_from_path(path)
    if expected_version is None or soc_model is None:
        return

    try:
        soc_info = _soc_info_table[QcomChipset[soc_model]]
    except KeyError as error:
        raise pytest.UsageError(f"Unknown --soc_model {soc_model}.") from error

    if (
        soc_info.lpai_info is None
        or soc_info.lpai_info.lpai_hardware_version == LpaiHardwareVersion.NONE
    ):
        raise pytest.UsageError(f"--soc_model {soc_model} does not support LPAI.")

    actual_version = soc_info.lpai_info.lpai_hardware_version
    if actual_version != expected_version:
        raise pytest.UsageError(
            f"--soc_model {soc_model} resolves to LPAI v{actual_version.value}, but "
            f"{path} targets LPAI v{expected_version.value}. Select the "
            f"v{actual_version.value} test path or use an LPAI "
            f"v{expected_version.value} SoC. Run one <backend>/<suite>/vNN "
            f"directory per session."
        )


def _get_target(config) -> Tuple[str | None, str]:
    if config_file := config.getoption("config_file"):
        with open(config_file) as f:
            target = json.load(f)
        return target.get("soc_model"), target.get("backend", "htp")
    return config.getoption("soc_model"), config.getoption("backend")


def _is_htp_path(path: Path) -> bool:
    parts = path.parts
    return "rework" in parts and parts[parts.index("rework") + 1 :][:1] == ("htp",)


def _validate_test_path(path: Path, config) -> None:
    if _is_htp_path(path) and config.stash[TARGET_BACKEND] != "htp":
        raise pytest.UsageError(
            f"{path} is HTP specific, but --backend is {config.stash[TARGET_BACKEND]}."
        )
    if (soc_model := config.stash[TARGET_SOC_MODEL]) is not None:
        _validate_htp_test_path(path, soc_model)
        _validate_lpai_test_path(path, soc_model)


# Tests are laid out as <backend>/<suite>/vNN so CI can shard one job per
# backend and hardware version. Directories reached while recursing from a
# parent are ignored if they don't match --backend / --soc_model; explicitly
# targeted paths are rejected (pytest never consults ignore_collect for them).
def pytest_ignore_collect(collection_path, config):
    if not collection_path.is_dir():
        return None
    try:
        _validate_test_path(collection_path, config)
    except pytest.UsageError:
        return True
    return None


def pytest_collect_file(file_path, parent):
    _validate_test_path(Path(file_path), parent.config)


def get_backend_str(qnn_config) -> str:
    return {
        QnnExecuTorchBackendType.kHtpBackend: "htp",
        QnnExecuTorchBackendType.kGpuBackend: "gpu",
        QnnExecuTorchBackendType.kLpaiBackend: "lpai",
    }[qnn_config.backend]


def get_ipc(qnn_config):
    ip = qnn_config.ip or "localhost"
    port = qnn_config.port if (qnn_config.port and qnn_config.port > 0) else 8888
    return ip, port


def add_default_cmds(cmds: List, qnn_config, with_run_mode: bool = True) -> None:
    ip, port = get_ipc(qnn_config)
    cmds.extend(
        [
            "--soc_model",
            qnn_config.soc_model,
            "--target",
            qnn_config.target,
            "--ip",
            ip,
            "--port",
            str(port),
            "--seed",
            "1126",
            "--backend",
            get_backend_str(qnn_config),
        ]
    )
    if with_run_mode:
        if qnn_config.compile_only:
            cmds.extend(["--compile_only"])
        elif qnn_config.device:
            cmds.extend(["--device", qnn_config.device])
            if qnn_config.host:
                cmds.extend(["--host", qnn_config.host])

        if qnn_config.pre_gen_pte:
            cmds.extend(["--pre_gen_pte", qnn_config.pre_gen_pte])

    if qnn_config.enable_x86_64:
        cmds.extend(["--enable_x86_64"])

    if qnn_config.online_prepare:
        cmds.extend(["--online_prepare"])

    if qnn_config.shared_buffer:
        cmds.extend(["--shared_buffer"])


_PATH_OPTIONS = {
    "executorch_root",
    "artifact_dir",
    "image_dataset",
    "sentence_dataset",
    "qa_dataset",
    "pretrained_weight",
    "oss_repo",
    "llama_artifacts",
}


def require_paths(paths: dict) -> None:
    """Fail loudly when a provided path does not exist on disk."""
    for name, path in paths.items():
        if not os.path.exists(path):
            pytest.fail(f"Required artifact not found: {name} ({path})")


def require_options(request, option_names: List[str] = None):
    """
    Skip if any option is not provided; fail if a provided path does not exist.
    executorch_root and artifact_dir are always required for e2e tests.
    """
    names = ["executorch_root", "artifact_dir"] + (option_names or [])
    options = {n: request.config.getoption(n) for n in names}
    if missing := [n for n, v in options.items() if not v]:
        pytest.skip(f"missing required options: {', '.join(f'--{n}' for n in missing)}")
    require_paths({n: v for n, v in options.items() if n in _PATH_OPTIONS})
    return *options.values(), request.getfixturevalue("qnn_config")


def run_example(cmds: List[str], qnn_config) -> dict:
    """Run an example script and receive its result over IPC."""
    with socket.create_server(get_ipc(qnn_config)) as server:
        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        # fail instead of blocking forever when the script exits before reporting
        while not select.select([server], [], [], 1)[0]:
            if p.poll() is not None and not select.select([server], [], [], 0)[0]:
                pytest.fail(
                    f"{cmds[1]} exited with code {p.returncode} before reporting results"
                )
        sock, _ = server.accept()
        with Connection(sock.detach()) as conn:
            msg = json.loads(conn.recv())
        p.communicate()

    if "Error" in msg:
        pytest.fail(msg["Error"])
    return msg


def pytest_addoption(parser):
    setup_common_args_and_variables(parser=parser)
    parser.addoption(
        "--test_report",
        type=str,
        help="Specify report path while testing",
    )
    parser.addoption(
        "--executorch_root",
        type=str,
        default=None,
        help="Root directory of the ExecuTorch repository.",
    )
    parser.addoption(
        "--artifact_dir",
        type=str,
        default=None,
        help="Directory for storing compiled artifacts.",
    )
    parser.addoption(
        "--image_dataset",
        type=str,
        default=None,
        help="Path to the ImageNet-style image dataset.",
    )
    parser.addoption(
        "--sentence_dataset",
        type=str,
        default=None,
        help="Path to the sentence / NLP dataset.",
    )
    parser.addoption(
        "--qa_dataset",
        type=str,
        default=None,
        help="Path to the QA dataset (used by e.g. T5).",
    )
    parser.addoption(
        "--pretrained_weight",
        type=str,
        default=None,
        help="Path to pretrained model weights.",
    )
    parser.addoption(
        "--oss_repo",
        type=str,
        default=None,
        help="Path to the OSS repository required by some scripts.",
    )
    parser.addoption(
        "--model_name",
        type=str,
        default=None,
        help="Model name (e.g. llama3_2-1b_instruct) for LLM / multimodality tests.",
    )
    parser.addoption(
        "--llama_artifacts",
        type=str,
        default=None,
        help="Directory containing llama checkpoint/params/tokenizer files.",
    )
    parser.addoption(
        "--static_llm_eval_method",
        type=str,
        default=None,
        choices=["wikitext_ppl", "hellaswag_acc_norm", "sqnr"],
        help="Evaluation method for the static LLM test.",
    )
    parser.addoption(
        "--use_fp16",
        action="store_true",
        default=False,
        help="Use FP16 weights (used by test_llama_stories_110m).",
    )


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    from pytest_subtests.plugin import SubTestReport

    def get_num_subtests(reports):
        category = {}
        for report in reports:
            category.setdefault(report.nodeid, [[], []])
            category[report.nodeid][isinstance(report, SubTestReport)].append(report)

        return (
            sum(max(len(mono), len(sub)) for mono, sub in category.values()),
            category,
        )

    failed_tests = [
        report
        for report in itertools.chain.from_iterable(
            terminalreporter.stats.get(key, []) for key in ("failed",)
        )
        if report.when == "call"
    ]
    num_failed_tests, failed_reports = get_num_subtests(failed_tests)
    num_tests = sum(
        max(count - 1, 1) for count in config.stash[TOTAL_TEST_COUNT].values()
    )
    elapsed_time = time.time() - terminalreporter._session_start.time
    statistics = (
        f"QUALCOMM EXECUTORCH TEST SUMMARY [PASSED]/[TOTAL]:"
        f"[{num_tests - num_failed_tests}]/[{num_tests}] in {elapsed_time}s"
    )
    terminalreporter.write_sep("*", statistics, bold=True, yellow=True)

    if test_report := config.getoption("--test_report", None):
        root = et.Element("report")
        for id, (mono, sub) in failed_reports.items():
            current_test = et.SubElement(root, id)
            reports = sub if len(sub) > len(mono) else mono
            for report in reports:
                index = report.longreprtext.rfind("\n")
                short_exception = report.longreprtext[index + 1 :]
                is_subtests = isinstance(report, SubTestReport)
                et.SubElement(
                    current_test,
                    "subtest" if is_subtests else "test",
                    {
                        "msg": str(report.context.msg) if is_subtests else "none",
                        "error": short_exception,
                    },
                )

        et.indent(root)
        tree = et.ElementTree(root)
        tree.write(test_report, encoding="utf-8", xml_declaration=True)


def pytest_configure(config):
    config.stash[TOTAL_TEST_COUNT] = defaultdict(int)
    soc_model, backend = _get_target(config)
    if soc_model is not None and soc_model not in QcomChipset.__members__:
        raise pytest.UsageError(f"Unknown --soc_model {soc_model}.")
    config.stash[TARGET_SOC_MODEL] = soc_model
    config.stash[TARGET_BACKEND] = backend


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()

    if report.when == "call":
        item.session.config.stash[TOTAL_TEST_COUNT][report.nodeid] += 1
