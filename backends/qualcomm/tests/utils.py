# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import collections
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Optional, OrderedDict, Tuple

import numpy as np
import torch
import torchao
from executorch import exir
from executorch.backends.qualcomm._passes.qnn_pass_manager import (
    get_qnn_pass_manager_cls,
)
from executorch.backends.qualcomm.builders.node_visitor import dq_ops

from executorch.backends.qualcomm.debugger.qcom_numerical_comparator_sample import (
    QcomCosineSimilarityComparator,
)
from executorch.backends.qualcomm.debugger.qnn_intermediate_debugger import (
    QNNIntermediateDebugger,
)
from executorch.backends.qualcomm.export_utils import (
    Device,
    generate_inputs,
    get_backend_type,
    make_quantizer,
    QnnConfig,
)
from executorch.backends.qualcomm.qnn_preprocess import QnnBackend
from executorch.backends.qualcomm.quantizer.quantizer import ModuleQConfig, QuantDtype
from executorch.backends.qualcomm.serialization.qc_schema import (
    QcomChipset,
    QnnExecuTorchLpaiTargetEnv,
)
from executorch.backends.qualcomm.serialization.qc_schema_serialize import (
    flatbuffer_to_option,
)
from executorch.backends.qualcomm.utils.constants import (
    QCOM_DTYPE,
    QCOM_PASS_ACTIVATE_KEY,
    QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY,
    QCOM_SCALE,
    QCOM_ZERO_POINT,
)
from executorch.backends.qualcomm.utils.utils import (
    generate_qnn_executorch_option,
    get_qnn_context_binary_alignment,
    get_soc_to_chipset_map,
    qnn_edge_config,
    to_edge_transform_and_lower_to_qnn,
)
from executorch.devtools import Inspector
from executorch.devtools.inspector._inspector_utils import TimeScale
from executorch.examples.qualcomm.utils import make_output_dir

from executorch.exir import to_edge_transform_and_lower
from executorch.exir.backend.compile_spec_schema import CompileSpec
from executorch.exir.dialects._ops import ops as exir_ops
from executorch.exir.pass_base import ExportPass
from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
from executorch.exir.program import ExecutorchProgram, ExecutorchProgramManager
from torch.fx.passes.infra.pass_base import PassResult
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)


def generate_context_binary(
    module: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
    quantized: bool,
    artifact_dir: str,
):
    # we also expect clang showing in PATH or context may fail to generate
    qnn_sdk = os.environ.get("QNN_SDK_ROOT", None)
    ndk = os.environ.get("ANDROID_NDK_ROOT", None)
    assert qnn_sdk, "QNN_SDK_ROOT was not found in environment variable"
    assert ndk, "ANDROID_NDK_ROOT was not found in environment variable"

    inputs_tup = tuple(inputs.values())
    jit_module = torch.jit.trace(module, inputs_tup)
    torch.jit.save(jit_module, f"{artifact_dir}/jit_module.pt")

    # input data
    if quantized:
        input_list = []
        for name, data in inputs.items():
            file_name = f"{artifact_dir}/{name}.raw"
            data.detach().numpy().tofile(file_name)
            input_list.append(file_name)

        with open(f"{artifact_dir}/input_list.txt", "w") as f:
            f.write(" ".join(input_list))

    # flow of qnn tools
    target = "x86_64-linux-clang"
    inputs_str = [
        f"-d '{k}' {str(tuple(v.shape)).replace(' ', '')[1:-1]}"
        for k, v in inputs.items()
    ]
    cmds = [
        # setup qnn env
        f"source {qnn_sdk}/bin/envsetup.sh;"
        # qnn-pytorch-converter
        f"{qnn_sdk}/bin/{target}/qnn-pytorch-converter",
        f"-i {artifact_dir}/jit_module.pt",
        *inputs_str,
        f"--input_list {artifact_dir}/input_list.txt" if quantized else "",
        "--preserve_io",
        f"-o {artifact_dir}/model.cpp;",
        # qnn-model-lib-generator
        f"{qnn_sdk}/bin/{target}/qnn-model-lib-generator",
        f"-c {artifact_dir}/model.cpp",
        f"-t {target}",
        "-l model",
        f"-o {artifact_dir}/model_libs;",
        # qnn-context-binary-generator
        f"{qnn_sdk}/bin/{target}/qnn-context-binary-generator",
        f"--model {artifact_dir}/model_libs/{target}/libmodel.so",
        f"--backend {qnn_sdk}/lib/{target}/libQnnHtp.so",
        "--binary_file model_ctx",
        f"--output_dir {artifact_dir};",
    ]
    result = subprocess.run(
        " ".join(cmds),
        shell=True,
        executable="/bin/bash",
        capture_output=True,
        text=True,
        env=_qnn_subprocess_env(qnn_sdk, target),
    )
    assert os.path.isfile(f"{artifact_dir}/model_ctx.bin"), (
        f"Failed to generate context binary at {artifact_dir}/model_ctx.bin. "
        f"returncode={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


def _qnn_subprocess_env(qnn_sdk: str, target: str) -> Dict[str, str]:
    """Return an env dict with LD_LIBRARY_PATH set so QNN SDK prebuilt
    binaries (e.g. qnn-context-binary-utility) can resolve their bundled
    libc++.so.1, which is shipped at $QNN_SDK_ROOT/lib/<target>/.
    """
    env = os.environ.copy()
    qnn_lib_dir = f"{qnn_sdk}/lib/{target}"
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{qnn_lib_dir}:{existing}" if existing else qnn_lib_dir
    return env


@contextmanager
def capture_native_output():
    """Capture fd 1/2 at the OS level, including writes from dlopen'd native
    libraries that bypass Python's sys.stdout/sys.stderr (and pytest's own
    capsys/capfd, which only sees output written after it takes over the fd).
    """
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        saved_fds = [os.dup(1), os.dup(2)]
        try:
            os.dup2(tmp.fileno(), 1)
            os.dup2(tmp.fileno(), 2)
            yield tmp
        except BaseException:
            # Otherwise an exception raised inside the captured block drops
            # all native output for that test, with nothing to debug it from.
            tmp.flush()
            tmp.seek(0)
            native_output = tmp.read().decode(errors="replace")
            if native_output:
                logging.error(
                    "capture_native_output: an exception propagated out of "
                    "the captured block; captured native stdout/stderr:\n%s",
                    native_output,
                )
            raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            os.close(saved_fds[0])
            os.close(saved_fds[1])


def validate_context_binary(ctx_bin: bytes):
    qnn_sdk = os.environ.get("QNN_SDK_ROOT", None)
    assert qnn_sdk, "QNN_SDK_ROOT was not found in environment variable"

    # flow of qnn tools
    with tempfile.TemporaryDirectory() as tmp_dir:
        with open(f"{tmp_dir}/ctx.bin", "wb") as binary_file:
            binary_file.write(ctx_bin)

        target = "x86_64-linux-clang"
        cmds = [
            # qnn-context-binary-utility
            f"{qnn_sdk}/bin/{target}/qnn-context-binary-utility",
            "--context_binary",
            f"{tmp_dir}/ctx.bin",
            "--json_file",
            f"{tmp_dir}/ctx.json",
        ]
        result = subprocess.run(
            " ".join(cmds),
            shell=True,
            executable="/bin/bash",
            capture_output=True,
            text=True,
            env=_qnn_subprocess_env(qnn_sdk, target),
        )
        assert os.path.isfile(f"{tmp_dir}/ctx.json"), (
            f"qnn-context-binary-utility failed to produce ctx.json. "
            f"returncode={result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


def validate_dlc(dlc_path: str):
    assert os.path.isfile(dlc_path), f"{dlc_path} does not exist"
    qnn_sdk = os.environ.get("QNN_SDK_ROOT", None)
    assert qnn_sdk, "QNN_SDK_ROOT was not found in environment variable"

    target = "x86_64-linux-clang"
    env = _qnn_subprocess_env(qnn_sdk, target)
    # qairt-dlc-info is a python script; its qti.aisw.dlc_utils dependency
    # lives under $QNN_SDK_ROOT/lib/python rather than on the default path.
    qnn_python_dir = f"{qnn_sdk}/lib/python"
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{qnn_python_dir}:{existing_pythonpath}"
        if existing_pythonpath
        else qnn_python_dir
    )

    cmds = [
        f"{qnn_sdk}/bin/{target}/qairt-dlc-info",
        "--input_dlc",
        dlc_path,
    ]
    result = subprocess.run(
        cmds,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, (
        f"qairt-dlc-info failed to read {dlc_path}. "
        f"returncode={result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


class TestQNN(unittest.TestCase):
    rtol: float = 0
    atol: float = 0
    host: str = ""
    device: str = ""
    build_folder: str = ""
    soc_model: QcomChipset = None
    compiler_specs: List[CompileSpec] = None
    chipset_table = get_soc_to_chipset_map()
    error_only = False
    ip = "localhost"
    port = 8080
    executorch_root: str = ""
    artifact_dir: str = ""
    image_dataset: str = ""
    qa_dataset: str = ""
    sentence_dataset: str = ""
    pretrained_weight: str = ""
    profile_level: int = 0
    op_package_dir: str = ""
    target: str = ""
    model_name: str = ""
    backend: str = ""
    online_prepare: bool = False
    use_8a8w: str = "8a8w"
    use_16a16w: str = "16a16w"
    use_16a4w: str = "16a4w"
    oss_repo: str = ""
    shared_buffer: bool = False
    enable_x86_64: bool = False
    compile_only: bool = False
    pre_gen_pte: str = ""
    llama_artifacts: str = ""
    inference_speed: float = 0.0
    inference_speed_output_path = "outputs/inference_speed.txt"
    static_llm_eval_method = ""
    direct_build_folder: str = ""
    dsp_heap_profile_filename = "htp_heap_usage.txt"
    use_fp16 = False
    seed = None

    @classmethod
    def setUpClass(cls):
        if not cls.enable_x86_64 and not cls.compile_only:
            qnn_config = QnnConfig(
                backend=cls.backend,
                target=cls.target,
                build_folder=cls.build_folder,
                device=cls.device,
                host=cls.host,
                soc_model=cls.soc_model,
                direct_build_folder=cls.direct_build_folder,
                seed=cls.seed,
            )

            # init device once
            device = Device(
                qnn_config=qnn_config,
                pte_path=[],
                workspace="/data/local/tmp/qnn_executorch_test",
                error_only=cls.error_only,
            )

            device.push(
                backends={get_backend_type(cls.backend)},
                init_env=True,
            )

    def _assert_outputs_equal(self, model_output, ref_output):
        self.assertTrue(len(ref_output) == len(model_output))
        for i in range(len(ref_output)):
            if model_output[i].dtype == torch.bool or ref_output[i].dtype == torch.bool:
                model_bool = model_output[i].to(torch.bool)
                ref_bool = ref_output[i].to(torch.bool)
                model_bool, ref_bool = torch.broadcast_tensors(model_bool, ref_bool)
                self.assertTrue(
                    torch.equal(model_bool, ref_bool),
                    msg=f"Output {i} does not match reference output.\n"
                    f"\tOutput tensor shape: {model_output[i].shape}, dtype: {model_output[i].dtype}\n"
                    f"\tReference tensor shape: {ref_output[i].shape}, dtype: {ref_output[i].dtype}\n"
                    f"\tMismatch count: {torch.count_nonzero(model_bool ^ ref_bool).item()} / {model_bool.numel()}\n",
                )
            else:
                self.assertTrue(
                    torch.allclose(
                        model_output[i],
                        ref_output[i],
                        atol=self.atol,
                        rtol=self.rtol,
                    ),
                    msg=f"ref_output:\n{ref_output[i]}\n\nmodel_output:\n{model_output[i]}",
                )

    def _save_model_and_expected_output(
        self,
        module: torch.nn.Module,
        buffer: exir.ExirExportedProgram,
        inputs: Tuple[torch.Tensor],
        dir_name: str,
    ) -> None:
        ref_output = module(*inputs)

        # Save the expected output data to be verified
        ref_outputs = []
        if isinstance(ref_output, collections.OrderedDict):
            ref_outputs.append(ref_output["out"].detach())
        elif isinstance(ref_output, (list, tuple)):
            for output in ref_output:
                ref_outputs.append(output.detach())
        else:
            ref_outputs.append(ref_output.detach())

        pte_fname = f"{dir_name}/qnn_executorch_test.pte"
        with open(pte_fname, "wb") as file:
            file.write(buffer)

        return ref_outputs, pte_fname

    def required_envs(self, conditions=None) -> bool:
        conditions = [] if conditions is None else conditions
        return all(
            [
                self.executorch_root,
                self.artifact_dir,
                *conditions,
            ]
        )

    def add_default_cmds(self, cmds):
        cmds.extend(
            [
                "--soc_model",
                self.soc_model,
                "--target",
                self.target,
                "--ip",
                self.ip,
                "--port",
                str(self.port),
                "--seed",
                str(1126),
                "--backend",
                self.backend,
            ]
        )
        if self.compile_only:
            cmds.extend(["--compile_only"])
        elif self.device:
            cmds.extend(["--device", self.device])
            if self.host:
                cmds.extend(["--host", self.host])

        if self.enable_x86_64:
            cmds.extend(["--enable_x86_64"])

        if self.online_prepare:
            cmds.extend(["--online_prepare"])

        if self.shared_buffer:
            cmds.extend(["--shared_buffer"])

        if self.pre_gen_pte:
            cmds.extend(["--pre_gen_pte", self.pre_gen_pte])

    def verify_output(  # noqa: C901
        self,
        module: torch.nn.Module,
        sample_inputs: Tuple[torch.Tensor],
        executorch_prog: ExecutorchProgram | ExecutorchProgramManager,
        etrecord_path: str = "etrecord.bin",
        expected_profile_events: int = -1,
        method_index: int = 0,
        input_encodings: Tuple = (),
        output_encodings: Tuple = (),
        check_io_shape: bool = False,
        op_package_paths: List[str] = None,
        extra_cmds: str = "",
        output_callback: Optional[Callable[[str], None]] = None,
        save_inference_speed: bool = False,
        expected_compared_events: int = -1,
        qnn_intermediate_debugger: QNNIntermediateDebugger = None,
        save_heap_result: bool = False,
    ):
        with tempfile.TemporaryDirectory() as tmp_dir:
            (
                ref_outputs,
                pte_fname,
            ) = self._save_model_and_expected_output(
                module,
                executorch_prog.buffer,
                sample_inputs,
                tmp_dir,
            )

            output_dir = f"{tmp_dir}/outputs"
            outputs = []
            etdump_path = f"{tmp_dir}/etdump.etdp"
            debug_output_path = f"{tmp_dir}/debug_output.bin"

            def post_process():
                from torch.testing._internal.common_utils import (
                    torch_to_numpy_dtype_dict,
                )

                for i, f in enumerate(
                    sorted(f for f in os.listdir(output_dir) if f.endswith(".raw"))
                ):
                    enc = output_encodings[i] if len(output_encodings) != 0 else None
                    dtype = (
                        ref_outputs[i].numpy().dtype
                        if enc is None
                        else torch_to_numpy_dtype_dict[enc[QCOM_DTYPE]]
                    )
                    filename = os.path.join(output_dir, f)
                    output = np.fromfile(filename, dtype=dtype)
                    output = torch.from_numpy(output).reshape(ref_outputs[i].shape)
                    if enc is not None:
                        output = (
                            output.to(torch.float)
                            .sub(enc[QCOM_ZERO_POINT])
                            .mul(enc[QCOM_SCALE])
                        )
                    outputs.append(output)

            def validate_profile():
                inspector = Inspector(
                    etdump_path=etdump_path,
                    etrecord=etrecord_path,
                    source_time_scale=TimeScale.CYCLES,
                    target_time_scale=TimeScale.CYCLES,
                )
                self.assertEqual(
                    len(inspector.to_dataframe().index), expected_profile_events
                )

            def validate_heap_profile():
                file_path = f"{tmp_dir}/{self.dsp_heap_profile_filename}"
                self.assertTrue(
                    Path(file_path).exists(), f"File not found: {file_path}"
                )
                with open(file_path, "r") as f:
                    values = [
                        int(line.split(",")[1].strip()) for line in f if line.strip()
                    ]
                self.assertEqual(len(values), 2, f"Expected 2 entries, got {values}")
                before, after = values
                difference = after - before

                print(f"before_context_created: {before} bytes")
                print(f"after_context_freed: {after} bytes")
                print(f"difference: {difference:.2f} bytes")

                self.assertGreaterEqual(
                    after,
                    before,
                    "after_context_freed should be >= before_context_created",
                )

            def validate_intermediate_tensor():
                qnn_intermediate_debugger.setup_inspector(
                    etdump_path=etdump_path,
                    debug_buffer_path=debug_output_path,
                )
                cos_comparator = qnn_intermediate_debugger.create_comparator(
                    QcomCosineSimilarityComparator
                )
                numeric_results = (
                    qnn_intermediate_debugger.inspector.calculate_numeric_gap(
                        distance=cos_comparator,
                        reference_graph=qnn_intermediate_debugger.reference_graph_name,
                    )
                )
                numeric_results = numeric_results.set_index("runtime_debug_handle")
                assert (
                    len(numeric_results) == expected_compared_events
                ), f"Unexpected number of compared events, expecting {expected_compared_events}, but has {len(numeric_results)} events."
                for _, row in numeric_results.iterrows():
                    assert cos_comparator.is_valid_score(
                        row.gap[0]
                    ), f"Node {row.aot_ops} is failing {cos_comparator.metric_name()} test, {row.gap[0]} is lower than {cos_comparator.threshold}."

            processed_inputs = list(sample_inputs)
            for i, enc in enumerate(input_encodings):
                processed_inputs[i] = (
                    processed_inputs[i]
                    .div(enc[QCOM_SCALE])
                    .add(enc[QCOM_ZERO_POINT])
                    .round()
                    .to(enc[QCOM_DTYPE])
                )

            if self.enable_x86_64:
                generate_inputs(tmp_dir, "input_list.txt", [processed_inputs])
                make_output_dir(output_dir)

                target = "x86_64-linux-clang"
                qnn_sdk = os.environ.get("QNN_SDK_ROOT", None)
                assert qnn_sdk, "QNN_SDK_ROOT was not found in environment variable"

                build_folder = self.build_folder
                if os.path.isabs(self.build_folder):
                    # obey user's opinion
                    pass
                else:
                    # ok, assuming the user give a relative path to cwd
                    build_folder = os.path.join(os.getcwd(), self.build_folder)

                env_runner = os.environ.get("QNN_EXECUTOR_RUNNER")
                runner_from_env = bool(env_runner and env_runner.strip())
                if runner_from_env:
                    qnn_executor_runner = os.path.abspath(env_runner.strip())
                else:
                    qnn_executor_runner = os.path.join(
                        build_folder,
                        "examples/qualcomm/executor_runner/qnn_executor_runner",
                    )
                if not os.path.isfile(qnn_executor_runner):
                    if runner_from_env:
                        raise FileNotFoundError(
                            f"QNN_EXECUTOR_RUNNER is set to {qnn_executor_runner!r} "
                            "but no file exists at that path. Update the "
                            "environment variable to point at the built "
                            "qnn_executor_runner binary."
                        )
                    raise FileNotFoundError(
                        f"qnn_executor_runner not found at {qnn_executor_runner!r}. "
                        "Set the QNN_EXECUTOR_RUNNER environment variable to the "
                        "built binary, or build it via CMake so it appears at "
                        f"{build_folder}/examples/qualcomm/executor_runner/qnn_executor_runner."
                    )
                if not os.access(qnn_executor_runner, os.X_OK):
                    raise PermissionError(
                        f"{qnn_executor_runner!r} exists but is not executable. "
                        "Run `chmod +x` on the binary or rebuild it."
                    )

                cmd = [
                    # qnn_executor_runner
                    qnn_executor_runner,
                    "--model_path",
                    pte_fname,
                    "--input_list_path",
                    f"{tmp_dir}/input_list.txt",
                    "--output_folder_path",
                    output_dir,
                    "--method_index",
                    str(method_index),
                ]
                if expected_compared_events != -1:
                    cmd.append("--dump_intermediate_outputs")
                cmd += extra_cmds.split()

                if save_inference_speed:
                    cmd += [
                        "--performance_output_path",
                        self.inference_speed_output_path,
                    ]

                if check_io_shape:
                    shape_info = {
                        "input_shape": processed_inputs,
                        "output_shape": ref_outputs,
                    }
                    for name, tensors in shape_info.items():
                        with open(f"{tmp_dir}/{name}.txt", "w") as f:
                            for t in tensors:
                                f.write(str(tuple(t.shape)).strip("()") + "\n")
                        cmd.append(f"--{name}_path")
                        cmd.append(f"{tmp_dir}/{name}.txt")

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
                    output_callback(proc.stdout)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"The process running qnn_executorch_runner return {proc.returncode}, "
                    "STDOUT=\n"
                    f"{proc.stdout}",
                )

                # Verify the outputs
                post_process()
                self._assert_outputs_equal(outputs, ref_outputs)

                # Verify the etdump
                if expected_profile_events != -1:
                    validate_profile()

                if expected_compared_events != -1:
                    validate_intermediate_tensor()

                if save_inference_speed:
                    with open(
                        f"{tmp_dir}/{self.inference_speed_output_path}", "r"
                    ) as f:
                        self.inference_speed = float(f.read())

            else:
                qnn_config = QnnConfig(
                    backend=self.backend,
                    target=self.target,
                    build_folder=self.build_folder,
                    device=self.device,
                    host=self.host,
                    soc_model=self.soc_model,
                    dump_intermediate_outputs=expected_compared_events != -1,
                    direct_build_folder=self.direct_build_folder,
                )

                device = Device(
                    qnn_config=qnn_config,
                    pte_path=pte_fname,
                    workspace="/data/local/tmp/qnn_executorch_test",
                    error_only=self.error_only,
                    expected_input_shape=(
                        (tensor.shape for tensor in processed_inputs)
                        if check_io_shape
                        else None
                    ),
                    expected_output_shape=(
                        (tensor.shape for tensor in ref_outputs)
                        if check_io_shape
                        else None
                    ),
                )
                device.push(
                    inputs=[processed_inputs],
                    files=op_package_paths,
                    init_env=False,
                    backends={get_backend_type(self.backend)},
                )
                device.extra_cmds += extra_cmds
                if save_inference_speed:
                    device.extra_cmds += (
                        f" --performance_output_path {self.inference_speed_output_path}"
                    )

                if save_heap_result:
                    device.extra_cmds += (
                        f" --heap_profiling_path {self.dsp_heap_profile_filename}"
                    )
                device.bridge.rmdir(device.output_folder)
                device.execute(
                    method_index=method_index, output_callback=output_callback
                )
                device.pull(host_output_path=tmp_dir, callback=post_process)
                self._assert_outputs_equal(outputs, ref_outputs)

                if expected_profile_events != -1:
                    device.pull_etdump(etdump_path, callback=validate_profile)

                if expected_compared_events != -1:
                    device.pull_debug_output(
                        etdump_path,
                        debug_output_path,
                        callback=validate_intermediate_tensor,
                    )
                if save_inference_speed:
                    with open(
                        f"{tmp_dir}/{self.inference_speed_output_path}", "r"
                    ) as f:
                        self.inference_speed = float(f.read())
                if save_heap_result:
                    device.pull_heap_output(
                        f"{device.workspace}/{self.dsp_heap_profile_filename}",
                        f"{tmp_dir}/{self.dsp_heap_profile_filename}",
                        callback=validate_heap_profile,
                    )

    def assert_batch_norm_folded(self, module, sample_inputs):
        """In fp16 a surviving BatchNorm multiplies the convolution's rounding
        error by its per-channel scale, so it has to be folded into the
        preceding convolution before lowering.

        Runs the pipeline the lowering runs, without the partitioner: once the
        graph is partitioned it holds nothing but the delegate call, so a
        BatchNorm inside the payload would go unnoticed.
        """
        exported_program = torch.export.export(module, sample_inputs, strict=True)
        backend_type = flatbuffer_to_option(
            generate_qnn_executorch_option(self.compiler_specs)
        ).backend_options.backend_type
        pass_manager = get_qnn_pass_manager_cls(backend_type)()
        exported_program = pass_manager.transform_for_export_pipeline(exported_program)
        edge_prog_mgr = to_edge_transform_and_lower(
            {"forward": exported_program},
            transform_passes={
                "forward": pass_manager.get_to_edge_transform_passes(
                    exported_program, compiler_specs=self.compiler_specs
                )
            },
            partitioner=None,
            compile_config=qnn_edge_config(),
        )
        survivors = [
            node
            for node in edge_prog_mgr.exported_program().graph.nodes
            if node.op == "call_function" and "batch_norm" in str(node.target)
        ]
        self.assertFalse(survivors, f"BatchNorm survived the fold: {survivors}")

    def lower_module_and_test_output(
        self,
        module: torch.nn.Module,
        sample_inputs: Tuple[torch.Tensor],
        expected_partitions: int = 1,
        expected_profile_events: int = -1,
        expected_compared_events: int = -1,
        assert_output_equal: bool = True,
        passes_job: Optional[OrderedDict] = None,
        skip_node_id_set: set = None,
        skip_node_op_set: set = None,
        skip_mutable_buffer: bool = False,
        dynamic_shapes: Dict = None,
        extra_cmds: str = "",
        output_callback: Optional[Callable[[str], None]] = None,
        save_inference_speed: bool = False,
    ):
        delegated_program = to_edge_transform_and_lower_to_qnn(
            module,
            sample_inputs,
            self.compiler_specs,
            dynamic_shapes=dynamic_shapes,
            passes_job=passes_job,
            skip_node_id_set=skip_node_id_set,
            skip_node_op_set=skip_node_op_set,
            skip_mutable_buffer=skip_mutable_buffer,
            generate_etrecord=self.profile_level != 0 or expected_compared_events != -1,
        )

        # Don't allocate if shared_buffer enabled or using direct_mode
        allocate_io = not (self.shared_buffer or self.direct_build_folder)
        exec_prog = delegated_program.to_executorch(
            exir.ExecutorchBackendConfig(
                # For shared buffer, user must pass the memory address
                # which is allocated by RPC memory to executor runner.
                # Therefore, won't want to pre-allocate
                # by memory manager in runtime.
                memory_planning_pass=MemoryPlanningPass(
                    alloc_graph_input=allocate_io,
                    alloc_graph_output=allocate_io,
                ),
                segment_alignment=get_qnn_context_binary_alignment(),
            )
        )

        # Assert the backend name is qnn
        self.assertEqual(
            len(exec_prog.executorch_program.execution_plan[0].delegates),
            expected_partitions,
        )
        for i in range(expected_partitions):
            self.assertEqual(
                exec_prog.executorch_program.execution_plan[0].delegates[i].id,
                QnnBackend.__name__,
            )

        etrecord_path = "etrecord.bin"
        if self.profile_level:
            exec_prog.get_etrecord().save(etrecord_path)

        qnn_intermediate_debugger = None
        if expected_compared_events != -1:
            etrecord = exec_prog.get_etrecord()
            qnn_intermediate_debugger = QNNIntermediateDebugger(sample_inputs)
            qnn_intermediate_debugger.set_etrecord_file_path(etrecord_path)
            edge_ep = etrecord.graph_map[qnn_intermediate_debugger.reference_graph_name]
            qnn_intermediate_debugger.set_edge_ep(edge_ep=edge_ep)
            etrecord.update_representative_inputs(
                qnn_intermediate_debugger.sample_input
            )
            etrecord.save(etrecord_path)

        # Check numerics
        if (
            assert_output_equal
            or expected_profile_events != -1
            or expected_compared_events != -1
        ):
            self.verify_output(
                module=module,
                sample_inputs=sample_inputs,
                executorch_prog=exec_prog,
                etrecord_path=etrecord_path,
                expected_profile_events=expected_profile_events,
                extra_cmds=extra_cmds,
                output_callback=output_callback,
                save_inference_speed=save_inference_speed,
                expected_compared_events=expected_compared_events,
                qnn_intermediate_debugger=qnn_intermediate_debugger,
            )

    def get_qdq_module(
        self,
        module: torch.nn.Module,
        inputs: Tuple[torch.Tensor],
        is_conv_per_channel: Optional[bool] = None,
        is_linear_per_channel: Optional[bool] = False,
        is_embedding_per_channel: Optional[bool] = False,
        custom_quant_annotations: Tuple[Callable] = (),
        quant_dtype: QuantDtype = QuantDtype.use_8a8w,
        dynamic_shapes: Dict = None,
        bypass_check: bool = False,
        block_size_map: Dict[str, Tuple] = None,
        submodule_qconfig_list: Optional[List[Tuple[Callable, ModuleQConfig]]] = None,
        convert_linear_to_conv2d: bool = False,
    ) -> torch.fx.GraphModule:
        m = torch.export.export(
            module, inputs, dynamic_shapes=dynamic_shapes, strict=True
        ).module()

        quantizer = make_quantizer(
            quant_dtype=quant_dtype,
            custom_annotations=custom_quant_annotations,
            per_channel_conv=is_conv_per_channel,
            per_channel_linear=is_linear_per_channel,
            per_channel_embedding=is_embedding_per_channel,
            submodule_qconfig_list=submodule_qconfig_list,
            backend=get_backend_type(self.backend),
            soc_model=self.soc_model,
        )
        quantizer.set_convert_linear_to_conv2d(convert_linear_to_conv2d)
        if block_size_map is not None:
            quantizer.set_block_size_map(block_size_map)
        prepared = prepare_pt2e(m, quantizer)

        prepared(*inputs)
        quantized_module = convert_pt2e(prepared)
        nodes = {node.target for node in quantized_module.graph.nodes}
        q_and_dq = {
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.quantize_per_channel.default,
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            torch.ops.torchao.quantize_affine.default,
            torch.ops.torchao.dequantize_affine.default,
        }
        if not bypass_check:
            self.assertTrue(nodes.intersection(q_and_dq))
        return quantized_module

    def get_prepared_qat_module(
        self,
        module: torch.nn.Module,
        inputs: Tuple[torch.Tensor],
        is_conv_per_channel: Optional[bool] = None,
        is_linear_per_channel: Optional[bool] = False,
        custom_quant_annotations: Tuple[Callable] = (),
        quant_dtype: QuantDtype = QuantDtype.use_8a8w,
        block_size_map: Dict[str, Tuple] = None,
        submodule_qconfig_list: Optional[List[Tuple[Callable, ModuleQConfig]]] = None,
    ) -> torch.fx.GraphModule:
        m = torch.export.export(module, inputs, strict=True).module()

        quantizer = make_quantizer(
            quant_dtype=quant_dtype,
            custom_annotations=custom_quant_annotations,
            per_channel_conv=is_conv_per_channel,
            per_channel_linear=is_linear_per_channel,
            is_qat=True,
            submodule_qconfig_list=submodule_qconfig_list,
            backend=get_backend_type(self.backend),
            soc_model=self.soc_model,
        )
        if block_size_map is not None:
            quantizer.set_block_size_map(block_size_map)

        submodule_qconfig_list = submodule_qconfig_list or []
        quantizer.set_submodule_qconfig_list(submodule_qconfig_list)

        prepared = prepare_qat_pt2e(m, quantizer)
        return torchao.quantization.pt2e.move_exported_model_to_train(prepared)

    def get_converted_sgd_trained_module(
        self,
        ori_module: torch.nn.Module,
        prepared: torch.nn.Module,
        inputs: Tuple[torch.Tensor],
    ) -> torch.fx.GraphModule:
        optimizer = torch.optim.SGD(prepared.parameters(), lr=0.0001)
        criterion = torch.nn.CrossEntropyLoss()
        output = prepared(*inputs)
        loss = criterion(output, ori_module(*inputs))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return convert_pt2e(prepared)

    def get_device_tool(self, pte_fname):
        qnn_config = QnnConfig(
            backend=self.backend,
            build_folder=self.build_folder,
            device=self.device,
            host=self.host,
            soc_model=self.soc_model,
            direct_build_folder=self.direct_build_folder,
        )

        device = Device(
            qnn_config=qnn_config,
            pte_path=pte_fname,
            workspace="/data/local/tmp/qnn_executorch_test",
            error_only=self.error_only,
        )
        return device

    def split_graph(self, division: int):
        class SplitGraph(ExportPass):
            """
            Split graph based on number of nodes.
            """

            def __init__(self, division):
                super().__init__()
                self.division = division

            def _is_legit_node(self, node):
                # skip dq_ops for frozen_params
                return node.op == "call_function" and node.target not in dq_ops

            def _insert_clone(
                self, graph_module: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                # Count the total of nodes in the graph
                num_graph_nodes = 0
                for node in graph_module.graph.nodes:
                    num_graph_nodes += 1 if node.op == "call_function" else 0

                # Compute how many nodes in one share
                shares = num_graph_nodes // self.division

                # Insert clone op to split model based on the shares
                num_graph_nodes = 0
                for node in graph_module.graph.nodes:
                    if not self._is_legit_node(node):
                        continue

                    num_graph_nodes += 1
                    if num_graph_nodes % shares != 0:
                        continue

                    with graph_module.graph.inserting_after(node):
                        users = list(node.users.keys())
                        inserted_node = graph_module.graph.create_node(
                            "call_function",
                            exir_ops.edge.dim_order_ops._clone_dim_order.default,
                            (node,),
                        )
                        inserted_node.meta["val"] = node.meta["val"]
                        if "quant_attrs" in node.meta:
                            inserted_node.meta["quant_attrs"] = node.meta["quant_attrs"]
                        for user in users:
                            user.replace_input_with(node, inserted_node)

            def call(self, graph_module: torch.fx.GraphModule):
                self._insert_clone(graph_module)
                graph_module.recompile()
                return PassResult(graph_module, True)

        return SplitGraph, {
            QCOM_PASS_ACTIVATE_KEY: True,
            QCOM_PASS_ARGS_KWARGS_DEFAULTS_KEY: {"division": division},
        }

    def get_lpai_target_env(self):
        if self.enable_x86_64:
            return QnnExecuTorchLpaiTargetEnv.kX86
        elif self.direct_build_folder:
            return QnnExecuTorchLpaiTargetEnv.kAdsp
        return QnnExecuTorchLpaiTargetEnv.kArm
