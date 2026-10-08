# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import partial, reduce
from operator import mul
from unittest.mock import Mock

import pytest

import torch

from executorch.backends.qualcomm.debugger.qcom_numerical_comparator_sample import (
    QcomCosineSimilarityComparator,
)
from executorch.backends.qualcomm.debugger.qnn_intermediate_debugger import (
    QNNIntermediateDebugger,
)
from executorch.backends.qualcomm.export_utils import (
    Device,
    make_quantizer,
    QcomChipset,
    QnnConfig,
    QnnExecuTorchBackendType,
    QnnExecuTorchHtpPerformanceMode,
    to_edge_transform_and_lower_to_qnn,
)
from executorch.backends.qualcomm.serialization.qc_schema import (
    QnnExecuTorchGpuPerformanceMode,
    QnnExecuTorchLpaiClientPerf,
    QnnExecuTorchLpaiTargetEnv,
    QnnExecuTorchProfileLevel,
)

from executorch.backends.qualcomm.serialization.qc_schema_serialize import (
    flatbuffer_to_option,
)
from executorch.backends.qualcomm.tests.rework.conftest import (
    calibrate,
    export_and_verify,
    invoke_remote,
    read_raw_outputs,
    temp_attribute,
    verify_output_remote,
)

from executorch.backends.qualcomm.tests.rework.src.fcb_utils import (
    fcb_target_socs,
    lower_fcb_weight_sharing_model,
    make_fcb_weight_sharing_model,
)

from executorch.backends.qualcomm.tests.utils import validate_dlc
from executorch.backends.qualcomm.utils import qnn_manager_lifecycle
from executorch.backends.qualcomm.utils.check_qnn_version import (
    is_qnn_sdk_version_less_than,
)
from executorch.backends.qualcomm.utils.utils import (
    dump_context_from_pte,
    PyQnnManagerAdaptor,
    update_spill_fill_size,
)
from executorch.devtools import Inspector
from executorch.devtools.inspector._inspector_utils import TimeScale


@contextmanager
def capture_native_output():
    """Capture fd 1/2 at the OS level, including writes from dlopen'd native
    libraries that bypass Python's sys.stdout/sys.stderr (and pytest's own
    capsys/capfd, which only sees output written after it takes over the fd).
    """
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        saved_fds = [os.dup(1), os.dup(2)]
        try:
            os.dup2(tmp.fileno(), 1)
            os.dup2(tmp.fileno(), 2)
            yield tmp
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            os.close(saved_fds[0])
            os.close(saved_fds[1])


def unpack_fixtures(func):
    def wrapper(request, kwargs):
        params = inspect.signature(func).parameters
        extra_fixtures = set(params.keys()) - set(kwargs.keys())
        new_kwargs = {key: request.getfixturevalue(key) for key in extra_fixtures}
        # hack qnn_config to get unique test folder
        with temp_attribute(
            new_kwargs["qnn_config"], "device_workspace", __name__.replace(".", "_")
        ):
            return func(**new_kwargs, **kwargs)

    return wrapper


def get_quantizer(qnn_config: QnnConfig):
    return (
        make_quantizer(
            backend=qnn_config.backend,
            soc_model=qnn_config.soc_model,
        )
        if qnn_config.backend != QnnExecuTorchBackendType.kGpuBackend
        else None
    )


class Concurrency:
    # high and low; one session each
    LPAI_PRIORITIES = (200, 0)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)

        def example_inputs(self):
            return (torch.randn(1, 3, 32, 32),)

        def forward(self, x):
            return torch.relu(self.conv(x))

    @staticmethod
    def _export_model(qnn_config, compile_specs):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        module = __class__.Model()
        inputs = module.example_inputs()
        with calibrate(module, [inputs], get_quantizer(qnn_config)) as exported_module:
            executorch_prog = to_edge_transform_and_lower_to_qnn(
                module=exported_module,
                inputs=inputs,
                compiler_specs=compile_specs((("soc_model", soc_model),)),
            ).to_executorch()

        ref_outputs = [module(*inputs).detach()]
        return executorch_prog, inputs, ref_outputs

    @staticmethod
    def _run_session(device, pte_fname, name, priority=None):
        output_folder = device.bridge.join_path(device.workspace, f"outputs_{name}")
        etdump_path = device.bridge.join_path(device.workspace, f"etdump_{name}.etdp")
        device.bridge.mkdir(output_folder)
        args = [
            f"--model_path {os.path.basename(pte_fname)}",
            f"--output_folder_path {output_folder}",
            f"--input_list_path {device.input_list_filename}",
            f"--etdump_path {etdump_path}",
            "--method_index 0",
            # Long enough that the sessions' executions overlap.
            "--iteration 100",
        ]

        def verify(log):
            assert (
                f"Setting runtime LPAI priority: {priority}" in log
            ), f"session {name} did not set LPAI priority {priority}"

        if priority is not None:
            args.append(f"--lpai_priority {priority}")
        device.bridge.run_executor(
            device.workspace,
            device.runner,
            " ".join(args),
            output_callback=None if priority is None else verify,
        )
        return output_folder

    @staticmethod
    @unpack_fixtures
    def test_concurrent_sessions(qnn_config, compile_specs):
        executorch_prog, inputs, ref_outputs = __class__._export_model(
            qnn_config, compile_specs
        )
        device_workspace = (
            f"{getattr(qnn_config, 'device_workspace', '')}_{qnn_config.backend}"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            pte_fname = os.path.join(tmp_dir, "qnn_executorch_test.pte")
            with open(pte_fname, "wb") as file:
                executorch_prog.write_to_file(file)

            device = Device(
                qnn_config=qnn_config,
                pte_path=[pte_fname],
                workspace=f"/data/local/tmp/{device_workspace}",
            )
            device.push(inputs=[inputs])

            def pull_outputs(output_folder):
                device.bridge.pull_file(output_folder, tmp_dir, recursive=True)
                local = os.path.join(tmp_dir, os.path.basename(output_folder))
                outputs = read_raw_outputs(local, ref_outputs)
                assert len(outputs) == len(ref_outputs)
                return outputs

            # A run on its own is the reference: the same quantized model on the
            # same input must give bit-identical outputs in concurrent sessions.
            baseline = pull_outputs(
                __class__._run_session(device, pte_fname, "baseline")
            )

            priorities = __class__.LPAI_PRIORITIES
            with ThreadPoolExecutor(max_workers=len(priorities)) as pool:
                sessions = list(
                    pool.map(
                        partial(__class__._run_session, device, pte_fname),
                        range(len(priorities)),
                        priorities,
                    )
                )

            for index, output_folder in enumerate(sessions):
                for actual, reference in zip(pull_outputs(output_folder), baseline):
                    assert torch.equal(
                        actual, reference
                    ), f"session {index} outputs differ from the single-session run"


class GraphSplit:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    def _test(qnn_config, compile_specs, expected):
        def callback(device: Device, pattern):
            def verify(log):
                msg = log
                assert pattern in msg, f"{pattern} in log"

            # QnnExecuTorchLogLevel.kLogLevelVerbose
            device.extra_cmds += " --log_level 4"
            device.execute(output_callback=verify)

        with expected:
            # model declaration
            model = __class__.Model()
            inputs = model.example_inputs()
            # perform ptq
            with calibrate(
                model, [inputs], make_quantizer(soc_model=qnn_config.soc_model)
            ) as model:
                executorch_prog_mgr = to_edge_transform_and_lower_to_qnn(
                    module=model,
                    inputs=inputs,
                    compiler_specs=compile_specs,
                ).to_executorch()
                # file for subgraph 0
                # delete artifact before assertion to avoid leak
                file_name = "forward_schematic.bin_sg_0.py"
                file_exist = os.path.isfile(file_name)
                if file_exist:
                    os.remove(file_name)
                assert (
                    file_exist
                ), f"{file_name} not produced; graph splitting did not run"
                # remote testing
                invoke_remote(
                    qnn_config=qnn_config,
                    executorch_prog=executorch_prog_mgr,
                    callback=partial(callback, pattern="Found blob with gpe enabled"),
                )

    @staticmethod
    @unpack_fixtures
    def test_graph_splitting(qnn_config, compile_specs, expected):
        # extend this for other backends
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: compile_specs(
                tuple(
                    {
                        "soc_model": getattr(QcomChipset, qnn_config.soc_model),
                        "use_graph_splitting": True,
                        "use_fp16": False,
                        "profile_level": 3,
                    }.items()
                )
            ),
        }

        __class__._test(
            qnn_config=qnn_config,
            compile_specs=backend_compile_specs[qnn_config.backend],
            expected=expected,
        )


class DepthFirstCut:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.relu = torch.nn.ReLU()

        def example_inputs(self):
            return (torch.randn(1, 3, 8, 8),)

        def forward(self, x):
            return self.relu(self.conv(x))

    @staticmethod
    def _write_custom_prepare_config(tmp_dir, cut_plan):
        cut_plan_path = os.path.join(tmp_dir, "cut_plan_nodes.json")
        with open(cut_plan_path, "w") as f:
            json.dump(cut_plan, f)
        lpai_custom_prepare_config_file = os.path.join(
            tmp_dir, "custom_prepare_config.json"
        )
        with open(lpai_custom_prepare_config_file, "w") as f:
            json.dump({"cut_plan": cut_plan_path}, f)
        return lpai_custom_prepare_config_file

    # Host-side QNN LPAI prepare library message confirming it actually read
    # the cut plan, rather than silently ignoring it (e.g. on an older SDK).
    _CUTTING_PLAN_PROVIDED = "Cutting plan provided"
    # dfcut_gt rejecting a cut plan surfaces as an empty context binary, which
    # trips this generic assert; narrow pytest.raises to it so an unrelated
    # AssertionError elsewhere in the pipeline doesn't get mistaken for that.
    _FAILED_TO_GENERATE_CONTEXT_BINARY = "Failed to generate Qnn context binary"

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected, cut_plan, raises):
        if is_qnn_sdk_version_less_than("2.51"):
            pytest.skip("depth-first cut requires QNN SDK 2.51 or newer")

        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        model = __class__.Model()
        inputs = model.example_inputs()
        with tempfile.TemporaryDirectory() as tmp_dir:
            lpai_custom_prepare_config_file = __class__._write_custom_prepare_config(
                tmp_dir, cut_plan
            )
            cs = compile_specs(
                tuple(
                    {
                        "soc_model": soc_model,
                        "lpai_custom_prepare_config_file": lpai_custom_prepare_config_file,
                    }.items()
                )
            )
            with capture_native_output() as captured:
                with (
                    pytest.raises(
                        raises, match=__class__._FAILED_TO_GENERATE_CONTEXT_BINARY
                    )
                    if raises
                    else nullcontext()
                ):
                    export_and_verify(
                        module=model,
                        inputs=inputs,
                        qnn_config=qnn_config,
                        quantizer=get_quantizer(qnn_config),
                        compile_specs=cs,
                        metrics=expected,
                    )
                if raises is None:
                    captured.seek(0)
                    native_output = captured.read().decode(errors="replace")
                    tail = "\n".join(native_output.splitlines()[-20:])
                    assert __class__._CUTTING_PLAN_PROVIDED in native_output, (
                        "expected the LPAI host compiler to log that the cut "
                        "plan was read, not silently ignored; last lines of "
                        f"captured native output:\n{tail}"
                    )


class Logging:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    def _get_log_pattern(backend):
        return {
            QnnExecuTorchBackendType.kHtpBackend: "QnnDsp <V>",
            QnnExecuTorchBackendType.kGpuBackend: "OpenCL",
            # looks like no special keyword appears
            QnnExecuTorchBackendType.kLpaiBackend: "",
        }[backend]

    @staticmethod
    def _test(qnn_config, compile_specs, expected, aot):
        def callback(device: Device, pattern):
            def verify(log):
                msg = log
                assert pattern in msg, f"{pattern} in log"

            # QnnExecuTorchLogLevel.kLogLevelVerbose
            device.extra_cmds += "" if aot else " --log_level 4"
            device.execute(output_callback=verify)

        with expected:
            # model declaration
            model = __class__.Model()
            inputs = model.example_inputs()
            # perform ptq
            with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
                # start lowering
                executorch_prog_mgr = to_edge_transform_and_lower_to_qnn(
                    module=model,
                    inputs=inputs,
                    compiler_specs=compile_specs,
                ).to_executorch()
                # remote testing
                invoke_remote(
                    qnn_config=qnn_config,
                    executorch_prog=executorch_prog_mgr,
                    callback=partial(
                        callback,
                        pattern=Logging._get_log_pattern(qnn_config.backend),
                    ),
                )

    @staticmethod
    @unpack_fixtures
    def test(subtests, qnn_config, compile_specs, expected):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: [
                {"soc_model": soc_model, "debug": True, "use_fp16": False},
                {"soc_model": soc_model, "debug": False, "use_fp16": False},
            ],
            QnnExecuTorchBackendType.kGpuBackend: [
                {"soc_model": soc_model, "debug": True, "online_prepare": True},
                {"soc_model": soc_model, "debug": False, "online_prepare": True},
            ],
            QnnExecuTorchBackendType.kLpaiBackend: [
                {"soc_model": soc_model, "debug": True},
                {"soc_model": soc_model, "debug": False},
            ],
        }

        for i, config in enumerate(["compile_time_option", "runtime_option"]):
            with subtests.test(msg=config):
                __class__._test(
                    qnn_config=qnn_config,
                    compile_specs=compile_specs(
                        tuple(backend_compile_specs[qnn_config.backend][i].items())
                    ),
                    expected=expected,
                    aot=config == "compile_time_option",
                )


class RuntimePriority:
    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, priority, valid):
        model = Logging.Model()
        inputs = model.example_inputs()
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
            executorch_prog = to_edge_transform_and_lower_to_qnn(
                module=model,
                inputs=inputs,
                compiler_specs=compile_specs((("soc_model", soc_model),)),
            ).to_executorch()

        def callback(device):
            def verify(log):
                assert (
                    f"Setting runtime LPAI priority: {priority}" in log
                ), "runner did not set the LPAI priority"

            device.extra_cmds += f" --lpai_priority {priority}"
            if valid:
                device.execute(output_callback=verify)
            else:
                with pytest.raises(RuntimeError):
                    device.execute()

        invoke_remote(
            qnn_config=qnn_config,
            executorch_prog=executorch_prog,
            inputs=inputs,
            callback=callback,
        )


class MultiGraph:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            hidden_dim = 8192
            self.up_proj = torch.nn.Linear(512, hidden_dim)
            self.down_proj = torch.nn.Linear(hidden_dim, 512)

        def example_inputs(self):
            return (torch.randn(1, 256, 512),)

        def forward(self, x):
            return self.down_proj(self.up_proj(x))

    @staticmethod
    def _test(qnn_config, compile_specs, expected, weight_sharing=False):
        def compile(models, compile_specs):
            graph_names = ["up_down_proj", "up_proj"]
            modules_dict = {}
            sample_inputs_dict = {}
            compile_specs_dict = {}
            inputs = models[0].example_inputs()
            for i, graph_name in enumerate(graph_names):
                with calibrate(
                    models[i],
                    [inputs],
                    get_quantizer(qnn_config),
                ) as model:
                    modules_dict[graph_name] = model
                    sample_inputs_dict[graph_name] = inputs
                    compile_specs_dict[graph_name] = compile_specs

            # start lowering
            return to_edge_transform_and_lower_to_qnn(
                module=modules_dict,
                inputs=inputs,
                compiler_specs=compile_specs_dict,
            ).to_executorch()

        model = __class__.Model()
        models = [model, model.up_proj]

        if weight_sharing:
            vanilla, weight_shared = (
                compile(models=models, compile_specs=cs) for cs in compile_specs
            )
            assert len(weight_shared.buffer) < len(
                vanilla.buffer
            ), "weight-shared PTE size is expected to be smaller or equal"
        else:
            with expected as metrics:
                for method_index in range(2):
                    with temp_attribute(qnn_config, "method_index", method_index):
                        verify_output_remote(
                            module=models[method_index],
                            inputs=model.example_inputs(),
                            executorch_prog=compile(
                                models=models, compile_specs=compile_specs
                            ),
                            metrics=metrics,
                            qnn_config=qnn_config,
                        )

    @staticmethod
    @unpack_fixtures
    def test_weight_sharing(qnn_config, compile_specs, expected):
        # extend this for other backends
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: [
                compile_specs(tuple(d.items()))
                for d in [
                    {
                        "soc_model": getattr(QcomChipset, qnn_config.soc_model),
                        "use_fp16": False,
                        "use_weight_sharing": False,
                    },
                    {
                        "soc_model": getattr(QcomChipset, qnn_config.soc_model),
                        "use_fp16": False,
                        "use_weight_sharing": True,
                    },
                ]
            ],
        }

        __class__._test(
            qnn_config=qnn_config,
            compile_specs=backend_compile_specs[qnn_config.backend],
            expected=expected,
            weight_sharing=True,
        )

    @staticmethod
    @unpack_fixtures
    def test_inference(qnn_config, compile_specs, expected):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: {
                "soc_model": soc_model,
                "use_fp16": False,
            },
            QnnExecuTorchBackendType.kGpuBackend: {
                "soc_model": soc_model,
                "online_prepare": True,
            },
            QnnExecuTorchBackendType.kLpaiBackend: {"soc_model": soc_model},
        }

        __class__._test(
            qnn_config=qnn_config,
            compile_specs=compile_specs(
                tuple(backend_compile_specs[qnn_config.backend].items())
            ),
            expected=expected,
        )


class OnlinePrepare:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: {
                "soc_model": soc_model,
                "online_prepare": True,
                "use_fp16": False,
            },
            QnnExecuTorchBackendType.kGpuBackend: {
                "soc_model": soc_model,
                "online_prepare": True,
            },
        }

        module = __class__.Model()
        export_and_verify(
            module=module,
            inputs=module.example_inputs(),
            qnn_config=qnn_config,
            quantizer=get_quantizer(qnn_config),
            compile_specs=compile_specs(
                tuple(backend_compile_specs[qnn_config.backend].items())
            ),
            metrics=expected,
        )


class DumpQnnGraph:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        with tempfile.TemporaryDirectory() as dump_dir:
            backend_compile_specs = {
                QnnExecuTorchBackendType.kHtpBackend: {
                    "soc_model": soc_model,
                    "dump_qnn_graph_path": dump_dir,
                    "use_fp16": False,
                },
                QnnExecuTorchBackendType.kLpaiBackend: {
                    "soc_model": soc_model,
                    "dump_qnn_graph_path": dump_dir,
                    "target_env": QnnExecuTorchLpaiTargetEnv.kX86,
                },
            }

            module = __class__.Model()
            export_and_verify(
                module=module,
                inputs=module.example_inputs(),
                qnn_config=qnn_config,
                quantizer=get_quantizer(qnn_config),
                compile_specs=compile_specs(
                    tuple(backend_compile_specs[qnn_config.backend].items())
                ),
                metrics=expected,
            )
            validate_dlc(f"{dump_dir}/forward_0.dlc")

    class MultiPartitionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(2, 2, kernel_size=3, padding=1)
            self.conv2 = torch.nn.Conv2d(2, 2, kernel_size=3, padding=1)
            self.conv3 = torch.nn.Conv2d(2, 2, kernel_size=3, padding=1)
            self.relu = torch.nn.ReLU()

        def example_inputs(self):
            return (torch.randn(1, 2, 4, 4),)

        def forward(self, x):
            a = self.relu(self.conv1(x))
            b = self.relu(self.conv2(a))
            return self.conv3(b)

    @staticmethod
    def test_multi_partition(compile_specs):
        with tempfile.TemporaryDirectory() as dump_dir:
            cs = compile_specs(
                (
                    ("soc_model", QcomChipset.SM8650),
                    ("use_fp16", True),
                    ("dump_qnn_graph_path", dump_dir),
                )
            )
            model = DumpQnnGraph.MultiPartitionModel()
            # The excluded node sits between conv1/conv2, splitting the
            # sequential chain into two disconnected delegate partitions.
            to_edge_transform_and_lower_to_qnn(
                module=model,
                inputs=model.example_inputs(),
                compiler_specs=cs,
                skip_node_id_set={"aten_convolution_default_1"},
            ).to_executorch()
            validate_dlc(f"{dump_dir}/forward_0.dlc")
            validate_dlc(f"{dump_dir}/forward_1.dlc")

    class MultiMethodModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up_proj = torch.nn.Linear(512, 8192)
            self.down_proj = torch.nn.Linear(8192, 512)

        def example_inputs(self):
            return (torch.randn(1, 4, 512),)

        def forward(self, x):
            return self.down_proj(self.up_proj(x))

    @staticmethod
    def test_multi_method(compile_specs):
        with tempfile.TemporaryDirectory() as dump_dir:
            cs = compile_specs(
                (
                    ("soc_model", QcomChipset.SM8650),
                    ("use_fp16", True),
                    ("dump_qnn_graph_path", dump_dir),
                )
            )
            model = DumpQnnGraph.MultiMethodModel()
            inputs = model.example_inputs()
            graph_names = ["up_down_proj", "up_proj"]
            modules_dict = {"up_down_proj": model, "up_proj": model.up_proj}
            sample_inputs_dict = {name: inputs for name in graph_names}
            compiler_specs_dict = {name: cs for name in graph_names}
            to_edge_transform_and_lower_to_qnn(
                module=modules_dict,
                inputs=sample_inputs_dict,
                compiler_specs=compiler_specs_dict,
            ).to_executorch()
            for graph_name in graph_names:
                validate_dlc(f"{dump_dir}/{graph_name}_0.dlc")


class Performance:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    def _test(qnn_config, compile_specs, expected, aot):
        # extend this for other backends
        def callback_htp(device: Device, voltage):
            def verify(log):
                msg = log
                # refer to HtpDevice.cpp for the following values
                min_voltage = f"coreVoltageCornerMin {voltage}"
                assert min_voltage in msg, f"expecting '{min_voltage}' in log"

            # high power saver mode
            device.extra_cmds += "" if aot else " --htp_performance_mode 6"
            device.execute(output_callback=verify)

        # TODO: extend performance check for following backends
        def callback_gpu(device: Device):
            device.execute()

        def callback_lpai(device: Device):
            device.execute()

        with expected:
            # model declaration
            model = __class__.Model()
            inputs = model.example_inputs()
            # perform ptq
            with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
                # start lowering
                executorch_prog_mgr = to_edge_transform_and_lower_to_qnn(
                    module=model,
                    inputs=inputs,
                    compiler_specs=compile_specs,
                ).to_executorch()
                dispatcher = {
                    QnnExecuTorchBackendType.kHtpBackend: callback_htp,
                    QnnExecuTorchBackendType.kGpuBackend: callback_gpu,
                    QnnExecuTorchBackendType.kLpaiBackend: callback_lpai,
                }
                # remote testing
                invoke_remote(
                    qnn_config=qnn_config,
                    executorch_prog=executorch_prog_mgr,
                    callback=(
                        partial(dispatcher[qnn_config.backend], voltage=80)
                        if qnn_config.backend == QnnExecuTorchBackendType.kHtpBackend
                        else dispatcher[qnn_config.backend]
                    ),
                )

    @staticmethod
    @unpack_fixtures
    def test(subtests, qnn_config, compile_specs, expected):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: [
                # compile_time option
                {
                    "soc_model": soc_model,
                    "debug": True,
                    "use_fp16": False,
                    "htp_performance_mode": QnnExecuTorchHtpPerformanceMode.kHtpHighPowerSaver,
                },
                # runtime_option (performance mode defaults to kHtpBurst)
                {"soc_model": soc_model, "debug": True, "use_fp16": False},
            ],
            QnnExecuTorchBackendType.kGpuBackend: [
                # compile_time option: set low perf hint to GPU
                {
                    "soc_model": soc_model,
                    "online_prepare": True,
                    "performance_mode": QnnExecuTorchGpuPerformanceMode.kGpuPerfHintLow,
                },
                # runtime_option: scaffold — GPUruntime perf hint not yet wired in C++
                # TODO: extend GPU runtime to accept dynamic performance settings
                {
                    "soc_model": soc_model,
                    "debug": True,
                    "online_prepare": True,
                },
            ],
            QnnExecuTorchBackendType.kLpaiBackend: [
                {
                    "soc_model": soc_model,
                    "fps": 30,
                    "ftrt_ratio": 10,
                    "client_perf_type": QnnExecuTorchLpaiClientPerf.kRealTime,
                },
                # runtime_option: scaffold — LPAI runtime perf hint not yet wired in C++
                # TODO: extend LPAI runtime to accept dynamic performance settings
                {"soc_model": soc_model, "debug": True},
            ],
        }

        for i, config in enumerate(["compile_time_option", "runtime_option"]):
            with subtests.test(msg=config):
                __class__._test(
                    qnn_config=qnn_config,
                    compile_specs=compile_specs(
                        tuple(backend_compile_specs[qnn_config.backend][i].items())
                    ),
                    expected=expected,
                    aot=config == "compile_time_option",
                )


class Profile:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv2d = torch.nn.Conv2d(
                in_channels=32,
                out_channels=32,
                kernel_size=3,
            )
            self.relu = torch.nn.ReLU()

        def example_inputs(self):
            return (torch.randn(1, 32, 36, 36),)

        def forward(self, x):
            return self.relu(self.conv2d(x))

    @staticmethod
    def _test(qnn_config, compile_specs, expected, aot):
        def callback(device: Device, executorch_prog_mgr, expected_profile_events):
            with tempfile.TemporaryDirectory() as tmp_dir:
                etdump_path = f"{tmp_dir}/etdump.etdp"
                etrecord_path = f"{tmp_dir}/etrecord.bin"

                device.extra_cmds += "" if aot else " --profile_level 2"
                device.execute()
                device.pull_etdump(output_path=etdump_path)

                executorch_prog_mgr.get_etrecord().save(etrecord_path)
                inspector = Inspector(
                    etdump_path=etdump_path,
                    etrecord=etrecord_path,
                    source_time_scale=TimeScale.CYCLES,
                    target_time_scale=TimeScale.CYCLES,
                )
                assert len(inspector.to_dataframe().index) >= expected_profile_events, (
                    f"unexpected number of profile events, expecting "
                    f"{expected_profile_events}, but has {len(inspector.to_dataframe().index)} events.",
                )

        with expected:
            # model declaration
            model = __class__.Model()
            inputs = model.example_inputs()
            # perform ptq
            with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
                # start lowering
                executorch_prog_mgr = to_edge_transform_and_lower_to_qnn(
                    module=model,
                    inputs=inputs,
                    compiler_specs=compile_specs,
                    generate_etrecord=True,
                ).to_executorch()
                # remote testing
                invoke_remote(
                    qnn_config=qnn_config,
                    executorch_prog=executorch_prog_mgr,
                    callback=partial(
                        callback,
                        executorch_prog_mgr=executorch_prog_mgr,
                        expected_profile_events=2,
                    ),
                )

    @staticmethod
    @unpack_fixtures
    def test(subtests, qnn_config, compile_specs, expected):
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: [
                # compile_time option
                {
                    "soc_model": soc_model,
                    "profile_level": QnnExecuTorchProfileLevel.kProfileDetailed,
                    "use_fp16": False,
                },
                # runtime_option
                {"soc_model": soc_model, "use_fp16": False},
            ],
            QnnExecuTorchBackendType.kGpuBackend: [
                # compile_time option
                {
                    "soc_model": soc_model,
                    "profile_level": QnnExecuTorchProfileLevel.kProfileDetailed,
                    "online_prepare": True,
                },
                # runtime_option
                {"soc_model": soc_model, "online_prepare": True},
            ],
            QnnExecuTorchBackendType.kLpaiBackend: [
                # compile_time option
                {
                    "soc_model": soc_model,
                    "profile_level": QnnExecuTorchProfileLevel.kProfileDetailed,
                },
                # runtime_option
                {"soc_model": soc_model},
            ],
        }

        for i, config in enumerate(["compile_time_option", "runtime_option"]):
            with subtests.test(msg=config):
                __class__._test(
                    qnn_config=qnn_config,
                    compile_specs=compile_specs(
                        tuple(backend_compile_specs[qnn_config.backend][i].items())
                    ),
                    expected=expected,
                    aot=config == "compile_time_option",
                )


class Saver:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected):
        from executorch.backends.qualcomm.serialization.qc_schema_serialize import (
            flatbuffer_to_option,
            option_to_flatbuffer,
        )

        # saver=True is a top-level QnnExecuTorchOptions field; works across backends
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: {
                "soc_model": soc_model,
                "saver": True,
                "use_fp16": False,
            },
            QnnExecuTorchBackendType.kGpuBackend: {
                "soc_model": soc_model,
                "saver": True,
                "online_prepare": True,
            },
            QnnExecuTorchBackendType.kLpaiBackend: {
                "soc_model": soc_model,
                "saver": True,
            },
        }

        with expected:
            # model declaration
            model = __class__.Model()
            inputs = model.example_inputs()
            # perform ptq
            with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
                # start lowering
                with tempfile.TemporaryDirectory() as tmp_dir:
                    # hack saver output folder
                    cs = compile_specs(
                        tuple(backend_compile_specs[qnn_config.backend].items())
                    )
                    option = flatbuffer_to_option(cs[0].value)
                    option.saver_output_dir = f"{tmp_dir}/saver_output"
                    cs[0].value = option_to_flatbuffer(option)
                    with pytest.raises(SystemExit):
                        to_edge_transform_and_lower_to_qnn(
                            module=model,
                            inputs=inputs,
                            compiler_specs=cs,
                        )
                    assert all(
                        os.path.isfile(f)
                        for f in [
                            f"{tmp_dir}/saver_output/params.bin",
                            f"{tmp_dir}/saver_output/saver_output.c",
                        ]
                    )


class SharedBuffer:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def example_inputs(self):
            return (torch.randn(1, 2, 3, 4),)

        def forward(self, x):
            return torch.nn.ReLU()(x)

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected):
        # shared_buffer=True is a top-level QnnExecuTorchOptions field; works across backends
        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: {
                "soc_model": soc_model,
                "shared_buffer": True,
                "use_fp16": False,
            },
            QnnExecuTorchBackendType.kGpuBackend: {
                "soc_model": soc_model,
                "shared_buffer": True,
                "online_prepare": True,
            },
            QnnExecuTorchBackendType.kLpaiBackend: {
                "soc_model": soc_model,
                "shared_buffer": True,
            },
        }

        module = __class__.Model()
        qnn_config.shared_buffer = True

        def verify(log):
            assert "Shared buffer initialized via libcdsprpc" in log

        export_and_verify(
            module=module,
            inputs=module.example_inputs(),
            qnn_config=qnn_config,
            quantizer=get_quantizer(qnn_config),
            compile_specs=compile_specs(
                tuple(backend_compile_specs[qnn_config.backend].items())
            ),
            metrics=expected,
            output_callback=verify,
        )


class SpillFill:
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            hidden_dim = 8192
            self.up_proj = torch.nn.ModuleList(
                [torch.nn.Linear(512, hidden_dim) for _ in range(3)]
            )
            self.down_proj = torch.nn.ModuleList(
                [torch.nn.Linear(hidden_dim, 512) for _ in range(3)]
            )

        def example_inputs(self):
            return (torch.randn(1, 256, 512),)

        def forward(self, x):
            up_proj = [linear(x) for linear in self.up_proj]
            return reduce(
                mul, [linear(up_proj[i]) for i, linear in enumerate(self.down_proj)]
            )

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected):
        # extend this for other backends
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: compile_specs(
                tuple(
                    {
                        "soc_model": getattr(QcomChipset, qnn_config.soc_model),
                        "use_multi_contexts": True,
                        "use_fp16": False,
                    }.items()
                )
            ),
        }

        with expected:
            # perform ptq
            model = __class__.Model()
            inputs = model.example_inputs()
            with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
                # start lowering
                edge_prog_mgr = to_edge_transform_and_lower_to_qnn(
                    module=model,
                    inputs=inputs,
                    compiler_specs=backend_compile_specs[qnn_config.backend],
                )
                max_spill_fill_size = update_spill_fill_size(
                    edge_prog_mgr.exported_program()
                )
                assert max_spill_fill_size > 0


class TensorDump:
    # Simple Conv2d+ReLU model that is supported by all backends
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.relu = torch.nn.ReLU()

        def example_inputs(self):
            return (torch.randn(1, 3, 8, 8),)

        def forward(self, x):
            return self.relu(self.conv(x))

    @staticmethod
    @unpack_fixtures
    def test(qnn_config, compile_specs, expected):
        def callback(device: Device, debugger, expected_compared_events):
            with tempfile.TemporaryDirectory() as tmp_dir:
                etdump_path = f"{tmp_dir}/etdump.etdp"
                debug_output_path = f"{tmp_dir}/debug_output.bin"
                device.execute()
                device.pull_debug_output(
                    etdump_path=etdump_path, debug_buffer_path=debug_output_path
                )
                debugger.setup_inspector(
                    etdump_path=etdump_path,
                    debug_buffer_path=debug_output_path,
                )
                comparator = debugger.create_comparator(QcomCosineSimilarityComparator)
                numeric_results = debugger.inspector.calculate_numeric_gap(
                    distance=comparator,
                    reference_graph=debugger.reference_graph_name,
                )
                numeric_results = numeric_results.set_index("runtime_debug_handle")
                assert len(numeric_results) == expected_compared_events, (
                    f"unexpected number of compared events, expecting "
                    f"{expected_compared_events}, but has {len(numeric_results)} events."
                )
                for _, row in numeric_results.iterrows():
                    assert comparator.is_valid_score(row.gap[0]), (
                        f"Node {row.aot_ops} is failing "
                        f"{comparator.metric_name()} test, {row.gap[0]} is lower "
                        f"than {comparator.threshold}."
                    )

        soc_model = getattr(QcomChipset, qnn_config.soc_model)
        # dump_intermediate_outputs=True is a top-level QnnExecuTorchOptions field; works across backends
        backend_compile_specs = {
            QnnExecuTorchBackendType.kHtpBackend: {
                "soc_model": soc_model,
                "dump_intermediate_outputs": True,
                "use_fp16": False,
            },
            QnnExecuTorchBackendType.kGpuBackend: {
                "soc_model": soc_model,
                "dump_intermediate_outputs": True,
                "online_prepare": True,
            },
            QnnExecuTorchBackendType.kLpaiBackend: {
                "soc_model": soc_model,
                "dump_intermediate_outputs": True,
            },
        }

        with expected:
            # perform ptq
            model = __class__.Model()
            inputs = model.example_inputs()
            with calibrate(model, [inputs], get_quantizer(qnn_config)) as model:
                # start lowering
                executorch_prog_mgr = to_edge_transform_and_lower_to_qnn(
                    module=model,
                    inputs=inputs,
                    compiler_specs=compile_specs(
                        tuple(backend_compile_specs[qnn_config.backend].items())
                    ),
                    generate_etrecord=True,
                ).to_executorch()

                with tempfile.TemporaryDirectory() as etrecord_dir:
                    etrecord_path = f"{etrecord_dir}/etrecord.bin"
                    etrecord = executorch_prog_mgr.get_etrecord()
                    debugger = QNNIntermediateDebugger(inputs)
                    debugger.set_etrecord_file_path(etrecord_path)
                    debugger.set_edge_ep(
                        edge_ep=etrecord.graph_map[debugger.reference_graph_name]
                    )
                    etrecord.update_representative_inputs(debugger.sample_input)
                    etrecord.save(etrecord_path)

                    # remote testing
                    qnn_config.dump_intermediate_outputs = True
                    invoke_remote(
                        qnn_config=qnn_config,
                        executorch_prog=executorch_prog_mgr,
                        inputs=inputs,
                        # conv + relu = 2 intermediate outputs
                        callback=partial(
                            callback,
                            debugger=debugger,
                            expected_compared_events=2,
                        ),
                    )


class Fcb:
    @staticmethod
    def compiler_spec_preserves_targets(fcb_compile_specs):
        soc_models = (QcomChipset.SM8650, QcomChipset.SM8750)
        option = flatbuffer_to_option(fcb_compile_specs(soc_models)[0].value)

        assert [
            target.soc_info.soc_model for target in option.target_options.targets
        ] == list(soc_models)

    @staticmethod
    def manager_cache_is_keyed_by_soc(monkeypatch):
        managers = [Mock(), Mock(), Mock()]
        for manager in managers:
            manager.InitBackend.return_value = Mock(value=0)

        monkeypatch.setattr(qnn_manager_lifecycle, "setup_qnn_sdk", lambda: None)
        monkeypatch.setattr(
            qnn_manager_lifecycle, "disable_mkldnn_on_amd", lambda: None
        )
        create = Mock(side_effect=managers)
        monkeypatch.setattr(qnn_manager_lifecycle.PyQnnManager, "QnnManager", create)
        registry = qnn_manager_lifecycle.QnnManagerRegistry()
        first = registry.get_or_create_qnn_manager(
            QnnExecuTorchBackendType.kHtpBackend, b"first", QcomChipset.SM8650
        )
        second = registry.get_or_create_qnn_manager(
            QnnExecuTorchBackendType.kHtpBackend, b"second", QcomChipset.SM8750
        )
        third = registry.get_or_create_qnn_manager(
            QnnExecuTorchBackendType.kHtpBackend, b"third", QcomChipset.SM8650
        )

        assert create.call_count == 2
        assert len(registry._registry) == 2
        assert first is not second
        assert first is third

    @staticmethod
    def dlc_handle_enforces_lifetime_and_owner(fcb_compile_specs):
        soc_models = (QcomChipset.SM8650, QcomChipset.SM8750)
        compile_specs = fcb_compile_specs(soc_models)

        with qnn_manager_lifecycle.QnnManagerContext({"forward": compile_specs}):
            owner = qnn_manager_lifecycle.get_current_qnn_manager(
                compile_specs, QcomChipset.SM8650
            )
            other = qnn_manager_lifecycle.get_current_qnn_manager(
                compile_specs, QcomChipset.SM8750
            )
            assert not hasattr(owner, "FreeDlc")
            with pytest.raises(TypeError):
                owner.GetDlcBinary(0)

            handle = owner.CreateDlc()
            with pytest.raises(RuntimeError, match="test exception"):
                with handle:
                    with pytest.raises(RuntimeError, match="creating manager"):
                        other.GetDlcBinary(handle)
                    raise RuntimeError("test exception")

            with pytest.raises(RuntimeError, match="already been freed"):
                owner.GetDlcBinary(handle)

    @staticmethod
    def dump_context_writes_stripped_dlc(fcb_compile_specs):
        compile_specs = fcb_compile_specs((QcomChipset.SM8650, QcomChipset.SM8750))
        exec_prog = to_edge_transform_and_lower_to_qnn(
            torch.nn.ReLU(), (torch.randn(1, 3, 4, 4),), compile_specs
        ).to_executorch()
        delegate = exec_prog.executorch_program.execution_plan[0].delegates[0]
        wrapped_dlc = exec_prog.executorch_program.backend_delegate_data[
            delegate.processed.index
        ].data
        dlc = bytes(PyQnnManagerAdaptor.StripProtocol(wrapped_dlc))

        with tempfile.TemporaryDirectory() as tmp_dir:
            pte_path = f"{tmp_dir}/model.pte"
            with open(pte_path, "wb") as f:
                exec_prog.write_to_file(f)
            [dlc_path] = dump_context_from_pte(pte_path)
            assert dlc_path.endswith(".dlc")
            with open(dlc_path, "rb") as f:
                assert f.read() == dlc

    @staticmethod
    def dump_qnn_graph_writes_supplementary_dlc(fcb_compile_specs):
        with tempfile.TemporaryDirectory() as dump_dir:
            compile_specs = fcb_compile_specs(
                (QcomChipset.SM8650, QcomChipset.SM8750), dump_qnn_graph_path=dump_dir
            )
            to_edge_transform_and_lower_to_qnn(
                torch.nn.ReLU(), (torch.randn(1, 3, 4, 4),), compile_specs
            ).to_executorch()
            validate_dlc(f"{dump_dir}/forward_0.dlc")

    @staticmethod
    @unpack_fixtures
    def e2e(qnn_config, fcb_compile_specs, expected):
        if qnn_config.build_folder == "build-x86":
            pytest.skip("FCB execution requires an Android HTP target")

        selected_soc = getattr(QcomChipset, qnn_config.soc_model)
        soc_models = tuple(fcb_target_socs(selected_soc))
        module = torch.nn.ReLU()
        inputs = (torch.randn(1, 3, 4, 4),)
        with expected as metrics:
            export_and_verify(
                module=module,
                inputs=inputs,
                qnn_config=qnn_config,
                quantizer=None,
                compile_specs=fcb_compile_specs(soc_models),
                metrics=metrics,
            )

    @staticmethod
    @unpack_fixtures
    def reference_weight_sharing_reduces_pte_size(qnn_config, fcb_compile_specs):
        if qnn_config.build_folder == "build-x86":
            pytest.skip("FCB reference-weight sharing requires an Android HTP target")

        module, inputs = make_fcb_weight_sharing_model()
        soc_models = tuple(fcb_target_socs(getattr(QcomChipset, qnn_config.soc_model)))
        shared = lower_fcb_weight_sharing_model(
            module, inputs, fcb_compile_specs(soc_models, True)
        )
        unshared = lower_fcb_weight_sharing_model(
            module, inputs, fcb_compile_specs(soc_models, False)
        )

        assert len(shared.buffer) < len(unshared.buffer)

    @staticmethod
    @unpack_fixtures
    def reference_weight_sharing_e2e(qnn_config, fcb_compile_specs, expected):
        if qnn_config.build_folder == "build-x86":
            pytest.skip("FCB reference-weight sharing requires an Android HTP target")

        module, inputs = make_fcb_weight_sharing_model()
        soc_models = tuple(fcb_target_socs(getattr(QcomChipset, qnn_config.soc_model)))
        with expected as metrics:
            export_and_verify(
                module=module,
                inputs=inputs,
                qnn_config=qnn_config,
                quantizer=None,
                compile_specs=fcb_compile_specs(soc_models, True),
                metrics=metrics,
            )
