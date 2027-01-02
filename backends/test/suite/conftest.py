# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
from typing import Any

import pytest
import torch

from executorch.backends.test.suite.flow import all_flows, TestFlow
from executorch.backends.test.suite.reporting import _sum_op_counts
from executorch.backends.test.suite.runner import run_test


# Per-test timeouts in seconds. Can be overridden with the
# EXECUTORCH_MODELS_TEST_TIMEOUT_S and EXECUTORCH_OPERATORS_TEST_TIMEOUT_S
# environment variables (e.g. for slower platforms).
FLOW_TEST_CASE_TIMEOUTS = {
    "backends/test/suite/models/": int(
        os.environ.get("EXECUTORCH_MODELS_TEST_TIMEOUT_S", 1200)
    ),
    "backends/test/suite/operators/": int(
        os.environ.get("EXECUTORCH_OPERATORS_TEST_TIMEOUT_S", 120)
    ),
}


def pytest_addoption(parser, pluginmanager):
    pluginmanager.import_plugin("executorch.backends.test.zephyr_bundleio")


def pytest_collection_modifyitems(config, items):
    for item in items:
        callspec = getattr(item, "callspec", None)
        if callspec is not None:
            flow = callspec.params.get("test_runner")
            if isinstance(flow, TestFlow):
                test_name = item.originalname or item.name
                should_skip, reason = flow.should_skip_test(test_name, callspec.params)
                if should_skip:
                    item.add_marker(pytest.mark.skip(reason))
                elif flow.should_xfail_test(item.name):
                    item.add_marker(
                        pytest.mark.xfail(
                            reason=f"Expected to fail by {flow.name} xfail_patterns",
                            strict=True,
                        )
                    )

        item_path = str(getattr(item, "path", ""))
        for suite_prefix, timeout_s in FLOW_TEST_CASE_TIMEOUTS.items():
            if suite_prefix in item_path:
                item.add_marker(pytest.mark.timeout(timeout_s))
                break


def pytest_configure(config):
    from executorch.backends.test import zephyr_bundleio

    flows = all_flows()
    runner = zephyr_bundleio.runner
    if runner is not None:
        # Backend integrations opt in by declaring a target on their flows.
        flows = {
            name: flow
            for name, flow in flows.items()
            if flow.zephyr_target
            and runner.session.default_target(flow.zephyr_target) is not None
        }
        if not flows:
            raise pytest.UsageError(
                f"No test flow supports Zephyr BundleIO on {runner.session.board}."
            )
    config._test_flows = flows

    backends = set()

    for flow in config._test_flows.values():
        config.addinivalue_line(
            "markers",
            f"flow_{flow.name}: mark a test as testing the {flow.name} flow",
        )

        if flow.backend not in backends:
            config.addinivalue_line(
                "markers",
                f"backend_{flow.backend}: mark a test as testing the {flow.backend} backend",
            )
            backends.add(flow.backend)


class TestRunner:
    def __init__(self, flow, test_name, test_base_name):
        self._flow = flow
        self._test_name = test_name
        self._test_base_name = test_base_name
        self._subtest = 0
        self._results = []
        self._artifact_dir = self._resolve_artifact_dir()

    def _resolve_artifact_dir(self) -> str | None:
        base = os.environ.get("GOLDEN_ARTIFACTS_DIR")
        if not base:
            return None
        return os.path.join(base, self._flow.name)

    def lower_and_run_model(
        self,
        model: torch.nn.Module,
        inputs: Any,
        generate_random_test_inputs=True,
        dynamic_shapes=None,
    ):
        run_summary = run_test(
            model,
            inputs,
            self._flow,
            self._test_name,
            self._test_base_name,
            self._subtest,
            None,
            generate_random_test_inputs=generate_random_test_inputs,
            dynamic_shapes=dynamic_shapes,
            artifact_dir=self._artifact_dir,
        )

        self._subtest += 1
        self._results.append(run_summary)

        if not run_summary.result.is_success():
            if run_summary.result.is_backend_failure():
                raise RuntimeError("Test failure.") from run_summary.error
            else:
                # Non-backend failure indicates a bad test. Mark as skipped.
                pytest.skip(
                    f"Test failed for reasons other than backend failure. Error: {run_summary.error}"
                )


def pytest_generate_tests(metafunc):
    if "test_runner" in metafunc.fixturenames:
        metafunc.parametrize(
            "test_runner",
            [
                pytest.param(
                    flow,
                    marks=[
                        getattr(pytest.mark, f"flow_{flow.name}"),
                        getattr(pytest.mark, f"backend_{flow.backend}"),
                    ],
                )
                for flow in metafunc.config._test_flows.values()
            ],
            indirect=True,
            ids=str,
        )


@pytest.fixture
def test_runner(request):
    flow = request.param
    return TestRunner(flow, request.node.name, request.node.originalname)


@pytest.hookimpl(optionalhook=True)
def pytest_json_runtest_metadata(item, call):
    # Store detailed results in the test report under the metadata key.
    metadata = {"subtests": []}

    if hasattr(item, "funcargs") and "test_runner" in item.funcargs:
        runner_instance = item.funcargs["test_runner"]

        for record in runner_instance._results:
            subtest_metadata = {}

            error_message = ""
            if record.error is not None:
                error_str = str(record.error)
                if len(error_str) > 400:
                    error_message = error_str[:200] + "..." + error_str[-200:]
                else:
                    error_message = error_str

            subtest_metadata["Test ID"] = record.name
            subtest_metadata["Test Case"] = record.base_name
            subtest_metadata["Subtest"] = record.subtest_index
            subtest_metadata["Flow"] = record.flow
            subtest_metadata["Result"] = record.result.to_short_str()
            subtest_metadata["Result Detail"] = record.result.to_detail_str()
            subtest_metadata["Error"] = error_message
            subtest_metadata["Delegated"] = "True" if record.is_delegated() else "False"
            subtest_metadata["Quantize Time (s)"] = (
                f"{record.quantize_time.total_seconds():.3f}"
                if record.quantize_time
                else None
            )
            subtest_metadata["Lower Time (s)"] = (
                f"{record.lower_time.total_seconds():.3f}"
                if record.lower_time
                else None
            )

            for output_idx, error_stats in enumerate(record.tensor_error_statistics):
                subtest_metadata[f"Output {output_idx} Error Max"] = (
                    f"{error_stats.error_max:.3f}"
                )
                subtest_metadata[f"Output {output_idx} Error MAE"] = (
                    f"{error_stats.error_mae:.3f}"
                )
                subtest_metadata[f"Output {output_idx} SNR"] = f"{error_stats.sqnr:.3f}"

            subtest_metadata["Delegated Nodes"] = _sum_op_counts(
                record.delegated_op_counts
            )
            subtest_metadata["Undelegated Nodes"] = _sum_op_counts(
                record.undelegated_op_counts
            )
            if record.delegated_op_counts:
                subtest_metadata["Delegated Ops"] = dict(record.delegated_op_counts)
            if record.undelegated_op_counts:
                subtest_metadata["Undelegated Ops"] = dict(record.undelegated_op_counts)
            subtest_metadata["PTE Size (Kb)"] = (
                f"{record.pte_size_bytes / 1000.0:.3f}" if record.pte_size_bytes else ""
            )

            metadata["subtests"].append(subtest_metadata)
    return metadata


@pytest.hookimpl(optionalhook=True)
def pytest_json_modifyreport(json_report):
    # Post-process the report, mainly to populate metadata for crashed tests. The runtest_metadata
    # hook doesn't seem to be called when there's a native crash, but xdist still creates a report
    # entry.

    for test_data in json_report["tests"]:
        if "metadata" not in test_data:
            test_data["metadata"] = {}
        metadata = test_data["metadata"]
        if "subtests" not in metadata:
            metadata["subtests"] = []
        subtests = metadata["subtests"]

        # Native crashes are recorded differently and won't have the full metadata.
        # Pytest-xdist records crash info under the "???" key.
        if "???" in test_data:
            test_id = test_data["nodeid"].removeprefix("::")  # Remove leading ::
            test_base_id = test_id.split("[")[
                0
            ]  # Strip parameterization to get the base test case
            params = test_id[len(test_base_id) + 1 : -1].split("-")
            flow = params[0]

            crashed_test_meta = {
                "Test ID": test_id,
                "Test Case": test_base_id,
                "Flow": flow,
                "Result": "Fail",
                "Result Detail": "Process Crash",
                "Error": test_data["???"].get("longrepr", "Process crashed."),
            }
            subtests.append(crashed_test_meta)
