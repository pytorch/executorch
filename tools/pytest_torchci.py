# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Configure HUD test-run reporting for opted-in CI jobs."""

import importlib
import os

import pytest


_TORCHCI_PLUGIN = "torch.testing._internal.torchci.plugin"


def _torchci_preflight(env):
    """Why PyTorch's test-run reporter cannot run in this CI job, or None.

    linux_job_v3 sets RUNNER_TEST_RUN_REPORTS_DIR only for jobs that opt in.
    """
    try:
        importlib.import_module(_TORCHCI_PLUGIN)
        report = importlib.import_module("torch.testing._internal.torchci.report")
        if report.SCHEMA_VERSION != "1.0":
            raise RuntimeError("requires report schema 1.0")
        if tuple(map(int, pytest.__version__.split(".")[:2])) < (7, 3):
            raise RuntimeError("requires pytest >= 7.3")
        job_id = env.get("JOB_ID", "")
        if not job_id.isdigit() or int(job_id) <= 0:
            raise RuntimeError("requires a positive JOB_ID")
        if not env.get("GITHUB_REPOSITORY"):
            raise RuntimeError("requires GITHUB_REPOSITORY")
    except Exception as error:
        return error
    return None


def _torchci_warn(config, error):
    line = f"::warning::torchci: test-run reports disabled: {error}"
    try:
        reporter = config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(line)
            return
    except Exception:
        pass  # Fall back to stdout below; a warning must not fail the run.
    print(line)


# trylast: pytest's terminal reporter registers in its own pytest_configure.
@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    # Registered here rather than with pytest_plugins, which pytest rejects in a
    # conftest.py it loads after startup. Reporting is best-effort, as in
    # PyTorch: any failure only disables the report and never fails the tests.
    env = os.environ
    if not env.get("RUNNER_TEST_RUN_REPORTS_DIR"):
        return
    error = _torchci_preflight(env)
    try:
        if error is None:
            if not config.getoption("torchci_report_prefix", None):
                config.option.torchci_report_prefix = os.path.join(
                    env["RUNNER_TEST_RUN_REPORTS_DIR"],
                    env.get("TORCHCI_REPORT_NAME", "pytest"),
                )
            config.pluginmanager.import_plugin(_TORCHCI_PLUGIN)
        elif not env.get("PYTEST_XDIST_WORKER"):
            _torchci_warn(config, error)
    except Exception as e:
        if not env.get("PYTEST_XDIST_WORKER"):
            _torchci_warn(config, e)
