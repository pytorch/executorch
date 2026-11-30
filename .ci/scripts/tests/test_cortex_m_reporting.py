# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = "backends/arm/test/pytest.ini"
SUITE = "backends/cortex_m/test"
HELPER = ".ci/scripts/torchci-report-args.sh"
PLUGIN = "torch.testing._internal.torchci.plugin"

# A separate RNG stands in for torch; record every seed call, not just the
# final samples, so accidentally loading the root seed hook is observable.
TORCH = """
import json
import os
import random
_rng = random.Random()
def manual_seed(seed):
    _rng.seed(seed)
    with open(os.environ['SEED_TRACE'], 'a') as stream:
        stream.write(json.dumps(seed) + '\\n')
def rand():
    return _rng.random()
"""
TARGET = """
from types import SimpleNamespace
class CortexMTargetConfig:
    @classmethod
    def from_target_string(cls, target):
        return SimpleNamespace(target_string=target)
"""
SMOKE = """
import json
import os
import random
import pytest
import torch
DATA = (random.random(), torch.rand())
def test_fixed_data(cortex_m_target):
    expected = random.Random(int(os.environ['TEST_SEED'])).random()
    assert DATA == (expected, expected)
    assert random.random() == expected
    assert torch.rand() == expected
    with open(os.environ['SAMPLE_TRACE'], 'a') as stream:
        stream.write(json.dumps([DATA, expected, cortex_m_target.target_string]) + '\\n')
@pytest.mark.skip(reason='fixed skip')
def test_skip():
    pass
@pytest.mark.xfail(reason='fixed xfail')
def test_xfail():
    assert False
def test_optional_failure():
    assert os.environ.get('SMOKE_MODE') != 'failure'
"""
OBSERVER = """
import json
import os
from pathlib import Path
def pytest_sessionfinish(session):
    config = session.config
    state = {
        'root': str(config.rootpath),
        'config': str(config.inipath),
        'confcutdir': str(config.pluginmanager._confcutdir),
        'conftests': sorted(str(p.__file__) for p in config.pluginmanager._conftest_plugins),
        'selected': [(str(i.path.relative_to(Path.cwd())), i.name) for i in session.items],
        'nodeids': [i.nodeid for i in session.items],
        'cache': str(config.cache._cachedir),
        'addopts': config.getini('addopts'),
        'pythonpath': [str(p) for p in config.getini('pythonpath')],
    }
    Path(os.environ['STATE']).write_text(json.dumps(state))
"""
# Mock only the reporting dependency, not pytest or Cortex-M's real conftest.
# Match the upstream Python identity's Module.nodeid rule.
REPORTER = """
import json
from pathlib import Path
import pytest
from . import report
def pytest_addoption(parser):
    parser.addoption('--torchci-report-prefix')
def pytest_configure(config):
    prefix = config.getoption('torchci_report_prefix')
    if prefix and not config.getoption('collectonly'):
        config.pluginmanager.register(Writer(prefix))
class Writer:
    def __init__(self, prefix):
        self.path = Path(prefix + '.report.jsonl')
    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        result = yield
        if call.when == 'call' and result.excinfo is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a') as stream:
                stream.write(json.dumps({
                    'type': 'run',
                    'file': item.getparent(pytest.Module).nodeid,
                    'case_name': item.name,
                    'outcome': result.get_result().outcome,
                }) + '\\n')
"""


def workflow_job(workflow, job):
    return yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())["jobs"][
        job
    ]


class CortexMReportingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cortex-m-report-test-")
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        for name in (CONFIG, f"{SUITE}/conftest.py", HELPER, "conftest.py"):
            destination = self.repo / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, destination)
        files = {
            "torch/__init__.py": TORCH,
            "torch/testing/__init__.py": "",
            "torch/testing/_internal/__init__.py": "",
            "torch/testing/_internal/torchci/__init__.py": "",
            "torch/testing/_internal/torchci/plugin.py": REPORTER,
            "torch/testing/_internal/torchci/report.py": 'SCHEMA_VERSION = "1.0"\n',
            "torch/testing/_internal/torchci/environment.py": "def capture(): pass\n",
            "executorch/backends/cortex_m/target_config.py": TARGET,
            "observe.py": OBSERVER,
            f"{SUITE}/test_smoke.py": SMOKE,
            f"{SUITE}/ops/test_smoke_ops.py": SMOKE,
            f"{SUITE}/models/test_smoke_model.py": SMOKE,
        }
        for name, content in files.items():
            destination = self.repo / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content)

    def run_pytest(self, candidate, opted=False, extra=(), env_extra=None):
        # No production setup, toolchain, runner, or workflow dispatch is run.
        env = dict(os.environ)
        for name in (
            "PYTEST_ADDOPTS",
            "RUNNER_TEST_RUN_REPORTS_DIR",
            "JOB_ID",
            "GITHUB_REPOSITORY",
            "PYTEST_XDIST_WORKER",
            "PYTHONOPTIMIZE",
        ):
            env.pop(name, None)
        env.update(
            PATH=f"{Path(sys.executable).parent}:{env['PATH']}",
            PYTHONPATH=str(self.repo),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            TORCHCI_PYTHON=shlex.quote(sys.executable),
            TEST_SEED="19",
            TEST_RUNTIME_IS_NOT_OSS="0",
            STATE=str(self.repo / "state.json"),
            SEED_TRACE=str(self.repo / "seeds.jsonl"),
            SAMPLE_TRACE=str(self.repo / "samples.jsonl"),
        )
        if opted:
            env.update(
                RUNNER_TEST_RUN_REPORTS_DIR=str(self.repo / "reports with spaces"),
                JOB_ID="112233",
                GITHUB_REPOSITORY="pytorch/executorch",
            )
        env.update(env_extra or {})
        for name in ("state.json", "seeds.jsonl", "samples.jsonl"):
            (self.repo / name).unlink(missing_ok=True)
        if candidate:
            command = (
                f"source {HELPER} cortex-m; "
                'pytest "${TORCHCI_REPORT_ARGS[@]}" --rootdir=. '
            )
        else:
            command = "pytest "
        command += f"-p observe -c {CONFIG} {shlex.join(extra or (SUITE,))}"
        result = subprocess.run(
            ["bash", "-eu", "-c", command],
            cwd=self.repo,
            env=env,
            text=True,
            capture_output=True,
        )
        traces = {}
        for name in ("seeds", "samples"):
            path = self.repo / f"{name}.jsonl"
            traces[name] = (
                [json.loads(line) for line in path.read_text().splitlines()]
                if path.exists()
                else []
            )
        state = self.repo / "state.json"
        return result, json.loads(state.read_text()) if state.exists() else None, traces

    def test_full_suite_and_targeted_ops_keep_selection_and_seed_hooks(self):
        for args in (
            (SUITE,),
            (f"{SUITE}/ops", "--cortex-m-target=cortex-m7"),
            (f"{SUITE}/ops", "--cortex-m-target=cortex-m0plus"),
        ):
            with self.subTest(args=args):
                baseline, old, old_trace = self.run_pytest(False, extra=args)
                self.assertEqual(
                    baseline.returncode, 0, baseline.stdout + baseline.stderr
                )
                for opted in (False, True):
                    result, new, trace = self.run_pytest(True, opted, args)
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertEqual(trace, old_trace)
                    for field in (
                        "config",
                        "confcutdir",
                        "conftests",
                        "selected",
                        "addopts",
                        "pythonpath",
                    ):
                        self.assertEqual(new[field], old[field], field)
                    self.assertNotIn(str(self.repo / "conftest.py"), new["conftests"])
                    self.assertEqual(old["root"], str(self.repo / "backends/arm/test"))
                    self.assertEqual(new["root"], str(self.repo))
                    self.assertEqual(
                        old["cache"], str(self.repo / "backends/arm/test/.pytest_cache")
                    )
                    self.assertEqual(new["cache"], str(self.repo / ".pytest_cache"))
                    self.assertNotEqual(new["nodeids"], old["nodeids"])
                    self.assertTrue(
                        all(n.startswith(SUITE + "/") for n in new["nodeids"])
                    )
                    if opted:
                        reports = list(
                            (self.repo / "reports with spaces").glob("*.report.jsonl")
                        )
                        self.assertEqual(len(reports), 1)
                        records = [
                            json.loads(line)
                            for line in reports[0].read_text().splitlines()
                        ]
                        runs = [r for r in records if r["type"] == "run"]
                        self.assertTrue(runs)
                        self.assertTrue(
                            all(r["file"].startswith(SUITE + "/") for r in runs)
                        )
                        reports[0].unlink()

    def test_confcutdir_negative_control_loads_the_root_seed_hook(self):
        _, _, baseline_trace = self.run_pytest(False, extra=(f"{SUITE}/ops",))
        result, state, trace = self.run_pytest(
            True, extra=(f"{SUITE}/ops", "--confcutdir=.")
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(self.repo / "conftest.py"), state["conftests"])
        self.assertNotEqual(trace["seeds"], baseline_trace["seeds"])

    def test_reporting_and_failed_preflight_keep_pytest_exit_status(self):
        cases = (
            ({}, (), 0),
            ({"SMOKE_MODE": "failure"}, (), 1),
            ({}, (SUITE, "-k", "does_not_exist"), 5),
        )
        for env, args, status in cases:
            with self.subTest(status=status):
                baseline, _, old_trace = self.run_pytest(
                    False, extra=args, env_extra=env
                )
                self.assertEqual(
                    baseline.returncode, status, baseline.stdout + baseline.stderr
                )
                for opted, additional in (
                    (False, {}),
                    (True, {}),
                    (True, {"JOB_ID": "0"}),
                ):
                    result, _, trace = self.run_pytest(
                        True, opted, args, {**env, **additional}
                    )
                    self.assertEqual(
                        result.returncode, status, result.stdout + result.stderr
                    )
                    self.assertEqual(trace, old_trace)
                    if additional:
                        self.assertIn(
                            "::warning::torchci: test-run reports disabled",
                            result.stdout,
                        )
        (self.repo / SUITE / "ops/test_invalid.py").write_text("syntax error here\n")
        for candidate, opted in ((False, False), (True, False), (True, True)):
            result, _, _ = self.run_pytest(candidate, opted)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_workflow_tails_keep_the_original_tests_and_failure_status(self):
        jobs = (
            (
                "pull.yml",
                "test-mcu-cortex-m-backend",
                "cortex-m",
                ["-c", CONFIG, SUITE],
            ),
            (
                "_test_cortex_m_ops.yml",
                "run",
                "cortex-m-ops-cortex-m7",
                ["-c", CONFIG, f"{SUITE}/ops", "--cortex-m-target=cortex-m7"],
            ),
        )
        for workflow, job_name, prefix, selected in jobs:
            job = workflow_job(workflow, job_name)
            self.assertIs(job["with"]["upload-test-run-reports"], True)
            self.assertEqual(
                job["permissions"], {"id-token": "write", "contents": "read"}
            )
            self.assertEqual(
                job["uses"],
                "pytorch/test-infra/.github/workflows/linux_job_v3.yml@main",
            )
            tail = job["with"]["script"].split(f"source {HELPER} ", 1)[1]
            tail = f"source {HELPER} " + tail.replace(
                "${{ matrix.target }}", "cortex-m7"
            )
            for status in (0, 1, 2, 5):
                command = (
                    'pytest() { printf "%s\\n" "$@"; ' f"return {status}; }}; " + tail
                )
                env = dict(os.environ, TORCHCI_PYTHON="/missing/interpreter")
                env.pop("RUNNER_TEST_RUN_REPORTS_DIR", None)
                result = subprocess.run(
                    ["bash", "-eu", "-c", command],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(result.stdout.splitlines(), ["--rootdir=.", *selected])
            self.assertTrue(tail.startswith(f"source {HELPER} {prefix}\n"))


if __name__ == "__main__":
    unittest.main()
