# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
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


@unittest.skipUnless(
    os.name == "posix" and shutil.which("bash"), "Cortex-M workflows use Bash"
)
class CortexMReportingTest(unittest.TestCase):
    def test_workflows_keep_the_arm_config_and_repo_relative_test_ids(self):
        jobs = (
            ("pull.yml", "test-mcu-cortex-m-backend", "cortex-m55"),
            ("_test_cortex_m_ops.yml", "run", "cortex-m7"),
            ("_test_cortex_m_ops.yml", "run", "cortex-m0plus"),
        )
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            for name in (CONFIG, "tools/__init__.py", "tools/pytest_torchci.py"):
                target = repo / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            torchci = repo / "torch/testing/_internal/torchci"
            torchci.mkdir(parents=True)
            (repo / "torch/__init__.py").touch()
            (torchci / "report.py").write_text("SCHEMA_VERSION = '1.0'\n")
            (torchci / "plugin.py").write_text(
                "from pathlib import Path\n"
                "def pytest_sessionstart(session):\n"
                "    Path(session.config.option.torchci_report_prefix).touch()\n"
            )
            # Widening confcutdir would also load ExecuTorch's root seed hook.
            (repo / "conftest.py").write_text(
                "raise RuntimeError('root hook loaded')\n"
            )
            ops = repo / SUITE / "ops"
            ops.mkdir(parents=True)
            (ops.parent / "conftest.py").write_text(
                "import pytest\n"
                "def pytest_addoption(parser):\n"
                "    parser.addoption('--cortex-m-target', default='cortex-m55')\n"
                "@pytest.fixture\n"
                "def target(request):\n"
                "    return request.config.getoption('--cortex-m-target')\n"
            )
            (ops / "test_smoke.py").write_text(
                "import os\n"
                "import pytest\n"
                "@pytest.mark.slow\n"
                "def test_target(target):\n"
                "    assert target == os.environ['EXPECTED_TARGET']\n"
            )
            env = dict(
                os.environ,
                PATH=os.pathsep.join(
                    (str(Path(sys.executable).parent), os.environ["PATH"])
                ),
                PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                PYTEST_ADDOPTS="-v",
                RUNNER_TEST_RUN_REPORTS_DIR=str(repo),
                JOB_ID="1",
                GITHUB_REPOSITORY="pytorch/executorch",
            )
            env.pop("PYTEST_PLUGINS", None)
            for workflow, job, target in jobs:
                with self.subTest(target=target):
                    path = ROOT / ".github/workflows" / workflow
                    inputs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][
                        job
                    ]["with"]
                    self.assertIs(inputs["upload-test-run-reports"], True)
                    script = inputs["script"]
                    command = script[script.index("TORCHCI_REPORT_NAME=") :].replace(
                        "${{ matrix.target }}", target
                    )
                    result = subprocess.run(
                        ["bash", "-eu", "-c", command],
                        cwd=repo,
                        env=dict(env, EXPECTED_TARGET=target),
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertIn(
                        f"{SUITE}/ops/test_smoke.py::test_target PASSED", result.stdout
                    )
                    prefix = (
                        "cortex-m"
                        if workflow == "pull.yml"
                        else f"cortex-m-ops-{target}"
                    )
                    self.assertTrue((repo / prefix).is_file(), result.stdout)
