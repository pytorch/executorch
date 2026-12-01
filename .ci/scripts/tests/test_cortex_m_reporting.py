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
HELPER = ".ci/scripts/torchci-report-args.sh"


@unittest.skipUnless(
    sys.platform == "linux" and shutil.which("bash"),
    "Cortex-M reporting uses Linux Bash",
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
            for name in (CONFIG, HELPER):
                target = repo / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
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
                os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHON=sys.executable
            )
            for name in (
                "PYTEST_ADDOPTS",
                "PYTEST_PLUGINS",
                "RUNNER_TEST_RUN_REPORTS_DIR",
            ):
                env.pop(name, None)
            for workflow, job, target in jobs:
                with self.subTest(target=target):
                    path = ROOT / ".github/workflows" / workflow
                    inputs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][
                        job
                    ]["with"]
                    self.assertIs(inputs["upload-test-run-reports"], True)
                    tail = inputs["script"].split(f"source {HELPER} ", 1)[1]
                    tail = tail.replace("${{ matrix.target }}", target)
                    result = subprocess.run(
                        [
                            "bash",
                            "-eu",
                            "-c",
                            f'pytest() {{ "$PYTHON" -m pytest -v "$@"; }}\nsource {HELPER} {tail}',
                        ],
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
