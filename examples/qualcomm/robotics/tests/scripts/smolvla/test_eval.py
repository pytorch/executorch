# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import subprocess
import unittest
from multiprocessing.connection import Listener

import pytest

# lerobot[libero] is not an ExecuTorch dependency.
pytest.importorskip("lerobot", reason="requires lerobot[libero]")
pytest.importorskip("libero", reason="requires lerobot[libero]")

from executorch.examples.qualcomm.robotics.scripts.stages import Stage
from executorch.examples.qualcomm.robotics.tests.scripts.utils import (
    setup_environment,
    TestScript,
)


class TestEval(TestScript):
    """The success rate of each stage eval.py evaluates."""

    def evaluate(self, stage: Stage, *args: str) -> dict:
        """The metrics eval.py sends of stage."""
        cmds = self.script(
            "eval",
            "--stages",
            str(stage),
            "--eval-benchmarks",
            "libero_10",
            "--eval-task-ids",
            "9",
            "--eval-start-seed",
            "0",
            "--eval-n-episodes",
            "1",
            "--eval-max-episodes-rendered",
            "0",
            "--eval-output-dir",
            self.artifact_dir,
            "--n-action-steps",
            "50",
            "--ip",
            self.ip,
            "--port",
            str(self.port),
            *args,
        )
        p = subprocess.Popen(cmds, stdout=subprocess.DEVNULL)
        with Listener((self.ip, self.port)) as listener:
            conn = listener.accept()
            p.communicate()
            msg = json.loads(conn.recv())
        if "Error" in msg:
            self.fail(msg["Error"])
        return msg[stage]

    def test_exported_eval(self):
        self.require(("--artifact_dir", self.artifact_dir))
        metrics = self.evaluate(Stage.EXPORTED)
        self.assertGreaterEqual(metrics["pc_success"], 85.0)


if __name__ == "__main__":
    unittest.main(argv=setup_environment())
