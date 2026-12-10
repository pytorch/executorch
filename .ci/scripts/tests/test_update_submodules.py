# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


class TestSubmoduleRetries(unittest.TestCase):
    def run_checkout(self, failures):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            git = work / "git"
            git.write_text(
                """#!/usr/bin/env python
import os
import sys
from pathlib import Path
if sys.argv[1:3] == ['submodule', 'update']:
    path = Path(os.environ['SUBMODULE_TEST_STATE'])
    attempt = int(path.read_text()) + 1 if path.exists() else 1
    path.write_text(str(attempt))
    print('update', attempt)
    sys.exit(128 if attempt <= int(os.environ['SUBMODULE_TEST_FAILURES']) else 0)
"""
            )
            git.chmod(0o755)
            # Windows CI has python.exe but no python3 command.
            python3 = work / "python3"
            python3.write_text("#!/bin/sh\nexit 127\n")
            python3.chmod(0o755)
            sleep = work / "sleep"
            sleep.write_text('#!/bin/sh\nprintf "sleep %s\\n" "$1"\n')
            sleep.chmod(0o755)
            return subprocess.run(
                ["bash", str(ROOT / ".ci/scripts/update_submodules.sh")],
                env={
                    **os.environ,
                    "PATH": f"{work}{os.pathsep}{os.environ['PATH']}",
                    "SUBMODULE_TEST_STATE": str(work / "attempts"),
                    "SUBMODULE_TEST_FAILURES": str(failures),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )

    def test_successful_checkout_is_not_repeated(self):
        result = self.run_checkout(0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["update 1"])

    def test_transient_fetch_failure_recovers(self):
        result = self.run_checkout(1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(), ["update 1", "sleep 5", "update 2"]
        )

    def test_persistent_failure_preserves_git_exit_status(self):
        result = self.run_checkout(3)
        self.assertEqual(result.returncode, 128, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            ["update 1", "sleep 5", "update 2", "sleep 10", "update 3"],
        )


if __name__ == "__main__":
    unittest.main()
