# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import ast
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]


class TestCudaWheelArchitectures(unittest.TestCase):
    def validate(self, expected, flags):
        path = ROOT / ".ci/scripts/wheel/test_cuda_linux.py"
        function = next(
            node
            for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.FunctionDef)
            and node.name == "test_device_code_covers_the_row"
        )
        namespace = {
            "re": re,
            "_row_architectures": lambda: expected,
            "test_shared_libraries": SimpleNamespace(
                _tool=mock.Mock(side_effect=RuntimeError("architecture check passed"))
            ),
        }
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
            namespace,
        )
        torch = SimpleNamespace(
            __version__="2.15.0+cu132",
            _C=SimpleNamespace(_cuda_getArchFlags=lambda: flags),
        )
        with mock.patch.dict(sys.modules, {"torch": torch}):
            namespace["test_device_code_covers_the_row"]()

    def test_explicit_sm89_is_valid_when_torch_uses_sm86(self):
        # The flags reported by the failed cu132 CI job. sm86 cubins also run on sm89.
        with self.assertRaisesRegex(RuntimeError, "architecture check passed"):
            self.validate(
                ["sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"],
                "sm_75 sm_80 sm_86 sm_90 sm_100 sm_120",
            )

    def test_missing_torch_target_still_fails(self):
        with self.assertRaisesRegex(AssertionError, "omits targets.*sm_90"):
            self.validate(["sm_80", "sm_86"], "sm_75 sm_80 sm_86 sm_90")

    def test_cpu_torch_does_not_make_the_check_vacuous(self):
        with self.assertRaisesRegex(AssertionError, "has no CUDA targets"):
            self.validate(["sm_80"], None)


if __name__ == "__main__":
    unittest.main()
