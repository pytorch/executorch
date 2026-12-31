# Copyright (c) Qualcomm Innovation Center, Inc.
# All rights reserved
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import inspect
import sys
import unittest
from pathlib import Path

from executorch.backends.qualcomm.export_utils import setup_common_args_and_variables


class TestScript(unittest.TestCase):
    """A script of a policy as a user runs it, with the arguments of
    setup_common_args_and_variables and --artifact_dir."""

    ip = "localhost"
    port = 8080
    # Set from the command line by setup_environment.
    soc_model: str = ""
    artifact_dir: str = ""

    def require(self, *args: tuple[str, object]) -> None:
        """Skips the test unless each of args is given."""
        missing = [flag for flag, value in args if not value]
        if missing:
            self.skipTest(f"missing required args: {', '.join(missing)}")

    @property
    def policy(self) -> str:
        """The policy of tests/scripts/<policy>/, the directory of the test."""
        return Path(inspect.getfile(type(self))).parent.name

    def script(self, name: str, *args: str) -> list[str]:
        return [
            sys.executable,
            "-m",
            f"executorch.examples.qualcomm.robotics.scripts.{self.policy}.{name}",
            *args,
        ]


def setup_environment() -> list[str]:
    parser = setup_common_args_and_variables()
    parser.add_argument("--artifact_dir", help="Directory for the generated files.")
    args, unittest_args = parser.parse_known_args()
    TestScript.soc_model = args.soc_model
    TestScript.artifact_dir = args.artifact_dir
    return sys.argv[:1] + unittest_args
