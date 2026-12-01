# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build each fixture on the GPU worker that runs its native GoogleTest suite."""

import os
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


class CudaDFlashNativeTest(unittest.TestCase):
    def run_suite(self, suite: str, fixture_env: str, *export_args: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_EXPORTER"],
                    "--output-dir",
                    tmp,
                    *export_args,
                ],
                check=True,
            )
            report = Path(tmp) / "gtest.xml"
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_NATIVE_RUNNER"],
                    f"--gtest_filter={suite}.*",
                    f"--gtest_output=xml:{report}",
                ],
                env={**os.environ, fixture_env: tmp},
                check=True,
            )
            cases = ET.parse(report).findall(".//testcase")
            self.assertTrue(cases, f"No GoogleTests matched {suite}")
            for case in cases:
                with self.subTest(case=case.get("name")):
                    self.assertEqual(case.get("status"), "run")
                    self.assertIsNone(case.find("skipped"))

    def test_dflash(self):
        self.run_suite("CudaDFlashNative", "ET_MUSE_DFLASH_TINY_DIR")

    def test_dflash2(self):
        self.run_suite("CudaDFlash2Native", "ET_MUSE_DFLASH2_TINY_DIR", "--dflash2")
