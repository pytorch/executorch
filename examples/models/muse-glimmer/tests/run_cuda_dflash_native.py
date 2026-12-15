# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Smoke-test the Buck-linked CUDA runner with a controlled DFlash2 export."""

import os
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


class CudaDFlashNativeTest(unittest.TestCase):
    def test_packed_decode(self):
        case = "CudaDFlash2Native.PackedOwnersCommitDifferentAcceptedPrefixes"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_EXPORTER"],
                    "--output-dir",
                    tmp,
                    "--dflash2",
                    "controlled",
                ],
                check=True,
            )
            report = Path(tmp) / "gtest.xml"
            subprocess.run(
                [
                    os.environ["ET_MUSE_DFLASH_NATIVE_RUNNER"],
                    f"--gtest_filter={case}",
                    f"--gtest_output=xml:{report}",
                ],
                env={**os.environ, "ET_MUSE_DFLASH2_TINY_DIR": tmp},
                check=True,
            )
            cases = ET.parse(report).findall(".//testcase")
            self.assertEqual(
                [f"{c.get('classname')}.{c.get('name')}" for c in cases], [case]
            )
            self.assertEqual(cases[0].get("status"), "run")
            self.assertIsNone(cases[0].find("skipped"))
