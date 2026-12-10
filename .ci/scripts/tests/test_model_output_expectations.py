# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]


class TestGemmaOutputExpectation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = (ROOT / ".ci/scripts/test_model_e2e.sh").read_text()
        config = script.split('case "$HF_MODEL" in', 1)[1].split("\nesac", 1)[0]
        result = subprocess.run(
            [
                "bash",
                "-c",
                'HF_MODEL="google/gemma-3-4b-it"\ncase "$HF_MODEL" in'
                + config
                + '\nesac\nprintf "%s" "$EXPECTED_OUTPUT"',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cls.pattern = result.stdout

    def matches(self, output):
        result = subprocess.run(
            ["bash", "-c", 'printf "%s" "$OUTPUT" | grep -iq "$EXPECTED_OUTPUT"'],
            env={**os.environ, "OUTPUT": output, "EXPECTED_OUTPUT": self.pattern},
            capture_output=True,
            text=True,
        )
        return result.returncode == 0

    def test_chip_description_matches(self):
        self.assertTrue(self.matches("The image shows a computer chip."))

    def test_integrated_circuit_description_matches(self):
        self.assertTrue(
            self.matches(
                "An integrated circuit (IC) is represented by the square shape."
            )
        )

    def test_unrelated_description_is_rejected(self):
        self.assertFalse(self.matches("The image shows a cat on a sofa."))

    def test_empty_output_is_rejected(self):
        self.assertFalse(self.matches(""))


if __name__ == "__main__":
    unittest.main()
