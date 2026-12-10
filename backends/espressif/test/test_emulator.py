# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "inferences,passed_indices,num_cases,success",
    [
        pytest.param(3, [0], 1, True, id="repeated-single-case"),
        pytest.param(4, [0, 1, 2, 3], 4, True, id="complete-sequence"),
        pytest.param(4, [0], 4, False, id="only-first-frame-verified"),
        pytest.param(4, [0, 1, 3], 4, False, id="missing-middle-frame"),
        pytest.param(4, [0, 2, 1, 3], 4, False, id="out-of-order-frames"),
    ],
)
def test_emulator_requires_all_bundled_cases(
    pytestconfig, tmp_path, inferences, passed_indices, num_cases, success
):
    log = tmp_path / "emulator.log"
    log.write_text(
        "\n".join(
            [
                "ESP32 ExecuTorch runner initialized.",
                "SPI SRAM memory test OK",
                f"Starting running {inferences} inferences...",
                *[
                    f"TEST: BundleIO index[{index}] Test_result: PASS"
                    for index in passed_indices
                ],
                f"{inferences} inferences finished",
                "Program complete.",
            ]
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            str(pytestconfig.rootpath / "examples/espressif/test_emulator.py"),
            str(log),
            f"--num-test-cases={num_cases}",
        ],
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == success, result.stdout + result.stderr
