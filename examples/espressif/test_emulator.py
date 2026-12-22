# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Check an ESP32 emulator log from a BundleIO (.bpte) runner build."""

import argparse
import re
from pathlib import Path

CHIP_NAMES = {"esp32s3": "ESP32-S3", "esp32p4": "ESP32-P4", "esp32s31": "ESP32-S31"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="Captured emulator output")
    parser.add_argument(
        "--num-test-cases",
        type=int,
        default=1,
        help="Number of consecutive bundled cases that must pass",
    )
    parser.add_argument(
        "--chip",
        default="esp32s3",
        choices=CHIP_NAMES,
        help="Emulated chip (default: esp32s3)",
    )
    args = parser.parse_args()
    if args.num_test_cases < 1:
        parser.error("--num-test-cases must be positive")
    output = args.log.read_text(errors="replace")

    if "Test_result: FAIL" in output:
        raise SystemExit(f"FAIL: Model output verification failed; see {args.log}")
    started = re.search(r"Starting running ([1-9][0-9]*) inferences\.\.\.", output)
    finished = re.search(r"\b([1-9][0-9]*) inferences finished\b", output)
    if not started or not finished or started[1] != finished[1]:
        raise SystemExit(f"FAIL: Missing or incomplete inference count; see {args.log}")
    passed = re.findall(r"TEST: BundleIO index\[([0-9]+)\] Test_result: PASS", output)
    if [int(index) for index in passed] != list(range(args.num_test_cases)):
        raise SystemExit(
            f"FAIL: Missing or out-of-order bundled results; see {args.log}"
        )
    # A clean emulator exit alone does not prove the firmware completed.
    for marker in (
        "ESP32 ExecuTorch runner initialized.",
        "SPI SRAM memory test OK",
        "Program complete.",
    ):
        if marker not in output:
            raise SystemExit(f"FAIL: Missing {marker!r}; see {args.log}")
    print(
        f"PASS: {CHIP_NAMES[args.chip]} ran {finished[1]} inferences and matched the bundled reference outputs."
    )


if __name__ == "__main__":
    main()
