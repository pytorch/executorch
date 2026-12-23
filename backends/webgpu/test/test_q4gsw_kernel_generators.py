# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The committed q4gsw subgroup GEMV and prefill GEMM shaders must be exactly
what scripts/q4gsw/gen_*.py write."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = BACKEND_ROOT / "scripts" / "q4gsw"
KERNELS = BACKEND_ROOT / "runtime" / "ops" / "quantized_linear"

# script, extra args, shaders it writes
GENERATORS = [
    ("gen_gemv_sg.py", [], ["q4gsw_gemv_sg4", "q4gsw_gemv_sg8"]),
    ("gen_gemv_swiglu.py", [], ["q4gsw_gemv_swiglu_sg"]),
    (
        "gen_gemv_an.py",
        [],
        ["q4gsw_gemv_sg4_an", "q4gsw_gemv_sg8_an", "q4gsw_gemv_swiglu_sg_an"],
    ),
    ("gen_gemv_small_m.py", ["4"], ["q4gsw_gemv_sg4_m4"]),
    ("gen_gemv_small_m.py", ["8"], ["q4gsw_gemv_sg4_m8"]),
    (
        "gen_gemm2.py",
        [],
        [
            f"q4gsw_gemm2_{tile}_{dtype}{suffix}"
            for tile in ("64x128", "128x128")
            for dtype in ("f", "h")
            for suffix in ("", "_splitk")
        ]
        + ["q4gsw_gemm2_32x128_f_splitk", "q4gsw_gemm2_32x128_h_splitk"],
    ),
]


class TestQ4gswKernelGenerators(unittest.TestCase):
    def test_generated_shaders_match_committed(self) -> None:
        for script, args, shaders in GENERATORS:
            with self.subTest(
                script=script, args=args
            ), tempfile.TemporaryDirectory() as out:
                subprocess.run(
                    [sys.executable, str(SCRIPTS / script), out, *args],
                    check=True,
                    capture_output=True,
                )
                for shader in shaders:
                    generated = (Path(out) / f"{shader}.wgsl").read_text()
                    committed = (KERNELS / f"{shader}.wgsl").read_text()
                    self.assertEqual(
                        generated, committed, f"{shader}.wgsl differs from {script}"
                    )


if __name__ == "__main__":
    unittest.main()
