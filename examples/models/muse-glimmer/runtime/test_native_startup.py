# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    all(f"ET_NATIVE_BATCHING_{kind}" in os.environ for kind in ("RUNNER", "WORKER")),
    "requires native batching runner and worker binaries",
)
class NativeStartupTest(unittest.TestCase):
    def test_non_native_rejects_explicit_native_flags(self):
        options = {
            "native_device": "cpu",
            "native_kv_dtype": "auto",
            "native_cpu_threads": "0",
            "native_dequantize_weight_only_for_testing": "false",
            "native_f32_attention_kv_for_testing": "false",
        }
        for kind in ("RUNNER", "WORKER"):
            for backend in ("cuda", "mlx"):
                for name, value in options.items():
                    with self.subTest(kind=kind, backend=backend, flag=name):
                        result = subprocess.run(
                            [
                                os.environ[f"ET_NATIVE_BATCHING_{kind}"],
                                f"--backend={backend}",
                                f"--{name}={value}",
                            ],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        self.assertEqual(result.returncode, 1, result.stderr)
                        self.assertIn(
                            f"--{name} requires --backend=native", result.stderr
                        )

    def test_invalid_device_reports_error_instead_of_aborting(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = Path(directory) / "tokenizer.json"
            tokenizer.write_text(
                json.dumps(
                    {
                        "model": {
                            "type": "BPE",
                            "vocab": {"<|patch|>": 200092},
                            "merges": [],
                        },
                        "added_tokens": [
                            {"id": 200092, "content": "<|patch|>", "special": True}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for kind in ("RUNNER", "WORKER"):
                with self.subTest(kind=kind):
                    result = subprocess.run(
                        [
                            os.environ[f"ET_NATIVE_BATCHING_{kind}"],
                            "--backend=native",
                            "--native_device=invalid",
                            f"--tokenizer={tokenizer}",
                            f"--pte={Path(directory) / 'unused.ptn'}",
                        ],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("--native_device must be cpu or gpu", result.stderr)
