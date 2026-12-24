# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from pathlib import Path

import torch
from executorch.exir import ExecutorchBackendConfig, to_edge
from executorch.extension.export_util import save_pte_program


class TestSavePteFailure(unittest.TestCase):
    def setUp(self):
        model = torch.nn.Linear(2, 3).eval()
        exported = torch.export.export(model, (torch.ones(1, 2),))
        self.program = to_edge(exported).to_executorch(
            ExecutorchBackendConfig(external_constants=lambda _: "weights.ptd")
        )

    def test_missing_pte_parent_stops_before_writing_tensor_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pte = root / "missing" / "model.pte"
            with self.assertRaises(FileNotFoundError) as error:
                save_pte_program(self.program, str(pte), directory)

            self.assertEqual(error.exception.filename, str(pte))
            self.assertFalse((root / "weights.ptd").exists())

    def test_external_file_open_failure_and_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights.ptd"
            weights.mkdir()
            with self.assertRaises(OSError) as error:
                save_pte_program(self.program, "model", directory)

            self.assertEqual(error.exception.filename, str(weights))
            weights.rmdir()
            path = save_pte_program(self.program, "model", directory)
            self.assertEqual(Path(path), root / "model.pte")
            self.assertEqual(Path(path).read_bytes(), self.program.buffer)
            self.assertGreater(weights.stat().st_size, 0)
