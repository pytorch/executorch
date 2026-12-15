# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import os
import tempfile
import unittest
from unittest import mock

from executorch.backends.cadence.aot.utils import save_bpte_program, save_pte_program
from executorch.exir import ExecutorchProgram, ExecutorchProgramManager


class TestSavePteProgram(unittest.TestCase):
    def test_saves_through_the_program_manager(self) -> None:
        prog = mock.create_autospec(ExecutorchProgramManager, instance=True)
        save_pte_program(prog, "model", "out")
        prog.save.assert_called_once_with(os.path.join("out", "model.pte"))

    def test_raises_when_the_write_fails(self) -> None:
        prog = mock.create_autospec(ExecutorchProgramManager, instance=True)
        prog.save.side_effect = OSError("disk full")
        with self.assertRaises(OSError):
            save_pte_program(prog, "model.pte")

    def test_still_writes_a_legacy_program(self) -> None:
        legacy = mock.create_autospec(ExecutorchProgram, instance=True)
        legacy.write_to_file.side_effect = lambda f: f.write(b"program")
        with tempfile.TemporaryDirectory() as directory:
            save_pte_program(legacy, "model", directory)
            with open(os.path.join(directory, "model.pte"), "rb") as f:
                self.assertEqual(b"program", f.read())
            legacy.write_to_file.side_effect = OSError("disk full")
            with self.assertRaises(OSError):
                save_pte_program(legacy, "model", directory)


class TestSaveBpteProgram(unittest.TestCase):
    def test_writes_the_buffer(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            save_bpte_program(b"program", "model", directory)
            with open(os.path.join(directory, "model.bpte"), "rb") as f:
                self.assertEqual(b"program", f.read())

    def test_raises_when_the_write_fails(self) -> None:
        opened = mock.mock_open()
        opened.return_value.write.side_effect = OSError("disk full")
        with mock.patch("builtins.open", opened), self.assertRaises(OSError):
            save_bpte_program(b"program", "model", "out")
        opened.return_value.write.assert_called_once_with(b"program")

    def test_raises_when_the_directory_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = os.path.join(directory, "missing")
            with self.assertRaises(OSError):
                save_bpte_program(b"program", "model", missing)
