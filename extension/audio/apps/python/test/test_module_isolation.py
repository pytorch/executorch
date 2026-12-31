# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from shutil import copyfile

import numpy as np


class ModuleIsolationTest(unittest.TestCase):
    def test_both_modules_can_load_and_run_models(self) -> None:
        directory = os.environ.get("ET_AUDIO_TEST_TTS_PTN")
        if not directory:
            self.skipTest("Set ET_AUDIO_TEST_TTS_PTN to an exported Phonon directory")
        from executorch.extension.audio.apps import python as standalone

        binding = import_module("executorch.extension.audio.apps.python._audio")
        with tempfile.TemporaryDirectory() as scratch:
            location = getattr(binding, "__file__", None)
            if location is None:
                self.skipTest("Run with separately installed extension modules")
            library = Path(location)
            if not library.is_file():
                self.skipTest("Run with separately installed extension modules")
            package = Path(scratch) / "et_audio"
            package.mkdir()
            copyfile(library, package / library.name)
            (package / "__init__.py").touch()
            sys.path.insert(0, scratch)
            try:
                wheel = import_module("et_audio._audio")
                self.assertIsNot(standalone.TtsStatus, wheel.TtsStatus)
                self.assertIsNot(standalone.AsrStatus, wheel.AsrStatus)
                self.assertIsNot(standalone.AudioPackage, wheel.AudioPackage)
                pcm = []
                for module in (standalone, wheel):
                    chunks = []
                    model = module.AudioPackage(directory).tts()
                    self.assertEqual(
                        model.stream("Hello.", chunks.append), module.TtsStatus.COMPLETE
                    )
                    pcm.append(np.concatenate(chunks))
                self.assertGreater(pcm[0].size, 0)
                np.testing.assert_array_equal(*pcm)
            finally:
                sys.path.remove(scratch)
                sys.modules.pop("et_audio._audio", None)
                sys.modules.pop("et_audio", None)
