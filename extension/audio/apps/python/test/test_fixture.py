# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

if not os.environ.get("TOKENIZER_RESOURCES"):
    raise unittest.SkipTest("Run via the audio Python fixture target")

import torch
from executorch.extension.audio.apps.python import AudioPackage, TtsStatus
from executorch.extension.audio.runtime.models.components.test import flow_tts_fixture
from safetensors.torch import save_file


class VoiceEmbed(torch.nn.Module):
    def forward(self, voice: torch.Tensor) -> torch.Tensor:
        return voice + 1


class PythonFixtureTest(unittest.TestCase):
    def test_synthesizes_from_both_package_formats_after_chdir(self) -> None:
        fixture = flow_tts_fixture
        text = "Hi there."
        frames = torch.export.Dim("frames", min=1, max=fixture.MAX_PREFILL)
        voice = {
            "voice_embed": (
                VoiceEmbed(),
                (torch.zeros(1, 2, fixture.DIM),),
                ({1: frames},),
            )
        }
        with tempfile.TemporaryDirectory() as temp:
            original = Path.cwd()
            for fmt in ("ptn", "pte"):
                with self.subTest(format=fmt):
                    directory = Path(temp) / fmt
                    directory.mkdir()
                    pte = fmt == "pte"
                    save = fixture.save_pte_package if pte else fixture.save_package
                    save(
                        directory,
                        "phonon",
                        fixture.export_programs(20, voice, pte=pte),
                        10.0,
                    )
                    save_file(
                        {"speaker_wavs": torch.zeros(1, fixture.DIM, 3)},
                        directory / "voice-default.safetensors",
                    )
                    fixture.write_voice_catalog(directory, ["default"], "en")
                    try:
                        os.chdir(temp)
                        package = AudioPackage(fmt)
                        os.chdir(directory)
                        model = package.tts()
                        pcm = model.synthesize(text, temperature=0.0)
                        self.assertEqual(package.format, fmt)
                        self.assertGreater(pcm.size, 0)
                        chunks = []
                        self.assertEqual(
                            model.stream(text, chunks.append, temperature=0.0),
                            TtsStatus.COMPLETE,
                        )
                        np.testing.assert_array_equal(np.concatenate(chunks), pcm)
                        self._check_text_cleanup(model, text, pcm)
                    finally:
                        os.chdir(original)

    def _check_text_cleanup(self, model, text, pcm) -> None:
        self.assertTrue(model.normalizes_text)
        self.assertEqual(model.normalize_text("hi there"), text)
        raw = model.synthesize("hi there", temperature=0.0, normalize_text=False)
        self.assertNotEqual(raw.size, pcm.size)
        calls = []

        def replace(words: str, language: str) -> str:
            calls.append((words, language))
            return text

        replaced = model.synthesize("Bye.", temperature=0.0, normalize_text=replace)
        self.assertEqual(calls[0], ("Bye.", "en"))
        np.testing.assert_array_equal(replaced, pcm)

        with self.assertRaisesRegex(TypeError, "normalize_text must return a str"):
            model.synthesize(text, normalize_text=lambda words, language: None)
        with self.assertRaises(TypeError):
            model.synthesize(text, normalize_text=None)
        with self.assertRaises(TypeError):
            model.stream(text, lambda chunk: None, normalize_text=None)

        def fail(words: str, language: str) -> str:
            raise LookupError(words)

        with self.assertRaisesRegex(LookupError, "Bye"):
            model.synthesize("Bye.", normalize_text=fail)
        np.testing.assert_array_equal(model.synthesize(text, temperature=0.0), pcm)
