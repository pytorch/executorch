# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from executorch.extension.audio.runtime.models.components.test import (
    flow_tts_fixture as fixture,
)
from safetensors.torch import save_file

VOICE_FRAMES = 3
TEXT = "Hi there."


class CompareTtsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        root = Path(cls.temp.name)
        tokens = sentencepiece.SentencePieceProcessor(str(fixture.TOKENIZER))
        start = VOICE_FRAMES + len(tokens.encode(TEXT))
        # EOS fires on the first latent, then Pocket TTS keeps four more frames.
        cls.expected = fixture.frames(0, start, 5)
        cls.packages = {}
        for format_name, voice in (
            ("ptn", "default-voice.safetensors"),
            ("pte", "alba.safetensors"),
        ):
            directory = root / format_name
            directory.mkdir()
            pte = format_name == "pte"
            save = fixture.save_pte_package if pte else fixture.save_package
            save(
                directory,
                "pocket_tts",
                fixture.export_programs(0, pte=pte),
                frame_rate=10.0,
            )
            save_file(
                {"audio_prompt": torch.zeros(1, VOICE_FRAMES, fixture.DIM)},
                str(directory / voice),
            )
            cls.packages[format_name] = directory

    def reference(self, name, pcm):
        path = Path(self.temp.name) / name
        pcm.astype(np.float32).tofile(path)
        return path

    def compare(self, format_name, reference, *flags):
        return subprocess.run(
            [
                os.environ[f"COMPARE_{format_name.upper()}"],
                f"--model_dir={self.packages[format_name]}",
                f"--reference={reference}",
                f"--text={TEXT}",
                "--temperature=0",
                *flags,
            ],
            text=True,
            capture_output=True,
        )

    def test_matches_the_reference_in_both_formats(self):
        reference = self.reference("exact.f32", self.expected)
        for format_name in self.packages:
            with self.subTest(format=format_name):
                result = self.compare(
                    format_name, reference, "--bitwise", "--min_snr_db=100"
                )

                self.assertEqual(result.returncode, 0, result.stderr)
                fields = dict(
                    field.split("=", 1)
                    for line in result.stdout.splitlines()
                    for field in line.split()
                )
                self.assertEqual(fields["format"], format_name)
                self.assertEqual(fields["model"], "pocket_tts")
                self.assertEqual(fields["frames"], "5")
                self.assertEqual(fields["reference_frames"], "5")
                self.assertEqual(float(fields["snr_db"]), math.inf)
                self.assertEqual(float(fields["max_abs_error"]), 0)
                self.assertEqual(fields["bitwise_equal"], "true")

    def test_min_snr_db_decides_the_exit_code(self):
        perturbed = self.expected.copy()
        perturbed[0, 0] += 1
        reference = self.reference("perturbed.f32", perturbed)
        snr_db = 10 * math.log10(
            float(np.sum(perturbed.astype(np.float64) ** 2))
            / float(np.sum((perturbed - self.expected).astype(np.float64) ** 2))
        )
        for format_name in self.packages:
            with self.subTest(format=format_name):
                unchecked = self.compare(format_name, reference)
                passing = self.compare(
                    format_name, reference, f"--min_snr_db={snr_db - 1}"
                )
                failing = self.compare(
                    format_name, reference, f"--min_snr_db={snr_db + 1}"
                )

                self.assertEqual(unchecked.returncode, 0, unchecked.stderr)
                self.assertEqual(passing.returncode, 0, passing.stderr)
                self.assertEqual(failing.returncode, 1)
                self.assertIn("is below --min_snr_db=", failing.stderr)
                self.assertIn("snr_db=", failing.stdout)

    def test_rejects_a_nan_threshold(self):
        reference = self.reference("exact.f32", self.expected)
        result = self.compare("ptn", reference, "--min_snr_db=nan")

        self.assertEqual(result.returncode, 1)
        self.assertIn("--min_snr_db must not be NaN", result.stderr)

    def test_rejects_unsupported_options(self):
        reference = self.reference("exact.f32", self.expected)
        for format_name in self.packages:
            for flag, message in fixture.UNSUPPORTED_OPTIONS.items():
                with self.subTest(format=format_name, flag=flag):
                    result = self.compare(format_name, reference, flag)

                    self.assertEqual(result.returncode, 1)
                    self.assertIn(message, result.stderr)
