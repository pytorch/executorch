# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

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
SHORT = "Hi there."
FIVE_WORDS = "One two three four five."
FIRST = (
    "The quick brown fox jumps over the lazy dog while the small cat sleeps "
    "quietly in the warm afternoon sun near the old red barn?"
)
SECOND = (
    "A gentle breeze moves through the tall green grass as birds sing their "
    "morning songs above the calm and quiet river today."
)


class PocketTtsSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.tokens = sentencepiece.SentencePieceProcessor(str(fixture.TOKENIZER))

        def package(
            name,
            eos_position,
            frame_rate,
            pte=False,
            voice_shape=(1, VOICE_FRAMES, fixture.DIM),
            voice_value=0.0,
        ):
            directory = Path(cls.temp.name) / name
            directory.mkdir()
            save = fixture.save_pte_package if pte else fixture.save_package
            save(
                directory,
                "pocket_tts",
                fixture.export_programs(eos_position, pte=pte),
                frame_rate,
            )
            if voice_shape is not None:
                voice = "alba.safetensors" if pte else "default-voice.safetensors"
                save_file(
                    {"audio_prompt": torch.full(voice_shape, voice_value)},
                    str(directory / voice),
                )
            return directory

        cls.eos_position = max(cls.start(SHORT), cls.start(FIVE_WORDS)) + 1
        cls.eos = package("eos", cls.eos_position, frame_rate=10.0)
        cls.eos_pte = package("eos_pte", cls.eos_position, 10.0, pte=True)
        cls.early_eos = package("early_eos", 0, frame_rate=1.0)
        cls.early_eos_pte = package("early_eos_pte", 0, 1.0, pte=True)
        cls.budget = package("budget", 10**6, frame_rate=0.25)
        cls.budget_pte = package("budget_pte", 10**6, 0.25, pte=True)
        bad_voice = (1, VOICE_FRAMES, fixture.DIM + 1)
        cls.bad_voice = package("bad_voice", 10**6, 1.0, voice_shape=bad_voice)
        cls.bad_voice_pte = package(
            "bad_voice_pte", 10**6, 1.0, pte=True, voice_shape=bad_voice
        )
        cls.no_voice_pte = package(
            "no_voice_pte", 10**6, 1.0, pte=True, voice_shape=None
        )
        save_file(
            {"audio_prompt": torch.zeros(1, VOICE_FRAMES, fixture.DIM)},
            str(cls.no_voice_pte / "default-voice.safetensors"),
        )
        cls.nonfinite_voice = package(
            "nonfinite_voice", 0, 1.0, voice_value=float("nan")
        )
        cls.nonfinite_voice_pte = package(
            "nonfinite_voice_pte", 0, 1.0, pte=True, voice_value=float("nan")
        )

    @classmethod
    def start(cls, text):
        return VOICE_FRAMES + len(cls.tokens.encode(text))

    def eos_frames(self, text, frames_from_eos):
        start = self.start(text)
        first_eos = self.eos_position + 1 - start
        return fixture.frames(0, start, first_eos + frames_from_eos)

    def test_stops_after_a_tail_that_depends_on_the_word_count(self):
        for package in (self.eos, self.eos_pte):
            for text, frames_from_eos in ((SHORT, 5), (FIVE_WORDS, 3)):
                with self.subTest(package=package.name, text=text):
                    pcm, status = fixture.synthesize(package, text, temperature=0)

                    np.testing.assert_array_equal(
                        pcm, self.eos_frames(text, frames_from_eos)
                    )
                    self.assertEqual(status, "complete")

    def test_cleans_up_the_text_unless_told_not_to(self):
        for package in (self.eos, self.eos_pte):
            for flags, received in (
                ((), SHORT),
                (("--normalize_text=false",), "hi there"),
            ):
                with self.subTest(package=package.name, received=received):
                    pcm, _ = fixture.synthesize(
                        package, "hi there", temperature=0, flags=flags
                    )
                    np.testing.assert_array_equal(pcm, self.eos_frames(received, 5))

    def test_preserves_sentencepiece_byte_fallback(self):
        text = "Hi 🙂."
        self.assertIn("<0xF0>", self.tokens.encode(text, out_type=str))
        for package in (self.eos, self.eos_pte):
            with self.subTest(package=package.name):
                pcm, _ = fixture.synthesize(package, text, temperature=0)
                np.testing.assert_array_equal(pcm, self.eos_frames(text, 5))

    def test_reports_truncation_only_when_the_eos_tail_is_cut_short(self):
        for text, count, expected in (
            (SHORT, 4, "truncated"),
            ("Hi there again.", 5, "complete"),
        ):
            for package in (self.early_eos, self.early_eos_pte):
                with self.subTest(text=text, package=package.name):
                    pcm, status = fixture.synthesize(package, text, temperature=0)
                    self.assertEqual(status, expected)
                    np.testing.assert_array_equal(
                        pcm, fixture.frames(0, self.start(text), count)
                    )

    def test_restarts_each_chunk_from_the_voice_until_the_frame_budget(self):
        first, second = (self.tokens.encode(s) for s in (FIRST, SECOND))
        self.assertTrue(
            len(first) <= 50 and len(second) <= 50 and len(first) + len(second) > 50
        )
        self.assertIn(first[-1], self.tokens.encode(".!...?")[1:])
        n1, n2 = (int((len(s.split()) + 2) * 0.25) for s in (FIRST, SECOND))

        for budget in (self.budget, self.budget_pte):
            with self.subTest(package=budget.name):
                pcm, status = fixture.synthesize(
                    budget, f"{FIRST} {SECOND}", temperature=0
                )

                self.assertEqual(status, "truncated")
                np.testing.assert_array_equal(
                    pcm,
                    np.concatenate(
                        [
                            fixture.frames(0, VOICE_FRAMES + len(first), n1),
                            fixture.frames(0, VOICE_FRAMES + len(second), n2),
                        ]
                    ),
                )

    def test_samples_with_the_default_temperature(self):
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                sampled, _ = fixture.synthesize(eos, SHORT)
                explicit, _ = fixture.synthesize(eos, SHORT, temperature=0.5)
                np.testing.assert_array_equal(sampled, explicit)
                exact = self.eos_frames(SHORT, 5)

                np.testing.assert_array_equal(sampled[:, :2], exact[:, :2])
                self.assertTrue(np.all(sampled[:, 2] != exact[:, 2]))

    def test_names_what_the_package_gets_wrong(self):
        expected_voice = (
            ": audio_prompt must be [1, frames, 4] with 1 to 511 frames, "
            "got [1, 3, 5]"
        )
        for package, message in [
            (self.bad_voice, "default-voice.safetensors" + expected_voice),
            (self.bad_voice_pte, "alba.safetensors" + expected_voice),
            (
                self.nonfinite_voice,
                "default-voice.safetensors: audio_prompt contains non-finite values",
            ),
            (
                self.nonfinite_voice_pte,
                "alba.safetensors: audio_prompt contains non-finite values",
            ),
            (
                self.no_voice_pte,
                "pocket_tts: Needs alba.safetensors in the model directory",
            ),
        ]:
            with self.subTest(package=package.name):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    fixture.synthesize(package, SHORT)
                self.assertIn(message, error.exception.stderr)

    def test_rejects_empty_text_and_pronunciation_chunks(self):
        for eos in (self.eos, self.eos_pte):
            for text, phonemes, flags, message in [
                (" \t ", None, (), "Text is empty"),
                (" \t ", None, ("--normalize_text=false",), "Text is empty"),
                (None, "hˈaɪ\n", (), "raw text"),
            ]:
                with self.subTest(package=eos.name, message=message, flags=flags):
                    with self.assertRaises(subprocess.CalledProcessError) as error:
                        fixture.synthesize(eos, text, phonemes=phonemes, flags=flags)
                    self.assertIn(message, error.exception.stderr)

    def test_rejects_unsupported_options(self):
        for package in (self.eos, self.eos_pte):
            fixture.assert_rejects_unsupported_options(self, package, SHORT)

    def test_profiling_preserves_pcm_and_times_mimi(self):
        expected = self.eos_frames(SHORT, 5)
        for package in (self.eos, self.eos_pte):
            with self.subTest(package=package.name):
                fixture.assert_mimi_profile(self, package, SHORT, expected)

    def test_invalid_sample_rate_fails_before_truncating_output_in_both_modes(self):
        directory = Path(self.temp.name) / "invalid-rate"
        directory.mkdir()
        fixture.save_package(
            directory,
            "pocket_tts",
            fixture.export_programs(self.eos_position),
            frame_rate=10.0,
            sample_rate=0,
        )
        output = directory / "existing.f32"
        output.write_bytes(b"existing audio")
        for enabled in ("false", "true"):
            result = subprocess.run(
                [
                    os.environ["ET_AUDIO"],
                    f"--model_dir={directory}",
                    f"--output={output}",
                    f"--text={SHORT}",
                    f"--profile={enabled}",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("sample_rate must be positive, got 0", result.stderr)
            self.assertEqual(output.read_bytes(), b"existing audio")
