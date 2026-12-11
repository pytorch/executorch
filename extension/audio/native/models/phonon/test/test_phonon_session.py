# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""PhononSession's host logic on a tiny package (see flow_tts_fixture)."""

import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from executorch.extension.audio.fb.native.models.components.test import (
    flow_tts_fixture as fixture,
)
from safetensors.torch import save_file

VOICE_FRAMES = 3
SHORT = "Hi there."
FIRST = (
    "The quick brown fox jumps over the lazy dog while the small cat sleeps "
    "quietly in the warm afternoon sun near the old red barn."
)
SECOND = (
    "A gentle breeze moves through the tall green grass as birds sing their "
    "morning songs above the calm and quiet river today."
)


class VoiceEmbed(torch.nn.Module):
    def forward(self, voice):
        return voice + 1


class PhononSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.tokens = sentencepiece.SentencePieceProcessor(str(fixture.TOKENIZER))
        frames = torch.export.Dim("frames", min=1, max=fixture.MAX_PREFILL)
        voice_embed = (
            VoiceEmbed(),
            (torch.zeros(1, 2, fixture.DIM),),
            ({1: frames},),
        )

        def package(name, eos_position, frame_rate, pte=False, **metadata):
            directory = Path(cls.temp.name) / name
            directory.mkdir()
            save = fixture.save_pte_package if pte else fixture.save_package
            save(
                directory,
                "phonon",
                fixture.export_programs(
                    eos_position, {"voice_embed": voice_embed}, pte=pte
                ),
                frame_rate,
                **metadata,
            )
            save_file(
                {"speaker_wavs": torch.zeros(1, fixture.DIM, VOICE_FRAMES)},
                str(directory / "default-voice.safetensors"),
            )
            return directory

        cls.short_start = VOICE_FRAMES + len(cls.tokens.encode(SHORT))
        # End of speech fires on the third latent; the budget does not bind.
        cls.eos = package("eos", cls.short_start + 1, frame_rate=10.0)
        # End of speech never fires; the frame budget ends each chunk.
        cls.budget = package("budget", 10**6, frame_rate=0.25)
        cls.bad_dim = package("bad_dim", 10**6, frame_rate=1.0, dim=0)
        cls.bad_prefill = package("bad_prefill", 10**6, frame_rate=1.0, max_prefill=8)
        # The same programs as .pte, which the runner runs on ExecuTorch.
        cls.eos_pte = package("eos_pte", cls.short_start + 1, 10.0, pte=True)
        cls.budget_pte = package("budget_pte", 10**6, 0.25, pte=True)
        cls.bad_dim_pte = package("bad_dim_pte", 10**6, 1.0, pte=True, dim=0)
        cls.bad_prefill_pte = package(
            "bad_prefill_pte", 10**6, 1.0, pte=True, max_prefill=8
        )

    def test_generates_until_three_frames_after_end_of_speech(self):
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                pcm, status = fixture.synthesize(eos, SHORT, temperature=0)

                np.testing.assert_array_equal(
                    pcm, fixture.frames(0, self.short_start, 6)
                )
                self.assertEqual(status, "complete")

    def test_continues_mimi_across_chunks_until_the_frame_budget(self):
        first, second = (len(self.tokens.encode(s)) for s in (FIRST, SECOND))
        self.assertTrue(first <= 50 and second <= 50 and first + second > 50)
        n1, n2 = (math.ceil((t / 3 + 2) * 0.25) for t in (first, second))

        for budget in (self.budget, self.budget_pte):
            with self.subTest(package=budget.name):
                pcm, status = fixture.synthesize(
                    budget, f"{FIRST} {SECOND}", temperature=0
                )

                # Ending at the frame budget, before end of speech, truncates it.
                self.assertEqual(status, "truncated")
                np.testing.assert_array_equal(
                    pcm,
                    np.concatenate(
                        [
                            fixture.frames(0, VOICE_FRAMES + first, n1),
                            fixture.frames(n1, VOICE_FRAMES + second, n2),
                        ]
                    ),
                )

    def test_samples_with_the_default_temperature(self):
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                sampled, _ = fixture.synthesize(eos, SHORT)
                exact = fixture.frames(0, self.short_start, 6)

                np.testing.assert_array_equal(sampled[:, :2], exact[:, :2])
                self.assertTrue(np.all(sampled[:, 2] != exact[:, 2]))

    def test_names_what_the_package_gets_wrong(self):
        for package, message in [
            (self.bad_dim, "phonon: Package metadata dim = 0 is outside [1, 65536]"),
            (
                self.bad_prefill,
                "phonon: text_embed input 0: expected Long[1,8] from [1,1], "
                "got Long[1,16] from [1,1]",
            ),
            (
                self.bad_dim_pte,
                "phonon: Package metadata dim = 0 is outside [1, 65536]",
            ),
            (
                self.bad_prefill_pte,
                "phonon: text_embed input 0: expected Long[1,8] from [1,1], "
                "got Long[1,16]",
            ),
        ]:
            with self.subTest(message=message):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    fixture.synthesize(package, SHORT)
                self.assertIn(message, error.exception.stderr)

    def test_rejects_pronunciation_chunks(self):
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    fixture.synthesize(eos, phonemes="hˈaɪ\n")
                self.assertIn("raw text", error.exception.stderr)
