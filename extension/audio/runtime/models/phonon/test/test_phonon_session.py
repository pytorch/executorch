# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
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


class VoiceAwareFlowLm(fixture.FlowLm):
    def __init__(self, eos_position):
        super().__init__(eos_position)
        self.register_buffer("channel_sum", torch.zeros(1, 1))

    def forward(self, embeds, positions, noise):
        self.channel_sum.add_(embeds[:, -1, 1:2])
        return super().forward(embeds, positions, noise + self.channel_sum)


class PhononSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.tokens = sentencepiece.SentencePieceProcessor(str(fixture.TOKENIZER))
        frames = torch.export.Dim("frames", min=1, max=fixture.MAX_PREFILL)
        cls.voice_embed = (
            VoiceEmbed(),
            (torch.zeros(1, 2, fixture.DIM),),
            ({1: frames},),
        )

        def package(name, eos_position, frame_rate, **metadata):
            directory = Path(cls.temp.name) / name
            directory.mkdir()
            fixture.save_package(
                directory,
                "phonon",
                fixture.export_programs(eos_position, {"voice_embed": cls.voice_embed}),
                frame_rate,
                **metadata,
            )
            save_file(
                {"speaker_wavs": torch.zeros(1, fixture.DIM, VOICE_FRAMES)},
                str(directory / "default-voice.safetensors"),
            )
            return directory

        cls.short_start = VOICE_FRAMES + len(cls.tokens.encode(SHORT))
        # The third latent is the first above the EOS threshold.
        cls.eos = package("eos", cls.short_start + 1, frame_rate=10.0)
        cls.budget = package("budget", 10**6, frame_rate=0.25)
        cls.bad_dim = package("bad_dim", 10**6, frame_rate=1.0, dim=0)
        cls.bad_prefill = package("bad_prefill", 10**6, frame_rate=1.0, max_prefill=8)

    def test_prefills_projected_half_precision_voice(self):
        programs = fixture.export_programs(
            self.short_start + 1,
            {"voice_embed": self.voice_embed},
            flow_lm=VoiceAwareFlowLm,
        )
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            fixture.save_package(directory, "phonon", programs, frame_rate=10.0)
            voice = torch.arange(fixture.DIM * VOICE_FRAMES, dtype=torch.float16)
            voice = voice.reshape(1, fixture.DIM, VOICE_FRAMES)
            save_file(
                {"speaker_wavs": voice}, str(directory / "default-voice.safetensors")
            )
            pcm, _ = fixture.synthesize(directory, SHORT, temperature=0)
        expected = fixture.frames(0, self.short_start, 6)
        projected = voice[0, 1, -1].item() + 1
        expected[:, 2] += projected + np.cumsum(expected[:, 2])
        np.testing.assert_array_equal(pcm, expected)

    def test_generates_until_three_frames_after_end_of_speech(self):
        pcm, status = fixture.synthesize(self.eos, SHORT, temperature=0)

        np.testing.assert_array_equal(pcm, fixture.frames(0, self.short_start, 6))
        self.assertEqual(status, "complete")

    def test_continues_mimi_across_chunks_until_the_frame_budget(self):
        first, second = (len(self.tokens.encode(s)) for s in (FIRST, SECOND))
        self.assertTrue(first <= 50 and second <= 50 and first + second > 50)
        n1, n2 = (math.ceil((t / 3 + 2) * 0.25) for t in (first, second))

        pcm, status = fixture.synthesize(
            self.budget, f"{FIRST} {SECOND}", temperature=0
        )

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
        sampled, _ = fixture.synthesize(self.eos, SHORT)
        explicit, _ = fixture.synthesize(self.eos, SHORT, temperature=0.5)
        np.testing.assert_array_equal(sampled, explicit)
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
        ]:
            with self.subTest(package=package.name):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    fixture.synthesize(package, SHORT)
                self.assertIn(message, error.exception.stderr)

    def test_rejects_pronunciation_chunks(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            fixture.synthesize(self.eos, phonemes="hˈaɪ\n")
        self.assertIn("raw text", error.exception.stderr)
