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
FIVE_WORDS = "One two three four five."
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


class MimiWithoutState(torch.nn.Module):
    def forward(self, latent):
        return torch.cat([latent, latent[:, :, :1]], dim=2)


class MimiWithWrongState(fixture.MimiWithState):
    def forward(self, latent, frames):
        pcm, frames = super().forward(latent, frames)
        return pcm, frames.repeat(2)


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

        def package(name, eos_position, frame_rate, pte=False, mimi=None, **metadata):
            directory = Path(cls.temp.name) / name
            directory.mkdir()
            save = fixture.save_pte_package if pte else fixture.save_package
            extra = {"voice_embed": cls.voice_embed}
            if mimi is not None:
                extra["mimi_decode"] = mimi
            save(
                directory,
                "phonon",
                fixture.export_programs(eos_position, extra, pte=pte),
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
        cls.eos_pte = package("eos_pte", cls.short_start + 1, 10.0, pte=True)
        (cls.eos_pte / "phonon.pte").rename(cls.eos_pte / "phonon_8da4w.pte")
        cls.external_pte = package(
            "external", cls.short_start + 1, 10.0, pte=True, external_constants=True
        )
        cls.budget_pte = package("budget_pte", 10**6, 0.25, pte=True)
        cls.missing_model = package(
            "missing_model", 0, 1.0, pte=True, include_model=False
        )
        cls.empty_model = package("empty_model", 0, 1.0, pte=True, model="")
        cls.bad_model = package("bad_model", 0, 1.0, pte=True, model=7)
        cls.bad_dim_pte = package("bad_dim_pte", 10**6, 1.0, pte=True, dim=0)
        cls.bad_rate = package("bad_rate", 0, 1.0, pte=True, sample_rate=0)
        cls.bad_bos = package(
            "bad_bos",
            0,
            1.0,
            pte=True,
            bos_embeds=torch.full((1, 1, fixture.DIM + 1), fixture.BOS),
        )
        cls.scalar_bos = package("scalar_bos", 0, 1.0, pte=True, bos_embeds=1)
        cls.bad_flag = package("bad_flag", 0, 1.0, pte=True, mimi_state_in_program=2)
        latent = torch.zeros(1, 1, fixture.LATENT_DIM)
        cls.no_state = package(
            "no_state",
            0,
            1.0,
            pte=True,
            mimi=(MimiWithoutState(), (latent,), None),
        )
        cls.bad_state = package(
            "bad_state",
            0,
            1.0,
            pte=True,
            mimi=(MimiWithWrongState(), (latent, torch.zeros(1)), None),
        )
        cls.bad_prefill_pte = package(
            "bad_prefill_pte", 10**6, 1.0, pte=True, max_prefill=8
        )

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
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                pcm, status = fixture.synthesize(eos, SHORT, temperature=0)

                np.testing.assert_array_equal(
                    pcm, fixture.frames(0, self.short_start, 6)
                )
                self.assertEqual(status, "complete")

    def test_keeps_one_frame_after_end_of_speech_for_longer_text(self):
        start = VOICE_FRAMES + len(self.tokens.encode(FIVE_WORDS))
        self.assertGreater(start, self.short_start + 1)
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                pcm, _ = fixture.synthesize(eos, FIVE_WORDS, temperature=0)
                np.testing.assert_array_equal(pcm, fixture.frames(0, start, 2))

    def test_cleans_up_the_text_unless_told_not_to(self):
        for eos in (self.eos, self.eos_pte):
            for flags, received in (
                ((), SHORT),
                (("--normalize_text=false",), "hi there"),
            ):
                with self.subTest(package=eos.name, received=received):
                    pcm, _ = fixture.synthesize(
                        eos, "hi there", temperature=0, flags=flags
                    )
                    start = VOICE_FRAMES + len(self.tokens.encode(received))
                    self.assertEqual(pcm[0, 1], start)

    def test_profiling_preserves_pcm_and_times_mimi(self):
        expected = fixture.frames(0, self.short_start, 6)
        for package in (self.eos, self.eos_pte):
            with self.subTest(package=package.name):
                fixture.assert_mimi_profile(self, package, SHORT, expected)

    def test_loads_external_weights(self):
        self.assertTrue(any(p.suffix == ".ptd" for p in self.external_pte.iterdir()))
        pcm, _ = fixture.synthesize(self.external_pte, SHORT, temperature=0)
        np.testing.assert_array_equal(pcm, fixture.frames(0, self.short_start, 6))

    def test_continues_mimi_across_chunks_until_the_frame_budget(self):
        first, second = (len(self.tokens.encode(s)) for s in (FIRST, SECOND))
        self.assertTrue(first <= 50 and second <= 50 and first + second > 50)
        n1, n2 = (math.ceil((t / 3 + 2) * 0.25) for t in (first, second))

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
                            fixture.frames(0, VOICE_FRAMES + first, n1),
                            fixture.frames(n1, VOICE_FRAMES + second, n2),
                        ]
                    ),
                )

    def test_samples_with_the_default_temperature(self):
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                sampled, _ = fixture.synthesize(eos, SHORT)
                explicit, _ = fixture.synthesize(eos, SHORT, temperature=0.5)
                np.testing.assert_array_equal(sampled, explicit)
                exact = fixture.frames(0, self.short_start, 6)

                np.testing.assert_array_equal(sampled[:, :2], exact[:, :2])
                self.assertTrue(np.all(sampled[:, 2] != exact[:, 2]))

    def test_names_what_the_package_gets_wrong(self):
        for package, message in [
            (self.missing_model, "Package lacks metadata model"),
            (self.empty_model, "Package metadata model must be a nonempty string"),
            (self.bad_model, "Package metadata model must be a nonempty string"),
            (self.bad_rate, "Package metadata sample_rate = 0 is outside"),
            (
                self.bad_bos,
                "bos_embeds output 0: expected Float[1,1,4], got Float[1,1,5]",
            ),
            (self.scalar_bos, "bos_embeds output 0 is not a supported tensor"),
            (self.bad_flag, "mimi_state_in_program = 2 is outside [0, 1]"),
            (self.no_state, "mimi_decode requires at least one state input"),
            (self.bad_state, "mimi_decode output 1: expected Float[1], got Float[2]"),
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
            with self.subTest(package=package.name):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    fixture.synthesize(package, SHORT)
                self.assertIn(message, error.exception.stderr)

    def test_rejects_pronunciation_chunks(self):
        for eos in (self.eos, self.eos_pte):
            with self.subTest(package=eos.name):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    fixture.synthesize(eos, phonemes="hˈaɪ\n")
                self.assertIn("raw text", error.exception.stderr)

    def test_rejects_unsupported_options(self):
        for package in (self.eos, self.eos_pte):
            fixture.assert_rejects_unsupported_options(self, package, SHORT)
