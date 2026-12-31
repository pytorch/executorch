# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
import struct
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


class RectangularVoiceEmbed(torch.nn.Module):
    def forward(self, voice):
        return voice[..., : fixture.DIM] + 1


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


def save_default_voice(directory, voice):
    save_file({"speaker_wavs": voice}, str(directory / "voice-default.safetensors"))
    fixture.write_voice_catalog(directory, ["default"], "en")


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
            save_default_voice(directory, torch.zeros(1, fixture.DIM, VOICE_FRAMES))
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
        cls.no_catalog = package("no_catalog", 0, 1.0)
        (cls.no_catalog / "voices.json").unlink()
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
            save_default_voice(directory, voice)
            pcm, _ = fixture.synthesize(directory, SHORT, temperature=0)
        expected = fixture.frames(0, self.short_start, 6)
        projected = voice[0, 1, -1].item() + 1
        expected[:, 2] += projected + np.cumsum(expected[:, 2])
        np.testing.assert_array_equal(pcm, expected)

    def test_selects_named_voice_with_a_wider_prompt_than_the_backbone(self):
        voice_dim = fixture.DIM + 2
        frames = torch.export.Dim("frames", min=1, max=fixture.MAX_PREFILL)
        extra = {
            "voice_embed": (
                RectangularVoiceEmbed(),
                (torch.zeros(1, 2, voice_dim),),
                ({1: frames},),
            )
        }
        for pte in (False, True):
            directory = Path(self.temp.name) / f"named-{pte}"
            directory.mkdir()
            save = fixture.save_pte_package if pte else fixture.save_package
            save(
                directory,
                "phonon",
                fixture.export_programs(0, extra, pte=pte, flow_lm=VoiceAwareFlowLm),
                10.0,
            )
            fixture.write_voice_catalog(directory, ["first", "alt", "easton"], "es")
            voices = {
                "first": torch.rand(
                    1,
                    voice_dim,
                    VOICE_FRAMES,
                    generator=torch.Generator().manual_seed(3),
                ),
                "alt": torch.rand(
                    1,
                    voice_dim,
                    VOICE_FRAMES,
                    generator=torch.Generator().manual_seed(5),
                ),
            }
            for choice, voice in voices.items():
                save_file(
                    {"speaker_wavs": voice},
                    str(directory / f"voice-{choice}.safetensors"),
                )
            for choice, voice in voices.items():
                with self.subTest(pte=pte, voice=choice):
                    flags = (
                        ["--language=es"]
                        if choice == "first"
                        else ["--language=es", "--voice=alt"]
                    )
                    pcm, status = fixture.synthesize(
                        directory, SHORT, temperature=0, flags=flags
                    )
                    self.assertEqual(status, "complete")
                    expected = fixture.frames(0, self.short_start, 4)
                    expected[:, 2] += (
                        voice[0, 1, -1].item() + 1 + np.cumsum(expected[:, 2])
                    )
                    np.testing.assert_allclose(pcm, expected, atol=1e-5)
            save_file(
                {
                    "speaker_wavs": torch.full(
                        (1, voice_dim, VOICE_FRAMES), float("nan")
                    )
                },
                str(directory / "voice-alt.safetensors"),
            )
            fixture.synthesize(directory, SHORT, temperature=0)
            for flag, message in (
                ("--language=en", 'Unknown language "en"'),
                (
                    "--voice=alt",
                    "voice-alt.safetensors: speaker_wavs contains non-finite values",
                ),
                (
                    "--voice=easton",
                    'Voice "easton" isn\'t installed. Add voice-easton.safetensors',
                ),
            ):
                with self.subTest(pte=pte, flag=flag), self.assertRaises(
                    subprocess.CalledProcessError
                ) as error:
                    fixture.synthesize(directory, SHORT, temperature=0, flags=[flag])
                self.assertIn(message, error.exception.stderr)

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

    def test_writes_wav(self):
        pcm = fixture.frames(0, self.short_start, 6).tobytes()
        header = struct.pack(
            "<4sI8sIHHIIHHH4sII4sI",
            b"RIFF",
            50 + len(pcm),
            b"WAVEfmt ",
            18,
            3,
            1,
            fixture.SAMPLE_RATE,
            4 * fixture.SAMPLE_RATE,
            4,
            32,
            0,
            b"fact",
            4,
            len(pcm) // 4,
            b"data",
            len(pcm),
        )
        for name in ("output.wav", "OUTPUT.WAV"):
            with self.subTest(name=name):
                output = self.eos / name
                output.write_bytes(b"old audio" * 100)
                subprocess.run(
                    [
                        os.environ["ET_AUDIO"],
                        "tts",
                        f"--model_dir={self.eos}",
                        f"--output={output}",
                        f"--text={SHORT}",
                        "--temperature=0",
                    ],
                    check=True,
                )
                self.assertEqual(header + pcm, output.read_bytes())

    def test_keeps_the_output_file_when_synthesis_fails(self):
        for name in ("kept.wav", "kept.f32"):
            with self.subTest(name=name):
                output = self.eos / name
                output.write_text("kept")
                result = subprocess.run(
                    [
                        os.environ["ET_AUDIO"],
                        "tts",
                        f"--model_dir={self.eos}",
                        f"--output={output}",
                        "--text= ",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(0, result.returncode)
                self.assertIn("Text is empty", result.stderr)
                self.assertEqual("kept", output.read_text())

    def test_describes_the_package(self):
        for package in (self.eos, self.eos_pte):
            with self.subTest(package=package.name):
                result = subprocess.run(
                    [os.environ["ET_AUDIO"], "info", f"--model_dir={package}"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(
                    f"model: phonon\nsample rate: {fixture.SAMPLE_RATE} Hz\n"
                    "task: tts\ninput: text\ntemperature: yes\nspeed: no\n"
                    "text cleanup: yes\ndefault voice: default\nvoices: default\n"
                    "default language: en\nlanguages: en\n",
                    result.stdout,
                )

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
            (self.no_catalog, "Missing model asset voices.json"),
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

    def test_rejects_empty_text_and_pronunciation_chunks(self):
        for eos in (self.eos, self.eos_pte):
            for text, phonemes, message in (
                (" \t ", None, "Text is empty"),
                (None, "hˈaɪ\n", "raw text"),
            ):
                with self.subTest(package=eos.name, message=message):
                    with self.assertRaises(subprocess.CalledProcessError) as error:
                        fixture.synthesize(eos, text, phonemes=phonemes)
                    self.assertIn(message, error.exception.stderr)

    def test_rejects_unsupported_options(self):
        for package in (self.eos, self.eos_pte):
            fixture.assert_rejects_unsupported_options(
                self,
                package,
                SHORT,
                {
                    "--voice=alba": 'Unknown voice "alba"; choose from default',
                    "--language=fr": 'Unknown language "fr"; choose from en',
                    "--speed=1.5": "no speed control",
                },
            )
