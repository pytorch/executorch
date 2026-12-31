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

CATALOG_PCM_SCALE = 32768
FRAMES_BEFORE_EOS = 6


class CatalogMimi(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, latent, state):
        result = self.decoder(latent, state)
        if isinstance(result, tuple):
            pcm, next_state = result
            return pcm / CATALOG_PCM_SCALE, next_state
        return result / CATALOG_PCM_SCALE


class CatalogFlowLm(fixture.FlowLm):
    def __init__(self, eos_position):
        super().__init__(eos_position)
        cache = torch.zeros(1, 1, fixture.MAX_CONTEXT, fixture.DIM)
        self.register_buffer("cache", cache, persistent=False)

    def forward(self, embeds, positions, noise, kv, compute_kv):
        last = embeds[:, -1, :]
        position = positions[-1:].float().view(1, 1)
        latent = torch.cat([position, last[:, :1] + noise[:, :1]], dim=1)
        voice = kv[0] + 2 * kv[1] + 4 * kv[2] + 8 * kv[3]
        rows = embeds * compute_kv + voice
        self.cache.index_copy_(2, positions, rows.unsqueeze(1))
        latent = latent + self.cache[0, 0, 17, 1:2]
        return latent, position - self.eos_position, (last + 1).unsqueeze(1)


class PocketTtsSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.tokens = sentencepiece.SentencePieceProcessor(str(fixture.TOKENIZER))

        def package(name, eos_position, frame_rate, pte=False, **metadata):
            directory = Path(cls.temp.name) / name
            directory.mkdir()
            fixture.save_pocket_package(
                directory, eos_position, frame_rate, pte=pte, **metadata
            )
            return directory

        cls.eos_position = max(cls.start(SHORT), cls.start(FIVE_WORDS)) + 6
        cls.eos = package("eos", cls.eos_position, 10.0)
        cls.eos_pte = package("eos_pte", cls.eos_position, 10.0, pte=True)
        cls.budget = package("budget", 10**6, 0.25)
        cls.budget_pte = package("budget_pte", 10**6, 0.25, pte=True)
        cls.package = staticmethod(package)

    @classmethod
    def start(cls, text):
        return fixture.VOICE_FRAMES + len(cls.tokens.encode(text))

    def eos_frames(self, text, frames_from_eos):
        start = self.start(text)
        eos = max(self.eos_position + 1 - start, FRAMES_BEFORE_EOS)
        return fixture.frames(0, start, eos + frames_from_eos)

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
        size = len(self.tokens.encode(SHORT)) / 3 + 2
        complete = FRAMES_BEFORE_EOS + 5
        for limit, expected in ((complete - 1, "truncated"), (complete, "complete")):
            for pte in (False, True):
                with self.subTest(limit=limit, pte=pte):
                    package = self.package(
                        f"limit-{limit}-{pte}", 0, 0.99 * limit / size, pte=pte
                    )
                    pcm, status = fixture.synthesize(package, SHORT, temperature=0)
                    self.assertEqual(status, expected)
                    np.testing.assert_array_equal(
                        pcm, fixture.frames(0, self.start(SHORT), limit)
                    )

    def test_restarts_each_chunk_from_the_voice_until_the_frame_budget(self):
        first, second = (self.tokens.encode(s) for s in (FIRST, SECOND))
        self.assertTrue(
            len(first) <= 50 and len(second) <= 50 and len(first) + len(second) > 50
        )
        n1, n2 = (math.ceil((len(s) / 3 + 2) * 0.25) for s in (first, second))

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
                            fixture.frames(0, self.start(FIRST), n1),
                            fixture.frames(0, self.start(SECOND), n2),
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

    def test_names_what_the_voice_gets_wrong(self):
        shape = (1, 2, 1, fixture.VOICE_FRAMES, 1)
        for pte in (False, True):
            package = self.package(f"bad-voice-{pte}", 0, 1.0, pte=pte)
            for caches, message in (
                (
                    torch.zeros(*shape, fixture.DIM + 1),
                    "cache has invalid shape [2,1,3,1,5]",
                ),
                (
                    torch.full((*shape, fixture.DIM), float("nan")),
                    "cache contains non-finite values",
                ),
            ):
                fixture.save_voice(package, "alba", fixture.VOICE_FRAMES, caches)
                with self.subTest(pte=pte, message=message), self.assertRaises(
                    subprocess.CalledProcessError
                ) as error:
                    fixture.synthesize(package, SHORT)
                self.assertIn(
                    f"voice-alba.safetensors: transformer.layers.0.self_attn/{message}",
                    error.exception.stderr,
                )
            (package / "voices.json").unlink()
            with self.subTest(pte=pte), self.assertRaises(
                subprocess.CalledProcessError
            ) as error:
                fixture.synthesize(package, SHORT)
            self.assertIn("Missing model asset voices.json", error.exception.stderr)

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

    def test_catalog_selects_voice_and_checks_language(self):
        for pte in (False, True):
            decoder, decoder_args, _ = fixture.mimi_program(pte)
            directory = self.package(
                f"catalog-{pte}",
                0,
                10.0,
                pte=pte,
                flow_lm=CatalogFlowLm,
                layers=2,
                extra={"mimi_decode": (CatalogMimi(decoder), decoder_args, None)},
            )
            fixture.write_voice_catalog(directory, ["estelle", "anna", "alba"], "fr")
            cases = (("alba", 18, 1.0), ("estelle", 20, 2.0))
            for name, frames, value in cases:
                capacity = frames + 3
                cache = torch.arange(capacity * fixture.DIM, dtype=torch.float32)
                keys = cache.reshape(1, capacity, 1, fixture.DIM)
                caches = [
                    torch.stack((keys + value + offset, keys + value + offset + 100))
                    for offset in (0, 1000)
                ]
                fixture.save_voice(directory, name, frames, caches)
            expected_audio = {}
            for name, frames, value in cases:
                flags = ["--language=fr"]
                if name == "alba":
                    flags.append("--voice=alba")
                with self.subTest(pte=pte, voice=name):
                    try:
                        pcm, status = fixture.synthesize(
                            directory, SHORT, temperature=0, flags=flags
                        )
                    except subprocess.CalledProcessError as error:
                        self.fail(error.stderr)
                    self.assertEqual(status, "complete")
                    expected = fixture.frames(
                        0, frames + len(self.tokens.encode(SHORT)), 11
                    )
                    # Channel 1 holds the real part of key channels 2 and 3 before RoPE.
                    angle = 17 / math.sqrt(fixture.MAX_PERIOD)
                    row = 4 * 17 + value
                    for weight, offset in ((1, 0), (4, 1000)):
                        real, imaginary = row + offset + 2, row + offset + 3
                        expected[:, 1:] += weight * (
                            real * math.cos(angle) + imaginary * math.sin(angle)
                        )
                    for weight, offset in ((2, 100), (8, 1100)):
                        expected[:, 1:] += weight * (row + offset + 1)
                    expected /= CATALOG_PCM_SCALE
                    np.testing.assert_allclose(pcm, expected, rtol=1e-6)
                    expected_audio[name] = pcm
            first_clause = FIRST.removesuffix("?") + ","
            self.assertLessEqual(len(self.tokens.encode(f"{SHORT} {first_clause}")), 50)
            self.assertGreater(len(self.tokens.encode(f"{first_clause} {SECOND}")), 50)
            pcm, status = fixture.synthesize(
                directory, f"{SHORT} {first_clause} {SECOND}", temperature=0
            )
            self.assertEqual(status, "complete")
            self.assertEqual(np.count_nonzero(pcm[:, 0] == 1 / CATALOG_PCM_SCALE), 2)

            for flag, message in (
                ("--language=en", 'Unknown language "en"'),
                ("--speed=1.5", "no speed control"),
                (
                    "--voice=unknown",
                    'Unknown voice "unknown"; choose from estelle, alba',
                ),
                (
                    "--voice=anna",
                    'Voice "anna" isn\'t installed. Add voice-anna.safetensors',
                ),
            ):
                with self.subTest(pte=pte, flag=flag), self.assertRaises(
                    subprocess.CalledProcessError
                ) as error:
                    fixture.synthesize(directory, SHORT, temperature=0, flags=[flag])
                self.assertIn(message, error.exception.stderr)

            fixture.write_voice_catalog(directory, ["anna", "alba", "estelle"], "fr")
            pcm, _ = fixture.synthesize(directory, SHORT, temperature=0)
            np.testing.assert_array_equal(pcm, expected_audio["alba"])

            for voices, message in (
                (["anna"], "none of the listed voice files are in the package"),
                (["estelle", "estelle"], "invalid or duplicate voice: estelle"),
                (["../alba"], "invalid or duplicate voice: ../alba"),
                (["a" * 60_000], "invalid or duplicate voice:"),
            ):
                fixture.write_voice_catalog(directory, voices, "fr")
                with self.subTest(pte=pte, voices=voices), self.assertRaises(
                    subprocess.CalledProcessError
                ) as error:
                    fixture.synthesize(directory, SHORT, temperature=0)
                self.assertIn(message, error.exception.stderr)
            fixture.write_voice_catalog(directory, ["alba"], "en-US")
            with self.assertRaises(subprocess.CalledProcessError) as error:
                fixture.synthesize(directory, SHORT, temperature=0)
            self.assertIn(
                "Unsupported Pocket TTS language: en-US", error.exception.stderr
            )

    def test_profiling_preserves_pcm_and_times_mimi(self):
        expected = self.eos_frames(SHORT, 5)
        for package in (self.eos, self.eos_pte):
            with self.subTest(package=package.name):
                fixture.assert_mimi_profile(self, package, SHORT, expected)

    def test_invalid_sample_rate_fails_before_truncating_output_in_both_modes(self):
        directory = self.package("invalid-rate", 0, 10.0, sample_rate=0)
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
