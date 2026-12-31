# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from executorch.examples.audio.flow_lm_programs import ExecuTorchPrograms
from executorch.examples.models.phonon.run_phonon import (
    default_voice_path,
    frame_budget,
    NoiseGenerator,
    PhononRunner,
    prepare_text,
    split_sentences,
)
from executorch.extension.audio.export.adapter import TargetProfile
from executorch.extension.audio.export.lowering import lower
from executorch.extension.audio.export.phonon.adapter import Adapter
from executorch.extension.audio.export.tests.flow_lm_fixtures import (
    random_model,
    tiny_config,
)


class TestHost(unittest.TestCase):
    def test_default_voice_is_the_first_packaged_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "voices.json").write_text(
                '{"voices":[{"file":"voice-first.safetensors"},'
                '{"file":"voice-alt.safetensors"}]}'
            )
            self.assertEqual(default_voice_path(root), root / "voice-first.safetensors")
            (root / "voice-alt.safetensors").touch()
            self.assertEqual(default_voice_path(root), root / "voice-alt.safetensors")

    def test_prepare_text(self):
        self.assertEqual(prepare_text("  hello   world "), ("Hello world.", 3))
        self.assertEqual(
            prepare_text("one two three four five?"), ("One two three four five?", 1)
        )

    def test_prepare_text_handles_latin_1_letters(self):
        self.assertEqual(prepare_text("élan"), ("Élan.", 3))
        self.assertEqual(prepare_text("él llegó al café"), ("Él llegó al café.", 3))
        self.assertEqual(prepare_text("3º"), ("3º.", 3))
        self.assertEqual(prepare_text("÷ ×"), ("÷ ×", 3))

    def test_noise_generator(self):
        # The first splitmix64 output for seed 0.
        self.assertEqual(
            NoiseGenerator(0)._uniform(), (0xE220A8397B1DCDAF >> 11) * 2.0**-53
        )
        noise = NoiseGenerator(3).normal(20000, 1.0)
        self.assertLess(abs(noise.mean().item()), 0.03)
        self.assertLess(abs(noise.std().item() - 1.0), 0.03)
        self.assertTrue(
            torch.equal(NoiseGenerator(3).normal(32, 0.5), noise[:32] * 0.5)
        )
        self.assertFalse(torch.equal(NoiseGenerator(4).normal(32, 1.0), noise[:32]))

    def test_split_sentences(self):
        count = lambda s: len(s.split())  # noqa: E731
        text = "One two three. Four five six seven. Eight."
        self.assertEqual(
            split_sentences(text, count, 4),
            ["One two three.", "Four five six seven.", "Eight."],
        )
        self.assertEqual(split_sentences(text, count, 100), [text])
        self.assertEqual(split_sentences("a b c d e", count, 2), ["a b", "c d", "e"])

    def test_runner_reuses_explicit_and_stateful_programs(self):
        model = random_model(tiny_config("phonon"), seed=0)
        portable = TargetProfile.for_backend("portable")
        speaker = torch.randn(1, 6, model.cfg.dim)
        reference = None
        with tempfile.TemporaryDirectory() as directory:
            for backend in ("portable", "cuda"):
                bundle = Adapter().prepare(model, TargetProfile.for_backend(backend))
                program = lower(replace(bundle, target=portable)).program
                path = Path(directory) / f"{backend}.pte"
                with path.open("wb") as output:
                    program.get_executorch_program_manager().write_to_file(output)
                runner = PhononRunner(
                    ExecuTorchPrograms(str(path)), lambda text: [1, 2]
                )
                for _ in range(2):
                    pcm, info = runner.synthesize("hi there", speaker, temperature=0.0)
                    self.assertGreater(info["frames"], 0)
                    self.assertLessEqual(
                        info["frames"], frame_budget(2, model.cfg.frame_rate)
                    )
                    self.assertEqual(pcm.size, info["frames"] * model.cfg.frame_samples)
                    if reference is None:
                        reference = pcm
                    else:
                        np.testing.assert_allclose(pcm, reference, atol=1e-5, rtol=0)
