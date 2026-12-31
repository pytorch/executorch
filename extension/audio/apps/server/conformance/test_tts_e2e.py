# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import sentencepiece
import torch
from executorch.extension.audio.apps.server.conformance.servers import (
    run_cpp_server,
    run_python_server,
)
from executorch.extension.audio.apps.server.conformance.test_openai_audio_contract import (
    run_conformance_checks,
)
from executorch.extension.audio.runtime.models.components.test import (
    flow_tts_fixture as fixture,
)
from safetensors.torch import save_file

VOICE_FRAMES = 3
SHORT_TEXT = "Hi there."
MODEL_ID = "phonon-e2e"
PCM_SCALE = 64.0


class _VoiceEmbed(torch.nn.Module):
    def forward(self, voice: torch.Tensor) -> torch.Tensor:
        return voice + 1


class _ScaledMimi(torch.nn.Module):
    def __init__(self, decoder: torch.nn.Module) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(
        self, latent: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        result = self.decoder(latent, state)
        if isinstance(result, tuple):
            return result[0] / PCM_SCALE, result[1]
        return result / PCM_SCALE


def _f32_to_s16le_bytes(pcm: np.ndarray) -> bytes:
    samples: list[int] = []
    for x in pcm.reshape(-1).tolist():
        clamped = max(-1.0, min(1.0, float(x)))
        scaled = clamped * 32767.0
        rounded = int(math.copysign(math.floor(abs(scaled) + 0.5), scaled))
        samples.append(max(-32768, min(32767, rounded)))
    return struct.pack(f"<{len(samples)}h", *samples)


def _make_model(directory: Path, *, pte: bool, sample_rate: int) -> None:
    tokens = sentencepiece.SentencePieceProcessor(str(fixture.TOKENIZER))
    eos_position = VOICE_FRAMES + len(tokens.encode(SHORT_TEXT)) + 1
    frames = torch.export.Dim("frames", min=1, max=fixture.MAX_PREFILL)
    decoder, decoder_inputs, decoder_shapes = fixture.mimi_program(pte)
    extra = {
        "voice_embed": (
            _VoiceEmbed(),
            (torch.zeros(1, 2, fixture.DIM),),
            ({1: frames},),
        ),
        "mimi_decode": (_ScaledMimi(decoder), decoder_inputs, decoder_shapes),
    }
    save = fixture.save_pte_package if pte else fixture.save_package
    save(
        directory,
        "phonon",
        fixture.export_programs(eos_position, extra, pte=pte),
        frame_rate=10.0,
        sample_rate=sample_rate,
    )
    save_file(
        {"speaker_wavs": torch.zeros(1, fixture.DIM, VOICE_FRAMES)},
        str(directory / "voice-default.safetensors"),
    )
    fixture.write_voice_catalog(directory, ["default", "anna"], "en")


class TtsServerE2ETest(unittest.TestCase):
    def test_ptn_matches_et_audio(self) -> None:
        self._check_servers(pte=False, sample_rate=24000)

    def test_pte_matches_et_audio(self) -> None:
        self._check_servers(pte=True, sample_rate=16000)

    def _check_servers(self, *, pte: bool, sample_rate: int) -> None:
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp)
            _make_model(model_dir, pte=pte, sample_rate=sample_rate)
            expected_f32, status = fixture.synthesize(
                model_dir, SHORT_TEXT, temperature=0
            )
            self.assertEqual(status, "complete")
            self.assertLess(np.abs(expected_f32).max(), 1)
            expected_pcm = _f32_to_s16le_bytes(expected_f32)

            for run_server in (run_python_server, run_cpp_server):
                with (
                    self.subTest(server=run_server.__name__),
                    run_server(model_dir, MODEL_ID) as url,
                ):
                    wav_pcm, streamed_pcm, served_rate = run_conformance_checks(
                        self,
                        url,
                        MODEL_ID,
                        missing_voice=(
                            "anna",
                            "Voice 'anna' isn't installed. Add voice-anna.safetensors "
                            "to the model directory.",
                        ),
                    )
                    self.assertEqual(served_rate, sample_rate)
                    self.assertEqual(wav_pcm, expected_pcm)
                    self.assertEqual(streamed_pcm, expected_pcm)
