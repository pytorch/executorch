# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import sentencepiece
import torch
import uvicorn
from executorch.extension.audio.apps.server.conformance.test_openai_audio_contract import (
    run_conformance_checks,
)
from executorch.extension.audio.apps.server.python.server import build_app
from executorch.extension.audio.apps.server.python.worker_client import (
    spawn_audio_worker,
)
from executorch.extension.audio.runtime.models.components.test import (
    flow_tts_fixture as fixture,
)
from safetensors.torch import save_file

VOICE_FRAMES = 3
SHORT_TEXT = "Hi there."


class _VoiceEmbed(torch.nn.Module):
    def forward(self, voice: torch.Tensor) -> torch.Tensor:
        return voice + 1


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
    frames = torch.export.Dim("frames", min=1, max=fixture.MAX_PREFILL)
    voice_embed = (
        _VoiceEmbed(),
        (torch.zeros(1, 2, fixture.DIM),),
        ({1: frames},),
    )
    short_start = VOICE_FRAMES + len(tokens.encode(SHORT_TEXT))
    save = fixture.save_pte_package if pte else fixture.save_package
    save(
        directory,
        "phonon",
        fixture.export_programs(short_start + 1, {"voice_embed": voice_embed}, pte=pte),
        frame_rate=10.0,
        sample_rate=sample_rate,
    )
    save_file(
        {"speaker_wavs": torch.zeros(1, fixture.DIM, VOICE_FRAMES)},
        str(directory / "default-voice.safetensors"),
    )


class PhononServerE2ETest(unittest.TestCase):
    def test_ptn_matches_et_audio(self) -> None:
        self._check_live_server(pte=False, expected_sample_rate=24000)

    def test_pte_matches_et_audio(self) -> None:
        self._check_live_server(pte=True, expected_sample_rate=16000)

    def _check_live_server(self, *, pte: bool, expected_sample_rate: int) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        model_dir = Path(temp.name)
        _make_model(model_dir, pte=pte, sample_rate=expected_sample_rate)
        expected_f32, status = fixture.synthesize(model_dir, SHORT_TEXT, temperature=0)
        self.assertEqual(status, "complete")
        expected_pcm = _f32_to_s16le_bytes(expected_f32)

        worker = spawn_audio_worker(
            [
                os.environ["AUDIO_WORKER"],
                f"--model_dir={model_dir}",
                "--threads=2",
            ]
        )
        self.addCleanup(worker.close)
        app = build_app(worker, model_id="phonon-e2e")

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, log_level="error", lifespan="off", access_log=False)
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        deadline = time.monotonic() + 10.0
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(server.started, "uvicorn did not start")

        try:
            wav_pcm, streamed_pcm, sample_rate = run_conformance_checks(
                self, f"http://127.0.0.1:{port}", "phonon-e2e"
            )
            self.assertEqual(sample_rate, expected_sample_rate)
            self.assertEqual(wav_pcm, expected_pcm)
            self.assertEqual(streamed_pcm, expected_pcm)
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            listener.close()
