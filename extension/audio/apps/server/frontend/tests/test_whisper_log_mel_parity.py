# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from executorch.extension.audio.export.mel_config import MelConfig
from executorch.extension.audio.export.whisper.adapter import _whisper_mel_config
from executorch.extension.audio.frontend.whisper_log_mel import WhisperAudioProcessor
from transformers import WhisperFeatureExtractor
from transformers.audio_utils import mel_filter_bank
from transformers.utils import is_librosa_available


def _write_wav(path: Path, samples: np.ndarray, pcm16: bool) -> None:
    ch = 1 if samples.ndim == 1 else samples.shape[1]
    flat = samples.reshape(-1)
    if pcm16:
        raw = np.clip(np.round(flat * 32767.0), -32768, 32767).astype("<i2").tobytes()
        tag, bits = 1, 16
    else:
        raw = np.asarray(flat, dtype="<f4").tobytes()
        tag, bits = 3, 32
    align = ch * (bits // 8)
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        tag,
        ch,
        16000,
        16000 * align,
        align,
        bits,
        b"data",
        len(raw),
    )
    path.write_bytes(hdr + raw)


def _signal(length: int, seed: int) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / 16000.0
    noise = np.random.default_rng(seed).standard_normal(length)
    sig = (
        0.35 * np.sin(2 * np.pi * 220 * t)
        + 0.25 * np.sin(2 * np.pi * 660 * t)
        + 0.04 * noise
    )
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


class LogMelParityTest(unittest.TestCase):
    def _run_cpp(self, wav: Path, cfg: MelConfig, min_f: int, max_f: int) -> np.ndarray:
        cfg_path, out_path = wav.with_suffix(".json"), wav.with_suffix(".bin")
        cfg_path.write_text(cfg.to_json())
        res = subprocess.run(
            [
                os.environ["LOG_MEL_CLI"],
                str(wav),
                str(cfg_path),
                str(min_f),
                str(max_f),
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        n_mels, n_frames = (int(x) for x in res.stdout.strip().split())
        return np.fromfile(out_path, dtype="<f4").reshape(n_mels, n_frames)

    def test_whisper_parity(self) -> None:
        cases = [
            ("mono_f32_80", 80, 3000, 3000, 56000, False, False, 1),
            ("stereo_pcm16_80", 80, 3000, 3000, 32000, True, True, 2),
            ("full_30s_80", 80, 3000, 3000, 480000, False, False, 3),
            ("mono_f32_128", 128, 3000, 3000, 80000, False, False, 4),
            ("min_pad_0p5s_128", 128, 50, 0, 4000, False, False, 5),
        ]

        def q16(a):
            return np.clip(np.round(a * 32767.0), -32768, 32767) / 32767.0

        with tempfile.TemporaryDirectory() as tmp:
            for name, n_mels, min_f, max_f, length, pcm16, stereo, seed in cases:
                with self.subTest(case=name):
                    wav = Path(tmp) / f"{name}.wav"
                    if stereo:
                        l, r = _signal(length, seed), _signal(length, seed + 99)
                        _write_wav(wav, np.stack([l, r], axis=1), pcm16)
                        mono = (0.5 * (q16(l) + q16(r))).astype(np.float32)
                    else:
                        sig = _signal(length, seed)
                        _write_wav(wav, sig, pcm16)
                        mono = (q16(sig) if pcm16 else sig).astype(np.float32)
                    cfg = _whisper_mel_config(None, n_mels)
                    cpp = self._run_cpp(wav, cfg, min_f, max_f)
                    padded = np.pad(mono, (0, max(0, min_f * 160 - len(mono))))
                    with torch.no_grad():
                        et = (
                            WhisperAudioProcessor(
                                feature_size=n_mels, streaming=(min_f != 3000)
                            )(torch.from_numpy(padded))
                            .squeeze(0)
                            .numpy()
                        )
                    hf = WhisperFeatureExtractor(feature_size=n_mels)(
                        padded,
                        sampling_rate=16000,
                        return_tensors="np",
                        padding="max_length" if min_f == 3000 else "do_not_pad",
                        truncation=False,
                    ).input_features[0]
                    self.assertLess(float(np.max(np.abs(cpp - et))), 2e-4)
                    self.assertLess(float(np.max(np.abs(cpp - hf))), 1e-4)

    def test_parakeet_parity(self) -> None:
        sig = _signal(32080, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "parakeet.wav"
            _write_wav(wav, sig, pcm16=False)
            cfg = MelConfig(
                sample_rate=16000,
                n_mels=128,
                n_fft=512,
                win_length=400,
                hop_length=160,
                preemphasis=0.97,
                periodic_window=False,
                pad_mode="constant",
                log_base="natural",
                log_floor_mode="add",
                log_floor=2**-24,
                normalization="per_feature",
                per_feature_eps=1e-5,
            )
            cpp = self._run_cpp(wav, cfg, 0, 0)
            if is_librosa_available():
                from transformers import ParakeetFeatureExtractor

                out = ParakeetFeatureExtractor(feature_size=128)(
                    sig, sampling_rate=16000, return_tensors="np"
                )
                ref = out.input_features[0, : int(out.attention_mask[0].sum())].T
            else:
                x = torch.from_numpy(sig)
                x = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
                stft = torch.stft(
                    x,
                    512,
                    160,
                    400,
                    torch.hann_window(400, periodic=False),
                    pad_mode="constant",
                    return_complex=True,
                )
                fb = torch.from_numpy(
                    mel_filter_bank(257, 128, 0.0, 8000.0, 16000, "slaney", "slaney").T
                ).to(torch.float32)
                lm = torch.log(fb @ (stft[..., :-1].abs() ** 2) + 2**-24)
                ref = (
                    (lm - lm.mean(-1, keepdim=True)) / (lm.std(-1, keepdim=True) + 1e-5)
                ).numpy()
            self.assertEqual(cpp.shape, ref.shape)
            self.assertLess(float(np.max(np.abs(cpp - ref))), 3e-4)
