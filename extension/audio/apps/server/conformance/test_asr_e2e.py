# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
from executorch.extension.audio.apps.server.conformance.servers import run_cpp_server
from executorch.extension.audio.export.export import export_audio
from tokenizers import decoders, models, Tokenizer
from transformers import (
    GenerationConfig,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
)


def _make_wav(samples: np.ndarray, sr: int = 16000) -> bytes:
    raw = np.asarray(samples, dtype="<f4").tobytes()
    return (
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(raw),
            b"WAVE",
            b"fmt ",
            16,
            3,
            1,
            sr,
            sr * 4,
            4,
            32,
            b"data",
            len(raw),
        )
        + raw
    )


def _post_asr(
    base: str, fields: list[tuple[str, bytes | str]]
) -> tuple[int, str, bytes]:
    b = "et-asr-boundary"
    body = (
        b"".join(
            f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'.encode()
            + (v.encode() if isinstance(v, str) else v)
            + b"\r\n"
            for k, v in fields
        )
        + f"--{b}--\r\n".encode()
    )
    req = urllib.request.Request(
        f"{base}/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type", ""), err.read()


def _export_tiny_whisper(model_dir: Path, backend: str) -> None:
    ckpt = model_dir.parent / f"ckpt_{backend}"
    ckpt.mkdir()
    tok = Tokenizer(models.BPE({chr(65 + i): i for i in range(64)}, []))
    tok.decoder = decoders.ByteLevel()
    tok.save(str(ckpt / "tokenizer.json"))
    cfg = WhisperConfig(
        vocab_size=64,
        num_mel_bins=80,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=16,
        max_target_positions=24,
        decoder_start_token_id=2,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
        init_std=0.2,
    )
    gen = GenerationConfig.from_model_config(cfg)
    gen.forced_decoder_ids = [[1, None], [2, 6]]
    gen.lang_to_id = {"<|en|>": 3, "<|fr|>": 4}
    gen.task_to_id = {"transcribe": 6}
    gen.no_timestamps_token_id = 63
    gen.begin_suppress_tokens = [1]
    torch.manual_seed(12)
    model = WhisperForConditionalGeneration(cfg).eval()
    model.set_attn_implementation("sdpa")
    model.generation_config = gen
    WhisperFeatureExtractor(feature_size=80).save_pretrained(ckpt)
    export_audio(
        model, family="whisper", assets_dir=ckpt, backend=backend, out_dir=model_dir
    )


class AsrServerE2ETest(unittest.TestCase):
    def test_passes_the_backend_dir_to_the_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "whisper"
            _export_tiny_whisper(model_dir, "native")
            # ggml rejects a backend directory unless GGML_BACKEND_DL is on.
            with (
                self.assertRaisesRegex(RuntimeError, "GGML_BACKEND_DL"),
                run_cpp_server(model_dir, "whisper", f"--backend-dir={tmp}"),
            ):
                pass

    def test_whisper_ptn_and_pte_e2e_and_aba_repeatability(self) -> None:
        t = np.arange(32 * 160, dtype=np.float32) / 16000.0
        wav_a = _make_wav(0.5 * np.sin(2 * np.pi * 440.0 * t))
        wav_b = _make_wav(0.5 * np.sin(2 * np.pi * 1320.0 * t))
        wav_bad_sr = _make_wav(0.3 * np.sin(2 * np.pi * 440.0 * t), sr=44100)
        wav_long = _make_wav(np.zeros(32 * 160 + 160, dtype=np.float32))

        for backend in ("native", "xnnpack"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                model_dir = Path(tmp) / f"whisper_{backend}"
                _export_tiny_whisper(model_dir, backend)
                info = subprocess.run(
                    [os.environ["ET_AUDIO"], "info", f"--model_dir={model_dir}"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                model_id = f"whisper-{backend}"
                with run_cpp_server(model_dir, model_id) as base:
                    with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
                        self.assertEqual(json.loads(r.read()), {"status": "ok"})
                    with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
                        card = json.loads(r.read())["data"][0]
                    info_kv = dict(
                        line.split(": ", 1)
                        for line in info.splitlines()
                        if ": " in line
                    )
                    self.assertEqual(card["task"], info_kv["task"])
                    self.assertEqual(
                        f"{card['sample_rate']} Hz", info_kv["sample rate"]
                    )
                    self.assertEqual(str(card["mel_bins"]), info_kv["mel bins"])
                    self.assertEqual(
                        f"{card['min_frames']} to {card['max_frames']}",
                        info_kv["mel frames"],
                    )
                    self.assertEqual(card["hop_length"], 160)
                    self.assertEqual(
                        (
                            "detected"
                            if card["detects_language"]
                            else card["languages"][0]
                        ),
                        info_kv["default language"],
                    )
                    self.assertEqual(", ".join(card["languages"]), info_kv["languages"])

                    # A-B-A repeated-clip test verifies cross-attention KV reset.
                    st1, ct1, b1 = _post_asr(
                        base, [("model", model_id), ("file", wav_a), ("language", "en")]
                    )
                    st2, _, b2 = _post_asr(
                        base, [("model", model_id), ("file", wav_b), ("language", "fr")]
                    )
                    st3, ct3, b3 = _post_asr(
                        base,
                        [
                            ("model", model_id),
                            ("file", wav_a),
                            ("language", "en"),
                            ("response_format", "text"),
                        ],
                    )
                    self.assertEqual((st1, st2, st3), (200, 200, 200))
                    self.assertIn("application/json", ct1)
                    self.assertIn("text/plain", ct3)
                    text_a = json.loads(b1)["text"]
                    text_b = json.loads(b2)["text"]
                    self.assertTrue(text_a)
                    self.assertTrue(text_b)
                    self.assertNotEqual(text_a, text_b)
                    self.assertEqual(text_a, b3.decode())
                    mel_a = Path(tmp) / "a.bin"
                    WhisperFeatureExtractor(feature_size=80)(
                        0.5 * np.sin(2 * np.pi * 440.0 * t),
                        sampling_rate=16000,
                        return_tensors="np",
                        padding="do_not_pad",
                        truncation=False,
                    ).input_features[0].astype("<f4").tofile(mel_a)
                    cli_text = subprocess.run(
                        [
                            os.environ["ET_AUDIO"],
                            "asr",
                            f"--model_dir={model_dir}",
                            f"--mel={mel_a}",
                            "--language=en",
                            "--noprofile",
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout.rstrip("\n")
                    self.assertEqual(text_a, cli_text)

                    st_sr, _, b_sr = _post_asr(
                        base, [("model", model_id), ("file", wav_bad_sr)]
                    )
                    self.assertEqual(st_sr, 400)
                    self.assertIn("44100", b_sr.decode())
                    self.assertIn("16000", b_sr.decode())
                    self.assertEqual(
                        _post_asr(base, [("model", model_id), ("file", wav_long)])[0],
                        400,
                    )
                    self.assertEqual(
                        _post_asr(
                            base,
                            [("model", model_id), ("file", wav_a), ("prompt", "x")],
                        )[0],
                        400,
                    )
