# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

try:
    from executorch.extension.audio.apps.python import (
        AsrModel,
        AudioPackage,
        registered_asr_models,
        registered_tts_models,
        TtsStatus,
        write_wav,
    )
except ModuleNotFoundError as error:
    if error.name != "executorch.extension.audio.apps.python._audio" or os.getenv(
        "ET_AUDIO_REQUIRE_PYTHON_BINDINGS"
    ):
        raise
    raise unittest.SkipTest("Build the optional audio Python bindings") from error
from numpy.typing import NDArray


class AudioPythonTest(unittest.TestCase):
    def test_runtime_registry(self) -> None:
        self.assertIn("phonon", registered_tts_models())
        self.assertIn("whisper", registered_asr_models())

    def test_rejects_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, r"package, not 0|No \.pte"):
                AudioPackage(Path(directory))

    def test_synthesis_from_both_formats(self) -> None:
        paths = {
            fmt: os.getenv(f"ET_AUDIO_TEST_TTS_{fmt.upper()}") for fmt in ("ptn", "pte")
        }
        if not any(paths.values()):
            self.skipTest("Set ET_AUDIO_TEST_TTS_PTN or ET_AUDIO_TEST_TTS_PTE")
        text = "Hello from ExecuTorch."
        for fmt, path in paths.items():
            if not path:
                continue
            with self.subTest(format=fmt):
                package = AudioPackage(Path(path))
                self.assertEqual(package.format, fmt)
                self.assertEqual(package.task, "tts")
                model = package.tts()
                second_handle = package.tts()
                del package
                pcm = model.synthesize(text)
                self.assertEqual(pcm.dtype, np.dtype(np.float32))
                self.assertEqual(pcm.ndim, 1)
                self.assertGreater(pcm.size, 0)
                chunks: list[NDArray[np.float32]] = []
                self.assertEqual(model.stream(text, chunks.append), TtsStatus.COMPLETE)
                np.testing.assert_array_equal(np.concatenate(chunks), pcm)

                def stop(
                    chunk: NDArray[np.float32], second_handle=second_handle
                ) -> bool:
                    self.assertGreater(chunk.size, 0)
                    with self.assertRaisesRegex(RuntimeError, "already running"):
                        second_handle.synthesize(text)
                    return False

                self.assertEqual(model.stream(text, stop), TtsStatus.STOPPED)

                def fail(chunk: NDArray[np.float32]) -> bool:
                    raise LookupError("callback failed")

                with self.assertRaisesRegex(LookupError, "callback failed"):
                    model.stream(text, fail)
                np.testing.assert_array_equal(model.synthesize(text), pcm)

    def test_transcription_from_features_and_waveform(self) -> None:
        directory = os.getenv("ET_AUDIO_TEST_ASR")
        waveform_path = os.getenv("ET_AUDIO_TEST_WAV")
        features_path = os.getenv("ET_AUDIO_TEST_MEL")
        if not directory or not waveform_path or not features_path:
            self.skipTest(
                "Set ET_AUDIO_TEST_ASR, ET_AUDIO_TEST_WAV and ET_AUDIO_TEST_MEL"
            )
        model = AsrModel(Path(directory))
        with wave.open(waveform_path, "rb") as recording:
            self.assertEqual(recording.getsampwidth(), 2)
            self.assertEqual(recording.getnchannels(), 1)
            waveform = (
                np.frombuffer(
                    recording.readframes(recording.getnframes()), dtype="<i2"
                ).astype(np.float32)
                / 32768
            )
            rate = recording.getframerate()
        features = np.fromfile(features_path, dtype="<f4").reshape(model.mel_bins, -1)
        with self.assertRaisesRegex(ValueError, "log-mel features with shape"):
            model.transcribe_features(features.T)
        with self.assertRaisesRegex(ValueError, "waveform at"):
            model.transcribe(waveform, rate + 1)
        with self.assertRaisesRegex(TypeError, "floating-point PCM"):
            model.transcribe(waveform.astype(np.int16), rate)
        with self.assertRaisesRegex(ValueError, "finite and normalized"):
            model.transcribe([16.0], rate)
        result = model.transcribe_features(features)
        from_waveform = model.transcribe(waveform, rate)
        self.assertTrue(result.text.strip())
        self.assertEqual(from_waveform.text, result.text)
        self.assertEqual(from_waveform.token_ids, result.token_ids)
        self.assertEqual(from_waveform.status, result.status)
        from_path = model.transcribe(Path(waveform_path))
        self.assertEqual(from_path.token_ids, result.token_ids)
        with self.assertRaisesRegex(ValueError, "Pass sample_rate"):
            model.transcribe(waveform)
        with tempfile.TemporaryDirectory() as temp:
            wrong = Path(temp) / "wrong-rate.wav"
            write_wav(wrong, waveform, 24000)
            with self.assertRaisesRegex(ValueError, "24000 Hz; expected 16000 Hz"):
                model.transcribe(wrong)

    def test_write_wav_encodes_mono_pcm(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "speech.wav"
            write_wav(path, np.array([-2.0, 0.0, 2.0], dtype=np.float16), 24000)
            with wave.open(str(path), "rb") as recorded:
                self.assertEqual(recorded.getframerate(), 24000)
                self.assertEqual(recorded.getnchannels(), 1)
                self.assertEqual(recorded.getsampwidth(), 2)
                self.assertEqual(recorded.readframes(3), b"\x01\x80\x00\x00\xff\x7f")
