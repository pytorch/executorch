# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Black-box OpenAI audio API conformance checks against a live server.

Point at any running server:
    OPENAI_BASE_URL=http://127.0.0.1:8000 OPENAI_MODEL=phonon ...
"""

from __future__ import annotations

import io
import json
import os
import unittest
import urllib.error
import urllib.request
import wave


def run_conformance_checks(
    test_case: unittest.TestCase,
    base_url: str,
    model_id: str,
) -> tuple[bytes, bytes, int]:
    """Validate /health, /v1/models, and /v1/audio/speech (wav, pcm, errors).

    Returns (wav_pcm_bytes, streamed_pcm_bytes, sample_rate).
    """
    base = base_url.rstrip("/")

    with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
        test_case.assertEqual(resp.status, 200)
        test_case.assertEqual(json.loads(resp.read()), {"status": "ok"})

    with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as resp:
        test_case.assertEqual(resp.status, 200)
        models = json.loads(resp.read())
    test_case.assertEqual(models["object"], "list")
    matching = [m for m in models["data"] if m["id"] == model_id]
    test_case.assertEqual(len(matching), 1)
    sample_rate = matching[0]["sample_rate"]
    test_case.assertGreater(sample_rate, 0)

    def post_speech(payload: dict) -> urllib.response.addinfourl:
        req = urllib.request.Request(
            f"{base}/v1/audio/speech",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=60)

    with post_speech(
        {
            "model": model_id,
            "input": "Hi there.",
            "voice": "default",
            "response_format": "wav",
            "temperature": 0.0,
            "seed": 0,
        }
    ) as resp:
        test_case.assertEqual(resp.status, 200)
        test_case.assertEqual(resp.headers.get("X-Sample-Rate"), str(sample_rate))
        wav_bytes = resp.read()

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        test_case.assertEqual(wf.getnchannels(), 1)
        test_case.assertEqual(wf.getsampwidth(), 2)
        test_case.assertEqual(wf.getframerate(), sample_rate)
        wav_pcm = wf.readframes(wf.getnframes())
    test_case.assertGreater(len(wav_pcm), 0)

    with post_speech(
        {
            "model": model_id,
            "input": "Hi there.",
            "voice": "default",
            "response_format": "pcm",
            "temperature": 0.0,
            "seed": 0,
        }
    ) as resp:
        test_case.assertEqual(resp.status, 200)
        test_case.assertEqual(resp.headers.get("X-Sample-Rate"), str(sample_rate))
        streamed_pcm = resp.read()
    test_case.assertEqual(streamed_pcm, wav_pcm)

    # Error shape: unsupported format -> 400 unsupported_parameter.
    with test_case.assertRaises(urllib.error.HTTPError) as ctx:
        post_speech(
            {
                "model": model_id,
                "input": "Hi there.",
                "voice": "default",
                "response_format": "mp3",
            }
        )
    test_case.assertEqual(ctx.exception.code, 400)
    err = json.loads(ctx.exception.read())["error"]
    test_case.assertEqual(err["code"], "unsupported_parameter")

    # Unknown model -> 404 model_not_found.
    with test_case.assertRaises(urllib.error.HTTPError) as ctx:
        post_speech(
            {"model": "missing-model", "input": "Hi there.", "voice": "default"}
        )
    test_case.assertEqual(ctx.exception.code, 404)
    err = json.loads(ctx.exception.read())["error"]
    test_case.assertEqual(err["code"], "model_not_found")

    return wav_pcm, streamed_pcm, sample_rate


class OpenAIAudioConformanceTest(unittest.TestCase):
    def test_live_server_conformance(self) -> None:
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not base_url:
            self.skipTest("set OPENAI_BASE_URL to run against a live audio server")
        model_id = os.environ.get("OPENAI_MODEL", "executorch")
        run_conformance_checks(self, base_url, model_id)
