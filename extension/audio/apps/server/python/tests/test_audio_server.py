# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import anyio
import httpx
import uvicorn
from executorch.extension.audio.apps.server.python.protocol import (
    ValidatedSpeechRequest,
)
from executorch.extension.audio.apps.server.python.server import build_app
from executorch.extension.audio.apps.server.python.worker_client import (
    AudioWorkerClient,
    finish_shielded,
    spawn_audio_worker,
)
from fastapi.testclient import TestClient


def _mock_worker_cmd(*extra_args: str) -> list[str]:
    binary = os.environ.get("MOCK_AUDIO_WORKER")
    if binary:
        return [binary, *extra_args]
    script = Path(__file__).with_name("mock_worker.py")
    return [sys.executable, "-u", str(script), *extra_args]


def _wait_until(predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FinishShieldedTest(unittest.TestCase):
    def test_cancelled_scope_finishes_cleanup_without_spinning(self) -> None:
        cleaned_up = False

        async def cleanup() -> None:
            nonlocal cleaned_up
            await asyncio.sleep(0.5)
            cleaned_up = True

        async def run() -> None:
            with anyio.CancelScope() as scope:
                scope.cancel()
                await finish_shielded(cleanup())

        start = time.thread_time()
        asyncio.run(run())
        self.assertTrue(cleaned_up)
        self.assertLess(time.thread_time() - start, 0.25)


class AbandonedStreamTest(unittest.TestCase):
    def _check_next_request(
        self, worker: AudioWorkerClient, text: str, *, disconnect: bool
    ) -> None:
        self.addCleanup(worker.close)

        def stream(text: str):
            return worker.synthesize_stream(
                ValidatedSpeechRequest(
                    voice="default",
                    language=None,
                    response_format="pcm",
                    speed=None,
                    normalize_text=True,
                    temperature=None,
                    seed=0,
                    text=text,
                )
            )

        async def run() -> list[str]:
            abandoned = stream(text)
            await anext(abandoned)
            if disconnect:
                await abandoned.aclose()

            async def next_request() -> list[str]:
                return [kind async for kind, _ in stream("Next.")]

            return await asyncio.wait_for(next_request(), timeout=5)

        self.assertEqual(asyncio.run(run()), ["chunk", "chunk", "done"])
        self.assertTrue(worker.healthy)

    def test_stalled_client_does_not_block_next_request(self) -> None:
        self._check_next_request(
            spawn_audio_worker(_mock_worker_cmd()), "Stalled.", disconnect=False
        )

    def test_disconnect_keeps_worker_that_cannot_cancel(self) -> None:
        self._check_next_request(
            spawn_audio_worker(_mock_worker_cmd("--no-cancel")),
            "WAIT_CANCEL",
            disconnect=True,
        )


class AudioServerContractTest(unittest.TestCase):
    def _make_client(
        self,
        *,
        supports_temperature: bool = True,
        allow_openai_voice_aliases: bool = False,
        max_input_chars: int = 4096,
        extra_worker_args: tuple[str, ...] = (),
    ) -> tuple[TestClient, object]:
        extra = ["--supports-temperature"] if supports_temperature else []
        extra.extend(extra_worker_args)
        worker = spawn_audio_worker(_mock_worker_cmd(*extra))
        self.addCleanup(worker.close)
        app = build_app(
            worker,
            model_id="phonon-test",
            max_input_chars=max_input_chars,
            allow_openai_voice_aliases=allow_openai_voice_aliases,
        )
        return TestClient(app), worker

    def test_health_and_models(self) -> None:
        client, worker = self._make_client()

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        models = client.get("/v1/models")
        self.assertEqual(models.status_code, 200)
        body = models.json()
        self.assertEqual(body["object"], "list")
        self.assertEqual(len(body["data"]), 1)
        card = body["data"][0]
        self.assertEqual(card["id"], "phonon-test")
        self.assertEqual(card["task"], "tts")
        self.assertEqual(card["sample_rate"], 24000)
        self.assertEqual(card["voices"], [])
        self.assertEqual(card["languages"], [])
        self.assertFalse(card["supports_speed"])
        self.assertFalse(card["normalizes_text"])

        worker.close()
        down = client.get("/health")
        self.assertEqual(down.status_code, 503)
        self.assertEqual(down.json(), {"status": "unavailable"})

    def test_wav_default_and_exact_samples_and_truncated_status(self) -> None:
        client, _ = self._make_client()

        resp = client.post(
            "/v1/audio/speech",
            json={
                "model": "phonon-test",
                "input": "Hello.",
                "voice": "default",
                "user": "tester",
                "metadata": {"trace": "1"},
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "audio/wav")
        self.assertEqual(resp.headers["x-sample-rate"], "24000")
        self.assertEqual(resp.headers["x-executorch-tts-status"], "complete")

        wav_bytes = resp.content
        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:16], b"WAVEfmt ")
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24000)
            pcm = wf.readframes(wf.getnframes())
        self.assertEqual(len(wav_bytes) - len(pcm), 44)
        samples = list(struct.unpack(f"<{len(pcm) // 2}h", pcm))
        self.assertEqual(samples, [0, 16384, 32767, -32767, -16384])

        trunc = client.post(
            "/v1/audio/speech",
            json={
                "model": "phonon-test",
                "input": "TRUNCATE",
                "voice": "default",
                "response_format": "wav",
            },
        )
        self.assertEqual(trunc.status_code, 200)
        self.assertEqual(trunc.headers["x-executorch-tts-status"], "truncated")

        with self.assertLogs(build_app.__module__, "WARNING") as logs:
            client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "TRUNCATE",
                    "voice": "default",
                    "response_format": "pcm",
                },
            )
        self.assertIn("truncated", logs.output[0])

    def test_pcm_streaming_and_early_error(self) -> None:
        client, _ = self._make_client()

        resp = client.post(
            "/v1/audio/speech",
            json={
                "model": "phonon-test",
                "input": "Stream me.",
                "voice": "default",
                "response_format": "pcm",
                "temperature": 0.25,
                "seed": 7,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "audio/pcm")
        self.assertEqual(resp.headers["x-sample-rate"], "24000")
        samples = list(struct.unpack(f"<{len(resp.content) // 2}h", resp.content))
        self.assertEqual(samples, [0, 16384, 32767, -32767, -16384])

        err = client.post(
            "/v1/audio/speech",
            json={
                "model": "phonon-test",
                "input": "EARLY_ERROR",
                "voice": "default",
                "response_format": "pcm",
            },
        )
        self.assertEqual(err.status_code, 500)
        self.assertEqual(err.json()["error"]["type"], "server_error")
        self.assertEqual(err.json()["error"]["code"], "non_finite_output")

    def test_strict_validation_422_and_404_and_400(self) -> None:
        client, _ = self._make_client(supports_temperature=False, max_input_chars=16)

        bad_422 = [
            {"model": "phonon-test", "input": "", "voice": "default"},
            {"model": "phonon-test", "input": "hi", "voice": "default", "seed": 1.5},
            {"model": "phonon-test", "input": "hi", "voice": "default", "seed": True},
            {
                "model": "phonon-test",
                "input": "hi",
                "voice": "default",
                "temperature": True,
            },
            {
                "model": "phonon-test",
                "input": "hi",
                "voice": "default",
                "unknown_field": 1,
            },
            {
                "model": "phonon-test",
                "input": "hi",
                "voice": "default",
                "language": 123,
            },
            {
                "model": "phonon-test",
                "input": "hi",
                "voice": "default",
                "normalize_text": "no",
            },
        ]
        for payload in bad_422:
            with self.subTest(payload=payload):
                resp = client.post("/v1/audio/speech", json=payload)
                self.assertEqual(resp.status_code, 422)
                err = resp.json()["error"]
                self.assertEqual(err["type"], "invalid_request_error")
                self.assertEqual(err["code"], "invalid_value")

        missing = client.post(
            "/v1/audio/speech",
            json={"model": "other", "input": "hi", "voice": "default"},
        )
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "model_not_found")

        too_long = client.post(
            "/v1/audio/speech",
            json={"model": "phonon-test", "input": "x" * 17, "voice": "default"},
        )
        self.assertEqual(too_long.status_code, 400)
        self.assertEqual(too_long.json()["error"]["code"], "input_too_long")

        unsupported = [
            {"response_format": "mp3"},
            {"response_format": "opus"},
            {"response_format": "aac"},
            {"response_format": "flac"},
            {"stream_format": "sse"},
            {"speed": 1.25},
            {"language": "en"},
            {"instructions": "speak softly"},
            {"temperature": 0.5},
        ]
        for extra in unsupported:
            with self.subTest(extra=extra):
                resp = client.post(
                    "/v1/audio/speech",
                    json={
                        "model": "phonon-test",
                        "input": "hi",
                        "voice": "default",
                        **extra,
                    },
                )
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(resp.json()["error"]["code"], "unsupported_parameter")

        invalid_400 = [
            {"voice": "alloy"},
            {"response_format": "ogg"},
            {"seed": -1},
        ]
        for extra in invalid_400:
            with self.subTest(extra=extra):
                resp = client.post(
                    "/v1/audio/speech",
                    json={
                        "model": "phonon-test",
                        "input": "hi",
                        "voice": "default",
                        **extra,
                    },
                )
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(resp.json()["error"]["code"], "invalid_value")

    def test_voice_aliases_opt_in_and_negative_temperature(self) -> None:
        client, _ = self._make_client(
            supports_temperature=True, allow_openai_voice_aliases=True
        )
        ok = client.post(
            "/v1/audio/speech",
            json={"model": "phonon-test", "input": "hi", "voice": "alloy"},
        )
        self.assertEqual(ok.status_code, 200)

        neg_temp = client.post(
            "/v1/audio/speech",
            json={
                "model": "phonon-test",
                "input": "hi",
                "voice": "default",
                "temperature": -0.1,
            },
        )
        self.assertEqual(neg_temp.status_code, 400)
        self.assertEqual(neg_temp.json()["error"]["code"], "invalid_value")

    def test_phoneme_chunks_fails_startup_preflight(self) -> None:
        worker = spawn_audio_worker(_mock_worker_cmd("--input-kind=phoneme_chunks"))
        self.addCleanup(worker.close)
        with self.assertRaisesRegex(RuntimeError, "phoneme_chunks"):
            build_app(worker, model_id="kokoro-test")

    def test_reports_and_forwards_model_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorded = Path(tmp) / "req.json"
            client, _ = self._make_client(
                allow_openai_voice_aliases=True,
                extra_worker_args=(
                    "--voices=alba,marius",
                    '--missing-voices={"anna":"voice-anna.safetensors"}',
                    "--languages=en,fr",
                    "--supports-speed",
                    "--normalizes-text",
                    f"--record-request={recorded}",
                ),
            )

            card = client.get("/v1/models").json()["data"][0]
            self.assertEqual(card["voices"], ["alba", "marius"])
            self.assertEqual(card["languages"], ["en", "fr"])
            self.assertTrue(card["supports_speed"])
            self.assertTrue(card["normalizes_text"])

            resp = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Hello.",
                    "voice": "default",
                },
            )
            self.assertEqual(resp.status_code, 200)
            req = json.loads(recorded.read_text())
            self.assertIsNone(req["voice"])
            self.assertIsNone(req["language"])
            self.assertIsNone(req["speed"])
            self.assertTrue(req["normalize_text"])

            resp = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Normal speed.",
                    "voice": "alba",
                    "speed": 1.0,
                },
            )
            self.assertEqual(resp.status_code, 200)
            req = json.loads(recorded.read_text())
            self.assertEqual(req["voice"], "alba")
            self.assertEqual(req["speed"], 1.0)

            resp = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Bonjour.",
                    "voice": "marius",
                    "language": "fr",
                    "speed": 1.25,
                    "normalize_text": False,
                },
            )
            self.assertEqual(resp.status_code, 200)
            req = json.loads(recorded.read_text())
            self.assertEqual(req["voice"], "marius")
            self.assertEqual(req["language"], "fr")
            self.assertEqual(req["speed"], 1.25)
            self.assertFalse(req["normalize_text"])

            resp = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Alias.",
                    "voice": "alloy",
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIsNone(json.loads(recorded.read_text())["voice"])

            bad_voice = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Unknown.",
                    "voice": "javert",
                },
            )
            self.assertEqual(bad_voice.status_code, 400)
            self.assertEqual(bad_voice.json()["error"]["code"], "invalid_value")

            missing_voice = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Missing.",
                    "voice": "anna",
                },
            )
            self.assertEqual(missing_voice.status_code, 400)
            self.assertEqual(missing_voice.json()["error"]["code"], "invalid_value")
            self.assertEqual(
                missing_voice.json()["error"]["message"],
                "Voice 'anna' isn't installed. Add voice-anna.safetensors to the model directory.",
            )

            bad_lang = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Hallo.",
                    "voice": "alba",
                    "language": "de",
                },
            )
            self.assertEqual(bad_lang.status_code, 400)
            self.assertEqual(bad_lang.json()["error"]["code"], "invalid_value")

            for speed in (0.25, 4.0):
                resp = client.post(
                    "/v1/audio/speech",
                    json={
                        "model": "phonon-test",
                        "input": "Slowest and fastest.",
                        "voice": "alba",
                        "speed": speed,
                    },
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(json.loads(recorded.read_text())["speed"], speed)
            self.assertEqual(client.get("/health").status_code, 200)

    def test_openai_alias_matches_literal_default_voice(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorded = Path(tmp) / "req.json"
            client, _ = self._make_client(
                allow_openai_voice_aliases=True,
                extra_worker_args=(
                    "--voices=alba,default",
                    f"--record-request={recorded}",
                ),
            )
            resp = client.post(
                "/v1/audio/speech",
                json={"model": "phonon-test", "input": "Alias.", "voice": "alloy"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(json.loads(recorded.read_text())["voice"], "default")

    def test_no_choice_model_passes_null_voice_and_omits_default_speed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            recorded = Path(tmp) / "req.json"
            client, _ = self._make_client(
                extra_worker_args=(f"--record-request={recorded}",),
            )
            resp = client.post(
                "/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "Hello.",
                    "voice": "default",
                    "speed": 1.0,
                },
            )
            self.assertEqual(resp.status_code, 200)
            req = json.loads(recorded.read_text())
            self.assertIsNone(req["voice"])
            self.assertIsNone(req["language"])
            self.assertIsNone(req["speed"])


@unittest.skipIf(os.name != "posix", "POSIX control FIFO required")
class AudioStreamDisconnectTest(unittest.TestCase):
    def _run_loopback_server(self, app):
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
        self.assertTrue(_wait_until(lambda: server.started), "uvicorn failed to start")

        def shutdown() -> None:
            server.should_exit = True
            thread.join(timeout=5)
            listener.close()

        self.addCleanup(shutdown)
        return port

    def test_tcp_disconnect_triggers_posix_fifo_cancel_and_stays_healthy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "cancel.json"
            worker = spawn_audio_worker(
                _mock_worker_cmd(f"--marker={marker}"), cancel_grace_s=2.0
            )
            self.addCleanup(worker.close)
            app = build_app(worker, model_id="phonon-test")
            port = self._run_loopback_server(app)

            body = json.dumps(
                {
                    "model": "phonon-test",
                    "input": "WAIT_CANCEL",
                    "voice": "default",
                    "response_format": "pcm",
                }
            ).encode()
            raw_req = (
                f"POST /v1/audio/speech HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode() + body

            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            try:
                sock.sendall(raw_req)
                received = b""
                while (
                    b"\r\n\r\n" not in received
                    or len(received.split(b"\r\n\r\n", 1)[1]) < 4
                ):
                    chunk = sock.recv(4096)
                    self.assertTrue(chunk, "stream closed before first PCM chunk")
                    received += chunk
                sock.shutdown(socket.SHUT_RDWR)
            finally:
                sock.close()

            observed: dict[str, int] = {}

            def marker_ready() -> bool:
                if not marker.exists():
                    return False
                try:
                    data = json.loads(marker.read_text())
                except json.JSONDecodeError:
                    return False
                if data.get("cancel_id") is not None:
                    observed.update(data)
                    return True
                return False

            self.assertTrue(
                _wait_until(marker_ready), "worker did not receive cancel ID"
            )
            self.assertEqual(observed["cancel_id"], observed["request_id"])
            self.assertGreater(observed["request_id"], 0)

            health = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5)
            self.assertEqual(health.status_code, 200)

            follow_up = httpx.post(
                f"http://127.0.0.1:{port}/v1/audio/speech",
                json={
                    "model": "phonon-test",
                    "input": "After cancel.",
                    "voice": "default",
                    "response_format": "pcm",
                },
                timeout=5,
            )
            self.assertEqual(follow_up.status_code, 200)
            self.assertEqual(len(follow_up.content), 10)

    def test_unresponsive_worker_terminated_after_cancel_grace(self) -> None:
        worker = spawn_audio_worker(_mock_worker_cmd(), cancel_grace_s=0.2)
        self.addCleanup(worker.close)
        app = build_app(worker, model_id="phonon-test")
        port = self._run_loopback_server(app)

        body = json.dumps(
            {
                "model": "phonon-test",
                "input": "IGNORE_CANCEL",
                "voice": "default",
                "response_format": "pcm",
            }
        ).encode()
        raw_req = (
            f"POST /v1/audio/speech HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode() + body

        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        try:
            sock.sendall(raw_req)
            received = b""
            while (
                b"\r\n\r\n" not in received
                or len(received.split(b"\r\n\r\n", 1)[1]) < 4
            ):
                chunk = sock.recv(4096)
                self.assertTrue(chunk)
                received += chunk
            sock.shutdown(socket.SHUT_RDWR)
        finally:
            sock.close()

        self.assertTrue(
            _wait_until(lambda: not worker.healthy, timeout_s=5.0),
            "unresponsive worker was not terminated",
        )
        health = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5)
        self.assertEqual(health.status_code, 503)
