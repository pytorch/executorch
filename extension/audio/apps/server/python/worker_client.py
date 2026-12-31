# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import subprocess
import threading
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import anyio

from .protocol import ValidatedSpeechRequest, WorkerCapabilities

logger: logging.Logger = logging.getLogger(__name__)

_CONTROL_FD_ENV = "EXECUTORCH_AUDIO_WORKER_CONTROL_FD"
_PROCESS_WAIT_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class SynthesisStats:
    status: str
    cancelled: bool
    samples: int
    chunks: int
    audio_ms: float
    ttfa_ms: float | None
    total_ms: float
    rtf: float | None

    @classmethod
    def from_message(cls, msg: dict[str, Any]) -> SynthesisStats:
        return cls(
            status=str(msg.get("status", "complete")),
            cancelled=bool(msg.get("cancelled", False)),
            samples=int(msg.get("samples", 0)),
            chunks=int(msg.get("chunks", 0)),
            audio_ms=float(msg.get("audio_ms", 0.0)),
            ttfa_ms=None if msg.get("ttfa_ms") is None else float(msg["ttfa_ms"]),
            total_ms=float(msg.get("total_ms", 0.0)),
            rtf=None if msg.get("rtf") is None else float(msg["rtf"]),
        )


class WorkerError(RuntimeError):
    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def _close_fd(fd: int | None) -> None:
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def _decode_json_line(line: str) -> dict[str, Any]:
    try:
        msg = json.loads(line)
    except json.JSONDecodeError as error:
        raise WorkerError(f"invalid worker JSON: {line.rstrip()!r}") from error
    if not isinstance(msg, dict):
        raise WorkerError(f"expected JSON object from worker, got {msg!r}")
    return msg


def _parse_string_list(msg: dict[str, Any], key: str) -> tuple[str, ...]:
    raw = msg.get(key, [])
    if not isinstance(raw, list) or not all(isinstance(v, str) and v for v in raw):
        raise WorkerError(f"invalid worker {key} list: {raw!r}")
    return tuple(raw)


def _parse_string_map(msg: dict[str, Any], key: str) -> Mapping[str, str]:
    raw = msg.get(key, {})
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) and v for k, v in raw.items()
    ):
        raise WorkerError(f"invalid worker {key} map: {raw!r}")
    return MappingProxyType(dict(raw))


def _parse_capabilities(msg: dict[str, Any]) -> WorkerCapabilities:
    if not msg.get("ready"):
        raise WorkerError(f"worker did not report ready: {msg}")
    voices = _parse_string_list(msg, "voices")
    missing_voices = _parse_string_map(msg, "missing_voices")
    languages = _parse_string_list(msg, "languages")
    sample_rate = msg.get("sample_rate")
    if (
        not isinstance(sample_rate, int)
        or isinstance(sample_rate, bool)
        or sample_rate <= 0
    ):
        raise WorkerError(f"invalid worker sample_rate: {sample_rate!r}")
    return WorkerCapabilities(
        task=str(msg.get("task", "tts")),
        model=str(msg.get("model", "")),
        sample_rate=sample_rate,
        voices=voices,
        missing_voices=missing_voices,
        languages=languages,
        input_kind=str(msg.get("input_kind", "text")),
        supports_temperature=bool(msg.get("supports_temperature", False)),
        supports_speed=bool(msg.get("supports_speed", False)),
        normalizes_text=bool(msg.get("normalizes_text", False)),
        supports_cancel=bool(msg.get("supports_cancel", False)),
        max_sessions=int(msg.get("max_sessions", 1)),
    )


def _shutdown_process(proc: subprocess.Popen[str]) -> None:  # noqa: C901
    streams = (getattr(proc, "stdin", None), getattr(proc, "stdout", None))
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=_PROCESS_WAIT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=_PROCESS_WAIT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            pass
    for stream in streams:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


async def finish_shielded(coro: Any) -> None:
    task = asyncio.create_task(coro)
    cancelled = False
    # A cancelled anyio scope cancels every await, so an unshielded loop would spin.
    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
    if cancelled or task.cancelled():
        raise asyncio.CancelledError()
    task.result()


class AudioWorkerClient:
    def __init__(
        self,
        proc: subprocess.Popen[str],
        capabilities: WorkerCapabilities,
        control_fd: int | None = None,
        cancel_grace_s: float = 5.0,
    ) -> None:
        self._proc = proc
        self.capabilities = capabilities
        self._control_fd = control_fd
        self._cancel_grace_s = cancel_grace_s
        self._state_lock = threading.Lock()
        self._request_lock: asyncio.Lock | None = None
        self._request_lock_loop: asyncio.AbstractEventLoop | None = None
        self._next_request_id = 1
        self._terminal_error: WorkerError | None = None
        self._closed = False

    @property
    def healthy(self) -> bool:
        with self._state_lock:
            if self._closed or self._terminal_error is not None:
                return False
        return self._proc.poll() is None

    def _get_request_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._request_lock is None or self._request_lock_loop is not loop:
            self._request_lock = asyncio.Lock()
            self._request_lock_loop = loop
        return self._request_lock

    def _allocate_request_id(self) -> int:
        with self._state_lock:
            if self._closed:
                raise WorkerError("worker client is closed")
            if self._terminal_error is not None:
                raise WorkerError(
                    str(self._terminal_error), code=self._terminal_error.code
                )
            request_id = self._next_request_id
            self._next_request_id += 1
            return request_id

    def _record_fatal(self, error: WorkerError) -> WorkerError:
        with self._state_lock:
            if self._terminal_error is None:
                self._terminal_error = error
            fatal = self._terminal_error
            fd = self._control_fd
            self._control_fd = None
        _close_fd(fd)
        _shutdown_process(self._proc)
        return fatal

    def cancel_request(self, request_id: int) -> bool:
        if request_id <= 0:
            return False
        frame = request_id.to_bytes(8, byteorder="little", signed=False)
        with self._state_lock:
            if self._control_fd is None:
                return False
            try:
                return os.write(self._control_fd, frame) == len(frame)
            except OSError:
                return False

    def _run_synthesis_thread(  # noqa: C901
        self,
        request_id: int,
        payload: dict[str, Any],
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[tuple[str, Any]],
        done_event: threading.Event,
        lock: asyncio.Lock,
    ) -> None:
        def push(kind: str, value: Any) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, (kind, value))

        try:
            stdin = self._proc.stdin
            stdout = self._proc.stdout
            if stdin is None or stdout is None:
                raise self._record_fatal(WorkerError("worker stdio pipes are closed"))
            try:
                stdin.write(json.dumps(payload) + "\n")
                stdin.flush()
            except (OSError, ValueError) as error:
                raise self._record_fatal(
                    WorkerError("failed to write request to worker")
                ) from error

            while True:
                try:
                    line = stdout.readline()
                except (OSError, ValueError) as error:
                    raise self._record_fatal(
                        WorkerError("worker stdout closed mid-request")
                    ) from error
                if not line:
                    raise self._record_fatal(WorkerError("worker exited mid-request"))
                try:
                    msg = _decode_json_line(line)
                except WorkerError as error:
                    raise self._record_fatal(error) from error

                if "pcm_s16le_b64" in msg:
                    try:
                        pcm = base64.b64decode(msg["pcm_s16le_b64"], validate=True)
                    except (ValueError, TypeError) as error:
                        raise self._record_fatal(
                            WorkerError("invalid base64 audio chunk from worker")
                        ) from error
                    push("chunk", pcm)
                elif msg.get("done") is True:
                    push("done", SynthesisStats.from_message(msg))
                    return
                elif "error" in msg:
                    push(
                        "error",
                        WorkerError(str(msg["error"]), code=msg.get("code")),
                    )
                    return
                else:
                    raise self._record_fatal(
                        WorkerError(f"unexpected worker frame: {msg!r}")
                    )
        except WorkerError as error:
            push("error", error)
        except (TypeError, ValueError) as error:
            fatal = WorkerError(f"invalid worker frame: {error}")
            push("error", self._record_fatal(fatal))
        finally:
            done_event.set()
            # Not when the client finishes reading, which can take much longer.
            if not loop.is_closed():
                loop.call_soon_threadsafe(lock.release)

    async def _stop_request(self, request_id: int, done_event: threading.Event) -> None:
        if not self.cancel_request(request_id):
            return
        if await asyncio.to_thread(done_event.wait, self._cancel_grace_s):
            return
        logger.warning(
            "Worker did not settle within %.2fs after cancel; terminating.",
            self._cancel_grace_s,
        )
        await asyncio.to_thread(
            self._record_fatal,
            WorkerError("worker did not honor cancellation within grace period"),
        )

    async def synthesize_stream(
        self, req: ValidatedSpeechRequest
    ) -> AsyncIterator[tuple[str, Any]]:
        lock = self._get_request_lock()
        await lock.acquire()
        done_event = threading.Event()
        started = False
        completed = False
        try:
            request_id = self._allocate_request_id()
            payload: dict[str, Any] = {
                "op": "synthesize",
                "request_id": request_id,
                "voice": req.voice,
                "language": req.language,
                "speed": req.speed,
                "normalize_text": req.normalize_text,
                "temperature": req.temperature,
                "seed": req.seed,
                "text": req.text,
            }
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            threading.Thread(
                target=self._run_synthesis_thread,
                args=(request_id, payload, loop, queue, done_event, lock),
                daemon=True,
            ).start()
            started = True

            while True:
                kind, value = await queue.get()
                if kind == "chunk":
                    yield ("chunk", value)
                elif kind == "done":
                    completed = True
                    yield ("done", value)
                    return
                elif kind == "error":
                    completed = True
                    raise value
        finally:
            if not started:
                lock.release()
            elif not completed and not done_event.is_set():
                await finish_shielded(self._stop_request(request_id, done_event))

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            fd = self._control_fd
            self._control_fd = None
        _close_fd(fd)
        _shutdown_process(self._proc)


def spawn_audio_worker(
    cmd: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    cancel_grace_s: float = 5.0,
    popen: Callable[..., subprocess.Popen[str]] = subprocess.Popen,
) -> AudioWorkerClient:
    control_read_fd: int | None = None
    control_write_fd: int | None = None
    proc: subprocess.Popen[str] | None = None
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "text": True,
        "bufsize": 1,
        "env": env,
        "cwd": cwd,
    }

    try:
        if os.name == "posix":
            control_read_fd, control_write_fd = os.pipe()
            os.set_blocking(control_write_fd, False)
            child_env = dict(os.environ if env is None else env)
            child_env[_CONTROL_FD_ENV] = str(control_read_fd)
            popen_kwargs["env"] = child_env
            popen_kwargs["pass_fds"] = (control_read_fd,)
        proc = popen(list(cmd), **popen_kwargs)
    except Exception:
        _close_fd(control_write_fd)
        if proc is not None:
            _shutdown_process(proc)
        raise
    finally:
        _close_fd(control_read_fd)

    try:
        if proc.stdout is None:
            raise WorkerError("worker failed to start (no stdout pipe)")
        line = proc.stdout.readline()
        if not line:
            raise WorkerError("worker failed to start (no output; check stderr)")
        caps = _parse_capabilities(_decode_json_line(line))
        if not caps.supports_cancel:
            _close_fd(control_write_fd)
            control_write_fd = None
        client = AudioWorkerClient(
            proc,
            caps,
            control_fd=control_write_fd,
            cancel_grace_s=cancel_grace_s,
        )
        control_write_fd = None
        return client
    except Exception:
        _close_fd(control_write_fd)
        _shutdown_process(proc)
        raise
