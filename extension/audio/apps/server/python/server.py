# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect

from .errors import APIError, InvalidValue, SynthesisError
from .protocol import (
    AudioModelCard,
    build_wav,
    ModelList,
    SpeechRequest,
    validate_speech_request,
    ValidatedSpeechRequest,
)
from .worker_client import (
    AudioWorkerClient,
    finish_shielded,
    spawn_audio_worker,
    SynthesisStats,
    WorkerError,
)

logger: logging.Logger = logging.getLogger(__name__)


def _check_worker_preflight(worker: AudioWorkerClient) -> None:
    caps = worker.capabilities
    if caps.task != "tts":
        raise RuntimeError(
            f"Worker advertised task={caps.task!r}; this server supports 'tts' only."
        )
    if caps.input_kind != "text":
        raise RuntimeError(
            f"Worker requires input_kind={caps.input_kind!r}, which is unsupported "
            "without a text/phonemizer frontend."
        )


def _map_worker_error(error: WorkerError) -> APIError:
    if error.code == "invalid_argument":
        return InvalidValue(str(error))
    return SynthesisError(str(error), code=error.code)


async def _await_with_disconnect(
    request: Request,
    coro: Any,
) -> Any:
    async def wait_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    work = asyncio.create_task(coro)
    disconnect = asyncio.create_task(wait_disconnect())
    try:
        done, _ = await asyncio.wait(
            (work, disconnect), return_when=asyncio.FIRST_COMPLETED
        )
        if disconnect in done:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
            raise ClientDisconnect()
        return await work
    finally:
        disconnect.cancel()
        if not work.done():
            work.cancel()
        await asyncio.gather(work, disconnect, return_exceptions=True)


class _ClosingStreamingResponse(StreamingResponse):
    def __init__(self, content: AsyncIterator[bytes], **kwargs: Any) -> None:
        self._source = content
        super().__init__(content, **kwargs)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self._source, "aclose", None)
            if aclose is not None:
                await finish_shielded(aclose())


async def _synthesize_wav(
    worker: AudioWorkerClient,
    validated: ValidatedSpeechRequest,
) -> Response:
    chunks: list[bytes] = []
    stats: SynthesisStats | None = None
    stream = worker.synthesize_stream(validated)
    try:
        async for kind, value in stream:
            if kind == "chunk":
                chunks.append(value)
            elif kind == "done":
                stats = value
    except WorkerError as error:
        raise _map_worker_error(error) from error
    finally:
        await finish_shielded(stream.aclose())

    wav_bytes = build_wav(worker.capabilities.sample_rate, b"".join(chunks))
    status = stats.status if stats is not None else "complete"
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Sample-Rate": str(worker.capabilities.sample_rate),
            "X-ExecuTorch-TTS-Status": status,
        },
    )


def _warn_if_truncated(stats: SynthesisStats) -> None:
    if stats.status == "truncated":
        logger.warning("Streamed speech was truncated by a model limit")


async def _synthesize_pcm_stream(  # noqa: C901
    worker: AudioWorkerClient,
    validated: ValidatedSpeechRequest,
) -> StreamingResponse:
    stream = worker.synthesize_stream(validated)
    first_chunk: bytes | None = None
    finished = False
    try:
        first_kind, first_value = await anext(stream)
        if first_kind == "chunk":
            first_chunk = first_value
        elif first_kind == "done":
            finished = True
            _warn_if_truncated(first_value)
    except StopAsyncIteration:
        finished = True
    except WorkerError as error:
        await finish_shielded(stream.aclose())
        raise _map_worker_error(error) from error
    except BaseException:
        await finish_shielded(stream.aclose())
        raise

    if finished:
        await finish_shielded(stream.aclose())

    async def body() -> AsyncIterator[bytes]:
        try:
            if first_chunk is not None:
                yield first_chunk
            if finished:
                return
            async for kind, value in stream:
                if kind == "chunk":
                    yield value
                elif kind == "done":
                    _warn_if_truncated(value)
        except WorkerError as error:
            logger.error("Mid-stream worker error: %s", error)
            raise
        finally:
            await asyncio.shield(stream.aclose())

    return _ClosingStreamingResponse(
        body(),
        media_type="audio/pcm",
        headers={"X-Sample-Rate": str(worker.capabilities.sample_rate)},
    )


def _current_worker(app: FastAPI) -> AudioWorkerClient:
    worker = app.state.worker
    if worker is None:
        raise RuntimeError("Audio worker is unavailable outside app lifespan.")
    return worker


def build_app(  # noqa: C901
    worker: AudioWorkerClient | None,
    *,
    model_id: str,
    max_input_chars: int = 4096,
    allow_openai_voice_aliases: bool = False,
    worker_factory: (
        Callable[[], AbstractAsyncContextManager[AudioWorkerClient]] | None
    ) = None,
) -> FastAPI:
    if (worker is None) == (worker_factory is None):
        raise ValueError("Supply exactly one of worker or worker_factory.")

    if worker is not None:
        _check_worker_preflight(worker)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        assert worker_factory is not None
        async with worker_factory() as active_worker:
            _check_worker_preflight(active_worker)
            app.state.worker = active_worker
            try:
                yield
            finally:
                app.state.worker = None

    app = (
        FastAPI(title="ExecuTorch Audio Server")
        if worker_factory is None
        else FastAPI(title="ExecuTorch Audio Server", lifespan=lifespan)
    )
    app.state.worker = worker

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        _request: Request, error: RequestValidationError
    ) -> JSONResponse:
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        api_error = APIError(
            status=422,
            message=f"{location}: {first['msg']}",
            err_type="invalid_request_error",
            code="invalid_value",
        )
        return JSONResponse(api_error.body(), status_code=422)

    @app.exception_handler(APIError)
    async def api_error_handler(_request: Request, error: APIError) -> JSONResponse:
        return JSONResponse(error.body(), status_code=error.status)

    @app.get("/health")
    async def health() -> Response:
        active = _current_worker(app)
        if not active.healthy:
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse({"status": "ok"})

    @app.get("/v1/models")
    async def list_models() -> ModelList:
        caps = _current_worker(app).capabilities
        return ModelList(
            data=[
                AudioModelCard(
                    id=model_id,
                    task=caps.task,
                    sample_rate=caps.sample_rate,
                    voices=list(caps.voices),
                    languages=list(caps.languages),
                    supports_temperature=caps.supports_temperature,
                    supports_speed=caps.supports_speed,
                    normalizes_text=caps.normalizes_text,
                )
            ]
        )

    @app.post("/v1/audio/speech")
    async def audio_speech(req: SpeechRequest, request: Request) -> Response:
        active = _current_worker(app)
        validated = validate_speech_request(
            req,
            served_model_id=model_id,
            capabilities=active.capabilities,
            max_input_chars=max_input_chars,
            allow_openai_voice_aliases=allow_openai_voice_aliases,
        )
        try:
            if validated.response_format == "wav":
                return await _await_with_disconnect(
                    request, _synthesize_wav(active, validated)
                )
            return await _await_with_disconnect(
                request, _synthesize_pcm_stream(active, validated)
            )
        except ClientDisconnect:
            return Response(status_code=499)

    return app


def _spawn_from_args(args: argparse.Namespace) -> AudioWorkerClient:
    env = dict(os.environ)
    cmd = [
        args.worker_bin,
        "--model_dir",
        args.model_dir,
        "--threads",
        str(args.threads),
    ]
    logger.info("Starting audio worker: %s", args.worker_bin)
    return spawn_audio_worker(cmd, env=env, cancel_grace_s=args.cancel_grace_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ExecuTorch OpenAI-compatible TTS server"
    )
    parser.add_argument("--worker-bin", required=True, help="Path to audio_worker")
    parser.add_argument("--model-dir", required=True, help="Path to model directory")
    parser.add_argument("--model-id", default="executorch", help="Served model ID")
    parser.add_argument("--threads", type=int, default=4, help="Worker CPU threads")
    parser.add_argument(
        "--allow-openai-voice-aliases",
        action="store_true",
        help="Map standard OpenAI voice names to 'default'",
    )
    parser.add_argument("--max-input-chars", type=int, default=4096)
    parser.add_argument("--cancel-grace-s", type=float, default=5.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    @asynccontextmanager
    async def worker_factory() -> AsyncIterator[AudioWorkerClient]:
        worker = _spawn_from_args(args)
        try:
            yield worker
        finally:
            worker.close()

    app = build_app(
        None,
        model_id=args.model_id,
        max_input_chars=args.max_input_chars,
        allow_openai_voice_aliases=args.allow_openai_voice_aliases,
        worker_factory=worker_factory,
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
