# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bound uploads and bursts before the batching chat endpoint dispatches them."""

import asyncio
import math
from contextlib import AsyncExitStack
from io import BytesIO

import anyio
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.routing import get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send

from .errors import APIError, SessionCapacity


def _check_body_size(size: int, max_bytes: int) -> None:
    if size > max_bytes:
        raise APIError(413, "Request body too large.", "invalid_request_error")


async def _buffer_upload(
    scope: Scope, receive: Receive, max_bytes: int
) -> Receive | None:
    length = Headers(scope=scope).get("content-length", "").strip()
    if length.isascii() and length.isdecimal():
        # One more significant digit than the limit is enough to reject any size.
        digits = length.lstrip("0")[: len(str(max_bytes)) + 1]
        _check_body_size(int(digits or "0"), max_bytes)

    buffer = BytesIO()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        chunk = message.get("body", b"")
        _check_body_size(buffer.tell() + len(chunk), max_bytes)
        if not message.get("more_body", False):
            if buffer.tell():
                buffer.write(chunk)
                body = buffer.getvalue()
            else:
                body = chunk
            break
        buffer.write(chunk)
        del message, chunk  # Don't retain a second copy across a slow upload.

    async def replay():
        nonlocal body
        if body is not None:
            chunk, body = body, None
            return {"type": "http.request", "body": chunk, "more_body": False}
        return await receive()

    return replay


class _AdmissionQueue:
    def __init__(self, active: int):
        self.slots = asyncio.Semaphore(active)
        self.outstanding = 0

    async def acquire(self, lease: AsyncExitStack, receive: Receive) -> bool:
        if not self.slots.locked():
            await lease.enter_async_context(self.slots)
            return True

        disconnected = False

        async def watch():
            nonlocal disconnected
            while (await receive())["type"] != "http.disconnect":
                pass
            disconnected = True
            group.cancel_scope.cancel()

        async with anyio.create_task_group() as group:
            group.start_soon(watch)
            await lease.enter_async_context(self.slots)
            group.cancel_scope.cancel()
        return not disconnected


class ChatAdmission:
    """Count all outstanding requests, but reserve execution only for ready bodies."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        active: int,
        queued: int,
        max_bytes: int,
        upload_timeout: float,
    ):
        if type(active) is not int or active < 1:
            raise ValueError("active must be a positive integer")
        if type(queued) is not int or queued < 0:
            raise ValueError("queued must be a nonnegative integer")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if (
            isinstance(upload_timeout, bool)
            or not math.isfinite(upload_timeout)
            or upload_timeout <= 0
        ):
            raise ValueError("upload_timeout must be finite and positive")
        self.app = app
        self.active = active
        self.limit = active + queued
        self._queues: dict[asyncio.AbstractEventLoop, _AdmissionQueue] = {}
        self.max_bytes = max_bytes
        self.upload_timeout = upload_timeout

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or get_route_path(scope) != "/v1/chat/completions"
        ):
            await self.app(scope, receive, send)
            return

        async def send_with_retry(message):
            # Session lifecycle operations and unsettled generations share native capacity.
            if message["type"] == "http.response.start" and message["status"] == 429:
                MutableHeaders(scope=message).setdefault("Retry-After", "1")
            await send(message)

        # An app can serve multiple lifespans. Each loop owns its waiters.
        loop = asyncio.get_running_loop()
        queue = self._queues.get(loop)
        if queue is None:
            queue = self._queues[loop] = _AdmissionQueue(self.active)
        if queue.outstanding >= self.limit:
            error = SessionCapacity("capacity_exhausted")
            await JSONResponse(error.body(), error.status)(
                scope, receive, send_with_retry
            )
            return
        queue.outstanding += 1
        try:
            try:
                async with asyncio.timeout(self.upload_timeout):
                    replay = await _buffer_upload(scope, receive, self.max_bytes)
            except TimeoutError:
                error = APIError(
                    408,
                    "Request body timed out.",
                    "invalid_request_error",
                    "request_timeout",
                )
                response = JSONResponse(error.body(), error.status)
            except APIError as error:
                response = JSONResponse(error.body(), error.status)
            else:
                if replay is None:
                    return
                async with AsyncExitStack() as lease:
                    if await queue.acquire(lease, receive):
                        # ASGI returns after the last body frame *and* iterator cleanup.
                        await self.app(scope, replay, send_with_retry)
                return
            await response(scope, receive, send)
        finally:
            queue.outstanding -= 1
            if queue.outstanding == 0:
                del self._queues[loop]
