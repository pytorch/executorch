# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Bound uploads and bursts before the batching chat endpoint dispatches them."""

import asyncio
from contextlib import AsyncExitStack
from io import BytesIO

import anyio
from executorch.examples.llm_server.python.errors import APIError, SessionCapacity
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


async def _buffer_upload(receive: Receive, max_bytes: int) -> Receive | None:
    buffer = BytesIO()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        chunk = message.get("body", b"")
        if buffer.tell() + len(chunk) > max_bytes:
            raise APIError(413, "Request body too large.", "invalid_request_error")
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
            return {"type": "http.request", "body": chunk}
        return await receive()

    return replay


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
        self.app = app
        self.slots = asyncio.Semaphore(active)
        self.limit = active + queued
        self.outstanding = 0
        self.max_bytes = max_bytes
        self.upload_timeout = upload_timeout

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].removeprefix(scope.get("root_path", ""))
            != "/v1/chat/completions"
        ):
            await self.app(scope, receive, send)
            return

        async def send_with_retry(message):
            # Session lifecycle operations and unsettled generations share native capacity.
            if message["type"] == "http.response.start" and message["status"] == 429:
                MutableHeaders(scope=message).setdefault("Retry-After", "1")
            await send(message)

        if self.outstanding >= self.limit:
            error = SessionCapacity("capacity_exhausted")
            await JSONResponse(error.body(), error.status)(
                scope, receive, send_with_retry
            )
            return
        self.outstanding += 1
        try:
            try:
                async with asyncio.timeout(self.upload_timeout):
                    replay = await _buffer_upload(receive, self.max_bytes)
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
                    if await self._acquire(lease, receive):
                        # ASGI returns after the last body frame *and* iterator cleanup.
                        await self.app(scope, replay, send_with_retry)
                return
            await response(scope, receive, send)
        finally:
            self.outstanding -= 1

    async def _acquire(self, lease, receive):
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
