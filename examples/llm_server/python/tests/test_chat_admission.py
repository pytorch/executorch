# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Batching admission at the ASGI boundary, with an in-memory worker transport."""

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pydantic", minversion="2")
pytest.importorskip("jsonschema")
pytest.importorskip("regex")

from executorch.examples.llm_server.python.chat_admission import ChatAdmission
from executorch.examples.llm_server.python.chat_template import ChatTemplate
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.serving_chat import ServingChat
from executorch.examples.llm_server.python.session_runtime import SessionRuntime
from executorch.examples.llm_server.python.tests.test_concurrent_serving import (
    _call,
    _chat,
    _NativeWorker,
    _request,
)

from executorch.examples.llm_server.python.tests.test_openrouter_recovery import (
    CapacityWorker,
)
from fastapi import FastAPI

_CHAT = "/v1/chat/completions"


@asynccontextmanager
async def _server(
    *, active=1, queued=1, upload_timeout=60.0, install_admission=True, **worker_options
):
    worker = _NativeWorker(max_inflight_requests=active, **worker_options)
    runtime = SessionRuntime(worker, cancel_grace_seconds=0.01)
    app = build_app(_chat(runtime), "test-model")
    if install_admission:
        app.add_middleware(
            ChatAdmission,
            active=active,
            queued=queued,
            max_bytes=1024,
            upload_timeout=upload_timeout,
        )
    try:
        yield app, worker
    finally:
        await runtime.aclose_worker()


class _Exchange:
    def __init__(self, app, *, path=_CHAT, method="POST", hold_end=False, headers=()):
        self.inbox = asyncio.Queue()
        self.read = asyncio.Event()
        self.started = asyncio.Event()
        self.end = asyncio.Event()
        self.resume = asyncio.Event()
        self.body = bytearray()
        self.status = None
        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), *headers],
        }

        async def receive():
            message = await self.inbox.get()
            self.read.set()
            return message

        async def send(message):
            if message["type"] == "http.response.start":
                self.status = message["status"]
                self.headers = dict(message["headers"])
                self.started.set()
            else:
                self.body.extend(message["body"])
                if not message.get("more_body", False):
                    self.end.set()
                    if hold_end:
                        await self.resume.wait()

        self.task = asyncio.create_task(app(scope, receive, send))

    def chunk(self, body, more=False):
        self.inbox.put_nowait({"type": "http.request", "body": body, "more_body": more})

    def disconnect(self):
        self.inbox.put_nowait({"type": "http.disconnect"})

    @classmethod
    def chat(cls, app, session_id, *, stream=False, **kwargs):
        exchange = cls(app, **kwargs)
        exchange.chunk(
            _request(session_id, stream=stream)
            .model_dump_json(exclude_none=True)
            .encode()
        )
        return exchange

    async def assert_overloaded(self):
        await self.task
        assert self.status == 429 and self.headers[b"retry-after"] == b"1"
        assert json.loads(self.body)["error"]["code"] == "capacity_exhausted"


def test_shared_server_without_middleware_keeps_native_admission():
    async def scenario():
        async with _server(install_admission=False) as (app, worker):
            first = _Exchange.chat(app, "active")
            _, generation, _ = await _call(worker)
            second = _Exchange.chat(app, "excess")
            await second.task
            assert second.status == 429
            assert worker.calls.empty()
            worker.finish(generation)
            await first.task
            assert first.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_one_extra_wave_waits_fifo_for_streaming_and_normal_requests():
    async def scenario():
        async with _server(active=4, queued=4) as (app, worker):
            chats = []
            generations = []
            for i in range(8):
                chats.append(_Exchange.chat(app, str(i), stream=bool(i % 2)))
                await chats[-1].read.wait()
                if i < 4:
                    generations.append((await _call(worker))[1])
            excess = _Exchange(app, headers=[(b"content-length", b"1025")])
            await excess.assert_overloaded()
            assert not excess.read.is_set() and worker.calls.empty()
            health = _Exchange(app, path="/health", method="GET")
            await health.task
            assert health.status == 200
            for i in range(4, 8):
                worker.finish(generations[i - 4])
                _, generation, config = await _call(worker)
                assert config.session_id == str(i)
                generations.append(generation)
            for generation in generations[4:]:
                worker.finish(generation)
            await asyncio.gather(*(chat.task for chat in chats))
            assert all(chat.status == 200 for chat in chats)
            assert all(chat.body.endswith(b"data: [DONE]\n\n") for chat in chats[1::2])
            assert all(json.loads(chat.body)["choices"] for chat in chats[::2])

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_upload_and_ready_waiter_exits_and_partial_body_replay():
    async def scenario():
        async with _server() as (app, worker):
            first = _Exchange.chat(app, "active", stream=True, hold_end=True)
            generation = (await _call(worker))[1]
            # Each exit below must leave room for another waiter while still full.
            for exit_kind in (
                "disconnect",
                "cancel",
                "overflow",
                "ready-disconnect",
                "ready-cancel",
            ):
                waiter = _Exchange(app)
                waiter.chunk(b"x" * 800, more=not exit_kind.startswith("ready-"))
                await waiter.read.wait()
                if exit_kind.endswith("cancel"):
                    waiter.task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await waiter.task
                elif exit_kind.endswith("disconnect"):
                    waiter.disconnect()
                    await waiter.task
                    assert waiter.status is None
                else:
                    waiter.chunk(b"y" * 225)
                    await waiter.task
                    assert waiter.status == 413
            successor = _Exchange(app)
            payload = _request("successor").model_dump_json(exclude_none=True).encode()
            successor.chunk(payload[:10], more=True)
            await successor.read.wait()
            worker.finish(generation)
            await first.end.wait()
            await _Exchange(app).assert_overloaded()  # final stream send still blocked
            first.resume.set()
            await first.task
            successor.chunk(payload[10:])
            _, generation, config = await _call(worker)
            assert config.session_id == "successor"
            worker.finish(generation)
            await successor.task
            assert successor.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "cancel_task", [False, True], ids=["disconnect", "cancel-task"]
)
def test_active_cancel_cannot_release_unsettled_native_capacity(stream, cancel_task):
    async def scenario():
        async with _server(cooperative=False) as (app, worker):
            first = _Exchange.chat(app, "active", stream=stream)
            _, generation, _ = await _call(worker)
            if stream:
                await first.started.wait()
            waiting = _Exchange.chat(app, "waiting")
            await waiting.read.wait()
            if cancel_task:
                first.task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first.task
            else:
                first.disconnect()
                await first.task
            assert worker.cancelled == [generation]
            await waiting.assert_overloaded()
            assert worker.calls.empty()
            runtime = app.state.serving._runtime
            assert runtime._admitted == 1
            worker.finish(generation)
            await asyncio.gather(*runtime._settlements)
            recovered = _Exchange.chat(app, "recovered")
            _, retry_id, _ = await _call(worker)
            worker.finish(retry_id)
            await recovered.task
            assert recovered.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_incomplete_upload_does_not_reserve_execution_and_times_out():
    async def scenario():
        async with _server(upload_timeout=0.5) as (app, worker):
            slow = _Exchange(app)
            slow.chunk(b"{", more=True)
            await slow.read.wait()
            ready = _Exchange.chat(app, "ready", stream=True)
            _, generation, config = await _call(worker)
            assert config.session_id == "ready" and not slow.task.done()
            await _Exchange(app).assert_overloaded()
            await slow.task
            assert slow.status == 408
            assert json.loads(slow.body)["error"]["code"] == "request_timeout"
            # Expiry returns the outstanding slot, not the live generation's slot.
            next_chat = _Exchange.chat(app, "next")
            await next_chat.read.wait()
            worker.finish(generation)
            await ready.task
            assert ready.status == 200 and ready.body.endswith(b"data: [DONE]\n\n")
            _, generation, config = await _call(worker)
            assert config.session_id == "next"
            worker.finish(generation)
            await next_chat.task
            assert next_chat.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_execution_slot_covers_cleanup_after_final_body_is_sent():
    async def scenario():
        cleanup = asyncio.Event()

        async def app(scope, receive, send):
            frame = await receive()
            assert frame["more_body"] is False
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"done"})
            await cleanup.wait()

        gate = ChatAdmission(
            app, active=1, queued=1, max_bytes=1024, upload_timeout=60.0
        )
        first = _Exchange.chat(gate, "first")
        await first.end.wait()
        second = _Exchange.chat(gate, "second")
        await second.read.wait()
        await _Exchange(gate).assert_overloaded()
        assert not second.started.is_set()
        cleanup.set()
        await asyncio.gather(first.task, second.task)
        assert first.status == second.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_session_control_shares_native_capacity_with_chat():
    async def scenario():
        async with _server(queued=0) as (app, worker):
            worker.hold_lifecycle = True
            reset = _Exchange(app, path="/v1/sessions/other/reset")
            assert await _call(worker) == ("reset", "other")
            await _Exchange.chat(app, "chat").assert_overloaded()
            worker.release_lifecycle()
            await reset.task
            assert reset.status == 200
            active = _Exchange.chat(app, "chat")
            _, generation, _ = await _call(worker)
            excess = _Exchange(app)
            await excess.assert_overloaded()
            assert not excess.read.is_set()
            worker.finish(generation)
            await active.task
            assert active.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("active", 0),
        ("active", 1.5),
        ("active", True),
        ("queued", -1),
        ("queued", 0.5),
        ("queued", False),
        ("max_bytes", 0),
        ("max_bytes", 1.5),
        ("max_bytes", True),
        ("upload_timeout", 0),
        ("upload_timeout", True),
        ("upload_timeout", float("inf")),
        ("upload_timeout", float("nan")),
    ],
)
def test_invalid_admission_limits(field, value):
    limits = {"active": 1, "queued": 0, "max_bytes": 1024, "upload_timeout": 1.0}
    limits[field] = value
    with pytest.raises(ValueError, match=field):
        ChatAdmission(FastAPI(), **limits)


@pytest.mark.parametrize("root_path", ["/", "/llm"])
def test_admission_matches_chat_route_under_root_path(root_path):
    async def scenario():
        app = FastAPI()
        app.add_middleware(
            ChatAdmission, active=1, queued=0, max_bytes=1024, upload_timeout=5
        )

        @app.post(_CHAT)
        async def chat():
            return {"ok": True}

        if root_path == "/":
            app.root_path = root_path
            path = _CHAT
        else:
            parent = FastAPI()
            parent.mount(root_path, app)
            app = parent
            path = root_path + _CHAT

        first = _Exchange.chat(app, "first", path=path, hold_end=True)
        await first.end.wait()
        try:
            second = _Exchange.chat(app, "second", path=path)
            # Older Starlette versions also strip the leading slash from this route.
            if root_path == "/" and first.status == 404:
                await second.task
                assert second.status == 404
            else:
                assert first.status == 200
                await second.assert_overloaded()
        finally:
            first.resume.set()
            await first.task

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_chat_waiters_across_app_lifespans():
    @asynccontextmanager
    async def factory():
        runtime = SessionRuntime(_NativeWorker(max_inflight_requests=1))
        try:
            yield _chat(runtime)
        finally:
            await runtime.aclose_worker()

    app = build_app(None, "test-model", serving_factory=factory)
    app.add_middleware(
        ChatAdmission, active=1, queued=1, max_bytes=1024, upload_timeout=5
    )

    async def burst():
        async with app.router.lifespan_context(app):
            worker = app.state.serving._runtime._worker
            first = _Exchange.chat(app, "first")
            generation = (await _call(worker))[1]
            second = _Exchange.chat(app, "second")
            await second.read.wait()
            await _Exchange(app).assert_overloaded()
            worker.finish(generation)
            await first.task
            worker.finish((await _call(worker))[1])
            await second.task
            assert first.status == second.status == 200

    for _ in range(2):
        asyncio.run(asyncio.wait_for(burst(), 5))


def test_declared_and_received_body_sizes():
    async def scenario():
        async with _server() as (app, worker):
            oversized = _Exchange(app, headers=[(b"content-length", b"001025")])
            await oversized.task
            assert oversized.status == 413 and not oversized.read.is_set()

            understated = _Exchange(app, headers=[(b"content-length", b"1")])
            understated.chunk(b"x" * 1025)
            await understated.task
            assert understated.status == 413 and understated.read.is_set()

            exact = _Exchange(app, headers=[(b"content-length", b"1024")])
            exact.chunk(
                _request("exact")
                .model_dump_json(exclude_none=True)
                .encode()
                .ljust(1024)
            )
            worker.finish((await _call(worker))[1])
            await exact.task
            assert exact.status == 200

    asyncio.run(asyncio.wait_for(scenario(), 5))


def test_followup_replays_history_if_session_is_evicted_in_http_queue():
    async def scenario():
        worker = CapacityWorker(late=False)
        runtime = SessionRuntime(worker, max_concurrent_requests=1)
        template = ChatTemplate(allow_fallback=True)
        serving = ServingChat(runtime, template, "test-model", evict_idle_sessions=True)
        app = build_app(serving, "test-model")
        app.add_middleware(
            ChatAdmission, active=1, queued=2, max_bytes=4096, upload_timeout=5
        )
        try:
            first = _Exchange.chat(app, "a")
            await first.task
            assert first.status == 200
            busy = _Exchange.chat(app, "b", hold_end=True)
            await busy.end.wait()
            new = _Exchange.chat(app, "c", hold_end=True)
            await new.read.wait()

            req = _request("a", continuation=True)
            req.messages[1].content = json.loads(first.body)["choices"][0]["message"][
                "content"
            ]
            followup = _Exchange(app)
            followup.chunk(req.model_dump_json(exclude_none=True).encode())
            await followup.read.wait()
            busy.resume.set()
            await busy.task
            await new.end.wait()
            assert worker.closed_sessions == ["a"]

            with patch.object(worker, "generate", wraps=worker.generate) as generate:
                new.resume.set()
                await asyncio.gather(new.task, followup.task)
                assert generate.call_args.args[0] == template.render(req.messages)
            assert busy.status == new.status == followup.status == 200
            assert worker.sessions == {"a", "c"}
        finally:
            await runtime.aclose_worker()

    asyncio.run(asyncio.wait_for(scenario(), 5))
