# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in subprocess checks against the real C++ transport and serving runtime."""

import asyncio
import json
import os
from types import SimpleNamespace

import httpx
import pytest
from executorch.examples.llm_server.python import multiplexed_worker_client
from executorch.examples.llm_server.python.chat_template import ChatTemplate
from executorch.examples.llm_server.python.multiplexed_worker_client import (
    spawn_multiplexed_worker,
)
from executorch.examples.llm_server.python.protocol import (
    ChatCompletionRequest,
    ChatMessage,
)
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.serving_chat import ServingChat
from executorch.examples.llm_server.python.session_runtime import (
    GenerationOptions,
    PromptInput,
    SessionRuntime,
)
from executorch.examples.llm_server.python.worker_client import WorkerError


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def native_worker(tmp_path, monkeypatch):
    binary = os.environ.get("EXECUTORCH_BATCHING_TEST_WORKER")
    if not binary:
        pytest.skip("Set EXECUTORCH_BATCHING_TEST_WORKER to the native test worker")
    clients = []
    processes = []
    create_subprocess_exec = asyncio.create_subprocess_exec

    async def create(
        *,
        gate=False,
        gate_after_first=False,
        stop_immediately=False,
        prefix_cache=False,
        mailbox_capacity=64,
        max_buffered_chars=1024 * 1024,
    ):
        trace = tmp_path / f"batches-{len(processes)}.txt"
        log_path = tmp_path / f"worker-{len(processes)}.log"
        command = [binary, "--trace", str(trace)]
        if gate:
            command.append("--gate-two")
        if gate_after_first:
            command.extend(["--gate-after-first", str(trace.with_suffix(".release"))])
        if stop_immediately:
            command.append("--stop-immediately")
        if prefix_cache:
            command.append("--prefix-cache")

        async def spawn(*args, **kwargs):
            # asyncio is shared: leave unrelated subprocess launches untouched.
            if args != tuple(command):
                return await create_subprocess_exec(*args, **kwargs)
            kwargs["stderr"] = log
            process = await create_subprocess_exec(*args, **kwargs)
            processes.append(process)
            return process

        with log_path.open("wb") as log, monkeypatch.context() as patch:
            patch.setattr(
                multiplexed_worker_client.asyncio, "create_subprocess_exec", spawn
            )
            client = await asyncio.wait_for(
                spawn_multiplexed_worker(
                    command,
                    mailbox_capacity=mailbox_capacity,
                    max_buffered_chars=max_buffered_chars,
                ),
                10,
            )
        clients.append(client)
        assert client.supports_multiplexing
        return client, trace

    try:
        yield create
    finally:
        try:
            results = await asyncio.gather(
                *(asyncio.wait_for(client.close(), 15) for client in clients),
                return_exceptions=True,
            )
        finally:
            for process in processes:
                if process.returncode is None:
                    process.kill()
                await asyncio.wait_for(process.wait(), 5)
                assert process.returncode is not None
        for client in clients:
            assert client._reader.done() and client._writer.done()
            assert client._cleanup_task is not None and client._cleanup_task.done()
        for result in results:
            if isinstance(result, BaseException):
                raise result


@pytest.fixture
async def native_http(native_worker):
    worker, _ = await native_worker()
    runtime = SessionRuntime(worker)
    serving = ServingChat(
        runtime,
        ChatTemplate(hf_tokenizer_path=None, allow_fallback=True),
        "test-model",
    )
    transport = httpx.ASGITransport(app=build_app(serving, "test-model"))
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",  # @lint-ignore: in-process ASGI test URL
        ) as client:
            yield worker, runtime, serving, client
    finally:
        await asyncio.wait_for(runtime.aclose_worker(), 15)


def generate(
    client,
    prompt,
    *,
    key=None,
    count=4,
    request_id=None,
    segments=None,
    stop=None,
):
    config = SimpleNamespace(
        session_id=key,
        max_new_tokens=count,
        temperature=0,
        top_p=1,
        top_k=0,
        seed=123,
        stop=stop or [],
    )
    if segments is not None:
        config.prompt_segments = segments
    return client.generate(prompt, config, request_id=request_id)


async def collect(generation):
    async def consume():
        pieces = [piece async for piece in generation]
        stats = await generation.wait()
        assert await generation.wait() is stats
        return "".join(pieces), stats

    try:
        return await asyncio.wait_for(consume(), 10)
    finally:
        await generation.aclose()


@pytest.mark.anyio
async def test_two_python_requests_reach_one_executor_batch(native_worker):
    client, trace = await native_worker(gate=True)
    first = generate(client, "first", key="a")
    second = generate(client, "second", key="b")
    results = await asyncio.wait_for(
        asyncio.gather(collect(first), collect(second), return_exceptions=True), 10
    )
    for result in results:
        assert not isinstance(result, BaseException)
        text, stats = result
        assert len(text) == stats.num_generated_tokens == 4
        assert not stats.cancelled
    assert any(int(line) >= 2 for line in trace.read_text().splitlines())


@pytest.mark.anyio
async def test_async_runtime_does_not_serialize_native_generations(native_worker):
    client, trace = await native_worker(gate=True)
    runtime = SessionRuntime(client, max_concurrent_requests=4)

    async def generate(key):
        async with runtime.generate_stream(
            key,
            PromptInput(text=f"prompt for {key}"),
            GenerationOptions(max_new_tokens=4, seed=123),
        ) as generation:
            pieces = [piece async for piece in generation]
            stats = await generation.result()
        assert len("".join(pieces)) == stats.completion_tokens == 4

    try:
        results = await asyncio.wait_for(
            asyncio.gather(generate("a"), generate("b"), return_exceptions=True), 10
        )
        assert results == [None, None]
        assert any(int(line) >= 2 for line in trace.read_text().splitlines())
    finally:
        await asyncio.wait_for(runtime.aclose_worker(), 15)


@pytest.mark.anyio
async def test_openai_streaming_and_nonstreaming_share_native_runner(native_worker):
    worker, trace = await native_worker(gate=True)
    runtime = SessionRuntime(worker, max_concurrent_requests=4)
    serving = ServingChat(
        runtime,
        ChatTemplate(hf_tokenizer_path=None, allow_fallback=True),
        "test-model",
    )
    transport = httpx.ASGITransport(app=build_app(serving, "test-model"))
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",  # @lint-ignore: in-process ASGI test URL
        ) as client:
            ordinary = {
                "model": "test-model",
                "session_id": "http-a",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 4,
            }
            streaming = {
                **ordinary,
                "session_id": "http-b",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            normal, stream = await asyncio.wait_for(
                asyncio.gather(
                    client.post("/v1/chat/completions", json=ordinary),
                    client.post("/v1/chat/completions", json=streaming),
                    return_exceptions=True,
                ),
                10,
            )
        assert normal.status_code == stream.status_code == 200
        response = normal.json()
        assert len(response["choices"][0]["message"]["content"]) == 4
        assert response["usage"]["completion_tokens"] == 4
        records = [
            line[6:] for line in stream.text.splitlines() if line.startswith("data: ")
        ]
        assert records[-1] == "[DONE]"
        chunks = [json.loads(record) for record in records[:-1]]
        text = "".join(
            choice.get("delta", {}).get("content", "")
            for chunk in chunks
            for choice in chunk.get("choices", [])
        )
        assert len(text) == 4
        usage = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
        assert usage[-1]["completion_tokens"] == 4
        assert any(int(line) >= 2 for line in trace.read_text().splitlines())
    finally:
        await asyncio.wait_for(runtime.aclose_worker(), 15)


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
async def test_http_anonymous_capacity_error_and_recovery(native_http, stream):
    worker, runtime, _, client = native_http
    assert worker.max_named_sessions > 0
    for index in range(worker.max_named_sessions):
        await asyncio.wait_for(runtime.open(f"resident-{index}"), 5)
    body = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
        "stream": stream,
        "stream_options": {"include_usage": True},
    }
    response = await asyncio.wait_for(client.post("/v1/chat/completions", json=body), 5)
    assert response.status_code == 429
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["code"] == "capacity_exhausted"

    await asyncio.wait_for(runtime.close("resident-0"), 5)
    # Only one shared slot is available; each anonymous request must release it.
    for _ in range(2):
        response = await asyncio.wait_for(
            client.post("/v1/chat/completions", json=body), 5
        )
        assert response.status_code == 200
        if stream:
            assert response.headers["content-type"].startswith("text/event-stream")
            records = [
                line[6:]
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            assert records[-1] == "[DONE]"
            chunks = [json.loads(record) for record in records[:-1]]
            assert all("error" not in chunk for chunk in chunks)
            assert chunks[-1]["usage"]["completion_tokens"] == 4
        else:
            assert len(response.json()["choices"][0]["message"]["content"]) == 4
            assert response.json()["usage"]["completion_tokens"] == 4
    assert runtime.healthy


@pytest.mark.anyio
async def test_http_missing_native_reset_clears_transcript_and_is_idempotent(
    native_http,
):
    _, runtime, serving, client = native_http
    body = {
        "model": "test-model",
        "session_id": "named",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
    }
    response = await asyncio.wait_for(client.post("/v1/chat/completions", json=body), 5)
    assert response.status_code == 200
    assert serving._transcript._turns["named"]
    # Bypass the HTTP adapter to leave its transcript stale after native close.
    await asyncio.wait_for(runtime.close("named"), 5)
    with pytest.raises(WorkerError) as missing:
        await asyncio.wait_for(runtime.reset("named"), 5)
    assert missing.value.code == "session_not_found"
    assert serving._transcript._turns["named"]
    for _ in range(2):
        response = await asyncio.wait_for(client.post("/v1/sessions/named/reset"), 5)
        assert response.status_code == 200
        assert response.json() == {"reset": True, "session_id": "named"}
        assert "named" not in serving._transcript._turns
    response = await asyncio.wait_for(client.post("/v1/chat/completions", json=body), 5)
    assert response.status_code == 200
    assert response.json()["usage"]["completion_tokens"] == 4
    assert serving._transcript._turns["named"]
    assert runtime.healthy


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
async def test_the_worker_context_check_matches_the_python_one(
    native_worker, stream, dialect
):
    worker, _ = await native_worker()
    assert worker.checked_context_length == 4096
    worker_checks = SessionRuntime(worker)
    # Fake output depends on the seed and the number of sessions opened before,
    # so equal text needs a second worker that sees the same requests.
    old_worker, _ = await native_worker()
    old_worker.checked_context_length = 0
    python_checks = SessionRuntime(old_worker)
    template = ChatTemplate(allow_fallback=True)
    counted = []

    def count_tokens(text):  # as the test worker's byte tokenizer does
        counted.append(len(text.encode("utf-8")))
        return counted[-1]

    template.count_tokens = count_tokens
    overhead = len(template.render([ChatMessage(role="user", content="")]))

    async def post(runtime, prompt_tokens, fields):
        serving = ServingChat(
            runtime,
            template,
            "test-model",
            max_context=4096,
            default_max_tokens=20,
            api_dialect=dialect,
        )
        content = "x" * (prompt_tokens - overhead)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=build_app(serving, "test-model")),
            base_url="http://testserver",  # @lint-ignore: in-process ASGI test URL
        ) as client:
            return await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": content}],
                    "stream": stream,
                    "stream_options": {"include_usage": True},
                    "seed": 1,
                    **fields,
                },
            )

    def answer(response):
        """The text, finish reason and usage of a successful response."""
        if not stream:
            body = response.json()
            (choice,) = body["choices"]
            return choice["message"]["content"], choice["finish_reason"], body["usage"]
        records = [
            line[6:] for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert records.pop() == "[DONE]"
        chunks = [json.loads(record) for record in records]
        assert all("error" not in chunk for chunk in chunks)
        choices = [choice for chunk in chunks for choice in chunk["choices"]]
        (finish,) = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        (usage,) = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
        text = "".join(choice["delta"].get("content", "") for choice in choices)
        return text, finish, usage

    for prompt_tokens, fields, status, completion_tokens in (
        (4000, {}, 200, 20),
        (4095, {}, 200, 1),
        (4000, {"max_tokens": 96}, 200, 96),
        (4000, {"max_tokens": 97}, 400, None),
        (4096, {}, 400, None),
        (4096, {"max_tokens": 5}, 400, None),
        (5000, {}, 400, None),
    ):
        expected = await post(python_checks, prompt_tokens, fields)
        assert counted == [prompt_tokens]
        response = await post(worker_checks, prompt_tokens, fields)
        assert counted == [prompt_tokens]
        counted.clear()
        assert response.status_code == expected.status_code == status
        if status == 400:
            assert response.json() == expected.json()
            continue
        text, finish, usage = answer(response)
        assert (text, finish, usage) == answer(expected)
        assert finish == "length"
        assert len(text) == usage["completion_tokens"] == completion_tokens
        assert usage["prompt_tokens"] == prompt_tokens


@pytest.mark.anyio
async def test_runtime_prefix_cache_replacement_and_explicit_reset(native_worker):
    worker, _ = await native_worker(prefix_cache=True)
    runtime = SessionRuntime(worker)

    async def generate(key, prompt="hello"):
        async with runtime.generate_stream(
            key,
            PromptInput(text=prompt),
            GenerationOptions(max_new_tokens=1, temperature=0.0, seed=123),
        ) as generation:
            pieces = [piece async for piece in generation]
            stats = await generation.result()
        assert len("".join(pieces)) == stats.completion_tokens == 1
        return stats

    try:
        cold = await asyncio.wait_for(generate("first"), 10)
        warm = await asyncio.wait_for(generate("second"), 10)
        assert cold.reused_prompt_tokens == 0
        assert warm.reused_prompt_tokens == 4
        assert warm.prefilled_prompt_tokens == 1
        replacement = await asyncio.wait_for(generate("first"), 10)
        assert replacement.session_reset_reason == "prefix_clone"
        assert replacement.reused_prompt_tokens == 4
        assert replacement.prefilled_prompt_tokens == 1
        await asyncio.wait_for(worker.reset_session("first"), 5)
        reset = await asyncio.wait_for(generate("first"), 10)
        assert reset.reused_prompt_tokens == 4
        assert reset.prefilled_prompt_tokens == 1
        assert reset.session_reset_reason == "prefix_clone"
        await asyncio.wait_for(worker.open_session("explicit"), 5)
        explicit = await asyncio.wait_for(generate("explicit"), 10)
        assert explicit.reused_prompt_tokens == 4
        assert explicit.prefilled_prompt_tokens == 1
        assert explicit.session_reset_reason == "prefix_clone"
        await asyncio.wait_for(worker.reset_session("first"), 5)
        fresh = await asyncio.wait_for(generate("first", "world"), 10)
        assert fresh.prompt_tokens == 5
        assert fresh.reused_prompt_tokens == 0
        assert fresh.prefilled_prompt_tokens == 5
    finally:
        await asyncio.wait_for(runtime.aclose_worker(), 15)


@pytest.mark.anyio
async def test_cancel_is_request_scoped(native_worker):
    client, _ = await native_worker()
    request_id = client.reserve_request()
    first = generate(client, "long request", key="a", count=1024, request_id=request_id)
    assert await asyncio.wait_for(anext(first), 5)
    second = generate(client, "other request", key="b")
    assert client.cancel(request_id)
    results = await asyncio.wait_for(
        asyncio.gather(collect(first), collect(second), return_exceptions=True), 10
    )
    for result in results:
        assert not isinstance(result, BaseException)
    _, cancelled = results[0]
    text, completed = results[1]
    assert cancelled.cancelled
    assert len(text) == completed.num_generated_tokens == 4
    assert not completed.cancelled


@pytest.mark.anyio
async def test_native_tokenizer_preserves_unsigned_utf8_bytes(native_worker):
    client, _ = await native_worker()
    prompt = "\x00\x7f\u0080\u00ff\u20ac"
    encoded = list(prompt.encode("utf-8"))
    _, first = await collect(generate(client, prompt, key="utf8", count=1))
    assert first.num_prompt_tokens == len(encoded)
    _, continued = await collect(
        generate(
            client,
            "",
            key="utf8",
            count=1,
            segments=[
                {"ids": encoded + first.generated_token_ids},
                {"text": "!"},
            ],
        )
    )
    assert continued.session_reset_reason == "exact_prefix"
    # The prior completion is still pending, so only the prompt was prefilled.
    assert continued.reused_prompt_tokens == len(encoded)
    assert continued.prefilled_prompt_tokens == 2


@pytest.mark.anyio
async def test_full_prompt_with_exact_completion_ids_continues_session(native_worker):
    client, _ = await native_worker()
    _, first = await collect(generate(client, "hello", key="named"))
    assert len(first.generated_token_ids) == 4
    _, second = await collect(
        generate(
            client,
            "",
            key="named",
            count=2,
            segments=[
                {"text": "hello"},
                {"ids": first.generated_token_ids},
                {"text": " again"},
            ],
        )
    )
    assert second.session_reset_reason == "exact_prefix"
    assert second.reused_prompt_tokens > 0
    assert second.prefilled_prompt_tokens > 0
    assert (
        second.reused_prompt_tokens + second.prefilled_prompt_tokens
        == second.num_prompt_tokens
    )
    assert second.num_generated_tokens == 2


@pytest.mark.anyio
async def test_oversized_stop_preserves_resident_session(native_worker):
    client, _ = await native_worker()
    _, first = await collect(generate(client, "hello", key="named"))
    assert len(first.generated_token_ids) == 4
    segments = [
        {"text": "hello"},
        {"ids": first.generated_token_ids},
        {"text": " again"},
    ]
    request_id = client.reserve_request()
    with pytest.raises(WorkerError) as error:
        generate(
            client,
            "",
            key="named",
            count=2,
            segments=segments,
            stop=["x" * (1024 * 1024)],
            request_id=request_id,
        )
    assert error.value.code == "invalid_argument"
    await asyncio.wait_for(client.wait_for_request(request_id), 5)
    assert request_id not in client._requests
    assert client.healthy
    _, continued = await collect(
        generate(client, "", key="named", count=2, segments=segments)
    )
    assert continued.session_reset_reason == "exact_prefix"
    assert continued.reused_prompt_tokens > 0
    assert continued.prefilled_prompt_tokens > 0
    assert (
        continued.reused_prompt_tokens + continued.prefilled_prompt_tokens
        == continued.num_prompt_tokens
    )
    assert continued.num_generated_tokens == 2


@pytest.mark.anyio
async def test_terminal_only_completion_preserves_known_empty_ids(native_worker):
    client, _ = await native_worker(stop_immediately=True)
    text, stats = await collect(generate(client, "hello"))
    assert text == ""
    assert stats.num_generated_tokens == 0
    assert stats.finish_reason == "stop"
    assert stats.generated_token_ids == []


@pytest.mark.anyio
async def test_empty_visible_string_stop_has_unknown_replay_ids(native_worker):
    client, _ = await native_worker()
    first_text, first = await collect(generate(client, "hello", key="named", count=1))
    text, stats = await collect(
        generate(
            client,
            "",
            key="named",
            count=1,
            segments=[
                {"text": "hello"},
                {"ids": first.generated_token_ids},
                {"text": " next"},
            ],
            stop=[first_text],
        )
    )
    assert text == ""
    assert stats.num_generated_tokens == 1
    assert stats.finish_reason == "stop"
    assert stats.generated_token_ids is None


@pytest.mark.anyio
async def test_reset_and_close_keep_public_session_key_usable(native_worker):
    client, _ = await native_worker()
    await asyncio.wait_for(client.open_session("named"), 5)
    await collect(generate(client, "before reset", key="named"))
    await asyncio.wait_for(client.reset_session("named"), 5)
    _, reset = await collect(generate(client, "after reset", key="named"))
    assert reset.reused_prompt_tokens == 0
    await asyncio.wait_for(client.close_session("named"), 5)
    _, reopened = await collect(generate(client, "reopened", key="named"))
    assert reopened.reused_prompt_tokens == 0
    assert reopened.num_generated_tokens == 4


@pytest.mark.anyio
async def test_reserved_older_id_can_arrive_after_lifecycle_completion(native_worker):
    client, _ = await native_worker()
    older_id = client.reserve_request()
    await asyncio.wait_for(client.open_session("named"), 5)
    text, stats = await collect(
        generate(client, "hello", key="named", request_id=older_id)
    )
    assert len(text) == stats.num_generated_tokens == 4


@pytest.mark.anyio
async def test_slow_consumer_does_not_stall_another_request(native_worker):
    client, _ = await native_worker(mailbox_capacity=64)
    started = asyncio.Event()
    release = asyncio.Event()
    first = generate(client, "slow", key="a", count=1024)

    async def consume_slowly():
        try:
            assert await asyncio.wait_for(anext(first), 5)
            started.set()
            await release.wait()
            return await collect(first)
        finally:
            await first.aclose()

    consumer = asyncio.create_task(consume_slowly())
    try:
        await asyncio.wait_for(started.wait(), 5)
        # Enough decode steps to fill A's bounded mailbox while its caller waits.
        text, stats = await asyncio.wait_for(
            collect(generate(client, "fast", key="b", count=128)), 5
        )
        assert len(text) == stats.num_generated_tokens == 128
        assert not stats.cancelled
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(consumer, return_exceptions=True), 10)
    assert consumer.done()
    with pytest.raises(WorkerError) as error:
        await consumer
    assert error.value.code == "slow_consumer"
    # Local iteration failure is not the native terminal or request retirement.
    terminal = await asyncio.wait_for(first.wait(), 5)
    assert terminal.cancelled
    await asyncio.wait_for(client.wait_for_request(first.request_id), 5)
    assert first.request_id not in client._requests
    text, stats = await collect(generate(client, "still healthy", key="c", count=2))
    assert len(text) == stats.num_generated_tokens == 2
    assert client.healthy


@pytest.mark.anyio
@pytest.mark.parametrize("stream", [False, True])
async def test_http_ignore_eos_reaches_native_worker_and_is_request_scoped(
    native_worker, stream
):
    worker, trace = await native_worker(stop_immediately=True, gate=True)
    runtime = SessionRuntime(worker)
    serving = ServingChat(
        runtime, ChatTemplate(hf_tokenizer_path=None, allow_fallback=True), "test-model"
    )
    transport = httpx.ASGITransport(app=build_app(serving, "test-model"))
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",  # @lint-ignore: in-process ASGI endpoint
        ) as client:

            async def request(ignore):
                return await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 8,
                        "ignore_eos": ignore,
                        "stream": stream,
                        "stream_options": {"include_usage": True},
                    },
                )

            continued, stopped = await asyncio.wait_for(
                asyncio.gather(request(True), request(False)), 10
            )
            for response, expected_tokens, reason in [
                (continued, 8, "length"),
                (stopped, 0, "stop"),
            ]:
                assert response.status_code == 200
                if stream:
                    chunks = [
                        json.loads(line[6:])
                        for line in response.text.splitlines()
                        if line.startswith("data: ") and line != "data: [DONE]"
                    ]
                    usage = next(c["usage"] for c in chunks if "usage" in c)
                    finish = next(
                        c["choices"][0]["finish_reason"]
                        for c in chunks
                        if c["choices"] and c["choices"][0].get("finish_reason")
                    )
                else:
                    usage = response.json()["usage"]
                    finish = response.json()["choices"][0]["finish_reason"]
                assert usage["completion_tokens"] == expected_tokens
                assert finish == reason
            assert 2 in [int(line) for line in trace.read_text().splitlines()]
    finally:
        await runtime.aclose_worker()


@pytest.mark.anyio
@pytest.mark.parametrize("ignore_eos", [False, True])
@pytest.mark.parametrize("stop", [None, "~" * 64])
async def test_safe_text_reaches_python_before_native_decode_continues(
    native_worker, ignore_eos, stop
):
    worker, trace = await native_worker(gate_after_first=True)
    release = trace.with_suffix(".release")
    runtime = SessionRuntime(worker)
    serving = ServingChat(
        runtime, ChatTemplate(hf_tokenizer_path=None, allow_fallback=True), "test-model"
    )
    stream = None
    pending = None
    creating = None
    try:
        creating = asyncio.create_task(
            serving.create(
                ChatCompletionRequest(
                    model="test-model",
                    messages=[{"role": "user", "content": "hello"}],
                    max_tokens=8,
                    stream=True,
                    ignore_eos=ignore_eos,
                    stop=stop,
                )
            )
        )
        done, _ = await asyncio.wait({creating}, timeout=5)
        assert done, "Native holdback blocked streaming preflight"
        stream = creating.result()
        content = ""
        while not content:
            pending = asyncio.create_task(anext(stream))
            done, _ = await asyncio.wait({pending}, timeout=5)
            assert done, "Safe text was held while the next native decode was gated"
            chunk = pending.result()
            pending = None
            payload = json.loads(chunk.removeprefix("data: "))
            content += payload["choices"][0]["delta"].get("content") or ""
        assert len(content) == 1
        assert not release.exists()
        assert len(trace.read_text().splitlines()) == 1
        release.touch()
        async for chunk in stream:
            if chunk.strip() != "data: [DONE]":
                payload = json.loads(chunk.removeprefix("data: "))
                for choice in payload.get("choices", []):
                    content += choice["delta"].get("content") or ""
        assert len(content) == 8
    finally:
        release.touch()
        if creating is not None and stream is None:
            stream = await asyncio.wait_for(creating, 5)
        if pending is not None and not pending.done():
            await asyncio.wait_for(pending, 5)
        if stream is not None:
            await stream.aclose()
        await asyncio.wait_for(runtime.aclose_worker(), 15)
