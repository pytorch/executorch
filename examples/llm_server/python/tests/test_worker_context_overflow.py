# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import json

import httpx
import pytest
from executorch.examples.llm_server.python.chat_template import ChatTemplate
from executorch.examples.llm_server.python.multiplexed_worker_client import (
    MultiplexedWorkerClient,
    RequestFrameTooLarge,
)
from executorch.examples.llm_server.python.protocol import ChatMessage
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.serving_chat import ServingChat
from executorch.examples.llm_server.python.session_runtime import SessionRuntime
from executorch.examples.llm_server.python.tests.test_concurrent_serving import _Worker
from executorch.examples.llm_server.python.worker_client import WorkerError, WorkerStats


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream,timeout", [(False, None), (True, None), (True, 0)])
def test_native_overflow_counts_reach_http(active_peer, dialect, stream, timeout):
    async def scenario():
        async with active_peer() as (worker, peer, gate):
            await asyncio.get_running_loop().sock_sendall(gate, b"R")
            async for _ in peer:
                pass
            await peer.wait()
            template = ChatTemplate(allow_fallback=True)
            # No HF tokenizer: only the native tokenizer knows the true size.
            serving = ServingChat(
                SessionRuntime(worker),
                template,
                "test",
                max_context=128,
                api_dialect=dialect,
                streaming_preflight_timeout=timeout,
            )
            messages = [ChatMessage(role="user", content="x" * 200)]
            expected = len(template.render(messages).encode("utf-8"))
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=build_app(serving, "test")),
                base_url="http://test",  # @lint-ignore: in-process ASGI transport
            ) as client:
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [m.model_dump(exclude_none=True) for m in messages],
                        "max_tokens": 5,
                        "stream": stream,
                        "session_id": "overflow",
                    },
                )
                if stream and timeout == 0:
                    assert response.status_code == 200
                    errors = [
                        json.loads(line[6:])["error"]
                        for line in response.text.splitlines()
                        if line.startswith('data: {"error"')
                    ]
                    assert len(errors) == 1
                    error = errors[0]
                    assert '"finish_reason"' not in response.text
                else:
                    assert response.status_code == 400
                    error = response.json()["error"]
                assert error["code"] == "context_length_exceeded"
                if dialect == "openrouter":
                    assert error["metadata"] == {
                        "error_type": "context_length_exceeded",
                        "provider_code": "context_length_exceeded",
                        "context_length": 128,
                        "prompt_tokens": expected,
                        "completion_tokens": 5,
                    }
                    assert "maximum context length is 123 tokens." in error["message"]
                    assert f"messages resulted in {expected} tokens" in error["message"]
                else:
                    assert "metadata" not in error
                    assert f"request has {expected} prompt tokens" in error["message"]
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1,
                        "session_id": "overflow",
                    },
                )
                assert response.status_code == 200
                assert worker.healthy

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize(
    "counts",
    [
        None,
        {},
        {"prompt_tokens": True, "context_length": 128, "completion_tokens": 1},
        {"prompt_tokens": 200, "context_length": 0, "completion_tokens": 1},
    ],
)
def test_malformed_worker_overflow_counts_are_rejected(counts):
    with pytest.raises(WorkerError, match="context overflow counts"):
        MultiplexedWorkerClient._validate_message(
            {
                "request_id": 1,
                "error": "overflow",
                "code": "context_length_exceeded",
                "context_overflow": counts,
            }
        )


def test_old_worker_overflow_without_counts_does_not_invent_metadata():
    error = ServingChat._generation_error(
        WorkerError("too long", code="context_length_exceeded")
    )
    assert error.status == 400
    assert "metadata" not in error.body(openrouter=True)["error"]


class _ContextCheckingWorker(_Worker):
    """Refuses a prompt that fills its 100-token context."""

    def __init__(self, prompt_tokens, failure=None):
        super().__init__()
        self.prompt_tokens = prompt_tokens
        self.failure = failure
        self.configs = []

    def generate(self, prompt, config, token_callback, stats_callback, request_id):
        self.configs.append(config)
        try:
            if self.failure is not None:
                raise self.failure
            if self.prompt_tokens >= 100:
                raise WorkerError(
                    "context length exceeded",
                    code="context_length_exceeded",
                    context_overflow={
                        "prompt_tokens": self.prompt_tokens,
                        "context_length": 100,
                        "completion_tokens": 1,
                    },
                )
            token_callback("ok")
            stats_callback(
                WorkerStats(
                    num_prompt_tokens=self.prompt_tokens,
                    num_generated_tokens=1,
                    finish_reason="stop",
                )
            )
        finally:
            self.release_request(request_id)


async def _post_counting(
    prompt_tokens, body, *, checked=100, failure=None, **serving_options
):
    """The response, the worker, and how often Python tokenized the prompt."""
    worker = _ContextCheckingWorker(prompt_tokens, failure)
    if checked is not None:
        worker.checked_context_length = checked
    runtime = SessionRuntime(worker)
    template = ChatTemplate(allow_fallback=True)
    counted = []

    def count_tokens(text):
        counted.append(text)
        return prompt_tokens

    template.count_tokens = count_tokens
    serving = ServingChat(runtime, template, "test", max_context=100, **serving_options)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=build_app(serving, "test")),
            base_url="http://test",  # @lint-ignore: in-process ASGI transport
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], **body},
            )
    finally:
        await runtime.aclose_worker()
    return response, worker, len(counted)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("checked", [None, 0, 99, 101])
def test_a_worker_without_the_same_limit_keeps_the_python_check(stream, checked):
    async def scenario():
        response, worker, counts = await _post_counting(
            100, {"stream": stream}, checked=checked
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "context_length_exceeded"
        assert (counts, worker.configs) == (1, [])

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fields", [{}, {"max_tokens": 30}])
def test_a_fitting_prompt_is_not_tokenized_for_the_worker_check(stream, fields):
    async def scenario():
        response, worker, counts = await _post_counting(
            70,
            {"stream": stream, **fields},
            default_max_tokens=40,
        )
        assert response.status_code == 200
        assert counts == 0
        (config,) = worker.configs
        # The worker clamps the default to the 30 tokens left.
        assert config.max_new_tokens == fields.get("max_tokens", 40)
        assert config.max_new_tokens_is_default is not bool(fields)

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_a_bounded_preflight_keeps_the_python_check_for_streams():
    async def scenario():
        for stream, counted in ((True, 1), (False, 0)):
            response, worker, counts = await _post_counting(
                110,
                {"stream": stream},
                streaming_preflight_timeout=0,
            )
            assert response.status_code == 400
            assert response.json()["error"]["code"] == "context_length_exceeded"
            assert (counts, len(worker.configs)) == (counted, 1 - counted)

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_limits_past_int32_do_not_reach_the_worker():
    async def scenario():
        response, worker, counts = await _post_counting(50, {"max_tokens": 2**31})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "context_length_exceeded"
        assert (counts, worker.configs) == (1, [])
        response, worker, counts = await _post_counting(
            50, {}, default_max_tokens=2**31
        )
        assert response.status_code == 200
        assert (counts, worker.configs[0].max_new_tokens) == (0, 100)

    asyncio.run(asyncio.wait_for(scenario(), 15))


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "prompt_tokens,max_tokens,code",
    [
        (110, None, "context_length_exceeded"),
        (71, 30, "context_length_exceeded"),
        (70, 30, "invalid_argument"),
    ],
)
def test_a_prompt_too_large_to_send_is_counted_after_all(
    dialect, stream, prompt_tokens, max_tokens, code
):
    async def scenario():
        body = {"stream": stream}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        options = {
            "api_dialect": dialect,
            "failure": RequestFrameTooLarge("too large", code="invalid_argument"),
        }
        expected, _, counts = await _post_counting(
            prompt_tokens, body, checked=0, **options
        )
        assert counts == 1
        response, worker, counts = await _post_counting(prompt_tokens, body, **options)
        assert (counts, len(worker.configs)) == (1, 1)
        assert response.status_code == 400
        assert response.json() == expected.json()
        assert response.json()["error"]["code"] == code

    asyncio.run(asyncio.wait_for(scenario(), 15))


def test_other_invalid_requests_are_not_counted():
    async def scenario():
        response, _, counts = await _post_counting(
            110,
            {},
            failure=WorkerError(
                "worker request exceeds the 10 byte frame limit",
                code="invalid_argument",
            ),
        )
        assert response.json()["error"]["code"] == "invalid_argument"
        assert counts == 0

    asyncio.run(asyncio.wait_for(scenario(), 15))
