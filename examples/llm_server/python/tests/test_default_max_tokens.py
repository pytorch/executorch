# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from executorch.examples.llm_server.python.serving_chat import ServingChat  # noqa: E402


def _post(client, stream=False, session_id=None, messages=None, **fields):
    body = {
        "model": "test-model",
        "messages": messages or [{"role": "user", "content": "hi"}],
        "stream": stream,
        **fields,
    }
    if session_id is not None:
        body["session_id"] = session_id
    return client.post("/v1/chat/completions", json=body)


def _finish(response, stream):
    if not stream:
        return response.json()["choices"][0]["finish_reason"]
    reasons = [
        json.loads(line[6:])["choices"][0].get("finish_reason")
        for line in response.text.splitlines()
        if line.startswith("data: {") and '"choices":[{' in line
    ]
    return [reason for reason in reasons if reason][-1]


def test_unset_keeps_the_worker_limit(make_client):
    client, fake = make_client()
    assert _post(client).status_code == 200
    assert fake.captured_config.max_new_tokens == -1


@pytest.mark.parametrize("stream", [False, True])
def test_a_request_without_a_length_stops_at_the_default(make_client, stream):
    client, fake = make_client(default_max_tokens=3)
    response = _post(client, stream=stream)
    assert response.status_code == 200
    assert fake.captured_config.max_new_tokens == 3
    assert _finish(response, stream) == "length"


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", [2, 50])
def test_an_explicit_length_wins(make_client, field, value):
    client, fake = make_client(default_max_tokens=10)
    assert _post(client, **{field: value}).status_code == 200
    assert fake.captured_config.max_new_tokens == value


def test_the_default_is_clamped_to_the_context_left(make_client):
    # 5 prompt tokens in a 10-token context leave 5 for the reply.
    client, fake = make_client(max_context=10, prompt_tokens=5, default_max_tokens=100)
    assert _post(client).status_code == 200
    assert fake.captured_config.max_new_tokens == 5
    # An explicit length that does not fit is still refused, as before.
    response = _post(client, max_tokens=100)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"


@pytest.mark.parametrize("stream", [False, True])
def test_a_capped_answered_session_turn_is_replayed(make_client, stream):
    client, fake = make_client(
        tokens=["thinking|answer"],
        max_named_sessions=2,
        gen_ids=[7, 8, 9],
        reasoning_extractor=lambda text: tuple(text.split("|")),
        default_max_tokens=1,
    )
    first = _post(client, stream=stream, session_id="s")
    assert first.status_code == 200
    assert _finish(first, stream) == "length"
    turn2 = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "more"},
    ]
    assert _post(client, session_id="s", messages=turn2).status_code == 200
    segments = fake.captured_config.prompt_segments
    assert segments is not None
    assert any(segment.get("ids") == [7, 8, 9] for segment in segments)


def test_the_default_must_be_positive():
    with pytest.raises(ValueError, match="default_max_tokens"):
        ServingChat(None, None, "test-model", default_max_tokens=0)


@pytest.mark.parametrize(
    "default,fields,marked",
    [(None, {}, False), (10, {}, True), (10, {"max_tokens": 5}, False)],
)
def test_only_the_server_default_is_marked(make_client, default, fields, marked):
    client, fake = make_client(default_max_tokens=default)
    assert _post(client, **fields).status_code == 200
    assert fake.captured_config.max_new_tokens_is_default is marked


def test_an_uncounted_prompt_leaves_the_clamp_to_the_worker(make_client):
    # Without a tokenizer, as with an image prompt, the prompt is not counted.
    client, fake = make_client(max_context=10, default_max_tokens=100)
    assert _post(client).status_code == 200
    assert fake.captured_config.max_new_tokens == 100
    assert fake.captured_config.max_new_tokens_is_default is True
