# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HTTP image history through the real validator, template and transcript, without weights."""

import base64

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("jsonschema")
pytest.importorskip("regex")

from executorch.examples.llm_server.python.protocol import ChatCompletionRequest
from executorch.examples.llm_server.python.server import build_app
from executorch.examples.llm_server.python.session_runtime import PromptInput
from executorch.examples.models.muse_glimmer.serving import serve
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    _bundled_template,
)
from executorch.examples.models.muse_glimmer.tests.test_serve import _FakeRuntime
from fastapi.testclient import TestClient


def image(data, mime="image/png"):
    url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    return {"type": "image_url", "image_url": {"url": url}}


def user(content):
    return {"role": "user", "content": content}


def text(value):
    return {"type": "text", "text": value}


def read_calls(*ids):
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "read",
                    "arguments": f'{{"path":"{call_id}.png"}}',
                },
            }
            for call_id in ids
        ],
    }


def tool(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def client_for(*outputs, **limits):
    runtime = _FakeRuntime(outputs or [{"text": "OK"}])
    chat = serve.MuseGlimmerServingChat(runtime, _bundled_template(), "test", **limits)
    return TestClient(build_app(chat, "test")), runtime.prompts


def post(client, messages, **options):
    return client.post("/v1/chat/completions", json={"messages": messages, **options})


def image_data(prompt):
    return [
        base64.b64decode(s["image"]["data"]) for s in prompt.segments if "image" in s
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "video",
    [
        {"type": "video", "video": "data:video/mp4;base64,eA=="},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,eA=="}},
        {"type": "input_video", "input_video": {"data": "eA==", "format": "mp4"}},
        {"type": "text", "text": "Describe this video", "video": ""},
        {"type": "text", "text": "Describe this video", "video_url": {}},
        {"type": "text", "text": "Describe this video", "input_video": {}},
    ],
)
def test_video_input_is_rejected_before_inference(stream, video):
    client, prompts = client_for()
    response = post(client, [user([text("Describe this"), video])], stream=stream)

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Video input is not supported."
    assert not prompts


def test_video_and_image_reach_worker_in_prompt_order():
    client, prompts = client_for(allow_video=True)
    video = {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,AAAAAGZ0eXA="},
    }
    response = post(
        client, [user([text("Compare"), video, text("to"), image(b"still")])]
    )

    assert response.status_code == 200
    parts = [
        segment
        for segment in prompts[0].segments
        if "image" in segment or "video" in segment
    ]
    assert [next(iter(segment)) for segment in parts] == ["video", "image"]
    assert parts[0]["video"]["mime_type"] == "video/mp4"
    assert base64.b64decode(parts[1]["image"]["data"]) == b"still"


def test_video_shares_the_encoded_media_budget():
    client, prompts = client_for(allow_video=True, max_image_bytes=9)
    video = {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,AAAAAGZ0eXA="},
    }
    response = post(client, [user([video, image(b"xx")])])

    assert response.status_code == 400
    assert not prompts


@pytest.mark.parametrize(
    "url",
    [
        "https://example.invalid/clip.mp4",  # @lint-ignore
        "data:video/quicktime;base64,AAAAAGZ0eXA=",
        "data:video/mp4;base64,!!!!",
        "data:video/mp4;base64,",
    ],
)
def test_enabled_video_rejects_invalid_attachments_before_worker(url):
    client, prompts = client_for(allow_video=True)
    video = {"type": "video_url", "video_url": {"url": url}}
    response = post(client, [user([video, text("Describe this")])])
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_video"
    assert not prompts


def test_pi_read_tool_history_and_adjacent_user_images():
    client, prompts = client_for(max_images=8)
    # Pi openai-completions emits a text tool result followed by a synthetic
    # user message for attachments, not an image part on the tool message.
    attached = text("Attached image(s) from tool result:")
    messages = [
        user(
            [
                text("Compare"),
                image(b"first", "image/jpeg"),
                text("and"),
                image(b"second"),
            ]
        ),
        read_calls("before"),
        tool("before", "(see attached image)"),
        user([attached, image(b"before")]),
        read_calls("after"),
        tool("after", "Read image file [image/png]"),
        user([attached, image(b"after")]),
    ]
    response = post(client, messages)
    assert response.status_code == 200, response.text
    (prompt,) = prompts
    assert image_data(prompt) == [b"first", b"second", b"before", b"after"]
    chunks = [s["text"] for s in prompt.segments if "text" in s]
    assert chunks[0].endswith("Compare") and chunks[1] == "and"
    for chunk, call_id, result in zip(
        chunks[2:4], ["before", "after"], [messages[2], messages[5]]
    ):
        assert f"{call_id}.png" in chunk
        assert (
            f'<tool_output name="read.read">\n{result["content"]}\n</tool_output>'
            in chunk
        )
        assert chunk.endswith(attached["text"])


@pytest.mark.parametrize("change", [None, "image", "result_order"])
def test_reordered_tool_images_remain_bound_to_calls_through_replay(change):
    client, prompts = client_for(
        {"text": "Compared", "gen_ids": [777]}, {"text": "OK"}, max_images=8
    )
    messages = [
        user("Read both screenshots"),
        read_calls("A", "B"),
        tool("B", [text("output B:"), image(b"B")]),
        tool("A", [text("output A:"), image(b"A")]),
    ]
    first = post(client, messages, session_id="replay")
    assert first.status_code == 200, first.text
    assert image_data(prompts[0]) == [b"A", b"B"]
    assert prompts[0].segments[0]["text"].endswith("output A:")
    assert prompts[0].segments[2]["text"].endswith("output B:")

    if change == "image":
        messages[2]["content"][-1] = image(b"changed")
    elif change == "result_order":
        messages[2:] = reversed(messages[2:])
    messages += [
        first.json()["choices"][0]["message"],
        user([text("Next:"), image(b"C")]),
    ]
    second = post(client, messages, session_id="replay")
    assert second.status_code == 200, second.text
    assert image_data(prompts[1]) == [
        b"A",
        b"changed" if change == "image" else b"B",
        b"C",
    ]
    assert [s["ids"] for s in prompts[1].segments if "ids" in s] == (
        [[777]] if change is None else []
    )
    if change is None:
        assert [next(iter(s)) for s in prompts[1].segments if "text" not in s] == [
            "image",
            "image",
            "ids",
            "image",
        ]


@pytest.mark.parametrize(
    "count,limit,expected",
    [(8, 12, None), (9, 100, "At most 8 images"), (8, 11, "11-byte limit")],
)
def test_image_budgets_span_messages_and_count_decoded_file_bytes(
    count, limit, expected
):
    client, prompts = client_for(max_images=8, max_image_bytes=limit)
    parts = [image(b"a" if i % 2 == 0 else b"ab") for i in range(count)]
    response = post(client, [user(parts[:2]), user(parts[2:])])
    if expected is None:
        assert response.status_code == 200, response.text
        assert len(image_data(prompts[0])) == count
    else:
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["code"] == "invalid_image" and expected in error["message"]
        assert not prompts


def test_default_legacy_limit_and_http_validation():
    client, prompts = client_for()
    response = post(client, [user([image(b"A"), image(b"B")])])
    assert response.status_code == 400
    assert "accepts one image per conversation" in response.json()["error"]["message"]
    response = post(client, [{"role": "tool", "content": [image(b"A")]}])
    assert response.status_code == 422
    assert "tool_call_id" in response.json()["error"]["message"]
    response = post(
        client, [user([image(b"A"), {"type": "input_audio", "input_audio": {}}])]
    )
    assert response.status_code == 400
    assert not prompts


def test_adjacent_images_stay_contiguous_through_exact_id_replay():
    client, prompts = client_for(
        {"text": "Compared", "gen_ids": [777]},
        {"text": "OK"},
        max_images=2,
    )
    left, right = b"left-png", b"right-png"
    messages = [user([text("Compare:"), image(left), image(right)])]
    first = post(client, messages, session_id="pair")
    assert first.status_code == 200, first.text
    messages.extend([first.json()["choices"][0]["message"], user("Which one?")])
    second = post(client, messages, session_id="pair")
    assert second.status_code == 200, second.text

    for prompt, replay in zip(prompts, [[], ["ids", "text"]], strict=True):
        assert image_data(prompt) == [left, right]
        assert [next(iter(s)) for s in prompt.segments] == [
            "text",
            "image",
            "image",
            "text",
            *replay,
        ]
        assert prompt.segments[0]["text"].endswith("Compare:")
        if replay:
            assert prompt.segments[4] == {"ids": [777]}


def test_marker_identity_is_request_local_and_exactly_once():
    request = ChatCompletionRequest(messages=[user([image(b"A"), image(b"B")])])
    _, old = serve._normalize_image_request(request, 2, 2)
    normalized, images = serve._normalize_image_request(request, 2, 2)
    a, b = images
    assert old.keys().isdisjoint(images)
    assert normalized.messages[0].content == a + b
    # Include an unterminated foreign marker: its closing NUL must not consume
    # the opening NUL of the real marker that immediately follows it.
    foreign = next(iter(old)) + next(iter(old))[:-1]
    prompt = PromptInput(segments=[{"text": foreign + b}, {"ids": [42]}, {"text": a}])
    assert serve.MuseGlimmerServingChat._with_images(prompt, images).segments == [
        {"text": foreign},
        images[b],
        {"ids": [42]},
        images[a],
    ]
    for bad in (
        PromptInput(text=b),
        PromptInput(segments=[{"text": a + b}, {"ids": [3]}, {"text": b}]),
    ):
        with pytest.raises(serve.APIError) as err:
            serve.MuseGlimmerServingChat._with_images(bad, images)
        assert err.value.code == "invalid_image"
