# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forced tool selection at the Glimmer ATEM HTTP boundary."""

import json

import pytest

pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")
from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (  # noqa: E402
    _atem,
)
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (  # noqa: E402
    _bundled_template,
    client_for,
    request,
    response_message,
)

_CHAT = "/v1/chat/completions"
_NAMED = {"type": "function", "function": {"name": "edit"}}


def _body(choice, stream=False):
    body = request({}, stream)
    body["tools"].append({"type": "function", "function": {"name": "read"}})
    return dict(body, tool_choice=choice, session_id="forced")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("choice", ["required", _NAMED])
def test_forced_choice_guides_only_this_turn_and_keeps_reasoning(choice, stream):
    name = "edit" if choice == _NAMED else "read"
    wire = f"{name}.{name}"
    raw = (
        f" to=self<|message|>thinking<|eom|><|start|>assistant to={wire}<|message|>"
        + _atem(wire, [])
    )
    client, serving = client_for(raw, template=_bundled_template())
    serving._runtime._outputs[0]["gen_ids"] = [777]
    body = _body(choice, stream)
    response = client.post(_CHAT, json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert message["reasoning_content"] == "thinking"
    assert [c["function"]["name"] for c in message["tool_calls"]] == [name]
    prompt = serving._runtime.prompts[0].text
    assert "edit.edit" in prompt
    assert ("read.read" in prompt) == (choice == "required")
    assert "must call" in prompt
    assert prompt.endswith("<|start|>assistant")

    # A subsequent auto turn reuses the client's real history, not the guidance.
    serving._runtime._outputs.append({"text": " to=user<|message|>Done"})
    body["tool_choice"] = "auto"
    body["messages"].extend(
        [
            dict(message, role="assistant"),
            {
                "role": "tool",
                "tool_call_id": message["tool_calls"][0]["id"],
                "content": "OK",
            },
        ]
    )
    followup = client.post(_CHAT, json=body)
    assert response_message(followup, stream)[1] == "stop"
    segments = serving._runtime.prompts[1].segments or []
    assert any(part.get("ids") == [777] for part in segments)
    assert all("must call" not in part.get("text", "") for part in segments)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["edit", "edit.edit"])
def test_named_choice_resolves_shared_wire_name_against_selected_schema(name, stream):
    # Both declarations render as edit.edit, but only the selected one takes q.
    body = request({}, stream)
    body["tools"].append({"type": "function", "function": {"name": "edit.edit"}})
    body["tool_choice"] = {"type": "function", "function": {"name": name}}
    for tool in body["tools"]:
        fn = tool["function"]
        fn["parameters"] = {"required": ["q" if fn["name"] == name else "other"]}
    client, _ = client_for(
        _atem("edit.edit", [("q", "hello")]), template=_bundled_template()
    )
    response = client.post(_CHAT, json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    (call,) = message["tool_calls"]
    assert call["function"]["name"] == name
    assert json.loads(call["function"]["arguments"]) == {"q": "hello"}


def test_named_choice_still_validates_unselected_schemas():
    client, serving = client_for("")
    body = _body(_NAMED)
    body["tools"][1]["function"]["parameters"] = {"required": True}
    response = client.post(_CHAT, json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert not serving._runtime.prompts


def test_forcing_requires_an_atem_parser():
    client, serving = client_for("")
    serving._tool_detector_cls = None
    response = client.post(_CHAT, json=_body("required"))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_parameter"
    assert not serving._runtime.prompts


@pytest.mark.parametrize("choice", ["required", _NAMED])
@pytest.mark.parametrize("tools", [None, []])
def test_forcing_without_tools_is_rejected_before_generation(choice, tools):
    client, serving = client_for("")
    response = client.post(_CHAT, json=dict(_body(choice, True), tools=tools))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_value"
    assert not serving._runtime.prompts


@pytest.mark.parametrize(
    "choice",
    [
        {},
        {"type": "function", "function": "edit"},
        {"type": "function", "function": {"name": "edit.edit"}},
        {"type": "function", "function": {"name": "unknown"}},
        {"type": "other", "function": {"name": "edit"}},
    ],
)
def test_invalid_named_choice_uses_declared_client_names_only(choice):
    client, serving = client_for("")
    response = client.post(_CHAT, json=_body(choice))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_value"
    assert not serving._runtime.prompts


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "choice, raw",
    [
        ("required", " to=user<|message|>not a call"),
        (_NAMED, " to=user<|message|>not a call"),
        (_NAMED, _atem("read.read", [])),
        (
            _NAMED,
            _atem("edit.edit", [])
            + "<|eom|><|start|>assistant to=read.read<|message|>"
            + _atem("read.read", []),
        ),
        ("required", '<atem:function_calls><atem:invoke name="edit.edit">'),
    ],
)
def test_unsatisfied_choice_never_publishes_an_answer_or_records_a_turn(
    choice, raw, stream
):
    client, serving = client_for(raw)
    serving._runtime._outputs[0]["finish_reason"] = "length"
    response = client.post(_CHAT, json=_body(choice, stream))
    if stream:
        assert response.status_code == 200
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        assert events[-1]["error"]["code"] == "invalid_tool_output"
        for event in events:
            for item in event.get("choices", []):
                assert not item.get("finish_reason")
                assert not item["delta"].get("content")
                assert not item["delta"].get("tool_calls")
    else:
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_tool_output"
    assert not serving._transcript._turns
