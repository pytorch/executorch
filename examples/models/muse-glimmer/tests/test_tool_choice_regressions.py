# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Forced tool selection at the Glimmer ATEM HTTP boundary."""

import json
from copy import deepcopy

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
from executorch.examples.models.muse_glimmer.tests.test_serve import (  # noqa: E402
    _assemble,
    _benc,
)

_CHAT = "/v1/chat/completions"
_NAMED = {"type": "function", "function": {"name": "edit"}}
_NAMED_READ = {"type": "function", "function": {"name": "read"}}


def _body(choice, stream=False):
    body = request({}, stream)
    body["tools"].append({"type": "function", "function": {"name": "read"}})
    return dict(body, tool_choice=choice, session_id="forced")


def _echo_result(body, message, result):
    (call,) = message["tool_calls"]
    assistant = dict(message, role="assistant")
    # response_message's SSE accumulator starts with "" even without a reasoning delta.
    if body["stream"] and not assistant["reasoning_content"]:
        del assistant["reasoning_content"]
    body["messages"].extend(
        [
            assistant,
            {"role": "tool", "tool_call_id": call["id"], "content": result},
        ]
    )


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
    runtime = serving._runtime
    runtime._outputs[0]["gen_ids"] = [777]
    body = _body(choice, stream)
    response = client.post(_CHAT, json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert message["reasoning_content"] == "thinking"
    assert [c["function"]["name"] for c in message["tool_calls"]] == [name]
    prompt = runtime.prompts[0].text
    assert '"name": "edit.edit"' in prompt
    assert '"name": "read.read"' in prompt
    turn = prompt.split("<|start|>user<|message|>")[1]
    assert "must call" in turn
    if choice == _NAMED:
        assert wire in turn
    assert prompt.endswith("<|start|>assistant")

    body["tool_choice"] = "auto"
    _echo_result(body, message, "OK")
    runtime._outputs.append({"text": " to=user<|message|>Done"})
    followup = client.post(_CHAT, json=body)
    assert followup.status_code == 200
    assert response_message(followup, stream)[1] == "stop"
    resident = _benc(prompt) + [777]
    followup_ids = _assemble(runtime.prompts[1])
    assert followup_ids[: len(resident)] == resident
    assert "must call" not in "".join(map(chr, followup_ids[len(resident) :]))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "choices",
    [
        ("auto", "auto", "auto"),
        ("auto", "required", "auto"),
        ("required", "required", "required"),
        ("auto", _NAMED, "auto"),
        (_NAMED, _NAMED_READ, "auto"),
    ],
    ids=["auto", "force-once", "force-always", "name-once", "switch-name"],
)
def test_tool_choice_preserves_full_named_session_resident_prefix(choices, stream):
    client, serving = client_for("", template=_bundled_template())
    runtime = serving._runtime
    runtime._outputs.clear()
    body = _body(choices[0], stream)
    resident = []
    for i, choice in enumerate(choices):
        name = choice["function"]["name"] if isinstance(choice, dict) else "read"
        # The model omits the recipient header that a text re-render would add.
        raw = _atem(f"{name}.{name}", [("q", str(i))])
        generated = _benc(raw)
        runtime._outputs.append({"text": raw, "gen_ids": generated})
        body["tool_choice"] = choice
        response = client.post(_CHAT, json=body)
        assert response.status_code == 200
        message, finish = response_message(response, stream)
        assert finish == "tool_calls"
        assert [c["function"]["name"] for c in message["tool_calls"]] == [name]

        prompt = _assemble(runtime.prompts[i])
        assert prompt[: len(resident)] == resident, f"resident mismatch on turn {i + 1}"
        suffix = "".join(map(chr, prompt[len(resident) :]))
        assert suffix.endswith("<|start|>assistant")
        assert suffix.count("must call") == int(choice != "auto")
        anchor = f"result {i - 1}" if i else "<|start|>user<|message|>"
        assert anchor in suffix
        if isinstance(choice, dict):
            # Neither declarations nor the echoed tool's name count as guidance.
            assert f"{name}.{name}" in suffix.split(anchor, 1)[1]
        resident = prompt + generated
        _echo_result(body, message, f"result {i}")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("branch", ["edited_call", "edited_user", "no_ids"])
def test_historical_guide_requires_faithful_replay(branch, stream):
    body = _body(_NAMED, stream)
    client, serving = client_for(_atem("edit.edit", []), template=_bundled_template())
    runtime = serving._runtime
    if branch != "no_ids":
        runtime._outputs[0]["gen_ids"] = [777]
    response = client.post(_CHAT, json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert "must call" in runtime.prompts[0].text
    _echo_result(body, message, "OK")
    original = deepcopy(body["messages"])
    if branch == "edited_call":
        body["messages"][1]["tool_calls"][0]["function"][
            "arguments"
        ] = '{"q":"revision"}'
    elif branch == "edited_user":
        body["messages"][0]["content"] = "revision"

    histories = [body["messages"]]
    if branch != "no_ids":
        # Putting the old text back cannot resurrect the invalidated branch.
        histories.append(original)
    for history in histories:
        runtime._outputs.append({"text": " to=user<|message|>Done"})
        followup = client.post(
            _CHAT, json=dict(body, messages=history, tool_choice="auto")
        )
        assert followup.status_code == 200
        assert response_message(followup, stream)[1] == "stop"
        ids = _assemble(runtime.prompts[-1])
        assert 777 not in ids
        text = "".join(map(chr, ids))
        assert "must call" not in text
        if history != original:
            assert "revision" in text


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
    client, serving = client_for(
        _atem("edit.edit", [("q", "hello")]), template=_bundled_template()
    )
    response = client.post(_CHAT, json=body)
    assert response.status_code == 200
    prompt = serving._runtime.prompts[0].text
    assert '"required": ["q"]' in prompt
    assert '"required": ["other"]' not in prompt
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
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
@pytest.mark.parametrize(
    "choice, raw",
    [
        ("required", " to=user<|message|>not a call"),
        (_NAMED, " to=user<|message|>not a call"),
        ("required", " to=self<|message|>still planning"),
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
    choice, raw, finish_reason, stream
):
    client, serving = client_for(raw)
    serving._runtime._outputs[0]["finish_reason"] = finish_reason
    response = client.post(_CHAT, json=dict(_body(choice, stream), max_tokens=50))
    if stream:
        assert response.status_code == 200
        events = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        error = events[-1]["error"]
        for event in events:
            for item in event.get("choices", []):
                assert not item.get("finish_reason")
                assert not item["delta"].get("content")
                assert not item["delta"].get("tool_calls")
    else:
        assert response.status_code == 502
        error = response.json()["error"]
    assert error["code"] == "invalid_tool_output"
    if "<atem:" not in raw:
        message = error["message"].lower()
        assert ("token limit" in message) == (finish_reason == "length")
        if finish_reason == "length":
            assert "max_tokens" in message
    assert len(serving._runtime.prompts) == 1
    assert not serving._transcript._turns
