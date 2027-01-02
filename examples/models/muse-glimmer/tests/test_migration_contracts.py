# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest

pytest.importorskip("pydantic", reason="requires llm_server serving dependencies")
pytest.importorskip("fastapi", reason="requires llm_server serving dependencies")
pytest.importorskip("httpx", reason="requires llm_server serving dependencies")
pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")

from executorch.examples.llm_server.python.server import build_app  # noqa: E402
from executorch.examples.models.muse_glimmer.serving.stream_parser import (  # noqa: E402
    MuseGlimmerToolReasoningParser,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (  # noqa: E402
    AtemToolCallDetector,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (  # noqa: E402
    ToolOutputError,
    ToolSchema,
)
from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (  # noqa: E402
    _atem,
)
from executorch.examples.models.muse_glimmer.tests.test_serve import (  # noqa: E402
    _FakeRuntime,
    _glimmer_serving,
)
from fastapi.testclient import TestClient  # noqa: E402


def client_for(raw, split=1, template=None):
    serving, _ = _glimmer_serving([], template=template)

    class ChunkedRuntime(_FakeRuntime):
        async def generate_stream(self, *args, **kwargs):
            async for text in super().generate_stream(*args, **kwargs):
                for i in range(0, len(text), split):
                    yield text[i : i + split]

    serving._runtime = ChunkedRuntime([{"text": raw, "completion_tokens": 50}])
    serving._tool_detector_cls = AtemToolCallDetector
    serving._tool_reasoning_parser_factory = MuseGlimmerToolReasoningParser
    return TestClient(build_app(serving, "test-model")), serving


def request(schema, stream=False, strict=False):
    return {
        "model": "test-model",
        "messages": [{"role": "user", "content": "edit"}],
        "stream": stream,
        "tools": [
            {
                "type": "function",
                "function": {"name": "edit", "strict": strict, "parameters": schema},
            }
        ],
    }


def response_message(response, stream):
    if not stream:
        choice = response.json()["choices"][0]
        return choice["message"], choice["finish_reason"]
    message = {"content": "", "reasoning_content": "", "tool_calls": []}
    finish = None
    for line in response.text.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        chunk = json.loads(line[6:])
        assert "error" not in chunk, chunk
        for choice in chunk.get("choices", []):
            finish = choice.get("finish_reason", finish)
            for key in message:
                if key in choice["delta"]:
                    message[key] += choice["delta"][key]
    return message, finish


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
def test_parameter_mention_in_reasoning_does_not_mask_real_call(stream, split):
    thought = 'The format has <atem:parameter name="q"> here.'
    raw = (
        " to=self<|message|>"
        + thought
        + "<|eom|><|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("q", "hello")])
    )
    client, _ = client_for(raw, split)
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert message["reasoning_content"] == thought
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "q": "hello"
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("prefix", ["", _atem("edit.edit", [("q", "complete")]) + "\n"])
def test_length_truncation_never_emits_incomplete_call_set(stream, prefix):
    raw = (
        prefix
        + '<atem:function_calls><atem:invoke name="edit.edit"><atem:parameter name="q">unfinished'
    )
    client, serving = client_for(raw)
    serving._runtime._outputs[0]["finish_reason"] = "length"
    serving._runtime._outputs[0]["gen_ids"] = [1, 2, 3]
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body["session_id"] = "truncated"
    response = client.post(
        "/v1/chat/completions",
        json=body,
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "length"
    assert not message.get("tool_calls")
    assert "atem:" not in (message.get("content") or "")

    assert serving._transcript._turns["truncated"][0]["ids"] is None


_EDIT_RECIPIENT = "<|start|>assistant to=edit.edit"
_EDIT_HEADER = _EDIT_RECIPIENT + "<|message|>"
_GOOD_EDIT = _EDIT_HEADER + _atem("edit.edit", [])


def _cutoff_response(
    raw, stream, *, stop=None, split=1, expect_cancel=False, worker_finish="length"
):
    from unittest.mock import patch

    client, serving = client_for(raw, split)
    # An empty matched_stop distinguishes natural EOS from a native request stop.
    serving._runtime._outputs[0].update(
        finish_reason=worker_finish, matched_stop="", gen_ids=[41, 42]
    )
    body = request({}, stream)
    body["tools"].append(
        {"type": "function", "function": {"name": "user_lookup", "parameters": {}}}
    )
    body.update(session_id="cutoff", stop=stop)
    with patch.object(serving._runtime, "stop") as cancel:
        response = client.post("/v1/chat/completions", json=body)
    assert cancel.called == expect_cancel
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    return message, finish, serving._transcript._turns["cutoff"][0]["ids"]


_UNFINISHED_HEADERS = [
    _GOOD_EDIT + "<|eom|><|start|>assistant to=user",
    _EDIT_RECIPIENT,
    _GOOD_EDIT + "<|eom|>" + _EDIT_RECIPIENT,
    _GOOD_EDIT + "<|eom|>" + _EDIT_RECIPIENT + " constrain=json<|mess",
]
_TOOL_BODY_CUTS = [
    _EDIT_HEADER + "<atem:function_ca",
    _EDIT_HEADER + "<atem:inv",
    _GOOD_EDIT + "<|eom|>" + _EDIT_HEADER + "<atem:function_ca",
    _GOOD_EDIT + "<|eom|>" + _EDIT_HEADER + "<atem:inv",
    _GOOD_EDIT + "<|eom|>" + _EDIT_HEADER,
    _GOOD_EDIT + "<|eom|>" + _EDIT_HEADER + " \n",
    _GOOD_EDIT + "\n<atem:function_ca",
    _GOOD_EDIT + "<atem:inv",
    _GOOD_EDIT + "<|eom|><|start|>assistant to=other<|message|><atem:inv",
]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "tail,stop",
    [(tail, None) for tail in _UNFINISHED_HEADERS]
    + [(tail, stop) for tail in _TOOL_BODY_CUTS for stop in (None, "STOP")],
)
def test_cutoff_at_tool_opener_is_not_replayable(stream, tail, stop):
    raw = (
        " to=self<|message|>Need to edit.<|eom|>"
        "<|start|>assistant to=user<|message|>Editing now.<|eom|>" + tail
    )
    if stop:
        raw += stop + " discarded"
    message, finish, ids = _cutoff_response(
        raw, stream, stop=stop, expect_cancel=bool(stop)
    )
    assert finish == ("stop" if stop else "length")
    assert not message.get("tool_calls")
    assert message["content"] == "Editing now."
    assert message["reasoning_content"] == "Need to edit."
    assert ids is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("suffix", ["", " \n", " t", " to"])
def test_length_at_continuing_tool_message_withholds_call_set(stream, suffix):
    message, finish, ids = _cutoff_response(_GOOD_EDIT + "<|eom|>" + suffix, stream)
    assert finish == "length"
    assert not message.get("tool_calls")
    assert not message.get("content") and not message.get("reasoning_content")
    assert ids is None


_FENCED_HEADER = "Example:\n```\n<|eom|>" + _EDIT_RECIPIENT


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "suffix,content",
    [
        ("", ""),
        ("<|eot|>", ""),
        ("<|eom|> to=user<|message|>Done.<|eom|>", "Done."),
        ("<|eom|> to=user<|message|>" + _FENCED_HEADER, _FENCED_HEADER),
    ],
    ids=["no-delimiter", "turn-ended", "completed-user-message", "fenced-header"],
)
def test_cutoff_without_a_new_tool_header_keeps_completed_call(stream, suffix, content):
    message, finish, ids = _cutoff_response(_GOOD_EDIT + suffix, stream)
    assert finish == "tool_calls"
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["edit"]
    assert (message.get("content") or "") == content
    assert ids == [41, 42]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "tail,stop,worker_finish,content,expect_cancel",
    [
        (" to=edit!", "!", "length", "to=edit", True),
        ("<|start|>assistant to=us", "assistant", "stop", "", False),
    ],
    ids=["disqualified-by-punctuation", "visible-at-natural-eos"],
)
def test_client_stop_does_not_create_a_pending_header(
    stream, tail, stop, worker_finish, content, expect_cancel
):
    message, finish, ids = _cutoff_response(
        _GOOD_EDIT + "<|eom|>" + tail,
        stream,
        stop=stop,
        worker_finish=worker_finish,
        expect_cancel=expect_cancel,
    )
    assert finish == "tool_calls"
    assert [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in message["tool_calls"]
    ] == [("edit", {})]
    assert (message.get("content") or "") == content
    assert not message.get("reasoning_content")
    assert ids is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "tail,finish_reason",
    [
        (_EDIT_RECIPIENT, "length"),
        (" to=user_lookup", "length"),
        (_EDIT_HEADER + "<atem:invSTOP discarded", "stop"),
    ],
)
def test_pending_tool_directly_after_reasoning(stream, tail, finish_reason):
    thought = "Need STOP to edit."
    raw = f" to=self<|message|>{thought}<|eom|>" + tail
    message, finish, ids = _cutoff_response(
        raw, stream, stop="STOP", expect_cancel=finish_reason == "stop"
    )
    assert finish == finish_reason
    assert message["reasoning_content"] == thought
    assert not message.get("content") and not message.get("tool_calls")
    assert ids is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "raw,names",
    [
        (" to=", []),
        (_GOOD_EDIT + "<|eom|> to=u", []),
        (_GOOD_EDIT + "<|eom|><|start|>assistant to=user<|me", ["edit"]),
    ],
    ids=["bare-introducer", "bare-reserved-prefix", "delimited-reserved"],
)
def test_unfinished_recipient_hides_framing_and_suppresses_replay(stream, raw, names):
    message, finish, ids = _cutoff_response(raw, stream)
    assert finish == ("tool_calls" if names else "length")
    calls = message.get("tool_calls") or []
    assert [c["function"]["name"] for c in calls] == names
    assert not message.get("content") and not message.get("reasoning_content")
    assert ids is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 10000])
@pytest.mark.parametrize(
    "tail,stop,names",
    [
        (_GOOD_EDIT, "assistant", ["edit"]),
        (
            _GOOD_EDIT
            + "<|eom|> to=user_lookup.user_lookup<|message|>"
            + _atem("user_lookup.user_lookup", []),
            "to",
            ["edit", "user_lookup"],
        ),
        (_EDIT_RECIPIENT, "to=", []),
        (_GOOD_EDIT + "<|eom|>" + _EDIT_RECIPIENT, "assistant", []),
        (_GOOD_EDIT + "<|eom|> to=user_lookup", "user_lookup", []),
    ],
    ids=[
        "complete-call",
        "complete-pair",
        "pending-after-user",
        "pending-after-call",
        "bare-after-call",
    ],
)
def test_request_stop_in_recipient_header_does_not_cancel(
    stream, split, tail, stop, names
):
    raw = " to=self<|message|>Think.<|eom|> to=user<|message|>Ready.<|eom|>" + tail
    message, finish, ids = _cutoff_response(raw, stream, stop=stop, split=split)
    assert message["reasoning_content"] == "Think."
    assert message["content"] == "Ready."
    calls = message.get("tool_calls") or []
    assert [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
    ] == [(name, {}) for name in names]
    assert finish == ("tool_calls" if names else "length")
    assert ids == ([41, 42] if names else None)


@pytest.mark.parametrize("stream", [False, True])
def test_earlier_visible_stop_discards_a_later_genuine_tool_boundary(stream):
    from executorch.examples.models.muse_glimmer.serving.framing import (
        ASSISTANT_HEADER,
        EOM,
        MESSAGE_CONTROL,
    )

    raw = (
        _GOOD_EDIT
        + f"{EOM} to=user{MESSAGE_CONTROL}Ready!later{EOM}{ASSISTANT_HEADER} to=edit"
    )
    message, finish, ids = _cutoff_response(
        raw, stream, split=len(raw), stop="!", expect_cancel=True
    )
    assert finish == "tool_calls" and message["content"] == "Ready"
    assert [call["function"]["name"] for call in message["tool_calls"]] == ["edit"]
    assert ids is None


def _post_pending_recipient(body, *, worker_finish, live_deltas=False):
    from unittest.mock import patch

    from executorch.examples.models.muse_glimmer.serving.framing import (
        ASSISTANT_HEADER,
        EOM,
        MESSAGE_CONTROL,
    )
    from executorch.examples.models.muse_glimmer.serving.stream_parser import (
        MuseGlimmerStreamParser,
    )

    raw = f" to=user{MESSAGE_CONTROL}Ready.{EOM}{ASSISTANT_HEADER} to=us"
    client, serving = client_for(raw)
    if live_deltas:
        serving._streaming_parser_factory = MuseGlimmerStreamParser
    serving._runtime._outputs[0].update(
        finish_reason=worker_finish, matched_stop="", gen_ids=[41, 42]
    )
    with patch.object(serving._runtime, "stop") as cancel:
        response = client.post(
            "/v1/chat/completions", json=dict(body, session_id="pending-recipient")
        )
    assert response.status_code == 200
    cancel.assert_not_called()
    message, finish = response_message(response, body["stream"])
    assert not message.get("reasoning_content") and not message.get("tool_calls")
    ids = serving._transcript._turns["pending-recipient"][0]["ids"]
    return message["content"], finish, ids


@pytest.mark.parametrize("path", ["json", "buffered-sse", "live-sse"])
@pytest.mark.parametrize("choice_none", [False, True], ids=["no-tools", "choice-none"])
@pytest.mark.parametrize("stop", [None, "assistant"])
def test_inactive_tools_pending_recipient_header(path, choice_none, stop):
    body = dict(request({}, path != "json"), stop=stop)
    if choice_none:
        body["tool_choice"] = "none"
    else:
        del body["tools"]
    result = _post_pending_recipient(
        body, worker_finish="length", live_deltas=path == "live-sse"
    )
    if path == "live-sse":
        # The delta parser never emits the unfinished header, so no delta matches.
        assert result == ("Ready.", "length", [41, 42])
    elif stop:
        # Only the final buffered parse exposes the suffix to the request stop.
        assert result == ("Ready.", "stop", None)
    else:
        assert result == ("Ready.assistant to=us", "length", [41, 42])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("stop", [None, "assistant"])
def test_active_tools_pending_recipient_header_at_natural_eos(stream, stop):
    body = dict(request({}, stream), stop=stop)
    result = _post_pending_recipient(body, worker_finish="stop")
    if stop:
        assert result == ("Ready.", "stop", None)
    else:
        assert result == ("Ready.assistant to=us", "stop", [41, 42])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 10000])
def test_request_stop_in_literal_recipient_text_still_cancels(stream, split):
    raw = " to=user<|message|>Example: `to=user_lookup` is literal."
    message, finish, _ = _cutoff_response(
        raw, stream, stop="user_lookup", split=split, expect_cancel=True
    )
    assert message["content"] == "Example: `to="
    assert not message.get("reasoning_content") and not message.get("tool_calls")
    assert finish == "stop"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 10000])
@pytest.mark.parametrize(
    "tail,stop,content",
    [(" to", "to", "Ready."), (" to=not@literal", "not", "Ready. to=")],
)
def test_stop_in_disqualified_header_is_applied_at_finalization(
    stream, split, tail, stop, content
):
    raw = " to=user<|message|>Ready.<|eom|>" + tail
    if "@" in tail:
        # The name ceased to be framing. No subsequent reasoning may be emitted.
        raw += "<|eom|> to=self<|message|>Later."
    client, serving = client_for(raw, split)
    serving._runtime._outputs[0].update(
        finish_reason="length", matched_stop="", gen_ids=[41, 42]
    )
    body = dict(request({}, stream), stop=stop, session_id="late-stop")
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "stop" and message["content"] == content
    assert not message.get("reasoning_content") and not message.get("tool_calls")
    assert serving._transcript._turns["late-stop"][0]["ids"] is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "prefix,stop,expected_finish",
    [("", None, "stop"), (_atem("edit.edit", []) + "\n", "not matched", "tool_calls")],
)
def test_normal_stop_inside_tool_opener(stream, prefix, stop, expected_finish):
    client, serving = client_for(_EDIT_HEADER + prefix + "<atem:inv")
    serving._runtime._outputs[0]["matched_stop"] = ""
    body = request({}, stream)
    body["stop"] = stop
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == expected_finish
    assert [c["function"]["name"] for c in message.get("tool_calls") or []] == (
        ["edit"] if expected_finish == "tool_calls" else []
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "text",
    [
        "The format starts with `<atem:function_calls>` followed by an invocation.",
        "Example:\n```xml\n" + _atem("edit.edit", [("q", "example")]) + "\n```",
        _atem("edit.edit", [("q", "user-directed example")]),
    ],
)
def test_user_directed_atem_examples_remain_text(stream, text):
    client, _ = client_for(" to=user<|message|>" + text)
    response = client.post("/v1/chat/completions", json=request({}, stream))
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert not message.get("tool_calls")
    assert message["content"] == text


@pytest.mark.parametrize(
    "dialect",
    [
        "http://json-schema.org/draft-07/schema#",
        "https://json-schema.org/draft/2019-09/schema",
        "https://json-schema.org/draft/2020-12/schema",
    ],
)
def test_schema_dialects_and_root_identifier_use_local_refs(dialect):
    schema = {
        "$schema": dialect,
        "$id": "https://example.invalid/tool",  # @lint-ignore
        "definitions": {"text": {"type": "string"}},
        "properties": {"q": {"$ref": "#/definitions/text"}},
    }
    client, _ = client_for(_atem("edit.edit", [("q", "123")]))
    response = client.post("/v1/chat/completions", json=request(schema))
    assert response.status_code == 200
    assert json.loads(
        response.json()["choices"][0]["message"]["tool_calls"][0]["function"][
            "arguments"
        ]
    ) == {"q": "123"}


def test_draft7_tuple_items_are_validated_using_draft7_rules():
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "properties": {
            "q": {
                "type": "array",
                "items": [{"type": "integer"}, {"type": "string"}],
                "additionalItems": False,
            }
        },
    }
    tool = ToolSchema(schema)
    tool.validate("edit", {"q": [1, "text"]})
    with pytest.raises(ToolOutputError):
        tool.validate("edit", {"q": ["wrong", "text"]})


def test_unused_schemas_do_not_reject_tool_choice_none():
    client, _ = client_for(" to=user<|message|>Hello")
    body = request(
        {
            "$schema": "https://example.invalid/unsupported-dialect",  # @lint-ignore
        }
    )
    body["tool_choice"] = "none"
    assert client.post("/v1/chat/completions", json=body).status_code == 200


def test_excessive_schema_alternatives_fail_before_generation():
    client, serving = client_for("unused")
    schema = {"allOf": [{"anyOf": [{}, {}]} for _ in range(10)]}
    response = client.post("/v1/chat/completions", json=request(schema))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert not serving._runtime.prompts


def test_deep_parameter_json_returns_tool_error():
    with pytest.raises(ToolOutputError, match="nested too deeply"):
        ToolSchema({"properties": {"q": {"type": "array"}}}).coerce(
            "q", "[" * 10000 + "0" + "]" * 10000
        )


def test_schema_is_compiled_once_for_multiple_invocations(monkeypatch):
    from executorch.examples.models.muse_glimmer.serving.tool_parsers import schema

    check = schema.Draft202012Validator.check_schema
    calls = []

    def counted(*args, **kwargs):
        calls.append(True)
        return check(*args, **kwargs)

    monkeypatch.setattr(schema.Draft202012Validator, "check_schema", counted)
    client, _ = client_for("\n".join([_atem("edit.edit", [("q", "hello")])] * 3))
    assert (
        client.post(
            "/v1/chat/completions",
            json=request({"properties": {"q": {"type": "string"}}}),
        ).status_code
        == 200
    )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "reasoning", [{}, {"effort": None}, {"enabled": True}, {"exclude": False}]
)
def test_noop_reasoning_options_are_accepted(reasoning):
    client, _ = client_for(" to=user<|message|>Hello")
    body = request({})
    body["reasoning"] = reasoning
    assert client.post("/v1/chat/completions", json=body).status_code == 200


def _effort_template(**kwargs):
    from unittest.mock import patch

    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        MuseGlimmerChatTemplate,
    )
    from jinja2 import Environment

    class Tokenizer:
        all_special_tokens = []
        eos_token = None

        def apply_chat_template(self, messages, **kwargs):
            return (
                Environment()
                .from_string(self.chat_template)
                .render(messages=messages, **kwargs)
            )

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
        return MuseGlimmerChatTemplate(
            "unused",
            chat_template="{{ reasoning_effort | default('unset') }}/"
            "{{ reasoning_strength }}:{{ messages[-1].content }}",
            **kwargs,
        )


def _post_effort(template, controls):
    serving, runtime = _glimmer_serving(
        [{"text": " to=user<|message|>OK"}], template=template
    )
    client = TestClient(build_app(serving, "test-model"))
    body = {"model": "test-model", "messages": [{"role": "user", "content": "Hi"}]}
    return client.post("/v1/chat/completions", json={**body, **controls}), runtime


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
@pytest.mark.parametrize(
    "control",
    [
        lambda effort: {"reasoning_effort": effort},
        lambda effort: {"chat_template_kwargs": {"reasoning_effort": effort}},
    ],
)
def test_bundled_template_renders_reasoning_effort(effort, control):
    response, runtime = _post_effort(_bundled_template(), control(effort))
    assert response.status_code == 200
    assert f"Reasoning strength: {effort}." in runtime.prompts[0].text


@pytest.mark.parametrize(
    "controls",
    [
        {"reasoning_effort": "xhigh"},
        {"reasoning": {"effort": "xhigh"}},
        {"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        {"chat_template_kwargs": {"reasoning_strength": "xhigh"}},
        {"chat_template_kwargs": {"reasoning_strength": {"level": "low"}}},
        {"reasoning_effort": "max"},
    ],
)
@pytest.mark.parametrize("template", ["bundled", "commented", "effort"])
def test_xhigh_reasoning_effort_requires_opt_in(controls, template):
    from pathlib import Path

    from executorch.examples.models.muse_glimmer.serving import chat_template

    jinja = Path(chat_template.__file__).with_suffix(".jinja").read_text()
    template = {
        "bundled": _bundled_template,
        # Mentioning reasoning_effort in the template source is not an opt-in.
        "commented": lambda: _bundled_template(
            chat_template="{# reasoning_effort #}" + jinja
        ),
        "effort": _effort_template,
    }[template]()
    response, runtime = _post_effort(template, controls)
    assert response.status_code == 400
    assert response.json()["error"]["message"] == (
        "Muse reasoning effort must be one of low, medium, high"
    )
    assert not runtime.prompts


@pytest.mark.parametrize(
    "controls",
    [
        {},
        {"reasoning_effort": None},
        {"reasoning": {"effort": None}},
        {"chat_template_kwargs": {"reasoning_effort": None}},
        {"chat_template_kwargs": {"reasoning_strength": None}},
    ],
)
@pytest.mark.parametrize("template", ["bundled", "effort"])
def test_null_reasoning_effort_keeps_configured_default(controls, template):
    defaults = {"reasoning_effort": "low", "reasoning_strength": "low"}
    if template == "bundled":
        response, runtime = _post_effort(
            _bundled_template(default_template_kwargs=defaults), controls
        )
        expected = "Reasoning strength: low."
    else:
        response, runtime = _post_effort(
            _effort_template(default_template_kwargs=defaults), controls
        )
        expected = "low/low:Hi"
    assert response.status_code == 200
    assert expected in runtime.prompts[0].text


@pytest.mark.parametrize(
    "controls",
    [
        {"reasoning_effort": "xhigh"},
        {"reasoning": {"effort": "xhigh"}},
        {"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        {"chat_template_kwargs": {"reasoning_strength": "xhigh"}},
        {"reasoning_effort": "xhigh", "reasoning": {"effort": "xhigh"}},
    ],
)
def test_effort_template_receives_xhigh_under_both_names(controls):
    response, runtime = _post_effort(
        _effort_template(reasoning_efforts=("low", "medium", "high", "xhigh")),
        controls,
    )
    assert response.status_code == 200
    assert runtime.prompts[0].text.startswith("xhigh/xhigh:Hi")


@pytest.mark.parametrize(
    "controls",
    [
        {},
        {"reasoning": {"exclude": True}},
    ],
)
def test_effort_template_keeps_its_default_without_reasoning_effort(controls):
    response, runtime = _post_effort(_effort_template(), controls)
    assert response.status_code == 200
    assert runtime.prompts[0].text.startswith("unset/:Hi")


def test_effort_template_rejects_unknown_reasoning_effort():
    response, runtime = _post_effort(
        _effort_template(reasoning_efforts=("low", "medium", "high", "xhigh")),
        {"reasoning_effort": "max"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"] == (
        "Muse reasoning effort must be one of low, medium, high, xhigh"
    )
    assert not runtime.prompts


@pytest.mark.parametrize(
    "controls",
    [
        {"reasoning_effort": "low", "reasoning": {"effort": "high"}},
        {
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        {
            "reasoning": {"effort": "low"},
            "chat_template_kwargs": {"reasoning_strength": "high"},
        },
        {
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "reasoning_strength": "high",
            }
        },
    ],
)
def test_conflicting_reasoning_effort_controls_are_rejected(controls):
    response, runtime = _post_effort(_effort_template(), controls)
    assert response.status_code == 400
    assert (
        response.json()["error"]["message"] == "Conflicting reasoning effort controls"
    )
    assert not runtime.prompts


def test_bundled_template_accepts_tokenizer_without_embedded_template(monkeypatch):
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        MuseGlimmerChatTemplate,
    )
    from transformers import AutoTokenizer

    class Tokenizer:
        chat_template = None

    tokenizer = Tokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda _: tokenizer)
    template = MuseGlimmerChatTemplate("unused")
    assert template._hf is tokenizer
    assert "<atem:function_calls>" in tokenizer.chat_template


@pytest.mark.parametrize("role", [None, "system", "developer"])
@pytest.mark.parametrize("with_tools", [False, True])
def test_server_profile_in_first_system_block_only(role, with_tools):
    from executorch.examples.llm_server.python.protocol import ChatMessage

    profile = {
        "model_identity": "You are a museum guide.",
        "tool_use_instruction": "Check the exhibit catalog.",
    }
    template = _bundled_template(system_profile=profile, preserve_tool_names=True)
    messages = [ChatMessage(role="user", content="What is on display?")]
    if role:
        messages[:0] = [
            ChatMessage(role=role, content="Use short sentences."),
            ChatMessage(role="developer", content="Keep dates."),
        ]
    tools = (
        [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        if with_tools
        else []
    )
    text = template.render(messages, tools=tools)
    first, rest = text.split("<|eot|>", 1)
    assert first.startswith("<|start|>system<|message|>You are a museum guide.")
    assert "You are a helpful AI assistant." not in first
    if role:
        assert "You are a museum guide.\n\nUse short sentences." in first
        assert "Keep dates." in rest
    if with_tools:
        assert first.index(
            "</atem:function_calls>\n\nCheck the exhibit catalog."
        ) < first.index("# Valid recipients:")
    assert text.count(profile["model_identity"]) == 1
    assert text.count(profile["tool_use_instruction"]) == int(with_tools)


@pytest.mark.parametrize("preserve, wire", [(False, "lookup.lookup"), (True, "lookup")])
def test_external_template_keeps_muse_tool_naming(monkeypatch, preserve, wire):
    from executorch.examples.llm_server.python.protocol import ChatMessage
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        MuseGlimmerChatTemplate,
    )
    from jinja2 import Environment
    from transformers import AutoTokenizer

    class Tokenizer:
        chat_template = "from tokenizer"

        def apply_chat_template(self, messages, **kwargs):
            return (
                Environment()
                .from_string(self.chat_template)
                .render(messages=messages, **kwargs)
            )

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda _: Tokenizer())
    text = "{{ server_system_profile.model_identity }}:{{ tools[0].function.name }}:{{ messages[-1].content }}"
    template = MuseGlimmerChatTemplate(
        "unused",
        chat_template=text,
        preserve_tool_names=preserve,
        system_profile={"model_identity": "Catalog"},
    )
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    assert (
        template.render([ChatMessage(role="user", content="Hello")], tools=tools)
        == f"Catalog:{wire}:Hello"
    )
    assert (
        MuseGlimmerChatTemplate("unused", chat_template=None)._hf.chat_template
        == "from tokenizer"
    )


def test_server_profile_identity_with_empty_stripped_system_body():
    from executorch.examples.llm_server.python.protocol import ChatMessage

    template = _bundled_template(system_profile={"model_identity": "Museum guide."})
    rendered = template.render(
        [
            ChatMessage(role="system", content="Reasoning strength: high."),
            ChatMessage(role="user", content="Hi"),
        ],
        template_kwargs={"reasoning_strength": "low"},
    )
    first = rendered.split("<|eot|>", 1)[0]
    assert first.startswith(
        "<|start|>system<|message|>Museum guide.\n\nReasoning strength: low."
    )


def test_external_template_missing_bos_fails_preflight(monkeypatch):
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        MuseGlimmerChatTemplate,
    )
    from jinja2 import Environment
    from transformers import AutoTokenizer

    class Tokenizer:
        bos_token = "<|begin_of_text|>"

        def apply_chat_template(self, messages, **kwargs):
            return (
                Environment()
                .from_string(self.chat_template)
                .render(messages=messages, **kwargs)
            )

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda _: Tokenizer())
    template = MuseGlimmerChatTemplate(
        "unused",
        chat_template="no-bos:{{ messages[-1].content }}",
        strip_rendered_bos=True,
    )
    with pytest.raises(ValueError, match="strip prefix"):
        template.generation_preamble()


def test_muse_chat_template_allow_fallback_without_tokenizer():
    from executorch.examples.llm_server.python.protocol import ChatMessage
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        MuseGlimmerChatTemplate,
    )

    fallback = MuseGlimmerChatTemplate(allow_fallback=True)
    rendered = fallback.render([ChatMessage(role="user", content="hello")])
    assert "hello" in rendered
    with pytest.raises(ValueError, match="chat_template requires an HF tokenizer"):
        MuseGlimmerChatTemplate(allow_fallback=True, chat_template="custom")


def test_bundled_prompt_golden_without_hf_tokenizer():
    from pathlib import Path

    from executorch.examples.models.muse_glimmer.serving import chat_template
    from jinja2 import Environment

    template = Environment().from_string(
        Path(chat_template.__file__).with_suffix(".jinja").read_text()
    )
    prompt = template.render(
        messages=[
            {"role": "system", "content": "Be precise."},
            {"role": "developer", "content": "Keep details."},
            {"role": "user", "content": "Edit"},
            {
                "role": "assistant",
                "reasoning_content": "Think",
                "tool_calls": [
                    {
                        "id": "x",
                        "function": {"name": "edit.edit", "arguments": {"q": "hello"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "x", "content": "OK"},
        ],
        bos_token="<s>",
        add_generation_prompt=True,
    )
    assert prompt == (
        '<s><|start|>system<|message|>Be precise.\n\nReasoning strength: high.\n\n# Valid recipients: "self", "user".<|eot|>'
        "<|start|>system<|message|>Keep details.<|eot|>"
        "<|start|>user<|message|>Edit<|eot|>"
        "<|start|>assistant to=self<|message|>Think<|eom|>"
        "<|start|>assistant to=edit.edit<|message|>"
        '<atem:function_calls>\n<atem:invoke name="edit.edit">\n<atem:parameter name="q">hello</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
        '<|start|>tool edit.edit<|message|><tool_output name="edit.edit">\nOK\n</tool_output><|eot|><|start|>assistant'
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
def test_harmony_literals_survive_complete_tool_response(stream, split):
    values = [
        "  before to=self<|message|>after  ",
        "<|start|>assistant to=user<|message|>literal",
    ]
    raw = " to=self<|message|>Thinking.<|eom|>" + "<|eom|>".join(
        "<|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("content", value)])
        for value in values
    )
    client, _ = client_for(raw, split)
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"content": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    if stream:
        chunks = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        calls = [
            call
            for chunk in chunks
            for choice in chunk.get("choices", [])
            for call in choice["delta"].get("tool_calls", [])
        ]
        reasoning = "".join(
            choice["delta"].get("reasoning_content", "")
            for chunk in chunks
            for choice in chunk.get("choices", [])
        )
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    else:
        message = response.json()["choices"][0]["message"]
        calls, reasoning = message["tool_calls"], message["reasoning_content"]
    assert [
        json.loads(call["function"]["arguments"])["content"] for call in calls
    ] == values
    assert reasoning == "Thinking."


@pytest.mark.parametrize(
    "property_schema",
    [
        {"anyOf": [{"type": "string"}, {"type": "null"}]},
        {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        {"$ref": "#/$defs/string"},
    ],
)
def test_union_and_local_ref_preserve_numeric_strings(property_schema):
    schema = {
        "$defs": {"string": {"type": "string"}},
        "properties": {"content": property_schema},
    }
    calls = (
        AtemToolCallDetector()
        .detect_and_parse(
            _atem("edit", [("content", "123")]), {"edit": ToolSchema(schema)}
        )
        .calls
    )
    assert json.loads(calls[0].arguments) == {"content": "123"}


@pytest.mark.parametrize(
    "schema,args",
    [
        (
            {"properties": {"content": {"type": ["integer", "null"]}}},
            [("content", "1.5")],
        ),
        ({"properties": {"content": {"type": "array"}}}, [("content", "123")]),
        ({"required": ["content"]}, []),
        ({"properties": {}, "additionalProperties": False}, [("content", "text")]),
        ({"properties": {"content": {"enum": ["ok"]}}}, [("content", "bad")]),
        (
            {
                "properties": {
                    "content": {"type": "array", "items": {"type": "integer"}}
                }
            },
            [("content", '[1,"bad"]')],
        ),
        (
            {"properties": {"content": {"type": "object"}}},
            [("content", '{"nested":NaN}')],
        ),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_invalid_tool_output_is_an_error_not_a_successful_call(
    schema, args, stream, strict
):
    raw = _atem("edit.edit", args)
    client, serving = client_for(raw)
    response = client.post("/v1/chat/completions", json=request(schema, stream, strict))
    if stream:
        assert response.status_code == 200
        assert '"code": "invalid_tool_output"' in response.text
        assert '"finish_reason"' not in response.text
        assert '"tool_calls"' not in response.text
    else:
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_tool_output"
    assert not serving._transcript._turns


@pytest.mark.parametrize(
    "raw",
    [
        '<atem:function_calls><atem:invoke name="edit.edit"><atem:parameter name="content">unfinished',
        _atem("unknown", [("content", "123")]),
    ],
)
def test_malformed_and_unknown_calls_are_explicit_errors(raw):
    client, _ = client_for(raw)
    response = client.post("/v1/chat/completions", json=request({}))
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "invalid_tool_output"


@pytest.mark.parametrize(
    "schema",
    [
        {
            "$schema": "https://example.invalid/unsupported-dialect",  # @lint-ignore
        },
        {
            "properties": {
                "content": {
                    "$ref": "https://example.invalid/schema",  # @lint-ignore
                }
            }
        },
        {"properties": {"content": {"$ref": "#/$defs/missing"}}},
        {"properties": {"content": {"type": "not-a-type"}}},
    ],
)
def test_invalid_schemas_fail_before_generation(schema):
    client, serving = client_for("unused")
    response = client.post("/v1/chat/completions", json=request(schema))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert not serving._runtime.prompts


def test_strict_summary_tool_returns_schema_valid_arguments():
    schema = {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "required": ["content"],
        "additionalProperties": False,
    }
    client, _ = client_for(_atem("edit.edit", [("content", "retained facts")]))
    response = client.post("/v1/chat/completions", json=request(schema, strict=True))
    assert response.status_code == 200
    call = response.json()["choices"][0]["message"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"content": "retained facts"}


def test_recursive_schema_validates_nested_values_without_remote_resolution():
    schema = {
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "next": {"$ref": "#/$defs/node"},
                },
            }
        },
        "properties": {"content": {"$ref": "#/$defs/node"}},
    }
    tool = ToolSchema(schema)
    args = {"content": tool.coerce("content", '{"value":"a","next":{"value":"b"}}')}
    tool.validate("edit", args)
    with pytest.raises(ToolOutputError):
        tool.validate("edit", {"content": {"next": {"value": 1}}})


@pytest.mark.parametrize(
    "schema",
    [
        {"additionalProperties": {"type": "string"}},
        {"patternProperties": {"^content$": {"type": "string"}}},
        {
            "allOf": [
                {"properties": {"content": {"type": "string"}}},
                {"required": ["content"]},
            ]
        },
    ],
)
def test_composed_and_map_schemas_preserve_strings(schema):
    tool = ToolSchema(schema)
    args = {"content": tool.coerce("content", "123")}
    tool.validate("edit", args)
    assert args == {"content": "123"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("preserve", [False, True])
def test_tool_result_names_survive_token_replay(stream, preserve):
    import asyncio

    from executorch.examples.llm_server.python.protocol import (
        ChatCompletionRequest,
        ChatMessage,
    )
    from executorch.examples.models.muse_glimmer.tests.test_serve import _create_message

    wire = "read_file" if preserve else "read_file.read_file"
    serving, runtime = _glimmer_serving(
        [
            {"text": _atem(wire, []), "gen_ids": [777]},
            {"text": " to=user<|message|>Done"},
        ],
        template=_bundled_template(preserve_tool_names=preserve),
    )
    serving._tool_detector_cls = AtemToolCallDetector
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]

    async def scenario():
        user = ChatMessage(role="user", content="Read the file")
        first = await _create_message(
            serving,
            ChatCompletionRequest(
                messages=[user], tools=tools, session_id="s", stream=stream
            ),
        )
        assert first["tool_calls"][0]["function"]["name"] == "read_file"
        prompt_text = runtime.prompts[0].text
        example = (
            "example_function_name"
            if preserve
            else "example_tool_name.example_function_name"
        )
        assert (
            f'to={example}\n\n<atem:function_calls>\n<atem:invoke name="{example}">'
            in prompt_text
        )
        assert ("If the tool namespace" in prompt_text) is not preserve
        assert f'"name": "{wire}", "description":' in prompt_text
        recipients = '"read_file"' if preserve else '"read_file.*"'
        assert f'# Valid recipients: "self", {recipients}, "user".' in prompt_text
        call_id = first["tool_calls"][0]["id"]
        await _create_message(
            serving,
            ChatCompletionRequest(
                messages=[
                    user,
                    ChatMessage(**first),
                    ChatMessage(
                        role="tool", tool_call_id=call_id, content="FILE_RESULT"
                    ),
                ],
                tools=tools,
                session_id="s",
                stream=stream,
            ),
        )
        prompt = runtime.prompts[1]
        assert any(segment.get("ids") == [777] for segment in prompt.segments or [])
        text = "".join(segment.get("text", "") for segment in prompt.segments)
        assert f'<|start|>tool {wire}<|message|><tool_output name="{wire}">' in text
        assert f"<|start|>tool {call_id}" not in text

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("preserve", [False, True])
def test_tool_alias_fallback_skips_token_replay_for_consistent_names(stream, preserve):
    import asyncio

    from executorch.examples.llm_server.python.protocol import (
        ChatCompletionRequest,
        ChatMessage,
    )
    from executorch.examples.models.muse_glimmer.tests.test_serve import _create_message

    emitted = "lookup.lookup" if preserve else "lookup"
    expected = "lookup" if preserve else "lookup.lookup"
    serving, runtime = _glimmer_serving(
        [
            {"text": _atem(emitted, []), "gen_ids": [777]},
            {"text": " to=user<|message|>Done"},
        ],
        template=_bundled_template(preserve_tool_names=preserve),
    )
    serving._tool_detector_cls = AtemToolCallDetector
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    user = ChatMessage(role="user", content="Find it")

    async def scenario():
        first = await _create_message(
            serving,
            ChatCompletionRequest(
                messages=[user], tools=tools, session_id="s", stream=stream
            ),
        )
        assert first["tool_calls"][0]["function"]["name"] == "lookup"
        call_id = first["tool_calls"][0]["id"]
        await _create_message(
            serving,
            ChatCompletionRequest(
                messages=[
                    user,
                    ChatMessage(**first),
                    ChatMessage(role="tool", tool_call_id=call_id, content="FOUND"),
                ],
                tools=tools,
                session_id="s",
                stream=stream,
            ),
        )
        prompt = runtime.prompts[1]
        assert prompt.segments is None
        assert f'<atem:invoke name="{expected}">' in prompt.text
        assert (
            f'<|start|>tool {expected}<|message|><tool_output name="{expected}">'
            in prompt.text
        )

    asyncio.run(scenario())


def _bundled_template(*, preserve_tool_names=False, **kwargs):
    from unittest.mock import patch

    from executorch.examples.models.muse_glimmer.serving import chat_template
    from jinja2 import Environment

    env = Environment()
    # Transformers' tojson filter returns JSON text, not HTML-safe Markup.
    env.filters["tojson"] = json.dumps

    class Tokenizer:
        all_special_tokens = []
        eos_token = None

        def apply_chat_template(self, messages, **kwargs):
            return env.from_string(self.chat_template).render(
                messages=messages, bos_token="", **kwargs
            )

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()):
        return chat_template.MuseGlimmerChatTemplate(
            "fixture",
            preserve_tool_names=preserve_tool_names,
            assistant_header="<|start|>assistant",
            **kwargs,
        )


@pytest.mark.parametrize("name", ["self", "user", "commentary"])
def test_preserved_tool_name_cannot_be_a_reserved_recipient(name):
    from executorch.examples.llm_server.python.errors import APIError
    from executorch.examples.llm_server.python.protocol import ChatMessage
    from executorch.examples.llm_server.python.server import build_app
    from fastapi.testclient import TestClient

    template = _bundled_template(preserve_tool_names=True)
    tools = [{"type": "function", "function": {"name": name, "parameters": {}}}]
    with pytest.raises(APIError, match="reserved Muse recipient") as error:
        template.render([ChatMessage(role="user", content="Hello")], tools=tools)
    assert error.value.status == 400

    serving, runtime = _glimmer_serving([{"text": "never"}], template=template)
    serving._tool_detector_cls = AtemToolCallDetector
    client = TestClient(build_app(serving, serving._model_id))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": serving._model_id,
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": tools,
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_value"
    assert not runtime.prompts


def test_mixed_tool_names_remain_distinct_in_preserve_mode():
    from executorch.examples.llm_server.python.errors import APIError
    from executorch.examples.llm_server.python.protocol import ChatMessage
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        order_repeated_tool_results,
        resolve_tool_result_names,
    )

    template = _bundled_template(preserve_tool_names=True)
    tools = [
        {"type": "function", "function": {"name": n, "parameters": {}}}
        for n in ("lookup", "lookup.lookup")
    ]
    first = [ChatMessage(role="user", content="lookup is also plain text")]
    prompt = template.render(first, tools=tools)
    assert '# Valid recipients: "self", "lookup", "lookup.*", "user".' in prompt
    assert (
        "to=example_tool_name.example_function_name\n\n"
        '<atem:function_calls>\n<atem:invoke name="example_tool_name.example_function_name">'
        in prompt
    )
    assert "If the tool namespace is not specified" in prompt
    assert '"name": "lookup", "description":' in prompt
    assert '"name": "lookup.lookup", "description":' in prompt
    with pytest.raises(APIError, match="Ambiguous tool names"):
        _bundled_template().render(first, tools=tools)
    messages = resolve_tool_result_names(
        _tool_history(
            [("a", "lookup"), ("b", "lookup.lookup")], [("b", "B"), ("a", "A")]
        )
    )
    order_repeated_tool_results(messages, format_name=template.format_tool_name)
    assert [m.content for m in messages if m.role == "tool"] == ["B", "A"]
    text = template.render(messages, tools=tools)
    assert '<atem:invoke name="lookup">' in text
    assert '<atem:invoke name="lookup.lookup">' in text
    assert '<tool_output name="lookup.lookup">\nB\n</tool_output>' in text
    assert '<tool_output name="lookup">\nA\n</tool_output>' in text


def _tool_history(calls, results, between=(), split_calls=False):
    from executorch.examples.llm_server.python.protocol import (
        ChatMessage,
        FunctionCall,
        ToolCall,
    )

    assistants = [
        ChatMessage(
            role="assistant",
            tool_calls=[
                ToolCall(id=call_id, function=FunctionCall(name=name, arguments="{}"))
                for call_id, name in group
            ],
        )
        for group in ([[call] for call in calls] if split_calls else [calls])
    ]
    return [
        ChatMessage(role="user", content="Run the jobs"),
        *assistants,
        *between,
        *(
            ChatMessage(
                role="tool",
                tool_call_id=result[0],
                content=result[1],
                name=result[2] if len(result) > 2 else None,
            )
            for result in results
        ),
    ]


@pytest.mark.parametrize("split_calls", [False, True])
def test_repeated_tool_results_render_in_call_order(split_calls):
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        order_repeated_tool_results,
        resolve_tool_result_names,
    )

    template = _bundled_template()
    calls = [("call_alpha", "delegate"), ("call_beta", "delegate")]

    def render(results):
        messages = resolve_tool_result_names(
            _tool_history(calls, results, split_calls=split_calls)
        )
        order_repeated_tool_results(messages)
        return template.render(messages)

    completion_order = render([("call_beta", "B"), ("call_alpha", "A")])
    assert completion_order == render([("call_alpha", "A"), ("call_beta", "B")])
    assert completion_order != render([("call_alpha", "B"), ("call_beta", "A")])
    result = '<tool_output name="delegate.delegate">\n{}\n</tool_output>'
    assert completion_order.index(result.format("A")) < completion_order.index(
        result.format("B")
    )


@pytest.mark.parametrize("split_calls", [False, True])
@pytest.mark.parametrize(
    "calls,results,between,expected",
    [
        (
            [("a", "delegate"), ("b", "delegate")],
            [("a", "A"), ("b", "B")],
            (),
            ["A", "B"],
        ),
        (
            [("a", "delegate"), ("b", "lookup")],
            [("b", "B"), ("a", "A")],
            (),
            ["B", "A"],
        ),
        (
            [("a", "delegate"), ("b", "lookup"), ("c", "delegate")],
            [("c", "C"), ("b", "B"), ("a", "A")],
            (),
            ["A", "B", "C"],
        ),
        (
            [("a", "delegate"), ("b", "delegate")],
            [("b", "B"), ("compacted", "X"), ("a", "A")],
            (),
            ["A", "X", "B"],
        ),
        (
            [("a", "delegate"), ("b", "delegate")],
            [("b", "B1"), ("b", "B2"), ("a", "A")],
            (),
            ["B1", "B2", "A"],
        ),
        (
            [("a", "delegate"), ("b", "delegate")],
            [("b", "B", "other"), ("a", "A")],
            (),
            ["B", "A"],
        ),
        (
            [("a", "delegate"), ("b", "delegate")],
            [("b", "B"), ("a", "A")],
            ("user",),
            ["B", "A"],
        ),
        (
            [("a", "lookup"), ("b", "delegate"), ("c", "delegate")],
            [("c", "C"), ("b", "B"), ("a", "A", "delegate")],
            (),
            ["B", "C", "A"],
        ),
        (
            [("a", "delegate"), ("b", "delegate.delegate")],
            [("b", "B"), ("a", "A")],
            (),
            ["A", "B"],
        ),
        (
            [("a", "delegate"), ("b", "delegate")],
            [("b", "B", "delegate.delegate"), ("a", "A", "delegate.delegate")],
            (),
            ["A", "B"],
        ),
        (
            [("a", "delegate"), ("b", "delegate"), ("a", "delegate")],
            [("a", "A"), ("b", "B")],
            (),
            ["A", "B"],
        ),
        (
            [("a", ""), ("b", "")],
            [("b", "B"), ("a", "A")],
            (),
            ["B", "A"],
        ),
    ],
    ids=[
        "in-call-order",
        "different-functions",
        "mixed-functions",
        "unmatched-result-stays",
        "repeated-result-id",
        "explicit-other-name",
        "after-user-message",
        "mismatched-call-name",
        "equivalent-call-names",
        "wire-result-names",
        "repeated-call-id",
        "empty-names",
    ],
)
def test_only_ambiguous_tool_results_are_reordered(
    calls, results, between, expected, split_calls
):
    from executorch.examples.llm_server.python.protocol import ChatMessage
    from executorch.examples.models.muse_glimmer.serving.chat_template import (
        order_repeated_tool_results,
        resolve_tool_result_names,
    )

    between = [ChatMessage(role=role, content="interjection") for role in between]
    history = _tool_history(calls, results, between, split_calls)
    original = [m.model_dump() for m in history]
    messages = resolve_tool_result_names(history)
    non_tools = [(i, m) for i, m in enumerate(messages) if m.role != "tool"]
    order_repeated_tool_results(messages)
    assert [m.content for m in messages if m.role == "tool"] == expected
    assert all(messages[i] is m for i, m in non_tools)
    assert [m.model_dump() for m in history] == original


@pytest.mark.parametrize(
    "ids,commentary",
    [
        pytest.param([[701, 702]], False, id="grouped"),
        pytest.param([[701, 702], [801]], False, id="separate"),
        pytest.param([None, [801]], False, id="first-without-ids"),
        pytest.param([[701, 702], None], False, id="second-without-ids"),
        pytest.param([[701, 702], [801]], True, id="separate-with-commentary"),
    ],
)
def test_tool_replay_keeps_assistant_boundaries(ids, commentary):
    header = "<|start|>assistant"
    between = "<|eom|>" + header
    calls = [
        " to=edit.edit<|message|>" + _atem("edit.edit", [("q", q)]) for q in ("a", "b")
    ]
    if commentary:
        calls[0] = " to=user<|message|>Checking" + between + calls[0]
    turns = [between.join(calls)] if len(ids) == 1 else calls
    outputs = [{"text": turn, "gen_ids": tokens} for turn, tokens in zip(turns, ids)]
    answer = {"text": " to=user<|message|>Done"}
    serving, runtime = _glimmer_serving(
        [*outputs, answer, answer], template=_bundled_template()
    )
    serving._tool_detector_cls = AtemToolCallDetector
    client = TestClient(build_app(serving, "test-model"))
    body = request({"properties": {"q": {"type": "string"}}})

    def send(session):
        response = client.post(
            "/v1/chat/completions", json={**body, "session_id": session}
        )
        assert response.status_code == 200, response.text
        return response_message(response, False)

    results = []
    for _ in turns:
        message, finish = send("warm")
        assert finish == "tool_calls"
        body["messages"].append(message)
        for call in message["tool_calls"]:
            value = json.loads(call["function"]["arguments"])["q"]
            results.append(
                {"role": "tool", "tool_call_id": call["id"], "content": value.upper()}
            )
    body["messages"].extend(results)
    for session in ("warm", "cold"):
        message, finish = send(session)
        assert (message["content"], finish) == ("Done", "stop")

    prefix = runtime.prompts[0].text
    suffix = (
        "<|eot|>"
        + "".join(
            f'<|start|>tool edit.edit<|message|><tool_output name="edit.edit">\n{result}\n</tool_output><|eot|>'
            for result in ("A", "B")
        )
        + header
    )
    warm, cold = runtime.prompts[-2:]
    assert cold.text == prefix + between.join(calls) + suffix
    # Replace each *whole* opaque ID run with its canned output. Everything
    # else, including framing around a call with no IDs, must already match.
    assert [s["ids"] for s in warm.segments if "ids" in s] == [
        i for i in ids if i is not None
    ]
    decoded = {tuple(i): turn for i, turn in zip(ids, turns) if i is not None}
    assert (
        "".join(
            s["text"] if "text" in s else decoded[tuple(s["ids"])]
            for s in warm.segments
        )
        == cold.text
    )


@pytest.mark.parametrize("stream", [False, True])
def test_repeated_tool_results_keep_token_replay(stream):
    import asyncio

    from executorch.examples.llm_server.python.protocol import (
        ChatCompletionRequest,
        ChatMessage,
    )
    from executorch.examples.models.muse_glimmer.tests.test_serve import (
        _assemble,
        _benc,
        _create_message,
    )

    raw1 = (
        _atem("delegate.delegate", [("job", "alpha")])
        + "\n"
        + _atem("delegate.delegate", [("job", "beta")])
    )
    raw2 = " to=user<|message|>Done"
    serving, runtime = _glimmer_serving(
        [
            {"text": raw1, "gen_ids": _benc(raw1)},
            {"text": raw2, "gen_ids": _benc(raw2)},
            {"text": " to=user<|message|>Still done"},
        ],
        template=_bundled_template(),
    )
    serving._tool_detector_cls = AtemToolCallDetector
    tools = [
        {
            "type": "function",
            "function": {
                "name": "delegate",
                "parameters": {
                    "type": "object",
                    "properties": {"job": {"type": "string"}},
                },
            },
        }
    ]

    async def scenario():
        user = ChatMessage(role="user", content="Run both jobs")
        first = await _create_message(
            serving,
            ChatCompletionRequest(
                messages=[user], tools=tools, session_id="s", stream=stream
            ),
        )
        alpha, beta = (call["id"] for call in first["tool_calls"])
        history = [
            user,
            ChatMessage(**first),
            ChatMessage(role="tool", tool_call_id=beta, content="B"),
            ChatMessage(role="tool", tool_call_id=alpha, content="A"),
        ]
        second = await _create_message(
            serving,
            ChatCompletionRequest(
                messages=history,
                tools=tools,
                session_id="s",
                stream=stream,
            ),
        )
        prompt = runtime.prompts[1]
        assert [s["ids"] for s in prompt.segments or [] if "ids" in s] == [_benc(raw1)]
        text = "".join(segment.get("text", "") for segment in prompt.segments)
        result = '<tool_output name="delegate.delegate">\n{}\n</tool_output>'
        assert text.index(result.format("A")) < text.index(result.format("B"))
        await _create_message(
            serving,
            ChatCompletionRequest(
                messages=[
                    *history,
                    ChatMessage(**second),
                    ChatMessage(role="user", content="And?"),
                ],
                tools=tools,
                session_id="s",
                stream=stream,
            ),
        )
        third_prompt = runtime.prompts[2]
        assert [s["ids"] for s in third_prompt.segments or [] if "ids" in s] == [
            _benc(raw1),
            _benc(raw2),
        ]
        resident = _assemble(prompt) + _benc(raw2)
        assert _assemble(third_prompt)[: len(resident)] == resident

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("keyword", ["oneOf", "anyOf", "if", "dependentSchemas"])
def test_schema_coercion_respects_whole_object_constraints(stream, keyword):
    number = {
        "properties": {"kind": {"const": "number"}, "content": {"type": "integer"}}
    }
    string = {"properties": {"kind": {"const": "text"}, "content": {"type": "string"}}}
    if keyword in ("oneOf", "anyOf"):
        schema = {keyword: [number, string]}
        kind, expected = "number", 123
    elif keyword == "if":
        schema = {
            "if": {"properties": {"kind": {"const": "text"}}},
            "then": string,
            "else": number,
        }
        kind, expected = "text", "123"
    else:
        schema = {"dependentSchemas": {"kind": string}}
        kind, expected = "text", "123"
    raw = _atem("edit.edit", [("kind", kind), ("content", "123")])
    client, _ = client_for(raw)
    response = client.post(
        "/v1/chat/completions", json=request(schema, stream, strict=True)
    )
    assert response.status_code == 200
    if stream:
        chunks = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert not any("error" in chunk for chunk in chunks)
        calls = [
            call
            for chunk in chunks
            for choice in chunk.get("choices", [])
            for call in choice["delta"].get("tool_calls", [])
        ]
    else:
        calls = response.json()["choices"][0]["message"]["tool_calls"]
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "kind": kind,
        "content": expected,
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("constraint", [{"enum": ["ok"]}, {"pattern": "^ok$"}])
@pytest.mark.parametrize("conditional", [False, True])
def test_invalid_literal_string_is_not_unquoted_to_satisfy_schema(
    stream, constraint, conditional
):
    client, _ = client_for(_atem("edit.edit", [("content", '"ok"')]))
    schema = {"properties": {"content": {"type": "string", **constraint}}}
    if conditional:
        schema = {"if": {"required": ["content"]}, "then": schema}
    response = client.post(
        "/v1/chat/completions", json=request(schema, stream, strict=True)
    )
    if stream:
        assert '"invalid_tool_output"' in response.text
        assert '"tool_calls"' not in response.text
    else:
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_tool_output"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
@pytest.mark.parametrize("example_first", [False, True])
@pytest.mark.parametrize("fence", ["none", "balanced", "unclosed"])
def test_mixed_recipient_examples_never_become_calls(
    stream, split, example_first, fence
):
    example = _atem("edit.edit", [("q", "EXAMPLE")])
    if fence != "none":
        example = "```xml\n" + example
        if fence == "balanced":
            example += "\n```"
    user = "<|start|>assistant to=user<|message|>Example:\n" + example + "<|eom|>"
    real = (
        "<|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("q", "REAL")])
        + "<|eom|>"
    )
    raw = user + real if example_first else real + user
    client, _ = client_for(raw, split)
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    if example_first and fence == "unclosed":
        assert finish == "stop"
        assert not message.get("tool_calls")
        assert "REAL" in message["content"]
        return
    assert finish == "tool_calls"
    assert [
        json.loads(call["function"]["arguments"]) for call in message["tool_calls"]
    ] == [{"q": "REAL"}]
    assert "EXAMPLE" in message["content"]


_BARE_INVOKE_AND_PROSE = '<atem:invoke name="edit.edit"></atem:invoke>\nEditing now.\n'


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
@pytest.mark.parametrize(
    "first,stop,content",
    [
        (_BARE_INVOKE_AND_PROSE, "\n\n", "Editing now."),
        (_BARE_INVOKE_AND_PROSE, "ction_calls>", "Editing now."),
        (_atem("edit.edit", [("q", "complete")]) + "\n", "\n\n", ""),
    ],
    ids=["bare-then-parameter", "bare-then-opener", "wrapped-pair"],
)
def test_request_stop_inside_tool_output_suppresses_entire_call_set(
    stream, reasoning, split, first, stop, content
):
    raw = first + _atem("edit.edit", [("q", "before\n\nafter")])
    client, serving = client_for(raw, split)
    serving._runtime._outputs[0].update(gen_ids=[1, 2, 3], matched_stop="")
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body.update(stop=stop, session_id="stopped", reasoning={"exclude": not reasoning})
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert not message.get("tool_calls")
    assert (message.get("content") or "") == content
    assert serving._transcript._turns["stopped"][0]["ids"] is None


def _reference_dag(depth):
    definitions = {"n0": {"properties": {"q": {"type": "string"}}}}
    for index in range(1, depth + 1):
        definitions[f"n{index}"] = {"allOf": [{"$ref": f"#/$defs/n{index - 1}"}] * 2}
    return {"$defs": definitions, "$ref": f"#/$defs/n{depth}"}


def test_exponential_reference_expansion_rejected_before_coercion_or_generation(
    monkeypatch,
):
    def unexpected(*args):
        pytest.fail(
            "reference expansion must be bounded before recursive coercion analysis"
        )

    monkeypatch.setattr(ToolSchema, "_variant_count", unexpected)
    client, serving = client_for(_atem("edit.edit", [("q", "hello")]))
    response = client.post("/v1/chat/completions", json=request(_reference_dag(40)))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert "expanded schema nodes" in response.json()["error"]["message"]
    assert not serving._runtime.prompts


def test_bounded_shared_reference_schema_still_validates():
    schema = ToolSchema(_reference_dag(4))
    assert schema.coerce_arguments("edit", {"q": "123"}) == {"q": "123"}


@pytest.mark.parametrize("stream", [False, True])
def test_excessive_coercion_work_fails_before_generation(stream):
    schema = {
        "allOf": [
            {
                "anyOf": [
                    {"properties": {f"q{i}": {"const": value}}} for value in ("a", "b")
                ]
            }
            for i in range(9)
        ]
    }
    client, serving = client_for(_atem("edit.edit", [("q0", "a")]))
    response = client.post("/v1/chat/completions", json=request(schema, stream))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert "coercion work" in response.json()["error"]["message"]
    assert not serving._runtime.prompts


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cutoff", ["length", "request-stop", "native-stop"])
@pytest.mark.parametrize(
    "block",
    [
        '<atem:function_calls><atem:invoke name="edit.edit"></atem:function_calls>',
        "<atem:function_calls></atem:function_calls>",
        _atem("edit.edit", [("q", "ok")]).replace(
            "</atem:function_calls>", '<atem:parameter name="q"></atem:function_calls>'
        ),
    ],
)
def test_closed_malformed_tool_blocks_remain_errors_after_cutoff(stream, cutoff, block):
    client, serving = client_for(block + "\nTrailing prose STOP tail")
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    if cutoff == "length":
        serving._runtime._outputs[0]["finish_reason"] = "length"
    else:
        body["stop"] = "STOP"
        if cutoff == "native-stop":
            serving._runtime._outputs[0].update(
                text=block + "\nTrailing prose ", matched_stop="STOP"
            )
    response = client.post("/v1/chat/completions", json=body)
    if stream:
        assert '"invalid_tool_output"' in response.text
        assert '"tool_calls"' not in response.text
        assert '"finish_reason"' not in response.text
    else:
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_tool_output"


@pytest.mark.parametrize("role", ["system", "developer"])
@pytest.mark.parametrize("metadata", ["Reasoning strength", "Reasoning effort"])
@pytest.mark.parametrize("explicit", [False, True])
def test_developer_and_system_metadata_share_one_reasoning_control(
    role, metadata, explicit
):
    from pathlib import Path

    from executorch.examples.models.muse_glimmer.serving import chat_template
    from jinja2 import Environment

    template = Environment().from_string(
        Path(chat_template.__file__).with_suffix(".jinja").read_text()
    )
    prose = "Keep your reasoning effort brief."
    kwargs = {"reasoning_strength": "high"} if explicit else {}
    prompt = template.render(
        messages=[
            {"role": role, "content": prose + "\n" + metadata + ": low."},
            {"role": "user", "content": "hi"},
        ],
        tools=[{"function": {"name": "edit.edit"}}],
        add_generation_prompt=True,
        bos_token="<s>",
        **kwargs,
    )
    assert prompt.count("<|start|>system<|message|>") == 1
    assert prose in prompt
    assert prompt.count("Reasoning strength:") == 1
    assert "Reasoning strength: " + ("high." if explicit else "low.") in prompt
    assert "Reasoning effort:" not in prompt
    assert prompt.count("// Function schemas") == 1
    assert prompt.count("# Valid recipients:") == 1


@pytest.mark.parametrize(
    "kind,raw,expected",
    [
        ("integer", "+5", 5),
        ("integer", "007", 7),
        ("number", ".5", 0.5),
        ("number", "5.", 5.0),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_declared_numeric_spellings_remain_compatible(kind, raw, expected, stream):
    client, _ = client_for(_atem("edit.edit", [("q", raw)]))
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": kind}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "q": expected
    }
    assert ToolSchema({"properties": {"q": {"type": "string"}}}).coerce_arguments(
        "edit", {"q": raw}
    ) == {"q": raw}


@pytest.mark.parametrize("stream", [False, True])
def test_null_parameters_are_normalized_before_schema_compilation(stream):
    client, _ = client_for(_atem("edit.edit", []))
    response = client.post("/v1/chat/completions", json=request(None, stream))
    assert response.status_code == 200
    message, _ = response_message(response, stream)
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {}


@pytest.mark.parametrize(
    "system",
    [
        "Explain how reasoning strength changes answers.",
        "Reasoning strength: high.",
        "Use high reasoning effort for proofs",
    ],
)
def test_explicit_reasoning_effort_survives_system_prose(system):
    from pathlib import Path

    from executorch.examples.models.muse_glimmer.serving import chat_template
    from jinja2 import Environment

    template = Environment().from_string(
        Path(chat_template.__file__).with_suffix(".jinja").read_text()
    )
    prompt = template.render(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "hi"},
        ],
        reasoning_strength="low",
        add_generation_prompt=True,
        bos_token="<s>",
    )
    assert "Reasoning strength: low." in prompt
    assert "Reasoning strength: high." not in prompt
    if system.startswith("Explain"):
        assert system in prompt


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("matched_stop", [None, "", "<|eot|>", "\n\n"])
def test_native_stop_metadata_distinguishes_truncation_from_malformed_eos(
    stream, matched_stop
):
    raw = '<atem:function_calls><atem:invoke name="edit.edit"><atem:parameter name="q">unfinished'
    client, serving = client_for(raw)
    serving._runtime._outputs[0]["matched_stop"] = matched_stop
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body["stop"] = "\n\n"
    response = client.post("/v1/chat/completions", json=body)
    if matched_stop in (None, "\n\n"):
        assert response.status_code == 200
        message, finish = response_message(response, stream)
        assert finish == "stop"
        assert not message.get("tool_calls")
    elif stream:
        assert '"invalid_tool_output"' in response.text
    else:
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_tool_output"


def test_compiled_schemas_are_not_copied_with_request_normalization(monkeypatch):
    def unexpected(*args):
        pytest.fail("compiled schemas must not be deep-copied with request data")

    monkeypatch.setattr(ToolSchema, "__deepcopy__", unexpected, raising=False)
    client, _ = client_for(_atem("edit.edit", [("q", "hello")]))
    response = client.post(
        "/v1/chat/completions", json=request({"properties": {"q": {"type": "string"}}})
    )
    assert response.status_code == 200


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"q": {"type": "string", "required": True}}},
        {"$schema": "http://json-schema.org/draft-04/schema#"},
        {"$schema": "http://json-schema.org/draft-06/schema#"},
        {"$schema": "https://example.invalid/unknown-draft"},  # @lint-ignore
    ],
)
def test_invalid_active_schemas_fail_before_generation_regardless_of_strict(
    schema, strict
):
    client, serving = client_for(" to=user<|message|>No tool needed")
    response = client.post("/v1/chat/completions", json=request(schema, strict=strict))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert not serving._runtime.prompts


def test_packaged_chat_template_starts_outside_source_tree(tmp_path, monkeypatch):
    import importlib.util
    import tomllib
    from pathlib import Path
    from types import SimpleNamespace

    from setuptools import Distribution
    from setuptools.command.build_py import build_py

    root = Path(__file__).resolve().parents[4]
    config = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    package = "executorch.examples.models.muse_glimmer.serving"
    monkeypatch.chdir(tmp_path)
    distribution = Distribution(
        {
            "packages": [package],
            "package_dir": {
                name: str(root / path) for name, path in config["package-dir"].items()
            },
            "package_data": config["package-data"],
        }
    )
    distribution.script_name = "setup.py"
    build = build_py(distribution)
    build.build_lib = str(tmp_path / "installed")
    build.ensure_finalized()
    build.run()
    installed = Path(build.build_lib) / package.replace(".", "/") / "chat_template.py"
    spec = importlib.util.spec_from_file_location(
        package + "._installed_template", installed
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = SimpleNamespace(chat_template=None)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: tokenizer
    )
    module.MuseGlimmerChatTemplate("unused")
    assert "<atem:function_calls>" in tokenizer.chat_template


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("valid", [False, True])
def test_bounded_alternatives_report_argument_errors_not_work_limits(stream, valid):
    schema = {
        "allOf": [
            {"anyOf": [{"properties": {f"q{i}": {"const": v}}} for v in ("a", "b")]}
            for i in range(4)
        ]
    }
    raw = _atem("edit.edit", [(f"q{i}", "b" if valid else "x") for i in range(4)])
    client, _ = client_for(raw)
    response = client.post("/v1/chat/completions", json=request(schema, stream))
    if valid:
        assert response.status_code == 200
        message, finish = response_message(response, stream)
        assert finish == "tool_calls"
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
            f"q{i}": "b" for i in range(4)
        }
    else:
        assert "arguments violate" in response.text
        assert "budget" not in response.text
        assert '"tool_calls"' not in response.text
        assert response.status_code == (200 if stream else 502)


def test_nested_argument_validation_is_charged_before_validator_runs(monkeypatch):
    schema = ToolSchema(
        {"properties": {"q": {"type": "array", "items": {"type": "string"}}}}
    )

    def unexpected(*args, **kwargs):
        pytest.fail("oversized nested output must exhaust the budget before validation")

    monkeypatch.setattr(type(schema.validator), "iter_errors", unexpected)
    with pytest.raises(ToolOutputError, match="traversal budget"):
        schema.validate("edit", {"q": ["ok"] * 70000})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("separate_blocks", [False, True])
def test_tool_output_budget_is_shared_across_invocations(stream, separate_blocks):
    schema = {"properties": {"q": {"type": "array", "items": {"type": "string"}}}}
    one = _atem("edit.edit", [("q", json.dumps(["ok"] * 9000))])
    client, _ = client_for(one, split=10000)
    response = client.post("/v1/chat/completions", json=request(schema, stream))
    assert response.status_code == 200
    assert response_message(response, stream)[1] == "tool_calls"
    raw = "\n".join([one] * 4)
    if not separate_blocks:
        raw = raw.replace("</atem:function_calls>\n<atem:function_calls>", "")
    client, _ = client_for(raw, split=10000)
    response = client.post("/v1/chat/completions", json=request(schema, stream))
    assert response.status_code == (200 if stream else 502)
    assert "traversal budget" in response.text
    assert '"invalid_tool_output"' in response.text
    assert '"tool_calls"' not in response.text


def test_schema_work_estimate_does_not_execute_parameter_patterns(monkeypatch):
    from executorch.examples.models.muse_glimmer.serving.tool_parsers import schema

    def unexpected(*args, **kwargs):
        pytest.fail(
            "preflight must count every pattern without executing regex searches"
        )

    monkeypatch.setattr(schema.re, "search", unexpected)
    ToolSchema(
        {
            "properties": {"q": {"type": "string"}},
            "patternProperties": {"^q$": {"type": "string"}},
        }
    )
