# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Acceptance cases from the serving review, using the actual HTTP adapter."""

import json
import subprocess
import sys

import pytest

pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")

from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (  # noqa: E402
    ToolOutputBudget,
    ToolOutputError,
    ToolSchema,
)
from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (  # noqa: E402
    _atem,
    _EOM,
    _MESSAGE,
    _START,
)
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (  # noqa: E402
    client_for,
    request,
    response_message,
)
from pydantic import create_model  # noqa: E402


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("shape", ["flat", "nested", "pydantic"])
def test_realistic_tool_schemas_are_accepted(shape, stream):
    if shape == "flat":
        schema = {"properties": {f"q{i}": {"type": "string"} for i in range(100)}}
        arguments = {"q99": "ok"}
    elif shape == "nested":
        schema = {
            "properties": {
                f"obj{i}": {
                    "type": "object",
                    "properties": {f"q{i}_{j}": {"type": "string"} for j in range(8)},
                }
                for i in range(8)
            }
        }
        arguments = {"obj7": {"q7_7": "ok"}}
    else:
        schema = create_model(
            "Tool", **{f"q{i}": (str | None, None) for i in range(50)}
        ).model_json_schema()
        arguments = {"q49": "ok"}
    raw = _atem(
        "edit.edit",
        [(k, v if isinstance(v, str) else json.dumps(v)) for k, v in arguments.items()],
    )
    client, _ = client_for(raw)
    response = client.post("/v1/chat/completions", json=request(schema, stream))
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == arguments


@pytest.mark.parametrize("stream", [False, True])
def test_eight_valid_calls_with_composed_properties(stream):
    schema = {
        "properties": {
            f"q{i}": {
                "allOf": [
                    {"type": "string"},
                    {"minLength": 0},
                    {"maxLength": 8},
                    {"pattern": ".*"},
                ]
            }
            for i in range(20)
        }
    }
    arguments = {f"q{i}": "ok" for i in range(20)}
    client, _ = client_for("\n".join([_atem("edit.edit", list(arguments.items()))] * 8))
    response = client.post("/v1/chat/completions", json=request(schema, stream))
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert len(message["tool_calls"]) == 8
    assert all(
        json.loads(call["function"]["arguments"]) == arguments
        for call in message["tool_calls"]
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("terminator", ["", "<|eom|>", "<|eot|>"])
def test_bare_invocation_is_complete(stream, terminator):
    raw = (
        ' to=edit.edit<|message|><atem:invoke name="edit.edit"><atem:parameter name="q">ok</atem:parameter></atem:invoke>'
        + terminator
    )
    client, _ = client_for(raw)
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"q": "ok"}
    assert not message.get("content")


@pytest.mark.parametrize(
    "draft",
    [
        "http://json-schema.org/draft-07/schema#",
        "https://json-schema.org/draft/2019-09/schema",
        "https://json-schema.org/draft/2020-12/schema",
    ],
)
def test_all_regex_validation_paths_have_a_deadline(draft):
    code = """
from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import ToolSchema, ToolOutputError
import sys
pattern = "^(a|a)*$"
value = "a" * 100 + "b"
for schema, args in [
    ({"properties": {"q": {"pattern": pattern}}}, {"q": value}),
    ({"patternProperties": {pattern: True}}, {value: "ok"}),
    ({"patternProperties": {pattern: True}, "additionalProperties": False}, {value: "ok"}),
    ({"allOf": [{"patternProperties": {pattern: True}}], "unevaluatedProperties": False}, {value: "ok"}),
]:
    tool = ToolSchema({"$schema": sys.argv[1], **schema})
    try:
        tool.validate("edit", args)
    except ToolOutputError as error:
        assert "regex validation" in str(error), error
    else:
        raise AssertionError("regex deadline was not enforced")
"""
    result = subprocess.run(
        [sys.executable, "-c", code, draft], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


def test_scalar_projection_uses_regex_deadline():
    budget = ToolOutputBudget()
    budget.regex_seconds = 0
    schema = ToolSchema({"properties": {"q": {"type": "string", "pattern": "x"}}})
    with pytest.raises(ToolOutputError, match="regex validation"):
        schema.coerce_arguments("edit", {"q": "x"}, budget=budget)


@pytest.mark.parametrize("stream", [False, True])
def test_overlapping_native_stop_is_request_cutoff(stream):
    client, serving = client_for(
        '<atem:function_calls><atem:invoke name="edit.edit">unfinished'
    )
    serving._runtime._outputs[0]["matched_stop"] = "<|eom|>"
    body = request({}, stream)
    body["stop"] = "<|"
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert not message.get("tool_calls")


def test_schema_work_is_bounded_across_all_tools():
    client, serving = client_for("ok")
    body = request({})
    schema = {"properties": {f"q{i}": {"type": "string"} for i in range(100)}}
    body["tools"] = [
        {"type": "function", "function": {"name": f"f{i}", "parameters": schema}}
        for i in range(100)
    ]
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_tool_schema"
    assert not serving._runtime.prompts


@pytest.mark.parametrize("stream", [False, True])
def test_closed_malformed_bare_invocation_is_not_hidden_by_cutoff(stream):
    raw = '<atem:invoke bad="edit.edit"></atem:invoke>'
    client, serving = client_for(raw)
    serving._runtime._outputs[0]["finish_reason"] = "length"
    response = client.post("/v1/chat/completions", json=request({}, stream))
    assert response.status_code == (200 if stream else 502)
    assert '"invalid_tool_output"' in response.text
    assert '"tool_calls"' not in response.text


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize(
    "mixed", [False, True], ids=["orphan-only", "after-valid-call"]
)
@pytest.mark.parametrize(
    "orphan",
    [
        '<atem:parameter name="q">orphan</atem:parameter>\n'
        "</atem:invoke></atem:function_calls>",
        "</atem:invoke>",
    ],
    ids=["parameter-tail", "lone-close"],
)
@pytest.mark.parametrize("cutoff", ["stop", "length", "matched-stop", "legacy-stop"])
def test_declared_tool_orphan_rejects_whole_turn(stream, mixed, orphan, cutoff):
    _assert_orphan_rejected(stream, mixed, orphan, cutoff)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("cutoff", ["stop", "length", "matched-stop", "legacy-stop"])
@pytest.mark.parametrize("orphan", ["<atem:par", "</atem:invo"])
def test_partial_orphan_after_valid_call_rejects_whole_turn(stream, cutoff, orphan):
    _assert_orphan_rejected(stream, True, orphan, cutoff)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("terminator", ["<|eom|>", "<|eot|>"])
def test_partial_orphan_before_message_end_rejects_whole_turn(
    stream, finish, terminator
):
    orphan = "</atem:invo \n" + terminator + " to=user" + _MESSAGE + "Done"
    _assert_orphan_rejected(stream, True, orphan, finish)


def _assert_orphan_rejected(stream, mixed, orphan, cutoff):
    header = " to=edit.edit<|message|>"
    raw = header + orphan
    if mixed:
        raw = (
            header
            + _atem("edit.edit", [("q", "ok")])
            + "<|eom|><|start|>assistant"
            + raw
        )
    _assert_invalid_tool_turn(raw, stream, cutoff=cutoff)


_BARE_EDIT = '<atem:invoke name="edit.edit"></atem:invoke>'


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize(
    "tool_bodies",
    [
        ("<atem:function_calls>", _BARE_EDIT + "</atem:function_calls>"),
        ("<atem:function_calls>" + _BARE_EDIT, "Continued.\n</atem:function_calls>"),
        (_BARE_EDIT + "</atem:invoke>",),
        (_atem("edit.edit", []) + '<atem:parameter name="q">extra</atem:parameter>',),
    ],
    ids=[
        "cross-message",
        "cross-message-prose",
        "bare-then-orphan",
        "wrapped-then-orphan",
    ],
)
def test_invalid_tool_message_boundaries_reject_whole_turn(stream, tool_bodies):
    reasoning = "Checking."
    messages = [("self", reasoning), ("user", "Working on it.")]
    messages.extend(("edit.edit", body) for body in tool_bodies)
    boundary = _EOM + _START + "assistant"
    raw = boundary.join(
        f" to={recipient}{_MESSAGE}{body}" for recipient, body in messages
    )
    _assert_invalid_tool_turn(
        raw, stream, split=32, safe_reasoning=reasoning, safe_content="Working on it."
    )


def _assert_invalid_tool_turn(
    raw, stream, *, cutoff="stop", split=1, safe_reasoning="", safe_content=""
):
    if cutoff == "matched-stop":
        raw += "STOP"
    client, serving = client_for(raw, split=split)
    output = serving._runtime._outputs[0]
    output["gen_ids"] = [41, 42]
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body["session_id"] = "orphan"
    if cutoff == "length":
        output["finish_reason"] = "length"
    elif cutoff in ("matched-stop", "legacy-stop"):
        body["stop"] = "STOP"
        if cutoff == "matched-stop":
            output.update(matched_stop="", finish_reason="length")
    response = client.post("/v1/chat/completions", json=body)

    if stream:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = [
            line[6:] for line in response.iter_lines() if line.startswith("data: ")
        ]
        assert frames.pop() == "[DONE]"
        chunks = [json.loads(frame) for frame in frames]
        error = chunks.pop()
        reasoning = content = ""
        for chunk in chunks:
            for choice in chunk["choices"]:
                assert choice.get("finish_reason") is None
                delta = choice["delta"]
                assert not delta.get("tool_calls"), choice
                content += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
        assert safe_content.startswith(content), content
        assert safe_reasoning.startswith(reasoning), reasoning
    else:
        assert response.status_code == 502
        error = response.json()

    assert error["error"]["code"] == "invalid_tool_output"
    assert "choices" not in error
    assert "atem:" not in response.text
    assert not serving._transcript._turns.get("orphan")


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("finish", ["length", "stop"])
@pytest.mark.parametrize("name", ["edit", "edit.edit"])
def test_opened_tool_parameter_cutoff_is_not_an_orphan(stream, finish, name):
    raw = (
        f"<|start|>assistant to={name}<|message|><atem:function_calls>\n"
        f'<atem:invoke name="{name}">\n<atem:parameter name="q">unfinished'
    )
    client, serving = client_for(raw)
    output = serving._runtime._outputs[0]
    output.update(gen_ids=[41, 42], finish_reason=finish)
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body["session_id"] = "opened"
    if finish == "stop":
        body["stop"] = output["matched_stop"] = "STOP"
    response = client.post("/v1/chat/completions", json=body)

    assert response.status_code == 200
    message, actual_finish = response_message(response, stream)
    assert actual_finish == finish
    assert not message.get("tool_calls")
    assert not message.get("content")
    assert not message.get("reasoning_content")
    assert serving._transcript._turns["opened"][0]["ids"] is None


def test_detector_subclass_receives_cutoff_context():
    from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (
        AtemToolCallDetector,
    )

    class Detector(AtemToolCallDetector):
        pass

    client, serving = client_for('<atem:function_calls><atem:invoke name="edit.edit">')
    serving._tool_detector_cls = Detector
    serving._runtime._outputs[0]["finish_reason"] = "length"
    response = client.post("/v1/chat/completions", json=request({}))
    assert response.status_code == 200
    assert response.json()["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("with_call", [False, True])
@pytest.mark.parametrize("emitted", ["Plan A\nPlan B", "Plan A\nPlan"])
def test_reasoning_spacing_keeps_answer_and_disables_token_replay(
    emitted, with_call, caplog
):
    from executorch.examples.llm_server.python.protocol import DeltaMessage
    from executorch.examples.llm_server.python.serving_chat import ToolStreamingParser
    from executorch.examples.models.muse_glimmer.serving.framing import (
        ASSISTANT_HEADER,
        CONTROLS,
    )

    class Parser(ToolStreamingParser):
        def feed(self, text):
            return [DeltaMessage(reasoning_content=emitted)]

        def finish(self):
            return []

    _, message, _, _, _, eom, _ = CONTROLS
    ending = (
        " to=edit.edit" + message + _atem("edit.edit", [])
        if with_call
        else " to=user" + message + "42"
    )
    client, serving = client_for(
        " to=self" + message + "Plan A\n\nPlan B" + eom + ASSISTANT_HEADER + ending,
        split=10000,
    )
    serving._tool_reasoning_parser_factory = Parser
    serving._runtime._outputs[0]["gen_ids"] = [1, 2, 3]
    body = dict(request({}, True), session_id="spacing")
    result, finish = response_message(
        client.post("/v1/chat/completions", json=body), True
    )
    assert result["reasoning_content"] == "Plan A\nPlan B"
    assert result["content"] == ("" if with_call else "42")
    assert [c["function"]["name"] for c in result["tool_calls"]] == (
        ["edit"] if with_call else []
    )
    assert finish == ("tool_calls" if with_call else "stop")
    recorded = serving._transcript._turns["spacing"][0]
    assert recorded["ids"] is None
    assert recorded["reasoning_fp"] == serving._transcript._reasoning_fingerprint(
        result["reasoning_content"]
    )
    assert "whitespace" in caplog.text


@pytest.mark.parametrize(
    "field,emitted,expected",
    [
        ("content", "different", "answer"),
        ("content", "Plan A", "Plan\nA"),
        ("reasoning_content", "different", "reason"),
        ("reasoning_content", "no where", "nowhere"),
        ("reasoning_content", "nowhere", "no where"),
    ],
)
def test_stream_disagreement_fails_without_recording_the_turn(field, emitted, expected):
    from executorch.examples.llm_server.python.protocol import DeltaMessage
    from executorch.examples.llm_server.python.serving_chat import ToolStreamingParser

    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    class Parser(ToolStreamingParser):
        def feed(self, text):
            return [DeltaMessage(**{field: emitted})]

        def finish(self):
            return []

    recipient = "self" if field == "reasoning_content" else "user"
    client, serving = client_for(f" to={recipient}{CONTROLS[1]}{expected}", split=10000)
    serving._tool_reasoning_parser_factory = Parser
    serving._runtime._outputs[0]["gen_ids"] = [1, 2, 3]
    body = request({}, True)
    body["session_id"] = "disagreement"
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200  # SSE headers were already sent.
    records = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert records[-1] == "[DONE]"
    events = [json.loads(record) for record in records[:-1]]
    assert events[-1]["error"]["code"] == "stream_parse_error"
    choices = [choice for event in events for choice in event.get("choices", [])]
    assert any(choice["delta"].get(field) == emitted for choice in choices)
    assert not any(choice.get("finish_reason") for choice in choices)
    assert not serving._transcript._turns


@pytest.mark.parametrize(
    "parts,expected",
    [
        (
            [" to=self<|message|>Thinking", "<|eom|>", " to=user", "<|message|>HALT"],
            "Thinking",
        ),
        ([" to=self<|message|>Think<", "|eom|> to=user<|message|>HALT"], "Think"),
        ([" to=self<|message|>ThinkX", "YZ<|eom|> to=user<|message|>HALT"], "Think"),
    ],
    ids=["held-header", "held-marker", "held-worker-stop"],
)
def test_tool_stop_is_not_parser_eof(parts, expected):
    import asyncio

    from executorch.examples.models.muse_glimmer.tests.test_client_contracts import (
        _streamed_text,
        _timed_tool_stream,
    )

    _, serving = client_for("")
    serving._stops = ["<|eot|>", "XYZ"]
    parts[-1] += "<|eom|> to=self<|message|>too late"
    events = asyncio.run(_timed_tool_stream(serving, parts, stop="HALT"))
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"
    assert _streamed_text(events, "reasoning_content") == expected
    assert not _streamed_text(events)


@pytest.mark.parametrize("stop", [None, "HALT"])
def test_ignore_eos_tool_stream_early_reasoning_only(stop):
    import asyncio

    from executorch.examples.models.muse_glimmer.tests.test_client_contracts import (
        _streamed_text,
        _timed_tool_stream,
    )

    _, serving = client_for("")
    serving._runtime.supports_ignore_eos = True
    serving._native_stops = ["NATIVE"]
    cancelled = []
    serving._runtime.stop = lambda: cancelled.append(True)
    parts = [
        " to=self<|message|>Plan",
        " carefully.<|eom|> to=user<|message|>Answer",
        "NAT",
        "IVE<|eom|> to=self<|message|>post-stop",
        "HA",
        "LT",
    ]
    events = asyncio.run(_timed_tool_stream(serving, parts, ignore_eos=True, stop=stop))
    assert _streamed_text(events, "reasoning_content", through=1) == "Plan"
    assert not _streamed_text(events, through=len(parts))
    assert _streamed_text(events, "reasoning_content") == "Plan carefully."
    assert _streamed_text(events) == "Answer"
    assert cancelled == ([True] if stop else [])


def test_ignore_eos_does_not_delay_safe_reasoning_in_marker_chunk():
    import asyncio

    from executorch.examples.models.muse_glimmer.tests.test_client_contracts import (
        _streamed_text,
        _timed_tool_stream,
    )

    _, serving = client_for("")
    serving._runtime.supports_ignore_eos = True
    serving._native_stops = ["EOS", "ABEOSCD"]
    parts = [" to=self<|message|>Plan.ABEOS", "CDhidden"]
    events = asyncio.run(_timed_tool_stream(serving, parts, ignore_eos=True))
    # The longer marker may still win at an earlier position than EOS.
    assert _streamed_text(events, "reasoning_content", through=1) == "Plan."
    assert _streamed_text(events, "reasoning_content") == "Plan."


def test_legacy_tool_parser_cannot_leak_ignored_eos():
    from executorch.examples.models.muse_glimmer.serving.stream_parser import (
        MuseGlimmerStreamParser,
    )

    client, serving = client_for(" to=self<|message|>Plan.NATIVEtoo late")
    serving._tool_reasoning_parser_factory = MuseGlimmerStreamParser
    serving._runtime.supports_ignore_eos = True
    serving._native_stops = ["NATIVE"]
    body = dict(request({}, True), ignore_eos=True)
    message, finish = response_message(
        client.post("/v1/chat/completions", json=body), True
    )
    assert finish == "stop"
    assert message["reasoning_content"] == "Plan."


@pytest.mark.parametrize(
    "tail", ["", "CDEsuffix"], ids=["worker-stripped", "in-stream"]
)
def test_ignore_eos_request_stop_inside_native_marker(tail):
    client, serving = client_for(" to=self<|message|>Plan.AB" + tail, split=1)
    serving._runtime.supports_ignore_eos = True
    serving._native_stops = ["ABCDE"]
    serving._runtime._outputs[0]["matched_stop"] = "CD"
    body = dict(request({}, True), ignore_eos=True, stop="CD")
    message, finish = response_message(
        client.post("/v1/chat/completions", json=body), True
    )
    assert finish == "stop"
    assert message["reasoning_content"] == "Plan."


def test_visible_stop_prefix_cannot_expose_later_reasoning():
    import asyncio

    from executorch.examples.models.muse_glimmer.tests.test_client_contracts import (
        _streamed_text,
        _timed_tool_stream,
    )

    _, serving = client_for("")
    # Extractors without source spans classify the start of a match by probe.
    serving._visible_spans = lambda text: None
    stop_head = "HALT<|eom|> to=self<|message|>secret"
    events = asyncio.run(
        _timed_tool_stream(
            serving,
            [" to=user<|message|>answer" + stop_head, "ENDlater"],
            stop=stop_head + "END",
        )
    )
    assert _streamed_text(events) == "answer"
    assert not _streamed_text(events, "reasoning_content")
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("split", [1, 10000], ids=["one-char", "whole"])
@pytest.mark.parametrize("tab", [False, True], ids=["eom", "trailing-tab"])
def test_tool_stop_becomes_visible_after_the_candidate(stream, split, tab):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, eom = CONTROLS[1], CONTROLS[5]
    stop = "\t" if tab else eom
    raw = (
        f" to=user{message}~~~\nabc{eom}"
        + ("\t" if tab else "")
        + f"\n~~~\n{eom} to=self{message}post-stop"
    )
    client, serving = client_for(raw, split)
    serving._runtime._outputs[0].update(finish_reason="length", gen_ids=[7])
    response = client.post(
        "/v1/chat/completions",
        json=dict(request({}, stream), stop=stop, session_id="retroactive"),
    )
    assert response.status_code == 200
    result, finish = response_message(response, stream)
    assert result["content"] == "~~~\nabc"
    assert not result.get("reasoning_content") and not result.get("tool_calls")
    assert finish == "stop"
    if stream:
        records = response.text.split("\n\n")
        assert records[-2:] == ["data: [DONE]", ""]
        assert sum('"finish_reason"' in record for record in records) == 1
    assert serving._transcript._turns["retroactive"][0]["ids"] is None


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("boundary", ["immediate", "revealed", "at-eof"])
def test_tool_visible_stop_cancellation_and_drain(stream, boundary):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, eom = CONTROLS[1], CONTROLS[5]
    user, private = " to=user" + message, " to=self" + message
    if boundary == "immediate":
        answer, stop = "ready", "HALT"
        parts = [user + answer + "HA", "LT", "queued"]
        expected_cancel = [2]
    elif boundary == "revealed":
        answer, stop = "~~~\na longer fenced line", "\t"
        parts = [user + answer + eom + stop, f"\n~~~\n{eom}{private}late", "queued"]
        # The second chunk settles the old match. Don't wait for more generation.
        expected_cancel = [2]
    else:
        answer, stop = "Example: to=", "self"
        # Could still complete a recipient header; only EOF makes it literal.
        parts = [answer, stop]
        expected_cancel = []

    client, serving = client_for("")
    step = 0
    cancelled = []

    async def generate(session_id, prompt, options, stats, **kwargs):
        nonlocal step
        assert stop not in options.stop
        for part in parts:
            step += 1
            yield part
        step += 1  # Drained, including chunks already queued at cancellation.
        stats.finish_reason = "length"

    serving._runtime.generate_stream = generate
    serving._runtime.stop = lambda: cancelled.append(step)
    result, finish = response_message(
        client.post("/v1/chat/completions", json=dict(request({}, stream), stop=stop)),
        stream,
    )
    assert cancelled == expected_cancel
    assert step == len(parts) + 1
    assert result["content"] == answer and not result.get("reasoning_content")
    assert finish == "stop"


@pytest.mark.parametrize("tail,visible", [("`\nanswer", False), ("\nanswer", True)])
def test_protected_backtick_does_not_decide_fence_visibility(tail, visible):
    from executorch.examples.llm_server.python.protocol import ChatCompletionRequest
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, stop = CONTROLS[1], CONTROLS[4]
    _, serving = client_for("")
    req = ChatCompletionRequest(**dict(request({}, True), stop=stop))
    watch = serving._content_stop_watch(req, None)
    text = f'<atem:invoke name="edit.edit">\n```{stop}<atem:parameter name="q"> to=self{message}`'
    assert not watch(text, 0).cancel
    close = "</atem:parameter></atem:invoke>"
    assert not watch(text + close, len(text)).cancel
    text += close
    # The tick inside the parameter is masked. Only the unmasked tail decides
    # whether the earlier control was quoted by the fence or stripped.
    assert watch(text + tail, len(text)).cancel is visible
    cut, _ = serving._content_stop_match(text + tail, req, None)
    assert cut == (text.index(stop) if visible else None)


def test_tool_hidden_stop_preserves_disproved_prefix_and_final_reasoning():
    import asyncio

    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS
    from executorch.examples.models.muse_glimmer.tests.test_client_contracts import (
        _streamed_text,
        _timed_tool_stream,
    )

    message, eom = CONTROLS[1], CONTROLS[5]
    parts = [
        " to=self" + message + "Why?",
        " HA",
        "x.",
        " HALT",
        " is hidden.",
        eom + " to=user" + message + "Answer.",
    ]
    _, serving = client_for("")
    serving._runtime.stop = lambda: pytest.fail("a reasoning match is not a stop")
    events = asyncio.run(_timed_tool_stream(serving, parts, stop="HALT", max_tokens=1))
    assert _streamed_text(events, "reasoning_content", through=2).rstrip() == "Why?"
    assert _streamed_text(events, "reasoning_content", through=3) == "Why? HAx."
    assert not _streamed_text(events, through=len(parts))
    assert _streamed_text(events, "reasoning_content") == "Why? HAx. HALT is hidden."
    assert _streamed_text(events) == "Answer."


def test_tool_stop_watch_honors_custom_visible_source_ranges():
    from executorch.examples.llm_server.python.protocol import ChatCompletionRequest

    _, serving = client_for("")
    marker = "[public]"

    def custom_spans(text):
        start = text.find(marker)
        return [] if start < 0 else [(start + len(marker), len(text))]

    serving._visible_spans = custom_spans
    req = ChatCompletionRequest(**dict(request({}, True), stop="!"))
    watch = serving._content_stop_watch(req, None)
    first = "one!"
    assert not watch(first, 0).cancel
    assert watch(first + marker + "two!", len(first)).cancel


def test_tool_stop_watch_bounds_visibility_rescans(monkeypatch):
    from executorch.examples.models.muse_glimmer.serving import serve
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, eom = CONTROLS[1], CONTROLS[5]
    raw = f" to=self{message}" + "a!" * 64 + f"{eom} to=user{message}ok"
    client, serving = client_for(raw, split=1)
    serving._runtime._outputs[0]["finish_reason"] = "length"
    spans = serve._muse_glimmer_visible_spans
    scanned = []

    def counted(text):
        scanned.append(len(text))
        return spans(text)

    monkeypatch.setattr(serve, "_muse_glimmer_visible_spans", counted)
    response = client.post(
        "/v1/chat/completions", json=dict(request({}, True), stop="!")
    )
    result, finish = response_message(response, True)
    assert result["content"] == "ok" and result["reasoning_content"] == "a!" * 64
    assert finish == "length"
    # Count inspected characters, not elapsed time. Includes final extraction.
    assert sum(scanned) <= 4 * len(raw)


def _post_stop_chunks(parts, stop, stream):
    """A cancellable worker with one already-queued chunk and known replay IDs."""
    client, serving = client_for("")
    cancelled = []
    step = 0

    async def generate(session_id, prompt, options, stats, **kwargs):
        nonlocal step
        assert stop not in options.stop
        for part in parts:
            step += 1
            yield part
            if cancelled:
                # Draining the queue must neither generate nor expose more output.
                yield " queued text"
                break
        stats.generated_token_ids = [7, 8]
        stats.finish_reason = "length"

    serving._runtime.generate_stream = generate
    serving._runtime.stop = lambda: cancelled.append(step)
    body = dict(request({}, stream), stop=stop, session_id="stop-watch")
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    result, finish = response_message(response, stream)
    assert not result.get("tool_calls")
    record = serving._transcript._turns["stop-watch"][0]
    return result, finish, cancelled, record["ids"]


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize(
    "fragmented", [False, True], ids=["paragraphs", "split-framing"]
)
def test_fresh_visible_stop_cancels_at_its_chunk(stream, fragmented):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, eom = CONTROLS[1], CONTROLS[5]
    stop = "HALT" if fragmented else "\n\n"
    paragraph = ["Plan step. ", "More detail.", stop]
    parts = [" to=self" + message] + paragraph * 5
    if fragmented:
        # Neither the new recipient nor the stop arrives in a single chunk.
        parts += [eom[:3], eom[3:] + " to=u", "ser" + message[:4], message[4:]]
        parts += ["Short answer.HA", "LT"]
        stop_chunk = 22
    else:
        parts += [eom, " to=user" + message, "Short answer.", stop]
        stop_chunk = 20
    parts += ["unneeded", " generation"]
    result, finish, cancelled, ids = _post_stop_chunks(parts, stop, stream)
    assert cancelled == [stop_chunk]
    assert result["reasoning_content"] == "".join(paragraph) * 5
    assert result["content"] == "Short answer."
    assert finish == "stop" and ids is None


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("per_char", [True, False], ids=["one-char", "whole"])
def test_unfinished_self_header_must_not_stop_generation(stream, per_char):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, eom = CONTROLS[1], CONTROLS[5]
    raw = f" to=self{message}thinking{eom} to=user{message}answer"
    result, finish, cancelled, ids = _post_stop_chunks(
        list(raw) if per_char else [raw], "self", stream
    )
    assert cancelled == []
    assert result["reasoning_content"] == "thinking"
    assert result["content"] == "answer"
    assert finish == "length" and ids == [7, 8]


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
@pytest.mark.parametrize("at_eof", [False, True], ids=["disproved", "at-eof"])
def test_stop_in_unfinished_header_can_become_literal(stream, at_eof):
    parts = ["Example: to=self"]
    if not at_eof:
        parts += ["/notes"]  # '/' cannot continue the recipient or header.
    result, finish, cancelled, ids = _post_stop_chunks(parts, "self", stream)
    assert 1 not in cancelled  # Still a possible header until disproof or EOF.
    assert result["content"] == "Example: to="
    assert not result.get("reasoning_content")
    assert finish == "stop" and ids is None
