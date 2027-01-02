# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for AtemToolCallDetector (Muse Glimmer ATEM XML tool format).

The Muse Glimmer tool-call surface the model emits is a harmony assistant message
whose body is an ATEM XML block, byte-for-byte:

    [<|start|>assistant] to=NAME<|message|><atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="k">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>[<|eom|>|<|eot|>]

Test inputs are hand-built from that spec (the fragment constants / _atem builder
below), NOT copied from parser output, so the assertions independently pin the
format, including the exact newline placement used by the reference renderer.
"""

import json

import pytest

pytest.importorskip("pydantic", reason="requires llm_server serving dependencies")
pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")

from executorch.examples.models.muse_glimmer.serving.tool_parsers import (  # noqa: E402
    AtemToolCallDetector,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (  # noqa: E402
    ToolOutputError,
    ToolSchema,
)

# Harmony framing fragments, assembled by hand into model-output strings.
_START = "<|start|>"
_MESSAGE = "<|message|>"
_EOM = "<|eom|>"
_EOT = "<|eot|>"


def _atem(name, params):
    """Byte-exact ATEM block for one <atem:invoke>, mirroring the golden renderer:
    newline after <atem:function_calls>, after <atem:invoke ...>, and after EVERY
    </atem:parameter>; newline after </atem:invoke>; NO trailing newline after
    </atem:function_calls>."""
    s = '<atem:function_calls>\n<atem:invoke name="' + name + '">\n'
    for k, v in params:
        s += '<atem:parameter name="' + k + '">' + v + "</atem:parameter>\n"
    s += "</atem:invoke>\n</atem:function_calls>"
    return s


_TOOLS = {
    "get_weather": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "units": {"type": "string"},
        },
    },
    "add": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    },
}


def _parse(text, tools=_TOOLS, **kwargs):
    return AtemToolCallDetector().detect_and_parse(
        text, {name: ToolSchema(schema) for name, schema in tools.items()}, **kwargs
    )


def test_basic_call_terminated():
    # A tool call as the worker would surface it with the terminator intact.
    text = (
        f" to=get_weather{_MESSAGE}" + _atem("get_weather", [("city", "Paris")]) + _EOM
    )
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "get_weather"
    assert json.loads(r.calls[0].arguments) == {"city": "Paris"}
    assert r.normal_text == ""


@pytest.mark.parametrize(
    "body",
    [
        '<atem:parameter name="city">Paris',
        '<atem:parameter name="city">Paris</atem:parameter>'
        '<atem:parameter name="city">Rome</atem:parameter>',
        'unparsed<atem:parameter name="city">Paris</atem:parameter>',
    ],
)
def test_malformed_parameter_never_becomes_a_call(body):
    text = (
        '<atem:function_calls><atem:invoke name="get_weather">'
        + body
        + "</atem:invoke></atem:function_calls>"
    )
    with pytest.raises(ToolOutputError):
        _parse(text)


_ORPHAN_TAIL = (
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    "</atem:invoke></atem:function_calls>"
)


@pytest.mark.parametrize(
    "recipient,body",
    [
        ("get_weather", _ORPHAN_TAIL),
        ("get_weather.get_weather", "\n  " + _ORPHAN_TAIL),
        ("get_weather", "</atem:invoke>"),
        ("get_weather", "</atem:function_calls>"),
        ("get_weather", "</atem:parameter>"),
    ],
)
def test_orphan_at_start_of_declared_tool_message_is_an_error(recipient, body):
    with pytest.raises(ToolOutputError, match="Missing ATEM invocation opener"):
        _parse(f" to={recipient}{_MESSAGE}{body}")


def test_orphan_after_valid_call_invalidates_whole_turn():
    first = f" to=add{_MESSAGE}" + _atem("add", [("a", "1"), ("b", "2")])
    with pytest.raises(ToolOutputError, match="Missing ATEM invocation opener"):
        _parse(
            first + f"{_EOM}{_START}assistant to=get_weather{_MESSAGE}{_ORPHAN_TAIL}"
        )


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        f" to=user{_MESSAGE}",
        f" to=self{_MESSAGE}",
        f" to=commentary{_MESSAGE}",
        f" to=unknown{_MESSAGE}",
        f" to=get_weather{_MESSAGE}Example: ",
        f" to=get_weather{_MESSAGE}Example:\n",
    ],
)
def test_orphan_outside_declared_tool_body_start_remains_literal(prefix):
    raw = prefix + _ORPHAN_TAIL
    result = _parse(raw)
    assert result.normal_text == raw
    assert not result.calls


@pytest.mark.parametrize("recipient", ["self", "user", "commentary"])
def test_reserved_channel_is_not_a_tool_even_if_a_tool_has_that_name(recipient):
    text = f" to={recipient}{_MESSAGE}{_ORPHAN_TAIL}"
    assert _parse(text, {recipient: {}}).normal_text == text


def test_wrapper_cannot_close_at_start_of_another_tool_message():
    before = _atem("add", [("a", "1"), ("b", "2")]).removesuffix(
        "</atem:function_calls>"
    )
    text = (
        f" to=add{_MESSAGE}{before}{_EOM}{_START}assistant"
        f" to=add{_MESSAGE}</atem:function_calls>"
    )
    with pytest.raises(ToolOutputError, match="opener in tool message"):
        _parse(text)


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("lead", ["", "Example:\n"])
@pytest.mark.parametrize("first_body", ["", '<atem:invoke name="add"></atem:invoke>'])
def test_tool_wrapper_cannot_span_declared_messages(first_body, lead, finish):
    header = f" to=add.add{_MESSAGE}"
    first = header + "<atem:function_calls>" + first_body
    second = header + lead + '<atem:invoke name="add"></atem:invoke>'
    with pytest.raises(ToolOutputError):
        _parse(
            first + _EOM + _START + "assistant" + second + "</atem:function_calls>",
            finish_reason=finish,
        )


@pytest.mark.parametrize("wrapped", [True, False])
@pytest.mark.parametrize(
    "suffix", [_ORPHAN_TAIL, "</atem:function_calls>", "</atem:invo" + _EOT]
)
def test_orphan_immediately_after_completed_block(wrapped, suffix):
    call = '<atem:invoke name="add"></atem:invoke>'
    if wrapped:
        call = "<atem:function_calls>" + call + "</atem:function_calls>"
    with pytest.raises(ToolOutputError):
        _parse(f" to=add{_MESSAGE}{call}\n  {suffix}", finish_reason="length")


@pytest.mark.parametrize(
    "suffix",
    [
        "</atem:invoked>",
        "<atem:parameters>",
        "</atem:other",
        "<atem:parent",
        "Example: </atem:invoke>",
        "```xml\n</atem:function_calls>\n```",
    ],
)
def test_literal_suffix_after_completed_call(suffix):
    call = _atem("add", [])
    header = f" to=add{_MESSAGE}"
    assert _parse(header + suffix).normal_text == header + suffix
    result = _parse(header + call + "\n" + suffix)
    assert [c.name for c in result.calls] == ["add"]
    assert result.normal_text == suffix


def test_orphan_like_text_in_following_user_message_is_not_a_call_suffix():
    tail = f"{_START}assistant to=user{_MESSAGE}</atem:function_calls>"
    result = _parse(f" to=add{_MESSAGE}" + _atem("add", []) + _EOM + tail)
    assert [c.name for c in result.calls] == ["add"]
    assert result.normal_text == tail


def test_fenced_recipient_header_does_not_start_an_orphan_body():
    raw = f"```xml\n{_START}assistant to=get_weather{_MESSAGE}{_ORPHAN_TAIL}\n```"
    assert _parse(raw).normal_text == raw


def test_private_opener_does_not_complete_a_later_tool_body():
    raw = (
        f' to=self{_MESSAGE}<atem:function_calls><atem:invoke name="get_weather">'
        f"{_EOM}{_START}assistant to=get_weather{_MESSAGE}{_ORPHAN_TAIL}"
    )
    with pytest.raises(ToolOutputError, match="Missing ATEM invocation opener"):
        _parse(raw)


@pytest.mark.parametrize("cutoff", [{"finish_reason": "length"}, {"truncated": True}])
def test_cutoff_cannot_explain_a_missing_tool_message_opener(cutoff):
    text = f" to=get_weather{_MESSAGE}{_ORPHAN_TAIL}"
    with pytest.raises(ToolOutputError, match="Missing ATEM invocation opener"):
        AtemToolCallDetector().detect_and_parse(
            text, {"get_weather": ToolSchema({})}, **cutoff
        )


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("ending", ["", _EOM, " \n" + _EOT])
@pytest.mark.parametrize(
    "tag,first",
    [
        ("<atem:parameter", "<atem:p"),
        ("</atem:parameter>", "</atem:"),
        ("</atem:invoke>", "</atem:"),
        ("</atem:function_calls>", "</atem:"),
    ],
)
def test_identifiable_orphan_tag_at_message_end(tag, first, ending, finish):
    header = f" to=add.add{_MESSAGE}\n  "
    for end in range(len(first), len(tag) + 1):
        with pytest.raises(ToolOutputError, match="Missing ATEM invocation opener"):
            _parse(header + tag[:end] + ending, finish_reason=finish)


@pytest.mark.parametrize(
    "recipient,body,finish",
    [
        ("add", "</a", "length"),
        ("add", "</atem:other", "length"),
        ("add", "<atem:parent", "length"),
        ("add", "Example: </atem:invo", "length"),
        ("user", "</atem:invo", "length"),
        ("self", "<atem:par", "length"),
        ("unknown", "</atem:invo", "length"),
        ("add", "<atem:" + _EOM, "stop"),
        ("add", "</atem:unknown" + _EOT, "stop"),
        ("add", "</atem:invo is an example" + _EOM, "stop"),
        ("user", "<atem:par" + _EOM, "stop"),
    ],
)
def test_partial_orphan_check_only_rejects_identifiable_tool_fragments(
    recipient, body, finish
):
    raw = f" to={recipient}{_MESSAGE}{body}"
    parsed = AtemToolCallDetector().detect_and_parse(
        raw, {"add": ToolSchema({})}, finish_reason=finish
    )
    assert not parsed.calls
    assert parsed.normal_text == raw


@pytest.mark.parametrize("fragment", ["<", "<atem:", "<atem:func", "<atem:inv"])
def test_possible_call_opener_at_cutoff_is_not_an_orphan(fragment):
    parsed = AtemToolCallDetector().detect_and_parse(
        f" to=add{_MESSAGE}{fragment}", {"add": ToolSchema({})}, finish_reason="length"
    )
    assert not parsed.calls


@pytest.mark.parametrize("orphan", ["</atem:invoke>", "<atem:par" + _EOM])
def test_literal_orphan_recipient_in_parameter_is_not_a_tool_message(orphan):
    literal = f"{_EOM}{_START}assistant to=get_weather{_MESSAGE}{orphan}"
    result = _parse(_atem("get_weather", [("city", literal)]))
    assert json.loads(result.calls[0].arguments) == {"city": literal}


def test_malformed_invocation_does_not_emit_partial_set():
    text = '<atem:invoke name="bad">unfinished' + _atem(
        "get_weather", [("city", "Paris")]
    )
    with pytest.raises(ToolOutputError):
        _parse(text)


@pytest.mark.parametrize(
    "raw,expected", [("123", "123"), ("null", None), (" true ", " true ")]
)
def test_nullable_string_preserves_schema_type(raw, expected):
    tools = {"f": {"properties": {"value": {"type": ["string", "null"]}}}}
    calls = _parse(_atem("f", [("value", raw)]), tools).calls
    assert json.loads(calls[0].arguments) == {"value": expected}


def test_known_qualified_alias_returns_canonical_tool_name():
    calls = _parse(_atem("get_weather.get_weather", [("city", "Paris")])).calls
    assert calls[0].name == "get_weather"
    assert json.loads(calls[0].arguments) == {"city": "Paris"}
    with pytest.raises(ToolOutputError):
        _parse(_atem("other.get_weather", [("city", "Paris")]))


def test_basic_call_without_terminator():
    # The worker registers <|eom|>/<|eot|> as EOS and stops WITHOUT emitting them,
    # so a complete call commonly arrives with no trailing terminator.
    text = f" to=get_weather{_MESSAGE}" + _atem("get_weather", [("city", "Paris")])
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "get_weather"
    assert json.loads(r.calls[0].arguments) == {"city": "Paris"}


def test_call_with_start_prefix():
    # A non-first message in a turn carries its own <|start|>assistant prefix.
    text = (
        f"{_START}assistant to=add{_MESSAGE}"
        + _atem("add", [("a", "1"), ("b", "2")])
        + _EOT
    )
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "add"
    assert json.loads(r.calls[0].arguments) == {"a": 1, "b": 2}


def test_call_with_constrain_field():
    # constrain=json is an optional header field after to=; it must not break
    # detection or leak into the surfaced content.
    text = (
        f" to=get_weather constrain=json{_MESSAGE}"
        + _atem("get_weather", [("city", "SF")])
        + _EOM
    )
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "get_weather"
    assert json.loads(r.calls[0].arguments) == {"city": "SF"}
    assert r.normal_text == ""


def test_call_without_harmony_header():
    # The block alone (no to= header) still parses -- the ATEM block is the
    # trigger, not the harmony header.
    text = _atem("get_weather", [("city", "Paris")])
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "get_weather"
    assert json.loads(r.calls[0].arguments) == {"city": "Paris"}


def test_multiple_invokes_in_one_block():
    # Parallel calls as multiple <atem:invoke> inside a single block (the ts_xml
    # canonical shape).
    block = (
        '<atem:function_calls>\n<atem:invoke name="add">\n'
        '<atem:parameter name="a">1</atem:parameter>\n'
        '<atem:parameter name="b">2</atem:parameter>\n'
        "</atem:invoke>\n"
        '<atem:invoke name="add">\n'
        '<atem:parameter name="a">3</atem:parameter>\n'
        '<atem:parameter name="b">4</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    text = f" to=add{_MESSAGE}" + block + _EOT
    r = _parse(text)
    assert [c.tool_index for c in r.calls] == [0, 1]
    assert [json.loads(c.arguments) for c in r.calls] == [
        {"a": 1, "b": 2},
        {"a": 3, "b": 4},
    ]


def test_multiple_parallel_calls_across_messages():
    # Parallel calls as one invoke per block across separate assistant messages
    # joined by <|eom|> (the muse_glimmer HF chat-template shape).
    text = (
        f" to=add{_MESSAGE}"
        + _atem("add", [("a", "1"), ("b", "2")])
        + _EOM
        + f"{_START}assistant to=add{_MESSAGE}"
        + _atem("add", [("a", "3"), ("b", "4")])
        + _EOT
    )
    r = _parse(text)
    assert [c.tool_index for c in r.calls] == [0, 1]
    assert [json.loads(c.arguments) for c in r.calls] == [
        {"a": 1, "b": 2},
        {"a": 3, "b": 4},
    ]


def test_multi_param_call():
    text = f" to=get_weather{_MESSAGE}" + _atem(
        "get_weather", [("city", "Paris"), ("units", "celsius")]
    )
    r = _parse(text)
    assert len(r.calls) == 1
    assert json.loads(r.calls[0].arguments) == {"city": "Paris", "units": "celsius"}


def test_leading_prose_before_call_is_preserved():
    text = (
        f"Checking now. to=add{_MESSAGE}"
        + _atem("add", [("a", "5"), ("b", "6")])
        + _EOM
    )
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "add"
    assert r.normal_text == "Checking now."


def test_cot_then_tool_call_leading_text_preserved():
    # A private-CoT message (to=self) precedes the tool call; the CoT body is
    # returned as leading text and only the ATEM block is a call.
    text = (
        f" to=self{_MESSAGE}Let me check the weather.{_EOM}"
        + f"{_START}assistant to=get_weather{_MESSAGE}"
        + _atem("get_weather", [("city", "Paris")])
        + _EOM
    )
    r = _parse(text)
    assert len(r.calls) == 1
    assert r.calls[0].name == "get_weather"
    assert "Let me check the weather." in r.normal_text


def test_opener_quoted_in_cot_does_not_hide_later_call():
    # The private CoT quotes the block opener without closing it; the call in
    # the next message is still a call.
    text = (
        f" to=self{_MESSAGE}I invoke a function by writing a "
        f'"<atem:function_calls>" block.{_EOM}'
        + f"{_START}assistant to=commentary{_MESSAGE}Checking Paris.{_EOM}"
        + f"{_START}assistant to=get_weather.get_weather{_MESSAGE}"
        + _atem("get_weather.get_weather", [("city", "Paris")])
    )
    r = _parse(text)
    assert [(c.name, json.loads(c.arguments)) for c in r.calls] == [
        ("get_weather", {"city": "Paris"})
    ]


@pytest.mark.parametrize("real", [False, True])
def test_commentary_example_is_not_a_call(real):
    # Reasoning quotes the opener, commentary shows a worked example, and only
    # the message addressed to the tool is a call.
    text = (
        f" to=self{_MESSAGE}I invoke a function by writing a "
        f'"<atem:function_calls>" block.{_EOM}'
        + f"{_START}assistant to=commentary{_MESSAGE}Example:\n"
        + _atem("get_weather.get_weather", [("city", "Rome")])
        + _EOM
    )
    if real:
        text += f"{_START}assistant to=get_weather.get_weather{_MESSAGE}" + _atem(
            "get_weather.get_weather", [("city", "Paris")]
        )
    r = _parse(text)
    assert [json.loads(c.arguments) for c in r.calls] == (
        [{"city": "Paris"}] if real else []
    )


def test_plain_text_passes_through():
    text = "The weather is nice today."
    r = _parse(text)
    assert r.calls == []
    assert r.normal_text == text


def test_undefined_tool_is_an_explicit_error():
    with pytest.raises(ToolOutputError, match="undefined tool"):
        _parse(_atem("delete_everything", [("target", "all")]))


def test_truncated_call_is_an_explicit_error():
    with pytest.raises(ToolOutputError, match="Incomplete"):
        _parse(
            'Sure!\n<atem:function_calls><atem:invoke name="get_weather">'
            '<atem:parameter name="city">Paris'
        )


def test_no_calls_when_block_absent_but_prose_only():
    text = "The capital of France is Paris."
    r = _parse(text)
    assert r.calls == []
    assert r.normal_text == text


# Schema-aware coercion: the ATEM format is stringly-typed, so values must be cast
# to the declared schema type (the cause of several function-calling misses).
def test_integer_value_coerced_by_schema():
    text = f" to=add{_MESSAGE}" + _atem("add", [("a", "2"), ("b", "3")])
    r = _parse(text)
    args = json.loads(r.calls[0].arguments)
    assert args == {"a": 2, "b": 3}
    assert isinstance(args["a"], int) and isinstance(args["b"], int)


def test_number_value_coerced_by_schema():
    tools = {"calc": {"properties": {"x": {"type": "number"}}}}
    text = _atem("calc", [("x", "3.14")])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"x": 3.14} and isinstance(args["x"], float)


def test_boolean_value_coerced_by_schema():
    tools = {"f": {"properties": {"flag": {"type": "boolean"}}}}
    # The renderer emits lowercase true/false for booleans.
    text = _atem("f", [("flag", "true")])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"flag": True} and isinstance(args["flag"], bool)


def test_boolean_capitalized_value_coerced():
    tools = {"f": {"properties": {"flag": {"type": "boolean"}}}}
    text = _atem("f", [("flag", "False")])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"flag": False} and isinstance(args["flag"], bool)


def test_string_schema_keeps_numeric_literal_as_string():
    tools = {"f": {"properties": {"id": {"type": "string"}}}}
    # A numeric-looking value the schema declares as a string must NOT become int.
    text = _atem("f", [("id", "1234")])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"id": "1234"} and isinstance(args["id"], str)


def test_string_value_is_not_trimmed():
    # The renderer contract: string values are emitted verbatim, spaces not
    # stripped.
    tools = {"f": {"properties": {"s": {"type": "string"}}}}
    text = _atem("f", [("s", "  hi  ")])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"s": "  hi  "}


def test_untyped_param_falls_back_to_json_guess():
    # No declared type -> best-effort JSON guess (so loosely-typed tools work).
    tools = {"f": {"properties": {}}}
    text = _atem("f", [("n", "42"), ("items", "[1, 2]")])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"n": 42, "items": [1, 2]}


def test_array_and_object_values_json_decoded():
    # List/object params are rendered as compact JSON; coercion JSON-decodes them.
    tools = {
        "f": {
            "properties": {
                "lst": {"type": "array"},
                "d": {"type": "object"},
            }
        }
    }
    text = _atem("f", [("lst", "[1, 2]"), ("d", '{"k": "v"}')])
    args = json.loads(_parse(text, tools).calls[0].arguments)
    assert args == {"lst": [1, 2], "d": {"k": "v"}}


_TYPED = {
    "code_tool": {"type": "object", "properties": {"code": {"type": "string"}}},
    "calc": {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "x": {"type": "number"},
            "flag": {"type": "boolean"},
        },
    },
}


def test_integral_json_number_satisfies_integer_schema():
    val = json.loads(_parse(_atem("calc", [("n", "10.0")]), _TYPED).calls[0].arguments)[
        "n"
    ]
    assert val == 10 and not isinstance(val, str)


@pytest.mark.parametrize(
    "key,value",
    [
        ("n", "1_000"),
        ("n", "1.5"),
        ("flag", "1"),
        ("x", "NaN"),
        ("x", "Infinity"),
        ("x", "-Infinity"),
        ("x", "1e999"),
    ],
)
def test_invalid_scalar_does_not_escape_as_wrong_type(key, value):
    with pytest.raises(ToolOutputError):
        _parse(_atem("calc", [(key, value)]), _TYPED)


def test_param_value_with_literal_parameter_close_preserved():
    # A value containing literal </atem:parameter> must be preserved, not
    # truncated at the first delimiter.
    body = (
        '<atem:function_calls>\n<atem:invoke name="code_tool">\n'
        '<atem:parameter name="code">a </atem:parameter> b</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    r = _parse(body, _TYPED)
    assert json.loads(r.calls[0].arguments) == {"code": "a </atem:parameter> b"}


def test_param_value_with_xmlish_markup_not_truncated():
    # A value containing <atem:...>-like markup must stay in the value, not split
    # the call or truncate at the first tag.
    body = (
        '<atem:function_calls>\n<atem:invoke name="code_tool">\n'
        '<atem:parameter name="code">x = <atem:invoke name="foo"></atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    r = _parse(body, _TYPED)
    assert len(r.calls) == 1
    assert json.loads(r.calls[0].arguments) == {"code": 'x = <atem:invoke name="foo">'}


def test_value_with_angle_brackets_kept_as_string():
    # A string value containing < and > must survive intact (no truncation).
    tools = {"f": {"properties": {"expr": {"type": "string"}}}}
    body = (
        '<atem:function_calls>\n<atem:invoke name="f">\n'
        '<atem:parameter name="expr">a < b && c > d</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    r = _parse(body, tools)
    assert json.loads(r.calls[0].arguments) == {"expr": "a < b && c > d"}


@pytest.mark.parametrize(
    "opener", ["<atem:function_calls>", '<atem:invoke name="add">']
)
@pytest.mark.parametrize("recipient", ["add", "add.add"])
def test_length_cut_in_any_opening_tag_prefix(opener, recipient):
    header = f" to={recipient} constrain=json{_MESSAGE}\n  "
    for end in range(1, len(opener) + 1):
        parsed = _parse(header + opener[:end], finish_reason="length")
        assert parsed.incomplete, opener[:end]
        assert parsed.normal_text == "" and not parsed.calls


@pytest.mark.parametrize(
    "text",
    [
        f" to=user{_MESSAGE}<atem:funct",
        f" to=self{_MESSAGE}<atem:funct",
        f" to=commentary{_MESSAGE}<atem:funct",
        f" to=add{_MESSAGE}Example: <atem:funct",
        f" to=add{_MESSAGE}<atem:functionality",
        f" to=user{_MESSAGE} ",
        f" to=self{_MESSAGE}",
        f"Answer mentioning {_MESSAGE}",
        f"Answer mentioning {_MESSAGE}\n",
        f" to=add{_MESSAGE}Still normal text",
        f" to=user{_MESSAGE}For example: {_START}assistant to=edit.edit",
        "Plain text ending in to=",
        "Plain text ending in <",
        f"```xml\n{_START}assistant to=add{_MESSAGE}<atem:funct",
        f" to=user{_MESSAGE}Literal: {_START}assistant to=add{_MESSAGE}<atem:funct",
    ],
)
def test_length_cut_leaves_non_tool_prefixes_literal(text):
    parsed = _parse(text, finish_reason="length")
    assert not parsed.incomplete and not parsed.calls
    assert parsed.normal_text == text


@pytest.mark.parametrize("cutoff", [{"finish_reason": "length"}, {"truncated": True}])
@pytest.mark.parametrize(
    "layout",
    [
        "",
        "Calling now.\n",
        f" to=other{_MESSAGE}",
        _atem("add", [("a", "1")]) + "\n",
        f" to=add{_MESSAGE}" + _atem("add", [("a", "1")]) + "\n",
    ],
)
def test_cutoff_prefix_uses_the_same_placement_rules_as_a_full_opener(layout, cutoff):
    for opener in ("<atem:function_calls>", "<atem:invoke"):
        expected = _parse(layout + opener, **cutoff)
        assert expected.incomplete and not expected.calls
        for end in range(1, len(opener)):
            result = _parse(layout + opener[:end], **cutoff)
            assert result.incomplete and not result.calls
            assert result.normal_text == expected.normal_text


@pytest.mark.parametrize("cutoff", [{"finish_reason": "length"}, {"truncated": True}])
@pytest.mark.parametrize(
    "tail",
    [
        f"{_EOM}{_START}assistant to=user{_MESSAGE}",
        "\n```xml\n",
        f"{_EOM}{_START}assistant to=add{_MESSAGE}For example: ",
    ],
)
def test_cutoff_keeps_earlier_call_when_next_opener_is_literal(cutoff, tail):
    prefix = _atem("add", [("a", "1")]) + tail
    for opener in ("<atem:function_calls>", "<atem:invoke"):
        full = _parse(prefix + opener, **cutoff)
        assert not full.incomplete and [c.name for c in full.calls] == ["add"]
        for end in range(1, len(opener)):
            partial = _parse(prefix + opener[:end], **cutoff)
            assert not partial.incomplete and partial.calls == full.calls
            assert partial.normal_text.endswith(opener[:end])


@pytest.mark.parametrize("tail", ["", "\n  "])
def test_cutoff_after_tool_header_does_not_commit_earlier_call(tail):
    header = f"{_START}assistant to=add{_MESSAGE}"
    raw = header + _atem("add", [("a", "1")]) + _EOM + header + tail
    result = _parse(raw, finish_reason="length")
    assert result.incomplete and not result.calls and not result.normal_text


@pytest.mark.parametrize(
    "suffix",
    [
        _START,
        f"{_START}assistant",
        " to=edit.edit",
        f"{_START}assistant to=edit.edit constrain=json",
    ],
)
def test_cutoff_in_unfinished_next_header_withholds_the_set(suffix):
    raw = _atem("add", []) + _EOM + suffix
    result = _parse(raw, finish_reason="length")
    assert result.incomplete and not result.calls and not result.normal_text


@pytest.mark.parametrize(
    "name", ["user_lookup", "self_service", "comment", "commentary_tool"]
)
@pytest.mark.parametrize("prefix", [_START + "assistant", ""], ids=["started", "bare"])
def test_tool_header_withholds_calls_at_every_cut(name, prefix):
    first = _atem("add", [("a", "1")]) + _EOM
    wire_name = f"{name}.{name}"
    header = f"{prefix} to={wire_name} constrain=json{_MESSAGE}"
    tools = {**_TOOLS, name: {}}
    first_cut = len(_START) if prefix else len(" to=")
    for end in range(first_cut, len(header) + 1):
        tail = header[:end]
        result = _parse(first + tail, tools, finish_reason="length")
        assert result.incomplete and not result.calls and not result.normal_text, tail

    resolved = _parse(
        first + header + _atem(wire_name, []), tools, finish_reason="length"
    )
    assert not resolved.incomplete and not resolved.normal_text
    assert [
        (c.tool_index, c.name, json.loads(c.arguments)) for c in resolved.calls
    ] == [
        (0, "add", {"a": 1}),
        (1, name, {}),
    ]


@pytest.mark.parametrize("name", ["user", "self", "commentary"])
@pytest.mark.parametrize("separator", [" constrain=json", _MESSAGE[:4]])
@pytest.mark.parametrize("prefix", [_START + "assistant", ""], ids=["started", "bare"])
def test_delimited_reserved_recipient_does_not_start_a_tool(name, separator, prefix):
    raw = _atem("add", []) + f"{_EOM}{prefix} to={name}{separator}"
    result = _parse(raw, finish_reason="length")
    assert not result.incomplete and not result.normal_text
    assert [c.name for c in result.calls] == ["add"]


@pytest.mark.parametrize("tail", ["", " \n", " t", " to"])
def test_length_cut_after_call_eom_withholds_until_next_message(tail):
    call = _atem("add", [])
    result = _parse(call + _EOM + tail, finish_reason="length")
    assert result.incomplete and not result.calls and not result.normal_text
    ended = _parse(call + _EOT + tail, finish_reason="length")
    assert not ended.incomplete and [c.name for c in ended.calls] == ["add"]
    assert ended.normal_text == tail.strip()


@pytest.mark.parametrize("tail", ["", " t", " to"])
def test_eom_only_implies_a_continuation_after_an_actual_call(tail):
    call = _atem("add", [])
    for literal in (f"to=user{_MESSAGE}{call}", f"```xml\n{call}", "Plain text"):
        text = literal + _EOM + tail
        result = _parse(text, finish_reason="length")
        assert not result.incomplete and not result.calls and result.normal_text == text
    text = call + _EOM + f"to=user{_MESSAGE}Done." + _EOM + tail
    result = _parse(text, finish_reason="length")
    assert not result.incomplete and [c.name for c in result.calls] == ["add"]
    assert result.normal_text.endswith("Done." + _EOM + tail.rstrip())


@pytest.mark.parametrize("tail", [" to=edit!", "Use to=u", " to "])
def test_cutoff_without_a_viable_header_keeps_earlier_call(tail):
    result = _parse(_atem("add", []) + _EOM + tail, finish_reason="length")
    assert not result.incomplete and [call.name for call in result.calls] == ["add"]
    assert result.normal_text == tail.strip()


def test_cutoff_inside_tool_header_with_no_schemas_is_still_incomplete():
    result = _parse(" to=edit", {}, finish_reason="length")
    assert result.incomplete and not result.normal_text and not result.calls


@pytest.mark.parametrize("tail", ["", _MESSAGE + "<atem:func"])
def test_length_cut_does_not_hide_an_earlier_invalid_call(tail):
    text = _atem("undefined", []) + f"{_EOM}{_START}assistant to=add" + tail
    with pytest.raises(ToolOutputError, match="undefined tool"):
        _parse(text, finish_reason="length")


def test_partial_opener_without_length_cut_does_not_cancel_an_earlier_call():
    raw = (
        _atem("add", [("a", "1")])
        + f"{_EOM}{_START}assistant to=add{_MESSAGE}<atem:inv"
    )
    parsed = _parse(raw, finish_reason="stop")
    assert not parsed.incomplete and [call.name for call in parsed.calls] == ["add"]


def test_per_request_index_is_isolated():
    # A fresh detector per request restarts tool_index at 0.
    text = f" to=add{_MESSAGE}" + _atem("add", [("a", "1"), ("b", "2")])
    first = _parse(text)
    second = _parse(text)
    assert first.calls[0].tool_index == 0
    assert second.calls[0].tool_index == 0
