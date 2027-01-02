# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests; set MUSE_GLIMMER_HF_DIR to the local Glimmer tokenizer directory."""

import json
import os

import pytest

pytest.importorskip("regex")
pytest.importorskip("jsonschema")

from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER,
    EOM,
    EOT,
    MESSAGE_CONTROL,
)
from executorch.examples.models.muse_glimmer.serving.selective_atem import (
    build_descriptor,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.atem import (
    AtemToolCallDetector,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (
    ToolSchema,
)


@pytest.fixture(scope="module")
def gate(request):
    if not os.environ.get("MUSE_GLIMMER_REFERENCE_GATE"):
        pytest.skip(
            "set MUSE_GLIMMER_REFERENCE_GATE to the LLGuidance reference executable"
        )
    return request.getfixturevalue("reference_matcher")


def _inspect(gate, text, preamble=""):
    ids = gate.tokenizer.encode(text, add_special_tokens=False) + [gate.eot]
    return gate.inspect(ids, ["edit.edit", "read"], preamble)


def _header(name):
    return f" to={name}{MESSAGE_CONTROL}"


def _call(name, raw=None):
    parameter = (
        "" if raw is None else f'<atem:parameter name="q">{raw}</atem:parameter>\n'
    )
    return f'<atem:function_calls>\n<atem:invoke name="{name}">\n{parameter}</atem:invoke>\n</atem:function_calls>'


NEXT = EOM + ASSISTANT_HEADER


def test_three_calls_preserve_raw_values(gate):
    raw = '  hi</atem:parameter> literally\n</atem:parameter></atem:parameter><span>⛄ & "'
    nested = NEXT + _header("unknown") + _call("something_else")
    turn = NEXT.join(
        [
            _header("self") + 'think about <atem:parameter name="q">',
            _header("commentary") + "Checking.",
            _header("edit.edit") + _call("edit.edit", raw),
            _header("read") + _call("read", nested),
            _header("edit.edit") + _call("edit.edit", "  "),
        ]
    )
    r = _inspect(gate, turn)
    assert r["terminated"] and [s[2] for s in r["terminal"]["atem_body_spans"]] == [
        "edit.edit",
        "read",
        "edit.edit",
    ]
    schema = ToolSchema({"properties": {"q": {"type": "string"}}})
    calls = (
        AtemToolCallDetector()
        .detect_and_parse(turn, {"edit": schema, "read": schema})
        .calls
    )
    assert [(c.name, json.loads(c.arguments)) for c in calls] == [
        ("edit", {"q": raw}),
        ("read", {"q": nested}),
        ("edit", {"q": "  "}),
    ]


@pytest.mark.parametrize(
    "body",
    [
        "Normal answer: `<atem:function_calls>` is text.",
        _call("not_a_real_tool"),
        "Literal header: " + ASSISTANT_HEADER + _header("unknown"),
        "Code:\n```xml\n" + _call("unknown") + "\n```",
        "Code:\n~~~xml\n" + NEXT + _header("fake") + "ignored\n~~~\nDone.",
        "```\n" + NEXT + _header("fake") + _call("foo") + "\n```",
        "Unclosed quote:\n```xml\n" + NEXT + _header("fake") + _call("foo"),
        "Wide:\n  ~~~~xml\nline with ~~~ in text\n"
        + NEXT
        + _header("fake")
        + "\n~~~~~",
    ],
)
def test_auto_prose_is_not_a_tool_trigger(gate, body):
    text = _header("user") + body
    r = _inspect(gate, text)
    assert r["terminated"] and r["terminal"]["atem_body_spans"] == []
    assert (
        not AtemToolCallDetector()
        .detect_and_parse(text, {"read": ToolSchema({})})
        .calls
    )


@pytest.mark.parametrize(
    "bad",
    [
        _call("read"),
        _header("other") + _call("other"),
        _header("edit") + _call("edit"),
        _header("read") + _call("edit.edit"),
        _header("read") + '{"name":"read"}',
        _header("read") + '<atem:invoke name="read"></atem:invoke>',
        _header("read") + _call("read")[:-1],
        _header("read") + _call("read") + _call("read"),
        _header("read")
        + _call("read", "invalid</atem:parameter>\u2003</atem:invoke>BROKEN"),
        _header("user") + "inline ``` is not a fence\n" + NEXT + _header("fake"),
        _header("user") + "x" + EOM,
        _header("read") + _call("read") + NEXT + _header("read"),
    ],
)
def test_rejects_malformed_or_undeclared_tool_turn(gate, bad):
    r = _inspect(gate, bad)
    assert r["mask_rejections"] == 1 and r["terminal"] is None


@pytest.mark.parametrize(
    "literal",
    [
        _header("self")
        + "open:\n```xml\nstill quoted"
        + NEXT
        + _header("read")
        + _call("read"),
        _header("self")
        + "````xml\nstill quoted\n```"
        + NEXT
        + _header("read")
        + _call("read"),
    ],
)
def test_protected_reasoning_header_is_never_a_tool(gate, literal):
    # Unclosed fences are prose rather than malformed tool requests.
    r = _inspect(gate, literal)
    assert r["terminated"] and r["terminal"]["atem_body_spans"] == []


@pytest.mark.parametrize(
    "plan",
    [
        "```inline``` is not a fence",
        "```py\n```not a closer\n" + NEXT + _header("fake") + "\n```",
        "````py\n" + NEXT + _header("fake") + "\n`````",
    ],
)
def test_tool_after_closed_reasoning_matches_parser(gate, plan):
    text = _header("self") + plan + NEXT + _header("read") + _call("read")
    r = _inspect(gate, text)
    assert r["terminated"] and [s[2] for s in r["terminal"]["atem_body_spans"]] == [
        "read"
    ]
    calls = (
        AtemToolCallDetector().detect_and_parse(text, {"read": ToolSchema({})}).calls
    )
    assert [call.name for call in calls] == ["read"]


def test_mask_is_token_aware_and_does_not_accept_a_split_delimiter(gate):
    hf = gate.tokenizer
    probes = [
        hf.convert_tokens_to_ids(MESSAGE_CONTROL),
        hf.eos_token_id,
        hf.encode("<", add_special_tokens=False)[0],
    ]
    r = gate.inspect(
        hf.encode(" to=read", add_special_tokens=False), ["read"], probes=probes
    )
    assert (
        r["probes"] == [True, False, False] and r["terminal"]["atem_body_spans"] == []
    )


@pytest.mark.parametrize(
    "raw",
    [_header("read") + _call("read", "MARKER"), _header("user") + "```\nMARKER\n```"],
)
def test_ordinary_bytes_spelling_a_native_stop(gate, raw):
    hf = gate.tokenizer
    before, after = raw.split("MARKER")

    def encode(text):
        return hf.encode(text, add_special_tokens=False)

    for marker in [EOT, hf.eos_token]:
        spelling = [i for ch in marker for i in encode(ch)]
        assert hf.decode(spelling) == marker and not set(spelling) & gate.stops
        r = gate.run_ids(
            encode(before) + spelling + encode(after) + [gate.eot], ["read"], "complete"
        )
        assert len(r["terminal"]["atem_body_spans"]) == int(
            raw.startswith(_header("read"))
        )


def test_exact_prefilled_channel(gate):
    preamble = _header("self")
    r = _inspect(
        gate, "I should use read." + NEXT + _header("read") + _call("read"), preamble
    )
    assert r["terminated"] and [s[2] for s in r["terminal"]["atem_body_spans"]] == [
        "read"
    ]
    # Selective prose has no structural mandate to produce a tool call.
    r = _inspect(gate, "I should use read.", preamble)
    assert r["terminated"] and r["terminal"]["atem_body_spans"] == []
    with pytest.raises(ValueError, match="preamble"):
        build_descriptor(gate.tokenizer, ["read"], preamble + "prefilled words")


@pytest.mark.parametrize(
    "names", [[], ["a", "a"], ["self"], ["bad..name"], ['a" | bogus ::=']]
)
def test_unrepresentable_names_fail_closed(names):
    with pytest.raises(ValueError):
        build_descriptor(None, names, "")
