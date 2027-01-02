# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Integration contract for constrained turns; no tool implementation is used."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jsonschema")
pytest.importorskip("regex")

from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER,
    EOM,
    EOT,
    MESSAGE_CONTROL,
)
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    client_for,
    request,
    response_message,
)

from executorch.examples.models.muse_glimmer.tests.test_selective_atem import tmpl  # noqa: F401 - pytest fixture

_SELF = " to=self" + MESSAGE_CONTROL
_USER = " to=user" + MESSAGE_CONTROL
_EDIT = " to=edit.edit" + MESSAGE_CONTROL
_NEXT = EOM + ASSISTANT_HEADER
_OPEN = '<atem:function_calls>\n<atem:invoke name="edit.edit">\n'
_END = "</atem:invoke>\n</atem:function_calls>"
_PARAM = '<atem:parameter name="q">'
_CLOSE = "</atem:parameter>\n"


@pytest.mark.parametrize("stream", [False, True])
def test_absent_terminal_proof_does_not_authorize_decoded_call(stream):
    # A syntactically complete call from a worker without a terminal proof
    # is insufficient authority, in either transport mode.
    client, serving = client_for(_EDIT + _OPEN + _END)
    serving._constrain_atem = True
    # Exercise the response path independently of a worker's logit masks.
    serving._template.atem_grammar = lambda *args: "{}"
    response = client.post(
        "/v1/chat/completions",
        json=dict(request({}, stream), session_id="disputed"),
    )
    if stream:
        assert '"error"' in response.text
        assert '"function":{"name":"edit"' not in response.text
    else:
        assert response.json()["error"]["code"] == "invalid_tool_output"
    assert not serving._transcript._turns.get("disputed")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("call", [False, True])
def test_native_stop_spellings_are_data_not_implicit_text_stops(stream, call, tmpl):
    eos = "<|end_of_text|>"
    literal = "before " + EOT + " " + eos + " after"
    body = "```\n" + literal + "\n```"
    raw = (_EDIT + _OPEN + _PARAM + literal + _CLOSE + _END) if call else _USER + body
    client, serving = client_for(raw, template=tmpl)
    serving._constrain_atem = True
    # Emit the terminator spellings as ordinary IDs, not the native stop IDs.
    header = _EDIT if call else _USER
    hids = tmpl._hf.encode(header, add_special_tokens=False)
    ids = hids + [
        i
        for c in raw[len(header) :]
        for i in tmpl._hf.encode(c, add_special_tokens=False)
    ]
    serving._stops = [eos, EOT]
    serving._content_specials = [eos]
    serving._runtime._outputs[0].update(
        gen_ids=ids,
        completion_tokens=len(ids),
        matched_stop="",
        atem_channel_headers=[[len(hids) - 1, "edit.edit" if call else "user"]],
        atem_body_spans=[[len(hids), len(ids), "edit.edit"]] if call else [],
    )
    response = client.post(
        "/v1/chat/completions", json=dict(request({}, stream), session_id="literal")
    )
    message, finish = response_message(response, stream)
    if call:
        assert finish == "tool_calls"
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
            "q": literal
        }
    else:
        assert finish == "stop"
        assert message["content"] == body
    assert serving._transcript._turns["literal"][0]["ids"] == ids


def test_explicit_visible_stop_and_legacy_special_cleaning_remain_enabled(tmpl):
    eos = "<|end_of_text|>"
    for constrained, expected in [(False, "before"), (True, "before" + eos + " after")]:
        text = "before" + eos + " after!discard"
        client, serving = client_for(_USER + text, template=tmpl)
        serving._constrain_atem = constrained
        hids = tmpl._hf.encode(_USER, add_special_tokens=False)
        ids = hids + [
            i for c in text for i in tmpl._hf.encode(c, add_special_tokens=False)
        ]
        serving._runtime._outputs[0].update(
            gen_ids=ids,
            completion_tokens=len(ids),
            matched_stop="",
            atem_channel_headers=[[len(hids) - 1, "user"]],
            atem_body_spans=[],
        )
        serving._stops = [eos, EOT]
        serving._content_specials = [eos]
        response = client.post(
            "/v1/chat/completions", json=dict(request({}, False), stop="!")
        )
        assert response_message(response, False)[0]["content"] == expected


@pytest.mark.parametrize("stream", [False, True])
def test_real_parameter_still_protects_apparent_channel_and_markdown(stream, tmpl):
    literal = _NEXT + _SELF + "fake\n```"
    raw = _EDIT + _OPEN + _PARAM + literal + _CLOSE + _END
    client, serving = client_for(raw, template=tmpl)
    serving._constrain_atem = True
    head = tmpl._hf.encode(_EDIT, add_special_tokens=False)
    ids = head + tmpl._hf.encode(raw[len(_EDIT) :], add_special_tokens=False)
    serving._runtime._outputs[0].update(
        gen_ids=ids,
        completion_tokens=len(ids),
        matched_stop="",
        atem_channel_headers=[[len(head) - 1, "edit.edit"]],
        atem_body_spans=[[len(head), len(ids), "edit.edit"]],
    )
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    message, reason = response_message(response, stream)
    assert reason == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "q": literal
    }
