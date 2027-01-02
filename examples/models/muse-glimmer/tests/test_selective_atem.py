# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""HTTP extraction on genuine Glimmer IDs with synthetic native terminal receipts."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from executorch.examples.models.muse_glimmer.serving.chat_template import (
    MuseGlimmerChatTemplate,
)
from executorch.examples.models.muse_glimmer.serving.framing import (
    ASSISTANT_HEADER,
    EOM,
    MESSAGE_CONTROL,
)
from executorch.examples.models.muse_glimmer.serving.selective_atem import (
    build_descriptor,
    extract_selective,
    native_channels,
)
from executorch.examples.models.muse_glimmer.serving.stream_parser import (
    MuseGlimmerToolReasoningParser,
    SelectiveInitialParser,
)
from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (
    ToolOutputError,
)
from executorch.examples.models.muse_glimmer.serving.worker_extension import AtemResult
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    client_for,
    request,
    response_message,
)


@pytest.fixture(scope="module")
def tmpl():
    path = os.environ.get("MUSE_GLIMMER_HF_DIR")
    if not path:
        pytest.skip("set MUSE_GLIMMER_HF_DIR to the local Glimmer HF tokenizer")
    return MuseGlimmerChatTemplate(Path(path), assistant_header=ASSISTANT_HEADER)


class Trace:
    def __init__(self, tmpl):
        self.hf = tmpl._hf
        self.ids, self.headers, self.spans = [], [], []

    def add(self, text):
        self.ids.extend(self.hf.encode(text, add_special_tokens=False))

    def header(self, name, *, dedicated=True):
        if self.ids:
            self.add(EOM + ASSISTANT_HEADER)
        self.add(" to=" + name)
        if dedicated:
            self.headers.append([len(self.ids), name])
            self.add(MESSAGE_CONTROL)
        else:
            for c in MESSAGE_CONTROL:
                self.add(c)

    def body(self, value="hello", wire="edit.edit"):
        a = len(self.ids)
        self.add(
            '<atem:function_calls>\n<atem:invoke name="'
            + wire
            + '">\n<atem:parameter name="q">'
            + value
            + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        )
        self.spans.append([a, len(self.ids), wire])

    def http(self, tmpl, stream, finish="stop", **changes):
        text = self.hf.decode(
            self.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        client, serving = client_for(text, template=tmpl)
        serving._constrain_atem = True
        opts = {
            "gen_ids": self.ids,
            "atem_channel_headers": self.headers,
            "atem_body_spans": self.spans,
            "completion_tokens": len(self.ids),
            "finish_reason": finish,
            "matched_stop": "",
        }
        opts.update(changes)
        serving._runtime._outputs[0].update(opts)
        req = request({"properties": {"q": {"type": "string"}}}, stream)
        if "stop" in changes:
            req["stop"] = changes["stop"]
        response = client.post(
            "/v1/chat/completions", json=dict(req, session_id="selected")
        )
        return response, serving


@pytest.mark.parametrize(
    "finish, stops, expected_visible",
    [
        ("stop", ["note"], None),
        ("stop", [" STOP"], "First."),
        ("length", [], "First. STOP"),
    ],
)
def test_unresolved_suffix_is_never_replayed(tmpl, finish, stops, expected_visible):
    from executorch.examples.llm_server.python.serving_chat import ToolContext

    t = Trace(tmpl)
    t.header("commentary")
    t.add("First. STOP")
    t.header("self")
    t.add("A note.")
    raw = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason=finish,
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=AtemResult([], t.headers, unresolved_self_transition=True),
    )
    ctx = ToolContext(schemas={})
    if expected_visible is None:
        # A stop spelling in private reasoning is not an earlier visible stop.
        with pytest.raises(ToolOutputError, match="Unresolved quoted transition"):
            extract_selective(t.hf, set(), "", raw, stats, ctx, stops)
    else:
        calls, _, visible = extract_selective(t.hf, set(), "", raw, stats, ctx, stops)
        assert calls == [] and visible == expected_visible
    assert ctx.skip_replay


def _open_quotation(tmpl, *tail, finish="stop", stops=()):
    """Extract a turn whose last authenticated message left a fence open."""
    from executorch.examples.llm_server.python.serving_chat import ToolContext

    t = Trace(tmpl)
    t.header("commentary")
    t.add("Preparing.")
    t.header("self")
    t.add("Notes:\n```text\nOutline STOP.")
    for text in tail:
        t.add(text)
    raw = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason=finish,
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=AtemResult([], t.headers, unresolved_self_transition=True),
    )
    ctx = ToolContext(schemas={})
    result = extract_selective(t.hf, {"edit.edit"}, "", raw, stats, ctx, list(stops))
    assert ctx.skip_replay
    return result


_REPLY = EOM + ASSISTANT_HEADER + " to=user" + MESSAGE_CONTROL


@pytest.mark.parametrize("recipient", ["user", "commentary"])
@pytest.mark.parametrize(
    "stops,visible",
    [((), "Preparing.\n\nAnswer. STOP"), ((" STOP",), "Preparing.\n\nAnswer.")],
)
def test_reply_behind_an_open_quotation(tmpl, recipient, stops, visible):
    # Ordinary tokens that spell a terminator are part of the answer.
    spelled = tuple(EOM) if not stops else ()
    calls, reasoning, content = _open_quotation(
        tmpl,
        _REPLY.replace("user", recipient) + "Answer. STOP",
        *spelled,
        stops=stops,
    )
    assert calls == [] and reasoning == "Notes:\n```text\nOutline STOP."
    assert content == visible + "".join(spelled)


@pytest.mark.parametrize(
    "tail",
    [
        (_REPLY.removesuffix(MESSAGE_CONTROL), *MESSAGE_CONTROL, "Answer."),
        (*EOM, _REPLY.removeprefix(EOM) + "Answer."),
        (EOM + " to=user" + MESSAGE_CONTROL + "Answer.",),
        (_REPLY + "Answer." + EOM,),
        (_REPLY + "One." + _REPLY + "Two.",),
        (_REPLY.replace("user", "self") + "More notes.",),
        (_REPLY.replace("user", "edit.edit") + "Answer.",),
    ],
    ids=[
        "spelled_message",
        "spelled_terminator",
        "bare_header",
        "ends_in_eom",
        "two_messages",
        "self",
        "tool",
    ],
)
def test_other_open_quotations_stay_unresolved(tmpl, tail):
    with pytest.raises(ToolOutputError, match="Unresolved quoted transition"):
        _open_quotation(tmpl, *tail)


def test_length_cutoff_keeps_an_open_quotation_private(tmpl):
    calls, _, content = _open_quotation(tmpl, _REPLY + "Answer.", finish="length")
    assert calls == [] and content == "Preparing."


@pytest.mark.parametrize(
    "origin, later_tool",
    [(0, True), (2, True), (99, True), (True, True), (1, False)],
)
def test_disputed_set_needs_a_verified_self_origin_and_a_tool(tmpl, origin, later_tool):
    from executorch.examples.llm_server.python.serving_chat import ToolContext

    t = Trace(tmpl)
    t.header("commentary")
    t.add("Starting.")
    t.header("self")
    t.add("Private note.")
    if later_tool:
        t.header("edit.edit")
        t.body("section")
    else:
        t.header("user")
        t.add("Done.")
    text = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason="stop",
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=AtemResult(
            t.spans,
            t.headers,
            unresolved_self_transition=True,
            tool_set_from_self=origin,
        ),
    )
    with pytest.raises(ToolOutputError, match="committed worker provenance"):
        extract_selective(
            t.hf, {"edit.edit"}, "", text, stats, ToolContext(schemas={}), []
        )


def test_a_disputed_set_can_also_contain_only_an_earlier_real_call(tmpl):
    from executorch.examples.llm_server.python.serving_chat import ToolContext
    from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (
        ToolSchema,
    )

    t = Trace(tmpl)
    t.header("edit.edit")
    t.body("section")
    t.header("self")
    t.add("Private note.")
    t.header("user")
    t.add("Closing note.")
    text = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason="stop",
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=AtemResult(
            t.spans, t.headers, unresolved_self_transition=True, tool_set_from_self=1
        ),
    )
    # This receipt reports an incomplete set independently of where the one
    # sealed body was. The later visible message must not authorize that subset.
    ctx = ToolContext(schemas={"edit.edit": ToolSchema({"type": "object"})})
    with pytest.raises(ToolOutputError, match="incomplete tool set"):
        extract_selective(t.hf, {"edit.edit"}, "", text, stats, ctx, [])
    assert ctx.skip_replay


@pytest.mark.parametrize("role", ["user", "self", "commentary"])
@pytest.mark.parametrize(
    "ids,shown,lossy",
    [
        ([169, 224], "\ufffd", True),  # E2 82, incomplete at length
        ([169, 224, 70], "\ufffdZ", True),
        ([12], "\ufffd", True),  # FF
        ([183, 253, 234, 245], "🌗", False),  # one scalar across four pieces
    ],
)
def test_terminal_proves_utf8_in_reserved_channel(tmpl, role, ids, shown, lossy):
    preamble = f" to={role}{MESSAGE_CONTROL}"
    stats = SimpleNamespace(
        generated_token_ids=ids,
        completion_tokens=len(ids),
        finish_reason="length",
        cancelled=False,
        model_result=AtemResult([], [], [(0, len(shown), role)], 1),
    )
    ctx = SimpleNamespace(skip_replay=False)
    records, pending = native_channels(
        tmpl._hf, set(), preamble, shown, stats, context=ctx
    )
    assert records == [(role, shown, False)] and not pending
    assert ctx.skip_replay is lossy
    # The replacement is not a wildcard: changing valid surrounding text or
    # claiming the bytes belonged to a different channel still fails closed.
    with pytest.raises(ToolOutputError):
        native_channels(tmpl._hf, set(), preamble, shown + "!", stats)
    stats.model_result = AtemResult([], [], [(0, len(shown), "hidden")], 1)
    with pytest.raises(ToolOutputError):
        native_channels(tmpl._hf, set(), preamble, shown, stats)


@pytest.mark.parametrize(
    "suffix, allowed_at_length",
    [
        ([183], True),  # F0
        ([183, 253], True),  # F0 9F
        ([183, 253, 234], True),  # F0 9F 8C; next byte would complete 🌗
        ([245], False),  # a lone continuation
        ([180, 253], True),  # ED 9F is a viable prefix
        ([180, 254], False),  # ED A0 could only encode a surrogate
        ([167, 253], False),  # E0 9F is overlong
        ([187, 238], False),  # F4 90 exceeds U+10FFFF
        ([12], False),  # FF: invalid even at EOF
        ([169, 224, 70, 183], False),  # invalid interior followed by a legal prefix
    ],
)
def test_partial_tool_scalar_requires_a_length_limited_unsealed_body(
    tmpl, suffix, allowed_at_length
):
    preamble = f" to=edit.edit{MESSAGE_CONTROL}"
    t = Trace(tmpl)
    t.add(
        '<atem:function_calls><atem:invoke name="edit.edit"><atem:parameter name="q">'
    )
    t.ids.extend(suffix)
    text = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    ctx = SimpleNamespace(skip_replay=False)
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason="length",
        completion_tokens=len(t.ids),
        generated_token_ids=t.ids,
        model_result=AtemResult([], [], [], 1),
    )
    args = (t.hf, {"edit.edit"}, preamble, text, stats)
    if allowed_at_length:
        records, pending = native_channels(*args, context=ctx)
        assert records == [("edit.edit", "", False)] and not pending
    else:
        with pytest.raises(ToolOutputError, match="Invalid UTF-8"):
            native_channels(*args, context=ctx)
    assert ctx.skip_replay
    # An asserted completed span cannot make the same source bytes valid.
    stats.model_result = AtemResult([[0, len(t.ids), "edit.edit"]], [], [], 1)
    with pytest.raises(ToolOutputError):
        native_channels(*args)
    # And a length-limited body cannot acquire a visible range on the wire.
    stats.model_result = AtemResult([], [], [(0, len(text), "user")], 1)
    with pytest.raises(ToolOutputError):
        native_channels(*args)


@pytest.mark.parametrize("stream", [False, True])
def test_later_tool_utf8_cutoff_withholds_even_the_previous_call(tmpl, stream):
    t = Trace(tmpl)
    t.header("edit.edit")
    t.body("completed")
    t.header("edit.edit")
    t.add(
        '<atem:function_calls><atem:invoke name="edit.edit"><atem:parameter name="q">'
    )
    t.ids.extend([183, 253])
    resp, serving = t.http(tmpl, stream, finish="length")
    message, finish = response_message(resp, stream)
    assert (
        finish == "length"
        and not message.get("tool_calls")
        and not message.get("content")
    )
    assert serving._transcript._turns["selected"][0]["ids"] is None


@pytest.mark.parametrize("stream", [False, True])
def test_lossy_tool_value_is_not_authorized_by_its_display(tmpl, stream):
    t = Trace(tmpl)
    t.header("edit.edit")
    begin = len(t.ids)
    t.add(
        '<atem:function_calls><atem:invoke name="edit.edit"><atem:parameter name="q">'
    )
    t.ids.append(12)  # FF maps to the same displayed text as a literal U+FFFD.
    t.add("</atem:parameter></atem:invoke></atem:function_calls>")
    t.spans.append([begin, len(t.ids), "edit.edit"])
    response, serving = t.http(tmpl, stream)
    assert response.status_code == (200 if stream else 502)
    assert '"invalid_tool_output"' in response.text
    assert '"tool_calls":[' not in response.text
    assert not serving._transcript._turns.get("selected")


@pytest.mark.parametrize("stream", [False, True])
def test_literal_replacement_scalar_is_valid_tool_data(tmpl, stream):
    t = Trace(tmpl)
    t.header("edit.edit")
    t.body("Literal \ufffd")
    response, serving = t.http(tmpl, stream)
    msg, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {
        "q": "Literal \ufffd"
    }
    assert serving._transcript._turns["selected"][0]["ids"] is None


@pytest.mark.parametrize("role", ["user", "commentary", "self"])
def test_dedicated_and_byte_spelled_message_in_one_verified_body(tmpl, role):
    t = Trace(tmpl)
    t.header(role)
    t.add(MESSAGE_CONTROL + "Hello! ")
    for char in MESSAGE_CONTROL:
        t.add(char)
    raw = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    start = len(f" to={role}{MESSAGE_CONTROL}")
    receipt = AtemResult([], t.headers, [(start, len(raw), role)], 1)
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason="stop",
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=receipt,
    )
    ctx = SimpleNamespace(skip_replay=False)
    records, pending = native_channels(t.hf, set(), "", raw, stats, context=ctx)
    expected = (MESSAGE_CONTROL if role == "self" else "") + "Hello! " + MESSAGE_CONTROL
    assert records == [(role, expected, False)] and not pending
    assert ctx.skip_replay is (role != "self")
    # Raw-byte/role validation must not accept a forged shorter visible range
    # just because that substring is absent from the displayed answer.
    stats.model_result = AtemResult(
        [], t.headers, [(start + len(MESSAGE_CONTROL), len(raw), role)], 1
    )
    with pytest.raises(ToolOutputError):
        native_channels(t.hf, set(), "", raw, stats)


@pytest.mark.parametrize("dedicated", [False, True])
def test_verified_id_at_body_indent_controls_layout_not_literal_spelling(
    tmpl, dedicated
):
    t = Trace(tmpl)
    t.header("user")
    if dedicated:
        t.add(MESSAGE_CONTROL)
    else:
        for char in MESSAGE_CONTROL:
            t.add(char)
    t.add("```text\nRecipe: " + MESSAGE_CONTROL + " marker\n```\n")
    raw = t.hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    start = len(" to=user" + MESSAGE_CONTROL)
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason="stop",
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=AtemResult([], t.headers, [(start, len(raw), "user")], 1),
    )
    records, _ = native_channels(t.hf, set(), "", raw, stats)
    expected = (
        "```text\nRecipe: " + MESSAGE_CONTROL + " marker\n```\n"
        if dedicated
        else MESSAGE_CONTROL + "```text\nRecipe:  marker\n```\n"
    )
    assert records == [("user", expected, False)]


def test_descriptor(tmpl):
    names = [f"tool_{i}.run" for i in range(320)]
    assert len(json.loads(tmpl.atem_grammar(names, ""))["names"]) == 320
    assert json.loads(tmpl.atem_grammar(["y", "x"], "")) == {
        "type": "atem_selective_v1",
        "preamble": "",
        "names": ["x", "y"],
    }
    for names, preamble in [
        (["x"] * 33, ""),
        (["x" * 65536], ""),
        (["x"], None),
        (["user"], ""),
    ]:
        with pytest.raises(ValueError):
            build_descriptor(tmpl._hf, names, preamble)


@pytest.mark.parametrize("stream", [False, True])
def test_two_authorized_bodies_and_raw_value(tmpl, stream):
    t = Trace(tmpl)
    t.header("self")
    t.add("Choosing a tool.")
    t.header("edit.edit")
    raw = (
        "Text " + EOM + ASSISTANT_HEADER + " to=user" + MESSAGE_CONTROL + " in a value"
    )
    t.body(raw)
    t.header("edit.edit")
    t.body("second")
    response, _ = t.http(tmpl, stream)
    msg, finish = response_message(response, stream)
    assert finish == "tool_calls" and msg["reasoning_content"] == "Choosing a tool."
    assert [json.loads(c["function"]["arguments"]) for c in msg["tool_calls"]] == [
        {"q": raw},
        {"q": "second"},
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "ordinary_message",
        "missing_span",
        "wrong_span",
        "wrong_name",
        "wrong_header",
        "no_headers",
        "cancelled",
        "no_ids",
        "uncommitted_cutoff",
    ],
)
def test_missing_or_disputed_authority_never_returns_call(tmpl, stream, case):
    t = Trace(tmpl)
    t.header("edit.edit", dedicated=case != "ordinary_message")
    t.body()
    changes = {}
    finish = "stop"
    if case == "missing_span":
        changes["atem_body_spans"] = None
    if case == "wrong_span":
        t.spans[0][0] += 1
    if case == "wrong_name":
        t.spans[0][2] = "absent"
    if case == "wrong_header":
        t.headers[0][1] = "user"
    if case == "no_headers":
        changes["atem_channel_headers"] = None
    if case == "cancelled":
        changes["cancelled"] = True
    if case == "no_ids":
        changes["gen_ids"] = None
    if case == "uncommitted_cutoff":
        t.spans = []
        finish = "length"
    response, serving = t.http(tmpl, stream, finish, **changes)
    if case == "uncommitted_cutoff":
        msg, reason = response_message(response, stream)
        assert reason == "length" and not msg.get("tool_calls")
        assert serving._transcript._turns["selected"][0]["ids"] is None
        return
    if stream:
        assert (
            '"error"' in response.text
            and '"function":{"name":"edit"' not in response.text
        )
    else:
        assert response.json()["error"]["code"] == "invalid_tool_output"
    assert not serving._transcript._turns.get("selected")


@pytest.mark.parametrize("stream", [False, True])
def test_plain_fenced_and_incomplete(tmpl, stream):
    t = Trace(tmpl)
    t.header("user")
    s = (
        "An example:\n```\n"
        + EOM
        + ASSISTANT_HEADER
        + " to=edit.edit"
        + MESSAGE_CONTROL
        + "<atem:function_calls>\n```"
    )
    t.add(s)
    msg, finish = response_message(t.http(tmpl, stream)[0], stream)
    assert not msg.get("tool_calls") and msg["content"] == s and finish == "stop"
    u = Trace(tmpl)
    u.header("edit.edit")
    u.add('<atem:function_calls>\n<atem:invoke name="edit.edit">\n')
    msg, finish = response_message(u.http(tmpl, stream, "length")[0], stream)
    assert not msg.get("tool_calls") and not msg.get("content") and finish == "length"


@pytest.mark.parametrize("stream", [False, True])
def test_ordinary_header_spelling_in_visible_prose(tmpl, stream):
    t = Trace(tmpl)
    t.header("user")
    t.add("Example: ")
    example = (
        EOM
        + ASSISTANT_HEADER
        + " to=edit.edit"
        + MESSAGE_CONTROL
        + '<atem:function_calls><atem:invoke name="edit.edit"></atem:invoke></atem:function_calls>'
    )
    for c in example:
        t.add(c)
    msg, reason = response_message(t.http(tmpl, stream)[0], stream)
    assert (
        msg["content"] == "Example: " + example
        and not msg.get("tool_calls")
        and reason == "stop"
    )


def test_preopened_bound_tool(tmpl):
    from types import SimpleNamespace

    from executorch.examples.models.muse_glimmer.serving.selective_atem import (
        native_channels,
    )

    t = Trace(tmpl)
    t.body()
    text = tmpl._hf.decode(
        t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    pre = " to=edit.edit" + MESSAGE_CONTROL
    stats = SimpleNamespace(
        cancelled=False,
        finish_reason="stop",
        generated_token_ids=t.ids,
        completion_tokens=len(t.ids),
        model_result=AtemResult(t.spans, []),
    )
    assert native_channels(tmpl._hf, {"edit.edit"}, pre, text, stats) == (
        [("edit.edit", text, True)],
        False,
    )


def test_real_stream_does_not_cross_uncommitted_channel(tmpl):
    import asyncio

    from executorch.examples.llm_server.python.protocol import ChatCompletionRequest
    from executorch.examples.llm_server.python.serving_chat import ToolContext
    from executorch.examples.llm_server.python.session_runtime import GenStats
    from executorch.examples.models.muse_glimmer.serving.tool_parsers.schema import (
        ToolSchema,
    )

    async def run():
        t = Trace(tmpl)
        t.header("self")
        t.add("Planning now. ")
        first = tmpl._hf.decode(
            t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        t.header("edit.edit")
        t.body("second")
        rest = tmpl._hf.decode(
            t.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )[len(first) :]
        waiting, release = asyncio.Event(), asyncio.Event()
        stats = GenStats(completion_tokens=len(t.ids), finish_reason="stop")

        async def generation():
            yield first
            yield rest
            waiting.set()
            await release.wait()
            stats.generated_token_ids = t.ids
            stats.model_result = AtemResult(t.spans, t.headers)

        _, serving = client_for("", template=tmpl)
        serving._constrain_atem = True
        req = ChatCompletionRequest(**request({}, True))
        ctx = ToolContext(schemas={"edit": ToolSchema({})}, terminal_stats=stats)
        g = serving._stream(req, "", [], generation(), stats, ctx)
        assert '"role":"assistant"' in await anext(g)
        assert "Planning now." in await anext(g)
        task = asyncio.create_task(anext(g))
        await asyncio.wait_for(waiting.wait(), 2)
        assert not task.done()
        release.set()
        suffix = await task + "".join([x async for x in g])
        assert '"function":{"name":"edit"' in suffix

    asyncio.run(run())


def test_safe_stream_prefix_boundary():
    for name, field in [("user", "content"), ("self", "reasoning_content")]:
        parser = SelectiveInitialParser(MuseGlimmerToolReasoningParser())
        assert not list(parser.feed(" to=" + name))
        early = list(parser.feed(MESSAGE_CONTROL + "Already visible. "))
        assert "Already visible." in "".join(getattr(d, field) or "" for d in early)
        assert not list(
            parser.feed(EOM + ASSISTANT_HEADER + " to=user" + MESSAGE_CONTROL + "later")
        )
