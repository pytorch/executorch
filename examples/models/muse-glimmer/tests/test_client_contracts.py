# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Cross-client regressions derived from SGLang and vLLM Muse-Glimmer contracts."""

import asyncio
import json
import random

import pytest

pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")
from executorch.examples.models.muse_glimmer.serving.chat_template import (  # noqa: E402
    MuseGlimmerChatTemplate,
)
from executorch.examples.models.muse_glimmer.serving.stream_parser import (  # noqa: E402
    MuseGlimmerStreamParser,
)
from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (  # noqa: E402
    _atem,
)
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (  # noqa: E402
    client_for,
    request,
    response_message,
)


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
@pytest.mark.parametrize(
    "prefix,suffix", [("", ""), ("after prose:\n", ""), ("Example:\n```xml\n", "\n```")]
)
@pytest.mark.parametrize("real_call", [False, True])
def test_quoted_tool_header_remains_user_content(
    dialect, stream, split, prefix, suffix, real_call
):
    # SGLang: test_pipeline_quoted_header_in_answer_is_not_a_call. A header
    # inside the ongoing user-directed body does not start another message.
    example = (
        prefix
        + "<|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("q", "example")])
        + suffix
    )
    raw = (
        " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>"
        + example
    )
    if real_call:
        raw += "<|eom|><|start|>assistant to=edit.edit<|message|>" + _atem(
            "edit.edit", [("q", "real")]
        )
    client, serving = client_for(raw, split)
    serving.api_dialect = dialect
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert message["content"] == example
    assert message["reasoning_content"] == "Think."
    assert finish == ("tool_calls" if real_call else "stop")
    calls = message.get("tool_calls") or []
    assert [
        (c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls
    ] == ([("edit", {"q": "real"})] if real_call else [])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("recipient", ["self", "user", "edit.edit"])
def test_quoted_header_preserved_without_tools(stream, recipient):
    example = f"<|start|>assistant to={recipient}<|message|>example"
    client, serving = client_for(" to=user<|message|>" + example)
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    body = request({}, stream)
    body.pop("tools")
    response = client.post("/v1/chat/completions", json=body)
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert message["content"] == example
    assert not message.get("reasoning_content")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(
    "value", ["\n```\n", "\n~~~\n", "<|eom|>to=self<|message|>quoted"]
)
def test_skipped_invocation_parameters_cannot_hide_later_real_call(
    stream, wrapped, value
):
    example = _atem("edit.edit", [("q", value)])
    if not wrapped:
        example = example.removeprefix("<atem:function_calls>\n").removesuffix(
            "\n</atem:function_calls>"
        )
    example = "see " + example
    client, _ = client_for(example + "\n" + _atem("edit.edit", [("q", "real")]))
    response = client.post("/v1/chat/completions", json=request({}, stream))
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert message["content"] == example
    assert [json.loads(c["function"]["arguments"]) for c in message["tool_calls"]] == [
        {"q": "real"}
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("placement", ["fence", "parameter"])
def test_plain_chat_keeps_nonterminal_controls_literal(stream, placement):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS
    from executorch.examples.models.muse_glimmer.tests.test_serve import _StubTemplate

    class Template(_StubTemplate):
        def special_tokens(self):
            return list(CONTROLS)

    literal = "<|end|><|channel|><|constrain|>"
    content = (
        "```\n" + literal + "\n```"
        if placement == "fence"
        else _atem("edit.edit", [("q", literal)])
    )
    client, serving = client_for(" to=user<|message|>" + content, template=Template())
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    body = request({}, stream)
    body.pop("tools")
    response = client.post("/v1/chat/completions", json=body)
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert message["content"] == content


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("include", [None, False, True])
@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
def test_null_exclude_leaves_visibility_unset(stream, include, dialect):
    client, serving = client_for(
        " to=self<|message|>thought<|eom|> to=user<|message|>answer"
    )
    serving.api_dialect = dialect
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    body = request({}, stream)
    body.pop("tools")
    body.update(reasoning={"exclude": None}, include_reasoning=include)
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, _ = response_message(response, stream)
    assert message["content"] == "answer"
    assert (message.get("reasoning_content") or "") == (
        "" if include is False else "thought"
    )


@pytest.mark.parametrize("stream", [False, True])
def test_rejected_self_header_in_visible_body_remains_literal(stream):
    content = "hi to=self<|message|>quoted thought"
    client, serving = client_for(" to=final<|message|>" + content + "<|eot|>")
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    body = request({}, stream)
    body.pop("tools")
    body["reasoning"] = {"exclude": True}
    response = client.post("/v1/chat/completions", json=body)
    message, _ = response_message(response, stream)
    assert message["content"] == content
    assert not message.get("reasoning_content")


def test_local_muse_tokenizer_reports_reasoning_tokens():
    import os

    path = os.environ.get("MUSE_GLIMMER_HF_DIR")
    if not path:
        pytest.skip("set MUSE_GLIMMER_HF_DIR to a local Muse tokenizer")
    template = MuseGlimmerChatTemplate(path)
    hf = template._hf
    thought_ids = hf.encode("thinking", add_special_tokens=False)
    ids = (
        hf.encode(" to=self<|message|>", add_special_tokens=False)
        + thought_ids
        + hf.encode("<|eom|> to=user<|message|>answer", add_special_tokens=False)
    )
    assert template.count_reasoning_tokens(ids) == len(thought_ids)


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"include_reasoning": False},
        {"reasoning": {"exclude": True}},
        {
            "include_reasoning": False,
            "reasoning": {"exclude": True},
            "chat_template_kwargs": {"return_reasoning": False},
        },
        {"include_reasoning": True},
    ],
)
def test_reasoning_aliases_across_clients(dialect, stream, options):
    client, serving = client_for(
        " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>42"
    )
    serving.api_dialect = dialect
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    body = request({}, stream)
    body.pop("tools")
    body.update(options)
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, _ = response_message(response, stream)
    assert message["content"] == "42"
    assert (message.get("reasoning_content") or "") == (
        "Think." if options.get("include_reasoning") is True else ""
    )


@pytest.mark.parametrize(
    "options",
    [
        {"include_reasoning": True, "reasoning": {"exclude": True}},
        {"include_reasoning": False, "reasoning": {"exclude": False}},
        {
            "include_reasoning": False,
            "chat_template_kwargs": {"return_reasoning": True},
        },
        {"include_reasoning": True, "chat_template_kwargs": {"return_reasoning": 1}},
        {"include_reasoning": False, "chat_template_kwargs": {"return_reasoning": 0}},
    ],
)
def test_conflicting_visibility_rejected_before_generation(options):
    client, serving = client_for("unused")
    body = request({})
    body.update(options)
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_value"
    assert not serving._runtime.prompts


@pytest.fixture
def counting_template(tmp_path):
    from tokenizers import decoders, models, pre_tokenizers, Tokenizer
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate(alphabet + ["ab"])}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    hf = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        additional_special_tokens=["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
    )
    hf.save_pretrained(tmp_path)
    return MuseGlimmerChatTemplate(str(tmp_path))


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("tools", [False, True])
def test_reasoning_usage_counts_generated_ids_when_hidden(
    counting_template, dialect, stream, include, tools
):
    template = counting_template
    hf = template._hf
    prefix = " to=self<|message|>"
    suffix = "<|eom|><|start|>assistant to=user<|message|>42"
    # Forced generation of separate a/b IDs: re-encoding "ab" would count one.
    ids = (
        hf.encode(prefix, add_special_tokens=False)
        + [hf.get_vocab()["a"], hf.get_vocab()["b"]]
        + hf.encode(suffix, add_special_tokens=False)
    )
    raw = hf.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    client, serving = client_for(raw, 1)
    serving.api_dialect = dialect
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    serving._reasoning_token_counter = template.count_reasoning_tokens
    serving._runtime._outputs[0].update(gen_ids=ids, completion_tokens=len(ids))
    body = request({}, stream)
    if not tools:
        body.pop("tools")
    body.update(include_reasoning=include, stream_options={"include_usage": True})
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, _ = response_message(response, stream)
    assert message["content"] == "42"
    assert (message.get("reasoning_content") or "") == ("ab" if include else "")
    if stream:
        usages = [
            json.loads(line[6:])["usage"]
            for line in response.text.splitlines()
            if line.startswith("data: ")
            and line != "data: [DONE]"
            and json.loads(line[6:]).get("usage")
        ]
        assert len(usages) == 1
        usage = usages[0]
    else:
        usage = response.json()["usage"]
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 2
    assert usage["completion_tokens"] == len(ids)
    assert usage["total_tokens"] == usage["prompt_tokens"] + len(ids)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (" to=self<|message|>abc", 2),
        (" to=self<|message|>é", 2),
        (" to=self<|message|>abc<|eom|> to=self<|message|>de<|eot|>", 4),
        (" to=user<|message|>abc", 0),
        (" to=user<|message|>Example: <|start|>assistant to=self<|message|>abc", 0),
        (
            " to=edit.edit<|message|>"
            + _atem(
                "edit.edit", [("q", "<|eom|><|start|>assistant to=self<|message|>abc")]
            ),
            0,
        ),
    ],
)
def test_reasoning_count_handles_truncation_and_quoted_headers(
    counting_template, raw, expected
):
    ids = counting_template._hf.encode(raw, add_special_tokens=False)
    assert counting_template.count_reasoning_tokens(ids) == expected


def test_unknown_generated_ids_do_not_claim_zero_reasoning(counting_template):
    client, serving = client_for(
        " to=self<|message|>Think.<|eom|> to=user<|message|>42"
    )
    serving._reasoning_token_counter = counting_template.count_reasoning_tokens
    response = client.post("/v1/chat/completions", json=request({}))
    assert response.status_code == 200
    assert response.json()["usage"].get("completion_tokens_details") is None


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("first", ["first", "```", "<|eom|> to=user<|message|>"])
def test_adjacent_tool_blocks_isolate_parameter_framing(dialect, stream, first):
    raw = _atem("edit.edit", [("q", first)]) + _atem("edit.edit", [("q", "second")])
    client, serving = client_for(raw, 1)
    serving.api_dialect = dialect
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert not message.get("content")
    assert [json.loads(c["function"]["arguments"]) for c in message["tool_calls"]] == [
        {"q": first},
        {"q": "second"},
    ]


@pytest.mark.parametrize("dialect", ["openai", "openrouter"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
@pytest.mark.parametrize("prefix", ["Example:\n", ""])
def test_fenced_end_markers_never_execute_examples(dialect, stream, split, prefix):
    example = (
        prefix
        + "```\n<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("q", "example")])
        + "\n```"
    )
    client, serving = client_for(" to=user<|message|>" + example, split)
    serving.api_dialect = dialect
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert not message.get("tool_calls")
    assert not message.get("reasoning_content")
    assert message["content"] == example


async def _timed_tool_stream(
    serving, parts, *, q_type="string", require_q=True, **options
):
    from executorch.examples.llm_server.python.protocol import ChatCompletionRequest

    step = 0

    async def generate(*args, **kwargs):
        nonlocal step
        for text in parts:
            step += 1
            yield text
        step += 1  # EOF, not just the last generated token.

    serving._runtime.generate_stream = generate
    body = request(
        {"properties": {"q": {"type": q_type}}, "required": ["q"] if require_q else []},
        stream=True,
    )
    stream = await serving.create(ChatCompletionRequest(**body, **options))
    events = []
    async for event in stream:
        if event == "data: [DONE]\n\n":
            break
        events.append((step, json.loads(event.removeprefix("data: "))))
    await stream.aclose()
    return events


def _streamed_text(events, field="content", *, through=None):
    return "".join(
        choice["delta"].get(field, "")
        for step, event in events
        if through is None or step <= through
        for choice in event.get("choices", [])
    )


@pytest.mark.parametrize(
    "leading", ["", "\n", "\n   "], ids=["no-blank", "blank", "blank-and-indent"]
)
def test_tool_stream_releases_unambiguous_opening_fence(leading):
    _, serving = client_for("")
    example = "<|eom|> to=edit.edit<|message|>" + _atem("edit.edit", [("q", "sample")])
    parts = [leading + "```text\nHel", "lo, café.\n" + example, "\n```\nDone."]
    events = asyncio.run(_timed_tool_stream(serving, parts))

    assert _streamed_text(events, through=1) == "```text\nHel"
    assert (
        _streamed_text(events) == "```text\nHello, café.\n" + example + "\n```\nDone."
    )
    assert not any(
        c["delta"].get("tool_calls") for _, e in events for c in e["choices"]
    )
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("opening", [["`pip"], ["`", "pip"]], ids=["whole", "split"])
def test_tool_stream_releases_disambiguated_inline_backtick(opening):
    _, serving = client_for("")
    parts = [" to=user<|message|>", *opening, " install` works."]
    events = asyncio.run(_timed_tool_stream(serving, parts))

    # Once 'pip' arrives, neither a closing backtick nor a newline is needed.
    assert _streamed_text(events, through=len(parts) - 1) == "`pip"
    assert _streamed_text(events) == "`pip install` works."
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("return_reasoning", [True, False])
def test_tool_enabled_final_answer_streams_before_eof(return_reasoning):
    _, serving = client_for("")
    parts = [
        " to=self<|message|>private<|eom|> to=user<|message|>One",
        " two",
        " three",
    ]
    events = asyncio.run(
        _timed_tool_stream(
            serving, parts, chat_template_kwargs={"return_reasoning": return_reasoning}
        )
    )
    assert _streamed_text(events, through=1) == "One"
    assert _streamed_text(events, through=2) == "One two"
    assert (
        _streamed_text(events, through=3) == _streamed_text(events) == "One two three"
    )
    assert _streamed_text(events, "reasoning_content") == (
        "private" if return_reasoning else ""
    )
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "tool,parameter,q_type",
    [
        ("edit.edit", "q", "string"),
        ("unknown", "q", "string"),
        ("edit.edit", "typo", "string"),
        ("edit.edit", "q", "integer"),
    ],
    ids=["valid", "unknown-tool", "missing-required-q", "wrong-argument-type"],
)
def test_tool_stream_buffers_split_invocation_until_validation(tool, parameter, q_type):
    _, serving = client_for("")
    value = "<|eom|> to=self<|message|>secret"
    before_invoke, rest = _atem(tool, [(parameter, value)]).split("<atem:inv", 1)
    parts = [
        "Intro",
        "<|eom|> to=edit.edit<|message|><at",
        "em:",
        before_invoke.removeprefix("<atem:") + "<atem:inv",
        rest,
    ]
    parts.append("<|eom|> to=user<|message|>Tail")
    events = asyncio.run(_timed_tool_stream(serving, parts, q_type=q_type))
    eof = len(parts) + 1
    choices = [(step, e["choices"][0]) for step, e in events if "choices" in e]
    assert _streamed_text(events, through=1) == "Intro"
    assert _streamed_text(events, through=len(parts)) == "Intro"
    calls = [
        (step, tc) for step, c in choices for tc in c["delta"].get("tool_calls", [])
    ]
    assert all("reasoning_content" not in c["delta"] for _, c in choices)
    if tool == "edit.edit" and parameter == "q" and q_type == "string":
        assert _streamed_text(events) == "Intro\n\nTail"
        [(step, tc)] = calls
        assert step == eof and json.loads(tc["function"]["arguments"]) == {"q": value}
        assert tc["function"]["name"] == "edit"
        assert choices[-1][1]["finish_reason"] == "tool_calls"
    else:
        assert _streamed_text(events) == "Intro"
        assert not calls
        assert events[-1][1]["error"]["code"] == "invalid_tool_output"
        assert not any("finish_reason" in c for _, c in choices)


@pytest.mark.parametrize(
    "parts,expected",
    [
        (["x", " <", " ", "2", " is correct."], "x < 2 is correct."),
        (["<", " ", "5", " minutes."], "< 5 minutes."),
        (["Start <|spec", "ial|>", "discard"], "Start"),
        pytest.param(
            ["The latch is closed. \t<|special|> \n", "discard"],
            "The latch is closed.",
            id="sentence-with-special",
        ),
        pytest.param(
            ["The latch is closed. \t", "<|special|> \n", "discard"],
            "The latch is closed.",
            id="sentence-then-special",
        ),
    ],
)
def test_tool_stream_resolves_split_specials_before_eof(parts, expected):
    _, serving = client_for("")
    serving._content_specials = ["<|special|>"]
    parts = [" to=user<|message|>", *parts]
    events = asyncio.run(_timed_tool_stream(serving, parts))
    assert _streamed_text(events) == expected
    assert _streamed_text(events, through=len(parts)) == expected
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "parts",
    [["look <image> here"], ["look <", "image", "> here"]],
    ids=["whole", "split"],
)
def test_tool_stream_uses_earliest_overlapping_special(parts):
    client, serving = client_for("".join(parts))
    serving._content_specials = ["<image>", "image"]
    assert _tool_reply(client, stream=False) == ("look", "", [], "stop")
    events = asyncio.run(_timed_tool_stream(serving, parts))
    assert "look".startswith(_streamed_text(events, through=len(parts) - 1))
    assert _streamed_text(events) == "look"
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("split", [1, 7, 10000])
@pytest.mark.parametrize(
    "prefix,ending",
    [
        ("    ```\n to=user<|message|>answer", "TAIL"),
        ("    ```\n```\n to=self<|message|>PRIVATE\n```\n", "```\n```\n\nTAIL"),
    ],
)
def test_tool_stream_matches_buffered_after_indented_fence(prefix, ending, split):
    raw = (
        prefix
        + "<|eom|><|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [])
        + "<|eom|><|start|>assistant to=user<|message|>TAIL"
    )
    contents = []
    for stream in (False, True):
        client, _ = client_for(raw, split)
        body = request({}, stream)
        body["include_reasoning"] = False
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200
        message, finish = response_message(response, stream)
        assert finish == "tool_calls"
        [call] = message["tool_calls"]
        assert call["function"]["name"] == "edit"
        assert not message.get("reasoning_content")
        assert "PRIVATE" not in message["content"]
        assert message["content"].endswith(ending)
        contents.append(message["content"])
    assert contents[0] == contents[1]


_OPEN_FENCE = " to=self<|message|>Draft notes:\n```text\nOutline STOP."
_NEXT = "<|eom|><|start|>assistant to="
_EDIT = _NEXT + "edit.edit<|message|>" + _atem("edit.edit", [("q", "real")])


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("stop,expected", [(None, "Done.STOP"), ("STOP", "Done.")])
def test_reply_after_an_open_reasoning_fence(
    stream, split, tools, include, stop, expected
):
    client, serving = client_for(
        _OPEN_FENCE + _NEXT + "user<|message|>Done.STOP", split
    )
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    body = request({}, stream)
    if not tools:
        body.pop("tools")
    body.update(include_reasoning=include, stop=stop)
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert message["content"] == expected
    assert (message.get("reasoning_content") or "") == (
        "Draft notes:\n```text\nOutline STOP." if include else ""
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", [1, 7, 10000])
def test_quoted_reply_before_a_real_call_stays_private(stream, split):
    # Removing the call must not make the quotation look like the last message.
    quoted = _NEXT + "user<|message|>An example.\n```\n"
    client, _ = client_for(_OPEN_FENCE + quoted + _EDIT, split)
    response = client.post("/v1/chat/completions", json=request({}, stream))
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert [json.loads(c["function"]["arguments"]) for c in message["tool_calls"]] == [
        {"q": "real"}
    ]
    assert not message["content"]
    assert message["reasoning_content"] == (
        _OPEN_FENCE.removeprefix(" to=self<|message|>") + quoted
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
@pytest.mark.parametrize("earlier", ["", "call", "commentary"])
def test_tool_message_in_an_open_reasoning_fence_is_not_dropped_silently(
    stream, finish_reason, earlier
):
    raw = _OPEN_FENCE + _EDIT
    if earlier == "call":
        raw = _EDIT.removeprefix("<|eom|>") + _NEXT + raw.removeprefix(" to=")
    elif earlier == "commentary":
        raw = _OPEN_FENCE + _NEXT + "commentary<|message|>Saving." + _EDIT
    client, serving = client_for(raw)
    serving._runtime._outputs[0].update(finish_reason=finish_reason, matched_stop="")
    response = client.post("/v1/chat/completions", json=request({}, stream))
    assert '"tool_calls":[' not in response.text
    if finish_reason == "length":
        message, finish = response_message(response, stream)
        assert finish == "length" and not message["content"]
    elif stream:
        *_, error, done = response.text.split("\n\n")[:-1]
        assert done == "data: [DONE]"
        assert json.loads(error[6:])["error"]["code"] == "invalid_tool_output"
        assert '"finish_reason"' not in response.text
    else:
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "invalid_tool_output"


@pytest.mark.parametrize("return_reasoning", [True, False])
def test_tool_stream_reasoning_before_eof_with_unused_stop(return_reasoning):
    _, serving = client_for("")
    parts = [
        " to=self<|message|>Compare",
        " the routes.",
        "<|eom|> to=user<|message|>Take the left path.",
    ]
    events = asyncio.run(
        _timed_tool_stream(
            serving,
            parts,
            stop="UNUSED",
            chat_template_kwargs={"return_reasoning": return_reasoning},
        )
    )
    early = _streamed_text(events, "reasoning_content", through=len(parts))
    assert bool(early) == return_reasoning
    assert not _streamed_text(events, through=len(parts))  # Even a safe prefix waits.
    assert _streamed_text(events, "reasoning_content") == (
        "Compare the routes." if return_reasoning else ""
    )
    assert _streamed_text(events) == "Take the left path."
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("prefilled", [False, True], ids=["generated", "prefilled"])
def test_tool_stream_releases_reasoning_past_hidden_paragraph_stop(prefilled):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS
    from executorch.examples.models.muse_glimmer.tests.test_serve import _StubTemplate

    message, eom = CONTROLS[1], CONTROLS[5]
    header = " to=self" + message

    class Template(_StubTemplate):
        def generation_preamble(self, template_kwargs=None, tools=None):
            return header if prefilled else ""

        def render(self, messages, tools=None, template_kwargs=None):
            return self.assistant_header() + self.generation_preamble()

    _, serving = client_for("", template=Template())
    parts = [
        ("" if prefilled else header) + "First.",
        "\n\n",
        "Second paragraph.",
        " Still thinking.",
        eom + " to=user" + message + "Short answer.",
    ]
    events = asyncio.run(_timed_tool_stream(serving, parts, stop="\n\n"))
    thought = "First.\n\nSecond paragraph."
    assert _streamed_text(events, "reasoning_content", through=4).startswith(thought)
    assert _streamed_text(events, "reasoning_content") == thought + " Still thinking."
    assert not _streamed_text(events, through=len(parts))
    assert _streamed_text(events) == "Short answer."
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("return_reasoning", [True, False])
@pytest.mark.parametrize(
    "stop_head,stop_tail", [("", "HALT"), ("HA", "LT")], ids=["whole", "split"]
)
def test_tool_stream_explicit_stop_matches_only_visible_text(
    stop_head, stop_tail, return_reasoning
):
    _, serving = client_for("")
    parts = [
        " to=self<|message|>HALT is just a word here.",
        "<|eom|> to=user<|message|>Ready." + stop_head,
        stop_tail + "discard<|eom|> to=self<|message|>too late",
        "<|eom|> to=user<|message|>later still",
    ]
    events = asyncio.run(
        _timed_tool_stream(
            serving,
            parts,
            stop="HALT",
            chat_template_kwargs={"return_reasoning": return_reasoning},
        )
    )
    assert _streamed_text(events, "reasoning_content") == (
        "HALT is just a word here." if return_reasoning else ""
    )
    assert _streamed_text(events) == "Ready."
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_tool_stream_does_not_expose_output_past_a_stop(ignore_eos):
    client, serving = client_for(
        " to=user<|message|>answerSTOPdiscard<|eom|> to=self<|message|>private"
    )
    body = request({}, stream=True)
    if ignore_eos:
        serving._runtime.supports_ignore_eos = True
        serving._native_stops = ["STOP"]
        body["ignore_eos"] = True
    else:
        body["stop"] = "STOP"
    message, _ = response_message(client.post("/v1/chat/completions", json=body), True)
    assert message["content"] == "answer"
    assert not message["reasoning_content"]


@pytest.mark.parametrize("tool_parser", [None, MuseGlimmerStreamParser])
def test_only_tool_aware_parsers_can_stream_content(tool_parser):
    client, serving = client_for(_atem("edit.edit", []))
    serving._streaming_parser_factory = MuseGlimmerStreamParser
    serving._tool_reasoning_parser_factory = tool_parser
    response = client.post("/v1/chat/completions", json=request({}, stream=True))
    message, finish = response_message(response, True)
    assert not message["content"]
    assert finish == "tool_calls"


@pytest.mark.parametrize("stream", [False, True])
def test_tool_turn_scrubs_specials_and_preserves_quoted_headers(stream):
    quote = "<|start|>assistant to=self<|message|>quoted"
    raw = (
        " to=user<|message|>hello "
        + quote
        + "<|leaked_special|>discard<|eom|><|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("q", "ok")])
    )
    client, serving = client_for(raw)
    serving._content_specials = ["<|leaked_special|>"]
    response = client.post("/v1/chat/completions", json=request({}, stream))
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert message["content"] == "hello " + quote


@pytest.mark.parametrize(
    "raw,expected",
    [
        (" to=self<|message|>abc<|eom|>def", 5),
        (" to=self<|message|>abc<|eom|><|start|>assistant to=user<|message|>def", 2),
    ],
)
def test_reasoning_counter_uses_extracted_body_boundaries(
    counting_template, raw, expected
):
    ids = counting_template._hf.encode(raw, add_special_tokens=False)
    assert counting_template.count_reasoning_tokens(ids) == expected


def test_reasoning_counter_omits_non_atomic_markers(counting_template, monkeypatch):
    encode = counting_template._hf.encode
    monkeypatch.setattr(
        counting_template._hf,
        "encode",
        lambda text, **kwargs: (
            [1, 2] if text == "<|message|>" else encode(text, **kwargs)
        ),
    )
    assert counting_template.count_reasoning_tokens([1, 2]) is None


def test_reasoning_counter_omits_unaligned_body_boundary(counting_template):
    hf = counting_template._hf
    hf.add_tokens([" to=self<|message|>"], special_tokens=True)
    ids = hf.encode(" to=self<|message|>abc", add_special_tokens=False)
    assert counting_template.count_reasoning_tokens(ids) is None


@pytest.mark.parametrize("stream", [False, True])
def test_live_inline_backticks_do_not_hide_following_tool_call(stream):
    raw = ' to=self<|message|>So first call report.report with q = "```". That is three backticks.' "<|eom|><|start|>assistant to=edit.edit<|message|>" + _atem(
        "edit.edit", [("q", "```")]
    ) + "<|eom|><|start|>assistant to=edit.edit<|message|>" + _atem(
        "edit.edit", [("q", "second")]
    )
    client, _ = client_for(raw, 1)
    response = client.post(
        "/v1/chat/completions",
        json=request({"properties": {"q": {"type": "string"}}}, stream),
    )
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == "tool_calls"
    assert not message.get("content")
    assert [json.loads(c["function"]["arguments"]) for c in message["tool_calls"]] == [
        {"q": "```"},
        {"q": "second"},
    ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("recipient", ["user", "edit.edit"])
def test_line_start_inline_backticks_allow_following_recipient(stream, recipient):
    answer = "answer" if recipient == "user" else _atem("edit.edit", [("q", "real")])
    thought = "Use\n```q``` here"
    raw = (
        " to=self<|message|>"
        + thought
        + f"<|eom|><|start|>assistant to={recipient}<|message|>"
        + answer
    )
    client, _ = client_for(raw)
    response = client.post("/v1/chat/completions", json=request({}, stream))
    message, finish = response_message(response, stream)
    assert message["reasoning_content"] == thought
    assert finish == ("stop" if recipient == "user" else "tool_calls")
    if recipient == "user":
        assert message["content"] == answer
    else:
        assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
            "q": "real"
        }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("nested", ["```py", "``` \\t extra", "~~~py"])
def test_fence_with_info_cannot_close_quoted_example(stream, nested):
    example = (
        "Example:\n```\nouter\n"
        + nested
        + "\n<|eom|><|start|>assistant to=edit.edit<|message|>"
        + _atem("edit.edit", [("q", "quoted")])
        + "\n```"
    )
    client, _ = client_for(" to=user<|message|>" + example)
    response = client.post("/v1/chat/completions", json=request({}, stream))
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert not message.get("tool_calls")
    assert message["content"] == example


@pytest.mark.parametrize("stream", [False, True])
def test_real_special_tokens_inside_fenced_tool_turn_stay_literal(stream):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    example = "Example:\n```\nfoo" + "bar".join(CONTROLS) + "tail\n```\nafter"
    client, serving = client_for(" to=user<|message|>" + example)
    serving._content_specials = list(CONTROLS)
    response = client.post("/v1/chat/completions", json=request({}, stream))
    message, finish = response_message(response, stream)
    assert finish == "stop"
    assert message["content"] == example


@pytest.mark.parametrize("stream", [False, True])
def test_ignore_eos_does_not_report_unaligned_reasoning_usage(
    counting_template, stream
):
    raw = " to=self<|message|>before<|eot|>hidden after EOS"
    ids = counting_template._hf.encode(raw, add_special_tokens=False)
    client, serving = client_for(raw)
    serving._runtime.supports_ignore_eos = True
    serving._native_stops = ["<|eot|>"]
    serving._reasoning_token_counter = counting_template.count_reasoning_tokens
    serving._runtime._outputs[0].update(
        gen_ids=ids, completion_tokens=len(ids), finish_reason="length"
    )
    body = request({}, stream)
    body.pop("tools")
    body.update(ignore_eos=True, stream_options={"include_usage": True})
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    if stream:
        chunks = [
            json.loads(line[6:])
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        usage = [c["usage"] for c in chunks if c.get("usage")][-1]
    else:
        usage = response.json()["usage"]
    assert usage["completion_tokens"] == len(ids)
    assert "completion_tokens_details" not in usage


def _tool_reply(client, *, stream, include_reasoning=True):
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body["include_reasoning"] = include_reasoning
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    message, finish = response_message(response, stream)
    calls = [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in message.get("tool_calls") or []
    ]
    return (
        message.get("content") or "",
        message.get("reasoning_content") or "",
        calls,
        finish,
    )


_SPACED_TOOL_PARTS = [
    "<|start|>assistant ",
    " to=edit.edit<|message|>",
    '<atem:invoke name="edit.edit"></atem:invoke>',
    "<|eom|>to=user<|message|>answer",
]


@pytest.mark.parametrize("split", [1, 10000], ids=["characters", "whole"])
def test_spaced_tool_header_yields_call_and_answer(split):
    for stream in (False, True):
        client, _ = client_for("".join(_SPACED_TOOL_PARTS), split)
        assert _tool_reply(client, stream=stream, include_reasoning=False) == (
            "answer",
            "",
            [("edit", {})],
            "tool_calls",
        )


def test_spaced_tool_header_does_not_emit_assistant_before_validation():
    _, serving = client_for("")
    events = asyncio.run(
        _timed_tool_stream(serving, _SPACED_TOOL_PARTS, require_q=False)
    )
    # The final chunk is the first one that contains any user-directed text.
    assert _streamed_text(events, through=len(_SPACED_TOOL_PARTS) - 1) == ""
    assert _streamed_text(events) == "answer"


@pytest.mark.parametrize("split", [False, True], ids=["whole", "split"])
@pytest.mark.parametrize(
    "prefix,suffix,answer,stable_prefix",
    [
        ("to=", "<|eom|>user<|message|>answer", "answer", ""),
        ("Hello<|", "end|>", "Hello", "Hello"),
    ],
    ids=["recipient", "end-control"],
)
def test_tool_removal_can_complete_framing(
    prefix, suffix, answer, stable_prefix, split
):
    _, header, invocation, _ = _SPACED_TOOL_PARTS
    parts = [prefix, header, invocation, suffix]
    raw = "".join(parts)
    client, serving = client_for(raw)
    expected = (answer, "", [("edit", {})], "tool_calls")
    assert _tool_reply(client, stream=False) == expected

    if not split:
        parts = [raw]
    events = asyncio.run(_timed_tool_stream(serving, parts, require_q=False))
    assert _streamed_text(events, through=len(parts)) == stable_prefix
    assert _streamed_text(events) == answer
    assert not _streamed_text(events, "reasoning_content")
    [(step, call)] = [
        (step, call["function"])
        for step, event in events
        for choice in event["choices"]
        for call in choice["delta"].get("tool_calls", [])
    ]
    assert step == len(parts) + 1
    assert (call["name"], json.loads(call["arguments"])) == ("edit", {})
    assert events[-1][1]["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_stream_resumes_after_quoted_assistant_marker():
    from executorch.examples.models.muse_glimmer.serving.framing import ASSISTANT_HEADER

    parts = [
        ' to=user<|message|>The marker "',
        ASSISTANT_HEADER,
        '" names a role.',
        " Next.",
    ]
    client, serving = client_for("".join(parts))
    # Whole-turn cleaning removes the standalone start control, not the role name.
    prefix = 'The marker "assistant" names a role.'
    assert _tool_reply(client, stream=False) == (prefix + " Next.", "", [], "stop")
    events = asyncio.run(_timed_tool_stream(serving, parts))
    assert _streamed_text(events, through=3) == prefix
    assert _streamed_text(events) == prefix + " Next."
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


def test_same_line_fence_control_and_header_keep_paragraph():
    prefix = "```<|end|>"
    paragraph = (
        "`x` is code.\nThe tag is `<atem:invoke`. Everything from here on is lost."
    )
    raw = prefix + " to=user<|message|>" + paragraph
    for stream in (False, True):
        client, _ = client_for(raw, 1)
        assert _tool_reply(client, stream=stream) == (
            prefix + "\n\n" + paragraph,
            "",
            [],
            "stop",
        )


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("include_reasoning", [True, False], ids=["visible", "hidden"])
@pytest.mark.parametrize("with_call", [False, True], ids=["answer", "call"])
def test_newline_between_terminators_in_reasoning(stream, include_reasoning, with_call):
    raw = " to=self<|message|>Plan A<|eom|>\n<|eot|>" " to=self<|message|>Plan B<|eom|>"
    if with_call:
        raw += " to=edit.edit<|message|>" + _atem("edit.edit", [("q", "two words")])
    else:
        raw += " to=user<|message|>Answer."
    client, _ = client_for(raw, split=1)
    assert _tool_reply(client, stream=stream, include_reasoning=include_reasoning) == (
        "" if with_call else "Answer.",
        "Plan A\n\nPlan B" if include_reasoning else "",
        [("edit", {"q": "two words"})] if with_call else [],
        "tool_calls" if with_call else "stop",
    )


@pytest.mark.parametrize(
    "with_call", [False, True], ids=["plain-answer", "answer-and-tool"]
)
@pytest.mark.parametrize("seed", [17, 23, 37])
def test_seeded_chunking_matches_buffered_tool_reply(with_call, seed):
    rng = random.Random(seed)
    turns = [
        ("self", "Check the café."),
        ("user", "One moment."),
        ("self", "Check `q`."),
    ]
    gaps = ["", "  ", "\n"]
    rng.shuffle(turns)
    rng.shuffle(gaps)
    raw = ""
    reasoning, content = [], []
    for (recipient, text), gap in zip(turns, gaps):
        raw += f" to={recipient}<|message|>{text}<|eom|>"
        if gap:
            raw += gap + "<|eot|>"
        if recipient == "self":
            reasoning.append(text + gap)
        else:
            content.append(text)
    if with_call:
        raw += " to=edit.edit<|message|>" + _atem("edit.edit", [("q", "two words")])
    else:
        raw += " to=user<|message|>Use `q`."
        content.append("Use `q`.")
    expected = (
        "\n\n".join(content),
        "\n".join(reasoning),
        [("edit", {"q": "two words"})] if with_call else [],
        "tool_calls" if with_call else "stop",
    )
    buffered, _ = client_for(raw)
    assert _tool_reply(buffered, stream=False) == expected
    client, serving = client_for(raw, len(raw))
    generate = serving._runtime.generate_stream

    async def chunked(*args, **kwargs):
        async for text in generate(*args, **kwargs):
            pos = 0
            while pos < len(text):
                end = pos + rng.randint(1, 13)
                yield text[pos:end]
                pos = end

    serving._runtime.generate_stream = chunked
    assert _tool_reply(client, stream=True) == expected


def test_filter_buffers_tool_enabled_content_until_eof():
    from executorch.examples.llm_server.python.serving_chat import ServingChat

    _, muse = client_for("")
    serving = ServingChat(
        muse._runtime,
        muse._template,
        "test-model",
        tool_detector_cls=muse._tool_detector_cls,
        tool_reasoning_parser_factory=muse._tool_reasoning_parser_factory,
        content_filter=str.upper,
    )
    parts = ["two", " words"]
    events = asyncio.run(_timed_tool_stream(serving, parts))
    assert _streamed_text(events, through=len(parts)) == ""
    assert _streamed_text(events) == "TWO WORDS"
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


def test_tool_stream_holds_split_atem_close_until_validation():
    _, serving = client_for("")
    parts = [" to=user<|message|>Example: </atem", ":parameter> ends the value."]
    events = asyncio.run(_timed_tool_stream(serving, parts))
    assert _streamed_text(events, through=len(parts)) == "Example:"
    assert _streamed_text(events) == "Example: </atem:parameter> ends the value."
    assert events[-1][1]["choices"][0]["finish_reason"] == "stop"


def test_tool_stream_releases_inline_triple_backticks_before_newline():
    _, serving = client_for("")
    parts = [" to=user<|message|>```q", "``` here", " is prose."]
    events = asyncio.run(_timed_tool_stream(serving, parts))
    assert _streamed_text(events, through=2) == "```q``` here"
    assert _streamed_text(events) == "```q``` here is prose."


def test_cleaned_empty_reasoning_body_has_zero_tokens(counting_template):
    counting_template._hf.add_special_tokens(
        {
            "additional_special_tokens": counting_template._hf.all_special_tokens
            + ["<|channel|>"]
        }
    )
    raw = " to=self<|message|> <|channel|> <|eom|>"
    assert (
        counting_template.count_reasoning_tokens(
            counting_template._hf.encode(raw, add_special_tokens=False)
        )
        == 0
    )
