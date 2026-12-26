# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Request `stop` strings end the visible answer: with a reasoning extractor,
a match inside the reasoning neither halts generation nor cuts the turn. With
`ignore_eos`, or without an extractor, stops match the raw output."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from executorch.examples.llm_server.python.protocol import DeltaMessage  # noqa: E402
from executorch.examples.llm_server.python.serving_chat import (  # noqa: E402
    _watch_visible_ranges,
    ContentStopDecision,
)

_REASONING = "Count: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10."
_TOOLS = (
    {
        "type": "function",
        "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
    },
)


def test_shared_stop_watcher_uses_only_confirmed_contiguous_source_ranges():
    # On the first candidate the parser has not yet classified X. Later it
    # hides X, so the raw stop spanning it must not cancel the request.
    snapshots = {
        "aXb": ([(0, 3)], 1),
        "aXb.": ([(0, 1), (2, 4)], 4),
        "aXb.!": ([(0, 1), (2, 5)], 4),
        "aXb.!?": ([(0, 1), (2, 6)], 6),
    }
    watch = _watch_visible_ranges(["aXb", "!"], snapshots.__getitem__)
    assert watch("aX", 0) == ContentStopDecision()  # No parser update needed.
    assert watch("aXb", 2) == ContentStopDecision(hold_from=0)
    assert watch("aXb.", 3) == ContentStopDecision()
    assert watch("aXb.!", 4) == ContentStopDecision(hold_from=4)
    assert watch("aXb.!?", 5) == ContentStopDecision(cancel=True)


def _think(text):
    """`<think>reasoning</think>content`; an unclosed block is all reasoning."""
    if not text.startswith("<think>"):
        return None, text
    reasoning, _, content = text.removeprefix("<think>").partition("</think>")
    return reasoning, content


class _ThinkParser:
    """Streams _think's split; the markers arrive as whole chunks."""

    def __init__(self):
        self._text = ""
        self._sent = [0, 0]

    def feed(self, text):
        self._text += text
        reasoning, content = _think(self._text)
        deltas = []
        for i, (part, field) in enumerate(
            ((reasoning or "", "reasoning_content"), (content, "content"))
        ):
            if len(part) > self._sent[i]:
                deltas.append(DeltaMessage(**{field: part[self._sent[i] :]}))
                self._sent[i] = len(part)
        return deltas

    def finish(self):
        return []


def _client(make_client, tokens, mode, extractor=_think):
    return make_client(
        tokens=tokens,
        reasoning_extractor=None if mode == "off" else extractor,
        streaming_parser_factory=_ThinkParser if mode == "parser" else None,
        tool_reasoning_parser_factory=_ThinkParser if mode == "parser" else None,
    )


def _think_stripped(text):
    """_think with the content stripped, as extractors that join messages do."""
    reasoning, content = _think(text)
    return reasoning, content.strip()


def _ask(client, stream, **fields):
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Count to ten."}],
            "stream": stream,
            **fields,
        },
    )
    assert response.status_code == 200, response.text
    if not stream:
        choice = response.json()["choices"][0]
        return choice["message"], choice["finish_reason"]
    message, finish = {}, None
    for line in response.text.splitlines():
        if not line.startswith("data: {"):
            continue
        choice = json.loads(line[6:])["choices"][0]
        finish = choice.get("finish_reason") or finish
        for field, value in choice["delta"].items():
            if field in ("content", "reasoning_content") and value:
                message[field] = message.get(field, "") + value
            elif field == "tool_calls":
                message.setdefault("tool_calls", []).extend(value)
    return message, finish


# Buffered and streamed, the latter with and without a streaming parser.
_MODES = ((False, "extractor"), (True, "extractor"), (True, "parser"))


@pytest.mark.parametrize("stream,mode", _MODES)
def test_a_stop_inside_reasoning_keeps_the_answer(make_client, stream, mode):
    tokens = ["<think>", _REASONING, "</think>", "1, 2, 3, 4, 5, 6, 8, 9, 10"]
    client, runner = _client(make_client, tokens, mode)

    message, _ = _ask(client, stream, stop=["7"])

    assert message["reasoning_content"] == _REASONING
    assert message["content"] == "1, 2, 3, 4, 5, 6, 8, 9, 10"
    assert "7" not in runner.captured_config.stop
    assert not runner.stopped


@pytest.mark.parametrize("stream,mode", _MODES)
def test_a_stop_in_reasoning_and_content_cuts_the_content(make_client, stream, mode):
    tokens = ["<think>", _REASONING, "</think>", "1, 2, 3, 4, 5, 6, ", "7, 8"]
    client, runner = _client(make_client, tokens, mode)

    message, finish = _ask(client, stream, stop=["7"])

    assert message["reasoning_content"] == _REASONING
    assert message["content"] == "1, 2, 3, 4, 5, 6, "
    assert finish == "stop"
    assert runner.stopped


@pytest.mark.parametrize("stream,mode", _MODES)
@pytest.mark.parametrize(
    "answer,stop,content",
    [
        ("Answer: 42\n\nQuestion: next?\n\nAnswer: 7", "\n\n", "Answer: 42"),
        ("Answer: 42\nMore", "\n", "Answer: 42"),
    ],
)
def test_a_stop_is_matched_where_it_lies_in_stripped_content(
    make_client, stream, mode, answer, stop, content
):
    tokens = ["<think>", "Think.\n\nMore.\n", "</think>", answer]
    client, runner = _client(make_client, tokens, mode, _think_stripped)

    message, finish = _ask(client, stream, stop=[stop])

    assert message["content"].strip() == content
    assert finish == "stop"
    assert runner.stopped


@pytest.mark.parametrize("stream,mode", _MODES)
@pytest.mark.parametrize("stop_in_content", [False, True])
def test_a_stop_in_content_before_a_tool_call_cuts_it(
    make_client, stream, mode, stop_in_content
):
    answer = "Calling 7 now. " if stop_in_content else "Calling now. "
    call = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
    tokens = ["<think>", "Use tool 7.", "</think>", answer, call]
    client, runner = _client(make_client, tokens, mode)

    message, finish = _ask(client, stream, stop=["7"], tools=list(_TOOLS))

    if stop_in_content:
        assert message.get("content") == "Calling "
        assert not message.get("tool_calls")
        assert finish == "stop"
    else:
        assert [c["function"]["name"] for c in message["tool_calls"]] == ["f"]
        assert finish == "tool_calls"
    assert runner.stopped is stop_in_content


@pytest.mark.parametrize("stream", [False, True])
def test_without_reasoning_a_stop_still_cuts_raw_output(make_client, stream):
    client, runner = _client(make_client, ["1, 2, 3, 4, 5, 6, ", "7, 8, 9, 10"], "off")

    message, finish = _ask(client, stream, stop=["7"])

    assert message["content"] == "1, 2, 3, 4, 5, 6, "
    assert finish == "stop"
    assert "7" in runner.captured_config.stop
