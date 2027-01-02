# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pure incremental-parser coverage; no model or native worker is loaded."""

import pytest

pytest.importorskip("pydantic", reason="requires llm_server serving dependencies")
pytest.importorskip("jsonschema", reason="requires llm_server serving dependencies")
pytest.importorskip("regex", reason="requires llm_server serving dependencies")
pytest.importorskip("fastapi", reason="requires llm_server serving dependencies")

from executorch.examples.llm_server.python.protocol import DeltaMessage  # noqa: E402
from executorch.examples.models.muse_glimmer.serving.serve import (  # noqa: E402
    _extract_muse_glimmer_reasoning,
)
from executorch.examples.models.muse_glimmer.serving.stream_parser import (  # noqa: E402
    MuseGlimmerStreamParser,
    MuseGlimmerToolReasoningParser,
)


def _check_chunks(trace, expected):
    chunks = [[trace[:split], trace[split:]] for split in range(len(trace) + 1)]
    chunks.append(list(trace))
    for parts in chunks:
        parser = MuseGlimmerStreamParser()
        deltas = [delta for part in parts for delta in parser.feed(part)]
        deltas.extend(parser.finish())
        assert all(isinstance(delta, DeltaMessage) for delta in deltas)
        actual = (
            "".join(delta.reasoning_content or "" for delta in deltas),
            "".join(delta.content or "" for delta in deltas),
        )
        assert actual == expected, parts


@pytest.mark.parametrize("recipient", ["self", "user"])
@pytest.mark.parametrize(
    "syntax",
    [
        '<atem:invoke name="f">',
        '<atem:invoke name="f"><atem:parameter name="q">value</atem:parameter>',
        '<atem:invoke name="f"><atem:parameter name="q"><|eom|>to=self<|message|>literal',
    ],
)
def test_atem_body_text_blocks_channel_switch(recipient, syntax):
    trace = (
        f" to={recipient}<|message|>before<|eot|>" + syntax + "to=user<|message|>after"
    )
    reasoning, content = _extract_muse_glimmer_reasoning(trace)
    _check_chunks(trace, (reasoning or "", content))


@pytest.mark.parametrize("recipient", ["self", "user"])
def test_code_sample_after_doubled_message_at_every_chunk_boundary(recipient):
    from executorch.examples.models.muse_glimmer.serving.framing import (
        ASSISTANT_HEADER,
        EOM,
        MESSAGE_CONTROL,
    )

    example = "```text\nHello " + MESSAGE_CONTROL + " world\n```"
    trace = (
        f" to={recipient}"
        + MESSAGE_CONTROL
        + MESSAGE_CONTROL
        + example
        + EOM
        + ASSISTANT_HEADER
        + " to=user"
        + MESSAGE_CONTROL
        + "Done."
    )
    expected = (
        (example, "Done.") if recipient == "self" else ("", example + "\n\nDone.")
    )
    reasoning, content = _extract_muse_glimmer_reasoning(trace)
    assert (reasoning or "", content) == expected
    _check_chunks(trace, expected)


def test_composed_framing_is_independent_of_chunk_boundaries():
    from itertools import product

    fragments = [
        "plain text ",
        "<|eom|>",
        "\n```xml\nquoted\n```\n",
        '<atem:invoke name="f">',
        '<atem:parameter name="q">\n```\n<|eom|>to=user<|message|>quoted</atem:parameter></atem:invoke>',
        "Use `<atem:parameter` tags. ",
        "to=user<|message|>visible",
        "to=self<|message|>thought",
        "<|end|>",
    ]
    for recipient, left, right in product(("self", "user"), fragments, fragments):
        trace = f" to={recipient}<|message|>before<|eom|>" + left + right + " tail"
        reasoning, content = _extract_muse_glimmer_reasoning(trace)
        _check_chunks(trace, (reasoning or "", content))


@pytest.mark.parametrize("marker", ["<atem:invoke", "<atem:parameter"])
def test_bare_atem_mentions_do_not_hold_subsequent_prose(marker):
    parser = MuseGlimmerStreamParser()
    text = "Use `" + marker + "` tags to explain the format."
    deltas = [delta for char in text for delta in parser.feed(char)]
    assert "".join(d.content or "" for d in deltas) == text
    assert list(parser.finish()) == []


def test_disputed_preamble_masks_a_header_inside_an_open_invocation():
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, end = CONTROLS[1], CONTROLS[4]
    opening = '<atem:invoke name="f">\n```'
    value = f'<atem:parameter name="q"> to=self{message}example</atem:parameter>'
    closing = "</atem:invoke>`"
    # The tick after the parameter rules out a fence. The header inside the
    # parameter is literal; it must not make the preceding control literal too.
    trace = opening + end + value + closing
    expected = opening + value + closing
    assert _extract_muse_glimmer_reasoning(trace) == (None, expected)
    _check_chunks(trace, ("", expected))


@pytest.mark.parametrize("prefilled", range(8))
def test_visible_ranges_across_protected_terminator_in_preamble(prefilled):
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, eom = CONTROLS[1], CONTROLS[5]
    parameter = '<atem:invoke name="f"><atem:parameter name="q">'
    update = MuseGlimmerStreamParser.visible_ranges(
        "to=user" + message + parameter + "🧭" + eom[:prefilled]
    )
    raw = eom[prefilled:] + " \t"
    spans, frontier = update(raw)
    assert frontier == 0  # The whole remaining suffix could still disappear at EOF.
    raw += "値"
    live, frontier = update(raw)
    assert live is spans
    assert (live, frontier) == ([(0, len(raw))], len(raw))


def test_parameter_follower_lookahead_never_retracts_the_frontier():
    update = MuseGlimmerStreamParser.visible_ranges('<atem:invoke name="f">')
    raw = '<atem:parameter name="q">text</atem:parameter>\n<atem:para'
    spans, end = update(raw)
    assert (spans, end) == ([(0, len(raw))], len(raw))
    spans, next_end = update(raw + "meter")
    assert next_end >= end
    assert spans[0][0] == 0 and spans[0][1] >= end


def test_visible_ranges_interrupted_literal_header_commits_only_the_name():
    from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS

    message, channel = CONTROLS[1:3]
    update = MuseGlimmerStreamParser.visible_ranges("to=user" + message)
    name = "example: to=δοκιμή; to=long.name"
    partial = message[:2]
    spans, frontier = update(name + partial)
    assert frontier == len(name)
    assert spans == [(0, len(name))]
    raw = name + channel + "終"
    spans, frontier = update(raw)
    assert frontier == len(raw)
    assert spans == [(0, len(name)), (len(raw) - 1, len(raw))]


def test_long_valid_tag_names_and_unclosed_parameters_have_linear_holds():
    import subprocess
    import sys

    code = """
from executorch.examples.models.muse_glimmer.serving.stream_parser import MuseGlimmerStreamParser
for trace in [
    '<atem:invoke name="' + 'a' * 64000 + '">done',
    '<atem:invoke name="f"><atem:parameter name="q">' + 'x' * 64000,
    'Use `<atem:parameter` tags. ' + 'x' * 64000,
]:
    parser = MuseGlimmerStreamParser()
    deltas = [d for char in trace for d in parser.feed(char)] + list(parser.finish())
    assert ''.join(d.content or '' for d in deltas) == trace
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)


def test_tool_reasoning_is_a_safe_prefix_without_assuming_eof_at_atem():
    from itertools import product

    for prefix, suffix in product(
        ["Think. ", "\n```", " to=", "\n~~~", "<|eom|>\n```"],
        [
            "quoted`\n to=user<|message|>example",
            "\n</atem:invoke>",
            "\n```\n<|eom|> to=user<|message|>answer",
        ],
    ):
        trace = " to=self<|message|>" + prefix + '<atem:invoke name="f">' + suffix
        reasoning, _ = _extract_muse_glimmer_reasoning(trace)
        for split in range(len(trace) + 1):
            parser = MuseGlimmerToolReasoningParser()
            deltas = (
                list(parser.feed(trace[:split]))
                + list(parser.feed(trace[split:]))
                + list(parser.finish())
            )
            emitted = "".join(d.reasoning_content or "" for d in deltas)
            assert (reasoning or "").startswith(emitted), (
                trace,
                split,
                emitted,
                reasoning,
            )


def test_batch_equivalence_across_chunk_boundaries():
    traces = [
        " to=self<|message|>  think\nthrough this \t<|eom|>  \n"
        "<|start|>assistant to=user<|message|>  First answer. \n<|eom|>"
        " to=self<|message|> \n<|eom|>"
        " to=self<|message|>more thought\n<|eom|>"
        " to=user<|message|> \t<|eom|>"
        " to=user<|message|> Second answer.  <|eot|>\n",
        " Ordinary prefix: goto=self<|message|>is prose.\n"
        "<|start|>assistant\nto=tools.lookup constrain=json<|message|> Result. "
        "<|eom|>\n<|start|>assistant to=self.notes<|message|> Also visible. "
        "<|eot|>",
        "<|start|>assistant to=self constrain=analysis<|message|>\n"
        "keep <|unknown|> and goto=user verbatim \n"
        "<|start|>assistant to=self<|message|> next \t"
        "<|start|>assistant to=user<|message|>\nline one\nline two \n",
        "set x to=value",
        "set x to=",
        "to=value",
        "plain text to=self",
        "to=user<|message|>set x to=value",
        "to=self<|message|>set x to=value",
    ]
    for trace in traces:
        reasoning, visible = _extract_muse_glimmer_reasoning(trace)
        expected = (reasoning or "", visible.strip())
        _check_chunks(trace, expected)


@pytest.mark.parametrize(
    "trace, streamed, buffered",
    [
        ("answer <|sta", ("", "answer"), ("", "answer <|sta")),
        (
            "to=self<|message|>before<|eom|>after to=user<|message|>answer",
            ("beforeafter to=user<|message|>answer", ""),
            ("beforeafter to=user<|message|>answer", ""),
        ),
        (
            "to=user<|message|>A to=user<|message|><|start|> to=user<|message|>B",
            ("", "A to=user<|message|> to=user<|message|>B"),
            ("", "A to=user<|message|> to=user<|message|>B"),
        ),
    ],
)
def test_intentional_framing_differences(trace, streamed, buffered):
    reasoning, visible = _extract_muse_glimmer_reasoning(trace)
    assert (reasoning or "", visible.strip()) == buffered
    _check_chunks(trace, streamed)


@pytest.mark.parametrize("prefix,in_header_chunk", [("", 0), ("<|end|>", 3)])
def test_tool_recipient_gap_does_not_rescan_whitespace(
    monkeypatch, prefix, in_header_chunk
):
    parser = MuseGlimmerToolReasoningParser()
    marker = parser._marker
    checked = 0

    class CountingMarker:
        def search(self, text, start, *, partial):
            nonlocal checked
            checked += len(text) - start
            return marker.search(text, start, partial=partial)

    monkeypatch.setattr(parser, "_marker", CountingMarker())
    header = " to=user<|message|>"
    gap = " \t\n\x1f" * 16
    assert not list(parser.feed(prefix + header + gap[:in_header_chunk]))
    for char in gap[in_header_chunk:]:
        assert not list(parser.feed(char))
    assert list(parser.feed("body")) == [DeltaMessage(content="body")]
    assert checked <= 3 * len(prefix + header + gap + "body")


@pytest.mark.parametrize(
    "parser_type", [MuseGlimmerToolReasoningParser, MuseGlimmerStreamParser]
)
def test_empty_feed_is_noop_during_header_hold(parser_type):
    parser = parser_type()
    assert not list(parser.feed("to=unfinished"))
    held = parser._held.copy()
    for _ in range(8):
        assert not list(parser.feed(""))
    assert parser._held == held
    assert list(parser.finish()) == [DeltaMessage(content="to=unfinished")]


@pytest.mark.parametrize("sep", ["\x1c", "\x1d", "\x1e", "\x1f"])
@pytest.mark.parametrize("signature", ["<atem:", "</atem:"])
def test_python_whitespace_keeps_tool_header_adjacent(sep, signature):
    # Removing an adjacent header and call can still complete the initial to=.
    # Python treats these separators as whitespace; regex's bare \\s does not.
    trace = f"to=<|start|>assistant{sep}to=f<|message|>\n{sep}{signature}"
    for parts in ([trace], list(trace)):
        parser = MuseGlimmerToolReasoningParser()
        assert not [d for part in parts for d in parser.feed(part)]
        assert not list(parser.finish())


def test_whitespace_after_partial_atem_signature_releases_reasoning():
    parser = MuseGlimmerToolReasoningParser()
    assert not list(parser.feed("to=self<|message|> \n"))
    assert not list(parser.feed("<a"))
    assert not list(parser.feed(""))
    assert list(parser.feed(" ")) == [DeltaMessage(reasoning_content=" \n<a")]
    assert list(parser.finish()) == [DeltaMessage(reasoning_content=" ")]


@pytest.mark.parametrize("recipient", ["user", "self"])
@pytest.mark.parametrize("suffix", ["", "next"])
def test_body_whitespace_is_held_in_chunks_until_output(recipient, suffix):
    parser = MuseGlimmerStreamParser()
    deltas = list(parser.feed(f"to={recipient}<|message|>body"))
    held = parser._space
    gap = " \t\n\x1c" * 8
    controls = ["", "<|eom|>", "<|eot|>", "<|end|>", "<|eom|>"]
    for control in controls:
        assert not list(parser.feed(control))
        for char in gap:
            assert not list(parser.feed(char))
    # Repeated controls update the framing boundary, not the old whitespace.
    # Each fragment remains bounded even when the total pending space grows.
    assert parser._space is held
    assert max(map(len, held)) <= 2
    deltas.extend(parser.feed(suffix))
    deltas.extend(parser.finish())
    if suffix:
        trailing = gap * len(controls) + suffix
    else:
        trailing = gap * (len(controls) - 1) if recipient == "self" else ""
    pieces = (d.reasoning_content if recipient == "self" else d.content for d in deltas)
    assert "".join(piece or "" for piece in pieces) == "body" + trailing


def test_non_terminating_control_keeps_post_terminator_reasoning_whitespace():
    trace = " to=self<|message|>Plan A<|eom|>   <|end|>   "
    expected = ("Plan A" + " " * 6, "")
    assert _extract_muse_glimmer_reasoning(trace) == expected
    _check_chunks(trace, expected)


@pytest.mark.parametrize("field", ["to=", "to=tools.lookup constrain="])
def test_unfinished_identifier_has_linear_prefix_checks(monkeypatch, field):
    from executorch.examples.models.muse_glimmer.serving import stream_parser

    checked = 0
    header_prefix = stream_parser._header_prefix

    def count_prefix(text, pos):
        nonlocal checked
        checked += len(text) - pos
        return header_prefix(text, pos)

    monkeypatch.setattr(stream_parser, "_header_prefix", count_prefix)
    parser = MuseGlimmerStreamParser()
    assert list(parser.feed(" to=user<|message|>x " + field)) == [
        DeltaMessage(content="x")
    ]
    name = "Assistant_Name-42" * 32
    for char in name:
        assert list(parser.feed(char)) == []
    # Count characters presented to the prefix recognizer, not wall time.
    assert checked <= 32 * len(name)
    assert "".join(d.content or "" for d in parser.finish()) == " " + field + name


@pytest.mark.parametrize(
    "suffix",
    [
        "to=3d-Tool.v2_4 constrain=9-json<|message|>answer",
        "<|start|>assistant\nto=tools.lookup<|message|>answer",
        "to=tools.",
        "to=tools..lookup<|message|>literal",
        "to=tools.é<|message|>literal",
        "to=tools.lookup constrain=js.on<|message|>literal",
    ],
)
def test_recipient_continuations_at_every_split(suffix):
    trace = " to=self<|message|>Plan A<|eom|>" + suffix
    _check_chunks(trace, _extract_muse_glimmer_reasoning(trace))


def test_immediate_emission_and_truncated_framing():
    parser = MuseGlimmerStreamParser()
    assert list(parser.feed(" to=se")) == []
    # The first body must arrive when its header resolves, not at the next header.
    assert list(parser.feed("lf<|message|> think")) == [
        DeltaMessage(reasoning_content=" think")
    ]
    assert list(parser.feed(" now<|eom|>  \n")) == [
        DeltaMessage(reasoning_content=" now")
    ]
    assert list(parser.feed("<|start|>assistant to=user<|message|> answer  ")) == [
        DeltaMessage(content="answer")
    ]
    assert list(parser.feed("<|eo")) == []
    assert list(parser.finish()) == []

    for suffix in (
        "<|start|>assistant to=tools.lookup constrain=js",
        "<|message",
    ):
        parser = MuseGlimmerStreamParser()
        deltas = list(parser.feed("plain text " + suffix)) + list(parser.finish())
        assert "".join(delta.content or "" for delta in deltas) == "plain text"
        assert not any(delta.reasoning_content for delta in deltas)

    for text in (" ordinary\nplain text ", "go to", "a <"):
        parser = MuseGlimmerStreamParser()
        deltas = [delta for char in text for delta in parser.feed(char)]
        deltas.extend(parser.finish())
        assert "".join(delta.content or "" for delta in deltas) == text.strip()


def test_tool_reasoning_stream_never_interprets_parameter_headers():
    raw = (
        " to=self<|message|>Thinking.<|eom|><|start|>assistant to=f<|message|>"
        '<atem:function_calls><atem:invoke name="f"><atem:parameter name="value">'
        " to=self<|message|>MUST_NOT_STREAM</atem:parameter>"
        "</atem:invoke></atem:function_calls>"
    )
    for width in [1, 3, 7, len(raw)]:
        parser = MuseGlimmerToolReasoningParser()
        output = []
        for i in range(0, len(raw), width):
            output.extend(parser.feed(raw[i : i + width]))
        output.extend(parser.finish())
        assert "".join(d.reasoning_content or "" for d in output) == "Thinking."


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("```\n to=self<|message|>x\n```", ("", "```\n to=self<|message|>x\n```")),
        (" to=user<|message|>```py\nprint(1)<|eom|> \n", ("", "```py\nprint(1)")),
        (" to=self<|message|>~~~\nplan<|eot|>", ("~~~\nplan", "")),
        (
            " to=user<|message|>```\nexample<|eom|> \n```<|eot|>",
            ("", "```\nexample<|eom|> \n```"),
        ),
        (
            " to=self<|message|>t<|eom|><|end|><|start|>assistant to=user<|message|>42",
            ("t<|start|>assistant to=user<|message|>42", ""),
        ),
        (
            " to=user<|message|>```\n<|start|>assistant to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>y\n```",
            (
                "",
                "```\n<|start|>assistant to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>y\n```",
            ),
        ),
    ],
)
def test_quoted_framing_matches_buffered_for_every_split(raw, expected):
    reasoning, visible = _extract_muse_glimmer_reasoning(raw)
    assert (reasoning or "", visible) == expected
    _check_chunks(raw, expected)


@pytest.mark.parametrize("inline", ["```q``` here", "   ```q``` here", "``q``", "`q`"])
def test_line_start_inline_code_preserves_answer_at_every_split(inline):
    thought = "Use\n" + inline
    raw = (
        " to=self<|message|>"
        + thought
        + "<|eom|><|start|>assistant to=user<|message|>answer"
    )
    assert _extract_muse_glimmer_reasoning(raw) == (thought, "answer")
    _check_chunks(raw, (thought, "answer"))


@pytest.mark.parametrize("nested", ["```py", "``` extra", "~~~~"])
def test_invalid_closing_fence_keeps_headers_quoted_at_every_split(nested):
    example = (
        "```\nouter\n"
        + nested
        + "\n<|eom|><|start|>assistant to=self<|message|>quoted\n```"
    )
    raw = " to=user<|message|>" + example
    assert _extract_muse_glimmer_reasoning(raw) == (None, example)
    _check_chunks(raw, ("", example))


def test_parameter_headers_stay_content_without_tools_at_every_split():
    from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (
        _atem,
    )

    example = _atem(
        "edit.edit",
        [("q", "prefix<|eom|><|start|>assistant to=self<|message|>quoted reasoning")],
    )
    raw = " to=edit.edit<|message|>" + example
    assert _extract_muse_glimmer_reasoning(raw) == (None, example)
    _check_chunks(raw, ("", example))


def test_literal_parameter_close_stays_data_at_every_split():
    from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import (
        _atem,
    )

    example = _atem(
        "edit.edit",
        [
            (
                "q",
                "before </atem:parameter> more <|eom|><|start|>assistant to=self<|message|>quoted",
            )
        ],
    )
    raw = " to=edit.edit<|message|>" + example
    assert _extract_muse_glimmer_reasoning(raw) == (None, example)
    _check_chunks(raw, ("", example))


_OPEN_FENCE = "Draft notes:\n```text\nOutline."
_NEXT_USER = "<|eom|><|start|>assistant to=user<|message|>"


@pytest.mark.parametrize("ending", ["", "\n", "<|eot|>"])
@pytest.mark.parametrize("recipient", ["user", "commentary"])
@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_reply_after_an_open_reasoning_fence_at_every_split(fence, recipient, ending):
    # Whether the answer's own code block closes the open one must not matter.
    answer = f"Try this:\n{fence}python\nprint('hello')\n{fence}"
    trace = (
        " to=commentary<|message|>Preparing."
        + _NEXT_USER.replace("user", "self")
        + _OPEN_FENCE
        + _NEXT_USER.replace("user", recipient)
        + answer
        + ending
    )
    expected = (_OPEN_FENCE, "Preparing.\n\n" + answer)
    assert _extract_muse_glimmer_reasoning(trace) == expected
    _check_chunks(trace, expected)


@pytest.mark.parametrize(
    "quoted",
    [
        _NEXT_USER + "An example.<|eom|>",  # EOM promises another message.
        _NEXT_USER + "An example.<|eot|>\nMore notes.",
        _NEXT_USER + "One.<|eom|><|start|>assistant to=commentary<|message|>Two.",
        "<|eom|> to=user<|message|>An example.",
        "\n<|start|>assistant to=user<|message|>An example.",
        _NEXT_USER.replace("user", "self") + "An example.",
        _NEXT_USER.replace("user", "edit.edit") + "An example.",
    ],
    ids=[
        "ends_in_eom",
        "text_after_eot",
        "two_messages",
        "bare_header",
        "no_terminator",
        "self",
        "tool",
    ],
)
def test_quotation_in_an_open_reasoning_fence_stays_private_at_every_split(quoted):
    trace = " to=self<|message|>" + _OPEN_FENCE + quoted
    expected = (_OPEN_FENCE + quoted.removesuffix("<|eom|>"), "")
    reasoning, content = _extract_muse_glimmer_reasoning(trace)
    assert (reasoning, content) == expected
    _check_chunks(trace, expected)

    closed = quoted + "\n```\n"
    trace = " to=self<|message|>" + _OPEN_FENCE + closed + _NEXT_USER + "Done."
    expected = (_OPEN_FENCE + closed, "Done.")
    assert _extract_muse_glimmer_reasoning(trace) == expected
    _check_chunks(trace, expected)


def test_undecided_fenced_reply_is_held_until_the_next_message():
    parser = MuseGlimmerStreamParser()
    ranges = MuseGlimmerStreamParser.visible_ranges("")
    text = " to=self<|message|>" + _OPEN_FENCE + _NEXT_USER + "An example."
    assert "".join(d.reasoning_content for d in parser.feed(text)) == _OPEN_FENCE
    assert ranges(text) == ([], text.index("<|eom|>"))

    later = "\n```\n" + _NEXT_USER + "Done."
    deltas = list(parser.feed(later)) + list(parser.finish())
    assert "".join(d.reasoning_content or "" for d in deltas) == (
        _NEXT_USER + "An example.\n```\n"
    )
    assert "".join(d.content or "" for d in deltas) == "Done."
    spans, frontier = ranges(text + later)
    assert [(text + later)[a:b] for a, b in spans] == ["Done."]
    assert frontier == len(text + later)
