# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Source-offset contracts for live Harmony stop classification."""

import pytest

from executorch.examples.llm_server.python.protocol import ChatCompletionRequest
from executorch.examples.models.muse_glimmer.serving import serve
from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS
from executorch.examples.models.muse_glimmer.serving.stream_parser import (
    MuseGlimmerStreamParser,
)
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    client_for,
    request,
)
from executorch.examples.models.muse_glimmer.tests.test_review_regressions import (
    _post_stop_chunks,
)

_MESSAGE, _CHANNEL, _EOM = CONTROLS[1], CONTROLS[2], CONTROLS[5]
_SELF, _USER = " to=self" + _MESSAGE, " to=user" + _MESSAGE
_PARAMETER = '<atem:invoke name="f.f"><atem:parameter name="q">'


@pytest.mark.parametrize(
    "preamble,chunks,stops,holds,cancels",
    [
        # A stop cannot jump from a self body through its framing into content.
        (
            _SELF,
            ["x" + _EOM, _USER + "ok", "!"],
            ["x" + _EOM + _USER + "ok", "!"],
            {},
            [3],
        ),
        # Quoted bare recipient bytes are literal, even while its name grows.
        (_USER, ["example: to=", "long", "self"], ["self"], {}, [3]),
        # The same prefix after a terminator might be a channel transition.
        (
            _USER,
            ["example" + _EOM, " to=self", _MESSAGE, "private"],
            ["self"],
            {2: "self"},
            [],
        ),
        # ATEM protects parameter bytes from recipient parsing; a stop in the
        # raw value must cancel before more value bytes or the closing tag.
        (None, [" to=f.f" + _MESSAGE + _PARAMETER, "answer!"], ["!"], {}, [2]),
        # A quoted opening tag can contain a real recipient transition. Its
        # name is not a protected parameter value in buffered extraction.
        (
            _SELF,
            ['An example: <atem:invoke name="' + _EOM + _USER + '">', "answer!"],
            ["!"],
            {},
            [2],
        ),
        # A trailing protected terminator can be stripped at EOF, then revealed.
        (
            None,
            [" to=f.f" + _MESSAGE + _PARAMETER, _EOM, " ", "more"],
            [_EOM],
            {2: _EOM, 3: _EOM},
            [4],
        ),
        # Both endpoints are visible, but the control between them is stripped.
        # Inside the fence exactly the same raw sequence is one retained span.
        (
            _USER,
            ["a" + _CHANNEL + "b\n", "~~~text\n", "a" + _CHANNEL, "b"],
            ["a" + _CHANNEL + "b"],
            {},
            [4],
        ),
        # Neither the self header nor the control inside a parameter is framing.
        (
            _USER,
            ["Example: " + _PARAMETER + _EOM + _SELF + "a" + _CHANNEL, "b"],
            ["a" + _CHANNEL + "b"],
            {},
            [2],
        ),
        # The cursor finishes both chunks in self, but a generated visible body
        # inside the second chunk contains a stop. The prefilled header is not output.
        (_SELF, ["!", _EOM + _USER + "ok!" + _EOM + _SELF + "later!"], ["!"], {}, [2]),
        # A miss overlapping a removed control must not skip a later visible
        # match ending in the very same chunk, even without an initial header.
        (None, ["left a" + _CHANNEL, "b!"], ["a" + _CHANNEL + "b", "b!"], {}, [2]),
        # The mask begins at the value, but visible source is contiguous across it.
        (_USER, ["Example: " + _PARAMETER, "Green."], ['q">Green'], {}, [2]),
        # Conversely a quoted *attribute* can switch out of visible content.
        (
            _USER,
            [
                'Example: <atem:invoke name="' + _EOM + _SELF + '">',
                "note.",
                _EOM + _USER + "no",
                "te.",
            ],
            ["note."],
            {},
            [4],
        ),
    ],
    ids=[
        "cross-channel",
        "quoted",
        "new-header",
        "value",
        "attribute",
        "value-terminator",
        "stripped-middle-then-fenced-literal",
        "parameter-literal-header-and-control",
        "prefilled-and-currently-hidden-with-visible-stop",
        "overlapping-crossing-and-contained-stops",
        "across-parameter-mask-start",
        "attribute-enters-hidden-channel",
    ],
)
def test_stop_watch_source_offsets(preamble, chunks, stops, holds, cancels):
    """Assert holds in generated-source coordinates, excluding any prefilled header."""
    _, serving = client_for("")
    req = ChatCompletionRequest(**dict(request({}, True), stop=stops))
    watch = serving._content_stop_watch(req, preamble)
    text = ""
    for step, chunk in enumerate(chunks, 1):
        old_end = len(text)
        text += chunk
        result = watch(text, old_end)
        assert result.cancel == (step in cancels)
        assert result.hold_from == (text.index(holds[step]) if step in holds else None)


def _channel_chunks(n):
    return (
        [_USER]
        + ["Line" + _CHANNEL + "."] * n
        + [_EOM + _SELF + "channel noted.", _EOM + _USER + "Next" + _CHANNEL + "."] * n
        + ["Final chan", "nel."]
    )


@pytest.mark.parametrize("n", [8, 16])
def test_stop_watch_visibility_work(monkeypatch, n):
    """Count raw characters passed to framing scans, not calls or wall time."""
    # The old whole-turn spans alone saw 5,673 and 19,633 chars respectively.
    work = 0
    drain = MuseGlimmerStreamParser._drain

    def count_input(scan):
        def counted(text):
            nonlocal work
            work += len(text)
            return scan(text)

        return counted

    def counted_drain(parser, *, final):
        nonlocal work
        work += len(parser._previous) + len(parser._pending)
        return drain(parser, final=final)

    monkeypatch.setattr(
        serve,
        "_muse_glimmer_visible_spans",
        count_input(serve._muse_glimmer_visible_spans),
    )
    monkeypatch.setattr(MuseGlimmerStreamParser, "_drain", counted_drain)
    _, serving = client_for("")
    req = ChatCompletionRequest(**dict(request({}, True), stop="channel"))
    watch = serving._content_stop_watch(req, None)
    # Older watchers fed the cursor directly, without an incremental ATEM mask.
    if hasattr(watch, "_mask"):
        monkeypatch.setattr(watch._mask, "feed", count_input(watch._mask.feed))
    parts = _channel_chunks(n)
    text = ""
    for step, part in enumerate(parts, 1):
        start = len(text)
        text += part
        assert watch(text, start).cancel == (step == len(parts))
    assert 0 < work <= 4 * len(text)


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "sse"])
def test_stop_watch_stripped_controls_and_channel_transitions(stream):
    """Only the final literal occurrence cancels generation and truncates content."""
    parts = _channel_chunks(3)
    message, finish, cancelled, ids = _post_stop_chunks(parts, "channel", stream)
    assert cancelled == [len(parts)]
    assert message["content"] == "Line.Line.Line.\n\nNext.\n\nNext.\n\nNext.Final"
    assert message["reasoning_content"] == "\n".join(["channel noted."] * 3)
    assert finish == "stop" and ids is None
