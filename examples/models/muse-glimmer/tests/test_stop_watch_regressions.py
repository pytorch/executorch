# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Source-offset contracts for live Harmony stop classification."""

import pytest

from executorch.examples.llm_server.python.protocol import ChatCompletionRequest
from executorch.examples.models.muse_glimmer.serving.framing import CONTROLS
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    client_for,
    request,
)

_MESSAGE, _EOM = CONTROLS[1], CONTROLS[5]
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
    ],
    ids=[
        "cross-channel",
        "quoted",
        "new-header",
        "value",
        "attribute",
        "value-terminator",
    ],
)
def test_stop_watch_source_offsets(preamble, chunks, stops, holds, cancels):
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
