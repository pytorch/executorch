# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest

pytest.importorskip("regex", reason="requires the incremental framing matcher")

from executorch.examples.llm_server.python.tool_parsers.types import (  # noqa: E402
    ToolTurnCutoff,
)
from executorch.examples.models.muse_glimmer.serving import framing  # noqa: E402


def test_partial_recipient_commits_to_segments_and_the_dotted_tail():
    # Removing possessive repetition used to preserve the language but make
    # matching superlinear. Check the compiled pattern, not elapsed CI time.
    segment = framing.IDENT + "+"
    assert rf"to=({segment}(?:\.{segment})*+)" in framing._HEADER_PREFIX_RE.pattern


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize(
    "name,constraint", [("user", ""), ("user.Tools-v2._3d", " constrain=9-json")]
)
def test_pending_recipient_header_at_every_cut(started, name, constraint):
    boundary = framing.EOT + "\n "
    intro = (framing.ASSISTANT_HEADER + "\x1c" if started else "") + "to="
    header = intro + name + constraint + framing.MESSAGE_CONTROL
    first_pending = len(framing.START_CONTROL if started else "to=")
    for cut in range(len(header) + 1):
        text = boundary + header[:cut]
        expected = None
        if first_pending <= cut < len(header):
            delimited = cut > len(intro) + len(name)
            expected = ToolTurnCutoff(
                start=len(boundary), withhold_calls=not (delimited and name == "user")
            )
        assert framing.pending_recipient_header(text, ()) == expected, text


@pytest.mark.parametrize("name", [".edit", "edit..v2", "edit. ", "edit.é"])
def test_invalid_dotted_recipient_is_not_pending(name):
    assert framing.pending_recipient_header("to=" + name, ()) is None
