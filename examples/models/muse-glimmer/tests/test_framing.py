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


@pytest.mark.parametrize("marker", [framing.MESSAGE_CONTROL, framing.START_CONTROL])
@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_layout_control_preserves_only_eligible_indentation(marker, fence):
    # Complete controls can consume no column, but cannot start a fresh line
    # or turn two short runs into a fence. Both byte and character offsets are
    # accounted for upstream; these positions are Python string offsets.
    for prefix, indent, opens in [
        ("", "", True),
        (" ", "  ", True),
        ("   ", " ", False),
        ("\t", "", False),
        ("Guide: ", "", False),
    ]:
        text = prefix + marker + indent + fence + "text\n"
        for positions, expected in [
            (None, opens),
            ({len(prefix)}, opens),
            (set(), False),
        ]:
            tracker = framing.FenceTracker(positions)
            tracker.scan(text, 0, len(text))
            assert tracker.in_fence == expected, (prefix, indent, positions)
    split_run = fence[0] * 2 + marker + fence[0] + "\n"
    tracker = framing.FenceTracker()
    tracker.scan(split_run, 0, len(split_run))
    assert not tracker.in_fence


@pytest.mark.parametrize("marker", [framing.MESSAGE_CONTROL, framing.START_CONTROL])
def test_control_inside_open_fence_keeps_closing_run_literal(marker):
    tracker = framing.FenceTracker()
    for line in ("```text\n", marker + "```\n"):
        tracker.scan(line, 0, len(line))
        assert tracker.in_fence
    tracker.scan("```\n", 0, 4)
    assert not tracker.in_fence
