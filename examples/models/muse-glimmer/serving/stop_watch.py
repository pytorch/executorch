# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Classify complete raw request stops against incremental Harmony framing."""

from executorch.examples.llm_server.python.serving_chat import (
    _first_new_stop,
    _safe_emit_end,
    ContentStopDecision,
)

from .framing import CONTROLS, END_RE
from .stream_parser import MuseGlimmerStreamParser

_TERMINATORS = [control for control in CONTROLS if END_RE.fullmatch(control)]


class MuseGlimmerStopWatch:
    def __init__(self, stops, preamble, visible_match):
        self._stops = stops
        self._visible_match = visible_match
        self._cursor = MuseGlimmerStreamParser()
        self._cursor.feed(preamble)
        self._prefix = len(preamble)
        self._parsed = self._nonspace_end = 0
        self._hold = None
        self._recheck_at = 0

    def _advance(self, text):
        # Advance only when a match needs classifying, never reparse an old body.
        added = text[self._parsed :]
        if body := added.rstrip():
            self._nonspace_end = self._parsed + len(body)
        self._cursor.feed(added)
        self._parsed = len(text)
        stable, hidden, pending = self._cursor._stop_bounds(self._prefix + len(text))
        stable -= self._prefix
        if pending == "parameter":
            # The open value protects its contents from recipient parsing. Only
            # the raw trailing terminator (and its whitespace) can still be
            # removed by recipient_bodies at EOF, even inside a parameter.
            stable = _safe_emit_end(text, _TERMINATORS)
            for terminator in _TERMINATORS:
                if text.endswith(terminator, 0, self._nonspace_end):
                    stable = self._nonspace_end - len(terminator)
                    break
        return stable, hidden, pending

    def __call__(self, text: str, new_from: int) -> ContentStopDecision:
        first = _first_new_stop(text, self._stops, new_from)
        if first is None and (self._hold is None or len(text) < self._recheck_at):
            return ContentStopDecision(hold_from=self._hold)
        if self._hold is not None:
            first = self._hold if first is None else min(first, self._hold)

        stable, hidden, pending = self._advance(text)
        if first < stable:
            if (
                hidden is None or first < hidden - self._prefix
            ) and self._visible_match(text, first, stable):
                return ContentStopDecision(cancel=True)
            first = _first_new_stop(text, self._stops, stable, first)
        self._hold = first
        # A quoted trailing terminator is hidden at logical EOF. Keep the
        # parser behind it and revisit on growth, or immediately on a fresh hit.
        self._recheck_at = 2 * len(text) if pending == "terminator" else 0
        return ContentStopDecision(hold_from=first)
