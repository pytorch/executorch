# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Classify complete raw request stops against incremental Harmony framing."""

from bisect import bisect_left

import regex
from executorch.examples.llm_server.python.serving_chat import (
    _first_new_stop,
    _safe_emit_end,
    ContentStopDecision,
)

from .framing import CONTROLS, END_RE, recipient_headers
from .stream_parser import _OpeningTag, _parameter_tail, MuseGlimmerStreamParser
from .tool_parsers.atem import _OPEN_RE, _PARAMETER_END_RE, _TAG_RE

_TERMINATORS = [control for control in CONTROLS if END_RE.fullmatch(control)]
# The subset of ATEM tags that can change parameter_value_spans.
_TAG = regex.compile(r"<atem:(?:invoke|parameter)|</atem:(?:invoke|function_calls)>")


class _ParameterMask:
    """Mask values, not name attributes, before *any* Harmony/fence lookahead."""

    def __init__(self):
        self._active = False
        self._opening = None
        self._held = []
        self._tail = ""
        self.in_value = False
        self.lookahead = 0

    def _tag_end(self, text, tag):
        start, end = tag.span()
        if tag.partial:
            return None
        if text[start + 1] == "/":
            self._active = False
            return end
        if end == len(text):
            return None  # The word boundary after the tag name isn't known yet.
        if not _TAG_RE.match(text, start):
            return end
        opening = _OPEN_RE.match(text, start)
        if opening is None:
            pending = _OpeningTag()
            if pending.pending(text, end):
                self._opening = pending
                return None
        if tag.group() == "<atem:invoke":
            # An invoke name can itself contain a tag. Do not skip the attribute.
            self._active = True
        elif self._active and opening is not None:
            # The buffered scanner searches for a close from the *tag start*;
            # a malformed quoted name can contain that close and its follower.
            close = _PARAMETER_END_RE.search(text, start, opening.end())
            if close is not None:
                return close.end()
            self.in_value = True
            return opening.end()
        return end

    def feed(self, text):
        if self._held:
            self._held.append(text)
            if self._opening is not None and self._opening.pending(text):
                return ""
            if self.in_value:
                tail = _parameter_tail(self._tail, text)
                if tail is not None:
                    self._tail = tail
                    return ""
            text = "".join(self._held)
            self._held.clear()
            self._opening = None
        previous = self.lookahead
        self.lookahead = 0
        pieces = []
        pos = 0
        while True:
            if self.in_value:
                close = _PARAMETER_END_RE.search(text, pos)
                if close is None or close.end() == len(text):
                    self._held.append(text[pos:])
                    self._tail = _parameter_tail("", self._held[0])
                    break
                pieces.extend((" " * (close.start() - pos), close.group()))
                self.in_value = False
                pos = close.end()
            tag = _TAG.search(text, pos, partial=True)
            start = tag.start()
            pieces.append(text[pos:start])
            end = self._tag_end(text, tag)
            if end is None:
                if start < len(text):
                    self._held.append(text[start:])
                    # Even an unfinished tag can settle earlier framing (e.g.
                    # a quoted terminator is no longer at EOF). The literal
                    # ATEM signature is never in a protected value.
                    pieces.append(tag.group())
                    self.lookahead = tag.end() - start
                break
            pieces.append(text[start:end])
            pos = end
        return "".join(pieces)[previous:]


class _VisibleRanges(MuseGlimmerStreamParser):
    """Same framing cursor, but retain absolute source ranges instead of deltas."""

    def __init__(self):
        super().__init__()
        self.spans = []

    def _atem(self, text, pos, final):
        # The input is already masked; raw attributes are ordinary Harmony text.
        return pos

    def _preamble_end(self, text, pos):
        # Do not apply a second ATEM mask to the already masked source.
        disputed = self._fences.disputed_preamble(text, pos)
        header = next(recipient_headers(disputed), None) if disputed else None
        return pos + header.start() if header is not None else 0

    def _record(self, start, end):
        if self._field == "content" and start < end:
            if self.spans and start <= self.spans[-1][1]:
                a, b = self.spans[-1]
                self.spans[-1] = (a, max(b, end))
            else:
                self.spans.append((start, end))

    def _body_range(self, text, start, end, base):
        self._record(base + start, base + end)
        return []

    def _close_block(self):
        if self._has_header and self._header_allowed and self.spans:
            # Post-terminator whitespace was provisional. An accepted next
            # header strips the entire gap from the preceding recipient body.
            if self.spans[-1][0] >= self._last_control_end:
                self.spans.pop()
        return []

    def stable_end(self, fed_end):
        end = self._consumed
        if self._has_header and self._header_allowed:
            return self._last_control_end
        if self._has_header and self._wait_for == "header":
            # An adjacent bare header is literal whether or not it completes.
            # Its partial message delimiter might still become a filtered token.
            prefix = self._wait_tail
            if not prefix.startswith("<"):
                _, sep, delimiter = prefix.partition("<")
                end = fed_end - len(sep) - len(delimiter)
                self._record(self._consumed, end)
        return end

    def match(self, text, stops, prefix, first, end):
        # An occurrence must fit in one retained source interval. Do not join
        # across a filtered control, or walk intervals from earlier callbacks.
        index = max(0, bisect_left(self.spans, (first + prefix,)) - 1)
        while index < len(self.spans):
            a, b = self.spans[index]
            if a >= end + prefix:
                break
            lo, hi = max(first, a - prefix), min(end, b - prefix)
            if any(text.find(stop, lo, hi) >= 0 for stop in stops):
                return True
            index += 1
        return False


class MuseGlimmerStopWatch:
    def __init__(self, stops, preamble):
        self._stops = stops
        self._mask = _ParameterMask()
        self._cursor = _VisibleRanges()
        self._cursor.feed(preamble)
        self._prefix = self._fed = len(preamble)
        self._parsed = self._nonspace_end = self._stable = 0
        self._hold = None

    def _advance(self, text):
        added = text[self._parsed :]
        if body := added.rstrip():
            self._nonspace_end = self._parsed + len(body)
        self._parsed = len(text)
        masked = self._mask.feed(added)
        self._cursor.feed(masked)
        self._fed += len(masked)
        end = self._cursor.stable_end(self._fed)
        if self._mask.in_value and end == self._fed:
            # The value (including an unconfirmed closing tag) cannot contain
            # Harmony syntax. A raw trailing terminator can still be stripped
            # at EOF, though, even inside a protected value.
            stable = len(text)
            if self._cursor._has_header:
                stable = _safe_emit_end(text, _TERMINATORS)
                for terminator in _TERMINATORS:
                    if text.endswith(terminator, 0, self._nonspace_end):
                        stable = self._nonspace_end - len(terminator)
                        break
            self._cursor._record(end, self._prefix + stable)
            return stable
        # A fence-info line can remain undecided until its *unmasked* end.
        # Keep the whole unresolved line, rather than guessing its channel.
        return min(end, self._fed - self._mask.lookahead) - self._prefix

    def __call__(self, text: str, new_from: int) -> ContentStopDecision:
        first = _first_new_stop(text, self._stops, new_from)
        if self._hold is not None:
            first = self._hold if first is None else min(self._hold, first)
        if first is not None:
            stable = self._advance(text)
            # A held match can straddle the frontier throughout a long pending
            # header. No old match changed while the frontier stayed still.
            if self._stable < stable and first < stable:
                if self._cursor.match(text, self._stops, self._prefix, first, stable):
                    return ContentStopDecision(cancel=True)
                first = _first_new_stop(text, self._stops, stable, first)
            self._stable = stable
        self._hold = first
        return ContentStopDecision(hold_from=first)
