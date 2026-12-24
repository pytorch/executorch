# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Incremental MG framing. Truncated <| headers are suppressed at EOF,
unlike the legacy whole-text fallback; ambiguous bare to= suffixes remain text.
Known standalone controls are suppressed, including in reasoning; unknown tokens
remain body text. Control-only bodies do not add separators between blocks.
No model stop is inferred.
"""

import re
from collections.abc import Iterable

import regex
from executorch.examples.llm_server.python.protocol import DeltaMessage
from executorch.examples.llm_server.python.serving_chat import ToolStreamingParser

from .framing import (
    ASSISTANT_HEADER,
    CONTROL_RE,
    CONTROLS,
    END_RE,
    FenceTracker,
    HEADER_RE,
    IDENT,
    RECIPIENT,
    recipient_headers,
    WHITESPACE,
)

from .tool_parsers.atem import _OPEN_RE, _PARAMETER_END_RE, parameter_value_spans

_IDENT = re.compile(IDENT)
_RECIPIENT = re.compile(RECIPIENT)
_BOUNDARY = re.compile(r"(?<![A-Za-z0-9_])")


def _header_prefix(text: str, pos: int) -> str | None:
    """Return an equivalent bounded prefix, or None if no header is pending."""
    start = pos
    if text[pos : pos + 1] == "<":
        if len(text) - pos < len(ASSISTANT_HEADER):
            return text[pos:] if ASSISTANT_HEADER.startswith(text[pos:]) else None
        if not text.startswith(ASSISTANT_HEADER, pos):
            return None
        pos += len(ASSISTANT_HEADER)
    if text[pos : pos + 1].isspace():
        pos += 1
    prefix = text[start:pos]
    for literal, pattern in (
        ("to=", _RECIPIENT),
        (" constrain=", _IDENT),
        ("<|message|>", None),
    ):
        if literal == " constrain=" and text[pos : pos + 1] != " ":
            continue
        if len(text) - pos < len(literal):
            return prefix + text[pos:] if literal.startswith(text[pos:]) else None
        if not text.startswith(literal, pos):
            return None
        pos += len(literal)
        prefix += literal
        if pattern is not None:
            match = pattern.match(text, pos)
            if match is None:
                return prefix if pos == len(text) else None
            pos = match.end()
            # Any nonempty name has the same continuations as "x". A trailing
            # recipient dot still requires another segment before the message.
            prefix += "x"
            if pattern is _RECIPIENT and pos == len(text) - 1 and text[pos] == ".":
                return prefix + "."
    return None


class _OpeningTag:
    """Track an unfinished ATEM name attribute without rescanning its value."""

    def __init__(self):
        self.phase = "space"
        self.attribute_pos = 0

    def pending(self, text):
        for char in text:
            if self.phase == "space":
                if not char.isspace():
                    return False
                self.phase = "attribute"
            elif self.phase == "attribute":
                if self.attribute_pos == 0 and char.isspace():
                    continue
                if char != 'name="'[self.attribute_pos]:
                    return False
                self.attribute_pos += 1
                if self.attribute_pos == len('name="'):
                    self.phase = "value"
            elif self.phase == "value":
                if char == '"':
                    self.phase = "end"
            elif not char.isspace():
                return False
        return True


class MuseGlimmerStreamParser:
    """Keep only unresolved framing and boundary whitespace, never prior bodies."""

    def __init__(self) -> None:
        self._pending = ""
        self._previous = ""
        self._field = "content"
        self._seen: set[str] = set()
        self._in_block = False
        # Whitespace after the last terminator is discarded at a boundary;
        # earlier whitespace is retained in reasoning. Mark the split without
        # copying either side when another control arrives.
        self._space: list[str] = []
        self._end_space_start: int | None = None
        self._has_header = False
        self._header_allowed = True
        self._fences = FenceTracker()
        self._in_invocation = False
        self._wait_for = None
        self._held = []
        self._wait_tail = ""
        self._opening = None
        self._consumed = self._last_control_end = 0
        self._self_from: int | None = None
        self._header_in_attribute = False

    def _stop_bounds(self, fed_end: int) -> tuple[int, int | None, str | None]:
        """Stable source end, current self interval start, and unresolved grammar.

        Offsets precede any stripping or joining of bodies. They classify the
        source of request stops, not tool eligibility.
        """
        end = self._consumed
        if self._has_header and self._header_allowed:
            # Whitespace after a terminator can still be framing or body text.
            end = self._last_control_end
        elif self._has_header and self._wait_for == "header":
            # This adjacent header can only be quoted in the current body. Its
            # bare prefix is literal either way. A leading special or partial
            # message delimiter might still resolve to a stripped control.
            prefix = self._wait_tail
            if not prefix.startswith("<"):
                _, sep, delimiter = prefix.partition("<")
                end = fed_end - len(sep) - len(delimiter)
        hidden = None if self._header_in_attribute else self._self_from
        return end, hidden, self._wait_for

    def _body(self, text: str) -> list[DeltaMessage]:
        # Leading visible whitespace is stripped even if the block ends here.
        if not self._in_block and self._field == "content":
            text = text.lstrip()
        if not text:
            return []
        stable = text.rstrip()
        if not stable:
            self._space.append(text)
            return []

        # Only join deferred whitespace when it becomes part of emitted text.
        self._end_space_start = None
        end = len(stable)
        if self._space:
            self._space.append(stable)
            stable = "".join(self._space)
            self._space.clear()
        if end < len(text):
            self._space.append(text[end:])
        if not self._in_block:
            if self._field in self._seen:
                stable = (
                    "\n" if self._field == "reasoning_content" else "\n\n"
                ) + stable
            self._seen.add(self._field)
            self._in_block = True
        return [DeltaMessage(**{self._field: stable})]

    def _close_block(self) -> list[DeltaMessage]:
        result = []
        if self._field == "reasoning_content" and self._in_block:
            if self._end_space_start is not None:
                del self._space[self._end_space_start :]
            if self._space:
                result.append(DeltaMessage(reasoning_content="".join(self._space)))
        self._space.clear()
        self._end_space_start = None
        self._in_block = False
        return result

    def _ready(self, text):
        if self._wait_for == "header":
            prefix = _header_prefix(self._wait_tail + text, 0)
            if prefix is None:
                return True
            self._wait_tail = prefix
            return False
        if self._wait_for == "opening":
            assert self._opening is not None
            return not self._opening.pending(text)
        if self._wait_for == "terminator":
            return bool(text and not text.isspace())
        if self._wait_for == "backtick_run":
            text = text.lstrip("`")
            if not text:
                return False
            self._wait_for = "backtick_info"
        tail = self._wait_tail + text
        if self._wait_for in ("line", "backtick_info"):
            self._wait_tail = tail[-8:]
            return (
                (self._wait_for == "backtick_info" and "`" in text)
                or "\n" in tail
                or re.search(r"<\|eo[mt]\|>", tail) is not None
            )
        if re.search(r"</atem:parameter>\s*(?=<atem:parameter|</atem:invoke>)", tail):
            return True
        marker = "</atem:parameter>"
        cut = tail.rfind(marker)
        suffix = tail[cut + len(marker) :].lstrip() if cut >= 0 else None
        if suffix is not None and any(
            token.startswith(suffix) for token in ("<atem:parameter", "</atem:invoke>")
        ):
            self._wait_tail = marker + suffix
        else:
            self._wait_tail = tail[-len(marker) :]
        return False

    def feed(self, text: str) -> Iterable[DeltaMessage]:
        if not text:
            return []
        if self._wait_for is not None:
            self._held.append(text)
            if not self._ready(text):
                return []
            self._pending = "".join(self._held)
            self._held = []
            self._wait_for = None
        else:
            self._pending += text
        result = self._drain(final=False)
        if self._wait_for is not None:
            self._held = [self._pending]
            self._pending = ""
            if self._wait_for not in ("opening", "header"):
                self._wait_tail = ""
                self._ready(self._held[0])
        return result

    def finish(self) -> Iterable[DeltaMessage]:
        if self._wait_for is not None:
            self._pending = "".join(self._held)
            self._held = []
            self._wait_for = None
        return self._drain(final=True) + self._close_block()

    def _atem(self, text, pos, final):
        if text[pos] != "<":
            return pos
        for marker in ("<atem:invoke", "<atem:parameter", "</atem:invoke>"):
            if (
                not final
                and len(text) - pos < len(marker)
                and marker.startswith(text[pos:])
            ):
                return None
        opening = _OPEN_RE.match(text, pos)
        if opening is not None:
            # We consume the whole opening tag, but buffered extraction masks
            # parameter values, not name attributes. A quoted header here
            # means only the buffered spans can certify the current channel.
            self._header_in_attribute |= bool(HEADER_RE.search(text, *opening.span(2)))
            if opening.group(1) == "invoke":
                self._in_invocation = True
                self._fences.scan(text, pos, opening.end())
                return opening.end()
            if self._in_invocation:
                close = _PARAMETER_END_RE.search(text, opening.end())
                if close is not None and (final or close.end() < len(text)):
                    self._fences.scan(text, pos, opening.end())
                    self._fences.scan(text, close.start(), close.end())
                    return close.end()
                if not final:
                    self._wait_for = "parameter"
                    return None
                self._fences.scan(text, pos, opening.end())
                return len(text)
        elif not final and self._hold_opening(text, pos):
            return None
        if text.startswith("</atem:invoke>", pos):
            self._in_invocation = False
        return pos

    def _hold_opening(self, text, pos):
        for marker in ("<atem:invoke", "<atem:parameter"):
            if text.startswith(marker, pos):
                self._opening = _OpeningTag()
                if self._opening.pending(text[pos + len(marker) :]):
                    self._wait_for = "opening"
                    return True
        return False

    def _pending_control(self, text, pos, control):
        if control is not None:
            # Even inside a fence, a recipient's final terminator is stripped.
            # Wait for more body text before treating it as a literal.
            return (
                self._has_header
                and self._fences.in_fence
                and END_RE.match(text, pos) is not None
            )
        return text[pos] == "<" and any(
            len(text) - pos < len(token) and token.startswith(text[pos:])
            for token in CONTROLS
        )

    def _hold_fence(self, text, pos, final):
        if not self._fences.needs_line(text, pos, final):
            return False
        # Recheck a one- or two-marker prefix on the very next feed.
        if len(text) - pos >= 3:
            self._wait_for = (
                "backtick_run"
                if not self._fences.in_fence and text[pos] == "`"
                else "line"
            )
        return True

    def _preamble_end(self, text, pos):
        span = self._fences.disputed_preamble(text, pos)
        if not span:
            return 0
        # Prime the buffered parameter masker if the line begins mid-invocation.
        context = '<atem:invoke name="">\n' if self._in_invocation else ""
        line = context + span
        first = next(recipient_headers(line, parameter_value_spans(line)), None)
        return pos + first.start() - len(context) if first is not None else 0

    def _hold_header(self, text, pos, control, final):
        prefix = _BOUNDARY.match(text, pos) and _header_prefix(text, pos)
        pending = self._pending_control(text, pos, control)
        if prefix or pending:
            if not final:
                if pending and control is not None:
                    self._wait_for = "terminator"
                elif prefix:
                    self._wait_for = "header"
                    self._wait_tail = prefix
                return "wait"
            if text[pos:].lstrip().startswith("<|") and (
                pending or not self._has_header or self._header_allowed
            ):
                return "discard"
        return None

    def _drain(self, *, final: bool) -> list[DeltaMessage]:
        # Retain one source character for the grammar's negative lookbehind.
        text = self._previous + self._pending
        pos = body_start = len(self._previous)
        base = self._consumed - pos
        result = []
        preamble_end = 0
        while pos < len(text):
            if self._hold_fence(text, pos, final):
                break
            if not self._has_header and text[pos] == "`" and pos >= preamble_end:
                preamble_end = self._preamble_end(text, pos)
            atem = self._atem(text, pos, final)
            if atem is None:
                break
            if atem > pos:
                result.extend(self._body(text[body_start:atem]))
                self._header_allowed = False
                pos = body_start = atem
                continue
            header = HEADER_RE.match(text, pos)
            if header:
                if self._fences.in_fence or (
                    self._has_header and not self._header_allowed
                ):
                    self._fences.scan(text, pos, header.end())
                    pos = header.end()
                    continue
                result.extend(self._body(text[body_start:pos]))
                result.extend(self._close_block())
                self._field = (
                    "reasoning_content" if header.group(1) == "self" else "content"
                )
                self._self_from = base + pos if header.group(1) == "self" else None
                self._fences.new_body()
                self._has_header = True
                self._header_allowed = False
                pos = body_start = header.end()
                continue
            control = CONTROL_RE.match(text, pos)
            hold = self._hold_header(text, pos, control, final)
            if hold:
                if hold == "discard":
                    result.extend(self._body(text[body_start:pos]))
                    pos = body_start = len(text)
                break
            if control and pos >= preamble_end:
                body_start, deltas = self._control(text, pos, body_start, control)
                result.extend(deltas)
                pos = control.end()
                self._last_control_end = base + pos
            else:
                self._fences.scan(text, pos, pos + 1)
                if not text[pos].isspace():
                    self._header_allowed = False
                pos += 1
        result.extend(self._body(text[body_start:pos]))
        self._pending = text[pos:]
        self._consumed = base + pos
        self._previous = text[pos - 1 : pos] if pos else ""
        return result

    def _control(self, text, pos, body_start, control):
        quoted = self._fences.in_fence
        self._fences.scan(text, pos, control.end())
        if quoted:
            return body_start, []
        result = self._body(text[body_start:pos])
        # This control proves that whitespace after any previous terminator
        # belongs to the body. Only a new terminator can start another hold.
        self._header_allowed = control.group() in ("<|eom|>", "<|eot|>")
        self._end_space_start = len(self._space) if self._header_allowed else None
        return control.end(), result


class MuseGlimmerToolReasoningParser(ToolStreamingParser):
    """Stream safe content and reasoning before the first possible ATEM block."""

    # Extraction can remove an adjacent recipient along with the ATEM block.
    # Its bytes must never resolve pending framing in the retained text.
    _marker = regex.compile(rf"(?:{HEADER_RE.pattern}{WHITESPACE}*)?</?atem:")

    def __init__(self):
        self._parser = MuseGlimmerStreamParser()
        self._held = []
        self._previous = ""
        self._header = None
        self._gap = False
        self._finished = False
        self._leading = FenceTracker()

    def feed(self, text):
        if self._finished or not text:
            return []
        self._held.append(text)
        # Advance the two unbounded parts without rejoining prior chunks.
        if self._header is not None:
            self._header = _header_prefix(self._header + text, 0)
        if self._header is not None or (self._gap and text.isspace()):
            return []
        text = "".join(self._held)
        self._held.clear()
        if self._leading is not None:
            first = text.lstrip()
            self._leading.scan(text, 0, len(text) - len(first))
            text = first
            if first in ("", "`", "``", "~", "~~"):
                self._held.append(first)
                return []
            # ATEM removal strips the remaining text before recipient parsing.
            # Losing indentation can turn a literal line into an opening fence.
            if first.startswith(("```", "~~~")) and not self._leading.at_fence_indent:
                self._finished = True
                return []
            self._leading = None
        text = self._previous + text
        start = len(self._previous)
        marker = self._marker.search(text, start, partial=True)
        cut = marker.start()  # An empty partial match at EOF means all is safe.
        self._gap = False
        if not marker.partial:
            self._finished = True
        elif cut < len(text):
            self._held.append(text[cut:])
            self._header = _header_prefix(text, cut)
            if self._header is None:
                # The partial match doesn't tell whether whitespace or part of
                # the ATEM signature followed the header. Only whitespace can
                # be extended without reconsidering the held text.
                header = HEADER_RE.match(text, cut)
                self._gap = header is not None and (
                    header.end() == len(text) or text[header.end() :].isspace()
                )
        self._previous = text[cut - 1 : cut]
        return self._parser.feed(text[start:cut])

    def finish(self):
        if self._finished:
            return []
        self._finished = True
        tail = list(self._parser.feed("".join(self._held)))
        return tail + list(self._parser.finish())
