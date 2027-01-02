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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import regex
from executorch.examples.llm_server.python.protocol import DeltaMessage
from executorch.examples.llm_server.python.serving_chat import ToolStreamingParser

from .framing import (
    ASSISTANT_HEADER,
    CONTROL_RE,
    CONTROLS,
    END_RE,
    ends_turn,
    FenceTracker,
    HEADER_RE,
    IDENT,
    MESSAGE_CONTROL,
    RECIPIENT,
    recipient_headers,
    starts_fenced_reply,
    TERMINATORS,
    WHITESPACE,
)

from .tool_parsers.atem import (
    _OPEN_RE,
    _PARAMETER_END_RE,
    _TAG_RE,
    parameter_value_spans,
)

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

    @classmethod
    def at(cls, text, start):
        opening = cls()
        return opening if opening.pending(text, start) else None

    def pending(self, text, start=0):
        for pos in range(start, len(text)):
            char = text[pos]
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


def _parameter_tail(tail, text):
    """Bounded suffix to carry, or None once the close has a real follower."""
    tail += text
    close = _PARAMETER_END_RE.search(tail)
    if close is not None and close.end() < len(tail):
        return None
    marker = "</atem:parameter>"
    cut = tail.rfind(marker)
    suffix = tail[cut + len(marker) :].lstrip() if cut >= 0 else None
    if suffix is not None and any(
        token.startswith(suffix) for token in ("<atem:parameter", "</atem:invoke>")
    ):
        return marker + suffix
    return tail[-len(marker) :]


class _ParameterMask:
    """Length-preserving input for source ranges: only ATEM values are opaque.

    Name attributes can themselves contain framing, fences, or even ATEM tags.
    An undecided opening or close is resumed from bounded lexical state; replay
    its held chunks once, when the syntax is known.
    """

    _tag = regex.compile(
        r"<atem:(?:invoke|parameter)|</atem:(?:invoke|function_calls)>"
    )

    def __init__(self):
        self._active = self.in_value = False
        self._opening = None
        self._held = []
        self._tail = ""
        self.lookahead = 0

    def _tag_end(self, text, tag):
        start, end = tag.span()
        if tag.partial:
            return None
        if text[start + 1] == "/":
            self._active = False
            return end
        if end == len(text):
            return None  # Need the word boundary after the tag name.
        if not _TAG_RE.match(text, start):
            return end
        opening = _OPEN_RE.match(text, start)
        if opening is None:
            self._opening = _OpeningTag.at(text, end)
            if self._opening is not None:
                return None
        if tag.group() == "<atem:invoke":
            self._active = True
        elif self._active and opening is not None:
            # Buffered ATEM starts the close search at the tag, not its value.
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
                self._tail = _parameter_tail(self._tail, text)
                if self._tail is not None:
                    return ""
            text = "".join(self._held)
            self._held.clear()
            self._opening = None
        emitted = self.lookahead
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
            tag = self._tag.search(text, pos, partial=True)
            start = tag.start()
            pieces.append(text[pos:start])
            end = self._tag_end(text, tag)
            if end is None:
                if start < len(text):
                    self._held.append(text[start:])
                    # The signature is never masked, even while its attribute is
                    # pending. It can disprove a preceding EOF terminator now.
                    pieces.append(tag.group())
                    self.lookahead = tag.end() - start
                break
            pieces.append(text[start:end])
            pos = end
        return "".join(pieces)[emitted:]


@dataclass
class _FencedReply:
    """A possible reply behind a fence that reasoning has not closed yet.

    Keep the reading as a quotation, and the source for the reading as a reply,
    until a later message or the end of the turn decides between them.
    """

    start: int
    header: str
    in_invocation: bool
    source: list[str]
    quoted: list[DeltaMessage] = field(default_factory=list)


class MuseGlimmerStreamParser:
    """One framing cursor with delta and raw-source output modes."""

    @classmethod
    def visible_ranges(
        cls, preamble: str
    ) -> Callable[[str], tuple[Sequence[tuple[int, int]], int]]:
        """Track cumulative generated text; preamble establishes framing only.

        The returned spans are a live, parser-owned sequence. Membership below
        the exclusive frontier is permanent; read it before the next update.
        """
        return _RangeStream(cls(), preamble).update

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
        self._fenced_eom: int | None = None
        self._fenced_headers: list[re.Match] = []
        self._reply: _FencedReply | None = None
        self._in_invocation = False
        self._wait_for = None
        self._held = []
        self._wait_tail = ""
        self._opening = None
        self._consumed = self._last_control_end = 0
        self._ranges: list[tuple[int, int]] | None = None

    def _record(self, start, end):
        spans = self._ranges
        assert spans is not None
        start = max(start, 0)  # The prefilled prefix has negative offsets.
        if self._field == "content" and start < end:
            if spans and start <= spans[-1][1]:
                a, b = spans[-1]
                spans[-1] = (a, max(b, end))
            else:
                spans.append((start, end))

    def _source_frontier(self, fed, mask, value_end):
        if self._reply is not None:
            return self._reply.start
        end = self._consumed
        if self._has_header and self._header_allowed:
            end = self._last_control_end  # Whitespace may be removed at a boundary.
        elif self._has_header and self._wait_for == "header":
            prefix = self._wait_tail
            if not prefix.startswith("<"):
                # An interrupted bare header in a body is literal, even before
                # its name resolves. Only its pending control can disappear.
                _, delim, rest = prefix.partition("<")
                end = fed - len(delim) - len(rest)
                self._record(self._consumed, end)
        if mask.in_value and end == fed:
            # A raw terminator at the end of a protected value is still removed
            # by recipient_bodies at EOF. Nothing else in it can be framing.
            self._record(end, value_end)
            return value_end
        return min(end, fed - mask.lookahead)

    def _body_range(self, text, start, end, base) -> list[DeltaMessage]:
        if self._ranges is not None:
            self._record(base + start, base + end)
            return []
        text = text[start:end]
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
        if self._ranges is not None:
            if (
                self._has_header
                and self._header_allowed
                and self._ranges
                and self._ranges[-1][0] >= self._last_control_end
            ):
                self._ranges.pop()  # An accepted header strips the provisional gap.
            return []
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

    def _pause(self, text, pos, base) -> int:
        """Keep an EOM back while a header may still follow it."""
        if self._fenced_eom is not None and text.startswith("<", pos):
            return self._fenced_eom - base
        return pos

    def _hold_reply(self, text, body_start, header, base, result) -> int:
        """Divert output from an EOM whose header may start the reply."""
        if self._fenced_eom is None:
            return body_start
        eom, self._fenced_eom = self._fenced_eom - base, None
        self._fenced_headers.append(header)
        if self._reply is not None or not starts_fenced_reply(self._fenced_headers):
            return body_start
        result.extend(self._body_range(text, body_start, eom, base))
        if self._space:
            result.append(DeltaMessage(reasoning_content="".join(self._space)))
            self._space.clear()
        self._reply = _FencedReply(
            base + eom,
            header.group(),
            self._in_invocation,
            [text[header.end() :]],
        )
        return eom

    def _release_reply(self, result) -> None:
        """Another message followed the possible reply, so it was a quotation."""
        if self._reply is not None:
            result.extend(self._reply.quoted)
            self._reply = None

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
        if self._wait_for in ("line", "backtick_info"):
            tail = self._wait_tail + text
            self._wait_tail = tail[-8:]
            return (
                (self._wait_for == "backtick_info" and "`" in text)
                or "\n" in tail
                or re.search(r"<\|eo[mt]\|>", tail) is not None
            )
        suffix = _parameter_tail(self._wait_tail, text)
        if suffix is None:
            return True
        self._wait_tail = suffix
        return False

    def feed(self, text: str) -> Iterable[DeltaMessage]:
        if not text:
            return []
        if self._reply is not None:
            self._reply.source.append(text)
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
        result = self._drain(final=True)
        source = "".join(self._reply.source) if self._reply is not None else ""
        if not ends_turn(source):
            self._release_reply(result)
        if self._reply is None:
            return result + self._close_block()
        reply = MuseGlimmerStreamParser()
        reply._seen = self._seen
        reply._in_invocation = self._reply.in_invocation
        result.extend(reply.feed(self._reply.header + source))
        result.extend(reply.finish())
        return result

    def _atem(self, text, pos, final):
        if text[pos] != "<" or self._ranges is not None:  # Source input is pre-masked.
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
                self._opening = _OpeningTag.at(text, pos + len(marker))
                if self._opening is not None:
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
        protected = parameter_value_spans(line) if self._ranges is None else ()
        first = next(recipient_headers(line, protected), None)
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
        out = result if self._reply is None else self._reply.quoted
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
                out.extend(self._body_range(text, body_start, atem, base))
                self._header_allowed = False
                self._fenced_eom = None
                pos = body_start = atem
                continue
            header = HEADER_RE.match(text, pos)
            if header:
                if self._fences.in_fence or (
                    self._has_header and not self._header_allowed
                ):
                    body_start = self._hold_reply(text, body_start, header, base, out)
                    out = result if self._reply is None else self._reply.quoted
                    self._fences.scan(text, pos, header.end())
                    pos = header.end()
                    continue
                self._release_reply(result)
                self._fenced_headers.clear()
                out = result
                out.extend(self._body_range(text, body_start, pos, base))
                out.extend(self._close_block())
                self._field = (
                    "reasoning_content" if header.group(1) == "self" else "content"
                )
                self._fences.new_body()
                self._has_header = True
                self._header_allowed = False
                pos = body_start = header.end()
                continue
            control = CONTROL_RE.match(text, pos)
            hold = self._hold_header(text, pos, control, final)
            if hold:
                if hold == "discard":
                    out.extend(self._body_range(text, body_start, pos, base))
                    pos = body_start = len(text)
                break
            if control and pos >= preamble_end:
                body_start, deltas = self._control(text, pos, body_start, control, base)
                out.extend(deltas)
                pos = control.end()
                self._last_control_end = base + pos
            else:
                self._fences.scan(text, pos, pos + 1)
                if not text[pos].isspace():
                    self._header_allowed = False
                    self._fenced_eom = None
                pos += 1
        pos = self._pause(text, pos, base)
        out.extend(self._body_range(text, body_start, pos, base))
        self._pending = text[pos:]
        self._consumed = base + pos
        self._previous = text[pos - 1 : pos] if pos else ""
        return result

    def _control(self, text, pos, body_start, control, base):
        quoted = self._fences.in_fence
        self._fences.scan(text, pos, control.end())
        self._fenced_eom = None
        if quoted:
            if self._has_header and self._field == "reasoning_content":
                if control.group() in TERMINATORS:
                    self._fenced_eom = base + pos
            return body_start, []
        result = self._body_range(text, body_start, pos, base)
        # This control proves that whitespace after any previous terminator
        # belongs to the body. Only a new terminator can start another hold.
        self._header_allowed = control.group() in TERMINATORS
        self._end_space_start = len(self._space) if self._header_allowed else None
        return control.end(), result


class _RangeStream:
    """Feed newly generated raw text, independent of any tool/display filtering."""

    def __init__(self, parser, preamble):
        self._parser = parser
        self.spans = parser._ranges = []
        self._mask = _ParameterMask()
        parser._consumed = -len(preamble)
        masked = self._mask.feed(preamble)
        parser.feed(masked)
        self._fed = len(masked) - len(preamble)
        self._parsed = self._nonspace_end = self._stable = 0
        width = len(TERMINATORS[0])
        self._prefix_tail = preamble[-width:]
        self._prefix_terminated = preamble.rstrip().endswith(TERMINATORS)

    def _value_end(self, text):
        # recipient_bodies strips an EOF terminator from the *raw* body,
        # even when the masked grammar cannot see it. Only inspect its suffix.
        end = self._nonspace_end
        if not end:
            return 0 if self._prefix_terminated else len(text)
        width = len(TERMINATORS[0])
        tail = text[max(0, end - width) : end]
        if end < width:
            tail = self._prefix_tail + tail
        if tail.endswith(TERMINATORS):
            return max(0, end - width)
        if end == len(text):
            i = tail.rfind("<")
            if i >= 0 and any(t.startswith(tail[i:]) for t in TERMINATORS):
                return max(0, end - (len(tail) - i))
        return len(text)

    def update(self, text: str) -> tuple[Sequence[tuple[int, int]], int]:
        if added := text[self._parsed :]:
            if n := len(added.rstrip()):
                self._nonspace_end = self._parsed + n
            self._parsed = len(text)
            masked = self._mask.feed(added)
            self._fed += len(masked)
            self._parser.feed(masked)
            end = (
                self._value_end(text)
                if self._mask.in_value and self._parser._has_header
                else len(text)
            )
            end = self._parser._source_frontier(self._fed, self._mask, end)
            # Confirming a parameter close can hand a previously visible ATEM
            # signature to the framing cursor as lookahead. It stays visible.
            self._stable = max(self._stable, end)
        return self.spans, self._stable


class SelectiveInitialParser(ToolStreamingParser):
    """Stream only the authenticated initial reserved channel's plain prefix.

    The v1 worker masks the initial header, or the frontend supplies an exact
    verified prefill. Subsequent controls in free text are not authenticated
    by the text stream. Stop feeding before any '<' in the body.
    """

    def __init__(self, parser):
        self._parser = parser
        self._header = ""
        self._frozen = False

    def feed(self, text):
        if self._frozen:
            return []
        prefix = ""
        if self._header is not None:
            text = self._header + text
            for name in ("self", "commentary", "user"):
                header = f" to={name}{MESSAGE_CONTROL}"
                if text.startswith(header):
                    prefix, text = header, text[len(header) :]
                    self._header = None
                    break
                if header.startswith(text):
                    self._header = text
                    return []
            else:
                self._frozen = True
                return []
        safe, marker, _ = text.partition("<")
        self._frozen = bool(marker)
        return self._parser.feed(prefix + safe)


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
