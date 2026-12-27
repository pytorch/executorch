# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Recipient headers change channels only after the current message ends."""

import re
from bisect import bisect_left
from dataclasses import dataclass
from itertools import chain

import regex

RESERVED_RECIPIENTS = frozenset({"self", "user", "commentary"})
IDENT = r"[a-zA-Z0-9_-]+"
RECIPIENT = rf"{IDENT}(?:\.{IDENT})*"
# Python's str.isspace() includes four ASCII separators that regex's \s omits.
# Keep complete and partial matches on the same header grammar.
WHITESPACE = r"[\s\x1c-\x1f]"
HEADER_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:<\|start\|>assistant)?{WHITESPACE}?to=({RECIPIENT})"
    rf"(?: constrain={IDENT})?<\|message\|>"
)
START_CONTROL = "<|start|>"
ASSISTANT_HEADER = START_CONTROL + "assistant"
TERMINATORS = ("<|eom|>", "<|eot|>")
CONTROLS = (
    START_CONTROL,
    *(f"<|{name}|>" for name in ("message", "channel", "constrain", "end")),
    *TERMINATORS,
)
TERMINATORS = CONTROLS[-2:]
CONTROL_RE = re.compile("|".join(map(re.escape, CONTROLS)))
END_RE = re.compile(r"<\|eo[mt]\|>\s*$")
_LINE_END = re.compile(r"\n|<\|eo[mt]\|>")
_BACKTICK_INFO_END = re.compile(r"`|\n|<\|eo[mt]\|>")
_BODY_CONTROL_RE = re.compile(HEADER_RE.pattern + "|" + CONTROL_RE.pattern)


class FenceTracker:
    """Recognize whole Markdown fence lines before interpreting their controls."""

    def __init__(self):
        self.marker = None
        self.width = 3
        self.new_body()

    @property
    def in_fence(self):
        return self.marker is not None

    def new_body(self):
        self.indent = 0

    @property
    def at_fence_indent(self):
        """Whether a fence opener or closer is allowed at this column."""
        return self.indent <= 3

    def needs_line(self, text, pos, final):
        if final or text[pos] not in "`~" or not self.at_fence_indent:
            return False
        end = pos
        while end < len(text) and text[end] == text[pos]:
            end += 1
        if end - pos < 3 and end < len(text):
            return False
        boundary = (
            _BACKTICK_INFO_END if not self.in_fence and text[pos] == "`" else _LINE_END
        )
        return boundary.search(text, end) is None

    def disputed_preamble(self, text, pos):
        """Return the inline span through the tick that disqualified its fence.

        Header discovery sees that tick, but prefix cleaning stops at the first
        header. Only that truncated slice can quote otherwise standalone controls.
        """
        if self.in_fence or not self.at_fence_indent or not text.startswith("```", pos):
            return ""
        run = pos + 3
        while run < len(text) and text[run] == "`":
            run += 1
        boundary = _BACKTICK_INFO_END.search(text, run)
        if (
            boundary
            and boundary.group() == "`"
            and HEADER_RE.search(text, run, boundary.start())
        ):
            return text[pos : boundary.end()]
        return ""

    def scan(self, text, start, end):
        for pos in range(start, end):
            char = text[pos]
            if char == "\n":
                self.new_body()
            elif char in " \t" and self.at_fence_indent:
                self.indent += 1 if char == " " else 4 - self.indent % 4
            elif char in "`~" and self.at_fence_indent:
                self._line(text, pos)
                self.indent = 4
            else:
                self.indent = 4

    def _line(self, text, pos):
        end = text.find("\n", pos)
        line = text[pos : end if end >= 0 else len(text)]
        run = len(line) - len(line.lstrip(line[0]))
        suffix = re.split(r"<\|eo[mt]\|>", line[run:], maxsplit=1)[0]
        if self.marker is None:
            if run >= 3 and (line[0] == "~" or "`" not in suffix):
                self.marker, self.width = line[0], run
        elif line[0] == self.marker and run >= self.width and not suffix.strip(" \t\r"):
            self.marker = None


def wire_tool_name(name: str) -> str:
    return name if "." in name else f"{name}.{name}"


def _masked_text(text, spans, start=0, end=None):
    end = len(text) if end is None else end
    pieces, offset = [], start
    index = max(0, bisect_left(spans, (start,)) - 1)
    while index < len(spans) and spans[index][0] < end:
        begin, stop = spans[index]
        begin, stop = max(begin, start), min(stop, end)
        if stop > begin:
            pieces.extend((text[offset:begin], " " * (stop - begin)))
            offset = stop
        index += 1
    pieces.append(text[offset:end])
    return "".join(pieces)


def body_spans(text, start=0, end=None, protected_spans=()):
    """Source ranges retained in a body, preserving quoted controls and headers."""
    visible = _masked_text(text, protected_spans, start, end)
    cursor = scanned = 0
    fences = FenceTracker()
    for match in _BODY_CONTROL_RE.finditer(visible):
        fences.scan(visible, scanned, match.start())
        scanned = match.end()
        quoted = match.group(1) or fences.in_fence
        fences.scan(visible, match.start(), match.end())
        if quoted:
            continue
        if cursor < match.start():
            yield start + cursor, start + match.start()
        cursor = match.end()
    if cursor < len(visible):
        yield start + cursor, start + len(visible)


def clean_body(text):
    return "".join(text[start:end] for start, end in body_spans(text))


_HEADER_PREFIX_RE = regex.compile(HEADER_RE.pattern)


@dataclass(frozen=True)
class PendingHeader:
    start: int
    withhold_calls: bool


def pending_recipient_header(text, protected_spans) -> PendingHeader | None:
    """Find unfinished framing; an ambiguous bare recipient does not imply a tool."""
    if protected_spans and protected_spans[-1][1] == len(text):
        return None
    start = 0
    for terminator in TERMINATORS:
        offset = text.rfind(terminator)
        if offset >= 0:
            start = max(start, offset + len(terminator))
    while start < len(text) and text[start].isspace():
        start += 1
    if start == len(text):
        return None  # A bare terminator does not promise another call.
    match = _HEADER_PREFIX_RE.fullmatch(text, start, partial=True)
    if match is None or not match.partial:
        return None
    explicit = text.startswith(START_CONTROL, start)
    if not explicit and not text.startswith("to=", start):
        return None  # Bare "t" and "to" could be ordinary prose.

    # group(1) is unset until a delimiter closes the name. After START even
    # "user" can still become "user_lookup". A bare ambiguous prefix alone
    # is not enough to revoke an earlier call, but its framing isn't replayable.
    name = match.group(1)
    withhold_calls = name not in RESERVED_RECIPIENTS
    if name is None and not explicit:
        prefix = text[start + len("to=") :]
        withhold_calls = bool(prefix) and not any(
            reserved.startswith(prefix) for reserved in RESERVED_RECIPIENTS
        )
    for header in recipient_headers(text, protected_spans, trailing=match):
        if header is match:
            return PendingHeader(start, withhold_calls)
    return None


def recipient_headers(text, protected_spans=(), *, trailing=None):
    visible = _masked_text(text, protected_spans)
    previous = None
    scanned = 0
    fences = FenceTracker()
    headers = HEADER_RE.finditer(visible)
    if trailing is not None:
        headers = chain(headers, (trailing,))
    for header in headers:
        fences.scan(visible, scanned, header.start())
        scanned = header.end()
        if fences.in_fence:
            fences.scan(visible, header.start(), header.end())
            continue
        if previous is not None:
            end = header.start()
            while end > previous.end() and text[end - 1].isspace():
                end -= 1
            if not text.endswith(TERMINATORS, previous.end(), end):
                fences.scan(visible, header.start(), header.end())
                continue
        fences.new_body()
        yield header
        previous = header


def recipient_bodies(text, protected_spans=()):
    headers = list(recipient_headers(text, protected_spans))
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        terminator = END_RE.search(text, header.end(), end)
        if terminator is not None:
            end = terminator.start()
        yield header, header.end(), end
