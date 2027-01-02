# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Recipient headers change channels only after the current message ends."""

import re
from bisect import bisect_left
from itertools import chain

import regex
from executorch.examples.llm_server.python.tool_parsers.types import ToolTurnCutoff

RESERVED_RECIPIENTS = frozenset({"self", "user", "commentary"})
REPLY_RECIPIENTS = RESERVED_RECIPIENTS - {"self"}
IDENT = r"[a-zA-Z0-9_-]+"
# Match str.isspace() in both re and the incremental regex matcher. The
# Unicode White_Space property omits Python's four ASCII information separators.
WHITESPACE = r"[\s\x1c-\x1f]"


def _recipient_pattern(*, possessive=False):
    suffix = "+" if possessive else ""
    segment = IDENT + suffix
    return rf"{segment}(?:\.{segment})*{suffix}"


def _header_pattern(recipient):
    return (
        rf"(?<![A-Za-z0-9_])(?:<\|start\|>assistant)?{WHITESPACE}?to=({recipient})"
        rf"(?: constrain={IDENT})?<\|message\|>"
    )


RECIPIENT = _recipient_pattern()
HEADER_RE = re.compile(_header_pattern(RECIPIENT))
# Neither '.' nor an identifier character can begin the header suffix. The
# partial matcher can commit to each segment and never reconsider earlier ones.
_HEADER_PREFIX_RE = regex.compile(_header_pattern(_recipient_pattern(possessive=True)))
MESSAGE_CONTROL = "<|message|>"
START_CONTROL = "<|start|>"
ASSISTANT_HEADER = START_CONTROL + "assistant"
EOM, EOT = "<|eom|>", "<|eot|>"
TERMINATORS = (EOM, EOT)
CONTROLS = (
    START_CONTROL,
    MESSAGE_CONTROL,
    *(f"<|{name}|>" for name in ("channel", "constrain", "end")),
    *TERMINATORS,
)
CONTROL_RE = re.compile("|".join(map(re.escape, CONTROLS)))
END_RE = re.compile(r"<\|eo[mt]\|>\s*$")
_LINE_END = re.compile(r"\n|<\|eo[mt]\|>")
_BACKTICK_INFO_END = re.compile(r"`|\n|<\|eo[mt]\|>")
_BODY_CONTROL_RE = re.compile(HEADER_RE.pattern + "|" + CONTROL_RE.pattern)


class FenceTracker:
    """Recognize whole Markdown fence lines before interpreting their controls."""

    def __init__(self, layout_controls=None):
        # Text-only callers see spellings; selected projection can supply the
        # positions of actual control IDs so ordinary byte spellings stay text.
        self.layout_controls = layout_controls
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
        pos = start
        while pos < end:
            if not self.at_fence_indent:
                # Only a new line can make a fence eligible again.
                pos = text.find("\n", pos, end)
                if pos < 0:
                    return
            char = text[pos]
            if (
                char == "<"
                and not self.in_fence
                and (self.layout_controls is None or pos in self.layout_controls)
            ):
                # Do not reset the indent or splice fragments of a fence run.
                if text.startswith(MESSAGE_CONTROL, pos, end):
                    pos += len(MESSAGE_CONTROL)
                    continue
                if text.startswith(START_CONTROL, pos, end):
                    pos += len(START_CONTROL)
                    continue
            if char == "\n":
                self.new_body()
            elif char in " \t":
                self.indent += 1 if char == " " else 4 - self.indent % 4
            elif char in "`~":
                self._line(text, pos)
                self.indent = 4
            else:
                self.indent = 4
            pos += 1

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


def body_spans(text, start=0, end=None, protected_spans=(), *, layout_controls=None):
    """Source ranges retained in a body, preserving quoted controls and headers."""
    visible = _masked_text(text, protected_spans, start, end)
    cursor = scanned = 0
    fences = FenceTracker(layout_controls)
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


def pending_recipient_header(text, protected_spans) -> ToolTurnCutoff | None:
    """Check for an unfinished START_CONTROL or `to=` header after the last terminator."""
    if protected_spans and protected_spans[-1][1] == len(text):
        return None
    start = 0
    for terminator in TERMINATORS:
        offset = text.rfind(terminator)
        if offset >= 0:
            start = max(start, offset + len(terminator))
    while start < len(text) and text[start].isspace():
        start += 1
    if not text.startswith((START_CONTROL, "to="), start):
        return None  # A bare terminator, "t", or "to" is not a pending header.
    match = _HEADER_PREFIX_RE.fullmatch(text, start, partial=True)
    if match is None or not match.partial:
        return None

    # The name is undelimited until group(1) closes. In either wire form
    # `user` can still grow into `user_lookup`; only a delimited reserved
    # name rules out another tool call.
    withhold_calls = match.group(1) not in RESERVED_RECIPIENTS
    for header in recipient_headers(text, protected_spans, trailing=match):
        if header is match:
            return ToolTurnCutoff(start, withhold_calls)
    return None


def _after_terminator(text, start, pos):
    while pos > start and text[pos - 1].isspace():
        pos -= 1
    return text.endswith(TERMINATORS, start, pos)


def ends_turn(text, start=0):
    """Whether the message at `start` is the last: EOM promises another one."""
    body, _, rest = text[start:].partition(EOT)
    return EOM not in body and not rest.strip()


def starts_fenced_reply(headers):
    """Whether `headers`, left in a fence that reasoning opened, start the reply.

    The model can stop reasoning and answer without closing a code block. If
    that answer is the only other message, and it ends the turn, the block ended
    with the reasoning. A tool message is never inferred this way.
    """
    return (
        len(headers) == 1
        and headers[0].group(1) in REPLY_RECIPIENTS
        and headers[0].group().startswith(START_CONTROL)
    )


def recipient_headers(text, protected_spans=(), *, trailing=None, fenced=None):
    """Yield the headers that change channels.

    `fenced` collects the others that follow a finished message, but sit in a
    code fence that the last `self` message left open.
    """
    fenced = [] if fenced is None else fenced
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
        follows = previous is None or _after_terminator(
            text, previous.end(), header.start()
        )
        if fences.in_fence or not follows:
            if (
                follows
                and previous is not None
                and previous.group(1) == "self"
                and header is not trailing
            ):
                fenced.append(header)
            fences.scan(visible, header.start(), header.end())
            continue
        fences.new_body()
        fenced.clear()
        yield header
        previous = header
    if starts_fenced_reply(fenced) and ends_turn(text, fenced[0].end()):
        yield fenced.pop()


def recipient_bodies(text, protected_spans=()):
    headers = list(recipient_headers(text, protected_spans))
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        terminator = END_RE.search(text, header.end(), end)
        if terminator is not None:
            end = terminator.start()
        yield header, header.end(), end
