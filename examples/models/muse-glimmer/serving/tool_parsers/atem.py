# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Parse Muse Glimmer ATEM text into OpenAI-compatible tool calls.

Blocks may contain multiple invocations. Parameters are coerced using the
declared tool schema. Malformed or invalid calls fail the entire response.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from executorch.examples.llm_server.python.tool_parsers.types import (
    ParseResult,
    ToolCallItem,
    ToolTurnCutoff,
)

from ..framing import (
    _masked_text,
    EOM,
    FenceTracker,
    pending_recipient_header,
    recipient_headers,
    RESERVED_RECIPIENTS,
    wire_tool_name,
)
from .schema import ToolOutputBudget, ToolOutputError, ToolSchema

FUNCTION_CALLS_OPEN = "<atem:function_calls>"
FUNCTION_CALLS_CLOSE = "</atem:function_calls>"
PARAMETER_OPEN = "<atem:parameter"
PARAMETER_CLOSE = "</atem:parameter>"
INVOKE_CLOSE = "</atem:invoke>"
_INVOKE_OPEN = "<atem:invoke"

# Tag discovery never scans an invocation body with a backtracking regex.
_TAG_RE = re.compile(r"</?atem:(?:function_calls|invoke|parameter)\b")
_OPEN_RE = re.compile(r'<atem:(invoke|parameter)\s+name="([^"]*)"\s*>')
_PARAMETER_END_RE = re.compile(
    rf"{re.escape(PARAMETER_CLOSE)}\s*"
    rf"(?={re.escape(PARAMETER_OPEN)}|{re.escape(INVOKE_CLOSE)}|\Z)"
)
_TERMINATOR_RE = re.compile(r"\s*<\|eo[mt]\|>")
_ORPHAN_BODY_RE = re.compile(
    r"\s*(?:<atem:parameter(?=[\s>])|</atem:(?:parameter|invoke|function_calls)>"
    r"|(?P<partial></atem:[a-z_]*|<atem:p[a-z_]*)\s*(?=\Z|<\|eo[mt]\|>))"
)
_ORPHAN_TAGS = (
    "<atem:parameter",
    "</atem:parameter>",
    "</atem:invoke>",
    "</atem:function_calls>",
)


@dataclass
class _Invocation:
    start: int
    name: str | None
    body: int
    end: int | None = None
    parameters: list = field(default_factory=list)
    malformed: bool = False


class _Syntax:
    def __init__(self, text):
        self.invocations = {}
        self.markers = []
        self.wrapper_ends = {}
        self.nested_wrappers = set()
        self._wrappers = []
        self.parameters = []
        self.text = text
        self._parameter_ends = list(_PARAMETER_END_RE.finditer(text))
        self._close_index = 0
        self._active = None
        self._cursor = 0
        skip = 0
        for tag in _TAG_RE.finditer(text):
            if tag.start() < skip:
                continue
            skip = self._parameter(tag)
            if not skip:
                self._record_tag(tag)

    def _parameter(self, tag):
        active = self._active
        if tag.group() != "<atem:parameter" or active is None:
            return 0
        opening = _OPEN_RE.match(self.text, tag.start())
        closes = self._parameter_ends
        while (
            self._close_index < len(closes)
            and closes[self._close_index].start() < tag.start()
        ):
            self._close_index += 1
        if opening is None:
            return 0
        if self._close_index == len(closes):
            self.parameters.append((opening.end(), len(self.text)))
            return len(self.text)
        close = closes[self._close_index]
        active.malformed |= bool(self.text[self._cursor : tag.start()].strip())
        active.parameters.append((opening.group(2), opening.end(), close.start()))
        self.parameters.append((opening.end(), close.start()))
        self._cursor = close.end()
        return close.end()

    def _record_tag(self, tag):
        start = tag.start()
        if tag.group() == "<atem:invoke":
            self.markers.append(start)
            if self._active is not None:
                self._active.malformed = True
            opening = _OPEN_RE.match(self.text, start)
            self._active = _Invocation(
                start,
                opening.group(2) if opening else None,
                opening.end() if opening else tag.end(),
            )
            self.invocations[start] = self._active
            self._cursor = self._active.body
        elif self.text.startswith(INVOKE_CLOSE, start) and self._active is not None:
            self._active.malformed |= bool(self.text[self._cursor : start].strip())
            self._active.end = start + len(INVOKE_CLOSE)
            self._active = None
        elif self.text.startswith(FUNCTION_CALLS_OPEN, start):
            self.markers.append(start)
            if self._wrappers:
                self.nested_wrappers.add(self._wrappers[0])
            self._wrappers.append(start)
        elif self.text.startswith(FUNCTION_CALLS_CLOSE, start):
            if self._wrappers:
                self.wrapper_ends[self._wrappers.pop()] = start + len(
                    FUNCTION_CALLS_CLOSE
                )
            self._active = None

    def mark_incomplete_tool_body(self):
        text = self.text
        # An EOF marker represents an empty body only if the framing scan
        # confirms an adjacent recipient header outside quoted text.
        if text.rstrip().endswith("<|message|>"):
            self.markers.append(len(text))
            return
        start = text.rfind("<")
        if start < 0:
            return
        width = len(text) - start
        if any(
            width < len(opener) and text.endswith(opener[:width])
            for opener in (FUNCTION_CALLS_OPEN, _INVOKE_OPEN)
        ):
            self.markers.append(start)

    def block_end(self, start):
        if self.text.startswith(_INVOKE_OPEN, start):
            return self.invocations[start].end
        return self.wrapper_ends.get(start)


def _reject_orphan_at(text, pos):
    match = _ORPHAN_BODY_RE.match(text, pos)
    if match is not None:
        partial = match.group("partial")
        if partial is None or any(tag.startswith(partial) for tag in _ORPHAN_TAGS):
            raise ToolOutputError("Missing ATEM invocation opener in tool message")


def _tool_blocks(text, syntax=None, tools=()):
    syntax = syntax if syntax is not None else _Syntax(text)
    visible = _masked_text(text, syntax.parameters)
    fenced = []
    headers = recipient_headers(visible, fenced=fenced)
    if not tools:
        yield from _eligible_blocks(text, syntax, visible, headers)
        return

    headers = list(headers)
    declared = (
        set(tools) | {wire_tool_name(name) for name in tools}
    ) - RESERVED_RECIPIENTS
    starts = []
    for header in headers:
        if header.group(1) in declared:
            _reject_orphan_at(text, header.end())
            starts.append(header.start())

    # A raw tag pair is not a block if a new declared tool message intervenes.
    boundaries = iter(starts)
    boundary = next(boundaries, None)
    for start, end, strip_from in _eligible_blocks(
        text, syntax, visible, iter(headers)
    ):
        while boundary is not None and boundary <= start:
            boundary = next(boundaries, None)
        if boundary is not None and (end is None or boundary < end):
            raise ToolOutputError("ATEM block crosses a tool-message boundary")
        yield start, end, strip_from

    if any(header.group(1) in declared for header in fenced):
        # Real or quoted? Neither drop the call nor run what may be an example.
        raise IncompleteToolOutputError("Tool message inside an open code fence")


def _eligible_blocks(text, syntax, visible, headers):
    following = next(headers, None)
    header = None
    offset = scanned = 0
    excluded_until = 0
    fences = FenceTracker()
    line_text = header_text = False
    for start in syntax.markers:
        if start < max(offset, excluded_until):
            continue
        prefix = visible[scanned:start]
        line_text = (line_text if "\n" not in prefix else False) or bool(
            prefix.rsplit("\n", 1)[-1].strip()
        )
        prefix_start = scanned
        while following is not None and following.end() <= start:
            header = following
            header_text = False
            prefix_start = header.end()
            following = next(headers, None)
            fences = FenceTracker()
        header_text |= bool(visible[prefix_start:start].strip())
        for terminator in re.finditer(r"<\|eo[mt]\|>", visible[prefix_start:start]):
            cut = prefix_start + terminator.start()
            fences.scan(visible, max(scanned, prefix_start), cut)
            if not fences.in_fence:
                header = None
            scanned = prefix_start + terminator.end()
        fences.scan(visible, max(scanned, prefix_start), start)
        scanned = start
        if header is not None and header.start() < offset:
            header = None
        adjacent = header is not None and not header_text
        if (
            fences.in_fence
            or (header is not None and header.group(1) in RESERVED_RECIPIENTS)
            or (not adjacent and line_text)
        ):
            # An ineligible wrapper owns its children, including bare invokes,
            # but only within its own message: an unclosed opener quoted in
            # reasoning must not hide a later message's call.
            if text.startswith(FUNCTION_CALLS_OPEN, start):
                excluded_until = syntax.block_end(start) or len(text)
                if following is not None:
                    excluded_until = min(excluded_until, following.start())
            continue
        if start == len(text) and not adjacent:
            return
        end = syntax.block_end(start)
        yield start, end, header.start() if adjacent else start
        if end is None:
            return
        offset = scanned = end
        fences = FenceTracker()
        line_text = header_text = False
        header = None


def tool_start(text):
    block = next(_tool_blocks(text), None)
    return block[0] if block is not None else None


def parameter_value_spans(text):
    if "<atem:" not in text:
        return []
    return _Syntax(text).parameters


class IncompleteToolOutputError(ToolOutputError):
    pass


class AtemToolCallDetector:
    """Parse one request's Muse Glimmer ATEM tool calls."""

    # The block open is the unambiguous trigger. serving_chat only reads
    # ``bot_token`` for presence checks / leading-text cut points, so the ATEM
    # block opener is the right marker here.
    bot_token = FUNCTION_CALLS_OPEN

    def __init__(self):
        self._next_index = 0
        self.emitted_names: list[tuple[str, str]] = []

    @staticmethod
    def cutoff_boundary(text, syntax=None) -> ToolTurnCutoff:
        syntax = syntax if syntax is not None else _Syntax(text)
        pending = pending_recipient_header(text, syntax.parameters)
        if pending is not None:
            return pending
        # EOM continues the turn. Before the next header has even started,
        # withhold only if this EOM actually terminates an eligible call block.
        eom = text.rfind(EOM)
        if eom >= 0 and text[eom + len(EOM) :].lstrip() in ("", "t", "to"):
            block_end = len(text[:eom].rstrip())
            if any(end == block_end for _, end, _ in _tool_blocks(text, syntax)):
                return ToolTurnCutoff(eom, True)
        return ToolTurnCutoff()

    def detect_and_parse(
        self,
        text: str,
        tools: dict,
        *,
        finish_reason=None,
        truncated=False,
        boundary=None,
    ) -> ParseResult:
        cutoff = finish_reason == "length" or truncated
        syntax = _Syntax(text)
        if boundary is None:
            boundary = (
                self.cutoff_boundary(text, syntax) if cutoff else ToolTurnCutoff()
            )
        if cutoff and boundary.start is None:
            syntax.mark_incomplete_tool_body()
        return self._parse_blocks(text, tools, syntax, cutoff, boundary)

    def _parse_blocks(self, text, tools, syntax, cutoff, boundary):
        normal, calls = [], []
        offset = 0
        incomplete = False
        budget = ToolOutputBudget()
        invocations = iter(syntax.invocations.values())
        invocation = next(invocations, None)
        try:
            for start, end, header in _tool_blocks(text, syntax, tools):
                normal.append(text[offset:header])
                offset = end or len(text)
                # Consume only framing belonging to this call block.
                terminator = _TERMINATOR_RE.match(text, offset)
                if terminator:
                    offset = terminator.end()
                if end is None:
                    raise IncompleteToolOutputError("Incomplete ATEM tool call")
                if start in syntax.nested_wrappers:
                    raise ToolOutputError("Nested ATEM call wrappers are malformed")
                selected = []
                while invocation is not None and invocation.start < end:
                    if invocation.start >= start:
                        selected.append(invocation)
                    invocation = next(invocations, None)
                calls.extend(
                    self._parse_calls(text, start, end, selected, tools, budget=budget)
                )
                _reject_orphan_at(text, end)
        except IncompleteToolOutputError:
            if not cutoff:
                raise
            calls = []
            incomplete = True
        except (ValueError, RecursionError) as error:
            raise ToolOutputError("Malformed ATEM tool call") from error
        if boundary.withhold_calls:
            calls = []
            incomplete = True
        normal.append(text[offset : boundary.start])
        normal_text = "".join(normal)
        return ParseResult(
            normal_text=normal_text.strip() if calls or incomplete else normal_text,
            calls=calls,
            incomplete=incomplete,
        )

    def parse_committed_body(self, wire_name, raw, schemas, budget):
        """Parse precisely one native-authorized body; never search outside it."""
        text = raw.strip(" \t\r\n")
        syntax = _Syntax(text)
        invocations = list(syntax.invocations.values())
        if (
            not text.startswith(FUNCTION_CALLS_OPEN)
            or syntax.block_end(0) != len(text)
            or syntax.nested_wrappers
            or len(invocations) != 1
            or invocations[0].name != wire_name
        ):
            raise ToolOutputError("Invalid ATEM body for committed recipient")
        try:
            return self._parse_calls(
                text, 0, len(text), invocations, schemas, budget=budget
            )[0]
        except (ValueError, RecursionError) as error:
            raise ToolOutputError("Malformed ATEM body") from error

    def _parse_calls(self, text, start, end, invocations, tools, *, budget):
        if not invocations:
            raise ToolOutputError("Closed ATEM block has no complete invocation")
        calls = []
        cursor = start
        for invocation in invocations:
            gap = text[cursor : invocation.start].replace(FUNCTION_CALLS_OPEN, "")
            if "atem:" in gap or invocation.end is None or invocation.malformed:
                raise ToolOutputError("Malformed invocation in closed ATEM block")
            cursor = invocation.end
            name = invocation.name
            if name not in tools:
                # Retain the name.name -> name fallback even under --preserve-tool-names
                # so Muse Glimmer 1.0's qualified-name prior still resolves when unambiguous.
                matches = [key for key in tools if wire_tool_name(key) == name]
                if len(matches) == 1:
                    name = matches[0]
            if name not in tools:
                raise ToolOutputError(f"Model called undefined tool {name!r}")
            schema = tools[name]
            if not isinstance(schema, ToolSchema):
                raise TypeError("ATEM requires precompiled ToolSchema instances")
            args = {}
            for key, begin, stop in invocation.parameters:
                if key in args:
                    raise ValueError("Duplicate parameter")
                args[key] = text[begin:stop]
            args = schema.coerce_arguments(name, args, budget=budget)
            self.emitted_names.append((invocation.name, name))
            calls.append(self._make_item(name, args, tools))
        if "atem:" in text[cursor:end].replace("</atem:function_calls>", ""):
            raise ToolOutputError("Malformed invocation in closed ATEM block")
        return calls

    def _make_item(
        self, name: Optional[str], arguments: dict, tools: dict[str, ToolSchema]
    ) -> ToolCallItem:
        if not name or name not in tools:
            raise ToolOutputError(f"Model called undefined tool {name!r}")
        item = ToolCallItem(
            tool_index=self._next_index,
            name=name,
            # Reject non-finite values that escaped coercion.
            arguments=json.dumps(arguments, ensure_ascii=False, allow_nan=False),
        )
        self._next_index += 1
        return item
