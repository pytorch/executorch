# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Native selective ATEM descriptor and projection of a committed terminal receipt."""

import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property

from executorch.examples.llm_server.python.errors import APIError

from .framing import (
    ASSISTANT_HEADER,
    body_spans,
    EOM,
    EOT,
    HEADER_RE,
    MESSAGE_CONTROL,
    RECIPIENT,
    RESERVED_RECIPIENTS,
    START_CONTROL,
    starts_fenced_reply,
)
from .tool_parsers.atem import AtemToolCallDetector, parameter_value_spans
from .tool_parsers.schema import ToolOutputBudget, ToolOutputError

from .worker_extension import AtemResult


def control_ids(tokenizer):
    result = {}
    for marker in (EOM, EOT, MESSAGE_CONTROL, START_CONTROL):
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or ids[0] not in tokenizer.all_special_ids or ids[0] in result:
            raise ValueError("Unsupported Glimmer control tokens")
        result[ids[0]] = marker
    return result


def _tool_field(index, name):
    # Escape control characters and bound the diagnostic without losing the index.
    preview = name if len(name) <= 80 else name[:77] + "..."
    return f"tools[{index}].function.name ({preview!r})"


def checked_recipients(names, format_name=None):
    """Validate the effective whitelist, reporting original declaration locations."""
    seen = {}
    for i, name in enumerate(names):
        if not isinstance(name, str):
            raise ValueError(f"tools[{i}].function.name must be a string")
        try:
            wire = format_name(name) if format_name is not None else name
        except APIError as error:
            raise ValueError(f"{_tool_field(i, name)}: {error.message}") from error
        if not re.fullmatch(RECIPIENT, wire):
            raise ValueError(
                f"{_tool_field(i, name)} is not supported by constrained ATEM. "
                "Use nonempty dot-separated segments containing only ASCII letters, "
                "digits, '_' or '-', or remove this tool from the request."
            )
        if wire in RESERVED_RECIPIENTS:
            raise ValueError(f"{_tool_field(i, name)} is a reserved ATEM recipient")
        if wire in seen:
            j, earlier = seen[wire]
            raise ValueError(
                f"{_tool_field(i, name)} and {_tool_field(j, earlier)} "
                "map to the same ATEM recipient; rename one of the tools."
            )
        seen[wire] = (i, name)
    if not seen:
        raise ValueError("Constrained ATEM requires at least one tool recipient")
    return list(seen)


def build_descriptor(tokenizer, names, preamble):
    names = checked_recipients(names)
    if preamble != "" and preamble not in {
        f" to={n}{MESSAGE_CONTROL}" for n in set(names) | RESERVED_RECIPIENTS
    }:
        raise ValueError("Unverified selective ATEM preamble")
    control_ids(tokenizer)
    spec = json.dumps(
        {"type": "atem_selective_v1", "names": sorted(names), "preamble": preamble},
        separators=(",", ":"),
    )
    if len(spec.encode()) > 65536:
        raise ValueError("Selective ATEM descriptor too large")
    return spec


def invalid():
    raise ToolOutputError(
        "Selective ATEM output does not match committed worker provenance"
    )


# Inverse of the stock ByteLevel tokenizer's byte-to-Unicode alphabet. The
# normal path uses HF decoding; inspect original bytes only for a potentially
# lossy U+FFFD, which is otherwise indistinguishable from a literal U+FFFD.
_PRINTABLE_BYTES = (*range(33, 127), *range(161, 173), *range(174, 256))
_BYTE_VALUE = {chr(b): b for b in _PRINTABLE_BYTES}
_BYTE_VALUE.update(
    {
        chr(256 + i): b
        for i, b in enumerate(b for b in range(256) if b not in _PRINTABLE_BYTES)
    }
)


def _lossy_bytes(tokenizer, ids, text, special_ids):
    try:
        pieces = tokenizer.convert_ids_to_tokens(ids)
        raw = bytearray()
        for token, piece in zip(ids, pieces, strict=True):
            if token in special_ids:
                raw.extend(piece.encode("utf-8"))
            else:
                raw.extend(_BYTE_VALUE[c] for c in piece)
        if raw.decode("utf-8", "replace") != text:
            invalid()
        return raw if raw != text.encode("utf-8") else None
    except (AttributeError, KeyError, TypeError, ValueError):
        invalid()


def _ends_in_partial_scalar(raw):
    # Use the final strict decoder: incremental decoding can buffer ED A0,
    # even though no continuation of that prefix can produce a Unicode scalar.
    try:
        raw.decode("utf-8", "strict")
    except UnicodeDecodeError as error:
        return error.end == len(raw) and error.reason == "unexpected end of data"
    return False


def _public_body(text, start, end, candidates, typed, protected):
    # body_spans preserves complete literal headers, fenced examples and
    # parameter data. Only gaps at *dedicated token* offsets can be elided.
    # FenceTracker operates on the body slice; candidates index the raw turn.
    keep = iter(
        body_spans(
            text,
            start,
            end,
            protected,
            layout_controls={pos - start for pos in candidates},
        )
    )
    span = next(keep, None)
    parts, cursor = [], start
    for pos in candidates:
        while span is not None and span[1] <= pos:
            span = next(keep, None)
        stop = pos + len(typed[pos])
        if span is None or stop <= span[0]:
            parts.append(text[cursor:pos])
            cursor = stop
    if not parts:
        return text[start:end], False
    parts.append(text[cursor:end])
    return "".join(parts), True


def _receipt_tokens(tokenizer, preamble, stats):
    receipt = getattr(stats, "model_result", None)
    if (
        not isinstance(receipt, AtemResult)
        or stats.cancelled
        or stats.finish_reason not in ("stop", "length")
        or type(receipt.body_spans) is not list
        or type(receipt.channel_headers) is not list
    ):
        invalid()
    if tokenizer is None or type(preamble) is not str:
        invalid()
    ids = stats.generated_token_ids
    vocab = len(tokenizer)
    if (
        type(ids) is not list
        or len(ids) != stats.completion_tokens
        or any(type(i) is not int or not 0 <= i < vocab for i in ids)
    ):
        invalid()
    native_stops = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(EOT)}
    if any(i in native_stops for i in ids):
        invalid()  # Native TextOutput excludes terminal IDs, not their ordinary spellings.
    return receipt, ids


def _body_boundaries(receipt, ids, names, markers):
    bounds = {0, len(ids)}
    for i, token in enumerate(ids):
        if token in markers:
            bounds.update((i, i + 1))
    bodies = {}
    last = 0
    for span in receipt.body_spans:
        if type(span) is not list or len(span) != 3:
            invalid()
        a, b, name = span
        if (
            type(a) is not int
            or type(b) is not int
            or type(name) is not str
            or not last <= a < b <= len(ids)
            or name not in names
        ):
            invalid()
        if b < len(ids) and markers.get(ids[b]) != EOM:
            invalid()
        bounds.update((a, b))
        bodies[a] = (b, name)
        last = b
    return bounds, bodies


@dataclass
class _DecodedTurn:
    text: str
    offsets: dict
    typed: dict
    damaged: list
    has_replacement: bool

    @cached_property
    def display_controls(self):
        return [
            p
            for p, token in self.typed.items()
            if token in (START_CONTROL, MESSAGE_CONTROL)
        ]

    @cached_property
    def protected(self):
        return parameter_value_spans(self.text)

    def reserved_body(self, name, start, end, context):
        lo = bisect_left(self.display_controls, start)
        hi = bisect_left(self.display_controls, end, lo)
        if name == "self" or lo == hi:
            return self.text[start:end]
        body, changed = _public_body(
            self.text,
            start,
            end,
            self.display_controls[lo:hi],
            self.typed,
            self.protected,
        )
        if changed and context is not None:
            context.skip_replay = True
        return body


def _decode_turn(tokenizer, ids, bounds, markers, preamble, output, length_limited):
    typed = {}
    offsets = {0: len(preamble)}
    chunks = [preamble]
    damaged = []
    special_ids = None
    lo = 0
    for hi in sorted(bounds - {0}):
        chunk = tokenizer.decode(
            ids[lo:hi], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if "\ufffd" in chunk:
            if special_ids is None:
                special_ids = set(tokenizer.all_special_ids)
            raw = _lossy_bytes(tokenizer, ids[lo:hi], chunk, special_ids)
            if raw is not None:
                damaged.append(
                    (
                        offsets[lo] - len(preamble),
                        offsets[lo] + len(chunk) - len(preamble),
                        hi == len(ids)
                        and length_limited
                        and _ends_in_partial_scalar(raw),
                    )
                )
        if hi == lo + 1 and ids[lo] in markers:
            if chunk != markers[ids[lo]]:
                invalid()
            typed[offsets[lo]] = chunk
        chunks.append(chunk)
        offsets[hi] = offsets[lo] + len(chunk)
        lo = hi
    text = "".join(chunks)
    if text != preamble + output:
        invalid()
    return _DecodedTurn(text, offsets, typed, damaged, special_ids is not None)


def _channel_headers(preamble, receipt, ids, markers, all_names, turn):
    text, offsets, typed = turn.text, turn.offsets, turn.typed
    # (start of structural transition in chars, body start in IDs, recipient)
    channels = []
    if preamble:
        if not preamble.startswith(" to=") or not preamble.endswith(MESSAGE_CONTROL):
            invalid()
        name = preamble[4 : -len(MESSAGE_CONTROL)]
        if name not in all_names:
            invalid()
        channels.append((0, 0, name))
    prev = -1
    for entry in receipt.channel_headers:
        if type(entry) is not list or len(entry) != 2:
            invalid()
        i, name = entry
        if (
            type(i) is not int
            or not prev < i < len(ids)
            or markers.get(ids[i]) != MESSAGE_CONTROL
            or type(name) is not str
            or name not in all_names
        ):
            invalid()
        short = f" to={name}{MESSAGE_CONTROL}"
        head = EOM + ASSISTANT_HEADER + short if channels else short
        begin = offsets[i + 1] - len(head)
        if begin < 0 or text[begin : offsets[i + 1]] != head:
            invalid()
        if channels:
            if (
                begin < offsets[channels[-1][1]]
                or typed.get(begin) != EOM
                or typed.get(begin + len(EOM)) != START_CONTROL
            ):
                invalid()
        elif begin != 0:
            invalid()
        channels.append((begin, i + 1, name))
        prev = i
    return channels


def _partial_header(turn, start, name, prefix_size, live_ranges):
    # A dedicated EOM can start a transition; the same bytes in prose are data.
    marker = max(
        (p for p, v in turn.typed.items() if v == EOM and p >= start), default=None
    )
    if marker is None:
        return None
    tail = turn.text[marker + len(EOM) :]
    lead = ASSISTANT_HEADER + " to="
    if tail and not (
        turn.typed.get(marker + len(EOM)) == START_CONTROL
        and (lead.startswith(tail) or tail.startswith(lead))
    ):
        return None
    # Only the live receipt can distinguish a literal EOM in a fence.
    if live_ranges is not None and any(
        lo <= marker - prefix_size < hi and role == name for lo, hi, role in live_ranges
    ):
        return None
    return marker


def _validate_damaged_ranges(damaged, expected_ranges, unfinished_body):
    idx = 0
    for lo, hi, partial_suffix in damaged:
        while idx < len(expected_ranges) and expected_ranges[idx][1] <= lo:
            idx += 1
        if idx < len(expected_ranges) and (
            expected_ranges[idx][0] <= lo < hi <= expected_ranges[idx][1]
        ):
            continue  # Established prose follows the ordinary display policy.
        if partial_suffix and unfinished_body is not None and unfinished_body <= lo:
            continue  # Discarded length-limited body, never returned as a call.
        raise ToolOutputError("Invalid UTF-8 in constrained tool output")


def _project_channels(
    turn, channels, bodies, live_ranges, prefix_size, length_limited, context
):
    expected_ranges = []
    pending = length_limited and not channels
    records = []
    unfinished_body = None
    for j, (_, a, name) in enumerate(channels):
        final = j + 1 == len(channels)
        cutoff = final and length_limited
        start = turn.offsets[a]
        end = len(turn.text) if final else channels[j + 1][0]
        if name in RESERVED_RECIPIENTS:
            if cutoff:
                marker = _partial_header(turn, start, name, prefix_size, live_ranges)
                if marker is not None:
                    pending, end = True, marker
            if (live_ranges is not None or turn.damaged) and end > start:
                expected_ranges.append((start - prefix_size, end - prefix_size, name))
            records.append((name, turn.reserved_body(name, start, end, context), False))
            continue
        span = bodies.pop(a, None)
        if span is None:
            if not cutoff:
                invalid()
            unfinished_body = start - prefix_size
            records.append((name, "", False))
            continue
        b, wire = span
        # _body_boundaries already verified the EOM at every nonterminal body end.
        if wire != name or (turn.offsets[b] != end and not cutoff):
            invalid()
        pending = pending or cutoff
        records.append((name, turn.text[start : turn.offsets[b]], True))
    if live_ranges is not None and expected_ranges != live_ranges:
        invalid()  # Even after an HTTP stop, live and terminal labels must agree.
    if bodies or (not channels and not length_limited):
        invalid()
    # A literal U+FFFD and damaged bytes can have identical display text.
    if context is not None and turn.has_replacement:
        context.skip_replay = True
    _validate_damaged_ranges(turn.damaged, expected_ranges, unfinished_body)
    return records, pending


def _quoted_reply(turn, start, context):
    """Split the reply off a final private message whose quotation never closed.

    The worker keeps headers inside an open quotation private, because it could
    still close. At a natural end it did not, and no authenticated message came
    after it. If the last EOM precedes the only header made of dedicated tokens,
    that header starts the reply.
    """
    headers = []
    after = None
    for pos, marker in turn.typed.items():
        if pos < start or marker != EOM:
            continue
        after = pos + len(EOM)
        header = HEADER_RE.match(turn.text, after)
        if (
            header
            and after in turn.typed
            and header.end() - len(MESSAGE_CONTROL) in turn.typed
        ):
            headers.append(header)
    if not starts_fenced_reply(headers) or headers[0].start() != after:
        return None
    [header] = headers
    name = header.group(1)
    body = turn.reserved_body(name, header.end(), len(turn.text), context)
    return [
        ("self", turn.text[start : header.start() - len(EOM)], False),
        (name, body, False),
    ]


def native_channels(tokenizer, names, preamble, output, stats, *, context=None):
    """Return ordered (recipient, body text, committed tool body?) records.

    Offsets are generated *ID* positions, not locations found by searching the
    decoded transcript. Split decoding only at native control tokens and supplied
    boundaries and require an exact match to the actual text delivered to HTTP.
    """
    receipt, ids = _receipt_tokens(tokenizer, preamble, stats)
    markers = control_ids(tokenizer)
    bounds, bodies = _body_boundaries(receipt, ids, names, markers)
    length_limited = stats.finish_reason == "length"
    turn = _decode_turn(
        tokenizer, ids, bounds, markers, preamble, output, length_limited
    )
    channels = _channel_headers(
        preamble, receipt, ids, markers, names | RESERVED_RECIPIENTS, turn
    )
    records, pending = _project_channels(
        turn,
        channels,
        bodies,
        receipt.stream_ranges,
        len(preamble),
        length_limited,
        context,
    )
    if receipt.unresolved_self_transition and receipt.tool_set_from_self is None:
        if not channels or channels[-1][2] != "self":
            invalid()
        start = turn.offsets[channels[-1][1]]
        if not length_limited and (reply := _quoted_reply(turn, start, context)):
            records[-1:] = reply
    return records, pending


def _self_origin(result, channels, names, context):
    origin = result.tool_set_from_self
    if result.unresolved_self_transition or origin is not None:
        context.skip_replay = True
        if origin is None:
            if channels[-1][0] != "self":
                return None  # native_channels found the reply it was hiding.
            origin = len(channels) - 1
        elif (
            not result.unresolved_self_transition
            or type(origin) is not int
            or not 0 <= origin < len(channels)
            or channels[origin][0] != "self"
            or not any(name in names for name, _, _ in channels)
        ):
            invalid()
    return origin


def _finish_tool_set(calls, pending, origin, stopped_before_origin, context, stats):
    # A length cutoff may leave a new header or even just its EOM without a
    # completed receipt. Never return a partial call set or record it for replay.
    if (pending or context.incomplete) and not context.content_stopped:
        context.incomplete = True
        calls.clear()
    if origin is not None and not stopped_before_origin:
        calls.clear()
        if stats.finish_reason == "stop" or context.content_stopped:
            if stats.model_result.tool_set_from_self is not None:
                raise ToolOutputError(
                    "A tool call may be missing; refusing an incomplete tool set"
                )
            raise ToolOutputError("Unresolved quoted transition in reasoning")


def extract_selective(tokenizer, names, preamble, text, stats, context, stops):
    channels, pending = native_channels(
        tokenizer, names, preamble, text, stats, context=context
    )
    origin = _self_origin(stats.model_result, channels, names, context)
    calls, visible, reasoning = [], [], []
    detector = AtemToolCallDetector()
    budget = ToolOutputBudget()
    stopped_before_origin = False
    for index, (name, raw, complete) in enumerate(channels):
        if name == "self":
            if raw.strip():
                reasoning.append(raw)
        elif name in RESERVED_RECIPIENTS:
            hit = min(
                (at for stop in stops if (at := raw.find(stop)) >= 0), default=None
            )
            if hit is not None:
                raw = raw[:hit]
                context.content_stopped = True
                stopped_before_origin = origin is not None and index < origin
            if raw.strip():
                visible.append(raw.strip())
            if hit is not None:
                break
        elif complete:
            try:
                calls.append(
                    detector.parse_committed_body(name, raw, context.schemas, budget)
                )
            except ToolOutputError:
                raise ToolOutputError("Invalid committed ATEM tool output") from None
        else:
            context.incomplete = True
    _finish_tool_set(calls, pending, origin, stopped_before_origin, context, stats)
    return calls, "\n".join(reasoning) or None, "\n\n".join(visible) or None
