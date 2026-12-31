# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""/v1/chat/completions OpenAI adapter: validates requests, renders the chat
template, parses tool calls, and formats OpenAI responses. It owns no model or
session state -- generation goes through SessionRuntime, and the token-ID warm-
resume transcript lives in OpenAITranscriptState."""

import argparse
import asyncio
import json
import logging
import math
import re
from bisect import bisect_left
from collections.abc import Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable, Iterable, NamedTuple, Optional, Protocol

from .chat_template import ChatTemplate, validate_request_template_kwargs
from .errors import (
    APIError,
    ContextLengthExceeded,
    DeviceMemoryExhausted,
    GenerationError,
    InvalidSessionId,
    ModelNotFound,
    SessionCapacity,
)
from .hud.metrics import record_error, Turn
from .multiplexed_worker_client import RequestFrameTooLarge
from .openai_transcript import OpenAITranscriptState
from .protocol import (
    _new_id,
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChunkChoice,
    CompletionTokensDetails,
    DeltaMessage,
    FunctionCall,
    PromptTokensDetails,
    ResponseMessage,
    ToolCall,
    Usage,
)
from .session_runtime import (
    _SessionLocks,
    GenerationOptions,
    GenStats,
    PromptInput,
    SessionRuntime,
)
from .tool_parsers import HermesDetector, ToolCallItem
from .tool_parsers.types import ToolTurnCutoff
from .worker_client import WorkerError

logger = logging.getLogger(__name__)

_INVALID_TOOL_OUTPUT = "invalid_tool_output"
_SESSION_ID_MAX_LEN = 128


def _earliest_stop_match(
    text: str, stops: list[str], start: int = 0, end: Optional[int] = None
) -> tuple[Optional[int], Optional[str]]:
    """Return the earliest match, breaking position ties by stop-list order."""
    best = None
    matched = None
    for stop in stops:
        position = text.find(stop, start, end)
        if position != -1 and (best is None or position < best):
            best = position
            matched = stop
    return best, matched


def _earliest_stop(text: str, stops: list[str]) -> Optional[int]:
    """Index of the earliest special-token occurrence in `text`, or None."""
    return _earliest_stop_match(text, stops)[0]


def _first_new_stop(text: str, stops: list[str], old_end: int, start: int = 0):
    """Earliest complete match ending after old_end (including overlaps)."""
    first = None
    for stop in stops:
        at = text.find(stop, max(start, old_end - len(stop) + 1))
        if at >= 0 and (first is None or at < first):
            first = at
    return first


def _occurrences(text: str, stop: str, start: int, end: int) -> Iterable[int]:
    position = text.find(stop, start, end)
    while position != -1:
        yield position
        position = text.find(stop, position + 1, end)


# A private-use character appended to raw output: it lands in the visible
# content exactly when the position it marks does.
_VISIBLE_PROBE = "\ue000"


def _safe_emit_end(text: str, stops: list[str]) -> int:
    split = len(text)
    for stop in stops:
        if not stop:
            continue
        start = max(0, len(text) - len(stop) + 1)
        while start < split:
            start = text.find(stop[0], start, split)
            if start < 0:
                break
            if stop.startswith(text[start:]):
                split = start
                break
            start += 1
    return split


class _ChatStream:
    """Own the transaction even when an HTTP stream is closed before first read."""

    def __init__(self, stream, lease, generation):
        self._stream = stream
        self._lease = lease
        self._generation = generation
        self._reader = None
        self._read_done = None
        self._close_task = None
        self._closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration
        if self._reader is not None:
            raise RuntimeError("chat stream already has an active reader")
        self._reader = asyncio.current_task()
        self._read_done = asyncio.get_running_loop().create_future()
        try:
            try:
                return await self._stream.__anext__()
            finally:
                self._reader = None
                self._read_done.set_result(None)
        except BaseException:
            await self.aclose()
            raise

    async def _close(self):
        if self._reader is not None:
            self._reader.cancel()
            await SessionRuntime._finish_cleanup(self._read_done)
        try:
            await self._stream.aclose()
        finally:
            try:
                await self._generation.aclose()
            finally:
                await self._lease.__aexit__(None, None, None)

    async def aclose(self):
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await SessionRuntime._finish_cleanup(self._close_task)


class ContentStopDecision(NamedTuple):
    cancel: bool = False
    # Absolute raw offset of a match that may still become visible.
    hold_from: Optional[int] = None


ContentStopWatch = Callable[[str, int], ContentStopDecision]
VisibleSpanUpdate = Callable[[str], tuple[Sequence[tuple[int, int]], int]]


def _stop_in_spans(text, stops, spans, start, end):
    # The first position may lie inside the preceding span. Never join across
    # a removed delimiter or revisit spans from the start of the generation.
    index = max(0, bisect_left(spans, (start,)) - 1)
    while index < len(spans):
        a, b = spans[index]
        if a >= end:
            break
        at, stop = _earliest_stop_match(text, stops, max(start, a), min(end, b))
        if at is not None:
            return at, stop
        index += 1
    return None, None


def _watch_visible_ranges(
    stops: list[str], update: VisibleSpanUpdate
) -> ContentStopWatch:
    hold = None
    previous_end = 0

    def watch(text: str, new_from: int) -> ContentStopDecision:
        nonlocal hold, previous_end
        first = _first_new_stop(text, stops, new_from)
        if hold is not None:
            first = hold if first is None else min(first, hold)
        if first is not None:
            spans, stable_end = update(text)
            if previous_end < stable_end and first < stable_end:
                if _stop_in_spans(text, stops, spans, first, stable_end)[0] is not None:
                    return ContentStopDecision(cancel=True)
                # A candidate crossing the frontier might still become visible.
                first = _first_new_stop(text, stops, stable_end, first)
            previous_end = stable_end
        hold = first
        return ContentStopDecision(hold_from=hold)

    return watch


class StreamingResponseParser(Protocol):
    """Request-local, append-only content/reasoning parser; no SSE or tool state.

    On turns without tools, the parser handles content cleanup instead of
    content_filter and _strip_specials. finish() flushes pending deltas at
    logical EOF, not on error, cancellation, or early close. Tool-enabled turns
    use feed() only: buffered extraction validates calls and supplies both suffixes.
    """

    def feed(self, text: str) -> Iterable[DeltaMessage]: ...

    def finish(self) -> Iterable[DeltaMessage]: ...


class ToolStreamingParser(StreamingResponseParser):
    """A parser whose content deltas are safe before buffered tool validation.

    Only opt in when both fields stop before a possible tool call. Emitted
    deltas must be prefixes of the final extracted fields. Content must match
    exactly. A spacing-only difference in reasoning disables token replay;
    a change to the words, or to visible content, fails the stream.
    """


def _session_capacity_exhausted(error):
    return (
        isinstance(error, WorkerError)
        and error.code == "session_capacity_exhausted"
        or isinstance(error, SessionCapacity)
        and error.session_slots_exhausted
    )


@dataclass
class _AdmissionState:
    pending: bool = False
    admitted: bool = False
    retried: bool = False


class _AdmissionRetryStream:
    """Retry one session-slot rejection before any raw model output."""

    def __init__(self, serving, session_id, generation, factory, admission):
        self._serving = serving
        self._session_id = session_id
        self._generation = generation
        self._factory = factory
        self._admission = admission
        self._started = False
        self._closed = False
        self._cancel_requested = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        while not self._closed:
            try:
                token = await anext(self._generation)
                self._started = True
                if self._session_id is not None:
                    self._admission.admitted = True
                return token
            except StopAsyncIteration:
                if self._session_id is not None:
                    self._admission.admitted = True
                raise
            except (WorkerError, APIError) as error:
                if not await self._serving._retry_admission(
                    error,
                    self._admission,
                    generation=self._generation,
                    started=self._started,
                ):
                    raise
                if self._closed or self._cancel_requested:
                    raise StopAsyncIteration
                if self._session_id is not None:
                    self._admission.pending = True
                self._generation = self._factory()
        raise StopAsyncIteration

    def cancel(self):
        self._cancel_requested = True
        return self._generation.cancel()

    async def aclose(self):
        self._closed = True
        await self._generation.aclose()


@dataclass
class ToolContext:
    schemas: dict = field(default_factory=dict)
    incomplete: bool = False
    skip_replay: bool = False
    content_stopped: bool = False


@dataclass
class _ToolResponse:
    tool_calls: Optional[list[ToolCall]] = None
    reasoning: Optional[str] = None
    content: Optional[str] = None
    remaining_reasoning: Optional[str] = None
    remaining_content: Optional[str] = None


def _reasoning_prefix_end(text: str, emitted: str) -> Optional[int]:
    """Locate the end of a streamed prefix, allowing spacing but not word changes."""
    words = re.finditer(r"\S+", text)
    end = 0
    for sent in re.finditer(r"\S+", emitted):
        word = next(words, None)
        if word is None or not word[0].startswith(sent[0]):
            return None
        end = word.start() + len(sent[0])
        # The emitted prefix can end mid-word; every earlier word must match.
        if end != word.end() and sent.end() != len(emitted):
            return None
    if emitted[-1:].isspace():
        while end < len(text) and text[end].isspace():
            end += 1
    return end


def _reconcile_stream_text(field, buffered, parts, context):
    """Return the text the client sees and the suffix still to send."""
    emitted = "".join(parts)
    text = buffered or ""
    if text.startswith(emitted):
        return buffered, text[len(emitted) :] or None
    if field == "reasoning":
        end = _reasoning_prefix_end(text, emitted)
        if end is not None:
            logger.warning(
                "Streamed reasoning differs only in whitespace; skipping token replay"
            )
            context.skip_replay = True
            suffix = text[end:]
            return emitted + suffix, suffix or None
    raise APIError(
        500,
        f"Streamed {field} differs from buffered extraction.",
        "server_error",
        "stream_parse_error",
    )


def _tool_content_prefix(
    text: str, specials: list[str], initials: set[str]
) -> tuple[str, Optional[str]]:
    """Return safe text and a possible split special. None defers to extraction."""
    if initials.isdisjoint(text):
        return text, ""
    cut = _earliest_stop(text, specials)
    if cut is not None:
        # A longer special may have started before the first complete match.
        prefix = text[:cut]
        return prefix[: _safe_emit_end(prefix, specials)].rstrip(), None
    end = _safe_emit_end(text, specials)
    if end < len(text):
        # A confirmed special can leave this whitespace at the end of the answer.
        end = len(text[:end].rstrip())
    return text[:end], text[end:]


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value!r}: expected a positive integer")
    return number


def add_default_max_tokens_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--default-max-tokens",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Output token cap for requests that set neither max_tokens nor "
        "max_completion_tokens, clamped to the context left after the prompt; "
        "such a reply ends with finish_reason length. Unset (default): those "
        "requests keep the worker's own limit.",
    )


class ServingChat:
    def __init__(
        self,
        runtime: SessionRuntime,
        template: ChatTemplate,
        model_id: str,
        max_context: Optional[int] = None,
        tool_detector_cls: Optional[type[HermesDetector]] = None,
        prompt_token_offset: int = 0,
        content_filter: Optional[Callable[[str], str]] = None,
        content_filter_specials: Optional[set[str]] = None,
        reasoning_extractor: Optional[
            Callable[[str], tuple[Optional[str], str]]
        ] = None,
        streaming_parser_factory: Optional[
            Callable[[], StreamingResponseParser]
        ] = None,
        evict_idle_sessions: bool = False,
        streaming_preflight_timeout: Optional[float] = None,
        api_dialect: str = "openai",
        tool_reasoning_parser_factory: Optional[
            Callable[[], StreamingResponseParser]
        ] = None,
        reasoning_token_counter: Optional[Callable[[list[int]], Optional[int]]] = None,
        default_max_tokens: Optional[int] = None,
    ):
        if default_max_tokens is not None and default_max_tokens < 1:
            raise ValueError("default_max_tokens must be positive")
        self._runtime = runtime
        self._template = template
        self._model_id = model_id
        self._max_context = max_context
        self._default_max_tokens = default_max_tokens
        self._prompt_token_offset = prompt_token_offset
        self._content_filter = content_filter
        self._reasoning_extractor = reasoning_extractor
        self._reasoning_token_counter = reasoning_token_counter
        self._streaming_parser_factory = streaming_parser_factory
        self._tool_reasoning_parser_factory = tool_reasoning_parser_factory
        self._evict_idle_sessions = evict_idle_sessions
        self._idle_sessions: dict[str, None] = {}
        self._cleanup_sessions: dict[str, None] = {}
        self._eviction_lock = asyncio.Lock()
        self._streaming_preflight_timeout = streaming_preflight_timeout
        if api_dialect not in ("openai", "openrouter"):
            raise ValueError("api_dialect must be openai or openrouter")
        self.api_dialect = api_dialect
        # Detector CLASS; a fresh instance is created per request so streaming
        # state is never shared across concurrent requests.
        self._tool_detector_cls = tool_detector_cls
        # Two distinct sets (see chat_template); create() combines them per path:
        #  * _stops: NARROW turn terminators (e.g. <|im_end|>). The ONLY stop set
        #    for tool turns -- excludes structural/tool delimiters so a <tool_call>
        #    is never halted or cut before _extract_tools sees it. Also used by
        #    _truncate_raw (pre-parse truncation on the tool path).
        #  * _content_specials: BROAD all-special-tokens set. For PLAIN chat it is
        #    added to the worker/clean stop set (create() -> gen_stops) so a leaked
        #    special halts the worker (-> dirty, ids omitted, non-resumable) and
        #    never reaches the client, AND it backs _strip_specials for final
        #    cleanup of already-parsed visible content.
        self._stops = template.turn_stop_sequences()
        self._native_stops = getattr(runtime, "default_stop_strings", None)
        # A worker with this same limit refuses a prompt or an explicit max_tokens
        # that does not fit and reports the counts, so counting here would only
        # tokenize twice.
        self._worker_checks_context = (
            bool(max_context)
            and getattr(runtime, "checked_context_length", 0) == max_context
        )
        handled = content_filter_specials or set()
        self._content_specials = [
            t for t in template.special_tokens() if t not in handled
        ]
        # OpenAI/chat-template token-ID warm-resume state. Adapter-side,
        # not runtime; kept in lockstep with the worker's session state by
        # clearing both on reset/close.
        self._transcript = OpenAITranscriptState(template)
        self._multiplexed = getattr(runtime, "supports_multiplexing", False) is True
        self._transactions = _SessionLocks(
            runtime.max_concurrent_requests if self._multiplexed else None
        )

    @property
    def max_context(self) -> Optional[int]:
        return self._max_context

    @property
    def healthy(self) -> bool:
        """Whether the underlying model worker can accept new requests."""
        return self._runtime.healthy

    def error_body(self, error: APIError) -> dict:
        return error.body(openrouter=self.api_dialect == "openrouter")

    @staticmethod
    def _tool_schemas(req: ChatCompletionRequest) -> dict[str, dict]:
        """Map each defined tool name to its JSON-schema ``parameters`` object.

        The detector uses the key set to validate names and the schema to coerce
        values to their declared types (the Qwen XML format is stringly-typed)."""
        schemas = {}
        for t in req.tools or []:
            fn = t.get("function", {}) if isinstance(t, dict) else {}
            name = fn.get("name")
            if name:
                schemas[name] = fn.get("parameters") or {}
        return schemas

    def _strip_specials(self, text: str) -> str:
        # Broad set: scrub ANY special token that leaked into already-parsed
        # visible content (not the narrow generation-stop set).
        cut = _earliest_stop(text, self._content_specials)
        return text[:cut] if cut is not None else text

    def _visible_content(self, text: str) -> str:
        if self._content_filter is not None:
            text = self._content_filter(text)
        return self._strip_specials(text)

    def _split_reasoning(self, text: str) -> tuple[Optional[str], str]:
        if self._reasoning_extractor is None:
            return None, text
        return self._reasoning_extractor(text)

    def _visible_spans(self, text: str) -> Optional[list[tuple[int, int]]]:
        """Ordered, disjoint `[start, end)` source spans of visible content,
        or None when the reasoning extractor cannot identify them."""
        return None

    @staticmethod
    def _return_reasoning(req: ChatCompletionRequest) -> bool:
        # Response visibility only; the model still computes reasoning on opt-out.
        kwargs = req.chat_template_kwargs or {}
        return kwargs.get("return_reasoning", True)

    @staticmethod
    def _to_openai_tool_call(item: ToolCallItem) -> ToolCall:
        return ToolCall(
            index=item.tool_index,
            id=_new_id("call"),
            type="function",
            function=FunctionCall(name=item.name, arguments=item.arguments),
        )

    def _tools_active(self, req: ChatCompletionRequest) -> bool:
        # tool_choice="none" disables tools even when the client sends them.
        return bool(self._tool_detector_cls and req.tools and req.tool_choice != "none")

    @staticmethod
    def _request_stops(req: ChatCompletionRequest) -> list[str]:
        s = req.stop
        if not s:
            return []
        return [s] if isinstance(s, str) else [x for x in s if x]

    def _visible_stops(self, req: ChatCompletionRequest) -> list[str]:
        return (
            self._stops
            + ((self._native_stops or []) if req.ignore_eos else [])
            + ([] if self._tools_active(req) else self._content_specials)
        )

    def _generation_stops(self, req: ChatCompletionRequest) -> list[str]:
        stops = [] if self._content_stops_only(req) else self._request_stops(req)
        if req.ignore_eos:
            return stops
        return stops + self._visible_stops(req)

    def _content_stops_only(self, req: ChatCompletionRequest) -> bool:
        # A request stop ends the visible answer: with reasoning split out, a
        # match inside the reasoning neither halts the worker nor cuts the turn.
        # Cancel at a confirmed visible match. If later framing reveals an
        # earlier match, the worker may run to its limit before the final cut.
        # `ignore_eos` keeps raw matching.
        return (
            self._reasoning_extractor is not None
            and not req.ignore_eos
            and bool(self._request_stops(req))
        )

    def _tool_cutoff_boundary(self, text: str) -> ToolTurnCutoff:
        """Classify the worker's original framed output, before any local stop cut."""
        return ToolTurnCutoff()

    def _content_stop_match(
        self,
        text: str,
        req: ChatCompletionRequest,
        preamble: Optional[str],
        start: int = 0,
        end: Optional[int] = None,
    ) -> tuple[Optional[int], Optional[str]]:
        """Earliest raw request stop in [start, end) within visible content.

        Parse the framing the response will render, not a slice beginning at start.
        """
        stops = self._request_stops(req)
        end = len(text) if end is None else end
        if _earliest_stop_match(text, stops, start, end)[0] is None:
            return None, None
        prefix = self._preamble_for_parser(preamble)
        framed = prefix + text
        spans = self._visible_spans(framed)
        if spans is not None:
            at, stop = _stop_in_spans(
                framed, stops, spans, len(prefix) + start, len(prefix) + end
            )
            return (at - len(prefix), stop) if at is not None else (None, None)

        matches = sorted(
            (position, order, stop)
            for order, stop in enumerate(stops)
            for position in _occurrences(text, stop, start, end)
        )
        for position, _, stop in matches:
            _, content = self._split_reasoning(
                prefix + text[:position] + _VISIBLE_PROBE
            )
            if _VISIBLE_PROBE in (content or ""):
                return position, stop
        return None, None

    def _incremental_visible_spans(self, preamble: str) -> Optional[VisibleSpanUpdate]:
        """Optional request-local parser for the same visibility as `_visible_spans`.

        Given cumulative generated text (excluding preamble), return its ordered,
        disjoint raw character spans and the exclusive offset through which they
        are final. The caller may skip updates until there is a stop to classify.
        """
        return None

    def _content_stop_watch(
        self, req: ChatCompletionRequest, preamble: Optional[str]
    ) -> Optional[ContentStopWatch]:
        if not self._content_stops_only(req):
            return None
        stops = self._request_stops(req)
        update = self._incremental_visible_spans(self._preamble_for_parser(preamble))
        if update is not None:
            return _watch_visible_ranges(stops, update)
        hold = None
        recheck_at = 0

        def watch(text: str, new_from: int) -> ContentStopDecision:
            nonlocal hold, recheck_at
            start = _first_new_stop(text, stops, new_from)
            # A generic extractor cannot certify that a hidden match is final.
            # Hold live deltas there. Revisit old matches on geometric growth,
            # but never charge fresh matches against the retrospective budget.
            if hold is not None and len(text) >= recheck_at:
                start = hold if start is None else min(hold, start)
                recheck_at = 2 * len(text)
            if start is not None:
                if self._content_stop_match(text, req, preamble, start)[0] is not None:
                    return ContentStopDecision(cancel=True)
                if hold is None:
                    recheck_at = 2 * len(text)
                hold = start if hold is None else min(hold, start)
            return ContentStopDecision(hold_from=hold)

        return watch

    @staticmethod
    def _apply_stop(text: str, stops: list[str]) -> str:
        """Truncate at the earliest stop string (the stop itself is excluded)."""
        cut = _earliest_stop(text, stops)
        return text[:cut] if cut is not None else text

    def _trim_stop_fragment(
        self, text: str, req: ChatCompletionRequest, matched_stop: Optional[str]
    ) -> str:
        if matched_stop == "":
            return text
        # Legacy workers omit the match; retain their request-stop fallback.
        stops = self._request_stops(req) if matched_stop is None else [matched_stop]
        # A native stop inside a special token removes the remaining token text.
        # Strip the special-token prefix it leaves behind.
        cut = len(text)
        for marker in self._visible_stops(req):
            for stop in stops:
                at = marker.find(stop)
                if at > 0 and text.endswith(marker[:at]):
                    cut = min(cut, len(text) - at)
        return text[:cut]

    def _truncate_raw(
        self,
        text: str,
        req: ChatCompletionRequest,
        stopped: bool = False,
        matched_stop: Optional[str] = None,
        preamble: Optional[str] = None,
        content_match: Optional[tuple[Optional[int], Optional[str]]] = None,
    ) -> str:
        """Cut raw model output at the earliest special token or request stop
        sequence BEFORE tool parsing, so a tool call (or any text) past the stop
        boundary is neither parsed nor emitted. `content_match` is the
        `_content_stop_match` of `text`, when the caller has it."""
        visible_cut = _earliest_stop(text, self._visible_stops(req))
        if self._content_stops_only(req):
            request_cut, request_stop = (
                content_match
                if content_match is not None
                else self._content_stop_match(text, req, preamble)
            )
        else:
            request_cut, request_stop = _earliest_stop_match(
                text, self._request_stops(req)
            )
        if request_cut is not None:
            matched_stop = request_stop
        cuts = [cut for cut in (visible_cut, request_cut) if cut is not None]
        text = text[: min(cuts)] if cuts else text
        return (
            self._trim_stop_fragment(text, req, matched_stop)
            if req.ignore_eos
            and stopped
            and (visible_cut is None or request_cut == min(cuts))
            else text
        )

    def _cancel_generation(self, generation: AsyncIterator[str]) -> None:
        cancel = getattr(generation, "cancel", None)
        if callable(cancel):
            cancel()
        elif not self._multiplexed:
            self._runtime.stop()
        else:
            raise WorkerError(
                "multiplexed runtime requires request-scoped cancellation"
            )

    async def _collect_until_stop(
        self,
        stream: AsyncIterator[str],
        stops: list[str],
        content_stop: Optional[ContentStopWatch] = None,
    ):
        """Accumulate a buffered (non-streamed) generation into one string,
        halting the runtime early once a stop string (special token or request
        stop) appears, then draining so stats finalize. Returns (text, stopped):
        `stopped` lets the caller force finish_reason="stop" even when tokens
        queued before the runtime observed stop() pushed the count to max_tokens.
        `content_stop` also halts at a request stop in the visible content."""
        text = ""
        stopped = False
        overlap = max((len(stop) - 1 for stop in stops if stop), default=0)
        async for tok in stream:
            new_from = len(text)
            start = max(0, new_from - overlap)
            text += tok
            if (stops and _earliest_stop(text[start:], stops) is not None) or (
                content_stop is not None and content_stop(text, new_from).cancel
            ):
                stopped = True
                self._cancel_generation(stream)
                async for _ in stream:  # drain so stats_cb fires
                    pass
                break
        return text, stopped

    def _parse_tool_turn(
        self, req, finish_reason, raw_text, context, request_stopped, boundary
    ):
        """Return (reasoning, ParseResult); raw_text already includes the parser preamble."""
        reasoning, text = self._split_reasoning(raw_text)
        return reasoning, self._tool_detector_cls().detect_and_parse(
            text, self._tool_schemas(req)
        )

    def _preamble_for_parser(self, preamble: Optional[str]) -> str:
        """Return any prompt-prefilled channel framing that response parsers
        should consume before newly generated text."""
        return ""

    def _extract_response(
        self,
        req: ChatCompletionRequest,
        text: str,
        *,
        finish_reason=None,
        context=None,
        stopped=False,
        matched_stop=None,
        preamble: Optional[str] = None,
    ):
        """Return tool calls, optional reasoning, and user-visible content."""
        # Generic detectors see visible text; recipient-aware adapters also need
        # raw framing to distinguish tool messages from quoted examples.
        context = context if context is not None else ToolContext()
        request_stops = self._request_stops(req)
        worker_request_stop = any(
            matched_stop and matched_stop.startswith(stop) for stop in request_stops
        ) or (matched_stop is None and finish_reason == "stop" and bool(request_stops))
        tools_active = self._tools_active(req)
        prefix = self._preamble_for_parser(preamble)
        boundary = (
            self._tool_cutoff_boundary(prefix + text)
            if tools_active and (finish_reason == "length" or worker_request_stop)
            else ToolTurnCutoff()
        )
        content_match = (
            self._content_stop_match(
                text,
                req,
                preamble,
                end=(
                    max(0, boundary.start - len(prefix))
                    if boundary.start is not None
                    else None
                ),
            )
            if self._content_stops_only(req)
            else None
        )
        if content_match is not None and content_match[0] is not None:
            # The final parse can confirm a stop the live watch never saw. The
            # worker may have finished normally, with replay IDs past the cut.
            context.content_stopped = True
            finish_reason = "stop"
        request_cut = (
            content_match[0]
            if content_match is not None
            else _earliest_stop(text, request_stops)
        )
        visible_cut = _earliest_stop(text, self._visible_stops(req))
        request_stopped = worker_request_stop or (
            request_cut is not None
            and (visible_cut is None or request_cut <= visible_cut)
        )
        raw_text = self._truncate_raw(
            text, req, stopped, matched_stop, preamble, content_match
        )
        raw_text = prefix + raw_text
        if boundary.start is not None and len(raw_text) <= boundary.start:
            # A real, earlier stop won. Its cut must not introduce a new header.
            boundary = ToolTurnCutoff()
        tool_calls = None
        if tools_active:
            try:
                reasoning, parsed = self._parse_tool_turn(
                    req, finish_reason, raw_text, context, request_stopped, boundary
                )
            except APIError as error:
                if error.code == _INVALID_TOOL_OUTPUT:
                    self._log_tool_rejection(req, error, raw_text)
                raise
            context.incomplete = parsed.incomplete
            if parsed.calls:
                tool_calls = [self._to_openai_tool_call(c) for c in parsed.calls]
            text = parsed.normal_text
        else:
            reasoning, text = self._split_reasoning(raw_text)
        if not self._return_reasoning(req):
            reasoning = None
        return (
            tool_calls,
            reasoning,
            self._visible_content(text) or None,
        )

    def _usage(self, stats: GenStats, *, ignore_eos=False) -> Usage:
        reasoning_tokens = None
        if (
            not ignore_eos
            and self._reasoning_token_counter
            and stats.generated_token_ids is not None
        ):
            reasoning_tokens = self._reasoning_token_counter(stats.generated_token_ids)
        return Usage(
            prompt_tokens=stats.prompt_tokens,
            completion_tokens=stats.completion_tokens,
            total_tokens=stats.prompt_tokens + stats.completion_tokens,
            prompt_tokens_details=PromptTokensDetails(
                cached_tokens=stats.reused_prompt_tokens
            ),
            completion_tokens_details=(
                CompletionTokensDetails(reasoning_tokens=reasoning_tokens)
                if reasoning_tokens is not None
                else None
            ),
        )

    @staticmethod
    def _log_tool_rejection(
        req: ChatCompletionRequest, error: APIError, raw_text: str
    ) -> None:
        # The parser builds its message from model output, so default logs get
        # only the code and sizes; the message and text stay at DEBUG, escaped.
        logger.warning(
            "Rejected tool output (code=%s tools_declared=%d output_chars=%d "
            "message_chars=%d)",
            error.code,
            len(req.tools),
            len(raw_text),
            len(error.message),
        )
        logger.debug(
            "Rejected tool output: message=%r text=%r", error.message, raw_text
        )

    def _log_turn_error(self, session_id: Optional[str], error: Exception) -> None:
        api_error = self._generation_error(error)
        logger.info(
            "llm_turn_error session_id=%s error=%s",
            session_id or "<scratch>",
            api_error.code or api_error.err_type,
        )

    @staticmethod
    def _log_generation_stats(
        session_id: Optional[str], stats: GenStats, finish: str
    ) -> None:
        message = (
            "llm_turn_stats session_id=%s reason=%s prompt_tokens=%d "
            "reused_prompt_tokens=%d prefilled_prompt_tokens=%d "
            "completion_tokens=%d prefill_ms=%.1f prefill_tok_s=%.1f "
            "decode_ms=%.1f decode_tok_s=%.1f total_ms=%.1f finish=%s"
        )
        args = (
            session_id or "<scratch>",
            stats.session_reset_reason,
            stats.prompt_tokens,
            stats.reused_prompt_tokens,
            stats.prefilled_prompt_tokens,
            stats.completion_tokens,
            stats.prefill_ms,
            stats.prefill_tok_s,
            stats.decode_ms,
            stats.decode_tok_s,
            stats.total_ms,
            finish,
        )
        if stats.vision_encoder_ms is not None:
            message += " vision_encoder_ms=%.1f"
            args += (stats.vision_encoder_ms,)
        logger.info(message, *args)

    async def _clean(
        self, stream: AsyncIterator[str], stops: list[str], on_stop=None
    ) -> AsyncIterator[str]:
        # Yield text up to the earliest stop string (special token or request
        # `stop`), buffering across tokens so a stop spanning chunks is caught.
        # On a hit: optionally stop the runner early, then drain the source so it
        # finalizes (usage stats recorded, worker thread joined).
        buf = ""
        async for token in stream:
            buf += token
            cut = _earliest_stop(buf, stops)
            if cut is not None:
                if cut > 0:
                    yield buf[:cut]
                if on_stop is not None:
                    on_stop()
                async for _ in stream:  # drain so stats_cb fires
                    pass
                return
            split = _safe_emit_end(buf, stops)
            if split:
                yield buf[:split]
            buf = buf[split:]
        if buf:
            yield buf

    def _uses_default_max_tokens(self, req: ChatCompletionRequest) -> bool:
        return (
            req.max_tokens is None
            and req.max_completion_tokens is None
            and self._default_max_tokens is not None
        )

    def _max_tokens(
        self, req: ChatCompletionRequest, prompt_tokens: Optional[int] = None
    ) -> int:
        """The request's output cap: its own, else the server default clamped
        to the context left after the prompt (the whole context when it was not
        counted), else -1 (the worker's limit)."""
        if not self._uses_default_max_tokens(req):
            return req.resolved_max_tokens()
        if self._max_context:
            available = self._max_context - (prompt_tokens or 0)
            return max(1, min(self._default_max_tokens, available))
        return self._default_max_tokens

    def _options(
        self,
        req: ChatCompletionRequest,
        stops: list[str],
        prompt_tokens: Optional[int] = None,
    ) -> GenerationOptions:
        return GenerationOptions(
            max_new_tokens=self._max_tokens(req, prompt_tokens),
            temperature=req.temperature if req.temperature is not None else 0.0,
            top_p=req.top_p if req.top_p is not None else 1.0,
            top_k=req.top_k if req.top_k is not None else 0,
            seed=req.seed if req.seed is not None else 0,
            # Worker stop set, chosen per path in create() (see __init__ for the
            # two sets); the server re-applies it in _clean/_collect_until_stop.
            stop=stops,
            ignore_eos=req.ignore_eos,
            # The worker clamps a default the prompt count could not, such as
            # an image prompt's, instead of refusing it as too long.
            max_new_tokens_is_default=self._uses_default_max_tokens(req),
        )

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        # Keep it boring: non-empty printable ASCII (no spaces/control), <=128.
        if not session_id or len(session_id) > _SESSION_ID_MAX_LEN:
            raise InvalidSessionId(f"must be 1-{_SESSION_ID_MAX_LEN} characters")
        if not all(0x21 <= ord(c) <= 0x7E for c in session_id):
            raise InvalidSessionId("must be printable ASCII with no spaces")

    @staticmethod
    def _generation_error(error: Exception) -> APIError:
        if isinstance(error, APIError):
            return error
        if isinstance(error, WorkerError):
            if (
                error.code == "context_length_exceeded"
                and error.context_overflow is not None
            ):
                counts = error.context_overflow
                return ContextLengthExceeded(
                    counts["prompt_tokens"],
                    counts["context_length"],
                    counts["completion_tokens"],
                )
            if error.code in (
                "capacity_exhausted",
                "session_capacity_exhausted",
                "unsupported_session",
            ):
                return SessionCapacity(error.code)
            if error.code == "device_memory_exhausted":
                return DeviceMemoryExhausted()
            if error.code is not None:
                status = {
                    "session_not_found": 404,
                    "session_busy": 409,
                    "not_ready": 503,
                    "invalid_argument": 400,
                    "context_length_exceeded": 400,
                    "unsupported_parameter": 400,
                }.get(error.code, 500)
                return APIError(
                    status,
                    f"Generation failed: {error}",
                    "invalid_request_error" if status < 500 else "server_error",
                    error.code,
                    reason=error.reason,
                )
        return GenerationError(str(error))

    async def _preflight_session(self, session_id: str, admission) -> None:
        """Reserve the session before any response bytes are emitted so a
        capacity refusal becomes an HTTP status, not an SSE error event."""
        try:
            await self._runtime.open(session_id)
        except WorkerError as e:
            if not self._multiplexed and e.code == "capacity_exhausted":
                raise SessionCapacity("session_capacity_exhausted") from e
            raise self._generation_error(e)
        if self._evict_idle_sessions:
            admission.admitted = True

    async def close_session(self, session_id: str) -> None:
        self._validate_session_id(session_id)
        try:
            async with self._transactions.hold(session_id):
                await self._close_session(session_id)
        except WorkerError as e:
            raise self._generation_error(e)

    async def _close_session(self, session_id):
        try:
            existed = await self._runtime.close(session_id)
        except WorkerError as error:
            if error.code == "session_not_found":
                self._transcript.close(session_id)
                self._idle_sessions.pop(session_id, None)
                self._cleanup_sessions.pop(session_id, None)
            raise
        self._transcript.close(session_id)
        self._idle_sessions.pop(session_id, None)
        self._cleanup_sessions.pop(session_id, None)
        return existed

    async def reset_session(self, session_id: str) -> None:
        self._validate_session_id(session_id)
        try:
            async with self._transactions.hold(session_id):
                try:
                    await self._runtime.reset(session_id)
                except BaseException as error:
                    missing = (
                        isinstance(error, WorkerError)
                        and error.code == "session_not_found"
                    )
                    # Missing native state is already reset at the HTTP boundary.
                    # A failed cold replacement does not restore the old state.
                    if self._multiplexed or missing:
                        self._transcript.reset(session_id)
                    if not missing:
                        raise
                else:
                    self._transcript.reset(session_id)
        except WorkerError as e:
            raise self._generation_error(e)

    def _finish_reason(
        self,
        req: ChatCompletionRequest,
        completion_tokens: int,
        tool_calls=None,
        stopped: bool = False,
        worker_finish: Optional[str] = None,
    ) -> str:
        # Precedence: tool call > stop boundary > worker reason > length heuristic.
        # `stopped` (a server-side stop sequence / special token) wins even over
        # the worker, since that truncation happened in the control plane.
        if tool_calls:
            return "tool_calls"
        if stopped:
            return "stop"
        # The worker knows whether it hit EOS ("stop") or ran to max_new ("length",
        # possibly a clamp to the context window) — trust it over the token-count
        # heuristic, which can't see a silent clamp.
        if worker_finish in ("stop", "length"):
            return worker_finish
        mt = self._max_tokens(req)
        return "length" if mt and mt > 0 and completion_tokens >= mt else "stop"

    def _replay_ids(
        self, req, stats, tool_context, preamble, content, tool_calls, stopped
    ) -> Optional[list[int]]:
        """This turn's generated ids, to splice into the session's later
        prompts, or None to render the turn from its text instead. Hidden
        post-EOS tokens and an unverified generation prefix must not be
        spliced, nor a turn that ran out of tokens before answering: its ids
        are all reasoning, which every later prompt would carry."""
        if (
            req.ignore_eos
            or tool_context.incomplete
            or tool_context.skip_replay
            or tool_context.content_stopped
            or preamble is None
        ):
            return None
        if (
            not content
            and not tool_calls
            and self._finish_reason(
                req, stats.completion_tokens, tool_calls, stopped, stats.finish_reason
            )
            == "length"
        ):
            return None
        return stats.generated_token_ids

    @staticmethod
    def _reject_invalid_visibility(req: ChatCompletionRequest) -> None:
        """Require boolean, mutually consistent reasoning visibility controls."""
        template_kwargs = req.chat_template_kwargs or {}
        if not isinstance(template_kwargs.get("return_reasoning", True), bool):
            raise APIError(
                400,
                "chat_template_kwargs.return_reasoning must be a boolean.",
                "invalid_request_error",
                "invalid_value",
            )
        visibility = []
        if "return_reasoning" in template_kwargs:
            visibility.append(template_kwargs["return_reasoning"])
        if req.include_reasoning is not None:
            visibility.append(req.include_reasoning)
        if req.reasoning is not None and req.reasoning.get("exclude") is not None:
            if type(req.reasoning["exclude"]) is not bool:
                raise APIError(
                    400,
                    "reasoning.exclude must be a boolean",
                    "invalid_request_error",
                    "invalid_value",
                )
            visibility.append(not req.reasoning["exclude"])
        if len(set(visibility)) > 1:
            raise APIError(
                400,
                "Conflicting reasoning visibility controls",
                "invalid_request_error",
                "invalid_value",
            )

    @staticmethod
    def _reject_invalid_values(req: ChatCompletionRequest) -> None:
        """Reject invalid types/ranges (invalid_value); these take precedence over
        the unsupported-parameter error."""
        validate_request_template_kwargs(req.chat_template_kwargs)
        ServingChat._reject_invalid_visibility(req)
        if req.temperature is not None and (
            not math.isfinite(req.temperature)
            or req.temperature < 0.0
            or req.temperature > 2.0
        ):
            raise APIError(
                400,
                f"temperature must be between 0 and 2 (got {req.temperature}).",
                "invalid_request_error",
                "invalid_value",
            )
        if req.top_p is not None and (
            not math.isfinite(req.top_p) or req.top_p <= 0.0 or req.top_p > 1.0
        ):
            raise APIError(
                400,
                f"top_p must be between 0 (exclusive) and 1 (got {req.top_p}).",
                "invalid_request_error",
                "invalid_value",
            )
        if req.top_k is not None and not (0 <= req.top_k <= 2**31 - 1):
            raise APIError(
                400,
                f"top_k must be between 0 and {2**31 - 1} (got {req.top_k}).",
                "invalid_request_error",
                "invalid_value",
            )
        if req.seed is not None and not (0 < req.seed <= 2**63 - 1):
            raise APIError(
                400,
                f"seed must be between 1 and {2**63 - 1} (got {req.seed}).",
                "invalid_request_error",
                "invalid_value",
            )
        # max_tokens / max_completion_tokens, if given, must be positive integers
        # (OpenAI rejects 0 and negatives; our -1 sentinel means "unset/auto").
        for field_name in ("max_tokens", "max_completion_tokens"):
            v = getattr(req, field_name)
            if v is not None and v <= 0:
                raise APIError(
                    400,
                    f"{field_name} must be a positive integer (got {v}).",
                    "invalid_request_error",
                    "invalid_value",
                )

    def _reject_unsupported_params(self, req: ChatCompletionRequest) -> None:
        """Reject params we don't honor rather than silently ignoring them (a
        client relying on e.g. penalties/logprobs would otherwise get wrong
        behavior). Only the no-op/default value of each passes: penalties 0;
        response_format type "text"; tool_choice none/auto/unset;
        parallel_tool_calls true (false can't be guaranteed without
        constraining); logprobs are not returned at all."""
        rf = req.response_format
        flags = [
            (req.thinking_token_budget is not None, "thinking_token_budget"),
            (req.grammar is not None, "grammar"),
            (req.guided_json is not None, "guided_json"),
            (req.guided_regex is not None, "guided_regex"),
            (req.guided_choice is not None, "guided_choice"),
            (req.guided_grammar is not None, "guided_grammar"),
            (req.structured_outputs is not None, "structured_outputs"),
            (req.regex is not None, "regex"),
            (req.ebnf is not None, "ebnf"),
            (req.stop_regex is not None, "stop_regex"),
            (
                req.add_generation_prompt is not None
                and req.add_generation_prompt is not True,
                "add_generation_prompt",
            ),
            (
                req.continue_final_message is not None
                and req.continue_final_message is not False,
                "continue_final_message",
            ),
            (req.cache_salt is not None, "cache_salt"),
            (
                req.ignore_eos
                and getattr(self._runtime, "supports_ignore_eos", False) is not True,
                "ignore_eos (requires an updated multiplexed worker)",
            ),
            (
                req.ignore_eos and self._native_stops is None,
                "ignore_eos (requires decoded native EOS markers from the worker)",
            ),
            (req.n != 1, "n>1"),
            (req.reasoning_effort is not None, "reasoning_effort"),
            (
                req.reasoning
                not in (
                    None,
                    {},
                    {"exclude": None},
                    {"exclude": False},
                    {"exclude": True},
                ),
                "reasoning",
            ),
            (bool(req.frequency_penalty), "frequency_penalty"),
            (bool(req.presence_penalty), "presence_penalty"),
            (bool(req.logit_bias), "logit_bias"),
            (
                bool(rf) and rf.get("type", "text") != "text",
                "response_format (only 'text')",
            ),
            (bool(req.logprobs), "logprobs"),
            (req.top_logprobs is not None, "top_logprobs"),
            (req.parallel_tool_calls is False, "parallel_tool_calls=false"),
            (
                req.tool_choice not in (None, "none", "auto"),
                "tool_choice (only 'none' or 'auto')",
            ),
        ]
        unsupported = [label for cond, label in flags if cond]
        if unsupported:
            raise APIError(
                400,
                f"Unsupported parameter(s): {', '.join(unsupported)}. This server honors "
                "temperature, top_p, top_k, seed, max_tokens/max_completion_tokens, "
                "stop, and tools for the configured tool-call format.",
                "invalid_request_error",
                "unsupported_parameter",
            )

    def _count_prompt_tokens(self, prompt: PromptInput) -> Optional[int]:
        """Token count of what the worker will actually assemble: the rendered
        text, or for segments sum(len(ids)) for {ids} runs + the tokenized
        length of {text} chunks. None when no tokenizer is available to count
        text or when any segment carries media (the worker expands media
        and enforces the real context limit)."""
        if prompt.text is not None:
            count = self._template.count_tokens(prompt.text)
            return None if count is None else count + self._prompt_token_offset
        if any("image" in seg or "video" in seg for seg in prompt.segments):
            return None
        total = self._prompt_token_offset
        for seg in prompt.segments:
            if "ids" in seg:
                total += len(seg["ids"])
            else:
                c = self._template.count_tokens(seg["text"])
                if c is None:
                    return None
                total += c
        return total

    def _check_context(
        self, req: ChatCompletionRequest, prompt: PromptInput
    ) -> Optional[int]:
        """Pre-flight context check against the tokens the worker will actually
        assemble: for segments that is sum(len(ids)) + tokenized text, not the
        rendered string, so a near-limit prompt agrees with the worker rather
        than false-400ing or failing mid-decode. Returns the prompt's token
        count, or None when it is left to the worker."""
        if not self._max_context or self._leaves_context_check_to_worker(req):
            return None
        return self._count_within_context(req, prompt)

    def _leaves_context_check_to_worker(self, req: ChatCompletionRequest) -> bool:
        # Past a finite preflight timeout the worker's refusal is an SSE error,
        # so only the count here can still answer with a 400. A max_tokens that
        # never fits may also exceed the worker protocol's int32.
        return (
            self._worker_checks_context
            and req.resolved_max_tokens() < self._max_context
            and not (req.stream and self._streaming_preflight_timeout is not None)
        )

    def _count_within_context(
        self, req: ChatCompletionRequest, prompt: PromptInput
    ) -> Optional[int]:
        count = self._count_prompt_tokens(prompt)
        if count is None:
            return None
        requested = req.resolved_max_tokens()
        # An explicit max_tokens that wouldn't fit alongside the prompt must be
        # rejected here, not run until the worker hits the context limit
        # mid-decode (a 500 / streaming error after partial output).
        if count >= self._max_context or (
            requested > 0 and count + requested > self._max_context
        ):
            raise ContextLengthExceeded(count, self._max_context, requested)
        return count

    @asynccontextmanager
    async def _transaction(self, session_id):
        admission = _AdmissionState()
        async with self._transactions.hold(session_id):
            known = session_id in self._idle_sessions
            self._idle_sessions.pop(session_id, None)
            try:
                yield admission
            finally:
                if self._evict_idle_sessions and session_id is not None:
                    if known or admission.admitted:
                        self._cleanup_sessions.pop(session_id, None)
                        self._idle_sessions[session_id] = None
                    elif admission.pending:
                        self._cleanup_sessions[session_id] = None
                        if not self._runtime.session_in_use(session_id):
                            cleanup = asyncio.create_task(
                                self._close_session(session_id)
                            )
                            try:
                                await SessionRuntime._finish_cleanup(cleanup)
                            except WorkerError as error:
                                if error.code != "session_not_found":
                                    logger.warning(
                                        "Could not close unconfirmed session %s",
                                        session_id,
                                    )

    async def _evict_idle_session(self) -> bool:
        if not self._evict_idle_sessions:
            return False
        async with self._eviction_lock:
            for session_id in [*self._cleanup_sessions, *self._idle_sessions]:
                if self._transactions.in_use(
                    session_id
                ) or self._runtime.session_in_use(session_id):
                    continue  # Includes queued callers, not just the owner.
                # The admitting chat already owns a request slot.
                async with self._transactions.hold(session_id, count_request=False):
                    try:
                        existed = await self._close_session(session_id)
                        if existed is False:
                            continue
                    except WorkerError as error:
                        if error.code == "session_not_found":
                            continue
                        if error.admitted is False:
                            return False  # The close never reached the worker.
                        candidates = (
                            self._cleanup_sessions
                            if session_id in self._cleanup_sessions
                            else self._idle_sessions
                        )
                        candidates.pop(session_id, None)
                        candidates[session_id] = None
                        return False
                return True
        return False

    async def create(
        self, req: ChatCompletionRequest, *, observer: Optional[Turn] = None
    ):
        """Create a response; activate an optional HUD turn under the session lock."""
        if req.model is not None and req.model != self._model_id:
            raise ModelNotFound(req.model, self._model_id)
        self._reject_invalid_values(req)
        visible = req.include_reasoning
        if (
            visible is None
            and req.reasoning is not None
            and req.reasoning.get("exclude") is not None
        ):
            visible = not req.reasoning["exclude"]
        if visible is not None:
            kwargs = dict(req.chat_template_kwargs or {})
            kwargs["return_reasoning"] = visible
            req = req.model_copy(update={"chat_template_kwargs": kwargs})
        if req.session_id is not None:
            self._validate_session_id(req.session_id)
        lease = self._transaction(req.session_id)
        entered = False
        try:
            admission = await lease.__aenter__()
            entered = True
            if observer is not None:
                observer.activate()
            result = await self._create(req, lease, admission, observer)
            if req.stream:
                entered = False  # The returned iterator owns the transaction.
            return result
        except WorkerError as error:
            raise self._generation_error(error)
        finally:
            if entered:
                await lease.__aexit__(None, None, None)

    def _reject_unsupported_images(self, req: ChatCompletionRequest) -> None:
        # False means unsupported; an older worker may omit the capability.
        # Checked on the request: a template that cannot render an image drops
        # it, leaving a text-only prompt.
        if getattr(self._runtime, "supports_image", None) is not False:
            return
        for message in req.messages:
            if isinstance(message.content, list) and any(
                isinstance(part, dict)
                and (part.get("type") == "image_url" or "image_url" in part)
                for part in message.content
            ):
                raise APIError(
                    400,
                    "The worker does not support image inputs.",
                    "invalid_request_error",
                    "unsupported_parameter",
                )

    async def _create(
        self,
        req: ChatCompletionRequest,
        lease,
        admission,
        observer: Optional[Turn] = None,
    ):
        self._reject_unsupported_params(req)
        self._reject_unsupported_images(req)
        if req.session_id is not None:
            self._validate_session_id(req.session_id)
        # tool_choice="none" must hide tools from the model: if we still render
        # the tool schemas, the model can emit a <tool_call> that we'd surface as
        # plain text (parsing is disabled), instead of a normal answer.
        template_tools = None if req.tool_choice == "none" else req.tools
        template_kwargs = dict(req.chat_template_kwargs or {})
        template_kwargs.pop("return_reasoning", None)
        prompt = self._template.render(
            req.messages, tools=template_tools, template_kwargs=template_kwargs
        )
        # Token-ID segments splice prior assistant turns' exact ids so warm resume
        # survives the template's lossy tool-call re-render; plain text when
        # there's nothing to splice or on ambiguity (the worker verifies the
        # exact-token prefix regardless).
        prompt_input = self._transcript.build_prompt_input(
            session_id=req.session_id,
            messages=req.messages,
            rendered_prompt=prompt,
            tools=template_tools,
            template_kwargs=template_kwargs,
        )
        count = self._check_context(req, prompt_input)
        # Per-path worker stop set (see __init__ for the two sets and why): tool
        # turns use the narrow set; plain chat adds the broad content specials.
        gen_stops = self._generation_stops(req)
        options = self._options(req, gen_stops, count)
        # The generation scaffold the worker will prefill ahead of this turn's
        # tokens (e.g. Qwen3 <think> block), verified against the actual rendered
        # prompt; None disables ID replay for this turn so history falls back to text.
        preamble = self._resolve_preamble(
            prompt, req.messages, template_kwargs, template_tools
        )
        return await self._create_response(
            req,
            prompt_input,
            options,
            preamble,
            gen_stops,
            lease,
            admission,
            observer=observer,
        )

    def _resolve_preamble(
        self,
        rendered_prompt: str,
        messages: list,
        template_kwargs: dict,
        template_tools,
    ) -> Optional[str]:
        probe = self._template.generation_preamble(
            template_kwargs, tools=template_tools
        )
        if isinstance(self._template, ChatTemplate):
            return self._template.generation_preamble_for_prompt(
                rendered_prompt,
                messages,
                tools=template_tools,
                template_kwargs=template_kwargs,
                probe=probe,
            )
        return probe

    async def _retry_admission(
        self, error, admission, *, generation=None, started=False
    ):
        slots_exhausted = _session_capacity_exhausted(error)
        if not started and (
            slots_exhausted
            or isinstance(error, WorkerError)
            and error.admitted is False
        ):
            admission.pending = False
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        if started or admission.retried or not slots_exhausted:
            return False
        admission.retried = True
        if generation is not None:
            await generation.aclose()
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        evicted = await self._evict_idle_session()
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        return evicted

    async def _create_response(
        self,
        req,
        prompt_input,
        options,
        preamble,
        gen_stops,
        lease,
        admission,
        tool_context=None,
        observer: Optional[Turn] = None,
    ):
        tool_context = tool_context if tool_context is not None else ToolContext()
        while True:
            try:
                return await self._start_response(
                    req,
                    prompt_input,
                    options,
                    preamble,
                    gen_stops,
                    lease,
                    admission,
                    tool_context,
                    observer,
                )
            except (WorkerError, APIError) as error:
                if not await self._retry_admission(error, admission):
                    if isinstance(
                        error, RequestFrameTooLarge
                    ) and self._leaves_context_check_to_worker(req):
                        # The worker never saw the prompt to check it.
                        try:
                            self._count_within_context(req, prompt_input)
                        except ContextLengthExceeded as overflow:
                            error = overflow
                    self._log_turn_error(req.session_id, error)
                    raise error

    async def _start_response(
        self,
        req,
        prompt_input,
        options,
        preamble,
        gen_stops,
        lease,
        admission,
        tool_context,
        observer: Optional[Turn] = None,
    ):
        # Legacy workers need explicit admission. Multiplexed generation opens
        # implicitly from its full prompt, preserving new-session prefix reuse.
        if req.session_id is not None and not self._multiplexed:
            await self._preflight_session(req.session_id, admission)
        if (
            self._evict_idle_sessions
            and self._multiplexed
            and req.session_id is not None
        ):
            admission.pending = True
        stats = GenStats()
        generation = self._runtime.generate_stream(
            req.session_id,
            prompt_input,
            options,
            stats,
            observer=observer,
        )
        if req.stream and self._multiplexed:
            await generation.wait_ready(timeout=self._streaming_preflight_timeout)
        if self._multiplexed and self._evict_idle_sessions:
            generation = _AdmissionRetryStream(
                self,
                req.session_id,
                generation,
                lambda: self._runtime.generate_stream(
                    req.session_id,
                    prompt_input,
                    options,
                    stats,
                    observer=observer,
                ),
                admission,
            )
        if req.stream:
            return _ChatStream(
                self._stream(
                    req, preamble, gen_stops, generation, stats, tool_context, observer
                ),
                lease,
                generation,
            )
        return await self._complete(
            req, preamble, gen_stops, generation, stats, tool_context
        )

    async def _complete(
        self,
        req: ChatCompletionRequest,
        preamble: str,
        gen_stops: list[str],
        generation,
        stats: GenStats,
        tool_context,
    ) -> ChatCompletionResponse:
        # Same stop set the worker was given (narrow for tools, broad for chat).
        stops = gen_stops
        try:
            # Collect raw text (markers intact for tool parsing), halting early
            # at a stop boundary (special token or request stop).
            async with aclosing(generation):
                text, stopped = await self._collect_until_stop(
                    generation, stops, self._content_stop_watch(req, preamble)
                )
        except (WorkerError, APIError):
            raise
        except Exception as e:  # noqa: BLE001 - surface as a structured API error
            raise self._generation_error(e)
        # Bound the raw output at the first stop/special token BEFORE tool
        # parsing, so a call after the stop boundary is not parsed/emitted.
        tool_calls, reasoning, content = self._extract_response(
            req,
            text,
            context=tool_context,
            matched_stop=stats.matched_stop,
            stopped=stopped or stats.finish_reason == "stop",
            finish_reason=self._finish_reason(
                req,
                stats.completion_tokens,
                stopped=stopped,
                worker_finish=stats.finish_reason,
            ),
            preamble=preamble,
        )
        stopped = stopped or tool_context.content_stopped
        # Compare future echoes against the finalized client-visible response.
        self._transcript.record_assistant_turn(
            session_id=req.session_id,
            request_messages=req.messages,
            content=content,
            tool_calls=tool_calls,
            reasoning_content=reasoning,
            generated_token_ids=self._replay_ids(
                req, stats, tool_context, preamble, content, tool_calls, stopped
            ),
            prior_turns=sum(1 for m in req.messages if m.role == "assistant"),
            preamble=preamble or "",
        )
        finish = self._finish_reason(
            req, stats.completion_tokens, tool_calls, stopped, stats.finish_reason
        )
        self._log_generation_stats(req.session_id, stats, finish)
        return ChatCompletionResponse(
            model=self._model_id,
            choices=[
                Choice(
                    message=ResponseMessage(
                        content=content,
                        reasoning_content=reasoning,
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish,
                )
            ],
            usage=self._usage(stats, ignore_eos=req.ignore_eos),
        )

    async def _stream_plain_content(
        self,
        generation: AsyncIterator[str],
        stops: list[str],
        stop_hit: list[bool],
    ) -> AsyncIterator[str]:
        if self._content_filter is not None:
            raw, stopped = await self._collect_until_stop(generation, stops)
            stop_hit[0] = stop_hit[0] or stopped
            content = self._visible_content(self._apply_stop(raw, stops))
            if content:
                yield content
            return

        def on_stop():
            stop_hit[0] = True
            self._cancel_generation(generation)

        async for token in self._clean(
            generation,
            stops,
            on_stop=on_stop,
        ):
            yield token

    async def _clean_ignored_eos(
        self,
        req: ChatCompletionRequest,
        generation: AsyncIterator[str],
        stop_hit: list[bool],
        stats: GenStats,
    ) -> AsyncIterator[str]:
        request_stops = self._request_stops(req)
        visible_stops = self._visible_stops(req) + request_stops
        buf = ""
        visible = True
        async for token in generation:
            buf += token
            request_cut, matched_stop = _earliest_stop_match(buf, request_stops)
            if not stop_hit[0] and request_cut is not None:
                stop_hit[0] = True
                self._cancel_generation(generation)
            if visible:
                cut = _earliest_stop(buf, visible_stops)
                if cut is not None:
                    text = buf[:cut]
                    if cut == request_cut:
                        text = self._trim_stop_fragment(text, req, matched_stop)
                    if text:
                        yield text
                    visible = False
                else:
                    split = _safe_emit_end(buf, visible_stops)
                    if split:
                        yield buf[:split]
                    buf = buf[split:]
                    continue
            # Continue watching request stops after the visible turn ends.
            split = _safe_emit_end(buf, request_stops)
            buf = buf[split:]
        if visible and buf:
            if stats.finish_reason == "stop":
                buf = self._trim_stop_fragment(buf, req, stats.matched_stop)
            if buf:
                yield buf

    async def _stream_content_deltas(
        self,
        req: ChatCompletionRequest,
        generation: AsyncIterator[str],
        stops: list[str],
        stop_hit: list[bool],
        stats: GenStats,
        preamble: Optional[str] = None,
    ) -> AsyncIterator[DeltaMessage]:
        if req.ignore_eos:
            generation = self._clean_ignored_eos(req, generation, stop_hit, stats)
            stops = []
        if self._streaming_parser_factory is None:
            async for text in self._stream_plain_content(generation, stops, stop_hit):
                yield DeltaMessage(content=text)
            return
        parser = self._streaming_parser_factory()
        prefix = self._preamble_for_parser(preamble)
        if prefix:
            parser.feed(prefix)
        return_reasoning = self._return_reasoning(req)

        def on_stop():
            stop_hit[0] = True
            self._cancel_generation(generation)

        async def parsed():
            async for text in self._clean(generation, stops, on_stop=on_stop):
                for delta in parser.feed(text):
                    yield delta
            # Finalize only a successful logical EOF, including a drained stop.
            for delta in parser.finish():
                yield delta

        async for delta in self._cut_content_at_stops(parsed(), req, on_stop):
            visible = DeltaMessage(
                content=delta.content,
                reasoning_content=delta.reasoning_content if return_reasoning else None,
            )
            if visible.content or visible.reasoning_content:
                yield visible

    async def _cut_content_at_stops(
        self, deltas: AsyncIterator[DeltaMessage], req: ChatCompletionRequest, on_stop
    ) -> AsyncIterator[DeltaMessage]:
        """With reasoning split out, end the parsed content at the first request
        stop, holding back text that may begin one; reasoning is never matched.
        After a stop, drain."""
        stops = self._request_stops(req) if self._content_stops_only(req) else []
        held = ""
        stopped = False
        async for delta in deltas:
            if stopped:
                continue
            if delta.content and stops:
                held += delta.content
                cut = _earliest_stop(held, stops)
                if cut is not None:
                    stopped = True
                    on_stop()
                    content, held = held[:cut], ""
                else:
                    split = _safe_emit_end(held, stops)
                    content, held = held[:split], held[split:]
                delta = DeltaMessage(
                    content=content, reasoning_content=delta.reasoning_content
                )
            yield delta
        if held:
            yield DeltaMessage(content=held)

    async def _stream_final_chunks(
        self,
        req: ChatCompletionRequest,
        stats: GenStats,
        response: Optional[_ToolResponse],
        stopped: bool,
        chunk,
    ) -> AsyncIterator[str]:
        if response is not None:
            if response.remaining_reasoning:
                yield chunk(
                    DeltaMessage(reasoning_content=response.remaining_reasoning)
                )
            if response.remaining_content:
                yield chunk(DeltaMessage(content=response.remaining_content))
            for tool_call in response.tool_calls or []:
                yield chunk(DeltaMessage(tool_calls=[tool_call]))
        finish = self._finish_reason(
            req,
            stats.completion_tokens,
            tool_calls=response.tool_calls if response is not None else None,
            stopped=stopped,
            worker_finish=stats.finish_reason,
        )

        self._log_generation_stats(req.session_id, stats, finish)
        yield chunk(DeltaMessage(), finish=finish)

    async def _stream_tool_output(
        self, req, generation, stops, stop_hit, parts, parser, content_stop=None
    ):
        if parser is None:
            text, stopped = await self._collect_until_stop(
                generation, stops, content_stop
            )
            parts.append(text)
            stop_hit[0] = stop_hit[0] or stopped
            return

        # Raw generation stops cancel. Ignore-EOS boundaries only end live
        # parsing; a provisional content stop instead pauses it at a raw offset.
        boundaries = self._visible_stops(req) if req.ignore_eos else []
        prefixes = stops + boundaries
        if content_stop is not None:
            prefixes += self._request_stops(req)
        text = ""
        fed = 0
        async for token in generation:
            parts.append(token)
            new_from = len(text)
            text += token
            decision = (
                content_stop(text, new_from) if content_stop is not None else None
            )
            if _first_new_stop(text, stops, new_from) is not None or (
                decision is not None and decision.cancel
            ):
                stop_hit[0] = True
                self._cancel_generation(generation)
                async for _ in generation:
                    pass
                return

            if parser is not None:
                cut = _earliest_stop_match(text, boundaries, fed)[0]
                limit = decision.hold_from if decision is not None else None
                fragment = text[fed : cut if cut is not None else limit]
                # Even an incomplete, longer stop can start before the boundary.
                end = _safe_emit_end(fragment, prefixes)
                if end:
                    for delta in parser.feed(fragment[:end]):
                        yield delta
                    fed += end
                if cut is not None:
                    parser = None
            if content_stop is None:
                # No content watch needs framing history: retain only a prefix
                # of a split marker, including while draining past an EOS.
                text = text[
                    fed if parser is not None else _safe_emit_end(text, stops) :
                ]
                fed = 0

        # Don't flush pending raw text or parser-held framing. At EOF both
        # fields come from extraction, including any worker-stripped stop trim.

    async def _stream_tool_response(
        self,
        req,
        generation,
        stops,
        stop_hit,
        stats,
        response,
        tool_context,
        preamble: Optional[str] = None,
    ):
        parts, reasoning_parts, content_parts = [], [], []
        return_reasoning = self._return_reasoning(req)
        parser = (
            self._tool_reasoning_parser_factory()
            if self._tool_reasoning_parser_factory
            else None
        )
        if req.ignore_eos and not isinstance(parser, ToolStreamingParser):
            # Legacy parsers have not opted in to emitting safe tool-turn prefixes.
            parser = None
        # User stops are resolved against visible spans during extraction. Until then
        # keep the answer buffered, but don't delay reasoning on an unmatched stop.
        stream_content = (
            isinstance(parser, ToolStreamingParser)
            and not req.ignore_eos
            and self._content_filter is None
            and not self._request_stops(req)
        )
        if not return_reasoning and not stream_content:
            parser = None
        if parser is not None:
            prefix = self._preamble_for_parser(preamble)
            if prefix:
                parser.feed(prefix)

        pending = "" if stream_content else None
        initials = {s[0] for s in self._content_specials if s}
        async for delta in self._stream_tool_output(
            req,
            generation,
            stops,
            stop_hit,
            parts,
            parser,
            self._content_stop_watch(req, preamble),
        ):
            if return_reasoning and delta.reasoning_content:
                reasoning_parts.append(delta.reasoning_content)
                yield DeltaMessage(reasoning_content=delta.reasoning_content)
            if pending is not None and delta.content:
                content, pending = _tool_content_prefix(
                    pending + delta.content, self._content_specials, initials
                )
                if content:
                    content_parts.append(content)
                    yield DeltaMessage(content=content)
        response.tool_calls, response.reasoning, response.content = (
            self._extract_response(
                req,
                "".join(parts),
                context=tool_context,
                matched_stop=stats.matched_stop,
                stopped=stop_hit[0] or stats.finish_reason == "stop",
                finish_reason=self._finish_reason(
                    req,
                    stats.completion_tokens,
                    stopped=stop_hit[0],
                    worker_finish=stats.finish_reason,
                ),
                preamble=preamble,
            )
        )
        response.reasoning, response.remaining_reasoning = _reconcile_stream_text(
            "reasoning", response.reasoning, reasoning_parts, tool_context
        )
        response.content, response.remaining_content = _reconcile_stream_text(
            "content", response.content, content_parts, tool_context
        )

    async def _stream(  # noqa: C901 - response paths share one cancellation boundary
        self,
        req: ChatCompletionRequest,
        preamble: str,
        stops: list[str],
        generation: AsyncIterator[str],
        stats: GenStats,
        tool_context,
        observer: Optional[Turn] = None,
    ) -> AsyncIterator[str]:
        cid = _new_id("chatcmpl")

        def chunk(delta: DeltaMessage, finish=None) -> str:
            c = ChatCompletionChunk(
                id=cid,
                model=self._model_id,
                choices=[ChunkChoice(delta=delta, finish_reason=finish)],
                usage=(
                    self._usage(stats, ignore_eos=req.ignore_eos)
                    if finish is not None
                    and self.api_dialect == "openrouter"
                    and req.stream_options
                    and req.stream_options.include_usage
                    else None
                ),
            )
            return f"data: {c.model_dump_json(exclude_none=True)}\n\n"

        yield chunk(DeltaMessage(role="assistant"))
        error: Optional[Exception] = None
        tool_calls = None
        reasoning = None
        content = None
        response = None

        stop_hit = [False]  # set when a stop boundary is reached (forces finish="stop")
        # Per-path stop set from create(): for plain chat this includes the broad
        # content specials, so _clean cuts a leaked special out of the stream (and
        # the worker, given the same set, halts + omits ids -> non-resumable turn).
        try:
            if self._tools_active(req):
                # Stream only safe prefixes, then validate complete tool calls.
                response = _ToolResponse()
                async for delta in self._stream_tool_response(
                    req,
                    generation,
                    stops,
                    stop_hit,
                    stats,
                    response,
                    tool_context,
                    preamble=preamble,
                ):
                    yield chunk(delta)
                tool_calls = response.tool_calls
                reasoning = response.reasoning
                content = response.content
            elif (
                self._reasoning_extractor is not None
                and self._streaming_parser_factory is None
            ):
                raw, stop_hit[0] = await self._collect_until_stop(
                    generation,
                    stops,
                    self._content_stop_watch(req, preamble),
                )
                tool_calls, reasoning, content = self._extract_response(
                    req,
                    raw,
                    context=tool_context,
                    matched_stop=stats.matched_stop,
                    stopped=stop_hit[0] or stats.finish_reason == "stop",
                    preamble=preamble,
                )
                if reasoning:
                    yield chunk(DeltaMessage(reasoning_content=reasoning))
                if content:
                    yield chunk(DeltaMessage(content=content))
            else:
                content_parts, reasoning_parts = [], []
                async for delta in self._stream_content_deltas(
                    req, generation, stops, stop_hit, stats, preamble=preamble
                ):
                    content_parts.append(delta.content or "")
                    reasoning_parts.append(delta.reasoning_content or "")
                    yield chunk(delta)
                content = "".join(content_parts)  # for the session fingerprint
                reasoning = "".join(reasoning_parts) or None
        except (
            Exception
        ) as e:  # noqa: BLE001 - emit a structured error event, never drop the socket
            # A rejected tool call was already logged at WARNING, without
            # generated text.
            if not (isinstance(e, APIError) and e.code == _INVALID_TOOL_OUTPUT):
                logger.exception(
                    "Chat completion stream failed; sending an error event"
                )
            error = e
        finally:
            await generation.aclose()

        if error is not None:
            api_error = self._generation_error(error)
            self._log_turn_error(req.session_id, api_error)
            record_error(observer, api_error.code or api_error.err_type)
            err = self.error_body(api_error)
            yield f"data: {json.dumps(err)}\n\n"
            yield "data: [DONE]\n\n"
            return
        stop_hit[0] = stop_hit[0] or tool_context.content_stopped
        self._transcript.record_assistant_turn(
            session_id=req.session_id,
            request_messages=req.messages,
            content=content,
            tool_calls=tool_calls,
            reasoning_content=reasoning or None,
            generated_token_ids=self._replay_ids(
                req, stats, tool_context, preamble, content, tool_calls, stop_hit[0]
            ),
            prior_turns=sum(1 for m in req.messages if m.role == "assistant"),
            preamble=preamble or "",
        )

        async for final_chunk in self._stream_final_chunks(
            req, stats, response, stop_hit[0], chunk
        ):
            yield final_chunk
        if (
            req.stream_options
            and req.stream_options.include_usage
            and self.api_dialect != "openrouter"
        ):
            usage_chunk = ChatCompletionChunk(
                id=cid,
                model=self._model_id,
                choices=[],
                usage=self._usage(stats, ignore_eos=req.ignore_eos),
            )
            yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"
        yield "data: [DONE]\n\n"
