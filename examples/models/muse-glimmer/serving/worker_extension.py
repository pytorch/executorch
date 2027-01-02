# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The model-owned ATEM v5/v6 wire contract (including old v5 terminals)."""

from dataclasses import dataclass

from executorch.examples.llm_server.python.worker_client import WorkerError

from .atem_stream import AtemLiveReceipt


@dataclass(frozen=True)
class AtemResult:
    body_spans: list | None
    channel_headers: list | None
    stream_ranges: list | None = None
    stream_frames: int | None = None
    unresolved_self_transition: bool = False
    tool_set_from_self: int | None = None


@dataclass
class _GenerationReader:
    live: AtemLiveReceipt | None

    def text(self, raw, frame):
        if self.live is not None:
            return self.live.accept(raw, frame.get("atem_stream"))
        if "atem_stream" in frame:
            raise WorkerError("unexpected live evidence from a v5 ATEM worker")
        return raw

    def finish(self, frame):
        if self.live is None and "atem_stream_frames" in frame:
            raise WorkerError("unexpected live seal from a v5 ATEM worker")
        origin = None
        if "atem_unresolved_self_transition" in frame:
            diagnostic = frame["atem_unresolved_self_transition"]
            if diagnostic is not True:
                # Older readers reject this form rather than returning a subset.
                if (
                    type(diagnostic) is not dict
                    or set(diagnostic) != {"tool_set_from_self"}
                    or type(origin := diagnostic["tool_set_from_self"]) is not int
                    or origin < 0
                ):
                    raise WorkerError("invalid ATEM terminal transition diagnostic")
        return AtemResult(
            frame.get("atem_body_spans"),
            frame.get("atem_channel_headers"),
            (
                self.live.seal(frame.get("atem_stream_frames"))
                if self.live is not None
                else None
            ),
            self.live.frames if self.live is not None else None,
            "atem_unresolved_self_transition" in frame,
            origin,
        )


@dataclass(frozen=True)
class GlimmerWireExtension:
    selective: bool
    live: bool
    request_field = "atem_grammar"
    text_fields = frozenset(("atem_stream",))
    terminal_fields = frozenset(
        (
            "atem_stream_frames",
            "atem_channel_headers",
            "atem_body_spans",
            "atem_unresolved_self_transition",
        )
    )
    error_code = "invalid_atem_stream"

    @classmethod
    def from_ready(cls, ready):
        selective = (
            ready.get("supports_atem_grammar") is True
            and ready.get("supports_atem_selective_v1") is True
            and ready.get("supports_atem_atomic_tool_sets") is True
        )
        return cls(
            selective, selective and ready.get("supports_atem_stream_v1") is True
        )

    def bind(self, value, *, ignore_eos, max_frame_bytes):
        if not self.selective:
            raise WorkerError(
                "worker does not support selective ATEM", code="unsupported_parameter"
            )
        if ignore_eos:
            raise WorkerError("atem_grammar requires EOS", code="invalid_argument")
        if (
            not isinstance(value, str)
            or not value
            or len(value) > 65536
            or len(value.encode()) > 65536
        ):
            raise WorkerError(
                "invalid atem_grammar size or type", code="invalid_argument"
            )
        # Every reserved range needs an entry on the bounded done frame (plus a prefill).
        return _GenerationReader(
            AtemLiveReceipt(max_frame_bytes // 8 + 1) if self.live else None
        )
