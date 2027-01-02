# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Optional, trusted model adapter for the multiplexed JSONL protocol.

The launcher negotiates once from readiness. Each extended generate gets a
new reader. Transport owns IDs, admission, frame limits, quarantine and
cancellation; only the model interprets its extension data. No HTTP field
selects an extension or directly supplies its payload.
"""

from typing import Protocol


class GenerationWireReader(Protocol):
    def text(self, raw: str, frame: dict) -> str:
        """Validate annotations before delivery; return raw (possibly a str subclass)."""
        ...

    def finish(self, frame: dict) -> object:
        """Produce opaque model metadata from this operation's successful done frame."""
        ...


class WorkerWireExtension(Protocol):
    request_field: str
    text_fields: frozenset[str]
    terminal_fields: frozenset[str]
    error_code: str

    def bind(
        self, value: str, *, ignore_eos: bool, max_frame_bytes: int
    ) -> GenerationWireReader:
        """Validate a trusted scalar payload and create a private request reader.

        `max_frame_bytes` is the response frame bound. Readers must bound any
        retained state, must not block, and must not put request data in errors.
        """
        ...


def validate_fields(model_extension: WorkerWireExtension) -> None:
    # An extension may add fields, never change base JSONL semantics.
    reserved = {
        "op",
        "request_id",
        "session_id",
        "target_request_id",
        "prompt",
        "prompt_segments",
        "stop",
        "max_new_tokens",
        "max_new_tokens_is_default",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "ignore_eos",
        "token",
        "error",
        "reason",
        "code",
        "admitted",
        "done",
        "cancelled",
        "opened",
        "reset",
        "closed",
        "existed",
        "context_overflow",
        "finish_reason",
        "prompt_tokens",
        "completion_tokens",
        "matched_stop",
        "generated_token_ids",
        "prefill_ms",
        "decode_ms",
        "total_ms",
        "prefill_tok_s",
        "decode_tok_s",
        "vision_encoder_ms",
        "session_reset_reason",
        "reused_prompt_tokens",
        "prefilled_prompt_tokens",
    }
    text_keys = model_extension.text_fields
    done_keys = model_extension.terminal_fields
    keys = text_keys | done_keys | {model_extension.request_field}
    if (
        len(keys) > 32
        or any(type(k) is not str or not k or len(k) > 128 for k in keys)
        or keys & reserved
        or text_keys & done_keys
        or model_extension.request_field in text_keys | done_keys
    ):
        raise ValueError("invalid or conflicting model wire fields")
