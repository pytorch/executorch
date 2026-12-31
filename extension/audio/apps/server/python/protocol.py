# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import io
import math
import time
import wave
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .errors import InvalidValue, ModelNotFound, UnsupportedParameter

UINT64_MAX = (1 << 64) - 1

SUPPORTED_FORMATS: frozenset[str] = frozenset({"wav", "pcm"})
UNSUPPORTED_FORMATS: frozenset[str] = frozenset({"mp3", "opus", "aac", "flac"})
OPENAI_VOICE_ALIASES: frozenset[str] = frozenset(
    {
        "alloy",
        "ash",
        "ballad",
        "cedar",
        "coral",
        "echo",
        "fable",
        "marin",
        "nova",
        "onyx",
        "sage",
        "shimmer",
        "verse",
    }
)


@dataclass(frozen=True)
class WorkerCapabilities:
    task: str
    model: str
    sample_rate: int
    voices: tuple[str, ...]
    languages: tuple[str, ...]
    input_kind: str
    supports_temperature: bool
    supports_speed: bool
    normalizes_text: bool
    supports_cancel: bool
    max_sessions: int = 1
    missing_voices: Mapping[str, str] = field(default_factory=dict)


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(strict=True)
    input: str = Field(min_length=1, strict=True)
    voice: str = Field(min_length=1, strict=True)
    language: str | None = Field(default=None, strict=True)
    response_format: str | None = Field(default="wav", strict=True)
    stream_format: str | None = Field(default="audio", strict=True)
    speed: float | None = Field(default=None, strict=True)
    normalize_text: bool | None = Field(default=None, strict=True)
    instructions: str | None = Field(default=None, strict=True)
    temperature: float | None = Field(default=None, strict=True)
    seed: int | None = Field(default=None, strict=True)
    user: Any = None
    metadata: Any = None


@dataclass(frozen=True)
class ValidatedSpeechRequest:
    voice: str | None
    language: str | None
    speed: float | None
    normalize_text: bool
    response_format: str
    temperature: float | None
    seed: int
    text: str


class AudioModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "executorch"
    task: str = "tts"
    sample_rate: int
    voices: list[str]
    languages: list[str]
    supports_temperature: bool
    supports_speed: bool
    normalizes_text: bool


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[AudioModelCard]


def build_wav(sample_rate: int, pcm_s16le: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


def _resolve_voice(
    requested: str,
    supported_voices: tuple[str, ...],
    missing_voices: Mapping[str, str],
    allow_openai_voice_aliases: bool,
) -> str | None:
    if requested in supported_voices:
        return requested
    if allow_openai_voice_aliases and requested in OPENAI_VOICE_ALIASES:
        requested = "default"
        if requested in supported_voices:
            return requested
    if requested == "default":
        return None
    if (missing := missing_voices.get(requested)) is not None:
        raise InvalidValue(
            f"Voice '{requested}' isn't installed. Add {missing} to the model directory."
        )
    if supported_voices:
        supported = ", ".join(supported_voices)
        raise InvalidValue(
            f"Unknown voice {requested!r}; supported voices: [{supported}]."
        )
    raise InvalidValue(
        f"Unknown voice {requested!r}; this model has no voice choice (use 'default')."
    )


def _resolve_language(
    requested: str | None,
    supported_languages: tuple[str, ...],
) -> str | None:
    if requested is None:
        return None
    if not supported_languages:
        raise UnsupportedParameter("language is not supported by this model.")
    if requested not in supported_languages:
        supported = ", ".join(supported_languages)
        raise InvalidValue(
            f"Unknown language {requested!r}; supported languages: [{supported}]."
        )
    return requested


def _validate_formats(req: SpeechRequest) -> str:
    fmt = "wav" if req.response_format is None else req.response_format
    if fmt in UNSUPPORTED_FORMATS:
        raise UnsupportedParameter(
            f"response_format={fmt!r} is not supported; use 'wav' or 'pcm'."
        )
    if fmt not in SUPPORTED_FORMATS:
        raise InvalidValue(f"Unknown response_format {fmt!r}; expected 'wav' or 'pcm'.")

    stream_fmt = "audio" if req.stream_format is None else req.stream_format
    if stream_fmt == "sse":
        raise UnsupportedParameter("stream_format='sse' is not supported; use 'audio'.")
    if stream_fmt != "audio":
        raise InvalidValue(f"Unknown stream_format {stream_fmt!r}; expected 'audio'.")
    return fmt


def validate_speech_request(
    req: SpeechRequest,
    *,
    served_model_id: str,
    capabilities: WorkerCapabilities,
    max_input_chars: int,
    allow_openai_voice_aliases: bool,
) -> ValidatedSpeechRequest:
    if req.model != served_model_id:
        raise ModelNotFound(req.model, served_model_id)
    if len(req.input) > max_input_chars:
        raise InvalidValue(
            f"input length {len(req.input)} exceeds max_input_chars ({max_input_chars}).",
            code="input_too_long",
        )

    voice = _resolve_voice(
        req.voice,
        capabilities.voices,
        capabilities.missing_voices,
        allow_openai_voice_aliases,
    )
    language = _resolve_language(req.language, capabilities.languages)
    fmt = _validate_formats(req)

    speed: float | None = None
    if req.speed is not None:
        if not 0.25 <= req.speed <= 4.0:
            raise InvalidValue("speed must be between 0.25 and 4.0.")
        if capabilities.supports_speed:
            speed = req.speed
        elif req.speed != 1.0:
            raise UnsupportedParameter("speed != 1.0 is not supported by this model.")

    if req.instructions is not None:
        raise UnsupportedParameter("instructions is not supported.")

    if req.temperature is not None:
        if not capabilities.supports_temperature:
            raise UnsupportedParameter("temperature is not supported by this model.")
        if not math.isfinite(req.temperature) or req.temperature < 0.0:
            raise InvalidValue("temperature must be a finite non-negative number.")

    seed = 0 if req.seed is None else req.seed
    if seed < 0 or seed > UINT64_MAX:
        raise InvalidValue(f"seed must be between 0 and {UINT64_MAX}.")

    return ValidatedSpeechRequest(
        voice=voice,
        language=language,
        speed=speed,
        normalize_text=req.normalize_text is not False,
        response_format=fmt,
        temperature=req.temperature,
        seed=seed,
        text=req.input,
    )
