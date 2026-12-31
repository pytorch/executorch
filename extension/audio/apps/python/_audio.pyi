# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from os import PathLike
from typing import ClassVar, Literal

from numpy import float32
from numpy.typing import ArrayLike, NDArray

class AudioPackage:
    def __init__(
        self, path: str | PathLike[str], *, threads: int | None = None
    ) -> None: ...
    @property
    def model(self) -> str: ...
    @property
    def format(self) -> Literal["pte", "ptn"]: ...
    @property
    def task(self) -> Literal["tts", "asr"]: ...
    @property
    def sample_rate(self) -> int: ...
    def tts(self) -> TtsModel: ...
    def asr(self) -> AsrModel: ...

class TtsStatus:
    COMPLETE: ClassVar[TtsStatus]
    STOPPED: ClassVar[TtsStatus]
    TRUNCATED: ClassVar[TtsStatus]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class TtsModel:
    def __init__(
        self, path: str | PathLike[str], *, threads: int | None = None
    ) -> None: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def voices(self) -> list[str]: ...
    @property
    def languages(self) -> list[str]: ...
    @property
    def supports_speed(self) -> bool: ...
    @property
    def supports_temperature(self) -> bool: ...
    @property
    def accepts_text(self) -> bool: ...
    @property
    def normalizes_text(self) -> bool: ...
    def normalize_text(self, text: str, language: str | None = None) -> str: ...
    def synthesize(
        self,
        text: str | Sequence[str],
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
        temperature: float | None = None,
        seed: int = 0,
        normalize_text: bool | Callable[[str, str], str] = True,
    ) -> NDArray[float32]: ...
    def stream(
        self,
        text: str | Sequence[str],
        on_chunk: Callable[[NDArray[float32]], bool | None],
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
        temperature: float | None = None,
        seed: int = 0,
        normalize_text: bool | Callable[[str, str], str] = True,
    ) -> TtsStatus: ...

class AsrStatus:
    COMPLETE: ClassVar[AsrStatus]
    TRUNCATED: ClassVar[AsrStatus]
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class AsrResult:
    @property
    def text(self) -> str: ...
    @property
    def token_ids(self) -> list[int]: ...
    @property
    def status(self) -> AsrStatus: ...

class AsrModel:
    def __init__(
        self, path: str | PathLike[str], *, threads: int | None = None
    ) -> None: ...
    @property
    def sample_rate(self) -> int: ...
    @property
    def languages(self) -> list[str]: ...
    @property
    def mel_bins(self) -> int: ...
    @property
    def min_frames(self) -> int: ...
    @property
    def max_frames(self) -> int: ...
    @property
    def supports_decoder_prefix(self) -> bool: ...
    @property
    def detects_language(self) -> bool: ...
    def transcribe_features(
        self,
        features: ArrayLike,
        *,
        language: str | None = None,
        decoder_prefix: Sequence[int] = (),
        max_new_tokens: int | None = None,
    ) -> AsrResult: ...
    def transcribe(
        self,
        audio: str | PathLike[str] | ArrayLike,
        sample_rate: int | None = None,
        *,
        language: str | None = None,
        decoder_prefix: Sequence[int] = (),
        max_new_tokens: int | None = None,
    ) -> AsrResult: ...

def registered_tts_models() -> list[str]: ...
def registered_asr_models() -> list[str]: ...
