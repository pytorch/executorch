# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

_LANGUAGE_NAMES: dict[str, str] = {
    "zh": "chinese",
    "en": "english",
    "de": "german",
    "it": "italian",
    "pt": "portuguese",
    "es": "spanish",
    "ja": "japanese",
    "ko": "korean",
    "fr": "french",
    "ru": "russian",
}
_CODEBOOK_SIZE: int = 2048


@dataclass(frozen=True)
class CustomVoiceConfig:
    language_ids: Mapping[str, int]
    voice_ids: Mapping[str, int]
    dialect_ids: Mapping[str, int]
    voice_dialects: Mapping[str, str]


def _object(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"Expected a Qwen3-TTS object for {field}")
    return value


def _codec_id(value: object, vocab_size: int, field: str) -> int:
    if type(value) is not int or not _CODEBOOK_SIZE <= value < vocab_size:
        raise ValueError(
            f"Expected {field} to be a codec ID in [{_CODEBOOK_SIZE}, {vocab_size})"
        )
    return value


def parse_custom_voice_config(config: Mapping[str, object]) -> CustomVoiceConfig:
    if (
        config.get("model_type") != "qwen3_tts"
        or config.get("tts_model_type") != "custom_voice"
        or config.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz"
    ):
        raise ValueError("Expected a Qwen3-TTS 12 Hz CustomVoice config")
    talker = _object(config.get("talker_config"), "talker_config")
    vocab_size = talker.get("vocab_size")
    if type(vocab_size) is not int or vocab_size <= _CODEBOOK_SIZE:
        raise ValueError("Expected talker_config.vocab_size to exceed codebook size")
    languages = _object(talker.get("codec_language_id"), "codec_language_id")
    speakers = _object(talker.get("spk_id"), "spk_id")
    dialects = _object(talker.get("spk_is_dialect", {}), "spk_is_dialect")
    if not speakers:
        raise ValueError("Expected at least one preset voice in talker_config.spk_id")
    if not dialects.keys() <= speakers.keys():
        raise ValueError("Qwen3-TTS spk_is_dialect names must exist in spk_id")
    language_ids = {
        tag: _codec_id(languages[name], vocab_size, f"codec_language_id.{name}")
        for tag, name in _LANGUAGE_NAMES.items()
        if name in languages
    }
    if not language_ids:
        raise ValueError("Expected Qwen3-TTS languages in codec_language_id")
    voice_ids = {
        name: _codec_id(token, vocab_size, f"spk_id.{name}")
        for name, token in speakers.items()
    }
    if "ryan" in voice_ids:
        voice_ids = {"ryan": voice_ids["ryan"], **voice_ids}
    voice_dialects = {}
    dialect_ids = {}
    for name, dialect in dialects.items():
        if dialect is False:
            continue
        if not isinstance(dialect, str) or dialect not in languages:
            raise ValueError(
                f"Invalid Qwen3-TTS dialect {dialect!r} for preset {name!r}"
            )
        voice_dialects[name] = dialect
        dialect_ids[dialect] = _codec_id(
            languages[dialect], vocab_size, f"codec_language_id.{dialect}"
        )
    ids = [*language_ids.values(), *voice_ids.values(), *dialect_ids.values()]
    if len(set(ids)) != len(ids):
        raise ValueError("Qwen3-TTS language, dialect and speaker IDs must be distinct")
    return CustomVoiceConfig(
        MappingProxyType(language_ids),
        MappingProxyType(voice_ids),
        MappingProxyType(dialect_ids),
        MappingProxyType(voice_dialects),
    )
