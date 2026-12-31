# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from pathlib import PurePosixPath

from ..flow_lm.options import FLOW_BACKENDS, FlowLMOptions
from ..spec import Asset, ModelSpec, voice_catalog_asset

CATALOG_REVISION = "0fc18535ef60b43603130f82832a2b6dbbe6b04b"
LANGUAGES = {
    "en": "english",
    "fr": "french",
    "de": "german",
    "pt": "portuguese",
    "it": "italian",
    "es": "spanish",
}
DEFAULT_VOICES = {
    "en": "alba",
    "fr": "estelle",
    "de": "juergen",
    "pt": "rafael",
    "it": "giovanni",
    "es": "lola",
}


@dataclass(frozen=True)
class PocketOptions(FlowLMOptions):
    language: str = "en"

    def __post_init__(self) -> None:
        if self.language not in LANGUAGES:
            raise ValueError(f"Unknown Pocket TTS language {self.language!r}")

    @staticmethod
    def add_arguments(parser):
        FlowLMOptions.add_arguments(parser)
        parser.add_argument(
            "--language",
            choices=tuple(LANGUAGES),
            help="Checkpoint language; defaults to en",
        )


def catalog_path(language):
    return f"languages/{LANGUAGES[language]}"


def catalog_assets(language, hub_files=None):
    path = catalog_path(language)
    default = DEFAULT_VOICES[language]
    voice = Asset(
        f"voice-{default}.safetensors",
        source=f"{path}/embeddings/{default}.safetensors",
        role="default_voice",
    )
    downloads = {
        PurePosixPath(name).stem: file
        for name, file in sorted((hub_files or {}).items())
        if name.startswith(f"{path}/embeddings/")
    }
    return (
        Asset("tokenizer.model", source=f"{path}/tokenizer.model", role="tokenizer"),
        voice_catalog_asset((language,), {default: voice}, downloads),
        voice,
    )


def detect(config, files):
    return config.get("model_type") == "pocket_tts" or (
        "model_type" not in config
        and any(
            f"{catalog_path(lang)}/model.safetensors" in files for lang in LANGUAGES
        )
    )


def _spec(language):
    return ModelSpec(
        "pocket_tts",
        ".pocket_tts.adapter",
        PocketOptions,
        detect,
        FLOW_BACKENDS,
        (),
        ((f"{catalog_path(language)}/model.safetensors",),),
        lambda runtime: catalog_assets(language),
        repo_id="kyutai/pocket-tts-without-voice-cloning",
        revision=CATALOG_REVISION,
        variant=lambda options: _spec(options.language),
    )


SPEC = _spec(PocketOptions.language)
