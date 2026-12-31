# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from ..spec import Asset, ModelOptions, ModelSpec


@dataclass(frozen=True)
class Qwen3TTSOptions(ModelOptions):
    max_context: int = 1024
    max_text_length: int = 512
    max_new_tokens: int = 512

    def validate(self, backend: str) -> None:
        if not 16 <= self.max_context <= 8192:
            raise ValueError("max_context must be in [16, 8192]")
        if not 12 <= self.max_text_length < self.max_context:
            raise ValueError(
                "max_text_length must be at least 12 and below max_context"
            )
        if not 3 <= self.max_new_tokens <= self.max_context:
            raise ValueError(
                "max_new_tokens must be at least 3 and at most max_context"
            )

    @staticmethod
    def add_arguments(parser) -> None:
        parser.add_argument("--max-seq-len", dest="max_context", type=int)
        parser.add_argument("--max-text-length", type=int)
        parser.add_argument("--max-new-tokens", type=int)


def detect(config, files) -> bool:
    return (
        config.get("model_type") == "qwen3_tts"
        and config.get("tts_model_type") == "custom_voice"
        and config.get("tokenizer_type") == "qwen3_tts_tokenizer_12hz"
    )


def assets(runtime: str) -> tuple[Asset, ...]:
    return ()


SPEC = ModelSpec(
    "qwen3_tts",
    ".qwen3_tts.adapter",
    Qwen3TTSOptions,
    detect,
    ("native", "xnnpack"),
    (
        "config.json",
        "generation_config.json",
        "merges.txt",
        "speech_tokenizer/config.json",
        "tokenizer_config.json",
        "vocab.json",
    ),
    (("model.safetensors", "speech_tokenizer/model.safetensors"),),
    assets,
    repo_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    revision="85e237c12c027371202489a0ec509ded67b5e4b5",
)
