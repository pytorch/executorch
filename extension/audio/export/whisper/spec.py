# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from ..spec import Asset, ModelOptions, ModelSpec


@dataclass(frozen=True)
class WhisperOptions(ModelOptions):
    random_weights: bool = False
    encoder_layers: int = 0
    decoder_layers: int = 0

    def __post_init__(self):
        if min(self.encoder_layers, self.decoder_layers) < 0:
            raise ValueError(
                "--encoder-layers and --decoder-layers must be nonnegative"
            )

    @property
    def needs_weights(self) -> bool:
        return not self.random_weights

    @staticmethod
    def add_arguments(parser):
        parser.add_argument("--random-weights", action="store_true")
        parser.add_argument("--encoder-layers", type=int)
        parser.add_argument("--decoder-layers", type=int)


def assets(runtime):
    return (Asset("tokenizer.json", role="tokenizer"),)


def detect(config, files):
    return config.get("model_type") == "whisper"


SPEC = ModelSpec(
    "whisper",
    ".whisper.adapter",
    WhisperOptions,
    detect,
    ("native", "portable", "xnnpack"),
    (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
    ),
    (
        ("model.safetensors",),
        ("model-*.safetensors", "model.safetensors.index.json"),
        ("pytorch_model.bin",),
        ("pytorch_model-*.bin", "pytorch_model.bin.index.json"),
    ),
    assets,
    repo_id="openai/whisper-tiny",
    revision="169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
)
