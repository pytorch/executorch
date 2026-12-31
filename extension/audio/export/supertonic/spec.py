# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from ..spec import Asset, ModelOptions, ModelSpec

VOICES = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")
METHODS = ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")


@dataclass(frozen=True)
class SupertonicOptions(ModelOptions):
    max_text_length: int = 512
    max_latent_length: int = 512

    def validate(self, backend: str) -> None:
        for name, value in (
            ("max_text_length", self.max_text_length),
            ("max_latent_length", self.max_latent_length),
        ):
            if not 2 <= value <= 1000:
                raise ValueError(f"{name} must be in [2, 1000]")

    @staticmethod
    def add_arguments(parser) -> None:
        parser.add_argument("--max-text-length", type=int)
        parser.add_argument("--max-latent-length", type=int)


def detect(config, files) -> bool:
    return config.get("model_name") == "Supertonic 3" or (
        not config.get("model_type")
        and {"onnx/tts.json", "onnx/vector_estimator.onnx"} <= files
    )


def assets(runtime: str) -> tuple[Asset, ...]:
    return ()


SPEC = ModelSpec(
    "supertonic",
    ".supertonic.adapter",
    SupertonicOptions,
    detect,
    ("native", "xnnpack"),
    (
        "onnx/tts.json",
        "onnx/unicode_indexer.json",
        *(f"voice_styles/{voice}.json" for voice in VOICES),
    ),
    (tuple(f"onnx/{method}.onnx" for method in METHODS),),
    assets,
    repo_id="Supertone/supertonic-3",
    revision="3cadd1ee6394adea1bd021217a0e650ede09a323",
)
