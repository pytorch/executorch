# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from ..flow_lm.options import FLOW_BACKENDS, FlowLMOptions
from ..spec import Asset, ModelSpec

WEIGHTS = "tts_b6369a24.safetensors"
VOICE = "embeddings/alba.safetensors"


def assets(runtime):
    filename = "default-voice.safetensors" if runtime == "ptn" else "alba.safetensors"
    return (
        Asset("tokenizer.model", role="tokenizer"),
        Asset(filename, source=VOICE, role="default_voice"),
    )


def detect(config, files):
    return config.get("model_type") == "pocket_tts" or (
        "model_type" not in config and WEIGHTS in files
    )


SPEC = ModelSpec(
    "pocket_tts",
    ".pocket_tts.adapter",
    FlowLMOptions,
    detect,
    FLOW_BACKENDS,
    (),
    ((WEIGHTS,),),
    assets,
    repo_id="kyutai/pocket-tts-without-voice-cloning",
    revision="d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3",
)
