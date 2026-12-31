# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from ..flow_lm.options import FLOW_BACKENDS, FlowLMOptions
from ..spec import Asset, ModelSpec


def assets(runtime):
    return (
        Asset("tokenizer.model", role="sentencepiece_tokenizer"),
        Asset("default-voice.safetensors", role="default_voice"),
        Asset("tokenizer.json", role="tokenizer", optional=runtime == "ptn"),
    )


def detect(config, files):
    return config.get("model_type") in ("phonon", "gradium_phonon_tts") or (
        "model_type" not in config and "flow_lm" in config and "mimi" in config
    )


SPEC = ModelSpec(
    "phonon",
    ".phonon.adapter",
    FlowLMOptions,
    detect,
    FLOW_BACKENDS,
    ("config.json",),
    (("model.safetensors",),),
    assets,
    repo_id="gradium/phonon-31m-en",
    revision="0a1604157a6c659480e779361a61f809451d0d49",
)
