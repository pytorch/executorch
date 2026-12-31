# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

from safetensors import safe_open

from .codec_model import CodecConfig, CodecDecoder


def load_codec_decoder(checkpoint_dir: Path) -> CodecDecoder:
    directory = checkpoint_dir / "speech_tokenizer"
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_tts_tokenizer_12hz":
        raise ValueError(f"{config_path}: expected a Qwen3-TTS 12 Hz speech tokenizer")
    fields = config.get("decoder_config")
    if not isinstance(fields, dict):
        raise ValueError(f"{config_path}: expected a decoder_config object")
    expected = CodecConfig()
    parameters = {
        **vars(expected),
        "attention_bias": False,
        "attention_dropout": 0.0,
        "hidden_act": "silu",
        "num_key_value_heads": expected.num_attention_heads,
        "num_semantic_quantizers": 1,
        "rope_scaling": None,
    }
    for name, value in parameters.items():
        want = list(value) if isinstance(value, tuple) else value
        if fields.get(name) != want:
            raise ValueError(f"{config_path}: invalid decoder {name}; expected {want}")
    if config.get("decode_upsample_rate") != expected.samples_per_frame:
        raise ValueError(f"{config_path}: invalid decoder upsample rate")
    model = CodecDecoder(expected)
    encode_only = {
        "decoder.quantizer.rvq_first.input_proj.weight",
        "decoder.quantizer.rvq_rest.input_proj.weight",
    }
    with safe_open(directory / "model.safetensors", framework="pt") as weights:
        state = {
            name.removeprefix("decoder."): weights.get_tensor(name).float()
            for name in weights.keys()
            if name.startswith("decoder.") and name not in encode_only
        }
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False).eval()
