# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn, Tensor
from transformers import Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding


def _qwen3_config(config: dict) -> Qwen3Config:
    if (
        config["attention_bias"]
        or config["hidden_act"] != "silu"
        or config.get("use_sliding_window")
        or any(value != "full_attention" for value in config.get("layer_types", ()))
        or config["num_attention_heads"] % config["num_key_value_heads"]
        or config["head_dim"] % 2
    ):
        raise ValueError("Unsupported Qwen3-TTS transformer configuration")
    return Qwen3Config(
        vocab_size=1,
        hidden_size=config["hidden_size"],
        intermediate_size=config["intermediate_size"],
        num_hidden_layers=config["num_hidden_layers"],
        num_attention_heads=config["num_attention_heads"],
        num_key_value_heads=config["num_key_value_heads"],
        head_dim=config["head_dim"],
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=config["rope_theta"],
        max_position_embeddings=config.get("max_position_embeddings", 32768),
        attention_bias=False,
        hidden_act="silu",
        use_sliding_window=False,
    )


class TextProjection(nn.Module):
    def __init__(self, text_width: int, talker_width: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(text_width, text_width)
        self.linear_fc2 = nn.Linear(text_width, talker_width)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_fc2(F.silu(self.linear_fc1(x)))


class CodePredictor(nn.Module):
    def __init__(self, config: dict, talker_width: int):
        super().__init__()
        cfg = _qwen3_config(config)
        width = cfg.hidden_size
        groups = config["num_code_groups"] - 1
        vocab = config["vocab_size"]
        self.model = Qwen3Model(cfg)
        self.model.embed_tokens = None
        self.model.codec_embedding = nn.ModuleList(
            nn.Embedding(vocab, talker_width) for _ in range(groups)
        )
        self.lm_head = nn.ModuleList(
            nn.Linear(width, vocab, bias=False) for _ in range(groups)
        )
        self.small_to_mtp_projection = (
            nn.Identity()
            if talker_width == width
            else nn.Linear(talker_width, width)
        )


class Talker(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        cfg = _qwen3_config(config)
        width = cfg.hidden_size
        self.model = Qwen3Model(cfg)
        self.model.embed_tokens = None
        self.model.text_embedding = nn.Embedding(
            config["text_vocab_size"], config["text_hidden_size"]
        )
        self.model.codec_embedding = nn.Embedding(config["vocab_size"], width)
        self.text_projection = TextProjection(config["text_hidden_size"], width)
        self.codec_head = nn.Linear(width, config["vocab_size"], bias=False)
        self.code_predictor = CodePredictor(config["code_predictor_config"], width)


def load_talker(path: Path, config: dict) -> Talker:
    with torch.device("meta"):
        talker = Talker(config)
    with safe_open(path, framework="pt") as checkpoint:
        names = set(checkpoint.keys())
        prefix = "talker."
        expected = {prefix + name for name in talker.state_dict()}
        if names != expected:
            raise ValueError(
                f"{path}: unexpected CustomVoice checkpoint tensors: "
                f"missing={sorted(expected - names)}, extra={sorted(names - expected)}"
            )
        weights = {
            name.removeprefix(prefix): checkpoint.get_tensor(name).float()
            for name in expected
        }
    talker.load_state_dict(weights, strict=True, assign=True)
    for backbone in (talker.model, talker.code_predictor.model):
        backbone.rotary_emb = Qwen3RotaryEmbedding(backbone.config)
    return talker.requires_grad_(False).eval()
