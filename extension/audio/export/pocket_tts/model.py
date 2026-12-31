# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from torch import nn
from transformers.models.pocket_tts.modeling_pocket_tts import (
    PocketTTSConfig,
    PocketTTSDecoderLayer,
)

from ..flow_lm.flow_net import FlowNet
from ..flow_lm.model import FlowLMModel, FlowLMTTSConfig
from ..flow_lm.transformer import Transformer


@dataclass(frozen=True)
class PocketConfig(FlowLMTTSConfig):
    context_includes_current: ClassVar[bool] = True
    dim: int = 1024
    num_heads: int = 16
    ffn_dim: int = 4096
    flow_dim: int = 512
    eos_threshold: float = -4.0
    max_context: int = 1024


class TimeVarianceNorm(nn.Module):
    """Pocket's RMSNorm uses Bessel-corrected variance."""

    def __init__(self, dim: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.alpha * torch.rsqrt(x.var(-1, keepdim=True) + 1e-5))


class PocketFlowNet(FlowNet):
    def __init__(self, cfg: PocketConfig):
        super().__init__(cfg.flow_dim, cfg.latent_dim, cfg.flow_depth)
        self.cond_embed = nn.Linear(cfg.dim, cfg.flow_dim)
        for embed in self.time_embed:
            embed.mlp[3] = TimeVarianceNorm(cfg.flow_dim)


class TextConditioner(nn.Module):
    def __init__(self, cfg: PocketConfig):
        super().__init__()
        self.embed = nn.Embedding(cfg.text_bins + 1, cfg.dim)


class PocketFlowLM(nn.Module):
    def __init__(self, cfg: PocketConfig):
        super().__init__()
        self.cfg = cfg
        self.bos_emb = nn.Parameter(torch.zeros(cfg.latent_dim))
        self.register_buffer("emb_mean", torch.zeros(cfg.latent_dim))
        self.register_buffer("emb_std", torch.ones(cfg.latent_dim))
        self.conditioner = TextConditioner(cfg)
        self.flow_net = PocketFlowNet(cfg)
        self.input_linear = nn.Linear(cfg.latent_dim, cfg.dim, bias=False)
        self.out_eos = nn.Linear(cfg.dim, 1)
        self.out_norm = nn.LayerNorm(cfg.dim, eps=1e-5)
        self.transformer = Transformer(cfg.num_layers, cfg.dim, cfg.ffn_dim, False)

    def summed_conditions(self) -> torch.Tensor:
        return self.bos_emb.new_zeros(1, 1, self.cfg.dim)

    def bos_embeds(self) -> torch.Tensor:
        return self.input_linear(self.bos_emb.view(1, 1, -1))


ENCODER_PREFIXES = (
    "mimi.encoder.",
    "mimi.encoder_transformer.",
    "mimi.downsample.",
)


class PocketTTS(FlowLMModel):
    family = "pocket_tts"
    decoder_config = PocketTTSConfig
    decoder_layer = PocketTTSDecoderLayer

    @property
    def text_embedding(self):
        return self.flow_lm.conditioner.embed

    def __init__(self, cfg: PocketConfig | None = None):
        cfg = cfg if cfg is not None else PocketConfig()
        super().__init__(cfg, PocketFlowLM(cfg))

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str | Path, cfg: PocketConfig | None = None
    ) -> "PocketTTS":
        # Each saved voice already includes the position for bos_before_voice.
        ignored = ("flow_lm.speaker_proj_weight", "flow_lm.bos_before_voice")
        return cls(cfg).load_weights(Path(checkpoint), ENCODER_PREFIXES, ignored)
