# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch
from executorch.extension.llm.export.load import iter_checkpoint
from executorch.extension.llm.export.quant.convert import (
    reorder_output_rows,
    to_exportable,
)
from torch import nn
from transformers import PreTrainedConfig

from .config import FlowLMConfig, MimiConfig
from .mimi import MimiDecoder


@dataclass(frozen=True)
class FlowLMTTSConfig(MimiConfig, FlowLMConfig):
    max_context: int = 512
    max_prefill: int = 128
    temperature: float = 0.3


class FlowLMModel(nn.Module):
    family: str
    decoder_config: type[PreTrainedConfig]
    decoder_layer: type[nn.Module]

    def decoder_layers(self) -> nn.ModuleList:
        """Split the fused QKV projection of legacy checkpoints after RoPE conversion."""
        layers = self.flow_lm.transformer.layers
        if isinstance(layers[0], self.decoder_layer):
            return layers
        cfg = self.cfg
        config = self.decoder_config(
            hidden_size=cfg.dim,
            num_hidden_layers=cfg.num_layers,
            num_attention_heads=cfg.num_heads,
            num_key_value_heads=cfg.num_heads,
            intermediate_size=cfg.ffn_dim,
            hidden_act="gelu",
            latent_dim=cfg.latent_dim,
            flow_head_config={"condition_dim": cfg.dim, "latent_dim": cfg.latent_dim},
        )
        result = nn.ModuleList()
        for i, src in enumerate(layers):
            with torch.device("meta"):
                layer = self.decoder_layer(config, i)
            attn = layer.self_attn
            for j, proj in enumerate((attn.q_proj, attn.k_proj, attn.v_proj)):
                rows = torch.arange(j * cfg.dim, (j + 1) * cfg.dim)
                weight = reorder_output_rows(src.self_attn.in_proj.weight, rows)
                proj.weight = nn.Parameter(weight, requires_grad=False)
            attn.o_proj = src.self_attn.out_proj
            layer.input_layernorm, layer.post_attention_layernorm = src.norm1, src.norm2
            layer.mlp.fc1, layer.mlp.fc2 = src.linear1, src.linear2
            result.append(layer)
        return result

    @property
    def text_embedding(self) -> nn.Embedding:
        raise NotImplementedError

    def voice_embedding(self) -> nn.Module | None:
        return None

    def __init__(self, cfg, flow_lm: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.flow_lm = flow_lm
        self.mimi = MimiDecoder(cfg)
        self.rope_layout = "interleaved"

    def load_weights(
        self,
        path: Path,
        ignored_prefixes: tuple[str, ...],
        ignored_keys: tuple[str, ...] = (),
    ) -> Self:
        state = {
            name: tensor
            for name, tensor in iter_checkpoint(
                str(path), convert=to_exportable, dtype=torch.float32
            )
            if not name.startswith(ignored_prefixes) and name not in ignored_keys
        }
        self.requires_grad_(False).load_state_dict(state, strict=True, assign=True)
        return self.eval().to_half_split_rope()

    def to_half_split_rope(self) -> Self:
        """Convert FlowLM and Mimi weights in place once for half-split RoPE."""
        if self.rope_layout != "half_split":
            self.flow_lm.transformer.to_half_split_rope(self.cfg.num_heads)
            self.rope_layout = "half_split"
        self.mimi.to_half_split_rope()
        return self
