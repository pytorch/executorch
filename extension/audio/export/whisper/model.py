# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from copy import deepcopy

import torch
from executorch.extension.llm.cache.positioned_static_layer import PositionedStaticLayer
from torch import nn
from transformers import WhisperForConditionalGeneration
from transformers.cache_utils import DynamicCache, EncoderDecoderCache, StaticCache
from transformers.integrations.executorch import register_dynamic_cache_export_support


class WhisperPositionEmbedding(nn.Embedding):
    """Use the embedding operator to support packed position tables."""

    def forward(self, input_ids, cache_length=0, position_ids=None, **kwargs):
        if position_ids is None:
            start = kwargs.get("past_key_values_length", cache_length)
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device) + start
            )
        return super().forward(position_ids)


class WhisperEncoder(nn.Module):
    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_features=input_features).last_hidden_state


class WhisperCrossKV(nn.Module):
    """Return all decoder keys, then all values, each [1, heads, source_positions, head_dim]."""

    def __init__(self, model: WhisperForConditionalGeneration) -> None:
        super().__init__()
        layers = model.get_decoder().layers
        self.keys = nn.ModuleList(layer.encoder_attn.k_proj for layer in layers)
        self.values = nn.ModuleList(layer.encoder_attn.v_proj for layer in layers)
        config = model.config
        self.num_heads = config.decoder_attention_heads
        self.head_dim = config.d_model // config.decoder_attention_heads
        self.source_positions = config.max_source_positions

    def forward(self, encoder_hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Native export requires computation order to match output order.
        shape = (1, self.source_positions, self.num_heads, self.head_dim)
        keys = [
            proj(encoder_hidden_states).view(*shape).transpose(1, 2).contiguous()
            for proj in self.keys
        ]
        values = [
            proj(encoder_hidden_states).view(*shape).transpose(1, 2).contiguous()
            for proj in self.values
        ]
        return (*keys, *values)


class WhisperDecoder(nn.Module):
    """Cache self-attention K/V across decoder calls for one utterance."""

    def __init__(self, model: WhisperForConditionalGeneration) -> None:
        super().__init__()
        self.decoder = model.get_decoder()
        self.proj_out = model.proj_out
        config = model.config
        head_dim = config.d_model // config.decoder_attention_heads
        cache_config = deepcopy(config)
        cache_config.num_hidden_layers = config.decoder_layers
        self.self_cache = StaticCache(
            config=cache_config, max_cache_len=config.max_target_positions
        )
        self.self_cache.early_initialization(
            batch_size=1,
            num_heads=config.decoder_attention_heads,
            head_dim=head_dim,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        for i, old in enumerate(self.self_cache.layers):
            self.self_cache.layers[i] = PositionedStaticLayer.replacing(
                old, old.keys.dtype
            )
        self.cross_cache = DynamicCache(config=cache_config)
        self.cache = EncoderDecoderCache(self.self_cache, self.cross_cache)
        for layer_idx in range(config.decoder_layers):
            self.cache.is_updated[layer_idx] = True
        register_dynamic_cache_export_support()
        for i in range(len(self.self_cache)):
            self.register_buffer(
                f"key_cache_{i}", self.self_cache.layers[i].keys, persistent=False
            )
            self.register_buffer(
                f"value_cache_{i}",
                self.self_cache.layers[i].values,
                persistent=False,
            )

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        *cross_kv: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.self_cache.layers:
            layer.cumulative_length = cache_position[:1].clone()
            layer.positions = cache_position
        num_layers = len(self.cross_cache.layers)
        for layer_idx, layer in enumerate(self.cross_cache.layers):
            layer.keys = cross_kv[layer_idx]
            layer.values = cross_kv[num_layers + layer_idx]
            layer.is_initialized = True
        hidden = self.decoder(
            input_ids=decoder_input_ids,
            # A non-None input enables cross-attention with the prefilled cache.
            encoder_hidden_states=cross_kv[0],
            past_key_values=self.cache,
            use_cache=True,
            cache_position=cache_position,
            position_ids=cache_position.unsqueeze(0),
        ).last_hidden_state
        return self.proj_out(hidden)
