# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.extension.llm.cache.positioned_static_layer import PositionedStaticLayer
from torch import nn, Tensor
from transformers.cache_utils import StaticCache


class CachedQwen3Decoder(nn.Module):
    def __init__(self, model: nn.Module, max_cache_len: int):
        super().__init__()
        self.model = model
        config = model.config
        self.self_cache = StaticCache(config=config, max_cache_len=max_cache_len)
        self.self_cache.early_initialization(
            batch_size=1,
            num_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        for i, old in enumerate(self.self_cache.layers):
            self.self_cache.layers[i] = PositionedStaticLayer.replacing(
                old, old.keys.dtype
            )
        for i, layer in enumerate(self.self_cache.layers):
            self.register_buffer(f"key_cache_{i}", layer.keys, persistent=False)
            self.register_buffer(f"value_cache_{i}", layer.values, persistent=False)

    def forward(self, inputs_embeds: Tensor, cache_position: Tensor) -> Tensor:
        for layer in self.self_cache.layers:
            layer.cumulative_length = cache_position[:1].clone()
            layer.positions = cache_position
        hidden = self.model(
            inputs_embeds=inputs_embeds,
            position_ids=cache_position.unsqueeze(0),
            cache=self.self_cache,
            use_cache=True,
        ).last_hidden_state
        return hidden[:, -1:, :]
