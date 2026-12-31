# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
from executorch.extension.llm.cache.positioned_static_layer import PositionedStaticLayer
from torch import nn
from transformers import StaticCache

from .model import FlowLMModel
from .transformer import rope_inv_freq


class StaticAttentionInputs(nn.Module):
    """Prepare RoPE positions and Transformers decoder arguments for a step."""

    def __init__(self, layers: nn.ModuleList, cfg):
        super().__init__()
        self.max_context = cfg.max_context
        config = layers[0].self_attn.config
        config._attn_implementation = "sdpa"
        self.cache = StaticCache(config=config, max_cache_len=cfg.max_context)
        self.cache.early_initialization(
            batch_size=1,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        for i, old in enumerate(self.cache.layers):
            layer = PositionedStaticLayer.replacing(old, torch.float32)
            self.cache.layers[i] = layer
            attn = layers[i].self_attn
            attn.register_buffer("k_cache", layer.keys, persistent=False)
            attn.register_buffer("v_cache", layer.values, persistent=False)

    def forward(self, layers, cache_position):
        # Bind the traced buffers so export records cache writes as mutations.
        for layer, cache in zip(layers, self.cache.layers):
            cache.keys = layer.self_attn.k_cache
            cache.values = layer.self_attn.v_cache
            cache.positions = cache_position
        keys = torch.arange(self.max_context, device=cache_position.device)
        mask = keys[None, :] <= cache_position[:, None]
        return cache_position, {"attention_mask": mask, "cache": self.cache}


class FlowLMStep(nn.Module):
    """Apply causal attention to embeds f32[1, S, D] and update the KV cache.
    cache_position gives consecutive indices i64[S] for the embedding rows.

    The last position and noise f32[1, latent_dim] produce latent f32[1, latent_dim],
    eos_logit f32[1, 1], and next_embeds f32[1, 1, D].
    """

    def __init__(self, model: FlowLMModel):
        super().__init__()
        if model.rope_layout != "half_split":
            raise ValueError("Call to_half_split_rope() before exporting")
        cfg, lm = model.cfg, model.flow_lm
        self.cfg = cfg
        layers = model.decoder_layers()
        self.layers = layers
        self.attention_inputs = StaticAttentionInputs(layers, cfg)
        self.out_norm, self.out_eos = lm.out_norm, lm.out_eos
        self.input_linear, self.flow_net = lm.input_linear, lm.flow_net
        with torch.no_grad():
            self.register_buffer("cond", lm.summed_conditions().clone())
            time = (
                None
                if lm.flow_net.drifting
                else lm.flow_net.lsd_time_condition().clone()
            )
            self.register_buffer("t_cond", time)
        self.register_buffer(
            "rope_inv_freq", rope_inv_freq(cfg.head_dim, cfg.max_period)
        )

    def _decode(self, x, cache_position):
        pos, kwargs = self.attention_inputs(self.layers, cache_position)
        freqs = pos[None, :, None].float() * self.rope_inv_freq
        angles = torch.cat((freqs, freqs), dim=-1)
        position_embeddings = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        for layer in self.layers:
            x = layer(x, position_embeddings=position_embeddings, **kwargs)
        return x

    def reset(self) -> None:
        for layer in self.layers:
            layer.self_attn.k_cache.zero_()
            layer.self_attn.v_cache.zero_()

    def forward(
        self, embeds: torch.Tensor, cache_position: torch.Tensor, noise: torch.Tensor
    ):
        x = self._decode(embeds, cache_position)
        h = self.out_norm(x[:, -1, :])
        # Delegates can require outputs in computation order.
        update = self.flow_net(h, noise, self.t_cond)
        latent = update if self.flow_net.drifting else noise + update
        eos_logit = self.out_eos(h)
        next_embeds = self.input_linear(latent).reshape(1, 1, self.cfg.dim) + self.cond
        return latent, eos_logit, next_embeds


class _KvInputs:
    kv: torch.Tensor
    compute_kv: torch.Tensor


class _ProjectionOrInput(nn.Module):
    def __init__(self, projection: nn.Module, inputs: _KvInputs, row: int):
        super().__init__()
        self.projection = projection
        self.inputs = inputs
        self.row = row

    def forward(self, x):
        given = self.inputs.kv[self.row : self.row + 1]
        return self.projection(x) * self.inputs.compute_kv + given


class KvInputFlowLMStep(FlowLMStep):
    """A FlowLMStep that can write given keys and values to the KV cache.

    kv f32[2 * num_layers, S, D] alternates each layer's keys and values. Keys are
    half-split and not yet rotated, since choosing after RoPE stops some backends
    from fusing attention. compute_kv f32[1] is 0 to write kv, or 1 to compute keys
    and values from embeds, which requires kv to be all zero.
    """

    def __init__(self, model: FlowLMModel):
        super().__init__(model)
        self.kv_inputs = _KvInputs()
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            attn.k_proj = _ProjectionOrInput(attn.k_proj, self.kv_inputs, 2 * i)
            attn.v_proj = _ProjectionOrInput(attn.v_proj, self.kv_inputs, 2 * i + 1)

    def forward(self, embeds, cache_position, noise, kv, compute_kv):
        self.kv_inputs.kv, self.kv_inputs.compute_kv = kv, compute_kv
        return super().forward(embeds, cache_position, noise)
